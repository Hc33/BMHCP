"""H-P6 replays the exact H-W dialogue. B10 acquires its own aligned batches."""

import copy
import hashlib
from types import SimpleNamespace as NS

import torch

from inference.alignment import select_aligned
from inference.dialogue import Result, interact
from inference.hazards import conditional, kernel
from inference.multiview import force, fork, sparse_grid
from models.geometry import gather
from models.shape import Shape, maps
from models.shocks import Bipartite, Unary, design, laws, tags


def pose(d, out, xyz):
    base = d.members[0]
    f = gather(out.flatten(2), d.indices)
    ct = d.contexts[0].x[:, 0].flatten(1).gather(1, d.indices)
    st = base.net.states(f, ct, xyz)
    return NS(st=st, prior=(st["raw"] / base.temp).sigmoid(), features=f, xyz=xyz)


def mix(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (
        (x * (w / w.sum(1, keepdim=True).clamp_min(1e-08))[:, :, None])
        .sum(1)
        .clamp(0, 1)
    )


def transform(model, x, operation, base):
    if operation == (0, 0, 0):
        return base
    a, b, f = operation

    def box(a):
        return slice(max(a, 0), min(224, 224 + a))

    src = (..., box(-a), box(-b))
    dest = (..., box(a), box(b))
    z = torch.zeros_like(x)
    z[dest] = x[src]
    out, _, F = model(z.flip(-1) if f else z)
    y = torch.cat([out, F], 1)
    res = base.clone()
    res[src] = (y.flip(-1) if f else y)[dest]
    return res


def create(d0, item, net):
    d = fork(d0)
    m = d.members[0]
    m.net = net
    m.st = dict(item.st, offset=net.out(item.st["base"]).float())
    m.cur = d.cur = item.prior
    return d


def input_views(ds, gs, os0, items, index):
    """B x views x sites x 23. The last scalar before the embedding counts individual replies."""
    d = gs[0]
    pos = d.indices.gather(1, index)
    sp = d.cur.new_ones(len(d.cur), 3)
    data = []
    for g, o, v in zip(gs, os0, items):
        a = g.members[0].st
        f = v.features.gather(2, index[:, None].expand(-1, 13, -1))
        raw = f[:, 0] / g.temp
        z = calibrated(g).gather(1, index) if g.asked else raw
        y = calibrated(o).gather(1, index) if o.asked else raw
        ct = a["ct"].gather(1, index)
        mass = d.start.sum(1, keepdim=True) + (
            v.prior - d.start.gather(1, d.indices)
        ).sum(1, keepdim=True)
        data.append(
            design(
                ds,
                pos,
                ct,
                f[:, 1:].tanh().half().transpose(1, 2),
                raw,
                z,
                y,
                sp,
                mass,
                sum(t.size(1) for t in g.asked),
            )
        )
    return torch.stack(data, 1)


def calibrated(session):
    state = session.members[0]
    return state.net.logits(state.st, state.mem).squeeze(-1) / session.temp


def load_auxiliary(parent, plane, path, signature, device):
    """Check parent bindings for portable checkpoints. Original experimental states are also accepted."""
    names = ["o0", "unary", "distance"] if plane else ["o0", "shape"]
    modules = {}
    diagnostic = False
    digest = hashlib.sha256(signature.encode())
    expected = {"parent_sha": signature}
    for name in names:
        file = path / (name + ".pt")
        with file.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(checksum.encode())
        state = torch.load(file, map_location="cpu", weights_only=True)
        diagnostic |= bool(state.get("diagnostic", False))
        for key, value in expected.items():
            if key in state and state[key] != value:
                raise ValueError(f"Different {key} for {name}")
        expected[name + "_sha"] = checksum
        if name == "o0":
            net = copy.deepcopy(parent.response if plane else parent.net)
            if set(state["weights"]) != set(HEAD):
                raise ValueError("Invalid O0 decoder parameters")
            net.load_state_dict({**net.state_dict(), **state["weights"]})
        else:
            if name == "shape":
                net = Shape(state["model"]["kernel"][:, 0])
            else:
                net = Unary() if name == "unary" else Bipartite("plane", "distance")
            net.load_state_dict(state["model"])
        modules[name] = net.to(device).eval().requires_grad_(False)
    return modules, digest.hexdigest(), diagnostic


HEAD = ("history.weight", "out.1.weight", "out.1.bias", "out.3.weight", "out.3.bias")


def local(indices: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Map full-grid queries to support indices, or support queries to shortlist columns."""
    match = indices[:, None] == points[:, :, None]
    if not match.sum(-1).eq(1).all():
        raise ValueError("Query outside support or non-unique index")
    return match.long().argmax(-1)


def distribution(views, receivers, items, sites, nets, prior):
    """The first 48 sites are the candidate hubs. Other sites only enter B10 integration."""
    batch, count = prior.shape
    size = sites.shape[1]
    x = input_views("plane", views, receivers, items, sites).reshape(
        batch * count, size, -1
    )
    p = nets["unary"](x)
    private, shared = laws(p, *nets["distance"](x, p))
    law = kernel(
        private.view(batch, count, 2, size),
        shared.view(batch, count, 2, size, 48),
        prior,
    )
    return law, (p.double().view(batch, count, size) * prior[:, :, None]).sum(1)


def atlas(session, model, image, profile=False):
    """For timing, retain the additional feature pooling work of the benchmark."""
    items = []
    acc = None
    logits = []
    for dy, dx in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
        for flip in (0, 1):
            features = transform(
                model, image, (dy, dx, flip), session.contexts[0].outputs
            )
            if profile:
                acc = features.clone() if acc is None else acc + features
                logits.append(
                    features[:, 0].flatten(1).gather(1, session.indices) / session.temp
                )
            items.append(pose(session, features, session.xyz))
    if profile:
        pose(session, acc / 10, session.xyz)
        torch.stack(logits, 1)
    return items


def planar(session, model, image, nets, respond, history, pools):
    """Ten one-pixel translations/reflections use G and O0 in the same support frame."""
    items = atlas(session, model, image)
    views = [create(session, item, session.members[0].net) for item in items]
    receivers = [create(session, item, nets["o0"]) for item in items]
    prior = session.start.new_full((len(image), 10), 0.1, dtype=torch.double)
    predictions = []
    for step in range(2):
        if history is None:
            state = fork(views[0])
            state.cur = mix(torch.stack([v.cur for v in views], 1), prior.float())
            pool = state.proposals()
            sites, weight = sparse_grid(state, pool)
            law, mean = distribution(views, receivers, items, sites, nets, prior)
            weight = (
                weight.double()[None]
                .expand_as(mean)
                .masked_fill(state.known.gather(1, sites), 0.0)
            )
            cols, updates = select_aligned(receivers, sites, weight, mean, law)
            query = pool.gather(1, cols)
            bits = respond(session.indices.gather(1, query)).float()
        else:
            sl = slice(4 * step, 4 * step + 4)
            pool = pools[step]
            query = local(session.indices, history.positions[:, sl])
            cols = local(pool, query)
            law, _ = distribution(views, receivers, items, pool, nets, prior)
            updates = (
                conditional(law, cols[:, :3])
                .gather(2, cols[:, None, 3:4, None].expand(-1, 10, 1, 16))
                .squeeze(2)
            )
            updates = updates / updates.sum(1, keepdim=True)
            bits = history.answers[:, sl]
        prior = updates.gather(2, tags(bits)[:, None, None].expand(-1, 10, 1)).squeeze(
            2
        )
        prior = prior / prior.sum(1, keepdim=True)
        for actor in views + receivers:
            force(actor, query, bits)
        probabilities = mix(torch.stack([v.cur for v in receivers], 1), prior.float())
        positions = torch.cat(views[0].asked, 1)
        answers = torch.cat(views[0].answered, 1)
        display = probabilities.scatter(1, local(session.indices, positions), answers)
        predictions.append(session.start.scatter(1, session.indices, display))
    return Result(session.start, *predictions, positions, answers, session.indices)


def volume(session, spacing, nets, history):
    """Update the decoder on the full history and condition the coupled shape posterior."""
    receiver = fork(session)
    member = receiver.members[0]
    member.net = nets["o0"]
    member.st = dict(member.st, offset=member.net.out(member.st["base"]).float())
    context = session.contexts[0]
    spacing = torch.as_tensor(spacing, device=session.start.device).float()
    raw = torch.logit(session.start.clamp(0.0001, 0.9999))
    predictions = []
    for stop in [4, 8]:
        points = history.positions[:, :stop]
        answers = history.answers[:, :stop]
        force(receiver, local(session.indices, points[:, -4:]), answers[:, -4:])
        obs = maps(
            context.x,
            context.outputs,
            spacing,
            session.indices,
            points,
            answers,
            calibrated(receiver),
        )
        coupled = nets["shape"](obs, raw, None).out["coupled"]
        predictions.append(
            session.start.scatter(1, session.indices, coupled.clamp(0, 1)).scatter(
                1, points, answers
            )
        )
    return Result(session.start, *predictions, points, answers, session.indices)


@torch.inference_mode()
def run(session, respond, policy, nets, **kwargs) -> Result:
    """Keep the H-W acquisition history immutable for either H-P6 readout."""
    pools = []
    history = None
    if policy == "H-P6":
        history = interact(session, respond, "BMHCP", shortlists=pools, **kwargs)
    if "image" in kwargs:
        return planar(
            session, kwargs["model"], kwargs["image"], nets, respond, history, pools
        )
    return volume(session, kwargs["spacing"], nets, history)
