"""Fit the O0 decoder, then the paired planar hazards or the CT shape prior."""

import copy
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from datasets import planes, volumes
from inference.auxiliary import HEAD, calibrated, local
from inference.dialogue import planar, volume
from inference.loading import load_model
from inference.multiview import force, fork, proposal
from inference.session import Impact
from models.geometry import GeometryInteraction
from models.shocks import Bipartite, Unary, design, given, laws, tags
from training.receiver import order


def seed(*parts) -> int:
    """Preserve the namespace and 60-bit truncation of the original sampling streams."""
    text = "|".join(map(str, ["P6-20261218", *parts]))
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


def bind(session, net):
    """Offsets depend on the fitted decoder, even when encoder features stay frozen."""
    member = session.members[0]
    member.net = net
    member.st = dict(member.st, offset=net.out(member.st["base"]).float())
    return session


def from_cache(ds, static, net):
    """Restore a fresh interaction from cached frozen features. Recompute the offset with the current decoder."""
    fields = ("xyz", "ct", "raw", "base", "dr", "other")
    st = {k: static[k] for k in fields}
    m = object.__new__(GeometryInteraction)
    d = object.__new__(Impact)
    d.members = [m]
    d.candidate = "top" if ds == "rex" else "cover16"
    m.st = st
    for u in (m, d):
        u.limit, u.temp = (static["indices"].size(1), 1.4 if ds == "rex" else 1.35)
        u.indices = static["indices"]
        u.start = static["start"]
        u.xyz = st["xyz"]
        u.known = static["known"]
        u.cur = u.start.gather(1, u.indices)
        u.min_d = (
            u.xyz.square().sum(1) if ds == "rex" else torch.full_like(u.cur, torch.inf)
        )
        u.noise = 0.0
        u.pool = 48
        u.asked = []
        u.answered = []
        u.pending = None
    d.chunk = 48
    d.basis = 1024
    m.obs = torch.zeros_like(d.cur)
    m.mem = d.cur.new_zeros(*d.cur.shape, 1, 32)
    return bind(d, net)


def supervise(ds, d, pred, target, total):
    g = target.float()
    hit = (pred * g).sum(1)
    mass = pred.sum(1) + total.float()
    dsc = (2 * hit + 1) / (mass + 1)
    iou = (hit + 1) / (mass - hit + 1)
    overlap = 1 - dsc if ds == "rex" else 1 - (dsc + iou) * 0.5
    editable = ~d.known
    y = g.gather(1, d.indices)
    mse = ((d.cur - y).square() * editable).sum(1) / (16 + (y * editable).sum(1))
    return (overlap + 0.5 * mse).mean()


def lr(k, n):
    warm = n // 10
    return 0.0001 * (
        k / warm
        if k <= warm
        else 0.1 + 0.45 * (1 + math.cos(math.pi * (k - warm) / (n - warm)))
    )


@torch.no_grad()
def features(data, tag, parent, rows, batches):
    """Preserve original groups of 16 when building the frozen feature bank."""
    if tag != "rex":
        train = planes.load(data, parent.cfg["tag"], "Train", "cuda")
        if len(train.rows) != len(rows):
            raise ValueError("Strict training size mismatch")
    for group in sorted(batches):
        start = group * 16
        if tag == "rex":
            cases = [
                volumes.cases_for(data, row)[0] for row in rows[start : start + 16]
            ]
            x, sp, valid, *_ = volumes.batch_images(cases, parent.shape, "random0")
            state = volume(parent.encode(x, sp, torch.as_tensor(valid, device="cuda")))
            truth = np.stack(
                [
                    c.source.reference(c.source.point("random0"), parent.shape)
                    for c in cases
                ]
            )
            target = torch.as_tensor(truth, device="cuda").flatten(1)
            total = torch.tensor([len(c.source.fg) for c in cases], device="cuda")
        else:
            state = planar(parent, planes.get_inputs(train.x[start : start + 16]))
            target = train.y[start : start + 16].flatten(1).byte()
            total = target.sum(1)
        yield start, state, target, total


def fit_decoder(parent, data, tag, rows, s, limit):
    """Optimize five decoder tensors. Selection and message formation have no gradients."""
    stream = order(tag, s, rows)
    net = copy.deepcopy(parent.net if tag == "rex" else parent.response)
    for name, tensor in net.named_parameters():
        tensor.requires_grad_(name in HEAD)
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params, lr=0.0001, weight_decay=0.01, foreach=False, fused=False
    )
    bank = {}
    schedule = stream[:limit]
    for start, state, target, total in features(
        data, tag, parent, rows, np.unique(schedule // 16)
    ):
        data_dict = {k: v for k, v in state.members[0].st.items() if k != "offset"}
        data_dict.update(
            indices=state.indices,
            start=state.start,
            known=state.known,
            target=target,
            total=total,
        )
        cpu = {k: v.cpu().contiguous() for k, v in data_dict.items()}
        for i in range(len(target)):
            bank[start + i] = {k: v[i] for k, v in cpu.items()}
    for k, indices in enumerate(schedule, 1):
        static = {
            name: torch.stack([bank[i][name] for i in indices]).cuda()
            for name in bank[indices[0]]
        }
        target, total = static.pop("target"), static.pop("total")
        state = from_cache(tag, static, net)
        optimizer.param_groups[0]["lr"] = lr(k, len(stream))
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for _ in range(2):
            query = proposal(state, "R")
            bits = target.gather(1, state.indices.gather(1, query)).float()
            force(state, query, bits)
            member = state.members[0]
            # Re-evaluate only the trainable output, using the committed frozen messages.
            state.cur = member.cur = member.estimate(member.mem).squeeze(-1)
            pred = state.start.scatter(1, state.indices, state.cur)
            losses.append(supervise(tag, state, pred, target, total))
        loss = (losses[0] + 2 * losses[1]) / 3
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
        optimizer.step()
        if k == 1 or k % 100 == 0:
            print("O0", k, loss.item(), norm.item(), flush=True)
    return net.requires_grad_(False), len(schedule)


def flow(ds, s, n, m):
    """Draw the entire schedule before slicing diagnostic runs to preserve RNG order."""
    r = np.random.default_rng(seed(ds, s, "rate"))
    sz = 16
    row = np.concatenate([r.permutation(m) for _ in range(1 + sz * n // m)])[
        : n * sz
    ].reshape(n, sz)
    v = r.random((n, sz, 48)).argsort(2)[:, :, :4]
    return (row, np.concatenate([r.integers(2, size=(n, sz, 1)), v], 2))


def bce(p, y):
    p = p.clamp(1e-08, 1.0 - 1e-08)
    return -torch.where(y.bool(), p.log(), (-p).log1p())


@torch.no_grad()
def histories(session, old, truth):
    """Two BR and two ESC prefixes per image, each with 48 candidates and 288 other sites."""
    examples = []
    for route in ("R", "E"):
        actor = fork(session)
        decoder = bind(fork(session), old)
        for step in (0, 4):
            pool = actor.proposals()
            query = proposal(actor, route)
            columns = local(pool, query)
            initial = actor.members[0].st["raw"] / actor.temp
            current = calibrated(actor) if step else initial
            other = calibrated(decoder) if step else initial
            rank = (
                (-current.abs())
                .masked_fill_(actor.known, -torch.inf)
                .scatter_(1, pool, -torch.inf)
            )
            ids = rank.argsort(1, descending=True)
            seq = torch.arange(288, device=ids.device)
            norm = ((seq + 0.5) / 288).square()
            pick = seq + ((actor.limit - 288 - 48 - step) * norm).long()
            ix = torch.cat([pool, ids.index_select(1, pick)], 1)
            pos = actor.indices.gather(1, ix)
            context = actor.contexts[0]
            ct = context.x[:, 0].flatten(1).gather(1, pos)
            emb = (
                context.outputs[:, 1:]
                .flatten(2)
                .tanh()
                .half()
                .gather(2, pos[:, None].expand(-1, 12, -1))
                .transpose(1, 2)
            )
            x = design(
                "plane",
                pos,
                ct,
                emb,
                initial.gather(1, ix),
                current.gather(1, ix),
                other.gather(1, ix),
                ct.new_ones(len(ct), 3),
                actor.start.sum(1, keepdim=True),
                step,
            )
            bits = truth.gather(1, actor.indices.gather(1, query)).float()
            force(actor, query, bits)
            force(decoder, query, bits)
            examples.append((x, columns, truth.gather(1, pos)))
    return tuple(torch.stack(group, 1) for group in zip(*examples))


def fit_hazard(bank, tag, s, n, limit, unary=None):
    """Fit a marginal network first and the conditional joint field second."""
    indices, swaps = flow(tag, s, n, len(bank))
    torch.manual_seed(s)
    net = (Unary() if unary is None else Bipartite(tag, "distance")).cuda()
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(net.parameters(), weight_decay=0.01)
    for k, idx in enumerate(indices[:limit], 1):
        optimizer.param_groups[0]["lr"] = (
            0.003
            * min(k / 60, 1.0)
            * (0.07 + 0.93 * (1 + math.cos(math.pi * max(k - 60, 0) / (n - 60))) * 0.5)
        )
        optimizer.zero_grad(set_to_none=True)
        x, action, y = [
            torch.stack(values).cuda() for values in zip(*(bank[i] for i in idx))
        ]
        y = y.float()
        swap = torch.as_tensor(swaps[k - 1], device="cuda")
        q = torch.where(swap[:, :1].bool(), swap[:, 1:], action)
        if unary is None:
            loss = bce(net(x), y).mean()
        else:
            p = unary(x)
            private, shared = laws(p, *net(x, p))
            mass, cond = given(private, shared, q, tags(y.gather(1, q)))
            loss = bce(cond, y).mean() - mass.clamp_min(1.0e-13).log().mean() / 4
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 4.0, error_if_nonfinite=True
        )
        optimizer.step()
        with torch.no_grad():
            for v, j in zip(ema.parameters(), net.parameters()):
                v.lerp_(j, max(0.008, 2.0 / (k + 2)))
        if k == 1 or k % 300 == 0:
            print(type(net).__name__, k, loss.item(), norm.item(), flush=True)
    return ema, len(indices[:limit])


def train(cfg: dict, data: Path, output: Path, parent: Path, max_steps: int | None):
    if cfg["device"] != "cuda":
        raise ValueError("Auxiliary training requires CUDA")
    torch.backends.cudnn.allow_tf32 = False
    engine, base, signature = load_model(parent, "cuda")
    s = cfg["seed"]
    if base["seed"] != s:
        raise ValueError("Use the same seed as the frozen parent")
    if (
        base["method"] == "plane_g"
        and base["arch"] == "r50"
        and base["policy"] == "strict"
    ):
        tag = {"qata": "qatas", "mos": "moss"}[base["tag"]]
        rows = range(3362 if tag == "qatas" else 2004)
    elif (
        base["method"] == "setgeo"
        and base["refit"]
        and tuple(base["shape"]) == (24, 32, 32)
    ):
        tag = "rex"
        rows = volumes.records(data, "fit", "tune")
        if len(rows) != 1502:
            raise ValueError("Expected the full ReX refit split")
    else:
        raise ValueError(
            "Use a strict ResNet-50 PlaneG or full ReX SetGeometry checkpoint"
        )
    output.mkdir()
    binding = {"parent_sha": signature, "seed": s, "diagnostic": max_steps is not None}

    def save(name, step, **payload):
        path = output / (name + ".pt")
        torch.save(dict(**binding, step=step, **payload), path)
        with path.open("rb") as stream:
            binding[name + "_sha"] = hashlib.file_digest(stream, "sha256").hexdigest()

    old, steps = fit_decoder(engine, data, tag, rows, s, max_steps)
    save("o0", steps, weights={name: old.state_dict()[name] for name in HEAD})
    if tag == "rex":
        from training.shape import fit

        shape, steps = fit(data, rows, engine, old, s, max_steps)
        save("shape", steps, model=shape.state_dict())
    else:
        size = 4 * len(rows)
        bank = [None] * size
        groups = set()
        for n in (1800, 3000):
            groups.update(np.unique(flow(tag, s, n, size)[0][:max_steps] // 64))
        for start, state, target, _ in features(data, tag, engine, rows, groups):
            block = histories(state, old, target)
            tensors = [x.flatten(0, 1).cpu() for x in block]
            bank[4 * start : 4 * start + len(tensors[0])] = list(zip(*tensors))
        unary, steps = fit_hazard(bank, tag, s, 1800, max_steps)
        save("unary", steps, model=unary.state_dict())
        distance, steps = fit_hazard(bank, tag, s, 3000, max_steps, unary)
        save("distance", steps, model=distance.state_dict())
