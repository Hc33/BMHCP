"""ReX fit-only template discovery and augmented shape-reader training."""

import copy
import math
from collections import Counter, defaultdict
from types import SimpleNamespace as NS

import numpy as np
import torch

from datasets.volumes import cases_for, grid
from inference.auxiliary import local
from inference.dialogue import volume
from inference.multiview import force, proposal
from models import shape
from models.geometry import gather
from training.auxiliary import seed


def canonical(mask):
    a, b = np.where(mask)
    crop = mask[a.min() : 1 + a.max(), b.min() : 1 + b.max()]
    return min(
        (v.shape, np.packbits(v).tobytes())
        for u in [crop, crop.T]
        for v in [u, u[::-1], u[:, ::-1], u[::-1, ::-1]]
    )


def decode(key):
    a, v = key
    return np.unpackbits(np.frombuffer(v, dtype=np.uint8))[: np.prod(a)].reshape(a)


def primitives(cases, rows):
    """Learn the four frequent square slice templates from the fit split alone."""
    counts = Counter()
    patients = defaultdict(set)
    examples = {}
    for case, row in zip(cases, rows, strict=True):
        if row["group"] != "fit":
            continue
        crop = case.source.reference(case.source.point("random0"), (24, 32, 32))
        for mask in crop[crop.any((1, 2))]:
            key = canonical(mask)
            counts[key] += 1
            patients[key].add(row["patient"])
            if key not in examples:
                y, x = np.where(mask)
                examples[key] = mask[
                    y.min() : 1 + y.max(), x.min() : 1 + x.max()
                ].copy()
    chosen = [
        key
        for key, count in counts.most_common()
        if len(patients[key]) >= 5
        and count > 10
        and key[0][0] == key[0][1]
        and key[0][0] % 2
        and canonical(decode(key)) == key
        and decode(key).sum() < np.prod(key[0])
    ][:4]
    kernels = torch.zeros(4, 11, 11)
    for i, key in enumerate(chosen):
        n = key[0][0]
        offset = 5 - n // 2
        kernels[i, offset : offset + n, offset : offset + n] = torch.tensor(
            examples[key]
        )
    if kernels.sum((1, 2)).tolist() != [17, 33, 57, 89]:
        raise ValueError(
            "Unexpected training templates. Check ReX preprocessing and fit split."
        )
    return kernels


def crop(case, epoch):
    image = case.source
    size = (24, 32, 32)
    rng = np.random.default_rng(seed("generate", epoch, case.token))
    loc = image.point("random", rng)
    sign = rng.integers(0, 2, 3, dtype=np.int32) * 2 - 1
    ct = image.image(loc, size, flip=sign)
    y = image.reference(loc, size, flip=sign)
    sp = image.spacing
    pos = (image.low + loc)[:, None, None, None] + grid(size) * sign[
        :, None, None, None
    ]
    visible = ((pos >= 0) & (pos < image.full[:, None, None, None])).all(0)
    swap = rng.uniform() < 0.5
    if swap:
        ct = ct.transpose(0, 2, 1)
        y = y.transpose(0, 2, 1)
        sp = sp[[0, 2, 1]]
        visible = visible.transpose(0, 2, 1)
    return (
        ct,
        y.flatten(),
        sp.astype(np.float32),
        visible.flatten(),
        len(image.fg),
        swap,
    )


@torch.no_grad()
def build_batch(cases, epoch, engine):
    """Generate one training block in the original batch order, alternating BR and ESC."""
    ct, truth, spacing, vis, mass, swap = map(
        np.stack, zip(*(crop(c, epoch) for c in cases))
    )
    state = volume(engine.encode(ct, spacing, torch.as_tensor(vis, device="cuda")))
    target = torch.as_tensor(truth, device="cuda")
    for _ in range(2):
        query = proposal(state, "R" if epoch % 2 == 0 else "E")
        answer = target.gather(1, state.indices.gather(1, query))
        force(state, query, answer.float())
    data = {
        "raw": ct,
        "truth": truth,
        "sp": spacing,
        "vis": vis,
        "mass": mass,
        "swap": swap,
        "ix": state.indices.cpu().numpy().astype(np.uint16),
        "q": torch.cat(state.asked, 1).cpu().numpy(),
        "bit": torch.cat(state.answered, 1).cpu().numpy(),
    }
    return [{k: v[i] for k, v in data.items()} for i in range(len(cases))]


def input3(hu, sp, grid):
    d2 = (grid.square()[None] * sp.square()[:, :, None, None, None]).sum(1)
    return torch.stack(
        [
            ((hu + 400) / 600).clamp(-1, 1),
            ((hu + 100) / 350).clamp(-1, 1),
            (-d2 / 8.0).exp(),
            (torch.log1p(d2) * 0.32 - 1).clamp(-1, 1.5),
        ],
        1,
    ).contiguous(memory_format=torch.channels_last_3d)


def objective(v, p, y, vol, ix):
    score = (2 * (v * y).sum(1) + 1.0) / (v.sum(1) + vol + 1.0)
    mse = (v - y).square().gather(1, ix).sum(1) / (16 + y.gather(1, ix).sum(1))
    return ((1.0 - score + 0.5 * mse).mean(), score.mean(), mse.mean())


def schedule(k, n):
    return min(k / 200.0, 1.0) * (
        0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * max(0, k - 200) / (n - 200)))
    )


@torch.no_grad()
def fresh(e, o, data):
    x = input3(data.raw, data.sp, e.inputs.offsets)
    y = e.net(x)
    b = y.flatten(2)
    ct = x[:, 0].flatten(1)
    g = (b[:, 0] / 1.4).sigmoid().masked_fill(~data.vis, 0.0)
    g[:, 12 * 1024 + 16 * 32 + 16] = 1.0
    a = data.ix
    xyz = e.inputs.offsets.flatten(1)[None] * data.sp[:, :, None]
    st = o.states(gather(b, a), ct.gather(1, a), gather(xyz, a))
    loc = local(a, data.q)
    msg = o.merge(*o.edges(st, loc), data.bit)
    mem = torch.zeros_like(msg[:, :, :1])
    for v in msg.split(1, 2):
        mem = o.append(mem, v)
    offset = o.logits(st, mem).squeeze(2) / 1.4
    return (shape.maps(x, y, data.sp, a, data.q, data.bit, offset), g)


def fit(data, rows, engine, old, s, limit):
    cases = [cases_for(data, r)[0] for r in rows]
    templates = primitives(cases, rows)
    n = 4800
    rng = np.random.default_rng(seed("paired_path", s))
    size = 12 * len(rows)
    indices = np.concatenate([rng.permutation(size) for _ in range(n * 8 // size + 1)])[
        : n * 8
    ].reshape(n, 8)
    lengths = rng.choice([4, 8], size=n, p=[0.4, 0.6])
    blocks = {(i // len(rows), i % len(rows) // 16) for i in indices[:limit].ravel()}
    bank = {}
    for epoch, batch in sorted(blocks):
        start = 16 * batch
        for i, item in enumerate(build_batch(cases[start : start + 16], epoch, engine)):
            bank[epoch * len(rows) + start + i] = item
    torch.manual_seed(s)
    model = shape.Shape(templates).cuda()
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
    for k, idx in enumerate(indices[:limit], 1):
        batch = NS(
            **{
                name: torch.as_tensor(
                    np.stack([bank[i][name] for i in idx]), device="cuda"
                )
                for name in bank[idx[0]]
            }
        )
        batch.q = batch.q[:, : lengths[k - 1]]
        batch.bit = batch.bit[:, : lengths[k - 1]]
        batch.ix = batch.ix.long()
        batch.raw = batch.raw.float()
        y = batch.truth.float()
        obs, prior = fresh(engine, old, batch)
        raw = torch.logit(prior.clamp(0.0001, 0.9999))
        optimizer.param_groups[0]["lr"] = 0.0015 * schedule(k, n)
        optimizer.zero_grad(set_to_none=True)
        result = model(obs, raw, batch.swap)
        loss, _ = shape.loss(y, result, model.kernel, batch.swap, batch.ix)
        for mode in shape.ROUTES:
            pred = prior.scatter(1, batch.ix, result.out[mode]).scatter(
                1, batch.q, batch.bit
            )
            loss = loss + objective(pred, prior, y, batch.mass.float(), batch.ix)[0]
        loss.backward()
        for head in model.outputs:
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
        trunk = [
            v for name, v in model.named_parameters() if not name.startswith("outputs.")
        ]
        torch.nn.utils.clip_grad_norm_(trunk, 2.0, error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            for v, u in zip(ema.parameters(), model.parameters()):
                v.lerp_(u, max(0.005, 1.0 / k))
        if k == 1 or k % 100 == 0:
            print("Shape", k, loss.item(), flush=True)
    return ema, len(indices[:limit])
