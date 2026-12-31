"""Single-reference and symmetric paired training in native 3D windows."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from datasets.volumes import batch, cases_for, load, records
from models.geometry import (
    Inputs,
    SetGeometry,
    center_of,
    geometry_loss,
    spatial,
)
from models.paired import PairedNet, paired_loss
from training.schedule import lr_at, update_ema


def windows(samples, shape, mode):
    return tuple(np.stack(v) for v in zip(*(s.window(mode, shape) for s in samples)))


def dev_score(net, inputs, samples, records, cfg):
    """Transient scalar-only development diagnostic, never a checkpoint selection on test data."""
    net.eval()
    means = {}
    size = tuple(cfg["shape"])
    with torch.inference_mode():
        for mode in ["central", "random0"]:
            stats = {}
            v = []
            for start in range(0, len(samples), cfg["batch"]):
                part = samples[start : start + cfg["batch"]]
                x, y = inputs(windows(part, size, mode))
                p = net(x)[:, 0].sigmoid()
                a = (p >= 0.5).float()
                pos = a.sum((1, 2, 3)).cpu().numpy()
                hit = (a * y).sum((1, 2, 3)).cpu().numpy()
                for j, s in enumerate(part):
                    score = float(2 * hit[j] / (pos[j] + len(s.fg)))
                    stats.setdefault(records[start + j]["patient"], []).append(score)
                    v.append(score)
            means[mode] = [
                round(float(np.mean([np.mean(t) for t in stats.values()])), 6),
                round(float(np.mean(v)), 6),
            ]
    return means


def batch_symmetric(dataset, n, shape, seed, step):
    """Each unlabelled CT crop is fixed by the answering annotation's single location.
    Each selected pair contributes both directions; label multiplicities are identical.
    """
    assert n % 2 == 0
    g = np.random.default_rng([seed, step, 803])
    rows = []
    for i in g.integers(0, len(dataset), size=n // 2):
        pair = dataset[i]
        a, b = g.choice(len(pair), size=2, replace=False)
        flip = 2 * g.integers(0, 2, size=3, dtype=np.int32) - 1
        swap = g.random() < 0.5
        for source, target in [(a, b), (b, a)]:
            sa, sb = (pair[source].source, pair[target].source)
            assert (
                sa.key != sb.key
                and np.array_equal(sa.low, sb.low)
                and np.array_equal(sa.full, sb.full)
            )
            click = sa.point("train", g)
            x = sa.image(click, shape, flip)
            y = sa.reference(click, shape, flip)
            other = sb.reference(click, shape, flip)
            sp = sa.spacing
            if swap:
                x, y, other, sp = (
                    x.swapaxes(1, 2),
                    y.swapaxes(1, 2),
                    other.swapaxes(1, 2),
                    sp[[0, 2, 1]],
                )
            assert y[tuple(np.asarray(shape) // 2)] == 1
            rows.append((x, y, sp, other))
    return tuple(np.stack(v) for v in zip(*rows))


def train(
    cfg: dict, data: Path, output: Path, parent: Path | None, max_steps: int | None
):
    """EMA at the fixed endpoint. A paired update uses both directions of each pair."""
    paired = cfg["method"] == "paired"
    device = cfg["device"]
    shape = tuple(cfg["shape"])
    inputs = Inputs(shape, device, cfg["kind"])
    if paired:
        initial = torch.load(parent, map_location="cpu", weights_only=True)
        cfg["parent_cfg"] = initial["cfg"]
        cfg["diagnostic"] = cfg.get("diagnostic", False) or initial["cfg"].get(
            "diagnostic", False
        )
        assert (
            initial["cfg"]["method"] == "setgeo"
            and initial["cfg"]["seed"] == cfg["seed"]
        )
        base = SetGeometry(initial["cfg"])
        base.load_state_dict(initial["ema"])
        net = PairedNet(cfg).to(device)
        net.base.load_state_dict(base.state_dict())
        net.base.to(memory_format=torch.channels_last_3d).requires_grad_(False).eval()
        groups = ["pairfit", "pairval"]
    else:
        net = SetGeometry(cfg).to(device, memory_format=torch.channels_last_3d)
        groups = (
            [cfg["group"]]
            if "group" in cfg
            else ["fit", "tune"]
            if cfg["refit"]
            else ["fit"]
        )
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=cfg["lr"],
        weight_decay=0.001 if paired else 0.0003,
        fused=device == "cuda",
    )
    rows = records(data, *groups)
    samples = [cases_for(data, r) if paired else load(data, r)[0] for r in rows]
    validation = (
        {"fit": "tune", "kits_train": "kits_val", "amos_ct_train": "amos_ct_val"}.get(
            groups[0]
        )
        if len(groups) == 1
        else None
    )
    if validation:
        valrows = records(data, validation)
        assert not {r["patient"] for r in rows} & {r["patient"] for r in valrows}
        valset = [load(data, r)[0] for r in valrows]
    if groups == ["amos_mri_train"]:
        # The in-domain run monitors the first 30 training targets only.
        validation = "monitor"
        valrows, valset = rows[:30], samples[:30]
    stop = min(cfg["steps"], max_steps or cfg["steps"])
    for step in range(1, stop + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg["steps"], cfg["lr"])
        draw = (batch_symmetric if paired else batch)(
            samples, cfg["batch"], shape, cfg["seed"], step
        )
        x, y = inputs(draw[:3], True)
        xyz = spatial(inputs, torch.from_numpy(draw[2]).to(device).float())
        opt.zero_grad(set_to_none=True)
        if paired:
            other = torch.from_numpy(draw[3]).to(device).float()
            same_loss, other_loss = paired_loss(
                net, x, y, other, xyz, center_of(shape), cfg, step
            )
            loss = same_loss + other_loss
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = geometry_loss(net, x, y, xyz, cfg, step)
        loss.backward()
        for module in (net.same, net.other) if paired else (net,):
            torch.nn.utils.clip_grad_norm_(
                module.parameters(), 5.0 if paired else 8.0, error_if_nonfinite=True
            )
        opt.step()
        beta = min(0.985 if paired else 0.993, 1.0 - 3.0 / (step + 3))
        if paired:
            for name in ("same", "other"):
                update_ema(getattr(ema, name), getattr(net, name), beta)
        else:
            update_ema(ema, net, beta)
        if step % cfg.get("every", 1000) == 0 or step == stop:
            stats = dev_score(ema, inputs, valset, valrows, cfg) if validation else {}
            print(step, loss.detach().item(), stats, flush=True)
    torch.save({"cfg": cfg, "ema": ema.state_dict(), "step": stop}, output)
