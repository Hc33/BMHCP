"""ImageNet initialization, foreground validation and frozen-anchor response training."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import torch
from torchvision import models

from datasets.planes import augment, counts, get_inputs, load, reduce_counts
from datasets.volumes import key
from inference.session import PlaneSession
from models.plane import PlaneG, UNet, ask_loss, inference_options, unet_loss, views
from training.schedule import lr_at


def optimizer(net, cfg):
    groups = []
    for encoder in (True, False):
        for decay in (True, False):
            ps = [
                v
                for k, v in net.named_parameters()
                if v.requires_grad
                and k.startswith("encoder.") == encoder
                and ((v.ndim >= 2) == decay)
            ]
            if ps:
                groups.append(
                    {
                        "params": ps,
                        "lr": 0.0,
                        "lr_factor": cfg["mult"] if encoder else 1.0,
                        "weight_decay": 0.012 if decay else 0.0,
                    }
                )
    assert sum(len(g["params"]) for g in groups) == sum(
        x.requires_grad for x in net.parameters()
    )
    return torch.optim.AdamW(groups, fused=cfg["device"] == "cuda")


@torch.no_grad()
def ema_update(dest, src, beta):
    torch._foreach_lerp_(list(dest.parameters()), list(src.parameters()), 1.0 - beta)
    for a, b in zip(dest.buffers(), src.buffers(), strict=True):
        if not a.is_floating_point():
            a.copy_(b)
        else:
            a.lerp_(b, 1.0 - beta)


def rescale(x, size):
    return (
        x
        if x.shape[-1] == size
        else torch.nn.functional.interpolate(
            x, (size, size), mode="bilinear", align_corners=False
        )
    )


@torch.inference_mode()
def validate(net, data, cfg):
    net.eval()
    old = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    out = []
    for i in range(0, len(data), cfg["batch"]):
        ix = slice(i, i + cfg["batch"])
        x = rescale(get_inputs(data.x[ix]), cfg["size"])
        z = net(
            x,
        )[0]
        p = rescale(z, 224).sigmoid()
        target = data.y[ix]
        assert target.shape[-1] == 224
        out.append(counts(p, target))
    torch.backends.cudnn.allow_tf32 = old
    return reduce_counts(torch.cat(out, 0).cpu().numpy())


def monitor_indices(dataset, n):
    return sorted(
        sorted(
            range(len(dataset)),
            key=lambda i: key("qm|monitor|" + dataset.rows[i]["id"]),
        )[:n]
    )


@torch.inference_mode()
def progress(net, data, ix, cfg):
    old = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    net.eval()
    res = defaultdict(list)
    batch = cfg["batch"]
    for j in range(0, len(ix), batch):
        index = ix[j : j + batch]
        x = get_inputs(data.x[index])
        y = data.y[index]
        opt = inference_options(cfg["tag"])
        opt.update(
            limit=cfg["limit"], temp=cfg["temp"], basis=min(512, cfg["limit"]), pool=32
        )
        dlg = PlaneSession([views(net, x)], **opt)
        res[0].append(counts(dlg.prob().view_as(y), y))
        for t in range(1, 9):
            q = dlg.query("block_4_div")
            answer = y.flatten(1).gather(1, q)
            dlg.answer(answer.float())
            if t in (4, 8):
                res[t].append(counts(dlg.prob().view_as(y), y))
    torch.backends.cudnn.allow_tf32 = old
    stats = {
        f"i{k}": reduce_counts(torch.cat(v).cpu().numpy())["miou"]
        for k, v in sorted(res.items())
    }
    stats["score"] = 0.25 * stats["i0"] + 0.25 * stats["i4"] + 0.5 * stats["i8"]
    return stats


def train(
    cfg: dict, data: Path, output: Path, parent: Path | None, max_steps: int | None
):
    """Train the anchor by epoch, or select the response field by validation dialogue."""
    response = cfg["method"] == "plane_g"
    device = cfg["device"]
    if response:
        anchor = torch.load(parent, map_location="cpu", weights_only=True)
        for field in ("tag", "seed", "policy", "arch", "size"):
            assert cfg[field] == anchor["cfg"][field]
        cfg["diagnostic"] = cfg.get("diagnostic", False) or anchor["cfg"].get(
            "diagnostic", False
        )
        net = PlaneG(cfg)
        net.load_anchor(anchor["state"])
    else:
        enum = (
            models.ResNet50_Weights
            if cfg["arch"] == "r50"
            else models.ConvNeXt_Tiny_Weights
        )
        weights = (
            enum.DEFAULT.get_state_dict(check_hash=True)
            if parent is None
            else torch.load(parent, map_location="cpu", weights_only=True)
        )
        net = UNet(cfg, weights)
    net.to(device, memory_format=torch.channels_last)
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = optimizer(net, cfg)
    trainset = load(data, cfg["tag"], "Train", device, policy=cfg["policy"])
    validation = load(data, cfg["tag"], "Val", device, policy=cfg["policy"])
    assert not {r["id"] for r in trainset.rows} & {r["id"] for r in validation.rows}
    batch_size = cfg["batch"]
    period = cfg["period"] if response else len(trainset) // batch_size
    total = cfg["steps"] if response else period * cfg["epochs"]
    monitor = monitor_indices(validation, cfg["monitor"]) if response else None
    best = -1.0
    net.train()
    stop = min(max_steps or total, total)
    for step in range(1, stop + 1):
        if response:
            index = torch.randint(len(trainset), (batch_size,), device=device)
        else:
            offset = (step - 1) % period * batch_size
            if offset == 0:
                order = torch.randperm(len(trainset), device=device)
            index = order[offset : offset + batch_size]
        x = get_inputs(trainset.x.index_select(0, index))
        y = trainset.y.index_select(0, index).float()
        x, y, _ = augment(x, y, cfg)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, total, cfg["lr"]) * group["lr_factor"]
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            prediction = net(x)
        loss = (
            cfg["weight"] * ask_loss(net, x, prediction, y, cfg, step)
            if response
            else unet_loss(prediction, y)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        ema_update(ema, net, min(0.992 if response else 0.994, 1.0 - 3.0 / (step + 3)))
        if step % period == 0 or step == stop:
            stats = (
                progress(ema, validation, monitor, cfg)
                if response
                else validate(ema, validation, cfg)
            )
            score = stats["score" if response else "miou"]
            print(step, loss.detach().item(), stats, flush=True)
            if score > best:
                best = score
                torch.save(
                    {
                        "state": ema.state_dict(),
                        "cfg": cfg,
                        "step": step,
                        "validation": stats,
                    },
                    output,
                )
