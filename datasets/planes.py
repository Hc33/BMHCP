"""Strict splits and joint image-mask transforms for 2D training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Images:
    x: torch.Tensor
    y: torch.Tensor
    rows: list
    ids: np.ndarray

    def __len__(self):
        return len(self.x)


def get_inputs(x):
    """RGB order. No filenames, scanner information or labels."""
    return x.float().div(255.0)


def augment(x, y, opt):
    """GPU transforms share a grid for masks, images and any spatial prompt representation."""
    n = len(x)
    device = x.device
    u = torch.rand((18, n, 1, 1, 1), device=device)
    is_ct = opt["tag"] == "mos"
    angle = (u[0] * 2 - 1) * (0.3 if is_ct else 0.2)
    scale = 0.8 + u[1] * 0.32 if is_ct else 0.855 + u[1] * 0.24
    flip = torch.where(u[2] < 0.5, -1.0, 1.0)
    sx = flip * scale * (0.952 + u[3] * 0.096)
    sy = scale * (0.952 + u[4] * 0.096)
    a, b = (angle.cos(), angle.sin())
    shift = 0.165 if is_ct else 0.12
    tx = (2 * u[5] - 1.0) * shift
    ty = (2 * u[6] - 1.0) * shift
    affine = torch.cat([a * sx, -b * sy, tx, b * sx, a * sy, ty], 1).reshape(n, 2, 3)
    size = opt["size"]
    grid = F.affine_grid(affine, (n, 1, size, size), align_corners=False)
    x = F.grid_sample(
        x, grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    y = F.grid_sample(
        y, grid, mode="nearest", padding_mode="zeros", align_corners=False
    )
    x = x.clamp(0.0, 1.0).pow(0.8 + 0.45 * u[7])
    x = (x - 0.45) * (0.8 + u[8] * 0.42) + 0.45 + (u[9] - 0.5) * 0.16
    blur = F.avg_pool2d(x, 3, stride=1, padding=1)
    x = x + (x - blur) * ((u[10] - 0.43) * 1.7) * (u[11] < 0.35)
    noise = torch.randn_like(x[:, :1]) * u[12] ** 2 * 0.043
    return ((x + noise).clamp(0.0, 1.0), y, grid)


def counts(p, truth):
    assert p.shape == truth.shape and p.ndim == 4 and (p.shape[1] == 1)
    pp = p > 0.5
    y = truth.bool()
    axes = (1, 2, 3)
    return torch.stack([(pp & y).sum(axes), pp.sum(axes), y.sum(axes)], dim=1)


def reduce_counts(c):
    c = np.asarray(c, np.float64)
    assert (
        c.ndim == 2
        and c.shape[1] == 3
        and np.all(c >= 0)
        and np.all(c[:, 0] <= np.minimum(c[:, 1], c[:, 2]))
    )
    inter, p, n = c.T
    union = p + n - inter
    iou = inter / np.maximum(union, 1.0)
    dice = 2.0 * inter / np.maximum(p + n, 1.0)
    return {
        "n": len(iou),
        "miou": float(iou.mean()),
        "dice": float(dice.mean()),
        "med_iou": float(np.median(iou)),
        "micro_iou": float(inter.sum() / max(1.0, union.sum())),
        "failed_lt25": float((iou < 0.25).mean()),
        "empty_gt": int((n == 0).sum()),
        "empty_pred": int((p == 0).sum()),
    }


def load(
    root: Path, tag: str, split: str, device: str, limit=None, *, policy="strict"
) -> Images:
    folder = root / tag / split
    rows = json.loads((folder / "index.json").read_text())
    if policy not in {"strict", "standard"}:
        raise ValueError(policy)
    selected = (
        json.loads((folder.parent / "strict.json").read_text())[split]
        if policy == "strict"
        else {row["id"] for row in rows}
    )
    indices = np.array([i for i, r in enumerate(rows) if r["id"] in selected])
    assert len(indices) == len(selected) > 0
    indices = indices[:limit]

    def tensor(name):
        raw = np.load(folder / (name + ".npy"), allow_pickle=False, mmap_mode="r")
        assert len(raw) == len(rows) and raw.dtype == np.uint8
        return torch.as_tensor(raw[indices], device=device)

    return Images(tensor("image"), tensor("truth"), [rows[i] for i in indices], indices)
