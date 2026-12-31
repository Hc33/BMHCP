"""Reproducible initialization and warmup-cosine scheduling."""

from __future__ import annotations

import math
import random

import numpy as np
import torch


def setup(dev, seed, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if dev == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.manual_seed_all(seed)


def lr_at(t, end, rate):
    warm = min(end // 8, 300)
    if t < warm:
        return rate * (0.12 + 0.88 * t / warm)
    return rate * (
        0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (t - warm) / (end - warm)))
    )


def update_ema(ema, model, beta):
    with torch.no_grad():
        torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - beta)
