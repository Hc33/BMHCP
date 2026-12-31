"""Deterministic corruption schedule keyed by sample and replicate, independent of query method."""

from __future__ import annotations

import hashlib

import numpy as np
import torch

from models.geometry import (
    gather,
)


def draw(uid, rep=0):

    def code(s):
        return int.from_bytes(
            hashlib.sha256(f"r3-errors-1|{uid}|{rep}|{s}".encode()).digest()[:8], "big"
        )

    return [code("start") % 8] + [int(10 * code(i) < 2**64) for i in range(8)]


def plan(uids, rep, device):
    return torch.tensor([draw(x, rep) for x in uids], dtype=torch.int64, device=device)


def switches(spec, tape, xyz, coins, radius=3.0):
    assert (
        tape.ndim == 2 and len(xyz) == len(tape) == len(coins) and (coins.shape[1] == 9)
    )
    n = tape.shape[1]
    assert 1 <= n <= 8
    loc = torch.arange(n, device=tape.device)[None]
    first = coins[:, :1]
    if spec == "clean":
        return torch.zeros_like(tape, dtype=torch.bool)
    if spec == "one":
        return loc == first
    if spec == "iid":
        return coins[:, 1 : n + 1].bool()
    if spec == "blob":
        pts = gather(xyz, tape).double()
        source = gather(pts, first.clamp(max=n - 1))
        dist = (pts - source).square().sum(1)
        return (loc >= first) & (dist <= radius * radius)
    raise KeyError(spec)


def coordinates(shape, spacing, device):
    i = np.indices(shape, dtype=np.float64).reshape(len(shape), -1)
    s = np.asarray(spacing, dtype=np.float64)
    assert s.ndim == 2 and s.shape[1] == len(shape) and np.all(s > 0.0)
    return torch.as_tensor(i[None] * s[:, :, None], device=device)


def exclusions(x):
    s = x[..., :24]
    sums = (s.sum(2, keepdim=True) - s).clamp_min(0.0)
    v = x[..., 24:]
    if v.size(2) == 1:
        return torch.cat((sums, torch.zeros_like(v)), -1)
    pair, idx = v.topk(2, dim=2)
    nxt = pair[:, :, :1].expand_as(v).scatter(2, idx[:, :, :1], pair[:, :, 1:2])
    return torch.cat((sums, nxt), -1)


def append(x, t):
    return torch.cat(
        [x[..., :24] + t[..., :24], torch.maximum(x[..., 24:], t[..., 24:])], -1
    )


def corrected(session, locations, answers):
    """Single-error posterior mixture based on leave-one-answer-out logits."""
    a = session.members[0]
    q, b = locations, answers
    positive, negative = a.net.edges(a.st, q)
    omitted = exclusions(a.net.merge(positive, negative, b))
    full = a.net.logits(a.st, a.mem).squeeze(2) / a.temp
    leave = a.net.logits(a.st, omitted) / a.temp
    other = leave.gather(1, q[:, None]).squeeze(1)
    reversed_messages = a.net.merge(positive, negative, 1.0 - b)
    reverse = a.net.logits(a.st, append(omitted, reversed_messages)) / a.temp
    odds = -other * (2.0 * b - 1.0) - 2.1972245773362196
    posterior = torch.cat([torch.zeros_like(odds[:, :1]), odds], 1).softmax(1)
    mix = full.sigmoid() * posterior[:, :1] + (
        reverse.sigmoid() * posterior[:, None, 1:]
    ).sum(2)
    flip = b + (1.0 - 2.0 * b) * posterior[:, 1:]
    invalid = a.known & ~torch.zeros_like(a.known).scatter(1, q, True)
    return session.start.scatter(
        1, session.indices, mix.scatter(1, q, flip).masked_fill(invalid, 0.0)
    )
