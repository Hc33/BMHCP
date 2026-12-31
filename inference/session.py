"""Interaction state, candidate filtering, stratified integration and greedy determinant pivots."""

from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from models.geometry import (
    EPS,
    Dialogue,
    Inputs,
    center_of,
    gather,
    spatial,
)


def choose_candidates(p, known, pool, style="top"):
    merit = (p * (1.0 - p)).masked_fill(known, -1.0)
    n = min(pool, merit.shape[1])
    if style == "top":
        return merit.topk(n, dim=1).indices
    if style.startswith("cover"):
        mult = int(style[5:] or "4")
        width = min(n * mult, merit.shape[1])
        k = n // 2
        ranks = merit.topk(width, dim=1).indices
        extra = torch.linspace(k, width - 1, n - k, device=p.device).round().long()
        return torch.cat((ranks[:, :k], ranks.index_select(1, extra)), dim=1)
    raise ValueError(style)


def mean(values):
    return values[0] if len(values) == 1 else torch.stack(values).mean(0)


class Committee(Dialogue):
    """Same question support across all network and query-policy comparisons."""

    def __init__(
        self,
        contexts,
        temp=1.4,
        limit=1024,
        pool=48,
        noise=0.0,
        candidate="top",
        chunk=64,
    ):
        ctx = contexts[0]
        self.contexts = contexts
        self.candidate = candidate
        self.chunk = chunk
        self.temp = temp
        self.members = []
        for x in contexts:
            assert x.engine.shape == ctx.engine.shape and x.engine.method == "setgeo"
            self.members.append(x.dialogue("net", temp, limit, pool, noise))
        p = mean([m.start for m in self.members])
        super().__init__(p, None, ctx.xyz, ctx.center, ctx.visible, limit, pool, noise)
        for m, x in zip(self.members, contexts, strict=True):
            m.indices = self.indices
            m.xyz = self.xyz
            m.cur = m.start.gather(1, self.indices)
            m.st = m.net.states(
                gather(x.outputs.flatten(2), self.indices),
                x.x[:, 0].flatten(1).gather(1, self.indices),
                self.xyz,
            )
            m.known = self.known
        self.query_prob = None
        self.query_global = None
        self.last_candidates = None
        self.last_values = None

    def proposals(self):
        return choose_candidates(self.cur, self.known, self.pool, self.candidate)

    def predict_questions(self, q):
        results = [m.branches(q) for m in self.members]
        return (mean([r[2] for r in results]), mean([r[3] for r in results]))

    def answer(self, bit):
        q = self.pending
        for m in self.members:
            m.pending = q
            m.answer(bit)
        self.cur = mean([m.cur for m in self.members])
        self.known = self.members[0].known
        self.min_d = self.members[0].min_d
        self.asked.append(self.indices.gather(1, q))
        self.answered.append(bit)
        self.pending = None


def pivots(gram, legal, n, ratio=0.05):
    """Greedy log det(I+G_S/ridge) by Schur complements, batched over images."""
    assert 0 < ratio and n <= gram.shape[1] and (gram.shape[1] == gram.shape[2])
    _b, m, _ = gram.shape
    mask = legal.clone()
    scale = gram.diagonal(dim1=1, dim2=2).amax(1).clamp_min(1e-09)
    ridge = (scale * ratio)[:, None, None]
    h = gram + torch.eye(m, device=gram.device, dtype=gram.dtype)[None] * ridge
    selected = []
    for _ in range(n):
        diag = h.diagonal(dim1=1, dim2=2)
        merit = gram.diagonal(dim1=1, dim2=2) if not selected else diag
        k = merit.masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
        y = h.gather(2, k[:, None, :].expand(-1, m, -1))
        t = diag.gather(1, k).clamp_min(1e-14).unsqueeze(-1)
        h = h - y * y.transpose(1, 2) / t
        mask.scatter_(1, k, False)
        selected.append(k)
    return torch.cat(selected, 1)


class BlockCommittee(Committee):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.committed = deque()
        self.pending = None
        self.rounds = 0
        self.plan = []

    def query(self, name, uniform=None):
        assert self.pending is None
        key, n, kind = name.split("_")
        assert key == "block"
        if not self.committed:
            self.rounds += 1
            selection = self.select(kind, int(n))
            self.plan.append(selection.clone())
            self.committed.extend(selection.split(1, dim=1))
        self.pending = self.committed.popleft()
        return self.indices.gather(1, self.pending)


@lru_cache(maxsize=48)
def strata(n, take, qsize, device):
    """Integrate over candidate sites plus distinct ranks of the remaining uncertainty list.
    Remaining cells have disjoint integer rank intervals and one centre each.
    The quadrature is deterministic. It need not be an unbiased estimator.
    """
    assert qsize <= take <= n
    if take == n:
        points = np.arange(n, dtype=np.int64)
        weights = np.ones(n, dtype=np.float32)
    else:
        keep = max(take // 4, qsize)
        assert keep + 2 <= take
        m = (take - keep) // 2
        split = max(keep + m, min(n - (take - keep - m), round(np.sqrt(keep * n))))
        a = np.linspace(keep, split, m + 1).round().astype(np.int64)
        b = np.linspace(split, n, take - keep - m + 1).round().astype(np.int64)
        edges = np.concatenate([np.arange(keep), a[:-1], b])
        weights = np.diff(edges).astype(np.float32)
        points = (edges[1:] + edges[:-1] - 1) // 2
    assert (
        weights.shape == points.shape == (take,)
        and np.all(weights > 0)
        and (weights.sum() == n)
    )
    assert np.all(points[:qsize] == np.arange(qsize)) and len(np.unique(points)) == take
    return (
        torch.as_tensor(points[qsize:] - qsize, device=device),
        torch.as_tensor(weights, device=device),
    )


def select_rows(x, ix):
    if x.ndim == 2:
        return x.gather(1, ix)
    index = ix.view(ix.shape + (1,) * (x.ndim - 2)).expand((-1, -1) + x.shape[2:])
    return x.gather(1, index)


def reduce_session(original, ix):
    """Reuse exact member state at each selected sample. No layer pools over sites."""
    m = copy(original)
    m.st = {
        k: gather(v, ix) if k == "xyz" else select_rows(v, ix)
        for k, v in original.st.items()
    }
    for name in ["cur", "known", "obs", "mem", "indices"]:
        setattr(m, name, select_rows(getattr(original, name), ix))
    m.xyz = m.st["xyz"]
    return m


class Impact(BlockCommittee):
    def __init__(self, *a, basis=0, **kw):
        super().__init__(*a, **kw)
        self.basis = int(basis or self.limit)
        assert 0 < self.basis <= self.limit
        self.qscore = None

    def differences(self, q):
        """Return foreseen branches, the old probability and rank weights."""
        if self.basis == self.limit:
            yy, nn = zip(
                *(self.predict_questions(part) for part in q.split(self.chunk, dim=1))
            )
            return (
                torch.cat(yy, dim=2),
                torch.cat(nn, dim=2),
                self.cur,
                torch.ones_like(self.cur[0]),
            )
        base = self.cur * (1.0 - self.cur)
        base = base.masked_fill(self.known, -1.0).scatter(1, q, -2.0)
        points, weights = strata(self.limit, self.basis, q.shape[1], self.cur.device)
        ix = torch.cat(
            [q, base.argsort(dim=1, descending=True).index_select(1, points)], dim=1
        )
        members = [reduce_session(m, ix) for m in self.members]
        pos = torch.arange(q.shape[1], device=q.device)[None].expand_as(q)
        up, down = ([], [])
        for part in pos.split(self.chunk, dim=1):
            pairs = [m.branches(part) for m in members]
            up.append(mean([y[2] for y in pairs]))
            down.append(mean([y[3] for y in pairs]))
        return (
            torch.cat(up, dim=2),
            torch.cat(down, dim=2),
            self.cur.gather(1, ix),
            weights,
        )

    def value(self, q):
        yes, no, _, w = self.differences(q)
        prob = self.cur.gather(1, q)
        var = prob * (1.0 - prob)
        e = self.noise
        den = (e + (1.0 - 2.0 * e) * prob) * (1.0 - e - (1.0 - 2.0 * e) * prob)
        drift = (yes - no) * (var * (1.0 - 2.0 * e))[:, None]
        v = drift * torch.sqrt(w[None, :, None] / den.clamp_min(EPS)[:, None])
        s = (drift.square() * w[None, :, None]).sum(1) / den.clamp_min(EPS)
        return s, v

    def select(self, style, n):
        """The validation protocol commits four sites before observing any replies."""
        if style != "div" or n != 4:
            raise ValueError("Expected a four-point response-contrast batch")
        q = self.proposals()
        score, vectors = self.value(q)
        gram = vectors.transpose(1, 2).bmm(vectors)
        gram.diagonal(dim1=1, dim2=2).copy_(score)
        legal = ~self.known.gather(1, q)
        return q.gather(1, pivots(gram, legal, n, 0.05))


class PlaneSession(Impact):
    def __init__(self, contexts, **options):
        super().__init__(contexts, **options)
        for m in [self, *self.members]:
            m.min_d.fill_(torch.inf)
        self.pending = None

    def query(self, name, uniform=None):
        assert self.pending is None
        return super().query(name, uniform)


@dataclass
class Engine:
    net: torch.nn.Module
    cfg: dict
    model_sha: str
    device: str
    name: str
    inputs: Inputs
    method: str

    @property
    def shape(self):
        return tuple(self.cfg["shape"])

    def encode(self, images, spacing, visible):
        assert images.ndim == 4 and tuple(images.shape[1:]) == self.shape
        assert spacing.shape == (len(images), 3) and (spacing > 0).all()
        assert (
            visible.shape == (len(images), int(np.prod(self.shape)))
            and visible.dtype == torch.bool
        )
        center = center_of(self.shape)
        x, _ = self.inputs((images, np.empty((0,), np.uint8), spacing))
        xyz = spatial(self.inputs, torch.as_tensor(spacing, device=x.device).float())
        o = self.net(x)
        return Context(self, x, xyz, visible, center, o)


@dataclass
class Context:
    engine: Engine
    x: torch.Tensor
    xyz: torch.Tensor
    visible: torch.Tensor
    center: int
    outputs: object

    def dialogue(self, update, temp=1.0, limit=1024, pool=48, noise=0.0):
        assert 0 <= noise < 0.5 and temp > 0 and (limit >= pool)
        return self.engine.net.make_session(self, update, temp, limit, pool, noise)
