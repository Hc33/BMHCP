"""Unary probabilities and oriented shared hazards for the 48 candidate sites."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn


def xyz(ds, ix, spacing):
    H, W = (32, 32) if ds == "rex" else (224, 224)
    x = (ix % W).float() - W // 2
    y = (ix // W % H).float() - H // 2
    z = (ix // (W * H)).float() - (12 if ds == "rex" else 0)
    return (
        torch.stack([z, y, x], -1)
        * spacing[:, None].float()
        / (1 if ds == "rex" else 4)
    )


def design(ds, pos, ct, emb, g0, g, o, sp, mass, step):
    coord = xyz(ds, pos, sp)

    def trans(x):
        return x.float().clamp(-8.0, 8.0)

    a, b, c = map(trans, (g0, g, o))
    m = (mass + 1).log() - (5.0 if ds == "rex" else 8.0)
    other = torch.stack(
        [
            a,
            b,
            c,
            ct,
            torch.log1p(coord.norm(dim=-1)),
            m.expand_as(ct),
            torch.log(sp[:, :1].float()).expand_as(ct),
            torch.full_like(ct, step / 4),
        ],
        2,
    )
    return torch.cat((coord, other, emb.float()), -1)


class Unary(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x):
        base = x[:, :, 5]
        v = x[:, :, 3:]
        a = torch.cat((0.25 * v[:, :, :3], v[:, :, 3:]), -1)
        t = base + self.body(a).squeeze(-1)
        return torch.sigmoid(t).clamp(0.005, 0.995)


class Bipartite(nn.Module):
    """The distance branch retains the original parameter layout and RNG consumption."""

    def __init__(self, ds, typ):
        super().__init__()
        self.kind = typ
        assert typ in ("image", "distance")
        self.radius = 2.5 if ds == "rex" else 3.5
        self.i = nn.Linear(20, 16)
        self.u = nn.Linear(16, 16, bias=False)
        self.v = nn.Linear(16, 16, bias=False)
        self.score = nn.Sequential(nn.Linear(8, 12), nn.SiLU(), nn.Linear(12, 1))
        self.share = nn.Sequential(nn.Linear(16, 12), nn.SiLU(), nn.Linear(12, 1))
        self.scale = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        nn.init.zeros_(self.share[-1].weight)
        nn.init.zeros_(self.share[-1].bias)

    def forward(self, x, p):
        loc = x[:, :, :3]
        a = x[:, :, 3:]

        def diff(v):
            return v[:, :, None] - v[:, None, :48]

        r = diff(loc)
        d2 = r.square().sum(3) / self.radius**2
        z = torch.log1p(d2)
        axis = torch.log1p(r[:, :, :, 0].abs())
        if self.kind == "distance":
            v = F.pad(
                torch.stack([torch.log1p(loc.norm(dim=2)), a[:, :, 6], a[:, :, 7]], -1),
                (0, 17),
            )
            sig = F.silu(self.i(v))
            e = F.pad(torch.stack([z, axis, (-0.5 * d2).exp()], -1), (0, 5))
        else:
            v = torch.cat((0.25 * a[:, :, :3], a[:, :, 3:]), -1)
            sig = F.silu(self.i(v))
            dot = torch.bmm(self.u(sig), self.v(sig[:, :48]).transpose(1, 2)) * 0.25
            dx = diff(x[:, :, 6]).abs()
            dp = diff(p).abs()
            e = torch.stack(
                [
                    z,
                    axis,
                    (-0.5 * d2).exp(),
                    dx,
                    dp,
                    dot.tanh(),
                    diff(x[:, :, 3]).abs() * 0.25,
                    diff(x[:, :, 5]) * 0.25,
                ],
                3,
            )
        alpha = 0.95 * self.share(sig).squeeze(2).sigmoid()
        t = -(0.5 + F.softplus(self.scale)) * z + self.score(e).squeeze(3)
        return (alpha, t.softmax(2))


@lru_cache(None)
def arrays(k, device):
    """Little-endian binary answer codes and the subset inversion matrix."""
    a = torch.arange(1 << k, device=device)
    bits = ((a[:, None] >> torch.arange(k, device=device)) % 2).bool()
    j, s = (a[None], a[:, None])
    tt = torch.where(s | j == (1 << k) - 1, 1 - 2 * (bits[s & j].sum(-1) % 2), 0)
    return (bits, tt.double())


def tags(y):
    return (y.long() * (1 << torch.arange(y.shape[-1], device=y.device))).sum(-1)


def laws(p, alpha, h):
    """Split both polarities into private rates and shared B x 2 x sites x 48 rates."""
    p = p.double()
    h = h.double()
    h = h / h.sum(2, keepdim=True)
    rate = -torch.log(torch.stack([1 - p, p], 1))
    a = rate * alpha.double()[:, None]
    return (rate - a, a[:, :, :, None] * h[:, None])


def pick(v, q):
    return v.gather(
        2,
        q[:, None]
        .view(len(q), 1, -1, *[1] * (v.ndim - 3))
        .expand(-1, 2, -1, *v.shape[3:]),
    )


def terms(d, h, q):
    k = q.size(1)
    bits, T = arrays(k, q.device)
    gp = pick(d, q)
    gs = pick(h, q)
    mass = gp @ bits.double().T
    common = (gs[:, :, None] * bits.double()[None, None, :, :, None]).amax(3)
    miss = (-(mass + common.sum(3))).exp()
    return (bits, T, mass, common, miss)


def given(d, h, q, outcome):
    bits, T, v, c, r = terms(d, h, q)
    w = torch.stack((T.T[outcome], T.T[(1 << q.size(1)) - 1 - outcome]), 1)
    pst = (r * w).sum(2)
    m = pst.mean(1)
    s = torch.maximum(h[:, :, :, None, :], c[:, :, None, :, :]).sum(-1)
    z = ((-(s + v[:, :, None] + d[:, :, :, None])).exp() * w[:, :, None]).sum(3)
    j = 0.5 * (pst[:, 0, None] - z[:, 0] + z[:, 1])
    return (m, (j / m.clamp_min(1e-14)[:, None]).scatter(1, q, bits[outcome].double()))
