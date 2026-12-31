"""Shape prior and conditional volumetric readouts for H-P6 on 24 x 32 x 32 crops."""

import math
from functools import lru_cache
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F
from torch import nn

S = (24, 32, 32)


def corners(ix):
    return torch.stack([ix // 1024 - 12, ix // 32 % 32 - 16, ix % 32 - 16], -1)


@lru_cache(None)
def rgrid(dev):
    return corners(torch.arange(math.prod(S), device=dev)).float()


def maps(image, out, sp, ix, q, y, z):
    """Build 21 prior and 14 feedback channels. q indexes full ZYX, z is the O0 support logit."""
    b = len(y)
    grid = rgrid(ix.device)
    dx = grid[None, :, None] - grid[q][:, None]
    d1 = dx.abs().sum(-1)
    d2 = (dx * sp[:, None, None]).square().sum(3)
    sgn = torch.stack([y, 1.0 - y], 1)
    dist = d2[:, None].masked_fill(~sgn[:, :, None].bool(), 1000000.0).amin(-1)
    qmap = dist.new_zeros(b, 2, math.prod(S))
    qmap.scatter_(2, q[:, None].expand(-1, 2, -1), sgn)
    g = out[:, 0].flatten(1) / 1.4
    a = g.scatter(1, ix, z)
    live = torch.stack(
        [
            a.sigmoid(),
            (a * 0.25).tanh(),
            (a - g).mul(0.25).tanh(),
            a.sigmoid() - g.sigmoid(),
        ],
        1,
    )
    loc = torch.cat(
        [
            qmap,
            torch.exp(-dist),
            torch.exp(-0.125 * dist),
            torch.exp(-0.02 * dist),
            dist.log1p() * 0.2,
        ],
        1,
    )
    spaces = sp.log().clamp(-1.0, 2.0)[:, :, None].expand(-1, -1, g.size(1))
    prior = torch.cat(
        (
            image.flatten(2),
            out[:, 1:].flatten(2).tanh(),
            g.sigmoid()[:, None],
            g.mul(0.25).tanh()[:, None],
            spaces,
        ),
        1,
    )
    assert prior.size(1) == 21 and loc.size(1) == 10
    return NS(
        x=prior.view(b, 21, *S),
        obs=torch.cat((loc, live), 1).view(b, 14, *S),
        d1=d1,
        sgn=sgn,
        seeds=qmap.view(b, 2, *S),
        q=q,
        ix=ix,
        bit=y,
        offset=z,
    )


def block(n, m, k=(3, 3, 3), stride=1):
    return nn.Sequential(
        nn.Conv3d(n, m, k, padding=tuple(i // 2 for i in k), stride=stride, bias=False),
        nn.GroupNorm(4, m),
        nn.SiLU(),
    )


D, H, W = 24, 32, 32
N = H * W
ROOT = (D // 2) * N + (H // 2) * W + W // 2
ROUTES = ["coupled", "local", "unseen", "plain"]


def align(a, swap):
    if swap is None:
        return a
    return torch.where(swap.view(len(a), *[1] * (a.ndim - 1)), a.transpose(-1, -2), a)


def log0(x):
    return x.clamp_min(1.0e-30).log().masked_fill(x == 0, -1.0e5)


def bell(z, y):
    return F.logsigmoid(torch.where(y.bool(), z, -z))


def field(weights, types, center, free, coupling=True):
    # log scores of G, T|G, C|T, p_free. All are normalized here.
    logw = weights.log_softmax(1)
    lp = types.log_softmax(-1)
    if not coupling:
        # Integrate the global variable out separately on each plane, preserving the same prior marginals.
        lp = (lp.exp() * logw.exp()[:, None, :, None]).sum(2, keepdim=True)
        lp = log0(lp)
        logw = logw[:, :1] * 0.0
    return NS(logw=logw, lp=lp, center=center.log_softmax(-1), free=free)


def condition(e, ok, empty, logfree):
    # B,D,G,T. Removed center mass is exactly the probability of violating a specified point.
    valid = e.center.masked_fill(~ok, -1.0e5)
    support = valid.logsumexp(-1)
    center = valid.softmax(-1) * ok
    arg = torch.cat(
        [
            torch.zeros_like(logfree).masked_fill(~empty, -1.0e5)[..., None],
            logfree[..., None],
            support,
        ],
        -1,
    )
    z = e.lp + arg[:, :, None]
    local = z.logsumexp(-1)
    root = e.logw + local.sum(1)
    w = root.softmax(1)
    posterior = z.softmax(-1)
    t = (posterior * w[:, None, :, None]).sum(2)
    pm = center * t[:, :, 2:, None]
    return NS(
        templates=pm,
        type=t,
        root=w,
        loglik=root.logsumexp(1),
        inst=posterior,
        valid=ok,
        center=center,
    )


def conv(x, kernel):
    return F.conv2d(x.reshape(-1, 1, H, W), kernel, padding=5).reshape(len(x), D, 4, N)


def expand(p, kernel):
    return F.conv_transpose2d(p.reshape(-1, 4, H, W), kernel, padding=5).reshape(
        len(p), D, N
    )


def allowed():
    a = torch.ones(7, 6, dtype=torch.bool)
    a[0, 2:] = False
    a[2:, 1] = False
    a[3:, 2:] = torch.eye(4, dtype=torch.bool)
    return a


def evidence(e, q, bit, kernel, swap=None):
    # Make only the caller's answered locations and the known initial locator visible.
    p = torch.zeros_like(e.free).flatten(1)
    pos = align(p.scatter(1, q, bit).view(-1, D, H, W), swap)
    neg = align(p.scatter(1, q, 1.0 - bit).view(-1, D, H, W), swap)
    n = pos.flatten(2).sum(2)
    ok = conv(pos - neg, kernel) > n[:, :, None, None] - 0.5
    logfree = (
        F.logsigmoid(e.free) * pos.flatten(2) + F.logsigmoid(-e.free) * neg.flatten(2)
    ).sum(2)
    return condition(e, ok, n == 0, logfree)


def observations(q, a):
    return torch.cat([q.new_full((len(q), 1), ROOT), q], 1), torch.cat(
        [a.new_ones(len(q), 1), a], 1
    )


def assigned(y, kernel, swap):
    # Supervision, accessed on fit only. Template support must lie entirely in the input window.
    y = align(y.view(-1, D, H, W), swap)
    n = y.sum((2, 3))
    area = kernel.sum((1, 2, 3))
    z = conv(y, kernel)
    eq = (z > area[None, None, :, None] - 0.5) & (
        n[:, :, None, None] == area[None, None, :, None]
    )
    count = eq.flatten(2).float().sum(-1)
    top = eq.flatten(2).float().argmax(-1)
    category = torch.where(count > 0, 2 + top // N, (n > 0).long())
    which = category.amax(1)
    observed = F.one_hot(category, 6).amax(1)
    mixed = observed[:, 2:].sum(-1) > 1
    root = torch.where(
        which < 2,
        0,
        torch.where(observed[:, 1] > 0, 1, torch.where(mixed, 2, which + 1)),
    )
    return root, category, top


class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.module = nn.Sequential(
            nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        nn.init.zeros_(self.module[-1].weight)
        nn.init.zeros_(self.module[-1].bias)

    def forward(self, x, offset):
        return (self.module(x).squeeze(-1) + offset).sigmoid()


class Shape(nn.Module):
    """Condition the global and slice-wise priors on answered voxels, then refine on support."""

    def __init__(self, kernel):
        super().__init__()
        self.encoder = nn.Sequential(
            block(21, 16, (1, 3, 3)), block(16, 16), block(16, 16, (1, 3, 3))
        )
        self.center = nn.Conv3d(16, 4, 1)
        self.free = nn.Conv3d(16, 1, 1)
        nn.init.zeros_(self.free.weight)
        nn.init.zeros_(self.free.bias)
        self.ctx = nn.Sequential(
            nn.Conv1d(35, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(48, 32, 3, padding=1),
            nn.SiLU(),
        )
        self.root = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 7))
        self.leaf = nn.Conv1d(32, 42, 1)
        self.register_buffer("kernel", kernel[:, None].float().contiguous())
        self.register_buffer("legal", allowed())
        self.register_buffer(
            "visible",
            conv(kernel.new_ones(1, D, N), self.kernel)
            > (self.kernel.sum((1, 2, 3))[None, None, :, None] - 0.5),
        )
        self.outputs = nn.ModuleList([Refine() for _ in ROUTES])
        for z in self.outputs[1:]:
            z.load_state_dict(self.outputs[0].state_dict())

    def encode(self, x, raw, swap=None):
        b = len(x)
        u = self.encoder(
            align(x, swap).contiguous(memory_format=torch.channels_last_3d)
        )
        aligned_logits = align(raw.view(-1, D, H, W), swap).flatten(2)
        w = aligned_logits.sigmoid()
        mass = w.sum(-1)
        a = u.flatten(3)
        pooled = torch.cat(
            [
                a.amax(-1),
                (a * w[:, None]).sum(-1) / (mass[:, None] + 0.05),
                torch.stack(
                    [
                        (mass + 0.1).log(),
                        aligned_logits.amax(-1).clamp(-8, 8),
                        w.square().sum(-1).log1p(),
                    ],
                    1,
                ),
            ],
            1,
        )
        c = self.ctx(pooled)
        g = self.root(torch.cat([c.amax(-1), c.mean(-1)], 1))
        t = self.leaf(c).transpose(1, 2).reshape(b, D, 7, 6)
        t = t.masked_fill(~self.legal, -1.0e5)
        free = (aligned_logits + self.free(u).view(b, D, N)).clamp(-6.0, 6.0)
        # Equal center prior in a flat field. Use the mean inside-outside contrast as an initial shape score.
        m = self.center(u).transpose(1, 2).flatten(3)
        loc = m + 0.45 * aligned_logits[:, :, None].clamp(-10.0, 10.0)
        loc = loc.masked_fill(~self.visible, -1.0e5)
        return field(g, t, loc, free)

    def readout(self, obs, e, post, swap):
        s = align(expand(post.templates, self.kernel).view(-1, D, H, W), swap).flatten(
            1
        )
        pp = align(e.free.view(-1, D, H, W), swap).flatten(1).sigmoid()

        def lookup(x):
            return x.gather(1, obs.ix)

        w = post.type.gather(1, (obs.ix // N)[:, :, None].expand(-1, -1, 6))
        shape = lookup(s)
        u = w[:, :, 1]
        base = obs.offset.sigmoid()
        pure = (shape + u * lookup(pp)).clamp(0.0, 1.0)
        combined = (shape + u * base).clamp(0.0, 1.0)
        dense = torch.cat(
            [shape[:, :, None], pure[:, :, None], combined[:, :, None], w], 2
        )
        return NS(pure=pure, combo=combined, x=dense)

    def forward(self, obs, raw, swap=None):
        data = self.encode(obs.x, raw, swap)
        local = field(data.logw, data.lp, data.center, data.free, False)
        q, a = observations(obs.q, obs.bit)
        states = [evidence(e, q, a, self.kernel, swap) for e in (data, local)]
        states.append(evidence(data, q[:, :1], a[:, :1], self.kernel, swap))
        reads = [self.readout(obs, data, u, swap) for u in states]
        r = obs.x.flatten(2).transpose(1, 2)
        x = r.gather(1, obs.ix[:, :, None].expand(-1, -1, r.size(2)))
        y = obs.obs.flatten(2).transpose(1, 2)
        v = y.gather(1, obs.ix[:, :, None].expand(-1, -1, y.size(2)))
        # Two intensity, anchor, two baseline, two spatial, six feedback features.
        features = torch.cat(
            [x[:, :, [0, 1, 2, 16, 17, 18, 19]], v[:, :, [4, 5, 10, 11, 12, 13]]], 2
        ).detach()
        out = {"pure": reads[0].pure, "combo": reads[0].combo}
        for model, mode, feat in zip(
            self.outputs, ROUTES, [u.x for u in reads] + [0.0 * reads[0].x]
        ):
            out[mode] = model(torch.cat([features, feat.detach()], -1), obs.offset)
        return NS(field=data, states=states, reads=reads, out=out)


def loss(y, c, kernel, swap, ix):
    g, t, i = assigned(y, kernel, swap)
    b = len(g)
    z = c.field
    lead = torch.arange(b, device=t.device)
    logp = z.lp[lead, :, g]
    Lt = -logp.gather(2, t[..., None]).squeeze(-1).sum(-1).mean() / 6
    Lg = -z.logw[lead, g].mean()
    Lc = (
        -(z.center.flatten(2).gather(2, i[..., None]).squeeze(-1) * (t >= 2))
        .sum(1)
        .mean()
        / 3
    )
    s = c.states[0]
    Lcond = -(log0(s.type).gather(-1, t[..., None]).squeeze(-1)).sum(1).mean() / 6
    yy = align(y.view(-1, D, H, W), swap).flatten(2)
    Lf = (
        F.binary_cross_entropy_with_logits(z.free, yy, reduction="none").sum((1, 2))
        / (yy.sum((1, 2)) + 32.0)
    ).mean()
    Lp = (c.states[2].loglik - s.loglik).mean()
    total = Lt + 0.5 * Lg + Lc + 0.5 * Lcond + Lf + 0.25 * Lp
    return total, [Lt, Lg, Lc, Lcond, Lf, Lp]
