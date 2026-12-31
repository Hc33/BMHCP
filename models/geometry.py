"""LocalNet and the permutation-invariant response field. Spatial tensors use B,C,Z,Y,X and site indices are flattened in row-major order."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from datasets.volumes import grid

EPS = 1e-6


def spatial(inp, spacing):
    return inp.offsets.flatten(1)[None] * spacing[:, :, None]


def gather(x, q):
    return torch.gather(x, 2, q[:, None].expand(-1, x.shape[1], -1))


def center_of(shape):
    return int(np.ravel_multi_index(tuple(np.asarray(shape) // 2), shape))


class Block(nn.Module):
    def __init__(self, ni, no, stride=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(ni, no, 3, stride, 1, bias=False),
            nn.GroupNorm(min(no // 4, 8), no),
            nn.SiLU(),
            nn.Conv3d(no, no, 3, 1, 1, bias=False),
            nn.GroupNorm(min(no // 4, 8), no),
        )
        self.skip = (
            nn.Identity()
            if ni == no and stride == 1
            else nn.Conv3d(ni, no, 1, stride, bias=False)
        )

    def forward(self, x):
        return F.silu(self.body(x) + self.skip(x))


class LocalNet(nn.Module):
    """3D encoder-decoder returning a logit and dense features on the input grid."""

    def __init__(self, inputs=4, width=16, out=1, levels=3):
        super().__init__()
        widths = [width * min(2**i, 8) for i in range(levels + 1)]
        self.entry = Block(inputs, width)
        self.down = nn.ModuleList((Block(p, n, 2) for p, n in pairwise(widths)))
        self.up = nn.ModuleList(
            (nn.ConvTranspose3d(n, p, 2, 2, bias=False) for p, n in pairwise(widths))
        )
        self.decode = nn.ModuleList(Block(2 * p, p) for p in widths[:-1])
        self.head = nn.Conv3d(width, out, 1)
        self.width = width

    def forward(self, x):
        x = self.entry(x)
        skip = []
        for block in self.down:
            skip.append(x)
            x = block(x)
        for i in range(len(skip) - 1, -1, -1):
            x = self.decode[i](torch.cat([self.up[i](x), skip[i]], 1))
        return self.head(x).float()


class Inputs:
    """Stack two clipped intensity channels and two physical seed-distance channels."""

    def __init__(self, shape, device, kind="explicit"):
        self.device = device
        self.kind = kind
        self.offsets = torch.as_tensor(
            grid(tuple(shape)), device=device, dtype=torch.float32
        )

    def __call__(self, b, noise=False):
        x, y, sp = [
            torch.from_numpy(a).to(self.device, non_blocking=True).float() for a in b
        ]
        if noise:
            sz = (len(x), 1, 1, 1)
            x = (x + 400) * (1 + torch.randn(sz, device=x.device) * 0.08) - 400
            x = x + torch.randn(sz, device=x.device) * 40
            x = x + torch.randn_like(x) * (torch.rand(sz, device=x.device) * 38)
        channels = [((x + 400) / 600).clamp(-1, 1), ((x + 100) / 350).clamp(-1, 1)]
        if self.kind != "implicit":
            d2 = (
                self.offsets.square()[None] * sp.square()[:, :, None, None, None]
            ).sum(1)
            channels.extend(
                [(-d2 / 8.0).exp(), (torch.log1p(d2) * 0.32 - 1).clamp(-1, 1.5)]
            )
        x = torch.stack(channels, 1)
        return (x.contiguous(memory_format=torch.channels_last_3d), y)


def dense_loss(logits, y, mode="balanced"):
    """Macro per-target soft Dice + BCE. Do not divide a tiny foreground by the whole batch."""
    z = logits.flatten(1)
    g = y.flatten(1)
    a = z.sigmoid()
    n = g.sum(1)
    dice = (2 * (a * g).sum(1) + 0.0001) / (a.sum(1) + n + 0.0001)
    ce = F.binary_cross_entropy_with_logits(z, g, reduction="none")
    if mode == "standard":
        return (1 - dice).mean() + ce.mean()
    if mode == "balanced":
        return (1 - dice + 0.4 * ce.sum(1) / (n + 24)).mean()
    raise ValueError(mode)


class Dialogue:
    """Sparse support controls cost. Pixels outside it retain their initial probability.

    Support includes the most ambiguous valid native voxels. The initial clicked
    voxel is fixed as positive. Query candidates come only from unasked voxels.
    """

    def __init__(
        self,
        prob,
        f,
        xyz,
        center,
        visible=None,
        limit=1024,
        pool=64,
        noise=0.0,
        length=None,
    ):
        _b, n = prob.shape
        self.center = center
        self.limit = min(n - 1, limit)
        self.pool = pool
        self.noise = noise
        self.length = length
        self.start = prob.clone()
        self.start[:, center] = 1.0
        if visible is None:
            visible = torch.ones_like(prob, dtype=torch.bool)
        self.start = self.start.masked_fill(~visible, 0.0)
        conf = (prob - 0.5).abs().masked_fill(~visible, 2.0)
        conf[:, center] = 3.0
        self.indices = conf.topk(self.limit, largest=False).indices
        self.cur = self.start.gather(1, self.indices)
        self.known = ~visible.gather(1, self.indices)
        self.xyz = gather(xyz, self.indices)
        self.min_d = self.xyz.square().sum(1)
        self.f = (
            None
            if f is None
            else gather(f.flatten(1, 2), self.indices).view(*f.shape[:3], self.limit)
        )
        self.hard = self.start.scatter(1, self.indices, 0.0)
        self.base_mass = self.hard.sum(1, keepdim=True)
        self.base_vol = (self.hard >= 0.5).sum(1, keepdim=True)
        self.base_hits = (self.hard * (self.hard >= 0.5)).sum(1, keepdim=True)
        self.asked = []
        self.answered = []

    def prob(self):
        return self.start.scatter(1, self.indices, self.cur)


def sample_history(p, k, gen, step):
    """No oracle mask, volume or boundary location is involved in choosing the points."""
    weight = p * (1.0 - p) + 1e-07
    u = torch.rand(p.shape, device=p.device, generator=gen)
    rule = step % 4
    if rule == 0:
        weight = weight.pow(1.5)
    elif rule == 1:
        weight = weight.pow(3.0)
    elif rule == 2:
        weight = (weight > 0.12).float() + 0.04 * weight
    else:
        weight = weight.pow(0.75)
    scores = weight / -torch.log(u.clamp(1e-06, 1.0 - 1e-06))
    return scores.topk(k, dim=1).indices


def prefix_loss(probs, g, extra_num, extra_den, n):
    """3D response loss on B x sites x prefixes, including foreground outside sampled sites."""
    hit = (probs * g[:, :, None]).sum(1)
    dice = (2 * hit + extra_num[:, None] + 1e-05) / (
        probs.sum(1) + extra_den[:, None] + 1e-05
    )
    brier = (probs - g[:, :, None]).square().sum(1) / (n[:, None] + 24.0)
    return (1.0 - dice + brier).mean()


class Interaction(Dialogue):
    def __init__(self, ctx, net, temp, limit, pool, noise):
        p = (ctx.outputs[:, 0].flatten(1) / temp).sigmoid()
        super().__init__(p, None, ctx.xyz, ctx.center, ctx.visible, limit, pool, noise)
        self.temp = temp
        self.net = net
        self.st = net.states(
            gather(ctx.outputs.flatten(2), self.indices),
            ctx.x[:, 0].flatten(1).gather(1, self.indices),
            self.xyz,
        )
        self.mem = torch.zeros((*self.cur.shape, 1, 24), device=self.cur.device)
        self.obs = torch.zeros_like(self.cur)

    def estimate(self, mem):
        z = self.net.logits(self.st, mem) / self.temp
        if self.noise:
            ll = math.log((1 - self.noise) / self.noise)
            z = z + (self.known.float() * (self.obs * 2.0 - 1.0) * ll)[:, :, None]
            return z.sigmoid()
        return torch.where(self.known[:, :, None], self.obs[:, :, None], z.sigmoid())


class SetGeometry(nn.Module):
    """Predict a posterior at each support site using sum and max pools of answer messages."""

    def __init__(self, cfg):
        super().__init__()
        emb = 12
        hidden = 32
        self.variant = cfg["variant"]
        self.net = LocalNet(
            inputs=4, width=cfg["width"], levels=cfg["levels"], out=1 + emb
        )
        self.node = nn.Linear(emb + 4, hidden)
        self.answer_node = nn.Linear(emb + 4, hidden, bias=False)
        self.geometry = nn.Linear(12, hidden, bias=False)
        self.edge = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 24))
        self.history = nn.Linear(32, hidden, bias=False)
        self.out = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden, 24), nn.SiLU(), nn.Linear(24, 1)
        )
        self.register_buffer(
            "scales",
            torch.tensor(
                [
                    0.6,
                    0.9,
                    1.1,
                    1.35,
                    1.7,
                    2.0,
                    2.4,
                    3.0,
                    4.0,
                    6.0,
                    12.0,
                    36.0,
                    0.72,
                    1.42,
                    2.9,
                    6.0,
                ]
            ),
        )

    def forward(self, x):
        return self.net(x)

    def make_session(self, ctx, update, temp, limit, pool, noise):
        assert update == "net"
        return GeometryInteraction(ctx, self, temp, limit, pool, noise)

    def states(self, o, ct, xyz):
        raw = o[:, 0].float()
        dr = (xyz.square().sum(1) + 0.01).sqrt()
        z = xyz[:, 0].abs()
        v = torch.cat(
            (
                o[:, 1:].float().tanh(),
                ct[:, None],
                (raw / 5.0).tanh()[:, None],
                dr.log1p()[:, None] * 0.4,
                z.log1p()[:, None] * 0.4,
            ),
            1,
        ).transpose(1, 2)
        h = self.node(v)
        return {
            "xyz": xyz,
            "ct": ct,
            "raw": raw,
            "base": h,
            "dr": dr,
            "other": self.answer_node(v),
            "offset": self.out(h).float(),
        }

    def edges(self, s, q):
        """Build both label-conditioned messages for every support site and trial index."""
        xyz, ct, raw = (s["xyz"], s["ct"], s["raw"])
        xq = gather(xyz, q)
        d2 = (
            xyz.square().sum(1)[:, :, None]
            + xq.square().sum(1)[:, None]
            - 2 * torch.bmm(xyz.transpose(1, 2), xq)
        ).clamp_min(0)
        dz = (xyz[:, 0, :, None] - xq[:, 0, None]).abs()
        dr = s["dr"]
        radial = dr[:, :, None] - dr.gather(1, q)[:, None]
        dot = (
            torch.bmm(xyz.transpose(1, 2), xq)
            / (dr[:, :, None] * dr.gather(1, q)[:, None]).clamp_min(0.001)
        ).clamp(-1.0, 1.0)
        dct = ct[:, :, None] - ct.gather(1, q)[:, None]
        dp = (raw[:, :, None] - raw.gather(1, q)[:, None]) * 0.2
        geom = torch.stack(
            (
                d2.log1p() * 0.4,
                (-0.5 * d2).exp(),
                (-0.08 * d2).exp(),
                (dz < 0.001).float(),
                dz.log1p() * 0.6,
                (radial * 0.35).tanh(),
                dct,
                dp.tanh(),
                dot,
                dct.abs(),
                dp.abs().tanh(),
                (d2 - dz.square()).clamp_min(0.0).log1p() * 0.4,
            ),
            -1,
        )
        hq = gather(s["other"].transpose(1, 2), q).transpose(1, 2)
        e = self.edge(s["base"][:, :, None] + hq[:, None] + self.geometry(geom)).float()
        fall = torch.exp(-0.5 * d2[:, :, :, None] / self.scales.square())
        pos, neg = F.softplus(e).chunk(2, -1)
        return (
            torch.cat([pos * fall[:, :, :, :12], fall[:, :, :, 12:]], -1),
            torch.cat([neg * fall[:, :, :, :12], fall[:, :, :, 12:]], -1),
        )

    def logits(self, s, mem):
        a = mem[:, :, :, :24]
        v = mem[:, :, :, 24:]
        if self.variant == "no_max":
            v = torch.zeros_like(v)
        if self.variant == "no_sum":
            a = torch.zeros_like(a)
        z = torch.cat((a.log1p(), v), dim=-1)
        h = s["base"][:, :, None] + self.history(z)
        effect = self.out(h).float().squeeze(-1) - s["offset"]
        return s["raw"][:, :, None] + effect

    @staticmethod
    def merge(pos, neg, bit):
        w = bit[:, None, :, None]
        u, v = (pos * w, neg * (1.0 - w))
        return torch.cat(
            [u[:, :, :, :12], v[:, :, :, :12], u[:, :, :, 12:], v[:, :, :, 12:]], dim=-1
        )

    @staticmethod
    def append(mem, msg):
        return torch.cat(
            (
                mem[:, :, :, :24] + msg[:, :, :, :24],
                torch.maximum(mem[:, :, :, 24:], msg[:, :, :, 24:]),
            ),
            dim=-1,
        )

    @staticmethod
    def prefixes(msg, marks):
        a = msg[:, :, :, :24].cumsum(2)[:, :, marks]
        v = msg[:, :, :, 24:].cummax(2).values[:, :, marks]
        return torch.cat([a, v], dim=-1)


@torch.no_grad()
def dispersed_path(net, st, p, g, k, gen, step):
    """Block-adaptive sampling for training. Each block precedes its answer lookup."""
    b, v = p.shape
    known = torch.zeros_like(p, dtype=torch.bool)
    mem = torch.zeros(b, v, 1, 32, device=p.device)
    answer = []
    selected = []
    left = k
    for size in (2, 4, 6, 8, 12, k):
        size = min(left, size)
        if not size:
            break
        w = (p * (1.0 - p) + 1e-06).pow(1.5)
        w = w.masked_fill(known, 0.0)
        u = torch.rand(p.shape, device=p.device, generator=gen)
        sample = (w / -torch.log(u.clamp(1e-06, 1.0 - 1e-06))).topk(size, dim=1).indices
        bit = g.gather(1, sample)
        selected.append(sample)
        answer.append(bit)
        known.scatter_(1, sample, True)
        left -= size
        if left:
            pos, neg = net.edges(st, sample)
            msg = net.merge(pos, neg, bit)
            block = torch.cat(
                (
                    msg[:, :, :, :24].sum(2, keepdim=True),
                    msg[:, :, :, 24:].amax(2, keepdim=True),
                ),
                dim=-1,
            )
            mem = net.append(mem, block)
            p = (net.logits(st, mem).squeeze(-1) / 1.35).sigmoid()
    return (torch.cat(selected, 1), torch.cat(answer, 1))


def geometry_loss(net, x, y, xyz, cfg, step):
    o = net(x)
    with torch.autocast(device_type=x.device.type, enabled=False):
        base = dense_loss(o[:, 0], y, cfg["loss"])
        if step <= min(500, cfg["steps"] // 6) or not cfg["queries"]:
            return base
        center = center_of(y.shape[1:])
        gen = torch.Generator(device=x.device).manual_seed(1000000 * cfg["seed"] + step)
        p = (o[:, 0].flatten(1) / 1.35).sigmoid()
        target = y.flatten(1)
        _b, n = p.shape
        sub = min(n - 1, cfg["sub"])
        k = cfg["queries"]
        with torch.no_grad():
            v = (p - 0.5).abs()
            v[:, center] = 3.0
            idx = v.topk(sub, dim=1, largest=False).indices
            g = target.gather(1, idx)
            extra = p.detach().scatter(1, idx, 0.0)
            extra_num = 2 * (extra * target).sum(1)
            size = target.sum(1)
            extra_den = extra.sum(1) + size
        st = net.states(
            gather(o.flatten(2), idx),
            x[:, 0].flatten(1).gather(1, idx),
            gather(xyz, idx),
        )
        with torch.no_grad():
            if step % 2 == 0 and cfg["variant"] != "static":
                q, bit = dispersed_path(net, st, p.gather(1, idx), g, k, gen, step)
            else:
                q = sample_history(p.gather(1, idx), k, gen, step)
                bit = g.gather(1, q)
            if step % 5 == 0 and cfg["variant"] != "clean":
                flip = torch.rand(bit.shape, generator=gen, device=x.device) < 0.05
                bit = torch.where(flip, 1.0 - bit, bit)
        pos, neg = net.edges(st, q)
        msg = net.merge(pos, neg, bit)
        marks = sorted({j - 1 for j in (1, 2, 4, 8, 16, 24, 32, 48, 64, k) if j <= k})
        mem = net.prefixes(msg, marks)
        probs = (net.logits(st, mem) / 1.3).sigmoid()
        return base + 1.25 * prefix_loss(probs, g, extra_num, extra_den, size)


class GeometryInteraction(Interaction):
    def __init__(self, *args):
        super().__init__(*args)
        self.mem = torch.zeros((*self.cur.shape, 1, 32), device=self.cur.device)

    def branches(self, q):
        pos, neg = self.net.edges(self.st, q)
        xp = self.net.merge(pos, neg, torch.ones_like(q, dtype=pos.dtype))
        xn = self.net.merge(pos, neg, torch.zeros_like(q, dtype=pos.dtype))
        p1 = self.estimate(self.net.append(self.mem, xp))
        p0 = self.estimate(self.net.append(self.mem, xn))
        p1 = p1.scatter(1, q[:, None], 1.0)
        p0 = p0.scatter(1, q[:, None], 0.0)
        v = self.cur.gather(1, q)
        r = self.noise + (1 - 2 * self.noise) * v
        c = (p1 - p0) * (v * (1 - v) * (1.0 - 2 * self.noise))[:, None]
        return (r, c, p1, p0)

    def answer(self, bit):
        q = self.pending
        pos, neg = self.net.edges(self.st, q)
        self.mem = self.net.append(self.mem, self.net.merge(pos, neg, bit))
        self.known = self.known.scatter(1, q, True)
        self.obs = self.obs.scatter(1, q, bit.float())
        self.cur = self.estimate(self.mem).squeeze(-1)
        self.min_d = torch.minimum(
            self.min_d, (self.xyz - gather(self.xyz, q)).square().sum(1)
        )
        self.asked.append(self.indices.gather(1, q))
        self.answered.append(bit)
        self.pending = None
