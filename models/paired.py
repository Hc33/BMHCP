"""Frozen parent response model with separate respondent and other-reader heads."""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import nn

from models.geometry import (
    GeometryInteraction,
    SetGeometry,
    gather,
    sample_history,
)


class Readout(nn.Module):
    def __init__(self, emb, history, variant="basic"):
        super().__init__()
        self.variant = variant
        self.prior = nn.Sequential(
            nn.Linear(emb + 4, 24),
            nn.SiLU(),
            nn.Linear(24, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.react = nn.Sequential(
            nn.Linear(emb + 4 + history + 4, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 2 if variant == "free" else 1),
        )
        nn.init.constant_(self.prior[-1].bias, 0.0)
        nn.init.normal_(self.prior[-1].weight, std=0.01)

    def initial(self, features, base):
        return base + self.prior(features).squeeze(-1)

    def posterior(self, features, start, prior, mem, delta, constant=None):
        if constant is not None:
            return prior[:, :, None] + float(constant) * delta
        prev = start[:, :, None].expand_as(delta)
        z = torch.stack(
            [
                prev.sigmoid(),
                (prev + delta).sigmoid(),
                (delta / 4).tanh(),
                (delta.abs() / 4.0).tanh(),
            ],
            -1,
        )
        fields = torch.cat(
            [features[:, :, None].expand(-1, -1, mem.shape[2], -1), mem.log1p(), z],
            dim=-1,
        )
        out = self.react(fields)
        shift = 1.25 * out[..., 0].sigmoid() * delta
        if self.variant == "free":
            shift = shift + 2.0 * out[..., 1].tanh() * torch.tanh(mem.sum(-1))
        return prior[:, :, None] + shift


class PairedNet(nn.Module):
    """Two trainable reader heads sharing one frozen SetGeometry response model."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg["parent_method"] == "setgeo"
        self.base = SetGeometry(cfg["parent_cfg"]).requires_grad_(False).eval()
        self.temp = cfg["temp"]
        self.same = Readout(12, 32, cfg["head"])
        self.other = deepcopy(self.same)

    def forward(self, x):
        return self.base(x)

    def tokens(self, o, ct, xyz):
        raw = o[:, 0].float() / self.temp
        feats = torch.cat(
            (
                o[:, 1:].float().tanh(),
                ct[:, None],
                (raw / 5.0).tanh()[:, None],
                xyz.square().sum(1).log1p()[:, None] * 0.25,
                xyz[:, 0:1].abs().log1p() * 0.5,
            ),
            1,
        )
        return (feats.transpose(1, 2), raw)

    def make_session(self, ctx, update, temp, limit, pool, noise):
        assert noise == 0 and abs(temp - self.temp) < 1e-08
        return Transfer(self, ctx, update, limit, pool)

    def append(self, mem, pos, neg, answer):
        msg = self.base.merge(pos, neg, answer)
        return self.base.append(mem, msg)

    def prefixes(self, msg, marks):
        return self.base.prefixes(msg, marks)


def proper(logits, truth):
    """One label field per image, potentially empty within the click window."""
    gt = truth[:, :, None].float()
    p = logits.sigmoid()
    n = gt.sum(1)
    soft = (2 * (p * gt).sum(1) + 1.0) / (p.sum(1) + n + 1.0)
    brier = (p - gt).square().sum(1) / (n + 16.0)
    ce = F.binary_cross_entropy_with_logits(
        logits, gt.expand_as(logits), reduction="none"
    ).sum(1) / (n + 16.0)
    return (1.0 - soft + 0.65 * brier + 0.28 * ce).mean()


def paired_loss(net, x, a, b, xyz, center, cfg, step):
    with torch.no_grad():
        o = net(x)
        orig = o[:, 0].flatten(1) / net.temp
        p = orig.sigmoid()
        conf = (p - 0.5).abs()
        conf[:, center] = 2.0
        idx = conf.topk(cfg["sub"], dim=1, largest=False).indices
        prior = orig.gather(1, idx)
        gen = torch.Generator(device=x.device).manual_seed(cfg["seed"] * 1000000 + step)
        q = sample_history(p.gather(1, idx), cfg["queries"], gen, step)
        a = a.flatten(1)
        bit = a.gather(1, idx).gather(1, q)
        zs = gather(o.flatten(2), idx)
        ct = x[:, 0].flatten(1).gather(1, idx)
        axes = gather(xyz, idx)
        state = net.base.states(zs, ct, axes)
        pos, neg = net.base.edges(state, q)
        marks = sorted(
            {i - 1 for i in (1, 2, 4, 8, 16, 32, cfg["queries"]) if i <= cfg["queries"]}
        )
        mem = net.prefixes(net.base.merge(pos, neg, bit), marks)
        delta = (net.base.logits(state, mem) - state["raw"][:, :, None]) / net.temp
        tokens, start = net.tokens(zs, ct, axes)
        assert torch.allclose(prior, start)
        dense_tokens, dense_start = net.tokens(o.flatten(2), x[:, 0].flatten(1), xyz)
        b = b.flatten(1)

    def single(head, gt):
        init = head.initial(dense_tokens, dense_start)
        initial_loss = proper(init[:, :, None], gt)
        post = head.posterior(tokens, start, init.gather(1, idx), mem, delta)
        return 0.45 * initial_loss + 0.85 * proper(post, gt.gather(1, idx))

    return (single(net.same, a), single(net.other, b))


class Transfer:
    """Predict either own-reader or held-out-reader marginals for the same prompt history."""

    def __init__(self, net, ctx, update, limit, pool):
        self.net = net
        self.pool = pool
        self.center = ctx.center
        self.visible = ctx.visible
        self.update = update
        cls = GeometryInteraction
        self.ans = cls(ctx, net.base, net.temp, limit, pool, 0.0)
        self.asked = self.ans.asked
        self.answered = self.ans.answered
        self.head = net.same if update == "same" else net.other
        self.constant = None
        if update.startswith("scale"):
            self.constant = float(update.removeprefix("scale")) / 100.0
        else:
            assert update in ("same", "other", "own")
        tok, ini = net.tokens(ctx.outputs.flatten(2), ctx.x[:, 0].flatten(1), ctx.xyz)
        prior = self.head.initial(tok, ini)
        self.start = prior.sigmoid().masked_fill(~self.visible, 0.0)
        if update == "own":
            self.start = self.ans.start
        ids = self.ans.indices
        self.features = gather(tok.transpose(1, 2), ids).transpose(1, 2)
        self.init = ini.gather(1, ids)
        self.prior = prior.gather(1, ids)
        self.cur = self.start.gather(1, ids)
        self.legal = self.visible.gather(1, ids)
        self.pending = None
        self.taken = None

    def prob(self):
        if self.update == "own":
            return self.ans.prob()
        return self.start.scatter(1, self.ans.indices, self.cur)

    def predict(self, mem):
        d = self.ans
        delta = (
            self.net.base.logits(d.st, mem) - d.st["raw"][:, :, None]
        ) / self.net.temp
        z = self.head.posterior(
            self.features, self.init, self.prior, mem, delta, self.constant
        )
        return z.sigmoid().masked_fill(~self.legal[:, :, None], 0.0)

    def branches(self, q):
        a = self.ans
        pos, neg = a.net.edges(a.st, q)
        bits = torch.ones_like(q, dtype=pos.dtype)
        yes = self.predict(self.net.append(a.mem, pos, neg, bits))
        no = self.predict(self.net.append(a.mem, pos, neg, 1.0 - bits))
        return (yes, no)

    def answer(self, bit):
        self.ans.pending = self.pending
        self.ans.answer(bit)
        self.cur = (
            self.ans.cur
            if self.update == "own"
            else self.predict(self.ans.mem).squeeze(-1)
        )
        self.pending = None
