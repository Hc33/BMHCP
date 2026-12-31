"""Frozen 2D segmentation backbone and its trainable set response model."""

from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from models.geometry import (
    SetGeometry,
    dispersed_path,
    gather,
    sample_history,
)


class Conv(nn.Sequential):
    def __init__(self, ni, no, k=3):
        super().__init__(
            nn.Conv2d(ni, no, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(no),
            nn.SiLU(inplace=True),
        )


class Join(nn.Module):
    def __init__(self, deeper, skip, out):
        super().__init__()
        self.up = Conv(deeper, out, 1)
        self.path = nn.Sequential(Conv(2 * out, out), Conv(out, out))

    def forward(self, large, skip):
        f = F.interpolate(
            self.up(large), size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.path(torch.cat([f, skip], 1)) + f


class VisualEncoder(nn.Module):
    def __init__(self, arch, initial=None):
        super().__init__()
        if arch == "r50":
            net = models.resnet50(weights=None)
            if initial is not None:
                net.load_state_dict(initial, strict=True)
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(net.conv1, net.bn1, net.relu),
                    nn.Sequential(net.maxpool, net.layer1),
                    net.layer2,
                    net.layer3,
                    net.layer4,
                ]
            )
            self.channels = [64, 256, 512, 1024, 2048]
        elif arch == "cx":
            net = models.convnext_tiny(weights=None, stochastic_depth_prob=0.1)
            if initial is not None:
                net.load_state_dict(initial, strict=True)
            self.layers = nn.ModuleList(
                [
                    nn.Sequential(net.features[i], net.features[i + 1])
                    for i in (0, 2, 4, 6)
                ]
            )
            self.channels = [96, 192, 384, 768]
        else:
            raise ValueError(arch)

    def forward(self, x):
        features = []
        for block in self.layers:
            x = block(x)
            features.append(x)
        return features


class UNet(nn.Module):
    def __init__(self, cfg, init=None):
        super().__init__()
        self.encoder = VisualEncoder(cfg["arch"], init)
        ci = self.encoder.channels
        self.detail = nn.Sequential(Conv(3, 24), Conv(24, 32)) if len(ci) == 4 else None
        if self.detail is not None:
            self.detail[0][0].stride = (2, 2)
            ci = [32] + ci
        self.widths = (32, 48, 80, 128, 192)
        w = self.widths
        self.skip = nn.ModuleList((Conv(i, j, 1) for i, j in zip(ci, w)))
        self.blocks = nn.ModuleList((Join(high, low, low) for low, high in pairwise(w)))
        self.head = nn.Sequential(Conv(w[0], 24), nn.Conv2d(24, 1, 1))
        self.aux = nn.ModuleList(nn.Conv2d(k, 1, 1) for k in w[1:3])
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def encode(self, image):
        x = ((image - self.mean) / self.std).contiguous(
            memory_format=torch.channels_last
        )
        features = self.encoder(x)
        if self.detail is not None:
            features = [self.detail(x)] + features
        return [op(f) for op, f in zip(self.skip, features)]

    def decode(self, features, size):
        maps = [features[-1]]
        for i in reversed(range(len(self.blocks))):
            maps.append(self.blocks[i](maps[-1], features[i]))
        maps.reverse()
        z = F.interpolate(
            self.head(maps[0]).float(), size=size, mode="bilinear", align_corners=False
        )
        aux = (
            [a(f).float() for a, f in zip(self.aux, maps[1:3])] if self.training else []
        )
        return (z, aux)

    def forward(self, x, **kw):
        return self.decode(self.encode(x), x.shape[-2:])


def binary_loss(z, y):
    dims = (1, 2, 3)
    p = z.float().sigmoid()
    a = (p * y).sum(dims)
    b = p.sum(dims) + y.sum(dims)
    dice = 1.0 - (2.0 * a + 0.5) / (b + 0.5)
    iou = 1.0 - (a + 0.5) / (b - a + 0.5)
    ce = F.binary_cross_entropy_with_logits(z.float(), y, reduction="none").mean(dims)
    return (0.65 * dice + 0.35 * iou + 0.4 * ce / (0.06 + y.mean(dims))).mean()


def unet_loss(out, y):
    z, aux = out[:2]
    score = binary_loss(z, y)
    for a, w in zip(aux, [0.28, 0.14]):
        score = score + w * binary_loss(a, F.adaptive_avg_pool2d(y, a.shape[-2:]))
    if len(out) > 2:
        score = score + out[2]
    return score


class PlaneG(UNet):
    """Frozen image pyramid and learned response field on the planar grid."""

    def __init__(self, cfg, initial=None):
        super().__init__(cfg, initial)
        self.response = SetGeometry(
            {"variant": cfg["variant"], "width": 4, "levels": 0}
        )
        del self.response.net
        self.embed = nn.ModuleList(
            [
                nn.Sequential(Conv(k, 16, 1), nn.Conv2d(16, 4, 1))
                for k in self.widths[:3]
            ]
        )
        self.cfg = cfg

    def load_anchor(self, st):
        missing, extra = self.load_state_dict(st, strict=False)
        assert (
            not extra
            and missing
            and all(k.startswith(("response.", "embed.")) for k in missing)
        )
        if self.cfg["mode"] == "frozen":
            for m in self.visual_modules():
                m.eval().requires_grad_(False)

    def visual_modules(self):
        return [
            x
            for x in [
                self.encoder,
                self.detail,
                self.skip,
                self.blocks,
                self.head,
                self.aux,
            ]
            if x is not None
        ]

    def train(self, mode=True):
        super().train(mode)
        if self.cfg["mode"] == "frozen":
            for m in self.visual_modules():
                m.eval()
        return self

    def forward(self, x):
        features = self.encode(x)
        maps = [features[-1]]
        for i in reversed(range(len(self.blocks))):
            maps.append(self.blocks[i](maps[-1], features[i]))
        maps.reverse()
        size = x.shape[-2:]

        def expand(t):
            return F.interpolate(
                t.float(), size=size, mode="bilinear", align_corners=False
            )

        z = expand(self.head(maps[0]))
        aux = (
            [a(f).float() for a, f in zip(self.aux, maps[1:3])]
            if self.training and self.cfg["mode"] != "frozen"
            else []
        )
        e = torch.cat([expand(op(f)) for op, f in zip(self.embed, maps)], dim=1)
        return (z, aux, e)


def geometry(x, unit):
    b, _c, h, w = x.shape
    y = (torch.arange(h, device=x.device, dtype=torch.float32) - (h - 1) * 0.5) / unit
    z = (torch.arange(w, device=x.device, dtype=torch.float32) - (w - 1) * 0.5) / unit
    iy, ix = torch.meshgrid(y, z, indexing="ij")
    return (
        torch.stack([torch.zeros_like(ix), iy, ix]).flatten(1)[None].expand(b, -1, -1)
    )


def intensity(x):
    return (x[:, :1] - 0.5) * 2.0


class Context:
    def __init__(self, net, x, out, unit):
        self.engine = SimpleNamespace(shape=x.shape[-2:], method="setgeo")
        self.oracle_free = net.response
        self.outputs = torch.cat([out[0], out[2]], dim=1)
        self.x = intensity(x)
        self.xyz = geometry(x, unit)
        self.center = slice(0, 0)
        self.visible = None

    def dialogue(self, update, temp, limit, pool, noise):
        return self.oracle_free.make_session(self, update, temp, limit, pool, noise)


def inference_options(tag):
    return {
        "temp": 1.35,
        "limit": 12288 if tag == "qata" else 6144,
        "pool": 48,
        "basis": 1024,
        "candidate": "cover16",
        "chunk": 48,
        "noise": 0.0,
    }


def views(net, x, output=None):
    z = net(x) if output is None else output
    return Context(net, x, z, net.cfg["unit"])


def ask_loss(net, x, out, y, cfg, step):
    """Train many history lengths from a single feature map using observed choices.
    Pixels used for selection/update are a stratified sample of the ambiguous band.
    Labels are read at the chosen coordinates after selecting a query block.
    """
    response = net.response
    raw = out[0]
    temp = cfg["temp"]
    b = len(x)
    n = raw.shape[-1] * raw.shape[-2]
    count = cfg["sub"]
    k = cfg["queries"]
    assert k < count <= cfg["limit"] < n
    p = (raw.flatten(1) / temp).sigmoid()
    target = y.flatten(1)
    gen = torch.Generator(device=x.device).manual_seed(cfg["seed"] * 1000000 + step)
    with torch.no_grad():
        u = (p - 0.5).abs().topk(cfg["limit"], dim=1, largest=False).indices
        dense = count // 4
        m = torch.rand((b, cfg["limit"] - dense), generator=gen, device=x.device)
        extra = m.topk(count - dense, dim=1).indices + dense
        idx = torch.cat([u[:, :dense], u.gather(1, extra)], dim=1)
        g = target.gather(1, idx)
        weights = torch.ones((1, count, 1), device=x.device)
        weights[:, dense:] = (cfg["limit"] - dense) / (count - dense)
        outside = p.detach().scatter(1, u, 0.0)
        ext = (outside * target).sum(1, keepdim=True)
        size = target.sum(1, keepdim=True)
        total = outside.sum(1, keepdim=True) + size
    f = torch.cat([gather(t.flatten(2), idx) for t in (raw, out[2])], dim=1)
    st = response.states(
        f,
        intensity(x)[:, 0].flatten(1).gather(1, idx),
        gather(geometry(x, cfg["unit"]), idx),
    )
    with torch.no_grad():
        pi = p.gather(1, idx)
        if step % 2 == 0 and cfg["variant"] != "static":
            q, bit = dispersed_path(response, st, pi, g, k, gen, step)
        else:
            q = sample_history(pi, k, gen, step)
            bit = g.gather(1, q)
        if step % 5 == 0 and cfg["variant"] != "clean":
            flip = torch.rand(bit.shape, generator=gen, device=x.device) < 0.05
            bit = torch.where(flip, 1.0 - bit, bit)
    yes, no = response.edges(st, q)
    msg = response.merge(yes, no, bit)
    marks = sorted({j - 1 for j in (1, 2, 4, 8, 16, 24, 32, 48, 64, k) if j <= k})
    mem = response.prefixes(msg, marks)
    prob = (response.logits(st, mem) / temp).sigmoid()
    hit = (prob * g[:, :, None] * weights).sum(1) + ext
    denom = (prob * weights).sum(1) + total
    dice = (2.0 * hit + 0.5) / (denom + 0.5)
    iou = (hit + 0.5) / (denom - hit + 0.5)
    brier = ((prob - g[:, :, None]).square() * weights).sum(1) / (size + 48.0)
    return (1.0 - 0.5 * (dice + iou) + brier).mean()
