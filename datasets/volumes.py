"""Native ZYX volumes, deterministic localization and independent reader references."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt as edt


def digest(b):
    return hashlib.sha256(b).hexdigest()


def key(s, n=24):
    return digest(s.encode())[:n]


def rng(s):
    return np.random.default_rng(int(key(s, 16), 16))


@lru_cache(maxsize=40)
def grid(shape):
    dims = np.asarray(shape)
    return np.indices(dims, dtype=np.int32) - (dims // 2)[:, None, None, None].astype(
        np.int32
    )


def medial(fg, sp):
    """Deepest physical voxel with deterministic tie-breaking, including flat single-slice targets."""
    lo = fg.min(0) - 1
    zyx = fg - lo
    mask = np.zeros(zyx.max(0) + 2, dtype=bool)
    mask[tuple(zyx.T)] = True
    d = edt(mask, sampling=sp)[tuple(zyx.T)]
    best = np.flatnonzero(d >= d.max() - 1e-08)
    com = fg.mean(0)
    k = best[np.square((fg[best] - com) * sp).sum(1).argmin()]
    return (k, d)


def view(x, shape, center, full_shape, offset, flip=None, pad=-1024):
    """Extract an integer, unresampled window. Padding may only occur outside the scan."""
    c = np.asarray(center, dtype=np.int32)
    size = np.asarray(shape, dtype=np.int32)
    sign = (
        np.ones(3, dtype=np.int32) if flip is None else np.asarray(flip, dtype=np.int32)
    )
    assert np.all(np.abs(sign) == 1)
    start = c - size // 2 + ((sign < 0) & (size % 2 == 0))
    end = start + size
    assert np.all(np.maximum(start + offset, 0) >= offset)
    assert np.all(np.minimum(end + offset, full_shape) <= x.shape + offset)
    s, e = (np.maximum(start, 0), np.minimum(end, x.shape))
    sub = x[tuple(map(slice, s, e))]
    if sub.shape != shape:
        sub = np.pad(sub, tuple(zip(s - start, end - e)), constant_values=pad)
    return sub[:: sign[0], :: sign[1], :: sign[2]]


@dataclass
class Sample:
    key: str
    ct: np.ndarray
    fg: np.ndarray
    spacing: np.ndarray
    low: np.ndarray
    full: np.ndarray
    affine: np.ndarray
    center: int
    depth: np.ndarray

    def point(self, mode="central", gen=None):
        if gen is None:
            gen = rng("v123|click|" + mode + "|" + self.key)
        if mode == "train":
            v = gen.random()
            mode = "central" if v < 0.25 else "inner" if v < 0.6 else "random"
        if mode == "central":
            return self.fg[self.center]
        if mode.startswith("random"):
            k = gen.integers(len(self.fg))
        elif mode.startswith("inner"):
            valid = np.flatnonzero(self.depth >= 0.55 * self.depth.max())
            k = gen.choice(valid)
        elif mode.startswith("rim"):
            k = gen.choice(np.flatnonzero(self.depth <= self.depth.min() + 1e-06))
        else:
            raise ValueError(mode)
        return self.fg[k]

    def image(self, click, shape, flip=None):
        return view(self.ct, shape, click, self.full, self.low, flip)

    def reference(self, click, shape, flip=None, subset=None):
        size = np.asarray(shape, dtype=np.int32)
        loc = (self.fg if subset is None else subset) - click
        if flip is not None:
            loc = loc * flip
        loc = loc + size // 2
        valid = np.logical_and(loc >= 0, loc < size).all(1)
        y = np.zeros(shape, np.uint8)
        y[tuple(loc[valid].T)] = 1
        return y

    def window(self, mode, shape, gen=None, augment=False):
        c = self.point(mode, gen)
        flip = 2 * gen.integers(0, 2, size=3, dtype=np.int32) - 1 if augment else None
        x = self.image(c, shape, flip)
        y = self.reference(c, shape, flip)
        sp = self.spacing
        if augment and shape[1] == shape[2] and (gen.random() < 0.5):
            x, y, sp = (x.swapaxes(1, 2), y.swapaxes(1, 2), sp[[0, 2, 1]])
        assert x.shape == y.shape == shape
        return (x, y, sp)


def batch(samples, n, shape, seed, step, augment=True):
    """Deterministic per training step, independent of prefetch state and evaluation."""
    gen = np.random.default_rng([seed, step, 123])
    idx = gen.integers(0, len(samples), size=n)
    items = [samples[k].window("train", shape, gen, augment) for k in idx]
    return tuple(np.stack(v) for v in zip(*items))


def sym_key(group, cid, which):
    return key("v123|annotator|" + group + "|" + cid + "|" + str(which), 32)


def vote(masks, threshold):
    assert masks and 1 <= threshold <= len(masks)
    pos, count = np.unique(np.concatenate(masks), axis=0, return_counts=True)
    return pos[count >= threshold]


def leave_out(masks, i):
    return tuple((a for j, a in enumerate(masks) if i != j))


def sample_with_mask(base, fg, ident):
    assert len(fg) > 0
    c, d = medial(fg, base.spacing)
    return replace(base, fg=fg, key=ident, center=c, depth=d)


@dataclass
class Case:
    row: dict
    source: Sample
    reader: str
    refs: dict

    @property
    def token(self):
        return self.source.key

    def click(self, mode):
        return self.source.point(mode)


def batch_images(cases, shape, mode):
    """Generate inputs from supplied click only. Native valid indices use only scan geometry."""
    clicks = [c.click(mode) for c in cases]
    images = np.stack(
        [c.source.image(k, shape) for c, k in zip(cases, clicks, strict=True)]
    )
    spacing = np.stack([c.source.spacing for c in cases])
    origins = np.stack([k + c.source.low for c, k in zip(cases, clicks, strict=True)])
    pos = origins[:, :, None] + grid(shape).reshape(1, 3, -1)
    scans = np.stack([c.source.full for c in cases])
    valid = ((pos >= 0) & (pos < scans[:, :, None])).all(1)
    return (images, spacing, valid, clicks)


def records(root: Path, *groups: str) -> list[dict]:
    rows = []
    seen = set()
    for group in groups:
        part = json.loads((root / group / "index.json").read_text())
        patients = {r["patient"] for r in part}
        if seen & patients:
            raise ValueError("Overlapping patient groups")
        seen.update(patients)
        rows.extend(dict(r, group=group) for r in part)
    assert len({r["id"] for r in rows}) == len(rows)
    return rows


def load(root: Path, row: dict) -> tuple[Sample, tuple]:
    with np.load(root / row["group"] / (row["id"] + ".npz"), allow_pickle=False) as a:
        masks = tuple(
            a[f"fg{i}"].astype(np.int32) for i in range(row.get("annotation_count", 0))
        )
        fg = masks[0] if masks else a["fg"].astype(np.int32)
        center, depth = medial(fg, a["spacing"])
        return Sample(
            row["id"],
            a["ct"],
            fg,
            a["spacing"],
            a["low"],
            a["native_shape"],
            a["affine"],
            center,
            depth,
        ), masks


def cases_for(root: Path, r: dict, kind="individual") -> list[Case]:
    group = r["group"]
    base, masks = load(root, r)
    if not masks:
        return [Case(r, base, "only", {"self": base.fg})]
    if kind == "consensus":
        assert group == "lidc"
        con = vote(masks, 2)
        assert len(con)
        c = sample_with_mask(base, con, sym_key(group, r["id"], "consensus"))
        return [Case(r, c, "consensus", {"self": con})]
    assert kind == "individual"
    result = []
    for i, fg in enumerate(masks):
        token = sym_key(group, r["id"], i)
        s = sample_with_mask(base, fg, token)
        refs = {"self": fg}
        other = leave_out(masks, i)
        if group == "lidc":
            assert len(other) == 3
            refs["heldout"] = vote(other, 2)

        for j, arr in enumerate(masks):
            if i != j:
                refs["other" + str(j)] = arr
        result.append(Case(r, s, str(i), refs))
    return result
