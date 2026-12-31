"""Lossless counts and compressed 3D maps. Never compute scores from rounded probabilities."""

import hashlib
from pathlib import Path

import numpy as np


def save(
    folder: Path,
    index: int,
    maps: np.ndarray,
    case: str,
    signature: str,
    origin,
    locations,
    answers,
):
    raw = np.ascontiguousarray(maps, dtype=np.float32)
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError("Invalid probability")
    packed = (
        np.floor(raw.astype(np.float64) * 255 + 0.5).astype(np.uint8)
        if origin is not None
        else raw
    )
    if origin is not None and not np.array_equal(packed >= 128, raw >= 0.5):
        raise ValueError("Threshold flip")
    path = folder / f"{index:06d}.npz"
    np.savez_compressed(
        path,
        probabilities=packed,
        positions=locations,
        answers=answers,
        origin=[] if origin is None else origin,
        case_digest=hashlib.sha256(case.encode()).hexdigest(),
        model_sha256=signature,
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )
    with np.load(path, allow_pickle=False) as check:
        assert np.array_equal(check["probabilities"], packed)
    return hashlib.sha256(path.read_bytes()).hexdigest()
