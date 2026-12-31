"""Score unquantized predictions and preserve the strict five-point threshold."""

import numpy as np


def counts(predictions: np.ndarray, references: list, plane: bool) -> np.ndarray:
    """Return reference x endpoint x (intersection, prediction size, full truth size)."""
    mask = predictions > 0.5 if plane else predictions >= 0.5
    totals = mask.sum(1)
    result = []
    for truth, size in references:
        hits = mask[:, truth.reshape(-1) > 0].sum(1)
        result.append(np.stack((hits, totals, np.full_like(hits, size)), axis=1))
    return np.stack(result)


def measures(raw: np.ndarray, plane: bool) -> np.ndarray:
    """Per reference and seed, before any averaging. Last axis is score and risk in percent."""
    hit, pred, true = np.moveaxis(np.asarray(raw, dtype=np.int64), -1, 0)
    assert (
        (hit >= 0).all()
        and (hit <= np.minimum(pred, true)).all()
        and (true == true[..., :1]).all()
    )
    numerator, denominator = (
        (hit, pred + true - hit) if plane else (2 * hit, pred + true)
    )
    assert int(denominator.max()) ** 2 * 20 < 2**63
    numerator = np.where(denominator == 0, int(not plane), numerator)
    denominator = np.maximum(denominator, 1)
    difference = numerator[..., :1] * denominator - numerator * denominator[..., :1]
    drops = 20 * difference > denominator[..., :1] * denominator
    return np.stack((100.0 * numerator / denominator, 100.0 * drops), axis=-1)
