"""Patient-cluster paired bootstrap and simultaneous max-|t| intervals."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

import numpy as np

COHORTS = {
    "qata": "qatas",
    "mos": "moss",
    "confirm": "rex",
    "nlst": "nlst",
    "lidc": "lid",
    "lndb_full": "ln",
}
DRAWS = 20000


@dataclass
class Cohort:
    dataset: str
    plane: bool
    meta: list[dict]
    values: dict[str, np.ndarray]
    seeds: tuple
    model: str
    condition: str
    partial: bool


def units(meta: list[dict], dataset: str, plane: bool):
    """Keep image weighting in 2D. In 3D average annotations, lesions, records and finally CTs."""
    if plane:
        ids = [r.get("cluster") or r.get("source") or r["id"] for r in meta]
        weights = np.ones(len(ids))
    else:
        parents = [
            (r["ct"], r["patient"]) if dataset == "lndb_full" else (r["patient"],)
            for r in meta
        ]
        lesions = [p + (r["lesion"],) for p, r in zip(parents, meta, strict=True)]
        readers = Counter(lesions)
        targets = Counter(k[:-1] for k in readers)
        weights = 1.0 / np.array([readers[k] * targets[k[:-1]] for k in lesions])
        if dataset == "lndb_full":
            links = Counter(p[0] for p in targets)
            weights /= np.array([links[p[0]] for p in parents])
        ids = [p[0] for p in parents]
    index = np.unique(ids, return_inverse=True)[1].reshape(-1)
    return index, weights


def paired(cohort: Cohort, values: np.ndarray, seed=20261218, macro=False):
    """Resample entire units using one draw matrix for all columns. Return means and draws."""
    index, weights = units(cohort.meta, cohort.dataset, cohort.plane)
    count = np.bincount(index, weights=weights)
    if not cohort.plane:
        np.testing.assert_allclose(count, 1.0, atol=1e-10, rtol=0.0)
        count = np.ones(len(count))
    size = len(count)
    totals = np.zeros((size, values.shape[1]))
    np.add.at(totals, index, values * weights[:, None])
    rng = np.random.default_rng(seed)
    draws = np.empty((DRAWS, values.shape[1]))
    for start in range(0, DRAWS, 500):
        if macro:
            freq = rng.multinomial(size, np.full(size, 1.0 / size), size=500)
        else:
            indices = rng.integers(
                size, size=(500, size), dtype=np.int32 if cohort.plane else np.int64
            )
            freq = np.bincount(
                (indices + size * np.arange(500)[:, None]).ravel(), minlength=500 * size
            ).reshape(500, size)
        draws[start : start + 500] = (freq @ totals) / (freq @ count)[:, None]
    return totals.sum(0) / count.sum(), draws


def compare(name, methods, point, draws, baseline, step):
    for i, method in enumerate(methods):
        for j, metric in enumerate(("accuracy", "severe_drop")):
            col = 2 * i + j
            ref = 2 * methods.index(baseline) + j
            difference = draws[:, col] - draws[:, ref]
            lo, hi = np.quantile(difference, [0.025, 0.975])
            yield {
                "dataset": name,
                "step": step,
                "method": method,
                "metric": metric,
                "value_pct": point[col],
                "reference": baseline,
                "difference_pp": point[col] - point[ref],
                "low_pp": lo,
                "high_pp": hi,
            }


def summarize(cohorts: list[Cohort], baseline: str, step: int = 8):
    """Average fixed seeds before resampling. Macro results require the complete six-cohort panel."""
    endpoint = {4: 1, 8: -1}[step]
    methods = list(cohorts[0].values)
    if baseline not in methods:
        raise ValueError("Missing baseline")
    macro = len(cohorts) == 6 and {c.dataset for c in cohorts} == set(COHORTS)
    if macro:
        if any(c.partial or c.seeds != (17, 43, 71) for c in cohorts):
            raise ValueError("Incomplete macro panel")
        cohorts = sorted(cohorts, key=lambda c: list(COHORTS).index(c.dataset))
    if (
        len({c.model for c in cohorts if c.plane}) > 1
        or len({c.condition for c in cohorts}) > 1
    ):
        raise ValueError("Mixed protocols")
    streams = np.random.SeedSequence(20261219).spawn(6)
    macro_rows = []
    macro_draws = []
    for i, cohort in enumerate(cohorts):
        if set(methods) != set(cohort.values):
            raise ValueError("Methods differ across cohorts")
        data = np.column_stack(
            [cohort.values[m][:, :, endpoint, :].mean(0) for m in methods]
        )
        point, draws = paired(cohort, data)
        yield from compare(cohort.dataset, methods, point, draws, baseline, step)
        if macro:
            macro_rows.append(point)
            macro_draws.append(paired(cohort, data, streams[i], True)[1])
    if macro:
        yield from compare(
            "chest_macro",
            methods,
            np.mean(macro_rows, 0),
            np.mean(macro_draws, 0),
            baseline,
            step,
        )


def simultaneous(cohorts: list[Cohort]):
    """The 28 predefined final-score contrasts. Never drop a missing control or add MosMed."""
    required = set(COHORTS) - {"mos"}
    datasets = {c.dataset: c for c in cohorts if c.dataset != "mos"}
    if set(datasets) != required:
        raise ValueError("Missing cohort for joint correction")
    rows = []
    maxima = []
    for name, c in datasets.items():
        if (
            c.partial
            or c.seeds != (17, 43, 71)
            or c.condition != "clean"
            or c.model != ("r50" if c.plane else "setgeo")
        ):
            raise ValueError("Not the primary fixed-seed panel")
        refs = ["U-U", "H-U", "U-W", "H-P6"] + ([] if c.plane else ["A-U", "S-W"])
        missing = set(refs + ["BMHCP"]) - set(c.values)
        if missing:
            raise ValueError(f"Missing original paired controls for {name}: {missing}")
        values = np.stack(
            [
                (c.values["BMHCP"][:, :, 2, 0] - c.values[m][:, :, 2, 0]).mean(0)
                for m in refs
            ],
            axis=1,
        )
        stream = "P6-20261218|P6-claim|H|" + COHORTS[name]
        seed = int(hashlib.sha256(stream.encode()).hexdigest()[:15], 16)
        point, draws = paired(c, values, seed)
        sd = draws.std(0, ddof=1)
        maxima.append(
            np.where(sd > 1e-10, abs((draws - point) / np.maximum(sd, 1e-10)), 0).max(1)
        )
        rows.extend(zip([name] * len(refs), refs, point, sd, strict=True))
    assert len(rows) == 28
    critical = np.quantile(np.max(maxima, 0), 0.95)
    for name, control, delta, sd in rows:
        width = critical * sd if sd > 1e-10 else float("nan")
        yield {
            "dataset": name,
            "method": "BMHCP",
            "reference": control,
            "difference_pp": delta,
            "low_pp": delta - width,
            "high_pp": delta + width,
            "critical": critical,
        }
