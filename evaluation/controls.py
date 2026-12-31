"""Load the locked 28-comparison family directly from paired count shards."""

import json
from pathlib import Path

import numpy as np

from evaluation.metrics import measures
from evaluation.statistics import COHORTS, Cohort, units

# These counts guard against accidental submission of a partial evaluation.
EXPECTED = {
    "qata": (2113, 474),
    "confirm": (417, 96),
    "nlst": (77, 77),
    "lidc": (897, 554),
    "lndb_full": (852, 192),
}
SEEDS = (17, 43, 71)


def load_arm(folder: Path, n: int):
    counts, histories = [], []
    for i, path in enumerate(sorted(folder.glob("*.npz"))):
        if path.stem != f"{i:04d}":
            raise ValueError(f"Non-contiguous blocks in {folder.name}")
        with np.load(path, allow_pickle=False) as data:
            counts.append(data["counts"])
            histories.append(data["tape"])
    if not counts:
        raise FileNotFoundError(f"Missing control {folder.name}")
    counts, histories = np.concatenate(counts), np.concatenate(histories)
    if counts.shape != (n, 3, 3) or histories.shape != (n, 8, 2):
        raise ValueError(f"Unexpected evaluation dimensions in {folder.name}")
    return counts, histories


def load_controls(root: Path) -> list[Cohort]:
    """One metadata table defines row order for all arms and seeds of a cohort."""
    cohorts = []
    for dataset, (n, groups) in EXPECTED.items():
        tag = COHORTS[dataset]
        plane = dataset == "qata"
        with np.load(root / "reference" / f"{tag}.npz") as data:
            meta = json.loads(str(data["meta"]))
        index, _ = units(meta, dataset, plane)
        if len(meta) != n or len(set(index)) != groups:
            raise ValueError(f"Incorrect grouping for {dataset}")
        arms = ["H-W", "H-U", "H-P6", "U-W", "U-U"]
        if not plane:
            arms.extend(["A-U", "S-W"])
        scores = {arm: [] for arm in arms}
        for seed in SEEDS:
            for arm in arms:
                folder = root / "observations" / tag / f"Hctrl_{tag}{seed}-{arm}"
                counts, tape = load_arm(folder, n)
                if arm == "H-W":
                    initial, history = counts[:, 0], tape
                else:
                    np.testing.assert_array_equal(counts[:, 0], initial)
                    if arm in ("H-U", "H-P6"):
                        np.testing.assert_array_equal(tape, history)
                scores[arm].append(measures(counts, plane))
        scores["BMHCP"] = scores.pop("H-W")
        cohorts.append(
            Cohort(
                dataset,
                plane,
                meta,
                {k: np.stack(v) for k, v in scores.items()},
                SEEDS,
                "r50" if plane else "setgeo",
                "clean",
                False,
            )
        )
    return cohorts
