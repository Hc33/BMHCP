"""Aggregate scores.json files from independent seeds. Use --joint for the complete correction family."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.controls import load_controls
from evaluation.metrics import measures
from evaluation.statistics import Cohort, simultaneous, summarize


def combine(runs):
    """Require exact pairing. Additional receiver-only results may share a seed."""
    first = runs[0]
    meta = [row["meta"] for row in first["rows"]]
    if len({row["id"] for row in meta}) != len(meta):
        raise ValueError("Duplicate sample")
    values = defaultdict(dict)
    baseline = {}
    signatures = {}
    for run in runs:
        for k in (
            "dataset",
            "plane",
            "model",
            "condition",
            "tau",
            "stage",
            "split",
            "partial",
        ):
            if first[k] != run[k]:
                raise ValueError(f"Mixed {k}")
        if meta != [row["meta"] for row in run["rows"]]:
            raise ValueError("Unpaired sample order")
        seed = run["seed"]
        if signatures.setdefault(seed, run["signature"]) != run["signature"]:
            raise ValueError("Checkpoint mismatch within one seed")
        if not all(
            row["methods"].keys() == run["rows"][0]["methods"].keys()
            for row in run["rows"]
        ):
            raise ValueError("Unequal method panels")
        for method in run["rows"][0]["methods"]:
            if seed in values[method]:
                raise ValueError("Duplicate method and seed")
            raw = [np.asarray(row["methods"][method]["counts"]) for row in run["rows"]]
            initial = np.concatenate([x[:, 0, :] for x in raw])
            if seed in baseline:
                np.testing.assert_array_equal(initial, baseline[seed])
            baseline[seed] = initial
            lengths = np.array([len(x) for x in raw])
            scores = measures(np.concatenate(raw), run["plane"])
            values[method][seed] = (
                np.add.reduceat(scores, np.r_[0, lengths.cumsum()[:-1]], axis=0)
                / lengths[:, None, None]
            )
    seeds = tuple(sorted(baseline))
    if any(set(s) != set(seeds) for s in values.values()):
        raise ValueError("Incomplete seed pairing")
    panel = {method: np.stack([s[k] for k in seeds]) for method, s in values.items()}
    return Cohort(
        first["dataset"],
        first["plane"],
        meta,
        panel,
        seeds,
        first["model"],
        first["condition"],
        first["partial"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", nargs="*", type=Path)
    parser.add_argument("--baseline", default="ESC")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", choices=[4, 8], type=int, default=8)
    parser.add_argument(
        "--joint",
        action="store_true",
        help="Requires the complete paired family including H-P6",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Read joint statistics from reference/ and observations/ count shards",
    )
    parser.add_argument("--organs", action="store_true")
    parser.add_argument(
        "--calibration",
        action="store_true",
        help="Compare unqueried-site NLL and Brier instead of score and risk",
    )
    args = parser.parse_args()
    if bool(args.archive) == bool(args.scores):
        parser.error("Supply scores.json files or one --archive root")
    if args.archive and not args.joint:
        parser.error("--archive is only for --joint")
    runs = defaultdict(list)
    for path in args.scores:
        run = json.loads(path.read_text())
        runs[run["dataset"]].append(run)
    panel = (
        load_controls(args.archive)
        if args.archive
        else [combine(group) for group in runs.values()]
    )
    if args.calibration:
        if args.step != 8 or args.joint or len(panel) != 1:
            parser.error("Calibration requires a single final-score cohort")
        cohort = panel[0]
        for method in cohort.values:
            blocks = []
            for seed in cohort.seeds:
                run = next(
                    r
                    for r in runs[cohort.dataset]
                    if r["seed"] == seed and method in r["rows"][0]["methods"]
                )
                entries = [row["methods"][method] for row in run["rows"]]
                if not all("nll" in r for r in entries):
                    parser.error(
                        "Calibration requires a single-reference SetGeometry run"
                    )
                blocks.append([[r["nll"], r["brier"]] for r in entries])
            cohort.values[method] = np.asarray(blocks)[:, :, None, :]
    if args.joint and (args.organs or args.step != 8):
        parser.error("Joint intervals require eight answers over whole cohorts")
    if args.organs:
        if len(panel) != 1:
            parser.error("Supply one organ dataset")
        from dataclasses import replace

        cohort = panel[0]
        panel = []
        for organ in sorted({row["organ"] for row in cohort.meta}):
            indices = [i for i, r in enumerate(cohort.meta) if r["organ"] == organ]
            panel.append(
                replace(
                    cohort,
                    dataset=organ,
                    meta=[cohort.meta[i] for i in indices],
                    values={m: v[:, indices] for m, v in cohort.values.items()},
                )
            )
    rows = list(
        simultaneous(panel)
        if args.joint
        else summarize(panel, args.baseline, args.step)
    )
    if args.calibration:
        for row in rows:
            row["metric"] = {"accuracy": "nll", "severe_drop": "brier"}[row["metric"]]
            for field in ("value_pct", "difference_pp", "low_pp", "high_pp"):
                row[field.rsplit("_", 1)[0]] = row.pop(field)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        len(rows), "rows", [(c.dataset, c.seeds, len(c.meta), c.partial) for c in panel]
    )


if __name__ == "__main__":
    main()
