"""Evaluation-only batching. The policy receives neither group membership nor reference masks."""

import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from datasets import planes, volumes


@dataclass
class Batch:
    images: np.ndarray | torch.Tensor
    spacing: np.ndarray
    valid: np.ndarray | None
    masks: torch.Tensor
    references: list
    rows: list
    keys: list
    origins: np.ndarray | None = None


def planar_batches(
    root: Path,
    tag: str,
    device: str,
    adapter: bool,
    limit: int | None,
    split: str,
    policy="strict",
):
    if tag in ("mos", "qata"):
        images = planes.load(
            root, tag, split, "cpu" if adapter else device, limit, policy=policy
        )
        rows, x, y = images.rows, images.x, images.y
    else:
        rows = json.loads((root / tag / "index.json").read_text())[:limit]
        x = torch.from_numpy(np.load(root / tag / "image.npy")[:limit])
        y = torch.from_numpy(np.load(root / tag / "truth.npy")[:limit])
    size = 1 if adapter else 16
    for offset in range(0, len(rows), size):
        part = slice(offset, offset + size)
        masks = y[part].to(device)
        references = [[(mask, int(mask.sum()))] for mask in masks.cpu().numpy()]
        keys = [r["id"] for r in rows[part]]
        yield Batch(
            x[part], np.ones((len(keys), 3)), None, masks, references, rows[part], keys
        )


def volume_batches(
    root: Path,
    tag: str,
    device: str,
    paired: bool,
    shape: tuple,
    limit: int | None,
    click_mode: str,
    groups=None,
):
    kind = "consensus" if tag == "lidc" and not paired else "individual"
    size = (
        10 if paired or tag.startswith("kits") else 12 if tag.startswith("amos") else 16
    )
    source = (
        case
        for row in volumes.records(root, *(groups or [tag]))
        for case in volumes.cases_for(root, row, kind)
    )
    seen = 0
    while cases := list(islice(source, size)):
        if paired:
            cases = [c for c in cases if any(k.startswith("other") for k in c.refs)]
        if limit:
            cases = cases[: limit - seen]
        if not cases:
            continue
        images, spacing, valid, clicks = volumes.batch_images(cases, shape, click_mode)
        references = []
        rows = []
        masks = []
        for case, click in zip(cases, clicks, strict=True):
            row = case.row
            masks.append(case.source.reference(click, shape))
            targets = (
                ["self"]
                if not paired
                else ["heldout"]
                if tag == "lidc"
                else [k for k in case.refs if k.startswith("other")]
            )
            references.append(
                [
                    (
                        case.source.reference(click, shape, subset=case.refs[k]),
                        len(case.refs[k]),
                    )
                    for k in targets
                ]
            )
            rows.append(
                {
                    "id": case.token,
                    "patient": row["patient"],
                    "lesion": row["id"],
                    "ct": row.get("ct_sha", row["patient"]),
                    "organ": row.get("organ", ""),
                }
            )
        origins = np.stack(
            [c.source.low + q - np.array(shape) // 2 for c, q in zip(cases, clicks)]
        )
        yield Batch(
            images,
            spacing.astype(np.float64),
            valid,
            torch.as_tensor(np.stack(masks), device=device),
            references,
            rows,
            [c.token for c in cases],
            origins,
        )
        seen += len(cases)
        if limit and seen >= limit:
            break
