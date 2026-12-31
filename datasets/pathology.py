"""First nontrivial BCNB test region per patient in sorted tile order."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image as PILImage

SIDE = 224


def load_bcnb_split(root: Path, split: str = "test", limit: int = 0) -> list[dict]:
    id_file = root / "dataset-splitting" / f"{split}_id.txt"
    pids = [line.strip() for line in id_file.read_text().splitlines() if line.strip()]
    items = []
    for pid in pids:
        im_dir = root / "tumor_regions" / pid
        mk_dir = root / "tumor_regions_mask" / pid
        if not (im_dir.is_dir() and mk_dir.is_dir()):
            continue
        fnames = sorted(
            [
                p.name
                for p in im_dir.iterdir()
                if p.suffix.lower() in (".png", ".jpg", ".jpeg")
            ]
        )
        chosen = None
        for fn in fnames:
            mk_p = mk_dir / f"mask_{fn}"
            if not mk_p.is_file():
                continue
            im = (
                PILImage.open(im_dir / fn)
                .convert("RGB")
                .resize((SIDE, SIDE), PILImage.BILINEAR)
            )
            mk = PILImage.open(mk_p).convert("L").resize((SIDE, SIDE), PILImage.NEAREST)
            im_np = np.asarray(im, dtype=np.uint8)
            mk_np = (np.asarray(mk) > 127).astype(np.uint8)
            fg_frac = float(mk_np.mean())
            if 0.02 <= fg_frac <= 0.95:
                chosen = {
                    "id": f"bcnb_{pid}_{fn}",
                    "patient": pid,
                    "cluster": pid,
                    "source": pid,
                    "img_chw": torch.from_numpy(im_np.transpose(2, 0, 1).copy()),
                    "gt_hw": mk_np,
                    "fg_frac": fg_frac,
                }
                break
        if chosen is not None:
            items.append(chosen)
            if limit > 0 and len(items) >= limit:
                break
    return items


def prepare(root: Path, output: Path):
    rows = load_bcnb_split(root)
    dest = output / "bcnb"
    dest.mkdir(parents=True)
    np.save(dest / "image.npy", np.stack([r["img_chw"].numpy() for r in rows]))
    np.save(dest / "truth.npy", np.stack([r["gt_hw"] for r in rows])[:, None])
    (dest / "index.json").write_text(
        json.dumps([{"id": str(i), "cluster": str(i)} for i in range(len(rows))])
    )
