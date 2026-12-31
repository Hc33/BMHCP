"""Prepare strict QaTa-COV19 and MosMedData+ splits in spreadsheet row order."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from datasets.volumes import key


def names(tag, fn):
    f = Path(fn).stem
    if tag == "qata":
        assert f.startswith("mask_")
        f = f[5:]
        if f.startswith("sub-"):
            k = f.split("_")[0]
            return ("sub", k, None)
        return (f.split("_")[0][:15] if f.startswith("covid_") else "other", None, None)
    if f.startswith(("Jun_coronacases_", "Jun_radiopaedia_", "Morozov_study_")):
        series, z = f.rsplit("_", 1)
        assert z.isdigit()
        return (f.split("_")[1] if f.startswith("Jun_") else "Morozov", series, int(z))
    assert f.startswith("bjorke_")
    return ("bjorke", None, None)


def excel(path):
    import openpyxl

    w = openpyxl.load_workbook(path, data_only=True, read_only=True)
    try:
        rows = [
            (str(v[0]).strip(), str(v[1]).strip() if v[1] is not None else "")
            for v in w.active.values
            if v[0] is not None
        ]
    finally:
        w.close()
    assert rows[0][0].lower() == "image"
    assert len(rows) - 1 == len({r[0] for r in rows[1:]})
    return rows[1:]


def prepare(root: Path, sheets: Path, output: Path, tag: str):
    """Read img/ and labelcol/ plus Train_text.xlsx, Val_text.xlsx and Test_text.xlsx."""
    import cv2

    cv2.setNumThreads(1)
    dest = output / tag
    occupied = set()
    kept = {}
    for split in ("Test", "Train", "Val"):
        listing = excel(sheets / (split + "_text.xlsx"))
        images = np.empty((len(listing), 3, 224, 224), np.uint8)
        labels = np.empty((len(listing), 1, 224, 224), np.uint8)
        rows = []
        grayscale = True
        for j, (name, _) in enumerate(listing):
            assert Path(name).name == name
            filename = name[5:] if tag == "qata" else name
            x = cv2.imread(str(root / "img" / filename), cv2.IMREAD_COLOR)
            y = cv2.imread(str(root / "labelcol" / name), cv2.IMREAD_GRAYSCALE)
            assert x.shape[:2] == y.shape
            grayscale &= np.array_equal(x[:, :, 0], x[:, :, 1]) and np.array_equal(
                x[:, :, 1], x[:, :, 2]
            )
            images[j] = cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR)[
                :, :, ::-1
            ].transpose(2, 0, 1)
            labels[j, 0] = cv2.resize(y, (224, 224), interpolation=cv2.INTER_LINEAR) > 0
            source, series, _ = names(tag, name)
            rows.append(
                {
                    "id": key("qm|" + tag + "|" + name),
                    "cluster": key("qm|" + tag + "|" + series) if series else "",
                    "source": source,
                }
            )
        kept[split] = {
            r["id"]: r["cluster"]
            for r in rows
            if split == "Test" or (r["cluster"] and r["cluster"] not in occupied)
        }
        occupied.update(kept[split].values())
        folder = dest / split
        folder.mkdir(parents=True)
        np.save(folder / "image.npy", images[:, :1] if grayscale else images)
        np.save(folder / "truth.npy", labels)
        (folder / "index.json").write_text(json.dumps(rows))
    (dest / "strict.json").write_text(json.dumps(kept))
