"""Chest cohort preparation. Only the reference builder accesses source annotations."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from datasets.volumes import key


def mhd(p):
    r = dict(
        line.split(" = ", 1) for line in p.read_text().splitlines() if " = " in line
    )
    assert r["BinaryDataByteOrderMSB"] == "False" and r["CompressedData"] == "False"
    shp = tuple(map(int, r["DimSize"].split()))[::-1]
    sp = np.fromstring(r["ElementSpacing"], sep=" ")[::-1]
    transform = np.eye(4)
    transform[:3, :3] = np.fromstring(r["TransformMatrix"], sep=" ").reshape(
        3, 3
    ).T @ np.diag(sp[::-1])
    transform[:3, 3] = np.fromstring(r["Offset"], sep=" ")
    return (r, shp, sp, transform)


def group_for(pid):
    return "pairval" if int(key("v123-pairs|" + pid, 64), 16) % 5 == 0 else "pairfit"


KEY = "ReX-v2/full-ct/20261214/v6.2"
SIZES = {"Seed": 50, "Pool": 700, "DevVal": 184, "Test": 200}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sample(rows, role):
    wanted = SIZES[role]
    n = len(rows)
    groups = Counter(r["pid"] for r in rows)
    strata = defaultdict(list)
    for pid, size in groups.items():
        strata[size].append(pid)
    selected = set()
    remaining = wanted
    for m in (3, 2, 1):
        rng = random.Random(int(sha(f"{KEY}|{role}|{m}".encode()), 16))
        members = sorted(strata[m])
        if m == 1:
            take = remaining
        else:
            q, rem = divmod(wanted * len(members), n)
            take = q + int(rng.randrange(n) < rem)
        assert 0 <= take <= len(members)
        selected.update(rng.sample(members, take))
        remaining -= take * m
    assert remaining == 0
    return (
        [r for r in rows if r["pid"] in selected],
        [r for r in rows if r["pid"] not in selected],
    )


def allocate(rows):
    split = {}
    for role in ("Test", "DevVal", "Seed"):
        split[role], rows = sample(rows, role)
    split["Pool"] = rows
    return {role: sorted(split[role], key=lambda r: r["id"]) for role in SIZES}


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def store(
    dest, group, patient, lesion, ct, spacing, affine, masks, signature, multi=False
):
    """Store native coordinates relative to a padded envelope. Never resample a chest lesion."""
    folder = dest / group
    folder.mkdir(exist_ok=True, parents=True)
    token = key("v123|target|" + lesion)
    union = np.unique(np.concatenate(masks), axis=0) if multi else masks[0]
    assert (
        ct.dtype == np.int16
        and len(union)
        and np.all(union >= 0)
        and np.all(union < ct.shape)
    )
    margin = np.array([32, 40, 40])
    low = np.maximum(union.min(0) - margin, 0)
    high = np.minimum(union.max(0) + margin + 1, ct.shape)
    crop = ct[tuple(map(slice, low, high))]
    fields = (
        {f"fg{i}": (m - low).astype(np.int16) for i, m in enumerate(masks)}
        if multi
        else {}
    )
    path = folder / (token + ".npz")
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            ct=crop,
            fg=(union - low).astype(np.int16),
            low=low,
            native_shape=ct.shape,
            spacing=spacing,
            affine=affine,
            **fields,
        )
    return {
        "id": token,
        "patient": key("v123|person|" + patient),
        "ct_sha": signature,
        "annotation_count": len(fields),
        "group": group,
    }


def rex_split(metadata):
    """Reproduce patient-disjoint image quotas before filtering category 2d."""
    items = {r["name"]: r for rows in metadata.values() for r in rows}
    assert len(items) == 1134
    roster = [
        {"name": n, "pid": "_".join(n.split("_")[:2]), "id": key("v6task|asset|" + n)}
        for n in sorted(items)
    ]
    for role, part in allocate(roster).items():
        if role == "Test":
            continue
        for row in part:
            patient = row["pid"]
            group = (
                "confirm"
                if role == "DevVal"
                else "tune"
                if int(key("v123-dev|" + patient, 64), 16) % 6 == 0
                else "fit"
            )
            item = items[row["name"]]
            channels = [int(k) for k, c in item["categories"].items() if c == "2d"]
            if channels:
                yield group, row, channels


def rex(root: Path, dest: Path):
    metadata = json.loads((root / "rex_main_dataset_v2.json").read_text())
    for group, row, channels in rex_split(metadata):
        name = row["name"]
        path = root / "ct" / name
        image = nib.load(path)
        masks = nib.load(root / "mask" / name)
        assert (
            nib.aff2axcodes(image.affine) == ("L", "P", "S")
            and masks.shape[1:] == image.shape
        )
        spacing = nib.affines.voxel_sizes(image.affine)[::-1].copy()
        volume = np.asarray(image.dataobj).T
        assert np.array_equal(volume, volume.astype(np.int16))
        labels = np.asarray(masks.dataobj)
        signature = file_hash(path)
        for channel in channels:
            instances = labels[channel].T
            for i in np.unique(instances[instances > 0]):
                lesion = f"rex|{row['id']}|{channel}|{i}"
                yield store(
                    dest,
                    group,
                    "rex|" + row["pid"],
                    lesion,
                    volume.astype(np.int16, copy=False),
                    spacing,
                    image.affine,
                    [np.argwhere(instances == i)],
                    signature,
                )


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def lidc(root: Path, dest: Path):
    """All four-reader cases are excluded from the paired training roster at patient level."""
    nodules = read_csv(root / "nodules.csv")
    heldout = {n["patient_id"] for n in nodules if int(n["n_annotations"]) == 4}
    labels = defaultdict(list)
    for a in read_csv(root / "annotations.csv"):
        labels[a["case_id"], a["nodule_id"]].append(a)
    for row in nodules:
        case, patient, nodule = row["case_id"], row["patient_id"], row["nodule_id"]
        count = int(row["n_annotations"])
        if count != 4 and (count not in (2, 3) or patient in heldout):
            continue
        group = "lidc" if count == 4 else group_for(patient)
        path = root / "images" / (case + ".nii.gz")
        image = nib.load(path)
        spacing = nib.affines.voxel_sizes(image.affine)[::-1].copy()
        masks = []
        for record in sorted(
            labels[case, nodule], key=lambda r: int(r["annotation_idx"])
        ):
            assert (
                record["tracking_uid"] == row["tracking_uid"]
                and record["series_uid"] == row["series_uid"]
            )
            mask = nib.load(root / record["mask_path"])
            assert mask.shape == image.shape and np.allclose(
                mask.affine, image.affine, rtol=0, atol=1e-4
            )
            masks.append(np.argwhere(np.asarray(mask.dataobj).T))
        assert len(masks) == count and all(len(m) for m in masks)
        yield store(
            dest,
            group,
            "lidc|" + patient,
            f"lidc|{case}|{nodule}",
            np.asarray(image.dataobj).T,
            spacing,
            image.affine,
            masks,
            file_hash(path),
            True,
        )


def nlst(root: Path, dest: Path):
    """Use the adjudicated one-segment-per-scan CSV with patient, image, indices. NPY indices are XYZ C-order."""
    pairs = read_csv(root / "segments.csv")
    assert len(pairs) == len({r["patient"] for r in pairs}) == 77
    for row in pairs:
        name = "nlst|" + row["patient"]
        path = root / row["image"]
        image = nib.load(path)
        assert nib.aff2axcodes(image.affine) == ("L", "P", "S")
        flat = np.load(root / row["indices"], allow_pickle=False)
        assert flat.ndim == 1 and np.all(np.diff(flat) > 0)
        coords = np.column_stack(np.unravel_index(flat, image.shape))[:, ::-1].copy()
        yield store(
            dest,
            "nlst",
            name,
            name,
            np.asarray(image.dataobj).T,
            nib.affines.voxel_sizes(image.affine)[::-1],
            image.affine,
            [coords],
            file_hash(path),
        )


def contour(root, series, reader, finding, obs, geometry):
    path = root / "masks" / (series + "_rad" + reader)
    header, shape, spacing, matrix = mhd(path.with_suffix(".mhd"))
    assert (
        shape == geometry[1]
        and np.allclose(spacing, geometry[2])
        and np.allclose(matrix, geometry[3])
    )
    assert header["ElementType"] == "MET_UCHAR"
    raw = np.memmap(path.with_suffix(".raw"), mode="r", dtype=np.uint8, shape=shape)
    coords = np.argwhere(raw == int(finding))
    volume = float(obs["Volume"])
    if abs(volume - 4 * np.pi * 1.5**3 / 3) < 1.0e-5 or len(coords) < 2:
        return None
    local = coords - coords.min(0)
    mask = np.zeros(local.max(0) + 1, dtype=bool)
    mask[tuple(local.T)] = True
    if not local[:, 0].max() or ndi.label(mask, structure=np.ones((3,) * 3))[1] != 1:
        return None
    mm = nib.affines.apply_affine(matrix, coords[:, ::-1])
    error = np.linalg.norm(mm - [float(obs[k]) for k in "xyz"], axis=1).min()
    if (
        abs(len(coords) * spacing.prod() - volume) > spacing.prod() + 1.0e-4
        or error > np.linalg.norm(spacing) + 1.0e-4
    ):
        return None
    return coords


def lndb(root: Path, dest: Path):
    """LNDb v4 extracted CSV and MHD/RAW pairs. Group duplicate volumes by the raw CT digest."""
    annotations = {
        (int(r["LNDbID"]), r["RadID"], r["FindingID"]): r
        for r in read_csv(root / "trainNodules.csv")
        if r["Nodule"] == "1"
    }
    merged = [r for r in read_csv(root / "trainNodules_gt.csv") if r["Nodule"] == "1"]
    for r in merged:
        i = int(r["LNDbID"])
        series = f"LNDb-{i:04d}"
        patient = "lndb|" + series
        path = root / "ct" / series
        geometry = mhd(path.with_suffix(".mhd"))
        readers = sorted(
            zip(r["RadID"].split(","), r["RadFindingID"].split(","), strict=True)
        )
        masks = []
        for reader, finding in readers:
            result = contour(
                root, series, reader, finding, annotations[i, reader, finding], geometry
            )
            if result is not None:
                masks.append(result)
        if not masks:
            continue
        raw = path.with_suffix(".raw")
        volume = np.memmap(raw, mode="r", dtype="<i2", shape=geometry[1])
        affine = np.diag([-1, -1, 1, 1]) @ geometry[3]
        yield store(
            dest,
            "lndb_full",
            patient,
            patient + "|" + r["FindingID"],
            volume,
            geometry[2],
            affine,
            masks,
            file_hash(raw),
            True,
        )


def prepare(root: Path, dest: Path, dataset: str):
    groups = defaultdict(list)
    for row in {"rex": rex, "nlst": nlst, "lidc": lidc, "lndb": lndb}[dataset](
        root, dest
    ):
        groups[row["group"]].append(row)
    for group, rows in groups.items():
        with (dest / group / "index.json").open("x") as stream:
            json.dump(sorted(rows, key=lambda r: r["id"]), stream)
        print(group, len(rows), "targets")
