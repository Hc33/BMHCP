"""AMOS22 and KiTS19. Model spacing uses pitch units, not millimeters."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image as PILImage
from scipy.ndimage import label as cc_label
from scipy.ndimage import zoom

MARGIN = 34
SIDE_2D = 224
MIN_VOX_3D = 12
MIN_PX_2D = 100
MIN_VOX = 10
ORGANS_3D = {1: "spleen", 2: "rkid", 3: "lkid", 4: "gallb", 10: "panc"}
ORGANS_2D = {1: "spleen", 2: "rkid", 3: "lkid", 4: "gallb", 6: "liver", 10: "panc"}


def normalize_modality_agnostic_to_hu_equiv(
    vol: np.ndarray, is_mri: bool
) -> np.ndarray:
    """Match CT and MR foreground percentile ranges before spatial resampling."""
    v = vol.astype(np.float32)
    if is_mri:
        thr = float(np.percentile(v, 15.0))
        body = v > max(thr, 0.001)
        if body.sum() < 100:
            body = v > v.min()
    else:
        body = (v > -250.0) & (v < 400.0)
        if body.sum() < 100:
            body = v > -500.0
    vals = v[body]
    lo, hi = np.percentile(vals, [5.0, 95.0])
    scale = max(float(hi - lo), 0.001)
    norm = (v - lo) / scale * 400.0 - 200.0
    out = np.where(body, np.clip(norm, -420.0, 240.0), -1000.0)
    return np.rint(out).astype(np.int16)


def kits_split(rank: int) -> str:
    if rank < 120:
        return "train"
    if rank < 150:
        return "val"
    return "test"


def amos_scan(root: Path, output: Path, img_entry: str, split_3d: str, is_mri: bool):
    pitch = 5.0
    cid = Path(img_entry).name.replace(".nii.gz", "")
    im_nib = nib.as_closest_canonical(nib.load(root / img_entry))
    lb_nib = nib.as_closest_canonical(
        nib.load(root / img_entry.replace("imagesTr", "labelsTr"))
    )
    im_xyz = np.asarray(im_nib.dataobj, dtype=np.float32)
    lb_xyz = np.asarray(lb_nib.dataobj, dtype=np.uint8)
    zooms_xyz = np.asarray(im_nib.header.get_zooms()[:3], dtype=np.float64)
    assert im_xyz.shape == lb_xyz.shape
    slices = []
    if is_mri:
        # Robust [p1, p99] MRI display normalization to uint8 [0, 255]
        p1, p99 = np.percentile(im_xyz, [1.0, 99.0])
        im_u8 = np.clip(
            (im_xyz - p1) / max(float(p99 - p1), 1e-3) * 255.0, 0, 255
        ).astype(np.uint8)
        for oid, oname in ORGANS_2D.items():
            m = lb_xyz == oid
            if m.sum() < MIN_PX_2D:
                continue
            areas = m.sum(axis=(0, 1))
            z_best = int(np.argmax(areas))
            if int(areas[z_best]) < MIN_PX_2D:
                continue
            # Rotate both arrays before the fixed square model resize.
            sl_im = np.rot90(im_u8[:, :, z_best])
            sl_mk = np.rot90((lb_xyz[:, :, z_best] == oid).astype(np.uint8) * 255)
            im_pil = (
                PILImage.fromarray(sl_im, mode="L")
                .convert("RGB")
                .resize((SIDE_2D, SIDE_2D), PILImage.BILINEAR)
            )
            mk_pil = PILImage.fromarray(sl_mk, mode="L").resize(
                (SIDE_2D, SIDE_2D), PILImage.NEAREST
            )
            im_arr = np.asarray(im_pil, dtype=np.uint8)  # [224, 224, 3]
            mk_arr = (np.asarray(mk_pil) > 127).astype(np.uint8)  # [224, 224]
            fg_frac = float(mk_arr.mean())
            if fg_frac < 0.002 or fg_frac > 0.90:
                continue
            sid = f"{cid}_{oname}_z{z_best:03d}"

            slices.append(
                (
                    {
                        "id": sid,
                        "patient": cid,
                        "cluster": cid,
                        "organ": oname,
                        "organ_id": oid,
                    },
                    im_arr.transpose(2, 0, 1),
                    mk_arr,
                )
            )
    im_zyx = np.transpose(im_xyz, (2, 1, 0))
    lb_zyx = np.transpose(lb_xyz, (2, 1, 0))
    sp_zyx = zooms_xyz[::-1]  # [z, y, x] mm

    # Normalize BEFORE resampling so background air (-1000) stays crisp
    vol_norm = normalize_modality_agnostic_to_hu_equiv(im_zyx, is_mri=is_mri)
    factors = sp_zyx / pitch
    ct_r = zoom(vol_norm.astype(np.float32), factors, order=1, mode="nearest")
    ct_r = np.clip(np.rint(ct_r), -1024, 1024).astype(np.int16)
    lb_r = zoom(lb_zyx, factors, order=0, mode="nearest").astype(np.uint8)
    assert ct_r.shape == lb_r.shape

    out_3d = output / split_3d
    out_3d.mkdir(parents=True, exist_ok=True)
    full_shape = np.asarray(ct_r.shape, dtype=np.int32)
    aff = np.diag([pitch, pitch, pitch, 1.0]).astype(np.float64)

    rows_3d = []
    for oid, oname in ORGANS_3D.items():
        fg_full = np.argwhere(lb_r == oid).astype(np.int32)
        if len(fg_full) < MIN_VOX_3D:
            continue
        lo = np.maximum(fg_full.min(0) - MARGIN, 0)
        hi = np.minimum(fg_full.max(0) + MARGIN + 1, full_shape)
        ct_crop = ct_r[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        fg_rel = (fg_full - lo).astype(np.int32)
        lid = f"{cid}_{oname}"

        store(out_3d, lid, ct_crop, fg_rel, lo, full_shape, aff)
        rows_3d.append({"id": lid, "patient": cid, "organ": oname, "organ_id": oid})
    return slices, rows_3d


def store(folder, token, ct, fg, low, shape, affine):
    np.savez_compressed(
        folder / (token + ".npz"),
        ct=ct,
        fg=fg,
        low=low.astype(np.int32),
        native_shape=shape,
        affine=affine,
        spacing=np.ones(3, dtype=np.float32),
    )


def kits_scan(root: Path, output: Path, cid: str, split: str):
    pitch = 3.5
    p = root / cid
    im_nib = nib.load(str(p / "imaging.nii.gz"))
    sg_nib = nib.load(str(p / "segmentation.nii.gz"))
    sp = np.linalg.norm(sg_nib.affine[:3, :3], axis=0).astype(np.float64)
    im = np.asarray(im_nib.dataobj, dtype=np.float32)
    sg = np.asarray(sg_nib.dataobj, dtype=np.uint8)
    assert im.shape == sg.shape, f"Shape mismatch {cid}: {im.shape} vs {sg.shape}"

    # Resample whole scan to fixed isotropic 3.5 mm grid (order=1 linear CT, order=0 nearest tumor mask)
    factors = sp / pitch
    ct_r = zoom(im, factors, order=1, mode="nearest")
    ct_r = np.clip(np.rint(ct_r), -1024, 1024).astype(np.int16)
    tum_r = zoom((sg == 2).astype(np.uint8), factors, order=0, mode="nearest") > 0
    assert ct_r.shape == tum_r.shape

    # Connected components (26-connectivity) so bilateral/multi-focal tumors each get a clean localization click
    struct = np.ones((3, 3, 3), dtype=np.int32)
    comp, n_cc = cc_label(tum_r, structure=struct)
    sizes = [(k, int(np.count_nonzero(comp == k))) for k in range(1, n_cc + 1)]
    kept = [k for k, sz in sizes if sz >= MIN_VOX]
    if not kept and sizes:
        # Never drop a tumor patient; keep largest component if all < MIN_VOX
        kept = [max(sizes, key=lambda kv: kv[1])[0]]

    out_dir = output / split
    out_dir.mkdir(parents=True, exist_ok=True)
    full_shape = np.asarray(ct_r.shape, dtype=np.int32)
    # Build clean diagonal affine reflecting 3.5 mm isotropic resampled coordinates
    aff = np.diag([pitch, pitch, pitch, 1.0]).astype(np.float64)

    rows = []
    for li, k in enumerate(kept):
        fg_full = np.argwhere(comp == k).astype(np.int32)
        lo = np.maximum(fg_full.min(0) - MARGIN, 0)
        hi = np.minimum(fg_full.max(0) + MARGIN + 1, full_shape)
        ct_crop = ct_r[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        fg_rel = (fg_full - lo).astype(np.int32)
        lid = f"{cid}_t{li}"

        store(out_dir, lid, ct_crop, fg_rel, lo, full_shape, aff)
        rows.append({"id": lid, "patient": cid})
    return rows


def prepare_kits(root: Path, output: Path):
    names = sorted(p.name for p in root.glob("case_*") if p.is_dir())
    assert len(names) == 210
    names.sort(
        key=lambda c: hashlib.sha256(f"H5|kits19|split|{c}".encode()).hexdigest()
    )
    groups = defaultdict(list)
    for i, cid in enumerate(names):
        split = "kits_" + kits_split(i)
        groups[split].extend(kits_scan(root, output, cid, split))
    for group, rows in groups.items():
        (output / group / "index.json").write_text(
            json.dumps(sorted(rows, key=lambda r: r["id"]))
        )


def prepare_amos(root: Path, output: Path):
    """Root contains the unpacked AMOS22 directory. Hash the official archive member names."""
    names = sorted(
        p.relative_to(root).as_posix()
        for p in (root / "AMOS22/imagesTr").glob("*.nii.gz")
    )
    slices = []
    groups = defaultdict(list)
    for modality in ("ct", "mri"):
        mri = modality == "mri"
        subset = [
            n for n in names if (int(n.split("_")[-1].split(".")[0]) >= 500) == mri
        ]
        assert len(subset) == (40 if mri else 200)
        subset.sort(
            key=lambda n: hashlib.sha256(f"H8|amos|{modality}|{n}".encode()).hexdigest()
        )
        for i, name in enumerate(subset):
            group = (
                "amos_mri_all"
                if mri
                else "amos_ct_" + ("train" if i < 140 else "val" if i < 160 else "test")
            )
            images, rows = amos_scan(root, output, name, group, mri)
            groups[group].extend(rows)
            slices.extend(images)
            if mri:
                target = "amos_mri_train" if i < 20 else "amos_mri_test"
                groups[target].extend(rows)
                (output / target).mkdir(exist_ok=True)
                for row in rows:
                    file = row["id"] + ".npz"
                    (output / target / file).hardlink_to(output / group / file)

    def order(r):
        return r["patient"], r["organ_id"]

    for group, rows in groups.items():
        (output / group / "index.json").write_text(json.dumps(sorted(rows, key=order)))
    folder = output / "amos_mri"
    folder.mkdir()
    meta, x, y = zip(*sorted(slices, key=lambda t: order(t[0])))
    np.save(folder / "image.npy", np.stack(x))
    np.save(folder / "truth.npy", np.stack(y)[:, None])
    (folder / "index.json").write_text(json.dumps(meta))
