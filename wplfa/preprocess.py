"""Stage 1: preprocessing with the LUNA16 inclusion criteria (Bab III 3.4).

Per scan (parallelisable):
  1. scan level  : slice thickness <= 2.5 mm
  2. nodule level: >= 3 readers, median diameter >= 3 mm, median-high
                   malignancy >= 3
  3. slice level : largest qualifying cross-section on the slice >= 7.07 mm^2
                   and no NON-qualifying annotated nodule on the slice
                   (otherwise a visible nodule would be labelled background)
  4. clean scans (no annotation at all): n_clean slices evenly spaced in the
     30%-70% depth range
Images: HU window [-1000, 400] -> [0, 1], lung field mask (convex hull per
lung, so juxtapleural nodules are kept), resized to 512 if needed.

Pack (single job): stratified patient-level split 80/10/10 with seed 42.
"""
import json
import os
import statistics

import numpy as np
import pandas as pd

from .compat import import_pylidc

STAT_KEYS = ["scans", "excluded_thickness", "clusters", "fail_readers",
             "fail_diameter", "fail_malignancy", "qualifying_nodules",
             "candidate_slices", "excluded_small_area", "excluded_nonqualifying_overlap",
             "positive_slices", "clean_scans", "clean_slices", "scans_without_output"]


def _scan_key(row):
    return f"{row['patient_id']}__{row['series_uid'][-12:]}"


def _window(hu, cfg):
    return np.clip((hu - cfg.hu_min) / (cfg.hu_max - cfg.hu_min), 0.0, 1.0)


def _lung_mask_3d(vol, cfg):
    from scipy import ndimage
    air = vol < cfg.lung_air_threshold_hu
    lab, n = ndimage.label(air)
    if n == 0:
        return np.zeros_like(air)
    border = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(),
                                       lab[:, 0].ravel(), lab[:, -1].ravel()]))
    sizes = ndimage.sum(air, lab, index=np.arange(1, n + 1))
    border = set(border.tolist())
    cand = [(s, i + 1) for i, s in enumerate(sizes) if (i + 1) not in border]
    if not cand:
        return np.zeros_like(air)
    cand.sort(reverse=True)
    largest = cand[0][0]
    keep = [i for s, i in cand[:2]] + [i for s, i in cand[2:] if s >= 0.25 * largest]
    return np.isin(lab, keep)


def _body_mask_slice(hu, cfg):
    """Patient body: HU above the soft-tissue threshold, largest connected
    component, holes filled. Used for the in-body SSIM of change C."""
    from scipy import ndimage
    m = hu > cfg.body_threshold_hu
    m = ndimage.binary_closing(m, iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones(hu.shape, dtype=bool)
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    return ndimage.binary_fill_holes(lab == (int(np.argmax(sizes)) + 1))


def _lung_mask_slice(m2d):
    from scipy import ndimage
    from skimage.morphology import convex_hull_image
    m = ndimage.binary_fill_holes(m2d)
    lab, n = ndimage.label(m)
    out = np.zeros_like(m)
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() >= 100:
            out |= convex_hull_image(comp)
    return ndimage.binary_dilation(out, iterations=3)


def _resize(img, size, order):
    if img.shape == (size, size):
        return img
    from skimage.transform import resize
    return resize(img, (size, size), order=order, preserve_range=True,
                  anti_aliasing=False).astype(img.dtype)


def process_scan(cfg, row, progress=None):
    """Write per_scan/<key>.npz and <key>.json. Returns the stats dict."""
    os.makedirs(cfg.per_scan_dir, exist_ok=True)
    key = _scan_key(row)
    out_npz = os.path.join(cfg.per_scan_dir, key + ".npz")
    out_json = os.path.join(cfg.per_scan_dir, key + ".json")
    if os.path.exists(out_json):
        with open(out_json, encoding="utf-8") as fh:
            return json.load(fh)["stats"]

    pl, consensus = import_pylidc(cfg.raw_dir)
    st = {k: 0 for k in STAT_KEYS}
    st["scans"] = 1
    slices = []          # (z, image, mask, meta)
    scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == row["series_uid"]).first()

    if scan.slice_thickness > cfg.max_slice_thickness_mm:
        st["excluded_thickness"] = 1
    else:
        clusters = scan.cluster_annotations(verbose=False)
        st["clusters"] = len(clusters)
        qual, nonqual = [], []
        for c in clusters:
            if len(c) < cfg.min_readers:
                st["fail_readers"] += 1; nonqual.append(c); continue
            if statistics.median(a.diameter for a in c) < cfg.min_diameter_mm:
                st["fail_diameter"] += 1; nonqual.append(c); continue
            if statistics.median_high(a.malignancy for a in c) < cfg.min_malignancy:
                st["fail_malignancy"] += 1; nonqual.append(c); continue
            qual.append(c)
        st["qualifying_nodules"] = len(qual)

        selected = []    # (z, mask2d or None, meta)
        need_volume = bool(qual) or not clusters
        vol = scan.to_volume(verbose=False).astype(np.float32) if need_volume else None
        if qual:
            h, w, nz = vol.shape
            pos = np.zeros(vol.shape, dtype=bool)
            areas = np.zeros((len(qual), nz))
            mal = []
            for k, c in enumerate(qual):
                cmask, cbbox, _ = consensus(c, clevel=cfg.consensus_level,
                                            pad=[(h, h), (w, w), (0, 0)])
                full = np.zeros(vol.shape, dtype=bool)
                full[cbbox] = cmask
                pos |= full
                areas[k] = full.sum(axis=(0, 1)) * float(scan.pixel_spacing) ** 2
                mal.append(statistics.median_high(a.malignancy for a in c))
            blocked = set()
            for c in nonqual:
                for a in c:
                    zb = a.bbox()[2]
                    blocked.update(range(zb.start, zb.stop))
            cand = np.where(areas.max(axis=0) > 0)[0]
            st["candidate_slices"] = int(len(cand))
            for z in cand:
                if areas[:, z].max() < cfg.min_area_mm2:
                    st["excluded_small_area"] += 1; continue
                if z in blocked:
                    st["excluded_nonqualifying_overlap"] += 1; continue
                selected.append((int(z), pos[:, :, z], {
                    "has_nodule": 1, "n_nodules": int((areas[:, z] > 0).sum()),
                    "nodule_area_mm2": float(pos[:, :, z].sum() * float(scan.pixel_spacing) ** 2),
                    "malignancy_max": int(max(m for m, a in zip(mal, areas[:, z]) if a > 0))}))
            st["positive_slices"] = len(selected)
        elif not clusters:
            nz = vol.shape[2]
            lo, hi = cfg.clean_depth_range
            zs = np.unique(np.linspace(lo * (nz - 1), hi * (nz - 1),
                                       cfg.n_clean_slices).round().astype(int))
            st["clean_scans"] = 1
            for z in zs:
                selected.append((int(z), None, {"has_nodule": 0, "n_nodules": 0,
                                                "nodule_area_mm2": 0.0, "malignancy_max": 0}))
            st["clean_slices"] = len(selected)

        if selected:
            lung3d = _lung_mask_3d(vol, cfg) if cfg.lung_mask else None
            for z, m2d, meta in selected:
                hu = vol[:, :, z]
                img = _window(hu, cfg)
                body = _body_mask_slice(hu, cfg)
                frac = 1.0
                if lung3d is not None:
                    lm = _lung_mask_slice(lung3d[:, :, z])
                    img = img * lm
                    body = body & lm
                    if m2d is not None and m2d.sum() > 0:
                        frac = float((lm & m2d).sum() / m2d.sum())
                mask = m2d if m2d is not None else np.zeros(img.shape, dtype=bool)
                img = _resize(img.astype(np.float32), cfg.image_size, order=1)
                mask = _resize(mask.astype(np.uint8), cfg.image_size, order=0)
                body = _resize(body.astype(np.uint8), cfg.image_size, order=0)
                spacing = float(scan.pixel_spacing) * vol.shape[0] / cfg.image_size
                thick = float(scan.slice_thickness)
                meta = dict(meta, slice_index=z, nodule_in_lung_frac=frac,
                            pixel_spacing_mm=spacing, slice_thickness_mm=thick,
                            slice_spacing_mm=float(scan.slice_spacing or thick))
                slices.append((img, mask, body, meta))

    if not slices:
        st["scans_without_output"] = 1
    else:
        np.savez(out_npz,
                 images=np.stack([s[0] for s in slices]).astype(np.float16),
                 masks=np.stack([s[1] for s in slices]).astype(np.uint8),
                 bodies=np.stack([s[2] for s in slices]).astype(np.uint8))
    record = {"key": key, "patient_id": row["patient_id"], "series_uid": row["series_uid"],
              "stats": st, "slices": [s[3] for s in slices]}
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(record, fh)
    return st


def process_rows(cfg, rows, progress):
    progress.start("preprocess", len(rows))
    agg = {k: 0 for k in STAT_KEYS}
    for row in rows:
        try:
            st = process_scan(cfg, row)
        except Exception as exc:
            progress.error(f"{row['patient_id']} failed: {exc!r}")
            raise
        for k in STAT_KEYS:
            agg[k] += st.get(k, 0)
        progress.update(1, row["patient_id"],
                        {"pos": st["positive_slices"], "clean": st["clean_slices"],
                         "qual": st["qualifying_nodules"]})
    progress.done(metrics={k: agg[k] for k in ("positive_slices", "clean_slices",
                                                "qualifying_nodules")})
    return agg


def _split_patients(patients, fractions, rng):
    patients = sorted(patients)
    rng.shuffle(patients)
    n = len(patients)
    if n == 0:
        return [], [], []
    n_val = max(1, round(fractions[1] * n)) if n >= 3 else 0
    n_test = max(1, round(fractions[2] * n)) if n >= 3 else 0
    n_train = n - n_val - n_test
    return (patients[:n_train], patients[n_train:n_train + n_val],
            patients[n_train + n_val:])


def pack(cfg, progress):
    """Aggregate per-scan outputs, write data_flow.csv, split and pack."""
    import glob
    progress.start("pack_scan", 0)
    recs = []
    for p in sorted(glob.glob(os.path.join(cfg.per_scan_dir, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            recs.append(json.load(fh))
    agg = {k: sum(r["stats"].get(k, 0) for r in recs) for k in STAT_KEYS}
    flow = pd.DataFrame([{"criterion": k, "count": v} for k, v in agg.items()])
    flow.to_csv(os.path.join(cfg.processed_dir, "data_flow.csv"), index=False)
    progress.info("data flow written", agg)

    pos_pat = sorted({r["patient_id"] for r in recs if any(s["has_nodule"] for s in r["slices"])})
    clean_pat = sorted({r["patient_id"] for r in recs if r["slices"]} - set(pos_pat))
    rng = np.random.default_rng(cfg.seed)
    split_of = {}
    for group in (pos_pat, clean_pat):
        tr, va, te = _split_patients(group, cfg.split_fractions, rng)
        split_of.update({p: "train" for p in tr})
        split_of.update({p: "val" for p in va})
        split_of.update({p: "test" for p in te})
    pd.DataFrame([{"patient_id": p, "split": s,
                   "has_nodule_patient": int(p in pos_pat)} for p, s in sorted(split_of.items())]
                 ).to_csv(os.path.join(cfg.processed_dir, "split_patients.csv"), index=False)

    for split in ("train", "val", "test"):
        members = [r for r in recs if r["slices"] and split_of.get(r["patient_id"]) == split]
        n = sum(len(r["slices"]) for r in members)
        progress.start(f"pack_{split}", n)
        size = cfg.image_size
        img_mm = np.lib.format.open_memmap(os.path.join(cfg.processed_dir, f"images_{split}.npy"),
                                           mode="w+", dtype=np.float16, shape=(n, size, size))
        msk_mm = np.lib.format.open_memmap(os.path.join(cfg.processed_dir, f"masks_{split}.npy"),
                                           mode="w+", dtype=np.uint8, shape=(n, size, size))
        bod_mm = np.lib.format.open_memmap(os.path.join(cfg.processed_dir, f"bodies_{split}.npy"),
                                           mode="w+", dtype=np.uint8, shape=(n, size, size))
        meta_rows, i = [], 0
        for r in members:
            with np.load(os.path.join(cfg.per_scan_dir, r["key"] + ".npz")) as z:
                imgs, msks, bods = z["images"], z["masks"], z["bodies"]
            for j, s in enumerate(r["slices"]):
                img_mm[i], msk_mm[i], bod_mm[i] = imgs[j], msks[j], bods[j]
                meta_rows.append(dict(index=i, patient_id=r["patient_id"],
                                      series_uid=r["series_uid"], **s))
                i += 1
            progress.update(len(r["slices"]), r["patient_id"])
        img_mm.flush(); msk_mm.flush(); bod_mm.flush()
        del img_mm, msk_mm, bod_mm
        meta = pd.DataFrame(meta_rows, columns=["index", "patient_id", "series_uid",
                                                "slice_index", "has_nodule", "n_nodules",
                                                "nodule_area_mm2", "malignancy_max",
                                                "nodule_in_lung_frac", "pixel_spacing_mm",
                                                "slice_thickness_mm", "slice_spacing_mm"])
        meta.to_csv(os.path.join(cfg.processed_dir, f"meta_{split}.csv"), index=False)
        progress.done(metrics={"slices": n, "patients": len({r['patient_id'] for r in members}),
                               "nodule_slices": int(meta["has_nodule"].sum()) if n else 0})
    return agg
