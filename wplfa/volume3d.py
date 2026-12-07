"""Stage: 3-D evaluation of the 2-D attack (Reviewer 2, point 4).

No 3-D model and no retraining: the saved per-slice deltas are stacked back
into volumes and scored volumetrically. Three questions are answered.

  1 Volumetric overlap and boundary error. DSC, HD95 and ASD computed on the
    reassembled sub-volume with anisotropic spacing (dx, dy, dz), instead of
    averaging per-slice values. Errors on the end slices of a nodule, which
    2-D averaging hides, are counted here.
  2 Inter-slice continuity of the perturbation. For the clean volume and for
    the perturbed volume we measure the mean absolute difference between
    adjacent slices (a discrete total variation along z). The ratio
    tv_z(delta) / tv_z(clean) says how much new z-direction roughness the
    attack adds, i.e. how visible the attack would be once the slices are
    stacked, to a radiologist or to an automated QA check.
  3 Per-attack comparison of 1 and 2, so a spatially smooth perturbation and
    a slice-independent one can be told apart.

Only maximal runs of CONSECUTIVE retained slices of at least
cfg.min_run_length are scored, because a gap in z makes an adjacent-slice
difference meaningless.
"""
import glob
import os

import numpy as np
import pandas as pd

from .config import eps_tag
from .data import load_split


def _runs(idx, min_len):
    """Split sorted positions into maximal runs of consecutive slice indices."""
    out, cur = [], [0]
    for k in range(1, len(idx)):
        if idx[k] == idx[k - 1] + 1:
            cur.append(k)
        else:
            out.append(cur); cur = [k]
    out.append(cur)
    return [r for r in out if len(r) >= min_len]


def _surface_3d(mask):
    from scipy import ndimage
    if not mask.any():
        return mask
    return mask & ~ndimage.binary_erosion(
        mask, structure=ndimage.generate_binary_structure(3, 1))


def _dist_3d(pred, ref, spacing):
    from scipy import ndimage
    if not ref.any():
        return np.nan, np.nan
    if not pred.any():
        diag = float(np.linalg.norm(np.array(ref.shape) * np.array(spacing)))
        return diag, diag
    sp, sr = _surface_3d(pred), _surface_3d(ref)
    dr = ndimage.distance_transform_edt(~sr, sampling=spacing)
    dp = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d = np.concatenate([dr[sp], dp[sr]])
    return float(np.percentile(d, 95)), float(d.mean())


def _tv_z(vol):
    """Mean absolute difference between adjacent slices along z."""
    if vol.shape[0] < 2:
        return np.nan
    return float(np.abs(np.diff(vol, axis=0)).mean())


def run_volume3d(cfg, progress):
    import torch

    from .metrics import dice_iou_per_image
    from .runtime import get_device, set_deterministic
    from .train import load_trained_model

    out_dir = os.path.join(cfg.results_dir, "volume3d")
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    set_deterministic(allow_tf32=False)
    model, _ = load_trained_model(cfg, dev)
    images, masks, meta = load_split(cfg, "test", cfg.limit_test_slices)
    delta_files = sorted(glob.glob(os.path.join(cfg.results_dir, "eval", "delta", "*.npy")))

    # group test slices into (patient, series) and then into consecutive runs
    groups = []
    for (pid, suid), g in meta.groupby(["patient_id", "series_uid"], sort=True):
        g = g.sort_values("slice_index")
        pos = g.index.to_numpy()
        sidx = g["slice_index"].to_numpy()
        for run in _runs(sidx, cfg.min_run_length):
            groups.append((pid, suid, pos[run], sidx[run]))
    progress.info(f"{len(groups)} consecutive run(s) of >= {cfg.min_run_length} slices",
                  {"runs": len(groups), "delta_files": len(delta_files)})
    if not groups:
        progress.warn("no run long enough for 3-D scoring; stage produces headers only")

    def spacing_of(rows):
        dz = float(meta.loc[rows, "slice_spacing_mm"].median())
        dxy = float(meta.loc[rows, "pixel_spacing_mm"].median())
        return (dz, dxy, dxy)

    def predict(vol):
        preds = []
        with torch.no_grad():
            for i in range(0, len(vol), cfg.eval_batch_size):
                x = torch.from_numpy(vol[i:i + cfg.eval_batch_size]).to(dev).float().unsqueeze(1)
                preds.append((model(x) > 0).cpu().numpy()[:, 0])
        return np.concatenate(preds)

    rows = []
    jobs = [("Clean", None, 0.0)] + [
        (os.path.basename(f)[:-4].split("__eps")[0],
         f, float(os.path.basename(f)[:-4].split("__eps")[1].replace("of255", "").replace("p", ".")))
        for f in delta_files]
    progress.start("volume3d", len(jobs) * max(len(groups), 1))
    for attack, dfile, eps255 in jobs:
        delta = np.load(dfile, mmap_mode="r") if dfile else None
        for pid, suid, pos, sidx in groups:
            clean = np.asarray(images[pos], dtype=np.float32)
            ref = np.asarray(masks[pos], dtype=bool)
            adv = clean if delta is None else np.clip(
                clean + np.asarray(delta[pos], dtype=np.float32), 0.0, 1.0)
            pred = predict(adv)
            sp = spacing_of(pos)
            inter = float((pred & ref).sum())
            dsc3 = 2 * inter / (pred.sum() + ref.sum()) if (pred.sum() + ref.sum()) else np.nan
            iou3 = inter / float((pred | ref).sum()) if (pred | ref).any() else np.nan
            hd95, asd = _dist_3d(pred, ref, sp)
            tv_clean, tv_adv = _tv_z(clean), _tv_z(adv)
            tv_delta = _tv_z(adv - clean)
            rows.append({"attack": attack, "eps_255": eps255, "patient_id": pid,
                         "series_uid": suid, "z_start": int(sidx[0]),
                         "n_slices": len(pos), "dz_mm": sp[0], "dxy_mm": sp[1],
                         "dsc_3d": dsc3, "iou_3d": iou3, "hd95_3d_mm": hd95,
                         "asd_3d_mm": asd, "tv_z_clean": tv_clean, "tv_z_adv": tv_adv,
                         "tv_z_delta": tv_delta,
                         "tv_z_ratio": tv_delta / tv_clean if tv_clean else np.nan})
            progress.update(1, f"{attack} {pid} z{sidx[0]}")
        if not groups:
            progress.update(1, f"{attack} (no run)")
    per = pd.DataFrame(rows, columns=["attack", "eps_255", "patient_id", "series_uid",
                                      "z_start", "n_slices", "dz_mm", "dxy_mm", "dsc_3d",
                                      "iou_3d", "hd95_3d_mm", "asd_3d_mm", "tv_z_clean",
                                      "tv_z_adv", "tv_z_delta", "tv_z_ratio"])
    per.to_csv(os.path.join(out_dir, "volume3d_per_run.csv"), index=False)
    if len(per):
        summ = per.groupby(["attack", "eps_255"], dropna=False)[
            ["dsc_3d", "iou_3d", "hd95_3d_mm", "asd_3d_mm", "tv_z_clean", "tv_z_delta",
             "tv_z_ratio"]].mean().reset_index()
    else:
        summ = per.drop(columns=["patient_id", "series_uid", "z_start"])
    summ.to_csv(os.path.join(out_dir, "volume3d_summary.csv"), index=False)
    progress.done(metrics={"runs": len(groups), "rows": len(per)})
    return out_dir
