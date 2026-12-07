"""Stage 4: adversarial evaluation (Bab III 3.14.1).

For each attack and budget, per image: DSC, IoU, SSIM, L-inf and L2 of the
injected perturbation. Also stores delta = x_adv - x (input of the spectral
stage) and the per-iteration loss curve (convergence check of T = 20).
Sensitivity: alpha in {0.5, 1, 2}/255 at eps = 4/255 for every attack except
the step-size-free AutoAttack.

Each (attack, eps, alpha) combination is one CSV file, so an interrupted run
resumes by skipping files that already exist.
"""
import glob
import os
import time

import numpy as np
import pandas as pd
import torch

from . import haar
from .attacks import ALPHA_FREE, batch_seed, run_attack
from .config import eps_tag
from .data import load_split
from .metrics import dice_iou_per_image, ssim_per_image, surface_distances_per_image
from .runtime import get_device, gpu_name, seed_everything, set_deterministic, sync
from .train import load_trained_model


def _ensure_dir(path):
    """Create `path` if it is missing, and accept it if it is already there.

    os.makedirs(..., exist_ok=True) still raises FileExistsError when the path
    exists but is not reported as a directory, which happens on a mounted
    network volume where directories are implied by the keys of the files
    inside them rather than stored as real entries. Writing into the path is
    what matters here, so an existing path is accepted and only a genuine
    failure to create one is raised."""
    try:
        os.makedirs(path, exist_ok=True)
    except FileExistsError:
        pass
    if not os.path.isdir(path):
        probe = os.path.join(path, ".writable")
        try:
            with open(probe, "w"):
                pass
            os.remove(probe)
        except OSError as exc:
            raise NotADirectoryError(
                f"{path} exists but cannot be written into: {exc}") from exc


def _dirs(cfg):
    base = os.path.join(cfg.results_dir, "eval")
    d = {k: os.path.join(base, k) for k in ("per_image", "delta", "loss_curves")}
    for v in d.values():
        _ensure_dir(v)
    d["base"] = base
    return d


def _tag(attack, eps, alpha, steps):
    a = "na" if attack in ALPHA_FREE else eps_tag(alpha)
    return f"{attack}__eps{eps_tag(eps)}__a{a}__T{steps}"


def jobs_for_attack(cfg, attack):
    """(eps, alpha, is_main) combinations evaluated for one attack.

    The step-size sensitivity analysis is run only for the six main attacks.
    It is a check on the choice of alpha, and that check is already answered by
    the main attacks; repeating it for every member of the momentum sweep would
    multiply the cost without adding evidence. The sweep therefore contributes
    only the three main perturbation budgets."""
    jobs = [(e, cfg.alpha, True) for e in cfg.eps_list]
    in_sweep = attack in set(cfg.mu_sweep_attacks)
    if attack not in ALPHA_FREE and not in_sweep:
        for a in cfg.sensitivity_alphas:
            if abs(a - cfg.alpha) > 1e-12:
                jobs.append((cfg.sensitivity_eps, a, False))
    return jobs


def _base_frame(meta):
    return meta[["index", "patient_id", "series_uid", "slice_index", "has_nodule"]].copy()


def evaluate_clean(cfg, progress):
    d = _dirs(cfg)
    out = os.path.join(d["per_image"], "Clean.csv")
    if os.path.exists(out):
        progress.skip("Clean.csv exists")
        return out
    dev = get_device()
    set_deterministic(allow_tf32=False)
    model, best_epoch = load_trained_model(cfg, dev)
    images, masks, bodies, meta = load_split(cfg, "test", cfg.limit_test_slices,
                                             with_body=True)
    bs = cfg.eval_batch_size
    nb = (len(images) + bs - 1) // bs
    progress.start("clean", nb, f"best_epoch={best_epoch} device={gpu_name()}")
    dsc, iou, hd, asd, emp = [], [], [], [], []
    spacing = meta["pixel_spacing_mm"].to_numpy(float)
    with torch.no_grad():
        for i in range(0, len(images), bs):
            x = torch.from_numpy(np.asarray(images[i:i + bs])).to(dev).float().unsqueeze(1)
            y = torch.from_numpy(np.asarray(masks[i:i + bs])).to(dev).float().unsqueeze(1)
            logits = model(x)
            d_, j_ = dice_iou_per_image(logits, y)
            h_, a_, e_ = surface_distances_per_image(logits, y, spacing[i:i + bs])
            dsc.append(d_); iou.append(j_); hd.append(h_); asd.append(a_); emp.append(e_)
            progress.update(1, "", {"dsc_running": float(np.nanmean(np.concatenate(dsc)))})
    df = _base_frame(meta)
    df["attack"], df["eps_255"], df["alpha_255"], df["steps"] = "Clean", 0.0, 0.0, 0
    df["dsc"], df["iou"] = np.concatenate(dsc), np.concatenate(iou)
    df["hd95_mm"], df["asd_mm"] = np.concatenate(hd), np.concatenate(asd)
    df["empty_pred"] = np.concatenate(emp)
    df["ssim"], df["ssim_body"] = 1.0, 1.0
    df["linf"], df["l2"] = 0.0, 0.0
    df.to_csv(out, index=False)
    progress.done(metrics={"dsc_mean": float(np.nanmean(df["dsc"])),
                           "iou_mean": float(np.nanmean(df["iou"])),
                           "hd95_mean_mm": float(np.nanmean(df["hd95_mm"])),
                           "asd_mean_mm": float(np.nanmean(df["asd_mm"]))})
    return out


def evaluate_attack(cfg, attack, progress, on_combo_done=None):
    d = _dirs(cfg)
    dev = get_device()
    seed_everything(cfg.seed)
    set_deterministic(allow_tf32=False)          # strict fp32 (Section 3.13.3)
    model, best_epoch = load_trained_model(cfg, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    images, masks, bodies, meta = load_split(cfg, "test", cfg.limit_test_slices,
                                             with_body=True)
    n, bs = len(images), cfg.eval_batch_size
    nb = (n + bs - 1) // bs
    written = []
    for eps, alpha, is_main in jobs_for_attack(cfg, attack):
        tag = _tag(attack, eps, alpha, cfg.steps)
        out_csv = os.path.join(d["per_image"], tag + ".csv")
        if os.path.exists(out_csv):
            progress.skip(f"{tag} exists")
            continue
        progress.start(tag, nb, f"best_epoch={best_epoch} device={gpu_name()}")
        delta_mm = None
        if is_main:
            delta_mm = np.lib.format.open_memmap(
                os.path.join(d["delta"], f"{attack}__eps{eps_tag(eps)}.npy"),
                mode="w+", dtype=np.float32, shape=(n,) + images.shape[1:])
        curves = np.zeros((n, cfg.steps + 1), dtype=np.float32)
        dsc, iou, ssim, ssim_b, linf, l2, hd, asd, emp = ([] for _ in range(9))
        purity = []
        spacing = meta["pixel_spacing_mm"].to_numpy(float)
        t_attack = 0.0
        for bi, i in enumerate(range(0, n, bs)):
            x = torch.from_numpy(np.asarray(images[i:i + bs])).to(dev).float().unsqueeze(1)
            y = torch.from_numpy(np.asarray(masks[i:i + bs])).to(dev).float().unsqueeze(1)
            sync(); t0 = time.time()
            x_adv, curve = run_attack(attack, model, x, y, eps, alpha, cfg.steps, cfg,
                                      seed=batch_seed(cfg, attack, eps, alpha, bi))
            sync(); t_attack += time.time() - t0
            with torch.no_grad():
                logits = model(x_adv)
            d_, j_ = dice_iou_per_image(logits, y)
            h_, a_, e_ = surface_distances_per_image(logits, y, spacing[i:i + len(x)])
            hd.append(h_); asd.append(a_); emp.append(e_)
            delta = (x_adv - x)[:, 0]
            dsc.append(d_); iou.append(j_)
            ssim.append(ssim_per_image(x, x_adv))
            ssim_b.append(ssim_per_image(x, x_adv, mask=bodies[i:i + len(x)] > 0))
            eb = haar.group_energy_numpy(delta.cpu().numpy(), cfg.wavelet,
                                         cfg.wavelet_levels)
            tot = sum(eb.values())
            purity.append(np.stack([np.where(tot > 0, eb[s] / tot, np.nan)
                                    for s in haar.SUBBANDS], axis=1))
            linf.append(delta.abs().flatten(1).max(1).values.cpu().numpy())
            l2.append(delta.flatten(1).norm(dim=1).cpu().numpy())
            curves[i:i + len(x)] = curve.cpu().numpy()
            if delta_mm is not None:
                delta_mm[i:i + len(x)] = delta.cpu().numpy()
            progress.update(1, "", {"dsc_running": float(np.nanmean(np.concatenate(dsc))),
                                    "ssim_running": float(np.mean(np.concatenate(ssim))),
                                    "attack_s": round(t_attack, 2)})
        if delta_mm is not None:
            delta_mm.flush(); del delta_mm
        np.save(os.path.join(d["loss_curves"], tag + ".npy"), curves)
        df = _base_frame(meta)
        df["attack"], df["eps_255"] = attack, round(eps * 255, 6)
        df["alpha_255"] = np.nan if attack in ALPHA_FREE else round(alpha * 255, 6)
        df["steps"], df["is_main"] = cfg.steps, int(is_main)
        df["dsc"], df["iou"] = np.concatenate(dsc), np.concatenate(iou)
        df["hd95_mm"], df["asd_mm"] = np.concatenate(hd), np.concatenate(asd)
        df["empty_pred"] = np.concatenate(emp)
        df["ssim"], df["ssim_body"] = np.concatenate(ssim), np.concatenate(ssim_b)
        df["linf"], df["l2"] = np.concatenate(linf), np.concatenate(l2)
        pur = np.concatenate(purity)
        for k, s in enumerate(haar.SUBBANDS):
            df[f"frac_{s}"] = pur[:, k]
        df["eta"] = 1.0 - df["frac_HH"]
        df.to_csv(out_csv, index=False)
        written.append(out_csv)
        progress.done(tag, {"dsc_mean": float(np.nanmean(df["dsc"])),
                            "hd95_mean_mm": float(np.nanmean(df["hd95_mm"])),
                            "empty_pred": int(df["empty_pred"].sum()),
                            "frac_LL_mean": float(np.nanmean(df["frac_LL"])),
                            "eta_mean": float(np.nanmean(df["eta"])),
                            "ssim_mean": float(df["ssim"].mean()),
                            "ssim_body_mean": float(np.nanmean(df["ssim_body"])),
                            "linf_max_255": float(df["linf"].max() * 255),
                            "attack_s": round(t_attack, 2)})
        if on_combo_done:
            on_combo_done()
    return written


def merge_results(cfg, progress):
    """per_image_main.csv (alpha = 2/255, T = 20, all eps) and
    per_image_alpha_sensitivity.csv; plus mean summaries and convergence."""
    d = _dirs(cfg)
    files = sorted(glob.glob(os.path.join(d["per_image"], "*.csv")))
    progress.start("merge", len(files))
    frames = []
    for f in files:
        frames.append(pd.read_csv(f)); progress.update(1, os.path.basename(f))
    allf = pd.concat(frames, ignore_index=True)
    if "is_main" not in allf:
        allf["is_main"] = 1
    allf["is_main"] = allf["is_main"].fillna(1).astype(int)
    main = allf[(allf["is_main"] == 1)]
    sens = allf[(allf["attack"] != "Clean") &
                (np.isclose(allf["eps_255"], cfg.sensitivity_eps * 255))]
    main.to_csv(os.path.join(d["base"], "per_image_main.csv"), index=False)
    sens.to_csv(os.path.join(d["base"], "per_image_alpha_sensitivity.csv"), index=False)

    COMBO = ["attack", "eps_255", "alpha_255"]
    SEG = ["dsc", "iou", "hd95_mm", "asd_mm"]
    VIS = ["ssim", "ssim_body"]

    def summary(df):
        """Aggregate to one row per attack-budget combination.

        The unit of analysis is the PATIENT, not the slice: a metric is first
        averaged over the slices of one patient, and the reported figures are
        the mean and the median of those per-patient values. Averaging over
        slices directly would weight patients by how many slices they
        contribute, which for this test set ranges from 1 to several dozen.

        Both the mean and the median are reported for every metric. They differ
        substantially for the surface distances, because a slice whose
        prediction is empty is assigned the image diagonal and so contributes a
        value two orders of magnitude above a typical one; the mean follows
        those cases and the median does not."""
        nod = df[df["has_nodule"] == 1]
        out = []

        # Segmentation metrics: defined only where the reference mask has a
        # nodule, so they rest on the patients that contain one.
        per_pat = nod.groupby(COMBO + ["patient_id"], dropna=False)[SEG].mean()
        g = per_pat.groupby(COMBO, dropna=False).agg(["mean", "median", "std"])
        g.columns = ["_".join(c) for c in g.columns]
        out.append(g)
        out.append(per_pat.groupby(COMBO, dropna=False).size().rename("n_patients"))
        out.append(nod.groupby(COMBO, dropna=False)["empty_pred"].sum())

        # Imperceptibility metrics: defined on every image, so every patient
        # contributes.
        vis = [c for c in VIS if c in df]
        if vis:
            pv = df.groupby(COMBO + ["patient_id"], dropna=False)[vis].mean()
            gv = pv.groupby(COMBO, dropna=False).agg(["mean", "median", "std"])
            gv.columns = ["_".join(c) for c in gv.columns]
            out.append(gv)

        # Properties of the perturbation itself. These describe one image each
        # rather than one patient, so they are summarised over images.
        img = {"linf": "max"}
        for extra in ("l2", "frac_LL", "frac_LH", "frac_HL", "frac_HH", "eta"):
            if extra in df:
                img[extra] = "mean"
        out.append(df.groupby(COMBO, dropna=False)[list(img)].agg(img))
        out.append(df.groupby(COMBO, dropna=False).size().rename("n_images"))

        res = out[0]
        for o in out[1:]:
            res = res.join(o)
        return res.reset_index()

    summary(main).to_csv(os.path.join(d["base"], "summary_main.csv"), index=False)
    summary(sens).to_csv(os.path.join(d["base"], "summary_alpha_sensitivity.csv"), index=False)

    conv = []
    for f in sorted(glob.glob(os.path.join(d["loss_curves"], "*.npy"))):
        c = np.load(f)
        mean = c.mean(axis=0)
        row = {"combo": os.path.basename(f)[:-4]}
        row.update({f"loss_it{t}": float(v) for t, v in enumerate(mean)})
        last, prev = mean[-1], mean[max(0, len(mean) - 1 - max(1, len(mean) // 10))]
        row["gain_last_10pct"] = float(last - prev)
        conv.append(row)
    pd.DataFrame(conv).to_csv(os.path.join(d["base"], "convergence_loss_curves.csv"), index=False)

    # Change B: sub-band purity of the perturbation that is actually injected,
    # i.e. after sign(), the L-inf projection and the [0,1] box constraint.
    # This is the empirical answer to the reviewer point that sign() and
    # clipping can reintroduce sub-bands the projected gradient had removed.
    if "frac_LL" in main:
        pur = (main[main["attack"] != "Clean"]
               .groupby(["attack", "eps_255"], dropna=False)
               [["frac_LL", "frac_LH", "frac_HL", "frac_HH", "eta"]]
               .agg(["mean", "std"]))
        pur.columns = ["_".join(c) for c in pur.columns]
        pur.reset_index().to_csv(os.path.join(d["base"], "subband_purity.csv"), index=False)
    progress.done(metrics={"rows_main": len(main), "rows_sensitivity": len(sens)})
