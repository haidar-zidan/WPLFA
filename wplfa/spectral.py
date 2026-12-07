"""Stage 5: spectral analysis (Bab III 3.11, Bab V 5.7).

  * eta per image      = (E_LL + E_LH + E_HL) / E_total of the injected delta
                         (upper-bound estimate, Section 3.11.2)
  * sub-band fractions = share of delta energy in LL, LH, HL, HH
  * rho_eff            = (mean DSC_clean - mean DSC_attack) / (1 - mean SSIM)
  * SSIM sensitivity   = Gaussian noise projected onto ONE sub-band, scaled to
                         the Frobenius norm of a full +-eps perturbation,
                         added to clean test images; SSIM measured
                         (empirical test of inequality ssim-sensitivity)
"""
import glob
import os

import numpy as np
import pandas as pd

from . import haar
from .config import eps_tag
from .data import load_split
from .metrics import ssim_per_image


def run_spectral(cfg, progress):
    out = os.path.join(cfg.results_dir, "spectral")
    os.makedirs(out, exist_ok=True)
    ev = os.path.join(cfg.results_dir, "eval")
    files = sorted(glob.glob(os.path.join(ev, "delta", "*.npy")))
    progress.start("eta_per_image", len(files))
    rows = []
    for f in files:
        attack, eps_part = os.path.basename(f)[:-4].split("__eps")
        delta = np.load(f, mmap_mode="r")
        for i in range(0, len(delta), 64):
            e = haar.group_energy_numpy(np.asarray(delta[i:i + 64], dtype=np.float64),
                                        cfg.wavelet, cfg.wavelet_levels)
            tot = sum(e.values())
            for k in range(len(tot)):
                t = tot[k]
                rows.append({"attack": attack, "eps_tag": eps_part, "image": i + k,
                             "energy_total": t,
                             **{f"frac_{s}": (e[s][k] / t if t > 0 else np.nan) for s in haar.SUBBANDS},
                             "eta": ((t - e["HH"][k]) / t if t > 0 else np.nan)})
        progress.update(1, os.path.basename(f))
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(out, "spectral_per_image.csv"), index=False)

    main = pd.read_csv(os.path.join(ev, "per_image_main.csv"))
    clean = main[(main["attack"] == "Clean") & (main["has_nodule"] == 1)]
    dsc_clean = float(clean["dsc"].mean())
    summ = []
    for (attack, et), g in per.groupby(["attack", "eps_tag"]):
        m = main[(main["attack"] == attack) &
                 (main["eps_255"].map(lambda v: eps_tag(v / 255)) == et)]
        dsc = float(m[m["has_nodule"] == 1]["dsc"].mean())
        ssim = float(m["ssim"].mean())
        d_ssim = 1.0 - ssim
        summ.append({"attack": attack, "eps_tag": et, "n_images": len(g),
                     "eta_mean": g["eta"].mean(), "eta_median": g["eta"].median(),
                     **{f"frac_{s}_mean": g[f"frac_{s}"].mean() for s in haar.SUBBANDS},
                     "dsc_clean": dsc_clean, "dsc_attack": dsc, "delta_dsc": dsc_clean - dsc,
                     "ssim_mean": ssim, "delta_ssim": d_ssim,
                     "rho_eff": (dsc_clean - dsc) / d_ssim if d_ssim > 0 else np.nan})
    pd.DataFrame(summ).to_csv(os.path.join(out, "spectral_summary.csv"), index=False)
    progress.done(metrics={"combos": len(summ)})

    # ---------------------------------------------------- SSIM sensitivity
    import torch
    images, _, bodies, meta = load_split(cfg, "test", cfg.limit_test_slices,
                                        with_body=True)
    rng = np.random.default_rng(cfg.seed)
    k = min(cfg.ssim_sens_images, len(images))
    pick = np.sort(rng.choice(len(images), size=k, replace=False))
    x = torch.from_numpy(np.asarray(images[pick], dtype=np.float32)).unsqueeze(1)
    gen = torch.Generator().manual_seed(cfg.seed)
    jobs = [(e, s) for e in cfg.eps_list for s in haar.SUBBANDS]
    progress.start("ssim_sensitivity", len(jobs), f"images={k}")
    srows = []
    hw = x.shape[-1] * x.shape[-2]
    for eps, s in jobs:
        noise = haar.project(torch.randn(x.shape, generator=gen), (s,),
                             cfg.wavelet, cfg.wavelet_levels)
        target = eps * np.sqrt(hw)
        noise = noise * (target / noise.flatten(1).norm(dim=1).view(-1, 1, 1, 1))
        x_p = (x + noise).clamp(0, 1)
        ssim = ssim_per_image(x, x_p)
        ssim_b = ssim_per_image(x, x_p, mask=bodies[pick] > 0)
        actual = (x_p - x).flatten(1).norm(dim=1).numpy()
        for j in range(k):
            srows.append({"eps_255": round(eps * 255, 6), "subband": s, "image": int(pick[j]),
                          "target_l2": target, "actual_l2_after_clip": float(actual[j]),
                          "ssim": float(ssim[j]), "ssim_body": float(ssim_b[j])})
        progress.update(1, f"eps={eps * 255:g}/255 {s}", {"ssim_mean": float(ssim.mean())})
    sdf = pd.DataFrame(srows)
    sdf.to_csv(os.path.join(out, "ssim_sensitivity_per_image.csv"), index=False)
    sdf.groupby(["eps_255", "subband"])[["ssim", "ssim_body", "actual_l2_after_clip"]] \
       .mean().reset_index() \
       .to_csv(os.path.join(out, "ssim_sensitivity_summary.csv"), index=False)
    progress.done()
