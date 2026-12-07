"""Stage 7: statistical tests (Bab III 3.15). CPU only.

Unit of analysis: patient (mean over that patient's slices). Paired design.
  DSC, HD95, ASD : nodule slices only.   SSIM : all slices.
  1 Friedman omnibus over the six attacks, per eps and metric
  2 Wilcoxon signed-rank, one-sided, WPLFA vs each of the five others,
    Holm-corrected within (eps, metric):
        DSC          H1: WPLFA < other     (deeper overlap loss)
        HD95, ASD    H1: WPLFA > other     (larger boundary error)
  3 SSIM equivalence: nonparametric TOST, p_TOST = max(p_lower, p_upper),
    Holm-corrected within (eps, Delta). Two kinds of margin are reported:
      * fixed    - the values in cfg.tost_deltas; the FIRST one is primary and
                   carries the conclusion, the others are the pre-declared
                   sensitivity analysis;
      * sd_of_X  - data-anchored: Delta = between-patient standard deviation of
                   the metric within the single reference condition X
                   (cfg.tost_sd_reference). This ties the margin to the spread
                   that already exists between cases rather than to a chosen
                   digit. It is not circular, because it uses the spread inside
                   ONE condition, never the between-attack difference under
                   test. Standard deviation is used, not standard error: the
                   claim is about individual scans, and a margin built from the
                   standard error would shrink merely because more patients
                   were added.
    Tested for `ssim` (whole slice, primary) and, when present, `ssim_body`
    (inside the patient body, the sensitivity analysis of change C).
  4 effect sizes: median paired difference with patient bootstrap 95% CI,
    matched-pairs rank-biserial correlation
Small samples never crash the stage: affected rows carry a `note`.
"""
import os

import numpy as np
import pandas as pd

PROPOSED = "WPLFA"
OTHERS = ("PGD", "SSAH", "AutoAttack", "WPLFA_HH", "WPLFA_NoMomentum")
ALL6 = (PROPOSED,) + OTHERS
DIRECTION = {"dsc": "less", "hd95_mm": "greater", "asd_mm": "greater"}
EQUIVALENCE = ("ssim", "ssim_body")


def _holm(p):
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        out[ok] = multipletests(p[ok], method="holm")[1]
    return out


def _wilcoxon(d, alternative):
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 2 or np.all(d == 0):
        return np.nan, f"n={len(d)} too small or all differences zero"
    try:
        return float(wilcoxon(d, alternative=alternative).pvalue), ""
    except ValueError as exc:
        return np.nan, str(exc)


def rank_biserial(d):
    from scipy.stats import rankdata
    d = np.asarray(d, float)
    d = d[(~np.isnan(d)) & (d != 0)]
    if len(d) == 0:
        return np.nan
    r = rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def bootstrap_median_ci(d, n_boot, seed):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(d, size=(n_boot, len(d)), replace=True), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def patient_table(df, metric):
    sub = df[df["attack"].isin(ALL6)]
    if metric not in EQUIVALENCE:
        sub = sub[sub["has_nodule"] == 1]
    t = sub.groupby(["eps_255", "patient_id", "attack"])[metric].mean().unstack("attack")
    return t


def run_stats(cfg, progress, per_image_csv=None, out_dir=None, others=None):
    ev = os.path.join(cfg.results_dir, "eval")
    per_image_csv = per_image_csv or os.path.join(ev, "per_image_main.csv")
    out_dir = out_dir or os.path.join(cfg.results_dir, "stats")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(per_image_csv)
    global OTHERS, ALL6
    if others is not None:
        OTHERS = tuple(others)
        ALL6 = (PROPOSED,) + OTHERS
    from scipy.stats import friedmanchisquare

    fried, pair, tost = [], [], []
    metrics = [m for m in ("dsc", "hd95_mm", "asd_mm", "ssim", "ssim_body")
               if m in df.columns]
    progress.start("stats", len(metrics))
    for metric in metrics:
        tab = patient_table(df, metric)
        for eps, t in tab.groupby(level="eps_255"):
            t = t.droplevel("eps_255")
            cols = [a for a in ALL6 if a in t.columns]
            t = t[cols].dropna()
            n = len(t)
            f_stat = f_p = np.nan
            note = ""
            if len(cols) == 6 and n >= 2:
                try:
                    f_stat, f_p = friedmanchisquare(*[t[c].to_numpy() for c in cols])
                except ValueError as exc:
                    note = str(exc)
            else:
                note = f"n_patients={n}, attacks={len(cols)}"
            fsig = bool(f_p < cfg.significance) if not np.isnan(f_p) else False
            fried.append({"metric": metric, "eps_255": eps, "n_patients": n,
                          "chi2": f_stat, "p": f_p, "significant": fsig, "note": note})
            if PROPOSED not in t.columns:
                continue
            if metric in DIRECTION:
                ps, rows = [], []
                for other in OTHERS:
                    if other not in t.columns:
                        continue
                    d = (t[PROPOSED] - t[other]).to_numpy()
                    p, why = _wilcoxon(d, DIRECTION[metric])
                    lo, hi = bootstrap_median_ci(d, cfg.bootstrap_resamples, cfg.seed)
                    rows.append({"metric": metric, "eps_255": eps, "comparison": f"{PROPOSED} vs {other}",
                                 "alternative": f"{PROPOSED} {'<' if DIRECTION[metric] == 'less' else '>'} {other}",
                                 "n_patients": n, "mean_proposed": t[PROPOSED].mean(),
                                 "mean_other": t[other].mean(),
                                 "median_diff": float(np.median(d)) if n else np.nan,
                                 "ci95_low": lo, "ci95_high": hi,
                                 "rank_biserial": rank_biserial(d), "p_raw": p,
                                 "friedman_significant": fsig, "note": why})
                    ps.append(p)
                for r, ph in zip(rows, _holm(ps)):
                    r["p_holm"] = ph
                    r["significant"] = bool(ph < cfg.significance) if not np.isnan(ph) else False
                    r["interpretable"] = r["significant"] and fsig
                pair.extend(rows)
            else:   # ssim / ssim_body: equivalence via TOST
                margins = [(d, "fixed") for d in cfg.tost_deltas]
                if getattr(cfg, "tost_delta_from_sd", False):
                    ref = cfg.tost_sd_reference
                    if ref in t.columns and n >= 2:
                        sd = float(t[ref].std(ddof=1))
                        if np.isfinite(sd) and sd > 0:
                            margins.append((sd, f"sd_of_{ref}"))
                for delta, kind in margins:
                    ps, rows = [], []
                    for other in OTHERS:
                        if other not in t.columns:
                            continue
                        d = (t[PROPOSED] - t[other]).to_numpy()
                        p_lo, w1 = _wilcoxon(d + delta, "greater")
                        p_hi, w2 = _wilcoxon(d - delta, "less")
                        p = np.nan if np.isnan(p_lo) or np.isnan(p_hi) else max(p_lo, p_hi)
                        lo, hi = bootstrap_median_ci(d, cfg.bootstrap_resamples, cfg.seed)
                        rows.append({"metric": metric, "eps_255": eps, "delta": delta,
                                     "delta_kind": kind,
                                     "is_primary": int(kind == "fixed"
                                                       and delta == cfg.tost_deltas[0]),
                                     "comparison": f"{PROPOSED} vs {other}", "n_patients": n,
                                     "mean_proposed": t[PROPOSED].mean(), "mean_other": t[other].mean(),
                                     "median_diff": float(np.median(d)) if n else np.nan,
                                     "ci95_low": lo, "ci95_high": hi, "p_lower": p_lo,
                                     "p_upper": p_hi, "p_tost": p, "note": (w1 or w2)})
                        ps.append(p)
                    for r, ph in zip(rows, _holm(ps)):
                        r["p_tost_holm"] = ph
                        r["equivalent"] = bool(ph < cfg.significance) if not np.isnan(ph) else False
                    tost.extend(rows)
        progress.update(1, metric)

    pd.DataFrame(fried).to_csv(os.path.join(out_dir, "friedman.csv"), index=False)
    pd.DataFrame(pair).to_csv(os.path.join(out_dir, "wilcoxon_dsc_hd95_asd.csv"), index=False)
    pd.DataFrame(tost).to_csv(os.path.join(out_dir, "tost_ssim.csv"), index=False)
    with open(os.path.join(out_dir, "stats_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("Unit: patient. Holm correction within each (eps, metric) family of 5.\n")
        fh.write(f"TOST deltas: {list(cfg.tost_deltas)}\n\n")
        for name, rows in (("FRIEDMAN", fried), ("WILCOXON", pair), ("TOST SSIM", tost)):
            fh.write(f"== {name} ==\n")
            fh.write(pd.DataFrame(rows).to_string(index=False) if rows else "(none)")
            fh.write("\n\n")
    progress.done(metrics={"friedman_rows": len(fried), "wilcoxon_rows": len(pair),
                           "tost_rows": len(tost)})
    return out_dir


def synthetic_per_image(n_patients=30, seed=0):
    """Synthetic per-image table that exercises every branch (dry-run only)."""
    rng = np.random.default_rng(seed)
    effects = {"WPLFA": (-0.10, 6.0, 1.0, -0.015), "PGD": (0, 0, 0, 0),
               "SSAH": (0.20, -3.0, -0.5, 0.0), "AutoAttack": (0.05, -1.0, -0.2, 0.002),
               "WPLFA_HH": (0.25, -4.0, -0.6, -0.008), "WPLFA_NoMomentum": (0.02, 1.0, 0.2, 0.0)}
    rows = []
    for eps in (4.0, 8.0, 16.0):
        for p in range(n_patients):
            base = rng.normal(0, 0.05)
            for s in range(4):
                nod = int(s < 3)
                for a, (dd, dh, da, ds) in effects.items():
                    rows.append({"attack": a, "eps_255": eps, "patient_id": f"P{p:03d}",
                                 "has_nodule": nod,
                                 "dsc": np.clip(0.3 + dd + base + rng.normal(0, 0.05), 0, 1) if nod else np.nan,
                                 "hd95_mm": max(0.0, 10 + dh + rng.normal(0, 2)) if nod else np.nan,
                                 "asd_mm": max(0.0, 3 + da + rng.normal(0, 0.5)) if nod else np.nan,
                                 "ssim": 0.95 + ds + rng.normal(0, 0.003),
                                 "ssim_body": 0.93 + 1.5 * ds + rng.normal(0, 0.004)})
    return pd.DataFrame(rows)
