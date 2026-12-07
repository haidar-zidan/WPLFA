"""Cost probe: train for a couple of epochs, time one attack, then extrapolate
the dollar cost of the whole pipeline.

Nothing here is part of the thesis experiment. It exists so the cost can be
estimated BEFORE committing GPU hours, and so the estimate rests on measured
speed on the real data rather than on a guess.

Isolation. Training writes to checkpoints/probe/, never to checkpoints/, so a
2-epoch probe can never make the real training look finished and be skipped.

What is measured, on the real data and the real model:
  * seconds per training epoch, and peak GPU memory during training
  * seconds per attack step per image, for one attack
  * seconds per clean forward pass per image
  * seconds of CPU post-processing per image: SSIM on the whole slice, SSIM
    inside the body mask, and the HD95/ASD distance transforms. These run on
    the CPU for every image of every attack-budget combination, so leaving
    them out understates the evaluate stage.
What is extrapolated from those, with the formula printed next to each line:
  * training, over several assumed convergence epochs
  * evaluate, tradeoff, volume3d
  * the CPU-only stages, which are estimated from scan counts, not measured
Rates come from config and must be checked against modal.com/pricing.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .attacks import ALPHA_FREE, run_attack
from .data import load_split
from .metrics import dice_iou_per_image, ssim_per_image, surface_distances_per_image
from .losses import BCEDiceLoss
from .model import build_model
from .runtime import get_device, gpu_name, seed_everything, set_deterministic, sync


def _fmt_h(seconds):
    return f"{seconds / 3600:.2f} h"


def run_probe(cfg, progress, epochs=None, batch_size=None):
    """epochs: how many epochs to time. batch_size: override cfg.batch_size, to
    compare throughput at different batch sizes. Larger batches give FEWER
    weight updates per epoch, so seconds-per-epoch alone is misleading; the
    report also prints seconds per slice and updates per epoch."""
    epochs = int(epochs or cfg.probe_epochs)
    if batch_size:
        cfg = cfg.replace(batch_size=int(batch_size))
    out_dir = os.path.join(cfg.results_dir, "probe")
    os.makedirs(out_dir, exist_ok=True)
    dev = get_device()
    seed_everything(cfg.seed)
    set_deterministic(allow_tf32=cfg.train_allow_tf32)

    # ---------------------------------------------------------------- data
    progress.start("probe_load", 3, f"device={gpu_name()}")
    tr_img, tr_msk, tr_meta = load_split(cfg, "train", cfg.limit_train_slices)
    _, _, va_meta = load_split(cfg, "val", cfg.limit_val_slices)
    te_img, te_msk, te_body, te_meta = load_split(cfg, "test", cfg.limit_test_slices,
                                                  with_body=True)
    n_train, n_test = len(tr_img), len(te_img)
    progress.update(3, "split dimuat", {"train": n_train, "val": len(va_meta),
                                        "test": n_test})
    if n_train == 0 or n_test == 0:
        raise RuntimeError("probe needs a non-empty train and test split")

    x_tr = torch.from_numpy(np.ascontiguousarray(tr_img)).to(dev)
    y_tr = torch.from_numpy(np.ascontiguousarray(tr_msk)).to(dev)

    # ------------------------------------------------- time training epochs
    from .data import augment
    model = build_model(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    crit = BCEDiceLoss(cfg.bce_weight, cfg.dice_weight, cfg.dice_smooth)
    n_batches = (n_train + cfg.batch_size - 1) // cfg.batch_size
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    epoch_times = []
    for ep in range(1, epochs + 1):
        model.train()
        gen = torch.Generator().manual_seed(cfg.seed * 100_003 + ep)
        perm = torch.randperm(n_train, generator=gen)
        progress.start(f"probe_epoch_{ep}", n_batches)
        sync(); t0 = time.time()
        for b in range(n_batches):
            idx = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size].to(dev)
            x = x_tr[idx].float().unsqueeze(1)
            y = y_tr[idx].float().unsqueeze(1)
            x, y = augment(x, y, cfg.aug_rotation_deg, cfg.aug_vflip_p, gen)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            progress.update(1)
        sync()
        dt = time.time() - t0
        epoch_times.append(dt)
        progress.done(f"epoch {ep}", {"epoch_s": round(dt, 2),
                                      "s_per_slice": round(dt / n_train, 4)})
    train_mem_mb = (torch.cuda.max_memory_allocated() / 2 ** 20
                    if dev.type == "cuda" else float("nan"))
    # First epoch includes one-off warm-up, so prefer the later ones.
    epoch_s = float(np.median(epoch_times[1:] or epoch_times))
    ckpt_dir = os.path.join(cfg.ckpt_dir, "probe")
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": epochs, "probe": True},
               os.path.join(ckpt_dir, "probe.pt"))

    # ------------------------------------------- time clean inference + attack
    model.eval()
    for q in model.parameters():
        q.requires_grad_(False)
    bs = cfg.eval_batch_size
    xb = torch.from_numpy(np.ascontiguousarray(te_img[:bs])).to(dev).float().unsqueeze(1)
    yb = torch.from_numpy(np.ascontiguousarray(te_msk[:bs])).to(dev).float().unsqueeze(1)
    set_deterministic(allow_tf32=False)                     # attacks: strict fp32
    progress.start("probe_timing", 2)
    with torch.no_grad():                                   # warm-up + clean timing
        model(xb); sync()
        t0 = time.time()
        for _ in range(3):
            model(xb)
        sync()
        clean_s_per_img = (time.time() - t0) / (3 * xb.shape[0])
    progress.update(1, "clean diukur", {"ms_per_image": round(1000 * clean_s_per_img, 2)})

    atk = cfg.probe_attack
    alpha = cfg.alpha
    eps = cfg.eps_list[0]
    run_attack(atk, model, xb, yb, eps, alpha, 2, cfg, seed=cfg.seed); sync()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for k in range(cfg.probe_attack_batches):
        run_attack(atk, model, xb, yb, eps, alpha, cfg.steps, cfg, seed=cfg.seed + k)
    sync()
    atk_total = time.time() - t0
    attack_mem_mb = (torch.cuda.max_memory_allocated() / 2 ** 20
                     if dev.type == "cuda" else float("nan"))
    step_img_s = atk_total / (cfg.probe_attack_batches * xb.shape[0] * cfg.steps)
    progress.update(1, f"{atk} diukur",
                    {"ms_per_step_per_image": round(1000 * step_img_s, 3)})
    progress.done()

    # ---------------------------- time the CPU-side metrics, per image
    # These are computed once per image per attack-budget combination, on the
    # CPU, and are a real part of the evaluate stage's wall clock.
    progress.start("probe_metrics", 4)
    x_adv, _ = run_attack(atk, model, xb, yb, eps, alpha, 2, cfg, seed=cfg.seed)
    with torch.no_grad():
        logits = model(x_adv)
    nb_img = xb.shape[0]
    spacing = te_meta["pixel_spacing_mm"].to_numpy(float)[:nb_img]
    body = te_body[:nb_img] > 0

    def _timeit(fn, reps=3):
        fn()                                    # warm-up, fills any cache
        t0 = time.time()
        for _ in range(reps):
            fn()
        return (time.time() - t0) / (reps * nb_img)

    dsc_s = _timeit(lambda: dice_iou_per_image(logits, yb))
    progress.update(1, "dsc+iou", {"ms_per_image": round(1000 * dsc_s, 3)})
    ssim_s = _timeit(lambda: ssim_per_image(xb, x_adv))
    progress.update(1, "ssim penuh", {"ms_per_image": round(1000 * ssim_s, 3)})
    ssim_body_s = _timeit(lambda: ssim_per_image(xb, x_adv, mask=body))
    progress.update(1, "ssim tubuh", {"ms_per_image": round(1000 * ssim_body_s, 3)})
    surf_s = _timeit(lambda: surface_distances_per_image(logits, yb, spacing))
    progress.update(1, "hd95+asd", {"ms_per_image": round(1000 * surf_s, 3)})
    metrics_s = dsc_s + ssim_s + ssim_body_s + surf_s
    progress.done("metrik CPU diukur",
                  {"total_ms_per_image": round(1000 * metrics_s, 2)})

    # ------------------------------------------------------- extrapolation
    # Pick the rate for whichever GPU this container actually got, so the
    # estimate stays right when the probe is run on a different GPU type.
    from .config import gpu_rate as _lookup
    matched, gpu_s = _lookup(gpu_name(), cfg.usd_gpu_per_s)
    gpu_rate = gpu_s + (cfg.probe_gpu_cores * cfg.usd_cpu_per_core_s
                        + cfg.probe_gpu_mem_gib * cfg.usd_mem_per_gib_s)
    cpu_rate = (cfg.probe_cpu_cores * cfg.usd_cpu_per_core_s
                + cfg.probe_cpu_mem_gib * cfg.usd_mem_per_gib_s)
    n_eval_steps = len(cfg.attacks) * len(cfg.eps_list) * cfg.steps
    n_sens = sum(1 for a in cfg.attacks if a not in ALPHA_FREE) * \
        sum(1 for a in cfg.sensitivity_alphas if abs(a - cfg.alpha) > 1e-12) * cfg.steps
    # One attack-budget combination per image also pays the CPU metric cost.
    n_combos = len(cfg.attacks) * len(cfg.eps_list) + \
        sum(1 for a in cfg.attacks if a not in ALPHA_FREE) * \
        sum(1 for a in cfg.sensitivity_alphas if abs(a - cfg.alpha) > 1e-12)
    eval_attack_s = n_test * (n_eval_steps + n_sens) * step_img_s
    eval_metrics_s = n_test * n_combos * metrics_s
    eval_s = eval_attack_s + eval_metrics_s + n_test * (clean_s_per_img + metrics_s)
    n_tradeoff_img = min(cfg.tradeoff_max_images or n_test, n_test)
    n_tradeoff_combos = len(cfg.attacks) * len(cfg.tradeoff_steps) + 1
    tradeoff_s = (n_tradeoff_img * len(cfg.attacks) * sum(cfg.tradeoff_steps) * step_img_s
                  + n_tradeoff_img * clean_s_per_img
                  + n_tradeoff_img * n_tradeoff_combos * (dsc_s + ssim_s + surf_s))
    n_vol_combos = len(cfg.attacks) * len(cfg.eps_list) + 1
    vol3d_s = n_test * n_vol_combos * (clean_s_per_img + surf_s)

    rows = []

    def add(stage, where, seconds, formula, measured):
        rate = gpu_rate if where == "GPU" else cpu_rate
        rows.append({"stage": stage, "where": where, "seconds": seconds,
                     "hours": seconds / 3600, "usd_per_hour": rate * 3600,
                     "usd": seconds * rate, "basis": "diukur" if measured else "diperkirakan",
                     "formula": formula})

    for ne in cfg.probe_convergence_epochs:
        add(f"train ({ne} epoch)", "GPU", ne * epoch_s,
            f"{ne} x {epoch_s:.1f} s/epoch", True)
    add("evaluate: serangan", "GPU", eval_attack_s,
        f"{n_test} citra x {n_eval_steps + n_sens} langkah x {step_img_s * 1000:.3f} ms", True)
    add("evaluate: metrik CPU", "GPU", eval_s - eval_attack_s,
        f"{n_test} citra x {n_combos + 1} kombinasi x {metrics_s * 1000:.1f} ms", True)
    add("tradeoff", "GPU", tradeoff_s,
        f"{n_tradeoff_img} citra x {len(cfg.attacks)} serangan x "
        f"{sum(cfg.tradeoff_steps)} langkah + metrik", True)
    add("volume3d", "GPU", vol3d_s,
        f"{n_test} citra x {n_vol_combos} lintasan maju + jarak permukaan 3D", True)
    add("verify", "GPU", 300.0, "tetap, sekitar 5 menit", False)
    add("download", "CPU", 3 * 3600, "1018 seri, ~125 GB, 8 kontainer paralel", False)
    add("preprocess", "CPU", 4 * 3600, "1018 pemindaian, 16 kontainer paralel", False)
    add("spectral", "CPU", 900.0, "membaca delta tersimpan", False)
    add("stats", "CPU", 120.0, "hanya membaca CSV", False)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "cost_breakdown.csv"), index=False)

    fixed = df[~df["stage"].str.startswith("train")]["usd"].sum()
    summary = []
    for ne in cfg.probe_convergence_epochs:
        tr = float(df[df["stage"] == f"train ({ne} epoch)"]["usd"].iloc[0])
        summary.append({"convergence_epochs": ne, "train_usd": tr,
                        "other_stages_usd": fixed, "total_usd": tr + fixed,
                        "total_usd_with_30pct_margin": (tr + fixed) * 1.3})
    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(out_dir, "cost_estimate.csv"), index=False)

    meas = {"gpu": gpu_name(), "probe_epochs": epochs, "epoch_seconds": epoch_s,
            "batch_size": cfg.batch_size, "updates_per_epoch": n_batches,
            "train_slices": n_train, "test_slices": n_test,
            "seconds_per_slice_per_epoch": epoch_s / n_train,
            "train_peak_gpu_mem_mb": train_mem_mb,
            "attack_peak_gpu_mem_mb": attack_mem_mb,
            "attack_ms_per_step_per_image": 1000 * step_img_s,
            "clean_ms_per_image": 1000 * clean_s_per_img,
            "metrics_ms_per_image_total": 1000 * metrics_s,
            "metrics_ms_dsc_iou": 1000 * dsc_s,
            "metrics_ms_ssim_full": 1000 * ssim_s,
            "metrics_ms_ssim_body": 1000 * ssim_body_s,
            "metrics_ms_hd95_asd": 1000 * surf_s,
            "eval_attack_hours": eval_attack_s / 3600,
            "eval_metrics_hours": (eval_s - eval_attack_s) / 3600,
            "timed_attack": atk, "matched_rate_for": matched,
            "gpu_usd_per_hour": gpu_rate * 3600,
            "cpu_usd_per_hour": cpu_rate * 3600,
            "rates_note": "verify against modal.com/pricing before quoting"}
    with open(os.path.join(out_dir, "probe_measurements.json"), "w", encoding="utf-8") as fh:
        json.dump(meas, fh, indent=2)

    lines = ["PERKIRAAN BIAYA, dari pengukuran pada data dan model sebenarnya", "",
             f"  GPU                          {meas['gpu']}",
             f"  irisan latih / uji           {n_train} / {n_test}",
             f"  ukuran batch                 {cfg.batch_size}",
             f"  pembaruan bobot per epoch    {n_batches}",
             f"  waktu per epoch              {epoch_s:.1f} s  ({_fmt_h(epoch_s)})",
             f"  waktu per irisan             {1000 * epoch_s / n_train:.2f} ms"
             f"   <- bandingkan angka INI antar batch, bukan waktu per epoch",
             f"  memori puncak pelatihan      {train_mem_mb:.0f} MB",
             f"  serangan per langkah/citra   {1000 * step_img_s:.3f} ms  ({atk})",
             f"  inferensi bersih per citra   {1000 * clean_s_per_img:.2f} ms",
             f"  metrik CPU per citra         {1000 * metrics_s:.1f} ms  "
             f"(dsc+iou {1000 * dsc_s:.1f}, ssim {1000 * ssim_s:.1f}, "
             f"ssim tubuh {1000 * ssim_body_s:.1f}, hd95+asd {1000 * surf_s:.1f})",
             f"  memori puncak serangan       {attack_mem_mb:.0f} MB",
             f"  tarif GPU                    {gpu_rate * 3600:.3f} USD/jam"
             + (f"   (tarif {matched})" if matched else "   (TARIF TIDAK DIKENALI,"
                " memakai nilai baku dari config: periksa)"),
             f"  tarif CPU                    {cpu_rate * 3600:.4f} USD/jam", "",
             df[["stage", "where", "hours", "usd", "basis", "formula"]].to_string(index=False), "",
             sm.to_string(index=False), "",
             "Tarif berasal dari config dan WAJIB diperiksa di modal.com/pricing.",
             "Tahap download dan preprocess belum diukur, hanya diperkirakan."]
    report = "\n".join(lines)
    with open(os.path.join(out_dir, "cost_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(report)
    progress.done("probe selesai", {"epoch_s": round(epoch_s, 2),
                                    "usd_min": round(float(sm["total_usd"].min()), 2),
                                    "usd_max": round(float(sm["total_usd"].max()), 2)})
    return meas
