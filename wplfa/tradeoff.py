"""Stage 6: computational trade-off (Bab III 3.14.4).

For every attack and every T in tradeoff_steps (one budget, default 8/255):
  * attack generation time (wall clock, CUDA-synchronised, data loading and
    metric computation excluded, one warm-up batch excluded),
  * peak GPU memory (torch.cuda.max_memory_allocated after reset),
  * DSC and SSIM obtained with that T.
Clean inference time and memory are measured the same way.
Runs sequentially in ONE container so every number comes from the same GPU.
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from .attacks import batch_seed, run_attack
from .data import load_split
from .metrics import dice_iou_per_image, ssim_per_image, surface_distances_per_image
from .runtime import get_device, gpu_name, seed_everything, set_deterministic, sync
from .train import load_trained_model


def _reset_mem(dev):
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb(dev):
    return torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")


FIELDS = ["attack", "steps", "eps_255", "n_images", "time_total_s", "time_per_image_ms",
          "peak_gpu_mem_mb", "dsc_mean", "hd95_mean_mm", "ssim_mean", "gpu"]


def run_tradeoff(cfg, progress, on_row=None):
    out_dir = os.path.join(cfg.results_dir, "tradeoff")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "tradeoff.csv")
    done = set()
    if os.path.exists(out):
        prev = pd.read_csv(out)
        done = set(zip(prev["attack"], prev["steps"]))
    dev = get_device()
    seed_everything(cfg.seed)
    set_deterministic(allow_tf32=False)
    model, _ = load_trained_model(cfg, dev)
    for p in model.parameters():
        p.requires_grad_(False)
    images, masks, meta = load_split(cfg, "test", cfg.limit_test_slices)
    # Seeded random subset spread over all patients. Taking the first N slices
    # would draw them from only a handful of patients, because the packed file
    # is ordered by patient. Nodule slices are preferred so DSC stays defined.
    n_max = cfg.tradeoff_max_images
    if n_max and len(meta) > n_max:
        rng = np.random.default_rng(cfg.seed)
        nod = np.flatnonzero(meta["has_nodule"].to_numpy() == 1)
        oth = np.flatnonzero(meta["has_nodule"].to_numpy() != 1)
        pick = rng.choice(nod, size=min(n_max, len(nod)), replace=False)
        if len(pick) < n_max:
            pick = np.concatenate([pick, rng.choice(oth, size=n_max - len(pick), replace=False)])
        pick = np.sort(pick)
        images, masks = images[pick], masks[pick]
        meta = meta.iloc[pick].reset_index(drop=True)
    progress.info("trade-off subset", {"images": len(meta),
                                       "patients": int(meta["patient_id"].nunique()),
                                       "steps": "+".join(map(str, cfg.tradeoff_steps))})
    bs, eps, alpha = cfg.eval_batch_size, cfg.tradeoff_eps, cfg.alpha
    batches = [(torch.from_numpy(np.asarray(images[i:i + bs])).float().unsqueeze(1),
                torch.from_numpy(np.asarray(masks[i:i + bs])).float().unsqueeze(1))
               for i in range(0, len(images), bs)]
    gpu = gpu_name()
    spacing = meta["pixel_spacing_mm"].to_numpy(float)

    def write(row):
        # Fixed column order: every row has the same columns, so the file
        # always parses, whatever order rows are appended in.
        pd.DataFrame([row]).reindex(columns=FIELDS).to_csv(
            out, mode="a", index=False, header=not os.path.exists(out))
        if on_row:
            on_row()

    if ("Clean", 0) not in done:
        progress.start("clean_inference", len(batches))
        with torch.no_grad():
            model(batches[0][0].to(dev)); sync()          # warm-up
            _reset_mem(dev)
            t, dsc, hd = 0.0, [], []
            for bi, (x, y) in enumerate(batches):
                x, y = x.to(dev), y.to(dev)
                sync(); t0 = time.time(); logits = model(x); sync(); t += time.time() - t0
                dsc.append(dice_iou_per_image(logits, y)[0])
                hd.append(surface_distances_per_image(
                    logits, y, spacing[bi * bs:bi * bs + len(x)])[0])
                progress.update(1)
        write({"attack": "Clean", "steps": 0, "eps_255": 0, "n_images": len(images),
               "time_total_s": t, "time_per_image_ms": 1000 * t / len(images),
               "peak_gpu_mem_mb": _peak_mb(dev), "dsc_mean": float(np.nanmean(np.concatenate(dsc))),
               "hd95_mean_mm": float(np.nanmean(np.concatenate(hd))),
               "ssim_mean": 1.0, "gpu": gpu})
        progress.done()

    combos = [(a, T) for a in cfg.attacks for T in cfg.tradeoff_steps if (a, T) not in done]
    for attack, T in combos:
        progress.start(f"{attack}_T{T}", len(batches), f"eps={eps * 255:g}/255")
        x0, y0 = batches[0][0].to(dev), batches[0][1].to(dev)
        run_attack(attack, model, x0, y0, eps, alpha, T, cfg, seed=cfg.seed); sync()
        _reset_mem(dev)
        t, dsc, ssim, hd = 0.0, [], [], []
        for bi, (x, y) in enumerate(batches):
            x, y = x.to(dev), y.to(dev)
            sync(); t0 = time.time()
            x_adv, _ = run_attack(attack, model, x, y, eps, alpha, T, cfg,
                                  seed=batch_seed(cfg, attack, eps, alpha, bi))
            sync(); t += time.time() - t0
            with torch.no_grad():
                logits = model(x_adv)
            dsc.append(dice_iou_per_image(logits, y)[0])
            hd.append(surface_distances_per_image(
                logits, y, spacing[bi * bs:bi * bs + len(x)])[0])
            ssim.append(ssim_per_image(x, x_adv))
            progress.update(1, "", {"attack_s": round(t, 2)})
        row = {"attack": attack, "steps": T, "eps_255": round(eps * 255, 6),
               "n_images": len(images), "time_total_s": t,
               "time_per_image_ms": 1000 * t / len(images), "peak_gpu_mem_mb": _peak_mb(dev),
               "dsc_mean": float(np.nanmean(np.concatenate(dsc))),
               "ssim_mean": float(np.mean(np.concatenate(ssim))),
               "hd95_mean_mm": float(np.nanmean(np.concatenate(hd))), "gpu": gpu}
        write(row)
        progress.done(metrics=row)
    return out
