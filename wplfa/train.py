"""Stage 3: training LNG-SWR-ResUNet18 (Bab III 3.8).

Adam, constant lr 1e-4, L2 weight decay 1e-4, batch 20, at most 600 epochs,
early stopping after 60 epochs without validation-DSC gain, BCE 0.5 + Dice 0.5
on the final output only (no deep supervision), seed 42, deterministic kernels.

Resumable: last.pt is written every epoch with the RNG state, so a run that
hits the Modal 24 h limit continues exactly where it stopped. Each epoch's
shuffling and augmentation is seeded from (seed, epoch), so the result does not
depend on where the run was interrupted.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .data import augment, load_split
from .losses import BCEDiceLoss
from .metrics import dice_iou_per_image
from .model import build_model
from .runtime import get_device, gpu_name, seed_everything, set_deterministic


def _paths(cfg):
    d = cfg.ckpt_dir
    return {"dir": d, "last": os.path.join(d, "last.pt"), "best": os.path.join(d, "best.pt"),
            "done": os.path.join(d, "train_done.json"),
            "history": os.path.join(d, "training_history.csv")}


def evaluate_dsc(model, images, masks, batch_size, device):
    model.eval()
    dsc, iou = [], []
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            x = images[i:i + batch_size].to(device).float().unsqueeze(1)
            y = masks[i:i + batch_size].to(device).float().unsqueeze(1)
            d, j = dice_iou_per_image(model(x), y)
            dsc.append(d); iou.append(j)
    dsc, iou = np.concatenate(dsc), np.concatenate(iou)
    return float(np.nanmean(dsc)), float(np.nanmean(iou))


def train(cfg, progress, max_seconds=None):
    """Train until done or until max_seconds elapse. Returns a status dict."""
    p = _paths(cfg)
    os.makedirs(p["dir"], exist_ok=True)
    if os.path.exists(p["done"]):
        with open(p["done"], encoding="utf-8") as fh:
            status = json.load(fh)
        progress.skip("training already finished", status)
        return status

    t_start = time.time()
    dev = get_device()
    seed_everything(cfg.seed)
    set_deterministic(allow_tf32=cfg.train_allow_tf32)

    progress.start("load_data", 2, f"device={gpu_name()}")
    tr_img, tr_msk, tr_meta = load_split(cfg, "train", cfg.limit_train_slices)
    va_img, va_msk, va_meta = load_split(cfg, "val", cfg.limit_val_slices)
    # Whole split kept on the device: no data loader, no worker nondeterminism.
    tr_img = torch.from_numpy(np.ascontiguousarray(tr_img)).to(dev)
    tr_msk = torch.from_numpy(np.ascontiguousarray(tr_msk)).to(dev)
    va_keep = va_meta["has_nodule"].to_numpy(bool)
    va_img = torch.from_numpy(np.ascontiguousarray(va_img[va_keep]))
    va_msk = torch.from_numpy(np.ascontiguousarray(va_msk[va_keep]))
    progress.update(2, "data on device", {"train_slices": len(tr_img),
                                          "val_nodule_slices": len(va_img)})
    if len(tr_img) == 0 or len(va_img) == 0:
        raise RuntimeError("empty train split or no nodule slices in validation split")

    model = build_model(cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    crit = BCEDiceLoss(cfg.bce_weight, cfg.dice_weight, cfg.dice_smooth)
    start_epoch, best, bad = 1, -1.0, 0
    if os.path.exists(p["last"]):
        ck = torch.load(p["last"], map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
        start_epoch, best, bad = ck["epoch"] + 1, ck["best_val_dsc"], ck["bad_epochs"]
        torch.set_rng_state(ck["rng_cpu"])
        if dev.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        progress.info("resumed", {"from_epoch": start_epoch, "best_val_dsc": best,
                                  "bad_epochs": bad})

    n = len(tr_img)
    n_batches = (n + cfg.batch_size - 1) // cfg.batch_size
    finished, reason = False, ""
    for epoch in range(start_epoch, cfg.epochs + 1):
        t_ep = time.time()
        model.train()
        gen = torch.Generator().manual_seed(cfg.seed * 100_003 + epoch)
        perm = torch.randperm(n, generator=gen)
        progress.start(f"epoch_{epoch:03d}", n_batches)
        run_loss = 0.0
        for b in range(n_batches):
            idx = perm[b * cfg.batch_size:(b + 1) * cfg.batch_size].to(dev)
            x = tr_img[idx].float().unsqueeze(1)
            y = tr_msk[idx].float().unsqueeze(1)
            x, y = augment(x, y, cfg.aug_rotation_deg, cfg.aug_vflip_p, gen)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += float(loss)
            if (b + 1) % cfg.train_log_every_batches == 0 or b + 1 == n_batches:
                progress.update((b + 1) - progress.current, "",
                                {"loss_running": run_loss / (b + 1)})
        train_loss = run_loss / n_batches
        val_dsc, val_iou = evaluate_dsc(model, va_img, va_msk, cfg.eval_batch_size, dev)
        improved = val_dsc > best
        if improved:
            best, bad = val_dsc, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_dsc": val_dsc},
                       p["best"])
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "epoch": epoch, "best_val_dsc": best, "bad_epochs": bad,
                    "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None},
                   p["last"])
        ep_time = time.time() - t_ep
        mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")
        hist = {"epoch": epoch, "train_loss": train_loss, "val_dsc": val_dsc,
                "val_iou": val_iou, "best_val_dsc": best, "improved": int(improved),
                "bad_epochs": bad, "lr": opt.param_groups[0]["lr"],
                "epoch_time_s": ep_time, "peak_gpu_mem_mb": mem}
        pd.DataFrame([hist]).to_csv(p["history"], mode="a", index=False,
                                    header=not os.path.exists(p["history"]))
        progress.done(f"epoch {epoch}", hist)
        if bad >= cfg.patience:
            finished, reason = True, f"early stopping at epoch {epoch}"
            break
        if epoch == cfg.epochs:
            finished, reason = True, "max epochs reached"
            break
        limit = max_seconds if max_seconds is not None else cfg.max_train_seconds_per_call
        if time.time() - t_start + ep_time * 1.5 > limit:
            progress.info("time budget of this call used up, will resume",
                          {"epoch": epoch})
            return {"done": False, "epoch": epoch, "best_val_dsc": best}

    best_epoch = int(torch.load(p["best"], map_location="cpu", weights_only=False)["epoch"])
    status = {"done": True, "reason": reason, "stopped_epoch": epoch,
              "best_epoch": best_epoch, "best_val_dsc": best, "gpu": gpu_name()}
    with open(p["done"], "w", encoding="utf-8") as fh:
        json.dump(status, fh, indent=2)
    progress.done("training finished", status)
    return status


def load_trained_model(cfg, device):
    model = build_model(cfg.replace(pretrained=False)).to(device)
    ck = torch.load(_paths(cfg)["best"], map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, int(ck["epoch"])
