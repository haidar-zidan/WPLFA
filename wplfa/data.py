"""Loading the packed splits and GPU-side augmentation."""
import math
import os

import numpy as np
import pandas as pd


def load_split(cfg, split, limit=0, with_body=False):
    """Return images (N,H,W) float16, masks (N,H,W) uint8, meta DataFrame, and
    with `with_body` also the body masks (N,H,W) uint8 (change C).

    `limit` keeps a deterministic subset (dry-run only): nodule slices first so
    DSC is always defined."""
    d = cfg.processed_dir
    images = np.load(os.path.join(d, f"images_{split}.npy"), mmap_mode="r")
    masks = np.load(os.path.join(d, f"masks_{split}.npy"), mmap_mode="r")
    bodies = (np.load(os.path.join(d, f"bodies_{split}.npy"), mmap_mode="r")
              if with_body else None)
    meta = pd.read_csv(os.path.join(d, f"meta_{split}.csv"))
    if limit and len(meta) > limit:
        order = np.argsort(~meta["has_nodule"].to_numpy(bool), kind="stable")
        idx = np.sort(order[:limit])
        images, masks = images[idx], masks[idx]
        if bodies is not None:
            bodies = bodies[idx]
        meta = meta.iloc[idx].reset_index(drop=True)
    if with_body:
        return np.asarray(images), np.asarray(masks), np.asarray(bodies), meta
    return np.asarray(images), np.asarray(masks), meta


def augment(x, y, rotation_deg, vflip_p, generator):
    """Random rotation in [-rotation_deg, +rotation_deg] and vertical flip.

    x, y: (B,1,H,W) float tensors on the same device. Image is resampled
    bilinearly, mask with nearest neighbour. No gradient flows through here."""
    import torch
    import torch.nn.functional as F
    b = x.shape[0]
    dev = x.device
    ang = (torch.rand(b, generator=generator) * 2 - 1) * math.radians(rotation_deg)
    flip = torch.rand(b, generator=generator) < vflip_p
    cos, sin = torch.cos(ang), torch.sin(ang)
    sy = torch.where(flip, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = cos, -sin * sy
    theta[:, 1, 0], theta[:, 1, 1] = sin, cos * sy
    theta = theta.to(dev, x.dtype)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    xa = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros",
                       align_corners=False)
    ya = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros",
                       align_corners=False)
    return xa.clamp(0, 1), (ya > 0.5).to(y.dtype)
