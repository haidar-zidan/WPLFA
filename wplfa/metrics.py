"""Per-image evaluation metrics (Bab III Section 3.9)."""
import numpy as np


def dice_iou_per_image(logits, target):
    """Hard DSC and IoU at threshold 0.5, one value per image.

    Returns NaN where the reference mask is empty: DSC is undefined there and
    such slices are excluded from DSC analyses (Section 3.15.1)."""
    pred = (logits > 0).flatten(1).float()          # sigmoid > 0.5
    ref = (target > 0.5).flatten(1).float()
    inter = (pred * ref).sum(1)
    psum, rsum = pred.sum(1), ref.sum(1)
    union = psum + rsum - inter
    dice = (2 * inter / (psum + rsum).clamp_min(1)).cpu().numpy().astype(np.float64)
    iou = (inter / union.clamp_min(1)).cpu().numpy().astype(np.float64)
    empty = (rsum == 0).cpu().numpy()
    dice[empty] = np.nan
    iou[empty] = np.nan
    return dice, iou


SSIM_PARAMS = {"data_range": 1.0, "win_size": 7, "gaussian_weights": False,
               "K1": 0.01, "K2": 0.03}


def ssim_per_image(clean, adv, mask=None):
    """SSIM (Wang et al., 2004) per image on [0, 1] images, fixed data range.

    mask: optional (N, H, W) boolean array. When given, the SSIM map is
    averaged over the masked pixels only (change C: SSIM over the whole slice
    is dominated by the air background, so the in-body value is reported
    alongside it). Returns NaN where a mask selects nothing."""
    from skimage.metrics import structural_similarity
    c = clean.detach().cpu().numpy().astype(np.float64)
    a = adv.detach().cpu().numpy().astype(np.float64)
    if c.ndim == 4:
        c, a = c[:, 0], a[:, 0]
    out = np.empty(c.shape[0], dtype=np.float64)
    for i in range(c.shape[0]):
        if mask is None:
            out[i] = structural_similarity(c[i], a[i], **SSIM_PARAMS)
        else:
            _, smap = structural_similarity(c[i], a[i], full=True, **SSIM_PARAMS)
            m = np.asarray(mask[i], bool)
            out[i] = float(smap[m].mean()) if m.any() else np.nan
    return out


def _surface(mask):
    from scipy import ndimage
    if not mask.any():
        return mask
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(2, 1))


def surface_distances_one(pred, ref, spacing_mm):
    """HD95 and ASD (mm) for one 2-D slice, plus a flag for an empty prediction.

    HD95: 95th percentile of the pooled symmetric boundary distances.
    ASD : mean of the pooled symmetric boundary distances (average symmetric
          surface distance).
    Reference empty            -> (nan, nan, 0): undefined, excluded like DSC.
    Reference present, pred empty -> (diag, diag, 1): penalised with the image
          diagonal in mm, the largest possible distance, so that the most
          damaging attacks are not silently dropped from the average."""
    from scipy import ndimage
    pred = np.asarray(pred, bool)
    ref = np.asarray(ref, bool)
    if not ref.any():
        return np.nan, np.nan, 0
    h, w = ref.shape
    if not pred.any():
        diag = float(np.hypot(h * spacing_mm, w * spacing_mm))
        return diag, diag, 1
    sp, sr = _surface(pred), _surface(ref)
    dt_r = ndimage.distance_transform_edt(~sr, sampling=(spacing_mm, spacing_mm))
    dt_p = ndimage.distance_transform_edt(~sp, sampling=(spacing_mm, spacing_mm))
    d = np.concatenate([dt_r[sp], dt_p[sr]])
    return float(np.percentile(d, 95)), float(d.mean()), 0


def surface_distances_per_image(logits, target, spacing_mm):
    """Vectorised over a batch; spacing_mm is a sequence, one value per image."""
    pred = (logits > 0).detach().cpu().numpy()[:, 0]
    ref = (target > 0.5).detach().cpu().numpy()[:, 0]
    out = [surface_distances_one(pred[i], ref[i], float(spacing_mm[i]))
           for i in range(pred.shape[0])]
    hd95, asd, empty = (np.array(v, dtype=np.float64) for v in zip(*out))
    return hd95, asd, empty
