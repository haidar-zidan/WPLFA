"""The six attacks of Bab III Sections 3.12 and 3.13.

All attacks:
  * maximise the per-sample Soft Dice Loss (Eq. soft-dice),
  * work per image (every quantity is a per-sample tensor), so results do not
    depend on how images are grouped into batches,
  * keep x_adv inside the L-infinity ball AND inside [0, 1] (Eq. threat-set).

Spectral projections (Section 3.6.5):
  PGD               : none
  SSAH (adapted)    : {LH, HL, HH}   LL removed
  WPLFA             : {LL}           LH, HL and HH removed
  WPLFA_HH          : {HH}           LL, LH and HL removed
  WPLFA_NoMomentum  : {LL}, mu = 0
  AutoAttack        : none, adaptive step size (APGD, Croce and Hein, 2020)
"""
import math

import torch

from . import haar
from .config import mu_variant_name
from .losses import soft_dice_loss_per_sample

ATTACK_SPECS = {
    "PGD":              {"kind": "pgd", "keep": None},
    "SSAH":             {"kind": "pgd", "keep": ("LH", "HL", "HH")},
    "AutoAttack":       {"kind": "apgd", "keep": None},
    "WPLFA":            {"kind": "wplfa", "keep": ("LL",), "momentum": True},
    "WPLFA_HH":         {"kind": "wplfa", "keep": ("HH",), "momentum": True},
    "WPLFA_NoMomentum": {"kind": "wplfa", "keep": ("LL",), "momentum": False},
}
ALPHA_FREE = {"AutoAttack"}


def register_mu_variants(mu_values):
    """Add one LL-targeted variant per momentum value to ATTACK_SPECS."""
    names = []
    for mu in mu_values:
        name = mu_variant_name(mu)
        ATTACK_SPECS[name] = {"kind": "wplfa", "keep": ("LL",),
                              "momentum": True, "mu_override": float(mu)}
        names.append(name)
    return tuple(names)


# Registered at import time so that every stage sees the same attack table.
MU_SWEEP_DEFAULT = (0.25, 0.5, 0.75, 0.9)
register_mu_variants(MU_SWEEP_DEFAULT)


def _loss(model, x, y, smooth):
    with torch.no_grad():
        return soft_dice_loss_per_sample(model(x), y, smooth)


def _loss_grad(model, x, y, smooth):
    x = x.detach().requires_grad_(True)
    loss = soft_dice_loss_per_sample(model(x), y, smooth)
    (g,) = torch.autograd.grad(loss.sum(), x)
    return loss.detach(), g.detach()


def _project_ball(x_adv, x, eps):
    """Projection onto {||x_adv - x||_inf <= eps} intersected with [0, 1]."""
    return torch.max(torch.min(x_adv, x + eps), x - eps).clamp(0.0, 1.0)


def _bshape(t):
    return t.view(-1, 1, 1, 1)


# -------------------------------------------------------------- PGD / SSAH
def pgd(model, x, y, eps, alpha, steps, smooth, keep=None, generator=None,
        wavelet="haar", levels=1):
    """Algorithms 1 (keep=None) and 2 (keep={LH,HL,HH}). Random start."""
    noise = (torch.rand(x.shape, generator=generator, device="cpu") * 2 - 1).to(x.device)
    xt = _project_ball(x + eps * noise, x, eps)
    curve = []
    for _ in range(steps):
        f, g = _loss_grad(model, xt, y, smooth)
        curve.append(f)
        if keep is not None:
            g = haar.project(g, keep, wavelet, levels)
        xt = _project_ball(xt + alpha * g.sign(), x, eps)
    curve.append(_loss(model, xt, y, smooth))
    return xt.detach(), torch.stack(curve, dim=1)


# ------------------------------------------------------------------- WPLFA
def wplfa(model, x, y, eps, alpha, steps, smooth, keep=("LL",), mu=1.0, xi=1e-12,
          wavelet="haar", levels=1):
    """Algorithm 4. delta starts at zero, gradient projected onto `keep`,
    L1-normalised per image, accumulated with momentum mu, sign step,
    projected back onto the ball and [0, 1]."""
    delta = torch.zeros_like(x)
    m = torch.zeros_like(x)
    curve = []
    for _ in range(steps):
        xt = (x + delta).clamp(0.0, 1.0)
        f, g = _loss_grad(model, xt, y, smooth)
        curve.append(f)
        g_hat = haar.project(g, keep, wavelet, levels)
        l1 = g_hat.abs().flatten(1).sum(1)
        g_bar = g_hat / _bshape(l1 + xi)
        m = mu * m + g_bar
        delta = (delta + alpha * m.sign()).clamp(-eps, eps)
        delta = (x + delta).clamp(0.0, 1.0) - x
    x_adv = (x + delta).clamp(0.0, 1.0)
    curve.append(_loss(model, x_adv, y, smooth))
    return x_adv.detach(), torch.stack(curve, dim=1)


# -------------------------------------------------------------------- APGD
def apgd_checkpoints(steps):
    """w_j = ceil(p_j * steps), p_0 = 0, p_1 = 0.22,
    p_{j+1} = p_j + max(p_j - p_{j-1} - 0.03, 0.06)   (Croce and Hein, 2020)."""
    p = [0.0, 0.22]
    while p[-1] < 1.0:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    w = sorted({math.ceil(pj * steps) for pj in p[1:]})
    return [wj for wj in w if 0 < wj < steps]


def apgd(model, x, y, eps, steps, smooth, beta=0.75, rho=0.75):
    """Auto-PGD adapted to segmentation (Algorithm 3). Returns the best iterate.

    Budget: exactly `steps` gradient evaluations, as for the other attacks."""
    b = x.shape[0]
    dev = x.device
    ck = set(apgd_checkpoints(steps))
    eta = torch.full((b,), 2.0 * eps, device=dev)
    xt = x.clone()
    x_prev = x.clone()
    x_best = x.clone()
    g_best = torch.zeros_like(x)
    f_best = torch.full((b,), -float("inf"), device=dev)
    f_prev = None
    n_inc = torch.zeros(b, device=dev)
    last_ck = 0
    eta_at_ck = eta.clone()
    fbest_at_ck = f_best.clone()
    curve = []
    for t in range(steps):
        f, g = _loss_grad(model, xt, y, smooth)
        curve.append(f)
        better = f > f_best
        x_best[better], g_best[better], f_best[better] = xt[better], g[better], f[better]
        if f_prev is not None:
            n_inc += (f > f_prev).float()
        f_prev = f
        if t in ck:
            cond1 = n_inc < rho * (t - last_ck)
            cond2 = (eta == eta_at_ck) & (f_best == fbest_at_ck)
            red = cond1 | cond2
            if red.any():
                eta[red] = eta[red] / 2.0
                xt = xt.clone()
                g = g.clone()
                xt[red], g[red] = x_best[red], g_best[red]
            n_inc.zero_()
            last_ck = t
            eta_at_ck, fbest_at_ck = eta.clone(), f_best.clone()
        z = _project_ball(xt + _bshape(eta) * g.sign(), x, eps)
        if t == 0:
            x_new = z
        else:
            x_new = _project_ball(xt + beta * (z - xt) + (1 - beta) * (xt - x_prev), x, eps)
        x_prev, xt = xt, x_new
    f = _loss(model, xt, y, smooth)
    curve.append(f)
    better = f > f_best
    x_best[better] = xt[better]
    return x_best.detach(), torch.stack(curve, dim=1)


# ----------------------------------------------------------------- dispatch
def run_attack(name, model, x, y, eps, alpha, steps, cfg, seed):
    """Run one attack on one batch. Returns (x_adv, loss_curve[B, steps+1])."""
    spec = ATTACK_SPECS[name]
    smooth = cfg.dice_smooth
    # A white-box adaptive attacker uses the basis and depth of the defence.
    wav, lv = cfg.wavelet, cfg.wavelet_levels
    if spec["kind"] == "pgd":
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        return pgd(model, x, y, eps, alpha, steps, smooth, keep=spec["keep"],
                   generator=gen, wavelet=wav, levels=lv)
    if spec["kind"] == "wplfa":
        mu = spec.get("mu_override",
                      cfg.mu if spec["momentum"] else 0.0)
        return wplfa(model, x, y, eps, alpha, steps, smooth, keep=spec["keep"],
                     mu=mu, xi=cfg.xi, wavelet=wav, levels=lv)
    if spec["kind"] == "apgd":
        return apgd(model, x, y, eps, steps, smooth, beta=cfg.apgd_beta,
                    rho=cfg.apgd_rho)
    raise KeyError(name)


def batch_seed(cfg, attack, eps, alpha, batch_index):
    """Deterministic per-batch seed for random starts.

    Derived from a hash of the attack NAME rather than from its position in
    ATTACK_SPECS, so that registering a new attack does not shift the seeds of
    the attacks already evaluated."""
    import zlib
    a = zlib.crc32(attack.encode()) % 100_003
    return (cfg.seed * 1_000_003 + a * 10_007 + int(round(eps * 255 * 100)) * 101
            + int(round(alpha * 255 * 100)) * 7 + batch_index) % (2 ** 31)
