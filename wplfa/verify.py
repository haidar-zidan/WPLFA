"""Stage 2: implementation verification (Bab IV 4.10). Any FAIL stops the
pipeline before training.

Checks
  1 perfect reconstruction      iDWT(DWT(x)) == x
  2 Parseval                    ||x||^2 == sum of sub-band energies
  3 sub-band convention         vertical stripes -> LH, horizontal -> HL,
                                following Lu et al. (2025) K_LH = h'g;
                                the PyWavelets mapping is reported as INFO
  4 gradient determinism        two input-gradients in eval mode are identical
  5 NIU only in training        train-mode outputs differ, eval-mode equal
  6 projection idempotence      P_S(P_S(g)) == P_S(g)
  7 attack sub-band purity      projected WPLFA gradient has 100% energy in LL,
                                WPLFA_HH 100% in HH, SSAH 0% in LL
  8 attack constraints          ||x_adv - x||_inf <= eps and x_adv in [0, 1]
  9 injected-perturbation purity sub-band split of the delta that actually
                                reaches the model, i.e. after sign(), the
                                L-inf projection and the box constraint
                                (reported as INFO: it is data dependent and
                                is the quantity Section 3.11.2 calls an
                                upper-bound estimate)
"""
import os

import numpy as np
import pandas as pd
import torch

from . import haar
from .attacks import ATTACK_SPECS, run_attack
from .model import build_model
from .runtime import get_device, gpu_name, seed_everything, set_deterministic

TOL = 1e-5


def _energy(bands):
    return {s: float((v.double() ** 2).sum()) for s, v in bands.items()}


def run_verification(cfg, progress, size=512, model=None):
    dev = get_device()
    seed_everything(cfg.seed)
    set_deterministic(allow_tf32=False)
    rows = []

    def add(check, value, threshold, ok, note=""):
        rows.append({"check": check, "value": value, "threshold": threshold,
                     "status": "PASS" if ok else ("INFO" if ok is None else "FAIL"),
                     "note": note})
        progress.update(1, f"{check}: {rows[-1]['status']}", {"value": value})

    progress.start("verify", 15 + len(cfg.attacks), f"device={gpu_name()}")
    x = torch.rand(4, 1, size, size, device=dev)

    # 1 reconstruction
    wav, lv = cfg.wavelet, cfg.wavelet_levels
    progress.info(f"wavelet={wav} levels={lv}")
    err = float((haar.idwt(haar.dwt(x, wav, lv), wav, lv) - x).abs().max())
    add("1_perfect_reconstruction_maxabs", err, TOL, err < TOL)

    # 2 Parseval
    e = _energy(haar.dwt(x, wav, lv))
    tot = float((x.double() ** 2).sum())
    rel = abs(tot - sum(e.values())) / tot
    add("2_parseval_relative_error", rel, TOL, rel < TOL)

    # 3 convention
    cols = torch.arange(size, device=dev)
    vert = ((cols % 2) * 2 - 1).float().view(1, 1, 1, size).expand(1, 1, size, size)
    horz = vert.transpose(-1, -2)
    ev, eh = _energy(haar.dwt(vert)), _energy(haar.dwt(horz))
    v_band, h_band = max(ev, key=ev.get), max(eh, key=eh.get)
    add("3a_vertical_stripes_dominant_subband", v_band, "LH", v_band == "LH",
        "high-pass horizontally, as in Lu et al. K_LH = h'g")
    add("3b_horizontal_stripes_dominant_subband", h_band, "HL", h_band == "HL",
        "high-pass vertically, as in Lu et al. K_HL = g'h")
    try:
        import pywt
        xn = x[0, 0].double().cpu().numpy()
        ca, (ch, cv, cd) = pywt.dwt2(xn, "haar")
        ours = {k: v[0, 0].double().cpu().numpy() for k, v in haar.dwt(x[:1]).items()}
        mapping = []
        for name, arr in (("cA", ca), ("cH", ch), ("cV", cv), ("cD", cd)):
            match = [s for s in ours if np.allclose(np.abs(ours[s]), np.abs(arr), atol=1e-5)]
            mapping.append(f"{name}={'|'.join(match) or '?'}")
        add("3c_pywavelets_mapping", ";".join(mapping), "", None,
            "equal up to sign; pywt cH/cV/cD naming")
    except ImportError:
        add("3c_pywavelets_mapping", "pywt not installed", "", None)

    # 4, 5 model-based checks
    m = model if model is not None else build_model(cfg.replace(pretrained=False)).to(dev)
    xs = torch.rand(2, 1, size, size, device=dev)
    ys = (torch.rand(2, 1, size, size, device=dev) > 0.99).float()
    m.eval()
    grads = []
    for _ in range(2):
        xi = xs.clone().requires_grad_(True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(xi), ys)
        (g,) = torch.autograd.grad(loss, xi)
        grads.append(g)
    gd = float((grads[0] - grads[1]).abs().max())
    add("4_gradient_determinism_eval_maxabs", gd, 0.0, gd == 0.0)
    with torch.no_grad():
        m.train()
        d_train = float((m(xs) - m(xs)).abs().max())
        m.eval()
        d_eval = float((m(xs) - m(xs)).abs().max())
    add("5a_niu_active_in_train_mode", d_train, "> 0", d_train > 0)
    add("5b_niu_inactive_in_eval_mode", d_eval, 0.0, d_eval == 0.0)

    # 6 idempotence
    g = torch.randn(2, 1, size, size, device=dev)
    worst = 0.0
    for keep in (("LL",), ("HH",), ("LH", "HL", "HH")):
        p1 = haar.project(g, keep, wav, lv)
        worst = max(worst, float((haar.project(p1, keep, wav, lv) - p1).abs().max()))
    add("6_projection_idempotence_maxabs", worst, TOL, worst < TOL)

    # 7 sub-band purity of the projected gradients used by the attacks
    for name, expect in (("WPLFA", "LL"), ("WPLFA_HH", "HH")):
        keep = ATTACK_SPECS[name]["keep"]
        eb = haar.group_energy_numpy(haar.project(g, keep, wav, lv)[:, 0].cpu().numpy(),
                                     wav, lv)
        eb = {k: float(v.sum()) for k, v in eb.items()}
        frac = eb[expect] / sum(eb.values())
        add(f"7_{name}_projected_energy_in_{expect}", frac, "1 - 1e-9",
            frac > 1 - 1e-9, f"keep={'+'.join(keep)}")
    eb = haar.group_energy_numpy(
        haar.project(g, ATTACK_SPECS["SSAH"]["keep"], wav, lv)[:, 0].cpu().numpy(), wav, lv)
    eb = {k: float(v.sum()) for k, v in eb.items()}
    frac_ll = eb["LL"] / sum(eb.values())
    add("7_SSAH_projected_energy_in_LL", frac_ll, "< 1e-9", frac_ll < 1e-9)

    # 8 constraints, two steps of every attack
    eps = cfg.eps_list[0]
    worst_linf, out_of_range = 0.0, 0.0
    injected = {}
    for name in cfg.attacks:
        x_adv, _ = run_attack(name, m, xs, ys, eps, cfg.alpha, 2, cfg, seed=cfg.seed)
        worst_linf = max(worst_linf, float((x_adv - xs).abs().max()))
        out_of_range = max(out_of_range, float((x_adv.clamp(0, 1) - x_adv).abs().max()))
        eb = haar.group_energy_numpy((x_adv - xs)[:, 0].cpu().numpy(), wav, lv)
        tot = sum(float(v.sum()) for v in eb.values())
        injected[name] = {s: float(eb[s].sum()) / tot if tot > 0 else float("nan")
                          for s in haar.SUBBANDS}
    add("8a_attack_linf_max", worst_linf, eps + 1e-6, worst_linf <= eps + 1e-6,
        f"eps={eps:.6f}")
    add("8b_attack_outside_0_1_max", out_of_range, 0.0, out_of_range == 0.0)
    for name, fr in injected.items():
        add(f"9_injected_subband_split_{name}",
            ";".join(f"{s}={fr[s]:.3f}" for s in haar.SUBBANDS), "", None,
            "after sign(), L-inf projection and the [0,1] box constraint")

    df = pd.DataFrame(rows)
    out = os.path.join(cfg.results_dir, "verify")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "verify_report.csv"), index=False)
    n_fail = int((df["status"] == "FAIL").sum())
    if n_fail:
        progress.error(f"{n_fail} check(s) failed", {"fail": n_fail})
        raise RuntimeError("verification failed:\n" + df.to_string(index=False))
    progress.done(metrics={"pass": int((df['status'] == 'PASS').sum()),
                           "info": int((df['status'] == 'INFO').sum())})
    return df
