"""Orthonormal separable 2-D wavelet transform, shared by the defence (SWR)
and the attacks.

Sub-band naming follows Lu et al. (2025), Sec. III-1-a, who define
K_LL = h'h, K_LH = h'g, K_HL = g'h, K_HH = g'g with h = [1,1]/sqrt(2) and
g = [1,-1]/sqrt(2). On a 2x2 block [[a,b],[c,d]] this gives

    LL = (a + b + c + d) / 2     low-pass both directions
    LH = (a - b + c - d) / 2     high-pass horizontally -> VERTICAL edges
    HL = (a + b - c - d) / 2     high-pass vertically   -> HORIZONTAL edges
    HH = (a - b - c + d) / 2     diagonal detail

Note this is the opposite of the PyWavelets detail naming: pywt.dwt2 returns
(cA, (cH, cV, cD)) with cH = HL and cV = LH in the convention above. verify.py
reports the mapping it measures.

The transform is implemented as a matrix product with the orthonormal
periodisation matrix of the chosen filter bank, so Parseval's theorem and
perfect reconstruction hold exactly for any supported wavelet, and
`wavelet_levels` > 1 simply recurses on the approximation band. A white-box
adaptive attacker uses the same basis and depth as the defence.
"""
import functools
import math

SUBBANDS = ("LL", "LH", "HL", "HH")
DETAILS = ("LH", "HL", "HH")

_SQRT2 = math.sqrt(2.0)
_HAAR = ([1 / _SQRT2, 1 / _SQRT2], [1 / _SQRT2, -1 / _SQRT2])


def filter_bank(wavelet):
    """(dec_lo, dec_hi) for `wavelet`; 'haar' is built in, others via pywt."""
    if wavelet.lower() in ("haar", "db1"):
        return _HAAR
    import pywt
    w = pywt.Wavelet(wavelet)
    return list(w.dec_lo), list(w.dec_hi)


def level_names(levels):
    """Sub-band keys for an `levels`-deep decomposition. Level 1 is finest.
    For levels == 1 the plain names LL/LH/HL/HH are used."""
    if levels == 1:
        return list(SUBBANDS)
    return ["LL"] + [f"{d}_{j}" for j in range(1, levels + 1) for d in DETAILS]


def _resolve(keep, levels):
    """Expand a user-facing keep-set into concrete keys.

    'LL' keeps the deepest approximation. A bare detail name with levels > 1
    keeps that detail at every level, so keep={'HH'} stays 'the HH band'."""
    names = set(level_names(levels))
    out = set()
    for k in keep:
        if k in names:
            out.add(k)
        elif k in DETAILS and levels > 1:
            out.update(f"{k}_{j}" for j in range(1, levels + 1))
        else:
            raise ValueError(f"unknown sub-band {k!r} for levels={levels}")
    return out


@functools.lru_cache(maxsize=64)
def _matrix_cpu(n, wavelet):
    """Orthonormal (n, n) analysis matrix: rows 0..n/2-1 low-pass, rest high."""
    import torch
    if n % 2:
        raise ValueError(f"signal length must be even, got {n}")
    lo, hi = filter_bank(wavelet)
    if len(lo) > n:
        raise ValueError(f"filter of length {len(lo)} does not fit length {n}")
    w = torch.zeros(n, n, dtype=torch.float64)
    half = n // 2
    for k in range(half):
        for m, (cl, ch) in enumerate(zip(lo, hi)):
            col = (2 * k + m) % n
            w[k, col] += cl
            w[half + k, col] += ch
    err = (w @ w.T - torch.eye(n, dtype=torch.float64)).abs().max().item()
    if err > 1e-9:
        raise ValueError(f"{wavelet!r} is not orthonormal at length {n} (err={err:.2e})")
    return w


def _matrix(n, wavelet, device, dtype):
    return _matrix_cpu(n, wavelet).to(device=device, dtype=dtype)


def _split(y):
    h, w = y.shape[-2:]
    hh, hw = h // 2, w // 2
    return {"LL": y[..., :hh, :hw], "LH": y[..., :hh, hw:],
            "HL": y[..., hh:, :hw], "HH": y[..., hh:, hw:]}


def _one_level(x, wavelet):
    wr = _matrix(x.shape[-2], wavelet, x.device, x.dtype)
    wc = _matrix(x.shape[-1], wavelet, x.device, x.dtype)
    return _split(wr @ x @ wc.transpose(-1, -2))


def _one_level_inv(bands, wavelet):
    import torch
    top = torch.cat([bands["LL"], bands["LH"]], dim=-1)
    bot = torch.cat([bands["HL"], bands["HH"]], dim=-1)
    y = torch.cat([top, bot], dim=-2)
    wr = _matrix(y.shape[-2], wavelet, y.device, y.dtype)
    wc = _matrix(y.shape[-1], wavelet, y.device, y.dtype)
    return wr.transpose(-1, -2) @ y @ wc


def dwt(x, wavelet="haar", levels=1):
    """x: (B, C, H, W) -> dict of sub-bands (see `level_names`)."""
    out, cur = {}, x
    for j in range(1, levels + 1):
        b = _one_level(cur, wavelet)
        suffix = "" if levels == 1 else f"_{j}"
        for d in DETAILS:
            out[f"{d}{suffix}"] = b[d]
        cur = b["LL"]
    out["LL"] = cur
    return out


def idwt(bands, wavelet="haar", levels=1):
    """Inverse of `dwt`. Missing or None sub-bands are treated as zero."""
    import torch
    cur = bands.get("LL")
    for j in range(levels, 0, -1):
        suffix = "" if levels == 1 else f"_{j}"
        ref = next((bands[f"{d}{suffix}"] for d in DETAILS
                    if bands.get(f"{d}{suffix}") is not None), cur)
        if ref is None:
            raise ValueError("every sub-band of a level is missing")
        if cur is None:
            cur = torch.zeros_like(ref)
        pack = {"LL": cur}
        for d in DETAILS:
            v = bands.get(f"{d}{suffix}")
            pack[d] = v if v is not None else torch.zeros_like(ref)
        cur = _one_level_inv(pack, wavelet)
    return cur


def project(x, keep, wavelet="haar", levels=1):
    """P_S(x) = iDWT(M_S * DWT(x)); linear, idempotent, orthogonal."""
    want = _resolve(keep, levels)
    bands = dwt(x, wavelet, levels)
    return idwt({k: (v if k in want else None) for k, v in bands.items()},
                wavelet, levels)


def subband_energy(x, wavelet="haar", levels=1):
    """Per-sample squared Frobenius norm of every sub-band; x: (N, H, W)."""
    bands = dwt(x.unsqueeze(1).double(), wavelet, levels)
    return {k: (v ** 2).sum(dim=(1, 2, 3)) for k, v in bands.items()}


def subband_energy_numpy(x, wavelet="haar", levels=1):
    """Same, for a numpy (N, H, W) array; returns numpy arrays."""
    import numpy as np
    import torch
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    return {k: v.numpy() for k, v in subband_energy(t, wavelet, levels).items()}


def group_energy_numpy(x, wavelet="haar", levels=1):
    """Energy aggregated into LL / LH / HL / HH across all levels."""
    import numpy as np
    e = subband_energy_numpy(x, wavelet, levels)
    out = {"LL": e["LL"]}
    for d in DETAILS:
        out[d] = np.sum([v for k, v in e.items() if k.split("_")[0] == d], axis=0)
    return out
