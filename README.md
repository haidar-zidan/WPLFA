# WPLFA

Code for a **vulnerability analysis of a frequency-filtering adversarial
defence** in lung-nodule segmentation.

The target is **LNG-SWR** (Lu et al., 2025), which decomposes its input with a
Haar discrete wavelet transform, keeps the low-frequency `LL` sub-band
untouched, re-weights the directional `LH` and `HL` sub-bands, zeroes the
diagonal `HH` sub-band, and sums the result with an unfiltered raw branch. Its
robustness rests on the assumption that adversarial energy concentrates in high
frequencies — so the `LL` sub-band, the one the defence must preserve to keep
semantic structure, is never attenuated.

**WPLFA** (Wavelet-Projected Low-Frequency Attack) tests that gap: it projects
the attack gradient onto `LL` using the *same* wavelet basis as the defence,
normalises it, and accumulates it with momentum.

Concentrating perturbation energy at low frequencies is not a new idea and is
not claimed as one here. What this pipeline contributes is **measurement**: the
sub-band energy distribution of the perturbation that is actually injected, and
a direct test of whether high budget efficiency translates into a stronger
attack.

---

## Pipeline

Nine stages, each runnable on its own, sharing one Modal volume so each stage's
output is the next one's input.

| # | Stage | Device | What it does |
|---|---|---|---|
| 0 | `download` | CPU ×8 | Fetch 1,018 LIDC-IDRI CT series from TCIA |
| 1 | `preprocess` | CPU ×16 | Apply LUNA16 inclusion criteria, pack a patient-level split |
| 2 | `verify` | GPU | Gate: transform, determinism and constraint checks |
| 3 | `train` | GPU | Train LNG-SWR-ResUNet18, resumable across the 24 h limit |
| 4 | `evaluate` | GPU ×6 | Six attacks × three budgets, plus a step-size sensitivity sweep |
| 5 | `spectral` | CPU | Budget efficiency η, attack efficiency ρ, SSIM sub-band sensitivity |
| 6 | `tradeoff` | GPU | Time and memory against the number of attack steps |
| 7 | `volume3d` | GPU | Volumetric metrics and inter-slice continuity of the perturbation |
| 8 | `stats` | CPU | Friedman, Wilcoxon with Holm correction, TOST equivalence |

Three further stages sit outside `--stage all` because they are not part of the
main experiment: `probe` (a two-epoch cost estimate), `evaluate_mu` and
`stats_mu` (a momentum sweep).

### Attacks compared

| Attack | Gradient restricted to | Role |
|---|---|---|
| `PGD` | nothing | spatial baseline, full spectrum |
| `SSAH` | `{LH, HL, HH}` | high-frequency baseline, the defence's stated threat |
| `AutoAttack` | nothing, adaptive step size | parameter-free control |
| `WPLFA` | `{LL}` | proposed |
| `WPLFA_HH` | `{HH}` | ablation: negative control on sub-band choice |
| `WPLFA_NoMomentum` | `{LL}`, µ = 0 | ablation: isolates the momentum term |

All six maximise the same objective under the same threat model, step count and
step size, so any difference is attributable to the update direction. `SSAH`
and `AutoAttack` are adaptations of the published principles to segmentation,
not reimplementations, and the code says so where it matters.

---

## Quick start

Ubuntu 24.04 marks the system Python as externally managed (PEP 668), so
`pip install` fails system-wide. Use a virtual environment.

```bash
git clone https://github.com/haidar-zidan/WPLFA.git
cd WPLFA

python3 -m venv .venv
.venv/bin/pip install modal
source .venv/bin/activate

modal setup          # or: export MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
```

Run the stages in order:

```bash
modal run modal_app.py --stage download          # ~125 GB
modal run modal_app.py --stage preprocess
modal run modal_app.py --stage verify            # must report 0 FAIL

modal run modal_app.py --stage probe --epochs 2  # cost estimate, optional
modal volume get wplfa-data results/probe/cost_report.txt -

modal run --detach modal_app.py --stage train
modal run --detach modal_app.py --stage evaluate
modal run modal_app.py --stage spectral
modal run --detach modal_app.py --stage tradeoff
modal run modal_app.py --stage volume3d
modal run modal_app.py --stage stats
```

Several stages at once, or all nine:

```bash
modal run modal_app.py --stage spectral,volume3d,stats
modal run --detach modal_app.py --stage all
```

Use `--detach` for `train`, `evaluate` and `tradeoff` so the work survives a
closed terminal. Every stage is resumable: finished combinations are skipped on
a re-run, and training continues from `last.pt` with its RNG state restored.

### Checkpoints to inspect before continuing

| After | Look at | If it looks wrong |
|---|---|---|
| `preprocess` | `processed/data_flow.csv` | revisit the criteria before spending GPU time |
| `verify` | 0 FAIL, especially the Parseval row | η is not well defined; stop |
| `probe` | `results/probe/cost_report.txt` | adjust the budget or the epoch ceiling |
| `train` | `checkpoints/train_done.json` | if `max epochs reached` **and** `best_epoch` is near the ceiling, raise `epochs`, delete `train_done.json` and re-run |

### Monitoring

```bash
./progress.sh follow      # live log
./progress.sh             # summary of the latest stage
./progress.sh files       # what exists on the volume
./progress.sh pull        # download logs/ and results/
```

Every stage appends one row per event to `logs/progress_<stage>[_<worker>].csv`
and flushes immediately, so a crash never loses earlier rows. Columns include
`step`, `status`, `current`/`total`, `elapsed_s`, `eta_s` and a `metrics` field
carrying running values such as `dsc_running` and `eta_mean`.

### Trying it first, locally

`dry_run.py` runs every stage on a CPU with four real LIDC-IDRI series and tiny
settings, so the whole code path is proven before any cloud credit is spent. It
opens each expected output rather than only checking that it exists.

```bash
python3 -m venv .venv-local
.venv-local/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv-local/bin/pip install numpy scipy scikit-image pandas statsmodels PyWavelets \
    pylidc pydicom 'SQLAlchemy<2' matplotlib requests modal
.venv-local/bin/python dry_run.py --root ./dryrun
```

---

## Theory the code implements

The Haar filter bank is orthonormal, so Parseval's theorem splits a
perturbation's energy exactly across the four sub-bands:

```
‖δ‖² = ‖Δ_LL‖² + ‖Δ_LH‖² + ‖Δ_HL‖² + ‖Δ_HH‖²
```

Because the defence zeroes `HH`, any energy placed there is discarded. The
surviving fraction is the **budget efficiency**

```
η = (‖Δ_LL‖² + ‖Δ_LH‖² + ‖Δ_HL‖²) / ‖δ‖²
```

The spectral projection `P_S(g) = iDWT(M_S ⊙ DWT(g))` is linear, orthogonal and
idempotent, so zeroing sub-bands loses nothing beyond what is zeroed on
purpose. Setting `S = {LL}` should drive η towards 1 — but not to 1 exactly,
because `sign()` is non-linear and returns a little energy to `HH`.

Two measurement decisions follow, and both are implemented rather than assumed:

- **η is measured on the injected perturbation**, after `sign()`, after the
  L∞ projection and after clipping to the valid intensity range — not derived
  from the projected gradient. Reported per image in `subband_purity.csv`.
- **SSIM is reported over two regions**, the whole slice and inside the patient
  body mask. SSIM averages small local windows, so on CT the large, flat air
  background would otherwise dominate the figure.

`verify` checks the properties the rest of the pipeline depends on: perfect
reconstruction, Parseval, the sub-band naming convention, gradient determinism
in eval mode, that noise injection is training-only, projection idempotence,
sub-band purity of each attack's projected gradient, and that every attack
respects the L∞ budget and the intensity range.

---

## Configuration

Everything lives in `wplfa/config.py`. Change it there, not in a stage module.

| Setting | Value | Note |
|---|---|---|
| Inclusion criteria | ≤ 2.5 mm slices; ≥ 3 of 4 readers; ≥ 3 mm diameter; ≥ 7.07 mm² cross-section | LUNA16-derived; area in physical units because pixel spacing varies |
| Windowing | HU [−1000, 400] → [0, 1] | no lung-field masking |
| Split | 80 / 10 / 10 over **patients**, stratified, seed 42 | slice proportions differ, since patients contribute unequal counts |
| Model | ResNet-18 encoder, U-Net decoder, SWR + NIU + DMF | no deep supervision |
| Training | Adam, constant lr 1e-4, batch 20, ≤ 200 epochs, patience 60 | 200 is a ceiling; early stopping is expected to fire first |
| Losses | BCE 0.5 + Dice 0.5 for training; Soft Dice as the attack objective | the attack objective matches the reported metric |
| Budgets | ε ∈ {4, 8, 16}/255, α = 2/255, T = 20 | plus α ∈ {0.5, 1, 2}/255 at ε = 4/255 |
| Metrics | DSC, IoU, HD95, ASD, SSIM (two regions), η, ρ | distance metrics in millimetres |
| Statistics | patient-level; Friedman, Wilcoxon + Holm, TOST with Δ = 0.01 | Δ = 0.02 and 0.05 reported as sensitivity |

GPU type is pinned to `A100-40GB` rather than `A100`, because a bare `A100`
request may be served as the 80 GB variant and the trade-off timings would stop
being comparable. Note that the pin is not always honoured; every stage records
the GPU it actually received.

### On reproducing LNG-SWR

The architecture is rebuilt from the paper, since no source was released. Each
module follows a stated equation: the `1×1` sub-band gate with a sigmoid, sum
fusion of the two branches, absolute Gaussian noise of σ = 0.03 on each
convolution block's input, and the default strip-convolution fusion set.

Several parameters are **not stated in the paper** — epoch count, the Dice
weight, the base channel width, and every attack parameter — so this pipeline
sets its own and records them. Three deviations are deliberate: an
ImageNet-pretrained ResNet-18 encoder instead of a from-scratch U-Net, full
512 × 512 slices instead of 128 × 128 nodule crops, and transposed-convolution
upsampling instead of bilinear, because bilinear has no deterministic CUDA
backward and the attack needs reproducible input gradients.

Consequently the numbers here are **not comparable** to the paper's; only the
pattern is.

---

## Repository contents

| Path | Lines | Purpose |
|---|---|---|
| `modal_app.py` | 379 | Modal entry point: image, one function per unit of work, and the `--stage` driver with `--epochs`, `--batch-size` and `--gpu` for `probe`. |
| `dry_run.py` | 206 | Local CPU dry-run of every stage on four real series; opens each output and writes `dryrun_report.csv`. |
| `progress.sh` | 33 | Convenience wrapper: `follow`, `tail`, `files`, `pull`, `local`. |
| `progress_view.py` | 85 | Renders progress CSVs as a readable table; merges per-stage logs. |
| `wplfa/config.py` | 254 | Every setting in one dataclass, plus derived paths and the GPU rate table. |
| `wplfa/download.py` | 142 | Stage 0. Builds `manifest.csv` from the pylidc scan table joined with the TCIA series list, then downloads and unpacks with retries. |
| `wplfa/preprocess.py` | 296 | Stage 1. Three-level inclusion criteria, consensus and body masks, windowing, then the stratified patient split and memory-mapped packing. |
| `wplfa/verify.py` | 166 | Stage 2. Transform, determinism, projection and constraint checks. A FAIL aborts. |
| `wplfa/model.py` | 164 | LNG-SWR-ResUNet18: SWR, NIU, DMF, ResNet-18 encoder, U-Net decoder. |
| `wplfa/haar.py` | 178 | Orthonormal separable wavelet transform via the periodisation matrix; any basis, any depth; forward, inverse, projection, sub-band energy. |
| `wplfa/attacks.py` | 208 | The six attacks, each per-image so results do not depend on batching. |
| `wplfa/losses.py` | 22 | BCE + Dice for training, Soft Dice as the attack objective. |
| `wplfa/metrics.py` | 90 | Per-image DSC, IoU, HD95, ASD and SSIM, with the empty-prediction rule. |
| `wplfa/data.py` | 55 | Loads the packed splits; GPU-side rotation and flip augmentation. |
| `wplfa/train.py` | 162 | Stage 3. Resumable training with RNG state, early stopping on validation DSC, best and last checkpoints. |
| `wplfa/evaluate.py` | 316 | Stage 4. Per-image metrics, saved perturbations, per-iteration loss curves, step-size sensitivity, and injected sub-band purity. |
| `wplfa/spectral.py` | 99 | Stage 5. η and ρ per image, and the SSIM sub-band sensitivity experiment, which uses no model at all. |
| `wplfa/tradeoff.py` | 134 | Stage 6. Warm-up, peak-memory reset and CUDA-synchronised timing across step counts. |
| `wplfa/volume3d.py` | 159 | Stage 7. Volumetric DSC, HD95 and ASD with anisotropic spacing, plus inter-slice total variation of the perturbation. |
| `wplfa/stats.py` | 221 | Stage 8. Friedman gate, one-sided Wilcoxon with Holm correction, TOST, bootstrap confidence intervals and rank-biserial effect sizes. |
| `wplfa/probe.py` | 298 | Short timing run that extrapolates the dollar cost of the whole pipeline. Writes to `checkpoints/probe/`, never to `checkpoints/`. |
| `wplfa/progress.py` | 136 | CSV progress logging with ETA and running metrics, plus the log merger. |
| `wplfa/runtime.py` | 41 | Device selection, seeding, deterministic kernels, CUDA synchronisation. |
| `wplfa/compat.py` | 37 | Shims so pylidc 0.2.3 runs on Python 3.12 and NumPy ≥ 1.24. |

### On statistical direction

DSC falls when an attack succeeds; HD95 and ASD rise. The one-sided hypotheses
are therefore **opposite in sign**, and `stats.py` encodes this explicitly. For
SSIM the question is equivalence rather than difference, so TOST is used: a
non-significant difference test is not evidence of equivalence, and with enough
patients any trivial difference becomes significant.

The unit of analysis is the **patient**, not the slice, because slices from one
patient are not independent and treating them as such would inflate the sample.

### A note on pylidc

pylidc 0.2.3 still imports `pkg_resources`, which recent setuptools no longer
ships, so `setuptools==78.1.0` is pinned in the Modal image. `_check_imports`
runs at **image build time**, so a broken dependency fails the build instead of
the first job.

---

## Data source and licence

LIDC-IDRI is obtained from The Cancer Imaging Archive. This repository contains
**code only**, no imaging data and no checkpoints. Check the licence terms on
the collection page before redistributing any derived data.

## References

Armato, S. G., McLennan, G., Bidaut, L., et al. (2011). The Lung Image Database
Consortium (LIDC) and Image Database Resource Initiative (IDRI). *Medical
Physics*, 38(2), 915–931.

Clark, K., Vendt, B., Smith, K., et al. (2013). The Cancer Imaging Archive
(TCIA): maintaining and operating a public information repository. *Journal of
Digital Imaging*, 26(6), 1045–1057. doi:10.1007/s10278-013-9622-7

Croce, F., & Hein, M. (2020). Reliable evaluation of adversarial robustness with
an ensemble of diverse parameter-free attacks. *ICML*, PMLR 119, 2206–2216.

Lu, Y., Wang, Z., Xu, W., et al. (2025). Layer-wise Noise Guided Selective
Wavelet Reconstruction for Robust Medical Image Segmentation. arXiv:2511.16162.
Preprint.

Luo, C., Lin, Q., Xie, W., et al. (2022). Frequency-driven imperceptible
adversarial attack on semantic similarity. *CVPR*, 15315–15324.

Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards
deep learning models resistant to adversarial attacks. *ICLR*. arXiv:1706.06083.

Setio, A. A. A., Traverso, A., de Bel, T., et al. (2017). Validation,
comparison, and combination of algorithms for automatic detection of pulmonary
nodules in computed tomography images: The LUNA16 challenge. *Medical Image
Analysis*, 42, 1–13. doi:10.1016/j.media.2017.06.015
