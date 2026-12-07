"""Single source of truth for every setting used by the pipeline.

Every value here corresponds to a statement in Bab III. Change a value here,
not inside a stage module, so the manuscript and the code cannot drift apart.
"""
import dataclasses
import math
import os
from dataclasses import dataclass, field


# Modal GPU rates, US dollars per second, read from modal.com/pricing.
# VERIFY before quoting: the site has shown more than one figure per GPU.
# Used by the cost probe to pick the right rate for whichever GPU it lands on.
GPU_USD_PER_S = {
    "A100-SXM4-40GB": 0.000608,
    "A100-40GB": 0.000608,
    "L40S": 0.000553,
    "A10": 0.000275,
    "A10G": 0.000275,
    "L4": 0.000206,
}


def gpu_rate(gpu_name_str, fallback):
    """Match a torch GPU name such as 'NVIDIA L4' against the rate table."""
    s = (gpu_name_str or "").upper().replace("NVIDIA", "").strip()
    best = None
    for key, rate in GPU_USD_PER_S.items():
        if key.upper() in s and (best is None or len(key) > len(best[0])):
            best = (key, rate)
    return best if best else (None, fallback)


def mu_variant_name(mu):
    """Attack name for an LL-targeted variant with momentum decay `mu`.

    Defined in this module, which imports nothing heavy, so that the local
    entrypoint can list the sweep without importing torch."""
    return f"WPLFA_Mu{int(round(mu * 100)):03d}"


def eps_tag(value):
    """Return a filesystem-safe tag for a budget expressed on the 0-255 scale,
    e.g. 4/255 -> '4of255', 0.5/255 -> '0p5of255'."""
    v = round(value * 255, 6)
    s = f"{v:g}".replace(".", "p")
    return f"{s}of255"


@dataclass
class Config:
    # ------------------------------------------------------------------ paths
    root: str = "/vol"

    # --------------------------------------------------------------- download
    tcia_base: str = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
    tcia_collection: str = "LIDC-IDRI"
    download_retries: int = 4
    download_timeout_s: int = 600

    # ---------------------------------- preprocessing and inclusion (Bab III 3.4)
    max_slice_thickness_mm: float = 2.5          # LUNA16 (Setio et al., 2017)
    min_readers: int = 3                         # >= 3 of 4 radiologists
    min_diameter_mm: float = 3.0                 # LIDC nodule size boundary
    min_malignancy: int = 3                      # median-high malignancy score
    min_area_mm2: float = math.pi * 1.5 ** 2     # circle of 3 mm diameter
    consensus_level: float = 0.5
    hu_min: float = -1000.0
    hu_max: float = 400.0
    # Lung masking is OFF by default (change A): it set 79-91 % of pixels to
    # exactly 0, and the [0,1] box constraint then rectifies every negative
    # perturbation there, leaking large LL energy into the HH-only variant.
    # Lu et al. (2025) also apply no lung mask, only HU windowing.
    lung_mask: bool = False
    lung_air_threshold_hu: float = -320.0
    # Body mask, for the in-body SSIM of change C. HU > -500 keeps soft tissue
    # and vessels while dropping air outside the patient and outside the FOV.
    body_threshold_hu: float = -500.0
    image_size: int = 512
    n_clean_slices: int = 10
    clean_depth_range: tuple = (0.3, 0.7)
    split_fractions: tuple = (0.8, 0.1, 0.1)

    # --------------------------------------------------- reproducibility (3.8)
    seed: int = 42

    # ---------------------------------------------------------- model (3.7)
    pretrained: bool = True
    # NIU: ABSOLUTE zero-mean Gaussian std, as in Lu et al. (2025) Sec. III-2,
    # who select sigma = 0.03 for LIDC-IDRI from their Fig. 8 sweep.
    niu_sigma: float = 0.03
    niu_gamma: tuple = (1.0, 1.0, 1.0, 1.0)   # per-stage gamma_l, sigma_l = gamma_l * sigma_0
    # 3 keeps the ImageNet-pretrained 7x7 stem of ResNet-18 usable unchanged;
    # the paper feeds its own U-Net encoder and does not fix this width.
    swr_refine_channels: int = 3
    dmf_kernels: tuple = ((1, 3), (1, 5), (3, 1), (5, 1))   # Lu et al. default strip set
    dmf_long_strips: bool = False             # optional {1x7,1x9,7x1,9x1} variant

    # ----------------------------------- wavelet basis of defence AND attack
    # Both share these values: a white-box adaptive attacker knows the basis
    # the defence uses (answers Reviewer 2, point 3).
    wavelet: str = "haar"           # haar | db2 | sym2 | ...
    wavelet_levels: int = 1         # n-level decomposition; LL = deepest approximation

    # ------------------------------------------------------- training (3.8)
    lr: float = 1e-4                # constant, no scheduler
    weight_decay: float = 1e-4      # Adam L2 regularisation (coupled)
    batch_size: int = 20
    # 200 is a CEILING, not a target: early stopping is expected to fire first.
    # Measured at 52 s/epoch on an A100-40GB, so 200 epochs caps the worst-case
    # training cost at about 2.9 GPU-hours. If the run ends with reason
    # "max epochs reached" AND best_epoch is close to 200, the ceiling bound it:
    # delete checkpoints/train_done.json, raise this value, and re-run; training
    # resumes from last.pt, so only the extra epochs are paid for.
    epochs: int = 200
    # Patience stays at 60. Lowering it to 20 would save only ~0.6 GPU-hours but
    # risks stopping on a temporary plateau, because validation DSC is computed
    # on just 570 nodule slices from 67 patients and the learning rate is
    # constant, so the signal is noisy.
    patience: int = 60              # early stopping on validation DSC
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    dice_smooth: float = 1e-5
    aug_rotation_deg: float = 25.0
    aug_vflip_p: float = 0.5
    train_allow_tf32: bool = True   # training only; attacks run in strict fp32
    train_log_every_batches: int = 25
    max_train_seconds_per_call: float = 23 * 3600

    # ------------------------------------------------- attacks (3.12-3.14)
    eps_list: tuple = (4 / 255, 8 / 255, 16 / 255)
    alpha: float = 2 / 255
    steps: int = 20
    mu: float = 1.0                 # WPLFA momentum decay
    xi: float = 1e-12               # L1 normalisation stabiliser
    apgd_beta: float = 0.75
    apgd_rho: float = 0.75
    eval_batch_size: int = 8
    sensitivity_eps: float = 4 / 255
    sensitivity_alphas: tuple = (0.5 / 255, 1 / 255, 2 / 255)
    attacks: tuple = ("PGD", "SSAH", "AutoAttack", "WPLFA", "WPLFA_HH",
                      "WPLFA_NoMomentum")
    # Momentum sweep. WPLFA uses mu = 1 and WPLFA_NoMomentum uses mu = 0; these
    # are the values between them, evaluated as a separate family so that the
    # results already reported for the six main attacks are left untouched.
    mu_sweep: tuple = (0.25, 0.5, 0.75, 0.9)

    # ------------------------------------------------------ trade-off (3.14.4)
    tradeoff_eps: float = 8 / 255
    tradeoff_steps: tuple = (5, 10, 20, 50)   # mengapit T=20; T=100 dibuang demi biaya
    tradeoff_max_images: int = 200   # cukup untuk bentuk kurva; waktu/memori per citra tak berubah

    # ------------------------------------------------------ spectral (3.11)
    ssim_sens_images: int = 200

    # ------------------------------------------------- 3-D evaluation (R2.4)
    min_run_length: int = 3         # shortest contiguous z-run scored in 3-D

    # ------------------------------------------- cost probe (stage "probe")
    # A short training run whose only purpose is to MEASURE speed, so the cost
    # of the full pipeline can be extrapolated before committing to it.
    # It writes to checkpoints/probe/, never to checkpoints/, so the real
    # training is not made to look finished.
    probe_epochs: int = 2
    probe_attack: str = "WPLFA"        # attack timed to extrapolate the rest
    probe_attack_batches: int = 3      # batches timed, after one warm-up
    probe_convergence_epochs: tuple = (100, 200, 300, 600)
    # Modal rates, US dollars. VERIFY against modal.com/pricing before
    # quoting: the page has shown more than one figure for the A100 40 GB.
    usd_gpu_per_s: float = 0.000608    # A100-40GB
    usd_cpu_per_core_s: float = 0.0000131
    usd_mem_per_gib_s: float = 0.00000222
    probe_gpu_cores: int = 8           # cores requested alongside the GPU
    probe_gpu_mem_gib: int = 64        # RAM requested alongside the GPU
    probe_cpu_cores: int = 4           # cores for the CPU-only stages
    probe_cpu_mem_gib: int = 16

    # ---------------------------------------------------- statistics (3.15)
    # Equivalence margins. The FIRST value is the primary one that carries the
    # conclusion; the rest are the pre-declared sensitivity analysis.
    tost_deltas: tuple = (0.01, 0.02, 0.05)
    # Additionally derive a data-anchored margin: Delta = the between-patient
    # standard deviation of the metric WITHIN one reference condition, so the
    # margin is tied to the spread that already exists between cases instead of
    # to a chosen digit. The rule is fixed here, before the experiment; the
    # number only appears once the real run has produced per-patient values.
    # Not circular: it uses the spread inside one condition, never the
    # between-attack difference that is being tested.
    tost_delta_from_sd: bool = False   # tersedia, tidak dipakai: lihat 3.15.4
    tost_sd_reference: str = "PGD"   # condition whose spread sets the margin
    significance: float = 0.05
    bootstrap_resamples: int = 10000

    # ------------------------------------------- dry-run limits (0 = no limit)
    limit_train_slices: int = 0
    limit_val_slices: int = 0
    limit_test_slices: int = 0

    # --------------------------------------------------------- derived paths
    @property
    def raw_dir(self):
        return os.path.join(self.root, "raw", "LIDC-IDRI")

    @property
    def processed_dir(self):
        return os.path.join(self.root, "processed")

    @property
    def per_scan_dir(self):
        return os.path.join(self.processed_dir, "per_scan")

    @property
    def ckpt_dir(self):
        return os.path.join(self.root, "checkpoints")

    @property
    def results_dir(self):
        return os.path.join(self.root, "results")

    @property
    def logs_dir(self):
        return os.path.join(self.root, "logs")

    @property
    def mu_sweep_attacks(self):
        return tuple(mu_variant_name(m) for m in self.mu_sweep)

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)

    def as_dict(self):
        return dataclasses.asdict(self)


def dry_run_config(root):
    """Tiny settings for the local CPU dry-run. Same code paths, smaller sizes."""
    return Config(
        root=root,
        n_clean_slices=4,
        batch_size=2,
        epochs=2,
        patience=60,
        train_log_every_batches=2,
        steps=2,
        eval_batch_size=2,
        tradeoff_steps=(1, 2),
        tradeoff_max_images=2,
        ssim_sens_images=2,
        bootstrap_resamples=200,
        limit_train_slices=6,
        limit_val_slices=3,
        limit_test_slices=3,
    )
