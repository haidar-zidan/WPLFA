"""Modal entry point for the whole WPLFA thesis pipeline.

Usage (from this folder):
    modal run modal_app.py --stage download
    modal run modal_app.py --stage preprocess
    modal run modal_app.py --stage verify
    modal run modal_app.py --stage probe --epochs 2      # perkiraan biaya
    modal run --detach modal_app.py --stage train
    modal run modal_app.py --stage evaluate
    modal run modal_app.py --stage spectral
    modal run modal_app.py --stage tradeoff
    modal run modal_app.py --stage volume3d
    modal run modal_app.py --stage stats
    modal run --detach modal_app.py --stage evaluate_mu   # momentum sweep
    modal run modal_app.py --stage stats_mu
    modal run --detach modal_app.py --stage all

Every stage writes detailed progress to /vol/logs/progress_<stage>*.csv and the
final step merges them into /vol/logs/progress_all.csv. Download with:
    modal volume get wplfa-data logs ./logs
    modal volume get wplfa-data results ./results
"""
import modal

APP_NAME = "wplfa-thesis"
VOL_NAME = "wplfa-data"
ROOT = "/vol"
GPU = "A100-40GB"          # pinned: a plain "A100" may be upgraded to 80 GB

PIP = ["torch==2.5.1", "torchvision==0.20.1", "numpy==1.26.4", "scipy==1.13.1",
       "scikit-image==0.24.0", "pandas==2.2.2", "statsmodels==0.14.2",
       "PyWavelets==1.6.0", "pylidc==0.2.3", "pydicom==2.4.4", "SQLAlchemy==1.4.52",
       "matplotlib==3.8.4", "requests==2.32.3",
       # pylidc 0.2.3 imports pkg_resources, which newer setuptools no longer
       # ships. Pin a version that still provides it, or pylidc fails to import.
       "setuptools==78.1.0"]


def _cache_resnet_weights():
    from torchvision.models import ResNet18_Weights, resnet18
    resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)


def _check_imports():
    """Fail at IMAGE BUILD time, not on the first run, if a dependency is
    broken. pylidc is the fragile one: it imports pkg_resources."""
    import numpy as np
    for name, typ in (("int", int), ("float", float), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    import configparser
    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser
    import pkg_resources  # noqa: F401
    import pylidc  # noqa: F401
    import pydicom, scipy, skimage, statsmodels, pywt, torch  # noqa: F401
    print("semua dependensi penting dapat diimpor")


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install(*PIP)
         .env({"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1",
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
         .run_function(_cache_resnet_weights)
         .run_function(_check_imports)
         .add_local_python_source("wplfa"))

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
VOLS = {ROOT: vol}
STAGES = ["download", "preprocess", "verify", "train", "evaluate", "spectral",
          "tradeoff", "volume3d", "stats"]
# "probe" is a cost estimate, not part of the experiment, so it is NOT in
# STAGES and never runs under --stage all.
EXTRA_STAGES = ["probe", "evaluate_mu", "stats_mu"]


def _cfg():
    from wplfa.config import Config
    return Config(root=ROOT)


def _progress(stage, worker="main"):
    from wplfa.progress import Progress
    return Progress(_cfg().logs_dir, stage, worker, on_flush=vol.commit)


def _chunks(rows, size):
    return [rows[i:i + size] for i in range(0, len(rows), size)]


# ------------------------------------------------------------------ stage 0
@app.function(volumes=VOLS, timeout=3600, cpu=2, memory=4096)
def build_manifest_fn():
    from wplfa.download import build_manifest
    p = _progress("download_manifest")
    rows = build_manifest(_cfg(), p)
    p.close()
    vol.commit()
    return rows


@app.function(volumes=VOLS, timeout=3600, cpu=1, memory=2048)
def read_manifest_fn():
    vol.reload()
    from wplfa.download import read_manifest
    return read_manifest(_cfg())


@app.function(volumes=VOLS, timeout=6 * 3600, cpu=2, memory=4096, max_containers=8,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def download_chunk_fn(rows, worker):
    vol.reload()
    from wplfa.download import download_rows
    p = _progress("download", worker)
    download_rows(_cfg(), rows, p)
    p.close()
    vol.commit()
    return len(rows)


# ------------------------------------------------------------------ stage 1
@app.function(volumes=VOLS, timeout=6 * 3600, cpu=4, memory=16384, max_containers=16,
              retries=modal.Retries(max_retries=1, initial_delay=30.0))
def preprocess_chunk_fn(rows, worker):
    vol.reload()
    from wplfa.preprocess import process_rows
    p = _progress("preprocess", worker)
    agg = process_rows(_cfg(), rows, p)
    p.close()
    vol.commit()
    return agg


@app.function(volumes=VOLS, timeout=4 * 3600, cpu=4, memory=32768)
def pack_fn():
    vol.reload()
    from wplfa.preprocess import pack
    p = _progress("pack")
    agg = pack(_cfg(), p)
    p.close()
    vol.commit()
    return agg


# ------------------------------------------------------------------ stage 2
@app.function(volumes=VOLS, gpu=GPU, timeout=3600, cpu=4, memory=16384)
def verify_fn():
    vol.reload()
    from wplfa.verify import run_verification
    p = _progress("verify")
    try:
        df = run_verification(_cfg(), p)
    finally:
        p.close()
        vol.commit()
    return df.to_dict("records")


# ------------------------------------------------------------------ stage 3
@app.function(volumes=VOLS, gpu=GPU, timeout=6 * 3600, cpu=8, memory=65536)
def probe_fn(epochs, batch_size):
    """Short training run used only to measure speed and estimate cost."""
    vol.reload()
    from wplfa.probe import run_probe
    p = _progress("probe")
    try:
        meas = run_probe(_cfg(), p, epochs=epochs, batch_size=batch_size)
    finally:
        p.close()
        vol.commit()
    return meas


@app.function(volumes=VOLS, gpu=GPU, timeout=24 * 3600, cpu=8, memory=65536)
def train_fn():
    vol.reload()
    from wplfa.train import train
    p = _progress("train")
    try:
        status = train(_cfg(), p)
    finally:
        p.close()
        vol.commit()
    return status


# ------------------------------------------------------------------ stage 4
# cpu=8: SSIM (skimage) and the HD95/ASD distance transforms (scipy) run on
# the CPU for every image, so the default 0.125-core share would throttle
# these stages badly even though the attack itself is on the GPU.
@app.function(volumes=VOLS, gpu=GPU, timeout=6 * 3600, cpu=8, memory=32768)
def evaluate_clean_fn():
    vol.reload()
    from wplfa.evaluate import evaluate_clean
    p = _progress("evaluate", "Clean")
    evaluate_clean(_cfg(), p)
    p.close()
    vol.commit()


@app.function(volumes=VOLS, gpu=GPU, timeout=24 * 3600, cpu=8, memory=32768,
              max_containers=6)
def evaluate_attack_fn(attack):
    vol.reload()
    from wplfa.evaluate import evaluate_attack
    p = _progress("evaluate", attack)
    files = evaluate_attack(_cfg(), attack, p, on_combo_done=vol.commit)
    p.close()
    vol.commit()
    return files


@app.function(volumes=VOLS, timeout=3600, cpu=4, memory=16384)
def merge_eval_fn():
    vol.reload()
    from wplfa.evaluate import merge_results
    p = _progress("evaluate_merge")
    merge_results(_cfg(), p)
    p.close()
    vol.commit()


# ------------------------------------------------------------- stages 5-7
@app.function(volumes=VOLS, timeout=6 * 3600, cpu=8, memory=65536)
def spectral_fn():
    vol.reload()
    from wplfa.spectral import run_spectral
    p = _progress("spectral")
    run_spectral(_cfg(), p)
    p.close()
    vol.commit()


@app.function(volumes=VOLS, gpu=GPU, timeout=24 * 3600, cpu=8, memory=32768)
def tradeoff_fn():
    vol.reload()
    from wplfa.tradeoff import run_tradeoff
    p = _progress("tradeoff")
    run_tradeoff(_cfg(), p, on_row=vol.commit)
    p.close()
    vol.commit()


@app.function(volumes=VOLS, gpu=GPU, timeout=6 * 3600, cpu=8, memory=32768)
def volume3d_fn():
    vol.reload()
    from wplfa.volume3d import run_volume3d
    p = _progress("volume3d")
    run_volume3d(_cfg(), p)
    p.close()
    vol.commit()


@app.function(volumes=VOLS, timeout=3600, cpu=4, memory=16384)
def stats_mu_fn():
    """Statistics for the momentum family: WPLFA against each mu variant.

    Run as its own family so that the Holm correction applied to the six main
    attacks, and therefore the p-values already reported, stay unchanged."""
    vol.reload()
    import os
    from wplfa.stats import run_stats
    cfg = _cfg()
    others = tuple(cfg.mu_sweep_attacks) + ("WPLFA_NoMomentum",)
    p = _progress("stats_mu")
    run_stats(cfg, p,
              per_image_csv=os.path.join(cfg.results_dir, "eval", "per_image_main.csv"),
              out_dir=os.path.join(cfg.results_dir, "stats_mu"),
              others=others)
    p.close()
    vol.commit()
    return others


@app.function(volumes=VOLS, timeout=3600, cpu=2, memory=8192)
def stats_fn():
    vol.reload()
    from wplfa.stats import run_stats
    p = _progress("stats")
    run_stats(_cfg(), p)
    p.close()
    vol.commit()


@app.function(volumes=VOLS, timeout=1800, cpu=1, memory=2048)
def merge_logs_fn():
    vol.reload()
    from wplfa.progress import merge_progress_logs
    out, n = merge_progress_logs(_cfg().logs_dir)
    vol.commit()
    return out, n


# ---------------------------------------------------------------- driver
@app.local_entrypoint()
def main(stage: str = "all", epochs: int = 0, batch_size: int = 0, gpu: str = ""):
    """stage: one stage, several separated by commas, or all.
    epochs: only for --stage probe; how many epochs to time.
    batch_size: only for --stage probe; override the batch size to compare
    throughput. It does NOT change the real training, which always uses
    cfg.batch_size.
    gpu: only for --stage probe; try another GPU type, e.g. L4, A10G, L40S.
    The real stages always use the GPU pinned at the top of this file."""
    stages = STAGES if stage == "all" else [s.strip() for s in stage.split(",")]
    unknown = set(stages) - set(STAGES) - set(EXTRA_STAGES)
    if unknown:
        raise SystemExit(f"unknown stage(s) {sorted(unknown)}; "
                         f"choose from {STAGES + EXTRA_STAGES} or all")
    if (epochs or batch_size or gpu) and stages != ["probe"]:
        print("catatan: --epochs, --batch-size dan --gpu hanya untuk --stage probe")
    try:
        for s in stages:
            print(f"========== stage: {s} ==========")
            if s == "download":
                rows = build_manifest_fn.remote()
                jobs = [(c, f"w{i:03d}") for i, c in enumerate(_chunks(rows, 20))]
                print(f"{len(rows)} series in {len(jobs)} chunks")
                for n in download_chunk_fn.starmap(jobs):
                    print(f"  chunk done: {n} series")
            elif s == "preprocess":
                rows = read_manifest_fn.remote()
                jobs = [(c, f"w{i:03d}") for i, c in enumerate(_chunks(rows, 10))]
                for agg in preprocess_chunk_fn.starmap(jobs):
                    print(f"  chunk done: positive={agg['positive_slices']} "
                          f"clean={agg['clean_slices']}")
                print("  pack:", pack_fn.remote())
            elif s == "probe":
                fn = probe_fn.with_options(gpu=gpu) if gpu else probe_fn
                m = fn.remote(epochs or 0, batch_size or 0)
                print(f"  GPU               : {m['gpu']}")
                print(f"  ukuran batch      : {m['batch_size']} "
                      f"({m['updates_per_epoch']} pembaruan/epoch)")
                print(f"  waktu per epoch   : {m['epoch_seconds']:.1f} s "
                      f"({m['epoch_seconds'] / 60:.1f} menit)")
                print(f"  waktu per irisan  : "
                      f"{1000 * m['seconds_per_slice_per_epoch']:.2f} ms  <- bandingkan ini")
                print(f"  irisan latih      : {m['train_slices']}")
                print(f"  memori pelatihan  : {m['train_peak_gpu_mem_mb']:.0f} MB")
                print(f"  serangan          : {m['attack_ms_per_step_per_image']:.3f} "
                      f"ms per langkah per citra")
                print("  rincian biaya ada di results/probe/cost_report.txt")
            elif s == "verify":
                for r in verify_fn.remote():
                    print(f"  {r['status']:5s} {r['check']} = {r['value']}")
            elif s == "train":
                for call in range(1, 11):
                    status = train_fn.remote()
                    print(f"  call {call}: {status}")
                    if status.get("done"):
                        break
                else:
                    raise SystemExit("training not finished after 10 calls")
            elif s == "evaluate":
                from wplfa.config import Config
                evaluate_clean_fn.remote()
                for files in evaluate_attack_fn.map(list(Config().attacks)):
                    print(f"  wrote {len(files)} file(s)")
                merge_eval_fn.remote()
            elif s == "spectral":
                spectral_fn.remote()
            elif s == "tradeoff":
                tradeoff_fn.remote()
            elif s == "volume3d":
                volume3d_fn.remote()
            elif s == "evaluate_mu":
                from wplfa.config import Config
                names = list(Config().mu_sweep_attacks)
                print(f"  momentum sweep: {names}")
                for files in evaluate_attack_fn.map(names):
                    print(f"  wrote {len(files)} file(s)")
                merge_eval_fn.remote()
            elif s == "stats_mu":
                print("  momentum family:", stats_mu_fn.remote())
            elif s == "stats":
                stats_fn.remote()
    finally:
        out, n = merge_logs_fn.remote()
        print(f"progress log: {out} ({n} rows)")
