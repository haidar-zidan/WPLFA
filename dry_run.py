"""Local CPU dry-run of the complete pipeline with tiny settings.

It calls exactly the functions that modal_app.py calls on Modal, with:
  * 4 real LIDC-IDRI series downloaded from TCIA (3 with a qualifying nodule,
    1 without annotations), real pylidc preprocessing and packing,
  * 2 training epochs on a few slices, 2 attack steps, a few test images,
  * statistics on the tiny real output AND on a synthetic 30-patient table,
    so every statistical branch is executed.
At the end every expected output file is checked and dryrun_report.csv is
written. Exit code 0 means the whole code path ran without error.

    python dry_run.py --root /path/to/empty/dir
"""
import argparse
import os
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def select_series(cfg, rows, n_pos=3, n_clean=1):
    """Smallest series that will yield nodule slices / clean slices."""
    from wplfa.compat import import_pylidc
    pl, _ = import_pylidc(cfg.raw_dir)
    pos, clean = [], []
    for r in sorted(rows, key=lambda r: r["file_size_bytes"]):
        if r["slice_thickness_mm"] > cfg.max_slice_thickness_mm:
            continue
        if r["n_annotations"] == 0:
            if len(clean) < n_clean:
                clean.append(r)
            continue
        if len(pos) >= n_pos or any(p["patient_id"] == r["patient_id"] for p in pos):
            continue
        scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == r["series_uid"]).first()
        for c in scan.cluster_annotations(verbose=False):
            if (len(c) >= cfg.min_readers
                    and statistics.median(a.diameter for a in c) >= max(cfg.min_diameter_mm, 6)
                    and statistics.median_high(a.malignancy for a in c) >= cfg.min_malignancy):
                pos.append(r)
                break
        if len(pos) >= n_pos and len(clean) >= n_clean:
            break
    return pos + clean


EXPECTED = [
    "manifest.csv",
    "processed/data_flow.csv", "processed/split_patients.csv",
    "processed/images_train.npy", "processed/meta_test.csv",
    "results/verify/verify_report.csv",
    "results/probe/cost_estimate.csv", "results/probe/cost_breakdown.csv",
    "results/probe/cost_report.txt", "results/probe/probe_measurements.json",
    "checkpoints/best.pt", "checkpoints/last.pt", "checkpoints/train_done.json",
    "checkpoints/training_history.csv",
    "results/eval/per_image/Clean.csv",
    "results/eval/per_image_main.csv", "results/eval/per_image_alpha_sensitivity.csv",
    "results/eval/summary_main.csv", "results/eval/summary_alpha_sensitivity.csv",
    "results/eval/convergence_loss_curves.csv",
    "results/eval/delta/WPLFA__eps4of255.npy",
    "results/spectral/spectral_per_image.csv", "results/spectral/spectral_summary.csv",
    "results/spectral/ssim_sensitivity_summary.csv",
    "results/tradeoff/tradeoff.csv",
    "processed/bodies_test.npy", "results/eval/subband_purity.csv",
    "results/volume3d/volume3d_per_run.csv", "results/volume3d/volume3d_summary.csv",
    "results/stats/friedman.csv", "results/stats/wilcoxon_dsc_hd95_asd.csv",
    "results/stats/tost_ssim.csv", "results/stats/stats_summary.txt",
    "results/stats_synthetic/wilcoxon_dsc_hd95_asd.csv",
    "results/stats_synthetic/tost_ssim.csv",
    "logs/progress_all.csv",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    from wplfa.config import dry_run_config
    from wplfa.progress import Progress, merge_progress_logs
    cfg = dry_run_config(os.path.abspath(args.root))
    os.makedirs(cfg.root, exist_ok=True)
    P = lambda stage, worker="main": Progress(cfg.logs_dir, stage, worker, echo_every_s=1)
    timings = []

    def stage(name, fn):
        t0 = time.time()
        print(f"\n========== dry-run stage: {name} ==========", flush=True)
        try:
            fn()
            timings.append((name, "OK", time.time() - t0, ""))
        except Exception as exc:
            traceback.print_exc()
            timings.append((name, "ERROR", time.time() - t0, repr(exc)))
            raise

    state = {}

    def s_import_modal():
        import modal_app  # noqa: F401  (validates every Modal decorator)
        assert set(modal_app.STAGES) == {"download", "preprocess", "verify", "train",
                                         "evaluate", "spectral", "tradeoff",
                                         "volume3d", "stats"}
        assert modal_app.EXTRA_STAGES == ["probe"]

    def s_download():
        from wplfa.download import build_manifest, download_rows
        rows = build_manifest(cfg, P("download_manifest"))
        state["rows"] = select_series(cfg, rows)
        print("selected:", [(r["patient_id"], r["image_count"]) for r in state["rows"]])
        download_rows(cfg, state["rows"], P("download", "w000"))

    def s_preprocess():
        from wplfa.preprocess import pack, process_rows
        process_rows(cfg, state["rows"], P("preprocess", "w000"))
        pack(cfg, P("pack"))

    def s_verify():
        from wplfa.verify import run_verification
        print(run_verification(cfg, P("verify")).to_string(index=False))

    def s_probe():
        from wplfa.probe import run_probe
        run_probe(cfg, P("probe"), epochs=2)

    def s_train():
        from wplfa.train import train
        st = train(cfg, P("train"))
        assert st["done"], st

    def s_evaluate():
        from wplfa.evaluate import evaluate_attack, evaluate_clean, merge_results
        evaluate_clean(cfg, P("evaluate", "Clean"))
        for a in cfg.attacks:
            evaluate_attack(cfg, a, P("evaluate", a))
        merge_results(cfg, P("evaluate_merge"))

    def s_spectral():
        from wplfa.spectral import run_spectral
        run_spectral(cfg, P("spectral"))

    def s_tradeoff():
        from wplfa.tradeoff import run_tradeoff
        run_tradeoff(cfg, P("tradeoff"))

    def s_volume3d():
        from wplfa.volume3d import run_volume3d
        run_volume3d(cfg, P("volume3d"))

    def s_stats():
        from wplfa.stats import run_stats, synthetic_per_image
        run_stats(cfg, P("stats"))
        syn = os.path.join(cfg.results_dir, "stats_synthetic")
        os.makedirs(syn, exist_ok=True)
        csv = os.path.join(syn, "synthetic_per_image.csv")
        synthetic_per_image().to_csv(csv, index=False)
        run_stats(cfg, P("stats_synthetic"), per_image_csv=csv, out_dir=syn)

    import pandas as pd
    ok = True
    try:
        for name, fn in [("import_modal_app", s_import_modal), ("download", s_download),
                         ("preprocess", s_preprocess), ("verify", s_verify),
                         ("probe", s_probe), ("train", s_train), ("evaluate", s_evaluate),
                         ("spectral", s_spectral), ("tradeoff", s_tradeoff),
                         ("volume3d", s_volume3d), ("stats", s_stats)]:
            stage(name, fn)
    except Exception:
        ok = False
    finally:
        out, n = merge_progress_logs(cfg.logs_dir)
        print(f"\nprogress log: {out} ({n} rows)")

    checks = []
    for rel in EXPECTED:
        p = os.path.join(cfg.root, rel)
        size = os.path.getsize(p) if os.path.exists(p) else -1
        status, detail = ("OK" if size > 0 else "MISSING"), size
        # An output that exists but cannot be read is a failure too.
        if status == "OK" and rel.endswith(".csv"):
            try:
                n = len(pd.read_csv(p))
                detail = f"{size} B, {n} baris"
                if n == 0:
                    status = "EMPTY"
            except Exception as exc:
                status, detail = "UNREADABLE", repr(exc)[:80]
        checks.append({"item": rel, "kind": "output_file", "status": status, "detail": detail})
    for name, st, sec, err in timings:
        checks.append({"item": name, "kind": "stage", "status": st,
                       "detail": f"{sec:.1f}s {err}".strip()})
    rep = pd.DataFrame(checks)
    rep.to_csv(os.path.join(cfg.root, "dryrun_report.csv"), index=False)
    print("\n" + rep.to_string(index=False))
    bad = rep[rep["status"] != "OK"]
    if not ok or len(bad):
        print(f"\nDRY-RUN FAILED ({len(bad)} problem(s))")
        sys.exit(1)
    print("\nDRY-RUN PASSED")


if __name__ == "__main__":
    main()
