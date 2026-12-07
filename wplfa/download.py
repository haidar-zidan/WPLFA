"""Stage 0: download the CT series of LIDC-IDRI from TCIA (public NBIA v1 API).

Only the 1018 series that carry pylidc annotations are downloaded. Files are
stored as raw/LIDC-IDRI/<PatientID>/<StudyUID>/<SeriesUID>/*.dcm, the layout
pylidc looks up first."""
import csv
import os
import shutil
import tempfile
import time
import zipfile

import requests

from .compat import import_pylidc

MANIFEST_FIELDS = ["patient_id", "study_uid", "series_uid", "slice_thickness_mm",
                   "pixel_spacing_mm", "image_count", "file_size_bytes",
                   "n_annotations"]


def series_dir(cfg, row):
    return os.path.join(cfg.raw_dir, row["patient_id"], row["study_uid"], row["series_uid"])


def build_manifest(cfg, progress):
    """Join the pylidc scan table with the TCIA series list."""
    progress.start("manifest", 2, "querying pylidc and TCIA")
    pl, _ = import_pylidc(cfg.raw_dir)
    scans = pl.query(pl.Scan).all()
    progress.update(1, f"{len(scans)} scans in pylidc")
    r = requests.get(f"{cfg.tcia_base}/getSeries",
                     params={"Collection": cfg.tcia_collection, "Modality": "CT"},
                     timeout=cfg.download_timeout_s)
    r.raise_for_status()
    tcia = {s["SeriesInstanceUID"]: s for s in r.json()}
    rows, missing = [], 0
    for s in scans:
        t = tcia.get(s.series_instance_uid)
        if t is None:
            missing += 1
            continue
        rows.append({
            "patient_id": s.patient_id, "study_uid": s.study_instance_uid,
            "series_uid": s.series_instance_uid,
            "slice_thickness_mm": s.slice_thickness, "pixel_spacing_mm": s.pixel_spacing,
            "image_count": int(t.get("ImageCount", 0)),
            "file_size_bytes": int(t.get("FileSize", 0)),
            "n_annotations": len(s.annotations),
        })
    rows.sort(key=lambda r: (r["patient_id"], r["series_uid"]))
    os.makedirs(cfg.root, exist_ok=True)
    path = os.path.join(cfg.root, "manifest.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    total_gb = sum(r["file_size_bytes"] for r in rows) / 1e9
    progress.update(1, f"manifest written: {path}",
                    {"series": len(rows), "missing_in_tcia": missing,
                     "total_gb": round(total_gb, 2)})
    progress.done()
    return rows


def read_manifest(cfg):
    with open(os.path.join(cfg.root, "manifest.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["image_count"] = int(r["image_count"])
        r["file_size_bytes"] = int(r["file_size_bytes"])
        r["n_annotations"] = int(r["n_annotations"])
        r["slice_thickness_mm"] = float(r["slice_thickness_mm"])
        r["pixel_spacing_mm"] = float(r["pixel_spacing_mm"])
    return rows


def _count_dcm(path):
    if not os.path.isdir(path):
        return 0
    return sum(1 for f in os.listdir(path) if f.lower().endswith(".dcm"))


def download_one(cfg, row):
    """Download and unpack one series. Returns (status, n_files, bytes, seconds)."""
    dest = series_dir(cfg, row)
    if _count_dcm(dest) >= row["image_count"] > 0:
        return "skip_complete", _count_dcm(dest), 0, 0.0
    t0 = time.time()
    last_err = None
    for attempt in range(1, cfg.download_retries + 1):
        tmpdir = tempfile.mkdtemp(prefix="lidc_")
        try:
            zpath = os.path.join(tmpdir, "series.zip")
            with requests.get(f"{cfg.tcia_base}/getImage",
                              params={"SeriesInstanceUID": row["series_uid"]},
                              stream=True, timeout=cfg.download_timeout_s) as r:
                r.raise_for_status()
                nbytes = 0
                with open(zpath, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
                        nbytes += len(chunk)
            unpack = os.path.join(tmpdir, "unpacked")
            with zipfile.ZipFile(zpath) as zf:
                for member in zf.infolist():
                    name = os.path.basename(member.filename)
                    if member.is_dir() or not name.lower().endswith(".dcm"):
                        continue
                    os.makedirs(unpack, exist_ok=True)
                    with zf.open(member) as src, open(os.path.join(unpack, name), "wb") as dst:
                        shutil.copyfileobj(src, dst)
            n = _count_dcm(unpack)
            if row["image_count"] and n < row["image_count"]:
                raise IOError(f"expected {row['image_count']} files, got {n}")
            if os.path.isdir(dest):
                shutil.rmtree(dest)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(unpack, dest)
            return "downloaded", n, nbytes, time.time() - t0
        except Exception as exc:  # retry with backoff
            last_err = exc
            time.sleep(min(60, 5 * attempt))
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    raise RuntimeError(f"{row['series_uid']}: download failed: {last_err}")


def download_rows(cfg, rows, progress):
    progress.start("download", len(rows))
    n_ok = n_skip = 0
    for row in rows:
        status, n, nbytes, sec = download_one(cfg, row)
        if status == "skip_complete":
            n_skip += 1
        else:
            n_ok += 1
        mbps = nbytes / 1e6 / sec if sec > 0 else 0.0
        progress.update(1, f"{row['patient_id']} {status}",
                        {"files": n, "mb": round(nbytes / 1e6, 1),
                         "mb_per_s": round(mbps, 2)})
    progress.done(metrics={"downloaded": n_ok, "skipped": n_skip})
