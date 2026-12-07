"""Detailed progress logging to CSV.

Every stage writes one row per event to logs/progress_<stage>[_<worker>].csv.
Rows are flushed to disk immediately, so a crash never loses earlier rows.
On Modal, `on_flush` is a throttled Volume commit so logs survive a crash too.
"""
import csv
import datetime as _dt
import os
import sys
import time

FIELDS = ["timestamp_utc", "stage", "worker", "step", "status", "current",
          "total", "percent", "elapsed_s", "step_elapsed_s", "eta_s",
          "rate_per_s", "message", "metrics"]


def _fmt_metrics(metrics):
    if not metrics:
        return ""
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            v = f"{v:.6g}"
        parts.append(f"{k}={v}")
    return ";".join(parts)


class Progress:
    def __init__(self, logs_dir, stage, worker="main", on_flush=None,
                 flush_every_s=30.0, echo=True, echo_every_s=5.0):
        os.makedirs(logs_dir, exist_ok=True)
        suffix = "" if worker == "main" else f"_{worker}"
        self.path = os.path.join(logs_dir, f"progress_{stage}{suffix}.csv")
        self.stage, self.worker = stage, worker
        self.on_flush, self.flush_every_s = on_flush, flush_every_s
        self.echo, self.echo_every_s = echo, echo_every_s
        self.t0 = time.time()
        self._last_flush = 0.0
        self._last_echo = 0.0
        self.step, self.total, self.current, self.step_t0 = "", 0, 0, self.t0
        new = not os.path.exists(self.path)
        self._fh = open(self.path, "a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=FIELDS)
        if new:
            self._w.writeheader()
            self._fh.flush()

    # ----------------------------------------------------------------- core
    def _row(self, status, message="", metrics=None, force_echo=False):
        now = time.time()
        step_el = now - self.step_t0
        rate = self.current / step_el if step_el > 0 and self.current else 0.0
        eta = (self.total - self.current) / rate if rate > 0 and self.total else ""
        pct = 100.0 * self.current / self.total if self.total else ""
        row = {
            "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "stage": self.stage, "worker": self.worker, "step": self.step,
            "status": status, "current": self.current, "total": self.total,
            "percent": f"{pct:.2f}" if pct != "" else "",
            "elapsed_s": f"{now - self.t0:.2f}",
            "step_elapsed_s": f"{step_el:.2f}",
            "eta_s": f"{eta:.1f}" if eta != "" else "",
            "rate_per_s": f"{rate:.4g}" if rate else "",
            "message": message, "metrics": _fmt_metrics(metrics),
        }
        self._w.writerow(row)
        self._fh.flush()
        if self.echo and (force_echo or status != "progress"
                          or now - self._last_echo >= self.echo_every_s):
            self._last_echo = now
            pct_s = f"{row['percent']}%" if row["percent"] else ""
            eta_s = f"eta {row['eta_s']}s" if row["eta_s"] else ""
            print(f"[{self.stage}|{self.worker}] {self.step} {status} "
                  f"{self.current}/{self.total} {pct_s} {eta_s} {message} "
                  f"{row['metrics']}".rstrip(), file=sys.stdout, flush=True)
        if self.on_flush and (status != "progress"
                              or now - self._last_flush >= self.flush_every_s):
            self._last_flush = now
            try:
                self.on_flush()
            except Exception as exc:  # a failed commit must not kill the job
                print(f"[progress] flush failed: {exc}", file=sys.stderr)

    # ------------------------------------------------------------------ api
    def start(self, step, total=0, message="", metrics=None):
        self.step, self.total, self.current = step, int(total), 0
        self.step_t0 = time.time()
        self._row("start", message, metrics)

    def update(self, n=1, message="", metrics=None):
        self.current += n
        self._row("progress", message, metrics)

    def info(self, message, metrics=None):
        self._row("info", message, metrics)

    def skip(self, message, metrics=None):
        self._row("skip", message, metrics)

    def warn(self, message, metrics=None):
        self._row("warning", message, metrics, force_echo=True)

    def done(self, message="", metrics=None):
        self._row("done", message, metrics)

    def error(self, message, metrics=None):
        self._row("error", message, metrics, force_echo=True)

    def close(self):
        try:
            self._fh.close()
        finally:
            if self.on_flush:
                try:
                    self.on_flush()
                except Exception as exc:
                    print(f"[progress] final flush failed: {exc}", file=sys.stderr)


def merge_progress_logs(logs_dir, out_name="progress_all.csv"):
    """Concatenate every progress_*.csv into one file, sorted by time."""
    import glob
    rows = []
    for p in sorted(glob.glob(os.path.join(logs_dir, "progress_*.csv"))):
        if os.path.basename(p) == out_name:
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            rows.extend(csv.DictReader(fh))
    rows.sort(key=lambda r: r["timestamp_utc"])
    out = os.path.join(logs_dir, out_name)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return out, len(rows)
