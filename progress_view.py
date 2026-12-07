"""Ringkas catatan kemajuan pipeline WPLFA.

    python progress_view.py <berkas-atau-folder-logs> ...
    cat progress_all.csv | python progress_view.py -

Menerima berkas progress CSV, beberapa berkas, atau folder logs. Bila diberi
folder, seluruh progress_*.csv digabung dan diurutkan menurut waktu, sehingga
kemajuan tetap terlihat saat pipeline masih berjalan.
"""
import csv
import glob
import os
import sys


def read_rows(args):
    if not args or args == ["-"]:
        return list(csv.DictReader(sys.stdin))
    paths = []
    for a in args:
        if os.path.isdir(a):
            paths += [p for p in sorted(glob.glob(os.path.join(a, "progress_*.csv")))
                      if os.path.basename(p) != "progress_all.csv"] or \
                     sorted(glob.glob(os.path.join(a, "progress_*.csv")))
        else:
            paths.append(a)
    rows = []
    for p in paths:
        try:
            with open(p, newline="", encoding="utf-8") as fh:
                rows += list(csv.DictReader(fh))
        except OSError as exc:
            print(f"(tidak terbaca: {p}: {exc})", file=sys.stderr)
    rows.sort(key=lambda r: r.get("timestamp_utc", ""))
    return rows


def hhmmss(sec):
    try:
        s = int(float(sec))
    except (TypeError, ValueError):
        return ""
    return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def main():
    rows = read_rows(sys.argv[1:])
    if not rows:
        print("(catatan kemajuan masih kosong)")
        return
    print(f"{len(rows)} baris   {rows[0]['timestamp_utc']}  ..  {rows[-1]['timestamp_utc']}")
    print(f"total berjalan: {hhmmss(rows[-1].get('elapsed_s'))}\n")

    last = {}
    for r in rows:
        last[(r["stage"], r["worker"], r["step"])] = r
    hdr = (f"{'tahap':<14}{'worker':<18}{'langkah':<34}{'status':<9}"
           f"{'maju':>10}{'%':>7}{'sisa':>9}  catatan")
    print(hdr)
    print("-" * min(len(hdr) + 46, 170))
    for (st, wk, step), r in list(last.items())[-40:]:
        total = r.get("total") or "0"
        maju = f"{r['current']}/{total}" if total not in ("", "0") else str(r["current"])
        pct = f"{float(r['percent']):.0f}%" if r.get("percent") else ""
        eta = hhmmss(r.get("eta_s")) if r.get("eta_s") else ""
        note = (r.get("metrics") or r.get("message") or "")[:60]
        print(f"{st[:13]:<14}{wk[:17]:<18}{step[:33]:<34}{r['status']:<9}"
              f"{maju:>10}{pct:>7}{eta:>9}  {note}")

    done = [r for r in rows if r["status"] == "done" and not r["step"].startswith("epoch_")]
    if done:
        print("\nlangkah yang sudah selesai (10 terakhir):")
        for r in done[-10:]:
            print(f"  {r['stage']:<12} {r['step'][:40]:<42} "
                  f"{hhmmss(r.get('step_elapsed_s')):>9}  {(r.get('metrics') or '')[:70]}")

    bad = [r for r in rows if r["status"] in ("error", "warning")]
    print(f"\nperingatan: {sum(1 for r in bad if r['status'] == 'warning')}   "
          f"kesalahan: {sum(1 for r in bad if r['status'] == 'error')}")
    for r in bad[-10:]:
        print(f"  [{r['stage']}|{r['worker']}] {r['status']}: {r.get('message', '')[:100]}")


if __name__ == "__main__":
    main()
