#!/usr/bin/env bash
# Lihat kemajuan pipeline WPLFA.
#
#   ./progress.sh              ringkasan tahap terakhir dari Volume Modal
#   ./progress.sh follow       ikuti log Modal secara langsung
#   ./progress.sh tail         50 baris terakhir catatan kemajuan
#   ./progress.sh files        daftar berkas di Volume
#   ./progress.sh pull         unduh logs/ dan results/ ke folder ini
#   ./progress.sh local DIR    ringkasan dry-run lokal pada DIR
set -u
VOL=${WPLFA_VOLUME:-wplfa-data}
APP=${WPLFA_APP:-wplfa-thesis}
CMD=${1:-summary}

HERE=$(cd "$(dirname "$0")" && pwd)
# Pakai modal dari venv proyek bila ada, karena Python sistem dilindungi PEP 668.
[ -x "$HERE/.venv/bin/modal" ] && modal() { "$HERE/.venv/bin/modal" "$@"; }
ringkas() { python3 "$HERE/progress_view.py" "$@"; }

case "$CMD" in
  summary) modal volume get "$VOL" logs/progress_all.csv - 2>/dev/null | ringkas - ;;
  tail)    modal volume get "$VOL" logs/progress_all.csv - 2>/dev/null | tail -50 | column -t -s, ;;
  follow)  modal app logs "$APP" -f ;;
  files)   for d in logs processed checkpoints results; do
             echo "=== $d ==="; modal volume ls "$VOL" "$d" 2>/dev/null || echo "(belum ada)"
           done ;;
  pull)    modal volume get "$VOL" logs ./logs --force
           modal volume get "$VOL" results ./results --force
           echo "tersimpan di ./logs dan ./results" ;;
  local)   D=${2:?pakai: ./progress.sh local /path/ke/dryrun_root}
           ringkas "$D/logs" ;;
  *)       sed -n '2,12p' "$0" ;;
esac
