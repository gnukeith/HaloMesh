#!/usr/bin/env bash
# D271 bounded CPU repro: one job, core 3, lock 3, private temp, no service.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYCLE/compare-v1"
export HERE CYCLE Q
export PYTHONDONTWRITEBYTECODE=1
export LC_ALL=C
export TMPDIR="$HERE/tmp"
mkdir -p "$HERE/out" "$HERE/tmp"
ulimit -c 0 -f 16384

{
  for d in "$Q/md7" "$Q/d239" "$Q/md6" "$Q/d235" "$Q/d224" "$Q/d238" "$Q/d240" "$CYCLE/pinned/md5d"; do
    echo "== $d =="
    if ! (cd "$d" && sha256sum -c --quiet manifest.sha256); then
      echo "FAILED"
      exit 1
    fi
    echo "OK"
  done
  echo "== $Q/d224/extra.sha256 =="
  (cd "$Q/d224" && sha256sum -c --quiet extra.sha256)
  echo "OK"
} | tee "$HERE/out/input_check.txt"

exec flock -x "$CYCLE/limits/3" taskset -c 3 bash -c '
  python3 -B "$HERE/d271_exercise.py" --observer-only "$HERE/out/observer_only" || exit $?
  exec python3 -B "$HERE/d271_exercise.py"
'
