#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
HERE="$PWD"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
CYCLE="${HM_D306_CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
Q="$CYCLE/compare-v1"
OUT_DIR="${HM_D306_OUT:-$HERE/out}"
mkdir -p "$OUT_DIR"
export TMPDIR="$OUT_DIR"
export HM_D306_CYCLE="$CYCLE"
export HM_D306_OUT="$OUT_DIR"
for p in d267 d280 md8 md9 d253 d239 d261; do
  (cd "$Q/$p" && sha256sum -c --quiet manifest.sha256)
done
(cd "$CYCLE" && sha256sum -c --quiet "$HERE/inputs.sha256")
exec flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9 \
  taskset -c 9 python3 -B lifecycle_model.py
