#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
OUT_DIR="${TMPDIR:-$PWD/out}"
mkdir -p "$OUT_DIR"
export TMPDIR="$OUT_DIR"
sha256sum -c --quiet inputs.sha256
exec flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 \
  taskset -c 11 python3 -B d267_selfcheck.py
