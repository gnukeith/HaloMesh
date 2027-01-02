#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/scratch"
mkdir -p "$TMPDIR"
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0 \
  taskset -c 0 python3 -B lifecycle_witness.py
