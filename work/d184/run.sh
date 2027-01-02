#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
QROOT="${QROOT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1}"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2

ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export TMPDIR="$PWD"

# Read-only input pin check; nothing outside this directory is written.
for q in me10 d167 d142 e224; do
  (cd "$QROOT/$q" && sha256sum -c --quiet manifest.sha256)
done

flock -x "$LOCK" taskset -c 2 \
  python3 study.py --qroot "$QROOT" --out results.json | tee observed.txt
