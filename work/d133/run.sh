#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -c 0 -f 16384
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
(cd "$C" && sha256sum -c "$TMPDIR/INPUTS.sha256")
rm -f .observed.check
flock -x "$C/limits/9" taskset -c 9 /usr/bin/time -f 'elapsed=%e rss_kib=%M' python3 -B test_oracle.py > .observed.check
diff -u observed.txt .observed.check
rm -f .observed.check
sha256sum -c SHA256SUMS
