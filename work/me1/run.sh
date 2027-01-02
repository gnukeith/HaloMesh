#!/usr/bin/env bash
# ME1 reproducible command: one core, one job, bounded files, no bytecode.
# Usage: ./run.sh [--strict]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

LOCK="${HM_LOCK:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10}"
CORE="${HM_CORE:-10}"

ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"

flock -x "$LOCK" taskset -c "$CORE" python3 coverage_test.py "$@"
rc=$?

sha256sum PLAN.md REPORT.md coverage_test.py srcrules.py track_ml5.py recon_ml5.py \
          track_gguf.py recon_gguf.py track_ds.py recon_ds.py run.sh report.json \
          > SHA256SUMS
echo "wrote SHA256SUMS"
exit $rc
