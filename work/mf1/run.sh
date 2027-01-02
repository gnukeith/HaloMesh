#!/usr/bin/env bash
# Reproducible command for the F1 comparison intake. Development only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
export HM_F1_REF_V="$CYCLE/../reference-v8/kernels"
export HM_F1_REF_W="$CYCLE/../reference-wave8/kernels"
export HM_F1_PATCH="$CYCLE/frontier-review/init-logits.patch"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE/out"
mkdir -p "$TMPDIR"
ulimit -c 0 -f 16384
exec flock -x "$CYCLE/limits/10" taskset -c 10 python3 "$HERE/f1_run.py"
