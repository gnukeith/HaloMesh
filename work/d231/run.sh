#!/usr/bin/env bash
set -euo pipefail
set -o pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
WORK=$(cd "$(dirname "$0")" && pwd)
cd "$WORK"
export TMPDIR="$WORK"
REVIEW=/tmp/hm-delivery-study.CoKUaGGX/review
(cd "$REVIEW" && sha256sum -c --quiet "$WORK/inputs.sha256")
flock -x "$REVIEW/cycle/limits/10" taskset -c 10 python3 dp.py > results.txt
(cd "$REVIEW" && sha256sum -c --quiet "$WORK/inputs.sha256")
rm -rf __pycache__
