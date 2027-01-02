#!/usr/bin/env bash
# d197 reproduce: host CPU only, one core (5), one job, no network or device.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
ulimit -f 16384 2>/dev/null || ulimit -f "$(ulimit -Hf)"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/5"
sha256sum -c inputs.sha256
flock -x "$L" taskset -c 5 python3 d197.py > results.txt
sha256sum -c inputs.sha256
rm -rf __pycache__
sha256sum PLAN.md REPORT.md d197.py run.sh results.txt inputs.sha256 > manifest.sha256
tail -3 results.txt
