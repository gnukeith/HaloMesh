#!/usr/bin/env bash
# ma13 reproduce. Host only, one core, one job, no network, no model.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/0"
sha256sum -c inputs.sha256
flock -x "$L" taskset -c 0 python3 ma13.py > results.txt
echo "exit=$?" >> results.txt
sha256sum -c inputs.sha256
rm -rf __pycache__
sha256sum PLAN.md REPORT.md ma13_vprim.py ma13_binding.py ma13.py run.sh results.txt > manifest.sha256
tail -3 results.txt