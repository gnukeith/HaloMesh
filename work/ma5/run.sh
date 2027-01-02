#!/bin/bash
# ma5 reproducible run. One job, one core, no network, no device.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
ulimit -f 16384
ulimit -v 665600
export TMPDIR="$PWD"
export PYTHONDONTWRITEBYTECODE=1
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5
V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
compiler=${1:-g++}
flock -x "$LOCK" taskset -c 5 "$compiler" -std=c++20 -O2 -Wall -Wextra -I "$V/hip" -I "$V/include" probe_geometry.cpp -o probe_geometry
flock -x "$LOCK" taskset -c 5 ./probe_geometry > probe.txt
flock -x "$LOCK" taskset -c 5 python3 -B counterfactual.py > evidence.txt
sha256sum PLAN.md REPORT.md probe_geometry.cpp probe.txt counterfactual.py evidence.txt run.sh > checksums.txt
