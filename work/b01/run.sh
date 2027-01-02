#!/usr/bin/env bash
# B01 reproducibility entry point. CPU 2 only, one job, no network, no build.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1
export PYTHONHASHSEED=0
taskset -c 2 python3 conformance.py
taskset -c 2 python3 test_sim.py
taskset -c 2 python3 run.py
taskset -c 2 python3 extra.py
if [ -d scratch/a ]; then
  rm -rf scratch/verify && mkdir -p scratch/verify && cp -r scratch/a/* scratch/verify/
  ( cd scratch/verify && patch -p1 --dry-run < ../../candidate_delta.patch )
  echo "candidate_delta.patch applies cleanly to the pristine reference copy"
fi
sha256sum conformance.py test_sim.py refport.py sim.py scenarios.py run.py \
  extra.py apply_delta.py candidate_delta.patch PLAN.md out/results.json
