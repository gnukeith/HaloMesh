#!/bin/sh
# ME13 reproducible run.
#   sh work/me13/run.sh
# Serialised on the assigned core with the exclusive cycle lock, one job.
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK="${ME13_LOCK:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6}"
CORE="${ME13_CORE:-6}"
if [ "${ME13_LOCKED:-0}" != "1" ]; then
  ME13_LOCKED=1 exec flock -x "$LOCK" taskset -c "$CORE" sh "$HERE/run.sh"
fi

cd "$HERE"
ulimit -c 0
ulimit -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE/tmp"
mkdir -p tmp results

CXX="${CXX:-g++}"
PYTHON="${PYTHON:-python3}"

echo "== build =="
"$CXX" -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
       -fno-unsafe-math-optimizations -Wall -Wextra \
       -o tmp/me13_test me13_test.cpp
echo "build ok"

echo "== host test =="
./tmp/me13_test > results/host_test.log 2>&1 || {
  echo "HOST TEST FAILED"; tail -40 results/host_test.log; exit 1; }
tail -6 results/host_test.log

echo "== sensitivity =="
"$PYTHON" bench_oscillation.py > results/oscillation.log 2>&1 || {
  echo "SENSITIVITY FAILED"; tail -40 results/oscillation.log; exit 1; }
tail -4 results/oscillation.log

echo "== checksums =="
sha256sum PLAN.md REPORT.md hmnl_uniform_host.cpp me13_test.cpp me13_uniform.hip \
          bench_oscillation.py run.sh \
          results/host_test.log results/oscillation.log > checksums.sha256
cat checksums.sha256
echo "ME13_RUN_OK"