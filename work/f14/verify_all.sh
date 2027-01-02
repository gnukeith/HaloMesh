#!/usr/bin/env bash
# Full reproducible verification for the F14 framing correction.
# One job on CPU 8, 900 MiB RAM cap, 16 MiB file cap, no HIP/Cargo/network.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
LOG="$ROOT/out/verify_all.log"
: > "$LOG"
run() { echo "### $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; echo | tee -a "$LOG"; }

run ./run.sh f13 f13
run ./run.sh f14 f14
run ./run_tests.sh f13/runtime/src f13
run ./run_tests.sh f14/runtime/src f14
run ./make_mutants.sh
run ./run_mutants.sh

ulimit -f 16384
ulimit -v 921600
mkdir -p out/probe
for t in f13 f14; do
  g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -pthread \
      -I"$t/runtime/src" probe/f14_probe.cpp -o "out/probe/f14_probe_$t" || exit 2
done
echo "### probe f13" | tee -a "$LOG"
taskset -c 8 ./out/probe/f14_probe_f13 2>&1 | tee -a "$LOG"
echo "### probe f14" | tee -a "$LOG"
taskset -c 8 ./out/probe/f14_probe_f14 2>&1 | tee -a "$LOG"

echo "### delta" | tee -a "$LOG"
diff -u f13/runtime/src/spec_telemetry.hpp f14/runtime/src/spec_telemetry.hpp \
  | sed -e '1s|.*|--- a/runtime/src/spec_telemetry.hpp|' -e '2s|.*|+++ b/runtime/src/spec_telemetry.hpp|' \
  > delta_f14_vs_f13.patch
wc -l delta_f14_vs_f13.patch | tee -a "$LOG"
sha256sum delta_f14_vs_f13.patch f14/runtime/src/spec_telemetry.hpp | tee -a "$LOG"
echo "### done" | tee -a "$LOG"