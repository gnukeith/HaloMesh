#!/usr/bin/env bash
# F09 build + run. Dev machine only, one job, no network, no Cargo, no listeners.
# Usage: ./build.sh [equiv|cost] [deadline_ms]
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-equiv}"
BUDGET="${2:-600000}"
SRC=prod_copy/src
OUT=out
mkdir -p "$OUT"
# Same ISA/optimisation flags as armor/CMakeLists.txt (minus -Werror so warnings do not block).
g++ -std=c++20 -O3 -DNDEBUG -fvisibility=hidden \
    -mtune=znver5 -fno-math-errno -fno-trapping-math \
    -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512bf16 -mfma \
    -fopenmp -pthread \
    -I"$SRC" \
    src/f09_test.cpp "$SRC/kernels.cpp" "$SRC/thread_pool.cpp" \
    -o "$OUT/f09_test"
echo "built $OUT/f09_test"
# Assigned core only, one job.
taskset -c 5 "$OUT/f09_test" "$MODE" "$BUDGET"
