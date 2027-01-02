#!/usr/bin/env bash
# Build and run the D03 simulator on the assigned core. No network, no devices.
# Usage: run.sh [--quick]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
V8=${HM_V8_TRANSPORT:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/transport}
CPU=${HM_CPU:-8}
mkdir -p "$HERE/results"
[ -f "$V8/include/halomesh_transport.h" ] || { echo "reference-v8 transport not found at $V8" >&2; exit 2; }
"$HERE/extract.sh" "$V8/src/rdma_fabric.cpp" "$V8/src/rdma_runtime.hpp" "$HERE/v8_extract.hpp"
g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-function \
    -I"$V8/include" -I"$V8/src" -I"$HERE" "$HERE/d03_sim.cpp" -o "$HERE/d03_sim"
taskset -c "$CPU" "$HERE/d03_sim" "$@" > "$HERE/results/run.txt" 2>&1 || rc=$?
rc=${rc:-0}
grep -c '"ok":1' "$HERE/results/run.txt" || true
tail -n 3 "$HERE/results/run.txt"
exit $rc
