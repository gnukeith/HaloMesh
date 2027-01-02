#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/workspace/HaloMesh/work/d257/scratch
C20=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate
OUT=/workspace/HaloMesh/work/d257/out
FLAGS="-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -I$C20/include -I$C20/runtime/include -I$C20/runtime/src -I$C20/hip -I$C20/transport/include -I$OUT"
g++ $FLAGS work/d257/rolling_split_test.cpp -o "$OUT/rolling_split_test"
"$OUT/rolling_split_test"
