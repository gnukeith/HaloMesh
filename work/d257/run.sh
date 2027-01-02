#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/workspace/HaloMesh/work/d257/scratch
C20=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate
OUT=/workspace/HaloMesh/work/d257/out
python3 "$C20/runtime/tests/extract_split_kv.py" "$OUT/split_host.inc"
FLAGS="-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -I$C20/include -I$C20/runtime/include -I$C20/runtime/src -I$C20/include -I$C20/transport/include -I$OUT"
g++ $FLAGS "$C20/runtime/tests/test_split_kv.cpp" -o "$OUT/test_split_kv"
g++ $FLAGS "$C20/runtime/tests/test_split_kv_faults.cpp" -o "$OUT/test_split_kv_faults"
"$OUT/test_split_kv"
"$OUT/test_split_kv_faults"
