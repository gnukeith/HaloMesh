#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
W=/workspace/HaloMesh/work/d257
export TMPDIR=$W/scratch
C20=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate
OUT=$W/out
FLAGS="-std=c++20 -O1 -g -Wall -Wextra -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -I$C20/include -I$C20/runtime/include -I$C20/runtime/src -I$C20/hip -I$C20/transport/include -I$OUT -fsanitize=address,undefined -fno-omit-frame-pointer"
clang++ $FLAGS $C20/runtime/tests/test_split_kv.cpp -o $OUT/test_split_kv_asan
clang++ $FLAGS $C20/runtime/tests/test_split_kv_faults.cpp -o $OUT/test_split_kv_faults_asan
clang++ $FLAGS $W/rolling_split_test.cpp -o $OUT/rolling_split_test_asan
export ASAN_OPTIONS=detect_leaks=0:abort_on_error=1
$OUT/test_split_kv_asan
$OUT/test_split_kv_faults_asan
$OUT/rolling_split_test_asan
