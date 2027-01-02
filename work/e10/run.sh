#!/bin/bash
# E10 reproduction: build, run the native 3-rank path with controls, run the
# independent oracle, compare every artifact byte for byte.
# Paths are the assigned scratch and the read-only cycle input locations.
set -eu
cd /workspace/HaloMesh/work/e10
ulimit -f 16384
taskset -c 4 g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra \
  -I /tmp/hm-delivery-study.CoKUaGGX/review/cycle/e09/kernels/runtime/src/hm_ml5 \
  -o e10_moe e10_moe.cpp \
  /tmp/hm-delivery-study.CoKUaGGX/review/cycle/e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp
ulimit -v 921600
taskset -c 4 ./e10_moe /workspace/HaloMesh/work/e10 --controls
taskset -c 4 python3 oracle.py /workspace/HaloMesh/work/e10
cmp native_dequant.bin oracle_dequant.bin
cmp native_route.txt oracle_route.txt
cmp native_out.bin oracle_out.bin
echo ALL_MATCH
