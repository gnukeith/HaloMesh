#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/workspace/HaloMesh/work/d257/scratch
CF="-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -I/workspace/HaloMesh/work/d257/mut1 -I/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate/include -I/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate/runtime/include -I/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate/runtime/src -I/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate/hip -I/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate/transport/include -I/workspace/HaloMesh/work/d257/out"
g++ $CF /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate/runtime/tests/test_split_kv.cpp -o /workspace/HaloMesh/work/d257/out/mut1_split_kv
g++ $CF /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate/runtime/tests/test_split_kv_faults.cpp -o /workspace/HaloMesh/work/d257/out/mut1_split_kv_faults
/workspace/HaloMesh/work/d257/out/mut1_split_kv
/workspace/HaloMesh/work/d257/out/mut1_split_kv_faults | tail -1
