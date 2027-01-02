#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -DNDEBUG -fno-fast-math -ffp-contract=off \
  -DHM_TIER1_EAGER_FUSIONS=0 -I "$C/runtime/src" -I "$C/runtime/include" -I "$C/include" -I "$C/transport/include" -I "$C/hip" \
  yoco_prop.cpp -o yoco_prop_asan
./yoco_prop_asan
