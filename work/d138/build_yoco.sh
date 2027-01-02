#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -DHM_TIER1_EAGER_FUSIONS=0 -I "$C/runtime/src" -I "$C/runtime/include" -I "$C/include" -I "$C/transport/include" -I "$C/hip" \
  test_yoco_new.cpp -o test_yoco_new
./test_yoco_new
