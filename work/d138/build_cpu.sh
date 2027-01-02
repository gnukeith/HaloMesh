#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -I "$C/runtime/src" -I "$C/include" -I "$C/transport/include" -I "$C/hip" \
  "$C/runtime/tests/test_fabric_preflight.cpp" -o test_fabric_preflight
./test_fabric_preflight
