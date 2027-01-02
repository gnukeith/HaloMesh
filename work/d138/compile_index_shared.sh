#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -I "$C/include" -I "$C/tests" -I /usr/include -c "$C/tests/test_index_shared.cpp" -o test_index_shared.o
echo "test_index_shared.cpp host compile OK"
