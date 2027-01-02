#!/bin/bash
set -euo pipefail
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c16/candidate
if python3 -B "$C/runtime/tests/test_dist_index_caller.py" "$PWD/neg4" > neg4.out 2>&1; then echo "neg4 shared: UNEXPECTED PASS"; else echo "neg4 shared: expected FAIL ($(head -1 neg4.out))"; fi
if g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I "$PWD/neg5/runtime/src" -I "$PWD/neg5/include" "$PWD/neg5/runtime/tests/test_fabric_preflight.cpp" -o neg5_preflight >/dev/null 2>&1 && ./neg5_preflight >neg5.out 2>&1; then echo "neg5 cap: UNEXPECTED PASS"; else echo "neg5 cap: expected FAIL ($(head -1 neg5.out 2>/dev/null))"; fi
