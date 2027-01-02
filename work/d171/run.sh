#!/bin/sh
# d171 reproducible CPU review commands (core 0 + prescribed lock)
set -e
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
W="$ROOT/work/d171"
C=${C:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y17/candidate}
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0
cd "$W"
ulimit -c 0 -f 16384
INC="-I $C/runtime/src -I $C/runtime/include -I $C/include -I $C/transport/include -I $C -I $W/stub"
run_locked() { PYTHONDONTWRITEBYTECODE=1 TMPDIR="$W" flock -x "$LOCK" taskset -c 0 "$@"; }
run_locked g++ -std=c++20 -fsyntax-only -Wall -Wextra $INC "$C/runtime/src/dspine2.cpp"
run_locked g++ -std=c++20 -O2 -ffunction-sections -fdata-sections -Wall -Wextra $INC \
  -c "$C/runtime/src/collectives.cpp" -o collectives.o
run_locked g++ -std=c++20 -O2 -ffunction-sections -fdata-sections -Wall -Wextra $INC \
  -c test_greedy_tail.cpp -o test_greedy_tail.o
run_locked g++ -std=c++20 -O2 -pthread -Wl,--gc-sections test_greedy_tail.o collectives.o \
  -o test_greedy_tail
run_locked ./test_greedy_tail
run_locked g++ -std=c++20 -O2 -Wall -Wextra \
  -I "$C/runtime/src" -I "$C/runtime/include" -I "$C/include" -I "$C/transport/include" -I "$C" \
  bench_cpu.cpp -o bench_cpu
run_locked ./bench_cpu
