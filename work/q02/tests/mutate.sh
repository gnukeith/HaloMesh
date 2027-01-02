#!/bin/sh
# Q02 mutation harness: each mutant of the patched grouped.hpp must be caught
# by the source-bound test. One job, CPU 12, no network.
set -u
cd "$(dirname "$0")/.."
ulimit -f 16384
rm -rf mutants
mkdir -p mutants
status=0
run_mutant() {
  name="$1"; shift
  dir="mutants/$name"
  mkdir -p "$dir"
  cp src/patched/*.hpp src/patched/*.h "$dir"/
  "$@" "$dir/grouped.hpp"
  if ! taskset -c 12 clang++ -std=c++20 -O1 -ffp-contract=off -I "$dir" tests/q02_test.cpp \
        -o "artifacts/mut_$name" 2>"artifacts/mut_$name.build"; then
    echo "$name: BUILD FAILED (mutation removed a required symbol)"
    return
  fi
  if taskset -c 12 "./artifacts/mut_$name" quick >"artifacts/mut_$name.log" 2>&1; then
    echo "$name: SURVIVED (test passed on a broken header)"
    status=1
  else
    echo "$name: killed ($(grep -c FAIL "artifacts/mut_$name.log") failing checks, first: $(grep -m1 FAIL "artifacts/mut_$name.log" | sed 's/^ *//'))"
  fi
}

run_mutant cross_expert \
  sed -i 's/ && tiles\[head + length\].id == tiles\[head\].id//'
run_mutant past_count \
  sed -i 's/ && head + length < count//'
run_mutant head_every_tile \
  sed -i 's|return first + offset / chain \* chain;|return first + offset;|'
run_mutant length_ignores_bound \
  sed -i 's|while (length < chain \&\& head + length < count \&\& tiles\[head + length\].id == tiles\[head\].id)|while (length < chain)|'

echo "mutation status=$status"
exit $status
