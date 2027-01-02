#!/bin/bash
# X08 host differential. One job, assigned core 11, 800 MiB address space,
# 16 MiB file cap, no network, no HIP, no Cargo.
set -u
W="$(cd "$(dirname "$0")/.." && pwd)"
K="$W/scratch/kernels"
cd "$W/host" || exit 2
INC="-I$K/runtime/src -I$K/runtime/include -I$K/include -I$K/transport/include -I$K/hip"
g++ -std=c++20 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off $INC \
    x08_replay.cpp "$K/runtime/src/spec_leaf_fork.cpp" -o x08_replay || exit 2

echo "--- clean run ---"
( ulimit -v 819200; ulimit -f 16384; taskset -c 11 ./x08_replay ) > run.txt 2>&1
clean=$?
cat run.txt

echo "--- mutant run: sibling left visible ---"
( ulimit -v 819200; ulimit -f 16384; taskset -c 11 ./x08_replay --mutant=1 ) > run_mutant.txt 2>&1
mut=$?
cat run_mutant.txt

echo "clean_exit=$clean mutant_exit=$mut"
# The suite must pass clean and must fail when the sibling is left visible.
if [ "$clean" -eq 0 ] && [ "$mut" -ne 0 ]; then echo "VERDICT: controls discriminate"; exit 0; fi
echo "VERDICT: controls do NOT discriminate"; exit 1
