#!/bin/bash
# Reproduce d137 review proof; run from work/d137. Uses assigned core 0 + limits/0.
set -u
cd "$(dirname "$0")"
L=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
LOCK=$L/limits/0
PIN=$L/pinned/q06
Q05=$L/pinned/q05
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/scratch"
mkdir -p out scratch
run() { flock -x "$LOCK" taskset -c 0 "$@"; }

run ./verify_pin.sh > out/pin_verify.log 2>&1
run python3 indep_counter.py --json out/indep_counter.json > out/indep_counter.log 2>&1
run python3 summarize.py > out/summary.txt 2>&1
run python3 order_proof.py > out/order_proof.log 2>&1
run python3 q06_counter.py --pin "$Q05" --q06 "$PIN/candidate/hip/linear.hip" \
    --scratch "$PWD/scratch" > out/author_counter.log 2>&1
echo "author_counter exit=$?" >> out/author_counter.log
run python3 probe_author.py > out/author_probe.log 2>&1
run g++ -std=c++20 -O2 -g -D_GLIBCXX_ASSERTIONS \
    -I "$PIN/candidate/hip" -I "$PIN/candidate/include" \
    sched_test.cpp -o out/sched_test > out/sched_build.log 2>&1
run ./out/sched_test > out/sched_test.log 2>&1
python3 gen_syntax.py
run clang++ -std=c++20 -fsyntax-only -Wno-unused-function -Wno-unused-variable \
    -Wno-unused-but-set-variable -I shim -I "$PIN/candidate/hip" \
    -I "$PIN/candidate/include" out/tile_syntax.cpp > out/tile_syntax.log 2>&1
echo "exit=$? (syntax)"
