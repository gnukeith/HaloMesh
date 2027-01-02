#!/bin/sh
# d195 reproducible CPU differential (core 2 lock, one job, no network/devices).
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
C18=$CYCLE/pinned/c18/candidate
LOCK=$CYCLE/limits/2
cd "$ROOT"
export TMPDIR="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384 -v 665600

mkdir -p scratch extracted
trap 'rm -rf "$ROOT/scratch/base" "$ROOT/scratch/composed" "$ROOT/scratch/c18tests"' EXIT
rm -rf scratch/base scratch/composed scratch/c18tests
cp -a "$C18" scratch/base
cp -a "$C18" scratch/composed
(cd scratch/composed && patch -p1 -s < "$ROOT/patch/layer20_decouple_c18.patch")
python3 -B extract.py

flock -x "$LOCK" taskset -c 2 g++ -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    -o d195_harness d195_harness.cpp
flock -x "$LOCK" taskset -c 2 ./d195_harness > results.txt

# Extra: C18's own host tests against the composed tree (still green).
mkdir -p scratch/c18tests
: > results_c18tests.txt
python3 -B scratch/composed/runtime/tests/extract_split_kv.py scratch/c18tests/split_host.inc
for t in test_split_kv test_split_kv_faults; do
    flock -x "$LOCK" taskset -c 2 g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off \
        -I scratch/composed/include -I scratch/composed/runtime/include \
        -I scratch/composed/transport/include -I scratch/composed/runtime/src \
        -I scratch/composed/runtime/tests -I scratch/c18tests \
        -o scratch/c18tests/$t scratch/composed/runtime/tests/$t.cpp
    flock -x "$LOCK" taskset -c 2 scratch/c18tests/$t >> results_c18tests.txt 2>&1
done
tail -n 3 results.txt
