#!/usr/bin/env bash
# mf7: run mf3's own suite (unmodified generator, negatives and check.py) against
# the repaired reader. $1 = include dir for spec_telemetry.hpp.
set -u
ROOT="$(cd "$(dirname -- "$0")" && pwd)"
SRC="$1"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
LOCK="$CYCLE/limits/4"
CORE=4
cd "$ROOT" || exit 2
export TMPDIR="$ROOT/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" build frames frames/neg
ulimit -c 0 -f 16384
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
echo "== build generator against $SRC"
run g++ -std=c++20 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off \
    -I "$SRC" gen/gen_frames.cpp -o build/gen_frames -lpthread || exit 2
echo "== generate real v1 frames"
for s in healthy_inline healthy_split delivery_refused cancelled_failed invalid_census \
         generation_overflow combined producer_loss delivery_overreport producer_loss_stream; do
    run ./build/gen_frames "$s" "frames/$s.jsonl" "frames/$s.final.json" > "frames/$s.log" 2>&1 || {
        echo "generator failed: $s"; exit 2; }
done
echo "== derive negative histories"
run python3 tests/make_negatives.py frames frames/neg || exit 2
echo "== verify"
run python3 tests/check.py
