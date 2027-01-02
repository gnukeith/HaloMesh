#!/usr/bin/env bash
# mf3 reproducible runner: build the generator against the pinned producer,
# emit real v1 frames, derive negative histories, verify both consumers.
# One job, assigned core, bounded files and RAM, no network, no commits.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
SRC="$CYCLE/pinned/f15/candidate/runtime/src"
LOCK="$CYCLE/limits/11"
CORE=11
cd "$ROOT" || exit 2
export TMPDIR="$ROOT/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR" build frames frames/neg
ulimit -c 0 -f 16384

run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== build generator against pinned producer"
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
run python3 tests/check.py || exit 1
echo "== ok"