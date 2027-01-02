#!/usr/bin/env bash
# mf7: rebuild the d140 producer host (patched MF2 producer on pinned f15) into
# an mf7-private build dir. Inputs are read-only; nothing is written outside $W.
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
W="$(cd "$(dirname -- "$0")/.." && pwd)"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V=$C/compare-v1
B="$W/out/build"
rm -rf -- "$B"
mkdir -p "$B/runtime/src"
src=$B/runtime/src
cp "$C"/pinned/f15/candidate/runtime/src/{engine.cpp,forward.cpp,spec_telemetry.hpp,runtime_internal.hpp} "$src/"
patch --batch --fuzz=0 -s -d "$B" -p1 < "$V/mf2/patch/mf2_producer_accounting.patch"
python3 "$V/mf2/test/extract.py" "$B" "$B" > "$B/extracted"
if grep -q ABSENT "$B"/gen_*.inc; then echo "ABSENT extracted unit" >&2; exit 2; fi
scaffold=$V/mf2/test/mf2_step_controls.cpp
sed -n '1,65p' "$scaffold" > "$B/types.inc"
sed -n '68,103p' "$scaffold" | sed 's/hmrt::spec_telem::SpecTelemetry spec_telemetry;/FileTelemetry spec_telemetry; SeqState *slot_seq[32]{}; struct {bool dspine2=false, dfly=false;} w;/' > "$B/engine.inc"
sed -n '144,219p' "$V/mf3/gen/gen_frames.cpp" > "$B/snapshot.inc"
sed -n '2984,3016p' "$src/forward.cpp" > "$B/plan.inc"
sed -n '3576,3609p' "$src/forward.cpp" > "$B/emit.inc"
g++ -std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -I"$B" -I"$src" "$W/tests/host.cpp" -o "$B/host"
echo "built $B/host"
