#!/usr/bin/env bash
# D253: real MF8 4-step v2 capture + D236 v5 + independent tally/event/Armor.
# One job, lock/core 2, outputs only under work/d253/out, never edits inputs.
set -uo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
C="${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}"
Q="${QDIR:-$C/compare-v1}"
REVIEW="${REVIEW:-$(dirname "$C")}"
H="${HDIR:-$REVIEW/reference-v8/control-plane}"
V="${VDIR:-$REVIEW/reference-v8/kernels}"
LOCK="$C/limits/2"; CORE=2
export TMPDIR="$W/scratch" PYTHONDONTWRITEBYTECODE=1 VDIR="$V" QDIR="$Q" HDIR="$H"
ulimit -c 0 -f 16384
cd "$W"
mkdir -p build out scratch patch
rm -rf out/healthy out/combined out/healthy_v1 out/dupthrow out/controls out/d237_witness.txt \
       src/mf2tree src/mf6tree src/mf8tree build/*_inc build/host_mf2 build/host_mf8
rc=0
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"

echo "== 1. input manifests + hashes =="
for d in "$C/pinned/f15" "$Q"/{mf8,d236,d237,d194,mf1}; do
  (cd "$d" && sha256sum --quiet --strict -c manifest.sha256 >/dev/null 2>&1) ||
    { echo "  manifest FAILED $d"; rc=1; }
done
(cd "$Q/d236" && sha256sum --quiet --strict -c supplement.sha256 >/dev/null 2>&1) || rc=1
(cd "$Q/d237" && sha256sum --quiet --strict -c supplement.sha256 >/dev/null 2>&1) || rc=1
echo "  pins OK (f15 mf8 d236 d237 d194 mf1 + supplements)"
sha256sum \
  "$C/pinned/f15/manifest.sha256" "$Q/mf8/manifest.sha256" "$Q/mf8/patch/mf8_producer_repair.patch" \
  "$Q/mf8/REPORT.md" "$Q/d236/manifest.sha256" "$Q/d236/supplement.sha256" \
  "$Q/d236/validate_frames_v5.py" "$Q/d236/REPORT.md" \
  "$Q/d237/manifest.sha256" "$Q/d237/supplement.sha256" "$Q/d237/witness.cpp" \
  "$Q/d237/tool_return_binding.rs" "$Q/d194/manifest.sha256" \
  "$Q/d194/candidate/consumer/validate_frames_v4.py" "$Q/mf1/manifest.sha256" \
  "$Q/mf1/INTERFACE.md" "$Q/events.md" \
  "$H/core/src/tenancy.rs" "$H/src/wire.rs" "$H/src/http.rs" \
  "$V/runtime/src/forward.cpp" "$V/runtime/src/engine.cpp" \
  "$V/runtime/src/prefix.cpp" "$V/include/halomesh_engine.h" \
  > inputs.sha256

echo "== 2. rebuild mf2 (v1) / mf8 (v2) producer trees from pinned + patches =="
cp -a "$C/pinned/f15/candidate" src/mf2tree
patch --batch --fuzz=0 -s -p1 -d src/mf2tree < "$Q/mf2/patch/mf2_producer_accounting.patch" || rc=1
cp -a src/mf2tree src/mf6tree
patch --batch --fuzz=0 -s -p1 -d src/mf6tree < "$Q/mf6c/patch/mf6_producer_observation.patch" || rc=1
cp -a src/mf6tree src/mf8tree
patch --batch --fuzz=0 -s -p1 -d src/mf8tree < "$Q/mf8/patch/mf8_producer_repair.patch" || rc=1
for t in mf2 mf8; do
  run python3 "$Q/d165/extract.py" "src/${t}tree" "build/${t}_inc" > "build/extract_$t.log" 2>&1 || rc=1
  run g++ $CXXFLAGS -I "src/${t}tree/runtime/src" -I "build/${t}_inc" \
      -o "build/host_$t" src/host_combined.cpp > "build/build_$t.log" 2>&1 || rc=1
done
diff -u "$Q/d165/host.cpp" src/host_combined.cpp > patch/combined_mode.patch || true
echo "  mf2/mf8 host_combined built (patch lines: $(wc -l < patch/combined_mode.patch))"

echo "== 3. real MF8 fixtures: healthy, combined (AU+fail+cancel+unknown+recover), dup; mf2 v1 =="
for d in healthy combined healthy_v1 dupthrow; do mkdir -p "out/$d"; done
run build/host_mf8 d253_healthy -1 out/healthy > out/healthy/host.json 2> out/healthy/stderr.log || rc=1
# step1 prefill+decode 9 appends; step2 append fault at global append #10 -> AU=1; callback fault #13 -> unknown=1 in step3 cancel
run env APPEND_FAULT=10 build/host_mf8 d253_combined 13 out/combined > out/combined/host.json 2> out/combined/stderr.log || rc=1
run build/host_mf2 d253_healthy -1 out/healthy_v1 > out/healthy_v1/host.json 2> out/healthy_v1/stderr.log || rc=1
run build/host_mf8 dup_slot_throw 6 out/dupthrow > out/dupthrow/host.json 2> out/dupthrow/stderr.log || true
python3 events.py out/healthy/host.json out/healthy/tape.jsonl > out/healthy/tape.log
python3 events.py out/combined/host.json out/combined/tape.jsonl > out/combined/tape.log
cat out/healthy/tape.log out/combined/tape.log

echo "== 4. integration reports (D236 v5 + tally + events + Armor) =="
python3 integrate.py --frames out/healthy/capture --snapshot out/healthy/final \
    --host out/healthy/host.json --tape out/healthy/tape.jsonl \
    --v5 "$Q/d236/validate_frames_v5.py" --h "$H" --v "$V" --out out/healthy/report.json || rc=1
python3 integrate.py --frames out/combined/capture --snapshot out/combined/final \
    --host out/combined/host.json --tape out/combined/tape.jsonl \
    --v5 "$Q/d236/validate_frames_v5.py" --h "$H" --v "$V" --out out/combined/report.json || rc=1

echo "== 5. controls (missing fields, v1 differential, interruption, duplicate, reorder, malformed, truncated) =="
python3 controls.py --v5 "$Q/d236/validate_frames_v5.py" \
    --v4 "$Q/d194/candidate/consumer/validate_frames_v4.py" --h "$H" --work out || rc=1

echo "== 6. retained D237 witness (Armor allow/deny + delivery binding) =="
run g++ $CXXFLAGS "$Q/d237/witness.cpp" -o scratch/d237_witness > build/d237.log 2>&1 || { echo "  d237 build FAILED"; rc=1; }
run scratch/d237_witness > out/d237_witness.txt 2>&1 || { echo "  d237 run FAILED"; rc=1; }
tail -3 out/d237_witness.txt
grep -q 'denied_tool_no_execution.*executions=0' out/d237_witness.txt &&
grep -q 'live_attach_control.*task_success=1' out/d237_witness.txt || { echo "  d237 key PASS missing"; rc=1; }

echo "== 7. checksums =="
sha256sum PLAN.md REPORT.md run.sh armor.py events.py integrate.py controls.py \
  src/host_combined.cpp patch/combined_mode.patch inputs.sha256 \
  out/healthy/report.json out/combined/report.json out/controls/summary.json \
  out/d237_witness.txt > checksums.txt 2>/dev/null || true
echo "overall rc=$rc"
exit "$rc"
