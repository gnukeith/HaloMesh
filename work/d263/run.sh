#!/usr/bin/env bash
# D263 reproducible controls: baseline f20 reproduction -> delta framing/provenance.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
CAND="$F20/candidate"
LOCK="$CYC/limits/5"
CORE=5
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out logs build
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== 1. bind inputs =="
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
for d in d241 d242 d236 d253 mf8; do (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256); done
(cd "$Q/d236" && sha256sum -c --quiet supplement.sha256)
(cd "$Q/d253" && sha256sum -c --quiet supplement.sha256)
sha256sum "$Q"/{d241,d242,d236,d253,mf8}/manifest.sha256 \
  "$Q"/{d236,d253}/supplement.sha256 "$F20/manifest.sha256" > out/input_manifests.txt
run patch --dry-run --fuzz=0 -p1 -d "$CAND" < patch/d263_decision_framing.patch \
  > logs/patch_dry_run.txt 2>&1
echo "  manifests + patch dry-run OK"

echo "== 2. source extraction (f20 actual slices) =="
rm -rf out/baseline out/delta out/controls out/v5
mkdir -p out/baseline out/delta out/controls out/v5
run python3 src/extract_sources.py > logs/extract.log 2>&1
tail -1 logs/extract.log

echo "== 3. compile + run source-extracted baseline and delta harnesses =="
run g++ $CXXFLAGS -pthread -I . -I "$CAND/runtime/src" -I "$CAND/include" \
    -I "$CAND/transport/include" -I src -o build/harness_base src/harness.cpp \
    > logs/build_harness_base.log 2>&1
run g++ $CXXFLAGS -pthread -DD263_DELTA -I . -I delta/runtime/src \
    -I "$CAND/runtime/src" -I "$CAND/include" -I "$CAND/transport/include" -I src \
    -o build/harness_delta src/harness.cpp > logs/build_harness_delta.log 2>&1
run env D241_OUT="$W/out/baseline" ./build/harness_base > logs/harness_base.out 2> logs/harness_base.err
run env D241_OUT="$W/out/delta" ./build/harness_delta > logs/harness_delta.out 2> logs/harness_delta.err
cat logs/harness_base.out logs/harness_delta.out
grep -q 'failed=0' logs/harness_base.out
grep -q 'failed=0' logs/harness_delta.out
grep -q 'pure_prefill frame_dropped=YES' out/baseline/diagnostics.txt
grep -q 'pure_prefill frame_dropped=NO' out/delta/diagnostics.txt
run python3 src/verify.py | tee logs/verify.out
grep -q 'failed=0' logs/verify.out

echo "== 4. delta framing controls (max width, 64 KiB exact/refused, cancel, stop) =="
run g++ $CXXFLAGS -DD263_DELTA -I . -I delta/runtime/src -o build/controls_delta \
    src/controls.cpp > logs/build_controls.log 2>&1
run env D263_CTRL_TMP="$W/out/controls/readonly.tmp" ./build/controls_delta "$W/out/controls" \
    > logs/controls.out 2> logs/controls.err
cat logs/controls.out logs/controls.err
grep -q 'D263 CONTROLS checks=.* failures=0' logs/controls.out
run python3 src/check_controls.py | tee logs/check_controls.out | tail -1
grep -q 'failures=0' logs/check_controls.out

echo "== 5. ordinary bytes baseline == delta =="
run g++ $CXXFLAGS -I . -I "$CAND/runtime/src" -o build/ordinary_base src/ordinary.cpp \
    > logs/build_ordinary_base.log 2>&1
run g++ $CXXFLAGS -I . -I delta/runtime/src -o build/ordinary_delta src/ordinary.cpp \
    > logs/build_ordinary_delta.log 2>&1
run ./build/ordinary_base > out/ordinary_base.txt 2> logs/ordinary_base.err
run ./build/ordinary_delta > out/ordinary_delta.txt 2> logs/ordinary_delta.err
cmp out/ordinary_base.txt out/ordinary_delta.txt
sha256sum out/ordinary_base.txt out/ordinary_delta.txt > out/ordinary.sha256
cat out/ordinary.sha256

echo "== 6. D236 v5 prior consumer: refusal frame + drain + snapshot clean =="
run g++ $CXXFLAGS -I delta/runtime/src -o build/v5_fixture src/v5_fixture.cpp \
    > logs/build_v5_fixture.log 2>&1
run ./build/v5_fixture out/v5/capture out/v5/final
run python3 "$Q/d236/validate_frames_v5.py" out/v5/capture \
    --final-snapshot out/v5/final --json out/v5/report.json > out/v5/v5.txt 2>&1
grep -q 'verdict=clean' out/v5/v5.txt
grep -q 'capture_validity=valid' out/v5/v5.txt
tail -8 out/v5/v5.txt

echo "== 7. D242 host_control unchanged (f20 baseline + delta) =="
run g++ $CXXFLAGS -DD242_DELTA -I "$CAND/runtime/src" -o build/d242_ctl_f20 \
    "$Q/d242/host_control.cpp" > logs/build_d242_f20.log 2>&1
run g++ $CXXFLAGS -DD242_DELTA -I delta/runtime/src -o build/d242_ctl_delta \
    "$Q/d242/host_control.cpp" > logs/build_d242_delta.log 2>&1
run ./build/d242_ctl_f20 > out/d242_f20.txt 2>&1
run ./build/d242_ctl_delta > out/d242_delta.txt 2>&1
tail -1 out/d242_f20.txt
tail -1 out/d242_delta.txt
grep -q 'checks=7772 failures=0' out/d242_f20.txt
grep -q 'checks=7772 failures=0' out/d242_delta.txt

echo "== 8. upstream telemetry/step-profile suites on delta =="
for f in test_spec_telemetry test_spec_telemetry_f10 test_step_profile; do
  run g++ $CXXFLAGS -I delta/runtime/src -I "$CAND/runtime/src" -I "$CAND/include" \
      -o "build/${f}_delta" "$CAND/runtime/tests/$f.cpp" -lpthread \
      > "logs/build_${f}_delta.log" 2>&1
  run "./build/${f}_delta" > "logs/run_${f}_delta.log" 2>&1
  echo "  $f :: $(tail -1 logs/run_${f}_delta.log)"
done
grep -q 'checks=108440 failures=0' logs/run_test_spec_telemetry_delta.log
grep -q 'f10 checks=173 failures=0' logs/run_test_spec_telemetry_f10_delta.log
grep -q 'SUMMARY: 28 run, 0 failed' logs/run_test_step_profile_delta.log

echo "== 9. checksums =="
sha256sum PLAN.md REPORT.md run.sh patch/d263_decision_framing.patch \
  delta/runtime/src/decision_capture.hpp delta/runtime/src/spec_telemetry.hpp \
  src/extract_sources.py src/host_types.hpp src/harness.cpp src/verify.py \
  src/controls.cpp src/check_controls.py src/ordinary.cpp src/v5_fixture.cpp \
  out/extracted_binding.json out/delta/frames.jsonl out/delta/verify.json \
  out/controls/boundary_exact.jsonl out/controls/boundary_refused.jsonl \
  out/controls/refused_576.jsonl out/controls/multistep.jsonl \
  out/v5/report.json out/d242_delta.txt out/ordinary.sha256 > out/checksums.txt
cat out/checksums.txt
echo "d263 run complete"
