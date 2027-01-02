#!/usr/bin/env bash
# D278: reproduce D263 sampled blockers on F20+D263 baseline, then prove D278 delta.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
QDIR="$W/out/d263_orig_run"
LOCK="$CYC/limits/2"
CORE=2
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out logs build
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== 1. bind inputs + reconstruct F20+D263 base + patches =="
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
for d in d241 d242 d263 d253 d272; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
(cd "$Q/d263" && sha256sum -c --quiet supplement.sha256)
(cd "$Q/d253" && sha256sum -c --quiet supplement.sha256)
[ ! -s "$Q/d272/supplement.sha256" ] || (cd "$Q/d272" && sha256sum -c --quiet supplement.sha256)
sha256sum "$Q"/{d241,d242,d263,d253,d272}/manifest.sha256 \
  "$Q"/{d263,d253}/supplement.sha256 "$Q/d272/supplement.sha256" \
  "$Q/d263/d263_decision_framing.patch" "$F20/manifest.sha256" \
  patch/d263_decision_framing.patch patch/d278_sampling_origin.patch > out/input_manifests.txt
rm -rf base && mkdir -p base && cp -a "$F20/candidate" base/candidate
run patch --fuzz=0 -p1 -d base/candidate < patch/d263_decision_framing.patch > logs/patch_d263.log 2>&1
run patch --dry-run --fuzz=0 -p1 -d base/candidate < patch/d278_sampling_origin.patch > logs/patch_dry_run.txt 2>&1
rm -rf out/applytest && cp -a base/candidate out/applytest
run patch --fuzz=0 -p1 -d out/applytest < patch/d278_sampling_origin.patch >> logs/patch_dry_run.txt 2>&1
cmp out/applytest/runtime/src/decision_capture.hpp delta/runtime/src/decision_capture.hpp
cmp out/applytest/runtime/src/forward.cpp delta/runtime/src/forward.cpp
rm -rf out/applytest
echo "  manifests + D278 patch apply exact OK"

echo "== 2. baseline D263 reproduction (F20+D263, actual extracted source) =="
rm -rf "$QDIR" out/baseline && mkdir -p out/baseline
cp -a "$Q/d263" "$QDIR"
mkdir -p "$QDIR/patch" "$QDIR/delta/runtime/src"
cp "$QDIR/d263_decision_framing.patch" "$QDIR/patch/"
cp base/candidate/runtime/src/decision_capture.hpp base/candidate/runtime/src/spec_telemetry.hpp \
   "$QDIR/delta/runtime/src/"
sed -i "s|LOCK=\"\$CYC/limits/5\"|LOCK=\"\$CYC/limits/2\"|; s|^CORE=5|CORE=2|" "$QDIR/run.sh"
(cd "$QDIR" && bash run.sh > "$W/logs/d263_orig_run.log" 2>&1)
grep -q 'verify checks=10192 failed=0 blockers=6' "$QDIR/logs/verify.out"
grep -q 'BLOCKER sampled_placeholder' "$QDIR/logs/verify.out"
grep -q 'BLOCKER mixed_sampling' "$QDIR/logs/verify.out"
grep -q 'BLOCKER sampled_rows' "$QDIR/logs/verify.out"
cp "$QDIR/out/baseline/frames.jsonl" out/baseline/frames.jsonl
cp "$QDIR/out/baseline/expected.jsonl" out/baseline/expected.jsonl
cp "$QDIR/out/baseline/diagnostics.txt" out/baseline/diagnostics.txt
cp "$QDIR/logs/verify.out" logs/d263_baseline_verify.out
rm -rf "$QDIR"
echo "  baseline D263 verify 10192/0 blockers=6 (sampled blockers present)"

echo "== 3. source extraction (actual delta forward/spec/collectives) =="
rm -rf out/delta out/fixture out/controls out/v5
mkdir -p out/delta out/fixture out/controls out/v5
run python3 src/extract_sources.py > logs/extract.log 2>&1
tail -1 logs/extract.log

echo "== 4. compile + run delta source-extracted harness + independent verify =="
run g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I delta/runtime/src \
  -I base/candidate/runtime/src -I base/candidate/include \
  -I base/candidate/transport/include -I src -o build/harness_delta src/harness.cpp \
  > logs/build_harness_delta.log 2>&1
run env D241_OUT="$W/out/delta" ./build/harness_delta > logs/harness_delta.out 2> logs/harness_delta.err
cat logs/harness_delta.out
grep -q 'cpp checks=.* failed=0' logs/harness_delta.out
run python3 src/verify.py | tee logs/verify.out
grep -q 'failed=0' logs/verify.out
run python3 src/make_fixture.py | tee logs/fixture.out

echo "== 5. D278 smp framing/disabled controls (max 1137, exact 64 KiB) =="
run g++ $CXXFLAGS -I delta/runtime/src -o build/smp_controls src/smp_controls.cpp \
  > logs/build_smp_controls.log 2>&1
run env ./build/smp_controls "$W/out/controls" > logs/smp_controls.out 2>&1
cat logs/smp_controls.out
grep -q 'SMP CONTROLS checks=.* failures=0' logs/smp_controls.out
run python3 src/check_smp_controls.py | tee logs/check_smp_controls.out
grep -q 'failed=0' logs/check_smp_controls.out

echo "== 6. preserved D263 controls/fixture checks on D278 headers =="
rm -rf out/d263_compat && mkdir -p out/d263_compat/src out/d263_compat/out/controls
cp "$Q/d263/src/check_controls.py" out/d263_compat/src/check_controls.py
run g++ $CXXFLAGS -DD263_DELTA -I . -I delta/runtime/src -o build/d263_controls_delta \
  "$Q/d263/src/controls.cpp" > logs/build_d263_controls.log 2>&1
run env D263_CTRL_TMP="$W/out/controls/readonly.tmp" ./build/d263_controls_delta \
  "$W/out/d263_compat/out/controls" > logs/d263_controls_delta.out 2>&1
cat logs/d263_controls_delta.out
grep -q 'D263 CONTROLS checks=139 failures=0' logs/d263_controls_delta.out
run python3 out/d263_compat/src/check_controls.py | tee logs/check_controls_delta.out
grep -q 'D263 FIXTURE CHECKS checks=26 failures=0' logs/check_controls_delta.out

echo "== 7. ordinary bytes baseline vs delta (must be identical) =="
run g++ $CXXFLAGS -I . -I base/candidate/runtime/src -o build/ordinary_base src/ordinary.cpp \
  > logs/build_ordinary_base.log 2>&1
run g++ $CXXFLAGS -I . -I delta/runtime/src -o build/ordinary_delta src/ordinary.cpp \
  > logs/build_ordinary_delta.log 2>&1
run ./build/ordinary_base > out/ordinary_base.txt 2> logs/ordinary_base.err
run ./build/ordinary_delta > out/ordinary_delta.txt 2> logs/ordinary_delta.err
cmp out/ordinary_base.txt out/ordinary_delta.txt
sha256sum out/ordinary_base.txt out/ordinary_delta.txt > out/ordinary.sha256
cat out/ordinary.sha256

echo "== 8. prior consumers on delta headers =="
run g++ $CXXFLAGS -DD242_DELTA -I delta/runtime/src -o build/d242_ctl_delta \
  "$Q/d242/host_control.cpp" > logs/build_d242.log 2>&1
run ./build/d242_ctl_delta > out/d242_delta.txt 2>&1
tail -1 out/d242_delta.txt
grep -q 'checks=7772 failures=0' out/d242_delta.txt
for f in test_spec_telemetry test_spec_telemetry_f10 test_step_profile; do
  run g++ $CXXFLAGS -I delta/runtime/src -I base/candidate/runtime/src \
      -I base/candidate/include -o "build/${f}_delta" \
      "base/candidate/runtime/tests/$f.cpp" -lpthread > "logs/build_${f}.log" 2>&1
  run "./build/${f}_delta" > "logs/run_${f}.log" 2>&1
  echo "  $f :: $(tail -1 logs/run_${f}.log)"
done
grep -q 'checks=108440 failures=0' logs/run_test_spec_telemetry.log
grep -q 'f10 checks=173 failures=0' logs/run_test_spec_telemetry_f10.log
grep -q 'SUMMARY: 28 run, 0 failed' logs/run_test_step_profile.log
run g++ $CXXFLAGS -I delta/runtime/src -o build/v5_fixture src/v5_fixture.cpp \
  > logs/build_v5.log 2>&1
run ./build/v5_fixture out/v5/capture out/v5/final
run python3 "$Q/d236/validate_frames_v5.py" out/v5/capture \
  --final-snapshot out/v5/final --json out/v5/report.json > out/v5/v5.txt 2>&1
grep -q 'verdict=clean' out/v5/v5.txt
grep -q 'capture_validity=valid' out/v5/v5.txt
rm -rf out/d272 && mkdir -p out/d272
cp -a "$Q/d272" out/d272/pkg
run python3 out/d272/pkg/extract_sources.py > logs/d272_extract.log 2>&1
run g++ $CXXFLAGS -I delta/runtime/src -I out/d272/pkg \
  -I base/candidate/include -I base/candidate/transport/include \
  -I base/candidate/runtime/src -o build/d272_harness out/d272/pkg/harness.cpp \
  > logs/build_d272.log 2>&1
(cd out/d272/pkg && flock -x "$LOCK" taskset -c "$CORE" env TMPDIR="$PWD/out" \
  "$W/build/d272_harness" > out/results.jsonl 2> out/harness.err && \
  flock -x "$LOCK" taskset -c "$CORE" env TMPDIR="$PWD/out" python3 verify.py > out/verify.txt && \
  flock -x "$LOCK" taskset -c "$CORE" env TMPDIR="$PWD/out" python3 mutation_check.py > out/mutation.txt)
cat out/d272/pkg/out/verify.txt out/d272/pkg/out/mutation.txt | tee logs/d272_prior.txt
grep -q 'PASS checks=286 failures=0' out/d272/pkg/out/verify.txt
grep -q 'MUTATION PASS checks=20 failures=0' out/d272/pkg/out/mutation.txt

echo "== 9. fixture manifest + checksums =="
cp src/FIXTURE_README.md out/fixture/README.md
(cd out/fixture && sha256sum rows.jsonl frames.jsonl README.md > manifest.sha256)
sha256sum PLAN.md REPORT.md run.sh patch/d278_sampling_origin.patch \
  delta/runtime/src/decision_capture.hpp delta/runtime/src/forward.cpp \
  src/extract_sources.py src/host_types.hpp src/harness.cpp src/verify.py \
  src/make_fixture.py src/smp_controls.cpp src/check_smp_controls.py \
  src/ordinary.cpp src/v5_fixture.cpp src/FIXTURE_README.md \
  out/extracted_binding.json out/delta/verify.json \
  out/fixture/rows.jsonl out/fixture/frames.jsonl out/fixture/manifest.sha256 \
  out/ordinary.sha256 out/d242_delta.txt out/v5/report.json out/d272/pkg/out/verify.json \
  out/d272/pkg/out/mutation.json > out/checksums.txt
cat out/checksums.txt
rm -rf base
echo "d278 run complete"
