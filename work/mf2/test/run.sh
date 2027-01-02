#!/usr/bin/env bash
# Reproduce the F2 producer accounting repair evidence.
#   - fresh copies of the pinned candidate (base = negative control)
#   - the delivered patch applied to a second copy (cand)
#   - host-only C++ builds on one core under the assigned lock
# Nothing is written outside work/mf2.
set -u
WD="$(cd "$(dirname "$0")/.." && pwd)"
PIN=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/f15/candidate
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror"
cd "$WD"
export TMPDIR="$WD/scratch" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p logs scratch patch

run() { flock -x "$LOCK" taskset -c 10 "$@"; }

echo "== 1. fresh trees =="
rm -rf scratch/base scratch/cand scratch/gen_base scratch/gen_cand
cp -a "$PIN" scratch/base
cp -a "$PIN" scratch/cand
patch -p1 -d scratch/cand < patch/mf2_producer_accounting.patch > logs/patch_apply.log 2>&1
echo "patch apply rc=$? ($(grep -c '^patching file' logs/patch_apply.log) files)"

echo "== 2. maintained pinned tests, both trees =="
for t in base cand; do
  for f in test_spec_telemetry test_spec_telemetry_f10 test_step_profile; do
    run g++ $CXXFLAGS -I scratch/$t/runtime/src -o scratch/${f}_$t \
        scratch/$t/runtime/tests/$f.cpp -lpthread > logs/build_${f}_$t.log 2>&1
    b=$?
    run ./scratch/${f}_$t > logs/run_${f}_$t.log 2>&1
    echo "  $t/$f build=$b run=$? :: $(tail -1 logs/run_${f}_$t.log)"
  done
done

echo "== 3. F2 controls =="
for t in base cand; do
  python3 test/extract.py scratch/$t scratch/gen_$t > logs/extract_$t.log 2>&1
  run g++ $CXXFLAGS -I scratch/$t/runtime/src -o scratch/mf2_telemetry_$t \
      test/mf2_telemetry_controls.cpp > logs/build_mf2_telemetry_$t.log 2>&1
  b1=$?
  run ./scratch/mf2_telemetry_$t --dump logs/frames_$t.txt > logs/run_mf2_telemetry_$t.log 2>&1
  r1=$?
  run g++ $CXXFLAGS -I scratch/$t/runtime/src -I scratch/gen_$t -o scratch/mf2_step_$t \
      test/mf2_step_controls.cpp > logs/build_mf2_step_$t.log 2>&1
  b2=$?
  run ./scratch/mf2_step_$t > logs/run_mf2_step_$t.log 2>&1
  r2=$?
  echo "  $t telemetry: build=$b1 run=$r1 :: $(tail -1 logs/run_mf2_telemetry_$t.log)"
  echo "  $t step:      build=$b2 run=$r2 :: $(tail -1 logs/run_mf2_step_$t.log)"
done

echo "== 4. unchanged data control =="
if cmp -s logs/frames_base.txt logs/frames_cand.txt; then
  echo "  clean-run frames: IDENTICAL ($(wc -c < logs/frames_base.txt) bytes)"
else
  echo "  clean-run frames: DIFFER"
fi

echo "== 5. checksums =="
sha256sum patch/mf2_producer_accounting.patch test/mf2_telemetry_controls.cpp \
          test/mf2_step_controls.cpp test/extract.py PLAN.md > logs/checksums.txt
cat logs/checksums.txt
