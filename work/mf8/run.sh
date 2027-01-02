#!/usr/bin/env bash
# mf8 — MF6 producer delta repair. Repeatable end to end from the pinned inputs.
#   mf2tree = pinned/f15/candidate + mf2 producer patch        (negative control)
#   mf6tree = mf2tree + mf6c producer observation patch        (failing old repro)
#   mf8tree = mf6tree + patch/mf8_producer_repair.patch        (this delta)
# One core, one job, under the assigned lock. Nothing outside work/mf8 is written.
set -uo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V="$C/compare-v1"
LOCK="$C/limits/10"
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror"
cd "$W"
export TMPDIR="$W/scratch" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p build logs out scratch src
run() { flock -x "$LOCK" taskset -c 10 "$@"; }
rc=0

echo "== 1. input manifests (read-only) =="
for d in "$C/pinned/f15" "$V"/{a110,mf2,mf3,mf6c,d140,d165}; do
  (cd "$d" && sha256sum --quiet --strict -c manifest.sha256 >/dev/null 2>&1) &&
    echo "  $(basename "$d") manifest OK" || { echo "  $(basename "$d") manifest FAILED"; rc=1; }
done

echo "== 2. reconstruct the pins and apply this delta =="
rm -rf src/mf2tree src/mf6tree src/mf8tree
cp -a "$C/pinned/f15/candidate" src/mf2tree
patch --batch --fuzz=0 -s -p1 -d src/mf2tree < "$V/mf2/patch/mf2_producer_accounting.patch" || rc=1
cp -a src/mf2tree src/mf6tree
patch --batch --fuzz=0 -s -p1 -d src/mf6tree < "$V/mf6c/patch/mf6_producer_observation.patch" || rc=1
cp -a src/mf6tree src/mf8tree
patch --batch --fuzz=0 -s -p1 -d src/mf8tree < patch/mf8_producer_repair.patch || rc=1
echo "  mf2/mf6/mf8 trees rebuilt (fuzz=0)"

echo "== 3. extract + build the three hosts (d165 extract.py + host.cpp, unchanged) =="
for t in mf2 mf6 mf8; do
  python3 "$V/d165/extract.py" "src/"$t"tree" "build/"$t"_inc" > "logs/extract_$t.log" 2>&1 || { echo "  extract $t FAILED"; rc=1; }
  run g++ $CXXFLAGS -I "src/"$t"tree/runtime/src" -I "build/"$t"_inc" -o "build/host_$t" "$V/d165/host.cpp" \
      > "logs/build_$t.log" 2>&1 || { echo "  build $t FAILED"; rc=1; }
  echo "  host_$t built"
done

echo "== 4. prior suites and clean-run v1 identity =="
for t in mf2tree mf6tree mf8tree; do
  python3 "$V/mf2/test/extract.py" "src/$t" "scratch/gen_$t" > "logs/extract2_$t.log" 2>&1
  run g++ $CXXFLAGS -I "src/$t/runtime/src" -o "scratch/mf2_telemetry_$t" \
      "$V/mf2/test/mf2_telemetry_controls.cpp" > "logs/build_mf2_telemetry_$t.log" 2>&1
  run "./scratch/mf2_telemetry_$t" --dump "logs/frames_$t.txt" > "logs/run_mf2_telemetry_$t.log" 2>&1
  echo "  $t mf2_telemetry_controls :: $(tail -1 logs/run_mf2_telemetry_$t.log)"
  run g++ $CXXFLAGS -I "src/$t/runtime/src" -I "scratch/gen_$t" -o "scratch/mf2_step_$t" \
      "$V/mf2/test/mf2_step_controls.cpp" > "logs/build_mf2_step_$t.log" 2>&1
  run "./scratch/mf2_step_$t" > "logs/run_mf2_step_$t.log" 2>&1
  echo "  $t mf2_step_controls     :: $(tail -1 logs/run_mf2_step_$t.log)"
done
for t in mf6tree mf8tree; do
  if cmp -s logs/frames_mf2tree.txt "logs/frames_$t.txt"; then
    echo "  clean-run frames mf2 vs $t: IDENTICAL ($(wc -c < logs/frames_mf2tree.txt) bytes)"
  else echo "  clean-run frames mf2 vs $t: DIFFER"; rc=1; fi
done

echo "== 5. upstream telemetry unit tests on the repaired tree =="
for f in test_spec_telemetry test_spec_telemetry_f10 test_step_profile; do
  run g++ $CXXFLAGS -I src/mf8tree/runtime/src -o "scratch/"$f"_mf8" \
      "src/mf8tree/runtime/tests/$f.cpp" -lpthread > "logs/build_"$f"_mf8.log" 2>&1 || { echo "  $f build FAILED"; rc=1; continue; }
  run "./scratch/"$f"_mf8" > "logs/run_"$f"_mf8.log" 2>&1 || rc=1
  echo "  $f :: $(tail -1 logs/run_"$f"_mf8.log)"
done

echo "== 6. D165 matrix (42 cases x 3 trees) with the unchanged d165 oracle =="
bash test/mf8_matrix.sh || rc=1

echo "== 7. corrected vs failing old repro =="
python3 test/mf8_summary.py > logs/mf8_summary.log || rc=1
tail -3 logs/mf8_summary.log

echo "== 8. producer-side fixture through the hm_engine_step_batch status boundary =="
for t in mf2 mf6 mf8; do
  python3 test/mf8_fixture.py "$t" > "logs/fixture_$t.log"; f=$?
  echo "  $(head -1 logs/fixture_$t.log) rc=$f"
  [ "$t" = "mf8" ] && [ $f -ne 0 ] && rc=1
done

echo "== 9. D165 pinpoint mutations (definitions and oracle unchanged) =="
for t in mf6 mf8; do
  python3 test/mf8_mutations.py "$t" > "logs/mutations_$t.log"; m=$?
  echo "  mutations $t rc=$m :: $(tail -1 logs/mutations_$t.log)"
  [ $m -ne 0 ] && rc=1
done

echo "== 10. producer overhead (5 reps, core 10) =="
: > logs/bench.jsonl
for rep in 1 2 3 4 5; do
  for tree in mf2 mf6 mf8; do
    run "build/host_$tree" bench -1 out 2>/dev/null \
      | sed "s/^/{\"tree\":\"$tree\",\"rep\":$rep,\"raw\":/; s/$/}/" >> logs/bench.jsonl
  done
done
python3 test/mf8_bench.py > logs/bench_summary.txt || rc=1
cat logs/bench_summary.txt

echo "== 11. checksums =="
sha256sum PLAN.md REPORT.md run.sh patch/mf8_producer_repair.patch \
          test/mf8_matrix.sh test/mf8_summary.py test/mf8_fixture.py \
          test/mf8_mutations.py test/mf8_bench.py > checksums.txt
cat checksums.txt
echo "overall rc=$rc"
exit "$rc"
