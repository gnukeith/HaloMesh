#!/usr/bin/env bash
# d236 reproducible runner: one core, own lock 4, all outputs under work/d236.
set -uo pipefail
W="$(cd "$(dirname "$0")" && pwd)"; C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle; V=$C/compare-v1
LOCK="$C/limits/4"; CORE=4
cd "$W"; export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
umask 077; ulimit -c 0 -f 16384; mkdir -p out build
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
rc=0
echo "== 1 pins =="
for d in "$C/pinned/f15" "$V"/{mf8,mf6c,d194,d140,mf3,d165}; do
  (cd "$d" && sha256sum --quiet --strict -c manifest.sha256 >/dev/null 2>&1) || { echo "manifest FAILED $d"; rc=1; }
done
echo "  pins checked"
echo "== 2 build real producer hosts (mf2 v1 / mf8 v2) + d140 host =="
run bash tests/build.sh > out/build.log 2>&1 || { echo "build FAILED"; cat out/build.log; exit 2; }
run bash tests/build_d140.sh > out/build_d140.log 2>&1 || { echo "d140 build FAILED"; cat out/build_d140.log; exit 2; }
echo "  hosts built"
echo "== 3 real MF8 producer captures =="
run bash tests/gen_mf8.sh > out/gen_mf8.log 2>&1 || { echo "gen failed"; cat out/gen_mf8.log; exit 2; }
tail -1 out/gen_mf8.log
echo "== 4 v1: mf3 37-case suite with v5 reader =="
S=$W/mf3suite; rm -rf "$S"; mkdir -p "$S"/{consumer,gen,tests,frames/neg,tmp,build}
cp "$V/mf3/gen/gen_frames.cpp" "$S/gen/"; cp "$V/mf3/tests/"*.py "$S/tests/"
cp consumer/validate_frames_v5.py "$S/consumer/validate_frames_v2.py"
cp tests/v1/mf3suite_run.sh "$S/run.sh"
bash "$S/run.sh" "$C/pinned/f15/candidate/runtime/src" > out/mf3_suite.txt 2>&1
mrc=$?; tail -6 out/mf3_suite.txt; [ $mrc -eq 0 ] || { echo "MF3 SUITE FAILED rc=$mrc"; rc=1; }
echo "== 5 v1: d140 8 modes + 65 mutations, base(mf3) vs v5 =="
run python3 tests/v1/pair_repro.py "$W/out/build" "$C" > out/paired_repro.txt 2>&1
prc=$?; tail -14 out/paired_repro.txt; [ $prc -eq 0 ] || { echo "PAIR REPRO FAILED rc=$prc"; rc=1; }
echo "== 6 v1 controls: v4==v5 differential + strict rows =="
run python3 tests/v1_controls.py > out/v1_controls.txt 2>&1
c1=$?; cat out/v1_controls.txt; [ $c1 -eq 0 ] || rc=1
echo "== 7 v2 controls: mf6c EXPECTED + real MF8 + adversarial =="
run python3 tests/v2_controls.py > out/v2_controls.txt 2>&1
c2=$?; tail -20 out/v2_controls.txt; [ $c2 -eq 0 ] || rc=1
echo "== 8 patch + checksums =="
diff -u consumer/validate_frames_v4.py consumer/validate_frames_v5.py > patch/consumer_v5_delta.patch || true
sha256sum PLAN.md REPORT.md run.sh consumer/validate_frames_v4.py consumer/validate_frames_v5.py \
  patch/consumer_v5_delta.patch tests/build.sh tests/build_d140.sh tests/gen_mf8.sh \
  tests/v1_controls.py tests/v2_controls.py tests/v1/pair_repro.py tests/v1/account.py \
  out/mf3_suite.txt out/paired_repro.txt out/v1_controls.txt out/v2_controls.txt \
  out/v2ctl/summary.json out/v1ctl/summary.json > checksums.txt 2>/dev/null
echo "mf3_rc=$mrc pair_rc=$prc v1_rc=$c1 v2_rc=$c2 overall_rc=$rc"
exit $rc
