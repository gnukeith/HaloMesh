#!/usr/bin/env bash
# D294: compose D263+D278+D266 candidate; integrate D272 evidence + D289 logits;
# one core lock 2, synthetic CPU only, inputs read-only.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
LOCK="$CYC/limits/2"
CORE=2
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out logs
rm -rf out/* logs/*
mkdir -p out/delta out/controls out/mut logs
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== 1. manifests + f20 pin + patch composition =="
for d in d263 d266 d272 d278 d289 d241 md6; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
  if [ -s "$Q/$d/supplement.sha256" ]; then
    (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
  fi
done
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
rm -rf base patch && mkdir -p patch
cp "$Q/d263/d263_decision_framing.patch" patch/
cp "$Q/d278/patch/d278_sampling_origin.patch" patch/
cp "$Q/d266/d266.patch" patch/
mkdir -p base && cp -a "$F20/candidate" base/candidate
run patch --fuzz=0 -p1 -d base/candidate < patch/d263_decision_framing.patch > logs/patch.log 2>&1
run patch --fuzz=0 -p1 -d base/candidate < patch/d278_sampling_origin.patch >> logs/patch.log 2>&1
run patch --fuzz=0 -p1 -d base/candidate < patch/d266.patch >> logs/patch.log 2>&1
sha256sum "$F20/manifest.sha256" base/candidate/runtime/src/{decision_capture.hpp,spec_telemetry.hpp,forward.cpp,runtime_internal.hpp,prefix.cpp,spec.cpp} > out/pins.sha256
grep -q 'c0b843faca12b3ca72fe140f69602f438b34e037d260726262aa4f55aec16c38' out/pins.sha256
grep -q '648483dfce174524c435d83e87d3e02c4e688746bd07e02ef8f0df21a9e4855a' out/pins.sha256
grep -q '86f194b37fc9275ab0d7fb11b7ddb55ecd2468f26be32755d2d858e0c3f71920' out/pins.sha256
echo "  composed candidate == D263+D278+D266 exact"
run python3 src/extract_sources.py | tee logs/extract.out

echo "== 2. build + run integrated harness (real extracted patched source) =="
run g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I src -I base/candidate/runtime/src \
  -I base/candidate/include -I base/candidate/transport/include -I out \
  -o out/harness src/harness.cpp > logs/build_harness.log 2>&1
run env D241_OUT="$W/out/delta" ./out/harness > logs/harness.out 2> logs/harness.err
cat logs/harness.out
grep -q 'INTEGRATED cases=23 checks=.* failed=0' logs/harness.out
grep -q 'cpp checks=.* failed=0' logs/harness.out
[ ! -s logs/harness.err ] || { cat logs/harness.err; exit 1; }
cp out/delta/integrated.jsonl out/integrated.jsonl
cp out/delta/integrated_summary.txt out/integrated_summary.txt
run python3 src/verify_integrated.py | tee logs/verify_integrated.out
grep -q 'D294 VERIFY checks=.* failures=0' logs/verify_integrated.out

echo "== 3. preserved D263 controls + D278 smp controls on composed headers =="
run g++ $CXXFLAGS -DD263_DELTA -I src -I base/candidate/runtime/src -o out/d263_controls \
  "$Q/d263/src/controls.cpp" > logs/build_d263_controls.log 2>&1
run env D263_CTRL_TMP="$W/out/controls/ro.tmp" ./out/d263_controls "$W/out/controls" \
  > logs/d263_controls.out 2>&1
cat logs/d263_controls.out
grep -q 'D263 CONTROLS checks=139 failures=0' logs/d263_controls.out
run g++ $CXXFLAGS -I src -I base/candidate/runtime/src -o out/smp_controls src/smp_controls.cpp \
  > logs/build_smp.log 2>&1
run env ./out/smp_controls "$W/out/controls" > logs/smp.out 2>&1
cat logs/smp.out
grep -q 'SMP CONTROLS checks=.* failures=0' logs/smp.out
run python3 src/check_smp_controls.py > logs/check_smp.out 2>&1
cat logs/check_smp.out
grep -q 'failed=0' logs/check_smp.out

echo "== 4. preserved D289 full-score controls =="
mkdir -p out/d289
run g++ $CXXFLAGS -o out/d289_compare "$Q/d289/src/main.cpp" > logs/build_d289.log 2>&1
run env ./out/d289_compare "$W/out/d289" > logs/d289.out 2>&1
cat logs/d289.out
grep -q 'checks=148 failures=0 cases=36' out/d289/summary.txt

echo "== 5. preserved D272 adapter/harness controls (fake transports) =="
rm -rf out/pkg_d272 && cp -a "$Q/d272" out/pkg_d272
run python3 out/pkg_d272/extract_sources.py > logs/d272_extract.log 2>&1
run g++ $CXXFLAGS -I src -I out/pkg_d272 -I base/candidate/include \
  -I base/candidate/transport/include -I base/candidate/runtime/src \
  -o out/d272_harness out/pkg_d272/harness.cpp > logs/build_d272.log 2>&1
(cd out/pkg_d272 && run env TMPDIR="$PWD/out" "$W/out/d272_harness" > out/results.jsonl 2> out/harness.err && \
  run env TMPDIR="$PWD/out" python3 verify.py > out/verify.txt && \
  run env TMPDIR="$PWD/out" python3 mutation_check.py > out/mutation.txt)
cat out/pkg_d272/out/verify.txt out/pkg_d272/out/mutation.txt | tee logs/d272.out
grep -q 'PASS checks=286 failures=0' out/pkg_d272/out/verify.txt
grep -q 'MUTATION PASS checks=20 failures=0' out/pkg_d272/out/mutation.txt

echo "== 6. preserved D266 lifecycle base+patched =="
rm -rf out/pkg_d266 && cp -a "$Q/d266" out/pkg_d266
mkdir -p out/pkg_d266/patched/runtime/src
cp base/candidate/runtime/src/{runtime_internal.hpp,prefix.cpp,spec.cpp} out/pkg_d266/patched/runtime/src/
sed -i "s|limits/10|limits/2|; s|taskset -c 10|taskset -c 2|" out/pkg_d266/run.sh
(cd out/pkg_d266 && bash run.sh > "$W/logs/d266.out" 2>&1)
tail -6 logs/d266.out
grep -q 'VERIFY OK patched_checks=146 base_checks=124' logs/d266.out

echo "== 7. ordinary disabled config bytes base f20 vs composed =="
run g++ $CXXFLAGS -I src -I "$F20/candidate/runtime/src" -o out/ordinary_base src/ordinary.cpp \
  > logs/build_ord_base.log 2>&1
run g++ $CXXFLAGS -I src -I base/candidate/runtime/src -o out/ordinary_delta src/ordinary.cpp \
  > logs/build_ord_delta.log 2>&1
run ./out/ordinary_base > out/ordinary_base.txt
run ./out/ordinary_delta > out/ordinary_delta.txt
cmp out/ordinary_base.txt out/ordinary_delta.txt
sha256sum out/ordinary_base.txt out/ordinary_delta.txt | tee out/ordinary.sha256

echo "== 8. two-edit negative controls (guards removed -> paired case flips) =="
for spec in "NO_HISTORY:int_mid_prefix_flip" "NO_EVIDENCE:int_rank_absent_all_zero" \
            "NO_DRAW:int_missing_gpu_draw" "NO_COMMIT:int_rejected_callback"; do
  m="${spec%%:*}"; c="${spec##*:}"
  run g++ $CXXFLAGS -DD263_DELTA -DD294_MUT_${m} -pthread -I . -I src \
    -I base/candidate/runtime/src -I base/candidate/include \
    -I base/candidate/transport/include -I out -o "out/harness_mut_${m}" src/harness.cpp \
    > "logs/build_mut_${m}.log" 2>&1
  mkdir -p "out/mut/${m}"
  run env D241_OUT="$W/out/mut/${m}" "./out/harness_mut_${m}" > "logs/mut_${m}.out" 2> "logs/mut_${m}.err" || true
  run python3 -c "import json,sys; rows=[json.loads(l) for l in open('out/mut/${m}/integrated.jsonl')]; r=[x for x in rows if x['case']=='${c}'][0]; ok={'NO_HISTORY':(r['stage']=='logits' and r['sub']=='history'),'NO_EVIDENCE':(r['verdict']=='EQUAL'),'NO_DRAW':(r['verdict']=='EQUAL'),'NO_COMMIT':(r['verdict']=='EQUAL')}['${m}']; print('MUT ${m}:', '${c}', r['verdict'], r['stage'], r['sub']); sys.exit(0 if ok else 1)"
done | tee logs/mutations.out
[ "$(grep -c '^MUT ' logs/mutations.out)" = 4 ]

echo "== 9. checksums =="
sha256sum PLAN.md REPORT.md run.sh src/*.py src/*.hpp src/*.cpp \
  patch/*.patch out/harness src/logit_compare.hpp src/rank_evidence_adapter.hpp \
  out/pins.sha256 out/inputs.sha256 out/extracted_binding.json \
  out/integrated.jsonl out/integrated_summary.txt logs/verify_integrated.out \
  out/ordinary.sha256 out/d289/summary.txt out/pkg_d272/out/verify.json \
  out/pkg_d272/out/mutation.json logs/mutations.out > out/checksums.txt
echo "D294 DONE"
