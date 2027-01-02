#!/usr/bin/env bash
# D324: red legacy reproduction + joined D309-history/D308-output witnesses; lock/core 7.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
LOCK="$CYC/limits/7"
CORE=7
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"

echo "== manifests =="
for d in d309 d308 d307 d294 d289 d278 d263 d266 d272 d241 md6; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
  if [ -s "$Q/$d/supplement.sha256" ]; then
    (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
  fi
done
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
echo "  inputs/f20 manifests verified"

run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

run bash -c '
set -euo pipefail
W="$0"; Q="$1"; F20="$2"; CXXFLAGS="$3"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out logs patch
rm -rf base baseline_src out/baseline out/candidate out/d308_compare out/harness \
  out/harness_baseline out/d307_results.jsonl out/d307_summary.txt out/d309_results.jsonl \
  out/d309_summary.txt out/d324_results.jsonl out/d324_summary.txt out/integrated.jsonl \
  out/integrated_summary.txt out/extracted_*.inc out/extracted_binding.json \
  out/pins.sha256 out/inputs.sha256 out/candidate_stdout.txt out/checksums.txt \
  out/d307_pinned_results.jsonl out/compare_d308.txt out/verify*.json

echo "== compose F20+D263+D278+D266 (unchanged F20 library) =="
mkdir -p base
cp -a "$F20/candidate" base/candidate
cp "$Q/d263/d263_decision_framing.patch" patch/
cp "$Q/d278/patch/d278_sampling_origin.patch" patch/
cp "$Q/d266/d266.patch" patch/
patch --fuzz=0 -p1 -d base/candidate < patch/d263_decision_framing.patch > logs/patch.log 2>&1
patch --fuzz=0 -p1 -d base/candidate < patch/d278_sampling_origin.patch >> logs/patch.log 2>&1
patch --fuzz=0 -p1 -d base/candidate < patch/d266.patch >> logs/patch.log 2>&1
sha256sum "$F20/manifest.sha256" \
  base/candidate/runtime/src/{decision_capture.hpp,spec_telemetry.hpp,forward.cpp,runtime_internal.hpp,prefix.cpp,spec.cpp} \
  > out/pins.sha256
grep -q c0b843faca12b3ca72fe140f69602f438b34e037d260726262aa4f55aec16c38 out/pins.sha256
grep -q 648483dfce174524c435d83e87d3e02c4e688746bd07e02ef8f0df21a9e4855a out/pins.sha256
grep -q 86f194b37fc9275ab0d7fb11b7ddb55ecd2468f26be32755d2d858e0c3f71920 out/pins.sha256
python3 src/extract_sources.py | tee logs/extract.out

echo "== baseline D307 (red legacy witnesses) =="
mkdir -p baseline_src out/baseline
cp -a "$Q/d307/src/." baseline_src/
g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I baseline_src -I base/candidate/runtime/src \
  -I base/candidate/include -I base/candidate/transport/include -I out \
  -o out/harness_baseline baseline_src/harness.cpp > logs/build_baseline.log 2>&1
D241_OUT="$W/out/baseline" ./out/harness_baseline > out/baseline/stdout.txt 2> out/baseline/stderr.txt
[ ! -s out/baseline/stderr.txt ]
grep -q "INTEGRATED cases=23 checks=5950 failed=0" out/baseline/stdout.txt
grep -q "D307 cases=29 checks=13350 failed=0" out/baseline/stdout.txt
rm -f out/harness_baseline

echo "== candidate: joined D309 history + D308 output/stop/unknown + D324 =="
g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I src -I base/candidate/runtime/src \
  -I base/candidate/include -I base/candidate/transport/include -I out \
  -o out/harness src/harness.cpp > logs/build.log 2>&1
D241_OUT="$W/out" ./out/harness > out/candidate_stdout.txt 2> logs/harness.err
[ ! -s logs/harness.err ]
cat out/candidate_stdout.txt
grep -q "INTEGRATED cases=23 checks=5950 failed=0" out/candidate_stdout.txt
grep -q "D307 cases=44 checks=18623 failed=0" out/candidate_stdout.txt
grep -q "D309 cases=99 checks=18743 failed=0" out/candidate_stdout.txt
grep -q "D324 cases=.* failed=0" out/candidate_stdout.txt

mkdir -p out/candidate
cp out/candidate_stdout.txt out/candidate/stdout.txt
: > out/candidate/stderr.txt
cp out/d307_results.jsonl out/d307_summary.txt out/integrated.jsonl out/integrated_summary.txt out/candidate/
cp "$Q/d307/out/d307_results.jsonl" out/d307_pinned_results.jsonl

echo "== independent verifiers =="
python3 src/compare_d308.py out/baseline out/candidate "$Q/d307" out/d308_compare | tee out/compare_d308.txt
python3 src/verify_integrated.py | tee logs/verify_integrated.out
python3 src/verify_d309.py | tee logs/verify_d309.out
python3 src/verify_d324.py | tee logs/verify_d324.out

echo "== checksums =="
sha256sum PLAN.md run.sh src/* patch/* out/harness out/d324_results.jsonl out/d324_summary.txt \
  out/d309_results.jsonl out/d307_results.jsonl out/baseline/d307_results.jsonl \
  out/integrated.jsonl out/pins.sha256 out/inputs.sha256 out/verify_d324.json \
  out/compare_d308.txt > out/checksums.txt
if [ -f REPORT.md ]; then sha256sum REPORT.md >> out/checksums.txt; fi
rm -rf base baseline_src
echo "D324 DONE"
' "$W" "$Q" "$F20" "$CXXFLAGS"
