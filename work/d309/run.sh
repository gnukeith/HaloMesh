#!/usr/bin/env bash
# D309: streaming original-history witness + untouched D307 suite; lock/core 1.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
LOCK="$CYC/limits/1"
CORE=1
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out logs
rm -f out/d307_results.jsonl out/d309_results.jsonl out/d309_summary.txt out/harness \
  out/integrated.jsonl out/integrated_summary.txt out/verify.json
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== manifests =="
for d in d307 d294 d289 d278 d263 d266 d272 d241 md6; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
  if [ -s "$Q/$d/supplement.sha256" ]; then (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256); fi
done
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
echo "  inputs/f20 manifests verified"

rm -rf base && mkdir -p base patch out logs
cp "$Q/d263/d263_decision_framing.patch" patch/
cp "$Q/d278/patch/d278_sampling_origin.patch" patch/
cp "$Q/d266/d266.patch" patch/
cp -a "$F20/candidate" base/candidate
run patch --fuzz=0 -p1 -d base/candidate < patch/d263_decision_framing.patch > logs/patch.log 2>&1
run patch --fuzz=0 -p1 -d base/candidate < patch/d278_sampling_origin.patch >> logs/patch.log 2>&1
run patch --fuzz=0 -p1 -d base/candidate < patch/d266.patch >> logs/patch.log 2>&1
sha256sum "$F20/manifest.sha256" base/candidate/runtime/src/{decision_capture.hpp,spec_telemetry.hpp,forward.cpp,runtime_internal.hpp,prefix.cpp,spec.cpp} > out/pins.sha256
grep -q 'c0b843faca12b3ca72fe140f69602f438b34e037d260726262aa4f55aec16c38' out/pins.sha256
grep -q '648483dfce174524c435d83e87d3e02c4e688746bd07e02ef8f0df21a9e4855a' out/pins.sha256
grep -q '86f194b37fc9275ab0d7fb11b7ddb55ecd2468f26be32755d2d858e0c3f71920' out/pins.sha256
echo "  composed candidate exact D263+D278+D266"
run python3 src/extract_sources.py | tee logs/extract.out
diff -u --label a/src/integrated.hpp --label b/src/integrated.hpp \
  "$Q/d307/src/integrated.hpp" src/integrated.hpp > patch/d309_history_adapter.patch || true
{
  for d in d307 d294 d289 d278 d263 d266 d272 d241 md6; do
    sha256sum "$Q/$d/manifest.sha256" "$Q/$d/REPORT.md"
    if [ -s "$Q/$d/supplement.sha256" ]; then sha256sum "$Q/$d/supplement.sha256"; fi
  done
  sha256sum "$F20/manifest.sha256" "$Q/d263/d263_decision_framing.patch" \
    "$Q/d278/patch/d278_sampling_origin.patch" "$Q/d266/d266.patch" \
    "$Q/d307/src/d307_tests.hpp"
} > out/inputs.sha256

echo "== build + run (lock/core 1) =="
run g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I src -I base/candidate/runtime/src \
  -I base/candidate/include -I base/candidate/transport/include -I out \
  -o out/harness src/harness.cpp > logs/build.log 2>&1
run env D241_OUT="$W/out" ./out/harness > logs/harness.out 2> logs/harness.err
cat logs/harness.out
[ ! -s logs/harness.err ] || { cat logs/harness.err; exit 1; }
grep -q 'INTEGRATED cases=23 checks=.* failed=0' logs/harness.out
grep -q 'D307 cases=.* failed=0' logs/harness.out
grep -q 'D309 cases=.* failed=0' logs/harness.out
run python3 src/verify_d309.py | tee logs/verify.out
echo "== checksums =="
sha256sum PLAN.md REPORT.md run.sh src/*.hpp src/*.cpp src/*.py patch/*.patch out/harness \
  out/d307_results.jsonl out/d307_pinned_results.jsonl out/d309_results.jsonl \
  out/d309_summary.txt out/extracted_binding.json out/integrated.jsonl \
  out/integrated_summary.txt out/verify.json out/pins.sha256 out/inputs.sha256 \
  > out/checksums.txt
echo "D309 DONE"
