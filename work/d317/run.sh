#!/usr/bin/env bash
# D317: multi-frame ordinal join over synthetic cold 166 / warm 121 replays.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
LOCK="$CYC/limits/10"
CORE=10
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out logs patch
rm -f out/harness out/d317_results.jsonl out/d317_summary.txt \
      out/d307_results.jsonl out/d307_summary.txt out/integrated.jsonl \
      out/integrated_summary.txt out/extracted_binding.json out/checksums.txt \
      out/inputs.sha256 out/pins.sha256
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== inputs: manifests + f20 pin =="
for d in d307 d294 d289 d278 d263 d266 d272 d241 md6 d306; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
  if [ -s "$Q/$d/supplement.sha256" ]; then
    (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
  fi
done
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)

echo "== compose f20 + D263 + D278 + D266 into private base =="
rm -rf base && mkdir -p base
cp -a "$F20/candidate" base/candidate
cp "$Q/d263/d263_decision_framing.patch" patch/
cp "$Q/d278/patch/d278_sampling_origin.patch" patch/
cp "$Q/d266/d266.patch" patch/
run patch --fuzz=0 -p1 -d base/candidate < patch/d263_decision_framing.patch > logs/patch.log 2>&1
run patch --fuzz=0 -p1 -d base/candidate < patch/d278_sampling_origin.patch >> logs/patch.log 2>&1
run patch --fuzz=0 -p1 -d base/candidate < patch/d266.patch >> logs/patch.log 2>&1
sha256sum "$F20/manifest.sha256" base/candidate/runtime/src/{decision_capture.hpp,spec_telemetry.hpp,forward.cpp,runtime_internal.hpp,prefix.cpp,spec.cpp} > out/pins.sha256
grep -q 'c0b843faca12b3ca72fe140f69602f438b34e037d260726262aa4f55aec16c38' out/pins.sha256
grep -q '648483dfce174524c435d83e87d3e02c4e688746bd07e02ef8f0df21a9e4855a' out/pins.sha256
grep -q '86f194b37fc9275ab0d7fb11b7ddb55ecd2468f26be32755d2d858e0c3f71920' out/pins.sha256
run python3 src/extract_sources.py | tee logs/extract.out

echo "== build + run under lock 10 (D294 + D307 preserved + D317) =="
run g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I src -I base/candidate/runtime/src \
  -I base/candidate/include -I base/candidate/transport/include -I out \
  -o out/harness src/harness.cpp > logs/build.log 2>&1
run env D241_OUT="$W/out" ./out/harness > logs/harness.out 2> logs/harness.err
cat logs/harness.out
[ ! -s logs/harness.err ] || { cat logs/harness.err; exit 1; }
grep -q 'INTEGRATED cases=23 checks=.* failed=0' logs/harness.out
grep -q 'D307 cases=29 checks=.* failed=0' logs/harness.out
grep -q 'D317 cases=.* failed=0' logs/harness.out

echo "== two-edit join guard mutations =="
bash mutate_check.sh

echo "== checksums =="
sha256sum PLAN.md REPORT.md run.sh mutate_check.sh src/*.hpp src/*.cpp src/*.py patch/*.patch \
  out/harness out/d317_results.jsonl out/d317_summary.txt \
  out/d307_results.jsonl out/d307_summary.txt out/integrated.jsonl \
  out/integrated_summary.txt out/extracted_binding.json out/pins.sha256 \
  out/mut_results.txt > out/checksums.txt
echo "D317 DONE"
