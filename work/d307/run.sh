#!/usr/bin/env bash
# D307: synthetic worst-case burst/history/frame/window checks on D294 integrated path.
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
mkdir -p out logs
rm -f out/d307_results.jsonl out/d307_summary.txt out/harness out/integrated.jsonl out/integrated_summary.txt
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== manifests =="
for d in d294 d289 d278 d263 d266 d272 d241 md6; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
  if [ -s "$Q/$d/supplement.sha256" ]; then (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256); fi
done
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
echo "== build + run (single core lock 10) =="
run g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I src -I base/candidate/runtime/src \
  -I base/candidate/include -I base/candidate/transport/include -I out \
  -o out/harness src/harness.cpp > logs/build.log 2>&1
run env D241_OUT="$W/out" ./out/harness > logs/harness.out 2> logs/harness.err
cat logs/harness.out
[ ! -s logs/harness.err ] || { cat logs/harness.err; exit 1; }
grep -q 'INTEGRATED cases=23 checks=.* failed=0' logs/harness.out
grep -q 'D307 cases=.* failed=0' logs/harness.out
echo "== checksums =="
sha256sum PLAN.md REPORT.md run.sh src/*.hpp src/*.cpp src/*.py patch/*.patch out/harness \
  out/d307_results.jsonl out/d307_summary.txt out/extracted_binding.json \
  out/integrated.jsonl out/integrated_summary.txt > out/checksums.txt
echo "D307 DONE"
