#!/usr/bin/env bash
# D222 reproducible runner: rebuild f15+mf2+mf6 base, apply delta, host fixture,
# maintained telemetry suite, source binder, checksums. Core 0 / lock 0.
set -euo pipefail
W="$(cd "$(dirname "$0")/.." && pwd)"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V="$C/compare-v1"
LOCK="$C/limits/0"
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/build" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out build logs
run() { flock -x "$LOCK" taskset -c 0 "$@"; }

echo "== inputs =="
(cd "$C/pinned/f15" && sha256sum --quiet --strict -c manifest.sha256) && echo "  f15 manifest OK"

echo "== rebuild producer base + delta =="
rm -rf build/base build/prod
cp -a "$C/pinned/f15/candidate" build/base
patch --batch --fuzz=0 -s -p1 -d build/base < "$V/mf2/patch/mf2_producer_accounting.patch"
patch --batch --fuzz=0 -s -p1 -d build/base < "$V/mf6c/patch/mf6_producer_observation.patch"
cp -a build/base build/prod
patch --batch --fuzz=0 -s -p1 -d build/prod < capture_delta.patch
echo "  base+delta patched (delta applies on f15+mf2+mf6)"

echo "== build + run fixture =="
run g++ $CXXFLAGS -I build/prod/runtime/src -o build/fixture src/d222_fixture.cpp > logs/build_fixture.log 2>&1
run ./build/fixture | tee logs/fixture.log

echo "== maintained telemetry suite on delta tree =="
run g++ $CXXFLAGS -I build/prod/runtime/src -o build/test_spec_telemetry \
    build/prod/runtime/tests/test_spec_telemetry.cpp -lpthread > logs/build_telemetry.log 2>&1
run ./build/test_spec_telemetry | tee logs/test_spec_telemetry.log | tail -1

echo "== source binding =="
run python3 test/bind_sources.py

echo "== verify JSON + checksums =="
python3 - <<'PY'
import json
for i,l in enumerate(open('out/frames_cold_delta.jsonl')):
    d=json.loads(l); assert d['schema']=='halomesh.spec_telemetry.v2' and len(d['decisions'])==1
for l in open('out/frames_cold_stock.jsonl'):
    assert json.loads(l)['schema']=='halomesh.spec_telemetry.v1'
r=json.load(open('out/result.json')); assert r['failed']==0
print("  frames JSON valid; result failed=0")
PY
sha256sum capture_delta.patch src/decision_capture.hpp src/d222_fixture.cpp test/bind_sources.py test/run.sh \
    PLAN.md REPORT.md out/result.json out/binding.json out/frames_cold_stock.jsonl out/frames_cold_delta.jsonl \
    > out/checksums.txt
cat out/checksums.txt
