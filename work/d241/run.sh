#!/usr/bin/env bash
# D241 reproducible runner: verify inputs, extract f19 source, compile CPU host
# harness, run tests + verifier, write checksums. Core 10 / lock 10.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V1="$CYC/compare-v1"
F19="$CYC/pinned/f19"
CAND="$F19/candidate"
LOCK="$CYC/limits/10"
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"

cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1 D241_OUT="$W/out"
ulimit -c 0 -f 16384
mkdir -p out logs
run() { flock -x "$LOCK" taskset -c 10 "$@"; }

echo "== input manifests =="
(cd "$V1/d222" && sha256sum -c --quiet manifest.sha256 && sha256sum -c --quiet extra.sha256)
(cd "$V1/md6" && sha256sum -c --quiet manifest.sha256)
(cd "$V1/mf1" && sha256sum -c --quiet manifest.sha256)
GOT_MANIFEST=$(sha256sum "$F19/manifest.sha256" | awk '{print $1}')
[ "$GOT_MANIFEST" = "555b701914b87bfbe56cd230ab68b5df6d8361975831781afefdc7e0b1736c67" ]
(cd "$F19" && sha256sum -c --quiet manifest.sha256)
echo "  d222/md6/mf1/f19 manifests OK; f19 manifest $GOT_MANIFEST"

echo "== source extraction =="
run python3 extract_sources.py

echo "== compile host harness =="
run g++ $CXXFLAGS -pthread \
    -I "$CAND/runtime/src" -I "$CAND/include" -I "$CAND/transport/include" -I . \
    -o out/harness harness.cpp > logs/build.log 2>&1

echo "== run harness =="
run /usr/bin/time -v ./out/harness > logs/harness.out 2> logs/harness.err
cat logs/harness.out

echo "== verify frames/controls =="
run python3 verify.py > logs/verify.out 2>&1
cat logs/verify.out

echo "== checksums =="
sha256sum PLAN.md REPORT.md extract_sources.py host_types.hpp harness.cpp verify.py run.sh \
    out/extracted_types.inc out/extracted_funcs.inc out/extracted_prepare.inc \
    out/extracted_note_decision.inc out/extracted_spec_emit.inc \
    out/extracted_plain_loop.inc out/extracted_init_dec_picks.inc \
    out/extracted_binding.json out/inputs.sha256 out/frames.jsonl out/expected.jsonl \
    out/diagnostics.txt out/verify.json out/harness > out/checksums.txt
cat out/checksums.txt
