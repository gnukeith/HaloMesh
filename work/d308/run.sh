#!/usr/bin/env bash
# D308 additive runner: baseline D307 (29+23) and candidate D308 (44+23).
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
LOCK="$CYC/limits/0"
CORE=0
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

echo "== input manifests =="
for d in d307 d294 d289 d278 d263 d266 d272 d241 md6; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
  if [ -s "$Q/$d/supplement.sha256" ]; then
    (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
  fi
done
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)

SCRATCH="$W/scratch"
rm -rf "$SCRATCH"
mkdir -p "$SCRATCH/out" "$SCRATCH/patch" "$SCRATCH/tmp" \
         "$W/out/baseline" "$W/out/candidate"
export TMPDIR="$SCRATCH/tmp"

echo "== compose pinned f20 candidate + d263/d278/d266 =="
mkdir -p "$SCRATCH/base"
cp -a "$F20/candidate" "$SCRATCH/base/candidate"
cp "$Q/d263/d263_decision_framing.patch" "$SCRATCH/patch/"
cp "$Q/d278/patch/d278_sampling_origin.patch" "$SCRATCH/patch/"
cp "$Q/d266/d266.patch" "$SCRATCH/patch/"
cp -a "$Q/d307/src" "$SCRATCH/src"
cp -a "$Q/d307/src" "$SCRATCH/src_cand"
run patch --fuzz=0 -p1 -d "$SCRATCH/base/candidate" \
  < "$SCRATCH/patch/d263_decision_framing.patch" > "$SCRATCH/patch.log" 2>&1
run patch --fuzz=0 -p1 -d "$SCRATCH/base/candidate" \
  < "$SCRATCH/patch/d278_sampling_origin.patch" >> "$SCRATCH/patch.log" 2>&1
run patch --fuzz=0 -p1 -d "$SCRATCH/base/candidate" \
  < "$SCRATCH/patch/d266.patch" >> "$SCRATCH/patch.log" 2>&1
grep -q 'c0b843faca12b3ca72fe140f69602f438b34e037d260726262aa4f55aec16c38' \
  <(sha256sum "$SCRATCH/base/candidate/runtime/src/decision_capture.hpp")
grep -q '648483dfce174524c435d83e87d3e02c4e688746bd07e02ef8f0df21a9e4855a' \
  <(sha256sum "$SCRATCH/base/candidate/runtime/src/spec_telemetry.hpp")
echo "== apply d308 patch to candidate fixture source (fuzz=0) =="
run patch --fuzz=0 -p1 -d "$SCRATCH/src_cand" \
  < "$W/patch/d308_delivery_termination.patch" > "$SCRATCH/d308_patch.log" 2>&1
run python3 "$SCRATCH/src/extract_sources.py" | tee "$SCRATCH/extract.log"

echo "== build baseline =="
run g++ $CXXFLAGS -DD263_DELTA -pthread -I "$SCRATCH" -I "$SCRATCH/src" \
  -I "$SCRATCH/base/candidate/runtime/src" -I "$SCRATCH/base/candidate/include" \
  -I "$SCRATCH/base/candidate/transport/include" -I "$SCRATCH/out" \
  -o "$SCRATCH/harness_base" "$SCRATCH/src/harness.cpp" > "$SCRATCH/build_base.log" 2>&1
echo "== build candidate =="
run g++ $CXXFLAGS -DD263_DELTA -pthread -I "$SCRATCH" -I "$SCRATCH/src_cand" \
  -I "$SCRATCH/base/candidate/runtime/src" -I "$SCRATCH/base/candidate/include" \
  -I "$SCRATCH/base/candidate/transport/include" -I "$SCRATCH/out" \
  -o "$SCRATCH/harness_cand" "$SCRATCH/src_cand/harness.cpp" > "$SCRATCH/build_cand.log" 2>&1

echo "== run baseline (D307 unchanged) =="
mkdir -p "$SCRATCH/out_base" "$SCRATCH/out_cand"
set +e
run env D241_OUT="$SCRATCH/out_base" "$SCRATCH/harness_base" \
  > "$SCRATCH/base_stdout.txt" 2> "$SCRATCH/base_stderr.txt"
BRC=$?
echo "== run candidate (D308) =="
run env D241_OUT="$SCRATCH/out_cand" "$SCRATCH/harness_cand" \
  > "$SCRATCH/cand_stdout.txt" 2> "$SCRATCH/cand_stderr.txt"
CRC=$?
set -e
[ "$BRC" -eq 0 ] && [ "$CRC" -eq 0 ]
[ ! -s "$SCRATCH/base_stderr.txt" ] && [ ! -s "$SCRATCH/cand_stderr.txt" ] || {
  cat "$SCRATCH/base_stderr.txt" "$SCRATCH/cand_stderr.txt" >&2; exit 1; }
cp "$SCRATCH/base_stdout.txt" "$SCRATCH/out_base/stdout.txt"
cp "$SCRATCH/base_stderr.txt" "$SCRATCH/out_base/stderr.txt"
cp "$SCRATCH/cand_stdout.txt" "$SCRATCH/out_cand/stdout.txt"
cp "$SCRATCH/cand_stderr.txt" "$SCRATCH/out_cand/stderr.txt"

echo "== compare baseline/candidate/reference =="
run python3 "$W/compare_d308.py" "$SCRATCH/out_base" "$SCRATCH/out_cand" "$Q/d307" "$W/out"
cp "$SCRATCH/out_base/"{stdout.txt,stderr.txt,d307_results.jsonl,d307_summary.txt,integrated.jsonl,integrated_summary.txt} "$W/out/baseline/"
cp "$SCRATCH/out_cand/"{stdout.txt,stderr.txt,d307_results.jsonl,d307_summary.txt,integrated.jsonl,integrated_summary.txt} "$W/out/candidate/"
cp "$SCRATCH/out/inputs.sha256" "$W/out/inputs.sha256" 2>/dev/null || true
cp "$SCRATCH/patch.log" "$SCRATCH/d308_patch.log" "$SCRATCH/extract.log" "$SCRATCH/build_base.log" "$SCRATCH/build_cand.log" "$W/out/" 2>/dev/null || true
rm -rf "$SCRATCH"
echo "D308 DONE"
