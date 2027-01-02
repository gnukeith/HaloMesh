#!/usr/bin/env bash
# D332: baseline D324 red residual pins + corrected joined stream-identity matrix; lock/core 7.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYC/compare-v1"
F20="$CYC/pinned/f20"
LOCK="$CYC/limits/7"
CORE=7
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"

echo "== inputs: manifests + f20 pin =="
for d in d324 d317 d308 d309 d307 d278 d266 d263; do
  (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
  if [ -s "$Q/$d/supplement.sha256" ]; then
    (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
  fi
done
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
echo "  all manifests/f20 verified"

run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

run bash -c '
set -euo pipefail
W="$0"; Q="$1"; F20="$2"; CXXFLAGS="$3"
cd "$W"
export TMPDIR="$W/scratch" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
rm -rf out base scratch
mkdir -p out out/baseline out/baseline_d324 out/candidate out/d308_compare logs scratch patch
rm -f out/*.jsonl out/*.txt out/*.json out/pins.sha256 out/inputs.sha256 \
      out/checksums.txt out/d307_pinned_results.jsonl logs/*.log logs/*.out logs/*.err \
      out/extracted_*.inc out/extracted_binding.json

echo "== compose F20+D263+D278+D266 (unchanged F20 library into private scratch) =="
mkdir -p base scratch/tmp scratch/patchcheck/src
cp -a "$F20/candidate" base/candidate
cp "$Q/d263/d263_decision_framing.patch" scratch/patchcheck/
cp "$Q/d278/patch/d278_sampling_origin.patch" scratch/patchcheck/
cp "$Q/d266/d266.patch" scratch/patchcheck/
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

echo "== verify D332 patch applies fuzz=0 to fresh D324 source =="
cp -a "$Q/d324/src/." scratch/patchcheck/src/
patch --fuzz=0 -p1 -d scratch/patchcheck/src < patch/d332_stream_identity.patch > logs/patchcheck.log 2>&1
for f in integrated.hpp d307_tests.hpp d309_tests.hpp d324_tests.hpp \
         d332_tests.hpp harness.cpp verify_d324.py verify_d332.py; do
  cmp -s "scratch/patchcheck/src/$f" "src/$f"
done
echo "  patch applies fuzz=0 and reproduces src/ byte-for-byte"

echo "== baseline: D324 residual red (unchanged Q/d324/src) =="
g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I "$Q/d324/src" \
  -I base/candidate/runtime/src -I base/candidate/include \
  -I base/candidate/transport/include -I out \
  -o out/harness_baseline_d324 "$Q/d324/src/harness.cpp" > logs/build_baseline_d324.log 2>&1
D241_OUT="$W/out/baseline_d324" ./out/harness_baseline_d324 \
  > out/baseline_d324/stdout.txt 2> out/baseline_d324/stderr.txt
[ ! -s out/baseline_d324/stderr.txt ]
python3 - "$W/out/baseline_d324/d324_results.jsonl" <<"PY"
import json, sys
rows = {r["case"]: r for r in map(json.loads, open(sys.argv[1]))}
for name in ("residual_slot_id_swap","residual_duplicate_slot_id",
             "residual_nonempty_rows_empty_slots","residual_json_ordinal_fields_ignored"):
    r = rows[name]
    assert (r["verdict"],r["stage"],r["sub"]) == ("EQUAL","none","-"), (name, r)
print("  baseline d324 residual red pins: 4/4 EQUAL reproduced")
PY
echo "== baseline: D307 red matrix (unchanged Q/d307/src) =="
g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I "$Q/d307/src" \
  -I base/candidate/runtime/src -I base/candidate/include \
  -I base/candidate/transport/include -I out \
  -o out/harness_baseline "$Q/d307/src/harness.cpp" > logs/build_baseline.log 2>&1
D241_OUT="$W/out/baseline" ./out/harness_baseline > out/baseline/stdout.txt 2> out/baseline/stderr.txt
[ ! -s out/baseline/stderr.txt ]
grep -q "INTEGRATED cases=23 checks=5950 failed=0" out/baseline/stdout.txt
grep -q "D307 cases=29 checks=13350 failed=0" out/baseline/stdout.txt

echo "== candidate: D332 stream-identity correction =="
g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I src \
  -I base/candidate/runtime/src -I base/candidate/include \
  -I base/candidate/transport/include -I out \
  -o out/harness src/harness.cpp > logs/build.log 2>&1
D241_OUT="$W/out" ./out/harness > out/candidate_stdout.txt 2> logs/harness.err
[ ! -s logs/harness.err ]
cat out/candidate_stdout.txt
grep -q "INTEGRATED cases=23 checks=5950 failed=0" out/candidate_stdout.txt
grep -q "D307 cases=44 checks=18623 failed=0" out/candidate_stdout.txt
grep -q "D309 cases=99 checks=18743 failed=0" out/candidate_stdout.txt
grep -q "D324 cases=.* failed=0" out/candidate_stdout.txt
grep -q "D332 cases=.* failed=0" out/candidate_stdout.txt

cp out/candidate_stdout.txt out/candidate/stdout.txt
: > out/candidate/stderr.txt
cp out/d307_results.jsonl out/d307_summary.txt out/integrated.jsonl out/integrated_summary.txt out/candidate/
cp "$Q/d307/out/d307_results.jsonl" out/d307_pinned_results.jsonl

echo "== repeated-process equal-compare timing (baseline 4, candidate 3) =="
rm -rf out/timing && mkdir -p out/timing
for i in 2 3 4; do
  mkdir -p "out/timing/b$i"
  D241_OUT="$W/out/timing/b$i" ./out/harness_baseline_d324 > /dev/null 2> "out/timing/b$i.err"
  [ ! -s "out/timing/b$i.err" ]
done
for i in 2 3; do
  mkdir -p "out/timing/c$i"
  D241_OUT="$W/out/timing/c$i" ./out/harness > /dev/null 2> "out/timing/c$i.err"
  [ ! -s "out/timing/c$i.err" ]
done
python3 - <<"PY"
import json, pathlib, statistics
W = pathlib.Path.cwd(); OUT = W / "out"
def get(p, name):
    for r in map(json.loads, (OUT / p).read_text().splitlines()):
        if r["case"] == name: return int(r["n1"])
    raise SystemExit(f"missing {name} in {p}")
base = [get("baseline_d324/d324_results.jsonl", "d324_burst72_joined_equal")]
base += [get(f"timing/b{i}/d324_results.jsonl", "d324_burst72_joined_equal") for i in (2,3,4)]
cand = [get("d332_results.jsonl", "d332_burst72_equal")]
cand += [get(f"timing/c{i}/d332_results.jsonl", "d332_burst72_equal") for i in (2,3)]
def get307(p, name, key):
    for r in map(json.loads, (OUT / p).read_text().splitlines()):
        if r["case"] == name: return int(r[key])
    raise SystemExit(f"missing {name} in {p}")
b307 = [get307("baseline_d324/d307_results.jsonl", "burst_full72_equal", "n2")]
b307 += [get307(f"timing/b{i}/d307_results.jsonl", "burst_full72_equal", "n2") for i in (2,3,4)]
c307 = [get307("d307_results.jsonl", "burst_full72_equal", "n2")]
c307 += [get307(f"timing/c{i}/d307_results.jsonl", "burst_full72_equal", "n2") for i in (2,3)]
bm, cm = statistics.median(base), statistics.median(cand)
res = {"base_ns": base, "cand_ns": cand, "base_median": bm, "cand_median": cm,
       "base_min": min(base), "base_max": max(base), "cand_min": min(cand),
       "cand_max": max(cand), "delta_ns": cm - bm, "ratio": cm / bm,
       "base_legacy72_ns": b307, "cand_legacy72_ns": c307,
       "base_legacy72_median": statistics.median(b307),
       "cand_legacy72_median": statistics.median(c307),
       "legacy72_ratio": statistics.median(c307) / statistics.median(b307)}
(OUT / "timing.json").write_text(json.dumps(res, indent=1) + "\n")
print(f"  compare_ns base_median={bm:.0f} cand_median={cm:.0f} delta={cm-bm:.0f} ratio={cm/bm:.4f}")
print(f"  legacy72_ns base_median={statistics.median(b307):.0f} cand_median={statistics.median(c307):.0f} ratio={res["legacy72_ratio"]:.4f}")
PY
rm -rf out/timing

echo "== independent verifiers (old red/green matrix + D332) =="
python3 src/compare_d308.py out/baseline out/candidate "$Q/d307" out/d308_compare | tee out/compare_d308.txt
python3 src/verify_integrated.py | tee logs/verify_integrated.out
python3 src/verify_d309.py | tee logs/verify_d309.out
python3 src/verify_d324.py | tee logs/verify_d324.out
python3 src/verify_d332.py | tee logs/verify_d332.out

echo "== checksums =="
for d in d324 d317 d308 d309 d307 d278 d266 d263; do
  sha256sum "$Q/$d/manifest.sha256"
done > out/inputs.sha256
sha256sum "$F20/manifest.sha256" "$Q/d263/d263_decision_framing.patch" \
  "$Q/d278/patch/d278_sampling_origin.patch" "$Q/d266/d266.patch" \
  "$Q/d324/src/integrated.hpp" "$Q/d324/src/harness.cpp" \
  "$Q/d307/out/d307_results.jsonl" >> out/inputs.sha256
sha256sum PLAN.md run.sh src/* patch/*.patch \
  out/harness out/d332_results.jsonl out/d332_summary.txt out/d324_results.jsonl \
  out/d324_summary.txt out/d309_results.jsonl out/d307_results.jsonl \
  out/baseline/d307_results.jsonl out/baseline_d324/d324_results.jsonl \
  out/integrated.jsonl out/pins.sha256 out/inputs.sha256 out/verify_d324.json \
  out/verify_d332.json out/compare_d308.txt out/timing.json > out/checksums.txt
if [ -f REPORT.md ]; then sha256sum REPORT.md >> out/checksums.txt; fi
rm -rf base scratch
echo "D332 DONE"
' "$W" "$Q" "$F20" "$CXXFLAGS"
