#!/usr/bin/env bash
# D317 two-edit guard checks: remove one join guard, prove its paired negative control fails.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
LOCK="$CYC/limits/10"
CORE=10
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out
rm -f out/mut_results.txt
run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }
mutate() {
  local name="$1" old="$2" new="$3" case_name="$4"
  rm -rf out/mut_tmp
  mkdir -p out/mut_tmp/src out/mut_tmp/run
  cp src/*.hpp src/*.cpp out/mut_tmp/src/
  python3 - "$name" "$old" "$new" <<'PY'
import pathlib, sys
name, old, new = sys.argv[1:4]
p = pathlib.Path("out/mut_tmp/src/d317_join.hpp")
s = p.read_text()
if s.count(old) != 1:
    raise SystemExit(f"mutation {name}: anchor count {s.count(old)}")
p.write_text(s.replace(old, new))
PY
  run g++ $CXXFLAGS -DD263_DELTA -pthread -I . -I out/mut_tmp/src \
    -I base/candidate/runtime/src -I base/candidate/include \
    -I base/candidate/transport/include -I out -o out/mut_tmp/harness \
    out/mut_tmp/src/harness.cpp > out/mut_tmp/build.log 2>&1
  run env D241_OUT="$W/out/mut_tmp/run" ./out/mut_tmp/harness \
    > out/mut_tmp/out 2> out/mut_tmp/err || true
  if grep -q "FAIL .*D317 ${case_name} " out/mut_tmp/err; then
    echo "MUT ${name}: ${case_name} FAILED as required"
  else
    echo "MUT ${name}: ${case_name} DID NOT FAIL" >&2
    cat out/mut_tmp/err >&2
    exit 1
  fi
}
{
  mutate no_duplicate "if (oa->duplicate || ob->duplicate) {" "if (false && (oa->duplicate || ob->duplicate)) {" \
    repeated_seq_duplicate_negative
  mutate no_missing_rank \
    "if ((oa->present_mask & bit) == 0 || (ob->present_mask & bit) == 0) {" \
    "if (false && ((oa->present_mask & bit) == 0 || (ob->present_mask & bit) == 0)) {" missing_rank_silence_negative
  mutate no_reuse "if (rv_a[f] != rv_b[f]) {" "if (false && (rv_a[f] != rv_b[f])) {" \
    identical_prefix_claimed_reuse_mismatch
  mutate no_callback "if (ca[f] != cb[f]) {" "if (false && (ca[f] != cb[f])) {" \
    callback_census_mismatch_negative
  mutate no_eos "if (ea[f] != eb[f]) {" "if (false && (ea[f] != eb[f])) {" \
    eos_hit_mismatch_negative
} | tee out/mut_results.txt
rm -rf out/mut_tmp
echo "D317 MUTATIONS DONE"
