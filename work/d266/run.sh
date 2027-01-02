#!/usr/bin/env bash
# D266 reproducible runner: verify inputs, apply d266.patch to a temp copy,
# extract exact base/patched slices, compile + run both under lock/core 10.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYC=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
F20="$CYC/pinned/f20"
CAND="$F20/candidate"
V1="$CYC/compare-v1"
V="$CYC/../reference-v8/kernels"
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"
cd "$W"
export TMPDIR="$W/out" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p out logs
run() { flock -x "$CYC/limits/10" taskset -c 10 "$@"; }

echo "== inputs =="
[ "$(sha256sum "$F20/manifest.sha256" | awk '{print $1}')" = \
  "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]
(cd "$F20" && sha256sum -c --quiet manifest.sha256)
for d in d241 d242 md6; do (cd "$V1/$d" && sha256sum -c --quiet manifest.sha256); done
(cd "$V1/d237" && sha256sum -c --quiet manifest.sha256 && sha256sum -c --quiet supplement.sha256)
sha256sum "$F20/manifest.sha256" "$CAND/runtime/src/runtime_internal.hpp" \
  "$CAND/runtime/src/prefix.cpp" "$CAND/runtime/src/spec.cpp" \
  "$V/runtime/src/runtime_internal.hpp" "$V/runtime/src/prefix.cpp" "$V/runtime/src/spec.cpp" \
  "$V1/d241/REPORT.md" "$V1/d242/REPORT.md" "$V1/md6/REPORT.md" "$V1/d237/REPORT.md" \
  "$V1/d237/supplement.sha256" > out/inputs.sha256
echo "  manifests OK"

echo "== patch apply + equality =="
rm -rf out/apply
mkdir -p out/apply/runtime/src
for f in runtime_internal.hpp prefix.cpp spec.cpp; do
  cp "$CAND/runtime/src/$f" "out/apply/runtime/src/$f"
done
patch --quiet -p1 -d out/apply < d266.patch
for f in runtime_internal.hpp prefix.cpp spec.cpp; do
  cmp "out/apply/runtime/src/$f" "patched/runtime/src/$f"
done
echo "  d266.patch applies cleanly; 3 files; matches patched/"

echo "== extract =="
run python3 extract_sources.py

echo "== compile (base + patched) =="
INC="-I . -I $CAND/runtime/src -I $CAND/include -I $CAND/transport/include"
run bash -c "g++ $CXXFLAGS -I out/patched $INC -o out/harness_patched harness.cpp && \
             g++ $CXXFLAGS -DD266_BASE -I out/base $INC -o out/harness_base harness.cpp"

echo "== run =="
run /usr/bin/time -v ./out/harness_patched > out/patched.out 2> logs/patched.err
run /usr/bin/time -v ./out/harness_base > out/base.out 2> logs/base.err
tail -1 out/patched.out
tail -1 out/base.out

echo "== verify =="
run python3 verify.py > logs/verify.out
cat logs/verify.out

echo "== checksums =="
sha256sum PLAN.md REPORT.md d266.patch patched/runtime/src/runtime_internal.hpp \
  patched/runtime/src/prefix.cpp patched/runtime/src/spec.cpp extract_sources.py \
  host_types.hpp harness.cpp verify.py run.sh out/binding.json out/inputs.sha256 \
  out/patched.out out/base.out out/verify.json out/harness_patched out/harness_base \
  > out/checksums.txt
cat out/checksums.txt
