#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/tmp"; mkdir -p "$TMPDIR"
ulimit -c 0 -f 16384
PIN=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y15
if [ -e /sys/kernel/mm/transparent_hugepage/enabled ]; then :; fi
# 1. pins
sha256sum "$PIN/manifest.sha256" "$PIN/candidate.patch" | tee pins.out
( cd "$PIN" && sha256sum -c manifest.sha256 ) > manifest_verify.log
grep -c ': OK$' manifest_verify.log
# 2. patch replay
rm -rf replay; cp -a "$PIN/base" replay
( cd replay && patch -p1 < "$PIN/candidate.patch" ) > patch_apply.log
diff -rq replay "$PIN/candidate" > replay_diff.txt || true
test ! -s replay_diff.txt
# 3. private compile-fix copy and syntax evidence
python3 make_fixed.py
P="$PIN/candidate/runtime/src"
{ diff -u "$P/dspine2.cpp" fixed/src/dspine2.cpp || true; diff -u "$P/dspine2_greedy_tail.hpp" fixed/src/dspine2_greedy_tail.hpp || true; } > fixes.patch
printf '#include "runtime_internal.hpp"\n' > inc.cpp
CXX="clang++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -D__HIP_PLATFORM_AMD__ -DHM_TIER1_EAGER_FUSIONS=0"
: > compile.out
for arm in base candidate; do
  R="$PIN/$arm"
  I="-I $R/runtime/src -I $R/runtime/include -I $R/include -I $R/hip -I $R/transport/include"
  for src in inc.cpp "$R/runtime/src/dspine2.cpp" "$R/runtime/src/collectives.cpp"; do
    bn=$(basename "$src")
    set +e
    $CXX $I -fsyntax-only "$src" > "compile_${arm}_${bn}.log" 2>&1
    rc=$?
    set -e
    echo "$arm $bn rc=$rc errors=$(grep -c 'error:' "compile_${arm}_${bn}.log")" | tee -a compile.out
  done
done
$CXX -I fixed/src -I "$PIN/candidate/runtime/include" -I "$PIN/candidate/include" -I "$PIN/candidate/hip" -I "$PIN/candidate/transport/include" -fsyntax-only fixed/src/dspine2.cpp > compile_fixed_dspine2.cpp.log 2>&1
echo "fixed dspine2.cpp rc=0 errors=$(grep -c 'error:' compile_fixed_dspine2.cpp.log)" | tee -a compile.out
# 4. host differential/mutant/bench
python3 extract.py
P="$PIN/candidate"
CXXT="-std=c++20 -O3 -DNDEBUG -Wno-unused-function -Wno-unused-parameter -Wno-sign-compare -Wno-unused-variable -fno-fast-math -ffp-contract=off -I fixed/src -I . -I $P/runtime/include -I $P/include -I $P/transport/include -I $P/transport/src"
clang++ $CXXT checks.cpp -pthread -o checks
./checks > checks.out
./checks bench > bench.out
# 5. mutants (compile+run each)
python3 mutants.py > mutants.out
# 6. artifacts
sha256sum checks.cpp mocks.hpp extract.py make_fixed.py mutants.py run.sh fixes.patch REPORT.md fixed/src/dspine2.cpp fixed/src/dspine2_greedy_tail.hpp fixed/src/dspine2_greedy_tail_engine.hpp src_extract.inc checks.out bench.out mutants.out compile.out pins.out manifest_verify.log replay_diff.txt > artifacts.sha256
rm -rf mut
cat checks.out; tail -3 bench.out; cat mutants.out
