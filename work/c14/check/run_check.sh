#!/bin/sh
# Offline check for work/c14. Never shipped: builds the corrected device test
# against HIP and kernel doubles and runs the defect and mutation controls.
set -u
W=/workspace/HaloMesh/work/c14
cd "$W" || exit 2
mkdir -p build
ulimit -f 16384
ulimit -v 819200
CXX="taskset -c 13 g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -I check -I b -I b/include -I b/tests"
fail=0

build_one() { # name source
  $CXX -c "$2" -o "build/$1.o" > "build/$1.log" 2>&1 || { echo "BUILD-FAIL $1"; head -30 "build/$1.log"; exit 2; }
  taskset -c 13 g++ "build/$1.o" build/dh.o build/dk.o -o "build/$1" >> "build/$1.log" 2>&1 || { echo "LINK-FAIL $1"; head -30 "build/$1.log"; exit 2; }
}

echo '== doubles =='
$CXX -c check/double_hip.cpp -o build/dh.o > build/dh.log 2>&1 || { echo BUILD-FAIL double_hip; head -30 build/dh.log; exit 2; }
$CXX -c check/double_kernels.cpp -o build/dk.o > build/dk.log 2>&1 || { echo BUILD-FAIL double_kernels; head -30 build/dk.log; exit 2; }

echo '== extract the pinned candidate block verbatim (a/tests/test_v16.cpp:639-1057) =='
sed -n '639,1057p' a/tests/test_v16.cpp > build/candidate_block.inc
sha256sum build/candidate_block.inc
{
  echo '#include "bench_check.hpp"'
  echo '#include "oracle.hpp"'
  echo '#include "../hip/pages.hpp"'
  echo '#include "../hip/selection.hpp"'
  echo '#ifndef __HIP_PLATFORM_AMD__'
  echo '#define __HIP_PLATFORM_AMD__ 1'
  echo '#endif'
  echo '#include <hip/hip_runtime_api.h>'
  echo '#include <cstring>'
  echo ''
  cat build/candidate_block.inc
  echo ''
  echo 'int main() { shared_index::coverage(); }'
} > check/control_candidate.cpp
sed 's|out.peaks = std::vector<unsigned>(maxima_p, maxima_p + peak_count);|out.peaks = maxima.get<unsigned>(peak_count);|' \
  check/control_candidate.cpp > check/control_peaks_fixed.cpp
sed 's|~Buffer() { hip_check(hipFree(p), "hipFree"); }|~Buffer() { static_cast<void>(hipFree(p)); }|' \
  b/tests/test_index_shared.cpp > check/control_unchecked_free.cpp
grep -c 'maxima.get<unsigned>(peak_count)' check/control_peaks_fixed.cpp
grep -c 'static_cast<void>(hipFree(p))' check/control_unchecked_free.cpp

echo '== build =='
build_one fixed b/tests/test_index_shared.cpp
build_one cand check/control_candidate.cpp
build_one cand_peaks check/control_peaks_fixed.cpp
build_one unchecked_free check/control_unchecked_free.cpp

expect() { # label expected_exit binary [env...]
  label=$1; want=$2; bin=$3; shift 3
  env "$@" taskset -c 13 "build/$bin" > "build/$label.out" 2> "build/$label.err"
  code=$?
  if [ "$code" = "$want" ]; then verdict=PASS; else verdict=FAIL; fail=1; fi
  echo "$verdict $label exit=$code want=$want"
  head -3 "build/$label.err" | sed 's/^/    /'
}

echo '== corrected file =='
expect fixed_ok 0 fixed
echo '== defect controls =='
expect defect_host_read 42 cand
expect defect_alloc_bytes 41 cand_peaks
echo '== mutation controls (must fail the corrected file) =='
expect mutate_rowpolicy 1 fixed HM_DOUBLE_MUTATE=rowpolicy
expect mutate_overrun 1 fixed HM_DOUBLE_MUTATE=overrun
expect mutate_alias 1 fixed HM_DOUBLE_MUTATE=alias
expect mutate_nopins 1 fixed HM_DOUBLE_MUTATE=nopins
expect no_device 1 fixed HM_DOUBLE_NO_DEVICE=1
echo '== incomplete error status controls =='
expect fault_malloc 1 fixed HM_DOUBLE_FAULT=malloc@0
expect fault_free 1 fixed HM_DOUBLE_FAULT=free@0
expect fault_memcpy 1 fixed HM_DOUBLE_FAULT=memcpy@0
expect fault_sync 1 fixed HM_DOUBLE_FAULT=sync@0
expect fault_count 1 fixed HM_DOUBLE_FAULT=count@0
expect swallowed_free 0 unchecked_free HM_DOUBLE_FAULT=free@0
echo '== static audit: status-returning HIP calls outside hip_check =='
grep -n 'hip[A-Z][A-Za-z]*(' b/tests/test_index_shared.cpp | grep -v 'hip_check(' | grep -v 'hipGetErrorString(' | grep -v '!= hipSuccess' | sed 's/^/    /'
echo '(end of list)'
echo '== audit assertions =='
grep -q 'unread=0 leaks=0' build/fixed_ok.err && grep -q 'faults=0' build/fixed_ok.err && echo 'PASS audit of the passing run' || { echo 'FAIL audit of the passing run'; fail=1; }
grep -q 'leaks=1' build/swallowed_free.err && grep -q 'faults=1' build/swallowed_free.err && echo 'PASS audit of the swallowed free' || { echo 'FAIL audit of the swallowed free'; fail=1; }
echo '== audit of the passing run =='

cat build/fixed_ok.err
echo '== audit of the swallowed free =='
cat build/swallowed_free.err
echo "RESULT fail=$fail"
exit $fail
