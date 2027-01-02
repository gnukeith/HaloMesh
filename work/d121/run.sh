#!/usr/bin/env bash
set -euo pipefail
ROOT=/workspace/HaloMesh
W=$ROOT/work/d121
C14=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c14
cd "$W"
mkdir -p out
one() { ( ulimit -f 16384; ulimit -v 819200; taskset -c 2 "$@" ); }

# 1. exact-hash disposition
{
  sha256sum "$C14/manifest.sha256" "$C14/candidate.patch"
  sha256sum "$C14/base/hip/index.hip" "$C14/candidate/hip/index.hip" \
            "$C14/base/runtime/src/forward.cpp" "$C14/candidate/runtime/src/forward.cpp" \
            "$C14/base/include/halomesh_kernels.h" "$C14/candidate/include/halomesh_kernels.h" \
            "$C14/base/CMakeLists.txt" "$C14/candidate/CMakeLists.txt" \
            "$C14/candidate/tests/test_index_shared.cpp"
  ( cd "$C14" && sha256sum -c manifest.sha256 | awk '
      /: OK$/ {ok++} !/: OK$/ {bad++; print} END {printf "manifest_entries_ok=%d manifest_entries_bad=%d\n", ok, bad}' )
  awk '{print $2}' "$C14/manifest.sha256" | awk -F/ '{c[$1]++} END {for (k in c) print k, c[k]}' | sort
} > out/hashes.txt

# 2. patch replay base -> candidate exact
rm -rf patched
cp -a "$C14/base" patched
one patch -d patched -p1 --no-backup-if-mismatch < "$C14/candidate.patch" > out/patch_apply.log 2>&1
one diff -ru "$C14/candidate" patched > out/patch_diff.log || true
if [ ! -s out/patch_diff.log ]; then echo "PATCH_REPLAY_EXACT=1" > out/patch_replay.txt
else echo "PATCH_REPLAY_EXACT=0" > out/patch_replay.txt; fi
rm -rf patched

# 3. CPU executable review test
one g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror \
  -I"$C14/candidate/hip" -I"$C14/candidate/include" -I"$C14/candidate/tests" \
  review_test.cpp -o out/review_test > out/review_build.log 2>&1
one ./out/review_test > out/review_test.log 2>&1
cat out/review_test.log

# 4. old CPU targets (test_index, test_index_513, abi) still compile/run from candidate
one g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra \
  -I"$C14/candidate/include" -I"$C14/candidate/hip" -I"$C14/candidate/tests" \
  "$C14/candidate/tests/test_index.cpp" -o out/test_index > out/build_test_index.log 2>&1
one ./out/test_index > out/test_index.log 2>&1
one g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra \
  -I"$C14/candidate/include" -I"$C14/candidate/hip" -I"$C14/candidate/tests" \
  "$C14/candidate/tests/test_index_513.cpp" -o out/test_index_513 > out/build_test_index_513.log 2>&1
one ./out/test_index_513 > out/test_index_513.log 2>&1
one gcc -std=c11 -Wall -Wextra -I"$C14/candidate/include" \
  -I"$C14/candidate/transport/include" "$C14/candidate/tests/abi.c" -o out/test_abi > out/build_test_abi.log 2>&1
one ./out/test_abi; echo "abi rc=$?" > out/test_abi.log

# 5. new device test host syntax with HIP stub (no HIP build/device)
one g++ -std=c++20 -Wall -Wextra -fsyntax-only \
  -I stub -I"$C14/candidate/include" -I"$C14/candidate/hip" -I"$C14/candidate/tests" \
  "$C14/candidate/tests/test_index_shared.cpp" > out/test_index_shared_syntax.log 2>&1
echo "syntax_ok=1" >> out/test_index_shared_syntax.log

# 6. static audit
one python3 source_audit.py "$C14" > out/source_audit.log 2>&1
tail -5 out/source_audit.log
echo "--- patch ---"; cat out/patch_replay.txt
echo "--- old ---"; cat out/build_test_index.log out/test_index.log out/build_test_index_513.log out/test_index_513.log out/test_abi.log | tail -20
echo "--- syntax ---"; cat out/test_index_shared_syntax.log
