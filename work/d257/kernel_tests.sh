#!/bin/bash
set -u
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/workspace/HaloMesh/work/d257/scratch
C20=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c20/candidate
OUT=/workspace/HaloMesh/work/d257/out
for t in pages reference_math swiglu index index_513 v14 v15; do
  if g++ -std=c++20 -O2 -Wall -Wextra -fno-fast-math -ffp-contract=off -I$C20/include -I$C20/tests "$C20/tests/test_$t.cpp" -o "$OUT/k_$t" 2>"$OUT/k_$t.build.log"; then
    if "$OUT/k_$t" >"$OUT/k_$t.log" 2>&1; then echo "PASS test_$t"; else echo "FAIL(test) test_$t"; tail -3 "$OUT/k_$t.log"; fi
  else
    echo "SKIP(build-link) test_$t: $(tail -1 "$OUT/k_$t.build.log")"
  fi
done
