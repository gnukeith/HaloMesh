#!/bin/bash
# D95 reproducible review harness (own scratch only).
set -euo pipefail
umask 077
ulimit -S -c 0 2>/dev/null || true
ulimit -S -f 16384 2>/dev/null || true
ulimit -S -v 450000 2>/dev/null || true
cd "$(dirname "$0")"
R=/tmp/hm-delivery-study.CoKUaGGX/review
C=$R/cycle
K=$R/reference-v8/kernels
s=$K/runtime/src
b=build_run
mkdir -p "$b"
{
    sed -n '29,41p' "$K/include/halomesh_engine.h"
    sed -n '375,381p;1671,1676p' "$s/runtime_internal.hpp"
    sed -n '19,27p;191,199p' "$s/math.cpp" | sed '/double Rng::uniform01() {/a    draws.push_back(state);'
    sed -n '418p;420,421p;425p;428,687p' "$s/math.cpp"
    sed -n '496,501p' "$s/forward.cpp"
    echo 'namespace draft {'
    sed -n '12,19p' "$s/spec.cpp"
    echo '}'
} > "$b/ref.hpp"
sed -n '3133,3201p' "$s/forward.cpp" > "$b/verify.inc"
sed -n '3216,3235p' "$s/forward.cpp" > "$b/commit.inc"
sed -n '648,650p' "$s/spec.cpp" > "$b/draft.inc"
sed -n '1,22p;35,69p' "$C/a77/test.cpp" > "$b/oracle.hpp"
sed '/draws.push_back/d' "$b/ref.hpp" | diff -u "$C/d86/ref_indep.hpp" -
flags=(--param=ggc-min-heapsize=4096 --param=ggc-min-expand=15 -std=c++20
       -Wall -Wextra -Werror -Wno-return-type -fno-fast-math -ffp-contract=off
       -O2 -I"$b")
g++ "${flags[@]}" directed.cpp -o "$b/directed"
taskset -c 7 "$b/directed" | tee "$b/directed.log"
taskset -c 7 python3 cost_audit.py | tee "$b/cost_audit.log"
