#!/bin/bash
# v02 study driver: extract the dense reference from reference-v8, build one
# probe, run it on the assigned core. No network, no HIP, no Cargo, one job.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export TMPDIR=$PWD TEMP=$PWD TMP=$PWD LC_ALL=C PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384 -v 750000 -t 300
[[ $(awk '/Cpus_allowed_list:/{print $2}' /proc/self/status) = 2 ]]
k=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
s=$k/runtime/src
t=$(mktemp -d "$PWD/build.XXXXXX")
trap 'rm -rf -- "$t"' EXIT
{
  sed -n '29,41p' "$k/include/halomesh_engine.h"
  sed -n '375,381p' "$s/runtime_internal.hpp"
  sed -n '19,27p;191,199p;418p;420,421p;425p;428,687p' "$s/math.cpp"
  sed -n '496,501p' "$s/forward.cpp"
  echo 'namespace draft {'
  sed -n '12,19p' "$s/spec.cpp"
  echo '}'
} > "$t/ref.hpp"
sed -i '/double Rng::uniform01() {/a\    trace.push_back(state);' "$t/ref.hpp"
sed -n '3133,3201p' "$s/forward.cpp" > "$t/verify.inc"
sed -n '648,650p' "$s/spec.cpp" > "$t/draft.inc"
flags=(-std=c++20 -Wall -Wextra -Werror -O2 -fno-fast-math -ffp-contract=off -I"$t" -I.)
case "${1:-normal}" in
  normal) ;;
  sanitize) flags+=(-fsanitize=undefined -fsanitize-trap=undefined) ;;
  mutant)
    for m in 1 2 3; do
      g++ "${flags[@]}" -DMUTANT=$m v02.cpp -o "$t/mut$m"
      if "$t/mut$m" > "$t/out$m" 2>&1; then
        echo "MUTANT $m SURVIVED (control failed)"; exit 1
      fi
      echo "mutant $m rejected: $(grep -m1 "MISMATCH\|Assertion" "$t/out$m" | cut -c1-160)"
    done
    for m in 4 5; do
      g++ "${flags[@]}" -DMUTANT=$m v02.cpp -o "$t/mut$m"
      if "$t/mut$m" > "$t/out$m" 2>&1; then
        echo "mutant $m survived as documented (see REPORT.md)"
      else
        echo "MUTANT $m REJECTED (the documented argument is wrong)"; exit 1
      fi
    done
    # Evidence for the two documented survivors: mutant 4 must be byte-identical to
    # the normal build, and mutant 5 must stay exact while losing depth.
    g++ "${flags[@]}" v02.cpp -o "$t/probe"
    "$t/probe" > "$t/out0" 2>&1
    if cmp -s "$t/out0" "$t/out4"; then
      echo "mutant 4 output byte-identical to the normal build"
    else
      echo "mutant 4 output DIFFERS from the normal build"; diff "$t/out0" "$t/out4" | head -5
    fi
    grep -m1 '^S1 K3 rej' "$t/out5" | sed 's/^/mutant 5 /' || true
    grep -m1 '^S8 K8 rej' "$t/out5" | sed 's/^/mutant 5 /' || true
    exit 0 ;;
  *) echo 'usage: run.sh [normal|sanitize|mutant]'; exit 2 ;;
esac
g++ "${flags[@]}" v02.cpp -o "$t/probe"
"$t/probe"
