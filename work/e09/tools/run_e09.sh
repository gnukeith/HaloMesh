#!/usr/bin/env bash
# Reproducible harness for the E09 ML5 loader increment.
# One job, one assigned core, bounded memory and file size.
#
#   tools/run_e09.sh [public-dir]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PUBLIC="${1:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public}"
CORE="${E09_CORE:-5}"
WORK="${E09_WORK:-$HERE/scratch}"
CXX="${CXX:-g++}"
FLAGS="-std=c++17 -O2 -Wall -Wextra -Wpedantic"

rm -rf "$WORK"
mkdir -p "$WORK/bin" "$WORK/fix"

SRC="$HERE/kernels/runtime/src/hm_ml5"
TST="$HERE/kernels/runtime/tests"
"$CXX" $FLAGS -o "$WORK/bin/test"  "$TST/test_ml5_loader.cpp"   "$SRC/hm_ml5_loader.cpp"
"$CXX" $FLAGS -o "$WORK/bin/probe" "$TST/probe_ml5_headers.cpp" "$SRC/hm_ml5_loader.cpp"

echo "== synthetic fixtures: spans, fetch, numeric operations, negatives =="
( ulimit -f 16384; ulimit -v 921600; taskset -c "$CORE" "$WORK/bin/test" "$WORK/fix" )

echo
echo "== published Mistral 5 Flash headers (headers only, no payload) =="
( ulimit -f 16384; ulimit -v 921600; taskset -c "$CORE" "$WORK/bin/probe" "$PUBLIC" 3 )
