#!/usr/bin/env bash
# Build and run the bounded native CPU fixture. Host C++ only, no HIP build.
set -euo pipefail
if [ "$#" -lt 2 ]; then
    echo "usage: run_fixture.sh <d07_candidate_dir> <patched_test_runtime.cpp> [outdir]" >&2
    exit 2
fi
CAND=$1
NEW_SRC=$2
OUT=${3:-$(dirname "$0")/../.scratch/fixture-out}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
python3 "$HERE/extract.py" \
    "$CAND/runtime/tests/test_runtime.cpp" "$NEW_SRC" "$OUT/extracted.inc"
g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -I"$CAND/include" -I"$CAND/hip" -I"$OUT" \
    "$HERE/cpu_fixture.cpp" -o "$OUT/cpu_fixture"
failed=0
run_case() {
    local body=$1 mutant=$2 want=$3 rc
    set +e
    taskset -c 3 bash -c 'ulimit -v 819200; ulimit -f 16384; exec "$1" "$2" "$3"' _ \
        "$OUT/cpu_fixture" "$body" "$mutant" >"$OUT/${body}-${mutant}.out" 2>&1
    rc=$?
    set -e
    if [ "$rc" -ne "$want" ]; then
        echo "FAIL body=$body mutant=$mutant rc=$rc want=$want"
        sed -n '1,5p' "$OUT/${body}-${mutant}.out"
        failed=1
    else
        echo "OK body=$body mutant=$mutant rc=$rc want=$want"
        sed -n '1,3p' "$OUT/${body}-${mutant}.out"
    fi
}
run_case old none 0
run_case old no-write 0
run_case old wrong-width 0
run_case new none 0
run_case new no-write 1
run_case new wrong-width 1
exit "$failed"
