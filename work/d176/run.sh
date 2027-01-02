#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0 -f 16384
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
CYCLE=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
job() { flock -x "$CYCLE/limits/6" taskset -c 6 "$@"; }
work=$(mktemp -d "$PWD/test.XXXXXX")
cleanup() {
    rm -rf -- "$work"
}
trap cleanup EXIT
flags=(-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
gcc_version=$(g++ --version | head -n 1)
clang_version=$(clang++ --version | head -n 1)

job g++ "${flags[@]}" w2_split_model.cpp -o "$work/model_gcc"
job "$work/model_gcc" > "$work/out_gcc.txt"
job clang++ "${flags[@]}" w2_split_model.cpp -o "$work/model_clang"
job "$work/model_clang" > "$work/out_clang.txt"
if ! cmp -s "$work/out_gcc.txt" "$work/out_clang.txt"; then
    echo "FAIL gcc/clang output differ" >&2
    exit 1
fi

: > "$work/mut.txt"
for m in 1 2 3; do
    job g++ "${flags[@]}" -DMUTATION="$m" w2_split_model.cpp -o "$work/mut$m"
    if ! job "$work/mut$m" > "$work/mut_one.txt" 2>&1; then
        echo "FAIL mutation $m not caught or crashed" >&2
        cat "$work/mut_one.txt" >&2
        exit 1
    fi
    if ! grep -F "MUTATION $m CAUGHT" "$work/mut_one.txt" > /dev/null; then
        echo "FAIL mutation $m missing caught marker" >&2
        cat "$work/mut_one.txt" >&2
        exit 1
    fi
    cat "$work/mut_one.txt" >> "$work/mut.txt"
done

job "$work/model_gcc" --emit-vector > vector.json
job jq -e . vector.json > /dev/null

{
    echo "D176 routed W2 split math challenge"
    echo "g++: $gcc_version"
    echo "clang++: $clang_version"
    echo "cross_compiler_identical=yes"
    cat "$work/out_gcc.txt"
    cat "$work/mut.txt"
} > results.txt
rm -f "$work/mut_one.txt"
