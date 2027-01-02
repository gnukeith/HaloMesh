#!/bin/bash
# D205 reproducible host oracle run: core 5 exclusive lock, strict IEEE flags.
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 || true
if ! ulimit -f 16384 2>/dev/null; then
    echo "note: inherited hard file-size limit $(ulimit -Hf) blocks; run via 'bash run.sh'" >&2
fi

LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5
Q186="${Q186:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/d186}"
FLAGS=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
SAN_FLAGS=(-std=c++20 -O1 -g -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
           -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer)

run_locked() {
    flock -x "$LOCK" taskset -c 5 "$@"
}
cleanup() {
    rm -f d205_test_bin d205_test_clang d205_test_san d205_boundary_bin
}
trap cleanup EXIT

run_locked g++ "${FLAGS[@]}" -I"$Q186" -I. d205_test.cpp -o d205_test_bin
run_locked /usr/bin/time -v ./d205_test_bin > results.txt 2> time.txt
cat results.txt

run_locked g++ "${FLAGS[@]}" -I"$Q186" -I. d205_boundary.cpp -o d205_boundary_bin
run_locked ./d205_boundary_bin > results_boundary.txt
cat results_boundary.txt

run_locked clang++ "${FLAGS[@]}" -I"$Q186" -I. d205_test.cpp -o d205_test_clang
run_locked ./d205_test_clang > results_clang.txt

run_locked clang++ "${SAN_FLAGS[@]}" -I"$Q186" -I. d205_test.cpp -o d205_test_san
run_locked ./d205_test_san > results_san.txt 2>&1
