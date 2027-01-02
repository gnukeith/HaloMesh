#!/bin/bash
# Reproduce D186 host CPU validation under assigned core 4 and resource limits.
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 || true
if ! ulimit -f 16384 2>/dev/null; then
    echo "note: inherited hard file-size limit $(ulimit -Hf) blocks; run via 'bash run.sh' to set 16384" >&2
fi

LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
BASE=(-std=c++20 -ffp-contract=off -fno-fast-math -frounding-math \
      -Wall -Wextra -Wpedantic -Wshadow -Werror)
run_locked() {
    flock -x "$LOCK" taskset -c 4 "$@"
}
cleanup() {
    rm -f d186_test_gpp d186_test_clang d186_test_san
}
trap cleanup EXIT

run_locked g++ "${BASE[@]}" -O2 d186_test.cpp -o d186_test_gpp
run_locked /usr/bin/time -v ./d186_test_gpp > results.txt 2> time.txt

run_locked clang++ "${BASE[@]}" -O2 d186_test.cpp -o d186_test_clang
run_locked ./d186_test_clang > results_clang.txt 2>&1

run_locked clang++ "${BASE[@]}" -O1 -g -fsanitize=address,undefined \
    -fno-omit-frame-pointer d186_test.cpp -o d186_test_san
run_locked ./d186_test_san > results_san.txt 2>&1

cat results.txt
