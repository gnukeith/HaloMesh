#!/usr/bin/env bash
# D228 reproduce: native C++ host verification on dev CPU, lock 7, core 7 only.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
ulimit -f 16384 2>/dev/null || ulimit -f "$(ulimit -Hf)"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/7"
CXX="${CXX:-g++}"
sha256sum -c --quiet inputs.sha256
mkdir -p build
flock -x "$L" taskset -c 7 "$CXX" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off -I. test_fork_journal.cpp \
    -o build/test_fork_journal
flock -x "$L" taskset -c 7 /usr/bin/time -f 'process_elapsed_s=%e maxrssKiB=%M' \
    ./build/test_fork_journal > results.txt 2> timing.txt
sha256sum -c --quiet inputs.sha256
rm -rf build
sha256sum PLAN.md REPORT.md fork_journal.hpp test_fork_journal.cpp run.sh results.txt \
    timing.txt inputs.sha256 > manifest.sha256
tail -3 results.txt
