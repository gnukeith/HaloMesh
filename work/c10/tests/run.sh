#!/usr/bin/env bash
# C10 preflight identity tests: one job, pinned to the assigned core, 750 MiB cap.
set -euo pipefail
cd "$(dirname "$0")/.."
CPU="${C10_CPU:-14}"
mkdir -p out

python3 tests/extract_sources.py 2> out/extract.log

taskset -c "$CPU" g++ -std=c++20 -O2 -Wall -Wextra \
    -Wno-unused-function -Wno-unused-parameter -Wno-unused-variable \
    -I tests -o out/test_preflight \
    tests/test_preflight.cpp tests/shim_base.cpp tests/shim_c09.cpp tests/shim_c10.cpp \
    2> out/build.log || { cat out/build.log; exit 1; }

ulimit -f 16384
ulimit -v 786432
taskset -c "$CPU" ./out/test_preflight | tee out/test.log
