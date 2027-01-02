#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CXX="${CXX:-g++}"
taskset -c 0 "$CXX" -std=c++20 -O2 -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off -fexcess-precision=standard -mfpmath=sse \
    -o test_sampling test_sampling.cpp
taskset -c 0 ./test_sampling
