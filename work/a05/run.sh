#!/usr/bin/env bash
# A05 reproduction. Development CPU only, one job, assigned core 4.
set -euo pipefail
cd "$(dirname "$0")"

CXX="${CXX:-g++}"
mkdir -p out
taskset -c 4 "$CXX" -std=c++20 -O2 -Wall -Wextra \
    -fno-fast-math -ffp-contract=off -fexcess-precision=standard -mfpmath=sse \
    -Isrc -o a05 src/a05.cpp
taskset -c 4 ./a05 all > out/a05-all.txt 2>&1
tail -1 out/a05-all.txt
rm -f a05
