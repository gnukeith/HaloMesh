#!/bin/sh
set -eu
cd "$(dirname "$0")"
ulimit -v 819200   # 800 MiB
ulimit -f 16384    # 16 MiB files
g++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra \
  native_diff.cpp -o native_diff 2> build.log
taskset -c 4 ./native_diff | tee out.log
