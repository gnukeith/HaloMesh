#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384 -v 665600
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
sha256sum -c inputs.sha256
L="$C/limits/2"
flock -x "$L" taskset -c 2 g++ -O2 -std=c++20 -Wall -Wextra -Wno-unused-but-set-variable \
  -ffp-contract=off -fno-fast-math -o d163.bin d163.cpp
flock -x "$L" taskset -c 2 ./d163.bin > results.txt
rm -f d163.bin
sha256sum -c inputs.sha256
