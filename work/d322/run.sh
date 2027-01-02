#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD"
ulimit -c 0 -f 16384
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
run() { flock -x "$LOCK" taskset -c 4 "$@"; }

run rustfmt --edition 2024 --check d322_reservation_idle_clock.rs
run python3 -B scenarios.py > scenarios.out
run python3 -B extract_clock.py > extract.out
run g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  -fno-fast-math -ffp-contract=off host_clock_probe.cpp -o host_clock_probe.bin
run env PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" ./host_clock_probe.bin > host_clock_probe.out
rm -f host_clock_probe.bin
echo "D322 RUN OK"
