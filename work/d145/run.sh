#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2_neuron_layout w2_neuron_layout.cpp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 \
  taskset -c 3 bash -c 'ulimit -c 0 -f 16384 -v 460800; export TMPDIR=$PWD; ./w2_neuron_layout' > run.log 2>&1
tail -1 run.log
