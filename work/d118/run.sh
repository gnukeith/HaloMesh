#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 extract.py >/dev/null
g++ -std=c++17 -O2 -g -Wall -Wextra -Wno-unused-function -Wno-unused-label -Wno-unused-variable \
  y10_host.cpp -o y10_host
ulimit -f 16384
( ulimit -v 819200; exec taskset -c 4 ./y10_host ) | tee run.log
