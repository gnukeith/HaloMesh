#!/bin/sh
# B03 reproduction. CPU only, one core, no bytecode written.
set -eu
cd "$(dirname "$0")"
PYTHONDONTWRITEBYTECODE=1 taskset -c 6 python3 -m unittest -v test_oracle
PYTHONDONTWRITEBYTECODE=1 taskset -c 6 python3 run_sweep.py
