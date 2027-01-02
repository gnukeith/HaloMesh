#!/usr/bin/env bash
# D327 reproducible witness: offline, one core, lock 2, no sockets or network.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
mkdir -p out
export TMPDIR="$PWD/out"
sha256sum -c --quiet inputs.sha256
exec flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 \
  taskset -c 2 python3 -B d327_witness.py
