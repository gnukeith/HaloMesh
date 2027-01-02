#!/bin/bash
# mb2: one-miss / seven-success scheduler comparison on the pinned y10 candidate.
# One core (0), one job, exclusive lock, no cargo, no HIP, no service, no network.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
ulimit -f 16384
export TMPDIR="$PWD"
export PYTHONDONTWRITEBYTECODE=1
root=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y10/candidate
lock=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0
python3 -IB extract.py candidate
flock -x "$lock" taskset -c 0 g++ -std=c++20 -O2 -DNDEBUG -fPIC -Wall -Wextra \
    -fno-fast-math -ffp-contract=off -fvisibility=hidden \
    -I inc_candidate -I "$root/runtime/src" -I "$root/runtime/include" \
    -I "$root/include" -I "$root/transport/include" mb2.cpp -o mb2
( ulimit -v 665600; flock -x "$lock" taskset -c 0 ./mb2 "$@" )
