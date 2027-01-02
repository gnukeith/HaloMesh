#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
C17=$CYCLE/pinned/c17/candidate
LOCK=$CYCLE/limits/3
cd "$ROOT"
export TMPDIR="$ROOT"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384 -v 665600

mkdir -p scratch extracted
trap 'rm -rf "$ROOT/scratch/patched" "$ROOT/scratch/c17patched"' EXIT
rm -rf scratch/patched scratch/c17patched
cp -a "$V" scratch/patched
(cd scratch/patched && patch -p1 -s < "$ROOT/patch/layer20_decouple.patch")
cp -a "$C17" scratch/c17patched
(cd scratch/c17patched && patch -p1 -s < "$ROOT/patch/layer20_decouple_c17.patch")
python3 -B extract.py
flock -x "$LOCK" taskset -c 3 g++ -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter \
    -o d164_harness d164_harness.cpp
flock -x "$LOCK" taskset -c 3 ./d164_harness
