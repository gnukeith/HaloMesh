#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
ulimit -c 0 -f 16384 -v 665600
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE" LC_ALL=C
ROOT=/tmp/hm-delivery-study.CoKUaGGX/review
(cd "$ROOT" && sha256sum -c "$HERE/inputs.sha256")
LOCK="$ROOT/cycle/limits/4"
flock -x "$LOCK" taskset -c 4 g++ -O2 -std=c++20 -Wall -Wextra \
  -ffp-contract=off -fno-fast-math -o d179 d179.cpp
flock -x "$LOCK" taskset -c 4 ./d179 > results.txt
rm -f d179
(cd "$ROOT" && sha256sum -c "$HERE/inputs.sha256")
