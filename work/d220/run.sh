#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
ROOT=/tmp/hm-delivery-study.CoKUaGGX/review
Y20=$ROOT/cycle/pinned/y20/candidate
V=$ROOT/reference-v8/kernels
H=$ROOT/reference-v8/control-plane
Y12=$ROOT/cycle/compare-v1/y12
D179=$ROOT/cycle/compare-v1/d179
LOCK=$ROOT/cycle/limits/10
ulimit -c 0 -f 16384 -v 665600
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE" LC_ALL=C

(cd "$ROOT/cycle/pinned/y20" && sha256sum -c --quiet manifest.sha256)
(cd "$ROOT" && sha256sum -c --quiet "$HERE/inputs.sha256")

flock -x "$LOCK" taskset -c 10 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
  -fno-fast-math -ffp-contract=off -o d220 d220.cpp
flock -x "$LOCK" taskset -c 10 ./d220 \
  --y20 "$Y20" --v "$V" --h "$H" --y12 "$Y12" --d179 "$D179" > results.txt
rm -f d220

(cd "$ROOT/cycle/pinned/y20" && sha256sum -c --quiet manifest.sha256)
(cd "$ROOT" && sha256sum -c --quiet "$HERE/inputs.sha256")
