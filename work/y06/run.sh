#!/usr/bin/env bash
# y06 - build and run the owner-side greedy tail prototype.
# Development CPU only: one job on core 5, 450 MiB address space, 8 MiB file
# cap, no network, no HIP, no Cargo. Writes only inside work/y06.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"

build="$here/osgt/build"
mkdir -p "$build"

CXX="${CXX:-g++}"
# -ffp-contract=off keeps a*b+c from becoming an FMA, so the transcribed
# reduction and RMS expressions keep the source's exact rounding behaviour.
FLAGS=(-std=c++17 -O2 -g -ffp-contract=off -fno-fast-math -Wall -Wextra)

echo "== build =="
"$CXX" "${FLAGS[@]}" -o "$build/tests" osgt/tests.cpp
"$CXX" "${FLAGS[@]}" -o "$build/cost" osgt/cost_main.cpp

echo "== tests (core 5) =="
( ulimit -f 16384; ulimit -v 460800; exec taskset -c 5 "$build/tests" )

echo
echo "== cost model (core 5) =="
( ulimit -f 16384; ulimit -v 460800; exec taskset -c 5 "$build/cost" )

echo
echo "== source checksums =="
sha256sum osgt/*.hpp osgt/*.cpp run.sh
