#!/usr/bin/env bash
# Reproducible CPU prototype build/run. Invoke under the assigned cycle lock
# and core, e.g.:
#   flock -x <cycle>/limits/4 taskset -c 4 ./run.sh > results.txt
set -euo pipefail
cd "$(dirname "$0")"

ulimit -c 0
# The assignment sets a 16384-block file cap; avoid EPERM when a caller has
# already lowered the hard limit to that exact value.
cur_f="$(ulimit -f)"
if [ "$cur_f" = "unlimited" ] || [ "$cur_f" -gt 16384 ]; then
    ulimit -f 16384
fi
export PYTHONDONTWRITEBYTECODE=1
workdir="$PWD/.tmp"
mkdir -p "$workdir"
export TMPDIR="$workdir"
cleanup() {
    rm -f "$workdir/d5_w2"
    rmdir "$workdir" 2>/dev/null || true
}
trap cleanup EXIT

CXX="${CXX:-g++}"
"$CXX" -std=c++20 -O2 -ffp-contract=off -fno-fast-math \
       -Wall -Wextra -Werror d5_w2.cpp -o "$workdir/d5_w2"
"$workdir/d5_w2"
