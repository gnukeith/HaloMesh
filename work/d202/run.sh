#!/bin/bash
# D202 joined producer -> HMNL masked/dense2 differential (core 2 lock).
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0 || true
if ! ulimit -f 16384 2>/dev/null; then
    echo "note: inherited hard file-size limit $(ulimit -Hf) blocks 16384; run via 'bash run.sh'" >&2
fi
export TMPDIR="$PWD/tmp" PYTHONDONTWRITEBYTECODE=1
rm -rf "$TMPDIR"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
job() { flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2 "$@"; }
echo "== input hashes =="
sha256sum -c --quiet inputs.sha256
echo "inputs OK"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
echo "g++ version: $(g++ --version | head -n 1)"
job g++ "${flags[@]}" d202_join_check.cpp -o "$TMPDIR/d202"
job /usr/bin/time -v "$TMPDIR/d202" > results.txt 2> time.txt
cat results.txt
