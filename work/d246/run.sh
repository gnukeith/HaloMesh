#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 665600
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR=$HERE PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cycle=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
lock3() { flock -x "$cycle/limits/3" taskset -c 3 "$@"; }
(cd "$cycle" && lock3 sha256sum --quiet -c "$HERE/inputs.sha256")
unit=$(mktemp -d "$TMPDIR/unit.XXXXXXXX")
trap 'rm -rf -- "$unit"' EXIT
cd "$unit"
lock3 python3 -IB "$HERE/check.py" "$cycle" prepare
lock3 python3 -IB "$HERE/check.py" "$cycle" generate
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
lock3 g++ "${flags[@]}" "$HERE/sparse.cpp" -o sparse
code=0
lock3 ./sparse contract > contract.txt || code=$?
test "$code" = 2
cat contract.txt
lock3 ./sparse compare
sha256sum rows.bin selected.bin attn.bin
lock3 python3 -IB "$HERE/check.py" "$cycle" verify
