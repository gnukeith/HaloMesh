#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 665600
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR=$HERE PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cycle=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
m=$cycle/e09/kernels/runtime/src/hm_ml5
q=$cycle/compare-v1
lock9() { flock -x "$cycle/limits/9" taskset -c 9 "$@"; }
(cd "$cycle" && lock9 sha256sum --quiet -c "$HERE/inputs.sha256")
unit=$(mktemp -d "$TMPDIR/unit.XXXXXXXX")
trap 'rm -rf -- "$unit"' EXIT
cd "$unit"
lock9 python3 -IB "$HERE/check.py" "$cycle" prepare
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
lock9 g++ "${flags[@]}" -I"$m" -I"$q/me10" -I"$q/a120" "$HERE/layer.cpp" "$m/hm_ml5_loader.cpp" -o layer
lock9 ./layer declare > entries
lock9 python3 -IB "$HERE/check.py" "$cycle" generate
lock9 ./layer badspec
lock9 ./layer compare
lock9 python3 -IB "$HERE/check.py" "$cycle" verify
