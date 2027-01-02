#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 665600 -s 32768
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR=$HERE PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cycle=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
m=$cycle/e09/kernels/runtime/src/hm_ml5
q=$cycle/compare-v1
lock2() { flock -x "$cycle/limits/2" taskset -c 2 "$@"; }
lock2 bash -c "cd '$cycle' && sha256sum --quiet -c '$HERE/inputs.sha256'"
for d in d209 a157 a148 d199; do
  lock2 bash -c "cd '$q/$d' && sha256sum --quiet -c manifest.sha256"
done
unit=$(mktemp -d "$TMPDIR/unit.XXXXXXXX")
trap 'rm -rf -- "$unit"' EXIT
cd "$unit"
lock2 python3 -IB "$HERE/check.py" "$cycle" prepare
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
lock2 g++ "${flags[@]}" -I"$m" -I"$q/me10" -I"$q/a120" "$HERE/layer.cpp" "$m/hm_ml5_loader.cpp" -o layer
lock2 ./layer headers "$cycle"
lock2 ./layer declare8 > entries8
lock2 ./layer declare40 > entries40
lock2 python3 -IB "$HERE/check.py" "$cycle" generate
lock2 ./layer badspec
lock2 ./layer runs8
lock2 ./layer runs40
lock2 python3 -IB "$HERE/check.py" "$cycle" verify
ls -l "$unit" >&2
