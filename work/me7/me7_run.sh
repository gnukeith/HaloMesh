#!/bin/bash
# me7 replay: verify the pinned inputs, build one harness, run the native
# transition, the independent oracle, the published-geometry byte accounting and
# the header evidence.  One job, CPU 9, behind the exclusive lock.
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 665600
cd "$(dirname "$0")"
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
cycle=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
[ -d "$cycle" ] || { echo "set CYCLE to the review/cycle directory" >&2; exit 2; }
loader=$cycle/e09/kernels/runtime/src/hm_ml5
e11=$cycle/e11
a120=$cycle/compare-v1/a120
lock=$cycle/limits/9
sets=(--set wo_reduce=fp32-fold --set wo_dot=plain --set head_layout=head-major
      --set update_cast=bf16 --set write_mode=addcmul-one-round --set gate_round=bf16
      --set gate_sigmoid=fp64 --set read_mode=plain --set mix_cast=bf16
      --set norm_mode=single-round --set rsqrt_mode=fp64)

tmp=$(mktemp -d "$TMPDIR/run.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT

{
  flock -x "$lock" taskset -c 9 bash -c 'cd "$1" && sha256sum -c --quiet "$2"' \
      _ "$cycle" "$PWD/inputs.sha256"
  echo "== inputs verified =="

  flock -x "$lock" taskset -c 9 g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
      -Wall -Wextra -D_GLIBCXX_ASSERTIONS -I"$loader" -I"$e11" -I"$a120" \
      me7_main.cpp "$loader/hm_ml5_loader.cpp" -o "$tmp/me7"
  echo "== built =="

  set +e
  flock -x "$lock" taskset -c 9 "$tmp/me7" "$tmp" > "$tmp/reject.log" 2>&1
  code=$?
  set -e
  echo "== reject path: exit $code (expect 3) =="
  cat "$tmp/reject.log"
  [ "$code" -eq 3 ] || { echo "reject path did not exit 3"; exit 1; }

  echo "== native run (declared contract) =="
  flock -x "$lock" taskset -c 9 "$tmp/me7" "$tmp" "${sets[@]}"

  echo "== independent oracle =="
  flock -x "$lock" taskset -c 9 python3 -IB me7_oracle.py "$tmp" "${sets[@]}"

  echo "== published-geometry byte accounting =="
  flock -x "$lock" taskset -c 9 python3 -IB me7_shapes.py "$cycle/public/params.json" 409600

  echo "== header evidence =="
  flock -x "$lock" taskset -c 9 python3 -IB me7_probe.py pattern \
      "$cycle/public/flash" "$cycle/public/params.json"
  flock -x "$lock" taskset -c 9 python3 -IB me7_probe.py stage "$cycle/public/flash" 7
} 2>&1 | tee replay.log
echo "me7 RUN: ALL CHECKS PASSED"
