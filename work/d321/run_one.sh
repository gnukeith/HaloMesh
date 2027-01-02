#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/3" taskset -c 3 bash "$HERE/run_one.sh" locked "$@"
fi
[[ $(taskset -pc $$) == *": 3" ]]
shift || true
arm=${1:-compact}
root="$HERE/$arm"
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
armtag=new
D321_ROOT="$root" python3 extract.py new "$b/src" >/dev/null 2>&1 || {
  # arm name must be accepted by extract.py
  D321_ROOT="$root" python3 extract.py new "$b/src" >/dev/null
}
cc=${CC:-g++}
"$cc" --version | sed -n '1p'
"$cc" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
    -ffp-contract=off -pthread \
    -I"$b/src" -I"$root/runtime/src" -I"$root/runtime/include" -I"$root/include" \
    -I"$root/hip" -I"$root/transport/include" \
    d269.cpp -o "$b/d269-$arm-$cc"
timeout 120s stdbuf -oL "$b/d269-$arm-$cc" new > "$b/$arm-$cc.out"
cp "$b/$arm-$cc.out" "$HERE/results-$arm-$cc.txt"
grep -E '^(d269_metrics|digest=|checks=|.*failures=)' "$HERE/results-$arm-$cc.txt" || true
