#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/3" taskset -c 3 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 3" ]]
sha256sum --quiet -c "$HERE/inputs.sha256"
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
CYCLE="$C" python3 extract.py "$b"
V="$C/pinned/y20/candidate"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -pthread -I"$b" -I"$V/runtime/src" -I"$V/runtime/include" -I"$V/include" -I"$V/hip"
       -I"$V/transport/include")
for cc in g++ clang++; do
    "$cc" --version | sed -n '1p'
    "$cc" "${flags[@]}" "$HERE/d225.cpp" -o "$b/d225-$cc"
    timeout 120s stdbuf -oL "$b/d225-$cc" > "$b/$cc.out"
done
norm() {
    sed -E \
      -e 's/host_median rows=64 k=1024 y20=[0-9.]+us base=[0-9.]+us ratio=[0-9.]+x/host_median=.../' \
      -e 's/timeout=[0-9]+us/timeout=Xus/' \
      -e 's/wall= *[0-9]+us/wall=Xus/g' \
      -e 's/(total3?=) *[0-9.]+us/\1Xus/g' \
      -e 's/(per_step_rank=) *[0-9.]+us/\1Xus/g' \
      -e 's/(per_step=) *[0-9.]+us/\1Xus/g' "$1"
}
diff -u <(norm "$b/g++.out") <(norm "$b/clang++.out")
cat "$b/g++.out"
echo "clang: $(grep '^digest=' "$b/clang++.out") (normalized output identical to g++)"
sha256sum --quiet -c "$HERE/inputs.sha256"
