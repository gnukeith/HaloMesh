#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
Q="$C/compare-v1"
V=${V:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/5" taskset -c 5 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 5" ]]
sha256sum --quiet -c "$HERE/inputs.sha256"
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
python3 -B "$Q/d270/extract.py" "$b"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -I"$b" -I"$Q/d270")
g++ --version | sed -n '1p' > "$b/g++.ver"
g++ "${flags[@]}" "$HERE/ma18.cpp" -o "$b/ma18-g++"
"$b/ma18-g++" freeze "$HERE/frozen.txt"
sha256sum "$HERE/frozen.txt" | cut -d' ' -f1 > "$HERE/frozen.sha256"
(cd "$b" && ./ma18-g++ eval "$HERE/frozen.txt") > "$b/eval.out"
{
    echo "MA18 run: $(cat "$b/g++.ver")"
    echo "frozen_sha256=$(cat "$HERE/frozen.sha256")"
    echo "--- frozen.txt ---"
    cat "$HERE/frozen.txt"
    echo "--- eval ---"
    cat "$b/eval.out"
} > "$HERE/results.txt"
sha256sum --quiet -c "$HERE/inputs.sha256"
echo "OK results.txt"
