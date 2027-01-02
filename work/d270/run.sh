#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/2" taskset -c 2 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 2" ]]
sha256sum --quiet -c "$HERE/inputs.sha256"
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
python3 -B extract.py "$b"
V=${V:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels}
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -I"$b" -I"$HERE")
for cc in g++ clang++; do
    "$cc" --version | sed -n '1p' > "$b/$cc.ver"
    "$cc" "${flags[@]}" "$HERE/d270.cpp" -o "$b/d270-$cc"
done
"$b/d270-g++" freeze "$b/frozen.txt"
cmp "$b/frozen.txt" "$HERE/frozen.txt"
fsha=$(sha256sum "$b/frozen.txt" | cut -d' ' -f1)
(cd "$b" && ./d270-g++ eval frozen.txt) > "$b/g++.out"
(cd "$b" && ./d270-clang++ eval frozen.txt) > "$b/clang++.out"
diff -u "$b/g++.out" "$b/clang++.out"
python3 -B analyze.py "$b/g++.out" > "$b/analysis.txt"
{
    echo "D270 run: $(cat "$b/g++.ver") / $(cat "$b/clang++.ver")"
    echo "frozen_sha256=$fsha frozen_lines=$(wc -l < "$b/frozen.txt")"
    echo "--- raw eval (g++ == clang++ byte-identical) ---"
    cat "$b/g++.out"
    cat "$b/analysis.txt"
} > "$HERE/results.txt"
sha256sum --quiet -c "$HERE/inputs.sha256"
