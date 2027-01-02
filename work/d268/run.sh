#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
if ! ulimit -f 16384 2>/dev/null; then ulimit -f 8192 2>/dev/null || true; fi
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/0" taskset -c 0 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 0" ]]
(cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
CYCLE="$C" python3 extract.py "$b"
Y="$C/pinned/y21/candidate"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -pthread -I"$b" -I"$Y/runtime/src" -I"$Y/runtime/include" -I"$Y/include" -I"$Y/hip"
       -I"$Y/transport/include")
for cc in g++ clang++; do
    "$cc" --version | sed -n '1p'
    "$cc" "${flags[@]}" "$HERE/d268.cpp" -o "$b/d268-$cc"
    timeout 180s stdbuf -oL "$b/d268-$cc" > "$b/$cc.out"
done
norm() {
    sed -E \
      -e 's/[0-9]+\.[0-9]+/F/g' \
      -e 's/timeout=[0-9]+us/timeout=Xus/g' \
      -e 's/wall= *[0-9]+us/wall=Xus/g' \
      -e 's/\(wall=[0-9]+us/(wall=Xus/g' \
      -e 's/\(wall_us=[0-9]+/(wall_us=F/g' \
      -e 's/ +/ /g' "$1"
}
diff -u <(norm "$b/g++.out") <(norm "$b/clang++.out")
cat "$b/g++.out" > "$HERE/results.txt"
echo "clang: $(grep '^digest=' "$b/clang++.out") (normalized output identical to g++)"
(
    set +e
    "$b/d268-g++" --serial-draw-test > "$HERE/draw_witness.txt" 2>&1
    wrc=$?
    "$b/d268-clang++" --serial-draw-test > "$b/clang-witness.txt" 2>&1
    set -e
    diff -u "$HERE/draw_witness.txt" "$b/clang-witness.txt"
    cat "$HERE/draw_witness.txt"
    if [[ $wrc -ne 1 ]]; then echo "unexpected witness rc=$wrc"; exit 1; fi
)
(cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
