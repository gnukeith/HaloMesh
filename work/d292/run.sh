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
    exec flock -x "$C/limits/0" taskset -c 0 bash "$HERE/run.sh" locked "$@"
fi
shift
MODE=${1:-eval}
[[ $(taskset -pc $$) == *": 0" ]]
if [[ -f "$HERE/inputs.sha256" ]]; then
    (cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
fi
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
CYCLE="$C" python3 "$C/compare-v1/d268/extract.py" "$b" >/dev/null
Y="$C/pinned/y21/candidate"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -pthread -I"$b" -I"$C/compare-v1/d268" -I"$C/compare-v1/d270"
       -I"$Y/runtime/src" -I"$Y/runtime/include" -I"$Y/include" -I"$Y/hip"
       -I"$Y/transport/include")
if [[ "$MODE" == "freeze" ]]; then
    g++ --version | sed -n '1p'
    g++ "${flags[@]}" "$HERE/d292.cpp" -o "$b/d292-freeze"
    (ulimit -v 460800; timeout 180s stdbuf -oL "$b/d292-freeze" --freeze "$HERE/frozen.txt")
    sha256sum "$HERE/frozen.txt"
    exit 0
fi
(cd "$HERE" && sha256sum --quiet -c frozen.sha256)
for cc in g++ clang++; do
    "$cc" --version | sed -n '1p'
    "$cc" "${flags[@]}" "$HERE/d292.cpp" -o "$b/d292-$cc"
    (ulimit -v 460800; timeout 180s stdbuf -oL "$b/d292-$cc" --eval "$HERE/frozen.txt" \
        > "$b/$cc.out")
done
norm() {
    sed -E \
      -e 's/[0-9]+\.[0-9]+/F/g' \
      -e 's/ +/ /g' "$1"
}
diff -u <(norm "$b/g++.out") <(norm "$b/clang++.out")
cat "$b/g++.out" > "$HERE/results.txt"
echo "clang: $(grep '^digest=' "$b/clang++.out") (normalized output identical to g++)"
if [[ -f "$HERE/inputs.sha256" ]]; then
    (cd "$C" && sha256sum --quiet -c "$HERE/inputs.sha256")
fi
(cd "$HERE" && sha256sum --quiet -c frozen.sha256)
