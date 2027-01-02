#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -S -c 0
fs=$(ulimit -Sf)
if [[ "$fs" == unlimited || "$fs" -gt 16384 ]]; then ulimit -S -f 16384; fi
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export TMPDIR="$here" PYTHONDONTWRITEBYTECODE=1
review=${REVIEW_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$review/cycle/limits/1" taskset -c 1 bash "$here/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 1"* ]]
(cd "$review" && sha256sum --quiet -c "$here/inputs.sha256")
(cd "$review/cycle/pinned/c19" && sha256sum --quiet -c manifest.sha256)
(cd "$review/cycle/pinned/c20" && sha256sum --quiet -c manifest.sha256)
b=$(mktemp -d "$here/.build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
ulimit -S -v unlimited 2>/dev/null || true
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
g++ --version | sed -n '1p'
g++ "${flags[@]}" d252.cpp -o "$b/g++"
ulimit -S -v 460800
/usr/bin/time -f 'HOST_WALL %e s MAX_RSS %M KiB' "$b/g++" > "$b/g++.out"
ulimit -S -v unlimited
cmp "$b/g++.out" results.txt
echo 'g++ release output identical to results.txt'
if command -v clang++ >/dev/null 2>&1; then
    clang++ --version | sed -n '1p'
    clang++ "${flags[@]}" d252.cpp -o "$b/clang++"
    ulimit -S -v 460800
    "$b/clang++" > "$b/clang++.out"
    ulimit -S -v unlimited
    cmp "$b/g++.out" "$b/clang++.out"
    echo 'g++/clang++ release identical'
fi
echo 'all checks OK'
