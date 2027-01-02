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
    exec flock -x "$review/cycle/limits/9" taskset -c 9 bash "$here/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 9"* ]]
(cd "$review" && sha256sum --quiet -c "$here/inputs.sha256")
(cd "$review/cycle/pinned/c21" && sha256sum --quiet -c manifest.sha256)
(cd "$review/cycle/compare-v1/d298" && sha256sum --quiet -c manifest.sha256)
b=$(mktemp -d "$here/.build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
python3 extract_peer_chain.py "$review/cycle" "$b/peer_chain.inc"
cmp "$b/peer_chain.inc" peer_chain.inc
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
g++ --version | sed -n '1p'
g++ "${flags[@]}" -I"$b" d316.cpp -o "$b/d316.gpp"
ulimit -S -v 460800
/usr/bin/time -f 'PEER_WALL %e s MAX_RSS %M KiB' "$b/d316.gpp" > "$b/gpp.out"
ulimit -S -v unlimited
cmp "$b/gpp.out" results.txt
echo 'd316 g++ release output identical to results.txt'
if command -v clang++ >/dev/null 2>&1; then
    clang++ --version | sed -n '1p'
    clang++ "${flags[@]}" -I"$b" d316.cpp -o "$b/d316.clang"
    ulimit -S -v 460800
    "$b/d316.clang" > "$b/clang.out"
    ulimit -S -v unlimited
    cmp "$b/gpp.out" "$b/clang.out"
    echo 'd316 g++/clang++ release identical'
fi
C21="$review/cycle/pinned/c21/candidate"
g++ "${flags[@]}" -I"$C21/include" -I"$C21/runtime/include" -I"$C21/hip" \
    -I"$C21/runtime/src" -I"$C21/transport/include" test_split_peer_chain.cpp -o "$b/fit"
ulimit -S -v 460800
fit_out=$("$b/fit")
ulimit -S -v unlimited
echo "$fit_out"
[[ "$fit_out" == *"checks=22 fails=0 PASS"* ]]
# Preserve D298's untouched 147 controls on the same locked core.
g++ "${flags[@]}" "$review/cycle/compare-v1/d298/d298.cpp" -o "$b/d298"
ulimit -S -v 460800
/usr/bin/time -f 'D298_WALL %e s MAX_RSS %M KiB' "$b/d298" > "$b/d298.out"
ulimit -S -v unlimited
cmp "$b/d298.out" "$review/cycle/compare-v1/d298/results.txt"
echo 'D298 preserved: 147/147 controls identical'
echo 'all D316 checks OK'
