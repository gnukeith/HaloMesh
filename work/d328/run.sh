#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/8" taskset -c 8 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 8" ]]

for d in "$C/compare-v1/d325" "$C/compare-v1/d269" "$C/compare-v1/d305" \
         "$C/compare-v1/p10" "$C/pinned/mb4" "$C/pinned/y21" \
         "$C/pinned/y23" "$C/pinned/y24"; do
    (cd "$d" && sha256sum -c --quiet manifest.sha256)
done
if [[ -f "$HERE/inputs.sha256" ]]; then (cd "$C" && sha256sum -c --quiet "$HERE/inputs.sha256"); fi
if [[ -f "$HERE/local.sha256" ]]; then sha256sum -c --quiet "$HERE/local.sha256"; fi

b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT

candroot="$b/candroot"
cp -a "$C/pinned/y24/candidate" "$candroot"
(cd "$candroot" && patch -s -p1 --dry-run --fuzz=0 < "$HERE/candidate.patch" && \
    patch -s -p1 --fuzz=0 < "$HERE/candidate.patch")

for arm in base cand; do
    if [[ $arm == cand ]]; then
        D328_ROOT="$candroot" python3 -B extract.py "$arm" "$b/$arm" >/dev/null
        root="$candroot"
    else
        python3 -B extract.py "$arm" "$b/$arm" >/dev/null
        root="$C/pinned/y24/candidate"
    fi
    for cc in g++ clang++; do
        "$cc" --version | sed -n '1p' > "$b/$arm-$cc.ver"
        "$cc" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
            -ffp-contract=off -pthread \
            -I"$b/$arm" -I"$root/runtime/src" -I"$root/runtime/include" -I"$root/include" \
            -I"$root/hip" -I"$root/transport/include" \
            "$HERE/d328.cpp" -o "$b/d328-$arm-$cc"
        timeout 120s stdbuf -oL "$b/d328-$arm-$cc" "$arm" > "$b/$arm-$cc.out"
    done
    norm() { sed -E -e 's/wall= *[0-9]+us/wall=Xus/g' "$1"; }
    diff -u <(norm "$b/$arm-g++.out") <(norm "$b/$arm-clang++.out")
    {
        echo "# arm=$arm built: $(cat "$b/$arm-g++.ver") / $(cat "$b/$arm-clang++.ver")"
        echo "# g++ and clang++ normalized logs identical"
        norm "$b/$arm-g++.out"
    } > "$HERE/results-$arm.txt"
    echo "== arm=$arm g++/clang++ identical"
    grep -E '^(CASE|DIRECT|H |digest=)' "$HERE/results-$arm.txt" | tail -8
    "$b/d328-$arm-g++" "$arm" cost > "$HERE/cost-$arm.txt"
done

if [[ -f "$HERE/inputs.sha256" ]]; then (cd "$C" && sha256sum -c --quiet "$HERE/inputs.sha256"); fi
if [[ -f "$HERE/local.sha256" ]]; then sha256sum -c --quiet "$HERE/local.sha256"; fi
echo COMPLETE
