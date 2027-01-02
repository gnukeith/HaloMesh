#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
export TMPDIR="$HERE" PYTHONDONTWRITEBYTECODE=1
C=${CYCLE:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle}
if [[ ${1:-} != locked ]]; then
    exec flock -x "$C/limits/1" taskset -c 1 bash "$HERE/run.sh" locked
fi
[[ $(taskset -pc $$) == *": 1" ]]
(cd "$C/pinned/y21" && sha256sum -c --quiet manifest.sha256)
(cd "$C/compare-v1/d161" && sha256sum -c --quiet manifest.sha256)
(cd "$C/compare-v1/mb4" && sha256sum -c --quiet manifest.sha256)
(cd "$C/compare-v1/d225" && sha256sum -c --quiet manifest.sha256)
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
for arm in ${D269_ARMS:-orig mb4 new}; do
    python3 extract.py "$arm" "$b/$arm" >/dev/null
    src="$b/$arm"
    root="$C/pinned/y21/candidate"
    if [[ $arm != orig ]]; then root="$HERE/$arm"; fi
    for cc in g++ clang++; do
        "$cc" --version | sed -n '1p'
        "$cc" -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
            -ffp-contract=off -pthread \
            -I"$b/$arm" -I"$root/runtime/src" -I"$root/runtime/include" -I"$root/include" \
            -I"$root/hip" -I"$root/transport/include" \
            d269.cpp -o "$b/d269-$arm-$cc"
        timeout 120s stdbuf -oL "$b/d269-$arm-$cc" "$arm" > "$b/$arm-$cc.out"
    done
    norm() {
        sed -E \
          -e 's/wall= *[0-9]+us/wall=Xus/g' \
          -e 's/host_median rows=64 k=1024 y20=[0-9.]+us base=[0-9.]+us ratio=[0-9.]+x/host_median=.../' \
          -e 's/total3= *[0-9.]+us/total3=Xus/g' \
          -e 's/per_step_rank= *[0-9.]+us/per_step_rank=Xus/g' \
          -e 's/per_step= *[0-9.]+us/per_step=Xus/g' \
          -e 's/gate_ns_total3=[0-9.]+/gate_ns_total3=X/' \
          -e 's/hybrid_ns_total3=[0-9.]+/hybrid_ns_total3=X/' \
          -e 's/total= *[0-9.]+us/total=Xus/' "$1"
    }
    diff -u <(norm "$b/$arm-g++.out") <(norm "$b/$arm-clang++.out")
    cp "$b/$arm-g++.out" "results-$arm-g++.txt"
    cp "$b/$arm-clang++.out" "results-$arm-clang++.txt"
    echo "== $arm: g++ and clang++ normalized logs identical"
    grep -E '^(d269_metrics|digest=)' "results-$arm-g++.txt"
    grep -E '^(d269_metrics|digest=)' "results-$arm-clang++.txt"
done
