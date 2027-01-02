#!/usr/bin/env bash
# mb4 group-gate harness: verify inputs, extract, build both compilers, run every arm.
# One core, one job, exclusive lock 4, bounded scratch and file size.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V8=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
LOCK="$CYCLE/limits/4"
export V8 CAND="$ROOT/scratch/src"
export PYTHONDONTWRITEBYTECODE=1
cd "$ROOT"
umask 077
ulimit -c 0
ulimit -f 16384
ulimit -v 1300000
export TMPDIR="$ROOT"
mkdir -p build
: > results.txt
{
    echo "== inputs"
    ( cd "$CYCLE/pinned/y12" && sha256sum -c manifest.sha256 > /dev/null ) && echo "pinned/y12 manifest OK"
    for f in runtime/src/spec.cpp runtime/src/runtime_internal.hpp runtime/src/engine.cpp runtime/src/dspine2.cpp; do
        printf '%s  V/%s\n' "$(sha256sum < "$V8/$f" | cut -d' ' -f1)" "$f"
    done
} >> results.txt
arms=("$@")
if [ ${#arms[@]} -eq 0 ]; then arms=(base cand digest noterminal stale noorder ready); fi
for arm in "${arms[@]}"; do
    dir="$ROOT/build/$arm"
    rm -rf "$dir"
    mkdir -p "$dir"
    python3 -IB extract.py "$arm" "$dir"
    src="$V8"
    if [ "$arm" != base ]; then src="$CAND"; fi
    for cc in g++ clang++; do
        echo "== build $arm $cc" >> results.txt
        if ! flock -x "$LOCK" taskset -c 4 "$cc" -std=c++20 -O2 -Wall -Wextra -Werror -pthread \
            -fno-fast-math -ffp-contract=off -fvisibility=hidden \
            -I "$dir" -I "$src/runtime/src" -I "$src/runtime/include" -I "$src/include" \
            -I "$src/transport/include" -I "$src/hip" \
            gate_host.cpp -o "$dir/host-$cc" >> results.txt 2>&1; then
            echo "BUILD FAIL $arm $cc" >> results.txt
            exit 1
        fi
        echo "== run $arm $cc" >> results.txt
        flock -x "$LOCK" taskset -c 4 /usr/bin/time -f "peak_rss_kb=%M" timeout 600s stdbuf -oL \
            "$dir/host-$cc" "$arm" > "results-$arm-$cc.txt" 2> "time-$arm-$cc.txt" || echo "run exit $?" >> results.txt
        tail -n 1 "time-$arm-$cc.txt" >> results.txt
    done
    if cmp -s "results-$arm-g++.txt" "results-$arm-clang++.txt"; then
        echo "== $arm: g++ and clang++ logs identical" >> results.txt
    else
        echo "== $arm: COMPILER LOGS DIFFER" >> results.txt
    fi
    tail -n 1 "results-$arm-g++.txt" >> results.txt
done
sha256sum PLAN.md REPORT.md candidate.patch extract.py gate_host.cpp run.sh results.txt \
    results-*-g++.txt scratch/src/runtime/src/dspine2_group_gate.hpp \
    scratch/src/runtime/src/spec.cpp scratch/src/runtime/src/runtime_internal.hpp > manifest.sha256
