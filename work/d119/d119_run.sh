#!/bin/sh
# d119_run.sh -- apply the zero-fuzz patch to a private copy of the pinned
# candidate, extract production bodies, compile and run the host checks.
#
# usage: sh d119_run.sh <pinned-y09-candidate-root>
set -eu
HERE="$(cd "$(dirname "$0")" && pwd)"
CAND="${1:?usage: sh d119_run.sh <pinned-y09-candidate-root>}"
SCRATCH="$(mktemp -d "$HERE/scratch.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT HUP INT TERM

cp -a "$CAND" "$SCRATCH/candidate"
(
    cd "$SCRATCH/candidate"
    patch -p1 --batch --forward --fuzz=0 < "$HERE/d119_plan_agreement.patch"
)
mkdir -p "$SCRATCH/build"
(
    ulimit -f 16384
    ulimit -v 819200
    taskset -c 8 sh "$HERE/d119_extract_prod.sh" "$SCRATCH/candidate" "$SCRATCH/build"
    taskset -c 8 g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off \
        -I "$SCRATCH/candidate/runtime/src" -I "$SCRATCH/build" \
        "$HERE/d119_plan_agree_host_test.cpp" -o "$SCRATCH/build/d119_plan_agree_host_test"
    taskset -c 8 "$SCRATCH/build/d119_plan_agree_host_test"
    taskset -c 8 g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off \
        "$HERE/d119_earlier_mismatch_probe.cpp" -o "$SCRATCH/build/d119_earlier_mismatch_probe"
    taskset -c 8 "$SCRATCH/build/d119_earlier_mismatch_probe"
    echo "--- patched production source hashes ---"
    cat "$SCRATCH/build/d119_prod_sources.sha256"
    echo "--- patch source hash ---"
    sha256sum "$HERE/d119_plan_agreement.patch"
)
