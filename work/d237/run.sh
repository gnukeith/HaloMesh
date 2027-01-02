#!/usr/bin/env bash
# D237 witness runner: input hashes, manifests, compile and run under lock/core 5.
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
REVIEW=/tmp/hm-delivery-study.CoKUaGGX/review
Q="$CYCLE/compare-v1"
export TMPDIR="$W/scratch" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
mkdir -p "$TMPDIR"
exec flock -x "$CYCLE/limits/5" taskset -c 5 bash -euc '
    (cd "$1" && sha256sum --quiet -c "$2")
    for d in mf1 mf8 d194 a117; do
        (cd "$3/$d" && sha256sum --quiet -c manifest.sha256)
    done
    tmp=$(mktemp -d "$4/tmp.XXXXXX")
    trap "rm -rf \"$tmp\"" EXIT
    g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
        -fno-fast-math -ffp-contract=off "$5/witness.cpp" -o "$tmp/witness"
    "$tmp/witness"
' _ "$REVIEW" "$W/inputs.sha256" "$Q" "$W/scratch" "$W"
