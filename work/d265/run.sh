#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
here=$PWD
ROOT=/tmp/hm-delivery-study.CoKUaGGX/review
V="$ROOT/reference-v8/kernels"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/9
ulimit -c 0 2>/dev/null || true
ulimit -f 16384 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$here"

verify_inputs() {
    (cd "$ROOT" && sha256sum -c --quiet "$here/inputs.sha256")
}

verify_inputs || exit 1
patch --dry-run -p1 -d "$V" < tree_plan_abi.patch >/dev/null || {
    echo "tree_plan_abi.patch dry-run failed" >&2
    exit 1
}

rm -f d265 results.txt
flock -x "$LOCK" taskset -c 9 g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off d265.cpp -o d265 || exit 1

set +e
flock -x "$LOCK" taskset -c 9 ./d265 > results.txt
rc=$?
set -e
rm -f d265
verify_inputs || rc=1
exit "$rc"
