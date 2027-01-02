#!/usr/bin/env bash
# CPU-only reproducer for d100. Usage:
#   HM_CYCLE_DIR=/path/to/review/cycle bash run.sh
#   or: bash run.sh /path/to/telemetry-kernels/runtime/src
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -ge 1 ]]; then
    SRC="$1"
elif [[ -n "${HM_CYCLE_DIR:-}" ]]; then
    SRC="$HM_CYCLE_DIR/frontier-review/telemetry-kernels/runtime/src"
else
    echo "usage: HM_CYCLE_DIR=... bash run.sh (or pass runtime/src path)" >&2
    exit 2
fi
TMP="$(mktemp -d "$PWD/.build.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
(
    ulimit -f 16384
    ulimit -v 460800
    timeout 60s taskset -c 3 g++ -std=c++20 -O2 -Wall -Wextra -Werror \
        lifecycle_fsm.cpp -o "$TMP/lifecycle_fsm"
    timeout 30s taskset -c 3 "$TMP/lifecycle_fsm"
    timeout 60s taskset -c 3 g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread \
        -I"$SRC" telemetry_overlap_probe.cpp -o "$TMP/telemetry_overlap_probe" \
        -Wl,--wrap=send
    timeout 30s taskset -c 3 "$TMP/telemetry_overlap_probe"
)
