#!/usr/bin/env bash
# B08 run: one job, core 9, 800 MiB address-space cap, 16 MiB file cap, no network.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="${1:-$ROOT/build/b08_trace}"
MODE="${2:-all}"
ulimit -v 819200
ulimit -f 16384
exec taskset -c 9 "$BIN" "$MODE"