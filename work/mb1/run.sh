#!/usr/bin/env bash
# mb1 reproducible replay. Development CPU only, one core, one job, no network.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/work/mb1"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2
CORE=2

mkdir -p "$OUT/tmp"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUT/tmp"

run() { flock -x "$LOCK" taskset -c "$CORE" "$@"; }

run gcc -O2 -std=c11 -Wall -Wextra -o "$OUT/replay" "$OUT/replay.c"
run "$OUT/replay" --selftest | tee "$OUT/selftest.txt"
run "$OUT/replay"           | tee "$OUT/run-all.txt"
sha256sum "$OUT/PLAN.md" "$OUT/REPORT.md" "$OUT/replay.c" "$OUT/replay" \
  "$OUT/selftest.txt" "$OUT/run-all.txt" > "$OUT/SHA256SUMS"
cat "$OUT/SHA256SUMS"