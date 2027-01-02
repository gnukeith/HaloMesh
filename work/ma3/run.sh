#!/usr/bin/env bash
# A3 reproducible command. One core, one job, exclusive lock, bounded files.
# No model, no hardware, no network, no services.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/out"
TMP="$HERE/tmp"
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4
mkdir -p "$OUT" "$TMP"
export TMPDIR="$TMP"
export PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
ulimit -f 16384
ex() { flock -x "$LOCK" taskset -c 4 "$@"; }

ex g++ -O2 -std=c++20 -Wall -Wextra -o "$OUT/a3" "$HERE/src/a3_main.cpp"
ex /usr/bin/time -v "$OUT/a3" > "$OUT/a3.log" 2> "$OUT/a3.time" || {
  echo "a3 exited nonzero"; tail -40 "$OUT/a3.log"; exit 1; }
cat "$OUT/a3.log"
grep -E "Maximum resident|Elapsed" "$OUT/a3.time" || true
# Second process, same inputs: the state hash and every decision must repeat.
ex "$OUT/a3" > "$OUT/a3.repeat.log" 2>&1
cmp -s "$OUT/a3.log" "$OUT/a3.repeat.log" && echo "repeat run: byte-identical log" \
  || { echo "repeat run DIFFERS"; exit 1; }
( cd "$OUT" && sha256sum a3 a3.log a3.repeat.log ../src/*.hpp ../src/*.cpp ../PLAN.md ../REPORT.md ../run.sh > SHA256SUMS )
echo
cat "$OUT/SHA256SUMS"
