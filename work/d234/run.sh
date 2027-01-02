#!/usr/bin/env bash
# D234 reproducible offline rehearsal. One core, lock 2, no network/service/hardware.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REVIEW="${1:-/tmp/hm-delivery-study.CoKUaGGX/review}"
CORE=2
LOCK="$REVIEW/cycle/limits/$CORE"

export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE/artifacts/tmp"
ulimit -c 0 -f 16384
mkdir -p "$HERE/artifacts" "$TMPDIR"
cd "$HERE"

echo "== input hashes =="
(cd "$REVIEW" && sha256sum -c --quiet "$HERE/inputs.sha256")
echo "inputs ok"

echo "== rehearsal (lock $CORE, core $CORE) =="
if [ -x /usr/bin/time ]; then
  flock -x "$LOCK" taskset -c "$CORE" /usr/bin/time -f 'elapsed=%e rss_kib=%M' \
    -o "$HERE/artifacts/cost.txt" \
    python3 -B "$HERE/d234_rehearsal.py" --review "$REVIEW" --out "$HERE/artifacts" \
    > "$HERE/artifacts/rehearsal.log" 2>&1
else
  flock -x "$LOCK" taskset -c "$CORE" \
    python3 -B "$HERE/d234_rehearsal.py" --review "$REVIEW" --out "$HERE/artifacts" \
    > "$HERE/artifacts/rehearsal.log" 2>&1
fi
cat "$HERE/artifacts/rehearsal.log"
[ -f "$HERE/artifacts/cost.txt" ] && cat "$HERE/artifacts/cost.txt"
echo "done"
