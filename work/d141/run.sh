#!/usr/bin/env bash
# D141 replay: verifies pinned inputs, then runs the bounded synthetic CPU cache
# model on assigned core 2 under the exclusive limit lock. Writes only here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CYCLE="/tmp/hm-delivery-study.CoKUaGGX/review/cycle"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$HERE"
ulimit -c 0
ulimit -f 16384
WORK="$(mktemp -d "$HERE/.run.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
echo "== pinned inputs =="
( cd "$CYCLE" && sha256sum -c "$HERE/inputs.sha256" > /dev/null ) && echo "inputs verified (34)"
echo "== run =="
if ! flock -x "$CYCLE/limits/2" taskset -c 2 /usr/bin/time -f 'maxrss=%M KiB elapsed=%e s' \
  python3 "$HERE/cache_model.py" "$CYCLE" "$HERE" > "$WORK/stdout.txt" 2> "$WORK/time.txt"; then
  cat "$WORK/time.txt" >&2
  exit 1
fi
cat "$WORK/time.txt"
cat "$WORK/stdout.txt"
echo "== artifacts =="
sha256sum "$HERE/results.txt" "$HERE/results.json"
if [ -f "$HERE/REPORT.md" ]; then
  ( cd "$HERE" && sha256sum PLAN.md REPORT.md cache_model.py run.sh inputs.sha256 results.txt results.json > manifest.sha256 )
  echo "manifest.sha256 updated"
fi
