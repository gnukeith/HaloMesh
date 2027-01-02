#!/bin/bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
Q="${Q:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1}"
PINNED="${PINNED:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/md4}"
LIMIT="${LIMIT:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3}"
CORE="${CORE:-3}"
ARTIFACTS="${ARTIFACTS:-$HERE/artifacts}"

mkdir -p "$ARTIFACTS" "$HERE/tmp"
cleanup_tmp() { rmdir "$HERE/tmp" 2>/dev/null || true; }
trap cleanup_tmp EXIT

ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
export TMPDIR="$HERE/tmp"

flock -x "$LIMIT" taskset -c "$CORE" \
  python3 -B "$HERE/integration_check.py" \
  --q "$Q" --pinned "$PINNED" --artifacts "$ARTIFACTS"
