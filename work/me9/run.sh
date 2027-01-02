#!/usr/bin/env bash
# me9 - rerun the binding validator under the assigned core, lock and limits.
# Writes only inside work/me9 (report.json and synth/*.gguf).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export TMPDIR="$ROOT/work/me9"
cd "$ROOT"

ulimit -c 0 -f 16384
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 \
  taskset -c 11 python3 work/me9/bindcheck.py --out work/me9/report.json
sha256sum work/me9/report.json