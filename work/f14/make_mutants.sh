#!/usr/bin/env bash
# Build negative-control mutants of the F14 header. Each mutant injects one
# defect; the F14 test must fail on it. A mutant whose replacement did not apply
# is reported, never silently used.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/f14/runtime/src/spec_telemetry.hpp"
OUT="$ROOT/out/mutants"
rm -rf "$OUT"; mkdir -p "$OUT"
python3 "$ROOT/mutate.py" "$SRC" "$OUT"