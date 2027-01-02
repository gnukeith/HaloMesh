#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
Q="$CYCLE/compare-v1"
H="$CYCLE/../reference-v8/control-plane"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD"
ulimit -c 0
ulimit -f 16384
exec flock -x "$CYCLE/limits/0" taskset -c 0 bash -c '
set -euo pipefail
tmp=$(mktemp -d "$TMPDIR/applycheck.XXXXXX")
trap "rm -rf -- \"$tmp\"" EXIT
mkdir -p "$tmp/H/src" "$tmp/H-MB8/src" "$tmp/H-MB8/tests"
cp "$1/src/ffi.rs" "$tmp/H/src/ffi.rs"
cp "$1/src/ffi.rs" "$tmp/H-MB8/src/ffi.rs"
patch -d "$tmp/H" -p1 --batch --fuzz=0 < d258-runtime-repair.patch
patch -d "$tmp/H-MB8" -p1 --batch --fuzz=0 < "$2/d251b-ready/mb8-cohort-finish.patch"
patch -d "$tmp/H-MB8" -p1 --batch --fuzz=0 < d258-runtime-repair.patch
patch -d "$tmp/H-MB8" -p1 --batch --fuzz=0 < d258-test.patch
cmp -s "$tmp/H-MB8/tests/d258_prefix_expiry_lifecycle.rs" d258_prefix_expiry_lifecycle.rs
(cd "$tmp" && sha256sum H/src/ffi.rs H-MB8/src/ffi.rs)
echo "D258 APPLY CHECK OK: runtime patch on H and H+MB8, test patch additive"
' _ "$H" "$Q"
