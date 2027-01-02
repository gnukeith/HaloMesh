#!/usr/bin/env bash
# Verify the delivered patch applies forward and reverse to a scratch copy of both pinned trees.
set -euo pipefail
PIN="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
for tree in base candidate; do
  dst="$HERE/scratch/$tree"
  rm -rf "$dst"
  mkdir -p "$dst/runtime/tests"
  cp "$PIN/$tree/runtime/tests/test_runtime.cpp" "$dst/runtime/tests/test_runtime.cpp"
  patch -p1 -s -d "$dst" < "$HERE/y16-tests.patch"
  cmp "$dst/runtime/tests/test_runtime.cpp" "$HERE/patched_test_runtime.cpp"
  patch -p1 -R -s -d "$dst" < "$HERE/y16-tests.patch"
  cmp "$dst/runtime/tests/test_runtime.cpp" "$PIN/$tree/runtime/tests/test_runtime.cpp"
  echo "$tree: forward apply, byte-exact match, reverse apply, byte-exact restore"
done
grep -c '^--- a/' "$HERE/y16-tests.patch" | sed 's/^/files touched: /'
if grep -q 'dspine2.cpp' "$HERE/y16-tests.patch"; then echo "ERROR: production file touched"; exit 1; fi
echo "production file untouched"
