#!/bin/sh
# Rebuild the patch in a private scratch dir under work/d87 and run the host detector on core 9.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REF=${REF:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels}
PATCH=${PATCH:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/d04/d04.patch}
TMP="$ROOT/.tmp-run"
rm -rf "$TMP"
trap 'rm -rf "$TMP"' EXIT HUP INT TERM
mkdir -p "$TMP/kernels/hip" "$TMP/kernels/include" "$TMP/kernels/runtime/src"
for f in hip/linear.hip include/halomesh_kernels.h runtime/src/forward.cpp \
         runtime/src/prefix.cpp runtime/src/runtime_internal.hpp \
         runtime/src/runtime_ops.hip runtime/src/workspace.cpp; do
    cp "$REF/$f" "$TMP/kernels/$f"
done
patch -s -p1 -d "$TMP/kernels" < "$PATCH"
printf 'd04.patch SHA256 %s\n' "$(sha256sum "$PATCH" | cut -d' ' -f1)"
printf 'engram_operand.hpp SHA256 %s\n' "$(sha256sum "$TMP/kernels/hip/engram_operand.hpp" | cut -d' ' -f1)"
g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -o "$TMP/detector" "$ROOT/detector.cpp" \
    -I"$TMP/kernels/hip" -I"$REF/hip"
(ulimit -v 524288; exec taskset -c 9 "$TMP/detector")
