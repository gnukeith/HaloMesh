#!/bin/sh
# Build d05.patch: the cumulative source change against reference-v8.
set -e
cd "$(dirname "$0")/.."
V8=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
: > d05.patch
for f in hip/linear.hip runtime/src/runtime_internal.hpp runtime/src/runtime_ops.hip \
         runtime/src/forward.cpp runtime/src/workspace.cpp runtime/src/prefix.cpp \
         runtime/tests/test_runtime.cpp; do
  diff -u --label "a/$f" --label "b/$f" "$V8/$f" "proto/$f" >> d05.patch || true
done
diff -u --label /dev/null --label b/hip/engram_operand.hpp /dev/null proto/hip/engram_operand.hpp \
  >> d05.patch || true
wc -l d05.patch
