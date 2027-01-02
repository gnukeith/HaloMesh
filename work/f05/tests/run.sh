#!/bin/bash
# F05 blind interaction test. Host only, one job, assigned core, no network.
set -u
W="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$W/patched/kernels/runtime/src"
OUT="$W/build"
mkdir -p "$OUT"
CXX="${CXX:-g++}"
CORE="${F05_CORE:-7}"

echo "== toolchain =="
"$CXX" --version | head -1

echo "== build (C++20, -Wall -Wextra -Werror, no fast-math) =="
"$CXX" -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -I"$SRC" -o "$OUT/f05_interaction_test" "$W/tests/f05_interaction_test.cpp" -lpthread
echo "build ok"

echo "== run on core $CORE =="
taskset -c "$CORE" "$OUT/f05_interaction_test"
rc=$?
echo "exit=$rc"
exit $rc