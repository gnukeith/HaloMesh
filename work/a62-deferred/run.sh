#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
export TMPDIR="$PWD"
build=$(mktemp -d ./build.XXXXXXXX)
trap 'rm -rf -- "$build"' EXIT
k="${1:?pass absolute review directory}/reference-v8/kernels"
src="$k/runtime/src"
# Compile only host definitions. Reuse A61's rank-aware CPU adapters verbatim.
{
  echo 'namespace hmrt {'
  sed -n '/^static uint64_t mix64(/,/^}/p; /^Rng filtered_rng(/,/^}/p' "$src/forward.cpp"
  echo '}'
} > "$build/native.inc"
sed -n '/^hm_engine_status_t sample_row(/,/^}/p' "$src/forward.cpp" > "$build/sample_row.inc"
{
  sed -n '/^Key ledger(/,/^}/d; 1,/^void objections()/ { /^void objections()/!p; }; /^namespace full {/,/^void compare()/ { /^void compare()/!p; }' "$1/a61-coupling/coupling.cpp"
  echo '}'
} > "$build/host.inc"
taskset -c 3 timeout 90 g++ -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math \
  -ffp-contract=off -fexcess-precision=standard -mfpmath=sse -ffunction-sections -fdata-sections \
  -I"$src" -I"$k/runtime/include" -I"$k/include" -I"$k/transport/include" -I"$build" \
  experiment.cpp "$src/math.cpp" -Wl,--gc-sections -o "$build/check"
taskset -c 3 timeout 180 "$build/check"
