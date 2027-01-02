#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD"
build=$(mktemp -d ./build.XXXXXXXX)
trap 'rm -rf -- "$build"' EXIT
k="${1:?pass absolute review directory}/reference-v8/kernels"
d="$1/d52-sampling"
src="$k/runtime/src"
flags=(-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -fexcess-precision=standard -mfpmath=sse -ffunction-sections -fdata-sections
       -I"$src" -I"$k/runtime/include" -I"$k/include" -I"$k/transport/include")
taskset -c 3 g++ "${flags[@]}" "$d/test_sampling.cpp" -o "$build/d52"
taskset -c 3 "$build/d52" | grep '^summary'
# Use the reference host definitions without building HIP or transport.
{
    echo 'namespace hmrt {'
    sed -n '/^static uint64_t mix64(/,/^}/p; /^Rng filtered_rng(/,/^}/p' "$src/forward.cpp"
    sed -n '/^SpecVerifyPlan spec_verify_plan(/,/^}/p' "$src/spec.cpp"
    echo '}'
} > "$build/native.inc"
sed -n '/^hm_engine_status_t sample_row(/,/^}/p' "$src/forward.cpp" > "$build/sample_row.inc"
taskset -c 3 g++ "${flags[@]}" -I"$build" coupling.cpp "$src/math.cpp" \
    -Wl,--gc-sections -o "$build/coupling"
taskset -c 3 "$build/coupling"
