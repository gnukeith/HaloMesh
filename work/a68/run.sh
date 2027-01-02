#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
if [[ $(taskset -pc $$) != *": 7" ]]; then exec taskset -c 7 bash ./run.sh "$@"; fi
base=${1:?pass review directory}
patchfile=$base/cycle/d66_profile_delta_vs_v8.patch
echo "0f7460b8335fbbe0a6ed13563fa0e93e071f9234f278c619b1477bd4df4a4a5d  $patchfile" | sha256sum -c -
scratch=$(mktemp -d "$PWD/run.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR=$scratch
cp -R "$base/reference-v8" "$scratch/ref"
patch --batch --fuzz=0 -d "$scratch/ref" -p1 < "$patchfile"
rt=$scratch/ref/kernels/runtime
# Only build the CPU fake test. Configure the full, unedited CMake project
# with empty archive placeholders for unused device and transport link inputs.
touch "$scratch/unused.a"
cmake -S "$rt" -B "$scratch/build" -DHIPCC=/bin/false -DAMD_HIP64="$scratch/unused.a" \
    -DIBVERBS="$scratch/unused.a" -DHALOMESH_KERNEL_ARCHIVE="$scratch/unused.a" \
    -DHALOMESH_TRANSPORT_ARCHIVE="$scratch/unused.a"
cmake --build "$scratch/build" -j1 --target test_step_profile
ctest --test-dir "$scratch/build" --no-tests=error -R '^test_step_profile$' -V
# Extract the actual wrapper, scope, zero-row exit, and finalization path.
# The pinned digest and exact context ensure this tests the assigned revision.
sed -n '1230,1238p' "$rt/src/runtime_internal.hpp" > "$scratch/graph.inc"
sed -n '1552,1555p' "$rt/src/runtime_internal.hpp" > "$scratch/access.inc"
sed -n '2080,2130p' "$rt/src/engine.cpp" > "$scratch/wrapper.inc"
sed -n '2869,2879p;3002p;3159,3178p' "$rt/src/forward.cpp" > "$scratch/forward.inc"
sed -n '2487,2489p' "$rt/src/engine.cpp" > "$scratch/worker.inc"
sed -n '1229,1236p' "$base/reference-v8/kernels/runtime/src/runtime_internal.hpp" > "$scratch/base.inc"
sed -n '20,22p' "$rt/src/forward.cpp" > "$scratch/replay.inc"
sed -n '2031,2052p' "$rt/src/forward.cpp" > "$scratch/warm.inc"
sed -n '2244,2273p' "$rt/src/forward.cpp" > "$scratch/cp.inc"
clang++ -std=c++20 -Wall -Wextra -Werror -pedantic -fno-fast-math -ffp-contract=off \
    -fsanitize=undefined -fno-sanitize-recover=all -pthread -I"$rt/src" -I"$scratch" \
    check.cpp -o "$scratch/check"
"$scratch/check"
