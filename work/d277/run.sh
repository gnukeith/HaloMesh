#!/usr/bin/env bash
# D277 reproduce: host CPU only, lock/core 1, one job, no network or device.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
ulimit -f 16384 2>/dev/null || ulimit -f "$(ulimit -Hf)"
ulimit -v 665600 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
root=$PWD
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/1"
if [[ ${D277_LOCK_FALLBACK:-0} == 1 ]]; then
    # Explicit fallback only when limits/1 is held by a deadlocked other job.
    L="$PWD/.d277_private.lock"
    echo "WARNING using explicit private lock fallback; shared limits/1 unavailable" >&2
fi
if [[ ${1:-} != locked ]]; then
    exec flock -x "$L" taskset -c 1 bash run.sh locked
fi
[[ $(taskset -pc $$) == *": 1" ]]
Q="$C/compare-v1"
V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
R=/tmp/hm-delivery-study.CoKUaGGX/review
(cd "$R" && sha256sum -c --quiet "$root/inputs.sha256")
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
mkdir -p "$b/vcheck/runtime/src"
cp "$V/runtime/src/runtime_internal.hpp" "$V/runtime/src/engine.cpp" \
   "$V/runtime/src/forward.cpp" "$b/vcheck/runtime/src/"
{
  echo "D265 tree_plan_abi.patch dry-run on private V runtime/src copy:"
  (cd "$b/vcheck" && patch -p1 --dry-run < "$Q/d265/tree_plan_abi.patch")
  echo "D255 v_state_interface.patch is not merged here: its include/halomesh_engine.h hunk is outside D277 allowed input set (V/runtime/src, V/hip/attention*); D255 report already dry-ran it."
} > patch_merge.txt
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -I. -I"$Q/d265" -I"$Q/d228" -I"$Q/d255")
start_ns=$(date +%s%N)
g++ "${flags[@]}" d277.cpp -o "$b/d277"
end_ns=$(date +%s%N)
compile_ns=$((end_ns - start_ns))
set +e
/usr/bin/time -f 'process_elapsed_s=%e maxrssKiB=%M' "$b/d277" > results.txt 2> timing.txt
rc=$?
set -e
if [[ $rc -ne 0 ]]; then
    cat timing.txt >&2
    exit "$rc"
fi
{
    echo "compile_ns=$compile_ns"
    echo "patch_merge_d265=dry_run_exact"
} >> timing.txt
(cd "$R" && sha256sum -c --quiet "$root/inputs.sha256")
rm -rf __pycache__ .d277_private.lock
if [[ -f REPORT.md ]]; then
    sha256sum PLAN.md REPORT.md d277.cpp partitioner.hpp run.sh inputs.sha256 \
        results.txt timing.txt patch_merge.txt > manifest.sha256
fi
tail -3 results.txt
