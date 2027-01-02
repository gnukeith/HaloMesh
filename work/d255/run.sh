#!/usr/bin/env bash
# D255 reproduce: host CPU only, lock/core 4, one job, no network or device.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
ulimit -f 16384 2>/dev/null || ulimit -f "$(ulimit -Hf)"
ulimit -v 665600 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
root=$PWD
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/4"
if [[ ${1:-} != locked ]]; then
    exec flock -x "$L" taskset -c 4 bash run.sh locked
fi
[[ $(taskset -pc $$) == *": 4" ]]
Q="$C/compare-v1"
V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
sha256sum -c --quiet inputs.sha256
for d in d228 d229 ma13 d197 a154; do
    (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
python3 bind.py "$V" > "$b/pins.hpp"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -I. -I"$Q/d228" -I"$Q/d229" -I"$b")
start_ns=$(date +%s%N)
g++ "${flags[@]}" d255.cpp -o "$b/d255"
end_ns=$(date +%s%N)
compile_ns=$((end_ns - start_ns))
mkdir -p "$b/vcheck/include" "$b/vcheck/runtime/src" "$b/vcheck/hip"
cp "$V/include/halomesh_engine.h" "$b/vcheck/include/"
cp "$V/runtime/src/runtime_internal.hpp" "$b/vcheck/runtime/src/"
cp "$V/hip/attention.hip" "$b/vcheck/hip/"
(cd "$b/vcheck" && patch -p1 --dry-run -F0 < "$root/v_state_interface.patch" > /dev/null)
set +e
/usr/bin/time -f 'process_elapsed_s=%e maxrssKiB=%M' "$b/d255" > results.txt 2> timing.txt
rc=$?
set -e
if [[ $rc -ne 0 ]]; then
    cat timing.txt >&2
    exit "$rc"
fi
set +e
"$b/d255" --v-refuse > refusal.txt 2>&1
ref_rc=$?
set -e
if [[ $ref_rc -ne 3 ]]; then
    echo "expected refusal exit 3, got $ref_rc" >&2
    cat refusal.txt >&2
    exit 1
fi
{
    echo "compile_ns=$compile_ns"
    echo "patch_dry_run=exact"
} >> timing.txt
sha256sum -c --quiet inputs.sha256
for d in d228 d229 ma13 d197 a154; do
    (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
rm -rf __pycache__
sha256sum PLAN.md REPORT.md d255.cpp bind.py v_interface_delta.hpp v_state_interface.patch \
    run.sh inputs.sha256 results.txt timing.txt refusal.txt > manifest.sha256
tail -3 results.txt
