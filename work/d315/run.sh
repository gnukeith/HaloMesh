#!/usr/bin/env bash
# D315 reproduce: host CPU only, lock 8/core 8, one job, no network or device.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
ulimit -f 16384 2>/dev/null || ulimit -f "$(ulimit -Hf)"
ulimit -v 665600 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
root=$PWD
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/8"
if [[ ${1:-} != locked ]]; then
    exec flock -w 180 -x "$L" taskset -c 8 bash run.sh locked
fi
[[ $(taskset -pc $$) == *": 8" ]]
Q="$C/compare-v1"
R=/tmp/hm-delivery-study.CoKUaGGX/review
V="$R/reference-v8/kernels"
(cd "$R" && sha256sum -c --quiet "$root/inputs.sha256")
for d in d296 d277 d265 d255 d228; do
    (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -I. -I"$Q/d265" -I"$Q/d228" -I"$Q/d255" -I"$Q/d296" -I"$Q/d277")
start_ns=$(date +%s%N)
g++ "${flags[@]}" d315.cpp -o "$b/d315"
end_ns=$(date +%s%N)
compile_ns=$((end_ns - start_ns))
mkdir -p "$b/patchcheck/runtime/src"
cp "$V/runtime/src/forward.cpp" "$b/patchcheck/runtime/src/forward.cpp"
if patch --dry-run --silent -p1 -d "$b/patchcheck" -i "$root/r11_caller_delta.patch"; then
    patch_check=ok
else
    echo "patch dry-run failed" >&2
    exit 1
fi
set +e
/usr/bin/time -f 'process_elapsed_s=%e maxrssKiB=%M' "$b/d315" "$V" > results.txt 2> timing.txt
rc=$?
set -e
if [[ $rc -ne 0 ]]; then
    cat timing.txt >&2
    tail -60 results.txt >&2 || true
    exit "$rc"
fi
echo "compile_ns=$compile_ns" >> timing.txt
echo "patch_dry_run=$patch_check" >> timing.txt
(cd "$R" && sha256sum -c --quiet "$root/inputs.sha256")
for d in d296 d277 d265 d255 d228; do
    (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
if [[ -f REPORT.md ]]; then
    sha256sum PLAN.md REPORT.md d315.cpp r11_caller_delta.patch run.sh inputs.sha256 \
        results.txt timing.txt > manifest.sha256
fi
tail -4 results.txt
