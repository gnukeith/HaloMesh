#!/usr/bin/env bash
# D296 reproduce: host CPU only, lock/core 5, one job, no network or device.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
ulimit -f 16384 2>/dev/null || ulimit -f "$(ulimit -Hf)"
ulimit -v 665600 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
root=$PWD
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/5"
if [[ ${1:-} != locked ]]; then
    exec flock -x "$L" taskset -c 5 bash run.sh locked
fi
[[ $(taskset -pc $$) == *": 5" ]]
Q="$C/compare-v1"
R=/tmp/hm-delivery-study.CoKUaGGX/review
(cd "$R" && sha256sum -c --quiet "$root/inputs.sha256")
for d in d277 d255 d265 d228 d247; do
    (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
for d in d277 d255 d265; do
    (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
done
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
       -I. -I"$Q/d265" -I"$Q/d228" -I"$Q/d255" -I"$Q/d277")
start_ns=$(date +%s%N)
g++ "${flags[@]}" d296.cpp -o "$b/d296"
end_ns=$(date +%s%N)
compile_ns=$((end_ns - start_ns))
set +e
/usr/bin/time -f 'process_elapsed_s=%e maxrssKiB=%M' "$b/d296" > results.txt 2> timing.txt
rc=$?
set -e
if [[ $rc -ne 0 ]]; then
    cat timing.txt >&2
    tail -40 results.txt >&2 || true
    exit "$rc"
fi
echo "compile_ns=$compile_ns" >> timing.txt
(cd "$R" && sha256sum -c --quiet "$root/inputs.sha256")
for d in d277 d255 d265 d228 d247; do
    (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
for d in d277 d255 d265; do
    (cd "$Q/$d" && sha256sum -c --quiet supplement.sha256)
done
if [[ -f REPORT.md ]]; then
    sha256sum PLAN.md REPORT.md r11_bridge.hpp d296.cpp run.sh inputs.sha256 \
        results.txt timing.txt > manifest.sha256
fi
tail -4 results.txt
