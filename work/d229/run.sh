#!/usr/bin/env bash
# d229 reproduce: host CPU only, one core (8), one job, no network or device.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0 -f 16384
ulimit -v 665600 2>/dev/null || true
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD" LC_ALL=C
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
L="$C/limits/8"
if [[ ${1:-} != locked ]]; then
    exec flock -x "$L" taskset -c 8 bash run.sh locked
fi
[[ $(taskset -pc $$) == *": 8" ]]
V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels
sha256sum -c --quiet inputs.sha256
b=$(mktemp -d "$TMPDIR/build.XXXXXX")
trap 'rm -rf -- "$b"' EXIT
python3 bind.py "$V" > "$b/pins.hpp"
flags=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$b")
g++ "${flags[@]}" d229.cpp -o "$b/d229"
"$b/d229" > results.txt
sha256sum -c --quiet inputs.sha256
rm -rf __pycache__
sha256sum PLAN.md REPORT.md d229.cpp bind.py d229.patch run.sh results.txt inputs.sha256 > manifest.sha256
tail -5 results.txt
