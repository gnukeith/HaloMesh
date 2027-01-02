#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 460800
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
m=$cycle/e09/kernels/runtime/src/hm_ml5
locked() { flock -x "$cycle/limits/4" taskset -c 4 "$@"; }
(cd "$cycle" && locked sha256sum -c --quiet "$here/inputs.sha256")
dir=$(mktemp -d "$TMPDIR/unit.XXXXXXXX")
trap 'rm -rf -- "$dir"' EXIT
cd "$dir"
check() { locked python3 -IB "$here/check.py" "$cycle" "$1"; }
check prepare
locked g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -D_GLIBCXX_ASSERTIONS \
  -Wall -Wextra -Werror -I"$m" "$here/mtp.cpp" "$m/hm_ml5_loader.cpp" -o mtp
locked ./mtp audit "$cycle" > audit.out
locked ./mtp --declare > entries
check generate
locked ./mtp --fixture > fixture.out
cat audit.out fixture.out
check verify
# Negative control: one flipped payload word must fail the exact checker.
cp join.bin keep.bin
locked python3 -IB -c "p='join.bin'; b=bytearray(open(p,'rb').read()); b[100]^=1; open(p,'wb').write(b)"
if check verify > neg.out 2>&1; then echo "negative-control FAILED"; exit 1; fi
mv keep.bin join.bin
echo "negative-control flipped join word rejected"
