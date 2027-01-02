#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0 -f 16384 -v 700000
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
cycle=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
m=$cycle/e09/kernels/runtime/src/hm_ml5
locked() { flock -x "$cycle/limits/10" taskset -c 10 "$@"; }
(cd "$cycle" && locked sha256sum -c --quiet "$here/inputs.sha256")
dir=$(mktemp -d "$TMPDIR/unit.XXXXXXXX")
trap 'rm -rf -- "$dir"' EXIT
cd "$dir"
check() { locked python3 -IB "$here/check.py" "$cycle" "$1"; }
check prepare
locked g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -D_GLIBCXX_ASSERTIONS -I"$m" "$here/txn.cpp" "$m/hm_ml5_loader.cpp" -o txn
locked ./txn --declare > entries
check generate
locked ./txn mini.json > fixture.out
cat fixture.out
sha256sum journal.txt rows.bin
check verify
cp rows.bin keep.rows
locked python3 -IB -c "p='rows.bin'; b=bytearray(open(p,'rb').read()); b[120]^=1; open(p,'wb').write(b)"
if check verify > neg_rows.out 2>&1; then echo "negative-control rows FAILED"; exit 1; fi
mv keep.rows rows.bin
cp journal.txt keep.journal
locked python3 -IB -c "p='journal.txt'; s=open(p).read(); assert ' k=3 ' in s; open(p,'w').write(s.replace(' k=3 ', ' k=2 ', 1))"
if check verify > neg_journal.out 2>&1; then echo "negative-control journal FAILED"; exit 1; fi
mv keep.journal journal.txt
echo "negative-control rows+journal tamper rejected"
