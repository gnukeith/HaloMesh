#!/bin/sh
# Reproduce every artifact in work/mc5. One job, core 11, no HIP, no network.
set -eu
cd "$(dirname "$0")"
umask 077
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD"
ulimit -c 0 -f 16384 -v 900000
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11
one() { flock -x "$LOCK" taskset -c 11 "$@"; }
mkdir -p build patch

# 1. Inputs are the untouched reference copy and the assignment artifacts.
{
  echo "== input tree =="
  ( cd base && find . -type f | LC_ALL=C sort | xargs sha256sum )
} > build/inputs.sha256

# 2. Patch regeneration and exact replay against a fresh copy of the input.
one diff -ruN base candidate > patch/split-bank-ratio2.patch || true
rm -rf patched
cp -a base patched
one patch -d patched -p1 --no-backup-if-mismatch < patch/split-bank-ratio2.patch > build/patch_apply.log 2>&1
if one diff -ru candidate patched > build/patch_diff.log 2>&1; then
  echo "PATCH_REPLAY_EXACT=1" > build/patch_replay.txt
else
  echo "PATCH_REPLAY_EXACT=0" > build/patch_replay.txt
fi
rm -rf patched

# 3. Extract the shipped mapping source, build the host tests, run them.
one python3 extract.py candidate build/extracted.inc > build/extract.log 2>&1
one g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wno-unused-function \
    -I build split_bank_test.cpp -o build/split_bank_test > build/test_build.log 2>&1
one g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-function \
    -I build counts.cpp -o build/counts > build/counts_build.log 2>&1
one /usr/bin/time -v ./build/split_bank_test all > build/parity.log 2>&1 || true
one ./build/counts 409600 > build/counts.log 2>&1

# 4. Static audit and discriminating negative controls.
one python3 source_audit.py > build/audit.log 2>&1 || true
one python3 mutate.py > build/mutations.log 2>&1 || true

# 5. Checksums of everything delivered.
{
  sha256sum PLAN.md extract.py split_bank_test.cpp counts.cpp mutate.py \
            source_audit.py run.sh patch/split-bank-ratio2.patch \
            build/extracted.inc build/split_bank_test build/counts \
            build/parity.log build/counts.log build/audit.log build/mutations.log
} > build/checksums.txt
cat build/patch_replay.txt
grep -E '^checks=' build/parity.log
tail -1 build/audit.log
tail -1 build/mutations.log
