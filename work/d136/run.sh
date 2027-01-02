#!/bin/bash
# A2 / D136 reproducible build + run + mutant negative control.
# Single core (3), one job, bounded output, 650 MiB address-space cap,
# 16 MiB file limit, scratch confined to ./out.
# Usage: bash work/d136/run.sh [compiler]
set -euo pipefail
cd "$(dirname "$0")"
umask 077
ulimit -c 0
ulimit -f 16384
ulimit -v 665600
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/out"
mkdir -p out
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3
CORE=3
run_locked() {
    flock -x "$LOCK" taskset -c "$CORE" "$@"
}
compiler="${1:-g++}"

run_locked "$compiler" -std=c++20 -O2 -Wall -Wextra -Werror \
    -fno-fast-math -ffp-contract=off denominators.cpp -o out/d136-denominators

run_locked ./out/d136-denominators out > out/report.txt
if ! grep -F 'checks run:' out/report.txt | grep -F 'failed: 0'; then
    echo "normal run did not report zero failures" >&2
    exit 1
fi

# Negative control: the mutant double-counts an EOS bonus token and must fail
# the exact commits == accepted + correction + bonus + direct contract check.
if run_locked ./out/d136-denominators out --mutant > out/mutant.txt 2>&1; then
    echo "negative-control mutant survived" >&2
    exit 1
fi
grep -F 'commits == accepted + correction + bonus + direct' out/mutant.txt >&2
printf 'negative-control mutant rejected at expected check\n' >&2

tail -n 4 out/report.txt
files=(denominators.cpp run.sh PLAN.md)
if [[ -f REPORT.md ]]; then files+=(REPORT.md); fi
files+=(out/report.txt out/summary.json out/mutant.txt out/d136-denominators)
sha256sum "${files[@]}" > out/SHA256SUMS
cat out/SHA256SUMS
