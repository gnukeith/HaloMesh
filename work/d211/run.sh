#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
Q="${Q:-/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1}"

(cd "$Q/isa224" && sha256sum -c manifest.sha256) > inputs.check.log
(cd "$Q/e-match" && sha256sum -c manifest.sha256) >> inputs.check.log
(cd "$Q/e224" && sha256sum -c manifest.sha256) >> inputs.check.log
sha256sum "$Q/isa224/manifest.sha256" "$Q/e-match/manifest.sha256" \
    "$Q/e224/manifest.sha256" > manifest-files.sha256

g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
    -ffp-contract=off w2mem.cpp -o w2mem
trap 'rm -f "$PWD/w2mem"' EXIT
/usr/bin/time -f 'elapsed=%e maxrss=%M' -o time.log \
    ./w2mem "$Q/isa224" "$PWD/ledger.tsv" > run.log

sha256sum w2mem.cpp run.sh ledger.tsv run.log time.log inputs.check.log \
    manifest-files.sha256 > outputs.sha256
cat time.log
