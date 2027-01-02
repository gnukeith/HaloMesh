#!/usr/bin/env bash
# D260 reproducible run: lock 2, core 2, one job, no hidden warmup/exclusions.
set -euo pipefail
cd "$(dirname "$0")"
HERE=$PWD
ROOT=${HM_STUDY_ROOT:-/tmp/hm-delivery-study.CoKUaGGX/review}
CYCLE="$ROOT/cycle/compare-v1"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$HERE" LC_ALL=C
ulimit -c 0 -f 16384
ulimit -v 665600 2>/dev/null || true
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2
run() { flock -x "$LOCK" taskset -c 2 "$@"; }

# 1. referenced input manifests + own input pins (before and after)
for d in ma16 d247 p8 d220 ma13 a154; do
  (cd "$CYCLE/$d" && sha256sum -c --quiet manifest.sha256)
done
(cd "$ROOT" && sha256sum -c --quiet "$HERE/inputs.sha256")
(cd "$CYCLE/ma16" && sha256sum -c --quiet manifest.sha256)

# 2. bind p8 illustrative host-merge table (no p8 execution)
python3 -B bind_p8.py "$CYCLE/p8/summary.csv" > p8_merge.inc

# 3. compile once in a private build dir (removed on exit)
B=$(mktemp -d "$HERE/.build.XXXXXX")
trap 'rm -rf "$B"' EXIT
run g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
    -o "$B/d260" d260.cpp

# 4. two complete deterministic runs; require byte-identical results
run "$B/d260" > "$B/r1.txt"
run "$B/d260" > "$B/r2.txt"
cmp "$B/r1.txt" "$B/r2.txt"
cp "$B/r1.txt" results.txt

# 5. re-verify pins after run
for d in ma16 d247 p8 d220 ma13 a154; do
  (cd "$CYCLE/$d" && sha256sum -c --quiet manifest.sha256)
done
(cd "$ROOT" && sha256sum -c --quiet "$HERE/inputs.sha256")
sha256sum d260.cpp bind_p8.py p8_merge.inc run.sh PLAN.md REPORT.md results.txt > manifest.sha256
