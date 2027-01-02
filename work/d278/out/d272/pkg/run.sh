#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
ROOT=/tmp/hm-delivery-study.CoKUaGGX/review
Q="$ROOT/cycle/compare-v1"
F20="$ROOT/cycle/pinned/f20/candidate"
LIMIT="$ROOT/cycle/limits/4"
CORE=4
CXXFLAGS="-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off"

mkdir -p out
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/out"

# 1) Verify every supplied manifest and the f20 pin before work.
for d in d241 d242 md6 d222; do
    (cd "$Q/$d" && sha256sum -c --quiet manifest.sha256)
done
pin="$(sha256sum "$ROOT/cycle/pinned/f20/manifest.sha256" | awk '{print $1}')"
if [ "$pin" != "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a" ]; then
    echo "f20 pin mismatch: $pin" >&2
    exit 2
fi
(cd "$ROOT/cycle/pinned/f20" && sha256sum -c --quiet manifest.sha256)

# 2) Extract verbatim source slices and bind inputs.
flock -x "$LIMIT" taskset -c "$CORE" python3 extract_sources.py

# 3) Compile and run the synthetic harness with the extracted real code.
flock -x "$LIMIT" taskset -c "$CORE" g++ $CXXFLAGS \
    -I. -I"$F20/runtime/src" -I"$F20/include" -I"$F20/transport/include" \
    harness.cpp -o out/harness

flock -x "$LIMIT" taskset -c "$CORE" /usr/bin/time -v -o out/time.txt \
    ./out/harness > out/results.jsonl 2> out/harness.err

# 4) Independent verification of expected vs observed values.
flock -x "$LIMIT" taskset -c "$CORE" python3 verify.py > out/verify.txt

# 5) Two-edit negative controls: mutated adapters must flip paired controls.
flock -x "$LIMIT" taskset -c "$CORE" python3 mutation_check.py > out/mutation.txt

# 6) Record artifact hashes (REPORT.md included once present).
sha256sum PLAN.md REPORT.md extract_sources.py rank_evidence_adapter.hpp \
    harness.cpp verify.py mutation_check.py run.sh out/extracted_*.inc \
    out/inputs.sha256 out/extracted_binding.json out/results.jsonl \
    out/verify.json out/mutation.json out/time.txt > out/checksums.txt
echo "D272 OK"
