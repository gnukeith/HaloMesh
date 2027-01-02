#!/usr/bin/env bash
# D289 reproducible command. Single writer, lock/core 3, no network/services.
set -euo pipefail

WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$WORK/out"
LOGS="$WORK/logs"
Q="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1"
V="/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src"
LOCK="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3"
CORE=3

mkdir -p "$OUT" "$LOGS"
rm -rf "$OUT"/* "$LOGS"/*
mkdir -p "$OUT" "$LOGS"
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUT"

run_locked() {
    flock -x "$LOCK" taskset -c "$CORE" "$@"
}

# 1. Verify supplied manifests first (read-only).
(cd "$Q/d241" && sha256sum -c --quiet manifest.sha256)
(cd "$Q/d263" && sha256sum -c --quiet manifest.sha256 && sha256sum -c --quiet supplement.sha256)
(cd "$Q/d266" && sha256sum -c --quiet manifest.sha256)
(cd "$Q/d272" && sha256sum -c --quiet manifest.sha256)
(cd "$Q/md6" && sha256sum -c --quiet manifest.sha256)
test -f "$V/forward.cpp" && test -f "$V/spec.cpp" && test -f "$V/collectives.cpp"

# 2. Bind inputs and source anchors.
run_locked python3 "$WORK/src/bind_inputs.py" >"$LOGS/bind.out" 2>"$LOGS/bind.err"

# 3. Compile the standalone comparator with the required flags.
run_locked g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math \
    -ffp-contract=off -o "$OUT/d289_compare" "$WORK/src/main.cpp" \
    2>"$LOGS/compile.err"

# 4. Run all controls and benchmark; /usr/bin/time records peak RSS.
run_locked /usr/bin/time -v -o "$OUT/time.txt" "$OUT/d289_compare" "$OUT" \
    >"$LOGS/harness.out" 2>"$LOGS/harness.err"

# 5. Independent verifier.
run_locked python3 "$WORK/src/verify.py" >"$LOGS/verify.out" 2>"$LOGS/verify.err"

# 6. Checksums of sources and generated outputs.
(
    cd "$WORK"
    sha256sum PLAN.md src/logit_compare.hpp src/main.cpp src/bind_inputs.py \
        src/verify.py run.sh out/inputs.sha256 out/binding.json out/results.jsonl \
        out/summary.txt out/benchmark.json out/time.txt out/verify.json \
        >out/checksums.txt
)

cat "$LOGS/harness.out"
cat "$LOGS/verify.out"
