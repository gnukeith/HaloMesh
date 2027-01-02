#!/usr/bin/env bash
# D242 reproducible host control: locked core 11, synthetic canaries only, offline FILE*.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
Q=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1
P=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/f19
LOCK=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11
OUT="$ROOT/out"

ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
rm -rf "$OUT"
mkdir -p "$OUT"
export TMPDIR="$OUT"

run11() {
    flock -x "$LOCK" taskset -c 11 "$@"
}

fail=0
pass() { echo "PASS $*"; }
bad() { echo "FAIL $*"; fail=1; }
need_file() { [ -r "$1" ] || bad "missing input $1"; }
need_file "$Q/d222/manifest.sha256"
need_file "$Q/d222/extra.sha256"
need_file "$Q/md6/manifest.sha256"
need_file "$Q/mf1/manifest.sha256"
need_file "$Q/mf8/manifest.sha256"
need_file "$P/manifest.sha256"
need_file "$P/candidate.patch"
if [ ! -r "$LOCK" ]; then bad "missing lock $LOCK"; fi

# Pin and manifest verification (read-only inputs).
want="555b701914b87bfbe56cd230ab68b5df6d8361975831781afefdc7e0b1736c67"
got="$(run11 sha256sum "$P/manifest.sha256" | awk '{print $1}')"
if [ "$got" = "$want" ]; then pass "pinned f19 manifest hash $got"; else bad "pinned f19 manifest hash got=$got want=$want"; fi
for d in "$Q/d222" "$Q/md6" "$Q/mf1" "$Q/mf8" "$P"; do
    if (cd "$d" && run11 sha256sum -c --quiet manifest.sha256); then
        pass "manifest ok $d"
    else
        bad "manifest check $d"
    fi
done
if (cd "$Q/d222" && run11 sha256sum -c --quiet extra.sha256); then
    pass "d222 extra.sha256 ok"
else
    bad "d222 extra.sha256"
fi

run11 sha256sum \
    "$Q/d222/manifest.sha256" "$Q/d222/extra.sha256" \
    "$Q/md6/manifest.sha256" "$Q/mf1/manifest.sha256" "$Q/mf8/manifest.sha256" \
    "$P/manifest.sha256" "$P/candidate.patch" > "$OUT/inputs.sha256"

FLAGS=(-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
run11 g++ "${FLAGS[@]}" -I "$P/candidate/runtime/src" \
    "$ROOT/host_control.cpp" -o "$OUT/host_baseline"
pass "compiled baseline host control against pinned f19 candidate"
run11 g++ "${FLAGS[@]}" -DD242_DELTA -I "$ROOT/delta/runtime/src" \
    "$ROOT/host_control.cpp" -o "$OUT/host_delta"
pass "compiled delta host control against work/d242/delta"

if run11 "$OUT/host_baseline" > "$OUT/baseline_tests.txt" 2>&1; then
    pass "baseline synthetic host controls ($(tr -d '\n' < "$OUT/baseline_tests.txt"))"
else
    cat "$OUT/baseline_tests.txt"
    bad "baseline synthetic host controls"
fi
if run11 "$OUT/host_delta" > "$OUT/delta_tests.txt" 2>&1; then
    pass "delta synthetic host controls ($(tr -d '\n' < "$OUT/delta_tests.txt"))"
else
    cat "$OUT/delta_tests.txt"
    bad "delta synthetic host controls"
fi

run11 "$OUT/host_baseline" --ordinary > "$OUT/base_ordinary.txt"
run11 "$OUT/host_baseline" --hostile > "$OUT/base_hostile.txt"
run11 "$OUT/host_delta" --ordinary > "$OUT/delta_ordinary.txt"
run11 "$OUT/host_delta" --hostile > "$OUT/delta_hostile.txt"
run11 "$OUT/host_delta" --synthetic > "$OUT/delta_synthetic.txt"

if run11 cmp -s "$OUT/base_ordinary.txt" "$OUT/delta_ordinary.txt"; then
    pass "ordinary accounting bytes identical baseline vs delta (S=1/8/16)"
else
    bad "ordinary accounting bytes differ"
fi
if run11 cmp -s "$OUT/base_ordinary.txt" "$OUT/delta_hostile.txt"; then
    pass "delta hostile ordinary calls leave accounting bytes identical"
else
    bad "delta hostile ordinary bytes differ"
fi
if run11 cmp -s "$OUT/base_ordinary.txt" "$OUT/base_hostile.txt"; then
    bad "baseline hostile should emit per-token details"
else
    pass "baseline ordinary+telemetry emits per-token details (bytes differ)"
fi
if run11 grep -q '"decisions":\[' "$OUT/base_hostile.txt"; then
    pass "baseline hostile rendered decisions present"
else
    bad "baseline hostile decisions missing"
fi
if run11 grep -q '"decisions"' "$OUT/delta_ordinary.txt" || run11 grep -q '"decisions"' "$OUT/delta_hostile.txt"; then
    bad "delta ordinary/hostile emitted decisions"
else
    pass "delta ordinary/hostile rendered bytes contain no decisions key"
fi
if run11 cmp -s "$OUT/base_hostile.txt" "$OUT/delta_synthetic.txt"; then
    pass "delta explicit synthetic output matches baseline F19 diagnostic bytes"
else
    bad "delta explicit synthetic output differs from baseline diagnostic bytes"
fi
if run11 grep -q '"decisions":\[' "$OUT/delta_synthetic.txt"; then
    pass "delta explicit synthetic decisions present"
else
    bad "delta explicit synthetic decisions missing"
fi

run11 python3 "$ROOT/source_audit.py" "$P/candidate" "$ROOT/delta" "$ROOT/isolation_delta.patch" \
    > "$OUT/source_audit.txt"
if tail -n 1 "$OUT/source_audit.txt" | grep -q 'failures=0'; then
    pass "source audit anchors ($(tail -n 1 "$OUT/source_audit.txt"))"
else
    cat "$OUT/source_audit.txt"
    bad "source audit"
fi
if run11 patch --dry-run -p1 -d "$P/candidate" < "$ROOT/isolation_delta.patch" \
    > "$OUT/patch_dry_run.txt" 2>&1; then
    pass "isolation_delta.patch dry-run applies cleanly to pinned f19 candidate"
else
    cat "$OUT/patch_dry_run.txt"
    bad "isolation_delta.patch dry-run"
fi

run11 "$OUT/host_baseline" --ordinary > "$OUT/run2_base_ordinary.txt"
if run11 cmp -s "$OUT/base_ordinary.txt" "$OUT/run2_base_ordinary.txt"; then
    pass "baseline ordinary output deterministic across runs"
else
    bad "baseline ordinary output non-deterministic"
fi
run11 "$OUT/host_delta" --synthetic > "$OUT/run2_delta_synthetic.txt"
if run11 cmp -s "$OUT/delta_synthetic.txt" "$OUT/run2_delta_synthetic.txt"; then
    pass "delta synthetic output deterministic across runs"
else
    bad "delta synthetic output non-deterministic"
fi

rm -f "$OUT/host_baseline" "$OUT/host_delta"
(
    cd "$ROOT"
    run11 sha256sum host_control.cpp source_audit.py run.sh isolation_delta.patch \
        PLAN.md delta/runtime/src/decision_capture.hpp delta/runtime/src/spec_telemetry.hpp \
        > out/artifact_hashes.txt
)

if [ "$fail" -ne 0 ]; then
    echo "RESULT FAIL"
    exit 1
fi
echo "RESULT PASS"
