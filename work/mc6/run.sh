#!/usr/bin/env bash
# MC6 reproducible host verification. One core, one job, one lock at a time.
# Any tool error, any failed control and any negative control that does not
# fail aborts with a nonzero status.
set -euo pipefail

OUT="$(cd "$(dirname "$0")" && pwd)"
CYCLE=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
PIN="$CYCLE/pinned/mc5"
A124="$CYCLE/compare-v1/a124"
LOCK="$CYCLE/limits/4"

ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$OUT/host"
mkdir -p "$OUT/host"
: > "$OUT/evidence.txt"

run() { flock -x "$LOCK" taskset -c 4 "$@"; }
say() { printf '%s\n' "$*" | tee -a "$OUT/evidence.txt"; }
expect_fail() {
    local label="$1"; shift
    if run "$@" > "$OUT/host/neg.log" 2>&1; then
        say "FAIL negative control did not fail: $label"
        sed -n '1,20p' "$OUT/host/neg.log" | sed 's/^/    /' | tee -a "$OUT/evidence.txt"
        exit 1
    fi
    say "negative control failed as required: $label"
    sed -n '1,6p' "$OUT/host/neg.log" | sed 's/^/    /' | tee -a "$OUT/evidence.txt"
}

say "== pinned inputs =="
run sha256sum "$PIN/candidate.patch" "$A124/manifest.sha256" | tee -a "$OUT/evidence.txt"
( cd "$PIN" && run sha256sum -c manifest.sha256 ) > "$OUT/host/pin.log" 2>&1 \
    || { say "FAIL pinned manifest"; tail -20 "$OUT/host/pin.log"; exit 1; }
say "pinned manifest entries OK: $(grep -c ': OK' "$OUT/host/pin.log")"
( cd "$A124" && run sha256sum -c manifest.sha256 ) > "$OUT/host/a124.log" 2>&1 \
    || { say "FAIL a124 manifest"; tail -20 "$OUT/host/a124.log"; exit 1; }
say "a124 manifest entries OK: $(grep -c ': OK' "$OUT/host/a124.log")"

say "== public header untouched =="
run cmp "$OUT/orig/include/halomesh_kernels.h" "$OUT/tree/include/halomesh_kernels.h" \
    || { say "FAIL halomesh_kernels.h changed"; exit 1; }
say "include/halomesh_kernels.h is byte-identical to the pinned base"

say "== patch content =="
( cd "$OUT" && diff -ruN orig tree | sed -e 's|^--- orig/|--- base/|' -e 's|^+++ tree/|+++ candidate/|' \
    -e 's|^diff -ruN orig/|diff -ruN base/|' -e 's| tree/| candidate/|' ) > "$OUT/host/regen.patch" \
    || true
run cmp "$OUT/host/regen.patch" "$OUT/mc6.patch" \
    || { say "FAIL shipped patch is stale"; exit 1; }
say "shipped mc6.patch matches a fresh diff of the pinned base against the candidate"

say "== patch replay and reverse =="
rm -rf "$OUT/replay"
mkdir -p "$OUT/replay"
cp -a "$OUT/orig" "$OUT/replay/base"
run patch -p1 -d "$OUT/replay/base" -F0 --no-backup-if-mismatch < "$OUT/mc6.patch" \
    > "$OUT/host/patch.log" 2>&1 || { say "FAIL patch apply"; cat "$OUT/host/patch.log"; exit 1; }
run diff -r "$OUT/replay/base" "$OUT/tree" || { say "FAIL replay differs"; exit 1; }
say "patch replays to the candidate tree exactly"
run patch -p1 -R -d "$OUT/replay/base" -F0 --no-backup-if-mismatch < "$OUT/mc6.patch" \
    >> "$OUT/host/patch.log" 2>&1 || { say "FAIL patch reverse"; exit 1; }
run diff -r "$OUT/replay/base" "$OUT/orig" || { say "FAIL reverse differs"; exit 1; }
say "patch reverses to the pinned base exactly"
rm -rf "$OUT/replay"

say "== ABI control =="
run gcc -std=c11 -Wall -Wextra -I "$OUT/orig/include" -o "$OUT/host/abi_base" \
    "$OUT/host/check_abi.c" || { say "FAIL abi base"; exit 1; }
run "$OUT/host/abi_base" | tee -a "$OUT/evidence.txt"
run gcc -std=c11 -Wall -Wextra -I "$OUT/tree/include" -o "$OUT/host/abi_cand" \
    "$OUT/host/check_abi.c" || { say "FAIL abi candidate"; exit 1; }
run "$OUT/host/abi_cand" | tee -a "$OUT/evidence.txt"
expect_fail "MC5 public header layout" \
    gcc -std=c11 -Wall -Wextra -I "$PIN/candidate/include" -o "$OUT/host/abi_mc5" \
    "$OUT/host/check_abi.c"
run gcc -std=c11 -Wall -Wextra -c -I "$OUT/tree/include" -o "$OUT/host/symbols.o" \
    "$OUT/host/check_symbols.c" || { say "FAIL hm_sparse_mla signature"; exit 1; }
say "hm_sparse_mla keeps its exact signature and C linkage"

say "== original callers =="
for t in test_v3 test_v9; do
    run g++ -std=c++20 -fsyntax-only -Wall -Wextra -I "$OUT/tree/include" -I "$OUT/tree/tests" \
        "$OUT/tree/tests/$t.cpp" || { say "FAIL $t against candidate"; exit 1; }
    say "$t compiles against the candidate"
done
expect_fail "MC5 breaks the original callers" \
    g++ -std=c++20 -fsyntax-only -I "$PIN/candidate/include" -I "$PIN/candidate/tests" \
    "$PIN/candidate/tests/test_v3.cpp"

say "== scope lookup in the real forward.cpp =="
run g++ -std=c++20 -fsyntax-only -Wall -Wextra -I "$OUT/host/shim" -I "$OUT/tree/runtime/src" \
    -I "$OUT/tree/runtime/include" -I "$OUT/tree/include" -I "$OUT/tree/transport/include" \
    "$OUT/tree/runtime/src/forward.cpp" || { say "FAIL candidate forward.cpp"; exit 1; }
say "candidate forward.cpp type-checks with -Wall -Wextra"
expect_fail "MC5 unqualified SplitKv / split_kv_layout" \
    g++ -std=c++20 -fsyntax-only -I "$OUT/host/shim" -I "$PIN/candidate/runtime/src" \
    -I "$PIN/candidate/runtime/include" -I "$PIN/candidate/include" \
    -I "$PIN/candidate/transport/include" "$PIN/candidate/runtime/src/forward.cpp"

say "== eligibility gate =="
run g++ -std=c++20 -O2 -Wall -Wextra -I "$OUT/tree/runtime/src" -I "$OUT/tree/runtime/include" \
    -I "$OUT/tree/include" -I "$OUT/tree/transport/include" -o "$OUT/host/gate" \
    "$OUT/host/gate_harness.cpp" || { say "FAIL gate build"; exit 1; }
run "$OUT/host/gate" | tee -a "$OUT/evidence.txt"

say "== selected index mapping =="
run python3 "$OUT/host/extract.py" "$OUT/tree/runtime/src/runtime_ops.hip" \
    "$OUT/host/gen_kernels.inc" zero_kv_row gather_latent k_attn_kv_build_batch \
    k_attn_kv_split_build k_split_kv_indices || { say "FAIL extract"; exit 1; }
run g++ -std=c++20 -O2 -Wall -Wextra -I "$OUT/host" -I "$OUT/tree/hip" -I "$OUT/tree/runtime/src" \
    -I "$OUT/tree/runtime/include" -I "$OUT/tree/include" -I "$OUT/tree/transport/include" \
    -o "$OUT/host/mapping" "$OUT/host/mapping_harness.cpp" || { say "FAIL mapping build"; exit 1; }
run "$OUT/host/mapping" | tee -a "$OUT/evidence.txt"
expect_fail "split boundary shifted by one slot" "$OUT/host/mapping" --shift-split

say "== device row address =="
run g++ -std=c++20 -O2 -Wall -Wextra -I "$OUT/tree/hip" -I "$OUT/tree/include" \
    -o "$OUT/host/rowaddr" "$OUT/host/row_address.cpp" || { say "FAIL rowaddr build"; exit 1; }
run "$OUT/host/rowaddr" | tee -a "$OUT/evidence.txt"

say "== all controls passed =="
