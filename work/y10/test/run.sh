#!/bin/bash
# Y10 CPU differential. One job, taskset core 1, 800 MiB, 16 MiB max file size.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
REF="${Y10_REF:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src/dspine2.cpp}"
PATCHED="$ROOT/src/kernels/runtime/src/dspine2.cpp"
OUT="$ROOT/artifacts"
mkdir -p "$OUT"

echo "== extract source-bound regions =="
python3 "$HERE/extract.py" "$REF" "$PATCHED" "$HERE/y10_extracted.hpp" || exit 2

echo "== compile =="
g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-function -I"$HERE" \
    "$HERE/test_y10.cpp" -o "$OUT/test_y10" || exit 3

echo "== patched allgather signature compiles clean under -Wall -Wextra -Werror =="
python3 "$HERE/extract_allgather.py" "$PATCHED" "$HERE/y10_allgather_extracted.inc" || exit 4
g++ -std=c++20 -O2 -Wall -Wextra -Werror -I"$HERE" \
    "$HERE/check_allgather.cpp" -o "$OUT/check_allgather" || exit 5
"$OUT/check_allgather" && echo "allgather_signature_ok"

echo "== static checks on the patch =="
PATCH="$ROOT/y10_pass1_live_rows.patch"
ADDED="$(grep '^+' "$PATCH" | grep -v '^+++')"
ALLOC="$(printf '%s\n' "$ADDED" | grep -cE 'hipMalloc|hipHostMalloc|new |malloc\(|resize\(|reserve\(' || true)"
echo "added_lines_with_allocation=$ALLOC"
SYNC="$(printf '%s\n' "$ADDED" | grep -cE 'sync_producer|hipStreamSynchronize|exchange_inline' || true)"
echo "added_lines_with_sync=$SYNC (the single sync_producer call is the retained one, moved into the new block)"
echo "sync_producer calls in file: reference=$(grep -c 'sync_producer(' "$REF") patched=$(grep -c 'sync_producer(' "$PATCHED")"
echo "hipMemcpyAsync calls in file: reference=$(grep -c 'hipMemcpyAsync(' "$REF") patched=$(grep -c 'hipMemcpyAsync(' "$PATCHED")"

echo "== patch applies -p1 to pristine reference-v8 and reproduces the patched tree =="
REFDIR="$(dirname "$REF")"
V="$ROOT/verify"
rm -rf "$V" && mkdir -p "$V/kernels/runtime/src"
for n in dspine2.cpp engine.cpp runtime_internal.hpp; do cp "$REFDIR/$n" "$V/kernels/runtime/src/$n"; done
( cd "$V" && patch -p1 --dry-run < "$PATCH" >/dev/null ) && echo "patch_dry_run_ok" || exit 6
( cd "$V" && patch -p1 < "$PATCH" >/dev/null ) || exit 7
for n in dspine2.cpp engine.cpp runtime_internal.hpp; do
  cmp -s "$V/kernels/runtime/src/$n" "$ROOT/src/kernels/runtime/src/$n" || { echo "REPRODUCE_FAIL $n"; exit 8; }
done
echo "patch_reproduces_patched_tree"
rm -rf "$V"
echo "-- dspine2_merged_*_pin references in the patched tree --"
grep -n "dspine2_merged_ids_pin\|dspine2_merged_vals_pin" "$PATCHED"

echo "== run (taskset core 1, 800 MiB, one job) =="
( ulimit -v 819200; ulimit -f 16384; taskset -c 1 "$OUT/test_y10" "$@" ) > "$OUT/test_y10.log" 2>&1
RC=$?
tail -20 "$OUT/test_y10.log"
echo "test_rc=$RC"
exit $RC
