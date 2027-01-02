#!/usr/bin/env bash
# E11: build, run the native operator, run the independent oracle, compare,
# and prove the two reject paths.  One job, assigned core, bounded memory.
# Edit the four paths below to relocate the inputs.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
E9="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/e09/kernels/runtime/src/hm_ml5"
PUB="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public"
CORE="2"
SCRATCH="$HERE"
REJ="$HERE/reject"
export TMPDIR="$HERE"

DECLARED="--set routed_act=torch-bf16 --set route_place=after-w2 --set ar_mode=fp32-fold --set norm_mode=single-round --set rsqrt_mode=fp64 --set read_mode=plain --set combine_mode=bf16-add --set write_mode=torch-bf16 --set routed_in=bf16 --set gate_sigmoid=fp64 --set s255=official-inf"

fail=0
say() { printf '%s\n' "$*"; }

say "== build =="
taskset -c "$CORE" g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math \
    -I"$E9" -I"$HERE" "$HERE/e11_layer.cpp" "$E9/hm_ml5_loader.cpp" \
    -o "$HERE/e11_layer" || { say "BUILD FAILED"; exit 1; }

ulimit -v 819200
ulimit -f 16384

say ""
say "== native run (declared contract v1) =="
taskset -c "$CORE" "$HERE/e11_layer" "$SCRATCH" $DECLARED --emit-alt --controls \
    > "$SCRATCH/native.log" 2>&1
rc=$?
say "native exit $rc"
[ "$rc" -eq 0 ] || fail=1
sed -n '/-- decision ledger --/,$p' "$SCRATCH/native.log"

say ""
say "== independent oracle =="
taskset -c "$CORE" python3 "$HERE/oracle.py" "$SCRATCH" --s255 official-inf \
    > "$SCRATCH/oracle.log" 2>&1 || { say "ORACLE FAILED"; cat "$SCRATCH/oracle.log"; fail=1; }
for a in fused arbf16 normbf16 routebefore; do
    taskset -c "$CORE" python3 "$HERE/oracle.py" "$SCRATCH" --s255 official-inf --alt "$a" \
        >> "$SCRATCH/oracle.log" 2>&1 || { say "ORACLE ALT $a FAILED"; fail=1; }
done
cat "$SCRATCH/oracle.log"

say ""
say "== differential: native vs oracle =="
for f in e10_dequant.bin e10_route.txt e10_out.bin epi.bin alt_fused.bin alt_arbf16.bin alt_normbf16.bin alt_routebefore.bin; do
    if cmp -s "$SCRATCH/native_$f" "$SCRATCH/oracle_$f"; then
        say "IDENTICAL  $f"
    else
        say "DIFFER     $f"
        fail=1
    fi
done

say ""
say "== E10 regression gate (published checksums) =="
for pair in "native_e10_dequant.bin 0ea57433a4bb03bab9da11d640551b6d3a0cfcd8258c2162d3d3a40ef3562467" \
            "native_e10_route.txt a7f33b17040437cd313cbd1ddc29a5975b9cb10428539fec5a4157d48490ae30" \
            "native_e10_out.bin 956d53e04628051400482eaaae4a8fbf9a1d92f7482c15ad3323f8bbca783681"; do
    set -- $pair
    got="$(sha256sum "$SCRATCH/$1" | cut -d' ' -f1)"
    if [ "$got" = "$2" ]; then say "MATCH      $1"; else say "MISMATCH   $1 $got"; fail=1; fi
done

say ""
say "== reject path 1: unpinned decisions not named =="
mkdir -p "$REJ"
taskset -c "$CORE" "$HERE/e11_layer" "$REJ" > "$REJ/strict.log" 2>&1
rc=$?
say "exit $rc (expect 3)"
[ "$rc" -eq 3 ] || fail=1
grep -E "REJECT|unpinned" "$REJ/strict.log" | head -4

say ""
say "== reject path 2: E8M0 255 with the default policy =="
taskset -c "$CORE" "$HERE/e11_layer" "$REJ" \
    --set routed_act=torch-bf16 --set route_place=after-w2 --set ar_mode=fp32-fold \
    --set norm_mode=single-round --set rsqrt_mode=fp64 --set read_mode=plain \
    --set combine_mode=bf16-add --set write_mode=torch-bf16 --set routed_in=bf16 \
    --set gate_sigmoid=fp64 --set s255=reject > "$REJ/s255.log" 2>&1
rc=$?
say "exit $rc (expect 4)"
[ "$rc" -eq 4 ] || fail=1
grep -E "REJECT" "$REJ/s255.log" | head -3

say ""
say "== header probe =="
if [ -d "$PUB/flash" ]; then
    taskset -c "$CORE" python3 "$HERE/header_probe.py" "$PUB/flash" || fail=1
else
    say "public/flash not present; header probe skipped"
fi

say ""
say "== artifacts =="
( cd "$SCRATCH" && sha256sum native_epi.bin oracle_epi.bin native_e10_out.bin \
    native_alt_fused.bin native_alt_arbf16.bin native_alt_normbf16.bin \
    native_alt_routebefore.bin 2>/dev/null )

say ""
if [ "$fail" -eq 0 ]; then say "E11 RUN: ALL CHECKS PASSED"; else say "E11 RUN: FAILURES PRESENT"; fi
exit "$fail"
