#!/usr/bin/env bash
# mf8: run the unchanged D165 matrix + oracle against the MF2, MF6 and MF8 producer trees.
# Inputs (read-only): d165/{extract.py,host.cpp,oracle.py}. Nothing outside work/mf8 is written.
set -uo pipefail
W="$(cd "$(dirname "$0")/.." && pwd)"
C=/tmp/hm-delivery-study.CoKUaGGX/review/cycle
V="$C/compare-v1"
LOCK="$C/limits/10"
cd "$W"
export TMPDIR="$W/scratch" PYTHONDONTWRITEBYTECODE=1
ulimit -c 0 -f 16384
TREES="${TREES:-mf2 mf6 mf8}"

CASES=(
"normal|normal|-1||"
"spec1|spec1|-1||"
"spec4|spec4|-1||"
"split|split|-1||"
"split_mixed|split_mixed|-1||"
"split_throw|split_throw|93||"
"plain|plain|-1||"
"plain3|plain3|-1||"
"mixed|mixed|-1||"
"mixed_decode_throw|mixed_decode_throw|5||"
"mixed_prefill_throw|mixed|12||"
"prefill|prefill|-1||"
"prefill_plain|prefill_plain|-1||"
"prefill_throw|prefill_throw|0||"
"refuse_spec|refuse_spec|5||"
"refuse_plain|refuse_plain|1||"
"refuse_prefill|refuse_prefill|0||"
"cancel|cancel|-1||"
"cancel_throw|cancel_throw|1||"
"cancel_emit|cancel_emit|-1||"
"malformed_slot|malformed_slot|-1||"
"malformed_oob|malformed_oob|-1||"
"malformed_slot_throw|malformed_slot|5||"
"malformed_plain|malformed_plain|-1||"
"malformed_prefill|malformed_prefill|-1||"
"overflow_cap|overflow_cap|-1||"
"manygens|manygens|-1||"
"manygens_prefill|manygens_prefill|-1||"
"dup_slot|dup_slot|-1||"
"dup_slot_throw|dup_slot_throw|6||"
"reentry_throw|reentry_throw|6||"
"reentry_orphan|reentry_orphan|-1||"
"reentry_orphan_split|reentry_orphan_split|-1||"
"reentry_prefill_throw|reentry_prefill_throw|0||"
"reentry_plain_throw|reentry_plain_throw|1||"
"nocb_spec|nocb_spec|-1||"
"nocb_prefill|nocb_prefill|-1||"
"append_throw0|append_throw|-1|0|"
"append_throw5|append_throw|-1|5|"
"tok_throw|tok_throw|-1||0"
"throw_early|throw_early|0||"
"throw_mid|throw_mid|6||"
)

for tree in $TREES; do
  for row in "${CASES[@]}"; do
    IFS='|' read -r label mode fault app tok <<< "$row"
    out="out/$tree/$label"; mkdir -p "$out"
    env_args=(env -u APPEND_FAULT -u TOK_FAULT)
    [ -n "$app" ] && env_args+=("APPEND_FAULT=$app")
    [ -n "$tok" ] && env_args+=("TOK_FAULT=$tok")
    "${env_args[@]}" flock -x "$LOCK" taskset -c 10 "build/host_$tree" "$mode" "$fault" "$out" \
        > "$out/host.json" 2> "logs/host_${tree}_${label}.err"
    python3 "$V/d165/oracle.py" "$out/capture" "$out/final" "$out/host.json" --json "$out/oracle.json" \
        > "logs/oracle_${tree}_${label}.log"
  done
done
echo "matrix done: $TREES x ${#CASES[@]} cases"
