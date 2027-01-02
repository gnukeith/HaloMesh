#!/usr/bin/env bash
# generate real MF8 producer captures for v2 controls (host_mf8 must be built)
set -euo pipefail
W="$(cd "$(dirname "$0")/.." && pwd)"; cd "$W"
export TMPDIR="$W/out/mf8tmp"; mkdir -p "$TMPDIR"
run_case(){ label=$1; mode=$2; fault=$3; shift 3; out=out/mf8/$label; mkdir -p "$out";
  env "$@" build/host_mf8 "$mode" "$fault" "$out" > "$out/host.json" 2> "$out/err"; }
run_case normal normal -1
run_case split split -1
run_case split_throw split_throw 93
run_case mixed mixed -1
run_case mixed_decode_throw mixed_decode_throw 5
run_case mixed_prefill_throw mixed 12
run_case prefill prefill -1
run_case prefill_throw prefill_throw 0
run_case refuse_spec refuse_spec 5
run_case refuse_prefill refuse_prefill 0
run_case cancel cancel -1
run_case cancel_emit cancel_emit -1
run_case throw_early throw_early 0
run_case throw_mid throw_mid 6
run_case reentry_throw reentry_throw 6
run_case reentry_prefill_throw reentry_prefill_throw 0
run_case reentry_orphan reentry_orphan -1
run_case reentry_orphan_split reentry_orphan_split -1
run_case malformed_slot malformed_slot -1
run_case dup_slot_throw dup_slot_throw 6
run_case append_throw5 append_throw -1 APPEND_FAULT=5
run_case append_throw0 append_throw -1 APPEND_FAULT=0
run_case tok_throw tok_throw -1 TOK_FAULT=0
run_case overflow_cap overflow_cap -1
run_case malformed_prefill malformed_prefill -1
run_case manygens_prefill manygens_prefill -1
echo "generated $(ls out/mf8 | wc -l) MF8 cases"
