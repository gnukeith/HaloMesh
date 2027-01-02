#!/bin/sh
# d119_extract_prod.sh -- bind the host test to the exact patched production bodies.
#
# usage: sh d119_extract_prod.sh <patched-candidate-root> <out-dir>
set -eu
ROOT="${1:?usage: sh d119_extract_prod.sh <patched-candidate-root> <out-dir>}"
OUT="${2:?usage: sh d119_extract_prod.sh <patched-candidate-root> <out-dir>}"
mkdir -p "$OUT"

DSPINE="$ROOT/runtime/src/dspine2.cpp"
LIVE="$ROOT/runtime/src/dspine2_tail_live.hpp"
INTERNAL="$ROOT/runtime/src/runtime_internal.hpp"
ENGINE="$ROOT/runtime/src/engine.cpp"
ENGINE_H="$ROOT/include/halomesh_engine.h"
TRANSPORT_H="$ROOT/transport/include/halomesh_transport.h"

# Fail closed if the obsolete 32-bit summary or old calls reappear in the
# production tail/header paths, or if the version preflight bit is missing.
if grep -n "plan_digest" "$DSPINE" "$LIVE" >/dev/null 2>&1; then
    echo "d119_extract_prod: obsolete plan_digest remains in production tail" >&2
    exit 1
fi
grep -q "1u << 6" "$ENGINE" || {
    echo "d119_extract_prod: preflight bit 6 missing" >&2
    exit 1
}
# The two production tail agreement call sites must pass sizeof(TailStepPlan),
# and both sel0/per-step payloads must populate the explicit plan prefix.
[ "$(grep -c "sizeof(TailStepPlan)" "$DSPINE")" -ge 4 ] || {
    echo "d119_extract_prod: tail call sites do not pass sizeof(TailStepPlan)" >&2
    exit 1
}
grep -q "0u, sizeof(TailStepPlan))" "$DSPINE" || {
    echo "d119_extract_prod: slot-0 plan_bytes call missing" >&2
    exit 1
}
grep -q "step_owner, sizeof(TailStepPlan))" "$DSPINE" || {
    echo "d119_extract_prod: per-step plan_bytes call missing" >&2
    exit 1
}
grep -q "hm_engine_status_t target_st = HM_ENGINE_OK;" "$DSPINE" &&
    grep -q "target_st = HM_ENGINE_E_PROTOCOL;" "$DSPINE" &&
    grep -q "hm_engine_status_t sel0_st = target_st;" "$DSPINE" || {
    echo "d119_extract_prod: pass-1 validation fold missing" >&2
    exit 1
}
[ "$(grep -c "local_agree.plan.bs = bs;" "$DSPINE")" -eq 2 ] || {
    echo "d119_extract_prod: sel0/per-step plan bs population mismatch" >&2
    exit 1
}
[ "$(grep -c "memcpy(local_agree.plan.target_k, target_k, kDspine2Slots)" "$DSPINE")" -eq 2 ] || {
    echo "d119_extract_prod: sel0/per-step target_k population mismatch" >&2
    exit 1
}
grep -q "uint32_t plan_bytes = 0u" "$INTERNAL" || {
    echo "d119_extract_prod: runtime_internal plan_bytes declaration missing" >&2
    exit 1
}
# No extra tail exchange: count real exchange_inline calls in the helper body.
[ "$(awk '/^hm_engine_status_t dspine2_agree_error_and_payload\(/{p=1} p{print} p && /^}$/{exit}' "$DSPINE" | grep -c 'exchange_inline')" -eq 1 ] || {
    echo "d119_extract_prod: helper must call exchange_inline exactly once" >&2
    exit 1
}

{
    echo "// d119_prod_types.inc -- GENERATED; do not edit by hand."
    echo "// Extracted from the patched candidate production headers/source."
    grep -E '^#define HM_RDMA_(WORLD_SIZE|LINKS|INLINE_MAX_BYTES) ' "$TRANSPORT_H"
    echo ""
    awk '/^typedef enum \{/{p=1} p{print} p && /^\} hm_engine_status_t;/{exit}' "$ENGINE_H"
    echo ""
    grep -E '^constexpr uint32_t kDspine2Slots = ' "$INTERNAL"
    echo ""
    echo "// Exact TailStepPlan/StepAgree layout and its production static_asserts."
    awk 'index($0, "struct TailStepPlan {"){p=1} p{print} p && index($0, "sizeof(uint32_t) + sizeof(StepAgree) <= HM_RDMA_INLINE_MAX_BYTES"){exit}' "$DSPINE"
} > "$OUT/d119_prod_types.inc"

{
    echo "// d119_prod_funcs.inc -- GENERATED; do not edit by hand."
    echo "// Extracted verbatim from the patched candidate production source."
    echo "// dspine2_agree_error_and_payload (dspine2.cpp):"
    awk '/^hm_engine_status_t dspine2_agree_error_and_payload\(/{p=1} p{print} p && /^}$/{exit}' "$DSPINE"
    echo ""
    echo "// fabric_preflight_mode (engine.cpp):"
    awk '/^static uint32_t fabric_preflight_mode\(const Engine &e\) \{/{p=1} p{print} p && /^}$/{exit}' "$ENGINE"
} > "$OUT/d119_prod_funcs.inc"

# Verify the extraction is non-vacuous.
for required in \
    'hm_engine_status_t dspine2_agree_error_and_payload' \
    'plan_bytes' \
    'static uint32_t fabric_preflight_mode' \
    '1u << 6' \
    'struct TailStepPlan' \
    'struct StepAgree'; do
    grep -q "$required" "$OUT/d119_prod_types.inc" "$OUT/d119_prod_funcs.inc" || {
        echo "d119_extract_prod: missing $required in generated bindings" >&2
        exit 1
    }
done

sha256sum "$DSPINE" "$INTERNAL" "$LIVE" "$ENGINE" > "$OUT/d119_prod_sources.sha256"
