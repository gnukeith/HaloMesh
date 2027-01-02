#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
Y=/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y10
echo "== hashes =="
sha256sum "$Y/manifest.sha256" "$Y/candidate.patch"
[ "$(sha256sum "$Y/manifest.sha256" | cut -d' ' -f1)" = \
  f17fe1c0506c20d61db0576af0c5767034011b764e0912ee3e51a11c0540a394 ]
[ "$(sha256sum "$Y/candidate.patch" | cut -d' ' -f1)" = \
  50affcf7d034bac69f3f7b73a5ebc7c10c11db42ce6a23211d7507779e73697b ]
( cd "$Y" && sha256sum -c manifest.sha256 --quiet ) && echo "manifest 253 files OK"
echo "== patch exactness: apply patch to base copy ==="
rm -rf applycheck && mkdir -p applycheck/runtime/src
for f in dspine2.cpp engine.cpp runtime_internal.hpp; do
  cp "$Y/base/runtime/src/$f" "applycheck/runtime/src/$f"
done
( cd applycheck && patch -p1 --silent < "$Y/candidate.patch" )
for f in dspine2.cpp engine.cpp runtime_internal.hpp; do
  cmp "applycheck/runtime/src/$f" "$Y/candidate/runtime/src/$f"
done
echo "patch applied == candidate (3 files byte-identical)"
rm -rf applycheck
echo "== changed files / call sites =="
diff -ru "$Y/base" "$Y/candidate" | grep '^diff ' || true
grep -n "fabric_preflight_mode\|1u << 5\|peer\[1\] != mode_bits\|fabric_readiness_signature" \
  "$Y/candidate/runtime/src/engine.cpp" | head -20
echo "base has bit5: $(grep -c '1u << 5' "$Y/base/runtime/src/engine.cpp" || true)"
echo "cand has bit5: $(grep -c '1u << 5' "$Y/candidate/runtime/src/engine.cpp" || true)"
echo "readiness signature includes bit5: $(sed -n '1233,1255p' "$Y/candidate/runtime/src/engine.cpp" | grep -c '1u << 5' || true)"
echo "== all dspine2_merge_topk / allgather call sites =="
grep -rn "dspine2_merge_topk(\|dspine2_allgather_topk(" "$Y/candidate/runtime/src" "$Y/candidate/runtime/tests" \
  | grep -v "void dspine2_merge_topk\|hm_engine_status_t dspine2_allgather_topk"
echo "== pass1 merged-pin readers (candidate) =="
grep -n "dspine2_merged_ids_pin\|dspine2_merged_vals_pin" "$Y/candidate/runtime/src/dspine2.cpp"
echo "== HIP 2D signature (installed header) =="
grep -n "hipError_t hipMemcpy2DAsync" /usr/include/hip/hip_runtime_api.h
echo "== defaults header/cpp match =="
sed -n '2086,2091p' "$Y/candidate/runtime/src/runtime_internal.hpp"
sed -n '626,629p' "$Y/candidate/runtime/src/dspine2.cpp"
echo "== dspine2_k default/bounds =="
grep -n "dspine2_k = kDspine2Block\|HALOMESH_DSPINE2_K" "$Y/candidate/runtime/src/runtime_internal.hpp" "$Y/candidate/runtime/src/engine.cpp"
echo "OK"
