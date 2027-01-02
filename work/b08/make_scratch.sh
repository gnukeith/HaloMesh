#!/usr/bin/env bash
# B08 scratch: a private copy of the reference tree with the minimal policy hook patch.
# The patch adds no behaviour of its own: it records which stream a quota belongs to and
# calls b08::topup after the verbatim source allocation. Everything else is byte-identical.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
REF="${B08_REF:-/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels}"
S="$ROOT/scratch"
rm -rf "$S"
mkdir -p "$S/runtime" "$S/include" "$S/transport" "$S/hip" "$ROOT/build"
cp -r "$REF/runtime/src" "$S/runtime/src"
cp -r "$REF/runtime/include" "$S/runtime/include"
cp -r "$REF/include/." "$S/include/"
cp -r "$REF/transport/include" "$S/transport/include"
cp "$REF/hip/packed.hpp" "$REF/hip/formats.hpp" "$REF/hip/variants.hpp" "$S/hip/"

python3 - "$S" <<'PY'
import sys, pathlib
s = pathlib.Path(sys.argv[1])
def patch(path, pairs):
    p = s / path
    text = p.read_text()
    for old, new in pairs:
        n = text.count(old)
        assert n == 1, f'{path}: expected exactly one match, found {n}: {old[:60]!r}'
        text = text.replace(old, new)
    p.write_text(text)

patch('runtime/src/runtime_internal.hpp', [
    ('struct DraftQuota {\n    unsigned limit = 0, granted = 0;\n    float weight = 1.f;\n    DraftQuota() = default;\n    DraftQuota(const SeqState &s, unsigned k, bool adaptive) : limit(k) {',
     'struct DraftQuota {\n    unsigned limit = 0, granted = 0;\n    float weight = 1.f;\n    const SeqState *seq = nullptr; // B08: the stream behind this quota\n    DraftQuota() = default;\n    DraftQuota(const SeqState &s, unsigned k, bool adaptive) : limit(k), seq(&s) {'),
    ('void allocate_drafts(std::span<DraftQuota> slots, unsigned budget);',
     'void allocate_drafts(std::span<DraftQuota> slots, unsigned budget, unsigned active = 0, int stage = 0);'),
])

patch('runtime/src/spec.cpp', [
    ('void allocate_drafts(std::span<DraftQuota> slots, unsigned budget) {',
     'static void allocate_drafts_source(std::span<DraftQuota> slots, unsigned budget) {'),
    ('static void pack_drafts(std::span<const DraftRequest> requests, const DraftQuota *quotas,',
     '// B08 hook: the source allocation runs first and stays authoritative for capacity.\n'
     'void allocate_drafts(std::span<DraftQuota> slots, unsigned budget, unsigned active, int stage) {\n'
     '    allocate_drafts_source(slots, budget);\n'
     '    b08::topup(slots, budget, active, stage, allocate_drafts_source);\n'
     '}\n\n'
     'static void pack_drafts(std::span<const DraftRequest> requests, const DraftQuota *quotas,'),
    ('    DraftQuota quotas[kSpecSlots];\n    for (unsigned i = 0; i < requests.size(); ++i) {\n        auto *s = requests[i].seq;',
     '    DraftQuota quotas[kSpecSlots];\n    // B08: every request owns a quota, so a cliff-hole stream stays visible to the policy.\n    for (unsigned i = 0; i < requests.size(); ++i)\n        quotas[i] = DraftQuota(*requests[i].seq, 0, e.adaptive);\n    for (unsigned i = 0; i < requests.size(); ++i) {\n        auto *s = requests[i].seq;'),
    ('allocate_drafts({quotas,requests.size()},kSpecBatchRows-std::max(active,unsigned(requests.size())));',
     'allocate_drafts({quotas,requests.size()},kSpecBatchRows-std::max(active,unsigned(requests.size())),active,b08::kStageOffer);'),
])

patch('runtime/src/engine.cpp', [
    ('    if (!any || prefill+decodes >= kSpecBatchRows) return HM_ENGINE_OK;',
     '    // B08: an all-zero batch is still allocated when the policy has a cliff-hole candidate.\n     if ((!any && !b08::any_want({quotas,batch.n_slots}, active, b08::kStageVerify)) ||\n         prefill+decodes >= kSpecBatchRows) return HM_ENGINE_OK;'),
    ('allocate_drafts({quotas,batch.n_slots},kSpecBatchRows-prefill-decodes);',
     'allocate_drafts({quotas,batch.n_slots},kSpecBatchRows-prefill-decodes,active,b08::kStageVerify);'),
])
PY

for f in runtime/src/spec.cpp runtime/src/engine.cpp runtime/src/runtime_internal.hpp; do
    diff -u "$REF/$f" "$S/$f" > "$ROOT/build/patch_$(basename $f).diff" || true
done
echo "== scratch patch applied; hunks:"
cat "$ROOT"/build/patch_*.diff | grep -c "^+" || true