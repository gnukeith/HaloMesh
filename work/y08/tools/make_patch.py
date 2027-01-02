#!/usr/bin/env python3
"""Generate work/y08/patch/0001-dspine2-cert-seam.patch from the READ-ONLY reference-v8
sources.  The "after" text is produced by exact anchored string replacement in the real
files, so every context line in the diff is guaranteed to match the source.  Nothing is
written outside work/y08/patch/."""
import difflib
import hashlib
import pathlib
import sys

SRC = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src")
OUT = pathlib.Path(__file__).resolve().parent.parent / "patch"
W = pathlib.Path(__file__).resolve().parent.parent

# ---- the vendored certificate header: mechanical transform of the tested header --------
tested = (W / "src" / "y08_cert.hpp").read_text()
banner = (
    "// dspine2_cert.hpp - vendored from work/y08/src/y08_cert.hpp (sha256 "
    + hashlib.sha256(tested.encode()).hexdigest()[:16]
    + ").\n"
    "// The ONLY textual changes from the tested header are the namespace lines below and\n"
    "// this banner; see work/y08/patch/ADAPTER.md.\n"
)
vendored = banner + tested.replace("namespace y08 {", "namespace hmrt {\nnamespace dspine2cert {", 1)
vendored = vendored.replace("}  // namespace y08", "}  // namespace dspine2cert\n}  // namespace hmrt", 1)
assert vendored.count("dspine2cert") == 2, "namespace transform did not apply exactly once"

ALLGATHER = '''
// Allgather of a small payload over the existing inline exchange: every rank ends up with
// all three ranks' payloads.  dspine2_agree_error_and_payload only hands back the owner's
// payload, so the certificate needs this.  The checks mirror that function, except for the
// disconnected-fabric case: the agree helper returns local_st there, which would let the
// certificate run on one rank's data alone.  Fail fast instead.
hm_engine_status_t dspine2_inline_allgather(Engine &e, hm_engine_status_t local_st,
                                            const void *payload, uint32_t bytes, void *out3) {
    if (!e.fabric.connected) return HM_ENGINE_E_RDMA;
    if (bytes && (!payload || !out3)) return HM_ENGINE_E_INVALID;
    hm_rdma_inline_exchange_t ex{};
    if (sizeof(uint32_t) + bytes > sizeof(ex.local)) return HM_ENGINE_E_INVALID;
    ex.length = uint32_t(sizeof(uint32_t)) + bytes;
    const uint32_t local_code = uint32_t(local_st);
    std::memcpy(ex.local, &local_code, sizeof(local_code));
    if (bytes) std::memcpy(ex.local + sizeof(local_code), payload, bytes);
    auto st = exchange_inline(e, ex, 0);
    if (st != HM_ENGINE_OK) return st;
    uint32_t codes[3] = {local_code, 0u, 0u};
    for (int p = 0; p < 2; ++p) std::memcpy(&codes[p + 1], ex.peer[p], sizeof(uint32_t));
    std::sort(codes, codes + 3);
    for (uint32_t c : codes)
        if (c != uint32_t(HM_ENGINE_OK)) return hm_engine_status_t(c);
    if (!bytes) return HM_ENGINE_OK;
    uint8_t *out = static_cast<uint8_t *>(out3);
    std::memcpy(out + size_t(e.cfg.rank) * bytes, ex.local + sizeof(local_code), bytes);
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (r == e.cfg.rank) continue;
        const int link = e.fabric.peer_link[r];
        if (link < 0 || unsigned(link) >= HM_RDMA_LINKS) return HM_ENGINE_E_PROTOCOL;
        std::memcpy(out + size_t(r) * bytes, ex.peer[link] + sizeof(uint32_t), bytes);
    }
    return HM_ENGINE_OK;
}
'''

SEAM = '''
        // ---- y08 SEAM (not implemented here; contract in patch/ADAPTER.md) ----
        // dspine2_greedy_cert_step() belongs HERE, after the scoring kernel and before
        // score_red.finish(): it needs only this rank's own slice (score_red.slot.tx, or
        // e.dspine2_cand_vals behind a D2H when the fabric is not zero-copy).  It must
        // return HM_ENGINE_OK with cert_done=false whenever it cannot certify a decision,
        // in which case the verbatim baseline body below runs unchanged.  That is the
        // semantics-preserving fallback: no journal, no extra host RAM, and the worst case
        // is exactly the baseline's own cost for this depth.
        //
        //   bool cert_done = false;
        //   if (greedy && min_cum_prob > 0.0 && dspine2_cert_enabled(e)) {
        //       st = dspine2_greedy_cert_step(e, batch, j, step, bs, k_cand, target_k,
        //                                     score_red, e.dspine2_step_ids_pin + step_id_off,
        //                                     min_cum_prob, step_probs, cum_prob, active_mask,
        //                                     local_agree, &cert_done);
        //       if (st != HM_ENGINE_OK) return st;
        //       if (cert_done) { /* write back local_agree, then continue; */ }
        //   }
        // ---- end y08 SEAM ----
'''

HOST_VISIBLE = '''
hm_engine_status_t F32HostReduction::host_visible(Engine &e) {
    // y08: make this rank's own transmit slice readable on the host WITHOUT running the
    // collective.  F32HostReduction::finish() does sync_producer + run + memcpy; the
    // certificate needs only the first of those.
    if (!count) return HM_ENGINE_OK;
    if (!slot.tx) return HM_ENGINE_E_ABI;  // no mapped tx buffer: caller must D2H
    return sync_producer(e, count) ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}
'''

edits = {
    "kernels/runtime/src/dspine2.cpp": [
        ('#include "dspine2_save_batch.hpp"\n',
         '#include "dspine2_save_batch.hpp"\n#include "dspine2_cert.hpp"\n'),
        ("\nvoid dspine2_merge_topk(const uint32_t *rank_ids,", ALLGATHER + "\nvoid dspine2_merge_topk(const uint32_t *rank_ids,"),
        ("        st = score_red.finish(e, e.dspine2_cand_vals, e.dspine2_step_scores_pin);\n"
         "        if (st != HM_ENGINE_OK) return st;\n",
         SEAM + "        st = score_red.finish(e, e.dspine2_cand_vals, e.dspine2_step_scores_pin);\n"
         "        if (st != HM_ENGINE_OK) return st;\n"),
    ],
    "kernels/runtime/src/collectives.cpp": [
        ("hm_engine_status_t allreduce_f32_to_bf16(Engine &e, const float *dev, uint16_t *out, uint32_t count) {",
         HOST_VISIBLE + "\nhm_engine_status_t allreduce_f32_to_bf16(Engine &e, const float *dev, uint16_t *out, uint32_t count) {"),
    ],
    "kernels/runtime/src/runtime_internal.hpp": [
        ("    hm_engine_status_t finish(Engine &e, float *fallback, float *host_out);\n};",
         "    hm_engine_status_t finish(Engine &e, float *fallback, float *host_out);\n"
         "    hm_engine_status_t host_visible(Engine &e);  // y08: sync only, no collective\n};"),
    ],
}

chunks = []
for rel, subs in edits.items():
    before = (SRC / pathlib.Path(rel).name).read_text()
    after = before
    for old, new in subs:
        if after.count(old) != 1:
            sys.exit("anchor not unique in %s: %r (%d hits)" % (rel, old[:60], after.count(old)))
        after = after.replace(old, new, 1)
    if after == before:
        sys.exit("no change in %s" % rel)
    chunks.append("".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="a/" + rel, tofile="b/" + rel, n=3)))

chunks.append("".join(difflib.unified_diff(
    [], vendored.splitlines(keepends=True),
    fromfile="/dev/null", tofile="b/kernels/runtime/src/dspine2_cert.hpp", n=3)))

header = """From: y08 lane (DSpine2 greedy-default decision certificate)
Subject: [PATCH] dspine2: seam for the greedy decision certificate

STATUS: SEAM ONLY - NOT A BUILDABLE CHANGE, AND NOT DEPLOYABLE.

What this patch adds:
  * kernels/runtime/src/dspine2_cert.hpp  - the certificate, vendored verbatim from
    work/y08/src/y08_cert.hpp except for the namespace lines and a provenance banner.
    That header is compiled and differentially tested by work/y08/src/y08_main.cpp
    (189 checks, 0 failures) against the verbatim reference-v8 host functions.
  * dspine2_inline_allgather() in dspine2.cpp - the transport glue the certificate needs,
    because dspine2_agree_error_and_payload only returns the owner's payload.  The same
    text is compiled and tested in the harness (5 checks: 92 B round trip on all three
    ranks, inline-cap rejection, status propagation, fail-fast on a down fabric).
  * F32HostReduction::host_visible() - sync without running the collective, so the
    certificate can read this rank's own slice out of slot.tx.
  * A comment block marking the exact insertion point in the tail loop.

What this patch deliberately does NOT add: the body of dspine2_greedy_cert_step().
The contract is specified in work/y08/patch/ADAPTER.md and its reference implementation
is run_cert() in work/y08/src/y08_block.inc.  Shipping ~70 lines of unbuilt hot-loop glue
would hand the pre-deploy review gate something it cannot trust; this lane has no HIP
toolchain and cannot compile it.

Every context line below is derived from the read-only reference-v8 sources by exact
anchored replacement, so the diff applies cleanly to them.

"""
OUT.mkdir(parents=True, exist_ok=True)
p = OUT / "0001-dspine2-cert-seam.patch"
p.write_text(header + "".join(chunks))
print("wrote %s (%d bytes)" % (p, p.stat().st_size))
print("vendored header sha256/16 = %s" % hashlib.sha256(vendored.encode()).hexdigest()[:16])
