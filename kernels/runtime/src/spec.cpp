#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace hmrt {

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
static inline hm_context sctx(Engine &e) {
    return hm_context{static_cast<void *>(e.stream), e.device_error};
}

bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }

SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                size_t q_probs_size, uint32_t rows) {
    if (spec_greedy(sp)) return SpecVerifyMode::Greedy;
    /* The last row (V - 1) samples a pure target bonus token; only the V - 1
     * draft rows consume proposal distributions. */
    if (rows <= 1) return SpecVerifyMode::Lossless;
    if (pending_deterministic) return SpecVerifyMode::Missing;
    if (q_probs_size < size_t(rows - 1) * kVocab) return SpecVerifyMode::Missing;
    return SpecVerifyMode::Lossless;
}

SpecVerifyPlan spec_verify_plan(uint32_t pending_draft_count, const uint32_t *pending_drafts,
                                uint32_t start_pos, uint32_t emitted, uint32_t max_tokens) {
    SpecVerifyPlan out;
    uint32_t K = std::min<uint32_t>(pending_draft_count, kSpecMaxDrafts);
    uint32_t out_rem =
        max_tokens == 0 ? kSpecMaxRows : (emitted < max_tokens ? max_tokens - emitted : 0u);
    uint32_t ctx_rem = start_pos < uint32_t(HM_CONTEXT_MAX)
                           ? uint32_t(HM_CONTEXT_MAX) - start_pos
                           : 0u;
    uint32_t V = std::min<uint32_t>({K + 1u, kSpecMaxRows, ctx_rem, out_rem});
    out.rows = V;
    out.drafts = V > 0 ? V - 1u : 0u;
    for (uint32_t i = 0; i < out.drafts; ++i) out.draft_tokens[i] = pending_drafts[i];
    return out;
}

static hm_engine_status_t mtp_full_bf16(Engine &e, const uint16_t *x, const TensorRef &w,
                                        const TensorRef *scale, uint32_t rows, uint16_t *out_full,
                                        uint32_t full_rows) {
    if (w.replicated) return linear_bf16_to_bf16(e, x, w, scale, rows, out_full);
    hm_engine_status_t st = linear_bf16_to_bf16(e, x, w, scale, rows, e.comp_in);
    if (st != HM_ENGINE_OK) return st;
    ops::fill_zero(out_full, size_t(rows) * full_rows * 2);
    ops::copy_cols_bf16(e.comp_in, rows, w.rows, w.row_off, full_rows, out_full);
    return allreduce_bf16_inplace(e, out_full, rows * full_rows);
}

hm_engine_status_t mtp_seed(Engine &e, uint32_t rows, std::span<const int> row_seqslot,
                            uint32_t first, bool committed_only) {
    if (e.w.layers.size() < kLayers + kMtpLayers || !e.w.mtp_main_proj.ptr) return HM_ENGINE_OK;
    if (rows == 0) return HM_ENGINE_OK;
    ops::set_ctx(e.stream, e.device_error);
    hm_context ctx = sctx(e);
    const uint32_t chunk = 64;
    for (uint32_t r0 = first; r0 < first+rows; r0 += chunk) {
        uint32_t cnt = std::min(chunk, first+rows - r0);
        const TensorRef &mp = e.w.mtp_main_proj;
        ops::slice_cols_bf16(e.main_hidden + size_t(r0) * (kMtpLayers * kHidden), cnt,
                             kMtpLayers * kHidden, mp.col_off, mp.cols, e.ffn_out_x);
        hm_weights mw{mp.ptr, e.w.mtp_main_proj_scale.ptr};
        hm_status_t hs = hm_fp8_ue8m0_gemm_wmma_bf16(ctx, e.ffn_out_x, mw, e.tmp_f32, HM_FP32, cnt,
                                                     mp.rows, mp.cols);
        if (hs != HM_OK) return HM_ENGINE_E_HIP;
        hm_engine_status_t st = allreduce_f32_to_bf16(e, e.tmp_f32, e.attn_out_x, cnt * mp.rows);
        if (st != HM_ENGINE_OK) return st;
        if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.attn_out_x),
                            reinterpret_cast<const hm_bf16 *>(e.w.mtp_main_norm.ptr),
                            reinterpret_cast<hm_bf16 *>(e.attn_out_x), cnt, kHidden, 1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        for (int s = 0; s < kMtpStages; ++s) {
            auto &L = e.w.layers[kLayers + s];
            st = mtp_full_bf16(e, e.attn_out_x, L.wkv, &L.wkv_scale, cnt, e.kv_full, kKVDim);
            if (st != HM_ENGINE_OK) return st;
            if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.kv_full),
                                reinterpret_cast<const hm_bf16 *>(L.kv_norm.ptr),
                                reinterpret_cast<hm_bf16 *>(e.kv_full), cnt, kKVDim, 1e-20f) != HM_OK)
                return HM_ENGINE_E_HIP;
            ops::rope_apply(e.kv_full, e.row_pos_dev + r0, cnt, kKVDim, kRopeDim, -1, 0);
            if (hm_window_kv_quant_fp8(ctx, reinterpret_cast<const hm_bf16 *>(e.kv_full),
                                       e.packed_qkv, cnt) != HM_OK)
                return HM_ENGINE_E_HIP;
            if (hm_window_kv_unpack_fp8(ctx, e.packed_qkv,
                                        reinterpret_cast<hm_bf16 *>(e.kv_full), cnt) != HM_OK)
                return HM_ENGINE_E_HIP;
            for (uint32_t i = 0; i < cnt;) {
                int seqslot = row_seqslot[r0 + i];
                uint32_t j = i + 1;
                while (j < cnt && row_seqslot[r0 + j] == seqslot) ++j;
                uint16_t *ring = reinterpret_cast<uint16_t *>(
                    e.mtp_ring + ((size_t(seqslot) * kMtpStages + size_t(s)) * kWindow * kKVDim * 2));
                const auto &seq = *e.slot_seq[seqslot];
                auto scatter = [&](uint32_t start, uint32_t n) {
                    if (n) ops::ring_scatter_bf16(ring, e.kv_full + size_t(start)*kKVDim,
                                                  e.row_pos_dev+r0+start, n);
                };
                const auto pos = e.plan.rows[r0+i].abs_pos;
                if (committed_only) {
                    // The batch was verified in one sweep. Project it together, but
                    // never overwrite a live ring entry with a rejected draft.
                    if (pos < seq.processed && !e.plan.slots[e.plan.rows[r0+i].slot_index].kind)
                        scatter(i,std::min(j-i,seq.processed-pos));
                } else if (seq.capture != kNoPrefix && pos < seq.prefix_end && seq.prefix_end <= pos+j-i) {
                    const auto cut = i+seq.prefix_end-pos;
                    scatter(i, cut-i);
                    constexpr size_t bytes = kPrefixMtpBytes/kMtpStages;
                    auto *dst = e.prefix_data(seq.capture)+kPrefixDraftOffset+size_t(s)*bytes;
                    if (hipMemcpyAsync(dst, ring, bytes, hipMemcpyDeviceToDevice,
                                       static_cast<hipStream_t>(e.stream)) != hipSuccess)
                        return HM_ENGINE_E_HIP;
                    scatter(cut, j-cut);
                } else {
                    scatter(i, j-i);
                }
                i = j;
            }
        }
    }
    return HM_ENGINE_OK;
}

static hm_engine_status_t mtp_moe_top3(Engine &e, const ModelWeights::LayerW &L, uint32_t rows,
                                       const uint16_t *x_norm, uint16_t *out_bf16) {
    hm_context ctx = sctx(e);
    if (rows == 0 || rows > kMtpBlock*kSpecSlots) return HM_ENGINE_E_INVALID;
    if (L.gate_w.replicated) {
        hm_engine_status_t st = linear_bf16_to_f32(e, x_norm, L.gate_w, rows, e.gate_logits);
        if (st != HM_ENGINE_OK) return st;
    } else {
        hm_engine_status_t st = linear_bf16_to_f32(e, x_norm, L.gate_w, rows, e.coll_f32);
        if (st != HM_ENGINE_OK) return st;
        ops::fill_zero(e.gate_logits, size_t(rows) * kMtpExperts * 4);
        ops::copy_cols_f32(e.coll_f32, rows, L.gate_rows, L.gate_off, kMtpExperts, e.gate_logits);
        st = allreduce_f32(e, e.gate_logits, rows * kMtpExperts);
        if (st != HM_ENGINE_OK) return st;
    }
    ops::moe_route(e.gate_logits, L.gate_bias_all, L.gate_bias_vl_all, nullptr, rows, kMtpExperts,
                   kMtpTopK, e.gate_ids, e.gate_routes);
    for (unsigned base = 0; base < rows; base += kDedupChunkRows) {
        hm_moe_dedup md{x_norm+base*kHidden, L.experts_dev, nullptr, nullptr, nullptr,
                        e.gate_ids+base*kMtpTopK, e.gate_routes+base*kMtpTopK,
                        e.moe_dedup_scratch, e.moe_dedup_bytes, e.moe_f32+base*kHidden,
                        std::min(rows-base,kDedupChunkRows), kHidden, kMoeInter/3, kMtpExperts, kMtpTopK};
        if (hm_moe_decode_dedup(ctx, md) != HM_OK) return HM_ENGINE_E_HIP;
    }
    return allreduce_f32_to_bf16(e, e.moe_f32, out_bf16, rows * kHidden);
}

static hm_engine_status_t dspark_draft_batch(Engine &e, const DraftBatch &batch, uint64_t step_id) {
    if (e.w.layers.size() < kLayers+kMtpLayers || !e.w.mtp_main_proj.ptr) return HM_ENGINE_E_INVALID;
    ops::set_ctx(e.stream, e.device_error);
    hm_context ctx = sctx(e);
    const uint32_t B = batch.rows;
    auto stream = static_cast<hipStream_t>(e.stream);
    ops::draft_metadata(e,batch);
    ops::fill_zero(e.x_norm, size_t(B) * kHidden * 2);
    ops::embed_gather(e.w.embed, B, e.group_start_dev, e.x_norm, kHidden);
    hm_engine_status_t st = allreduce_bf16_inplace(e, e.x_norm, B * kHidden);
    if (st != HM_ENGINE_OK) return st;
    ops::expand_hc(e.x_norm, e.h_bf16, B);
    uint16_t *cur = e.h_bf16;
    uint16_t *nxt = e.h_bf16_b;
    const float *pre_src = e.pre_mix;
    uint32_t pre_stride = 4;
    for (int stage = 0; stage < kMtpStages; ++stage) {
        auto &L = e.w.layers[kLayers + stage];
        if (!L.hc_attn_fn.replicated) ops::fill_zero(e.hc_mix, B * 24 * 4);
        ops::hc_proj(cur, reinterpret_cast<const float *>(L.hc_attn_fn.ptr), L.hc_attn_fn.rows,
                     B, L.hc_attn_fn.row_off, 24, e.hc_mix, e.hc_partial, e.hc_counters);
        if (!L.hc_attn_fn.replicated) {
            st = allreduce_f32(e, e.hc_mix, B * 24);
            if (st != HM_ENGINE_OK) return st;
        }
        if (hm_mhc_sinkhorn_fp32(ctx, e.hc_mix, reinterpret_cast<const float *>(L.hc_attn_scale.ptr),
                                 reinterpret_cast<const float *>(L.hc_attn_base.ptr), e.hc_attn24, B) != HM_OK)
            return HM_ENGINE_E_HIP;
        st = ops::hc_pre_rmsnorm(cur, pre_src, pre_stride,
                                 reinterpret_cast<const uint16_t *>(L.attn_norm.ptr), B, e.x_norm);
        if (st != HM_ENGINE_OK) return st;
        st = mtp_full_bf16(e, e.x_norm, L.wq_a, &L.wq_a_scale, B, e.qr_full, kQLora);
        if (st != HM_ENGINE_OK) return st;
        if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.qr_full),
                            reinterpret_cast<const hm_bf16 *>(L.q_norm.ptr),
                            reinterpret_cast<hm_bf16 *>(e.qr_full), B, kQLora, 1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        st = linear_bf16_to_bf16(e, e.qr_full, L.wq_b, &L.wq_b_scale, B, e.q_buf);
        if (st != HM_ENGINE_OK) return st;
        st = mtp_full_bf16(e, e.x_norm, L.wkv, &L.wkv_scale, B, e.kv_full, kKVDim);
        if (st != HM_ENGINE_OK) return st;
        if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.kv_full),
                            reinterpret_cast<const hm_bf16 *>(L.kv_norm.ptr),
                            reinterpret_cast<hm_bf16 *>(e.kv_full), B, kKVDim, 1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        ops::rope_apply(e.kv_full, e.group_last_dev, B, kKVDim, kRopeDim, -1, 0);
        if (hm_window_kv_quant_fp8(ctx, reinterpret_cast<const hm_bf16 *>(e.kv_full),
                                   e.packed_qkv, B) != HM_OK ||
            hm_window_kv_unpack_fp8(ctx, e.packed_qkv, reinterpret_cast<hm_bf16 *>(e.kv_full), B) !=
                HM_OK)
            return HM_ENGINE_E_HIP;
        ops::draft_context(e,batch,stage);
        hm_attention pa{};
        pa.q = reinterpret_cast<const hm_bf16 *>(e.q_buf);
        pa.kv = reinterpret_cast<const hm_bf16 *>(e.attn_kv);
        pa.indices = e.attn_idx_batch;
        pa.positions = e.group_last_dev;
        pa.sink = reinterpret_cast<const float *>(L.sink.ptr);
        pa.tree = nullptr;
        pa.output = e.attn_packed;
        pa.m = B;
        pa.heads = L.local_heads;
        pa.n = batch.size*batch.width;
        pa.width = batch.width;
        pa.layer = 0;
        pa.tree_start = 0;
        if (hm_sparse_mla(ctx, pa) != HM_OK) return HM_ENGINE_E_HIP;
        ops::unpack_fp8_rows(e.attn_packed, e.q_buf, B * L.local_heads);
        uint16_t *wo_a_out = reinterpret_cast<uint16_t *>(e.attn_packed);
        st = apply_wo_a(e, L, B, e.q_buf, wo_a_out);
        if (st != HM_ENGINE_OK) return st;
        st = linear_bf16_to_bf16(e, wo_a_out, L.wo_b, &L.wo_b_scale, B, e.attn_out_x);
        if (st != HM_ENGINE_OK) return st;
        st = allreduce_bf16_inplace(e, e.attn_out_x, B * kHidden);
        if (st != HM_ENGINE_OK) return st;
        ops::hc_post(e.attn_out_x, cur, e.hc_attn24, B, nxt);
        std::swap(cur, nxt);
        if (!L.hc_ffn_fn.replicated) ops::fill_zero(e.hc_mix, B * 24 * 4);
        ops::hc_proj(cur, reinterpret_cast<const float *>(L.hc_ffn_fn.ptr), L.hc_ffn_fn.rows, B,
                     L.hc_ffn_fn.row_off, 24, e.hc_mix, e.hc_partial, e.hc_counters);
        if (!L.hc_ffn_fn.replicated) {
            st = allreduce_f32(e, e.hc_mix, B * 24);
            if (st != HM_ENGINE_OK) return st;
        }
        if (hm_mhc_sinkhorn_fp32(ctx, e.hc_mix, reinterpret_cast<const float *>(L.hc_ffn_scale.ptr),
                                 reinterpret_cast<const float *>(L.hc_ffn_base.ptr), e.hc_ffn24, B) != HM_OK)
            return HM_ENGINE_E_HIP;
        st = ops::hc_pre_rmsnorm(cur, e.hc_attn24, 24,
                                 reinterpret_cast<const uint16_t *>(L.ffn_norm.ptr), B, e.x_norm);
        if (st != HM_ENGINE_OK) return st;
        st = mtp_moe_top3(e, L, B, e.x_norm, e.ffn_out_x);
        if (st != HM_ENGINE_OK) return st;
        ops::hc_post(e.ffn_out_x, cur, e.hc_ffn24, B, nxt);
        std::swap(cur, nxt);
        pre_src = e.hc_ffn24;
        pre_stride = 24;
    }
    st = ops::hc_pre_rmsnorm(cur, pre_src, pre_stride,
                             reinterpret_cast<const uint16_t *>(e.w.mtp_norm.ptr), B, e.x_norm);
    if (st != HM_ENGINE_OK) return st;
    st = linear_bf16_to_f32(e, e.x_norm, e.w.head, B, e.index_logits);
    if (st != HM_ENGINE_OK) return st;
    // The Markov term depends on the last pick. Advance a depth at a time,
    // compacting only live sequences and preserving each sequence's RNG counters.
    for (unsigned depth = 0; depth < e.dspark_k; ++depth) {
        SeqState *seqs[kSpecSlots];
        unsigned count = 0;
        bool greedy = false;
        for (unsigned i = 0; i < batch.size; ++i) {
            auto &s = batch.slots[i];
            if (depth >= s.count) continue;
            auto &seq = *e.slot_seq[s.slot];
            seqs[count] = &seq;
            e.arg_host_buf[count] = depth ? seq.pending_drafts[depth-1] : s.anchor;
            e.arg_host_buf[batch.size+count] = s.base+depth;
            greedy |= spec_greedy(seq.sp);
            ++count;
        }
        if (!count) break;
        std::fill(e.arg_host_buf+count,e.arg_host_buf+batch.size,0u);
        if (hipMemcpyAsync(e.group_start_dev, e.arg_host_buf, (batch.size+count)*4,
                           hipMemcpyHostToDevice,stream) != hipSuccess) return HM_ENGINE_E_HIP;
        constexpr unsigned dim = 256;
        ops::fill_zero(e.tmp_bf16,count*dim*2);
        ops::embed_gather(e.w.markov_embed,count,e.group_start_dev,e.tmp_bf16,dim);
        st = allreduce_bf16_inplace(e,e.tmp_bf16,count*dim);
        if (st != HM_ENGINE_OK) return st;
        // At 64 slots the bias exceeds coll_f32. Keep it above the output in tmp_f32.
        const size_t logits = size_t(count)*e.w.head_rows;
        if (2*logits*sizeof(float) > kTmpF32Bytes) return HM_ENGINE_E_CAPACITY;
        float *bias = e.tmp_f32+logits;
        st = linear_bf16_to_f32(e,e.tmp_bf16,e.w.markov_head,count,bias);
        if (st != HM_ENGINE_OK) return st;
        ops::head_add_markov(e.index_logits,bias,count,e.w.head_rows,
                             e.group_start_dev+batch.size,e.tmp_f32);
        uint32_t picks[kSpecSlots]{};
        if (greedy) {
            ops::logits_local_argmax(e.tmp_f32,count,e.w.head_rows,e.w.head_off,e.tmp_u32,
                                     reinterpret_cast<float *>(e.tmp_u32+count));
            st = readback_args(e,count);
            if (st != HM_ENGINE_OK) return st;
            float scores[kSpecSlots];
            std::memcpy(scores,e.arg_host_buf+count,count*sizeof(float));
            st = inline_pick_batch(e,scores,e.arg_host_buf,count,picks);
            if (st != HM_ENGINE_OK) return st;
        }
        for (unsigned i = 0; i < count; ++i) {
            auto &seq = *seqs[i];
            const auto &dp = seq.sp;
            if (!spec_greedy(dp)) {
                auto &raw = e.p_raw_buf;
                auto &prob = e.p_probs_buf;
                st = gather_full_logits(e,e.tmp_f32+i*e.w.head_rows,e.w.head_rows,e.w.head_off,raw.data());
                if (st != HM_ENGINE_OK) return st;
                build_distribution(raw.data(),kVocab,dp.temperature,dp.top_k,dp.top_p,prob);
                seq.pending_q_probs.insert(seq.pending_q_probs.end(),prob.begin(),prob.end());
                Rng rng(mix64(dp.seed ^ (step_id*0x9e3779b97f4a7c15ULL) ^
                              (uint64_t(seq.seq_id)<<32) ^ (seq.emitted*131u+1000u+depth)));
                picks[i] = sample_distribution(prob,rng);
            }
            seq.pending_drafts[depth] = picks[i];
            seq.pending_draft_count = depth+1;
            seq.pending_q_deterministic = spec_greedy(dp);
        }
    }
    return HM_ENGINE_OK;
}

namespace {
constexpr uint32_t block_rows = kDflyRows;
constexpr uint32_t draft_rope = 28;
const uint16_t *bf(const TensorRef &t) { return reinterpret_cast<const uint16_t *>(t.ptr); }
const float *fp(const TensorRef &t) { return reinterpret_cast<const float *>(t.ptr); }

hm_engine_status_t embed(Engine &e, uint32_t rows, uint32_t token, const uint16_t **result) {
    OutputReduction reduction;
    auto st = reduction.begin(e, rows*kHidden, false);
    if (st != HM_ENGINE_OK) return st;
    auto *local = reduction.dest(e.attn_out_x);
    ops::fill_zero(local, size_t(rows)*kHidden*2);
    ops::embed_gather(e.w.embed, rows, rows == 1 ? nullptr : e.group_start_dev, local, kHidden, token);
    return reduction.finish(e, local, e.attn_out_x, result);
}

hm_engine_status_t finish_kv(Engine &e, const ModelWeights::LayerW &l, uint32_t rows, uint32_t slot) {
    auto *kv = e.kv_full + slot*kKVDim;
    if (hm_rmsnorm_bf16(sctx(e), kv, bf(l.kv_norm), kv, rows, kKVDim, 1e-20f) != HM_OK)
        return HM_ENGINE_E_HIP;
    ops::rope_apply(kv, e.group_last_dev + slot, rows, kKVDim, kRopeDim, draft_rope, 0);
    return HM_ENGINE_OK;
}

hm_engine_status_t finish_query(Engine &e, const ModelWeights::LayerW &l, uint32_t rows) {
    if (hm_rmsnorm_bf16(sctx(e), e.qr_full, bf(l.q_norm), e.qr_full, rows, kQLora, 1e-20f) != HM_OK)
        return HM_ENGINE_E_HIP;
    return linear_bf16_to_bf16(e, e.qr_full, l.wq_b, nullptr, rows, e.q_buf);
}

hm_engine_status_t draft_attention(Engine &e, const SeqState &seq, uint32_t stage, uint32_t pos,
                                   const uint16_t **result) {
    const auto &l = e.w.dfly->layers[stage];
    auto st = linear_bf16_to_bf16(e, e.x_norm, l.wkv, nullptr, block_rows, e.kv_full);
    if (st != HM_ENGINE_OK) return st;
    st = finish_kv(e, l, block_rows, 0);
    if (st != HM_ENGINE_OK) return st;
    st = linear_bf16_to_bf16(e, e.x_norm, l.wq_a, nullptr, block_rows, e.qr_full);
    if (st != HM_ENGINE_OK) return st;
    st = finish_query(e, l, block_rows);
    if (st != HM_ENGINE_OK) return st;
    ops::dfly_context(e, seq, stage, pos);
    ops::rope_apply_heads(e.q_buf, e.group_last_dev, block_rows, l.local_heads,
                          kHeadDim, kRopeDim, draft_rope);
    ops::dfly_attention(e, l, pos);
    auto *wo = reinterpret_cast<uint16_t *>(e.attn_packed);
    st = apply_wo_a(e, l, block_rows, e.q_buf, wo);
    if (st != HM_ENGINE_OK) return st;
    OutputReduction reduction;
    st = reduction.begin(e, block_rows*kHidden, true);
    if (st != HM_ENGINE_OK) return st;
    auto *local = reduction.dest(e.tmp_f32);
    st = linear_bf16_to_f32(e, wo, l.wo_b, block_rows, local);
    if (st != HM_ENGINE_OK) return st;
    return reduction.finish(e, local, e.attn_out_x, result);
}

hm_engine_status_t draft_moe(Engine &e, const ModelWeights::LayerW &l, const uint16_t **result) {
    auto st = linear_bf16_to_f32(e, e.x_norm, l.gate_w, block_rows, e.gate_logits);
    if (st != HM_ENGINE_OK) return st;
    ops::moe_route(e.gate_logits, fp(l.gate_bias), nullptr, nullptr, block_rows, kMtpExperts,
                   kMtpTopK, e.gate_ids, e.gate_routes, true);
    OutputReduction reduction;
    st = reduction.begin(e, block_rows*kHidden, true);
    if (st != HM_ENGINE_OK) return st;
    hm_moe_dedup md{e.x_norm, l.experts_dev, bf(l.sh_w1), bf(l.sh_w3), bf(l.sh_w2),
                    e.gate_ids, e.gate_routes, e.moe_dedup_scratch, e.moe_dedup_bytes,
                    reduction.dest(e.moe_f32), block_rows, kHidden, kMoeInter/3, kMtpExperts, kMtpTopK};
    if (hm_moe_decode_dedup(sctx(e), md) != HM_OK) return HM_ENGINE_E_HIP;
    return reduction.finish(e, md.y, e.ffn_out_x, result);
}

hm_engine_status_t backbone(Engine &e, const SeqState &seq, uint32_t anchor, uint32_t pos) {
    const auto &w = *e.w.dfly;
    auto stream = static_cast<hipStream_t>(e.stream);
    for (unsigned i = 0; i < block_rows; ++i) {
        e.arg_host_buf[i] = i ? kNoiseToken : anchor;
        e.arg_host_buf[8+i] = pos+i;
    }
    if (hipMemcpyAsync(e.group_start_dev, e.arg_host_buf, block_rows*4, hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.group_last_dev, e.arg_host_buf+8, block_rows*4, hipMemcpyHostToDevice, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    const uint16_t *result = nullptr;
    auto st = embed(e, block_rows, anchor, &result);
    if (st != HM_ENGINE_OK) return st;
    // Both initial correction slots use the unmodified anchor. Keep its normalized
    // embedding immediately after the six live backbone rows.
    ops::dfly_norm(result, bf(w.embed_norm), e.x_norm + block_rows*kHidden, 1);
    // The mutable anchor and noise rows must survive the next collective.
    if (hipMemcpyAsync(e.x_norm, result, block_rows*kHidden*2, hipMemcpyDeviceToDevice, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (result != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
    if (pos && seq.dfly_prev_valid) {
        if (seq.dfly_prev_pos != pos-1) return HM_ENGINE_E_PROTOCOL;
        auto *u = e.ffn_out_x;
        ops::dfly_norm(e.x_norm, bf(w.enorm), u, 1);
        ops::dfly_norm(seq.dfly_prev_x_norm, bf(w.hnorm), u+kHidden, 1);
        OutputReduction reduction;
        st = reduction.begin(e, kHidden, true);
        if (st != HM_ENGINE_OK) return st;
        auto *local = reduction.dest(e.tmp_f32);
        st = linear_bf16_to_f32(e, u+w.eh_proj.col_off, w.eh_proj, 1, local);
        if (st != HM_ENGINE_OK) return st;
        st = reduction.finish(e, local, e.attn_out_x, &result);
        if (st != HM_ENGINE_OK) return st;
        ops::dfly_fuse(e.x_norm, bf(w.gate), result);
        if (result != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
    }
    auto *cur = e.h_bf16, *next = e.h_bf16_b;
    ops::expand_hc(e.x_norm, cur, block_rows);
    ops::dfly_norm(e.x_norm, bf(w.layers[0].attn_norm), e.x_norm, block_rows);
    for (unsigned i = 0; i < 3; ++i) {
        const auto &l = w.layers[i];
        for (bool ffn : {false, true}) {
            float *mix = ffn ? e.hc_ffn24 : e.hc_attn24;
            ops::hc_proj(cur, fp(ffn ? l.hc_ffn_fn : l.hc_attn_fn), 24, block_rows,
                         0, 24, e.hc_mix, e.hc_partial, e.hc_counters);
            if (hm_mhc_sinkhorn_fp32(sctx(e), e.hc_mix, fp(ffn ? l.hc_ffn_scale : l.hc_attn_scale),
                                     fp(ffn ? l.hc_ffn_base : l.hc_attn_base), mix, block_rows) != HM_OK)
                return HM_ENGINE_E_HIP;
            st = ffn ? draft_moe(e, l, &result) : draft_attention(e, seq, i, pos, &result);
            if (st != HM_ENGINE_OK) return st;
            ops::hc_post(result, cur, mix, block_rows, next);
            if (result != (ffn ? e.ffn_out_x : e.attn_out_x) &&
                (st = record_consumed(e)) != HM_ENGINE_OK) return st;
            std::swap(cur, next);
            const auto &norm = !ffn ? l.ffn_norm : i == 2 ? w.final_norm : w.layers[i+1].attn_norm;
            ops::dfly_pre_norm(cur, mix, bf(norm), e.x_norm);
        }
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t correct_slot(Engine &e, uint32_t j, uint32_t pos, uint32_t prev) {
    const auto &w = *e.w.dfly;
    const auto &l = w.correction;
    const auto *z = e.x_norm + j*kHidden;
    auto *u = e.ffn_out_x;
    if (j > 1) {
        const uint16_t *embedding = nullptr;
        auto status = embed(e, 1, prev, &embedding);
        if (status != HM_ENGINE_OK) return status;
        ops::dfly_norm(embedding, bf(w.embed_norm), u, 1);
        if (embedding != e.attn_out_x && (status = record_consumed(e)) != HM_ENGINE_OK) return status;
    }
    const auto *input = j > 1 ? u : e.x_norm + block_rows*kHidden;
    auto st = ops::dfly_project(e, input, int(j));
    if (st != HM_ENGINE_OK) return st;
    st = finish_kv(e, l, 1, j);
    if (st != HM_ENGINE_OK || !j) return st;
    // This helper uses unclamped BF16 SiLU, unlike the routed expert activation.
    ops::vision_silu_mul(e.comp_in, e.comp_latent, 1, w.gate_proj.rows);
    OutputReduction reduction;
    st = reduction.begin(e, 2*kHidden, true);
    if (st != HM_ENGINE_OK) return st;
    auto *local = reduction.dest(e.tmp_f32);
    st = linear_bf16_to_f32(e, e.comp_latent, w.down_proj, 1, local);
    if (st != HM_ENGINE_OK) return st;
    st = finish_query(e, l, 1);
    if (st != HM_ENGINE_OK) return st;
    ops::rope_apply_heads(e.q_buf, e.group_last_dev+j, 1, l.local_heads, kHeadDim, kRopeDim, draft_rope);
    // The first 640 records from the third backbone read are still live.
    ops::dfly_correction(e, j, pos+j, e.comp_key);
    auto *wo = reinterpret_cast<uint16_t *>(e.attn_packed);
    st = apply_wo_a(e, l, 1, e.q_buf, wo);
    if (st != HM_ENGINE_OK) return st;
    st = linear_bf16_to_f32(e, wo, l.wo_b, 1, local+kHidden);
    if (st != HM_ENGINE_OK) return st;
    const uint16_t *result = nullptr;
    st = reduction.finish(e, local, u, &result);
    if (st != HM_ENGINE_OK) return st;
    ops::add_bf16(result, result+kHidden, u, kHidden);
    if (result != u && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
    ops::add_bf16(z, u, u, kHidden);
    return HM_ENGINE_OK;
}
} // namespace

static hm_engine_status_t dfly_draft(Engine &e, SeqState &seq, uint32_t anchor, uint32_t pos,
                                     uint64_t step, unsigned count) {
    auto st = backbone(e, seq, anchor, pos);
    if (st != HM_ENGINE_OK) return st;
    const auto &head = e.w.head;
    const bool greedy = spec_greedy(seq.sp);
    const uint32_t k = greedy ? std::min(head.rows, (e.shortlist + 2)/3) : 0;
    if (k) {
        st = linear_bf16_to_f32(e, e.x_norm+kHidden, head, 5, e.index_logits);
        if (st != HM_ENGINE_OK) return st;
        ops::dfly_shortlist(e.index_logits, head.rows, k, e.cand_ids);
    }
    auto &raw = e.p_raw_buf;
    auto &probs = e.p_probs_buf;
    ops::dfly_norm(e.x_norm, bf(e.w.dfly->hidden_norm), e.h_bf16, block_rows);
    st = ops::dfly_project(e, e.h_bf16, -1);
    if (st != HM_ENGINE_OK) return st;
    uint32_t prev = anchor;
    for (uint32_t j = 0; j <= count; ++j) {
        st = correct_slot(e, j, pos, prev);
        if (st != HM_ENGINE_OK) return st;
        if (!j) continue;
        auto *ids = k ? e.cand_ids + (j-1)*k : nullptr;
        if (ids) {
            auto ctx = sctx(e);
            auto hs = head.is_zip3
                ? hm_zip3_gemv_indexed(ctx, e.ffn_out_x, head.zip3, ids, e.index_logits, k, head.rows, kHidden)
                : hm_bf16_gemv_indexed(ctx, e.ffn_out_x, bf(head), ids, e.index_logits, k, head.rows, kHidden);
            if (hs != HM_OK) return HM_ENGINE_E_HIP;
        } else {
            st = linear_bf16_to_f32(e, e.ffn_out_x, head, 1, e.index_logits);
            if (st != HM_ENGINE_OK) return st;
        }
        if (greedy) {
            ops::logits_local_argmax(e.index_logits, 1, k ? k : head.rows, head.row_off,
                                     e.tmp_u32, reinterpret_cast<float *>(e.tmp_u32+1), ids);
            st = readback_pick(e, &prev);
            if (st != HM_ENGINE_OK) return st;
        } else {
            st = gather_full_logits(e, e.index_logits, head.rows, head.row_off, raw.data());
            if (st != HM_ENGINE_OK) return st;
            build_distribution(raw.data(), kVocab, seq.sp.temperature, seq.sp.top_k, seq.sp.top_p, probs);
            seq.pending_q_probs.insert(seq.pending_q_probs.end(), probs.begin(), probs.end());
            Rng rng(mix64(seq.sp.seed ^ (step * 0x9e3779b97f4a7c15ULL) ^
                          (uint64_t(seq.seq_id) << 32) ^ (seq.emitted*131u + 1000u + j)));
            prev = sample_distribution(probs, rng);
        }
        seq.pending_drafts[j-1] = prev;
    }
    seq.pending_draft_count = count;
    seq.pending_q_deterministic = greedy;
    return HM_ENGINE_OK;
}

void TokenHistory::append(uint32_t token) {
    if (tokens.empty()) {
        tokens.resize(capacity);
        previous.resize(capacity);
        latest.resize(capacity);
    }
    tokens[end++ % capacity] = token;
    if (end < 4) return;
    uint64_t key = 0;
    for (uint32_t i = end - 4; i < end; ++i) key = key * 131071 + at(i);
    uint32_t &head = latest[mix64(key) % capacity];
    previous[(end - 1) % capacity] = head;
    head = end;
}

uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit, uint32_t minimum) {
    if (h.end < minimum + 6 || !limit) return 0;
    const uint32_t first = h.end > h.capacity ? h.end - h.capacity : 0;
    uint32_t best = 0, source = 0, p = h.end;
    // Absolute end offsets expire on wrap. Bound collision work and compare actual tokens.
    for (int probe = 0; probe < 64; ++probe) {
        p = h.previous[(p - 1) % h.capacity];
        if (p < first + minimum) break;
        if (h.end - p < 6) continue;
        uint32_t n = 0;
        while (n < 12 && p - first > n && h.at(p - 1 - n) == h.at(h.end - 1 - n)) ++n;
        if (n >= minimum && (n > best || (n == best && h.end - source < limit))) {
            best = n;
            source = p;
            if (best == 12 && h.end - source >= limit) break;
        }
    }
    if (!best) return 0;
    uint32_t cap = best >= 10 ? kSpecMaxDrafts : best >= 6 ? 48u : 24u;
    uint32_t count = std::min({limit, cap, h.end - source});
    for (uint32_t j = 0; j < count; ++j) drafts[j] = h.at(source + j);
    return count;
}

hm_engine_status_t plan_drafts(Engine &e, std::span<const DraftRequest> requests,
                               unsigned active, DraftBatch &batch) {
    batch = {};
    if (requests.size() > kSpecSlots) return HM_ENGINE_E_CAPACITY;
    static_assert(kMaxSeqSlots <= 64);
    uint64_t seen = 0;
    for (auto [s,anchor] : requests) {
        if (!s || s->slot < 0 || s->slot >= kMaxSeqSlots || anchor >= kVocab ||
            (seen & (uint64_t(1)<<s->slot))) return HM_ENGINE_E_PROTOCOL;
        seen |= uint64_t(1)<<s->slot;
    }
    for (auto [s,anchor] : requests) {
        s->pending_draft_count = 0;
        s->pending_q_probs.clear();
        s->pending_q_deterministic = s->suffix_hit = false;
        if (s->finished || !(s->sp.flags & 1u) || s->processed >= HM_CONTEXT_MAX-1) continue;
        unsigned remaining = HM_CONTEXT_MAX-s->processed-1;
        if (s->sp.max_tokens) {
            if (s->emitted >= s->sp.max_tokens) continue;
            remaining = std::min(remaining,s->sp.max_tokens-s->emitted-1);
        }
        if (!remaining) continue;
        if (spec_greedy(s->sp)) {
            auto n = ngram_draft(s->history,s->pending_drafts,e.suffix_limit,e.suffix_min);
            if (n >= 6) {
                s->pending_q_deterministic = s->suffix_hit = true;
                s->pending_draft_count = std::min({n,remaining,s->draft_cap(active,e.adaptive)});
                continue;
            }
        }
        unsigned k = std::min({remaining,s->draft_cap(active,e.adaptive),
                               e.w.dfly ? kDflyRows-1 : e.dspark_k});
        if (!k || (e.w.dfly && s->processed+kDflyRows > HM_CONTEXT_MAX)) continue;
        if (!spec_greedy(s->sp)) s->pending_q_probs.reserve(size_t(k)*kVocab);
        auto &slot = batch.slots[batch.size++];
        slot = {batch.rows,k,anchor,unsigned(s->slot),s->processed};
        batch.width = std::max(batch.width,slot.window()+k);
        batch.rows += k;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t propose_batch(Engine &e, std::span<const DraftRequest> requests,
                                 unsigned active, uint64_t step) {
    DraftBatch batch;
    auto st = plan_drafts(e,requests,active,batch);
    if (st != HM_ENGINE_OK || !batch.size) return st;
    for (auto &request : requests) {
        auto *s = request.seq;
        if (unsigned(s->slot) >= e.slot_seq.size() || e.slot_seq[s->slot] != s)
            return HM_ENGINE_E_PROTOCOL;
    }
    if (!e.w.dfly) return dspark_draft_batch(e,batch,step);
    for (unsigned i = 0; i < batch.size; ++i) {
        auto &s = batch.slots[i];
        st = dfly_draft(e,*e.slot_seq[s.slot],s.anchor,s.pos,step,s.count);
        if (st != HM_ENGINE_OK) return st;
    }
    return HM_ENGINE_OK;
}

} // namespace hmrt
