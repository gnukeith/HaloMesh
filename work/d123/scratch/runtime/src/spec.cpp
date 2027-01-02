#include "runtime_internal.hpp"
#include "dspine2_shape.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <bit>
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

void spec_q_release(Engine &e, SeqState &s) {
    for (uint32_t j = 0; j < kMaxDraftBlock; ++j) {
        uint16_t row = s.pending_q_sharded_rows[j].slab_row;
        if (row < kSpecQSlabRows) {
            e.spec_q_slab_mask &= ~(uint64_t(1) << row);
            s.pending_q_sharded_rows[j] = {};
        }
    }
    s.pending_q_sharded = false;
    s.pending_q_temp = 0.f;
    s.pending_q_sharded_count = 0;
    s.pending_q_sparse.clear();
}

int spec_q_alloc_row(Engine &e) {
    if (!e.spec_q_logits || e.spec_q_slab_mask == ~uint64_t(0)) return -1;
    int idx = std::countr_one(e.spec_q_slab_mask);
    e.spec_q_slab_mask |= (uint64_t(1) << idx);
    return idx;
}

static bool spec_q_reserve(Engine &e, SeqState &s, uint32_t count, uint32_t head_rows) {
    spec_q_release(e, s);
    if (!spec_unfiltered(s.sp) || !count || count > kMaxDraftBlock || !e.spec_q_logits ||
        !head_rows || head_rows > kSpecQMaxHeadRows || e.cfg.rank >= 3)
        return false;
    if (uint32_t(std::popcount(~e.spec_q_slab_mask)) < count) return false;
    for (uint32_t j = 0; j < count; ++j) {
        int row = spec_q_alloc_row(e);
        if (row < 0) {
            spec_q_release(e, s);
            return false;
        }
        s.pending_q_sharded_rows[j] = {};
        s.pending_q_sharded_rows[j].slab_row = uint16_t(row);
    }
    s.pending_q_sharded = true;
    s.pending_q_temp = s.sp.temperature;
    s.pending_q_sharded_count = 0;
    return true;
}

static hm_engine_status_t draft_sample_sharded_depth(Engine &e, const float *local_logits,
                                                     uint32_t n_local, uint32_t col_off,
                                                     uint32_t count, SeqState *const *seqs,
                                                     const uint8_t *use_sharded,
                                                     uint32_t draft_idx, uint32_t rng_depth,
                                                     uint64_t step_id, uint32_t *picks) {
    uint32_t sh_idx[kSpecSlots];
    SeqState *sh_seq[kSpecSlots];
    float inv_t[kSpecSlots];
    uint32_t n_sh = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (!use_sharded[i]) continue;
        sh_idx[n_sh] = i;
        sh_seq[n_sh] = seqs[i];
        inv_t[n_sh] = spec_inv_temp(seqs[i]->sp.temperature);
        ++n_sh;
    }
    if (!n_sh) return HM_ENGINE_OK;
    static_assert(size_t(kSpecSlots) * sizeof(ops::SoftmaxStatsParams) <= 4096u * sizeof(uint32_t));
    static_assert(size_t(kSpecSlots) * sizeof(ops::SampleShardParams) <= 4096u * sizeof(uint32_t));
    auto stream = static_cast<hipStream_t>(e.stream);
    auto *h_in = reinterpret_cast<uint8_t *>(e.arg_host_buf + kMaxRows);
    auto *h_out = reinterpret_cast<uint8_t *>(e.arg_host_buf + kMaxRows + 4096);
    auto *d_in = reinterpret_cast<uint8_t *>(e.tmp_u32 + 16384);
    auto *d_out = reinterpret_cast<uint8_t *>(e.tmp_u32 + 32768);

    auto *h_sp = reinterpret_cast<ops::SoftmaxStatsParams *>(h_in);
    for (uint32_t k = 0; k < n_sh; ++k) {
        uint16_t slab_row = sh_seq[k]->pending_q_sharded_rows[draft_idx].slab_row;
        if (slab_row >= kSpecQSlabRows) return HM_ENGINE_E_PROTOCOL;
        h_sp[k] = {sh_idx[k], uint32_t(slab_row), UINT32_MAX, inv_t[k]};
    }
    auto *d_sp = reinterpret_cast<ops::SoftmaxStatsParams *>(d_in);
    auto *d_max = reinterpret_cast<float *>(d_out);
    auto *d_sum = d_max + n_sh;
    if (hipMemcpyAsync(d_sp, h_sp, size_t(n_sh) * sizeof(ops::SoftmaxStatsParams),
                       hipMemcpyHostToDevice, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    ops::logits_softmax_stats(local_logits, d_sp, n_sh, n_local, d_max, d_sum,
                              e.spec_q_logits, kSpecQMaxHeadRows);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpyAsync(h_out, d_max, size_t(n_sh) * 2u * sizeof(float),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        !sync_producer(e, n_sh))
        return HM_ENGINE_E_HIP;

    const auto *h_max = reinterpret_cast<const float *>(h_out);
    const auto *h_sum = h_max + n_sh;
    ShardedSoftmaxGlobal globals[kSpecSlots];
    hm_engine_status_t st =
        exchange_softmax_stats(e, h_max, h_sum, nullptr, nullptr, n_sh, globals);
    if (st != HM_ENGINE_OK) return st;

    const int me = int(e.cfg.rank);
    int owners[kSpecSlots];
    uint32_t owned_pos[kSpecSlots];
    uint32_t owned_count = 0;
    auto *h_samp = reinterpret_cast<ops::SampleShardParams *>(h_in);
    for (uint32_t k = 0; k < n_sh; ++k) {
        auto &seq = *sh_seq[k];
        const auto &dp = seq.sp;
        Rng rng(mix64(dp.seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                      (uint64_t(seq.seq_id) << 32) ^ (seq.emitted * 131u + 1000u + rng_depth)));
        float local_target = 0.f;
        select_sharded_owner(globals[k].w, globals[k].local_sum, rng.uniform01(), owners[k],
                             local_target);
        if (owners[k] == me) {
            owned_pos[owned_count] = k;
            h_samp[owned_count] = {sh_idx[k], inv_t[k], globals[k].local_max[me], local_target};
            ++owned_count;
        }
    }

    uint32_t local_tokens[kSpecSlots]{};
    float local_sampled_logits[kSpecSlots]{};
    if (owned_count > 0) {
        auto *d_samp = reinterpret_cast<ops::SampleShardParams *>(d_in);
        auto *d_tok = reinterpret_cast<uint32_t *>(d_out);
        auto *d_lg = reinterpret_cast<float *>(d_tok + owned_count);
        if (hipMemcpyAsync(d_samp, h_samp, size_t(owned_count) * sizeof(ops::SampleShardParams),
                           hipMemcpyHostToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        ops::logits_sample_shard(local_logits, d_samp, owned_count, n_local, col_off, d_tok, d_lg);
        if (hipGetLastError() != hipSuccess ||
            hipMemcpyAsync(h_out, d_tok, size_t(owned_count) * 2u * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, owned_count))
            return HM_ENGINE_E_HIP;
        const auto *rtok = reinterpret_cast<const uint32_t *>(h_out);
        const auto *rlg = reinterpret_cast<const float *>(rtok + owned_count);
        for (uint32_t m = 0; m < owned_count; ++m) {
            local_tokens[owned_pos[m]] = rtok[m];
            local_sampled_logits[owned_pos[m]] = rlg[m];
        }
    }

    uint32_t out_tokens[kSpecSlots]{};
    float out_logits[kSpecSlots]{};
    st = exchange_sharded_samples(e, owners, local_tokens, local_sampled_logits, true, n_sh,
                                  out_tokens, out_logits);
    if (st != HM_ENGINE_OK) return st;

    for (uint32_t k = 0; k < n_sh; ++k) {
        double qd = std::isfinite(out_logits[k])
                        ? std::exp(double(out_logits[k]) * double(inv_t[k]) -
                                   double(globals[k].max_v)) /
                              globals[k].sum_v
                        : 0.0;
        if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;
        auto &seq = *sh_seq[k];
        auto &dq = seq.pending_q_sharded_rows[draft_idx];
        dq.max_q = globals[k].max_v;
        dq.sum_q = globals[k].sum_v;
        dq.q_d = qd;
        seq.pending_q_sharded_count = draft_idx + 1u;
        picks[sh_idx[k]] = out_tokens[k];
    }
    return HM_ENGINE_OK;
}

SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                size_t q_probs_size, uint32_t rows, uint32_t q_sharded_count,
                                uint32_t q_sparse_count) {
    if (spec_greedy(sp)) return SpecVerifyMode::Greedy;
    /* The last row (V - 1) samples a pure target bonus token; only the V - 1
     * draft rows consume proposal distributions. */
    if (rows <= 1) return SpecVerifyMode::Lossless;
    if (pending_deterministic) return SpecVerifyMode::OneHot;
    if (q_sharded_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_sparse_count >= rows - 1u) return SpecVerifyMode::Lossless;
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
    out.draft_tokens = {pending_drafts,out.drafts};
    return out;
}

// All offered DSpark rows are noncausal keys. The head and Markov
// projections need only the retained prefixes, in the same owner order.
DsparkBatch dspark_backbone(const Engine &e, const DsparkBatch &head, unsigned *indices) {
    DsparkBatch full = head;
    full.rows = 0;
    for (unsigned i = 0; i < head.size; ++i) {
        auto &s = full.slots[i];
        s.base = full.rows;
        s.count = std::max(s.count, e.slot_seq[s.slot]->offer.count);
        full.rows += s.count;
        full.width = std::max(full.width, s.window() + s.count);
    }
    if (full.rows != head.rows) {
        for (unsigned i = 0; i < head.size; ++i) {
            auto &s = head.slots[i];
            for (unsigned j = 0; j < s.count; ++j)
                indices[s.base + j] = full.slots[i].base + j;
        }
    }
    return full;
}

static hm_engine_status_t mtp_full_bf16(Engine &e, const uint16_t *x, const TensorRef &w,
                                        const TensorRef *scale, uint32_t rows, uint16_t *out_full,
                                        uint32_t full_rows) {
    if (w.replicated) return linear_bf16_to_bf16(e, x, w, scale, rows, out_full);
    hm_engine_status_t st = linear_bf16_to_bf16(e, x, w, scale, rows, e.comp_in);
    if (st != HM_ENGINE_OK) return st;
    return allgather_columns(e,e.comp_in,rows,w.rows,w.row_off,full_rows,out_full,
                             full_rows == kKVDim ? ShardSplit::Kv : ShardSplit::Block32);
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
                } else {
                    unsigned cursor = i;
                    for (auto [end,id] : seq.captures) {
                        if (end <= pos || end > pos+j-i) continue;
                        auto cut = i+end-pos;
                        scatter(cursor,cut-cursor);
                        constexpr size_t bytes = kPrefixMtpBytes/kMtpStages;
                        auto *dst = e.prefix_data(id)+kPrefixDraftOffset+size_t(s)*bytes;
                        if (hipMemcpyAsync(dst, ring, bytes, hipMemcpyDeviceToDevice,
                                           static_cast<hipStream_t>(e.stream)) != hipSuccess)
                            return HM_ENGINE_E_HIP;
                        cursor = cut;
                    }
                    scatter(cursor,j-cursor);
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
        st = allgather_columns(e,e.coll_f32,rows,L.gate_rows,L.gate_off,kMtpExperts,
                               e.gate_logits,ShardSplit::Rows);
        if (st != HM_ENGINE_OK) return st;
    }
    ops::moe_route(e.gate_logits, L.gate_bias_all, L.gate_bias_vl_all, nullptr, rows, kMtpExperts,
                   kMtpTopK, e.gate_ids, e.gate_routes);
    for (unsigned base = 0; base < rows; base += kDedupChunkRows) {
        hm_moe_dedup md{x_norm+base*kHidden, L.experts_dev, nullptr, nullptr, nullptr,
                        e.gate_ids+base*kMtpTopK, e.gate_routes+base*kMtpTopK,
                        e.moe_dedup_scratch, e.moe_dedup_bytes, e.moe_f32+base*kHidden,
                        std::min(rows-base,kDedupChunkRows), kHidden, kMoeInter/3, kMtpExperts, kMtpTopK};
        auto rc = L.experts_u2_dev ? hm_moe_decode_dedup_u2(ctx,{md,L.experts_u2_dev}) :
                                     hm_moe_decode_dedup(ctx,md);
        if (rc != HM_OK) return HM_ENGINE_E_HIP;
    }
    return allreduce_f32_to_bf16(e, e.moe_f32, out_bf16, rows * kHidden);
}

static hm_engine_status_t dspark_draft_batch(Engine &e, const DsparkBatch &batch, uint64_t step_id) {
    if (e.w.layers.size() < kLayers+kMtpLayers || !e.w.mtp_main_proj.ptr) return HM_ENGINE_E_INVALID;
    ops::set_ctx(e.stream, e.device_error);
    hm_context ctx = sctx(e);
    // Keep the async row upload separate from the next depth's pick buffer.
    auto *source = e.arg_host_buf + kMaxRows;
    auto full = dspark_backbone(e, batch, source);
    const uint32_t B = full.rows;
    auto stream = static_cast<hipStream_t>(e.stream);
    ops::draft_metadata(e, full);
    ops::fill_zero(e.x_norm, size_t(B) * kHidden * 2);
    ops::embed_gather(e.w.embed, B, e.group_start_dev, e.x_norm, kHidden);
    hm_engine_status_t st = allreduce_bf16_inplace(e, e.x_norm, B * kHidden);
    if (st != HM_ENGINE_OK) return st;
    ops::expand_hc(e.x_norm, e.h_bf16, B);
    uint16_t *cur = e.h_bf16;
    uint16_t *nxt = e.h_bf16_b;
    const float *pre_src = e.pre_mix;
    uint32_t pre_stride = 4;
    bool normalized = false;
    for (int stage = 0; stage < kMtpStages; ++stage) {
        auto &L = e.w.layers[kLayers + stage];
        const bool fuse_hc_attn =
            e.tier1_fusions && L.hc_attn_fn.replicated && L.hc_attn_fn.rows == 24u && B <= 16u;
        if (fuse_hc_attn) {
            st = ops::hc_proj_sinkhorn(
                cur, reinterpret_cast<const float *>(L.hc_attn_fn.ptr), B,
                reinterpret_cast<const float *>(L.hc_attn_scale.ptr),
                reinterpret_cast<const float *>(L.hc_attn_base.ptr),
                e.hc_mix, e.hc_attn24, e.hc_partial, e.hc_counters);
            if (st != HM_ENGINE_OK) return st;
        } else {
            st = project_hc(e,cur,L.hc_attn_fn,B);
            if (st != HM_ENGINE_OK) return st;
            if (hm_mhc_sinkhorn_fp32(ctx, e.hc_mix, reinterpret_cast<const float *>(L.hc_attn_scale.ptr),
                                     reinterpret_cast<const float *>(L.hc_attn_base.ptr), e.hc_attn24, B) != HM_OK)
                return HM_ENGINE_E_HIP;
        }
        if (!normalized) {
            st = ops::hc_pre_rmsnorm(cur, pre_src, pre_stride,
                                     reinterpret_cast<const uint16_t *>(L.attn_norm.ptr), B, e.x_norm);
            if (st != HM_ENGINE_OK) return st;
        }
        const bool paired_qkv = e.pair_qkv && B <= 16u && L.wq_a.replicated && L.wkv.replicated &&
                                !L.wq_a_fp8 && !L.wkv_fp8 && L.wq_a.is_zip3 == L.wkv.is_zip3 &&
                                L.wq_a.rows == kQLora && L.wkv.rows == kKVDim &&
                                L.wq_a.cols == kHidden && L.wkv.cols == kHidden;
        if (paired_qkv && e.tier1_fusions) {
            auto rc = L.wq_a.is_zip3
                          ? hm_zip3_gemm_pair_bf16(ctx, reinterpret_cast<const hm_bf16 *>(e.x_norm),
                                                   L.wq_a.zip3, L.wkv.zip3,
                                                   reinterpret_cast<hm_bf16 *>(e.qr_full),
                                                   reinterpret_cast<hm_bf16 *>(e.kv_full), B,
                                                   kQLora, kKVDim, kHidden)
                          : hm_bf16_gemm_pair_bf16(ctx, reinterpret_cast<const hm_bf16 *>(e.x_norm),
                                                   reinterpret_cast<const hm_bf16 *>(L.wq_a.ptr),
                                                   reinterpret_cast<const hm_bf16 *>(L.wkv.ptr),
                                                   reinterpret_cast<hm_bf16 *>(e.qr_full),
                                                   reinterpret_cast<hm_bf16 *>(e.kv_full), B,
                                                   kQLora, kKVDim, kHidden);
            if (rc != HM_OK) return HM_ENGINE_E_HIP;
            st = ops::qnorm_and_pack_window(
                e.qr_full, reinterpret_cast<const uint16_t *>(L.q_norm.ptr), e.kv_full,
                reinterpret_cast<const uint16_t *>(L.kv_norm.ptr), e.group_last_dev, B, -1,
                nullptr, nullptr, /*write_unpacked=*/true);
            if (st != HM_ENGINE_OK) return st;
            st = linear_bf16_to_bf16(e, e.qr_full, L.wq_b, &L.wq_b_scale, B, e.q_buf);
            if (st != HM_ENGINE_OK) return st;
        } else {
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
        }
        ops::draft_context(e, full, stage);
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
        pa.n = full.size*full.width;
        pa.width = full.width;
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
        const bool fuse_hc_ffn =
            e.tier1_fusions && L.hc_ffn_fn.replicated && L.hc_ffn_fn.rows == 24u && B <= 16u;
        if (e.tier1_fusions) {
            if (hm_hc_post_collapse_rmsnorm_bf16(
                    ctx, reinterpret_cast<const hm_bf16 *>(e.attn_out_x),
                    reinterpret_cast<const hm_bf16 *>(cur), e.hc_attn24,
                    reinterpret_cast<const hm_bf16 *>(L.ffn_norm.ptr),
                    reinterpret_cast<hm_bf16 *>(nxt), reinterpret_cast<hm_bf16 *>(e.x_norm),
                    B, kHidden, 1e-20f) != HM_OK)
                return HM_ENGINE_E_HIP;
            std::swap(cur, nxt);
            if (fuse_hc_ffn) {
                st = ops::hc_proj_sinkhorn(
                    cur, reinterpret_cast<const float *>(L.hc_ffn_fn.ptr), B,
                    reinterpret_cast<const float *>(L.hc_ffn_scale.ptr),
                    reinterpret_cast<const float *>(L.hc_ffn_base.ptr),
                    e.hc_mix, e.hc_ffn24, e.hc_partial, e.hc_counters);
                if (st != HM_ENGINE_OK) return st;
            } else {
                st = project_hc(e,cur,L.hc_ffn_fn,B);
                if (st != HM_ENGINE_OK) return st;
                if (hm_mhc_sinkhorn_fp32(ctx, e.hc_mix, reinterpret_cast<const float *>(L.hc_ffn_scale.ptr),
                                         reinterpret_cast<const float *>(L.hc_ffn_base.ptr), e.hc_ffn24, B) != HM_OK)
                    return HM_ENGINE_E_HIP;
            }
        } else {
            ops::hc_post(e.attn_out_x, cur, e.hc_attn24, B, nxt);
            std::swap(cur, nxt);
            st = project_hc(e,cur,L.hc_ffn_fn,B);
            if (st != HM_ENGINE_OK) return st;
            if (hm_mhc_sinkhorn_fp32(ctx, e.hc_mix, reinterpret_cast<const float *>(L.hc_ffn_scale.ptr),
                                     reinterpret_cast<const float *>(L.hc_ffn_base.ptr), e.hc_ffn24, B) != HM_OK)
                return HM_ENGINE_E_HIP;
            st = ops::hc_pre_rmsnorm(cur, e.hc_attn24, 24,
                                     reinterpret_cast<const uint16_t *>(L.ffn_norm.ptr), B, e.x_norm);
            if (st != HM_ENGINE_OK) return st;
        }
        st = mtp_moe_top3(e, L, B, e.x_norm, e.ffn_out_x);
        if (st != HM_ENGINE_OK) return st;
        if (e.tier1_fusions) {
            const uint16_t *next_norm = reinterpret_cast<const uint16_t *>(
                stage + 1 < kMtpStages ? e.w.layers[kLayers + stage + 1].attn_norm.ptr
                                       : e.w.mtp_norm.ptr);
            if (hm_hc_post_collapse_rmsnorm_bf16(
                    ctx, reinterpret_cast<const hm_bf16 *>(e.ffn_out_x),
                    reinterpret_cast<const hm_bf16 *>(cur), e.hc_ffn24,
                    reinterpret_cast<const hm_bf16 *>(next_norm),
                    reinterpret_cast<hm_bf16 *>(nxt), reinterpret_cast<hm_bf16 *>(e.x_norm),
                    B, kHidden, 1e-20f) != HM_OK)
                return HM_ENGINE_E_HIP;
            std::swap(cur, nxt);
            normalized = true;
        } else {
            ops::hc_post(e.ffn_out_x, cur, e.hc_ffn24, B, nxt);
            std::swap(cur, nxt);
            normalized = false;
        }
        pre_src = e.hc_ffn24;
        pre_stride = 24;
    }
    if (!normalized) {
        st = ops::hc_pre_rmsnorm(cur, pre_src, pre_stride,
                                 reinterpret_cast<const uint16_t *>(e.w.mtp_norm.ptr), B, e.x_norm);
        if (st != HM_ENGINE_OK) return st;
    }
    const uint16_t *input = e.x_norm;
    if (B != batch.rows && source[batch.rows-1]+1 != batch.rows) {
        if (hipMemcpyAsync(e.group_start_dev, source, batch.rows*4, hipMemcpyHostToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        ops::gather_rows_bf16(e.x_norm, kHidden, e.group_start_dev, batch.rows, e.ffn_out_x);
        input = e.ffn_out_x;
    }
    st = linear_bf16_to_f32(e, input, e.w.head, batch.rows, e.index_logits, B);
    if (st != HM_ENGINE_OK) return st;
    uint8_t slot_sharded[kDsparkSlots]{};
    for (unsigned i = 0; i < batch.size; ++i) {
        auto &s = batch.slots[i];
        auto &seq = *e.slot_seq[s.slot];
        slot_sharded[i] = spec_q_reserve(e, seq, s.count, e.w.head_rows) ? 1u : 0u;
    }
    // The Markov term depends on the last pick. Advance a depth at a time,
    // compacting only live sequences and preserving each sequence's RNG counters.
    for (unsigned depth = 0; depth < e.dspark_k; ++depth) {
        SeqState *seqs[kSpecSlots];
        uint8_t use_sharded[kSpecSlots];
        unsigned count = 0, original = 0;
        bool greedy = false;
        bool all_greedy = true;
        bool any_sharded = false;
        for (unsigned i = 0; i < batch.size; ++i) {
            auto &s = batch.slots[i];
            original += depth < full.slots[i].count;
            if (depth >= s.count) continue;
            auto &seq = *e.slot_seq[s.slot];
            seqs[count] = &seq;
            use_sharded[count] = slot_sharded[i];
            any_sharded |= (slot_sharded[i] != 0u);
            e.arg_host_buf[count] = depth ? seq.pending_drafts[depth-1] : s.anchor;
            e.arg_host_buf[batch.size+count] = s.base+depth;
            const bool g = spec_greedy(seq.sp);
            greedy |= g;
            all_greedy &= g;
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
        uint32_t picks[kSpecSlots]{};
        const bool fuse_markov_argmax =
            e.tier1_fusions && all_greedy && count <= 16u &&
            e.w.markov_head.rows == e.w.head_rows && e.w.markov_head.dtype == DType::BF16 &&
            e.w.markov_head.cols == dim && e.w.head_rows > 0u && e.w.head_rows <= 65535u &&
            (e.w.markov_head.is_zip3 || (uintptr_t(e.w.markov_head.ptr) & 15u) == 0u);
        if (fuse_markov_argmax) {
            st = ops::head_gemv_local_argmax(
                e.w.markov_head, e.tmp_bf16, count, e.w.head_off, e.tmp_u32,
                reinterpret_cast<float *>(e.tmp_u32 + count), e.hc_counters, e.index_logits,
                e.group_start_dev + batch.size);
            if (st != HM_ENGINE_OK) return st;
            st = readback_args(e, count);
            if (st != HM_ENGINE_OK) return st;
            for (unsigned i = 0; i < count; ++i)
                if (e.arg_host_buf[i] >= kVocab) return HM_ENGINE_E_HIP;
            float scores[kSpecSlots];
            std::memcpy(scores, e.arg_host_buf + count, count * sizeof(float));
            st = inline_pick_batch(e, scores, e.arg_host_buf, count, picks);
            if (st != HM_ENGINE_OK) return st;
        } else {
            // At 64 slots the bias exceeds coll_f32. Keep it above the output in tmp_f32.
            const size_t logits = size_t(count)*e.w.head_rows;
            if (2*logits*sizeof(float) > kTmpF32Bytes) return HM_ENGINE_E_CAPACITY;
            float *bias = e.tmp_f32+logits;
            st = linear_bf16_to_f32(e, e.tmp_bf16, e.w.markov_head, count, bias, original);
            if (st != HM_ENGINE_OK) return st;
            ops::head_add_markov(e.index_logits,bias,count,e.w.head_rows,
                                 e.group_start_dev+batch.size,e.tmp_f32);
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
            if (any_sharded) {
                st = draft_sample_sharded_depth(e, e.tmp_f32, e.w.head_rows, e.w.head_off, count,
                                                seqs, use_sharded, depth, depth, step_id, picks);
                if (st != HM_ENGINE_OK) return st;
            }
        }
        for (unsigned base = 0; base < count; base += kMaxBatchLogitsRows) {
            const unsigned n = std::min<unsigned>(kMaxBatchLogitsRows,count-base);
            bool need_gather = false;
            for (unsigned i = base; i < base+n && !need_gather; ++i)
                need_gather = !spec_greedy(seqs[i]->sp) && !use_sharded[i];
            float *raw = nullptr;
            if (need_gather) {
                auto &batch = e.p_raw_batch_buf;
                if (batch.size() < size_t(n)*kVocab) batch.resize(size_t(n)*kVocab);
                st = gather_full_logits_batch(e,e.tmp_f32+size_t(base)*e.w.head_rows,
                                              n,e.w.head_rows,e.w.head_off,batch.data());
                if (st != HM_ENGINE_OK) return st;
                raw = batch.data();
            }
            for (unsigned i = base; i < base+n; ++i) {
                auto &seq = *seqs[i];
                const auto &dp = seq.sp;
                if (!spec_greedy(dp) && !use_sharded[i]) {
                    auto &prob = e.p_probs_buf;
                    build_distribution(raw+size_t(i-base)*kVocab,kVocab,dp.temperature,dp.top_k,
                                       dp.top_p,prob);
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
    }
    return HM_ENGINE_OK;
}

namespace {
constexpr uint32_t draft_rope = 28;
const uint16_t *bf(const TensorRef &t) { return reinterpret_cast<const uint16_t *>(t.ptr); }
const float *fp(const TensorRef &t) { return reinterpret_cast<const float *>(t.ptr); }

template<class T>
hm_engine_status_t draft_linear(Engine &e, const uint16_t *x, const TensorRef &w,
                                 unsigned rows, T *out) {
    if (rows > 16) return ops::dense_rows(w,x,rows,out,sizeof(T) == 2 ? HM_BF16 : HM_FP32);
    if constexpr (sizeof(T) == 2) return linear_bf16_to_bf16(e,x,w,nullptr,rows,out);
    else return linear_bf16_to_f32(e,x,w,rows,out);
}

hm_engine_status_t embed(Engine &e, uint32_t rows, const uint16_t **result) {
    OutputReduction reduction;
    auto st = reduction.begin(e,rows*kHidden,false);
    if (st != HM_ENGINE_OK) return st;
    auto *local = reduction.dest(e.attn_out_x);
    ops::fill_zero(local,size_t(rows)*kHidden*2);
    ops::embed_gather(e.w.embed,rows,e.group_start_dev,local,kHidden);
    return reduction.finish(e,local,e.attn_out_x,result);
}

hm_engine_status_t finish_kv(Engine &e, const ModelWeights::LayerW &l, unsigned rows,
                              unsigned offset, const unsigned *positions) {
    auto *kv = e.kv_full+offset*kKVDim;
    if (hm_rmsnorm_bf16(sctx(e),kv,bf(l.kv_norm),kv,rows,kKVDim,1e-20f) != HM_OK)
        return HM_ENGINE_E_HIP;
    ops::rope_apply(kv,positions,rows,kKVDim,kRopeDim,draft_rope,0);
    return HM_ENGINE_OK;
}

hm_engine_status_t finish_query(Engine &e, const ModelWeights::LayerW &l, unsigned rows,
                                 const unsigned *positions) {
    if (hm_rmsnorm_bf16(sctx(e),e.qr_full,bf(l.q_norm),e.qr_full,rows,kQLora,1e-20f) != HM_OK)
        return HM_ENGINE_E_HIP;
    auto st = draft_linear(e,e.qr_full,l.wq_b,rows,e.q_buf);
    if (st != HM_ENGINE_OK) return st;
    ops::rope_apply_heads(e.q_buf,positions,rows,l.local_heads,kHeadDim,kRopeDim,draft_rope);
    return HM_ENGINE_OK;
}

hm_engine_status_t draft_attention(Engine &e, const DflyBatch &batch, unsigned stage,
                                   const uint16_t **result) {
    const auto &l = e.w.dfly->layers[stage];
    const auto rows = batch.rows();
    auto st = draft_linear(e,e.x_norm,l.wkv,rows,e.kv_full);
    if (st != HM_ENGINE_OK) return st;
    st = finish_kv(e,l,rows,0,e.group_last_dev);
    if (st != HM_ENGINE_OK) return st;
    st = draft_linear(e,e.x_norm,l.wq_a,rows,e.qr_full);
    if (st != HM_ENGINE_OK) return st;
    st = finish_query(e,l,rows,e.group_last_dev);
    if (st != HM_ENGINE_OK) return st;
    ops::dfly_context(e,batch,stage);
    ops::dfly_attention(e,l,batch.slots[0].pos,batch.size);
    auto *wo = reinterpret_cast<uint16_t *>(e.attn_packed);
    st = apply_wo_a(e,l,rows,e.q_buf,wo,true);
    if (st != HM_ENGINE_OK) return st;
    OutputReduction reduction;
    st = reduction.begin(e,rows*kHidden,true);
    if (st != HM_ENGINE_OK) return st;
    auto *local = reduction.dest(e.tmp_f32);
    st = draft_linear(e,wo,l.wo_b,rows,local);
    if (st != HM_ENGINE_OK) return st;
    return reduction.finish(e,local,e.attn_out_x,result);
}

hm_engine_status_t draft_moe(Engine &e, const ModelWeights::LayerW &l, unsigned rows,
                             const uint16_t **result) {
    auto st = draft_linear(e,e.x_norm,l.gate_w,rows,e.gate_logits);
    if (st != HM_ENGINE_OK) return st;
    ops::moe_route(e.gate_logits,fp(l.gate_bias),nullptr,nullptr,rows,kMtpExperts,
                   kMtpTopK,e.gate_ids,e.gate_routes,true);
    OutputReduction reduction;
    st = reduction.begin(e,rows*kHidden,true);
    if (st != HM_ENGINE_OK) return st;
    auto *out = reduction.dest(e.moe_f32);
    for (unsigned first = 0; first < rows; first += kDedupChunkRows) {
        hm_moe_dedup md{e.x_norm+first*kHidden,l.experts_dev,bf(l.sh_w1),bf(l.sh_w3),bf(l.sh_w2),
                        e.gate_ids+first*kMtpTopK,e.gate_routes+first*kMtpTopK,
                        e.moe_dedup_scratch,e.moe_dedup_bytes,out+first*kHidden,
                        std::min(kDedupChunkRows,rows-first),kHidden,kMoeInter/3,kMtpExperts,kMtpTopK};
        if (hm_moe_decode_dedup(sctx(e),md) != HM_OK) return HM_ENGINE_E_HIP;
    }
    return reduction.finish(e,out,e.ffn_out_x,result);
}

hm_engine_status_t backbone(Engine &e, const DflyBatch &batch) {
    const auto &w = *e.w.dfly;
    auto stream = static_cast<hipStream_t>(e.stream);
    const unsigned rows = batch.rows();
    ops::dfly_prepare(e,batch);
    const uint16_t *result = nullptr;
    auto st = embed(e,rows,&result);
    if (st != HM_ENGINE_OK) return st;
    if (hipMemcpyAsync(e.x_norm,result,rows*kHidden*2,hipMemcpyDeviceToDevice,stream) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (result != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
    // Preserve unmodified anchor norms for depths 0 and 1 before fusion.
    ops::dfly_anchors(e,batch);
    if (std::any_of(batch.slots,batch.slots+batch.size,[](auto &s) { return s.previous; })) {
        ops::slice_cols_bf16(e.ffn_out_x,batch.size,2*kHidden,w.eh_proj.col_off,w.eh_proj.cols,e.tmp_bf16);
        OutputReduction reduction;
        st = reduction.begin(e,batch.size*kHidden,true);
        if (st != HM_ENGINE_OK) return st;
        auto *local = reduction.dest(e.tmp_f32);
        st = draft_linear(e,e.tmp_bf16,w.eh_proj,batch.size,local);
        if (st != HM_ENGINE_OK) return st;
        st = reduction.finish(e,local,e.attn_out_x,&result);
        if (st != HM_ENGINE_OK) return st;
        ops::dfly_fuse(e,batch,result);
        if (result != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
    }
    auto *cur = e.h_bf16, *next = e.h_bf16_b;
    ops::expand_hc(e.x_norm,cur,rows);
    ops::dfly_norm(e.x_norm,bf(w.layers[0].attn_norm),e.x_norm,rows);
    for (unsigned i = 0; i < 3; ++i) {
        const auto &l = w.layers[i];
        for (bool ffn : {false,true}) {
            float *mix = ffn ? e.hc_ffn24 : e.hc_attn24;
            ops::hc_proj(cur,fp(ffn ? l.hc_ffn_fn : l.hc_attn_fn),24,rows,
                         0,24,e.hc_mix,e.hc_partial,e.hc_counters);
            if (hm_mhc_sinkhorn_fp32(sctx(e),e.hc_mix,fp(ffn ? l.hc_ffn_scale : l.hc_attn_scale),
                                     fp(ffn ? l.hc_ffn_base : l.hc_attn_base),mix,rows) != HM_OK)
                return HM_ENGINE_E_HIP;
            st = ffn ? draft_moe(e,l,rows,&result) : draft_attention(e,batch,i,&result);
            if (st != HM_ENGINE_OK) return st;
            ops::hc_post(result,cur,mix,rows,next);
            if (result != (ffn ? e.ffn_out_x : e.attn_out_x) &&
                (st = record_consumed(e)) != HM_ENGINE_OK) return st;
            std::swap(cur,next);
            const auto &norm = !ffn ? l.ffn_norm : i == 2 ? w.final_norm : w.layers[i+1].attn_norm;
            ops::dfly_pre_norm(cur,mix,bf(norm),e.x_norm,rows);
        }
    }
    return HM_ENGINE_OK;
}

// Correction keys are depth-major. Retain the original sequence stride even
// after shorter proposals finish. The third backbone context stays read-only.
hm_engine_status_t correct_depth(Engine &e, const DflyBatch &batch, unsigned j,
                                 unsigned live, const uint32_t *previous) {
    const auto &w = *e.w.dfly;
    const auto &l = w.correction;
    const auto *input = e.x_norm+batch.rows()*kHidden;
    if (j > 1) {
        std::copy_n(previous,live,e.arg_host_buf);
        if (hipMemcpyAsync(e.group_start_dev,e.arg_host_buf,live*4,hipMemcpyHostToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess) return HM_ENGINE_E_HIP;
        const uint16_t *embedding = nullptr;
        auto st = embed(e,live,&embedding);
        if (st != HM_ENGINE_OK) return st;
        ops::dfly_norm(embedding,bf(w.embed_norm),e.ffn_out_x,live);
        if (embedding != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
        input = e.ffn_out_x;
    }
    auto st = ops::dfly_project(e,input,int(j),live,batch.size);
    if (st != HM_ENGINE_OK) return st;
    auto *positions = e.group_last_dev+batch.rows()+j*batch.size;
    st = finish_kv(e,l,live,j*batch.size,positions);
    if (st != HM_ENGINE_OK || !j) return st;
    ops::vision_silu_mul(e.comp_in,e.comp_latent,live,w.gate_proj.rows);
    OutputReduction reduction;
    st = reduction.begin(e,2*live*kHidden,true);
    if (st != HM_ENGINE_OK) return st;
    auto *local = reduction.dest(e.tmp_f32);
    st = draft_linear(e,e.comp_latent,w.down_proj,live,local);
    if (st != HM_ENGINE_OK) return st;
    st = finish_query(e,l,live,positions);
    if (st != HM_ENGINE_OK) return st;
    ops::dfly_correction(e,j,batch.slots[0].pos+j,e.comp_key,live,batch.size);
    auto *wo = reinterpret_cast<uint16_t *>(e.attn_packed);
    st = apply_wo_a(e,l,live,e.q_buf,wo,true);
    if (st != HM_ENGINE_OK) return st;
    st = draft_linear(e,wo,l.wo_b,live,local+live*kHidden);
    if (st != HM_ENGINE_OK) return st;
    const uint16_t *result = nullptr;
    st = reduction.finish(e,local,e.ffn_out_x,&result);
    if (st != HM_ENGINE_OK) return st;
    ops::dfly_combine(e,result,live,j);
    return result == e.ffn_out_x ? HM_ENGINE_OK : record_consumed(e);
}
} // namespace

hm_engine_status_t dfly_draft_batch(Engine &e, const DflyBatch &batch, bool greedy, uint64_t step) {
    if (!e.w.dfly || !batch.size || batch.size > kDflySlots) return HM_ENGINE_E_INVALID;
    ops::set_ctx(e.stream,e.device_error);
    auto st = backbone(e,batch);
    if (st != HM_ENGINE_OK) return st;
    const auto &head = e.w.head;
    const uint32_t k = greedy ? std::min(head.rows,(e.shortlist+2)/3) : 0;
    if (k) {
        const unsigned n = batch.noise_rows;
        if (size_t(n)*head.rows*4 > e.index_logits_bytes ||
            size_t(n)*k > size_t(kMaxRows)*kCandidateBlocks) return HM_ENGINE_E_CAPACITY;
        for (unsigned i = 0; i < n; ++i) e.arg_host_buf[i] = batch.noise_row(i);
        if (hipMemcpyAsync(e.group_start_dev,e.arg_host_buf,n*4,hipMemcpyHostToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess) return HM_ENGINE_E_HIP;
        ops::gather_rows_bf16(e.x_norm,kHidden,e.group_start_dev,n,e.ffn_out_x);
        st = draft_linear(e,e.ffn_out_x,head,n,e.index_logits);
        if (st != HM_ENGINE_OK) return st;
        ops::dfly_shortlist(e.index_logits,head.rows,k,e.cand_ids,n);
    }
    auto limits = batch.correction_rows();
    ops::dfly_norm(e.x_norm, bf(e.w.dfly->hidden_norm), e.h_bf16, batch.rows(), limits);
    st = ops::dfly_project(e, e.h_bf16, -1, batch.size, batch.size, limits);
    if (st != HM_ENGINE_OK) return st;
    uint32_t picks[kDflySlots]{};
    uint8_t slot_sharded[kDflySlots]{};
    if (!greedy) {
        for (unsigned i = 0; i < batch.size; ++i) {
            auto &seq = *e.slot_seq[batch.slots[i].slot];
            slot_sharded[i] = spec_q_reserve(e, seq, batch.slots[i].count, head.rows) ? 1u : 0u;
        }
    }
    unsigned first = 0;
    for (unsigned j = 0; j <= batch.slots[0].count; ++j) {
        const unsigned live = batch.live(j);
        st = correct_depth(e,batch,j,live,picks);
        if (st != HM_ENGINE_OK) return st;
        if (!j) continue;
        auto *ids = k ? e.cand_ids+first*k : nullptr;
        st = ids ? ops::dense_rows(head,e.ffn_out_x,live,e.index_logits,HM_FP32,ids,k) :
                   draft_linear(e,e.ffn_out_x,head,live,e.index_logits);
        if (st != HM_ENGINE_OK) return st;
        if (greedy) {
            ops::logits_local_argmax(e.index_logits,live,k ? k : head.rows,head.row_off,
                                     e.tmp_u32,reinterpret_cast<float *>(e.tmp_u32+live),ids);
            st = readback_args(e,live);
            if (st != HM_ENGINE_OK) return st;
            float scores[kDflySlots];
            std::memcpy(scores,e.arg_host_buf+live,live*sizeof(float));
            st = inline_pick_batch(e,scores,e.arg_host_buf,live,picks);
            if (st != HM_ENGINE_OK) return st;
        } else {
            SeqState *seqs[kDflySlots];
            bool any_sharded = false;
            for (unsigned i = 0; i < live; ++i) {
                seqs[i] = e.slot_seq[batch.slots[i].slot];
                any_sharded |= (slot_sharded[i] != 0u);
            }
            if (any_sharded) {
                st = draft_sample_sharded_depth(e, e.index_logits, head.rows, head.row_off, live,
                                                seqs, slot_sharded, j - 1u, j, step, picks);
                if (st != HM_ENGINE_OK) return st;
            }
        }
        for (unsigned base = 0; base < live; base += kMaxBatchLogitsRows) {
            const unsigned n = std::min<unsigned>(kMaxBatchLogitsRows,live-base);
            bool need_gather = false;
            for (unsigned i = base; i < base+n && !need_gather; ++i)
                need_gather = !greedy && !slot_sharded[i];
            float *raw = nullptr;
            if (need_gather) {
                auto &batch = e.p_raw_batch_buf;
                if (batch.size() < size_t(n)*kVocab) batch.resize(size_t(n)*kVocab);
                st = gather_full_logits_batch(e,e.index_logits+size_t(base)*head.rows,n,
                                              head.rows,head.row_off,batch.data());
                if (st != HM_ENGINE_OK) return st;
                raw = batch.data();
            }
            for (unsigned i = base; i < base+n; ++i) {
                auto &seq = *e.slot_seq[batch.slots[i].slot];
                if (!greedy && !slot_sharded[i]) {
                    auto &probs = e.p_probs_buf;
                    build_distribution(raw+size_t(i-base)*kVocab,kVocab,seq.sp.temperature,
                                       seq.sp.top_k,seq.sp.top_p,probs);
                    seq.pending_q_probs.insert(seq.pending_q_probs.end(),probs.begin(),probs.end());
                    Rng rng(mix64(seq.sp.seed ^ (step*0x9e3779b97f4a7c15ULL) ^
                                  (uint64_t(seq.seq_id)<<32) ^ (seq.emitted*131u+1000u+j)));
                    picks[i] = sample_distribution(probs,rng);
                }
                seq.pending_drafts[j-1] = picks[i];
                seq.pending_draft_count = j;
                seq.pending_q_deterministic = greedy;
            }
        }
        first += live;
    }
    return HM_ENGINE_OK;
}

void TokenHistory::grow(uint32_t slot, bool index) {
    // Reserve once and double the initialized pages when full. The hash
    // table needs all buckets immediately. Prefix pages stay contiguous.
    static_assert(std::has_single_bit(capacity) && capacity % kWindow == 0);
    if (tokens.empty()) {
        tokens.reserve(capacity);
        if (index) {
            previous.reserve(capacity);
            latest.resize(capacity);
        }
    }
    const auto size = std::bit_ceil(std::max<unsigned>(kWindow, slot + 1));
    tokens.resize(size);
    if (!latest.empty()) previous.resize(size);
}

void TokenHistory::append(uint32_t token, bool index) {
    const uint32_t pos = end, slot = pos % capacity;
    if (slot >= tokens.size()) grow(slot, index);
    tokens[slot] = token;
    ++end;
    if (previous.empty()) return;
    // Roll the four-token polynomial modulo 2^64, dropping the oldest term.
    constexpr uint64_t p = 131071;
    key = key * p + token;
    if (pos - begin >= 4) key -= at(pos - 4) * (p * p * p * p);
    if (pos - begin < 3) return;
    uint32_t &head = latest[mix64(key) % capacity];
    previous[slot] = head;
    head = end;
}

uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit, uint32_t minimum) {
    if (!limit || h.previous.empty() || h.end - h.begin < minimum + 6) return 0;
    const uint32_t first = std::max(h.begin,h.end > h.capacity ? h.end - h.capacity : 0u);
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

uint32_t ngram_draft_extended(const TokenHistory &h, uint32_t anchor, const uint32_t *drafts,
                              uint32_t k_ds, uint32_t *out_ext, uint32_t max_ext, uint32_t minimum) {
    if (!max_ext || !k_ds || k_ds > kDspine2Block || !drafts || !out_ext ||
        h.previous.empty() || h.latest.empty() || h.end <= h.begin || h.end - h.begin < 5u)
        return 0;
    const uint32_t min_probe = std::max<uint32_t>(4u, minimum);
    const bool has_anchor = (h.at(h.end - 1u) == anchor);
    uint32_t ext[1u + kDspine2Block];
    uint32_t ext_len = 0;
    if (!has_anchor) {
        if (anchor >= uint32_t(kVocab)) return 0;
        ext[ext_len++] = anchor;
    }
    for (uint32_t i = 0; i < k_ds; ++i) {
        if (drafts[i] >= uint32_t(kVocab)) return 0;
        ext[ext_len++] = drafts[i];
    }
    auto v_at = [&](uint32_t pos) -> uint32_t {
        return pos < h.end ? h.at(pos) : ext[pos - h.end];
    };
    const uint32_t v_end = h.end + ext_len;
    const uint32_t first = std::max(h.begin, h.end > h.capacity ? h.end - h.capacity : 0u);
    if (v_end - first < min_probe) return 0;

    uint32_t best_eff = 0, best_cont = 0, best_avail = 0;
    constexpr uint64_t p_mul = 131071ULL;
    // Probe from the end of the DSpine2 block backward. Mid-block hits extend
    // only when history agrees verbatim with the remaining drafted tokens so
    // d[0..k_ds-1] and their pending_q_sparse entries remain untouched.
    for (int j = int(k_ds) - 1; j >= 0; --j) {
        const uint32_t d_pos = h.end + (has_anchor ? uint32_t(j + 1) : uint32_t(j + 2));
        if (d_pos - first < 4u) continue;
        const uint32_t overlap = v_end - d_pos;
        uint64_t key = 0;
        for (uint32_t t = 0; t < 4u; ++t) key = key * p_mul + v_at(d_pos - 4u + t);
        uint32_t p = h.latest[mix64(key) % h.capacity];
        for (int probe = 0; probe < 64; ++probe) {
            if (p < first + 4u) break;
            if (p < h.end && h.end - p >= 6u && h.end - p > overlap) {
                bool agreed = true;
                for (uint32_t m = 0; m < overlap; ++m) {
                    if (h.at(p + m) != ext[d_pos - h.end + m]) {
                        agreed = false;
                        break;
                    }
                }
                if (agreed) {
                    uint32_t n = 0;
                    while (n < 12u && p - first > n && d_pos - first > n &&
                           h.at(p - 1u - n) == v_at(d_pos - 1u - n))
                        ++n;
                    const uint32_t eff_n = n + overlap;
                    const uint32_t cont = p + overlap;
                    const uint32_t avail = h.end - cont;
                    if (n >= 4u && eff_n >= min_probe &&
                        (eff_n > best_eff || (eff_n == best_eff && avail > best_avail))) {
                        best_eff = eff_n;
                        best_cont = cont;
                        best_avail = avail;
                        if (best_eff >= 12u && best_avail >= max_ext) break;
                    }
                }
            }
            p = h.previous[(p - 1u) % h.capacity];
        }
        if (best_eff >= 12u && best_avail >= max_ext) break;
    }
    if (!best_eff) return 0;
    const uint32_t cap = best_eff >= 10u ? kSpecMaxDrafts : best_eff >= 6u ? 48u : 24u;
    const uint32_t count = std::min({max_ext, cap, best_avail});
    for (uint32_t m = 0; m < count; ++m) {
        const uint32_t tok = h.at(best_cont + m);
        if (tok >= uint32_t(kVocab)) return m;
        out_ext[m] = tok;
    }
    return count;
}

bool apply_external_seed(Engine &e, SeqState &s, unsigned limit) {
    if (!limit) return false;
    auto it = e.seeds.find(s.seq_id);
    if (it == e.seeds.end()) return false;
    auto &seed = it->second;
    s.offer = {};
    s.external_source = seed.source;
    s.pending_draft_count = std::min(limit,unsigned(seed.tokens.size()));
    std::copy_n(seed.tokens.data(),s.pending_draft_count,s.pending_drafts);
    s.pending_q_probs.clear();
    spec_q_release(e, s);
    s.pending_q_deterministic = s.suffix_hit = true;
    return true;
}

// The caller has already reserved one anchor per live sequence. Give each
// sequence one draft before allocating by weight / (anchor + drafts).
// Stable ties use plan order, independent of a rank's physical slot IDs.
void allocate_drafts(std::span<DraftQuota> slots, unsigned budget) {
    unsigned demand = 0;
    for (auto &s : slots) demand += s.limit;
    if (demand <= budget) {
        for (auto &s : slots) s.granted = s.limit;
        return;
    }
    for (auto &s : slots) {
        s.granted = s.limit && budget;
        budget -= s.granted;
    }
    while (budget) {
        DraftQuota *best = nullptr;
        for (auto &s : slots) {
            if (s.granted == s.limit) continue;
            if (!best || s.weight*(1+best->granted) > best->weight*(1+s.granted)) best = &s;
        }
        if (!best) break;
        ++best->granted;
        --budget;
    }
}

static void pack_drafts(std::span<const DraftRequest> requests, const DraftQuota *quotas,
                        DraftBatch &batch, bool sparse_q = false) {
    for (unsigned i = 0; i < requests.size(); ++i) {
        auto [s, anchor] = requests[i];
        unsigned k = quotas[i].granted;
        if (!k || s->suffix_hit) continue;
        if (!sparse_q && !spec_greedy(s->sp) && !spec_unfiltered(s->sp))
            s->pending_q_probs.reserve(size_t(k) * kVocab);
        auto &slot = batch.slots[batch.size++];
        slot = {batch.rows, k, anchor, unsigned(s->slot), s->processed};
        batch.width = std::max(batch.width, slot.window() + k);
        batch.rows += k;
    }
}

hm_engine_status_t plan_drafts(Engine &e, std::span<const DraftRequest> requests,
                               unsigned active, DraftBatch &batch, uint64_t defer_step) {
    batch = {};
    if (requests.size() > kSpecSlots || active > kSpecSlots) return HM_ENGINE_E_CAPACITY;
    std::bitset<kMaxSeqSlots> seen;
    for (auto [s,anchor] : requests) {
        if (!s || s->slot < 0 || s->slot >= kMaxSeqSlots || anchor >= kVocab ||
            seen[s->slot]) return HM_ENGINE_E_PROTOCOL;
        seen.set(s->slot);
    }
    DraftQuota quotas[kSpecSlots];
    for (unsigned i = 0; i < requests.size(); ++i) {
        auto *s = requests[i].seq;
        s->offer = {};
        s->pending_draft_count = 0;
        s->pending_q_probs.clear();
        spec_q_release(e, *s);
        s->pending_q_deterministic = s->suffix_hit = false;
        if (s->finished || !(s->sp.flags & 1u) || s->processed >= HM_CONTEXT_MAX-1) continue;
        unsigned remaining = HM_CONTEXT_MAX-s->processed-1;
        if (s->sp.max_tokens) {
            if (s->emitted >= s->sp.max_tokens) continue;
            remaining = std::min(remaining,s->sp.max_tokens-s->emitted-1);
        }
        if (!remaining) continue;
        if (e.suffix_limit) {
            // Workers skip the same slots. The next plan carries the seed IDs.
            if ((e.cfg.rank && s->external_source) ||
                apply_external_seed(e,*s,std::min(e.suffix_limit,remaining))) continue;
            auto n = ngram_draft(s->history,s->pending_drafts,e.suffix_limit,e.suffix_min);
            // Long suffixes always win. Short exact matches (4-5 drafts, e.g.
            // when HALOMESH_SUFFIX_MAX_K is small) only replace DSpark when
            // its learned expectation (ema_accept - 1) cannot cover them.
            if (n >= 6 || (n >= 4 && s->ema_accept < float(n))) {
                s->pending_q_deterministic = s->suffix_hit = true;
                unsigned cap = s->draft_cap(active,e.adaptive,e.spec_max_active,e.spec_multi_k);
                s->pending_draft_count = std::min({n,remaining,cap});
                if (!s->pending_draft_count) {
                    s->pending_q_deterministic = s->suffix_hit = false;
                    continue;
                }
                quotas[i] = DraftQuota(*s,s->pending_draft_count,e.adaptive);
                continue;
            }
        }
        unsigned k = std::min({remaining,s->draft_cap(active,e.adaptive,e.spec_max_active,e.spec_multi_k),
                               e.w.dfly ? kDflyRows-1 : (e.w.dspine2 ? e.dspine2_k : e.dspark_k)});
        if (!k || (e.w.dfly && s->processed+kDflyRows > HM_CONTEXT_MAX) ||
            (e.w.dspine2 && s->processed+kDspine2Rows > HM_CONTEXT_MAX)) continue;
        quotas[i] = DraftQuota(*s,k,e.adaptive);
    }
    // Bound trained proposals before either the dense Q allocation or the
    // backbone. Keep cheap suffix matches intact for a changed next batch.
    // External seeds stay rank-local until the verification plan is broadcast.
    allocate_drafts({quotas,requests.size()},kSpecBatchRows-std::max(active,unsigned(requests.size())));
    if (!defer_step) {
        pack_drafts(requests, quotas, batch, bool(e.w.dspine2));
        return HM_ENGINE_OK;
    }
    for (unsigned i = 0; i < requests.size(); ++i) {
        auto [s, anchor] = requests[i];
        unsigned k = quotas[i].granted;
        if (!k || s->suffix_hit) continue;
        s->offer = {defer_step, anchor, k, s->sp};
        std::fill_n(s->pending_drafts, k, 0u); // Canonical empty rows on the wire.
    }
    return HM_ENGINE_OK;
}

namespace {

inline uint8_t dspine2_shape_status_byte(hm_engine_status_t st) {
    const uint32_t code = uint32_t(st);
    return code <= 255u ? uint8_t(code) : uint8_t(HM_ENGINE_E_PROTOCOL);
}

inline bool dspine2_runtime_ready(const Engine &e) {
    if (!e.w.dspine2) return false;
    const auto &d = *e.w.dspine2;
    return d.tail_gu_e_cache && d.tail_gu_h && d.core_head_bal && d.core_embed_rep &&
           e.dspine2_pkt_local_pin && e.dspine2_merged_ids_pin && e.dspine2_merged_vals_pin &&
           e.dspine2_step_ids_pin && e.dspine2_compact_ids_pin && e.dspine2_step_scores_pin;
}

inline bool dspine2_fill_slot_state(const Engine &e, const Dspine2Batch::Slot &slot,
                                    dspine2_shape::SlotState &out) {
    if (slot.slot >= e.slot_seq.size() || !e.slot_seq[slot.slot] ||
        !slot.count || slot.count > kDspine2Block || slot.anchor >= uint32_t(kVocab))
        return false;
    const SeqState &s = *e.slot_seq[slot.slot];
    int plan_slot = -1;
    for (size_t i = 0; i < e.plan.slots.size(); ++i) {
        if (e.plan.slots[i].seq_id == s.seq_id) {
            plan_slot = int(i);
            break;
        }
    }
    if (plan_slot < 0 || plan_slot >= int(HM_STEP_MAX_SLOTS)) return false;
    out = {};
    out.plan_slot = uint8_t(plan_slot);
    out.count = uint8_t(slot.count);
    out.anchor = slot.anchor;
    out.seq_id = s.seq_id;
    out.pos = slot.pos;
    uint32_t temperature_bits = 0, top_p_bits = 0;
    std::memcpy(&temperature_bits, &s.sp.temperature, sizeof(temperature_bits));
    std::memcpy(&top_p_bits, &s.sp.top_p, sizeof(top_p_bits));
    out.sp_temperature_bits = temperature_bits;
    out.sp_top_p_bits = top_p_bits;
    out.sp_top_k = s.sp.top_k;
    out.sp_seed_lo = uint32_t(s.sp.seed);
    out.sp_seed_hi = uint32_t(s.sp.seed >> 32);
    out.sp_max_tokens = s.sp.max_tokens;
    out.sp_eos_token_id = s.sp.eos_token_id;
    out.sp_flags = s.sp.flags;
    out.suffix_hit = s.suffix_hit ? 1u : 0u;
    out.pending_draft_count = s.pending_draft_count;
    return true;
}

} // namespace

struct Dspine2ShapeGuard {
    Engine *engine = nullptr;
    uint8_t phase = 0;
    uint16_t ordinal = 0;
    bool active = false;
    bool done = false;
    hm_engine_status_t result = HM_ENGINE_OK;

    void init(Engine &e, uint8_t ph) {
        engine = &e;
        phase = ph;
        ordinal = 0;
        active = true;
        done = false;
        result = HM_ENGINE_OK;
    }

    hm_engine_status_t exchange(const dspine2_shape::Key &key) {
        if (!active) return HM_ENGINE_OK;
        if (done) return result;
        uint8_t local[dspine2_shape::kBytes];
        dspine2_shape::encode(key, local);
        hm_rdma_inline_exchange_t ex{};
        ex.length = uint32_t(sizeof(local));
        std::memcpy(ex.local, local, sizeof(local));
        auto st = exchange_inline(*engine, ex, 0);
        if (st != HM_ENGINE_OK) {
            done = true;
            result = st;
            return st;
        }
        uint32_t codes[3] = {dspine2_shape::status_of(local), 0u, 0u};
        bool same_descriptor = true;
        for (int p = 0; p < 2; ++p) {
            codes[p + 1] = dspine2_shape::status_of(ex.peer[p]);
            if (!dspine2_shape::descriptor_equal(local, ex.peer[p])) same_descriptor = false;
        }
        std::sort(codes, codes + 3);
        for (uint32_t code : codes) {
            if (code != 0u) {
                done = true;
                result = hm_engine_status_t(code);
                return result;
            }
        }
        if (!same_descriptor) {
            done = true;
            result = HM_ENGINE_E_PROTOCOL;
            return result;
        }
        return HM_ENGINE_OK;
    }

    hm_engine_status_t group(Engine &e, const Dspine2Batch &batch, bool greedy, uint64_t step,
                             uint32_t active_streams) {
        if (!active) return HM_ENGINE_OK;
        if (done) return result;
        dspine2_shape::Key key{};
        hm_engine_status_t local_status = HM_ENGINE_OK;
        if (!e.w.dspine2 || !batch.size || batch.size > kDspine2Slots)
            local_status = HM_ENGINE_E_INVALID;
        else if (!dspine2_runtime_ready(e))
            local_status = HM_ENGINE_E_LOAD;
        else if (ordinal > 255u || active_streams > 0x1ffu)
            local_status = HM_ENGINE_E_PROTOCOL;
        bool valid = local_status == HM_ENGINE_OK;
        if (valid) {
            key.status = 0;
            key.phase = phase;
            key.present = true;
            key.greedy = greedy;
            key.ordinal = uint8_t(ordinal);
            key.bs = uint8_t(batch.size);
            key.active_streams = uint16_t(active_streams);
            key.draft_step = step;
            uint8_t max_count = 0;
            for (unsigned i = 0; i < batch.size; ++i) {
                if (!dspine2_fill_slot_state(e, batch.slots[i], key.slots[i])) {
                    local_status = HM_ENGINE_E_PROTOCOL;
                    valid = false;
                    break;
                }
                if (key.slots[i].count > max_count) max_count = key.slots[i].count;
            }
            if (valid) {
                key.max_count = max_count;
                dspine2_shape::digest_state(key.phase, key.greedy, key.active_streams, key.bs,
                                            key.max_count, e.plan.step_id, key.draft_step,
                                            key.slots, key.digest.data());
            }
        }
        if (!valid) {
            key = {};
            key.status = dspine2_shape_status_byte(local_status);
            key.phase = phase;
            key.ordinal = uint8_t(ordinal & 0xffu);
        }
        auto st = exchange(key);
        if (st != HM_ENGINE_OK) return st;
        if (!valid) return hm_engine_status_t(key.status);
        ++ordinal;
        return HM_ENGINE_OK;
    }

    hm_engine_status_t fail(hm_engine_status_t status) {
        if (!active) return status;
        if (done) return result;
        dspine2_shape::Key key{};
        key.status =
            dspine2_shape_status_byte(status == HM_ENGINE_OK ? HM_ENGINE_E_PROTOCOL : status);
        key.phase = phase;
        key.ordinal = uint8_t(ordinal & 0xffu);
        auto st = exchange(key);
        if (st != HM_ENGINE_OK) return st;
        done = true;
        result = hm_engine_status_t(key.status);
        return result;
    }

    hm_engine_status_t finish() {
        if (!active) return HM_ENGINE_OK;
        if (done) return result;
        dspine2_shape::Key key{};
        key.status = 0;
        key.phase = phase;
        key.ordinal = uint8_t(ordinal & 0xffu);
        auto st = exchange(key);
        done = true;
        result = st;
        return st;
    }
};

hm_engine_status_t propose_batch(Engine &e, std::span<const DraftRequest> requests,
                                 unsigned active, uint64_t step, bool coordinated) {
    Dspine2ShapeGuard guard;
    const bool gated = coordinated && e.w.dspine2 && !e.suffix_limit &&
                       e.fabric.connected && e.fabric.rdma;
    if (gated) guard.init(e, dspine2_shape::kPhaseProposeImmediate);
    auto fail = [&](hm_engine_status_t status) {
        return gated ? guard.fail(status) : status;
    };
    if (requests.size() > kSpecSlots || active > kSpecSlots) return fail(HM_ENGINE_E_CAPACITY);
    for (const auto &request : requests) {
        auto *s = request.seq;
        if (!s || unsigned(s->slot) >= e.slot_seq.size() || e.slot_seq[s->slot] != s)
            return fail(HM_ENGINE_E_PROTOCOL);
    }
    DraftBatch batch;
    auto st = plan_drafts(e, requests, active, batch, e.suffix_limit ? step : 0);
    if (st != HM_ENGINE_OK) return fail(st);
    if (!batch.size) return gated ? guard.finish() : HM_ENGINE_OK;
    if (e.w.dspine2) {
        Dspine2DraftBudget local_budget{};
        local_budget.active_streams = active ? active : batch.size;
        uint32_t total_rows = 0;
        for (unsigned i = 0; i < batch.size; ++i) total_rows += 1u + batch.slots[i].count;
        local_budget.global_room = total_rows < kSpecBatchRows ? kSpecBatchRows - total_rows : 0u;
        local_budget.hybrid_reserved = total_rows;
        st = run_drafts_budgeted(e, batch, step, local_budget, gated ? &guard : nullptr);
        if (st != HM_ENGINE_OK) return st;
        return gated ? guard.finish() : HM_ENGINE_OK;
    }
    return run_drafts(e, batch, step);
}

// Resolve the surviving offers on all ranks after the normal plan broadcast,
// before any target row, KV snapshot or callback can see an empty token.
hm_engine_status_t resolve_drafts(Engine &e, StepPlan &plan, DraftRunner &run, bool coordinated) {
    if (plan.slots.size() > HM_STEP_MAX_SLOTS) return HM_ENGINE_E_PROTOCOL;
    const bool any_deferred = std::any_of(plan.slots.begin(), plan.slots.end(),
                                          [](const SlotMeta &slot) { return slot.deferred; });
    Dspine2ShapeGuard guard;
    const bool gated = coordinated && e.w.dspine2 && &run == &run_drafts && any_deferred &&
                       e.fabric.connected && e.fabric.rdma;
    if (gated) guard.init(e, dspine2_shape::kPhaseResolveDeferred);
    auto fail = [&](hm_engine_status_t status) {
        return gated ? guard.fail(status) : status;
    };
    auto complete = [&]() { return gated ? guard.finish() : HM_ENGINE_OK; };
    struct Work { SeqState *seq; unsigned base; } pending[kSpecSlots];
    uint32_t slot_new_count[HM_STEP_MAX_SLOTS] = {};
    unsigned n = 0, base = 0;
    uint32_t active_decodes = 0;
    for (unsigned i = 0; i < plan.slots.size(); ++i) {
        auto &slot = plan.slots[i];
        slot_new_count[i] = slot.token_count;
        if (!slot.kind) ++active_decodes;
        unsigned first = base;
        if (slot.token_count > plan.rows.size() - base) return fail(HM_ENGINE_E_PROTOCOL);
        base += slot.token_count;
        // With seeds enabled every learned verification needs its offer.
        bool learned = !slot.kind && !slot.draft_source && slot.token_count > 1;
        if (slot.deferred != (learned && e.suffix_limit)) return fail(HM_ENGINE_E_PROTOCOL);
        if (!slot.deferred) continue;
        auto *s = seq_lookup(e, slot.seq_id, false);
        if (!plan.spec_verify || plan.spec_replay ||
            !(slot.sp.flags & 1u) || !s || unsigned(s->slot) >= e.slot_seq.size() ||
            unsigned(s->slot) >= kMaxSeqSlots ||
            e.slot_seq[s->slot] != s || s->seq_id != slot.seq_id || s->processed != slot.pos ||
            s->finished || s->suffix_hit || s->pending_draft_count || !s->pending_q_probs.empty() ||
            s->pending_q_sharded || !s->pending_q_sparse.empty() || !s->offer.step ||
            s->offer.step >= plan.step_id || s->offer.count > kMaxDraftBlock ||
            slot.token_count - 1 > s->offer.count || n >= kSpecSlots ||
            base > kSpecBatchRows || plan.rows[first].slot_index != i ||
            plan.rows[first].token_id != s->offer.anchor) return fail(HM_ENGINE_E_PROTOCOL);
        for (unsigned j = 1; j < slot.token_count; ++j)
            if (plan.spec_drafts[first + j - 1] || plan.rows[first + j].token_id)
                return fail(HM_ENGINE_E_PROTOCOL);
        pending[n++] = {s, first};
    }
    if (base != plan.rows.size()) return fail(HM_ENGINE_E_PROTOCOL);
    if (!n) return gated ? guard.finish() : HM_ENGINE_OK;
    if (base > kSpecBatchRows) return fail(HM_ENGINE_E_PROTOCOL);

    // Delayed sequences keep their original proposal RNG step. Gather each
    // step once even when the new plan interleaves owners from several steps.
    auto before = [](Work a, Work b) {
        return std::pair{a.seq->offer.step, a.base} < std::pair{b.seq->offer.step, b.base};
    };
    if (!std::is_sorted(pending, pending + n, before)) std::sort(pending, pending + n, before);
    DraftRequest requests[kSpecSlots];
    DraftQuota quotas[kSpecSlots];
    auto meta = [&](Work w) -> SlotMeta & { return plan.slots[plan.rows[w.base].slot_index]; };
    auto slot_max_allowed = [&](const SlotMeta &slot, const SeqState &s,
                                uint32_t granted) -> uint32_t {
        const uint32_t ctx_rem = slot.pos < uint32_t(HM_CONTEXT_MAX)
                                     ? uint32_t(HM_CONTEXT_MAX) - slot.pos
                                     : 0u;
        const uint32_t out_rem = slot.sp.max_tokens == 0
                                     ? kSpecMaxRows
                                     : (s.emitted < slot.sp.max_tokens
                                            ? slot.sp.max_tokens - s.emitted
                                            : 0u);
        const uint32_t slot_max_tokens =
            std::min({kSpecMaxRows, ctx_rem, out_rem,
                      std::max<uint32_t>(granted + 1u, kDspine2HybridMaxRows)});
        if (!e.w.dspine2) return granted;
        const uint32_t live_cap = slot_max_tokens > 1u ? slot_max_tokens - 1u : 0u;
        return (e.adaptive && s.backed_off()) ? std::min(granted, live_cap) : live_cap;
    };
    // Share global kSpecBatchRows and kDspine2HybridMaxRows headroom across all offer steps
    // and greedy/sampled subgroups. Capture per-slot limits from live slot.sp before
    // overwriting w.seq->sp with w.seq->offer.sp.
    Dspine2DraftBudget budget{};
    budget.global_room = kSpecBatchRows - base;
    budget.hybrid_used = 0u;
    budget.hybrid_reserved = 0u;
    budget.active_streams = active_decodes;
    budget.has_slot_limits = true;
    for (unsigned k = 0; k < n; ++k) {
        const auto &slot = meta(pending[k]);
        budget.hybrid_reserved += slot.token_count;
        budget.slot_max_drafts[pending[k].seq->slot] =
            slot_max_allowed(slot, *pending[k].seq, slot.token_count - 1u);
    }
    bool any_resized = false, any_grown = false;
    for (unsigned begin = 0; begin < n;) {
        auto step = pending[begin].seq->offer.step;
        unsigned size = 0;
        while (begin + size < n && pending[begin + size].seq->offer.step == step) {
            auto w = pending[begin + size];
            // The native caller may have changed the target sampler since the offer.
            w.seq->sp = w.seq->offer.sp;
            requests[size] = {w.seq, w.seq->offer.anchor};
            quotas[size++].granted = meta(w).token_count - 1;
        }
        DraftBatch batch;
        pack_drafts({requests, size}, quotas, batch, bool(e.w.dspine2));
        auto st = (&run == &run_drafts)
                      ? run_drafts_budgeted(e, batch, step, budget, gated ? &guard : nullptr)
                      : run(e, batch, step);
        for (auto w : std::span(pending + begin, size)) w.seq->sp = meta(w).sp;
        if (st != HM_ENGINE_OK) return st;
        for (unsigned i = 0; i < size; ++i) {
            auto w = pending[begin + i];
            const uint32_t slot_idx = plan.rows[w.base].slot_index;
            auto &slot = plan.slots[slot_idx];
            auto &s = *w.seq;
            const uint32_t max_allowed = slot_max_allowed(slot, s, quotas[i].granted);
            const bool count_ok = e.w.dspine2
                                      ? (s.pending_draft_count >= 1u &&
                                         s.pending_draft_count <= max_allowed)
                                      : (s.pending_draft_count == quotas[i].granted);
            const uint32_t actual_tokens = s.pending_draft_count + 1u;
            if (!count_ok ||
                (!s.pending_q_sparse.empty() && s.pending_q_sparse.size() != s.pending_draft_count) ||
                spec_verify_mode(s.offer.sp, false, s.pending_q_probs.size(), actual_tokens,
                                 s.sharded_q_count(), uint32_t(s.pending_q_sparse.size())) ==
                    SpecVerifyMode::Missing)
                return fail(HM_ENGINE_E_PROTOCOL);
            for (unsigned j = 1; j < actual_tokens; ++j)
                if (s.pending_drafts[j - 1] >= kVocab) return fail(HM_ENGINE_E_PROTOCOL);
            const uint32_t in_place_tokens = std::min<uint32_t>(actual_tokens, slot.token_count);
            for (unsigned j = 1; j < in_place_tokens; ++j)
                plan.spec_drafts[w.base + j - 1] = plan.rows[w.base + j].token_id =
                    s.pending_drafts[j - 1];
            slot_new_count[slot_idx] = actual_tokens;
            if (actual_tokens != slot.token_count) {
                any_resized = true;
                if (actual_tokens > slot.token_count) any_grown = true;
            }
            slot.deferred = false;
            s.offer = {};
        }
        begin += size;
    }
    if (any_resized) {
        static_assert(kSpecMaxRows <= kSpecBatchRows);
        uint32_t new_total = 0;
        for (unsigned i = 0; i < plan.slots.size(); ++i) {
            if (slot_new_count[i] > kSpecBatchRows - new_total)
                return fail(HM_ENGINE_E_PROTOCOL);
            new_total += slot_new_count[i];
        }
        if (plan.rows.size() > kSpecBatchRows ||
            (plan.slots.size() == 1u && new_total > kSpecMaxRows))
            return fail(HM_ENGINE_E_PROTOCOL);
        uint32_t new_drafts[kSpecCompMaxRows] = {};
        if (!any_grown) {
            uint32_t old_base = 0, new_base = 0;
            for (unsigned i = 0; i < plan.slots.size(); ++i) {
                auto &slot = plan.slots[i];
                const uint32_t old_count = slot.token_count;
                const uint32_t new_count = slot_new_count[i];
                for (uint32_t j = 0; j < new_count; ++j) {
                    plan.rows[new_base + j] = plan.rows[old_base + j];
                    if (!slot.kind && j > 0u)
                        new_drafts[new_base + j - 1u] = plan.spec_drafts[old_base + j - 1u];
                }
                slot.token_count = new_count;
                old_base += old_count;
                new_base += new_count;
            }
            plan.rows.resize(new_base);
        } else {
            std::array<RowPlan, kSpecBatchRows> new_rows{};
            struct WipeGuard {
                RowPlan *rows;
                size_t rows_bytes;
                uint32_t *drafts;
                size_t drafts_bytes;
                ~WipeGuard() {
                    explicit_bzero(rows, rows_bytes);
                    explicit_bzero(drafts, drafts_bytes);
                }
            } wipe{new_rows.data(), sizeof(new_rows), new_drafts, sizeof(new_drafts)};
            uint32_t old_base = 0, new_base = 0;
            for (unsigned i = 0; i < plan.slots.size(); ++i) {
                auto &slot = plan.slots[i];
                const uint32_t old_count = slot.token_count;
                const uint32_t new_count = slot_new_count[i];
                const uint32_t copy_n = std::min(old_count, new_count);
                for (uint32_t j = 0; j < copy_n; ++j) {
                    new_rows[new_base + j] = plan.rows[old_base + j];
                    if (!slot.kind && j > 0u)
                        new_drafts[new_base + j - 1u] = plan.spec_drafts[old_base + j - 1u];
                }
                if (new_count > old_count) {
                    auto *s = seq_lookup(e, slot.seq_id, false);
                    if (!s || slot.kind || s->pending_draft_count != new_count - 1u)
                        return fail(HM_ENGINE_E_PROTOCOL);
                    for (uint32_t j = old_count; j < new_count; ++j) {
                        const uint32_t tok = s->pending_drafts[j - 1u];
                        if (tok >= uint32_t(kVocab)) return fail(HM_ENGINE_E_PROTOCOL);
                        new_rows[new_base + j] = {slot.seq_id, slot.pos + j, tok, 0u, i,
                                                  UINT32_MAX, 3u};
                        new_drafts[new_base + j - 1u] = tok;
                    }
                }
                slot.token_count = new_count;
                old_base += old_count;
                new_base += new_count;
            }
            plan.rows.assign(new_rows.data(), new_rows.data() + new_base);
            std::copy_n(new_drafts, kSpecCompMaxRows, plan.spec_drafts);
            return complete();
        }
        std::copy_n(new_drafts, kSpecCompMaxRows, plan.spec_drafts);
        explicit_bzero(new_drafts, sizeof(new_drafts));
    }
    return complete();
}

hm_engine_status_t run_drafts_budgeted(Engine &e, const DraftBatch &batch, uint64_t step,
                                       Dspine2DraftBudget &budget,
                                       Dspine2ShapeGuard *shape_guard) {
    if (e.w.dspine2) {
        const uint32_t active = budget.active_streams ? budget.active_streams : batch.size;
        auto fail = [&](hm_engine_status_t status) {
            return shape_guard ? shape_guard->fail(status) : status;
        };
        auto run_group = [&](Dspine2Batch &group, bool greedy,
                             uint32_t group_rows) -> hm_engine_status_t {
            if (budget.hybrid_reserved < group_rows) return fail(HM_ENGINE_E_PROTOCOL);
            bool agreed = false;
            if (shape_guard) {
                auto gst = shape_guard->group(e, group, greedy, step, active);
                if (gst != HM_ENGINE_OK) return gst;
                agreed = true;
            }
            budget.hybrid_reserved -= group_rows;
            auto dst = dspine2_draft_batch(e, group, greedy, step, active, &budget, agreed);
            if (dst != HM_ENGINE_OK && shape_guard) return shape_guard->fail(dst);
            return dst;
        };
        for (bool greedy : {true, false}) {
            Dspine2Batch group;
            uint32_t group_rows = 0;
            for (unsigned i = 0; i < batch.size; ++i) {
                const auto &s = batch.slots[i];
                if (s.slot >= e.slot_seq.size() || !e.slot_seq[s.slot])
                    return fail(HM_ENGINE_E_PROTOCOL);
                auto &seq = *e.slot_seq[s.slot];
                if (spec_greedy(seq.sp) != greedy) continue;
                bool prev = s.pos && seq.dfly_prev_valid;
                if (prev && (seq.dfly_prev_pos != s.pos - 1 || !seq.dfly_prev_x_norm || !seq.dfly_prev_topk))
                    return fail(HM_ENGINE_E_PROTOCOL);
                if (!group.add(s, prev ? seq.dfly_prev_x_norm : nullptr,
                               prev ? seq.dfly_prev_topk : nullptr))
                    return fail(HM_ENGINE_E_PROTOCOL);
                group_rows += 1u + s.count;
                if (group.size == kDspine2Slots) {
                    auto st = run_group(group, greedy, group_rows);
                    if (st != HM_ENGINE_OK) return st;
                    group = {};
                    group_rows = 0;
                }
            }
            if (group.size) {
                auto st = run_group(group, greedy, group_rows);
                if (st != HM_ENGINE_OK) return st;
            }
        }
        return HM_ENGINE_OK;
    }
    return run_drafts(e, batch, step);
}

hm_engine_status_t run_drafts(Engine &e, const DraftBatch &batch, uint64_t step) {
    hm_engine_status_t st;
    if (e.w.dspine2) {
        Dspine2DraftBudget local_budget{};
        local_budget.active_streams = batch.size;
        uint32_t total_rows = 0;
        for (unsigned i = 0; i < batch.size; ++i) total_rows += 1u + batch.slots[i].count;
        local_budget.global_room = total_rows < kSpecBatchRows ? kSpecBatchRows - total_rows : 0u;
        local_budget.hybrid_reserved = total_rows;
        return run_drafts_budgeted(e, batch, step, local_budget);
    }
    if (!e.w.dfly) {
        for (unsigned first = 0; first < batch.size; first += kDsparkSlots) {
            DsparkBatch group;
            group.size = std::min(kDsparkSlots,batch.size-first);
            for (unsigned j = 0; j < group.size; ++j) {
                const auto &s = batch.slots[first+j];
                group.slots[j] = {group.rows,s.count,s.anchor,s.slot,s.pos};
                group.rows += s.count;
                group.width = std::max(group.width,s.window()+s.count);
            }
            st = dspark_draft_batch(e,group,step);
            if (st != HM_ENGINE_OK) return st;
        }
        return HM_ENGINE_OK;
    }
    for (bool greedy : {true,false}) {
        DflyBatch group;
        for (unsigned i = 0; i < batch.size; ++i) {
            const auto &s = batch.slots[i];
            auto &seq = *e.slot_seq[s.slot];
            if (spec_greedy(seq.sp) != greedy) continue;
            bool prev = s.pos && seq.dfly_prev_valid;
            if (prev && (seq.dfly_prev_pos != s.pos-1 || !seq.dfly_prev_x_norm || !seq.dfly_prev_topk))
                return HM_ENGINE_E_PROTOCOL;
            if (!group.add(s,prev ? seq.dfly_prev_x_norm : nullptr,prev ? seq.dfly_prev_topk : nullptr))
                return HM_ENGINE_E_PROTOCOL;
            if (group.size == kDflySlots) {
                st = dfly_draft_batch(e,group,greedy,step);
                if (st != HM_ENGINE_OK) return st;
                group = {};
            }
        }
        if (group.size) {
            st = dfly_draft_batch(e,group,greedy,step);
            if (st != HM_ENGINE_OK) return st;
        }
    }
    return HM_ENGINE_OK;
}

} // namespace hmrt
