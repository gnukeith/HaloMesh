#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace hmrt {
namespace {

constexpr uint32_t kDraftRopeLayer = 28;

inline hm_context dctx(Engine &e) {
    return hm_context{static_cast<void *>(e.stream), e.device_error};
}
inline const uint16_t *bf(const TensorRef &t) {
    return reinterpret_cast<const uint16_t *>(t.ptr);
}
inline const float *fp(const TensorRef &t) {
    return reinterpret_cast<const float *>(t.ptr);
}
inline uint64_t dspine2_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

hm_engine_status_t dspine2_allgather_topk(Engine &e, const uint32_t *dev_ids,
                                          const float *dev_vals, uint32_t rows, uint32_t k,
                                          std::vector<uint32_t> &merged_ids,
                                          std::vector<float> &merged_vals, bool ordered = true,
                                          bool already_synced = false) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (!already_synced) {
        if (e.dspine2_pkt_local.size() < per_rank_bytes) e.dspine2_pkt_local.resize(per_rank_bytes);
        auto stream = static_cast<hipStream_t>(e.stream);
        if (hipMemcpyAsync(e.dspine2_pkt_local.data(), dev_ids, n * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(e.dspine2_pkt_local.data() + n * sizeof(uint32_t), dev_vals,
                           n * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, uint32_t(n)))
            return HM_ENGINE_E_HIP;
    }
    if (e.dspine2_pkt_all.size() < per_rank_bytes * 3u)
        e.dspine2_pkt_all.resize(per_rank_bytes * 3u);
    auto st = allgather_equal_bytes(e, e.dspine2_pkt_local.data(), per_rank_bytes,
                                    e.dspine2_pkt_all.data());
    if (st != HM_ENGINE_OK) return st;

    if (e.dspine2_rank_ids.size() < 3u * n) e.dspine2_rank_ids.resize(3u * n);
    if (e.dspine2_rank_vals.size() < 3u * n) e.dspine2_rank_vals.resize(3u * n);
    for (unsigned r = 0; r < 3u; ++r) {
        const uint8_t *src = e.dspine2_pkt_all.data() + size_t(r) * per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(e.dspine2_rank_vals.data() + size_t(r) * n, src + n * sizeof(uint32_t),
                    n * sizeof(float));
    }
    if (merged_ids.size() < n) merged_ids.resize(n);
    if (merged_vals.size() < n) merged_vals.resize(n);
    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids.data(), merged_vals.data(), ordered);
    return HM_ENGINE_OK;
}

hm_engine_status_t dspine2_moe_top3(Engine &e, const ModelWeights::LayerW &L, uint32_t rows,
                                    const uint16_t *x_norm, const uint16_t **result) {
    hm_context ctx = dctx(e);
    if (!rows || rows > kDspine2Slots * kDspine2Block) return HM_ENGINE_E_INVALID;
    if (!L.gate_w.replicated) return HM_ENGINE_E_LOAD;
    hm_engine_status_t st = linear_bf16_to_f32(e, x_norm, L.gate_w, rows, e.gate_logits);
    if (st != HM_ENGINE_OK) return st;
    ops::moe_route(e.gate_logits, L.gate_bias_all, L.gate_bias_vl_all, nullptr, rows, kMtpExperts,
                   kMtpTopK, e.gate_ids, e.gate_routes);
    OutputReduction reduction;
    st = reduction.begin(e, rows * kHidden, true);
    if (st != HM_ENGINE_OK) return st;
    float *out = reduction.dest(e.moe_f32);
    for (unsigned base = 0; base < rows; base += kDedupChunkRows) {
        hm_moe_dedup md{x_norm + size_t(base) * kHidden,
                        L.experts_dev,
                        nullptr,
                        nullptr,
                        nullptr,
                        e.gate_ids + size_t(base) * kMtpTopK,
                        e.gate_routes + size_t(base) * kMtpTopK,
                        e.moe_dedup_scratch,
                        e.moe_dedup_bytes,
                        out + size_t(base) * kHidden,
                        std::min(rows - base, kDedupChunkRows),
                        kHidden,
                        kMoeInter / 3,
                        kMtpExperts,
                        kMtpTopK};
        auto rc = L.experts_u2_dev ? hm_moe_decode_dedup_u2(ctx, {md, L.experts_u2_dev})
                                   : hm_moe_decode_dedup(ctx, md);
        if (rc != HM_OK) return HM_ENGINE_E_HIP;
    }
    return reduction.finish(e, out, e.ffn_out_x, result);
}

hm_engine_status_t dspine2_stage_attention(Engine &e, const ModelWeights::LayerW &L,
                                           const Dspine2Batch &batch, unsigned stage,
                                           const uint16_t **result) {
    hm_context ctx = dctx(e);
    const uint32_t rows = batch.rows();
    auto st = linear_bf16_to_bf16(e, e.x_norm, L.wq_a, L.wq_a_fp8 ? &L.wq_a_scale : nullptr, rows,
                                  e.qr_full);
    if (st != HM_ENGINE_OK) return st;
    st = linear_bf16_to_bf16(e, e.x_norm, L.wkv, L.wkv_fp8 ? &L.wkv_scale : nullptr, rows,
                             e.kv_full);
    if (st != HM_ENGINE_OK) return st;
    if (e.tier1_fusions) {
        st = ops::qnorm_and_pack_window(e.qr_full, bf(L.q_norm), e.kv_full, bf(L.kv_norm),
                                        e.group_last_dev, rows, int(kDraftRopeLayer), nullptr,
                                        nullptr, true);
        if (st != HM_ENGINE_OK) return st;
    } else {
        if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.qr_full), bf(L.q_norm),
                            reinterpret_cast<hm_bf16 *>(e.qr_full), rows, kQLora, 1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        if (hm_rmsnorm_bf16(ctx, reinterpret_cast<hm_bf16 *>(e.kv_full), bf(L.kv_norm),
                            reinterpret_cast<hm_bf16 *>(e.kv_full), rows, kKVDim, 1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        ops::rope_apply(e.kv_full, e.group_last_dev, rows, kKVDim, kRopeDim, int(kDraftRopeLayer),
                        0);
        if (hm_window_kv_quant_fp8(ctx, reinterpret_cast<const hm_bf16 *>(e.kv_full), e.packed_qkv,
                                   rows) != HM_OK ||
            hm_window_kv_unpack_fp8(ctx, e.packed_qkv, reinterpret_cast<hm_bf16 *>(e.kv_full),
                                    rows) != HM_OK)
            return HM_ENGINE_E_HIP;
    }
    st = linear_bf16_to_bf16(e, e.qr_full, L.wq_b, L.wq_b_fp8 ? &L.wq_b_scale : nullptr, rows,
                             e.q_buf);
    if (st != HM_ENGINE_OK) return st;
    ops::rope_apply_heads(e.q_buf, e.group_last_dev, rows, L.local_heads, kHeadDim, kRopeDim,
                          int(kDraftRopeLayer));

    ops::dspine2_context(e, batch, stage);
    ops::dspine2_attention(e, L, batch);

    auto *wo = reinterpret_cast<uint16_t *>(e.attn_packed);
    st = apply_wo_a(e, L, rows, e.q_buf, wo, true);
    if (st != HM_ENGINE_OK) return st;

    if (!L.wo_b_fp8) return HM_ENGINE_E_LOAD;
    OutputReduction reduction;
    st = reduction.begin(e, rows * kHidden, true);
    if (st != HM_ENGINE_OK) return st;
    float *local = reduction.dest(e.tmp_f32);
    hm_weights ww{L.wo_b.ptr, L.wo_b_scale.ptr};
    if (hm_fp8_ue8m0_gemm_wmma_bf16(ctx, wo, ww, local, HM_FP32, rows, L.wo_b.rows, L.wo_b.cols) !=
        HM_OK)
        return HM_ENGINE_E_HIP;
    return reduction.finish(e, local, e.attn_out_x, result);
}

hm_engine_status_t dspine2_spine_hop(Engine &e, const Dspine2Batch &batch, uint32_t hop,
                                     uint16_t *streams, const float *hc_attn24,
                                     const uint16_t *anchor_embeds) {
    const auto &d = *e.w.dspine2;
    auto stream = static_cast<hipStream_t>(e.stream);
    hm_context ctx = dctx(e);
    const uint32_t bs = batch.size;
    const uint32_t rows = batch.rows();
    const uint32_t snd_rows = bs * (kDspine2Block - 1);

    // 1. Collapse 4-stream mHC state using pre_mix = hc_attn24[0..3].
    ops::dspine2_hc_collapse(streams, hc_attn24, e.x_norm, rows);

    // Compact sender slots 0..6 for each sequence into e.ffn_out_x [bs * 7, kHidden].
    // For solo bs == 1, slots 0..6 are already contiguous at e.x_norm.
    const uint16_t *snd_src = e.x_norm;
    if (bs > 1u) {
        for (uint32_t b = 0; b < bs; ++b) {
            if (hipMemcpyAsync(e.ffn_out_x + size_t(b) * (kDspine2Block - 1) * kHidden,
                               e.x_norm + size_t(b) * kDspine2Block * kHidden,
                               size_t(kDspine2Block - 1) * kHidden * 2, hipMemcpyDeviceToDevice,
                               stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        snd_src = e.ffn_out_x;
    }

    // 2. Layer-to-lexical SwiGLU translator (row-sharded down/gate -> col-sharded up -> 1 AR).
    uint16_t *hn_s = e.tmp_bf16;
    uint16_t *g_buf = hn_s + size_t(snd_rows) * kHidden;
    uint16_t *d_buf = g_buf + size_t(snd_rows) * d.read_gate[hop].rows;
    if (hm_rmsnorm_bf16(ctx, snd_src, bf(d.read_norms[hop]), hn_s, snd_rows, kHidden,
                        kDspine2BridgeEps) != HM_OK)
        return HM_ENGINE_E_HIP;
    auto st = linear_bf16_to_bf16(e, hn_s, d.read_gate[hop], nullptr, snd_rows, g_buf);
    if (st != HM_ENGINE_OK) return st;
    st = linear_bf16_to_bf16(e, hn_s, d.read_down[hop], nullptr, snd_rows, d_buf);
    if (st != HM_ENGINE_OK) return st;
    ops::dspine2_silu_mul_unclipped(g_buf, d_buf, g_buf, snd_rows, d.read_gate[hop].rows);

    const uint16_t *up_out = nullptr;
    {
        OutputReduction reduction;
        st = reduction.begin(e, snd_rows * kHidden, true);
        if (st != HM_ENGINE_OK) return st;
        float *local = reduction.dest(e.tmp_f32);
        st = linear_bf16_to_f32(e, g_buf, d.read_up[hop], snd_rows, local);
        if (st != HM_ENGINE_OK) return st;
        st = reduction.finish(e, local, e.attn_out_x, &up_out);
        if (st != HM_ENGINE_OK) return st;
    }
    uint16_t *h_q = e.ffn_out_x;
    ops::dspine2_spine_res_add(hn_s, up_out, d.ctrl_read_res[hop], h_q, snd_rows);
    if (up_out != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;

    // 3. Balanced Core-8192 shortlist projection + distributed Top-16 merge.
    TensorRef core_ref{};
    core_ref.ptr = reinterpret_cast<const uint8_t *>(d.core_head_bal);
    core_ref.dtype = DType::BF16;
    core_ref.rows = d.core_local_rows;
    core_ref.cols = kHidden;
    st = linear_bf16_to_f32(e, h_q, core_ref, snd_rows, e.index_logits);
    if (st != HM_ENGINE_OK) return st;
    ops::dspine2_topk_local(e.index_logits, snd_rows, d.core_local_rows, d.core_local_off,
                            kDspine2TopM, e.tmp_u32,
                            reinterpret_cast<float *>(e.tmp_u32 + size_t(snd_rows) * kDspine2TopM));
    st = dspine2_allgather_topk(e, e.tmp_u32,
                                reinterpret_cast<const float *>(e.tmp_u32 +
                                                                size_t(snd_rows) * kDspine2TopM),
                                snd_rows, kDspine2TopM, e.dspine2_merged_ids, e.dspine2_merged_vals);
    if (st != HM_ENGINE_OK) return st;

    // Upload merged Top-16 (core indices 0..8191 + scores) and build soft embeddings locally.
    const size_t top16_n = size_t(snd_rows) * kDspine2TopM;
    for (size_t i = 0; i < top16_n; ++i) {
        if (e.dspine2_merged_ids[i] >= kDspine2CoreK || !std::isfinite(e.dspine2_merged_vals[i]))
            return HM_ENGINE_E_HIP;
    }
    if (hipMemcpyAsync(e.tmp_u32, e.dspine2_merged_ids.data(), top16_n * sizeof(uint32_t),
                       hipMemcpyHostToDevice, stream) != hipSuccess ||
        hipMemcpyAsync(e.tmp_u32 + top16_n, e.dspine2_merged_vals.data(), top16_n * sizeof(float),
                       hipMemcpyHostToDevice, stream) != hipSuccess)
        return HM_ENGINE_E_HIP;

    uint16_t *en_buf = e.tmp_bf16;
    uint16_t *sn_buf = en_buf + size_t(rows) * kHidden;
    ops::dspine2_spine_soft_embed(e.tmp_u32,
                                  reinterpret_cast<const float *>(e.tmp_u32 + top16_n),
                                  d.core_embed_rep, anchor_embeds, d.ctrl_beta[hop],
                                  bf(d.emb_norms[hop]), en_buf, bs);

    // 4. Shared 8-head causal ALiBi Q, K, V (col-sharded -> ONE batched AllReduce!).
    if (hm_rmsnorm_bf16(ctx, e.x_norm, bf(d.state_norms[hop]), sn_buf, rows, kHidden,
                        kDspine2BridgeEps) != HM_OK)
        return HM_ENGINE_E_HIP;
    const uint32_t q_off = d.spine_pfx_q.col_off, q_cols = d.spine_pfx_q.cols;
    uint16_t *sn_slice = sn_buf + size_t(rows) * kHidden;
    uint16_t *en_slice = sn_slice + size_t(rows) * q_cols;
    ops::slice_cols_bf16(sn_buf, rows, kHidden, q_off, q_cols, sn_slice);
    ops::slice_cols_bf16(en_buf, rows, kHidden, d.spine_pfx_k.col_off, d.spine_pfx_k.cols,
                         en_slice);

    const uint32_t qkv_elems = 3u * rows * kDspine2SpineDim;
    const uint16_t *qkv_res = nullptr;
    {
        OutputReduction reduction;
        st = reduction.begin(e, qkv_elems, true);
        if (st != HM_ENGINE_OK) return st;
        float *local = reduction.dest(e.tmp_f32);
        st = linear_bf16_to_f32(e, sn_slice, d.spine_pfx_q, rows, local);
        if (st != HM_ENGINE_OK) return st;
        st = linear_bf16_to_f32(e, en_slice, d.spine_pfx_k, rows,
                                local + size_t(rows) * kDspine2SpineDim);
        if (st != HM_ENGINE_OK) return st;
        st = linear_bf16_to_f32(e, en_slice, d.spine_pfx_v, rows,
                                local + 2u * size_t(rows) * kDspine2SpineDim);
        if (st != HM_ENGINE_OK) return st;
        st = reduction.finish(e, local, e.kv_full, &qkv_res);
        if (st != HM_ENGINE_OK) return st;
    }

    const uint16_t *q_ptr = qkv_res;
    const uint16_t *k_ptr = qkv_res + size_t(rows) * kDspine2SpineDim;
    const uint16_t *v_ptr = qkv_res + 2u * size_t(rows) * kDspine2SpineDim;
    uint16_t *u_write = e.tmp_bf16;
    ops::dspine2_spine_alibi_recur(q_ptr, k_ptr, v_ptr, e.dspine2_u_state, d.fp32_controls_dev, bs,
                                   hop, u_write);
    if (qkv_res != e.kv_full && (st = record_consumed(e)) != HM_ENGINE_OK) return st;

    // 5. Write projection (col-sharded) + RMS-scaled 4-stream mHC lift (protect_slot0 = true).
    const auto &wp = d.write_projs[hop];
    uint16_t *u_slice = u_write + size_t(snd_rows) * kDspine2SpineDim;
    ops::slice_cols_bf16(u_write, snd_rows, kDspine2SpineDim, wp.col_off, wp.cols, u_slice);
    const uint16_t *w_out = nullptr;
    {
        OutputReduction reduction;
        st = reduction.begin(e, snd_rows * kHidden, true);
        if (st != HM_ENGINE_OK) return st;
        float *local = reduction.dest(e.tmp_f32);
        st = linear_bf16_to_f32(e, u_slice, wp, snd_rows, local);
        if (st != HM_ENGINE_OK) return st;
        st = reduction.finish(e, local, e.attn_out_x, &w_out);
        if (st != HM_ENGINE_OK) return st;
    }
    ops::dspine2_spine_write_lift(streams, e.x_norm, hc_attn24, w_out, d.ctrl_write_scale[hop], bs);
    if (w_out != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
    return HM_ENGINE_OK;
}

} // namespace

hm_engine_status_t dspine2_select_token(Engine &e, SeqState &seq, const uint32_t *cand_ids,
                                        const float *cand_scores, uint32_t k_cand, bool greedy,
                                        uint64_t step_id, uint32_t depth,
                                        SeqState::SparseQRow *out_sparse, uint32_t *out_tok,
                                        double *out_prob) {
    if (!k_cand || k_cand > kDspine2Pass1TopK || !out_tok) return HM_ENGINE_E_INVALID;
    if (greedy) {
        uint32_t best_id = UINT32_MAX;
        float best_v = -INFINITY;
        for (uint32_t i = 0; i < k_cand; ++i) {
            if (cand_ids[i] >= uint32_t(kVocab) || !std::isfinite(cand_scores[i])) continue;
            if (best_id == UINT32_MAX || cand_scores[i] > best_v ||
                (cand_scores[i] == best_v && cand_ids[i] < best_id)) {
                best_v = cand_scores[i];
                best_id = cand_ids[i];
            }
        }
        if (best_id >= uint32_t(kVocab)) return HM_ENGINE_E_HIP;
        if (out_prob) {
            double denom = 0.0;
            for (uint32_t i = 0; i < k_cand; ++i) {
                if (cand_ids[i] >= uint32_t(kVocab) || !std::isfinite(cand_scores[i])) continue;
                denom += std::exp(double(cand_scores[i]) - double(best_v));
            }
            *out_prob = (denom >= 1.0 && std::isfinite(denom)) ? (1.0 / denom) : 0.0;
        }
        *out_tok = best_id;
        return HM_ENGINE_OK;
    }
    uint32_t valid_ids[kDspine2Pass1TopK];
    float valid_scores[kDspine2Pass1TopK];
    uint32_t valid_n = 0;
    for (uint32_t i = 0; i < k_cand; ++i) {
        if (cand_ids[i] >= uint32_t(kVocab) || !std::isfinite(cand_scores[i])) continue;
        valid_ids[valid_n] = cand_ids[i];
        valid_scores[valid_n] = cand_scores[i];
        ++valid_n;
    }
    if (!valid_n) return HM_ENGINE_E_HIP;
    auto &probs = e.p_probs_buf;
    build_distribution(valid_scores, int(valid_n), seq.sp.temperature, seq.sp.top_k, seq.sp.top_p,
                       probs);
    if (probs.size() != valid_n) return HM_ENGINE_E_HIP;
    if (out_sparse) {
        out_sparse->count = valid_n;
        for (uint32_t i = 0; i < valid_n; ++i) {
            out_sparse->ids[i] = valid_ids[i];
            out_sparse->probs[i] = probs[i];
        }
    }
    Rng rng(dspine2_mix64(seq.sp.seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                          (uint64_t(seq.seq_id) << 32) ^ (seq.emitted * 131u + 1000u + depth)));
    uint32_t idx = sample_distribution(probs, rng);
    if (idx >= valid_n || !(probs[idx] > 0.0)) return HM_ENGINE_E_HIP;
    if (out_prob) *out_prob = probs[idx];
    *out_tok = valid_ids[idx];
    return HM_ENGINE_OK;
}

hm_engine_status_t dspine2_pass1_prefix_lengths(Engine &e, const Dspine2Batch &batch,
                                                const uint32_t *merged_ids,
                                                const float *merged_vals, uint32_t k_cand,
                                                double min_cum_prob, uint8_t *out_k) {
    if (!batch.size || batch.size > kDspine2Slots || !k_cand || k_cand > kDspine2Pass1TopK ||
        !merged_ids || !merged_vals || !out_k)
        return HM_ENGINE_E_INVALID;
    for (uint32_t b = 0; b < batch.size; ++b) {
        const uint32_t max_k = batch.slots[b].count;
        if (!max_k || max_k > kDspine2Block) return HM_ENGINE_E_INVALID;
        if (!(min_cum_prob > 0.0) || max_k <= 1u) {
            out_k[b] = uint8_t(max_k);
            continue;
        }
        auto &seq = *e.slot_seq[batch.slots[b].slot];
        double cum = 1.0;
        uint32_t chosen = 1u;
        for (uint32_t j = 0; j < max_k; ++j) {
            const size_t off = (size_t(b) * kDspine2Block + j) * k_cand;
            float valid_scores[kDspine2Pass1TopK];
            uint32_t valid_n = 0;
            for (uint32_t i = 0; i < k_cand; ++i) {
                if (merged_ids[off + i] >= uint32_t(kVocab) || !std::isfinite(merged_vals[off + i]))
                    continue;
                valid_scores[valid_n++] = merged_vals[off + i];
            }
            if (!valid_n) return HM_ENGINE_E_HIP;
            auto &probs = e.p_probs_buf;
            build_distribution(valid_scores, int(valid_n), seq.sp.temperature, seq.sp.top_k,
                               seq.sp.top_p, probs);
            if (probs.size() != valid_n) return HM_ENGINE_E_HIP;
            double max_p = 0.0;
            for (uint32_t i = 0; i < valid_n; ++i)
                if (probs[i] > max_p) max_p = probs[i];
            if (!(max_p > 0.0 && std::isfinite(max_p))) return HM_ENGINE_E_HIP;
            chosen = j + 1u;
            cum *= max_p;
            if (cum < min_cum_prob) break;
        }
        out_k[b] = uint8_t(chosen);
    }
    return HM_ENGINE_OK;
}

void dspine2_update_greedy_active(uint32_t bs, const Dspine2Batch &batch, uint32_t j,
                                  const double *step_probs, double min_cum_prob, double *cum_prob,
                                  uint32_t &active_mask) {
    for (uint32_t b = 0; b < bs; ++b) {
        if (!(active_mask & (1u << b))) continue;
        if (j >= batch.slots[b].count) {
            active_mask &= ~(1u << b);
            continue;
        }
        cum_prob[b] *= step_probs[b];
        if (j + 1u >= batch.slots[b].count || (min_cum_prob > 0.0 && cum_prob[b] < min_cum_prob))
            active_mask &= ~(1u << b);
    }
}

hm_engine_status_t dspine2_agree_error_and_payload(Engine &e, hm_engine_status_t local_st,
                                                   const void *local_payload, uint32_t payload_bytes,
                                                   void *owner_payload, uint32_t owner_rank) {
    if (owner_rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_INVALID;
    if (!e.fabric.connected) return local_st;
    hm_rdma_inline_exchange_t ex{};
    if (sizeof(uint32_t) + payload_bytes > sizeof(ex.local)) return HM_ENGINE_E_INVALID;
    ex.length = uint32_t(sizeof(uint32_t)) + payload_bytes;
    const uint32_t local_code = uint32_t(local_st);
    std::memcpy(ex.local, &local_code, sizeof(local_code));
    if (payload_bytes) std::memcpy(ex.local + sizeof(local_code), local_payload, payload_bytes);
    auto st = exchange_inline(e, ex, 0);
    if (st != HM_ENGINE_OK) return st;

    uint32_t codes[3] = {local_code, 0u, 0u};
    for (int p = 0; p < 2; ++p) std::memcpy(&codes[p + 1], ex.peer[p], sizeof(uint32_t));
    std::sort(codes, codes + 3);
    for (uint32_t c : codes)
        if (c != uint32_t(HM_ENGINE_OK)) return hm_engine_status_t(c);

    if (payload_bytes) {
        if (e.cfg.rank == owner_rank) {
            std::memcpy(owner_payload, local_payload, payload_bytes);
        } else {
            const int link = e.fabric.peer_link[owner_rank];
            if (link < 0 || unsigned(link) >= HM_RDMA_LINKS) return HM_ENGINE_E_PROTOCOL;
            std::memcpy(owner_payload, ex.peer[link] + sizeof(uint32_t), payload_bytes);
        }
    }
    return HM_ENGINE_OK;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    const size_t stride = size_t(rows) * k_per_rank;
    auto pack_key = [](float val, uint32_t id) -> uint64_t {
        uint32_t raw = 0;
        std::memcpy(&raw, &val, sizeof(raw));
        const uint32_t neg_zero = (raw == 0x80000000u) ? 1u : 0u;
        const uint32_t cmp = neg_zero ? 0u : raw;
        const uint32_t asc = (cmp & 0x80000000u) ? ~cmp : (cmp ^ 0x80000000u);
        const uint32_t desc = ~asc;
        return (uint64_t(desc) << 32) | (uint64_t(id) << 1) | uint64_t(neg_zero);
    };
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    thread_local std::vector<uint64_t> keys;
    thread_local std::vector<uint64_t> keep_buf;
    thread_local std::vector<uint64_t> tmp_buf;
    thread_local std::vector<uint64_t> bnd_buf;
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    uint32_t hist[2048];
    for (uint32_t r = 0; r < rows; ++r) {
        keys.clear();
        bool high_id = false;
        uint32_t or_id = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                const uint32_t id = ids[i];
                const float v = vals[i];
                if (id == UINT32_MAX || !std::isfinite(v)) continue;
                if (id >= 0x80000000u) {
                    high_id = true;
                    break;
                }
                or_id |= id;
                keys.push_back(pack_key(v, id));
            }
            if (high_id) break;
        }
        if (high_id) {
            // Fallback for synthetic IDs >= 2^31 (unreachable for vocab/core IDs).
            struct Entry {
                float val;
                uint32_t id;
            };
            std::vector<Entry> fb;
            fb.reserve(max_in);
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i)
                    if (ids[i] != UINT32_MAX && std::isfinite(vals[i])) fb.push_back({vals[i], ids[i]});
            }
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            };
            const size_t keep = std::min<size_t>(k_out, fb.size());
            if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + keep, fb.end(), cmp);
            if (ordered) std::sort(fb.begin(), fb.begin() + keep, cmp);
            for (size_t i = 0; i < keep; ++i) {
                out_ids[size_t(r) * k_out + i] = fb[i].id;
                out_vals[size_t(r) * k_out + i] = fb[i].val;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
            continue;
        }

        const size_t n_valid = keys.size();
        const size_t keep = std::min<size_t>(k_out, n_valid);
        keep_buf.clear();
        if (keep == 0u) {
            // Nothing valid; fill sentinels below.
        } else if (keep == n_valid) {
            keep_buf.assign(keys.begin(), keys.end());
        } else if (n_valid <= 64u) {
            std::nth_element(keys.begin(), keys.begin() + keep, keys.end());
            keep_buf.assign(keys.begin(), keys.begin() + keep);
        } else {
            std::memset(hist, 0, sizeof(hist));
            for (uint64_t k : keys) ++hist[k >> 53];
            size_t acc = 0;
            uint32_t cut_b = 0;
            for (; cut_b < 2048u; ++cut_b) {
                if (acc + hist[cut_b] >= keep) break;
                acc += hist[cut_b];
            }
            const size_t need_bnd = keep - acc;
            bnd_buf.clear();
            for (uint64_t k : keys) {
                const uint32_t b = uint32_t(k >> 53);
                if (b < cut_b)
                    keep_buf.push_back(k);
                else if (b == cut_b)
                    bnd_buf.push_back(k);
            }
            if (need_bnd > 0u && need_bnd < bnd_buf.size()) {
                // Partition at need_bnd - 1 so bnd_buf[need_bnd - 1] is guaranteed to be
                // the exact need_bnd-th smallest key in the boundary bucket.
                std::nth_element(bnd_buf.begin(), bnd_buf.begin() + (need_bnd - 1u), bnd_buf.end());
                if (!ordered) {
                    const uint64_t thresh_cmp = bnd_buf[need_bnd - 1u] & ~1ULL;
                    size_t added = 0;
                    for (uint64_t k : keys) {
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) < thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                    for (uint64_t k : keys) {
                        if (added == need_bnd) break;
                        if (uint32_t(k >> 53) == cut_b && (k & ~1ULL) == thresh_cmp) {
                            keep_buf.push_back(k);
                            ++added;
                        }
                    }
                } else {
                    keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
                }
            } else {
                keep_buf.insert(keep_buf.end(), bnd_buf.begin(), bnd_buf.begin() + need_bnd);
            }
        }

        if (ordered && keep > 1u) {
            if (keep <= 64u || or_id >= (1u << 18)) {
                std::sort(keep_buf.begin(), keep_buf.end());
            } else {
                // Exact 5-pass LSD radix sort over active bits:
                // ID bits [1..9] (9b), [10..18] (9b), score desc bits [32..42] (11b),
                // [43..53] (11b), [54..63] (10b).
                tmp_buf.resize(keep);
                uint64_t *src = keep_buf.data();
                uint64_t *dst = tmp_buf.data();
                auto pass = [&](unsigned shift, unsigned bits) {
                    const uint32_t buckets = 1u << bits;
                    const uint64_t mask = uint64_t(buckets - 1u);
                    uint32_t cnt[2048];
                    std::memset(cnt, 0, buckets * sizeof(uint32_t));
                    for (size_t i = 0; i < keep; ++i) ++cnt[(src[i] >> shift) & mask];
                    uint32_t off = 0;
                    for (uint32_t b = 0; b < buckets; ++b) {
                        uint32_t c = cnt[b];
                        cnt[b] = off;
                        off += c;
                    }
                    for (size_t i = 0; i < keep; ++i) {
                        uint64_t k = src[i];
                        dst[cnt[(k >> shift) & mask]++] = k;
                    }
                    std::swap(src, dst);
                };
                pass(1u, 9u);
                pass(10u, 9u);
                pass(32u, 11u);
                pass(43u, 11u);
                pass(54u, 10u);
                if (src != keep_buf.data()) std::memcpy(keep_buf.data(), src, keep * sizeof(uint64_t));
            }
        }

        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(keep_buf[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[size_t(r) * k_out + i] = UINT32_MAX;
            out_vals[size_t(r) * k_out + i] = -INFINITY;
        }
    }
}

hm_engine_status_t dspine2_init_caches(Engine &e) {
    if (!e.w.dspine2) return HM_ENGINE_OK;
    if (e.cfg.rank >= 3) return HM_ENGINE_E_INVALID;
    auto &d = *e.w.dspine2;
    auto stream = static_cast<hipStream_t>(e.stream);
    hm_context ctx = dctx(e);
    ops::set_ctx(e.stream, e.device_error);

    // Perform all local validation and cache allocations before entering any collective,
    // then synchronize preflight status across all 3 ranks so no rank hangs on peer failure.
    hm_engine_status_t local_st = HM_ENGINE_OK;
    uint16_t *w_gate_e = nullptr, *w_up_e = nullptr;
    struct FreeTmp {
        uint16_t *&a, *&b;
        ~FreeTmp() {
            if (a) report_cleanup(hipFree(a));
            if (b) report_cleanup(hipFree(b));
        }
    } free_tmp{w_gate_e, w_up_e};

    // 1. Resolve FP32 scalar/vector controls once at startup.
    float raw_inv[2]{}, read_res[2]{}, write_sc[2]{}, tail_sc[3]{}, rec_bias[kDspine2SpineDim]{};
    if (hipMemcpy(raw_inv, d.raw_inv_temp.ptr, sizeof(raw_inv), hipMemcpyDeviceToHost) !=
            hipSuccess ||
        hipMemcpy(read_res, d.read_res_scales.ptr, sizeof(read_res), hipMemcpyDeviceToHost) !=
            hipSuccess ||
        hipMemcpy(write_sc, d.write_scales.ptr, sizeof(write_sc), hipMemcpyDeviceToHost) !=
            hipSuccess ||
        hipMemcpy(tail_sc, d.tail_scales.ptr, sizeof(tail_sc), hipMemcpyDeviceToHost) !=
            hipSuccess ||
        hipMemcpy(rec_bias, d.rec_gate_biases.ptr, sizeof(rec_bias), hipMemcpyDeviceToHost) !=
            hipSuccess) {
        local_st = HM_ENGINE_E_HIP;
    }
    std::array<uint32_t, kDspine2CoreK> core_u32{};
    const uint32_t local_inter = d.tail_gate_proj.rows;
    if (local_st == HM_ENGINE_OK) {
        for (int h = 0; h < 2; ++h) {
            d.ctrl_read_res[h] = read_res[h];
            d.ctrl_write_scale[h] = write_sc[h];
            d.ctrl_beta[h] = 0.5f + 11.5f / (1.f + std::exp(-raw_inv[h]));
        }
        d.ctrl_tail_scale1 = tail_sc[1];
        float rec_sig[kDspine2SpineDim];
        for (uint32_t i = 0; i < kDspine2SpineDim; ++i)
            rec_sig[i] = 1.f / (1.f + std::exp(-rec_bias[i]));
        if (hipMalloc(reinterpret_cast<void **>(&d.fp32_controls_dev), sizeof(rec_sig)) !=
                hipSuccess ||
            hipMemcpy(d.fp32_controls_dev, rec_sig, sizeof(rec_sig), hipMemcpyHostToDevice) !=
                hipSuccess) {
            local_st = HM_ENGINE_E_HIP;
        }
    }

    // 2. Validate Core-8192 IDs, memory headroom, and allocate all device caches locally.
    if (local_st == HM_ENGINE_OK) {
        d.core_tok_to_idx.fill(0xffffu);
        std::array<int64_t, kDspine2CoreK> core_i64{};
        if (hipMemcpy(core_i64.data(), d.core_ids.ptr, kDspine2CoreK * sizeof(int64_t),
                      hipMemcpyDeviceToHost) != hipSuccess) {
            local_st = HM_ENGINE_E_HIP;
        } else {
            for (uint32_t i = 0; i < kDspine2CoreK; ++i) {
                if (core_i64[i] < 0 || core_i64[i] >= kVocab ||
                    d.core_tok_to_idx[size_t(core_i64[i])] != 0xffffu) {
                    local_st = HM_ENGINE_E_LOAD;
                    break;
                }
                core_u32[i] = uint32_t(core_i64[i]);
                d.core_tok_to_idx[core_u32[i]] = uint16_t(i);
            }
            if (local_st == HM_ENGINE_OK) d.mask_core_idx = d.core_tok_to_idx[kDspine2MaskToken];
        }
    }
    if (local_st == HM_ENGINE_OK) {
        int core_ext[3]{};
        split32_extents(int(kDspine2CoreK), core_ext);
        d.core_local_rows = uint32_t(core_ext[e.cfg.rank]);
        d.core_local_off = uint32_t(split32_offset(int(kDspine2CoreK), int(e.cfg.rank)));
        if (!local_inter || d.tail_up_proj.rows != local_inter ||
            d.tail_gate_proj.cols != 2u * kHidden || d.tail_up_proj.cols != 2u * kHidden) {
            local_st = HM_ENGINE_E_LOAD;
        } else {
            const size_t cache_need =
                size_t(d.core_local_rows) * kHidden * 2u + size_t(kDspine2CoreK) * kHidden * 2u +
                size_t(4u * local_inter) * kHidden * 2u + size_t(kVocab) * 2u * local_inter * 2u;
            size_t mem_free = 0, mem_total = 0;
            if (hipMemGetInfo(&mem_free, &mem_total) != hipSuccess) {
                local_st = HM_ENGINE_E_HIP;
            } else if (mem_free < cache_need + (256ull << 20)) {
                local_st = HM_ENGINE_E_CAPACITY;
            } else if (hipMalloc(reinterpret_cast<void **>(&d.core_head_bal),
                                 size_t(d.core_local_rows) * kHidden * 2) != hipSuccess ||
                       hipMalloc(reinterpret_cast<void **>(&d.core_embed_rep),
                                 size_t(kDspine2CoreK) * kHidden * 2) != hipSuccess ||
                       hipMalloc(reinterpret_cast<void **>(&d.tail_gu_h),
                                 size_t(2u * local_inter) * kHidden * 2) != hipSuccess ||
                       hipMalloc(reinterpret_cast<void **>(&d.tail_gu_e_cache),
                                 size_t(kVocab) * 2u * local_inter * 2) != hipSuccess ||
                       hipMalloc(reinterpret_cast<void **>(&w_gate_e),
                                 size_t(local_inter) * kHidden * 2) != hipSuccess ||
                       hipMalloc(reinterpret_cast<void **>(&w_up_e),
                                 size_t(local_inter) * kHidden * 2) != hipSuccess) {
                local_st = HM_ENGINE_E_HIP;
            }
        }
    }

    // Pre-reserve host scratch and compute Core-8192 digest before the preflight barrier
    // so any single-rank bad_alloc is exchanged cleanly as HM_ENGINE_E_CAPACITY without stranding.
    uint8_t core_digest[32]{};
    if (local_st == HM_ENGINE_OK) {
        try {
            const size_t max_p1 = size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK;
            const size_t max_pkt = max_p1 * (sizeof(uint32_t) + sizeof(float));
            e.dspine2_pkt_local.reserve(max_pkt);
            e.dspine2_pkt_all.reserve(max_pkt * 3u);
            e.dspine2_rank_ids.reserve(max_p1 * 3u);
            e.dspine2_rank_vals.reserve(max_p1 * 3u);
            e.dspine2_merged_ids.reserve(max_p1);
            e.dspine2_merged_vals.reserve(max_p1);
            e.dspine2_step_ids.reserve(size_t(kDspine2Slots) * (kDspine2Block - 1u) *
                                       kDspine2Pass1TopK);
            e.dspine2_step_scores.reserve(size_t(kDspine2Slots) * kDspine2Pass1TopK);
            blake3_digest(reinterpret_cast<const uint8_t *>(core_u32.data()),
                          core_u32.size() * sizeof(uint32_t), core_digest);
        } catch (const std::bad_alloc &) {
            local_st = HM_ENGINE_E_CAPACITY;
        }
    }

    // Agree on cache-preflight status AND exact ordered Core-8192 ID digest across all 3 ranks
    // with deterministic error precedence.
    {
        constexpr uint32_t kDspine2PreflightTag = 0x44535035u;
        struct PreflightMsg {
            uint32_t tag;
            uint32_t status;
            uint8_t digest[32];
        } msg{kDspine2PreflightTag, uint32_t(local_st), {}};
        static_assert(sizeof(PreflightMsg) == 40u && sizeof(PreflightMsg) <= HM_RDMA_INLINE_MAX_BYTES);
        std::memcpy(msg.digest, core_digest, sizeof(core_digest));
        hm_rdma_inline_exchange_t ex{};
        ex.length = sizeof(msg);
        std::memcpy(ex.local, &msg, sizeof(msg));
        auto bar_st = exchange_inline(e, ex, 30000000000ULL);
        if (bar_st != HM_ENGINE_OK) return bar_st;
        uint32_t statuses[3] = {uint32_t(local_st), 0u, 0u};
        bool digest_mismatch = false;
        for (int p = 0; p < 2; ++p) {
            PreflightMsg peer{};
            std::memcpy(&peer, ex.peer[p], sizeof(peer));
            if (peer.tag != kDspine2PreflightTag) return HM_ENGINE_E_PROTOCOL;
            statuses[p + 1] = peer.status;
            if (local_st == HM_ENGINE_OK && peer.status == uint32_t(HM_ENGINE_OK) &&
                std::memcmp(peer.digest, core_digest, sizeof(core_digest)) != 0) {
                digest_mismatch = true;
            }
        }
        std::sort(statuses, statuses + 3);
        for (uint32_t s : statuses)
            if (s != uint32_t(HM_ENGINE_OK)) return static_cast<hm_engine_status_t>(s);
        if (digest_mismatch) return HM_ENGINE_E_PROTOCOL;
    }

    // Populate balanced Core-8192 head rows and replicated Core-8192 embeddings in 256-row chunks.
    constexpr uint32_t kCoreChunk = 256;
    for (uint32_t c0 = 0; c0 < kDspine2CoreK; c0 += kCoreChunk) {
        const uint32_t cnt = std::min(kCoreChunk, kDspine2CoreK - c0);
        if (hipMemcpyAsync(e.group_start_dev, core_u32.data() + c0, cnt * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;

        // Replicated Core-8192 head slice -> keep only this rank's balanced range.
        ops::dspine2_gather_head_rows(e.w.head, e.group_start_dev, cnt, e.w.head_off, e.tmp_bf16);
        auto st = allreduce_bf16_inplace(e, e.tmp_bf16, cnt * kHidden);
        if (st != HM_ENGINE_OK) return st;
        const uint32_t lo = std::max(c0, d.core_local_off);
        const uint32_t hi = std::min(c0 + cnt, d.core_local_off + d.core_local_rows);
        if (lo < hi) {
            if (hipMemcpyAsync(d.core_head_bal + size_t(lo - d.core_local_off) * kHidden,
                               e.tmp_bf16 + size_t(lo - c0) * kHidden,
                               size_t(hi - lo) * kHidden * 2, hipMemcpyDeviceToDevice, stream) !=
                hipSuccess)
                return HM_ENGINE_E_HIP;
        }
    }

    // 3. Unzip hidden-side tail_gu_h [2*local_inter, 5120], scatter Core-8192 embeddings
    //    into d.core_embed_rep (zero extra GPU RAM, zero extra startup collectives), and
    //    precompute tail_gu_e_cache [kVocab, 2*local_inter] BF16 in one pass.
    ops::dspine2_unzip_cols(d.tail_gate_proj, 0, kHidden, d.tail_gu_h);
    ops::dspine2_unzip_cols(d.tail_up_proj, 0, kHidden, d.tail_gu_h + size_t(local_inter) * kHidden);
    ops::dspine2_unzip_cols(d.tail_gate_proj, kHidden, kHidden, w_gate_e);
    ops::dspine2_unzip_cols(d.tail_up_proj, kHidden, kHidden, w_up_e);

    auto agree_init_status = [&](hm_engine_status_t status) -> hm_engine_status_t {
        constexpr uint32_t kInitSyncTag = 0x44534953u;
        uint32_t msg[2] = {kInitSyncTag, uint32_t(status)};
        hm_rdma_inline_exchange_t ex{};
        ex.length = sizeof(msg);
        std::memcpy(ex.local, msg, sizeof(msg));
        auto bar_st = exchange_inline(e, ex, 30000000000ULL);
        if (bar_st != HM_ENGINE_OK) return bar_st;
        uint32_t statuses[3] = {uint32_t(status), 0u, 0u};
        for (int p = 0; p < 2; ++p) {
            uint32_t peer[2]{};
            std::memcpy(peer, ex.peer[p], sizeof(peer));
            if (peer[0] != kInitSyncTag) return HM_ENGINE_E_PROTOCOL;
            statuses[p + 1] = peer[1];
        }
        std::sort(statuses, statuses + 3);
        for (uint32_t s : statuses)
            if (s != uint32_t(HM_ENGINE_OK)) return static_cast<hm_engine_status_t>(s);
        return HM_ENGINE_OK;
    };

    constexpr uint32_t kVocabChunk = 512;
    uint32_t chunk_ids[kVocabChunk]{};
    uint32_t core_pairs[kVocabChunk]{};
    uint16_t *g_buf = e.tmp_bf16 + size_t(kVocabChunk) * kHidden;
    uint16_t *u_buf = g_buf + size_t(kVocabChunk) * local_inter;
    hm_engine_status_t chunk_st = HM_ENGINE_OK;
    for (uint32_t v0 = 0; v0 < uint32_t(kVocab); v0 += kVocabChunk) {
        const uint32_t cnt = std::min(kVocabChunk, uint32_t(kVocab) - v0);
        uint32_t n_core = 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            chunk_ids[i] = v0 + i;
            const uint16_t cidx = d.core_tok_to_idx[v0 + i];
            if (cidx < kDspine2CoreK) core_pairs[n_core++] = (uint32_t(cidx) << 16) | i;
        }
        if (chunk_st == HM_ENGINE_OK) {
            if (hipMemcpyAsync(e.group_start_dev, chunk_ids, cnt * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess ||
                hipMemsetAsync(e.tmp_bf16, 0, size_t(cnt) * kHidden * 2, stream) != hipSuccess) {
                chunk_st = HM_ENGINE_E_HIP;
            } else {
                ops::embed_gather(e.w.embed, cnt, e.group_start_dev, e.tmp_bf16, kHidden);
                const hipError_t launch_err = hipGetLastError();
                const hipError_t sync_err = hipStreamSynchronize(stream);
                if (launch_err != hipSuccess || sync_err != hipSuccess)
                    chunk_st = HM_ENGINE_E_HIP;
            }
        }
        auto st = agree_init_status(chunk_st);
        if (st != HM_ENGINE_OK) return st;
        st = allreduce_bf16_inplace(e, e.tmp_bf16, cnt * kHidden);
        if (st != HM_ENGINE_OK) return st;
        chunk_st = HM_ENGINE_OK;
        // Scatter Core-8192 reduced BF16 embeddings before in-place tail RMSNorm.
        if (n_core) {
            if (hipMemcpyAsync(e.tmp_u32, core_pairs, n_core * sizeof(uint32_t),
                               hipMemcpyHostToDevice, stream) != hipSuccess)
                chunk_st = HM_ENGINE_E_HIP;
            else
                ops::dspine2_scatter_bf16_rows(e.tmp_bf16, e.tmp_u32, n_core, d.core_embed_rep);
        }
        if (chunk_st == HM_ENGINE_OK &&
            hm_rmsnorm_bf16(ctx, e.tmp_bf16, bf(d.tail_embed_norm), e.tmp_bf16, cnt, kHidden,
                            kDspine2BridgeEps) != HM_OK)
            chunk_st = HM_ENGINE_E_HIP;
        if (chunk_st == HM_ENGINE_OK &&
            (hm_bf16_gemm_bf16(ctx, e.tmp_bf16, w_gate_e, g_buf, cnt, local_inter, kHidden) !=
                 HM_OK ||
             hm_bf16_gemm_bf16(ctx, e.tmp_bf16, w_up_e, u_buf, cnt, local_inter, kHidden) != HM_OK))
            chunk_st = HM_ENGINE_E_HIP;
        if (chunk_st == HM_ENGINE_OK) {
            ops::dspine2_interleave_gu(g_buf, u_buf,
                                       d.tail_gu_e_cache + size_t(v0) * 2u * local_inter, cnt,
                                       local_inter);
            const hipError_t launch_err = hipGetLastError();
            const hipError_t sync_err = hipStreamSynchronize(stream);
            if (launch_err != hipSuccess || sync_err != hipSuccess)
                chunk_st = HM_ENGINE_E_HIP;
        }
    }
    if (auto st = agree_init_status(chunk_st); st != HM_ENGINE_OK) return st;

    if (hipStreamSynchronize(stream) != hipSuccess) return HM_ENGINE_E_HIP;
    return check_device_error(e, true);
}

hm_engine_status_t dspine2_save_predecessor(Engine &e, SeqState &s, uint32_t first, uint32_t count) {
    if (!e.w.dspine2 || !count) return HM_ENGINE_OK;
    const auto &d = *e.w.dspine2;
    auto stream = static_cast<hipStream_t>(e.stream);
    hm_context ctx = dctx(e);
    ops::set_ctx(e.stream, e.device_error);

    auto run_window = [&](uint32_t win_first, uint32_t win_n, uint16_t *hidden_dst,
                          const uint8_t *target_win_base) -> hm_engine_status_t {
        if (!win_n) return HM_ENGINE_OK;
        // A. MultiLayerHiddenFusion ([L21, L37, L38, L39] -> L40) on committed window rows.
        uint16_t *aux_cat = e.tmp_bf16;
        uint16_t *l40_normed = aux_cat + size_t(win_n) * kDspine2AuxLayers * kHidden;
        uint16_t *a_lat = l40_normed + size_t(win_n) * kHidden;
        uint16_t *g_lat = a_lat + size_t(win_n) * d.aux_down.rows;
        uint16_t *fused_out = g_lat + size_t(win_n) * d.aux_gate.rows;
        uint16_t *x_in = fused_out + size_t(win_n) * kHidden;
        uint16_t *x_slice = x_in + size_t(win_n) * kHidden;

        ops::dspine2_aux_norm_cat(e.main_hidden + size_t(win_first) * kDspine2AuxLayers * kHidden,
                                  bf(d.aux_norms[0]), bf(d.aux_norms[1]), bf(d.aux_norms[2]),
                                  bf(d.aux_norms[3]), aux_cat, win_n);
        auto st = linear_bf16_to_bf16(e, aux_cat, d.aux_down, nullptr, win_n, a_lat);
        if (st != HM_ENGINE_OK) return st;
        if (hm_rmsnorm_bf16(ctx, e.x_norm + size_t(win_first) * kHidden, bf(d.aux_l40_norm),
                            l40_normed, win_n, kHidden, 1e-20f) != HM_OK)
            return HM_ENGINE_E_HIP;
        st = linear_bf16_to_bf16(e, l40_normed, d.aux_gate, nullptr, win_n, g_lat);
        if (st != HM_ENGINE_OK) return st;
        ops::dspine2_silu_sigmoid_mul(a_lat, g_lat, bf(d.aux_gate_bias), a_lat, win_n,
                                      d.aux_down.rows);
        const uint16_t *delta = nullptr;
        {
            OutputReduction reduction;
            st = reduction.begin(e, win_n * kHidden, true);
            if (st != HM_ENGINE_OK) return st;
            float *local = reduction.dest(e.tmp_f32);
            st = linear_bf16_to_f32(e, a_lat, d.aux_up, win_n, local);
            if (st != HM_ENGINE_OK) return st;
            st = reduction.finish(e, local, e.attn_out_x, &delta);
            if (st != HM_ENGINE_OK) return st;
        }
        ops::add_bf16(e.x_norm + size_t(win_first) * kHidden, delta, fused_out,
                      size_t(win_n) * kHidden);
        if (delta != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;

        // B. 3-stage Hybrid Own-SWA residual projections batched into ONE RDMA AllReduce.
        const uint16_t *swa_all = nullptr;
        {
            OutputReduction reduction;
            st = reduction.begin(e, 3u * win_n * kKVDim, true);
            if (st != HM_ENGINE_OK) return st;
            float *local = reduction.dest(e.tmp_f32);
            for (unsigned stage = 0; stage < 3u; ++stage) {
                if (hm_rmsnorm_bf16(ctx, fused_out, bf(d.swa_in_norm[stage]), x_in, win_n, kHidden,
                                    1e-20f) != HM_OK)
                    return HM_ENGINE_E_HIP;
                ops::slice_cols_bf16(x_in, win_n, kHidden, d.swa_wkv[stage].col_off,
                                     d.swa_wkv[stage].cols, x_slice);
                st = linear_bf16_to_f32(e, x_slice, d.swa_wkv[stage], win_n,
                                        local + size_t(stage) * win_n * kKVDim);
                if (st != HM_ENGINE_OK) return st;
            }
            st = reduction.finish(e, local, e.dspine2_swa_tmp, &swa_all);
            if (st != HM_ENGINE_OK) return st;
        }
        for (unsigned stage = 0; stage < 3u; ++stage) {
            uint16_t *ring = e.dfly_window + (size_t(s.slot) * 3u + stage) * kWindow * kKVDim;
            const uint8_t *target_ring =
                target_win_base + size_t(37u + stage) * kWindow * kWindowBytes;
            ops::dspine2_swa_residual_scatter(ring, target_ring,
                                              swa_all + size_t(stage) * win_n * kKVDim,
                                              bf(d.swa_kv_norm[stage]), bf(d.swa_gate[stage]),
                                              e.row_pos_dev + win_first, win_n);
        }
        if (swa_all != e.dspine2_swa_tmp && (st = record_consumed(e)) != HM_ENGINE_OK) return st;

        if (hidden_dst &&
            hipMemcpyAsync(hidden_dst, fused_out + size_t(win_n - 1) * kHidden, kHidden * 2,
                           hipMemcpyDeviceToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
        return HM_ENGINE_OK;
    };

    const uint8_t *live_target_win = e.window_ring + size_t(s.slot) * kSpecSnapWinBytes;
    unsigned cut = 0;
    uint32_t last_cap_id = kNoPrefix;
    const auto start = e.plan.rows[first].abs_pos;
    for (auto [end, id] : s.captures) {
        if (end <= start || end > start + count) continue;
        unsigned span_end = end - start;
        unsigned n = std::min<unsigned>(span_end - cut, kWindow);
        // Use the uncorrupted target window captured at `end` in prefix_data(id) rather than
        // live e.window_ring, which may already be overwritten by rows after `end`.
        auto st = run_window(first + span_end - n, n,
                             reinterpret_cast<uint16_t *>(e.prefix_data(id) + kPrefixDraftOffset),
                             e.prefix_data(id));
        if (st != HM_ENGINE_OK) return st;
        for (unsigned stage = 0; stage < 3u; ++stage) {
            uint16_t *ring = e.dfly_window + (size_t(s.slot) * 3u + stage) * kWindow * kKVDim;
            constexpr size_t bytes = kDflyWindowBytes / 3u;
            if (hipMemcpyAsync(e.prefix_data(id) + kPrefixDflyWindow + stage * bytes, ring, bytes,
                               hipMemcpyDeviceToDevice, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
        auto *p_topk = reinterpret_cast<int32_t *>(e.prefix_data(id) + kPrefixDraftOffset + kHidden * 2);
        ops::dspine2_union_l32_l36(p_topk, p_topk + kIndexTopK, p_topk, 1);
        cut = span_end;
        last_cap_id = id;
    }

    const unsigned tail_n = std::min<unsigned>(count - cut, kWindow);
    if (tail_n) {
        auto st = run_window(first + count - tail_n, tail_n, s.dfly_prev_x_norm, live_target_win);
        if (st != HM_ENGINE_OK) return st;
    } else if (last_cap_id != kNoPrefix) {
        // Last prefix capture in this frame coincided with its final row; copy its fused hidden.
        if (hipMemcpyAsync(s.dfly_prev_x_norm, e.prefix_data(last_cap_id) + kPrefixDraftOffset,
                           kHidden * 2, hipMemcpyDeviceToDevice, stream) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }

    const uint32_t row = first + count - 1;
    if (e.plan.spec_verify) {
        const int32_t *l36 = e.dfly_topk_save + size_t(row) * kIndexTopK;
        const int32_t *l32 = e.dfly_topk_save + size_t(kSpecCompMaxRows + row) * kIndexTopK;
        ops::dspine2_union_l32_l36(l36, l32, s.dfly_prev_topk, 1);
    } else {
        ops::dspine2_union_l32_l36(s.dfly_prev_topk, s.dfly_prev_topk + kIndexTopK,
                                   s.dfly_prev_topk, 1);
    }
    s.dfly_prev_pos = e.plan.rows[row].abs_pos;
    s.dfly_prev_valid = true;
    return HM_ENGINE_OK;
}

hm_engine_status_t dspine2_draft_batch(Engine &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, bool *stream_drained) {
    if (stream_drained) *stream_drained = false;
    if (!e.w.dspine2 || !batch.size || batch.size > kDspine2Slots) return HM_ENGINE_E_INVALID;
    const auto &d = *e.w.dspine2;
    if (!d.tail_gu_e_cache || !d.tail_gu_h || !d.core_head_bal || !d.core_embed_rep)
        return HM_ENGINE_E_LOAD;
    ops::set_ctx(e.stream, e.device_error);
    hm_context ctx = dctx(e);
    auto stream = static_cast<hipStream_t>(e.stream);
    const uint32_t bs = batch.size;
    const uint32_t rows = batch.rows();

    // ==================== Pillar 1: Entry Fusion + Slot Init ====================
    // Zero-RAM local gather from d.core_embed_rep when all anchors & mask hit Core-8192.
    ops::dspine2_prepare(e, batch);
    bool all_core = (d.mask_core_idx < kDspine2CoreK);
    Dspine2PrevToks anchor_core{};
    for (uint32_t b = 0; b < bs && all_core; ++b) {
        const uint32_t a = batch.slots[b].anchor;
        if (a >= uint32_t(kVocab) || d.core_tok_to_idx[a] >= kDspine2CoreK) {
            all_core = false;
        } else {
            anchor_core.tok[b] = d.core_tok_to_idx[a];
        }
    }
    if (all_core) {
        ops::dspine2_embed_from_core(d.core_embed_rep, anchor_core, d.mask_core_idx, bs, e.x_norm,
                                     e.img_embed);
    } else {
        const uint16_t *emb_res = nullptr;
        {
            OutputReduction reduction;
            auto st = reduction.begin(e, rows * kHidden, false);
            if (st != HM_ENGINE_OK) return st;
            uint16_t *local = reduction.dest(e.x_norm);
            ops::fill_zero(local, size_t(rows) * kHidden * 2);
            ops::embed_gather(e.w.embed, rows, e.group_start_dev, local, kHidden);
            st = reduction.finish(e, local, e.x_norm, &emb_res);
            if (st != HM_ENGINE_OK) return st;
        }
        if (emb_res != e.x_norm) {
            if (hipMemcpyAsync(e.x_norm, emb_res, size_t(rows) * kHidden * 2,
                               hipMemcpyDeviceToDevice, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
            auto st = record_consumed(e);
            if (st != HM_ENGINE_OK) return st;
        }
        for (uint32_t b = 0; b < bs; ++b) {
            if (hipMemcpyAsync(e.img_embed + size_t(b) * kHidden,
                               e.x_norm + size_t(b) * kDspine2Block * kHidden, kHidden * 2,
                               hipMemcpyDeviceToDevice, stream) != hipSuccess)
                return HM_ENGINE_E_HIP;
        }
    }

    uint16_t *mtp_eh = e.tmp_bf16;
    uint16_t *ctx_eh = mtp_eh + size_t(bs) * 2u * kHidden;
    uint16_t *eh_slice = ctx_eh + size_t(bs) * 2u * kHidden;
    float *raw_slot0_rms = e.dspine2_tail_rms;
    ops::dspine2_entry_norm_cat(batch, e.x_norm, bf(d.enorm), bf(d.hnorm), bf(d.ctx_enorm),
                                bf(d.ctx_hnorm), mtp_eh, ctx_eh, raw_slot0_rms);

    // MTPFusionSlot0 (eh_proj, col-sharded) + ContextAwareSlotInit down (col-sharded) -> 1 AllReduce!
    const uint32_t ctx_down_rows = (kDspine2Block - 1) * kDspine2CtxRank;
    const uint16_t *entry_proj = nullptr;
    uint32_t entry_slot = UINT32_MAX;
    {
        OutputReduction reduction;
        auto st = reduction.begin(e, bs * (kHidden + ctx_down_rows), true);
        if (st != HM_ENGINE_OK) return st;
        float *local = reduction.dest(e.tmp_f32);
        ops::slice_cols_bf16(mtp_eh, bs, 2u * kHidden, d.eh_proj.col_off, d.eh_proj.cols, eh_slice);
        st = linear_bf16_to_f32(e, eh_slice, d.eh_proj, bs, local);
        if (st != HM_ENGINE_OK) return st;
        ops::slice_cols_bf16(ctx_eh, bs, 2u * kHidden, d.ctx_down.col_off, d.ctx_down.cols,
                             eh_slice);
        st = linear_bf16_to_f32(e, eh_slice, d.ctx_down, bs, local + size_t(bs) * kHidden);
        if (st != HM_ENGINE_OK) return st;
        st = reduction.finish(e, local, e.attn_out_x, &entry_proj);
        if (st != HM_ENGINE_OK) return st;
        entry_slot = reduction.slot.slot;
    }
    const uint16_t *mtp_delta = entry_proj;
    uint16_t *ctx_lat = e.tmp_bf16;
    ops::dspine2_silu_bf16(entry_proj + size_t(bs) * kHidden, ctx_lat, size_t(bs) * ctx_down_rows);

    // ContextAwareSlotInit up[0..6] (col-sharded -> ONE batched AllReduce for all 7 slots!).
    const uint16_t *ctx_deltas = nullptr;
    uint32_t ctx_slot = UINT32_MAX;
    {
        OutputReduction reduction;
        auto st = reduction.begin(e, bs * (kDspine2Block - 1) * kHidden, true);
        if (st != HM_ENGINE_OK) return st;
        float *local = reduction.dest(e.tmp_f32);
        uint16_t *lat_slice = ctx_lat + size_t(bs) * ctx_down_rows;
        for (unsigned s = 0; s < kDspine2Block - 1; ++s) {
            const auto &up = d.ctx_up[s];
            if (bs == 1u) {
                st = linear_bf16_to_f32(e, ctx_lat + size_t(s) * kDspine2CtxRank + up.col_off, up,
                                        1u, local + size_t(s) * kHidden);
                if (st != HM_ENGINE_OK) return st;
                continue;
            }
            for (uint32_t b = 0; b < bs; ++b) {
                if (hipMemcpyAsync(lat_slice + size_t(b) * up.cols,
                                   ctx_lat + (size_t(b) * (kDspine2Block - 1) + s) * kDspine2CtxRank +
                                       up.col_off,
                                   size_t(up.cols) * 2, hipMemcpyDeviceToDevice, stream) !=
                    hipSuccess)
                    return HM_ENGINE_E_HIP;
            }
            // Write into slot-interleaved [b, s, kHidden] layout via per-slot projection.
            st = linear_bf16_to_f32(e, lat_slice, up, bs, e.coll_f32);
            if (st != HM_ENGINE_OK) return st;
            for (uint32_t b = 0; b < bs; ++b) {
                if (hipMemcpyAsync(local + (size_t(b) * (kDspine2Block - 1) + s) * kHidden,
                                   e.coll_f32 + size_t(b) * kHidden, kHidden * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream) != hipSuccess)
                    return HM_ENGINE_E_HIP;
            }
        }
        st = reduction.finish(e, local, e.ffn_out_x, &ctx_deltas);
        if (st != HM_ENGINE_OK) return st;
        ctx_slot = reduction.slot.slot;
    }

    uint16_t *cur = e.h_bf16;
    uint16_t *nxt = e.h_bf16_b;
    ops::dspine2_entry_finish(batch, e.x_norm, mtp_delta, bf(d.gate), bf(d.slot_embed), ctx_deltas,
                              raw_slot0_rms, cur);
    if (entry_proj != e.attn_out_x) {
        auto st = record_consumed(e, entry_slot);
        if (st != HM_ENGINE_OK) return st;
    }
    if (ctx_deltas != e.ffn_out_x) {
        auto st = record_consumed(e, ctx_slot);
        if (st != HM_ENGINE_OK) return st;
    }

    // ==================== 3-Stage Backbone + Pillar 2 Pre-MoE 2-Hop Spine ====================
    const float *pre_src = e.pre_mix;
    uint32_t pre_stride = 4;
    bool pre_normalized = false;
    auto run_hc_sink = [&](const TensorRef &fn, const TensorRef &sc, const TensorRef &base,
                           float *out24) -> hm_engine_status_t {
        if (e.tier1_fusions && fn.replicated && fn.rows == 24u && rows <= 16u) {
            return ops::hc_proj_sinkhorn(cur, fp(fn), rows, fp(sc), fp(base), e.hc_mix, out24,
                                         e.hc_partial, e.hc_counters);
        }
        auto st = project_hc(e, cur, fn, rows);
        if (st != HM_ENGINE_OK) return st;
        return hm_mhc_sinkhorn_fp32(ctx, e.hc_mix, fp(sc), fp(base), out24, rows) == HM_OK
                   ? HM_ENGINE_OK
                   : HM_ENGINE_E_HIP;
    };
    for (unsigned stage = 0; stage < 3u; ++stage) {
        const auto &L = d.layers[stage];
        auto st = run_hc_sink(L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, e.hc_attn24);
        if (st != HM_ENGINE_OK) return st;
        if (!pre_normalized) {
            st = ops::hc_pre_rmsnorm(cur, pre_src, pre_stride, bf(L.attn_norm), rows, e.x_norm);
            if (st != HM_ENGINE_OK) return st;
        }

        const uint16_t *attn_res = nullptr;
        st = dspine2_stage_attention(e, L, batch, stage, &attn_res);
        if (st != HM_ENGINE_OK) return st;

        const bool has_spine = (stage == 1u || stage == 2u);
        bool ffn_normalized = false;
        if (e.tier1_fusions && !has_spine) {
            if (hm_hc_post_collapse_rmsnorm_bf16(
                    ctx, reinterpret_cast<const hm_bf16 *>(attn_res),
                    reinterpret_cast<const hm_bf16 *>(cur), e.hc_attn24,
                    reinterpret_cast<const hm_bf16 *>(L.ffn_norm.ptr),
                    reinterpret_cast<hm_bf16 *>(nxt), reinterpret_cast<hm_bf16 *>(e.x_norm), rows,
                    kHidden, 1e-20f) != HM_OK)
                return HM_ENGINE_E_HIP;
            ffn_normalized = true;
        } else {
            ops::hc_post(attn_res, cur, e.hc_attn24, rows, nxt);
        }
        if (attn_res != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
        std::swap(cur, nxt);

        // Pillar 2: Pre-MoE 2-Hop Spine on Stage 1 (hop=0) and Stage 2 (hop=1).
        if (has_spine) {
            st = dspine2_spine_hop(e, batch, stage - 1u, cur, e.hc_attn24, e.img_embed);
            if (st != HM_ENGINE_OK) return st;
        }

        st = run_hc_sink(L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, e.hc_ffn24);
        if (st != HM_ENGINE_OK) return st;
        if (!ffn_normalized) {
            st = ops::hc_pre_rmsnorm(cur, e.hc_attn24, 24, bf(L.ffn_norm), rows, e.x_norm);
            if (st != HM_ENGINE_OK) return st;
        }

        const uint16_t *moe_res = nullptr;
        st = dspine2_moe_top3(e, L, rows, e.x_norm, &moe_res);
        if (st != HM_ENGINE_OK) return st;
        if (e.tier1_fusions) {
            const uint16_t *next_norm =
                stage + 1u < 3u ? bf(d.layers[stage + 1u].attn_norm) : bf(d.final_norm);
            if (hm_hc_post_collapse_rmsnorm_bf16(
                    ctx, reinterpret_cast<const hm_bf16 *>(moe_res),
                    reinterpret_cast<const hm_bf16 *>(cur), e.hc_ffn24,
                    reinterpret_cast<const hm_bf16 *>(next_norm),
                    reinterpret_cast<hm_bf16 *>(nxt), reinterpret_cast<hm_bf16 *>(e.x_norm), rows,
                    kHidden, 1e-20f) != HM_OK)
                return HM_ENGINE_E_HIP;
            pre_normalized = true;
        } else {
            ops::hc_post(moe_res, cur, e.hc_ffn24, rows, nxt);
            pre_normalized = false;
        }
        if (moe_res != e.ffn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;
        std::swap(cur, nxt);
        pre_src = e.hc_ffn24;
        pre_stride = 24;
    }

    // Final stage2.norm -> h_base [bs, 8, 5120] in e.x_norm.
    hm_engine_status_t st = HM_ENGINE_OK;
    if (!pre_normalized) {
        st = ops::hc_pre_rmsnorm(cur, pre_src, pre_stride, bf(d.final_norm), rows, e.x_norm);
        if (st != HM_ENGINE_OK) return st;
    }

    // ==================== Pillar 3: Pass-1 Top-1024 + 7-Step Single-Vocab E Tail ====================
    uint32_t max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) max_count = std::max(max_count, batch.slots[b].count);

    const uint32_t k_cand = kDspine2Pass1TopK;
    st = linear_bf16_to_f32(e, e.x_norm, e.w.head, rows, e.index_logits);
    if (st != HM_ENGINE_OK) return st;
    ops::dspine2_topk_local(e.index_logits, rows, e.w.head_rows, e.w.head_off, k_cand,
                            e.dspine2_cand_ids, e.dspine2_cand_vals);

    const size_t p1_n = size_t(rows) * k_cand;
    const size_t p1_bytes = p1_n * (sizeof(uint32_t) + sizeof(float));
    if (e.dspine2_pkt_local.size() < p1_bytes) e.dspine2_pkt_local.resize(p1_bytes);
    if (hipMemcpyAsync(e.dspine2_pkt_local.data(), e.dspine2_cand_ids, p1_n * sizeof(uint32_t),
                       hipMemcpyDeviceToHost, stream) != hipSuccess ||
        hipMemcpyAsync(e.dspine2_pkt_local.data() + p1_n * sizeof(uint32_t), e.dspine2_cand_vals,
                       p1_n * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
        !sync_producer(e, uint32_t(p1_n)))
        return HM_ENGINE_E_HIP;

    // Overlap independent tail_h_norm + paired GU_h (35.4 MB) on GPU while CPU runs
    // Pass-1 RDMA AllGather, radix merge, slot-0 selection, and candidate packing.
    const uint32_t snd_rows = bs * (kDspine2Block - 1);
    const uint32_t local_inter = d.tail_gate_proj.rows;
    if (max_count > 1u) {
        uint16_t *hn_slots = e.tmp_bf16;
        ops::dspine2_tail_hoist_norm(e.x_norm, bf(d.tail_h_norm), hn_slots, e.dspine2_tail_rms, bs);
        if (snd_rows <= 16u) {
            if (hm_bf16_gemm_pair_bf16(ctx, hn_slots, d.tail_gu_h,
                                       d.tail_gu_h + size_t(local_inter) * kHidden,
                                       e.dspine2_tail_gh, e.dspine2_tail_uh, snd_rows, local_inter,
                                       local_inter, kHidden) != HM_OK)
                return HM_ENGINE_E_HIP;
        } else {
            if (hm_bf16_gemm_bf16(ctx, hn_slots, d.tail_gu_h, e.dspine2_tail_gh, snd_rows,
                                  local_inter, kHidden) != HM_OK ||
                hm_bf16_gemm_bf16(ctx, hn_slots, d.tail_gu_h + size_t(local_inter) * kHidden,
                                  e.dspine2_tail_uh, snd_rows, local_inter, kHidden) != HM_OK)
                return HM_ENGINE_E_HIP;
        }
    }

    st = dspine2_allgather_topk(e, e.dspine2_cand_ids, e.dspine2_cand_vals, rows, k_cand,
                                e.dspine2_merged_ids, e.dspine2_merged_vals, !greedy, true);
    if (st != HM_ENGINE_OK) return st;

    // Slot 0 selection directly from Pass-1 (tail_protect_slot0 = true).
    // Sampled mode determines per-slot lengths purely from Pass-1 prefix logits before
    // any random draw so target verification shape M(h) is 100% independent of sampled tokens.
    // All 3 ranks adopt Rank 0's stopping decision via inline RDMA agreement so host libm
    // ULP differences can never diverge collective control flow or compacted plans.
    const double min_cum_prob = double(e.dspine2_min_cum_prob);
    uint8_t target_k[kDspine2Slots]{};
    for (uint32_t b = 0; b < bs; ++b) target_k[b] = uint8_t(batch.slots[b].count);
    if (!greedy && min_cum_prob > 0.0) {
        hm_engine_status_t p1_st = dspine2_pass1_prefix_lengths(
            e, batch, e.dspine2_merged_ids.data(), e.dspine2_merged_vals.data(), k_cand,
            min_cum_prob, target_k);
        uint8_t agreed_k[kDspine2Slots]{};
        st = dspine2_agree_error_and_payload(e, p1_st, target_k, kDspine2Slots, agreed_k);
        if (st != HM_ENGINE_OK) return st;
        if (e.fabric.connected) {
            for (uint32_t b = 0; b < bs; ++b) {
                if (agreed_k[b] < 1u || agreed_k[b] > batch.slots[b].count)
                    return HM_ENGINE_E_PROTOCOL;
                target_k[b] = agreed_k[b];
            }
        }
    }

    uint32_t eff_max_count = 0;
    for (uint32_t b = 0; b < bs; ++b) eff_max_count = std::max<uint32_t>(eff_max_count, target_k[b]);

    double cum_prob[kDspine2Slots]{};
    double step_probs[kDspine2Slots]{};
    uint32_t active_mask = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        cum_prob[b] = 1.0;
        step_probs[b] = 1.0;
        if (1u < target_k[b]) active_mask |= (1u << b);
    }

    struct StepAgree {
        uint32_t active_mask;
        uint32_t toks[kDspine2Slots];
    };
    static_assert(sizeof(uint32_t) + sizeof(StepAgree) <= 96u);

    Dspine2PrevToks prev_toks{};
    StepAgree local_agree{};
    hm_engine_status_t sel0_st = HM_ENGINE_OK;
    for (uint32_t b = 0; b < bs; ++b) {
        auto &seq = *e.slot_seq[batch.slots[b].slot];
        seq.pending_q_sparse.clear();
        if (!greedy) seq.pending_q_sparse.resize(target_k[b]);
        const size_t s0_off = size_t(b) * kDspine2Block * k_cand;
        uint32_t tok0 = 0;
        double p0 = 1.0;
        st = dspine2_select_token(e, seq, e.dspine2_merged_ids.data() + s0_off,
                                  e.dspine2_merged_vals.data() + s0_off, k_cand, greedy, step, 0,
                                  greedy ? nullptr : &seq.pending_q_sparse[0], &tok0,
                                  (greedy && min_cum_prob > 0.0) ? &p0 : nullptr);
        if (st != HM_ENGINE_OK) {
            sel0_st = st;
            break;
        }
        local_agree.toks[b] = tok0;
        seq.pending_draft_count = 1;
        seq.pending_q_deterministic = greedy;
        step_probs[b] = p0;
    }
    if (greedy && min_cum_prob > 0.0 && sel0_st == HM_ENGINE_OK)
        dspine2_update_greedy_active(bs, batch, 0u, step_probs, min_cum_prob, cum_prob,
                                     active_mask);
    local_agree.active_mask = active_mask;
    StepAgree agreed = local_agree;
    st = dspine2_agree_error_and_payload(e, sel0_st, &local_agree, sizeof(local_agree), &agreed);
    if (st != HM_ENGINE_OK) return st;
    {
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < bs; ++b)
            if (1u < target_k[b]) allowed |= (1u << b);
        if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
        active_mask = agreed.active_mask;
        for (uint32_t b = 0; b < bs; ++b) {
            if (agreed.toks[b] >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            prev_toks.tok[b] = agreed.toks[b];
            seq.pending_drafts[0] = agreed.toks[b];
        }
    }

    if (eff_max_count <= 1u || !active_mask) {
        if (stream_drained) *stream_drained = (max_count <= 1u) && !e.pipe;
        return HM_ENGINE_OK;
    }

    const size_t tail_id_count = size_t(eff_max_count - 1u) * bs * k_cand;
    if (e.dspine2_step_ids.size() < tail_id_count) e.dspine2_step_ids.resize(tail_id_count);
    if (e.dspine2_step_scores.size() < size_t(bs) * k_cand)
        e.dspine2_step_scores.resize(size_t(bs) * k_cand);
    // Bulk-upload active tail candidate-ID rows once instead of separate H2D transfers.
    for (uint32_t j = 1u; j < eff_max_count; ++j) {
        for (uint32_t b = 0; b < bs; ++b) {
            const size_t src_off = (size_t(b) * kDspine2Block + j) * k_cand;
            const size_t dst_off = (size_t(j - 1u) * bs + b) * k_cand;
            std::memcpy(e.dspine2_step_ids.data() + dst_off, e.dspine2_merged_ids.data() + src_off,
                        k_cand * sizeof(uint32_t));
        }
    }
    if (hipMemcpyAsync(e.dspine2_cand_ids, e.dspine2_step_ids.data(),
                       tail_id_count * sizeof(uint32_t), hipMemcpyHostToDevice, stream) !=
        hipSuccess)
        return HM_ENGINE_E_HIP;
    uint16_t *act_buf = e.tmp_bf16;
    uint16_t *h_corr = act_buf + size_t(bs) * local_inter;

    for (uint32_t j = 1u; j < eff_max_count; ++j) {
        if (!active_mask) break;

        const size_t step_id_off = size_t(j - 1u) * bs * k_cand;

        // 1. Lookup precomputed GU_e[prev_tok] + add hoisted GU_h + unclipped SwiGLU (by-value toks).
        ops::dspine2_tail_step_act(d.tail_gu_e_cache, prev_toks, e.dspine2_tail_gh,
                                   e.dspine2_tail_uh, j - 1u, local_inter, act_buf, bs);

        // 2. Column-sharded tail_down_proj (MALL-cached normal loads) + 1 FP32 AllReduce.
        const uint16_t *down_out = nullptr;
        {
            OutputReduction reduction;
            st = reduction.begin(e, bs * kHidden, true);
            if (st != HM_ENGINE_OK) return st;
            float *local = reduction.dest(e.tmp_f32);
            st = linear_bf16_to_f32_cached(e, act_buf, d.tail_down_proj, bs, local);
            if (st != HM_ENGINE_OK) return st;
            st = reduction.finish(e, local, e.attn_out_x, &down_out);
            if (st != HM_ENGINE_OK) return st;
        }

        // 3. Residual + exact FP32 RMS alignment.
        ops::dspine2_tail_rms_align(e.x_norm, down_out, d.ctrl_tail_scale1, e.dspine2_tail_rms, j,
                                    h_corr, bs);
        if (down_out != e.attn_out_x && (st = record_consumed(e)) != HM_ENGINE_OK) return st;

        // 4. Score locally owned Top-1024 candidates directly into mapped RDMA FP32 buffer
        //    (zero global atomics, zero D2H copies) and select y_j on host.
        F32HostReduction score_red;
        st = score_red.begin(e, bs * k_cand);
        if (st != HM_ENGINE_OK) return st;
        st = ops::dspine2_cand_score_shard(e.w.head, h_corr, e.dspine2_cand_ids + step_id_off, bs,
                                           k_cand, e.w.head_off, e.w.head_rows,
                                           score_red.dest(e.dspine2_cand_vals));
        if (st != HM_ENGINE_OK) return st;
        st = score_red.finish(e, e.dspine2_cand_vals, e.dspine2_step_scores.data());
        if (st != HM_ENGINE_OK) return st;

        const uint32_t ran_mask = active_mask;
        local_agree = {};
        hm_engine_status_t sel_st = HM_ENGINE_OK;
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            uint32_t tok = 0;
            double pj = 1.0;
            st = dspine2_select_token(e, seq, e.dspine2_step_ids.data() + step_id_off + size_t(b) * k_cand,
                                      e.dspine2_step_scores.data() + size_t(b) * k_cand, k_cand,
                                      greedy, step, j, greedy ? nullptr : &seq.pending_q_sparse[j],
                                      &tok, (greedy && min_cum_prob > 0.0) ? &pj : nullptr);
            if (st != HM_ENGINE_OK) {
                sel_st = st;
                break;
            }
            local_agree.toks[b] = tok;
            seq.pending_draft_count = j + 1u;
            seq.pending_q_deterministic = greedy;
            step_probs[b] = pj;
            if (!greedy && j + 1u >= target_k[b]) active_mask &= ~(1u << b);
        }
        if (greedy && sel_st == HM_ENGINE_OK) {
            if (min_cum_prob > 0.0) {
                dspine2_update_greedy_active(bs, batch, j, step_probs, min_cum_prob, cum_prob,
                                             active_mask);
            } else {
                for (uint32_t b = 0; b < bs; ++b)
                    if (j + 1u >= target_k[b]) active_mask &= ~(1u << b);
            }
        }
        local_agree.active_mask = active_mask;
        agreed = local_agree;
        // In sampled mode, rank (j % 3) owns both sampling draft j and verifying row j
        // in cyclic_verify_exchange so the verifier always uses the exact same sparse Q.
        const uint32_t step_owner = greedy ? 0u : (j % HM_RDMA_WORLD_SIZE);
        st = dspine2_agree_error_and_payload(e, sel_st, &local_agree, sizeof(local_agree), &agreed,
                                             step_owner);
        if (st != HM_ENGINE_OK) return st;
        uint32_t allowed = 0;
        for (uint32_t b = 0; b < bs; ++b)
            if ((ran_mask & (1u << b)) && j + 1u < target_k[b]) allowed |= (1u << b);
        if (agreed.active_mask & ~allowed) return HM_ENGINE_E_PROTOCOL;
        for (uint32_t b = 0; b < bs; ++b) {
            if (j >= target_k[b] || !(ran_mask & (1u << b))) continue;
            if (agreed.toks[b] >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            prev_toks.tok[b] = agreed.toks[b];
            seq.pending_drafts[j] = agreed.toks[b];
        }
        active_mask = agreed.active_mask;
    }
    if (stream_drained) *stream_drained = !e.pipe;
    return HM_ENGINE_OK;
}

} // namespace hmrt
