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

