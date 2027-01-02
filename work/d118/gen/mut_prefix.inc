hm_engine_status_t mut_prefix_to_8(Engine &e, const Dspine2Batch &batch,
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
        for (uint32_t j = 0; j < kDspine2Block; ++j) {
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
