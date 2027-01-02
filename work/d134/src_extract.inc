inline uint64_t dspine2_mix64(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 27; x *= 0x94d049bb133111ebULL; x ^= x >> 31; return x; }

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
