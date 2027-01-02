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
                                          uint32_t *merged_ids, float *merged_vals,
                                          bool ordered = true, bool already_synced = false,
                                          uint32_t max_depth = uint32_t(kDspine2Block)) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
    if (!max_depth || max_depth > uint32_t(kDspine2Block)) return HM_ENGINE_E_INVALID;
    if (!already_synced) {
        auto stream = static_cast<hipStream_t>(e.stream);
        if (hipMemcpyAsync(e.dspine2_pkt_local_pin, dev_ids, n * sizeof(uint32_t),
                           hipMemcpyDeviceToHost, stream) != hipSuccess ||
            hipMemcpyAsync(e.dspine2_pkt_local_pin + n * sizeof(uint32_t), dev_vals,
                           n * sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e, uint32_t(n)))
            return HM_ENGINE_E_HIP;
    }
    if (e.dspine2_pkt_all.size() < per_rank_bytes * 3u)
        e.dspine2_pkt_all.resize(per_rank_bytes * 3u);
    auto st = allgather_equal_bytes(e, e.dspine2_pkt_local_pin, per_rank_bytes,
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
    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered, max_depth);
    return HM_ENGINE_OK;
}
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

double dspine2_stream_min_cum_prob(double base_min_cum_prob, uint32_t active_streams) {
    if (!(base_min_cum_prob > 0.0) || !std::isfinite(base_min_cum_prob)) return 0.0;
    const double clamped_base = std::min(base_min_cum_prob, 1.0);
    if (active_streams <= 1u) return clamped_base;
    // Calibrated intra-sequence MoE persistence (U_seq(8) = 25.00 on 384 experts, top-6)
    // and shared/expert byte ratio for DeepSeek (384 experts, top-6).
    constexpr double kAlphaIntra = 0.5303;
    constexpr double kSharedExpertsEq = 14505089344.0 / (double(kLayers) * 18800640.0);
    constexpr double kStepP = (double(kTopK) * (1.0 - kAlphaIntra)) / double(kExperts);
    auto u_batch = [](uint32_t s, double m) {
        const double u_seq =
            double(kExperts) - (double(kExperts) - double(kTopK)) * std::pow(1.0 - kStepP, m - 1.0);
        return double(kExperts) * (1.0 - std::pow(1.0 - u_seq / double(kExperts), double(s)));
    };
    auto theta = [&](uint32_t s) {
        const double u1 = u_batch(s, 4.0);
        const double u2 = u_batch(s, 5.0);
        return (u2 - u1) / (kSharedExpertsEq + u2);
    };
    // Saturate monotonically past peak marginal expert cost so larger batches never
    // loosen stopping relative to smaller batches (compute/KV still grows with M).
    const double t1 = theta(1u);
    double best = t1;
    const uint32_t lim = std::min<uint32_t>(active_streams, kDspine2Slots);
    for (uint32_t s = 2u; s <= lim; ++s) best = std::max(best, theta(s));
    return std::min(1.0, clamped_base * (best / t1));
}

hm_engine_status_t dspine2_hybrid_suffix_extend(Engine &e, const Dspine2Batch &batch, bool greedy,
                                                const Dspine2HybridBudget *budget) {
    if (!e.suffix_limit) return HM_ENGINE_OK;
    if (!batch.size || batch.size > kDspine2Slots) return HM_ENGINE_E_INVALID;
    const uint32_t bs = batch.size;
    uint32_t cur_rows = 0;
    for (uint32_t b = 0; b < bs; ++b) {
        const auto &seq = *e.slot_seq[batch.slots[b].slot];
        if (!seq.pending_draft_count || seq.pending_draft_count > batch.slots[b].count ||
            batch.slots[b].count > kDspine2Block)
            return HM_ENGINE_E_PROTOCOL;
        cur_rows += 1u + seq.pending_draft_count;
    }
    const uint32_t local_room =
        cur_rows < kDspine2HybridMaxRows ? kDspine2HybridMaxRows - cur_rows : 0u;
    uint32_t shared_room = local_room;
    if (budget) shared_room = std::min({shared_room, budget->hybrid_room, budget->global_room});
    const uint32_t min_match = greedy ? std::max<uint32_t>(4u, e.suffix_min)
                                      : std::max<uint32_t>(6u, e.suffix_min);

    struct HybridAgree {
        uint32_t status;
        uint8_t ext_lens[kDspine2Slots];
        uint64_t digest;
    };
    static_assert(sizeof(HybridAgree) <= HM_RDMA_INLINE_MAX_BYTES);
    static_assert(kDspine2Block <= kDspine2HybridMaxDrafts);

    uint32_t ext_toks[kDspine2Slots][kDspine2HybridMaxDrafts]{};
    struct WipeGuard {
        uint32_t (*toks)[kDspine2HybridMaxDrafts];
        size_t bytes;
        ~WipeGuard() { explicit_bzero(toks, bytes); }
    } wipe{ext_toks, sizeof(ext_toks)};

    HybridAgree local{};
    std::memset(&local, 0, sizeof(local));
    local.status = uint32_t(HM_ENGINE_OK);
    local.digest = 14695981039346656037ULL;
    auto fnv_u32 = [&](uint32_t v) {
        local.digest ^= uint64_t(v);
        local.digest *= 1099511628211ULL;
    };
    for (uint32_t b = 0; b < bs; ++b) {
        const auto &seq = *e.slot_seq[batch.slots[b].slot];
        const uint32_t k_ds = seq.pending_draft_count;
        uint32_t max_rem = seq.processed < uint32_t(HM_CONTEXT_MAX) - 1u
                               ? uint32_t(HM_CONTEXT_MAX) - seq.processed - 1u
                               : 0u;
        if (seq.sp.max_tokens) {
            if (seq.emitted >= seq.sp.max_tokens) max_rem = 0u;
            else max_rem = std::min(max_rem, seq.sp.max_tokens - seq.emitted - 1u);
        }
        const uint32_t seq_room = max_rem > k_ds ? max_rem - k_ds : 0u;
        const uint32_t caller_room =
            (budget && budget->has_slot_max_drafts)
                ? (budget->slot_max_drafts[b] > k_ds ? budget->slot_max_drafts[b] - k_ds : 0u)
                : seq_room;
        const uint32_t max_ext = (e.adaptive && seq.backed_off())
                                     ? 0u
                                     : std::min({e.suffix_limit, seq_room, caller_room, shared_room,
                                                 kDspine2HybridMaxDrafts - k_ds});
        uint32_t k_ext = 0;
        if (max_ext) {
            k_ext = ngram_draft_extended(seq.history, batch.slots[b].anchor, seq.pending_drafts,
                                         k_ds, ext_toks[b], max_ext, min_match);
            if (k_ext > max_ext) {
                local.status = uint32_t(HM_ENGINE_E_PROTOCOL);
                break;
            }
            shared_room -= k_ext;
        }
        local.ext_lens[b] = uint8_t(k_ext);
        fnv_u32(b);
        fnv_u32(k_ext);
        for (uint32_t m = 0; m < k_ext; ++m) fnv_u32(ext_toks[b][m]);
    }

    if (e.fabric.connected) {
        hm_rdma_inline_exchange_t ex{};
        ex.length = uint32_t(sizeof(local));
        std::memcpy(ex.local, &local, sizeof(local));
        auto st = exchange_inline(e, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        uint32_t codes[3] = {local.status, 0u, 0u};
        bool mismatch = false;
        for (int p = 0; p < 2; ++p) {
            HybridAgree peer{};
            std::memcpy(&peer, ex.peer[p], sizeof(peer));
            codes[p + 1] = peer.status;
            if (local.status == uint32_t(HM_ENGINE_OK) && peer.status == uint32_t(HM_ENGINE_OK) &&
                (std::memcmp(peer.ext_lens, local.ext_lens, sizeof(local.ext_lens)) != 0 ||
                 peer.digest != local.digest))
                mismatch = true;
        }
        std::sort(codes, codes + 3);
        for (uint32_t c : codes)
            if (c != uint32_t(HM_ENGINE_OK)) return hm_engine_status_t(c);
        if (mismatch) return HM_ENGINE_E_PROTOCOL;
    } else if (local.status != uint32_t(HM_ENGINE_OK)) {
        return hm_engine_status_t(local.status);
    }

    for (uint32_t b = 0; b < bs; ++b) {
        const uint32_t k_ext = local.ext_lens[b];
        if (!k_ext) continue;
        auto &seq = *e.slot_seq[batch.slots[b].slot];
        const uint32_t k_ds = seq.pending_draft_count;
        if (!greedy) {
            seq.pending_q_sparse.resize(k_ds + k_ext);
            for (uint32_t m = 0; m < k_ext; ++m) {
                auto &sq = seq.pending_q_sparse[k_ds + m];
                sq.count = 1u;
                sq.ids[0] = ext_toks[b][m];
                sq.probs[0] = 1.0;
            }
        }
        for (uint32_t m = 0; m < k_ext; ++m) seq.pending_drafts[k_ds + m] = ext_toks[b][m];
        seq.pending_draft_count = k_ds + k_ext;
    }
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

// Return the first row that needs generic filtering, or rows if all were merged.
static inline bool dspine2_merge_entry_exceptional(uint32_t id, uint32_t raw) {
    const uint32_t exp = raw & 0x7f800000u;
    const uint32_t mant = raw & 0x007fffffu;
    return ((id >> 31) | uint32_t(exp == 0x7f800000u) | uint32_t(exp == 0u && mant != 0u)) != 0u;
}

static inline bool dspine2_merge_row_ends_exceptional(const uint32_t *rank_ids,
                                                      const float *rank_vals, uint32_t rows,
                                                      uint32_t k_per_rank, uint32_t r) {
    const size_t stride = size_t(rows) * k_per_rank;
    const uint32_t *ids = rank_ids + size_t(r) * k_per_rank;
    const float *vals = rank_vals + size_t(r) * k_per_rank;
    uint32_t raw = 0;
    std::memcpy(&raw, &vals[0], sizeof(raw));
    if (dspine2_merge_entry_exceptional(ids[0], raw)) return true;
    const uint32_t *ids_last =
        rank_ids + 2u * stride + size_t(r) * k_per_rank + (k_per_rank - 1u);
    const float *vals_last =
        rank_vals + 2u * stride + size_t(r) * k_per_rank + (k_per_rank - 1u);
    std::memcpy(&raw, &vals_last[0], sizeof(raw));
    return dspine2_merge_entry_exceptional(ids_last[0], raw);
}

static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start,
                                                  uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    constexpr size_t cap = kDspine2Pass1TopK;
    const size_t n_valid = 3u * size_t(k_per_rank);
    if (k_per_rank > cap || k_out > cap || k_out >= n_valid) return start;
    const size_t stride = size_t(rows) * k_per_rank;
    const size_t keep = k_out;
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    // K: 3*cap inputs, KEEP: cap winners, BND: up to 3*cap boundary keys.
    // Bounded call-scoped selection scratch; wipe the full region on every exit
    // including early exceptional returns and unwind. No persistent selection keys.
    uint64_t scratch[7u * cap];
    struct WipeGuard {
        uint64_t *keys;
        size_t bytes;
        ~WipeGuard() { explicit_bzero(keys, bytes); }
    } wipe{scratch, sizeof(scratch)};
    uint64_t *const K = scratch;
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    constexpr uint32_t kChunk = 32u;
    for (uint32_t r0 = start - start % block; r0 < rows; r0 += block) {
        const uint32_t r_begin = std::max(r0, start);
        const uint32_t r_stop = r0 + std::min<uint32_t>(depth, rows - r0);
        for (uint32_t r = r_begin; r < r_stop; ++r) {
        // Reject first/last exceptional entries before touching the chunked key loop.
        if (dspine2_merge_row_ends_exceptional(rank_ids, rank_vals, rows, k_per_rank, r))
            return r;
        bool exceptional = false;
        for (unsigned rank = 0; rank < 3u && !exceptional; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i0 = 0; i0 < k_per_rank && !exceptional; i0 += kChunk) {
                const uint32_t iend = std::min(i0 + kChunk, k_per_rank);
                uint32_t exc = 0u;
                for (uint32_t i = i0; i < iend; ++i) {
                    uint32_t raw = 0;
                    std::memcpy(&raw, &vals[i], sizeof(raw));
                    const uint32_t id = ids[i];
                    const uint32_t exp = raw & 0x7f800000u;
                    const uint32_t mant = raw & 0x007fffffu;
                    exc |= (id >> 31) | uint32_t(exp == 0x7f800000u) |
                           uint32_t(exp == 0u && mant != 0u);
                    const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                    const uint32_t desc =
                        (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                    K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
                }
                if (exc) exceptional = true;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
        // Finite subnormals also take the generic path so the actual isfinite slow path
        // sets (or preserves) the host denormal-operand status identically on each toolchain.
        if (exceptional) return r;

        std::memset(hist, 0, sizeof(hist));
        for (size_t i = 0; i < n_valid; ++i) ++hist[K[i] >> 53];
        size_t acc = 0;
        uint32_t cut_b = 0;
        for (; cut_b < 2048u; ++cut_b) {
            if (acc + hist[cut_b] >= keep) break;
            acc += hist[cut_b];
        }
        if (cut_b >= 2048u) return r; // unreachable: sum(hist) == n_valid > keep
        const uint32_t m = hist[cut_b];
        const size_t need_bnd = keep - acc;
        if (m == 0u || need_bnd == 0u) return r; // unreachable: both are >= 1 here

        size_t kc = 0, bc = 0;
        for (size_t i = 0; i < n_valid; ++i) {
            const uint64_t k = K[i];
            const uint32_t b = uint32_t(k >> 53);
            KEEP[kc] = k;
            kc += (b < cut_b);
            BND[bc] = k;
            bc += (b == cut_b);
        }

        if (need_bnd < m) {
            // K is dead after the split pass, so it doubles as the selection scratch.
            // Selecting in place on BND would reorder it, and the append below must see
            // the boundary keys in input order.
            std::memcpy(K, BND, size_t(m) * sizeof(uint64_t));
            uint32_t n = m;
            size_t rank_need = need_bnd - 1u;
            for (unsigned lvl = 0; lvl < 5u && n > kNarrowFloor; ++lvl) {
                const unsigned sh = kNarrowShift[lvl];
                const uint32_t buckets = 1u << kNarrowBits[lvl];
                const uint64_t mask = buckets - 1u;
                std::memset(hist, 0, buckets * sizeof(uint32_t));
                for (uint32_t i = 0; i < n; ++i) ++hist[(K[i] >> sh) & mask];
                size_t below = 0;
                uint32_t d = 0;
                for (; d < buckets; ++d) {
                    if (below + hist[d] > rank_need) break;
                    below += hist[d];
                }
                if (d >= buckets) return r; // unreachable: sum(hist) == n > rank_need
                const uint32_t kept = hist[d];
                if (kept == n) break; // this digit splits nothing: stop and select directly
                rank_need -= below;
                {
                    // In-place forward compaction: w never overtakes the read index.
                    size_t w = 0;
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint64_t k = K[i];
                        K[w] = k;
                        w += (((k >> sh) & mask) == d);
                    }
                    n = kept;
                }
            }
            if (n > 1u) std::nth_element(K, K + rank_need, K + n);
            const uint64_t thresh = K[rank_need] & ~1ULL;
            size_t w = acc;
            for (uint32_t i = 0; i < m; ++i) {
                const uint64_t k = BND[i];
                KEEP[w] = k;
                w += ((k & ~1ULL) < thresh);
            }
            for (uint32_t i = 0; i < m && w < keep; ++i) {
                const uint64_t k = BND[i];
                KEEP[w] = k;
                w += ((k & ~1ULL) == thresh);
            }
        } else {
            std::memcpy(KEEP + acc, BND, size_t(m) * sizeof(uint64_t));
        }

        for (size_t i = 0; i < keep; ++i) {
            uint32_t id = 0;
            float v = 0.f;
            unpack_key(KEEP[i], id, v);
            out_ids[size_t(r) * k_out + i] = id;
            out_vals[size_t(r) * k_out + i] = v;
        }
        }
    }
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered, uint32_t max_depth) {
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    if (depth == 0u) return;
    uint32_t zero_progress_attempts = 0u;
    bool fast_disabled = false;
    uint32_t first = 0u;
    if (!ordered && k_out > 64u && rows != 0u && k_per_rank != 0u &&
        !dspine2_merge_row_ends_exceptional(rank_ids, rank_vals, rows, k_per_rank, 0u)) {
        first = dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                   out_ids, out_vals, 0u, max_depth);
        if (first == 0u) {
            if (++zero_progress_attempts >= 8u) fast_disabled = true;
        } else {
            zero_progress_attempts = 0u;
        }
    }
    if (first == rows) return;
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
    // Keep V's thread-local scratch ownership/capacity reuse, but track and wipe
    // every written key slot on normal return and unwind so none persist. A row can be
    // shorter than an earlier one, so at exit a high-water mark sits above the logical
    // size: grow each buffer back to its mark first, exactly as scrub_host_vec does, so the
    // wipe only ever touches live, initialized slots. Capacity never shrinks, so these
    // resizes cannot reallocate and cannot throw while unwinding. Bytes beyond the
    // high-water marks were never written by this or prior wiped calls.
    struct TlsWipeGuard {
        std::vector<uint64_t> &keys;
        std::vector<uint64_t> &keep_buf;
        std::vector<uint64_t> &tmp_buf;
        std::vector<uint64_t> &bnd_buf;
        size_t keys_used = 0, keep_used = 0, tmp_used = 0, bnd_used = 0;
        void note() {
            keys_used = std::max(keys_used, keys.size());
            keep_used = std::max(keep_used, keep_buf.size());
            tmp_used = std::max(tmp_used, tmp_buf.size());
            bnd_used = std::max(bnd_used, bnd_buf.size());
        }
        ~TlsWipeGuard() {
            note();
            keys.resize(keys_used);
            keep_buf.resize(keep_used);
            tmp_buf.resize(tmp_used);
            bnd_buf.resize(bnd_used);
            if (keys_used) explicit_bzero(keys.data(), keys_used * sizeof(uint64_t));
            if (keep_used) explicit_bzero(keep_buf.data(), keep_used * sizeof(uint64_t));
            if (tmp_used) explicit_bzero(tmp_buf.data(), tmp_used * sizeof(uint64_t));
            if (bnd_used) explicit_bzero(bnd_buf.data(), bnd_used * sizeof(uint64_t));
            keys.clear();
            keep_buf.clear();
            tmp_buf.clear();
            bnd_buf.clear();
        }
    } tls_wipe{keys, keep_buf, tmp_buf, bnd_buf};
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows;) {
        tls_wipe.note();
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
            struct FbWipeGuard {
                std::vector<Entry> &entries;
                ~FbWipeGuard() {
                    if (!entries.empty())
                        explicit_bzero(entries.data(), entries.size() * sizeof(Entry));
                }
            } fb_wipe{fb};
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
        } else {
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
        uint32_t nr = r + 1u;
        if (nr < rows) {
            const uint32_t r0 = nr - nr % block;
            const uint32_t stop = r0 + std::min<uint32_t>(depth, rows - r0);
            if (nr >= stop) {
                nr = r0 + block;
                if (nr >= rows) nr = rows;
            }
        }
        if (nr < rows && !ordered && k_out > 64u && !fast_disabled && k_per_rank != 0u &&
            !dspine2_merge_row_ends_exceptional(rank_ids, rank_vals, rows, k_per_rank, nr)) {
            const uint32_t next = dspine2_merge_topk_unordered_fast(
                rank_ids, rank_vals, rows, k_per_rank, k_out, out_ids, out_vals, nr, max_depth);
            if (next == nr) {
                if (++zero_progress_attempts >= 8u) fast_disabled = true;
            } else {
                zero_progress_attempts = 0u;
            }
            nr = next;
        }
        r = nr;
    }
}

