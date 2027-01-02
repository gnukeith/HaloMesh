// auto-extracted exact text from pinned y10 candidate/base dspine2.cpp
uint64_t dspine2_mix64(uint64_t x) {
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
                                          uint32_t out_row_period = 0u,
                                          uint32_t out_row_gap = 0u) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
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
                       merged_ids, merged_vals, ordered, out_row_period, out_row_gap);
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
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered, uint32_t out_row_period, uint32_t out_row_gap) {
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
        // Rows may arrive packed `out_row_period` per group while every consumer still
        // indexes the original layout: spread each group by `out_row_gap` rows.
        const size_t out_base =
            (out_row_period ? size_t(r) + size_t(r / out_row_period) * out_row_gap : size_t(r)) *
            k_out;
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
                out_ids[out_base + i] = fb[i].id;
                out_vals[out_base + i] = fb[i].val;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[out_base + i] = UINT32_MAX;
                out_vals[out_base + i] = -INFINITY;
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
            out_ids[out_base + i] = id;
            out_vals[out_base + i] = v;
        }
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[out_base + i] = UINT32_MAX;
            out_vals[out_base + i] = -INFINITY;
        }
    }
}
void ref_dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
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
hm_engine_status_t ref_dspine2_allgather_topk(Engine &e, const uint32_t *dev_ids,
                                          const float *dev_vals, uint32_t rows, uint32_t k,
                                          uint32_t *merged_ids, float *merged_vals,
                                          bool ordered = true, bool already_synced = false) {
    const size_t n = size_t(rows) * k;
    const size_t per_rank_bytes = n * (sizeof(uint32_t) + sizeof(float));
    if (n > kDspine2MaxP1 || !e.dspine2_pkt_local_pin || !merged_ids || !merged_vals)
        return HM_ENGINE_E_CAPACITY;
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
    ref_dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered);
    return HM_ENGINE_OK;
}
struct StageInfo { bool live_trim; uint32_t live_rows; size_t live_n; bool ok; };
static int stage_cand_exact(Engine &e, uint32_t bs, uint32_t max_count,
                          uint32_t rows, uint32_t k_cand, StageInfo &out) {
    const size_t p1_n = size_t(rows) * k_cand;
    auto stream = static_cast<hipStream_t>(nullptr);
    const bool live_trim = max_count && max_count < kDspine2Block;
    const uint32_t live_rows = live_trim ? bs * max_count : rows;
    const size_t live_n = size_t(live_rows) * k_cand;
    const size_t trim_row_bytes = size_t(max_count) * k_cand * sizeof(uint32_t);
    const size_t full_row_bytes = size_t(kDspine2Block) * k_cand * sizeof(uint32_t);
    static_assert(sizeof(float) == sizeof(uint32_t));
    {
        bool staged_ok = false;
        if (live_trim) {
            staged_ok =
                hipMemcpy2DAsync(e.dspine2_pkt_local_pin, trim_row_bytes, e.dspine2_cand_ids,
                                 full_row_bytes, trim_row_bytes, bs, hipMemcpyDeviceToHost,
                                 stream) == hipSuccess &&
                hipMemcpy2DAsync(e.dspine2_pkt_local_pin + live_n * sizeof(uint32_t),
                                 trim_row_bytes, e.dspine2_cand_vals, full_row_bytes,
                                 trim_row_bytes, bs, hipMemcpyDeviceToHost,
                                 stream) == hipSuccess;
        } else {
            staged_ok =
                hipMemcpyAsync(e.dspine2_pkt_local_pin, e.dspine2_cand_ids,
                               live_n * sizeof(uint32_t), hipMemcpyDeviceToHost,
                               stream) == hipSuccess &&
                hipMemcpyAsync(e.dspine2_pkt_local_pin + live_n * sizeof(uint32_t),
                               e.dspine2_cand_vals, live_n * sizeof(float),
                               hipMemcpyDeviceToHost, stream) == hipSuccess;
        }
        // Unchanged producer-sync policy: same call, same element count as before.
        if (!staged_ok || !sync_producer(e, uint32_t(p1_n))) return HM_ENGINE_E_HIP;
    }
    out = {live_trim, live_rows, live_n, true};
    return HM_ENGINE_OK;
}

struct TailPackOut { std::array<uint32_t, kDspine2Block> off{}, cnt{}; std::array<bool, kDspine2Block> invalid{}; uint32_t total = 0; };
static TailPackOut pack_tail_exact(Engine &e, uint32_t bs, uint32_t eff_max_count,
                                  const uint8_t *target_k, bool compact_cand) {
    const uint32_t k_cand = kDspine2Pass1TopK;
    std::array<uint32_t, kDspine2Block> step_compact_off{}, step_compact_cnt{};
    std::array<bool, kDspine2Block> step_has_invalid{};
    uint32_t compact_total = 0;
    for (uint32_t j = 1u; j < eff_max_count; ++j) {
        step_compact_off[j - 1u] = compact_total;
        for (uint32_t b = 0; b < bs; ++b) {
            const size_t src_off = (size_t(b) * kDspine2Block + j) * k_cand;
            const size_t dst_off = (size_t(j - 1u) * bs + b) * k_cand;
            const uint32_t *ids = e.dspine2_merged_ids_pin + src_off;
            std::memcpy(e.dspine2_step_ids_pin + dst_off, ids, k_cand * sizeof(uint32_t));
            if (compact_cand && j < target_k[b]) {
                for (uint32_t c = 0; c < k_cand; ++c) {
                    const uint32_t gid = ids[c];
                    if (gid >= uint32_t(kVocab)) {
                        step_has_invalid[j - 1u] = true;
                    } else if (gid >= e.w.head_off && gid < e.w.head_off + e.w.head_rows) {
                        e.dspine2_compact_ids_pin[compact_total++] =
                            (gid - e.w.head_off) | (c << 16) | (b << 26);
                    }
                }
            }
        }
        step_compact_cnt[j - 1u] = compact_total - step_compact_off[j - 1u];
    }
    return {step_compact_off, step_compact_cnt, step_has_invalid, compact_total};
}
