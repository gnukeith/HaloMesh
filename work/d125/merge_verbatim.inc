void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered, uint32_t max_depth) {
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
    // Rows are laid out [sequence][depth] with kDspine2Block depths per sequence. Pass-1
    // consumers read only depths below max_depth, so whole dead rows are skipped here;
    // the per-block bound keeps the depth test out of the per-row path.
    const uint32_t block = uint32_t(kDspine2Block);
    const uint32_t depth = max_depth < block ? max_depth : block;
    for (uint32_t r0 = 0; r0 < rows; r0 += block) {
        const uint32_t r_stop = r0 + std::min<uint32_t>(depth, rows - r0);
        for (uint32_t r = r0; r < r_stop; ++r) {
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
}
