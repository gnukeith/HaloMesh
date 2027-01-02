// generated from pinned y16; do not edit
namespace base_ref {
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


}
namespace cand {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_thresh_nomask {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
            const uint64_t thresh = K[rank_need];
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_keep_off1 {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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

        size_t kc = 1, bc = 0;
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_no_highid {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_narrow_shift {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {41u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_compact_le {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
                        w += (((k >> sh) & mask) <= d ? 1u : 0u);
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_narrow_rank {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
                rank_need -= 0;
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_boundary_rev {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
            for (uint32_t i = m; i > 0 && w < keep; --i) {
                const uint64_t k = BND[i - 1];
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
namespace mut_nth_off {
// Return the first row that needs generic filtering, or rows if all were merged.
static uint32_t dspine2_merge_topk_unordered_fast(const uint32_t *rank_ids, const float *rank_vals,
                                                  uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                                  uint32_t *out_ids, float *out_vals, uint32_t start) {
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

    thread_local std::vector<uint64_t> scratch(7u * cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + 3u * cap;
    uint64_t *const BND = KEEP + cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = start; r < rows; ++r) {
        uint32_t exceptional = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                exceptional |= (id >> 31) | uint32_t((raw & 0x7f800000u) == 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
            }
        }
        // Preserve the compiler's isfinite exception behavior and sentinel short circuit.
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
            size_t rank_need = need_bnd;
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
    return rows;
}

void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered) {
    auto merge_run = [&](uint32_t start) {
        if (ordered || k_out <= 64u || start == rows) return start;
        return dspine2_merge_topk_unordered_fast(rank_ids, rank_vals, rows, k_per_rank, k_out,
                                                  out_ids, out_vals, start);
    };
    const uint32_t first = merge_run(0);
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
    const size_t max_in = 3u * size_t(k_per_rank);
    if (keys.capacity() < max_in) keys.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));
    if (keep_buf.capacity() < k_out) keep_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (tmp_buf.capacity() < k_out) tmp_buf.reserve(std::max<size_t>(k_out, kDspine2Pass1TopK));
    if (bnd_buf.capacity() < max_in) bnd_buf.reserve(std::max<size_t>(max_in, 3u * kDspine2Pass1TopK));

    size_t hist[2048]; // Generic callers can supply more than UINT32_MAX keys across ranks.
    for (uint32_t r = first; r < rows; r = merge_run(r + 1)) {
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
