// ---- y13 candidate 5: candidate 4 plus a varying-bit prefilter ----
// One OR/AND reduction over the bucket says which key bits actually vary, so digit
// windows that cannot split the bucket are skipped instead of histogrammed.
// The narrowing stops at the first digit that fails to split the bucket (all-ties data),
// which keeps the cheap std::nth_element path there, and it only starts above 256 keys.
// Same exact output sequence as the pinned function. Differences from candidate 2:
//   * the boundary-bucket selection uses an in-place 11-bit radix narrowing instead of
//     std::nth_element over the whole bucket, because quickselect's partition loops
//     mispredict on real (non-repeating) data;
//   * the "<" append is branch-free.
static bool dspine2_merge_topk_unordered_fast5(const uint32_t *rank_ids, const float *rank_vals,
                                               uint32_t rows, uint32_t k_per_rank, uint32_t k_out,
                                               uint32_t *out_ids, float *out_vals) {
    const size_t stride = size_t(rows) * k_per_rank;
    const size_t max_in = 3u * size_t(k_per_rank);
    auto unpack_key = [](uint64_t key, uint32_t &id, float &val) {
        id = uint32_t((key >> 1) & 0x7fffffffu);
        const uint32_t desc = uint32_t(key >> 32);
        const uint32_t asc = ~desc;
        const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
        const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
        std::memcpy(&val, &raw, sizeof(val));
    };

    thread_local std::vector<uint64_t> scratch;
    const size_t keep_cap = std::max<size_t>(k_out, kDspine2Pass1TopK);
    const size_t in_cap = std::max<size_t>(max_in, 3u * kDspine2Pass1TopK);
    if (scratch.size() < in_cap + keep_cap + in_cap) scratch.resize(in_cap + keep_cap + in_cap);
    uint64_t *const K = scratch.data();
    uint64_t *const KEEP = K + in_cap;
    uint64_t *const BND = KEEP + keep_cap;

    // Remaining key bits below the level-1 bucket: 4 x 11 bits then 9 bits (53 total).
    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};
    static constexpr unsigned kNarrowBits[5] = {11u, 11u, 11u, 11u, 9u};
    static constexpr uint32_t kNarrowFloor = 256u; // below this, nth_element is cheap enough

    uint32_t hist[2048];
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t cnt = 0u;
        uint32_t high = 0u;
        for (unsigned rank = 0; rank < 3u; ++rank) {
            const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
            const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
            const size_t base = size_t(rank) * k_per_rank;
            for (uint32_t i = 0; i < k_per_rank; ++i) {
                uint32_t raw = 0;
                std::memcpy(&raw, &vals[i], sizeof(raw));
                const uint32_t id = ids[i];
                const uint32_t valid =
                    (id != UINT32_MAX) & ((raw & 0x7f800000u) != 0x7f800000u);
                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                const uint32_t desc =
                    (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
                cnt += valid;
                high |= valid & (id >> 31);
            }
        }
        if (high) {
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
                    if (ids[i] != UINT32_MAX && std::isfinite(vals[i]))
                        fb.push_back({vals[i], ids[i]});
            }
            auto cmp = [](const Entry &a, const Entry &b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            };
            const size_t keep = std::min<size_t>(k_out, fb.size());
            if (keep < fb.size()) std::nth_element(fb.begin(), fb.begin() + keep, fb.end(), cmp);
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
        if (cnt != 3u * k_per_rank) {
            uint32_t w = 0u;
            for (unsigned rank = 0; rank < 3u; ++rank) {
                const uint32_t *ids = rank_ids + size_t(rank) * stride + size_t(r) * k_per_rank;
                const float *vals = rank_vals + size_t(rank) * stride + size_t(r) * k_per_rank;
                for (uint32_t i = 0; i < k_per_rank; ++i) {
                    uint32_t raw = 0;
                    std::memcpy(&raw, &vals[i], sizeof(raw));
                    const uint32_t id = ids[i];
                    const uint32_t valid =
                        (id != UINT32_MAX) & ((raw & 0x7f800000u) != 0x7f800000u);
                    const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                    const uint32_t desc =
                        (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                    K[w] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
                    w += valid;
                }
            }
            cnt = w;
        }

        const size_t n_valid = cnt;
        const size_t keep = std::min<size_t>(k_out, n_valid);
        if (keep == n_valid) {
            for (size_t i = 0; i < keep; ++i) {
                uint32_t id = 0;
                float v = 0.f;
                unpack_key(K[i], id, v);
                out_ids[size_t(r) * k_out + i] = id;
                out_vals[size_t(r) * k_out + i] = v;
            }
            for (size_t i = keep; i < k_out; ++i) {
                out_ids[size_t(r) * k_out + i] = UINT32_MAX;
                out_vals[size_t(r) * k_out + i] = -INFINITY;
            }
            continue;
        }

        std::memset(hist, 0, sizeof(hist));
        for (size_t i = 0; i < n_valid; ++i) ++hist[K[i] >> 53];
        size_t acc = 0;
        uint32_t cut_b = 0;
        for (; cut_b < 2048u; ++cut_b) {
            if (acc + hist[cut_b] >= keep) break;
            acc += hist[cut_b];
        }
        if (cut_b >= 2048u) return false; // unreachable: sum(hist) == n_valid > keep
        const uint32_t m = hist[cut_b];
        const size_t need_bnd = keep - acc;
        if (m == 0u || need_bnd == 0u) return false; // unreachable: both are >= 1 here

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
            uint64_t vary = 0u;
            if (n > kNarrowFloor) {
                uint64_t orv = 0u, andv = ~uint64_t(0);
                for (uint32_t i = 0; i < n; ++i) {
                    orv |= K[i];
                    andv &= K[i];
                }
                vary = orv ^ andv;
            }
            for (unsigned lvl = 0; lvl < 5u && n > kNarrowFloor; ++lvl) {
                const unsigned sh = kNarrowShift[lvl];
                const uint32_t buckets = 1u << kNarrowBits[lvl];
                const uint64_t mask = buckets - 1u;
                if ((vary & (mask << sh)) == 0u) continue; // constant digit: cannot split
                std::memset(hist, 0, buckets * sizeof(uint32_t));
                for (uint32_t i = 0; i < n; ++i) ++hist[(K[i] >> sh) & mask];
                size_t below = 0;
                uint32_t d = 0;
                for (; d < buckets; ++d) {
                    if (below + hist[d] > rank_need) break;
                    below += hist[d];
                }
                if (d >= buckets) return false; // unreachable: sum(hist) == n > rank_need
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
        for (size_t i = keep; i < k_out; ++i) {
            out_ids[size_t(r) * k_out + i] = UINT32_MAX;
            out_vals[size_t(r) * k_out + i] = -INFINITY;
        }
    }
    return true;
}
