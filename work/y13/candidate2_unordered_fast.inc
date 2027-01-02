// ---- y13 candidate 2: same output contract, key build split from the histogram ----
// Pass 1 stores keys at fixed input positions (no data-dependent store address) so the
// compiler can vectorize it; the histogram becomes its own tight scatter-increment pass.
static bool dspine2_merge_topk_unordered_fast2(const uint32_t *rank_ids, const float *rank_vals,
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
            // Rare: some entries are sentinels or non-finite. Re-read the inputs and
            // compact, so every later pass can assume K[0..n_valid) is dense.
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
            std::memcpy(K, BND, size_t(m) * sizeof(uint64_t));
            std::nth_element(K, K + (need_bnd - 1u), K + m);
            const uint64_t thresh = K[need_bnd - 1u] & ~1ULL;
            size_t w = acc;
            for (uint32_t i = 0; i < m; ++i)
                if ((BND[i] & ~1ULL) < thresh) KEEP[w++] = BND[i];
            for (uint32_t i = 0; i < m && w < keep; ++i)
                if ((BND[i] & ~1ULL) == thresh) KEEP[w++] = BND[i];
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
