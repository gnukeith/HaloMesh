static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
uint32_t ngram_draft_extended(const TokenHistory &h, uint32_t anchor, const uint32_t *drafts,
                              uint32_t k_ds, uint32_t *out_ext, uint32_t max_ext, uint32_t minimum) {
    if (!max_ext || !k_ds || k_ds > kDspine2Block || !drafts || !out_ext ||
        h.previous.empty() || h.latest.empty() || h.end <= h.begin || h.end - h.begin < 5u)
        return 0;
    const uint32_t min_probe = std::max<uint32_t>(4u, minimum);
    const bool has_anchor = (h.at(h.end - 1u) == anchor);
    uint32_t ext[1u + kDspine2Block];
    uint32_t ext_len = 0;
    if (!has_anchor) {
        if (anchor >= uint32_t(kVocab)) return 0;
        ext[ext_len++] = anchor;
    }
    for (uint32_t i = 0; i < k_ds; ++i) {
        if (drafts[i] >= uint32_t(kVocab)) return 0;
        ext[ext_len++] = drafts[i];
    }
    auto v_at = [&](uint32_t pos) -> uint32_t {
        return pos < h.end ? h.at(pos) : ext[pos - h.end];
    };
    const uint32_t v_end = h.end + ext_len;
    const uint32_t first = std::max(h.begin, h.end > h.capacity ? h.end - h.capacity : 0u);
    if (v_end - first < min_probe) return 0;

    uint32_t best_eff = 0, best_cont = 0, best_avail = 0;
    constexpr uint64_t p_mul = 131071ULL;
    // Probe from the end of the DSpine2 block backward. Mid-block hits extend
    // only when history agrees verbatim with the remaining drafted tokens so
    // d[0..k_ds-1] and their pending_q_sparse entries remain untouched.
    for (int j = int(k_ds) - 1; j >= 0; --j) {
        const uint32_t d_pos = h.end + (has_anchor ? uint32_t(j + 1) : uint32_t(j + 2));
        if (d_pos - first < 4u) continue;
        const uint32_t overlap = v_end - d_pos;
        uint64_t key = 0;
        for (uint32_t t = 0; t < 4u; ++t) key = key * p_mul + v_at(d_pos - 4u + t);
        uint32_t p = h.latest[mix64(key) % h.capacity];
        for (int probe = 0; probe < 64; ++probe) {
            if (p < first + 4u) break;
            if (p < h.end && h.end - p >= 6u && h.end - p > overlap) {
                bool agreed = true;
                for (uint32_t m = 0; m < overlap; ++m) {
                    if (h.at(p + m) != ext[d_pos - h.end + m]) {
                        agreed = false;
                        break;
                    }
                }
                if (agreed) {
                    uint32_t n = 0;
                    while (n < 12u && p - first > n && d_pos - first > n &&
                           h.at(p - 1u - n) == v_at(d_pos - 1u - n))
                        ++n;
                    const uint32_t eff_n = n + overlap;
                    const uint32_t cont = p + overlap;
                    const uint32_t avail = h.end - cont;
                    if (n >= 4u && eff_n >= min_probe &&
                        (eff_n > best_eff || (eff_n == best_eff && avail > best_avail))) {
                        best_eff = eff_n;
                        best_cont = cont;
                        best_avail = avail;
                        if (best_eff >= 12u && best_avail >= max_ext) break;
                    }
                }
            }
            p = h.previous[(p - 1u) % h.capacity];
        }
        if (best_eff >= 12u && best_avail >= max_ext) break;
    }
    if (!best_eff) return 0;
    const uint32_t cap = best_eff >= 10u ? kSpecMaxDrafts : best_eff >= 6u ? 48u : 24u;
    const uint32_t count = std::min({max_ext, cap, best_avail});
    for (uint32_t m = 0; m < count; ++m) {
        const uint32_t tok = h.at(best_cont + m);
        if (tok >= uint32_t(kVocab)) return m;
        out_ext[m] = tok;
    }
    return count;
}
