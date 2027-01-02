    if (e.dspine2_rank_ids.size() < 3u * n) e.dspine2_rank_ids.resize(3u * n);
    if (e.dspine2_rank_vals.size() < 3u * n) e.dspine2_rank_vals.resize(3u * n);
    for (unsigned r = 0; r < 3u; ++r) {
        const uint8_t *src = e.dspine2_pkt_all.data() + size_t(r) * per_rank_bytes;
        std::memcpy(e.dspine2_rank_ids.data() + size_t(r) * n, src, n * sizeof(uint32_t));
        std::memcpy(e.dspine2_rank_vals.data() + size_t(r) * n, src + n * sizeof(uint32_t),
                    n * sizeof(float));
    }
    dspine2_merge_topk(e.dspine2_rank_ids.data(), e.dspine2_rank_vals.data(), rows, k, k,
                       merged_ids, merged_vals, ordered);
