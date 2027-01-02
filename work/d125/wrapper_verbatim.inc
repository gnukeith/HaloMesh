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
