// GPU argmax produces FP32. Encode those exact bits and a shard-local
// index. The incoming link identifies the shard, so a 16-way draft depth
// fits in one 96-byte exchange even when peer links are in reverse order.
hm_engine_status_t inline_pick_batch(Engine &e, const float *scores, const uint32_t *tokens,
                                     uint32_t count, uint32_t *chosen,
                                     dec_cap::PickTrace *trace) {
    if (!count) return HM_ENGINE_OK;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    const unsigned me = e.cfg.rank;
    if (me >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
    int sizes[3];
    split32_extents(kVocab,sizes);
    const unsigned offsets[] = {0u,unsigned(sizes[0]),unsigned(sizes[0]+sizes[1])};
    const auto *links = e.fabric.peer_link;
    int a = links[(me+1)%3], b = links[(me+2)%3];
    if (a == b || unsigned(a) >= HM_RDMA_LINKS || unsigned(b) >= HM_RDMA_LINKS)
        return HM_ENGINE_E_PROTOCOL;
    hm_rdma_inline_exchange_t ex{};
    for (uint32_t off = 0; off < count;) {
        const uint32_t n = std::min(kInlinePicks, count - off);
        ex.length = n*kPickBytes;
        for (unsigned i = 0; i < n; ++i) {
            unsigned local = tokens[off+i]-offsets[me];
            if (local >= unsigned(sizes[me]) || !std::isfinite(scores[off+i]))
                return HM_ENGINE_E_PROTOCOL;
            auto *dst = ex.local+i*kPickBytes;
            std::memcpy(dst,scores+off+i,sizeof(float));
            dst[4] = local;
            dst[5] = local>>8;
        }
        auto st = exchange_inline(e, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t i = 0; i < n; ++i) {
            float best = scores[off + i];
            uint32_t winner = tokens[off + i];
            unsigned best_rank = me;
            dec_cap::PickTrace *tr = trace ? &trace[off + i] : nullptr;
            if (tr) {
                *tr = dec_cap::PickTrace{};
                for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) tr->tok[r] = UINT32_MAX;
                tr->tok[me] = winner;
                std::memcpy(&tr->score_bits[me], &best, sizeof(float));
                tr->ranks_present = uint8_t(1u << me);
            }
            for (unsigned rank = 0; rank < HM_RDMA_WORLD_SIZE; ++rank) {
                if (rank == me) continue;
                auto *src = ex.peer[links[rank]]+i*kPickBytes;
                float score;
                std::memcpy(&score,src,sizeof(float));
                unsigned local = src[4] | unsigned(src[5])<<8;
                if (local >= unsigned(sizes[rank]) || !std::isfinite(score))
                    return HM_ENGINE_E_PROTOCOL;
                unsigned token = offsets[rank]+local;
                if (tr) {
                    tr->tok[rank] = token;
                    std::memcpy(&tr->score_bits[rank], &score, sizeof(float));
                    tr->ranks_present |= uint8_t(1u << rank);
                }
                if (score > best || (score == best && token < winner)) {
                    best = score;
                    winner = token;
                    best_rank = rank;
                }
            }
            if (tr) {
                tr->winner = winner;
                tr->winner_rank = uint8_t(best_rank);
            }
            chosen[off + i] = winner;
        }
        off += n;
    }
    return HM_ENGINE_OK;
}
