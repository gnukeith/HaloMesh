#include "runtime_internal.hpp"

#include <hip/hip_runtime.h>
#include <cstring>

namespace hmrt {

namespace {

hm_engine_status_t map_transport_status(hm_transport_status_t st) {
    switch (st) {
    case HM_TRANSPORT_OK: return HM_ENGINE_OK;
    case HM_TRANSPORT_E_CAPACITY: return HM_ENGINE_E_CAPACITY;
    case HM_TRANSPORT_E_INVALID: return HM_ENGINE_E_PROTOCOL;
    default: return HM_ENGINE_E_RDMA;
    }
}

bool valid_local_shard(uint32_t rank, uint32_t n_local, uint32_t col_off) {
    if (rank >= HM_RDMA_WORLD_SIZE) return false;
    ShardLayout layout{};
    if (!ShardLayout::build(kVocab, layout)) return false;
    return n_local == layout.sizes[rank] && col_off == layout.offsets[rank];
}

class RdmaShardTransport final : public ShardTransport {
  public:
    explicit RdmaShardTransport(Engine &e, ShardWireStats *st = nullptr) : e_(e) {
        rank = e.cfg.rank;
        stats = st;
    }

    hm_engine_status_t validate() const {
        if (!e_.fabric.connected || !e_.fabric.rdma) return HM_ENGINE_E_RDMA;
        if (rank >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_PROTOCOL;
        const auto *links = e_.fabric.peer_link;
        const int a = links[(rank + 1u) % 3u];
        const int b = links[(rank + 2u) % 3u];
        if (a == b || unsigned(a) >= HM_RDMA_LINKS || unsigned(b) >= HM_RDMA_LINKS)
            return HM_ENGINE_E_PROTOCOL;
        return HM_ENGINE_OK;
    }

    hm_engine_status_t exchange_inline_by_rank(
        const uint8_t *local, uint32_t len,
        uint8_t all_ranks[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
        auto vst = validate();
        if (vst != HM_ENGINE_OK) return vst;
        if (!local || !len || len > HM_RDMA_INLINE_MAX_BYTES) return HM_ENGINE_E_PROTOCOL;
        hm_rdma_inline_exchange_t ex{};
        ex.length = len;
        std::memcpy(ex.local, local, len);
        auto st = exchange_inline(e_, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        std::memcpy(all_ranks[rank], local, len);
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            if (r == rank) continue;
            std::memcpy(all_ranks[r], ex.peer[e_.fabric.peer_link[r]], len);
        }
        return HM_ENGINE_OK;
    }

    hm_engine_status_t allgather_bytes(const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
                                       const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
                                       const void *local_src, void *full_dst) override {
        auto vst = validate();
        if (vst != HM_ENGINE_OK) return vst;
        auto rc = hm_rdma_allgather_bytes(e_.fabric.rdma, 0, rank_offsets, rank_bytes, local_src,
                                          full_dst);
        return map_transport_status(rc);
    }

  private:
    Engine &e_;
};

hm_engine_status_t copy_local_logits(Engine &e, const float *local_dev, uint32_t n_local,
                                     uint32_t col_off, const float **host_local_out) {
    if (!local_dev || !host_local_out || !valid_local_shard(e.cfg.rank, n_local, col_off))
        return HM_ENGINE_E_PROTOCOL;
    if (e.p_raw_buf.size() < size_t(col_off) + n_local) e.p_raw_buf.resize(kVocab);
    float *dst = e.p_raw_buf.data() + col_off;
    if (hipMemcpyAsync(dst, local_dev, size_t(n_local) * sizeof(float), hipMemcpyDeviceToHost,
                       static_cast<hipStream_t>(e.stream)) != hipSuccess ||
        !sync_producer(e, n_local))
        return HM_ENGINE_E_HIP;
    *host_local_out = dst;
    return HM_ENGINE_OK;
}

} // namespace

hm_engine_status_t sharded_sample_row_host(Engine &e, const float *local_host, uint32_t n_local,
                                           uint32_t col_off, const SampleParams &sp, Rng &rng,
                                           uint32_t *token_out, ShardWireStats *stats) {
    if (!local_host || !token_out || !valid_local_shard(e.cfg.rank, n_local, col_off))
        return HM_ENGINE_E_PROTOCOL;
    RdmaShardTransport tr(e, stats);
    auto st = tr.validate();
    if (st != HM_ENGINE_OK) return st;
    return sharded_sample_logits(tr, local_host, kVocab, sp.temperature, sp.top_k, sp.top_p, rng,
                                 token_out);
}

hm_engine_status_t sharded_sample_row(Engine &e, const float *local_dev, uint32_t n_local,
                                      uint32_t col_off, const SampleParams &sp, Rng &rng,
                                      uint32_t *token_out) {
    const float *local_host = nullptr;
    auto st = copy_local_logits(e, local_dev, n_local, col_off, &local_host);
    if (st != HM_ENGINE_OK) return st;
    return sharded_sample_row_host(e, local_host, n_local, col_off, sp, rng, token_out);
}

hm_engine_status_t sharded_draft_sample_host(Engine &e, const float *local_host, uint32_t n_local,
                                             uint32_t col_off, const SampleParams &sp, Rng &rng,
                                             ShardedPendingQ &pending_q, uint32_t *token_out,
                                             ShardWireStats *stats) {
    if (!local_host || !token_out || !valid_local_shard(e.cfg.rank, n_local, col_off))
        return HM_ENGINE_E_PROTOCOL;
    RdmaShardTransport tr(e, stats);
    auto st = tr.validate();
    if (st != HM_ENGINE_OK) return st;
    ShardedDist q_dist;
    st = sharded_build_distribution(tr, local_host, kVocab, sp.temperature, sp.top_k, sp.top_p,
                                    q_dist);
    if (st != HM_ENGINE_OK) return st;
    st = sharded_sample_distribution(tr, q_dist, rng, token_out);
    if (st != HM_ENGINE_OK) return st;
    pending_q.dists.push_back(std::move(q_dist));
    return HM_ENGINE_OK;
}

hm_engine_status_t sharded_draft_sample(Engine &e, const float *local_dev, uint32_t n_local,
                                        uint32_t col_off, const SampleParams &sp, Rng &rng,
                                        ShardedPendingQ &pending_q, uint32_t *token_out) {
    const float *local_host = nullptr;
    auto st = copy_local_logits(e, local_dev, n_local, col_off, &local_host);
    if (st != HM_ENGINE_OK) return st;
    return sharded_draft_sample_host(e, local_host, n_local, col_off, sp, rng, pending_q,
                                     token_out);
}

hm_engine_status_t sharded_spec_verify_host(Engine &e, const float *local_host, uint32_t n_local,
                                            uint32_t col_off, const SampleParams &sp,
                                            const ShardedPendingQ &pending_q, uint32_t draft_idx,
                                            bool is_draft_row, uint32_t draft_token, Rng &vrng,
                                            ShardedSpecOutcome &out, SpecAcceptRule accept_rule,
                                            ShardWireStats *stats) {
    out = {};
    if (!local_host || !valid_local_shard(e.cfg.rank, n_local, col_off))
        return HM_ENGINE_E_PROTOCOL;
    if (is_draft_row && (draft_idx >= pending_q.rows() || draft_token >= kVocab))
        return HM_ENGINE_E_PROTOCOL;
    RdmaShardTransport tr(e, stats);
    auto st = tr.validate();
    if (st != HM_ENGINE_OK) return st;
    ShardedDist p_dist;
    st = sharded_build_distribution(tr, local_host, kVocab, sp.temperature, sp.top_k, sp.top_p,
                                    p_dist);
    if (st != HM_ENGINE_OK) return st;
    const ShardedDist *q_ptr = is_draft_row ? &pending_q.dists[draft_idx] : nullptr;
    return sharded_spec_verify_row(tr, p_dist, q_ptr, is_draft_row, draft_token, vrng, out,
                                   accept_rule);
}

hm_engine_status_t sharded_spec_verify(Engine &e, const float *local_dev, uint32_t n_local,
                                       uint32_t col_off, const SampleParams &sp,
                                       const ShardedPendingQ &pending_q, uint32_t draft_idx,
                                       bool is_draft_row, uint32_t draft_token, Rng &vrng,
                                       ShardedSpecOutcome &out, SpecAcceptRule accept_rule) {
    const float *local_host = nullptr;
    auto st = copy_local_logits(e, local_dev, n_local, col_off, &local_host);
    if (st != HM_ENGINE_OK) return st;
    return sharded_spec_verify_host(e, local_host, n_local, col_off, sp, pending_q, draft_idx,
                                    is_draft_row, draft_token, vrng, out, accept_rule);
}

} // namespace hmrt
