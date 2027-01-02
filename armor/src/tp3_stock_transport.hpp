#pragma once

// Transport-only stock adapter binding for HM_RDMA_* ABI.
// Includes the real stock header via tp3_transport.hpp and binds the actual
// hm_rdma_engine_health / hm_rdma_allgather_bytes symbols (no fabricated signatures).
#include "tp3_transport.hpp"

#include <type_traits>

namespace hm::tp3 {

static_assert(std::is_same_v<HmRdmaHealthFn, decltype(&hm_rdma_engine_health)>,
              "HmRdmaHealthFn must exactly match stock hm_rdma_engine_health");
static_assert(std::is_same_v<HmRdmaAllGatherFn, decltype(&hm_rdma_allgather_bytes)>,
              "HmRdmaAllGatherFn must exactly match stock hm_rdma_allgather_bytes");
static_assert(HM_RDMA_WORLD_SIZE == kWorldSize, "world size mismatch with stock header");

// Build adapter ops for a stock engine using the exact hm_rdma_config_t values used to
// create it. The stock ABI exposes no config getter, so callers must pass that config.
inline HmRdmaAllGatherOps make_stock_rdma_ops(hm_rdma_engine_t *engine,
                                              const hm_rdma_config_t &cfg,
                                              bool require_explicit_epoch = true) {
    HmRdmaAllGatherOps ops{};
    ops.engine = engine;
    ops.slots = cfg.slots;
    ops.max_payload_bytes = cfg.max_payload_bytes;
    ops.collective_timeout_ns = cfg.collective_timeout_ns;
    ops.health = &hm_rdma_engine_health;
    ops.allgather_bytes = &hm_rdma_allgather_bytes;
    ops.require_explicit_epoch = require_explicit_epoch;
    return ops;
}

inline Tp3Status create_stock_rdma_transport(uint32_t local_rank, hm_rdma_engine_t *engine,
                                             const hm_rdma_config_t &cfg,
                                             std::unique_ptr<RoceTp3Transport> &out,
                                             std::string &err,
                                             bool require_explicit_epoch = true) {
    return RoceTp3Transport::create(
        local_rank, make_stock_rdma_ops(engine, cfg, require_explicit_epoch), out, err);
}

} // namespace hm::tp3
