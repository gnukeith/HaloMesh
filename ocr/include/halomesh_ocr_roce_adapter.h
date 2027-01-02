#pragma once

#include "halomesh_ocr_distributed.h"
#include "halomesh_transport.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace hm::ocr::distributed {

// Binds one project CPU RoCE engine (hm_rdma_engine_t) to the OCR crop
// transport vtable. The binding must outlive every hm_ocr_distributed_t opened
// with &binding.vtable. There is no TCP/local fallback and errors are mapped
// explicitly to hm_ocr_status_t.
struct RoceTransportBinding {
    hm_ocr_crop_transport_vtable_t vtable{};
    hm_rdma_engine_t *engine = nullptr;
    uint32_t slots = 0u;
    uint32_t collective_timeout_ms = 0u;
};

inline void roce_copy_err(char *err, size_t err_len, const char *msg) {
    if (!err || err_len == 0u) return;
    const size_t n = std::min(std::strlen(msg), err_len - 1u);
    if (n) std::memcpy(err, msg, n);
    err[n] = '\0';
}

inline hm_ocr_status_t roce_map_status(hm_transport_status_t st) {
    switch (st) {
        case HM_TRANSPORT_OK: return HM_OCR_OK;
        case HM_TRANSPORT_E_TIMEOUT:
        case HM_TRANSPORT_E_RDMA_TIMEOUT:
        case HM_TRANSPORT_E_CREDIT_TIMEOUT: return HM_OCR_ERR_TIMEOUT;
        case HM_TRANSPORT_E_CANCELLED: return HM_OCR_ERR_CANCELLED;
        case HM_TRANSPORT_E_INVALID:
        case HM_TRANSPORT_E_RDMA_TAG_MISMATCH:
        case HM_TRANSPORT_E_RDMA_PROTOCOL: return HM_OCR_ERR_INVALID;
        case HM_TRANSPORT_E_CAPACITY: return HM_OCR_ERR_BUSY;
        case HM_TRANSPORT_E_UNSUPPORTED_MTU:
        case HM_TRANSPORT_E_UNSUPPORTED: return HM_OCR_ERR_UNSUPPORTED;
        case HM_TRANSPORT_E_IO:
        case HM_TRANSPORT_E_SHORT_READ:
        case HM_TRANSPORT_E_BAD_LAYOUT:
        case HM_TRANSPORT_E_HASH: return HM_OCR_ERR_IO;
        default: return HM_OCR_ERR_MODEL;
    }
}

inline hm_ocr_status_t roce_health_cb(void *raw, uint32_t timeout_ms, char *err, size_t err_len) {
    auto *b = static_cast<RoceTransportBinding *>(raw);
    if (!b || !b->engine) {
        roce_copy_err(err, err_len, "RoCE transport binding has no engine");
        return HM_OCR_ERR_INVALID;
    }
    if (timeout_ms == 0u) {
        roce_copy_err(err, err_len, "RoCE health deadline already expired");
        return HM_OCR_ERR_TIMEOUT;
    }
    const hm_transport_status_t st = hm_rdma_engine_health(b->engine);
    if (st != HM_TRANSPORT_OK) {
        roce_copy_err(err, err_len, "project CPU RoCE engine health failed");
    }
    return roce_map_status(st);
}

inline hm_ocr_status_t roce_allgather_cb(
    void *raw, uint32_t slot, const uint64_t rank_offsets[HM_OCR_DISTRIBUTED_WORLD_SIZE],
    const uint64_t rank_bytes[HM_OCR_DISTRIBUTED_WORLD_SIZE], const void *local_src,
    void *full_dst, uint32_t timeout_ms, char *err, size_t err_len) {
    auto *b = static_cast<RoceTransportBinding *>(raw);
    if (!b || !b->engine || !rank_offsets || !rank_bytes || !full_dst || slot >= b->slots) {
        roce_copy_err(err, err_len, "invalid RoCE allgather binding or slot");
        return HM_OCR_ERR_INVALID;
    }
    if (timeout_ms == 0u || b->collective_timeout_ms == 0u ||
        b->collective_timeout_ms > timeout_ms) {
        roce_copy_err(err, err_len,
                      "remaining deadline is shorter than the blocking RoCE collective timeout");
        return HM_OCR_ERR_TIMEOUT;
    }
    size_t offs[HM_RDMA_WORLD_SIZE]{};
    size_t lens[HM_RDMA_WORLD_SIZE]{};
    for (uint32_t r = 0; r < HM_OCR_DISTRIBUTED_WORLD_SIZE; ++r) {
        if (rank_offsets[r] > std::numeric_limits<size_t>::max() ||
            rank_bytes[r] > std::numeric_limits<size_t>::max()) {
            roce_copy_err(err, err_len, "RoCE byte layout overflows size_t");
            return HM_OCR_ERR_INVALID;
        }
        offs[r] = static_cast<size_t>(rank_offsets[r]);
        lens[r] = static_cast<size_t>(rank_bytes[r]);
    }
    const hm_transport_status_t st =
        hm_rdma_allgather_bytes(b->engine, slot, offs, lens, local_src, full_dst);
    if (st != HM_TRANSPORT_OK) {
        roce_copy_err(err, err_len, "project CPU RoCE allgather failed");
    }
    return roce_map_status(st);
}

inline hm_ocr_status_t bind_roce_transport(RoceTransportBinding &binding,
                                           hm_rdma_engine_t *engine, uint32_t slots,
                                           uint32_t collective_timeout_ms) {
    if (!engine || slots == 0u || slots > HM_RDMA_MAX_SLOTS ||
        collective_timeout_ms == 0u) {
        return HM_OCR_ERR_INVALID;
    }
    binding = RoceTransportBinding{};
    binding.engine = engine;
    binding.slots = slots;
    binding.collective_timeout_ms = collective_timeout_ms;
    binding.vtable.abi_version = HM_OCR_DISTRIBUTED_ABI_VERSION;
    binding.vtable.struct_size = sizeof(binding.vtable);
    binding.vtable.kind = HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2;
    binding.vtable.world_size = HM_OCR_DISTRIBUTED_WORLD_SIZE;
    binding.vtable.slots = slots;
    binding.vtable.ctx = &binding;
    binding.vtable.health = &roce_health_cb;
    binding.vtable.allgather = &roce_allgather_cb;
    return HM_OCR_OK;
}

} // namespace hm::ocr::distributed
