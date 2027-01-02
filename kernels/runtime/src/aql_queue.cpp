#include "aql_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace hmrt {

namespace {

inline size_t align_up(size_t value, size_t alignment) {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

inline uint32_t clamp_power_of_two(uint32_t requested, uint32_t lo, uint32_t hi) {
    if (!lo || !hi || lo > hi) return 0u;
    uint32_t target = std::clamp(requested, lo, hi);
    uint32_t p = 1u;
    while (p <= (target >> 1)) p <<= 1;
    if (p < lo) return 0u;
    return p;
}

inline bool signal_condition_met(hsa_signal_value_t seen, hsa_signal_condition_t cond,
                                 hsa_signal_value_t compare) {
    switch (cond) {
    case HSA_SIGNAL_CONDITION_EQ: return seen == compare;
    case HSA_SIGNAL_CONDITION_NE: return seen != compare;
    case HSA_SIGNAL_CONDITION_LT: return seen < compare;
    case HSA_SIGNAL_CONDITION_GTE: return seen >= compare;
    }
    return false;
}

struct AgentSearch {
    const HsaOps *ops = nullptr;
    AqlAgentSelector sel{};
    hsa_agent_t exact_gpu{0};
    unsigned exact_matches = 0;
    hsa_agent_t func_gpu{0};
    unsigned func_matches = 0;
    hsa_agent_t uuid_gpu{0};
    unsigned uuid_matches = 0;
    hsa_agent_t fallback_cpu{0};
};

hsa_status_t agent_iter_cb(hsa_agent_t agent, void *data) {
    auto &s = *static_cast<AgentSearch *>(data);
    hsa_device_type_t dev_type = HSA_DEVICE_TYPE_CPU;
    if (s.ops->agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev_type) != HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;

    if (dev_type == HSA_DEVICE_TYPE_CPU) {
        if (!s.fallback_cpu.handle) s.fallback_cpu = agent;
        return HSA_STATUS_SUCCESS;
    }
    if (dev_type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;

    uint32_t features = 0;
    if (s.ops->agent_get_info(agent, HSA_AGENT_INFO_FEATURE, &features) != HSA_STATUS_SUCCESS ||
        !(features & HSA_AGENT_FEATURE_KERNEL_DISPATCH))
        return HSA_STATUS_SUCCESS;

    if (s.sel.has_uuid) {
        char uuid[24]{};
        if (s.ops->agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_UUID),
                                  uuid) == HSA_STATUS_SUCCESS &&
            std::strncmp(uuid, s.sel.uuid, sizeof(uuid)) == 0) {
            s.uuid_gpu = agent;
            ++s.uuid_matches;
        }
    }

    if (s.sel.has_pci) {
        uint32_t domain = 0, bdfid = 0;
        if (s.ops->agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DOMAIN),
                                  &domain) == HSA_STATUS_SUCCESS &&
            s.ops->agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID),
                                  &bdfid) == HSA_STATUS_SUCCESS) {
            const uint32_t expected_exact = (s.sel.pci_bus << 8) | (s.sel.pci_device << 3);
            if (domain == s.sel.pci_domain) {
                if (bdfid == expected_exact) {
                    s.exact_gpu = agent;
                    ++s.exact_matches;
                }
                if ((bdfid >> 3) == ((s.sel.pci_bus << 5) | s.sel.pci_device)) {
                    s.func_gpu = agent;
                    ++s.func_matches;
                }
            }
        }
    }
    return HSA_STATUS_SUCCESS;
}

struct PoolSearch {
    const HsaOps *ops = nullptr;
    hsa_amd_memory_pool_t best{0};
    bool found = false;
};

hsa_status_t pool_iter_cb(hsa_amd_memory_pool_t pool, void *data) {
    auto &p = *static_cast<PoolSearch *>(data);
    hsa_amd_segment_t segment = HSA_AMD_SEGMENT_PRIVATE;
    if (p.ops->amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
            HSA_STATUS_SUCCESS ||
        segment != HSA_AMD_SEGMENT_GLOBAL)
        return HSA_STATUS_SUCCESS;

    bool alloc_allowed = false;
    if (p.ops->amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                        &alloc_allowed) != HSA_STATUS_SUCCESS ||
        !alloc_allowed)
        return HSA_STATUS_SUCCESS;

    uint32_t flags = 0;
    if (p.ops->amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
        HSA_STATUS_SUCCESS)
        return HSA_STATUS_SUCCESS;

    const bool fine = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) != 0;
    const bool kernarg = (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) != 0;
    if (fine && kernarg) {
        p.best = pool;
        p.found = true;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

struct SymbolLookup {
    const HsaOps *ops = nullptr;
    hsa_agent_t gpu_agent{0};
    const char *symbol_name = nullptr;
    hsa_executable_symbol_t symbol{0};
    bool found = false;
};

hsa_status_t executable_iter_cb(hsa_executable_t exec, void *data) {
    auto &l = *static_cast<SymbolLookup *>(data);
    hsa_executable_symbol_t sym{0};
    if (l.ops->executable_get_symbol_by_name(exec, l.symbol_name, &l.gpu_agent, &sym) ==
        HSA_STATUS_SUCCESS) {
        l.symbol = sym;
        l.found = true;
        return HSA_STATUS_INFO_BREAK;
    }
    return HSA_STATUS_SUCCESS;
}

} // namespace

const HsaOps &default_hsa_ops() {
    static const HsaOps kOps{
        hsa_init,
        hsa_shut_down,
        hsa_iterate_agents,
        hsa_agent_get_info,
        hsa_queue_create,
        hsa_queue_destroy,
        hsa_queue_inactivate,
        hsa_queue_load_read_index_scacquire,
        hsa_queue_load_write_index_relaxed,
        hsa_queue_add_write_index_screlease,
        hsa_amd_queue_set_priority,
        hsa_amd_signal_create,
        hsa_signal_destroy,
        hsa_signal_store_screlease,
        hsa_signal_load_scacquire,
        hsa_signal_wait_scacquire,
        hsa_amd_signal_value_pointer,
        hsa_amd_agent_iterate_memory_pools,
        hsa_amd_memory_pool_get_info,
        hsa_amd_memory_pool_allocate,
        hsa_amd_memory_pool_free,
        hsa_amd_agents_allow_access,
        hsa_system_get_major_extension_table,
        hsa_executable_get_symbol_by_name,
        hsa_executable_symbol_get_info,
    };
    return kOps;
}

bool AqlBatch::clear() {
    if (in_flight) return false;
    packets.clear();
    kernarg_used = 0;
    finalized = false;
    return true;
}

void *AqlBatch::alloc_kernarg(size_t bytes, size_t *out_offset) {
    if (in_flight || !kernarg_base || !bytes) return nullptr;
    const size_t aligned_off = align_up(kernarg_used, kAqlKernargAlign);
    const size_t padded = align_up(bytes, kAqlKernargAlign);
    if (aligned_off > kernarg_capacity || padded > kernarg_capacity - aligned_off) return nullptr;
    void *ptr = kernarg_base + kernarg_offset + aligned_off;
    std::memset(ptr, 0, padded);
    kernarg_used = aligned_off + padded;
    if (out_offset) *out_offset = aligned_off;
    return ptr;
}

bool AqlBatch::patch_kernarg(size_t offset, const void *data, size_t bytes) {
    if (in_flight || !kernarg_base || !data || !bytes) return false;
    if (offset > kernarg_used || bytes > kernarg_used - offset) return false;
    std::memcpy(kernarg_base + kernarg_offset + offset, data, bytes);
    return true;
}

bool AqlBatch::add_kernel(const AqlKernelInfo &kernel, uint32_t blocks_x, uint32_t blocks_y,
                          uint32_t blocks_z, uint16_t wg_x, uint16_t wg_y, uint16_t wg_z,
                          uint32_t dynamic_lds, const void *explicit_args, size_t explicit_bytes,
                          bool barrier, hsa_fence_scope_t acq, hsa_fence_scope_t rel,
                          hsa_signal_t completion, size_t *out_kernarg_offset) {
    if (in_flight || finalized) return false;
    if (!kernel.kernel_object || !blocks_x || !blocks_y || !blocks_z || !wg_x || !wg_y || !wg_z)
        return false;
    if (kernel.private_size != 0u) return false;
    const uint64_t grid_x = uint64_t(blocks_x) * wg_x;
    const uint64_t grid_y = uint64_t(blocks_y) * wg_y;
    const uint64_t grid_z = uint64_t(blocks_z) * wg_z;
    if (grid_x > UINT32_MAX || grid_y > UINT32_MAX || grid_z > UINT32_MAX) return false;
    const uint64_t lds = uint64_t(kernel.group_size) + dynamic_lds;
    if (lds > 65536u) return false;

    const size_t hidden_off = align_up(explicit_bytes, 8u);
    const bool has_hidden = kernel.kernarg_size >= hidden_off + sizeof(AqlHiddenKernargs);
    if (!has_hidden && kernel.kernarg_size < explicit_bytes) return false;
    const size_t alloc_bytes = std::max<size_t>(kernel.kernarg_size, explicit_bytes);

    void *ka = nullptr;
    if (alloc_bytes > 0u) {
        ka = alloc_kernarg(alloc_bytes, out_kernarg_offset);
        if (!ka) return false;
        if (explicit_bytes > 0u) {
            if (!explicit_args) return false;
            std::memcpy(ka, explicit_args, explicit_bytes);
        }
        if (has_hidden) {
            const uint16_t dims = (blocks_z > 1u || wg_z > 1u) ? 3u
                                : (blocks_y > 1u || wg_y > 1u) ? 2u
                                                               : 1u;
            AqlHiddenKernargs hidden{};
            fill_aql_hidden_kernargs(hidden, blocks_x, blocks_y, blocks_z, wg_x, wg_y, wg_z, dims);
            std::memcpy(static_cast<uint8_t *>(ka) + hidden_off, &hidden, sizeof(hidden));
        }
    }

    const uint16_t dims = (blocks_z > 1u || wg_z > 1u) ? 3u
                        : (blocks_y > 1u || wg_y > 1u) ? 2u
                                                       : 1u;
    const uint16_t hdr = make_aql_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, acq, rel);

    AqlPacketTemplate pkt{};
    pkt.dispatch.header = HSA_PACKET_TYPE_INVALID;
    pkt.dispatch.setup = static_cast<uint16_t>(dims << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS);
    pkt.dispatch.workgroup_size_x = wg_x;
    pkt.dispatch.workgroup_size_y = wg_y;
    pkt.dispatch.workgroup_size_z = wg_z;
    pkt.dispatch.reserved0 = 0;
    pkt.dispatch.grid_size_x = static_cast<uint32_t>(grid_x);
    pkt.dispatch.grid_size_y = static_cast<uint32_t>(grid_y);
    pkt.dispatch.grid_size_z = static_cast<uint32_t>(grid_z);
    pkt.dispatch.private_segment_size = kernel.private_size;
    pkt.dispatch.group_segment_size = static_cast<uint32_t>(lds);
    pkt.dispatch.kernel_object = kernel.kernel_object;
    pkt.dispatch.kernarg_address = ka;
    pkt.dispatch.reserved2 = 0;
    pkt.dispatch.completion_signal = completion;
    pkt.publish_header32 = make_aql_dispatch_header32(hdr, dims);
    packets.push_back(pkt);
    return true;
}

bool AqlBatch::add_barrier_value(hsa_signal_t signal, hsa_signal_value_t value,
                                 hsa_signal_condition_t cond, hsa_signal_value_t mask,
                                 bool barrier, hsa_fence_scope_t acq, hsa_fence_scope_t rel,
                                 hsa_signal_t completion) {
    if (in_flight || finalized || !signal.handle) return false;
    const uint16_t hdr = make_aql_header(HSA_PACKET_TYPE_VENDOR_SPECIFIC, barrier, acq, rel);

    AqlPacketTemplate pkt{};
    pkt.barrier_value.header.header = HSA_PACKET_TYPE_INVALID;
    pkt.barrier_value.header.AmdFormat = HSA_AMD_PACKET_TYPE_BARRIER_VALUE;
    pkt.barrier_value.header.reserved = 0;
    pkt.barrier_value.reserved0 = 0;
    pkt.barrier_value.signal = signal;
    pkt.barrier_value.value = value;
    pkt.barrier_value.mask = mask;
    pkt.barrier_value.cond = static_cast<hsa_signal_condition32_t>(cond);
    pkt.barrier_value.reserved1 = 0;
    pkt.barrier_value.reserved2 = 0;
    pkt.barrier_value.reserved3 = 0;
    pkt.barrier_value.completion_signal = completion;
    pkt.publish_header32 = make_aql_vendor_header32(hdr, HSA_AMD_PACKET_TYPE_BARRIER_VALUE);
    packets.push_back(pkt);
    return true;
}

bool AqlBatch::add_barrier_and(bool barrier, hsa_fence_scope_t acq, hsa_fence_scope_t rel,
                               hsa_signal_t completion) {
    if (in_flight || finalized) return false;
    const uint16_t hdr = make_aql_header(HSA_PACKET_TYPE_BARRIER_AND, barrier, acq, rel);
    AqlPacketTemplate pkt{};
    pkt.barrier_and.header = HSA_PACKET_TYPE_INVALID;
    pkt.barrier_and.reserved0 = 0;
    pkt.barrier_and.reserved1 = 0;
    for (auto &dep : pkt.barrier_and.dep_signal) dep.handle = 0;
    pkt.barrier_and.reserved2 = 0;
    pkt.barrier_and.completion_signal = completion;
    pkt.publish_header32 = static_cast<uint32_t>(hdr);
    packets.push_back(pkt);
    return true;
}

void AqlQueue::error_callback(hsa_status_t status, hsa_queue_t *, void *data) {
    if (!data) return;
    auto &q = *static_cast<AqlQueue *>(data);
    uint32_t expected = HSA_STATUS_SUCCESS;
    const uint32_t code = status == HSA_STATUS_SUCCESS ? uint32_t(HSA_STATUS_ERROR)
                                                       : static_cast<uint32_t>(status);
    q.fault_status.compare_exchange_strong(expected, code, std::memory_order_acq_rel);
    if (q.abort_target) q.abort_target->store(true, std::memory_order_release);
    const uint64_t wake_handle = q.active_wake_signal.load(std::memory_order_acquire);
    if (wake_handle && q.ops && q.ops->signal_store_screlease) {
        hsa_signal_t sig{wake_handle};
        q.ops->signal_store_screlease(sig, kAqlSignalFault);
    }
}

hm_engine_status_t AqlQueue::create(const HsaOps &ops_in, hsa_agent_t gpu_agent,
                                    uint32_t requested_size, hsa_amd_queue_priority_t prio) {
    if (handle) return HM_ENGINE_E_PROTOCOL;
    ops = &ops_in;
    priority = prio;
    fault_status.store(HSA_STATUS_SUCCESS, std::memory_order_release);
    inactivated.store(false, std::memory_order_release);
    active_wake_signal.store(0, std::memory_order_release);

    uint32_t min_size = 0, max_size = 0;
    hsa_queue_type32_t supported_type = HSA_QUEUE_TYPE_MULTI;
    if (ops->agent_get_info(gpu_agent, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &min_size) !=
            HSA_STATUS_SUCCESS ||
        ops->agent_get_info(gpu_agent, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &max_size) !=
            HSA_STATUS_SUCCESS ||
        ops->agent_get_info(gpu_agent, HSA_AGENT_INFO_QUEUE_TYPE, &supported_type) !=
            HSA_STATUS_SUCCESS)
        return HM_ENGINE_E_HIP;

    const uint32_t size = clamp_power_of_two(requested_size, min_size, max_size);
    if (!size || !is_power_of_two_u32(size) || size < std::min(kAqlMinQueueSize, max_size))
        return HM_ENGINE_E_CAPACITY;

    const hsa_queue_type32_t qtype =
        (supported_type == HSA_QUEUE_TYPE_SINGLE) ? HSA_QUEUE_TYPE_SINGLE : HSA_QUEUE_TYPE_SINGLE;
    hsa_queue_t *q = nullptr;
    if (ops->queue_create(gpu_agent, size, qtype, &AqlQueue::error_callback, this, 0u, 65536u,
                          &q) != HSA_STATUS_SUCCESS ||
        !q || !q->base_address || !q->doorbell_signal.handle || !is_power_of_two_u32(q->size) ||
        q->size < min_size) {
        if (q) (void)ops->queue_destroy(q);
        return HM_ENGINE_E_HIP;
    }

    if (prio != HSA_AMD_QUEUE_PRIORITY_NORMAL && ops->amd_queue_set_priority) {
        if (ops->amd_queue_set_priority(q, prio) != HSA_STATUS_SUCCESS) {
            (void)ops->queue_destroy(q);
            return HM_ENGINE_E_HIP;
        }
    }
    handle = q;
    return HM_ENGINE_OK;
}

void AqlQueue::inactivate() {
    if (!handle || !ops) return;
    if (!inactivated.exchange(true, std::memory_order_acq_rel)) {
        if (ops->queue_inactivate) (void)ops->queue_inactivate(handle);
    }
}

void AqlQueue::destroy() {
    if (!handle || !ops) return;
    inactivate();
    (void)ops->queue_destroy(handle);
    handle = nullptr;
    active_wake_signal.store(0, std::memory_order_release);
}

hm_engine_status_t AqlQueue::submit_batch(std::span<const AqlPacketTemplate> packets,
                                          uint32_t timeout_ms, const std::atomic<bool> *abort) {
    if (!handle || !ops || packets.empty()) return HM_ENGINE_E_PROTOCOL;
    if (inactivated.load(std::memory_order_acquire) || has_fault()) return HM_ENGINE_E_HIP;
    if (abort && abort->load(std::memory_order_acquire)) return HM_ENGINE_E_HIP;

    const uint32_t count = static_cast<uint32_t>(packets.size());
    const uint32_t ring_size = handle->size;
    if (count >= ring_size) return HM_ENGINE_E_CAPACITY;

    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    const uint64_t write_before = ops->queue_load_write_index_relaxed(handle);
    for (;;) {
        if (inactivated.load(std::memory_order_acquire) || has_fault()) return HM_ENGINE_E_HIP;
        if (abort && abort->load(std::memory_order_acquire)) return HM_ENGINE_E_HIP;
        const uint64_t read_idx = ops->queue_load_read_index_scacquire(handle);
        if (write_before >= read_idx && (write_before - read_idx) + count < ring_size) break;
        if (Clock::now() >= deadline) {
            inactivate();
            return HM_ENGINE_E_HIP;
        }
#if defined(__x86_64__)
        _mm_pause();
#endif
    }

    const uint64_t base_idx = ops->queue_add_write_index_screlease(handle, count);
    const uint64_t mask = uint64_t(ring_size) - 1u;
    auto *ring_base = static_cast<uint32_t *>(handle->base_address);

    /* Write packet payloads first while word 0 remains HSA_PACKET_TYPE_INVALID,
     * then publish word 0 in reverse order with release semantics so the packet
     * processor cannot observe packet 0 as valid until the entire batch is live. */
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t *slot = ring_base + ((base_idx + i) & mask) * 16u;
        __atomic_store_n(slot, uint32_t(HSA_PACKET_TYPE_INVALID), __ATOMIC_RELAXED);
        std::memcpy(slot + 1, packets[i].words + 1, 60u);
    }
    for (uint32_t i = count; i-- > 0;) {
        uint32_t *slot = ring_base + ((base_idx + i) & mask) * 16u;
        __atomic_store_n(slot, packets[i].publish_header32, __ATOMIC_RELEASE);
    }

    ops->signal_store_screlease(handle->doorbell_signal, static_cast<int64_t>(base_idx + count - 1));
    return has_fault() ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}

hm_engine_status_t AqlContext::init(const AqlAgentSelector &selector, const HsaOps &ops_in,
                                    uint32_t queue_size, size_t kernarg_bytes,
                                    bool create_side_queue) {
    if (initialized_) return HM_ENGINE_E_PROTOCOL;
    if (!selector.has_pci && !selector.has_uuid) return HM_ENGINE_E_INVALID;
    if (!ops_in.init || !ops_in.shut_down || !ops_in.iterate_agents || !ops_in.agent_get_info ||
        !ops_in.queue_create || !ops_in.queue_destroy || !ops_in.amd_signal_create ||
        !ops_in.signal_destroy || !ops_in.signal_store_screlease ||
        !ops_in.signal_load_scacquire || !ops_in.signal_wait_scacquire ||
        !ops_in.amd_agent_iterate_memory_pools || !ops_in.amd_memory_pool_get_info ||
        !ops_in.amd_memory_pool_allocate || !ops_in.amd_memory_pool_free ||
        !ops_in.amd_agents_allow_access)
        return HM_ENGINE_E_INVALID;

    ops_ = &ops_in;
    if (ops_->init() != HSA_STATUS_SUCCESS) {
        ops_ = nullptr;
        return HM_ENGINE_E_HIP;
    }
    hsa_started_ = true;

    AgentSearch search{ops_, selector};
    const hsa_status_t iter_st = ops_->iterate_agents(&agent_iter_cb, &search);
    if (iter_st != HSA_STATUS_SUCCESS && iter_st != HSA_STATUS_INFO_BREAK) {
        shutdown();
        return HM_ENGINE_E_HIP;
    }

    if (selector.has_uuid) {
        if (search.uuid_matches != 1u) {
            shutdown();
            return HM_ENGINE_E_HIP;
        }
        gpu_agent_ = search.uuid_gpu;
        if (selector.has_pci &&
            ((search.exact_matches == 1u && search.exact_gpu.handle != gpu_agent_.handle) ||
             (search.exact_matches == 0u && search.func_matches == 1u &&
              search.func_gpu.handle != gpu_agent_.handle))) {
            shutdown();
            return HM_ENGINE_E_HIP;
        }
    } else if (search.exact_matches == 1u) {
        gpu_agent_ = search.exact_gpu;
    } else if (search.exact_matches == 0u && search.func_matches == 1u) {
        gpu_agent_ = search.func_gpu;
    } else {
        shutdown();
        return HM_ENGINE_E_HIP;
    }

    hsa_agent_t nearest_cpu{0};
    if (ops_->agent_get_info(gpu_agent_, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_NEAREST_CPU),
                             &nearest_cpu) == HSA_STATUS_SUCCESS &&
        nearest_cpu.handle != 0) {
        cpu_agent_ = nearest_cpu;
    } else {
        cpu_agent_ = search.fallback_cpu;
    }
    if (!cpu_agent_.handle) {
        shutdown();
        return HM_ENGINE_E_HIP;
    }

    PoolSearch pool_search{ops_};
    const hsa_status_t pool_st =
        ops_->amd_agent_iterate_memory_pools(cpu_agent_, &pool_iter_cb, &pool_search);
    if ((pool_st != HSA_STATUS_SUCCESS && pool_st != HSA_STATUS_INFO_BREAK) || !pool_search.found) {
        shutdown();
        return HM_ENGINE_E_HIP;
    }
    kernarg_pool_ = pool_search.best;

    if (kernarg_bytes > 0u) {
        void *arena = nullptr;
        auto alloc_st = alloc_coherent(kernarg_bytes, &arena);
        if (alloc_st != HM_ENGINE_OK) {
            shutdown();
            return alloc_st;
        }
        kernarg_arena_ = static_cast<uint8_t *>(arena);
        kernarg_arena_bytes_ = kernarg_bytes;
    }

    auto q_st = q_main_.create(*ops_, gpu_agent_, queue_size, HSA_AMD_QUEUE_PRIORITY_NORMAL);
    if (q_st != HM_ENGINE_OK) {
        shutdown();
        return q_st;
    }
    if (create_side_queue) {
        auto side_st = q_side_.create(*ops_, gpu_agent_, kAqlMinQueueSize,
                                      HSA_AMD_QUEUE_PRIORITY_HIGH);
        if (side_st != HM_ENGINE_OK) {
            shutdown();
            return side_st;
        }
    }

    initialized_ = true;
    return HM_ENGINE_OK;
}

void AqlContext::shutdown() {
    q_side_.destroy();
    q_main_.destroy();
    if (kernarg_arena_ && ops_ && ops_->amd_memory_pool_free) {
        (void)ops_->amd_memory_pool_free(kernarg_arena_);
    }
    kernarg_arena_ = nullptr;
    kernarg_arena_bytes_ = 0;
    kernarg_pool_.handle = 0;
    gpu_agent_.handle = 0;
    cpu_agent_.handle = 0;
    initialized_ = false;
    if (hsa_started_ && ops_ && ops_->shut_down) {
        (void)ops_->shut_down();
    }
    hsa_started_ = false;
    ops_ = nullptr;
}

hm_engine_status_t AqlContext::create_signal(hsa_signal_value_t initial, bool gpu_only,
                                             bool need_value_ptr, AqlSignal &out) {
    if (!initialized_) return HM_ENGINE_E_PROTOCOL;
    out = {};
    /* Per /usr/include/hsa/hsa_ext_amd.h:1011, HSA_AMD_SIGNAL_AMD_GPU_ONLY is
     * ignored if num_consumers != 0; pass num_consumers = 0 so GPU-only
     * optimization and hsa_amd_signal_value_pointer both apply as documented. */
    const uint64_t attrs = gpu_only ? uint64_t(HSA_AMD_SIGNAL_AMD_GPU_ONLY)
                                    : (need_value_ptr ? uint64_t(HSA_AMD_SIGNAL_IPC) : 0ull);
    if (ops_->amd_signal_create(initial, 0u, nullptr, attrs, &out.handle) != HSA_STATUS_SUCCESS ||
        !out.handle.handle)
        return HM_ENGINE_E_HIP;

    if (need_value_ptr) {
        if (!ops_->amd_signal_value_pointer ||
            ops_->amd_signal_value_pointer(out.handle, &out.value_ptr) != HSA_STATUS_SUCCESS ||
            !out.value_ptr) {
            (void)ops_->signal_destroy(out.handle);
            out = {};
            return HM_ENGINE_E_HIP;
        }
    }
    return HM_ENGINE_OK;
}

void AqlContext::destroy_signal(AqlSignal &sig) {
    if (sig.handle.handle && ops_ && ops_->signal_destroy) {
        (void)ops_->signal_destroy(sig.handle);
    }
    sig = {};
}

void AqlContext::signal_store_release(const AqlSignal &sig, hsa_signal_value_t value) const {
    if (sig.handle.handle && ops_ && ops_->signal_store_screlease) {
        ops_->signal_store_screlease(sig.handle, value);
    }
}

hsa_signal_value_t AqlContext::signal_load_acquire(const AqlSignal &sig) const {
    if (!sig.handle.handle || !ops_ || !ops_->signal_load_scacquire) return kAqlSignalFault;
    return ops_->signal_load_scacquire(sig.handle);
}

bool AqlContext::signal_wait_bounded(const AqlSignal &sig, hsa_signal_condition_t cond,
                                     hsa_signal_value_t compare, uint32_t timeout_ms,
                                     const std::atomic<bool> *abort,
                                     hsa_signal_value_t *observed_out) const {
    if (!sig.handle.handle || !ops_ || !ops_->signal_wait_scacquire) return false;
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        if (has_fault()) return false;
        if (abort && abort->load(std::memory_order_acquire)) return false;
        const hsa_signal_value_t seen = ops_->signal_wait_scacquire(
            sig.handle, cond, compare, kAqlPollSliceNs, HSA_WAIT_STATE_ACTIVE);
        if (observed_out) *observed_out = seen;
        if (has_fault()) return false;
        if (abort && abort->load(std::memory_order_acquire)) return false;
        if (signal_condition_met(seen, cond, compare)) return true;
        if (Clock::now() >= deadline) return false;
    }
}

hm_engine_status_t AqlContext::alloc_coherent(size_t bytes, void **out_ptr) {
    if (!ops_ || !kernarg_pool_.handle || !gpu_agent_.handle || !bytes || !out_ptr)
        return HM_ENGINE_E_INVALID;
    void *ptr = nullptr;
    if (ops_->amd_memory_pool_allocate(kernarg_pool_, bytes, HSA_AMD_MEMORY_POOL_STANDARD_FLAG,
                                       &ptr) != HSA_STATUS_SUCCESS ||
        !ptr)
        return HM_ENGINE_E_HIP;
    if (ops_->amd_agents_allow_access(1u, &gpu_agent_, nullptr, ptr) != HSA_STATUS_SUCCESS) {
        (void)ops_->amd_memory_pool_free(ptr);
        return HM_ENGINE_E_HIP;
    }
    std::memset(ptr, 0, bytes);
    *out_ptr = ptr;
    return HM_ENGINE_OK;
}

void AqlContext::free_coherent(void *ptr) {
    if (ptr && ops_ && ops_->amd_memory_pool_free) (void)ops_->amd_memory_pool_free(ptr);
}

bool AqlContext::bind_batch_arena(AqlBatch &batch, size_t offset, size_t capacity) const {
    if (batch.in_flight || !kernarg_arena_ || !capacity) return false;
    if ((offset % kAqlKernargAlign) != 0u || offset > kernarg_arena_bytes_ ||
        capacity > kernarg_arena_bytes_ - offset)
        return false;
    if (!batch.clear()) return false;
    batch.kernarg_base = kernarg_arena_;
    batch.kernarg_offset = offset;
    batch.kernarg_capacity = capacity;
    return true;
}

hm_engine_status_t AqlContext::resolve_kernel(const char *kd_symbol, AqlKernelInfo &out) const {
    if (!initialized_ || !kd_symbol || !*kd_symbol || !ops_->system_get_major_extension_table ||
        !ops_->executable_get_symbol_by_name || !ops_->executable_symbol_get_info)
        return HM_ENGINE_E_INVALID;

    hsa_ven_amd_loader_1_03_pfn_t loader{};
    if (ops_->system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1u, sizeof(loader),
                                               &loader) != HSA_STATUS_SUCCESS ||
        !loader.hsa_ven_amd_loader_iterate_executables)
        return HM_ENGINE_E_HIP;

    SymbolLookup lookup{ops_, gpu_agent_, kd_symbol};
    const hsa_status_t st = loader.hsa_ven_amd_loader_iterate_executables(&executable_iter_cb,
                                                                          &lookup);
    if ((st != HSA_STATUS_SUCCESS && st != HSA_STATUS_INFO_BREAK) || !lookup.found)
        return HM_ENGINE_E_LOAD;

    AqlKernelInfo info{};
    hsa_symbol_kind_t kind = HSA_SYMBOL_KIND_VARIABLE;
    if (ops_->executable_symbol_get_info(lookup.symbol, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind) !=
            HSA_STATUS_SUCCESS ||
        kind != HSA_SYMBOL_KIND_KERNEL)
        return HM_ENGINE_E_LOAD;

    if (ops_->executable_symbol_get_info(lookup.symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                         &info.kernel_object) != HSA_STATUS_SUCCESS ||
        !info.kernel_object ||
        ops_->executable_symbol_get_info(lookup.symbol,
                                         HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                                         &info.kernarg_size) != HSA_STATUS_SUCCESS ||
        ops_->executable_symbol_get_info(
            lookup.symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_ALIGNMENT,
            &info.kernarg_align) != HSA_STATUS_SUCCESS ||
        ops_->executable_symbol_get_info(lookup.symbol,
                                         HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                                         &info.group_size) != HSA_STATUS_SUCCESS ||
        ops_->executable_symbol_get_info(lookup.symbol,
                                         HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                                         &info.private_size) != HSA_STATUS_SUCCESS)
        return HM_ENGINE_E_LOAD;

    out = info;
    return HM_ENGINE_OK;
}

} // namespace hmrt
