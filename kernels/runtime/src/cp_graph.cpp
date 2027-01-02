#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>

namespace hmrt {

namespace {

constexpr const char *kCpTransferKdSymbol = "hm_aql_cp_transfer.kd";
constexpr const char *kDequantEngramKdSymbol = "hm_aql_dequant_engram.kd";

inline uint64_t *signal_u64_ptr(const AqlSignal &sig) {
    return reinterpret_cast<uint64_t *>(const_cast<hsa_signal_value_t *>(sig.value_ptr));
}

bool select_active_hip_agent(AqlAgentSelector &out) {
    out = {};
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) return false;

    int domain = 0, bus = 0, pci_dev = 0;
    if (hipDeviceGetAttribute(&domain, hipDeviceAttributePciDomainID, device) == hipSuccess &&
        hipDeviceGetAttribute(&bus, hipDeviceAttributePciBusId, device) == hipSuccess &&
        hipDeviceGetAttribute(&pci_dev, hipDeviceAttributePciDeviceId, device) == hipSuccess) {
        out.pci_domain = static_cast<uint32_t>(domain);
        out.pci_bus = static_cast<uint32_t>(bus);
        out.pci_device = static_cast<uint32_t>(pci_dev);
        out.has_pci = true;
    }

    hipUUID uuid{};
    if (hipDeviceGetUuid(&uuid, device) == hipSuccess) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::memcpy(out.uuid, "GPU-", 4);
        for (size_t i = 0; i < 8; ++i) {
            const uint8_t b = static_cast<uint8_t>(uuid.bytes[i]);
            out.uuid[4 + 2 * i] = kHex[b >> 4];
            out.uuid[5 + 2 * i] = kHex[b & 0xfu];
        }
        out.uuid[20] = '\0';
        out.has_uuid = true;
    }
    return out.has_pci || out.has_uuid;
}

} // namespace

CpProgram::CpProgram() {
    unsigned i = 0;
    calls[i++] = {kHidden, false};
    for (int layer = 0; layer < kLayers; ++layer) {
        if (is_engram_layer(layer)) {
            calls[i++] = {0, false, layer == 1 ? 0 : 1};
            calls[i++] = {5 * kHidden, true};
        }
        calls[i++] = {kHidden, false};
        calls[i++] = {kHidden, true};
    }
}

CpProgram::~CpProgram() {
    abort();
    for (auto &b : batches) b.clear();
    dynamic_batch.clear();
    if (aql) {
        aql->main_queue().abort_target = nullptr;
        aql->side_queue().abort_target = nullptr;
        /* Stop and destroy the queues before releasing signals or device memory
         * that queued packets may still reference. */
        aql->destroy_queues();
        aql->destroy_signal(inputs_ready);
        aql->destroy_signal(step_done_sig);
        for (unsigned i = 0; i < kCpOps; ++i) {
            aql->destroy_signal(acquired_sigs[i]);
            aql->destroy_signal(ready_sigs[i]);
            aql->destroy_signal(done_sigs[i]);
        }
        if (slots && slots_from_aql) aql->free_coherent(slots);
        aql->shutdown();
    }
    slots = nullptr;
    slots_from_aql = false;
    for (auto &c : calls) c.acquired = c.ready = c.done = nullptr;
}

hm_engine_status_t CpProgram::init_with_ops(const AqlAgentSelector &selector, const HsaOps &ops_in,
                                            uint32_t queue_size, size_t kernarg_bytes,
                                            bool create_side_queue) {
    if (aql) return HM_ENGINE_E_PROTOCOL;
    auto ctx = std::make_unique<AqlContext>();
    auto st = ctx->init(selector, ops_in, queue_size, kernarg_bytes, create_side_queue);
    if (st != HM_ENGINE_OK) return st;

    auto cleanup = [&]() {
        ctx->destroy_signal(step_done_sig);
        for (unsigned i = 0; i < kCpOps; ++i) {
            ctx->destroy_signal(acquired_sigs[i]);
            ctx->destroy_signal(ready_sigs[i]);
            ctx->destroy_signal(done_sigs[i]);
            calls[i].acquired = calls[i].ready = calls[i].done = nullptr;
        }
        if (slots && slots_from_aql) ctx->free_coherent(slots);
        slots = nullptr;
        slots_from_aql = false;
        ctx->shutdown();
    };

    st = ctx->resolve_kernel(kCpTransferKdSymbol, cp_transfer_kernel);
    if (st != HM_ENGINE_OK) {
        cleanup();
        return st;
    }
    st = ctx->resolve_kernel(kDequantEngramKdSymbol, dequant_engram_kernel);
    if (st != HM_ENGINE_OK) {
        cleanup();
        return st;
    }

    void *slot_mem = nullptr;
    st = ctx->alloc_coherent(sizeof(CpBuffers) * kCpOps, &slot_mem);
    if (st != HM_ENGINE_OK) {
        cleanup();
        return st;
    }
    slots = static_cast<CpBuffers *>(slot_mem);
    slots_from_aql = true;

    st = ctx->create_signal(1, /*gpu_only=*/false, /*need_value_ptr=*/false, step_done_sig);
    if (st != HM_ENGINE_OK) {
        cleanup();
        return st;
    }

    for (unsigned i = 0; i < kCpOps; ++i) {
        auto &c = calls[i];
        st = ctx->create_signal(0, /*gpu_only=*/true, /*need_value_ptr=*/true, done_sigs[i]);
        if (st != HM_ENGINE_OK) {
            cleanup();
            return st;
        }
        c.done = signal_u64_ptr(done_sigs[i]);
        if (!c.cols) continue;
        st = ctx->create_signal(0, /*gpu_only=*/true, /*need_value_ptr=*/true, acquired_sigs[i]);
        if (st != HM_ENGINE_OK) {
            cleanup();
            return st;
        }
        st = ctx->create_signal(1, /*gpu_only=*/false, /*need_value_ptr=*/true, ready_sigs[i]);
        if (st != HM_ENGINE_OK) {
            cleanup();
            return st;
        }
        c.acquired = signal_u64_ptr(acquired_sigs[i]);
        c.ready = signal_u64_ptr(ready_sigs[i]);
    }

    const size_t total_batches = batches.size() + 1u;
    // Keep the static reduction templates separate. Variable-width decode needs
    // the rest of the arena for the complete, step-specific compute dispatches.
    const size_t slice_cap = std::min<size_t>(kernarg_bytes / total_batches, 64u * 1024u)
                             & ~(kAqlKernargAlign - 1u);
    if (slice_cap < 4096u) {
        cleanup();
        return HM_ENGINE_E_CAPACITY;
    }
    for (size_t s = 0; s < batches.size(); ++s) {
        if (!ctx->bind_batch_arena(batches[s], s * slice_cap, slice_cap)) {
            cleanup();
            return HM_ENGINE_E_CAPACITY;
        }
    }
    if (!ctx->bind_batch_arena(dynamic_batch, batches.size() * slice_cap,
                               kernarg_bytes - batches.size() * slice_cap)) {
        cleanup();
        return HM_ENGINE_E_CAPACITY;
    }

    ctx->main_queue().abort_target = &aborted;
    if (ctx->has_side_queue()) ctx->side_queue().abort_target = &aborted;
    aql = std::move(ctx);
    return HM_ENGINE_OK;
}

hm_engine_status_t CpProgram::init() {
    AqlAgentSelector sel{};
    if (!select_active_hip_agent(sel)) return HM_ENGINE_E_HIP;

    /* Trigger lazy HIP code-object loading into the HSA loader without launching a kernel. */
    const void *cp_fn = nullptr;
    const void *engram_fn = nullptr;
    ops::aql_kernel_symbols(&cp_fn, &engram_fn);
    hipFuncAttributes attr{};
    if (!cp_fn || !engram_fn || hipFuncGetAttributes(&attr, cp_fn) != hipSuccess ||
        hipFuncGetAttributes(&attr, engram_fn) != hipSuccess)
        return HM_ENGINE_E_LOAD;

    auto status = init_with_ops(sel, default_hsa_ops());
    if (status != HM_ENGINE_OK) return status;
    dispatch.reserve();
    dynamic_batch.packets.reserve(aql->main_queue().handle->size);
    return aql->create_signal(0, true, true, inputs_ready);
}

AqlBatch *CpProgram::active_batch() {
    if (!capturing) return nullptr;
    if (building_dynamic) return &dynamic_batch;
    if (active_shape < batches.size()) return &batches[active_shape];
    return nullptr;
}

hm_engine_status_t CpProgram::begin_batch(unsigned shape, unsigned batch_rows) {
    if (!aql || capturing || !aql->main_queue().valid() || aql->has_fault() ||
        shape >= batches.size() || !batch_rows || batch_rows != kDecodeRows[shape])
        return HM_ENGINE_E_PROTOCOL;
    if (!batches[shape].clear()) return HM_ENGINE_E_PROTOCOL;
    active_shape = shape;
    building_dynamic = false;
    rows = batch_rows;
    cursor = 0;
    capturing = true;
    return HM_ENGINE_OK;
}

hm_engine_status_t CpProgram::begin_dynamic_batch(unsigned batch_rows) {
    if (!aql || capturing || !aql->main_queue().valid() || aql->has_fault() ||
        !batch_rows || batch_rows > kMaxRows)
        return HM_ENGINE_E_PROTOCOL;
    if (!dynamic_batch.clear()) return HM_ENGINE_E_PROTOCOL;
    active_shape = UINT32_MAX;
    dynamic_rows = batch_rows;
    building_dynamic = true;
    rows = batch_rows;
    cursor = 0;
    capturing = true;
    return HM_ENGINE_OK;
}

hm_engine_status_t CpProgram::end_batch(hm_engine_status_t status) {
    AqlBatch *batch = active_batch();
    capturing = false;
    active_shape = UINT32_MAX;
    building_dynamic = false;
    if (!batch) return HM_ENGINE_E_PROTOCOL;
    if (status != HM_ENGINE_OK) {
        (void)batch->clear();
        return status;
    }
    if (!aql->main_queue().valid() || batch->packets.size() + 1 >= aql->main_queue().handle->size) {
        (void)batch->clear();
        return HM_ENGINE_E_CAPACITY;
    }
    if (cursor != kCpOps ||
        !batch->add_barrier_and(/*barrier=*/true, HSA_FENCE_SCOPE_AGENT, HSA_FENCE_SCOPE_SYSTEM,
                                step_done_sig.handle)) {
        (void)batch->clear();
        return HM_ENGINE_E_PROTOCOL;
    }
    batch->finalized = true;
    return HM_ENGINE_OK;
}

hm_engine_status_t CpProgram::enqueue_kernel(const AqlKernelInfo &kernel, uint32_t blocks_x,
                                             uint32_t blocks_y, uint32_t blocks_z, uint16_t wg_x,
                                             uint16_t wg_y, uint16_t wg_z, uint32_t dynamic_lds,
                                             const void *explicit_args, size_t explicit_bytes,
                                             bool barrier, hsa_fence_scope_t acq,
                                             hsa_fence_scope_t rel, size_t *out_kernarg_offset) {
    AqlBatch *batch = active_batch();
    if (!batch) return HM_ENGINE_E_PROTOCOL;
    return batch->add_kernel(kernel, blocks_x, blocks_y, blocks_z, wg_x, wg_y, wg_z, dynamic_lds,
                             explicit_args, explicit_bytes, barrier, acq, rel, {0},
                             out_kernarg_offset)
               ? HM_ENGINE_OK
               : HM_ENGINE_E_HIP;
}

hm_engine_status_t CpProgram::wait_engram(Engine &, int layer, const uint64_t **guard) {
    AqlBatch *batch = active_batch();
    if (!batch || !guard || cursor >= kCpOps || calls[cursor].engram != layer)
        return HM_ENGINE_E_PROTOCOL;
    const unsigned i = cursor++;
    *guard = calls[i].done;
    /* Masked GTE releases on both ticket == 1 and HM_RDMA_SIGNAL_ERROR (-1 & INT64_MAX == INT64_MAX).
     * The immediately following hm_aql_dequant_engram kernel checks exact valid_signal(seen, 1). */
    return batch->add_barrier_value(done_sigs[i].handle, 1, HSA_SIGNAL_CONDITION_GTE,
                                    kAqlBarrierErrorMask, /*barrier=*/true,
                                    HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_AGENT)
               ? HM_ENGINE_OK
               : HM_ENGINE_E_HIP;
}

hm_engine_status_t CpProgram::enqueue_dequant_engram(Engine &e, const uint8_t *payload,
                                                     uint16_t *out, uint32_t count,
                                                     const DecodeState *decode, unsigned layer,
                                                     const uint64_t *guard) {
    AqlBatch *batch = active_batch();
    if (!batch || !count || !out || (!decode && !payload) || !guard || layer >= 2)
        return HM_ENGINE_E_PROTOCOL;
    AqlDequantEngramArgs args{payload, out, decode, layer, 0u, guard, e.device_error};
    return batch->add_kernel(dequant_engram_kernel, count, 1u, 1u, 256u, 1u, 1u, 0u, &args,
                             sizeof(args), /*barrier=*/true, HSA_FENCE_SCOPE_AGENT,
                             HSA_FENCE_SCOPE_AGENT)
               ? HM_ENGINE_OK
               : HM_ENGINE_E_HIP;
}

hm_engine_status_t CpProgram::reduce(Engine &e, const void *input, uint16_t *output,
                                     unsigned count, bool fp32) {
    AqlBatch *batch = active_batch();
    if (!batch || cursor >= kCpOps || !input || !output) return HM_ENGINE_E_PROTOCOL;
    const unsigned i = cursor++;
    auto &c = calls[i];
    if (!c.cols || c.cols * rows != count || c.fp32 != fp32) return HM_ENGINE_E_PROTOCOL;

    const unsigned tx_bytes = count * (fp32 ? 4u : 2u);
    const unsigned rx_bytes = count * 2u;
    if ((tx_bytes % 16u) != 0u || (rx_bytes % 16u) != 0u) return HM_ENGINE_E_PROTOCOL;
    const uint32_t tx_words = tx_bytes / 16u;
    const uint32_t rx_words = rx_bytes / 16u;
    const uint32_t tx_blocks = (tx_words + 255u) / 256u;
    const uint32_t rx_blocks = (rx_words + 255u) / 256u;

    AqlCpTransferArgs tx_args{slots + i, c.acquired, input, nullptr, tx_words, 0u, e.device_error};
    AqlCpTransferArgs rx_args{slots + i, c.done, nullptr, output, rx_words, 0u, e.device_error};

    /* 1. Wait for CPU RDMA worker to acquire TX slot and populate slots[i]. */
    if (!batch->add_barrier_value(acquired_sigs[i].handle, 1, HSA_SIGNAL_CONDITION_GTE,
                                  kAqlBarrierErrorMask, /*barrier=*/true, HSA_FENCE_SCOPE_SYSTEM,
                                  HSA_FENCE_SCOPE_AGENT))
        return HM_ENGINE_E_HIP;
    /* 2. Copy GPU partials into RDMA TX slot; system-release + completion_signal decrements ready_sig 1->0. */
    if (!batch->add_kernel(cp_transfer_kernel, tx_blocks, 1u, 1u, 256u, 1u, 1u, 0u, &tx_args,
                           sizeof(tx_args), /*barrier=*/true, HSA_FENCE_SCOPE_AGENT,
                           HSA_FENCE_SCOPE_SYSTEM, ready_sigs[i].handle))
        return HM_ENGINE_E_HIP;
    /* 3. Wait for RDMA collective completion with system-scope acquire. */
    if (!batch->add_barrier_value(done_sigs[i].handle, 1, HSA_SIGNAL_CONDITION_GTE,
                                  kAqlBarrierErrorMask, /*barrier=*/true, HSA_FENCE_SCOPE_SYSTEM,
                                  HSA_FENCE_SCOPE_AGENT))
        return HM_ENGINE_E_HIP;
    /* 4. Copy RDMA result back into output buffer (exact valid_signal guard inside kernel). */
    if (!batch->add_kernel(cp_transfer_kernel, rx_blocks, 1u, 1u, 256u, 1u, 1u, 0u, &rx_args,
                           sizeof(rx_args), /*barrier=*/true, HSA_FENCE_SCOPE_AGENT,
                           HSA_FENCE_SCOPE_AGENT))
        return HM_ENGINE_E_HIP;
    return HM_ENGINE_OK;
}

void CpProgram::fail_signals(unsigned from_op) {
    for (unsigned i = from_op; i < kCpOps; ++i) {
        auto &c = calls[i];
        if (aql) {
            if (acquired_sigs[i].valid()) aql->signal_store_release(acquired_sigs[i], kAqlSignalFault);
            if (ready_sigs[i].valid()) aql->signal_store_release(ready_sigs[i], kAqlSignalFault);
            if (done_sigs[i].valid()) aql->signal_store_release(done_sigs[i], kAqlSignalFault);
        } else {
            if (c.acquired) __atomic_store_n(c.acquired, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
            if (c.done) __atomic_store_n(c.done, HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
        }
    }
}

void CpProgram::abort() {
    aborted.store(true, std::memory_order_release);
    fail_signals(0u);
    if (aql && step_done_sig.valid()) aql->signal_store_release(step_done_sig, kAqlSignalFault);
}

hm_engine_status_t CpProgram::progress(Engine &e) {
    auto fail = [&](unsigned i, hm_engine_status_t status) {
        e.fabric_fatal = true;
        fail_signals(i);
        return status;
    };
    for (unsigned i = 0; i < kCpOps; ++i) {
        if (aborted.load(std::memory_order_acquire) || (aql && aql->has_fault()))
            return fail(i, HM_ENGINE_E_HIP);
        auto &c = calls[i];
        if (!c.cols) {
            const bool ok = prefetch && (aql ? prefetch->wait_bounded(c.engram, rows, timeout_ms, &aborted)
                                             : prefetch->wait(c.engram, rows));
            if (!ok) return fail(i, HM_ENGINE_E_LOAD);
            if (aql) aql->signal_store_release(done_sigs[i], 1);
            else __atomic_store_n(c.done, 1, __ATOMIC_RELEASE);
            continue;
        }
        hm_rdma_collective_t wire{};
        const unsigned elems = rows * c.cols;
        const auto mode = bf16_mode(elems, c.fp32);
        if (hm_rdma_engine_acquire_ex(e.fabric.rdma, elems * 4u, mode, 0, 0, 0, &wire) !=
            HM_TRANSPORT_OK)
            return fail(i, HM_ENGINE_E_RDMA);
        auto *result = hm_rdma_collective_result_storage(e.fabric.rdma, &wire);
        if (!wire.tx || !result || wire.input_bytes != elems * (c.fp32 ? 4u : 2u) ||
            wire.input_dtype != (c.fp32 ? HM_RDMA_DTYPE_FP32 : HM_RDMA_DTYPE_BF16) ||
            wire.output_bytes != elems * 2u || wire.output_dtype != HM_RDMA_DTYPE_BF16)
            return fail(i, HM_ENGINE_E_PROTOCOL);
        slots[i] = {wire.tx, result};
        if (aql) {
            aql->signal_store_release(acquired_sigs[i], 1);
            hsa_signal_value_t seen = 1;
            if (!aql->signal_wait_bounded(ready_sigs[i], HSA_SIGNAL_CONDITION_NE, 1, timeout_ms,
                                          &aborted, &seen) ||
                seen != 0)
                return fail(i, HM_ENGINE_E_HIP);
        } else {
            __atomic_store_n(c.acquired, 1, __ATOMIC_RELEASE);
            if (!wait_ready(c.ready, 1, &aborted, timeout_ms) ||
                !valid_signal(__atomic_load_n(c.ready, __ATOMIC_ACQUIRE), 1))
                return fail(i, HM_ENGINE_E_HIP);
        }
        if (hm_rdma_allreduce_signal(e.fabric.rdma, &wire, c.done, 1) != HM_TRANSPORT_OK ||
            !valid_signal(__atomic_load_n(c.done, __ATOMIC_ACQUIRE), 1) || wire.result != result)
            return fail(i, HM_ENGINE_E_RDMA);
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t CpProgram::replay_batch(Engine &e, AqlBatch &batch, unsigned batch_rows,
                                           EngramPrefetch::Job &job) {
    using Worker = Engine::PrefillWorker;
    auto &w = e.worker;
    if (!aql || !aql->main_queue().valid() || aql->has_fault() || !batch.ready() ||
        batch.in_flight || e.fabric_slots < 2 || !w.thread.joinable() ||
        w.state.load() != Worker::Idle)
        return HM_ENGINE_E_PROTOCOL;

    // Publish the HIP row metadata and page-table writes to the first AQL
    // barrier. The final SYSTEM completion orders the HIP head and arena reuse.
    if (&batch == &dynamic_batch && inputs_ready.valid()) {
        aql->signal_store_release(inputs_ready, 0);
        if (!ops::signal_seq(e.stream, signal_u64_ptr(inputs_ready), 1)) return HM_ENGINE_E_HIP;
    }
    rows = batch_rows;
    prefetch = &job;
    aborted.store(false, std::memory_order_release);

    aql->signal_store_release(step_done_sig, 1);
    for (unsigned i = 0; i < kCpOps; ++i) {
        aql->signal_store_release(done_sigs[i], 0);
        if (calls[i].cols) {
            aql->signal_store_release(acquired_sigs[i], 0);
            aql->signal_store_release(ready_sigs[i], 1);
        }
    }

    batch.in_flight = true;
    aql->main_queue().active_wake_signal.store(step_done_sig.handle.handle,
                                               std::memory_order_release);
    w.state.store(Worker::Graph);
    w.state.notify_one();

    hm_engine_status_t submit_status =
        aql->main_queue().submit_batch(batch.packets, timeout_ms, &aborted);
    if (submit_status != HM_ENGINE_OK) {
        abort();
    }

    w.state.wait(Worker::Graph);
    hm_engine_status_t worker_status = w.status;
    w.state.store(Worker::Idle);
    w.state.notify_one();

    hm_engine_status_t gpu_status = submit_status;
    if (submit_status == HM_ENGINE_OK) {
        hsa_signal_value_t step_seen = 1;
        /* Even if worker_status failed, it published HM_RDMA_SIGNAL_ERROR to all
         * remaining barriers so the GPU AQL stream must drain to step_done_sig == 0. */
        const bool drained = aql->signal_wait_bounded(step_done_sig, HSA_SIGNAL_CONDITION_NE, 1,
                                                      timeout_ms, nullptr, &step_seen);
        if (!drained || step_seen != 0 || aql->has_fault()) {
            aql->main_queue().inactivate();
            gpu_status = HM_ENGINE_E_HIP;
        }
    }

    aql->main_queue().active_wake_signal.store(0, std::memory_order_release);
    batch.in_flight = false;

    hm_engine_status_t status =
        submit_status != HM_ENGINE_OK ? submit_status
                                      : (worker_status != HM_ENGINE_OK ? worker_status : gpu_status);
    if (status != HM_ENGINE_OK) e.fabric_fatal = true;
    return status;
}

hm_engine_status_t CpProgram::replay(Engine &e, unsigned shape, EngramPrefetch::Job &job) {
    if (shape >= batches.size()) return HM_ENGINE_E_PROTOCOL;
    return replay_batch(e, batches[shape], kDecodeRows[shape], job);
}

hm_engine_status_t CpProgram::replay_dynamic(Engine &e, unsigned batch_rows,
                                             EngramPrefetch::Job &job) {
    if (!batch_rows || batch_rows > kMaxRows || batch_rows != dynamic_rows) return HM_ENGINE_E_PROTOCOL;
    return replay_batch(e, dynamic_batch, batch_rows, job);
}

} // namespace hmrt
