#include "runtime_internal.hpp"
#include <chrono>
#include <cstdio>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <hip/hip_runtime.h>

namespace hmrt {

static constexpr uint32_t kChunkElems = kRdmaMaxPayload / 4;
static constexpr size_t kPrefillModeBytes = 65536;

static hm_engine_status_t map_t_at(hm_transport_status_t st, const char *where, uint32_t bytes,
                                   uint32_t mode) {
    if (__builtin_expect(st == HM_TRANSPORT_OK, 1)) return HM_ENGINE_OK;
    std::fprintf(stderr, "halomesh_runtime: rdma %s failed: tst=%d bytes=%u mode=%u\n", where,
                 int(st), bytes, mode);
    return HM_ENGINE_E_RDMA;
}

using Worker = Engine::PrefillWorker;

bool sync_producer(Engine &e, unsigned count) {
    if (e.gpu_spin_sync && e.rdma_zero_copy && e.gpu_sync_flag && count <= 65536) {
        using Clock = std::chrono::steady_clock;
        const auto seq = ++e.gpu_sync_seq;
        if (!ops::signal_seq(e.stream,e.gpu_sync_flag,seq)) return false;
        const auto deadline = Clock::now()+std::chrono::milliseconds(20);
        do {
            for (unsigned i = 0; i < 64; ++i) {
                if (__atomic_load_n(e.gpu_sync_flag,__ATOMIC_ACQUIRE) == seq) return true;
#if defined(__x86_64__)
                _mm_pause();
#endif
            }
        } while (Clock::now() < deadline);
        ++e.gpu_sync_timeouts;
    }
    return hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) == hipSuccess;
}

static hm_engine_status_t take_slot(Engine &e, uint32_t payload, uint32_t mode,
                                    hm_rdma_collective_t &c) {
    auto status = hm_rdma_engine_acquire_ex(e.fabric.rdma, payload, mode, 0, 0, 0, &c);
    return map_t_at(status, "acquire", payload, mode);
}

static hm_engine_status_t acquire(Engine &e, uint32_t payload, uint32_t mode,
                                  hm_rdma_collective_t &c, bool overlap = false) {
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    auto pending = drain_reduction(e);
    if (pending != HM_ENGINE_OK) return pending;
    if (e.consuming) {
        if (hipEventSynchronize(static_cast<hipEvent_t>(e.consumed)) != hipSuccess)
            return HM_ENGINE_E_HIP;
        e.consuming = false;
    }
    if (!overlap) return take_slot(e, payload, mode, c);
    auto &w = e.worker;
    if (!w.thread.joinable()) return HM_ENGINE_E_PROTOCOL;
    w.collective.payload_bytes = payload;
    w.collective.mode = mode;
    w.state.store(Worker::Acquire);
    w.state.notify_one();
    w.state.wait(Worker::Acquire);
    c = w.collective;
    w.state.store(Worker::Idle);
    w.state.notify_one();
    return w.status;
}

static hm_engine_status_t run(Engine &e, hm_rdma_collective_t &c) {
    hm_transport_status_t st = hm_rdma_engine_allreduce(e.fabric.rdma, &c);
    return __builtin_expect(st == HM_TRANSPORT_OK, 1)
               ? HM_ENGINE_OK
               : map_t_at(st, "allreduce", c.payload_bytes, c.mode);
}

hm_engine_status_t record_consumed(Engine &e) {
    if (hipEventRecord(static_cast<hipEvent_t>(e.consumed), static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    e.consuming = true;
    return HM_ENGINE_OK;
}

static hm_engine_status_t copy_result(Engine &e, const hm_rdma_collective_t &c, void *dst,
                                      size_t bytes, uint32_t type) {
    if (!c.result || c.output_bytes < bytes || c.output_dtype != type) return HM_ENGINE_E_PROTOCOL;
    if (hipMemcpyAsync(dst, c.result, bytes, e.rdma_zero_copy ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice,
                       static_cast<hipStream_t>(e.stream)) != hipSuccess) return HM_ENGINE_E_HIP;
    return record_consumed(e);
}

void start_prefill_worker(Engine &e) {
    auto &w = e.worker;
    w.thread = std::thread([&e, &w] {
        for (;;) {
            auto state = w.state.load();
            if (state == Worker::Stop) return;
            if (state == Worker::Acquire) {
                w.status = take_slot(e, w.collective.payload_bytes, w.collective.mode, w.collective);
            } else if (state == Worker::Posted) {
                // Only wait for this producer. The next microbatch can already be queued.
                w.status = hipEventSynchronize(static_cast<hipEvent_t>(e.produced)) == hipSuccess
                               ? run(e, w.collective) : HM_ENGINE_E_HIP;
            } else {
                w.state.wait(state);
                continue;
            }
            w.state.store(Worker::Complete);
            w.state.notify_one();
        }
    });
}

hm_engine_status_t drain_reduction(Engine &e) {
    auto &w = e.worker;
    if (w.state.load() == Worker::Idle) return HM_ENGINE_OK;
    w.state.wait(Worker::Posted);
    auto status = w.status;
    if (status == HM_ENGINE_OK)
        status = copy_result(e, w.collective, w.dest, w.collective.payload_bytes / 2,
                             HM_RDMA_DTYPE_BF16);
    w.state.store(Worker::Idle);
    w.state.notify_one();
    return status;
}

void stop_prefill_worker(Engine &e) {
    auto &w = e.worker;
    if (!w.thread.joinable()) return;
    (void)drain_reduction(e);
    w.state.store(Worker::Stop);
    w.state.notify_one();
    w.thread.join();
    w.state.store(Worker::Idle);
}

hm_engine_status_t OutputReduction::begin(Engine &e, uint32_t count, bool fp32, bool overlap) {
    if (count > kChunkElems) return overlap ? HM_ENGINE_E_CAPACITY : HM_ENGINE_OK;
    if (overlap) {
        deferred_count = count;
        deferred_fp32 = fp32;
        return HM_ENGINE_OK;
    }
    return reserve(e, count, fp32, false);
}

hm_engine_status_t OutputReduction::reserve(Engine &e, uint32_t count, bool fp32, bool overlap) {
    auto st = acquire(e, count * 4, bf16_mode(count, fp32), slot, overlap);
    if (st != HM_ENGINE_OK) return st;
    if (!slot.tx || slot.input_bytes != count * (fp32 ? 4u : 2u) ||
        slot.input_dtype != (fp32 ? HM_RDMA_DTYPE_FP32 : HM_RDMA_DTYPE_BF16) ||
        slot.output_bytes != count * 2 || slot.output_dtype != HM_RDMA_DTYPE_BF16)
        return HM_ENGINE_E_PROTOCOL;
    mapped = e.rdma_zero_copy;
    return HM_ENGINE_OK;
}

hm_engine_status_t OutputReduction::finish(Engine &e, const void *input, uint16_t *output,
                                            const uint16_t **direct) {
    // Split producers are already queued on this stream when acquire drains the other batch.
    if (deferred_count) {
        auto st = reserve(e, deferred_count, deferred_fp32, true);
        if (st != HM_ENGINE_OK) return st;
    }
    if ((!mapped || deferred_count) &&
        hipMemcpyAsync(slot.tx, input, slot.input_bytes,
                       mapped ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost,
                       static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (!direct) {
        if (hipEventRecord(static_cast<hipEvent_t>(e.produced), static_cast<hipStream_t>(e.stream)) != hipSuccess)
            return HM_ENGINE_E_HIP;
        e.worker.dest = output;
        e.worker.collective = slot;
        e.worker.state.store(Worker::Posted);
        e.worker.state.notify_one();
        return HM_ENGINE_OK;
    }
    if (!sync_producer(e,slot.payload_bytes/4)) return HM_ENGINE_E_HIP;
    auto st = run(e, slot);
    if (st != HM_ENGINE_OK) return st;
    if (!slot.result || slot.output_dtype != HM_RDMA_DTYPE_BF16 ||
        slot.output_bytes != slot.payload_bytes / 2) return HM_ENGINE_E_PROTOCOL;
    if (!mapped) {
        *direct = output;
        return copy_result(e, slot, output, slot.output_bytes, HM_RDMA_DTYPE_BF16);
    }
    *direct = static_cast<const uint16_t *>(slot.result);
    return HM_ENGINE_OK;
}

template<class Input, class Output>
static hm_engine_status_t reduce(Engine &e, const Input *src, Output *dst, uint32_t count) {
    hipStream_t stream = static_cast<hipStream_t>(e.stream);
    for (uint32_t off = 0; off < count; off += kChunkElems) {
        uint32_t n = std::min(kChunkElems, count - off);
        uint32_t pad = (n + 31u) & ~31u;
        uint32_t mode;
        if constexpr (sizeof(Output) == 2) mode = bf16_mode(n, sizeof(Input) == 4);
        else if constexpr (sizeof(Input) == 2) mode = HM_RDMA_MODE_ONE_ROUND_BF16;
        else mode = n * 4 >= kPrefillModeBytes ? HM_RDMA_MODE_TWO_ROUND_FP32 : HM_RDMA_MODE_ONE_ROUND_FP32;
        hm_rdma_collective_t c{};
        auto st = acquire(e, pad * 4, mode, c);
        if (st != HM_ENGINE_OK) return st;
        if (hipMemcpyAsync(c.tx, src + off, n * sizeof(Input),
                           e.rdma_zero_copy ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost, stream) != hipSuccess ||
            !sync_producer(e,n)) return HM_ENGINE_E_HIP;
        if (pad > n) std::memset(static_cast<Input *>(c.tx) + n, 0, (pad - n) * sizeof(Input));
        st = run(e, c);
        if (st != HM_ENGINE_OK) return st;
        st = copy_result(e, c, dst + off, n * sizeof(Output),
                         sizeof(Output) == 2 ? HM_RDMA_DTYPE_BF16 : HM_RDMA_DTYPE_FP32);
        if (st != HM_ENGINE_OK) return st;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t allreduce_f32(Engine &e, float *dev, uint32_t count) {
    return reduce(e, dev, dev, count);
}
hm_engine_status_t allreduce_f32_to_bf16(Engine &e, const float *dev, uint16_t *out, uint32_t count) {
    return reduce(e, dev, out, count);
}
hm_engine_status_t allreduce_bf16_to_f32(Engine &e, const uint16_t *dev, float *out, uint32_t count) {
    return reduce(e, dev, out, count);
}
hm_engine_status_t allreduce_bf16_inplace(Engine &e, uint16_t *dev, uint32_t count, uint16_t *out) {
    return reduce(e, dev, out ? out : dev, count);
}

hm_engine_status_t allgather_rows_f32(Engine &e, const float *local, uint32_t local_rows,
                                      uint32_t cols, uint32_t row_off, uint32_t total_rows,
                                      float *full) {
    ops::fill_zero(full, size_t(total_rows) * cols * 4);
    if (local_rows)
        ops::copy_cols_f32(local, local_rows, cols, 0, cols, full + size_t(row_off) * cols);
    return allreduce_f32(e, full, total_rows * cols);
}

hm_engine_status_t allgather_bf16_from_slice(Engine &e, const uint16_t *local, uint32_t local_elems,
                                             uint32_t elem_off, uint32_t total_elems,
                                             uint16_t *full) {
    ops::fill_zero(full, size_t(total_elems) * 2);
    if (local_elems)
        hipMemcpyAsync(full + elem_off, local, size_t(local_elems) * 2, hipMemcpyDeviceToDevice,
                       static_cast<hipStream_t>(e.stream));
    return allreduce_bf16_inplace(e, full, total_elems, full);
}

hm_engine_status_t broadcast_words(Engine &e, uint32_t *words, uint32_t n_words, bool is_rank0) {
    const uint32_t chunk_words = 262144; /* 2 MB of floats */
    for (uint32_t off = 0; off < n_words; off += chunk_words) {
        uint32_t n = std::min(chunk_words, n_words - off);
        uint32_t floats = n * 2;
        uint32_t pad = (floats + 31u) & ~31u;
        hm_rdma_collective_t c{};
        hm_engine_status_t st = acquire(e, pad * 4u, HM_RDMA_MODE_ONE_ROUND_FP32, c);
        if (st != HM_ENGINE_OK) return st;
        float *tx = static_cast<float *>(c.tx);
        if (is_rank0) {
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t w = words[off + i];
                tx[2 * i] = float(w & 0xffffu);
                tx[2 * i + 1] = float(w >> 16);
            }
        } else {
            std::memset(tx, 0, size_t(floats) * 4);
        }
        std::memset(tx + floats, 0, size_t(pad - floats) * 4);
        st = run(e, c);
        if (st != HM_ENGINE_OK) return st;
        if (!is_rank0) {
            const float *rx = static_cast<const float *>(c.result);
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t lo = uint32_t(rx[2 * i]) & 0xffffu;
                uint32_t hi = uint32_t(rx[2 * i + 1]) & 0xffffu;
                words[off + i] = lo | (hi << 16);
            }
        }
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t broadcast_bf16(Engine &e, uint16_t *dev_vals, uint32_t count) {
    ops::set_ctx(e.stream, e.device_error);
    if (e.cfg.rank != 0) ops::fill_zero(dev_vals, size_t(count) * 2);
    return allreduce_bf16_inplace(e, dev_vals, count);
}

hm_engine_status_t broadcast_f32(Engine &e, float *dev_vals, uint32_t count) {
    for (uint32_t off = 0; off < count; off += kChunkElems) {
        uint32_t n = std::min<uint32_t>(kChunkElems, count - off);
        uint32_t pad = (n + 31u) & ~31u;
        hm_rdma_collective_t c{};
        hm_engine_status_t st = acquire(e, pad * 4u, HM_RDMA_MODE_ONE_ROUND_FP32, c);
        if (st != HM_ENGINE_OK) return st;
        if (e.cfg.rank == 0) {
            if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess)
                return HM_ENGINE_E_HIP;
            if (hipMemcpy(c.tx, dev_vals + off, size_t(n) * 4, hipMemcpyDeviceToHost) != hipSuccess)
                return HM_ENGINE_E_HIP;
        } else {
            std::memset(c.tx, 0, size_t(pad) * 4);
        }
        if (pad > n)
            std::memset(static_cast<uint8_t *>(c.tx) + size_t(n) * 4, 0, size_t(pad - n) * 4);
        st = run(e, c);
        if (st != HM_ENGINE_OK) return st;
        if (hipMemcpy(dev_vals + off, c.result, size_t(n) * 4, hipMemcpyHostToDevice) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t gather_full_logits(Engine &e, const float *local_dev, uint32_t n_local,
                                      uint32_t col_off, float *host_full) {
    uint32_t pad = (kVocab + 31u) & ~31u;
    hm_rdma_collective_t c{};
    hm_engine_status_t st = acquire(e, pad * 4u, HM_RDMA_MODE_ONE_ROUND_FP32, c);
    if (st != HM_ENGINE_OK) return st;
    if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    std::memset(c.tx, 0, size_t(pad) * 4);
    if (n_local) {
        if (hipMemcpy(static_cast<uint8_t *>(c.tx) + size_t(col_off) * 4, local_dev,
                      size_t(n_local) * 4, hipMemcpyDeviceToHost) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    hm_transport_status_t tst = hm_rdma_engine_allreduce(e.fabric.rdma, &c);
    if (__builtin_expect(tst != HM_TRANSPORT_OK, 0))
        return map_t_at(tst, "gather_logits", c.payload_bytes, c.mode);
    std::memcpy(host_full, c.result, size_t(kVocab) * 4);
    return HM_ENGINE_OK;
}

hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout_ns) {
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    hm_transport_status_t st = hm_rdma_engine_exchange_inline(e.fabric.rdma, &ex, timeout_ns);
    if (__builtin_expect(st != HM_TRANSPORT_OK, 0))
        return map_t_at(st, "exchange_inline", ex.length, 0);
    return HM_ENGINE_OK;
}

hm_engine_status_t inline_pick_batch(Engine &e, const float *scores, const uint32_t *tokens,
                                     uint32_t count, uint32_t *chosen) {
    hm_rdma_inline_exchange_t ex{};
    for (uint32_t off = 0; off < count;) {
        const uint32_t n = std::min(kInlinePicks, count - off);
        ex.length = n * HM_RDMA_SAMPLE12_BYTES;
        for (uint32_t i = 0; i < n; ++i)
            hm_rdma_pack_gumbel12(scores[off + i], tokens[off + i], ex.local + i * HM_RDMA_SAMPLE12_BYTES);
        auto st = exchange_inline(e, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t i = 0; i < n; ++i) {
            double best = scores[off + i];
            uint32_t winner = tokens[off + i];
            for (const auto &peer : ex.peer) {
                double score;
                uint32_t token;
                hm_rdma_unpack_gumbel12(peer + i * HM_RDMA_SAMPLE12_BYTES, &score, &token);
                if (score > best || (score == best && token < winner)) {
                    best = score;
                    winner = token;
                }
            }
            chosen[off + i] = winner;
        }
        off += n;
    }
    return HM_ENGINE_OK;
}

void clear_device_error(Engine &e) {
    if (e.device_error_mapped && e.device_error_host) {
        __atomic_store_n(e.device_error_host, 0u, __ATOMIC_RELEASE);
    } else if (e.device_error && e.stream) {
        (void)hipMemsetAsync(e.device_error, 0, 4, static_cast<hipStream_t>(e.stream));
    }
}

hm_engine_status_t check_device_error(Engine &e) {
    if (!e.device_error) return HM_ENGINE_OK;
    if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    uint32_t err = 0;
    if (e.device_error_mapped && e.device_error_host) {
        err = __atomic_load_n(e.device_error_host, __ATOMIC_ACQUIRE);
    } else {
        if (hipMemcpy(&err, e.device_error, 4, hipMemcpyDeviceToHost) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    return err == 0 ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

} // namespace hmrt
