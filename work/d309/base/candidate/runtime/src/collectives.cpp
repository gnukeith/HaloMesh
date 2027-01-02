#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "engram_allgather.hpp"
#include "worker_command.hpp"
#include <chrono>
#include <cmath>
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

bool RawGather::layout(ShardSplit split, unsigned rank, unsigned rows, unsigned local_cols,
                       unsigned col_off, unsigned total, unsigned elem_bytes) {
    if (rank >= 3 || !rows || !total || rows > kAttnBatchRows || total > kGatherBytes ||
        (elem_bytes != 2 && elem_bytes != 4) || size_t(rows)*total*elem_bytes > kGatherBytes ||
        (split == ShardSplit::Kv && total != kKVDim) ||
        (split == ShardSplit::Block32 && total%32)) return false;
    int sizes[3];
    if (split == ShardSplit::Rows) {
        for (unsigned r = 0; r < 3; ++r) sizes[r] = total/3 + unsigned(r < total%3);
    } else if (split == ShardSplit::Block32) {
        split32_extents(total,sizes);
    } else {
        int q[3];
        split32_extents(kQLora,q);
        split32_extents(kQLora+kKVDim,sizes);
        for (unsigned r = 0; r < 3; ++r) sizes[r] -= q[r];
    }
    size_t stride = size_t(rows)*elem_bytes, cursor = 0;
    for (unsigned r = 0; r < 3; ++r) {
        offsets[r] = cursor;
        bytes[r] = stride*sizes[r];
        cursor += bytes[r];
    }
    return offsets[rank] == stride*col_off && bytes[rank] == stride*local_cols;
}

static hm_engine_status_t retire_next_slot(Engine &e);

static hm_engine_status_t gather_bytes(Engine &e, const RawGather &g) {
    if (!e.pipe) {
        auto st = retire_next_slot(e);
        if (st != HM_ENGINE_OK) return st;
    }
    auto rc = hm_rdma_allgather_bytes(e.fabric.rdma,0,g.offsets,g.bytes,
                                       g.buffer+g.offsets[e.cfg.rank],g.buffer);
    return map_t_at(rc,"allgather",g.bytes[e.cfg.rank],0);
}

bool wait_ready(const uint64_t *signal, uint64_t ticket, const std::atomic<bool> *abort,
                const std::atomic<bool> *abort2) {
    using Clock = std::chrono::steady_clock;
    auto deadline = Clock::now()+std::chrono::seconds(30);
    do {
        for (unsigned spin = 0; spin < 256; ++spin) {
            auto seen = __atomic_load_n(signal,__ATOMIC_ACQUIRE);
            if (seen >= ticket) return seen != HM_RDMA_SIGNAL_ERROR;
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
    } while ((!abort || !abort->load(std::memory_order_acquire)) &&
             (!abort2 || !abort2->load(std::memory_order_acquire)) &&
             Clock::now() < deadline);
    return false;
}

static hm_engine_status_t run_pipe(Engine &e, PipeJob job, hm_rdma_collective_t &c) {
    auto &f = *job.signals;
    auto st = HM_ENGINE_E_HIP;
    if (!e.worker.stop_requested.load(std::memory_order_acquire) &&
        wait_ready(&f.produced,job.ticket,&e.fabric_fatal,&e.worker.stop_requested) &&
        !e.worker.stop_requested.load(std::memory_order_acquire) &&
        valid_signal(__atomic_load_n(&f.produced,__ATOMIC_ACQUIRE),job.ticket)) {
        if (!job.gather.buffer) {
            if (job.input < c.input_bytes)
                std::memset(static_cast<uint8_t *>(c.tx)+job.input,0,c.input_bytes-job.input);
            auto *result = hm_rdma_collective_result_storage(e.fabric.rdma,&c);
            auto rc = hm_rdma_allreduce_signal(e.fabric.rdma,&c,&f.done,job.ticket);
            st = map_t_at(rc,"allreduce_signal",c.payload_bytes,c.mode);
            if (st == HM_ENGINE_OK && result && result == c.result &&
                valid_signal(__atomic_load_n(&f.done,__ATOMIC_ACQUIRE),job.ticket)) return st;
            // Release the GPU wait even for a missing or stale transport signal.
            st = HM_ENGINE_E_RDMA;
        } else {
            st = gather_bytes(e,job.gather);
        }
    } else {
        auto seen = __atomic_load_n(&f.produced,__ATOMIC_ACQUIRE);
        std::fprintf(stderr,
                     "halomesh_runtime: pipe produced wait failed ticket=%llu seen=%llu fatal=%d\n",
                     static_cast<unsigned long long>(job.ticket),
                     static_cast<unsigned long long>(seen),
                     int(e.fabric_fatal.load(std::memory_order_acquire)));
    }
    if (st != HM_ENGINE_OK) e.fabric_fatal.store(true,std::memory_order_release);
    __atomic_store_n(&f.done,st == HM_ENGINE_OK ? job.ticket : HM_RDMA_SIGNAL_ERROR,__ATOMIC_RELEASE);
    return st;
}

static void mark_retired_through(Engine &e, uint64_t gen) {
    if (gen > e.retired_consume_gen) e.retired_consume_gen = gen;
    if (e.retired_consume_gen >= e.consume_gen && e.consume_gen > 0) e.consuming = false;
}

static bool sync_producer_impl(Engine &e, unsigned count, bool *mirrored) {
    if (mirrored) *mirrored = false;
    const uint64_t gen_before = e.consume_gen;
    if (e.gpu_spin_sync && e.rdma_zero_copy && e.gpu_sync_flag && count <= 65536) {
        using Clock = std::chrono::steady_clock;
        const auto seq = ++e.gpu_sync_seq;
        if (!ops::signal_seq(e.stream, e.gpu_sync_flag, seq,
                             mirrored ? e.device_error : nullptr,
                             mirrored ? e.device_error_mirror : nullptr))
            return false;
        const auto deadline = Clock::now()+std::chrono::milliseconds(20);
        do {
            for (unsigned i = 0; i < 64; ++i) {
                if (__atomic_load_n(e.gpu_sync_flag,__ATOMIC_ACQUIRE) == seq) {
                    if (mirrored && e.device_error_mirror) *mirrored = true;
                    mark_retired_through(e, gen_before);
                    return true;
                }
#if defined(__x86_64__)
                _mm_pause();
#endif
            }
        } while (Clock::now() < deadline);
        ++e.gpu_sync_timeouts;
    }
    if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess) return false;
    mark_retired_through(e, gen_before);
    return true;
}

bool sync_producer(Engine &e, unsigned count) {
    return sync_producer_impl(e, count, nullptr);
}

hm_engine_status_t retire_all_consumed(Engine &e) {
    if (!e.consuming) return HM_ENGINE_OK;
    uint32_t latest_slot = UINT32_MAX;
    uint64_t latest_gen = e.retired_consume_gen;
    const unsigned slots = std::min<unsigned>(e.fabric_slots, HM_RDMA_MAX_SLOTS);
    for (unsigned i = 0; i < slots; ++i) {
        if (e.slot_consumed[i] && e.slot_consume_gen[i] > latest_gen) {
            latest_gen = e.slot_consume_gen[i];
            latest_slot = i;
        }
    }
    if (latest_slot != UINT32_MAX) {
        if (hipEventSynchronize(static_cast<hipEvent_t>(e.slot_consumed[latest_slot])) != hipSuccess)
            return HM_ENGINE_E_HIP;
        e.retired_consume_gen = e.consume_gen;
    } else if (e.consumed) {
        if (hipEventSynchronize(static_cast<hipEvent_t>(e.consumed)) != hipSuccess)
            return HM_ENGINE_E_HIP;
    }
    e.consuming = false;
    return HM_ENGINE_OK;
}

static hm_engine_status_t retire_slot(Engine &e, uint32_t slot) {
    if (!e.consuming) return HM_ENGINE_OK;
    if (slot < e.fabric_slots && slot < HM_RDMA_MAX_SLOTS && e.slot_consumed[slot]) {
        const uint64_t g = e.slot_consume_gen[slot];
        if (g > e.retired_consume_gen) {
            if (hipEventSynchronize(static_cast<hipEvent_t>(e.slot_consumed[slot])) != hipSuccess)
                return HM_ENGINE_E_HIP;
            mark_retired_through(e, g);
        }
        return HM_ENGINE_OK;
    }
    return retire_all_consumed(e);
}

static hm_engine_status_t retire_next_slot(Engine &e) {
    if (!e.consuming) return HM_ENGINE_OK;
    return retire_slot(e, hm_rdma_engine_peek_slot(e.fabric.rdma));
}

static hm_engine_status_t take_slot(Engine &e, uint32_t payload, uint32_t mode,
                                    hm_rdma_collective_t &c) {
    auto status = hm_rdma_engine_acquire_ex(e.fabric.rdma, payload, mode, 0, 0, 0, &c);
    auto st = map_t_at(status, "acquire", payload, mode);
    if (st == HM_ENGINE_OK) e.last_acquired_slot = c.slot;
    return st;
}

static hm_engine_status_t acquire(Engine &e, uint32_t payload, uint32_t mode,
                                  hm_rdma_collective_t &c, bool overlap = false) {
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    auto pending = drain_reduction(e);
    if (pending != HM_ENGINE_OK) return pending;
    auto rst = retire_next_slot(e);
    if (rst != HM_ENGINE_OK) return rst;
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
    if (w.status == HM_ENGINE_OK) e.last_acquired_slot = c.slot;
    return w.status;
}

static hm_engine_status_t run(Engine &e, hm_rdma_collective_t &c) {
    hm_transport_status_t st = hm_rdma_engine_allreduce(e.fabric.rdma, &c);
    return __builtin_expect(st == HM_TRANSPORT_OK, 1)
               ? HM_ENGINE_OK
               : map_t_at(st, "allreduce", c.payload_bytes, c.mode);
}

hm_engine_status_t record_consumed(Engine &e, uint32_t slot) {
    const uint32_t s = slot == UINT32_MAX ? e.last_acquired_slot : slot;
    if (s < e.fabric_slots && s < HM_RDMA_MAX_SLOTS && e.slot_consumed[s]) {
        if (hipEventRecord(static_cast<hipEvent_t>(e.slot_consumed[s]),
                           static_cast<hipStream_t>(e.stream)) != hipSuccess)
            return HM_ENGINE_E_HIP;
        e.slot_consume_gen[s] = ++e.consume_gen;
        e.consuming = true;
        return HM_ENGINE_OK;
    }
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
    return record_consumed(e, c.slot);
}

void start_prefill_worker(Engine &e) {
    auto &w = e.worker;
    w.stop_requested.store(false, std::memory_order_release);
    w.exited.store(false, std::memory_order_release);
    w.state.store(Worker::Idle, std::memory_order_release);
    w.thread = std::thread([&e, &w] {
        struct ExitGuard {
            Worker &worker;
            ~ExitGuard() {
                worker.exited.store(true, std::memory_order_release);
                worker.exited.notify_all();
            }
        } exited{w};
        for (;;) {
            if (w.stop_requested.load(std::memory_order_acquire)) return;
            auto state = w.state.load(std::memory_order_acquire);
            if (state == Worker::Stop) return;
            if (state == Worker::Acquire) {
                w.status = take_slot(e, w.collective.payload_bytes, w.collective.mode, w.collective);
            } else if (state == Worker::Graph) {
                w.status = e.cp->progress(e);
            } else if (state == Worker::Async) {
                w.status = run_pipe(e,w.job,w.collective);
            } else if (state == Worker::Posted) {
                // Only wait for this producer. The next microbatch can already be queued.
                const bool producer_ready =
                    hipEventSynchronize(static_cast<hipEvent_t>(e.produced)) == hipSuccess;
                if (w.stop_requested.load(std::memory_order_acquire)) return;
                w.status = producer_ready ? run(e, w.collective) : HM_ENGINE_E_HIP;
            } else {
                w.state.wait(state);
                continue;
            }
            if (w.stop_requested.load(std::memory_order_acquire)) return;
            if (!w.state.compare_exchange_strong(state, Worker::Complete,
                                                 std::memory_order_acq_rel)) {
                if (w.stop_requested.load(std::memory_order_acquire) || state == Worker::Stop)
                    return;
                continue;
            }
            w.state.notify_one();
        }
    });
}

hm_engine_status_t drain_pipe(Engine &e) {
    auto &w = e.worker;
    if (w.state.load() == Worker::Idle) return HM_ENGINE_OK;
    w.state.wait(Worker::Async);
    if (w.state.load() != Worker::Complete) return HM_ENGINE_E_PROTOCOL;
    auto status = w.status;
    w.state.store(Worker::Idle);
    w.state.notify_one();
    return status;
}

// The only outstanding descriptor belongs to the RDMA worker. Both streams
// can queue dependent work immediately after posting their producer signal.
static hm_engine_status_t post_transfer(Engine &lane, const void *src, void *dst, size_t input,
        size_t output, unsigned payload, unsigned mode, const RawGather &g = {}) {
    auto &e = lane.owner ? *lane.owner : lane;
    auto &pipe = *lane.pipe;
    auto &w = e.worker;
    auto stream = static_cast<hipStream_t>(lane.stream);
    return pipe.turns.submit(lane.owner != nullptr,[&] {
        // A failed transfer can leave an outstanding reader on its slot.
        auto fail = [&](hm_engine_status_t status) {
            e.fabric_fatal.store(true,std::memory_order_release);
            return status;
        };
        auto st = drain_pipe(e);
        if (st != HM_ENGINE_OK) return fail(st);
        if (e.fabric_fatal.load(std::memory_order_acquire)) return HM_ENGINE_E_RDMA;
        if (!e.fabric_slots || e.fabric_slots > std::size(pipe.reads) ||
            !w.thread.joinable() || lane.ticket >= HM_RDMA_SIGNAL_ERROR-1)
            return fail(HM_ENGINE_E_PROTOCOL);
        auto &old = pipe.reads[pipe.cursor++ % e.fabric_slots];
        if (old.consumed && !wait_ready(old.consumed,old.ticket,&e.fabric_fatal)) {
            auto seen = __atomic_load_n(old.consumed,__ATOMIC_ACQUIRE);
            std::fprintf(stderr,
                         "halomesh_runtime: pipe consumed wait failed ticket=%llu seen=%llu fatal=%d\n",
                         static_cast<unsigned long long>(old.ticket),
                         static_cast<unsigned long long>(seen),
                         int(e.fabric_fatal.load(std::memory_order_acquire)));
            return fail(HM_ENGINE_E_HIP);
        }
        auto &c = w.collective;
        const void *result = nullptr;
        void *tx = nullptr;
        if (g.buffer) {
            tx = g.buffer+g.offsets[e.cfg.rank];
        } else {
            st = take_slot(e,payload,mode,c);
            if (st != HM_ENGINE_OK) return fail(st);
            tx = c.tx;
            result = hm_rdma_collective_result_storage(e.fabric.rdma,&c);
            if (!tx || !result || input > c.input_bytes || output > c.output_bytes)
                return fail(HM_ENGINE_E_PROTOCOL);
        }
        const auto ticket = ++lane.ticket;
        auto &f = *lane.signals;
        auto copy = g.buffer || e.rdma_zero_copy ? hipMemcpyDeviceToDevice : hipMemcpyDeviceToHost;
        if (hipMemcpyAsync(tx,src,input,copy,stream) != hipSuccess ||
            !ops::signal_seq(lane.stream,&f.produced,ticket)) return fail(HM_ENGINE_E_HIP);
        // Publish first so every enqueued wait has an owner, even on a HIP error.
        w.job = {&f,ticket,input,g};
        w.state.store(Worker::Async);
        w.state.notify_one();
        if (!ops::wait_flag(lane.stream,&f.done,ticket,e.device_error)) return fail(HM_ENGINE_E_HIP);
        old = {};
        if (result) {
            copy = e.rdma_zero_copy ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice;
            if (hipMemcpyAsync(dst,result,output,copy,stream) != hipSuccess ||
                !ops::signal_seq(lane.stream,&f.consumed,ticket)) return fail(HM_ENGINE_E_HIP);
            old = {&f.consumed,ticket};
        }
        return HM_ENGINE_OK;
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
    w.stop_requested.store(true, std::memory_order_release);
    w.state.store(Worker::Stop, std::memory_order_release);
    w.state.notify_one();
    w.thread.join();
    w.state.store(Worker::Idle, std::memory_order_release);
    w.stop_requested.store(false, std::memory_order_release);
}

hm_engine_status_t OutputReduction::begin(Engine &e, uint32_t count, bool fp32, bool overlap) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (e.pipe) return HM_ENGINE_OK;
    if (e.cp_capture()) {
        if (overlap || count > kChunkElems) return HM_ENGINE_E_PROTOCOL;
        slot.payload_bytes = count*4;
        slot.input_dtype = fp32 ? HM_RDMA_DTYPE_FP32 : HM_RDMA_DTYPE_BF16;
        return HM_ENGINE_OK;
    }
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
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (e.cp_capture()) {
        if (!direct) return HM_ENGINE_E_PROTOCOL;
        *direct = output;
        return e.cp->reduce(e,input,output,slot.payload_bytes/4,slot.input_dtype == HM_RDMA_DTYPE_FP32);
    }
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
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    hipStream_t stream = static_cast<hipStream_t>(e.stream);
    for (uint32_t off = 0; off < count; off += kChunkElems) {
        uint32_t n = std::min(kChunkElems, count - off);
        uint32_t pad = (n + 31u) & ~31u;
        uint32_t mode;
        if constexpr (sizeof(Output) == 2) mode = bf16_mode(n, sizeof(Input) == 4);
        else mode = n * 4 >= kPrefillModeBytes ? HM_RDMA_MODE_TWO_ROUND_FP32 : HM_RDMA_MODE_ONE_ROUND_FP32;
        if (e.pipe) {
            auto st = post_transfer(e,src+off,dst+off,n*sizeof(Input),n*sizeof(Output),pad*4,mode);
            if (st != HM_ENGINE_OK) return st;
            continue;
        }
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
hm_engine_status_t F32HostReduction::begin(Engine &e, uint32_t n) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    slot = {};
    count = n;
    pad = (n + 31u) & ~31u;
    if (!e.rdma_zero_copy || e.pipe || !n || pad > kChunkElems) return HM_ENGINE_OK;
    const uint32_t mode =
        n * 4u >= kPrefillModeBytes ? HM_RDMA_MODE_TWO_ROUND_FP32 : HM_RDMA_MODE_ONE_ROUND_FP32;
    return acquire(e, pad * 4u, mode, slot);
}
hm_engine_status_t F32HostReduction::finish(Engine &e, float *fallback, float *host_out) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (!count) return HM_ENGINE_OK;
    if (!slot.tx) {
        auto st = allreduce_f32(e, fallback, count);
        if (st != HM_ENGINE_OK) return st;
        if (hipMemcpyAsync(host_out, fallback, size_t(count) * sizeof(float), hipMemcpyDeviceToHost,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess ||
            !sync_producer(e, count))
            return HM_ENGINE_E_HIP;
        return HM_ENGINE_OK;
    }
    if (!sync_producer(e, count)) return HM_ENGINE_E_HIP;
    if (pad > count) std::memset(static_cast<float *>(slot.tx) + count, 0, (pad - count) * sizeof(float));
    auto st = run(e, slot);
    if (st != HM_ENGINE_OK) return st;
    if (!slot.result || slot.output_dtype != HM_RDMA_DTYPE_FP32 ||
        slot.output_bytes < size_t(count) * sizeof(float))
        return HM_ENGINE_E_PROTOCOL;
    std::memcpy(host_out, slot.result, size_t(count) * sizeof(float));
    return HM_ENGINE_OK;
}
hm_engine_status_t allreduce_f32_to_bf16(Engine &e, const float *dev, uint16_t *out, uint32_t count) {
    return reduce(e, dev, out, count);
}
hm_engine_status_t allreduce_bf16_inplace(Engine &e, uint16_t *dev, uint32_t count, uint16_t *out) {
    return reduce(e, dev, out ? out : dev, count);
}

template<class T>
static hm_engine_status_t gather_columns(Engine &e, const T *local, unsigned rows,
        unsigned cols, unsigned offset, unsigned total, T *full, ShardSplit split) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    RawGather g{};
    auto r = e.cfg.rank;
    if (!e.gather_buf || !local || !full || !g.layout(split,r,rows,cols,offset,total,sizeof(T)))
        return HM_ENGINE_E_LOAD;
    g.buffer = e.gather_buf;
    hm_engine_status_t st;
    if (e.pipe) {
        st = post_transfer(e,local,nullptr,g.bytes[r],0,0,0,g);
    } else {
        if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
        if (hipMemcpyAsync(g.buffer+g.offsets[r],local,g.bytes[r],hipMemcpyDeviceToDevice,
                           static_cast<hipStream_t>(e.stream)) != hipSuccess ||
            !sync_producer(e,rows*cols)) return HM_ENGINE_E_HIP;
        st = gather_bytes(e,g);
    }
    if (st != HM_ENGINE_OK) return st;
    for (unsigned i = 0; i < 3; ++i) {
        auto *slice = reinterpret_cast<T *>(g.buffer+g.offsets[i]);
        unsigned n = g.bytes[i]/(rows*sizeof(T)), off = g.offsets[i]/(rows*sizeof(T));
        if constexpr (sizeof(T) == 2) ops::copy_cols_bf16(slice,rows,n,off,total,full);
        else ops::copy_cols_f32(slice,rows,n,off,total,full);
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t allgather_columns(Engine &e, const uint16_t *local, uint32_t rows,
        uint32_t cols, uint32_t offset, uint32_t total, uint16_t *full, ShardSplit split) {
    return gather_columns(e,local,rows,cols,offset,total,full,split);
}
hm_engine_status_t allgather_columns(Engine &e, const float *local, uint32_t rows,
        uint32_t cols, uint32_t offset, uint32_t total, float *full, ShardSplit split) {
    return gather_columns(e,local,rows,cols,offset,total,full,split);
}

hm_engine_status_t allgather_rows_f32(Engine &e, const float *local, uint32_t local_rows,
                                      uint32_t cols, uint32_t row_off, uint32_t total_rows,
                                      float *full) {
    if (cols != 1) return HM_ENGINE_E_PROTOCOL;
    return gather_columns(e,local,1,local_rows,row_off,total_rows,full,ShardSplit::Rows);
}

static_assert(dist_idx::kDefaultWireCapBytes == kGatherBytes);
static_assert(dist_idx::kDefaultWireCapBytes <= kRdmaMaxPayload);
static_assert(dist_idx::kMaxContext == HM_CONTEXT_MAX);
static_assert(dist_idx::kMaxBatchRows == kMaxRows);
static_assert(dist_idx::kTopTokens == HM_TOP_TOKENS);
static_assert(dist_idx::kTopBlocks == HM_TOP_BLOCKS);
static_assert(dist_idx::kDeviceErrInvalidArg == HM_INVALID_ARGUMENT);
static_assert(dist_idx::kDeviceErrNonfinite == HM_NONFINITE);
static_assert(HM_OK == 0);
static_assert(engram_ag::kWorldSize == HM_RDMA_WORLD_SIZE);
static_assert(engram_ag::kMaxChunkRows == kEngramChunkRows);
static_assert(engram_ag::kWorldSize * engram_ag::kWkvChunkBytes <= kGatherBytes);
static_assert(engram_ag::kEmbedAllMaxBytes == kEngramEmbedAllBytes);
static_assert(engram_ag::kPartialF32MaxBytes == kEngramPartialF32Bytes);

static hm_engine_status_t post_host_gather(Engine &lane, const RawGather &g,
                                           PipeSignals **out_sig, uint64_t *out_ticket) {
    auto &e = lane.owner ? *lane.owner : lane;
    auto &pipe = *lane.pipe;
    auto &w = e.worker;
    return pipe.turns.submit(lane.owner != nullptr, [&] {
        auto fail = [&](hm_engine_status_t status) {
            e.fabric_fatal.store(true, std::memory_order_release);
            return status;
        };
        auto st = drain_pipe(e);
        if (st != HM_ENGINE_OK) return fail(st);
        if (e.fabric_fatal.load(std::memory_order_acquire)) return HM_ENGINE_E_RDMA;
        if (!e.fabric_slots || e.fabric_slots > std::size(pipe.reads) ||
            !w.thread.joinable() || lane.ticket >= HM_RDMA_SIGNAL_ERROR - 1)
            return fail(HM_ENGINE_E_PROTOCOL);
        auto &old = pipe.reads[pipe.cursor++ % e.fabric_slots];
        if (old.consumed && !wait_ready(old.consumed, old.ticket, &e.fabric_fatal))
            return fail(HM_ENGINE_E_HIP);
        const auto ticket = ++lane.ticket;
        auto &f = *lane.signals;
        __atomic_store_n(&f.produced, ticket, __ATOMIC_RELEASE);
        w.job = {&f, ticket, g.bytes[e.cfg.rank], g};
        w.state.store(Worker::Async);
        w.state.notify_one();
        old = {};
        *out_sig = &f;
        *out_ticket = ticket;
        return HM_ENGINE_OK;
    });
}

hm_engine_status_t allgather_index_chunk(Engine &lane,
                                         const size_t offsets[HM_RDMA_WORLD_SIZE],
                                         const size_t bytes[HM_RDMA_WORLD_SIZE],
                                         uint8_t *wire_buf) {
    step_profile::StageScope prof(step_prof(lane), step_profile::Stage::Collectives, lane.stream);
    auto &root = lane.owner ? *lane.owner : lane;
    if (!wire_buf || !root.fabric.connected || !root.fabric.rdma ||
        root.cfg.rank >= HM_RDMA_WORLD_SIZE)
        return HM_ENGINE_E_RDMA;
    size_t total = 0;
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (!bytes[r] || (offsets[r] % sizeof(uint32_t)) || (bytes[r] % sizeof(uint32_t)) ||
            offsets[r] > kGatherBytes || bytes[r] > kGatherBytes - offsets[r] ||
            bytes[r] > kGatherBytes - total)
            return HM_ENGINE_E_PROTOCOL;
        total += bytes[r];
    }
    for (unsigned a = 0; a < HM_RDMA_WORLD_SIZE; ++a)
        for (unsigned b = a + 1u; b < HM_RDMA_WORLD_SIZE; ++b)
            if (offsets[a] < offsets[b] + bytes[b] && offsets[b] < offsets[a] + bytes[a])
                return HM_ENGINE_E_PROTOCOL;
    RawGather g{};
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        g.offsets[r] = offsets[r];
        g.bytes[r] = bytes[r];
    }
    g.buffer = wire_buf;
    if (!lane.pipe) {
        auto st = gather_bytes(root, g);
        if (st != HM_ENGINE_OK) root.fabric_fatal.store(true, std::memory_order_release);
        return st;
    }
    PipeSignals *sig = nullptr;
    uint64_t ticket = 0;
    auto st = post_host_gather(lane, g, &sig, &ticket);
    if (st != HM_ENGINE_OK) return st;
    if (!wait_ready(&sig->done, ticket, &root.fabric_fatal, &root.worker.stop_requested) ||
        !valid_signal(__atomic_load_n(&sig->done, __ATOMIC_ACQUIRE), ticket)) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_RDMA;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t gather_engram_wkv_chunk(Engine &e, size_t len) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (e.pipe || !e.fabric.connected || !e.fabric.rdma || !e.gather_buf ||
        e.cfg.rank >= HM_RDMA_WORLD_SIZE || !len || len > kGatherBytes / HM_RDMA_WORLD_SIZE)
        return HM_ENGINE_E_PROTOCOL;
    RawGather g{};
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        g.offsets[r] = size_t(r) * len;
        g.bytes[r] = len;
    }
    g.buffer = e.gather_buf;
    return gather_bytes(e, g);
}

hm_engine_status_t allgather_engram_embed(Engine &e, const uint16_t *local_dev, uint32_t rows,
                                          uint16_t *full_dev) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    engram_ag::EmbedGatherPlan plan{};
    if (!e.gather_buf || !local_dev || !full_dev || e.cfg.rank >= HM_RDMA_WORLD_SIZE ||
        !engram_ag::build_embed_gather_plan(rows, kEngramChunkRows, kGatherBytes, plan))
        return HM_ENGINE_E_PROTOCOL;
    RawGather g{};
    for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        g.offsets[r] = plan.offsets[r];
        g.bytes[r] = plan.bytes[r];
    }
    g.buffer = e.gather_buf;
    const unsigned r = e.cfg.rank;
    auto stream = static_cast<hipStream_t>(e.stream);
    hm_engine_status_t st;
    if (e.pipe) {
        st = post_transfer(e, local_dev, nullptr, g.bytes[r], 0, 0, 0, g);
    } else {
        if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
        if (hipMemcpyAsync(g.buffer + g.offsets[r], local_dev, g.bytes[r],
                           hipMemcpyDeviceToDevice, stream) != hipSuccess ||
            !sync_producer(e, rows * engram_ag::kEmbedDim))
            return HM_ENGINE_E_HIP;
        st = gather_bytes(e, g);
    }
    if (st != HM_ENGINE_OK) return st;
    return hipMemcpyAsync(full_dev, g.buffer, plan.total_bytes, hipMemcpyDeviceToDevice, stream) ==
                   hipSuccess
               ? HM_ENGINE_OK
               : HM_ENGINE_E_HIP;
}

hm_engine_status_t allgather_equal_bytes(Engine &e, const void *local_src, size_t per_rank_bytes,
                                         void *dst_3x) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (!e.fabric.connected || !e.fabric.rdma || !local_src || !dst_3x || !per_rank_bytes ||
        per_rank_bytes * 3u > HM_RDMA_MAX_PAYLOAD_BYTES)
        return HM_ENGINE_E_PROTOCOL;
    if (!e.pipe) {
        auto st = retire_next_slot(e);
        if (st != HM_ENGINE_OK) return st;
    }
    size_t offsets[3] = {0u, per_rank_bytes, 2u * per_rank_bytes};
    size_t bytes[3] = {per_rank_bytes, per_rank_bytes, per_rank_bytes};
    auto *out = static_cast<uint8_t *>(dst_3x);
    std::memcpy(out + offsets[e.cfg.rank], local_src, per_rank_bytes);
    auto rc = hm_rdma_allgather_bytes(e.fabric.rdma, 0, offsets, bytes,
                                      out + offsets[e.cfg.rank], out);
    return map_t_at(rc, "allgather_equal", per_rank_bytes, 0);
}

hm_engine_status_t broadcast_words(Engine &e, uint32_t *words, uint32_t n_words, bool is_rank0) {
    if (!e.fabric.connected || !e.fabric.rdma || !n_words || n_words > kMaxPlanWords ||
        !words || (e.cfg.rank == 0) != is_rank0) return HM_ENGINE_E_PROTOCOL;
    if (!e.pipe) {
        auto st = retire_next_slot(e);
        if (st != HM_ENGINE_OK) return st;
    }
    const uint32_t bytes = n_words*sizeof(uint32_t);
    return map_t_at(hm_rdma_broadcast_bytes(e.fabric.rdma,0,0,words,bytes), "broadcast",bytes,0);
}

hm_engine_status_t broadcast_bf16(Engine &e, uint16_t *dev_vals, uint32_t count) {
    if (!e.gather_buf || !e.fabric.rdma || !dev_vals || count > kMaxRows*kHidden)
        return HM_ENGINE_E_PROTOCOL;
    auto stream = static_cast<hipStream_t>(e.stream);
    for (size_t offset = 0; offset < count; offset += kGatherBytes/2) {
        size_t bytes = std::min(kGatherBytes,2*(count-offset));
        // The registered gather buffer cannot be overwritten while a worker
        // still copies the previous chunk into its step-local image rows.
        if (!e.cfg.rank && hipMemcpyAsync(e.gather_buf,dev_vals+offset,bytes,
                hipMemcpyDeviceToDevice,stream) != hipSuccess) return HM_ENGINE_E_HIP;
        if (hipStreamSynchronize(stream) != hipSuccess) return HM_ENGINE_E_HIP;
        mark_retired_through(e, e.consume_gen);
        auto st = map_t_at(hm_rdma_broadcast_bytes(e.fabric.rdma,0,0,e.gather_buf,bytes),
                           "image broadcast",bytes,0);
        if (st != HM_ENGINE_OK) return st;
        if (e.cfg.rank && hipMemcpyAsync(dev_vals+offset,e.gather_buf,bytes,
                hipMemcpyDeviceToDevice,stream) != hipSuccess) return HM_ENGINE_E_HIP;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t gather_full_logits(Engine &e, const float *local_dev, uint32_t n_local,
                                      uint32_t col_off, float *host_full) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    RawGather g{};
    if (!e.fabric.connected || !e.fabric.rdma || !local_dev || !host_full ||
        !g.layout(ShardSplit::Block32,e.cfg.rank,1,n_local,col_off,kVocab,sizeof(float)))
        return HM_ENGINE_E_PROTOCOL;
    g.buffer = reinterpret_cast<uint8_t *>(host_full);
    if (hipMemcpyAsync(host_full+col_off,local_dev,n_local*sizeof(float),hipMemcpyDeviceToHost,
                       static_cast<hipStream_t>(e.stream)) != hipSuccess || !sync_producer(e,n_local))
        return HM_ENGINE_E_HIP;
    return gather_bytes(e,g);
}

hm_engine_status_t gather_full_logits_batch_owned(Engine &e, const float *local_dev,
                                                  uint32_t n_rows, uint32_t n_local,
                                                  uint32_t col_off, uint32_t owner_rank,
                                                  uint32_t world, float *host_full) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (!e.fabric.connected || !e.fabric.rdma || !local_dev || !host_full || !n_rows ||
        n_rows > kMaxBatchLogitsRows || size_t(n_rows)*n_local > size_t(n_rows)*kVocab ||
        !world || owner_rank >= world)
        return HM_ENGINE_E_PROTOCOL;
    RawGather g{};
    if (!g.layout(ShardSplit::Block32,e.cfg.rank,n_rows,n_local,col_off,kVocab,sizeof(float)))
        return HM_ENGINE_E_PROTOCOL;
    // The wire slice for a rank is its [row][local_col] block. Keeping the
    // local copy inside that slice avoids a second staging pass before RDMA.
    e.gather_stage_buf.resize(size_t(n_rows)*kVocab);
    g.buffer = reinterpret_cast<uint8_t *>(e.gather_stage_buf.data());
    auto *local_dst = g.buffer+g.offsets[e.cfg.rank];
    if (hipMemcpyAsync(local_dst,local_dev,size_t(n_rows)*n_local*sizeof(float),
                       hipMemcpyDeviceToHost,static_cast<hipStream_t>(e.stream)) != hipSuccess ||
        !sync_producer(e,n_rows*n_local))
        return HM_ENGINE_E_HIP;
    auto st = gather_bytes(e,g);
    if (st != HM_ENGINE_OK) return st;
    int sizes[3];
    split32_extents(kVocab,sizes);
    const float *staged = reinterpret_cast<const float *>(g.buffer);
    uint32_t col_off_r = 0;
    for (unsigned rank = 0; rank < 3; ++rank) {
        const uint32_t cols = uint32_t(sizes[rank]);
        const float *src = staged+g.offsets[rank]/sizeof(float);
        for (uint32_t row = owner_rank; row < n_rows; row += world)
            std::memcpy(host_full+size_t(row)*kVocab+col_off_r,src+size_t(row)*cols,
                        size_t(cols)*sizeof(float));
        col_off_r += cols;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t gather_full_logits_batch(Engine &e, const float *local_dev, uint32_t n_rows,
                                            uint32_t n_local, uint32_t col_off, float *host_full) {
    return gather_full_logits_batch_owned(e, local_dev, n_rows, n_local, col_off, 0u, 1u, host_full);
}

hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout_ns) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    hm_transport_status_t st = hm_rdma_engine_exchange_inline(e.fabric.rdma, &ex, timeout_ns);
    if (__builtin_expect(st != HM_TRANSPORT_OK, 0))
        return map_t_at(st, "exchange_inline", ex.length, 0);
    return HM_ENGINE_OK;
}

hm_engine_status_t exchange_idle_worker(Engine &e, hm_rdma_inline_exchange_t &ex,
                                        uint64_t timeout_ns, uint32_t step_cmd) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::Collectives, e.stream);
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    hm_transport_status_t st = hm_rdma_exchange_idle_worker(e.fabric.rdma, &ex, timeout_ns, step_cmd);
    if (__builtin_expect(st != HM_TRANSPORT_OK, 0))
        return map_t_at(st, "exchange_idle_worker", ex.length, 0);
    return HM_ENGINE_OK;
}

// Filtered sampling has already drawn from the global distribution. Every
// peer must agree, including the rank which happens to have the smallest ID.
hm_engine_status_t agree_token(Engine &e, uint32_t token) {
    if (token >= kVocab) return HM_ENGINE_E_PROTOCOL;
    hm_rdma_inline_exchange_t ex{};
    ex.length = sizeof(token);
    std::memcpy(ex.local,&token,sizeof(token));
    auto st = exchange_inline(e,ex,0);
    if (st != HM_ENGINE_OK) return st;
    for (const auto &peer : ex.peer)
        if (std::memcmp(peer,ex.local,sizeof(token))) return HM_ENGINE_E_PROTOCOL;
    return HM_ENGINE_OK;
}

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

static bool valid_peer_links(const Engine &e, unsigned &me, unsigned offsets[3], unsigned sizes[3]) {
    me = e.cfg.rank;
    if (me >= HM_RDMA_WORLD_SIZE) return false;
    const auto *links = e.fabric.peer_link;
    int a = links[(me + 1) % 3], b = links[(me + 2) % 3];
    if (a == b || unsigned(a) >= HM_RDMA_LINKS || unsigned(b) >= HM_RDMA_LINKS) return false;
    int ext[3];
    split32_extents(kVocab, ext);
    sizes[0] = unsigned(ext[0]);
    sizes[1] = unsigned(ext[1]);
    sizes[2] = unsigned(ext[2]);
    offsets[0] = 0u;
    offsets[1] = sizes[0];
    offsets[2] = sizes[0] + sizes[1];
    return true;
}

bool combine_sharded_softmax_stats(const float local_max[3], const float local_sum[3],
                                   ShardedSoftmaxGlobal &out) {
    float global_max = -INFINITY;
    for (int r = 0; r < 3; ++r) {
        if (std::isnan(local_max[r]) || (std::isinf(local_max[r]) && local_max[r] > 0.f))
            return false;
        if (!std::isfinite(local_sum[r]) || local_sum[r] < 0.f) return false;
        out.local_max[r] = local_max[r];
        out.local_sum[r] = local_sum[r];
        if (local_max[r] > global_max) global_max = local_max[r];
    }
    if (!std::isfinite(global_max)) return false;
    double total = 0.0;
    for (int r = 0; r < 3; ++r) {
        double wr = (local_sum[r] > 0.f && std::isfinite(local_max[r]))
                        ? double(local_sum[r]) * std::exp(double(local_max[r]) - double(global_max))
                        : 0.0;
        out.w[r] = wr;
        total += wr;
    }
    if (!(total > 0.0) || !std::isfinite(total)) return false;
    out.max_v = global_max;
    out.sum_v = total;
    out.draft_logit = -INFINITY;
    out.has_draft = false;
    return true;
}

void select_sharded_owner(const double w[3], const float local_sum[3], double u_unit,
                          int &owner, float &local_target) {
    const double total = w[0] + w[1] + w[2];
    double rem = std::clamp(u_unit, 0.0, 1.0) * total;
    owner = -1;
    int last_pos = 0;
    for (int r = 0; r < 3; ++r) {
        if (w[r] > 0.0 && local_sum[r] > 0.f) {
            last_pos = r;
            if (owner < 0 && rem < w[r]) {
                owner = r;
                break;
            }
        }
        rem -= w[r];
    }
    if (owner < 0) {
        owner = last_pos;
        rem = w[owner];
    }
    const double frac = w[owner] > 0.0 ? std::clamp(rem / w[owner], 0.0, 1.0) : 0.0;
    local_target = float(frac * double(local_sum[owner]));
}

hm_engine_status_t exchange_softmax_stats(Engine &e, const float *local_max,
                                          const float *local_sum,
                                          const float *local_draft_logit,
                                          const uint32_t *draft_tokens, uint32_t count,
                                          ShardedSoftmaxGlobal *out) {
    if (!count) return HM_ENGINE_OK;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    unsigned me = 0, offsets[3], sizes[3];
    if (!valid_peer_links(e, me, offsets, sizes)) return HM_ENGINE_E_PROTOCOL;
    for (uint32_t i = 0; i < count; ++i) {
        if (std::isnan(local_max[i]) || (std::isinf(local_max[i]) && local_max[i] > 0.f) ||
            !std::isfinite(local_sum[i]) || local_sum[i] < 0.f)
            return HM_ENGINE_E_HIP;
        if (draft_tokens && draft_tokens[i] != UINT32_MAX) {
            if (draft_tokens[i] >= kVocab || !local_draft_logit) return HM_ENGINE_E_PROTOCOL;
            float dl = local_draft_logit[i];
            if (std::isnan(dl) || (std::isinf(dl) && dl > 0.f)) return HM_ENGINE_E_HIP;
        }
    }
    const auto *links = e.fabric.peer_link;
    hm_rdma_inline_exchange_t ex{};
    for (uint32_t off = 0; off < count;) {
        uint32_t bytes = 0, end = off;
        while (end < count) {
            const bool hd = draft_tokens && draft_tokens[end] != UINT32_MAX;
            const uint32_t need = hd ? 12u : 8u;
            if (bytes + need > HM_RDMA_INLINE_MAX_BYTES) break;
            std::memcpy(ex.local + bytes, local_max + end, sizeof(float));
            std::memcpy(ex.local + bytes + 4u, local_sum + end, sizeof(float));
            if (hd) std::memcpy(ex.local + bytes + 8u, local_draft_logit + end, sizeof(float));
            bytes += need;
            ++end;
        }
        ex.length = bytes;
        auto st = exchange_inline(e, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        uint32_t cursor = 0;
        for (uint32_t i = off; i < end; ++i) {
            const bool hd = draft_tokens && draft_tokens[i] != UINT32_MAX;
            float m[3], s[3];
            for (unsigned r = 0; r < 3; ++r) {
                const uint8_t *src = (r == me ? ex.local : ex.peer[links[r]]) + cursor;
                std::memcpy(&m[r], src, sizeof(float));
                std::memcpy(&s[r], src + 4u, sizeof(float));
            }
            if (!combine_sharded_softmax_stats(m, s, out[i])) return HM_ENGINE_E_PROTOCOL;
            if (hd) {
                const uint32_t d = draft_tokens[i];
                const unsigned owner_d = d < offsets[1] ? 0u : (d < offsets[2] ? 1u : 2u);
                const uint8_t *src = (owner_d == me ? ex.local : ex.peer[links[owner_d]]) + cursor;
                float dl = -INFINITY;
                std::memcpy(&dl, src + 8u, sizeof(float));
                if (std::isnan(dl) || (std::isinf(dl) && dl > 0.f)) return HM_ENGINE_E_PROTOCOL;
                out[i].draft_logit = dl;
                out[i].has_draft = true;
            }
            cursor += hd ? 12u : 8u;
        }
        off = end;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t exchange_sharded_samples(Engine &e, const int *owners,
                                            const uint32_t *local_tokens,
                                            const float *local_logits, bool with_logits,
                                            uint32_t count, uint32_t *out_tokens,
                                            float *out_logits) {
    if (!count) return HM_ENGINE_OK;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    unsigned me = 0, offsets[3], sizes[3];
    if (!valid_peer_links(e, me, offsets, sizes)) return HM_ENGINE_E_PROTOCOL;
    if (with_logits && (!local_logits || !out_logits)) return HM_ENGINE_E_PROTOCOL;
    const auto *links = e.fabric.peer_link;
    const uint32_t stride = with_logits ? 8u : 4u;
    const uint32_t per_call = HM_RDMA_INLINE_MAX_BYTES / stride;
    hm_rdma_inline_exchange_t ex{};
    for (uint32_t off = 0; off < count;) {
        const uint32_t n = std::min(per_call, count - off);
        ex.length = n * stride;
        std::memset(ex.local, 0, ex.length);
        for (uint32_t i = 0; i < n; ++i) {
            const int ow = owners[off + i];
            if (ow < 0 || ow >= 3) return HM_ENGINE_E_PROTOCOL;
            if (unsigned(ow) == me) {
                const uint32_t tok = local_tokens[off + i];
                if (tok == kPickError) return HM_ENGINE_E_HIP;
                if (tok < offsets[me] || tok - offsets[me] >= sizes[me])
                    return HM_ENGINE_E_PROTOCOL;
                std::memcpy(ex.local + i * stride, &tok, sizeof(uint32_t));
                if (with_logits) {
                    const float lg = local_logits[off + i];
                    if (std::isnan(lg) || (std::isinf(lg) && lg > 0.f)) return HM_ENGINE_E_HIP;
                    std::memcpy(ex.local + i * stride + 4u, &lg, sizeof(float));
                }
            }
        }
        auto st = exchange_inline(e, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t i = 0; i < n; ++i) {
            const unsigned ow = unsigned(owners[off + i]);
            const uint8_t *src = (ow == me ? ex.local : ex.peer[links[ow]]) + i * stride;
            uint32_t tok = 0;
            std::memcpy(&tok, src, sizeof(uint32_t));
            if (tok < offsets[ow] || tok - offsets[ow] >= sizes[ow]) return HM_ENGINE_E_PROTOCOL;
            out_tokens[off + i] = tok;
            if (with_logits) {
                float lg = 0.f;
                std::memcpy(&lg, src + 4u, sizeof(float));
                if (std::isnan(lg) || (std::isinf(lg) && lg > 0.f)) return HM_ENGINE_E_PROTOCOL;
                out_logits[off + i] = lg;
            }
        }
        off += n;
    }
    return HM_ENGINE_OK;
}

hm_engine_status_t exchange_residual_sums(Engine &e, const float *local_sums, uint32_t count,
                                          float (*out_sums)[3]) {
    if (!count) return HM_ENGINE_OK;
    if (!e.fabric.connected || !e.fabric.rdma) return HM_ENGINE_E_RDMA;
    unsigned me = 0, offsets[3], sizes[3];
    if (!valid_peer_links(e, me, offsets, sizes)) return HM_ENGINE_E_PROTOCOL;
    for (uint32_t i = 0; i < count; ++i) {
        if (!std::isfinite(local_sums[i]) || local_sums[i] < 0.f) return HM_ENGINE_E_HIP;
    }
    const auto *links = e.fabric.peer_link;
    const uint32_t per_call = HM_RDMA_INLINE_MAX_BYTES / sizeof(float);
    hm_rdma_inline_exchange_t ex{};
    for (uint32_t off = 0; off < count;) {
        const uint32_t n = std::min(per_call, count - off);
        ex.length = n * sizeof(float);
        std::memcpy(ex.local, local_sums + off, ex.length);
        auto st = exchange_inline(e, ex, 0);
        if (st != HM_ENGINE_OK) return st;
        for (uint32_t i = 0; i < n; ++i) {
            for (unsigned r = 0; r < 3; ++r) {
                const uint8_t *src = (r == me ? ex.local : ex.peer[links[r]]) + i * sizeof(float);
                float v = 0.f;
                std::memcpy(&v, src, sizeof(float));
                if (!std::isfinite(v) || v < 0.f) return HM_ENGINE_E_PROTOCOL;
                out_sums[off + i][r] = v;
            }
        }
        off += n;
    }
    return HM_ENGINE_OK;
}

void clear_device_error(Engine &e) {
    if (e.device_error_mirror) {
        __atomic_store_n(e.device_error_mirror, 0u, __ATOMIC_RELEASE);
    }
    if (e.device_error_mapped && e.device_error_host) {
        __atomic_store_n(e.device_error_host, 0u, __ATOMIC_RELEASE);
    } else if (e.device_error && e.stream) {
        (void)hipMemsetAsync(e.device_error, 0, 4, static_cast<hipStream_t>(e.stream));
    }
}

hm_engine_status_t check_device_error(Engine &e) {
    step_profile::StageScope prof(step_prof(e), step_profile::Stage::DeviceWait, e.stream);
    if (!e.device_error) return HM_ENGINE_OK;
    uint32_t err = 0;
    if (e.device_error_mapped && e.device_error_host) {
        if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess)
            return HM_ENGINE_E_HIP;
        err = __atomic_load_n(e.device_error_host, __ATOMIC_ACQUIRE);
        return err == 0 ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    if (e.gpu_spin_sync && e.rdma_zero_copy && e.gpu_sync_flag && e.device_error_mirror) {
        bool mirrored = false;
        if (!sync_producer_impl(e, 0, &mirrored)) return HM_ENGINE_E_HIP;
        if (mirrored) {
            err = __atomic_load_n(e.device_error_mirror, __ATOMIC_ACQUIRE);
            return err == 0 ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
        }
        if (hipMemcpy(&err, e.device_error, 4, hipMemcpyDeviceToHost) != hipSuccess)
            return HM_ENGINE_E_HIP;
        return err == 0 ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
    }
    if (hipStreamSynchronize(static_cast<hipStream_t>(e.stream)) != hipSuccess)
        return HM_ENGINE_E_HIP;
    if (hipMemcpy(&err, e.device_error, 4, hipMemcpyDeviceToHost) != hipSuccess)
        return HM_ENGINE_E_HIP;
    return err == 0 ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}

} // namespace hmrt
