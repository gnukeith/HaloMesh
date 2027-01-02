// x05_model.hpp — source-bound model of ONE reduction chain from the
// reference-v8 captured decode path (runtime/src/cp_graph.cpp), plus a modelled
// GPU stream and an interleaving executor. Host-only. No HIP, no device.
//
// Every structural constant, call order, guard, signal and phase below is
// taken from reference-v8 and cited. verify_x05_facts.py checks the citations.
#pragma once

#include "x05_shim.hpp"

#include <algorithm>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace x05 {

// runtime/src/runtime_internal.hpp:36-63, :1201-1240
constexpr uint32_t kHidden = 5120;
constexpr uint32_t kLayers = 40;
constexpr int kEngramLayers[2] = {1, 14};
constexpr unsigned kCpOps = 1 + 2 * kLayers + 2 * 2;   // 85
constexpr uint32_t kDecodeRowsMax = 16;

// runtime/src/runtime_internal.hpp:144-149
inline uint32_t bf16_mode(uint32_t n, bool fp32) {
    if (size_t(n) * (fp32 ? 4u : 2u) >= 65536u)
        return fp32 ? HM_RDMA_MODE_PREFILL_RS_BF16_AG : HM_RDMA_MODE_PREFILL_BF16_RS_AG;
    return fp32 ? HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16 : HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16;
}

// runtime/src/pipeline.hpp:107-109
inline bool valid_signal(uint64_t value, uint64_t expected) {
    return expected && expected != HM_RDMA_SIGNAL_ERROR && value == expected;
}

// runtime/src/runtime_internal.hpp:1241-1243
struct CpBuffers {
    void *tx;
    const void *result;
};

// runtime/src/runtime_internal.hpp:1245-1250. The real struct caches signal
// pointers; this model resolves them by index so a copied Chain stays valid.
struct CpCall {
    unsigned cols = 0;
    bool fp32 = false;
    int engram = -1;
};
enum : uint8_t { SK_ACQUIRED = 0, SK_READY = 1, SK_DONE = 2, SK_GRANTED = 3 };

// ---------------------------------------------------------------------------
// Variant: which per-projection handshake elements exist. BASELINE is exactly
// reference-v8. The others are the candidates this cycle evaluates.
// ---------------------------------------------------------------------------
struct Variant {
    const char *name = "baseline";
    bool acq_wait_node = true;     // GPU waits on `acquired` before copy-in
    bool guard_prev_done = false;  // copy-in guard = previous reduction's `done`
    bool step_grant = false;       // one step-level grant signal, no per-call one
    bool defer_done = false;       // publish done(k) only after acquire(k+1)
    bool split_batch = false;      // write-ready and wait-done in separate nodes
    bool batch_unordered = false;  // hazard probe: ops of one batch node unordered
    bool predict_grant = false;    // host publishes all grants before the graph runs
    // negative controls
    bool drop_ready_check = false; // post without observing `ready`
    bool assume_base_zero = false; // ignore the granted pointers
    bool swap_rank_order = false;  // reduce (p1+p0)+p2
    bool bf16_trunc = false;       // truncate instead of round-to-nearest-even
};

// ---------------------------------------------------------------------------
// Deterministic producer bytes. Special operands cover +-0, +-inf, subnormals,
// rank-distinct NaN payloads, both BF16 tie parities, inf-inf and overflow.
// ---------------------------------------------------------------------------
inline uint32_t special_f32(uint32_t rank, uint32_t i) {
    switch (i) {
    case 0: return 0x00000000u;
    case 1: return 0x80000000u;
    case 2: return 0x7f800000u;
    case 3: return 0xff800000u;
    case 4: return 0x7fc00000u | ((rank + 1u) << 16);   // rank-distinct NaN payload
    case 5: return 0x00000001u;                          // subnormal
    case 6: return rank == 0 ? 0x3f808000u : 0u;         // BF16 tie, even high half
    case 7: return rank == 0 ? 0x3f818000u : 0u;         // BF16 tie, odd high half
    case 8: return 0x3f800000u;
    case 9: return 0xbf800000u;
    case 10: return rank == 0 ? 0x3f800000u : rank == 1 ? 0x3b800000u : 0u;
    case 11: return rank == 0 ? 0x3f810000u : rank == 1 ? 0x3b800000u : 0u;
    case 12: return rank == 0 ? 0x7f800000u : rank == 1 ? 0xff800000u : 0u;  // inf-inf
    case 13: return rank == 0 ? 0x7f7fffffu : rank == 1 ? 0x7f7fffffu : 0u;  // overflow
    case 14: return rank == 0 ? 0x3f800000u : rank == 1 ? 0x3f800000u : 0x3f800000u;
    case 15: return rank == 2 ? 0u : 0x7f7fffffu;
    default: return 0u;
    }
}
inline uint16_t special_bf16(uint32_t rank, uint32_t i) {
    switch (i) {
    case 0: return 0x0000u;
    case 1: return 0x8000u;
    case 2: return 0x7f80u;
    case 3: return 0xff80u;
    case 4: return uint16_t(0x7fc0u | ((rank + 1u) << 2));
    case 5: return 0x0001u;
    case 6: return rank == 0 ? 0x3f80u : 0x0000u;
    case 7: return rank == 0 ? 0x3f81u : 0x0000u;
    case 8: return 0x3f80u;
    case 9: return 0xbf80u;
    case 10: return rank == 0 ? 0x3f80u : rank == 1 ? 0x3b80u : 0x0000u;
    case 11: return rank == 0 ? 0x3f81u : rank == 1 ? 0x3b80u : 0x0000u;
    case 12: return rank == 0 ? 0x7f80u : rank == 1 ? 0xff80u : 0x0000u;
    case 13: return rank == 0 ? 0x7f7fu : rank == 1 ? 0x7f7fu : 0x0000u;
    case 14: return 0x3f80u;
    case 15: return rank == 2 ? 0x0000u : 0x7f7fu;
    default: return 0u;
    }
}
inline uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
// Wire bytes for `rank` on reduction `r` of step `step`. Bounded: every loop
// bound is the caller-supplied element count, never an unbounded generator.
inline void fill_partial(uint32_t step, uint32_t r, uint32_t rank, uint32_t elems,
                         bool in_bf16, uint8_t *dst) {
    uint64_t s = 0x51ed270b3a9c1e37ULL ^ (uint64_t(step) << 40) ^ (uint64_t(r) << 24) ^
                 (uint64_t(rank) << 56) ^ (uint64_t(elems) << 4);
    for (uint32_t i = 0; i < elems; ++i) {
        if (in_bf16) {
            uint16_t v;
            if (i < 16) v = special_bf16(rank, i);
            else {
                uint64_t x = splitmix64(s);
                v = uint16_t(x >> 40);
                v = uint16_t((v & 0x807fu) | 0x3c00u);   // finite, moderate
            }
            std::memcpy(dst + size_t(i) * 2u, &v, 2);
        } else {
            uint32_t u;
            if (i < 16) u = special_f32(rank, i);
            else {
                uint64_t x = splitmix64(s);
                u = uint32_t(x);
                u = (u & 0x807fffffu) | ((0x70u + ((u >> 27) & 0xfu)) << 23);
            }
            std::memcpy(dst + size_t(i) * 4u, &u, 4);
        }
    }
}

// Independent reference: rank-major ((p0+p1)+p2), FP32, one BF16 RNE at the end.
inline void reference_reduce(uint32_t elems, bool in_bf16, bool out_bf16, const uint8_t *p0,
                             const uint8_t *p1, const uint8_t *p2, uint8_t *out) {
    for (uint32_t i = 0; i < elems; ++i) {
        float a, b, c;
        if (in_bf16) {
            uint16_t x, y, z;
            std::memcpy(&x, p0 + size_t(i) * 2u, 2);
            std::memcpy(&y, p1 + size_t(i) * 2u, 2);
            std::memcpy(&z, p2 + size_t(i) * 2u, 2);
            a = ref_widen(x); b = ref_widen(y); c = ref_widen(z);
        } else {
            std::memcpy(&a, p0 + size_t(i) * 4u, 4);
            std::memcpy(&b, p1 + size_t(i) * 4u, 4);
            std::memcpy(&c, p2 + size_t(i) * 4u, 4);
        }
        const float s = ref_rank_add(ref_rank_add(a, b), c);
        if (out_bf16) {
            uint16_t v = ref_round_bf16(s);
            std::memcpy(out + size_t(i) * 2u, &v, 2);
        } else {
            std::memcpy(out + size_t(i) * 4u, &s, 4);
        }
    }
}

inline uint64_t fnv1a(const uint8_t *p, size_t n, uint64_t h = 1469598103934665603ULL) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

// ---------------------------------------------------------------------------
// Modelled GPU stream operations, in captured order.
// ---------------------------------------------------------------------------
enum class Op : uint8_t { Producer, Wait, Write, CopyIn, CopyOut, Dequant };
struct GpuOp {
    Op op;
    int call = -1;
    int node = -1;
    int sig_call = -1;          // -1 selects the step-level grant word
    uint8_t sig_kind = SK_GRANTED;
    uint64_t value = 0;
};

enum class HPhase : uint8_t { Acquire, Publish, WaitReady, Allreduce, Collect, Prefetch,
                              PublishDone, End };

// Data the peer source needs. Held by shared_ptr so a copied Chain stays valid
// (the bounded search copies chains; a captured `this` would dangle).
struct PeerData {
    std::vector<int> call_of_reduce;
    std::vector<uint32_t> elems, mode;
    uint32_t step = 0;
    uint64_t seq_base = 0;
};

struct ChainConfig {
    uint32_t rows = 1;
    uint32_t hidden = kHidden;
    uint32_t engram_cols = 5 * kHidden;
    uint32_t layers = kLayers;
    bool engram = true;
    uint32_t slots = HM_RDMA_RING_DEPTH;
    uint32_t node_id = 0;
    size_t pool_base_offset = 0;      // "mixed offsets": shift every pool pointer
    uint32_t rx_delay = 0, tx_delay = 0;
    uint32_t producer_turns = 0;      // modelled producer duration, in turns
    uint32_t steps = 1;
};

struct Chain {
    Variant v;
    ChainConfig cfg;
    uint32_t calls_count = 0, reduce_count = 0;
    std::vector<CpCall> calls;
    std::vector<int> reduce_of_call;      // call -> reduction ordinal, or -1
    std::vector<int> call_of_reduce;      // reduction ordinal -> call
    std::vector<int> prev_reduce_call;    // reduction ordinal -> previous reduce call
    std::vector<uint64_t> sig;            // 3 per call + 1 step grant
    std::vector<CpBuffers> slots;
    std::vector<std::vector<uint8_t>> prod, out, expect;
    std::vector<uint32_t> elems, mode;
    hm_rdma_engine_t eng{};
    std::vector<GpuOp> ops;
    std::vector<int> node_first, node_count;
    std::vector<uint8_t> node_unordered, node_is_cp;
    // control state
    int host_call = 0, host_phase = 0;
    bool host_done = false, host_failed = false;
    int host_status = 0;
    int gpu_op = 0;
    bool gpu_done = false;
    uint32_t producer_left = 0;
    int pending_done = -1;
    std::vector<uint8_t> granted_flag, produced_flag;
    bool device_error = false;
    bool fabric_fatal = false;
    // accounting
    uint64_t turns = 0, gpu_blocked_turns = 0, host_blocked_turns = 0;
    uint64_t copies_in = 0, copies_out = 0, host_signals = 0, gpu_signals = 0;
    std::vector<std::string> errors;
    hm_rdma_collective_t wire{};

    uint64_t *sig_ptr(int call, uint8_t kind) {
        if (kind == SK_GRANTED) return &sig[3 * size_t(calls_count)];
        return &sig[3 * size_t(call) + kind];
    }
    const uint64_t *sig_ptr(int call, uint8_t kind) const {
        if (kind == SK_GRANTED) return &sig[3 * size_t(calls_count)];
        return &sig[3 * size_t(call) + kind];
    }
    uint64_t *acquired(unsigned i) { return sig_ptr(int(i), SK_ACQUIRED); }
    uint64_t *ready(unsigned i) { return sig_ptr(int(i), SK_READY); }
    uint64_t *done(unsigned i) { return sig_ptr(int(i), SK_DONE); }
    const uint64_t *acquired(unsigned i) const { return sig_ptr(int(i), SK_ACQUIRED); }
    const uint64_t *ready(unsigned i) const { return sig_ptr(int(i), SK_READY); }
    const uint64_t *done(unsigned i) const { return sig_ptr(int(i), SK_DONE); }

    void err(const std::string &m) {
        if (errors.size() < 32) errors.push_back(m);
    }

    // --- program, exactly CpProgram::CpProgram() (cp_graph.cpp:12-25) ------
    void build_program() {
        calls.clear();
        calls.push_back(CpCall{cfg.hidden, false, -1});
        for (uint32_t layer = 0; layer < cfg.layers; ++layer) {
            const bool engram_layer =
                cfg.engram && (layer == uint32_t(kEngramLayers[0]) || layer == uint32_t(kEngramLayers[1]));
            if (engram_layer) {
                calls.push_back(CpCall{0, false, int(layer)});
                calls.push_back(CpCall{cfg.engram_cols, true, -1});
            }
            calls.push_back(CpCall{cfg.hidden, false, -1});
            calls.push_back(CpCall{cfg.hidden, true, -1});
        }
        calls_count = uint32_t(calls.size());
        reduce_of_call.assign(calls_count, -1);
        call_of_reduce.clear();
        for (uint32_t i = 0; i < calls_count; ++i)
            if (calls[i].cols) { reduce_of_call[i] = int(call_of_reduce.size()); call_of_reduce.push_back(int(i)); }
        reduce_count = uint32_t(call_of_reduce.size());
        prev_reduce_call.assign(reduce_count, -1);
        for (uint32_t r = 0; r < reduce_count; ++r)
            prev_reduce_call[r] = r ? call_of_reduce[r - 1] : -1;
        sig.assign(3 * size_t(calls_count) + 1, 0);
        slots.assign(calls_count, CpBuffers{nullptr, nullptr});
        elems.assign(calls_count, 0);
        mode.assign(calls_count, 0);
        prod.assign(calls_count, {});
        out.assign(calls_count, {});
        expect.assign(calls_count, {});
        for (uint32_t i = 0; i < calls_count; ++i) {
            if (!calls[i].cols) continue;
            elems[i] = cfg.rows * calls[i].cols;
            mode[i] = bf16_mode(elems[i], calls[i].fp32);
            const bool in_bf16 = bf16_input(mode[i]), out_bf16 = bf16_output(mode[i]);
            prod[i].assign(size_t(elems[i]) * (in_bf16 ? 2u : 4u), 0);
            out[i].assign(size_t(elems[i]) * (out_bf16 ? 2u : 4u), 0);
            expect[i].assign(out[i].size(), 0);
        }
        granted_flag.assign(reduce_count, 0);
        produced_flag.assign(reduce_count, 0);
        peer_data = std::make_shared<PeerData>();
        peer_data->call_of_reduce = call_of_reduce;
        peer_data->elems = elems;
        peer_data->mode = mode;
    }

    // --- captured GPU stream, exactly init()/reduce()/wait_engram() -------
    void build_gpu_stream() {
        ops.clear();
        node_first.clear();
        node_count.clear();
        node_unordered.clear();
        node_is_cp.clear();
        auto new_node = [&](bool unordered, bool is_cp) {
            node_first.push_back(int(ops.size()));
            node_count.push_back(0);
            node_unordered.push_back(unordered ? 1 : 0);
            node_is_cp.push_back(is_cp ? 1 : 0);
            return int(node_first.size()) - 1;
        };
        auto push = [&](GpuOp o, int node) {
            o.node = node;
            ops.push_back(o);
            node_count[size_t(node)]++;
        };
        for (uint32_t i = 0; i < calls_count; ++i) {
            const CpCall &c = calls[i];
            if (!c.cols) {
                // cp_graph.cpp:96-100 wait_engram: one wait node on c.done.
                int n = new_node(false, true);
                push(GpuOp{Op::Wait, int(i), -1, int(i), SK_DONE, 1}, n);
                // ops::dequant_engram_rows(..., guard) is an engine kernel that
                // re-reads the same word; it is not a CP graph node.
                int n2 = new_node(false, false);
                push(GpuOp{Op::Dequant, int(i), -1, int(i), SK_DONE, 0}, n2);
                continue;
            }
            int n = new_node(false, false);   // producer kernels: engine, not CP
            push(GpuOp{Op::Producer, int(i), -1, -1, SK_GRANTED, 0}, n);
            const int prev = prev_reduce_call[size_t(reduce_of_call[i])];
            // The re-point needs a previous reduction's done word. The first
            // reduction has none, so it keeps its own grant signal and node.
            const bool repoint = v.guard_prev_done && prev >= 0;
            if (v.acq_wait_node || (v.guard_prev_done && prev < 0)) {
                int nw = new_node(false, true);
                push(GpuOp{Op::Wait, int(i), -1, int(i), SK_ACQUIRED, 1}, nw);
            }
            int guard_call = int(i);
            uint8_t guard_kind = SK_ACQUIRED;
            if (v.step_grant || v.predict_grant) { guard_call = -1; guard_kind = SK_GRANTED; }
            else if (repoint) { guard_call = prev; guard_kind = SK_DONE; }
            int nc = new_node(false, true);
            push(GpuOp{Op::CopyIn, int(i), -1, guard_call, guard_kind, 0}, nc);
            if (v.split_batch) {
                int n1 = new_node(false, true);
                push(GpuOp{Op::Write, int(i), -1, int(i), SK_READY, 1}, n1);
                int n2 = new_node(false, true);
                push(GpuOp{Op::Wait, int(i), -1, int(i), SK_DONE, 1}, n2);
            } else {
                int n1 = new_node(v.batch_unordered, true);
                push(GpuOp{Op::Write, int(i), -1, int(i), SK_READY, 1}, n1);
                push(GpuOp{Op::Wait, int(i), -1, int(i), SK_DONE, 1}, n1);
            }
            int n3 = new_node(false, true);
            push(GpuOp{Op::CopyOut, int(i), -1, int(i), SK_DONE, 0}, n3);
        }
    }

    uint32_t gpu_nodes() const { return uint32_t(node_first.size()); }
    uint32_t cp_nodes() const {
        uint32_t n = 0;
        for (uint8_t f : node_is_cp) n += f ? 1u : 0u;
        return n;
    }
    // Signal words the real runtime would allocate for this variant.
    uint32_t signal_words() const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < calls_count; ++i) {
            if (!calls[i].cols) { ++n; continue; }              // done only
            ++n;                                                 // done
            ++n;                                                 // ready
            const int prev = prev_reduce_call[size_t(reduce_of_call[i])];
            const bool repoint = v.guard_prev_done && prev >= 0;
            if (!(v.step_grant || v.predict_grant) && !repoint) ++n;   // acquired
        }
        if (v.step_grant || v.predict_grant) ++n;                // step grant
        return n;
    }

    // --- transport setup --------------------------------------------------
    void setup_transport() {
        eng = hm_rdma_engine_t{};
        eng.slots = cfg.slots;
        eng.node_id = cfg.node_id;
        eng.slot_stride = 0;
        for (uint32_t i = 0; i < calls_count; ++i)
            if (calls[i].cols) eng.slot_stride = std::max<uint64_t>(eng.slot_stride, elems[i] * 4u);
        eng.slot_stride = (eng.slot_stride + 4095u) & ~uint64_t(4095u);
        const size_t pool = size_t(eng.slot_stride) * cfg.slots + cfg.pool_base_offset + 4096;
        tx_pool_.assign(pool, 0);
        out_pool_.assign(pool, 0);
        rx_pool_[0].assign(pool, 0);
        rx_pool_[1].assign(pool, 0);
        eng.tx_pool = tx_pool_.data() + cfg.pool_base_offset;
        eng.out_pool = out_pool_.data() + cfg.pool_base_offset;
        eng.rx_pool[0] = rx_pool_[0].data() + cfg.pool_base_offset;
        eng.rx_pool[1] = rx_pool_[1].data() + cfg.pool_base_offset;
        eng.seq_base = 0;
        eng.payload_by_call.clear();
        for (uint32_t r = 0; r < reduce_count; ++r) {
            const uint32_t i = uint32_t(call_of_reduce[r]);
            eng.payload_by_call.push_back(elems[i] * 4u);
        }
        eng.rx_delay = cfg.rx_delay;
        eng.tx_delay = cfg.tx_delay;
        eng.peer_last_rx_seq[0] = eng.peer_last_rx_seq[1] = -1;
        peer_src = std::make_shared<PeerSource>();
        peer_src->fill = [pd = peer_data](uint64_t seq, uint32_t peer, uint8_t *dst, size_t n) {
            (void)n;
            const uint32_t r = uint32_t(seq - pd->seq_base);
            const uint32_t i = uint32_t(pd->call_of_reduce[r]);
            fill_partial(pd->step, r, peer, pd->elems[i], bf16_input(pd->mode[i]), dst);
        };
        eng.peers = peer_src.get();
    }

    // --- per-step reset (CpProgram::replay, cp_graph.cpp:160-180) -------
    void begin_step(uint32_t s) {
        step = s;
        if (peer_data) peer_data->step = s;
        for (auto &x : sig) x = 0;
        host_call = 0; host_phase = 0; host_done = false; host_failed = false; host_status = 0;
        gpu_op = 0; gpu_done = false; producer_left = 0;
        pending_done = -1; pending_value = 1;
        std::fill(granted_flag.begin(), granted_flag.end(), 0);
        std::fill(produced_flag.begin(), produced_flag.end(), 0);
        device_error = false; fabric_fatal = false;
        for (auto &sl : slots) sl = CpBuffers{nullptr, nullptr};
        eng.seq_base = eng.next_seq;
        if (peer_data) peer_data->seq_base = eng.seq_base;
        enter_op();
        if (v.predict_grant) {
            for (uint32_t r = 0; r < reduce_count; ++r) {
                const uint32_t i = uint32_t(call_of_reduce[r]);
                const uint64_t seq = eng.seq_base + r;
                const uint32_t slot = uint32_t(seq % eng.slots);
                slots[i] = CpBuffers{tx_slot_ptr(&eng, seq % eng.slots),
                                     out_slot_ptr(&eng, slot)};
            }
            __atomic_store_n(sig_ptr(-1, SK_GRANTED), 1, __ATOMIC_RELEASE);
        }
    }

    // --- one modelled GPU operation --------------------------------------
    enum class GpuMove : uint8_t { Advance, Working, Blocked };
    void enter_op() {
        if (gpu_op < int(ops.size()) && ops[size_t(gpu_op)].op == Op::Producer)
            producer_left = cfg.producer_turns;
    }
    GpuMove gpu_try() const {
        if (gpu_op >= int(ops.size())) return GpuMove::Blocked;
        const GpuOp &o = ops[size_t(gpu_op)];
        if (o.op == Op::Producer)
            return producer_left ? GpuMove::Working : GpuMove::Advance;
        if (o.op == Op::Wait)
            return *sig_ptr(o.sig_call, o.sig_kind) >= o.value ? GpuMove::Advance
                                                                : GpuMove::Blocked;
        if (node_unordered[size_t(o.node)]) {
            // Hazard probe: if the ops of one batch node are unordered, a wait
            // inside the node blocks the write that precedes it.
            const int first = node_first[size_t(o.node)];
            const int last = std::min<int>(int(ops.size()), first + node_count[size_t(o.node)]);
            for (int k = first; k < last; ++k) {
                const GpuOp &later = ops[size_t(k)];
                if (later.op == Op::Wait && *sig_ptr(later.sig_call, later.sig_kind) < later.value)
                    return GpuMove::Blocked;
            }
        }
        return GpuMove::Advance;
    }

    void gpu_work() { if (producer_left) --producer_left; }
    void gpu_step() {
        const GpuOp &o = ops[size_t(gpu_op)];
        switch (o.op) {
        case Op::Producer: {
            const uint32_t i = uint32_t(o.call);
            const uint32_t r = uint32_t(reduce_of_call[i]);
            fill_partial(step, r, cfg.node_id, elems[i], bf16_input(mode[i]), prod[i].data());
            ++gpu_op;
            break;
        }
        case Op::Wait:
            ++gpu_op;
            break;
        case Op::Write: {
            // ready_write_value models a device-side failure on the doorbell.
            const uint64_t val = (o.sig_kind == SK_READY) ? ready_write_value : o.value;
            __atomic_store_n(sig_ptr(o.sig_call, o.sig_kind), val, __ATOMIC_RELEASE);
            ++gpu_signals;
            ++gpu_op;
            break;
        }
        case Op::CopyIn: {
            const uint32_t i = uint32_t(o.call);
            const uint32_t r = uint32_t(reduce_of_call[i]);
            const uint64_t seen =
                __atomic_load_n(sig_ptr(o.sig_call, o.sig_kind), __ATOMIC_ACQUIRE);
            if (!valid_signal(seen, 1)) {
                device_error = true;
                err("copy-in with invalid guard");
                ++gpu_op;
                break;
            }
            if (!granted_flag[r]) err("copy-in into a slot the transport never granted");
            if (!v.assume_base_zero && (!slots[i].tx || !slots[i].result))
                err("copy-in with unpublished slot pointers");
            uint8_t *dst = v.assume_base_zero ? eng.tx_pool
                                              : static_cast<uint8_t *>(slots[i].tx);
            std::memcpy(dst, prod[i].data(), prod[i].size());
            ++copies_in;
            ++gpu_op;
            break;
        }
        case Op::CopyOut: {
            const uint32_t i = uint32_t(o.call);
            const uint32_t r = uint32_t(reduce_of_call[i]);
            const uint64_t seen =
                __atomic_load_n(sig_ptr(o.sig_call, o.sig_kind), __ATOMIC_ACQUIRE);
            if (!valid_signal(seen, 1)) {
                device_error = true;
                err("copy-out with invalid guard");
                std::memset(out[i].data(), 0, out[i].size());
                ++gpu_op;
                break;
            }
            if (!produced_flag[r]) err("copy-out of a result the transport never produced");
            const uint8_t *src = v.assume_base_zero ? eng.out_pool
                                                    : static_cast<const uint8_t *>(slots[i].result);
            std::memcpy(out[i].data(), src, out[i].size());
            ++copies_out;
            ++gpu_op;
            break;
        }
        case Op::Dequant: {
            const uint64_t seen =
                __atomic_load_n(sig_ptr(o.sig_call, o.sig_kind), __ATOMIC_ACQUIRE);
            if (!valid_signal(seen, 1)) { device_error = true; err("dequant with invalid guard"); }
            ++gpu_op;
            break;
        }
        }
        if (gpu_op >= int(ops.size())) gpu_done = true;
        else enter_op();
    }

    // --- host phases, exactly CpProgram::progress() (cp_graph.cpp:117-158) -
    std::vector<HPhase> phases_for(uint32_t call) const {
        if (!calls[call].cols) return {HPhase::Prefetch, HPhase::PublishDone};
        return {HPhase::Acquire, HPhase::Publish, HPhase::WaitReady, HPhase::Allreduce,
                HPhase::Collect};
    }

    bool host_enabled() const {
        if (host_done || host_call >= int(calls_count)) return false;
        const HPhase p = phases_for(uint32_t(host_call))[size_t(host_phase)];
        if (p == HPhase::WaitReady) {
            if (v.drop_ready_check) return true;
            return __atomic_load_n(ready(uint32_t(host_call)), __ATOMIC_ACQUIRE) >= 1;
        }
        return true;
    }

    // The GPU's copy-in guard for this call decides whether the host must
    // publish a per-call grant word at all.
    bool publishes_acquired(uint32_t call) const {
        if (v.step_grant || v.predict_grant) return false;
        const int prev = prev_reduce_call[size_t(reduce_of_call[call])];
        return !(v.guard_prev_done && prev >= 0);
    }

    void publish_done(int call, uint64_t value) {
        __atomic_store_n(done(uint32_t(call)), value, __ATOMIC_RELEASE);
        ++host_signals;
    }

    // cp_graph.cpp:120-127 fail(): poison every remaining signal, fail fast.
    void host_fail(int i, int status) {
        fabric_fatal = true;
        host_failed = true;
        host_status = status;
        if (pending_done >= 0) {
            publish_done(pending_done, HM_RDMA_SIGNAL_ERROR);
            pending_done = -1;
        }
        for (int j = i; j < int(calls_count); ++j) {
            if (publishes_acquired(uint32_t(j)))
                __atomic_store_n(acquired(uint32_t(j)), HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
            __atomic_store_n(done(uint32_t(j)), HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
        }
        if (v.step_grant || v.predict_grant)
            __atomic_store_n(sig_ptr(-1, SK_GRANTED), HM_RDMA_SIGNAL_ERROR, __ATOMIC_RELEASE);
        host_done = true;
    }

    void host_step() {
        const uint32_t i = uint32_t(host_call);
        const HPhase p = phases_for(i)[size_t(host_phase)];
        switch (p) {
        case HPhase::Acquire: {
            const CpCall &c = calls[i];
            const unsigned elems_i = elems[i];
            std::memset(&wire, 0, sizeof(wire));
            const hm_transport_status_t st =
                hm_rdma_engine_acquire_ex(&eng, elems_i * 4u, mode[i], 0, 0, 0, &wire);
            if (st != HM_TRANSPORT_OK) { host_fail(int(i), 1); return; }
            const void *result = hm_rdma_collective_result_storage(&eng, &wire);
            if (!wire.tx || !result || wire.input_bytes != elems_i * (c.fp32 ? 4u : 2u) ||
                wire.input_dtype != (c.fp32 ? HM_RDMA_DTYPE_FP32 : HM_RDMA_DTYPE_BF16) ||
                wire.output_bytes != elems_i * 2u || wire.output_dtype != HM_RDMA_DTYPE_BF16) {
                host_fail(int(i), 2);
                return;
            }
            slots[i] = CpBuffers{wire.tx, result};
            granted_flag[size_t(reduce_of_call[i])] = 1;
            ++host_phase;
            break;
        }
        case HPhase::Publish: {
            if (publishes_acquired(i)) {
                __atomic_store_n(acquired(i), 1, __ATOMIC_RELEASE);
                ++host_signals;
            }
            if (v.defer_done && pending_done >= 0) {
                publish_done(pending_done, pending_value);
                pending_done = -1;
            }
            ++host_phase;
            break;
        }
        case HPhase::WaitReady: {
            if (v.drop_ready_check) { ++host_phase; break; }   // negative control
            const uint64_t seen = __atomic_load_n(ready(i), __ATOMIC_ACQUIRE);
            if (!valid_signal(seen, 1)) { host_fail(int(i), 3); return; }
            ++host_phase;
            break;
        }
        case HPhase::Allreduce: {
            const hm_transport_status_t st = hm_rdma_engine_allreduce(&eng, &wire);
            if (st != HM_TRANSPORT_OK) { host_fail(int(i), 4); return; }
            if (wire.result != slots[i].result) { host_fail(int(i), 5); return; }
            produced_flag[size_t(reduce_of_call[i])] = 1;
            ++host_phase;
            break;
        }
        case HPhase::Collect: {
            if (v.defer_done) { pending_done = int(i); pending_value = 1; }
            else publish_done(int(i), 1);
            ++host_phase;
            break;
        }
        case HPhase::Prefetch: {
            if (prefetch_fail_call >= 0 && int(i) == prefetch_fail_call) { host_fail(int(i), 6); return; }
            ++host_phase;
            break;
        }
        case HPhase::PublishDone:
            publish_done(int(i), 1);
            ++host_phase;
            break;
        case HPhase::End:
            break;
        }
        const auto phases = phases_for(i);
        if (host_phase >= int(phases.size())) {
            host_phase = 0;
            ++host_call;
            if (host_call >= int(calls_count)) {
                if (pending_done >= 0) { publish_done(pending_done, pending_value); pending_done = -1; }
                host_done = true;
            }
        }
    }

    // --- expected bytes ---------------------------------------------------
    void build_expect() {
        std::vector<uint8_t> p[HM_RDMA_WORLD_SIZE];
        for (uint32_t r = 0; r < reduce_count; ++r) {
            const uint32_t i = uint32_t(call_of_reduce[r]);
            const size_t n = prod[i].size();
            for (uint32_t rank = 0; rank < HM_RDMA_WORLD_SIZE; ++rank) {
                p[rank].assign(n, 0);
                fill_partial(step, r, rank, elems[i], bf16_input(mode[i]), p[rank].data());
            }
            reference_reduce(elems[i], bf16_input(mode[i]), bf16_output(mode[i]), p[0].data(),
                             p[1].data(), p[2].data(), expect[i].data());
        }
    }

    uint64_t digest_actual() const {
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t i = 0; i < calls_count; ++i)
            if (calls[i].cols) h = fnv1a(out[i].data(), out[i].size(), h);
        return h;
    }
    uint64_t digest_expect() const {
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t i = 0; i < calls_count; ++i)
            if (calls[i].cols) h = fnv1a(expect[i].data(), expect[i].size(), h);
        return h;
    }

    uint64_t engine_key() const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(uint64_t(eng.in_flight));
        mix(eng.next_seq);
        mix(eng.tx_countdown);
        mix(eng.completed_wr_total);
        mix(eng.posted_wr_total);
        mix(uint64_t(eng.fatal));
        for (uint32_t i = 0; i < cfg.slots; ++i) mix(eng.tx_last_wr[i]);
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            mix(uint64_t(eng.peer_last_rx_seq[i]));
            mix(eng.rx_countdown[i]);
            mix(uint64_t(eng.rx_arrived[i]));
        }
        return h;
    }

    // --- state key for the bounded search (control only) -----------------
    uint64_t state_key() const {
        uint64_t h = 1469598103934665603ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(uint64_t(host_call));
        mix(uint64_t(host_phase));
        mix(uint64_t(gpu_op));
        mix(uint64_t(producer_left));
        mix(uint64_t(pending_done + 2));
        mix(uint64_t(eng.in_flight));
        mix(eng.next_seq);
        mix(eng.tx_countdown);
        mix(uint64_t(device_error));
        mix(uint64_t(fabric_fatal));
        mix(uint64_t(host_failed));
        mix(engine_key());
        for (uint32_t i = 0; i < calls_count; ++i) {
            mix(*acquired(i)); mix(*ready(i)); mix(*done(i));
        }
        mix(*sig_ptr(-1, SK_GRANTED));
        for (uint32_t r = 0; r < reduce_count; ++r) {
            mix(granted_flag[r]);
            mix(produced_flag[r]);
        }
        return h;
    }

    uint32_t step = 0;
    int prefetch_fail_call = -1;
    uint64_t pending_value = 1;
    uint64_t ready_write_value = 1;   // fault knob: 1 = healthy, ERROR = device fault
    std::shared_ptr<PeerData> peer_data;
    std::shared_ptr<PeerSource> peer_src;
    std::vector<uint8_t> tx_pool_, out_pool_, rx_pool_[2];
};

}  // namespace x05
