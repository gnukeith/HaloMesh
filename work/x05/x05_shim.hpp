// x05_shim.hpp — CPU shim for the reference-v8 RDMA fabric, built against the
// REAL public header (transport/include/halomesh_transport.h, read-only input).
//
// No HIP, no libibverbs, no device, no sockets. Every function below either
//   (a) is a verbatim extract of reference-v8 source, cited by file:line, or
//   (b) is a shim that reproduces the observable contract of the real function
//       (status codes, field semantics, ordering, failure publication).
// verify_x05_facts.py re-reads the read-only inputs and checks every extract.
#pragma once

#include "halomesh_transport.h"

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <vector>
#include <array>
#include <functional>

namespace x05 {

// ---------------------------------------------------------------------------
// Verbatim extracts. Bodies copied from reference-v8; only the enclosing
// namespace differs. Text equality is checked by verify_x05_facts.py.
// ---------------------------------------------------------------------------

// transport/src/reduce3.hpp:20-37 (anonymous namespace in the original).
inline float widen(float value) { return value; }
inline float widen(uint16_t value) { return hm_rdma_bf16_to_f32(value); }
// Addition may commute even without fast-math. Preserve the first NaN payload
// when both operands are NaNs, including an invalid sum from the first add.
inline float rank_add(float a, float b) {
    return a != a ? a + a : a + b;
}
template <typename In, typename Out>
void scalar_reduce(const In *a, const In *b, const In *c, Out *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float s = rank_add(rank_add(widen(a[i]), widen(b[i])), widen(c[i]));
        if constexpr (std::is_same_v<Out, float>) out[i] = s;
        else out[i] = hm_rdma_f32_to_bf16_rne(s);
    }
}

// Mode predicates, transport/src/rdma_fabric.cpp:55-75 (is_one_round /
// is_two_round / bf16_input / bf16_output).
inline bool is_one_round(uint32_t mode) {
    return mode == HM_RDMA_MODE_ONE_ROUND_FP32 || mode == HM_RDMA_MODE_ONE_ROUND_BF16 ||
           mode == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 ||
           mode == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
}
inline bool is_two_round(uint32_t mode) {
    return mode == HM_RDMA_MODE_TWO_ROUND_FP32 || mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ||
           mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG;
}
inline bool bf16_input(uint32_t mode) {
    return mode == HM_RDMA_MODE_ONE_ROUND_BF16 || mode == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 ||
           mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG;
}
inline bool bf16_output(uint32_t mode) {
    return mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG || mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG ||
           mode == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 ||
           mode == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
}

// ---------------------------------------------------------------------------
// Independent reference math. Deliberately NOT the source algorithm: the BF16
// rounding is derived from the tie rule instead of the source's bias add, and
// the NaN rule is expressed as "quiet the first NaN operand". A bit-exact match
// therefore means two independent implementations agree.
// ---------------------------------------------------------------------------
inline uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float f32_from_bits(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float ref_widen(uint16_t b) { return f32_from_bits(uint32_t(b) << 16); }
inline uint16_t ref_round_bf16(float v) {
    const uint32_t u = f32_bits(v);
    const bool is_nan = (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u;
    if (is_nan) return uint16_t((u >> 16) | 0x0040u);       // quiet, keep payload
    const uint32_t hi = u >> 16, lo = u & 0xffffu;
    uint32_t out = hi;
    if (lo > 0x8000u || (lo == 0x8000u && (hi & 1u))) out = hi + 1u;  // RNE
    return uint16_t(out);
}
inline float ref_rank_add(float a, float b) {
    if (a != a) return f32_from_bits(f32_bits(a) | 0x00400000u);     // quiet first NaN
    return a + b;                                                    // x86 keeps b's NaN
}

// Shim-only negative-control switches. They never run unless a test arms them.
inline bool g_swap_rank_order = false;   // reduce (p1+p0)+p2 instead of (p0+p1)+p2
inline bool g_bf16_trunc = false;        // truncate instead of round-to-nearest-even
inline uint16_t trunc_bf16(float v) {
    const uint32_t u = f32_bits(v);
    const bool is_nan = (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u;
    if (is_nan) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t(u >> 16);
}
template <typename In, typename Out>
void faulty_reduce(const In *a, const In *b, const In *c, Out *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float s = rank_add(rank_add(widen(a[i]), widen(b[i])), widen(c[i]));
        if constexpr (std::is_same_v<Out, float>) out[i] = s;
        else out[i] = trunc_bf16(s);
    }
}

// ---------------------------------------------------------------------------
// Shim engine. Subset of transport/src/rdma_runtime.hpp:99-140 that the
// acquire/allreduce contract touches, plus shim-only scheduling knobs.
// ---------------------------------------------------------------------------
struct PeerSource {
    // Fill peer `peer`'s wire partials for collective `seq` (n bytes).
    std::function<void(uint64_t seq, uint32_t peer, uint8_t *dst, size_t n)> fill;
};

}  // namespace x05

struct hm_rdma_engine {
    // --- contract fields -------------------------------------------------
    uint32_t slots = HM_RDMA_RING_DEPTH;
    uint64_t slot_stride = 0;
    uint8_t *tx_pool = nullptr;
    uint8_t *out_pool = nullptr;
    uint8_t *rx_pool[HM_RDMA_LINKS] = {nullptr, nullptr};
    uint64_t tx_dirty[HM_RDMA_MAX_SLOTS]{};
    uint64_t out_dirty[HM_RDMA_MAX_SLOTS]{};
    uint64_t rx_dirty[HM_RDMA_MAX_SLOTS]{};
    uint64_t next_seq = 0;
    bool in_flight = false;
    uint64_t acquired_seq = 0, acquired_payload = 0, acquired_wire_bytes = 0;
    uint64_t acquired_tx_slot = 0;
    uint32_t acquired_slot = 0, acquired_mode = 0, acquired_tail_cols = 0;
    uint32_t acquired_rows = 0, acquired_cols = 0;
    void *acquired_tx = nullptr;
    uint32_t acquired_input_dtype = 0, acquired_output_dtype = 0;
    uint64_t acquired_input_bytes = 0, acquired_output_bytes = 0;
    int64_t peer_last_rx_seq[HM_RDMA_LINKS] = {-1, -1};
    uint64_t posted_wr_total = 0, completed_wr_total = 0;
    uint64_t tx_last_wr[HM_RDMA_MAX_SLOTS]{};
    // --- shim-only ------------------------------------------------------
    uint32_t node_id = 0;
    uint32_t max_payload_bytes = 1u << 24;
    uint64_t seq_base = 0;                       // seq of the first CP reduction
    std::vector<uint32_t> payload_by_call;        // logical FP32 payload bytes
    x05::PeerSource *peers = nullptr;
    // Asynchronous completion: how many pump turns peers' data needs to land,
    // and how many turns our own TX WR needs to complete (the real acquire
    // waits for it: forward.cpp:1949 "acquire waits for the previous post
    // reader"). Both model latency, never time.
    uint32_t rx_delay = 0, tx_delay = 0;
    uint64_t rx_countdown[HM_RDMA_LINKS]{};
    uint64_t tx_countdown = 0;
    bool rx_arrived[HM_RDMA_LINKS]{};
    // Fault injection.
    int fail_acquire_call = -1, fail_allreduce_call = -1;
    bool fatal = false;
    // Accounting the chain is graded on.
    uint64_t acquires = 0, allreduces = 0, acquire_spins = 0, allreduce_spins = 0;
    uint64_t shrink_clear_bytes = 0;
    void (*pump)(void *) = nullptr;
    void *pump_ctx = nullptr;
};

namespace x05 {

inline uint8_t *tx_slot_ptr(hm_rdma_engine_t *e, uint64_t slot) {
    return e->tx_pool + slot * e->slot_stride;
}
inline uint8_t *out_slot_ptr(hm_rdma_engine_t *e, uint64_t slot) {
    return e->out_pool + slot * e->slot_stride;
}
inline uint8_t *rx_slot_ptr(hm_rdma_engine_t *e, uint32_t link, uint64_t slot) {
    return e->rx_pool[link] + slot * e->slot_stride;
}
inline void pump(hm_rdma_engine_t *e) { if (e->pump) e->pump(e->pump_ctx); }

}  // namespace x05

// ---------------------------------------------------------------------------
// Public ABI implemented by this shim. Signatures are the real header's.
// ---------------------------------------------------------------------------
extern "C" {

float hm_rdma_bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t hm_rdma_f32_to_bf16_rne(float value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

void hm_rdma_reduce3_fp32(const float *p0, const float *p1, const float *p2, float *out,
                          size_t n_floats) {
    x05::scalar_reduce(p0, p1, p2, out, n_floats);
}
void hm_rdma_reduce3_bf16(const uint16_t *p0, const uint16_t *p1, const uint16_t *p2,
                          float *out, size_t n_elems) {
    x05::scalar_reduce(p0, p1, p2, out, n_elems);
}
void hm_rdma_reduce3_to_bf16(const float *p0, const float *p1, const float *p2, uint16_t *out,
                             size_t n_elems) {
    x05::scalar_reduce(p0, p1, p2, out, n_elems);
}
void hm_rdma_reduce3_bf16_to_bf16(const uint16_t *p0, const uint16_t *p1, const uint16_t *p2,
                                  uint16_t *out, size_t n_elems) {
    x05::scalar_reduce(p0, p1, p2, out, n_elems);
}

hm_transport_status_t hm_rdma_shard_bounds(uint64_t payload_bytes, uint64_t bounds[4]) {
    if (bounds == nullptr || payload_bytes == 0 || payload_bytes > UINT64_MAX - 63) {
        return HM_TRANSPORT_E_INVALID;
    }
    uint64_t blocks = (payload_bytes + 63) / 64;
    uint64_t base = blocks / 3;
    uint64_t rem = blocks % 3;
    uint64_t cursor_blocks = 0;
    bounds[0] = 0;
    for (uint32_t r = 0; r < 3; ++r) {
        cursor_blocks += base + (r < rem ? 1 : 0);
        uint64_t byte_bound = cursor_blocks * 64;
        if (byte_bound > payload_bytes) {
            byte_bound = payload_bytes;
        }
        bounds[r + 1] = byte_bound;
    }
    if (bounds[3] != payload_bytes || bounds[0] > bounds[1] ||
        bounds[1] > bounds[2] || bounds[2] > bounds[3]) {
        return HM_TRANSPORT_E_INVALID;
    }
    return HM_TRANSPORT_OK;
}

int hm_rdma_credit_ok(uint64_t seq, int64_t peer_consumed_seq, uint32_t slots) {
    if (slots == 0) {
        return 0;
    }
    if (seq < static_cast<uint64_t>(slots)) {
        return 1;
    }
    if (peer_consumed_seq < 0) {
        return 0;
    }
    return static_cast<uint64_t>(peer_consumed_seq) >=
                   seq - static_cast<uint64_t>(slots)
               ? 1
               : 0;
}

int hm_rdma_ring_slot_reusable(uint64_t seq, uint32_t slots, int64_t peer_last_rx_seq) {
    if (slots < 2) {
        return 0;
    }
    if (seq < slots) {
        return 1;
    }
    if (peer_last_rx_seq < 0) {
        return 0;
    }
    uint64_t need = seq - slots + 1;
    return static_cast<uint64_t>(peer_last_rx_seq) >= need ? 1 : 0;
}

uint32_t hm_rdma_engine_peek_slot(const hm_rdma_engine_t *engine) {
    return engine ? static_cast<uint32_t>(engine->next_seq % engine->slots) : 0u;
}

const void *hm_rdma_collective_result_storage(const hm_rdma_engine_t *engine,
                                              const hm_rdma_collective_t *collective) {
    if (collective == nullptr) {
        return nullptr;
    }
    if (collective->result_storage != nullptr) {
        return collective->result_storage;
    }
    if (engine == nullptr || engine->out_pool == nullptr ||
        collective->slot >= engine->slots) {
        return nullptr;
    }
    return static_cast<const uint8_t *>(engine->out_pool) +
           static_cast<uint64_t>(collective->slot) * engine->slot_stride;
}

// Shim of rdma_fabric.cpp:3608-3781. Same rejections, same field semantics,
// same in_flight ownership, same shrink_clear, same credit spin.
hm_transport_status_t hm_rdma_engine_acquire_ex(hm_rdma_engine_t *engine, uint32_t payload_bytes,
                                                uint32_t mode, uint32_t rows, uint32_t cols,
                                                uint32_t tail_cols,
                                                hm_rdma_collective_t *out_collective) {
    if (engine == nullptr || out_collective == nullptr) return HM_TRANSPORT_E_INVALID;
    if (engine->fatal) return HM_TRANSPORT_E_FATAL;
    if (engine->in_flight || payload_bytes == 0 ||
        payload_bytes > engine->max_payload_bytes || (payload_bytes % 4) != 0 ||
        (!x05::is_one_round(mode) && !x05::is_two_round(mode))) {
        return HM_TRANSPORT_E_INVALID;
    }
    const bool one_round = x05::is_one_round(mode);
    const uint64_t wire_bytes = x05::bf16_input(mode) ? payload_bytes / 2 : payload_bytes;
    const uint64_t out_bytes = x05::bf16_output(mode) ? payload_bytes / 2 : payload_bytes;
    if (mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG && wire_bytes <= 128) {
        return HM_TRANSPORT_E_INVALID;
    }
    const uint64_t seq = engine->next_seq;
    const uint32_t slot = static_cast<uint32_t>(seq % engine->slots);
    const int call = static_cast<int>(seq - engine->seq_base);
    if (engine->fail_acquire_call >= 0 && call == engine->fail_acquire_call) {
        engine->fatal = true;
        return HM_TRANSPORT_E_RDMA_PORT_DOWN;
    }
    // Credit + our own TX completion, exactly as the real acquire does.
    for (uint64_t spins = 0;; ++spins) {
        bool ready = true;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            if (!hm_rdma_ring_slot_reusable(seq, engine->slots, engine->peer_last_rx_seq[i]))
                ready = false;
        }
        const uint64_t prev_wr = engine->tx_last_wr[slot];
        if (prev_wr != 0 && engine->completed_wr_total < prev_wr) ready = false;
        if (ready) break;
        ++engine->acquire_spins;
        if (spins > 4096) { engine->fatal = true; return HM_TRANSPORT_E_CREDIT_TIMEOUT; }
        if (engine->tx_countdown) { --engine->tx_countdown; if (!engine->tx_countdown) {
            engine->completed_wr_total = engine->posted_wr_total; } }
        x05::pump(engine);
    }
    // shrink_clear: the real code memsets the stale tail of a smaller payload.
    auto shrink_clear = [&](uint8_t *base, uint64_t &dirty, uint64_t need) {
        if (need < dirty) {
            std::memset(base + need, 0, static_cast<size_t>(dirty - need));
            engine->shrink_clear_bytes += dirty - need;
        }
        dirty = need;
    };
    shrink_clear(x05::tx_slot_ptr(engine, seq % engine->slots), engine->tx_dirty[slot],
                 wire_bytes);
    shrink_clear(x05::out_slot_ptr(engine, slot), engine->out_dirty[slot], out_bytes);
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
        shrink_clear(x05::rx_slot_ptr(engine, i, slot), engine->rx_dirty[slot], wire_bytes);

    engine->acquired_seq = seq;
    engine->acquired_payload = payload_bytes;
    engine->acquired_wire_bytes = wire_bytes;
    engine->acquired_slot = slot;
    engine->acquired_tx_slot = seq % engine->slots;
    engine->acquired_mode = mode;
    engine->acquired_tail_cols = tail_cols;
    engine->acquired_rows = rows;
    engine->acquired_cols = cols;
    engine->acquired_tx = x05::tx_slot_ptr(engine, engine->acquired_tx_slot);
    engine->acquired_input_dtype = x05::bf16_input(mode) ? HM_RDMA_DTYPE_BF16 : HM_RDMA_DTYPE_FP32;
    engine->acquired_output_dtype =
        x05::bf16_output(mode) ? HM_RDMA_DTYPE_BF16 : HM_RDMA_DTYPE_FP32;
    engine->acquired_input_bytes = wire_bytes;
    engine->acquired_output_bytes = out_bytes;
    std::memset(out_collective, 0, sizeof(*out_collective));
    out_collective->slot = slot;
    out_collective->payload_bytes = payload_bytes;
    out_collective->protocol = one_round ? 0u : 1u;
    out_collective->mode = mode;
    out_collective->tail_cols = tail_cols;
    out_collective->rows = rows;
    out_collective->cols = cols;
    out_collective->input_dtype = engine->acquired_input_dtype;
    out_collective->output_dtype = engine->acquired_output_dtype;
    out_collective->input_bytes = wire_bytes;
    out_collective->output_bytes = out_bytes;
    out_collective->seq = seq;
    out_collective->tx = engine->acquired_tx;
    out_collective->result = nullptr;
    out_collective->result_storage = x05::out_slot_ptr(engine, slot);
    engine->in_flight = true;
    ++engine->acquires;
    return HM_TRANSPORT_OK;
}

// Shim of rdma_fabric.cpp:3783-4262. Synchronous: post, wait both peers,
// rank-major reduce3 on the host, publish nothing (the caller publishes).
hm_transport_status_t hm_rdma_engine_allreduce(hm_rdma_engine_t *engine,
                                               hm_rdma_collective_t *collective) {
    if (engine == nullptr || collective == nullptr) return HM_TRANSPORT_E_INVALID;
    if (engine->fatal) return HM_TRANSPORT_E_FATAL;
    if (!engine->in_flight) return HM_TRANSPORT_E_INVALID;
    if (collective->seq != engine->acquired_seq ||
        collective->payload_bytes != engine->acquired_payload ||
        collective->mode != engine->acquired_mode ||
        collective->slot != engine->acquired_slot ||
        collective->tail_cols != engine->acquired_tail_cols ||
        collective->rows != engine->acquired_rows ||
        collective->cols != engine->acquired_cols ||
        collective->input_dtype != engine->acquired_input_dtype ||
        collective->output_dtype != engine->acquired_output_dtype ||
        collective->input_bytes != engine->acquired_input_bytes ||
        collective->output_bytes != engine->acquired_output_bytes ||
        reinterpret_cast<uint64_t>(collective->tx) !=
            reinterpret_cast<uint64_t>(engine->acquired_tx)) {
        engine->fatal = true;
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    }
    collective->result = nullptr;
    const uint64_t seq = engine->acquired_seq;
    const uint32_t slot = engine->acquired_slot;
    const uint32_t mode = engine->acquired_mode;
    const uint32_t local_rank = engine->node_id;
    const uint64_t wire_bytes = engine->acquired_wire_bytes;
    uint8_t *tx_bytes = reinterpret_cast<uint8_t *>(engine->acquired_tx);
    uint8_t *out = x05::out_slot_ptr(engine, slot);
    const int call = static_cast<int>(seq - engine->seq_base);
    if (engine->fail_allreduce_call >= 0 && call == engine->fail_allreduce_call) {
        engine->fatal = true;
        return HM_TRANSPORT_E_RDMA_TIMEOUT;
    }

    // Post: peers' partials become available after rx_delay pump turns.
    ++engine->posted_wr_total;
    engine->tx_last_wr[engine->acquired_tx_slot] = engine->posted_wr_total;
    engine->tx_countdown = engine->tx_delay;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        engine->rx_arrived[i] = false;
        engine->rx_countdown[i] = engine->rx_delay;
    }
    auto reduce_span = [&](uint64_t offset, uint64_t bytes, uint8_t *dst) {
        const uint8_t *p[HM_RDMA_WORLD_SIZE]{};
        // Peer identity: link 0 carries the first peer rank, link 1 the second.
        uint32_t peers[HM_RDMA_LINKS];
        uint32_t np = 0;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
            if (r != local_rank) peers[np++] = r;
        p[local_rank] = tx_bytes + offset;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
            p[peers[i]] = x05::rx_slot_ptr(engine, i, slot) + offset;
        const uint8_t *q0 = x05::g_swap_rank_order ? p[1] : p[0];   // negative control
        const uint8_t *q1 = x05::g_swap_rank_order ? p[0] : p[1];
        const uint8_t *q2 = p[2];
        if (x05::bf16_input(mode)) {
            auto a = reinterpret_cast<const uint16_t *>(q0);
            auto b = reinterpret_cast<const uint16_t *>(q1);
            auto c = reinterpret_cast<const uint16_t *>(q2);
            if (x05::bf16_output(mode)) {
                if (x05::g_bf16_trunc)
                    x05::faulty_reduce(a, b, c, reinterpret_cast<uint16_t *>(dst), bytes / 2);
                else
                    hm_rdma_reduce3_bf16_to_bf16(a, b, c, reinterpret_cast<uint16_t *>(dst), bytes / 2);
            } else {
                hm_rdma_reduce3_bf16(a, b, c, reinterpret_cast<float *>(dst), bytes / 2);
            }
        } else {
            auto a = reinterpret_cast<const float *>(q0);
            auto b = reinterpret_cast<const float *>(q1);
            auto c = reinterpret_cast<const float *>(q2);
            if (x05::bf16_output(mode)) {
                if (x05::g_bf16_trunc)
                    x05::faulty_reduce(a, b, c, reinterpret_cast<uint16_t *>(dst), bytes / 4);
                else
                    hm_rdma_reduce3_to_bf16(a, b, c, reinterpret_cast<uint16_t *>(dst), bytes / 4);
            } else {
                hm_rdma_reduce3_fp32(a, b, c, reinterpret_cast<float *>(dst), bytes / 4);
            }
        }
    };
    // wait_links: both peers' DATA for this seq.
    uint32_t link_peer[HM_RDMA_LINKS];
    {
        uint32_t np = 0;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
            if (r != local_rank) link_peer[np++] = r;
    }
    for (uint64_t spins = 0;; ++spins) {
        bool done = true;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            if (!engine->rx_arrived[i]) {
                if (engine->rx_countdown[i] == 0) {
                    if (engine->peers)
                        engine->peers->fill(seq, link_peer[i], x05::rx_slot_ptr(engine, i, slot),
                                            wire_bytes);
                    engine->rx_arrived[i] = true;
                    engine->peer_last_rx_seq[i] = static_cast<int64_t>(seq);
                } else {
                    --engine->rx_countdown[i];
                    done = false;
                }
            }
        }
        if (done) break;
        ++engine->allreduce_spins;
        if (spins > 8192) { engine->fatal = true; return HM_TRANSPORT_E_TIMEOUT; }
        x05::pump(engine);
    }
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
        if (engine->peer_last_rx_seq[i] != static_cast<int64_t>(seq)) {
            engine->fatal = true;
            return HM_TRANSPORT_E_RDMA_TAG_MISMATCH;
        }
    if (x05::is_one_round(mode)) {
        reduce_span(0, wire_bytes, out);
    } else {
        // Two-round RS+AG. Each element is reduced exactly once in rank-major
        // order with the mode's output dtype, so the result is bit-identical to
        // the one-round reduce of the same dtypes. Modelled shard by shard.
        uint64_t bounds[4] = {0, 0, 0, 0};
        if (hm_rdma_shard_bounds(wire_bytes, bounds) != HM_TRANSPORT_OK) {
            engine->fatal = true;
            return HM_TRANSPORT_E_INVALID;
        }
        const uint32_t divisor = mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2u : 1u;
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            if (bounds[r + 1] - bounds[r] == 0) { engine->fatal = true; return HM_TRANSPORT_E_INVALID; }
        }
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            const uint64_t off = bounds[r], len = bounds[r + 1] - bounds[r];
            if ((off % divisor) != 0 || (len % divisor) != 0) {
                engine->fatal = true;
                return HM_TRANSPORT_E_INVALID;
            }
            // Phase 1 (reduce-scatter) writes only the locally owned shard;
            // phase 2 (allgather) then copies it to the other two ranks.
            std::vector<uint8_t> shard(static_cast<size_t>(len / divisor));
            reduce_span(off, len, shard.data());
            std::memcpy(out + off / divisor, shard.data(), static_cast<size_t>(len / divisor));
        }
    }
    collective->result = out;
    engine->in_flight = false;
    engine->next_seq = seq + 1;
    if (!engine->tx_countdown) engine->completed_wr_total = engine->posted_wr_total;
    ++engine->allreduces;
    return HM_TRANSPORT_OK;
}

}  // extern "C"
