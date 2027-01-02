// y15_shim.hpp - CPU shim so the VERBATIM reference-v8 functions and the VERBATIM y15 patch
// headers compile and run on one core.  Nothing here re-derives the code under test: the
// functions in gen/*.inc are extracted byte-for-byte by tools/extract_v8.py and the two patch
// headers are the files that would ship.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

// ---- transport status (halomesh_transport.h:23-49, verbatim values) ------------------------
typedef enum hm_transport_status {
    HM_TRANSPORT_OK = 0,
    HM_TRANSPORT_E_INVALID = 1,
    HM_TRANSPORT_E_RDMA_TAG_MISMATCH = 14,
    HM_TRANSPORT_E_RDMA_PROTOCOL = 15,
    HM_TRANSPORT_E_CAPACITY = 23,
    HM_TRANSPORT_E_FATAL = 26
} hm_transport_status_t;

#define HM_RDMA_WORLD_SIZE 3u
#define HM_RDMA_LINKS 2u
#define HM_RDMA_INLINE_MAX_BYTES 96u

// Minimal engine view for the verbatim hm_rdma_allgather_bytes prologue.
struct hm_rdma_config_t {
    uint32_t node_id = 0;
    uint32_t max_payload_bytes = 0;
    uint32_t slots = 8;
};
struct hm_rdma_engine_t {
    hm_rdma_config_t cfg;
    uint64_t slot_stride = 0;
};

// ---- simulated one-round byte-slice wire ----------------------------------------------------
// Mirrors exchange_byte_slices (rdma_fabric.cpp:4722-4910): refuse while a collective is in
// flight, no-op on an empty collective, memcpy the local slice into the registered tx slot,
// post it to both peers, then validate each peer slice length against the receiver's own
// table and latch a fatal tag mismatch on a short slice.
struct SimWire {
    std::vector<uint8_t> tx[HM_RDMA_WORLD_SIZE];
    size_t tx_len[HM_RDMA_WORLD_SIZE]{};
    bool deposit_only = false;   // staging pass: post, do not collect
    bool in_flight = false;      // models an occupied collective slot
    bool fatal = false;
    hm_transport_status_t fatal_status = HM_TRANSPORT_OK;
    int truncate_rank = -1;      // inject a short slice from this rank
    uint64_t rounds = 0;
    uint64_t tx_bytes[HM_RDMA_WORLD_SIZE]{};
    uint64_t rx_bytes[HM_RDMA_WORLD_SIZE]{};
    uint64_t calls = 0;
};
inline SimWire &wire() {
    static SimWire w;
    return w;
}

static hm_transport_status_t exchange_byte_slices(hm_rdma_engine_t *engine,
                                                  const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
                                                  const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
                                                  const void *local_src, void *full_dst,
                                                  uint64_t total_bytes, uint32_t root_rank) {
    (void)root_rank;
    SimWire &w = wire();
    if (w.fatal) return w.fatal_status;
    if (w.in_flight) return HM_TRANSPORT_E_INVALID;
    if (total_bytes == 0) return HM_TRANSPORT_OK;
    const uint32_t me = engine->cfg.node_id;
    if (me >= HM_RDMA_WORLD_SIZE) return HM_TRANSPORT_E_INVALID;
    const size_t own = rank_bytes[me];
    if (own > engine->slot_stride) return HM_TRANSPORT_E_CAPACITY;
    w.tx[me].assign(own, 0);
    if (own) std::memcpy(w.tx[me].data(), local_src, own);
    w.tx_len[me] = (int(me) == w.truncate_rank) ? (own ? own / 2 : 0) : own;
    w.tx_bytes[me] += own * HM_RDMA_LINKS; // posted to both peers
    ++w.calls;
    if (w.deposit_only) return HM_TRANSPORT_OK;
    uint8_t *dst = static_cast<uint8_t *>(full_dst);
    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        if (r == me) {
            if (own && local_src != dst + rank_offsets[me])
                std::memmove(dst + rank_offsets[me], local_src, own);
            continue;
        }
        if (rank_bytes[r] == 0) continue;
        if (w.tx_len[r] != rank_bytes[r]) {
            w.fatal = true;
            w.fatal_status = HM_TRANSPORT_E_RDMA_TAG_MISMATCH;
            return w.fatal_status;
        }
        std::memcpy(dst + rank_offsets[r], w.tx[r].data(), rank_bytes[r]);
        w.rx_bytes[me] += rank_bytes[r];
    }
    ++w.rounds;
    return HM_TRANSPORT_OK;
}

// reduce3.hpp:24-25, verbatim text; only needed so the verbatim scalar_reduce parses.
inline uint16_t hm_rdma_f32_to_bf16_rne(float value) {
    uint32_t u;
    std::memcpy(&u, &value, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
inline float hm_rdma_bf16_to_f32(uint16_t bits) {
    const uint32_t u = uint32_t(bits) << 16;
    float v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}
inline float widen(float value) { return value; }
inline float widen(uint16_t value) { return hm_rdma_bf16_to_f32(value); }

#include "../gen/v8_transport.inc"

namespace hmrt {

// ---- constants (reference-v8/kernels/runtime/src/runtime_internal.hpp) ----------------------
constexpr int kVocab = 129280;               // :37
constexpr int kHidden = 5120;                // :36
constexpr int kDspine2Block = 8;             // :71
constexpr uint32_t kDspine2Pass1TopK = 1024; // :83
constexpr uint32_t kDspine2Slots = 16;       // :85
constexpr uint32_t kAttnBatchRows = 4096;    // :109
constexpr size_t kRdmaMaxPayload = size_t(kAttnBatchRows) * kHidden * sizeof(float); // :142
constexpr size_t kDspine2MaxScores = size_t(kDspine2Slots) * kDspine2Pass1TopK;      // :90
constexpr size_t kPrefillModeBytes = 65536;  // collectives.cpp:16

// ---- engine status (halomesh_engine.h) ------------------------------------------------------
using hm_engine_status_t = uint32_t;
constexpr hm_engine_status_t HM_ENGINE_OK = 0;
constexpr hm_engine_status_t HM_ENGINE_E_INVALID = 1;
constexpr hm_engine_status_t HM_ENGINE_E_HIP = 2;
constexpr hm_engine_status_t HM_ENGINE_E_RDMA = 4;
constexpr hm_engine_status_t HM_ENGINE_E_CAPACITY = 7;
constexpr hm_engine_status_t HM_ENGINE_E_PROTOCOL = 9;
constexpr hm_engine_status_t HM_ENGINE_E_NONFINITE = 10;

// ---- inline RDMA control exchange (halomesh_transport.h:525-529) ----------------------------
struct hm_rdma_inline_exchange_t {
    uint8_t local[HM_RDMA_INLINE_MAX_BYTES];
    uint8_t peer[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES];
    uint32_t length;
};

struct SimInline {
    uint8_t local[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t length[HM_RDMA_WORLD_SIZE]{};
    bool stage = false;
    uint32_t calls = 0;
};
inline SimInline &inl() {
    static SimInline s;
    return s;
}

struct Fabric {
    bool connected = false;
    int peer_link[HM_RDMA_WORLD_SIZE] = {1, 0, 0};
    hm_rdma_engine_t *rdma = nullptr;
};

struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 0;
    uint32_t flags = 0;
};

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next();
    double uniform01();
    double exponential();
};

struct SeqState {
    uint32_t seq_id = 0;
    int slot = -1;
    bool active = false;
    uint32_t processed = 0;
    uint32_t emitted = 0;
    SampleParams sp;
    struct SparseQRow {
        uint32_t count = 0;
        uint32_t ids[kDspine2Pass1TopK]{};
        double probs[kDspine2Pass1TopK]{};
    };
    std::vector<SparseQRow> pending_q_sparse;
};

// math.cpp dispatches exact_exp_into to a pool only for n >= 4096; every DSpine2 row is
// n <= kDspine2Pass1TopK, so the pool is never entered and the shim computes it serially.
struct ExpPool {
    static ExpPool &instance() {
        static ExpPool p;
        return p;
    }
    void run(const float *logits, double *out, int n, double inv_t, double maxv) {
        for (int i = 0; i < n; ++i) out[i] = std::exp(double(logits[i]) * inv_t - maxv);
    }
};

}  // namespace hmrt

// ---- pure half of the patch: no Engine dependency, so it can precede Engine ----------------
#include "../patch/dspine2_greedy_tail.hpp"

namespace hmrt {

struct Engine {
    std::vector<double> p_probs_buf;
    Fabric fabric;
    struct {
        unsigned rank = 0;
    } cfg;
    struct {
        uint32_t head_off = 0;
        uint32_t head_rows = 0;
    } w;
    bool rdma_zero_copy = true;
    bool pipe = false;
    float *dspine2_step_scores_pin = nullptr;
    Dspine2GreedyHeadView dspine2_greedy_head;
};

// ---- verbatim reference-v8 host functions ---------------------------------------------------
void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                        float top_p, std::vector<double> &probs);
uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng);
void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv);

#include "../gen/v8_runtime.inc"

inline hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex,
                                          uint64_t /*timeout_ns*/) {
    SimInline &s = inl();
    const unsigned me = e.cfg.rank;
    if (me >= HM_RDMA_WORLD_SIZE) return HM_ENGINE_E_INVALID;
    std::memcpy(s.local[me], ex.local, HM_RDMA_INLINE_MAX_BYTES);
    s.length[me] = ex.length;
    ++s.calls;
    if (s.stage) return HM_ENGINE_OK;
    for (unsigned p = 0; p < HM_RDMA_LINKS; ++p) {
        int src = -1;
        for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
            if (r != me && e.fabric.peer_link[r] == int(p)) src = int(r);
        if (src < 0) return HM_ENGINE_E_PROTOCOL;
        std::memcpy(ex.peer[p], s.local[src], HM_RDMA_INLINE_MAX_BYTES);
    }
    return HM_ENGINE_OK;
}

// Mirrors the shipped adapter in collectives.cpp: retire the slot the next collective will use
// so the gather never overlaps an occupied slot, then post the byte-slice exchange.  The retire
// is modelled because the shipped one waits on a HIP event.
hm_engine_status_t dspine2_greedy_gather_bytes(Engine &e, const size_t offsets[HM_RDMA_WORLD_SIZE],
                                               const size_t bytes[HM_RDMA_WORLD_SIZE],
                                               const void *local_src, void *full_dst);

}  // namespace hmrt

#include "../patch/dspine2_greedy_tail_engine.hpp"

namespace hmrt {
inline hm_engine_status_t dspine2_greedy_gather_bytes(Engine &e,
                                                      const size_t offsets[HM_RDMA_WORLD_SIZE],
                                                      const size_t bytes[HM_RDMA_WORLD_SIZE],
                                                      const void *local_src, void *full_dst) {
    if (!e.fabric.rdma || !e.fabric.connected) return HM_ENGINE_E_RDMA;
    if (wire().in_flight) return HM_ENGINE_E_RDMA; // occupied slot: never overlap
    const hm_transport_status_t rc =
        hm_rdma_allgather_bytes(e.fabric.rdma, 0, offsets, bytes, local_src, full_dst);
    return rc == HM_TRANSPORT_OK ? HM_ENGINE_OK : HM_ENGINE_E_RDMA;
}
}  // namespace hmrt
