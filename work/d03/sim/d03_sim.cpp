// d03_sim.cpp - deterministic event- and byte-level simulator for the reference-v8
// three-rank collective path. Synthetic wire only: no RDMA, no devices, no sockets.
// The v8 protocol state machines and the scalar reducer are the verbatim code in
// v8_extract.hpp / reduce3.hpp; the wire, the host scheduler and the byte checks
// are this file. Times are synthetic nanoseconds, never hardware measurements.
#include "halomesh_transport.h"
#include "reduce3.hpp"
#include "v8_extract.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kHidden = 5120;      // runtime_internal.hpp:36
constexpr uint32_t kVocab = 129280;     // runtime_internal.hpp:37
constexpr uint32_t kEngramKv = 25600;   // apply_engram: 2048 -> 25600
constexpr uint32_t kPickBytes = 6;      // runtime_internal.hpp:1995
constexpr uint32_t kInlinePicks = HM_RDMA_INLINE_MAX_BYTES / kPickBytes;
constexpr uint64_t kNoOwner = UINT64_MAX;

// ---------------------------------------------------------------- utilities
uint64_t splitmix64(uint64_t &s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
uint64_t fnv1a(const uint8_t *p, size_t n, uint64_t h = 1469598103934665603ULL) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}
uint32_t bits_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
float float_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// Independent BF16 helpers (compare-and-increment RNE, not v8's add-bias form).
float bf16_to_f32_ref(uint16_t b) { return float_of(uint32_t(b) << 16); }
uint16_t f32_to_bf16_rne_ref(float v) {
    const uint32_t u = bits_of(v);
    const uint32_t hi = u >> 16, lo = u & 0xffffu;
    const bool nan = (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0;
    if (nan) return uint16_t(hi | 0x0040u);
    uint32_t r = hi;
    if (lo > 0x8000u || (lo == 0x8000u && (hi & 1u))) r += 1;
    return uint16_t(r);
}
// Documented canonical rule: rank-major ((p0+p1)+p2), first NaN operand wins.
float ref_add(float a, float b) { return a != a ? a + a : a + b; }

template <class In, class Out>
void ref_reduce(const In *p0, const In *p1, const In *p2, Out *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float a = sizeof(In) == 4 ? float_of(bits_of(*(const float *)(p0 + i)))
                                        : bf16_to_f32_ref(p0[i]);
        const float b = sizeof(In) == 4 ? float_of(bits_of(*(const float *)(p1 + i)))
                                        : bf16_to_f32_ref(p1[i]);
        const float c = sizeof(In) == 4 ? float_of(bits_of(*(const float *)(p2 + i)))
                                        : bf16_to_f32_ref(p2[i]);
        const float s = ref_add(ref_add(a, b), c);
        if constexpr (sizeof(Out) == 4) out[i] = s;
        else out[i] = f32_to_bf16_rne_ref(s);
    }
}

// ------------------------------------------------------------------ program
struct Op {
    enum Kind { ALLREDUCE, INLINE, EMBED_LOCAL } kind;
    const char *name;
    uint32_t rows;
    uint32_t elems;   // logical FP32 elements
    bool fp32_in;
};

// Mirrors runtime_internal.hpp:144 (bf16_mode). The transport side is verbatim v8.
uint32_t bf16_mode(uint32_t n, bool fp32) {
    if (size_t(n) * (fp32 ? 4u : 2u) >= 65536u)
        return fp32 ? HM_RDMA_MODE_PREFILL_RS_BF16_AG : HM_RDMA_MODE_PREFILL_BF16_RS_AG;
    return fp32 ? HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16 : HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16;
}
uint32_t one_round_equivalent(uint32_t mode) {
    switch (mode) {
    case HM_RDMA_MODE_PREFILL_RS_BF16_AG: return HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
    case HM_RDMA_MODE_PREFILL_BF16_RS_AG: return HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16;
    case HM_RDMA_MODE_TWO_ROUND_FP32: return HM_RDMA_MODE_ONE_ROUND_FP32;
    default: return mode;
    }
}
bool mode_one_round(uint32_t m) {
    return m == HM_RDMA_MODE_ONE_ROUND_FP32 || m == HM_RDMA_MODE_ONE_ROUND_BF16 ||
           m == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 || m == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
}
bool mode_bf16_in(uint32_t m) {
    return m == HM_RDMA_MODE_ONE_ROUND_BF16 || m == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 ||
           m == HM_RDMA_MODE_PREFILL_BF16_RS_AG;
}
bool mode_bf16_out(uint32_t m) {
    return m == HM_RDMA_MODE_PREFILL_RS_BF16_AG || m == HM_RDMA_MODE_PREFILL_BF16_RS_AG ||
           m == HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16 || m == HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16;
}

std::vector<Op> build_program(uint32_t rows, uint32_t layers, bool embed_collective) {
    std::vector<Op> ops;
    ops.push_back({embed_collective ? Op::ALLREDUCE : Op::EMBED_LOCAL, "embed", rows,
                   rows * kHidden, false});
    for (uint32_t l = 0; l < layers; ++l) {
        if (l == 1 || l == 14)   // runtime_internal.hpp:352 is_engram_layer
            ops.push_back({Op::ALLREDUCE, "engram", rows, rows * kEngramKv, true});
        ops.push_back({Op::ALLREDUCE, "attn", rows, rows * kHidden, false});
        ops.push_back({Op::ALLREDUCE, "ffn", rows, rows * kHidden, true});
    }
    ops.push_back({Op::INLINE, "head", rows, 0, false});
    return ops;
}

// --------------------------------------------------------------- test data
// Deterministic per (op index, rank). Includes +-0, +-inf, subnormals, NaNs with
// rank-specific payloads and two BF16 RNE ties built across ranks.
uint32_t special_f32(size_t oi, uint32_t rank, size_t i) {
    (void)oi;
    if (i == 0) return 0x00000000u;
    if (i == 1) return 0x80000000u;
    if (i == 2) return 0x7f800000u;
    if (i == 3) return 0xff800000u;
    if (i == 4) return 0x7fc00000u | (rank + 1u) << 16;   // BF16-visible NaN payload
    if (i == 5) return 0x00000001u;
    if (i == 6) return 0x3f808000u;                       // tie, even high half
    if (i == 7) return 0x3f818000u;                       // tie, odd high half
    if (i == 10) return rank == 0 ? 0x3f800000u : rank == 1 ? 0x3b800000u : 0u;   // 1 + 2^-8
    if (i == 11) return rank == 0 ? 0x3f810000u : rank == 1 ? 0x3b800000u : 0u;   // rounds up
    if (i == 12) return rank == 1 ? 0x7fc30000u : rank == 0 ? 0x3f800000u : 0x40000000u;
    if (i == 13) return rank == 0 ? 0x7fc10000u : rank == 1 ? 0x7fc20000u : 0x3f800000u;
    if (i == 14) return rank == 0 ? 0x7f800000u : rank == 1 ? 0xff800000u : 0u;    // inf - inf
    if (i == 15) return rank == 2 ? 0u : 0x7f7fffffu;                              // overflow
    return 0;
}
uint16_t special_bf16(size_t oi, uint32_t rank, size_t i) {
    (void)oi;
    if (i == 0) return 0x0000u;
    if (i == 1) return 0x8000u;
    if (i == 2) return 0x7f80u;
    if (i == 3) return 0xff80u;
    if (i == 4) return uint16_t(0x7fc0u | (rank + 1u) << 2);
    if (i == 5) return 0x0001u;
    if (i == 10) return rank == 0 ? 0x3f80u : rank == 1 ? 0x3b80u : 0x0000u;
    if (i == 11) return rank == 0 ? 0x3f81u : rank == 1 ? 0x3b80u : 0x0000u;
    if (i == 12) return rank == 1 ? 0x7fc1u : rank == 0 ? 0x3f80u : 0x4000u;
    if (i == 13) return rank == 0 ? 0x7fc1u : rank == 1 ? 0x7fc2u : 0x3f80u;
    if (i == 14) return rank == 0 ? 0x7f80u : rank == 1 ? 0xff80u : 0x0000u;
    if (i == 15) return rank == 2 ? 0x0000u : 0x7f7fu;
    return 0;
}
uint64_t op_seed(size_t oi, uint32_t rank, uint32_t elems) {
    return 0x51ed270b3a9c1e37ULL ^ (uint64_t(oi) << 24) ^ (uint64_t(rank) << 56) ^
           (uint64_t(elems) << 4);
}
// Embedding table row (column-sharded in v8: loader.cpp:485-489). Same row on
// every rank logically; rank r owns columns [off_r, off_r + ext_r).
void embed_row(size_t oi, uint32_t row, uint16_t *dst, uint32_t cols) {
    uint64_t s = op_seed(oi, 7, cols) ^ (uint64_t(row) << 32);
    for (uint32_t i = 0; i < cols; ++i) {
        uint16_t v = uint16_t(splitmix64(s) >> 40);
        v = uint16_t((v & 0x807fu) | 0x3c00u);            // finite, moderate magnitude
        if (i < 16) v = special_bf16(oi, 0, i);
        if (i == 1) v = 0x8000u;                          // -0 in the table
        if (i == 4) v = 0x7f81u;                          // signalling NaN in the table
        dst[i] = v;
    }
}
void split32_extents(int dim, int out[3]) {              // math.cpp:19
    int blocks = dim / 32, base = blocks / 3, rem = blocks % 3;
    for (int r = 0; r < 3; ++r) out[r] = (base + (r < rem ? 1 : 0)) * 32;
}
// Wire bytes of rank r's partial for op oi (bf16 or fp32), written into dst.
void fill_partial(const Op &op, size_t oi, uint32_t rank, uint8_t *dst) {
    const size_t n = op.elems;
    if (std::strcmp(op.name, "embed") == 0) {            // disjoint column slices
        std::memset(dst, 0, n * 2);
        int ext[3];
        split32_extents(int(kHidden), ext);
        const uint32_t off = rank == 0 ? 0 : rank == 1 ? uint32_t(ext[0]) : uint32_t(ext[0] + ext[1]);
        std::vector<uint16_t> row(kHidden);
        for (uint32_t r = 0; r < op.rows; ++r) {
            embed_row(oi, r, row.data(), kHidden);
            std::memcpy(dst + (size_t(r) * kHidden + off) * 2, row.data() + off,
                        size_t(ext[rank]) * 2);
        }
        return;
    }
    uint64_t s = op_seed(oi, rank, op.elems);
    if (op.fp32_in) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = uint32_t(splitmix64(s));
            u = (u & 0x807fffffu) | (0x70u + (u >> 27 & 0xfu)) << 23;
            if (i < 16) u = special_f32(oi, rank, i);
            std::memcpy(dst + i * 4, &u, 4);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint16_t v = uint16_t(splitmix64(s) >> 40);
            v = uint16_t((v & 0x807fu) | 0x3c00u);
            if (i < 16) v = special_bf16(oi, rank, i);
            std::memcpy(dst + i * 2, &v, 2);
        }
    }
}

// ------------------------------------------------------------------- network
struct Wr {
    uint32_t src = 0, dst = 0, lane = 0;
    uint64_t seq = 0;
    uint8_t op = 0, slot = 0, chunk = 0;
    uint32_t len = 0;
    const uint8_t *src_ptr = nullptr;
    uint8_t *dst_ptr = nullptr;
    uint64_t src_hash = 0;
    uint64_t wr_id = 0;
    bool signaled = false;
    uint64_t post_ns = 0, deliver_ns = 0;
    uint64_t order = 0;
    bool delivered = false;
};
struct Cqe {
    uint64_t t = 0;
    bool is_send = false;
    uint32_t lane = 0;
    uint64_t wr_id = 0;
    uint32_t tag = 0;
    uint32_t byte_len = 0;
    uint64_t order = 0;
};
struct LaneState {
    uint64_t posted = 0, completed = 0, last_deliver = 0;
    uint64_t tx_last_wr[HM_RDMA_MAX_SLOTS]{};
    uint64_t out_last_wr[HM_RDMA_MAX_SLOTS]{};
    hm_rdma_sq_signal_state_t signal{};
};
struct LinkState {
    uint32_t peer = 0;
    hm_rdma_rx_state_t rx{};
    hm_rdma_inline_state_t inl{};
    LaneState lanes[HM_RDMA_MAX_LANES]{};
    std::vector<Cqe> cq;
    uint64_t cq_order = 0;
    uint8_t *rx_slot[HM_RDMA_MAX_SLOTS]{};
    uint8_t inline_rx[2 * HM_RDMA_INLINE_MAX_BYTES]{};
    uint8_t inline_tx[HM_RDMA_INLINE_MAX_BYTES]{};
};

enum { PH_ACQ, PH_POST1, PH_WAIT1, PH_REDUCE, PH_POST2, PH_WAIT2, PH_PUBLISH,
       PH_INL_POST, PH_INL_WAIT, PH_INL_DONE, PH_EMBED, PH_DONE };

struct OpStat {
    uint32_t rounds = 0;
    uint64_t bytes_link[HM_RDMA_LINKS]{};
    uint32_t wrs = 0, signaled = 0, gate_blocks = 0, polls = 0;
    uint64_t t_post = 0, t_arrive = 0, t_visible = 0;
    uint64_t pending_sq_at_publish = 0;
    uint32_t mode = 0;
    uint64_t digest = 0;
};

struct Rank {
    uint32_t id = 0, slots = 8, qps = 4;
    std::vector<uint8_t> tx_pool, out_pool;
    std::vector<uint8_t> rx_pool[HM_RDMA_LINKS];
    LinkState links[HM_RDMA_LINKS];
    uint64_t next_seq = 0, next_inline_seq = 0;
    bool in_flight = false;
    uint64_t acq_seq = 0;
    uint32_t acq_slot = 0, acq_mode = 0, acq_payload = 0;
    uint64_t acq_wire = 0, acq_out = 0;
    size_t op = 0;
    int phase = PH_ACQ;
    uint64_t reduced_chunks = 0, posted_p2 = 0;
    uint64_t bounds[4]{};
    uint64_t own_start = 0, own_len = 0, local_send_off = 0, send_len64 = 0;
    uint32_t divisor = 1;
    hm_rdma_stripe_plan_t own_sp{}, p2_sp{};
    hm_rdma_stripe_plan_t peer_sp[HM_RDMA_LINKS]{};
    bool striped = false, p1_striped = false, p2_striped = false;
    uint32_t inline_len = 0, inline_n = 0, head_off = 0;
    uint8_t inline_local[HM_RDMA_INLINE_MAX_BYTES]{};
    std::vector<uint32_t> head_winners;
    std::vector<OpStat> stats;
    std::vector<uint64_t> digests;
    uint64_t tx_owner[HM_RDMA_MAX_SLOTS];
    uint64_t out_owner[HM_RDMA_MAX_SLOTS];
    uint8_t *tx_slot(uint32_t s) { return tx_pool.data() + size_t(s) * stride; }
    uint8_t *out_slot(uint32_t s) { return out_pool.data() + size_t(s) * stride; }
    uint8_t *rx_slot(uint32_t l, uint32_t s) { return rx_pool[l].data() + size_t(s) * stride; }
    uint64_t stride = 0;
};

struct Cfg {
    uint32_t rows = 1, layers = 40, slots = 8, qps = 4;
    bool one_round = false;        // candidate B
    bool embed_local = false;      // candidate E2'
    uint64_t stripe_min = HM_RDMA_STRIPE_MIN_BYTES;
    uint64_t base_ns = 1500, ack_ns = 300, cqe_hold_ns = 0, jitter_ns = 0;
    double per_byte_ns = 0.08;     // 12.5 GB/s
    double asym[3][3] = {{1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    int policy = 0;                // 0 rr, 1 fastest, 2 slowest, 3 prng
    int cqe_order = 0;             // 0 fifo, 1 newest first
    uint32_t max_cqe = 32;
    uint64_t seed = 1;
    std::string name = "run";
    bool mixed = false;            // small/large alternating program (early DATA)
    std::string fault;             // control: inject a violation, the checks must catch it
};

struct Sim {
    Cfg cfg;
    std::vector<Op> ops;
    std::vector<Rank> ranks;
    std::vector<Wr> wrs;
    uint64_t now = 0, wr_order = 0, rng = 1;
    uint64_t events = 0, delivered = 0, max_skew = 0;
    uint64_t early_data = 0, early_validated = 0;
    bool fault_fired = false;
    std::vector<std::string> errors;
    void fail(const std::string &m) { if (errors.size() < 20) errors.push_back(m); }
};

uint64_t link_delay(Sim &s, const Wr &w) {
    uint64_t jitter = 0;
    if (s.cfg.jitter_ns) {
        uint64_t h = splitmix64(s.rng);
        jitter = h % (s.cfg.jitter_ns + 1);
    }
    const double d = (double(s.cfg.base_ns) + double(w.len) * s.cfg.per_byte_ns) *
                     s.cfg.asym[w.src][w.dst] + double(jitter);
    return uint64_t(d);
}

void post_wr(Sim &s, Rank &r, uint32_t link, uint32_t lane, const uint8_t *src, uint32_t len,
             uint8_t *dst_remote, uint8_t op, uint8_t slot, uint8_t chunk, uint64_t seq,
             bool signal) {
    LinkState &L = r.links[link];
    LaneState &lane_s = L.lanes[lane];
    if (lane_s.posted - lane_s.completed + 1 > kMaxSendWr) {
        s.fail("send queue capacity");
        return;
    }
    Wr w;
    w.src = r.id;
    w.dst = L.peer;
    w.lane = lane;
    w.seq = seq;
    w.op = op;
    w.slot = slot;
    w.chunk = chunk;
    w.len = len;
    w.src_ptr = src;
    w.dst_ptr = dst_remote;
    w.src_hash = fnv1a(src, len);
    w.wr_id = ++lane_s.posted;
    w.signaled = signal;
    w.post_ns = s.now;
    w.deliver_ns = std::max(s.now, lane_s.last_deliver) + link_delay(s, w);
    lane_s.last_deliver = w.deliver_ns;
    w.order = ++s.wr_order;
    hm_rdma_signal_next(&lane_s.signal, signal ? 1 : 0);
    s.wrs.push_back(w);
}

// Deliver every WR whose time has come, in (deliver_ns, order) order.
void deliver_due(Sim &s) {
    for (;;) {
        size_t best = SIZE_MAX;
        for (size_t i = 0; i < s.wrs.size(); ++i) {
            const Wr &w = s.wrs[i];
            if (w.delivered || w.deliver_ns > s.now) continue;
            if (best == SIZE_MAX || w.deliver_ns < s.wrs[best].deliver_ns ||
                (w.deliver_ns == s.wrs[best].deliver_ns && w.order < s.wrs[best].order))
                best = i;
        }
        if (best == SIZE_MAX) break;
        Wr &w = s.wrs[best];
        // Faithful RDMA WRITE: the source is read at delivery, not at post time.
        if (fnv1a(w.src_ptr, w.len) != w.src_hash) {
            s.fail("source slot overwritten while a WR was in flight (rank " +
                   std::to_string(w.src) + " seq " + std::to_string(w.seq) + ")");
        }
        std::memcpy(w.dst_ptr, w.src_ptr, w.len);
        if (s.cfg.fault == "wire" && !s.fault_fired && w.op == HM_RDMA_TAG_OP_DATA && w.dst == 1) {
            w.dst_ptr[0] ^= 0x01;      // control: one flipped wire byte
            s.fault_fired = true;
        }
        w.delivered = true;
        ++s.delivered;
        Rank &d = s.ranks[w.dst];
        Rank &sr = s.ranks[w.src];
        uint32_t dl = 0, sl = 0;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            if (d.links[i].peer == w.src) dl = i;
            if (sr.links[i].peer == w.dst) sl = i;
        }
        const uint32_t tag = hm_rdma_tag_encode(w.op, w.slot, w.chunk, uint16_t(w.seq & 0xffffu));
        Cqe rc;
        rc.t = w.deliver_ns + s.cfg.cqe_hold_ns;
        rc.is_send = false;
        rc.lane = w.lane;
        rc.tag = tag;
        rc.byte_len = w.len;
        rc.order = ++d.links[dl].cq_order;
        d.links[dl].cq.push_back(rc);
        if (w.signaled) {
            Cqe sc;
            sc.t = w.deliver_ns + s.cfg.ack_ns;
            sc.is_send = true;
            sc.lane = w.lane;
            sc.wr_id = w.wr_id;
            sc.order = ++sr.links[sl].cq_order;
            sr.links[sl].cq.push_back(sc);
        }
    }
}

bool poll_link(Sim &s, Rank &r, uint32_t li) {
    LinkState &L = r.links[li];
    std::vector<Cqe *> avail;
    for (Cqe &c : L.cq)
        if (c.t <= s.now) avail.push_back(&c);
    if (avail.empty()) return false;
    std::sort(avail.begin(), avail.end(), [&](const Cqe *a, const Cqe *b) {
        if (s.cfg.cqe_order == 1) return a->order > b->order;
        return a->order < b->order;
    });
    uint32_t n = std::min<uint32_t>(s.cfg.max_cqe, uint32_t(avail.size()));
    for (uint32_t i = 0; i < n; ++i) {
        const Cqe &c = *avail[i];
        LaneState &lane = L.lanes[c.lane];
        if (c.is_send) {
            lane.completed = std::max(lane.completed, c.wr_id);
            continue;
        }
        uint8_t op = 0, slot = 0, chunk = 0;
        uint16_t seq16 = 0;
        hm_rdma_tag_decode(c.tag, &op, &slot, &chunk, &seq16);
        hm_transport_status_t st;
        if (op == HM_RDMA_TAG_OP_INLINE) {
            if (c.lane != 0 || slot != 0 || chunk != 0 || c.byte_len > HM_RDMA_INLINE_MAX_BYTES) {
                s.fail("inline tag shape");
                continue;
            }
            st = hm_rdma_inline_accept(&L.inl, c.tag, c.byte_len);
        } else {
            const uint64_t early_before = L.rx.early_seq;
            st = hm_rdma_rx_accept(&L.rx, c.lane, c.tag, c.byte_len, r.id, L.peer);
            if (early_before == UINT64_MAX && L.rx.early_seq != UINT64_MAX) ++s.early_data;
        }
        if (st != HM_TRANSPORT_OK) {
            s.fail("rx/inline accept status " + std::to_string(int(st)) + " rank " +
                   std::to_string(r.id) + " lane " + std::to_string(c.lane));
        }
    }
    // remove processed
    std::vector<Cqe> keep;
    for (Cqe &c : L.cq) {
        bool done = false;
        for (uint32_t i = 0; i < n; ++i)
            if (avail[i] == &c) done = true;
        if (!done) keep.push_back(c);
    }
    L.cq.swap(keep);
    return true;
}

bool poll(Sim &s, Rank &r) {
    bool p = false;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) p |= poll_link(s, r, i);
    return p;
}

// ---------------------------------------------------------- collective core
uint32_t link_of(const Rank &r, uint32_t peer) {
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
        if (r.links[i].peer == peer) return i;
    return UINT32_MAX;
}

bool gate_ready(const Rank &r, uint64_t seq, uint32_t slot) {
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const LinkState &L = r.links[i];
        if (!hm_rdma_ring_slot_reusable(seq, r.slots, L.rx.last_rx_seq)) return false;
        for (uint32_t l = 0; l < r.qps; ++l) {
            const LaneState &lane = L.lanes[l];
            const uint64_t prev = std::max(lane.tx_last_wr[slot], lane.out_last_wr[slot]);
            if (prev != 0 && lane.completed < prev) return false;
        }
    }
    return true;
}

void reduce_span(Sim &s, Rank &r, uint64_t offset, uint64_t bytes, uint8_t *dst) {
    const uint8_t *p[HM_RDMA_WORLD_SIZE]{};
    p[r.id] = r.tx_slot(r.acq_slot) + offset;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
        p[r.links[i].peer] = r.rx_slot(i, r.acq_slot) + offset;
    // control: break the canonical rank order on the first FFN collective, where
    // two ranks hold NaNs with different payloads (index 13) so the order matters
    if (s.cfg.fault == "order" && !s.fault_fired && r.op == 2) {
        std::swap(p[0], p[1]);
        s.fault_fired = true;
    }
    const uint32_t mode = r.acq_mode;
    if (mode_bf16_in(mode)) {
        const uint16_t *a = reinterpret_cast<const uint16_t *>(p[0]);
        const uint16_t *b = reinterpret_cast<const uint16_t *>(p[1]);
        const uint16_t *c = reinterpret_cast<const uint16_t *>(p[2]);
        if (mode_bf16_out(mode))
            scalar_reduce<uint16_t, uint16_t>(a, b, c, reinterpret_cast<uint16_t *>(dst), bytes / 2);
        else
            scalar_reduce<uint16_t, float>(a, b, c, reinterpret_cast<float *>(dst), bytes / 2);
    } else {
        const float *a = reinterpret_cast<const float *>(p[0]);
        const float *b = reinterpret_cast<const float *>(p[1]);
        const float *c = reinterpret_cast<const float *>(p[2]);
        if (mode_bf16_out(mode))
            scalar_reduce<float, uint16_t>(a, b, c, reinterpret_cast<uint16_t *>(dst), bytes / 4);
        else
            scalar_reduce<float, float>(a, b, c, reinterpret_cast<float *>(dst), bytes / 4);
    }
}

// Reference output for op oi from regenerated partials (independent of v8 code
// except for the documented canonical rule).
void reference_output(Sim &s, size_t oi, uint32_t mode, std::vector<uint8_t> &ref) {
    const Op &op = s.ops[oi];
    const uint64_t wire = op.elems * (op.fp32_in ? 4u : 2u);
    std::vector<uint8_t> buf[3];
    for (uint32_t k = 0; k < 3; ++k) {
        buf[k].resize(wire);
        fill_partial(op, oi, k, buf[k].data());
    }
    ref.assign(op.elems * (mode_bf16_out(mode) ? 2u : 4u), 0);
    if (op.fp32_in) {
        if (mode_bf16_out(mode))
            ref_reduce<float, uint16_t>(reinterpret_cast<const float *>(buf[0].data()),
                                        reinterpret_cast<const float *>(buf[1].data()),
                                        reinterpret_cast<const float *>(buf[2].data()),
                                        reinterpret_cast<uint16_t *>(ref.data()), op.elems);
        else
            ref_reduce<float, float>(reinterpret_cast<const float *>(buf[0].data()),
                                     reinterpret_cast<const float *>(buf[1].data()),
                                     reinterpret_cast<const float *>(buf[2].data()),
                                     reinterpret_cast<float *>(ref.data()), op.elems);
    } else {
        if (mode_bf16_out(mode))
            ref_reduce<uint16_t, uint16_t>(reinterpret_cast<const uint16_t *>(buf[0].data()),
                                           reinterpret_cast<const uint16_t *>(buf[1].data()),
                                           reinterpret_cast<const uint16_t *>(buf[2].data()),
                                           reinterpret_cast<uint16_t *>(ref.data()), op.elems);
        else
            ref_reduce<uint16_t, float>(reinterpret_cast<const uint16_t *>(buf[0].data()),
                                        reinterpret_cast<const uint16_t *>(buf[1].data()),
                                        reinterpret_cast<const uint16_t *>(buf[2].data()),
                                        reinterpret_cast<float *>(ref.data()), op.elems);
    }
}

// Verify that what a peer delivered into our rx slot equals what it sent.
void verify_arrival(Sim &s, Rank &r, size_t oi, uint64_t offset, uint64_t bytes) {
    const Op &op = s.ops[oi];
    std::vector<uint8_t> peer_buf(op.elems * (op.fp32_in ? 4u : 2u));
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        fill_partial(op, oi, r.links[i].peer, peer_buf.data());
        if (std::memcmp(r.rx_slot(i, r.acq_slot) + offset, peer_buf.data() + offset, bytes) != 0)
            s.fail("rx bytes differ from the peer's partial (rank " + std::to_string(r.id) +
                   " op " + std::to_string(oi) + " link " + std::to_string(i) + ")");
    }
}

void post_phase1_chunk(Sim &s, Rank &r, uint32_t c) {
    OpStat &st = r.stats[r.op];
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        LinkState &L = r.links[i];
        const hm_rdma_stripe_plan_t &sp = r.peer_sp[i];
        if (c >= sp.lanes || (sp.active_mask & (1u << c)) == 0) continue;
        const uint32_t owner = L.peer;
        const uint64_t off = r.bounds[owner] + sp.offset[c];
        const uint64_t len = sp.offset[c + 1] - sp.offset[c];
        if (len == 0 || len > UINT32_MAX) { s.fail("phase1 chunk length"); return; }
        Rank &peer = s.ranks[owner];
        uint8_t *remote = peer.rx_slot(link_of(peer, r.id), r.acq_slot) + off;
        const bool phase2_on_lane = r.p2_striped && (r.p2_sp.active_mask & (1u << c)) != 0;
        post_wr(s, r, i, c, r.tx_slot(r.acq_slot) + off, uint32_t(len), remote,
                HM_RDMA_TAG_OP_DATA, uint8_t(r.acq_slot), uint8_t(c), r.acq_seq, !phase2_on_lane);
        L.lanes[c].tx_last_wr[r.acq_slot] = L.lanes[c].posted;
        st.bytes_link[i] += len;
        ++st.wrs;
        if (!phase2_on_lane) ++st.signaled;
    }
}
void post_phase2_chunk(Sim &s, Rank &r, uint32_t j) {
    OpStat &st = r.stats[r.op];
    if (j >= r.p2_sp.lanes || (r.p2_sp.active_mask & (1u << j)) == 0) return;
    const uint64_t out_len = r.p2_sp.offset[j + 1] - r.p2_sp.offset[j];
    const uint64_t out_off = r.local_send_off + r.p2_sp.offset[j];
    if (out_len == 0 || out_len > UINT32_MAX) { s.fail("phase2 chunk length"); return; }
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        LinkState &L = r.links[i];
        Rank &peer = s.ranks[L.peer];
        uint8_t *remote = peer.out_slot(r.acq_slot) + out_off;
        post_wr(s, r, i, j, r.out_slot(r.acq_slot) + out_off, uint32_t(out_len), remote,
                HM_RDMA_TAG_OP_PHASE2, uint8_t(r.acq_slot), uint8_t(j), r.acq_seq, true);
        L.lanes[j].out_last_wr[r.acq_slot] = L.lanes[j].posted;
        st.bytes_link[i] += out_len;
        ++st.wrs;
        ++st.signaled;
    }
}
void post_ready_phase2(Sim &s, Rank &r) {
    if (!r.p2_striped) return;
    for (uint32_t j = 0; j < r.qps; ++j) {
        const uint64_t pbit = 1ULL << j;
        if ((r.p2_sp.active_mask & pbit) == 0 || (r.posted_p2 & pbit) != 0) continue;
        const uint64_t src_begin = r.p2_sp.offset[j] * r.divisor;
        const uint64_t src_end = r.p2_sp.offset[j + 1] * r.divisor;
        bool ready = true;
        for (uint32_t c = 0; c < r.qps; ++c) {
            const uint64_t cbit = 1ULL << c;
            if ((r.own_sp.active_mask & cbit) == 0 || (r.reduced_chunks & cbit) != 0) continue;
            if (r.own_sp.offset[c] < src_end && r.own_sp.offset[c + 1] > src_begin) {
                ready = false;
                break;
            }
        }
        if (!ready) continue;
        post_phase2_chunk(s, r, j);
        r.posted_p2 |= pbit;
    }
}
uint64_t ready_chunks(const Rank &r) {
    uint64_t common = r.own_sp.active_mask;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const hm_rdma_rx_slot_t &rs = r.links[i].rx.slot[r.acq_slot];
        if (rs.seq != r.acq_seq) return 0;
        common &= rs.data_mask;
    }
    return common;
}

bool do_acquire(Sim &s, Rank &r) {
    const Op &op = s.ops[r.op];
    uint32_t mode = bf16_mode(op.elems, op.fp32_in);
    if (s.cfg.one_round) mode = one_round_equivalent(mode);
    const uint32_t pad = (op.elems + 31u) & ~31u;
    if (pad != op.elems) { s.fail("payload not 32-aligned"); return false; }
    const uint32_t payload = pad * 4;
    const uint64_t seq = r.next_seq, slot = seq % r.slots;
    if (s.cfg.fault != "nogate" && !gate_ready(r, seq, uint32_t(slot))) {
        ++r.stats[r.op].gate_blocks;
        return false;
    }
    const uint64_t wire = mode_bf16_in(mode) ? payload / 2 : payload;
    const uint64_t outb = mode_bf16_out(mode) ? payload / 2 : payload;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        LinkState &L = r.links[i];
        hm_rdma_rx_begin_params_t rp{};
        rp.seq = seq;
        rp.mode = mode;
        rp.wire_bytes = wire;
        rp.tile_count = 1;
        rp.local_rank = r.id;
        rp.peer_id = L.peer;
        rp.qps = r.qps;
        rp.rows = 0;               // the runtime calls acquire_ex with rows=0
        rp.stripe_min_bytes = s.cfg.stripe_min;
        rp.tile_plan = nullptr;
        if (L.rx.early_seq != UINT64_MAX) ++s.early_validated;
        if (hm_rdma_rx_begin(&L.rx, &rp) != HM_TRANSPORT_OK) {
            s.fail("rx_begin rejected");
            return false;
        }
    }
    r.acq_seq = seq;
    r.acq_slot = uint32_t(slot);
    r.acq_mode = mode;
    r.acq_payload = payload;
    r.acq_wire = wire;
    r.acq_out = outb;
    r.tx_owner[slot] = seq;
    r.out_owner[slot] = seq;
    r.in_flight = true;
    r.reduced_chunks = 0;
    r.posted_p2 = 0;
    r.striped = r.p1_striped = r.p2_striped = false;
    r.phase = PH_POST1;
    r.stats[r.op].mode = mode;
    return true;
}

bool do_post1(Sim &s, Rank &r) {
    const Op &op = s.ops[r.op];
    OpStat &st = r.stats[r.op];
    fill_partial(op, r.op, r.id, r.tx_slot(r.acq_slot));
    if (s.cfg.fault == "bf16wire" && op.fp32_in && !s.fault_fired) {
        // control: the quarantined contract-breaking variant (BF16 wire for FP32 partials)
        for (uint32_t i = 0; i < op.elems; ++i) {
            float v;
            std::memcpy(&v, r.tx_slot(r.acq_slot) + size_t(i) * 4, 4);
            v = bf16_to_f32_ref(f32_to_bf16_rne_ref(v));
            std::memcpy(r.tx_slot(r.acq_slot) + size_t(i) * 4, &v, 4);
        }
        s.fault_fired = true;
    }
    st.t_post = s.now;
    const uint8_t slot8 = uint8_t(r.acq_slot);
    if (mode_one_round(r.acq_mode)) {
        const bool striped = hm_rdma_stripe_eligible(r.acq_wire, r.qps, 0, s.cfg.stripe_min) != 0;
        hm_rdma_stripe_plan_t sp{};
        if (striped && hm_rdma_stripe_plan(r.acq_wire, r.qps, &sp) != HM_TRANSPORT_OK) {
            s.fail("stripe plan");
            return false;
        }
        r.striped = striped;
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkState &L = r.links[i];
            Rank &peer = s.ranks[L.peer];
            uint8_t *remote = peer.rx_slot(link_of(peer, r.id), r.acq_slot);
            if (striped) {
                for (uint32_t l = 0; l < sp.lanes; ++l) {
                    if ((sp.active_mask & (1u << l)) == 0) continue;
                    const uint64_t off = sp.offset[l], len = sp.offset[l + 1] - off;
                    post_wr(s, r, i, l, r.tx_slot(r.acq_slot) + off, uint32_t(len), remote + off,
                            HM_RDMA_TAG_OP_DATA, slot8, uint8_t(l), r.acq_seq, true);
                    L.lanes[l].tx_last_wr[r.acq_slot] = L.lanes[l].posted;
                    st.bytes_link[i] += len;
                    ++st.wrs;
                    ++st.signaled;
                }
            } else {
                post_wr(s, r, i, 0, r.tx_slot(r.acq_slot), uint32_t(r.acq_wire), remote,
                        HM_RDMA_TAG_OP_DATA, slot8, 0, r.acq_seq, true);
                L.lanes[0].tx_last_wr[r.acq_slot] = L.lanes[0].posted;
                st.bytes_link[i] += r.acq_wire;
                ++st.wrs;
                ++st.signaled;
            }
        }
        ++st.rounds;                       // one dependency round: both peers' DATA
        r.phase = PH_WAIT1;
        return true;
    }
    if (hm_rdma_shard_bounds(r.acq_wire, r.bounds) != HM_TRANSPORT_OK) { s.fail("shard bounds"); return false; }
    for (uint32_t k = 0; k < 3; ++k)
        if (r.bounds[k + 1] - r.bounds[k] == 0) { s.fail("empty shard"); return false; }
    uint64_t min_phase1 = UINT64_MAX;
    for (uint32_t k = 0; k < 3; ++k) min_phase1 = std::min(min_phase1, r.bounds[k + 1] - r.bounds[k]);
    r.divisor = r.acq_mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;
    r.own_start = r.bounds[r.id];
    r.own_len = r.bounds[r.id + 1] - r.bounds[r.id];
    if ((r.own_start % r.divisor) || (r.own_len % r.divisor)) { s.fail("divisor alignment"); return false; }
    r.local_send_off = r.own_start / r.divisor;
    r.send_len64 = r.own_len / r.divisor;
    r.p1_striped = hm_rdma_stripe_eligible(min_phase1, r.qps, 0, s.cfg.stripe_min) != 0;
    r.p2_striped = hm_rdma_stripe_eligible(min_phase1 / r.divisor, r.qps, 0, s.cfg.stripe_min) != 0;
    if (r.p1_striped) hm_rdma_stripe_plan(r.own_len, r.qps, &r.own_sp);
    if (r.p2_striped) hm_rdma_stripe_plan(r.send_len64, r.qps, &r.p2_sp);
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        LinkState &L = r.links[i];
        const uint32_t owner = L.peer;
        const uint64_t send_off = r.bounds[owner];
        const uint64_t send_len = r.bounds[owner + 1] - r.bounds[owner];
        if (r.p1_striped) {
            hm_rdma_stripe_plan(send_len, r.qps, &r.peer_sp[i]);
            continue;
        }
        Rank &peer = s.ranks[owner];
        uint8_t *remote = peer.rx_slot(link_of(peer, r.id), r.acq_slot) + send_off;
        post_wr(s, r, i, 0, r.tx_slot(r.acq_slot) + send_off, uint32_t(send_len), remote,
                HM_RDMA_TAG_OP_DATA, slot8, uint8_t(owner), r.acq_seq, false);
        L.lanes[0].tx_last_wr[r.acq_slot] = L.lanes[0].posted;
        st.bytes_link[i] += send_len;
        ++st.wrs;
    }
    if (r.p1_striped)
        for (uint32_t c = 0; c < r.qps; ++c) post_phase1_chunk(s, r, c);
    ++st.rounds;                           // round 1: peers' DATA for our third
    r.phase = r.p1_striped ? PH_REDUCE : PH_WAIT1;
    return true;
}

// PH_WAIT1: one-round waits for both peers' full DATA; two-round (non-striped)
// waits for both peers' thirds, then reduces its own third.
bool do_wait1(Sim &s, Rank &r) {
    OpStat &st = r.stats[r.op];
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const hm_rdma_rx_slot_t &rs = r.links[i].rx.slot[r.acq_slot];
        if (rs.seq != r.acq_seq || !rs.data_done) return false;
    }
    if (st.t_arrive == 0) st.t_arrive = s.now;
    if (mode_one_round(r.acq_mode)) {
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            const hm_rdma_rx_slot_t &rs = r.links[i].rx.slot[r.acq_slot];
            if (rs.data_bytes != r.acq_wire) { s.fail("one-round data_bytes"); return false; }
        }
        verify_arrival(s, r, r.op, 0, r.acq_wire);
        reduce_span(s, r, 0, r.acq_wire, r.out_slot(r.acq_slot));
        r.phase = PH_PUBLISH;
        return true;
    }
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const hm_rdma_rx_slot_t &rs = r.links[i].rx.slot[r.acq_slot];
        if (rs.data_bytes != r.own_len) { s.fail("two-round data_bytes"); return false; }
    }
    verify_arrival(s, r, r.op, r.own_start, r.own_len);
    reduce_span(s, r, r.own_start, r.own_len, r.out_slot(r.acq_slot) + r.local_send_off);
    r.phase = PH_POST2;
    return true;
}

// PH_REDUCE: two-round striped. Reduce chunks as they become ready on both
// links and post phase-2 chunks as soon as their source chunks are reduced.
bool do_reduce(Sim &s, Rank &r) {
    OpStat &st = r.stats[r.op];
    bool any = false;
    while (r.reduced_chunks != r.own_sp.active_mask) {
        const uint64_t ready = ready_chunks(r) & ~r.reduced_chunks;
        if (ready == 0) {
            if (st.t_arrive == 0) st.t_arrive = s.now;
            return any;
        }
        const uint32_t c = uint32_t(__builtin_ctzll(ready));
        const uint64_t bit = 1ULL << c;
        const uint64_t len = r.own_sp.offset[c + 1] - r.own_sp.offset[c];
        if (len == 0 || len % r.divisor != 0) { s.fail("striped chunk length"); return any; }
        const uint64_t off = r.own_start + r.own_sp.offset[c];
        verify_arrival(s, r, r.op, off, len);
        reduce_span(s, r, off, len, r.out_slot(r.acq_slot) + off / r.divisor);
        r.reduced_chunks |= bit;
        post_ready_phase2(s, r);
        any = true;
    }
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const hm_rdma_rx_slot_t &rs = r.links[i].rx.slot[r.acq_slot];
        if (rs.seq != r.acq_seq || !rs.data_done || rs.data_bytes != r.own_len) {
            s.fail("striped two-round data check");
            return any;
        }
    }
    post_ready_phase2(s, r);
    r.phase = PH_POST2;   // v8 still posts the single phase-2 WR when phase 2 is not striped
    return true;
}

bool do_post2(Sim &s, Rank &r) {
    OpStat &st = r.stats[r.op];
    if (!r.p2_striped) {
        for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
            LinkState &L = r.links[i];
            Rank &peer = s.ranks[L.peer];
            uint8_t *remote = peer.out_slot(r.acq_slot) + r.local_send_off;
            post_wr(s, r, i, 0, r.out_slot(r.acq_slot) + r.local_send_off, uint32_t(r.send_len64),
                    remote, HM_RDMA_TAG_OP_PHASE2, uint8_t(r.acq_slot), uint8_t(r.id), r.acq_seq,
                    true);
            L.lanes[0].out_last_wr[r.acq_slot] = L.lanes[0].posted;
            st.bytes_link[i] += r.send_len64;
            ++st.wrs;
            ++st.signaled;
        }
    }
    ++st.rounds;                           // round 2: peers' phase-2 thirds
    r.phase = s.cfg.fault == "earlypub" ? PH_PUBLISH : PH_WAIT2;   // control: publish early
    return true;
}

bool do_wait2(Sim &s, Rank &r) {
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        const hm_rdma_rx_slot_t &rs = r.links[i].rx.slot[r.acq_slot];
        if (rs.seq != r.acq_seq || !rs.phase2_done) return false;
    }
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        LinkState &L = r.links[i];
        const uint32_t owner = L.peer;
        const uint64_t recv_len = (r.bounds[owner + 1] - r.bounds[owner]) / r.divisor;
        const hm_rdma_rx_slot_t &rs = L.rx.slot[r.acq_slot];
        if (rs.phase2_bytes != recv_len) { s.fail("phase2_bytes"); return false; }
    }
    r.phase = PH_PUBLISH;
    return true;
}

bool do_publish(Sim &s, Rank &r) {
    OpStat &st = r.stats[r.op];
    std::vector<uint8_t> ref;
    reference_output(s, r.op, r.acq_mode, ref);
    if (ref.size() != r.acq_out) { s.fail("reference size"); return false; }
    if (std::memcmp(ref.data(), r.out_slot(r.acq_slot), r.acq_out) != 0) {
        s.fail("published bytes differ from the canonical reference (rank " +
               std::to_string(r.id) + " op " + std::to_string(r.op) + " " + s.ops[r.op].name + ")");
    }
    st.digest = fnv1a(r.out_slot(r.acq_slot), r.acq_out);
    st.t_visible = s.now;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
        for (uint32_t l = 0; l < r.qps; ++l)
            st.pending_sq_at_publish +=
                r.links[i].lanes[l].posted - r.links[i].lanes[l].completed;
    r.digests.push_back(st.digest);
    r.in_flight = false;
    r.next_seq = r.acq_seq + 1;
    ++r.op;
    r.phase = r.op < s.ops.size() ? PH_ACQ : PH_DONE;
    return true;
}

// ------------------------------------------------------------------ head op
float logit_at(size_t oi, uint32_t row, uint32_t token) {
    uint64_t s = 0x9e3779b97f4a7c15ULL ^ (uint64_t(oi) << 32) ^ (uint64_t(row) << 8) ^ token;
    if (token == 3 + row) return 8.0f;                       // forced global tie
    if (token == kVocab - 1 - row) return 8.0f;
    if (token == 17 + row) return 7.5f;                      // forced tie inside rank 0
    if (token == 18 + row) return 7.5f;
    const uint32_t u = uint32_t(splitmix64(s));
    return float(int32_t(u >> 8) % 16001) / 1000.0f - 8.0f;
}
void head_local_pick(size_t oi, uint32_t row, uint32_t rank, float &score, uint32_t &local) {
    int ext[3];
    split32_extents(int(kVocab), ext);
    const uint32_t off = rank == 0 ? 0 : rank == 1 ? uint32_t(ext[0]) : uint32_t(ext[0] + ext[1]);
    const uint32_t n = uint32_t(ext[rank]);
    float best = -INFINITY;
    uint32_t bid = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const float v = logit_at(oi, row, off + i);
        if (v > best) { best = v; bid = i; }                 // ties keep the lower local id
    }
    score = best;
    local = bid;
}
uint32_t head_expected(size_t oi, uint32_t row) {
    float best = -INFINITY;
    uint32_t bid = 0;
    for (uint32_t t = 0; t < kVocab; ++t) {
        const float v = logit_at(oi, row, t);
        if (v > best || (v == best && t < bid)) { best = v; bid = t; }
    }
    return bid;
}

bool do_inl_post(Sim &s, Rank &r) {
    const Op &op = s.ops[r.op];
    OpStat &st = r.stats[r.op];
    if (r.inline_len == 0) {                                 // first chunk of this op
        st.t_post = s.now;
    }
    const uint32_t off = r.head_off;
    const uint32_t n = std::min(kInlinePicks, op.rows - off);
    r.inline_n = n;
    r.inline_len = n * kPickBytes;
    std::memset(r.inline_local, 0, sizeof(r.inline_local));
    for (uint32_t i = 0; i < n; ++i) {
        float score;
        uint32_t local;
        head_local_pick(r.op, off + i, r.id, score, local);
        std::memcpy(r.inline_local + i * kPickBytes, &score, 4);
        r.inline_local[i * kPickBytes + 4] = uint8_t(local);
        r.inline_local[i * kPickBytes + 5] = uint8_t(local >> 8);
    }
    const uint64_t seq = r.next_inline_seq;
    const uint64_t mailbox_off = (seq & 1u) * HM_RDMA_INLINE_MAX_BYTES;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        LinkState &L = r.links[i];
        std::memset(L.inline_tx, 0, sizeof(L.inline_tx));
        std::memcpy(L.inline_tx, r.inline_local, r.inline_len);
        Rank &peer = s.ranks[L.peer];
        post_wr(s, r, i, 0, L.inline_tx, r.inline_len, peer.links[link_of(peer, r.id)].inline_rx + mailbox_off,
                HM_RDMA_TAG_OP_INLINE, 0, 0, seq, true);
        st.bytes_link[i] += r.inline_len;
        ++st.wrs;
        ++st.signaled;
    }
    ++st.rounds;
    r.phase = PH_INL_WAIT;
    return true;
}
bool do_inl_wait(Sim &s, Rank &r) {
    OpStat &st = r.stats[r.op];
    const uint64_t seq = r.next_inline_seq;
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i)
        if (!hm_rdma_inline_ready(&r.links[i].inl, seq, r.inline_len)) return false;
    if (st.t_arrive == 0) st.t_arrive = s.now;
    const uint64_t mailbox_off = (seq & 1u) * HM_RDMA_INLINE_MAX_BYTES;
    int ext[3];
    split32_extents(int(kVocab), ext);
    const uint32_t offs[3] = {0u, uint32_t(ext[0]), uint32_t(ext[0] + ext[1])};
    const uint32_t sizes[3] = {uint32_t(ext[0]), uint32_t(ext[1]), uint32_t(ext[2])};
    const uint32_t off = r.head_off;
    for (uint32_t i = 0; i < r.inline_n; ++i) {
        float best;
        uint32_t winner;
        std::memcpy(&best, r.inline_local + i * kPickBytes, 4);
        winner = offs[r.id] + (uint32_t(r.inline_local[i * kPickBytes + 4]) |
                               uint32_t(r.inline_local[i * kPickBytes + 5]) << 8);
        for (uint32_t rank = 0; rank < 3; ++rank) {
            if (rank == r.id) continue;
            const uint8_t *src = r.links[link_of(r, rank)].inline_rx + mailbox_off + i * kPickBytes;
            float score;
            std::memcpy(&score, src, 4);
            const uint32_t local = uint32_t(src[4]) | uint32_t(src[5]) << 8;
            if (local >= sizes[rank]) { s.fail("inline local id out of shard"); return false; }
            const uint32_t token = offs[rank] + local;
            if (score > best || (score == best && token < winner)) { best = score; winner = token; }
        }
        if (winner != head_expected(r.op, off + i)) {
            s.fail("head pick differs from the global argmax (rank " + std::to_string(r.id) + ")");
        }
        r.head_winners.push_back(winner);
    }
    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
        if (hm_rdma_inline_consume(&r.links[i].inl, seq) != HM_TRANSPORT_OK) {
            s.fail("inline consume");
            return false;
        }
    }
    ++r.next_inline_seq;
    r.head_off += r.inline_n;
    r.inline_len = 0;
    if (r.head_off == s.ops[r.op].rows) {
        st.digest = fnv1a(reinterpret_cast<const uint8_t *>(r.head_winners.data()),
                          r.head_winners.size() * 4);
        st.t_visible = s.now;
        r.digests.push_back(st.digest);
        r.head_winners.clear();
        r.head_off = 0;
        ++r.op;
        r.phase = r.op < s.ops.size() ? PH_ACQ : PH_DONE;
    } else {
        r.phase = PH_INL_POST;
    }
    return true;
}

// E2': every rank holds all three embedding column slices, so the row is
// assembled locally with the same canonical sum. No wire round.
bool do_embed_local(Sim &s, Rank &r) {
    const Op &op = s.ops[r.op];
    OpStat &st = r.stats[r.op];
    const uint64_t wire = op.elems * 2;
    std::vector<uint8_t> buf[3];
    for (uint32_t k = 0; k < 3; ++k) {
        buf[k].resize(wire);
        fill_partial(op, r.op, k, buf[k].data());
    }
    std::vector<uint8_t> out(op.elems * 2);
    scalar_reduce<uint16_t, uint16_t>(reinterpret_cast<const uint16_t *>(buf[0].data()),
                                      reinterpret_cast<const uint16_t *>(buf[1].data()),
                                      reinterpret_cast<const uint16_t *>(buf[2].data()),
                                      reinterpret_cast<uint16_t *>(out.data()), op.elems);
    std::vector<uint8_t> ref;
    reference_output(s, r.op, HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16, ref);
    if (std::memcmp(ref.data(), out.data(), out.size()) != 0)
        s.fail("local embedding assembly differs from the collective result");
    st.mode = HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16;
    st.t_post = st.t_arrive = st.t_visible = s.now;
    st.digest = fnv1a(out.data(), out.size());
    r.digests.push_back(st.digest);
    ++r.op;
    r.phase = r.op < s.ops.size() ? PH_ACQ : PH_DONE;
    return true;
}

bool step(Sim &s, Rank &r) {
    switch (r.phase) {
    case PH_ACQ:
        if (r.op >= s.ops.size()) { r.phase = PH_DONE; return false; }
        if (s.cfg.fault == "skip" && r.id == 2 && r.op == 10) {   // control: one rank skips a collective
            s.fault_fired = true;
            ++r.op;
            return true;
        }
        if (s.ops[r.op].kind == Op::INLINE) { r.phase = PH_INL_POST; return true; }
        if (s.ops[r.op].kind == Op::EMBED_LOCAL) { r.phase = PH_EMBED; return true; }
        return do_acquire(s, r);
    case PH_POST1: return do_post1(s, r);
    case PH_WAIT1: return do_wait1(s, r);
    case PH_REDUCE: return do_reduce(s, r);
    case PH_POST2: return do_post2(s, r);
    case PH_WAIT2: return do_wait2(s, r);
    case PH_PUBLISH: return do_publish(s, r);
    case PH_INL_POST: return do_inl_post(s, r);
    case PH_INL_WAIT: return do_inl_wait(s, r);
    case PH_EMBED: return do_embed_local(s, r);
    default: return false;
    }
}

bool advance(Sim &s, Rank &r) {
    bool any = false;
    for (int guard = 0; guard < 256; ++guard) {
        const bool p = poll(s, r);
        if (r.phase == PH_DONE) return any || p;
        const bool q = step(s, r);
        if (!p && !q) break;
        any = true;
    }
    return any;
}

// ------------------------------------------------------------------ driver
void init_sim(Sim &s) {
    const Cfg &c = s.cfg;
    if (c.mixed) {
        s.ops.push_back({Op::ALLREDUCE, "embed", 1, kHidden, false});
        s.ops.push_back({Op::ALLREDUCE, "attn", 1, kHidden, false});
        s.ops.push_back({Op::ALLREDUCE, "ffn", 64, 64 * kHidden, true});
        s.ops.push_back({Op::ALLREDUCE, "attn", 1, kHidden, false});
        s.ops.push_back({Op::ALLREDUCE, "ffn", 1, kHidden, true});
        s.ops.push_back({Op::INLINE, "head", 1, 0, false});
    } else {
        s.ops = build_program(c.rows, c.layers, !c.embed_local);
    }
    uint64_t stride = 0;
    for (const Op &op : s.ops) {
        if (op.kind != Op::ALLREDUCE) continue;
        const uint32_t payload = op.elems * 4;
        stride = std::max<uint64_t>(stride, payload);   // FP32 wire is the largest
    }
    stride = (stride + 63) & ~63ULL;
    s.ranks.resize(3);
    for (uint32_t i = 0; i < 3; ++i) {
        Rank &r = s.ranks[i];
        r.id = i;
        r.slots = c.slots;
        r.qps = c.qps;
        r.stride = stride;
        r.tx_pool.assign(size_t(c.slots) * stride, 0);
        r.out_pool.assign(size_t(c.slots) * stride, 0);
        for (uint32_t l = 0; l < HM_RDMA_LINKS; ++l) {
            r.rx_pool[l].assign(size_t(c.slots) * stride, 0);
            r.links[l].peer = (i + 1 + l) % 3;
            hm_rdma_rx_init(&r.links[l].rx, c.slots);
            hm_rdma_inline_init(&r.links[l].inl, HM_RDMA_INLINE_MAX_BYTES);
            for (uint32_t lane = 0; lane < HM_RDMA_MAX_LANES; ++lane)
                hm_rdma_signal_state_init(&r.links[l].lanes[lane].signal, kMaxUnsignaledWr);
        }
        for (uint32_t sl = 0; sl < HM_RDMA_MAX_SLOTS; ++sl) {
            r.tx_owner[sl] = kNoOwner;
            r.out_owner[sl] = kNoOwner;
        }
        r.stats.resize(s.ops.size());
        r.digests.reserve(s.ops.size());
    }
    s.rng = c.seed * 0x9e3779b97f4a7c15ULL + 1;
}

uint64_t progress_of(const Rank &r) { return uint64_t(r.op) * 32 + uint64_t(r.phase); }

int run(Sim &s) {
    const Cfg &c = s.cfg;
    uint64_t iter = 0;
    const uint64_t budget = 2000000;
    for (;;) {
        if (++iter > budget) {
            std::string d = "event budget exhausted: now=" + std::to_string(s.now) +
                            " undelivered=" + std::to_string([&] {
                                uint64_t n = 0;
                                for (const Wr &w : s.wrs) if (!w.delivered) ++n;
                                return n; }()) + ":";
            for (const Rank &r : s.ranks) {
                for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                    for (const Cqe &q : r.links[i].cq)
                        d += " cq{r" + std::to_string(r.id) + " L" + std::to_string(i) +
                             (q.is_send ? " send" : " recv") + " t=" + std::to_string(q.t) + "}";
                }
            }
            for (const Wr &w : s.wrs)
                if (!w.delivered)
                    d += " wr{src=" + std::to_string(w.src) + " dst=" + std::to_string(w.dst) +
                         " op=" + std::to_string(w.op) + " seq=" + std::to_string(w.seq) +
                         " deliver=" + std::to_string(w.deliver_ns) + "}";
            for (const Rank &r : s.ranks) {
                d += " [rank " + std::to_string(r.id) + " op " + std::to_string(r.op) +
                     " phase " + std::to_string(r.phase) + " seq " + std::to_string(r.next_seq) +
                     " inlseq " + std::to_string(r.next_inline_seq) + " inl_len " +
                     std::to_string(r.inline_len) + "]";
                for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                    const hm_rdma_inline_state_t &inl = r.links[i].inl;
                    d += " L" + std::to_string(i) + "{ready " + std::to_string(inl.mailbox_ready[0]) +
                         "/" + std::to_string(inl.mailbox_ready[1]) + " mseq " +
                         std::to_string(inl.mailbox_seq[0]) + "/" +
                         std::to_string(inl.mailbox_seq[1]) + " mlen " +
                         std::to_string(inl.mailbox_len[0]) + "/" +
                         std::to_string(inl.mailbox_len[1]) + " last " +
                         std::to_string(inl.last_tag_seq) + " cq " +
                         std::to_string(r.links[i].cq.size()) + "}";
                }
            }
            s.fail(d);
            return 1;
        }
        deliver_due(s);
        int order[3] = {0, 1, 2};
        if (c.policy == 1 || c.policy == 2) {
            std::sort(order, order + 3, [&](int a, int b) {
                const uint64_t pa = progress_of(s.ranks[a]), pb = progress_of(s.ranks[b]);
                return c.policy == 1 ? pa > pb : pa < pb;
            });
        } else if (c.policy == 3) {
            for (int k = 2; k > 0; --k) {
                const int j = int(splitmix64(s.rng) % uint64_t(k + 1));
                std::swap(order[k], order[j]);
            }
        } else {
            const int rot = int(iter % 3);
            for (int k = 0; k < 3; ++k) order[k] = (k + rot) % 3;
        }
        bool prog = false;
        for (int k = 0; k < 3; ++k) {
            Rank &r = s.ranks[order[k]];
            if (r.phase == PH_DONE) continue;
            if (advance(s, r)) { prog = true; break; }
        }
        {
            uint64_t lo = UINT64_MAX, hi = 0;
            for (const Rank &r : s.ranks) {
                lo = std::min(lo, r.next_seq);
                hi = std::max(hi, r.next_seq);
            }
            s.max_skew = std::max(s.max_skew, hi - lo);
        }
        bool done = true;
        for (const Rank &r : s.ranks)
            if (r.phase != PH_DONE) done = false;
        if (done) return 0;
        if (!prog) {
            uint64_t t = UINT64_MAX;
            for (const Wr &w : s.wrs)
                if (!w.delivered) t = std::min(t, w.deliver_ns);
            // Only events strictly in the future can move the clock: an available
            // completion on a rank that already finished is never polled again.
            for (const Rank &r : s.ranks)
                for (const LinkState &L : r.links)
                    for (const Cqe &q : L.cq)
                        if (q.t > s.now) t = std::min(t, q.t);
            if (t == UINT64_MAX) {
                std::string d = "deadlock: ranks blocked with no wire or completion event pending:";
                for (const Rank &r : s.ranks) {
                    d += " [rank " + std::to_string(r.id) + " op " + std::to_string(r.op) +
                         " phase " + std::to_string(r.phase) + " seq " +
                         std::to_string(r.next_seq) + " slot " + std::to_string(r.acq_slot) + "]";
                    for (uint32_t i = 0; i < HM_RDMA_LINKS; ++i) {
                        const hm_rdma_rx_slot_t &rs = r.links[i].rx.slot[r.acq_slot];
                        d += " L" + std::to_string(i) + "{seq " + std::to_string(rs.seq) +
                             " dmask " + std::to_string(rs.data_mask) + " dbytes " +
                             std::to_string(rs.data_bytes) + " done " +
                             std::to_string(rs.data_done) + " p2mask " +
                             std::to_string(rs.phase2_mask) + " p2done " +
                             std::to_string(rs.phase2_done) + "}";
                    }
                }
                s.fail(d);
                return 2;
            }
            s.now = std::max(s.now, t);
        }
    }
}

// Analytic per-link bytes for one collective, from v8's own shard bounds.
uint64_t per_link_bytes(uint32_t rank, uint32_t elems, bool fp32_in, uint32_t mode, uint32_t link) {
    (void)fp32_in;
    const uint64_t payload = uint64_t(elems) * 4;
    const uint64_t wire = mode_bf16_in(mode) ? payload / 2 : payload;
    if (mode_one_round(mode)) return wire;
    uint64_t bounds[4];
    hm_rdma_shard_bounds(wire, bounds);
    const uint32_t divisor = mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;
    const uint32_t owner = (rank + 1 + link) % 3;
    return (bounds[owner + 1] - bounds[owner]) + (bounds[rank + 1] - bounds[rank]) / divisor;
}

size_t g_last_errors = 0;

struct Totals {
    uint64_t rounds = 0, wrs = 0, signaled = 0, gate_blocks = 0;
    uint64_t bytes_link[HM_RDMA_LINKS]{};
    uint64_t max_skew = 0;
};

int run_case(const Cfg &base, bool one_round, bool embed_local, std::vector<uint64_t> &digests_out,
             Totals &tot, bool verbose) {
    Sim s;
    s.cfg = base;
    s.cfg.one_round = one_round;
    s.cfg.embed_local = embed_local;
    init_sim(s);
    const int rc = run(s);
    // ---- invariants
    uint64_t allreduce_ops = 0;
    for (const Op &op : s.ops)
        if (op.kind == Op::ALLREDUCE) ++allreduce_ops;
    for (Rank &r : s.ranks) {
        if (r.op != s.ops.size()) s.fail("rank did not finish the program");
        if (r.next_seq != allreduce_ops) s.fail("sequence count mismatch");
        if (r.next_inline_seq != (s.ops.back().rows + kInlinePicks - 1) / kInlinePicks)
            s.fail("inline sequence count mismatch");
        for (size_t oi = 0; oi < s.ops.size(); ++oi) {
            const Op &op = s.ops[oi];
            const OpStat &st = r.stats[oi];
            uint32_t expect_rounds = 0, expect_mode = 0;
            if (op.kind == Op::ALLREDUCE) {
                expect_mode = bf16_mode(op.elems, op.fp32_in);
                if (one_round) expect_mode = one_round_equivalent(expect_mode);
                expect_rounds = mode_one_round(expect_mode) ? 1 : 2;
                for (uint32_t l = 0; l < HM_RDMA_LINKS; ++l)
                    if (st.bytes_link[l] != per_link_bytes(r.id, op.elems, op.fp32_in, expect_mode, l))
                        s.fail("per-link bytes differ from the v8 shard model");
            } else if (op.kind == Op::INLINE) {
                expect_rounds = (op.rows + kInlinePicks - 1) / kInlinePicks;
                uint64_t expect_inline = 0;
                for (uint32_t off = 0; off < op.rows; off += kInlinePicks)
                    expect_inline += std::min(kInlinePicks, op.rows - off) * kPickBytes;
                for (uint32_t l = 0; l < HM_RDMA_LINKS; ++l)
                    if (st.bytes_link[l] != expect_inline) s.fail("inline bytes");
            }
            if (st.rounds != expect_rounds) s.fail("round count differs from the protocol");
            if (op.kind == Op::ALLREDUCE && st.mode != expect_mode) s.fail("mode mismatch");
        }
        for (size_t oi = 0; oi < r.digests.size(); ++oi)
            if (r.digests[oi] != s.ranks[0].digests[oi]) s.fail("ranks published different bytes");
    }
    // per-op rounds/bytes are identical on every rank by construction of the protocol
    const Rank &r0 = s.ranks[0];
    for (size_t oi = 0; oi < s.ops.size(); ++oi) {
        tot.rounds += r0.stats[oi].rounds;
        tot.wrs += r0.stats[oi].wrs;
        tot.signaled += r0.stats[oi].signaled;
        tot.gate_blocks += r0.stats[oi].gate_blocks;
        for (uint32_t l = 0; l < HM_RDMA_LINKS; ++l) tot.bytes_link[l] += r0.stats[oi].bytes_link[l];
    }
    digests_out = r0.digests;
    tot.max_skew = s.max_skew;
    const bool ok = s.errors.empty() && rc == 0;
    g_last_errors = s.errors.size();
    std::printf("{\"case\":\"%s\",\"one_round\":%d,\"embed_local\":%d,\"rows\":%u,\"layers\":%u,"
                "\"slots\":%u,\"ops\":%zu,\"rounds\":%llu,\"bytes_link0\":%llu,\"bytes_link1\":%llu,"
                "\"wrs\":%llu,\"signaled\":%llu,\"gate_blocks\":%llu,\"t_end_ns\":%llu,"
"\"events\":%llu,\"max_skew\":%llu,\"errors\":%zu,\"ok\":%d}\n",
                base.name.c_str(), int(one_round), int(embed_local), base.rows, base.layers,
                base.slots, s.ops.size(), (unsigned long long)tot.rounds,
                (unsigned long long)tot.bytes_link[0], (unsigned long long)tot.bytes_link[1],
                (unsigned long long)tot.wrs, (unsigned long long)tot.signaled,
                (unsigned long long)tot.gate_blocks, (unsigned long long)s.now,
                (unsigned long long)s.delivered, (unsigned long long)s.max_skew,
                s.errors.size(), int(ok));
    std::printf("  early_data=%llu early_validated=%llu\n",
                (unsigned long long)s.early_data, (unsigned long long)s.early_validated);
    if (verbose) {
        for (size_t oi = 0; oi < s.ops.size(); ++oi) {
            const OpStat &st = r0.stats[oi];
            std::printf("  op %2zu %-7s rows=%u mode=%u rounds=%u bytes=[%llu,%llu] wrs=%u "
                        "sig=%u gate=%u t_post=%llu t_arrive=%llu t_visible=%llu pend_sq=%llu "
                        "digest=%016llx\n",
                        oi, s.ops[oi].name, s.ops[oi].rows, st.mode, st.rounds,
                        (unsigned long long)st.bytes_link[0], (unsigned long long)st.bytes_link[1],
                        st.wrs, st.signaled, st.gate_blocks, (unsigned long long)st.t_post,
                        (unsigned long long)st.t_arrive, (unsigned long long)st.t_visible,
                        (unsigned long long)st.pending_sq_at_publish,
                        (unsigned long long)st.digest);
        }
    }
    for (const std::string &e : s.errors) std::printf("  ERROR %s\n", e.c_str());
    return ok ? 0 : 1;
}

void break_even_table() {
    std::printf("\n# break-even: one-round instead of two-round, per link, extra bytes and the\n"
                "# round latency L below which the extra wire time would cost more than the round\n");
    std::printf("rows op      mode_actual rounds bytes_actual bytes_1round extra_bytes "
                "L*@12.5GB/s L*@25GB/s L*@50GB/s\n");
    const uint32_t rows_list[] = {1, 2, 3, 4, 6, 7, 8, 16};
    for (uint32_t rows : rows_list) {
        struct { const char *name; uint32_t elems; bool fp32; } ops[4] = {
            {"embed", rows * kHidden, false},
            {"engram", rows * kEngramKv, true},
            {"attn", rows * kHidden, false},
            {"ffn", rows * kHidden, true},
        };
        for (const auto &o : ops) {
            const uint32_t actual = bf16_mode(o.elems, o.fp32);
            const uint32_t cand = one_round_equivalent(actual);
            if (actual == cand) continue;
            uint64_t ba = 0, bc = 0;
            for (uint32_t l = 0; l < HM_RDMA_LINKS; ++l) {
                ba = std::max(ba, per_link_bytes(0, o.elems, o.fp32, actual, l));
                bc = std::max(bc, per_link_bytes(0, o.elems, o.fp32, cand, l));
            }
            const double extra = double(bc) - double(ba);
            std::printf("%-4u %-7s %-11u %u      %-12llu %-13llu %-11.0f %-10.2f %-9.2f %.2f\n",
                        rows, o.name, actual, mode_one_round(actual) ? 1u : 2u,
                        (unsigned long long)ba, (unsigned long long)bc, extra,
                        extra / 12.5, extra / 25.0, extra / 50.0);
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    bool quick = false;
    const char *only = nullptr;
    uint32_t only_rows = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
        else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) only = argv[++i];
        else if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) only_rows = uint32_t(std::atoi(argv[++i]));
    }
    std::vector<Cfg> cases;
    auto add = [&](const char *name, uint32_t rows, uint32_t layers, uint32_t slots) {
        Cfg c;
        c.name = name;
        c.rows = rows;
        c.layers = layers;
        c.slots = slots;
        cases.push_back(c);
    };
    add("nominal", 1, 40, 8);
    add("nominal", 2, 40, 8);
    add("nominal", 4, 40, 8);
    add("nominal", 8, 40, 8);
    add("nominal", 16, 4, 4);
    if (!quick) add("nominal", 64, 1, 4);
    {
        Cfg c;
        c.name = "asym";
        c.rows = 8;
        c.layers = 40;
        c.asym[0][1] = 8.0;
        c.asym[1][2] = 2.0;
        c.asym[2][0] = 0.5;
        c.policy = 1;
        cases.push_back(c);
        c.rows = 1;
        cases.push_back(c);
    }
    {
        Cfg c;
        c.name = "adversarial";
        c.rows = 1;
        c.layers = 40;
        c.jitter_ns = 40000;
        c.cqe_hold_ns = 5000;
        c.max_cqe = 1;
        c.cqe_order = 1;
        c.policy = 3;
        c.seed = 7;
        cases.push_back(c);
        c.rows = 8;
        cases.push_back(c);
        c.rows = 16;
        c.layers = 4;
        c.slots = 4;
        cases.push_back(c);
    }
    {
        Cfg c;
        c.name = "credit";
        c.rows = 8;
        c.layers = 40;
        c.slots = 2;
        c.ack_ns = 40000;
        c.asym[0][1] = 20.0;
        c.policy = 1;
        cases.push_back(c);
        c.rows = 1;
        cases.push_back(c);
    }
    {
        Cfg c;
        c.name = "early";
        c.mixed = true;
        c.rows = 1;
        c.layers = 1;
        c.slots = 4;
        c.jitter_ns = 60000;
        c.policy = 3;
        c.seed = 11;
        cases.push_back(c);
    }
    int failures = 0;
    for (const Cfg &base : cases) {
        if (only && base.name != only) continue;
        if (only_rows && base.rows != only_rows) continue;
        std::vector<uint64_t> ref;
        bool have_ref = false;
        for (int v = 0; v < 4; ++v) {
            const bool one_round = (v & 1) != 0;
            const bool embed_local = (v & 2) != 0;
            std::vector<uint64_t> digests;
            Totals tot;
            const bool verbose = base.name == "nominal" && base.rows == 1;
            failures += run_case(base, one_round, embed_local, digests, tot, verbose);
            if (!have_ref) {
                ref = digests;
                have_ref = true;
            } else if (digests != ref) {
                std::printf("  ERROR cross-variant digest mismatch in case %s rows=%u v=%d\n",
                            base.name.c_str(), base.rows, v);
                ++failures;
            }
        }
    }
    break_even_table();

    // ---- controls: inject one violation each; the checks must report it.
    struct Control { const char *fault; uint32_t rows; uint32_t layers; uint32_t slots; uint64_t ack_ns; bool asym; bool expect; };
    const Control controls[] = {
        {"wire", 1, 40, 8, 300, false, true},
        {"order", 1, 40, 8, 300, false, true},
        {"bf16wire", 1, 40, 8, 300, false, true},
        {"skip", 8, 40, 8, 300, false, true},
        {"earlypub", 8, 40, 8, 300, false, true},
        {"nogate", 1, 40, 1, 300, true, true},     // slots=1: the source slot can be overwritten in flight
        {"none", 1, 40, 1, 300, true, true},       // slots=1 with the v8 gate: refused by design (deadlock)
        {"nogate", 8, 40, 2, 40000, true, false},  // slots=2: lockstep ordering already protects reuse
        {"nogate", 1, 40, 2, 40000, true, false},
    };
    int control_failures = 0;
    for (const Control &ct : controls) {
        Cfg c;
        c.name = std::string("control-") + ct.fault;
        c.rows = ct.rows;
        c.layers = ct.layers;
        c.slots = ct.slots;
        c.ack_ns = ct.ack_ns;
        c.fault = ct.fault;
        if (ct.asym) { c.asym[0][1] = 20.0; c.policy = 1; }
        std::vector<uint64_t> digests;
        Totals tot;
        run_case(c, false, false, digests, tot, false);
        const bool detected = g_last_errors > 0;
        const bool pass = detected == ct.expect;
        std::printf("CONTROL %-10s rows=%-2u slots=%u detected=%zu expected=%d verdict=%s\n",
                    ct.fault, ct.rows, ct.slots, g_last_errors, int(ct.expect), pass ? "PASS" : "FAIL");
        if (!pass) ++control_failures;
    }
    failures += control_failures;
    std::printf("\n%s (%d failing checks)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
