#pragma once
// D169 bridge: W1 fused-v3 -> A139 HMNL fast8 caller contract (host-only).
// No allocation, no HIP dependency; HIP launch wrapper is d169_hip.hpp.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "w1_relu2_fused_v3_spec.hpp"

namespace d169 {

using w1fused_v3::CompactRouteEntry;
using w1fused_v3::CompactRouteTable;
using w1fused_v3::entry_active_tokens_rows;

inline constexpr uint32_t kMaxSlots = 40u;
inline constexpr uint32_t kMaxG = 75u;
inline constexpr uint32_t kFlashKw1 = 1536u;
inline constexpr uint32_t kFlashNw2 = 1536u;
inline constexpr uint32_t kFlashRankNw1[3] = {2400u, 2400u, 2368u};
inline constexpr uint32_t kFlashRankG[3] = {75u, 75u, 74u};

enum HostErr : uint32_t {
    kOk = 0u,
    kShape = 1u << 0,
    kRoute = 1u << 1,
    kAlign = 1u << 2,
    kOverlap = 1u << 3,
    kRec = 1u << 4,
    kBusy = 1u << 5,
    kState = 1u << 6,
    kLaunch = 1u << 7,
    kCancel = 1u << 8,
};

struct Shape {
    uint32_t Nw1 = 0u, Kw1 = 0u, Nw2 = 0u;
    uint32_t G = 0u;          // W1 neuron groups = W2 K groups = NG
    uint32_t Gw1 = 0u;        // W1 K groups = Kw1/32
    uint32_t ss = 0u, cs = 0u, stride = 0u, rec_bytes = 0u;
    uint32_t M = 0u, top_k = 0u, num_experts = 0u, U = 0u, Rlay = 0u, S = 0u;
};

inline uint64_t ceil_div64(uint64_t a, uint64_t b) { return (a + b - 1u) / b; }

inline uint32_t make_shape(uint32_t Nw1, uint32_t Kw1, uint32_t Nw2, uint32_t M,
                           uint32_t top_k, uint32_t num_experts, uint32_t U,
                           uint32_t Rlay, Shape& sh, uint32_t* detail = nullptr) {
    auto fail = [&](uint32_t d) {
        if (detail) *detail = d;
        return kShape;
    };
    if (w1fused_v3::compact_dim_error(M, top_k, num_experts) != w1fused_v3::kErrNone)
        return fail(1u);
    if (Nw1 == 0u || Nw1 > w1fused_v3::kMaxNeurons || (Nw1 % 32u) != 0u)
        return fail(2u);
    if (Kw1 == 0u || Kw1 > w1fused_v3::kMaxNeurons || (Kw1 % 32u) != 0u)
        return fail(3u);
    if (Nw2 == 0u || Nw2 > 1000000u) return fail(4u);
    if (U == 0u || U > kMaxSlots) return fail(5u);
    if (Rlay == 0u || Rlay > 65534u || Rlay > num_experts) return fail(6u);
    const uint32_t S = M * top_k;
    if (S == 0u || S > kMaxSlots) return fail(7u);
    const uint32_t G = Nw1 / 32u;
    if (G == 0u || G > kMaxG) return fail(8u);
    const uint64_t ss = ceil_div64(Nw2, 128u) * 128u;
    const uint64_t cs = ceil_div64(Nw2, 256u) * 128u;
    const uint64_t stride = ss + 32u * cs;
    const uint64_t rb = 128u + uint64_t(G) * stride;
    if (rb > 0xffffffffull || ss > 0xffffffffull || cs > 0xffffffffull ||
        stride > 0xffffffffull)
        return fail(9u);
    sh.Nw1 = Nw1;
    sh.Kw1 = Kw1;
    sh.Nw2 = Nw2;
    sh.G = G;
    sh.Gw1 = Kw1 / 32u;
    sh.ss = uint32_t(ss);
    sh.cs = uint32_t(cs);
    sh.stride = uint32_t(stride);
    sh.rec_bytes = uint32_t(rb);
    sh.M = M;
    sh.top_k = top_k;
    sh.num_experts = num_experts;
    sh.U = U;
    sh.Rlay = Rlay;
    sh.S = S;
    return kOk;
}

// Slot s (0..S-1) == W1 mid row s == m*top_k+slot_index, so act is a zero-copy
// view of mid. rec[s] packs (lay record id = route expert_id) << 16 | route z.
inline constexpr uint32_t rec_pack(uint32_t eid, uint32_t z) {
    return (eid << 16) | (z & 0xFFFFu);
}
inline constexpr uint32_t rec_lay(uint32_t r) { return r >> 16; }
inline constexpr uint32_t rec_mask(uint32_t r) { return r & 0xFFFFu; }

struct Plan {
    uint32_t S = 0u, U = 0u;
    uint32_t rec[kMaxSlots]{};
    uint32_t row[kMaxSlots]{};
    uint32_t slot_z[kMaxSlots]{};
    uint32_t slot_eid[kMaxSlots]{};
    uint32_t skipped_mask = 0u;
    uint32_t active_slots = 0u;
    uint32_t expert_C[kMaxSlots]{};
    uint32_t C_hist[5]{};
    uint32_t detail = 0u;
};

inline uint32_t plan_slots(const Shape& sh, const CompactRouteTable& route,
                           Plan& p) {
    p = Plan{};
    p.S = sh.S;
    p.U = sh.U;
    uint32_t err = kOk;
    for (uint32_t s = 0u; s < kMaxSlots; ++s) {
        p.row[s] = s;
        p.slot_z[s] = 0xFFFFFFFFu;
        p.slot_eid[s] = 0xFFFFFFFFu;
    }
    for (uint32_t z = 0u; z < sh.U; ++z) {
        const CompactRouteEntry& e = route.entries[z];
        const uint32_t re = w1fused_v3::route_entry_error(
            e, sh.M, sh.top_k, sh.num_experts);
        if (re != w1fused_v3::kErrNone) {
            p.detail = (z << 8) | re;
            return kRoute;
        }
        if (e.expert_id == w1fused_v3::kNoExpert) continue;
        const uint32_t eid = uint32_t(e.expert_id);
        if (eid >= sh.Rlay) {
            p.detail = (z << 8) | 0x40u;
            return kRec;
        }
        uint32_t C = 0u, tok[4] = {}, rows[4] = {};
        entry_active_tokens_rows(e, sh.top_k, C, tok, rows);
        if (C == 0u || C > 4u) {
            p.detail = (z << 8) | 0x41u;
            return kRoute;
        }
        p.expert_C[z] = C;
        p.C_hist[C]++;
        for (uint32_t t = 0u; t < C; ++t) {
            const uint32_t s = rows[t];
            if (s >= sh.S) {
                p.detail = (z << 8) | 0x42u;
                return kShape;
            }
            if (p.slot_z[s] != 0xFFFFFFFFu) {
                p.detail = (z << 8) | 0x43u;
                return kRoute;
            }
            p.slot_z[s] = z;
            p.slot_eid[s] = eid;
            p.rec[s] = rec_pack(eid, z);
            p.active_slots++;
        }
    }
    for (uint32_t s = 0u; s < sh.S; ++s) {
        if (p.slot_z[s] == 0xFFFFFFFFu) {
            p.skipped_mask |= (1u << s);
            p.rec[s] = 0u;  // unused slot: zero row, mask rec 0
        }
    }
    if (p.active_slots == 0u) {
        p.detail = 0x44u;
        return kRoute;
    }
    return err;
}

struct Bufs {
    const void* x;
    const void* w1_nib;
    const void* w1_sc;
    const void* force_static;
    const void* route;
    const void* mid;
    void* active;
    void* force;
    void* union_mask;
    uint32_t* w1_err;
    const void* lay;
    const void* asc;
    const void* rec;
    void* y;
    uint32_t* w2_err;
};

struct Ranges {
    uintptr_t a, n;
};

inline bool ptr_ok(const void* p, uintptr_t al) {
    return p != nullptr &&
           ((reinterpret_cast<uintptr_t>(p) & (al - 1u)) == 0u);
}
inline bool overlap(uintptr_t a, uintptr_t an, uintptr_t b, uintptr_t bn) {
    return a < b + bn && b < a + an;
}

inline uint32_t validate_bridge(const Shape& sh, const Plan& p, const Bufs& b) {
    uint32_t err = kOk;
    if (p.S != sh.S || p.U != sh.U) err |= kShape;
    if (!ptr_ok(b.x, 16u) || !ptr_ok(b.w1_nib, 16u) ||
        !ptr_ok(b.w1_sc, 4u) || !ptr_ok(b.force_static, 4u) ||
        !ptr_ok(b.route, 8u) || !ptr_ok(b.mid, 4u) ||
        !ptr_ok(b.active, 4u) || !ptr_ok(b.force, 4u) ||
        !ptr_ok(b.union_mask, 4u) || !ptr_ok(b.w1_err, 4u) ||
        !ptr_ok(b.lay, 128u) || !ptr_ok(b.asc, 4u) ||
        !ptr_ok(b.rec, 4u) || !ptr_ok(b.y, 4u) || !ptr_ok(b.w2_err, 4u))
        err |= kAlign;
    if (err) return err;
    // Check rec entries + slot map.
    const uint32_t* rec = reinterpret_cast<const uint32_t*>(b.rec);
    for (uint32_t s = 0u; s < sh.S; ++s) {
        if (rec[s] != p.rec[s]) err |= kRec;
        const uint32_t rz = rec_mask(rec[s]);
        const uint32_t rl = rec_lay(rec[s]);
        if (rz >= sh.U || rl >= sh.Rlay) err |= kRec;
        if ((p.skipped_mask & (1u << s)) == 0u &&
            (p.slot_z[s] != rz || p.slot_eid[s] != rl))
            err |= kRec;
    }
    if (err) return err;

    const uint64_t nib_bytes = uint64_t(sh.Nw1 / 2u) * sh.Kw1;
    const uint64_t sc_bytes = uint64_t(sh.Nw1) * sh.Gw1;
    const uint64_t x_sz = uint64_t(sh.M) * sh.Kw1 * 4u;
    const uint64_t nib_sz = uint64_t(sh.num_experts) * nib_bytes;
    const uint64_t sc_sz = uint64_t(sh.num_experts) * sc_bytes;
    const uint64_t fs_sz = uint64_t(sh.num_experts) * sh.G * 4u;
    const uint64_t route_sz = sizeof(CompactRouteTable);
    const uint64_t mid_sz = uint64_t(sh.S) * sh.Nw1 * 4u;
    const uint64_t mask_sz = uint64_t(sh.U) * sh.G * 4u;
    const uint64_t lay_sz = uint64_t(sh.Rlay) * sh.rec_bytes;
    const uint64_t asc_sz = uint64_t(sh.S) * sh.G * 4u;
    const uint64_t rec_sz = uint64_t(sh.S) * 4u;
    const uint64_t y_sz = uint64_t(sh.S) * sh.Nw2 * 4u;

    const Ranges in[] = {
        {uintptr_t(b.x), x_sz}, {uintptr_t(b.w1_nib), nib_sz},
        {uintptr_t(b.w1_sc), sc_sz}, {uintptr_t(b.force_static), fs_sz},
        {uintptr_t(b.route), route_sz}, {uintptr_t(b.lay), lay_sz},
        {uintptr_t(b.asc), asc_sz}, {uintptr_t(b.rec), rec_sz}};
    const Ranges out[] = {
        {uintptr_t(b.mid), mid_sz}, {uintptr_t(b.active), mask_sz},
        {uintptr_t(b.force), mask_sz}, {uintptr_t(b.union_mask), mask_sz},
        {uintptr_t(b.w1_err), 4u}, {uintptr_t(b.y), y_sz},
        {uintptr_t(b.w2_err), 4u}};
    const size_t nin = sizeof(in) / sizeof(in[0]);
    const size_t nout = sizeof(out) / sizeof(out[0]);
    for (size_t i = 0; i < nin; ++i)
        for (size_t j = i + 1; j < nin; ++j)
            if (overlap(in[i].a, in[i].n, in[j].a, in[j].n)) err |= kOverlap;
    for (size_t i = 0; i < nout; ++i)
        for (size_t j = i + 1; j < nout; ++j)
            if (overlap(out[i].a, out[i].n, out[j].a, out[j].n))
                err |= kOverlap;
    for (size_t i = 0; i < nout; ++i)
        for (size_t j = 0; j < nin; ++j)
            if (overlap(out[i].a, out[i].n, in[j].a, in[j].n)) err |= kOverlap;
    return err;
}

inline void init_asc_const(float* asc, uint32_t slots, uint32_t G) {
    const uint32_t one = 0x3F800000u;
    for (uint32_t i = 0u; i < slots * G; ++i) std::memcpy(asc + i, &one, 4u);
}

inline float code_f32(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = m < 2u ? m * 0x3F000000u : (252u + m) << 22u;
    const uint32_t bits = mag | ((c & 8u) << 28u);
    float f;
    std::memcpy(&f, &bits, 4u);
    return f;
}
inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4u);
    return u;
}
inline float bits_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4u);
    return f;
}

// Load-time static force bits from an HMNL record (same A139 ws: sc=0 -> 2^-127,
// sc=255 -> +inf/NaN, sc253/254 overflow on high E2M1). force_r[g] bit j set iff
// some output row n decodes nonfinite at (g,j). No per-step cost.
inline void force_from_hmnl_record(const uint8_t* rec, uint32_t N, uint32_t G,
                                   uint32_t* force_r, uint32_t* nonfinite_cols = nullptr) {
    const uint32_t ss = uint32_t(ceil_div64(N, 128u) * 128u);
    const uint32_t cs = uint32_t(ceil_div64(N, 256u) * 128u);
    const uint32_t stride = ss + 32u * cs;
    const uint8_t* body = rec + 128u;
    for (uint32_t g = 0u; g < G; ++g) {
        const uint8_t* block = body + size_t(g) * stride;
        uint32_t word = 0u;
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint8_t* col = block + ss + size_t(j) * cs;
            bool bad = false;
            for (uint32_t n = 0u; n < N && !bad; ++n) {
                const uint32_t sc = block[n];
                const uint32_t nib =
                    (uint32_t(col[n >> 1]) >> (4u * (n & 1u))) & 0xFu;
                const float ws = bits_f32(sc ? (sc << 23) : 0x00400000u);
                float prod;
                {
                    const float c = code_f32(nib);
                    volatile float a = c, b = ws;
                    prod = a * b;
                }
                const uint32_t pb = f32_bits(prod);
                if ((pb & 0x7F800000u) == 0x7F800000u) bad = true;
            }
            if (bad) {
                word |= (1u << j);
                if (nonfinite_cols) (*nonfinite_cols)++;
            }
        }
        force_r[g] = word;
    }
}

inline void force_from_hmnl(const uint8_t* lay, uint32_t Rlay, uint32_t N,
                            uint32_t G, uint32_t* force_all,
                            uint32_t* nonfinite_cols = nullptr) {
    const uint64_t rb = uint64_t(128u) +
                        uint64_t(G) * (uint64_t(ceil_div64(N, 128u) * 128u) +
                                       32u * uint64_t(ceil_div64(N, 256u) * 128u));
    for (uint32_t r = 0u; r < Rlay; ++r)
        force_from_hmnl_record(lay + size_t(r) * size_t(rb), N, G,
                               force_all + size_t(r) * G, nonfinite_cols);
}

// ---------------------------------------------------------------------------
// Two-slot ring state machine (cache lifetime / cancel / error validation).
// ---------------------------------------------------------------------------
enum SlotState : uint8_t { kFree = 0, kOpen = 1, kW1Q = 2, kBothQ = 3 };
struct RingEpoch {
    uint32_t epoch = 0u;
    uint8_t state = kFree;
    bool cancelled = false;
    bool w1_launched = false;
    bool w2_launched = false;
    bool w1_ok = false;
    bool w2_ok = false;
    bool w2_attempted = false;
};
struct Ring {
    RingEpoch s[2];
};
struct DrainResult {
    uint32_t epoch = 0u;
    bool cancelled = false;
    bool y_ready = false;
    uint32_t w1_err = 0u;
    uint32_t w2_err = 0u;
    uint32_t stream_err = 0u;
    uint32_t launch_err = 0u;
    uint32_t status = kOk;
};

inline uint32_t ring_begin(Ring& r, uint32_t slot, uint32_t& epoch_out) {
    if (slot >= 2u) return kState;
    RingEpoch& e = r.s[slot];
    if (e.state != kFree) return kBusy;
    e.state = kOpen;
    e.epoch++;
    e.cancelled = false;
    e.w1_launched = e.w2_launched = false;
    e.w1_ok = e.w2_ok = false;
    e.w2_attempted = false;
    epoch_out = e.epoch;
    return kOk;
}
inline uint32_t ring_mark_w1(Ring& r, uint32_t slot, uint32_t launch_err) {
    RingEpoch& e = r.s[slot];
    if (e.state != kOpen || e.cancelled) return kState;
    e.w1_launched = true;
    e.w1_ok = (launch_err == 0u);
    e.state = kW1Q;
    return e.w1_ok ? kOk : kLaunch;
}
inline uint32_t ring_mark_w2(Ring& r, uint32_t slot, uint32_t launch_err) {
    RingEpoch& e = r.s[slot];
    if (e.state != kW1Q) return kState;
    e.w2_attempted = true;
    if (e.cancelled) return kCancel;
    e.w2_launched = (launch_err == 0u);
    e.w2_ok = (launch_err == 0u);
    if (launch_err != 0u) return kLaunch;
    e.state = kBothQ;
    return kOk;
}
inline uint32_t ring_cancel(Ring& r, uint32_t slot) {
    RingEpoch& e = r.s[slot];
    if (e.state == kFree) return kState;
    if (e.state == kOpen) {
        e.cancelled = true;
        e.state = kFree;
        return kOk;
    }
    e.cancelled = true;
    return kCancel;  // still needs drain: W1 (and maybe W2) in flight
}
inline uint32_t ring_drain(Ring& r, uint32_t slot, uint32_t stream_err,
                           uint32_t w1_err, uint32_t w2_err, DrainResult& out) {
    RingEpoch& e = r.s[slot];
    out = DrainResult{};
    if (e.state == kOpen) {
        // aborted before launch: caller should ring_cancel; treat as error.
        out.status = kState;
        return kState;
    }
    if (e.state != kW1Q && e.state != kBothQ) {
        out.status = kState;
        return kState;
    }
    const bool complete = (e.state == kBothQ && e.w2_launched);
    const bool abort_ok = e.cancelled || !e.w1_ok ||
                          (e.w2_attempted && !e.w2_ok);
    if (!complete && !abort_ok) {
        out.status = kState;
        return kState;
    }
    out.launch_err = (!e.w1_ok ? 1u : 0u) |
                     ((e.w2_attempted && !e.w2_ok) ? 2u : 0u);
    out.w1_err = (e.w1_ok ? w1_err : 0u);
    out.w2_err = (e.w2_launched ? w2_err : 0u);
    out.stream_err = stream_err;
    out.epoch = e.epoch;
    out.cancelled = e.cancelled;
    const bool ok = complete && !e.cancelled && out.launch_err == 0u &&
                    stream_err == 0u && out.w1_err == 0u && out.w2_err == 0u;
    out.y_ready = ok;
    if (ok)
        out.status = kOk;
    else if (e.cancelled)
        out.status = kCancel;
    else if (out.launch_err)
        out.status = kLaunch;
    else
        out.status = out.w1_err ? (out.w1_err << 8) | 1u
                                : (out.w2_err ? (out.w2_err << 8) | 2u
                                              : (stream_err ? (stream_err << 8) | 3u
                                                            : kState));
    // Free only after drain; clear per-epoch device ownership.
    e.state = kFree;
    e.cancelled = false;
    e.w1_launched = e.w2_launched = false;
    e.w1_ok = e.w2_ok = false;
    e.w2_attempted = false;
    return out.status;
}

}  // namespace d169
