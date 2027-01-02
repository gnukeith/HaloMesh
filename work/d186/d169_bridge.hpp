#pragma once
// D169 bridge, reworked for the actual whole routed expert and the official
// routed MXFP4 x MXFP8 (E4M3 + E8M0) activation contract. Producer-only host
// body: no loader mapping, no consumer kernel, no weight precision change, no
// allocation and no HIP dependency.
//
// Old contract removed: 75/75/74 rank K-shards, one record per shard, F32
// relu2 mid passed to W2, and constant float asc=1.0. New contract: one whole
// expert per resident HMNL record (Nw1=7168 = 224 groups, Nw2=1536,
// Kw1=1536), a single fused activation/quantizer/mask producer pass, decoded
// E4M3 activation values, typed E8M0 activation scales, and explicit slot
// identity/epoch.

#if defined(__FAST_MATH__)
#error "D169 requires strict IEEE float semantics"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace d169 {

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// Whole routed expert geometry (Q/d168, Q/e224, wave-b).
inline constexpr u32 kWholeNw1 = 7168u;
inline constexpr u32 kWholeKw1 = 1536u;
inline constexpr u32 kWholeNw2 = 1536u;
inline constexpr u32 kWholeK = 7168u;
inline constexpr u32 kWholeG = 224u;
inline constexpr u32 kBlock = 32u;
inline constexpr u32 kMaxG = kWholeG;
inline constexpr u32 kMaxSlots = 40u;
inline constexpr u32 kMaxExperts = 512u;
inline constexpr u32 kMaxC = 4u;
inline constexpr u32 kMaxNw1 = kWholeNw1;
inline constexpr u32 kMaxNw2 = 1000000u;
inline constexpr u32 kNoRoute = 0xFFFFu;
inline constexpr u32 kNoRecord = 0xFFFFu;
inline constexpr u32 kRecInactive = 0xFFFFFFFFu;

// Host bridge error flags. kScale/kTail/kStale/kNonFinite/kData are producer
// validation flags; the low bits keep the old ring status encoding.
enum HostErr : u32 {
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
    kScale = 1u << 9,
    kTail = 1u << 10,
    kStale = 1u << 11,
    kNonFinite = 1u << 12,
    kData = 1u << 13,
};

enum ProdErr : u32 {
    kProdOk = 0u,
    kProdNonFinite = 1u << 0,
};

// ---------------------------------------------------------------------------
// Strict bit helpers.
// ---------------------------------------------------------------------------
inline u32 f32_bits(float f) {
    u32 u;
    std::memcpy(&u, &f, 4u);
    return u;
}
inline float bits_f32(u32 u) {
    float f;
    std::memcpy(&f, &u, 4u);
    return f;
}
inline bool is_nan_bits(u32 u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u;
}
inline bool is_inf_bits(u32 u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) == 0u;
}
inline bool is_nonfinite_bits(u32 u) { return (u & 0x7F800000u) == 0x7F800000u; }

inline constexpr u32 canon_nan_bits() { return 0x7FC00000u; }

// BF16 round-to-nearest-even with canonical positive NaN (Q/d147/Q/me10).
inline u16 bf16_from_f32_rne(float f) {
    const u32 u = f32_bits(f);
    if (is_nan_bits(u)) return 0x7FC0u;
    const u32 lsb = (u >> 16u) & 1u;
    return u16((u + 0x7FFFu + lsb) >> 16u);
}
inline float bf16_to_f32(u16 h) { return bits_f32(u32(h) << 16u); }

// ---------------------------------------------------------------------------
// Typed E4M3 (E4M3FN) and typed E8M0 activation scales.
// ---------------------------------------------------------------------------
struct E4M3 {
    u8 code = 0u;
};
static_assert(sizeof(E4M3) == 1u, "E4M3 must be one byte");

struct E8M0Scale {
    u8 code = 0u;
};
static_assert(sizeof(E8M0Scale) == 1u, "E8M0Scale must be one byte");

// Nearest-even E4M3FN encode of a clamped value. Matches the official helper:
// !(abs(v) <= 448) (including NaN and Inf) -> 0x7f with input sign; values in
// range round to nearest E4M3 magnitude, ties to even code, preserving sign.
inline E4M3 e4m3_encode(float v) {
    const u32 u = f32_bits(v);
    const u32 sign = (u >> 31u) & 1u;
    const u32 absb = u & 0x7FFFFFFFu;
    constexpr u32 k448Bits = 0x43E00000u;  // 448.0f
    if (absb > k448Bits) return E4M3{u8(0x7Fu | (sign << 7u))};
    if (absb == 0u) return E4M3{u8(sign << 7u)};
    const u32 exp = (absb >> 23u) & 0xFFu;
    const u32 mant = absb & 0x7FFFFFu;
    if (exp <= 120u) {
        // E4M3 subnormal range: value = m * 2^-9, m rounded 0..8 (ties even).
        const float scaled = bits_f32(absb) * 512.0f;
        const u32 sb = f32_bits(scaled);
        if (sb < 0x3F000000u) return E4M3{u8(sign << 7u)};  // < 0.5 -> 0
        int m = int(scaled);  // 0..7 truncation
        const float frac = scaled - float(m);
        if (frac > 0.5f) {
            ++m;
        } else if (frac == 0.5f && (m & 1)) {
            ++m;
        }
        // m == 8 is exactly E4M3 code 0x08 (2^-6).
        return E4M3{u8((sign << 7u) | u32(m))};
    }
    // Normal E4M3 range: 3 mantissa bits, RNE.
    const u32 lsb = (mant >> 20u) & 1u;
    u32 r = mant + 0x7FFFFu + lsb;
    u32 ef = exp - 120u;  // exp=121 (2^-6) -> ef=1; exp=135 (2^8) -> ef=15
    if (r & 0x800000u) {
        r &= 0x7FFFFFu;
        ++ef;
    }
    const u32 man3 = r >> 20u;
    if (ef >= 16u) return E4M3{u8(0x7Fu | (sign << 7u))};
    const u32 code = (ef << 3u) | man3;
    if (code >= 0x7Fu) return E4M3{u8(0x7Fu | (sign << 7u))};
    return E4M3{u8((sign << 7u) | code)};
}

// E4M3FN decode: code 0x7f/0xff -> canonical +qNaN (official helper policy);
// zero preserves sign; E4M3 subnormals and normals decode to exact F32 bits.
inline float e4m3_decode(E4M3 c) {
    const u32 sign = (u32(c.code) >> 7u) & 1u;
    const u32 code = u32(c.code) & 0x7Fu;
    if (code == 0x7Fu) return bits_f32(canon_nan_bits());
    if (code == 0u) return bits_f32(sign << 31u);
    const u32 ex = (code >> 3u) & 0xFu;
    const u32 man = code & 7u;
    u32 bits;
    if (ex == 0u) {
        // man in 1..7: man * 2^-9, normalized exactly.
        const u32 h = (man >= 4u) ? 2u : ((man >= 2u) ? 1u : 0u);
        const u32 ef = u32(127 - 9 + int(h));
        const u32 frac = (man << (23u - h)) & 0x7FFFFFu;
        bits = (sign << 31u) | (ef << 23u) | frac;
    } else {
        // (8+man)*2^(ex-10) = (1+man/8)*2^(ex-7)
        bits = (sign << 31u) | (u32(ex + 120u) << 23u) | (man << 20u);
    }
    return bits_f32(bits);
}

// A consumed E4M3 value is inactive iff its magnitude is zero (code 0x00/0x80).
// NaN code 0x7f is active and must not be silently skipped.
inline bool e4m3_nonzero(E4M3 c) { return (u32(c.code) & 0x7Fu) != 0u; }
inline bool e4m3_is_nan(E4M3 c) { return (u32(c.code) & 0x7Fu) == 0x7Fu; }

// Activation E8M0 scale: code 0 -> 2^-127, code 1..254 -> 2^(code-127).
// Code 255 is never valid for an activation scale (Q/me10 validate_mid).
inline bool e8m0_valid_activation(E8M0Scale s) { return s.code <= 254u; }
inline float e8m0_decode(E8M0Scale s) {
    if (s.code == 0u) return bits_f32(0x00400000u);  // 2^-127
    return bits_f32(u32(s.code) << 23u);
}
// A139 w2.hip accepts a float scale iff it is nonzero, finite, and either a
// normal with zero mantissa or any power of two (including 2^-127 subnormal).
inline bool is_a139_asc(float a) {
    const u32 ab = f32_bits(a);
    if (ab == 0u || ab >= 0x7F800000u) return false;
    return ((ab & 0x7FFFFFu) == 0u) || ((ab & (ab - 1u)) == 0u);
}
inline float e8m0_to_a139_asc(E8M0Scale s) { return e8m0_decode(s); }

// ---------------------------------------------------------------------------
// Official routed activation and MXFP8 (E4M3 + E8M0) group quantizer.
// Host tanh convention is pinned: double std::tanh -> F32, as in Q/me10 and
// Q/d147; actual device tanh rounding remains an explicit unknown.
// ---------------------------------------------------------------------------
inline u16 routed_activation_bf16(float acc) {
    const float clamped = float(16.0 * std::tanh(static_cast<double>(acc) / 16.0));
    float relu = bf16_to_f32(bf16_from_f32_rne(clamped));
    if (!(relu > 0.0f)) relu = std::isnan(relu) ? relu : 0.0f;
    const float sq = relu * relu;
    return bf16_from_f32_rne(sq);
}

// Quantize one 32-element group of BF16 activations into E4M3 codes + one
// typed E8M0 scale, writing decoded E4M3 values and the post-rounding active
// bit mask. Tail lanes j>=used write +0 values, code 0 and mask bit 0; the
// scale peak is taken over used lanes only. This is the single rounding point
// after which the active mask is generated (no second tensor pass).
inline void quantize_bf16_group(const u16 bf[kBlock], u32 used, E8M0Scale& scale,
                                E4M3 codes[kBlock], float decoded[kBlock],
                                u32& active_bits, bool& nonfinite_activation) {
    active_bits = 0u;
    for (u32 j = 0u; j < kBlock; ++j) {
        codes[j] = E4M3{0u};
        decoded[j] = 0.0f;  // +0
    }
    if (used == 0u || used > kBlock) {
        scale = E8M0Scale{0u};
        return;
    }
    // Official sequence starts peak at +0 and ignores NaN via max(a,b)=a<b?b:a.
    float peak = 0.0f;
    for (u32 j = 0u; j < used; ++j) {
        const float mag = std::fabs(bf16_to_f32(bf[j]));
        if (peak < mag) peak = mag;  // NaN comparison false: ignored
    }
    const u32 pbits = f32_bits(peak * (1.0f / 448.0f));
    const u32 exponent = (pbits >> 23u) & 0xFFu;
    const u32 mantissa = pbits & 0x7FFFFFu;
    const bool round_up =
        (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
    const u32 e8 = std::min(exponent + (round_up ? 1u : 0u), 254u);
    scale = E8M0Scale{u8(e8)};
    const float inv =
        (e8 == 0u) ? 0.0f : bits_f32((254u - e8) << 23u);
    for (u32 j = 0u; j < used; ++j) {
        const float v0 = bf16_to_f32(bf[j]) * inv;
        // std::max(std::min(v,448),-448) with NaN propagation.
        const float lo = (448.0f < v0) ? 448.0f : v0;      // min(v0,448)
        const float v = (lo < -448.0f) ? -448.0f : lo;     // max(lo,-448)
        const E4M3 code = e4m3_encode(v);
        codes[j] = code;
        decoded[j] = e4m3_decode(code);
        if (e4m3_nonzero(code)) active_bits |= (1u << j);
        if (e4m3_is_nan(code)) nonfinite_activation = true;
    }
}

// ---------------------------------------------------------------------------
// Route table, resident map, slot plan and typed slot identity.
// ---------------------------------------------------------------------------
struct RouteEntry {
    int32_t expert_id = -1;  // -1 means skipped/no expert
    u64 slot_mask = 0u;      // bit s = token slot row s = m*top_k + k
};
struct RouteTable {
    u32 U = 0u, S = 0u, M = 0u, top_k = 0u;
    RouteEntry entries[kMaxSlots]{};
};

inline u32 build_route_table(const int32_t* ids, u32 M, u32 top_k, u32 num_experts,
                             RouteTable& rt, u32* detail = nullptr) {
    auto fail = [&](u32 d) {
        if (detail) *detail = d;
        return kRoute;
    };
    rt = RouteTable{};
    if (ids == nullptr || M == 0u || M > 4u || top_k == 0u || top_k > 10u ||
        u64(M) * top_k > kMaxSlots || num_experts == 0u || num_experts > kMaxExperts)
        return fail(1u);
    const u32 S = M * top_k;
    rt.S = S;
    rt.M = M;
    rt.top_k = top_k;
    u32 U = 0u;
    for (u32 m = 0u; m < M; ++m) {
        for (u32 k = 0u; k < top_k; ++k) {
            const int32_t eid = ids[m * top_k + k];
            if (eid == -1) continue;
            if (eid < 0 || u32(eid) >= num_experts) return fail(2u);
            // Reject duplicate expert within one token.
            for (u32 kk = 0u; kk < k; ++kk)
                if (ids[m * top_k + kk] == eid) return fail(3u);
            u32 z = U;
            for (u32 zz = 0u; zz < U; ++zz) {
                if (rt.entries[zz].expert_id == eid) {
                    z = zz;
                    break;
                }
            }
            if (z == U) {
                if (U >= kMaxSlots) return fail(4u);
                rt.entries[U].expert_id = eid;
                rt.entries[U].slot_mask = 0u;
                ++U;
            }
            const u32 s = m * top_k + k;
            rt.entries[z].slot_mask |= (u64(1u) << s);
            const u32 C = u32(__builtin_popcountll(rt.entries[z].slot_mask));
            if (C > kMaxC) return fail(5u);
        }
    }
    rt.U = U;
    return kOk;
}

// One rank's resident whole experts: global expert id -> local record id.
struct ResidentMap {
    u32 n = 0u;
    u32 record[kMaxExperts]{};
};
inline void identity_resident_map(u32 num_experts, u32 Rlay, ResidentMap& m) {
    m.n = num_experts;
    for (u32 i = 0u; i < kMaxExperts; ++i)
        m.record[i] = (i < Rlay) ? i : kNoRecord;
}

struct Shape {
    u32 Nw1 = 0u;      // W1 neuron width = W2 K columns (group padded)
    u32 Kw1 = 0u;      // W1 input width = W2 output rows context
    u32 Nw2 = 0u;      // W2 output rows
    u32 K_live = 0u;   // live W2 K columns, 32*(G-1) < K_live <= 32*G
    u32 G = 0u;        // W1 neuron groups = W2 K groups = NG
    u32 Gw1 = 0u;      // W1 K groups = Kw1/32
    u32 ss = 0u, cs = 0u, stride = 0u, rec_bytes = 0u;
    u32 M = 0u, top_k = 0u, num_experts = 0u, U = 0u, Rlay = 0u, S = 0u;
};

inline u64 ceil_div64(u64 a, u64 b) { return (a + b - 1u) / b; }

inline u32 make_shape_ex(u32 Nw1, u32 Kw1, u32 Nw2, u32 K_live, u32 M, u32 top_k,
                         u32 num_experts, u32 U, u32 Rlay, Shape& sh,
                         u32* detail = nullptr) {
    auto fail = [&](u32 d) {
        if (detail) *detail = d;
        return kShape;
    };
    if (M == 0u || M > 4u || top_k == 0u || top_k > 10u) return fail(1u);
    const u64 S64 = u64(M) * top_k;
    if (S64 == 0u || S64 > kMaxSlots) return fail(2u);
    if (num_experts == 0u || num_experts > kMaxExperts) return fail(3u);
    if (Nw1 == 0u || Nw1 > kMaxNw1 || (Nw1 % kBlock) != 0u) return fail(4u);
    if (Kw1 == 0u || (Kw1 % kBlock) != 0u || Kw1 > kMaxNw1) return fail(5u);
    if (Nw2 == 0u || Nw2 > kMaxNw2) return fail(6u);
    const u32 G = Nw1 / kBlock;
    if (G == 0u || G > kMaxG) return fail(7u);
    if (K_live == 0u || K_live > Nw1 || K_live <= (G - 1u) * kBlock)
        return fail(8u);
    if (U == 0u || U > kMaxSlots) return fail(9u);
    if (Rlay == 0u || Rlay > num_experts || Rlay > 65534u) return fail(10u);
    const u64 ss = ceil_div64(Nw2, 128u) * 128u;
    const u64 cs = ceil_div64(Nw2, 256u) * 128u;
    const u64 stride = ss + 32u * cs;
    const u64 rb = 128u + u64(G) * stride;
    if (rb > 0xFFFFFFFFull || ss > 0xFFFFFFFFull || cs > 0xFFFFFFFFull ||
        stride > 0xFFFFFFFFull)
        return fail(11u);
    sh = Shape{};
    sh.Nw1 = Nw1;
    sh.Kw1 = Kw1;
    sh.Nw2 = Nw2;
    sh.K_live = K_live;
    sh.G = G;
    sh.Gw1 = Kw1 / kBlock;
    sh.ss = u32(ss);
    sh.cs = u32(cs);
    sh.stride = u32(stride);
    sh.rec_bytes = u32(rb);
    sh.M = M;
    sh.top_k = top_k;
    sh.num_experts = num_experts;
    sh.U = U;
    sh.Rlay = Rlay;
    sh.S = u32(S64);
    return kOk;
}

inline bool is_whole_expert_shape(const Shape& sh) {
    return sh.Nw1 == kWholeNw1 && sh.Kw1 == kWholeKw1 && sh.Nw2 == kWholeNw2 &&
           sh.K_live == kWholeK && sh.G == kWholeG &&
           sh.Gw1 == kWholeKw1 / kBlock && sh.ss == 1536u && sh.cs == 768u &&
           sh.stride == 26112u && sh.rec_bytes == 5849216u;
}

// Production constructor: enforces actual whole-expert dimensions. The old
// rank K-shard shapes (2400/2400/2368 rows, G=75/75/74) are rejected.
inline u32 make_shape(u32 Nw1, u32 Kw1, u32 Nw2, u32 M, u32 top_k,
                      u32 num_experts, u32 U, u32 Rlay, Shape& sh,
                      u32* detail = nullptr) {
    if (Nw1 != kWholeNw1 || Kw1 != kWholeKw1 || Nw2 != kWholeNw2) {
        if (detail) *detail = 0x100u;
        return kShape;
    }
    return make_shape_ex(Nw1, Kw1, Nw2, Nw1, M, top_k, num_experts, U, Rlay, sh,
                         detail);
}
inline u32 make_whole_shape(u32 M, u32 top_k, u32 num_experts, u32 U, u32 Rlay,
                            Shape& sh, u32* detail = nullptr) {
    return make_shape(kWholeNw1, kWholeKw1, kWholeNw2, M, top_k, num_experts, U,
                      Rlay, sh, detail);
}

inline constexpr u32 rec_pack(u32 record, u32 route_z) {
    return ((record & 0xFFFFu) << 16u) | (route_z & 0xFFFFu);
}
inline constexpr u32 rec_record(u32 r) { return r >> 16u; }
inline constexpr u32 rec_route(u32 r) { return r & 0xFFFFu; }
inline constexpr bool rec_is_active(u32 r) { return r != kRecInactive; }

struct SlotPlan {
    u32 slot = 0u;
    u32 route_z = kNoRoute;
    u32 expert_id = 0xFFFFFFFFu;
    u32 record = kNoRecord;
    u32 epoch = 0u;
    u8 active = 0u;
};

struct Plan {
    u32 S = 0u, U = 0u, Rlay = 0u, epoch = 0u;
    SlotPlan slot[kMaxSlots]{};
    u32 rec[kMaxSlots]{};
    u64 skipped_mask = 0u;
    u32 active_slots = 0u;
    u32 expert_C[kMaxSlots]{};
    u32 C_hist[5]{};
    u32 detail = 0u;
};

inline u32 plan_slots(const Shape& sh, const RouteTable& route,
                      const ResidentMap& map, Plan& p, u32 epoch = 1u) {
    p = Plan{};
    p.S = sh.S;
    p.U = sh.U;
    p.Rlay = sh.Rlay;
    p.epoch = epoch;
    for (u32 s = 0u; s < kMaxSlots; ++s) {
        p.slot[s].slot = s;
        p.slot[s].route_z = kNoRoute;
        p.slot[s].record = kNoRecord;
        p.slot[s].epoch = epoch;
        p.slot[s].active = 0u;
        p.rec[s] = kRecInactive;
    }
    if (epoch == 0u) {
        p.detail = 1u;
        return kState;
    }
    if (route.S != sh.S || route.M != sh.M || route.top_k != sh.top_k ||
        route.U != sh.U || map.n != sh.num_experts) {
        p.detail = 2u;
        return kShape;
    }
    bool record_used[kMaxExperts]{};
    for (u32 z = 0u; z < sh.U; ++z) {
        const RouteEntry& e = route.entries[z];
        if (e.expert_id == -1) {
            if (e.slot_mask != 0u) {
                p.detail = (z << 8u) | 0x10u;
                return kRoute;
            }
            continue;
        }
        if (e.expert_id < 0 || u32(e.expert_id) >= sh.num_experts) {
            p.detail = (z << 8u) | 0x11u;
            return kRoute;
        }
        const u32 eid = u32(e.expert_id);
        const u32 record = map.record[eid];
        if (record == kNoRecord || record >= sh.Rlay || record >= 0xFFFFu) {
            p.detail = (z << 8u) | 0x12u;
            return kRec;
        }
        if (record_used[record]) {
            p.detail = (z << 8u) | 0x13u;
            return kRec;
        }
        record_used[record] = true;
        if ((e.slot_mask >> sh.S) != 0u) {
            p.detail = (z << 8u) | 0x14u;
            return kRoute;
        }
        const u32 C = u32(__builtin_popcountll(e.slot_mask));
        if (C == 0u || C > kMaxC) {
            p.detail = (z << 8u) | 0x15u;
            return kRoute;
        }
        p.expert_C[z] = C;
        p.C_hist[C]++;
        for (u32 s = 0u; s < sh.S; ++s) {
            if (((e.slot_mask >> s) & 1u) == 0u) continue;
            SlotPlan& sp = p.slot[s];
            if (sp.active) {
                p.detail = (z << 8u) | 0x16u;
                return kRoute;
            }
            if (sp.route_z != kNoRoute) {
                p.detail = (z << 8u) | 0x17u;
                return kRoute;
            }
            sp.route_z = z;
            sp.expert_id = eid;
            sp.record = record;
            sp.epoch = epoch;
            sp.active = 1u;
            p.rec[s] = rec_pack(record, z);
            p.active_slots++;
        }
    }
    if (p.active_slots == 0u) {
        p.detail = 0x18u;
        return kRoute;
    }
    for (u32 s = 0u; s < sh.S; ++s) {
        if (!p.slot[s].active) {
            p.skipped_mask |= (u64(1u) << s);
            p.rec[s] = kRecInactive;
        }
    }
    return kOk;
}

// ---------------------------------------------------------------------------
// Load-time static force mask from an HMNL v1 whole-expert record.
// Same scale decode as A139 w2.hip (code 0 -> 2^-127, code 255 -> +inf) and
// same E2M1 code decode. force_r[g] bit j is set iff some output row n decodes
// a non-finite weight product at column j. Logical body bytes read per record
// are N*G*17 (scale plane N*G + nibble plane N*G*16).
// ---------------------------------------------------------------------------
inline float code_f32(u32 c) {
    const u32 m = c & 7u;
    const u32 mag = m < 2u ? m * 0x3F000000u : (252u + m) << 22u;
    return bits_f32(mag | ((c & 8u) << 28u));
}

inline bool weight_product_nonfinite(u32 nib, float ws) {
    const float c = code_f32(nib);
    volatile float a = c;
    volatile float b = ws;
    const float prod = a * b;
    return is_nonfinite_bits(f32_bits(prod));
}

inline bool force_from_hmnl_record(const u8* rec, u32 N, u32 G, u32* force_r,
                                   u64* bytes_read = nullptr) {
    if (rec == nullptr || force_r == nullptr || N == 0u || N > kMaxNw2 || G == 0u ||
        G > kMaxG)
        return false;
    const u64 ss = ceil_div64(N, 128u) * 128u;
    const u64 cs = ceil_div64(N, 256u) * 128u;
    const u64 stride = ss + 32u * cs;
    const u8* body = rec + 128u;
    for (u32 g = 0u; g < G; ++g) {
        const u8* block = body + size_t(g) * size_t(stride);
        u32 word = 0u;
        // Read each scale byte and each row-pair nibble byte once (row pair
        // low nibble = even row, high nibble = odd row).
        for (u32 qb = 0u; qb < (N + 1u) / 2u; ++qb) {
            const u32 n0 = 2u * qb;
            const u32 n1 = n0 + 1u;
            const bool has1 = n1 < N;
            const u32 sc0 = block[n0];
            const u32 sc1 = has1 ? block[n1] : 0u;
            const float ws0 = bits_f32(sc0 ? (sc0 << 23u) : 0x00400000u);
            const float ws1 = bits_f32(sc1 ? (sc1 << 23u) : 0x00400000u);
            const u8* base = block + size_t(ss) + qb;
            for (u32 j = 0u; j < 32u; ++j) {
                const u8 by = base[size_t(j) * size_t(cs)];
                bool bad = weight_product_nonfinite(u32(by) & 0xFu, ws0);
                if (has1) bad |= weight_product_nonfinite(u32(by) >> 4u, ws1);
                if (bad) word |= (1u << j);
            }
        }
        force_r[g] = word;
    }
    if (bytes_read) *bytes_read += u64(N) * u64(G) * 17u;
    return true;
}

inline bool force_from_hmnl(const u8* lay, u32 Rlay, u32 N, u32 G, u32* force_all,
                            u64* bytes_read = nullptr) {
    if (lay == nullptr || force_all == nullptr || Rlay == 0u) return false;
    const u64 ss = ceil_div64(N, 128u) * 128u;
    const u64 cs = ceil_div64(N, 256u) * 128u;
    const u64 stride = ss + 32u * cs;
    const u64 rb = 128u + u64(G) * stride;
    for (u32 r = 0u; r < Rlay; ++r) {
        if (!force_from_hmnl_record(lay + size_t(r) * size_t(rb), N, G,
                                    force_all + size_t(r) * G, bytes_read))
            return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Producer buffers and producer pass.
// raw is F32 W1 accumulator (pre routed activation); act receives decoded
// E4M3 values and may alias raw exactly (in-place) or be disjoint. scale is a
// byte array of typed E8M0Scale. rec/slot_epoch are slot identity outputs.
// lay/y/w2_err are consumer/loader buffers validated for non-overlap only.
// ---------------------------------------------------------------------------
struct Bufs {
    const void* raw = nullptr;
    const void* force_static = nullptr;
    void* act = nullptr;
    void* scale = nullptr;
    void* active = nullptr;
    void* force = nullptr;
    void* union_mask = nullptr;
    void* rec = nullptr;
    void* slot_epoch = nullptr;
    u32* prod_err = nullptr;
    const void* lay = nullptr;
    void* y = nullptr;
    u32* w2_err = nullptr;
};

struct ProduceStats {
    u64 raw_reads = 0u;
    u64 act_writes = 0u;
    u64 scale_writes = 0u;
    u64 mask_words_written = 0u;
    u64 force_words_read = 0u;
    u64 rec_writes = 0u;
    u64 groups = 0u;
    u64 slots_active = 0u;
    u64 slots_skipped = 0u;
    u64 raw_bytes = 0u;
    u64 act_bytes = 0u;
    u64 scale_bytes = 0u;
    u64 mask_bytes = 0u;
};

inline bool ptr_ok(const void* p, uintptr_t al) {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (al - 1u)) == 0u;
}
inline bool range_overlap(uintptr_t a, u64 an, uintptr_t b, u64 bn) {
    if (an == 0u || bn == 0u) return false;
    return (a <= b) ? (b - a < an) : (a - b < bn);
}

struct Range {
    uintptr_t a;
    u64 n;
    const char* name;
};

inline u32 validate_setup(const Shape& sh, const Plan& p, const Bufs& b,
                          bool require_whole) {
    u32 err = kOk;
    if (require_whole && !is_whole_expert_shape(sh)) return kShape;
    if (p.S != sh.S || p.U != sh.U || p.Rlay != sh.Rlay) err |= kShape;
    if (p.epoch == 0u) err |= kStale;
    if (sh.S == 0u || sh.S > kMaxSlots || sh.U == 0u || sh.U > kMaxSlots ||
        sh.Rlay == 0u || sh.Rlay > sh.num_experts || sh.Rlay > 65534u)
        err |= kShape;
    if (sh.G == 0u || sh.G > kMaxG || sh.G * kBlock != sh.Nw1 ||
        sh.K_live <= (sh.G - 1u) * kBlock || sh.K_live > sh.Nw1)
        err |= kShape;
    if (sh.rec_bytes != 128u + u64(sh.G) * sh.stride) err |= kShape;
    // Plan must be internally consistent.
    u32 active_count = 0u;
    u64 skipped_bits = 0u;
    for (u32 s = 0u; s < sh.S; ++s) {
        const SlotPlan& sp = p.slot[s];
        if (sp.slot != s || sp.epoch != p.epoch) err |= kState;
        if (sp.active) {
            ++active_count;
            if (sp.route_z >= sh.U || sp.record >= sh.Rlay ||
                sp.expert_id >= sh.num_experts || sp.record >= 0xFFFFu) {
                err |= kRec;
            } else {
                if (p.rec[s] != rec_pack(sp.record, sp.route_z)) err |= kRec;
                if (p.rec[s] == kRecInactive) err |= kRec;
            }
        } else {
            if (sp.route_z != kNoRoute || sp.record != kNoRecord ||
                p.rec[s] != kRecInactive)
                err |= kRec;
            skipped_bits |= (u64(1u) << s);
        }
    }
    // A route entry may serve multiple token slots (C<=4); each record may
    // belong to one route entry only, and every slot of a route entry must
    // carry the same record/expert identity.
    bool record_seen[kMaxExperts]{};
    for (u32 z = 0u; z < sh.U; ++z) {
        bool have = false;
        u32 rec = 0u, eid = 0u;
        for (u32 s = 0u; s < sh.S; ++s) {
            const SlotPlan& sp = p.slot[s];
            if (!sp.active || sp.route_z != z) continue;
            if (!have) {
                have = true;
                rec = sp.record;
                eid = sp.expert_id;
                if (rec >= sh.Rlay || rec >= 0xFFFFu || record_seen[rec]) err |= kRec;
                else record_seen[rec] = true;
            } else if (sp.record != rec || sp.expert_id != eid) {
                err |= kRec;
            }
        }
    }
    if (active_count == 0u || active_count != p.active_slots) err |= kState;
    if (skipped_bits != p.skipped_mask) err |= kState;
    // Pointers / alignment.
    if (!ptr_ok(b.raw, 4u) || !ptr_ok(b.force_static, 4u) ||
        !ptr_ok(b.act, 4u) || !ptr_ok(b.scale, 1u) || !ptr_ok(b.active, 4u) ||
        !ptr_ok(b.force, 4u) || !ptr_ok(b.union_mask, 4u) ||
        !ptr_ok(b.rec, 4u) || !ptr_ok(b.slot_epoch, 4u) ||
        !ptr_ok(b.prod_err, 4u) || !ptr_ok(b.lay, 128u) || !ptr_ok(b.y, 4u) ||
        !ptr_ok(b.w2_err, 4u))
        err |= kAlign;
    if (err) return err;
    // Sizes (checked 64-bit).
    const u64 raw_sz = u64(sh.S) * sh.Nw1 * 4u;
    const u64 fs_sz = u64(sh.Rlay) * sh.G * 4u;
    const u64 act_sz = u64(sh.S) * sh.Nw1 * 4u;
    const u64 scale_sz = u64(sh.S) * sh.G * sizeof(E8M0Scale);
    const u64 mask_sz = u64(sh.U) * sh.G * 4u;
    const u64 rec_sz = u64(sh.S) * 4u;
    const u64 lay_sz = u64(sh.Rlay) * sh.rec_bytes;
    const u64 y_sz = u64(sh.S) * sh.Nw2 * 4u;
    const Range ins[] = {
        {uintptr_t(b.raw), raw_sz, "raw"},
        {uintptr_t(b.force_static), fs_sz, "force_static"},
        {uintptr_t(b.lay), lay_sz, "lay"},
    };
    const Range outs[] = {
        {uintptr_t(b.act), act_sz, "act"},
        {uintptr_t(b.scale), scale_sz, "scale"},
        {uintptr_t(b.active), mask_sz, "active"},
        {uintptr_t(b.force), mask_sz, "force"},
        {uintptr_t(b.union_mask), mask_sz, "union"},
        {uintptr_t(b.rec), rec_sz, "rec"},
        {uintptr_t(b.slot_epoch), rec_sz, "epoch"},
        {uintptr_t(b.prod_err), 4u, "prod_err"},
        {uintptr_t(b.y), y_sz, "y"},
        {uintptr_t(b.w2_err), 4u, "w2_err"},
    };
    const size_t nin = sizeof(ins) / sizeof(ins[0]);
    const size_t nout = sizeof(outs) / sizeof(outs[0]);
    for (size_t i = 0u; i < nin; ++i) {
        for (size_t j = i + 1u; j < nin; ++j)
            if (range_overlap(ins[i].a, ins[i].n, ins[j].a, ins[j].n))
                err |= kOverlap;
    }
    for (size_t i = 0u; i < nout; ++i) {
        for (size_t j = i + 1u; j < nout; ++j)
            if (range_overlap(outs[i].a, outs[i].n, outs[j].a, outs[j].n))
                err |= kOverlap;
    }
    for (size_t i = 0u; i < nout; ++i) {
        for (size_t j = 0u; j < nin; ++j) {
            const bool exact_alias =
                (i == 0u && j == 0u && outs[0].a == ins[0].a &&
                 outs[0].n == ins[0].n);  // act == raw in-place
            if (!exact_alias &&
                range_overlap(outs[i].a, outs[i].n, ins[j].a, ins[j].n))
                err |= kOverlap;
        }
    }
    return err;
}

inline u32 validate_producer_metadata(const Shape& sh, const Plan& p,
                                      const Bufs& b) {
    u32 err = kOk;
    const u32* rec = reinterpret_cast<const u32*>(b.rec);
    const u32* epoch = reinterpret_cast<const u32*>(b.slot_epoch);
    for (u32 s = 0u; s < sh.S; ++s) {
        if (rec[s] != p.rec[s]) err |= kRec;
        if (epoch[s] != p.epoch) err |= kStale;
    }
    if (*b.prod_err != kProdOk) err |= kNonFinite;
    return err;
}

// Single-pass producer. One pass over each active slot's raw accumulator:
// routed activation -> per-32 group MXFP8 E4M3 + E8M0 -> active mask from the
// E4M3 code. No second activation tensor pass and no separate mask builder.
inline u32 produce_bridge(const Shape& sh, const Plan& p, const Bufs& b,
                          ProduceStats* stats_out = nullptr, bool require_whole = true) {
    u32 err = validate_setup(sh, p, b, require_whole);
    if (err) return err;
    const float* raw = static_cast<const float*>(b.raw);
    float* act = static_cast<float*>(b.act);
    E8M0Scale* scale = static_cast<E8M0Scale*>(b.scale);
    u32* active = static_cast<u32*>(b.active);
    u32* force = static_cast<u32*>(b.force);
    u32* uni = static_cast<u32*>(b.union_mask);
    u32* rec = static_cast<u32*>(b.rec);
    u32* epoch = static_cast<u32*>(b.slot_epoch);
    const u32* force_static = static_cast<const u32*>(b.force_static);
    ProduceStats st{};
    u32 prod_flags = kProdOk;
    *b.prod_err = kProdOk;

    // Inactive slots: clear activation + typed scale, write identity sentinel.
    for (u32 s = 0u; s < sh.S; ++s) {
        if (p.slot[s].active) continue;
        float* dst = act + size_t(s) * sh.Nw1;
        for (u32 k = 0u; k < sh.Nw1; ++k) dst[k] = 0.0f;
        E8M0Scale* sc = scale + size_t(s) * sh.G;
        for (u32 g = 0u; g < sh.G; ++g) sc[g] = E8M0Scale{0u};
        rec[s] = kRecInactive;
        epoch[s] = p.epoch;
        st.slots_skipped++;
        st.act_writes += sh.Nw1;
        st.act_bytes += u64(sh.Nw1) * 4u;
        st.scale_writes += sh.G;
        st.scale_bytes += u64(sh.G);
        st.rec_writes += 2u;
    }

    for (u32 z = 0u; z < sh.U; ++z) {
        u32 rows[kMaxC]{};
        u32 C = 0u;
        for (u32 s = 0u; s < sh.S; ++s) {
            if (p.slot[s].active && p.slot[s].route_z == z) {
                if (C >= kMaxC) return kState;
                rows[C++] = s;
            }
        }
        if (C == 0u) {
            // No-expert route entry: clear masks, never leave stale bits.
            for (u32 g = 0u; g < sh.G; ++g) {
                active[size_t(z) * sh.G + g] = 0u;
                force[size_t(z) * sh.G + g] = 0u;
                uni[size_t(z) * sh.G + g] = 0u;
            }
            st.mask_words_written += 3u * sh.G;
            st.mask_bytes += 3u * u64(sh.G) * 4u;
            continue;
        }
        const u32 record = p.slot[rows[0]].record;
        for (u32 r = 0u; r < C; ++r) {
            const SlotPlan& sp = p.slot[rows[r]];
            if (sp.record != record || sp.route_z != z) return kRec;
            rec[rows[r]] = p.rec[rows[r]];
            epoch[rows[r]] = p.epoch;
            st.rec_writes += 2u;
        }
        for (u32 g = 0u; g < sh.G; ++g) {
            const u32 used =
                (g == sh.G - 1u) ? (sh.K_live - (sh.G - 1u) * kBlock) : kBlock;
            const u32 valid = (used == kBlock) ? 0xFFFFFFFFu : ((1u << used) - 1u);
            u32 act_word = 0u;
            for (u32 ri = 0u; ri < C; ++ri) {
                const u32 s = rows[ri];
                u16 bf[kBlock];
                for (u32 j = 0u; j < kBlock; ++j) {
                    if (j < used) {
                        const float yv = raw[size_t(s) * sh.Nw1 + size_t(g) * kBlock + j];
                        const u32 yb = f32_bits(yv);
                        if (is_nonfinite_bits(yb)) prod_flags |= kProdNonFinite;
                        bf[j] = routed_activation_bf16(yv);
                        st.raw_reads++;
                        st.raw_bytes += 4u;
                    } else {
                        bf[j] = 0x0000u;  // tail padding is not read
                    }
                }
                E8M0Scale sc{};
                E4M3 codes[kBlock];
                float decoded[kBlock];
                u32 bits = 0u;
                bool q_nf = false;
                quantize_bf16_group(bf, used, sc, codes, decoded, bits, q_nf);
                if (q_nf) prod_flags |= kProdNonFinite;
                scale[size_t(s) * sh.G + g] = sc;
                float* dst = act + size_t(s) * sh.Nw1 + size_t(g) * kBlock;
                for (u32 j = 0u; j < kBlock; ++j) dst[j] = decoded[j];
                act_word |= bits;
                st.act_writes += kBlock;
                st.act_bytes += u64(kBlock) * 4u;
                st.scale_writes++;
                st.scale_bytes += sizeof(E8M0Scale);
            }
            act_word &= valid;
            const u32 fword = force_static[size_t(record) * sh.G + g] & valid;
            active[size_t(z) * sh.G + g] = act_word;
            force[size_t(z) * sh.G + g] = fword;
            uni[size_t(z) * sh.G + g] = act_word | fword;
            st.force_words_read++;
            st.mask_words_written += 3u;
            st.mask_bytes += 3u * 4u;
            st.groups++;
        }
        st.slots_active += C;
    }
    *b.prod_err = prod_flags;
    if (stats_out) *stats_out = st;
    return kOk;
}

// Full diagnostic verifier of producer outputs (O(S*Nw1 + U*G) on host).
// Hot-path submit validation uses validate_bridge with verify_data=false;
// tests and coordinator acceptance use verify_data=true.
inline u32 verify_bridge_outputs(const Shape& sh, const Plan& p, const Bufs& b,
                                 bool require_whole = true) {
    u32 err = validate_setup(sh, p, b, require_whole);
    if (err) return err;
    err = validate_producer_metadata(sh, p, b);
    const float* act = static_cast<const float*>(b.act);
    const E8M0Scale* scale = static_cast<const E8M0Scale*>(b.scale);
    const u32* active = static_cast<const u32*>(b.active);
    const u32* force = static_cast<const u32*>(b.force);
    const u32* uni = static_cast<const u32*>(b.union_mask);
    const u32* force_static = static_cast<const u32*>(b.force_static);

    for (u32 s = 0u; s < sh.S; ++s) {
        const float* row = act + size_t(s) * sh.Nw1;
        const E8M0Scale* sc = scale + size_t(s) * sh.G;
        if (!p.slot[s].active) {
            for (u32 k = 0u; k < sh.Nw1; ++k)
                if (f32_bits(row[k]) != 0u) err |= kStale;
            for (u32 g = 0u; g < sh.G; ++g)
                if (sc[g].code != 0u) err |= kStale;
            continue;
        }
        for (u32 g = 0u; g < sh.G; ++g)
            if (!e8m0_valid_activation(sc[g])) err |= kScale;
        for (u32 k = 0u; k < sh.Nw1; ++k) {
            const float x = row[k];
            const u32 xb = f32_bits(x);
            const E4M3 re = e4m3_encode(x);
            if (f32_bits(e4m3_decode(re)) != xb) err |= kData;
            const u32 g = k / kBlock;
            const u32 j = k % kBlock;
            const u32 used =
                (g == sh.G - 1u) ? (sh.K_live - (sh.G - 1u) * kBlock) : kBlock;
            if (j >= used && xb != 0u) err |= kTail;
        }
    }
    for (u32 z = 0u; z < sh.U; ++z) {
        u32 rows[kMaxC]{};
        u32 C = 0u;
        for (u32 s = 0u; s < sh.S; ++s)
            if (p.slot[s].active && p.slot[s].route_z == z) rows[C++] = s;
        const u32 record = (C == 0u) ? kNoRecord : p.slot[rows[0]].record;
        for (u32 g = 0u; g < sh.G; ++g) {
            const u32 used =
                (g == sh.G - 1u) ? (sh.K_live - (sh.G - 1u) * kBlock) : kBlock;
            const u32 valid = (used == kBlock) ? 0xFFFFFFFFu : ((1u << used) - 1u);
            const u32 aw = active[size_t(z) * sh.G + g];
            const u32 fw = force[size_t(z) * sh.G + g];
            const u32 uw = uni[size_t(z) * sh.G + g];
            if ((aw & ~valid) != 0u || (fw & ~valid) != 0u || (uw & ~valid) != 0u)
                err |= kTail;
            const u32 want_f =
                (C == 0u) ? 0u : (force_static[size_t(record) * sh.G + g] & valid);
            if (fw != want_f) err |= kData;
            if (uw != (aw | fw)) err |= kData;
            u32 want_a = 0u;
            for (u32 ri = 0u; ri < C; ++ri) {
                const u32 s = rows[ri];
                for (u32 j = 0u; j < used; ++j) {
                    const u32 xb = f32_bits(act[size_t(s) * sh.Nw1 +
                                               size_t(g) * kBlock + j]);
                    if ((xb & 0x7FFFFFFFu) != 0u) want_a |= (1u << j);
                }
            }
            if (aw != want_a) err |= kData;
        }
    }
    return err;
}

inline u32 validate_bridge(const Shape& sh, const Plan& p, const Bufs& b,
                           bool require_whole = true, bool verify_data = false) {
    if (verify_data) return verify_bridge_outputs(sh, p, b, require_whole);
    const u32 err = validate_setup(sh, p, b, require_whole);
    if (err) return err;
    return validate_producer_metadata(sh, p, b);
}

// ---------------------------------------------------------------------------
// Two-slot ring state machine (cache lifetime / cancel / error validation).
// w1_* names are retained: the W1/producer stage owns the slot until W2 is
// queued; w1_err carries the producer/W1 status word.
// ---------------------------------------------------------------------------
enum SlotState : u8 { kFree = 0, kOpen = 1, kW1Q = 2, kBothQ = 3 };
struct RingEpoch {
    u32 epoch = 0u;
    u8 state = kFree;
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
    u32 epoch = 0u;
    bool cancelled = false;
    bool y_ready = false;
    u32 w1_err = 0u;
    u32 w2_err = 0u;
    u32 stream_err = 0u;
    u32 launch_err = 0u;
    u32 status = kOk;
};

inline u32 ring_begin(Ring& r, u32 slot, u32& epoch_out) {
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
inline u32 ring_mark_w1(Ring& r, u32 slot, u32 launch_err) {
    RingEpoch& e = r.s[slot];
    if (e.state != kOpen || e.cancelled) return kState;
    e.w1_launched = true;
    e.w1_ok = (launch_err == 0u);
    e.state = kW1Q;
    return e.w1_ok ? kOk : kLaunch;
}
inline u32 ring_mark_w2(Ring& r, u32 slot, u32 launch_err) {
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
inline u32 ring_cancel(Ring& r, u32 slot) {
    RingEpoch& e = r.s[slot];
    if (e.state == kFree) return kState;
    if (e.state == kOpen) {
        e.cancelled = true;
        e.state = kFree;
        return kOk;
    }
    e.cancelled = true;
    return kCancel;
}
inline u32 ring_drain(Ring& r, u32 slot, u32 stream_err, u32 w1_err, u32 w2_err,
                      DrainResult& out) {
    RingEpoch& e = r.s[slot];
    out = DrainResult{};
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
    if (ok) {
        out.status = kOk;
    } else if (e.cancelled) {
        out.status = kCancel;
    } else if (out.launch_err) {
        out.status = kLaunch;
    } else {
        out.status = out.w1_err ? ((out.w1_err << 8u) | 1u)
                                : (out.w2_err
                                       ? ((out.w2_err << 8u) | 2u)
                                       : (stream_err ? ((stream_err << 8u) | 3u)
                                                     : kState));
    }
    e.state = kFree;
    e.cancelled = false;
    e.w1_launched = e.w2_launched = false;
    e.w1_ok = e.w2_ok = false;
    e.w2_attempted = false;
    return out.status;
}

}  // namespace d169
