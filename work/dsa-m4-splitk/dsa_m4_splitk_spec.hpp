#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#ifdef __HIPCC__
#define DSA_HD __host__ __device__
#else
#define DSA_HD
#endif

namespace dsa {
inline constexpr int H = 32, D = 256, M = 4, K = 2048;
inline constexpr int N = M * H;
inline constexpr float neg_inf = -std::numeric_limits<float>::infinity();
DSA_HD inline uint32_t bits(float x) { return __builtin_bit_cast(uint32_t, x); }
DSA_HD inline float as_float(uint32_t u) { return __builtin_bit_cast(float, u); }

DSA_HD inline float half(uint16_t x) {
    const unsigned e = (x >> 10) & 31u;
    const unsigned m = x & 1023u;
    const unsigned normal = ((e + 112u) << 23) | (m << 13);
    const unsigned sub = bits(float(m) * 0x1p-24f);
    const unsigned special = 0x7f800000u | (m << 13) | (unsigned(m != 0u) << 22);
    const unsigned v = (e == 31u) ? special : ((e == 0u) ? sub : normal);
    return as_float(v | (unsigned(x & 32768u) << 16));
}
DSA_HD inline float e4m3(uint8_t x) {
    const unsigned e = (x >> 3) & 15u;
    const unsigned m = x & 7u;
    const unsigned normal = ((e + 120u) << 23) | (m << 20);
    const unsigned sub = bits(float(m) * 0x1p-9f);
    const unsigned emask = -(unsigned)(e != 0u);
    unsigned v = (normal & emask) | (sub & ~emask);
    const unsigned nanmask = -(unsigned)((x & 127u) == 127u);
    v = (0x7fc00000u & nanmask) | (v & ~nanmask);
    return as_float(v | (unsigned(x & 128u) << 24));
}
// IEEE primitives. Strict FP flags (-ffp-contract=off -fno-fast-math) are
// mandatory so plain +/* and __builtin_fmaf round identically on host and GPU
// (gfx1151 v_add_f32 / v_mul_f32 / v_fma_f32 use the same IEEE rounding).
DSA_HD inline float mac(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
DSA_HD inline float add(float x, float y) { return x + y; }
DSA_HD inline float mul(float x, float y) { return x * y; }
DSA_HD inline bool finite_bits(float x) { return (bits(x) & 0x7f800000u) != 0x7f800000u; }

// Legacy glibc 2.44 __expf_fma transcription. Kept verbatim so the legacy
// M1/M4/CP3 reference pins stay byte-identical to the LA-DEC4 build.
using Wide = unsigned __int128;
DSA_HD inline uint64_t rounded(uint64_t x, int shift, uint64_t base = 0) {
    uint64_t q = x >> shift;
    uint64_t rem = x - (q << shift);
    uint64_t mid = 1ull << (shift-1);
    return q + (rem > mid || (rem == mid && ((base ^ q) & 1)));
}
DSA_HD inline uint64_t product_round(Wide x, int shift, uint64_t base = 0) {
    uint64_t high = uint64_t(x >> 48) | ((uint64_t(x) << 16) != 0);
    return rounded(high, shift-48, base);
}
DSA_HD inline float device_exp(float x) {
    if (x != x) return x;
    if (x >= -0x1p-25f) return 1;
    if (x <= -104) return 0;
    static constexpr uint64_t table[] = {
        0x10000000000000, 0x1059b0d3158574, 0x10b5586cf9890f, 0x111301d0125b51,
        0x1172b83c7d517b, 0x11d4873168b9aa, 0x12387a6e756238, 0x129e9df51fdee1,
        0x1306fe0a31b715, 0x1371a7373aa9cb, 0x13dea64c123422, 0x144e086061892d,
        0x14bfdad5362a27, 0x15342b569d4f82, 0x15ab07dd485429, 0x16247eb03a5585,
        0x16a09e667f3bcd, 0x171f75e8ec5f74, 0x17a11473eb0187, 0x182589994cce13,
        0x18ace5422aa0db, 0x193737b0cdc5e5, 0x19c49182a3f090, 0x1a5503b23e255d,
        0x1ae89f995ad3ad, 0x1b7f76f2fb5e47, 0x1c199bdd85529c, 0x1cb720dcef9069,
        0x1d5818dcfba487, 0x1dfc97337b9b5f, 0x1ea4afa2a490da, 0x1f50765b6e4540
    };
    int frac = 197 - int((bits(x) >> 23) & 255);
    Wide a = Wide((bits(x) & 0x7fffff) | 0x800000) * 0x171547652b82feull;
    int n = int(product_round(a, frac));
    Wide b = Wide(uint64_t(n) << (frac-64)) << 64;
    bool minus = a > b;
    Wide diff = minus ? a-b : b-a;
    uint64_t hi = uint64_t(diff >> 64);
    int cut = hi ? 75 - __builtin_clzll(hi) : 11 - __builtin_clzll(uint64_t(diff));
    uint64_t r = cut > 0 ? rounded(uint64_t(diff), cut) + (hi << (64-cut))
                         : uint64_t(diff) << -cut;
    int q = frac - cut;
    uint64_t c1 = 0x1ebfce50fac4f3ull;
    uint64_t delta = product_round(Wide(0x1c6af84b912394ull)*r, q+7, c1);
    uint64_t z = minus ? c1-delta : c1+delta;
    int yf = 52 + int(minus);
    uint64_t t = product_round(Wide(0x162e42ff0c52d6ull)*r, 58+q-yf);
    uint64_t y = minus ? (1ull<<yf)-t : (1ull<<yf)+t;
    Wide square = Wide(r)*r;
    int shift = 52 + int(square >> 105);
    uint64_t rr = product_round(square, shift);
    int tail = 65 + 2*q - shift - yf;
    if (tail < 112) y += product_round(Wide(z)*rr, tail, y);
    Wide prod = Wide(y)*table[(-n)&31];
    int norm = 51 + int(prod >> 104 != 0) + int(prod >> 105 != 0);
    uint64_t sig = product_round(prod, norm);
    int exponent = 127 - ((n+31)/32) + norm - yf;
    int drop = 29 + (exponent < 1 ? 1-exponent : 0);
    uint32_t mag = uint32_t(rounded(sig, drop));
    return as_float(mag + (exponent > 1 ? unsigned(exponent-1) << 23 : 0));
}
DSA_HD inline float weight(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return device_exp(x);
#else
    return ::expf(x);
#endif
}

struct F16 {
    static constexpr int blocks = 0;
    static constexpr int block_elems = 0;
    uint16_t data[2*D];
    DSA_HD float get(int i) const { return half(data[i]); }
};
template<int Block>
struct FP8 {
    static_assert(Block > 0 && D % Block == 0);
    static constexpr int blocks = 2*D/Block;
    static constexpr int block_elems = Block;
    uint8_t data[2*D];
    float scale[blocks];
    DSA_HD float get(int i) const { return get(i, scale); }
    DSA_HD float get(int i, const float* scales) const {
        float s = scales[i/Block];
        return s > 0 && bits(s) < 0x7f800000u ? e4m3(data[i])*s : as_float(0x7fc00000);
    }
};
static_assert(sizeof(F16)==1024 && sizeof(FP8<D>)==520 && sizeof(FP8<128>)==528);

enum Error : unsigned { ok = 0, empty = 1, invalid = 2, nonfinite = 4 };
struct Entry { int pos; unsigned mask; };
using Lists = std::array<std::vector<int>, M>;
using Plan = std::vector<Entry>;

// One contiguous sequence. The caller has already excluded foreign slots.
// Canonicalize selected sets in cell order, rejecting duplicate membership.
inline unsigned make_union(const Lists& lists, int p0, int rows, Plan& plan) {
    plan.clear();
    if (rows < M || p0 < 0 || p0 > rows-M) return invalid;
    Plan items;
    for (int t=0; t<M; ++t) {
        if (lists[t].size() > K) return invalid;
        auto start = items.size();
        for (int p : lists[t]) {
            if (p == -1) continue;
            if (p < 0 || p >= rows) return invalid;
            if (p <= p0+t) items.push_back({p,1u<<t});
        }
        if (items.size() == start) return empty;
    }
    std::sort(items.begin(),items.end(),[](Entry a, Entry b){ return a.pos < b.pos; });
    for (auto e : items) {
        if (plan.empty() || plan.back().pos != e.pos) plan.push_back(e);
        else {
            if (plan.back().mask & e.mask) { plan.clear(); return invalid; }
            plan.back().mask |= e.mask;
        }
    }
    return ok;
}

struct Stats { float max, sum; };
struct State { Stats s{neg_inf,0}; float out[D]{}; };
static_assert(sizeof(State)==(D+2)*sizeof(float));
struct Factors { float old, next; };
DSA_HD inline Factors step(Stats& s, float score) {
    if ((bits(score)&0x7fffffffu) >= 0x7f800000u) {
        s.sum=as_float(0x7fc00000);
        return {1,0};
    }
    bool larger = score > s.max;
    float next_max = larger ? score : s.max;
    float factor = weight(add(larger ? s.max : score, -next_max));
    Factors f = larger ? Factors{factor,1} : Factors{1,factor};
    s.max = next_max;
    s.sum = mac(s.sum, f.old, f.next);
    return f;
}
DSA_HD inline float combine(float a, float b, Factors f) {
    return mac(b, f.next, a*f.old);
}
DSA_HD inline Factors join(Stats& a, Stats b) {
    if (!b.sum) return {1,0};
    if (!a.sum) { a=b; return {0,1}; }
    bool larger = b.max > a.max;
    float factor = weight(larger ? add(a.max,-b.max) : add(b.max,-a.max));
    Factors f = larger ? Factors{factor,1} : Factors{1,factor};
    if (larger) a.max = b.max;
    a.sum = combine(a.sum,b.sum,f);
    return f;
}
inline State cp3_merge_serial(const State& r0, const State& r1, const State& r2) {
    State a = r0;
    for (const State* b : {&r1,&r2}) {
        if (!b->s.sum) continue;
        if (!a.s.sum) { a=*b; continue; }
        Factors f = join(a.s,b->s);
        for (int d=0; d<D; ++d) a.out[d] = combine(a.out[d],b->out[d],f);
    }
    return a;
}
inline unsigned normalize(const State& a, float* out) {
    if (!a.s.sum) return out ? empty : ok;
    if (!std::isfinite(a.s.max) || !std::isfinite(a.s.sum)) return nonfinite;
    float inv = 1/a.s.sum;
    for (int d=0; d<D; ++d) {
        if (!std::isfinite(a.out[d])) return nonfinite;
        if (out) out[d] = a.out[d]*inv;
    }
    return ok;
}
inline void attend(const float* q, const float* row, State* states) {
    for (int h=0; h<H; ++h) {
        float dot = 0;
        for (int d=0; d<D; ++d) dot = mac(q[h*D+d],row[d],dot);
        State& a = states[h];
        Factors f = step(a.s,add(dot*0x1p-4f,0));
        for (int d=0; d<D; ++d) a.out[d]=combine(a.out[d],row[D+d],f);
    }
}
template<class Row>
inline unsigned dsa_m1_ref(const float* q, const std::vector<Row>& kv, std::span<const int> list,
                           int query, State* states, float* out) {
    std::fill_n(states,H,State{});
    if (list.size()>K || query<0 || size_t(query)>=kv.size()) return invalid;
    std::vector<int> ids(list.begin(),list.end());
    std::sort(ids.begin(),ids.end());
    int prev = -1;
    for (int p : ids) {
        if (p == -1) continue;
        if (p<0 || size_t(p)>=kv.size() || p==prev) return invalid;
        prev=p;
        if (p>query) continue;
        float row[2*D];
        for (int d=0; d<2*D; ++d) row[d] = kv[p].get(d);
        attend(q,row,states);
    }
    unsigned err = ok;
    for (int h=0; h<H; ++h) err |= normalize(states[h],out ? out+h*D : nullptr);
    return err;
}
template<class Row>
inline unsigned dsa_m4_fused_emu(const float* q, const std::vector<Row>& kv,
                                 std::span<const Entry> plan, int p0, State* states, float* out) {
    std::fill_n(states,M*H,State{});
    if (p0<0 || size_t(p0)+M>kv.size() || plan.size()>M*K) return invalid;
    int prev = -1, count[M]{};
    for (auto [p,mask] : plan) {
        if (p<=prev || size_t(p)>=kv.size() || !mask || mask>15) return invalid;
        prev=p;
        float row[2*D];
        for (int d=0; d<2*D; ++d) row[d]=kv[p].get(d);
        for (int t=0; t<M; ++t) if (mask & (1u<<t)) {
            if (p>p0+t || ++count[t]>K) return invalid;
            attend(q+t*H*D,row,states+t*H);
        }
    }
    unsigned err = ok;
    for (int i=0; i<M*H; ++i) err |= normalize(states[i],out ? out+i*D : nullptr);
    return err;
}

// Deterministic synthetic cases shared by the host suite and GPU benchmark.
// Shared prefix, then a round-robin tail. U=2970 needs two extra duplicate picks.
inline Lists overlap_lists(int u) {
    if (u<K || u>M*K) return {};
    int shared = (M*K-u)/(M-1);
    int next = 0;
    Lists lists;
    for (auto& l : lists) for (int i=0; i<shared; ++i) l.push_back(i);
    for (int j=shared; j<K; ++j)
        for (auto& l : lists) l.push_back(next++ % (u-shared) + shared);
    return lists;
}
template<class Row>
inline void fixture(std::vector<float>& q, std::vector<Row>& kv) {
    uint32_t seed=173;
    auto rand32 = [&] { return seed = seed*1664525u + 1013904223u; };
    for (float& x : q) x = float(int(rand32()>>16)-32768)*0x1p-15f;
    for (auto& r : kv) {
        if constexpr (std::is_same_v<Row,F16>) {
            for (auto& x : r.data) x = (rand32()>>16 & 0x87ff) | 0x3800;
        } else {
            for (auto& x : r.data) x = (rand32()>>24 & 0x9f) | 0x20;
            for (auto& s : r.scale) s = float((rand32()>>28)+8)*0x1p-5f;
        }
    }
}
inline uint64_t fnv64(const void* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    auto p = static_cast<const unsigned char*>(data);
    for (size_t i=0; i<n; ++i) h = (h ^ p[i])*1099511628211ull;
    return h;
}

// ---------------------------------------------------------------------------
// Split-K contract. Every FP32 op below is an explicit IEEE primitive so the
// host emulator and gfx1151 kernels round identically.
// ---------------------------------------------------------------------------

// 1-ulp deterministic exp for nonpositive softmax differences. Range reduction
// uses a 12-zero-bit Cody-Waite ln2 split; |f| <= ln2/2 and a degree-7 Taylor
// Horner gives <=1 ulp over the entire (-104, 0) domain, including subnormals.
DSA_HD inline float splitk_exp(float x) {
    // Domain is x <= 0 (softmax differences); +0/-0 and positive x return 1,
    // matching the previous glibc-exact exp for exp(x>=-2^-25) == 1.  NaN
    // propagates and x <= -104 (including -inf) underflows to 0.  Passing
    // (-2^-25, 0) through the polynomial is bit-identical to returning 1 there.
    if (!(x < 0.0f)) return (x != x) ? x : 1.0f;
    if (x <= -104.0f) return 0.0f;
    const float LOG2E  = as_float(0x3fb8aa3bu);
    const float LN2_HI = as_float(0x3f317000u);
    const float LN2_LO = as_float(0x3805fdf4u);
    const float c7     = as_float(0x39500d01u);
    const float c6     = as_float(0x3ab60b61u);
    const float c5     = as_float(0x3c088889u);
    const float c4     = as_float(0x3d2aaaabu);
    const float c3     = as_float(0x3e2aaaabu);
    const float c2     = as_float(0x3f000000u);
    const float c1     = as_float(0x3f800000u);
    float t = mul(x, LOG2E);
    int n = int(add(t, -0.5f));
    float nf = float(n);
    float f = mac(-nf, LN2_HI, x);
    f = mac(-nf, LN2_LO, f);
    float p = c7;
    p = mac(p, f, c6);
    p = mac(p, f, c5);
    p = mac(p, f, c4);
    p = mac(p, f, c3);
    p = mac(p, f, c2);
    p = mac(p, f, c1);
    p = mac(p, f, 1.0f);
    int n1 = n > -64 ? n : -64;
    int n2 = n - n1;
    float s1 = as_float(uint32_t(n1 + 127) << 23);
    float s2 = as_float(uint32_t(n2 + 127) << 23);
    return mul(mul(p, s1), s2);
}
DSA_HD inline float splitk_weight(float x) { return splitk_exp(x); }
DSA_HD inline Factors splitk_step(Stats& s, float score) {
    if ((bits(score)&0x7fffffffu) >= 0x7f800000u) {
        s.sum = as_float(0x7fc00000u);
        return {1.0f, 0.0f};
    }
    bool larger = score > s.max;
    float next_max = larger ? score : s.max;
    float factor = splitk_weight(add(larger ? s.max : score, -next_max));
    Factors f = larger ? Factors{factor, 1.0f} : Factors{1.0f, factor};
    s.max = next_max;
    s.sum = mac(s.sum, f.old, f.next);
    return f;
}
DSA_HD inline float splitk_combine(float acc, float v, Factors f) {
    return mac(v, f.next, mul(acc, f.old));
}
DSA_HD inline Factors splitk_join(Stats& a, Stats b) {
    if (!b.sum) return {1.0f, 0.0f};
    if (!a.sum) { a = b; return {0.0f, 1.0f}; }
    bool larger = b.max > a.max;
    float factor = splitk_weight(larger ? add(a.max,-b.max) : add(b.max,-a.max));
    Factors f = larger ? Factors{factor,1.0f} : Factors{1.0f,factor};
    if (larger) a.max = b.max;
    a.sum = splitk_combine(a.sum, b.sum, f);
    return f;
}

// Exact 16-lane partial + DPP tree used by the kernel: lane j owns dims
// 64*c + 4*j + r (c=0..3, r=0..3); reduction is ror8, xor1, xor2, ror4.
// Every lane of a 16-lane row must end with identical bits (the kernel relies
// on this to keep stats per head identical across lanes).
inline void splitk_dot_lanes(const float* q, const float* k, float lanes[16]) {
    float p[16];
    for (int j=0; j<16; ++j) {
        float a[4];
        for (int c=0; c<4; ++c) {
            int d0 = 64*c + 4*j;
            a[c] = mac(q[d0],   k[d0],   0.0f);
            a[c] = mac(q[d0+1], k[d0+1], a[c]);
            a[c] = mac(q[d0+2], k[d0+2], a[c]);
            a[c] = mac(q[d0+3], k[d0+3], a[c]);
        }
        float s0 = add(a[0], a[1]);
        float s1 = add(a[2], a[3]);
        p[j] = add(s0, s1);
    }
    float t1[16], t2[16], t3[16], t4[16];
    for (int n=0; n<16; ++n) t1[n] = add(p[(n-8)&15], p[n]);
    for (int n=0; n<16; ++n) t2[n] = add(t1[n^1], t1[n]);
    for (int n=0; n<16; ++n) t3[n] = add(t2[n^2], t2[n]);
    for (int n=0; n<16; ++n) t4[n] = add(t3[(n-4)&15], t3[n]);
    for (int n=0; n<16; ++n) lanes[n] = t4[n];
}
inline float splitk_dot(const float* q, const float* k) {
    float lanes[16];
    splitk_dot_lanes(q, k, lanes);
    return lanes[0];
}

inline bool splitk_bounds_valid(const int* bounds, int S, int n) {
    if (!bounds || S < 1 || bounds[0] != 0 || bounds[S] != n) return false;
    for (int s=0; s<S; ++s)
        if (bounds[s] < 0 || bounds[s+1] < bounds[s] || bounds[s+1] > n) return false;
    return true;
}
inline bool splitk_entry_valid(const Plan& plan, int k, int rows, int p0) {
    Entry e = plan[k];
    unsigned m = e.mask;
    if (e.pos < 0 || e.pos >= rows || m == 0 || m >= (1u << M)) return false;
    if (k > 0 && e.pos <= plan[k-1].pos) return false;
    int low = __builtin_ctz(m);
    return e.pos <= p0 + low;
}
inline bool splitk_plan_valid(const Plan& plan, int rows, int p0) {
    if (rows < M || p0 < 0 || p0 > rows - M || plan.size() > size_t(M*K)) return false;
    for (int k=0; k<int(plan.size()); ++k)
        if (!splitk_entry_valid(plan, k, rows, p0)) return false;
    return true;
}
// Balanced contiguous split boundaries. A row with mask popcount p costs
// roughly a fixed loader/mask-check part plus p token updates; weighting by
// 2*p + 1 (p + 0.5) equalizes the estimated CTA cost to <=2% across splits
// for dense (U=2048), mixed (U=2970/5120) and sparse (U=8192) unions.
// Duplicate boundaries are legal and represent empty splits.
inline bool split_bounds(const Plan& plan, int S, std::vector<int>& bounds) {
    bounds.clear();
    if (S < 1) return false;
    const int n = int(plan.size());
    bounds.assign(S + 1, 0);
    bounds[S] = n;
    auto weight = [](const Entry& e) -> long long {
        return 2ll * __builtin_popcount(e.mask) + 1;
    };
    long long total = 0;
    for (const Entry& e : plan) total += weight(e);
    long long cum = 0;
    int k = 0;
    for (int s=1; s<S; ++s) {
        long long target = total * s / S;
        while (k < n && cum < target) { cum += weight(plan[k]); ++k; }
        bounds[s] = k;
    }
    return true;
}

template<class Row>
inline float row_elem(const Row& row, int i) {
    if constexpr (Row::blocks == 0) {
        return half(row.data[i]);
    } else {
        float s = row.scale[i / Row::block_elems];
        return (s > 0.0f && bits(s) < 0x7f800000u)
             ? mul(e4m3(row.data[i]), s) : as_float(0x7fc00000u);
    }
}

template<class Row>
inline void decode_splitk_row(const Row& row, float* kf, float* vf) {
    for (int i=0; i<2*D; ++i) {
        float v = row_elem(row, i);
        if (i < D) kf[i] = v; else vf[i-D] = v;
    }
}

// Emulates one Split-K attention launch: S independent partitions of the plan
// slice, each producing per-(token,head) unnormalized State. Empty partitions
// are valid and emit {neg_inf, 0, 0...}. Errors: invalid, nonfinite.
template<class Row>
inline unsigned splitk_attn_emu(const float* q, const std::vector<Row>& kv,
        const Plan& plan, int p0, int S, const int* bounds,
        State* split_states, int* split_counts) {
    const int rows = int(kv.size());
    const int n = int(plan.size());
    if (S < 1 || !splitk_plan_valid(plan, rows, p0)) return invalid;
    if (!splitk_bounds_valid(bounds, S, n)) return invalid;
    std::fill_n(split_states, size_t(S)*N, State{});
    std::fill_n(split_counts, size_t(M)*S, 0);
    for (int s=0; s<S; ++s) {
        for (int k=bounds[s]; k<bounds[s+1]; ++k) {
            const Entry e = plan[k];
            float kf[D], vf[D];
            decode_splitk_row(kv[e.pos], kf, vf);
            for (int t=0; t<M; ++t) if (e.mask & (1u<<t)) {
                split_counts[t*S + s] += 1;
                for (int h=0; h<H; ++h) {
                    const float* qh = q + (t*H + h)*D;
                    float dot = splitk_dot(qh, kf);
                    float score = add(mul(dot, 0x1p-4f), 0.0f);
                    State& st = split_states[s*N + t*H + h];
                    Factors f = splitk_step(st.s, score);
                    for (int d=0; d<D; ++d)
                        st.out[d] = splitk_combine(st.out[d], vf[d], f);
                }
            }
        }
    }
    unsigned err = ok;
    for (size_t i=0; i<size_t(S)*N; ++i) {
        const State& st = split_states[i];
        if (st.s.sum != 0.0f && (!finite_bits(st.s.max) || !finite_bits(st.s.sum)))
            err |= nonfinite;
        for (int d=0; d<D; ++d)
            if (!finite_bits(st.out[d])) err |= nonfinite;
    }
    return err;
}

// Emulates one merge launch: deterministic left fold ((P0 merge P1) ...).
// split_counts may be null to skip the per-token K limit (CP3 / regroup use).
inline unsigned splitk_merge_emu(const State* states, int S, const int* split_counts,
                                 State* merged, float* out) {
    if (S < 1) return invalid;
    if (split_counts) {
        for (int t=0; t<M; ++t) {
            int total = 0;
            for (int s=0; s<S; ++s) {
                int c = split_counts[t*S + s];
                if (c < 0 || c > K) return invalid;
                total += c;
                if (total > K) return invalid;
            }
        }
    }
    unsigned err = ok;
    float acc[D];
    for (int i=0; i<N; ++i) {
        Stats s{neg_inf, 0.0f};
        for (int d=0; d<D; ++d) acc[d] = 0.0f;
        bool bad = false;
        for (int r=0; r<S; ++r) {
            const State& b = states[r*N + i];
            if (b.s.sum == 0.0f && b.s.max == neg_inf) continue;
            if (!(b.s.sum > 0.0f) || !finite_bits(b.s.max) || !finite_bits(b.s.sum)) {
                err |= invalid;
                bad = true;
                break;
            }
            bool first = !s.sum;
            Factors f = splitk_join(s, b.s);
            if (first) {
                for (int d=0; d<D; ++d) acc[d] = b.out[d];
            } else {
                for (int d=0; d<D; ++d) acc[d] = splitk_combine(acc[d], b.out[d], f);
            }
        }
        if (bad) continue;
        if (!s.sum) { err |= empty; continue; }
        merged[i].s = s;
        float inv = 1.0f / s.sum;
        for (int d=0; d<D; ++d) {
            merged[i].out[d] = acc[d];
            if (out) out[i*D + d] = mul(acc[d], inv);
            if (!finite_bits(acc[d]) || !finite_bits(s.sum)) err |= nonfinite;
        }
    }
    return err;
}

inline unsigned cp3_merge_emu(const State* ranks, State* merged, float* out) {
    return splitk_merge_emu(ranks, 3, nullptr, merged, out);
}

template<class Row>
inline unsigned dsa_m4_splitk_emu(const float* q, const std::vector<Row>& kv,
        const Plan& plan, int p0, int S, const int* bounds,
        State* split_states, int* split_counts, State* merged, float* out) {
    unsigned aerr = splitk_attn_emu<Row>(q, kv, plan, p0, S, bounds,
                                         split_states, split_counts);
    if (aerr & invalid) return aerr;
    unsigned merr = splitk_merge_emu(split_states, S, split_counts, merged, out);
    return aerr | merr;
}

// Uninterrupted FP32 reference: serial left-to-right dot per head, one pass
// over the full selected list, same splitk exp/step/combine.
template<class Row>
inline unsigned splitk_ref_fp32(const float* q, const std::vector<Row>& kv,
                                const Plan& plan, int p0, float* out) {
    const int rows = int(kv.size());
    if (!splitk_plan_valid(plan, rows, p0)) return invalid;
    std::vector<State> states(N);
    int count[M]{};
    for (const Entry& e : plan) {
        float kf[D], vf[D];
        decode_splitk_row(kv[e.pos], kf, vf);
        for (int t=0; t<M; ++t) if (e.mask & (1u<<t)) {
            if (++count[t] > K) return invalid;
            for (int h=0; h<H; ++h) {
                const float* qh = q + (t*H + h)*D;
                float dot = 0.0f;
                for (int d=0; d<D; ++d) dot = mac(qh[d], kf[d], dot);
                float score = add(mul(dot, 0x1p-4f), 0.0f);
                State& st = states[t*H + h];
                Factors f = splitk_step(st.s, score);
                for (int d=0; d<D; ++d)
                    st.out[d] = splitk_combine(st.out[d], vf[d], f);
            }
        }
    }
    unsigned err = ok;
    for (int i=0; i<N; ++i) {
        const State& st = states[i];
        if (!st.s.sum) { err |= empty; continue; }
        if (!finite_bits(st.s.max) || !finite_bits(st.s.sum)) { err |= nonfinite; continue; }
        float inv = 1.0f / st.s.sum;
        for (int d=0; d<D; ++d) {
            if (!finite_bits(st.out[d])) { err |= nonfinite; continue; }
            if (out) out[i*D + d] = mul(st.out[d], inv);
        }
    }
    return err;
}

// Uninterrupted FP64 reference over the same decoded float inputs.
template<class Row>
inline unsigned splitk_ref_fp64(const float* q, const std::vector<Row>& kv,
                                const Plan& plan, int p0, double* out) {
    const int rows = int(kv.size());
    if (!splitk_plan_valid(plan, rows, p0)) return invalid;
    std::vector<double> mx(N, -INFINITY), sm(N, 0.0), acc(size_t(N)*D, 0.0);
    int count[M]{};
    float kf[D], vf[D];
    for (const Entry& e : plan) {
        decode_splitk_row(kv[e.pos], kf, vf);
        for (int t=0; t<M; ++t) if (e.mask & (1u<<t)) {
            if (++count[t] > K) return invalid;
            for (int h=0; h<H; ++h) {
                const int idx = t*H + h;
                const float* qh = q + idx*D;
                double dot = 0.0;
                for (int d=0; d<D; ++d) dot += double(qh[d]) * double(kf[d]);
                double score = dot * 0.0625;
                if (!std::isfinite(score)) return nonfinite;
                double old_max = mx[idx];
                if (score > old_max) {
                    double scale = (old_max == -INFINITY) ? 0.0 : std::exp(old_max - score);
                    for (int d=0; d<D; ++d) acc[size_t(idx)*D + d] *= scale;
                    sm[idx] = sm[idx] * scale + 1.0;
                    mx[idx] = score;
                    for (int d=0; d<D; ++d)
                        acc[size_t(idx)*D + d] += double(vf[d]);
                } else {
                    double w = std::exp(score - old_max);
                    sm[idx] += w;
                    for (int d=0; d<D; ++d)
                        acc[size_t(idx)*D + d] += w * double(vf[d]);
                }
            }
        }
    }
    unsigned err = ok;
    for (int i=0; i<N; ++i) {
        if (sm[i] == 0.0) { err |= empty; continue; }
        if (!std::isfinite(mx[i]) || !std::isfinite(sm[i])) { err |= nonfinite; continue; }
        for (int d=0; d<D; ++d) {
            double v = acc[size_t(i)*D + d] / sm[i];
            if (!std::isfinite(v)) { err |= nonfinite; continue; }
            if (out) out[size_t(i)*D + d] = v;
        }
    }
    return err;
}

// FNV-1a 64 pins for the default 40-CU configuration (S=20, 2 head groups x 20
// splits = 40 CTAs of 32 wave32). dsa_m4_splitk_bench.hip re-checks these
// byte-exact against the gfx1151 kernels on real silicon.
struct SplitKPin {
    const char* format;
    int u;
    uint64_t states;
    uint64_t merged;
    uint64_t out;
    uint64_t counts;
};
inline constexpr SplitKPin kSplitKPins[] = {
    {"F16",      2048, 0xba661a9202da3442ull, 0xb5f95bf4f611e80bull, 0x5ebdca5a54af8a04ull, 0xaecd0dd8f74f0b25ull},
    {"F16",      2970, 0x367c0871468f7137ull, 0xed24fd8d34c55f98ull, 0xd95b09f8b089f68cull, 0x0ff45aabf615e815ull},
    {"F16",      5120, 0x8a7785804674252dull, 0x38a60827fa7b81d5ull, 0x7eff3766f4404c31ull, 0xcfea455f17ca63e5ull},
    {"F16",      8192, 0xe1f556c5ee7bc3d8ull, 0x5192bd15531667d1ull, 0x6d9fb7ecab22b49eull, 0x14a221c8b4371165ull},
    {"FP8-row",  2048, 0xb4bb503cbf4317ecull, 0xc1b3c1ffdf197341ull, 0x4376e17189707ec7ull, 0xaecd0dd8f74f0b25ull},
    {"FP8-row",  2970, 0x681017da085affe8ull, 0xe178dba38debeca8ull, 0x366df4226f9e2e46ull, 0x0ff45aabf615e815ull},
    {"FP8-row",  5120, 0xcec501c6f4ed2fbdull, 0x6891a6ea6091acaaull, 0x5dc025f98b0d7a4full, 0xcfea455f17ca63e5ull},
    {"FP8-row",  8192, 0x9558ba1475ba20c3ull, 0x957ffb582bf20620ull, 0x780d3eea0912cdb1ull, 0x14a221c8b4371165ull},
    {"FP8-block",2048, 0x83e945181efb9337ull, 0xe2f8139610f9e46bull, 0x5561b245dec24300ull, 0xaecd0dd8f74f0b25ull},
};
inline const SplitKPin* splitk_pin(const char* format, int u) {
    for (const SplitKPin& p : kSplitKPins)
        if (p.u == u && std::strcmp(p.format, format) == 0) return &p;
    return nullptr;
}

} // namespace dsa
#undef DSA_HD
