// Z01: production-like native Mistral clamped-ReLU^2 W2 tile compaction primitive.
// CPU differential against the reference-v8 reductions. No weights, no engine edits.
// Provenance for every constant is cited inline to reference-v8/kernels or cycle/public.
//
// Build: g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2_tile_compact w2_tile_compact.cpp
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <climits>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

// ---------------------------------------------------------------- FP modes
inline u32 fbits(float x) { u32 u; std::memcpy(&u, &x, 4); return u; }
inline float bitsf(u32 u) { float x; std::memcpy(&x, &u, 4); return x; }
inline bool issub_bits(u32 u) { return (u & 0x7f800000u) == 0u && (u & 0x007fffffu) != 0u; }
inline float flush_denorm(float x) {
    u32 u = fbits(x);
    return issub_bits(u) ? bitsf(u & 0x80000000u) : x;
}
// RDNA3.5 MODE.FP_DENORM: 0 flush in+out, 1 allow in/flush out, 2 flush in/allow out, 3 allow both.
struct Mode { bool daz, ftz; const char *name; };
const Mode kModes[4] = {{true, true, "mode0_flush_in_out"},
                        {false, true, "mode1_allow_in_flush_out"},
                        {true, false, "mode2_flush_in_allow_out"},
                        {false, false, "mode3_allow_in_out"}};
inline float fin(float x, const Mode &m) { return m.daz ? flush_denorm(x) : x; }
inline float fout(float x, const Mode &m) { return m.ftz ? flush_denorm(x) : x; }
inline float add_m(float a, float b, const Mode &m) { return fout(fin(a, m) + fin(b, m), m); }
inline float mul_m(float a, float b, const Mode &m) { return fout(fin(a, m) * fin(b, m), m); }
inline float fma_m(float a, float b, float c, const Mode &m) {
    return fout(std::fmaf(fin(a, m), fin(b, m), fin(c, m)), m);
}

// V_DOT2_F32_F16 rounding is not verified here, so three readings are modelled.
// The skip invariant must hold under all three (skipped products are exactly +-0).
enum class Dot2 { AccFirst, ProductsFirst, SingleRounding };
const char *dot2_name(Dot2 d) {
    return d == Dot2::AccFirst ? "acc_first" : d == Dot2::ProductsFirst ? "prod_first" : "single";
}
// Exact three-term sum rounded once. Falls back to AccFirst when the exponent span is too wide
// for a 128-bit aligned accumulator (never observed in the tests, reported if it happens).
u64 g_dot2_fallback = 0;
// Correctly rounded FP32 value of p0 + p1 + acc, each an FP32 value, with one rounding.
// Exact: each term is aligned to 2^(lo-24) in a 128-bit integer, summed, then rounded once.
inline float exact3(float p0, float p1, float acc, const Mode &m) {
    int e0 = 0, e1 = 0, e2 = 0;
    if (p0 != 0.0f) std::frexp(p0, &e0);
    if (p1 != 0.0f) std::frexp(p1, &e1);
    if (acc != 0.0f) std::frexp(acc, &e2);
    int lo = INT_MAX, hi = INT_MIN;
    if (p0 != 0.0f) { lo = std::min(lo, e0); hi = std::max(hi, e0); }
    if (p1 != 0.0f) { lo = std::min(lo, e1); hi = std::max(hi, e1); }
    if (acc != 0.0f) { lo = std::min(lo, e2); hi = std::max(hi, e2); }
    if (lo == INT_MAX) return fout(0.0f, m);
    if (hi - lo > 96) { ++g_dot2_fallback; return add_m(add_m(p0, p1, m), acc, m); }
    auto aligned = [&](float v) -> __int128 {
        if (v == 0.0f) return 0;
        int ex;
        float frac = std::frexp(v, &ex);
        long long mant = (long long)std::ldexp(frac, 24); // exact 24-bit significand
        return (__int128)mant << (ex - lo);
    };
    __int128 s = aligned(p0) + aligned(p1) + aligned(acc);
    if (s == 0) return fout(0.0f, m); // exact cancellation is +0 in round-to-nearest
    __int128 mag = s < 0 ? -s : s;
    int lead = 0;
    for (__int128 t = mag; t; t >>= 1) ++lead;
    int drop = lead - 24;
    __int128 res;
    if (drop <= 0) res = s << (-drop);
    else {
        __int128 half = (__int128)1 << (drop - 1);
        __int128 q = s >> drop; // arithmetic shift == floor
        __int128 rem = s - (q << drop);
        if (rem > half || (rem == half && (q & 1))) ++q; // round half to even
        res = q;
    }
    // value = res * 2^(lo-24+drop); |res| has at most 24 bits so the double is exact
    // and the double->float conversion is a single correct rounding.
    float f = (float)std::ldexp((double)res, lo - 24 + drop);
    return fout(fin(f, m), m);
}
inline float dot2_m(float x0, float w0, float x1, float w1, float acc, const Mode &m, Dot2 v) {
    x0 = fin(x0, m); w0 = fin(w0, m); x1 = fin(x1, m); w1 = fin(w1, m);
    if (v == Dot2::AccFirst) {
        float c = fout(std::fmaf(x0, w0, fin(acc, m)), m);
        return fout(std::fmaf(x1, w1, c), m);
    }
    if (v == Dot2::ProductsFirst) {
        float p0 = fout(x0 * w0, m), p1 = fout(x1 * w1, m);
        return add_m(add_m(p0, p1, m), acc, m);
    }
    return exact3(x0 * w0, x1 * w1, acc, m);
}

// ------------------------------------------- v8 format helpers (bit-exact)
// hip/formats.hpp
inline u16 bf16(float f) {
    u32 u = fbits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return u16((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
inline float expand(u16 b) { return bitsf(u32(b) << 16); }
inline float scale(u8 s) { // E8M0: 255 -> NaN, 0 -> 2^-127, else s<<23
    if (s == 255) return bitsf(0x7fc00000u);
    return bitsf(s ? (u32(s) << 23) : 0x00400000u);
}
inline float activation_scale(float peak) { // 2^(E_peak - 8)
    return bitsf(((fbits(peak) + 0x1fffffu) & 0x7f800000u) - (8u << 23));
}
inline float inverse_activation_scale(float s) { return bitsf((254u << 23) - fbits(s)); }
inline u16 round_e4m3(float x) { // returns a BF16 whose value is on the E4M3 grid
    float mag = std::fabs(x);
    u32 exponent = fbits(std::fmax(mag, 0x1p-6f)) & 0x7f800000u;
    float bias = bitsf(exponent + (20u << 23));
    return u16((fbits((mag + bias) - bias) | (fbits(x) & 0x80000000u)) >> 16);
}
inline float fp4(unsigned u) { // E2M1
    unsigned m = u & 7;
    u32 mag = m < 2 ? m * 0x3f000000u : (252u + m) << 22;
    return bitsf(mag | ((u & 8u) << 28));
}
inline float fp8(unsigned u) { // E4M3 with 127 -> NaN
    unsigned m = u & 127;
    u32 mag = m < 8 ? fbits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127) mag = 0x7fc00000u;
    return bitsf(mag | ((u & 128u) << 24));
}
inline bool bf16_zero(u16 b) { return (b & 0x7fffu) == 0u; }
inline bool bf16_finite(u16 b) { return (b & 0x7f80u) != 0x7f80u; }

// ------------------------------------------- official clamped-ReLU^2 activation
// public/official-mlp.txt Triton path: clamp/relu/square in FP32, one BF16 cast at store.
// public/official-moe.txt clamped_relu2: clamp cast to BF16, then relu, then square.
inline u16 act_dense(u16 xb) {
    float x = expand(xb);
    float c = 16.0f * std::tanh(x * (1.0f / 16.0f));
    if (std::isnan(c)) return bf16(c);
    float r = c > 0.0f ? c : 0.0f; // -0 -> +0
    return bf16(r * r);
}
inline u16 act_moe(u16 xb) {
    float x = expand(xb);
    u16 cb = bf16(16.0f * std::tanh(x * (1.0f / 16.0f)));
    if (!bf16_finite(cb)) return cb;
    if ((cb & 0x8000u) || bf16_zero(cb)) return 0x0000u;
    float c = expand(cb);
    return bf16(c * c);
}

// ------------------------------------------- quantized activation group
// hip/linear.hip quant_pair + quant_strip. 32 values -> 16 pairs + one UE8M0-derived FP32 scale.
struct Group {
    std::array<u16, 32> q{}; // BF16 codes on the E4M3 grid (as round_e4m3 returns)
    float scale = 0.0f;
    bool valid = true;
};
inline bool group_zero(const Group &g) {
    for (u16 c : g.q)
        if (!bf16_zero(c)) return false;
    return true;
}
Group quantize_group(const u16 *a) {
    Group g;
    u32 high = 0;
    for (int j = 0; j < 32; ++j) {
        if ((a[j] & 0x7f80u) == 0x7f80u) { g.valid = false; return g; } // peak<>() rejects
        high = std::max(high, u32(a[j] & 0x7fffu));
    }
    float peak = std::fmax(1.0e-4f, expand(u16(high)));
    float s = activation_scale(peak);
    float inv = inverse_activation_scale(s);
    g.scale = s;
    for (int j = 0; j < 32; ++j) g.q[j] = round_e4m3(expand(a[j]) * inv);
    return g;
}
inline Group quantize_group(const std::vector<u16> &a) { return quantize_group(a.data()); }

// ------------------------------------------- MXFP4 weight blocks
// hip/linear.hip: low nibble first, 16 packed bytes per 32 values, scales[col*blocks+b].
struct MxBlock { std::array<u8, 16> data{}; u8 sc = 127; };
inline float mx_weight(const MxBlock &w, int e) { // e in 0..31
    u8 byte = w.data[e >> 1];
    return fp4((e & 1) ? (byte >> 4) : (byte & 15u));
}

// ------------------------------------------- published CuTe 6D MMA scale swizzle
// public/official-mxfp4_routed_experts.txt _empty_mma_scales + _copy_linear_scales_to_mma.
// physical (E, N/128, Nb/4, 32, 4, 4); logical (32, 4, N/128, 4, K/128, E).
inline size_t cute_scale_offset(size_t e, size_t n, size_t b, size_t N, size_t Nb) {
    size_t nt = n / 128, i = n % 128, bt = b / 4, j = b % 4;
    return ((((e * (N / 128) + nt) * (Nb / 4) + bt) * 32 + (i % 32)) * 4 + (i / 32)) * 4 + j;
}

// ------------------------------------------- MXFP4 block dot
// hip/linear.hip dot_mxfp4_loaded (4 chains, element 4i+j) and dot<false,true> (part[0] chain).
float mx_dot_fast(const Group &a, const MxBlock &w, float s, const Mode &m, Dot2 v) {
    float part[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            int e0 = 8 * i + 2 * j, e1 = e0 + 1;
            part[j] = dot2_m(expand(a.q[e0]), mx_weight(w, e0), expand(a.q[e1]), mx_weight(w, e1),
                             part[j], m, v);
        }
    return mul_m(mul_m(add_m(add_m(part[0], part[1], m), add_m(part[2], part[3], m), m), a.scale, m), s, m);
}
float mx_dot_strict(const Group &a, const MxBlock &w, float s, const Mode &m) {
    float part[4] = {0.f, 0.f, 0.f, 0.f};
    for (int e = 0; e < 32; ++e)
        part[0] = fma_m(expand(a.q[e]), mx_weight(w, e), part[0], m);
    return mul_m(mul_m(add_m(add_m(part[0], part[1], m), add_m(part[2], part[3], m), m), a.scale, m), s, m);
}

// ------------------------------------------- W2 projections (reference-v8)
// projection<Shared,Fast=false>: ordered<32> per 32-block chunk = sequential ascending block order.
float proj_strict(const std::vector<MxBlock> &w, const std::vector<Group> &a, size_t col,
                  const Mode &m, const std::vector<u8> *skip = nullptr,
                  bool scale_read = true, int add_zero = 1) {
    const size_t B = w.size();
    float total = 0.f;
    for (size_t b = 0; b < B; ++b) {
        // The scale byte is read for every block, dead or not: a 255 scale must still
        // reject the batch. This is the unskipped exception semantics.
        if (scale_read && w[b].sc == 255) return std::numeric_limits<float>::quiet_NaN();
        if (skip && (*skip)[b]) {
            if (add_zero == 1) total = add_m(total, 0.f, m);
            continue;
        }
        total = add_m(total, mx_dot_strict(a[b], w[b], scale(w[b].sc), m), m);
    }
    (void)col;
    return total;
}
// projection<Shared,Fast=true> routed: 8 lanes over b = l, l+8, ...; sum_wave<8> = XOR 4,2,1.
float proj_fast(const std::vector<MxBlock> &w, const std::vector<Group> &a, size_t col,
                const Mode &m, Dot2 v, const std::vector<u8> *skip = nullptr,
                bool scale_read = true, int add_zero = 1) {
    const size_t B = w.size();
    float lane[8];
    for (int l = 0; l < 8; ++l) {
        float t = 0.f;
        for (size_t b = size_t(l); b < B; b += 8) {
            if (scale_read && w[b].sc == 255) return std::numeric_limits<float>::quiet_NaN();
            if (skip && (*skip)[b]) {
                if (add_zero == 1) t = add_m(t, 0.f, m);
                continue;
            }
            t = add_m(t, mx_dot_fast(a[b], w[b], scale(w[b].sc), m, v), m);
        }
        lane[l] = t;
    }
    for (int mask : {4, 2, 1}) {
        float nv[8];
        for (int l = 0; l < 8; ++l) nv[l] = add_m(lane[l], lane[l ^ mask], m);
        for (int l = 0; l < 8; ++l) lane[l] = nv[l];
    }
    (void)col;
    return lane[0];
}
// Remapped column-to-lane candidate: live blocks packed round-robin over 8 lanes, ascending
// within a lane, then the same XOR tree. This is the "compaction" proposal.
float proj_compact_lanes(const std::vector<MxBlock> &w, const std::vector<Group> &a, const Mode &m,
                         Dot2 v, bool strict_dot, const std::vector<u8> &skip) {
    std::vector<size_t> live;
    for (size_t b = 0; b < w.size(); ++b)
        if (!skip[b]) live.push_back(b);
    float lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < live.size(); ++i) {
        size_t b = live[i];
        if (w[b].sc == 255) return std::numeric_limits<float>::quiet_NaN();
        float v_b = strict_dot ? mx_dot_strict(a[b], w[b], scale(w[b].sc), m)
                               : mx_dot_fast(a[b], w[b], scale(w[b].sc), m, v);
        lane[i % 8] = add_m(lane[i % 8], v_b, m);
    }
    for (int mask : {4, 2, 1}) {
        float nv[8];
        for (int l = 0; l < 8; ++l) nv[l] = add_m(lane[l], lane[l ^ mask], m);
        for (int l = 0; l < 8; ++l) lane[l] = nv[l];
    }
    return lane[0];
}
// Compaction with a single ascending accumulator. Exact for the strict reduction by
// construction, and the control that must fail for the fast reduction.
float proj_compact_ascending(const std::vector<MxBlock> &w, const std::vector<Group> &a,
                             const Mode &m, Dot2 v, bool strict_dot, const std::vector<u8> &skip) {
    float total = 0.f;
    for (size_t b = 0; b < w.size(); ++b) {
        if (skip[b]) { total = add_m(total, 0.f, m); continue; }
        if (w[b].sc == 255) return std::numeric_limits<float>::quiet_NaN();
        total = add_m(total, strict_dot ? mx_dot_strict(a[b], w[b], scale(w[b].sc), m)
                                        : mx_dot_fast(a[b], w[b], scale(w[b].sc), m, v), m);
    }
    return total;
}

// ------------------------------------------- BF16 dense_rows (hip/dense.hip)
float dense_sum4(const float acc[4], const Mode &m) {
    return add_m(add_m(acc[0], acc[1], m), add_m(acc[2], acc[3], m), m);
}
float bf16_rows(const std::vector<u16> &w, const std::vector<u16> &a, size_t row, const Mode &m,
                const std::vector<u8> *skip = nullptr, int add_zero = 1,
                bool guard_minus_zero = true) {
    const size_t K = w.size(), groups = K / 8;
    const size_t shift = (K >= 2048 && (K % 1024) == 0) ? ((row * 8u) % groups) : 0u;
    float acc[32][4];
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 4; ++j) acc[l][j] = 0.f;
    for (size_t step = 0; step < groups; ++step) {
        const int lane = int(step % 32);
        const size_t g = (step + shift) % groups;
        if (skip && (*skip)[g]) {
            // A dead BF16 group contributes w*0, which is +-0 with the weight's sign.
            // add(+0) cannot reproduce -0, so refuse to skip while a chain holds -0.
            bool minus_zero = false;
            if (guard_minus_zero)
                for (int j = 0; j < 4; ++j)
                    if (fbits(acc[lane][j]) == 0x80000000u) minus_zero = true;
            if (!minus_zero) {
                if (add_zero == 1)
                    for (int j = 0; j < 4; ++j) acc[lane][j] = add_m(acc[lane][j], 0.f, m);
                continue;
            }
            // fall through and execute the group: its weight signs are not knowable otherwise
        }
        for (int j = 0; j < 8; ++j)
            acc[lane][j % 4] = fma_m(expand(w[g * 8 + j]), expand(a[g * 8 + j]), acc[lane][j % 4], m);
    }
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = dense_sum4(acc[l], m);
    for (int mask : {16, 8, 4, 2, 1}) {
        float nv[32];
        for (int l = 0; l < 32; ++l) nv[l] = add_m(v[l], v[l ^ mask], m);
        for (int l = 0; l < 32; ++l) v[l] = nv[l];
    }
    return v[0];
}

// ------------------------------------------- deterministic RNG
struct Rng {
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    u32 below(u32 n) { return u32(next() % n); }
    float u01() { return float(next() >> 40) * (1.0f / 16777216.0f); }
};
const u16 kSpecial[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x8080, 0x3f80, 0xbf80,
                        0x7f7f, 0xff7f, 0x4000, 0xc000, 0x0008, 0x8008, 0x2f80, 0xaf80};
u16 rand_bf16(Rng &r) {
    switch (r.below(6)) {
    case 0: return kSpecial[r.below(sizeof(kSpecial) / sizeof(u16))];
    case 1: return u16((r.below(2) ? 0x8000 : 0) | r.below(0x0100));
    default: {
        int e = int(r.below(31)) + 112;
        return u16((r.below(2) ? 0x8000 : 0) | (u16(e) << 7) | u16(r.below(128)));
    }
    }
}
u16 rand_logit(Rng &r) { return bf16((r.u01() * 2.0f - 1.0f) * 40.0f); }

// ------------------------------------------- reporting
int g_fail = 0, g_checks = 0;
void report(bool ok, const std::string &name, const std::string &detail = "") {
    ++g_checks;
    std::printf("%s %-52s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
    if (!ok) ++g_fail;
}
std::string hex32(float x) {
    char b[32];
    std::snprintf(b, sizeof(b), "0x%08x", fbits(x));
    return b;
}
inline bool same(float a, float b) { return fbits(a) == fbits(b); }

// ------------------------------------------- plan + traffic
// One plan per (token, activation vector); it is reused by every output row of W2.
struct Plan {
    std::vector<u8> dead;   // per 32-block (MXFP4) or per 8-group (BF16)
    size_t blocks = 0, dead_count = 0;
    size_t meta_bytes = 0;  // bitmap bytes actually needed by one lane/row
};
Plan make_plan(const std::vector<Group> &a) {
    Plan p;
    p.blocks = a.size();
    p.dead.resize(p.blocks);
    for (size_t b = 0; b < p.blocks; ++b) {
        p.dead[b] = group_zero(a[b]) ? 1 : 0;
        p.dead_count += p.dead[b];
    }
    p.meta_bytes = (p.blocks + 7) / 8; // full bitmap; the fast path needs only blocks/8 per lane
    return p;
}
// Bytes of a row's weight data actually fetched, given a memory granule in bytes.
// Both native formats have a 16-byte block quantum, so one model covers MXFP4 and BF16.
size_t data_bytes(const std::vector<u8> &dead, size_t granule_bytes, size_t block_bytes = 16) {
    if (granule_bytes <= block_bytes) {
        size_t n = 0;
        for (u8 d : dead) n += d ? 0 : block_bytes;
        return n;
    }
    size_t per = granule_bytes / block_bytes, total = 0;
    for (size_t i = 0; i < dead.size(); i += per) {
        bool any_live = false;
        for (size_t j = i; j < std::min(dead.size(), i + per); ++j)
            if (!dead[j]) { any_live = true; break; }
        if (any_live) total += granule_bytes;
    }
    return total;
}

// ------------------------------------------- tests
void test_activation_zero_partition() {
    size_t diffs = 0, part = 0;
    for (u32 b = 0; b < 0x7f80u; ++b) {
        u16 d = act_dense(u16(b)), mo = act_moe(u16(b));
        if (d != mo) ++diffs;
        if (bf16_zero(d) != bf16_zero(mo)) ++part;
    }
    report(part == 0, "relu2_zero_partition_identical_both_paths",
           "finite_nonneg_inputs=32640 value_diffs=" + std::to_string(diffs) +
               " zero_partition_diffs=" + std::to_string(part));
}

void test_masked_exactness() {
    Rng rng(0x201A4ull);
    const Dot2 variants[3] = {Dot2::AccFirst, Dot2::ProductsFirst, Dot2::SingleRounding};
    for (int mi = 0; mi < 4; ++mi) {
        const Mode &m = kModes[mi];
        for (int vi = 0; vi < 3; ++vi) {
            size_t cases = 0, bad_strict = 0, bad_fast = 0, bad_asc = 0, bad_lanes = 0, skipped = 0;
            for (int it = 0; it < 220; ++it) {
                const size_t B = (it % 3 == 0) ? 8 : (it % 3 == 1) ? 32 : 224;
                std::vector<MxBlock> w(B);
                for (size_t b = 0; b < B; ++b) {
                    w[b].sc = u8((it % 23 == 0) ? 0 : (it % 29 == 0) ? 254 : (110 + rng.below(20)));
                    for (int j = 0; j < 16; ++j) w[b].data[j] = u8(rng.next());
                }
                std::vector<u16> act(B * 32);
                for (size_t i = 0; i < act.size(); ++i)
                    act[i] = (it % 2) ? act_moe(rand_logit(rng)) : act_dense(rand_logit(rng));
                for (size_t b = 0; b < B; ++b)
                    if ((b + size_t(it)) % 3 == 0)
                        for (int j = 0; j < 32; ++j) act[b * 32 + j] = 0x0000;
                std::vector<Group> a(B);
                bool ok = true;
                for (size_t b = 0; b < B; ++b) { a[b] = quantize_group(&act[b * 32]); ok &= a[b].valid; }
                if (!ok) continue;
                Plan p = make_plan(a);
                skipped += p.dead_count;
                const float ref_s = proj_strict(w, a, 0, m);
                const float ref_f = proj_fast(w, a, 0, m, variants[vi]);
                const float msk_s = proj_strict(w, a, 0, m, &p.dead, true, 1);
                const float msk_f = proj_fast(w, a, 0, m, variants[vi], &p.dead, true, 1);
                if (!same(ref_s, msk_s)) ++bad_strict;
                if (!same(ref_f, msk_f)) ++bad_fast;
                // Controls: these MUST differ, otherwise the test cannot discriminate.
                if (!same(ref_f, proj_compact_ascending(w, a, m, variants[vi], false, p.dead))) ++bad_asc;
                if (!same(ref_s, proj_compact_lanes(w, a, m, variants[vi], true, p.dead))) ++bad_lanes;
                ++cases;
            }
            report(bad_strict == 0 && bad_fast == 0,
                   std::string("masked_exact_") + m.name + "_" + dot2_name(variants[vi]),
                   "cases=" + std::to_string(cases) + " skipped_blocks=" + std::to_string(skipped) +
                       " strict_mismatch=" + std::to_string(bad_strict) +
                       " fast_mismatch=" + std::to_string(bad_fast));
            if (mi == 3 && vi == 0)
                report(bad_asc > 0 && bad_lanes > 0, "remap_controls_differ_on_reference",
                       "fast_vs_ascending_diff=" + std::to_string(bad_asc) + "/" + std::to_string(cases) +
                           " strict_vs_lanes_diff=" + std::to_string(bad_lanes) + "/" + std::to_string(cases));
        }
    }
}

void test_strict_compaction_is_exact() {
    // The strict reduction is a single ascending accumulator, so compaction in ascending
    // order is bit-exact. This is the one place remapping is provably safe.
    Rng rng(0x5C21Dull);
    size_t cases = 0, bad = 0, lanes_bad = 0;
    for (int mi = 0; mi < 4; ++mi) {
        const Mode &m = kModes[mi];
        for (int it = 0; it < 160; ++it) {
            const size_t B = (it % 2) ? 224 : 64;
            std::vector<MxBlock> w(B);
            for (size_t b = 0; b < B; ++b) {
                w[b].sc = u8(110 + rng.below(20));
                for (int j = 0; j < 16; ++j) w[b].data[j] = u8(rng.next());
            }
            std::vector<u16> act(B * 32);
            for (size_t i = 0; i < act.size(); ++i) act[i] = act_moe(rand_logit(rng));
            for (size_t b = 0; b < B; b += 3)
                for (int j = 0; j < 32; ++j) act[b * 32 + j] = 0;
            std::vector<Group> a(B);
            bool ok = true;
            for (size_t b = 0; b < B; ++b) { a[b] = quantize_group(&act[b * 32]); ok &= a[b].valid; }
            if (!ok) continue;
            Plan p = make_plan(a);
            const float ref = proj_strict(w, a, 0, m);
            if (!same(ref, proj_compact_ascending(w, a, m, Dot2::AccFirst, true, p.dead))) ++bad;
            if (!same(ref, proj_compact_lanes(w, a, m, Dot2::AccFirst, true, p.dead))) ++lanes_bad;
            ++cases;
        }
    }
    report(bad == 0, "strict_ascending_compaction_bit_exact",
           "cases=" + std::to_string(cases) + " mismatch=" + std::to_string(bad));
    report(lanes_bad > 0, "strict_lane_remap_is_not_exact",
           "cases=" + std::to_string(cases) + " mismatch=" + std::to_string(lanes_bad));
}

void test_exception_semantics() {
    const Mode &m = kModes[3];
    // O2: a 255 scale inside a dead block must still reject. Reading scales is mandatory.
    {
        std::vector<MxBlock> w(4);
        for (auto &b : w) { b.sc = 127; b.data.fill(0x11); }
        w[2].sc = 255;
        std::vector<u16> act(4 * 32, 0);
        std::vector<Group> a(4);
        for (size_t b = 0; b < 4; ++b) a[b] = quantize_group(&act[b * 32]);
        Plan p = make_plan(a);
        const float ref = proj_fast(w, a, 0, m, Dot2::AccFirst);
        const float keep = proj_fast(w, a, 0, m, Dot2::AccFirst, &p.dead, true, 1);
        const float drop = proj_fast(w, a, 0, m, Dot2::AccFirst, &p.dead, false, 1);
        report(std::isnan(ref) && std::isnan(keep) && !std::isnan(drop),
               "scale255_in_dead_block_still_rejected",
               "ref=" + hex32(ref) + " scale_read=" + hex32(keep) + " scale_skipped=" + hex32(drop));
    }
    // O3: one add(+0) per dead block, at that block's own position.
    // (a) With the add, the skip is bit-exact in every mode and every dot2 model.
    // (b) Mechanism: add(+0) is not a no-op when the accumulator is subnormal and the
    //     mode flushes. Witnessed directly on a synthetic subnormal accumulator.
    // (c) Reachability: a subnormal accumulator inside the real W2 projection was NOT
    //     constructed. The reason is printed, and it is not claimed as a proof.
    {
        Rng rng(0xADD2E20ull);
        std::vector<MxBlock> w(8);
        for (auto &b : w) { b.sc = 127; b.data.fill(0x11); }
        std::vector<u16> act(8 * 32);
        for (size_t i = 0; i < act.size(); ++i) act[i] = act_moe(rand_logit(rng));
        for (size_t b = 1; b < 8; b += 2)
            for (int j = 0; j < 32; ++j) act[b * 32 + j] = 0;
        std::vector<Group> a(8);
        for (size_t b = 0; b < 8; ++b) a[b] = quantize_group(&act[b * 32]);
        Plan p = make_plan(a);
        bool exact_all = true;
        for (int mi = 0; mi < 4; ++mi)
            for (Dot2 v : {Dot2::AccFirst, Dot2::ProductsFirst, Dot2::SingleRounding}) {
                exact_all &= same(proj_strict(w, a, 0, kModes[mi]),
                                  proj_strict(w, a, 0, kModes[mi], &p.dead, true, 1));
                exact_all &= same(proj_fast(w, a, 0, kModes[mi], v),
                                  proj_fast(w, a, 0, kModes[mi], v, &p.dead, true, 1));
            }
        report(exact_all, "add_zero_per_dead_block_is_bit_exact",
               "dead_blocks=" + std::to_string(p.dead_count) + "/8 over 4 modes x 3 dot2 models");
        const float sub = bitsf(0x00000001u); // smallest FP32 subnormal
        report(!same(add_m(sub, 0.f, kModes[0]), sub) && !same(add_m(sub, 0.f, kModes[1]), sub) &&
                   !same(add_m(sub, 0.f, kModes[2]), sub) && same(add_m(sub, 0.f, kModes[3]), sub),
               "add_zero_flushes_a_subnormal_accumulator",
               "mode0=" + hex32(add_m(sub, 0.f, kModes[0])) + " mode1=" +
                   hex32(add_m(sub, 0.f, kModes[1])) + " mode2=" + hex32(add_m(sub, 0.f, kModes[2])) +
                   " mode3=" + hex32(add_m(sub, 0.f, kModes[3])) + " untouched=" + hex32(sub));
        // ftz modes keep every accumulator non-subnormal, so there add(+0) is a no-op by
        // construction rather than by luck. Verified over random chains, not assumed.
        Rng r2(0xF72ull);
        bool sub_seen[4] = {false, false, false, false};
        for (int mi = 0; mi < 4; ++mi) {
            const Mode &m = kModes[mi];
            for (int it = 0; it < 3000; ++it) {
                float acc = 0.f;
                for (int s = 0; s < 40; ++s) {
                    float v = expand(rand_bf16(r2));
                    if (r2.below(4) == 0) v = 0.0f;
                    if (r2.below(8) == 0) v = -v;
                    acc = add_m(acc, v, m);
                    if (issub_bits(fbits(acc))) sub_seen[mi] = true;
                }
            }
        }
        report(!sub_seen[0] && !sub_seen[1], "ftz_modes_never_hold_a_subnormal_accumulator",
               "mode0=" + std::to_string(sub_seen[0]) + " mode1=" + std::to_string(sub_seen[1]) +
                   " mode2=" + std::to_string(sub_seen[2]) + " mode3=" + std::to_string(sub_seen[3]) +
                   " -> add(+0) is load-bearing only in mode2");
        std::printf("INFO no subnormal accumulator was constructed inside the real W2 projection.\n");
        std::printf("INFO   E8M0 scales are powers of two, so two block contributions differ by at\n");
        std::printf("INFO   least the smaller one, and FP32 rounding absorbs a 2^-149 residue.\n");
        std::printf("INFO   add(+0) is kept: one register add, and it removes the dependence on that\n");
        std::printf("INFO   argument. Necessity is NOT demonstrated.\n");
    }
    // Every dead block has the same activation scale, so its contribution is exactly +0.
    {
        std::vector<u16> act(32, 0);
        Group g = quantize_group(act);
        const float expect = std::ldexp(1.0f, -22);
        report(g.valid && fbits(g.scale) == fbits(expect) && group_zero(g),
               "dead_block_activation_scale_is_2^-22",
               "scale=" + hex32(g.scale) + " expected=" + hex32(expect) +
                   " -> v_dead = ((+0)+(+0)) * 2^-22 * s = +0 for every finite positive s");
    }
    // O4: predicate must be "all 32 quantized values are +-0".
    {
        std::vector<u16> act(32, 0);
        act[5] = 0x7fc0; // NaN survives the activation, quantization rejects it
        Group g = quantize_group(act);
        report(!g.valid, "nan_activation_group_rejected_by_quantizer", "valid=0");
        // A negative activation is out of contract; a !(x>0) predicate would drop its product.
        std::vector<u16> w(32, 0x3f80), a(32, 0xbf80);
        const float ref = bf16_rows(w, a, 0, kModes[3]);
        std::vector<u8> naive(4, 0);
        for (size_t gI = 0; gI < 4; ++gI) {
            bool all_le0 = true;
            for (int j = 0; j < 8; ++j)
                if (expand(a[gI * 8 + j]) > 0.0f) all_le0 = false;
            naive[gI] = all_le0 ? 1 : 0;
        }
        std::vector<u8> exact(4, 0);
        for (size_t gI = 0; gI < 4; ++gI) {
            bool z = true;
            for (int j = 0; j < 8; ++j)
                if (!bf16_zero(a[gI * 8 + j])) z = false;
            exact[gI] = z ? 1 : 0;
        }
        const float bad = bf16_rows(w, a, 0, kModes[3], &naive, 1);
        const float good = bf16_rows(w, a, 0, kModes[3], &exact, 1);
        report(ref == -32.0f && bad == 0.0f && same(ref, good),
               "negative_activation_predicate_control",
               "ref=" + hex32(ref) + " naive_le0=" + hex32(bad) + " exact=" + hex32(good));
    }
    // Static-zero-weight skipping would suppress 0*NaN.
    {
        std::vector<u16> w(32, 0x0000), a(32, 0x0000);
        a[5] = 0x7fc0;
        std::vector<u8> static_skip(4, 1), exact(4, 0);
        const float ref = bf16_rows(w, a, 0, kModes[3]);
        const float naive = bf16_rows(w, a, 0, kModes[3], &static_skip, 1);
        const float good = bf16_rows(w, a, 0, kModes[3], &exact, 1);
        report(std::isnan(ref) && !std::isnan(naive) && std::isnan(good),
               "static_zero_weight_skip_suppresses_nan",
               "ref=" + hex32(ref) + " naive=" + hex32(naive) + " exact=" + hex32(good));
    }
    // Non-finite BF16 weight inside a dead group.
    {
        std::vector<u16> w(32, 0x3f80), a(32, 0x0000);
        w[3] = 0x7f80;
        std::vector<u8> skip(4, 1);
        const float ref = bf16_rows(w, a, 0, kModes[3]);
        const float naive = bf16_rows(w, a, 0, kModes[3], &skip, 1);
        report(!std::isfinite(ref) && std::isfinite(naive),
               "bf16_nonfinite_weight_in_dead_group",
               "ref=" + hex32(ref) + " naive=" + hex32(naive) +
                   " -> BF16 data loads are NOT omittable without a prevalidation pass");
    }
    // E8M0 0 vs 255 semantics and the alternate published table.
    {
        std::vector<MxBlock> w(1);
        w[0].sc = 0; w[0].data.fill(0x11);
        std::vector<u16> act(32, 0);
        for (int j = 0; j < 32; ++j) act[j] = bf16(1.0f);
        std::vector<Group> a(1);
        a[0] = quantize_group(act);
        const float ocp = mx_dot_fast(a[0], w[0], scale(0), kModes[3], Dot2::AccFirst);
        const float py = mx_dot_fast(a[0], w[0], bitsf(0u), kModes[3], Dot2::AccFirst);
        report(!same(ocp, py), "e8m0_zero_table_ambiguity_is_real",
               "halomesh_2^-127=" + hex32(ocp) + " vllm_python_0=" + hex32(py) +
                   " (both give +0 for a dead block, so the skip is safe under either)");
        std::vector<u16> zact(32, 0);
        std::vector<Group> z(1);
        z[0] = quantize_group(zact);
        const float zocp = mx_dot_fast(z[0], w[0], scale(0), kModes[3], Dot2::AccFirst);
        const float zpy = mx_dot_fast(z[0], w[0], bitsf(0u), kModes[3], Dot2::AccFirst);
        report(zocp == 0.0f && zpy == 0.0f, "e8m0_zero_dead_block_is_plus_zero_both_tables",
               "ocp=" + hex32(zocp) + " py=" + hex32(zpy));
    }
}

void test_signed_zero_and_subnormals() {
    // O5. The omitted contribution is exactly +0 for MXFP4 and +-0 (weight sign) for BF16.
    // That asymmetry decides whether add(+0) is unconditionally exact.
    {
        // MXFP4: E4M3 values are multiples of 2^-9 and E2M1 values multiples of 2^-1, so
        // every product is a multiple of 2^-10 and a nonzero chain cannot reach -0.
        Rng rng(0x2E20ull);
        size_t mx_hits = 0, mx_cases = 0;
        for (int mi = 0; mi < 4; ++mi) {
            const Mode &m = kModes[mi];
            for (int it = 0; it < 1500; ++it) {
                MxBlock wb;
                for (int j = 0; j < 16; ++j) wb.data[j] = u8(rng.next());
                std::vector<u16> act(32);
                for (int j = 0; j < 32; ++j)
                    act[j] = (rng.below(4) == 0) ? u16(0x0000)
                                                  : bf16(std::ldexp(1.0f, -int(rng.below(60))) *
                                                         (rng.below(2) ? 1.0f : -1.0f));
                Group g = quantize_group(act);
                if (!g.valid) continue;
                float part[4] = {0.f, 0.f, 0.f, 0.f};
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j) {
                        int e0 = 8 * i + 2 * j;
                        part[j] = dot2_m(expand(g.q[e0]), mx_weight(wb, e0), expand(g.q[e0 + 1]),
                                         mx_weight(wb, e0 + 1), part[j], m, Dot2::AccFirst);
                        if (fbits(part[j]) == 0x80000000u) ++mx_hits;
                    }
                ++mx_cases;
            }
        }
        report(mx_hits == 0, "mxfp4_chain_never_holds_minus_zero",
               "blocks=" + std::to_string(mx_cases) + " minus_zero_hits=" + std::to_string(mx_hits) +
                   " -> add(+0) is unconditionally exact for MXFP4 W2");
        // BF16: BF16 x BF16 products reach 2^-266, so a negative product underflows to -0
        // and the chain can hold -0. This control is what makes the guard necessary.
        Rng r2(0x2E21ull);
        size_t bf_hits = 0, bf_cases = 0;
        for (int mi = 0; mi < 4; ++mi) {
            const Mode &m = kModes[mi];
            for (int it = 0; it < 4000; ++it) {
                float acc = 0.f;
                for (int step = 0; step < 24; ++step) {
                    float wv = expand(rand_bf16(r2)), av = expand(rand_bf16(r2));
                    if (r2.below(3) == 0) av = 0.0f;
                    if (r2.below(3) == 0) wv = -0.0f;
                    acc = fma_m(wv, av, acc, m);
                    if (fbits(acc) == 0x80000000u) ++bf_hits;
                }
                ++bf_cases;
            }
        }
        report(bf_hits > 0, "bf16_chain_can_hold_minus_zero",
               "chains=" + std::to_string(bf_cases) + " minus_zero_hits=" + std::to_string(bf_hits) +
                   " -> an unguarded BF16 skip is NOT exact");
    }
    // Adversarial BF16 case: every chain reaches -0, then a dead group lands on lane 0.
    // The unguarded skip must differ from the reference; the guarded skip must match it.
    {
        const size_t K = 288; // 36 groups, shift 0, lane 0 owns groups 0 and 32
        std::vector<u16> w(K, 0x8001), a(K, 0x0001); // -2^-133 x 2^-133 = -2^-266 -> -0
        for (size_t i = 32 * 8; i < 33 * 8; ++i) a[i] = 0x0000; // group 32 is dead
        std::vector<u8> skip(K / 8, 0);
        skip[32] = 1;
        bool guard_ok = true;
        int unguarded_diff_modes = 0;
        std::string detail;
        for (int mi = 0; mi < 4; ++mi) {
            const Mode &m = kModes[mi];
            const float ref = bf16_rows(w, a, 0, m);
            const float guarded = bf16_rows(w, a, 0, m, &skip, 1, true);
            const float unguarded = bf16_rows(w, a, 0, m, &skip, 1, false);
            if (!same(ref, guarded)) guard_ok = false;
            if (!same(ref, unguarded)) ++unguarded_diff_modes;
            detail += std::string(m.name) + ":ref=" + hex32(ref) + "/guard=" + hex32(guarded) +
                      "/raw=" + hex32(unguarded) + " ";
        }
        report(guard_ok, "bf16_minus_zero_guard_restores_exactness", detail);
        report(unguarded_diff_modes > 0, "bf16_unguarded_skip_is_not_exact",
               "modes_where_unguarded_differs=" + std::to_string(unguarded_diff_modes) + "/4");
    }
    // Signed-zero control: a hypothetical -0 init makes omission differ, so init matters.
    {
        std::vector<u16> w(32, 0x3f80), a(32, 0x0000);
        std::vector<u8> skip(4, 1);
        const float ref = bf16_rows(w, a, 0, kModes[3]);
        const float sk = bf16_rows(w, a, 0, kModes[3], &skip, 1);
        report(fbits(ref) == 0u && same(ref, sk), "plus_zero_init_omission_exact",
               "ref=" + hex32(ref) + " skip=" + hex32(sk));
    }
    // Subnormal leaf behaviour across modes: the predicate must not be mode-dependent.
    {
        std::vector<u16> w(32, 0x0000), a(32, 0x0000);
        w[0] = 0x7f7f; a[0] = 0x0001; // 3.39e38 * 2^-133
        const float r3 = bf16_rows(w, a, 0, kModes[3]);
        const float r0 = bf16_rows(w, a, 0, kModes[0]);
        report(r3 != 0.0f && r0 == 0.0f, "subnormal_leaf_is_mode_dependent",
               "mode3=" + hex32(r3) + " mode0=" + hex32(r0) +
                   " (predicate stays 'all quantized values are +-0' in every mode)");
    }
}

void test_cute_swizzle() {
    const size_t E = 3, N = 1536, K = 7168, Nb = K / 32;
    const size_t total = E * N * Nb;
    std::vector<u8> seen(total, 0);
    size_t bad = 0, dup = 0;
    for (size_t e = 0; e < E; ++e)
        for (size_t n = 0; n < N; ++n)
            for (size_t b = 0; b < Nb; ++b) {
                size_t off = cute_scale_offset(e, n, b, N, Nb);
                if (off >= total) { ++bad; continue; }
                if (seen[off]) ++dup;
                seen[off] = 1;
            }
    report(bad == 0 && dup == 0, "cute_scale_swizzle_is_a_bijection",
           "E=" + std::to_string(E) + " N=" + std::to_string(N) + " blocks=" + std::to_string(Nb) +
               " out_of_range=" + std::to_string(bad) + " collisions=" + std::to_string(dup));
    // Scale-read granularity: 4 consecutive blocks of one row are 4 contiguous bytes.
    bool contiguous = true;
    for (size_t n = 0; n < N; n += 97)
        for (size_t b = 0; b + 4 <= Nb; b += 4) {
            size_t o0 = cute_scale_offset(0, n, b, N, Nb);
            for (size_t j = 1; j < 4; ++j)
                if (cute_scale_offset(0, n, b + j, N, Nb) != o0 + j) contiguous = false;
        }
    report(contiguous, "cute_scale_quads_are_contiguous",
           "-> scale traffic is 4-byte granular, so it can never be reduced by skipping");
}

void test_multi_token_tiles() {
    // A weight tile shared by M tokens can only skip a block when every token is dead there.
    Rng rng(0x7135ull);
    const Mode &m = kModes[3];
    for (int M : {1, 2, 8, 16, 64}) {
        size_t cases = 0, bad = 0, row0_bad = 0, dead = 0, total_blocks = 0;
        for (int it = 0; it < 40; ++it) {
            const size_t B = 32;
            std::vector<MxBlock> w(B);
            for (size_t b = 0; b < B; ++b) {
                w[b].sc = u8(110 + rng.below(20));
                for (int j = 0; j < 16; ++j) w[b].data[j] = u8(rng.next());
            }
            std::vector<std::vector<Group>> a(M, std::vector<Group>(B));
            bool ok = true;
            for (int r = 0; r < M; ++r) {
                std::vector<u16> act(B * 32);
                for (size_t i = 0; i < act.size(); ++i) act[i] = act_moe(rand_logit(rng));
                for (size_t b = 0; b < B; ++b)
                    if ((b + size_t(r) + size_t(it)) % 4 == 0)
                        for (int j = 0; j < 32; ++j) act[b * 32 + j] = 0;
                for (size_t b = 0; b < B; ++b) {
                    a[r][b] = quantize_group(&act[b * 32]);
                    ok &= a[r][b].valid;
                }
            }
            if (!ok) continue;
            std::vector<u8> all(B, 0), row0(B, 0);
            for (size_t b = 0; b < B; ++b) {
                bool z = true;
                for (int r = 0; r < M; ++r) z &= group_zero(a[r][b]);
                all[b] = z ? 1 : 0;
                row0[b] = group_zero(a[0][b]) ? 1 : 0;
                dead += all[b];
                ++total_blocks;
            }
            for (int r = 0; r < M; ++r) {
                const float ref = proj_fast(w, a[r], 0, m, Dot2::AccFirst);
                const float ex = proj_fast(w, a[r], 0, m, Dot2::AccFirst, &all, true, 1);
                const float nv = proj_fast(w, a[r], 0, m, Dot2::AccFirst, &row0, true, 1);
                if (!same(ref, ex)) ++bad;
                if (!same(ref, nv)) ++row0_bad;
            }
            ++cases;
        }
        // M=1: the all-rows mask and the row-0 mask coincide, so no divergence is expected.
        const bool expect_row0_bad = M > 1;
        report(bad == 0 && ((row0_bad > 0) == expect_row0_bad),
               "tile_M" + std::to_string(M) + "_intersection_vs_row0",
               "tiles=" + std::to_string(cases) + " all_rows_exact_mismatch=" + std::to_string(bad) +
                   " row0_mask_mismatch=" + std::to_string(row0_bad) +
                   " dead_fraction=" + std::to_string(double(dead) / double(total_blocks)));
    }
}

void test_clusters_and_traffic() {
    std::printf("\n=== Traffic at the 16-byte block quantum (MXFP4 and BF16 both) ===\n");
    std::printf("W2 routed MXFP4 row: 224 blocks, 3584 data + 224 scale bytes. Scale is always read.\n");
    const size_t B = 224;
    struct Pat { std::string name; std::vector<u8> dead; };
    std::vector<Pat> pats;
    {
        Rng r(99);
        for (double d : {0.1, 0.25, 0.5, 0.65, 0.8, 0.9, 0.95}) {
            std::vector<u8> v(B);
            for (size_t b = 0; b < B; ++b) v[b] = (r.u01() < d) ? 1 : 0;
            pats.push_back({"iid_d=" + std::to_string(d).substr(0, 4), v});
        }
        for (size_t run : {size_t(2), size_t(8), size_t(16), size_t(32)}) {
            std::vector<u8> v(B, 0);
            for (size_t b = 0; b + run <= B; b += 2 * run)
                for (size_t j = 0; j < run; ++j) v[b + j] = 1;
            pats.push_back({"runs_of_" + std::to_string(run), v});
        }
        std::vector<u8> alt(B); // non-adjacent zeros: every other block dead
        for (size_t b = 0; b < B; ++b) alt[b] = (b & 1) ? 1 : 0;
        pats.push_back({"alternating_nonadjacent", alt});
        std::vector<u8> all(B, 1), none(B, 0);
        pats.push_back({"all_dead", all});
        pats.push_back({"none_dead", none});
    }
    std::printf("%-26s %6s | %s\n", "pattern", "dead", "data bytes fetched at granule 16/32/64/128");
    for (auto &p : pats) {
        size_t dc = 0;
        for (u8 d : p.dead) dc += d;
        std::printf("%-26s %6.3f | %5zu %5zu %5zu %5zu\n", p.name.c_str(), double(dc) / double(B),
                    data_bytes(p.dead, 16), data_bytes(p.dead, 32), data_bytes(p.dead, 64),
                    data_bytes(p.dead, 128));
    }
    // Discriminating claim: scattered dead blocks save nothing above 16-byte granularity,
    // clustered runs save everything. Verify on a concrete pair.
    std::vector<u8> sc(B), cl(B);
    for (size_t b = 0; b < B; ++b) { sc[b] = (b % 4 == 3) ? 1 : 0; cl[b] = (b % 32 < 8) ? 1 : 0; }
    report(data_bytes(sc, 128) == B * 16 && data_bytes(cl, 128) == (B - B / 4) * 16,
           "clustering_decides_savings_at_128B",
           "scattered=" + std::to_string(data_bytes(sc, 128)) + " clustered=" +
               std::to_string(data_bytes(cl, 128)) + " full=" + std::to_string(B * 16));
    // Alternating (non-adjacent) zeros are the worst case: zero savings at 32B and above.
    std::vector<u8> alt(B);
    for (size_t b = 0; b < B; ++b) alt[b] = (b & 1) ? 1 : 0;
    report(data_bytes(alt, 32) == B * 16, "nonadjacent_zeros_save_nothing_at_32B",
           "fetched=" + std::to_string(data_bytes(alt, 32)) + " full=" + std::to_string(B * 16));
}

void test_break_even() {
    std::printf("\n=== Required block-dead density (no measurements; thresholds only) ===\n");
    // Per-token weight bytes from cycle/public/params.json shapes, BF16 trunk + MXFP4 routed.
    const double MiB = 1048576.0;
    const double dense_w1 = 22528.0 * 5632.0 * 2.0, dense_w2 = dense_w1;
    const double routed_w1 = 7168.0 * (1536.0 / 2 + 1536.0 / 32);
    const double routed_w2 = 1536.0 * (7168.0 / 2 + 7168.0 / 32);
    const double shared_w1 = 7168.0 * 5632.0 * 2.0, shared_w2 = shared_w1;
    const double dense_layer = dense_w1 + dense_w2;
    const double moe_layer = 10.0 * (routed_w1 + routed_w2) + shared_w1 + shared_w2;
    const int N_dense = 40, N_moe = 36; // reading A, see PLAN.md A4
    const double T = N_dense * dense_layer + N_moe * moe_layer;
    const double W2 = N_dense * dense_w2 + N_moe * (10.0 * routed_w2 + shared_w2);
    std::printf("dense layer  %.1f MiB (W2 %.1f)   MoE layer %.1f MiB (W2 %.1f)\n",
                dense_layer / MiB, dense_w2 / MiB, moe_layer / MiB,
                (10.0 * routed_w2 + shared_w2) / MiB);
    std::printf("per committed token, %d dense + %d MoE layers: T=%.0f MiB, W2=%.0f MiB (%.1f%%)\n",
                N_dense, N_moe, T / MiB, W2 / MiB, 100.0 * W2 / T);
    std::printf("hard ceiling: speedup = T/(T - s*W2) <= %.3fx at s=1 (3x is unreachable)\n", T / (T - W2));
    // Required saved fraction of W2 bytes for each target speedup.
    std::printf("\n%-10s %-10s | required block-dead density d at granule G blocks\n", "speedup", "s_needed");
    std::printf("%-10s %-10s | %8s %8s %8s %8s\n", "", "", "G=1(16B)", "G=2(32B)", "G=4(64B)", "G=8(128B)");
    for (double target : {1.05, 1.10, 1.25, 1.50, 2.00}) {
        double s = (1.0 - 1.0 / target) * T / W2;
        if (s > 1.0) { std::printf("%-10.2f %-10.3f | unreachable (s>1)\n", target, s); continue; }
        // MXFP4 can only drop the 16 data bytes of 17; BF16 groups have no scale array.
        double s_mx = s / (16.0 / 17.0);
        std::printf("%-10.2f %-10.3f |", target, s);
        for (int G : {1, 2, 4, 8}) {
            double base = (s_mx > 1.0) ? -1.0 : std::pow(s_mx, 1.0 / G);
            if (base < 0) std::printf(" %8s", "n/a");
            else std::printf(" %8.3f", base);
        }
        std::printf("\n");
    }
    std::printf("(columns are MXFP4; BF16 groups need d = s^(1/G) with no 16/17 factor)\n");
    // Break-even against plan + metadata overhead.
    const double overhead = 0.002; // plan build + 4-byte per-lane mask vs 3808-byte row
    std::printf("\nbreak-even saved fraction s ~= %.4f -> d(G=1)=%.3f d(G=2)=%.3f d(G=8)=%.3f\n",
                overhead, overhead, std::sqrt(overhead), std::pow(overhead, 1.0 / 8.0));
    // Independent-zero baseline.
    std::printf("\nindependent ReLU^2 zeros at p=0.5: dead 32-block = %.3e, dead 8-group = %.3e\n",
                std::pow(0.5, 32), std::pow(0.5, 8));
    std::printf("plan cost: 224 blocks x 32 B of already-resident activation = %zu B, "
                "amortized over %u output rows; one W2 row is 3808 B\n",
                size_t(224 * 32), 1536u);
    std::printf("dot2 single-rounding fallback count (exact3 span>96): %llu\n",
                (unsigned long long)g_dot2_fallback);
}

// ------------------------------------------- order-freedom premise control
void test_reference_is_order_dependent() {
    // If the reference were order-free, bit-exact order preservation would be unnecessary.
    Rng rng(0x0DE2ull);
    const Mode &m = kModes[3];
    size_t diffs = 0, cases = 0;
    for (int it = 0; it < 300; ++it) {
        const size_t B = 224;
        std::vector<MxBlock> w(B);
        for (size_t b = 0; b < B; ++b) {
            w[b].sc = u8(110 + rng.below(20));
            for (int j = 0; j < 16; ++j) w[b].data[j] = u8(rng.next());
        }
        std::vector<u16> act(B * 32);
        for (size_t i = 0; i < act.size(); ++i) act[i] = act_moe(rand_logit(rng));
        std::vector<Group> a(B);
        bool ok = true;
        for (size_t b = 0; b < B; ++b) { a[b] = quantize_group(&act[b * 32]); ok &= a[b].valid; }
        if (!ok) continue;
        const float strict = proj_strict(w, a, 0, m);
        const float fast = proj_fast(w, a, 0, m, Dot2::AccFirst);
        if (!same(strict, fast)) ++diffs;
        ++cases;
    }
    report(diffs > 0, "reference_reductions_are_order_dependent",
           "strict_vs_fast_differ=" + std::to_string(diffs) + "/" + std::to_string(cases) +
               " -> order preservation is mandatory, not optional");
}

} // namespace

int main(int argc, char **argv) {
    bool traffic = true;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--no-traffic") traffic = false;
    test_activation_zero_partition();
    test_reference_is_order_dependent();
    test_masked_exactness();
    test_strict_compaction_is_exact();
    test_exception_semantics();
    test_signed_zero_and_subnormals();
    test_cute_swizzle();
    test_multi_token_tiles();
    if (traffic) { test_clusters_and_traffic(); test_break_even(); }
    std::printf("\n%s checks=%d failures=%d\n", g_fail ? "RESULT: FAIL" : "RESULT: PASS", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
