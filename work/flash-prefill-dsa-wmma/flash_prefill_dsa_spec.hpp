#pragma once
// LD-DEC29: Mistral 5 Flash TP=3 DSA prefill spec, host emulators, fixtures.
// Geometry: H=32 query heads/rank, D=256, K=2048 selected sparse KV entries
// per query token (all H heads share the exact same K/V list per token).
// KV rows match round-aa-cross/dsa_m4_splitk_spec.hpp byte-for-byte:
//   F16      = 2*D f16 K|V                      (1024 B)
//   FP8<256> = 2*D e4m3 + 2 fp32 scales         (520 B)
//   FP8<128> = 2*D e4m3 + 4 fp32 scales         (528 B)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP__)
#define FP_DSA_HD __host__ __device__
#else
#define FP_DSA_HD
#endif

namespace fpdsa {

inline constexpr int H = 32;
inline constexpr int D = 256;
inline constexpr int K = 2048;
inline constexpr int TILE_Q = 16;   // shared-tile rows per list
inline constexpr int N = H;         // one query token (all heads)
inline constexpr float neg_inf = -std::numeric_limits<float>::infinity();
inline constexpr float kScoreScale = 0x1p-4f;  // 1/sqrt(256)

FP_DSA_HD inline uint32_t bits(float x) { return __builtin_bit_cast(uint32_t, x); }
FP_DSA_HD inline float as_float(uint32_t u) { return __builtin_bit_cast(float, u); }
FP_DSA_HD inline float mac(float x, float y, float z) { return __builtin_fmaf(x, y, z); }
FP_DSA_HD inline float add(float x, float y) { return x + y; }
FP_DSA_HD inline float mul(float x, float y) { return x * y; }
FP_DSA_HD inline bool finite_bits(float x) {
    return (bits(x) & 0x7f800000u) != 0x7f800000u;
}

FP_DSA_HD inline float half(uint16_t x) {
    const unsigned e = (x >> 10) & 31u;
    const unsigned m = x & 1023u;
    const unsigned normal = ((e + 112u) << 23) | (m << 13);
    const unsigned sub = bits(float(m) * 0x1p-24f);
    const unsigned special = 0x7f800000u | (m << 13) | (unsigned(m != 0u) << 22);
    const unsigned v = (e == 31u) ? special : ((e == 0u) ? sub : normal);
    return as_float(v | (unsigned(x & 32768u) << 16));
}

FP_DSA_HD inline float e4m3(uint8_t x) {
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

// IEEE binary32 -> binary16 RNE, canonical quiet NaN. Matches gfx1151
// v_cvt_f16_f32 on finite inputs (checked against host probe in tests).
inline uint16_t f32_to_f16_bits(float f) {
    const uint32_t x = bits(f);
    const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        if (ax > 0x7f800000u) return uint16_t(sign | 0x7e00u);
        return uint16_t(sign | 0x7c00u);
    }
    const uint32_t exp = ax >> 23;
    const uint32_t mant = ax & 0x7fffffu;
    if (exp == 0u) return sign;  // f32 subnormal is way below f16 range
    const int he = int(exp) - 127;
    const uint32_t full = mant | 0x800000u;
    if (he >= -14) {
        const uint32_t q0 = full >> 13;
        const uint32_t rem = full & 0x1fffu;
        uint32_t q = q0 + ((rem > 0x1000u || (rem == 0x1000u && (q0 & 1u))) ? 1u : 0u);
        int e2 = he;
        if (q == 0x800u) { q = 0x400u; ++e2; }
        if (e2 > 15) return uint16_t(sign | 0x7c00u);
        return uint16_t(sign | (uint16_t(e2 + 15) << 10) | uint16_t(q & 0x3ffu));
    }
    const int k = -(he + 1);  // value * 2^24 = full / 2^k
    if (k > 24) return sign;
    const uint32_t q0 = full >> k;
    const uint32_t rem = full & ((1u << k) - 1u);
    const uint32_t mid = 1u << (k - 1);
    const uint32_t q = q0 + ((rem > mid || (rem == mid && (q0 & 1u))) ? 1u : 0u);
    return uint16_t(sign | uint16_t(q));
}

FP_DSA_HD inline uint16_t f32_to_f16_bits_fast(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t h;
    asm("v_cvt_f16_f32 %0, %1" : "=v"(h) : "v"(f));
    const uint32_t ax = bits(f) & 0x7fffffffu;
    const uint32_t nanmask = -(unsigned)(ax > 0x7f800000u);
    const uint32_t nanbits = ((bits(f) >> 16) & 0x8000u) | 0x7e00u;
    h = (h & ~nanmask) | (nanbits & nanmask);
    return uint16_t(h & 0xffffu);
#else
    return f32_to_f16_bits(f);
#endif
}

FP_DSA_HD inline float round_f16(float f) { return half(f32_to_f16_bits(f)); }

// Deterministic 1-ulp exp (DS-exact, identical to dsa_m4_splitk_spec.hpp).
// Domain is x <= 0; NaN propagates, x <= -104 underflows to +0.
FP_DSA_HD inline float splitk_exp(float x) {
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

struct Stats { float max, sum; };
struct Factors { float old, next; };
struct State { Stats s{neg_inf, 0.0f}; float out[D]{}; };
static_assert(sizeof(State) == (D + 2) * sizeof(float), "State layout");

FP_DSA_HD inline Factors splitk_step(Stats& s, float score) {
    if ((bits(score) & 0x7fffffffu) >= 0x7f800000u) {
        s.sum = as_float(0x7fc00000u);
        return {1.0f, 0.0f};
    }
    const bool larger = score > s.max;
    const float next_max = larger ? score : s.max;
    const float factor = splitk_exp(add(larger ? s.max : score, -next_max));
    const Factors f = larger ? Factors{factor, 1.0f} : Factors{1.0f, factor};
    s.max = next_max;
    s.sum = mac(s.sum, f.old, f.next);
    return f;
}
FP_DSA_HD inline float splitk_combine(float acc, float v, Factors f) {
    return mac(v, f.next, mul(acc, f.old));
}
FP_DSA_HD inline Factors splitk_join(Stats& a, Stats b) {
    if (!b.sum) return {1.0f, 0.0f};
    if (!a.sum) { a = b; return {0.0f, 1.0f}; }
    const bool larger = b.max > a.max;
    const float x = add(larger ? a.max : b.max, larger ? -b.max : -a.max);
    const float factor = splitk_exp(x);
    const Factors f = larger ? Factors{factor, 1.0f} : Factors{1.0f, factor};
    if (larger) a.max = b.max;
    a.sum = splitk_combine(a.sum, b.sum, f);
    return f;
}
struct F16 {
    static constexpr int blocks = 0;
    static constexpr int block_elems = 0;
    uint16_t data[2 * D];
    FP_DSA_HD float get(int i) const { return half(data[i]); }
};
template <int Block>
struct FP8 {
    static_assert(Block > 0 && D % Block == 0);
    static constexpr int blocks = 2 * D / Block;
    static constexpr int block_elems = Block;
    uint8_t data[2 * D];
    float scale[blocks];
    FP_DSA_HD float get(int i) const { return get(i, scale); }
    FP_DSA_HD float get(int i, const float* scales) const {
        const float s = scales[i / Block];
        return s > 0 && bits(s) < 0x7f800000u ? e4m3(data[i]) * s
                                               : as_float(0x7fc00000u);
    }
};
static_assert(sizeof(F16) == 1024 && sizeof(FP8<256>) == 520 &&
              sizeof(FP8<128>) == 528, "Row byte layouts match dsa spec");

template <class Row>
FP_DSA_HD inline float row_elem(const Row& row, int i) {
    if constexpr (Row::blocks == 0) {
        return half(row.data[i]);
    } else {
        const float s = row.scale[i / Row::block_elems];
        return (s > 0.0f && bits(s) < 0x7f800000u)
                   ? mul(e4m3(row.data[i]), s)
                   : as_float(0x7fc00000u);
    }
}
enum Error : unsigned { ok = 0u, empty = 1u, invalid = 2u, nonfinite = 4u };

// 16-lane DPP tree (ror8, xor1, xor2, ror4), replicated across all 16 lanes.
inline void dpp_reduce16_add(const float p[16], float out[16]) {
    float t1[16], t2[16], t3[16];
    for (int n = 0; n < 16; ++n) t1[n] = add(p[(n - 8) & 15], p[n]);
    for (int n = 0; n < 16; ++n) t2[n] = add(t1[n ^ 1], t1[n]);
    for (int n = 0; n < 16; ++n) t3[n] = add(t2[n ^ 2], t2[n]);
    for (int n = 0; n < 16; ++n) out[n] = add(t3[(n - 4) & 15], t3[n]);
}
inline float dpp_reduce16_add_val(const float p[16]) {
    float o[16];
    dpp_reduce16_add(p, o);
    return o[0];
}
inline void dpp_reduce16_max(const float p[16], float out[16]) {
    float t1[16], t2[16], t3[16];
    for (int n = 0; n < 16; ++n) t1[n] = std::fmax(p[(n - 8) & 15], p[n]);
    for (int n = 0; n < 16; ++n) t2[n] = std::fmax(t1[n ^ 1], t1[n]);
    for (int n = 0; n < 16; ++n) t3[n] = std::fmax(t2[n ^ 2], t2[n]);
    for (int n = 0; n < 16; ++n) out[n] = std::fmax(t3[(n - 4) & 15], t3[n]);
}
inline float dpp_reduce16_max_val(const float p[16]) {
    float o[16];
    dpp_reduce16_max(p, o);
    return o[0];
}

inline const int* list_for(const int* indices, int m, bool shared) {
    return indices + (shared ? (m / TILE_Q) * K : m * K);
}

// Split geometry shared with the GPU kernels: contiguous 16-key blocks.
FP_DSA_HD inline bool split_block_bounds(int n, int S, int s, int& b0, int& b1) {
    if (S < 1 || s < 0 || s >= S || n < 0 || n > K) return false;
    const int nb = (n + 15) / 16;
    b0 = (nb * s) / S;
    b1 = (nb * (s + 1)) / S;
    return true;
}

FP_DSA_HD inline void finalize_head(const Stats& st, const float acc[D],
                                    float* out, unsigned& err) {
    if (st.sum == 0.0f) {
        if (out) for (int d = 0; d < D; ++d) out[d] = 0.0f;
        err |= empty;
        return;
    }
    const float inv = 1.0f / st.sum;
    bool bad = !finite_bits(st.max) || !finite_bits(st.sum);
    for (int d = 0; d < D; ++d) {
        const float v = mul(acc[d], inv);
        if (out) out[d] = v;
        if (!finite_bits(acc[d]) || !finite_bits(v)) bad = true;
    }
    if (bad) err |= nonfinite;
}

// ---------------------------------------------------------------------------
// Arm A emulator: exact DPP lane dot (dsa splitk_dot_lanes order) + serial
// online softmax per key (splitk_step/combine). Bit-matches the DPP kernel.
// ---------------------------------------------------------------------------
template <class Row>
inline unsigned arm_a_emu(const float* q, const Row* kv, int rows,
                          const int* lists, int M, int n, bool shared,
                          float* out) {
    unsigned err = ok;
    if (M < 0 || n < 0 || n > K) return invalid;
    float acc[size_t(H) * D];
    Stats stats[H];
    for (int m = 0; m < M; ++m) {
        const int* list = list_for(lists, m, shared);
        for (int h = 0; h < H; ++h) stats[h] = Stats{neg_inf, 0.0f};
        for (int i = 0; i < H * D; ++i) acc[i] = 0.0f;
        for (int k = 0; k < n; ++k) {
            const int p = list[k];
            if (p == -1) continue;
            if (p < 0 || p >= rows) { err |= invalid; continue; }
            const Row& row = kv[p];
            float kf[D], vf[D];
            for (int d = 0; d < D; ++d) {
                kf[d] = row_elem(row, d);
                vf[d] = row_elem(row, D + d);
            }
            for (int h = 0; h < H; ++h) {
                const float* qh = q + (size_t(m) * H + h) * D;
                float pj[16];
                for (int j = 0; j < 16; ++j) {
                    float a[4];
                    for (int c = 0; c < 4; ++c) {
                        const int d0 = 64 * c + 4 * j;
                        a[c] = mac(qh[d0 + 0], kf[d0 + 0], 0.0f);
                        a[c] = mac(qh[d0 + 1], kf[d0 + 1], a[c]);
                        a[c] = mac(qh[d0 + 2], kf[d0 + 2], a[c]);
                        a[c] = mac(qh[d0 + 3], kf[d0 + 3], a[c]);
                    }
                    pj[j] = add(add(a[0], a[1]), add(a[2], a[3]));
                }
                const float dot = dpp_reduce16_add_val(pj);
                const float score = add(mul(dot, kScoreScale), 0.0f);
                const Factors f = splitk_step(stats[h], score);
                float* ah = acc + size_t(h) * D;
                for (int d = 0; d < D; ++d)
                    ah[d] = splitk_combine(ah[d], vf[d], f);
            }
        }
        for (int h = 0; h < H; ++h) {
            finalize_head(stats[h], acc + size_t(h) * D,
                          out ? out + (size_t(m) * H + h) * D : nullptr, err);
        }
    }
    return err;
}

// ---------------------------------------------------------------------------
// Arm B (WMMA) emulator: 16-key blocks, F16 Q/K/V/P operands, FP32 acc,
// DPP tree online softmax, optional S-way split + deterministic left-fold.
// ---------------------------------------------------------------------------
// Deterministic left-fold merge over S split states (matches merge kernel).
inline unsigned merge_states_emu(const State* states, int S, int M, float* out) {
    if (S < 1 || M < 0) return invalid;
    unsigned err = ok;
    float ac[D];
    for (int idx = 0; idx < M * H; ++idx) {
        Stats a{neg_inf, 0.0f};
        for (int d = 0; d < D; ++d) ac[d] = 0.0f;
        bool bad = false;
        for (int s = 0; s < S; ++s) {
            const State& b = states[size_t(s) * M * H + idx];
            if (b.s.sum == 0.0f && b.s.max == neg_inf) continue;
            if (!(b.s.sum > 0.0f) || !finite_bits(b.s.max) ||
                !finite_bits(b.s.sum)) {
                err |= invalid;
                bad = true;
                break;
            }
            const bool first = !a.sum;
            const Factors f = splitk_join(a, b.s);
            if (first) std::memcpy(ac, b.out, sizeof ac);
            else
                for (int d = 0; d < D; ++d)
                    ac[d] = splitk_combine(ac[d], b.out[d], f);
        }
        if (bad) continue;
        finalize_head(a, ac, out ? out + size_t(idx) * D : nullptr, err);
    }
    return err;
}

template <class Row>
inline unsigned wmma_prefill_emu(const float* q, const Row* kv, int rows,
                                 const int* lists, int M, int n, bool shared,
                                 int S, State* states, float* out) {
    if (S < 1 || M < 0 || n < 0 || n > K) return invalid;
    unsigned err = ok;
    float q16[size_t(H) * D];
    float acc[size_t(H) * D];
    Stats stats[H];
    static_assert(H * D == 8192, "emu acc size");
    float kf[16][D], vf[16][D];
    bool valid[16];

    for (int m = 0; m < M; ++m) {
        const int* list = list_for(lists, m, shared);
        for (int h = 0; h < H; ++h) {
            const float* qh = q + (size_t(m) * H + h) * D;
            for (int d = 0; d < D; ++d) q16[size_t(h) * D + d] = round_f16(qh[d]);
        }
        for (int s = 0; s < S; ++s) {
            int b0 = 0, b1 = 0;
            split_block_bounds(n, S, s, b0, b1);
            for (int h = 0; h < H; ++h) stats[h] = Stats{neg_inf, 0.0f};
            for (int i = 0; i < H * D; ++i) acc[i] = 0.0f;
            for (int b = b0; b < b1; ++b) {
                const int base = b * 16;
                bool any_valid = false;
                for (int k = 0; k < 16; ++k) {
                    const int pos = base + k;
                    const int p = pos < n ? list[pos] : -1;
                    bool okk = false;
                    if (p != -1) {
                        if (p < 0 || p >= rows) err |= invalid;
                        else okk = true;
                    }
                    valid[k] = okk;
                    any_valid = any_valid || okk;
                    if (okk) {
                        const Row& row = kv[p];
                        for (int d = 0; d < D; ++d) {
                            kf[k][d] = round_f16(row_elem(row, d));
                            vf[k][d] = round_f16(row_elem(row, D + d));
                        }
                    } else {
                        for (int d = 0; d < D; ++d) { kf[k][d] = 0.0f; vf[k][d] = 0.0f; }
                    }
                }
                if (!any_valid) continue;
                for (int h = 0; h < H; ++h) {
                    const float* qh = q16 + size_t(h) * D;
                    float sc[16], masked[16], rawsc[16];
                    for (int k = 0; k < 16; ++k) {
                        float dot = 0.0f;
                        for (int d = 0; d < D; ++d) dot = mac(qh[d], kf[k][d], dot);
                        rawsc[k] = add(mul(dot, kScoreScale), 0.0f);
                        sc[k] = rawsc[k];
                    }
                    bool nf = false;
                    for (int k = 0; k < 16; ++k) {
                        if (valid[k] && !finite_bits(sc[k])) nf = true;
                        masked[k] = (valid[k] && finite_bits(sc[k])) ? sc[k] : neg_inf;
                    }
                    float block_max = dpp_reduce16_max_val(masked);
                    Stats& st = stats[h];
                    float* ah = acc + size_t(h) * D;
                    float p16v[16];
                    if (nf) {
                        st.sum = as_float(0x7fc00000u);
                        for (int k = 0; k < 16; ++k) p16v[k] = 0.0f;
                        // alpha = 1: no rescale, no PV contribution
                        for (int k = 0; k < 16; ++k) (void)sc[k];
                    } else {
                        const bool larger = block_max > st.max;
                        const float new_max = larger ? block_max : st.max;
                        const float alpha = splitk_exp(add(st.max, -new_max));
                        float p[16];
                        for (int k = 0; k < 16; ++k) {
                            p[k] = valid[k] ? splitk_exp(add(sc[k], -new_max)) : 0.0f;
                            p16v[k] = half(f32_to_f16_bits(p[k]));
                        }
                        const float sum_p = dpp_reduce16_add_val(p);
                        st.max = new_max;
                        st.sum = mac(st.sum, alpha, sum_p);
                        for (int d = 0; d < D; ++d) {
                            float tile = 0.0f;
                            for (int k = 0; k < 16; ++k)
                                tile = mac(p16v[k], vf[k][d], tile);
                            ah[d] = add(mul(ah[d], alpha), tile);
                        }
                        continue;
                    }
                    // nf path: out unchanged, sum NaN; PV p=0 (0*V: V finite -> 0).
                    for (int d = 0; d < D; ++d) {
                        float tile = 0.0f;
                        for (int k = 0; k < 16; ++k)
                            tile = mac(p16v[k], vf[k][d], tile);
                        ah[d] = add(ah[d], tile);
                    }
                }
            }
            for (int h = 0; h < H; ++h) {
                const int idx = m * H + h;
                if (S == 1) {
                    finalize_head(stats[h], acc + size_t(h) * D,
                                  out ? out + size_t(idx) * D : nullptr, err);
                } else if (states) {
                    State& stt = states[size_t(s) * M * H + idx];
                    stt.s = stats[h];
                    const bool ident = stats[h].sum == 0.0f && stats[h].max == neg_inf;
                    bool bad = !ident && (!finite_bits(stats[h].max) ||
                                          !finite_bits(stats[h].sum));
                    const float* ah = acc + size_t(h) * D;
                    for (int d = 0; d < D; ++d) {
                        stt.out[d] = ah[d];
                        if (!finite_bits(ah[d])) bad = true;
                    }
                    if (bad) err |= nonfinite;
                }
            }
        }
    }
    if (S > 1 && states) err |= merge_states_emu(states, S, M, out);
    return err;
}

// ---------------------------------------------------------------------------
// Uninterrupted serial FP32 / FP64 references over decoded float inputs.
// ---------------------------------------------------------------------------
template <class Row>
inline unsigned serial_ref_fp32(const float* q, const Row* kv, int rows,
                                const int* lists, int M, int n, bool shared,
                                float* out) {
    unsigned err = ok;
    if (M < 0 || n < 0 || n > K) return invalid;
    float acc[size_t(H) * D];
    Stats stats[H];
    for (int m = 0; m < M; ++m) {
        const int* list = list_for(lists, m, shared);
        for (int h = 0; h < H; ++h) stats[h] = Stats{neg_inf, 0.0f};
        for (int i = 0; i < H * D; ++i) acc[i] = 0.0f;
        for (int k = 0; k < n; ++k) {
            const int p = list[k];
            if (p == -1) continue;
            if (p < 0 || p >= rows) { err |= invalid; continue; }
            const Row& row = kv[p];
            float kf[D], vf[D];
            for (int d = 0; d < D; ++d) {
                kf[d] = row_elem(row, d);
                vf[d] = row_elem(row, D + d);
            }
            for (int h = 0; h < H; ++h) {
                const float* qh = q + (size_t(m) * H + h) * D;
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot = mac(qh[d], kf[d], dot);
                const float score = add(mul(dot, kScoreScale), 0.0f);
                const Factors f = splitk_step(stats[h], score);
                float* ah = acc + size_t(h) * D;
                for (int d = 0; d < D; ++d)
                    ah[d] = splitk_combine(ah[d], vf[d], f);
            }
        }
        for (int h = 0; h < H; ++h)
            finalize_head(stats[h], acc + size_t(h) * D,
                          out ? out + (size_t(m) * H + h) * D : nullptr, err);
    }
    return err;
}

template <class Row>
inline unsigned serial_ref_fp64(const float* q, const Row* kv, int rows,
                                const int* lists, int M, int n, bool shared,
                                double* out) {
    unsigned err = ok;
    if (M < 0 || n < 0 || n > K) return invalid;
    double acc[size_t(H) * D];
    double mx[H], sm[H];
    for (int m = 0; m < M; ++m) {
        const int* list = list_for(lists, m, shared);
        for (int h = 0; h < H; ++h) { mx[h] = -INFINITY; sm[h] = 0.0; }
        for (int i = 0; i < H * D; ++i) acc[i] = 0.0;
        for (int k = 0; k < n; ++k) {
            const int p = list[k];
            if (p == -1) continue;
            if (p < 0 || p >= rows) { err |= invalid; continue; }
            const Row& row = kv[p];
            float kf[D], vf[D];
            for (int d = 0; d < D; ++d) {
                kf[d] = row_elem(row, d);
                vf[d] = row_elem(row, D + d);
            }
            for (int h = 0; h < H; ++h) {
                const float* qh = q + (size_t(m) * H + h) * D;
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += double(qh[d]) * double(kf[d]);
                const double score = dot * 0.0625;
                if (!std::isfinite(score)) { sm[h] = NAN; continue; }
                const double old_max = mx[h];
                double* ah = acc + size_t(h) * D;
                if (score > old_max) {
                    const double scale = (old_max == -INFINITY) ? 0.0 : std::exp(old_max - score);
                    for (int d = 0; d < D; ++d) ah[d] *= scale;
                    sm[h] = sm[h] * scale + 1.0;
                    mx[h] = score;
                    for (int d = 0; d < D; ++d) ah[d] += double(vf[d]);
                } else {
                    const double w = std::exp(score - old_max);
                    sm[h] += w;
                    for (int d = 0; d < D; ++d) ah[d] += w * double(vf[d]);
                }
            }
        }
        for (int h = 0; h < H; ++h) {
            double* oh = out ? out + (size_t(m) * H + h) * D : nullptr;
            if (sm[h] == 0.0) {
                if (oh) for (int d = 0; d < D; ++d) oh[d] = 0.0;
                err |= empty;
                continue;
            }
            if (!std::isfinite(mx[h]) || !std::isfinite(sm[h])) err |= nonfinite;
            const double inv = 1.0 / sm[h];
            const double* ah = acc + size_t(h) * D;
            bool bad = !std::isfinite(sm[h]);
            for (int d = 0; d < D; ++d) {
                const double v = ah[d] * inv;
                if (oh) oh[d] = v;
                if (!std::isfinite(ah[d]) || !std::isfinite(v)) bad = true;
            }
            if (bad) err |= nonfinite;
        }
    }
    return err;
}

// ---------------------------------------------------------------------------
// Deterministic fixtures (shared host tests + GPU bench).
// ---------------------------------------------------------------------------
inline uint32_t lcg(uint32_t& s) { return s = s * 1664525u + 1013904223u; }

inline void fill_q_ptr(float* q, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i)
        q[i] = float(int(lcg(s) >> 16) - 32768) * 0x1p-15f;
}
inline void fill_q(std::vector<float>& q, uint32_t seed) {
    fill_q_ptr(q.data(), q.size(), seed);
}

template <class Row>
inline void fill_kv_ptr(Row* kv, int rows, uint32_t seed) {
    uint32_t s = seed;
    for (int r = 0; r < rows; ++r) {
        Row& row = kv[r];
        if constexpr (Row::blocks == 0) {
            for (auto& x : row.data) x = uint16_t(((lcg(s) >> 16) & 0x87ffu) | 0x3800u);
        } else {
            for (auto& x : row.data) x = uint8_t(((lcg(s) >> 24) & 0x9fu) | 0x20u);
            for (auto& sc : row.scale) sc = float((lcg(s) >> 28) + 8u) * 0x1p-5f;
        }
    }
}
template <class Row>
inline void fill_kv(std::vector<Row>& kv, uint32_t seed) {
    fill_kv_ptr<Row>(kv.data(), int(kv.size()), seed);
}

// Unique stride-coprime list; shared repeats one list for 16 rows. Padding
// with -1 when n < K.
inline void fill_indices_ptr(int* idx, int M, int n, int rows, bool shared,
                             uint32_t seed, bool pad_minus1 = false) {
    const int nlists = shared ? (M + TILE_Q - 1) / TILE_Q : M;
    for (size_t i = 0; i < size_t(nlists) * K; ++i) idx[i] = -1;
    uint32_t s = seed;
    for (int l = 0; l < nlists; ++l) {
        const uint32_t base = lcg(s);
        const uint32_t step = (lcg(s) | 1u) % uint32_t(rows ? rows : 1);
        const uint32_t safe_step = (step == 0u) ? 1u : step;
        for (int k = 0; k < n; ++k) {
            if (pad_minus1 && (k & 7) == 7) continue;
            idx[size_t(l) * K + k] = int((base + uint32_t(k) * safe_step) % uint32_t(rows));
        }
    }
}
inline void fill_indices(std::vector<int>& idx, int M, int n, int rows,
                         bool shared, uint32_t seed, bool pad_minus1 = false) {
    const int nlists = shared ? (M + TILE_Q - 1) / TILE_Q : M;
    idx.assign(size_t(nlists) * K, -1);
    fill_indices_ptr(idx.data(), M, n, rows, shared, seed, pad_minus1);
}

inline uint64_t fnv64(const void* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

inline bool parse_u32_strict(const char* s, unsigned lo, unsigned hi,
                             unsigned& out) {
    if (s == nullptr || s[0] == '\0') return false;
    unsigned v = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const unsigned d = static_cast<unsigned>(*p - '0');
        if (d > hi || v > (hi - d) / 10u) return false;
        v = v * 10u + d;
    }
    if (v < lo || v > hi) return false;
    out = v;
    return true;
}

// Sharp-peak fixture: q[h][0] = 16, others 0; row 0 K[0] = 64, rows 1..63
// K[0] = 0.5. Row 0 V = pattern in [1,7], others V = 7. With a single key
// score 64 vs 0.5, softmax output must equal row 0's V within F16 tolerance.
template <class Row>
inline void make_sharp_peak_ptr(float* q, Row* kv, int* idx, int M, int rows) {
    for (size_t i = 0; i < size_t(M) * H * D; ++i) q[i] = 0.0f;
    for (int m = 0; m < M; ++m)
        for (int h = 0; h < H; ++h) q[(size_t(m) * H + h) * D] = 16.0f;
    auto set_elem = [](Row& r, int i, float v) {
        if constexpr (Row::blocks == 0) {
            r.data[i] = f32_to_f16_bits(v);
        } else {
            // e4m3 encode for exact small integers/halves used here.
            int code = 0;
            if (v == 0.0f) code = 0;
            else if (v == 0.5f) code = 0x30;
            else if (v == 1.0f) code = 0x38;
            else if (v == 2.0f) code = 0x40;
            else if (v == 3.0f) code = 0x44;
            else if (v == 4.0f) code = 0x48;
            else if (v == 5.0f) code = 0x4a;
            else if (v == 6.0f) code = 0x4c;
            else if (v == 7.0f) code = 0x4e;
            else if (v == 64.0f) code = 0x68;
            r.data[i] = uint8_t(code);
        }
    };
    for (int r = 0; r < rows; ++r) {
        Row& row = kv[r];
        if constexpr (Row::blocks == 0) {
            for (auto& x : row.data) x = f32_to_f16_bits(0.0f);
        } else {
            for (auto& x : row.data) x = 0;
            for (auto& sc : row.scale) sc = 1.0f;
        }
        set_elem(row, 0, r == 0 ? 64.0f : 0.5f);
        for (int d = 0; d < D; ++d) {
            float v;
            if (r == 0) v = float(1 + ((d + 3) % 7));
            else v = 7.0f;
            set_elem(row, D + d, v);
        }
    }
    for (size_t i = 0; i < size_t(M) * K; ++i) idx[i] = -1;
    for (int m = 0; m < M; ++m) {
        idx[size_t(m) * K] = 0;
        for (int k = 1; k < K; ++k) idx[size_t(m) * K + k] = 1 + (k % (rows - 1));
    }
}
template <class Row>
inline void make_sharp_peak(std::vector<float>& q, std::vector<Row>& kv,
                            std::vector<int>& idx, int M, int rows) {
    q.assign(size_t(M) * H * D, 0.0f);
    kv.resize(rows);
    idx.assign(size_t(M) * K, -1);
    make_sharp_peak_ptr<Row>(q.data(), kv.data(), idx.data(), M, rows);
}

inline double max_abs_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    return m;
}
inline double max_abs_f64(const std::vector<float>& a, const std::vector<double>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::fabs(double(a[i]) - b[i]));
    return m;
}
}  // namespace fpdsa
#undef FP_DSA_HD
