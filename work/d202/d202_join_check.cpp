// D202 joined differential: D186 whole-expert E4M3/E8M0 producer ->
// D168 HMNL mapper -> actual G224 A139 masked reader (rec-slot patched) and
// D183 unmasked dense2, compared word-for-word with independent scalar oracle
// and unchanged dense reference. Host CPU only, strict IEEE flags.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "src/d169_bridge.hpp"
#include "src/d168_mapper.hpp"

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using std::vector;

static u32 fbits(float f) {
    u32 u;
    std::memcpy(&u, &f, 4u);
    return u;
}
static float bitsf(u32 u) {
    float f;
    std::memcpy(&f, &u, 4u);
    return f;
}
static bool is_nan_bits(u32 u) {
    return (u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u;
}
static bool is_nonfinite_bits(u32 u) { return (u & 0x7f800000u) == 0x7f800000u; }

static long g_checks = 0;
static const char* g_ctx = "init";
static void check(bool ok, const char* why) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", g_ctx, why);
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}

struct GuardBuf {
    u8* raw = nullptr;
    size_t size = 0;
    size_t cap = 0;
    GuardBuf() = default;
    GuardBuf(const GuardBuf&) = delete;
    GuardBuf& operator=(const GuardBuf&) = delete;
    GuardBuf(GuardBuf&& o) noexcept : raw(o.raw), size(o.size), cap(o.cap) {
        o.raw = nullptr;
        o.size = 0;
        o.cap = 0;
    }
    GuardBuf& operator=(GuardBuf&& o) noexcept {
        if (this != &o) {
            std::free(raw);
            raw = o.raw;
            size = o.size;
            cap = o.cap;
            o.raw = nullptr;
            o.size = 0;
            o.cap = 0;
        }
        return *this;
    }
    ~GuardBuf() { std::free(raw); }
    void alloc(size_t bytes) {
        std::free(raw);
        raw = nullptr;
        size = bytes;
        cap = ((bytes + 127u) / 128u) * 128u + 128u;
        if (cap < 256u) cap = 256u;
        if (posix_memalign(reinterpret_cast<void**>(&raw), 128u, cap) != 0) {
            std::fprintf(stderr, "alloc fail\n");
            std::exit(2);
        }
        std::memset(raw, 0xA5, cap);
    }
    template <class T>
    T* p() const {
        return reinterpret_cast<T*>(raw);
    }
    bool guard_ok() const {
        for (size_t i = size; i < cap; ++i)
            if (raw[i] != 0xA5u) return false;
        return true;
    }
};

// ---------------------------------------------------------------------------
// Host replay shim (like Q/d168/d168_mapper_test.cpp) for the three actual
// kernel bodies. Staging pass writes __shared__ partial through __syncthreads
// return, second pass completes finish and accumulates status.
// ---------------------------------------------------------------------------
struct Dim {
    unsigned x = 1, y = 1, z = 1;
};
static Dim threadIdx{0, 0, 0}, blockIdx{0, 0, 0}, blockDim{256, 1, 1}, gridDim{1, 1, 1};
static bool g_staging = false;
static int g_mode = 3;
static float h_flush(float x) {
    const u32 u = fbits(x);
    return (u & 0x7fffffffu) < 0x00800000u ? bitsf(u & 0x80000000u) : x;
}
static float h_in(float x) { return (g_mode & 1) ? x : h_flush(x); }
static float h_out(float x) { return (g_mode & 2) ? x : h_flush(x); }
static float h_add(float a, float b) { return h_out(h_in(a) + h_in(b)); }
static float h_mul(float a, float b) { return h_out(h_in(a) * h_in(b)); }
static float h_mac(float a, float b, float c) {
    return h_out(std::fma(h_in(a), h_in(b), h_in(c)));
}
static void atomicOr(u32* p, u32 v) { *p |= v; }

#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do { if (g_staging) return; } while (false)
#define __fadd_rn h_add
#define __fmul_rn h_mul
#define __fmaf_rn h_mac
#include "src/dense_orig.hip"
#include "src/w2_dense2.hip"
#include "src/w2_a139_mask224.hip"
#undef __device__
#undef __forceinline__
#undef __global__
#undef __shared__
#undef __syncthreads
#undef __fadd_rn
#undef __fmul_rn
#undef __fmaf_rn

static constexpr size_t kYMargin = 4;
struct KernelOut {
    u32 err = 0;
    vector<float> y;
};

static KernelOut run_masked(const u8* lay, const u32* masks, const float* act,
                            const float* asc, u32 U_mask, u32 U_lay,
                            const u32* rec, const d169::Shape& sh) {
    KernelOut out;
    const size_t words = size_t(sh.S) * sh.Nw2;
    vector<float> buf(words + 2 * kYMargin, bitsf(0x7fc00001u));
    float* yp = buf.data() + kYMargin;
    blockDim = Dim{256, 1, 1};
    gridDim = Dim{unsigned((sh.Nw2 + 63) / 64), sh.S, 1};
    for (unsigned by = 0; by < sh.S; ++by) {
        for (unsigned bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = Dim{bx, by, 0};
            for (bool first : {true, false}) {
                g_staging = first;
                for (unsigned t = 0; t < 256; ++t) {
                    threadIdx = Dim{t, 0, 0};
                    hm_w2_nm_fast8<224>(lay, masks, act, asc, yp, int(sh.Nw2),
                                        int(sh.G), int(sh.K_live), &out.err,
                                        rec, U_mask, U_lay, sh.S);
                }
            }
        }
    }
    g_staging = false;
    for (size_t i = 0; i < kYMargin; ++i) {
        check(fbits(buf[i]) == 0x7fc00001u &&
                  fbits(buf[words + kYMargin + i]) == 0x7fc00001u,
              "masked y guard sentinel");
    }
    out.y.assign(buf.begin() + kYMargin, buf.begin() + kYMargin + words);
    return out;
}

static KernelOut run_dense2(const u8* lay_slot, const float* act,
                            const float* asc, const d169::Shape& sh) {
    KernelOut out;
    const size_t words = size_t(sh.S) * sh.Nw2;
    vector<float> buf(words + 2 * kYMargin, bitsf(0x7fc00001u));
    float* yp = buf.data() + kYMargin;
    blockDim = Dim{256, 1, 1};
    gridDim = Dim{unsigned((sh.Nw2 + 63) / 64), sh.S, 1};
    for (unsigned by = 0; by < sh.S; ++by) {
        for (unsigned bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = Dim{bx, by, 0};
            for (bool first : {true, false}) {
                g_staging = first;
                for (unsigned t = 0; t < 256; ++t) {
                    threadIdx = Dim{t, 0, 0};
                    hm_w2_dense2<224>(lay_slot, act, asc, yp, int(sh.Nw2),
                                      int(sh.G), int(sh.K_live), &out.err);
                }
            }
        }
    }
    g_staging = false;
    for (size_t i = 0; i < kYMargin; ++i) {
        check(fbits(buf[i]) == 0x7fc00001u &&
                  fbits(buf[words + kYMargin + i]) == 0x7fc00001u,
              "dense2 y guard sentinel");
    }
    out.y.assign(buf.begin() + kYMargin, buf.begin() + kYMargin + words);
    return out;
}

static KernelOut run_dense_orig(const u8* lay_slot, const float* act,
                                const float* asc, const d169::Shape& sh) {
    KernelOut out;
    const size_t words = size_t(sh.S) * sh.Nw2;
    vector<float> buf(words + 2 * kYMargin, bitsf(0x7fc00001u));
    float* yp = buf.data() + kYMargin;
    blockDim = Dim{256, 1, 1};
    gridDim = Dim{unsigned((sh.Nw2 + 127) / 128), sh.S, 1};
    for (unsigned by = 0; by < sh.S; ++by) {
        for (unsigned bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = Dim{bx, by, 0};
            for (bool first : {true, false}) {
                g_staging = first;
                for (unsigned t = 0; t < 256; ++t) {
                    threadIdx = Dim{t, 0, 0};
                    hm_w2_dense<224>(lay_slot, act, asc, yp, int(sh.Nw2),
                                     int(sh.G), int(sh.K_live), &out.err);
                }
            }
        }
    }
    g_staging = false;
    for (size_t i = 0; i < kYMargin; ++i) {
        check(fbits(buf[i]) == 0x7fc00001u &&
                  fbits(buf[words + kYMargin + i]) == 0x7fc00001u,
              "dense y guard sentinel");
    }
    out.y.assign(buf.begin() + kYMargin, buf.begin() + kYMargin + words);
    return out;
}

// ---------------------------------------------------------------------------
// Independent scalar oracle (not calling D186 codec/quantizer/consumer).
// ---------------------------------------------------------------------------
static double oracle_e4m3_mag(int m) {
    const int ex = (m >> 3) & 15;
    const int man = m & 7;
    return ex ? std::ldexp(double(8 + man), ex - 10)
              : std::ldexp(double(man), -9);
}
static u8 oracle_e4m3_encode(float v) {
    const float ax = std::fabs(v);
    const u8 sign = std::signbit(v) ? 0x80u : 0x00u;
    if (!(ax <= 448.0f)) return u8(0x7fu | sign);
    int best = 0;
    float bestd = std::fabs(ax - float(oracle_e4m3_mag(0)));
    for (int m = 1; m <= 126; ++m) {
        const float d = std::fabs(ax - float(oracle_e4m3_mag(m)));
        if (d < bestd || (d == bestd && !(m & 1) && (best & 1))) {
            best = m;
            bestd = d;
        }
    }
    return u8(best | sign);
}
static u32 oracle_e4m3_decode_bits(u8 code) {
    const u32 sign = (u32(code) >> 7u) & 1u;
    const u32 m = u32(code) & 0x7fu;
    if (m == 0x7fu) return 0x7fc00000u;
    if (m == 0u) return sign << 31u;
    return fbits(float(oracle_e4m3_mag(int(m)))) | (sign << 31u);
}
static u16 oracle_bf16_rne(float f) {
    const u32 u = fbits(f);
    if (is_nan_bits(u)) return 0x7fc0u;
    const u32 lsb = (u >> 16u) & 1u;
    return u16((u + 0x7fffu + lsb) >> 16u);
}
static u16 oracle_activation_bf16(float acc) {
    const float clamped =
        float(16.0 * std::tanh(static_cast<double>(acc) / 16.0));
    float relu = bitsf(u32(oracle_bf16_rne(clamped)) << 16u);
    if (!(relu > 0.0f)) relu = std::isnan(relu) ? relu : 0.0f;
    return oracle_bf16_rne(relu * relu);
}
static void oracle_quantize(const u16 bf[32], u32 used, u8& scale,
                            u8 codes[32], float decoded[32], u32& active) {
    active = 0u;
    for (u32 j = 0; j < 32; ++j) {
        codes[j] = 0u;
        decoded[j] = 0.0f;
    }
    float peak = 0.0f;
    for (u32 j = 0; j < used; ++j) {
        const float m = std::fabs(bitsf(u32(bf[j]) << 16u));
        if (peak < m) peak = m;
    }
    const u32 pbits = fbits(peak * (1.0f / 448.0f));
    const u32 exp = (pbits >> 23u) & 0xffu;
    const u32 mant = pbits & 0x7fffffu;
    const bool up = (mant != 0u) && ((exp != 0u) || (mant > 0x400000u));
    const u32 e8 = std::min(exp + (up ? 1u : 0u), 254u);
    scale = u8(e8);
    const float inv = (e8 == 0u) ? 0.0f : bitsf((254u - e8) << 23u);
    for (u32 j = 0; j < used; ++j) {
        const float v0 = bitsf(u32(bf[j]) << 16u) * inv;
        const float lo = (448.0f < v0) ? 448.0f : v0;
        const float v = (lo < -448.0f) ? -448.0f : lo;
        const u8 c = oracle_e4m3_encode(v);
        codes[j] = c;
        decoded[j] = bitsf(oracle_e4m3_decode_bits(c));
        if ((c & 0x7fu) != 0u) active |= (1u << j);
    }
}

static const float kCode[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

static float o_flush(float x) {
    const u32 u = fbits(x);
    return (u & 0x7fffffffu) < 0x00800000u ? bitsf(u & 0x80000000u) : x;
}
static float o_in(float x, int mode) { return (mode & 1) ? x : o_flush(x); }
static float o_out(float x, int mode) { return (mode & 2) ? x : o_flush(x); }
static float o_add(float a, float b, int mode) {
    return o_out(o_in(a, mode) + o_in(b, mode), mode);
}
static float o_mul(float a, float b, int mode) {
    return o_out(o_in(a, mode) * o_in(b, mode), mode);
}
static float o_fma(float a, float b, float c, int mode) {
    return o_out(std::fma(o_in(a, mode), o_in(b, mode), o_in(c, mode)), mode);
}
static bool oracle_asc_ok(float a) {
    const u32 ab = fbits(a);
    if (ab == 0u || ab >= 0x7f800000u) return false;
    return ((ab & 0x7fffffu) == 0u) || ((ab & (ab - 1u)) == 0u);
}

// Independent ordered W2 oracle. use_mask=true mirrors the patched A139 stage
// (skip dead lanes, check mask tails/coverage); false mirrors dense2/dense
// (unconditional all-lane FMA, no mask checks). Returns error OR and expected
// y words (sentinel remains for result-error rows, matching kernel finish).
static u32 oracle_w2(const d169::Shape& sh, const d169::Plan& p, const u8* lay,
                     const u32* masks, const float* act, const float* asc,
                     u32 U_mask, u32 U_lay, const u32* rec, bool use_mask,
                     int mode, vector<float>& y) {
    (void)p;
    const u32 N = sh.Nw2, G = sh.G, K = sh.K_live;
    const size_t ss = ((size_t(N) + 127u) / 128u) * 128u;
    const size_t cs = ((size_t(N) + 255u) / 256u) * 128u;
    const size_t stride = ss + 32u * cs;
    u32 err = 0u;
    y.assign(size_t(sh.S) * N, bitsf(0x7fc00001u));
    for (u32 s = 0; s < sh.S; ++s) {
        const u32 rp = rec[s];
        const u32 rz_r = rp & 0xffffu;
        const u32 rl_r = rp >> 16;
        if (use_mask && (rz_r >= U_mask || rl_r >= U_lay)) err |= 1u;
        const u32 rz = rz_r < U_mask ? rz_r : 0u;
        const u32 rl = (rl_r < U_lay && U_lay > 0u) ? rl_r : 0u;
        const u8* recp = lay + size_t(rl) * (128u + size_t(G) * stride);
        const u8* body = recp + 128u;
        for (u32 n = 0; n < N; ++n) {
            float partial[8]{};
            for (u32 w = 0; w < 8; ++w) {
                float sum = 0.0f;
                for (u32 g = w; g < G; g += 8) {
                    float pv[4]{};
                    bool preserve = false;
                    const size_t sa = size_t(s) * G + g;
                    const size_t ma = size_t(rz) * G + g;
                    const u8* blk = body + size_t(g) * stride;
                    const u8 scb = blk[n];
                    if (scb == 255u) err |= 4u;
                    const float ws = bitsf(scb ? (u32(scb) << 23u) : 0x00400000u);
                    const float ascv = asc[sa];
                    if (!oracle_asc_ok(ascv)) err |= 4u;
                    const u32 used = (g == G - 1u) ? u32(K - 32u * g) : 32u;
                    const u32 valid =
                        (used == 32u) ? 0xffffffffu : ((1u << used) - 1u);
                    u32 mask = 0u;
                    if (use_mask) {
                        mask = masks[ma];
                        if ((mask & ~valid) != 0u) err |= 2u;
                    }
                    const u8* pair = blk + ss + (n >> 1u);
                    for (u32 j = 0; j < 32u; ++j) {
                        const float x = act[size_t(32u) * sa + j];
                        const u32 mag = fbits(x) & 0x7fffffffu;
                        if (mag >= 0x7f800000u || (mag != 0u && j >= used))
                            err |= 2u;
                        bool live = true;
                        if (use_mask) {
                            live = ((mask >> j) & 1u) != 0u;
                            if (mag != 0u && (!live || j >= used)) err |= 2u;
                            preserve |= mag != 0u && mag < (25u << 23u);
                            if (!live && !preserve) continue;
                        }
                        const u8 b = pair[size_t(j) * cs];
                        const u8 nib = (n & 1u) ? u8(b >> 4u) : u8(b & 15u);
                        const u32 q = (j >> 1u) & 3u;
                        pv[q] = o_fma(x, kCode[nib], pv[q], mode);
                    }
                    const float v = o_add(o_add(pv[0], pv[1], mode),
                                          o_add(pv[2], pv[3], mode), mode);
                    const float term =
                        o_mul(o_mul(v, ascv, mode), ws, mode);
                    sum = o_add(sum, term, mode);
                }
                partial[w] = sum;
            }
            float vv[4];
            for (u32 i = 0; i < 4u; ++i)
                vv[i] = o_add(partial[i], partial[i + 4u], mode);
            const float z = o_add(o_add(vv[0], vv[2], mode),
                                  o_add(vv[1], vv[3], mode), mode);
            if ((fbits(z) & 0x7fffffffu) >= 0x7f800000u)
                err |= 8u;
            else
                y[size_t(s) * N + n] = z;
        }
    }
    return err;
}

static u32 h32(u64 a, u64 b, u64 c, u64 d) {
    auto sm = [](u64 x) {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    };
    const u64 z = sm(a + sm(b + sm(c + sm(d))));
    return u32(z ^ (z >> 32));
}

static float palette_val(u32 idx) {
    static const float p[] = {
        10000.0f, 100.0f, 25.0f, 10.0f, 7.0f, 3.0f, 1.0f, 0.5f,
        0.25f, 0.1f, 0.03125f, 0.0009765625f, -0.03125f, -0.5f,
        -1.0f, -10.0f, -100.0f, -10000.0f, -0.0f, 0.0f};
    return p[idx % (sizeof(p) / sizeof(p[0]))];
}

// Full-width synthetic accumulator value. Special groups guarantee 0.03125,
// finite negatives, negative zero, F32 subnormals, BF16 subnormal activation,
// E4M3 subnormal codes, tie-to-zero, E8M0 scale 0 and an all-zero force group.
static float raw_value(u32 s, u32 g, u32 j) {
    if (g == 0u) {
        switch (j) {
            case 0: return 10000.0f;
            case 1: return 0.03125f;
            case 2: return -0.03125f;
            case 3: return -1.0f;
            case 4: return -0.0f;
            case 5: return bitsf(0x36350000u);
            case 6: return -10000.0f;
            case 7: return bitsf(0x00000001u);  // min F32 subnormal
            case 8: return bitsf(0x00400000u);  // 2^-127 subnormal
            case 9: return bitsf(0x80000001u);  // negative subnormal
            case 10: return bitsf(0x80000000u); // -0
            default: return palette_val(h32(s, g, j, 1u));
        }
    }
    if (g == 1u) return (j & 1u) ? -0.03125f : 0.03125f;
    if (g == 2u) return palette_val(1u + h32(s, g, j, 2u) % 10u);
    if (g == 3u) {
        static const float neg[] = {-0.03125f, -1.0f, -10000.0f, -0.0f};
        return neg[j & 3u];
    }
    if (g == 4u) return bitsf(0x1f800000u);  // 2^-64 -> BF16 subnormal act 2^-128
    if (g == 5u) {
        if (j == 0u) return 0.0009765625f;   // 2^-10 -> act 2^-20 peak
        if (j == 1u) return bitsf(0x36350000u);  // act 2^-37 -> E4M3 code 1
        if ((j % 3u) == 0u) return bitsf(0x00000001u);
        if ((j % 3u) == 1u) return -0.03125f;
        return 0.0f;
    }
    if (g == 6u) {
        const u32 r = h32(s, g, j, 6u);
        return ((r >> 31u) ? -1.0f : 1.0f) * palette_val(r & 15u);
    }
    if (g == 7u) {
        static const float neg[] = {-0.03125f, -1.0f, -10000.0f, -0.0f};
        return neg[j & 3u];  // all activation +0, force-only group
    }
    if (g == 223u) {
        if (j == 0u) return 10000.0f;
        if (j == 1u) return 0.03125f;
        if (j == 2u) return -0.03125f;
        if (j == 3u) return bitsf(0x1f800000u);
        return palette_val(h32(s, g, j, 3u));
    }
    const u32 r = h32(s, g, j, 99u);
    if ((r & 63u) == 0u) return bitsf(0x00000001u << ((r >> 8u) & 23u));
    return palette_val(r >> 16u);
}

static void gen_native(u32 e, u32 N, u32 G, vector<u8>& w, vector<u8>& sc,
                       bool competitor) {
    w.assign(size_t(N) * G * 16u, 0u);
    sc.assign(size_t(N) * G, 127u);
    if (competitor) {
        // Row 0, group 0, lane 1 weight code 2 (1.0); all else 0. Mapping:
        // native byte 0 high nibble is k=1. Low/high row pair keeps row1 zero.
        w[0] = 0x20u;
        return;
    }
    for (u32 n = 0; n < N; ++n) {
        for (u32 g = 0; g < G; ++g) {
            const size_t base = (size_t(n) * G + g) * 16u;
            for (u32 b = 0; b < 16u; ++b)
                w[base + b] = u8(h32(e, n, g, b) >> 24);
            const u32 r = h32(e, n, g, 777u);
            u8 s = 127u;
            if ((r % 17u) == 0u) s = u8(120u + ((r >> 8u) % 17u));
            if ((r % 509u) == 1u) s = 0u;
            if ((r % 389u) == 2u) s = u8(1u + ((r >> 16u) % 60u));
            if (g == 7u && n == 3u) {
                s = 254u;
                for (u32 b = 0; b < 16u; ++b) w[base + b] = 0x66u;
            }
            sc[size_t(n) * G + g] = s;
        }
    }
}

struct Witness {
    u64 raw_03125 = 0;
    u64 raw_neg = 0;
    u64 raw_sub = 0;
    u64 raw_negzero = 0;
    u64 bf16_subnormal = 0;
    u64 pre_round_zero = 0;
    u64 tie_scale127 = 0;
    u64 e4m3_subnormal = 0;
    u64 scale_zero = 0;
    u64 scale_non127 = 0;
    u64 force_only_bits = 0;
    u64 producer_words = 0;
};

struct RouteSpec {
    u32 U;
    u32 M;
    u32 top_k;
    vector<int32_t> ids;
    bool competitor;
};

struct Fixture {
    d169::Shape sh{};
    d169::RouteTable rt{};
    d169::ResidentMap map{};
    d169::Plan plan{};
    GuardBuf raw, fs, act, scale, active, force, uni, rec, epoch, perr,
        prod_y, w2err, lay_pub;
    vector<u8> dense_lay;
    vector<float> asc;
    d169::ProduceStats stats{};
    Witness wit{};
    u64 bytes_pack = 0;
    u64 bytes_setup = 0;
    u64 bytes_adapter = 0;
    u64 bytes_validate = 0;
    u64 adapter_scale_errors = 0;
    u64 rec_epoch_errors = 0;
    u64 mask_parity_errors = 0;
    u32 producer_verify_err = 0;
    u64 errors_before_publish = 0;
    size_t logical_live_bytes = 0;
    size_t logical_peak_bytes = 0;
    double t_setup_ms = 0;
    double t_pack_ms = 0;
    double t_produce_ms = 0;
    double t_adapter_ms = 0;
    double t_masked_ms = 0;
    double t_dense2_ms = 0;
    double t_dense_ms = 0;
    double t_oracle_ms = 0;

    d169::Bufs bufs() const {
        return d169::Bufs{raw.raw, fs.raw, act.raw, scale.raw, active.raw,
                          force.raw, uni.raw, rec.raw, epoch.raw, perr.p<u32>(),
                          lay_pub.raw, prod_y.raw, w2err.p<u32>()};
    }
};

struct Time {
    using C = std::chrono::steady_clock;
    static double ms(C::time_point a, C::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
};

static void build_records(Fixture& f, const RouteSpec& spec, bool do_force) {
    const u32 N = f.sh.Nw2, G = f.sh.G;
    const u32 Rlay = f.sh.Rlay;
    const size_t recb = f.sh.rec_bytes;
    vector<u8> stage(size_t(Rlay) * recb);
    vector<u8> native_w(size_t(N) * G * 16u);
    vector<u8> native_s(size_t(N) * G);
    vector<u8> check_w(size_t(N) * G * 16u);
    vector<u8> check_s(size_t(N) * G);
    hm_d168::ShardMapper mapper(224u);
    const hm_d168::ShardSpec sspec{0u, 0u, G, f.sh.K_live};
    const auto t0 = Time::C::now();
    for (u32 e = 0; e < Rlay; ++e) {
        gen_native(e, N, G, native_w, native_s, spec.competitor);
        hm_d168::NativeView view{native_w.data(), native_s.data(),
                                 native_w.size(), native_s.size(), N, G};
        vector<u8> rec;
        std::string err;
        check(mapper.map_shard(view, sspec, G, rec, err),
              "D168 map_shard whole expert");
        check(rec.size() == recb, "D168 record bytes");
        check(hm_d168::validate_panel(rec, 0, int(N), int(G), int(f.sh.K_live),
                                      224u, true, err),
              "D168 deep validate staged record");
        f.bytes_pack += native_w.size() + native_s.size() + rec.size();
        f.bytes_validate += size_t(2) * (rec.size() - 128u);
        hm_d168::MutableNativeView mview{check_w.data(), check_s.data(),
                                         check_w.size(), check_s.size(), N, G};
        check(mapper.unmap_shard(rec, mview, G, sspec, err),
              "D168 unmap staged record");
        check(std::memcmp(check_w.data(), native_w.data(), native_w.size()) == 0 &&
                  std::memcmp(check_s.data(), native_s.data(), native_s.size()) == 0,
              "D168 exact inverse");
        f.bytes_validate += size_t(3) * (rec.size() - 128u) + check_w.size() +
                            check_s.size();
        std::memcpy(stage.data() + size_t(e) * recb, rec.data(), recb);
        f.bytes_pack += size_t(2) * recb;  // staging copy read + write
    }
    const auto t1 = Time::C::now();
    f.t_pack_ms = Time::ms(t0, t1);
    // Publish staged records only after every record deep-validated and inverted.
    f.lay_pub.alloc(stage.size());
    std::memcpy(f.lay_pub.raw, stage.data(), stage.size());
    f.bytes_pack += size_t(2) * stage.size();  // publish read + write
    vector<u8>().swap(stage);
    f.logical_peak_bytes = std::max(
        f.logical_peak_bytes,
        f.lay_pub.size + f.lay_pub.size + native_w.size() + native_s.size() +
            check_w.size() + check_s.size());
    // Load-time force mask precompute from published HMNL records.
    u64 fbytes = 0;
    const auto tf0 = Time::C::now();
    if (do_force) {
        f.fs.alloc(size_t(Rlay) * G * 4u);
        check(d169::force_from_hmnl(f.lay_pub.raw, Rlay, N, G, f.fs.p<u32>(),
                                    &fbytes),
              "D186 force_from_hmnl whole records");
    }
    const auto tf1 = Time::C::now();
    f.t_setup_ms += Time::ms(tf0, tf1);
    f.bytes_setup += fbytes;
}

static Fixture build_fixture(const RouteSpec& spec, bool do_produce = true) {
    Fixture f;
    const u32 num_experts = 512u;
    const u32 Rlay = spec.U;
    const auto ts0 = Time::C::now();
    check(d169::build_route_table(spec.ids.data(), spec.M, spec.top_k, num_experts,
                                  f.rt) == d169::kOk,
          "build_route_table");
    check(f.rt.U == spec.U, "route U matches");
    d169::identity_resident_map(num_experts, Rlay, f.map);
    check(d169::make_shape(d169::kWholeNw1, d169::kWholeKw1, d169::kWholeNw2,
                           spec.M, spec.top_k, num_experts, spec.U, Rlay, f.sh) ==
              d169::kOk,
          "make_shape whole expert");
    check(d169::plan_slots(f.sh, f.rt, f.map, f.plan, 1u) == d169::kOk,
          "plan_slots");
    const auto ts1 = Time::C::now();
    f.t_setup_ms += Time::ms(ts0, ts1);
    build_records(f, spec, do_produce);
    f.logical_peak_bytes =
        std::max(f.logical_peak_bytes, f.lay_pub.size + f.fs.size);
    if (!do_produce) {
        f.logical_live_bytes = f.lay_pub.size + f.fs.size;
        return f;
    }

    const auto ts2 = Time::C::now();
    const u32 S = f.sh.S, Nw1 = f.sh.Nw1, Nw2 = f.sh.Nw2, G = f.sh.G;
    const u32 U = f.sh.U;
    f.raw.alloc(size_t(S) * Nw1 * 4u);
    f.act.alloc(size_t(S) * Nw1 * 4u);
    f.scale.alloc(size_t(S) * G * sizeof(d169::E8M0Scale));
    f.active.alloc(size_t(U) * G * 4u);
    f.force.alloc(size_t(U) * G * 4u);
    f.uni.alloc(size_t(U) * G * 4u);
    f.rec.alloc(size_t(S) * 4u);
    f.epoch.alloc(size_t(S) * 4u);
    f.perr.alloc(4u);
    f.prod_y.alloc(size_t(S) * Nw2 * 4u);
    f.w2err.alloc(4u);
    float* raws = f.raw.p<float>();
    for (u32 s = 0; s < S; ++s)
        for (u32 g = 0; g < G; ++g)
            for (u32 j = 0; j < 32u; ++j)
                raws[size_t(s) * Nw1 + size_t(g) * 32u + j] = raw_value(s, g, j);
    // Raw input is synthetic and cached in the harness; its logical bytes were
    // allocated above and are counted in producer input accounting.
    const auto ts3 = Time::C::now();
    f.t_setup_ms += Time::ms(ts2, ts3);
    f.bytes_setup += size_t(S) * Nw1 * 4u;
    {
        d169::Bufs b = f.bufs();
        const auto tp0 = Time::C::now();
        const u32 pe = d169::produce_bridge(f.sh, f.plan, b, &f.stats, true);
        const auto tp1 = Time::C::now();
        f.t_produce_ms = Time::ms(tp0, tp1);
        check(pe == d169::kOk, "D186 produce_bridge");
        check(*f.perr.p<u32>() == d169::kProdOk, "producer prod_err");
        check(f.raw.guard_ok() && f.fs.guard_ok() && f.act.guard_ok() &&
                  f.scale.guard_ok() && f.active.guard_ok() &&
                  f.force.guard_ok() && f.uni.guard_ok() && f.rec.guard_ok() &&
                  f.epoch.guard_ok() && f.perr.guard_ok() &&
                  f.prod_y.guard_ok() && f.w2err.guard_ok(),
              "producer buffer guards");
        const u32 ve = d169::validate_bridge(f.sh, f.plan, b, true, true);
        f.producer_verify_err = ve;
        check(ve == d169::kOk, "verify_bridge_outputs clean");
        f.bytes_validate += size_t(S) * Nw1 * 4u + size_t(U) * G * 12u;
    }
    // Producer stats parity with derived formulas.
    check(f.stats.slots_active == S && f.stats.slots_skipped == 0 &&
              f.stats.raw_bytes == size_t(S) * Nw1 * 4u &&
              f.stats.act_bytes == size_t(S) * Nw1 * 4u &&
              f.stats.scale_bytes == size_t(S) * G &&
              f.stats.mask_bytes == size_t(U) * G * 12u &&
              f.stats.mask_words_written == size_t(3) * U * G &&
              f.stats.force_words_read == size_t(U) * G &&
              f.stats.groups == size_t(U) * G,
          "producer stats accounting");

    // Independent producer oracle over raw + packed lay + force.
    const auto to0 = Time::C::now();
    vector<u8> oscale(size_t(S) * G);
    vector<u32> oactive(size_t(U) * G, 0u);
    vector<u32> oforce(size_t(Rlay) * G, 0u);
    for (u32 e = 0; e < Rlay; ++e) {
        const u8* recp = f.lay_pub.raw + size_t(e) * f.sh.rec_bytes;
        u64 fb = 0;
        // Independent force scan (same mathematical contract, separate loop).
        const u32 N = Nw2;
        const size_t ss = ((size_t(N) + 127u) / 128u) * 128u;
        const size_t cs = ((size_t(N) + 255u) / 256u) * 128u;
        const size_t stride = ss + 32u * cs;
        for (u32 g = 0; g < G; ++g) {
            const u8* blk = recp + 128u + size_t(g) * stride;
            u32 word = 0u;
            for (u32 n = 0; n < N; ++n) {
                const u8 scb = blk[n];
                const float ws =
                    bitsf(scb ? (u32(scb) << 23u) : 0x00400000u);
                const u8* pair = blk + ss + (n >> 1u);
                for (u32 j = 0; j < 32u; ++j) {
                    const u8 b = pair[size_t(j) * cs];
                    const u8 nib = (n & 1u) ? u8(b >> 4u) : u8(b & 15u);
                    volatile float a = kCode[nib];
                    volatile float bb = ws;
                    const float pr = a * bb;
                    if (is_nonfinite_bits(fbits(pr))) word |= (1u << j);
                }
            }
            oforce[size_t(e) * G + g] = word;
            fb += u64(N) * 17u;
        }
        f.bytes_validate += fb;
    }
    for (u32 s = 0; s < S; ++s) {
        const d169::SlotPlan& sp = f.plan.slot[s];
        check(sp.active, "fixture slot active");
        const u32 z = sp.route_z;
        for (u32 g = 0; g < G; ++g) {
            u16 obf[32];
            const u32 used =
                (g == G - 1u) ? (f.sh.K_live - 32u * g) : 32u;
            for (u32 j = 0; j < 32u; ++j) {
                if (j < used) {
                    const float rv = f.raw.p<float>()[size_t(s) * Nw1 +
                                                       size_t(g) * 32u + j];
                    const u32 rb = fbits(rv);
                    if (rb == fbits(0.03125f)) f.wit.raw_03125++;
                    if (rv < 0.0f) f.wit.raw_neg++;
                    if (rb == 0x80000000u) f.wit.raw_negzero++;
                    if ((rb & 0x7f800000u) == 0u && (rb & 0x007fffffu) != 0u)
                        f.wit.raw_sub++;
                    obf[j] = oracle_activation_bf16(rv);
                    if ((obf[j] & 0x7f80u) == 0u && (obf[j] & 0x7fu) != 0u)
                        f.wit.bf16_subnormal++;
                } else {
                    obf[j] = 0u;
                }
            }
            u8 osc = 0u;
            u8 ocodes[32];
            float odec[32];
            u32 oact = 0u;
            oracle_quantize(obf, used, osc, ocodes, odec, oact);
            if (osc == 0u) f.wit.scale_zero++;
            if (osc != 127u) f.wit.scale_non127++;
            for (u32 j = 0; j < used; ++j) {
                const u8 cm = ocodes[j] & 0x7fu;
                if ((cm & 0x78u) == 0u && (cm & 7u) != 0u)
                    f.wit.e4m3_subnormal++;
                const u16 bv = obf[j];
                const bool bf_nonzero = (bv & 0x7fffu) != 0u;
                if (bf_nonzero && cm == 0u) {
                    f.wit.pre_round_zero++;
                    if (osc == 127u) f.wit.tie_scale127++;
                }
            }
            // Compare producer outputs to independent oracle.
            f.wit.producer_words++;
            check(f.scale.p<d169::E8M0Scale>()[size_t(s) * G + g].code == osc,
                  "producer scale parity");
            for (u32 j = 0; j < 32u; ++j) {
                f.wit.producer_words++;
                check(fbits(f.act.p<float>()[size_t(s) * Nw1 +
                                              size_t(g) * 32u + j]) ==
                          fbits(odec[j]),
                      "producer act parity");
            }
            check((f.scale.p<d169::E8M0Scale>()[size_t(s) * G + g].code <= 254u),
                  "producer typed scale valid");
            oactive[size_t(z) * G + g] |= oact;
        }
        if (f.rec.p<u32>()[s] != f.plan.rec[s]) f.rec_epoch_errors++;
        if (f.epoch.p<u32>()[s] != f.plan.epoch) f.rec_epoch_errors++;
        check(f.rec.p<u32>()[s] == f.plan.rec[s], "producer rec parity");
        check(f.epoch.p<u32>()[s] == f.plan.epoch, "producer epoch parity");
        f.wit.producer_words += 2;
    }
    for (u32 z = 0; z < U; ++z) {
        const u32 eid = u32(f.rt.entries[z].expert_id);
        const u32 rl = f.map.record[eid];
        for (u32 g = 0; g < G; ++g) {
            const u32 oa = oactive[size_t(z) * G + g];
            const u32 of = oforce[size_t(rl) * G + g];
            f.wit.producer_words += 4;
            if (f.active.p<u32>()[size_t(z) * G + g] != oa)
                f.mask_parity_errors++;
            if (f.force.p<u32>()[size_t(z) * G + g] != of)
                f.mask_parity_errors++;
            if (f.uni.p<u32>()[size_t(z) * G + g] != (oa | of))
                f.mask_parity_errors++;
            if (f.fs.p<u32>()[size_t(rl) * G + g] != of)
                f.mask_parity_errors++;
            check(f.active.p<u32>()[size_t(z) * G + g] == oa,
                  "producer active mask parity");
            check(f.force.p<u32>()[size_t(z) * G + g] == of,
                  "producer force mask parity");
            check(f.uni.p<u32>()[size_t(z) * G + g] == (oa | of),
                  "producer union parity");
            check(f.fs.p<u32>()[size_t(rl) * G + g] == of,
                  "force_static parity");
            f.wit.force_only_bits +=
                u32(__builtin_popcount(f.force.p<u32>()[size_t(z) * G + g] &
                                       ~f.active.p<u32>()[size_t(z) * G + g]));
        }
    }
    const auto to1 = Time::C::now();
    f.t_oracle_ms += Time::ms(to0, to1);
    check(f.wit.raw_03125 > 0u && f.wit.raw_neg > 0u && f.wit.raw_sub > 0u &&
              f.wit.raw_negzero > 0u && f.wit.bf16_subnormal > 0u &&
              f.wit.pre_round_zero > 0u && f.wit.tie_scale127 > 0u &&
              f.wit.e4m3_subnormal > 0u && f.wit.scale_zero > 0u &&
              f.wit.scale_non127 > 0u &&
              (spec.competitor || f.wit.force_only_bits > 0u),
          "required special witnesses present");

    // Exact native adapter: typed E8M0Scale bytes -> float asc, and slot-major
    // lay copy for unmasked dense2/dense (no rec indirection in those kernels).
    const auto ta0 = Time::C::now();
    f.asc.resize(size_t(S) * G);
    for (u32 s = 0; s < S; ++s) {
        for (u32 g = 0; g < G; ++g) {
            const d169::E8M0Scale sc =
                f.scale.p<d169::E8M0Scale>()[size_t(s) * G + g];
            if (sc.code > 254u) f.adapter_scale_errors++;
            check(sc.code <= 254u, "adapter rejects scale code 255");
            const float a = d169::e8m0_to_a139_asc(sc);
            if (!d169::is_a139_asc(a)) f.adapter_scale_errors++;
            check(d169::is_a139_asc(a), "adapter exact float asc valid");
            f.asc[size_t(s) * G + g] = a;
        }
    }
    f.bytes_adapter += size_t(S) * G + size_t(S) * G * 4u;
    f.dense_lay.resize(size_t(S) * f.sh.rec_bytes);
    for (u32 s = 0; s < S; ++s) {
        const u32 rl = d169::rec_record(f.rec.p<u32>()[s]);
        check(rl < Rlay, "dense slot record in range");
        check(f.plan.slot[s].route_z < U, "dense slot route in range");
        std::memcpy(f.dense_lay.data() + size_t(s) * f.sh.rec_bytes,
                    f.lay_pub.raw + size_t(rl) * f.sh.rec_bytes,
                    f.sh.rec_bytes);
    }
    f.bytes_adapter += size_t(2) * f.dense_lay.size();
    const auto ta1 = Time::C::now();
    f.t_adapter_ms = Time::ms(ta0, ta1);
    f.errors_before_publish = f.producer_verify_err + f.adapter_scale_errors +
                              f.rec_epoch_errors + f.mask_parity_errors;
    check(f.errors_before_publish == 0u, "zero errors before publish");
    f.logical_live_bytes = f.raw.size + f.act.size + f.scale.size +
                           f.active.size + f.force.size + f.uni.size +
                           f.rec.size + f.epoch.size + f.perr.size +
                           f.prod_y.size + f.w2err.size + f.asc.size() * 4u +
                           f.dense_lay.size() + f.fs.size + f.lay_pub.size;
    f.logical_peak_bytes = std::max(f.logical_peak_bytes, f.logical_live_bytes);
    return f;
}

// Bit-exact comparison of every output word. Returns mismatch count and records
// the first mismatch for falsifier evidence.
static u64 compare_status(u32 a, u32 b, const char* tag, bool& failed,
                          bool report = true) {
    if (a == b) return 0u;
    if (report) {
        std::printf("MISMATCH first_status_mismatch tag=%s a=%u b=%u\n",
                    tag, a, b);
    }
    failed = true;
    return 1u;
}

static u64 compare_words(const vector<float>& a, const vector<float>& b,
                         const char* tag, size_t words, bool& failed,
                         bool report = true) {
    u64 bad = 0;
    for (size_t i = 0; i < words; ++i) {
        if (fbits(a[i]) != fbits(b[i])) {
            if (bad == 0 && report) {
                std::printf("MISMATCH first_mismatch tag=%s word=%zu "
                            "a=0x%08x b=0x%08x\n",
                            tag, i, fbits(a[i]), fbits(b[i]));
            }
            ++bad;
            failed = true;
        }
    }
    return bad;
}

static void run_fixture_mode(Fixture& f, int mode, u64& words_compared) {
    char ctx[128];
    std::snprintf(ctx, sizeof ctx, "U=%u mode=%d", f.sh.U, mode);
    g_ctx = ctx;
    g_mode = mode;
    const size_t words = size_t(f.sh.S) * f.sh.Nw2;
    const auto tm0 = Time::C::now();
    KernelOut km = run_masked(f.lay_pub.raw, f.uni.p<u32>(),
                              f.act.p<float>(), f.asc.data(), f.sh.U, f.sh.Rlay,
                              f.rec.p<u32>(), f.sh);
    const auto tm1 = Time::C::now();
    f.t_masked_ms += Time::ms(tm0, tm1);
    KernelOut kd2 = run_dense2(f.dense_lay.data(), f.act.p<float>(),
                               f.asc.data(), f.sh);
    const auto tm2 = Time::C::now();
    f.t_dense2_ms += Time::ms(tm1, tm2);
    KernelOut kd = run_dense_orig(f.dense_lay.data(), f.act.p<float>(),
                                  f.asc.data(), f.sh);
    const auto tm3 = Time::C::now();
    f.t_dense_ms += Time::ms(tm2, tm3);
    vector<float> oy;
    const auto to0 = Time::C::now();
    const u32 oerr = oracle_w2(f.sh, f.plan, f.lay_pub.raw, f.uni.p<u32>(),
                               f.act.p<float>(), f.asc.data(), f.sh.U, f.sh.Rlay,
                               f.rec.p<u32>(), false, mode, oy);
    const auto to1 = Time::C::now();
    f.t_oracle_ms += Time::ms(to0, to1);
    check(km.err == 0u && kd2.err == 0u && kd.err == 0u && oerr == 0u,
          "clean fixture kernel/oracle status zero");
    bool failed = false;
    const u64 m1 = compare_words(km.y, oy, "masked_vs_oracle", words, failed);
    const u64 m2 = compare_words(kd2.y, oy, "dense2_vs_oracle", words, failed);
    const u64 m3 = compare_words(kd.y, oy, "dense_orig_vs_oracle", words, failed);
    const u64 m4 = compare_words(km.y, kd2.y, "masked_vs_dense2", words, failed);
    check(!failed && m1 == 0 && m2 == 0 && m3 == 0 && m4 == 0,
          "every output word matches oracle and dense reference");
    words_compared += words;
    std::printf("FIXTURE U=%u M=%u top_k=%u S=%u Rlay=%llu mode=%d words=%zu "
                "err=masked:0,dense2:0,dense:0,oracle:0 mismatches=0\n",
                f.sh.U, f.sh.M, f.sh.top_k, f.sh.S,
                (unsigned long long)f.sh.Rlay, mode, words);
}

static void print_fixture_accounting(const Fixture& f) {
    std::printf("ACCOUNT U=%u S=%u Rlay=%u bytes_setup=%llu bytes_pack=%llu "
                "bytes_validate=%llu bytes_adapter=%llu logical_live=%zu "
                "logical_peak=%zu adapter_asc=%zu adapter_dense_lay=%zu\n",
                f.sh.U, f.sh.S, f.sh.Rlay,
                (unsigned long long)f.bytes_setup,
                (unsigned long long)f.bytes_pack,
                (unsigned long long)f.bytes_validate,
                (unsigned long long)f.bytes_adapter, f.logical_live_bytes,
                f.logical_peak_bytes, f.asc.size() * 4u, f.dense_lay.size());
    std::printf("PRODUCER_STATS U=%u raw_bytes=%llu act_bytes=%llu "
                "scale_bytes=%llu mask_bytes=%llu rec_writes=%llu "
                "force_words=%llu groups=%llu\n",
                f.sh.U, (unsigned long long)f.stats.raw_bytes,
                (unsigned long long)f.stats.act_bytes,
                (unsigned long long)f.stats.scale_bytes,
                (unsigned long long)f.stats.mask_bytes,
                (unsigned long long)f.stats.rec_writes,
                (unsigned long long)f.stats.force_words_read,
                (unsigned long long)f.stats.groups);
    std::printf("VALIDATE U=%u errors_before_publish=%llu producer_verify=%u "
                "adapter_scale=%llu rec_epoch=%llu mask_parity=%llu "
                "record_deep_failures=0\n",
                f.sh.U, (unsigned long long)f.errors_before_publish,
                f.producer_verify_err,
                (unsigned long long)f.adapter_scale_errors,
                (unsigned long long)f.rec_epoch_errors,
                (unsigned long long)f.mask_parity_errors);
    std::printf("WITNESS U=%u raw03125=%llu raw_neg=%llu raw_sub=%llu "
                "raw_negzero=%llu bf16_subnormal=%llu pre_round_zero=%llu "
                "tie_scale127=%llu e4m3_subnormal=%llu scale_zero=%llu "
                "scale_non127=%llu force_only_bits=%llu producer_words=%llu\n",
                f.sh.U, (unsigned long long)f.wit.raw_03125,
                (unsigned long long)f.wit.raw_neg,
                (unsigned long long)f.wit.raw_sub,
                (unsigned long long)f.wit.raw_negzero,
                (unsigned long long)f.wit.bf16_subnormal,
                (unsigned long long)f.wit.pre_round_zero,
                (unsigned long long)f.wit.tie_scale127,
                (unsigned long long)f.wit.e4m3_subnormal,
                (unsigned long long)f.wit.scale_zero,
                (unsigned long long)f.wit.scale_non127,
                (unsigned long long)f.wit.force_only_bits,
                (unsigned long long)f.wit.producer_words);
    check(f.logical_peak_bytes <= 450ull * 1024ull * 1024ull,
          "logical peak under 450 MiB");
}

static void print_fixture_time(const Fixture& f) {
    std::printf("TIME_MS U=%u setup=%.2f pack=%.2f produce=%.2f adapter=%.2f "
                "masked=%.2f dense2=%.2f dense=%.2f oracle=%.2f\n",
                f.sh.U, f.t_setup_ms, f.t_pack_ms, f.t_produce_ms,
                f.t_adapter_ms, f.t_masked_ms, f.t_dense2_ms, f.t_dense_ms,
                f.t_oracle_ms);
}

// ---------------------------------------------------------------------------
// Negative controls and competitor pre-rounded mask.
// ---------------------------------------------------------------------------
static Fixture make_neg_fixture(bool competitor) {
    RouteSpec spec{};
    spec.U = 1u;
    spec.M = 1u;
    spec.top_k = 1u;
    spec.ids = {0};
    spec.competitor = competitor;
    return build_fixture(spec, true);
}

static void negative_controls(const Fixture& clean2) {
    // 1. Stale mask: extra bit at post-E4M3 zero lane, then cleared live bit.
    Fixture n = make_neg_fixture(false);
    {
        g_ctx = "poison_stale_mask_extra";
        g_mode = 3;
        d169::Bufs mutated = n.bufs();
        GuardBuf uni_bad;
        uni_bad.alloc(n.uni.size);
        std::memcpy(uni_bad.raw, n.uni.raw, n.uni.size);
        mutated.union_mask = uni_bad.raw;
        // Find a lane with act=0 and force=0 in route 0 group 0.
        u32 badg = 0xffffffffu, badj = 0xffffffffu;
        for (u32 g = 0; g < n.sh.G && badj == 0xffffffffu; ++g) {
            for (u32 j = 0; j < 32u && badj == 0xffffffffu; ++j) {
                if (fbits(n.act.p<float>()[size_t(g) * 32u + j]) != 0u) continue;
                if (((n.active.p<u32>()[g] | n.force.p<u32>()[g]) >> j) & 1u)
                    continue;
                badg = g;
                badj = j;
            }
        }
        check(badg != 0xffffffffu && badj != 0xffffffffu,
              "found post-E4M3 zero stale lane");
        u32* ub = uni_bad.p<u32>();
        ub[size_t(badg)] |= (1u << badj);
        const u32 pe = d169::verify_bridge_outputs(n.sh, n.plan, mutated, true);
        check((pe & d169::kData) != 0u, "stale extra mask caught pre-publish");
        const u32 oldmask_save = n.uni.p<u32>()[badg];
        n.uni.p<u32>()[badg] |= (1u << badj);
        const u32 ke = run_masked(n.lay_pub.raw, n.uni.p<u32>(),
                                  n.act.p<float>(), n.asc.data(), n.sh.U,
                                  n.sh.Rlay, n.rec.p<u32>(), n.sh).err;
        n.uni.p<u32>()[badg] = oldmask_save;
        check(ke == 0u, "conservative stale mask kernel clean but rejected");
        std::printf("NEG_STALE_MASK_EXTRA g=%u j=%u pre_publish_err=%u "
                    "kernel_err=%u kernel_clean_rejected=1\n",
                    badg, badj, pe, ke);
    }
    {
        g_ctx = "poison_stale_mask_clear";
        g_mode = 3;
        d169::Bufs mutated = n.bufs();
        GuardBuf uni_bad;
        uni_bad.alloc(n.uni.size);
        std::memcpy(uni_bad.raw, n.uni.raw, n.uni.size);
        mutated.union_mask = uni_bad.raw;
        u32 badg = 0xffffffffu, badj = 0xffffffffu;
        for (u32 g = 0; g < n.sh.G && badg == 0xffffffffu; ++g)
            for (u32 j = 0; j < 32u && badg == 0xffffffffu; ++j)
                if ((fbits(n.act.p<float>()[size_t(g) * 32u + j]) & 0x7fffffffu) != 0u &&
                    ((n.uni.p<u32>()[g] >> j) & 1u)) {
                    badg = g;
                    badj = j;
                }
        check(badg != 0xffffffffu && badj != 0xffffffffu,
              "found live act/mask lane");
        u32* ub = uni_bad.p<u32>();
        ub[badg] &= ~(1u << badj);
        const u32 pe = d169::verify_bridge_outputs(n.sh, n.plan, mutated, true);
        check((pe & d169::kData) != 0u, "cleared live mask caught pre-publish");
        const u32 save = n.uni.p<u32>()[badg];
        n.uni.p<u32>()[badg] &= ~(1u << badj);
        KernelOut km = run_masked(n.lay_pub.raw, n.uni.p<u32>(),
                                  n.act.p<float>(), n.asc.data(), n.sh.U,
                                  n.sh.Rlay, n.rec.p<u32>(), n.sh);
        n.uni.p<u32>()[badg] = save;
        check((km.err & 2u) != 0u, "cleared live mask kernel activity error");
        std::printf("NEG_STALE_MASK_CLEAR g=%u j=%u pre_publish_err=%u "
                    "kernel_err=%u activity=1\n",
                    badg, badj, pe, km.err);
    }
    // 2. Inactive-group scale poison (group 3 all-zero activation).
    {
        g_ctx = "poison_inactive_scale";
        g_mode = 3;
        u32 g0 = 3u;
        check((n.act.p<float>()[size_t(g0) * 32u] == 0.0f) &&
                  (n.uni.p<u32>()[g0] == 0u) &&
                  (n.scale.p<d169::E8M0Scale>()[g0].code == 0u),
              "inactive group fixture");
        // Typed scale 255 caught by D186 verifier and adapter.
        GuardBuf scale_bad;
        scale_bad.alloc(n.scale.size);
        std::memcpy(scale_bad.raw, n.scale.raw, n.scale.size);
        scale_bad.p<d169::E8M0Scale>()[g0].code = 255u;
        d169::Bufs sb = n.bufs();
        sb.scale = scale_bad.raw;
        const u32 pe = d169::verify_bridge_outputs(n.sh, n.plan, sb, true);
        check((pe & d169::kScale) != 0u, "typed scale 255 caught pre-publish");
        // Kernel-level float asc poison (0 and +inf) on inactive group.
        vector<float> asc_bad = n.asc;
        asc_bad[g0] = 0.0f;
        KernelOut km0 = run_masked(n.lay_pub.raw, n.uni.p<u32>(),
                                   n.act.p<float>(), asc_bad.data(), n.sh.U,
                                   n.sh.Rlay, n.rec.p<u32>(), n.sh);
        KernelOut kd0 = run_dense2(n.dense_lay.data(), n.act.p<float>(),
                                   asc_bad.data(), n.sh);
        vector<float> oy0;
        const u32 oe0 = oracle_w2(n.sh, n.plan, n.lay_pub.raw,
                                  n.uni.p<u32>(), n.act.p<float>(),
                                  asc_bad.data(), n.sh.U, n.sh.Rlay,
                                  n.rec.p<u32>(), false, 3, oy0);
        vector<float> oym0;
        const u32 oem0 = oracle_w2(n.sh, n.plan, n.lay_pub.raw,
                                   n.uni.p<u32>(), n.act.p<float>(),
                                   asc_bad.data(), n.sh.U, n.sh.Rlay,
                                   n.rec.p<u32>(), true, 3, oym0);
        check((km0.err & 4u) != 0u && (kd0.err & 4u) != 0u &&
                  (oe0 & 4u) && (oem0 & 4u),
              "inactive float asc 0 caught by kernels/oracle");
        check(km0.err == oem0 && kd0.err == oe0,
              "inactive scale error status parity");
        asc_bad[g0] = bitsf(0x7f800000u);
        KernelOut kmi = run_masked(n.lay_pub.raw, n.uni.p<u32>(),
                                   n.act.p<float>(), asc_bad.data(), n.sh.U,
                                   n.sh.Rlay, n.rec.p<u32>(), n.sh);
        KernelOut kdi = run_dense2(n.dense_lay.data(), n.act.p<float>(),
                                   asc_bad.data(), n.sh);
        check((kmi.err & 4u) != 0u && (kdi.err & 4u) != 0u,
              "inactive float asc +inf caught by kernels");
        std::printf("NEG_INACTIVE_SCALE group=%u typed255_pre_publish_err=%u "
                    "float0_err=masked:%u,dense2:%u,oracle:%u "
                    "floatinf_err=masked:%u,dense2:%u\n",
                    g0, pe, km0.err, kd0.err, oe0, kmi.err, kdi.err);
    }
    // 3. Slot permutation: pre-publish rec swap and kernel rec swap on U=2.
    {
        g_ctx = "poison_slot_permutation";
        g_mode = 3;
        GuardBuf rec_bad;
        rec_bad.alloc(clean2.rec.size);
        std::memcpy(rec_bad.raw, clean2.rec.raw, clean2.rec.size);
        u32* rb = rec_bad.p<u32>();
        // Swap slot 0 and slot 1 (routes 0 and 1, different records).
        check(d169::rec_record(rb[0]) != d169::rec_record(rb[1]),
              "slot permutation picks distinct records");
        std::swap(rb[0], rb[1]);
        d169::Bufs rb_bufs = const_cast<Fixture&>(clean2).bufs();
        rb_bufs.rec = rec_bad.raw;
        const u32 vpe = d169::validate_bridge(clean2.sh, clean2.plan, rb_bufs,
                                              true, false);
        check((vpe & d169::kRec) != 0u, "rec permutation caught pre-publish");
        // Kernel-level swap: compare masked output with clean oracle.
        KernelOut km = run_masked(clean2.lay_pub.raw, clean2.uni.p<u32>(),
                                  clean2.act.p<float>(), clean2.asc.data(),
                                  clean2.sh.U, clean2.sh.Rlay, rb, clean2.sh);
        g_ctx = "poison_slot_permutation_clean_ref";
        vector<float> oy_clean;
        const u32 oe_clean = oracle_w2(clean2.sh, clean2.plan,
                                       clean2.lay_pub.raw,
                                       clean2.uni.p<u32>(),
                                       clean2.act.p<float>(), clean2.asc.data(),
                                       clean2.sh.U, clean2.sh.Rlay,
                                       clean2.rec.p<u32>(), false, 3, oy_clean);
        check(oe_clean == 0u, "clean U2 oracle");
        bool failed = false;
        const u64 bad = compare_words(km.y, oy_clean, "rec_swap_vs_clean_oracle",
                                      size_t(clean2.sh.S) * clean2.sh.Nw2, failed,
                                      false);
        check(failed && bad > 0u, "slot permutation detected in masked output");
        std::printf("NEG_SLOT_PERMUTATION pre_publish_err=%u kernel_err=%u "
                    "mismatched_words=%llu\n",
                    vpe, km.err, (unsigned long long)bad);
    }
    // 4. Error status: weight scale 255 in a record; consumers must flag scale.
    {
        g_ctx = "weight_scale_255_status";
        g_mode = 3;
        vector<u8> lay_bad(n.lay_pub.raw, n.lay_pub.raw + n.lay_pub.size);
        // Mutate row 0 group 0 scale byte (opaque payload; structural FNV
        // would be recomputed by a real loader; kernel must reject scale 255).
        lay_bad[128u] = 255u;
        KernelOut km = run_masked(lay_bad.data(), n.uni.p<u32>(),
                                  n.act.p<float>(), n.asc.data(), n.sh.U,
                                  n.sh.Rlay, n.rec.p<u32>(), n.sh);
        // dense_lay copy still has original scale; make mutated dense_lay too
        // for the error-status control.
        vector<u8> dlay_bad = n.dense_lay;
        dlay_bad[128u] = 255u;
        KernelOut kd2 = run_dense2(dlay_bad.data(), n.act.p<float>(),
                                   n.asc.data(), n.sh);
        vector<float> oy;
        const u32 oe = oracle_w2(n.sh, n.plan, lay_bad.data(), n.uni.p<u32>(),
                                 n.act.p<float>(), n.asc.data(), n.sh.U,
                                 n.sh.Rlay, n.rec.p<u32>(), true, 3, oy);
        check((km.err & 4u) != 0u && (kd2.err & 4u) != 0u && (oe & 4u) != 0u,
              "weight scale 255 flagged scale error");
        check(km.err == oe && kd2.err == oe, "scale 255 error status parity");
        std::printf("NEG_WEIGHT_SCALE_255 masked_err=%u dense2_err=%u "
                    "oracle_err=%u scale_flag=1\n",
                    km.err, kd2.err, oe);
    }
    // 5. Harness self-test: one flipped bit and one flipped status bit.
    {
        g_ctx = "one_bit_selftest";
        vector<float> a(16, 0.0f), b(16, 0.0f);
        bool failed = false;
        u64 bad = compare_words(a, b, "selftest_equal", a.size(), failed);
        check(!failed && bad == 0u, "self-test equal baseline");
        b[7] = bitsf(fbits(b[7]) ^ 1u);
        bad = compare_words(a, b, "selftest_one_bit", a.size(), failed);
        check(bad == 1u, "self-test mismatch count is one");
        check(failed && bad == 1u, "self-test detects exactly one bit");
        bool sfailed = false;
        const u64 sbad = compare_status(0u, 4u, "selftest_status", sfailed);
        check(sfailed && sbad == 1u, "self-test detects one status mismatch");
        std::printf("SELF_TEST one_bit_mismatches=%llu status_mismatches=%llu\n",
                    (unsigned long long)bad, (unsigned long long)sbad);
    }
}

// Competitor pre-rounded mask / old pre-quantization activation witness.
static void competitor_prerounded() {
    g_ctx = "competitor_prerounded";
    Fixture c = make_neg_fixture(true);
    // Raw group0: lane0=10000 (act 256), lane1=0.03125 (act BF16 2^-10).
    check(fbits(c.raw.p<float>()[1]) == fbits(0.03125f), "competitor raw witness");
    check(c.scale.p<d169::E8M0Scale>()[0].code == 127u,
          "competitor scale 127");
    check((c.active.p<u32>()[0] & 1u) != 0u &&
              (c.active.p<u32>()[0] & 2u) == 0u,
          "official post-E4M3 mask clears tie lane");
    check(fbits(c.act.p<float>()[1]) == 0u, "official decoded tie lane +0");
    // Pre-E4M3 mask from BF16 activation nonzero (oracle path only), OR force.
    u32 pre_mask_g0 = 0u;
    GuardBuf uni_pre;
    uni_pre.alloc(c.uni.size);
    std::memcpy(uni_pre.raw, c.uni.raw, c.uni.size);
    for (u32 g = 0; g < c.sh.G; ++g) {
        u32 pm = c.force.p<u32>()[g];
        for (u32 j = 0; j < 32u; ++j) {
            const u16 b = oracle_activation_bf16(
                c.raw.p<float>()[size_t(g) * 32u + j]);
            if ((b & 0x7fffu) != 0u) pm |= (1u << j);
            if (g == 0u && j == 1u) {
                check((b & 0x7fffu) != 0u && b == 0x3a80u,
                      "pre-round BF16 tie lane nonzero 2^-10");
            }
        }
        uni_pre.p<u32>()[g] = pm;
        if (g == 0u) pre_mask_g0 = pm;
    }
    const u32 official_mask = c.uni.p<u32>()[0];
    const u32 diff_mask = pre_mask_g0 ^ official_mask;
    check((diff_mask & 2u) != 0u, "pre-rounded mask differs at tie bit 1");
    // Pre-publish validation rejects pre-rounded mask parity mismatch.
    d169::Bufs pb = c.bufs();
    pb.union_mask = uni_pre.raw;
    const u32 pre_verify = d169::verify_bridge_outputs(c.sh, c.plan, pb, true);
    check((pre_verify & d169::kData) != 0u,
          "pre-rounded mask rejected by producer mask parity");
    // Pure mask-swap competitor: same rounded act/asc, pre-rounded mask.
    g_mode = 3;
    KernelOut km_swap = run_masked(c.lay_pub.raw, uni_pre.p<u32>(),
                                   c.act.p<float>(), c.asc.data(), c.sh.U,
                                   c.sh.Rlay, c.rec.p<u32>(), c.sh);
    vector<float> oy;
    const u32 oe = oracle_w2(c.sh, c.plan, c.lay_pub.raw, uni_pre.p<u32>(),
                             c.act.p<float>(), c.asc.data(), c.sh.U, c.sh.Rlay,
                             c.rec.p<u32>(), false, 3, oy);
    check(km_swap.err == 0u && oe == 0u, "mask-swap kernel/oracle clean");
    bool same_swap = fbits(km_swap.y[0]) == fbits(oy[0]);
    // Old path: pre-E4M3 BF16 activation values + pre-rounded mask + asc=1.
    vector<float> act_pre(size_t(c.sh.S) * c.sh.Nw1, 0.0f);
    for (u32 s = 0; s < c.sh.S; ++s)
        for (u32 g = 0; g < c.sh.G; ++g)
            for (u32 j = 0; j < 32u; ++j) {
                const u16 b = oracle_activation_bf16(
                    c.raw.p<float>()[size_t(s) * c.sh.Nw1 +
                                     size_t(g) * 32u + j]);
                act_pre[size_t(s) * c.sh.Nw1 + size_t(g) * 32u + j] =
                    bitsf(u32(b) << 16u);
            }
    vector<float> asc_one(size_t(c.sh.S) * c.sh.G, 1.0f);
    KernelOut km_old = run_masked(c.lay_pub.raw, uni_pre.p<u32>(),
                                  act_pre.data(), asc_one.data(), c.sh.U,
                                  c.sh.Rlay, c.rec.p<u32>(), c.sh);
    KernelOut kd_official = run_dense2(c.dense_lay.data(), c.act.p<float>(),
                                       c.asc.data(), c.sh);
    vector<float> oy_dense;
    const u32 ode = oracle_w2(c.sh, c.plan, c.lay_pub.raw, c.uni.p<u32>(),
                              c.act.p<float>(), c.asc.data(), c.sh.U,
                              c.sh.Rlay, c.rec.p<u32>(), false, 3, oy_dense);
    check(ode == 0u && kd_official.err == 0u, "official dense witness clean");
    check(fbits(kd_official.y[0]) == 0u && fbits(oy_dense[0]) == 0u,
          "official row0 output zero");
    check(fbits(km_old.y[0]) == fbits(1.0f / 1024.0f),
          "old pre-rounded path changes row0 output to 2^-10");
    check(km_old.err == 0u, "old pre-rounded kernel status zero");
    check(fbits(km_old.y[0]) != fbits(kd_official.y[0]),
          "old path differs from unchanged dense reference");
    std::printf("COMPETITOR_PREROUNDED official_mask=0x%08x pre_mask=0x%08x "
                "mask_diff=0x%08x pre_publish_err=%u mask_swap_y_equal=%d "
                "official_y0=0x%08x old_y0=0x%08x old_diff=1\n",
                official_mask, pre_mask_g0, diff_mask, pre_verify,
                int(same_swap), fbits(oy[0]), fbits(km_old.y[0]));
}

int main() {
    std::printf("D202 joined producer->HMNL masked/dense2 differential\n");
    // Shared-slot fixtures U=1,2,4,8 cumulatively within memory.
    const vector<RouteSpec> specs = {
        {1u, 4u, 1u, {0, 0, 0, 0}, false},
        {2u, 2u, 2u, {0, 1, 1, 0}, false},
        {4u, 4u, 2u, {0, 1, 2, 3, 0, 2, 1, 3}, false},
        {8u, 4u, 4u, {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 4, 5, 2, 3, 6, 7}, false},
    };
    u64 total_words = 0;
    u64 total_producer_words = 0;
    size_t peak_logical = 0;
    size_t cumulative_live = 0;
    const RouteSpec* clean2_spec = nullptr;
    Fixture held2;
    for (const RouteSpec& spec : specs) {
        Fixture f = build_fixture(spec, true);
        print_fixture_accounting(f);
        total_producer_words += f.wit.producer_words;
        const bool all_modes = (spec.U == 1u);
        if (all_modes) {
            for (int mode = 0; mode < 4; ++mode)
                run_fixture_mode(f, mode, total_words);
        } else {
            run_fixture_mode(f, 3, total_words);
        }
        print_fixture_time(f);
        peak_logical = std::max(peak_logical, f.logical_peak_bytes);
        cumulative_live += f.logical_live_bytes;
        if (spec.U == 2u) {
            clean2_spec = &spec;
            // Keep U=2 fixture alive for slot permutation negative control;
            // move buffers into held2 before scope exit.
            held2 = std::move(f);
        }
    }
    check(clean2_spec != nullptr, "held U2 fixture");
    negative_controls(held2);
    competitor_prerounded();
    std::printf("SUMMARY fixtures=4 shared_U=1,2,4,8 modes=0..3(U1)+3(U2,4,8) "
                "words_compared=%llu producer_words=%llu peak_logical_bytes=%zu "
                "cumulative_logical_bytes=%zu checks=%ld\n",
                (unsigned long long)total_words,
                (unsigned long long)total_producer_words, peak_logical,
                cumulative_live, g_checks);
    std::printf("PASS d202 checks=%ld words=%llu fixtures=4\n", g_checks,
                (unsigned long long)total_words);
    return 0;
}
