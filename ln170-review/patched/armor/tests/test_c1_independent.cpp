// Independent scalar oracles and CPU Armor regression tests.
#include "../src/kernels.hpp"
#include "../src/model.hpp"
#include "../src/thread_pool.hpp"
#include "../src/tp3_model.hpp"
#include "../src/tp3_transport.hpp"
#include "../../kernels/transport/include/halomesh_transport.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <immintrin.h>
#include <malloc.h>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

#define EXPECT(expr)                                                                               \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: EXPECT failed: %s\n", __FILE__, __LINE__, #expr);         \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (false)

static int g_failures = 0;

namespace {

namespace d1 = hm::d1;
using hm::tp3::RawLayerWeights;
using hm::tp3::RawModelWeights;

using Clock = std::chrono::steady_clock;

static uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static bool bit_equal(const float *a, const float *b, size_t n) {
    return n == 0 || std::memcmp(a, b, n * sizeof(float)) == 0;
}

static bool bit_equal_v(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && bit_equal(a.data(), b.data(), a.size());
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static float bf16_as_f32(uint16_t x) {
    uint32_t u = uint32_t(x) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Independent RNE float -> BF16 conversion.
static uint16_t f32_as_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}

// Independent scalar high-word-first VDPBF16PS model for normal BF16 operands:
// per K-pair high BF16 product is FMA'd first, then the low BF16 product.
static float hw_hi_first_dot(const uint16_t *a, const uint16_t *w, int k) {
    float acc = 0.0f;
    const int pairs = (k + 1) / 2;
    for (int kp = 0; kp < pairs; ++kp) {
        const int lo = 2 * kp;
        const int hi = lo + 1;
        if (hi < k) acc = std::fma(bf16_as_f32(a[hi]), bf16_as_f32(w[hi]), acc);
        if (lo < k) acc = std::fma(bf16_as_f32(a[lo]), bf16_as_f32(w[lo]), acc);
    }
    return acc;
}

static void ref_matmul_hw(const uint16_t *a, const uint16_t *w, float *c, int m, int n, int k) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            c[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] =
                hw_hi_first_dot(a + static_cast<size_t>(i) * static_cast<size_t>(k), w + static_cast<size_t>(j) * static_cast<size_t>(k), k);
        }
    }
}

// Independent hardware-instruction witness using _mm_dpbf16_ps directly over raw rows.
static void ref_matmul_intrinsic(const uint16_t *a, const uint16_t *w, float *c, int m, int n,
                                 int k) {
    const int pairs = (k + 1) / 2;
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            const uint16_t *ar = a + static_cast<size_t>(i) * static_cast<size_t>(k);
            const uint16_t *wr = w + static_cast<size_t>(j) * static_cast<size_t>(k);
            __m128 acc = _mm_setzero_ps();
            for (int kp = 0; kp < pairs; ++kp) {
                const int lo = 2 * kp, hi = lo + 1;
                const uint32_t ap = uint32_t(ar[lo]) | (uint32_t(hi < k ? ar[hi] : 0u) << 16);
                const uint32_t wp = uint32_t(wr[lo]) | (uint32_t(hi < k ? wr[hi] : 0u) << 16);
                acc = _mm_dpbf16_ps(acc, reinterpret_cast<__m128bh>(_mm_cvtsi32_si128(int(ap))),
                                    reinterpret_cast<__m128bh>(_mm_cvtsi32_si128(int(wp))));
            }
            c[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)] = _mm_cvtss_f32(acc);
        }
    }
}

static void fill_normal_bf16(std::vector<uint16_t> &v, uint64_t seed, float scale) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t h = splitmix64(seed ^ (i * 0x9e3779b185ebca87ULL));
        const uint32_t bits = uint32_t(h >> 32);
        float x = (float(bits & 0xffffffu) / float(0xffffffu) - 0.5f) * 2.0f * scale;
        if (std::fabs(x) < 0.02f) x = (x >= 0.0f) ? 0.021f : -0.021f;
        v[i] = f32_as_bf16(x);
    }
}

static void check_c_guards(const std::vector<float> &buf, size_t guard, size_t elems) {
    const float sentinel = 12345.678f;
    for (size_t i = 0; i < guard; ++i) CHECK(buf[i] == sentinel);
    for (size_t i = 0; i < guard; ++i) CHECK(buf[guard + elems + i] == sentinel);
}

static void test_independent_matmul_tails() {
    struct Shape {
        int m, n, k;
    };
    const Shape shapes[] = {
        {1, 1, 1},       {1, 1, 3},       {1, 17, 5},      {11, 31, 7},     {12, 32, 8},
        {13, 33, 9},     {23, 65, 17},    {24, 35, 34},    {25, 67, 64},    {12, 33, 2047},
        {12, 35, 2048},  {12, 33, 2049},  {13, 35, 4096},  {13, 35, 7680},  {1, 1, 7680},
        {205, 17, 2050}, {193, 1, 2050},  {145, 32, 256},  {13, 704, 65},   {13, 672, 65},
        {13, 1286, 65},
    };
    constexpr size_t kGuard = 32;
    for (const auto &sh : shapes) {
        std::vector<uint16_t> a(size_t(sh.m) * size_t(sh.k));
        std::vector<uint16_t> w(size_t(sh.n) * size_t(sh.k));
        fill_normal_bf16(a, 0xA11CEu + uint64_t(sh.m * 131 + sh.n * 17 + sh.k), 0.7f);
        fill_normal_bf16(w, 0xB0B5u + uint64_t(sh.m * 19 + sh.n * 131 + sh.k), 0.6f);
        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(sh.n, sh.k));
        hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), sh.n, sh.k);

        const size_t elems = size_t(sh.m) * size_t(sh.n);
        std::vector<float> scalar(elems), intrinsic(elems);
        ref_matmul_hw(a.data(), w.data(), scalar.data(), sh.m, sh.n, sh.k);
        ref_matmul_intrinsic(a.data(), w.data(), intrinsic.data(), sh.m, sh.n, sh.k);
        CHECK(bit_equal(scalar.data(), intrinsic.data(), elems));

        std::vector<float> buf(elems + 2 * kGuard, 12345.678f);
        float *got = buf.data() + kGuard;
        hm::kernels::matmul_bf16_packed(a.data(), wp.data(), got, sh.m, sh.n, sh.k, 1);
        check_c_guards(buf, kGuard, elems);
        if (!bit_equal(got, scalar.data(), elems)) {
            std::fprintf(stderr, "matmul mismatch m=%d n=%d k=%d\n", sh.m, sh.n, sh.k);
            CHECK(false);
        }
    }

    // Partial final N-tile column chunks + ldc > n_chunk + guards.
    {
        const int m = 13, n = 2050, k = 65;
        std::vector<uint16_t> a(static_cast<size_t>(m) * static_cast<size_t>(k)), w(static_cast<size_t>(n) * static_cast<size_t>(k));
        fill_normal_bf16(a, 0xC0FFEEu, 0.5f);
        fill_normal_bf16(w, 0xFACADEu, 0.5f);
        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, k));
        hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), n, k);
        std::vector<uint32_t> ap(hm::kernels::packed_a_u32_elems(m, k));
        hm::kernels::pack_a_m12k2_bf16(a.data(), ap.data(), m, k, 1);
        const size_t elems = static_cast<size_t>(m) * static_cast<size_t>(n);
        std::vector<float> full(elems, -77.0f);
        hm::kernels::matmul_bf16_packed_ap(ap.data(), wp.data(), full.data(), m, n, k, 1);

        std::vector<float> inplace(elems + 2 * kGuard, 12345.678f);
        for (int c = 0; c < 3; ++c) {
            const int n0 = c == 0 ? 0 : (c == 1 ? 1024 : 2048);
            const int nch = c == 0 ? 1024 : (c == 1 ? 1024 : 2);
            hm::kernels::matmul_bf16_packed_ap_cols(ap.data(), wp.data(),
                                                    inplace.data() + kGuard + static_cast<size_t>(n0), m, n,
                                                    n0, nch, n, k, 1);
        }
        check_c_guards(inplace, kGuard, elems);
        CHECK(bit_equal(inplace.data() + kGuard, full.data(), elems));

        const int ldc = 1030;
        std::vector<float> staged(static_cast<size_t>(m) * static_cast<size_t>(ldc) + 2 * kGuard, 12345.678f);
        for (int c = 0; c < 3; ++c) {
            const int n0 = c == 0 ? 0 : (c == 1 ? 1024 : 2048);
            const int nch = c == 0 ? 1024 : (c == 1 ? 1024 : 2);
            hm::kernels::matmul_bf16_packed_ap_cols(ap.data(), wp.data(),
                                                    staged.data() + kGuard, m, n, n0, nch, ldc, k,
                                                    1);
            for (int r = 0; r < m; ++r) {
                CHECK(bit_equal(staged.data() + kGuard + static_cast<size_t>(r) * static_cast<size_t>(ldc),
                                full.data() + static_cast<size_t>(r) * static_cast<size_t>(n) + static_cast<size_t>(n0), static_cast<size_t>(nch)));
            }
        }
        check_c_guards(staged, kGuard, static_cast<size_t>(m) * static_cast<size_t>(ldc));
    }
    std::printf("  independent matmul tails/K-blocks/col-chunks: OK\n");
}

// Independent scalar model of the fused silu*mul polynomial used by kernel silu_mul512.
static float exp_poly_independent(float x) {
    if (x < -87.0f) x = -87.0f;
    if (x > 88.0f) x = 88.0f;
    const float n = std::nearbyint(x * 1.4426950408889634f);
    float r = std::fma(-n, 0.693145751953125f, x);
    r = std::fma(-n, 1.428606765330187e-6f, r);
    float p = 1.0f / 720.0f;
    p = std::fma(p, r, 1.0f / 120.0f);
    p = std::fma(p, r, 1.0f / 24.0f);
    p = std::fma(p, r, 1.0f / 6.0f);
    p = std::fma(p, r, 0.5f);
    p = std::fma(p, r, 1.0f);
    p = std::fma(p, r, 1.0f);
    return std::ldexp(p, int(n));
}

static float silu_mul_independent(float v, float y) {
    const float av = std::fabs(v);
    const float e = exp_poly_independent(-av);
    const float num = (v >= 0.0f) ? 1.0f : e;
    const float sig = num / (1.0f + e);
    return (v * sig) * y;
}

static void test_independent_ffn_tails() {
    struct Shape {
        int m, inter, hidden, out_n;
    };
    const Shape shapes[] = {
        {1, 1, 12, 3},       {7, 17, 65, 19},      {13, 33, 128, 35},
        {12, 31, 2048, 33},  {13, 64, 2050, 17},   {13, 17, 2051, 19},
        {200, 7, 2050, 5},   {24, 80, 64, 22},
    };
    for (const auto &sh : shapes) {
        std::vector<uint16_t> a(size_t(sh.m) * size_t(sh.hidden));
        std::vector<uint16_t> w1(size_t(sh.inter) * size_t(sh.hidden));
        std::vector<uint16_t> w3(size_t(sh.inter) * size_t(sh.hidden));
        std::vector<uint16_t> w2(size_t(sh.out_n) * size_t(sh.inter));
        fill_normal_bf16(a, 0x111u + uint64_t(sh.m * 7 + sh.hidden), 0.5f);
        fill_normal_bf16(w1, 0x222u + uint64_t(sh.inter * 7 + sh.hidden), 0.4f);
        fill_normal_bf16(w3, 0x333u + uint64_t(sh.inter * 11 + sh.hidden), 0.4f);
        fill_normal_bf16(w2, 0x444u + uint64_t(sh.out_n * 13 + sh.inter), 0.4f);

        std::vector<uint16_t> w1p(hm::kernels::packed_bf16_elems(sh.inter, sh.hidden));
        std::vector<uint16_t> w3p(hm::kernels::packed_bf16_elems(sh.inter, sh.hidden));
        std::vector<uint16_t> w2p(hm::kernels::packed_bf16_elems(sh.out_n, sh.inter));
        hm::kernels::pack_bf16_n32k2(w1.data(), w1p.data(), sh.inter, sh.hidden);
        hm::kernels::pack_bf16_n32k2(w3.data(), w3p.data(), sh.inter, sh.hidden);
        hm::kernels::pack_bf16_n32k2(w2.data(), w2p.data(), sh.out_n, sh.inter);

        std::vector<uint32_t> ap_h(hm::kernels::packed_a_u32_elems(sh.m, sh.hidden));
        hm::kernels::pack_a_m12k2_bf16(a.data(), ap_h.data(), sh.m, sh.hidden, 1);
        std::vector<uint32_t> ap_i(hm::kernels::packed_a_u32_elems(sh.m, sh.inter), 0xAAAAAAAAu);
        hm::kernels::ffn_swiglu_pack_a(ap_h.data(), w1p.data(), w3p.data(), ap_i.data(), sh.m,
                                       sh.inter, sh.hidden, 1);

        std::vector<float> u(size_t(sh.m) * size_t(sh.inter));
        std::vector<float> v(size_t(sh.m) * size_t(sh.inter));
        ref_matmul_hw(a.data(), w1.data(), u.data(), sh.m, sh.inter, sh.hidden);
        ref_matmul_hw(a.data(), w3.data(), v.data(), sh.m, sh.inter, sh.hidden);
        std::vector<uint16_t> mid(size_t(sh.m) * size_t(sh.inter));
        for (size_t i = 0; i < mid.size(); ++i) {
            mid[i] = f32_as_bf16(silu_mul_independent(u[i], v[i]));
        }
        std::vector<uint32_t> ap_ref(hm::kernels::packed_a_u32_elems(sh.m, sh.inter), 0x55555555u);
        hm::kernels::pack_a_m12k2_bf16(mid.data(), ap_ref.data(), sh.m, sh.inter, 1);
        const size_t strips = size_t((sh.m + hm::kernels::kPackM - 1) / hm::kernels::kPackM);
        const size_t stride = hm::kernels::packed_a_strip_stride_u32(sh.inter);
        const size_t cells = size_t((sh.inter + 1) / 2) * size_t(hm::kernels::kPackM);
        bool ap_same = true;
        for (size_t s = 0; s < strips && ap_same; ++s)
            for (size_t e = 0; e < cells; ++e)
                if (ap_i[s * stride + e] != ap_ref[s * stride + e]) ap_same = false;
        if (!ap_same) {
            std::fprintf(stderr, "ffn mismatch m=%d inter=%d hidden=%d u0=%08x v0=%08x mid0=%04x\n",
                         sh.m, sh.inter, sh.hidden, f32_bits(u[0]), f32_bits(v[0]), mid[0]);
            CHECK(false);
        }
        std::vector<float> got(size_t(sh.m) * size_t(sh.out_n));
        std::vector<float> ref(size_t(sh.m) * size_t(sh.out_n));
        hm::kernels::matmul_bf16_packed_ap(ap_i.data(), w2p.data(), got.data(), sh.m, sh.out_n,
                                           sh.inter, 1);
        ref_matmul_hw(mid.data(), w2.data(), ref.data(), sh.m, sh.out_n, sh.inter);
        CHECK(bit_equal(got.data(), ref.data(), got.size()));
    }
    std::printf("  independent FFN silu/pack/chained-W2 tails + multi-strip blocks: OK\n");
}

// ---------- Independent tiny full-graph scalar D1 oracle ----------

static d1::Config make_tiny_cfg(int layers, const std::vector<d1::LayerType> &types) {
    d1::Config c;
    c.hidden = 12;
    c.intermediate = 6;
    c.vocab = 16;
    c.layers = layers;
    c.heads = 3;
    c.kv_heads = 1;
    c.head_dim = 4;
    c.sliding_window = 4;
    c.conv_l_cache = 3;
    c.d1_set_size = 4;
    c.norm_eps = 1e-4;
    c.temp = 1.0;
    c.full_theta = 1e6;
    c.full_partial = 0.5;
    c.sliding_theta = 1e4;
    c.layer_types = types;
    return c;
}

static void fill_norm_bf16(std::vector<uint16_t> &v, uint64_t seed) {
    for (size_t i = 0; i < v.size(); ++i) {
        const uint64_t h = splitmix64(seed + i * 0x9e3779b97f4a7c15ULL);
        const float f = 0.8f + 0.4f * float((h >> 40) & 0xffffu) / 65535.0f;
        v[i] = f32_as_bf16(f);
    }
}

static RawLayerWeights make_tiny_layer(const d1::Config &cfg, d1::LayerType type, uint64_t seed) {
    const int H = cfg.hidden, I = cfg.intermediate, HD = cfg.head_dim, NH = cfg.heads,
              NKV = cfg.kv_heads, KV = NKV * HD, L = cfg.conv_l_cache;
    RawLayerWeights lw;
    lw.type = type;
    lw.op_norm.resize(static_cast<size_t>(H));
    lw.post_op_norm.resize(static_cast<size_t>(H));
    lw.ffn_norm.resize(static_cast<size_t>(H));
    lw.post_ffn_norm.resize(static_cast<size_t>(H));
    fill_norm_bf16(lw.op_norm, seed + 1);
    fill_norm_bf16(lw.post_op_norm, seed + 2);
    fill_norm_bf16(lw.ffn_norm, seed + 3);
    fill_norm_bf16(lw.post_ffn_norm, seed + 4);
    lw.w1.resize(static_cast<size_t>(I) * static_cast<size_t>(H));
    lw.w3.resize(static_cast<size_t>(I) * static_cast<size_t>(H));
    lw.w2.resize(static_cast<size_t>(H) * static_cast<size_t>(I));
    fill_normal_bf16(lw.w1, seed + 10, 0.35f);
    fill_normal_bf16(lw.w3, seed + 11, 0.35f);
    fill_normal_bf16(lw.w2, seed + 12, 0.35f);
    if (type == d1::LayerType::Conv) {
        lw.conv_in.resize(size_t(3 * H) * static_cast<size_t>(H));
        lw.conv_out.resize(static_cast<size_t>(H) * static_cast<size_t>(H));
        lw.conv_w.resize(static_cast<size_t>(H) * static_cast<size_t>(L));
        fill_normal_bf16(lw.conv_in, seed + 20, 0.3f);
        fill_normal_bf16(lw.conv_out, seed + 21, 0.3f);
        fill_normal_bf16(lw.conv_w, seed + 22, 0.25f);
    } else {
        lw.q_proj.resize(static_cast<size_t>(H) * static_cast<size_t>(H));
        lw.k_proj.resize(static_cast<size_t>(KV) * static_cast<size_t>(H));
        lw.v_proj.resize(static_cast<size_t>(KV) * static_cast<size_t>(H));
        lw.o_proj.resize(static_cast<size_t>(H) * static_cast<size_t>(H));
        lw.gate_proj.resize(static_cast<size_t>(NH) * static_cast<size_t>(H));
        lw.q_norm.resize(static_cast<size_t>(HD));
        lw.k_norm.resize(static_cast<size_t>(HD));
        fill_normal_bf16(lw.q_proj, seed + 30, 0.3f);
        fill_normal_bf16(lw.k_proj, seed + 31, 0.3f);
        fill_normal_bf16(lw.v_proj, seed + 32, 0.3f);
        fill_normal_bf16(lw.o_proj, seed + 33, 0.3f);
        fill_normal_bf16(lw.gate_proj, seed + 34, 0.3f);
        fill_norm_bf16(lw.q_norm, seed + 35);
        fill_norm_bf16(lw.k_norm, seed + 36);
    }
    return lw;
}

static RawModelWeights make_tiny_weights(const d1::Config &cfg, uint64_t seed) {
    RawModelWeights raw;
    raw.embed.resize(size_t(cfg.vocab) * size_t(cfg.hidden));
    raw.embed_norm.resize(size_t(cfg.hidden));
    fill_normal_bf16(raw.embed, seed + 100, 0.4f);
    fill_norm_bf16(raw.embed_norm, seed + 101);
    raw.banks.reserve(size_t(cfg.layers));
    for (int li = 0; li < cfg.layers; ++li) {
        raw.banks.push_back(
            make_tiny_layer(cfg, cfg.layer_types[static_cast<size_t>(li)], seed + uint64_t(li + 1) * 1000u));
    }
    return raw;
}

static bool oracle_attention_allows(d1::LayerType type, int q, int kv, int state_len,
                                    const std::vector<int> &question, int sliding_window) {
    if (type == d1::LayerType::Full) {
        if (q < state_len || kv < state_len) return true;
        const int gq = question[static_cast<size_t>(q)];
        const int gk = question[static_cast<size_t>(kv)];
        return gq >= 0 && gq == gk;
    }
    if (kv > q) return false;
    if (type == d1::LayerType::Sliding && sliding_window > 0 && q - kv >= sliding_window)
        return false;
    return true;
}

// Independent full (no tail pruning) scalar oracle for the tiny config.
static std::vector<float> tiny_forward_oracle(const d1::Config &cfg, const RawModelWeights &raw,
                                              const std::vector<int> &ids, int state_len,
                                              const std::vector<int> &question,
                                              const std::vector<size_t> &answer_slots,
                                              const std::vector<int> &option_ids) {
    const int T = int(ids.size());
    const int H = cfg.hidden, I = cfg.intermediate, HD = cfg.head_dim, NH = cfg.heads,
              NKV = cfg.kv_heads, KV = NKV * HD;
    const int gqa = NH / NKV;
    const int lag = cfg.conv_l_cache;
    const int history = lag - 1;
    const int half = HD / 2;
    const int full_angles = int(cfg.full_partial * HD) / 2;
    std::vector<double> finv(static_cast<size_t>(half), 0.0), sinv(static_cast<size_t>(half), 0.0);
    for (int i = 0; i < full_angles; ++i)
        finv[static_cast<size_t>(i)] = 1.0 / std::pow(cfg.full_theta, (2.0 * i) / HD);
    for (int i = 0; i < half; ++i)
        sinv[static_cast<size_t>(i)] = 1.0 / std::pow(cfg.sliding_theta, (2.0 * i) / HD);

    auto rope_vec = [&](float *x, int pos, bool full) {
        const std::vector<double> &inv = full ? finv : sinv;
        for (int i = 0; i < half; ++i) {
            const double ang = double(pos) * inv[static_cast<size_t>(i)];
            const float cs = float(std::cos(ang)), sn = float(std::sin(ang));
            const float x0 = x[i], x1 = x[i + half];
            x[i] = x0 * cs - x1 * sn;
            x[i + half] = x1 * cs + x0 * sn;
        }
    };

    // Same scalar rmsnorm expressions as tp3_model.cpp rmsnorm_exact.
    auto rmsnorm_vec = [&](const float *x, const uint16_t *w, float *y, int dim) {
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
        const float scale = 1.0f / std::sqrt(ss / float(dim) + float(cfg.norm_eps));
        for (int i = 0; i < dim; ++i) y[i] = x[i] * scale * bf16_as_f32(w[i]);
    };

    auto linear_bf16 = [&](const std::vector<uint16_t> &in_bf16, int m, int k,
                           const std::vector<uint16_t> &w, int n) {
        std::vector<float> out(static_cast<size_t>(m) * static_cast<size_t>(n));
        ref_matmul_hw(in_bf16.data(), w.data(), out.data(), m, n, k);
        return out;
    };

    auto norm_rows_to_bf16 = [&](const std::vector<float> &x, int m,
                                 const std::vector<uint16_t> &w) {
        std::vector<float> tmp(static_cast<size_t>(H));
        std::vector<uint16_t> out(static_cast<size_t>(m) * static_cast<size_t>(H));
        for (int t = 0; t < m; ++t) {
            rmsnorm_vec(x.data() + static_cast<size_t>(t) * static_cast<size_t>(H), w.data(), tmp.data(), H);
            for (int c = 0; c < H; ++c)
                out[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(c)] = f32_as_bf16(tmp[static_cast<size_t>(c)]);
        }
        return out;
    };

    std::vector<float> h(static_cast<size_t>(T) * static_cast<size_t>(H));
    for (int t = 0; t < T; ++t) {
        const uint16_t *erow = raw.embed.data() + size_t(ids[static_cast<size_t>(t)]) * static_cast<size_t>(H);
        for (int c = 0; c < H; ++c) h[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(c)] = bf16_as_f32(erow[c]);
    }

    for (int li = 0; li < cfg.layers; ++li) {
        const size_t bi = raw.layer_bank.empty() ? static_cast<size_t>(li) : size_t(raw.layer_bank[static_cast<size_t>(li)]);
        const RawLayerWeights &lw = raw.banks[bi];
        const d1::LayerType ltype = cfg.layer_types[static_cast<size_t>(li)];
        // Residual update: post-op norm + add, then FFN norm + SwiGLU + W2 + post-FFN norm + add.
        auto post_and_ffn = [&](std::vector<float> &res_h, const std::vector<float> &op_out, int m) {
            std::vector<float> tmp(static_cast<size_t>(H));
            for (int t = 0; t < m; ++t) {
                float *rh = res_h.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
                rmsnorm_vec(op_out.data() + static_cast<size_t>(t) * static_cast<size_t>(H), lw.post_op_norm.data(),
                            tmp.data(), H);
                for (int c = 0; c < H; ++c) rh[c] += tmp[static_cast<size_t>(c)];
            }
            std::vector<uint16_t> nbf = norm_rows_to_bf16(res_h, m, lw.ffn_norm);
            std::vector<float> u = linear_bf16(nbf, m, H, lw.w1, I);
            std::vector<float> v = linear_bf16(nbf, m, H, lw.w3, I);
            std::vector<uint16_t> mid(static_cast<size_t>(m) * static_cast<size_t>(I));
            for (size_t i = 0; i < mid.size(); ++i)
                mid[i] = f32_as_bf16(silu_mul_independent(u[i], v[i]));
            std::vector<float> out = linear_bf16(mid, m, I, lw.w2, H);
            for (int t = 0; t < m; ++t) {
                float *rh = res_h.data() + static_cast<size_t>(t) * static_cast<size_t>(H);
                rmsnorm_vec(out.data() + static_cast<size_t>(t) * static_cast<size_t>(H), lw.post_ffn_norm.data(),
                            tmp.data(), H);
                for (int c = 0; c < H; ++c) rh[c] += tmp[static_cast<size_t>(c)];
            }
        };

        if (ltype == d1::LayerType::Conv) {
            std::vector<uint16_t> nbf = norm_rows_to_bf16(h, T, lw.op_norm);
            std::vector<float> p1 = linear_bf16(nbf, T, H, lw.conv_in, 3 * H);
            std::vector<float> p2(static_cast<size_t>(T) * static_cast<size_t>(H));
            for (int t = 0; t < T; ++t) {
                const float *b = p1.data() + static_cast<size_t>(t) * size_t(3 * H);
                const float *x = b + 2 * H;
                for (int ch = 0; ch < H; ++ch) p2[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(ch)] = b[ch] * x[ch];
            }
            std::vector<uint16_t> cbf(static_cast<size_t>(T) * static_cast<size_t>(H));
            for (int t = 0; t < T; ++t) {
                const float *c_ptr = p1.data() + static_cast<size_t>(t) * size_t(3 * H) + H;
                for (int ch = 0; ch < H; ++ch) {
                    float acc = 0.0f;
                    for (int j = 0; j < lag; ++j) {
                        const int src = t - history + j;
                        if (src < 0) continue;
                        const float cw = bf16_as_f32(lw.conv_w[static_cast<size_t>(ch) * static_cast<size_t>(lag) + static_cast<size_t>(j)]);
                        acc = std::fma(cw, p2[static_cast<size_t>(src) * static_cast<size_t>(H) + static_cast<size_t>(ch)], acc);
                    }
                    cbf[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(ch)] = f32_as_bf16(acc * c_ptr[ch]);
                }
            }
            std::vector<float> hn = linear_bf16(cbf, T, H, lw.conv_out, H);
            post_and_ffn(h, hn, T);
        } else {
            std::vector<uint16_t> nbf = norm_rows_to_bf16(h, T, lw.op_norm);
            const int qkvg_stride = H + 2 * KV + NH;
            std::vector<uint16_t> qkvg_w;
            qkvg_w.reserve(static_cast<size_t>(qkvg_stride) * static_cast<size_t>(H));
            qkvg_w.insert(qkvg_w.end(), lw.q_proj.begin(), lw.q_proj.end());
            qkvg_w.insert(qkvg_w.end(), lw.k_proj.begin(), lw.k_proj.end());
            qkvg_w.insert(qkvg_w.end(), lw.v_proj.begin(), lw.v_proj.end());
            qkvg_w.insert(qkvg_w.end(), lw.gate_proj.begin(), lw.gate_proj.end());
            std::vector<float> qkvg = linear_bf16(nbf, T, H, qkvg_w, qkvg_stride);
            std::vector<float> kp(static_cast<size_t>(NKV) * static_cast<size_t>(T) * static_cast<size_t>(HD));
            std::vector<float> vp(static_cast<size_t>(NKV) * static_cast<size_t>(T) * static_cast<size_t>(HD));
            bool full = (ltype == d1::LayerType::Full);
            for (int t = 0; t < T; ++t) {
                float *base = qkvg.data() + static_cast<size_t>(t) * static_cast<size_t>(qkvg_stride);
                float *q_row = base;
                float *k_row = base + H;
                const float *v_row = base + H + KV;
                float *g_row = base + H + 2 * KV;
                for (int qh = 0; qh < NH; ++qh) {
                    float *qp = q_row + static_cast<size_t>(qh) * static_cast<size_t>(HD);
                    float tmpq[64];
                    rmsnorm_vec(qp, lw.q_norm.data(), tmpq, HD);
                    for (int d = 0; d < HD; ++d) qp[d] = tmpq[d];
                    rope_vec(qp, t, full);
                }
                for (int kh = 0; kh < NKV; ++kh) {
                    float tmpk[64];
                    rmsnorm_vec(k_row + static_cast<size_t>(kh) * static_cast<size_t>(HD), lw.k_norm.data(), tmpk, HD);
                    float *kd = kp.data() + static_cast<size_t>(kh) * static_cast<size_t>(T) * static_cast<size_t>(HD) +
                                static_cast<size_t>(t) * static_cast<size_t>(HD);
                    for (int d = 0; d < HD; ++d) kd[d] = tmpk[d];
                    rope_vec(kd, t, full);
                    std::memcpy(vp.data() + static_cast<size_t>(kh) * static_cast<size_t>(T) * static_cast<size_t>(HD) +
                                    static_cast<size_t>(t) * static_cast<size_t>(HD),
                                v_row + static_cast<size_t>(kh) * static_cast<size_t>(HD), static_cast<size_t>(HD) * sizeof(float));
                }
                for (int hh = 0; hh < NH; ++hh) {
                    const float gx = g_row[hh];
                    g_row[hh] = (gx >= 0.0f) ? 1.0f / (1.0f + std::exp(-gx))
                                             : std::exp(gx) / (1.0f + std::exp(gx));
                }
            }
            std::vector<uint16_t> abf(static_cast<size_t>(T) * static_cast<size_t>(H), 0u);
            const float scale = 1.0f / std::sqrt(float(HD));
            std::vector<int> keys(static_cast<size_t>(T));
            std::vector<float> sc(static_cast<size_t>(T));
            std::vector<float> hout(static_cast<size_t>(HD));
            for (int t = 0; t < T; ++t) {
                const float *base = qkvg.data() + static_cast<size_t>(t) * static_cast<size_t>(qkvg_stride);
                const float *g_row = base + H + 2 * KV;
                int nk = 0;
                for (int kv = 0; kv < T; ++kv)
                    if (oracle_attention_allows(ltype, t, kv, state_len, question,
                                                cfg.sliding_window))
                        keys[size_t(nk++)] = kv;
                CHECK(nk > 0);
                for (int qh = 0; qh < NH; ++qh) {
                    const int kh = qh / gqa;
                    const float *qv = base + static_cast<size_t>(qh) * static_cast<size_t>(HD);
                    const float *kh_p = kp.data() + static_cast<size_t>(kh) * static_cast<size_t>(T) * static_cast<size_t>(HD);
                    const float *vh_p = vp.data() + static_cast<size_t>(kh) * static_cast<size_t>(T) * static_cast<size_t>(HD);
                    for (int j = 0; j < nk; ++j) {
                        const float *kk = kh_p + size_t(keys[static_cast<size_t>(j)]) * static_cast<size_t>(HD);
                        float d = 0.0f;
                        for (int i = 0; i < HD; ++i) d += qv[i] * kk[i];
                        sc[static_cast<size_t>(j)] = d * scale;
                    }
                    float mx = -INFINITY;
                    for (int j = 0; j < nk; ++j) mx = std::max(mx, sc[static_cast<size_t>(j)]);
                    for (int j = 0; j < nk; ++j) sc[static_cast<size_t>(j)] = std::exp(sc[static_cast<size_t>(j)] - mx);
                    float sum = 0.0f;
                    for (int j = 0; j < nk; ++j) sum += sc[static_cast<size_t>(j)];
                    CHECK(sum > 0.0f && std::isfinite(sum));
                    const float mult = (1.0f / sum) * g_row[qh];
                    for (int j = 0; j < nk; ++j) sc[static_cast<size_t>(j)] *= mult;
                    std::fill(hout.begin(), hout.end(), 0.0f);
                    for (int j = 0; j < nk; ++j) {
                        const float w = sc[static_cast<size_t>(j)];
                        const float *vv = vh_p + size_t(keys[static_cast<size_t>(j)]) * static_cast<size_t>(HD);
                        for (int i = 0; i < HD; ++i) hout[static_cast<size_t>(i)] += w * vv[static_cast<size_t>(i)];
                    }
                    for (int d = 0; d < HD; ++d)
                        abf[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(qh) * static_cast<size_t>(HD) + static_cast<size_t>(d)] =
                            f32_as_bf16(hout[static_cast<size_t>(d)]);
                }
            }
            std::vector<float> hn = linear_bf16(abf, T, H, lw.o_proj, H);
            post_and_ffn(h, hn, T);
        }
    }

    std::vector<float> out(answer_slots.size() * option_ids.size(), 0.0f);
    std::vector<float> tmp(static_cast<size_t>(H));
    for (size_t si = 0; si < answer_slots.size(); ++si) {
        const float *src = h.data() + answer_slots[si] * static_cast<size_t>(H);
        rmsnorm_vec(src, raw.embed_norm.data(), tmp.data(), H);
        for (size_t oi = 0; oi < option_ids.size(); ++oi) {
            const uint16_t *erow =
                raw.embed.data() + size_t(option_ids[oi]) * static_cast<size_t>(H);
            float dot = 0.0f;
            for (int i = 0; i < H; ++i) dot += tmp[static_cast<size_t>(i)] * bf16_as_f32(erow[i]);
            out[si * option_ids.size() + oi] = dot;
        }
    }
    return out;
}

struct ThreeRankRun {
    hm::tp3::Tp3Status st[3]{};
    std::vector<float> out[3];
};

static ThreeRankRun run_single_3rank(hm::tp3::Tp3Model models[3],
                                     hm::tp3::LocalCpuTp3Transport &fabric,
                                     const std::vector<int> &ids, int state_len,
                                     const std::vector<int> &question,
                                     const std::vector<size_t> &answer_slots,
                                     const std::vector<int> &option_ids, int ms = 5000) {
    ThreeRankRun r;
    for (auto &out : r.out) out = {42};
    std::string errs[3];
    std::thread th[3];
    for (int k = 0; k < 3; ++k) {
        th[k] = std::thread([&, k] {
            r.st[k] = models[k].forward_logits(
                ids, state_len, question, answer_slots, option_ids,
                Clock::now() + std::chrono::milliseconds(ms), &fabric, r.out[k], errs[k]);
        });
    }
    for (auto &t : th) t.join();
    return r;
}

static std::vector<hm::tp3::Tp3OwnerResult> run_burst_3rank(
    hm::tp3::Tp3Model models[3], hm::tp3::LocalCpuTp3Transport &fabric,
    const std::vector<hm::tp3::Tp3OwnerRequest> &owners, uint32_t m_cap,
    hm::tp3::Tp3Status st[3]) {
    std::vector<hm::tp3::Tp3OwnerResult> res[3];
    std::string errs[3];
    std::thread th[3];
    for (int k = 0; k < 3; ++k) {
        th[k] = std::thread([&, k] {
            st[k] = models[k].forward_logits_burst(
                owners, m_cap, Clock::now() + std::chrono::seconds(5), &fabric, res[k], errs[k]);
        });
    }
    for (auto &t : th) t.join();
    for (int k = 0; k < 3; ++k) CHECK(res[k].size() == owners.size());
    // All ranks must agree bit-for-bit.
    for (int k = 1; k < 3; ++k) {
        CHECK(res[k].size() == res[0].size());
        for (size_t u = 0; u < res[0].size(); ++u) {
            CHECK(res[k][u].status == res[0][u].status);
            CHECK(bit_equal_v(res[k][u].logits, res[0][u].logits));
        }
    }
    return res[0];
}

static void test_independent_tp3_graph_and_tails() {
    // Pruned-tail config: types [Conv, Conv, Sliding, Full, Conv]. The last two layers are
    // Full+Conv so TP3 uses the S_22/S_out pruned path; the independent oracle runs all layers.
    const d1::Config pruned_cfg = make_tiny_cfg(
        5, {hm::d1::LayerType::Conv, hm::d1::LayerType::Conv, hm::d1::LayerType::Sliding,
            hm::d1::LayerType::Full, hm::d1::LayerType::Conv});
    RawModelWeights pruned_raw = make_tiny_weights(pruned_cfg, 0x5A17u);

    const std::vector<int> ids = {2, 5, 1, 9, 4, 7, 3, 11, 0, 14};
    const int state_len = 6;
    const std::vector<int> question = {-1, -1, -1, -1, -1, -1, 1, 1, 2, 2};
    const std::vector<size_t> answer_slots = {8, 0, 8};
    const std::vector<int> option_ids = {1, 4, 9};
    const std::vector<float> ref_single = tiny_forward_oracle(
        pruned_cfg, pruned_raw, ids, state_len, question, answer_slots, option_ids);

    // Burst owners (owners 0/1 checked against oracle, owner 2 empty slots, owner 3 pre-cancelled).
    std::vector<hm::tp3::Tp3OwnerRequest> owners(4);
    owners[0].ids = ids;
    owners[0].state_len = state_len;
    owners[0].question = question;
    owners[0].answer_slots = answer_slots;
    owners[0].option_ids = option_ids;
    owners[1].ids = {3, 6, 2, 8, 1, 12};
    owners[1].state_len = 3;
    owners[1].question = {-1, -1, -1, 1, 2, 2};
    owners[1].answer_slots = {5, 1, 5};
    owners[1].option_ids = {0, 5};
    owners[2].ids = {4, 2, 7};
    owners[2].state_len = 1;
    owners[2].question = {-1, 1, 2};
    owners[2].answer_slots.clear();
    owners[2].option_ids = {3};
    owners[3].ids = {1, 2, 3, 4};
    owners[3].state_len = 2;
    owners[3].question = {-1, -1, 1, 2};
    owners[3].answer_slots = {3};
    owners[3].option_ids = {2};
    owners[3].pre_cancelled = true;

    const std::vector<float> ref_o0 = ref_single;
    const std::vector<float> ref_o1 = tiny_forward_oracle(
        pruned_cfg, pruned_raw, owners[1].ids, owners[1].state_len, owners[1].question,
        owners[1].answer_slots, owners[1].option_ids);

    // Non-pruned config: last two layers Conv+Conv (no tail pruning).
    const d1::Config plain_cfg =
        make_tiny_cfg(2, {hm::d1::LayerType::Conv, hm::d1::LayerType::Conv});
    RawModelWeights plain_raw = make_tiny_weights(plain_cfg, 0x7E57u);
    const std::vector<float> ref_plain = tiny_forward_oracle(
        plain_cfg, plain_raw, {5, 1, 8, 2, 11, 3}, 3, {-1, -1, -1, 1, 1, 2}, {5, 1, 5}, {2, 7});

    hm::tp3::Tp3Model ranks[3];
    hm::tp3::Tp3Model plain_ranks[3];
    std::string err;
    for (uint32_t r = 0; r < 3; ++r) {
        hm::tp3::Tp3Config tc{};
        tc.rank = r;
        tc.threads = (r == 1) ? 2u : 1u;
        tc.max_tokens = 32;
        tc.transport_kind = hm::tp3::Tp3TransportKind::LocalCpuFabric;
        CHECK(ranks[r].load_from_memory(pruned_cfg, pruned_raw, tc, err) == hm::tp3::Tp3Status::Ok);
        CHECK(plain_ranks[r].load_from_memory(plain_cfg, plain_raw, tc, err) ==
              hm::tp3::Tp3Status::Ok);
    }

    using hm::tp3::Tp3Status;
    for (auto member : {&RawLayerWeights::op_norm, &RawLayerWeights::post_op_norm,
                        &RawLayerWeights::ffn_norm, &RawLayerWeights::post_ffn_norm,
                        &RawLayerWeights::q_norm, &RawLayerWeights::k_norm}) {
        auto malformed = pruned_raw;
        (malformed.banks[2].*member).resize(3);
        hm::tp3::Tp3Model bad;
        hm::tp3::SingleNodeReferenceModel ref;
        EXPECT(bad.load_from_memory(pruned_cfg, malformed, {}, err) == Tp3Status::InvalidGeometry);
        EXPECT(ref.load_from_memory(pruned_cfg, malformed, 32, err) == Tp3Status::InvalidGeometry);
    }
    for (int n : {1, 129}) {
        auto cfg = pruned_cfg;
        cfg.d1_set_size = n;
        hm::tp3::Tp3Model bad;
        EXPECT(bad.load_from_memory(cfg, pruned_raw, {}, err) == Tp3Status::InvalidGeometry);
    }
    // A valid empty projection performs no collectives, even with a pruned tail.
    for (bool no_slots : {false, true}) {
        hm::tp3::LocalCpuTp3Transport fabric(128);
        auto run = run_single_3rank(ranks, fabric, ids, state_len, question,
                                    no_slots ? std::vector<size_t>{} : answer_slots,
                                    no_slots ? option_ids : std::vector<int>{});
        for (int r = 0; r < 3; ++r) {
            EXPECT(run.st[r] == Tp3Status::Ok && run.out[r].empty());
        }
        EXPECT(fabric.recorded_exchanges().empty());
    }
    {
        hm::tp3::LocalCpuTp3Transport fabric(128);
        std::vector<float> out{42};
        EXPECT(ranks[0].forward_logits(std::vector<int>(16, 1), 16, std::vector<int>(16, -1),
                                       {15}, option_ids, Clock::now() + std::chrono::milliseconds(10),
                                       &fabric, out, err, 4) == Tp3Status::InvalidArgument);
        EXPECT(out == std::vector<float>{42});
    }
    {
        uint16_t w[] = {1, 2, 3, 4};
        uint16_t packed[64]{};
        bool rejected = false;
        try {
            hm::kernels::pack_bf16_kslice_n32k2(w, packed, 1, 4, 1, 2);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        EXPECT(rejected && packed[0] == 0);
    }

    {
        hm::tp3::Tp3Model sharded[3];
        size_t bytes = 0;
        for (uint32_t r = 0; r < 3; ++r) {
            auto tc = ranks[r].tp_config();
            tc.shard_vocab = true;
            CHECK(sharded[r].load_from_memory(pruned_cfg, pruned_raw, tc, err) == Tp3Status::Ok);
            bytes += sharded[r].embedding_bytes();
        }
        EXPECT(bytes == pruned_raw.embed.size() * sizeof(uint16_t));
        hm::tp3::LocalCpuTp3Transport fabric(128);
        auto run = run_single_3rank(sharded, fabric, ids, state_len, question, answer_slots, option_ids);
        for (int r = 0; r < 3; ++r) {
            CHECK(run.st[r] == Tp3Status::Ok);
            CHECK(bit_equal_v(run.out[r], ref_single));
        }
        EXPECT(fabric.recorded_exchanges().size() == 22);
        fabric.reset();
        Tp3Status st[3]{};
        auto res = run_burst_3rank(sharded, fabric, owners, 12, st);
        for (auto status : st) CHECK(status == Tp3Status::Ok);
        CHECK(bit_equal_v(res[0].logits, ref_o0) && bit_equal_v(res[1].logits, ref_o1));
        auto records = fabric.recorded_exchanges();
        EXPECT(records.size() == 44);
        for (size_t i = 0; i < records.size(); ++i) CHECK(records[i].tag.seq == i);
        fabric.reset();
        auto same = run_single_3rank(sharded, fabric, {15, 15}, 2, {-1, -1}, {1}, {15});
        auto ref = tiny_forward_oracle(pruned_cfg, pruned_raw, {15, 15}, 2, {-1, -1}, {1}, {15});
        for (int r = 0; r < 3; ++r)
            CHECK(same.st[r] == Tp3Status::Ok && bit_equal_v(same.out[r], ref));
        // Corrupt the first metadata word of both empty and contributing ranks.
        for (int rank = 0; rank < 3; ++rank) {
            hm::tp3::LocalCpuFaultConfig fault;
            fault.nonfinite_stage = 0;
            fault.nonfinite_rank = rank;
            fabric.reset(fault);
            auto bad = run_single_3rank(sharded, fabric, {15, 15}, 2, {-1, -1}, {1}, {15});
            for (int r = 0; r < 3; ++r) {
                EXPECT(bad.st[r] == Tp3Status::SequenceMismatch);
                EXPECT(bad.out[r] == std::vector<float>{42});
            }
            EXPECT(fabric.recorded_exchanges().size() == 2);
        }
    }

    // Mutate caller's raw weight buffers after load: loaded TP3 ranks must own packed shards
    // and the embedding copy, not index the full raw weights.
    for (auto &bank : pruned_raw.banks) {
        std::fill(bank.w1.begin(), bank.w1.end(), uint16_t(0x7FC0));
        std::fill(bank.w2.begin(), bank.w2.end(), uint16_t(0x7FC0));
        std::fill(bank.w3.begin(), bank.w3.end(), uint16_t(0x7FC0));
        std::fill(bank.conv_in.begin(), bank.conv_in.end(), uint16_t(0x7FC0));
        std::fill(bank.conv_out.begin(), bank.conv_out.end(), uint16_t(0x7FC0));
        std::fill(bank.conv_w.begin(), bank.conv_w.end(), uint16_t(0x7FC0));
        std::fill(bank.q_proj.begin(), bank.q_proj.end(), uint16_t(0x7FC0));
        std::fill(bank.k_proj.begin(), bank.k_proj.end(), uint16_t(0x7FC0));
        std::fill(bank.v_proj.begin(), bank.v_proj.end(), uint16_t(0x7FC0));
        std::fill(bank.o_proj.begin(), bank.o_proj.end(), uint16_t(0x7FC0));
        std::fill(bank.gate_proj.begin(), bank.gate_proj.end(), uint16_t(0x7FC0));
    }
    std::fill(pruned_raw.embed.begin(), pruned_raw.embed.end(), uint16_t(0x7FC0));
    std::fill(pruned_raw.embed_norm.begin(), pruned_raw.embed_norm.end(), uint16_t(0x7FC0));

    {
        hm::tp3::LocalCpuTp3Transport fabric(128u);
        ThreeRankRun run = run_single_3rank(ranks, fabric, ids, state_len, question, answer_slots,
                                           option_ids);
        for (int k = 0; k < 3; ++k) {
            CHECK(run.st[k] == hm::tp3::Tp3Status::Ok);
            if (!bit_equal_v(run.out[k], ref_single)) {
                std::fprintf(stderr, "tiny TP3 pruned graph mismatch on rank %d\n", k);
                CHECK(false);
            }
        }
        const auto recs = fabric.recorded_exchanges();
        CHECK(recs.size() == 20u); // 10 stages * 2 exchanges (layers 5 -> 10 stages)
        CHECK(fabric.distinct_stage_count() == 10u);
        std::vector<uint32_t> out_rows;
        for (const auto &r : recs) {
            if (r.tag.phase == hm::tp3::Tp3ExchangePhase::InputKAllGatherBf16)
                CHECK(r.tag.wire_dtype == hm::tp3::Tp3WireDtype::Bf16);
            else {
                CHECK(r.tag.wire_dtype == hm::tp3::Tp3WireDtype::Fp32);
                out_rows.push_back(r.tag.rows);
            }
        }
        // T=10 for layers 0..2; S_22 for {0,8} = {0,6,7,8} -> 4; S_out for {0,8} -> 2.
        CHECK((out_rows == std::vector<uint32_t>{10, 10, 10, 10, 10, 10, 4, 4, 2, 2}));
    }
    {
        hm::tp3::LocalCpuTp3Transport fabric(128u);
        ThreeRankRun run = run_single_3rank(plain_ranks, fabric, {5, 1, 8, 2, 11, 3}, 3,
                                           {-1, -1, -1, 1, 1, 2}, {5, 1, 5}, {2, 7});
        for (int k = 0; k < 3; ++k) {
            CHECK(run.st[k] == hm::tp3::Tp3Status::Ok);
            CHECK(bit_equal_v(run.out[k], ref_plain));
        }
    }
    {
        hm::tp3::LocalCpuTp3Transport fabric(128u);
        hm::tp3::Tp3Status bst[3]{};
        auto res = run_burst_3rank(ranks, fabric, owners, hm::tp3::kDefaultMcapRows, bst);
        for (int k = 0; k < 3; ++k) CHECK(bst[k] == hm::tp3::Tp3Status::Ok);
        CHECK(res.size() == 4u);
        CHECK(res[0].status == hm::tp3::Tp3Status::Ok);
        CHECK(res[1].status == hm::tp3::Tp3Status::Ok);
        CHECK(res[2].status == hm::tp3::Tp3Status::Ok && res[2].logits.empty());
        CHECK(res[3].status == hm::tp3::Tp3Status::Cancelled && res[3].logits.empty());
        if (!bit_equal_v(res[0].logits, ref_o0) || !bit_equal_v(res[1].logits, ref_o1)) {
            std::fprintf(stderr, "tiny TP3 burst owner mismatch\n");
            CHECK(false);
        }
    }
    // Force two nonempty batches. The empty owner must generate no collectives.
    {
        hm::tp3::LocalCpuTp3Transport fabric(128u);
        hm::tp3::Tp3Status bst[3]{};
        auto res = run_burst_3rank(ranks, fabric, owners, 12u, bst);
        for (int k = 0; k < 3; ++k) CHECK(bst[k] == hm::tp3::Tp3Status::Ok);
        CHECK(bit_equal_v(res[0].logits, ref_o0));
        CHECK(bit_equal_v(res[1].logits, ref_o1));
        CHECK(res[2].status == hm::tp3::Tp3Status::Ok && res[2].logits.empty());
        const auto recs = fabric.recorded_exchanges();
        // Every batch emits full_stages * 2 exchanges: 2 batches * 10 * 2 = 40.
        EXPECT(recs.size() == 40u);
        for (size_t i = 0; i < recs.size(); ++i) {
            EXPECT(recs[i].tag.seq == i);
            EXPECT(recs[i].tag.stage_idx == (i / 2) % ranks[0].shard_plan().total_stages);
        }
    }
    // Cross-owner isolation: mutate owner1 ids; owner0 logits must stay exact.
    {
        std::vector<hm::tp3::Tp3OwnerRequest> mut = owners;
        mut[1].ids[0] = (mut[1].ids[0] + 1) % pruned_cfg.vocab;
        hm::tp3::LocalCpuTp3Transport fabric(128u);
        hm::tp3::Tp3Status bst[3]{};
        auto res = run_burst_3rank(ranks, fabric, mut, hm::tp3::kDefaultMcapRows, bst);
        for (int k = 0; k < 3; ++k) CHECK(bst[k] == hm::tp3::Tp3Status::Ok);
        EXPECT(bit_equal_v(res[0].logits, ref_o0));
    }
    // m_cap admission fail-closed and output untouched.
    {
        hm::tp3::LocalCpuTp3Transport fabric(128u);
        std::vector<hm::tp3::Tp3OwnerResult> sentinel(owners.size());
        sentinel[0].logits = {42.0f};
        auto out = sentinel;
        hm::tp3::Tp3Status st = ranks[0].forward_logits_burst(
            owners, 6u, Clock::now() + std::chrono::seconds(2), &fabric, out, err);
        EXPECT(st == hm::tp3::Tp3Status::BatchCapExceeded);
        CHECK(out.size() == sentinel.size());
        EXPECT(bit_equal_v(out[0].logits, sentinel[0].logits));
    }
    // Null transport and unloaded failure closed.
    {
        hm::tp3::Tp3Model empty;
        std::vector<float> out = {1.0f};
        EXPECT(empty.forward_logits(ids, state_len, question, answer_slots, option_ids,
                                    Clock::now() + std::chrono::seconds(1), nullptr, out, err) ==
               hm::tp3::Tp3Status::InvalidArgument);
        EXPECT(out == std::vector<float>{1.0f});
    }
    std::printf("  independent tiny 3-rank graph vs scalar oracle (pruned/plain/burst/tails): OK\n");
}

// ---------- Real sharding memory + plan accounting ----------

static size_t n32_bytes_independent(int n, int k) {
    const size_t np = size_t((n + 31) / 32) * 32u;
    const size_t kp = size_t((k + 1) / 2) * 2u;
    return np * kp * 2u;
}

static void test_independent_sharding_memory() {
    // d1-2B plan accounting computed independently.
    const d1::Config cfg = hm::tp3::make_d1_2b_config();
    hm::tp3::Tp3Config tp{};
    hm::tp3::Tp3ShardPlan plan;
    std::string err;
    CHECK(hm::tp3::validate_tp3_contract(cfg, tp, plan, err) == hm::tp3::Tp3Status::Ok);
    const int H = cfg.hidden, I = cfg.intermediate;
    const int KV = cfg.kv_heads * cfg.head_dim;
    const int NH = cfg.heads;
    const bool pruned = true;
    size_t full = 0, per_plan[3] = {0, 0, 0};
    for (int li = 0; li < cfg.layers; ++li) {
        const bool is_conv = cfg.layer_types[static_cast<size_t>(li)] == d1::LayerType::Conv;
        full += n32_bytes_independent(I, H) * 2 + n32_bytes_independent(H, I);
        if (is_conv) {
            full += n32_bytes_independent(3 * H, H) + n32_bytes_independent(H, H);
        } else if (pruned && li == cfg.layers - 2) {
            full += n32_bytes_independent(2 * KV, H) + n32_bytes_independent(H + NH, H) +
                    n32_bytes_independent(H, H);
        } else {
            full += n32_bytes_independent(H + 2 * KV + NH, H) + n32_bytes_independent(H, H);
        }
        for (int r = 0; r < 3; ++r) {
            const int cr = plan.conv_shards[r], orr = plan.out_shards[r], fr = plan.ffn_shards[r];
            const int qh = plan.q_heads[r], kvc = plan.kv_head_count[r];
            per_plan[r] += n32_bytes_independent(fr, H) * 2 + n32_bytes_independent(orr, I);
            if (is_conv) {
                per_plan[r] += n32_bytes_independent(3 * cr, H) + n32_bytes_independent(orr, H);
            } else if (pruned && li == cfg.layers - 2) {
                per_plan[r] += n32_bytes_independent(2 * kvc * cfg.head_dim, H) +
                               n32_bytes_independent(qh * cfg.head_dim + qh, H) +
                               n32_bytes_independent(orr, H);
            } else {
                per_plan[r] += n32_bytes_independent(qh * cfg.head_dim + 2 * kvc * cfg.head_dim + qh,
                                                     H) +
                               n32_bytes_independent(orr, H);
            }
        }
    }
    CHECK(full == plan.full_n32_linear_bytes);
    CHECK(full == 2'933'260'288ULL);
    for (int r = 0; r < 3; ++r) CHECK(per_plan[r] == plan.packed_n32_linear_bytes[r]);
    CHECK(plan.packed_n32_linear_bytes[0] == 1'003'618'304ULL);
    CHECK(plan.packed_n32_linear_bytes[1] == 977'797'120ULL);
    CHECK(plan.packed_n32_linear_bytes[2] == 977'797'120ULL);
    // Embedding is copied full on every rank (not vocab-sharded): 128000*2048*2 B.
    const size_t embed_bytes = 128000ULL * 2048ULL * 2ULL;
    CHECK(embed_bytes == 524'288'000ULL);
    CHECK(plan.packed_n32_linear_bytes[0] + embed_bytes == 1'527'906'304ULL);
    std::printf("  d1-2B rank linear bytes: %zu/%zu/%zu; + replicated embed 524288000 "
                "=> rank0 total %zu (+%.2f GB)\n",
                plan.packed_n32_linear_bytes[0], plan.packed_n32_linear_bytes[1],
                plan.packed_n32_linear_bytes[2],
                plan.packed_n32_linear_bytes[0] + embed_bytes,
                double(plan.packed_n32_linear_bytes[0] + embed_bytes) / 1e9);

    tp.shard_vocab = true;
    CHECK(hm::tp3::validate_tp3_contract(cfg, tp, plan, err) == hm::tp3::Tp3Status::Ok);
    int covered = 0;
    for (int r = 0; r < 3; ++r) {
        EXPECT(plan.vocab_begin[r] == covered);
        covered += plan.vocab_count[r];
        const size_t bytes = plan.packed_n32_linear_bytes[r] + size_t(plan.vocab_count[r]) * H * 2;
        EXPECT(bytes == 1'161'166'848ULL);
        std::printf("  rank %d: %d vocabulary rows, %zu B packed linear + embedding\n",
                    r, plan.vocab_count[r], bytes);
    }
    EXPECT(covered == cfg.vocab);

    // Actual allocation test: a 2-layer Conv model at real d1-2B widths, one shared bank.
    d1::Config big = hm::tp3::make_d1_2b_config();
    big.layers = 2;
    big.vocab = 16;
    big.layer_types = {d1::LayerType::Conv, d1::LayerType::Conv};
    RawModelWeights raw;
    raw.embed.assign(size_t(big.vocab) * size_t(big.hidden), 0u);
    raw.embed_norm.assign(size_t(big.hidden), f32_as_bf16(1.0f));
    RawLayerWeights bank;
    bank.type = d1::LayerType::Conv;
    bank.op_norm.assign(size_t(big.hidden), f32_as_bf16(1.0f));
    bank.post_op_norm = bank.op_norm;
    bank.ffn_norm = bank.op_norm;
    bank.post_ffn_norm = bank.op_norm;
    bank.w1.assign(size_t(big.intermediate) * size_t(big.hidden), 0u);
    bank.w3 = bank.w1;
    bank.w2.assign(size_t(big.hidden) * size_t(big.intermediate), 0u);
    bank.conv_in.assign(size_t(3 * big.hidden) * size_t(big.hidden), 0u);
    bank.conv_out.assign(size_t(big.hidden) * size_t(big.hidden), 0u);
    bank.conv_w.assign(size_t(big.hidden) * size_t(big.conv_l_cache), 0u);
    raw.banks.push_back(std::move(bank));
    raw.layer_bank = {0, 0};

    auto heap_total = []() -> size_t {
        const struct mallinfo2 mi = mallinfo2();
        return mi.uordblks + mi.hblkhd;
    };
#if defined(__SANITIZE_ADDRESS__)
    constexpr bool asan_build = true;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
    constexpr bool asan_build = true;
#else
    constexpr bool asan_build = false;
#endif
#else
    constexpr bool asan_build = false;
#endif
    for (uint32_t r = 0; r < 3; ++r) {
        hm::tp3::Tp3Config tc{};
        tc.rank = r;
        tc.threads = 2u;
        tc.max_tokens = 32;
        tc.transport_kind = hm::tp3::Tp3TransportKind::LocalCpuFabric;
        hm::tp3::Tp3ShardPlan big_plan;
        CHECK(hm::tp3::validate_tp3_contract(big, tc, big_plan, err) == hm::tp3::Tp3Status::Ok);
        const size_t before = heap_total();
        hm::tp3::Tp3Model model;
        CHECK(model.load_from_memory(big, raw, tc, err) == hm::tp3::Tp3Status::Ok);
        const size_t after = heap_total();
        const size_t delta = after > before ? after - before : 0;
        const size_t rank_bytes = big_plan.packed_n32_linear_bytes[r];
        const size_t full_bytes = big_plan.full_n32_linear_bytes;
        if (!asan_build) {
            EXPECT(delta >= rank_bytes * 8u / 10u);
            EXPECT(delta <= rank_bytes + 16ULL * 1024 * 1024);
            EXPECT(delta < full_bytes / 2u);
        }
        std::printf("  rank %u synthetic 2-layer real-width load: full=%zu B, shard=%zu B, "
                    "measured delta=%zu B%s\n",
                    r, full_bytes, rank_bytes, delta, asan_build ? " (ASan: delta informational)" : "");
        model.unload();
        const size_t after_unload = heap_total();
        if (!asan_build) EXPECT(after_unload <= after - rank_bytes * 8u / 10u);
    }
    std::printf("  real shard allocation/unload (not full-weight indexing): OK\n");
}

// ---------- Transport independent protocol/error tests ----------

struct MockGather : public hm::tp3::Tp3Transport {
    hm::tp3::Tp3Status next_status = hm::tp3::Tp3Status::Ok;
    int expected_nan_rank = -1;
    int calls = 0;
    hm::tp3::Tp3CollectiveTag last_tag{};
    size_t last_offsets[3]{};
    size_t last_bytes[3]{};

    hm::tp3::Tp3TransportKind kind() const override {
        return hm::tp3::Tp3TransportKind::LocalCpuFabric;
    }
    hm::tp3::Tp3Status check_health(uint32_t, std::string &) override {
        return hm::tp3::Tp3Status::Ok;
    }
    hm::tp3::Tp3Status allgather_bytes(uint32_t rank, const hm::tp3::Tp3CollectiveTag &tag,
                                       const size_t rank_offsets[3], const size_t rank_bytes[3],
                                       const void *local_src, void *full_dst,
                                       std::chrono::steady_clock::time_point,
                                       std::string &err) override {
        ++calls;
        last_tag = tag;
        for (int r = 0; r < 3; ++r) {
            last_offsets[r] = rank_offsets[r];
            last_bytes[r] = rank_bytes[r];
        }
        if (next_status != hm::tp3::Tp3Status::Ok) {
            err = "mock transport error";
            return next_status;
        }
        auto *dst = static_cast<uint8_t *>(full_dst);
        for (uint32_t r = 0; r < 3; ++r) {
            if (r == rank) {
                std::memcpy(dst + rank_offsets[r], local_src, rank_bytes[r]);
            } else if (tag.phase == hm::tp3::Tp3ExchangePhase::OutputColAllGatherFp32) {
                const size_t n = rank_bytes[r] / sizeof(float);
                float *p = reinterpret_cast<float *>(dst + rank_offsets[r]);
                for (size_t i = 0; i < n; ++i) p[i] = float(int(r) + 1) * 0.25f + float(i % 17);
                if (int(r) == expected_nan_rank && n > 0)
                    p[n / 2] = std::numeric_limits<float>::quiet_NaN();
            } else {
                // Deterministic BF16 row pattern for peer ranks.
                const size_t n = rank_bytes[r] / sizeof(uint16_t);
                uint16_t *p = reinterpret_cast<uint16_t *>(dst + rank_offsets[r]);
                for (size_t i = 0; i < n; ++i)
                    p[i] = f32_as_bf16(0.125f * float(int(r) + 1) + 0.01f * float(i % 7));
            }
        }
        return hm::tp3::Tp3Status::Ok;
    }
};

static void test_independent_transport_helpers() {
    MockGather mt;
    std::string err;

    // Typed BF16 AllGather rows unpacking.
    const uint32_t rows = 3;
    hm::tp3::Tp3CollectiveTag tag{};
    tag.seq = 0;
    tag.stage_idx = 0;
    tag.layer_idx = 2;
    tag.op = hm::tp3::Tp3StageOp::AttnOProj;
    tag.phase = hm::tp3::Tp3ExchangePhase::InputKAllGatherBf16;
    tag.wire_dtype = hm::tp3::Tp3WireDtype::Bf16;
    tag.rows = rows;
    tag.rank_cols[0] = 3;
    tag.rank_cols[1] = 5;
    tag.rank_cols[2] = 4;
    std::vector<uint16_t> local(static_cast<size_t>(rows) * 3);
    for (size_t i = 0; i < local.size(); ++i) local[i] = f32_as_bf16(0.5f + 0.01f * float(i));
    std::vector<uint16_t> full(static_cast<size_t>(rows) * 12, 0xBEEFu);
    std::vector<uint8_t> scratch;
    CHECK(mt.allgather_bf16_rows(0, tag, local.data(), full.data(), scratch, Clock::now() +
                                                                                 std::chrono::seconds(1),
                                 err) == hm::tp3::Tp3Status::Ok);
    CHECK(mt.calls == 1);
    CHECK(mt.last_offsets[0] == 0 && mt.last_offsets[1] == 18 && mt.last_offsets[2] == 48);
    CHECK(mt.last_bytes[0] == 18 && mt.last_bytes[1] == 30 && mt.last_bytes[2] == 24);
    for (uint32_t r = 0; r < rows; ++r) {
        const size_t total_cols = 12;
        for (int c = 0; c < 3; ++c)
            CHECK(full[static_cast<size_t>(r) * total_cols + static_cast<size_t>(c)] == local[static_cast<size_t>(r) * 3 + static_cast<size_t>(c)]);
        // Peers: rank1 starts col 3 (5 cols), rank2 starts col 8 (4 cols).
        for (int c = 0; c < 5; ++c) {
            const uint16_t want = f32_as_bf16(0.25f + 0.01f * float(int(r * 5 + c) % 7));
            CHECK(full[static_cast<size_t>(r) * total_cols + 3 + static_cast<size_t>(c)] == want);
        }
        for (int c = 0; c < 4; ++c) {
            const uint16_t want = f32_as_bf16(0.375f + 0.01f * float(int(r * 4 + c) % 7));
            CHECK(full[static_cast<size_t>(r) * total_cols + 8 + static_cast<size_t>(c)] == want);
        }
    }
    // BF16 helper rejects non-BF16 wire.
    hm::tp3::Tp3CollectiveTag bad = tag;
    bad.wire_dtype = hm::tp3::Tp3WireDtype::Fp32;
    const int calls_before = mt.calls;
    EXPECT(mt.allgather_bf16_rows(0, bad, local.data(), full.data(), scratch,
                                  Clock::now() + std::chrono::seconds(1), err) ==
           hm::tp3::Tp3Status::InvalidArgument);
    EXPECT(mt.calls == calls_before);

    // FP32 AllGather exactness, non-finite rejection, untouched output on errors.
    hm::tp3::Tp3CollectiveTag f32tag{};
    f32tag.seq = 1;
    f32tag.stage_idx = 1;
    f32tag.layer_idx = 2;
    f32tag.op = hm::tp3::Tp3StageOp::FfnW2;
    f32tag.phase = hm::tp3::Tp3ExchangePhase::OutputColAllGatherFp32;
    f32tag.wire_dtype = hm::tp3::Tp3WireDtype::Fp32;
    f32tag.rows = 2;
    f32tag.rank_cols[0] = 4;
    f32tag.rank_cols[1] = 2;
    f32tag.rank_cols[2] = 3;
    std::vector<float> local_f(size_t(2) * 4);
    for (size_t i = 0; i < local_f.size(); ++i) local_f[i] = 1.0f + 0.125f * float(i);
    std::vector<float> full_f(size_t(2) * 9, -99.0f);
    CHECK(mt.allgather_fp32_rows(0, f32tag, local_f.data(), full_f.data(), scratch,
                                 Clock::now() + std::chrono::seconds(1), err) ==
          hm::tp3::Tp3Status::Ok);
    for (int r = 0; r < 2; ++r) {
        for (int c = 0; c < 4; ++c)
            CHECK(f32_bits(full_f[static_cast<size_t>(r) * 9 + static_cast<size_t>(c)]) ==
                  f32_bits(local_f[static_cast<size_t>(r) * 4 + static_cast<size_t>(c)]));
        for (int c = 0; c < 2; ++c)
            CHECK(full_f[static_cast<size_t>(r) * 9 + 4 + static_cast<size_t>(c)] ==
                  0.5f + float((r * 2 + c) % 17));
        for (int c = 0; c < 3; ++c)
            CHECK(full_f[static_cast<size_t>(r) * 9 + 6 + static_cast<size_t>(c)] ==
                  0.75f + float((r * 3 + c) % 17));
    }
    // Non-BF16 check for fp32 helper.
    hm::tp3::Tp3CollectiveTag bfout = f32tag;
    bfout.wire_dtype = hm::tp3::Tp3WireDtype::Bf16;
    std::vector<float> sentinel_f(size_t(2) * 9, 4242.0f);
    auto out_before = sentinel_f;
    EXPECT(mt.allgather_fp32_rows(0, bfout, local_f.data(), sentinel_f.data(), scratch,
                                  Clock::now() + std::chrono::seconds(1), err) ==
           hm::tp3::Tp3Status::LossyWireRejected);
    EXPECT(bit_equal_v(sentinel_f, out_before));
    // Local non-finite rejected before invoking transport, output untouched.
    std::vector<float> bad_local = local_f;
    bad_local[3] = std::numeric_limits<float>::quiet_NaN();
    const int before_nan = mt.calls;
    EXPECT(mt.allgather_fp32_rows(0, f32tag, bad_local.data(), sentinel_f.data(), scratch,
                                  Clock::now() + std::chrono::seconds(1), err) ==
           hm::tp3::Tp3Status::NonFinite);
    EXPECT(mt.calls == before_nan);
    EXPECT(bit_equal_v(sentinel_f, out_before));
    // Peer NaN detected before copy into output, output untouched.
    mt.expected_nan_rank = 1;
    const int before_peer_nan = mt.calls;
    EXPECT(mt.allgather_fp32_rows(0, f32tag, local_f.data(), sentinel_f.data(), scratch,
                                  Clock::now() + std::chrono::seconds(1), err) ==
           hm::tp3::Tp3Status::NonFinite);
    EXPECT(mt.calls == before_peer_nan + 1);
    EXPECT(bit_equal_v(sentinel_f, out_before));
    mt.expected_nan_rank = -1;
    // Transport error propagates and output untouched.
    mt.next_status = hm::tp3::Tp3Status::PeerLost;
    EXPECT(mt.allgather_fp32_rows(0, f32tag, local_f.data(), sentinel_f.data(), scratch,
                                  Clock::now() + std::chrono::seconds(1), err) ==
           hm::tp3::Tp3Status::PeerLost);
    EXPECT(bit_equal_v(sentinel_f, out_before));
    mt.next_status = hm::tp3::Tp3Status::Ok;
    std::printf("  independent transport typed gather/error atomicity: OK\n");
}

struct RdmaMockState {
    static constexpr uint32_t slots = 4;
    static constexpr uint32_t max_payload = 4096;
    int health_rc = 0;
    hm_transport_status_t ag_rc = HM_TRANSPORT_OK;
    uint32_t sleep_ms = 0;
    bool slot_ok = true;
    uint32_t rank = 0;
    uint64_t calls = 0;
    size_t last_offsets[3]{};
    size_t last_bytes[3]{};
};

static hm_transport_status_t rdma_mock_health(const hm_rdma_engine_t *eng) {
    return hm_transport_status_t(
        reinterpret_cast<const RdmaMockState *>(eng)->health_rc);
}

static hm_transport_status_t rdma_mock_ag(hm_rdma_engine_t *eng, uint32_t slot,
                                          const size_t rank_offsets[3],
                                          const size_t rank_bytes[3], const void *local_src,
                                          void *full_dst) {
    auto *s = reinterpret_cast<RdmaMockState *>(eng);
    ++s->calls;
    if (slot >= s->slots) s->slot_ok = false;
    if (s->ag_rc != HM_TRANSPORT_OK) return s->ag_rc;
    if (s->sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(s->sleep_ms));
    for (int r = 0; r < 3; ++r) {
        s->last_offsets[r] = rank_offsets[r];
        s->last_bytes[r] = rank_bytes[r];
    }
    auto *dst = static_cast<uint8_t *>(full_dst);
    for (int r = 0; r < 3; ++r) {
        if (uint32_t(r) == s->rank) {
            if (rank_bytes[r] > 0) std::memcpy(dst + rank_offsets[r], local_src, rank_bytes[r]);
        } else {
            std::memset(dst + rank_offsets[r], 0x40 + r, rank_bytes[r]);
        }
    }
    return HM_TRANSPORT_OK;
}

// Compile-time proof the adapter vtable now uses the exact stock ABI types.
static_assert(std::is_same_v<decltype(hm::tp3::HmRdmaAllGatherOps{}.health),
                             decltype(&hm_rdma_engine_health)>,
              "HmRdmaAllGatherOps::health must match stock hm_rdma_engine_health");
static_assert(std::is_same_v<decltype(hm::tp3::HmRdmaAllGatherOps{}.allgather_bytes),
                             decltype(&hm_rdma_allgather_bytes)>,
              "HmRdmaAllGatherOps::allgather_bytes must match stock hm_rdma_allgather_bytes");
static_assert(HM_TRANSPORT_OK == 0, "production transport success code must be 0");

static void test_independent_roce_adapter_protocol() {
    RdmaMockState state;
    state.rank = 0;
    hm::tp3::HmRdmaAllGatherOps ops{};
    ops.engine = reinterpret_cast<hm_rdma_engine_t *>(&state);
    ops.slots = RdmaMockState::slots;
    ops.max_payload_bytes = RdmaMockState::max_payload;
    ops.collective_timeout_ns = 2'000'000ULL;
    ops.health = rdma_mock_health;
    ops.allgather_bytes = rdma_mock_ag;
    ops.require_explicit_epoch = false;
    std::string err;
    std::unique_ptr<hm::tp3::RoceTp3Transport> tr;
    CHECK(hm::tp3::RoceTp3Transport::create(0, ops, tr, err) == hm::tp3::Tp3Status::Ok);
    CHECK(tr->kind() == hm::tp3::Tp3TransportKind::RoceRdma);

    state.health_rc = 11;
    CHECK(tr->check_health(0, err) == hm::tp3::Tp3Status::PeerLost);
    EXPECT(tr->check_health(1, err) == hm::tp3::Tp3Status::InvalidArgument);
    state.health_rc = 0;
    CHECK(tr->check_health(0, err) == hm::tp3::Tp3Status::Ok);

    size_t offs[3] = {0, 16, 32};
    size_t bytes[3] = {16, 16, 16};
    uint8_t src[16];
    for (int i = 0; i < 16; ++i) src[i] = uint8_t(0xA0 + i);
    uint8_t dst[48]{};
    hm::tp3::Tp3CollectiveTag in{};
    in.seq = 0;
    in.stage_idx = 0;
    in.phase = hm::tp3::Tp3ExchangePhase::InputKAllGatherBf16;
    in.wire_dtype = hm::tp3::Tp3WireDtype::Bf16;
    CHECK(tr->allgather_bytes(0, in, offs, bytes, src, dst, Clock::now() +
                                                               std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::Ok);
    CHECK(tr->completed_exchanges() == 1);
    CHECK(state.slot_ok);
    CHECK(std::memcmp(dst, src, 16) == 0);
    CHECK(dst[16] == 0x41 && dst[32] == 0x42);

    // Same epoch: replaying seq=0 must fail (no tag-driven implicit reset).
    uint64_t c0 = state.calls;
    EXPECT(tr->allgather_bytes(0, in, offs, bytes, src, dst, Clock::now() +
                                                               std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::SequenceMismatch);
    EXPECT(state.calls == c0);

    // Next exchange uses seq=1, stage0 Output FP32.
    hm::tp3::Tp3CollectiveTag outt{};
    outt.seq = 1;
    outt.stage_idx = 0;
    outt.phase = hm::tp3::Tp3ExchangePhase::OutputColAllGatherFp32;
    outt.wire_dtype = hm::tp3::Tp3WireDtype::Fp32;
    size_t foffs[3] = {0, 8, 16}, fbytes[3] = {8, 8, 8};
    float fsrc[2] = {1.25f, -2.5f};
    float fdst[6]{};
    CHECK(tr->allgather_bytes(0, outt, foffs, fbytes, fsrc, fdst, Clock::now() +
                                                                 std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::Ok);
    CHECK(tr->completed_exchanges() == 2);
    CHECK(fdst[0] == 1.25f && fdst[1] == -2.5f);

    // Overlap/overflow/mismatched sequence fail closed without callback.
    c0 = state.calls;
    hm::tp3::Tp3CollectiveTag next{};
    next.seq = 2;
    next.stage_idx = 1;
    next.phase = hm::tp3::Tp3ExchangePhase::InputKAllGatherBf16;
    next.wire_dtype = hm::tp3::Tp3WireDtype::Bf16;
    size_t ov_offs[3] = {0, 8, 16}, ov_bytes[3] = {16, 16, 16};
    EXPECT(tr->allgather_bytes(0, next, ov_offs, ov_bytes, src, dst, Clock::now() +
                                                                      std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::InvalidArgument);
    EXPECT(state.calls == c0);
    size_t big_bytes[3] = {5000, 0, 0};
    size_t big_offs[3] = {0, 5000, 5000};
    EXPECT(tr->allgather_bytes(0, next, big_offs, big_bytes, src, dst, Clock::now() +
                                                                       std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::InvalidArgument);
    EXPECT(state.calls == c0);
    hm::tp3::Tp3CollectiveTag badseq = next;
    badseq.seq = 99;
    EXPECT(tr->allgather_bytes(0, badseq, offs, bytes, src, dst, Clock::now() +
                                                                 std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::SequenceMismatch);
    EXPECT(state.calls == c0);
    // Lossy BF16 output rejected before callback.
    hm::tp3::Tp3CollectiveTag lossy = outt;
    lossy.seq = 2;
    lossy.wire_dtype = hm::tp3::Tp3WireDtype::Bf16;
    EXPECT(tr->allgather_bytes(0, lossy, foffs, fbytes, fsrc, fdst, Clock::now() +
                                                                         std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::LossyWireRejected);
    EXPECT(state.calls == c0);

    // Callback failure is sticky/fail-closed: same seq retry does not re-post.
    state.ag_rc = HM_TRANSPORT_E_CAPACITY;
    EXPECT(tr->allgather_bytes(0, next, offs, bytes, src, dst, Clock::now() +
                                                                   std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::TransportError);
    EXPECT(tr->completed_exchanges() == 2);
    EXPECT(tr->poisoned());
    const uint64_t failed_calls = state.calls;
    state.ag_rc = HM_TRANSPORT_OK;
    EXPECT(tr->allgather_bytes(0, next, offs, bytes, src, dst, Clock::now() +
                                                                   std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::TransportError);
    EXPECT(state.calls == failed_calls);
    EXPECT(tr->begin_epoch(2, err) == hm::tp3::Tp3Status::TransportError);

    // Fresh adapter: bounded deadline pre-check and callback overrun poison.
    RdmaMockState state2;
    state2.sleep_ms = 20;
    ops.engine = reinterpret_cast<hm_rdma_engine_t *>(&state2);
    std::unique_ptr<hm::tp3::RoceTp3Transport> tr2;
    CHECK(hm::tp3::RoceTp3Transport::create(0, ops, tr2, err) == hm::tp3::Tp3Status::Ok);
    CHECK(tr2->check_health(0, err) == hm::tp3::Tp3Status::Ok);
    EXPECT(tr2->allgather_bytes(0, in, offs, bytes, src, dst,
                                Clock::now() - std::chrono::milliseconds(1), err) ==
           hm::tp3::Tp3Status::Timeout);
    EXPECT(tr2->allgather_bytes(0, in, offs, bytes, src, dst,
                                Clock::now() + std::chrono::milliseconds(1), err) ==
           hm::tp3::Tp3Status::Timeout);
    EXPECT(state2.calls == 0);
    EXPECT(!tr2->poisoned());
    EXPECT(tr2->allgather_bytes(0, in, offs, bytes, src, dst,
                                Clock::now() + std::chrono::milliseconds(500), err) ==
           hm::tp3::Tp3Status::Timeout);
    EXPECT(tr2->poisoned());
    EXPECT(state2.calls == 1);
    // Replay after poison stays closed.
    EXPECT(tr2->allgather_bytes(0, in, offs, bytes, src, dst,
                                Clock::now() + std::chrono::seconds(1), err) ==
           hm::tp3::Tp3Status::Timeout);
    EXPECT(state2.calls == 1);

    // Legacy explicit health boundary resets seq; implicit tag restart never does.
    RdmaMockState state3;
    ops.engine = reinterpret_cast<hm_rdma_engine_t *>(&state3);
    std::unique_ptr<hm::tp3::RoceTp3Transport> tr3;
    CHECK(hm::tp3::RoceTp3Transport::create(0, ops, tr3, err) == hm::tp3::Tp3Status::Ok);
    CHECK(tr3->check_health(0, err) == hm::tp3::Tp3Status::Ok);
    CHECK(tr3->allgather_bytes(0, in, offs, bytes, src, dst, Clock::now() +
                                                               std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::Ok);
    EXPECT(tr3->allgather_bytes(0, in, offs, bytes, src, dst, Clock::now() +
                                                               std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::SequenceMismatch);
    CHECK(tr3->check_health(0, err) == hm::tp3::Tp3Status::Ok);
    CHECK(tr3->allgather_bytes(0, in, offs, bytes, src, dst, Clock::now() +
                                                               std::chrono::seconds(1),
                               err) == hm::tp3::Tp3Status::Ok);
    std::printf("  independent RoCE adapter protocol/timeout/error protocol: OK\n");
}

// ---------- Pool/barrier lifecycle independent tests ----------

static void test_independent_pool_lifecycle() {
    using hm::pool::BoundedSpinBarrier;
    using hm::pool::PersistentThreadPool;
    using hm::pool::PoolConfig;
    using hm::pool::PoolStatus;

    // Barrier timeout should not wait a long spin phase beyond the requested budget.
    {
        BoundedSpinBarrier bar;
        CHECK(bar.init(2, BoundedSpinBarrier::kHardMaxSpinIters) == PoolStatus::Ok);
        const auto t0 = Clock::now();
        const PoolStatus st = bar.arrive_and_wait(0, 1'000'000ULL); // 1 ms
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        EXPECT(st == PoolStatus::Timeout);
        EXPECT(ms < 20.0); // includes spin phase; failure means deadline starts after spin
        if (ms >= 20.0)
            std::fprintf(stderr, "barrier timeout overshoot: requested 1 ms, elapsed %.1f ms\n",
                         ms);
    }
    // Cancel wakes a spinning thread.
    {
        BoundedSpinBarrier bar;
        CHECK(bar.init(2, BoundedSpinBarrier::kHardMaxSpinIters) == PoolStatus::Ok);
        std::atomic<int> got{-1};
        std::thread t([&] { got.store(int(bar.arrive_and_wait(0)), std::memory_order_release); });
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        bar.cancel();
        t.join();
        EXPECT(got.load(std::memory_order_acquire) == int(PoolStatus::Cancelled));
    }
    // Pool concurrency: nested/reentrant external dispatch fails closed deterministically.
    {
        PoolConfig cfg{};
        cfg.num_threads = 4;
        cfg.idle_spin_iters = 64;
        cfg.work_spin_iters = 64;
        cfg.ccd_groups = {0, 0, 1, 1};
        std::unique_ptr<PersistentThreadPool> pool;
        std::string err;
        CHECK(PersistentThreadPool::create(cfg, pool, err) == PoolStatus::Ok);
        for (int iter = 0; iter < 20; ++iter) {
            std::atomic<bool> entered{false}, release{false};
            std::atomic<int> outer_st{0};
            std::thread t([&] {
                outer_st.store(int(pool->parallel_for(4, [&](int tid, int, int) {
                    if (tid == 0) {
                        entered.store(true, std::memory_order_release);
                        while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
                    }
                })),
                              std::memory_order_release);
            });
            while (!entered.load(std::memory_order_acquire)) std::this_thread::yield();
            const PoolStatus re = pool->parallel_for(8, [](int, int, int) {});
            EXPECT(re == PoolStatus::ReentryForbidden);
            release.store(true, std::memory_order_release);
            t.join();
            EXPECT(outer_st.load(std::memory_order_acquire) == int(PoolStatus::Ok));
        }
        pool->shutdown();
        EXPECT(pool->parallel_for(4, [](int, int, int) {}) == PoolStatus::Cancelled);
    }
    // Pin request larger than affinity-allowed physical cores fails closed.
    {
        const auto topo = hm::pool::detect_cpu_topology();
        const size_t allowed = topo.allowed_physical_cores.size();
        if (allowed > 0) {
            PoolConfig cfg{};
            cfg.num_threads = uint32_t(allowed + 1);
            cfg.pin_threads = true;
            std::unique_ptr<PersistentThreadPool> pool;
            std::string err;
            EXPECT(PersistentThreadPool::create(cfg, pool, err) == PoolStatus::AffinityUnavailable);
            EXPECT(!pool);
        }
    }
    // default_threads must respect the process CPU affinity mask (taskset).
    {
        unsetenv("HALOMESH_ARMOR_THREADS");
        const auto topo = hm::pool::detect_cpu_topology();
        const int dt = hm::kernels::default_threads();
        const size_t allowed = topo.allowed_physical_cores.size();
        if (allowed > 0) {
            EXPECT(dt <= int(allowed));
            if (dt > int(allowed))
                std::fprintf(stderr,
                             "default_threads=%d exceeds affinity-allowed physical cores=%zu\n",
                             dt, allowed);
        }
        setenv("HALOMESH_ARMOR_THREADS", "3", 1);
        EXPECT(hm::kernels::default_threads() == 3);
        unsetenv("HALOMESH_ARMOR_THREADS");
    }
    // Even a single strip must respect shutdown and reentry.
    for (int m : {1, 25}) {
        std::unique_ptr<PersistentThreadPool> pool;
        std::string err;
        PoolConfig cfg;
        cfg.num_threads = 2;
        CHECK(PersistentThreadPool::create(cfg, pool, err) == PoolStatus::Ok);
        std::vector<uint16_t> a(size_t(m) * 2, 1);
        std::vector<uint32_t> packed(hm::kernels::packed_a_u32_elems(m, 2), 42);
        auto rejected = [&] {
            try {
                hm::kernels::pack_a_m12k2_bf16(a.data(), packed.data(), m, 2, pool.get());
                return false;
            } catch (const std::runtime_error &) {
                return std::all_of(packed.begin(), packed.end(), [](uint32_t x) { return x == 42; });
            }
        };
        CHECK(pool->parallel_for(1, [&](int, int, int) { EXPECT(rejected()); }) == PoolStatus::Ok);
        pool->shutdown();
        EXPECT(rejected());
    }

    // Exercise both sides of the join. The child bounds a broken destructor or worker abort.
    for (int failing_tid : {0, 1}) {
        const pid_t pid = fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            PoolConfig cfg{};
            cfg.num_threads = 2;
            cfg.idle_spin_iters = 32;
            cfg.work_spin_iters = 32;
            std::unique_ptr<PersistentThreadPool> pool;
            std::string err;
            if (PersistentThreadPool::create(cfg, pool, err) != PoolStatus::Ok) _exit(2);
            std::atomic<int> finished{0};
            try {
                pool->parallel_for(4, [&](int tid, int, int) {
                    if (tid == failing_tid) throw std::runtime_error("injected slice failure");
                    ++finished;
                });
                _exit(3);
            } catch (const std::runtime_error &e) {
                if (std::string(e.what()) != "injected slice failure") _exit(4);
            }
            if (finished != 1) _exit(5);
            if (pool->parallel_for(1, [](int, int, int) {}) != PoolStatus::Cancelled) _exit(6);
            pool->shutdown();
            _exit(0);
        }
        int status = 0;
        bool done = false;
        for (int i = 0; i < 150; ++i) {
            const pid_t r = waitpid(pid, &status, WNOHANG);
            if (r == pid) {
                done = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done) {
            kill(pid, SIGKILL);
            waitpid(pid, &status, 0);
            std::fprintf(stderr, "pool slice-throw test deadlocked (killed after 1.5 s)\n");
            EXPECT(false);
        } else {
            EXPECT(WIFEXITED(status) && WEXITSTATUS(status) == 0);
            if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
                std::fprintf(stderr, "pool slice-throw child status=0x%x\n", status);
        }
    }
    std::printf("  independent pool/barrier lifecycle checks completed\n");
}

} // namespace

int main() {
    test_independent_matmul_tails();
    test_independent_ffn_tails();
    test_independent_tp3_graph_and_tails();
    test_independent_sharding_memory();
    test_independent_transport_helpers();
    test_independent_roce_adapter_protocol();
    test_independent_pool_lifecycle();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_c1_independent: %d EXPECT failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_c1_independent: ok\n");
    return 0;
}
