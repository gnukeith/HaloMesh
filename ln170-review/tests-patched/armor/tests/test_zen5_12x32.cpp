#include "../src/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

static bool bit_equal_f32(const float *a, const float *b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

static uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static float bits_f32(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

static void check_high_first_vdpbf16_semantics() {
    // Concrete Zen 5 VDPBF16PS high-word-first witness:
    // a = (0x3f80, 0x3f80), b = (0x3f40, 0x3f82), acc = 0x3a83126f
    // high-first = 0x3fe220c5 != low-first = 0x3fe220c4.
    const uint32_t ap = uint32_t(0x3f80u) | (uint32_t(0x3f80u) << 16);
    const uint32_t bp = uint32_t(0x3f40u) | (uint32_t(0x3f82u) << 16);
    const float acc = bits_f32(0x3a83126fu);
    const float hi_first = hm::kernels::dpbf16_step_high_first_scalar(acc, ap, bp);
    CHECK(f32_bits(hi_first) == 0x3fe220c5u);

    // K=4 witness distinguishing VDPBF16PS high-first pair order from low-to-high scalar FMA:
    const uint16_t a4[4] = {0x3f01u, 0x3fc0u, 0x3f00u, 0x3fc0u};
    const uint16_t w4[4] = {0x3b81u, 0x3f83u, 0x4040u, 0xbfc0u};
    std::vector<uint16_t> wp4(hm::kernels::packed_bf16_elems(1, 4));
    hm::kernels::pack_bf16_n32k2(w4, wp4.data(), 1, 4);
    float got4 = 0.0f, ref_hw = 0.0f, ref_scalar = 0.0f;
    hm::kernels::matmul_bf16_packed(a4, wp4.data(), &got4, 1, 1, 4, 1);
    hm::kernels::matmul_bf16_dpbf16_oracle(a4, w4, &ref_hw, 1, 1, 4);
    hm::kernels::matmul_bf16_high_first_scalar_oracle(a4, w4, &ref_scalar, 1, 1, 4);
    CHECK(f32_bits(got4) == 0x3f498202u);
    CHECK(f32_bits(ref_hw) == 0x3f498202u);
    CHECK(f32_bits(ref_scalar) == 0x3f498202u);

    // Verify 12x32 matches pure-scalar high-word-first oracle across K-block boundary (K=2049, 4097)
    // and subnormal DAZ/FTZ inputs, proving continuous ascending kp without restart.
    std::mt19937 rng(20261225u);
    const int shapes[][3] = {{1, 1, 1}, {12, 32, 3}, {13, 33, 65}, {12, 33, 2049}, {11, 32, 4097}};
    for (const auto &sh : shapes) {
        const int m = sh[0], n = sh[1], k = sh[2];
        std::vector<uint16_t> a(size_t(m) * size_t(k)), w(size_t(n) * size_t(k));
        for (auto &x : a) {
            const unsigned pick = rng() % 16u;
            if (pick == 0) x = uint16_t((rng() & 1u) ? 0x8001u : 0x0001u); // subnormal
            else x = uint16_t(((rng() & 1u) << 15) | ((122u + rng() % 6u) << 7) | (rng() & 0x7fu));
        }
        for (auto &x : w) {
            const unsigned pick = rng() % 16u;
            if (pick == 0) x = uint16_t((rng() & 1u) ? 0x807fu : 0x007fu); // subnormal
            else x = uint16_t(((rng() & 1u) << 15) | ((122u + rng() % 6u) << 7) | (rng() & 0x7fu));
        }
        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, k));
        hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), n, k);
        // Guard bands around output verify masked tail stores never write out of bounds.
        const size_t elems = size_t(m) * size_t(n);
        constexpr size_t kGuard = 32;
        std::vector<float> buf(elems + 2 * kGuard, 12345.678f);
        float *got = buf.data() + kGuard;
        std::vector<float> scalar_ref(elems);
        hm::kernels::matmul_bf16_packed(a.data(), wp.data(), got, m, n, k, 1);
        hm::kernels::matmul_bf16_high_first_scalar_oracle(a.data(), w.data(), scalar_ref.data(), m,
                                                          n, k);
        for (size_t g = 0; g < kGuard; ++g) {
            CHECK(buf[g] == 12345.678f);
            CHECK(buf[kGuard + elems + g] == 12345.678f);
        }
        CHECK(bit_equal_f32(got, scalar_ref.data(), elems));
    }
}

static void check_geometry_and_l1d_stride() {
    CHECK(hm::kernels::kPackN == 32);
    CHECK(hm::kernels::kPackM == 12);
    CHECK(hm::kernels::kBlockKP == 1024);

    // Strip strides for d1-2B K=2048 and K=7680 must be 64-byte aligned and off 4 KiB aliases.
    const size_t s2048 = hm::kernels::packed_a_strip_stride_u32(2048);
    const size_t s7680 = hm::kernels::packed_a_strip_stride_u32(7680);
    CHECK(s2048 >= 1024u * 12u);
    CHECK((s2048 * 4u) % 64u == 0u);
    CHECK((s2048 * 4u) % 4096u != 0u);
    CHECK((s2048 * 4u) % 2048u != 0u);
    CHECK(s7680 >= 3840u * 12u);
    CHECK((s7680 * 4u) % 64u == 0u);
    CHECK((s7680 * 4u) % 4096u != 0u);
    CHECK((s7680 * 4u) % 2048u != 0u);

    // Exact N32 weight packing counts for d1-2B and TP=3 shards.
    CHECK(hm::kernels::packed_bf16_elems(704, 2048) == 704u * 2048u);
    CHECK(hm::kernels::packed_bf16_elems(672, 2048) == 672u * 2048u);
    CHECK(hm::kernels::packed_bf16_elems(2560, 2048) == 2560u * 2048u);
    CHECK(hm::kernels::packed_bf16_elems(1286, 2048) == 1312u * 2048u);
    CHECK(hm::kernels::packed_bf16_elems(0, 2048) == 0u);
    CHECK(hm::kernels::packed_a_u32_elems(0, 2048) == 0u);
}

static void check_matmul_zero_ulp() {
    std::mt19937 rng(20261225);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // Exhaustive MR tail (1..13), NR tail (1..33), odd/even K, single-K-block & multi-K-block.
    struct Shape {
        int m, n, k;
    };
    std::vector<Shape> shapes;
    for (int m = 1; m <= 13; ++m) shapes.push_back({m, 32, 64});
    for (int n = 1; n <= 33; ++n) shapes.push_back({12, n, 34});
    const Shape extra[] = {
        {1, 1, 1},       {1, 17, 3},      {5, 31, 31},     {12, 32, 2},
        {12, 64, 2047},  {12, 64, 2048},  {12, 64, 2049},  {13, 65, 2050},
        {24, 96, 2560},  {25, 67, 4096},  {15, 35, 4098},  {14, 33, 7680},
        {145, 32, 2048}, {145, 35, 256},  {19, 704, 256},  {19, 672, 256},
    };
    for (const auto &s : extra) shapes.push_back(s);

    for (const auto &sh : shapes) {
        std::vector<uint16_t> a(size_t(sh.m) * size_t(sh.k));
        std::vector<uint16_t> w(size_t(sh.n) * size_t(sh.k));
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w) x = hm::kernels::f32_to_bf16(dist(rng));

        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(sh.n, sh.k), 0xBEEFu);
        hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), sh.n, sh.k);

        std::vector<float> ref(size_t(sh.m) * size_t(sh.n), 0.0f);
        std::vector<float> got1(size_t(sh.m) * size_t(sh.n), -1.0f);
        std::vector<float> got2(size_t(sh.m) * size_t(sh.n), -2.0f);
        hm::kernels::matmul_bf16_dpbf16_oracle(a.data(), w.data(), ref.data(), sh.m, sh.n, sh.k);
        hm::kernels::matmul_bf16_packed(a.data(), wp.data(), got1.data(), sh.m, sh.n, sh.k, 1);
        hm::kernels::matmul_bf16_packed(a.data(), wp.data(), got2.data(), sh.m, sh.n, sh.k, 2);

        CHECK(bit_equal_f32(got1.data(), ref.data(), ref.size()));
        CHECK(bit_equal_f32(got2.data(), ref.data(), ref.size()));
    }

    // 1-bit weight mutation negative control: must fail bit-exact parity.
    {
        const int m = 12, n = 32, k = 2048;
        std::vector<uint16_t> a(size_t(m) * size_t(k));
        std::vector<uint16_t> w(size_t(n) * size_t(k));
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng) + 0.5f);
        for (auto &x : w) x = hm::kernels::f32_to_bf16(dist(rng) + 0.5f);
        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, k));
        std::vector<float> ref(size_t(m) * size_t(n)), mut(size_t(m) * size_t(n));
        hm::kernels::matmul_bf16_dpbf16_oracle(a.data(), w.data(), ref.data(), m, n, k);
        w[size_t(17) * size_t(k) + 1025] ^= 0x0001u;
        hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), n, k);
        hm::kernels::matmul_bf16_packed(a.data(), wp.data(), mut.data(), m, n, k, 1);
        CHECK(!bit_equal_f32(mut.data(), ref.data(), ref.size()));
    }
}

static void check_col_chunks_kslice_and_concat() {
    std::mt19937 rng(777123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 4-chunk N=2048 column split (matches TP=3 4-chunk overlapped AllReduce geometry).
    {
        const int m = 15, n = 2048, k = 704;
        std::vector<uint16_t> a(size_t(m) * size_t(k));
        std::vector<uint16_t> w(size_t(n) * size_t(k));
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w) x = hm::kernels::f32_to_bf16(dist(rng));

        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, k));
        hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), n, k);
        std::vector<uint32_t> ap(hm::kernels::packed_a_u32_elems(m, k));
        hm::kernels::pack_a_m12k2_bf16(a.data(), ap.data(), m, k, 1);

        std::vector<float> full(size_t(m) * size_t(n));
        hm::kernels::matmul_bf16_packed_ap(ap.data(), wp.data(), full.data(), m, n, k, 1);

        std::vector<float> inplace(size_t(m) * size_t(n), -99.0f);
        std::vector<float> staged(size_t(m) * 512u, -99.0f);
        for (int c = 0; c < 4; ++c) {
            const int n0 = c * 512;
            hm::kernels::matmul_bf16_packed_ap_cols(ap.data(), wp.data(), inplace.data() + n0, m, n,
                                                    n0, 512, n, k, 1);
            hm::kernels::matmul_bf16_packed_ap_cols(ap.data(), wp.data(), staged.data(), m, n, n0,
                                                    512, 512, k, 1);
            for (int r = 0; r < m; ++r) {
                CHECK(bit_equal_f32(staged.data() + size_t(r) * 512u,
                                    full.data() + size_t(r) * size_t(n) + size_t(n0), 512));
            }
        }
        CHECK(bit_equal_f32(inplace.data(), full.data(), full.size()));

        // Invalid misaligned n_begin must safely no-op without touching output.
        std::vector<float> guard(size_t(m) * 64u, 42.0f);
        hm::kernels::matmul_bf16_packed_ap_cols(ap.data(), wp.data(), guard.data(), m, n, 16, 64,
                                                64, k, 1);
        for (float v : guard) CHECK(v == 42.0f);
    }

    // K-slice packing (704/672/672 conv_out split across 3 ranks).
    {
        const int m = 13, n = 64, k_total = 2048;
        const int slices[3][2] = {{0, 704}, {704, 672}, {1376, 672}};
        std::vector<uint16_t> a(size_t(m) * size_t(k_total));
        std::vector<uint16_t> w(size_t(n) * size_t(k_total));
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w) x = hm::kernels::f32_to_bf16(dist(rng));

        for (int r = 0; r < 3; ++r) {
            const int kb = slices[r][0], kl = slices[r][1];
            std::vector<uint16_t> a_sub(size_t(m) * size_t(kl));
            std::vector<uint16_t> w_sub(size_t(n) * size_t(kl));
            for (int i = 0; i < m; ++i)
                std::memcpy(a_sub.data() + size_t(i) * size_t(kl),
                            a.data() + size_t(i) * size_t(k_total) + size_t(kb),
                            size_t(kl) * sizeof(uint16_t));
            for (int j = 0; j < n; ++j)
                std::memcpy(w_sub.data() + size_t(j) * size_t(kl),
                            w.data() + size_t(j) * size_t(k_total) + size_t(kb),
                            size_t(kl) * sizeof(uint16_t));

            std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, kl));
            hm::kernels::pack_bf16_kslice_n32k2(w.data(), wp.data(), n, k_total, kb, kl);
            std::vector<float> got(size_t(m) * size_t(n)), ref(size_t(m) * size_t(n));
            hm::kernels::matmul_bf16_packed(a_sub.data(), wp.data(), got.data(), m, n, kl, 1);
            hm::kernels::matmul_bf16_dpbf16_oracle(a_sub.data(), w_sub.data(), ref.data(), m, n,
                                                   kl);
            CHECK(bit_equal_f32(got.data(), ref.data(), ref.size()));
        }
    }

    // Concatenated weight packing (rank-0 qkvg shape: 768 + 256 + 256 + 6 = 1286).
    {
        const int m = 7, k = 128;
        const int ns[4] = {768, 256, 256, 6};
        const int total_n = 1286;
        std::vector<uint16_t> a(size_t(m) * size_t(k));
        std::vector<uint16_t> w_cat(size_t(total_n) * size_t(k));
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w_cat) x = hm::kernels::f32_to_bf16(dist(rng));

        hm::kernels::WeightSlice ws[4];
        size_t off = 0;
        for (int s = 0; s < 4; ++s) {
            ws[s] = {w_cat.data() + off * size_t(k), ns[s]};
            off += size_t(ns[s]);
        }
        std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(total_n, k));
        hm::kernels::pack_bf16_concat_n32k2(ws, 4, wp.data(), k);

        std::vector<float> got(size_t(m) * size_t(total_n)), ref(size_t(m) * size_t(total_n));
        hm::kernels::matmul_bf16_packed(a.data(), wp.data(), got.data(), m, total_n, k, 1);
        hm::kernels::matmul_bf16_dpbf16_oracle(a.data(), w_cat.data(), ref.data(), m, total_n, k);
        CHECK(bit_equal_f32(got.data(), ref.data(), ref.size()));
    }
}

static void check_ffn_swiglu_zero_ulp() {
    std::mt19937 rng(991133);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    struct FfnShape {
        int m, inter, hidden, out_n;
    };
    const FfnShape cases[] = {
        {1, 1, 32, 16},        {7, 31, 64, 32},      {12, 32, 64, 32},
        {13, 35, 128, 33},     {19, 96, 2048, 64},   {14, 64, 2050, 32},
        {15, 65, 2560, 35},
    };

    for (const auto &c : cases) {
        std::vector<uint16_t> a(size_t(c.m) * size_t(c.hidden));
        std::vector<uint16_t> w1(size_t(c.inter) * size_t(c.hidden));
        std::vector<uint16_t> w3(size_t(c.inter) * size_t(c.hidden));
        std::vector<uint16_t> w2(size_t(c.out_n) * size_t(c.inter));
        for (auto &x : a) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w1) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w3) x = hm::kernels::f32_to_bf16(dist(rng));
        for (auto &x : w2) x = hm::kernels::f32_to_bf16(dist(rng));

        std::vector<uint16_t> w1p(hm::kernels::packed_bf16_elems(c.inter, c.hidden));
        std::vector<uint16_t> w3p(hm::kernels::packed_bf16_elems(c.inter, c.hidden));
        std::vector<uint16_t> w2p(hm::kernels::packed_bf16_elems(c.out_n, c.inter));
        hm::kernels::pack_bf16_n32k2(w1.data(), w1p.data(), c.inter, c.hidden);
        hm::kernels::pack_bf16_n32k2(w3.data(), w3p.data(), c.inter, c.hidden);
        hm::kernels::pack_bf16_n32k2(w2.data(), w2p.data(), c.out_n, c.inter);

        std::vector<uint32_t> ap_h(hm::kernels::packed_a_u32_elems(c.m, c.hidden));
        std::vector<uint32_t> ap_i(hm::kernels::packed_a_u32_elems(c.m, c.inter), 0xAAAAAAAAu);
        hm::kernels::pack_a_m12k2_bf16(a.data(), ap_h.data(), c.m, c.hidden, 1);
        hm::kernels::ffn_swiglu_pack_a(ap_h.data(), w1p.data(), w3p.data(), ap_i.data(), c.m,
                                       c.inter, c.hidden, 1);

        // Compare packed ap_i bit-for-bit against oracle packed via pack_a_m12k2_bf16.
        std::vector<uint16_t> mid_oracle(size_t(c.m) * size_t(c.inter));
        hm::kernels::ffn_swiglu_bf16_oracle(a.data(), w1.data(), w3.data(), mid_oracle.data(), c.m,
                                            c.inter, c.hidden);
        std::vector<uint32_t> ap_i_oracle(hm::kernels::packed_a_u32_elems(c.m, c.inter), 0xAAAAAAAAu);
        hm::kernels::pack_a_m12k2_bf16(mid_oracle.data(), ap_i_oracle.data(), c.m, c.inter, 1);
        CHECK(ap_i == ap_i_oracle);

        // Chained W2 matmul must also match oracle bit-for-bit (0 ULP).
        std::vector<float> got(size_t(c.m) * size_t(c.out_n));
        std::vector<float> ref(size_t(c.m) * size_t(c.out_n));
        hm::kernels::matmul_bf16_packed_ap(ap_i.data(), w2p.data(), got.data(), c.m, c.out_n,
                                           c.inter, 1);
        hm::kernels::matmul_bf16_dpbf16_oracle(mid_oracle.data(), w2.data(), ref.data(), c.m,
                                               c.out_n, c.inter);
        CHECK(bit_equal_f32(got.data(), ref.data(), ref.size()));
    }
}

static void check_special_bf16_values() {
    // Subnormal BF16 inputs (flushed by VDPBF16PS), -0.0, +/-Inf, NaN must match oracle bit-for-bit.
    const int m = 12, n = 32, k = 16;
    std::vector<uint16_t> a(size_t(m) * size_t(k), 0x3f80u);
    std::vector<uint16_t> w(size_t(n) * size_t(k), 0x3f80u);
    a[0] = 0x0001u; // subnormal
    a[1] = 0x8000u; // -0.0
    w[0] = 0x007fu; // max subnormal
    a[size_t(5) * size_t(k) + 3] = 0x7fc0u; // qNaN
    w[size_t(19) * size_t(k) + 7] = 0x7f80u; // +Inf
    w[size_t(19) * size_t(k) + 8] = 0xff80u; // -Inf

    std::vector<uint16_t> wp(hm::kernels::packed_bf16_elems(n, k));
    hm::kernels::pack_bf16_n32k2(w.data(), wp.data(), n, k);
    std::vector<float> got(size_t(m) * size_t(n)), ref(size_t(m) * size_t(n));
    hm::kernels::matmul_bf16_packed(a.data(), wp.data(), got.data(), m, n, k, 1);
    hm::kernels::matmul_bf16_dpbf16_oracle(a.data(), w.data(), ref.data(), m, n, k);
    CHECK(bit_equal_f32(got.data(), ref.data(), ref.size()));
}

int main() {
    check_geometry_and_l1d_stride();
    check_high_first_vdpbf16_semantics();
    check_matmul_zero_ulp();
    check_col_chunks_kslice_and_concat();
    check_ffn_swiglu_zero_ulp();
    check_special_bf16_values();
    std::printf("test_zen5_12x32: ok\n");
    return 0;
}
