#include "kernels.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

namespace {

using namespace hm::ocr::kernels;

uint32_t next_u32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

uint16_t rand_bf16(uint32_t &s) {
    const float v = (static_cast<float>(next_u32(s) & 0xffffu) / 32768.0f - 1.0f) * 1.5f;
    return f32_to_bf16(v);
}

void test_bf16_rne() {
    // Ties to even: 1.0 + 0.5 ULP_bf16 -> 1.0 (LSB 0), 1.0 + 1.5 ULP_bf16 -> 1.0 + 2 ULP_bf16 (LSB 0).
    uint32_t half_even = 0x3f808000u; // exact tie, LSB=0 -> stays 0x3f80
    float f = 0.0f;
    std::memcpy(&f, &half_even, 4);
    HM_CHECK(f32_to_bf16(f) == 0x3f80u);

    uint32_t half_odd = 0x3f818000u; // exact tie, LSB=1 -> rounds up to 0x3f82
    std::memcpy(&f, &half_odd, 4);
    HM_CHECK(f32_to_bf16(f) == 0x3f82u);

    // NaN stays NaN (never overflows to Inf).
    uint32_t nan_bits = 0x7fc00001u;
    std::memcpy(&f, &nan_bits, 4);
    uint16_t bn = f32_to_bf16(f);
    HM_CHECK((bn & 0x7fffu) > 0x7f80u);
    std::cout << "[PASS] BF16 RNE conversion tests\n";
}

void test_gemm_shapes_and_invariance() {
    uint32_t rng = 0x12345678u;
    struct Shape {
        int m, n, k;
    };
    // Cover Vision fc1 non-%32 N (16, 48, 80, 144), odd K (1, 17, 33, 588), exact M tails (1..15, 25).
    const Shape shapes[] = {
        {1, 1, 1},      {1, 16, 17},    {1, 48, 33},   {5, 64, 128},
        {12, 32, 64},   {13, 80, 588},  {25, 112, 96}, {7, 4304 % 160 + 16, 128},
    };
    for (const auto &sh : shapes) {
        std::vector<uint16_t> a(static_cast<size_t>(sh.m) * sh.k);
        std::vector<uint16_t> w(static_cast<size_t>(sh.n) * sh.k);
        std::vector<uint16_t> b(static_cast<size_t>(sh.n));
        for (auto &v : a) v = rand_bf16(rng);
        for (auto &v : w) v = rand_bf16(rng);
        for (auto &v : b) v = rand_bf16(rng);

        std::vector<uint16_t> wp(packed_bf16_elems_n32k2(sh.n, sh.k));
        pack_bf16_n32k2(w.data(), wp.data(), sh.n, sh.k);

        std::vector<float> c_ref(static_cast<size_t>(sh.m) * sh.n);
        std::vector<float> c_pack(static_cast<size_t>(sh.m) * sh.n);
        std::vector<float> c_dir(static_cast<size_t>(sh.m) * sh.n);
        matmul_bf16_ref(a.data(), w.data(), b.data(), c_ref.data(), sh.m, sh.n, sh.k);
        matmul_bf16_packed(a.data(), wp.data(), b.data(), c_pack.data(), sh.m, sh.n, sh.k, 1);
        matmul_bf16_direct(a.data(), w.data(), b.data(), c_dir.data(), sh.m, sh.n, sh.k, 1);

        double max_abs_pack = 0.0, max_abs_dir = 0.0;
        for (size_t i = 0; i < c_ref.size(); ++i) {
            max_abs_pack = std::max(max_abs_pack, std::fabs(double(c_ref[i]) - double(c_pack[i])));
            max_abs_dir = std::max(max_abs_dir, std::fabs(double(c_ref[i]) - double(c_dir[i])));
        }
        // FP32 accumulation difference from paired vs sequential sum is tiny (< 1e-4).
        HM_CHECK(max_abs_pack < 1e-4);
        HM_CHECK(max_abs_dir < 1e-4);
        HM_CHECK(c_dir == c_pack);

        // Multi-thread parity (threads=2 must match threads=1 bit-for-bit).
        std::vector<float> c_pack_mt(c_ref.size());
        std::vector<float> c_dir_mt(c_ref.size());
        matmul_bf16_packed(a.data(), wp.data(), b.data(), c_pack_mt.data(), sh.m, sh.n, sh.k, 2);
        matmul_bf16_direct(a.data(), w.data(), b.data(), c_dir_mt.data(), sh.m, sh.n, sh.k, 2);
        HM_CHECK(std::memcmp(c_pack.data(), c_pack_mt.data(), c_pack.size() * sizeof(float)) == 0);
        HM_CHECK(std::memcmp(c_dir.data(), c_dir_mt.data(), c_dir.size() * sizeof(float)) == 0);

        // 0-ULP batch-row invariance: M=1 single row MUST equal row `r` of batched M>1 bit-for-bit!
        if (sh.m > 1) {
            const int r = sh.m - 1;
            std::vector<float> row_pack(static_cast<size_t>(sh.n));
            std::vector<float> row_dir(static_cast<size_t>(sh.n));
            matmul_bf16_packed(a.data() + static_cast<size_t>(r) * sh.k, wp.data(), b.data(),
                               row_pack.data(), 1, sh.n, sh.k, 1);
            matmul_bf16_direct(a.data() + static_cast<size_t>(r) * sh.k, w.data(), b.data(),
                               row_dir.data(), 1, sh.n, sh.k, 1);
            HM_CHECK(std::memcmp(row_pack.data(), c_pack.data() + static_cast<size_t>(r) * sh.n,
                                 static_cast<size_t>(sh.n) * sizeof(float)) == 0);
            HM_CHECK(std::memcmp(row_dir.data(), c_dir.data() + static_cast<size_t>(r) * sh.n,
                                 static_cast<size_t>(sh.n) * sizeof(float)) == 0);
        }
    }
    std::cout << "[PASS] 12x32 packed + direct BF16 GEMM parity & 0-ULP M=1/batch invariance tests\n";
}

void test_norms_and_activations() {
    // LayerNorm worked example: x = [1, 2, 3, 4], mean=2.5, var=1.25.
    const float x[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const uint16_t ones[4] = {0x3f80u, 0x3f80u, 0x3f80u, 0x3f80u};
    const uint16_t bias[4] = {0x3f00u, 0x3f00u, 0x3f00u, 0x3f00u}; // 0.5
    float y[4] = {};
    layernorm_f32(x, ones, bias, y, 4, 1e-6f);
    const float inv = 1.0f / std::sqrt(1.25f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        HM_CHECK_NEAR(y[i], (x[i] - 2.5f) * inv + 0.5f, 1e-6);
    }

    // RMSNorm worked example: ms = (1+4+9+16)/4 = 7.5.
    rmsnorm_f32(x, ones, y, 4, 1e-5f);
    const float inv_rms = 1.0f / std::sqrt(7.5f + 1e-5f);
    for (int i = 0; i < 4; ++i) {
        HM_CHECK_NEAR(y[i], x[i] * inv_rms, 1e-6);
    }

    // Activations at known points.
    HM_CHECK_NEAR(gelu_exact(0.0f), 0.0f, 1e-7);
    HM_CHECK_NEAR(gelu_exact(1.0f), 0.841344746f, 1e-6);
    HM_CHECK_NEAR(gelu_pytorch_tanh(1.0f), 0.84119199f, 1e-6);
    HM_CHECK_NEAR(silu_f32(0.0f), 0.0f, 1e-7);
    HM_CHECK_NEAR(silu_f32(-1000.0f), 0.0f, 1e-7); // no NaN overflow on large negative x

    // Softmax stability + NaN fail-closed.
    float sm[3] = {1000.0f, 1001.0f, 1000.0f};
    HM_CHECK(softmax_inplace_f32(sm, 3));
    HM_CHECK_NEAR(sm[0] + sm[1] + sm[2], 1.0f, 1e-6);
    HM_CHECK(sm[1] > sm[0] && std::fabs(sm[0] - sm[2]) < 1e-7f);

    float bad_sm[2] = {1.0f, NAN};
    HM_CHECK(!softmax_inplace_f32(bad_sm, 2));
    // Large SIMD softmax path (>= 16): exactness vs FP64 + NaN/Inf fail-closed.
    {
        std::vector<float> big_sm(576);
        for (size_t i = 0; i < big_sm.size(); ++i) {
            big_sm[i] = -3.0f + 0.01f * static_cast<float>(i) + ((i % 19 == 0) ? -200.0f : 0.0f);
        }
        std::vector<float> ref_sm = big_sm;
        HM_CHECK(softmax_inplace_f32(big_sm.data(), big_sm.size()));
        double m = ref_sm[0];
        for (float v : ref_sm) m = std::max(m, static_cast<double>(v));
        double s = 0.0;
        std::vector<double> er(ref_sm.size());
        for (size_t i = 0; i < ref_sm.size(); ++i) {
            er[i] = std::exp(static_cast<double>(ref_sm[i]) - m);
            s += er[i];
        }
        for (size_t i = 0; i < ref_sm.size(); ++i) {
            HM_CHECK_NEAR(big_sm[i], er[i] / s, 1e-6);
        }
        std::vector<float> nan_sm(33, 0.0f);
        nan_sm[17] = NAN;
        HM_CHECK(!softmax_inplace_f32(nan_sm.data(), nan_sm.size()));
        nan_sm[17] = INFINITY;
        HM_CHECK(!softmax_inplace_f32(nan_sm.data(), nan_sm.size()));
    }

    // Vectorized tanh-GELU -> BF16 parity against scalar std::tanh oracle over [-20, 20].
    {
        std::vector<float> gx(2001);
        for (size_t i = 0; i < gx.size(); ++i) {
            gx[i] = -20.0f + 0.02f * static_cast<float>(i);
        }
        std::vector<uint16_t> out_vec(gx.size());
        gelu_pytorch_tanh_to_bf16_vec(gx.data(), out_vec.data(), gx.size());
        size_t exact = 0;
        for (size_t i = 0; i < gx.size(); ++i) {
            const uint16_t ref_b = f32_to_bf16(gelu_pytorch_tanh(gx[i]));
            if (out_vec[i] == ref_b) ++exact;
            const float f_got = bf16_to_f32(out_vec[i]);
            const float f_ref = bf16_to_f32(ref_b);
            const float tol = std::max(1e-5f, std::fabs(f_ref) * 0.01f);
            HM_CHECK(std::fabs(f_got - f_ref) <= tol);
        }
        HM_CHECK(exact * 100 >= gx.size() * 99);
    }

    // Vector BF16 round-trip exact bit-parity with scalar RNE across non-multiple lengths.
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    for (size_t n : {size_t{0}, size_t{1}, size_t{15}, size_t{16}, size_t{17}, size_t{35}, size_t{128}}) {
        std::vector<float> src(n);
        for (float &v : src) v = dist(rng);
        if (n >= 4) {
            src[0] = 0.0f;
            src[1] = -0.0f;
            src[2] = 1.0f + std::ldexp(1.0f, -8); // exact tie-to-even
            src[3] = 1.0f + std::ldexp(3.0f, -8); // tie-to-even round up
        }
        std::vector<uint16_t> b_vec(n), b_ref(n);
        f32_to_bf16_vec(src.data(), b_vec.data(), n);
        for (size_t i = 0; i < n; ++i) b_ref[i] = f32_to_bf16(src[i]);
        HM_CHECK(b_vec == b_ref);

        std::vector<float> f_vec(n), f_ref(n);
        bf16_to_f32_vec(b_vec.data(), f_vec.data(), n);
        for (size_t i = 0; i < n; ++i) f_ref[i] = bf16_to_f32(b_vec[i]);
        HM_CHECK(f_vec == f_ref);
    }

    // Bidirectional SIMD attention parity vs exact scalar oracle on HD=72 (hd_pad=80) & HD=20 (hd_pad=32).
    for (const auto [seq_len, hd] : {std::pair<uint32_t, uint32_t>{19u, 72u},
                                     std::pair<uint32_t, uint32_t>{7u, 20u}}) {
        const uint32_t hd_pad = (hd + 15u) & ~15u;
        std::vector<float> q(seq_len * hd_pad, 0.0f), k(seq_len * hd_pad, 0.0f),
            v(seq_len * hd_pad, 0.0f);
        for (uint32_t i = 0; i < seq_len; ++i) {
            for (uint32_t d = 0; d < hd; ++d) {
                q[i * hd_pad + d] = dist(rng) * 0.25f;
                k[i * hd_pad + d] = dist(rng) * 0.25f;
                v[i * hd_pad + d] = dist(rng) * 0.25f;
            }
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> out_simd(seq_len * hd_pad, 0.0f), scores(seq_len, 0.0f);
        HM_CHECK(attn_bidirectional_head_f32(q.data(), k.data(), v.data(), out_simd.data(),
                                             scores.data(), seq_len, hd_pad, scale));
        for (uint32_t qi = 0; qi < seq_len; ++qi) {
            std::vector<float> s_ref(seq_len);
            for (uint32_t ki = 0; ki < seq_len; ++ki) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; ++d) {
                    dot += static_cast<double>(q[qi * hd_pad + d]) * k[ki * hd_pad + d];
                }
                s_ref[ki] = static_cast<float>(dot * scale);
            }
            HM_CHECK(softmax_inplace_f32(s_ref.data(), seq_len));
            for (uint32_t d = 0; d < hd; ++d) {
                double ref = 0.0;
                for (uint32_t ki = 0; ki < seq_len; ++ki) {
                    ref += static_cast<double>(s_ref[ki]) * v[ki * hd_pad + d];
                }
                HM_CHECK_NEAR(out_simd[qi * hd_pad + d], ref, 1e-5);
            }
        }
    }

    // Causal GQA dot/axpy FP32xBF16 parity across dim=128 (ERNIE) and odd dim=37.
    for (uint32_t dim : {128u, 37u, 8u}) {
        std::vector<float> q(dim), o_simd(dim, 0.5f), o_ref(dim, 0.5f);
        std::vector<uint16_t> kv_bf16(dim);
        for (uint32_t d = 0; d < dim; ++d) {
            q[d] = dist(rng);
            kv_bf16[d] = f32_to_bf16(dist(rng));
        }
        double dot_ref = 0.0;
        for (uint32_t d = 0; d < dim; ++d) dot_ref += static_cast<double>(q[d]) * bf16_to_f32(kv_bf16[d]);
        HM_CHECK_NEAR(dot_f32_bf16_vec(q.data(), kv_bf16.data(), dim), dot_ref, 1e-4);

        axpy_f32_bf16_vec(o_simd.data(), 0.375f, kv_bf16.data(), dim);
        for (uint32_t d = 0; d < dim; ++d) o_ref[d] += 0.375f * bf16_to_f32(kv_bf16[d]);
        for (uint32_t d = 0; d < dim; ++d) HM_CHECK_NEAR(o_simd[d], o_ref[d], 1e-5);
    }

    std::cout << "[PASS] LayerNorm, RMSNorm, GELU (exact & tanh), SiLU, Softmax & SIMD attn tests\n";
}

} // namespace

int main() {
    test_bf16_rne();
    test_gemm_shapes_and_invariance();
    test_norms_and_activations();
    return 0;
}
