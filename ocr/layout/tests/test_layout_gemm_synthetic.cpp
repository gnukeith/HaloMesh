// Synthetic bitwise regression test for the CPU matrix inner kernels used by
// PP-DocLayoutV4 linear and convolution paths. Expected values follow the
// documented accumulation order (FMA sequence per dot product and the
// established panel grouping), never the implementation under test.
#include "ops.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using hm::layout::ops::Act;
using hm::layout::ops::ExecPool;

int g_failed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

uint32_t bits(float v) { return std::bit_cast<uint32_t>(v); }

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool same_bits_as_u32(const std::vector<float> &a, const std::vector<uint32_t> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (bits(a[i]) != b[i]) return false;
    }
    return true;
}

size_t first_mismatch(const std::vector<float> &a, const std::vector<uint32_t> &b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (bits(a[i]) != b[i]) return i;
    }
    return n;
}

std::vector<uint32_t> bits_of(const std::vector<float> &v) {
    std::vector<uint32_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bits(v[i]);
    return out;
}

// Deterministic finite inputs with wide exponents and cancellation pairs.
std::vector<float> make_values(size_t n, uint32_t seed, bool cancellation) {
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        const float u = unit(rng);
        if (!cancellation) {
            v[i] = u * 1.5f;
        } else if ((i % 5u) == 0u) {
            v[i] = std::copysign(1.0e18f, u);
        } else if ((i % 5u) == 1u) {
            v[i] = std::copysign(1.0e18f, -u);
        } else if ((i % 5u) == 2u) {
            v[i] = u * 1.0e-9f;
        } else if ((i % 5u) == 3u) {
            v[i] = u * 17.25f;
        } else {
            v[i] = u * 0.5f;
        }
    }
    return v;
}

size_t panel_size(size_t area, size_t k) {
    return area == 1 ? (k > 192u && k < 384u ? (k + 1u) / 2u : 192u) : 16u * area;
}

// C[M, N] = A[M, K] * B[K, N] (+ row_bias[M] as the initial accumulator).
void ref_gemm_direct(const std::vector<float> &a,
                     const std::vector<float> &b,
                     const std::vector<float> &row_bias,
                     bool has_row_bias,
                     size_t m,
                     size_t n,
                     size_t k,
                     size_t ldc,
                     std::vector<float> &c) {
    c.assign(m * ldc, 0.0f);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            float acc = has_row_bias ? row_bias[i] : 0.0f;
            for (size_t t = 0; t < k; ++t) {
                acc = std::fma(a[i * k + t], b[t * n + j], acc);
            }
            c[i * ldc + j] = acc;
        }
    }
}

// Expected output of linear_f32(X[M,K], W[N,K]^T + bias[N], Act::None).
void ref_linear(const std::vector<float> &x,
                const std::vector<float> &w,
                const std::vector<float> &bias,
                bool has_bias,
                size_t m,
                size_t k,
                size_t n,
                std::vector<uint32_t> &out_bits) {
    out_bits.resize(m * n);
    const size_t kp = panel_size(1u, k);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j0 = 0; j0 < n; j0 += 32u) {
            const size_t jlen = std::min<size_t>(32u, n - j0);
            for (size_t c = 0; c < jlen; ++c) {
                const size_t j = j0 + c;
                float acc = 0.0f;
                bool have_acc = false;
                for (size_t first = 0; first < k; first += kp) {
                    const size_t count = std::min(kp, k - first);
                    float dot = 0.0f;
                    for (size_t t = 0; t < count; ++t) {
                        dot = std::fma(x[i * k + first + t], w[j * k + first + t], dot);
                    }
                    if (!have_acc) {
                        acc = has_bias ? bias[j] + dot : dot;
                        have_acc = true;
                    } else {
                        acc = acc + dot;
                    }
                }
                out_bits[i * n + j] = bits(acc);
            }
        }
    }
}

void ref_conv2d(const std::vector<float> &x,
                const std::vector<float> &w,
                const std::vector<float> &bias,
                bool has_bias,
                size_t c_in,
                size_t h_in,
                size_t w_in,
                size_t c_out,
                size_t kh,
                size_t kw,
                size_t stride,
                size_t pad,
                size_t dilation,
                std::vector<uint32_t> &out_bits) {
    const size_t eff_kh = (kh - 1u) * dilation + 1u;
    const size_t eff_kw = (kw - 1u) * dilation + 1u;
    const size_t h_out = (h_in + 2u * pad - eff_kh) / stride + 1u;
    const size_t w_out = (w_in + 2u * pad - eff_kw) / stride + 1u;
    const size_t hw_in = h_in * w_in;
    const size_t hw_out = h_out * w_out;
    const size_t area = kh * kw;
    const size_t k_col = c_in * area;
    const bool fast1x1 = (kh == 1u && kw == 1u && stride == 1u && pad == 0u);
    out_bits.resize(c_out * hw_out);
    const size_t kp = panel_size(fast1x1 ? 1u : area, fast1x1 ? c_in : k_col);

    for (size_t co = 0; co < c_out; ++co) {
        for (size_t oy = 0; oy < h_out; ++oy) {
            for (size_t ox = 0; ox < w_out; ++ox) {
                const size_t pos = oy * w_out + ox;
                float acc = 0.0f;
                bool have_acc = false;
                if (fast1x1) {
                    for (size_t first = 0; first < c_in; first += kp) {
                        const size_t count = std::min(kp, c_in - first);
                        float dot = 0.0f;
                        for (size_t t = 0; t < count; ++t) {
                            dot = std::fma(w[co * c_in + first + t],
                                           x[(first + t) * hw_in + pos], dot);
                        }
                        if (!have_acc) {
                            acc = has_bias ? bias[co] + dot : dot;
                            have_acc = true;
                        } else {
                            acc = acc + dot;
                        }
                    }
                } else {
                    for (size_t first = 0; first < k_col; first += kp) {
                        const size_t count = std::min(kp, k_col - first);
                        const size_t block = count / area;
                        float dot = 0.0f;
                        for (size_t t = 0; t < count; ++t) {
                            const size_t s_idx = t / block;
                            const size_t ch_idx = t % block;
                            const size_t p = ch_idx * area + s_idx;
                            const size_t global = first + p;
                            const size_t ci = global / area;
                            const size_t ksp = global % area;
                            const size_t ky = ksp / kw;
                            const size_t kx = ksp % kw;
                            const ptrdiff_t iy =
                                static_cast<ptrdiff_t>(oy * stride) +
                                static_cast<ptrdiff_t>(ky * dilation) -
                                static_cast<ptrdiff_t>(pad);
                            const ptrdiff_t ix =
                                static_cast<ptrdiff_t>(ox * stride) +
                                static_cast<ptrdiff_t>(kx * dilation) -
                                static_cast<ptrdiff_t>(pad);
                            const float xv = (iy >= 0 && iy < static_cast<ptrdiff_t>(h_in) &&
                                              ix >= 0 && ix < static_cast<ptrdiff_t>(w_in))
                                                 ? x[ci * hw_in +
                                                     static_cast<size_t>(iy) * w_in +
                                                     static_cast<size_t>(ix)]
                                                 : 0.0f;
                            dot = std::fma(w[co * k_col + global], xv, dot);
                        }
                        if (!have_acc) {
                            acc = has_bias ? bias[co] + dot : dot;
                            have_acc = true;
                        } else {
                            acc = acc + dot;
                        }
                    }
                }
                out_bits[co * hw_out + pos] = bits(acc);
            }
        }
    }
}

void test_gemm_shapes() {
    const size_t ms[] = {1, 5, 6, 11, 12, 13, 17, 18, 24, 25, 37};
    const size_t ns[] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65};
    const size_t ks[] = {1, 7, 16, 144, 192};
    size_t case_id = 0;
    for (size_t m : ms) {
        for (size_t n : ns) {
            for (size_t k : ks) {
                const bool cancel = ((case_id++ % 3u) == 0u);
                auto a = make_values(m * k, static_cast<uint32_t>(100 + case_id), cancel);
                auto b = make_values(k * n, static_cast<uint32_t>(200 + case_id), cancel);
                auto rb = make_values(m, static_cast<uint32_t>(300 + case_id), cancel);
                for (int bias_mode = 0; bias_mode < 2; ++bias_mode) {
                    std::vector<float> c(m * n, -999.0f);
                    hm::layout::ops::gemm_nn_f32(a.data(), b.data(), c.data(), m, n, k, n,
                                                 bias_mode ? rb.data() : nullptr);
                    std::vector<float> ref;
                    ref_gemm_direct(a, b, rb, bias_mode != 0, m, n, k, n, ref);
                    const auto ref_bits = bits_of(ref);
                    if (!same_bits_as_u32(c, ref_bits)) {
                        std::fprintf(stderr, "gemm mismatch m=%zu n=%zu k=%zu bias=%d at %zu\n",
                                     m, n, k, bias_mode, first_mismatch(c, ref_bits));
                        CHECK(false);
                    }
                }
            }
        }
    }
}

void test_linear_shapes() {
    ExecPool pool(1);
    const size_t ms[] = {1, 7, 12, 13, 24, 37, 53};
    const size_t ns[] = {1, 15, 25, 31, 32, 33, 53, 65};
    const size_t ks[] = {1, 16, 144, 192, 256, 299, 300};
    size_t case_id = 0;
    for (size_t m : ms) {
        for (size_t n : ns) {
            for (size_t k : ks) {
                const bool cancel = ((case_id++ % 2u) == 0u);
                auto x = make_values(m * k, static_cast<uint32_t>(400 + case_id), cancel);
                auto w = make_values(n * k, static_cast<uint32_t>(500 + case_id), cancel);
                auto bias = make_values(n, static_cast<uint32_t>(600 + case_id), cancel);
                std::vector<float> w_packed(n * k);
                hm::layout::ops::pack_linear_weight_f32(w.data(), w_packed.data(), k, n);
                for (int bias_mode = 0; bias_mode < 2; ++bias_mode) {
                    std::vector<float> y(m * n, -999.0f);
                    std::vector<float> yp(m * n, -888.0f);
                    hm::layout::ops::linear_f32(pool, x.data(), w.data(),
                                                bias_mode ? bias.data() : nullptr, y.data(), m,
                                                k, n, Act::None);
                    hm::layout::ops::linear_f32(pool, x.data(), w.data(),
                                                bias_mode ? bias.data() : nullptr, yp.data(), m,
                                                k, n, Act::None, w_packed.data());
                    std::vector<uint32_t> ref_bits;
                    ref_linear(x, w, bias, bias_mode != 0, m, k, n, ref_bits);
                    if (!same_bits_as_u32(y, ref_bits) || !same_bits(y, yp)) {
                        std::fprintf(stderr, "linear mismatch m=%zu n=%zu k=%zu bias=%d at %zu\n",
                                     m, n, k, bias_mode, first_mismatch(y, ref_bits));
                        CHECK(false);
                    }
                }
            }
        }
    }
}

void test_conv_shapes() {
    ExecPool pool(1);
    struct Case {
        size_t ci, co, h, w, kh, kw, stride, pad, dil;
    };
    const Case cases[] = {
        {32, 24, 7, 7, 3, 3, 1, 1, 1},    // two full 16-channel conv panels
        {17, 13, 6, 5, 3, 3, 1, 1, 1},    // partial final channel panel
        {8, 12, 5, 5, 3, 3, 2, 1, 1},     // stride 2, rows exactly 12
        {16, 25, 4, 4, 2, 2, 1, 0, 1},    // 2x2 kernel, e.g. stem2
        {100, 37, 4, 5, 1, 1, 1, 0, 1},   // 1x1 direct panel (k <= 192)
        {256, 37, 3, 4, 1, 1, 1, 0, 1},   // 1x1 split panel (192 < k < 384)
        {300, 13, 3, 3, 1, 1, 1, 0, 1},   // 1x1 split panel, non-multiple k
        {16, 12, 5, 5, 1, 1, 1, 0, 1},    // 1x1 exact 12-row block
    };
    size_t case_id = 0;
    for (const Case &c : cases) {
        const bool cancel = ((case_id++ % 2u) == 0u);
        const auto x = make_values(c.ci * c.h * c.w, static_cast<uint32_t>(700 + case_id), cancel);
        const auto w =
            make_values(c.co * c.ci * c.kh * c.kw, static_cast<uint32_t>(800 + case_id), cancel);
        const auto bias = make_values(c.co, static_cast<uint32_t>(900 + case_id), cancel);
        const size_t h_out = (c.h + 2u * c.pad - ((c.kh - 1u) * c.dil + 1u)) / c.stride + 1u;
        const size_t w_out = (c.w + 2u * c.pad - ((c.kw - 1u) * c.dil + 1u)) / c.stride + 1u;
        for (int bias_mode = 0; bias_mode < 2; ++bias_mode) {
            std::vector<float> y(c.co * h_out * w_out, -999.0f);
            hm::layout::ops::conv2d_f32(
                pool, x.data(), c.ci, c.h, c.w, w.data(), bias_mode ? bias.data() : nullptr, c.co,
                c.kh, c.kw, c.stride, c.pad, c.dil, nullptr, Act::None, y.data());
            std::vector<uint32_t> ref_bits;
            ref_conv2d(x, w, bias, bias_mode != 0, c.ci, c.h, c.w, c.co, c.kh, c.kw, c.stride,
                       c.pad, c.dil, ref_bits);
            if (!same_bits_as_u32(y, ref_bits)) {
                std::fprintf(stderr,
                             "conv mismatch ci=%zu co=%zu h=%zu w=%zu k=%zux%zu bias=%d at %zu\n",
                             c.ci, c.co, c.h, c.w, c.kh, c.kw, bias_mode,
                             first_mismatch(y, ref_bits));
                CHECK(false);
            }
        }
    }
}

void test_thread_determinism() {
    const size_t ci = 32, co = 24, h = 7, w = 7;
    auto x = make_values(ci * h * w, 1111, true);
    auto wt = make_values(co * ci * 3 * 3, 2222, true);
    auto bias = make_values(co, 3333, true);
    std::vector<float> y1(co * h * w, -1.0f), y4(co * h * w, -2.0f), y16(co * h * w, -3.0f);
    ExecPool pool1(1), pool4(4), pool16(16);
    hm::layout::ops::conv2d_f32(pool1, x.data(), ci, h, w, wt.data(), bias.data(), co, 3, 3, 1, 1,
                                1, nullptr, Act::None, y1.data());
    hm::layout::ops::conv2d_f32(pool4, x.data(), ci, h, w, wt.data(), bias.data(), co, 3, 3, 1, 1,
                                1, nullptr, Act::None, y4.data());
    hm::layout::ops::conv2d_f32(pool16, x.data(), ci, h, w, wt.data(), bias.data(), co, 3, 3, 1, 1,
                                1, nullptr, Act::None, y16.data());
    CHECK(same_bits(y1, y4));
    CHECK(same_bits(y1, y16));
}

} // namespace

int main() {
    test_gemm_shapes();
    test_linear_shapes();
    test_conv_shapes();
    test_thread_determinism();
    if (g_failed != 0) {
        std::fprintf(stderr, "%d synthetic layout kernel checks failed\n", g_failed);
        return 1;
    }
    std::printf("layout synthetic GEMM tests PASSED\n");
    return 0;
}
