// Synthetic bitwise regression test for the general conv2d im2col packing
// path, including multiple spatial tiles, row-crossing tiles, stride,
// dilation, asymmetric kernels and cancellation-heavy inputs.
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

std::vector<float> make_values(size_t n, uint32_t seed, bool cancellation) {
    std::vector<float> v(n);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (size_t i = 0; i < n; ++i) {
        const float u = unit(rng);
        if (!cancellation) {
            v[i] = u * 1.25f;
        } else if ((i % 6u) == 0u) {
            v[i] = std::copysign(1.0e18f, u);
        } else if ((i % 6u) == 1u) {
            v[i] = std::copysign(1.0e18f, -u);
        } else if ((i % 6u) == 2u) {
            v[i] = u * 1.0e-9f;
        } else if ((i % 6u) == 3u) {
            v[i] = -0.0f * u;
        } else if ((i % 6u) == 4u) {
            v[i] = u * 13.5f;
        } else {
            v[i] = u * 0.5f;
        }
    }
    return v;
}

size_t panel_size(size_t area, size_t k) {
    return area == 1 ? (k > 192u && k < 384u ? (k + 1u) / 2u : 192u) : 16u * area;
}

void ref_conv2d(const std::vector<float> &x,
                const std::vector<float> &w,
                const std::vector<float> &bias,
                bool has_bias,
                bool relu,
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
    const bool fast1x1 = (kh == 1u && kw == 1u && stride == 1u && pad == 0u && dilation == 1u);
    out_bits.resize(c_out * hw_out);
    const size_t kp = fast1x1 ? panel_size(1u, c_in) : panel_size(area, k_col);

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
                if (relu && acc < 0.0f) acc = 0.0f;
                out_bits[co * hw_out + pos] = bits(acc);
            }
        }
    }
}

struct Case {
    size_t ci, co, h, w, kh, kw, stride, pad, dil;
};

void test_conv_cases() {
    ExecPool pool(1);
    const Case cases[] = {
        {32, 24, 7, 7, 3, 3, 1, 1, 1},     // two full 16-channel conv panels
        {17, 13, 6, 5, 3, 3, 1, 1, 1},     // partial final channel panel
        {4, 2, 12, 100, 3, 3, 1, 1, 1},    // multi-tile, rows are 100 wide
        {2, 1, 20, 17, 3, 3, 1, 1, 1},     // tiles cross output row boundaries
        {1, 1, 40, 5, 3, 3, 1, 1, 1},      // 5-wide rows, many segments per tile
        {1, 1, 150, 1, 3, 3, 1, 1, 1},     // 1-wide rows, 128 segments per tile
        {1, 1, 1, 200, 3, 3, 1, 1, 1},     // single output row longer than tile
        {3, 2, 13, 17, 3, 3, 2, 1, 1},     // stride 2
        {2, 2, 11, 13, 3, 3, 1, 2, 2},     // dilation 2, pad 2
        {2, 2, 10, 12, 2, 2, 1, 0, 1},     // 2x2 kernel
        {2, 2, 8, 9, 1, 3, 1, 1, 1},       // 1x3 kernel
        {2, 2, 8, 9, 3, 1, 1, 1, 1},       // 3x1 kernel
        {3, 2, 9, 11, 3, 3, 2, 0, 1},      // stride 2, no padding
        {1, 1, 35, 6, 3, 3, 1, 1, 1},      // 210 outputs, tiles cross multiple rows
        {5, 3, 4, 4, 5, 5, 1, 2, 1},       // area 25 (> 9) order buffer path
        {4, 2, 7, 9, 1, 1, 1, 0, 1},       // 1x1 fast path unchanged
    };
    size_t case_id = 0;
    for (const Case &c : cases) {
        const bool cancel = ((case_id++ % 2u) == 0u);
        const auto x =
            make_values(c.ci * c.h * c.w, static_cast<uint32_t>(1100 + case_id), cancel);
        const auto w =
            make_values(c.co * c.ci * c.kh * c.kw, static_cast<uint32_t>(2100 + case_id), cancel);
        const auto bias = make_values(c.co, static_cast<uint32_t>(3100 + case_id), cancel);
        const size_t h_out =
            (c.h + 2u * c.pad - ((c.kh - 1u) * c.dil + 1u)) / c.stride + 1u;
        const size_t w_out =
            (c.w + 2u * c.pad - ((c.kw - 1u) * c.dil + 1u)) / c.stride + 1u;
        for (int bias_mode = 0; bias_mode < 2; ++bias_mode) {
            for (int relu = 0; relu < 2; ++relu) {
                std::vector<float> y(c.co * h_out * w_out, -999.0f);
                hm::layout::ops::conv2d_f32(
                    pool, x.data(), c.ci, c.h, c.w, w.data(),
                    bias_mode ? bias.data() : nullptr, c.co, c.kh, c.kw, c.stride, c.pad, c.dil,
                    nullptr, relu ? Act::ReLU : Act::None, y.data());
                std::vector<uint32_t> ref_bits;
                ref_conv2d(x, w, bias, bias_mode != 0, relu != 0, c.ci, c.h, c.w, c.co, c.kh, c.kw,
                           c.stride, c.pad, c.dil, ref_bits);
                if (!same_bits_as_u32(y, ref_bits)) {
                    std::fprintf(stderr,
                                 "conv pack mismatch idx=%zu ci=%zu co=%zu h=%zu w=%zu "
                                 "k=%zux%zu s=%zu p=%zu d=%zu bias=%d relu=%d at %zu\n",
                                 case_id - 1u, c.ci, c.co, c.h, c.w, c.kh, c.kw, c.stride, c.pad,
                                 c.dil, bias_mode, relu, first_mismatch(y, ref_bits));
                    CHECK(false);
                }
            }
        }
    }
}

void test_thread_determinism() {
    const size_t ci = 1, co = 1, h = 35, w = 6;
    auto x = make_values(ci * h * w, 4444, true);
    auto wt = make_values(co * ci * 3 * 3, 5555, true);
    auto bias = make_values(co, 6666, true);
    std::vector<float> y1(co * h * w, -1.0f), y2(co * h * w, -2.0f);
    ExecPool pool1(1), pool4(4);
    hm::layout::ops::conv2d_f32(pool1, x.data(), ci, h, w, wt.data(), bias.data(), co, 3, 3, 1, 1,
                                1, nullptr, Act::None, y1.data());
    hm::layout::ops::conv2d_f32(pool4, x.data(), ci, h, w, wt.data(), bias.data(), co, 3, 3, 1, 1,
                                1, nullptr, Act::None, y2.data());
    CHECK(same_bits(y1, y2));
}

} // namespace

int main() {
    test_conv_cases();
    test_thread_determinism();
    if (g_failed != 0) {
        std::fprintf(stderr, "%d synthetic conv im2col checks failed\n", g_failed);
        return 1;
    }
    std::printf("layout synthetic conv im2col tests PASSED\n");
    return 0;
}
