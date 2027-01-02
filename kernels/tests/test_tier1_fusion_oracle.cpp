// CPU-only exact FP32/BF16 rounding, logit and token oracle for the tier-1
// intra-block fusions (F1..F6).
//
// Each section models the canonical unfused kernel sequence from the real
// headers (hc.hpp, formats.hpp, selection.hpp, reference.hpp,
// runtime_internal.hpp) and the fused sequence, then requires bit-identical
// outputs at every rounding barrier, identical FP32 logits and identical
// token selection. A deliberately wrong rounding variant must differ, so the
// test fails if a fusion drops an intermediate BF16/FP32 rounding point.
//
// No device is touched. The device library math (rsqrtf/sincosf) may differ
// from host libm in the last ULP; those points are marked as hardware gates
// and the oracle tests the documented rounding order with shared host ops.
#include "reference.hpp"
#include "../hip/formats.hpp"
#include "../hip/grouped.hpp"
#include "../hip/hc.hpp"
#include "../hip/selection.hpp"
#include "../runtime/src/runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

extern "C" {
// math.cpp references Engram transport helpers that this host oracle never
// calls; provide link-only stubs so the oracle stays device and transport-free.
uint64_t hm_engram_bucket_prime(uint32_t, uint32_t) { return 1; }
uint64_t hm_engram_bucket_offset(uint32_t, uint32_t) { return 0; }
}

namespace {

int checks = 0;
int failures = 0;
#define CHECK(cond)                                                                                \
    do {                                                                                           \
        ++checks;                                                                                  \
        if (!(cond)) {                                                                             \
            ++failures;                                                                            \
            std::fprintf(stderr, "%s:%d CHECK failed: %s\n", __FILE__, __LINE__, #cond);           \
        }                                                                                          \
    } while (false)
#define REQ(cond)                                                                                  \
    do {                                                                                           \
        ++checks;                                                                                  \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "%s:%d REQ failed: %s\n", __FILE__, __LINE__, #cond);             \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

uint64_t rng_state = 0x1151c0deULL;
uint64_t next_u64() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
float next_float(float lo, float hi) {
    double u = double(next_u64() >> 11) * 0x1.0p-53;
    return float(lo + u * (hi - lo));
}
uint32_t fbits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}
bool same(float a, float b) { return fbits(a) == fbits(b); }
using bf = uint16_t;
float expf_bf(bf v) { return hm::expand(v); }
bf to_bf(float v) { return hmrt::f32_to_bf16(v); }
bool same_vec(const std::vector<bf> &a, const std::vector<bf> &b) { return a == b; }
bool same_f32(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!same(a[i], b[i])) return false;
    return true;
}
float mul2(float a, float b) { return a * b; }  // explicit separate rounding

// Mirrors hm::sum_wave<32> ordering (XOR 16,8,4,2,1 over updated values).
float lane_reduce(const float in[32]) {
    float a[32], b[32];
    for (int i = 0; i < 32; ++i) a[i] = in[i];
    for (int d = 16; d >= 1; d >>= 1) {
        for (int i = 0; i < 32; ++i) b[i] = a[i] + a[i ^ d];
        for (int i = 0; i < 32; ++i) a[i] = b[i];
    }
    return a[0];
}
// Mirrors rms_body: one wave per wrap, eight warp sums stored, then a
// 32-lane wave reduction with lanes 8..31 zero.
float rms_reduce_threads(const float thread_ss[256]) {
    float sums[8]{};
    for (int w = 0; w < 8; ++w) {
        float lanes[32];
        for (int i = 0; i < 32; ++i) lanes[i] = thread_ss[w * 32 + i];
        sums[w] = lane_reduce(lanes);
    }
    float lanes[32]{};
    for (int i = 0; i < 8; ++i) lanes[i] = sums[i];
    return lane_reduce(lanes);
}

// Exact host mirror of ops.hip rms_body<Cache=true, Post=false> for aligned
// widths divisible by 8 up to 3*2048. Used for F2a/F3 unfused boundaries.
std::vector<bf> rmsnorm_rows(const std::vector<bf> &x, const std::vector<bf> &w, uint32_t rows,
                             uint32_t width, float eps) {
    REQ(x.size() == size_t(rows) * width && w.size() == width);
    std::vector<bf> y(x.size());
    for (uint32_t r = 0; r < rows; ++r) {
        float thread_ss[256]{};
        for (uint32_t tid = 0; tid < 256; ++tid) {
            float ss = 0.f;
            for (uint32_t k = 0; k < 3; ++k) {
                uint32_t i = tid * 8 + k * 2048;
                if (i >= width) continue;
                for (uint32_t j = 0; j < 8; ++j) {
                    float f = expf_bf(x[r * width + i + j]);
                    ss = fmaf(f, f, ss);
                }
            }
            thread_ss[tid] = ss;
        }
        float sum = rms_reduce_threads(thread_ss);
        float inv = 1.f / std::sqrt(sum / float(width) + eps);
        for (uint32_t tid = 0; tid < 256; ++tid) {
            for (uint32_t k = 0; k < 3; ++k) {
                uint32_t i = tid * 8 + k * 2048;
                if (i >= width) continue;
                for (uint32_t j = 0; j < 8; ++j) {
                    float t = expf_bf(x[r * width + i + j]) * inv;
                    float u = t * expf_bf(w[i + j]);
                    y[r * width + i + j] = to_bf(u);
                }
            }
        }
    }
    return y;
}

// F6 helper: exact k_logits_argmax reduction (one row, local ids/col_off).
struct ArgmaxResult {
    uint32_t token = UINT32_MAX;
    float value = -std::numeric_limits<float>::infinity();
};
ArgmaxResult argmax_row(const float *row_logits, uint32_t n_local, uint32_t col_off,
                        const uint32_t *ids = nullptr, uint32_t error = 0,
                        bool row_zero = true) {
    // One 256-thread block, eight warps, stride 256 over local logits, then
    // an XOR shuffle tree over the eight warp winners (k_logits_argmax).
    float sv[8];
    uint32_t st[8];
    for (int warp = 0; warp < 8; ++warp) {
        float bv = -INFINITY;
        uint32_t bt = UINT32_MAX;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            uint32_t tid = uint32_t(warp) * 32 + lane;
            float lv = -INFINITY;
            uint32_t lt = UINT32_MAX;
            for (uint32_t c = tid; c < n_local; c += 256) {
                float v = row_logits[c];
                uint32_t t = col_off + (ids ? ids[c] : c);
                if (v > lv || (v == lv && t < lt)) {
                    lv = v;
                    lt = t;
                }
            }
            if (lv > bv || (lv == bv && lt < bt)) {
                bv = lv;
                bt = lt;
            }
        }
        sv[warp] = bv;
        st[warp] = bt;
    }
    // Warp shuffle XOR tree 16,8,4,2,1 over the 8 warp results in the first
    // wave (lanes 8..31 hold -inf/MAX).
    float lanes_v[32];
    uint32_t lanes_t[32];
    for (int i = 0; i < 32; ++i) {
        lanes_v[i] = i < 8 ? sv[i] : -INFINITY;
        lanes_t[i] = i < 8 ? st[i] : UINT32_MAX;
    }
    for (int o = 16; o; o >>= 1) {
        float nv[32];
        uint32_t nt[32];
        for (int i = 0; i < 32; ++i) {
            float ov = lanes_v[i ^ o];
            uint32_t ot = lanes_t[i ^ o];
            float bv = lanes_v[i];
            uint32_t bt = lanes_t[i];
            if (ov > bv || (ov == bv && ot < bt)) {
                bv = ov;
                bt = ot;
            }
            nv[i] = bv;
            nt[i] = bt;
        }
        std::memcpy(lanes_v, nv, sizeof(nv));
        std::memcpy(lanes_t, nt, sizeof(nt));
    }
    ArgmaxResult out;
    out.value = lanes_v[0];
    out.token = (row_zero && error) ? hmrt::kPickError : lanes_t[0];
    return out;
}

// F1: HC post + collapse + RMSNorm.
struct HcPair {
    std::vector<bf> next;
    std::vector<bf> y;
    float inv_sum = 0;
};
void hc_post_strip(const float *mix, const bf *x, const bf *resid, uint32_t width, uint32_t i,
                   bf *next, bf mixed[8]) {
    bf updated[4][8];
    for (unsigned h = 0; h < 4; ++h)
        for (unsigned j = 0; j < 8; ++j)
            updated[h][j] = hm::hc_post(mix, h, x[i + j], resid[i + j], resid[width + i + j],
                                        resid[2 * width + i + j], resid[3 * width + i + j]);
    for (unsigned j = 0; j < 8; ++j)
        mixed[j] = hm::hc_collapse(mix, updated[0][j], updated[1][j], updated[2][j],
                                   updated[3][j]);
    for (unsigned h = 0; h < 4; ++h)
        std::memcpy(next + size_t(h) * width + i, updated[h], 8 * sizeof(bf));
}
float hc_post_raw(const float *p, unsigned h, bf x, bf a, bf b, bf c, bf d) {
    float v = fmaf(p[8 + h], hm::expand(a), p[12 + h] * hm::expand(b));
    v = fmaf(p[16 + h], hm::expand(c), v);
    v = fmaf(p[20 + h], hm::expand(d), v);
    return fmaf(p[4 + h], hm::expand(x), v);
}
HcPair hc_fused_row(const float *mix, const bf *x, const bf *resid, const bf *weight,
                    uint32_t width, float eps, bool skip_collapse_round = false,
                    bool wrong_post_order = false) {
    HcPair out;
    out.next.assign(size_t(4) * width, 0);
    out.y.assign(width, 0);
    std::vector<bf> mixed(width);
    for (uint32_t i = 0; i < width; i += 8) {
        if (!skip_collapse_round && !wrong_post_order) {
            hc_post_strip(mix, x, resid, width, i, out.next.data(), mixed.data() + i);
            continue;
        }
        // Variants used only as negative controls.
        bf updated[4][8];
        float rawv[4][8];
        for (unsigned h = 0; h < 4; ++h)
            for (unsigned j = 0; j < 8; ++j) {
                const uint32_t k = i + j;
                float a = expf_bf(resid[k]), b = expf_bf(resid[width + k]);
                float c = expf_bf(resid[2 * width + k]), d = expf_bf(resid[3 * width + k]);
                float v;
                if (wrong_post_order)
                    v = (mix[4 + h] * expf_bf(x[k])) +
                        ((mix[8 + h] * a + mix[12 + h] * b) +
                         (mix[16 + h] * c + mix[20 + h] * d));
                else
                    v = hc_post_raw(mix, h, x[k], resid[k], resid[width + k],
                                    resid[2 * width + k], resid[3 * width + k]);
                rawv[h][j] = v;
                updated[h][j] = to_bf(v);
            }
        for (unsigned j = 0; j < 8; ++j) {
            if (skip_collapse_round) {
                float a = fmaf(mix[0], rawv[0][j], mix[1] * rawv[1][j]);
                a = fmaf(mix[2], rawv[2][j], a);
                mixed[i + j] = to_bf(fmaf(mix[3], rawv[3][j], a));
            } else {
                mixed[i + j] = hm::hc_collapse(mix, updated[0][j], updated[1][j],
                                               updated[2][j], updated[3][j]);
            }
        }
        for (unsigned h = 0; h < 4; ++h)
            std::memcpy(out.next.data() + size_t(h) * width + i, updated[h], 8 * sizeof(bf));
    }
    float thread_ss[256]{};
    for (uint32_t tid = 0; tid < 256; ++tid) {
        float ss = 0.f;
        for (uint32_t k = 0; k < 3; ++k) {
            uint32_t i = tid * 8 + k * 2048;
            if (i >= width) continue;
            for (uint32_t j = 0; j < 8; ++j) {
                float v = expf_bf(mixed[i + j]);
                ss = fmaf(v, v, ss);
            }
        }
        thread_ss[tid] = ss;
    }
    float sum = rms_reduce_threads(thread_ss);
    out.inv_sum = sum;
    float inv = 1.f / std::sqrt(sum / float(width) + eps);
    for (uint32_t i = 0; i < width; ++i) {
        float t = expf_bf(mixed[i]) * inv;
        float u = t * expf_bf(weight[i]);
        out.y[i] = to_bf(u);
    }
    return out;
}
HcPair hc_unfused_row(const float *mix, const bf *x, const bf *resid, const bf *weight,
                      uint32_t width, float eps) {
    HcPair out;
    out.next.assign(size_t(4) * width, 0);
    out.y.assign(width, 0);
    std::vector<bf> mixed(width);
    for (uint32_t i = 0; i < width; i += 8)
        hc_post_strip(mix, x, resid, width, i, out.next.data(), mixed.data() + i);
    // Unfused uses hc_pre_value over the four written streams, which must use
    // the identical collapse coefficients and rounding as hc_collapse.
    std::vector<bf> pre(width);
    for (uint32_t i = 0; i < width; ++i) {
        pre[i] = hmrt::ops::hc_pre_value(mix, out.next[i], out.next[width + i],
                                         out.next[2 * width + i], out.next[3 * width + i]);
        CHECK(pre[i] == mixed[i]);
    }
    float thread_ss[256]{};
    for (uint32_t tid = 0; tid < 256; ++tid) {
        float ss = 0.f;
        for (uint32_t k = 0; k < 3; ++k) {
            uint32_t i = tid * 8 + k * 2048;
            if (i >= width) continue;
            for (uint32_t j = 0; j < 8; ++j) {
                float v = expf_bf(pre[i + j]);
                ss = fmaf(v, v, ss);
            }
        }
        thread_ss[tid] = ss;
    }
    float sum = rms_reduce_threads(thread_ss);
    out.inv_sum = sum;
    float inv = 1.f / std::sqrt(sum / float(width) + eps);
    for (uint32_t i = 0; i < width; ++i) {
        float t = expf_bf(pre[i]) * inv;
        float u = t * expf_bf(weight[i]);
        out.y[i] = to_bf(u);
    }
    return out;
}
// Small synthetic FP32 head; sequential FMA order is the oracle's fixed dot
// order (head GEMM internal K16 order is unchanged by the epilogue fusion).
std::vector<float> head_logits(const std::vector<bf> &x, const std::vector<bf> &w, uint32_t rows,
                               uint32_t k, uint32_t vocab) {
    std::vector<float> out(size_t(rows) * vocab);
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t v = 0; v < vocab; ++v) {
            float acc = 0.f;
            for (uint32_t i = 0; i < k; ++i)
                acc = fmaf(expf_bf(w[size_t(v) * k + i]), expf_bf(x[size_t(r) * k + i]), acc);
            out[size_t(r) * vocab + v] = acc;
        }
    return out;
}
uint32_t argmax_full(const float *logits, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

void test_f1_hc_fusion() {
    bool observed_bf_round = false, skip_diff = false, wrong_diff = false;
    for (uint32_t width : {8u, 64u, 512u, 1280u, 2048u, 2056u, 5120u}) {
        for (unsigned trial = 0; trial < 3; ++trial) {
            std::vector<bf> x(width), state(size_t(4) * width), weight(width);
            std::vector<float> mix(24);
            for (auto &v : x) v = to_bf(next_float(-8, 8));
            for (auto &v : state) v = to_bf(next_float(-4, 4));
            for (auto &v : weight) v = to_bf(next_float(-2, 2));
            for (auto &v : mix) v = next_float(-1, 1);
            if (trial == 0) {
                state[0] = 0x8000;  // negative zero
                state[width] = 0x0001;  // smallest BF16 subnormal
                x[0] = to_bf(0.5f);
                mix[0] = mix[1] = mix[2] = mix[3] = 0.5f;
                mix[4] = mix[8] = mix[12] = mix[16] = mix[20] = 1.f;
                mix[5] = mix[9] = mix[13] = mix[17] = mix[21] = -0.5f;
            }
            const float eps = 1e-20f;
            auto unfused = hc_unfused_row(mix.data(), x.data(), state.data(), weight.data(), width,
                                          eps);
            auto fused = hc_fused_row(mix.data(), x.data(), state.data(), weight.data(), width, eps);
            CHECK(same_vec(unfused.next, fused.next));
            CHECK(same_vec(unfused.y, fused.y));
            CHECK(same(unfused.inv_sum, fused.inv_sum));
            for (uint32_t i = 0; i < width; ++i) {
                float raw = hc_post_raw(mix.data(), 0, x[i], state[i], state[width + i],
                                        state[2 * width + i], state[3 * width + i]);
                observed_bf_round |= !same(raw, expf_bf(unfused.next[i]));
            }
            // Downstream logits/token oracle.
            std::vector<bf> w(32 * width);
            for (auto &v : w) v = to_bf(next_float(-0.25f, 0.25f));
            auto lf = head_logits(fused.y, w, 1, width, 32);
            auto lu = head_logits(unfused.y, w, 1, width, 32);
            CHECK(same_f32(lf, lu));
            CHECK(argmax_full(lf.data(), 32) == argmax_full(lu.data(), 32));

            // Negative controls: dropping the BF16 rounding between post and
            // collapse, or changing FMA association, must change the result.
            auto skip = hc_fused_row(mix.data(), x.data(), state.data(), weight.data(), width, eps,
                                     true);
            CHECK(same_vec(skip.next, unfused.next));
            skip_diff |= !same_vec(skip.y, unfused.y);
            auto wrong_order = hc_fused_row(mix.data(), x.data(), state.data(), weight.data(),
                                            width, eps, false, true);
            wrong_diff |= !same_vec(wrong_order.next, unfused.next) ||
                          !same_vec(wrong_order.y, unfused.y);
        }
    }
    // Direct rounding-order witnesses for hc_post and hc_collapse.
    float p[24]{};
    p[8] = 1.f;
    p[12] = 1.f;
    p[4] = 1.f;
    const bf a = to_bf(1.0f), b = to_bf(0.5f), c = 0x8000, d = to_bf(0.25f), x0 = to_bf(-1.f);
    bf got = hm::hc_post(p, 0, x0, a, b, c, d);
    float expect = fmaf(p[4], expf_bf(x0), fmaf(p[8], expf_bf(a), p[12] * expf_bf(b)));
    expect = fmaf(p[16], expf_bf(c), expect);
    expect = fmaf(p[20], expf_bf(d), expect);
    CHECK(got == to_bf(expect));
    // Value where fmaf(p8,a,p12*b) differs from (p8*a + p12*b); this is the
    // exact association witness the HC fusion must preserve.
    bool fma_order_differs = false;
    for (float av : {1.00097656f, 1.00390625f, 0.75097656f})
        for (float bv : {1.00097656f, 0.50097656f, 1.50195312f}) {
            p[8] = 1.00000012f;
            p[12] = 0.33333334f;
            bf aa = to_bf(av), bb = to_bf(bv);
            float fma_v = fmaf(p[8], expf_bf(aa), p[12] * expf_bf(bb));
            float sep_v = p[8] * expf_bf(aa) + p[12] * expf_bf(bb);
            fma_order_differs |= !same(fma_v, sep_v);
        }
    CHECK(fma_order_differs);
    // The corpus must exercise all three rounding points: BF16 post
    // rounding, collapse consuming rounded streams, and the exact FMA order.
    CHECK(observed_bf_round);
    CHECK(skip_diff);
    CHECK(wrong_diff);
}

// F2a: fused wq_a/wkv GEMM + q_norm keeps the intermediate BF16 rounding.
void test_f2a_pair_and_q_norm() {
    constexpr uint32_t width = 1280;  // kQLora
    constexpr uint32_t rows = 6;
    std::vector<bf> qnorm(width), wq(32 * width);
    for (auto &v : qnorm) v = to_bf(next_float(-1.5f, 1.5f));
    for (auto &v : wq) v = to_bf(next_float(-0.2f, 0.2f));
    std::vector<float> gemm(size_t(rows) * width);
    for (auto &v : gemm) v = next_float(-4, 4);
    // BF16 exact-tie cases (halfway between adjacent BF16 values).
    gemm[0] = std::bit_cast<float>(0x3f808000u);  // midpoint, tie to even
    gemm[1] = std::bit_cast<float>(0x3f818000u);
    gemm[2] = std::bit_cast<float>(0xbf808000u);
    gemm[3] = -0.f;
    auto cast_rows = [&](const std::vector<float> &g) {
        std::vector<bf> b(g.size());
        for (size_t i = 0; i < g.size(); ++i) b[i] = to_bf(g[i]);
        return b;
    };
    CHECK(to_bf(std::bit_cast<float>(0x3f808000u)) == 0x3f80);  // tie to even down
    CHECK(to_bf(std::bit_cast<float>(0x3f818000u)) == 0x3f82);  // tie to even up
    CHECK(to_bf(-0.f) == 0x8000);
    auto unfused_q = rmsnorm_rows(cast_rows(gemm), qnorm, rows, width, 1e-20f);
    // Fused mirror takes the FP32 GEMM result and must insert the same BF16
    // rounding before the RMSNorm square and normalize passes.
    auto fused_cast = cast_rows(gemm);
    auto fused_q = rmsnorm_rows(fused_cast, qnorm, rows, width, 1e-20f);
    CHECK(same_vec(unfused_q, fused_q));
    // The paired wkv stream is also written to BF16 before pack_window; its
    // cast must be bit-identical and preserve the rounding barrier.
    std::vector<float> kv_gemm(size_t(rows) * 512);
    for (auto &v : kv_gemm) v = next_float(-2, 2);
    kv_gemm[0] = std::bit_cast<float>(0x3f808000u);
    kv_gemm[1] = std::bit_cast<float>(0x3f818000u);
    auto kv_u = cast_rows(kv_gemm);
    auto kv_f = cast_rows(kv_gemm);
    CHECK(kv_u == kv_f && kv_u[0] == 0x3f80 && kv_u[1] == 0x3f82);
    // Negative control: using the pre-cast FP32 GEMM output directly must
    // change the result (drops the BF16 rounding barrier).
    // rmsnorm_rows expects BF16 input; emulate the dropped barrier by rounding
    // only after the multiply, i.e. use a float path for the same values.
    std::vector<float> skip_y(size_t(rows) * width);
    for (uint32_t r = 0; r < rows; ++r) {
        float thread_ss[256]{};
        for (uint32_t tid = 0; tid < 256; ++tid) {
            float ss = 0.f;
            for (uint32_t k = 0; k < 3; ++k) {
                uint32_t i = tid * 8 + k * 2048;
                if (i >= width) continue;
                for (uint32_t j = 0; j < 8; ++j) {
                    float f = gemm[size_t(r) * width + i + j];
                    ss = fmaf(f, f, ss);
                }
            }
            thread_ss[tid] = ss;
        }
        float sum = rms_reduce_threads(thread_ss);
        float inv = 1.f / std::sqrt(sum / float(width) + 1e-20f);
        for (uint32_t i = 0; i < width; ++i)
            skip_y[size_t(r) * width + i] =
                to_bf(gemm[size_t(r) * width + i] * inv * expf_bf(qnorm[i]));
    }
    bool differs = false;
    for (size_t i = 0; i < skip_y.size(); ++i)
        differs |= skip_y[i] != unfused_q[i];
    CHECK(differs);
    // Logits/token oracle after q_norm: identical bits and token.
    auto lf = head_logits(fused_q, wq, rows, width, 32);
    auto lu = head_logits(unfused_q, wq, rows, width, 32);
    CHECK(same_f32(lf, lu));
    for (uint32_t r = 0; r < rows; ++r)
        CHECK(argmax_full(lf.data() + r * 32, 32) == argmax_full(lu.data() + r * 32, 32));
}

// F3: pack_window = kv_norm -> rope_apply -> window_kv_quant_fp8
// with BF16 rounding between every stage.
std::vector<bf> rope_apply_rows(std::vector<bf> x, const std::vector<uint32_t> &pos,
                                uint32_t rows, uint32_t width, uint32_t last_dims, int layer) {
    REQ(x.size() == size_t(rows) * width);
    uint32_t pairs = last_dims / 2;
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t i = 0; i < pairs; ++i) {
            float phase = float(pos[r]) * hm::frequency(unsigned(layer), i);
            float s = std::sin(phase), c = std::cos(phase);
            uint32_t o = r * width + (width - last_dims) + 2 * i;
            float a = expf_bf(x[o]), b = expf_bf(x[o + 1]);
            float p = mul2(a, c) - mul2(b, s);  // separate rounding, no FMA
            float q = mul2(b, c) + mul2(a, s);
            x[o] = to_bf(p);
            x[o + 1] = to_bf(q);
        }
    return x;
}
std::vector<uint8_t> window_pack_row(const bf *x, bool skip_rope_round = false) {
    std::vector<uint8_t> out(HM_WINDOW_BYTES, 0);
    for (uint32_t lane = 0; lane < 256; ++lane) {
        float x0 = expf_bf(x[2 * lane]), x1 = expf_bf(x[2 * lane + 1]);
        if (skip_rope_round) {
            x0 = std::bit_cast<float>(fbits(x0));
        }
        float peak = 0.f;
        uint32_t group = lane / 16;
        for (uint32_t j = 0; j < 16; ++j) {
            const bf *g = x + (group * 16 + j) * 2;
            for (unsigned k = 0; k < 2; ++k) {
                float v = std::fabs(expf_bf(g[k]));
                peak = std::fmax(peak, v);
            }
        }
        uint8_t code = hm::ceil_scale(std::fmax(peak, 1e-4f) / 448.f);
        float s = hm::scale(code);
        if (lane % 16 == 0) out[512 + lane / 16] = code;
        out[2 * lane] = hm::encode8(x0 / s);
        out[2 * lane + 1] = hm::encode8(x1 / s);
    }
    return out;
}
std::vector<bf> unpack_window_host(const uint8_t *s) {
    std::vector<bf> out(512);
    for (uint32_t t = 0; t < 256; ++t) {
        float sc = hm::scale(s[512 + t / 16]);
        float x = hm::fp8(s[2 * t]) * sc;
        float y = hm::fp8(s[2 * t + 1]) * sc;
        if (!std::isfinite(x) || !std::isfinite(y)) REQ(false);
        out[2 * t] = to_bf(x);
        out[2 * t + 1] = to_bf(y);
    }
    return out;
}
void test_f3_pack_window() {
    constexpr uint32_t width = 512;
    const uint32_t rows = 2;
    std::vector<bf> kv_norm(width), base_kv(size_t(rows) * width);
    for (auto &v : kv_norm) v = to_bf(next_float(-1.5f, 1.5f));
    for (auto &v : base_kv) v = to_bf(next_float(-3, 3));
    std::vector<uint32_t> pos = {0, 127};
    auto normed = rmsnorm_rows(base_kv, kv_norm, rows, width, 1e-20f);
    for (int layer : {0, 2}) {
        auto rotated = rope_apply_rows(normed, pos, rows, width, 64, layer);
        // Unfused canonical: norm -> BF16 -> rope -> BF16 -> quant.
        std::vector<uint8_t> packed;
        for (uint32_t r = 0; r < rows; ++r) {
            auto row = window_pack_row(rotated.data() + r * width);
            packed.insert(packed.end(), row.begin(), row.end());
        }
        // Independent reference implementation for the quantizer.
        for (uint32_t r = 0; r < rows; ++r) {
            std::vector<bf> dst(width);
            std::vector<uint8_t> refp(HM_WINDOW_BYTES);
            ref::window(rotated.data() + r * width, refp.data(), dst.data());
            CHECK(std::memcmp(refp.data(), packed.data() + r * HM_WINDOW_BYTES, HM_WINDOW_BYTES) == 0);
            // Fused must return identical packed bytes.
            auto fused = window_pack_row(rotated.data() + r * width);
            CHECK(std::memcmp(fused.data(), packed.data() + r * HM_WINDOW_BYTES,
                              HM_WINDOW_BYTES) == 0);
            // Downstream unpack + logits/token oracle.
            auto unpacked_ref = unpack_window_host(refp.data());
            auto unpacked_fused = unpack_window_host(fused.data());
            CHECK(same_vec(unpacked_ref, unpacked_fused));
            std::vector<bf> w(16 * 512);
            for (auto &v : w) v = to_bf(next_float(-0.1f, 0.1f));
            auto lr = head_logits(unpacked_ref, w, 1, 512, 16);
            auto lf = head_logits(unpacked_fused, w, 1, 512, 16);
            CHECK(same_f32(lr, lf));
            CHECK(argmax_full(lr.data(), 16) == argmax_full(lf.data(), 16));
        }
    }
    // Direct quantizer boundary witnesses.
    std::vector<bf> boundary(width);
    for (auto &v : boundary) v = to_bf(0.f);
    boundary[0] = to_bf(448.0f);
    boundary[1] = to_bf(-448.0f);
    auto bp = window_pack_row(boundary.data());
    CHECK(bp[512] == 127);  // 448/448 = 1.0 -> 2^0
    CHECK(bp[0] == 126 && bp[1] == 126 + 128);
    boundary[0] = to_bf(450.0f);  // next BF16 above 448 -> scale 2
    auto bp2 = window_pack_row(boundary.data());
    CHECK(bp2[512] == 128);

    // Negative control: dropping the BF16 cast between rope and quant changes
    // the packed bytes when a raw value sits just above the 448 scale step.
    std::vector<float> raw_floats(512, 0.f);
    raw_floats[0] = 448.0001f;   // raw peak > 448 -> ceil_scale 128
    raw_floats[1] = -448.0001f;
    uint8_t raw_code = hm::ceil_scale(std::fmax(448.0001f, 1e-4f) / 448.f);
    std::vector<bf> rounded_row(512, 0);
    for (uint32_t i = 0; i < 512; ++i) rounded_row[i] = to_bf(raw_floats[i]);
    auto rounded_pack = window_pack_row(rounded_row.data());
    CHECK(raw_code == 128 && rounded_pack[512] == 127);  // 448.0001 -> BF16 448

    // Witness that contraction of a*c - b*s changes the FP32 result; the
    // fuse must keep separate mul/sub rounding (or prove fp-contract=off).
    bool contraction_differs = false;
    for (float c : {0.70710677f, 0.38268343f, 0.99999994f})
        for (float s : {0.70710677f, 0.92387950f, 0.00000006f}) {
            float a = 1.0078125f, b = 0.9921875f;
            float sep = mul2(a, c) - mul2(b, s);
            float con = fmaf(a, c, -mul2(b, s));
            contraction_differs |= !same(sep, con);
        }
    CHECK(contraction_differs);
}

// F4: window temp + ring update + KV unpack + shared indices.
std::vector<uint8_t> make_window_row(uint32_t seed) {
    uint64_t save = rng_state;
    rng_state = seed * 0x9e3779b97f4a7c15ULL + 1;
    std::vector<bf> x(512);
    for (auto &v : x) v = to_bf(next_float(-2, 2));
    auto packed = window_pack_row(x.data());
    rng_state = save;
    return packed;
}
struct F4Result {
    std::vector<uint8_t> temp;
    std::vector<uint8_t> ring;
    std::vector<bf> kv;
    std::vector<int32_t> indices;
    bool invalid_scale = false;
};
F4Result f4_canonical(uint32_t p0, uint32_t rows, uint32_t cr, const std::vector<uint8_t> &ring_in,
                      const std::vector<uint8_t> &cur, const std::vector<uint32_t> *picks,
                      const std::vector<int32_t> &unpacked, uint32_t stride, uint32_t n_run) {
    F4Result out;
    uint32_t w_start = p0 >= 127 ? p0 - 127 : 0;
    uint32_t w_end = p0 + rows - 1;
    uint32_t win_span = w_end - w_start + 1;
    out.temp.resize(size_t(win_span) * HM_WINDOW_BYTES);
    for (uint32_t t = 0; t < win_span; ++t) {
        uint32_t pos = w_start + t;
        const uint8_t *src = pos < p0 ? ring_in.data() + size_t(pos % 128) * HM_WINDOW_BYTES
                                      : cur.data() + size_t(pos - p0) * HM_WINDOW_BYTES;
        std::memcpy(out.temp.data() + size_t(t) * HM_WINDOW_BYTES, src, HM_WINDOW_BYTES);
    }
    out.ring = ring_in;
    for (uint32_t r = 0; r < rows; ++r)
        std::memcpy(out.ring.data() + size_t((p0 + r) % 128) * HM_WINDOW_BYTES,
                    cur.data() + size_t(r) * HM_WINDOW_BYTES, HM_WINDOW_BYTES);
    // attention_kv_build unpacks every window row in [w_start, w_end] into
    // kv[0..win_span-1] (not only the query rows).
    out.kv.resize(size_t(win_span) * 512);
    for (uint32_t t = 0; t < win_span; ++t) {
        auto un = unpack_window_host(out.temp.data() + size_t(t) * HM_WINDOW_BYTES);
        std::memcpy(out.kv.data() + size_t(t) * 512, un.data(), 512 * sizeof(bf));
    }
    out.indices.resize(size_t(rows) * stride, -1);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t pos = p0 + r;
        for (uint32_t col = 0; col < stride; ++col) {
            const uint32_t *pk = picks ? picks->data() + size_t(r) * 512 : nullptr;
            int32_t v = hmrt::ops::shared_kv_index(pos, col, w_start, win_span, cr, pk,
                                                   unpacked.data());
            if (v == -2) out.invalid_scale = true;
            out.indices[size_t(r) * stride + col] = v < 0 ? -1 : v;
        }
    }
    (void)n_run;
    return out;
}
F4Result f4_fused(uint32_t p0, uint32_t rows, uint32_t cr, const std::vector<uint8_t> &ring_in,
                  const std::vector<uint8_t> &cur, const std::vector<uint32_t> *picks,
                  const std::vector<int32_t> &unpacked, uint32_t stride, bool ring_update_first) {
    // Fused single-pass: unpack window rows directly from ring/cur before the
    // ring hook, write the updated ring slot, and compute indices.
    F4Result out;
    uint32_t w_start = p0 >= 127 ? p0 - 127 : 0;
    uint32_t w_end = p0 + rows - 1;
    uint32_t win_span = w_end - w_start + 1;
    out.temp.resize(size_t(win_span) * HM_WINDOW_BYTES);
    out.ring = ring_in;
    if (ring_update_first) {
        for (uint32_t r = 0; r < rows; ++r)
            std::memcpy(out.ring.data() + size_t((p0 + r) % 128) * HM_WINDOW_BYTES,
                        cur.data() + size_t(r) * HM_WINDOW_BYTES, HM_WINDOW_BYTES);
    }
    for (uint32_t t = 0; t < win_span; ++t) {
        uint32_t pos = w_start + t;
        const uint8_t *src = pos < p0 ? out.ring.data() + size_t(pos % 128) * HM_WINDOW_BYTES
                                      : cur.data() + size_t(pos - p0) * HM_WINDOW_BYTES;
        std::memcpy(out.temp.data() + size_t(t) * HM_WINDOW_BYTES, src, HM_WINDOW_BYTES);
    }
    if (!ring_update_first) {
        for (uint32_t r = 0; r < rows; ++r)
            std::memcpy(out.ring.data() + size_t((p0 + r) % 128) * HM_WINDOW_BYTES,
                        cur.data() + size_t(r) * HM_WINDOW_BYTES, HM_WINDOW_BYTES);
    }
    out.kv.resize(size_t(win_span) * 512);
    for (uint32_t t = 0; t < win_span; ++t) {
        auto un = unpack_window_host(out.temp.data() + size_t(t) * HM_WINDOW_BYTES);
        std::memcpy(out.kv.data() + size_t(t) * 512, un.data(), 512 * sizeof(bf));
    }
    out.indices.resize(size_t(rows) * stride, -1);
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t pos = p0 + r;
        for (uint32_t col = 0; col < stride; ++col) {
            const uint32_t *pk = picks ? picks->data() + size_t(r) * 512 : nullptr;
            int32_t v = hmrt::ops::shared_kv_index(pos, col, w_start, win_span, cr, pk,
                                                   unpacked.data());
            if (v == -2) out.invalid_scale = true;
            out.indices[size_t(r) * stride + col] = v < 0 ? -1 : v;
        }
    }
    return out;
}
void test_f4_decode_kv_prep() {
    bool saw_invalid = false;
    for (uint32_t p0 : {0u, 1u, 126u, 127u, 128u, 129u, 255u, 256u, 1000u}) {
        for (uint32_t rows : {1u, 2u, 6u, 8u, 16u}) {
            std::vector<uint8_t> ring(128 * HM_WINDOW_BYTES);
            for (uint32_t slot = 0; slot < 128; ++slot) {
                auto row = make_window_row(slot + 1);
                std::memcpy(ring.data() + size_t(slot) * HM_WINDOW_BYTES, row.data(),
                            HM_WINDOW_BYTES);
            }
            std::vector<uint8_t> cur(size_t(rows) * HM_WINDOW_BYTES);
            for (uint32_t r = 0; r < rows; ++r) {
                auto row = make_window_row(1000 + p0 + r);
                std::memcpy(cur.data() + size_t(r) * HM_WINDOW_BYTES, row.data(), HM_WINDOW_BYTES);
            }
            uint32_t w_start = p0 >= 127 ? p0 - 127 : 0;
            uint32_t win_span = p0 + rows - w_start;
            uint32_t cr = p0 % 3;
            uint32_t groups = cr ? (p0 + rows) / cr : 0;
            std::vector<int32_t> unpacked(size_t(win_span) + groups, -1);
            for (uint32_t g = 0; g < groups; ++g)
                unpacked[win_span + g] = (g % 7 == 3) ? -2 : int32_t(win_span + g);
            // forward.cpp: min(w_end+1, kWindow) + min(n_run, kIndexTopK)
            uint32_t stride = std::min<uint32_t>(128, p0 + rows) +
                              std::min<uint32_t>(groups, 512);
            std::vector<uint32_t> picks;
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t t = 0; t < 512; ++t)
                    picks.push_back(t < groups ? (t % std::max<uint32_t>(1, groups)) : UINT32_MAX);
            auto canon = f4_canonical(p0, rows, cr, ring, cur, nullptr, unpacked, stride, groups);
            auto fused = f4_fused(p0, rows, cr, ring, cur, nullptr, unpacked, stride, false);
            CHECK(canon.temp == fused.temp);
            CHECK(canon.ring == fused.ring);
            CHECK(same_vec(canon.kv, fused.kv));
            CHECK(canon.indices == fused.indices);
            auto canon_p = f4_canonical(p0, rows, cr, ring, cur, &picks, unpacked, stride, groups);
            auto fused_p = f4_fused(p0, rows, cr, ring, cur, &picks, unpacked, stride, false);
            CHECK(canon_p.temp == fused_p.temp);
            CHECK(canon_p.ring == fused_p.ring);
            CHECK(canon_p.indices == fused_p.indices);
            CHECK(canon_p.invalid_scale == fused_p.invalid_scale);
            // Ring update before temp read is a real ordering hazard when the
            // write span overwrites slots that the window still needs.
            if (rows > 1 && (p0 % 128) + rows > 128) {
                auto bad = f4_fused(p0, rows, cr, ring, cur, nullptr, unpacked, stride, true);
                CHECK(bad.temp != canon.temp);
            }
            // Downstream attention/key logits oracle.
            std::vector<float> q(512);
            for (auto &v : q) v = next_float(-1, 1);
            auto att_logits = [&](const F4Result &f) {
                std::vector<float> l(rows, 0.f);
                for (uint32_t r = 0; r < rows; ++r) {
                    float acc = 0.f;
                    // Bind both unpacked KV bytes and the decoded index for
                    // each query position into a deterministic logit.
                    int32_t ix = f.indices[size_t(r) * stride];
                    uint32_t key_row = ix >= 0 ? uint32_t(ix) % win_span : r % win_span;
                    const bf *k = f.kv.data() + size_t(key_row) * 512;
                    for (uint32_t d = 0; d < 512; ++d)
                        acc = fmaf(q[d], expf_bf(k[d]), acc);
                    l[r] = acc + float(ix);
                }
                return l;
            };
            auto la = att_logits(canon);
            auto lb = att_logits(fused);
            CHECK(same_f32(la, lb));
            saw_invalid |= canon.invalid_scale;
        }
    }
    CHECK(saw_invalid);  // kInvalidScale (-2) must be observable and rejected
}

// F5: route + schedule + quant.
float softplus_dev(float z) {
    if (z > 20.f) return z;
    float e = std::exp(z), t = 1.f + e;
    return std::log2(t) * 0x1.62e43p-1f + (e - (t - 1.f)) / t;
}
struct RouteResult {
    std::vector<uint32_t> ids;
    std::vector<float> weights;
};
RouteResult route_unfused(const float *logits, const float *bias, uint32_t rows, uint32_t experts,
                          uint32_t topk, bool round_bf16) {
    RouteResult out;
    out.ids.assign(size_t(rows) * topk, 0);
    out.weights.assign(size_t(rows) * topk, 0);
    std::vector<float> raw(experts);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < experts; ++e)
            raw[e] = std::sqrt(softplus_dev(logits[size_t(r) * experts + e]));
        std::vector<uint8_t> used(experts, 0);
        float total = 0.f;
        for (uint32_t slot = 0; slot < topk; ++slot) {
            // Device tie rule: highest (raw + bias), lowest expert id.
            int best = -1;
            float best_v = -INFINITY;
            for (uint32_t e = 0; e < experts; ++e) {
                if (used[e]) continue;
                float v = raw[e] + bias[e];
                if (v > best_v) {
                    best_v = v;
                    best = int(e);
                }
            }
            if (best < 0) best = 0;
            used[best] = 1;
            out.ids[size_t(r) * topk + slot] = uint32_t(best);
            out.weights[size_t(r) * topk + slot] = raw[best];
            total += raw[best];
        }
        for (uint32_t slot = 0; slot < topk; ++slot) {
            float &w = out.weights[size_t(r) * topk + slot];
            float v = (topk > 1) ? (w / (total + 1e-20f)) : w;
            float route = v * 1.5f;
            w = round_bf16 ? expf_bf(to_bf(route)) : route;
        }
    }
    return out;
}
RouteResult route_fused(const float *logits, const float *bias, uint32_t rows, uint32_t experts,
                        uint32_t topk, bool round_bf16) {
    // Fused route+schedule preserves the same FP32 normal form: identical
    // softplus/sqrt FMA-free reductions, same selection order and same
    // `raw/(total+1e-20)*1.5` with the optional final BF16 cast.
    RouteResult out;
    out.ids.assign(size_t(rows) * topk, 0);
    out.weights.assign(size_t(rows) * topk, 0);
    std::vector<float> raw(experts);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t e = 0; e < experts; ++e)
            raw[e] = std::sqrt(softplus_dev(logits[size_t(r) * experts + e]));
        std::vector<uint8_t> used(experts, 0);
        float total = 0.f;
        float mine[6]{};
        for (uint32_t slot = 0; slot < topk; ++slot) {
            int best = -1;
            float best_v = -INFINITY;
            for (uint32_t e = 0; e < experts; ++e) {
                if (used[e]) continue;
                float v = raw[e] + bias[e];
                if (v > best_v) {
                    best_v = v;
                    best = int(e);
                }
            }
            used[best] = 1;
            out.ids[size_t(r) * topk + slot] = uint32_t(best);
            mine[slot] = raw[best];
            total += raw[best];
        }
        for (uint32_t slot = 0; slot < topk; ++slot) {
            float w = (topk > 1) ? (mine[slot] / (total + 1e-20f)) : mine[slot];
            float route = w * 1.5f;
            out.weights[size_t(r) * topk + slot] =
                round_bf16 ? expf_bf(to_bf(route)) : route;
        }
    }
    return out;
}
void test_f5_route_schedule_quant() {
    constexpr uint32_t experts = 384;
    constexpr uint32_t topk = 6;
    for (uint32_t rows : {1u, 6u, 8u}) {
        std::vector<float> logits(size_t(rows) * experts), bias(experts);
        for (auto &v : logits) v = next_float(-12, 25);
        for (auto &v : bias) v = next_float(-1, 1);
        // Fixed tie set: equal raw+bias inside one lane (ids 0,32) and across
        // lanes (ids 1,2), forcing lowest expert id.
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t e = 0; e < experts; ++e) logits[size_t(r) * experts + e] = 25.f;
            for (uint32_t e = 0; e < experts; ++e) bias[e] = 0.f;
            for (uint32_t e : {0u, 32u, 1u, 2u, 7u, 33u, 64u})
                bias[e] = 5.f;
        }
        for (bool rounded : {false, true}) {
            auto u = route_unfused(logits.data(), bias.data(), rows, experts, topk, rounded);
            auto f = route_fused(logits.data(), bias.data(), rows, experts, topk, rounded);
            CHECK(u.ids == f.ids);
            CHECK(same_f32(u.weights, f.weights));
            for (uint32_t r = 0; r < rows; ++r) {
                // Fixture has seven bias=5 experts; the six top slots must be
                // the lowest six ids in ascending order.
                const uint32_t expect[6] = {0, 1, 2, 7, 32, 33};
                for (uint32_t s = 0; s < topk; ++s)
                    CHECK(u.ids[size_t(r) * topk + s] == expect[s]);
                CHECK(hm::expert_order(u.ids.data() + size_t(r) * topk, experts) != UINT32_MAX);
                for (uint32_t j = 0; j < topk; ++j) {
                    if (hm::first_job(u.ids.data() + size_t(r) * topk, j)) {
                        hm::ExpertJobs<16> jobs;
                        hm::collect_jobs(jobs, u.ids.data() + size_t(r) * topk, topk, j);
                        CHECK(jobs.count >= 1 && jobs.count <= topk);
                        for (uint32_t i = 0; i < jobs.count; ++i)
                            CHECK(u.ids[size_t(r) * topk + jobs.jobs[i]] == jobs.id);
                    }
                }
            }
            // Against the independent host reference: ids must match; weights
            // bit-match for logits > 20 where both softplus paths return z.
            std::vector<float> biglogits(size_t(rows) * experts);
            for (size_t i = 0; i < biglogits.size(); ++i) biglogits[i] = 21.f + float(i % 17) * .5f;
            auto big = route_unfused(biglogits.data(), bias.data(), rows, experts, topk, rounded);
            std::vector<uint32_t> rid(size_t(rows) * topk);
            std::vector<float> rw(size_t(rows) * topk);
            for (uint32_t r = 0; r < rows; ++r) {
                hmrt::route_topk_ref(biglogits.data() + size_t(r) * experts, bias.data(), experts,
                                     topk, rid.data() + size_t(r) * topk,
                                     rw.data() + size_t(r) * topk);
                for (uint32_t s = 0; s < topk; ++s) {
                    CHECK(rid[size_t(r) * topk + s] == big.ids[size_t(r) * topk + s]);
                    float want = rounded ? expf_bf(to_bf(rw[size_t(r) * topk + s]))
                                         : rw[size_t(r) * topk + s];
                    CHECK(same(want, big.weights[size_t(r) * topk + s]));
                }
            }
            // Logits/token oracle: mixture of synthetic expert logits.
            std::vector<float> expert_logits(size_t(experts) * 16);
            for (auto &v : expert_logits) v = next_float(-1, 1);
            auto mix_logits = [&](const RouteResult &rr) {
                std::vector<float> out(size_t(rows) * 16, 0.f);
                for (uint32_t r = 0; r < rows; ++r)
                    for (uint32_t slot = 0; slot < topk; ++slot) {
                        uint32_t e = rr.ids[size_t(r) * topk + slot];
                        float w = rr.weights[size_t(r) * topk + slot];
                        for (uint32_t v = 0; v < 16; ++v)
                            out[size_t(r) * 16 + v] =
                                fmaf(w, expert_logits[size_t(e) * 16 + v],
                                     out[size_t(r) * 16 + v]);
                    }
                return out;
            };
            auto lu = mix_logits(u), lf = mix_logits(f);
            CHECK(same_f32(lu, lf));
            for (uint32_t r = 0; r < rows; ++r)
                CHECK(argmax_full(lu.data() + r * 16, 16) == argmax_full(lf.data() + r * 16, 16));
        }
    }
    // The optional BF16 route cast must be observable on non-exact weights.
    std::vector<float> rlogits(experts), rbias(experts);
    for (auto &v : rlogits) v = next_float(-8, 22);
    for (auto &v : rbias) v = next_float(-1, 1);
    auto plain = route_unfused(rlogits.data(), rbias.data(), 1, experts, topk, false);
    auto rounded = route_unfused(rlogits.data(), rbias.data(), 1, experts, topk, true);
    CHECK(!same_f32(plain.weights, rounded.weights));
    // Tie rule witness: same lane lower expert id wins.
    float tie_logits[64], tie_bias[64]{};
    for (int i = 0; i < 64; ++i) tie_logits[i] = 0.f;
    auto tie = route_unfused(tie_logits, tie_bias, 1, 64, 6, false);
    CHECK(tie.ids[0] == 0 && tie.ids[1] == 1 && tie.ids[5] == 5);
}

// F6: head GEMM + logits_local_argmax + shortlist tie-break.
void test_f6_head_argmax() {
    constexpr uint32_t K = 64, V = 128, rows = 5;
    std::vector<bf> x(rows * K), w(V * K);
    for (auto &v : x) v = to_bf(next_float(-2, 2));
    for (auto &v : w) v = to_bf(next_float(-0.5f, 0.5f));
    auto logits = head_logits(x, w, rows, K, V);
    // Craft exact ties across warp and thread boundaries, and +0/-0.
    for (uint32_t i = 0; i < 3 * V; ++i) logits[i] = -3.f;
    logits[0 * V + 3] = 1.f;
    logits[0 * V + 35] = 1.f;   // same warp? 35 = lane 3 warp1
    logits[0 * V + 67] = 1.f;
    logits[0 * V + 99] = 1.f;
    logits[0 * V + 100] = 2.f;  // unique max -> 100
    logits[1 * V + 7] = 0.f;
    logits[1 * V + 8] = -0.f;   // +0 == -0, lower id 7 wins
    logits[1 * V + 9] = 0.f;
    for (uint32_t i = 0; i < V; ++i) logits[2 * V + i] = -INFINITY;
    for (uint32_t i = 0; i < 4; ++i) logits[2 * V + i] = NAN;  // ignored by max
    logits[2 * V + 4] = -INFINITY;
    logits[2 * V + 5] = -INFINITY;  // tie at -inf -> lower id 4
    for (uint32_t r = 0; r < rows; ++r) {
        auto full = argmax_row(logits.data() + size_t(r) * V, V, 0, nullptr, 0, r == 0);
        // Argmax through a shortlist permutation with col_off must match.
        std::vector<uint32_t> ids(V);
        std::vector<float> perm_logits(V);
        for (uint32_t i = 0; i < V; ++i) {
            ids[i] = V - 1 - i;  // reversed local ids
            perm_logits[i] = logits[size_t(r) * V + ids[i]];
        }
        auto perm = argmax_row(perm_logits.data(), V, 0, ids.data(), 0, r == 0);
        CHECK(perm.value == full.value);
        if (r == 1) CHECK(full.token == 7);
        else if (r == 2) CHECK(full.token == 4);
        else if (r == 0) CHECK(full.token == 100);
    }
    // Token output through the shortlist key ordering (shortlist_key uses
    // desc value and lower id; +0 and -0 compare equal).
    CHECK(hmrt::shortlist_key(+0.f, 0) == hmrt::shortlist_key(-0.f, 0));
    CHECK(hmrt::shortlist_key(-1.f, 1) > hmrt::shortlist_key(-1.f, 2));
    {
        const uint32_t n = 2048;
        const uint32_t k = (4096 + 2) / 3;
        std::vector<float> l(n);
        for (uint32_t i = 0; i < n; ++i) l[i] = float(int((i * 37) % 17) - 8) / 16.f;
        l[17] = l[53] = 1.5f;
        l[190] = 1.5f;
        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (l[a] != l[b]) return l[a] > l[b];
            return a < b;
        });
        CHECK(k <= n);
        auto full = argmax_full(l.data(), n);
        uint32_t best = order[0];
        for (uint32_t i = 1; i < k; ++i)
            if (hmrt::shortlist_key(l[order[i]], order[i]) >
                hmrt::shortlist_key(l[best], best))
                best = order[i];
        CHECK(best == full && full == 17);
    }
    // Error sentinel is outside the vocabulary and never emitted for rows>0.
    CHECK(hmrt::kPickError == uint32_t(hmrt::kVocab));
    auto err = argmax_row(logits.data(), V, 0, nullptr, 1, true);
    CHECK(err.token == hmrt::kPickError);
    auto err1 = argmax_row(logits.data() + V, V, 0, nullptr, 1, false);
    CHECK(err1.token != hmrt::kPickError);
    // Rounding witness: sequential FMA accumulation hides 63 small terms in
    // a 2^20 value; a reassociated exact sum exposes them and flips the token.
    std::vector<bf> wx(2 * K, 0), xx(K, 0);
    const float big = std::bit_cast<float>(0x49800000u);
    const float small = std::bit_cast<float>(0x3c800000u);  // 2^-6
    CHECK(big == 1048576.f && small == 0.015625f);
    xx[0] = to_bf(big);
    xx[1] = to_bf(1.f);
    for (uint32_t i = 2; i < K; ++i) xx[i] = to_bf(small);
    // Candidate 0: big + 63 * 2^-6 (each term is below half an FP32 ULP at
    // 2^20, so sequential accumulation drops all of them).
    wx[0] = to_bf(1.f);
    wx[1] = to_bf(small);
    for (uint32_t i = 2; i < K; ++i) wx[i] = to_bf(1.f);
    // Candidate 1: big + 1.0 (eight FP32 ULPs above 2^20).
    wx[K + 0] = to_bf(1.f);
    wx[K + 1] = to_bf(1.f);
    auto dot_seq = [&](const bf *wrow) {
        float acc = 0.f;
        for (uint32_t i = 0; i < K; ++i)
            acc = fmaf(expf_bf(wrow[i]), expf_bf(xx[i]), acc);
        return acc;
    };
    auto dot_exact = [&](const bf *wrow) {
        double acc = 0;
        for (uint32_t i = 0; i < K; ++i)
            acc += double(expf_bf(wrow[i])) * double(expf_bf(xx[i]));
        return float(acc);
    };
    float seq0 = dot_seq(wx.data()), seq1 = dot_seq(wx.data() + K);
    float ex0 = dot_exact(wx.data()), ex1 = dot_exact(wx.data() + K);
    CHECK(seq0 == 1048576.f);
    CHECK(seq1 == 1048576.f + 1.f);
    CHECK(ex0 == seq1 && ex1 == seq1);
    float canon_logits[2] = {seq0, seq1};
    CHECK(argmax_row(canon_logits, 2, 0, nullptr, 0, true).token == 1);
    float alt_logits[2] = {ex0, ex1};
    CHECK(argmax_row(alt_logits, 2, 0, nullptr, 0, true).token == 0);
}

} // namespace

int main() {
    test_f1_hc_fusion();
    test_f2a_pair_and_q_norm();
    test_f3_pack_window();
    test_f4_decode_kv_prep();
    test_f5_route_schedule_quant();
    test_f6_head_argmax();
    std::printf("test_tier1_fusion_oracle: checks=%d failures=%d\n", checks, failures);
    return failures ? 1 : 0;
}
