#include "bench_check.hpp"
#include "../hip/packed.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {
constexpr hm_bf16 kPoisonBf16 = 0x7fc0; // BF16 quiet NaN
constexpr hm_bf16 kSentinelBf16 = 0x5a5a;
constexpr uint8_t kPoisonFp8 = 0x7f; // E4M3 NaN

uint32_t f32_bits(float v) {
    uint32_t bits;
    __builtin_memcpy(&bits, &v, sizeof(bits));
    return bits;
}

float bits_f32(uint32_t bits) {
    float v;
    __builtin_memcpy(&v, &bits, sizeof(v));
    return v;
}

void test_odd_stride_helper() {
    struct Case {
        uint32_t cols, elem_bytes, want;
    };
    const Case cases[] = {
        // HaloMesh BF16 widths (elem_bytes = 2)
        {5120, 2, 5184},
        {2048, 2, 2112},
        {1536, 2, 1600},
        {1280, 2, 1344},
        {1024, 2, 1088},
        {640, 2, 704},
        {512, 2, 576},
        {256, 2, 320},
        {128, 2, 192},
        {64, 2, 64},
        {96, 2, 96},
        {32, 2, 32},
        // HaloMesh FP8 widths (elem_bytes = 1)
        {5120, 1, 5248},
        {2048, 1, 2176},
        {1536, 1, 1664},
        {1280, 1, 1408},
        {1024, 1, 1152},
        {640, 1, 640},
        {512, 1, 640},
        {384, 1, 384},
        {256, 1, 384},
        {128, 1, 128},
        // FP32 / 64-bit / 128-bit / 128-byte elements
        {5120, 4, 5152},
        {64, 4, 96},
        {32, 4, 32},
        {32, 8, 48},
        {16, 16, 24},
        {2, 128, 3},
        {1, 128, 1},
        // High uint32_t boundary (fits without wrap)
        {0xffffff80u, 2, 0xffffffc0u},
        {0xffffff00u, 1, 0xffffff80u},
        {0xffffffffu, 1, 0xffffffffu},
        // Invalid inputs fail closed (return 0)
        {0, 2, 0},
        {0, 1, 0},
        {512, 0, 0},
        {512, 3, 0},
        {512, 5, 0},
        {512, 6, 0},
        {512, 12, 0},
        {512, 256, 0},
        {512, UINT32_MAX, 0},
    };
    for (const auto &tc : cases) {
        uint32_t got_c = hm_odd_stride_128b(tc.cols, tc.elem_bytes);
        uint32_t got_cpp = hm::odd_stride_128b(tc.cols, tc.elem_bytes);
        if (got_c != tc.want || got_cpp != tc.want) fail("odd_stride_128b mismatch");
        if (tc.want != 0) {
            if (got_c < tc.cols) fail("odd_stride_128b shrank cols");
            if (((uint64_t(got_c) * tc.elem_bytes) & 255u) == 0)
                fail("odd_stride_128b still camps on 256-byte boundary");
            if (hm_odd_stride_128b(got_c, tc.elem_bytes) != got_c)
                fail("odd_stride_128b not idempotent");
            if (((uint64_t(tc.cols) * tc.elem_bytes) & 15u) == 0 &&
                ((uint64_t(got_c) * tc.elem_bytes) & 15u) != 0)
                fail("odd_stride_128b broke 16-byte row alignment");
        }
    }
}

void test_negative_validation() {
    alignas(16) uint32_t err = 0;
    hm_context ctx{nullptr, &err};
    hm_context bad_ctx{nullptr, nullptr};
    alignas(16) hm_bf16 x[512]{};
    alignas(16) hm_bf16 w_bf16[512]{};
    alignas(16) uint8_t w_fp8[512]{};
    alignas(16) uint8_t w_scales[64]{};
    alignas(16) float y_f32[512]{};
    alignas(16) hm_bf16 y_bf16[512]{};
    hm_weights wf{w_fp8, w_scales};

    // Dense BF16 GEMV strided
    if (hm_bf16_gemv_strided(bad_ctx, x, w_bf16, y_f32, 4, 32, 40) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv strided accepted null error");
    if (hm_bf16_gemv_strided(ctx, x + 1, w_bf16, y_f32, 4, 32, 40) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv strided accepted misaligned x");
    if (hm_bf16_gemv_strided(ctx, x, w_bf16 + 1, y_f32, 4, 32, 40) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv strided accepted misaligned w");
    if (hm_bf16_gemv_strided(ctx, x, w_bf16, y_f32, 4, 32, 24) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv strided accepted w_stride < k");
    if (hm_bf16_gemv_strided(ctx, x, w_bf16, y_f32, 4, 32, 34) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv strided accepted non-16B-aligned w_stride");
    if (hm_bf16_gemv_strided(ctx, x, w_bf16, y_f32, 4, 16, 32) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv strided accepted k % 32 != 0");
    if (hm_bf16_gemv_bf16_strided(ctx, x, w_bf16, x, 4, 32, 40) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv_bf16 strided accepted y == x overlap");
    if (hm_bf16_gemv_bf16_strided(ctx, x, w_bf16, w_bf16 + 32, 4, 32, 40) != HM_INVALID_ARGUMENT)
        fail("bf16 gemv_bf16 strided accepted y overlapping w padding");

    // Dense BF16 GEMM strided
    if (hm_bf16_gemm_strided(ctx, x, w_bf16, y_f32, 0, 4, 32, 40, 40, 8) != HM_INVALID_ARGUMENT)
        fail("bf16 gemm strided accepted m == 0");
    if (hm_bf16_gemm_strided(ctx, x, w_bf16, y_f32, 2, 4, 32, 24, 40, 8) != HM_INVALID_ARGUMENT)
        fail("bf16 gemm strided accepted x_stride < k");
    if (hm_bf16_gemm_strided(ctx, x, w_bf16, y_f32, 2, 4, 32, 36, 40, 8) != HM_INVALID_ARGUMENT)
        fail("bf16 gemm strided accepted x_stride % 8 != 0");
    if (hm_bf16_gemm_strided(ctx, x, w_bf16, y_f32, 2, 4, 32, 40, 36, 8) != HM_INVALID_ARGUMENT)
        fail("bf16 gemm strided accepted w_stride % 8 != 0");
    if (hm_bf16_gemm_strided(ctx, x, w_bf16, y_f32, 2, 4, 32, 40, 40, 3) != HM_INVALID_ARGUMENT)
        fail("bf16 gemm strided accepted y_stride < n");
    if (hm_bf16_gemm_strided(ctx, x, w_bf16, y_f32, 2, 4, 24, 32, 32, 8) != HM_INVALID_ARGUMENT)
        fail("bf16 gemm strided accepted k % 16 != 0");
    if (hm_bf16_gemm_bf16_strided(ctx, x, w_bf16, w_bf16, 2, 4, 32, 40, 40, 8) !=
        HM_INVALID_ARGUMENT)
        fail("bf16 gemm_bf16 strided accepted y == w overlap");
    if (hm_bf16_gemm_strided(ctx, x, w_bf16, y_f32, 1, INT32_MAX, 32, 32, 0xfffffff8u, INT32_MAX) !=
        HM_INVALID_ARGUMENT)
        fail("bf16 gemm strided accepted w_stride byte-span overflow");

    // FP8 UE8M0 GEMV / GEMM strided
    if (hm_fp8_ue8m0_gemv_bf16_strided(ctx, x, wf, y_bf16, HM_BF16, 4, 32, 16) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemv strided accepted w_stride < k");
    if (hm_fp8_ue8m0_gemv_bf16_strided(ctx, x, wf, y_bf16, HM_BF16, 4, 32, 40) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemv strided accepted w_stride % 16 != 0");
    if (hm_fp8_ue8m0_gemv_bf16_strided(ctx, x, wf, y_bf16, HM_BF16, 4, 16, 32) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemv strided accepted k % 32 != 0");
    if (hm_fp8_ue8m0_gemv_bf16_strided(ctx, x, wf, w_fp8 + 32, HM_BF16, 4, 32, 48) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemv strided accepted y overlapping w.data padding");
    if (hm_fp8_ue8m0_gemv_bf16_strided(ctx, x, wf, w_scales, HM_BF16, 4, 32, 48) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemv strided accepted y overlapping w.scales");
    if (hm_fp8_ue8m0_gemm_wmma_bf16_strided(ctx, x, wf, y_bf16, HM_BF16, 4, 4, 32, 36, 48, 8) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemm strided accepted x_stride % 8 != 0");
    if (hm_fp8_ue8m0_gemm_wmma_bf16_strided(ctx, x, wf, y_bf16, HM_BF16, 4, 4, 32, 40, 48, 2) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemm strided accepted y_stride < n");
    if (hm_fp8_ue8m0_gemm_wmma_bf16_strided(ctx, x, wf, x, HM_BF16, 4, 4, 32, 40, 48, 8) !=
        HM_INVALID_ARGUMENT)
        fail("fp8 gemm strided accepted y == x overlap");

    // Grouped FP8 GEMV / GEMM strided
    if (hm_fp8_ue8m0_grouped_gemv_bf16_strided(ctx, x, wf, y_bf16, 0, 4, 32, 40, 48, 8) !=
        HM_INVALID_ARGUMENT)
        fail("grouped fp8 gemv strided accepted groups == 0");
    if (hm_fp8_ue8m0_grouped_gemv_bf16_strided(ctx, x, wf, y_bf16, 65536, 4, 32, 40, 48, 8) !=
        HM_INVALID_ARGUMENT)
        fail("grouped fp8 gemv strided accepted groups > 65535");
    if (hm_fp8_ue8m0_grouped_gemv_bf16_strided(ctx, x, wf, y_bf16, 2, 4, 32, 36, 48, 8) !=
        HM_INVALID_ARGUMENT)
        fail("grouped fp8 gemv strided accepted x_stride % 8 != 0");
    if (hm_fp8_ue8m0_grouped_gemv_bf16_strided(ctx, x, wf, y_bf16, 2, 4, 32, 40, 40, 8) !=
        HM_INVALID_ARGUMENT)
        fail("grouped fp8 gemv strided accepted w_stride % 16 != 0");
    if (hm_fp8_ue8m0_grouped_gemm_bf16_strided(ctx, x, wf, y_bf16, 2, 2, 4, 32, 40, 48, 3) !=
        HM_INVALID_ARGUMENT)
        fail("grouped fp8 gemm strided accepted y_stride < n");
    if (hm_fp8_ue8m0_grouped_gemm_bf16_strided(ctx, x, wf, reinterpret_cast<hm_bf16 *>(w_fp8), 2,
                                               2, 4, 32, 40, 48, 8) != HM_INVALID_ARGUMENT)
        fail("grouped fp8 gemm strided accepted y overlapping w.data");
    if (hm_fp8_ue8m0_grouped_gemv_bf16_strided(ctx, x, wf, y_bf16, 65535, INT32_MAX, 32, 32,
                                               0xfffffff0u, INT32_MAX) != HM_INVALID_ARGUMENT)
        fail("grouped fp8 gemv strided accepted w_stride byte-span overflow");

    // RMSNorm strided
    if (hm_rmsnorm_bf16_strided(bad_ctx, x, w_bf16, y_bf16, 2, 32, 40, 40, 1e-6f) !=
        HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted null error");
    if (hm_rmsnorm_bf16_strided(ctx, x, w_bf16, y_bf16, 2, 32, 31, 40, 1e-6f) !=
        HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted x_stride < width");
    if (hm_rmsnorm_bf16_strided(ctx, x, w_bf16, y_bf16, 2, 32, 40, 31, 1e-6f) !=
        HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted y_stride < width");
    if (hm_rmsnorm_bf16_strided(ctx, x, w_bf16, y_bf16, 2, 32, 40, 40, 0.f) != HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted eps == 0");
    if (hm_rmsnorm_bf16_strided(ctx, x, w_bf16, y_bf16, 2, 32, 40, 40,
                                std::numeric_limits<float>::quiet_NaN()) != HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted NaN eps");
    if (hm_rmsnorm_bf16_strided(ctx, x, w_bf16, x, 2, 32, 40, 48, 1e-6f) != HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted in-place with mismatched strides");
    if (hm_rmsnorm_bf16_strided(ctx, x, w_bf16, x + 8, 2, 32, 40, 40, 1e-6f) != HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted partial overlap");
    if (hm_rmsnorm_bf16_strided(ctx, x, w_bf16, w_bf16, 2, 32, 40, 40, 1e-6f) !=
        HM_INVALID_ARGUMENT)
        fail("rmsnorm strided accepted y overlapping w");
}

// Mirror dense_rows_body's exact 4-chain FMA and wave-sum reduction order on CPU.
void dense_rows_cpu(const hm_bf16 *x, const hm_bf16 *w, float *y_f32, hm_bf16 *y_bf16, unsigned m,
                    unsigned n, unsigned k, unsigned x_stride, unsigned w_stride,
                    unsigned y_stride) {
    for (unsigned r = 0; r < m; ++r) {
        for (unsigned col = 0; col < n; ++col) {
            float lane_sum[32]{};
            for (unsigned lane = 0; lane < 32; ++lane) {
                float acc[4]{};
                for (unsigned group = lane; group < k / 8; group += 32) {
                    const hm_bf16 *wp = w + size_t(col) * w_stride + group * 8;
                    const hm_bf16 *xp = x + size_t(r) * x_stride + group * 8;
                    for (unsigned i = 0; i < 8; ++i)
                        acc[i % 4] = std::fma(hm::expand(wp[i]), hm::expand(xp[i]), acc[i % 4]);
                }
                lane_sum[lane] = hm::dense_sum(acc);
            }
            for (unsigned d = 16; d; d >>= 1) {
                float prev[32];
                for (unsigned l = 0; l < 32; ++l) prev[l] = lane_sum[l];
                for (unsigned l = 0; l < 32; ++l) lane_sum[l] = prev[l] + prev[l ^ d];
            }
            size_t out = size_t(r) * y_stride + col;
            if (y_f32) y_f32[out] = lane_sum[0];
            if (y_bf16) y_bf16[out] = hm::bf16(lane_sum[0]);
        }
    }
}

void test_dense_strided_exact_parity() {
    std::mt19937 rng(2412);
    auto rand_bf16 = [&]() {
        float f = std::ldexp(float(int(rng() % 127) - 63), int(rng() % 9) - 6);
        return hm::bf16(f);
    };
    struct Shape {
        unsigned m, n, k;
    };
    for (auto [m, n, k] : {Shape{1, 17, 256}, Shape{4, 33, 512}, Shape{2, 128, 128}}) {
        unsigned xs = hm_odd_stride_128b(k, sizeof(hm_bf16));
        unsigned ws = hm_odd_stride_128b(k, sizeof(hm_bf16));
        unsigned ys = hm_odd_stride_128b(n, sizeof(hm_bf16));
        if (ys == n) ys = n + 13; // Also exercise non-power-of-two output padding.
        std::vector<hm_bf16> x_c(size_t(m) * k), w_c(size_t(n) * k);
        for (auto &v : x_c) v = rand_bf16();
        for (auto &v : w_c) v = rand_bf16();

        std::vector<hm_bf16> x_s(size_t(m) * xs, kPoisonBf16);
        std::vector<hm_bf16> w_s(size_t(n) * ws, kPoisonBf16);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned j = 0; j < k; ++j) x_s[size_t(r) * xs + j] = x_c[size_t(r) * k + j];
        for (unsigned c = 0; c < n; ++c)
            for (unsigned j = 0; j < k; ++j) w_s[size_t(c) * ws + j] = w_c[size_t(c) * k + j];

        std::vector<float> ref_f32(size_t(m) * n), got_f32(size_t(m) * ys, bits_f32(0x7fc01234u));
        std::vector<hm_bf16> ref_bf16(size_t(m) * n), got_bf16(size_t(m) * ys, kSentinelBf16);
        dense_rows_cpu(x_c.data(), w_c.data(), ref_f32.data(), ref_bf16.data(), m, n, k, k, k, n);
        dense_rows_cpu(x_s.data(), w_s.data(), got_f32.data(), got_bf16.data(), m, n, k, xs, ws, ys);

        for (unsigned r = 0; r < m; ++r) {
            for (unsigned c = 0; c < n; ++c) {
                if (f32_bits(got_f32[size_t(r) * ys + c]) != f32_bits(ref_f32[size_t(r) * n + c]) ||
                    got_bf16[size_t(r) * ys + c] != ref_bf16[size_t(r) * n + c])
                    fail("dense strided parity mismatch");
            }
            for (unsigned c = n; c < ys; ++c) {
                if (f32_bits(got_f32[size_t(r) * ys + c]) != 0x7fc01234u ||
                    got_bf16[size_t(r) * ys + c] != kSentinelBf16)
                    fail("dense strided overwrote output padding");
            }
        }
    }
}

// Mirror FP8 UE8M0 grouped/ungrouped strided GEMV/GEMM math with contiguous scale table.
void fp8_strided_cpu(const hm_bf16 *x, hm_weights w, hm_bf16 *y, unsigned m, unsigned groups,
                     unsigned n, unsigned k, unsigned x_stride, unsigned w_stride,
                     unsigned y_stride) {
    unsigned blocks = k / 32;
    unsigned scale_rows = (n + 31) / 32;
    for (unsigned r = 0; r < m; ++r) {
        for (unsigned g = 0; g < groups; ++g) {
            const hm_bf16 *xr = x + (size_t(r) * groups + g) * x_stride;
            const uint8_t *wg = w.data + size_t(g) * n * w_stride;
            const uint8_t *sg = w.scales + size_t(g) * scale_rows * blocks;
            hm_bf16 *yr = y + (size_t(r) * groups + g) * y_stride;
            for (unsigned col = 0; col < n; ++col) {
                float total = 0.f;
                for (unsigned b = 0; b < blocks; ++b) {
                    float high = 1.e-4f;
                    for (unsigned j = 0; j < 32; ++j)
                        high = std::fmax(high, std::fabs(hm::expand(xr[b * 32 + j])));
                    float sx = hm::activation_scale(high);
                    float inv = hm::inverse_activation_scale(sx);
                    float sw = hm::scale(sg[size_t(col / 32) * blocks + b]);
                    const uint8_t *wp = wg + size_t(col) * w_stride + size_t(b) * 32;
                    float part[4]{};
                    for (unsigned j = 0; j < 32; j += 2) {
                        float ax0 = hm::expand(hm::round_e4m3(hm::expand(xr[b * 32 + j]) * inv));
                        float ax1 = hm::expand(hm::round_e4m3(hm::expand(xr[b * 32 + j + 1]) * inv));
                        float w0 = hm::fp8(wp[j]);
                        float w1 = hm::fp8(wp[j + 1]);
                        part[(j / 2) % 4] += ax0 * w0 + ax1 * w1;
                    }
                    total += ((part[0] + part[1]) + (part[2] + part[3])) * sx * sw;
                }
                yr[col] = hm::bf16(total);
            }
        }
    }
}

void test_fp8_strided_exact_parity() {
    std::mt19937 rng(2413);
    auto rand_bf16 = [&]() {
        float f = std::ldexp(float(int(rng() % 127) - 63), int(rng() % 7) - 5);
        return hm::bf16(f);
    };
    auto rand_fp8 = [&]() {
        uint8_t v = uint8_t(rng() & 0xffu);
        if ((v & 0x7fu) == 0x7fu) v ^= 1u; // Avoid E4M3 NaN in active weights.
        return v;
    };
    struct Shape {
        unsigned m, groups, n, k;
    };
    for (auto [m, groups, n, k] : {Shape{1, 1, 35, 256}, Shape{2, 3, 33, 512}}) {
        unsigned xs = hm_odd_stride_128b(k, sizeof(hm_bf16));
        unsigned ws = hm_odd_stride_128b(k, sizeof(uint8_t));
        unsigned ys = n + 19;
        unsigned blocks = k / 32;
        unsigned scale_rows = (n + 31) / 32;

        std::vector<hm_bf16> x_c(size_t(m) * groups * k);
        std::vector<uint8_t> w_c(size_t(groups) * n * k);
        std::vector<uint8_t> scales(size_t(groups) * scale_rows * blocks);
        for (auto &v : x_c) v = rand_bf16();
        for (auto &v : w_c) v = rand_fp8();
        for (auto &s : scales) s = uint8_t(120 + (rng() % 15));

        std::vector<hm_bf16> x_s(size_t(m) * groups * xs, kPoisonBf16);
        std::vector<uint8_t> w_s(size_t(groups) * n * ws, kPoisonFp8);
        for (unsigned row = 0; row < m * groups; ++row)
            for (unsigned j = 0; j < k; ++j) x_s[size_t(row) * xs + j] = x_c[size_t(row) * k + j];
        for (unsigned g = 0; g < groups; ++g)
            for (unsigned c = 0; c < n; ++c)
                for (unsigned j = 0; j < k; ++j)
                    w_s[(size_t(g) * n + c) * ws + j] = w_c[(size_t(g) * n + c) * k + j];

        std::vector<hm_bf16> ref(size_t(m) * groups * n);
        std::vector<hm_bf16> got(size_t(m) * groups * ys, kSentinelBf16);
        fp8_strided_cpu(x_c.data(), {w_c.data(), scales.data()}, ref.data(), m, groups, n, k, k, k,
                        n);
        fp8_strided_cpu(x_s.data(), {w_s.data(), scales.data()}, got.data(), m, groups, n, k, xs,
                        ws, ys);

        for (unsigned row = 0; row < m * groups; ++row) {
            for (unsigned c = 0; c < n; ++c)
                if (got[size_t(row) * ys + c] != ref[size_t(row) * n + c])
                    fail("fp8 strided parity mismatch");
            for (unsigned c = n; c < ys; ++c)
                if (got[size_t(row) * ys + c] != kSentinelBf16)
                    fail("fp8 strided overwrote output padding");
        }
    }
}

void rmsnorm_cpu(const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y, unsigned rows, unsigned width,
                 unsigned x_stride, unsigned y_stride, float eps) {
    for (unsigned r = 0; r < rows; ++r) {
        const hm_bf16 *xr = x + size_t(r) * x_stride;
        hm_bf16 *yr = y + size_t(r) * y_stride;
        float ss = 0.f;
        for (unsigned i = 0; i < width; ++i) {
            float f = hm::expand(xr[i]);
            ss = std::fma(f, f, ss);
        }
        float inv = 1.f / std::sqrt(ss / float(width) + eps);
        for (unsigned i = 0; i < width; ++i)
            yr[i] = hm::bf16(hm::expand(xr[i]) * inv * hm::expand(w[i]));
    }
}

void test_rmsnorm_strided_exact_parity() {
    std::mt19937 rng(2414);
    auto rand_bf16 = [&]() {
        float f = std::ldexp(float(int(rng() % 127) - 63), int(rng() % 7) - 4);
        return hm::bf16(f);
    };
    struct Shape {
        unsigned rows, width, x_stride, y_stride;
    };
    const Shape shapes[] = {
        {3, 256, hm_odd_stride_128b(256, 2), hm_odd_stride_128b(256, 2)},
        {2, 512, hm_odd_stride_128b(512, 2), hm_odd_stride_128b(512, 2) + 8},
        {4, 131, 140, 149},
    };
    for (const auto &s : shapes) {
        std::vector<hm_bf16> x_c(size_t(s.rows) * s.width), w(s.width);
        for (auto &v : x_c) v = rand_bf16();
        for (auto &v : w) v = rand_bf16();

        std::vector<hm_bf16> x_s(size_t(s.rows) * s.x_stride, kPoisonBf16);
        for (unsigned r = 0; r < s.rows; ++r)
            for (unsigned i = 0; i < s.width; ++i)
                x_s[size_t(r) * s.x_stride + i] = x_c[size_t(r) * s.width + i];

        std::vector<hm_bf16> ref(size_t(s.rows) * s.width);
        std::vector<hm_bf16> got(size_t(s.rows) * s.y_stride, kSentinelBf16);
        rmsnorm_cpu(x_c.data(), w.data(), ref.data(), s.rows, s.width, s.width, s.width, 1e-6f);
        rmsnorm_cpu(x_s.data(), w.data(), got.data(), s.rows, s.width, s.x_stride, s.y_stride,
                    1e-6f);

        for (unsigned r = 0; r < s.rows; ++r) {
            for (unsigned i = 0; i < s.width; ++i)
                if (got[size_t(r) * s.y_stride + i] != ref[size_t(r) * s.width + i])
                    fail("rmsnorm strided out-of-place mismatch");
            for (unsigned i = s.width; i < s.y_stride; ++i)
                if (got[size_t(r) * s.y_stride + i] != kSentinelBf16)
                    fail("rmsnorm strided overwrote output padding");
        }

        // In-place (x == y, x_stride == y_stride) preserves padding sentinels verbatim.
        std::vector<hm_bf16> inplace(size_t(s.rows) * s.x_stride, kSentinelBf16);
        for (unsigned r = 0; r < s.rows; ++r)
            for (unsigned i = 0; i < s.width; ++i)
                inplace[size_t(r) * s.x_stride + i] = x_c[size_t(r) * s.width + i];
        rmsnorm_cpu(inplace.data(), w.data(), inplace.data(), s.rows, s.width, s.x_stride,
                    s.x_stride, 1e-6f);
        for (unsigned r = 0; r < s.rows; ++r) {
            for (unsigned i = 0; i < s.width; ++i)
                if (inplace[size_t(r) * s.x_stride + i] != ref[size_t(r) * s.width + i])
                    fail("rmsnorm strided in-place mismatch");
            for (unsigned i = s.width; i < s.x_stride; ++i)
                if (inplace[size_t(r) * s.x_stride + i] != kSentinelBf16)
                    fail("rmsnorm strided in-place overwrote padding");
        }
    }
}
} // namespace

int main() {
    test_odd_stride_helper();
    test_negative_validation();
    test_dense_strided_exact_parity();
    test_fp8_strided_exact_parity();
    test_rmsnorm_strided_exact_parity();
    return 0;
}
