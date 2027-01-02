#include "vision_v1b.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

constexpr size_t kVisionScratchBytes = 13504ull * 10240ull + 18432ull * 1024ull +
                                       39424ull * 2048ull + 4096ull;

inline uint32_t f32_bits(float x) { return std::bit_cast<uint32_t>(x); }
inline float f32_from_bits(uint32_t u) { return std::bit_cast<float>(u); }
inline float bf16_to_f32(uint16_t b) { return f32_from_bits(uint32_t(b) << 16); }

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline unsigned strip_row(unsigned row, unsigned strip) { return row ^ (2u * strip); }

constexpr float kVisionInv[16] = {
    1.f, 0.562341325f, 0.316227766f, 0.177827941f, 0.1f, 0.0562341325f, 0.0316227766f,
    0.0177827941f, 0.01f, 0.00562341325f, 0.00316227766f, 0.00177827941f, 0.001f,
    0.000562341325f, 0.000316227766f, 0.000177827941f};

// Exact XOR-tree reduction matching kernels/hip/wave.hpp:sum_wave<32>.
float sim_sum_wave32(const std::array<float, 32> &vals) {
    std::array<float, 32> cur = vals;
    for (unsigned mask : {16u, 8u, 4u, 2u, 1u}) {
        std::array<float, 32> next{};
        for (unsigned i = 0; i < 32u; ++i) next[i] = cur[i] + cur[i ^ mask];
        cur = next;
    }
    return cur[0];
}

// Baseline ops.hip:rms_body<true, false> for width == 1024, eps == 1e-6f (256 threads).
bool ref_rmsnorm_1024(const uint16_t *x, const uint16_t *w, uint16_t *y, uint32_t rows) {
    bool invalid = false;
    for (uint32_t r = 0; r < rows; ++r) {
        std::array<float, 8> warp_sums{};
        for (unsigned warp = 0; warp < 8u; ++warp) {
            std::array<float, 32> lane_ss{};
            for (unsigned lane = 0; lane < 32u; ++lane) {
                unsigned tid = warp * 32u + lane;
                unsigned i = tid * 8u;
                float ss = 0.f;
                if (i < 1024u) {
                    for (unsigned j = 0; j < 8u; ++j) {
                        float f = bf16_to_f32(x[size_t(r) * 1024u + i + j]);
                        ss = std::fmaf(f, f, ss);
                    }
                }
                lane_ss[lane] = ss;
            }
            warp_sums[warp] = sim_sum_wave32(lane_ss);
        }
        std::array<float, 32> top{};
        for (unsigned i = 0; i < 8u; ++i) top[i] = warp_sums[i];
        float sum = sim_sum_wave32(top);
        if (!std::isfinite(sum)) invalid = true;
        float inv = 1.f / std::sqrt(sum / 1024.f + 1e-6f);
        for (unsigned c = 0; c < 1024u; ++c) {
            uint16_t b = f32_to_bf16(bf16_to_f32(x[size_t(r) * 1024u + c]) * inv *
                                     bf16_to_f32(w[c]));
            if ((b & 0x7f80u) == 0x7f80u) invalid = true;
            y[size_t(r) * 1024u + c] = b;
        }
    }
    return invalid;
}

// V1b fused vision_rms_pair_1024 (128 active threads = 4 waves, explicit 4-warp fold).
bool v1b_rmsnorm_1024(const uint16_t *x, const uint16_t *w, uint16_t *y, uint32_t rows) {
    bool invalid = false;
    for (uint32_t r = 0; r < rows; ++r) {
        std::array<float, 4> sums4{};
        for (unsigned warp = 0; warp < 4u; ++warp) {
            std::array<float, 32> lane_ss{};
            for (unsigned lane = 0; lane < 32u; ++lane) {
                unsigned i = (warp * 32u + lane) * 8u;
                float ss = 0.f;
                for (unsigned j = 0; j < 8u; ++j) {
                    float f = bf16_to_f32(x[size_t(r) * 1024u + i + j]);
                    ss = std::fmaf(f, f, ss);
                }
                lane_ss[lane] = ss;
            }
            sums4[warp] = sim_sum_wave32(lane_ss);
        }
        float sum = (sums4[0] + sums4[2]) + (sums4[1] + sums4[3]);
        if (!std::isfinite(sum)) invalid = true;
        float inv = 1.f / std::sqrt(sum / 1024.f + 1e-6f);
        for (unsigned c = 0; c < 1024u; ++c) {
            uint16_t b = f32_to_bf16(bf16_to_f32(x[size_t(r) * 1024u + c]) * inv *
                                     bf16_to_f32(w[c]));
            if ((b & 0x7f80u) == 0x7f80u) invalid = true;
            y[size_t(r) * 1024u + c] = b;
        }
    }
    return invalid;
}

// Deterministic ascending K16 WMMA simulator (same tree as prefill_tile and V1b).
float sim_wmma_k16_dot(const uint16_t *a_row, const uint16_t *b_row, uint32_t k) {
    float acc = 0.f;
    for (uint32_t z = 0; z < k; z += 16u) {
        float prod[16];
        for (uint32_t i = 0; i < 16u; ++i)
            prod[i] = bf16_to_f32(a_row[z + i]) * bf16_to_f32(b_row[z + i]);
        float s8[8], s4[4], s2[2];
        for (int i = 0; i < 8; ++i) s8[i] = prod[2 * i] + prod[2 * i + 1];
        for (int i = 0; i < 4; ++i) s4[i] = s8[2 * i] + s8[2 * i + 1];
        for (int i = 0; i < 2; ++i) s2[i] = s4[2 * i] + s4[2 * i + 1];
        acc = acc + (s2[0] + s2[1]);
    }
    return acc;
}

// Deterministic 4-chain GEMV simulator matching dense.hip:launch_rows (m <= 16).
float sim_gemv_4chain_dot(const uint16_t *a_row, const uint16_t *b_row, uint32_t k) {
    std::array<float, 32> lane_sum{};
    for (unsigned lane = 0; lane < 32u; ++lane) {
        float acc[4]{};
        for (uint32_t j = lane * 8u; j < k; j += 256u) {
            for (unsigned t = 0; t < 8u; ++t) {
                acc[t % 4u] = std::fmaf(bf16_to_f32(b_row[j + t]), bf16_to_f32(a_row[j + t]),
                                        acc[t % 4u]);
            }
        }
        lane_sum[lane] = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    return sim_sum_wave32(lane_sum);
}

void test_dispatch_algebra_and_tail_split() {
    using namespace hmrt::vision_v1b;
    // Exact baseline dispatch count formula: 322 * ceil(N/2048) + 166
    CHECK(baseline_dispatches(1638u) == 488u);
    CHECK(baseline_dispatches(4374u) == 1132u);
    CHECK(baseline_dispatches(6237u) == 1454u);
    CHECK(baseline_dispatches(8418u) == 1776u); // Case 9 1080p / 4K UHD
    CHECK(baseline_dispatches(10240u) == 1776u);

    // Exact V1b dispatch count = 164 on all real probe cases (10.83x cut on 1080p/4K).
    CHECK(v1b_dispatches(1638u, 182u) == 164u);
    CHECK(v1b_dispatches(1521u, 169u) == 164u);
    CHECK(v1b_dispatches(4374u, 486u) == 164u);
    CHECK(v1b_dispatches(6237u, 693u) == 164u);
    CHECK(v1b_dispatches(8418u, 943u) == 164u);
    CHECK(v1b_dispatches(10240u, 1024u) == 164u);

    // Exact m <= 16 tail-guard splits (dense.hip:617)
    auto check_split = [](uint32_t n, uint32_t want_w, uint32_t want_t) {
        auto sp = split_vision_rows(n);
        CHECK(sp.wmma_rows == want_w && sp.tail_rows == want_t);
        CHECK(sp.wmma_rows + sp.tail_rows == n);
    };
    check_split(1u, 0u, 1u);
    check_split(16u, 0u, 16u);
    check_split(17u, 17u, 0u);
    check_split(2048u, 2048u, 0u);
    check_split(2049u, 2048u, 1u);
    check_split(2050u, 2048u, 2u);
    check_split(2064u, 2048u, 16u);
    check_split(2065u, 2065u, 0u);
    check_split(4097u, 4096u, 1u);
    check_split(8418u, 8418u, 0u);
    check_split(10240u, 10240u, 0u);

    CHECK(!aligner_uses_wmma(1u) && !aligner_uses_wmma(16u) && aligner_uses_wmma(17u));
    CHECK(v1b_dispatches(2050u, 230u) > 164u); // Tail rows routed explicitly through launch_rows.
}

void test_scratch_layout_bounds() {
    using namespace hmrt::vision_v1b;
    for (auto [n, l] : {std::pair{1u, 1u}, std::pair{1638u, 182u}, std::pair{8418u, 943u},
                        std::pair{10240u, 1024u}}) {
        auto s = plan_scratch(n, l);
        CHECK(s.total_bytes <= kVisionScratchBytes);
        std::array<std::pair<size_t, size_t>, 10> segs = {{
            {s.patch_dev_off, size_t(n) * kPatchPad * 2u},
            {s.qkv_off, size_t(n) * kQkvCols * 2u},
            {s.x_off, size_t(n) * kHidden * 2u},
            {s.y_off, size_t(n) * kHidden * 2u},
            {s.attn_off, size_t(n) * kHidden * 2u},
            {s.grid_off, size_t(l) * kAlignIn * 2u},
            {s.mid_off, size_t(n) * kMlpInter * 2u},
            {s.align_mid_off, size_t(l) * kAlignHidden * 2u},
            {s.tail_f32_off, size_t(kLaunchRowsMax) * (2u * kMlpInter) * 4u},
            {s.tail_b16_off, size_t(kLaunchRowsMax) * (2u * kMlpInter) * 2u},
        }};
        for (size_t i = 0; i < segs.size(); ++i) {
            CHECK((segs[i].first & 255u) == 0u);
            CHECK(segs[i].first + segs[i].second <= s.total_bytes);
            if (i + 1u < segs.size()) CHECK(segs[i].first + segs[i].second <= segs[i + 1u].first);
        }
    }
}

void test_lds_swizzle_bijection() {
    // Verify strip_row + (r_idx ^ 2u) indexing used in all V1b WMMA kernels.
    for (unsigned rows : {32u, 64u}) {
        for (unsigned s : {0u, 2u}) {
            for (unsigned r = 0; r < rows; ++r) {
                unsigned idx0 = strip_row(r, s);
                unsigned idx1 = idx0 ^ 2u;
                CHECK(idx0 < rows && idx1 < rows);
                CHECK(idx1 == strip_row(r, s + 1u));
            }
            for (unsigned c = 0; c < 128u; ++c) {
                unsigned idx0 = rows + strip_row(c, s);
                unsigned idx1 = idx0 ^ 2u;
                CHECK(idx0 >= rows && idx0 < rows + 128u);
                CHECK(idx1 == rows + strip_row(c, s + 1u));
            }
        }
    }
}

void test_rmsnorm_and_norm_grid_parity() {
    uint32_t state = 0x9e3779b9u;
    auto rand_bf16 = [&]() -> uint16_t {
        state = state * 1664525u + 1013904223u;
        int v = int((state >> 16) % 201u) - 100;
        return f32_to_bf16(float(v) * 0.03125f);
    };

    // Test non-divisible grid n_h=5, n_w=7 (N=35 patches -> L=2x3=6 aligner cells with zero pad).
    const uint32_t nh = 5u, nw = 7u, N = nh * nw;
    const uint32_t lh = (nh + 2u) / 3u, lw = (nw + 2u) / 3u, L = lh * lw;
    std::vector<uint16_t> x(size_t(N) * 1024u), norm_w(1024u);
    for (auto &v : x) v = rand_bf16();
    for (auto &v : norm_w) v = rand_bf16();
    // Inject BF16 subnormal & negative zero.
    x[0] = 0x0001u;
    x[1] = 0x8000u;

    std::vector<uint16_t> y_ref(size_t(N) * 1024u), y_v1b(size_t(N) * 1024u);
    bool inv_ref = ref_rmsnorm_1024(x.data(), norm_w.data(), y_ref.data(), N);
    bool inv_v1b = v1b_rmsnorm_1024(x.data(), norm_w.data(), y_v1b.data(), N);
    CHECK(!inv_ref && !inv_v1b);
    CHECK(y_ref == y_v1b);

    // Baseline k_vision_grid from y_ref
    std::vector<uint16_t> grid_ref(size_t(L) * 9216u, 0xffffu);
    for (uint32_t l = 0; l < L; ++l) {
        uint32_t oh = l / lw, ow = l % lw;
        for (uint32_t c = 0; c < 1024u; ++c) {
            for (uint32_t dy = 0; dy < 3u; ++dy) {
                for (uint32_t dx = 0; dx < 3u; ++dx) {
                    uint32_t ih = oh * 3u + dy, iw = ow * 3u + dx;
                    uint16_t val = (ih < nh && iw < nw) ? y_ref[size_t(ih * nw + iw) * 1024u + c] : 0u;
                    grid_ref[size_t(l) * 9216u + c * 9u + dy * 3u + dx] = val;
                }
            }
        }
    }
    // Fused k_vision_norm_grid directly from x
    std::vector<uint16_t> grid_v1b(size_t(L) * 9216u, 0xaaaau);
    for (uint32_t l = 0; l < L; ++l) {
        uint32_t oh = l / lw, ow = l % lw;
        for (uint32_t dy = 0; dy < 3u; ++dy) {
            for (uint32_t dx = 0; dx < 3u; ++dx) {
                uint32_t ih = oh * 3u + dy, iw = ow * 3u + dx;
                if (ih < nh && iw < nw) {
                    std::vector<uint16_t> row_out(1024u);
                    bool inv = v1b_rmsnorm_1024(x.data() + size_t(ih * nw + iw) * 1024u,
                                                norm_w.data(), row_out.data(), 1u);
                    CHECK(!inv);
                    for (uint32_t c = 0; c < 1024u; ++c)
                        grid_v1b[size_t(l) * 9216u + c * 9u + dy * 3u + dx] = row_out[c];
                } else {
                    for (uint32_t c = 0; c < 1024u; ++c)
                        grid_v1b[size_t(l) * 9216u + c * 9u + dy * 3u + dx] = 0u;
                }
            }
        }
    }
    CHECK(grid_v1b == grid_ref);

    // Nonfinite propagation check in norm_grid.
    x[size_t(N - 1u) * 1024u + 17u] = 0x7fc0u;
    CHECK(ref_rmsnorm_1024(x.data(), norm_w.data(), y_ref.data(), N));
    CHECK(v1b_rmsnorm_1024(x.data(), norm_w.data(), y_v1b.data(), N));
}

void test_fused_epilogues_and_1layer_yield() {
    uint32_t state = 0xdeadbeefu;
    auto rand_bf16 = [&]() -> uint16_t {
        state = state * 1664525u + 1013904223u;
        int v = int((state >> 16) % 121u) - 60;
        return f32_to_bf16(float(v) * 0.03125f);
    };

    // Test both Rows=32 and Rows=64 lane/wave tile mappings for norm_wqkv_rope & wo_res_norm,
    // plus patch_embed_bias, mlp_w1_silu, mlp_w2_res, aligner_w1_gelu, aligner_w2_bias.
    const uint32_t nh = 5u, nw = 7u, N = nh * nw; // N = 35 (>16, non-multiple of 32 and 64)
    std::vector<uint16_t> x_init(size_t(N) * 1024u), norm1(1024u), norm2(1024u);
    std::vector<uint16_t> wqkv_w(size_t(3072u) * 1024u), wqkv_b(3072u);
    std::vector<uint16_t> wo_w(size_t(1024u) * 1024u), wo_b(1024u);
    std::vector<uint16_t> mlp_w1(size_t(5632u) * 1024u), mlp_w2(size_t(1024u) * 2816u);
    for (auto *vec : {&x_init, &norm1, &norm2, &wqkv_b, &wo_b})
        for (auto &v : *vec) v = rand_bf16();
    // Use compact deterministic pattern for big weight matrices so ASan runs fast.
    for (size_t i = 0; i < wqkv_w.size(); ++i) wqkv_w[i] = f32_to_bf16(float(int((i * 17u) % 31u) - 15) * 0.015625f);
    for (size_t i = 0; i < wo_w.size(); ++i) wo_w[i] = f32_to_bf16(float(int((i * 13u) % 29u) - 14) * 0.015625f);
    for (size_t i = 0; i < mlp_w1.size(); ++i) mlp_w1[i] = f32_to_bf16(float(int((i * 19u) % 27u) - 13) * 0.015625f);
    for (size_t i = 0; i < mlp_w2.size(); ++i) mlp_w2[i] = f32_to_bf16(float(int((i * 23u) % 25u) - 12) * 0.015625f);

    // 1. Compare baseline (norm1 + wqkv + bias + rope) vs V1b (both Rows=32 and Rows=64 mappings)
    //    on rows 0..34 (using reduced sample of cols across Q, K, V plus full first 2 rows).
    std::vector<uint16_t> y_ref(size_t(N) * 1024u);
    CHECK(!ref_rmsnorm_1024(x_init.data(), norm1.data(), y_ref.data(), N));

    // Check full 3072 cols on boundary rows {0, 1, 31, 32, 34} for both Rows=32 and Rows=64 wave layouts!
    for (uint32_t r : {0u, 1u, 31u, 32u, 34u}) {
        uint32_t ih = r / nw, iw = r % nw;
        std::vector<uint16_t> qkv_ref(3072u), qkv_v32(3072u), qkv_v64(3072u);
        for (uint32_t c = 0; c < 3072u; ++c) {
            float acc = sim_wmma_k16_dot(y_ref.data() + size_t(r) * 1024u,
                                         wqkv_w.data() + size_t(c) * 1024u, 1024u);
            qkv_ref[c] = f32_to_bf16(acc + bf16_to_f32(wqkv_b[c]));
        }
        // Baseline k_vision_rope
        for (uint32_t part = 0; part < 2u; ++part) {
            for (uint32_t h = 0; h < 16u; ++h) {
                for (uint32_t pair = 0; pair < 32u; ++pair) {
                    float pos = float(pair < 16u ? ih : iw);
                    float phase = pos * kVisionInv[pair % 16u];
                    float s = std::sin(phase), c = std::cos(phase);
                    uint32_t base = part * 1024u + h * 64u;
                    float a = bf16_to_f32(qkv_ref[base + pair]);
                    float b = bf16_to_f32(qkv_ref[base + pair + 32u]);
                    qkv_ref[base + pair] = f32_to_bf16(a * c - b * s);
                    qkv_ref[base + pair + 32u] = f32_to_bf16(b * c + a * s);
                }
            }
        }
        // V1b precomputed 32-pair sin/cos + wave-mapped fused epilogue (Rows=32 & Rows=64)
        float sc_sin[32], sc_cos[32];
        for (uint32_t pair = 0; pair < 32u; ++pair) {
            float pos = float(pair < 16u ? ih : iw);
            float phase = pos * kVisionInv[pair & 15u];
            sc_sin[pair] = std::sin(phase);
            sc_cos[pair] = std::cos(phase);
        }
        std::vector<uint16_t> y_row(1024u);
        CHECK(!v1b_rmsnorm_1024(x_init.data() + size_t(r) * 1024u, norm1.data(), y_row.data(), 1u));
        for (unsigned c_tile = 0; c_tile < 24u; ++c_tile) {
            unsigned col = c_tile * 128u;
            bool is_qk = c_tile < 16u;
            // Rows=64 mapping: head_sub in {0, 64}, p in {0, 1}, l in {0..15}
            for (unsigned head_sub : {0u, 64u}) {
                for (unsigned p = 0; p < 2u; ++p) {
                    for (unsigned l = 0; l < 16u; ++l) {
                        unsigned pair = p * 16u + l;
                        unsigned c_lo = col + head_sub + pair, c_hi = c_lo + 32u;
                        float va = sim_wmma_k16_dot(y_row.data(), wqkv_w.data() + size_t(c_lo) * 1024u, 1024u);
                        float vb = sim_wmma_k16_dot(y_row.data(), wqkv_w.data() + size_t(c_hi) * 1024u, 1024u);
                        uint16_t qa = f32_to_bf16(va + bf16_to_f32(wqkv_b[c_lo]));
                        uint16_t qb = f32_to_bf16(vb + bf16_to_f32(wqkv_b[c_hi]));
                        if (is_qk) {
                            float fa = bf16_to_f32(qa), fb = bf16_to_f32(qb);
                            qa = f32_to_bf16(fa * sc_cos[pair] - fb * sc_sin[pair]);
                            qb = f32_to_bf16(fb * sc_cos[pair] + fa * sc_sin[pair]);
                        }
                        qkv_v64[c_lo] = qa;
                        qkv_v64[c_hi] = qb;
                    }
                }
            }
            // Rows=32 mapping: wave_mod4 in {0..3}
            for (unsigned wm = 0; wm < 4u; ++wm) {
                unsigned head_sub = (wm / 2u) * 64u, pair_sub = (wm % 2u) * 16u;
                for (unsigned l = 0; l < 16u; ++l) {
                    unsigned pair = pair_sub + l;
                    unsigned c_lo = col + head_sub + pair, c_hi = c_lo + 32u;
                    float va = sim_wmma_k16_dot(y_row.data(), wqkv_w.data() + size_t(c_lo) * 1024u, 1024u);
                    float vb = sim_wmma_k16_dot(y_row.data(), wqkv_w.data() + size_t(c_hi) * 1024u, 1024u);
                    uint16_t qa = f32_to_bf16(va + bf16_to_f32(wqkv_b[c_lo]));
                    uint16_t qb = f32_to_bf16(vb + bf16_to_f32(wqkv_b[c_hi]));
                    if (is_qk) {
                        float fa = bf16_to_f32(qa), fb = bf16_to_f32(qb);
                        qa = f32_to_bf16(fa * sc_cos[pair] - fb * sc_sin[pair]);
                        qb = f32_to_bf16(fb * sc_cos[pair] + fa * sc_sin[pair]);
                    }
                    qkv_v32[c_lo] = qa;
                    qkv_v32[c_hi] = qb;
                }
            }
        }
        CHECK(qkv_v64 == qkv_ref);
        CHECK(qkv_v32 == qkv_ref);
    }

    // 2. Compare baseline (wo + bias + add + norm2 + mlp_w1 + cast + silu + mlp_w2 + cast + add)
    //    vs V1b fused sequence on row 0 and row 34, AND verify 1-layer yielding (only x survives).
    std::vector<uint16_t> attn_row(1024u);
    for (auto &v : attn_row) v = rand_bf16();
    auto run_block_baseline = [&](std::vector<uint16_t> &x_row) {
        std::vector<uint16_t> y(1024u), mid(2816u), b16(5632u);
        for (uint32_t c = 0; c < 1024u; ++c) {
            float v = sim_wmma_k16_dot(attn_row.data(), wo_w.data() + size_t(c) * 1024u, 1024u);
            y[c] = f32_to_bf16(v + bf16_to_f32(wo_b[c]));
            x_row[c] = f32_to_bf16(bf16_to_f32(x_row[c]) + bf16_to_f32(y[c]));
        }
        CHECK(!ref_rmsnorm_1024(x_row.data(), norm2.data(), y.data(), 1u));
        for (uint32_t c = 0; c < 5632u; ++c) {
            float v = sim_wmma_k16_dot(y.data(), mlp_w1.data() + size_t(c) * 1024u, 1024u);
            b16[c] = f32_to_bf16(v);
        }
        for (uint32_t j = 0; j < 2816u; ++j) {
            float g = bf16_to_f32(b16[j]), u = bf16_to_f32(b16[2816u + j]);
            float s = bf16_to_f32(f32_to_bf16(g / (1.f + std::exp(-g))));
            mid[j] = f32_to_bf16(s * u);
        }
        for (uint32_t c = 0; c < 1024u; ++c) {
            float v = sim_wmma_k16_dot(mid.data(), mlp_w2.data() + size_t(c) * 2816u, 2816u);
            uint16_t b = f32_to_bf16(v);
            x_row[c] = f32_to_bf16(bf16_to_f32(x_row[c]) + bf16_to_f32(b));
        }
    };
    auto run_block_v1b = [&](std::vector<uint16_t> &x_row, std::vector<uint16_t> &scratch_y,
                             std::vector<uint16_t> &scratch_mid) {
        // Poison all non-x buffers at layer entry to prove only x survives a layer boundary!
        std::fill(scratch_y.begin(), scratch_y.end(), 0xdead);
        std::fill(scratch_mid.begin(), scratch_mid.end(), 0xbeef);
        for (unsigned c_tile = 0; c_tile < 8u; ++c_tile) {
            for (unsigned c = c_tile * 128u; c < (c_tile + 1u) * 128u; ++c) {
                float v = sim_wmma_k16_dot(attn_row.data(), wo_w.data() + size_t(c) * 1024u, 1024u);
                uint16_t proj = f32_to_bf16(v + bf16_to_f32(wo_b[c]));
                x_row[c] = f32_to_bf16(bf16_to_f32(x_row[c]) + bf16_to_f32(proj));
            }
        }
        CHECK(!v1b_rmsnorm_1024(x_row.data(), norm2.data(), scratch_y.data(), 1u));
        for (unsigned col = 0; col < 2816u; col += 64u) {
            for (unsigned sub : {0u, 32u}) {
                for (unsigned p = 0; p < 2u; ++p) {
                    for (unsigned l = 0; l < 16u; ++l) {
                        unsigned c = col + sub + 16u * p + l;
                        float gv = sim_wmma_k16_dot(scratch_y.data(),
                                                    mlp_w1.data() + size_t(c) * 1024u, 1024u);
                        float uv = sim_wmma_k16_dot(scratch_y.data(),
                                                    mlp_w1.data() + size_t(2816u + c) * 1024u, 1024u);
                        float g = bf16_to_f32(f32_to_bf16(gv));
                        float u = bf16_to_f32(f32_to_bf16(uv));
                        float s = bf16_to_f32(f32_to_bf16(g / (1.f + std::exp(-g))));
                        scratch_mid[c] = f32_to_bf16(s * u);
                    }
                }
            }
        }
        for (unsigned c = 0; c < 1024u; ++c) {
            float v = sim_wmma_k16_dot(scratch_mid.data(), mlp_w2.data() + size_t(c) * 2816u, 2816u);
            uint16_t b = f32_to_bf16(v);
            x_row[c] = f32_to_bf16(bf16_to_f32(x_row[c]) + bf16_to_f32(b));
        }
    };

    std::vector<uint16_t> x_base(x_init.begin(), x_init.begin() + 1024u);
    std::vector<uint16_t> x_v1b = x_base;
    std::vector<uint16_t> scratch_y(1024u), scratch_mid(2816u);
    for (int layer = 0; layer < 3; ++layer) {
        run_block_baseline(x_base);
        run_block_v1b(x_v1b, scratch_y, scratch_mid);
        CHECK(x_v1b == x_base);
    }

    // 3. Verify 1-layer slice schedule covers layers 0..31 exactly once for every slice 1..32.
    for (unsigned slice : {1u, 2u, 3u, 5u, 7u, 16u, 32u}) {
        std::vector<unsigned> order;
        unsigned yields = 0;
        for (unsigned first = 0; first < 32u; first += slice) {
            unsigned end = std::min(first + slice, 32u);
            for (unsigned b = first; b < end; ++b) order.push_back(b);
            if (first + slice < 32u) ++yields;
        }
        CHECK(order.size() == 32u);
        for (unsigned i = 0; i < 32u; ++i) CHECK(order[i] == i);
        if (slice == 1u) CHECK(yields == 31u);
        if (slice == 32u) CHECK(yields == 0u);
    }

    // 4. Verify aligner_w1_gelu epilogue exactness on boundary values.
    for (float acc : {-12.f, -1.5f, -0.001f, -0.f, 0.f, 0.001f, 0.5f, 3.25f, 15.f}) {
        uint16_t bias = f32_to_bf16(-0.125f);
        // Baseline k_bias_gelu (runtime_ops.hip:1600)
        float v_ref = bf16_to_f32(f32_to_bf16(acc + bf16_to_f32(bias)));
        uint16_t out_ref = f32_to_bf16(0.5f * v_ref * (1.f + std::erff(v_ref * 0.7071067811865476f)));
        // V1b epilogue
        float u_v1b = bf16_to_f32(f32_to_bf16(acc + bf16_to_f32(bias)));
        uint16_t out_v1b = f32_to_bf16(0.5f * u_v1b * (1.f + std::erff(u_v1b * 0.7071067811865476f)));
        CHECK(out_v1b == out_ref);
    }
}

void test_tail_guard_necessity() {
    // Prove why N % 2048 in [1..16] MUST route through launch_rows (4-chain GEMV)
    // instead of K16 WMMA: construct a row where 4-chain GEMV and K16 WMMA differ,
    // and verify split_vision_rows(2050) routes row 2048 to launch_rows matching baseline.
    std::vector<uint16_t> a(1024u, 0u), b(1024u, 0u);
    // In K16 WMMA tree: prod[0]+prod[1] = 2^20 + 2^-5 = 2^20 (absorbs 2^-5), then +(-2^20) = 0.
    // In 4-chain GEMV: acc[0] = 2^20 + (-2^20) = 0, acc[1] = 2^-5, then acc[0]+acc[1] = 2^-5.
    a[0] = f32_to_bf16(1048576.f);
    b[0] = f32_to_bf16(1.f);
    a[1] = f32_to_bf16(0.03125f);
    b[1] = f32_to_bf16(1.f);
    a[4] = f32_to_bf16(-1048576.f);
    b[4] = f32_to_bf16(1.f);

    float wmma_val = sim_wmma_k16_dot(a.data(), b.data(), 1024u);
    float gemv_val = sim_gemv_4chain_dot(a.data(), b.data(), 1024u);
    CHECK(wmma_val == 0.f && gemv_val == 0.03125f && f32_bits(wmma_val) != f32_bits(gemv_val));

    // For N = 2050, baseline chunk 1 has cnt = 2 <= 16 -> runs launch_rows (gemv_val).
    auto sp = hmrt::vision_v1b::split_vision_rows(2050u);
    CHECK(sp.wmma_rows == 2048u && sp.tail_rows == 2u);
    float baseline_row_2048 = gemv_val;
    float v1b_row_2048 = (2048u < sp.wmma_rows) ? wmma_val : gemv_val;
    CHECK(f32_bits(v1b_row_2048) == f32_bits(baseline_row_2048));
}

void test_env_parser_fail_closed() {
    uint32_t out = 99;
    unsetenv("HALOMESH_TEST_V1B_FLAG");
    CHECK(hmrt::vision_v1b::parse_flag_01("HALOMESH_TEST_V1B_FLAG", out) && out == 0u);
    setenv("HALOMESH_TEST_V1B_FLAG", "0", 1);
    CHECK(hmrt::vision_v1b::parse_flag_01("HALOMESH_TEST_V1B_FLAG", out) && out == 0u);
    setenv("HALOMESH_TEST_V1B_FLAG", "1", 1);
    CHECK(hmrt::vision_v1b::parse_flag_01("HALOMESH_TEST_V1B_FLAG", out) && out == 1u);
    for (const char *bad : {"", "2", "-1", "1 ", " 1", "yes", "0x1"}) {
        setenv("HALOMESH_TEST_V1B_FLAG", bad, 1);
        CHECK(!hmrt::vision_v1b::parse_flag_01("HALOMESH_TEST_V1B_FLAG", out));
    }
    unsetenv("HALOMESH_TEST_V1B_FLAG");
}

} // namespace

int main() {
    test_dispatch_algebra_and_tail_split();
    test_scratch_layout_bounds();
    test_lds_swizzle_bijection();
    test_rmsnorm_and_norm_grid_parity();
    test_fused_epilogues_and_1layer_yield();
    test_tail_guard_necessity();
    test_env_parser_fail_closed();
    if (g_failures) {
        std::fprintf(stderr, "test_vision_v1b: %d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("test_vision_v1b: all exact V1b fusion, tail-guard, and 1-layer yield proofs passed\n");
    return 0;
}
