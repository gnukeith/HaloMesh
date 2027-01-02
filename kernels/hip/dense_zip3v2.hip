#include "common.hpp"
#include "zip3v2.hpp"
#include <type_traits>

namespace {
using namespace hm;
using Eight = hm_bf16 __attribute__((ext_vector_type(8)));

struct ZipV2Load {
    uint32_t sm_lo;
    uint32_t sm_hi;
    uint32_t word;
};

struct ZipV2SuperLoad {
    uint32_t sm_lo;
    uint32_t sm_hi;
    uint32_t plane_word;
    uint32_t super_base;
};

template <unsigned Lane> __device__ __forceinline__ uint32_t quad_word(uint32_t word) {
    static_assert(Lane < 4);
    return __builtin_amdgcn_update_dpp(0, word, 0x55 * Lane, 15, 15, true);
}

template <bench::Load Policy>
__device__ __forceinline__ void load_sm_u32x2(const uint8_t *base, uint32_t byte_off,
                                              uint32_t &lo, uint32_t &hi) {
    if constexpr (Policy == bench::Load::nt || Policy == bench::Load::sm_nt) {
        const uint64_t v =
            __builtin_nontemporal_load(reinterpret_cast<const uint64_t *>(base + byte_off));
        lo = uint32_t(v);
        hi = uint32_t(v >> 32);
    } else {
        __builtin_memcpy(&lo, base + byte_off, 4);
        __builtin_memcpy(&hi, base + byte_off + 4u, 4);
    }
}

// Fast 256-weight superblock fetch when row_base_elem % 256 == 0 and col % 256 == 0.
// Every lane fetches its 8 sign/mantissa bytes and (for s < 3) one plane word.
// Lane-uniform super_prefix is loaded once per wave iteration via scalar load.
template <bench::Load Policy>
__device__ __forceinline__ ZipV2SuperLoad fetch_super_aligned(const uint8_t *row_sm,
                                                              const uint32_t *row_planes,
                                                              const uint32_t *row_super,
                                                              uint32_t col, uint32_t lane) {
    const uint32_t s = lane & 3u;
    const uint32_t sm_off = col + (lane << 3);
    const uint32_t plane_base = (col >> 4) + (col >> 5);
    const uint32_t plane_idx = plane_base + (lane - (lane >> 2));
    uint32_t lo = 0, hi = 0;
    load_sm_u32x2<Policy>(row_sm, sm_off, lo, hi);
    const uint32_t pw = s < 3u ? row_planes[plane_idx] : 0u;
    const uint32_t sb = row_super[col >> 8];
    return {lo, hi, pw, sb};
}

__device__ __forceinline__ Eight decode_super_aligned(const uint8_t *exponents, uint8_t first,
                                                      ZipV2SuperLoad v, uint32_t lane) {
    const uint32_t p0 = quad_word<0>(v.plane_word);
    const uint32_t p1 = quad_word<1>(v.plane_word);
    const uint32_t p2 = quad_word<2>(v.plane_word);
    const uint32_t cnt = uint32_t(__builtin_popcount(p0 & p1 & p2));
    const uint32_t bbase = zip3v2_wave_block_base(v.super_base, cnt, lane);
    const ZipBlock zb{p0, p1, p2, bbase};
    return __builtin_bit_cast(Eight,
                              unzip8_u32(exponents, first, zb, (lane & 3u) << 3, v.sm_lo, v.sm_hi));
}

// General block-aligned fetch for arbitrary K % 32 == 0 (when row*K is not a
// multiple of 256, or in K64 prefill tiles where a quad reads one 32-weight block).
template <bench::Load Policy = bench::Load::normal>
__device__ __forceinline__ ZipV2Load fetch8_v2(hm_zip3_v2 w, size_t elem_i) {
    const uint32_t s = threadIdx.x & 3u;
    const size_t block = elem_i >> 5;
    uint32_t lo = 0, hi = 0;
    if constexpr (Policy == bench::Load::nt || Policy == bench::Load::sm_nt) {
        const uint64_t v = __builtin_nontemporal_load(
            reinterpret_cast<const uint64_t *>(w.sign_mantissa + elem_i));
        lo = uint32_t(v);
        hi = uint32_t(v >> 32);
    } else {
        __builtin_memcpy(&lo, w.sign_mantissa + elem_i, 4);
        __builtin_memcpy(&hi, w.sign_mantissa + elem_i + 4u, 4);
    }
    const uint32_t word =
        s == 3u ? zip3v2_block_base(w, block) : w.planes[(block << 1) + block + s];
    return {lo, hi, word};
}

__device__ __forceinline__ Eight weights8_v2(hm_zip3_v2 w, uint32_t offset_in_block, ZipV2Load v) {
    const ZipBlock zb{quad_word<0>(v.word), quad_word<1>(v.word), quad_word<2>(v.word),
                      quad_word<3>(v.word)};
    return __builtin_bit_cast(
        Eight, unzip8_u32(w.exponents, w.first, zb, offset_in_block, v.sm_lo, v.sm_hi));
}

inline bool valid_zip3_v2(hm_zip3_v2 w) {
    return w.sign_mantissa && aligned(w.planes, 4) && aligned(w.super_prefix, 4) &&
           w.exponents && w.first <= 249u;
}

template <class W> struct SecondProjectionV2 {
    W weights;
    hm_bf16 *output;
};

// Wave32 GEMV / small-batch GEMM (M = 1..16) for HMZ3-v2.
// Preserves exact 4-chain FMA order + sum_wave<32> reduction order of hm_zip3.
// When K % 256 == 0, uses the 1-scalar-load + 3-shuffle superblock wave scan
// with wave-uniform 64-bit row pointers and 32-bit inner-loop offsets.
template <unsigned M, class Y, bool Aligned256, bool Exact = true,
          bench::Load Policy = bench::Load::sm_nt>
__global__ __launch_bounds__(128) void dense_rows_v2(const hm_bf16 *x, hm_zip3_v2 w, Y *y,
                                                     uint32_t m, uint32_t n, uint32_t k,
                                                     const uint32_t *ids, uint32_t total,
                                                     uint32_t *err) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_in_blk = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t out = blockIdx.x * (blockDim.x >> 5) + wave_in_blk;
    if (out >= n) return;
    const uint32_t row = __builtin_amdgcn_readfirstlane(indexed_row(ids, out, total));
    if (row == UINT32_MAX) return reject(err, HM_INVALID_ARGUMENT);

    float acc[M][4]{};
    if constexpr (Aligned256) {
        const uint64_t row_base = uint64_t(row) * uint64_t(k);
        const uint64_t row_blocks = row_base >> 5;
        const uint8_t *row_sm = w.sign_mantissa + row_base;
        const uint32_t *row_planes = w.planes + (row_blocks << 1) + row_blocks;
        const uint32_t *row_super = w.super_prefix + (row_base >> 8);
        constexpr bool pipeline = M <= 8;
        ZipV2SuperLoad next =
            pipeline ? fetch_super_aligned<Policy>(row_sm, row_planes, row_super, 0u, lane)
                     : ZipV2SuperLoad{};
        for (uint32_t col = 0; col < k; col += 256u) {
            ZipV2SuperLoad cur;
            if constexpr (pipeline) {
                cur = next;
                if (col + 256u < k)
                    next = fetch_super_aligned<Policy>(row_sm, row_planes, row_super, col + 256u,
                                                       lane);
            } else {
                cur = fetch_super_aligned<Policy>(row_sm, row_planes, row_super, col, lane);
            }
            const Eight v = decode_super_aligned(w.exponents, w.first, cur, lane);
            const uint32_t x_col = col + (lane << 3);
#pragma unroll
            for (unsigned r = 0; r < M; ++r) {
                if constexpr (!Exact) {
                    if (r && !(r & 1u)) __builtin_amdgcn_sched_barrier(0);
                    if (r >= m) continue;
                }
                Eight a;
                const hm_bf16 *src = x + uint64_t(r) * uint64_t(k) + x_col;
                if constexpr (M == 1)
                    __builtin_memcpy(&a, src, sizeof(a));
                else
                    a = load<Eight>(src);
                dense_accumulate(acc[r], v, a);
            }
        }
    } else {
        const size_t row_base = size_t(row) * k;
        for (uint32_t group = lane; group < k / 8u; group += 32u) {
            const size_t i = row_base + size_t(group) * 8u;
            const ZipV2Load cur = fetch8_v2<Policy>(w, i);
            const Eight v = weights8_v2(w, (lane & 3u) << 3, cur);
            const uint32_t x_col = group << 3;
#pragma unroll
            for (unsigned r = 0; r < M; ++r) {
                if constexpr (!Exact) {
                    if (r && !(r & 1u)) __builtin_amdgcn_sched_barrier(0);
                    if (r >= m) continue;
                }
                Eight a;
                const hm_bf16 *src = x + size_t(r) * k + x_col;
                if constexpr (M == 1)
                    __builtin_memcpy(&a, src, sizeof(a));
                else
                    a = load<Eight>(src);
                dense_accumulate(acc[r], v, a);
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < M; ++r) {
        if constexpr (!Exact)
            if (r >= m) continue;
        float sum = sum_wave(dense_sum(acc[r]));
        if (!lane)
            store(y, std::is_same_v<Y, float> ? HM_FP32 : HM_BF16, size_t(r) * n + out, sum, err);
    }
}

// Paired HMZ3-v2 projection (wq_a + wkv) in one launch; independent of dense.hip::dense_pair.
template <unsigned M, bool Aligned256, bench::Load Policy>
__global__ __launch_bounds__(128) void dense_pair_split_v2(const hm_bf16 *x, hm_zip3_v2 wa,
                                                           hm_zip3_v2 wb, hm_bf16 *ya, hm_bf16 *yb,
                                                           uint32_t m, uint32_t na, uint32_t nb,
                                                           uint32_t k, uint32_t *err) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_in_blk = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    uint32_t out = blockIdx.x * (blockDim.x >> 5) + wave_in_blk;
    const uint32_t total = na + nb;
    if (out >= total) return;
    hm_zip3_v2 w = wa;
    hm_bf16 *y = ya;
    uint32_t n = na;
    if (out >= na) {
        out -= na;
        w = wb;
        y = yb;
        n = nb;
    }
    float acc[M][4]{};
    if constexpr (Aligned256) {
        const uint64_t row_base = uint64_t(out) * uint64_t(k);
        const uint64_t row_blocks = row_base >> 5;
        const uint8_t *row_sm = w.sign_mantissa + row_base;
        const uint32_t *row_planes = w.planes + (row_blocks << 1) + row_blocks;
        const uint32_t *row_super = w.super_prefix + (row_base >> 8);
        constexpr bool pipeline = M <= 8;
        ZipV2SuperLoad next =
            pipeline ? fetch_super_aligned<Policy>(row_sm, row_planes, row_super, 0u, lane)
                     : ZipV2SuperLoad{};
        for (uint32_t col = 0; col < k; col += 256u) {
            ZipV2SuperLoad cur;
            if constexpr (pipeline) {
                cur = next;
                if (col + 256u < k)
                    next = fetch_super_aligned<Policy>(row_sm, row_planes, row_super, col + 256u,
                                                       lane);
            } else {
                cur = fetch_super_aligned<Policy>(row_sm, row_planes, row_super, col, lane);
            }
            const Eight v = decode_super_aligned(w.exponents, w.first, cur, lane);
            const uint32_t x_col = col + (lane << 3);
#pragma unroll
            for (unsigned r = 0; r < M; ++r) {
                if (r >= m) continue;
                Eight a = load<Eight>(x + uint64_t(r) * uint64_t(k) + x_col);
                dense_accumulate(acc[r], v, a);
            }
        }
    } else {
        const size_t row_base = size_t(out) * k;
        for (uint32_t group = lane; group < k / 8u; group += 32u) {
            const size_t i = row_base + size_t(group) * 8u;
            const Eight v = weights8_v2(w, (lane & 3u) << 3, fetch8_v2<Policy>(w, i));
            const uint32_t x_col = group << 3;
#pragma unroll
            for (unsigned r = 0; r < M; ++r) {
                if (r >= m) continue;
                Eight a = load<Eight>(x + size_t(r) * k + x_col);
                dense_accumulate(acc[r], v, a);
            }
        }
    }
#pragma unroll
    for (unsigned r = 0; r < M; ++r) {
        if (r >= m) continue;
        float sum = sum_wave(dense_sum(acc[r]));
        if (!lane) store(y, HM_BF16, size_t(r) * n + out, sum, err);
    }
}

using Fragment = BfFragment;
using Acc = float __attribute__((ext_vector_type(8)));

// Single-panel register-prefetched BK=64 WMMA prefill tile for HMZ3-v2.
// LDS size:
//   Rows=64,  Cols=64 -> 8 * 128 * 16 = 16,384 B (<= 26,112 B, 10-12 w/SIMD)
//   Rows=128, Cols=64 -> 8 * 192 * 16 = 24,576 B (<= 26,112 B, 10 w/SIMD)
// Preserves exact ascending K16 v_wmma_f32_16x16x16_bf16_w32 accumulation order.
template <unsigned Rows, unsigned Cols, bool Full, class Y>
__global__ __launch_bounds__(256, 4) void prefill_v2(const hm_bf16 *x, hm_zip3_v2 w, Y *y,
                                                     uint32_t m, uint32_t n, uint32_t k,
                                                     uint32_t *err) {
    constexpr unsigned groups = Cols / 32;
    constexpr unsigned height = Rows / 4; // 8 waves = 4 row-pairs x 2 col-halves
    constexpr unsigned stride = 32;       // 256 / 8 = 32 rows per pass
    constexpr unsigned step = 64;         // 8 strips * 8 weights = 2 HMZ3 blocks
    using Strip = typename BfTile<Rows + Cols>::Strip;
    __shared__ Strip panel[8][Rows + Cols];

    const auto tile = swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, false);
    const unsigned t = threadIdx.x;
    const unsigned l = t & 15u;
    const unsigned half = (t >> 4) & 1u;
    const unsigned wave = t >> 5;
    const unsigned row = tile.row * Rows;
    const unsigned col = tile.col * Cols;
    const unsigned ar = (wave >> 1) * height;
    const unsigned bc = (wave & 1u) * (Cols >> 1) + l;
    const unsigned strip = t & 7u;
    const unsigned first = t >> 3;

    Acc acc[height / 16][groups]{};
    Eight next_x[Rows / stride];
    ZipV2Load next_w[Cols / stride];

    auto fetch = [&](size_t z) {
        const size_t offset = z + size_t(strip) * 8u;
#pragma unroll
        for (unsigned j = 0; j < Rows / stride; ++j) {
            const unsigned r = row + first + j * stride;
            next_x[j] = Full || (r < m && offset < k)
                            ? load<Eight>(x + size_t(r) * k + offset)
                            : Eight{};
        }
#pragma unroll
        for (unsigned j = 0; j < Cols / stride; ++j) {
            const unsigned c = col + first + j * stride;
            if (!Full && (c >= n || offset >= k))
                next_w[j] = {};
            else
                next_w[j] = fetch8_v2<bench::Load::normal>(w, size_t(c) * k + offset);
        }
    };

    auto stage = [&]() {
#pragma unroll
        for (unsigned j = 0; j < Rows / stride; ++j)
            panel[strip][prefill_row(first + j * stride, strip)] = next_x[j];
#pragma unroll
        for (unsigned j = 0; j < Cols / stride; ++j) {
            const Eight v = weights8_v2(w, (strip & 3u) << 3, next_w[j]);
            panel[strip][Rows + prefill_row(first + j * stride, strip)] = v;
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    auto compute = [&](size_t z) {
#pragma unroll
        for (unsigned h = 0; h < 4; ++h) {
            if (!Full && z + size_t(h) * 16u >= k) break;
            auto get = [&](unsigned r) {
                using Pair = typename BfTile<Rows + Cols>::Halves;
                const unsigned s = h << 1;
                Pair v{panel[s][prefill_row(r, s)], panel[s + 1u][prefill_row(r, s + 1u)]};
                return __builtin_bit_cast(Fragment, v);
            };
            Fragment a[height / 16];
#pragma unroll
            for (unsigned i = 0; i < height / 16; ++i) a[i] = get(ar + l + 16u * i);
#pragma unroll
            for (unsigned j = 0; j < groups; ++j) {
                Fragment b = get(Rows + bc + 16u * j);
#pragma unroll
                for (unsigned i = 0; i < height / 16; ++i)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b, acc[i][j]);
            }
#pragma unroll
            for (unsigned i = 0; i < height / 16; ++i)
#pragma unroll
                for (unsigned j = 0; j < groups; ++j)
                    asm volatile("" : "+v"(acc[i][j]) : : "memory");
        }
    };

    fetch(0);
    for (size_t z = 0; z < k; z += step) {
        if (z) sync_lds();
        stage();
        sync_lds();
        if (z + step < k) fetch(z + step);
        compute(z);
    }

    bool invalid = false;
#pragma unroll
    for (unsigned i = 0; i < height / 16; ++i)
#pragma unroll
        for (unsigned j = 0; j < groups; ++j)
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                const unsigned r = row + ar + 16u * i + 2u * unsigned(d) + half;
                const unsigned c = col + bc + 16u * j;
                if (Full || (r < m && c < n)) {
                    const float v = acc[i][j][d];
                    if constexpr (std::is_same_v<Y, hm_bf16>) {
                        const hm_bf16 b = bf16(v);
                        invalid |= (b & 0x7f80u) == 0x7f80u;
                        y[size_t(r) * n + c] = b;
                    } else {
                        invalid |= !isfinite(v);
                        y[size_t(r) * n + c] = v;
                    }
                }
            }
    if (invalid) reject(err);
}

// Exact 4-chain DFly/shortlist row projection for HMZ3-v2 (supports row_ids).
template <unsigned Rows>
__global__ __launch_bounds__(128) void k_dense_rows_v2(const ZipStrip *x, hm_zip3_v2 packed,
                                                       const uint32_t *ids, uint32_t count,
                                                       uint32_t m, uint32_t n, uint32_t k,
                                                       void *out, hm_dtype_t type, uint32_t *err) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_in_blk = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const uint32_t col = blockIdx.x * 4u + wave_in_blk;
    if (col >= count) return;
    const uint32_t first = blockIdx.y * Rows;
    const uint32_t row =
        __builtin_amdgcn_readfirstlane(ids ? ids[first * count + col] : col);
    if (row >= n) return reject(err, HM_INVALID_ARGUMENT);
    float sums[Rows][4]{};
    const uint32_t row_block = row * (k >> 5);
    const uint8_t *row_sm = packed.sign_mantissa + (uint64_t(row_block) << 5);
    const ZipStrip *x_base = x + size_t(first) * (k >> 3);
    for (uint32_t j = lane * 8u; j < k; j += 256u) {
        uint32_t sm_lo = 0u, sm_hi = 0u;
        __builtin_memcpy(&sm_lo, row_sm + j, 4);
        __builtin_memcpy(&sm_hi, row_sm + j + 4u, 4);
        const ZipBlock zb = zip_block_u32(packed, row_block + (j >> 5));
        const ZipStrip v = unzip8_u32(packed.exponents, packed.first, zb, j & 31u, sm_lo, sm_hi);
        const uint32_t strip = j >> 3;
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r)
            if (first + r < m)
                dense_accumulate(sums[r], v, x_base[r * (k >> 3) + strip]);
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        if (first + r >= m) break;
        const float value = sum_wave(dense_sum(sums[r]));
        if (!lane) store(out, type, size_t(first + r) * count + col, value, err);
    }
}

// HMZ3-v2 embedding gather kernel: one workgroup per row, 256 threads.
__global__ __launch_bounds__(256) void k_embed_v2(hm_zip3_v2 packed, uint32_t cols,
                                                  uint32_t vocab_rows, const uint32_t *tokens,
                                                  hm_bf16 *out, uint32_t col_off, uint32_t out_cols,
                                                  uint32_t single_token) {
    const uint32_t r = blockIdx.x;
    const uint32_t tok = tokens ? tokens[r] : single_token;
    if (tok >= vocab_rows) return;
    hm_bf16 *dst = out + size_t(r) * out_cols + col_off;
    const size_t row_base = size_t(tok) * cols;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const size_t i = row_base + c;
        const size_t block = i >> 5;
        const uint32_t lane = uint32_t(i & 31u);
        const uint32_t bit = 1u << lane;
        const uint32_t *pl = packed.planes + (block << 1) + block;
        const uint32_t p0 = pl[0], p1 = pl[1], p2 = pl[2];
        const uint32_t code = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) |
                              (((p2 >> lane) & 1u) << 2);
        uint32_t exponent = uint32_t(packed.first) + code;
        if (code == 7u) {
            const uint32_t mask = p0 & p1 & p2;
            const uint32_t bbase = zip3v2_block_base(packed, block);
            exponent = packed.exponents[bbase + uint32_t(__builtin_popcount(mask & (bit - 1u)))];
        }
        const uint32_t sm = packed.sign_mantissa[i];
        dst[c] = uint16_t(((sm & 0x80u) << 8) | (exponent << 7) | (sm & 0x7fu));
    }
}

template <class Run> hm_status_t dispatch_dense_v2(uint32_t m, Run run) {
    if (m == 1) return run.template operator()<1>();
    if (m <= 8) return dispatch_rows(m, run);
    return m <= 12 ? run.template operator()<12>() : run.template operator()<16>();
}

template <bench::Load Policy, class Y>
hm_status_t launch_rows_v2_policy(hm_context c, const hm_bf16 *x, hm_zip3_v2 w, Y *y, uint32_t m,
                                  uint32_t n, uint32_t k, const uint32_t *ids = nullptr,
                                  uint32_t total = 0) {
    if (!valid(c) || !aligned(x, 2) || !aligned(y, alignof(Y)) || !valid_zip3_v2(w) || !m ||
        m > 16 || !n || n > INT32_MAX / 32 || !k || (k & 31u))
        return HM_INVALID_ARGUMENT;
    if (!ids) total = n;
    const uint32_t waves = !ids && m == 1 && n <= 512 && k >= 2048 ? 1u : 4u;
    const uint32_t grid = (n + waves - 1u) / waves;
    const bool aligned_256 = (k & 255u) == 0;
    auto run = [&]<unsigned M>() {
        constexpr bool exact = M <= 8;
        if (aligned_256)
            dense_rows_v2<M, Y, true, exact, Policy>
                <<<grid, 32u * waves, 0, stream(c)>>>(x, w, y, m, n, k, ids, total, c.device_error);
        else
            dense_rows_v2<M, Y, false, exact, Policy>
                <<<grid, 32u * waves, 0, stream(c)>>>(x, w, y, m, n, k, ids, total, c.device_error);
        return launched();
    };
    return dispatch_dense_v2(m, run);
}

template <class Y>
hm_status_t launch_rows_v2(hm_context c, const hm_bf16 *x, hm_zip3_v2 w, Y *y, uint32_t m,
                           uint32_t n, uint32_t k, const uint32_t *ids = nullptr,
                           uint32_t total = 0) {
    using enum bench::Load;
    if (!aligned(w.sign_mantissa, 8) || (m == 16 && n <= 512 && k >= 4096))
        return launch_rows_v2_policy<normal>(c, x, w, y, m, n, k, ids, total);
    return launch_rows_v2_policy<sm_nt>(c, x, w, y, m, n, k, ids, total);
}

template <class Y>
hm_status_t launch_prefill_v2(hm_context c, const hm_bf16 *x, hm_zip3_v2 w, Y *y, uint32_t m,
                              uint32_t n, uint32_t k) {
    if (!valid(c) || !aligned(x, 16) || !valid_zip3_v2(w) || !aligned(y, alignof(Y)) || !m ||
        m > 65535u * 64u || !n || n > INT32_MAX || !k || (k & 31u))
        return HM_INVALID_ARGUMENT;
    if (m <= 16 && n <= INT32_MAX / 32) return launch_rows_v2(c, x, w, y, m, n, k);
    auto run = [&]<unsigned Rows, unsigned Cols>() {
        dim3 grid((n + Cols - 1u) / Cols, (m + Rows - 1u) / Rows);
        if (!(m % Rows) && !(n % Cols) && !(k % 64u))
            prefill_v2<Rows, Cols, true, Y><<<grid, 256, 0, stream(c)>>>(
                x, w, y, m, n, k, c.device_error);
        else
            prefill_v2<Rows, Cols, false, Y><<<grid, 256, 0, stream(c)>>>(
                x, w, y, m, n, k, c.device_error);
        return launched();
    };
    if (m <= 64u) return run.template operator()<64, 64>();
    return run.template operator()<128, 64>();
}

} // namespace

hm_status_t hm_zip3_v2_gemv(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, float *y, uint32_t n,
                            uint32_t k) {
    return launch_rows_v2(ctx, x, w, y, 1u, n, k);
}

hm_status_t hm_zip3_v2_gemv_bf16(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, hm_bf16 *y,
                                 uint32_t n, uint32_t k) {
    return launch_rows_v2(ctx, x, w, y, 1u, n, k);
}

hm_status_t hm_zip3_v2_gemv_indexed(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w,
                                    const uint32_t *row_ids, float *y, uint32_t count,
                                    uint32_t total_n, uint32_t k) {
    if (!hm::aligned(row_ids, 4) || !total_n || total_n > INT32_MAX) return HM_INVALID_ARGUMENT;
    return launch_rows_v2(ctx, x, w, y, 1u, count, k, row_ids, total_n);
}

hm_status_t hm_zip3_v2_gemm(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, float *y, uint32_t m,
                            uint32_t n, uint32_t k) {
    return launch_prefill_v2(ctx, x, w, y, m, n, k);
}

hm_status_t hm_zip3_v2_gemm_bf16(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, hm_bf16 *y,
                                 uint32_t m, uint32_t n, uint32_t k) {
    return launch_prefill_v2(ctx, x, w, y, m, n, k);
}

hm_status_t hm_zip3_v2_gemm_pair_bf16(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 a, hm_zip3_v2 b,
                                      hm_bf16 *ya, hm_bf16 *yb, uint32_t m, uint32_t na,
                                      uint32_t nb, uint32_t k) {
    if (!hm::valid(ctx) || !hm::aligned(x, 16) || !valid_zip3_v2(a) || !valid_zip3_v2(b) ||
        !hm::aligned(ya, 2) || !hm::aligned(yb, 2) || !m || m > 16 || !na || !nb ||
        na > INT32_MAX / 32 || nb > INT32_MAX / 32 || !k || (k & 31u) ||
        hm::overlaps(ya, size_t(m) * na * 2u, yb, size_t(m) * nb * 2u))
        return HM_INVALID_ARGUMENT;
    const uint32_t grid = (na + nb + 3u) / 4u;
    const bool aligned_256 = (k & 255u) == 0;
    const bool use_nt = hm::aligned(a.sign_mantissa, 8) && hm::aligned(b.sign_mantissa, 8);
    auto run = [&]<unsigned Rows>() {
        auto launch = [&]<bool A256, bench::Load P>() {
            dense_pair_split_v2<Rows, A256, P><<<grid, 128, 0, hm::stream(ctx)>>>(
                x, a, b, ya, yb, m, na, nb, k, ctx.device_error);
            return hm::launched();
        };
        if (aligned_256)
            return use_nt ? launch.template operator()<true, bench::Load::sm_nt>()
                          : launch.template operator()<true, bench::Load::normal>();
        return use_nt ? launch.template operator()<false, bench::Load::sm_nt>()
                      : launch.template operator()<false, bench::Load::normal>();
    };
    return dispatch_dense_v2(m, run);
}

hm_status_t hm_zip3_v2_dense_rows(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w,
                                  const uint32_t *row_ids, uint32_t count, void *y,
                                  hm_dtype_t dtype, uint32_t m, uint32_t n, uint32_t k) {
    if (!hm::valid(ctx) || !hm::aligned(x, 16) || !valid_zip3_v2(w) ||
        !hm::valid_output(y, dtype) || !m || !n || !k || (k & 31u) ||
        (row_ids && (!count || !hm::aligned(row_ids, 4))) ||
        uint64_t(n) * (k >> 5) > UINT32_MAX)
        return HM_INVALID_ARGUMENT;
    if (!row_ids) count = n;
    auto launch = [&]<unsigned Rows>() {
        dim3 grid((count + 3u) / 4u, (m + Rows - 1u) / Rows);
        k_dense_rows_v2<Rows><<<grid, 128, 0, hm::stream(ctx)>>>(
            reinterpret_cast<const hm::ZipStrip *>(x), w, row_ids, count, m, n, k, y, dtype,
            ctx.device_error);
        return hm::launched();
    };
    return row_ids ? launch.template operator()<1>() : launch.template operator()<8>();
}

hm_status_t hm_zip3_v2_embed_gather(hm_context ctx, hm_zip3_v2 w, uint32_t cols,
                                    uint32_t vocab_rows, const uint32_t *tokens, uint32_t rows,
                                    hm_bf16 *out, uint32_t col_off, uint32_t out_cols,
                                    uint32_t single_token) {
    if (!hm::valid(ctx) || !valid_zip3_v2(w) || !cols || (cols & 31u) || !vocab_rows || !out ||
        !hm::aligned(out, 2) || (tokens && !hm::aligned(tokens, 4)) ||
        uint64_t(col_off) + cols > out_cols)
        return HM_INVALID_ARGUMENT;
    if (!rows) return HM_OK;
    k_embed_v2<<<rows, 256, 0, hm::stream(ctx)>>>(w, cols, vocab_rows, tokens, out, col_off,
                                                  out_cols, single_token);
    return hm::launched();
}
