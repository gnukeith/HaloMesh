#include "common.hpp"
#include "packed.hpp"
#include <type_traits>

namespace {
using namespace hm;
using Eight = hm_bf16 __attribute__((ext_vector_type(8)));
constexpr unsigned cached_k = 32 * 8;

// Four lanes cooperate on each 32-weight block. Each loads one metadata
// word and eight sign/mantissa bytes, including at the end of a short row.
struct ZipLoad {
    uint64_t sm;
    unsigned word;
};

template <bench::Load Policy = bench::Load::normal>
__device__ ZipLoad fetch8(hm_zip3 w, size_t i) {
    unsigned q = threadIdx.x % 4;
    size_t block = i / 32;
    using enum bench::Load;
    if constexpr (Policy != slc && Policy != slc_dlc) {
        constexpr auto data = (Policy == nt || Policy == sm_nt) ? nt : normal;
        constexpr auto metadata = (Policy == nt || Policy == meta_nt) ? nt : normal;
        auto *meta = q == 3 ? w.prefix + block : w.planes + 3 * block + q;
        return {weight_load<data, uint64_t>(w.sign_mantissa, i),
                weight_load<metadata, unsigned>(meta, 0)};
    } else {
        // Each even lane fetches both strips. The next lane gets its
        // eight bytes by a quad permutation. K%32 keeps pairs complete.
        using Words = unsigned __attribute__((ext_vector_type(4)));
        Words pair{};
        if (!(q & 1)) pair = weight_load<Policy, Words>(w.sign_mantissa, i);
        unsigned lo = exchange<1>(pair[2]), hi = exchange<1>(pair[3]);
        uint64_t sm = q & 1 ? (uint64_t(hi) << 32) | lo : (uint64_t(pair[1]) << 32) | pair[0];
        unsigned meta = q == 3 ? weight_load<Policy, unsigned>(w.prefix, block * 4)
                               : weight_load<Policy, unsigned>(w.planes, (3 * block + q) * 4);
        return {sm, meta};
    }
}
// Each complete quad holds planes 0..2 and the exception prefix.
template <unsigned Lane> __device__ unsigned quad_word(unsigned word) {
    static_assert(Lane < 4);
    return __builtin_amdgcn_update_dpp(0, word, 0x55 * Lane, 15, 15, true);
}
template <bool Shuffle = false>
__device__ Eight weights8(hm_zip3 w, size_t i, ZipLoad v) {
    if constexpr (Shuffle) {
        ZipBlock p{__shfl(v.word, 0, 4), __shfl(v.word, 1, 4), __shfl(v.word, 2, 4),
                   __shfl(v.word, 3, 4)};
        return __builtin_bit_cast(Eight, unzip8(w, p, i, v.sm));
    }
    ZipBlock p{quad_word<0>(v.word), quad_word<1>(v.word), quad_word<2>(v.word), quad_word<3>(v.word)};
    return __builtin_bit_cast(Eight, unzip8(w, p, i, v.sm));
}

// Mode A uses the same four FMA chains as a materialized matrix. Rotate
// the sums so only one merged column needs to be live at a time.
template <class W, class Y>
__global__ void dense_scalar(const hm_bf16 *x, W w, Y *y, unsigned n, unsigned k,
                             const unsigned *ids, unsigned total, unsigned *err) {
    unsigned out = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (out >= n) return;
    unsigned row = indexed_row(ids, out, total);
    if (row == UINT32_MAX) return reject(err, HM_INVALID_ARGUMENT);
    float acc[4]{};
    for (size_t col = lane * 8; col < k;) {
        hm_bf16 v;
        if constexpr (std::is_same_v<W, hm_mode_a>)
            v = merged(w, row, col, k);
        else
            v = __builtin_nontemporal_load(w + size_t(row) * k + col);
        float next = fmaf(expand(v), expand(x[col]), acc[0]);
        acc[0] = acc[1];
        acc[1] = acc[2];
        acc[2] = acc[3];
        acc[3] = next;
        ++col;
        if (!(col % 8)) col += 31 * 8;
    }
    float sum = sum_wave((acc[0] + acc[1]) + (acc[2] + acc[3]));
    if (!lane) store(y, std::is_same_v<Y, float> ? HM_FP32 : HM_BF16, out, sum, err);
}

// The two projections share a launch. Separate waves give each column
// the same load pipeline and accumulator count as a single projection.
template <class W> struct SecondProjection {
    W weights;
    hm_bf16 *output;
};

template <unsigned M, class W, class Y, bool Cached = false, bool Exact = true,
          bench::Load Policy = bench::Load::nt>
__device__ __forceinline__ void dense_rows_body(const hm_bf16 *x, W w, Y *y, unsigned m,
                                                unsigned n, unsigned k, unsigned x_stride,
                                                unsigned w_stride, unsigned y_stride,
                                                auto columns, unsigned total, unsigned *err) {
    unsigned out = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    unsigned row;
    if constexpr (std::is_same_v<decltype(columns), SecondProjection<W>>) {
        if (out >= total) return;
        if (out >= n) {
            out -= n;
            w = columns.weights;
            y = columns.output;
            n = total - n;
            y_stride = n;
        }
        row = out;
    } else {
        if (out >= n) return;
        row = indexed_row(columns, out, total);
        if (row == UINT32_MAX) return reject(err, HM_INVALID_ARGUMENT);
    }
    if constexpr (Cached) k = cached_k;
    float acc[M][4]{};
    constexpr bool zip = std::is_same_v<W, hm_zip3>;
    constexpr bool shuffle_zip = zip && M == 16 && Policy == bench::Load::normal;
    // A raw single row has little arithmetic to hide a second load.
    // Larger HMZ3 batches already keep up to 64 FP32 accumulators live.
    constexpr bool pipeline = zip ? M <= 8 : M > 1;
    auto fetch = [&](unsigned group) {
        size_t i = size_t(row) * w_stride + group * 8;
        if constexpr (Cached)
            return load<Eight>(w + i);
        else if constexpr (zip)
            return fetch8<Policy>(w, i);
        else
            return weight_load<Policy, Eight>(w, i * sizeof(hm_bf16));
    };
    auto next = pipeline && lane < k / 8 ? fetch(lane) : decltype(fetch(lane)){};
    for (unsigned group = lane; group < k / 8; group += 32) {
        Eight v;
        if constexpr (pipeline) {
            auto current = next;
            if (group + 32 < k / 8) next = fetch(group + 32);
            if constexpr (zip)
                v = weights8(w, group * 8, current);
            else
                v = current;
        } else if constexpr (shuffle_zip) {
            size_t i = size_t(row) * w_stride + group * 8;
            v = weights8<true>(w, i, fetch8(w, i));
        } else if constexpr (zip)
            v = weights8(w, group * 8, fetch(group));
        else
            v = fetch(group);
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            if constexpr (!Exact) {
                if (r && !(r % 2)) __builtin_amdgcn_sched_barrier(0);
                if (r >= m) continue;
            }
            Eight a;
            auto *src = x + size_t(r) * x_stride + group * 8;
            if constexpr (M == 1 && std::is_same_v<W, hm_zip3>)
                __builtin_memcpy(&a, src, sizeof(a));
            else
                a = load<Eight>(src);
            dense_accumulate(acc[r], v, a);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        if constexpr (!Exact)
            if (r >= m) continue;
        float sum = dense_sum(acc[r]);
        if constexpr ((!zip && M > 8) || shuffle_zip) {
            // The long row loop schedules better with the shuffle tree.
            for (int mask = 16; mask; mask >>= 1)
                sum += __shfl_xor(sum, mask, 32);
        } else
            sum = sum_wave(sum);
        if (!lane)
            store(y, std::is_same_v<Y, float> ? HM_FP32 : HM_BF16, size_t(r) * y_stride + out, sum,
                  err);
    }
}

template <unsigned M, class W, class Y, bool Cached = false, bool Exact = true,
          bench::Load Policy = bench::Load::nt>
__global__ void dense_rows(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k,
                           auto columns, unsigned total, unsigned *err) {
    unsigned stride = Cached ? cached_k : k;
    dense_rows_body<M, W, Y, Cached, Exact, Policy>(x, w, y, m, n, k, stride, stride, n, columns,
                                                    total, err);
}

template <unsigned M, class Y, bool Cached = false, bench::Load Policy = bench::Load::nt>
__global__ void dense_rows_strided(const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m,
                                   unsigned n, unsigned k, unsigned x_stride, unsigned w_stride,
                                   unsigned y_stride, unsigned *err) {
    dense_rows_body<M, const hm_bf16 *, Y, Cached, true, Policy>(
        x, w, y, m, n, k, x_stride, w_stride, y_stride, static_cast<const unsigned *>(nullptr), n,
        err);
}

inline bool matrix(const hm_bf16 *w) { return aligned(w, 2); }
inline bool matrix(hm_zip3 w) {
    return w.sign_mantissa && aligned(w.planes, 4) && aligned(w.prefix, 4) && w.exponents &&
           w.first <= 249;
}

template <class W, class Run>
hm_status_t dispatch_dense(unsigned m, Run run) {
    if (m == 1) return run.template operator()<1>();
    // Keep the GEMV reduction tree, but remove the runtime row checks
    // and their scheduling fences from every raw K step.
    if (m <= 8) return dispatch_rows(m, run);
    if constexpr (std::is_pointer_v<W>) {
        switch (m) {
        case 9: return run.template operator()<9>();
        case 10: return run.template operator()<10>();
        case 11: return run.template operator()<11>();
        case 12: return run.template operator()<12>();
        case 13: return run.template operator()<13>();
        case 14: return run.template operator()<14>();
        case 15: return run.template operator()<15>();
        default: return run.template operator()<16>();
        }
    } else
        return m <= 12 ? run.template operator()<12>() : run.template operator()<16>();
}

template <bench::Load Policy, bool AllowCached = true, class W, class Y>
hm_status_t rows_with_load(hm_context c, const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n,
                           unsigned k, const unsigned *ids = nullptr, unsigned total = 0) {
    if (!valid(c) || !aligned(x, 2) || !aligned(y, alignof(Y)) || !matrix(w) || !n ||
        n > INT32_MAX / 32 || !k || k % 32)
        return HM_INVALID_ARGUMENT;
    if (!ids) total = n;
    unsigned grid = (n + 3) / 4;
    if constexpr (std::is_pointer_v<W>) {
        if (!aligned(x) || !aligned(w)) {
            dense_scalar<<<grid, 128, 0, stream(c)>>>(x, w, y, n, k, ids, total, c.device_error);
            return launched();
        }
        if (AllowCached && Policy == bench::Load::nt && m == 1 && k == cached_k) {
            dense_rows<1, W, Y, true><<<grid, 128, 0, stream(c)>>>(
                x, w, y, m, n, k, ids, total, c.device_error);
            return launched();
        }
    }
    // Keep the same vector loads and four FMA chains even when a narrow
    // M=1 output needs a full workgroup per column to spread across the CUs.
    unsigned waves = !ids && m == 1 && n <= 512 && k >= 2048 ? 1 : 4;
    auto run = [&]<unsigned M>() {
        constexpr bool exact = M <= 8 || std::is_pointer_v<W>;
        dense_rows<M, W, Y, false, exact, Policy><<<(n + waves - 1) / waves, 32 * waves, 0, stream(c)>>>(
            x, w, y, m, n, k, ids, total, c.device_error);
        return launched();
    };
    return dispatch_dense<W>(m, run);
}

template <class W, class Y>
hm_status_t launch_rows(hm_context c, const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n,
                        unsigned k, const unsigned *ids = nullptr, unsigned total = 0) {
    using enum bench::Load;
    if constexpr (std::is_same_v<W, hm_zip3>) {
        // The byte stream need not be aligned. Only aligned strips can
        // use the 64-bit streaming load. Keep reusable metadata cached.
        if (!aligned(w.sign_mantissa, 8) || (m == 16 && n <= 512 && k >= 4096))
            return rows_with_load<normal>(c, x, w, y, m, n, k, ids, total);
        if (m <= 8 || n < 2048 || k < 2048)
            return rows_with_load<sm_nt>(c, x, w, y, m, n, k, ids, total);
    } else if (m == 16 && n > 512 && n <= 2048 && k >= 4096 && uint64_t(n) * k <= UINT32_MAX / 2) {
        return rows_with_load<slc>(c, x, w, y, m, n, k, ids, total);
    }
    return rows_with_load<nt>(c, x, w, y, m, n, k, ids, total);
}

template <class W>
hm_status_t stream_dense(hm_context c, const hm_bf16 *x, W w, hm_bf16 *y, unsigned m,
                         unsigned n, unsigned k, bench::Load mode) {
    constexpr bool raw = std::is_pointer_v<W>;
    if (!m || m > 16 || !aligned(x) || uint64_t(n) * k > UINT32_MAX / (raw ? 2 : 1))
        return HM_INVALID_ARGUMENT;
    if constexpr (raw) {
        if (!aligned(w)) return HM_INVALID_ARGUMENT;
    } else {
        using enum bench::Load;
        if (!aligned(w.sign_mantissa, 8)) return HM_INVALID_ARGUMENT;
        if (mode == sm_nt) return rows_with_load<sm_nt>(c, x, w, y, m, n, k);
        if (mode == meta_nt) return rows_with_load<meta_nt>(c, x, w, y, m, n, k);
    }
    return bench::with_load(mode, [&]<bench::Load Policy>() {
        return rows_with_load<Policy, false>(c, x, w, y, m, n, k);
    });
}

// A wave owns a column of each matrix. Matching columns share the one
// activation load per strip. Excess columns touch only the larger matrix.
template <unsigned Rows, bench::Load Policy = bench::Load::normal>
__global__ void dense_pair(const hm_bf16 *x, hm_zip3 a, hm_zip3 b, hm_bf16 *ya, hm_bf16 *yb,
                           unsigned m, unsigned na, unsigned nb, unsigned k, unsigned *err) {
    unsigned col = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (col >= na && col >= nb) return;
    float first[Rows][4]{}, second[Rows][4]{};
    constexpr bool pipeline = Rows == 1;
    auto fetch = [&](hm_zip3 w, size_t j) { return fetch8<Policy>(w, size_t(col) * k + j); };
    ZipLoad next_a = pipeline && col < na && lane * 8 < k ? fetch(a, lane * 8) : ZipLoad{};
    ZipLoad next_b = pipeline && col < nb && lane * 8 < k ? fetch(b, lane * 8) : ZipLoad{};
    for (size_t j = lane * 8; j < k; j += 256) {
        Eight wa{}, wb{};
        if constexpr (pipeline) {
            ZipLoad cur_a = next_a, cur_b = next_b;
            if (j + 256 < k) {
                if (col < na) next_a = fetch(a, j + 256);
                if (col < nb) next_b = fetch(b, j + 256);
            }
            if (col < na) wa = weights8(a, j, cur_a);
            if (col < nb) wb = weights8(b, j, cur_b);
        } else {
            if (col < na) wa = weights8(a, j, fetch(a, j));
            if (col < nb) wb = weights8(b, j, fetch(b, j));
        }
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            if (r >= m) continue;
            auto input = load<Eight>(x + size_t(r) * k + j);
            if (col < na) dense_accumulate(first[r], wa, input);
            if (col < nb) dense_accumulate(second[r], wb, input);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < Rows; ++r) {
        if (r >= m) continue;
        auto write = [&](hm_bf16 *out, unsigned n, const float (&acc)[4]) {
            if (col >= n) return;
            float sum = sum_wave(dense_sum(acc));
            if (!lane) store(out, HM_BF16, size_t(r) * n + col, sum, err);
        };
        write(ya, na, first[r]);
        write(yb, nb, second[r]);
    }
}

template <class W>
hm_status_t launch_pair(hm_context c, const hm_bf16 *x, W a, W b, hm_bf16 *ya, hm_bf16 *yb,
                        unsigned m, unsigned na, unsigned nb, unsigned k) {
    if (!valid(c) || !aligned(x) || !matrix(a) || !matrix(b) || !aligned(ya, 2) ||
        !aligned(yb, 2) || !m || m > 16 || !na || !nb || na > INT32_MAX / 32 ||
        nb > INT32_MAX / 32 || !k || k % 32 ||
        overlaps(ya, size_t(m) * na * 2, yb, size_t(m) * nb * 2))
        return HM_INVALID_ARGUMENT;
    bool sm_aligned = false;
    if constexpr (std::is_pointer_v<W>) {
        if (!aligned(a) || !aligned(b)) return HM_INVALID_ARGUMENT;
    } else {
        sm_aligned = aligned(a.sign_mantissa, 8) && aligned(b.sign_mantissa, 8);
    }
    auto run = [&]<unsigned Rows>() {
        using enum bench::Load;
        if constexpr (std::is_same_v<W, hm_zip3> && Rows == 1) {
            unsigned grid = ((na > nb ? na : nb) + 3) / 4;
            if (sm_aligned)
                dense_pair<Rows, sm_nt>
                    <<<grid, 128, 0, stream(c)>>>(x, a, b, ya, yb, m, na, nb, k, c.device_error);
            else
                dense_pair<Rows, normal>
                    <<<grid, 128, 0, stream(c)>>>(x, a, b, ya, yb, m, na, nb, k, c.device_error);
        } else if constexpr (std::is_same_v<W, hm_zip3> && Rows > 8) {
            unsigned grid = ((na > nb ? na : nb) + 3) / 4;
            dense_pair<Rows><<<grid, 128, 0, stream(c)>>>(x, a, b, ya, yb, m, na, nb, k, c.device_error);
        } else {
            auto independent = [&]<bench::Load Policy>() {
                dense_rows<Rows, W, hm_bf16, false, true, Policy>
                    <<<(na + nb + 3) / 4, 128, 0, stream(c)>>>(
                        x, a, ya, m, na, k, SecondProjection<W>{b, yb}, na + nb, c.device_error);
            };
            if constexpr (std::is_pointer_v<W>)
                independent.template operator()<nt>();
            else if (sm_aligned)
                independent.template operator()<sm_nt>();
            else
                independent.template operator()<normal>();
        }
        return launched();
    };
    return dispatch_dense<W>(m, run);
}

using Fragment = BfFragment;
using Acc = float __attribute__((ext_vector_type(8)));

// One wave owns 16 output columns. Narrow matrices expose more waves
// by splitting on M, while wide ones reuse each weight for two row tiles.
template <unsigned Rows, class Y>
__device__ __forceinline__ void dense_tile_body(const hm_bf16 *x, const hm_bf16 *w, Y *y,
                                                unsigned m, unsigned n, unsigned k,
                                                unsigned x_stride, unsigned w_stride,
                                                unsigned y_stride, unsigned *err) {
    unsigned lane = threadIdx.x % 16, half = threadIdx.x / 16;
    unsigned row = blockIdx.y * Rows, col = blockIdx.x * 16 + lane;
    Acc acc[Rows / 16]{};
    auto read = [&](const hm_bf16 *p, unsigned i, size_t z, unsigned stride) {
        Fragment v;
        __builtin_memcpy(&v, __builtin_assume_aligned(p + size_t(i) * stride + z, 16), sizeof(v));
        return v;
    };
    for (size_t z = 0; z < k; z += 32) {
#pragma unroll
        for (unsigned h = 0; h < 32; h += 16) {
            if (z + h >= k) break;
            Fragment b = read(w, min(col, n - 1), z + h, w_stride);
#pragma unroll
            for (unsigned i = 0; i < Rows / 16; ++i) {
                unsigned r = row + 16 * i + lane;
                Fragment a = read(x, min(r, m - 1), z + h, x_stride);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[i]);
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < Rows / 16; ++i)
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            unsigned r = row + 16 * i + 2 * j + half;
            if (r < m && col < n)
                store(y, std::is_same_v<Y, float> ? HM_FP32 : HM_BF16, size_t(r) * y_stride + col,
                      acc[i][j], err);
        }
}

template <unsigned Rows, class Y>
__global__ void dense_tile(const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m, unsigned n,
                           unsigned k, unsigned *err) {
    dense_tile_body<Rows>(x, w, y, m, n, k, k, k, n, err);
}

template <unsigned Rows, class Y>
__global__ void dense_tile_strided(const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m,
                                   unsigned n, unsigned k, unsigned x_stride, unsigned w_stride,
                                   unsigned y_stride, unsigned *err) {
    dense_tile_body<Rows>(x, w, y, m, n, k, x_stride, w_stride, y_stride, err);
}

// Long rows use two K64 panels. Each half-wave fetches 256 contiguous
// BF16 bytes, then each group of four lanes expands a single zip3 block.
template <unsigned Rows, unsigned Cols, bool Full, bool Wide, bool Persistent, class Y, class W>
__device__ __forceinline__ void prefill_tile(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n,
                                              unsigned k, uint32_t *err, TilePosition tile,
                                              unsigned x_stride, unsigned w_stride,
                                              unsigned y_stride) {
    constexpr unsigned groups = Cols / 32, height = Wide ? 16 : 32;
    constexpr unsigned lanes = Persistent ? 8 : Wide ? 16 : 4;
    constexpr unsigned stride = (Wide || Persistent) ? Rows / 4 : Rows / 2;
    constexpr unsigned depth = (Wide || Persistent) ? 2 : 1, step = lanes * 8;
    constexpr bool zip = std::is_same_v<W, hm_zip3>;
    using Weight = std::conditional_t<zip, ZipLoad, Eight>;
    using Strip = typename BfTile<Rows + Cols>::Strip;
    __shared__ Strip panels[Persistent ? 1 : 2][depth * 4][Rows + Cols];
    unsigned t = threadIdx.x, l = t % 16, half = t / 16 % 2, wave = t / 32;
    unsigned row = tile.row * Rows, col = tile.col * Cols;
    unsigned ar = wave / 2 * height, bc = wave % 2 * (Cols / 2) + l;
    Acc acc[height / 16][groups]{};
    unsigned strip = t % lanes, first = t / lanes;
    // For the raw K32 panel, stage both operands in one strip-major array.
    constexpr bool combined = !Wide && !zip && !Persistent;
    constexpr unsigned strips = (combined ? Rows + Cols : Rows) / stride;
    Eight next_x[strips];
    Weight next_w[Cols / stride];
    auto fetch = [&](size_t z) {
        if constexpr (combined) {
#pragma unroll
            for (unsigned j = 0; j < strips; ++j) {
                unsigned index = first + j * stride;
                bool activation = index < Rows;
                unsigned source = activation ? row + index : col + index - Rows;
                size_t offset = z + 8 * strip;
                if (!Full && (source >= (activation ? m : n) || offset >= k)) {
                    next_x[j] = {};
                    continue;
                }
                size_t i = size_t(source) * (activation ? x_stride : w_stride) + offset;
                next_x[j] = load<Eight>((activation ? x : w) + i);
            }
            return;
        }
        size_t offset = z + strip * 8;
#pragma unroll
        for (unsigned j = 0; j < Rows / stride; ++j) {
            unsigned r = row + first + j * stride;
            next_x[j] = Full || (r < m && offset < k)
                            ? load<Eight>(x + size_t(r) * x_stride + offset)
                            : Eight{};
        }
#pragma unroll
        for (unsigned j = 0; j < Cols / stride; ++j) {
            unsigned c = col + first + j * stride;
            size_t i = size_t(c) * w_stride + offset;
            if (!Full && (c >= n || offset >= k))
                next_w[j] = {};
            else if constexpr (zip)
                next_w[j] = fetch8(w, i);
            else
                next_w[j] = load<Eight>(w + i);
        }
    };
    auto index = [](unsigned r, unsigned s) {
        return (Wide || Persistent) ? prefill_row(r, s) : strip_row(r, s);
    };
    auto stage = [&](unsigned slot) {
        unsigned s = strip % (depth * 4);
#pragma unroll
        for (unsigned j = 0; j < strips; ++j)
            panels[slot][s][index(first + j * stride, s)] = next_x[j];
        if constexpr (combined) return;
#pragma unroll
        for (unsigned j = 0; j < Cols / stride; ++j) {
            Eight v;
            if constexpr (zip)
                v = weights8<Wide && Rows == 64 && Full>(w, strip * 8, next_w[j]);
            else
                v = next_w[j];
            panels[slot][s][Rows + index(first + j * stride, s)] = v;
            if constexpr (zip) __builtin_amdgcn_sched_barrier(0);
        }
    };
    auto compute = [&](unsigned slot, size_t z) {
#pragma unroll
        for (unsigned h = 0; h < 2 * depth; ++h) {
            if (!Full && z + h * 16 >= k) break;
            auto get = [&](unsigned r) {
                using Pair = typename BfTile<Rows + Cols>::Halves;
                unsigned s = 2 * h;
                Pair v{panels[slot][s][index(r, s)], panels[slot][s + 1][index(r, s + 1)]};
                return __builtin_bit_cast(Fragment, v);
            };
            Fragment a[height / 16];
#pragma unroll
            for (unsigned i = 0; i < height / 16; ++i) a[i] = get(ar + l + 16 * i);
#pragma unroll
            for (unsigned j = 0; j < groups; j++) {
                Fragment b = get(Rows + bc + 16 * j);
#pragma unroll
                for (unsigned i = 0; i < height / 16; i++)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b, acc[i][j]);
                if constexpr (Persistent && groups == 4) {
                    // Keep at most two B fragments live across the next pair.
                    if (j == 1) asm volatile("" : "+v"(acc[0][j]), "+v"(acc[1][j]) : : "memory");
                }
            }
            // Consume each K16 result before reading the next fragments.
            // Otherwise LLVM sinks WMMA past the barrier and retains all 32 LDS reads.
            if constexpr (Wide || zip || Persistent) {
#pragma unroll
                for (unsigned i = 0; i < height / 16; i++)
#pragma unroll
                    for (unsigned j = 0; j < groups; j++)
                        asm volatile("" : "+v"(acc[i][j]) : : "memory");
            }
        }
    };
    fetch(0);
    for (size_t z = 0; z < k; z += step) {
        if constexpr (Persistent) {
            // Current BK64 in LDS, next BK64 in registers. Fence both
            // publication and reuse because all eight waves share a panel.
            if (z) sync_lds();
            stage(0);
            sync_lds();
            if (z + step < k) fetch(z + step);
            compute(0, z);
        } else if constexpr (Wide) {
            // The barrier after each write also protects the opposite
            // panel from being overwritten while another wave reads it.
            if (strip < 8) stage(0);
            sync_lds();
            if (strip >= 8) stage(1);
            compute(0, z);
            sync_lds();
            if (z + step < k) fetch(z + step);
            compute(1, z + 64);
        } else {
            unsigned slot = z / 32 % 2;
            stage(slot);
            sync_lds();
            // Preserve each panel's original prefetch schedule on gfx11.
            if (combined ? k - z > step : z + step < k) fetch(z + step);
            compute(slot, z);
        }
    }
    bool invalid = false;
#pragma unroll
    for (unsigned i = 0; i < height / 16; i++)
#pragma unroll
        for (unsigned j = 0; j < groups; j++)
#pragma unroll
            for (int d = 0; d < 8; d++) {
                unsigned r = row + ar + 16 * i + 2 * d + half, c = col + bc + 16 * j;
                if (Full || (r < m && c < n)) {
                    float v = acc[i][j][d];
                    if constexpr (std::is_same_v<Y, hm_bf16>) {
                        hm_bf16 b = bf16(v);
                        invalid |= (b & 0x7f80) == 0x7f80;
                        y[size_t(r) * y_stride + c] = b;
                    } else {
                        invalid |= !isfinite(v);
                        y[size_t(r) * y_stride + c] = v;
                    }
                }
            }
    if (invalid) reject(err);
}

template <unsigned Rows, unsigned Cols, bool Full, bool Wide, class Y, class W>
__global__ __launch_bounds__(Wide ? Rows * 4 : Rows * 2)
void prefill(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k, uint32_t *err) {
    auto tile = swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, Wide);
    prefill_tile<Rows, Cols, Full, Wide, false>(x, w, y, m, n, k, err, tile, k, k, n);
}

template <unsigned Rows, unsigned Cols, bool Full, bool Wide, class Y>
__global__ __launch_bounds__(Wide ? Rows * 4 : Rows * 2)
void prefill_strided(const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m, unsigned n, unsigned k,
                     unsigned x_stride, unsigned w_stride, unsigned y_stride, uint32_t *err) {
    auto tile = swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, Wide);
    prefill_tile<Rows, Cols, Full, Wide, false>(x, w, y, m, n, k, err, tile, x_stride, w_stride,
                                                y_stride);
}

template <unsigned Cols, bool Full, class Y, class W>
__global__ __launch_bounds__(256, 8)
void persistent_prefill(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k,
                        unsigned *err) {
    unsigned nx = (n + Cols - 1) / Cols, ny = (m + 127) / 128, count = nx * ny;
    for (unsigned task = blockIdx.x;; task += gridDim.x) {
        auto tile = persistent_tile(task, nx, ny);
        prefill_tile<128, Cols, Full, false, true>(x, w, y, m, n, k, err, tile, k, k, n);
        if (count - task <= gridDim.x) break;
        sync_lds();
    }
}

template <unsigned Cols, bool Full, class Y>
__global__ __launch_bounds__(256, 8)
void persistent_prefill_strided(const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m, unsigned n,
                                unsigned k, unsigned x_stride, unsigned w_stride, unsigned y_stride,
                                unsigned *err) {
    unsigned nx = (n + Cols - 1) / Cols, ny = (m + 127) / 128, count = nx * ny;
    for (unsigned task = blockIdx.x;; task += gridDim.x) {
        auto tile = persistent_tile(task, nx, ny);
        prefill_tile<128, Cols, Full, false, true>(x, w, y, m, n, k, err, tile, x_stride, w_stride,
                                                   y_stride);
        if (count - task <= gridDim.x) break;
        sync_lds();
    }
}

template <class Y>
bool valid_bf16_strides(const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m, unsigned n,
                        unsigned k, unsigned x_stride, unsigned w_stride, unsigned y_stride) {
    if (x_stride < k || (x_stride % 8) || w_stride < k || (w_stride % 8) || y_stride < n)
        return false;
    if (size_t(m) > PTRDIFF_MAX / sizeof(hm_bf16) / x_stride ||
        size_t(n) > PTRDIFF_MAX / sizeof(hm_bf16) / w_stride ||
        size_t(m) > PTRDIFF_MAX / sizeof(Y) / y_stride)
        return false;
    size_t x_bytes = size_t(m) * x_stride * sizeof(hm_bf16);
    size_t w_bytes = size_t(n) * w_stride * sizeof(hm_bf16);
    size_t y_bytes = size_t(m) * y_stride * sizeof(Y);
    return !overlaps(y, y_bytes, x, x_bytes) && !overlaps(y, y_bytes, w, w_bytes);
}

template <class Y>
hm_status_t launch_rows_strided(hm_context c, const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m,
                                unsigned n, unsigned k, unsigned x_stride, unsigned w_stride,
                                unsigned y_stride) {
    if (!valid(c) || !aligned(x) || !aligned(w) || !aligned(y, alignof(Y)) || !m || m > 16 || !n ||
        n > INT32_MAX / 32 || !k || k % 32 ||
        !valid_bf16_strides(x, w, y, m, n, k, x_stride, w_stride, y_stride))
        return HM_INVALID_ARGUMENT;
    if (m == 16 && n > 512 && n <= 2048 && k >= 4096 && uint64_t(n) * w_stride <= UINT32_MAX / 2) {
        dense_rows_strided<16, Y, false, bench::Load::slc><<<(n + 3) / 4, 128, 0, stream(c)>>>(
            x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
        return launched();
    }
    if (m == 1 && k == cached_k) {
        dense_rows_strided<1, Y, true, bench::Load::nt><<<(n + 3) / 4, 128, 0, stream(c)>>>(
            x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
        return launched();
    }
    unsigned waves = m == 1 && n <= 512 && k >= 2048 ? 1 : 4;
    auto run = [&]<unsigned M>() {
        dense_rows_strided<M, Y, false, bench::Load::nt>
            <<<(n + waves - 1) / waves, 32 * waves, 0, stream(c)>>>(
                x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
        return launched();
    };
    return dispatch_dense<const hm_bf16 *>(m, run);
}

template <class Y>
hm_status_t launch_prefill_strided(hm_context c, const hm_bf16 *x, const hm_bf16 *w, Y *y,
                                   unsigned m, unsigned n, unsigned k, unsigned x_stride,
                                   unsigned w_stride, unsigned y_stride) {
    if (!valid(c) || !aligned(x) || !aligned(w) || !aligned(y, alignof(Y)) || !m ||
        m > 65535 * 64 || !n || n > INT32_MAX || !k || k % 16 ||
        !valid_bf16_strides(x, w, y, m, n, k, x_stride, w_stride, y_stride))
        return HM_INVALID_ARGUMENT;
    if (m <= 16 && n <= INT32_MAX / 32 && !(k % 32))
        return launch_rows_strided(c, x, w, y, m, n, k, x_stride, w_stride, y_stride);
    if (unsigned cols = hm::persistent_cols(m, n, k, HM_TARGET_WGPS)) {
        auto run = [&]<unsigned Cols>() {
            constexpr unsigned limit = (Cols == 128 ? 4 : 5) * HM_TARGET_WGPS;
            unsigned count = ((n + Cols - 1) / Cols) * ((m + 127) / 128);
            unsigned grid = count < limit ? count : limit;
            if (!(m % 128 || n % Cols || k % 64))
                persistent_prefill_strided<Cols, true><<<grid, 256, 0, stream(c)>>>(
                    x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
            else
                persistent_prefill_strided<Cols, false><<<grid, 256, 0, stream(c)>>>(
                    x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
            return launched();
        };
        return cols == 128 ? run.template operator()<128>() : run.template operator()<64>();
    }
    if (m >= 28 && m <= 48 && n <= 2048 && k >= 4096) {
        dim3 grid((n + 15) / 16, (m + 15) / 16);
        dense_tile_strided<16><<<grid, 32, 0, stream(c)>>>(
            x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
        return launched();
    }
    auto run = [&]<unsigned Rows, unsigned Cols, bool Wide>() {
        dim3 grid((n + Cols - 1) / Cols, (m + Rows - 1) / Rows);
        constexpr unsigned threads = Wide ? Rows * 4 : Rows * 2;
        if (!(m % Rows || n % Cols || k % (Wide ? 128 : 32)))
            prefill_strided<Rows, Cols, true, Wide><<<grid, threads, 0, stream(c)>>>(
                x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
        else
            prefill_strided<Rows, Cols, false, Wide><<<grid, threads, 0, stream(c)>>>(
                x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
    };
    bool wide = hm::wide_prefill(false, m, n, k);
    if (!wide && !(m % 128 || n % 128 || k % 32)) {
        dim3 grid(n / 128, m / 128);
        prefill_strided<128, 128, true, false><<<grid, 256, 0, stream(c)>>>(
            x, w, y, m, n, k, x_stride, w_stride, y_stride, c.device_error);
        return launched();
    }
    if (wide) {
        if (m <= 64)
            run.template operator()<64, 64, true>();
        else
            run.template operator()<128, 64, true>();
    } else
        run.template operator()<64, 64, false>();
    return launched();
}
} // namespace
hm_status_t hm_bf16_gemv(hm_context c, const hm_bf16 *x, const hm_bf16 *w, float *y, unsigned n,
                         unsigned k) {
    return launch_rows(c, x, w, y, 1, n, k);
}
hm_status_t hm_bf16_gemv_bf16(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                              unsigned n, unsigned k) {
    return launch_rows(c, x, w, y, 1, n, k);
}
hm_status_t hm_zip3_gemv(hm_context c, const hm_bf16 *x, hm_zip3 w, float *y, unsigned n,
                         unsigned k) {
    return launch_rows(c, x, w, y, 1, n, k);
}
hm_status_t hm_zip3_gemv_bf16(hm_context c, const hm_bf16 *x, hm_zip3 w, hm_bf16 *y, unsigned n,
                              unsigned k) {
    return launch_rows(c, x, w, y, 1, n, k);
}
hm_status_t hm_bf16_gemv_indexed(hm_context c, const hm_bf16 *x, const hm_bf16 *w,
                                 const unsigned *ids, float *y, unsigned count, unsigned n,
                                 unsigned k) {
    if (!hm::aligned(ids, 4) || !n || n > INT32_MAX) return HM_INVALID_ARGUMENT;
    return launch_rows(c, x, w, y, 1, count, k, ids, n);
}
hm_status_t hm_zip3_gemv_indexed(hm_context c, const hm_bf16 *x, hm_zip3 w, const unsigned *ids,
                                 float *y, unsigned count, unsigned n, unsigned k) {
    if (!hm::aligned(ids, 4) || !n || n > INT32_MAX) return HM_INVALID_ARGUMENT;
    return launch_rows(c, x, w, y, 1, count, k, ids, n);
}
hm_status_t hm_mode_a_gemv(hm_context c, const hm_bf16 *x, hm_mode_a w, float *y, unsigned n,
                           unsigned k) {
    if (!hm::valid_mode(w, n, k))
        return HM_INVALID_ARGUMENT;
    if (!w.base.data || !w.base.scales || !hm::aligned(w.a, 4) || !hm::aligned(w.b, 4) ||
        (w.pages &&
         (!hm::aligned(w.pages, 4) || !hm::aligned(w.exceptions, 4) || !hm::aligned(w.values, 2))))
        return HM_INVALID_ARGUMENT;
    if (!hm::valid(c) || !hm::aligned(x, 2) || !hm::aligned(y, 4) || !n || n > INT32_MAX / 32 ||
        !k || k % 32)
        return HM_INVALID_ARGUMENT;
    dense_scalar<<<(n + 3) / 4, 128, 0, hm::stream(c)>>>(x, w, y, n, k, nullptr, n, c.device_error);
    return hm::launched();
}
template <class W, class Y>
static hm_status_t launch_prefill(hm_context c, const hm_bf16 *x, W w, Y *y,
                                  unsigned m, unsigned n, unsigned k, bool persistent = true) {
    if (!hm::valid(c) || !hm::aligned(x) || !matrix(w) || !hm::aligned(y, alignof(Y)) || !m ||
        m > 65535 * 64 || !n || n > INT32_MAX || !k || k % 16)
        return HM_INVALID_ARGUMENT;
    if constexpr (std::is_pointer_v<W>) {
        if (!hm::aligned(w)) return HM_INVALID_ARGUMENT;
    } else if (k % 32)
        return HM_INVALID_ARGUMENT;
    if (m <= 16 && n <= INT32_MAX / 32 && !(k % 32)) return launch_rows(c, x, w, y, m, n, k);
    if constexpr (std::is_pointer_v<W>) {
        // Persistent tiles use the K32 non-wide schedule, which beats non-persistent
        // raw BF16 by 23-27% but drops HMZ3's cooperative Wide=true unpack at M=2048.
        if (unsigned cols = persistent ? hm::persistent_cols(m, n, k, HM_TARGET_WGPS) : 0) {
            auto run = [&]<unsigned Cols>() {
                constexpr unsigned limit = (Cols == 128 ? 4 : 5) * HM_TARGET_WGPS;
                unsigned count = ((n + Cols - 1) / Cols) * ((m + 127) / 128);
                unsigned grid = count < limit ? count : limit;
                if (!(m % 128 || n % Cols || k % 64))
                    persistent_prefill<Cols, true><<<grid, 256, 0, hm::stream(c)>>>(
                        x, w, y, m, n, k, c.device_error);
                else
                    persistent_prefill<Cols, false><<<grid, 256, 0, hm::stream(c)>>>(
                        x, w, y, m, n, k, c.device_error);
                return hm::launched();
            };
            return cols == 128 ? run.template operator()<128>() : run.template operator()<64>();
        }
    }
    if constexpr (std::is_pointer_v<W>) {
        if (m >= 28 && m <= 48 && n <= 2048 && k >= 4096) {
            dim3 grid((n + 15) / 16, (m + 15) / 16);
            dense_tile<16><<<grid, 32, 0, hm::stream(c)>>>(x, w, y, m, n, k, c.device_error);
            return hm::launched();
        }
    }
    auto run = [&]<unsigned Rows, unsigned Cols, bool Wide>() {
        dim3 grid((n + Cols - 1) / Cols, (m + Rows - 1) / Rows);
        constexpr unsigned threads = Wide ? Rows * 4 : Rows * 2;
        if (!(m % Rows || n % Cols || k % (Wide ? 128 : 32)))
            prefill<Rows, Cols, true, Wide><<<grid, threads, 0, hm::stream(c)>>>(
                x, w, y, m, n, k, c.device_error);
        else
            prefill<Rows, Cols, false, Wide><<<grid, threads, 0, hm::stream(c)>>>(
                x, w, y, m, n, k, c.device_error);
    };
    bool wide = hm::wide_prefill(!std::is_pointer_v<W>, m, n, k);
    if constexpr (std::is_pointer_v<W>) {
        if (!wide && !(m % 128 || n % 128 || k % 32)) {
            dim3 grid(n / 128, m / 128);
            prefill<128, 128, true, false><<<grid, 256, 0, hm::stream(c)>>>(
                x, w, y, m, n, k, c.device_error);
            return hm::launched();
        }
    }
    if (wide) {
        if (m <= 64)
            run.template operator()<64, 64, true>();
        else
            run.template operator()<128, 64, true>();
    } else
        run.template operator()<64, 64, false>();
    return hm::launched();
}
hm_status_t hm::bench::fixed_prefill(hm_context c, const hm_bf16 *x, const hm_bf16 *w, float *y,
                                     unsigned m, unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k, false);
}

hm_status_t hm_bf16_gemm(hm_context c, const hm_bf16 *x, const hm_bf16 *w, float *y, unsigned m,
                         unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k);
}
hm_status_t hm_bf16_gemm_bf16(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                              unsigned m, unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k);
}
uint32_t hm_odd_stride_128b(uint32_t cols, uint32_t elem_bytes) {
    return hm::odd_stride_128b(cols, elem_bytes);
}
hm_status_t hm_bf16_gemv_strided(hm_context c, const hm_bf16 *x, const hm_bf16 *w, float *y,
                                 unsigned n, unsigned k, unsigned w_stride) {
    return launch_rows_strided(c, x, w, y, 1, n, k, k, w_stride, n);
}
hm_status_t hm_bf16_gemv_bf16_strided(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                      unsigned n, unsigned k, unsigned w_stride) {
    return launch_rows_strided(c, x, w, y, 1, n, k, k, w_stride, n);
}
hm_status_t hm_bf16_gemm_strided(hm_context c, const hm_bf16 *x, const hm_bf16 *w, float *y,
                                 unsigned m, unsigned n, unsigned k, unsigned x_stride,
                                 unsigned w_stride, unsigned y_stride) {
    return launch_prefill_strided(c, x, w, y, m, n, k, x_stride, w_stride, y_stride);
}
hm_status_t hm_bf16_gemm_bf16_strided(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                      unsigned m, unsigned n, unsigned k, unsigned x_stride,
                                      unsigned w_stride, unsigned y_stride) {
    return launch_prefill_strided(c, x, w, y, m, n, k, x_stride, w_stride, y_stride);
}
hm_status_t hm_zip3_gemm(hm_context c, const hm_bf16 *x, hm_zip3 w, float *y, unsigned m,
                         unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k);
}
hm_status_t hm_zip3_gemm_bf16(hm_context c, const hm_bf16 *x, hm_zip3 w, hm_bf16 *y, unsigned m,
                              unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k);
}

hm_status_t hm_bf16_gemm_pair_bf16(hm_context c, const hm_bf16 *x, const hm_bf16 *a,
                                   const hm_bf16 *b, hm_bf16 *ya, hm_bf16 *yb, unsigned m,
                                   unsigned na, unsigned nb, unsigned k) {
    return launch_pair(c, x, a, b, ya, yb, m, na, nb, k);
}
hm_status_t hm_zip3_gemm_pair_bf16(hm_context c, const hm_bf16 *x, hm_zip3 a, hm_zip3 b,
                                   hm_bf16 *ya, hm_bf16 *yb, unsigned m, unsigned na,
                                   unsigned nb, unsigned k) {
    return launch_pair(c, x, a, b, ya, yb, m, na, nb, k);
}
hm_status_t hm::bench::dense(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                             unsigned m, unsigned n, unsigned k, Load mode) {
    return stream_dense(c, x, w, y, m, n, k, mode);
}
hm_status_t hm::bench::dense(hm_context c, const hm_bf16 *x, hm_zip3 w, hm_bf16 *y,
                             unsigned m, unsigned n, unsigned k, Load mode) {
    return stream_dense(c, x, w, y, m, n, k, mode);
}
