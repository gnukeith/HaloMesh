#include "common.hpp"
#include "packed.hpp"
#include <type_traits>

namespace {
using namespace hm;
using Eight = hm_bf16 __attribute__((ext_vector_type(8)));
constexpr unsigned cached_k = 32 * 8;

// Four lanes cooperate on each 32-weight block. Each loads one metadata
// word and eight sign/mantissa bytes, including at the end of a short row.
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
template <bool Shuffle = false>
__device__ Eight weights8(hm_zip3 w, size_t i, ZipLoad v) {
    if constexpr (Shuffle) {
        ZipBlock p{__shfl(v.word, 0, 4), __shfl(v.word, 1, 4), __shfl(v.word, 2, 4),
                   __shfl(v.word, 3, 4)};
        return __builtin_bit_cast(Eight, unzip8(w, p, i, v.sm));
    }
    return __builtin_bit_cast(Eight, unzip8(w, zip_quad_block(v.word), i, v.sm));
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

struct ZipCur {
    unsigned a, b, c;
    uint64_t sm, esc;
};

template <unsigned M, class W, class Y, bool Cached = false, bool Exact = true,
          bench::Load Policy = bench::Load::nt>
__launch_bounds__(128, 8)
__global__ void dense_rows(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k,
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
    constexpr bool shuffle_zip = false;
    constexpr bool pipeline = zip ? M <= 16 : M > 1;
    // Escape-prefetch hides the dependent escape load 1 iteration ahead while
    // keeping VGPRs <= 96 for full 16 waves/SIMD (M<=5 for SecondProjection, M<=6 otherwise).
    constexpr bool escape_pipe =
        zip && (std::is_same_v<decltype(columns), SecondProjection<W>> ? M <= 5 : M <= 6);
    const unsigned groups = k / 8;
    const unsigned q = threadIdx.x & 3u;
    // Break 2048B LPDDR5X DRAM channel camping across waves without extra memory.
    const unsigned shift = (!Cached && k >= 2048 && !(k % 1024)) ? ((row * 8u) % groups) : 0u;
    auto gidx = [&](unsigned step) {
        unsigned g = step + shift;
        return g >= groups ? g - groups : g;
    };
    ZipRow zr{};
    if constexpr (zip) zr = zip_row(w, row, k, q);
    auto fetch = [&](unsigned group) {
        if constexpr (Cached)
            return load<Eight>(w + size_t(row) * k + group * 8);
        else if constexpr (zip) {
            if constexpr (Policy != bench::Load::slc && Policy != bench::Load::slc_dlc)
                return fetch8_row<Policy>(zr, group);
            else
                return fetch8<Policy>(w, size_t(row) * k + group * 8);
        } else
            return weight_load<Policy, Eight>(w, (size_t(row) * k + group * 8) * sizeof(hm_bf16));
    };
    auto accum_rows = [&](unsigned group, const Eight &v) {
        float wf[8];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) wf[j] = expand(v[j]);
#pragma unroll
        for (unsigned r = 0; r < M; r++) {
            if constexpr (!Exact) {
                if (r && !(r % 2)) __builtin_amdgcn_sched_barrier(0);
                if (r >= m) continue;
            }
            Eight a;
            auto *src = x + size_t(r) * k + group * 8;
            if constexpr (M == 1 && std::is_same_v<W, hm_zip3>)
                __builtin_memcpy(&a, src, sizeof(a));
            else
                a = load<Eight>(src);
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                acc[r][j % 4] = fmaf(wf[j], expand(a[j]), acc[r][j % 4]);
        }
    };
    if constexpr (escape_pipe) {
        const unsigned offset = q * 8;
        ZipLoad s0 = lane < groups ? fetch(gidx(lane)) : ZipLoad{};
        ZipLoad next = lane + 32 < groups ? fetch(gidx(lane + 32)) : ZipLoad{};
        ZipCur cur{};
        if (lane < groups) {
            ZipBlock p0 = zip_quad_block(s0.word);
            unsigned h0 = 0;
            cur = {p0.a, p0.b, p0.c, s0.sm, load_escapes(w, p0, offset, h0)};
        }
        for (unsigned step = lane; step < groups; step += 32) {
            const unsigned group = gidx(step);
            Eight v = __builtin_bit_cast(
                Eight, unzip8_core(w, cur.a, cur.b, cur.c, offset, cur.sm, cur.esc));
            ZipBlock pn{};
            uint64_t en = 0;
            ZipLoad next2{};
            if (step + 32 < groups) {
                pn = zip_quad_block(next.word);
                unsigned hn = 0;
                en = load_escapes(w, pn, offset, hn);
                if (step + 64 < groups) next2 = fetch(gidx(step + 64));
            }
            accum_rows(group, v);
            cur = {pn.a, pn.b, pn.c, next.sm, en};
            next = next2;
        }
    } else {
        auto next = pipeline && lane < groups ? fetch(gidx(lane)) : decltype(fetch(lane)){};
        for (unsigned step = lane; step < groups; step += 32) {
            const unsigned group = gidx(step);
            Eight v;
            if constexpr (pipeline) {
                auto current = next;
                if (step + 32 < groups) next = fetch(gidx(step + 32));
                if constexpr (zip)
                    v = weights8(w, group * 8, current);
                else
                    v = current;
            } else if constexpr (shuffle_zip) {
                size_t i = size_t(row) * k + group * 8;
                v = weights8<true>(w, i, fetch8(w, i));
            } else if constexpr (zip)
                v = weights8(w, group * 8, fetch(group));
            else
                v = fetch(group);
            accum_rows(group, v);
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
            store(y, std::is_same_v<Y, float> ? HM_FP32 : HM_BF16, size_t(r) * n + out, sum, err);
    }
}

inline bool matrix(const hm_bf16 *w) { return aligned(w, 2); }
inline bool matrix(hm_zip3 w) {
    return w.sign_mantissa && aligned(w.planes, 4) && aligned(w.prefix, 4) && w.exponents &&
           w.first <= 249;
}

template <class W, class Run>
hm_status_t dispatch_dense(unsigned m, Run run) {
    if (m == 1) return run.template operator()<1>();
    // Keep the GEMV reduction tree, and remove runtime row checks and
    // their scheduling fences from every K step for both raw and HMZ3.
    if (m <= 8) return dispatch_rows(m, run);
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
        dense_rows<M, W, Y, false, true, Policy>
            <<<(n + waves - 1) / waves, 32 * waves, 0, stream(c)>>>(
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
        if (m <= 16 || n < 2048 || k < 2048)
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
    const unsigned groups = k / 8;
    const unsigned q = threadIdx.x & 3u;
    const unsigned shift = (k >= 2048 && !(k % 1024)) ? ((col * 8u) % groups) : 0u;
    auto gidx = [&](unsigned step) {
        unsigned g = step + shift;
        return g >= groups ? g - groups : g;
    };
    ZipRow za = col < na ? zip_row(a, col, k, q) : ZipRow{};
    ZipRow zb = col < nb ? zip_row(b, col, k, q) : ZipRow{};
    auto fetch_a = [&](unsigned g) { return col < na ? fetch8_row<Policy>(za, g) : ZipLoad{}; };
    auto fetch_b = [&](unsigned g) { return col < nb ? fetch8_row<Policy>(zb, g) : ZipLoad{}; };
    for (unsigned step = lane; step < groups; step += 32) {
        const unsigned g = gidx(step);
        Eight wa = col < na ? weights8(a, size_t(g) * 8, fetch_a(g)) : Eight{};
        Eight wb = col < nb ? weights8(b, size_t(g) * 8, fetch_b(g)) : Eight{};
        float wfa[8], wfb[8];
#pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            wfa[j] = expand(wa[j]);
            wfb[j] = expand(wb[j]);
        }
#pragma unroll
        for (unsigned r = 0; r < Rows; ++r) {
            if (r >= m) continue;
            auto input = load<Eight>(x + size_t(r) * k + size_t(g) * 8);
            if (col < na) {
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    first[r][j % 4] = fmaf(wfa[j], expand(input[j]), first[r][j % 4]);
            }
            if (col < nb) {
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    second[r][j % 4] = fmaf(wfb[j], expand(input[j]), second[r][j % 4]);
            }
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
    if constexpr (std::is_pointer_v<W>)
        if (!aligned(a) || !aligned(b)) return HM_INVALID_ARGUMENT;
    auto run = [&]<unsigned Rows>() {
        auto independent = [&]<bench::Load Policy>() {
            dense_rows<Rows, W, hm_bf16, false, true, Policy>
                <<<(na + nb + 3) / 4, 128, 0, stream(c)>>>(
                    x, a, ya, m, na, k, SecondProjection<W>{b, yb}, na + nb, c.device_error);
        };
        if constexpr (std::is_same_v<W, hm_zip3>) {
            if constexpr (Rows == 1 || Rows > 8) {
                unsigned grid = ((na > nb ? na : nb) + 3) / 4;
                if (aligned(a.sign_mantissa, 8) && aligned(b.sign_mantissa, 8))
                    dense_pair<Rows, bench::Load::sm_nt>
                        <<<grid, 128, 0, stream(c)>>>(x, a, b, ya, yb, m, na, nb, k, c.device_error);
                else
                    dense_pair<Rows, bench::Load::normal>
                        <<<grid, 128, 0, stream(c)>>>(x, a, b, ya, yb, m, na, nb, k, c.device_error);
                return launched();
            }
            using enum bench::Load;
            if (aligned(a.sign_mantissa, 8) && aligned(b.sign_mantissa, 8))
                independent.template operator()<sm_nt>();
            else
                independent.template operator()<normal>();
        } else {
            independent.template operator()<bench::Load::nt>();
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
__global__ void dense_tile(const hm_bf16 *x, const hm_bf16 *w, Y *y, unsigned m, unsigned n,
                           unsigned k, unsigned *err) {
    unsigned lane = threadIdx.x % 16, half = threadIdx.x / 16;
    unsigned row = blockIdx.y * Rows, col = blockIdx.x * 16 + lane;
    Acc acc[Rows / 16]{};
    auto read = [&](const hm_bf16 *p, unsigned i, size_t z) {
        Fragment v;
        __builtin_memcpy(&v, __builtin_assume_aligned(p + size_t(i) * k + z, 16), sizeof(v));
        return v;
    };
    for (size_t z = 0; z < k; z += 32) {
#pragma unroll
        for (unsigned h = 0; h < 32; h += 16) {
            if (z + h >= k) break;
            Fragment b = read(w, min(col, n - 1), z + h);
#pragma unroll
            for (unsigned i = 0; i < Rows / 16; ++i) {
                unsigned r = row + 16 * i + lane;
                Fragment a = read(x, min(r, m - 1), z + h);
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
                store(y, std::is_same_v<Y, float> ? HM_FP32 : HM_BF16, size_t(r) * n + col,
                      acc[i][j], err);
        }
}

// Long rows use two K64 panels. Each half-wave fetches 256 contiguous
// BF16 bytes, then each group of four lanes expands a single zip3 block.
template <unsigned Rows, unsigned Cols, bool Full, bool Wide, bool Persistent, class Y, class W>
__device__ __forceinline__ void prefill_tile(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n,
                                              unsigned k, uint32_t *err, TilePosition tile) {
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
                size_t i = size_t(source) * k + offset;
                next_x[j] = load<Eight>((activation ? x : w) + i);
            }
            return;
        }
        size_t offset = z + strip * 8;
#pragma unroll
        for (unsigned j = 0; j < Rows / stride; ++j) {
            unsigned r = row + first + j * stride;
            next_x[j] = Full || (r < m && offset < k) ? load<Eight>(x + size_t(r) * k + offset)
                                                      : Eight{};
        }
#pragma unroll
        for (unsigned j = 0; j < Cols / stride; ++j) {
            unsigned c = col + first + j * stride;
            size_t i = size_t(c) * k + offset;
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
                        y[size_t(r) * n + c] = b;
                    } else {
                        invalid |= !isfinite(v);
                        y[size_t(r) * n + c] = v;
                    }
                }
            }
    if (invalid) reject(err);
}

template <unsigned Rows, unsigned Cols, bool Full, bool Wide, class Y, class W>
__global__ __launch_bounds__(Wide ? Rows * 4 : Rows * 2)
void prefill(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k, uint32_t *err) {
    auto tile = swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, Wide);
    prefill_tile<Rows, Cols, Full, Wide, false>(x, w, y, m, n, k, err, tile);
}

template <unsigned Cols, bool Full, class Y, class W>
__global__ __launch_bounds__(256, 8)
void persistent_prefill(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k,
                        unsigned *err) {
    unsigned nx = (n + Cols - 1) / Cols, ny = (m + 127) / 128, count = nx * ny;
    for (unsigned task = blockIdx.x;; task += gridDim.x) {
        auto tile = persistent_tile(task, nx, ny);
        prefill_tile<128, Cols, Full, false, true>(x, w, y, m, n, k, err, tile);
        if (count - task <= gridDim.x) break;
        sync_lds();
    }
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
                                  unsigned m, unsigned n, unsigned k, bool persistent = true,
                                  bool cached = false) {
    if (!hm::valid(c) || !hm::aligned(x) || !matrix(w) || !hm::aligned(y, alignof(Y)) || !m ||
        m > 65535 * 64 || !n || n > INT32_MAX || !k || k % 16)
        return HM_INVALID_ARGUMENT;
    if constexpr (std::is_pointer_v<W>) {
        if (!hm::aligned(w)) return HM_INVALID_ARGUMENT;
    } else if (k % 32)
        return HM_INVALID_ARGUMENT;
    if (m <= 16 && n <= INT32_MAX / 32 && !(k % 32))
        return cached ? rows_with_load<bench::Load::normal, false>(c, x, w, y, m, n, k)
                      : launch_rows(c, x, w, y, m, n, k);
    if constexpr (std::is_pointer_v<W> || (std::is_same_v<W, hm_zip3> && std::is_same_v<Y, float>)) {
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
hm_status_t hm_zip3_gemm(hm_context c, const hm_bf16 *x, hm_zip3 w, float *y, unsigned m,
                         unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k);
}
hm_status_t hm_zip3_gemm_bf16(hm_context c, const hm_bf16 *x, hm_zip3 w, hm_bf16 *y, unsigned m,
                              unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k);
}
hm_status_t hm_bf16_gemm_cached(hm_context c, const hm_bf16 *x, const hm_bf16 *w, float *y,
                                unsigned m, unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k, true, true);
}
hm_status_t hm_zip3_gemm_cached(hm_context c, const hm_bf16 *x, hm_zip3 w, float *y, unsigned m,
                                unsigned n, unsigned k) {
    return launch_prefill(c, x, w, y, m, n, k, true, true);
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
