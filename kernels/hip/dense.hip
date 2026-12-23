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

__device__ ZipLoad fetch8(hm_zip3 w, size_t i) {
    unsigned q = threadIdx.x % 4;
    size_t block = i / 32;
    auto *meta = q == 3 ? w.prefix + block : w.planes + 3 * block + q;
    uint64_t sm;
    __builtin_memcpy(&sm, w.sign_mantissa + i, sizeof(sm));
    return {sm, *meta};
}
__device__ Eight weights8(hm_zip3 w, size_t i, ZipLoad v) {
    ZipBlock p{__shfl(v.word, 0, 4), __shfl(v.word, 1, 4), __shfl(v.word, 2, 4),
               __shfl(v.word, 3, 4)};
    return __builtin_bit_cast(Eight, unzip8(w, p, i, v.sm));
}
__device__ Eight weights8(hm_zip3 w, size_t i) {
    return weights8(w, i, fetch8(w, i));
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

template <unsigned M, class W, class Y, bool Cached = false, bool Exact = true>
__global__ void dense_rows(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k,
                           const unsigned *ids, unsigned total, unsigned *err) {
    unsigned out = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (out >= n) return;
    unsigned row = indexed_row(ids, out, total);
    if (row == UINT32_MAX) return reject(err, HM_INVALID_ARGUMENT);
    if constexpr (Cached) k = cached_k;
    float acc[M][4]{};
    constexpr bool zip = std::is_same_v<W, hm_zip3>;
    // A raw single row has little arithmetic to hide a second load.
    // Larger HMZ3 batches already keep up to 64 FP32 accumulators live.
    constexpr bool pipeline = zip ? M <= 8 : M > 1;
    auto fetch = [&](unsigned group) {
        size_t i = size_t(row) * k + group * 8;
        if constexpr (Cached)
            return load<Eight>(w + i);
        else if constexpr (zip)
            return fetch8(w, i);
        else
            return __builtin_nontemporal_load(reinterpret_cast<const Eight *>(w + i));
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
        } else if constexpr (zip)
            v = weights8(w, size_t(row) * k + group * 8);
        else
            v = fetch(group);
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
            dense_accumulate(acc[r], v, a);
        }
    }
#pragma unroll
    for (unsigned r = 0; r < M; r++) {
        if constexpr (!Exact)
            if (r >= m) continue;
        auto &a = acc[r];
        float sum = sum_wave((a[0] + a[1]) + (a[2] + a[3]));
        if (!lane)
            store(y, std::is_same_v<Y, float> ? HM_FP32 : HM_BF16, size_t(r) * n + out, sum, err);
    }
}

inline bool matrix(const hm_bf16 *w) { return aligned(w, 2); }
inline bool matrix(hm_zip3 w) {
    return w.sign_mantissa && aligned(w.planes, 4) && aligned(w.prefix, 4) && w.exponents &&
           w.first <= 249;
}

template <class W, class Y>
hm_status_t launch_rows(hm_context c, const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n,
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
        if (m == 1 && k == cached_k) {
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
        dense_rows<M, W, Y, false, exact><<<(n + waves - 1) / waves, 32 * waves, 0, stream(c)>>>(
            x, w, y, m, n, k, ids, total, c.device_error);
        return launched();
    };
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
template <unsigned Rows, unsigned Cols, bool Full, bool Wide, class Y, class W>
__global__ __launch_bounds__(Wide ? Rows * 4 : Rows * 2)
void prefill(const hm_bf16 *x, W w, Y *y, unsigned m, unsigned n, unsigned k, uint32_t *err) {
    constexpr unsigned groups = Cols / 32, height = Wide ? 16 : 32;
    constexpr unsigned lanes = Wide ? 16 : 4, stride = Wide ? Rows / 4 : Rows / 2;
    constexpr unsigned depth = Wide ? 2 : 1, step = lanes * 8;
    constexpr bool zip = std::is_same_v<W, hm_zip3>;
    using Weight = std::conditional_t<zip, ZipLoad, Eight>;
    using Strip = typename BfTile<Rows + Cols>::Strip;
    __shared__ Strip panels[2][depth * 4][Rows + Cols];
    unsigned t = threadIdx.x, l = t % 16, half = t / 16 % 2, wave = t / 32;
    auto tile = swizzle(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, Wide);
    unsigned row = tile.row * Rows, col = tile.col * Cols;
    unsigned ar = wave / 2 * height, bc = wave % 2 * (Cols / 2) + l;
    Acc acc[height / 16][groups]{};
    unsigned strip = t % lanes, first = t / lanes;
    // For the raw K32 panel, stage both operands in one strip-major array.
    constexpr bool combined = !Wide && !zip;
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
        return Wide ? prefill_row(r, s) : strip_row(r, s);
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
                v = weights8(w, strip * 8, next_w[j]);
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
            }
            // Consume each K16 result before reading the next fragments.
            // Otherwise LLVM sinks WMMA past the barrier and retains all 32 LDS reads.
            if constexpr (Wide || zip) {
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
        if constexpr (Wide) {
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
                                  unsigned m, unsigned n, unsigned k) {
    if (!hm::valid(c) || !hm::aligned(x) || !matrix(w) || !hm::aligned(y, alignof(Y)) || !m ||
        m > 65535 * 64 || !n || n > INT32_MAX || !k || k % 16)
        return HM_INVALID_ARGUMENT;
    if constexpr (std::is_pointer_v<W>) {
        if (!hm::aligned(w)) return HM_INVALID_ARGUMENT;
    } else if (k % 32)
        return HM_INVALID_ARGUMENT;
    if (m <= 16 && n <= INT32_MAX / 32 && !(k % 32)) return launch_rows(c, x, w, y, m, n, k);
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
