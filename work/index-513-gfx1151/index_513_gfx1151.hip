// Standalone gfx1151 wave32 kernels for A09 513-block shortlist selection.
// Contains the production-matched dense radix baseline and the single-CTA
// 513-block shortlist kernel. All ranks match selection.hpp/index.hip.
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

#if defined(__HIPCC__) && defined(__AMDGCN__)
#if defined(__AMDGCN_WAVE_SIZE__) && (__AMDGCN_WAVE_SIZE__ != 32)
#error "index_513_gfx1151 requires wave32"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "index_513_gfx1151 requires wave32"
#endif
#endif

namespace idx513_gpu {

using u32 = uint32_t;

constexpr unsigned kTopTokens = 512;
constexpr unsigned kTopBlocks = 2048;
constexpr unsigned kBlockKeys = 8;
constexpr unsigned kShortlistBlocks = kTopTokens + 1;
constexpr unsigned kShortlistKeys = kShortlistBlocks * kBlockKeys;
constexpr unsigned kTile = 1024;
constexpr unsigned kTargetWgps = 20;
constexpr u32 kInvalidArgument = 1;
constexpr u32 kNonfinite = 3;

constexpr unsigned kThreads = 256;
constexpr unsigned kWaves = kThreads / 32;

__device__ __forceinline__ u32 bits(float x) { return __builtin_bit_cast(u32, x); }

__device__ __forceinline__ u32 score_key(float x) {
    u32 u = bits(x);
    u32 mag = u & 0x7fffffffu;
    if (u == 0xff800000u) return 0;
    if (mag >= 0x7f800000u) return UINT32_MAX;
    if (!mag) return 0x80000000u;
    return u >> 31 ? ~u : u ^ 0x80000000u;
}

__device__ __forceinline__ bool matches(u32 key, u32 prefix, u32 shift) {
    return key && (key & (0xffffff00u << shift)) == prefix;
}

struct Cutoff {
    u32 key, rank;
};

__device__ __forceinline__ Cutoff select_bin(u32 low, u32 need, u32 count) {
    if (need == count) return {low ? low - 1 : 0, 0};
    return {low, need};
}

__device__ __forceinline__ u32 block_key(const float *x, u32 i, u32 len) {
    if (len && i == (len - 1) / 8) return UINT32_MAX;
    u32 high = 0;
    const u32 first = i * 8;
    for (u32 j = first; j < first + 8 && j < len; ++j) {
        u32 key = score_key(x[j]);
        if (high < key) high = key;
    }
    return high;
}

__device__ __forceinline__ u32 winner_count(u32 key, u32 cutoff) {
    return key > cutoff ? 1u : (key && key == cutoff ? 1u << 16 : 0u);
}

__device__ __forceinline__ u32 wave_winners(u32 above, u32 tied, u32 rank) {
    return above | ((tied < rank ? tied : rank) << 16);
}

__device__ __forceinline__ u32 kept_before(u32 count, u32 rank) {
    u32 ties = count >> 16;
    return (count & 65535u) + (ties < rank ? ties : rank);
}

__device__ __forceinline__ void reject(u32 *err, u32 code) {
    atomicCAS(err, 0u, code);
}

__device__ __forceinline__ void sync_lds() {
#if defined(__HIPCC__)
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
#else
    __syncthreads();
#endif
}

#if defined(__HIPCC__)
constexpr unsigned kPermLo = 0x76543210, kPermHi = 0xfedcba98;
constexpr unsigned swizzle_xor(unsigned mask) { return 31 | (mask << 10); }
constexpr unsigned quad_xor(unsigned mask) { return mask == 2 ? 0x4e : 0xb1; }

template <unsigned Mask, class T>
__device__ __forceinline__ T exchange(T v) {
    static_assert(Mask == 1 || Mask == 2 || Mask == 4 || Mask == 8 || Mask == 16);
    auto u = __builtin_bit_cast(u32, v);
    if constexpr (Mask == 16)
        u = __builtin_amdgcn_permlanex16(0, u, kPermLo, kPermHi, false, true);
    else if constexpr (Mask >= 4)
        u = __builtin_amdgcn_ds_swizzle(u, swizzle_xor(Mask));
    else
        u = __builtin_amdgcn_update_dpp(0, u, quad_xor(Mask), 15, 15, true);
    return __builtin_bit_cast(T, u);
}

template <bool Suffix>
__device__ __forceinline__ u32 scan_wave(u32 value, u32 lane) {
    u32 result = value;
    auto merge = [&]<unsigned D>() {
        u32 adjacent = exchange<D>(value);
        if (bool(lane & D) != Suffix) result += adjacent;
        value += adjacent;
    };
    merge.template operator()<1>();
    merge.template operator()<2>();
    merge.template operator()<4>();
    merge.template operator()<8>();
    merge.template operator()<16>();
    return result;
}
#else
template <unsigned Mask, class T>
inline T exchange(T v) {
    return v;
}

template <bool Suffix>
inline u32 scan_wave(u32 value, u32) {
    return value;
}
#endif

// ---------------------------------------------------------------------------
// Production baseline structures and kernels (dense path only).

inline unsigned baseline_tile_count(unsigned width) { return (width + kTile - 1) / kTile; }

inline unsigned baseline_row_words(unsigned n) {
    const unsigned width = n, blocks = (n + 7) / 8;
    const unsigned bins = baseline_tile_count(width) * 256;
    const unsigned block_part = blocks + baseline_tile_count(blocks) * 256;
    return 2 + (bins > block_part ? bins : block_part);
}

inline size_t baseline_scratch_bytes(unsigned m, unsigned n) {
    return size_t(m) * baseline_row_words(n) * sizeof(u32);
}

struct BaselineSelection {
    const float *logits;
    const u32 *lengths;
    int32_t *positions;
    u32 *block_ids;
    u32 m, n;
    u32 *scratch;
    unsigned width, tiles, stride, limit;
    const u32 *precomputed;

    __device__ u32 *state() const { return scratch + size_t(blockIdx.y) * stride; }
    __device__ u32 *maxima() const { return state() + 2 + tiles * 256; }

    __device__ u32 peak(u32 i) const {
        return i < width ? precomputed[size_t(blockIdx.y) * width + i] : 0;
    }

    __device__ u32 absolute(u32 i) const { return i; }

    __device__ u32 token(u32 i, u32 *err) const {
        const u32 r = blockIdx.y, len = lengths[r];
        if (i >= width || absolute(i) >= len) return 0;
        u32 k = score_key(logits[size_t(r) * width + i]);
        if (k != UINT32_MAX) return k;
        reject(err, kNonfinite);
        return 0;
    }

    __device__ u32 key(u32 i, u32 *err) const {
        if (i >= width) return 0;
        if (limit == kTopBlocks) return precomputed ? peak(i) : maxima()[i];
        return token(i, err);
    }
};

__global__ void baseline_block_maxima_kernel(BaselineSelection s) {
    const u32 i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= s.width) return;
    const u32 len = s.lengths[r];
    const u32 eff = len < s.n ? len : s.n;
    s.maxima()[i] = block_key(s.logits + size_t(r) * s.n, i, eff);
}

template <unsigned Threads, unsigned Items, bool Blocks, bool Combined = false>
__global__ __launch_bounds__(Threads) void baseline_select_local_kernel(BaselineSelection s, u32 *err) {
    constexpr unsigned waves = Threads / 32;
    static_assert(Threads * Items <= 16384 && Threads >= 256);
    static_assert(Items || (Combined && waves * kTopBlocks < 65536));
    const u32 t = threadIdx.x, wave = t / 32, lane = t % 32, r = blockIdx.y;
    bool blocks = Blocks || (Combined && blockIdx.x >= 1);
    if constexpr (Combined) {
        if (blocks) {
            s.width = (s.n + 7) / 8;
            s.limit = kTopBlocks;
        }
    }
    const unsigned items = Items ? Items : (s.width + Threads - 1) / Threads;
    const u32 start = wave * items * 32 + lane, len = s.lengths[r];
    if (!t && len > s.n) reject(err, kInvalidArgument);
    constexpr unsigned cached_items = Items ? Items : 1;
    u32 keys[cached_items];
    const u32 eff = len < s.n ? len : s.n;
    auto read = [&](u32 i) -> u32 {
        if constexpr (Combined) {
            if (blocks) return s.peak(i);
            if (i >= (s.width < len ? s.width : len)) return 0u;
            u32 k = score_key(s.logits[size_t(r) * s.width + i]);
            if (k != UINT32_MAX) return k;
            reject(err, kNonfinite);
            return 0u;
        }
        if constexpr (Blocks)
            return s.precomputed ? s.peak(i)
                                 : block_key(s.logits + size_t(r) * s.n, i, eff);
        return s.token(i, err);
    };
    if constexpr (Items) {
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (unsigned j = 0; j < Items; ++j) keys[j] = read(start + j * 32);
    }
    auto key = [&](unsigned j) -> u32 {
        if constexpr (Items) return keys[j];
        return read(start + j * 32);
    };
    __shared__ u32 bins[waves][256], totals[waves], cutoff_key, remaining;
    u32 prefix = 0, rank = s.width > s.limit ? s.limit : 0;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        for (u32 b = lane; b < 256; b += 32) bins[wave][b] = 0;
        sync_lds();
#if defined(__HIPCC__)
#pragma unroll cached_items
#endif
        for (unsigned j = 0; j < items; ++j) {
            u32 k = key(j);
            if (matches(k, prefix, static_cast<u32>(shift)))
                atomicAdd(&bins[wave][(k >> shift) & 255], 1u);
        }
        sync_lds();
        u32 suffix = 0, own = 0;
        if (t < 256) {
#if defined(__HIPCC__)
#pragma unroll
#endif
            for (unsigned w = 0; w < waves; ++w) own += bins[w][t];
            suffix = scan_wave<true>(own, lane);
            if (!lane) totals[wave] = suffix;
        }
        sync_lds();
        if (t < 256) {
            for (unsigned w = wave + 1; w < 8; ++w) suffix += totals[w];
            u32 above = suffix - own;
            if (above < rank && suffix >= rank) {
                auto next = select_bin(prefix | (t << shift), rank - above, own);
                cutoff_key = next.key;
                remaining = next.rank;
            } else if (!t && suffix < rank) {
                cutoff_key = remaining = 0;
            }
        }
        sync_lds();
        prefix = cutoff_key;
        rank = remaining;
    }
    u32 count = 0;
    if constexpr (Items) {
#if defined(__HIPCC__)
#pragma unroll
#endif
        for (unsigned j = 0; j < Items; ++j) count += winner_count(keys[j], prefix);
        count += exchange<16>(count);
        count += exchange<8>(count);
        count += exchange<4>(count);
        count += exchange<2>(count);
        count += exchange<1>(count);
    } else {
        u32 above = 0, ties = 0;
        for (unsigned j = 0; j < items; ++j) {
            u32 k = key(j);
            above += __popc(static_cast<u32>(__ballot(k > prefix)));
            ties += __popc(static_cast<u32>(__ballot(k && k == prefix)));
        }
        count = wave_winners(above, ties, rank);
    }
    if (!lane) totals[wave] = count;
    sync_lds();
    u32 prior = 0;
    for (unsigned w = 0; w < wave; ++w) prior += totals[w];
    u32 dst = kept_before(prior, rank), seen = prior >> 16, lower = (1u << lane) - 1;
    if (wave == waves - 1) {
        for (u32 i = kept_before(prior + count, rank) + lane; i < s.limit; i += 32) {
            if (blocks) {
                if (s.block_ids) s.block_ids[size_t(r) * kTopBlocks + i] = UINT32_MAX;
            } else {
                s.positions[size_t(r) * kTopTokens + i] = -1;
            }
        }
    }
#if defined(__HIPCC__)
#pragma unroll cached_items
#endif
    for (unsigned j = 0; j < items; ++j) {
        u32 i = start + j * 32, k = key(j);
        bool tied = k && k == prefix;
        u32 ties = static_cast<u32>(__ballot(tied));
        bool keep = k > prefix || (tied && seen + __popc(ties & lower) < rank);
        u32 picks = static_cast<u32>(__ballot(keep)), slot = dst + __popc(picks & lower);
        if (blocks) {
            if (keep && s.block_ids) s.block_ids[size_t(r) * kTopBlocks + slot] = i;
        } else if (keep) {
            s.positions[size_t(r) * kTopTokens + slot] =
                static_cast<int32_t>(Combined ? i : s.absolute(i));
        }
        seen += __popc(ties);
        dst += __popc(picks);
    }
}

__global__ void baseline_histogram_kernel(BaselineSelection s, u32 shift, u32 *err) {
    __shared__ u32 bins[256];
    const u32 t = threadIdx.x, start = blockIdx.x * kTile;
    u32 *state = s.state();
    if (shift != 24 && !state[1]) return;
    const u32 prefix = shift == 24 ? 0 : state[0];
    if (!t && !blockIdx.x && s.lengths[blockIdx.y] > s.n)
        reject(err, kInvalidArgument);
    bins[t] = 0;
    __syncthreads();
    for (u32 j = t; j < kTile; j += 256) {
        u32 k = s.key(start + j, err);
        if (matches(k, prefix, shift)) atomicAdd(bins + ((k >> shift) & 255), 1u);
    }
    __syncthreads();
    state[2 + 256 * blockIdx.x + t] = bins[t];
}

__global__ void baseline_cutoff_kernel(BaselineSelection s, u32 shift) {
    u32 *state = s.state();
    const u32 rank = shift == 24 ? s.limit : state[1];
    if (!rank) return;
    const u32 t = threadIdx.x;
    u32 count = 0;
    for (u32 i = 0; i < s.tiles; ++i) count += state[2 + 256 * i + t];
    __shared__ u32 suffix[256];
    const u32 prefix = shift == 24 ? 0 : state[0];
    for (u32 step = 1; step < 256; step *= 2) {
        suffix[t] = count;
        __syncthreads();
        if (t + step < 256) count += suffix[t + step];
        __syncthreads();
    }
    suffix[t] = count;
    __syncthreads();
    const u32 above = t == 255 ? 0 : suffix[t + 1];
    if (above < rank && count >= rank) {
        auto next = select_bin(prefix | (t << shift), rank - above, count - above);
        state[0] = next.key;
        state[1] = next.rank;
    } else if (!t && count < rank) {
        state[0] = state[1] = 0;
    }
}

__global__ void baseline_count_tiles_kernel(BaselineSelection s, u32 *err) {
    const u32 lane = threadIdx.x;
    u32 *state = s.state();
    const u32 threshold = state[0];
    u32 above = 0, equal = 0;
    for (u32 j = lane; j < kTile; j += 32) {
        u32 key = s.key(blockIdx.x * kTile + j, err);
        above += __popc(static_cast<u32>(__ballot(key > threshold)));
        equal += __popc(static_cast<u32>(__ballot(key && key == threshold)));
    }
    if (!lane) {
        state[2 + 2 * blockIdx.x] = above;
        state[3 + 2 * blockIdx.x] = equal;
    }
}

__global__ void baseline_tile_offsets_kernel(BaselineSelection s) {
    const u32 lane = threadIdx.x, r = blockIdx.y;
    u32 *state = s.state();
    u32 prior = 0, ties = 0;
    for (u32 base = 0; base < s.tiles; base += 32) {
        const u32 i = base + lane, j = 2 + 2 * i;
        const u32 a = i < s.tiles ? state[j] : 0, b = i < s.tiles ? state[j + 1] : 0;
        u32 x = a, y = b;
        for (u32 d = 1; d < 32; d *= 2) {
            const u32 ax = __shfl_up(x, d, 32), by = __shfl_up(y, d, 32);
            if (lane >= d) {
                x += ax;
                y += by;
            }
        }
        if (i < s.tiles) {
            state[j] = prior + x - a + (ties + y - b < state[1] ? ties + y - b : state[1]);
            state[j + 1] = ties + y - b;
        }
        prior += __shfl(x, 31, 32);
        ties += __shfl(y, 31, 32);
    }
    for (u32 i = prior + (ties < state[1] ? ties : state[1]) + lane; i < s.limit; i += 32) {
        if (s.limit == kTopTokens) {
            s.positions[size_t(r) * kTopTokens + i] = -1;
        } else if (s.block_ids) {
            s.block_ids[size_t(r) * kTopBlocks + i] = UINT32_MAX;
        }
    }
}

__global__ void baseline_scatter_tiles_kernel(BaselineSelection s, u32 *err) {
    const u32 lane = threadIdx.x, r = blockIdx.y;
    u32 *state = s.state();
    const u32 threshold = state[0], rank = state[1], j = 2 + 2 * blockIdx.x;
    u32 written = state[j], seen = state[j + 1], lower = (1u << lane) - 1;
    for (u32 start = blockIdx.x * kTile; start < (blockIdx.x + 1) * kTile; start += 32) {
        const u32 i = start + lane, key = s.key(i, err);
        const u32 ties = static_cast<u32>(__ballot(key && key == threshold));
        const bool keep =
            key > threshold || (key && key == threshold && seen + __popc(ties & lower) < rank);
        const u32 picks = static_cast<u32>(__ballot(keep));
        const u32 dst = written + __popc(picks & lower);
        if (s.limit == kTopBlocks) {
            if (keep && s.block_ids) s.block_ids[size_t(r) * kTopBlocks + dst] = i;
        } else if (keep) {
            s.positions[size_t(r) * kTopTokens + dst] = static_cast<int32_t>(s.absolute(i));
        }
        seen += __popc(ties);
        written += __popc(picks);
    }
}

inline hipError_t launched() {
    return hipGetLastError() == hipSuccess ? hipSuccess : hipErrorLaunchFailure;
}

#if defined(__HIPCC__)
#define IDX513_LAUNCH(kernel, grid, block, stream, ...) \
    do { kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__); } while (0)
#else
#define IDX513_LAUNCH(kernel, grid, block, stream, ...) \
    do { mock_launch_kernel(&(kernel), (grid), (block), 0, (stream), ##__VA_ARGS__); } while (0)
#endif

inline hipError_t baseline_select_pass(hipStream_t stream, BaselineSelection s, bool blocks,
                                       const u32 *maxima, u32 *err) {
    const unsigned width = blocks ? (s.n + 7) / 8 : s.n;
    BaselineSelection p = s;
    p.width = width;
    p.tiles = baseline_tile_count(width);
    p.stride = baseline_row_words(s.n);
    p.limit = blocks ? kTopBlocks : kTopTokens;
    p.precomputed = maxima;
    const dim3 grid(p.tiles, p.m), rows(1, p.m);
    if (width <= 16384) {
        auto run_local = [&]<unsigned Threads, unsigned Items, bool B>() -> hipError_t {
#if defined(__HIPCC__)
            baseline_select_local_kernel<Threads, Items, B>
                <<<rows, Threads, 0, stream>>>(p, err);
#else
            mock_launch_kernel(&baseline_select_local_kernel<Threads, Items, B>, rows, dim3(Threads),
                               0, stream, p, err);
#endif
            return launched();
        };
        if (width <= 4096)
            return blocks ? run_local.template operator()<256, 16, true>()
                          : run_local.template operator()<256, 16, false>();
        return blocks ? run_local.template operator()<512, 32, true>()
                      : run_local.template operator()<512, 32, false>();
    }
    if (blocks && !maxima) {
        IDX513_LAUNCH(baseline_block_maxima_kernel, dim3((width + 255) / 256, p.m), 256, stream, p);
        if (launched() != hipSuccess) return hipErrorLaunchFailure;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        IDX513_LAUNCH(baseline_histogram_kernel, grid, 256, stream, p, static_cast<u32>(shift), err);
        if (launched() != hipSuccess) return hipErrorLaunchFailure;
        IDX513_LAUNCH(baseline_cutoff_kernel, rows, 256, stream, p, static_cast<u32>(shift));
        if (launched() != hipSuccess) return hipErrorLaunchFailure;
    }
    IDX513_LAUNCH(baseline_count_tiles_kernel, grid, 32, stream, p, err);
    if (launched() != hipSuccess) return hipErrorLaunchFailure;
    IDX513_LAUNCH(baseline_tile_offsets_kernel, rows, 32, stream, p);
    if (launched() != hipSuccess) return hipErrorLaunchFailure;
    IDX513_LAUNCH(baseline_scatter_tiles_kernel, grid, 32, stream, p, err);
    return launched();
}

inline hipError_t launch_baseline(hipStream_t stream, const float *logits, u32 n,
                                  const u32 *lengths, const u32 *peaks, int32_t *positions,
                                  u32 *block_ids, u32 *err, u32 *scratch, u32 m,
                                  unsigned target_wgps = kTargetWgps) {
    if (!m || m > 65535 || !n || n > (1u << 20) || !logits || !lengths || !positions ||
        !block_ids || !err || !scratch)
        return hipErrorInvalidValue;
    BaselineSelection base{logits, lengths, positions, block_ids, m, n, scratch,
                           n, 0, 0, kTopTokens, peaks};
    if (peaks && (n <= 40960u || 2u * m >= target_wgps)) {
        const dim3 grid(2, m);
#if defined(__HIPCC__)
        if (n <= 4096)
            baseline_select_local_kernel<256, 16, false, true><<<grid, 256, 0, stream>>>(base, err);
        else if (n <= 16384)
            baseline_select_local_kernel<512, 32, false, true><<<grid, 512, 0, stream>>>(base, err);
        else
            baseline_select_local_kernel<512, 0, false, true><<<grid, 512, 0, stream>>>(base, err);
#else
        if (n <= 4096)
            mock_launch_kernel(&baseline_select_local_kernel<256, 16, false, true>, grid, dim3(256),
                               0, stream, base, err);
        else if (n <= 16384)
            mock_launch_kernel(&baseline_select_local_kernel<512, 32, false, true>, grid, dim3(512),
                               0, stream, base, err);
        else
            mock_launch_kernel(&baseline_select_local_kernel<512, 0, false, true>, grid, dim3(512),
                               0, stream, base, err);
#endif
        return launched();
    }
    hipError_t status = baseline_select_pass(stream, base, false, nullptr, err);
    if (status != hipSuccess) return status;
    return baseline_select_pass(stream, base, true, peaks, err);
}

// ---------------------------------------------------------------------------
// 513-block shortlist kernel.

struct ShortlistShared {
    u32 bins[kWaves][256];
    u32 sel_key[kTopBlocks];
    u32 sel_id[kTopBlocks];
    u32 short_blocks[kShortlistBlocks];
    u32 cand_key[kShortlistKeys];
    u32 own[256];
    u32 totals[kWaves];
    u32 state[4];
    u32 bad;
};

static_assert(sizeof(ShortlistShared) <= 64u * 1024u, "LDS budget exceeded");

template <class KeyAt>
__device__ __forceinline__ void radix_cutoff(ShortlistShared &sh, u32 width, u32 limit,
                                             KeyAt key_at) {
    const u32 t = threadIdx.x;
    const u32 wave = t >> 5;
    const u32 items = (width + kThreads - 1) / kThreads;
    const u32 start = wave * items * 32u + (t & 31u);
    u32 prefix = 0, rank = width > limit ? limit : 0;
    for (int sh_i = 24; sh_i >= 0 && rank; sh_i -= 8) {
        const u32 shift = static_cast<u32>(sh_i);
        for (u32 i = t; i < kWaves * 256u; i += kThreads)
            sh.bins[i >> 8][i & 255u] = 0;
        sync_lds();
        for (u32 j = 0; j < items; ++j) {
            const u32 i = start + (j << 5);
            if (i < width) {
                const u32 k = key_at(i);
                if (matches(k, prefix, shift))
                    atomicAdd(&sh.bins[wave][(k >> shift) & 255u], 1u);
            }
        }
        sync_lds();
        {
            u32 own = 0;
            const u32 b = t;
            for (u32 w = 0; w < kWaves; ++w) own += sh.bins[w][b];
            sh.own[b] = own;
        }
        sync_lds();
        if (t == 0) {
            u32 acc = 0;
            bool found = false;
            for (int bin = 255; bin >= 0; --bin) {
                const u32 c = sh.own[bin];
                if (acc + c >= rank) {
                    auto next = select_bin(prefix | (static_cast<u32>(bin) << shift),
                                           rank - acc, c);
                    prefix = next.key;
                    rank = next.rank;
                    found = true;
                    break;
                }
                acc += c;
            }
            if (!found) {
                prefix = 0;
                rank = 0;
            }
            sh.state[0] = prefix;
            sh.state[1] = rank;
        }
        sync_lds();
        prefix = sh.state[0];
        rank = sh.state[1];
    }
    if (t == 0) {
        sh.state[0] = prefix;
        sh.state[1] = rank;
    }
    sync_lds();
}

template <class KeyAt, class Emit>
__device__ __forceinline__ u32 cta_scatter(ShortlistShared &sh, u32 width, u32 limit,
                                           KeyAt key_at, Emit emit) {
    const u32 t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const u32 prefix = sh.state[0], rank = sh.state[1];
    const u32 items = (width + kThreads - 1) / kThreads;
    const u32 start = wave * items * 32u + lane;
    u32 above = 0, ties = 0;
    for (u32 j = 0; j < items; ++j) {
        const u32 i = start + (j << 5);
        const u32 k = i < width ? key_at(i) : 0u;
        above += __popc(static_cast<u32>(__ballot(k > prefix)));
        ties += __popc(static_cast<u32>(__ballot(k && k == prefix)));
    }
    if (lane == 0) sh.totals[wave] = wave_winners(above, ties, rank);
    sync_lds();
    u32 prior = 0, packed_total = 0;
    for (u32 w = 0; w < wave; ++w) prior += sh.totals[w];
    for (u32 w = 0; w < kWaves; ++w) packed_total += sh.totals[w];
    const u32 total = kept_before(packed_total, rank);
    u32 dst = kept_before(prior, rank), seen = prior >> 16;
    const u32 lower = (1u << lane) - 1u;
    for (u32 j = 0; j < items; ++j) {
        const u32 i = start + (j << 5);
        const u32 k = i < width ? key_at(i) : 0u;
        const bool tied = k && k == prefix;
        const u32 ties_mask = static_cast<u32>(__ballot(tied));
        const bool keep =
            k > prefix || (tied && seen + __popc(ties_mask & lower) < rank);
        const u32 picks = static_cast<u32>(__ballot(keep));
        const u32 slot = dst + __popc(picks & lower);
        if (keep && i < width) emit(slot, i, k);
        seen += __popc(ties_mask);
        dst += __popc(picks);
    }
    sync_lds();
    (void)limit;
    return total;
}

__global__ __launch_bounds__(kThreads) void index_513_shortlist_kernel(
    const float *scores, u32 n, const u32 *lengths, const u32 *peaks, int32_t *positions,
    u32 *block_ids, u32 *err, u32 m) {
    const u32 r = blockIdx.x;
    if (r >= m) return;
    __shared__ ShortlistShared sh;
    const u32 t = threadIdx.x;
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    const u32 blocks = (n + 7) / 8;
    const u32 pin = eff ? (eff - 1) / 8 : UINT32_MAX;
    const float *row_scores = scores + size_t(r) * n;
    const u32 *row_peaks = peaks + size_t(r) * blocks;
    int32_t *row_pos = positions + size_t(r) * kTopTokens;
    u32 *row_blocks = block_ids + size_t(r) * kTopBlocks;
    if (t == 0) {
        sh.bad = 0;
        if (len > n) reject(err, kInvalidArgument);
    }
    sync_lds();

    auto peak_at = [&](u32 i) -> u32 { return row_peaks[i]; };
    radix_cutoff(sh, blocks, kTopBlocks, peak_at);
    const u32 sel_count = cta_scatter(
        sh, blocks, kTopBlocks, peak_at,
        [&](u32 slot, u32 i, u32 key) {
            row_blocks[slot] = i;
            sh.sel_key[slot] = key;
            sh.sel_id[slot] = i;
            if (key == UINT32_MAX && i != pin) atomicCAS(&sh.bad, 0u, 1u);
        });
    for (u32 i = sel_count + t; i < kTopBlocks; i += kThreads) row_blocks[i] = UINT32_MAX;
    sync_lds();

    bool local_done = false;
    if (!sh.bad) {
        radix_cutoff(sh, sel_count, kShortlistBlocks, [&](u32 i) -> u32 { return sh.sel_key[i]; });
        const u32 short_count = cta_scatter(
            sh, sel_count, kShortlistBlocks, [&](u32 i) -> u32 { return sh.sel_key[i]; },
            [&](u32 slot, u32 i, u32) { sh.short_blocks[slot] = sh.sel_id[i]; });
        sync_lds();
        if (eff > 0 && short_count > 0) {
            if (sh.short_blocks[short_count - 1] == pin) {
                const u32 full_blocks = short_count - 1;
                const u32 last_span = eff - pin * 8;
                const u32 cand_count = full_blocks * 8 + last_span;
                for (u32 idx = t; idx < cand_count; idx += kThreads) {
                    const u32 slot = idx < full_blocks * 8 ? (idx >> 3) : full_blocks;
                    const u32 j = idx - slot * 8;
                    const u32 token_id = sh.short_blocks[slot] * 8 + j;
                    u32 k = score_key(row_scores[token_id]);
                    if (k == UINT32_MAX) {
                        atomicCAS(&sh.bad, 0u, 1u);
                        k = 0;
                    }
                    sh.cand_key[idx] = k;
                }
                sync_lds();
                if (!sh.bad) {
                    radix_cutoff(sh, cand_count, kTopTokens,
                                 [&](u32 i) -> u32 { return sh.cand_key[i]; });
                    const u32 picked = cta_scatter(
                        sh, cand_count, kTopTokens,
                        [&](u32 i) -> u32 { return sh.cand_key[i]; },
                        [&](u32 slot, u32 i, u32) {
                            const u32 bslot = i < full_blocks * 8 ? (i >> 3) : full_blocks;
                            const u32 j = i - bslot * 8;
                            row_pos[slot] =
                                static_cast<int32_t>(sh.short_blocks[bslot] * 8 + j);
                        });
                    for (u32 i = picked + t; i < kTopTokens; i += kThreads) row_pos[i] = -1;
                    local_done = true;
                }
            }
        } else {
            for (u32 i = t; i < kTopTokens; i += kThreads) row_pos[i] = -1;
            local_done = true;
        }
    }
    if (local_done) return;

    if (t == 0) reject(err, kNonfinite);
    sync_lds();
    auto full_key = [&](u32 i) -> u32 {
        if (i >= eff) return 0u;
        const u32 k = score_key(row_scores[i]);
        if (k != UINT32_MAX) return k;
        reject(err, kNonfinite);
        return 0u;
    };
    radix_cutoff(sh, n, kTopTokens, full_key);
    const u32 picked = cta_scatter(
        sh, n, kTopTokens, full_key,
        [&](u32 slot, u32 i, u32) { row_pos[slot] = static_cast<int32_t>(i); });
    for (u32 i = picked + t; i < kTopTokens; i += kThreads) row_pos[i] = -1;
}

__global__ void emit_peaks_kernel(const float *scores, u32 n, const u32 *lengths, u32 *peaks,
                                  u32 m) {
    const u32 blocks = (n + 7) / 8;
    const u32 i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (r >= m || i >= blocks) return;
    const u32 len = lengths[r];
    const u32 eff = len < n ? len : n;
    u32 high = 0;
    if (eff && i == (eff - 1) / 8) {
        high = UINT32_MAX;
    } else {
        const u32 first = i * 8;
        for (u32 j = first; j < first + 8 && j < eff; ++j) {
            u32 k = score_key(scores[size_t(r) * n + j]);
            if (high < k) high = k;
        }
    }
    peaks[size_t(r) * blocks + i] = high;
}

inline hipError_t launch_shortlist(hipStream_t stream, const float *scores, u32 n,
                                   const u32 *lengths, const u32 *peaks, int32_t *positions,
                                   u32 *block_ids, u32 *err, u32 m) {
    if (!m || m > 65535 || !n || n > (1u << 20) || !scores || !lengths || !peaks || !positions ||
        !block_ids || !err)
        return hipErrorInvalidValue;
    const dim3 grid(m);
    IDX513_LAUNCH(index_513_shortlist_kernel, grid, kThreads, stream, scores, n, lengths, peaks,
                  positions, block_ids, err, m);
    return launched();
}

inline hipError_t launch_emit_peaks(hipStream_t stream, const float *scores, u32 n,
                                    const u32 *lengths, u32 *peaks, u32 m) {
    if (!m || m > 65535 || !n || n > (1u << 20) || !scores || !lengths || !peaks)
        return hipErrorInvalidValue;
    const unsigned blocks = (n + 7) / 8;
    const dim3 grid((blocks + 255) / 256, m);
    IDX513_LAUNCH(emit_peaks_kernel, grid, 256, stream, scores, n, lengths, peaks, m);
    return launched();
}

} // namespace idx513_gpu
