#include "common.hpp"
#include "pages.hpp"
#include "selection.hpp"
#include "variants.hpp"
#include <algorithm>
#include <hip/hip_cooperative_groups.h>
namespace {
using namespace hm;
using Bytes = int __attribute__((ext_vector_type(4)));
using Dot = int __attribute__((ext_vector_type(8)));

__device__ Bytes fragment(const uint8_t *p) {
    Bytes result;
#pragma unroll
    for (int i = 0; i < 4; i++) result[i] = index_bytes(load<uint16_t>(p + 2 * i));
    return result;
}
__global__ __attribute__((amdgpu_waves_per_eu(10))) void index_iu8(hm_index p, unsigned *err) {
    unsigned t = threadIdx.x, l = t % 16, half = t / 16 % 2, wave = t / 32, r = blockIdx.y;
    unsigned col = blockIdx.x * 16 + l, head = wave * 16 + l;
    const auto *q = p.q + (size_t(r) * 32 + head) * 68;
    unsigned width = score_width(p.n, p.candidate_ids != nullptr);
    unsigned len = p.lengths[r];
    auto *out = p.logits + size_t(r) * width;
    const unsigned *ids = p.candidate_ids ? p.candidate_ids + size_t(r) * HM_TOP_BLOCKS : nullptr;
    unsigned pos = col < width ? position(ids, col) : UINT32_MAX;
    if (len > p.n && !t && !blockIdx.x) reject(err, HM_INVALID_ARGUMENT);
    if (ids && col < width && !(col % 8)) {
        unsigned b = ids[col / 8];
        if (b != UINT32_MAX && (b >= (len + 7) / 8 || (col && ids[col / 8 - 1] >= b)))
            reject(err, HM_INVALID_ARGUMENT);
    }
    bool allowed = pos < len && pos < p.n &&
                   (!p.candidates || p.candidates[size_t(r) * ((p.n + 7) / 8) + pos / 8]);
    const uint8_t *key = nullptr;
    if (allowed) {
        if (p.keys)
            key = p.keys + size_t(pos) * HM_KEY_BYTES;
        else {
            PageRow row;
            if (locate(p.pages, r, pos, row))
                key = p.pages.data + row.key;
            else
                reject(err, HM_INVALID_ARGUMENT);
        }
    }
    // Both waves see the same 16 columns. A partial tile still needs every
    // query fragment, even from lanes whose key fragment is zero.
    if (!__any(key != nullptr)) {
        if (!wave && !half && col < width) out[col] = -INFINITY;
        return;
    }
    float sum[8]{};
#pragma unroll
    for (unsigned b = 0; b < 4; b++) {
        Dot d{};
#pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned off = 16 * b + 8 * j;
            d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, fragment(q + off), true, key ? fragment(key + off) : Bytes{}, d, false);
        }
        float qs = scale(q[64 + b]), ks = key ? scale(key[64 + b]) : 0.f;
#pragma unroll
        for (unsigned i = 0; i < 8; i++)
            sum[i] += float(d[i]) * .25f * wmma_scale(qs, half, i) * ks;
    }
    float total = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        if (key && !isfinite(sum[i])) reject(err);
        total += fmaxf(sum[i], 0.f) * p.weights[r * 32 + wave * 16 + 2 * i + half];
    }
    total += exchange<16>(total);
    __shared__ float first[16];
    if (!wave && !half) first[l] = total;
    __syncthreads();
    if (wave && !half && col < width) {
        total += first[l];
        if (key && !isfinite(total)) reject(err);
        out[col] = key ? total : -INFINITY;
    }
}
// A 64-key slice never crosses a physical page (64 or 128 source rows).
// Keep the expanded signed IU8 fragments in LDS, shared by all query rows.
// Each pair of waves owns 16 columns and the original two groups of heads.
template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(MinWaves)))
void index_tile(hm_index p, auto... outputs) {
    // Omit the unused maxima argument on full compact tiles so the error
    // pointer loads together with the tail of the descriptor.
    static_assert(sizeof...(outputs) == (Compact && Rows == 16 ? 1 : 2));
    unsigned *targets[]{outputs...};
    unsigned *err = targets[sizeof...(outputs) - 1];
    static_assert(!Compact || !Emit);
    constexpr unsigned chunks = Compact ? 8 : 1, span = 64 / chunks;
    unsigned width = score_width(p.n, Compact);
    unsigned t = threadIdx.x, lane = t % 16, half = t / 16 % 2, group = t / 32 % 2;
    unsigned first = blockIdx.y * Rows, start = blockIdx.x * 64, rows = min(Rows, p.m - first);
    unsigned col = t / 64 * 16 + lane;
    __shared__ const uint8_t *base[Rows * chunks];
    __shared__ unsigned lengths[Rows * chunks];
    __shared__ Bytes key[8][64], query[2][8][32];
    __shared__ float ks[4][64], qs[2][4][32], weights[2][32], partial[2][Rows][64];
    if (t < rows * chunks) {
        unsigned row = first + t / chunks, len = p.lengths[row];
        if (len > p.n && !start) reject(err, HM_INVALID_ARGUMENT);
        unsigned pos = start;
        if constexpr (Compact) {
            auto *ids = p.candidate_ids + size_t(row) * HM_TOP_BLOCKS;
            unsigned i = start + t % chunks * span;
            pos = i < width ? position(ids, i) : UINT32_MAX;
            if (i < width) {
                unsigned b = ids[i / 8];
                if (b != UINT32_MAX && (b >= (len + 7) / 8 || (i && ids[i / 8 - 1] >= b)))
                    reject(err, HM_INVALID_ARGUMENT);
            }
        }
        len = min(len, p.n);
        lengths[t] = pos < len ? min(span, len - pos) : 0;
        const uint8_t *ptr = nullptr;
        if (lengths[t]) {
            if (p.keys)
                ptr = p.keys + size_t(pos) * HM_KEY_BYTES;
            else {
                PageRow page;
                if (locate(p.pages, row, pos, page))
                    ptr = p.pages.data + page.key;
                else {
                    reject(err, HM_INVALID_ARGUMENT);
                    lengths[t] = 0;
                }
            }
        }
        base[t] = ptr;
    }
    sync_lds();
    const uint8_t *cached = nullptr;
    unsigned slot = 0, cached_len = 0;
#pragma unroll 1
    for (unsigned r = 0; r < rows; ++r) {
        // Compact IDs are sorted and padded at the end. Compare physical
        // addresses per eight keys, since page maps can also vary by row.
        if (!base[r * chunks]) continue;
        unsigned k = t / 4, b = t % 4, chunk = r * chunks + k / span;
        auto *src = base[chunk];
        unsigned count = Compact ? lengths[chunk] : min(span, p.n - start);
        if constexpr (Compact) {
            if (r) sync_lds();
        }
        if (!src || src != cached || count > cached_len) {
            if constexpr (!Compact)
                if (cached) sync_lds();
            if (k % span < count) {
                auto *v = src + k % span * HM_KEY_BYTES;
                key[2 * b][k] = fragment(v + b * 16);
                key[2 * b + 1][k] = fragment(v + b * 16 + 8);
                ks[b][k] = scale(v[64 + b]);
            } else {
                key[2 * b][k] = key[2 * b + 1][k] = {};
                ks[b][k] = 0;
            }
            cached = src;
            cached_len = count;
        }
        unsigned h = t % 32, j = t / 32;
        auto *q = p.q + ((first + r) * 32 + h) * HM_KEY_BYTES;
        query[slot][j][h] = fragment(q + j * 8);
        if (j < 4) qs[slot][j][h] = scale(q[64 + j]);
        if (!j) weights[slot][h] = p.weights[(first + r) * 32 + h];
        sync_lds();
        unsigned head = group * 16;
        float sum[8]{};
#pragma unroll
        for (unsigned b = 0; b < 4; ++b) {
            Dot d{};
#pragma unroll
            for (unsigned f = 2 * b; f < 2 * b + 2; ++f)
                d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, query[slot][f][head + lane], true, key[f][col], d, false);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                sum[i] += float(d[i]) * .25f * qs[slot][b][head + 2 * i + half] * ks[b][col];
        }
        float total = 0;
        bool invalid = false;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            invalid |= !isfinite(sum[i]);
            total += fmaxf(sum[i], 0.f) * weights[slot][head + 2 * i + half];
        }
        if (invalid && col % span < lengths[r * chunks + col / span]) reject(err);
        if constexpr (Compact && Rows == 16)
            total += __shfl_xor(total, 16, 32);
        else
            total += exchange<16>(total);
        if (!half) partial[group][r][col] = total;
        slot ^= 1;
    }
    sync_lds();
    for (unsigned r = t / 64; r < rows; r += 4) {
        unsigned pos = start + t % 64;
        if constexpr (Compact && Rows == 16)
            if (pos >= width) continue;
        float total = -INFINITY;
        if (pos < width && base[r * chunks] && t % span < lengths[r * chunks + t % 64 / span]) {
            total = partial[1][r][t % 64] + partial[0][r][t % 64];
            if (!isfinite(total)) reject(err);
        }
        if (pos < width) p.logits[size_t(first + r) * width + pos] = total;
        if constexpr (Emit) {
            // All eight lanes participate even on the last short block.
            unsigned high = score_key(total);
            high = max(high, exchange<4>(high));
            high = max(high, exchange<2>(high));
            high = max(high, exchange<1>(high));
            if (!(pos % 8) && pos < width) {
                unsigned len = min(p.lengths[first + r], p.n);
                targets[0][size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                    emitted_key(high, pos / 8, len);
            }
        }
    }
}

// Per row: cutoff prefix, remaining rank, 256 bins per tile. Reuse bins
// for per-tile winner/tie counts after the last digit. For block selection
// cache one key per eight scores behind the (smaller) block histogram.
struct Selection {
    hm_selection p;
    unsigned width, tiles, stride, limit;
    const unsigned *precomputed;
    __device__ unsigned *state() const { return p.scratch + size_t(blockIdx.y) * stride; }
    __device__ unsigned *maxima() const { return state() + 2 + tiles * 256; }
    __device__ unsigned peak(unsigned i) const {
        return i < width ? precomputed[size_t(blockIdx.y) * width + i] : 0;
    }
    __device__ unsigned absolute(unsigned i) const {
        return position(
            p.candidate_ids ? p.candidate_ids + size_t(blockIdx.y) * HM_TOP_BLOCKS : nullptr, i);
    }
    __device__ unsigned token(unsigned i, unsigned *err) const {
        unsigned r = blockIdx.y, len = p.lengths[r];
        if (i >= width || absolute(i) >= len) return 0;
        unsigned k = score_key(p.logits[size_t(r) * width + i]);
        if (k != UINT32_MAX) return k;
        reject(err);
        return 0;
    }
    __device__ unsigned key(unsigned i, unsigned *err) const {
        if (i >= width) return 0;
        if (limit == HM_TOP_BLOCKS) return precomputed ? peak(i) : maxima()[i];
        return token(i, err);
    }
};

__global__ void block_maxima(Selection s) {
    unsigned i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= s.width) return;
    unsigned len = min(s.p.lengths[r], s.p.n);
    // The independent token pass rejects every reachable NaN and +infinity.
    s.maxima()[i] = block_key(s.p.logits + size_t(r) * s.p.n, i, len);
}

// Each wave owns consecutive groups of 32 positions. Short rows keep
// keys in VGPRs across all four digits. Items=0 streams a longer range.
template <unsigned Threads, unsigned Items, bool Blocks, bool Combined = false, bool Striped = false>
__global__ __launch_bounds__(Threads) void select_local(Selection s, unsigned *err) {
    constexpr unsigned waves = Threads / 32;
    static_assert(Threads * Items <= 16384 && Threads >= 256);
    static_assert(Items || (Combined && waves * HM_TOP_BLOCKS < 65536));
    static_assert(!Striped || (Combined && Threads == 256));
    unsigned t = threadIdx.x, wave = t / 32, lane = t % 32, r = blockIdx.y;
    bool blocks = Blocks || (Combined && blockIdx.x >= (Striped ? s.tiles : 1));
    unsigned stripe = 0, stripes = 1, first = 0;
    if constexpr (Striped) {
        first = blocks ? s.tiles : 0;
        stripe = blockIdx.x - first;
        stripes = blocks ? gridDim.x - first : s.tiles;
    }
    if constexpr (Combined) {
        if (blocks) {
            s.width = (s.p.n + 7) / 8;
            s.limit = HM_TOP_BLOCKS;
        }
    }
    unsigned threads = Threads * stripes;
    unsigned items = Items ? Items : (s.width + threads - 1) / threads;
    unsigned start = (stripe * waves + wave) * items * 32 + lane, len = s.p.lengths[r];
    if (!t && len > s.p.n) reject(err, HM_INVALID_ARGUMENT);
    constexpr unsigned cached_items = Items ? Items : 1;
    unsigned keys[cached_items];
    auto read = [&](unsigned i) {
        if constexpr (Combined) {
            if (blocks) return s.peak(i);
            if (i >= (s.width < len ? s.width : len)) return 0u;
            unsigned k = score_key(s.p.logits[size_t(r) * s.width + i]);
            if (k != UINT32_MAX) return k;
            reject(err);
            return 0u;
        }
        if constexpr (Blocks)
            return s.precomputed ? s.peak(i)
                                 : block_key(s.p.logits + size_t(r) * s.p.n, i, min(len, s.p.n));
        return s.token(i, err);
    };
    if constexpr (Items) {
#pragma unroll
        for (unsigned j = 0; j < Items; ++j) keys[j] = read(start + j * 32);
    }
    auto key = [&](unsigned j) {
        if constexpr (Items) {
            unsigned k = keys[j];
            // Keep predicate lifetimes local to a single histogram
            // update or ballot on the longest fully unrolled strip.
            if constexpr (Items == 64) asm volatile("" : "+v"(k) : : "memory");
            return k;
        }
        return read(start + j * 32);
    };
    __shared__ unsigned bins[waves][256], totals[waves], cutoff_key, remaining;
    unsigned prefix = 0, rank = s.width > s.limit ? s.limit : 0;
    for (int shift = 24; shift >= 0 && (Striped || rank); shift -= 8) {
        for (unsigned b = lane; b < 256; b += 32) bins[wave][b] = 0;
        sync_lds();
        if (rank) {
#pragma unroll cached_items
            for (unsigned j = 0; j < items; ++j) {
                unsigned k = key(j);
                if (matches(k, prefix, shift)) atomicAdd(&bins[wave][(k >> shift) & 255], 1u);
            }
        }
        sync_lds();
        unsigned suffix = 0, own = 0;
        if (t < 256) {
#pragma unroll
            for (unsigned w = 0; w < waves; ++w) own += bins[w][t];
            if constexpr (Striped) {
                // Alternate histogram slots so the next digit can start
                // while another workgroup still reads the previous one.
                unsigned slot = (shift / 8) % 2;
                auto *hist = s.state() + (slot * gridDim.x + first) * 256;
                hist[stripe * 256 + t] = own;
                cooperative_groups::this_grid().sync();
                // Completed rankings must still join every grid barrier.
                if (!rank) continue;
                own = 0;
                for (unsigned i = 0; i < stripes; ++i) own += hist[i * 256 + t];
            }
            suffix = scan_wave<true>(own, lane);
            if (!lane) totals[wave] = suffix;
        }
        sync_lds();
        if (t < 256) {
            for (unsigned w = wave + 1; w < 8; ++w) suffix += totals[w];
            unsigned above = suffix - own;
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
    unsigned count = 0;
    if constexpr (Items) {
#pragma unroll
        for (unsigned j = 0; j < Items; ++j) count += winner_count(keys[j], prefix);
        count += exchange<16>(count);
        count += exchange<8>(count);
        count += exchange<4>(count);
        count += exchange<2>(count);
        count += exchange<1>(count);
    } else {
        unsigned above = 0, ties = 0;
        for (unsigned j = 0; j < items; ++j) {
            unsigned k = key(j);
            above += __popc(__ballot(k > prefix));
            ties += __popc(__ballot(k && k == prefix));
        }
        count = wave_winners(above, ties, rank);
    }
    if (!lane) totals[wave] = count;
    sync_lds();
    unsigned prior = 0;
    for (unsigned w = 0; w < wave; ++w) prior += totals[w];
    if constexpr (Striped) {
        // The last digit reads slot zero. Reuse slot one for the number
        // of winners and ties in each contiguous strip, in position order.
        auto *counts = s.state() + gridDim.x * 256 + first;
        if (t == Threads - 32) counts[stripe] = prior + count;
        cooperative_groups::this_grid().sync();
        unsigned above = 0, ties = 0;
        for (unsigned i = 0; i < stripe; ++i) {
            unsigned total = counts[i];
            above += total & 65535;
            ties += total >> 16;
        }
        prior += wave_winners(above, ties, rank);
    }
    unsigned dst = kept_before(prior, rank), seen = prior >> 16, lower = (1u << lane) - 1;
    if (wave == waves - 1 && stripe + 1 == stripes) {
        for (unsigned i = kept_before(prior + count, rank) + lane; i < s.limit; i += 32) {
            if (blocks) {
                if (s.p.block_ids) s.p.block_ids[size_t(r) * HM_TOP_BLOCKS + i] = UINT32_MAX;
            } else
                s.p.positions[size_t(r) * HM_TOP_TOKENS + i] = -1;
        }
    }
#pragma unroll cached_items
    for (unsigned j = 0; j < items; ++j) {
        unsigned i = start + j * 32, k = key(j);
        bool tied = k && k == prefix;
        unsigned ties = __ballot(tied);
        bool keep = k > prefix || (tied && seen + __popc(ties & lower) < rank);
        unsigned picks = __ballot(keep), slot = dst + __popc(picks & lower);
        if (blocks) {
            if (i < s.width && s.p.blocks) s.p.blocks[size_t(r) * s.width + i] = keep;
            if (keep && s.p.block_ids) s.p.block_ids[size_t(r) * HM_TOP_BLOCKS + slot] = i;
        } else if (keep)
            s.p.positions[size_t(r) * HM_TOP_TOKENS + slot] = Combined ? i : s.absolute(i);
        seen += __popc(ties);
        dst += __popc(picks);
    }
}

__global__ void histogram(Selection s, unsigned shift, unsigned *err) {
    __shared__ unsigned bins[256];
    unsigned t = threadIdx.x, start = blockIdx.x * tile;
    unsigned *state = s.state();
    if (shift != 24 && !state[1]) return;
    unsigned prefix = shift == 24 ? 0 : state[0];
    if (!t && !blockIdx.x && s.p.lengths[blockIdx.y] > s.p.n) reject(err, HM_INVALID_ARGUMENT);
    bins[t] = 0;
    __syncthreads();
    for (unsigned j = t; j < tile; j += 256) {
        unsigned k = s.key(start + j, err);
        if (matches(k, prefix, shift)) atomicAdd(bins + ((k >> shift) & 255), 1u);
    }
    __syncthreads();
    state[2 + 256 * blockIdx.x + t] = bins[t];
}

__global__ void cutoff(Selection s, unsigned shift) {
    unsigned *state = s.state();
    unsigned rank = shift == 24 ? s.limit : state[1];
    if (!rank) return;
    unsigned t = threadIdx.x, count = 0;
    for (unsigned i = 0; i < s.tiles; ++i) count += state[2 + 256 * i + t];
    __shared__ unsigned suffix[256];
    unsigned prefix = shift == 24 ? 0 : state[0];
    for (unsigned step = 1; step < 256; step *= 2) {
        suffix[t] = count;
        __syncthreads();
        if (t + step < 256) count += suffix[t + step];
        __syncthreads();
    }
    suffix[t] = count;
    __syncthreads();
    unsigned above = t == 255 ? 0 : suffix[t + 1];
    if (above < rank && count >= rank) {
        auto next = select_bin(prefix | (t << shift), rank - above, count - above);
        state[0] = next.key;
        state[1] = next.rank;
    } else if (!t && count < rank) {
        // Fewer than k valid entries. Zero excludes padding and keeps all finite keys.
        state[0] = state[1] = 0;
    }
}

__global__ void count_tiles(Selection s, unsigned *err) {
    unsigned lane = threadIdx.x, *state = s.state(), threshold = state[0];
    unsigned above = 0, equal = 0;
    for (unsigned j = lane; j < tile; j += 32) {
        unsigned key = s.key(blockIdx.x * tile + j, err);
        above += __popc(__ballot(key > threshold));
        equal += __popc(__ballot(key && key == threshold));
    }
    if (!lane) {
        state[2 + 2 * blockIdx.x] = above;
        state[3 + 2 * blockIdx.x] = equal;
    }
}

__global__ void tile_offsets(Selection s) {
    unsigned *state = s.state(), lane = threadIdx.x, r = blockIdx.y;
    unsigned prior = 0, ties = 0;
    for (unsigned base = 0; base < s.tiles; base += 32) {
        unsigned i = base + lane, j = 2 + 2 * i;
        unsigned a = i < s.tiles ? state[j] : 0, b = i < s.tiles ? state[j + 1] : 0;
        unsigned x = a, y = b;
        for (unsigned d = 1; d < 32; d *= 2) {
            unsigned ax = __shfl_up(x, d, 32), by = __shfl_up(y, d, 32);
            if (lane >= d) {
                x += ax;
                y += by;
            }
        }
        if (i < s.tiles) {
            state[j] = prior + x - a + min(ties + y - b, state[1]);
            state[j + 1] = ties + y - b;
        }
        prior += __shfl(x, 31, 32);
        ties += __shfl(y, 31, 32);
    }
    for (unsigned i = prior + min(ties, state[1]) + lane; i < s.limit; i += 32) {
        if (s.limit == HM_TOP_TOKENS)
            s.p.positions[size_t(r) * HM_TOP_TOKENS + i] = -1;
        else if (s.p.block_ids)
            s.p.block_ids[size_t(r) * HM_TOP_BLOCKS + i] = UINT32_MAX;
    }
}

__global__ void scatter_tiles(Selection s, unsigned *err) {
    unsigned *state = s.state(), lane = threadIdx.x, r = blockIdx.y;
    unsigned threshold = state[0], rank = state[1], j = 2 + 2 * blockIdx.x;
    unsigned written = state[j], seen = state[j + 1], lower = (1u << lane) - 1;
    for (unsigned start = blockIdx.x * tile; start < (blockIdx.x + 1) * tile; start += 32) {
        unsigned i = start + lane, key = s.key(i, err);
        unsigned ties = __ballot(key && key == threshold);
        bool keep =
            key > threshold || (key && key == threshold && seen + __popc(ties & lower) < rank);
        unsigned picks = __ballot(keep);
        unsigned dst = written + __popc(picks & lower);
        if (s.limit == HM_TOP_BLOCKS) {
            if (i < s.width && s.p.blocks) s.p.blocks[size_t(r) * s.width + i] = keep;
            if (keep && s.p.block_ids) s.p.block_ids[size_t(r) * HM_TOP_BLOCKS + dst] = i;
        } else if (keep) {
            s.p.positions[size_t(r) * HM_TOP_TOKENS + dst] = s.absolute(i);
        }
        seen += __popc(ties);
        written += __popc(picks);
    }
}

unsigned tile_count(unsigned width) { return (width + tile - 1) / tile; }
unsigned row_words(unsigned n, bool compact) {
    unsigned width = score_width(n, compact), blocks = (n + 7) / 8;
    unsigned bins = tile_count(width) * 256;
    return 2 + (compact ? bins : std::max(bins, blocks + tile_count(blocks) * 256));
}

hm_status_t select_pass(hm_context c, hm_selection p, bool blocks, const unsigned *maxima = nullptr) {
    unsigned width = blocks ? (p.n + 7) / 8 : score_width(p.n, p.candidate_ids != nullptr);
    Selection s{p, width, tile_count(width), row_words(p.n, p.candidate_ids != nullptr),
                blocks ? unsigned(HM_TOP_BLOCKS) : unsigned(HM_TOP_TOKENS), maxima};
    dim3 grid(s.tiles, p.m), rows(1, p.m);
    if (width <= 16384) {
        auto local = [&]<bool Blocks>() {
            if (width <= 4096)
                select_local<256, 16, Blocks><<<rows, 256, 0, stream(c)>>>(s, c.device_error);
            else
                select_local<512, 32, Blocks><<<rows, 512, 0, stream(c)>>>(s, c.device_error);
            return launched();
        };
        return blocks ? local.template operator()<true>() : local.template operator()<false>();
    }
    if (blocks && !maxima) {
        block_maxima<<<dim3((width + 255) / 256, p.m), 256, 0, stream(c)>>>(s);
        if (launched() != HM_OK) return HM_HIP_ERROR;
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram<<<grid, 256, 0, stream(c)>>>(s, shift, c.device_error);
        if (launched() != HM_OK) return HM_HIP_ERROR;
        cutoff<<<rows, 256, 0, stream(c)>>>(s, shift);
        if (launched() != HM_OK) return HM_HIP_ERROR;
    }
    count_tiles<<<grid, 32, 0, stream(c)>>>(s, c.device_error);
    if (launched() != HM_OK) return HM_HIP_ERROR;
    tile_offsets<<<rows, 32, 0, stream(c)>>>(s);
    if (launched() != HM_OK) return HM_HIP_ERROR;
    scatter_tiles<<<grid, 32, 0, stream(c)>>>(s, c.device_error);
    return launched();
}
hm_status_t launch_index(hm_context c, hm_index p, unsigned *maxima, unsigned rows, bool waves10) {
    if (!valid(c) || !aligned(p.q, 2) || !aligned(p.weights, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.logits, 4) || !p.m || p.m > 65535 || !p.n || p.n > HM_CONTEXT_MAX ||
        (p.keys ? (!aligned(p.keys, 2) || p.pages.data)
                : (!valid_pages(p.pages) || p.n > HM_CONTEXT_MAX / ratio(p.pages))) ||
        (p.candidate_ids && (p.candidates || !aligned(p.candidate_ids, 4))))
        return HM_INVALID_ARGUMENT;
    unsigned width = score_width(p.n, p.candidate_ids != nullptr);
    if (maxima) {
        size_t bytes = size_t(p.m) * ((p.n + 7) / 8) * sizeof(unsigned);
        if (p.candidates || p.candidate_ids ||
            overlaps(maxima, bytes, p.logits, size_t(p.m) * p.n * sizeof(float)) ||
            overlaps(maxima, bytes, p.lengths, p.m * sizeof(unsigned)) ||
            overlaps(maxima, bytes, p.q, size_t(p.m) * 32 * HM_KEY_BYTES) ||
            overlaps(maxima, bytes, p.weights, size_t(p.m) * 32 * sizeof(float)) ||
            overlaps(maxima, bytes, p.keys, size_t(p.n) * HM_KEY_BYTES) ||
            overlaps(maxima, bytes, p.pages.data, size_t(p.pages.page_count) * HM_KV_PAGE_BYTES) ||
            overlaps(maxima, bytes, p.pages.table, size_t(p.pages.table_stride) * p.m * 4))
            return HM_INVALID_ARGUMENT;
    }
    if (rows == 1 || p.candidates || (p.candidate_ids && width < 512)) {
        index_iu8<<<dim3((width + 15) / 16, p.m), 64, 0, stream(c)>>>(p, c.device_error);
        return launched();
    }
    auto launch = [&]<unsigned Rows, unsigned MinWaves>() {
        dim3 grid((width + 63) / 64, (p.m + Rows - 1) / Rows);
        if (p.candidate_ids) {
            if constexpr (Rows == 16)
                index_tile<Rows, true, false, MinWaves><<<grid, 256, 0, stream(c)>>>(p, c.device_error);
            else
                index_tile<Rows, true, false, MinWaves>
                    <<<grid, 256, 0, stream(c)>>>(p, maxima, c.device_error);
        } else if (maxima)
            index_tile<Rows, false, true, MinWaves><<<grid, 256, 0, stream(c)>>>(p, maxima, c.device_error);
        else
            index_tile<Rows, false, false, MinWaves><<<grid, 256, 0, stream(c)>>>(p, maxima, c.device_error);
        return launched();
    };
    if (rows == 16) return launch.template operator()<16, 1>();
    if (rows == 4)
        return waves10 ? launch.template operator()<4, 10>() : launch.template operator()<4, 1>();
    return waves10 ? launch.template operator()<8, 10>() : launch.template operator()<8, 1>();
}

unsigned query_tile(unsigned m) {
    return m <= 4 ? 4 : m < 16 ? 8 : 16;
}
} // namespace

hm_status_t hm_index_iu8(hm_context c, hm_index p) {
    return launch_index(c, p, nullptr, p.m == 1 ? 1 : query_tile(p.m), true);
}
hm_status_t hm_index_iu8_with_maxima(hm_context c, hm_index p, unsigned *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return launch_index(c, p, maxima, query_tile(p.m), true);
}
hm_status_t hm::bench::index_rows(hm_context c, hm_index p, unsigned rows, bool waves10) {
    if (rows != 1 && rows != 4 && rows != 8) return HM_INVALID_ARGUMENT;
    return launch_index(c, p, nullptr, rows, waves10);
}
size_t hm_select_scratch_bytes(unsigned m, unsigned n, int compact) {
    if (!m || m > 65535 || !n || n > HM_CONTEXT_MAX) return 0;
    return size_t(m) * row_words(n, compact) * sizeof(unsigned);
}
static hm_status_t select_scores(hm_context c, hm_selection p, const unsigned *maxima,
                                 bool combined = true) {
    size_t bytes = hm_select_scratch_bytes(p.m, p.n, p.candidate_ids != nullptr);
    if (!bytes || !valid(c) || !aligned(p.logits, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.positions, 4) || !aligned(p.scratch, 4) || p.scratch_bytes < bytes ||
        (p.block_ids && !aligned(p.block_ids, 4)) ||
        (p.candidate_ids && (!aligned(p.candidate_ids, 4) || p.blocks || p.block_ids)))
        return HM_INVALID_ARGUMENT;
    if (maxima) {
        size_t blocks = size_t(p.m) * ((p.n + 7) / 8), size = blocks * sizeof(unsigned);
        if (p.candidate_ids || (!p.blocks && !p.block_ids) ||
            overlaps(maxima, size, p.scratch, p.scratch_bytes) ||
            overlaps(maxima, size, p.logits, size_t(p.m) * p.n * sizeof(float)) ||
            overlaps(maxima, size, p.lengths, size_t(p.m) * sizeof(unsigned)) ||
            overlaps(maxima, size, p.positions, size_t(p.m) * HM_TOP_TOKENS * sizeof(int)) ||
            overlaps(maxima, size, p.blocks, blocks) ||
            overlaps(maxima, size, p.block_ids, size_t(p.m) * HM_TOP_BLOCKS * sizeof(unsigned)))
            return HM_INVALID_ARGUMENT;
        // With emitted peaks the two rankings are independent. Long
        // rows share the resident grid when the batch is small.
        if (combined) {
            Selection s{p, p.n, 0, 0, HM_TOP_TOKENS, maxima};
            dim3 rows(2, p.m);
            if (p.n <= 4096)
                select_local<256, 16, false, true><<<rows, 256, 0, stream(c)>>>(s, c.device_error);
            else if (p.n <= 16384)
                select_local<512, 32, false, true><<<rows, 512, 0, stream(c)>>>(s, c.device_error);
            else {
                auto grid = selection_grid(p.m, p.n, HM_TARGET_WGPS, kSelectLocalCoopVgpr,
                                           kSelectLocalCoopLds);
                const unsigned max_blocks = max_cooperative_blocks(
                    kSelectLocalCoopVgpr, kSelectLocalCoopLds, 256u, HM_TARGET_WGPS);
                if (grid.tokens > 1 && uint64_t(grid.tokens + grid.blocks) * p.m <= max_blocks) {
                    s.tiles = grid.tokens;
                    s.stride = row_words(p.n, false);
                    void *args[] = {&s, &c.device_error};
                    auto kernel = grid.items == 16 ? select_local<256, 16, false, true, true>
                                : grid.items == 64 ? select_local<256, 64, false, true, true>
                                                   : select_local<256, 0, false, true, true>;
                    dim3 groups(grid.tokens + grid.blocks, p.m);
                    return hipLaunchCooperativeKernel(kernel, groups, dim3(256), args, 0, stream(c))
                                   == hipSuccess ? HM_OK : HM_HIP_ERROR;
                }
                select_local<512, 0, false, true><<<rows, 512, 0, stream(c)>>>(s, c.device_error);
            }
            return launched();
        }
    }
    auto status = select_pass(c, p, false);
    if (status != HM_OK || (!p.blocks && !p.block_ids)) return status;
    return select_pass(c, p, true, maxima);
}
hm_status_t hm_select_tiled(hm_context c, hm_selection p) {
    return select_scores(c, p, nullptr);
}
hm_status_t hm_select_tiled_with_maxima(hm_context c, hm_selection p, const unsigned *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return select_scores(c, p, maxima);
}
hm_status_t hm::bench::separate_selection(hm_context c, hm_selection p, const unsigned *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return select_scores(c, p, maxima, false);
}
