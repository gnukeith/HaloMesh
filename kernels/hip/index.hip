#include "common.hpp"
#include "pages.hpp"
#include "selection.hpp"
#include <algorithm>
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
__global__ void index_iu8(hm_index p, unsigned *err) {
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
            sum[i] += float(d[i]) * .25f * __shfl(qs, 2 * i + half, 32) * ks;
    }
    float total = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        if (key && !isfinite(sum[i])) reject(err);
        total += fmaxf(sum[i], 0.f) * p.weights[r * 32 + wave * 16 + 2 * i + half];
    }
    total += __shfl_xor(total, 16, 32);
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
template <bool Compact>
__device__ __forceinline__ void index_tile(hm_index p, unsigned *err) {
    constexpr unsigned chunks = Compact ? 8 : 1, span = 64 / chunks;
    unsigned width = score_width(p.n, Compact);
    unsigned t = threadIdx.x, lane = t % 16, half = t / 16 % 2, group = t / 32 % 2;
    unsigned first = blockIdx.y * 16, start = blockIdx.x * 64, rows = min(16u, p.m - first);
    unsigned col = t / 64 * 16 + lane;
    __shared__ const uint8_t *base[16 * chunks];
    __shared__ unsigned lengths[16 * chunks];
    __shared__ Bytes key[8][64], query[2][8][32];
    __shared__ float ks[4][64], qs[2][4][32], weights[2][32], partial[2][16][64];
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
        total += __shfl_xor(total, 16, 32);
        if (!half) partial[group][r][col] = total;
        slot ^= 1;
    }
    sync_lds();
    for (unsigned r = t / 64; r < rows; r += 4) {
        unsigned pos = start + t % 64;
        if (pos >= width) continue;
        float total = -INFINITY;
        if (base[r * chunks] && t % span < lengths[r * chunks + t % 64 / span]) {
            total = partial[1][r][t % 64] + partial[0][r][t % 64];
            if (!isfinite(total)) reject(err);
        }
        p.logits[size_t(first + r) * width + pos] = total;
    }
}
__global__ __launch_bounds__(256) void index_iu8_tiled(hm_index p, unsigned *err) {
    index_tile<false>(p, err);
}
__global__ __launch_bounds__(256) void index_iu8_tiled_compact(hm_index p, unsigned *err) {
    index_tile<true>(p, err);
}

// Per row: cutoff prefix, remaining rank, 256 bins per tile. Reuse bins
// for per-tile winner/tie counts after the last digit. For block selection
// cache one key per eight scores behind the (smaller) block histogram.
struct Selection {
    hm_selection p;
    unsigned width, tiles, stride, limit;
    __device__ unsigned *state() const { return p.scratch + size_t(blockIdx.y) * stride; }
    __device__ unsigned *maxima() const { return state() + 2 + tiles * 256; }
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
        return limit == HM_TOP_BLOCKS ? maxima()[i] : token(i, err);
    }
};

__global__ void block_maxima(Selection s) {
    unsigned i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= s.width) return;
    unsigned len = min(s.p.lengths[r], s.p.n);
    // The independent token pass rejects every reachable NaN and +infinity.
    s.maxima()[i] = block_key(s.p.logits + size_t(r) * s.p.n, i, len);
}

// Each wave owns consecutive groups of 32 positions. Keep keys in VGPRs
// across the four digits, and only exchange histograms and counts via LDS.
template <unsigned Threads, unsigned Items, bool Blocks>
__global__ __launch_bounds__(Threads) void select_local(Selection s, unsigned *err) {
    constexpr unsigned waves = Threads / 32;
    static_assert(Threads * Items <= 16384 && Threads >= 256);
    unsigned t = threadIdx.x, wave = t / 32, lane = t % 32, r = blockIdx.y;
    unsigned start = wave * Items * 32 + lane, len = s.p.lengths[r];
    if (!t && len > s.p.n) reject(err, HM_INVALID_ARGUMENT);
    unsigned keys[Items];
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        unsigned i = start + j * 32;
        if constexpr (Blocks)
            keys[j] = block_key(s.p.logits + size_t(r) * s.p.n, i, min(len, s.p.n));
        else
            keys[j] = s.token(i, err);
    }
    __shared__ unsigned bins[waves][256], totals[waves], cutoff_key, remaining;
    unsigned prefix = 0, rank = s.width > s.limit ? s.limit : 0;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        for (unsigned b = lane; b < 256; b += 32) bins[wave][b] = 0;
        sync_lds();
#pragma unroll
        for (unsigned j = 0; j < Items; ++j) {
            unsigned k = keys[j];
            if (matches(k, prefix, shift)) atomicAdd(&bins[wave][(k >> shift) & 255], 1u);
        }
        sync_lds();
        unsigned suffix = 0, own = 0;
        if (t < 256) {
#pragma unroll
            for (unsigned w = 0; w < waves; ++w) own += bins[w][t];
            suffix = own;
#pragma unroll
            for (unsigned d = 1; d < 32; d *= 2) {
                unsigned v = __shfl_down(suffix, d, 32);
                if (lane + d < 32) suffix += v;
            }
            if (!lane) totals[wave] = suffix;
        }
        sync_lds();
        if (t < 256) {
            for (unsigned w = wave + 1; w < 8; ++w) suffix += totals[w];
            unsigned above = suffix - own;
            if (above < rank && suffix >= rank) {
                cutoff_key = prefix | (t << shift);
                remaining = rank - above;
            } else if (!t && suffix < rank) {
                cutoff_key = remaining = 0;
            }
        }
        sync_lds();
        prefix = cutoff_key;
        rank = remaining;
    }
    unsigned count = 0;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) count += winner_count(keys[j], prefix);
#pragma unroll
    for (unsigned d = 16; d; d >>= 1) count += __shfl_xor(count, d, 32);
    if (!lane) totals[wave] = count;
    sync_lds();
    unsigned prior = 0;
    for (unsigned w = 0; w < wave; ++w) prior += totals[w];
    unsigned dst = kept_before(prior, rank), seen = prior >> 16, lower = (1u << lane) - 1;
    if (wave == waves - 1) {
        for (unsigned i = kept_before(prior + count, rank) + lane; i < s.limit; i += 32) {
            if constexpr (Blocks) {
                if (s.p.block_ids) s.p.block_ids[size_t(r) * HM_TOP_BLOCKS + i] = UINT32_MAX;
            } else
                s.p.positions[size_t(r) * HM_TOP_TOKENS + i] = -1;
        }
    }
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
        unsigned i = start + j * 32, k = keys[j];
        bool tied = k && k == prefix;
        unsigned ties = __ballot(tied);
        bool keep = k > prefix || (tied && seen + __popc(ties & lower) < rank);
        unsigned picks = __ballot(keep), slot = dst + __popc(picks & lower);
        if constexpr (Blocks) {
            if (i < s.width && s.p.blocks) s.p.blocks[size_t(r) * s.width + i] = keep;
            if (keep && s.p.block_ids) s.p.block_ids[size_t(r) * HM_TOP_BLOCKS + slot] = i;
        } else if (keep)
            s.p.positions[size_t(r) * HM_TOP_TOKENS + slot] = s.absolute(i);
        seen += __popc(ties);
        dst += __popc(picks);
    }
}

__global__ void histogram(Selection s, unsigned shift, unsigned *err) {
    __shared__ unsigned bins[256];
    unsigned t = threadIdx.x, start = blockIdx.x * tile;
    unsigned *state = s.state();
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
    unsigned t = threadIdx.x, count = 0;
    for (unsigned i = 0; i < s.tiles; ++i) count += state[2 + 256 * i + t];
    __shared__ unsigned suffix[256];
    unsigned rank = shift == 24 ? s.limit : state[1];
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
        state[0] = prefix | (t << shift);
        state[1] = rank - above;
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

hm_status_t select_pass(hm_context c, hm_selection p, bool blocks) {
    unsigned width = blocks ? (p.n + 7) / 8 : score_width(p.n, p.candidate_ids != nullptr);
    Selection s{p, width, tile_count(width), row_words(p.n, p.candidate_ids != nullptr),
                blocks ? unsigned(HM_TOP_BLOCKS) : unsigned(HM_TOP_TOKENS)};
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
    if (blocks) {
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
} // namespace

hm_status_t hm_index_iu8(hm_context c, hm_index p) {
    if (!valid(c) || !aligned(p.q, 2) || !aligned(p.weights, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.logits, 4) || !p.m || p.m > 65535 || !p.n || p.n > HM_CONTEXT_MAX ||
        (p.keys ? (!aligned(p.keys, 2) || p.pages.data)
                : (!valid_pages(p.pages) || p.n > HM_CONTEXT_MAX / ratio(p.pages))) ||
        (p.candidate_ids && (p.candidates || !aligned(p.candidate_ids, 4))))
        return HM_INVALID_ARGUMENT;
    unsigned width = score_width(p.n, p.candidate_ids != nullptr);
    if (p.m >= 16 && !p.candidates && (!p.candidate_ids || width >= 512)) {
        dim3 grid((width + 63) / 64, (p.m + 15) / 16);
        if (p.candidate_ids)
            index_iu8_tiled_compact<<<grid, 256, 0, stream(c)>>>(p, c.device_error);
        else
            index_iu8_tiled<<<grid, 256, 0, stream(c)>>>(p, c.device_error);
        return launched();
    }
    index_iu8<<<dim3((width + 15) / 16, p.m), 64, 0, stream(c)>>>(p, c.device_error);
    return launched();
}
size_t hm_select_scratch_bytes(unsigned m, unsigned n, int compact) {
    if (!m || m > 65535 || !n || n > HM_CONTEXT_MAX) return 0;
    return size_t(m) * row_words(n, compact) * sizeof(unsigned);
}
hm_status_t hm_select_tiled(hm_context c, hm_selection p) {
    size_t bytes = hm_select_scratch_bytes(p.m, p.n, p.candidate_ids != nullptr);
    if (!bytes || !valid(c) || !aligned(p.logits, 4) || !aligned(p.lengths, 4) ||
        !aligned(p.positions, 4) || !aligned(p.scratch, 4) || p.scratch_bytes < bytes ||
        (p.block_ids && !aligned(p.block_ids, 4)) ||
        (p.candidate_ids && (!aligned(p.candidate_ids, 4) || p.blocks || p.block_ids)))
        return HM_INVALID_ARGUMENT;
    auto status = select_pass(c, p, false);
    if (status != HM_OK || (!p.blocks && !p.block_ids)) return status;
    return select_pass(c, p, true);
}
