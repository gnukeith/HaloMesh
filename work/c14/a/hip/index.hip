#include "common.hpp"
#include "pages.hpp"
#include "selection.hpp"
#include "variants.hpp"
#include <algorithm>
#if defined(__HIPCC__) && defined(__AMDGCN__)
#if defined(__AMDGCN_WAVE_SIZE__) && (__AMDGCN_WAVE_SIZE__ != 32)
#error "index.hip requires wave32"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "index.hip requires wave32"
#endif
#endif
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
template <unsigned Rows, bool Compact, bool Emit, bool Shared>
__device__ __forceinline__ void index_tile_legacy(hm_index p, unsigned *targets[],
                                                  unsigned *err) {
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
                if (locate(p.pages, Shared ? 0u : row, pos, page))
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

// Dense 16-row tiles keep key fragments and their key scales in VGPRs across
// all rows, prefetch the next active row's query while the current row's WMMAs
// run, fuse logits and block maxima into the row pass, and fold the 0.25f
// un-scaling into the stored query scales. The shared partial buffer is
// double-buffered by query slot so one barrier per row covers both the group
// handoff and the next query slot.
template <bool Emit, bool Shared>
__device__ __forceinline__ void index_tile16_v2(hm_index p, unsigned *targets[],
                                                unsigned *err) {
    unsigned width = p.n;
    unsigned t = threadIdx.x, lane = t % 16, half = t / 16 % 2, group = t / 32 % 2;
    unsigned first = blockIdx.y * 16, start = blockIdx.x * 64, rows = min(16u, p.m - first);
    unsigned col = t / 64 * 16 + lane;
    unsigned h = t % 32, j = t / 32, k = t / 4, b = t % 4;
    unsigned qg = h / 16, qhalf = h % 2, qi = (h % 16) / 2;
    __shared__ const uint8_t *base[16];
    __shared__ unsigned lengths[16];
    __shared__ Bytes key[8][64], query[2][8][32];
    __shared__ float ks[4][64];
    __shared__ __align__(16) float qs[2][4][2][2][8];
    __shared__ __align__(16) float weights[2][2][2][8];
    __shared__ float partial[2][64];
    if (t < rows) {
        unsigned row = first + t, len = p.lengths[row];
        if (len > p.n && !start) reject(err, HM_INVALID_ARGUMENT);
        len = min(len, p.n);
        lengths[t] = start < len ? min(64u, len - start) : 0;
        const uint8_t *ptr = nullptr;
        if (lengths[t]) {
            if (p.keys)
                ptr = p.keys + size_t(start) * HM_KEY_BYTES;
            else {
                PageRow page;
                if (locate(p.pages, Shared ? 0u : row, start, page))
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
    // Inactive rows skip all query and key reads but still emit their masked
    // logits and maxima.
    if (group == 1 && !half) {
        unsigned pos = start + col;
        for (unsigned r = 0; r < rows; ++r) {
            if (base[r] || pos >= width) continue;
            p.logits[size_t(first + r) * width + pos] = -INFINITY;
            if constexpr (Emit) {
                if (!(col % 8)) {
                    unsigned len = min(p.lengths[first + r], p.n);
                    targets[0][size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                        emitted_key(0, pos / 8, len);
                }
            }
        }
    }
    unsigned r = 0;
    while (r < rows && !base[r]) ++r;
    if (r < rows) {
        const uint8_t *cached = base[r];
        unsigned cached_len = min(64u, p.n - start);
        if (k < cached_len) {
            auto *v = base[r] + k * HM_KEY_BYTES;
            key[2 * b][k] = fragment(v + b * 16);
            key[2 * b + 1][k] = fragment(v + b * 16 + 8);
            ks[b][k] = scale(v[64 + b]);
        } else {
            key[2 * b][k] = key[2 * b + 1][k] = {};
            ks[b][k] = 0;
        }
        auto *q = p.q + ((first + r) * 32 + h) * HM_KEY_BYTES;
        query[0][j][h] = fragment(q + j * 8);
        if (j < 4) qs[0][j][qg][qhalf][qi] = scale(q[64 + j]) * 0.25f;
        if (!j) weights[0][qg][qhalf][qi] = p.weights[(first + r) * 32 + h];
        sync_lds();
        Bytes key_reg[8];
        float ks_reg[4];
#pragma unroll
        for (unsigned f = 0; f < 8; ++f) key_reg[f] = key[f][col];
#pragma unroll
        for (unsigned kb = 0; kb < 4; ++kb) ks_reg[kb] = ks[kb][col];
        unsigned slot = 0;
        for (;;) {
            unsigned r_next = r + 1;
            while (r_next < rows && !base[r_next]) ++r_next;
            uint32_t qr0 = 0, qr1 = 0, qr2 = 0, qr3 = 0, qs_raw = 0;
            float w_raw = 0;
            if (r_next < rows) {
                auto *q_next = p.q + ((first + r_next) * 32 + h) * HM_KEY_BYTES;
                qr0 = load<uint16_t>(q_next + j * 8);
                qr1 = load<uint16_t>(q_next + j * 8 + 2);
                qr2 = load<uint16_t>(q_next + j * 8 + 4);
                qr3 = load<uint16_t>(q_next + j * 8 + 6);
                if (j < 4) qs_raw = load<uint8_t>(q_next + 64 + j);
                if (!j) w_raw = p.weights[(first + r_next) * 32 + h];
            }
            unsigned head = group * 16;
            float sum[8]{};
#pragma unroll
            for (unsigned g = 0; g < 4; ++g) {
                Dot d{};
#pragma unroll
                for (unsigned f = 2 * g; f < 2 * g + 2; ++f)
                    d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, query[slot][f][head + lane], true, key_reg[f], d, false);
                float ksb = ks_reg[g];
                float4 qlo = load<float4>(&qs[slot][g][group][half][0]);
                sum[0] += float(d[0]) * qlo.x * ksb;
                sum[1] += float(d[1]) * qlo.y * ksb;
                sum[2] += float(d[2]) * qlo.z * ksb;
                sum[3] += float(d[3]) * qlo.w * ksb;
                float4 qhi = load<float4>(&qs[slot][g][group][half][4]);
                sum[4] += float(d[4]) * qhi.x * ksb;
                sum[5] += float(d[5]) * qhi.y * ksb;
                sum[6] += float(d[6]) * qhi.z * ksb;
                sum[7] += float(d[7]) * qhi.w * ksb;
            }
            float total = 0;
            bool invalid = false;
            float4 wlo = load<float4>(&weights[slot][group][half][0]);
            invalid |= !isfinite(sum[0]);
            total += fmaxf(sum[0], 0.f) * wlo.x;
            invalid |= !isfinite(sum[1]);
            total += fmaxf(sum[1], 0.f) * wlo.y;
            invalid |= !isfinite(sum[2]);
            total += fmaxf(sum[2], 0.f) * wlo.z;
            invalid |= !isfinite(sum[3]);
            total += fmaxf(sum[3], 0.f) * wlo.w;
            float4 whi = load<float4>(&weights[slot][group][half][4]);
            invalid |= !isfinite(sum[4]);
            total += fmaxf(sum[4], 0.f) * whi.x;
            invalid |= !isfinite(sum[5]);
            total += fmaxf(sum[5], 0.f) * whi.y;
            invalid |= !isfinite(sum[6]);
            total += fmaxf(sum[6], 0.f) * whi.z;
            invalid |= !isfinite(sum[7]);
            total += fmaxf(sum[7], 0.f) * whi.w;
            if (invalid && col < lengths[r]) reject(err);
            total += exchange<16>(total);
            if (!half && group == 0) partial[slot][col] = total;
            if (r_next < rows) {
                Bytes packed;
                packed[0] = index_bytes(qr0);
                packed[1] = index_bytes(qr1);
                packed[2] = index_bytes(qr2);
                packed[3] = index_bytes(qr3);
                query[slot ^ 1][j][h] = packed;
                if (j < 4) qs[slot ^ 1][j][qg][qhalf][qi] = scale(qs_raw) * 0.25f;
                if (!j) weights[slot ^ 1][qg][qhalf][qi] = w_raw;
            }
            sync_lds();
            if (group == 1 && !half) {
                unsigned pos = start + col;
                float out = -INFINITY;
                if (pos < width && col < lengths[r]) {
                    out = total + partial[slot][col];
                    if (!isfinite(out)) reject(err);
                }
                if (pos < width) p.logits[size_t(first + r) * width + pos] = out;
                if constexpr (Emit) {
                    unsigned high = score_key(out);
                    high = max(high, exchange<4>(high));
                    high = max(high, exchange<2>(high));
                    high = max(high, exchange<1>(high));
                    if (!(col % 8) && pos < width) {
                        unsigned len = min(p.lengths[first + r], p.n);
                        targets[0][size_t(first + r) * ((width + 7) / 8) + pos / 8] =
                            emitted_key(high, pos / 8, len);
                    }
                }
            }
            if (r_next >= rows) break;
            auto *src = base[r_next];
            unsigned count = min(64u, p.n - start);
            if (src != cached || count > cached_len) {
                if (k < count) {
                    auto *v = src + k * HM_KEY_BYTES;
                    key[2 * b][k] = fragment(v + b * 16);
                    key[2 * b + 1][k] = fragment(v + b * 16 + 8);
                    ks[b][k] = scale(v[64 + b]);
                } else {
                    key[2 * b][k] = key[2 * b + 1][k] = {};
                    ks[b][k] = 0;
                }
                cached = src;
                cached_len = count;
                sync_lds();
#pragma unroll
                for (unsigned f = 0; f < 8; ++f) key_reg[f] = key[f][col];
#pragma unroll
                for (unsigned kb = 0; kb < 4; ++kb) ks_reg[kb] = ks[kb][col];
            }
            slot ^= 1;
            r = r_next;
        }
    }
}

template <unsigned Rows, bool Compact, bool Emit, unsigned MinWaves, bool Shared = false>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(MinWaves)))
void index_tile(hm_index p, auto... outputs) {
    // Omit the unused maxima argument on full compact tiles so the error
    // pointer loads together with the tail of the descriptor.
    static_assert(sizeof...(outputs) == (Compact && Rows == 16 ? 1 : 2));
    unsigned *targets[]{outputs...};
    unsigned *err = targets[sizeof...(outputs) - 1];
    static_assert(!Compact || !Emit);
    if constexpr (Rows == 16 && !Compact)
        index_tile16_v2<Emit, Shared>(p, targets, err);
    else
        index_tile_legacy<Rows, Compact, Emit, Shared>(p, targets, err);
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
template <unsigned Threads, unsigned Items, bool Blocks, bool Combined = false>
__global__ __launch_bounds__(Threads) void select_local(Selection s, unsigned *err) {
    constexpr unsigned waves = Threads / 32;
    static_assert(Threads * Items <= 16384 && Threads >= 256);
    static_assert(Items || (Combined && waves * HM_TOP_BLOCKS < 65536));
    unsigned t = threadIdx.x, wave = t / 32, lane = t % 32, r = blockIdx.y;
    bool blocks = Blocks || (Combined && blockIdx.x >= 1);
    if constexpr (Combined) {
        if (blocks) {
            s.width = (s.p.n + 7) / 8;
            s.limit = HM_TOP_BLOCKS;
        }
    }
    unsigned items = Items ? Items : (s.width + Threads - 1) / Threads;
    unsigned start = wave * items * 32 + lane, len = s.p.lengths[r];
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
        if constexpr (Items) return keys[j];
        return read(start + j * 32);
    };
    __shared__ unsigned bins[waves][256], totals[waves], cutoff_key, remaining;
    unsigned prefix = 0, rank = s.width > s.limit ? s.limit : 0;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        for (unsigned b = lane; b < 256; b += 32) bins[wave][b] = 0;
        sync_lds();
#pragma unroll cached_items
        for (unsigned j = 0; j < items; ++j) {
            unsigned k = key(j);
            if (matches(k, prefix, shift)) atomicAdd(&bins[wave][(k >> shift) & 255], 1u);
        }
        sync_lds();
        unsigned suffix = 0, own = 0;
        if (t < 256) {
#pragma unroll
            for (unsigned w = 0; w < waves; ++w) own += bins[w][t];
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
    unsigned dst = kept_before(prior, rank), seen = prior >> 16, lower = (1u << lane) - 1;
    if (wave == waves - 1) {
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
template <bool Shared = false>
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
            overlaps(maxima, bytes, p.pages.table, size_t(p.pages.table_stride) * (Shared ? 1u : p.m) * 4))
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
            index_tile<Rows, false, true, MinWaves, Shared>
                <<<grid, 256, 0, stream(c)>>>(p, maxima, c.device_error);
        else
            index_tile<Rows, false, false, MinWaves><<<grid, 256, 0, stream(c)>>>(p, maxima, c.device_error);
        return launched();
    };
    if (rows == 16) return launch.template operator()<16, 1>();
    if (rows == 4)
        return waves10 ? launch.template operator()<4, 10>() : launch.template operator()<4, 1>();
    return waves10 ? launch.template operator()<8, 10>() : launch.template operator()<8, 1>();
}

unsigned query_tile(unsigned m, bool compact) {
    if (!compact) return m <= 4 ? 4 : m <= 8 ? 8 : 16;
    return m <= 4 ? 4 : m < 16 ? 8 : 16;
}
} // namespace

hm_status_t hm_index_iu8(hm_context c, hm_index p) {
    return launch_index(c, p, nullptr, p.m == 1 ? 1 : query_tile(p.m, p.candidate_ids != nullptr),
                        true);
}
hm_status_t hm_index_iu8_with_maxima(hm_context c, hm_index p, unsigned *maxima) {
    if (!aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return launch_index(c, p, maxima, query_tile(p.m, p.candidate_ids != nullptr), true);
}
hm_status_t hm_index_iu8_shared_with_maxima(hm_context c, hm_index p, uint32_t *maxima) {
    if (p.keys || p.candidates || p.candidate_ids || !aligned(maxima, 4)) return HM_INVALID_ARGUMENT;
    return launch_index<true>(c, p, maxima, query_tile(p.m, false), true);
}
hm_status_t hm::bench::index_rows(hm_context c, hm_index p, unsigned rows, bool waves10) {
    if (rows != 1 && rows != 4 && rows != 8) return HM_INVALID_ARGUMENT;
    return launch_index(c, p, nullptr, rows, waves10);
}
size_t hm_select_scratch_bytes(unsigned m, unsigned n, int compact) {
    if (!m || m > 65535 || !n || n > HM_CONTEXT_MAX) return 0;
    return size_t(m) * row_words(n, compact) * sizeof(unsigned);
}

// One CTA per row ranks the top 2048 emitted block peaks, shortlists 513
// blocks, then ranks their at most 4104 logits. Emitted peaks pin the newest
// reachable block, so the shortlist always contains it. Invalid peaks or
// reachable nonfinite logits fall back to a full dense scan for exact
// diagnostics. All inter-wave state is 44,120 B of static LDS.
constexpr unsigned shortlist_blocks = HM_TOP_TOKENS + 1;
constexpr unsigned shortlist_keys = shortlist_blocks * 8;
constexpr unsigned shortlist_threads = 256;
constexpr unsigned shortlist_waves = shortlist_threads / 32;
struct ShortlistShared {
    unsigned bins[shortlist_waves][256];
    unsigned sel_key[HM_TOP_BLOCKS];
    unsigned sel_id[HM_TOP_BLOCKS];
    unsigned short_blocks[shortlist_blocks];
    unsigned cand_key[shortlist_keys];
    unsigned own[256];
    unsigned totals[shortlist_waves];
    unsigned state[4];
    unsigned bad;
};
static_assert(sizeof(ShortlistShared) == 44120u, "shortlist LDS layout changed");

template <class KeyAt>
__device__ __forceinline__ Cutoff shortlist_cutoff(ShortlistShared &sh, unsigned width,
                                                    unsigned limit, KeyAt key_at) {
    const unsigned t = threadIdx.x, wave = t >> 5;
    const unsigned items = (width + shortlist_threads - 1) / shortlist_threads;
    const unsigned start = wave * items * 32u + (t & 31u);
    unsigned prefix = 0, rank = width > limit ? limit : 0;
    for (int sh_i = 24; sh_i >= 0 && rank; sh_i -= 8) {
        const unsigned shift = static_cast<unsigned>(sh_i);
        for (unsigned i = t; i < shortlist_waves * 256u; i += shortlist_threads)
            sh.bins[i >> 8][i & 255u] = 0;
        sync_lds();
        for (unsigned j = 0; j < items; ++j) {
            const unsigned i = start + (j << 5);
            if (i < width) {
                const unsigned k = key_at(i);
                if (matches(k, prefix, shift))
                    atomicAdd(&sh.bins[wave][(k >> shift) & 255u], 1u);
            }
        }
        sync_lds();
        unsigned own = 0;
        for (unsigned w = 0; w < shortlist_waves; ++w) own += sh.bins[w][t];
        sh.own[t] = own;
        sync_lds();
        if (t == 0) {
            unsigned acc = 0, key = 0, next_rank = 0;
            bool found = false;
            for (int bin = 255; bin >= 0; --bin) {
                const unsigned count = sh.own[bin];
                if (acc + count >= rank) {
                    auto next = select_bin(prefix | (static_cast<unsigned>(bin) << shift),
                                           rank - acc, count);
                    key = next.key;
                    next_rank = next.rank;
                    found = true;
                    break;
                }
                acc += count;
            }
            if (!found) key = next_rank = 0;
            sh.state[0] = key;
            sh.state[1] = next_rank;
        }
        sync_lds();
        prefix = sh.state[0];
        rank = sh.state[1];
    }
    return {prefix, rank};
}

template <class KeyAt, class Emit>
__device__ __forceinline__ unsigned shortlist_scatter(ShortlistShared &sh, unsigned width,
                                                       Cutoff cutoff, KeyAt key_at, Emit emit,
                                                       uint8_t *block_mask = nullptr) {
    const unsigned t = threadIdx.x, wave = t >> 5, lane = t & 31u;
    const unsigned prefix = cutoff.key, rank = cutoff.rank;
    const unsigned items = (width + shortlist_threads - 1) / shortlist_threads;
    const unsigned start = wave * items * 32u + lane;
    unsigned above = 0, ties = 0;
    for (unsigned j = 0; j < items; ++j) {
        const unsigned i = start + (j << 5);
        const unsigned k = i < width ? key_at(i) : 0u;
        above += __popc(static_cast<unsigned>(__ballot(k > prefix)));
        ties += __popc(static_cast<unsigned>(__ballot(k && k == prefix)));
    }
    if (lane == 0) sh.totals[wave] = wave_winners(above, ties, rank);
    sync_lds();
    unsigned prior = 0, packed_total = 0;
    for (unsigned w = 0; w < wave; ++w) prior += sh.totals[w];
    for (unsigned w = 0; w < shortlist_waves; ++w) packed_total += sh.totals[w];
    const unsigned total = kept_before(packed_total, rank);
    unsigned dst = kept_before(prior, rank), seen = prior >> 16;
    const unsigned lower = (1u << lane) - 1u;
    for (unsigned j = 0; j < items; ++j) {
        const unsigned i = start + (j << 5);
        const unsigned k = i < width ? key_at(i) : 0u;
        const bool tied = k && k == prefix;
        const unsigned ties_mask = static_cast<unsigned>(__ballot(tied));
        const bool keep = k > prefix || (tied && seen + __popc(ties_mask & lower) < rank);
        const unsigned picks = static_cast<unsigned>(__ballot(keep));
        const unsigned slot = dst + __popc(picks & lower);
        if (block_mask && i < width) block_mask[i] = static_cast<uint8_t>(keep);
        if (keep && i < width) emit(slot, i, k);
        seen += __popc(ties_mask);
        dst += __popc(picks);
    }
    sync_lds();
    return total;
}

__global__ __launch_bounds__(shortlist_threads) void index_513_shortlist_kernel(
    const float *scores, unsigned n, const unsigned *lengths, const unsigned *peaks,
    int32_t *positions, uint8_t *blocks, unsigned *block_ids, unsigned *err, unsigned m) {
    const unsigned r = blockIdx.x;
    if (r >= m) return;
    __shared__ ShortlistShared sh;
    const unsigned t = threadIdx.x;
    const unsigned len = lengths[r], eff = len < n ? len : n;
    const unsigned width = (n + 7) / 8;
    const unsigned pin = eff ? (eff - 1) / 8 : UINT32_MAX;
    const float *row_scores = scores + size_t(r) * n;
    const unsigned *row_peaks = peaks + size_t(r) * width;
    int32_t *row_pos = positions + size_t(r) * HM_TOP_TOKENS;
    uint8_t *row_mask = blocks ? blocks + size_t(r) * width : nullptr;
    unsigned *row_blocks = block_ids ? block_ids + size_t(r) * HM_TOP_BLOCKS : nullptr;
    if (t == 0) {
        sh.bad = 0;
        if (len > n) reject(err, HM_INVALID_ARGUMENT);
    }
    sync_lds();

    auto peak_at = [&](unsigned i) { return row_peaks[i]; };
    const Cutoff block_cutoff = shortlist_cutoff(sh, width, HM_TOP_BLOCKS, peak_at);
    const unsigned sel_count = shortlist_scatter(
        sh, width, block_cutoff, peak_at,
        [&](unsigned slot, unsigned i, unsigned key) {
            if (row_blocks) row_blocks[slot] = i;
            sh.sel_key[slot] = key;
            sh.sel_id[slot] = i;
            if (key == UINT32_MAX && i != pin) atomicCAS(&sh.bad, 0u, 1u);
        },
        row_mask);
    if (row_blocks)
        for (unsigned i = sel_count + t; i < HM_TOP_BLOCKS; i += shortlist_threads)
            row_blocks[i] = UINT32_MAX;
    sync_lds();

    bool local_done = false;
    if (!sh.bad) {
        auto sel_at = [&](unsigned i) { return sh.sel_key[i]; };
        const Cutoff short_cutoff = shortlist_cutoff(sh, sel_count, shortlist_blocks, sel_at);
        const unsigned short_count = shortlist_scatter(
            sh, sel_count, short_cutoff, sel_at,
            [&](unsigned slot, unsigned i, unsigned) { sh.short_blocks[slot] = sh.sel_id[i]; });
        if (eff > 0 && short_count > 0) {
            if (sh.short_blocks[short_count - 1] == pin) {
                const unsigned full_blocks = short_count - 1;
                const unsigned last_span = eff - pin * 8;
                const unsigned cand_count = full_blocks * 8 + last_span;
                for (unsigned idx = t; idx < cand_count; idx += shortlist_threads) {
                    const unsigned slot = idx < full_blocks * 8 ? (idx >> 3) : full_blocks;
                    const unsigned j = idx - slot * 8;
                    const unsigned token = sh.short_blocks[slot] * 8 + j;
                    unsigned k = score_key(row_scores[token]);
                    if (k == UINT32_MAX) {
                        atomicCAS(&sh.bad, 0u, 1u);
                        k = 0;
                    }
                    sh.cand_key[idx] = k;
                }
                sync_lds();
                if (!sh.bad) {
                    auto cand_at = [&](unsigned i) { return sh.cand_key[i]; };
                    const Cutoff token_cutoff =
                        shortlist_cutoff(sh, cand_count, HM_TOP_TOKENS, cand_at);
                    const unsigned picked = shortlist_scatter(
                        sh, cand_count, token_cutoff, cand_at,
                        [&](unsigned slot, unsigned i, unsigned) {
                            const unsigned bslot = i < full_blocks * 8 ? (i >> 3) : full_blocks;
                            const unsigned j = i - bslot * 8;
                            row_pos[slot] =
                                static_cast<int32_t>(sh.short_blocks[bslot] * 8 + j);
                        });
                    for (unsigned i = picked + t; i < HM_TOP_TOKENS; i += shortlist_threads)
                        row_pos[i] = -1;
                    local_done = true;
                }
            }
        } else {
            for (unsigned i = t; i < HM_TOP_TOKENS; i += shortlist_threads) row_pos[i] = -1;
            local_done = true;
        }
    }
    if (local_done) return;

    if (t == 0) reject(err, HM_NONFINITE);
    sync_lds();
    auto full_key = [&](unsigned i) {
        if (i >= eff) return 0u;
        const unsigned k = score_key(row_scores[i]);
        if (k != UINT32_MAX) return k;
        reject(err, HM_NONFINITE);
        return 0u;
    };
    const Cutoff token_cutoff = shortlist_cutoff(sh, n, HM_TOP_TOKENS, full_key);
    const unsigned picked = shortlist_scatter(
        sh, n, token_cutoff, full_key,
        [&](unsigned slot, unsigned i, unsigned) { row_pos[slot] = static_cast<int32_t>(i); });
    for (unsigned i = picked + t; i < HM_TOP_TOKENS; i += shortlist_threads) row_pos[i] = -1;
}

hm_status_t launch_shortlist(hm_context c, hm_selection p, const unsigned *maxima) {
    index_513_shortlist_kernel<<<dim3(p.m), shortlist_threads, 0, stream(c)>>>(
        p.logits, p.n, p.lengths, maxima, p.positions, p.blocks, p.block_ids, c.device_error, p.m);
    return launched();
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
        // With emitted peaks the two rankings are independent. Use the
        // single-CTA 513-block shortlist where silicon calibration beats
        // select_local, covering block_ids-only, mask-only and combined
        // outputs in one launch without scratch. Always dispatch non-cooperative
        // kernels so concurrent HIP streams (DualPipe prefill) can never
        // deadlock the gfx1151 cooperative queue against LDS-heavy kernels.
        // Streaming select_local<512, 0> wins up to 40K or when rows fill
        // enough WGPs to avoid single-WGP bottlenecks: >=40% WGPs (M>=4)
        // through 65K+512, >=60% WGPs (M>=6) through 131K+512, and >=100% WGPs
        // (M>=10) at any context length.
        if (combined && (p.block_ids || p.blocks) && shortlist_selection(p.m, p.n))
            return launch_shortlist(c, p, maxima);
        if (combined &&
            (p.n <= 40960u ||
             (p.n <= 65536u + HM_TOP_TOKENS && 5u * p.m >= HM_TARGET_WGPS) ||
             (p.n <= 131072u + HM_TOP_TOKENS && 10u * p.m >= 3u * HM_TARGET_WGPS) ||
             2u * p.m >= HM_TARGET_WGPS)) {
            Selection s{p, p.n, 0, 0, HM_TOP_TOKENS, maxima};
            dim3 rows(2, p.m);
            if (p.n <= 4096)
                select_local<256, 16, false, true><<<rows, 256, 0, stream(c)>>>(s, c.device_error);
            else if (p.n <= 16384)
                select_local<512, 32, false, true><<<rows, 512, 0, stream(c)>>>(s, c.device_error);
            else
                select_local<512, 0, false, true><<<rows, 512, 0, stream(c)>>>(s, c.device_error);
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
