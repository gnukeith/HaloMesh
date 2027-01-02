// gfx1151 wave32 HIP kernels for Track 4 Stage-1:
// 1. Arm A contiguous G block-max vs Arm B single-owner paged G block-max (256-tok page, B=8).
// 2. Sharded softmax prob (FP32 / BF16 -> exact IEEE FP32) + 3-rank merge & 288 B SoA verifier.
// Strict constraints: wave32 only, ZERO FP64 in device ISA, ZERO spills, fail-closed status 10.
#pragma once

#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime.h>

#include "track4_obl_gpu_spec.hpp"

#if defined(__HIPCC__) && defined(__AMDGCN__)
#if defined(__AMDGCN_WAVE_SIZE__) && (__AMDGCN_WAVE_SIZE__ != 32)
#error "track4_obl_gpu_gfx1151 requires wave32"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "track4_obl_gpu_gfx1151 requires wave32"
#endif
#endif

namespace halomesh::track4_gpu {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

// Error precedence independent of CTA race order uses shared merge_err_status from spec.
__device__ __forceinline__ void reject_err(u32 *err, u32 code) {
    u32 old = atomicCAS(err, kGStatusOk, code);
    while (old != kGStatusOk && merge_err_status(old, code) != old) {
        const u32 prev = atomicCAS(err, old, code);
        if (prev == old || prev == code) return;
        old = prev;
    }
}

__device__ __forceinline__ void sync_lds() {
#if defined(__HIPCC__)
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
#else
    __syncthreads();
#endif
}

#if defined(__HIPCC__)
constexpr unsigned swizzle_xor(unsigned mask) { return 31u | (mask << 10u); }
constexpr unsigned quad_xor(unsigned mask) { return mask == 2u ? 0x4eu : 0xb1u; }

template <unsigned Mask>
__device__ __forceinline__ u32 exchange_u32(u32 v) {
    static_assert(Mask == 1u || Mask == 2u || Mask == 4u, "unsupported exchange mask");
    if constexpr (Mask == 4u) {
        return __builtin_amdgcn_ds_swizzle(v, static_cast<int>(swizzle_xor(Mask)));
    } else {
        return __builtin_amdgcn_update_dpp(0u, v, static_cast<int>(quad_xor(Mask)), 15, 15, true);
    }
}
#else
template <unsigned Mask>
__device__ __forceinline__ u32 exchange_u32(u32 v) {
    (void)Mask;
    return v;
}
#endif

// Four A37 8-token block maxima per wave32 with zero LDS, zero barriers, zero ds_bpermute.
__device__ __forceinline__ u32 seg8_max(u32 v) {
    u32 a = exchange_u32<4u>(v);
    if (a > v) v = a;
    a = exchange_u32<2u>(v);
    if (a > v) v = a;
    a = exchange_u32<1u>(v);
    if (a > v) v = a;
    return v;
}

__device__ __forceinline__ bool wave32_any(bool pred) {
    return static_cast<u32>(__ballot(pred ? 1 : 0)) != 0u;
}

// Deterministic 5-step wave32 butterfly reductions matching CPU oracle order exactly.
__device__ __forceinline__ float wave32_max_f32(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        const float other = __shfl_xor(v, mask, 32);
        v = other > v ? other : v;
    }
    return v;
}

__device__ __forceinline__ float wave32_sum_f32(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = v + __shfl_xor(v, mask, 32);
    }
    return v;
}

// ---------------------------------------------------------------------------
// Kernel 1A (Arm A): replicated contiguous G block-max extractor.
// Grid: (num_pages, num_streams), block: 256 (1 page = 32 A37 blocks per CTA).

__global__ __launch_bounds__(kBlockThreads) void g_contig_block_max_kernel(
    const float *scores, u32 num_streams, u32 seq_len, u32 num_pages, GBlockPeak *out_peaks,
    u32 *err) {
    const u32 lp = blockIdx.x;
    const u32 s = blockIdx.y;
    if (lp >= num_pages || s >= num_streams) return;
    const u32 t = threadIdx.x;
    const u32 lane = t & 31u;
    const u32 tok = lp * kPageTokens + t;
    u32 key = 0u;
    if (tok < seq_len) {
        key = t4_g_score_key(scores[size_t(s) * seq_len + tok]);
        if (key == kPadKey) {
            reject_err(err, kGStatusNonFinite);
            key = 0u;
        }
    }
    key = seg8_max(key);
    if ((lane & 7u) == 0u) {
        const u32 total_blocks = (seq_len + kBlockTokens - 1u) / kBlockTokens;
        const u32 gb = lp * kBlocksPerPage + (t >> 3u);
        if (gb < total_blocks) {
            out_peaks[size_t(s) * total_blocks + gb] =
                GBlockPeak{t4_g_key_to_canonical_float(key), gb};
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1B (Arm B): single-owner paged G block-max extractor.
// Reads strictly owned pages from rank-local g_scores[pool_pages][256] and writes
// compact (peak, global_block_id) records for owned blocks only.
// Grid: (num_pages, num_streams), block: 256.

__global__ __launch_bounds__(kBlockThreads) void g_paged_block_max_kernel(
    const float *g_scores, u32 pool_pages, const u32 *page_handles, const u8 *page_owners,
    const u32 *out_page_slots, u32 num_streams, u32 seq_len, u32 num_pages, u32 my_rank,
    u32 out_pages_cap, GBlockPeak *out_peaks, u32 *err) {
    const u32 lp = blockIdx.x;
    const u32 s = blockIdx.y;
    if (lp >= num_pages || s >= num_streams) return;
    const u32 t = threadIdx.x;
    const size_t idx = size_t(s) * num_pages + lp;
    const u32 owner = static_cast<u32>(page_owners[idx]);
    if (owner >= kWorldSize) {
        if (t == 0u) reject_err(err, kGStatusInvalid);
        return;
    }
    if (owner != my_rank) return;

    const u32 handle = page_handles[idx];
    const u32 out_slot = out_page_slots[idx];
    if (handle >= pool_pages || out_slot >= out_pages_cap) {
        if (t == 0u) reject_err(err, kGStatusInvalid);
        return;
    }

    const u32 lane = t & 31u;
    const u32 tok = lp * kPageTokens + t;
    u32 key = 0u;
    if (tok < seq_len) {
        key = t4_g_score_key(g_scores[size_t(handle) * kPageTokens + t]);
        if (key == kPadKey) {
            reject_err(err, kGStatusNonFinite);
            key = 0u;
        }
    }
    key = seg8_max(key);
    if ((lane & 7u) == 0u) {
        const u32 total_blocks = (seq_len + kBlockTokens - 1u) / kBlockTokens;
        const u32 b_in_page = t >> 3u;
        const u32 gb = lp * kBlocksPerPage + b_in_page;
        if (gb < total_blocks) {
            out_peaks[size_t(out_slot) * kBlocksPerPage + b_in_page] =
                GBlockPeak{t4_g_key_to_canonical_float(key), gb};
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2A: shard-local softmax partial (FP32 or BF16 logits, pure IEEE FP32 math).
// Grid: (rows), block: 256 (8 waves x 32 lanes). LDS: 72 B (sh_val[8] + sh_bad[8] + sh_max + sh_row_bad).

template <typename LogitT>
__device__ __forceinline__ float load_logit_f32(const LogitT *ptr, u32 idx);

template <>
__device__ __forceinline__ float load_logit_f32<float>(const float *ptr, u32 idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float load_logit_f32<uint16_t>(const uint16_t *ptr, u32 idx) {
    return t4_bf16_to_f32(ptr[idx]);
}

template <typename LogitT>
__device__ __forceinline__ void sharded_softmax_partial_impl(
    const LogitT *logits, u32 rows, u32 v_start, u32 v_local, const u32 *target_ids,
    float inv_t, SoftmaxPartial *out_partials, u32 *err) {
    // Prevent v_fma_f32 contraction of `x * inv_t - cta_max` so the maximizing logit yields
    // scaled - cta_max == 0.0f, guaranteeing sum_exp >= 1.0f and p_exact <= 1.0f.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const u32 row = blockIdx.x;
    if (row >= rows) return;
    const u32 t = threadIdx.x;
    const u32 wave = t >> 5u;
    const u32 lane = t & 31u;

    __shared__ float sh_val[kWavesPerBlock];
    __shared__ u32 sh_bad[kWavesPerBlock];
    __shared__ float sh_max;
    __shared__ u32 sh_row_bad;

    if (v_local == 0u) {
        if (t == 0u) {
            out_partials[row] = SoftmaxPartial{t4_bits_f32(kNegInfBits), 0.0f, 0.0f, 0u, 0u};
        }
        return;
    }

    const LogitT *row_ptr = logits + size_t(row) * v_local;
    const u32 target_id = target_ids[row];

    // Pass 1: lane max over FP32-scaled logits (Spellbreak A30b scale-before-sub rule).
    float local_max = t4_bits_f32(kNegInfBits);
    bool lane_bad = false;
    for (u32 i = t; i < v_local; i += kBlockThreads) {
        const float x = load_logit_f32<LogitT>(row_ptr, i);
        const float scaled = x * inv_t;
        if (!t4_is_finite_f32(x) || !t4_is_finite_f32(scaled)) {
            lane_bad = true;
            continue;
        }
        if (scaled > local_max) local_max = scaled;
    }
    const bool wave_bad = wave32_any(lane_bad);
    const float wmax = wave32_max_f32(local_max);
    if (lane == 0u) {
        sh_val[wave] = wmax;
        sh_bad[wave] = wave_bad ? 1u : 0u;
    }
    sync_lds();

    if (t == 0u) {
        u32 any_bad = 0u;
        for (u32 w = 0u; w < kWavesPerBlock; ++w) any_bad |= sh_bad[w];
        const float m0 = sh_val[0] > sh_val[4] ? sh_val[0] : sh_val[4];
        const float m1 = sh_val[1] > sh_val[5] ? sh_val[1] : sh_val[5];
        const float m2 = sh_val[2] > sh_val[6] ? sh_val[2] : sh_val[6];
        const float m3 = sh_val[3] > sh_val[7] ? sh_val[3] : sh_val[7];
        const float m02 = m0 > m2 ? m0 : m2;
        const float m13 = m1 > m3 ? m1 : m3;
        const float cta_max = m02 > m13 ? m02 : m13;
        sh_row_bad = any_bad;
        sh_max = cta_max;
        if (any_bad != 0u) {
            reject_err(err, kGStatusNonFinite);
            out_partials[row] = SoftmaxPartial{t4_bits_f32(kNegInfBits), 0.0f, 0.0f, 0u, 1u};
        }
    }
    sync_lds();
    if (sh_row_bad != 0u) return;

    const float cta_max = sh_max;
    float local_sum = 0.0f;
    bool sum_bad = false;
    for (u32 i = t; i < v_local; i += kBlockThreads) {
        const float scaled = load_logit_f32<LogitT>(row_ptr, i) * inv_t;
        const float e = ::expf(scaled - cta_max);
        if (!t4_is_finite_f32(e)) {
            sum_bad = true;
            continue;
        }
        local_sum += e;
    }
    const bool wave_sum_bad = wave32_any(sum_bad);
    const float wsum = wave32_sum_f32(local_sum);
    if (lane == 0u) {
        sh_val[wave] = wsum;
        sh_bad[wave] = wave_sum_bad ? 1u : 0u;
    }
    sync_lds();

    if (t == 0u) {
        u32 any_bad = 0u;
        for (u32 w = 0u; w < kWavesPerBlock; ++w) any_bad |= sh_bad[w];
        const float s0 = sh_val[0] + sh_val[4];
        const float s1 = sh_val[1] + sh_val[5];
        const float s2 = sh_val[2] + sh_val[6];
        const float s3 = sh_val[3] + sh_val[7];
        const float s02 = s0 + s2;
        const float s13 = s1 + s3;
        const float total = s02 + s13;
        if (any_bad != 0u || !t4_is_finite_f32(total) || !(total > 0.0f)) {
            reject_err(err, kGStatusNonFinite);
            out_partials[row] = SoftmaxPartial{t4_bits_f32(kNegInfBits), 0.0f, 0.0f, 0u, 1u};
            return;
        }
        u32 owned = 0u;
        float target_scaled = 0.0f;
        if (target_id >= v_start && target_id < v_start + v_local) {
            const float tx = load_logit_f32<LogitT>(row_ptr, target_id - v_start);
            target_scaled = tx * inv_t;
            if (!t4_is_finite_f32(tx) || !t4_is_finite_f32(target_scaled)) {
                reject_err(err, kGStatusNonFinite);
                out_partials[row] = SoftmaxPartial{t4_bits_f32(kNegInfBits), 0.0f, 0.0f, 0u, 1u};
                return;
            }
            owned = 1u;
        }
        out_partials[row] = SoftmaxPartial{cta_max, total, target_scaled, owned, 0u};
    }
}

__global__ __launch_bounds__(kBlockThreads) void sharded_softmax_fp32_kernel(
    const float *logits, u32 rows, u32 v_start, u32 v_local, const u32 *target_ids, float inv_t,
    SoftmaxPartial *out_partials, u32 *err) {
    sharded_softmax_partial_impl<float>(logits, rows, v_start, v_local, target_ids, inv_t,
                                        out_partials, err);
}

__global__ __launch_bounds__(kBlockThreads) void sharded_softmax_bf16_kernel(
    const uint16_t *logits, u32 rows, u32 v_start, u32 v_local, const u32 *target_ids, float inv_t,
    SoftmaxPartial *out_partials, u32 *err) {
    sharded_softmax_partial_impl<uint16_t>(logits, rows, v_start, v_local, target_ids, inv_t,
                                           out_partials, err);
}

// ---------------------------------------------------------------------------
// Kernel 2B: fixed-order (0, 1, 2) softmax merge + zero-FP64 SoA 288 B rejection verifier.
// Grid: (1), block: 32 (one thread per stream, S <= 16; compiler promotes per-lane 28 B
// StreamAcceptSummary to 896 B LDS with zero cross-lane sharing and zero barriers).

__global__ __launch_bounds__(kWaveSize) void sharded_softmax_reduce3_kernel(
    const SoftmaxPartial *partials, u32 num_streams, u32 k_draft,
    const SoaProposal24Bits *proposal_chunks, u32 num_soa_chunks, const u64 *u_accept_bits,
    const u32 *target_ids, SoftmaxReduceOut *out_rows, StreamAcceptSummary *out_streams,
    u32 *err) {
    const u32 s = threadIdx.x;
    if (num_streams == 0u || num_streams > kMaxStreams || k_draft == 0u || k_draft > kMaxDraftPos) {
        if (s == 0u) reject_err(err, kGStatusInvalid);
        return;
    }
    if (s >= num_streams) return;
    const u32 rows = num_streams * k_draft;
    const u32 need_chunks = (rows + kSoaChunkSlots - 1u) / kSoaChunkSlots;
    if (num_soa_chunks < need_chunks || num_soa_chunks > kMaxSoaChunks) {
        if (s == 0u) reject_err(err, kGStatusInvalid);
        return;
    }

    StreamAcceptSummary sum{};
    sum.accepted_count = 0u;
    for (u32 k = 0u; k < kMaxDraftPos; ++k) sum.accepted_ids[k] = kEmptySentinelId;
    sum.rejected_step = kEmptySentinelId;
    sum.status = kGStatusOk;
    bool stream_stopped = false;

    for (u32 j = 0u; j < k_draft; ++j) {
        const u32 row = s * k_draft + j;
        const SoftmaxPartial p0 = partials[size_t(0u) * rows + row];
        const SoftmaxPartial p1 = partials[size_t(1u) * rows + row];
        const SoftmaxPartial p2 = partials[size_t(2u) * rows + row];
        SoftmaxReduceOut ro{};

        if (p0.has_nonfinite != 0u || p1.has_nonfinite != 0u || p2.has_nonfinite != 0u) {
            ro.status = kGStatusNonFinite;
            sum.status = merge_err_status(sum.status, kGStatusNonFinite);
            reject_err(err, kGStatusNonFinite);
            out_rows[row] = ro;
            stream_stopped = true;
            continue;
        }

        const SoftmaxPartial ps[kWorldSize] = {p0, p1, p2};
        u32 owned_sum = 0u;
        float target_scaled = 0.0f;
        float gmax = t4_bits_f32(kNegInfBits);
        bool have_nonempty = false;
        bool bad_state = false;
        for (u32 r = 0u; r < kWorldSize; ++r) {
            if (!t4_is_finite_f32(ps[r].sum_exp) || ps[r].sum_exp < 0.0f) {
                bad_state = true;
                break;
            }
            if (ps[r].sum_exp > 0.0f) {
                if (!t4_is_finite_f32(ps[r].local_max)) {
                    bad_state = true;
                    break;
                }
                if (!have_nonempty || ps[r].local_max > gmax) gmax = ps[r].local_max;
                have_nonempty = true;
            }
            if (ps[r].target_owned > 1u) {
                bad_state = true;
                break;
            }
            if (ps[r].target_owned == 1u) {
                owned_sum += 1u;
                target_scaled = ps[r].target_scaled;
            }
        }
        if (bad_state || !have_nonempty || owned_sum != 1u || !t4_is_finite_f32(target_scaled)) {
            ro.status = kGStatusInvalid;
            sum.status = merge_err_status(sum.status, kGStatusInvalid);
            reject_err(err, kGStatusInvalid);
            out_rows[row] = ro;
            stream_stopped = true;
            continue;
        }

        const float term0 =
            (p0.sum_exp > 0.0f) ? (p0.sum_exp * ::expf(p0.local_max - gmax)) : 0.0f;
        const float term1 =
            (p1.sum_exp > 0.0f) ? (p1.sum_exp * ::expf(p1.local_max - gmax)) : 0.0f;
        const float term2 =
            (p2.sum_exp > 0.0f) ? (p2.sum_exp * ::expf(p2.local_max - gmax)) : 0.0f;
        const float gsum = (term0 + term1) + term2;
        if (!t4_is_finite_f32(gsum) || !(gsum > 0.0f)) {
            ro.status = kGStatusNonFinite;
            sum.status = merge_err_status(sum.status, kGStatusNonFinite);
            reject_err(err, kGStatusNonFinite);
            out_rows[row] = ro;
            stream_stopped = true;
            continue;
        }
        const float p_exact = ::expf(target_scaled - gmax) / gsum;
        if (!t4_is_finite_f32(p_exact) || p_exact < 0.0f || p_exact > 1.0f) {
            ro.status = kGStatusNonFinite;
            sum.status = merge_err_status(sum.status, kGStatusNonFinite);
            reject_err(err, kGStatusNonFinite);
            out_rows[row] = ro;
            stream_stopped = true;
            continue;
        }

        const u32 chunk = row / kSoaChunkSlots;
        const u32 slot = row % kSoaChunkSlots;
        const u32 draft_id = proposal_chunks[chunk].ids[slot];
        if (draft_id != target_ids[row]) {
            ro.status = kGStatusInvalid;
            sum.status = merge_err_status(sum.status, kGStatusInvalid);
            reject_err(err, kGStatusInvalid);
            out_rows[row] = ro;
            stream_stopped = true;
            continue;
        }

        u32 accepted = 0u;
        const u32 acc_st = t4_accept_token_f64bits(
            t4_f32_to_f64_bits(p_exact), proposal_chunks[chunk].q_bits[slot], u_accept_bits[row],
            accepted);
        ro.global_max = gmax;
        ro.global_sum_exp = gsum;
        ro.p_exact = p_exact;
        ro.accepted = accepted;
        ro.status = acc_st;
        out_rows[row] = ro;
        if (acc_st != kGStatusOk) {
            sum.status = merge_err_status(sum.status, acc_st);
            reject_err(err, acc_st);
            stream_stopped = true;
            continue;
        }
        if (!stream_stopped) {
            if (accepted == 1u) {
                sum.accepted_ids[sum.accepted_count++] = draft_id;
            } else {
                sum.rejected_step = j;
                stream_stopped = true;
            }
        }
    }
    out_streams[s] = sum;
}

// Direct raw binary64-bit rejection test kernel for 288 B SoA proposals (zero FP64).
// Tests subnormal p == q == 2^-1074, q == 0, NaN/+inf, and u = nextafter(1.0, 0.0) on GPU.
__global__ __launch_bounds__(kWaveSize) void verify_soa_proposal_f64bits_kernel(
    const SoaProposal24Bits *proposal, const u64 *p_bits, const u64 *u_bits, u32 valid_count,
    BitAcceptOut *out, u32 *err) {
    const u32 i = threadIdx.x;
    if (valid_count > kSoaChunkSlots) {
        if (i == 0u) reject_err(err, kGStatusInvalid);
        return;
    }
    if (i >= valid_count) return;
    u32 accepted = 0u;
    const u32 st = t4_accept_token_f64bits(p_bits[i], proposal->q_bits[i], u_bits[i], accepted);
    out[i] = BitAcceptOut{accepted, st};
    if (st != kGStatusOk) reject_err(err, st);
}

// ---------------------------------------------------------------------------
// Launchers with boundary validation and hipGetLastError().

inline hipError_t launch_g_contig_block_max(hipStream_t stream, const float *scores,
                                            u32 num_streams, u32 seq_len, GBlockPeak *out_peaks,
                                            u32 *err) {
    const u32 num_pages = static_cast<u32>(page_count_for(seq_len));
    if (validate_g_block_max_launch(num_streams, seq_len, num_pages, kPageTokens, kBlockTokens, 0u,
                                    0u, 0u, false) != kGStatusOk ||
        !scores || !out_peaks || !err) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(num_pages, num_streams);
    g_contig_block_max_kernel<<<grid, kBlockThreads, 0, stream>>>(scores, num_streams, seq_len,
                                                                  num_pages, out_peaks, err);
    return hipGetLastError();
}

inline hipError_t launch_g_paged_block_max(hipStream_t stream, const float *g_scores,
                                           u32 pool_pages, const u32 *page_handles,
                                           const uint8_t *page_owners, const u32 *out_page_slots,
                                           u32 num_streams, u32 seq_len, u32 my_rank,
                                           u32 out_pages_cap, GBlockPeak *out_peaks, u32 *err) {
    const u32 num_pages = static_cast<u32>(page_count_for(seq_len));
    if (validate_g_block_max_launch(num_streams, seq_len, num_pages, kPageTokens, kBlockTokens,
                                    my_rank, pool_pages, out_pages_cap, true) != kGStatusOk ||
        !page_handles || !page_owners || !out_page_slots || !err ||
        (pool_pages > 0u && !g_scores) || (out_pages_cap > 0u && !out_peaks)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(num_pages, num_streams);
    g_paged_block_max_kernel<<<grid, kBlockThreads, 0, stream>>>(
        g_scores, pool_pages, page_handles, page_owners, out_page_slots, num_streams, seq_len,
        num_pages, my_rank, out_pages_cap, out_peaks, err);
    return hipGetLastError();
}

inline hipError_t launch_sharded_softmax_fp32(hipStream_t stream, const float *logits,
                                              u32 num_streams, u32 k_draft, u32 v_start,
                                              u32 v_local, u32 v_total, const u32 *target_ids,
                                              float inv_t, SoftmaxPartial *out_partials,
                                              u32 *err) {
    if (validate_softmax_launch(num_streams, k_draft, v_start, v_local, v_total, inv_t) !=
            kGStatusOk ||
        !target_ids || !out_partials || !err || (v_local > 0u && !logits)) {
        return hipErrorInvalidValue;
    }
    const u32 rows = num_streams * k_draft;
    sharded_softmax_fp32_kernel<<<dim3(rows), kBlockThreads, 0, stream>>>(
        logits, rows, v_start, v_local, target_ids, inv_t, out_partials, err);
    return hipGetLastError();
}

inline hipError_t launch_sharded_softmax_bf16(hipStream_t stream, const uint16_t *logits,
                                              u32 num_streams, u32 k_draft, u32 v_start,
                                              u32 v_local, u32 v_total, const u32 *target_ids,
                                              float inv_t, SoftmaxPartial *out_partials,
                                              u32 *err) {
    if (validate_softmax_launch(num_streams, k_draft, v_start, v_local, v_total, inv_t) !=
            kGStatusOk ||
        !target_ids || !out_partials || !err || (v_local > 0u && !logits)) {
        return hipErrorInvalidValue;
    }
    const u32 rows = num_streams * k_draft;
    sharded_softmax_bf16_kernel<<<dim3(rows), kBlockThreads, 0, stream>>>(
        logits, rows, v_start, v_local, target_ids, inv_t, out_partials, err);
    return hipGetLastError();
}

inline hipError_t launch_sharded_softmax_reduce3(
    hipStream_t stream, const SoftmaxPartial *partials, u32 num_streams, u32 k_draft,
    const SoaProposal24Bits *proposal_chunks, u32 num_soa_chunks, const u64 *u_accept_bits,
    const u32 *target_ids, SoftmaxReduceOut *out_rows, StreamAcceptSummary *out_streams,
    u32 *err) {
    if (validate_reduce3_launch(num_streams, k_draft, num_soa_chunks) != kGStatusOk || !partials ||
        !proposal_chunks || !u_accept_bits || !target_ids || !out_rows || !out_streams || !err) {
        return hipErrorInvalidValue;
    }
    sharded_softmax_reduce3_kernel<<<dim3(1u), kWaveSize, 0, stream>>>(
        partials, num_streams, k_draft, proposal_chunks, num_soa_chunks, u_accept_bits, target_ids,
        out_rows, out_streams, err);
    return hipGetLastError();
}

inline hipError_t launch_verify_soa_proposal_f64bits(hipStream_t stream,
                                                     const SoaProposal24Bits *proposal,
                                                     const u64 *p_bits, const u64 *u_bits,
                                                     u32 valid_count, BitAcceptOut *out,
                                                     u32 *err) {
    if (valid_count > kSoaChunkSlots || !proposal || !p_bits || !u_bits || !out || !err) {
        return hipErrorInvalidValue;
    }
    verify_soa_proposal_f64bits_kernel<<<dim3(1u), kWaveSize, 0, stream>>>(
        proposal, p_bits, u_bits, valid_count, out, err);
    return hipGetLastError();
}

} // namespace halomesh::track4_gpu
