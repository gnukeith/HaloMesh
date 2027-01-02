#ifndef FLASH_HEAD_BF16_GFX1151_HIP
#define FLASH_HEAD_BF16_GFX1151_HIP

// Include this HIP C++20 implementation in each translation unit using the launcher.
// Fuses 262,144 x 5,632 (or TP=3 32-aligned shards 87392/87392/87360) BF16 unembedding
// of m1..m4 FP32 hidden rows with exact FP32 wave32 accumulation, per-sequence descriptor
// table (eliminates gather_rows), isolated per-row fault flags (zero token/error leakage),
// optional FP32 additive/grammar-mask correction, greedy block partials when only greedy
// is required (eliminates full-logit writes + k_logits_argmax reads), and exact full FP32
// logits + fused block-max partials when any active row requires sampling/verification.

#include <hip/hip_runtime.h>
#include <cstdint>

#include "flash_head_bf16_spec.hpp"

namespace flash_head {
namespace hip_gfx1151 {

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__GFX11__)
#error "flash_head_bf16_gfx1151.hip targets AMD RDNA 3 / 3.5 (gfx11 / gfx1151) wave32."
#endif

__device__ __forceinline__ void sync_lds() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    __work_group_barrier(__CLK_LOCAL_MEM_FENCE);
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void flag_bits(uint32_t *dst, uint32_t bits) {
    if (dst && is_ptr_aligned(dst, 4u) && bits != kErrNone) atomicOr(dst, bits);
}

__device__ __forceinline__ uint16_t nt_load_u16(const uint16_t *p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ bool wave32_any(bool pred) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __ballot(pred) != 0ull;
#else
    return pred;
#endif
}

template <unsigned Mask>
__device__ __forceinline__ float wave32_xor_f32(float v) {
    static_assert(Mask == 1 || Mask == 2 || Mask == 4 || Mask == 8 || Mask == 16);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    uint32_t u = f32_to_bits(v);
    if constexpr (Mask == 16) {
        u = __builtin_amdgcn_permlanex16(0, u, 0x76543210u, 0xFEDCBA98u, false, true);
    } else if constexpr (Mask >= 4) {
        u = __builtin_amdgcn_ds_swizzle(u, 31u | (Mask << 10));
    } else if constexpr (Mask == 2) {
        u = __builtin_amdgcn_update_dpp(0, u, 0x4Eu, 15, 15, true);
    } else {
        u = __builtin_amdgcn_update_dpp(0, u, 0xB1u, 15, 15, true);
    }
    return bits_to_f32(u);
#else
    return __shfl_xor(v, int(Mask), 32);
#endif
}

// Exact 5-step descending XOR tree (16->8->4->2->1): bit-identical to down-shift on lane 0.
// Uses explicit GFX11 v_add_f32 / v_add_f32_dpp (non-contracted, exact RNE, preserves -0.0f).
__device__ __forceinline__ float sum_wave32_f32(float v) {
    v = strict_f32_add(v, wave32_xor_f32<16>(v));
    v = strict_f32_add(v, wave32_xor_f32<8>(v));
    v = strict_f32_add(v, wave32_xor_f32<4>(v));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1]" : "=v"(v) : "v"(v));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2]" : "=v"(v) : "v"(v));
#else
    v = strict_f32_add(v, wave32_xor_f32<2>(v));
    v = strict_f32_add(v, wave32_xor_f32<1>(v));
#endif
    return v;
}

__device__ __forceinline__ uint64_t wave32_max_u64(uint64_t v) {
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        const uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFull);
        const uint32_t hi = static_cast<uint32_t>(v >> 32);
        const uint32_t olo = static_cast<uint32_t>(__shfl_xor(static_cast<int>(lo), mask, 32));
        const uint32_t ohi = static_cast<uint32_t>(__shfl_xor(static_cast<int>(hi), mask, 32));
        const uint64_t other = (uint64_t(ohi) << 32) | uint64_t(olo);
        if (other > v) v = other;
    }
    return v;
}

// ============================================================================
// Stage 1: Fused BF16 Head Projection + Block Greedy/Max Partials (+ Optional Full Logits)
// Launch: grid=(ceil_div(n_local, 8*RowsPerWave), 1, 1), block=(256, 1, 1).
// ============================================================================
template <uint32_t MaxRows, uint32_t RowsPerWave, LoadMode Load, EmitMode Emit>
__launch_bounds__(256, 3)
__global__ void flash_head_bf16_kernel(
    const uint16_t *__restrict__ w_bf16,
    const float *__restrict__ x_f32,
    const float *__restrict__ corr_f32,
    float *__restrict__ logits_f32,
    uint64_t *__restrict__ partial_keys,
    uint32_t *__restrict__ d_err,
    uint32_t *__restrict__ d_row_err,
    uint32_t n_local,
    uint32_t k_dim,
    uint32_t x_num_rows,
    uint32_t out_slots_cap,
    uint32_t logit_stride,
    uint32_t corr_num_slots,
    uint32_t corr_stride,
    uint32_t partial_stride,
    HeadRowTable table) {
    static_assert(MaxRows == 1u || MaxRows == 4u);
    static_assert(RowsPerWave == 1u || RowsPerWave == 2u || RowsPerWave == 4u);

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t bx = blockIdx.x;
    const uint32_t rpb = kWavesPerBlock * RowsPerWave;

    // Runtime launch-contract guard (before any global dereference).
    bool bad_launch =
        (static_cast<int>(warpSize) != int(kWaveSize) ||
         blockDim.x != kBlockThreads || blockDim.y != 1u || blockDim.z != 1u ||
         gridDim.y != 1u || gridDim.z != 1u ||
         n_local == 0u || k_dim == 0u || x_num_rows == 0u ||
         out_slots_cap == 0u || out_slots_cap > kMaxBatchRows ||
         table.num_rows == 0u || table.num_rows > MaxRows ||
         partial_stride < gridDim.x || gridDim.x < ceil_div_u32(n_local, rpb) ||
         !is_ptr_aligned(w_bf16, 2u) || !is_ptr_aligned(x_f32, 4u) ||
         !is_ptr_aligned(partial_keys, 8u) ||
         !is_ptr_aligned(d_err, 4u) || !is_ptr_aligned(d_row_err, 4u));
    if (!bad_launch) {
        uint32_t slot_mask = 0u;
        uint32_t active = 0u;
#pragma unroll
        for (uint32_t r = 0u; r < MaxRows; ++r) {
            if (r >= table.num_rows) continue;
            const HeadSeqRowDesc &d = table.rows[r];
            if (d.reserved != 0u) bad_launch = true;
            if (d.mode == RowMode::kInactive) continue;
            ++active;
            if (d.src_row_index >= x_num_rows || d.out_slot >= out_slots_cap) bad_launch = true;
            const uint32_t bit = 1u << (d.out_slot & 3u);
            if ((slot_mask & bit) != 0u) bad_launch = true;
            slot_mask |= bit;
            if constexpr (Emit == EmitMode::kMixedOrFull) {
                if (d.mode == RowMode::kFullLogits &&
                    (!is_ptr_aligned(logits_f32, 4u) || logit_stride < n_local)) {
                    bad_launch = true;
                }
            }
            if (d.corr_kind != CorrKind::kNone &&
                (!is_ptr_aligned(corr_f32, 4u) || d.corr_slot >= corr_num_slots ||
                 corr_stride < n_local)) {
                bad_launch = true;
            }
        }
        if (active == 0u) bad_launch = true;
    }
    if (bad_launch) {
        if (bx == 0u && tid == 0u) flag_bits(d_err, kErrLaunchContract);
        return;
    }

    alignas(16) __shared__ float lds_x[MaxRows][kTileK];
    __shared__ uint32_t lds_x_bad[MaxRows];
    __shared__ uint64_t lds_wave_best[MaxRows][kWavesPerBlock];
    alignas(16) __shared__ uint16_t lds_w_storage[Load == LoadMode::kVec128Lds ? kWavesPerBlock : 1u]
                                                 [Load == LoadMode::kVec128Lds ? RowsPerWave : 1u]
                                                 [Load == LoadMode::kVec128Lds ? kTileK : 1u];

    if (tid < MaxRows) lds_x_bad[tid] = 0u;
    sync_lds();

    const uint32_t base_v = bx * rpb + wave * RowsPerWave;
    float acc[RowsPerWave][MaxRows];
    bool w_row_bad[RowsPerWave];
#pragma unroll
    for (uint32_t rr = 0u; rr < RowsPerWave; ++rr) {
        w_row_bad[rr] = false;
#pragma unroll
        for (uint32_t r = 0u; r < MaxRows; ++r) acc[rr][r] = 0.0f;
    }

    for (uint32_t kt = 0u; kt < k_dim; kt += kTileK) {
        const uint32_t tlen = (k_dim - kt < kTileK) ? (k_dim - kt) : kTileK;

        // 1. Cooperative cached float4 X load directly from per-seq src_row_index (removes gather_rows).
        if (tlen == kTileK) {
            const uint32_t r = tid >> 6;
            const uint32_t col = (tid & 63u) * 4u;
            if (r < MaxRows && r < table.num_rows && table.rows[r].mode != RowMode::kInactive) {
                const float *xr = x_f32 + size_t(table.rows[r].src_row_index) * k_dim + kt + col;
                const ActivationVector xv = load_f32x4(xr);
                if (!is_finite_f32(xv.x) || !is_finite_f32(xv.y) ||
                    !is_finite_f32(xv.z) || !is_finite_f32(xv.w)) {
                    atomicOr(&lds_x_bad[r], 1u);
                }
                float *dx = &lds_x[r][col];
                dx[0] = xv.x;
                dx[1] = xv.y;
                dx[2] = xv.z;
                dx[3] = xv.w;
            }
        } else {
#pragma unroll
            for (uint32_t r = 0u; r < MaxRows; ++r) {
                if (r >= table.num_rows || table.rows[r].mode == RowMode::kInactive) continue;
                if (tid < tlen) {
                    const float v = x_f32[size_t(table.rows[r].src_row_index) * k_dim + kt + tid];
                    if (!is_finite_f32(v)) atomicOr(&lds_x_bad[r], 1u);
                    lds_x[r][tid] = v;
                }
            }
        }

        // 2. Non-temporal 128-bit W loads into wave-local LDS (Vec128Lds mode).
        if constexpr (Load == LoadMode::kVec128Lds) {
#pragma unroll
            for (uint32_t rr = 0u; rr < RowsPerWave; ++rr) {
                const uint32_t v_idx = base_v + rr;
                if (v_idx >= n_local) continue;
                const uint16_t *wr = w_bf16 + size_t(v_idx) * k_dim + kt;
                if (tlen == kTileK && is_ptr_aligned(wr, 16u)) {
                    const WeightVector wv = nt_load_u128(wr + size_t(lane) * 8u);
                    const uint32_t nf = bf16x2_nonfinite_bit(wv.x) | bf16x2_nonfinite_bit(wv.y) |
                                        bf16x2_nonfinite_bit(wv.z) | bf16x2_nonfinite_bit(wv.w);
                    if (nf != 0u) w_row_bad[rr] = true;
                    store_u128(&lds_w_storage[wave][rr][lane * 8u], wv);
                } else {
                    for (uint32_t j = lane; j < tlen; j += kWaveSize) {
                        const uint16_t wu = nt_load_u16(wr + j);
                        if (!is_finite_bf16(wu)) w_row_bad[rr] = true;
                        lds_w_storage[wave][rr][j] = wu;
                    }
                }
            }
        }

        sync_lds();

        // 3. Exact strided-32 FP32 FMA inner loop (shares xv[0..MaxRows-1] across RowsPerWave rows).
        const uint32_t nfull = tlen >> 5;
        const uint32_t rem = tlen & 31u;

        for (uint32_t step = 0u; step < nfull; ++step) {
            const uint32_t col = (step << 5) + lane;
            float xv[MaxRows];
#pragma unroll
            for (uint32_t r = 0u; r < MaxRows; ++r) {
                xv[r] = (r < table.num_rows && table.rows[r].mode != RowMode::kInactive)
                            ? lds_x[r][col]
                            : 0.0f;
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < RowsPerWave; ++rr) {
                const uint32_t v_idx = base_v + rr;
                if (v_idx >= n_local) continue;
                uint16_t wu;
                if constexpr (Load == LoadMode::kVec128Lds) {
                    wu = lds_w_storage[wave][rr][col];
                } else {
                    wu = nt_load_u16(w_bf16 + size_t(v_idx) * k_dim + kt + col);
                    if (!is_finite_bf16(wu)) w_row_bad[rr] = true;
                }
                const float wf = bf16_to_f32(wu);
#pragma unroll
                for (uint32_t r = 0u; r < MaxRows; ++r) {
                    if (r < table.num_rows && table.rows[r].mode != RowMode::kInactive) {
                        acc[rr][r] = strict_f32_fma(wf, xv[r], acc[rr][r]);
                    }
                }
            }
        }

        if (rem != 0u && lane < rem) {
            const uint32_t col = (nfull << 5) + lane;
            float xv[MaxRows];
#pragma unroll
            for (uint32_t r = 0u; r < MaxRows; ++r) {
                xv[r] = (r < table.num_rows && table.rows[r].mode != RowMode::kInactive)
                            ? lds_x[r][col]
                            : 0.0f;
            }
#pragma unroll
            for (uint32_t rr = 0u; rr < RowsPerWave; ++rr) {
                const uint32_t v_idx = base_v + rr;
                if (v_idx >= n_local) continue;
                uint16_t wu;
                if constexpr (Load == LoadMode::kVec128Lds) {
                    wu = lds_w_storage[wave][rr][col];
                } else {
                    wu = nt_load_u16(w_bf16 + size_t(v_idx) * k_dim + kt + col);
                    if (!is_finite_bf16(wu)) w_row_bad[rr] = true;
                }
                const float wf = bf16_to_f32(wu);
#pragma unroll
                for (uint32_t r = 0u; r < MaxRows; ++r) {
                    if (r < table.num_rows && table.rows[r].mode != RowMode::kInactive) {
                        acc[rr][r] = strict_f32_fma(wf, xv[r], acc[rr][r]);
                    }
                }
            }
        }

        sync_lds();
    }

    // 4. Wave32 reduction, optional per-row correction, isolated error tracking, and partial/logit emit.
    uint64_t wave_best[MaxRows];
    uint32_t local_row_err[MaxRows];
    uint32_t local_global_err = kErrNone;
#pragma unroll
    for (uint32_t r = 0u; r < MaxRows; ++r) {
        wave_best[r] = kEmptyGreedyKey;
        local_row_err[r] = kErrNone;
    }

#pragma unroll
    for (uint32_t rr = 0u; rr < RowsPerWave; ++rr) {
        const uint32_t local_v = base_v + rr;
        if (local_v >= n_local) continue;
        const bool w_bad = wave32_any(w_row_bad[rr]);
        if (lane == 0u && w_bad) local_global_err |= kErrNonFiniteWeight;

#pragma unroll
        for (uint32_t r = 0u; r < MaxRows; ++r) {
            if (r >= table.num_rows || table.rows[r].mode == RowMode::kInactive) continue;
            const HeadSeqRowDesc &d = table.rows[r];
            const float dot = sum_wave32_f32(acc[rr][r]);
            if (lane == 0u) {
                uint32_t err_bits = kErrNone;
                if (w_bad) err_bits |= kErrNonFiniteWeight;
                if (lds_x_bad[r] != 0u) err_bits |= kErrNonFiniteInput;
                if (!is_finite_f32(dot)) err_bits |= kErrNonFiniteLogit;

                float val = dot;
                bool grammar_masked = false;
                if (err_bits == kErrNone && d.corr_kind != CorrKind::kNone) {
                    if (!corr_f32 || d.corr_slot >= corr_num_slots || local_v >= corr_stride) {
                        err_bits |= kErrLaunchContract;
                    } else {
                        const float c = corr_f32[size_t(d.corr_slot) * corr_stride + local_v];
                        if (d.corr_kind == CorrKind::kGrammarMaskAllowNegInf && is_neg_inf_f32(c)) {
                            val = c; // legal -INFINITY grammar mask
                            grammar_masked = true;
                        } else if (!is_finite_f32(c)) {
                            err_bits |= kErrNonFiniteCorrection;
                        } else {
                            val = strict_f32_add(dot, c);
                            if (!is_finite_f32(val)) err_bits |= kErrNonFiniteLogit;
                        }
                    }
                }

                if (err_bits != kErrNone) {
                    local_row_err[r] |= err_bits;
                    if ((err_bits & ~kErrGlobalMask) != 0u) local_global_err |= kErrRowFaultPresent;
                } else {
                    if constexpr (Emit == EmitMode::kMixedOrFull) {
                        if (d.mode == RowMode::kFullLogits && logits_f32 &&
                            local_v < logit_stride) {
                            logits_f32[size_t(d.out_slot) * logit_stride + local_v] = val;
                        }
                    }
                    if (!grammar_masked) {
                        const uint64_t key = encode_greedy_key(val, local_v);
                        if (key > wave_best[r]) wave_best[r] = key;
                    }
                }
            }
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < MaxRows; ++r) {
            lds_wave_best[r][wave] = wave_best[r];
            if (local_row_err[r] != kErrNone && r < table.num_rows &&
                table.rows[r].mode != RowMode::kInactive) {
                flag_bits(d_row_err + table.rows[r].out_slot, local_row_err[r]);
            }
        }
        if (local_global_err != kErrNone) flag_bits(d_err, local_global_err);
    }

    sync_lds();

    // 5. Block-level reduction across the 8 waves -> 1 coalesced 8B greedy/max partial per active row.
    if (tid < table.num_rows && table.rows[tid].mode != RowMode::kInactive) {
        uint64_t best = kEmptyGreedyKey;
#pragma unroll
        for (uint32_t w = 0u; w < kWavesPerBlock; ++w) {
            const uint64_t k = lds_wave_best[tid][w];
            if (k > best) best = k;
        }
        partial_keys[size_t(table.rows[tid].out_slot) * partial_stride + bx] = best;
    }
}

// ============================================================================
// Stage 2: Deterministic Greedy/Max Partial Finalize (1 WG per row, zero cross-WG atomics)
// Launch: grid=(table.num_rows, 1, 1), block=(256, 1, 1).
// ============================================================================
template <uint32_t BlockThreads>
__launch_bounds__(BlockThreads, 4)
__global__ void flash_head_greedy_finalize_kernel(
    const uint64_t *__restrict__ partial_keys,
    uint32_t *__restrict__ out_tokens,
    float *__restrict__ out_scores,
    uint32_t *__restrict__ d_err,
    uint32_t *__restrict__ d_row_err,
    uint32_t num_partials,
    uint32_t partial_stride,
    uint32_t col_off,
    HeadRowTable table) {
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    static_assert(BlockThreads == kBlockThreads);
    if (static_cast<int>(warpSize) != int(kWaveSize) ||
        blockDim.x != BlockThreads || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u ||
        !is_ptr_aligned(partial_keys, 8u) || !is_ptr_aligned(out_tokens, 4u) ||
        !is_ptr_aligned(out_scores, 4u) || !is_ptr_aligned(d_err, 4u) ||
        !is_ptr_aligned(d_row_err, 4u)) {
        if (r == 0u && tid == 0u) flag_bits(d_err, kErrLaunchContract);
        return;
    }
    if (r >= table.num_rows || table.rows[r].mode == RowMode::kInactive) return;

    const uint32_t slot = table.rows[r].out_slot;
    const uint64_t *pk = partial_keys + size_t(slot) * partial_stride;

    uint64_t best = kEmptyGreedyKey;
    for (uint32_t i = tid; i < num_partials; i += BlockThreads) {
        const uint64_t k = pk[i];
        if (k > best) best = k;
    }
    best = wave32_max_u64(best);

    __shared__ uint64_t sh_best[kWavesPerBlock];
    if (lane == 0u) sh_best[wave] = best;
    sync_lds();

    if (tid == 0u) {
        uint64_t final_key = kEmptyGreedyKey;
#pragma unroll
        for (uint32_t w = 0u; w < kWavesPerBlock; ++w) {
            if (sh_best[w] > final_key) final_key = sh_best[w];
        }
        const uint32_t g_err = *d_err;
        const uint32_t r_err = d_row_err[slot];
        if ((g_err & kErrGlobalMask) != 0u || r_err != kErrNone) {
            out_tokens[slot] = kPickError;
            out_scores[slot] = bits_to_f32(0xFF800000u);
            return;
        }
        uint32_t tok = kPickError;
        float score = bits_to_f32(0xFF800000u);
        if (!decode_greedy_key(final_key, col_off, tok, score)) {
            flag_bits(d_row_err + slot, kErrAllMasked);
            flag_bits(d_err, kErrRowFaultPresent);
            out_tokens[slot] = kPickError;
            out_scores[slot] = bits_to_f32(0xFF800000u);
        } else {
            out_tokens[slot] = tok;
            out_scores[slot] = score;
        }
    }
}

// ============================================================================
// Typed Host Launcher (dispatches m1 vs m4, Vec128Lds vs DirectU16, Greedy vs Mixed/Full)
// ============================================================================
template <uint32_t MaxRows, uint32_t RowsPerWave, LoadMode Load, EmitMode Emit>
inline hipError_t dispatch_stage1(const HeadLaunchParams &p, uint32_t gx, hipStream_t stream) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(flash_head_bf16_kernel<MaxRows, RowsPerWave, Load, Emit>),
        dim3(gx, 1u, 1u), dim3(kBlockThreads, 1u, 1u), 0u, stream,
        p.w_bf16, p.x_f32, p.corr_f32, p.logits_f32, p.partial_keys,
        p.d_err, p.d_row_err, p.n_local, p.k_dim, p.x_num_rows,
        p.out_slots_cap, p.logit_stride, p.corr_num_slots, p.corr_stride,
        p.partial_stride, p.table);
    return hipGetLastError();
}

template <uint32_t MaxRows, LoadMode Load, EmitMode Emit>
inline hipError_t dispatch_rpw(const HeadLaunchParams &p, uint32_t gx, hipStream_t stream) {
    switch (p.rows_per_wave) {
        case 1u: return dispatch_stage1<MaxRows, 1u, Load, Emit>(p, gx, stream);
        case 2u: return dispatch_stage1<MaxRows, 2u, Load, Emit>(p, gx, stream);
        default: return dispatch_stage1<MaxRows, 4u, Load, Emit>(p, gx, stream);
    }
}

inline uint32_t launch_flash_head_bf16(const HeadLaunchParams &p, hipStream_t stream,
                                       hipError_t *hip_err_out = nullptr,
                                       const hipDeviceProp_t *props = nullptr) {
    bool all_greedy = false;
    const uint32_t v_err = validate_head_launch(p, all_greedy, props ? props->warpSize : int(kWaveSize));
    if (v_err != kErrNone) return v_err;

    const uint32_t gx = head_grid_x(p.n_local, p.rows_per_wave);
    hipError_t he = hipSuccess;

    if (p.table.num_rows == 1u) {
        if (p.load_mode == LoadMode::kVec128Lds) {
            he = all_greedy
                     ? dispatch_rpw<1u, LoadMode::kVec128Lds, EmitMode::kGreedyOnly>(p, gx, stream)
                     : dispatch_rpw<1u, LoadMode::kVec128Lds, EmitMode::kMixedOrFull>(p, gx, stream);
        } else {
            he = all_greedy
                     ? dispatch_rpw<1u, LoadMode::kDirectU16, EmitMode::kGreedyOnly>(p, gx, stream)
                     : dispatch_rpw<1u, LoadMode::kDirectU16, EmitMode::kMixedOrFull>(p, gx, stream);
        }
    } else {
        if (p.load_mode == LoadMode::kVec128Lds) {
            he = all_greedy
                     ? dispatch_rpw<4u, LoadMode::kVec128Lds, EmitMode::kGreedyOnly>(p, gx, stream)
                     : dispatch_rpw<4u, LoadMode::kVec128Lds, EmitMode::kMixedOrFull>(p, gx, stream);
        } else {
            he = all_greedy
                     ? dispatch_rpw<4u, LoadMode::kDirectU16, EmitMode::kGreedyOnly>(p, gx, stream)
                     : dispatch_rpw<4u, LoadMode::kDirectU16, EmitMode::kMixedOrFull>(p, gx, stream);
        }
    }

    if (he == hipSuccess) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(flash_head_greedy_finalize_kernel<kBlockThreads>),
            dim3(p.table.num_rows, 1u, 1u), dim3(kBlockThreads, 1u, 1u), 0u, stream,
            p.partial_keys, p.out_tokens, p.out_scores, p.d_err, p.d_row_err,
            gx, p.partial_stride, p.col_off, p.table);
        he = hipGetLastError();
    }
    if (hip_err_out) *hip_err_out = he;
    return (he == hipSuccess) ? kErrNone : kErrLaunchContract;
}

} // namespace hip_gfx1151
} // namespace flash_head

#endif
