#ifndef FLASH_COMBINED_LAYER_V4_GFX1151_HIP
#define FLASH_COMBINED_LAYER_V4_GFX1151_HIP
// Combined single-stream Mistral 5 Flash layer kernels + active-mask bridge.
//
// Cleanly namespaced additions:
//   * Q/O BF12+CSR fixture materialization (raw BF16 or packed B12C layout)
//   * shared BF16 W2 fixture materialization
//   * prep kernel (Q from projection, W1 latent input, sparse shared input)
//   * fused W1 -> W2 v3 bridge (uses W1 active/force masks; scans only
//     active neurons for safe_min_exp underflow escalation)
//   * final residual add kernel
//   * legacy DSA M4/M1 baseline kernels (copied from dsa_m4_splitk_bench)
//   * M=1 Split-K FlashDecoding DSA kernels (40 CTAs at U=2048; same DPP dot
//     tree, deterministic split bounds weighting and left-fold merge as M4
//     Split-K)
//   * host launch wrappers for DSA M1/M4 split-K, GDP recurrence, and all
//     additions.

#include <hip/hip_runtime.h>

#include "bf12_csr/bf12_csr_gfx1151.hip"
#include "dsa_m4_splitk/dsa_m4_splitk_gfx1151.hip"
#include "gdp_m4/gdp_m4_gfx1151.hip"
#include "w1_relu2_fused/w1_relu2_fused_gfx1151.hip"
#include "w1_relu2_fused_v2/w1_relu2_fused_v2_gfx1151.hip"
#include "relu2_w2_v3/relu2_w2_v3_gfx1151.hip"
#include "bf16_relu2_w2_v2/bf16_relu2_w2_v2_gfx1151.hip"

#include "flash_combined_layer_v4_spec.hpp"

namespace flash_combined {
namespace gfx1151 {

using namespace ::flash_combined;

// ---------------------------------------------------------------------------
// Deterministic fixture materialization (outside the timed layer window).
// ---------------------------------------------------------------------------
__global__ void qo_raw_fill_kernel(uint16_t* __restrict__ out, uint32_t N,
                                   uint32_t K) {
    const uint32_t total = N * K;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        const uint32_t n = idx / K;
        const uint32_t k = idx % K;
        out[idx] = qo_bf16_bits(n, k);
    }
}

__global__ void qo_packed_sm_fill_kernel(uint8_t* __restrict__ sm, uint32_t N,
                                         uint32_t K, uint32_t k_pad,
                                         const uint8_t* __restrict__ inv) {
    const uint32_t total = N * k_pad;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        const uint32_t n = idx / k_pad;
        const uint32_t k = idx % k_pad;
        if (k >= K) {
            sm[idx] = 0u;
            continue;
        }
        const uint16_t w = qo_bf16_bits(n, k);
        const uint32_t exp = (w >> 7u) & 0xFFu;
        const uint8_t code = inv[exp];
        const uint8_t sc =
            static_cast<uint8_t>(((w >> 15u) << 7u) | (w & 0x7Fu));
        sm[idx] = (code == 15u) ? 0u : sc;
    }
}

__global__ void qo_packed_nib_fill_kernel(uint8_t* __restrict__ nib, uint32_t N,
                                          uint32_t K, uint32_t k_pad,
                                          const uint8_t* __restrict__ inv) {
    const uint32_t half_k = k_pad >> 1u;
    const uint32_t total = N * half_k;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        const uint32_t n = idx / half_k;
        const uint32_t k0 = (idx % half_k) << 1u;
        const uint32_t k1 = k0 + 1u;
        uint32_t c0 = 15u;
        uint32_t c1 = 15u;
        if (k0 < K) {
            const uint16_t w0 = qo_bf16_bits(n, k0);
            c0 = inv[(w0 >> 7u) & 0xFFu];
        }
        if (k1 < K) {
            const uint16_t w1 = qo_bf16_bits(n, k1);
            c1 = inv[(w1 >> 7u) & 0xFFu];
        }
        nib[idx] = static_cast<uint8_t>((c0 & 0xFu) | ((c1 & 0xFu) << 4u));
    }
}

__global__ void shared_w2_fill_kernel(uint16_t* __restrict__ w_col, uint32_t N,
                                      uint32_t K) {
    const uint32_t total = N * K;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        const uint32_t k = idx / N;
        const uint32_t n = idx % N;
        w_col[idx] = shared_bf16_bits(k, n);
    }
}

// ---------------------------------------------------------------------------
// Combined glue kernels.
// ---------------------------------------------------------------------------
__launch_bounds__(256)
__global__ void prep_kernel(const float* __restrict__ proj,
                            float* __restrict__ q_out,
                            float* __restrict__ w1_x,
                            float* __restrict__ shared_x,
                            const uint32_t* __restrict__ keep_bits,
                            uint32_t T) {
    constexpr uint32_t kQPerTok = uint32_t(dsa::H) * uint32_t(dsa::D);
    constexpr uint32_t kSharedWords = (kSharedK + 31u) / 32u;
    const uint32_t n_q = T * kQPerTok;
    const uint32_t n_latent = T * w1fused::kFlashW1Latent;
    const uint32_t n_shared = T * kSharedK;
    const uint32_t limit = n_q > n_shared ? n_q : n_shared;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < limit;
         idx += gridDim.x * blockDim.x) {
        if (q_out != nullptr && idx < n_q) {
            const uint32_t t = idx / kQPerTok;
            const uint32_t j = idx % kQPerTok;
            q_out[idx] = proj[size_t(t) * kHidden + (j % kHidden)];
        }
        if (idx < n_latent) {
            const uint32_t t = idx / w1fused::kFlashW1Latent;
            const uint32_t k = idx % w1fused::kFlashW1Latent;
            w1_x[idx] = proj[size_t(t) * kHidden + (k % kHidden)];
        }
        if (idx < n_shared) {
            const uint32_t t = idx / kSharedK;
            const uint32_t k = idx % kSharedK;
            const uint32_t word = keep_bits[size_t(t) * kSharedWords + (k >> 5u)];
            shared_x[idx] = ((word >> (k & 31u)) & 1u) != 0u
                                ? proj[size_t(t) * kHidden + k]
                                : 0.0f;
        }
    }
}

// Fused W1 -> W2 v3 bridge. W1 active_mask/force_mask already contain the
// static (W2 weight finite/nonfinite) force bits because the caller passes the
// same per-expert force_masks array as W1 force_static. The bridge only scans
// mid for safe_min_exp underflow/nonfinite escalation and compacts counts and
// per-neuron ascending group lists.
__launch_bounds__(256)
__global__ void v3_bridge_kernel(
    const float* __restrict__ mid, const uint32_t* __restrict__ w1_active,
    const uint32_t* __restrict__ w1_force,
    const relu2w2::CompactRouteTable* __restrict__ route,
    const uint32_t* __restrict__ w2_force,
    const uint8_t* __restrict__ safe_min_exp, uint32_t* __restrict__ masks,
    uint16_t* __restrict__ counts, uint8_t* __restrict__ glists,
    uint32_t* __restrict__ err_flag, uint32_t U, uint32_t M, uint32_t K,
    uint32_t top_k, uint32_t num_experts) {
    using namespace relu2w2;
    __shared__ uint32_t s_masks[kMaxBlocks];
    __shared__ uint32_t s_unsafe;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t z = blockIdx.x;
    const bool bad_launch =
        (blockDim.x != kBuildThreads || blockDim.y != 1u || blockDim.z != 1u ||
         gridDim.x != U || gridDim.y != 1u || gridDim.z != 1u || U == 0u ||
         U > kMaxCompactEntries || K == 0u || (K % kMxfp4Block) != 0u ||
         K > kMaxNeurons || mid == nullptr || w1_active == nullptr ||
         w1_force == nullptr || route == nullptr || w2_force == nullptr ||
         safe_min_exp == nullptr || masks == nullptr || counts == nullptr ||
         glists == nullptr || !is_ptr_aligned(mid, 16u) ||
         !is_ptr_aligned(w1_active, 4u) || !is_ptr_aligned(w1_force, 4u) ||
         !is_ptr_aligned(route, 8u) || !is_ptr_aligned(w2_force, 4u) ||
         !is_ptr_aligned(masks, 4u) || !is_ptr_aligned(counts, 2u) ||
         (err_flag != nullptr && !is_ptr_aligned(err_flag, 4u)));
    const uint32_t dim_err = compact_dim_error(M, top_k, num_experts);
    if (bad_launch || dim_err != kErrNone) {
        if (z == 0u && tid == 0u)
            flag_error_dev(err_flag, (bad_launch ? kErrLaunchContract : 0u) | dim_err);
        return;
    }
    if (!wave32_ok_dev()) {
        if (z == 0u && tid == 0u) flag_error_dev(err_flag, kErrLaunchContract);
        return;
    }
    if (z >= U) return;
    const uint32_t G = K >> 5u;
    const CompactRouteEntry entry = route->entries[z];
    const uint32_t ent_err = route_entry_error(entry, M, top_k, num_experts);
    if (ent_err != kErrNone) {
        if (tid == 0u) flag_error_dev(err_flag, ent_err);
        return;
    }
    if (entry.expert_id == kNoExpert) {
        for (uint32_t g = tid; g < G; g += kBuildThreads)
            masks[size_t(z) * G + g] = 0u;
        for (uint32_t j = tid; j < 32u; j += kBuildThreads)
            counts[size_t(z) * 32u + j] = 0u;
        for (uint32_t i = tid; i < 32u * G; i += kBuildThreads)
            glists[size_t(z) * 32u * G + i] = 0u;
        return;
    }

    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(entry, top_k, C, o0, o1, o2, o3);
    const uint32_t eid = uint32_t(entry.expert_id);
    const uint32_t* wa = w1_active + size_t(z) * G;
    const uint32_t* wf = w1_force + size_t(z) * G;
    const uint32_t* w2f = w2_force + size_t(eid) * G;
    const uint8_t* safe_e = safe_min_exp + size_t(eid) * G * 32u;
    if (tid < G) s_masks[tid] = wa[tid] | wf[tid] | w2f[tid];
    if (tid == 0u) s_unsafe = 0u;
    __syncthreads();

    const uint32_t chunk = lane & 7u;
    const uint32_t group_slot = lane >> 3u;
    const uint32_t iter_stride = kBuildWaves * kBuildGroupsPerWave;
    for (uint32_t base = 0u; base < G; base += iter_stride) {
        const uint32_t g = base + wave * kBuildGroupsPerWave + group_slot;
        uint32_t u4 = 0u;
        if (g < G) {
            const uint32_t active = s_masks[g];
            const uint32_t j0 = chunk * 4u;
            if (((active >> j0) & 0xFu) != 0u) {
                const uint8_t* sf = safe_e + size_t(g) * 32u + j0;
                const uint32_t s0 = uint32_t(sf[0]);
                const uint32_t s1 = uint32_t(sf[1]);
                const uint32_t s2 = uint32_t(sf[2]);
                const uint32_t s3 = uint32_t(sf[3]);
                const uint32_t col = (g << 5u) + j0;
                for (uint32_t t = 0u; t < C; ++t) {
                    const uint32_t row = (t == 0u) ? o0 : (t == 1u) ? o1
                                                                   : (t == 2u) ? o2 : o3;
                    const float4 x4 = *reinterpret_cast<const float4*>(
                        mid + size_t(row) * size_t(K) + col);
                    auto classify = [&](float x, uint32_t sfv, uint32_t bit) {
                        const uint32_t bits = f32_to_bits(x);
                        if (is_zero_bits(bits)) return;
                        const uint32_t ef = (bits >> 23u) & 0xFFu;
                        if (ef == 0u || ef == 255u || ef < sfv) u4 |= bit;
                    };
                    classify(x4.x, s0, 1u);
                    classify(x4.y, s1, 2u);
                    classify(x4.z, s2, 4u);
                    classify(x4.w, s3, 8u);
                }
            }
        }
        uint32_t unsafe_word = (u4 & 0xFu) << (chunk * 4u);
        unsafe_word |= v3_shfl_xor_u32(unsafe_word, 4u);
        unsafe_word |= v3_shfl_xor_u32(unsafe_word, 2u);
        unsafe_word |= v3_shfl_xor_u32(unsafe_word, 1u);
        if (g < G && chunk == 0u && unsafe_word != 0u)
            atomicOr(&s_unsafe, unsafe_word);
    }
    __syncthreads();
    const uint32_t unsafe = s_unsafe;
    if (unsafe != 0u && tid < G) s_masks[tid] |= unsafe;
    __syncthreads();
    if (tid < G) masks[size_t(z) * G + tid] = s_masks[tid];
    if (tid < 32u) {
        uint32_t cnt = 0u;
        uint8_t* list = glists + (size_t(z) * 32u + tid) * size_t(G);
        for (uint32_t g = 0u; g < G; ++g) {
            if (((s_masks[g] >> tid) & 1u) != 0u) {
                list[cnt] = uint8_t(g);
                ++cnt;
            }
        }
        counts[size_t(z) * 32u + tid] = uint16_t(cnt);
    }
}

__launch_bounds__(256)
__global__ void residual_add_kernel(
    const float* __restrict__ residual, const float* __restrict__ shared_out,
    const float* __restrict__ routed_slot, uint32_t top_k,
    const float* __restrict__ mixer_out, uint32_t mixer_stride,
    uint32_t mixer_mod, float* __restrict__ out, uint32_t T) {
    const uint32_t total = T * kHidden;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += gridDim.x * blockDim.x) {
        const uint32_t t = idx / kHidden;
        const uint32_t i = idx % kHidden;
        float acc = residual[idx];
        float rsum = 0.0f;
        for (uint32_t sl = 0u; sl < top_k; ++sl) {
            rsum = fc_add(rsum,
                          routed_slot[(size_t(t) * top_k + sl) *
                                          relu2w2::kFlashExpertLatent +
                                      (i % relu2w2::kFlashExpertLatent)]);
        }
        acc = fc_add(acc, shared_out[idx]);
        acc = fc_add(acc, mixer_out[size_t(t) * mixer_stride + (i % mixer_mod)]);
        acc = fc_add(acc, rsum);
        out[idx] = acc;
    }
}

// ---------------------------------------------------------------------------
// Legacy DSA baseline kernels (verified legacy M4 and M1 kernels from
// dsa_m4_splitk_bench, isolated under a distinct namespace).
// ---------------------------------------------------------------------------
namespace dsa_legacy {
using namespace dsa;

template <int T>
inline constexpr int tile = T == M ? 8 : 16;
template <int T>
inline constexpr int threads = T * H * tile<T>;

__device__ __forceinline__ void shape(int blocks, int lanes) {
    if (warpSize != 32 || gridDim.x != unsigned(blocks) ||
        blockDim.x != unsigned(lanes) || gridDim.y != 1 ||
        gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1)
        __builtin_trap();
}
__device__ __forceinline__ int tid() {
    int x;
    asm volatile("v_mov_b32 %0, %1" : "=v"(x) : "v"(int(threadIdx.x)));
    return x;
}

template <int T, class Row>
__device__ __forceinline__ void attention(const float* q, const Row* kv, int rows,
        const Entry* plan, int n, int p0, State* state, float* output,
        unsigned* error) {
    constexpr int B = tile<T>, NN = T * H, L = threads<T>;
    shape(1, L);
    const int id0 = threadIdx.x;
    __shared__ float key[D][B], value[B][D], score[B][NN];
    __shared__ unsigned mask[B];
    __shared__ float scales[B][Row::blocks ? Row::blocks : 1];
    __shared__ Factors factors[B][NN];
    __shared__ Stats stats[NN];
    __shared__ int counts[T];
    __shared__ unsigned failed;
    if (rows < T || p0 < 0 || p0 > rows - T || n < 0 || n > T * K) {
        if (!id0) atomicOr(error, invalid);
        return;
    }
    if (!id0) failed = ok;
    if (id0 < T) counts[id0] = 0;
    if (id0 < NN) stats[id0] = {neg_inf, 0};
    __syncthreads();
    float acc[D / B];
#pragma unroll
    for (int d = 0; d < D / B; ++d) asm volatile("v_mov_b32 %0, 0" : "=v"(acc[d]));
    for (int base = 0; base < n; base += B) {
        int id = tid();
        if (id < B) {
            unsigned m = 0;
            int k = base + id;
            if (k < n) {
                Entry e = plan[k];
                m = e.mask;
                if (e.pos < 0 || e.pos >= rows || !m || m >= (1u << T) ||
                    (k && e.pos <= plan[k - 1].pos) ||
                    e.pos > p0 + (__ffs(m) - 1))
                    atomicOr(&failed, invalid);
                else if constexpr (Row::blocks > 0) {
                    for (int b = 0; b < Row::blocks; ++b)
                        scales[id][b] = kv[e.pos].scale[b];
                }
            }
            mask[id] = m;
        }
        __syncthreads();
        if (failed) {
            if (!id0) atomicOr(error, failed);
            return;
        }
        if (id < T) {
            int c = counts[id];
            for (int r = 0; r < B; ++r) c += (mask[r] >> id) & 1;
            counts[id] = c;
        }
        for (int x = id; x < B * D; x += L) {
            int r = x / D, d = x % D;
            if (mask[r]) {
                const Row& row = kv[plan[base + r].pos];
                if constexpr (Row::blocks > 0) {
                    key[d][r] = row.get(d, scales[r]);
                    value[r][d] = row.get(D + d, scales[r]);
                } else {
                    key[d][r] = row.get(d);
                    value[r][d] = row.get(D + d);
                }
            }
        }
        __syncthreads();
        int i = tid() / B, j = tid() % B;
        if (mask[j] & (1u << (i / H))) {
            float dot = 0;
#pragma unroll 8
            for (int d = 0; d < D; ++d) dot = mac(q[i * D + d], key[d][j], dot);
            score[j][i] = add(dot * 0x1p-4f, 0);
        }
        __syncthreads();
        id = tid();
        if (id < NN) {
            Stats s = stats[id];
#pragma clang loop unroll(disable)
            for (int r = 0; r < B; ++r) {
                int head = tid();
                if (mask[r] & (1u << (head / H))) {
                    Factors f = step(s, score[r][head]);
                    factors[r][tid()] = f;
                }
            }
            stats[tid()] = s;
        }
        __syncthreads();
        i = tid() / B;
        j = tid() % B;
#pragma clang loop unroll(disable)
        for (int r = 0; r < B; ++r) {
            if (!(mask[r] & (1u << (i / H)))) continue;
            Factors f = factors[r][i];
#pragma unroll
            for (int d = 0; d < D / B; ++d)
                acc[d] = combine(acc[d], value[r][j + d * B], f);
        }
        __syncthreads();
    }
    int i = tid() / B, j = tid() % B;
    Stats s = stats[i];
    if (!j) {
        state[i].s = s;
        if (counts[i / H] > K) atomicOr(error, invalid);
        if (!s.sum && output) atomicOr(error, empty);
        if (s.sum && (!isfinite(s.max) || !isfinite(s.sum))) atomicOr(error, nonfinite);
    }
    float inv = s.sum ? 1.f / s.sum : 0;
#pragma unroll
    for (int d = 0; d < D / B; ++d) {
        int col = j + d * B;
        state[i].out[col] = acc[d];
        if (output) output[i * D + col] = acc[d] * inv;
        if (!isfinite(acc[d])) atomicOr(error, nonfinite);
    }
}

template <class Row>
__global__ __launch_bounds__(threads<1>) void dsa_m1_kernel(
    const float* q, const Row* kv, int rows, const Entry* plan, int n,
    int query, State* state, float* out, unsigned* error) {
    attention<1>(q, kv, rows, plan, n, query, state, out, error);
}

template <class Row>
__global__ __launch_bounds__(threads<M>) void dsa_m4_fused_kernel(
    const float* q, const Row* kv, int rows, const Entry* plan, int n, int p0,
    State* state, float* out, unsigned* error) {
    attention<M>(q, kv, rows, plan, n, p0, state, out, error);
}
}  // namespace dsa_legacy

// ---------------------------------------------------------------------------
// M=1 Split-K FlashDecoding DSA (gfx1151 wave32, 40 CTAs at U=2048).
//
// Grid (H/16, S) = (2, 20) = 40 CTAs; block 256 threads = 8 waves. Each wave
// owns two heads (one per 16-lane row) of the single token, so a CTA covers
// 16 heads x 1 token. Arithmetic is identical to dsa_m4_splitk_attn_kernel:
// the same 16-lane DPP dot tree, splitk_step/splitk_combine updates,
// split_bounds partition contract and left-fold split merge. Split states are
// laid out [split * H + head]; counts [split].
// ---------------------------------------------------------------------------
inline constexpr int kDsaM1HeadsPerCta = dsa::kHeadsPerCta;  // 16
inline constexpr int kDsaM1HeadGroups = dsa::H / kDsaM1HeadsPerCta;  // 2
inline constexpr int kDsaM1Threads = 256;  // 8 waves x 32 lanes
inline constexpr int kDsaM1MergeThreads = dsa::kMergeThreads;  // 128

template <class Row>
__global__ __launch_bounds__(kDsaM1Threads) void dsa_m1_splitk_attn_kernel(
    const float* q, const Row* kv, int rows, const dsa::Entry* plan, int n,
    int p0, const int* bounds, int S, dsa::State* split_states,
    int* split_counts, unsigned* error) {
    if (warpSize != 32 || blockDim.x != kDsaM1Threads || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != kDsaM1HeadGroups ||
        gridDim.y != unsigned(S) || gridDim.z != 1)
        __builtin_trap();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head_group = blockIdx.x;
    const int split = blockIdx.y;
    const int pair = warp;  // 0..7
    const int g = lane >> 4;  // 0..1
    const int j = lane & 15;  // dim lane within 16-lane row
    const int head = head_group * kDsaM1HeadsPerCta + 2 * pair + g;
    const int lo = bounds[split];
    const int hi = bounds[split + 1];

    __shared__ __align__(16) float s_kv[dsa::kTile][2 * dsa::D];
    __shared__ unsigned s_err;

    if (tid == 0) {
        bool bad = (S < 1 || n < 0 || n > dsa::K || rows < 1 || p0 < 0 ||
                    p0 > rows - 1 || lo < 0 || hi < lo || hi > n ||
                    (split == 0 && lo != 0) || (split == S - 1 && hi != n));
        s_err = bad ? dsa::invalid : dsa::ok;
    }
    __syncthreads();
    if (s_err) {
        if (tid == 0) atomicOr(error, s_err);
        return;
    }
    for (int k = lo + tid; k < hi; k += kDsaM1Threads) {
        const dsa::Entry e = plan[k];
        const unsigned m = e.mask;
        bool bad = (e.pos < 0 || e.pos >= rows || m != 1u);
        if (!bad && k > 0) bad = (e.pos <= plan[k - 1].pos);
        if (!bad && e.pos > p0) bad = true;
        if (bad) atomicOr(&s_err, dsa::invalid);
    }
    __syncthreads();
    if (s_err) {
        if (tid == 0) atomicOr(error, s_err);
        return;
    }

    float qv[16];
    const float* qbase = q + head * dsa::D;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(qbase + 64 * c + 4 * j);
        qv[4 * c + 0] = v.x;
        qv[4 * c + 1] = v.y;
        qv[4 * c + 2] = v.z;
        qv[4 * c + 3] = v.w;
    }
    dsa::Stats st{dsa::neg_inf, 0.0f};
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    int count = 0;

    for (int base = lo; base < hi; base += dsa::kTile) {
        const int tid_tile = dsa::remat_tid();
        const int cnt = (hi - base < dsa::kTile) ? (hi - base) : dsa::kTile;
        const int load_c = tid_tile & 127;
        const int load_elem = load_c * 4;
        for (int load_r = tid_tile >> 7; load_r < cnt;
             load_r += kDsaM1Threads / 128) {
            const dsa::Entry e = plan[base + load_r];
            const Row& row = kv[e.pos];
            float f0, f1, f2, f3;
            if constexpr (Row::blocks == 0) {
                const uint2 raw =
                    *reinterpret_cast<const uint2*>(&row.data[load_elem]);
                f0 = dsa::half_lo(raw.x);
                f1 = dsa::half_hi(raw.x);
                f2 = dsa::half_lo(raw.y);
                f3 = dsa::half_hi(raw.y);
            } else {
                const int bidx = load_elem / Row::block_elems;
                const float sc = row.scale[bidx];
                const uint32_t raw =
                    *reinterpret_cast<const uint32_t*>(&row.data[load_elem]);
                const bool ok = (sc > 0.0f) && (dsa::bits(sc) < 0x7f800000u);
                const float nanv = dsa::as_float(0x7fc00000u);
                const float g0 = dsa::mul(dsa::e4m3(uint8_t(raw)), sc);
                const float g1 = dsa::mul(dsa::e4m3(uint8_t(raw >> 8)), sc);
                const float g2 = dsa::mul(dsa::e4m3(uint8_t(raw >> 16)), sc);
                const float g3 = dsa::mul(dsa::e4m3(uint8_t(raw >> 24)), sc);
                f0 = ok ? g0 : nanv;
                f1 = ok ? g1 : nanv;
                f2 = ok ? g2 : nanv;
                f3 = ok ? g3 : nanv;
            }
            *reinterpret_cast<float4*>(&s_kv[load_r][load_elem]) =
                make_float4(f0, f1, f2, f3);
        }
        __syncthreads();
        const int jj = tid_tile & 15;
        for (int r = 0; r < cnt; ++r) {
            const float* krow = &s_kv[r][0];
            const float* vrow = &s_kv[r][dsa::D];
            float a0, a1, a2, a3;
            {
                const float4 k0 =
                    *reinterpret_cast<const float4*>(krow + 4 * jj);
                const float4 k1 =
                    *reinterpret_cast<const float4*>(krow + 64 + 4 * jj);
                a0 = dsa::mac(qv[0], k0.x, 0.0f);
                a0 = dsa::mac(qv[1], k0.y, a0);
                a0 = dsa::mac(qv[2], k0.z, a0);
                a0 = dsa::mac(qv[3], k0.w, a0);
                a1 = dsa::mac(qv[4], k1.x, 0.0f);
                a1 = dsa::mac(qv[5], k1.y, a1);
                a1 = dsa::mac(qv[6], k1.z, a1);
                a1 = dsa::mac(qv[7], k1.w, a1);
            }
            {
                const float4 k2 =
                    *reinterpret_cast<const float4*>(krow + 128 + 4 * jj);
                const float4 k3 =
                    *reinterpret_cast<const float4*>(krow + 192 + 4 * jj);
                a2 = dsa::mac(qv[8], k2.x, 0.0f);
                a2 = dsa::mac(qv[9], k2.y, a2);
                a2 = dsa::mac(qv[10], k2.z, a2);
                a2 = dsa::mac(qv[11], k2.w, a2);
                a3 = dsa::mac(qv[12], k3.x, 0.0f);
                a3 = dsa::mac(qv[13], k3.y, a3);
                a3 = dsa::mac(qv[14], k3.z, a3);
                a3 = dsa::mac(qv[15], k3.w, a3);
            }
            float p = dsa::add(dsa::add(a0, a1), dsa::add(a2, a3));
            p = dsa::dpp_add_ror8(p);
            p = dsa::dpp_add_xor1(p);
            p = dsa::dpp_add_xor2(p);
            p = dsa::dpp_add_ror4(p);
            const float score = dsa::add(dsa::mul(p, 0x1p-4f), 0.0f);
            const dsa::Factors f = dsa::splitk_step(st, score);
            {
                const float4 v0 =
                    *reinterpret_cast<const float4*>(vrow + 4 * jj);
                const float4 v1 =
                    *reinterpret_cast<const float4*>(vrow + 64 + 4 * jj);
                acc[0] = dsa::splitk_combine(acc[0], v0.x, f);
                acc[1] = dsa::splitk_combine(acc[1], v0.y, f);
                acc[2] = dsa::splitk_combine(acc[2], v0.z, f);
                acc[3] = dsa::splitk_combine(acc[3], v0.w, f);
                acc[4] = dsa::splitk_combine(acc[4], v1.x, f);
                acc[5] = dsa::splitk_combine(acc[5], v1.y, f);
                acc[6] = dsa::splitk_combine(acc[6], v1.z, f);
                acc[7] = dsa::splitk_combine(acc[7], v1.w, f);
            }
            {
                const float4 v2 =
                    *reinterpret_cast<const float4*>(vrow + 128 + 4 * jj);
                const float4 v3 =
                    *reinterpret_cast<const float4*>(vrow + 192 + 4 * jj);
                acc[8] = dsa::splitk_combine(acc[8], v2.x, f);
                acc[9] = dsa::splitk_combine(acc[9], v2.y, f);
                acc[10] = dsa::splitk_combine(acc[10], v2.z, f);
                acc[11] = dsa::splitk_combine(acc[11], v2.w, f);
                acc[12] = dsa::splitk_combine(acc[12], v3.x, f);
                acc[13] = dsa::splitk_combine(acc[13], v3.y, f);
                acc[14] = dsa::splitk_combine(acc[14], v3.z, f);
                acc[15] = dsa::splitk_combine(acc[15], v3.w, f);
            }
            ++count;
        }
        __syncthreads();
    }

    const int tid2 = dsa::remat_tid();
    const int warp2 = tid2 >> 5;
    const int lane2 = tid2 & 31;
    const int pair2 = warp2;
    const int g2 = lane2 >> 4;
    const int j2 = lane2 & 15;
    const int head2 = int(blockIdx.x) * kDsaM1HeadsPerCta + 2 * pair2 + g2;
    const int split2 = int(blockIdx.y);
    dsa::State& out_state = split_states[size_t(split2) * dsa::H + head2];
    if (j2 == 0) out_state.s = st;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = 64 * c + 4 * j2;
        *reinterpret_cast<float2*>(&out_state.out[col]) =
            make_float2(acc[4 * c + 0], acc[4 * c + 1]);
        // Keep the two 8-byte stores separate: State.out is only 8-byte
        // aligned for even state indices, so a merged 16-byte store would be
        // misaligned.
        asm volatile("" ::: "memory");
        *reinterpret_cast<float2*>(&out_state.out[col + 2]) =
            make_float2(acc[4 * c + 2], acc[4 * c + 3]);
        asm volatile("" ::: "memory");
    }
    if (int(blockIdx.x) == 0 && pair2 == 0 && lane2 == 0)
        split_counts[split2] = count;

    bool bad = (st.sum != 0.0f &&
                (!dsa::finite_bits(st.max) || !dsa::finite_bits(st.sum)));
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        if (!dsa::finite_bits(acc[i])) bad = true;
    if (bad) atomicOr(error, dsa::nonfinite);
}

// Left-fold merge over S partition states for M=1 (H states, 128 threads =
// 4 waves per head, 2 contiguous dims per lane). Order is always P0..P(S-1).
template <bool CHECK_COUNTS>
__device__ __forceinline__ void merge_body_m1(const dsa::State* states, int S,
                                              const int* split_counts,
                                              dsa::State* merged, float* out,
                                              unsigned* error) {
    const int i = blockIdx.x;
    const int dg = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ unsigned s_bad;
    if constexpr (CHECK_COUNTS) {
        if (threadIdx.x == 0) {
            bool bad = (S < 1);
            if (!bad && split_counts) {
                int total = 0;
                for (int s = 0; s < S; ++s) {
                    const int c = split_counts[s];
                    if (c < 0 || c > dsa::K) {
                        bad = true;
                        break;
                    }
                    total += c;
                    if (total > dsa::K) {
                        bad = true;
                        break;
                    }
                }
            }
            s_bad = bad ? dsa::invalid : dsa::ok;
        }
        __syncthreads();
        if (s_bad) {
            if (threadIdx.x == 0) atomicOr(error, s_bad);
            return;
        }
    } else {
        (void)split_counts;
    }
    const int col0 = dg * 64 + 2 * lane;
    dsa::Stats s{dsa::neg_inf, 0.0f};
    float a0 = 0.0f, a1 = 0.0f;
    for (int r = 0; r < S; ++r) {
        const dsa::State& b = states[r * dsa::H + i];
        const float bmax = b.s.max;
        const float bsum = b.s.sum;
        if (bsum == 0.0f && bmax == dsa::neg_inf) continue;
        if (!(bsum > 0.0f) || !dsa::finite_bits(bmax) ||
            !dsa::finite_bits(bsum)) {
            if (lane == 0) atomicOr(error, dsa::invalid);
            return;
        }
        const float2 val = *reinterpret_cast<const float2*>(&b.out[col0]);
        const bool first = !s.sum;
        const dsa::Factors f = dsa::splitk_join(s, dsa::Stats{bmax, bsum});
        if (first) {
            a0 = val.x;
            a1 = val.y;
        } else {
            a0 = dsa::splitk_combine(a0, val.x, f);
            a1 = dsa::splitk_combine(a1, val.y, f);
        }
    }
    if (!s.sum) {
        if (dg == 0 && lane == 0) atomicOr(error, dsa::empty);
        return;
    }
    if (dg == 0 && lane == 0) merged[i].s = s;
    const float inv = 1.0f / s.sum;
    *reinterpret_cast<float2*>(&merged[i].out[col0]) = make_float2(a0, a1);
    if (out)
        *reinterpret_cast<float2*>(&out[i * dsa::D + col0]) =
            make_float2(dsa::mul(a0, inv), dsa::mul(a1, inv));
    if (!dsa::finite_bits(a0) || !dsa::finite_bits(a1) ||
        !dsa::finite_bits(s.sum))
        atomicOr(error, dsa::nonfinite);
}

__global__ __launch_bounds__(kDsaM1MergeThreads) void dsa_m1_splitk_merge_kernel(
    const dsa::State* states, int S, const int* split_counts,
    dsa::State* merged, float* out, unsigned* error) {
    if (warpSize != 32 || blockDim.x != kDsaM1MergeThreads || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != dsa::H || gridDim.y != 1 ||
        gridDim.z != 1)
        __builtin_trap();
    merge_body_m1<true>(states, S, split_counts, merged, out, error);
}

__global__ __launch_bounds__(kDsaM1MergeThreads) void dsa_m1_cp3_merge_kernel(
    const dsa::State* ranks, dsa::State* merged, float* out, unsigned* error) {
    if (warpSize != 32 || blockDim.x != kDsaM1MergeThreads || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != dsa::H || gridDim.y != 1 ||
        gridDim.z != 1)
        __builtin_trap();
    merge_body_m1<false>(ranks, 3, nullptr, merged, out, error);
}

// ---------------------------------------------------------------------------
// Host launch wrappers.
// ---------------------------------------------------------------------------
inline hipError_t launch_qo_raw_fill(uint16_t* out, hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(qo_raw_fill_kernel, dim3(256u, 1u, 1u), dim3(256u, 1u, 1u),
                       0u, stream, out, kQoN, kQoK);
    return hipGetLastError();
}

inline hipError_t launch_qo_packed_fill(uint8_t* slot, const uint8_t* inv,
                                        hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(qo_packed_sm_fill_kernel, dim3(256u, 1u, 1u),
                       dim3(256u, 1u, 1u), 0u, stream,
                       slot + kQoSmOff, kQoN, kQoK, uint32_t(kQoKPad), inv);
    {
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) return e;
    }
    hipLaunchKernelGGL(qo_packed_nib_fill_kernel, dim3(256u, 1u, 1u),
                       dim3(256u, 1u, 1u), 0u, stream, slot + kQoNibOff, kQoN,
                       kQoK, uint32_t(kQoKPad), inv);
    return hipGetLastError();
}

inline hipError_t launch_shared_w2_fill(uint16_t* w_col,
                                        hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(shared_w2_fill_kernel, dim3(256u, 1u, 1u),
                       dim3(256u, 1u, 1u), 0u, stream, w_col, kSharedN,
                       kSharedK);
    return hipGetLastError();
}

inline hipError_t launch_prep(const float* proj, float* q_out, float* w1_x,
                              float* shared_x, const uint32_t* keep_bits,
                              uint32_t T, hipStream_t stream = nullptr) {
    const uint32_t n_q = T * uint32_t(dsa::H) * uint32_t(dsa::D);
    const uint32_t n_shared = T * kSharedK;
    const uint32_t limit = n_q > n_shared ? n_q : n_shared;
    const uint32_t gx = (limit + 255u) / 256u;
    hipLaunchKernelGGL(prep_kernel, dim3(gx == 0u ? 1u : gx, 1u, 1u),
                       dim3(256u, 1u, 1u), 0u, stream, proj, q_out, w1_x,
                       shared_x, keep_bits, T);
    return hipGetLastError();
}

inline hipError_t launch_v3_bridge(
    const float* mid, const uint32_t* w1_active, const uint32_t* w1_force,
    const relu2w2::CompactRouteTable* route, const uint32_t* w2_force,
    const uint8_t* safe_min_exp, uint32_t* masks, uint16_t* counts,
    uint8_t* glists, uint32_t* err_flag, uint32_t U, uint32_t M, uint32_t K,
    uint32_t top_k, uint32_t num_experts, hipStream_t stream = nullptr) {
    if (U == 0u) return hipSuccess;
    hipLaunchKernelGGL(v3_bridge_kernel, dim3(U, 1u, 1u),
                       dim3(relu2w2::kBuildThreads, 1u, 1u), 0u, stream, mid,
                       w1_active, w1_force, route, w2_force, safe_min_exp, masks,
                       counts, glists, err_flag, U, M, K, top_k, num_experts);
    return hipGetLastError();
}

inline hipError_t launch_residual_add(
    const float* residual, const float* shared_out,
    const float* routed_slot, uint32_t top_k, const float* mixer_out,
    uint32_t mixer_stride, uint32_t mixer_mod, float* out, uint32_t T,
    hipStream_t stream = nullptr) {
    const uint32_t total = T * kHidden;
    const uint32_t gx = (total + 255u) / 256u;
    hipLaunchKernelGGL(residual_add_kernel, dim3(gx == 0u ? 1u : gx, 1u, 1u),
                       dim3(256u, 1u, 1u), 0u, stream, residual, shared_out,
                       routed_slot, top_k, mixer_out, mixer_stride, mixer_mod,
                       out, T);
    return hipGetLastError();
}

inline hipError_t launch_dsa_legacy_m1(
    const float* q, const dsa::F16* kv, int rows, const dsa::Entry* plan,
    int n, int query, dsa::State* state, float* out, unsigned* error,
    hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa_legacy::dsa_m1_kernel<dsa::F16>,
                       dim3(1u, 1u, 1u),
                       dim3(dsa_legacy::threads<1>, 1u, 1u), 0u, stream, q, kv,
                       rows, plan, n, query, state, out, error);
    return hipGetLastError();
}

inline hipError_t launch_dsa_legacy_m4(
    const float* q, const dsa::F16* kv, int rows, const dsa::Entry* plan,
    int n, int p0, dsa::State* state, float* out, unsigned* error,
    hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa_legacy::dsa_m4_fused_kernel<dsa::F16>,
                       dim3(1u, 1u, 1u),
                       dim3(dsa_legacy::threads<dsa::M>, 1u, 1u), 0u, stream, q,
                       kv, rows, plan, n, p0, state, out, error);
    return hipGetLastError();
}

inline hipError_t launch_dsa_splitk_attn(
    const float* q, const dsa::F16* kv, int rows, const dsa::Entry* plan,
    int n, int p0, const int* bounds, int S, dsa::State* split_states,
    int* split_counts, unsigned* error, hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa::dsa_m4_splitk_attn_kernel<dsa::F16>,
                       dim3(2u, unsigned(S), 1u),
                       dim3(dsa::kThreads, 1u, 1u), 0u, stream, q, kv, rows,
                       plan, n, p0, bounds, S, split_states, split_counts, error);
    return hipGetLastError();
}

inline hipError_t launch_dsa_splitk_merge(
    const dsa::State* states, int S, const int* split_counts,
    dsa::State* merged, float* out, unsigned* error,
    hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa::dsa_m4_splitk_merge_kernel, dim3(dsa::N, 1u, 1u),
                       dim3(dsa::kMergeThreads, 1u, 1u), 0u, stream, states, S,
                       split_counts, merged, out, error);
    return hipGetLastError();
}

inline hipError_t launch_dsa_m1_splitk_attn(
    const float* q, const dsa::F16* kv, int rows, const dsa::Entry* plan,
    int n, int p0, const int* bounds, int S, dsa::State* split_states,
    int* split_counts, unsigned* error, hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa_m1_splitk_attn_kernel<dsa::F16>,
                       dim3(kDsaM1HeadGroups, unsigned(S), 1u),
                       dim3(kDsaM1Threads, 1u, 1u), 0u, stream, q, kv, rows,
                       plan, n, p0, bounds, S, split_states, split_counts, error);
    return hipGetLastError();
}

inline hipError_t launch_dsa_m1_splitk_merge(
    const dsa::State* states, int S, const int* split_counts,
    dsa::State* merged, float* out, unsigned* error,
    hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa_m1_splitk_merge_kernel, dim3(dsa::H, 1u, 1u),
                       dim3(kDsaM1MergeThreads, 1u, 1u), 0u, stream, states, S,
                       split_counts, merged, out, error);
    return hipGetLastError();
}

inline hipError_t launch_dsa_m1_cp3_merge(
    const dsa::State* ranks, dsa::State* merged, float* out, unsigned* error,
    hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa_m1_cp3_merge_kernel, dim3(dsa::H, 1u, 1u),
                       dim3(kDsaM1MergeThreads, 1u, 1u), 0u, stream, ranks,
                       merged, out, error);
    return hipGetLastError();
}

inline hipError_t launch_dsa_cp3_merge(
    const dsa::State* ranks, dsa::State* merged, float* out, unsigned* error,
    hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(dsa::dsa_cp3_merge_kernel, dim3(dsa::N, 1u, 1u),
                       dim3(dsa::kMergeThreads, 1u, 1u), 0u, stream, ranks,
                       merged, out, error);
    return hipGetLastError();
}

inline hipError_t launch_gdp_m1(
    const gdp::Row* cache, const float* norm, const float* raw, float* state,
    float* hist, float* out, int heads, hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(gdp::gdp_m1_kernel, dim3(unsigned(heads), 1u, 1u),
                       dim3(gdp::threads, 1u, 1u), 0u, stream, cache, norm, raw,
                       state, hist, out);
    return hipGetLastError();
}

inline hipError_t launch_gdp_m4_final(
    const gdp::Row* cache, const float* norm, const float* raw, float* state,
    float* hist, float* out, int heads, hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(
        gdp::gdp_m4_fused_kernel<gdp::Store::final_state>,
        dim3(unsigned(heads), 1u, 1u), dim3(gdp::threads, 1u, 1u), 0u, stream,
        cache, norm, raw, state, hist, out, nullptr, nullptr);
    return hipGetLastError();
}

}  // namespace gfx1151
}  // namespace flash_combined

#endif  // FLASH_COMBINED_LAYER_V4_GFX1151_HIP
