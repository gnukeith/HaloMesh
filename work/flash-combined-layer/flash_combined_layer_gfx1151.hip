#ifndef FLASH_COMBINED_LAYER_GFX1151_HIP
#define FLASH_COMBINED_LAYER_GFX1151_HIP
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
//   * host launch wrappers for DSA split-K, GDP recurrence, and all additions.

#include <hip/hip_runtime.h>

#include "bf12_csr/bf12_csr_gfx1151.hip"
#include "dsa_m4_splitk/dsa_m4_splitk_gfx1151.hip"
#include "gdp_m4/gdp_m4_gfx1151.hip"
#include "w1_relu2_fused/w1_relu2_fused_gfx1151.hip"
#include "relu2_w2_v3/relu2_w2_v3_gfx1151.hip"
#include "bf16_relu2_w2_v2/bf16_relu2_w2_v2_gfx1151.hip"

#include "flash_combined_layer_spec.hpp"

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

#endif  // FLASH_COMBINED_LAYER_GFX1151_HIP
