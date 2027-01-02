#pragma once

#include <hip/hip_runtime.h>
#include "flash_prefill_gdp_spec.hpp"

#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__gfx1151__) || !defined(__GFX11__)
#error "flash_prefill_gdp_gfx1151 requires gfx1151"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "flash_prefill_gdp_gfx1151 requires wave32"
#endif
#endif

namespace gdp_wy {

inline constexpr int ARM_A_PREP_THREADS = 128; // 4 waves/CTA
inline constexpr int ARM_A_SEQ_THREADS = 32 * (V / 4); // 512 (16 waves/CTA, 4 V-rows/wave)
inline constexpr int WY_S1_THREADS = 256;      // 8 waves/CTA
inline constexpr int WY_S2_THREADS = 128;      // 4 waves/CTA
inline constexpr int WY_RMS_THREADS = 128;     // 4 waves/CTA (2 rows/wave = 8 rows/CTA)

static_assert(V % V_TILE == 0 && (V / V_TILE) == 8);
static_assert(L == R * B && L == 48 && B == 16);

#pragma clang fp contract(off)

template <int Width>
__device__ __forceinline__ float wave_dot(const float* a, const float* b) {
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc = wy_mac(a[j], b[j], acc);
    #pragma unroll
    for (int d = Width / 2; d > 0; d /= 2) acc = wy_add(acc, __shfl_xor(acc, d, Width));
    return acc;
}

__device__ __forceinline__ float device_mix_channel(
        const float* hist_in, const float* raw, const float* conv,
        int h_count, int gtok, int c, uint32_t& local_err) {
    const int stride = h_count * C;
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int gpos = gtok + j - 3;
        const float x = (gpos < 0) ? hist_in[size_t(c) * 3 + (gpos + 3)]
                                   : raw[size_t(gpos) * stride + c];
        const float w = conv[size_t(c) * 4 + j];
        if (!wy_isfinite(x) || !wy_isfinite(w)) local_err |= ERR_NONFINITE;
        acc = wy_mac(x, w, acc);
    }
    return wy_silu_checked(acc, local_err);
}

__device__ __forceinline__ void device_advance_hist_head(
        const float* hist_in, const float* raw, float* hist_out,
        int h_count, int m_tokens, int h, int tid, int nthreads, uint32_t& local_err) {
    const int stride = h_count * C;
    const int c_begin = h * C;
    const int c_end = c_begin + C;
    for (int c = c_begin + tid; c < c_end; c += nthreads) {
        const float h0 = hist_in[size_t(c) * 3 + 0];
        const float h1 = hist_in[size_t(c) * 3 + 1];
        const float h2 = hist_in[size_t(c) * 3 + 2];
        if (!wy_isfinite(h0) || !wy_isfinite(h1) || !wy_isfinite(h2)) local_err |= ERR_NONFINITE;
        const float win[3] = {h0, h1, h2};
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int pos = m_tokens + j;
            const float val = (pos < 3) ? win[pos] : raw[size_t(pos - 3) * stride + c];
            if (!wy_isfinite(val)) local_err |= ERR_NONFINITE;
            hist_out[size_t(c) * 3 + j] = val;
        }
    }
}

// ============================================================================
// Arm A (Strong Sequential Baseline): parallel prepare + 16-wave Tile seq loop
// ============================================================================

__global__ __launch_bounds__(ARM_A_PREP_THREADS) void arm_a_prepare_kernel(
        const float* __restrict__ raw, const float* __restrict__ alpha,
        const float* __restrict__ beta, const float* __restrict__ gate,
        const float* __restrict__ conv, const float* __restrict__ a,
        const float* __restrict__ bias, const float* __restrict__ hist_in,
        Row* __restrict__ cache, int m_tokens, uint32_t* __restrict__ d_err) {
    if (warpSize != 32 || blockDim.x != ARM_A_PREP_THREADS ||
        gridDim.x != uint32_t(m_tokens) || gridDim.y < 1u || gridDim.y > uint32_t(MAX_HEADS) ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1) {
        __builtin_trap();
    }
    const int t = int(blockIdx.x);
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int wave = int(threadIdx.x >> 5);
    const int lane = int(threadIdx.x & 31);
    const int rec = t * H + h;
    Row& out = cache[rec];
    uint32_t local_err = ERR_NONE;

    if (wave == 0) {
        float qv[4];
        const int j0 = lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            qv[j] = device_mix_channel(hist_in, raw, conv, H, t, h * K + j0 + j, local_err);
        float ssq = wave_dot<32>(qv, qv);
        if (!wy_isfinite(ssq)) {
            local_err |= ERR_NONFINITE;
            ssq = 0.0f;
        }
        const float inv = 1.0f / sqrtf(wy_add(ssq, l2_eps));
        #pragma unroll
        for (int j = 0; j < 4; ++j) out.q[j0 + j] = qv[j] * inv;

        if (lane < 16) {
            const int g0 = lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                out.gate[g0 + j] = wy_silu_checked(gate[size_t(rec) * V + g0 + j], local_err);
        }
        if (lane == 0) {
            out.decay = wy_decay_checked(alpha[rec], bias[h], a[h], local_err);
        }
    } else {
        const int r = wave - 1;
        const int slot = r * H + h;
        float kv[4];
        const int j0 = lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            kv[j] = device_mix_channel(hist_in, raw, conv, H, t, (H + slot) * K + j0 + j, local_err);
        float ssq = wave_dot<32>(kv, kv);
        if (!wy_isfinite(ssq)) {
            local_err |= ERR_NONFINITE;
            ssq = 0.0f;
        }
        const float inv = 1.0f / sqrtf(wy_add(ssq, l2_eps));
        #pragma unroll
        for (int j = 0; j < 4; ++j) out.k[r][j0 + j] = kv[j] * inv;

        const int v0 = lane * 2;
        const int vc_base = (1 + R) * H * K + slot * V;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            out.v[r][v0 + j] = device_mix_channel(hist_in, raw, conv, H, t, vc_base + v0 + j, local_err);

        if (lane == 0)
            out.beta[r] = wy_sigmoid_checked(beta[size_t(t * R + r) * H + h], local_err);
    }

    if (local_err != ERR_NONE && d_err) atomicOr(d_err, local_err);
}

struct SeqTile {
    float x[4][4];

    __device__ __forceinline__ void load(const float* src, uint32_t& local_err) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __builtin_memcpy(x[i], __builtin_assume_aligned(src + i * K, 16), 16);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!wy_isfinite(x[i][j])) local_err |= ERR_NONFINITE;
            }
        }
    }

    __device__ __forceinline__ void store(float* dst, uint32_t& local_err) const {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!wy_isfinite(x[i][j])) local_err |= ERR_NONFINITE;
            }
            __builtin_memcpy(__builtin_assume_aligned(dst + i * K, 16), x[i], 16);
        }
    }

    __device__ __forceinline__ void step(const Row& p, int v, int k, uint32_t& local_err) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) x[i][j] *= p.decay;
        }
        #pragma clang loop unroll(disable)
        for (int r = 0; r < R; ++r) {
            float key[4];
            __builtin_memcpy(key, p.k[r] + k, 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float d_dot = wave_dot<32>(x[i], key);
                if (!wy_isfinite(d_dot)) {
                    local_err |= ERR_NONFINITE;
                    d_dot = 0.0f;
                }
                const float delta = wy_sub(p.v[r][v + i], d_dot) * p.beta[r];
                #pragma unroll
                for (int j = 0; j < 4; ++j) x[i][j] = wy_mac(delta, key[j], x[i][j]);
            }
        }
    }
};

__global__ __launch_bounds__(ARM_A_SEQ_THREADS) void arm_a_seq_kernel(
        const Row* __restrict__ cache, const float* __restrict__ norm,
        const float* __restrict__ raw, const float* __restrict__ s_in,
        const float* __restrict__ hist_in, float* __restrict__ s_out,
        float* __restrict__ hist_out, float* __restrict__ out,
        int m_tokens, uint32_t* __restrict__ d_err) {
    if (warpSize != 32 || blockDim.x != ARM_A_SEQ_THREADS ||
        gridDim.x < 1u || gridDim.x > uint32_t(MAX_HEADS) ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) {
        __builtin_trap();
    }
    if (d_err && *d_err != ERR_NONE) return;

    const int H = int(gridDim.x);
    const int h = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int v = wave * 4;
    const int k = lane * 4;
    const size_t s_off = (size_t(h) * V + v) * K + k;

    __shared__ float gated[B][V];
    __shared__ uint32_t s_err;
    if (tid == 0) s_err = ERR_NONE;
    __syncthreads();

    uint32_t local_err = ERR_NONE;
    SeqTile tile;
    tile.load(s_in + s_off, local_err);
    if (local_err != ERR_NONE) atomicOr(&s_err, local_err);
    __syncthreads();
    if (s_err != ERR_NONE) {
        if (tid == 0 && d_err) atomicOr(d_err, s_err);
        return;
    }

    for (int t0 = 0; t0 < m_tokens; t0 += B) {
        const int len_c = (m_tokens - t0) < B ? (m_tokens - t0) : B;
        #pragma clang loop unroll(disable)
        for (int tl = 0; tl < len_c; ++tl) {
            const Row& p = cache[size_t(t0 + tl) * H + h];
            tile.step(p, v, k, local_err);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float core = wave_dot<32>(tile.x[i], p.q + k) * inv_sqrt_k;
                if (lane == 0) gated[tl][v + i] = core * p.gate[v + i];
            }
        }
        if (local_err != ERR_NONE) atomicOr(&s_err, local_err);
        __syncthreads();
        if (s_err != ERR_NONE) {
            if (tid == 0 && d_err) atomicOr(d_err, s_err);
            return;
        }

        if (wave < (len_c + 1) / 2) {
            const int tl = 2 * wave + (lane >> 4);
            const int j0 = (lane & 15) * 4;
            const bool active = tl < len_c;
            float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (active) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    g[i] = gated[tl][j0 + i];
                    if (!wy_isfinite(g[i])) local_err |= ERR_NONFINITE;
                }
            }
            const float ssq = wave_dot<16>(g, g);
            if (active) {
                const float inv = 1.0f / sqrtf(wy_add(ssq / float(V), rms_eps));
                if (!wy_isfinite(inv)) local_err |= ERR_NONFINITE;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float nw = norm[size_t(h) * V + j0 + i];
                    const float y = (g[i] * inv) * nw;
                    if (!wy_isfinite(nw) || !wy_isfinite(y)) local_err |= ERR_NONFINITE;
                    out[(size_t(t0 + tl) * H + h) * V + j0 + i] = y;
                }
            }
        }
        if (local_err != ERR_NONE) atomicOr(&s_err, local_err);
        __syncthreads();
        if (s_err != ERR_NONE) {
            if (tid == 0 && d_err) atomicOr(d_err, s_err);
            return;
        }
    }

    tile.store(s_out + s_off, local_err);
    device_advance_hist_head(hist_in, raw, hist_out, H, m_tokens, h, tid, ARM_A_SEQ_THREADS, local_err);
    if (local_err != ERR_NONE && d_err) atomicOr(d_err, local_err);
}

// ============================================================================
// Arm B ($delusional Exact FP32 Rank-3 Chunkwise WY, B=16, L=48, SC=8, V_TILE=8)
// ============================================================================

// Stage 1 LDS budget: 9,408 + 9,408 + 8,192 + 1,344 + 4 = 28,356 B (~27.7 KiB <= 32 KiB).
__global__ __launch_bounds__(WY_S1_THREADS) void wy_stage1_kernel(
        const float* __restrict__ raw, const float* __restrict__ alpha,
        const float* __restrict__ beta, const float* __restrict__ gate,
        const float* __restrict__ conv, const float* __restrict__ a,
        const float* __restrict__ bias, const float* __restrict__ hist_in,
        float* __restrict__ hist_out, ChunkWork* __restrict__ work,
        int c_start, int total_chunks, int m_tokens, uint32_t* __restrict__ d_err) {
    if (warpSize != 32 || blockDim.x != WY_S1_THREADS ||
        gridDim.x < 1u || gridDim.x > uint32_t(SUPER_CHUNKS) ||
        gridDim.y < 1u || gridDim.y > uint32_t(MAX_HEADS) ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1) {
        __builtin_trap();
    }
    if (d_err && *d_err != ERR_NONE) return;

    __shared__ float A_s[L][L + 1];
    __shared__ float T_s[L][L + 1];
    __shared__ union {
        float q_s[B][K];   // 8,192 B (Phase 1a-1b)
        float k_s[L][32];  // 6,144 B (Phase 1c-1d; first 576 floats hold block-inv tmp)
        float bv_s[32][L]; // 6,144 B (Phase 1e U_T staging)
    } scratch;
    __shared__ float d_tok[B];
    __shared__ float d_pre[B];
    __shared__ float E_s[B][B];
    __shared__ float beta_s[L];
    __shared__ uint32_t s_err;

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = int(blockIdx.y);
    const int H = int(gridDim.y);
    const int chunk = c_start + int(blockIdx.x);
    const int t0 = chunk * B;
    const int len_c = (m_tokens - t0) < B ? (m_tokens - t0) : B;
    ChunkWork& wk = work[size_t(blockIdx.x) * H + h];

    if (tid == 0) s_err = ERR_NONE;
    uint32_t local_err = ERR_NONE;

    if (tid < B) {
        d_tok[tid] = (tid < len_c)
            ? wy_decay_checked(alpha[size_t(t0 + tid) * H + h], bias[h], a[h], local_err)
            : 1.0f;
    }
    if (tid < L) {
        const int lt = tid / R;
        const int r = tid % R;
        beta_s[tid] = (lt < len_c)
            ? wy_sigmoid_checked(beta[size_t((t0 + lt) * R + r) * H + h], local_err)
            : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float prod = 1.0f;
        #pragma unroll
        for (int t = 0; t < B; ++t) {
            prod *= d_tok[t];
            d_pre[t] = prod;
        }
        wk.d_chunk = d_pre[B - 1];
    }
    if (tid < B) {
        const int tw = tid;
        for (int tu = 0; tu < tw; ++tu) E_s[tu][tw] = 0.0f;
        E_s[tw][tw] = 1.0f;
        for (int tu = tw + 1; tu < B; ++tu) E_s[tu][tw] = E_s[tu - 1][tw] * d_tok[tu];
    }

    // Prepare Q [16, 128] -> scratch.q_s
    for (int pass = 0; pass < 2; ++pass) {
        const int lt = pass * 8 + wave;
        const int j0 = lane * 4;
        if (lt < len_c) {
            float qv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                qv[j] = device_mix_channel(hist_in, raw, conv, H, t0 + lt, h * K + j0 + j, local_err);
            float ssq = wave_dot<32>(qv, qv);
            if (!wy_isfinite(ssq)) {
                local_err |= ERR_NONFINITE;
                ssq = 0.0f;
            }
            const float inv = 1.0f / sqrtf(wy_add(ssq, l2_eps));
            #pragma unroll
            for (int j = 0; j < 4; ++j) scratch.q_s[lt][j0 + j] = qv[j] * inv;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) scratch.q_s[lt][j0 + j] = 0.0f;
        }
    }

    // Prepare K [48, 128] -> wk.k_dec (temporarily holds raw normalized K)
    for (int pass = 0; pass < 6; ++pass) {
        const int u = pass * 8 + wave;
        const int lt = u / R;
        const int r = u % R;
        const int j0 = lane * 4;
        if (lt < len_c) {
            const int slot = r * H + h;
            float kv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                kv[j] = device_mix_channel(hist_in, raw, conv, H, t0 + lt, (H + slot) * K + j0 + j, local_err);
            float ssq = wave_dot<32>(kv, kv);
            if (!wy_isfinite(ssq)) {
                local_err |= ERR_NONFINITE;
                ssq = 0.0f;
            }
            const float inv = 1.0f / sqrtf(wy_add(ssq, l2_eps));
            #pragma unroll
            for (int j = 0; j < 4; ++j) wk.k_dec[u][j0 + j] = kv[j] * inv;
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) wk.k_dec[u][j0 + j] = 0.0f;
        }
    }

    // Prepare b*V [64, 48] -> wk.u_t (transposed; overwritten by U^T in Phase 1e)
    for (int pass = 0; pass < 6; ++pass) {
        const int u = pass * 8 + wave;
        const int lt = u / R;
        const int r = u % R;
        const int v0 = lane * 2;
        if (lt < len_c) {
            const int vc_base = (1 + R) * H * K + (r * H + h) * V;
            const float bu = beta_s[u];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float vv = device_mix_channel(hist_in, raw, conv, H, t0 + lt, vc_base + v0 + j, local_err);
                wk.u_t[v0 + j][u] = bu * vv;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 2; ++j) wk.u_t[v0 + j][u] = 0.0f;
        }
    }

    // Prepare gate [16, 64] -> wk.gate
    for (int pass = 0; pass < 2; ++pass) {
        const int lt = pass * 8 + wave;
        const int v0 = lane * 2;
        if (lt < len_c) {
            const size_t base = (size_t(t0 + lt) * H + h) * V + v0;
            #pragma unroll
            for (int j = 0; j < 2; ++j) wk.gate[lt][v0 + j] = wy_silu_checked(gate[base + j], local_err);
        } else {
            #pragma unroll
            for (int j = 0; j < 2; ++j) wk.gate[lt][v0 + j] = 0.0f;
        }
    }

    if (chunk == total_chunks - 1) {
        device_advance_hist_head(hist_in, raw, hist_out, H, m_tokens, h, tid, WY_S1_THREADS, local_err);
    }

    if (local_err != ERR_NONE) atomicOr(&s_err, local_err);
    __syncthreads();
    if (s_err != ERR_NONE) {
        if (tid == 0 && d_err) atomicOr(d_err, s_err);
        return;
    }

    // Phase 1b: Q_scaled -> wk.wq_t[k][48..63] and M_qk -> wk.m_qk[u][t]
    {
        const int k = tid & 127;
        const int half = tid >> 7;
        for (int t = half; t < B; t += 2) {
            wk.wq_t[k][L + t] = (inv_sqrt_k * d_pre[t]) * scratch.q_s[t][k];
        }
    }
    for (int idx = tid; idx < L * B; idx += WY_S1_THREADS) {
        const int u = idx / B;
        const int t = idx % B;
        float val = 0.0f;
        if (t < len_c && u <= t * R + (R - 1)) {
            float kq = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < K; ++j) kq = wy_mac(wk.k_dec[u][j], scratch.q_s[t][j], kq);
            val = (inv_sqrt_k * E_s[t][u / R]) * kq;
        }
        wk.m_qk[u][t] = val;
    }
    __syncthreads(); // scratch.q_s is now free for reuse as k_s / bv_s.

    // Phase 1c: Build strictly lower-triangular A_s = diag(b) * (E o (K K^T)) and init T_s = I
    float acc_a[9]{};
    for (int k0 = 0; k0 < K; k0 += 32) {
        for (int idx = tid; idx < L * 32; idx += WY_S1_THREADS) {
            const int u = idx >> 5;
            const int kk = idx & 31;
            scratch.k_s[u][kk] = wk.k_dec[u][k0 + kk];
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 9; ++p) {
            const int idx = tid + p * WY_S1_THREADS;
            const int u = idx / L;
            const int w = idx % L;
            if (u > w) {
                float s = acc_a[p];
                #pragma unroll 4
                for (int kk = 0; kk < 32; ++kk) s = wy_mac(scratch.k_s[u][kk], scratch.k_s[w][kk], s);
                acc_a[p] = s;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int p = 0; p < 9; ++p) {
        const int idx = tid + p * WY_S1_THREADS;
        const int u = idx / L;
        const int w = idx % L;
        A_s[u][w] = (u > w) ? (beta_s[u] * E_s[u / R][w / R] * acc_a[p]) : 0.0f;
        T_s[u][w] = (u == w) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Phase 1d: Exact block-doubling inversion of (I + A_s): 3 -> 6 -> 12 -> 24 -> 48
    if (tid < B) {
        const int o = tid * R;
        const float a10 = A_s[o + 1][o + 0];
        const float a20 = A_s[o + 2][o + 0];
        const float a21 = A_s[o + 2][o + 1];
        T_s[o + 1][o + 0] = -a10;
        T_s[o + 2][o + 1] = -a21;
        T_s[o + 2][o + 0] = wy_mac(a21, a10, -a20);
    }
    __syncthreads();

    float* tmp = &scratch.k_s[0][0]; // >= 576 floats available
    #pragma unroll
    for (int bs = 3; bs <= 24; bs *= 2) {
        const int pairs = L / (2 * bs);
        const int block_elems = bs * bs;
        const int total_elems = pairs * block_elems;
        for (int e = tid; e < total_elems; e += WY_S1_THREADS) {
            const int p = e / block_elems;
            const int rem = e - p * block_elems;
            const int i = rem / bs;
            const int j = rem - i * bs;
            const int r0 = p * 2 * bs;
            const int r1 = r0 + bs;
            float s = 0.0f;
            for (int m = j; m < bs; ++m) s = wy_mac(A_s[r1 + i][r0 + m], T_s[r0 + m][r0 + j], s);
            tmp[e] = s;
        }
        __syncthreads();
        for (int e = tid; e < total_elems; e += WY_S1_THREADS) {
            const int p = e / block_elems;
            const int rem = e - p * block_elems;
            const int i = rem / bs;
            const int j = rem - i * bs;
            const int r0 = p * 2 * bs;
            const int r1 = r0 + bs;
            float s = 0.0f;
            for (int m = 0; m <= i; ++m) s = wy_mac(T_s[r1 + i][r1 + m], tmp[p * block_elems + m * bs + j], s);
            T_s[r1 + i][r0 + j] = -s;
        }
        __syncthreads();
    }

    // Phase 1e: Compute U_T [64, 48] via two 32-row halves staged in scratch.bv_s
    for (int v0 = 0; v0 < V; v0 += 32) {
        for (int idx = tid; idx < 32 * L; idx += WY_S1_THREADS) {
            const int vl = idx / L;
            const int u = idx % L;
            scratch.bv_s[vl][u] = wk.u_t[v0 + vl][u];
        }
        __syncthreads();
        for (int idx = tid; idx < 32 * L; idx += WY_S1_THREADS) {
            const int vl = idx / L;
            const int u = idx % L;
            float s = 0.0f;
            #pragma unroll 4
            for (int w = 0; w <= u; ++w) s = wy_mac(T_s[u][w], scratch.bv_s[vl][w], s);
            wk.u_t[v0 + vl][u] = s;
        }
        __syncthreads();
    }

    // Compute W_T [128, 48] -> wk.wq_t[k][0..47], coalesced across k = tid & 127
    {
        const int k = tid & 127;
        const int half = tid >> 7;
        for (int ub = half * 24; ub < half * 24 + 24; ub += 8) {
            float acc[8]{};
            for (int w = 0; w < ub + 8; ++w) {
                const float bwk = (beta_s[w] * d_pre[w / R]) * wk.k_dec[w][k];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = wy_mac(T_s[ub + i][w], bwk, acc[i]);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) wk.wq_t[k][ub + i] = acc[i];
        }
        __syncthreads();

        // Scale raw K in wk.k_dec in-place by E_s[15][u/3] = prod_{i=tu+1}^{15} d_i
        for (int u = half; u < L; u += 2) {
            wk.k_dec[u][k] *= E_s[B - 1][u / R];
        }
    }
}

// Stage 2 LDS budget: 4,224 + 1,568 + 544 + 3,264 + 4 = 9,604 B (~9.4 KiB <= 32 KiB).
__global__ __launch_bounds__(WY_S2_THREADS) void wy_stage2_kernel(
        const ChunkWork* __restrict__ work, const float* __restrict__ s_in,
        float* __restrict__ s_out, float* __restrict__ out,
        int c_start, int nc, int m_tokens, uint32_t* __restrict__ d_err) {
    if (warpSize != 32 || blockDim.x != WY_S2_THREADS ||
        gridDim.x < 1u || gridDim.x > uint32_t(MAX_HEADS) ||
        gridDim.y != uint32_t(V / V_TILE) ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1) {
        __builtin_trap();
    }
    if (d_err && *d_err != ERR_NONE) return;

    __shared__ float S_lds[V_TILE][K + 4];
    __shared__ float Delta_lds[V_TILE][L + 1];
    __shared__ float P2_lds[V_TILE][B + 1];
    __shared__ float M_qk_lds[L][B + 1];
    __shared__ uint32_t s_err;

    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int h = int(blockIdx.x);
    const int H = int(gridDim.x);
    const int v_base = int(blockIdx.y) * V_TILE;
    const int k = tid; // 0..127

    if (tid == 0) s_err = ERR_NONE;
    __syncthreads();

    uint32_t local_err = ERR_NONE;
    float s_reg[V_TILE];
    #pragma unroll
    for (int v = 0; v < V_TILE; ++v) {
        const float sv = s_in[(size_t(h) * V + v_base + v) * K + k];
        if (!wy_isfinite(sv)) local_err |= ERR_NONFINITE;
        s_reg[v] = sv;
    }
    if (local_err != ERR_NONE) atomicOr(&s_err, local_err);
    __syncthreads();
    if (s_err != ERR_NONE) {
        if (tid == 0 && d_err) atomicOr(d_err, s_err);
        return;
    }

    for (int ci = 0; ci < nc; ++ci) {
        const ChunkWork& wk = work[size_t(ci) * H + h];
        const int t0 = (c_start + ci) * B;
        const int len_c = (m_tokens - t0) < B ? (m_tokens - t0) : B;

        #pragma unroll
        for (int v = 0; v < V_TILE; ++v) S_lds[v][k] = s_reg[v];
        for (int e = tid; e < L * B; e += WY_S2_THREADS) {
            const int u = e >> 4;
            const int t = e & 15;
            M_qk_lds[u][t] = wk.m_qk[u][t];
        }
        __syncthreads();

        // Phase 2a: P = S[8, 128] @ WQ_T[128, 64] -> Delta_lds (cols 0..47) and P2_lds (cols 48..63)
        {
            const int u = (wave & 1) * 32 + lane;
            const int vb = (wave >> 1) * 4;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (int kk = 0; kk < K; ++kk) {
                const float wv = wk.wq_t[kk][u];
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[i] = wy_mac(S_lds[vb + i][kk], wv, acc[i]);
            }
            if (u < L) {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    Delta_lds[vb + i][u] = wy_sub(wk.u_t[v_base + vb + i][u], acc[i]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) P2_lds[vb + i][u - L] = acc[i];
            }
        }
        __syncthreads();

        // Phase 2b: O = (P2 + Delta @ M_qk^T) * gate (writes unnormalized gated output)
        {
            const int vl = tid / B;
            const int tl = tid % B;
            if (tl < len_c) {
                float o = P2_lds[vl][tl];
                #pragma unroll 4
                for (int u = 0; u < L; ++u) o = wy_mac(Delta_lds[vl][u], M_qk_lds[u][tl], o);
                out[(size_t(t0 + tl) * H + h) * V + v_base + vl] = o * wk.gate[tl][v_base + vl];
            }
        }

        // Phase 2c: S_next = d_chunk * S + Delta @ K_dec (kept in s_reg across chunks)
        {
            const float dc = wk.d_chunk;
            #pragma unroll
            for (int v = 0; v < V_TILE; ++v) s_reg[v] *= dc;
            #pragma unroll 4
            for (int u = 0; u < L; ++u) {
                const float kd = wk.k_dec[u][k];
                #pragma unroll
                for (int v = 0; v < V_TILE; ++v) s_reg[v] = wy_mac(Delta_lds[v][u], kd, s_reg[v]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int v = 0; v < V_TILE; ++v) {
        if (!wy_isfinite(s_reg[v])) local_err |= ERR_NONFINITE;
    }
    if (local_err != ERR_NONE) atomicOr(&s_err, local_err);
    __syncthreads();
    if (s_err != ERR_NONE) {
        if (tid == 0 && d_err) atomicOr(d_err, s_err);
        return;
    }
    #pragma unroll
    for (int v = 0; v < V_TILE; ++v) {
        s_out[(size_t(h) * V + v_base + v) * K + k] = s_reg[v];
    }
}

__global__ __launch_bounds__(WY_RMS_THREADS) void wy_rmsnorm_kernel(
        const float* __restrict__ norm, float* __restrict__ out,
        int m_tokens, int h_count, uint32_t* __restrict__ d_err) {
    if (warpSize != 32 || blockDim.x != WY_RMS_THREADS ||
        blockDim.y != 1 || blockDim.z != 1 || gridDim.y != 1 || gridDim.z != 1) {
        __builtin_trap();
    }
    if (d_err && *d_err != ERR_NONE) return;

    const int tid = int(threadIdx.x);
    const int row = int(blockIdx.x) * 8 + (tid >> 4);
    const int j0 = (tid & 15) * 4;
    const int total_rows = m_tokens * h_count;
    const bool active = row < total_rows;
    uint32_t local_err = ERR_NONE;

    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const size_t off = size_t(row) * V + j0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            g[i] = out[off + i];
            if (!wy_isfinite(g[i])) local_err |= ERR_NONFINITE;
        }
    }
    const float ssq = wave_dot<16>(g, g);
    if (active) {
        const int h = row % h_count;
        const float inv = 1.0f / sqrtf(wy_add(ssq / float(V), rms_eps));
        if (!wy_isfinite(inv)) local_err |= ERR_NONFINITE;
        const size_t off = size_t(row) * V + j0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float nw = norm[size_t(h) * V + j0 + i];
            const float y = (g[i] * inv) * nw;
            if (!wy_isfinite(nw) || !wy_isfinite(y)) local_err |= ERR_NONFINITE;
            out[off + i] = y;
        }
    }
    if (local_err != ERR_NONE && d_err) atomicOr(d_err, local_err);
}

// Launch helpers (no syncs, no allocations, caller owns d_err and pre-allocated buffers).
inline hipError_t launch_arm_a_prepare(
        const float* raw, const float* alpha, const float* beta, const float* gate,
        const float* conv, const float* a, const float* bias, const float* hist_in,
        Row* cache, int h, int m, uint32_t* d_err, hipStream_t stream) {
    arm_a_prepare_kernel<<<dim3(uint32_t(m), uint32_t(h)), ARM_A_PREP_THREADS, 0, stream>>>(
        raw, alpha, beta, gate, conv, a, bias, hist_in, cache, m, d_err);
    return hipGetLastError();
}

inline hipError_t launch_arm_a_seq(
        const Row* cache, const float* norm, const float* raw,
        const float* s_in, const float* hist_in,
        float* s_out, float* hist_out, float* out,
        int h, int m, uint32_t* d_err, hipStream_t stream) {
    arm_a_seq_kernel<<<dim3(uint32_t(h)), ARM_A_SEQ_THREADS, 0, stream>>>(
        cache, norm, raw, s_in, hist_in, s_out, hist_out, out, m, d_err);
    return hipGetLastError();
}

inline hipError_t launch_arm_a(
        const float* raw, const float* alpha, const float* beta, const float* gate,
        const float* conv, const float* a, const float* bias, const float* norm,
        const float* s_in, const float* hist_in,
        Row* cache, float* s_out, float* hist_out, float* out,
        int h, int m, uint32_t* d_err, hipStream_t stream) {
    hipError_t st = launch_arm_a_prepare(raw, alpha, beta, gate, conv, a, bias, hist_in,
                                         cache, h, m, d_err, stream);
    if (st != hipSuccess) return st;
    return launch_arm_a_seq(cache, norm, raw, s_in, hist_in, s_out, hist_out, out,
                            h, m, d_err, stream);
}

inline hipError_t launch_arm_b_wy(
        const float* raw, const float* alpha, const float* beta, const float* gate,
        const float* conv, const float* a, const float* bias, const float* norm,
        const float* s_in, const float* hist_in,
        ChunkWork* work, float* s_out, float* hist_out, float* out,
        int h, int m, uint32_t* d_err, hipStream_t stream) {
    const int total_chunks = num_chunks_for(m);
    for (int c_start = 0; c_start < total_chunks; c_start += SUPER_CHUNKS) {
        const int nc = (total_chunks - c_start) < SUPER_CHUNKS ? (total_chunks - c_start) : SUPER_CHUNKS;
        wy_stage1_kernel<<<dim3(uint32_t(nc), uint32_t(h)), WY_S1_THREADS, 0, stream>>>(
            raw, alpha, beta, gate, conv, a, bias, hist_in, hist_out, work,
            c_start, total_chunks, m, d_err);
        hipError_t st = hipGetLastError();
        if (st != hipSuccess) return st;

        const float* s_src = (c_start == 0) ? s_in : s_out;
        wy_stage2_kernel<<<dim3(uint32_t(h), uint32_t(V / V_TILE)), WY_S2_THREADS, 0, stream>>>(
            work, s_src, s_out, out, c_start, nc, m, d_err);
        st = hipGetLastError();
        if (st != hipSuccess) return st;
    }
    const uint32_t rms_blocks = uint32_t((m * h + 7) / 8);
    wy_rmsnorm_kernel<<<dim3(rms_blocks), WY_RMS_THREADS, 0, stream>>>(
        norm, out, m, h, d_err);
    return hipGetLastError();
}

} // namespace gdp_wy
