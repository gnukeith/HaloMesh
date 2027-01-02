#include <hip/hip_runtime.h>
#include "dsa_m4_splitk_spec.hpp"

#if defined(__HIP_DEVICE_COMPILE__)
#if !defined(__gfx1151__) || !defined(__GFX11__)
#error "DSA Split-K requires gfx1151"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "DSA Split-K requires wave32"
#endif
#endif

namespace dsa {

// 16-lane DPP reduction within each wave32 row. DPP applies to src0; with the
// same register in src0/src1 each step is perm(src) + src. The four steps
// (ror8, xor1, xor2, ror4) leave all 16 lanes of a row bit-identical; the last
// ror4 flips bit2 because the value is already independent of bit3.
// Rematerialize the local id in the epilogue so tap/head indices do not stay
// live in VGPRs across the row loop.
__device__ __forceinline__ int remat_tid() {
#if defined(__HIP_DEVICE_COMPILE__)
    int x;
    asm volatile("v_mov_b32 %0, %1" : "=v"(x) : "v"(int(threadIdx.x)));
    return x;
#else
    return int(threadIdx.x);
#endif
}

// IEEE binary16 -> binary32. gfx1151 denorm mode 3 (no flush) makes the
// hardware conversion bit-exact for all non-NaN patterns, including subnormals
// and infinities; NaNs are remapped to the same quiet payload as spec half().
__device__ __forceinline__ float half_lo(uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    float f;
    asm("v_cvt_f32_f16 %0, %1.l" : "=v"(f) : "v"(w));
    if ((w & 0x7fffu) > 0x7c00u)
        f = as_float(0x7fc00000u | ((w & 0x3ffu) << 13) | ((w & 0x8000u) << 16));
    return f;
#else
    return half(uint16_t(w));
#endif
}

__device__ __forceinline__ float half_hi(uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    float f;
    asm("v_cvt_f32_f16 %0, %1.h" : "=v"(f) : "v"(w));
    if (((w >> 16) & 0x7fffu) > 0x7c00u)
        f = as_float(0x7fc00000u | (((w >> 16) & 0x3ffu) << 13) | (w & 0x80000000u));
    return f;
#else
    return half(uint16_t(w >> 16));
#endif
}

__device__ __forceinline__ float dpp_add_ror8(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_add_f32_dpp %0, %1, %1 row_ror:8 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(x));
    return r;
#else
    return x;
#endif
}
__device__ __forceinline__ float dpp_add_xor1(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(x));
    return r;
#else
    return x;
#endif
}
__device__ __forceinline__ float dpp_add_xor2(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(x));
    return r;
#else
    return x;
#endif
}
__device__ __forceinline__ float dpp_add_ror4(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_add_f32_dpp %0, %1, %1 row_ror:4 row_mask:0xf bank_mask:0xf" : "=v"(r) : "v"(x));
    return r;
#else
    return x;
#endif
}

inline constexpr int kTile = 8;
inline constexpr int kHeadsPerCta = 16;
inline constexpr int kThreads = 1024;
inline constexpr int kHeadGroups = H / kHeadsPerCta;
inline constexpr int kMergeThreads = 128;

// Grid (H/kHeadsPerCta, S) x 1024 threads. Each wave owns two heads (one per
// 16-lane row) and one token; a CTA therefore covers 16 heads x 4 tokens.
// All 32 waves share the TILE-row K/V buffer in LDS, decoded once per row into
// F32 so F16/FP8 decode and F16->F32 rounding happen once per row, not once
// per head/token wave. Split states are laid out [split * N + token*H + head].
template<class Row>
__global__ __launch_bounds__(kThreads) void dsa_m4_splitk_attn_kernel(
        const float* q, const Row* kv, int rows,
        const Entry* plan, int n, int p0,
        const int* bounds, int S,
        State* split_states, int* split_counts, unsigned* error) {
    if (warpSize != 32 || blockDim.x != kThreads || blockDim.y != 1 || blockDim.z != 1 ||
        gridDim.x != kHeadGroups || gridDim.y != unsigned(S) || gridDim.z != 1)
        __builtin_trap();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head_group = blockIdx.x;
    const int split = blockIdx.y;
    const int tok = warp >> 3;              // 0..3
    const int pair = warp & 7;              // 0..7
    const int g = lane >> 4;                // 0..1
    const int j = lane & 15;                // dim lane within 16-lane row
    const int head = head_group * kHeadsPerCta + 2 * pair + g;
    const int lo = bounds[split];
    const int hi = bounds[split + 1];

    __shared__ __align__(16) float s_kv[kTile][2 * D];
    __shared__ unsigned s_mask[kTile];
    __shared__ unsigned s_err;

    if (tid == 0) {
        bool bad = (S < 1 || n < 0 || n > M * K || rows < M || p0 < 0 ||
                    p0 > rows - M || lo < 0 || hi < lo || hi > n ||
                    (split == 0 && lo != 0) || (split == S - 1 && hi != n));
        s_err = bad ? invalid : ok;
    }
    __syncthreads();
    if (s_err) {
        if (tid == 0) atomicOr(error, s_err);
        return;
    }
    for (int k = lo + tid; k < hi; k += kThreads) {
        const Entry e = plan[k];
        const unsigned m = e.mask;
        bool bad = (e.pos < 0 || e.pos >= rows || m == 0 || m >= (1u << M));
        if (!bad && k > 0) bad = (e.pos <= plan[k - 1].pos);
        if (!bad) {
            const int low = __builtin_ctz(m);
            if (e.pos > p0 + low) bad = true;
        }
        if (bad) atomicOr(&s_err, invalid);
    }
    __syncthreads();
    if (s_err) {
        if (tid == 0) atomicOr(error, s_err);
        return;
    }

    float qv[16];
    const float* qbase = q + (tok * H + head) * D;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 v = *reinterpret_cast<const float4*>(qbase + 64 * c + 4 * j);
        qv[4*c+0] = v.x;
        qv[4*c+1] = v.y;
        qv[4*c+2] = v.z;
        qv[4*c+3] = v.w;
    }
    Stats st{neg_inf, 0.0f};
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    int count = 0;

    for (int base = lo; base < hi; base += kTile) {
        const int tid_tile = remat_tid();
        const int cnt = (hi - base < kTile) ? (hi - base) : kTile;
        const int load_r = tid_tile >> 7;      // 0..7
        const int load_c = tid_tile & 127;     // 0..127
        const int load_elem = load_c * 4;      // 0,4,...,508
        if (load_r < cnt) {
            const Entry e = plan[base + load_r];
            if (load_c == 0) s_mask[load_r] = e.mask;
            const Row& row = kv[e.pos];
            float f0, f1, f2, f3;
            if constexpr (Row::blocks == 0) {
                const uint2 raw = *reinterpret_cast<const uint2*>(&row.data[load_elem]);
                f0 = half_lo(raw.x);
                f1 = half_hi(raw.x);
                f2 = half_lo(raw.y);
                f3 = half_hi(raw.y);
            } else {
                const int bidx = load_elem / Row::block_elems;
                const float sc = row.scale[bidx];
                const uint32_t raw = *reinterpret_cast<const uint32_t*>(&row.data[load_elem]);
                const bool ok = (sc > 0.0f) && (bits(sc) < 0x7f800000u);
                const float nanv = as_float(0x7fc00000u);
                const float g0 = mul(e4m3(uint8_t(raw)), sc);
                const float g1 = mul(e4m3(uint8_t(raw >> 8)), sc);
                const float g2 = mul(e4m3(uint8_t(raw >> 16)), sc);
                const float g3 = mul(e4m3(uint8_t(raw >> 24)), sc);
                f0 = ok ? g0 : nanv;
                f1 = ok ? g1 : nanv;
                f2 = ok ? g2 : nanv;
                f3 = ok ? g3 : nanv;
            }
            *reinterpret_cast<float4*>(&s_kv[load_r][load_elem]) =
                make_float4(f0, f1, f2, f3);
        }
        __syncthreads();
        const int j = tid_tile & 15;
        const unsigned token_bit = 1u << ((tid_tile >> 8) & 3);
        for (int r = 0; r < cnt; ++r) {
            if (!(s_mask[r] & token_bit)) continue;
            const float* krow = &s_kv[r][0];
            const float* vrow = &s_kv[r][D];
            float a0, a1, a2, a3;
            {
                const float4 k0 = *reinterpret_cast<const float4*>(krow + 4 * j);
                const float4 k1 = *reinterpret_cast<const float4*>(krow + 64 + 4 * j);
                a0 = mac(qv[0], k0.x, 0.0f);
                a0 = mac(qv[1], k0.y, a0);
                a0 = mac(qv[2], k0.z, a0);
                a0 = mac(qv[3], k0.w, a0);
                a1 = mac(qv[4], k1.x, 0.0f);
                a1 = mac(qv[5], k1.y, a1);
                a1 = mac(qv[6], k1.z, a1);
                a1 = mac(qv[7], k1.w, a1);
            }
            {
                const float4 k2 = *reinterpret_cast<const float4*>(krow + 128 + 4 * j);
                const float4 k3 = *reinterpret_cast<const float4*>(krow + 192 + 4 * j);
                a2 = mac(qv[8], k2.x, 0.0f);
                a2 = mac(qv[9], k2.y, a2);
                a2 = mac(qv[10], k2.z, a2);
                a2 = mac(qv[11], k2.w, a2);
                a3 = mac(qv[12], k3.x, 0.0f);
                a3 = mac(qv[13], k3.y, a3);
                a3 = mac(qv[14], k3.z, a3);
                a3 = mac(qv[15], k3.w, a3);
            }
            float p = add(add(a0, a1), add(a2, a3));
            p = dpp_add_ror8(p);
            p = dpp_add_xor1(p);
            p = dpp_add_xor2(p);
            p = dpp_add_ror4(p);
            const float score = add(mul(p, 0x1p-4f), 0.0f);
            const Factors f = splitk_step(st, score);
            {
                const float4 v0 = *reinterpret_cast<const float4*>(vrow + 4 * j);
                const float4 v1 = *reinterpret_cast<const float4*>(vrow + 64 + 4 * j);
                acc[0]  = splitk_combine(acc[0],  v0.x, f);
                acc[1]  = splitk_combine(acc[1],  v0.y, f);
                acc[2]  = splitk_combine(acc[2],  v0.z, f);
                acc[3]  = splitk_combine(acc[3],  v0.w, f);
                acc[4]  = splitk_combine(acc[4],  v1.x, f);
                acc[5]  = splitk_combine(acc[5],  v1.y, f);
                acc[6]  = splitk_combine(acc[6],  v1.z, f);
                acc[7]  = splitk_combine(acc[7],  v1.w, f);
            }
            {
                const float4 v2 = *reinterpret_cast<const float4*>(vrow + 128 + 4 * j);
                const float4 v3 = *reinterpret_cast<const float4*>(vrow + 192 + 4 * j);
                acc[8]  = splitk_combine(acc[8],  v2.x, f);
                acc[9]  = splitk_combine(acc[9],  v2.y, f);
                acc[10] = splitk_combine(acc[10], v2.z, f);
                acc[11] = splitk_combine(acc[11], v2.w, f);
                acc[12] = splitk_combine(acc[12], v3.x, f);
                acc[13] = splitk_combine(acc[13], v3.y, f);
                acc[14] = splitk_combine(acc[14], v3.z, f);
                acc[15] = splitk_combine(acc[15], v3.w, f);
            }
            ++count;
        }
        __syncthreads();
    }

    const int tid2 = remat_tid();
    const int warp2 = tid2 >> 5;
    const int lane2 = tid2 & 31;
    const int tok2 = warp2 >> 3;
    const int pair2 = warp2 & 7;
    const int g2 = lane2 >> 4;
    const int j2 = lane2 & 15;
    const int head2 = int(blockIdx.x) * kHeadsPerCta + 2 * pair2 + g2;
    const int split2 = int(blockIdx.y);
    State& out_state = split_states[split2 * N + tok2 * H + head2];
    if (j2 == 0) out_state.s = st;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = 64 * c + 4 * j2;
        *reinterpret_cast<float2*>(&out_state.out[col]) =
            make_float2(acc[4*c+0], acc[4*c+1]);
        // Keep the two 8-byte stores separate: State.out is only 8-byte aligned
        // for even state indices, so a merged 16-byte store would be misaligned.
        asm volatile("" ::: "memory");
        *reinterpret_cast<float2*>(&out_state.out[col + 2]) =
            make_float2(acc[4*c+2], acc[4*c+3]);
        asm volatile("" ::: "memory");
    }
    if (pair2 == 0 && lane2 == 0) split_counts[tok2 * S + split2] = count;

    bool bad = (st.sum != 0.0f && (!finite_bits(st.max) || !finite_bits(st.sum)));
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        if (!finite_bits(acc[i])) bad = true;
    if (bad) atomicOr(error, nonfinite);
}

// Deterministic left-fold merge over S partition states. Four waves per
// (token,head) state each own 64 of the 256 output dims (2 contiguous dims per
// lane, 8-byte aligned float2 loads/stores). Order is always P0, P1, ..., P(S-1).
template<bool CHECK_COUNTS>
__device__ __forceinline__ void merge_body(const State* states, int S,
        const int* split_counts, State* merged, float* out, unsigned* error) {
    const int i = blockIdx.x;
    const int dg = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ unsigned s_bad;
    if constexpr (CHECK_COUNTS) {
        if (threadIdx.x == 0) {
            bool bad = (S < 1);
            if (!bad && split_counts) {
                const int t = i / H;
                int total = 0;
                for (int s = 0; s < S; ++s) {
                    const int c = split_counts[t * S + s];
                    if (c < 0 || c > K) { bad = true; break; }
                    total += c;
                    if (total > K) { bad = true; break; }
                }
            }
            s_bad = bad ? invalid : ok;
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
    Stats s{neg_inf, 0.0f};
    float a0 = 0.0f, a1 = 0.0f;
    for (int r = 0; r < S; ++r) {
        const State& b = states[r * N + i];
        const float bmax = b.s.max;
        const float bsum = b.s.sum;
        if (bsum == 0.0f && bmax == neg_inf) continue;
        if (!(bsum > 0.0f) || !finite_bits(bmax) || !finite_bits(bsum)) {
            if (lane == 0) atomicOr(error, invalid);
            return;
        }
        const float2 val = *reinterpret_cast<const float2*>(&b.out[col0]);
        const bool first = !s.sum;
        const Factors f = splitk_join(s, Stats{bmax, bsum});
        if (first) {
            a0 = val.x;
            a1 = val.y;
        } else {
            a0 = splitk_combine(a0, val.x, f);
            a1 = splitk_combine(a1, val.y, f);
        }
    }
    if (!s.sum) {
        if (dg == 0 && lane == 0) atomicOr(error, empty);
        return;
    }
    if (dg == 0 && lane == 0) merged[i].s = s;
    const float inv = 1.0f / s.sum;
    *reinterpret_cast<float2*>(&merged[i].out[col0]) = make_float2(a0, a1);
    if (out)
        *reinterpret_cast<float2*>(&out[i * D + col0]) =
            make_float2(mul(a0, inv), mul(a1, inv));
    if (!finite_bits(a0) || !finite_bits(a1) || !finite_bits(s.sum))
        atomicOr(error, nonfinite);
}

__global__ __launch_bounds__(kMergeThreads) void dsa_m4_splitk_merge_kernel(
        const State* states, int S, const int* split_counts,
        State* merged, float* out, unsigned* error) {
    if (warpSize != 32 || blockDim.x != kMergeThreads || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != N || gridDim.y != 1 || gridDim.z != 1)
        __builtin_trap();
    merge_body<true>(states, S, split_counts, merged, out, error);
}

__global__ __launch_bounds__(kMergeThreads) void dsa_cp3_merge_kernel(
        const State* ranks, State* merged, float* out, unsigned* error) {
    if (warpSize != 32 || blockDim.x != kMergeThreads || blockDim.y != 1 ||
        blockDim.z != 1 || gridDim.x != N || gridDim.y != 1 || gridDim.z != 1)
        __builtin_trap();
    merge_body<false>(ranks, 3, nullptr, merged, out, error);
}

} // namespace dsa
