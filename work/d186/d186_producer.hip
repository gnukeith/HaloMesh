// D186 optional HIP producer source for coordinator cross-build (NOT built or
// executed in this CPU-only study). Producer-only scope: one fused wave per
// (route entry z, neuron group g) computes the official routed activation,
// MXFP8 E4M3 + E8M0 quantizer, decoded E4M3 act, typed scale and post-rounding
// active mask in one tensor pass. Whole routed expert only:
// Nw1=7168 (G=224), K_live=7168, Nw2=1536, one resident record per expert.
// No weight precision change; loader and consumer are other owners.
//
// Cross-build (dev host only, not a compute node):
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror \
//     -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -mno-wavefrontsize64 -c d186_producer.hip -o d186_producer.o
//
// Unknowns for coordinator parity: device tanhf rounding versus the host
// double-tanh model, and GPU FP denorm mode. Host tests isolate the quantizer
// from tanh so mask/scale/E4M3 parity can be checked separately.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "D186 requires strict IEEE float semantics"
#endif
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32)
#error "D186 requires wave32 (-mno-wavefrontsize64)"
#endif

namespace d169 {

struct E8M0Scale {
    uint8_t code;
};
static_assert(sizeof(E8M0Scale) == 1, "E8M0Scale must be one byte");

struct E4M3 {
    uint8_t code;
};

static constexpr uint32_t kBlock = 32u;
static constexpr uint32_t kWholeNw1 = 7168u;
static constexpr uint32_t kWholeG = 224u;
static constexpr uint32_t kWholeK = 7168u;
static constexpr uint32_t kMaxSlots = 40u;
static constexpr uint32_t kRecInactive = 0xFFFFFFFFu;

// Match d169_bridge.hpp HostErr bit positions for the producer write.
enum ProdErr : uint32_t {
    kErrShape = 1u << 0,
    kErrRec = 1u << 4,
    kErrNonFinite = 1u << 12,
};

__device__ __forceinline__ uint32_t f32_bits(float f) {
    return __builtin_bit_cast(uint32_t, f);
}
__device__ __forceinline__ float bits_f32(uint32_t u) {
    return __builtin_bit_cast(float, u);
}
__device__ __forceinline__ bool is_nan_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u;
}
__device__ __forceinline__ bool is_nonfinite_bits(uint32_t u) {
    return (u & 0x7F800000u) == 0x7F800000u;
}
static __device__ __forceinline__ uint32_t canon_nan_bits() {
    return 0x7FC00000u;
}

__device__ __forceinline__ uint16_t bf16_from_f32_rne(float f) {
    const uint32_t u = f32_bits(f);
    if (is_nan_bits(u)) return uint16_t(0x7FC0u);
    const uint32_t lsb = (u >> 16u) & 1u;
    return uint16_t((u + 0x7FFFu + lsb) >> 16u);
}
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return bits_f32(uint32_t(h) << 16u);
}

// Nearest-even E4M3FN encode, bit-exact with the host reference.
__device__ __forceinline__ E4M3 e4m3_encode(float v) {
    const uint32_t u = f32_bits(v);
    const uint32_t sign = (u >> 31u) & 1u;
    const uint32_t absb = u & 0x7FFFFFFFu;
    if (absb > 0x43E00000u) return E4M3{uint8_t(0x7Fu | (sign << 7u))};
    if (absb == 0u) return E4M3{uint8_t(sign << 7u)};
    const uint32_t exp = (absb >> 23u) & 0xFFu;
    const uint32_t mant = absb & 0x7FFFFFu;
    if (exp <= 120u) {
        const float scaled = __fmul_rn(bits_f32(absb), 512.0f);
        const uint32_t sb = f32_bits(scaled);
        if (sb < 0x3F000000u) return E4M3{uint8_t(sign << 7u)};
        int m = int(scaled);
        const float frac = __fsub_rn(scaled, __int2float_rn(m));
        if (frac > 0.5f) {
            ++m;
        } else if (frac == 0.5f && (m & 1)) {
            ++m;
        }
        return E4M3{uint8_t((sign << 7u) | uint32_t(m))};
    }
    const uint32_t lsb = (mant >> 20u) & 1u;
    uint32_t r = mant + 0x7FFFFu + lsb;
    uint32_t ef = exp - 120u;
    if (r & 0x800000u) {
        r &= 0x7FFFFFu;
        ++ef;
    }
    const uint32_t man3 = r >> 20u;
    if (ef >= 16u) return E4M3{uint8_t(0x7Fu | (sign << 7u))};
    const uint32_t code = (ef << 3u) | man3;
    if (code >= 0x7Fu) return E4M3{uint8_t(0x7Fu | (sign << 7u))};
    return E4M3{uint8_t((sign << 7u) | code)};
}

__device__ __forceinline__ float e4m3_decode(E4M3 c) {
    const uint32_t sign = (uint32_t(c.code) >> 7u) & 1u;
    const uint32_t code = uint32_t(c.code) & 0x7Fu;
    if (code == 0x7Fu) return bits_f32(canon_nan_bits());
    if (code == 0u) return bits_f32(sign << 31u);
    const uint32_t ex = (code >> 3u) & 0xFu;
    const uint32_t man = code & 7u;
    uint32_t bits;
    if (ex == 0u) {
        const uint32_t h = (man >= 4u) ? 2u : ((man >= 2u) ? 1u : 0u);
        const uint32_t ef = uint32_t(127 - 9 + int(h));
        const uint32_t frac = (man << (23u - h)) & 0x7FFFFFu;
        bits = (sign << 31u) | (ef << 23u) | frac;
    } else {
        bits = (sign << 31u) | (uint32_t(ex + 120u) << 23u) | (man << 20u);
    }
    return bits_f32(bits);
}

__device__ __forceinline__ bool e4m3_nonzero(E4M3 c) {
    return (uint32_t(c.code) & 0x7Fu) != 0u;
}

// Routed clamped relu2 with BF16 rounding before square and BF16 output.
// Device tanhf rounding is the declared parity unknown (see file header).
__device__ __forceinline__ uint16_t routed_activation_bf16(float acc) {
    if (is_nan_bits(f32_bits(acc))) return uint16_t(0x7FC0u);
    const float x = __fmul_rn(acc, 0.0625f);
    const float t = tanhf(x);
    const float clamped = __fmul_rn(16.0f, t);
    uint16_t cbf = bf16_from_f32_rne(clamped);
    float relu = bf16_to_f32(cbf);
    const uint32_t rb = f32_bits(relu);
    if (!(relu > 0.0f)) relu = is_nan_bits(rb) ? bits_f32(canon_nan_bits()) : 0.0f;
    return bf16_from_f32_rne(__fmul_rn(relu, relu));
}

__device__ __forceinline__ float warp_max_nonneg(float v) {
    if (is_nan_bits(f32_bits(v))) v = 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, off, 32);
        v = (v < o) ? o : v;
    }
    return v;
}

// One wave per task. Task ordering:
//   [0, U*G)            active route entry (z,g) quantize + post-E4M3 mask
//   [U*G, U*G + S*G)    clear skipped slot (s,g) act/scale only
//   [.., .. + S)        write slot rec/epoch identity (active or sentinel)
// Active slots are read/written once; no second tensor pass.
template <uint32_t G>
__global__ __launch_bounds__(128) void d186_producer_kernel(
    const float* __restrict__ raw, const uint32_t* __restrict__ force_static,
    float* __restrict__ act, E8M0Scale* __restrict__ scale,
    uint32_t* __restrict__ active, uint32_t* __restrict__ force,
    uint32_t* __restrict__ uni, uint32_t* __restrict__ rec,
    uint32_t* __restrict__ slot_epoch, uint32_t* __restrict__ prod_err,
    const uint64_t* __restrict__ route_slot_mask,
    const uint32_t* __restrict__ route_record,
    const uint32_t* __restrict__ plan_rec,
    uint64_t skipped_mask, uint32_t plan_epoch,
    uint32_t Nw1, uint32_t K_live, uint32_t U, uint32_t S, uint32_t Rlay) {
    if (G != kWholeG || Nw1 != kWholeNw1 || K_live != kWholeK || U == 0u ||
        U > kMaxSlots || S == 0u || S > kMaxSlots || Rlay == 0u ||
        plan_epoch == 0u || (skipped_mask >> S) != 0u) {
        atomicOr(prod_err, kErrShape);
        return;
    }
    const uint32_t active_tasks = U * G;
    const uint32_t clear_tasks = S * G;
    const uint32_t total_tasks = active_tasks + clear_tasks + S;
    const uint32_t need_blocks = (total_tasks + 3u) / 4u;
    if (blockDim.x != 128u || blockDim.y != 1u || blockDim.z != 1u ||
        gridDim.y != 1u || gridDim.z != 1u || gridDim.x != need_blocks) {
        if (threadIdx.x == 0u) atomicOr(prod_err, kErrShape);
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t task = blockIdx.x * 4u + wave;
    if (task >= total_tasks) return;

    if (task < active_tasks) {
        const uint32_t z = task / G;
        const uint32_t g = task - z * G;
        const uint64_t slot_mask = route_slot_mask[z];
        if ((slot_mask >> S) != 0u) {
            atomicOr(prod_err, kErrShape);
            return;
        }
        if (slot_mask == 0u) {
            if (lane == 0u) {
                active[size_t(z) * G + g] = 0u;
                force[size_t(z) * G + g] = 0u;
                uni[size_t(z) * G + g] = 0u;
            }
            return;
        }
        const uint32_t record = route_record[z];
        if (record >= Rlay) {
            atomicOr(prod_err, kErrRec);
            return;
        }
        const uint32_t used =
            (g == G - 1u) ? (K_live - (G - 1u) * kBlock) : kBlock;
        const uint32_t valid = (used == kBlock) ? 0xFFFFFFFFu : ((1u << used) - 1u);
        bool any_live = false;
        bool local_nf = false;
        uint64_t sm = slot_mask;
        while (sm != 0u) {
            const uint32_t s = uint32_t(__builtin_ctzll(sm));
            sm &= sm - 1u;
            if (((skipped_mask >> s) & 1u) != 0u) {
                if (lane == 0u) atomicOr(prod_err, kErrRec);
                return;
            }
            const size_t row = size_t(s) * Nw1 + size_t(g) * kBlock;
            uint16_t bf = 0u;
            if (lane < used) {
                const float acc = raw[row + lane];
                const uint32_t ab = f32_bits(acc);
                if (is_nonfinite_bits(ab)) local_nf = true;
                bf = routed_activation_bf16(acc);
                if (is_nan_bits(f32_bits(bf16_to_f32(bf)))) local_nf = true;
            }
            const float mag =
                (lane < used) ? fabsf(bf16_to_f32(bf)) : 0.0f;
            const float peak = warp_max_nonneg(mag);
            const uint32_t pbits = f32_bits(__fmul_rn(peak, 1.0f / 448.0f));
            const uint32_t exponent = (pbits >> 23u) & 0xFFu;
            const uint32_t mantissa = pbits & 0x7FFFFFu;
            const bool round_up =
                (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
            const uint32_t e8 = (exponent + (round_up ? 1u : 0u) < 254u)
                                    ? (exponent + (round_up ? 1u : 0u))
                                    : 254u;
            const float inv =
                (e8 == 0u) ? 0.0f : bits_f32((254u - e8) << 23u);
            E4M3 code{0u};
            float decoded = 0.0f;
            if (lane < used) {
                const float v0 = __fmul_rn(bf16_to_f32(bf), inv);
                const float lo = (448.0f < v0) ? 448.0f : v0;
                const float v = (lo < -448.0f) ? -448.0f : lo;
                code = e4m3_encode(v);
                decoded = e4m3_decode(code);
                if (e4m3_nonzero(code)) any_live = true;
            }
            act[row + lane] = decoded;
            if (lane == 0u) scale[size_t(s) * G + g] = E8M0Scale{uint8_t(e8)};
        }
        const uint32_t word = __ballot_sync(0xFFFFFFFFu, any_live) & valid;
        const uint32_t fword =
            (record < Rlay) ? (force_static[size_t(record) * G + g] & valid) : 0u;
        const uint32_t nfb = __ballot_sync(0xFFFFFFFFu, local_nf);
        if (lane == 0u) {
            active[size_t(z) * G + g] = word;
            force[size_t(z) * G + g] = fword;
            uni[size_t(z) * G + g] = word | fword;
            if (nfb != 0u) atomicOr(prod_err, kErrNonFinite);
        }
        return;
    }

    uint32_t rest = task - active_tasks;
    if (rest < clear_tasks) {
        const uint32_t s = rest / G;
        const uint32_t g = rest - s * G;
        if (((skipped_mask >> s) & 1u) == 0u) return;
        if (lane < kBlock)
            act[size_t(s) * Nw1 + size_t(g) * kBlock + lane] = 0.0f;
        if (lane == 0u) scale[size_t(s) * G + g] = E8M0Scale{0u};
        return;
    }
    rest -= clear_tasks;
    if (rest < S) {
        if (lane == 0u) {
            const uint32_t s = rest;
            const bool skipped = ((skipped_mask >> s) & 1u) != 0u;
            rec[s] = skipped ? kRecInactive : plan_rec[s];
            slot_epoch[s] = plan_epoch;
        }
    }
}

#ifdef __HIPCC__
template __global__ void d186_producer_kernel<kWholeG>(
    const float*, const uint32_t*, float*, E8M0Scale*, uint32_t*, uint32_t*,
    uint32_t*, uint32_t*, uint32_t*, uint32_t*, const uint64_t*,
    const uint32_t*, const uint32_t*, uint64_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t);
#endif

inline hipError_t produce_whole_expert_launch(
    const float* raw, const uint32_t* force_static, float* act,
    E8M0Scale* scale, uint32_t* active, uint32_t* force, uint32_t* uni,
    uint32_t* rec, uint32_t* slot_epoch, uint32_t* prod_err,
    const uint64_t* route_slot_mask, const uint32_t* route_record,
    const uint32_t* plan_rec, uint64_t skipped_mask, uint32_t plan_epoch,
    uint32_t U, uint32_t S, uint32_t Rlay, hipStream_t stream = nullptr) {
    if (raw == nullptr || force_static == nullptr || act == nullptr ||
        scale == nullptr || active == nullptr || force == nullptr ||
        uni == nullptr || rec == nullptr || slot_epoch == nullptr ||
        prod_err == nullptr || route_slot_mask == nullptr ||
        route_record == nullptr || plan_rec == nullptr || U == 0u ||
        U > kMaxSlots || S == 0u || S > kMaxSlots || Rlay == 0u ||
        plan_epoch == 0u || (skipped_mask >> S) != 0u)
        return hipErrorInvalidValue;
    if (hipMemsetAsync(prod_err, 0, 4u, stream) != hipSuccess)
        return hipGetLastError();
    const uint32_t total_tasks = U * kWholeG + S * kWholeG + S;
    const dim3 grid((total_tasks + 3u) / 4u, 1u, 1u);
    const dim3 block(128u, 1u, 1u);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(d186_producer_kernel<kWholeG>), grid,
                       block, 0u, stream, raw, force_static, act, scale, active,
                       force, uni, rec, slot_epoch, prod_err, route_slot_mask,
                       route_record, plan_rec, skipped_mask, plan_epoch,
                       kWholeNw1, kWholeK, U, S, Rlay);
    return hipGetLastError();
}

}  // namespace d169
