// Minimal D5 W2 gfx1151 (wave32) HIP mapping sketch.
//
// NOT BUILT OR EXECUTED in this study: the assignment forbids HIP builds and
// hardware runs. Treat this file as an unverified layout-access handoff, not a
// qualified kernel and not a speed claim. The byte-offset helpers it calls are
// the same d5_layout.hpp helpers covered by the CPU prototype tests.

#include <hip/hip_runtime.h>

#include "d5_layout.hpp"

namespace d5 {

static_assert(kMxTileBytes == 1088u, "D5 MX tile = 64 scales + 32*32 nibbles");
static_assert(kMxTileBytes % kSectorBytes == 0u, "D5 MX tile is sector aligned");
static_assert(kBfTileBytes == 1024u, "D5 BF tile = 32 neurons * 32 B");
static_assert(kBfTileBytes % kSectorBytes == 0u, "D5 BF tile is sector aligned");

// Device-side MXFP4 weight decode using the D5 layout offsets and the same
// canonical/checked decoder split as the CPU prototype.
D5_HD uint32_t d5_mx_weight_bits_at_dev(const uint8_t* payload,
                                        const uint8_t* meta, uint32_t N,
                                        uint32_t K, uint32_t g, uint32_t j,
                                        uint32_t n, uint32_t& err) {
    const uint8_t nib = mx_nibble_at(payload, N, K, g, j, n);
    const uint8_t sc = mx_scale_at(payload, N, K, g, n);
    if (mx_all_scales_normal(meta, K) != 0u) return weight_bits_fast(nib, sc);
    return weight_bits_slow(nib, sc, err);
}

// Device-side BF16 raw-bit access (row n, neuron k); widening/accumulation
// policy must match the selected Split-K contract.
D5_HD uint16_t d5_bf16_bits_at_dev(const uint8_t* payload, uint32_t N,
                                   uint32_t K, uint32_t k, uint32_t n) {
    return bf16_at(payload, N, K, k, n);
}

// Byte-access probe for the D5 sparse/dense switch over one (stripe, group)
// tile. One 256-thread block per tile; out_words, when non-null, must hold at
// least blockDim.x words (host launch check omitted in this unbuilt sketch).
// Dense reads the full 1088-B tile in memory order; sparse reads the 64 scale
// bytes plus only the 32-B chunks whose neuron bit is set in active_mask.
// This is deliberately a layout probe, not a W2 compute kernel: a production
// kernel must add the g-ascending strict FMA chains, fixed reduction order,
// force-mask handling, and replay guard.
__global__ void d5_mx_tile_probe_kernel(const uint8_t* __restrict__ payload,
                                        uint32_t N, uint32_t K,
                                        uint32_t stripe, uint32_t group,
                                        uint32_t active_mask,
                                        bool use_dense_switch,
                                        uint32_t* __restrict__ out_words) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ != 32u)
#error "D5 MX probe requires wave32"
#endif
#endif
    const uint32_t tid = threadIdx.x;
    if (group >= mx_groups(K) || stripe >= N / kMxStripeRows) return;
    const uint64_t tile = mx_tile_offset(K, stripe, group);
    const bool dense = use_dense_switch || (active_mask == 0xFFFFFFFFu);
    uint32_t acc = 0u;
    if (dense) {
        for (uint32_t i = tid; i < kMxTileBytes; i += blockDim.x) {
            const uint8_t b = payload[tile + i];
            acc ^= uint32_t(b) << ((i & 3u) * 8u);
        }
    } else if (active_mask != 0u) {
        for (uint32_t i = tid; i < kMxTileBytes; i += blockDim.x) {
            bool read = (i < kMxScaleBytes);  // shared group scales
            if (!read) {
                const uint32_t chunk = (i - kMxScaleBytes) / kMxNeuronChunk;
                read = ((active_mask >> chunk) & 1u) != 0u;
            }
            if (read) {
                const uint8_t b = payload[tile + i];
                acc ^= uint32_t(b) << ((i & 3u) * 8u);
            }
        }
    }
    if (out_words != nullptr) out_words[tid] = acc;
}

}  // namespace d5
