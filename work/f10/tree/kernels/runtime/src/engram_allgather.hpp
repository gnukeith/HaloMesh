#ifndef HM_RUNTIME_ENGRAM_ALLGATHER_HPP
#define HM_RUNTIME_ENGRAM_ALLGATHER_HPP

#include <cstddef>
#include <cstdint>

#ifdef __HIPCC__
#define HM_AG_HD __host__ __device__ __forceinline__
#else
#define HM_AG_HD inline
#endif

namespace hmrt::engram_ag {

constexpr uint32_t kWorldSize = 3u;
constexpr uint32_t kLayers = 2u;
constexpr uint32_t kEmbedDim = 2048u;
constexpr uint32_t kKvDim = 25600u;
constexpr uint32_t kScaleRows = 800u;
constexpr uint32_t kScaleCols = 64u;
constexpr uint32_t kMaxChunkRows = 256u;
constexpr uint32_t kDefaultMinRows = 64u;

constexpr size_t kWkvWeightBytes = size_t(kKvDim) * size_t(kEmbedDim);
constexpr size_t kWkvScaleBytes = size_t(kScaleRows) * size_t(kScaleCols);
// 3 * 3 MiB = 9 MiB fits strictly inside the 10 MiB registered gather_buf
// with zero extra host bounce allocation.
constexpr size_t kWkvChunkBytes = 3u * 1024u * 1024u;
constexpr size_t kEmbedRowBytes = size_t(kEmbedDim) * sizeof(uint16_t);
constexpr size_t kEmbedAllMaxBytes = size_t(kWorldSize) * size_t(kMaxChunkRows) * kEmbedRowBytes;
constexpr size_t kPartialF32MaxBytes = size_t(kMaxChunkRows) * size_t(kKvDim) * sizeof(float);

static_assert(kWkvWeightBytes == 52428800u);
static_assert(kWkvScaleBytes == 51200u);
static_assert(kEmbedRowBytes == 4096u);
static_assert(kEmbedAllMaxBytes == 3145728u);
static_assert(kPartialF32MaxBytes == 26214400u);
static_assert(kEmbedAllMaxBytes % 256u == 0u);
static_assert(kPartialF32MaxBytes % 256u == 0u);

// Maps peer global rank != local_rank into compact slot index {0, 1} in ascending rank order.
HM_AG_HD uint32_t peer_slot(uint32_t local_rank, uint32_t peer_rank) {
    if (local_rank >= kWorldSize || peer_rank >= kWorldSize || peer_rank == local_rank)
        return UINT32_MAX;
    return peer_rank < local_rank ? peer_rank : peer_rank - 1u;
}

HM_AG_HD uint32_t peer_rank_from_slot(uint32_t local_rank, uint32_t slot) {
    if (local_rank >= kWorldSize || slot >= kWorldSize - 1u) return UINT32_MAX;
    return slot < local_rank ? slot : slot + 1u;
}

HM_AG_HD bool eligible(bool ready, uint32_t min_rows, uint32_t world_size, uint32_t rank,
                       uint32_t rows, uint32_t max_chunk_rows, bool cp_capture) {
    return ready && !cp_capture && world_size == kWorldSize && rank < kWorldSize &&
           min_rows > 0u && rows >= min_rows && rows <= max_chunk_rows;
}

HM_AG_HD uint32_t f32_bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}

HM_AG_HD float bits_f32(uint32_t u) {
    return __builtin_bit_cast(float, u);
}

// Matches kernels/transport/src/reduce3.hpp rank_add() on x86-64 vaddps bit-for-bit:
//   - If a is NaN (sNaN or qNaN), return quieted a (first NaN wins even if b is NaN).
//   - Else if b is NaN, return quieted b.
//   - Else if (+Inf + -Inf) or (-Inf + +Inf), return x86 default indefinite NaN (0xffc00000).
//   - Else return IEEE-754 RNE (a + b).
HM_AG_HD float rank_add_f32(float a, float b) {
    const uint32_t ua = f32_bits(a);
    const uint32_t ub = f32_bits(b);
    if (__builtin_expect(((ua & 0x7f800000u) == 0x7f800000u) ||
                             ((ub & 0x7f800000u) == 0x7f800000u),
                         0)) {
        if ((ua & 0x7fffffffu) > 0x7f800000u) return bits_f32(ua | 0x00400000u);
        if ((ub & 0x7fffffffu) > 0x7f800000u) return bits_f32(ub | 0x00400000u);
        if ((ua & 0x7fffffffu) == 0x7f800000u && (ua ^ ub) == 0x80000000u)
            return bits_f32(0xffc00000u);
    }
    return a + b;
}

// Matches hm_rdma_f32_to_bf16_rne() in rdma_fabric.cpp and pack_rne() in reduce3.hpp bit-for-bit:
// NaNs keep sign and upper payload bits with quiet bit 0x0040 forced on.
HM_AG_HD uint16_t f32_to_bf16_rne_rdma(float value) {
    uint32_t u = f32_bits(value);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

HM_AG_HD uint16_t sum3_to_bf16(float y0, float y1, float y2) {
    return f32_to_bf16_rne_rdma(rank_add_f32(rank_add_f32(y0, y1), y2));
}

struct ChunkSlice {
    size_t offset = 0;
    size_t len = 0;
};

constexpr uint32_t wkv_chunk_count(size_t total_bytes, size_t max_chunk_bytes = kWkvChunkBytes) {
    if (!total_bytes || !max_chunk_bytes) return 0u;
    const size_t q = total_bytes / max_chunk_bytes;
    const size_t rem = total_bytes % max_chunk_bytes;
    const size_t n = q + (rem ? 1u : 0u);
    return n > UINT32_MAX ? 0u : static_cast<uint32_t>(n);
}

inline bool wkv_chunk_slice(size_t total_bytes, uint32_t chunk_idx, size_t max_chunk_bytes,
                            size_t gather_cap_bytes, ChunkSlice &out) {
    out = {};
    if (!total_bytes || !max_chunk_bytes || max_chunk_bytes > gather_cap_bytes / kWorldSize)
        return false;
    const uint32_t n_chunks = wkv_chunk_count(total_bytes, max_chunk_bytes);
    if (!n_chunks || chunk_idx >= n_chunks) return false;
    const size_t off = size_t(chunk_idx) * max_chunk_bytes;
    if (off >= total_bytes) return false;
    const size_t rem = total_bytes - off;
    out.offset = off;
    out.len = rem < max_chunk_bytes ? rem : max_chunk_bytes;
    return out.len > 0u && out.len <= gather_cap_bytes / kWorldSize;
}

struct EmbedGatherPlan {
    size_t offsets[kWorldSize]{};
    size_t bytes[kWorldSize]{};
    size_t slice_bytes = 0;
    size_t total_bytes = 0;
};

inline bool build_embed_gather_plan(uint32_t rows, uint32_t max_chunk_rows,
                                    size_t gather_cap_bytes, EmbedGatherPlan &out) {
    out = {};
    if (!rows || rows > max_chunk_rows) return false;
    if (size_t(rows) > SIZE_MAX / kEmbedRowBytes) return false;
    const size_t slice = size_t(rows) * kEmbedRowBytes;
    if (slice > gather_cap_bytes / kWorldSize) return false;
    out.slice_bytes = slice;
    out.total_bytes = slice * kWorldSize;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        out.offsets[r] = size_t(r) * slice;
        out.bytes[r] = slice;
    }
    return true;
}

} // namespace hmrt::engram_ag

#undef HM_AG_HD

#endif
