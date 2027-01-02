#ifndef HM_RUNTIME_DIST_INDEX_HPP
#define HM_RUNTIME_DIST_INDEX_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hmrt::dist_idx {

// Exact 3-way rank-distributed ownership contract for dense index layers
// (DeepSeek layers 2, 8, 14 half-rate and layer 20 full-rate with candidate blocks).
// Compact layers (24, 28, 32, 36) consume layer 20's gathered candidate blocks locally.
constexpr uint32_t kWorldSize = 3u;
constexpr uint32_t kTopTokens = 512u;
constexpr uint32_t kTopBlocks = 2048u;
constexpr uint32_t kPad = UINT32_MAX;
constexpr uint32_t kMaxContext = 1048576u;
constexpr uint32_t kMaxBatchRows = 8192u;
constexpr uint32_t kPageTokens = 128u;

// A31 DeepSeek crossover minima (strictly profitable across MF/MS/HF/HS at 400K and 512K).
constexpr uint32_t kDecodeMinRows = 3u;
constexpr uint32_t kPrefillMinRows = 4u;
// Minimum compressed KV groups (n_groups = (p0 + count) / cr) before distributing index scoring.
// Equals 32,768 tokens on full-rate layer 20 (cr=1) and 65,536 tokens on half-rate layers 2/8/14 (cr=2).
constexpr uint32_t kMinGroups = 32768u;

// Wire status bits (distinct from hm_status_t enum; mapped explicitly below).
constexpr uint32_t kStatusNonfinite = 1u;
constexpr uint32_t kStatusBadPage = 2u;
constexpr uint32_t kStatusProtocol = 4u;
constexpr uint32_t kStatusMask = kStatusNonfinite | kStatusBadPage | kStatusProtocol;

// Matching hm_status_t values in halomesh_kernels.h (static_asserted in collectives.cpp).
constexpr uint32_t kDeviceErrInvalidArg = 1u;
constexpr uint32_t kDeviceErrNonfinite = 3u;

constexpr size_t kHalfIdWords = kTopTokens;
constexpr size_t kLayer20IdWords = kTopTokens + kTopBlocks;
constexpr size_t kHalfStrideWords = 1u + kHalfIdWords;       // 513 words = 2052 B/row
constexpr size_t kLayer20StrideWords = 1u + kLayer20IdWords; // 2561 words = 10244 B/row

// Default RDMA coherent staging cap matches kGatherBytes (4096 * 1280 * 2 = 10 MiB).
constexpr size_t kDefaultWireCapBytes = 4096u * 1280u * 2u;

constexpr size_t id_words(bool candidates) {
    return candidates ? kLayer20IdWords : kHalfIdWords;
}
constexpr size_t stride_words(bool candidates) {
    return candidates ? kLayer20StrideWords : kHalfStrideWords;
}
constexpr size_t stride_bytes(bool candidates) {
    return stride_words(candidates) * sizeof(uint32_t);
}

// Balanced chunk cap per rank so all 3 ranks transmit simultaneously in each sub-exchange
// without exceeding wire_cap_bytes.
constexpr uint32_t per_rank_cap(bool candidates, size_t wire_cap_bytes = kDefaultWireCapBytes) {
    const size_t sb = stride_bytes(candidates);
    const size_t max_total_rows = wire_cap_bytes / sb;
    const size_t cap = max_total_rows / kWorldSize;
    return cap > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(cap);
}

constexpr size_t kHalfPeerSlotWords = size_t(per_rank_cap(false)) * kHalfIdWords;
constexpr size_t kLayer20PeerSlotWords = size_t(per_rank_cap(true)) * kLayer20IdWords;
constexpr size_t kPeerSlotWords =
    kLayer20PeerSlotWords > kHalfPeerSlotWords ? kLayer20PeerSlotWords : kHalfPeerSlotWords;
constexpr size_t kHostScratchWords = 2u * kPeerSlotWords;

// A dead chunk keeps the full-frame chunk cap out of the wire but still has to
// validate its own candidate blocks, so it stages them in slices that fit the
// second peer slot. The token slice never exceeds the first one.
constexpr uint32_t kBlockStageRows = uint32_t(kPeerSlotWords / kTopBlocks);
static_assert(kBlockStageRows >= per_rank_cap(true));
static_assert(size_t(kBlockStageRows) * kTopBlocks <= kPeerSlotWords);
static_assert(per_rank_cap(false) * kHalfIdWords <= kPeerSlotWords);

static_assert(per_rank_cap(false) == 1703u);
static_assert(per_rank_cap(true) == 341u);
static_assert(size_t(per_rank_cap(false)) * kWorldSize * stride_bytes(false) <=
              kDefaultWireCapBytes);
static_assert(size_t(per_rank_cap(true)) * kWorldSize * stride_bytes(true) <=
              kDefaultWireCapBytes);

// Wire identity of the layer-20 frame contract. Two ranks may exchange dist-index
// frames only if they agree on the stride, the per-rank chunk cap and therefore the
// round count for the same (rows, dead-block) decision. A build that can publish a
// half-stride dead-block frame must never be paired with one that cannot: every
// expectation in validate_chunk_frames comes from the receiver's own plan, so
// nothing downstream can tell the two apart.
//
// The identity is a digest of the contract itself, never a hand-bumped counter. Two
// independent wire changes that both claim "version 8" therefore stay
// distinguishable, which one shared version field cannot guarantee.
constexpr uint32_t kWireTagLayer20 = 0x484D4C32u; // "HML2": domain separation
constexpr uint32_t kWireCapDeadBlocks = 1u;        // may publish half-stride dead-block frames

constexpr uint32_t wire_caps() { return kWireCapDeadBlocks; }

constexpr uint32_t wire_digest(uint32_t caps = wire_caps(), uint32_t world = kWorldSize,
                               uint32_t top_tokens = kTopTokens, uint32_t top_blocks = kTopBlocks,
                               uint32_t half_stride = uint32_t(kHalfStrideWords),
                               uint32_t full_stride = uint32_t(kLayer20StrideWords),
                               uint32_t half_cap = per_rank_cap(false),
                               uint32_t full_cap = per_rank_cap(true),
                               uint32_t status_mask = kStatusMask) {
    const uint32_t fields[] = {kWireTagLayer20, caps, world, top_tokens, top_blocks,
                               half_stride, full_stride, half_cap, full_cap, status_mask};
    uint32_t h = 2166136261u;
    for (uint32_t f : fields)
        for (unsigned b = 0; b < 4u; ++b) // explicit little-endian bytes: host independent
            h = (h ^ ((f >> (8u * b)) & 0xffu)) * 16777619u;
    return h;
}

// Published in the fabric preflight word, in bits a build that predates this field
// leaves at zero. Never 0, so such a build can never match.
constexpr unsigned kWireIdentityBits = 12u;
constexpr uint32_t wire_identity(uint32_t digest = wire_digest()) {
    return digest % ((1u << kWireIdentityBits) - 1u) + 1u;
}
constexpr uint32_t wire_identity_without_dead_blocks() { return wire_identity(wire_digest(0u)); }
static_assert(wire_identity() >= 1u && wire_identity() < (1u << kWireIdentityBits));
static_assert(wire_identity() != wire_identity_without_dead_blocks());

// Exact row ownership partition matching a31::boundary: rank i owns [boundary(R, i), boundary(R, i+1)).
constexpr uint32_t boundary(uint32_t rows, uint32_t i) {
    const uint32_t rem = rows % kWorldSize;
    return (rows / kWorldSize) * i + (i < rem ? i : rem);
}

constexpr bool eligible(bool enabled, uint32_t world_size, uint32_t rank,
                        uint32_t total_rows, uint32_t n_groups,
                        bool compact, bool in_graph, bool is_prefill) {
    const uint32_t min_rows = is_prefill ? kPrefillMinRows : kDecodeMinRows;
    return enabled && world_size == kWorldSize && rank < kWorldSize &&
           !compact && !in_graph && n_groups >= kMinGroups &&
           total_rows >= min_rows && total_rows <= kMaxBatchRows;
}

constexpr uint32_t chunk_count(uint32_t total_rows, bool candidates,
                               size_t wire_cap_bytes = kDefaultWireCapBytes) {
    if (!total_rows || total_rows > kMaxBatchRows) return 0u;
    const uint32_t cap = per_rank_cap(candidates, wire_cap_bytes);
    if (!cap) return 0u;
    const uint32_t max_owner = boundary(total_rows, 1u) - boundary(total_rows, 0u);
    return (max_owner + cap - 1u) / cap;
}

struct ChunkPlan {
    uint32_t row_lo[kWorldSize]{};
    uint32_t row_hi[kWorldSize]{};
    uint32_t row_count[kWorldSize]{};
    size_t byte_offsets[kWorldSize]{};
    size_t byte_lengths[kWorldSize]{};
    size_t total_bytes = 0;
};

inline bool build_chunk_plan(uint32_t total_rows, bool candidates, uint32_t chunk_idx,
                             size_t wire_cap_bytes, ChunkPlan &out) {
    out = {};
    const uint32_t n_chunks = chunk_count(total_rows, candidates, wire_cap_bytes);
    if (!n_chunks || chunk_idx >= n_chunks) return false;
    const uint32_t cap = per_rank_cap(candidates, wire_cap_bytes);
    const size_t sb = stride_bytes(candidates);
    const size_t off_rows = size_t(chunk_idx) * cap;
    size_t cursor = 0;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const uint32_t b0 = boundary(total_rows, r);
        const uint32_t b1 = boundary(total_rows, r + 1u);
        const uint32_t owned = b1 - b0;
        const uint32_t lo = off_rows < owned ? uint32_t(b0 + off_rows) : b1;
        const uint32_t hi = off_rows + cap < owned ? uint32_t(b0 + off_rows + cap) : b1;
        const uint32_t cnt = hi - lo;
        // Empty trailing slice still sends one u32 status word so errors propagate.
        const size_t len = cnt ? size_t(cnt) * sb : sizeof(uint32_t);
        if (cnt && len / sb != cnt) return false;
        if (len > wire_cap_bytes || cursor > wire_cap_bytes - len) return false;
        out.row_lo[r] = lo;
        out.row_hi[r] = hi;
        out.row_count[r] = cnt;
        out.byte_offsets[r] = cursor;
        out.byte_lengths[r] = len;
        cursor += len;
    }
    out.total_bytes = cursor;
    return true;
}

constexpr uint32_t map_device_error(uint32_t raw_err, bool &fatal) {
    fatal = false;
    if (raw_err == 0u) return 0u;
    if (raw_err == kDeviceErrNonfinite) return kStatusNonfinite;
    if (raw_err == kDeviceErrInvalidArg) return kStatusBadPage;
    fatal = true;
    return kStatusProtocol;
}

inline bool pages_valid_for_row(const uint32_t *pages, size_t table_stride,
                                uint32_t page_count, uint32_t len, uint32_t cr) {
    if ((cr != 1u && cr != 2u) || len > kMaxContext / cr) return false;
    if (!len) return true;
    if (!pages || !page_count) return false;
    const uint32_t need = ((len - 1u) * cr) / kPageTokens + 1u;
    if (need > table_stride) return false;
    for (uint32_t p = 0; p < need; ++p)
        if (pages[p] >= page_count) return false;
    return true;
}

inline bool pack_frame(bool candidates, uint32_t status, uint32_t row_count,
                       const uint32_t *tokens, const uint32_t *blocks,
                       uint32_t *out_words, size_t out_cap_words) {
    if (!out_words) return false;
    if (!row_count) {
        if (out_cap_words < 1u) return false;
        out_words[0] = status;
        return true;
    }
    const size_t sw = stride_words(candidates);
    if (row_count > SIZE_MAX / sw || out_cap_words < size_t(row_count) * sw) return false;
    if (!status && (!tokens || (candidates && !blocks))) return false;
    for (uint32_t i = 0; i < row_count; ++i) {
        uint32_t *dst = out_words + size_t(i) * sw;
        dst[0] = status;
        if (status) {
            std::fill(dst + 1u, dst + sw, kPad);
            continue;
        }
        std::memcpy(dst + 1u, tokens + size_t(i) * kTopTokens, kTopTokens * sizeof(uint32_t));
        if (candidates) {
            std::memcpy(dst + 1u + kTopTokens, blocks + size_t(i) * kTopBlocks,
                        kTopBlocks * sizeof(uint32_t));
        }
    }
    return true;
}

// Direct frame production: the device has already scattered this rank's IDs into
// the mapped wire frame at the published stride, so only the per-row status word
// is left for the host. Byte-identical to pack_frame(..., status = 0, ...) and to
// its empty-slice branch, without reading any ID.
inline bool stamp_frame_status(bool candidates, uint32_t row_count, uint32_t *frame,
                               size_t frame_words) {
    if (!frame) return false;
    if (!row_count) {
        if (frame_words < 1u) return false;
        frame[0] = 0u;
        return true;
    }
    const size_t sw = stride_words(candidates);
    if (row_count > SIZE_MAX / sw || frame_words < size_t(row_count) * sw) return false;
    for (uint32_t i = 0; i < row_count; ++i) frame[size_t(i) * sw] = 0u;
    return true;
}

inline bool validate_id_list(const uint32_t *ids, uint32_t cap, uint32_t valid_count) {
    for (uint32_t i = 0; i < cap; ++i) {
        if (i >= valid_count) {
            if (ids[i] != kPad) return false;
        } else if (ids[i] >= valid_count || (i && ids[i - 1u] >= ids[i])) {
            return false;
        }
    }
    return true;
}

// Layer-20 candidate blocks: strictly ascending, in range, padded, and the
// newest block pinned last. The wire validator and the local dead-chunk check
// share it so both reject exactly the same lists.
inline bool validate_block_list(const uint32_t *blocks, uint32_t len) {
    const uint32_t n_blocks = (len + 7u) / 8u;
    if (!validate_id_list(blocks, kTopBlocks, n_blocks)) return false;
    return !len || blocks[std::min(kTopBlocks, n_blocks) - 1u] == (len - 1u) / 8u;
}

struct PeerOut {
    uint32_t rank = 0;
    uint32_t row_lo = 0;
    uint32_t row_count = 0;
    uint32_t *tokens = nullptr; // capacity >= row_count * kTopTokens
    uint32_t *blocks = nullptr; // capacity >= row_count * kTopBlocks when candidates
};

// Validate all three rank slices (status bits, bounds, strict ascending order,
// padding, and layer-20 newest-block pin). Copies peer slices only when the
// entire chunk returns status 0.
inline uint32_t validate_chunk_frames(bool candidates, uint32_t local_rank,
                                      const uint32_t *lengths, const ChunkPlan &plan,
                                      const uint8_t *wire_buf, size_t wire_cap_bytes,
                                      PeerOut peers[2]) {
    if (!lengths || !wire_buf || local_rank >= kWorldSize) return kStatusProtocol;
    const size_t sw = stride_words(candidates);
    const size_t sb = sw * sizeof(uint32_t);
    uint32_t status = 0;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const size_t off = plan.byte_offsets[r];
        const size_t len_bytes = plan.byte_lengths[r];
        const uint32_t cnt = plan.row_count[r];
        const size_t expected = cnt ? size_t(cnt) * sb : sizeof(uint32_t);
        if (cnt && expected / sb != cnt) return kStatusProtocol;
        if (len_bytes != expected || (off % sizeof(uint32_t)) != 0 ||
            off > wire_cap_bytes || len_bytes > wire_cap_bytes - off)
            return kStatusProtocol;
        if (cnt && plan.row_hi[r] - plan.row_lo[r] != cnt) return kStatusProtocol;
        if (!cnt) {
            uint32_t word = 0;
            std::memcpy(&word, wire_buf + off, sizeof(word));
            status |= word;
            continue;
        }
        const uint8_t *base = wire_buf + off;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint8_t *row_ptr = base + size_t(i) * sb;
            uint32_t row_status = 0;
            std::memcpy(&row_status, row_ptr, sizeof(row_status));
            status |= row_status;
            if (row_status) continue;
            const uint32_t len = lengths[plan.row_lo[r] + i];
            if (len > kMaxContext) return kStatusProtocol;
            const auto *toks = reinterpret_cast<const uint32_t *>(row_ptr + sizeof(uint32_t));
            if (!validate_id_list(toks, kTopTokens, len)) status |= kStatusProtocol;
            if (candidates && !validate_block_list(toks + kTopTokens, len))
                status |= kStatusProtocol;
        }
    }
    if (status & ~kStatusMask) return status | kStatusProtocol;
    if (status) return status;
    unsigned p = 0;
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (r == local_rank) continue;
        PeerOut &dst = peers[p++];
        dst.rank = r;
        dst.row_lo = plan.row_lo[r];
        dst.row_count = plan.row_count[r];
        if (!dst.row_count) continue;
        if (!dst.tokens || (candidates && !dst.blocks)) return kStatusProtocol;
        const uint8_t *base = wire_buf + plan.byte_offsets[r];
        for (uint32_t i = 0; i < dst.row_count; ++i) {
            const uint8_t *src = base + size_t(i) * sb + sizeof(uint32_t);
            std::memcpy(dst.tokens + size_t(i) * kTopTokens, src, kTopTokens * sizeof(uint32_t));
            if (candidates) {
                std::memcpy(dst.blocks + size_t(i) * kTopBlocks,
                            src + kTopTokens * sizeof(uint32_t),
                            kTopBlocks * sizeof(uint32_t));
            }
        }
    }
    return 0u;
}

} // namespace hmrt::dist_idx

#endif
