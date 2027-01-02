// Source-bound wrapper over pinned base/runtime/src/dist_index.hpp.
// Compiled with -I <c13/base/runtime/src> only.
#include "dist_index.hpp"
#include <cstdint>
#include <cstddef>
#include <cstring>

using namespace hmrt::dist_idx;

extern "C" bool base_pack_frame(bool candidates, uint32_t status, uint32_t row_count,
                                const uint32_t *tokens, const uint32_t *blocks,
                                uint32_t *out_words, size_t out_cap_words) {
    return pack_frame(candidates, status, row_count, tokens, blocks, out_words, out_cap_words);
}

struct BaseOut {
    uint32_t rank = 0, row_lo = 0, row_count = 0;
    uint32_t *tokens = nullptr;
    uint32_t *blocks = nullptr;
};

extern "C" uint32_t base_validate_chunk_frames(
    bool candidates, uint32_t local_rank, const uint32_t *lengths,
    const uint32_t *row_lo, const uint32_t *row_hi, const uint32_t *row_count,
    const size_t *byte_offsets, const size_t *byte_lengths,
    const uint8_t *wire_buf, size_t wire_cap_bytes,
    uint32_t *out_rank, uint32_t *out_row_lo, uint32_t *out_row_count,
    uint32_t *const *peer_tokens, uint32_t *const *peer_blocks) {
    ChunkPlan plan{};
    for (unsigned r = 0; r < kWorldSize; ++r) {
        plan.row_lo[r] = row_lo[r];
        plan.row_hi[r] = row_hi[r];
        plan.row_count[r] = row_count[r];
        plan.byte_offsets[r] = byte_offsets[r];
        plan.byte_lengths[r] = byte_lengths[r];
        plan.total_bytes += byte_lengths[r];
    }
    PeerOut peers[2]{};
    for (unsigned p = 0; p < 2; ++p) {
        peers[p].tokens = peer_tokens[p];
        peers[p].blocks = peer_blocks[p];
    }
    uint32_t st = validate_chunk_frames(candidates, local_rank, lengths, plan, wire_buf,
                                        wire_cap_bytes, peers);
    for (unsigned p = 0; p < 2; ++p) {
        out_rank[p] = peers[p].rank;
        out_row_lo[p] = peers[p].row_lo;
        out_row_count[p] = peers[p].row_count;
    }
    return st;
}
