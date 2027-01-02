// Requires VARIANT_NS, VARIANT_TAG, VARIANT_NAME and VARIANT_HONOURS.
#define SHIM_CAT2(a, b) a##b
#define SHIM_CAT(a, b) SHIM_CAT2(a, b)
#define SHIM_FN(suffix) SHIM_CAT(VARIANT_TAG, suffix)

namespace {
using namespace VARIANT_NS::hmrt::dist_idx;

// A valid layer-20 row: strictly ascending ids in [0,len) padded with kPad, and the
// same shape for the candidate blocks with the newest block pinned last.
void fill_row(uint32_t *toks, uint32_t *blks, uint32_t len, bool corrupt_blocks) {
    for (uint32_t j = 0; j < kTopTokens; ++j) toks[j] = j < len ? j : kPad;
    const uint32_t nb = (len + 7u) / 8u;
    for (uint32_t j = 0; j < kTopBlocks; ++j) blks[j] = j < nb ? j : kPad;
    if (corrupt_blocks) blks[0] = kPad;
}
}  // namespace

const char *SHIM_FN(_name)() { return VARIANT_NAME; }
bool SHIM_FN(_honours_dead_blocks)() { return VARIANT_HONOURS; }

FrameGeom SHIM_FN(_geom)(uint32_t rows, bool want_blocks) {
    using namespace VARIANT_NS::hmrt::dist_idx;
    // A variant that cannot publish a half-stride dead-block frame ignores the request.
    const bool wb = VARIANT_HONOURS ? want_blocks : true;
    FrameGeom g;
    g.rounds = chunk_count(rows, wb);
    g.stride_words = uint32_t(stride_words(wb));
    g.per_rank_cap = per_rank_cap(wb);
    ChunkPlan cp{};
    g.planned = build_chunk_plan(rows, wb, 0, kDefaultWireCapBytes, cp);
    if (g.planned) {
        g.total_bytes = cp.total_bytes;
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            g.row_lo[r] = cp.row_lo[r];
            g.row_count[r] = cp.row_count[r];
            g.byte_offsets[r] = cp.byte_offsets[r];
            g.byte_lengths[r] = cp.byte_lengths[r];
        }
    }
    return g;
}

bool SHIM_FN(_produce)(uint32_t rows, bool blocks, bool corrupt_blocks,
                       std::vector<uint8_t> &wire, std::vector<uint32_t> &lengths) {
    using namespace VARIANT_NS::hmrt::dist_idx;
    ChunkPlan pp{};
    if (!build_chunk_plan(rows, blocks, 0, kDefaultWireCapBytes, pp)) return false;
    wire.assign(kDefaultWireCapBytes, 0u);
    lengths.assign(rows, 4096u);
    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const uint32_t cnt = pp.row_count[r];
        std::vector<uint32_t> toks(size_t(cnt) * kTopTokens);
        std::vector<uint32_t> blks(size_t(cnt) * kTopBlocks);
        for (uint32_t i = 0; i < cnt; ++i)
            fill_row(toks.data() + size_t(i) * kTopTokens, blks.data() + size_t(i) * kTopBlocks,
                     lengths[pp.row_lo[r] + i], corrupt_blocks);
        auto *frame = reinterpret_cast<uint32_t *>(wire.data() + pp.byte_offsets[r]);
        if (!pack_frame(blocks, 0u, cnt, toks.data(), blks.data(), frame,
                        pp.byte_lengths[r] / sizeof(uint32_t)))
            return false;
    }
    return true;
}

uint32_t SHIM_FN(_validate)(uint32_t rows, bool receiver_blocks,
                            const std::vector<uint8_t> &wire,
                            const std::vector<uint32_t> &lengths) {
    using namespace VARIANT_NS::hmrt::dist_idx;
    ChunkPlan rp{};
    if (!build_chunk_plan(rows, receiver_blocks, 0, kDefaultWireCapBytes, rp)) return 0xfffffffdu;
    std::vector<uint32_t> slot(kHostScratchWords);
    PeerOut peers[2]{};
    for (unsigned p = 0; p < 2u; ++p) {
        peers[p].tokens = slot.data() + size_t(p) * kPeerSlotWords;
        peers[p].blocks = receiver_blocks
            ? peers[p].tokens + size_t(per_rank_cap(true)) * kTopTokens : nullptr;
    }
    return validate_chunk_frames(receiver_blocks, 0u, lengths.data(), rp, wire.data(),
                                 kDefaultWireCapBytes, peers);
}
