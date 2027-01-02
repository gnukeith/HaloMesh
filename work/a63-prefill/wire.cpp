// Compile against the supplied runtime header. No engine, HIP or RDMA calls.
#include "dist_index.hpp"
#include <cassert>
#include <cstdio>
#include <vector>

using namespace hmrt::dist_idx;
using Words = std::vector<uint32_t>;

int main() {
    uint32_t padded[] = {0, 1, kPad};
    assert(validate_id_list(padded, 3, 2));
    padded[2] = 2;
    assert(!validate_id_list(padded, 3, 2));
    constexpr size_t cap = kDefaultWireCapBytes;
    Words pool(cap / 4), buffers(kHostScratchWords);
    for (unsigned rows : {4u, 47u, 1023u, 1024u, 2048u, 4096u}) {
        Words lengths(rows), tokens(rows * kTopTokens), blocks(rows * kTopBlocks);
        for (unsigned i = 0; i < rows; ++i) {
            lengths[i] = 409647 - rows + i + 1;
            for (unsigned j = 0; j < kTopTokens; ++j) tokens[i*kTopTokens+j] = i+j;
            for (unsigned j = 0; j < kTopBlocks; ++j)
                blocks[i*kTopBlocks+j] = (lengths[i]+7)/8 - kTopBlocks + j;
        }
        for (bool full : {true, false}) {
            size_t total = 0;
            unsigned rounds = chunk_count(rows, full, cap);
            for (unsigned c = 0; c < rounds; ++c) {
                ChunkPlan cp{};
                assert(build_chunk_plan(rows, full, c, cap, cp));
                total += cp.total_bytes;
                for (unsigned r = 0; r < 3; ++r) {
                    unsigned i = cp.row_lo[r];
                    assert(pack_frame(full, 0, cp.row_count[r], tokens.data()+i*kTopTokens,
                        full ? blocks.data()+i*kTopBlocks : nullptr,
                        pool.data()+cp.byte_offsets[r]/4, cp.byte_lengths[r]/4));
                }
                for (unsigned me = 0; me < 3; ++me) {
                    PeerOut peers[2]{};
                    for (unsigned p = 0; p < 2; ++p) {
                        peers[p].tokens = buffers.data()+p*kPeerSlotWords;
                        if (full) peers[p].blocks = peers[p].tokens+per_rank_cap(true)*kTopTokens;
                    }
                    auto validate = [&](bool mode) {
                        return validate_chunk_frames(mode, me, lengths.data(), cp,
                            reinterpret_cast<const uint8_t*>(pool.data()), cap, peers);
                    };
                    assert(validate(full) == 0);
                    for (auto peer : peers) {
                        assert(std::equal(peer.tokens, peer.tokens+peer.row_count*kTopTokens,
                                          tokens.data()+peer.row_lo*kTopTokens));
                        if (full)
                            assert(std::equal(peer.blocks, peer.blocks+peer.row_count*kTopBlocks,
                                              blocks.data()+peer.row_lo*kTopBlocks));
                    }
                    assert(validate(!full) == kStatusProtocol);
                    pool[0] = kStatusBadPage;
                    assert(validate(full) == kStatusBadPage);
                    pool[0] = 0;
                    auto bad_id = [&](size_t pos) {
                        unsigned saved = pool[pos];
                        pool[pos] = pool[pos-1];
                        assert(validate(full) == kStatusProtocol);
                        pool[pos] = saved;
                    };
                    bad_id(2);
                    if (full) {
                        // Keep strictly ascending, in range, but lose the newest block.
                        for (size_t j = 1+kTopTokens; j <= kTopTokens+kTopBlocks; ++j) --pool[j];
                        assert(validate(full) == kStatusProtocol);
                        for (size_t j = 1+kTopTokens; j <= kTopTokens+kTopBlocks; ++j) ++pool[j];
                    }
                }
            }
            std::printf("rows %u blocks %d rounds %u bytes %zu\n", rows, full, rounds, total);
        }
    }
}
