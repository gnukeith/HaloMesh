// Independent host check of reference-v8/kernels/runtime/src/dist_index.hpp.
// Compile with -I reference-v8/kernels/runtime/src; no GPU/RDMA calls.
#include "dist_index.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

using namespace hmrt::dist_idx;
using Words = std::vector<uint32_t>;

static void test_eligibility() {
    assert(eligible(true, 3, 0, 4, 32768, false, false, true));
    assert(!eligible(true, 3, 0, 4, 32767, false, false, true));
    assert(!eligible(true, 3, 0, 3, 32768, false, false, true));
    assert(eligible(true, 3, 0, 3, 65536, false, false, false));
    assert(!eligible(true, 3, 0, 4, 32768, true, false, true));
    assert(!eligible(true, 3, 0, 4, 32768, false, true, true));
    assert(!eligible(false, 3, 0, 4, 32768, false, false, true));
    assert(!eligible(true, 2, 0, 4, 32768, false, false, true));
    assert(!eligible(true, 3, 3, 4, 32768, false, false, true));
    assert(eligible(true, 3, 0, 8192, 32768, false, false, true));
    assert(!eligible(true, 3, 0, 8193, 32768, false, false, true));
    // Proposal threshold n>=65536 is a stricter subset of source eligibility.
    assert(eligible(true, 3, 0, 4, 65536, false, false, true));
    std::printf("PASS eligibility: enabled/world/rank/compact/graph/n>=32768/rows4..8192\n");
}

static void test_pages_valid() {
    uint32_t pages[2] = {0u, 1u};
    assert(pages_valid_for_row(nullptr, 0, 0, 0, 1));       // len=0 true
    assert(!pages_valid_for_row(nullptr, 1, 1, 1, 1));     // null pages for len>0
    assert(!pages_valid_for_row(pages, 1, 0, 1, 1));       // page_count=0
    assert(pages_valid_for_row(pages, 2, 2, 1, 1));        // len=1 cr=1 need=1
    assert(pages_valid_for_row(pages, 1, 2, 2, 1));        // len=2 cr=1 still need=1
    assert(!pages_valid_for_row(pages, 0, 2, 1, 1));       // stride=0
    assert(pages_valid_for_row(pages, 2, 2, 129, 1));      // len=129 cr=1 need=2
    assert(pages_valid_for_row(pages, 2, 2, 128, 1));      // len=128 cr=1 need=1
    assert(!pages_valid_for_row(pages, 2, 2, 257, 1));     // len=257 cr=1 need=3
    assert(!pages_valid_for_row(pages, 2, 2, 1, 3));       // invalid cr
    assert(!pages_valid_for_row(pages, 2, 2, 1, 0));       // invalid cr
    assert(!pages_valid_for_row(pages, 2, 2, (1u << 20) + 1, 1));
    assert(!pages_valid_for_row(pages, 2, 2, (1u << 20) / 2 + 1, 2));
    const uint32_t bad = 2;
    assert(!pages_valid_for_row(&bad, 1, 2, 1, 1));        // page>=page_count
    // cr=2: 65 groups need 2 pages; 65536 groups need 1024 pages.
    std::vector<uint32_t> row64(64, 0u);
    assert(!pages_valid_for_row(row64.data(), 1, 1, 65, 2));
    assert(pages_valid_for_row(row64.data(), 2, 1, 65, 2));
    assert(pages_valid_for_row(row64.data(), 1, 1, 64, 2));
    std::vector<uint32_t> row(1024, 0u);
    assert(pages_valid_for_row(row.data(), row.size(), 1, 65536, 2));
    assert(!pages_valid_for_row(row.data(), row.size() - 1, 1, 65536, 2));
    std::printf("PASS pages_valid_for_row: length/stride/page_count/cr and single row table\n");
}

static void test_frames() {
    constexpr size_t cap = kDefaultWireCapBytes;
    Words pool(cap / 4), buffers(kHostScratchWords);
    for (unsigned rows : {4u, 47u, 256u, 1023u, 1024u, 2048u, 4096u, 5110u, 8192u}) {
        for (bool full : {false, true}) {
            Words lengths(rows), tokens(rows * kTopTokens), blocks(rows * kTopBlocks);
            for (unsigned i = 0; i < rows; ++i) {
                // lengths range is realistic enough to exercise n_blocks < and > 2048.
                lengths[i] = 409647u - rows + i + 1u;
                for (unsigned j = 0; j < kTopTokens; ++j)
                    tokens[i * kTopTokens + j] = j;  // ascending, < any large len
                const unsigned n_blocks = (lengths[i] + 7u) / 8u;
                const unsigned valid = std::min(kTopBlocks, n_blocks);
                const unsigned first = n_blocks - valid;
                for (unsigned j = 0; j < kTopBlocks; ++j)
                    blocks[i * kTopBlocks + j] = j < valid ? first + j : kPad;
            }
            const unsigned rounds = chunk_count(rows, full, cap);
            assert(rounds > 0);
            size_t total_bytes = 0;
            unsigned empty_owner_chunks = 0;
            for (unsigned c = 0; c < rounds; ++c) {
                ChunkPlan cp{};
                assert(build_chunk_plan(rows, full, c, cap, cp));
                assert(cp.total_bytes <= cap);
                total_bytes += cp.total_bytes;
                for (unsigned r = 0; r < 3; ++r) {
                    const unsigned lo = cp.row_lo[r];
                    assert(lo + cp.row_count[r] <= rows);
                    assert(pack_frame(full, 0, cp.row_count[r],
                                      cp.row_count[r] ? tokens.data() + lo * kTopTokens : nullptr,
                                      full && cp.row_count[r] ? blocks.data() + lo * kTopBlocks : nullptr,
                                      pool.data() + cp.byte_offsets[r] / 4,
                                      cp.byte_lengths[r] / 4));
                    assert(cp.byte_lengths[r] == (cp.row_count[r]
                        ? size_t(cp.row_count[r]) * stride_bytes(full) : sizeof(uint32_t)));
                    if (!cp.row_count[r]) ++empty_owner_chunks;
                }
                for (unsigned me = 0; me < 3; ++me) {
                    PeerOut peers[2]{};
                    for (unsigned p = 0; p < 2; ++p) {
                        peers[p].tokens = buffers.data() + p * kPeerSlotWords;
                        peers[p].blocks = full ? peers[p].tokens +
                            per_rank_cap(true) * kTopTokens : nullptr;
                    }
                    assert(validate_chunk_frames(full, me, lengths.data(), cp,
                                                 reinterpret_cast<const uint8_t *>(pool.data()),
                                                 cap, peers) == 0u);
                    // check copied peer slices align with original row offsets
                    unsigned pi = 0;
                    for (unsigned r = 0; r < 3; ++r) {
                        if (r == me) continue;
                        PeerOut &dst = peers[pi++];
                        assert(dst.row_lo == cp.row_lo[r] && dst.row_count == cp.row_count[r]);
                        if (!dst.row_count) continue;
                        assert(std::equal(dst.tokens, dst.tokens + dst.row_count * kTopTokens,
                                          tokens.data() + cp.row_lo[r] * kTopTokens));
                        if (full)
                            assert(std::equal(dst.blocks, dst.blocks + dst.row_count * kTopBlocks,
                                              blocks.data() + cp.row_lo[r] * kTopBlocks));
                    }
                    // mismatched frame mode must fail protocol validation
                    assert(validate_chunk_frames(!full, me, lengths.data(), cp,
                                                 reinterpret_cast<const uint8_t *>(pool.data()),
                                                 cap, peers) == kStatusProtocol);
                    // error in a data row propagates
                    const uint32_t saved_status = pool[0];
                    pool[0] = kStatusNonfinite;
                    assert(validate_chunk_frames(full, me, lengths.data(), cp,
                                                 reinterpret_cast<const uint8_t *>(pool.data()),
                                                 cap, peers) == kStatusNonfinite);
                    pool[0] = saved_status;
                }
                // empty owner status word carries error bits
                for (unsigned r = 0; r < 3; ++r) {
                    if (cp.row_count[r]) continue;
                    uint32_t *w = pool.data() + cp.byte_offsets[r] / 4;
                    const uint32_t saved = *w;
                    *w = kStatusBadPage;
                    for (unsigned me = 0; me < 3; ++me) {
                        PeerOut peers[2]{};
                        for (unsigned p = 0; p < 2; ++p) {
                            peers[p].tokens = buffers.data() + p * kPeerSlotWords;
                            peers[p].blocks = full ? peers[p].tokens +
                                per_rank_cap(true) * kTopTokens : nullptr;
                        }
                        assert(validate_chunk_frames(full, me, lengths.data(), cp,
                            reinterpret_cast<const uint8_t *>(pool.data()), cap, peers) ==
                            kStatusBadPage);
                    }
                    *w = saved;
                }
                // malformed IDs, missing newest pin, padding corruption
                if (cp.row_count[0]) {
                    const size_t off0 = cp.byte_offsets[0] / 4;
                    const uint32_t saved = pool[off0 + 2];
                    PeerOut ps[2]{};
                    for (unsigned p = 0; p < 2; ++p) {
                        ps[p].tokens = buffers.data() + p * kPeerSlotWords;
                        ps[p].blocks = full ? ps[p].tokens +
                            per_rank_cap(true) * kTopTokens : nullptr;
                    }
                    pool[off0 + 2] = pool[off0 + 1]; // duplicate token -> non-ascending
                    assert(validate_chunk_frames(full, 0, lengths.data(), cp,
                        reinterpret_cast<const uint8_t *>(pool.data()), cap, ps) ==
                        kStatusProtocol);
                    pool[off0 + 2] = saved;
                    if (full) {
                        const size_t b0 = off0 + 1 + kTopTokens;
                        // Shift all 2048 block IDs down by one: still strictly ascending
                        // and in range, but no longer pins newest block (len>16384 here).
                        std::vector<uint32_t> saved_blocks(kTopBlocks);
                        for (size_t j = 0; j < kTopBlocks; ++j) {
                            saved_blocks[j] = pool[b0 + j];
                            pool[b0 + j] = saved_blocks[j] - 1u;
                        }
                        assert(validate_chunk_frames(true, 0, lengths.data(), cp,
                            reinterpret_cast<const uint8_t *>(pool.data()), cap, ps) ==
                            kStatusProtocol);
                        for (size_t j = 0; j < kTopBlocks; ++j) pool[b0 + j] = saved_blocks[j];
                    }
                }
            }
            if (full) {
                // expected full-frame totals are exact: 4096 rows -> 41,959,424 bytes
                if (rows == 4096) assert(total_bytes == 41959424u);
            } else {
                // expected short-frame totals are exact: 4096 rows -> 8,404,992 bytes
                if (rows == 4096) assert(total_bytes == 8404992u);
            }
            if ((rows == 1024 && full) || (rows == 5110 && !full))
                assert(empty_owner_chunks > 0);
            std::printf("rows %u candidates %d rounds %u bytes %zu empty_owner_frames %u\n",
                        rows, int(full), rounds, total_bytes, empty_owner_chunks);
        }
    }
    // Small/zero lengths exercise token and block padding paths through full frames.
    {
        constexpr unsigned rows = 4;
        const uint32_t lens[rows] = {0u, 1u, 8u, 9u};
        for (bool full : {false, true}) {
            Words lengths(lens, lens + rows), tokens(rows * kTopTokens, kPad),
                blocks(rows * kTopBlocks, kPad), pool(cap / 4), buffers(kHostScratchWords);
            for (unsigned i = 0; i < rows; ++i) {
                const unsigned valid_tok = std::min<uint32_t>(lens[i], kTopTokens);
                for (unsigned j = 0; j < valid_tok; ++j)
                    tokens[i * kTopTokens + j] = j;
                const unsigned nb = (lens[i] + 7u) / 8u;
                for (unsigned j = 0; j < nb; ++j)
                    blocks[i * kTopBlocks + j] = j;
            }
            ChunkPlan cp{};
            assert(build_chunk_plan(rows, full, 0, cap, cp));
            for (unsigned r = 0; r < 3; ++r) {
                assert(pack_frame(full, 0, cp.row_count[r],
                                  cp.row_count[r] ? tokens.data() + cp.row_lo[r] * kTopTokens : nullptr,
                                  full && cp.row_count[r] ? blocks.data() + cp.row_lo[r] * kTopBlocks : nullptr,
                                  pool.data() + cp.byte_offsets[r] / 4, cp.byte_lengths[r] / 4));
            }
            PeerOut ps[2]{};
            for (unsigned p = 0; p < 2; ++p) {
                ps[p].tokens = buffers.data() + p * kPeerSlotWords;
                ps[p].blocks = full ? ps[p].tokens + per_rank_cap(true) * kTopTokens : nullptr;
            }
            assert(validate_chunk_frames(full, 1, lengths.data(), cp,
                reinterpret_cast<const uint8_t *>(pool.data()), cap, ps) == 0u);
            // Corrupt token padding of row 1 (len=1): token index 1 must be kPad.
            const size_t r0 = cp.byte_offsets[0] / 4;
            const uint32_t saved_tok = pool[r0 + 1 + 1];
            pool[r0 + 1 + 1] = 0u;
            assert(validate_chunk_frames(full, 1, lengths.data(), cp,
                reinterpret_cast<const uint8_t *>(pool.data()), cap, ps) == kStatusProtocol);
            pool[r0 + 1 + 1] = saved_tok;
            // Corrupt block padding for row 1 (len=1, n_blocks=1): block index 1
            // is padding and must be kPad. Row 1 is the second row in rank 0's slice.
            if (full) {
                const size_t stride_words = 1 + kTopTokens + kTopBlocks;
                const size_t pad_pos = stride_words + 1 + kTopTokens + 1;
                const uint32_t saved_blk = pool[pad_pos];
                pool[pad_pos] = 1u;
                assert(validate_chunk_frames(true, 1, lengths.data(), cp,
                    reinterpret_cast<const uint8_t *>(pool.data()), cap, ps) == kStatusProtocol);
                pool[pad_pos] = saved_blk;
            }
        }
        std::printf("PASS frame edge: zero/small lengths and token/block padding\n");
    }
    std::printf("PASS frames: pack/validate all ranks, empty owners, errors, mode mismatch, pins\n");
}

int main() {
    test_eligibility();
    test_pages_valid();
    test_frames();
    std::printf("ALL PASS\n");
    return 0;
}
