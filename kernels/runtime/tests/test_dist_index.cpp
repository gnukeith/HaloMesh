// Host proof suite for the lossless 3-way distributed indexer (dist_index.hpp)
// and for the exact-arithmetic equivalence of the index scoring and selection
// kernel variants it can dispatch to on each owner slice.
//
// Everything here is host-emulated from the same header constants and inline
// helpers the HIP kernels use. Hardware execution on gfx1151 is a separate,
// required gate; this suite proves the algebraic, framing and selection parts.
#include "dist_index.hpp"
#include "selection.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace hmrt::dist_idx;

static int g_checks = 0;

static void check(bool ok, const char *expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        std::exit(1);
    }
    ++g_checks;
}
#define CHECK(e) check((e), #e, __LINE__)

namespace {

struct Rng {
    std::mt19937 g;
    explicit Rng(uint32_t seed) : g(seed) {}
    uint32_t u32() { return g(); }
    uint32_t range(uint32_t n) { return g() % n; }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(g() >> 8) * (1.0f / 16777216.0f);
    }
};

uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// ---------------------------------------------------------------------------
// 1. Ownership partition, chunking and eligibility contract
// ---------------------------------------------------------------------------

void test_partition_and_chunks() {
    CHECK(kWorldSize == 3u);
    CHECK(kTopTokens == 512u && kTopBlocks == 2048u && kPad == UINT32_MAX);
    CHECK(kDefaultWireCapBytes == size_t(4096) * 1280u * 2u);
    CHECK(per_rank_cap(false) == 1703u);
    CHECK(per_rank_cap(true) == 341u);
    CHECK(kHostScratchWords == 2u * size_t(341) * (kTopTokens + kTopBlocks));

    for (uint32_t rows = 0; rows <= 8192; ++rows) {
        CHECK(boundary(rows, 0) == 0u);
        CHECK(boundary(rows, 3) == rows);
        uint32_t prev = 0;
        for (uint32_t r = 0; r < 3; ++r) {
            uint32_t b = boundary(rows, r);
            CHECK(b >= prev);
            prev = b;
        }
        uint32_t n0 = boundary(rows, 1) - boundary(rows, 0);
        uint32_t n1 = boundary(rows, 2) - boundary(rows, 1);
        uint32_t n2 = boundary(rows, 3) - boundary(rows, 2);
        CHECK(n0 + n1 + n2 == rows);
        CHECK(n0 >= n1 && n1 >= n2);
        CHECK(n0 - n2 <= 1u);
    }
    CHECK(boundary(8192, 1) == 2731u);
    CHECK(boundary(8192, 2) == 5462u);
    CHECK(chunk_count(0, false) == 0u);
    CHECK(chunk_count(8193, false) == 0u);
    CHECK(chunk_count(4096, false) == 1u);
    CHECK(chunk_count(5109, false) == 1u); // 1703 rows on rank 0
    CHECK(chunk_count(5110, false) == 2u); // 1704 rows on rank 0
    CHECK(chunk_count(8192, false) == 2u); // 2731 rows on rank 0
    CHECK(chunk_count(1022, true) == 1u);
    CHECK(chunk_count(1023, true) == 1u);
    CHECK(chunk_count(1024, true) == 2u);
    CHECK(chunk_count(8192, true) == 9u); // ceil(2731 / 341)
    CHECK(per_rank_cap(false, 1024) == 0u);
    CHECK(chunk_count(8, false, 1024) == 0u);

    const size_t caps[] = {kDefaultWireCapBytes, size_t(1) << 20, size_t(64) << 10,
                           size_t(4096), size_t(1024)};
    const uint32_t row_set[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 341, 342,
                                1022, 1023, 1024, 1703, 1704, 2731, 4096, 5110, 8192};
    for (bool candidates : {false, true}) {
        const size_t sb = stride_bytes(candidates);
        for (size_t cap : caps) {
            const uint32_t pr = per_rank_cap(candidates, cap);
            for (uint32_t rows : row_set) {
                const uint32_t n_chunks = chunk_count(rows, candidates, cap);
                if (!pr) {
                    CHECK(n_chunks == 0u);
                    ChunkPlan bad{};
                    CHECK(!build_chunk_plan(rows, candidates, 0, cap, bad));
                    continue;
                }
                std::vector<uint32_t> next_row(3, 0);
                std::vector<uint32_t> owner_lo(3), owner_hi(3);
                for (uint32_t r = 0; r < 3; ++r) {
                    owner_lo[r] = boundary(rows, r);
                    owner_hi[r] = boundary(rows, r + 1);
                    next_row[r] = owner_lo[r];
                }
                for (uint32_t c = 0; c < n_chunks; ++c) {
                    ChunkPlan cp{};
                    CHECK(build_chunk_plan(rows, candidates, c, cap, cp));
                    size_t cursor = 0;
                    size_t sum_len = 0;
                    for (uint32_t r = 0; r < 3; ++r) {
                        CHECK(cp.row_lo[r] == next_row[r]);
                        CHECK(cp.row_hi[r] >= cp.row_lo[r]);
                        CHECK(cp.row_hi[r] - cp.row_lo[r] == cp.row_count[r]);
                        CHECK(cp.row_count[r] <= pr);
                        CHECK(cp.byte_offsets[r] == cursor);
                        CHECK(cp.byte_offsets[r] % sizeof(uint32_t) == 0u);
                        const size_t expected =
                            cp.row_count[r] ? size_t(cp.row_count[r]) * sb : sizeof(uint32_t);
                        CHECK(cp.byte_lengths[r] == expected);
                        CHECK(cp.byte_lengths[r] % sizeof(uint32_t) == 0u);
                        CHECK(cp.byte_lengths[r] >= sizeof(uint32_t));
                        CHECK(cp.byte_offsets[r] + cp.byte_lengths[r] <= cap);
                        cursor += cp.byte_lengths[r];
                        sum_len += cp.byte_lengths[r];
                        next_row[r] = cp.row_hi[r];
                    }
                    CHECK(cursor == cp.total_bytes);
                    CHECK(sum_len == cp.total_bytes);
                    CHECK(cp.total_bytes <= cap);
                }
                for (uint32_t r = 0; r < 3; ++r) CHECK(next_row[r] == owner_hi[r]);
                ChunkPlan bad{};
                CHECK(!build_chunk_plan(rows, candidates, n_chunks, cap, bad));
            }
        }
    }

    // Eligibility matrix.
    const bool on = true;
    CHECK(eligible(on, 3, 0, 4, 32768, false, false, true));
    CHECK(eligible(on, 3, 2, 3, 32768, false, false, false));
    CHECK(eligible(on, 3, 0, 8192, 32768, false, false, true));
    CHECK(!eligible(on, 3, 0, 2, 32768, false, false, false));
    CHECK(!eligible(on, 3, 0, 3, 32768, false, false, true));
    CHECK(!eligible(on, 3, 0, 8193, 32768, false, false, true));
    CHECK(!eligible(on, 3, 0, 4, 32767, false, false, true));
    CHECK(!eligible(on, 2, 0, 4, 32768, false, false, true));
    CHECK(!eligible(on, 4, 0, 4, 32768, false, false, true));
    CHECK(!eligible(on, 3, 3, 4, 32768, false, false, true));
    CHECK(!eligible(on, 3, 0, 4, 32768, true, false, true));
    CHECK(!eligible(on, 3, 0, 4, 32768, false, true, true));
    CHECK(!eligible(false, 3, 0, 4, 32768, false, false, true));
    CHECK(!eligible(on, 3, 0, 0, 32768, false, false, true));
    CHECK(!eligible(on, 3, 0, 4, 0, false, false, true));
}

void test_error_and_page_contract() {
    bool fatal = true;
    CHECK(map_device_error(0, fatal) == 0u && !fatal);
    CHECK(map_device_error(kDeviceErrNonfinite, fatal) == kStatusNonfinite && !fatal);
    CHECK(map_device_error(kDeviceErrInvalidArg, fatal) == kStatusBadPage && !fatal);
    for (uint32_t raw : {2u, 4u, 7u, 255u}) {
        fatal = false;
        CHECK(map_device_error(raw, fatal) == kStatusProtocol && fatal);
    }

    const uint32_t pages_ok[] = {0, 1, 2, 3};
    CHECK(pages_valid_for_row(nullptr, 0, 0, 0, 1));
    CHECK(pages_valid_for_row(nullptr, 0, 0, 0, 2));
    CHECK(pages_valid_for_row(pages_ok, 4, 4, 1, 1));
    CHECK(pages_valid_for_row(pages_ok, 4, 4, 4 * kPageTokens, 1));
    CHECK(!pages_valid_for_row(pages_ok, 4, 4, 4 * kPageTokens + 1, 1));
    CHECK(pages_valid_for_row(pages_ok, 4, 4, 256, 2));
    CHECK(!pages_valid_for_row(pages_ok, 4, 4, 257, 2));
    CHECK(pages_valid_for_row(pages_ok, 4, 4, kMaxContext / 2, 2) == false);
    std::vector<uint32_t> full_pages(kMaxContext / kPageTokens, 0);
    CHECK(pages_valid_for_row(full_pages.data(), full_pages.size(), uint32_t(full_pages.size()),
                              kMaxContext / 2, 2));
    CHECK(!pages_valid_for_row(full_pages.data(), full_pages.size(),
                               uint32_t(full_pages.size()), kMaxContext / 2 + 1, 2));
    CHECK(!pages_valid_for_row(pages_ok, 4, 4, 1, 3));
    CHECK(!pages_valid_for_row(nullptr, 4, 4, 1, 1));
    CHECK(!pages_valid_for_row(pages_ok, 4, 0, 1, 1));
    CHECK(!pages_valid_for_row(pages_ok, 3, 4, 4 * kPageTokens, 1));
    const uint32_t pages_bad[] = {0, 4};
    CHECK(!pages_valid_for_row(pages_bad, 2, 4, 2 * kPageTokens, 1));
    CHECK(!pages_valid_for_row(pages_ok, 4, 4, kMaxContext + 1, 1));
    CHECK(!pages_valid_for_row(pages_ok, 4, 4, kMaxContext, 2));

    const uint32_t ids_ok[] = {0, 1, 2, kPad, kPad};
    CHECK(validate_id_list(ids_ok, 5, 3));
    const uint32_t ids_pad_gap[] = {0, kPad, 2, kPad, kPad};
    CHECK(!validate_id_list(ids_pad_gap, 5, 3));
    const uint32_t ids_dup[] = {0, 1, 1, kPad, kPad};
    CHECK(!validate_id_list(ids_dup, 5, 3));
    const uint32_t ids_desc[] = {1, 0, 2, kPad, kPad};
    CHECK(!validate_id_list(ids_desc, 5, 3));
    const uint32_t ids_oob[] = {0, 1, 3, kPad, kPad};
    CHECK(!validate_id_list(ids_oob, 5, 3));
    const uint32_t ids_pad_missing[] = {0, 1, 2, 0, kPad};
    CHECK(!validate_id_list(ids_pad_missing, 5, 3));
    const uint32_t ids_all_pad[] = {kPad, kPad, kPad};
    CHECK(validate_id_list(ids_all_pad, 3, 0));
    const uint32_t ids_zero[] = {0, 0, 0};
    CHECK(!validate_id_list(ids_zero, 3, 3));
}

// ---------------------------------------------------------------------------
// 2. Frame packing and validation
// ---------------------------------------------------------------------------

struct RowOut {
    std::vector<uint32_t> tokens; // 512
    std::vector<uint32_t> blocks; // 2048 (candidates only)
};

RowOut make_row_out(Rng &rng, uint32_t len, bool candidates) {
    RowOut o;
    o.tokens.assign(kTopTokens, kPad);
    o.blocks.assign(kTopBlocks, kPad);
    const uint32_t nt = std::min(kTopTokens, len);
    for (uint32_t i = 0; i < nt; ++i) {
        if (len <= kTopTokens) {
            o.tokens[i] = i;
        } else {
            uint32_t base = uint32_t(uint64_t(i) * len / nt);
            o.tokens[i] = base;
        }
    }
    // Ensure strict ascending for the sampled case.
    for (uint32_t i = 1; i < nt; ++i)
        if (o.tokens[i] <= o.tokens[i - 1]) o.tokens[i] = o.tokens[i - 1] + 1;
    if (nt) CHECK(o.tokens[nt - 1] < len);
    if (candidates) {
        const uint32_t nb = (len + 7u) / 8u;
        const uint32_t nsel = std::min(kTopBlocks, nb);
        if (nb <= kTopBlocks) {
            for (uint32_t i = 0; i < nsel; ++i) o.blocks[i] = i;
        } else {
            o.blocks[0] = 0;
            for (uint32_t i = 1; i + 1 < nsel; ++i) {
                uint32_t span = (nb - 1u) / (nsel - 1u);
                uint32_t id = i * span + rng.range(span);
                if (id <= o.blocks[i - 1]) id = o.blocks[i - 1] + 1;
                if (id >= nb - 1u) id = nb - 2u - (nsel - 2u - i);
                o.blocks[i] = id;
            }
            o.blocks[nsel - 1] = nb - 1u; // pinned newest block
            for (uint32_t i = 1; i < nsel; ++i) CHECK(o.blocks[i] > o.blocks[i - 1]);
        }
    }
    return o;
}

void test_frames_and_roundtrip() {
    // pack_frame argument contract.
    uint32_t one = 0;
    uint32_t row_tok[2 * kTopTokens] = {};
    uint32_t row_blk[kTopBlocks] = {};
    CHECK(!pack_frame(false, 0, 0, nullptr, nullptr, nullptr, 0));
    CHECK(!pack_frame(false, 0, 0, nullptr, nullptr, &one, 0));
    CHECK(pack_frame(false, kStatusBadPage, 0, nullptr, nullptr, &one, 1) && one == kStatusBadPage);
    CHECK(!pack_frame(false, 0, 1, nullptr, nullptr, &one, 1));
    CHECK(!pack_frame(false, 0, 1, row_tok, nullptr, &one, kTopTokens));
    CHECK(pack_frame(false, kStatusNonfinite, 1, nullptr, nullptr, &one, 1) == false);
    uint32_t frame[kHalfStrideWords] = {};
    CHECK(pack_frame(false, 0, 1, row_tok, nullptr, frame, kHalfStrideWords));
    CHECK(pack_frame(false, kStatusNonfinite, 1, nullptr, nullptr, frame, kHalfStrideWords));
    CHECK(frame[0] == kStatusNonfinite);
    for (size_t i = 1; i < kHalfStrideWords; ++i) CHECK(frame[i] == kPad);
    uint32_t cframe[kLayer20StrideWords] = {};
    CHECK(!pack_frame(true, 0, 1, row_tok, nullptr, cframe, kLayer20StrideWords));
    CHECK(pack_frame(true, 0, 1, row_tok, row_blk, cframe, kLayer20StrideWords));
    CHECK(pack_frame(true, 0, 1, row_tok, row_blk, cframe, kLayer20StrideWords - 1) == false);

    Rng rng(0xd1571u);
    const uint32_t row_set[] = {1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 341, 342, 1024, 1703, 1704,
                                2731, 4096, 8192};
    for (bool candidates : {false, true}) {
        const size_t sw = stride_words(candidates);
        for (uint32_t rows : row_set) {
            std::vector<uint32_t> lengths(rows);
            std::vector<RowOut> full(rows);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t kind = rng.range(5);
                lengths[r] = kind == 0 ? 1u : kind == 1 ? uint32_t(rng.range(512) + 1)
                              : kind == 2 ? 512u
                              : kind == 3 ? uint32_t(rng.range(8192) + 513)
                                          : uint32_t(rng.range(65536) + 1);
                full[r] = make_row_out(rng, lengths[r], candidates);
            }
            const uint32_t n_chunks = chunk_count(rows, candidates);
            CHECK(n_chunks >= 1u);
            // Every chunk's wire buffer is filled by the three ranks in a
            // rotated order; validation must not depend on arrival order.
            for (uint32_t c = 0; c < n_chunks; ++c) {
                ChunkPlan cp{};
                CHECK(build_chunk_plan(rows, candidates, c, kDefaultWireCapBytes, cp));
                std::vector<uint8_t> wire(cp.total_bytes, 0);
                for (uint32_t step = 0; step < 3; ++step) {
                    const uint32_t rank = (step + c) % 3u;
                    const uint32_t lo = cp.row_lo[rank];
                    const uint32_t cnt = cp.row_count[rank];
                    auto *dst = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[rank]);
                    if (!cnt) {
                        CHECK(pack_frame(candidates, 0, 0, nullptr, nullptr, dst,
                                         cp.byte_lengths[rank] / sizeof(uint32_t)));
                        continue;
                    }
                    // Pack one row at a time into the rank slice.
                    for (uint32_t i = 0; i < cnt; ++i) {
                        uint32_t *row_dst = dst + size_t(i) * sw;
                        CHECK(pack_frame(candidates, 0, 1, full[lo + i].tokens.data(),
                                         candidates ? full[lo + i].blocks.data() : nullptr,
                                         row_dst, sw));
                    }
                }
                for (uint32_t rank = 0; rank < 3; ++rank) {
                    std::vector<uint32_t> peer_tok[2], peer_blk[2];
                    PeerOut peers[2]{};
                    // Peer slot order is the two non-local ranks ascending.
                    unsigned pi = 0;
                    for (uint32_t r = 0; r < 3; ++r) {
                        if (r == rank) continue;
                        peer_tok[pi].assign(size_t(cp.row_count[r]) * kTopTokens, 0);
                        peer_blk[pi].assign(
                            candidates ? size_t(cp.row_count[r]) * kTopBlocks : 0, 0);
                        peers[pi].tokens = peer_tok[pi].data();
                        peers[pi].blocks = candidates ? peer_blk[pi].data() : nullptr;
                        ++pi;
                    }
                    uint32_t gstat = validate_chunk_frames(candidates, rank, lengths.data(), cp,
                                                           wire.data(), kDefaultWireCapBytes, peers);
                    CHECK(gstat == 0u);
                    CHECK(peers[0].rank != rank && peers[1].rank != rank);
                    CHECK(peers[0].rank < peers[1].rank);
                    std::vector<uint32_t> got_tok(size_t(rows) * kTopTokens, kPad);
                    std::vector<uint32_t> got_blk(candidates ? size_t(rows) * kTopBlocks : 0, kPad);
                    std::vector<uint8_t> covered(rows, 0);
                    const uint32_t llo = cp.row_lo[rank];
                    for (uint32_t i = 0; i < cp.row_count[rank]; ++i) {
                        std::memcpy(got_tok.data() + size_t(llo + i) * kTopTokens,
                                    full[llo + i].tokens.data(), kTopTokens * sizeof(uint32_t));
                        if (candidates)
                            std::memcpy(got_blk.data() + size_t(llo + i) * kTopBlocks,
                                        full[llo + i].blocks.data(),
                                        kTopBlocks * sizeof(uint32_t));
                        covered[llo + i] = 1;
                    }
                    for (unsigned p = 0; p < 2; ++p) {
                        const uint32_t plo = peers[p].row_lo;
                        for (uint32_t i = 0; i < peers[p].row_count; ++i) {
                            std::memcpy(got_tok.data() + size_t(plo + i) * kTopTokens,
                                        peers[p].tokens + size_t(i) * kTopTokens,
                                        kTopTokens * sizeof(uint32_t));
                            if (candidates)
                                std::memcpy(got_blk.data() + size_t(plo + i) * kTopBlocks,
                                            peers[p].blocks + size_t(i) * kTopBlocks,
                                            kTopBlocks * sizeof(uint32_t));
                            covered[plo + i] = 1;
                        }
                    }
                    for (uint32_t r = 0; r < rows; ++r) {
                        if (!covered[r]) continue;
                        CHECK(std::memcmp(got_tok.data() + size_t(r) * kTopTokens,
                                          full[r].tokens.data(), kTopTokens * sizeof(uint32_t)) == 0);
                        if (candidates)
                            CHECK(std::memcmp(got_blk.data() + size_t(r) * kTopBlocks,
                                              full[r].blocks.data(),
                                              kTopBlocks * sizeof(uint32_t)) == 0);
                    }
                }
            }
        }
    }

    // Fault injection on a small, fully controlled chunk.
    const uint32_t rows = 8;
    std::vector<uint32_t> lengths(rows, 0);
    std::vector<RowOut> full(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        lengths[r] = 200000u + r * 50000u;
        full[r] = make_row_out(rng, lengths[r], true);
    }
    for (bool candidates : {false, true}) {
        const size_t sw = stride_words(candidates);
        ChunkPlan cp{};
        CHECK(build_chunk_plan(rows, candidates, 0, kDefaultWireCapBytes, cp));
        std::vector<uint8_t> base_wire(cp.total_bytes, 0);
        for (uint32_t r = 0; r < 3; ++r) {
            auto *dst = reinterpret_cast<uint32_t *>(base_wire.data() + cp.byte_offsets[r]);
            for (uint32_t i = 0; i < cp.row_count[r]; ++i) {
                const uint32_t row = cp.row_lo[r] + i;
                CHECK(pack_frame(candidates, 0, 1, full[row].tokens.data(),
                                 candidates ? full[row].blocks.data() : nullptr,
                                 dst + size_t(i) * sw, sw));
            }
        }
        auto run = [&](const std::vector<uint8_t> &wire, uint32_t local_rank,
                       const std::vector<uint32_t> &lens, const ChunkPlan &plan,
                       size_t cap_bytes, bool null_peer) {
            std::vector<uint32_t> tok[2], blk[2];
            for (unsigned p = 0; p < 2; ++p) {
                tok[p].assign(size_t(plan.row_count[0]) * kTopTokens, 0xdeadbeefu);
                blk[p].assign(candidates ? size_t(plan.row_count[0]) * kTopBlocks : 0, 0xdeadbeefu);
            }
            PeerOut peers[2]{};
            for (unsigned p = 0; p < 2; ++p) {
                peers[p].tokens = null_peer ? nullptr : tok[p].data();
                peers[p].blocks = candidates && !null_peer ? blk[p].data() : nullptr;
            }
            return validate_chunk_frames(candidates, local_rank, lens.data(), plan,
                                         wire.data(), cap_bytes, peers);
        };
        CHECK(run(base_wire, 0, lengths, cp, kDefaultWireCapBytes, false) == 0u);
        CHECK(run(base_wire, 1, lengths, cp, kDefaultWireCapBytes, false) == 0u);
        CHECK(run(base_wire, 2, lengths, cp, kDefaultWireCapBytes, false) == 0u);
        CHECK(run(base_wire, 0, lengths, cp, kDefaultWireCapBytes, true) == kStatusProtocol);
        CHECK(run(base_wire, 3, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
        CHECK(run(base_wire, 0, lengths, cp, cp.total_bytes - 1u, false) == kStatusProtocol);
        CHECK(validate_chunk_frames(candidates, 0, nullptr, cp, base_wire.data(),
                                    kDefaultWireCapBytes, nullptr) == kStatusProtocol);
        CHECK(validate_chunk_frames(candidates, 0, lengths.data(), cp, nullptr,
                                    kDefaultWireCapBytes, nullptr) == kStatusProtocol);

        auto mutate_word = [&](uint32_t rank, uint32_t row, uint32_t word_index, uint32_t value) {
            std::vector<uint8_t> w = base_wire;
            auto *p = reinterpret_cast<uint32_t *>(w.data() + cp.byte_offsets[rank]) +
                      size_t(row) * sw + word_index;
            *p = value;
            return w;
        };
        // Row status bits propagate without validating the garbage row body.
        for (uint32_t bit : {kStatusNonfinite, kStatusBadPage, kStatusProtocol}) {
            auto w = mutate_word(1, 2, 0, bit);
            CHECK(run(w, 0, lengths, cp, kDefaultWireCapBytes, false) == bit);
            CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == bit);
            auto *p = reinterpret_cast<uint32_t *>(w.data() + cp.byte_offsets[1]) + size_t(2) * sw;
            for (size_t i = 1; i < sw; ++i) p[i] = 0x12345678u;
            CHECK(run(w, 0, lengths, cp, kDefaultWireCapBytes, false) == bit);
        }
        {
            auto w = mutate_word(0, 0, 0, 8u); // unknown bit
            CHECK(run(w, 2, lengths, cp, kDefaultWireCapBytes, false) == (8u | kStatusProtocol));
        }
        {
            // Zero-filled peer slice (missing transfer) is rejected, never accepted.
            std::vector<uint8_t> w = base_wire;
            std::memset(w.data() + cp.byte_offsets[2], 0, cp.byte_lengths[2]);
            CHECK(run(w, 0, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
        }
        // Token list faults on rank 0 row 0.
        const uint32_t row0 = cp.row_lo[0];
        const uint32_t len0 = lengths[row0];
        const uint32_t nt0 = std::min(kTopTokens, len0);
        if (nt0 > 2) {
            auto w = mutate_word(0, 0, 1 + 1, full[row0].tokens[0]); // duplicate
            CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
            auto w2 = mutate_word(0, 0, 1 + 0, full[row0].tokens[1]); // descending
            CHECK(run(w2, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
        }
        if (nt0 < kTopTokens) {
            auto w = mutate_word(0, 0, 1 + nt0, 0u); // bad padding
            CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
        }
        {
            auto w = mutate_word(0, 0, 1 + 0, len0); // out of range id
            CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
        }
        // Length beyond context is a protocol fault.
        {
            auto lens = lengths;
            lens[row0] = kMaxContext + 1u;
            CHECK(run(base_wire, 1, lens, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
        }
        if (candidates) {
            const uint32_t nb = (len0 + 7u) / 8u;
            if (nb <= kTopBlocks && nb > 1) {
                auto w = mutate_word(0, 0, 1 + kTopTokens + nb - 1u, kPad); // missing pin
                CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
            }
            if (nb > kTopBlocks) {
                // Valid ascending list without the newest-block pin.
                std::vector<uint8_t> w = base_wire;
                auto *p = reinterpret_cast<uint32_t *>(w.data() + cp.byte_offsets[0]) +
                          1 + kTopTokens;
                for (uint32_t i = 0; i < kTopBlocks; ++i) p[i] = i;
                CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
            }
            {
                auto w = mutate_word(0, 0, 1 + kTopTokens + 0, full[row0].blocks[1]); // duplicate/desc
                CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
            }
            {
                auto w = mutate_word(0, 0, 1 + kTopTokens + 0, nb); // out of range block
                CHECK(run(w, 1, lengths, cp, kDefaultWireCapBytes, false) == kStatusProtocol);
            }
        }
        // Tampered plans.
        {
            ChunkPlan bad = cp;
            bad.byte_lengths[0] += 4;
            CHECK(validate_chunk_frames(candidates, 0, lengths.data(), bad, base_wire.data(),
                                        kDefaultWireCapBytes, nullptr) == kStatusProtocol);
            bad = cp;
            bad.byte_offsets[1] += 1;
            CHECK(validate_chunk_frames(candidates, 0, lengths.data(), bad, base_wire.data(),
                                        kDefaultWireCapBytes, nullptr) == kStatusProtocol);
            bad = cp;
            bad.byte_offsets[2] = size_t(kDefaultWireCapBytes) - 2;
            CHECK(validate_chunk_frames(candidates, 0, lengths.data(), bad, base_wire.data(),
                                        kDefaultWireCapBytes, nullptr) == kStatusProtocol);
            bad = cp;
            bad.row_hi[0] += 1;
            CHECK(validate_chunk_frames(candidates, 0, lengths.data(), bad, base_wire.data(),
                                        kDefaultWireCapBytes, nullptr) == kStatusProtocol);
        }
    }
    // Empty trailing slice status propagation (rows = 1 -> ranks 1 and 2 send 4-byte words).
    {
        std::vector<uint32_t> lens = {10};
        RowOut ro = make_row_out(rng, 10, false);
        ChunkPlan cp{};
        CHECK(build_chunk_plan(1, false, 0, kDefaultWireCapBytes, cp));
        CHECK(cp.row_count[0] == 1u && cp.row_count[1] == 0u && cp.row_count[2] == 0u);
        std::vector<uint8_t> wire(cp.total_bytes, 0);
        CHECK(pack_frame(false, 0, 1, ro.tokens.data(), nullptr,
                         reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[0]),
                         cp.byte_lengths[0] / sizeof(uint32_t)));
        CHECK(pack_frame(false, 0, 0, nullptr, nullptr,
                         reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[1]), 1));
        CHECK(pack_frame(false, kStatusNonfinite, 0, nullptr, nullptr,
                         reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[2]), 1));
        PeerOut peers[2]{};
        std::vector<uint32_t> tok0(kTopTokens), tok1(kTopTokens);
        peers[0].tokens = tok0.data();
        peers[1].tokens = tok1.data();
        CHECK(validate_chunk_frames(false, 0, lens.data(), cp, wire.data(), kDefaultWireCapBytes,
                                    peers) == kStatusNonfinite);
        // Len 0 row: all padding is valid and copies cleanly.
        std::vector<uint32_t> lens0 = {0};
        RowOut empty = make_row_out(rng, 0, true);
        ChunkPlan c0{};
        CHECK(build_chunk_plan(1, true, 0, kDefaultWireCapBytes, c0));
        std::vector<uint8_t> w0(c0.total_bytes, 0);
        CHECK(pack_frame(true, 0, 1, empty.tokens.data(), empty.blocks.data(),
                         reinterpret_cast<uint32_t *>(w0.data() + c0.byte_offsets[0]),
                         c0.byte_lengths[0] / sizeof(uint32_t)));
        CHECK(pack_frame(true, 0, 0, nullptr, nullptr,
                         reinterpret_cast<uint32_t *>(w0.data() + c0.byte_offsets[1]), 1));
        CHECK(pack_frame(true, 0, 0, nullptr, nullptr,
                         reinterpret_cast<uint32_t *>(w0.data() + c0.byte_offsets[2]), 1));
        PeerOut p0[2]{};
        std::vector<uint32_t> t0(kTopTokens), t1(kTopTokens), b0(kTopBlocks), b1(kTopBlocks);
        p0[0].tokens = t0.data(); p0[0].blocks = b0.data();
        p0[1].tokens = t1.data(); p0[1].blocks = b1.data();
        CHECK(validate_chunk_frames(true, 1, lens0.data(), c0, w0.data(), kDefaultWireCapBytes,
                                    p0) == 0u);
    }
}

// ---------------------------------------------------------------------------
// 3. Exact index scoring emulation (iu8 / tile / tile16_v2)
// ---------------------------------------------------------------------------

struct DecodedQuery {
    int d[32][128];
    float s[32][4];
    float w[32];
};

int decode_nibble(uint8_t nib) {
    static constexpr int mag[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    const int m = mag[nib & 7u];
    return (nib & 8u) ? -m : m;
}

void decode_block(const uint8_t *p, int d[128], float s[4]) {
    for (int j = 0; j < 128; ++j) {
        const uint8_t byte = p[j >> 1];
        const uint8_t nib = (j & 1) ? uint8_t(byte >> 4) : uint8_t(byte & 15u);
        d[j] = decode_nibble(nib);
    }
    for (int b = 0; b < 4; ++b) s[b] = hm::scale(p[64 + b]);
}

void put_nibble(uint8_t *p, int dim, uint8_t nib) {
    uint8_t &byte = p[dim >> 1];
    if (dim & 1)
        byte = uint8_t((byte & 0x0fu) | uint8_t((nib & 15u) << 4));
    else
        byte = uint8_t((byte & 0xf0u) | (nib & 15u));
}

struct ScoreOut {
    float legacy = 0.f;
    float folded = 0.f;
    bool bad_legacy = false;
    bool bad_folded = false;
};

// Mirrors index_iu8 / index_tile (legacy order) and index_tile16_v2 (folded
// 0.25f into the query scale). Both accumulate groups in order b=0..3, heads
// in order i=0..7 per half, half pairs, then wave 1 + wave 0.
ScoreOut score_pair(const DecodedQuery &q, const uint8_t *key) {
    int kd[128];
    float ks[4];
    decode_block(key, kd, ks);
    ScoreOut out{};
    float tw_legacy[2], tw_folded[2];
    bool bad_l = false, bad_f = false;
    for (int w = 0; w < 2; ++w) {
        float p_l[2], p_f[2];
        for (int half = 0; half < 2; ++half) {
            float acc_l = 0.f, acc_f = 0.f;
            for (int i = 0; i < 8; ++i) {
                const int h = 16 * w + 2 * i + half;
                float sum_l = 0.f, sum_f = 0.f;
                for (int b = 0; b < 4; ++b) {
                    int d = 0;
                    for (int j = 0; j < 32; ++j) d += q.d[h][32 * b + j] * kd[32 * b + j];
                    const float fd = static_cast<float>(d);
                    const float qs = q.s[h][b];
                    const float kb = ks[b];
                    const float term_l = ((fd * 0.25f) * qs) * kb;
                    const float term_f = (fd * (qs * 0.25f)) * kb;
                    sum_l = sum_l + term_l;
                    sum_f = sum_f + term_f;
                }
                if (!std::isfinite(sum_l)) bad_l = true;
                if (!std::isfinite(sum_f)) bad_f = true;
                const float rl = std::fmax(sum_l, 0.f);
                const float rf = std::fmax(sum_f, 0.f);
                acc_l = acc_l + rl * q.w[h];
                acc_f = acc_f + rf * q.w[h];
            }
            p_l[half] = acc_l;
            p_f[half] = acc_f;
        }
        tw_legacy[w] = p_l[0] + p_l[1];
        tw_folded[w] = p_f[0] + p_f[1];
    }
    out.legacy = tw_legacy[1] + tw_legacy[0];
    out.folded = tw_folded[1] + tw_folded[0];
    if (!std::isfinite(out.legacy)) bad_l = true;
    if (!std::isfinite(out.folded)) bad_f = true;
    out.bad_legacy = bad_l;
    out.bad_folded = bad_f;
    return out;
}

bool same_score(const ScoreOut &s) {
    if (s.bad_legacy != s.bad_folded) return false;
    if (s.bad_legacy) return true;
    return f2u(s.legacy) == f2u(s.folded);
}

void test_scoring_parity() {
    // Header helper anchors.
    CHECK(hm::score_key(-INFINITY) == 0u);
    CHECK(hm::score_key(INFINITY) == UINT32_MAX);
    CHECK(hm::score_key(std::numeric_limits<float>::quiet_NaN()) == UINT32_MAX);
    CHECK(hm::score_key(0.0f) == 0x80000000u);
    CHECK(hm::score_key(-0.0f) == 0x80000000u);
    CHECK(hm::score_key(1.0f) > hm::score_key(0.5f));
    CHECK(hm::score_key(-1.0f) < hm::score_key(-0.5f));
    CHECK(hm::score_key(-0.5f) < hm::score_key(0.0f));
    CHECK(hm::score_key(0.0f) < hm::score_key(0.5f));
    CHECK(hm::select_bin(100, 10, 10).key == 99u && hm::select_bin(100, 10, 10).rank == 0u);
    CHECK(hm::select_bin(0, 3, 5).key == 0u && hm::select_bin(0, 3, 5).rank == 3u);
    CHECK(hm::emitted_key(7, 1, 9) == UINT32_MAX);
    CHECK(hm::emitted_key(7, 0, 9) == 7u);
    CHECK(hm::emitted_key(7, 1, 0) == 7u);
    CHECK(hm::kept_before(hm::wave_winners(5, 100, 3), 3) == 8u);
    CHECK(hm::kept_before(hm::wave_winners(5, 2, 3), 3) == 7u);

    // Decode anchors: nibble 0x2 -> +2, 0x4 -> +4, 0xA -> -2, 0xF -> -12.
    {
        uint8_t block[68] = {};
        put_nibble(block, 0, 0x2);
        put_nibble(block, 1, 0x4);
        put_nibble(block, 2, 0xA);
        put_nibble(block, 3, 0xF);
        int d[128];
        float s[4];
        decode_block(block, d, s);
        CHECK(d[0] == 2 && d[1] == 4 && d[2] == -2 && d[3] == -12);
        CHECK(d[4] == 0 && d[127] == 0);
        CHECK(s[0] == hm::scale(0));
        CHECK(s[0] == 0x1p-127f);
    }

    Rng rng(0x5c0a1e5u);
    const uint8_t scale_choices[] = {0, 1, 2, 64, 100, 127, 128, 140, 154};
    const uint8_t extreme_scales[] = {0, 1, 127, 200, 253, 254};
    auto make_block = [&](uint8_t *p, int mode, bool extreme = false) {
        if (mode == 0) {
            for (int i = 0; i < 64; ++i) p[i] = uint8_t(rng.u32());
        } else if (mode == 1) {
            std::memset(p, 0, 64);
        } else if (mode == 2) {
            std::memset(p, 0x77, 64);
        } else if (mode == 3) {
            std::memset(p, 0xFF, 64);
        } else {
            std::memset(p, 0x88, 64); // sign bit only -> all zeros
        }
        for (int b = 0; b < 4; ++b) {
            if (extreme)
                p[64 + b] = extreme_scales[rng.range(sizeof(extreme_scales))];
            else
                p[64 + b] = scale_choices[rng.range(sizeof(scale_choices))];
        }
    };

    int valid_checks = 0;
    for (int trial = 0; trial < 96; ++trial) {
        DecodedQuery dq{};
        for (int h = 0; h < 32; ++h) {
            uint8_t qb[68];
            make_block(qb, trial < 5 ? trial : 0);
            decode_block(qb, dq.d[h], dq.s[h]);
            const int wmode = rng.range(6);
            dq.w[h] = wmode == 0 ? 0.f : wmode == 1 ? 1.f : wmode == 2 ? -1.f
                      : wmode == 3 ? -0.0f : rng.uniform(-3.f, 3.f);
        }
        for (int k = 0; k < 8; ++k) {
            uint8_t kb[68];
            make_block(kb, trial < 5 ? (trial + k) % 5 : 0);
            const ScoreOut s = score_pair(dq, kb);
            CHECK(same_score(s));
            if (!s.bad_legacy) ++valid_checks;
        }
    }
    CHECK(valid_checks > 600);
    // Extreme scales exercise overflow/underflow agreement; both orders must
    // either produce identical finite bits or both report non-finite.
    for (int trial = 0; trial < 64; ++trial) {
        DecodedQuery dq{};
        for (int h = 0; h < 32; ++h) {
            uint8_t qb[68];
            make_block(qb, 0, true);
            decode_block(qb, dq.d[h], dq.s[h]);
            dq.w[h] = rng.uniform(-2.f, 2.f);
        }
        uint8_t kb[68];
        make_block(kb, 0, true);
        const ScoreOut s = score_pair(dq, kb);
        CHECK(same_score(s));
    }

    // Non-finite inputs must agree on rejection in both accumulation orders.
    {
        DecodedQuery dq{};
        uint8_t qb[68];
        make_block(qb, 0);
        for (int h = 0; h < 32; ++h) {
            decode_block(qb, dq.d[h], dq.s[h]);
            dq.w[h] = 1.f;
        }
        uint8_t kb[68];
        make_block(kb, 0);
        kb[64] = 255; // E8M0 NaN scale
        ScoreOut s = score_pair(dq, kb);
        CHECK(same_score(s) && s.bad_legacy && s.bad_folded);
        make_block(kb, 0);
        dq.s[7][2] = hm::scale(255);
        s = score_pair(dq, kb);
        CHECK(same_score(s) && s.bad_legacy && s.bad_folded);
        dq.s[7][2] = hm::scale(127);
        dq.w[3] = std::numeric_limits<float>::quiet_NaN();
        s = score_pair(dq, kb);
        CHECK(same_score(s) && s.bad_legacy && s.bad_folded);
        dq.w[3] = 1.f;
        // Overflow through large scale: both orders must overflow identically.
        uint8_t bigq[68];
        make_block(bigq, 0);
        for (int j = 0; j < 64; ++j) bigq[j] = 0x77;
        bigq[64] = 254;
        decode_block(bigq, dq.d[0], dq.s[0]);
        uint8_t bigk[68];
        for (int j = 0; j < 64; ++j) bigk[j] = 0x77;
        bigk[64] = 254;
        s = score_pair(dq, bigk);
        CHECK(same_score(s));
    }
}

// ---------------------------------------------------------------------------
// 4. Selection emulation: select_local (Items / streaming), select_pass, shortlist
// ---------------------------------------------------------------------------

template <class KeyFn>
hm::Cutoff cutoff_radix(unsigned width, unsigned limit, KeyFn key_at) {
    unsigned prefix = 0;
    unsigned rank = width > limit ? limit : 0;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        unsigned bins[256] = {};
        for (unsigned i = 0; i < width; ++i) {
            const unsigned k = key_at(i);
            if (hm::matches(k, prefix, static_cast<unsigned>(shift)))
                bins[(k >> shift) & 255u]++;
        }
        unsigned acc = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
            const unsigned count = bins[b];
            if (acc + count >= rank) {
                const auto next = hm::select_bin(prefix | (static_cast<unsigned>(b) << shift),
                                                 rank - acc, count);
                prefix = next.key;
                rank = next.rank;
                found = true;
                break;
            }
            acc += count;
        }
        if (!found) prefix = rank = 0;
    }
    return {prefix, rank};
}

template <class KeyFn, class EmitFn>
unsigned scatter_waves(unsigned width, hm::Cutoff cut, KeyFn key_at, unsigned threads,
                       unsigned items_cfg, EmitFn emit, uint8_t *mask) {
    const unsigned waves = threads / 32;
    const unsigned items = items_cfg ? items_cfg : (width + threads - 1) / threads;
    const unsigned step = items * 32;
    unsigned totals[32] = {};
    for (unsigned w = 0; w < waves; ++w) {
        unsigned above = 0, ties = 0;
        for (unsigned j = 0; j < items; ++j)
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned i = w * step + j * 32 + lane;
                const unsigned k = i < width ? key_at(i) : 0u;
                if (k > cut.key)
                    above++;
                else if (k && k == cut.key)
                    ties++;
            }
        totals[w] = hm::wave_winners(above, ties, cut.rank);
    }
    unsigned prior = 0;
    for (unsigned w = 0; w < waves; ++w) {
        unsigned dst = hm::kept_before(prior, cut.rank);
        unsigned seen = prior >> 16;
        for (unsigned j = 0; j < items; ++j) {
            unsigned tie_count = 0, keep_count = 0;
            unsigned j_seen = seen, j_dst = dst;
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned i = w * step + j * 32 + lane;
                const unsigned k = i < width ? key_at(i) : 0u;
                const bool tied = k && k == cut.key;
                const bool keep = k > cut.key || (tied && j_seen + tie_count < cut.rank);
                if (tied) ++tie_count;
                if (i < width && mask) mask[i] = keep ? 1 : 0;
                if (keep) {
                    ++keep_count;
                    emit(j_dst++, i, k);
                }
            }
            dst += keep_count;
            seen += tie_count;
        }
        prior += totals[w];
    }
    return hm::kept_before(prior, cut.rank);
}

template <class KeyFn, class EmitFn>
unsigned local_select(unsigned width, unsigned limit, KeyFn key_at, unsigned threads,
                      unsigned items_cfg, EmitFn emit, uint8_t *mask) {
    const auto cut = cutoff_radix(width, limit, key_at);
    const unsigned total = scatter_waves(width, cut, key_at, threads, items_cfg, emit, mask);
    for (unsigned i = total; i < limit; ++i) emit(i, UINT32_MAX, 0u);
    return total;
}

template <class KeyFn, class EmitFn>
unsigned pass_tiled(unsigned width, unsigned limit, KeyFn key_at, EmitFn emit, uint8_t *mask) {
    const auto cut = cutoff_radix(width, limit, key_at);
    const unsigned tiles = (width + 1023u) / 1024u;
    std::vector<unsigned> above(tiles), equal(tiles);
    for (unsigned t = 0; t < tiles; ++t) {
        const unsigned lo = t * 1024u, hi = std::min(width, lo + 1024u);
        unsigned a = 0, e = 0;
        for (unsigned i = lo; i < hi; ++i) {
            const unsigned k = key_at(i);
            if (k > cut.key)
                a++;
            else if (k && k == cut.key)
                e++;
        }
        above[t] = a;
        equal[t] = e;
    }
    unsigned prior_above = 0, prior_ties = 0;
    for (unsigned t = 0; t < tiles; ++t) {
        unsigned written = prior_above + std::min(prior_ties, cut.rank);
        unsigned seen = prior_ties;
        const unsigned lo = t * 1024u, hi = std::min(width, lo + 1024u);
        for (unsigned i = lo; i < hi; ++i) {
            const unsigned k = key_at(i);
            const bool tied = k && k == cut.key;
            const bool keep = k > cut.key || (tied && seen < cut.rank);
            if (tied) ++seen;
            if (mask) mask[i] = keep ? 1 : 0;
            if (keep) emit(written++, i, k);
        }
        prior_above += above[t];
        prior_ties += equal[t];
    }
    const unsigned done = prior_above + std::min(prior_ties, cut.rank);
    for (unsigned i = done; i < limit; ++i) emit(i, UINT32_MAX, 0u);
    return done;
}

template <class KeyFn, class EmitFn>
unsigned pass_dispatch(unsigned width, unsigned limit, KeyFn key_at, EmitFn emit, uint8_t *mask) {
    if (width <= 16384u) {
        if (width <= 4096u)
            return local_select(width, limit, key_at, 256, 16, emit, mask);
        return local_select(width, limit, key_at, 512, 32, emit, mask);
    }
    return pass_tiled(width, limit, key_at, emit, mask);
}

struct SelResult {
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> blocks;
    std::vector<uint8_t> mask;
};

bool eq_vec(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(uint32_t)) == 0;
}
bool eq_mask(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b) {
    return a == b;
}

void dense_oracle(unsigned n, unsigned eff, const std::vector<float> &logits, SelResult &out) {
    out.tokens.assign(kTopTokens, UINT32_MAX);
    std::vector<std::pair<uint32_t, uint32_t>> v;
    v.reserve(eff);
    for (unsigned i = 0; i < n; ++i) {
        const uint32_t k = hm::score_key(logits[i]);
        if (k) v.emplace_back(k, i);
    }
    std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    const unsigned keep = std::min<unsigned>(kTopTokens, unsigned(v.size()));
    std::vector<uint32_t> ids;
    ids.reserve(keep);
    for (unsigned i = 0; i < keep; ++i) ids.push_back(v[i].second);
    std::sort(ids.begin(), ids.end());
    for (unsigned i = 0; i < keep; ++i) out.tokens[i] = ids[i];

    const unsigned n_blocks = (n + 7u) / 8u;
    out.blocks.assign(kTopBlocks, UINT32_MAX);
    out.mask.assign(n_blocks, 0);
    std::vector<std::pair<uint32_t, uint32_t>> b;
    b.reserve(n_blocks);
    for (unsigned i = 0; i < n_blocks; ++i) {
        const uint32_t pk = hm::emitted_key(hm::block_key(logits.data(), i, eff), i, eff);
        if (pk) b.emplace_back(pk, i);
    }
    std::sort(b.begin(), b.end(), [](const auto &x, const auto &y) {
        return x.first != y.first ? x.first > y.first : x.second < y.second;
    });
    const unsigned bkeep = std::min<unsigned>(kTopBlocks, unsigned(b.size()));
    std::vector<uint32_t> bids;
    bids.reserve(bkeep);
    for (unsigned i = 0; i < bkeep; ++i) bids.push_back(b[i].second);
    std::sort(bids.begin(), bids.end());
    for (unsigned i = 0; i < bkeep; ++i) {
        out.blocks[i] = bids[i];
        out.mask[bids[i]] = 1;
    }
}

bool shortlist_select(const std::vector<float> &logits, unsigned n, unsigned eff, SelResult &out) {
    const unsigned n_blocks = (n + 7u) / 8u;
    const uint32_t pin = eff ? (eff - 1u) / 8u : UINT32_MAX;
    std::vector<uint32_t> peaks(n_blocks);
    for (unsigned i = 0; i < n_blocks; ++i)
        peaks[i] = hm::emitted_key(hm::block_key(logits.data(), i, eff), i, eff);
    auto peak_at = [&](unsigned i) { return i < n_blocks ? peaks[i] : 0u; };

    out.blocks.assign(kTopBlocks, UINT32_MAX);
    out.mask.assign(n_blocks, 0);
    out.tokens.assign(kTopTokens, UINT32_MAX);
    std::vector<uint32_t> sel_key(kTopBlocks, 0), sel_id(kTopBlocks, 0);
    bool bad = false;
    const auto bc = cutoff_radix(n_blocks, kTopBlocks, peak_at);
    const unsigned sel_count = scatter_waves(
        n_blocks, bc, peak_at, 256, 0,
        [&](unsigned slot, unsigned i, unsigned key) {
            if (slot < kTopBlocks) {
                out.blocks[slot] = i;
                sel_key[slot] = key;
                sel_id[slot] = i;
            }
            if (key == UINT32_MAX && i != pin) bad = true;
        },
        out.mask.data());
    if (!bad) {
        auto sel_at = [&](unsigned i) { return i < sel_count ? sel_key[i] : 0u; };
        const auto sc = cutoff_radix(sel_count, 513u, sel_at);
        std::vector<uint32_t> short_blocks(513u, 0);
        const unsigned short_count = scatter_waves(
            sel_count, sc, sel_at, 256, 0,
            [&](unsigned slot, unsigned i, unsigned) {
                if (slot < 513u) short_blocks[slot] = sel_id[i];
            },
            nullptr);
        bool local_done = false;
        if (eff > 0 && short_count > 0) {
            if (short_blocks[short_count - 1u] == pin) {
                const unsigned full_blocks = short_count - 1u;
                const unsigned last_span = eff - pin * 8u;
                const unsigned cand_count = full_blocks * 8u + last_span;
                std::vector<uint32_t> cand_key(cand_count, 0);
                for (unsigned idx = 0; idx < cand_count; ++idx) {
                    const unsigned slot = idx < full_blocks * 8u ? idx >> 3 : full_blocks;
                    const unsigned j = idx - slot * 8u;
                    const unsigned token = short_blocks[slot] * 8u + j;
                    unsigned k = hm::score_key(logits[token]);
                    if (k == UINT32_MAX) {
                        bad = true;
                        k = 0;
                    }
                    cand_key[idx] = k;
                }
                if (!bad) {
                    auto cand_at = [&](unsigned i) { return i < cand_count ? cand_key[i] : 0u; };
                    const auto tc = cutoff_radix(cand_count, kTopTokens, cand_at);
                    scatter_waves(
                        cand_count, tc, cand_at, 256, 0,
                        [&](unsigned slot, unsigned i, unsigned) {
                            const unsigned bslot =
                                i < full_blocks * 8u ? i >> 3 : full_blocks;
                            const unsigned j = i - bslot * 8u;
                            if (slot < kTopTokens)
                                out.tokens[slot] = short_blocks[bslot] * 8u + j;
                        },
                        nullptr);
                    local_done = true;
                }
            }
        } else {
            local_done = true;
        }
        if (!local_done) {
            auto full_at = [&](unsigned i) {
                if (i >= eff) return 0u;
                const unsigned k = hm::score_key(logits[i]);
                if (k == UINT32_MAX) {
                    bad = true;
                    return 0u;
                }
                return k;
            };
            const auto tc = cutoff_radix(n, kTopTokens, full_at);
            scatter_waves(
                n, tc, full_at, 256, 0,
                [&](unsigned slot, unsigned i, unsigned) {
                    if (slot < kTopTokens) out.tokens[slot] = i;
                },
                nullptr);
        }
    }
    return !bad;
}

std::vector<float> make_logits(unsigned n, unsigned eff, int mode, Rng &rng) {
    std::vector<float> v(n, -INFINITY);
    static const float tie_vals[7] = {-4.f, -1.f, -0.0f, 0.0f, 0.5f, 1.f, 2.f};
    for (unsigned i = 0; i < eff; ++i) {
        if (mode == 0) {
            v[i] = rng.uniform(-8.f, 8.f);
        } else if (mode == 1) {
            v[i] = tie_vals[rng.range(7)];
        } else if (mode == 2) {
            v[i] = static_cast<float>(int((i / 8u) % 11u) - 5) * 0.25f;
            if ((rng.u32() & 7u) == 0) v[i] = rng.uniform(-2.f, 2.f);
        } else {
            v[i] = 1.0f;
        }
    }
    return v;
}

const char *dense_select(unsigned n, unsigned eff, const std::vector<float> &logits, unsigned m,
                         SelResult &out) {
    const unsigned n_blocks = (n + 7u) / 8u;
    auto token_key = [&](unsigned i) { return i < n ? hm::score_key(logits[i]) : 0u; };
    std::vector<uint32_t> peaks(n_blocks);
    for (unsigned i = 0; i < n_blocks; ++i)
        peaks[i] = hm::emitted_key(hm::block_key(logits.data(), i, eff), i, eff);
    auto peak_key = [&](unsigned i) { return i < n_blocks ? peaks[i] : 0u; };

    out.tokens.assign(kTopTokens, UINT32_MAX);
    out.blocks.assign(kTopBlocks, UINT32_MAX);
    out.mask.assign(n_blocks, 0);
    auto emit_tok = [&](unsigned slot, unsigned i, unsigned) {
        if (slot < kTopTokens) out.tokens[slot] = i;
    };
    auto emit_blk = [&](unsigned slot, unsigned i, unsigned) {
        if (slot < kTopBlocks) out.blocks[slot] = i;
    };
    if (hm::shortlist_selection(m, n)) {
        SelResult sl;
        CHECK(shortlist_select(logits, n, eff, sl));
        out = std::move(sl);
        return "shortlist";
    }
    const bool local_ok =
        (n <= 40960u) || (n <= 65536u + 512u && 5u * m >= 20u) ||
        (n <= 131072u + 512u && 10u * m >= 60u) || (2u * m >= 20u);
    const unsigned threads = n <= 4096u ? 256u : 512u;
    const unsigned items = n <= 4096u ? 16u : n <= 16384u ? 32u : 0u;
    if (local_ok) {
        local_select(n, kTopTokens, token_key, threads, items, emit_tok, nullptr);
        local_select(n_blocks, kTopBlocks, peak_key, threads, items, emit_blk, out.mask.data());
        return n <= 4096u ? "local16" : n <= 16384u ? "local32" : "localstream";
    }
    pass_dispatch(n, kTopTokens, token_key, emit_tok, nullptr);
    pass_dispatch(n_blocks, kTopBlocks, peak_key, emit_blk, out.mask.data());
    return "pass";
}

void candidate_select(unsigned n, unsigned eff, const std::vector<uint32_t> &candidate_ids,
                      const std::vector<float> &cand_logits, SelResult &out, const char *&variant) {
    const unsigned width = hm::score_width(n, true);
    out.tokens.assign(kTopTokens, UINT32_MAX);
    auto key_at = [&](unsigned i) {
        if (i >= width) return 0u;
        const uint32_t pos = hm::position(candidate_ids.data(), i);
        if (pos >= eff) return 0u;
        return hm::score_key(cand_logits[i]);
    };
    auto emit = [&](unsigned slot, unsigned i, unsigned) {
        if (slot >= kTopTokens) return;
        out.tokens[slot] = i == UINT32_MAX ? UINT32_MAX : hm::position(candidate_ids.data(), i);
    };
    pass_dispatch(width, kTopTokens, key_at, emit, nullptr);
    variant = width <= 4096u ? "cand16" : "cand32";
}

void candidate_oracle(unsigned n, unsigned eff, const std::vector<uint32_t> &candidate_ids,
                      const std::vector<float> &cand_logits, SelResult &out) {
    const unsigned width = hm::score_width(n, true);
    out.tokens.assign(kTopTokens, UINT32_MAX);
    std::vector<std::pair<uint32_t, uint32_t>> v;
    for (unsigned i = 0; i < width; ++i) {
        const uint32_t pos = hm::position(candidate_ids.data(), i);
        if (pos >= eff) continue;
        const uint32_t k = hm::score_key(cand_logits[i]);
        if (k) v.emplace_back(k, pos);
    }
    std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    const unsigned keep = std::min<unsigned>(kTopTokens, unsigned(v.size()));
    std::vector<uint32_t> ids;
    ids.reserve(keep);
    for (unsigned i = 0; i < keep; ++i) ids.push_back(v[i].second);
    std::sort(ids.begin(), ids.end());
    for (unsigned i = 0; i < keep; ++i) out.tokens[i] = ids[i];
}

void test_selection_equivalence() {
    Rng rng(0x5e1ec7u);
    struct Case {
        unsigned n, eff;
        int mode;
        std::vector<unsigned> ms;
    };
    const std::vector<Case> cases = {
        {64, 64, 1, {1, 2, 3, 10}},
        {512, 512, 0, {1, 2, 3, 10}},
        {512, 100, 1, {2, 3, 10}},
        {4096, 4096, 0, {1, 3, 10}},
        {4097, 3000, 1, {1, 3, 10}},
        {16384, 16384, 2, {1, 2, 10}},
        {20000, 20000, 0, {1, 2, 10}},
        {20000, 0, 0, {2}},
        {65536, 50000, 1, {1, 2, 4, 10}},
        {131072, 100000, 1, {1, 2, 5, 6, 10}},
        {131073, 120000, 1, {1, 2, 10}},
        {40961, 40000, 0, {1, 2, 10}},
        {131073, 0, 0, {1, 2}},
        {131073, 1, 0, {1}},
        {131073, 9, 1, {2}},
        {100000, 70000, 2, {2}},
        {131072, 131072, 3, {1, 2, 10}},
    };
    int n_local16 = 0, n_local32 = 0, n_stream = 0, n_pass = 0, n_short = 0;
    for (const Case &c : cases) {
        const auto logits = make_logits(c.n, c.eff, c.mode, rng);
        SelResult oracle;
        dense_oracle(c.n, c.eff, logits, oracle);
        for (unsigned m : c.ms) {
            SelResult got;
            const char *variant = dense_select(c.n, c.eff, logits, m, got);
            if (!eq_vec(got.tokens, oracle.tokens) || !eq_vec(got.blocks, oracle.blocks) ||
                !eq_mask(got.mask, oracle.mask)) {
                std::fprintf(stderr, "selection mismatch n=%u eff=%u mode=%d m=%u variant=%s\n",
                             c.n, c.eff, c.mode, m, variant);
                std::exit(1);
            }
            ++g_checks;
            if (!std::strcmp(variant, "local16")) ++n_local16;
            else if (!std::strcmp(variant, "local32")) ++n_local32;
            else if (!std::strcmp(variant, "localstream")) ++n_stream;
            else if (!std::strcmp(variant, "pass")) ++n_pass;
            else ++n_short;
        }
    }
    CHECK(n_local16 > 0 && n_local32 > 0 && n_stream > 0 && n_pass > 0 && n_short > 0);

    // Shortlist invalid-peak rejection path (nonfinite peak on a non-pin block).
    {
        const unsigned n = 131073, eff = 120000;
        auto logits = make_logits(n, eff, 0, rng);
        logits[8 * 5 + 1] = INFINITY;
        SelResult out;
        CHECK(!shortlist_select(logits, n, eff, out));
    }
    // Maximum-context all-tie block peaks: shortlist ranks 131,072 equal
    // peaks, exercising the 16-bit wave_winners cap across 8 waves.
    {
        const unsigned n = 1048576, eff = 1048576;
        std::vector<float> logits(n, 1.0f);
        SelResult out, oracle;
        CHECK(shortlist_select(logits, n, eff, out));
        dense_oracle(n, eff, logits, oracle);
        CHECK(eq_vec(out.blocks, oracle.blocks));
        CHECK(eq_vec(out.tokens, oracle.tokens));
        CHECK(eq_mask(out.mask, oracle.mask));
    }
    // Shortlist pin is always the final block id.
    {
        const unsigned n = 131073, eff = 120000;
        auto logits = make_logits(n, eff, 1, rng);
        SelResult out;
        CHECK(shortlist_select(logits, n, eff, out));
        const uint32_t pin = (eff - 1u) / 8u;
        CHECK(out.blocks[kTopBlocks - 1] == pin);
        SelResult oracle;
        dense_oracle(n, eff, logits, oracle);
        CHECK(eq_vec(out.blocks, oracle.blocks) && eq_vec(out.tokens, oracle.tokens));
    }

    // Candidate-layer selection (compact scoring width, absolute token IDs).
    {
        struct CandCase {
            unsigned n, eff, mode;
            std::vector<unsigned> ms;
            int ids_mode; // 0 = identity, 1 = 2047 low + pin, 2 = all blocks
        };
        const std::vector<CandCase> ccs = {
            {8192, 7000, 0, {1, 2, 3, 5}, 2},
            {20000, 15000, 1, {1, 2, 3, 10}, 1},
            {2000, 1999, 1, {1, 2}, 2},
            {16384, 16384, 2, {2}, 2},
            {20000, 100, 0, {2}, 2},
            {65536, 50000, 1, {2, 4}, 1},
        };
        for (const CandCase &cc : ccs) {
            const unsigned n_blocks = (cc.n + 7u) / 8u;
            std::vector<uint32_t> ids(kTopBlocks, kPad);
            if (cc.ids_mode == 0) {
                for (unsigned i = 0; i < std::min(n_blocks, kTopBlocks); ++i) ids[i] = i;
            } else if (cc.ids_mode == 1) {
                CHECK(n_blocks > kTopBlocks);
                for (unsigned i = 0; i + 1 < kTopBlocks; ++i) ids[i] = i;
                ids[kTopBlocks - 1] = n_blocks - 1u;
            } else {
                for (unsigned i = 0; i < std::min(n_blocks, kTopBlocks); ++i) ids[i] = i;
            }
            const unsigned width = hm::score_width(cc.n, true);
            std::vector<float> cand_logits(width, -INFINITY);
            std::vector<float> dense = make_logits(cc.n, cc.eff, cc.mode, rng);
            for (unsigned i = 0; i < width; ++i) {
                const uint32_t pos = hm::position(ids.data(), i);
                if (pos < cc.eff) cand_logits[i] = dense[pos];
            }
            SelResult oracle;
            candidate_oracle(cc.n, cc.eff, ids, cand_logits, oracle);
            for (unsigned m : cc.ms) {
                SelResult got;
                const char *variant = nullptr;
                candidate_select(cc.n, cc.eff, ids, cand_logits, got, variant);
                if (!eq_vec(got.tokens, oracle.tokens)) {
                    std::fprintf(stderr, "candidate mismatch n=%u eff=%u m=%u\n", cc.n, cc.eff, m);
                    std::exit(1);
                }
                ++g_checks;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. End-to-end 3-way distributed scoring + selection + framing (host emulation)
// ---------------------------------------------------------------------------

struct RowData {
    std::vector<uint8_t> q;     // 32 * 68
    std::vector<uint8_t> keys;  // n * 68
    std::vector<float> weights; // 32
    uint32_t len = 0;
};

RowData make_row(Rng &rng, unsigned n, uint32_t len) {
    RowData row;
    row.q.resize(32 * 68);
    row.keys.resize(size_t(n) * 68);
    row.weights.resize(32);
    row.len = len;
    const uint8_t scales[] = {0, 1, 64, 100, 127, 128, 140, 154};
    for (size_t i = 0; i < row.q.size(); ++i) row.q[i] = uint8_t(rng.u32());
    for (int h = 0; h < 32; ++h) {
        for (int b = 0; b < 4; ++b) row.q[size_t(h) * 68 + 64 + b] = scales[rng.range(sizeof(scales))];
        row.weights[h] = rng.uniform(-2.f, 2.f);
    }
    for (size_t i = 0; i < row.keys.size(); ++i) row.keys[i] = uint8_t(rng.u32());
    for (size_t k = 0; k < n; ++k)
        for (int b = 0; b < 4; ++b)
            row.keys[k * 68 + 64 + b] = scales[rng.range(sizeof(scales))];
    return row;
}

std::vector<float> row_logits(const RowData &row, unsigned n, bool folded) {
    DecodedQuery dq{};
    for (int h = 0; h < 32; ++h) {
        decode_block(row.q.data() + size_t(h) * 68, dq.d[h], dq.s[h]);
        dq.w[h] = row.weights[h];
    }
    std::vector<float> logits(n, -INFINITY);
    const unsigned eff = std::min<unsigned>(row.len, n);
    for (unsigned pos = 0; pos < eff; ++pos) {
        const ScoreOut so = score_pair(dq, row.keys.data() + size_t(pos) * 68);
        CHECK(same_score(so) && !so.bad_legacy && !so.bad_folded);
        logits[pos] = folded ? so.folded : so.legacy;
    }
    return logits;
}

void test_distributed_scoring_end_to_end() {
    Rng rng(0xe2e3u);
    struct Config {
        unsigned rows, n;
        bool candidates;
    };
    const std::vector<Config> cfgs = {
        {3, 256, false},   // owners 1,1,1 -> index_iu8
        {8, 512, false},   // owners 3,3,2 -> index_tile<4>
        {25, 256, false},  // owners 9,8,8 -> index_tile16_v2 + index_tile<8>
        {8, 1024, true},   // layer 20: dense + maxima + combined token/block selection
    };
    for (const Config &cfg : cfgs) {
        std::vector<RowData> rows(cfg.rows);
        std::vector<uint32_t> lengths(cfg.rows);
        for (unsigned r = 0; r < cfg.rows; ++r) {
            const uint32_t kind = rng.range(4);
            uint32_t len = kind == 0 ? 1u : kind == 1 ? uint32_t(rng.range(std::min(cfg.n, 512u)) + 1)
                              : kind == 2 ? std::min(cfg.n, 512u)
                                          : uint32_t(rng.range(cfg.n) + 1);
            if (len > cfg.n) len = cfg.n;
            lengths[r] = len;
            rows[r] = make_row(rng, cfg.n, len);
        }
        // Owner slices and their m-dependent scoring/selection variants.
        std::vector<SelResult> owner_sel(cfg.rows);
        for (uint32_t rank = 0; rank < 3; ++rank) {
            const uint32_t lo = boundary(cfg.rows, rank);
            const uint32_t hi = boundary(cfg.rows, rank + 1u);
            const uint32_t m = hi - lo;
            const bool folded = m > 8; // query_tile -> Rows=16 for m>=9
            for (uint32_t r = lo; r < hi; ++r) {
                const auto logits = row_logits(rows[r], cfg.n, folded);
                SelResult sel;
                dense_select(cfg.n, rows[r].len, logits, m, sel);
                owner_sel[r] = std::move(sel);
            }
        }
        // Replicated reference: full batch m and legacy arithmetic order.
        std::vector<SelResult> ref_sel(cfg.rows);
        for (unsigned r = 0; r < cfg.rows; ++r) {
            const auto logits = row_logits(rows[r], cfg.n, false);
            SelResult sel;
            dense_select(cfg.n, rows[r].len, logits, cfg.rows, sel);
            ref_sel[r] = std::move(sel);
        }
        for (unsigned r = 0; r < cfg.rows; ++r) {
            CHECK(eq_vec(owner_sel[r].tokens, ref_sel[r].tokens));
            if (cfg.candidates) CHECK(eq_vec(owner_sel[r].blocks, ref_sel[r].blocks));
        }

        // Gather across all chunks; each rank reconstructs every row.
        const uint32_t n_chunks = chunk_count(cfg.rows, cfg.candidates);
        for (uint32_t c = 0; c < n_chunks; ++c) {
            ChunkPlan cp{};
            CHECK(build_chunk_plan(cfg.rows, cfg.candidates, c, kDefaultWireCapBytes, cp));
            std::vector<uint8_t> wire(cp.total_bytes, 0);
            for (uint32_t rank = 0; rank < 3; ++rank) {
                const uint32_t cnt = cp.row_count[rank];
                auto *dst = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[rank]);
                if (!cnt) {
                    CHECK(pack_frame(cfg.candidates, 0, 0, nullptr, nullptr, dst, 1));
                    continue;
                }
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t r = cp.row_lo[rank] + i;
                    CHECK(pack_frame(cfg.candidates, 0, 1, owner_sel[r].tokens.data(),
                                     cfg.candidates ? owner_sel[r].blocks.data() : nullptr,
                                     dst + size_t(i) * stride_words(cfg.candidates),
                                     stride_words(cfg.candidates)));
                }
            }
            for (uint32_t rank = 0; rank < 3; ++rank) {
                std::vector<uint32_t> tok[2], blk[2];
                PeerOut peers[2]{};
                unsigned pi = 0;
                for (uint32_t r = 0; r < 3; ++r) {
                    if (r == rank) continue;
                    tok[pi].assign(size_t(cp.row_count[r]) * kTopTokens, kPad);
                    blk[pi].assign(cfg.candidates ? size_t(cp.row_count[r]) * kTopBlocks : 0, kPad);
                    peers[pi].tokens = tok[pi].data();
                    peers[pi].blocks = cfg.candidates ? blk[pi].data() : nullptr;
                    ++pi;
                }
                const uint32_t gstat = validate_chunk_frames(cfg.candidates, rank, lengths.data(),
                                                             cp, wire.data(), kDefaultWireCapBytes,
                                                             peers);
                CHECK(gstat == 0u);
                for (unsigned p = 0; p < 2; ++p) {
                    for (uint32_t i = 0; i < peers[p].row_count; ++i) {
                        const uint32_t r = peers[p].row_lo + i;
                        CHECK(std::memcmp(peers[p].tokens + size_t(i) * kTopTokens,
                                          ref_sel[r].tokens.data(),
                                          kTopTokens * sizeof(uint32_t)) == 0);
                        if (cfg.candidates)
                            CHECK(std::memcmp(peers[p].blocks + size_t(i) * kTopBlocks,
                                              ref_sel[r].blocks.data(),
                                              kTopBlocks * sizeof(uint32_t)) == 0);
                    }
                }
            }
        }
    }
}

} // namespace

int main() {
    test_partition_and_chunks();
    test_error_and_page_contract();
    test_frames_and_roundtrip();
    test_scoring_parity();
    test_selection_equivalence();
    test_distributed_scoring_end_to_end();
    std::printf("test_dist_index: all checks passed (%d checks)\n", g_checks);
    return 0;
}
