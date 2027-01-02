#include "dist_index.hpp"
#include "dist_index_spec.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

using namespace hmrt::dist_idx;

namespace {

static_assert(kWorldSize == 3u);
static_assert(kTopTokens == HM_TOP_TOKENS);
static_assert(kTopBlocks == HM_TOP_BLOCKS);
static_assert(kMaxContext == HM_CONTEXT_MAX);
static_assert(kHalfStrideWords == 513u);
static_assert(kLayer20StrideWords == 2561u);
static_assert(kHalfStrideWords * 4u == 2052u);
static_assert(kLayer20StrideWords * 4u == 10244u);
static_assert(kDefaultWireCapBytes == 10485760u);
static_assert(per_rank_cap(false) == 1703u);
static_assert(per_rank_cap(true) == 341u);
static_assert(kHostScratchWords == 2u * 341u * 2560u);

// Mirror of engine.cpp::fabric_readiness_signature() for mismatch verification.
uint32_t readiness_sig(bool dist_index_on) {
    uint32_t sig = 0u;
    const uint32_t opts[] = {0x504c414eu, 1u, 2u, 3u, 16u, uint32_t(dist_index_on), 512u, 2048u, 1u};
    for (uint32_t opt : opts) sig = (sig ^ opt) * 16777619u;
    return sig;
}

struct RowData {
    std::vector<uint32_t> tokens;
    std::vector<uint32_t> blocks;
};

// Independent full-sort reference matching a31::oracle (zero shortlist / key transform).
RowData full_sort_row(bool candidates, uint32_t len, uint32_t seed) {
    std::vector<float> vals(len);
    std::vector<float> peaks((len + 7u) / 8u, -INFINITY);
    for (uint32_t i = 0; i < len; ++i) {
        float v;
        if (seed % 7u == 1u) v = (i & 1u) ? -0.0f : 0.0f;
        else if (seed % 7u == 2u) v = (i % 8u == 0u) ? 1.0f : -1.0f;
        else v = float(int((i * 2654435761u ^ seed * 1013904223u) >> 21) - 1024);
        vals[i] = v;
        peaks[i / 8u] = std::max(peaks[i / 8u], v);
    }
    if (len) peaks.back() = INFINITY;
    auto rank_desc = [](const std::vector<float> &x, uint32_t k) {
        std::vector<uint32_t> ids(x.size());
        std::iota(ids.begin(), ids.end(), 0u);
        std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
            return x[a] > x[b];
        });
        ids.resize(k, kPad);
        std::sort(ids.begin(), ids.end());
        return ids;
    };
    RowData out;
    out.tokens = rank_desc(vals, kTopTokens);
    if (candidates) out.blocks = rank_desc(peaks, kTopBlocks);
    return out;
}

// Fast valid record generator for large batches (R=512..8192) and 400K/512K contexts.
RowData fast_valid_row(bool candidates, uint32_t len, uint32_t row_id) {
    RowData out;
    out.tokens.assign(kTopTokens, kPad);
    const uint32_t tk = std::min(len, kTopTokens);
    const uint32_t step = (tk && len > tk) ? (len / tk) : 1u;
    const uint32_t phase = (tk && len > tk) ? (row_id % step) : 0u;
    for (uint32_t i = 0; i < tk; ++i) {
        uint32_t id = (tk && len > tk) ? (i * step + phase) : i;
        if (id >= len) id = len - tk + i;
        out.tokens[i] = id;
    }
    if (candidates) {
        out.blocks.assign(kTopBlocks, kPad);
        const uint32_t nb = (len + 7u) / 8u;
        const uint32_t bk = std::min(nb, kTopBlocks);
        if (bk) {
            const uint32_t bstep = nb > bk ? nb / bk : 1u;
            const uint32_t bphase = nb > bk ? (row_id % bstep) : 0u;
            for (uint32_t i = 0; i + 1u < bk; ++i) {
                uint32_t b = nb > bk ? (i * bstep + bphase) : i;
                if (b >= nb - 1u) b = nb - bk + i;
                out.blocks[i] = b;
            }
            out.blocks[bk - 1u] = (len - 1u) / 8u;
        }
    }
    return out;
}

void test_crossover_and_eligibility() {
    assert(eligible(true, 3, 0, 3, 513, false, false, false));
    assert(eligible(true, 3, 1, 3, 513, false, false, false));
    assert(eligible(true, 3, 2, 3, 513, false, false, false));
    assert(!eligible(true, 3, 0, 3, 513, false, false, true)); // cold prefill requires R >= 4 (A31 MS)
    assert(eligible(true, 3, 0, 4, 513, false, false, true));
    assert(eligible(true, 3, 0, 8192, 409600, false, false, true));

    assert(!eligible(false, 3, 0, 72, 409600, false, false, false));
    assert(!eligible(true, 3, 0, 1, 409600, false, false, false));
    assert(!eligible(true, 3, 0, 2, 409600, false, false, false));
    assert(!eligible(true, 3, 0, 8193, 409600, false, false, true));
    assert(!eligible(true, 3, 0, 72, 512, false, false, false));
    assert(!eligible(true, 3, 0, 72, 409600, true, false, false));  // compact layers stay local
    assert(!eligible(true, 3, 0, 72, 409600, false, true, false));  // never inside HIP graph
    assert(!eligible(true, 3, 3, 72, 409600, false, false, false)); // invalid rank
    assert(!eligible(true, 2, 0, 72, 409600, false, false, false)); // wrong world_size
    assert(!eligible(true, 4, 0, 72, 409600, false, false, false)); // wrong world_size

    assert(readiness_sig(false) != readiness_sig(true));
}

void simulate_batch(bool candidates, const std::vector<uint32_t> &lengths, bool use_oracle) {
    const uint32_t R = uint32_t(lengths.size());
    for (uint32_t i = 0; i <= kWorldSize; ++i)
        assert(boundary(R, i) == a31::boundary(R, i));

    std::vector<uint32_t> base_tok(size_t(R) * kTopTokens, 0xdeadbeefu);
    std::vector<uint32_t> base_blk(candidates ? size_t(R) * kTopBlocks : 0u, 0xdeadbeefu);
    for (uint32_t r = 0; r < R; ++r) {
        RowData rd = use_oracle ? full_sort_row(candidates, lengths[r], r)
                                : fast_valid_row(candidates, lengths[r], r);
        std::memcpy(base_tok.data() + size_t(r) * kTopTokens, rd.tokens.data(),
                    kTopTokens * sizeof(uint32_t));
        if (candidates) {
            std::memcpy(base_blk.data() + size_t(r) * kTopBlocks, rd.blocks.data(),
                        kTopBlocks * sizeof(uint32_t));
        }
        if (use_oracle) {
            a31::Shape shape = candidates ? a31::layer20 : a31::half;
            auto list = a31::select(shape, lengths[r], 0, (lengths[r] + 7u) / 8u, [&](unsigned i) {
                if (r % 7u == 1u) return a31::Score{(i & 1u) ? -0.0f : 0.0f};
                if (r % 7u == 2u) return a31::Score{(i % 8u == 0u) ? 1.0f : -1.0f};
                return a31::Score{float(int((i * 2654435761u ^ r * 1013904223u) >> 21) - 1024)};
            });
            auto rec = a31::record(shape, std::move(list));
            assert(rec[0] == 0u);
            assert(std::equal(rec.begin() + 1, rec.begin() + 1 + kTopTokens, rd.tokens.begin()));
            if (candidates) {
                assert(std::equal(rec.begin() + 1 + kTopTokens, rec.end(), rd.blocks.begin()));
            }
        }
    }

    std::array<std::vector<uint32_t>, kWorldSize> rank_tok;
    std::array<std::vector<uint32_t>, kWorldSize> rank_blk;
    std::vector<uint32_t> eval_count(R, 0u);
    for (uint32_t rank = 0; rank < kWorldSize; ++rank) {
        rank_tok[rank].assign(size_t(R) * kTopTokens, 0xcafebabeu);
        if (candidates) rank_blk[rank].assign(size_t(R) * kTopBlocks, 0xcafebabeu);
        const uint32_t b0 = boundary(R, rank), b1 = boundary(R, rank + 1u);
        for (uint32_t r = b0; r < b1; ++r) {
            eval_count[r] += 1u;
            std::memcpy(rank_tok[rank].data() + size_t(r) * kTopTokens,
                        base_tok.data() + size_t(r) * kTopTokens, kTopTokens * sizeof(uint32_t));
            if (candidates) {
                std::memcpy(rank_blk[rank].data() + size_t(r) * kTopBlocks,
                            base_blk.data() + size_t(r) * kTopBlocks, kTopBlocks * sizeof(uint32_t));
            }
        }
    }
    for (uint32_t r = 0; r < R; ++r) assert(eval_count[r] == 1u);

    const uint32_t n_chunks = chunk_count(R, candidates, kDefaultWireCapBytes);
    assert(n_chunks >= 1u);
    std::vector<uint8_t> wire(kDefaultWireCapBytes, 0xaa);
    std::vector<uint32_t> host_scratch(kHostScratchWords, 0x55555555u);
    std::vector<uint32_t> covered(R, 0u);

    for (uint32_t c = 0; c < n_chunks; ++c) {
        ChunkPlan cp{};
        assert(build_chunk_plan(R, candidates, c, kDefaultWireCapBytes, cp));
        assert(cp.total_bytes <= kDefaultWireCapBytes);
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            assert((cp.byte_offsets[r] % 4u) == 0u);
            assert((cp.byte_lengths[r] % 4u) == 0u);
            assert(cp.byte_offsets[r] + cp.byte_lengths[r] <= kDefaultWireCapBytes);
            for (uint32_t row = cp.row_lo[r]; row < cp.row_hi[r]; ++row) covered[row] += 1u;
            const uint32_t cnt = cp.row_count[r];
            const uint32_t *t_src =
                cnt ? rank_tok[r].data() + size_t(cp.row_lo[r]) * kTopTokens : nullptr;
            const uint32_t *b_src = (cnt && candidates)
                                        ? rank_blk[r].data() + size_t(cp.row_lo[r]) * kTopBlocks
                                        : nullptr;
            auto *dst = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[r]);
            assert(pack_frame(candidates, 0u, cnt, t_src, b_src, dst,
                              cp.byte_lengths[r] / sizeof(uint32_t)));
        }
        for (uint32_t me = 0; me < kWorldSize; ++me) {
            PeerOut peers[2]{};
            for (unsigned p = 0; p < 2u; ++p) {
                uint32_t *slot = host_scratch.data() + size_t(p) * kPeerSlotWords;
                peers[p].tokens = slot;
                peers[p].blocks =
                    candidates ? slot + size_t(per_rank_cap(true)) * kTopTokens : nullptr;
            }
            const uint32_t st = validate_chunk_frames(
                candidates, me, lengths.data(), cp, wire.data(), kDefaultWireCapBytes, peers);
            assert(st == 0u);
            for (unsigned p = 0; p < 2u; ++p) {
                if (!peers[p].row_count) continue;
                std::memcpy(rank_tok[me].data() + size_t(peers[p].row_lo) * kTopTokens,
                            peers[p].tokens,
                            size_t(peers[p].row_count) * kTopTokens * sizeof(uint32_t));
                if (candidates) {
                    std::memcpy(rank_blk[me].data() + size_t(peers[p].row_lo) * kTopBlocks,
                                peers[p].blocks,
                                size_t(peers[p].row_count) * kTopBlocks * sizeof(uint32_t));
                }
            }
        }
    }
    for (uint32_t r = 0; r < R; ++r) assert(covered[r] == 1u);
    for (uint32_t me = 0; me < kWorldSize; ++me) {
        assert(std::memcmp(rank_tok[me].data(), base_tok.data(),
                           base_tok.size() * sizeof(uint32_t)) == 0);
        if (candidates) {
            assert(std::memcmp(rank_blk[me].data(), base_blk.data(),
                               base_blk.size() * sizeof(uint32_t)) == 0);
        }
    }
}

void test_error_mapping_and_pages() {
    bool fatal = false;
    assert(map_device_error(0u, fatal) == 0u && !fatal);
    assert(map_device_error(kDeviceErrNonfinite, fatal) == kStatusNonfinite && !fatal);
    assert(map_device_error(kDeviceErrInvalidArg, fatal) == kStatusBadPage && !fatal);
    assert(map_device_error(2u, fatal) == kStatusProtocol && fatal);
    assert(map_device_error(99u, fatal) == kStatusProtocol && fatal);

    std::vector<uint32_t> pages(100, 0u);
    for (uint32_t i = 0; i < 100u; ++i) pages[i] = i;
    assert(pages_valid_for_row(pages.data(), pages.size(), 100u, 0u, 2u));
    assert(pages_valid_for_row(pages.data(), pages.size(), 100u, 64u, 2u));
    assert(pages_valid_for_row(pages.data(), pages.size(), 100u, 65u, 2u));
    assert(!pages_valid_for_row(pages.data(), pages.size(), 1u, 65u, 2u));
    pages[1] = UINT32_MAX;
    assert(!pages_valid_for_row(pages.data(), pages.size(), 100u, 129u, 1u));
    assert(pages_valid_for_row(pages.data(), pages.size(), 100u, 128u, 1u));
    assert(!pages_valid_for_row(nullptr, 10u, 100u, 1u, 1u));
    assert(!pages_valid_for_row(pages.data(), 10u, 100u, 1u, 3u));
}

void test_fault_propagation(bool candidates, uint32_t R, uint32_t fault_chunk,
                            uint32_t fault_rank) {
    std::vector<uint32_t> lengths(R, 16401u);
    const uint32_t n_chunks = chunk_count(R, candidates, kDefaultWireCapBytes);
    assert(fault_chunk < n_chunks);
    ChunkPlan cp{};
    assert(build_chunk_plan(R, candidates, fault_chunk, kDefaultWireCapBytes, cp));

    std::vector<uint8_t> wire(kDefaultWireCapBytes, 0);
    auto fill_good = [&] {
        for (uint32_t r = 0; r < kWorldSize; ++r) {
            const uint32_t cnt = cp.row_count[r];
            std::vector<uint32_t> tok(size_t(cnt) * kTopTokens);
            std::vector<uint32_t> blk(candidates ? size_t(cnt) * kTopBlocks : 0u);
            for (uint32_t i = 0; i < cnt; ++i) {
                auto rd = fast_valid_row(candidates, lengths[cp.row_lo[r] + i], cp.row_lo[r] + i);
                std::memcpy(tok.data() + size_t(i) * kTopTokens, rd.tokens.data(),
                            kTopTokens * 4u);
                if (candidates) {
                    std::memcpy(blk.data() + size_t(i) * kTopBlocks, rd.blocks.data(),
                                kTopBlocks * 4u);
                }
            }
            auto *dst = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[r]);
            assert(pack_frame(candidates, 0u, cnt, cnt ? tok.data() : nullptr,
                              (cnt && candidates) ? blk.data() : nullptr, dst,
                              cp.byte_lengths[r] / 4u));
        }
    };
    std::vector<uint32_t> sentinel(kHostScratchWords, 0x77777777u);
    auto check_all_ranks = [&](uint32_t expected) {
        for (uint32_t me = 0; me < kWorldSize; ++me) {
            PeerOut peers[2]{};
            for (unsigned p = 0; p < 2u; ++p) {
                uint32_t *slot = sentinel.data() + size_t(p) * kPeerSlotWords;
                peers[p].tokens = slot;
                peers[p].blocks =
                    candidates ? slot + size_t(per_rank_cap(true)) * kTopTokens : nullptr;
            }
            const uint32_t got = validate_chunk_frames(
                candidates, me, lengths.data(), cp, wire.data(), kDefaultWireCapBytes, peers);
            assert(got == expected);
            if (expected != 0u) {
                assert(std::all_of(sentinel.begin(), sentinel.end(),
                                   [](uint32_t v) { return v == 0x77777777u; }));
            }
        }
    };

    for (uint32_t err_bit : {kStatusNonfinite, kStatusBadPage, kStatusProtocol}) {
        fill_good();
        auto *dst = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[fault_rank]);
        assert(pack_frame(candidates, err_bit, cp.row_count[fault_rank], nullptr, nullptr, dst,
                          cp.byte_lengths[fault_rank] / 4u));
        check_all_ranks(err_bit);
    }

    if (cp.row_count[0] && cp.row_count[2]) {
        fill_good();
        assert(pack_frame(candidates, kStatusNonfinite, cp.row_count[0], nullptr, nullptr,
                          reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[0]),
                          cp.byte_lengths[0] / 4u));
        assert(pack_frame(candidates, kStatusBadPage, cp.row_count[2], nullptr, nullptr,
                          reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[2]),
                          cp.byte_lengths[2] / 4u));
        check_all_ranks(kStatusNonfinite | kStatusBadPage);
    }

    if (cp.row_count[fault_rank] > 0u) {
        fill_good();
        auto *w = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[fault_rank]);
        w[2] = w[1]; // duplicate winner token ID
        check_all_ranks(kStatusProtocol);

        fill_good();
        w[1] = 16401u; // out-of-range winner token ID
        check_all_ranks(kStatusProtocol);

        fill_good();
        w[0] = 0x80000000u; // unknown status bit
        check_all_ranks(0x80000000u | kStatusProtocol);

        if (candidates) {
            fill_good();
            // Strictly ascending and in range (< n_blocks), so only the newest-block pin check catches it.
            const uint32_t last_blk = (lengths[cp.row_lo[fault_rank]] - 1u) / 8u;
            w[1u + kTopTokens + kTopBlocks - 1u] = last_blk - 1u;
            check_all_ranks(kStatusProtocol);
        }

        fill_good();
        ChunkPlan bad_len = cp;
        bad_len.byte_lengths[fault_rank] -= 4u;
        PeerOut peers[2]{};
        assert(validate_chunk_frames(candidates, 0u, lengths.data(), bad_len, wire.data(),
                                     kDefaultWireCapBytes, peers) == kStatusProtocol);

        ChunkPlan bad_off = cp;
        bad_off.byte_offsets[fault_rank] += 2u;
        assert(validate_chunk_frames(candidates, 0u, lengths.data(), bad_off, wire.data(),
                                     kDefaultWireCapBytes, peers) == kStatusProtocol);

        ChunkPlan oob = cp;
        oob.byte_offsets[fault_rank] = kDefaultWireCapBytes - 4u;
        assert(validate_chunk_frames(candidates, 0u, lengths.data(), oob, wire.data(),
                                     kDefaultWireCapBytes, peers) == kStatusProtocol);
    }

    if (R == 9u) {
        lengths.assign(R, 9u);
        fill_good();
        auto *w = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[0]);
        w[1u + 9u] = 0u; // wrong padding (must be UINT32_MAX)
        check_all_ranks(kStatusProtocol);

        lengths.assign(R, kMaxContext + 1u);
        fill_good();
        PeerOut peers[2]{};
        assert(validate_chunk_frames(candidates, 0u, lengths.data(), cp, wire.data(),
                                     kDefaultWireCapBytes, peers) == kStatusProtocol);
    }
}

void test_chunk_accounting() {
    assert(chunk_count(9u, false) == 1u);
    assert(chunk_count(72u, false) == 1u);
    assert(chunk_count(512u, false) == 1u);
    assert(chunk_count(4096u, false) == 1u);
    assert(chunk_count(8192u, false) == 2u);
    assert(chunk_count(9u, true) == 1u);
    assert(chunk_count(72u, true) == 1u);
    assert(chunk_count(512u, true) == 1u);
    assert(chunk_count(1024u, true) == 2u);
    assert(chunk_count(4096u, true) == 5u);
    assert(chunk_count(8192u, true) == 9u);
    assert(chunk_count(0u, false) == 0u);
    assert(chunk_count(8193u, false) == 0u);

    ChunkPlan cp{};
    assert(build_chunk_plan(4096u, false, 0u, kDefaultWireCapBytes, cp));
    assert(cp.total_bytes == 4096u * 2052u);
    assert(build_chunk_plan(1024u, true, 1u, kDefaultWireCapBytes, cp));
    assert(cp.row_count[0] == 1u && cp.row_count[1] == 0u && cp.row_count[2] == 0u);
    assert(cp.byte_lengths[0] == 10244u && cp.byte_lengths[1] == 4u && cp.byte_lengths[2] == 4u);
    assert(cp.total_bytes == 10252u);
}

} // namespace

int main() {
    test_crossover_and_eligibility();
    test_error_mapping_and_pages();
    test_chunk_accounting();

    const uint32_t batches[] = {1, 2, 3, 4, 8, 9, 16, 36, 64, 72, 128, 512, 1024, 4096, 8192};
    for (bool candidates : {false, true}) {
        for (uint32_t R : batches) {
            std::vector<uint32_t> lengths(R);
            const bool oracle = R <= 128u;
            for (uint32_t r = 0; r < R; ++r) {
                lengths[r] = oracle ? (16401u + r % 16u) : (409600u + (r % 17u));
            }
            simulate_batch(candidates, lengths, oracle);
        }
        simulate_batch(candidates,
                       {0, 1, 7, 8, 9, 511, 512, 513, 2047, 2048, 2049, 4097, 16385}, true);
        simulate_batch(candidates, {409600, 409600, 524288, 524288}, false);

        test_fault_propagation(candidates, 9u, 0u, 1u);
        test_fault_propagation(candidates, 1024u, candidates ? 1u : 0u, 1u);
        test_fault_propagation(candidates, 4096u, candidates ? 4u : 0u, 1u);
    }

    std::cout << "PASS a31_dist_index_host: 2 shapes x 15 batches + boundaries + faults + sig\n";
    return 0;
}
