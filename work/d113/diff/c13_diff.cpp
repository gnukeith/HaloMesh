// C13 independent source-bound differential + property harness (CPU only).
// Includes the pinned candidate/mutant headers via -I; links candidate/mutant schedule.cpp
// and base_dist_tu.cpp (base header wrapper).
#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "fabric_preflight.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace hmrt;

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);        \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

namespace base_bridge {
extern "C" bool base_pack_frame(bool, uint32_t, uint32_t, const uint32_t *, const uint32_t *,
                                uint32_t *, size_t);
extern "C" uint32_t base_validate_chunk_frames(
    bool, uint32_t, const uint32_t *, const uint32_t *, const uint32_t *, const uint32_t *,
    const size_t *, const size_t *, const uint8_t *, size_t, uint32_t *, uint32_t *, uint32_t *,
    uint32_t *const *, uint32_t *const *);
}

// ---------------------------------------------------------------- fabric
static constexpr uint32_t kOldRev7 = 7u << 16;
static uint32_t old_mode(unsigned flags) { return kOldRev7 | (flags & 0xFu); }
static bool old_peer_ok(const uint32_t words[2], uint32_t expected_mode) {
    return words[0] == 0x484D5244u && words[1] == expected_mode;
}
static void record_bytes(uint32_t w0, uint32_t w1, uint8_t out[8]) {
    std::memcpy(out, &w0, 4);
    std::memcpy(out + 4, &w1, 4);
}

static void test_fabric() {
    using namespace hmrt::fabric_preflight;
    CHECK(kCmdReady == 0x484D5244u);
    CHECK(kModeBytes == 8u && sizeof(Record) == 8u);
    CHECK(kStage3Revision == 7u && kStage3Shift == 16u);
    CHECK(kCapabilityDeadBlockElision == (1u << 4));
    const uint32_t allowed = 0xFu | kCapabilityDeadBlockElision | (7u << 16);

    for (unsigned flags = 0; flags < 16u; ++flags) {
        const uint32_t m = mode(flags & 1u, flags & 2u, flags & 4u, flags & 8u);
        CHECK((m & 0xFu) == flags);
        CHECK((m & kCapabilityDeadBlockElision) != 0u);
        CHECK(((m >> kStage3Shift) & 7u) == kStage3Revision);
        CHECK(m == (old_mode(flags) | kCapabilityDeadBlockElision));
        CHECK((m & ~allowed) == 0u);

        const auto rec = make_record(m);
        CHECK(rec.words[0] == kCmdReady && rec.words[1] == m);
        uint8_t b[8], b_old[8];
        record_bytes(rec.words[0], rec.words[1], b);
        const auto old_rec = make_record(old_mode(flags));
        record_bytes(old_rec.words[0], old_rec.words[1], b_old);

        // New/new and old/old accept; old/new rejected by both sides at barrier 0.
        CHECK(peers_match(b, b, 8u, m));
        CHECK(old_peer_ok(old_rec.words, old_mode(flags)));
        CHECK(!peers_match(b_old, b_old, 8u, m));
        CHECK(!old_peer_ok(rec.words, old_mode(flags)));

        // 3-rank simulation: order of links should not matter.
        for (unsigned mixed = 0; mixed < 8u; ++mixed) {
            uint32_t modes[3] = {m, m, m};
            bool old[3] = {false, false, false};
            for (unsigned r = 0; r < 3; ++r)
                if (mixed & (1u << r)) {
                    old[r] = true;
                    modes[r] = old_mode(flags);
                }
            bool any_old = old[0] || old[1] || old[2];
            bool any_new = !old[0] || !old[1] || !old[2];
            for (unsigned me = 0; me < 3; ++me) {
                uint8_t p0[8], p1[8];
                auto rec_for = [&](unsigned r) { return make_record(modes[r]); };
                auto r0 = rec_for((me + 1) % 3);
                auto r1 = rec_for((me + 2) % 3);
                record_bytes(r0.words[0], r0.words[1], p0);
                record_bytes(r1.words[0], r1.words[1], p1);
                bool ok;
                if (!old[me]) ok = peers_match(p0, p1, 8u, modes[me]);
                else {
                    uint32_t w0[2], w1[2];
                    std::memcpy(w0, p0, 8);
                    std::memcpy(w1, p1, 8);
                    ok = old_peer_ok(w0, modes[me]) && old_peer_ok(w1, modes[me]);
                }
                if (any_old && any_new) CHECK(!ok); // mixed cluster fails every rank at barrier 0
                else CHECK(ok);
            }
        }
    }

    // Record shape, null, swapped, wrong command/mode, reserved/moved/rev-mutated peers.
    const uint32_t m = mode(true, false, true, false);
    uint8_t b[8];
    {
        auto r = make_record(m);
        record_bytes(r.words[0], r.words[1], b);
    }
    CHECK(peers_match(b, b, 8u, m));
    for (size_t len : {size_t(0), size_t(1), size_t(4), size_t(7), size_t(9), size_t(12),
                       size_t(96)}) {
        CHECK(!peer_matches(b, len, m));
        CHECK(!peers_match(b, b, len, m));
    }
    CHECK(!peer_matches(nullptr, 8u, m));
    CHECK(!peers_match(nullptr, b, 8u, m));
    CHECK(!peers_match(b, nullptr, 8u, m));

    auto mutate_pair = [&](uint32_t w0, uint32_t w1, bool expect) {
        uint8_t x[8];
        record_bytes(w0, w1, x);
        CHECK(peer_matches(x, 8u, m) == expect);
        CHECK(peers_match(x, b, 8u, m) == expect);
        CHECK(peers_match(b, x, 8u, m) == expect);
    };
    mutate_pair(kCmdReady ^ 1u, m, false);
    mutate_pair(m, kCmdReady, false); // swapped words
    mutate_pair(kCmdReady, m ^ 1u, false);
    mutate_pair(kCmdReady, m ^ kCapabilityDeadBlockElision, false);
    mutate_pair(kCmdReady, (m & ~kCapabilityDeadBlockElision) | (1u << 5), false); // moved cap
    mutate_pair(kCmdReady, m | (1u << 5), false); // stray reserved bit must fail equality
    mutate_pair(kCmdReady, m | (1u << 15), false);
    mutate_pair(kCmdReady, m ^ (1u << kStage3Shift), false); // rev 6
    mutate_pair(kCmdReady, m | (1u << 19), false);
    mutate_pair(kCmdReady, old_mode(0x5u), false);

    // Both peers are always checked (first good, second bad either side).
    for (uint32_t bad_w1 : {m ^ 1u, old_mode(0x5u), m | (1u << 5)}) {
        auto good = make_record(m);
        uint8_t g[8], x[8];
        record_bytes(good.words[0], good.words[1], g);
        record_bytes(kCmdReady, bad_w1, x);
        CHECK(!peers_match(g, x, 8u, m));
        CHECK(!peers_match(x, g, 8u, m));
    }

    // Barrier order: first failure at barrier 0 means readiness barrier (5-word) never runs.
    for (unsigned cluster = 0; cluster < 8u; ++cluster) {
        bool old[3] = {bool(cluster & 1u), bool(cluster & 2u), bool(cluster & 4u)};
        int stage[3] = {0, 0, 0};
        for (unsigned me = 0; me < 3; ++me) {
            bool any_old = old[0] || old[1] || old[2];
            bool any_new = !old[0] || !old[1] || !old[2];
            if (any_old && any_new) {
                // preflight compare fails on this rank
                CHECK(stage[me] == 0);
            } else {
                stage[me] = 1; // readiness barrier (unchanged 5-word protocol)
                const uint32_t qps = 2u, sig = 0x12345678u, cols = (1u << 8) - 1u;
                uint32_t hdr[5] = {kCmdReady, qps, sig, cols, cols};
                const auto rr = make_record(old[me] ? old_mode(0u) : mode(false, false, false, false));
                (void)rr;
                CHECK(hdr[0] == 0x484D5244u && hdr[3] == hdr[4]);
            }
        }
    }
}

// ---------------------------------------------------------------- dist index
static void fill_tokens(uint32_t *out, uint32_t len) {
    for (uint32_t j = 0; j < hmrt::dist_idx::kTopTokens; ++j)
        out[j] = j < len ? j : hmrt::dist_idx::kPad;
}
static void fill_blocks(uint32_t *out, uint32_t len) {
    using namespace hmrt::dist_idx;
    for (uint32_t j = 0; j < kTopBlocks; ++j) out[j] = kPad;
    const uint32_t nb = (len + 7u) / 8u;
    if (!len) return;
    if (nb <= kTopBlocks) {
        for (uint32_t j = 0; j < nb; ++j) out[j] = j;
    } else {
        for (uint32_t j = 0; j + 1u < kTopBlocks; ++j) out[j] = j;
        out[kTopBlocks - 1u] = nb - 1u;
    }
}

struct SimRows {
    uint32_t rows;
    std::vector<uint32_t> tok, blk, len;
    void init(uint32_t n) {
        rows = n;
        tok.assign(size_t(n) * dist_idx::kTopTokens, dist_idx::kPad);
        blk.assign(size_t(n) * dist_idx::kTopBlocks, dist_idx::kPad);
        len.resize(n);
        const uint32_t lens[] = {0u, 1u, 2u, 7u, 8u, 9u, 16u, 17u, 63u, 64u, 65u,
                                 511u, 512u, 513u, 4096u, 4097u, 16384u, 16392u,
                                 20000u, 1048576u};
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t l = lens[r % (sizeof(lens) / sizeof(lens[0]))];
            len[r] = l;
            fill_tokens(&tok[size_t(r) * dist_idx::kTopTokens], l);
            fill_blocks(&blk[size_t(r) * dist_idx::kTopBlocks], l);
        }
    }
};

static void test_dist_chunk_frame(const SimRows &src, uint32_t base_row, uint32_t count,
                                  bool wire_blocks) {
    using namespace dist_idx;
    const uint32_t n_chunks = chunk_count(count, wire_blocks, kGatherBytes);
    CHECK(n_chunks >= 1u);
    std::vector<uint8_t> wire(kGatherBytes), ref(kGatherBytes);
    std::vector<uint32_t> lens(count);
    for (uint32_t i = 0; i < count; ++i) lens[i] = src.len[base_row + i];
    std::vector<uint32_t> slot_c(size_t(2) * kPeerSlotWords), slot_b(size_t(2) * kPeerSlotWords);
    for (uint32_t c = 0; c < n_chunks; ++c) {
        ChunkPlan cp{};
        CHECK(build_chunk_plan(count, wire_blocks, c, kGatherBytes, cp));
        CHECK(cp.total_bytes <= kGatherBytes);
        size_t cursor = 0;
        for (unsigned r = 0; r < 3; ++r) {
            CHECK(cp.byte_offsets[r] == cursor);
            CHECK((cp.byte_offsets[r] % 4u) == 0u);
            CHECK((cp.byte_lengths[r] % 4u) == 0u);
            const size_t expected =
                cp.row_count[r] ? size_t(cp.row_count[r]) * stride_bytes(wire_blocks) : 4u;
            CHECK(cp.byte_lengths[r] == expected);
            CHECK(cp.byte_offsets[r] + cp.byte_lengths[r] <= kGatherBytes);
            CHECK(cp.row_hi[r] - cp.row_lo[r] == cp.row_count[r]);
            CHECK(cp.row_lo[r] <= cp.row_hi[r]);
            CHECK(cp.row_lo[r] >= boundary(count, r) && cp.row_hi[r] <= boundary(count, r + 1u));
            CHECK(cp.row_count[r] <= per_rank_cap(wire_blocks));
            cursor += cp.byte_lengths[r];
        }
        CHECK(cp.total_bytes == cursor);

        std::memset(wire.data(), 0xA5, kGatherBytes);
        std::memset(ref.data(), 0xA5, kGatherBytes);
        for (unsigned r = 0; r < 3; ++r) {
            const uint32_t rows = cp.row_count[r];
            const uint32_t row0 = base_row + cp.row_lo[r];
            auto *cf = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[r]);
            auto *bf = reinterpret_cast<uint32_t *>(ref.data() + cp.byte_offsets[r]);
            const uint32_t sw = uint32_t(stride_words(wire_blocks));
            if (rows) {
                auto *ct = cf + 1;
                for (uint32_t i = 0; i < rows; ++i)
                    std::memcpy(ct + size_t(i) * sw,
                                &src.tok[size_t(row0 + i) * kTopTokens],
                                kTopTokens * sizeof(uint32_t));
                if (wire_blocks) {
                    auto *cb = cf + 1 + kTopTokens;
                    for (uint32_t i = 0; i < rows; ++i)
                        std::memcpy(cb + size_t(i) * sw,
                                    &src.blk[size_t(row0 + i) * kTopBlocks],
                                    kTopBlocks * sizeof(uint32_t));
                }
            }
            CHECK(stamp_frame_status(wire_blocks, rows, cf, cp.byte_lengths[r] / 4u));
            CHECK(base_bridge::base_pack_frame(
                wire_blocks, 0u, rows, &src.tok[size_t(row0) * kTopTokens],
                wire_blocks ? &src.blk[size_t(row0) * kTopBlocks] : nullptr, bf,
                cp.byte_lengths[r] / 4u));
            CHECK(std::memcmp(wire.data() + cp.byte_offsets[r],
                              ref.data() + cp.byte_offsets[r], cp.byte_lengths[r]) == 0);
        }
        // Nonzero status path: full pad frame equals base pack(status).
        for (uint32_t status : {kStatusProtocol, kStatusNonfinite | kStatusBadPage}) {
            ChunkPlan p1{};
            CHECK(build_chunk_plan(count, wire_blocks, c, kGatherBytes, p1));
            // local rank 1 may be empty; check all slices via pack on rank 0/1/2
            for (unsigned r = 0; r < 3; ++r) {
                auto *dst = reinterpret_cast<uint32_t *>(wire.data() + p1.byte_offsets[r]);
                CHECK(pack_frame(wire_blocks, status, p1.row_count[r], nullptr, nullptr, dst,
                                 p1.byte_lengths[r] / 4u));
                auto *dstb = reinterpret_cast<uint32_t *>(ref.data() + p1.byte_offsets[r]);
                CHECK(base_bridge::base_pack_frame(wire_blocks, status, p1.row_count[r], nullptr,
                                                   nullptr, dstb, p1.byte_lengths[r] / 4u));
                CHECK(std::memcmp(dst, dstb, p1.byte_lengths[r]) == 0);
            }
        }
        // Rebuild valid wire and validate through both versions.
        for (unsigned r = 0; r < 3; ++r) {
            const uint32_t rows = cp.row_count[r];
            const uint32_t row0 = base_row + cp.row_lo[r];
            auto *cf = reinterpret_cast<uint32_t *>(wire.data() + cp.byte_offsets[r]);
            const uint32_t sw = uint32_t(stride_words(wire_blocks));
            if (rows) {
                for (uint32_t i = 0; i < rows; ++i)
                    std::memcpy(cf + 1 + size_t(i) * sw,
                                &src.tok[size_t(row0 + i) * kTopTokens],
                                kTopTokens * sizeof(uint32_t));
                if (wire_blocks)
                    for (uint32_t i = 0; i < rows; ++i)
                        std::memcpy(cf + 1 + kTopTokens + size_t(i) * sw,
                                    &src.blk[size_t(row0 + i) * kTopBlocks],
                                    kTopBlocks * sizeof(uint32_t));
            }
            CHECK(stamp_frame_status(wire_blocks, rows, cf, cp.byte_lengths[r] / 4u));
        }
        for (uint32_t me = 0; me < 3; ++me) {
            std::fill(slot_c.begin(), slot_c.end(), 0u);
            std::fill(slot_b.begin(), slot_b.end(), 0u);
            PeerOut pc[2]{};
            uint32_t *pt[2], *pb[2], *bt[2], *bb[2];
            for (unsigned p = 0; p < 2; ++p) {
                pt[p] = slot_c.data() + size_t(p) * kPeerSlotWords;
                pb[p] = wire_blocks ? pt[p] + size_t(per_rank_cap(true)) * kIndexTopK : nullptr;
                bt[p] = slot_b.data() + size_t(p) * kPeerSlotWords;
                bb[p] = wire_blocks ? bt[p] + size_t(per_rank_cap(true)) * kIndexTopK : nullptr;
                pc[p].tokens = pt[p];
                pc[p].blocks = pb[p];
            }
            const uint32_t gs = validate_chunk_frames(wire_blocks, me, lens.data(), cp, wire.data(),
                                                     kGatherBytes, pc);
            uint32_t br[2]{}, blo[2]{}, bcnt[2]{};
            const uint32_t bs = base_bridge::base_validate_chunk_frames(
                wire_blocks, me, lens.data(), cp.row_lo, cp.row_hi, cp.row_count, cp.byte_offsets,
                cp.byte_lengths, wire.data(), kGatherBytes, br, blo, bcnt, bt, bb);
            CHECK(gs == 0u && bs == 0u);
            for (unsigned p = 0; p < 2; ++p) {
                CHECK(pc[p].rank == br[p] && pc[p].row_lo == blo[p] &&
                      pc[p].row_count == bcnt[p]);
                if (pc[p].row_count) {
                    CHECK(std::memcmp(pt[p], bt[p],
                                      size_t(pc[p].row_count) * kTopTokens * 4u) == 0);
                    if (wire_blocks)
                        CHECK(std::memcmp(pb[p], bb[p],
                                          size_t(pc[p].row_count) * kTopBlocks * 4u) == 0);
                }
            }
            // Corrupt one token/status/block and require identical rejection from both versions.
            const unsigned victim = unsigned((me + 1u) % 3u);
            if (cp.row_count[victim]) {
                const size_t off = cp.byte_offsets[victim];
                const uint32_t sw = uint32_t(stride_words(wire_blocks));
                auto corrupted = wire;
                auto *fr = reinterpret_cast<uint32_t *>(corrupted.data() + off);
                for (uint32_t variant = 0; variant < (wire_blocks ? 3u : 2u); ++variant) {
                    auto tmp = wire;
                    auto *f = reinterpret_cast<uint32_t *>(tmp.data() + off);
                    if (variant == 0) f[0] = kStatusProtocol;
                    if (variant == 1) f[1] = lens[cp.row_lo[victim]] ? kPad : 0u; // token order/pad invalid
                    if (variant == 2) f[1 + kTopTokens + size_t(sw) * 0] = kTopBlocks + 1u;
                    std::fill(slot_c.begin(), slot_c.end(), 0u);
                    std::fill(slot_b.begin(), slot_b.end(), 0u);
                    PeerOut pcc[2]{};
                    for (unsigned p = 0; p < 2; ++p) {
                        pcc[p].tokens = slot_c.data() + size_t(p) * kPeerSlotWords;
                        pcc[p].blocks = wire_blocks
                            ? pcc[p].tokens + size_t(per_rank_cap(true)) * kIndexTopK : nullptr;
                    }
                    const uint32_t g1 = validate_chunk_frames(wire_blocks, me, lens.data(), cp,
                                                              tmp.data(), kGatherBytes, pcc);
                    const uint32_t b1 = base_bridge::base_validate_chunk_frames(
                        wire_blocks, me, lens.data(), cp.row_lo, cp.row_hi, cp.row_count,
                        cp.byte_offsets, cp.byte_lengths, tmp.data(), kGatherBytes, br, blo, bcnt,
                        bt, bb);
                    CHECK(g1 == b1 && g1 != 0u);
                }
                (void)fr;
            }
        }
    }
    (void)wire_blocks;
}

static void test_dead_slice() {
    using namespace dist_idx;
    static_assert(kBlockStageRows == 426u);
    const uint32_t max_rows = per_rank_cap(false); // 1703
    std::vector<uint32_t> blocks(size_t(max_rows) * kTopBlocks, kPad);
    std::vector<uint32_t> lens(max_rows + 16);
    std::vector<uint32_t> lengths(max_rows, 0u);
    const uint32_t lenset[] = {0u, 1u, 7u, 8u, 9u, 65u, 512u, 513u, 4097u, 16384u, 16392u,
                               20000u};
    for (uint32_t r = 0; r < max_rows; ++r) {
        const uint32_t l = lenset[r % (sizeof(lenset) / sizeof(lenset[0]))];
        lengths[r] = l;
        fill_blocks(&blocks[size_t(r) * kTopBlocks], l);
    }
    auto sliced = [&](uint32_t rows, uint32_t corrupt_row, uint32_t kind, uint32_t &passes) {
        uint32_t status = 0;
        passes = 0;
        std::vector<uint32_t> stage(size_t(2) * kPeerSlotWords + 16u, 0xDEADBEEFu);
        const size_t stage_off = kPeerSlotWords;
        CHECK(stage.size() >= stage_off + size_t(kBlockStageRows) * kTopBlocks);
        for (uint32_t done = 0; done < rows && !status;) {
            const uint32_t m = std::min(kBlockStageRows, rows - done);
            CHECK(size_t(m) * kTopBlocks <= kPeerSlotWords);
            std::memcpy(stage.data() + stage_off, &blocks[size_t(done) * kTopBlocks],
                        size_t(m) * kTopBlocks * sizeof(uint32_t));
            ++passes;
            if (kind && corrupt_row >= done && corrupt_row < done + m) {
                const size_t rel = std::min<size_t>(corrupt_row - done, size_t(m - 1u));
                auto *row = stage.data() + stage_off + rel * kTopBlocks;
                const uint32_t nb = (lengths[corrupt_row] + 7u) / 8u;
                if (kind == 1) row[0] = kTopBlocks;          // out of range/order at block 0
                if (kind == 2) {                             // equal duplicate or out of range
                    if (nb >= 2u) { row[1] = row[0]; } else { row[0] = 1u; }
                }
                if (kind == 3) row[kTopBlocks - 1] = nb > kTopBlocks ? nb - 2u : nb + 1u; // pin-only when nb>2048
                if (kind == 4) row[kTopBlocks - 1] = nb >= kTopBlocks ? kPad : 0u; // pad/pin broken
            }
            for (uint32_t i = 0; i < m && !status; ++i)
                if (!validate_block_list(stage.data() + stage_off + size_t(i) * kTopBlocks,
                                         lengths[done + i]))
                    status |= kStatusProtocol;
            done += m;
        }
        for (size_t g = 0; g < stage_off; ++g)
            CHECK(stage[g] == 0xDEADBEEFu);
        for (size_t g = stage_off + size_t(kBlockStageRows) * kTopBlocks; g < stage.size(); ++g)
            CHECK(stage[g] == 0xDEADBEEFu);
        return status;
    };
    auto full = [&](uint32_t rows, uint32_t corrupt_row, uint32_t kind) {
        uint32_t status = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            std::array<uint32_t, kTopBlocks> row{};
            std::memcpy(row.data(), &blocks[size_t(r) * kTopBlocks], kTopBlocks * 4u);
            if (kind && r == corrupt_row) {
                const uint32_t nb = (lengths[r] + 7u) / 8u;
                if (kind == 1) row[0] = kTopBlocks;
                if (kind == 2) { if (nb >= 2u) { row[1] = row[0]; } else { row[0] = 1u; } }
                if (kind == 3) row[kTopBlocks - 1] = nb > kTopBlocks ? nb - 2u : nb + 1u;
                if (kind == 4) row[kTopBlocks - 1] = nb >= kTopBlocks ? kPad : 0u;
            }
            if (!validate_block_list(row.data(), lengths[r])) status |= kStatusProtocol;
        }
        return status;
    };
    for (uint32_t rows : {0u, 1u, 425u, 426u, 427u, 851u, 852u, 853u, 1365u, 1703u}) {
        uint32_t passes = 0;
        CHECK(sliced(rows, 0, 0, passes) == 0u && full(rows, 0, 0) == 0u);
        const uint32_t expected_passes = (rows + kBlockStageRows - 1u) / kBlockStageRows;
        CHECK(passes == expected_passes);
        for (uint32_t cr : {0u, kBlockStageRows - 1u, kBlockStageRows, kBlockStageRows + 1u,
                            rows ? rows - 1u : 0u}) {
            if (cr >= rows) continue;
            for (uint32_t kind = 1; kind <= 4; ++kind) {
                uint32_t p = 0;
                const uint32_t s1 = sliced(rows, cr, kind, p);
                const uint32_t s2 = full(rows, cr, kind);
                CHECK(s1 == kStatusProtocol && s2 == kStatusProtocol);
                // early stop: no slice copied after the failing slice
                CHECK(p <= (cr / kBlockStageRows) + 1u);
            }
        }
    }
    // wire_blocks=false contract: 4096 rows -> 1 chunk, 8192 -> 2; full -> 5 / 9.
    CHECK(chunk_count(4096u, false) == 1u && chunk_count(8192u, false) == 2u);
    CHECK(chunk_count(4096u, true) == 5u && chunk_count(8192u, true) == 9u);
}

static void test_dist_all() {
    SimRows src;
    src.init(8192u);
    const uint32_t counts[] = {1u, 2u, 3u, 4u, 5u, 341u, 342u, 426u, 427u, 852u,
                               853u, 1024u, 1365u, 1366u, 1703u, 1704u, 2048u,
                               2731u, 4096u, 5109u, 5110u, 8192u};
    for (uint32_t count : counts)
        for (bool wb : {false, true})
            test_dist_chunk_frame(src, 0, count, wb);
    // nonzero base_row coordinate check (duplicate rows are fine for wire math)
    test_dist_chunk_frame(src, 137u, 2048u, false);
    test_dist_chunk_frame(src, 137u, 2048u, true);
    test_dead_slice();
}

// ---------------------------------------------------------------- yoco
struct YocoCase {
    std::string name;
    unsigned start, rows, total, prefix;
    PrefixCuts cuts{};
    std::vector<unsigned> emits; // row offsets with flags 2
    bool enable = true;
    bool expect_active = true;
    int bad = 0; // 1 spec_verify, 2 n_image_rows, 3 two slots, 4 kind0, 5 kind2, 6 total0,
                 // 7 late_flags0, 8 row kind1, 9 row kind4, 10 emit overflow
};

static void run_yoco_case(const YocoCase &tc) {
    StepPlan p;
    p.slots.resize(tc.bad == 3 ? 2 : 1);
    auto &s = p.slots[0];
    s.kind = tc.bad == 4 ? 0 : tc.bad == 5 ? 2 : 1;
    s.late_flags = tc.bad == 7 ? 0 : 1;
    s.total_prompt_tokens = tc.bad == 6 ? 0 : tc.total;
    if (tc.bad == 1) p.spec_verify = 1;
    if (tc.bad == 2) p.n_image_rows = 1;
    p.rows.resize(tc.rows);
    std::vector<uint8_t> emit(tc.rows, 0u);
    for (unsigned e : tc.emits) if (e < tc.rows) emit[e] = 1u;
    for (unsigned i = 0; i < tc.rows; ++i) {
        auto &r = p.rows[i];
        r.seq_id = 5;
        r.abs_pos = tc.start + i;
        r.token_id = 23;
        r.kind = tc.bad == 8 ? (i == 0 ? 1u : 0u) : tc.bad == 9 ? (i + 1 == tc.rows ? 4u : 0u) : 0u;
        r.slot_index = 0;
        r.image_embed_row = UINT32_MAX;
        r.flags = emit[i] ? 2u : 1u;
        if (tc.bad == 10 && i < 10) r.flags = 2u;
    }
    YocoPlan y(p, tc.start, tc.prefix, tc.enable, tc.cuts);
    if (y.active() != tc.expect_active)
        std::fprintf(stderr, "yoco case %s active=%d expected=%d\n", tc.name.c_str(),
                     int(y.active()), int(tc.expect_active));
    CHECK(y.active() == tc.expect_active);
    if (!y.active()) {
        CHECK(!y.late_dead(0, 0));
        CHECK(!y.late_dead(0, 1));
        CHECK(!y.late_dead(0, tc.rows));
        return;
    }
    // Independent endpoint reconstruction from constructor rules.
    std::array<unsigned, kPrefixTargets + 2> eps{};
    unsigned ne = 0;
    eps[ne++] = tc.total;
    for (auto c : tc.cuts) if (c > tc.start) eps[ne++] = c;
    if (tc.prefix > tc.start) eps[ne++] = tc.prefix;
    for (unsigned i = 0; i < tc.rows && tc.bad != 10; ++i)
        if (emit[i]) {
            CHECK(ne < eps.size());
            eps[ne++] = tc.start + i + 1;
        }
    // If emit overflow was intended (bad==10 flags rows), we set flags=2 on rows 0..8 which
    // should make ctor inactive; verify handled above.
    std::sort(eps.begin(), eps.begin() + ne);
    // Spans live set (union of all compact index sources > kCandidateLayer).
    std::vector<uint8_t> live(ne ? tc.rows : 0u, 0u);
    for (int layer : kIndexSources) {
        if (layer <= kCandidateLayer) continue;
        CHECK(layer >= kCompactIndexLayer);
        for (auto sp : y.spans(unsigned(layer), 0, tc.rows)) {
            if (sp.kv_only) continue;
            CHECK(sp.first + sp.count <= tc.rows);
            for (unsigned r = sp.first; r < sp.first + sp.count; ++r) live[r] = 1;
        }
    }
    std::vector<uint8_t> ref(tc.rows, 0u);
    for (unsigned r = 0; r < tc.rows; ++r) {
        const uint32_t pos = tc.start + r;
        bool l = false;
        for (unsigned i = 0; i < ne; ++i) {
            const unsigned b = YocoPlan::begin(unsigned(kCompactIndexLayer), eps[i]);
            if (pos + 1u > b && pos < eps[i]) l = true;
        }
        ref[r] = l ? 1u : 0u;
        CHECK(live[r] == ref[r]);
        CHECK(y.late_dead(r, 1u) == (ref[r] == 0u));
    }
    // Containment of later compact cones + exact spans for layer 24.
    {
        for (auto sp : y.spans(unsigned(kCompactIndexLayer), 0, tc.rows)) {
            if (sp.kv_only) continue;
            for (unsigned r = sp.first; r < sp.first + sp.count; ++r) CHECK(ref[r] == 1u);
        }
    }
    std::vector<unsigned> pref(tc.rows + 1u, 0u);
    for (unsigned r = 0; r < tc.rows; ++r) pref[r + 1] = pref[r] + ref[r];
    for (unsigned count : {0u, 1u, 2u, 3u, 127u, 128u, 129u, 255u, 256u, 513u, 1024u, 4096u}) {
        if (count > tc.rows) continue;
        const unsigned stride = count <= 2u || count > 256u ? 1u : std::max(1u, count / 17u);
        if (!count) {
            for (unsigned r = 0; r <= tc.rows; r += std::max(1u, tc.rows / 17u))
                CHECK(!y.late_dead(r, 0));
            continue;
        }
        for (unsigned r = 0; r + count <= tc.rows; r += stride) {
            const bool any = pref[r + count] != pref[r];
            CHECK(y.late_dead(r, count) == !any);
        }
        {
            const unsigned lo = tc.start + tc.rows, hi = lo + count;
            bool overlap = false;
            for (unsigned i = 0; i < ne; ++i) {
                const unsigned b = YocoPlan::begin(unsigned(kCompactIndexLayer), eps[i]);
                if (hi > b && lo < eps[i]) overlap = true;
            }
            CHECK(y.late_dead(tc.rows, count) == !overlap);
        }
    }
}

static void test_yoco_all() {
    static_assert(kCompactIndexLayer == 24);
    static_assert(kCandidateLayer == 20);
    static_assert(is_index_source(24) && is_index_source(28) && is_index_source(32) &&
                  is_index_source(36));
    for (int layer = 0; layer < kLayers; ++layer) {
        bool mapped = false;
        for (int s : kIndexSources) mapped = mapped || layer == s;
        CHECK(is_index_source(layer) == mapped);
    }
    // Cone containment across huge independent ends (not just the static_assert window).
    for (int layer : kIndexSources) {
        if (layer <= kCompactIndexLayer) continue;
        for (unsigned end = 0; end <= HM_CONTEXT_MAX; end += 97u) {
            unsigned e = end == 0 ? 0u : end;
            CHECK(yoco_cone_begin(unsigned(kCompactIndexLayer), e) <=
                  yoco_cone_begin(unsigned(layer), e));
        }
        for (unsigned end = HM_CONTEXT_MAX - 1000u; end <= HM_CONTEXT_MAX; ++end) {
            if (end % 13u) continue;
            CHECK(yoco_cone_begin(unsigned(kCompactIndexLayer), end) <=
                  yoco_cone_begin(unsigned(layer), end));
        }
    }
    std::vector<YocoCase> cases;
    auto add = [&](YocoCase c) { cases.push_back(std::move(c)); };
    {
        YocoCase c;
        c.name = "cold4096_emit"; c.start = 0; c.rows = 4096; c.total = 4096; c.prefix = 0;
        c.emits = {4095};
        add(c);
    }
    {
        YocoCase c;
        c.name = "cold4096_noemit"; c.start = 0; c.rows = 4096; c.total = 4096; c.prefix = 0;
        add(c);
    }
    {
        YocoCase c;
        c.name = "ring_dead_0"; c.start = 0; c.rows = 8192; c.total = 69650; c.prefix = 0;
        add(c);
    }
    {
        YocoCase c;
        c.name = "ring_dead_8192"; c.start = 8192; c.rows = 8192; c.total = 69650; c.prefix = 0;
        add(c);
    }
    {
        YocoCase c;
        c.name = "ring_live_tail"; c.start = 61440; c.rows = 8192; c.total = 69650; c.prefix = 0;
        add(c);
    }
    {
        YocoCase c;
        c.name = "prefix_cuts"; c.start = 100; c.rows = 8092; c.total = 8192; c.prefix = 4096;
        c.cuts = {1024, 2048};
        add(c);
    }
    {
        YocoCase c;
        c.name = "prefix_25k_nocuts"; c.start = 0; c.rows = 25000; c.total = 25000;
        c.prefix = 24960;
        c.cuts = {256, 512, 2048, 5888, 8192, 12032, 24832};
        add(c);
    }
    {
        YocoCase c;
        c.name = "prefix_25k_emit"; c.start = 0; c.rows = 25000; c.total = 25000;
        c.prefix = 24960;
        c.cuts = {256, 512, 2048, 5888, 8192, 12032, 24832};
        c.emits = {24999};
        add(c);
    }
    {
        YocoCase c;
        c.name = "cached_prefix"; c.start = 4096; c.rows = 4096; c.total = 8192; c.prefix = 8192;
        add(c);
    }
    {
        YocoCase c;
        c.name = "mid_cuts"; c.start = 0; c.rows = 8192; c.total = 20000; c.prefix = 0;
        c.cuts = {1000, 2000, 3000};
        add(c);
    }
    {
        YocoCase c;
        c.name = "unaligned"; c.start = 127; c.rows = 1000; c.total = 10000; c.prefix = 0;
        c.cuts = {200, 500, 900};
        add(c);
    }
    {
        YocoCase c;
        c.name = "mid_emit"; c.start = 0; c.rows = 4096; c.total = 8192; c.prefix = 0;
        c.emits = {100};
        add(c);
    }
    {
        YocoCase c;
        c.name = "chunked_step"; c.start = 16384; c.rows = 8192; c.total = 69650; c.prefix = 0;
        c.emits = {8191};
        add(c);
    }
    {
        YocoCase c;
        c.name = "exact_prefix_eq_cut"; c.start = 0; c.rows = 4096; c.total = 4096;
        c.prefix = 2048; c.cuts = {512, 1024, 1536};
        add(c);
    }
    // Adverse conditions.
    for (int bad = 1; bad <= 10; ++bad) {
        YocoCase c;
        c.name = "bad" + std::to_string(bad);
        c.start = 0; c.rows = 4096; c.total = 4096; c.prefix = 0;
        c.bad = bad;
        c.expect_active = false;
        add(c);
    }
    {
        YocoCase c;
        c.name = "disabled"; c.start = 0; c.rows = 4096; c.total = 4096; c.prefix = 0;
        c.enable = false; c.expect_active = false;
        add(c);
    }
    for (const auto &c : cases) {
        run_yoco_case(c);
        std::fprintf(stderr, "ok yoco %s rows=%u\n", c.name.c_str(), c.rows);
    }
}

int main() {
    std::fprintf(stderr, "fabric...\n");
    test_fabric();
    std::fprintf(stderr, "dist...\n");
    test_dist_all();
    std::fprintf(stderr, "yoco...\n");
    test_yoco_all();
    std::printf("c13_diff: ALL CHECKS PASSED\n");
    return 0;
}
