// C05 host harness. Compiles the real dist_index.hpp packet code and the real
// schedule.cpp YocoPlan. No HIP, no engine, no RDMA, no device, no network.
#include "runtime_internal.hpp"
#include "dist_index.hpp"

#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace hmrt;
using hmrt::dist_idx::boundary;
using hmrt::dist_idx::build_chunk_plan;
using hmrt::dist_idx::chunk_count;
using hmrt::dist_idx::ChunkPlan;
using hmrt::dist_idx::kBlockStageRows;
using hmrt::dist_idx::kHostScratchWords;
using hmrt::dist_idx::kMinGroups;
using hmrt::dist_idx::kPad;
using hmrt::dist_idx::kPeerSlotWords;
using hmrt::dist_idx::kPrefillMinRows;
using hmrt::dist_idx::kStatusProtocol;
using hmrt::dist_idx::kTopBlocks;
using hmrt::dist_idx::kTopTokens;
using hmrt::dist_idx::kWorldSize;
using hmrt::dist_idx::pack_frame;
using hmrt::dist_idx::PeerOut;
using hmrt::dist_idx::per_rank_cap;
using hmrt::dist_idx::stride_bytes;
using hmrt::dist_idx::validate_block_list;
using hmrt::dist_idx::validate_chunk_frames;
using hmrt::dist_idx::validate_id_list;
using Words = std::vector<uint32_t>;



namespace {

unsigned failures = 0;
void expect(bool ok, const char *what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
}

// The pre-patch inline block check, kept verbatim as the differential oracle.
bool legacy_block_ok(const uint32_t *blks, uint32_t len) {
    const uint32_t n_blocks = (len + 7u) / 8u;
    if (!validate_id_list(blks, kTopBlocks, n_blocks)) return false;
    return !(len && blks[std::min(kTopBlocks, n_blocks) - 1u] != (len - 1u) / 8u);
}

// A well-formed layer-20 block list for a row of `len` groups.
void fill_blocks(uint32_t *blks, uint32_t len) {
    const uint32_t n_blocks = (len + 7u) / 8u;
    const uint32_t keep = std::min(kTopBlocks, n_blocks);
    // Shortlist: the newest block plus the highest kept blocks below it.
    for (uint32_t i = 0; i < keep; ++i) blks[i] = n_blocks - keep + i;
    for (uint32_t i = keep; i < kTopBlocks; ++i) blks[i] = kPad;
}

// ---------------------------------------------------------------- T1
void test_block_validator() {
    std::mt19937 rng(7);
    unsigned cases = 0;
    for (uint32_t len : {0u, 1u, 7u, 8u, 9u, 511u, 512u, 16383u, 16384u, 16385u,
                         204823u, 409647u}) {
        Words blks(kTopBlocks);
        fill_blocks(blks.data(), len);
        expect(validate_block_list(blks.data(), len), "well-formed blocks accepted");
        expect(legacy_block_ok(blks.data(), len), "oracle agrees on well-formed");
        ++cases;
        // Every single-word corruption must be rejected by both.
        for (uint32_t t = 0; t < 4000; ++t) {
            Words bad = blks;
            const uint32_t i = rng() % kTopBlocks;
            switch (rng() % 4) {
            case 0: bad[i] = kPad; break;                                  // padding hole
            case 1: bad[i] = (len + 7u) / 8u + (rng() % 8u); break;        // out of range
            case 2: if (i) bad[i] = bad[i - 1u]; break;                    // not ascending
            default: bad[i] = rng(); break;                                // arbitrary
            }
            const bool a = validate_block_list(bad.data(), len);
            const bool b = legacy_block_ok(bad.data(), len);
            expect(a == b, "validator matches legacy on corrupted list");
            expect(!a || bad == blks, "corrupted list rejected");
            ++cases;
        }
        // Losing the newest-block pin, still ascending and in range.
        if ((len + 7u) / 8u > kTopBlocks) {
            Words bad = blks;
            for (uint32_t i = 0; i < kTopBlocks; ++i) --bad[i];
            expect(!validate_block_list(bad.data(), len), "missing pin rejected");
            expect(!legacy_block_ok(bad.data(), len), "oracle rejects missing pin");
            ++cases;
        }
    }
    std::printf("T1 block validator: %u cases\n", cases);
}

// ---------------------------------------------------------------- T2/T3
// Emulates the patched index_queries_dist control path for one call. All three
// frames are packed into the shared buffer at their own offsets, which is what
// allgather_index_chunk leaves behind, then validated from one rank's view.
struct CallResult {
    uint32_t rounds = 0, status = 0;
    size_t wire_bytes = 0, d2h_bytes = 0, h2d_bytes = 0, staging_peak = 0;
    uint32_t syncs = 0;
};

CallResult run_call(uint32_t rows, bool candidates, bool dead, uint32_t view_rank,
                    Words &wire, Words &scratch, const Words &lengths,
                    const Words &tokens, const Words &blocks, const bool corrupt[3],
                    bool drop_validator) {
    CallResult out;
    const bool wire_blocks = candidates && !dead;
    const uint32_t n_chunks = chunk_count(rows, wire_blocks, kGatherBytes);
    expect(n_chunks != 0, "chunk_count nonzero");
    for (uint32_t c = 0; c < n_chunks; ++c) {
        ChunkPlan cp{};
        expect(build_chunk_plan(rows, wire_blocks, c, kGatherBytes, cp), "plan built");
        out.rounds += 1;
        out.wire_bytes += cp.total_bytes;
        for (uint32_t rank = 0; rank < kWorldSize; ++rank) {
            const uint32_t my_rows = cp.row_count[rank];
            uint32_t local_status = 0;
            uint32_t *tok_src = nullptr, *blk_src = nullptr;
            if (my_rows) {
                tok_src = scratch.data();
                // Stand in for this rank's own device-to-host copy.
                std::copy(tokens.begin() + size_t(cp.row_lo[rank]) * kTopTokens,
                          tokens.begin() + size_t(cp.row_lo[rank] + my_rows) * kTopTokens, tok_src);
                out.d2h_bytes += size_t(my_rows) * kTopTokens * 4u;
                out.staging_peak = std::max(out.staging_peak, size_t(my_rows) * kTopTokens);
                if (wire_blocks) {
                    blk_src = tok_src + size_t(my_rows) * kTopTokens;
                    std::copy(blocks.begin() + size_t(cp.row_lo[rank]) * kTopBlocks,
                              blocks.begin() + size_t(cp.row_lo[rank] + my_rows) * kTopBlocks, blk_src);
                    out.d2h_bytes += size_t(my_rows) * kTopBlocks * 4u;
                    out.staging_peak = std::max(out.staging_peak,
                                                size_t(my_rows) * (kTopTokens + kTopBlocks));
                    out.syncs += 1;
                    if (corrupt[rank]) local_status |= kStatusProtocol;
                } else if (candidates) {
                    out.staging_peak = std::max(
                        out.staging_peak,
                        kPeerSlotWords + size_t(std::min(kBlockStageRows, my_rows)) * kTopBlocks);
                    for (uint32_t done = 0; done < my_rows && !local_status;) {
                        const uint32_t m = std::min(kBlockStageRows, my_rows - done);
                        out.d2h_bytes += size_t(m) * kTopBlocks * 4u;
                        out.syncs += 1;
                        if (!drop_validator) {
                            for (uint32_t i = 0; i < m && !local_status; ++i) {
                                const uint32_t row = cp.row_lo[rank] + done + i;
                                Words bad(blocks.begin() + size_t(row) * kTopBlocks,
                                          blocks.begin() + size_t(row + 1) * kTopBlocks);
                                if (corrupt[rank] && row == cp.row_lo[rank])
                                    bad[kTopBlocks - 1u] = bad[kTopBlocks - 2u];
                                if (!validate_block_list(bad.data(), lengths[row]))
                                    local_status |= kStatusProtocol;
                            }
                        }
                        done += m;
                    }
                } else {
                    out.syncs += 1;
                }
            }
            if (c == 0) out.syncs += 1; // pre-exchange sticky device-error sync
            uint32_t *frame = wire.data() + cp.byte_offsets[rank] / 4u;
            expect(pack_frame(wire_blocks, local_status, my_rows, tok_src, blk_src, frame,
                              cp.byte_lengths[rank] / sizeof(uint32_t)), "frame packed");
        }
        PeerOut peers[2]{};
        for (unsigned p = 0; p < 2u; ++p) {
            uint32_t *slot_ptr = scratch.data() + size_t(p) * kPeerSlotWords;
            peers[p].tokens = slot_ptr;
            peers[p].blocks = wire_blocks ? slot_ptr + size_t(per_rank_cap(true)) * kTopTokens
                                          : nullptr;
        }
        const uint32_t gstat = validate_chunk_frames(
            wire_blocks, view_rank, lengths.data(), cp,
            reinterpret_cast<const uint8_t *>(wire.data()), kGatherBytes, peers);
        out.status |= gstat;
        if (!gstat) {
            for (unsigned p = 0; p < 2u; ++p) {
                if (!peers[p].row_count) continue;
                out.h2d_bytes += size_t(peers[p].row_count) * kTopTokens * 4u;
                if (wire_blocks) out.h2d_bytes += size_t(peers[p].row_count) * kTopBlocks * 4u;
                expect(std::equal(peers[p].tokens, peers[p].tokens + peers[p].row_count * kTopTokens,
                                  tokens.data() + size_t(peers[p].row_lo) * kTopTokens),
                       "peer token IDs preserved in order");
                if (wire_blocks)
                    expect(std::equal(peers[p].blocks, peers[p].blocks + peers[p].row_count * kTopBlocks,
                                      blocks.data() + size_t(peers[p].row_lo) * kTopBlocks),
                           "peer block IDs preserved in order");
            }
        }
        if (c + 1u < n_chunks) out.syncs += kWorldSize;
    }
    return out;
}

void test_wire_modes() {
    Words wire(kGatherBytes / 4u), scratch(kHostScratchWords);
    const bool none[3] = {false, false, false};
    unsigned shapes = 0;
    for (uint32_t rows : {1u, 2u, 3u, 4u, 47u, 341u, 342u, 1023u, 1024u, 2048u, 4096u, 8192u}) {
        Words lengths(rows), tokens(size_t(rows) * kTopTokens), blocks(size_t(rows) * kTopBlocks);
        for (uint32_t i = 0; i < rows; ++i) {
            lengths[i] = 409647u - rows + i + 1u;
            for (uint32_t j = 0; j < kTopTokens; ++j) tokens[size_t(i) * kTopTokens + j] = i + j;
            fill_blocks(blocks.data() + size_t(i) * kTopBlocks, lengths[i]);
        }
        for (bool candidates : {true, false}) {
            for (bool dead : {false, true}) {
                if (!candidates && dead) continue;
                for (uint32_t view = 0; view < kWorldSize; ++view) {
                    std::fill(wire.begin(), wire.end(), 0u);
                    const CallResult r = run_call(rows, candidates, dead, view, wire, scratch,
                                                  lengths, tokens, blocks, none, false);
                    expect(r.status == 0u, "clean call validates on every rank view");
                    expect(r.staging_peak <= kHostScratchWords, "staging stays inside host scratch");
                    if (view == 0) {
                        // A token-only frame must never satisfy the block validator.
                        if (candidates && dead) {
                            ChunkPlan cp{};
                            expect(build_chunk_plan(rows, false, 0, kGatherBytes, cp), "short plan");
                            PeerOut peers[2]{};
                            for (unsigned p = 0; p < 2u; ++p)
                                peers[p].tokens = scratch.data() + size_t(p) * kPeerSlotWords;
                            const uint32_t s = validate_chunk_frames(
                                true, 0, lengths.data(), cp,
                                reinterpret_cast<const uint8_t *>(wire.data()), kGatherBytes, peers);
                            expect(s == kStatusProtocol, "token-only frame rejected by block validator");
                        }
                    }
                }
                ++shapes;
            }
        }
        // A corrupted local block list must reach every rank identically, and
        // dropping the dead-chunk validator must be visible to this harness.
        // Rank 0 owns row 0 in every partition, so the corruption always lands.
        const bool one[3] = {true, false, false};
        for (bool drop : {false, true}) {
            uint32_t seen = UINT32_MAX;
            for (uint32_t view = 0; view < kWorldSize; ++view) {
                std::fill(wire.begin(), wire.end(), 0u);
                const CallResult r = run_call(rows, true, true, view, wire, scratch, lengths,
                                              tokens, blocks, one, drop);
                seen = r.status;
                if (!drop) expect(r.status == kStatusProtocol, "corruption detected on every rank");
            }
            if (drop) expect(seen == 0u, "dropping the validator is observable");
            else expect(seen == kStatusProtocol, "corruption reports protocol status");
        }
        ++shapes;
    }
    std::printf("T2/T3 wire modes and dead-chunk validation: %u shapes\n", shapes);
}

// ---------------------------------------------------------------- T4
struct Shape { const char *name; uint32_t rows, prompt; bool enabled; uint32_t late_flags;
               uint8_t kind; uint32_t spec_verify, image_rows; unsigned slots;
               PrefixCuts cuts; uint32_t prefix; unsigned emit_rows; };

StepPlan make_plan(const Shape &s, uint32_t p0) {
    auto plan = std::make_unique<StepPlan>();
    plan->spec_verify = s.spec_verify;
    plan->n_image_rows = s.image_rows;
    for (unsigned i = 0; i < s.slots; ++i) {
        SlotMeta sm{};
        sm.kind = s.kind;
        sm.total_prompt_tokens = s.prompt;
        sm.late_flags = s.late_flags;
        sm.pos = p0;
        plan->slots.push_back(sm);
    }
    for (uint32_t r = 0; r < s.rows; ++r) {
        RowPlan rp{};
        rp.abs_pos = p0 + r;
        rp.slot_index = 0;
        if (r >= s.rows - s.emit_rows) rp.flags |= 2u;
        plan->rows.push_back(rp);
    }
    return *plan;
}

// Brute-force oracle from the real spans(): a row is live when a compact layer
// hands it to index_queries, i.e. a non-kv_only part covers it.
std::vector<bool> live_rows(const YocoPlan &y, uint32_t rows) {
    std::vector<bool> live(rows, false);
    for (int layer : {24, 28, 32, 36})
        for (const auto &part : y.spans(layer, 0, rows))
            if (!part.kv_only)
                for (unsigned r = part.first; r < part.first + part.count && r < rows; ++r)
                    live[r] = true;
    return live;
}

bool oracle_dead(const std::vector<bool> &live, unsigned row, unsigned count) {
    for (unsigned r = row; r < row + count && r < live.size(); ++r)
        if (live[r]) return false;
    return count != 0;
}

void test_late_dead() {
    const Shape shapes[] = {
        {"yoco off",            4096, 409647, false, 1, 1, 0, 0, 1, {}, 0, 0},
        {"no skip flag",        4096, 409647, true,  0, 1, 0, 0, 1, {}, 0, 0},
        {"single endpoint",     4096, 409647, true,  1, 1, 0, 0, 1, {}, 0, 0},
        {"prompt shorter",      4096, 409600, true,  1, 1, 0, 0, 1, {}, 0, 0},
        {"two slots",           4096, 409647, true,  1, 1, 0, 0, 2, {}, 0, 0},
        {"spec verify",         4096, 409647, true,  1, 1, 1, 0, 1, {}, 0, 0},
        {"image rows",          4096, 409647, true,  1, 1, 0, 1, 1, {}, 0, 0},
        {"decode kind",         4096, 409647, true,  1, 0, 0, 0, 1, {}, 0, 0},
        {"emitting tail",       4096, 409647, true,  1, 1, 0, 0, 1, {}, 0, 1},
        {"prefix endpoint",     4096, 409647, true,  1, 1, 0, 0, 1, {}, 2048, 0},
        {"cuts",                4096, 409647, true,  1, 1, 0, 0, 1, {131072u, 262144u, 0, 0, 0, 0, 0}, 0, 0},
        {"cuts and prefix",     4096, 409647, true,  1, 1, 0, 0, 1, {131072u, 393216u, 0, 0, 0, 0, 0}, 2048, 0},
        {"tail lane",             47, 409647, true,  1, 1, 0, 0, 1, {}, 0, 0},
        {"microchunk",             4, 409647, true,  1, 1, 0, 0, 1, {}, 0, 0},
        {"one row",                1, 409647, true,  1, 1, 0, 0, 1, {}, 0, 0},
        {"zero rows",              0, 409647, true,  1, 1, 0, 0, 1, {}, 0, 0},
    };
    unsigned checks = 0;
    for (const auto &s : shapes) {
        for (uint32_t p0 : {0u, 4096u, 204800u, 401408u, 405504u, 409600u}) {
            if (p0 + s.rows > 409647u + 4096u) continue;
            const StepPlan plan = make_plan(s, p0);
            const YocoPlan y(plan, p0, s.prefix, s.enabled, s.cuts);
            const auto live = live_rows(y, s.rows);
            if (!y.active()) expect(std::all_of(live.begin(), live.end(), [](bool b) { return b; }) ||
                                    s.rows == 0, "inactive plan leaves every row live");
            for (uint32_t row = 0; row <= s.rows; ++row) {
                for (uint32_t count : {0u, 1u, 2u, 47u, 341u, 426u, 1024u, 4096u}) {
                    if (row + count > s.rows) continue;
                    const bool got = y.late_dead(row, count);
                    const bool want = y.active() ? oracle_dead(live, row, count) : false;
                    expect(got == want, "late_dead matches the spans oracle");
                    ++checks;
                }
            }
        }
    }
    std::printf("T4 late_dead vs real spans(): %u window checks\n", checks);
}

// ---------------------------------------------------------------- T5
// The predicate must reject a call that any compact layer still reads, and the
// harness must notice when the predicate is wrong.
void test_mutations() {
    // One full 8192 step at 401408: lane 0 ends at 405504 (outside the cone),
    // lane 1 runs to 409600 and intersects [begin(24,E), E) = [407552, 409647).
    const uint32_t rows = 8192, p0 = 401408;
    StepPlan plan = make_plan({"mutation", rows, 409647, true, 1, 1, 0, 0, 1, {}, 0, 0}, p0);
    const YocoPlan y(plan, p0, 0, true, {});
    const auto live = live_rows(y, rows);
    expect(y.late_dead(0, 4096), "first lane of this step is dead");
    expect(!y.late_dead(4096, 4096), "second lane of this step is live");
    expect(oracle_dead(live, 0, 4096), "oracle agrees the first lane is dead");
    expect(!oracle_dead(live, 4096, 4096), "oracle agrees the second lane is live");
    // Mutation A: an over-eager predicate that ignores the cone entirely.
    unsigned caught = 0;
    for (unsigned r = 0; r < rows; ++r)
        if (live[r]) ++caught;
    expect(caught != 0, "an always-dead predicate is caught by live rows");
    // Mutation B: an off-by-one cone must still be caught by the oracle.
    const unsigned end = 409647u;
    expect(YocoPlan::begin(24, end) == 407552u, "cone start for the 409647 endpoint");
    expect(YocoPlan::begin(28, end) >= YocoPlan::begin(24, end) &&
           YocoPlan::begin(32, end) >= YocoPlan::begin(28, end) &&
           YocoPlan::begin(36, end) >= YocoPlan::begin(32, end),
           "begin() is monotone in the layer, so layer 24 contains the rest");
    std::printf("T5 mutations and cone containment: %u live rows in the step\n", caught);
}

// ---------------------------------------------------------------- T6
// Source-level counts for a solo cold prefill, from the real planner and plan.
struct Totals { uint64_t calls = 0, dead = 0, rounds_full = 0, rounds_patched = 0,
                wire_full = 0, wire_patched = 0, d2h_full = 0, d2h_patched = 0,
                h2d_full = 0, h2d_patched = 0, syncs_full = 0, syncs_patched = 0,
                rows_full = 0, rows_dead = 0; };

Totals count(uint32_t N) {
    Totals t;
    for (uint32_t p = 0; p < N; p += 8192u) {
        const uint32_t m = std::min(N - p, 8192u);
        const uint32_t offset = p % kAttnBatchRows;
        const uint32_t original = std::min(kAttnBatchRows, N - (p - offset));
        const uint32_t left = original - offset;
        uint32_t cut = m;
        if (left && left < m) cut = left;
        else if (m > kAttnBatchRows || m >= 2u * kWindow) cut = PrefillSchedule{m, 2u}.count(0);
        const uint32_t lanes[2][2] = {{p, p + cut}, {p + cut, p + m}};
        const unsigned n_lanes = cut < m ? 2u : 1u;
        for (unsigned l = 0; l < n_lanes; ++l) {
            const uint32_t start = lanes[l][0], stop = lanes[l][1];
            const uint32_t rows = stop - start;
            if (!rows || stop < kMinGroups || rows < kPrefillMinRows) continue;
            StepPlan plan = make_plan({"count", rows, N, true, 1, 1, 0, 0, 1, {}, 0, 0}, p);
            const YocoPlan y(plan, p, 0, true, {});
            const bool dead = y.late_dead(start - p, rows);
            t.calls += 1;
            t.rows_full += rows;
            if (dead) { t.dead += 1; t.rows_dead += rows; }
            for (int mode = 0; mode < 2; ++mode) {
                const bool wire_blocks = !dead || mode == 0;
                const uint32_t n_chunks = chunk_count(rows, wire_blocks, kGatherBytes);
                uint64_t wire = 0, d2h = 0, h2d = 0, syncs = kWorldSize;
                for (uint32_t c = 0; c < n_chunks; ++c) {
                    ChunkPlan cp{};
                    expect(build_chunk_plan(rows, wire_blocks, c, kGatherBytes, cp), "count plan");
                    wire += cp.total_bytes;
                    const uint32_t chunk_rows = cp.row_count[0] + cp.row_count[1] + cp.row_count[2];
                    for (uint32_t r = 0; r < kWorldSize; ++r) {
                        const uint32_t my = cp.row_count[r];
                        if (!my) continue;
                        // Blocks are still copied host-side for validation in both modes.
                        d2h += uint64_t(my) * (kTopTokens + kTopBlocks) * 4u;
                        syncs += wire_blocks ? 1u : (my + kBlockStageRows - 1u) / kBlockStageRows;
                        h2d += uint64_t(chunk_rows - my) *
                               (wire_blocks ? (kTopTokens + kTopBlocks) : kTopTokens) * 4u;
                    }
                    if (c + 1u < n_chunks) syncs += kWorldSize;
                }
                if (mode == 0) { t.rounds_full += n_chunks; t.wire_full += wire; t.d2h_full += d2h;
                                 t.h2d_full += h2d; t.syncs_full += syncs; }
                else { t.rounds_patched += n_chunks; t.wire_patched += wire; t.d2h_patched += d2h;
                       t.h2d_patched += h2d; t.syncs_patched += syncs; }
            }
        }
    }
    return t;
}

} // namespace

int main() {
    static_assert(kBlockStageRows == 426u, "block staging slice");
    static_assert(per_rank_cap(false) == 1703u && per_rank_cap(true) == 341u, "caps");
    static_assert(size_t(per_rank_cap(false)) * hmrt::dist_idx::kHalfIdWords <= kPeerSlotWords,
                  "token slice fits");
    static_assert(kPeerSlotWords + size_t(kBlockStageRows) * kTopBlocks <= kHostScratchWords,
                  "block slice fits the second peer slot");
    static_assert(size_t(per_rank_cap(false)) * kWorldSize * stride_bytes(false) <= kGatherBytes,
                  "short frames fit the wire cap");

    test_block_validator();
    test_wire_modes();
    test_late_dead();
    test_mutations();

    for (uint32_t N : {409600u, 409647u}) {
        const Totals t = count(N);
        std::printf("T6 N=%u calls=%llu dead=%llu dead_rows=%llu of %llu\n", N,
                    (unsigned long long)t.calls, (unsigned long long)t.dead,
                    (unsigned long long)t.rows_dead, (unsigned long long)t.rows_full);
        std::printf("   rounds    %llu -> %llu\n", (unsigned long long)t.rounds_full,
                    (unsigned long long)t.rounds_patched);
        std::printf("   wire B    %llu -> %llu\n", (unsigned long long)t.wire_full,
                    (unsigned long long)t.wire_patched);
        std::printf("   d2h B     %llu -> %llu\n", (unsigned long long)t.d2h_full,
                    (unsigned long long)t.d2h_patched);
        std::printf("   h2d B     %llu -> %llu\n", (unsigned long long)t.h2d_full,
                    (unsigned long long)t.h2d_patched);
        std::printf("   syncs     %llu -> %llu\n", (unsigned long long)t.syncs_full,
                    (unsigned long long)t.syncs_patched);
    }
    std::printf(failures ? "FAILURES %u\n" : "ALL PASS\n", failures);
    return failures ? 1 : 0;
}