#include "dist_index.hpp"
#include "multirun_ffn_graph.hpp"
#include "selection.hpp"
#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #expr);                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

// Exact constants from kernels/runtime/src/engine.cpp for verbatim fabric_readiness_signature().
namespace hmrt {
static constexpr uint32_t kPlanMagic = 0x484D5035u;
static constexpr uint32_t kCmdVisionSlice = 0x484D5653u;
static constexpr uint32_t kCmdVisionCancel = 0x484D5643u;
static constexpr uint32_t kCmdPurge = 0x484D5055u;
static constexpr uint32_t kCmdRevoke = 0x484D5256u;
static constexpr uint32_t kRevokeVersion = 3u;
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() { std::abort(); }
void EngramPrefetch::stop() {
    if (worker.joinable()) std::abort();
}
} // namespace hmrt

// Exact mirror of kernels/hip/index.hip::hm_select_scratch_bytes().
extern "C" size_t hm_select_scratch_bytes(unsigned m, unsigned n, int compact) {
    if (!m || m > 65535u || !n || n > HM_CONTEXT_MAX) return 0;
    const unsigned width = hm::score_width(n, compact != 0);
    const unsigned blocks = (n + 7u) / 8u;
    const unsigned tiles_w = (width + hm::tile - 1u) / hm::tile;
    const unsigned tiles_b = (blocks + hm::tile - 1u) / hm::tile;
    const unsigned bins = tiles_w * 256u;
    const unsigned row_words = 2u + (compact ? bins : std::max(bins, blocks + tiles_b * 256u));
    return size_t(m) * row_words * sizeof(unsigned);
}

#include "sig_under_test.inc"

namespace {

using namespace hmrt;
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

u32 splitmix32(u64 seed) {
    seed += 0x9e3779b97f4a7c15ull;
    seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ull;
    seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebull;
    return static_cast<u32>((seed ^ (seed >> 31)) >> 32);
}

std::vector<u32> select_ids(const std::vector<u32> &keys, unsigned limit) {
    u32 prefix = 0, rank = keys.size() > limit ? limit : 0;
    for (int shift = 24; shift >= 0 && rank; shift -= 8) {
        u32 bins[256] = {};
        for (u32 key : keys)
            if (hm::matches(key, prefix, static_cast<unsigned>(shift)))
                ++bins[(key >> shift) & 255u];
        u32 above = 0;
        bool found = false;
        for (int b = 255; b >= 0; --b) {
            if (above + bins[b] >= rank) {
                auto next = hm::select_bin(prefix | (static_cast<u32>(b) << shift),
                                           rank - above, bins[b]);
                prefix = next.key;
                rank = next.rank;
                found = true;
                break;
            }
            above += bins[b];
        }
        if (!found) prefix = rank = 0;
    }
    std::vector<u32> ids;
    ids.reserve(limit);
    u32 ties = 0;
    for (u32 i = 0; i < keys.size(); ++i) {
        const u32 key = keys[i];
        if (key > prefix || (key && key == prefix && ties++ < rank)) ids.push_back(i);
    }
    CHECK(ids.size() <= limit);
    ids.resize(limit, UINT32_MAX);
    return ids;
}

// Host mirror of index_513_shortlist_kernel (matches kernels/hip/index.hip & test_index_513.cpp).
void run_shortlist_row(const float *scores, u32 n, u32 len, u32 *out_tokens,
                       u32 *out_block_ids, uint8_t *out_mask) {
    const u32 width = (n + 7u) / 8u;
    const u32 eff = len < n ? len : n;
    const u32 pin = eff ? (eff - 1u) / 8u : UINT32_MAX;
    std::vector<u32> peaks(width);
    for (u32 b = 0; b < width; ++b) peaks[b] = hm::block_key(scores, b, eff);
    auto block_ids = select_ids(peaks, HM_TOP_BLOCKS);
    std::vector<u32> sel_ids;
    std::vector<u32> sel_keys;
    for (u32 id : block_ids) {
        if (id == UINT32_MAX) continue;
        sel_ids.push_back(id);
        sel_keys.push_back(peaks[id]);
    }
    if (out_block_ids) {
        for (size_t i = 0; i < sel_ids.size(); ++i) out_block_ids[i] = sel_ids[i];
        for (size_t i = sel_ids.size(); i < HM_TOP_BLOCKS; ++i) out_block_ids[i] = UINT32_MAX;
    }
    if (out_mask) {
        std::memset(out_mask, 0, width);
        for (u32 id : sel_ids) out_mask[id] = 1u;
    }
    if (!eff || sel_ids.empty()) {
        std::fill_n(out_tokens, HM_TOP_TOKENS, UINT32_MAX);
        return;
    }
    auto short_idx = select_ids(sel_keys, HM_TOP_TOKENS + 1u);
    std::vector<u32> short_blocks;
    for (u32 idx : short_idx)
        if (idx != UINT32_MAX) short_blocks.push_back(sel_ids[idx]);
    CHECK(!short_blocks.empty() && short_blocks.back() == pin);
    const unsigned full_blocks = static_cast<unsigned>(short_blocks.size() - 1u);
    const unsigned last_span = eff - pin * 8u;
    const unsigned cand_count = full_blocks * 8u + last_span;
    std::vector<u32> cand(cand_count);
    for (unsigned idx = 0; idx < cand_count; ++idx) {
        const unsigned slot = idx < full_blocks * 8u ? (idx >> 3) : full_blocks;
        const unsigned j = idx - slot * 8u;
        const unsigned tok = short_blocks[slot] * 8u + j;
        const u32 k = hm::score_key(scores[tok]);
        CHECK(k != UINT32_MAX);
        cand[idx] = k;
    }
    auto picked = select_ids(cand, HM_TOP_TOKENS);
    for (unsigned i = 0; i < HM_TOP_TOKENS; ++i) {
        const u32 ci = picked[i];
        if (ci == UINT32_MAX) {
            out_tokens[i] = UINT32_MAX;
        } else {
            const unsigned bslot = ci < full_blocks * 8u ? (ci >> 3) : full_blocks;
            const unsigned j = ci - bslot * 8u;
            out_tokens[i] = short_blocks[bslot] * 8u + j;
        }
    }
}

void test_signature_distinctness() {
    auto sig_for = [](bool dist_idx, bool mr_ffn, bool hip_graphs, bool cp_graph) {
        Engine e{};
        e.dist_index = dist_idx;
        e.multirun_ffn_graphs = mr_ffn;
        e.hip_graphs = hip_graphs;
        e.cp_graph = cp_graph;
        return fabric_readiness_signature(e);
    };

    for (bool hip_g : {true, false}) {
        for (bool cp_g : {false, true}) {
            std::set<u32> seen;
            for (bool di : {false, true}) {
                for (bool mf : {false, true}) {
                    const u32 s = sig_for(di, mf, hip_g, cp_g);
                    CHECK(seen.insert(s).second);
                }
            }
            CHECK(seen.size() == 4u);
        }
    }
    // Check cross-toggle distinctness with default hip_graphs=1, cp_graph=0.
    const u32 s00 = sig_for(false, false, true, false);
    const u32 s10 = sig_for(true, false, true, false);
    const u32 s01 = sig_for(false, true, true, false);
    const u32 s11 = sig_for(true, true, true, false);
    CHECK(s00 != s10 && s00 != s01 && s00 != s11 && s10 != s01 && s10 != s11 && s01 != s11);
    std::printf("SIGS hip=1 cp=0: off=0x%08x dist=0x%08x mrffn=0x%08x both=0x%08x\n",
                s00, s10, s01, s11);
}

void test_dist_index_chunk_step_and_shortlist_agreement() {
    // 1. Verify balanced chunking (LH-A06) + shortlist_selection (LD-DEC9) across distributed rows.
    for (u32 n : {40960u, 40961u, 131072u, 131073u, 409600u, 409609u, 524288u}) {
        const u32 cr = (n <= 262152u) ? 2u : 1u;
        const u32 cap = index_chunk_rows(n, false, cr);
        CHECK(cap > 0u);
        for (u32 R : {3u, 4u, 6u, 9u, 32u, 64u, 72u, 96u, 300u, 1024u, 4096u}) {
            u32 covered = 0;
            for (u32 rank = 0; rank < dist_idx::kWorldSize; ++rank) {
                const u32 own = dist_idx::boundary(R, rank + 1u) - dist_idx::boundary(R, rank);
                CHECK(own > 0u);
                const u32 n_chunks = 1u + (own - 1u) / cap;
                const unsigned step = index_chunk_step(own, cap);
                CHECK(step == 1u + (own - 1u) / n_chunks);
                CHECK(step > 0u && step <= cap);
                u32 min_m = own, max_m = 0, sum_m = 0, chunks = 0;
                for (unsigned off = 0; off < own; off += step) {
                    const u32 m = std::min<u32>(step, own - off);
                    min_m = std::min(min_m, m);
                    max_m = std::max(max_m, m);
                    sum_m += m;
                    ++chunks;
                    const bool sl = hm::shortlist_selection(m, n);
                    if (n > 131072u) CHECK(sl);
                    else if (n <= 40960u) CHECK(!sl);
                    else CHECK(sl == (m >= 2u));
                }
                CHECK(chunks == n_chunks);
                CHECK(sum_m == own);
                CHECK(min_m >= 1u && max_m - min_m <= n_chunks - 1u);
                covered += own;
            }
            CHECK(covered == R);
        }
    }
    // Spot-check exact boundary: R=3 at n=131072 splits into 1 row/rank -> baseline;
    // R=3 at n=131073 splits into 1 row/rank -> shortlist; R=6 at n=131072 -> 2 rows/rank -> shortlist.
    CHECK(!hm::shortlist_selection(dist_idx::boundary(3u, 1u), 131072u));
    CHECK(hm::shortlist_selection(dist_idx::boundary(3u, 1u), 131073u));
    CHECK(hm::shortlist_selection(dist_idx::boundary(6u, 1u), 131072u));

    // 2. End-to-end 3-rank distributed pack -> validate_chunk_frames parity using shortlist output
    //    for both half (p.blocks mask) and layer20 (p.block_ids + newest-block pin).
    constexpr u32 n = 40961u; // > 40960 so m >= 2 triggers shortlist_selection
    constexpr u32 width = (n + 7u) / 8u;
    const std::vector<u32> lengths = {n, n - 5u, 20001u, 16385u, 1024u, 513u};
    const u32 R = static_cast<u32>(lengths.size());
    std::vector<u8> wire(dist_idx::kDefaultWireCapBytes, 0);
    std::vector<u32> scratch(dist_idx::kHostScratchWords, 0);

    for (bool candidates : {false, true}) {
        std::vector<u32> all_tok(size_t(R) * HM_TOP_TOKENS, 0);
        std::vector<u32> all_blk(candidates ? size_t(R) * HM_TOP_BLOCKS : 0u, 0);
        std::vector<float> scores(n);
        for (u32 r = 0; r < R; ++r) {
            for (u32 i = 0; i < n; ++i) {
                const u32 h = splitmix32((u64(r) << 32) ^ i ^ (candidates ? 0x20u : 0x02u));
                scores[i] = static_cast<float>(int((h >> 8) % 257u) - 128);
            }
            std::vector<uint8_t> mask(candidates ? 0u : width, 0xa5);
            run_shortlist_row(scores.data(), n, lengths[r],
                              all_tok.data() + size_t(r) * HM_TOP_TOKENS,
                              candidates ? all_blk.data() + size_t(r) * HM_TOP_BLOCKS : nullptr,
                              candidates ? nullptr : mask.data());
            if (!candidates) {
                u32 ones = 0;
                for (uint8_t v : mask) {
                    CHECK(v <= 1u);
                    ones += v;
                }
                const u32 expected_blocks = std::min<u32>(HM_TOP_BLOCKS, (lengths[r] + 7u) / 8u);
                CHECK(ones == expected_blocks);
                CHECK(mask[(lengths[r] - 1u) / 8u] == 1u);
            } else {
                const u32 expected_blocks = std::min<u32>(HM_TOP_BLOCKS, (lengths[r] + 7u) / 8u);
                CHECK(all_blk[size_t(r) * HM_TOP_BLOCKS + expected_blocks - 1u] ==
                      (lengths[r] - 1u) / 8u);
            }
        }
        dist_idx::ChunkPlan cp{};
        CHECK(dist_idx::build_chunk_plan(R, candidates, 0u, dist_idx::kDefaultWireCapBytes, cp));
        for (u32 r = 0; r < dist_idx::kWorldSize; ++r) {
            const u32 cnt = cp.row_count[r];
            CHECK(hm::shortlist_selection(cnt, n)); // m=2, n=40961 -> shortlist active on all 3 ranks
            auto *dst = reinterpret_cast<u32 *>(wire.data() + cp.byte_offsets[r]);
            CHECK(dist_idx::pack_frame(
                candidates, 0u, cnt,
                all_tok.data() + size_t(cp.row_lo[r]) * HM_TOP_TOKENS,
                candidates ? all_blk.data() + size_t(cp.row_lo[r]) * HM_TOP_BLOCKS : nullptr,
                dst, cp.byte_lengths[r] / sizeof(u32)));
        }
        for (u32 me = 0; me < dist_idx::kWorldSize; ++me) {
            dist_idx::PeerOut peers[2]{};
            for (unsigned p = 0; p < 2u; ++p) {
                u32 *slot = scratch.data() + size_t(p) * dist_idx::kPeerSlotWords;
                peers[p].tokens = slot;
                peers[p].blocks = candidates
                                      ? slot + size_t(dist_idx::per_rank_cap(true)) * HM_TOP_TOKENS
                                      : nullptr;
            }
            CHECK(dist_idx::validate_chunk_frames(candidates, me, lengths.data(), cp, wire.data(),
                                                  dist_idx::kDefaultWireCapBytes, peers) == 0u);
            for (unsigned p = 0; p < 2u; ++p) {
                CHECK(std::memcmp(peers[p].tokens,
                                  all_tok.data() + size_t(peers[p].row_lo) * HM_TOP_TOKENS,
                                  size_t(peers[p].row_count) * HM_TOP_TOKENS * sizeof(u32)) == 0);
                if (candidates) {
                    CHECK(std::memcmp(peers[p].blocks,
                                      all_blk.data() + size_t(peers[p].row_lo) * HM_TOP_BLOCKS,
                                      size_t(peers[p].row_count) * HM_TOP_BLOCKS * sizeof(u32)) ==
                          0);
                }
            }
        }
    }
}

MrFfnBatch make_mr_batch(u32 r, u32 m, bool mr_on) {
    MrFfnBatch b{};
    b.runs = r;
    b.slots = r;
    b.rows = r * m;
    b.base = 0u;
    b.live = b.rows;
    b.original = b.rows;
    b.offset = 0u;
    b.context = kMrFfnContextMax;
    b.grouped_min = kMrFfnGroupedMin;
    b.valid_plan = true;
    b.hip_graphs = true;
    b.multirun_ffn_graphs = mr_on;
    b.replicated = true;
    b.verify = m > 1u;
    b.tier1_compiled = true;
    for (u32 i = 0; i < r && i < kMrFfnMaxRuns; ++i) {
        b.run[i] = MrFfnRun{
            .plan_slot = i,
            .row = i * m,
            .count = m,
            .pos = 409600u,
            .seq_id = 10u + i,
            .seqslot = int(i),
            .kind = 0u,
            .active = true,
            .deferred = false,
            .has_capture = false,
            .pos_matches_processed = true,
            .prefix_target = 0u,
            .prefix_id = kMrFfnNoPrefix,
        };
    }
    return b;
}

void test_coexistence_and_default_off() {
    const MrFfnLayerInfo layer_ok{
        .hc_ffn_rows = 24u,
        .experts_count = kMrFfnExperts,
        .moe_topk = kMrFfnTopK,
        .hc_ffn_replicated = true,
        .gate_replicated = true,
        .gate_is_fp8 = false,
        .has_experts_dev = true,
        .has_gate_bias = true,
    };
    const MrFfnStage idx_stage{
        .layer = 20u,
        .slot = 0u,
        .tx = 0x10000u,
        .ffn = false,
        .engram_in_stage = false,
        .normalized = false,
        .buffer_b = false,
        .buffer_valid = true,
        .tier1 = false,
        .u2 = true,
        .mapped = true,
    };
    const MrFfnStage ffn_stage{
        .layer = 20u,
        .slot = 0u,
        .tx = 0x10000u,
        .ffn = true,
        .engram_in_stage = false,
        .normalized = false,
        .buffer_b = false,
        .buffer_valid = true,
        .tier1 = false,
        .u2 = true,
        .mapped = true,
    };

    // Default-OFF: both features strictly disabled.
    Engine defaults{};
    CHECK(!defaults.dist_index && !defaults.multirun_ffn_graphs);
    CHECK(defaults.mr_ffn_graphs == nullptr && defaults.dist_idx_buf.empty());
    CHECK(!dist_idx::eligible(defaults.dist_index, 3u, 0u, 32u, 409600u, false, false, false));
    CHECK(check_mr_ffn_batch(make_mr_batch(4u, 8u, defaults.multirun_ffn_graphs)) ==
          MrFfnDenyReason::Disabled);

    // Index stages (!ffn) are never captured inside MrFfn graphs.
    MrFfnKey key{};
    CHECK(make_mr_ffn_key({1u, 2u}, make_mr_batch(4u, 8u, true), idx_stage, layer_ok, key) ==
          MrFfnDenyReason::NotFfnStage);

    // R=4, M=8 (T=32): BOTH MrFfn (FFN stages) and dist_index (dense index stages) active.
    CHECK(check_mr_ffn_batch(make_mr_batch(4u, 8u, true)) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key({1u, 2u}, make_mr_batch(4u, 8u, true), ffn_stage, layer_ok, key) ==
          MrFfnDenyReason::Ok);
    CHECK(dist_idx::eligible(true, 3u, 0u, 32u, 409600u, false, false, false));
    CHECK(!dist_idx::eligible(true, 3u, 0u, 32u, 409600u, true, false, false)); // compact stays local

    // R=8, M=9 (T=72): MrFfn excludes grouped path; dist_index stays active.
    CHECK(check_mr_ffn_batch(make_mr_batch(8u, 9u, true)) == MrFfnDenyReason::GroupedPath);
    CHECK(dist_idx::eligible(true, 3u, 0u, 72u, 409600u, false, false, false));

    // R=2, M=1 (T=2): MrFfn admits; dist_index stays replicated (below crossover R=3).
    CHECK(check_mr_ffn_batch(make_mr_batch(2u, 1u, true)) == MrFfnDenyReason::Ok);
    CHECK(!dist_idx::eligible(true, 3u, 0u, 2u, 409600u, false, false, false));

    // R=3, M=1 (T=3): MrFfn rejects BadRuns; dist_index activates.
    CHECK(check_mr_ffn_batch(make_mr_batch(3u, 1u, true)) == MrFfnDenyReason::BadRuns);
    CHECK(dist_idx::eligible(true, 3u, 0u, 3u, 409600u, false, false, false));
    CHECK(!dist_idx::eligible(true, 3u, 0u, 3u, 409600u, false, false, true)); // prefill needs R>=4
}

} // namespace

int main() {
    test_signature_distinctness();
    test_dist_index_chunk_step_and_shortlist_agreement();
    test_coexistence_and_default_off();
    std::printf("PASS cand_c_v4_combined: 4x4 distinct sigs, chunk_step+shortlist+dist_index parity, coexistence OK\n");
    return 0;
}
