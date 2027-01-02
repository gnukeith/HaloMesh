#include "dist_index.hpp"
#include "grouped.hpp"
#include "multirun_ffn_graph.hpp"
#include "runtime_internal.hpp"
#include "selection.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

template <class T>
concept HasSuffixStatsMember = requires(const T &s) { s.suffix_stats; };

template <class T>
concept HasVerifyDraftsMethod = requires(const T &s) { s.verify_drafts(true, 1u); };

static_assert(!HasSuffixStatsMember<hmrt::SeqState>,
              "SeqState::suffix_stats must stay deleted on spellbreak-c-v1");
static_assert(!HasVerifyDraftsMethod<hmrt::SeqState>,
              "SeqState::verify_drafts must stay deleted on spellbreak-c-v1");

void test_dfly2_invariants_and_a30b_softmax() {
    using namespace hmrt;
    CHECK(kDflyRows == 6u);
    CHECK(kIndexTopK == 512);
    CHECK(kCandidateBlocks == 2048);
    CHECK(kDecodeMetaOff == 8192u);
    CHECK(std::size(kDecodeRows) == 16u);
    CHECK(decode_row_shape(0) == -1 && decode_row_shape(17) == -1);
    for (unsigned m = 1; m <= 16; ++m) {
        CHECK(decode_row_shape(m) == int(m - 1));
        CHECK(decode_shape(m, 0) == int(m - 1));
        CHECK(decode_shape(m, kIndexTopK - m + 1) == -1);
    }
    CHECK(decode_sparse_width(0) == unsigned(kWindow));
    CHECK(decode_sparse_width(1) == unsigned(kWindow + kIndexTopK));
    CHECK(decode_sparse_width(2) == unsigned(kWindow + kIndexTopK));
    CHECK(index_chunk_step(0, 63) == 0);
    CHECK(index_chunk_step(64, 0) == 0);
    CHECK(index_chunk_step(72, 63) == 36);
    CHECK(index_chunk_step(128, 127) == 64);

    // index_513 dispatch geometry (Spellbreak sparse attention uses k=512).
    CHECK(!hm::shortlist_selection(1u, 40960u));
    CHECK(!hm::shortlist_selection(64u, 40960u));
    CHECK(!hm::shortlist_selection(1u, 131072u));
    CHECK(hm::shortlist_selection(2u, 131072u));
    CHECK(hm::shortlist_selection(1u, 131073u));
    CHECK(hm::shortlist_selection(1u, 409600u));
    CHECK(hm::shortlist_selection(8u, 524288u));

    // Exact default-OFF flags and dfly2 shortlist default.
    Engine defaults;
    CHECK(!defaults.dist_index);
    CHECK(!defaults.multirun_ffn_graphs);
    CHECK(defaults.shortlist == 4096u);
    CHECK(defaults.hip_graphs);
    CHECK(defaults.adaptive);

    // spellbreak-a30b float32 scaling parity (never overshoot 1.0 on sharp peaks).
    for (float temp : {0.1f, 0.3f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 1.2f}) {
        const float inv_t = spec_inv_temp(temp);
        for (float peak : {20.0f, 25.0f, 40.0f}) {
            const float max_v = peak * inv_t;
            CHECK(sharded_softmax_prob(peak, inv_t, max_v, 1.0) == 1.0);
        }
    }
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(sharded_softmax_prob(nan, 1.666f, 10.f, 1.0) == 0.0);
    CHECK(sharded_softmax_prob(-inf, 1.666f, 10.f, 1.0) == 0.0);
    CHECK(sharded_softmax_prob(inf, 1.666f, 10.f, 1.0) == 0.0);
    CHECK(sharded_softmax_prob(1e35f, 1e5f, 1e38f, 1.0) == 0.0);
    CHECK(sharded_softmax_prob(20.0f, spec_inv_temp(0.6f), 33.333332f, 0.0) == 0.0);

    // Untrimmed available_drafts() with A19 concurrent backoff preserved.
    SeqState sampled;
    sampled.sp.temperature = 0.6f;
    sampled.suffix_hit = true;
    sampled.pending_draft_count = 16;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) sampled.observe(17, 1);
    CHECK(sampled.available_drafts() == 16u);
    CHECK(sampled.backed_off());
    CHECK(sampled.draft_cap(1, true) == kSpecMaxDrafts);
    CHECK(sampled.draft_cap(8, true) == 0u);
}

void test_a31_dist_index() {
    namespace di = hmrt::dist_idx;
    CHECK(di::kMinGroups == 32768u);
    CHECK(di::kTopTokens == 512u);
    CHECK(di::kTopBlocks == 2048u);
    CHECK(di::per_rank_cap(false) == 1703u);
    CHECK(di::per_rank_cap(true) == 341u);

    for (uint32_t g : {0u, 1u, 512u, 513u, 2828u, 5657u, 16383u, 16384u, 32767u}) {
        CHECK(!di::eligible(true, 3u, 0u, 32u, g, false, false, false));
        CHECK(!di::eligible(true, 3u, 0u, 32u, g, false, false, true));
    }
    for (uint32_t g : {32768u, 65536u, 204823u, 409647u}) {
        CHECK(!di::eligible(true, 3u, 0u, 2u, g, false, false, false));
        CHECK(di::eligible(true, 3u, 0u, 3u, g, false, false, false));
        CHECK(!di::eligible(true, 3u, 0u, 3u, g, false, false, true));
        CHECK(di::eligible(true, 3u, 0u, 4u, g, false, false, true));
        CHECK(!di::eligible(false, 3u, 0u, 4u, g, false, false, false));
        CHECK(!di::eligible(true, 2u, 0u, 4u, g, false, false, false));
        CHECK(!di::eligible(true, 3u, 3u, 4u, g, false, false, false));
        CHECK(!di::eligible(true, 3u, 0u, 4u, g, true, false, false));
        CHECK(!di::eligible(true, 3u, 0u, 4u, g, false, true, false));
    }

    // 3-rank chunk planning, empty trailing slice, frame pack/validate round-trip.
    for (bool candidates : {false, true}) {
        const uint32_t total_rows = 4u;
        const uint32_t n_chunks = di::chunk_count(total_rows, candidates, di::kDefaultWireCapBytes);
        CHECK(n_chunks == 1u);
        di::ChunkPlan plan{};
        CHECK(di::build_chunk_plan(total_rows, candidates, 0u, di::kDefaultWireCapBytes, plan));
        CHECK(plan.row_count[0] == 2u && plan.row_count[1] == 1u && plan.row_count[2] == 1u);
        std::vector<uint8_t> wire(plan.total_bytes, 0);
        const std::array<uint32_t, 4> lengths{100u, 200u, 600u, 700u};
        const size_t id_tok = di::kTopTokens;
        const size_t id_blk = di::kTopBlocks;
        std::vector<uint32_t> tok_all(size_t(total_rows) * id_tok, di::kPad);
        std::vector<uint32_t> blk_all(size_t(total_rows) * id_blk, di::kPad);
        for (uint32_t row = 0; row < total_rows; ++row) {
            const uint32_t n_tok = std::min(lengths[row], di::kTopTokens);
            for (uint32_t i = 0; i < n_tok; ++i) tok_all[size_t(row) * id_tok + i] = i;
            if (candidates) {
                const uint32_t n_blk = (lengths[row] + 7u) / 8u;
                for (uint32_t i = 0; i < std::min(n_blk, di::kTopBlocks); ++i)
                    blk_all[size_t(row) * id_blk + i] = i;
            }
        }
        for (uint32_t r = 0; r < 3u; ++r) {
            auto *dst = reinterpret_cast<uint32_t *>(wire.data() + plan.byte_offsets[r]);
            CHECK(di::pack_frame(candidates, 0u, plan.row_count[r],
                                 tok_all.data() + size_t(plan.row_lo[r]) * id_tok,
                                 candidates ? blk_all.data() + size_t(plan.row_lo[r]) * id_blk
                                            : nullptr,
                                 dst, plan.byte_lengths[r] / sizeof(uint32_t)));
        }
        std::vector<uint32_t> p0_tok(2u * id_tok, 0), p1_tok(2u * id_tok, 0);
        std::vector<uint32_t> p0_blk(2u * id_blk, 0), p1_blk(2u * id_blk, 0);
        di::PeerOut peers[2]{};
        peers[0].tokens = p0_tok.data();
        peers[1].tokens = p1_tok.data();
        peers[0].blocks = candidates ? p0_blk.data() : nullptr;
        peers[1].blocks = candidates ? p1_blk.data() : nullptr;
        CHECK(di::validate_chunk_frames(candidates, 0u, lengths.data(), plan, wire.data(),
                                        wire.size(), peers) == 0u);
        CHECK(peers[0].rank == 1u && peers[0].row_lo == 2u && peers[0].row_count == 1u);
        CHECK(peers[1].rank == 2u && peers[1].row_lo == 3u && peers[1].row_count == 1u);
        CHECK(p0_tok[0] == 0u && p0_tok[di::kTopTokens - 1u] == di::kTopTokens - 1u);
        // Corrupt peer status must fail closed.
        wire[plan.byte_offsets[1]] = di::kStatusNonfinite;
        CHECK(di::validate_chunk_frames(candidates, 0u, lengths.data(), plan, wire.data(),
                                        wire.size(), peers) == di::kStatusNonfinite);
    }

    // Small wire cap triggers empty trailing slice on ranks 1/2 with status word propagation.
    di::ChunkPlan tail{};
    const size_t small_cap = 3u * di::stride_bytes(false);
    CHECK(di::chunk_count(4u, false, small_cap) == 2u);
    CHECK(di::build_chunk_plan(4u, false, 1u, small_cap, tail));
    CHECK(tail.row_count[0] == 1u && tail.row_count[1] == 0u && tail.row_count[2] == 0u);
    CHECK(tail.byte_lengths[1] == sizeof(uint32_t) && tail.byte_lengths[2] == sizeof(uint32_t));
}

void test_a36_grouped_bm128() {
    CHECK(hm::grouped_bm128_round_rows(1u) == 16u);
    CHECK(hm::grouped_bm128_round_rows(16u) == 16u);
    CHECK(hm::grouped_bm128_round_rows(17u) == 32u);
    CHECK(hm::grouped_bm128_round_rows(33u) == 64u);
    CHECK(hm::grouped_bm128_round_rows(65u) == 128u);
    CHECK(hm::grouped_bm128_round_rows(128u) == 128u);
    CHECK(hm::grouped_bm128_pass_rows(128u, 2u) == 64u);
    CHECK(hm::grouped_bm128_pass_rows(128u, 1u) == 128u);
    CHECK(hm::grouped_bm128_depth(16u, 2u) == 1u);
    CHECK(hm::grouped_bm128_depth(32u, 2u) == 1u);
    CHECK(hm::grouped_bm128_depth(64u, 2u) == 2u);
    CHECK(hm::grouped_bm128_depth(128u, 2u) == 2u);
    for (unsigned rows : {16u, 32u, 64u, 128u}) {
        for (unsigned proj : {1u, 2u}) {
            CHECK(hm::grouped_bm128_lds_bytes(rows, proj) <= 26112u);
        }
    }
    CHECK(hm::grouped_bm128_lds_bytes(16u, 2u) == 19008u);
    CHECK(hm::grouped_bm128_lds_bytes(128u, 2u) == 26112u);
    CHECK(hm::grouped_bm128_lds_bytes(128u, 1u) == 26112u);

    CHECK(hm::grouped_bm128_descriptors(0u) == 0u);
    CHECK(hm::grouped_bm128_descriptors(128u) == 1u);
    CHECK(hm::grouped_bm128_descriptors(129u) == 2u);
    CHECK(hm::grouped_bm128_expert_units(0u) == 0u);
    CHECK(hm::grouped_bm128_expert_units(32u) == 1u);
    CHECK(hm::grouped_bm128_expert_units(33u) == 2u);
    CHECK(hm::grouped_bm128_expert_units(160u) == 3u);

    hm::ExpertTile tiles[4]{};
    unsigned ends[4]{};
    CHECK(hm::grouped_bm128_expert_tiles(7u, 10u, 170u, tiles) == 2u);
    CHECK(tiles[0].id == 7u && tiles[0].begin == 10u && tiles[0].rows == 128u);
    CHECK(tiles[1].id == 7u && tiles[1].begin == 138u && tiles[1].rows == 32u);
    CHECK(hm::grouped_bm128_expert_ends(7u, 10u, 170u, 5u, ends) == 2u);
    CHECK(ends[0] == 7u && ends[1] == 8u);
    CHECK(hm::grouped_bm128_scale_row(0u, 1u, 2u) == 16u);
    CHECK(hm::grouped_bm128_scale_row(0u, 1u, 1u) == 0u);
    CHECK(hm::grouped_bm128_scale_index(true, 64u, 3u, 8u) == 19u);
    CHECK(hm::grouped_bm128_data_index(true, 2u, 3u, 8u, 1u) == 39u);
}

void test_a22_multirun_ffn_graph() {
    using namespace hmrt;
    MrFfnLayerInfo layer{
        .hc_ffn_rows = 24u,
        .experts_count = 384u,
        .moe_topk = 6u,
        .hc_ffn_replicated = true,
        .gate_replicated = true,
        .gate_is_fp8 = false,
        .has_experts_dev = true,
        .has_gate_bias = true,
    };
    CHECK(check_mr_ffn_layer(layer) == MrFfnDenyReason::Ok);

    auto make_batch = [](uint32_t runs, uint32_t per_run) {
        MrFfnBatch b{};
        b.runs = runs;
        b.slots = runs;
        b.rows = runs * per_run;
        b.base = 0u;
        b.live = b.rows;
        b.original = b.rows;
        b.offset = 0u;
        b.context = kMrFfnContextMax;
        b.grouped_min = kMrFfnGroupedMin;
        b.valid_plan = true;
        b.hip_graphs = true;
        b.multirun_ffn_graphs = true;
        b.replicated = true;
        b.verify = per_run > 1u;
        for (uint32_t i = 0; i < runs; ++i) {
            b.run[i] = MrFfnRun{
                .plan_slot = i,
                .row = i * per_run,
                .count = per_run,
                .pos = 100u + i,
                .seq_id = i + 1u,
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
    };

    for (uint32_t runs : {2u, 4u, 8u}) {
        auto b = make_batch(runs, 1u);
        CHECK(check_mr_ffn_batch(b) == MrFfnDenyReason::Ok);
    }
    CHECK(check_mr_ffn_batch(make_batch(3u, 1u)) == MrFfnDenyReason::BadRuns);
    CHECK(check_mr_ffn_batch(make_batch(8u, 9u)) == MrFfnDenyReason::GroupedPath);
    {
        auto b = make_batch(4u, 1u);
        b.tier1_requested = true;
        b.tier1_compiled = false;
        CHECK(check_mr_ffn_batch(b) == MrFfnDenyReason::Tier1Mismatch);
    }
    {
        auto b = make_batch(4u, 1u);
        b.multirun_ffn_graphs = false;
        CHECK(check_mr_ffn_batch(b) == MrFfnDenyReason::Disabled);
    }
    {
        auto b = make_batch(4u, 1u);
        b.cp = true;
        CHECK(check_mr_ffn_batch(b) == MrFfnDenyReason::CpOn);
    }

    struct FakeExec {
        int id = 0;
        bool alive = false;
    };
    MrFfnTable<FakeExec> tbl(MrFfnEpoch{1u, 4u});
    CHECK(tbl.enabled());
    auto b4 = make_batch(4u, 1u);
    MrFfnStage s0{.layer = 5u,
                  .slot = 0u,
                  .tx = 0x1000u,
                  .ffn = true,
                  .engram_in_stage = false,
                  .normalized = true,
                  .buffer_b = false,
                  .buffer_valid = true,
                  .tier1 = false,
                  .u2 = false,
                  .mapped = true};
    MrFfnKey key0{}, key_tx{};
    CHECK(make_mr_ffn_key(tbl.epoch(), b4, s0, layer, key0) == MrFfnDenyReason::Ok);
    s0.tx = 0x2000u;
    CHECK(make_mr_ffn_key(tbl.epoch(), b4, s0, layer, key_tx) == MrFfnDenyReason::Ok);
    CHECK(tbl.lookup(key0).action == MrFfnLookup::MissCold);
    CHECK(tbl.warm_after_fence(key0));
    auto cap = tbl.lookup(key0);
    CHECK(cap.action == MrFfnLookup::Capture && cap.exec != nullptr);
    cap.exec->alive = true;
    CHECK(tbl.publish_capture(key0));
    CHECK(tbl.executable_count() == 1u);
    CHECK(tbl.lookup(key0).action == MrFfnLookup::Hit);
    CHECK(tbl.lookup(key_tx).action == MrFfnLookup::TxMismatch);
    unsigned destroyed = 0;
    CHECK(tbl.invalidate_after_fence(MrFfnEpoch{2u, 4u}, [&](FakeExec &g) {
        if (g.alive) {
            ++destroyed;
            g.alive = false;
        }
        return true;
    }));
    CHECK(destroyed == 1u && tbl.executable_count() == 0u && tbl.epoch().generation == 2u);
    tbl.disable_admission();
    CHECK(!tbl.enabled());
    CHECK(tbl.lookup(key0).action == MrFfnLookup::Disabled);
}

} // namespace

namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() = default;
void EngramPrefetch::stop() {}
} // namespace hmrt

int main() {
    test_dfly2_invariants_and_a30b_softmax();
    test_a31_dist_index();
    test_a36_grouped_bm128();
    test_a22_multirun_ffn_graph();
    if (g_failures) {
        std::fprintf(stderr, "FAILED %d checks\n", g_failures);
        return 1;
    }
    std::printf("ALL spellbreak-c-v1 host checks PASSED\n");
    return 0;
}
