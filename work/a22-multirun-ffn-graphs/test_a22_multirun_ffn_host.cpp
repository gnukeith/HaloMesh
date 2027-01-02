#include "multirun_ffn_graph.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace hmrt;

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #expr);                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {

struct FakeExec {
    uint64_t id = 0;
    uintptr_t tx = 0;
    bool alive = false;
};

struct Tracker {
    uint64_t next_id = 1;
    uint64_t created = 0;
    uint64_t destroyed = 0;
    bool fail_destroy = false;

    void create(FakeExec &e, uintptr_t tx) {
        CHECK(!e.alive);
        e.id = next_id++;
        e.tx = tx;
        e.alive = true;
        ++created;
    }

    bool destroy(FakeExec &e) {
        if (e.alive) {
            e.alive = false;
            e.tx = 0;
            e.id = 0;
            ++destroyed;
        }
        return !fail_destroy;
    }

    uint64_t live() const { return created - destroyed; }
};

MrFfnLayerInfo valid_layer() {
    return MrFfnLayerInfo{
        .hc_ffn_rows = 24u,
        .experts_count = kMrFfnExperts,
        .moe_topk = kMrFfnTopK,
        .hc_ffn_replicated = true,
        .gate_replicated = true,
        .gate_is_fp8 = false,
        .has_experts_dev = true,
        .has_gate_bias = true,
    };
}

MrFfnStage valid_stage(uint32_t layer = 0u, uint32_t slot = 0u, uintptr_t tx = 0x10000u) {
    return MrFfnStage{
        .layer = layer,
        .slot = slot,
        .tx = tx,
        .ffn = true,
        .engram_in_stage = false,
        .normalized = false,
        .buffer_b = false,
        .buffer_valid = true,
        .tier1 = false,
        .u2 = true,
        .mapped = true,
    };
}

MrFfnBatch make_batch(uint32_t r, uint32_t m, uint32_t pos = 409600u) {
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
    b.multirun_ffn_graphs = true;
    b.replicated = true;
    b.verify = m > 1u;
    b.tier1_compiled = true;
    for (uint32_t i = 0; i < r && i < kMrFfnMaxRuns; ++i) {
        b.run[i] = MrFfnRun{
            .plan_slot = i,
            .row = i * m,
            .count = m,
            .pos = pos,
            .seq_id = 100u + i,
            .seqslot = int(9u + i),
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

void test_moe_modes() {
    CHECK(mr_ffn_moe_mode(2u, false, false) == MrFfnMoeMode::Fused);
    CHECK(mr_ffn_moe_mode(2u, false, true) == MrFfnMoeMode::Separate);
    CHECK(mr_ffn_moe_mode(2u, true, true) == MrFfnMoeMode::Fused);
    CHECK(mr_ffn_moe_mode(16u, true, true) == MrFfnMoeMode::Fused);
    CHECK(mr_ffn_moe_mode(16u, false, true) == MrFfnMoeMode::Separate);
    CHECK(mr_ffn_moe_mode(16u, false, false) == MrFfnMoeMode::Fused);
    CHECK(mr_ffn_moe_mode(17u, true, false) == MrFfnMoeMode::Separate);
    CHECK(mr_ffn_moe_mode(64u, true, true) == MrFfnMoeMode::Separate);
    CHECK(mr_ffn_moe_mode(65u, true, true) == MrFfnMoeMode::Grouped);
    CHECK(mr_ffn_moe_mode(72u, false, false) == MrFfnMoeMode::Grouped);
}

size_t test_key_uniqueness_and_canonicalization() {
    const MrFfnEpoch epoch{1u, 2u};
    const auto layer_info = valid_layer();
    std::vector<MrFfnKey> seen;
    seen.reserve(14u * 40u * 2u);

    for (uint32_t r : {2u, 4u, 8u}) {
        for (uint32_t m : {1u, 2u, 4u, 8u, 9u}) {
            const auto b = make_batch(r, m);
            const auto br = check_mr_ffn_batch(b);
            if (r == 8u && m == 9u) {
                CHECK(br == MrFfnDenyReason::GroupedPath);
                MrFfnKey out{};
                CHECK(make_mr_ffn_key(epoch, b, valid_stage(0u, 0u, 0x10000u), layer_info, out) ==
                      MrFfnDenyReason::GroupedPath);
                continue;
            }
            CHECK(br == MrFfnDenyReason::Ok);
            for (uint32_t layer = 0u; layer < kMrFfnLayers; ++layer) {
                for (uint32_t slot = 0u; slot < 2u; ++slot) {
                    const uintptr_t tx = 0x10000u + uintptr_t(slot) * 0x1000u;
                    const auto s = valid_stage(layer, slot, tx);
                    MrFfnKey k{};
                    CHECK(make_mr_ffn_key(epoch, b, s, layer_info, k) == MrFfnDenyReason::Ok);
                    for (const auto &prev : seen) CHECK(!(prev == k));
                    seen.push_back(k);

                    // Position and sequence/slot identity must not affect FFN key equality.
                    auto moved = make_batch(r, m, 524288u);
                    for (uint32_t i = 0; i < r; ++i) {
                        moved.run[i].seq_id = 900u + i;
                        moved.run[i].seqslot = int(100u + i);
                    }
                    MrFfnKey k_moved{};
                    CHECK(make_mr_ffn_key(epoch, moved, s, layer_info, k_moved) ==
                          MrFfnDenyReason::Ok);
                    CHECK(k_moved == k);

                    // Zero-position and upper-context-edge batches also match.
                    auto b0 = make_batch(r, m, 0u);
                    MrFfnKey k0{};
                    CHECK(make_mr_ffn_key(epoch, b0, s, layer_info, k0) == MrFfnDenyReason::Ok);
                    CHECK(k0 == k);
                }
            }
        }
    }
    CHECK(seen.size() == 1120u);

    // Ragged counts: distinct orderings must produce distinct keys.
    auto r1 = make_batch(2u, 4u);
    r1.run[0].count = 3u;
    r1.run[1].row = 3u;
    r1.run[1].count = 5u;
    r1.verify = true;
    auto r2 = r1;
    r2.run[0].count = 5u;
    r2.run[1].row = 5u;
    r2.run[1].count = 3u;
    MrFfnKey kr1{}, kr2{}, k_unif{};
    CHECK(make_mr_ffn_key(epoch, r1, valid_stage(), layer_info, kr1) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(epoch, r2, valid_stage(), layer_info, kr2) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(epoch, make_batch(2u, 4u), valid_stage(), layer_info, k_unif) ==
          MrFfnDenyReason::Ok);
    CHECK(!(kr1 == kr2) && !(kr1 == k_unif) && !(kr2 == k_unif));

    // Gap in counts array must fail canonicalization.
    std::array<uint32_t, kMrFfnMaxRuns> gapped{1u, 0u, 1u, 0u, 0u, 0u, 0u, 0u};
    MrFfnKey kg{};
    CHECK(make_mr_ffn_key_from_counts(epoch, gapped, 2u, false, valid_stage(), layer_info, kg) ==
          MrFfnDenyReason::NonContiguous);

    // Verify flag separates identical singleton counts.
    auto plain = make_batch(2u, 1u);
    auto ver = plain;
    ver.verify = true;
    MrFfnKey kp{}, kv{};
    CHECK(make_mr_ffn_key(epoch, plain, valid_stage(), layer_info, kp) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(epoch, ver, valid_stage(), layer_info, kv) == MrFfnDenyReason::Ok);
    CHECK(!(kp == kv));

    // T=64 (dedup max) admitted; T=65 (grouped min) rejected.
    auto b64 = make_batch(8u, 8u);
    MrFfnKey k64{};
    CHECK(make_mr_ffn_key(epoch, b64, valid_stage(), layer_info, k64) == MrFfnDenyReason::Ok);
    auto b65 = b64;
    b65.run[0].count = 9u;
    for (uint32_t i = 1u; i < 8u; ++i) b65.run[i].row += 1u;
    b65.rows = b65.live = b65.original = 65u;
    CHECK(check_mr_ffn_batch(b65) == MrFfnDenyReason::GroupedPath);

    return seen.size();
}

void test_key_field_sensitivity() {
    const MrFfnEpoch epoch{7u, 4u};
    const auto b = make_batch(4u, 2u);
    const auto l = valid_layer();
    const auto base_s = valid_stage(3u, 1u, 0x20000u);
    MrFfnKey base_k{};
    CHECK(make_mr_ffn_key(epoch, b, base_s, l, base_k) == MrFfnDenyReason::Ok);

    auto diff_stage = [&](MrFfnStage s, bool tx_only = false) {
        MrFfnKey k{};
        auto bb = b;
        bb.tier1_requested = s.tier1;
        CHECK(make_mr_ffn_key(epoch, bb, s, l, k) == MrFfnDenyReason::Ok);
        CHECK(!(k == base_k));
        CHECK(k.same_shape_except_tx(base_k) == tx_only);
    };
    { auto s = base_s; s.layer = 4u; diff_stage(s); }
    { auto s = base_s; s.slot = 2u; diff_stage(s); }
    { auto s = base_s; s.tx = 0x20004u; diff_stage(s, true); }
    { auto s = base_s; s.normalized = !s.normalized; diff_stage(s); }
    { auto s = base_s; s.buffer_b = !s.buffer_b; diff_stage(s); }
    { auto s = base_s; s.tier1 = !s.tier1; diff_stage(s); }
    { auto s = base_s; s.u2 = !s.u2; diff_stage(s); }
    { auto s = base_s; s.mapped = !s.mapped; diff_stage(s); }

    MrFfnKey k_gen{}, k_fslots{};
    CHECK(make_mr_ffn_key({8u, 4u}, b, base_s, l, k_gen) == MrFfnDenyReason::Ok);
    CHECK(!(k_gen == base_k) && !k_gen.same_shape_except_tx(base_k));
    CHECK(make_mr_ffn_key({7u, 8u}, b, base_s, l, k_fslots) == MrFfnDenyReason::Ok);
    CHECK(!(k_fslots == base_k) && !k_fslots.same_shape_except_tx(base_k));
}

void test_guards_and_bounds() {
    const MrFfnEpoch epoch{1u, 2u};
    const auto l = valid_layer();
    const auto s = valid_stage();
    const auto ok = make_batch(4u, 4u);
    auto expect_batch = [&](const MrFfnBatch &b, MrFfnDenyReason want) {
        CHECK(check_mr_ffn_batch(b) == want);
        MrFfnKey out{};
        CHECK(make_mr_ffn_key(epoch, b, s, l, out) == want);
    };

    { auto b = ok; b.hip_graphs = false; expect_batch(b, MrFfnDenyReason::Disabled); }
    { auto b = ok; b.multirun_ffn_graphs = false; expect_batch(b, MrFfnDenyReason::Disabled); }
    { auto b = ok; b.cp = true; expect_batch(b, MrFfnDenyReason::CpOn); }
    { auto b = ok; b.pipe = true; expect_batch(b, MrFfnDenyReason::PipeOn); }
    { auto b = ok; b.yoco = true; expect_batch(b, MrFfnDenyReason::YocoActive); }
    { auto b = ok; b.dual = true; expect_batch(b, MrFfnDenyReason::DualOrOrdered); }
    { auto b = ok; b.ordered = true; expect_batch(b, MrFfnDenyReason::DualOrOrdered); }
    { auto b = ok; b.valid_plan = false; expect_batch(b, MrFfnDenyReason::InvalidPlan); }
    { auto b = ok; b.image = true; expect_batch(b, MrFfnDenyReason::ImageRows); }
    { auto b = ok; b.any_nonzero_row_kind = true; expect_batch(b, MrFfnDenyReason::ImageRows); }
    { auto b = ok; b.run[2].kind = 2u; expect_batch(b, MrFfnDenyReason::ImageRows); }
    { auto b = ok; b.spec_replay = true; expect_batch(b, MrFfnDenyReason::SpecReplay); }
    { auto b = ok; b.replicated = false; expect_batch(b, MrFfnDenyReason::NotReplicated); }
    { auto b = ok; b.tier1_requested = true; b.tier1_compiled = false;
      expect_batch(b, MrFfnDenyReason::Tier1Mismatch); }
    { auto b = ok; b.grouped_min = 17u; expect_batch(b, MrFfnDenyReason::BadGroupedMin); }
    { auto b = ok; b.grouped_min = 66u; expect_batch(b, MrFfnDenyReason::BadGroupedMin); }
    { auto b = make_batch(1u, 4u); expect_batch(b, MrFfnDenyReason::BadRuns); }
    { auto b = make_batch(3u, 2u); expect_batch(b, MrFfnDenyReason::BadRuns); }
    { auto b = ok; b.slots = 5u; expect_batch(b, MrFfnDenyReason::BadRuns); }
    { auto b = ok; b.base = 1u; expect_batch(b, MrFfnDenyReason::NonContiguous); }
    { auto b = ok; b.offset = 1u; expect_batch(b, MrFfnDenyReason::NonContiguous); }
    { auto b = ok; b.live = b.rows - 1u; expect_batch(b, MrFfnDenyReason::NonContiguous); }
    { auto b = ok; b.original = b.rows + 1u; expect_batch(b, MrFfnDenyReason::NonContiguous); }
    { auto b = ok; b.run[2].plan_slot = 1u; expect_batch(b, MrFfnDenyReason::NonContiguous); }
    { auto b = ok; b.run[2].row = 7u; expect_batch(b, MrFfnDenyReason::NonContiguous); }
    { auto b = ok; b.run[1].deferred = true; expect_batch(b, MrFfnDenyReason::InvalidPlan); }
    { auto b = ok; b.run[1].pos_matches_processed = false;
      expect_batch(b, MrFfnDenyReason::InvalidPlan); }
    { auto b = ok; b.run[3].has_capture = true; expect_batch(b, MrFfnDenyReason::ActiveCapture); }
    { auto b = ok; b.run[0].prefix_target = 128u; expect_batch(b, MrFfnDenyReason::PrefixAttached); }
    { auto b = ok; b.run[0].prefix_id = 0u; expect_batch(b, MrFfnDenyReason::PrefixAttached); }
    { auto b = ok; b.run[1].active = false; expect_batch(b, MrFfnDenyReason::BadSlot); }
    { auto b = ok; b.run[1].seqslot = -1; expect_batch(b, MrFfnDenyReason::BadSlot); }
    { auto b = ok; b.run[1].seqslot = int(kMrFfnMaxSeqSlots);
      expect_batch(b, MrFfnDenyReason::BadSlot); }
    { auto b = ok; b.run[1].seqslot = b.run[0].seqslot;
      expect_batch(b, MrFfnDenyReason::DuplicateSlotOrSeq); }
    { auto b = ok; b.run[1].seq_id = b.run[0].seq_id;
      expect_batch(b, MrFfnDenyReason::DuplicateSlotOrSeq); }
    { auto b = ok; b.verify = false; expect_batch(b, MrFfnDenyReason::VerifyMismatch); }
    { auto b = ok; b.run[3].count = 10u; b.rows = b.live = b.original = 22u;
      expect_batch(b, MrFfnDenyReason::BadRows); }
    { auto b = ok; b.run[0].count = 0u; expect_batch(b, MrFfnDenyReason::BadRows); }
    { auto b = ok; b.rows = b.live = b.original = 73u; expect_batch(b, MrFfnDenyReason::BadRows); }
    { auto b = ok; b.rows = b.live = b.original = 577u; expect_batch(b, MrFfnDenyReason::BadRows); }
    { auto b = ok; b.rows = b.live = b.original = 4097u; expect_batch(b, MrFfnDenyReason::BadRows); }
    { auto b = ok; b.rows = b.live = b.original = 8193u; expect_batch(b, MrFfnDenyReason::BadRows); }
    { auto b = ok; b.run[0].count = std::numeric_limits<uint32_t>::max();
      expect_batch(b, MrFfnDenyReason::BadRows); }
    { auto b = ok; b.context = 0u; expect_batch(b, MrFfnDenyReason::ContextOverflow); }
    { auto b = ok; b.context = kMrFfnContextMax + 1u;
      expect_batch(b, MrFfnDenyReason::ContextOverflow); }
    { auto b = ok; b.run[0].pos = b.context; expect_batch(b, MrFfnDenyReason::ContextOverflow); }
    { auto b = ok; b.run[0].pos = b.context - b.run[0].count + 1u;
      expect_batch(b, MrFfnDenyReason::ContextOverflow); }
    { auto b = ok; b.run[0].pos = std::numeric_limits<uint32_t>::max();
      expect_batch(b, MrFfnDenyReason::ContextOverflow); }

    // Layer guards (dense / MTP / sharded HC / sharded gate / FP8 gate / missing pointers).
    auto expect_layer = [&](MrFfnLayerInfo bad) {
        CHECK(check_mr_ffn_layer(bad) == MrFfnDenyReason::BadLayer);
        MrFfnKey out{};
        CHECK(make_mr_ffn_key(epoch, ok, s, bad, out) == MrFfnDenyReason::BadLayer);
    };
    { auto x = l; x.hc_ffn_replicated = false; expect_layer(x); }
    { auto x = l; x.hc_ffn_rows = 8u; expect_layer(x); }
    { auto x = l; x.gate_replicated = false; expect_layer(x); }
    { auto x = l; x.gate_is_fp8 = true; expect_layer(x); }
    { auto x = l; x.experts_count = 0u; expect_layer(x); }
    { auto x = l; x.experts_count = 128u; expect_layer(x); }
    { auto x = l; x.moe_topk = 3u; expect_layer(x); }
    { auto x = l; x.has_experts_dev = false; expect_layer(x); }
    { auto x = l; x.has_gate_bias = false; expect_layer(x); }

    // Stage and epoch guards.
    MrFfnKey out{};
    { auto st = s; st.ffn = false;
      CHECK(make_mr_ffn_key(epoch, ok, st, l, out) == MrFfnDenyReason::NotFfnStage); }
    { auto st = s; st.engram_in_stage = true;
      CHECK(make_mr_ffn_key(epoch, ok, st, l, out) == MrFfnDenyReason::EngramInStage); }
    { auto st = s; st.buffer_valid = false;
      CHECK(make_mr_ffn_key(epoch, ok, st, l, out) == MrFfnDenyReason::BadBuffer); }
    { auto st = s; st.layer = kMrFfnLayers;
      CHECK(make_mr_ffn_key(epoch, ok, st, l, out) == MrFfnDenyReason::BadLayer); }
    { auto st = s; st.slot = epoch.fabric_slots;
      CHECK(make_mr_ffn_key(epoch, ok, st, l, out) == MrFfnDenyReason::BadSlot); }
    { auto st = s; st.tx = 0u;
      CHECK(make_mr_ffn_key(epoch, ok, st, l, out) == MrFfnDenyReason::BadTx); }
    { auto st = s; st.tier1 = true;
      CHECK(make_mr_ffn_key(epoch, ok, st, l, out) == MrFfnDenyReason::Tier1Mismatch); }
    CHECK(make_mr_ffn_key({0u, 2u}, ok, s, l, out) == MrFfnDenyReason::BadEpoch);
    CHECK(make_mr_ffn_key({1u, 0u}, ok, s, l, out) == MrFfnDenyReason::BadEpoch);
    CHECK(make_mr_ffn_key({1u, kMrFfnMaxFabricSlots + 1u}, ok, s, l, out) ==
          MrFfnDenyReason::BadEpoch);
}

void test_table_lifecycle_and_leaks() {
    Tracker tr;
    auto destroy = [&](FakeExec &e) { return tr.destroy(e); };

    // Invalid tables fail closed.
    MrFfnTable<FakeExec> bad0({0u, 2u});
    CHECK(!bad0.enabled() && bad0.capacity() == 0u);
    MrFfnTable<FakeExec> bad1({1u, 0u});
    CHECK(!bad1.enabled() && bad1.capacity() == 0u);
    MrFfnTable<FakeExec> bad2({1u, kMrFfnMaxFabricSlots + 1u});
    CHECK(!bad2.enabled() && bad2.capacity() == 0u);

    const MrFfnEpoch e1{1u, 2u};
    const auto l = valid_layer();
    MrFfnTable<FakeExec> max_tbl({1u, kMrFfnMaxFabricSlots});
    CHECK(max_tbl.enabled() && max_tbl.capacity() == size_t(kMrFfnMaxFabricSlots) * kMrFfnLayers);

    MrFfnTable<FakeExec> tbl(e1);
    CHECK(tbl.enabled() && tbl.capacity() == 80u && tbl.executable_count() == 0u);

    MrFfnKey k_a{}, k_a_tx{}, k_b{}, k_slot1{}, k_e2{};
    CHECK(make_mr_ffn_key(e1, make_batch(2u, 2u), valid_stage(0u, 0u, 0x10000u), l, k_a) ==
          MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(e1, make_batch(2u, 2u), valid_stage(0u, 0u, 0x10008u), l, k_a_tx) ==
          MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(e1, make_batch(4u, 2u), valid_stage(0u, 0u, 0x10000u), l, k_b) ==
          MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(e1, make_batch(2u, 2u), valid_stage(0u, 1u, 0x20000u), l, k_slot1) ==
          MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key({2u, 2u}, make_batch(2u, 2u), valid_stage(0u, 0u, 0x10000u), l, k_e2) ==
          MrFfnDenyReason::Ok);

    // Cold -> warm -> tx-mismatch check -> capture -> re-entry guard -> publish -> hit.
    CHECK(tbl.lookup(k_a).action == MrFfnLookup::MissCold);
    CHECK(tbl.warm_after_fence(k_a));
    CHECK(!tbl.warm_after_fence(k_a));
    CHECK(tbl.lookup(k_a_tx).action == MrFfnLookup::TxMismatch);
    CHECK(tbl.lookup(k_b).action == MrFfnLookup::MissConflict);
    auto cap = tbl.lookup(k_a);
    CHECK(cap.action == MrFfnLookup::Capture && cap.exec != nullptr);
    CHECK(tbl.lookup(k_a).action == MrFfnLookup::Invalid);
    tr.create(*cap.exec, k_a.tx());
    CHECK(tbl.publish_capture(k_a));
    CHECK(tbl.executable_count() == 1u && tr.live() == 1u);
    CHECK(tbl.lookup(k_a).action == MrFfnLookup::Hit);
    CHECK(tbl.lookup(k_a_tx).action == MrFfnLookup::TxMismatch);
    CHECK(tbl.lookup(k_b).action == MrFfnLookup::MissConflict);
    CHECK(tr.live() == 1u);

    // Alternate slot is completely isolated.
    CHECK(tbl.lookup(k_slot1).action == MrFfnLookup::MissCold);
    CHECK(tbl.warm_after_fence(k_slot1));
    auto cap1 = tbl.lookup(k_slot1);
    CHECK(cap1.action == MrFfnLookup::Capture && cap1.exec != nullptr);
    tr.create(*cap1.exec, k_slot1.tx());
    CHECK(tbl.publish_capture(k_slot1));
    CHECK(tbl.executable_count() == 2u && tr.live() == 2u);

    // Old/foreign epoch key rejected.
    CHECK(tbl.lookup(k_e2).action == MrFfnLookup::Invalid);
    CHECK(!tbl.warm_after_fence(k_e2));

    // Abort capture returns cell to Empty and destroys handle cleanly.
    MrFfnKey k_abort{};
    CHECK(make_mr_ffn_key(e1, make_batch(2u, 2u), valid_stage(1u, 0u, 0x10000u), l, k_abort) ==
          MrFfnDenyReason::Ok);
    CHECK(tbl.warm_after_fence(k_abort));
    auto cap_ab = tbl.lookup(k_abort);
    CHECK(cap_ab.action == MrFfnLookup::Capture);
    tr.create(*cap_ab.exec, k_abort.tx());
    CHECK(tbl.abort_capture(k_abort, destroy));
    CHECK(tr.live() == 2u && tbl.executable_count() == 2u);
    CHECK(tbl.lookup(k_abort).action == MrFfnLookup::MissCold);

    // Replay failure from Ready decrements count and destroys handle.
    CHECK(tbl.record_replay_failure(k_a, destroy));
    CHECK(tbl.executable_count() == 1u && tr.live() == 1u);
    CHECK(tbl.lookup(k_a).action == MrFfnLookup::MissCold);

    // Fill all 80 cells across 40 layers x 2 fabric slots, then invalidate_after_fence.
    CHECK(tbl.invalidate_after_fence({2u, 2u}, destroy));
    CHECK(tbl.executable_count() == 0u && tr.live() == 0u);
    CHECK(tbl.lookup(k_slot1).action == MrFfnLookup::Invalid);

    const MrFfnEpoch e2{2u, 2u};
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        for (uint32_t layer = 0u; layer < kMrFfnLayers; ++layer) {
            MrFfnKey k{};
            CHECK(make_mr_ffn_key(e2, make_batch(2u, 2u),
                                  valid_stage(layer, slot, 0x10000u + slot * 0x1000u), l,
                                  k) == MrFfnDenyReason::Ok);
            CHECK(tbl.lookup(k).action == MrFfnLookup::MissCold);
            CHECK(tbl.warm_after_fence(k));
            auto c = tbl.lookup(k);
            CHECK(c.action == MrFfnLookup::Capture);
            tr.create(*c.exec, k.tx());
            CHECK(tbl.publish_capture(k));
        }
    }
    CHECK(tbl.executable_count() == 80u && tr.live() == 80u);

    // Teardown via destroy_all frees all 80 handles with zero leaks.
    CHECK(tbl.destroy_all(destroy));
    CHECK(!tbl.enabled() && tbl.executable_count() == 0u && tr.live() == 0u);
    CHECK(tr.created == tr.destroyed);

    // Failed purge (non-monotonic epoch or destroy error) must leave admission disabled.
    MrFfnTable<FakeExec> tbl2({5u, 2u});
    MrFfnKey k5{};
    CHECK(make_mr_ffn_key({5u, 2u}, make_batch(2u, 1u), valid_stage(0u, 0u, 0x30000u), l, k5) ==
          MrFfnDenyReason::Ok);
    CHECK(tbl2.warm_after_fence(k5));
    auto c5 = tbl2.lookup(k5);
    tr.create(*c5.exec, k5.tx());
    CHECK(tbl2.publish_capture(k5));
    CHECK(!tbl2.invalidate_after_fence({5u, 2u}, destroy));
    CHECK(!tbl2.enabled() && tr.live() == 0u);

    MrFfnTable<FakeExec> tbl3({6u, 2u});
    MrFfnKey k6{};
    CHECK(make_mr_ffn_key({6u, 2u}, make_batch(2u, 1u), valid_stage(0u, 0u, 0x30000u), l, k6) ==
          MrFfnDenyReason::Ok);
    CHECK(tbl3.warm_after_fence(k6));
    auto c6 = tbl3.lookup(k6);
    tr.create(*c6.exec, k6.tx());
    CHECK(tbl3.publish_capture(k6));
    tr.fail_destroy = true;
    CHECK(!tbl3.invalidate_after_fence({7u, 2u}, destroy));
    CHECK(!tbl3.enabled() && tr.live() == 0u);
    tr.fail_destroy = false;
    CHECK(tbl3.lookup(k6).action == MrFfnLookup::Disabled);

    // Verify stats counters are coherent.
    const auto &st = tbl.stats();
    CHECK(st.hits == 1u);
    CHECK(st.captures == 82u);
    CHECK(st.miss_conflict == 2u);
    CHECK(st.proto_tx_mismatch == 2u);
    CHECK(st.capture_failures == 1u);
    CHECK(st.replay_failures == 1u);
    CHECK(st.purges == 1u);
}

} // namespace

int main() {
    test_moe_modes();
    const size_t distinct = test_key_uniqueness_and_canonicalization();
    test_key_field_sensitivity();
    test_guards_and_bounds();
    test_table_lifecycle_and_leaks();
    std::printf("PASS a22_multirun_ffn_host: %zu distinct keys, all guards & lifecycle checks OK\n",
                distinct);
    return 0;
}
