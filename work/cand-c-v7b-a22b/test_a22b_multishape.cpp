#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "dspine2_save_batch.hpp"
#include "multirun_ffn_graph.hpp"

namespace {

using namespace hmrt;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char *expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct FakeExec {
    uint64_t id = 0;
    bool live = false;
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

MrFfnStage valid_stage(uint32_t layer = 0u, uint32_t slot = 0u, uintptr_t tx = 0x1000u) {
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
        .u2 = false,
        .mapped = true,
    };
}

MrFfnBatch make_batch(std::initializer_list<uint32_t> counts, bool verify = true) {
    MrFfnBatch b{};
    b.valid_plan = true;
    b.hip_graphs = true;
    b.multirun_ffn_graphs = true;
    b.replicated = true;
    b.verify = verify;
    b.context = kMrFfnContextMax;
    b.grouped_min = kMrFfnGroupedMin;
    uint32_t row = 0u;
    uint32_t idx = 0u;
    for (uint32_t c : counts) {
        if (idx < kMrFfnMaxRuns) {
            b.run[idx] = MrFfnRun{
                .plan_slot = idx,
                .row = row,
                .count = c,
                .pos = 16u + idx,
                .seq_id = 100u + idx,
                .seqslot = static_cast<int>(idx),
                .kind = 0u,
                .active = true,
                .deferred = false,
                .has_capture = false,
                .pos_matches_processed = true,
                .prefix_target = 0u,
                .prefix_id = kMrFfnNoPrefix,
            };
        }
        row += c;
        ++idx;
    }
    b.runs = idx;
    b.slots = idx;
    b.rows = row;
    b.live = row;
    b.original = row;
    return b;
}

template <class Table>
bool warm_and_capture(Table &tbl, const MrFfnKey &k, uint64_t &next_id) {
    auto r1 = tbl.lookup(k);
    if (r1.action != MrFfnLookup::MissCold) return false;
    if (!tbl.warm_after_fence(k)) return false;
    auto r2 = tbl.lookup(k);
    if (r2.action != MrFfnLookup::Capture || !r2.exec) return false;
    r2.exec->id = ++next_id;
    r2.exec->live = true;
    return tbl.publish_capture(k);
}

void test_env_parsers() {
    uint32_t mode = 99u;
    CHECK(parse_mr_ffn_mode(nullptr, mode) && mode == 0u);
    CHECK(parse_mr_ffn_mode("0", mode) && mode == 0u);
    CHECK(parse_mr_ffn_mode("1", mode) && mode == 1u);
    CHECK(parse_mr_ffn_mode("2", mode) && mode == 2u);
    for (const char *bad : {"", "3", "-1", "01", "02", "+1", " 2", "2 ", "true", "0x2", "2\n"}) {
        mode = 77u;
        CHECK(!parse_mr_ffn_mode(bad, mode));
        CHECK(mode == 77u);
    }

    bool telem = true;
    CHECK(dspine2_save_batch::parse_bool_flag(nullptr, telem) && !telem);
    CHECK(dspine2_save_batch::parse_bool_flag("0", telem) && !telem);
    CHECK(dspine2_save_batch::parse_bool_flag("1", telem) && telem);
    for (const char *bad : {"", "2", "-1", "01", "+1", "1 ", "true", "0x1"}) {
        CHECK(!dspine2_save_batch::parse_bool_flag(bad, telem));
    }
}

void test_constructor_bounds_and_off_mode() {
    CHECK(kMrFfnMaxRowShapes == 24u);
    CHECK(kMrFfnMaxRowShapes <= 32u);
    CHECK(kMrFfnMaxRowShapes <= 127u);

    MrFfnEpoch ep{1u, 8u};
    MrFfnTable<FakeExec> off_tbl(ep, MrFfnMode::Off);
    CHECK(!off_tbl.enabled());
    CHECK(off_tbl.mode() == MrFfnMode::Off);
    CHECK(off_tbl.capacity() == 0u);
    CHECK(off_tbl.distinct_shapes() == 0u);

    MrFfnTable<FakeExec> zero_shapes(ep, MrFfnMode::RowKeyed, 0u);
    CHECK(!zero_shapes.enabled());

    MrFfnTable<FakeExec> over_shapes(ep, MrFfnMode::RowKeyed, kMrFfnMaxRowShapes + 1u);
    CHECK(!over_shapes.enabled());

    MrFfnTable<FakeExec> bad_ep(MrFfnEpoch{0u, 8u}, MrFfnMode::RowKeyed);
    CHECK(!bad_ep.enabled());

    MrFfnTable<FakeExec> too_many_slots(MrFfnEpoch{1u, kMrFfnMaxFabricSlots + 1u},
                                        MrFfnMode::RowKeyed);
    CHECK(!too_many_slots.enabled());

    auto b = make_batch({5u, 5u});
    CHECK(check_mr_ffn_batch(b, MrFfnMode::Off) == MrFfnDenyReason::Disabled);
    MrFfnKey key{};
    CHECK(make_mr_ffn_key(ep, b, valid_stage(), valid_layer(), key, MrFfnMode::Off) ==
          MrFfnDenyReason::Disabled);
}

void test_mode1_legacy_reproduces_conflict_bug() {
    MrFfnEpoch ep{1u, 8u};
    auto layer = valid_layer();
    auto st0 = valid_stage(0u, 0u, 0x1000u);
    MrFfnTable<FakeExec> tbl(ep);
    CHECK(tbl.enabled());
    CHECK(tbl.mode() == MrFfnMode::Legacy);
    CHECK(tbl.max_shapes() == 1u);
    CHECK(tbl.capacity() == 8u * kMrFfnLayers);
    CHECK(tbl.distinct_shapes() == 0u);

    MrFfnKey k55{}, k64{}, k54{}, ks4{}, ks8{}, k55_noverify{}, k55_badtx{}, k3{};
    auto b55 = make_batch({5u, 5u}, true);
    auto b64 = make_batch({6u, 4u}, true);
    auto b54 = make_batch({5u, 4u}, true);
    auto bs4 = make_batch({1u, 1u, 1u, 1u}, false);
    auto bs8 = make_batch({1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u}, false);
    auto b55_nv = make_batch({1u, 1u}, false);
    auto b3 = make_batch({5u, 4u, 1u}, true);

    CHECK(check_mr_ffn_batch(b55) == MrFfnDenyReason::Ok);
    CHECK(check_mr_ffn_batch(b3) == MrFfnDenyReason::BadRuns);
    CHECK(check_mr_ffn_batch(make_batch({1u, 1u, 1u, 1u, 1u}, false)) ==
          MrFfnDenyReason::BadRuns);
    CHECK(check_mr_ffn_batch(make_batch({1u, 1u, 1u, 1u, 1u, 1u}, false)) ==
          MrFfnDenyReason::BadRuns);
    CHECK(check_mr_ffn_batch(make_batch({1u, 1u, 1u, 1u, 1u, 1u, 1u}, false)) ==
          MrFfnDenyReason::BadRuns);

    CHECK(make_mr_ffn_key(ep, b55, st0, layer, k55) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, b64, st0, layer, k64) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, b54, st0, layer, k54) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, bs4, st0, layer, ks4) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, bs8, st0, layer, ks8) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, b55_nv, st0, layer, k55_noverify) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, b3, st0, layer, k3) == MrFfnDenyReason::BadRuns);
    CHECK(make_mr_ffn_key(ep, b55, valid_stage(0u, 0u, 0x2000u), layer, k55_badtx) ==
          MrFfnDenyReason::Ok);

    uint64_t next_id = 0u;
    CHECK(warm_and_capture(tbl, k55, next_id));
    CHECK(tbl.lookup(k55).action == MrFfnLookup::Hit);
    CHECK(tbl.distinct_shapes() == 1u);

    CHECK(tbl.lookup(k64).action == MrFfnLookup::MissConflict);
    CHECK(tbl.lookup(k54).action == MrFfnLookup::MissConflict);
    CHECK(tbl.lookup(ks4).action == MrFfnLookup::MissConflict);
    CHECK(tbl.lookup(ks8).action == MrFfnLookup::MissConflict);
    CHECK(tbl.lookup(k55_noverify).action == MrFfnLookup::MissConflict);
    CHECK(tbl.lookup(k55_badtx).action == MrFfnLookup::TxMismatch);
    CHECK(tbl.stats().miss_conflict == 5u);
    CHECK(tbl.stats().proto_tx_mismatch == 1u);

    MrFfnKey k_other_slot{};
    CHECK(make_mr_ffn_key(ep, bs4, valid_stage(0u, 1u, 0x1100u), layer, k_other_slot) ==
          MrFfnDenyReason::Ok);
    CHECK(warm_and_capture(tbl, k_other_slot, next_id));
    CHECK(tbl.distinct_shapes() == 2u);

    std::size_t destroyed = 0u;
    CHECK(tbl.destroy_all([&](FakeExec &g) {
        CHECK(g.live);
        g.live = false;
        ++destroyed;
        return true;
    }));
    CHECK(destroyed == 2u);
    CHECK(tbl.executable_count() == 0u);
    CHECK(tbl.distinct_shapes() == 0u);
}

void test_mode2_canonical_row_key_and_runs_2_to_8() {
    MrFfnEpoch ep{1u, 8u};
    auto layer = valid_layer();
    auto st0 = valid_stage(0u, 0u, 0x1000u);
    MrFfnTable<FakeExec> tbl(ep, MrFfnMode::RowKeyed);
    CHECK(tbl.enabled());
    CHECK(tbl.mode() == MrFfnMode::RowKeyed);
    CHECK(tbl.max_shapes() == kMrFfnMaxRowShapes);
    CHECK(tbl.capacity() == 8u * kMrFfnLayers * kMrFfnMaxRowShapes);

    MrFfnKey k_base{};
    auto b55 = make_batch({5u, 5u}, true);
    CHECK(check_mr_ffn_batch(b55, MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, b55, st0, layer, k_base, MrFfnMode::RowKeyed) ==
          MrFfnDenyReason::Ok);

    uint64_t next_id = 0u;
    CHECK(warm_and_capture(tbl, k_base, next_id));
    CHECK(tbl.distinct_shapes() == 1u);
    CHECK(tbl.executable_count() == 1u);

    const std::vector<MrFfnBatch> same_rows_10 = {
        make_batch({5u, 5u}, true),
        make_batch({6u, 4u}, true),
        make_batch({5u, 4u, 1u}, true),
        make_batch({4u, 3u, 2u, 1u}, true),
        make_batch({2u, 2u, 2u, 2u, 2u}, true),
        make_batch({3u, 2u, 2u, 1u, 1u, 1u}, true),
        make_batch({4u, 1u, 1u, 1u, 1u, 1u, 1u}, true),
        make_batch({1u, 1u, 1u, 1u, 1u, 1u, 1u, 3u}, true),
    };
    for (const auto &b : same_rows_10) {
        CHECK(check_mr_ffn_batch(b, MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
        MrFfnKey k{};
        CHECK(make_mr_ffn_key(ep, b, st0, layer, k, MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
        auto res = tbl.lookup(k);
        CHECK(res.action == MrFfnLookup::Hit);
        CHECK(res.exec && res.exec->live && res.exec->id == 1u);
    }
    CHECK(tbl.stats().hits == same_rows_10.size());
    CHECK(tbl.stats().miss_conflict == 0u);

    // verify=false and verify=true share the exact same canonical rows=4 exec.
    MrFfnKey k4_plain{}, k4_22{}, k4_121{}, k4_31{};
    CHECK(make_mr_ffn_key(ep, make_batch({1u, 1u, 1u, 1u}, false), st0, layer, k4_plain,
                          MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, make_batch({2u, 2u}, true), st0, layer, k4_22,
                          MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, make_batch({1u, 2u, 1u}, true), st0, layer, k4_121,
                          MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key(ep, make_batch({3u, 1u}, true), st0, layer, k4_31,
                          MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
    CHECK(warm_and_capture(tbl, k4_plain, next_id));
    CHECK(tbl.lookup(k4_22).action == MrFfnLookup::Hit);
    CHECK(tbl.lookup(k4_121).action == MrFfnLookup::Hit);
    CHECK(tbl.lookup(k4_31).action == MrFfnLookup::Hit);
    CHECK(tbl.distinct_shapes() == 2u);

    // TxMismatch triggers even when counts_ differ for the same canonical rows=10.
    MrFfnKey k10_bad_tx{};
    CHECK(make_mr_ffn_key(ep, make_batch({6u, 4u}, true), valid_stage(0u, 0u, 0x9999u), layer,
                          k10_bad_tx, MrFfnMode::RowKeyed) == MrFfnDenyReason::Ok);
    CHECK(tbl.lookup(k10_bad_tx).action == MrFfnLookup::TxMismatch);
    CHECK(tbl.stats().proto_tx_mismatch == 1u);

    // Intra-rows flag differences produce MissConflict (not TxMismatch, no eviction).
    for (int field = 0; field < 5; ++field) {
        auto s = st0;
        if (field == 0) s.normalized = !s.normalized;
        if (field == 1) s.buffer_b = !s.buffer_b;
        if (field == 2) s.tier1 = !s.tier1;
        if (field == 3) s.u2 = !s.u2;
        if (field == 4) s.mapped = !s.mapped;
        MrFfnKey kf{};
        CHECK(make_mr_ffn_key_from_rows(ep, 10u, s, layer, kf) == MrFfnDenyReason::Ok);
        CHECK(tbl.lookup(kf).action == MrFfnLookup::MissConflict);
        CHECK(!tbl.warm_after_fence(kf));
    }
    CHECK(tbl.lookup(k_base).action == MrFfnLookup::Hit);
    CHECK(tbl.stats().miss_conflict == 5u);
    CHECK(tbl.stats().proto_tx_mismatch == 1u);

    CHECK(tbl.destroy_all([](FakeExec &g) {
        g.live = false;
        return true;
    }));
}

void test_mode2_s2_s4_s8_all_layers_and_rows_2_to_64() {
    MrFfnEpoch ep{1u, 4u};
    auto layer = valid_layer();
    MrFfnTable<FakeExec> tbl(ep, MrFfnMode::RowKeyed);
    uint64_t next_id = 0u;

    const std::vector<MrFfnBatch> shapes = {
        make_batch({5u, 5u}, true),                          // S=2 rows=10
        make_batch({5u, 4u}, true),                          // S=2 rows=9
        make_batch({5u, 4u, 1u}, true),                      // S=3 rows=10 (shares rows=10)
        make_batch({1u, 1u, 1u, 1u}, false),                 // S=4 rows=4
        make_batch({4u, 4u, 4u, 4u}, true),                  // S=4 rows=16
        make_batch({2u, 2u, 2u, 2u, 2u}, true),              // S=5 rows=10 (shares rows=10)
        make_batch({3u, 3u, 3u, 3u, 3u, 3u}, true),          // S=6 rows=18
        make_batch({4u, 4u, 4u, 4u, 4u, 4u, 4u}, true),      // S=7 rows=28
        make_batch({1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u}, false), // S=8 rows=8
        make_batch({8u, 8u, 8u, 8u, 8u, 8u, 8u, 8u}, true),  // S=8 rows=64
    };
    const uint64_t expected_distinct = 8u; // 10, 9, 4, 16, 18, 28, 8, 64

    for (uint32_t slot = 0u; slot < 4u; ++slot) {
        const uintptr_t tx = 0x10000u + slot * 0x1000u;
        for (uint32_t l = 0u; l < kMrFfnLayers; ++l) {
            auto st = valid_stage(l, slot, tx);
            for (const auto &b : shapes) {
                MrFfnKey k{};
                CHECK(make_mr_ffn_key(ep, b, st, layer, k, MrFfnMode::RowKeyed) ==
                      MrFfnDenyReason::Ok);
                auto res = tbl.lookup(k);
                if (res.action == MrFfnLookup::MissCold) {
                    CHECK(tbl.warm_after_fence(k));
                    auto cap = tbl.lookup(k);
                    CHECK(cap.action == MrFfnLookup::Capture);
                    cap.exec->id = ++next_id;
                    cap.exec->live = true;
                    CHECK(tbl.publish_capture(k));
                } else {
                    CHECK(res.action == MrFfnLookup::Hit);
                }
            }
        }
    }
    CHECK(tbl.distinct_shapes() == expected_distinct);
    CHECK(tbl.executable_count() == 4u * kMrFfnLayers * expected_distinct);
    CHECK(tbl.stats().miss_conflict == 0u);

    const uint64_t hits_before = tbl.stats().hits;
    for (uint32_t slot = 0u; slot < 4u; ++slot) {
        const uintptr_t tx = 0x10000u + slot * 0x1000u;
        for (uint32_t l = 0u; l < kMrFfnLayers; ++l) {
            auto st = valid_stage(l, slot, tx);
            for (const auto &b : shapes) {
                MrFfnKey k{};
                CHECK(make_mr_ffn_key(ep, b, st, layer, k, MrFfnMode::RowKeyed) ==
                      MrFfnDenyReason::Ok);
                CHECK(tbl.lookup(k).action == MrFfnLookup::Hit);
            }
        }
    }
    CHECK(tbl.stats().hits - hits_before == 4u * kMrFfnLayers * shapes.size());

    // Sweep every rows value in [2, 64] across epoch resets of <= kMrFfnMaxRowShapes.
    uint64_t epoch_gen = 2u;
    for (uint32_t start = 2u; start < kMrFfnGroupedMin; start += kMrFfnMaxRowShapes) {
        const uint32_t end = std::min(start + kMrFfnMaxRowShapes, kMrFfnGroupedMin);
        CHECK(tbl.invalidate_after_fence(MrFfnEpoch{epoch_gen++, 4u}, [](FakeExec &g) {
            g.live = false;
            return true;
        }));
        CHECK(tbl.distinct_shapes() == 0u);
        for (uint32_t rows = start; rows < end; ++rows) {
            MrFfnKey k{};
            CHECK(make_mr_ffn_key_from_rows(tbl.epoch(), rows, valid_stage(0u, 0u, 0x20000u),
                                            layer, k) == MrFfnDenyReason::Ok);
            CHECK(warm_and_capture(tbl, k, next_id));
            CHECK(tbl.lookup(k).action == MrFfnLookup::Hit);
        }
        CHECK(tbl.distinct_shapes() == end - start);
    }

    CHECK(tbl.destroy_all([](FakeExec &g) {
        g.live = false;
        return true;
    }));
}

void test_mode2_hard_shape_bound_no_eviction() {
    MrFfnEpoch ep{1u, 4u};
    auto layer = valid_layer();
    auto st = valid_stage(3u, 1u, 0x4000u);
    MrFfnTable<FakeExec> tbl(ep, MrFfnMode::RowKeyed);
    uint64_t next_id = 0u;

    std::vector<MrFfnKey> admitted;
    for (uint32_t rows = 2u; rows < 2u + kMrFfnMaxRowShapes; ++rows) {
        MrFfnKey k{};
        CHECK(make_mr_ffn_key_from_rows(ep, rows, st, layer, k) == MrFfnDenyReason::Ok);
        CHECK(warm_and_capture(tbl, k, next_id));
        admitted.push_back(k);
    }
    CHECK(tbl.distinct_shapes() == kMrFfnMaxRowShapes);
    CHECK(tbl.executable_count() == kMrFfnMaxRowShapes);

    // 25th distinct shape gets deterministic MissConflict without evicting existing execs.
    MrFfnKey overflow{};
    CHECK(make_mr_ffn_key_from_rows(ep, 2u + kMrFfnMaxRowShapes, st, layer, overflow) ==
          MrFfnDenyReason::Ok);
    CHECK(tbl.lookup(overflow).action == MrFfnLookup::MissConflict);
    CHECK(!tbl.warm_after_fence(overflow));
    CHECK(tbl.stats().miss_conflict == 1u);
    CHECK(tbl.distinct_shapes() == kMrFfnMaxRowShapes);
    CHECK(tbl.executable_count() == kMrFfnMaxRowShapes);

    for (std::size_t i = 0; i < admitted.size(); ++i) {
        auto res = tbl.lookup(admitted[i]);
        CHECK(res.action == MrFfnLookup::Hit);
        CHECK(res.exec && res.exec->live && res.exec->id == i + 1u);
    }

    // After fenced epoch invalidation, previously blocked shape admits cleanly.
    std::size_t destroyed = 0u;
    CHECK(tbl.invalidate_after_fence(MrFfnEpoch{2u, 4u}, [&](FakeExec &g) {
        CHECK(g.live);
        g.live = false;
        ++destroyed;
        return true;
    }));
    CHECK(destroyed == kMrFfnMaxRowShapes);
    CHECK(tbl.distinct_shapes() == 0u);
    CHECK(tbl.executable_count() == 0u);
    MrFfnKey overflow_ep2{};
    CHECK(make_mr_ffn_key_from_rows(tbl.epoch(), 2u + kMrFfnMaxRowShapes, st, layer,
                                    overflow_ep2) == MrFfnDenyReason::Ok);
    CHECK(warm_and_capture(tbl, overflow_ep2, next_id));
    CHECK(tbl.lookup(overflow_ep2).action == MrFfnLookup::Hit);

    // Configurable smaller bound works identically.
    MrFfnTable<FakeExec> small_tbl(ep, MrFfnMode::RowKeyed, 3u);
    CHECK(small_tbl.enabled() && small_tbl.max_shapes() == 3u);
    CHECK(small_tbl.capacity() == 4u * kMrFfnLayers * 3u);
    for (uint32_t rows : {4u, 8u, 12u}) {
        MrFfnKey k{};
        CHECK(make_mr_ffn_key_from_rows(ep, rows, st, layer, k) == MrFfnDenyReason::Ok);
        CHECK(warm_and_capture(small_tbl, k, next_id));
    }
    MrFfnKey fourth{};
    CHECK(make_mr_ffn_key_from_rows(ep, 16u, st, layer, fourth) == MrFfnDenyReason::Ok);
    CHECK(small_tbl.lookup(fourth).action == MrFfnLookup::MissConflict);
    CHECK(!small_tbl.warm_after_fence(fourth));

    CHECK(tbl.destroy_all([](FakeExec &g) { g.live = false; return true; }));
    CHECK(small_tbl.destroy_all([](FakeExec &g) { g.live = false; return true; }));
}

void test_mode2_safety_and_cross_mode_guards() {
    MrFfnEpoch ep{5u, 8u};
    auto layer = valid_layer();
    auto st = valid_stage(1u, 2u, 0x5000u);

    auto check_deny = [](MrFfnBatch b, MrFfnDenyReason expected, int line) {
        check(check_mr_ffn_batch(b, MrFfnMode::RowKeyed) == expected, "batch deny mismatch", line);
    };

    { auto b = make_batch({5u, 5u}); b.hip_graphs = false; check_deny(b, MrFfnDenyReason::Disabled, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.multirun_ffn_graphs = false; check_deny(b, MrFfnDenyReason::Disabled, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.cp = true; check_deny(b, MrFfnDenyReason::CpOn, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.pipe = true; check_deny(b, MrFfnDenyReason::PipeOn, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.yoco = true; check_deny(b, MrFfnDenyReason::YocoActive, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.dual = true; check_deny(b, MrFfnDenyReason::DualOrOrdered, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.ordered = true; check_deny(b, MrFfnDenyReason::DualOrOrdered, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.valid_plan = false; check_deny(b, MrFfnDenyReason::InvalidPlan, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.image = true; check_deny(b, MrFfnDenyReason::ImageRows, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.any_nonzero_row_kind = true; check_deny(b, MrFfnDenyReason::ImageRows, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[0].kind = 1u; check_deny(b, MrFfnDenyReason::ImageRows, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.spec_replay = true; check_deny(b, MrFfnDenyReason::SpecReplay, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.replicated = false; check_deny(b, MrFfnDenyReason::NotReplicated, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.tier1_requested = true; b.tier1_compiled = false; check_deny(b, MrFfnDenyReason::Tier1Mismatch, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.grouped_min = 64u; check_deny(b, MrFfnDenyReason::BadGroupedMin, __LINE__); }
    { auto b = make_batch({9u, 9u, 9u, 9u, 9u, 9u, 9u, 2u}); check_deny(b, MrFfnDenyReason::GroupedPath, __LINE__); }
    { auto b = make_batch({9u, 9u, 9u, 9u, 9u, 9u, 9u, 9u}); check_deny(b, MrFfnDenyReason::GroupedPath, __LINE__); }
    { auto b = make_batch({1u}); check_deny(b, MrFfnDenyReason::BadRuns, __LINE__); }
    { auto b = make_batch({1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u}); check_deny(b, MrFfnDenyReason::BadRuns, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.slots = 3u; check_deny(b, MrFfnDenyReason::BadRuns, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.base = 1u; check_deny(b, MrFfnDenyReason::NonContiguous, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.offset = 1u; check_deny(b, MrFfnDenyReason::NonContiguous, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.live = 9u; check_deny(b, MrFfnDenyReason::NonContiguous, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.original = 9u; check_deny(b, MrFfnDenyReason::NonContiguous, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[1].row = 6u; check_deny(b, MrFfnDenyReason::NonContiguous, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[0].deferred = true; check_deny(b, MrFfnDenyReason::InvalidPlan, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[0].pos_matches_processed = false; check_deny(b, MrFfnDenyReason::InvalidPlan, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[1].has_capture = true; check_deny(b, MrFfnDenyReason::ActiveCapture, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[0].prefix_target = 1u; check_deny(b, MrFfnDenyReason::PrefixAttached, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[1].prefix_id = 0u; check_deny(b, MrFfnDenyReason::PrefixAttached, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[0].seqslot = -1; check_deny(b, MrFfnDenyReason::BadSlot, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[0].active = false; check_deny(b, MrFfnDenyReason::BadSlot, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[1].seqslot = b.run[0].seqslot; check_deny(b, MrFfnDenyReason::DuplicateSlotOrSeq, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[1].seq_id = b.run[0].seq_id; check_deny(b, MrFfnDenyReason::DuplicateSlotOrSeq, __LINE__); }
    { auto b = make_batch({5u, 5u}, false); check_deny(b, MrFfnDenyReason::VerifyMismatch, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.run[0].pos = kMrFfnContextMax - 4u; check_deny(b, MrFfnDenyReason::ContextOverflow, __LINE__); }
    { auto b = make_batch({10u, 1u}); check_deny(b, MrFfnDenyReason::BadRows, __LINE__); }
    { auto b = make_batch({0u, 2u}); check_deny(b, MrFfnDenyReason::BadRows, __LINE__); }
    { auto b = make_batch({5u, 5u}); b.rows = 11u; b.live = 11u; b.original = 11u; check_deny(b, MrFfnDenyReason::BadRows, __LINE__); }

    MrFfnKey key{};
    CHECK(make_mr_ffn_key_from_rows(ep, 1u, st, layer, key) == MrFfnDenyReason::BadRows);
    CHECK(make_mr_ffn_key_from_rows(ep, 65u, st, layer, key) == MrFfnDenyReason::GroupedPath);
    CHECK(make_mr_ffn_key_from_rows(ep, 72u, st, layer, key) == MrFfnDenyReason::GroupedPath);
    CHECK(make_mr_ffn_key_from_rows(ep, 73u, st, layer, key) == MrFfnDenyReason::BadRows);
    CHECK(make_mr_ffn_key_from_rows(MrFfnEpoch{0u, 8u}, 10u, st, layer, key) ==
          MrFfnDenyReason::BadEpoch);
    { auto s = st; s.ffn = false; CHECK(make_mr_ffn_key_from_rows(ep, 10u, s, layer, key) == MrFfnDenyReason::NotFfnStage); }
    { auto s = st; s.engram_in_stage = true; CHECK(make_mr_ffn_key_from_rows(ep, 10u, s, layer, key) == MrFfnDenyReason::EngramInStage); }
    { auto s = st; s.buffer_valid = false; CHECK(make_mr_ffn_key_from_rows(ep, 10u, s, layer, key) == MrFfnDenyReason::BadBuffer); }
    { auto s = st; s.layer = kMrFfnLayers; CHECK(make_mr_ffn_key_from_rows(ep, 10u, s, layer, key) == MrFfnDenyReason::BadLayer); }
    { auto s = st; s.slot = 8u; CHECK(make_mr_ffn_key_from_rows(ep, 10u, s, layer, key) == MrFfnDenyReason::BadSlot); }
    { auto s = st; s.tx = 0u; CHECK(make_mr_ffn_key_from_rows(ep, 10u, s, layer, key) == MrFfnDenyReason::BadTx); }

    MrFfnTable<FakeExec> row_tbl(ep, MrFfnMode::RowKeyed);
    MrFfnTable<FakeExec> leg_tbl(ep, MrFfnMode::Legacy);
    MrFfnKey rk{}, lk{}, bad_gen{}, bad_slots{};
    CHECK(make_mr_ffn_key_from_rows(ep, 10u, st, layer, rk) == MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key_from_counts(ep, {5u, 5u, 0, 0, 0, 0, 0, 0}, 10u, true, st, layer, lk) ==
          MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key_from_rows(MrFfnEpoch{6u, 8u}, 10u, st, layer, bad_gen) ==
          MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key_from_rows(MrFfnEpoch{5u, 4u}, 10u, st, layer, bad_slots) ==
          MrFfnDenyReason::Ok);

    // Cross-mode keys and mismatched epochs fail closed.
    CHECK(row_tbl.lookup(lk).action == MrFfnLookup::Invalid);
    CHECK(!row_tbl.warm_after_fence(lk));
    CHECK(leg_tbl.lookup(rk).action == MrFfnLookup::Invalid);
    CHECK(!leg_tbl.warm_after_fence(rk));
    CHECK(row_tbl.lookup(bad_gen).action == MrFfnLookup::Invalid);
    CHECK(row_tbl.lookup(bad_slots).action == MrFfnLookup::Invalid);
    CHECK(!(rk == lk));
    CHECK(!rk.same_shape_except_tx(lk));

    row_tbl.record_deny(MrFfnDenyReason::Disabled);
    row_tbl.record_deny(MrFfnDenyReason::GroupedPath);
    row_tbl.record_deny(MrFfnDenyReason::PrefixAttached);
    CHECK(row_tbl.stats().miss_disabled == 1u);
    CHECK(row_tbl.stats().miss_grouped == 1u);
    CHECK(row_tbl.stats().miss_ineligible == 4u); // 3 Invalid lookups on row_tbl + 1 PrefixAttached
    CHECK(leg_tbl.stats().miss_ineligible == 1u); // 1 cross-mode Invalid lookup on leg_tbl
}

void test_mode2_lifecycle_and_failure_closing() {
    MrFfnEpoch ep{1u, 4u};
    auto layer = valid_layer();
    MrFfnTable<FakeExec> tbl(ep, MrFfnMode::RowKeyed);
    uint64_t next_id = 0u;

    MrFfnKey k0{}, k1{};
    CHECK(make_mr_ffn_key_from_rows(ep, 12u, valid_stage(0u, 0u, 0x1000u), layer, k0) ==
          MrFfnDenyReason::Ok);
    CHECK(make_mr_ffn_key_from_rows(ep, 12u, valid_stage(0u, 1u, 0x2000u), layer, k1) ==
          MrFfnDenyReason::Ok);
    CHECK(warm_and_capture(tbl, k0, next_id));

    // Abort capture on k1 must leave k0 live and allow clean re-warm of k1.
    CHECK(tbl.lookup(k1).action == MrFfnLookup::MissCold);
    CHECK(tbl.warm_after_fence(k1));
    auto cap1 = tbl.lookup(k1);
    CHECK(cap1.action == MrFfnLookup::Capture);
    cap1.exec->live = true;
    CHECK(tbl.abort_capture(k1, [](FakeExec &g) {
        CHECK(g.live);
        g.live = false;
        return true;
    }));
    CHECK(tbl.stats().capture_failures == 1u);
    CHECK(tbl.lookup(k0).action == MrFfnLookup::Hit);
    CHECK(warm_and_capture(tbl, k1, next_id));
    CHECK(tbl.executable_count() == 2u);

    // Replay failure on k1 decrements exec_count_ and keeps k0 intact.
    CHECK(tbl.record_replay_failure(k1, [](FakeExec &g) {
        CHECK(g.live);
        g.live = false;
        return true;
    }));
    CHECK(tbl.stats().replay_failures == 1u);
    CHECK(tbl.executable_count() == 1u);
    CHECK(tbl.lookup(k0).action == MrFfnLookup::Hit);
    CHECK(tbl.lookup(k1).action == MrFfnLookup::MissCold);

    // Bad invalidate arguments (non-increasing gen, changed slots) disable admission.
    CHECK(!tbl.invalidate_after_fence(MrFfnEpoch{1u, 4u}, [](FakeExec &g) {
        g.live = false;
        return true;
    }));
    CHECK(!tbl.enabled());
    CHECK(tbl.stats().purges == 1u);

    // Failed destroy on abort_capture disables admission.
    MrFfnTable<FakeExec> fail_abort(ep, MrFfnMode::RowKeyed);
    CHECK(fail_abort.warm_after_fence(k0));
    CHECK(fail_abort.lookup(k0).action == MrFfnLookup::Capture);
    CHECK(!fail_abort.abort_capture(k0, [](FakeExec &) { return false; }));
    CHECK(!fail_abort.enabled());

    // Failed destroy on replay_failure disables admission.
    MrFfnTable<FakeExec> fail_replay(ep, MrFfnMode::RowKeyed);
    CHECK(warm_and_capture(fail_replay, k0, next_id));
    CHECK(!fail_replay.record_replay_failure(k0, [](FakeExec &) { return false; }));
    CHECK(!fail_replay.enabled());

    // destroy_all destroys both Capturing and Ready execs cleanly once.
    MrFfnTable<FakeExec> teardown(ep, MrFfnMode::RowKeyed);
    CHECK(warm_and_capture(teardown, k0, next_id));
    CHECK(teardown.warm_after_fence(k1));
    auto c1 = teardown.lookup(k1);
    CHECK(c1.action == MrFfnLookup::Capture);
    c1.exec->live = true;
    std::size_t destroyed = 0u;
    CHECK(teardown.destroy_all([&](FakeExec &g) {
        CHECK(g.live);
        g.live = false;
        ++destroyed;
        return true;
    }));
    CHECK(destroyed == 2u);
    CHECK(teardown.executable_count() == 0u);
    CHECK(teardown.distinct_shapes() == 0u);
    CHECK(!teardown.enabled());
}

} // namespace

int main() {
    test_env_parsers();
    test_constructor_bounds_and_off_mode();
    test_mode1_legacy_reproduces_conflict_bug();
    test_mode2_canonical_row_key_and_runs_2_to_8();
    test_mode2_s2_s4_s8_all_layers_and_rows_2_to_64();
    test_mode2_hard_shape_bound_no_eviction();
    test_mode2_safety_and_cross_mode_guards();
    test_mode2_lifecycle_and_failure_closing();
    std::printf("test_a22b_multishape: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
