#ifndef D332_TESTS_HPP
#define D332_TESTS_HPP
// D332: stream-identity correction controls + full-validation price.
// Aggregate verdicts/coordinates/counts/ns only; raw frames stay in memory.

#include <algorithm>
#include <string>
#include <vector>

namespace d332t {

using d294::IResult;
using d294::IStage;
using d294::IntArm;
using d289::Verdict;

struct Rec {
    std::string name, verdict, stage, sub;
    int ordinal = -1, rank = -1, local = -1;
    uint64_t words = 0, n1 = 0, n2 = 0, n3 = 0;
};
static std::vector<Rec> g_rec;

static uint64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}
static const char *vname(Verdict v) { return d289::verdict_name(v); }
static const char *sname(IStage s) { return d294::istage_name(s); }
static void record(const char *name, IResult r, uint64_t n1 = 0, uint64_t n2 = 0,
                   uint64_t n3 = 0) {
    Rec o;
    o.name = name; o.verdict = vname(r.verdict); o.stage = sname(r.stage);
    o.sub = r.sub ? r.sub : "-";
    o.ordinal = r.ordinal; o.rank = r.rank; o.local = r.local; o.words = r.words;
    o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_rec.push_back(o);
}
static void record_info(const char *name, uint64_t n1, uint64_t n2 = 0, uint64_t n3 = 0) {
    Rec o; o.name = name; o.verdict = "INFO"; o.stage = "none"; o.sub = "-";
    o.n1 = n1; o.n2 = n2; o.n3 = n3;
    g_rec.push_back(o);
}
static void expect(const char *name, IResult got, Verdict ev, IStage es, const char *esub,
                   int eo, int er, int el, uint64_t n1 = 0, uint64_t n2 = 0, uint64_t n3 = 0) {
    bool ok = got.verdict == ev && got.stage == es && got.ordinal == eo && got.rank == er &&
              got.local == el && (!esub || (got.sub && std::string(got.sub) == esub));
    CHECK(ok, "D332 %s expected %d/%d/%s/%d/%d/%d got %d/%d/%s/%d/%d/%d", name, int(ev),
          int(es), esub ? esub : "-", eo, er, el, int(got.verdict), int(got.stage),
          got.sub ? got.sub : "-", got.ordinal, got.rank, got.local);
    record(name, got, n1, n2, n3);
}

static void set_plain_slots(IntArm &a, uint32_t n, uint64_t gen_base = 0x33200u,
                            uint32_t emitted = 1u) {
    a.slots.clear();
    a.slot_owner.clear();
    for (uint32_t i = 0; i < n; ++i) {
        d294::FrameSlot sl;
        sl.present = true;
        sl.slot_id_present = true; sl.slot_id = i;
        sl.outcome_present = true; sl.outcome = 1;
        sl.stop_present = true; sl.stop = 0;
        sl.delivery_present = true; sl.d_accepted = emitted;
        sl.final_present = true; sl.finished = false; sl.emitted = emitted;
        a.slots.push_back(sl);
        d294::bind_slot_owner(a, i, gen_base + i);
    }
    a.frame_decision_count = uint32_t(a.rows.size());
    a.frame_present = a.frame_decisions_present = a.frame_slots_present = true;
}

struct SlotSpec {
    std::string slot, gen;
    const char *outcome = "plain";
    const char *stop = "none";
    bool deliv_null = false;
    uint64_t acc = 9u;
};
static std::vector<SlotSpec> base8_specs() {
    std::vector<SlotSpec> v;
    for (uint32_t i = 0; i < 8u; ++i) {
        SlotSpec s;
        s.slot = std::to_string(i);
        s.gen = std::to_string(3u + i);
        v.push_back(s);
    }
    return v;
}
static std::string slot_json(const SlotSpec &s) {
    std::string x = "{\"slot\":" + s.slot + ",\"alloc_gen\":" + s.gen +
                    ",\"outcome\":\"" + s.outcome + "\",\"stop\":\"" + s.stop + "\",";
    if (s.deliv_null) {
        x += "\"delivered_accepted\":null,\"delivered_refused\":null,"
             "\"delivered_suppressed\":null,\"delivered_unattempted\":null";
    } else {
        x += "\"delivered_accepted\":" + std::to_string(s.acc) +
             ",\"delivered_refused\":0,\"delivered_suppressed\":0,"
             "\"delivered_unattempted\":0";
    }
    x += "}";
    return x;
}
static std::string slots_json(const std::vector<SlotSpec> &v) {
    std::string x;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) x += ",";
        x += slot_json(v[i]);
    }
    return x;
}
static void parse_slots_into(IntArm &a, const std::string &slots, size_t dec_count) {
    a.frame = std::string("{\"decisions\":[],\"slots\":[") + slots + "]}";
    d294::parse_frame_evidence(a, dec_count);
}
static void bind_finals(IntArm &a, uint32_t emitted = 9u) {
    for (auto &sl : a.slots) {
        if (sl.outcome_present && (sl.outcome == 5 || sl.outcome == 6)) continue;
        sl.final_present = true; sl.finished = false; sl.emitted = emitted;
    }
    d294::bind_cancelled_slots(a);
}
static std::string dec_frame(const char *o, const char *ems, const char *pl) {
    return std::string("{\"decisions\":[{\"o\":") + o + ",\"emitted_in_run\":" + ems +
           ",\"seq\":7,\"in\":{\"pl\":" + pl + ",\"row\":0,\"rows\":1,\"ns\":1}}],"
           "\"slots\":[]}";
}

static void run_all(const std::string &outdir) {
    const int checks0 = g_checks;
    const int failed0 = g_failed;
    const uint64_t t_start = now_ns();
    record_info("d332_sizes", sizeof(d294::IntRow), sizeof(d294::FrameSlot),
                sizeof(d309::Witness));
    record_info("d332_owner_cost", sizeof(d294::SlotOwner), sizeof(d294::IntArm),
                8u * sizeof(d294::SlotOwner));

    // ============ Baseline 72-row frame: fixed residuals + precedence ============
    d307::BurstOpts bo;
    bo.run_id = 0xD3320001ULL;
    bo.all_greedy_full = true;
    d324t::JoinedBurst jbA = d324t::make_joined_burst(bo);
    d324t::JoinedBurst jbB = d324t::make_joined_burst(bo);
    std::vector<d309::Witness> wa(jbA.w), wb(jbB.w);

    // Equal control + candidate timing (median of 9 CPU-time reps).
    uint64_t eq_ns[9]{};
    IResult eqr{};
    for (int rep = 0; rep < 9; ++rep) {
        uint64_t t0 = now_ns();
        eqr = d294::compare_integrated_stream(jbA.b.arm, jbB.b.arm, wa, wb);
        eq_ns[rep] = now_ns() - t0;
        CHECK(eqr.verdict == Verdict::Equal && eqr.words == 72ULL * 129280ULL,
              "d332 burst equal rep=%d", rep);
    }
    std::sort(eq_ns, eq_ns + 9);
    expect("d332_burst72_equal", eqr, Verdict::Equal, IStage::None, nullptr, -1, -1, -1,
           eq_ns[4], 8ULL * (9ULL * 409600ULL + 36ULL), 72ULL * 129280ULL);
    record_info("d332_burst72_spread_ns", eq_ns[0], eq_ns[4], eq_ns[8]);

    // D324 residual pins now fixed (same mutations as d324_tests).
    {
        IntArm swap = d294::clone_arm(jbB.b.arm);
        std::swap(swap.slots[0].slot_id, swap.slots[7].slot_id);
        expect("d332_residual_slot_id_swap",
               d294::compare_integrated_stream(jbA.b.arm, swap, wa, wb),
               Verdict::Mismatch, IStage::Completeness, "stream_identity", 0, -1, 0);
        IntArm dup = d294::clone_arm(jbB.b.arm);
        dup.slots[7].slot_id = 0u;
        expect("d332_residual_duplicate_slot_id",
               d294::compare_integrated_stream(jbA.b.arm, dup, wa, wb),
               Verdict::Unknown, IStage::Completeness, "stream_identity", 7, -1, 7);
        IntArm e1 = d294::clone_arm(jbA.b.arm), e2 = d294::clone_arm(jbB.b.arm);
        e1.slots.clear(); e2.slots.clear();
        expect("d332_residual_nonempty_rows_empty_slots",
               d294::compare_integrated_stream(e1, e2, wa, wb),
               Verdict::Unknown, IStage::Completeness, "stream_slots", 0, -1, 4);
        IntArm je = d294::clone_arm(jbB.b.arm);
        je.rows[0].json_emitted ^= 1u; je.rows[0].json_ems ^= 1u; je.rows[0].json_pl ^= 1u;
        expect("d332_residual_json_ordinal_fields",
               d294::compare_integrated_stream(jbA.b.arm, je, wa, wb),
               Verdict::Mismatch, IStage::State, "frame_ordinal", 0, -1, 0);
    }

    // Sparse round-local equal + order changes on 8-slot 72-row frame.
    {
        const uint32_t sparse[8] = {2u, 9u, 17u, 64u, 127u, 200u, 254u, 255u};
        IntArm A = d294::clone_arm(jbA.b.arm), B = d294::clone_arm(jbB.b.arm);
        for (uint32_t i = 0; i < 8u; ++i) A.slots[i].slot_id = B.slots[i].slot_id = sparse[i];
        expect("d332_sparse_round_local_equal",
               d294::compare_integrated_stream(A, B, wa, wb),
               Verdict::Equal, IStage::None, nullptr, -1, -1, -1);
        IntArm O = d294::clone_arm(B);
        std::swap(O.slots[2].slot_id, O.slots[5].slot_id);
        expect("d332_sparse_order_change",
               d294::compare_integrated_stream(A, O, wa, wb),
               Verdict::Mismatch, IStage::Completeness, "stream_identity", 2, -1, 0);
        IntArm G = d294::clone_arm(B);
        std::swap(G.slot_owner[0].alloc_gen, G.slot_owner[1].alloc_gen);
        expect("d332_owner_order_change",
               d294::compare_integrated_stream(A, G, wa, wb),
               Verdict::Mismatch, IStage::Completeness, "stream_identity", 0, -1, 1);
        IntArm R = d294::clone_arm(B);
        std::swap(R.slots[0], R.slots[1]);
        std::swap(R.slot_owner[0], R.slot_owner[1]);
        expect("d332_slot_record_reorder",
               d294::compare_integrated_stream(A, R, wa, wb),
               Verdict::Mismatch, IStage::Completeness, "stream_identity", 0, -1, 0);
    }

    // ============ Lightweight 8-slot arm for full identity parser matrix ============
    d324t::SmallPair mini = d324t::make_small_pair(64u, 732u);
    set_plain_slots(mini.a, 8u);
    set_plain_slots(mini.b, 8u);
    std::vector<d309::Witness> mwa{mini.wa}, mwb{mini.wb};
    auto cmp_mini = [&](const IntArm &A, const IntArm &B) {
        return d294::compare_integrated_stream(A, B, mwa, mwb);
    };
    {
        IntArm A = mini.a, B = mini.b;
        expect("d332_mini_plain_equal", cmp_mini(A, B), Verdict::Equal, IStage::None, nullptr,
               -1, -1, -1);
        IntArm O = d294::clone_arm(B);
        std::swap(O.slots[1].slot_id, O.slots[6].slot_id);
        expect("d332_mini_slot_order_swap", cmp_mini(A, O), Verdict::Mismatch,
               IStage::Completeness, "stream_identity", 1, -1, 0);
        IntArm G = d294::clone_arm(B);
        G.slot_owner[3].alloc_gen += 0x1000ULL;
        expect("d332_mini_owner_mismatch", cmp_mini(A, G), Verdict::Mismatch,
               IStage::Completeness, "stream_identity", 3, -1, 1);
        IntArm R = d294::clone_arm(B);
        std::swap(R.slots[2], R.slots[5]);
        std::swap(R.slot_owner[2], R.slot_owner[5]);
        expect("d332_mini_slot_reorder", cmp_mini(A, R), Verdict::Mismatch,
               IStage::Completeness, "stream_identity", 2, -1, 0);
    }
    // Parsed slots: base valid + mutations (null/overflow/range/dup/owner/order).
    {
        const std::string base = slots_json(base8_specs());
        IntArm A = mini.a, B = mini.b;
        parse_slots_into(A, base, 1u); parse_slots_into(B, base, 1u);
        bind_finals(A); bind_finals(B);
        expect("d332_parsed_slots_base_equal", cmp_mini(A, B), Verdict::Equal, IStage::None,
               nullptr, -1, -1, -1);

        auto one_change = [&](const char *name, Verdict ev, int local,
                              void (*mut)(std::vector<SlotSpec> &),
                              const char *sub = "stream_identity") {
            std::vector<SlotSpec> specs = base8_specs();
            mut(specs);
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, base, 1u);
            parse_slots_into(Y, slots_json(specs), 1u);
            bind_finals(X); bind_finals(Y);
            expect(name, cmp_mini(X, Y), ev, IStage::Completeness, sub, 3, -1, local);
        };
        one_change("d332_parsed_slot_null", Verdict::Unknown, 1,
                   [](std::vector<SlotSpec> &s) { s[3].slot = "null"; s[3].gen = "null"; });
        {
            // Slot key absent (object still has alloc_gen/outcome/stop/delivery).
            std::vector<SlotSpec> specs = base8_specs();
            std::string sj;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (i) sj += ",";
                if (i == 3u) {
                    sj += "{\"alloc_gen\":" + specs[3].gen +
                          ",\"outcome\":\"plain\",\"stop\":\"none\","
                          "\"delivered_accepted\":9,\"delivered_refused\":0,"
                          "\"delivered_suppressed\":0,\"delivered_unattempted\":0}";
                } else sj += slot_json(specs[i]);
            }
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, base, 1u);
            parse_slots_into(Y, sj, 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_parsed_slot_key_absent", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Completeness, "stream_identity", 3, -1, 0);
        }
        {
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, base, 1u);
            std::string sj;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (i) sj += ",";
                if (i == 3u) {
                    sj += "{\"slot\":3,\"outcome\":\"plain\",\"stop\":\"none\","
                          "\"delivered_accepted\":9,\"delivered_refused\":0,"
                          "\"delivered_suppressed\":0,\"delivered_unattempted\":0}";
                } else sj += slot_json(base8_specs()[i]);
            }
            parse_slots_into(Y, sj, 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_parsed_ownergen_missing", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Completeness, "stream_identity", 3, -1, 4);
        }
        one_change("d332_parsed_ownergen_null", Verdict::Unknown, 5,
                   [](std::vector<SlotSpec> &s) { s[3].gen = "null"; });
        one_change("d332_parsed_slot_overflow_u32", Verdict::Unknown, 2,
                   [](std::vector<SlotSpec> &s) { s[3].slot = "4294967296"; });
        one_change("d332_parsed_slot_overflow_u64", Verdict::Unknown, 2,
                   [](std::vector<SlotSpec> &s) { s[3].slot = "18446744073709551616"; });
        one_change("d332_parsed_ownergen_overflow", Verdict::Unknown, 6,
                   [](std::vector<SlotSpec> &s) { s[3].gen = "18446744073709551616"; });
        one_change("d332_parsed_slot_out_of_range", Verdict::Unknown, 3,
                   [](std::vector<SlotSpec> &s) { s[3].slot = "256"; });
        one_change("d332_parsed_slot_huge_range", Verdict::Unknown, 3,
                   [](std::vector<SlotSpec> &s) { s[3].slot = "4000000000"; });
        one_change("d332_parsed_dup_slot_id", Verdict::Unknown, 7,
                   [](std::vector<SlotSpec> &s) { s[3].slot = "1"; });
        one_change("d332_parsed_dup_owner_gen", Verdict::Unknown, 8,
                   [](std::vector<SlotSpec> &s) { s[3].gen = "4"; });
        one_change("d332_parsed_order_change", Verdict::Mismatch, 0,
                   [](std::vector<SlotSpec> &s) { std::swap(s[3].slot, s[5].slot); });
        one_change("d332_parsed_stop_invalid", Verdict::Unknown, 5,
                   [](std::vector<SlotSpec> &s) { s[3].stop = "bogus"; }, "stream_slots");
        {
            std::vector<SlotSpec> specs = base8_specs();
            specs[3].outcome = "bogus";
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, base, 1u);
            parse_slots_into(Y, slots_json(specs), 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_parsed_outcome_invalid", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Completeness, "stream_incomplete", 3, -1, 0);
        }
        {
            // Mixed null/number delivery census is malformed -> unavailable, not wrapped.
            std::vector<SlotSpec> specs = base8_specs();
            std::string sj;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (i) sj += ",";
                if (i == 3u) {
                    sj += "{\"slot\":3,\"alloc_gen\":6,\"outcome\":\"plain\","
                          "\"stop\":\"none\",\"delivered_accepted\":null,"
                          "\"delivered_refused\":0,\"delivered_suppressed\":0,"
                          "\"delivered_unattempted\":0}";
                } else sj += slot_json(specs[i]);
            }
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, base, 1u);
            parse_slots_into(Y, sj, 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_delivery_null_mix", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Delivery, "delivery_census_missing", 3, -1, 0);
        }
        // Delivery overflow (parsed -> missing evidence, not wrapped to 0).
        {
            std::vector<SlotSpec> specs = base8_specs();
            std::string sj;
            for (uint32_t i = 0; i < 8u; ++i) {
                if (i) sj += ",";
                if (i == 3u) {
                    sj += "{\"slot\":3,\"alloc_gen\":6,\"outcome\":\"plain\","
                          "\"stop\":\"none\",\"delivered_accepted\":4294967296,"
                          "\"delivered_refused\":0,\"delivered_suppressed\":0,"
                          "\"delivered_unattempted\":0}";
                } else sj += slot_json(specs[i]);
            }
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, base, 1u);
            parse_slots_into(Y, sj, 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_delivery_overflow", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Delivery, "delivery_census_missing", 3, -1, 0);
        }
        // Identical malformed on both arms stays UNKNOWN (not EQUAL).
        {
            std::vector<SlotSpec> specs = base8_specs();
            specs[5].slot = "null"; specs[5].gen = "null";
            const std::string sj = slots_json(specs);
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, sj, 1u); parse_slots_into(Y, sj, 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_dual_null_not_equal", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Completeness, "stream_identity", 5, -1, 1);
        }
        {
            std::vector<SlotSpec> specs = base8_specs();
            specs[6].slot = "2";
            const std::string sj = slots_json(specs);
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, sj, 1u); parse_slots_into(Y, sj, 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_dual_dup_slot_not_equal", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Completeness, "stream_identity", 6, -1, 7);
        }
        {
            std::vector<SlotSpec> specs = base8_specs();
            specs[6].gen = "4";
            const std::string sj = slots_json(specs);
            IntArm X = mini.a, Y = mini.b;
            parse_slots_into(X, sj, 1u); parse_slots_into(Y, sj, 1u);
            bind_finals(X); bind_finals(Y);
            expect("d332_dual_dup_owner_not_equal", cmp_mini(X, Y), Verdict::Unknown,
                   IStage::Completeness, "stream_identity", 6, -1, 8);
        }
    }

    // Empty decisions / empty slots / ordinal parser.
    {
        IntArm z1, z2;
        z1.frame = "{\"decisions\":[],\"slots\":[]}";
        z2.frame = z1.frame;
        d294::parse_frame_evidence(z1); d294::parse_frame_evidence(z2);
        expect("d332_empty_decisions_zero_rows_equal",
               d294::compare_integrated_stream(z1, z2, {}, {}),
               Verdict::Equal, IStage::None, nullptr, -1, -1, -1);
        IntArm m = z1;
        m.frame = "{\"slots\":[]}";
        d294::parse_frame_evidence(m);
        expect("d332_empty_decisions_missing_one_side",
               d294::compare_integrated_stream(z1, m, {}, {}),
               Verdict::Unknown, IStage::Completeness, "frame_decisions", 0, -1, 0);
        IntArm ns = z1;
        ns.frame = "{\"decisions\":[]}";
        d294::parse_frame_evidence(ns);
        expect("d332_empty_slots_key_missing_zero_rows",
               d294::compare_integrated_stream(z1, ns, {}, {}),
               Verdict::Unknown, IStage::Completeness, "frame_slots", 0, -1, 0);
        IntArm e = d294::clone_arm(mini.b);
        e.slots.clear(); e.slot_owner.clear();
        std::string sj = slots_json(base8_specs());
        IntArm ed = d294::clone_arm(mini.b);
        ed.frame = "{\"decisions\":[],\"slots\":[" + sj + "]}";
        d294::parse_frame_evidence(ed); // decision_count parsed = 0 != rows 1
        std::vector<d309::Witness> ea{mini.wa}, eb{mini.wb};
        expect("d332_empty_decisions_nonempty_rows",
               d294::compare_integrated_stream(mini.a, ed, ea, eb),
               Verdict::Unknown, IStage::Completeness, "frame_decisions", 1, -1, 0);
        IntArm e1 = d294::clone_arm(mini.a), e2 = d294::clone_arm(mini.b);
        e1.slots.clear(); e2.slots.clear(); e1.slot_owner.clear(); e2.slot_owner.clear();
        expect("d332_one_row_empty_slots",
               d294::compare_integrated_stream(e1, e2, ea, eb),
               Verdict::Unknown, IStage::Completeness, "stream_slots", 0, -1, 4);
        (void)e;
    }
    {
        auto ds_ok = d294::parse_decisions(dec_frame("5", "2", "64"));
        CHECK(ds_ok.size() == 1u && ds_ok[0].emitted == 5u && ds_ok[0].ems == 2u &&
              ds_ok[0].pl == 64u, "d332 parse valid ordinals");
        auto ds_null = d294::parse_decisions(dec_frame("null", "2", "64"));
        CHECK(ds_null.size() == 1u && ds_null[0].emitted == d294::kJsonOrdinalMissing,
              "d332 parse null ordinal");
        auto ds_ov = d294::parse_decisions(dec_frame("4294967296", "2", "64"));
        CHECK(ds_ov.size() == 1u && ds_ov[0].emitted == d294::kJsonOrdinalOverflow,
              "d332 parse overflow ordinal");
        auto ds_ems = d294::parse_decisions(dec_frame("5", "256", "64"));
        CHECK(ds_ems.size() == 1u && ds_ems[0].ems == d294::kJsonOrdinalOverflow,
              "d332 parse ems overflow");
        auto mk = [&](const std::string &frame) {
            d324t::SmallPair p = d324t::make_small_pair(64u, 733u);
            auto ds = d294::parse_decisions(frame);
            CHECK(ds.size() == 1u, "d332 parse row");
            for (auto &arm : {&p.a, &p.b}) {
                arm->rows[0].json_emitted = ds[0].emitted;
                arm->rows[0].json_ems = ds[0].ems;
                arm->rows[0].json_pl = ds[0].pl;
            }
            return p;
        };
        d324t::SmallPair p1 = mk(dec_frame("1", "2", "64"));
        d324t::SmallPair p2 = mk(dec_frame("2", "2", "64"));
        expect("d332_parsed_ordinal_equal",
               d294::compare_integrated_stream(p1.a, p1.b, {p1.wa}, {p1.wb}),
               Verdict::Equal, IStage::None, nullptr, -1, -1, -1);
        expect("d332_parsed_ordinal_mutation",
               d294::compare_integrated_stream(p1.a, p2.b, {p1.wa}, {p2.wb}),
               Verdict::Mismatch, IStage::State, "frame_ordinal", 0, -1, 0);
        d324t::SmallPair p3 = mk(dec_frame("4294967296", "2", "64"));
        expect("d332_parsed_ordinal_overflow",
               d294::compare_integrated_stream(p1.a, p3.b, {p1.wa}, {p3.wb}),
               Verdict::Unknown, IStage::State, "frame_ordinal", 0, -1, 0);
        d324t::SmallPair p4 = mk(dec_frame("1", "2", "null"));
        expect("d332_parsed_ordinal_pl_null",
               d294::compare_integrated_stream(p1.a, p4.b, {p1.wa}, {p4.wb}),
               Verdict::Unknown, IStage::State, "frame_ordinal", 0, -1, 2);
    }

    // Ordinal mutations on full joined burst (precedence, missing, overflow).
    {
        IntArm B = d294::clone_arm(jbB.b.arm);
        B.rows[0].json_emitted ^= 1u;
        expect("d332_ordinal_o_mutation",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Mismatch, IStage::State, "frame_ordinal", 0, -1, 0);
        B = d294::clone_arm(jbB.b.arm); B.rows[5].json_ems ^= 1u;
        expect("d332_ordinal_ems_mutation",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Mismatch, IStage::State, "frame_ordinal", 5, -1, 1);
        B = d294::clone_arm(jbB.b.arm); B.rows[71].json_pl ^= 1u;
        expect("d332_ordinal_pl_mutation",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Mismatch, IStage::State, "frame_ordinal", 71, -1, 2);
        B = d294::clone_arm(jbB.b.arm);
        B.rows[10].json_pl ^= 1u; B.rows[3].json_emitted ^= 1u;
        expect("d332_ordinal_earliest_row",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Mismatch, IStage::State, "frame_ordinal", 3, -1, 0);
        B = d294::clone_arm(jbB.b.arm); B.rows[0].json_pl = d294::kJsonOrdinalMissing;
        expect("d332_ordinal_missing_one_side",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Unknown, IStage::State, "frame_ordinal", 0, -1, 2);
        IntArm A = d294::clone_arm(jbA.b.arm), Bm = d294::clone_arm(jbB.b.arm);
        A.rows[0].json_emitted = Bm.rows[0].json_emitted = d294::kJsonOrdinalMissing;
        expect("d332_ordinal_missing_both",
               d294::compare_integrated_stream(A, Bm, wa, wb),
               Verdict::Unknown, IStage::State, "frame_ordinal", 0, -1, 0);
        B = d294::clone_arm(jbB.b.arm); B.rows[0].json_ems = d294::kJsonOrdinalOverflow;
        expect("d332_ordinal_overflow",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Unknown, IStage::State, "frame_ordinal", 0, -1, 1);
        // Precedence across stages/rows.
        std::vector<d309t::TapeCtx> store;
        std::vector<d309::Witness> wflip = d324t::with_flips(jbA, {{0u, 100}}, store);
        IntArm Bj = d294::clone_arm(jbB.b.arm);
        Bj.rows[5].json_emitted ^= 1u;
        expect("d332_history_row0_before_json_row5",
               d294::compare_integrated_stream(jbA.b.arm, Bj, jbB.w, wflip),
               Verdict::Mismatch, IStage::State, "history", 0, -1, 105);
        std::vector<d309t::TapeCtx> store2;
        std::vector<d309::Witness> wflip5 = d324t::with_flips(jbA, {{5u, 100}}, store2);
        IntArm Bj0 = d294::clone_arm(jbB.b.arm);
        Bj0.rows[0].json_emitted ^= 1u;
        expect("d332_json_row0_before_history_row5",
               d294::compare_integrated_stream(jbA.b.arm, Bj0, jbB.w, wflip5),
               Verdict::Mismatch, IStage::State, "frame_ordinal", 0, -1, 0);
    }

    // Duplicate owner on 72-row frame + late cancellation (parsed + cloned).
    {
        IntArm B = d294::clone_arm(jbB.b.arm);
        B.slot_owner[4].alloc_gen = B.slot_owner[1].alloc_gen;
        expect("d332_dup_owner_one_side",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Unknown, IStage::Completeness, "stream_identity", 4, -1, 8);
        IntArm A = d294::clone_arm(jbA.b.arm);
        A.slot_owner[4].alloc_gen = A.slot_owner[1].alloc_gen;
        expect("d332_dup_owner_both",
               d294::compare_integrated_stream(A, B, wa, wb),
               Verdict::Unknown, IStage::Completeness, "stream_identity", 4, -1, 8);
        B = d294::clone_arm(jbB.b.arm);
        B.slots[7].slot_id = 0u;
        IntArm A2 = d294::clone_arm(jbA.b.arm);
        A2.slots[7].slot_id = 0u;
        expect("d332_dup_slot_both",
               d294::compare_integrated_stream(A2, B, wa, wb),
               Verdict::Unknown, IStage::Completeness, "stream_identity", 7, -1, 7);
        B = d294::clone_arm(jbB.b.arm);
        B.slot_owner[7].alloc_gen ^= 0x100ULL;
        expect("d332_late_cancel_owner_mismatch",
               d294::compare_integrated_stream(jbA.b.arm, B, wa, wb),
               Verdict::Mismatch, IStage::Completeness, "stream_identity", 7, -1, 1);
    }
    {
        // Parsed late cancellation records: valid identity identical => EQUAL;
        // null identity => UNKNOWN; cancelled vs plain => explicit stage mismatch.
        auto specs = base8_specs();
        specs[7].outcome = "cancelled";
        specs[7].stop = "unknown";
        specs[7].deliv_null = true;
        const std::string cancel_sj = slots_json(specs);
        IntArm A = mini.a, B = mini.b;
        parse_slots_into(A, cancel_sj, 1u); parse_slots_into(B, cancel_sj, 1u);
        bind_finals(A); bind_finals(B);
        expect("d332_late_cancel_parsed_equal", cmp_mini(A, B), Verdict::Equal, IStage::None,
               nullptr, -1, -1, -1);

        auto plain = base8_specs();
        const std::string plain_sj = slots_json(plain);
        IntArm P = mini.b;
        parse_slots_into(P, plain_sj, 1u); bind_finals(P);
        IntArm Cb = mini.a;
        parse_slots_into(Cb, cancel_sj, 1u); bind_finals(Cb);
        expect("d332_late_cancel_vs_plain",
               cmp_mini(Cb, P), Verdict::Mismatch,
               IStage::Delivery, "delivery_census", 7, -1, 4);

        auto ns = base8_specs();
        ns[7].slot = "null"; ns[7].gen = "null";
        ns[7].outcome = "cancelled"; ns[7].stop = "unknown"; ns[7].deliv_null = true;
        const std::string ns_sj = slots_json(ns);
        IntArm N1 = mini.a, N2 = mini.b;
        parse_slots_into(N1, ns_sj, 1u); parse_slots_into(N2, ns_sj, 1u);
        bind_finals(N1); bind_finals(N2);
        expect("d332_late_cancel_null_slot", cmp_mini(N1, N2), Verdict::Unknown,
               IStage::Completeness, "stream_identity", 7, -1, 1);

        // Valid identity, cancelled vs plain with identical delivery census:
        // cancellation terminal change reported at FinalState.
        std::vector<SlotSpec> solid = base8_specs();
        solid[7].outcome = "cancelled"; solid[7].stop = "unknown"; solid[7].deliv_null = false;
        IntArm C = mini.b, Q = mini.b;
        parse_slots_into(C, slots_json(solid), 1u);
        for (auto &sl : C.slots) { sl.final_present = true; sl.finished = false; sl.emitted = 1; }
        parse_slots_into(Q, plain_sj, 1u); bind_finals(Q, 1u);
        expect("d332_late_cancel_final_state",
               cmp_mini(C, Q), Verdict::Mismatch, IStage::FinalState, "final_state", 7, -1, 2);
    }

    // Precedence between identity, history, logits, delivery/final stages.
    {
        IntArm A = mini.a, B = d294::clone_arm(mini.b);
        B.slots[2].slot_id = 256u;
        B.slots[5].slot_id ^= 1u;
        expect("d332_identity_earliest_index", cmp_mini(A, B), Verdict::Unknown,
               IStage::Completeness, "stream_identity", 2, -1, 3);
        B = d294::clone_arm(mini.b);
        B.slots[2].slot_id = 77u;
        B.rows[0].cb_outcome = 3u;
        expect("d332_identity_before_delivery", cmp_mini(A, B), Verdict::Mismatch,
               IStage::Completeness, "stream_identity", 2, -1, 0);
        B = d294::clone_arm(mini.b);
        B.slots[0].slot_id = 55u;
        B.slots[5].emitted ^= 1u;
        expect("d332_identity_before_final", cmp_mini(A, B), Verdict::Mismatch,
               IStage::Completeness, "stream_identity", 0, -1, 0);
        d324t::SmallPair flip = d324t::make_small_pair(200u, 734u, -1, 100);
        set_plain_slots(flip.a, 8u); set_plain_slots(flip.b, 8u);
        flip.b.slots[1].slot_id = 99u;
        expect("d332_history_before_identity",
               d294::compare_integrated_stream(flip.a, flip.b, {flip.wa}, {flip.wb}),
               Verdict::Mismatch, IStage::State, "history", 0, -1, 105);
        IntArm C = d294::clone_arm(jbB.b.arm);
        C.rows[10].lgen->mut_rank = 2; C.rows[10].lgen->mut_local = 43071;
        C.rows[10].lgen->mut_xor = 1;
        C.slots[0].slot_id = 250u;
        expect("d332_logits_before_identity",
               d294::compare_integrated_stream(jbA.b.arm, C, wa, wb),
               Verdict::Mismatch, IStage::Logits, "logits", 10, 2, 43071);
    }

    // ============ Full validation cost ============
    {
        // Identity validation alone on the 8-slot frame (median of 20001).
        const int reps = 20001;
        uint64_t samples[201]{};
        for (int i = 0; i < reps; ++i) {
            uint64_t t0 = now_ns();
            IResult r = d294::validate_stream_slots(jbA.b.arm, jbB.b.arm, 72u);
            uint64_t dt = now_ns() - t0;
            CHECK(r.stage == IStage::None, "validate equal stage");
            if (i < 201) samples[i] = dt;
        }
        std::sort(samples, samples + 201);
        record_info("d332_validate_slots_ns", samples[100], uint64_t(reps),
                    8u * (sizeof(d294::FrameSlot) + sizeof(d294::SlotOwner)));
        // Frame parser (strict slot/owner/ordinal/delivery validation) median.
        std::string frame = jbB.b.arm.frame;
        uint64_t psamp[51]{};
        IntArm scratch;
        scratch.frame = frame;
        for (int i = 0; i < 51; ++i) {
            uint64_t t0 = now_ns();
            d294::parse_frame_evidence(scratch);
            psamp[i] = now_ns() - t0;
            CHECK(scratch.slots.size() == 8u && scratch.slot_owner.size() == 8u,
                  "parse slots/owner size");
        }
        std::sort(psamp, psamp + 51);
        record_info("d332_parse_evidence_ns", psamp[25], uint64_t(frame.size()),
                    uint64_t(scratch.slots.size()));
        // Full joined compare cost is already recorded per candidate median in
        // d332_burst72_equal (9 reps) and d324_burst72_joined_equal (3 reps).
    }

    const uint64_t elapsed = now_ns() - t_start;
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    Rec tot;
    tot.name = "d332_total"; tot.verdict = "INFO"; tot.stage = "none"; tot.sub = "-";
    tot.n1 = elapsed; tot.n2 = uint64_t(ru.ru_maxrss);
    tot.n3 = uint64_t(g_checks - checks0);
    g_rec.push_back(tot);
    FILE *jf = std::fopen((outdir + "/d332_results.jsonl").c_str(), "w");
    if (!jf) return;
    for (const auto &o : g_rec)
        std::fprintf(jf, "{\"case\":\"%s\",\"verdict\":\"%s\",\"stage\":\"%s\",\"sub\":\"%s\","
                         "\"ordinal\":%d,\"rank\":%d,\"local\":%d,\"words\":%llu,"
                         "\"n1\":%llu,\"n2\":%llu,\"n3\":%llu}\n",
                     o.name.c_str(), o.verdict.c_str(), o.stage.c_str(), o.sub.c_str(),
                     o.ordinal, o.rank, o.local, (unsigned long long)o.words,
                     (unsigned long long)o.n1, (unsigned long long)o.n2,
                     (unsigned long long)o.n3);
    std::fclose(jf);
    FILE *sf = std::fopen((outdir + "/d332_summary.txt").c_str(), "w");
    if (!sf) return;
    std::fprintf(sf, "D332 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu "
                     "burst72_median_ns=%llu burst72_min_ns=%llu burst72_max_ns=%llu\n",
                 g_rec.size(), g_checks - checks0, g_failed - failed0,
                 (unsigned long long)elapsed, (unsigned long long)ru.ru_maxrss,
                 (unsigned long long)eq_ns[4], (unsigned long long)eq_ns[0],
                 (unsigned long long)eq_ns[8]);
    std::fclose(sf);
    std::printf("D332 cases=%zu checks=%d failed=%d elapsed_ns=%llu peak_rss_kib=%llu\n",
                g_rec.size(), g_checks - checks0, g_failed - failed0,
                (unsigned long long)elapsed, (unsigned long long)ru.ru_maxrss);
}

} // namespace d332t

#endif
