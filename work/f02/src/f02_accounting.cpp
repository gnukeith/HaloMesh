// f02_accounting.cpp -- blind accounting/identity test for cycle/d62 spec telemetry.
// Drives SpecTelemetry in the exact call order forward_execute uses, over depths 0..8,
// every outcome class, cancellation, failure, and slot-generation reuse.
#include "f02_common.hpp"

#include <algorithm>

struct Fixture {
    SpecTelemetry t;
    Pair p;
    bool ok = false;
    Fixture() {
        ok = p.open_pair() && t.configure(true, 0xfeedfacecafebeefULL) && t.start_output_fd(p.hand_over());
        if (!ok) std::printf("fixture init failed\n");
    }
    std::string record(const char *event) {
        p.drain();
        const std::string pat = std::string("\"event\":\"") + event + "\"";
        for (auto it = p.got.rbegin(); it != p.got.rend(); ++it)
            if (it->find(pat) != std::string::npos) return *it;
        return {};
    }
    bool any_record_has(const char *needle) {
        p.drain();
        for (const auto &m : p.got) if (m.find(needle) != std::string::npos) return true;
        return false;
    }
};

struct Expect {
    uint64_t proposed = 0, reached = 0, accepted = 0, committed = 0, verify_rows = 0, wasted = 0;
    uint64_t all_accepted = 0, rejected = 0, truncated = 0, plain = 0, failed_streams = 0;
    uint64_t spec_streams = 0, plain_streams = 0, decode_streams = 0, cancelled = 0;
    uint64_t failed_steps = 0, steps = 0;
    const char *outcome = nullptr;
    const char *stop = nullptr;
    long reject_depth = -1;
};

static void scenario(const char *label, std::vector<Stream> streams, int status, uint64_t engine_steps,
                     const Expect &x) {
    Fixture f;
    if (!f.ok) { CHECK(false, "%s fixture", label); return; }
    run_step(f.t, engine_steps, status, streams);
    const TotalStats &T = f.t.total_stats();
    CHECK(T.proposed == x.proposed, "%s proposed %llu != %llu", label, (unsigned long long)T.proposed,
          (unsigned long long)x.proposed);
    CHECK(T.reached == x.reached, "%s reached %llu != %llu", label, (unsigned long long)T.reached,
          (unsigned long long)x.reached);
    CHECK(T.accepted == x.accepted, "%s accepted %llu != %llu", label, (unsigned long long)T.accepted,
          (unsigned long long)x.accepted);
    CHECK(T.committed == x.committed, "%s committed %llu != %llu", label, (unsigned long long)T.committed,
          (unsigned long long)x.committed);
    CHECK(T.verify_rows == x.verify_rows, "%s verify_rows %llu != %llu", label,
          (unsigned long long)T.verify_rows, (unsigned long long)x.verify_rows);
    CHECK(T.wasted_verify_rows == x.wasted, "%s wasted %llu != %llu", label,
          (unsigned long long)T.wasted_verify_rows, (unsigned long long)x.wasted);
    CHECK(T.all_accepted == x.all_accepted, "%s all_accepted %llu != %llu", label,
          (unsigned long long)T.all_accepted, (unsigned long long)x.all_accepted);
    CHECK(T.rejected == x.rejected, "%s rejected %llu != %llu", label, (unsigned long long)T.rejected,
          (unsigned long long)x.rejected);
    CHECK(T.truncated == x.truncated, "%s truncated %llu != %llu", label, (unsigned long long)T.truncated,
          (unsigned long long)x.truncated);
    CHECK(T.plain == x.plain, "%s plain %llu != %llu", label, (unsigned long long)T.plain,
          (unsigned long long)x.plain);
    CHECK(T.failed_streams == x.failed_streams, "%s failed_streams %llu != %llu", label,
          (unsigned long long)T.failed_streams, (unsigned long long)x.failed_streams);
    CHECK(T.spec_streams == x.spec_streams, "%s spec_streams %llu != %llu", label,
          (unsigned long long)T.spec_streams, (unsigned long long)x.spec_streams);
    CHECK(T.plain_streams == x.plain_streams, "%s plain_streams %llu != %llu", label,
          (unsigned long long)T.plain_streams, (unsigned long long)x.plain_streams);
    CHECK(T.decode_streams == x.decode_streams, "%s decode_streams %llu != %llu", label,
          (unsigned long long)T.decode_streams, (unsigned long long)x.decode_streams);
    CHECK(T.cancelled == x.cancelled, "%s cancelled %llu != %llu", label, (unsigned long long)T.cancelled,
          (unsigned long long)x.cancelled);
    CHECK(T.failed_steps == x.failed_steps, "%s failed_steps %llu != %llu", label,
          (unsigned long long)T.failed_steps, (unsigned long long)x.failed_steps);
    CHECK(T.steps == x.steps, "%s steps %llu != %llu", label, (unsigned long long)T.steps,
          (unsigned long long)x.steps);
    check_identities(f.t, label);

    const std::string rec = f.record("step");
    CHECK(!rec.empty(), "%s no step record emitted", label);
    if (!rec.empty()) {
        if (x.outcome)
            CHECK(rec.find(std::string("\"outcome\":\"") + x.outcome + "\"") != std::string::npos,
                  "%s outcome != %s", label, x.outcome);
        if (x.stop)
            CHECK(rec.find(std::string("\"stop\":\"") + x.stop + "\"") != std::string::npos,
                  "%s stop != %s", label, x.stop);
        if (x.reject_depth >= 0) {
            double v = -1;
            CHECK(json_num(rec, "reject_depth", v) && v == double(x.reject_depth),
                  "%s reject_depth %g != %ld", label, v, x.reject_depth);
        }
        CHECK(!f.any_record_has("invalid_streams"), "%s invalid_streams present in a record", label);
        CHECK(!f.any_record_has("invariant_clamps"), "%s invariant_clamps present in a record", label);
        CHECK(!f.any_record_has("700001") && !f.any_record_has("800001"),
              "%s a draft/residual token value leaked into a record", label);
    }
}

int main() {
    alarm(120);
    char label[128];

    // ---- S1 all accepted, depths 1..8 -------------------------------------
    for (uint32_t K = 1; K <= 8; ++K) {
        Stream s; s.slot = 3; s.gen = 1; s.K = K; s.verify_rows = K + 1; s.accept = K;
        s.emitted = K + 1; s.committed = K + 1;
        Expect x; x.proposed = K; x.reached = K; x.accepted = K; x.committed = K + 1;
        x.verify_rows = K + 1; x.wasted = 0; x.all_accepted = 1; x.spec_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.outcome = "all_accepted"; x.stop = "none";
        std::snprintf(label, sizeof label, "S1 all_accepted K=%u", K);
        scenario(label, {s}, 0, 1, x);
    }

    // ---- S2 sampled rejection at every depth ------------------------------
    for (uint32_t K = 1; K <= 8; ++K) {
        for (uint32_t d = 0; d < K; ++d) {
            Stream s; s.slot = 4; s.gen = 1; s.K = K; s.verify_rows = K + 1; s.accept = d;
            s.rejected = true; s.emitted = d + 1; s.committed = d + 1; s.rollback = true;
            Expect x; x.proposed = K; x.reached = d + 1; x.accepted = d; x.committed = d + 1;
            x.verify_rows = K + 1; x.wasted = K - d; x.rejected = 1; x.spec_streams = 1;
            x.decode_streams = 1; x.steps = 1; x.outcome = "rejected"; x.stop = "none";
            x.reject_depth = long(d);
            std::snprintf(label, sizeof label, "S2 reject K=%u d=%u", K, d);
            scenario(label, {s}, 0, 1, x);
        }
    }

    // ---- S2b sampled rejection whose residual token equals the rejected draft
    for (int with_decision = 1; with_decision >= 0; --with_decision) {
        Stream s; s.slot = 4; s.gen = 1; s.K = 4; s.verify_rows = 5; s.accept = 1;
        s.rejected = true; s.emitted = 2; s.committed = 2; s.residual_equals_draft = true;
        s.decision = with_decision != 0;
        Expect x; x.proposed = 4; x.verify_rows = 5; x.spec_streams = 1; x.decode_streams = 1;
        x.steps = 1; x.wasted = 3;
        if (with_decision) {
            x.reached = 2; x.accepted = 1; x.committed = 2; x.rejected = 1;
            x.outcome = "rejected"; x.reject_depth = 1;
        } else {
            // token-compare fallback cannot see a sampled rejection here
            x.reached = 2; x.accepted = 2; x.committed = 2; x.truncated = 1;
            x.outcome = "truncated";
        }
        std::snprintf(label, sizeof label, "S2b residual==draft decision=%d", with_decision);
        scenario(label, {s}, 0, 1, x);
    }

    // ---- S3 truncated by the remaining-token budget ------------------------
    {
        Stream s; s.slot = 5; s.gen = 1; s.K = 4; s.verify_rows = 5; s.accept = 2;
        s.emitted = 2; s.committed = 2; s.remaining = 2;
        Expect x; x.proposed = 4; x.reached = 2; x.accepted = 2; x.committed = 2;
        x.verify_rows = 5; x.wasted = 3; x.truncated = 1; x.spec_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.outcome = "truncated"; x.stop = "remaining";
        scenario("S3 truncated by remaining", {s}, 0, 1, x);
    }

    // ---- S4 eos variants ---------------------------------------------------
    {
        Stream s; s.slot = 6; s.gen = 1; s.K = 3; s.verify_rows = 4; s.accept = 3;
        s.emitted = 4; s.committed = 4; s.eos = 7; s.eos_at = 3;
        Expect x; x.proposed = 3; x.reached = 3; x.accepted = 3; x.committed = 4;
        x.verify_rows = 4; x.wasted = 0; x.all_accepted = 1; x.spec_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.outcome = "all_accepted"; x.stop = "eos";
        scenario("S4a all accepted, eos bonus", {s}, 0, 1, x);
    }
    {
        Stream s; s.slot = 6; s.gen = 2; s.K = 3; s.verify_rows = 4; s.accept = 3;
        s.emitted = 3; s.committed = 3; s.eos = 7; s.eos_draft_at = 2;
        Expect x; x.proposed = 3; x.reached = 3; x.accepted = 3; x.committed = 3;
        x.verify_rows = 4; x.wasted = 1; x.truncated = 1; x.spec_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.outcome = "truncated"; x.stop = "eos";
        scenario("S4b every draft accepted, eos on last draft", {s}, 0, 1, x);
    }
    {
        Stream s; s.slot = 6; s.gen = 3; s.K = 4; s.verify_rows = 5; s.accept = 1;
        s.rejected = true; s.emitted = 2; s.committed = 2; s.eos = 7; s.eos_at = 1;
        Expect x; x.proposed = 4; x.reached = 2; x.accepted = 1; x.committed = 2;
        x.verify_rows = 5; x.wasted = 3; x.rejected = 1; x.spec_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.outcome = "rejected"; x.stop = "eos";
        x.reject_depth = 1;
        scenario("S4c rejected, residual is eos", {s}, 0, 1, x);
    }

    // ---- S5 plain decode ---------------------------------------------------
    {
        Stream s; s.slot = 7; s.gen = 1; s.K = 0; s.verify_rows = 1; s.emitted = 1; s.committed = 1;
        Expect x; x.proposed = 0; x.reached = 0; x.accepted = 0; x.committed = 1;
        x.verify_rows = 1; x.wasted = 0; x.plain = 1; x.plain_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.outcome = "plain";
        scenario("S5a plain single row", {s}, 0, 1, x);
    }
    {
        Stream s; s.slot = 7; s.gen = 2; s.K = 0; s.verify_rows = 3; s.emitted = 1; s.committed = 1;
        Expect x; x.proposed = 0; x.reached = 0; x.accepted = 0; x.committed = 1;
        x.verify_rows = 3; x.wasted = 2; x.plain = 1; x.plain_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.outcome = "plain";
        scenario("S5b plain multi-row run (only last row emits)", {s}, 0, 1, x);
    }

    // ---- S6 cancellation ---------------------------------------------------
    {
        Stream c; c.slot = 2; c.gen = 5; c.cancel = true;
        Expect x; x.cancelled = 1; x.steps = 1; x.decode_streams = 0;
        scenario("S6a cancel only", {c}, 0, 1, x);
    }
    {
        Stream c; c.slot = 2; c.gen = 5; c.cancel = true;
        Stream s; s.slot = 2; s.gen = 5; s.K = 2; s.verify_rows = 3; s.accept = 2;
        s.emitted = 3; s.committed = 3;
        Expect x; x.cancelled = 1; x.proposed = 2; x.reached = 2; x.accepted = 2;
        x.committed = 3; x.verify_rows = 3; x.wasted = 0; x.all_accepted = 1;
        x.spec_streams = 1; x.decode_streams = 1; x.steps = 1; x.outcome = "all_accepted";
        scenario("S6b cancel + stream on same slot/gen", {c, s}, 0, 1, x);
    }

    // ---- S7 failure paths --------------------------------------------------
    {
        Stream s; s.slot = 8; s.gen = 1; s.K = 4; s.verify_rows = 5; s.accept = 2;
        s.rejected = true; s.emitted = 3; s.committed = 3; s.complete = false;
        Expect x; x.failed_streams = 1; x.decode_streams = 1; x.steps = 1;
        x.proposed = 0; x.verify_rows = 0; x.wasted = 0; x.outcome = "failed";
        scenario("S7a uncompleted stream becomes failed", {s}, 0, 1, x);
    }
    {
        Stream s; s.slot = 8; s.gen = 2; s.K = 2; s.verify_rows = 3; s.accept = 2;
        s.emitted = 3; s.committed = 3;
        Expect x; x.proposed = 2; x.reached = 2; x.accepted = 2; x.committed = 3;
        x.verify_rows = 3; x.wasted = 0; x.all_accepted = 1; x.spec_streams = 1;
        x.decode_streams = 1; x.steps = 1; x.failed_steps = 1; x.outcome = "all_accepted";
        scenario("S7b failed step keeps committed tokens", {s}, 1, 1, x);
    }

    // ---- S8 generation reuse ----------------------------------------------
    {
        Fixture f;
        if (!f.ok) { CHECK(false, "S8 fixture"); }
        else {
            for (uint32_t g = 1; g <= 400; ++g) {
                Stream s; s.slot = 7; s.gen = g; s.K = 1; s.verify_rows = 2; s.accept = 1;
                s.emitted = 2; s.committed = 2;
                run_step(f.t, g, 0, {s});
                f.p.drain(); // keep the sink drained so the periodic aggregate is not backpressured
            }
            const TotalStats &T = f.t.total_stats();
            CHECK(T.steps == 400, "S8 steps %llu", (unsigned long long)T.steps);
            CHECK(f.t.slot_gen_count() == kMaxSlotGens, "S8 gen count %u", f.t.slot_gen_count());
            CHECK(f.t.slot_gen_overflow() == 144, "S8 gen overflow %llu",
                  (unsigned long long)f.t.slot_gen_overflow());
            CHECK(f.t.slot_stats(7).steps == 400, "S8 slot steps %llu",
                  (unsigned long long)f.t.slot_stats(7).steps);
            uint64_t gen_steps = 0;
            for (uint32_t i = 0; i < f.t.slot_gen_count(); ++i) gen_steps += f.t.slot_gen(i).steps;
            CHECK(gen_steps == 256, "S8 generation steps %llu", (unsigned long long)gen_steps);
            check_identities(f.t, "S8");
            const std::string agg = f.record("periodic");
            CHECK(!agg.empty(), "S8 no periodic aggregate at step 128");
            if (!agg.empty()) {
                double v = -1;
                CHECK(json_num(agg, "generation_overflow", v) && v == 128.0,
                      "S8 aggregate generation_overflow %g (expected 128 at engine_steps=384)", v);
                CHECK(agg.find("\"aggregate_overflow\":1") != std::string::npos,
                      "S8 aggregate did not report the split/overflow path");
            }
        }
    }
    {
        Fixture f;
        if (!f.ok) { CHECK(false, "S8b fixture"); }
        else {
            f.t.begin_step_at(1000);
            f.t.begin_plan(3);
            CHECK(f.t.add_stream(1, 2, 3, true, DraftSource::DSpark, 10), "S8b add_stream");
            Stream s; s.slot = 1; s.gen = 11; s.K = 2; s.verify_rows = 3; s.accept = 2;
            s.emitted = 3; s.committed = 3;
            const Built b = build(s);
            CHECK(!f.t.complete_stream(1, b.obs, false, 11), "S8b stale alloc_gen must not match");
            f.t.finalize_step_queued(1, 0, 2000);
            CHECK(f.t.total_stats().failed_streams == 1, "S8b stale gen became a failed stream");
            check_identities(f.t, "S8b");
        }
    }

    // ---- S9 eight concurrent streams, mixed outcomes ----------------------
    {
        std::vector<Stream> v;
        for (uint32_t i = 0; i < 8; ++i) {
            Stream s; s.slot = i; s.gen = 1; s.K = 3; s.verify_rows = 4;
            if (i % 3 == 0) { s.accept = 3; s.emitted = 4; s.committed = 4; }
            else if (i % 3 == 1) { s.accept = 1; s.rejected = true; s.emitted = 2; s.committed = 2;
                                   s.rollback = true; }
            else { s.accept = 2; s.emitted = 2; s.committed = 2; s.remaining = 2; }
            v.push_back(s);
        }
        Expect x; x.proposed = 24; x.verify_rows = 32; x.spec_streams = 8; x.decode_streams = 8;
        x.steps = 1; x.all_accepted = 3; x.rejected = 3; x.truncated = 2;
        x.reached = 3 * 3 + 3 * 2 + 2 * 2;      // 9 + 6 + 4 = 19
        x.accepted = 3 * 3 + 3 * 1 + 2 * 2;     // 9 + 3 + 4 = 16
        x.committed = 3 * 4 + 3 * 2 + 2 * 2;    // 12 + 6 + 4 = 22
        x.wasted = 32 - 22;
        scenario("S9 eight streams mixed", v, 0, 1, x);
        Fixture f;
        if (f.ok) {
            run_step(f.t, 1, 0, v);
            const Counts &b8 = f.t.by_s(8);
            CHECK(b8.steps == 1 && b8.proposed == 24 && b8.committed == 22, "S9 by_S[8]");
            const Counts &bk = f.t.bucket(3);
            CHECK(bk.steps == 1 && bk.proposed == 24, "S9 bucket 5-8");
        }
    }

    // ---- S10 conditional survival in the periodic aggregate ---------------
    {
        std::vector<Stream> v;
        Stream a; a.slot = 0; a.K = 2; a.verify_rows = 3; a.accept = 2; a.emitted = 3; a.committed = 3;
        Stream b; b.slot = 1; b.K = 2; b.verify_rows = 3; b.accept = 0; b.rejected = true;
        b.emitted = 1; b.committed = 1;
        Stream c; c.slot = 2; c.K = 2; c.verify_rows = 3; c.accept = 1; c.rejected = true;
        c.emitted = 2; c.committed = 2;
        v = {a, b, c};
        Fixture f;
        if (f.ok) {
            run_step(f.t, 128, 0, v);
            const std::string agg = f.record("periodic");
            CHECK(!agg.empty(), "S10 no periodic aggregate");
            if (!agg.empty()) {
                const size_t at = agg.find("\"cond_survival_by_pos\":[");
                CHECK(at != std::string::npos, "S10 cond_survival_by_pos missing");
                if (at != std::string::npos) {
                    const char *p = agg.c_str() + at + std::strlen("\"cond_survival_by_pos\":[");
                    double c0 = std::strtod(p, nullptr);
                    const char *q = std::strchr(p, ',');
                    double c1 = q ? std::strtod(q + 1, nullptr) : -1;
                    CHECK(c0 > 0.666 && c0 < 0.667, "S10 cond[0] %g != 2/3", c0);
                    CHECK(c1 > 0.499 && c1 < 0.501, "S10 cond[1] %g != 1/2", c1);
                }
                CHECK(agg.find("\"proposed_by_pos\":[3,3]") != std::string::npos,
                      "S10 proposed_by_pos != [3,3]");
                CHECK(agg.find("\"reached_by_pos\":[3,2]") != std::string::npos,
                      "S10 reached_by_pos != [3,2]");
                CHECK(agg.find("\"accepted_by_pos\":[2,1]") != std::string::npos,
                      "S10 accepted_by_pos != [2,1]");
            }
        }
    }

    // ---- S11 silent clamp: committed rewritten, no external marker --------
    {
        Fixture f;
        if (f.ok) {
            Stream s; s.slot = 9; s.gen = 1; s.K = 4; s.verify_rows = 5; s.accept = 4;
            s.emitted = 5; s.committed = 1;   // only one token actually reached the sink
            run_step(f.t, 1, 0, {s});
            const TotalStats &T = f.t.total_stats();
            // The verifier accepted 4 drafts; only 1 token reached the sink.
            CHECK(T.committed == 1, "S11 committed %llu (true value 1)", (unsigned long long)T.committed);
            CHECK(T.accepted == 1 && T.reached == 1,
                  "S11 accepted/reached clamped to %llu/%llu (verifier accepted 4)",
                  (unsigned long long)T.accepted, (unsigned long long)T.reached);
            CHECK(T.proposed == 4, "S11 proposed %llu", (unsigned long long)T.proposed);
            CHECK(f.t.invariant_clamps() == 2, "S11 invariant_clamps %llu",
                  (unsigned long long)f.t.invariant_clamps());
            const std::string rec = f.record("step");
            CHECK(!rec.empty(), "S11 no step record");
            CHECK(!rec.empty() && rec.find("invariant_clamps") == std::string::npos,
                  "S11 clamp is not reported in the step record");
            CHECK(!f.any_record_has("invariant_clamps"),
                  "S11 clamp is not reported in any record");
            std::printf("S11 observed: proposed=%llu reached=%llu accepted=%llu committed=%llu "
                        "invariants=%llu truncated=%llu\n",
                        (unsigned long long)T.proposed, (unsigned long long)T.reached,
                        (unsigned long long)T.accepted, (unsigned long long)T.committed,
                        (unsigned long long)f.t.invariant_clamps(),
                        (unsigned long long)T.truncated);
            check_identities(f.t, "S11");
        }
    }

    // ---- S12 non-emitting decode run is invisible -------------------------
    {
        Fixture f;
        if (f.ok) {
            f.t.begin_step_at(1000);
            f.t.begin_plan(1);
            // engine guards add_stream on row_emitting(flags & 2); a run with no
            // emitting row simply never reaches the telemetry.
            CHECK(!row_emitting(1u) && row_emitting(2u) && row_emitting(3u), "S12 row_emitting");
            f.t.finalize_step_queued(1, 0, 2000);
            CHECK(f.t.total_stats().steps == 0, "S12 a step with no telemetry-visible run is not counted");
            CHECK(f.record("step").empty(), "S12 no record for an invisible run");
        }
    }

    return finish("f02_accounting");
}
