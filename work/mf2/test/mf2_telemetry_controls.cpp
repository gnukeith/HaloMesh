// mf2_telemetry_controls.cpp - F2 producer accounting controls (header level).
// Compiles against the real runtime/src/spec_telemetry.hpp of the tree under
// test. No engine, no HIP, no service, no listener: one private AF_UNIX
// SOCK_SEQPACKET socketpair per scenario, drained between calls.
#include "spec_telemetry.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/socket.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

using namespace hmrt::spec_telem;

static int g_checks = 0, g_fail = 0;
#define CHECK(c) do { ++g_checks; if (!(c)) { ++g_fail; \
    std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

// New producer fields exist only on the patched tree. One harness must compile
// against both, so the new invariants are probed and reported as unmet when the
// field is absent.
template <class T, class = void> struct has_unsub : std::false_type {};
template <class T>
struct has_unsub<T, std::void_t<decltype(std::declval<T>().unsubmitted_known_bytes),
                                decltype(std::declval<T>().unsubmitted_unknown_records)>>
    : std::true_type {};

template <class T, class = void> struct has_note_unsent : std::false_type {};
template <class T>
struct has_note_unsent<T, std::void_t<decltype(std::declval<T &>().note_unsent(
                                std::declval<const LineBuffer &>()))>> : std::true_type {};

struct FakeClock { uint64_t t = 1000000; };
static uint64_t fake_now(void *ctx) {
    auto *c = static_cast<FakeClock *>(ctx);
    c->t += 1000;
    return c->t;
}

struct Pair { int w = -1, r = -1; };
static Pair make_pair() {
    int sv[2];
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) != 0) { std::perror("socketpair"); std::exit(2); }
    if (::fcntl(sv[0], F_SETFL, O_NONBLOCK) != 0) { std::perror("fcntl"); std::exit(2); }
    Pair p; p.w = sv[0]; p.r = sv[1];
    return p;
}
static std::vector<std::string> drain_frames(Pair &p) {
    std::vector<std::string> out;
    std::vector<char> buf(kMaxRecordBytes + 4096);
    for (;;) {
        const ssize_t n = ::recv(p.r, buf.data(), buf.size(), MSG_DONTWAIT);
        if (n <= 0) break;
        out.emplace_back(buf.data(), size_t(n));
    }
    return out;
}
// One completed all-accepted speculative stream, the ordinary shape.
static void one_good_stream(SpecState &st, uint32_t slot, uint64_t gen, uint32_t k) {
    CHECK(st.add_stream(slot, k, k + 1u, true, DraftSource::Suffix, gen));
    VerifyObservation obs;
    obs.reached = k;
    obs.accepted = k;
    obs.committed = k + 1u;
    obs.verify_rows = k + 1u;
    obs.outcome = StreamOutcome::AllAccepted;
    obs.stop = StopReason::None;
    TokenDelivery d;
    d.accepted = k + 1u;
    CHECK(st.complete_stream(slot, obs, false, gen, &d));
}

// ---------------------------------------------------------------- D2 control
// A drain whose teardown did not finish must never read as a completed capture.
static void control_drain_verdict() {
    for (int complete = 0; complete <= 1; ++complete) {
        FakeClock clk;
        Pair p = make_pair();
        auto st = std::make_unique<SpecState>();
        st->clock = &fake_now;
        st->clock_ctx = &clk;
        st->run_id = 0xfeedfaceULL;
        DiagChannel ch;
        st->diag = &ch;
        CHECK(st->sink.start(p.w));
        st->begin_step_at(clk.t);
        one_good_stream(*st, 0u, 1u, 3u);
        CHECK(st->finalize_step_sink(1u, 0, 0u));
        const bool ok = st->emit_drain_sink(1u, complete != 0);
        DiagnosticSnapshot s;
        CHECK(ch.read(s));
        if (complete) {
            CHECK(ok);
            CHECK(s.drain_ok);
            CHECK(s.final_complete);
        } else {
            CHECK(!ok);
            CHECK(!s.drain_ok);
            CHECK(!s.final_complete);
        }
        (void)drain_frames(p);
        ::close(p.r);
    }
}

// The new fields exist only on the patched tree, so every access goes through a
// dependent context: a discarded if-constexpr branch in a plain function is
// still type-checked, but in a template it is never instantiated.
template <class H = OutputHealth>
static void check_unsub_health(const H &h) {
    if constexpr (has_unsub<H>::value) {
        CHECK(h.unsubmitted_known_bytes > 0u);
        CHECK(h.unsubmitted_unknown_records == 0u);
    } else {
        CHECK(!"unsubmitted length accounting is absent");
    }
}

template <class S = DiagnosticSnapshot>
static void check_unsub_snapshot(const S &s) {
    if constexpr (has_unsub<S>::value) {
        CHECK(s.unsubmitted_known_bytes > 0u);
        CHECK(!s.drain_ok);
    } else {
        CHECK(!"diagnostic unsubmitted accounting is absent");
    }
}

// ------------------------------------------------------------- D4/O1 control
// Saturated counters push the split summary past the 4096-byte framing bound.
// The frame must never be emitted oversized, the loss must be counted, the
// terminator must still land, the record/byte ledger must still balance, and a
// built-and-measured frame must be accounted as a known unsubmitted length.
static void control_summary_overflow() {
    FakeClock clk;
    Pair p = make_pair();
    auto st = std::make_unique<SpecState>();
    st->clock = &fake_now;
    st->clock_ctx = &clk;
    st->run_id = 0xabcdef01ULL;
    DiagChannel ch;
    st->diag = &ch;
    CHECK(st->sink.start(p.w));
    st->begin_step_at(clk.t);
    for (uint32_t s = 0; s < 8u; ++s) one_good_stream(*st, s, 1u, 16u);
    CHECK(st->finalize_step_sink(1u, 0, 0u));

    // Max-state fixture: every serialized counter at its widest decimal form.
    const uint64_t M = std::numeric_limits<uint64_t>::max();
    TotalStats &t = st->total;
    t.steps = t.decode_steps = t.decode_streams = t.spec_streams = t.plain_streams = M;
    t.proposed = t.reached = t.accepted = t.committed = t.verify_rows = M;
    t.wasted_verify_rows = t.all_accepted = t.rejected = t.truncated = M;
    t.plain = t.cancelled = t.failed_streams = t.failed_steps = M;
    t.draft_ns = t.proposal_ns = t.verify_ns = t.rollback_ns = t.wall_ns = M;
    for (uint32_t i = 0; i < kMaxK; ++i) {
        t.proposed_by_pos[i] = t.reached_by_pos[i] = t.accepted_by_pos[i] = M;
        t.rejection_depth_hist[i] = M;
    }
    t.pos_overflow_proposed = t.pos_overflow_reached = t.pos_overflow_accepted = M;
    t.rejection_depth_overflow = M;
    st->max_proposed_seen = kMaxK;
    st->slot_gen_overflow = M;
    for (uint32_t b = 0; b < kBucketCount; ++b) {
        Counts &c = st->buckets[b];
        c.steps = c.decode_streams = c.spec_streams = c.plain_streams = M;
        c.failed_streams = c.failed_steps = c.proposed = c.reached = c.accepted = M;
        c.committed = c.verify_rows = c.wasted_verify_rows = c.all_accepted = M;
        c.rejected = c.truncated = c.plain = c.cancelled = M;
        c.draft_ns = c.proposal_ns = c.verify_ns = c.rollback_ns = c.wall_ns = M;
    }
    st->invalid.slot_streams = st->invalid.slot_planned_proposed = M;
    st->invalid.slot_planned_verify_rows = st->invalid.capacity_streams = M;
    st->invalid.capacity_planned_proposed = st->invalid.capacity_planned_verify_rows = M;
    st->invalid.capacity_cancels = st->invalid.unmatched_completions = st->invalid.clamps = M;
    st->unverified.failed_streams = st->unverified.failed_planned_proposed = M;
    st->unverified.failed_planned_verify_rows = st->unverified.cancelled_streams = M;
    st->unverified.cancelled_planned_proposed = st->unverified.cancelled_planned_verify_rows = M;
    st->unverified.cancelled_planned_unknown = st->unverified.partial_streams = M;
    st->unverified.partial_unreached = M;
    st->delivery.accepted = st->delivery.refused = st->delivery.suppressed = M;
    st->delivery.unattempted = st->delivery.streams = st->delivery.incomplete_streams = M;
    st->callback_ns = M;

    (void)drain_frames(p);                       // discard the step line first
    const bool ok = st->emit_drain_sink(1u, true);
    const OutputHealth h = st->sink.health();
    const auto frames = drain_frames(p);
    ::close(p.r);

    CHECK(!ok);                              // a lossy terminal drain is not a capture
    CHECK(st->split.aggregates == 1u);
    CHECK(st->split.summary_missing == 1u);   // the summary is accounted, not silent
    CHECK(st->split.end_written == 1u);       // the terminator still lands
    CHECK(h.loss_consistent());
    CHECK(h.records_attempted == h.records_written + h.dropped_records());
    CHECK(h.bytes_attempted == h.bytes_written + h.bytes_dropped);
    bool bounded = true;
    for (const auto &f : frames) if (f.size() > kMaxSplitSummaryBytes) bounded = false;
    CHECK(bounded);                           // never an oversized frame
    CHECK(!frames.empty());
    check_unsub_health(h);
    DiagnosticSnapshot s;
    CHECK(ch.read(s));
    check_unsub_snapshot(s);
}

// ------------------------------------------------------------- O2 control
// A frame whose formatter overflowed has an unknown length: it is a record, and
// it must never be guessed as bytes.
template <class ST = SpecState>
static void control_unknown_overflow() {
    auto st = std::make_unique<ST>();
    if constexpr (has_note_unsent<ST>::value) {
        LineBuffer known;
        known.ensure();
        known.append("0123456789", 10);
        st->note_unsent(known);
        CHECK(st->sink.unsubmitted_known_bytes == 10u);
        CHECK(st->sink.unsubmitted_unknown_records == 0u);
        LineBuffer unknown;
        unknown.ensure();
        unknown.overflow = true;
        unknown.size = 4242;
        st->note_unsent(unknown);
        CHECK(st->sink.unsubmitted_known_bytes == 10u);
        CHECK(st->sink.unsubmitted_unknown_records == 1u);
        const OutputHealth h = st->sink.health();
        CHECK(h.records_attempted == 2u && h.frames_dropped == 2u);
        CHECK(h.bytes_attempted == 0u && h.bytes_dropped == 0u);
        CHECK(h.loss_consistent());
    } else {
        CHECK(!"note_unsent classification is absent");
    }
}

// ------------------------------------------------- O4/O5/O6 retention controls
static void control_table_overflow_and_saturation() {
    FakeClock clk;
    auto st = std::make_unique<SpecState>();
    st->clock = &fake_now;
    st->clock_ctx = &clk;
    st->begin_step_at(clk.t);
    // 257 planned records in one step: the last one is refused into the census.
    uint32_t accepted_records = 0;
    for (uint32_t s = 0; s < kMaxSlots + 1u; ++s)
        if (st->add_stream(s % kMaxSlots, 2u, 3u, true, DraftSource::Suffix, 1u))
            ++accepted_records;
    CHECK(accepted_records == kMaxSlots);
    CHECK(st->scratch.invalid.capacity_streams == 1u);
    st->finalize_step_sink(1u, 0, 0u);
    std::printf("capacity census: run=%llu scratch=%llu\n",
                (unsigned long long)st->invalid.capacity_streams,
                (unsigned long long)st->scratch.invalid.capacity_streams);
    CHECK(st->invalid.capacity_streams == 1u);

    // 257 distinct (slot, generation) pairs: the table stops at kMaxSlotGens.
    auto st2 = std::make_unique<SpecState>();
    st2->clock = &fake_now;
    st2->clock_ctx = &clk;
    // One step per generation: the record table is per step, the generation
    // table is per run.
    for (uint32_t g = 0; g < kMaxSlotGens + 1u; ++g) {
        st2->begin_step_at(clk.t);
        CHECK(st2->add_stream(0u, 2u, 3u, true, DraftSource::Suffix, g));
        VerifyObservation obs;
        obs.reached = 2u; obs.accepted = 2u; obs.committed = 3u; obs.verify_rows = 3u;
        obs.outcome = StreamOutcome::AllAccepted;
        CHECK(st2->complete_stream(0u, obs, false, g));
        st2->finalize_step_sink(uint64_t(g) + 1u, 0, 0u);
    }
    std::printf("gen table: count=%u overflow=%llu\n", st2->slot_gen_count,
                (unsigned long long)st2->slot_gen_overflow);
    CHECK(st2->slot_gen_count == kMaxSlotGens);
    CHECK(st2->slot_gen_overflow == 1u);

    // Saturating add must not wrap.
    const uint64_t M = std::numeric_limits<uint64_t>::max();
    CHECK(sat_add(M, 1u) == M);
    CHECK(sat_add(M, M) == M);
    CHECK(sat_add(1u, 2u) == 3u);
}

// --------------------------------------------------------------- C0 control
// A clean run must emit byte-identical frames on both trees.
static void control_dump_clean(const char *path) {
    FakeClock clk;
    Pair p = make_pair();
    auto st = std::make_unique<SpecState>();
    st->clock = &fake_now;
    st->clock_ctx = &clk;
    st->run_id = 0x0123456789abcdefULL;
    DiagChannel ch;
    st->diag = &ch;
    CHECK(st->sink.start(p.w));
    for (uint64_t step = 1; step <= 3u; ++step) {
        st->begin_step_at(clk.t);
        one_good_stream(*st, uint32_t(step % 4u), step, 3u);
        TokenDelivery d;
        (void)d;
        CHECK(st->finalize_step_sink(step, 0, 0u));
    }
    (void)st->emit_drain_sink(3u, true);
    const auto frames = drain_frames(p);
    ::close(p.r);
    FILE *f = std::fopen(path, "wb");
    if (!f) { std::perror("fopen"); std::exit(2); }
    for (const auto &fr : frames) { std::fwrite(fr.data(), 1, fr.size(), f); }
    std::fclose(f);
    std::printf("dump frames=%zu bytes=%zu\n", frames.size(), [&]{
        size_t n = 0; for (const auto &fr : frames) n += fr.size(); return n; }());
}

int main(int argc, char **argv) {
    const char *dump = nullptr;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--dump") == 0) dump = argv[i + 1];
    if (dump) { control_dump_clean(dump); }
    control_drain_verdict();
    control_summary_overflow();
    control_unknown_overflow();
    control_table_overflow_and_saturation();
    std::printf("mf2_telemetry_controls checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
