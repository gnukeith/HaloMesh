// f02_common.hpp -- shared blind-test helpers for the cycle/d62 telemetry review.
// Uses only the public surface of spec_telemetry.hpp; no engine, no network.
#ifndef F02_COMMON_HPP
#define F02_COMMON_HPP

#include "spec_telemetry.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

using namespace hmrt::spec_telem;

static int g_checks = 0;
static int g_fail = 0;

#define CHECK(cond, ...)                                                             \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            ++g_fail;                                                                \
            std::printf("FAIL %s:%d [%s] ", __FILE__, __LINE__, #cond);              \
            std::printf(__VA_ARGS__);                                                \
            std::printf("\n");                                                       \
        }                                                                            \
    } while (0)

static int finish(const char *name) {
    std::printf("%s: %d checks, %d failures\n", name, g_checks, g_fail);
    return g_fail ? 1 : 0;
}

// Anonymous, unnamed, connected AF_UNIX SOCK_SEQPACKET pair. No path, no listener,
// no external connection. Writer end is handed to telemetry (which owns and closes it).
struct Pair {
    int w = -1;
    int r = -1;
    std::vector<std::string> got;

    bool open_pair() {
        int sv[2];
        if (::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv) != 0) {
            std::perror("socketpair");
            return false;
        }
        w = sv[0];
        r = sv[1];
        const int fl = ::fcntl(w, F_GETFL, 0);
        if (fl < 0 || ::fcntl(w, F_SETFL, fl | O_NONBLOCK) != 0) {
            std::perror("fcntl O_NONBLOCK");
            return false;
        }
        return true;
    }
    int hand_over() { const int fd = w; w = -1; return fd; }
    // Read every queued message without blocking. Returns number of messages read.
    size_t drain() {
        size_t n = 0;
        static char buf[kMaxRecordBytes + 4096];
        for (;;) {
            const ssize_t k = ::recv(r, buf, sizeof buf, MSG_DONTWAIT);
            if (k < 0) break;
            got.emplace_back(buf, size_t(k));
            ++n;
        }
        return n;
    }
    void close_reader() { if (r >= 0) { ::close(r); r = -1; } }
    void close_writer() { if (w >= 0) { ::close(w); w = -1; } }
    ~Pair() { close_writer(); close_reader(); }
};

static bool json_num(const std::string &s, const char *key, double &out) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t at = s.find(pat);
    if (at == std::string::npos) return false;
    const char *p = s.c_str() + at + pat.size();
    char *end = nullptr;
    out = std::strtod(p, &end);
    return end != p;
}
static bool json_has(const std::string &s, const char *key) {
    return s.find(std::string("\"") + key + "\"") != std::string::npos;
}

// One synthetic engine run, expressed the way forward_execute drives telemetry.
struct Stream {
    uint32_t slot = 0;
    uint64_t gen = 1;
    uint32_t K = 0;               // proposed drafts
    uint32_t verify_rows = 1;     // rows in the run
    uint32_t accept = 0;          // drafts the verifier accepted
    bool rejected = false;        // verifier rejected (sampled) at depth accept
    bool decision = true;         // false => token-compare fallback, no VerifierDecision
    uint32_t emitted = 0;         // tokens in emitted_tokens
    uint32_t committed = 0;       // sink.emit calls that actually ran
    uint32_t remaining = 0xFFFFFFFFu;
    uint32_t eos = 0;
    uint32_t eos_at = 0xFFFFFFFFu;
    uint32_t eos_draft_at = 0xFFFFFFFFu; // draft index that *is* the eos token
    bool rollback = false;
    bool cancel = false;
    bool complete = true;
    bool residual_equals_draft = false;
    DraftSource source = DraftSource::DSpark;
    bool greedy = true;
};

struct Built {
    std::vector<uint32_t> drafts;
    std::vector<uint32_t> emitted;
    VerifierDecision decision;
    VerifyObservation obs;
};

static const uint32_t kDraftBase = 700001u;    // distinctive: must never appear in a record
static const uint32_t kResidualBase = 800001u; // distinctive: must never appear in a record

static Built build(const Stream &s) {
    Built b;
    for (uint32_t i = 0; i < s.K; ++i) b.drafts.push_back(kDraftBase + i);
    for (uint32_t i = 0; i < s.emitted; ++i) {
        if (i < s.accept && i < s.K) b.emitted.push_back(b.drafts[i]);
        else if (s.rejected && i == s.accept && s.residual_equals_draft && s.accept < s.K)
            b.emitted.push_back(b.drafts[s.accept]);
        else b.emitted.push_back(kResidualBase + i);
    }
    if (s.eos_draft_at < b.drafts.size()) b.drafts[s.eos_draft_at] = s.eos;
    if (s.eos_at < b.emitted.size()) b.emitted[s.eos_at] = s.eos;
    if (s.eos_draft_at < b.emitted.size()) b.emitted[s.eos_draft_at] = s.eos;
    if (s.decision) {
        if (s.rejected) { b.decision.valid = true; b.decision.rejected = true; b.decision.accepted = s.accept; }
        else b.decision = decision_from_tokens(b.drafts.data(), s.K, b.emitted.data(), uint32_t(b.emitted.size()));
    }
    const VerifierDecision *dp = (s.decision && s.K) ? &b.decision : nullptr;
    b.obs = observe_verify_decision(s.K ? b.drafts.data() : nullptr, s.K, b.emitted.data(),
                                   s.committed, s.verify_rows, s.remaining, s.eos, dp);
    return b;
}

static uint64_t g_clock = 1000000ull;

static void run_step(SpecTelemetry &t, uint64_t engine_steps, int status, std::vector<Stream> streams) {
    const uint64_t t0 = g_clock;
    g_clock += 1000000ull;
    t.begin_step_at(t0);
    uint32_t rows = 0;
    for (const auto &s : streams) rows += s.verify_rows;
    t.begin_plan(rows);
    for (const auto &s : streams) if (s.cancel) t.note_cancel(int(s.slot), s.gen);
    for (const auto &s : streams)
        if (!s.cancel) t.add_stream(s.slot, s.K, s.verify_rows, s.greedy, s.source, s.gen);
    t.add_phase_ns(Phase::Draft, 111);
    t.add_phase_ns(Phase::Proposal, 222);
    t.add_phase_ns(Phase::Verify, 333);
    for (const auto &s : streams) {
        if (s.cancel || !s.complete) continue;
        const Built b = build(s);
        t.complete_stream(s.slot, b.obs, s.rollback, s.gen);
    }
    t.add_phase_ns(Phase::Rollback, 44);
    t.finalize_step_queued(engine_steps, status, t0 + 500000ull);
    t.maybe_emit_periodic_queued(engine_steps);
}

struct Sum { uint64_t steps=0, decode_steps=0, decode_streams=0, spec_streams=0, plain_streams=0,
    proposed=0, reached=0, accepted=0, committed=0, verify_rows=0, wasted=0, all_accepted=0,
    rejected=0, truncated=0, plain=0, cancelled=0, failed_streams=0, failed_steps=0,
    draft_ns=0, proposal_ns=0, verify_ns=0, rollback_ns=0, wall_ns=0; };

static void acc(Sum &d, const Counts &c) {
    d.steps += c.steps; d.decode_steps += c.decode_steps; d.decode_streams += c.decode_streams;
    d.spec_streams += c.spec_streams; d.plain_streams += c.plain_streams;
    d.proposed += c.proposed; d.reached += c.reached; d.accepted += c.accepted;
    d.committed += c.committed; d.verify_rows += c.verify_rows;
    d.wasted += c.wasted_verify_rows; d.all_accepted += c.all_accepted;
    d.rejected += c.rejected; d.truncated += c.truncated; d.plain += c.plain;
    d.cancelled += c.cancelled; d.failed_streams += c.failed_streams;
    d.failed_steps += c.failed_steps; d.draft_ns += c.draft_ns; d.proposal_ns += c.proposal_ns;
    d.verify_ns += c.verify_ns; d.rollback_ns += c.rollback_ns; d.wall_ns += c.wall_ns;
}
static void acc_slot(Sum &d, const SlotStats &c) {
    d.decode_streams += c.spec_streams + c.plain_streams + c.failed_streams;
    d.spec_streams += c.spec_streams; d.plain_streams += c.plain_streams;
    d.proposed += c.proposed; d.reached += c.reached; d.accepted += c.accepted;
    d.committed += c.committed; d.verify_rows += c.verify_rows; d.wasted += c.wasted_verify_rows;
    d.all_accepted += c.all_accepted; d.rejected += c.rejected; d.truncated += c.truncated;
    d.plain += c.plain; d.cancelled += c.cancelled; d.failed_streams += c.failed_streams;
}

static void check_identities(SpecTelemetry &t, const char *label) {
    const TotalStats &T = t.total_stats();
    uint64_t pp = 0, pr = 0, pa = 0, rd = 0;
    for (uint32_t p = 0; p < kMaxK; ++p) {
        pp += T.proposed_by_pos[p]; pr += T.reached_by_pos[p]; pa += T.accepted_by_pos[p];
        rd += T.rejection_depth_hist[p];
    }
    CHECK(pp + T.pos_overflow_proposed == T.proposed, "%s pos-proposed %llu+%llu vs %llu", label,
          (unsigned long long)pp, (unsigned long long)T.pos_overflow_proposed, (unsigned long long)T.proposed);
    CHECK(pr + T.pos_overflow_reached == T.reached, "%s pos-reached mismatch", label);
    CHECK(pa + T.pos_overflow_accepted == T.accepted, "%s pos-accepted mismatch", label);
    CHECK(T.accepted <= T.reached && T.reached <= T.proposed, "%s order accepted<=reached<=proposed", label);
    CHECK(T.committed <= T.verify_rows, "%s committed<=verify_rows", label);
    CHECK(T.wasted_verify_rows == T.verify_rows - T.committed, "%s waste %llu vs %llu", label,
          (unsigned long long)T.wasted_verify_rows,
          (unsigned long long)(T.verify_rows - T.committed));
    CHECK(T.decode_streams == T.spec_streams + T.plain_streams + T.failed_streams,
          "%s stream partition", label);
    CHECK(T.all_accepted + T.rejected + T.truncated + T.plain ==
              T.decode_streams - T.failed_streams, "%s outcome partition", label);
    CHECK(rd + T.rejection_depth_overflow == T.rejected, "%s rejection depth histogram %llu+%llu vs %llu",
          label, (unsigned long long)rd, (unsigned long long)T.rejection_depth_overflow,
          (unsigned long long)T.rejected);

    Sum slot_sum{}, bys_sum{}, bucket_sum{};
    for (uint32_t s = 0; s < kMaxSlots; ++s) acc_slot(slot_sum, t.slot_stats(s));
    for (uint32_t s = 1; s <= kMaxSlots; ++s) acc(bys_sum, t.by_s(s));
    for (uint32_t b = 0; b < kBucketCount; ++b) acc(bucket_sum, t.bucket(b));

    CHECK(slot_sum.proposed == T.proposed && slot_sum.reached == T.reached &&
          slot_sum.accepted == T.accepted && slot_sum.committed == T.committed &&
          slot_sum.verify_rows == T.verify_rows && slot_sum.wasted == T.wasted_verify_rows &&
          slot_sum.all_accepted == T.all_accepted && slot_sum.rejected == T.rejected &&
          slot_sum.truncated == T.truncated && slot_sum.plain == T.plain &&
          slot_sum.cancelled == T.cancelled && slot_sum.failed_streams == T.failed_streams &&
          slot_sum.spec_streams == T.spec_streams && slot_sum.plain_streams == T.plain_streams,
          "%s per-slot sums != totals", label);
    CHECK(bys_sum.proposed == bucket_sum.proposed && bys_sum.committed == bucket_sum.committed &&
          bys_sum.rejected == bucket_sum.rejected && bys_sum.wasted == bucket_sum.wasted &&
          bys_sum.steps == bucket_sum.steps, "%s by_S sums != bucket sums", label);
    CHECK(bys_sum.proposed <= T.proposed && bys_sum.committed <= T.committed,
          "%s by_S exceeds totals", label);

    DiagnosticSnapshot d{};
    const bool ok = t.diagnostics(d);
    CHECK(ok, "%s diagnostics unreadable", label);
    if (ok) {
        CHECK(d.loss_consistent(), "%s loss ledger inconsistent: attempted=%llu written=%llu frames=%llu "
              "failures=%llu bytes=%llu/%llu/%llu detail=%llu/%llu/%llu", label,
              (unsigned long long)d.records_attempted, (unsigned long long)d.records_written,
              (unsigned long long)d.frames_dropped, (unsigned long long)d.write_failures,
              (unsigned long long)d.bytes_attempted, (unsigned long long)d.bytes_written,
              (unsigned long long)d.bytes_dropped, (unsigned long long)d.detail_attempted,
              (unsigned long long)d.detail_written, (unsigned long long)d.detail_dropped);
        CHECK(d.proposed == T.proposed && d.committed == T.committed && d.rejected == T.rejected &&
              d.wasted == T.wasted_verify_rows, "%s diag snapshot != totals", label);
    }
}

#endif
