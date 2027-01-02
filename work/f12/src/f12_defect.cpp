// F12 defect demonstration: two identical steps, one fully delivered and one
// refused by the client callback. Built twice against the supplied base tree and
// against the patched tree; each build asserts what its own tree does.
//   base build    -> the two telemetry frames are byte-identical (defect)
//   patched build -> the frames differ and carry the delivery census (fixed)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "f12_standin.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::spec_telem;

static int g_checks = 0;
static int g_failures = 0;
#define CHECK(expr)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(expr)) {                                                           \
            std::printf("FAIL %d: %s\n", __LINE__, #expr);                       \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

static uint64_t g_now = 5'000'000'000ull;
static uint64_t script_clock(void *) { return g_now; }

struct Stub {
    size_t calls = 0;
    size_t refuse_at = 0;
    std::vector<uint32_t> tokens;
};
static int stub_cb(void *ctx, const hm_token_event_t *ev) {
    Stub *s = static_cast<Stub *>(ctx);
    ++s->calls;
    s->tokens.push_back(ev->token_id);
    if (s->refuse_at && s->calls == s->refuse_at) return 1;
    return 0;
}

static std::string read_tmp(FILE *fp) {
    std::fflush(fp);
    std::fseek(fp, 0, SEEK_END);
    const long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) s.resize(std::fread(s.data(), 1, size_t(n), fp));
    return s;
}

static std::string run_one(uint64_t run_id, size_t refuse_at, int status) {
    Engine e;
    e.cfg.rank = 0;
    e.plan.step_id = 77;
    e.plan.slots.resize(1);
    e.plan.slots[0].seq_id = 9000u;
    e.plan.slots[0].kind = 0;
    e.spec_telemetry.set_clock(&script_clock, nullptr);
    CHECK(e.spec_telemetry.configure(true, run_id));
    SeqState st;
    st.seq_id = 9000u;
    st.slot = 0;
    st.alloc_gen = 3;
    Stub stub;
    stub.refuse_at = refuse_at;
    TokenSink sink{e, stub_cb, &stub};
    SpecTelemetry &t = e.spec_telemetry;
    t.begin_step_at(g_now);
    t.begin_plan(3u);
    CHECK(t.add_stream(0u, 2u, 3u, true, DraftSource::DSpine2, 3u));
    const uint32_t drafts[2] = {11u, 12u};
    const uint32_t tokens[3] = {11u, 12u, 13u};
    uint32_t committed = 0;
    for (uint32_t tok : tokens) {
        sink.emit(st, 0u, tok);
        ++committed;
    }
    const VerifierDecision decision = decision_from_tokens(drafts, 2u, tokens, committed);
    const VerifyObservation obs =
        observe_verify_decision(drafts, 2u, tokens, committed, 3u,
                                std::numeric_limits<uint32_t>::max(), 0u, &decision);
#ifdef F12_HAS_DELIVERY
    TokenDelivery d;
    d.accepted = sink.delivered_accepted;
    d.refused = sink.delivered_refused;
    d.suppressed = sink.delivered_suppressed;
    d.unattempted = sink.delivered_unattempted;
    CHECK(t.complete_stream(0u, obs, false, 3u, &d));
#else
    CHECK(t.complete_stream(0u, obs, false, 3u));
#endif
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    t.finalize_step(fp, 1u, status, g_now);
    std::string line = read_tmp(fp);
    std::fclose(fp);
    t.stop_output();
    return line;
}

int main() {
    // Same engine status in both runs so only delivery can differ.
    const std::string delivered = run_one(0xABCDEF01ull, 0u, 0);
    const std::string refused = run_one(0xABCDEF01ull, 2u, 0);
    std::printf("delivered_frame_bytes=%zu refused_frame_bytes=%zu\n", delivered.size(),
                refused.size());
    std::printf("frames_identical=%d\n", delivered == refused ? 1 : 0);
    const bool has_delivery_field = delivered.find("\"delivered_accepted\"") != std::string::npos;
    std::printf("has_delivery_field=%d\n", has_delivery_field ? 1 : 0);
#ifdef F12_HAS_DELIVERY
    CHECK(has_delivery_field);
    CHECK(delivered != refused);
    CHECK(delivered.find("\"delivered_accepted\":3,\"delivered_refused\":0") !=
          std::string::npos);
    CHECK(refused.find("\"delivered_accepted\":1,\"delivered_refused\":1,"
                       "\"delivered_suppressed\":1") != std::string::npos);
#else
    // The defect: telemetry cannot tell a delivered stream from a refused one.
    CHECK(!has_delivery_field);
    CHECK(delivered == refused);
#endif
    std::printf("f12_defect_checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
