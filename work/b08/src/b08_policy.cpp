// B08 alternate learned-draft policy: per-stream credits + rotation, no concurrency cliff.
//
// It only chooses how many learned drafts a stream may claim. Every capacity decision is
// still made by the real allocate_drafts, which this file calls through the `source`
// callback, so the row budget and the frozen-plan invariants are enforced by shipped code.
// A top-up is kept only if the stream gains a draft AND no other stream loses one, which
// makes the alternate plan dominate the source plan stream by stream.
#include "runtime_internal.hpp"
#include "b08_hook.hpp"
#include "b08_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace b08 {
namespace {

using hmrt::DraftQuota;
using hmrt::Engine;
using hmrt::SeqState;

struct State {
    bool enabled = false;
    bool prefer_slow = false;
    const Engine *engine = nullptr;
    std::vector<int32_t> credit; // indexed by sequence slot
    uint32_t cursor = 0;
    uint64_t calls = 0, topups = 0, rejected = 0;
    uint64_t src_total = 0, alt_total = 0, dominance_violations = 0;
};
State g;

constexpr int32_t kCreditCap = 8;

unsigned drafter_k(const Engine &e) {
    if (e.w.dfly) return hmrt::kDflyRows - 1;
    if (e.w.dspine2) return e.dspine2_k;
    return e.dspark_k;
}

// How many learned drafts this stream may claim beyond what the source granted.
// Returns 0 unless the source refused *only* because of the concurrency cliff.
unsigned want_for(const SeqState &s, const Engine &e, unsigned active, int stage) {
    if (s.finished || !(s.sp.flags & 1u)) return 0;
    if (s.suffix_hit) return 0; // a suffix hit is not a learned draft
    if (s.backed_off()) {
        const bool probe_due =
            s.backoff_steps % hmrt::kDraftProbeSteps == hmrt::kDraftProbeSteps - 1;
        if (!probe_due) return 0; // keep the source's evidence-based backoff
    }
    const unsigned limit = std::min<unsigned>(hmrt::kMaxDraftBlock, e.spec_multi_k);
    if (!limit) return 0;
    if (!e.adaptive || active <= e.spec_max_active) return 0; // the source would have granted
    const float ema = s.ema_accept;
    const unsigned band =
        ema < 1.75f ? 1u : (ema <= 2.3f ? 2u : std::max(2u, unsigned(ema * 2.f)));
    unsigned want = std::min(band, limit);
    want = std::min(want, drafter_k(e));
    if (e.w.dfly && s.processed + hmrt::kDflyRows > uint32_t(HM_CONTEXT_MAX)) return 0;
    if (e.w.dspine2 && s.processed + hmrt::kDspine2Rows > uint32_t(HM_CONTEXT_MAX)) return 0;
    if (s.processed >= uint32_t(HM_CONTEXT_MAX) - 1) return 0;
    unsigned remaining = uint32_t(HM_CONTEXT_MAX) - s.processed - 1;
    if (s.sp.max_tokens) {
        if (s.emitted >= s.sp.max_tokens) return 0;
        remaining = std::min(remaining, s.sp.max_tokens - s.emitted - 1);
    }
    want = std::min(want, remaining);
    if (stage == kStageVerify) want = std::min(want, s.available_drafts());
    return want;
}

int32_t credit_of(const SeqState &s) {
    if (s.slot < 0 || size_t(s.slot) >= g.credit.size()) return 0;
    return g.credit[size_t(s.slot)];
}

void update_credits(std::span<DraftQuota> slots, unsigned active, int stage) {
    for (const auto &q : slots) {
        const SeqState *s = q.seq;
        if (!s || s->slot < 0 || size_t(s->slot) >= g.credit.size()) continue;
        int32_t &c = g.credit[size_t(s->slot)];
        const bool eligible = want_for(*s, *g.engine, active, stage) > 0 || q.limit > 0;
        if (!q.granted && eligible) c = std::min(kCreditCap, c + 1);
        else if (q.granted) c = std::max<int32_t>(0, c - int32_t(q.granted));
    }
}

} // namespace

bool any_want(std::span<DraftQuota> slots, unsigned active, int stage) {
    if (!g.enabled || !g.engine) return false;
    for (const auto &q : slots)
        if (q.seq && !q.limit && want_for(*q.seq, *g.engine, active, stage)) return true;
    return false;
}

void topup(std::span<DraftQuota> slots, unsigned budget, unsigned active, int stage,
           void (*source)(std::span<DraftQuota>, unsigned)) {
    if (!g.enabled || !g.engine || slots.empty()) return;
    ++g.calls;
    const size_t n = slots.size();
    std::vector<unsigned> src_grant(n);
    for (size_t i = 0; i < n; ++i) {
        src_grant[i] = slots[i].granted;
        g.src_total += slots[i].granted;
    }

    std::vector<size_t> order;
    for (size_t i = 0; i < n; ++i) {
        const SeqState *s = slots[i].seq;
        if (!s || slots[i].limit) continue;
        if (!want_for(*s, *g.engine, active, stage)) continue;
        order.push_back(i);
    }
    if (!order.empty()) {
        std::rotate(order.begin(), order.begin() + (g.cursor % order.size()), order.end());
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const SeqState &sa = *slots[a].seq;
            const SeqState &sb = *slots[b].seq;
            if (credit_of(sa) != credit_of(sb)) return credit_of(sa) > credit_of(sb);
            if (g.prefer_slow && sa.emitted != sb.emitted) return sa.emitted < sb.emitted;
            return false;
        });
        g.cursor = (g.cursor + 1) % 65536u;
        for (size_t idx : order) {
            const unsigned want = want_for(*slots[idx].seq, *g.engine, active, stage);
            if (!want) continue;
            std::vector<unsigned> saved_limits(n), saved_grants(n);
            for (size_t i = 0; i < n; ++i) {
                saved_limits[i] = slots[i].limit;
                saved_grants[i] = slots[i].granted;
            }
            slots[idx].limit = want;
            source(slots, budget);
            bool ok = slots[idx].granted > src_grant[idx];
            for (size_t i = 0; ok && i < n; ++i)
                if (slots[i].granted < src_grant[i]) ok = false;
            if (ok) {
                ++g.topups;
                for (size_t i = 0; i < n; ++i) src_grant[i] = slots[i].granted;
            } else {
                ++g.rejected;
                for (size_t i = 0; i < n; ++i) {
                    slots[i].limit = saved_limits[i];
                    slots[i].granted = saved_grants[i];
                }
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        g.alt_total += slots[i].granted;
        if (slots[i].granted < src_grant[i]) ++g.dominance_violations;
    }
    update_credits(slots, active, stage);
}

// Facade used by the trace harness.
void Policy::reset(unsigned) {
    g.credit.assign(hmrt::kMaxSeqSlots, 0);
    g.cursor = 0;
    g.calls = g.topups = g.rejected = 0;
    g.src_total = g.alt_total = g.dominance_violations = 0;
    g.enabled = true;
}
void Policy::set_engine(const hmrt::Engine *e) { g.engine = e; }
void Policy::prefer_slow(bool value) { g.prefer_slow = value; }
void Policy::begin_step(unsigned, unsigned, unsigned, unsigned) {}
void Policy::begin_offer(unsigned, unsigned, unsigned) {}
void Policy::end_step() {}
uint64_t Policy::calls() const { return g.calls; }
uint64_t Policy::topups() const { return g.topups; }
uint64_t Policy::rejected() const { return g.rejected; }
uint64_t Policy::src_total() const { return g.src_total; }
uint64_t Policy::alt_total() const { return g.alt_total; }
uint64_t Policy::dominance_violations() const { return g.dominance_violations; }

Policy *install_policy() {
    static Policy policy;
    return &policy;
}

void disable_policy() { g.enabled = false; }

} // namespace b08
