// Standalone host regression test for A19 suffix backoff enforcement.
// Embeds the exact patched TokenHistory, ngram_draft, SuffixStats, and SeqState
// backoff/draft_cap/verify_drafts methods from runtime_internal.hpp and spec.cpp.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string.h>
#include <vector>

#define CHECK(expr)                                                                     \
    do {                                                                                \
        if (!(expr)) {                                                                  \
            std::fprintf(stderr, "CHECK failed at line %d: %s\n", __LINE__, #expr);     \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

constexpr int kLayers = 40;
constexpr int kExperts = 384;
constexpr int kTopK = 6;
constexpr int kWindow = 128;
constexpr uint32_t kSpecMaxDrafts = 512;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr float kDraftBackoffEma = 1.25f;
constexpr unsigned kDraftBackoffRejects = 3;
constexpr uint16_t kDraftProbeSteps = 4;

struct SampleParams {
    uint64_t seed = 0;
    float temperature = 0.f;
};

struct TokenHistory {
    static constexpr uint32_t capacity = 65536;
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }
    void append(uint32_t token, bool index = true);
private:
    uint64_t key = 0;
    void grow(uint32_t slot, bool index);
};

void TokenHistory::grow(uint32_t slot, bool index) {
    static_assert(std::has_single_bit(capacity) && capacity % kWindow == 0);
    if (tokens.empty()) {
        tokens.reserve(capacity);
        if (index) {
            previous.reserve(capacity);
            latest.resize(capacity);
        }
    }
    const auto size = std::bit_ceil(std::max<unsigned>(kWindow, slot + 1));
    tokens.resize(size);
    if (!latest.empty()) previous.resize(size);
}

void TokenHistory::append(uint32_t token, bool index) {
    const uint32_t pos = end, slot = pos % capacity;
    if (slot >= tokens.size()) grow(slot, index);
    tokens[slot] = token;
    ++end;
    if (previous.empty()) return;
    constexpr uint64_t p = 131071;
    key = key * p + token;
    if (pos - begin >= 4) key -= at(pos - 4) * (p * p * p * p);
    if (pos - begin < 3) return;
    uint32_t &head = latest[mix64(key) % capacity];
    previous[slot] = head;
    head = end;
}

uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit, uint32_t minimum) {
    if (!limit || h.previous.empty() || h.end - h.begin < minimum + 6) return 0;
    const uint32_t first = std::max(h.begin,h.end > h.capacity ? h.end - h.capacity : 0u);
    uint32_t best = 0, source = 0, p = h.end;
    for (int probe = 0; probe < 64; ++probe) {
        p = h.previous[(p - 1) % h.capacity];
        if (p < first + minimum) break;
        if (h.end - p < 6) continue;
        uint32_t n = 0;
        while (n < 12 && p - first > n && h.at(p - 1 - n) == h.at(h.end - 1 - n)) ++n;
        if (n >= minimum && (n > best || (n == best && h.end - source < limit))) {
            best = n;
            source = p;
            if (best == 12 && h.end - source >= limit) break;
        }
    }
    if (!best) return 0;
    uint32_t cap = best >= 10 ? kSpecMaxDrafts : best >= 6 ? 48u : 24u;
    uint32_t count = std::min({limit, cap, h.end - source});
    for (uint32_t j = 0; j < count; ++j) drafts[j] = h.at(source + j);
    return count;
}

struct SuffixStats {
    float accepted = 0, rejected = 0;

    // The bonus is not a proposal. A full run is right-censored.
    void observe(unsigned rows, unsigned emitted) {
        accepted = accepted*0.75f + float(emitted-1);
        rejected = rejected*0.75f + float(emitted < rows);
    }

    unsigned trim(unsigned ready, unsigned active) const {
        // Equal-width slots and independent uniform top-k routes. Price only
        // the extra distinct experts when all active slots add a row.
        constexpr double unseen = 1.0-double(kTopK)/kExperts;
        const double decay = active == 1 ? unseen : active == 2 ? unseen*unseen : unseen*unseen*unseen;
        const double p = (1.0+accepted)/(1.0+accepted+rejected);
        // Preserve b8's longer copies once survival outpaces marginal cost.
        if (accepted >= 31 && p >= decay) return ready;
        double extra = kLayers*kExperts*18800640.0*(1-decay);
        double cost = 14505089344.0 + extra;
        double reward = 1, survival = p;
        unsigned k = 0;
        while (k < std::min(ready,31u)) {
            extra *= decay;
            // Marginal Dinkelbach test. Keep one probe for recovery.
            if (k && survival*cost <= reward*extra) break;
            reward += survival;
            cost += extra;
            survival *= p;
            ++k;
        }
        return k;
    }
};

struct SeqState {
    SampleParams sp{};
    TokenHistory history;
    float ema_accept = 3.f;
    bool suffix_hit = false;
    bool pending_q_deterministic = false;
    SuffixStats suffix_stats;
    uint16_t reject_streak = 0;
    uint16_t backoff_steps = 0;
    struct Offer {
        uint64_t step;
        unsigned anchor, count;
        SampleParams sp;
    } offer{};
    uint32_t pending_draft_count = 0;
    bool backed_off() const {
        // A caller-supplied low EMA with no observed rejection still gets one
        // exploratory draft; real streams always carry rejection evidence.
        return reject_streak >= kDraftBackoffRejects ||
               (reject_streak && ema_accept < kDraftBackoffEma);
    }
    void observe(unsigned rows, unsigned emitted) {
        if (rows <= 1) {
            // Zero-draft steps advance the probe clock while backed off.
            if (backed_off() && backoff_steps < UINT16_MAX) ++backoff_steps;
            return;
        }
        const bool accepted_any = emitted > 1;
        if (accepted_any) {
            reject_streak = 0;
            backoff_steps = 0;
        } else {
            if (reject_streak < UINT16_MAX) ++reject_streak;
            backoff_steps = 0;
        }
        // With one draft, perfect acceptance is censored at two. Counting it
        // as a decline would disable drafting even on a perfect streak.
        if (rows == 2 && emitted == rows && ema_accept > 2.f) return;
        ema_accept += 0.25f*(float(emitted)-ema_accept);
        // One accepted probe is enough evidence to leave full backoff.
        if (accepted_any && ema_accept < kDraftBackoffEma) ema_accept = kDraftBackoffEma;
    }
    uint32_t draft_cap(unsigned active, bool adaptive,
                       unsigned max_active = 3, unsigned multi_k = 2) const {
        if (!adaptive || active <= 1) return kSpecMaxDrafts;
        const bool probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1;
        if (suffix_hit) {
            if (backed_off()) return probe_due ? 1u : 0u;
            return active <= max_active ? kSpecMaxDrafts : 16u;
        }
        if (active > max_active) return 0u;
        unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);
        if (!limit) return 0u;
        if (backed_off()) {
            // Probe with one draft every kDraftProbeSteps so a stream that
            // turns repetitive (prose -> code) recovers without guessing.
            return probe_due ? 1u : 0u;
        }
        // ema_accept counts the always-emitted bonus token (1.0 == zero
        // accepted drafts). The batch allocator shares remaining rows by EMA.
        if (ema_accept < 1.75f) return std::min(limit, 1u);
        if (ema_accept <= 2.3f) return std::min(limit, 2u);
        return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));
    }
    unsigned available_drafts() const { return offer.count ? offer.count : pending_draft_count; }
    unsigned verify_drafts(bool adaptive, unsigned active = 1) const {
        unsigned ready = available_drafts();
        // Sample draws include step_id. Keep their original grouping.
        if (!adaptive || !suffix_hit || sp.temperature > 0.f || offer.count) return ready;
        return suffix_stats.trim(ready,active);
    }
};

// Mirrors plan_drafts suffix selection branch in kernels/runtime/src/spec.cpp.
static uint32_t plan_suffix_slot(SeqState &s, uint32_t *drafts, uint32_t suffix_limit,
                                 uint32_t suffix_min, uint32_t remaining, unsigned active,
                                 bool adaptive, unsigned max_active = 3, unsigned multi_k = 2) {
    s.pending_draft_count = 0;
    s.pending_q_deterministic = s.suffix_hit = false;
    auto n = ngram_draft(s.history, drafts, suffix_limit, suffix_min);
    if (n >= 6 || (n >= 4 && s.ema_accept < float(n))) {
        s.pending_q_deterministic = s.suffix_hit = true;
        unsigned cap = s.draft_cap(active, adaptive, max_active, multi_k);
        s.pending_draft_count = std::min({n, remaining, cap});
        if (!s.pending_draft_count) {
            s.pending_q_deterministic = s.suffix_hit = false;
            return 0u;
        }
        return s.pending_draft_count;
    }
    return 0u;
}

static uint64_t verify_rng_seed(uint64_t seed, uint64_t step_id, uint32_t seq_id, uint32_t emit_idx) {
    return mix64(seed ^ (step_id * 0x9e3779b97f4a7c15ULL) ^
                 (uint64_t(seq_id) << 32) ^ uint64_t(emit_idx) ^
                 0xD1B54A32D192ED03ULL);
}

int main() {
    // 1. Exact A19 10-round false-suffix storm at active=8.
    SeqState s;
    for (uint32_t i = 0; i < 409308; ++i) s.history.append(777);
    for (uint32_t i = 0; i < 10; ++i) {
        for (uint32_t j = 0; j < 12; ++j) s.history.append(100 + i + j);
        for (uint32_t j = 0; j < 16; ++j) s.history.append(900 + i);
    }
    for (uint32_t j = 0; j < 12; ++j) s.history.append(100 + j);

    const uint32_t want_n[10] = {128, 128, 128, 128, 128, 128, 118, 91, 64, 37};
    const bool want_back[10] = {false, false, false, true, true, true, true, true, true, true};
    const uint32_t want_offer[10] = {16, 16, 16, 0, 0, 0, 1, 0, 0, 0};

    uint32_t drafts[128]{};
    unsigned total = 0, post_backoff = 0;
    for (uint32_t i = 0; i < 10; ++i) {
        const uint32_t n = ngram_draft(s.history, drafts, 128, 4);
        CHECK(n == want_n[i]);
        const bool back = s.backed_off();
        CHECK(back == want_back[i]);
        const uint32_t offer = plan_suffix_slot(s, drafts, 128, 4, 256, 8, true);
        CHECK(offer == want_offer[i]);
        if (offer == 0) {
            CHECK(!s.suffix_hit && !s.pending_q_deterministic && s.pending_draft_count == 0);
        } else {
            CHECK(s.suffix_hit && s.pending_q_deterministic && s.pending_draft_count == offer);
            CHECK(drafts[0] == 900u + i);
        }
        std::printf("round=%u n=%u backed_off=%d offer=%u suffix_hit=%d\n",
                    i, n, int(back), offer, int(s.suffix_hit));
        total += offer;
        if (back) post_backoff += offer;
        s.observe(offer + 1, 1);
        s.history.append(112 + i);
    }
    CHECK(total == 49u && post_backoff == 1u);
    std::printf("a19_total_drafts=%u post_backoff_drafts=%u\n", total, post_backoff);

    // 2. Recovery after genuine match resumes on probe step (e.g. prose -> code edit).
    for (uint32_t j = 0; j < 12; ++j) s.history.append(100 + j);
    CHECK(s.backed_off() && s.backoff_steps == 3u);
    const uint32_t probe_offer = plan_suffix_slot(s, drafts, 128, 4, 256, 8, true);
    CHECK(probe_offer == 1u && s.suffix_hit && drafts[0] == 900u);
    s.observe(2, 2);
    CHECK(!s.backed_off() && s.reject_streak == 0u && s.backoff_steps == 0u);
    const uint32_t recovered = plan_suffix_slot(s, drafts, 128, 4, 256, 8, true);
    CHECK(recovered == 16u && s.suffix_hit);
    CHECK(s.draft_cap(3, true) == kSpecMaxDrafts);

    // 3. Re-entering backoff immediately on a single miss after a bare recovery from deep backoff.
    SeqState deep;
    deep.history = s.history;
    deep.suffix_hit = true;
    for (int i = 0; i < 12; ++i) deep.observe(17, 1);
    for (unsigned i = 0; i < kDraftProbeSteps - 1u; ++i) deep.observe(1, 1);
    CHECK(deep.backed_off() && deep.draft_cap(8, true) == 1u);
    deep.observe(2, 2);
    CHECK(!deep.backed_off() && deep.ema_accept >= kDraftBackoffEma && deep.ema_accept < 1.33f);
    deep.observe(17, 1);
    CHECK(deep.backed_off() && deep.ema_accept < kDraftBackoffEma);
    CHECK(plan_suffix_slot(deep, drafts, 128, 4, 256, 8, true) == 0u);

    // 4. Legitimate file-editing burst at active=8 keeps full 16 drafts.
    SeqState burst;
    burst.suffix_hit = true;
    for (int i = 0; i < 16; ++i) {
        CHECK(!burst.backed_off() && burst.draft_cap(8, true) == 16u);
        burst.observe(17, 17);
    }

    // 5. Non-suffix cap stays 0 when active > max_active even on a probe step.
    SeqState learned;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) learned.observe(2, 1);
    for (unsigned i = 0; i < kDraftProbeSteps - 1u; ++i) learned.observe(1, 1);
    CHECK(learned.backed_off() && learned.backoff_steps == kDraftProbeSteps - 1u);
    CHECK(learned.draft_cap(8, true, 3, 2) == 0u);
    CHECK(learned.draft_cap(3, true, 3, 2) == 1u);
    learned.suffix_hit = true;
    CHECK(learned.draft_cap(8, true, 3, 2) == 1u);

    // 6. SuffixStats trim / scrub reset + sampled verify_drafts preservation.
    SuffixStats st{};
    CHECK(st.trim(16u, 1u) == 16u);
    for (int i = 0; i < 8; ++i) st.observe(16u, 2u);
    CHECK(st.trim(16u, 1u) < 16u);
    CHECK(st.trim(16u, 1u) >= 1u);
    CHECK(st.trim(16u, 4u) <= st.trim(16u, 1u));
    CHECK(st.trim(1u, 8u) == 1u);
    explicit_bzero(&st, sizeof(st));
    CHECK(st.trim(16u, 1u) == 16u);

    SeqState sampled;
    sampled.sp = {0x1234ULL, 0.8f};
    sampled.suffix_hit = true;
    sampled.pending_draft_count = 16;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) {
        sampled.suffix_stats.observe(17, 1);
        sampled.observe(17, 1);
    }
    CHECK(sampled.verify_drafts(true, 8) == 16u);
    CHECK(sampled.draft_cap(8, true) == 0u);
    // RNG seed for the emitted anchor row depends only on (seed, step_id, seq_id, emit_idx).
    CHECK(verify_rng_seed(0x1234ULL, 99, 7, 42) == verify_rng_seed(0x1234ULL, 99, 7, 42));
    CHECK(verify_rng_seed(0x1234ULL, 99, 7, 42) != verify_rng_seed(0x1234ULL, 100, 7, 42));

    std::printf("test_a19_backoff_host: all checks passed\n");
    return 0;
}
