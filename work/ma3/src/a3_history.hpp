// a3_history.hpp -- verified past, V's n-gram draft transcription, and the
// uncontradicted-continuation rule.
//
// VerifiedPast is a line-by-line transcription of V's TokenHistory
// (runtime_internal.hpp:469, spec.cpp:944-974). It is transcribed, not
// included, because V's headers pull HIP. The transcription is checked
// against V's own oracle values in a3_tests.cpp.
#pragma once

#include "a3_iface.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace a3 {

inline uint64_t mix64(uint64_t x) {          // spec.cpp:12
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

// ---------------------------------------------------------------- past
struct VerifiedPast {
    static constexpr uint32_t capacity = kHistoryCapacity;

    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;

    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }

    bool indexed() const { return !previous.empty(); }

    void append(TokenId token, bool index = true) {   // spec.cpp:960
        const uint32_t pos = end, slot = pos % capacity;
        if (slot >= tokens.size()) grow(slot, index);
        tokens[slot] = token;
        ++end;
        if (previous.empty()) return;
        constexpr uint64_t p = 131071;
        key = key * p + token;
        if (pos - begin >= 4) key -= uint64_t(at(pos - 4)) * (p * p * p * p);
        if (pos - begin < 3) return;
        uint32_t &head = latest[mix64(key) % capacity];
        previous[slot] = head;
        head = end;
    }

    void clear() {
        tokens.clear(); previous.clear(); latest.clear();
        end = begin = 0; key = 0;
    }

    // spec.cpp:978 -- the oldest usable absolute offset.
    uint32_t first() const {
        return std::max(begin, end > capacity ? end - capacity : 0u);
    }

private:
    uint64_t key = 0;
    void grow(uint32_t slot, bool index) {            // spec.cpp:944
        if (tokens.empty()) {
            tokens.reserve(capacity);
            if (index) { previous.reserve(capacity); latest.resize(capacity); }
        }
        const auto size = std::bit_ceil(std::max<unsigned>(kWindow, slot + 1));
        tokens.resize(size);
        if (!latest.empty()) previous.resize(size);
    }
};

// V's own cap ladder on the context match length (spec.cpp:1000).
inline uint32_t history_cap_for(uint32_t best, uint32_t spec_max_drafts) {
    return best >= 10 ? spec_max_drafts : best >= 6 ? 48u : 24u;
}

// ---------------------------------------------------------------- V baseline
// Exact transcription of spec.cpp:976 ngram_draft, including its early break
// and its boolean tie rule. Returns the draft count; *source receives the
// chosen continuation offset and *best the context match length.
inline uint32_t ngram_draft_v(const VerifiedPast &h, TokenId *drafts, uint32_t limit,
                              uint32_t minimum, uint32_t spec_max_drafts,
                              uint32_t *source = nullptr, uint32_t *best_out = nullptr,
                              uint64_t *probes = nullptr) {
    if (!limit || h.previous.empty() || h.end - h.begin < minimum + 6) return 0;
    const uint32_t first = h.first();
    uint32_t best = 0, source_p = 0, p = h.end;
    for (int probe = 0; probe < 64; ++probe) {
        p = h.previous[(p - 1) % h.capacity];
        if (probes) ++*probes;
        if (p < first + minimum) break;
        if (h.end - p < 6) continue;
        uint32_t n = 0;
        while (n < 12 && p - first > n && h.at(p - 1 - n) == h.at(h.end - 1 - n)) {
            ++n;
            if (probes) ++*probes;
        }
        if (n >= minimum && (n > best || (n == best && h.end - source_p < limit))) {
            best = n;
            source_p = p;
            if (best == 12 && h.end - source_p >= limit) break;
        }
    }
    if (source) *source = source_p;
    if (best_out) *best_out = best;
    if (!best) return 0;
    const uint32_t cap = history_cap_for(best, spec_max_drafts);
    const uint32_t count = std::min({limit, cap, h.end - source_p});
    for (uint32_t j = 0; j < count; ++j) drafts[j] = h.at(source_p + j);
    return count;
}

// ---------------------------------------------------------------- candidates
// One occurrence of the current tail context inside the verified past.
struct Candidate {
    uint32_t p = 0;      // offset of the first continuation token
    uint32_t n = 0;      // backward context match length against the tail
    uint32_t avail = 0;  // verified tokens available from p
};

// The same chain walk as ngram_draft_v, without the early break, so the
// policy can see every independent occurrence instead of only the winner.
// `probes` accumulates the exact host work: chain hops plus token compares.
inline std::vector<Candidate> enumerate_candidates(const VerifiedPast &h, uint32_t minimum,
                                                   uint32_t probe_budget, uint64_t *probes) {
    std::vector<Candidate> out;
    if (h.previous.empty() || h.end - h.begin < minimum + 6) return out;
    const uint32_t first = h.first();
    uint32_t p = h.end;
    for (uint32_t probe = 0; probe < probe_budget; ++probe) {
        p = h.previous[(p - 1) % h.capacity];
        if (probes) ++*probes;
        if (p < first + minimum) break;
        if (h.end - p < 6) continue;
        uint32_t n = 0;
        while (n < 12 && p - first > n && h.at(p - 1 - n) == h.at(h.end - 1 - n)) {
            ++n;
            if (probes) ++*probes;
        }
        if (n >= minimum) out.push_back({p, n, h.end - p});
    }
    return out;
}

// Longest common prefix of two continuations, bounded by both availabilities.
inline uint32_t continuation_lcp(const VerifiedPast &h, uint32_t a, uint32_t b,
                                 uint32_t bound, uint64_t *probes) {
    const uint32_t lim = std::min(bound, std::min(h.end - a, h.end - b));
    uint32_t j = 0;
    while (j < lim && h.at(a + j) == h.at(b + j)) {
        ++j;
        if (probes) ++*probes;
    }
    return j;
}

struct HistoryProposal {
    bool offer = false;
    uint32_t k = 0;
    uint32_t source = 0;        // verified-past offset of the continuation
    uint32_t ctx_match = 0;
    uint32_t witnesses = 0;     // other occurrences agreeing at depth 1
    uint32_t contradicting = 0; // other occurrences disagreeing at depth 1
    uint32_t candidates = 0;
    bool unique_context = false;
    std::vector<TokenId> tokens;
};

struct Corroboration {
    uint32_t depth = 0;
    uint32_t witnesses = 0;
    uint32_t contradicting = 0;
};

// The corroboration test, applied to any continuation offset. At depth d the
// proposal is admissible when at least one independent past occurrence of the
// same context still agrees with it and the agreeing occurrences outnumber
// the ones that break exactly there. Depth is the largest d admissible at
// every depth up to d.
//
// A witness that runs out of verified tokens simply stops voting: absence of
// evidence is not a contradiction. With no other occurrence at all there is
// nothing to contradict, so the depth is the caller's cap.
inline Corroboration corroborate_offset(const VerifiedPast &h,
                                       const std::vector<Candidate> &cands, uint32_t off,
                                       uint32_t depth_cap, uint32_t work_cap,
                                       uint64_t *probes) {
    Corroboration c;
    if (!depth_cap) return c;
    const uint32_t work = std::min(depth_cap, work_cap);
    std::vector<uint32_t> lcp;
    lcp.reserve(cands.size());
    for (const auto &o : cands) {
        if (o.p == off) continue;
        lcp.push_back(continuation_lcp(h, off, o.p, work, probes));
    }
    if (lcp.empty()) { c.depth = depth_cap; return c; }

    uint32_t k = 0;
    for (uint32_t d = 1; d <= work; ++d) {
        uint32_t agree = 0, brk = 0;
        for (uint32_t L : lcp) {
            if (L >= d) ++agree;
            else if (L == d - 1u) ++brk;
        }
        if (agree < 1u || agree < brk) break;
        k = d;
    }
    // Corroborated all the way to the work cap: the continuation is a verbatim
    // repeat, so the rest of the cap is the same bet.
    if (k == work && work < depth_cap) k = depth_cap;
    c.depth = k;
    for (uint32_t L : lcp) {
        if (L >= 1u) ++c.witnesses; else ++c.contradicting;
    }
    return c;
}

// The candidate rule: propose the longest continuation the past's own
// occurrences of the same context agree on. V proposes the longest context
// match; this proposes the longest corroborated continuation.
//
// depth_cap already carries V's cap ladder, the source availability, the
// configured history limit and the step's remaining room.
inline HistoryProposal propose_uncontradicted(const VerifiedPast &h, const Config &cfg,
                                              uint32_t draft_room, uint64_t *probes) {
    HistoryProposal r;
    auto cands = enumerate_candidates(h, cfg.history_min_match, cfg.history_probe_budget, probes);
    r.candidates = uint32_t(cands.size());
    if (cands.empty() || !draft_room) return r;

    // Reference occurrence: longest context match, then most recent, then the
    // smallest offset. Integer comparisons only, so ties are exact.
    const Candidate *ref = &cands[0];
    for (const auto &c : cands) {
        if (c.n > ref->n ||
            (c.n == ref->n && (h.end - c.p) < (h.end - ref->p)) ||
            (c.n == ref->n && (h.end - c.p) == (h.end - ref->p) && c.p < ref->p))
            ref = &c;
    }
    r.source = ref->p;
    r.ctx_match = ref->n;
    r.unique_context = cands.size() == 1;
    const uint32_t depth_cap = std::min({cfg.history_limit,
                                         history_cap_for(ref->n, cfg.spec_max_drafts),
                                         ref->avail, draft_room});
    if (!depth_cap) return r;

    const Corroboration cor = corroborate_offset(h, cands, ref->p, depth_cap,
                                                  cfg.history_corroborate_cap, probes);
    r.witnesses = cor.witnesses;
    r.contradicting = cor.contradicting;
    uint32_t corroborated = cor.depth;

    // A short context match with no other occurrence at all is uncorroborated
    // in the strongest sense: nothing in the past can confirm or deny it.
    if (ref->n < cfg.history_strong_ctx && r.witnesses == 0) corroborated = 0;

    uint32_t k = std::min(corroborated, depth_cap);
    if (!k) return r;
    r.offer = true;
    r.k = k;
    r.tokens.resize(k);
    for (uint32_t j = 0; j < k; ++j) r.tokens[j] = h.at(ref->p + j);
    return r;
}

// ---------------------------------------------------------------- seeds
// An external seed is admissible only when every one of its ids is a verbatim
// copy of THIS sequence's own verified past AND that continuation survives the
// same corroboration test the policy applies to its own search. That is what makes a
// verified-past-only policy causal: a template or pool seed carries another
// sequence's tokens, so its provenance cannot be established here.
inline bool verify_seed_provenance(const VerifiedPast &h, const std::vector<TokenId> &seed,
                                   const Config &cfg, uint32_t *offset,
                                   std::vector<Candidate> *cands_out, uint64_t *probes) {
    if (seed.empty() || !h.indexed()) return false;
    for (TokenId t : seed) if (t >= cfg.vocab) return false;
    auto cands = enumerate_candidates(h, cfg.history_min_match, cfg.history_probe_budget, probes);
    if (cands_out) *cands_out = cands;
    for (const auto &c : cands) {
        if (c.avail < seed.size()) continue;
        bool all = true;
        for (uint32_t j = 0; j < seed.size(); ++j) {
            if (probes) ++*probes;
            if (h.at(c.p + j) != seed[j]) { all = false; break; }
        }
        if (all) { if (offset) *offset = c.p; return true; }
    }
    return false;
}

} // namespace a3
