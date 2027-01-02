// a3_fixtures.hpp -- frozen, deterministic, id-only fixtures.
//
// Nothing here is a model. Every target stream is a fixture whose only job is
// to exercise policy logic and accounting. No number derived from these
// streams is a claim about the target model, a drafter, or any hardware.
//
// The generator is bounded and unsigned-only: splitmix64 with defined wrap,
// no signed arithmetic, no unbounded loops.
#pragma once

#include "a3_iface.hpp"

#include <cstdint>
#include <vector>

namespace a3 {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n ? uint32_t(next() % n) : 0u; }
};

// Fixture token ids stay far inside kVocab and inside a small alphabet so that
// repetition structure, not vocabulary size, drives the behaviour.
constexpr uint32_t kFixtureBase = 4096;
constexpr uint32_t kFixtureSpan = 512;

struct Segment {
    enum Kind : uint8_t { Novel = 0, Copy = 1, Drift = 2, Loop = 3 };
    Kind kind;
    uint32_t length;
    uint32_t back;      // how many segments back a Copy or Drift refers to
    uint32_t period;    // Loop period
};

struct StreamSpec {
    uint64_t seed = 0;
    uint32_t prompt_len = 2048;
    uint32_t gen_len = 512;
    // Segment mix, as counts per 16 segments, so the classes stay comparable.
    uint32_t novel_pct = 0, copy_pct = 0, drift_pct = 0, loop_pct = 0;
    uint32_t seg_len = 24;
    uint32_t drift_tokens = 2;   // tokens perturbed in a Drift segment
};

inline std::vector<TokenId> build_stream(const StreamSpec &sp) {
    Rng rng(sp.seed);
    std::vector<TokenId> out;
    std::vector<std::vector<TokenId>> past_segments;
    auto fresh = [&](uint32_t n) {
        std::vector<TokenId> v(n);
        for (auto &t : v) t = kFixtureBase + rng.below(kFixtureSpan);
        return v;
    };
    // Prompt: a mix that already contains copies, so the history index has
    // something to find from the first decode step.
    while (out.size() < sp.prompt_len) {
        const uint32_t pick = rng.below(100);
        std::vector<TokenId> seg;
        if (pick < 55 || past_segments.empty()) {
            seg = fresh(sp.seg_len);
        } else if (pick < 80) {
            seg = past_segments[rng.below(uint32_t(past_segments.size()))];
        } else if (pick < 92) {
            seg = past_segments[rng.below(uint32_t(past_segments.size()))];
            for (uint32_t i = 0; i < sp.drift_tokens && i < seg.size(); ++i)
                seg[i] = kFixtureBase + rng.below(kFixtureSpan);
        } else {
            const uint32_t period = 4 + rng.below(8);
            const std::vector<TokenId> unit = fresh(period);
            seg.reserve(sp.seg_len);
            for (uint32_t i = 0; i < sp.seg_len; ++i) seg.push_back(unit[i % period]);
        }
        past_segments.push_back(seg);
        out.insert(out.end(), seg.begin(), seg.end());
    }
    out.resize(sp.prompt_len);
    past_segments.clear();

    // Generation: the mix that defines the workload class.
    const uint32_t total = sp.gen_len;
    while (out.size() < sp.prompt_len + total) {
        const uint32_t pick = rng.below(100);
        std::vector<TokenId> seg;
        if (pick < sp.novel_pct || past_segments.empty()) {
            seg = fresh(sp.seg_len);
        } else if (pick < sp.novel_pct + sp.copy_pct) {
            seg = past_segments[rng.below(uint32_t(past_segments.size()))];
        } else if (pick < sp.novel_pct + sp.copy_pct + sp.drift_pct) {
            seg = past_segments[rng.below(uint32_t(past_segments.size()))];
            for (uint32_t i = 0; i < sp.drift_tokens && i < seg.size(); ++i)
                seg[i] = kFixtureBase + rng.below(kFixtureSpan);
        } else {
            const uint32_t period = 4 + rng.below(8);
            const std::vector<TokenId> unit = fresh(period);
            seg.reserve(sp.seg_len);
            for (uint32_t i = 0; i < sp.seg_len; ++i) seg.push_back(unit[i % period]);
        }
        past_segments.push_back(seg);
        out.insert(out.end(), seg.begin(), seg.end());
    }
    out.resize(sp.prompt_len + total);
    return out;
}

inline StreamSpec spec_for(Workload w, uint64_t seed) {
    StreamSpec s;
    s.seed = seed;
    switch (w) {
    case Workload::Code:      s.novel_pct = 55; s.copy_pct = 30; s.drift_pct = 10; s.loop_pct = 5;  break;
    case Workload::Debugging: s.novel_pct = 78; s.copy_pct = 8;  s.drift_pct = 10; s.loop_pct = 4;  break;
    case Workload::Edits:     s.novel_pct = 20; s.copy_pct = 62; s.drift_pct = 12; s.loop_pct = 6;  break;
    case Workload::Reasoning: s.novel_pct = 88; s.copy_pct = 4;  s.drift_pct = 5;  s.loop_pct = 3;  break;
    }
    return s;
}

// ---------------------------------------------------------------- A19
// V's own false-suffix storm shape, reproduced from
// runtime/tests/test_runtime.cpp:8330 test_suffix_backoff_a19. The history is
// 409308 copies of one id, then ten rounds of a drifting 12-token block and a
// 16-token constant run, then a final 12-token block. The target continuation
// here is a fixture choice: it breaks the pattern, which is the case that
// makes a long context match expensive.
inline std::vector<TokenId> a19_history() {
    std::vector<TokenId> h;
    h.reserve(409600);
    for (uint32_t i = 0; i < 409308; ++i) h.push_back(777);
    for (uint32_t i = 0; i < 10; ++i) {
        for (uint32_t j = 0; j < 12; ++j) h.push_back(100 + i + j);
        for (uint32_t j = 0; j < 16; ++j) h.push_back(900 + i);
    }
    for (uint32_t j = 0; j < 12; ++j) h.push_back(100 + j);
    return h;
}

inline std::vector<TokenId> a19_target(uint32_t n, uint64_t seed) {
    // A novel continuation: no token of it appears in the history above.
    Rng rng(seed);
    std::vector<TokenId> t(n);
    for (auto &x : t) x = 20000 + rng.below(4000);
    return t;
}

// ---------------------------------------------------------------- burst
// A genuine re-emission: the same region emitted four times verbatim, then a
// novel tail. A policy that suppresses this would be over-suppressing.
inline std::vector<TokenId> burst_stream(uint64_t seed, uint32_t region, uint32_t repeats,
                                         uint32_t prompt_len, uint32_t gen_len) {
    Rng rng(seed);
    std::vector<TokenId> out;
    std::vector<TokenId> body(region);
    for (auto &t : body) t = kFixtureBase + rng.below(kFixtureSpan);
    while (out.size() < prompt_len) {
        for (uint32_t i = 0; i < region && out.size() < prompt_len; ++i) out.push_back(body[i]);
        for (uint32_t i = 0; i < region && out.size() < prompt_len; ++i)
            out.push_back(kFixtureBase + rng.below(kFixtureSpan));
    }
    out.resize(prompt_len);
    const uint32_t base = uint32_t(out.size());
    for (uint32_t r = 0; r < repeats; ++r)
        for (uint32_t i = 0; i < region; ++i) out.push_back(body[i]);
    while (out.size() < base + gen_len) out.push_back(20000 + rng.below(4000));
    out.resize(base + gen_len);
    return out;
}

// ---------------------------------------------------------------- periodic
// A stream with exact period P: token at position p equals the token at
// p - P. With P == 65 a synthetic trace that copies past[end-65..] is a
// perfect drafter, which is what the censoring control needs in order to see
// a source scale. It is a fixture, not a model.
inline std::vector<TokenId> periodic_stream(uint64_t seed, uint32_t period,
                                           uint32_t prompt_len, uint32_t gen_len) {
    Rng rng(seed);
    std::vector<TokenId> out(prompt_len + gen_len, 0u);
    for (uint32_t i = 0; i < period && i < out.size(); ++i)
        out[i] = kFixtureBase + rng.below(kFixtureSpan);
    for (uint32_t i = period; i < out.size(); ++i) out[i] = out[i - period];
    return out;
}

} // namespace a3
