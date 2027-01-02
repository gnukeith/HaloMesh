// host_production_defs.cpp — host definitions for production helpers that live
// in GPU translation units (spec.cpp / forward.cpp) but are pure host code.
// Copied verbatim in behavior from reference-v8:
//   spec.cpp:12-19 (mix64), spec.cpp:24 (spec_greedy), spec.cpp:188-217
//   (spec_verify_mode/spec_verify_plan), spec.cpp:944-998
//   (TokenHistory::grow/append, ngram_draft)
//   forward.cpp:496-507 (mix64/filtered_rng), forward.cpp:130-160
//   (moe_bucket_fill/moe_bucket_experts)
// No engine code is modified; these exist only to link the host differential.
#include "runtime_internal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <vector>

namespace hmrt {

static inline uint64_t spec_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t fwd_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }

SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                size_t q_probs_size, uint32_t rows, uint32_t q_sharded_count,
                                uint32_t q_sparse_count) {
    if (spec_greedy(sp)) return SpecVerifyMode::Greedy;
    if (rows <= 1) return SpecVerifyMode::Lossless;
    if (pending_deterministic) return SpecVerifyMode::OneHot;
    if (q_sharded_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_sparse_count >= rows - 1u) return SpecVerifyMode::Lossless;
    if (q_probs_size < size_t(rows - 1) * kVocab) return SpecVerifyMode::Missing;
    return SpecVerifyMode::Lossless;
}

SpecVerifyPlan spec_verify_plan(uint32_t pending_draft_count, const uint32_t *pending_drafts,
                                uint32_t start_pos, uint32_t emitted, uint32_t max_tokens) {
    SpecVerifyPlan out;
    uint32_t K = std::min<uint32_t>(pending_draft_count, kSpecMaxDrafts);
    uint32_t out_rem =
        max_tokens == 0 ? kSpecMaxRows : (emitted < max_tokens ? max_tokens - emitted : 0u);
    uint32_t ctx_rem = start_pos < uint32_t(HM_CONTEXT_MAX)
                           ? uint32_t(HM_CONTEXT_MAX) - start_pos
                           : 0u;
    uint32_t V = std::min<uint32_t>({K + 1u, kSpecMaxRows, ctx_rem, out_rem});
    out.rows = V;
    out.drafts = V > 0 ? V - 1u : 0u;
    out.draft_tokens = {pending_drafts, out.drafts};
    return out;
}

Rng filtered_rng(uint64_t seed, uint64_t step, uint32_t sequence, uint32_t position) {
    return Rng(fwd_mix64(fwd_mix64(seed ^ step) ^ (uint64_t(sequence) << 32) ^ position));
}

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
    uint32_t &head = latest[spec_mix64(key) % capacity];
    previous[slot] = head;
    head = end;
}

uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit, uint32_t minimum) {
    if (!limit || h.previous.empty() || h.end - h.begin < minimum + 6) return 0;
    const uint32_t first = std::max(h.begin, h.end > h.capacity ? h.end - h.capacity : 0u);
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

void moe_bucket_fill(const uint32_t *ids, const float *routes, uint32_t rows, uint32_t topk,
                     uint32_t experts, uint32_t *offsets, uint32_t *cursor,
                     uint32_t *job_rows, float *job_routes) {
    for (uint32_t e = 0; e <= experts; ++e) offsets[e] = 0;
    for (uint32_t i = 0; i < rows * topk; ++i) offsets[size_t(ids[i]) + 1]++;
    for (uint32_t e = 0; e < experts; ++e) offsets[e + 1] += offsets[e];
    for (uint32_t e = 0; e < experts; ++e) cursor[e] = offsets[e];
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t s = 0; s < topk; ++s) {
            uint32_t id = ids[size_t(r) * topk + s];
            uint32_t pos = cursor[id]++;
            job_rows[pos] = r;
            job_routes[pos] = routes[size_t(r) * topk + s];
        }
    }
}

MoeBucket moe_bucket_experts(const uint32_t *ids, const float *routes, uint32_t rows,
                             uint32_t topk, uint32_t experts) {
    MoeBucket out;
    out.offsets.assign(size_t(experts) + 1, 0);
    out.job_rows.resize(size_t(rows) * topk);
    out.job_routes.resize(size_t(rows) * topk);
    std::vector<uint32_t> cursor;
    cursor.resize(experts);
    moe_bucket_fill(ids, routes, rows, topk, experts, out.offsets.data(), cursor.data(),
                    out.job_rows.data(), out.job_routes.data());
    return out;
}

} // namespace hmrt
