#pragma once
// LD-DEC32: host-only gate helpers shared by flash_prefill_dsa_bench.hip and
// test_flash_prefill_dsa.cpp. Pure C++ (no HIP calls) so both sides test the
// exact same strict parity, budget-plan, traffic and teardown logic.
#include "flash_prefill_dsa_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fpdsa_gate {
using namespace fpdsa;

// Distinct quiet-NaN 32-bit poison words: no valid finite output can equal
// them, and any unwritten word is nonfinite as well as poison-equal.
inline constexpr uint32_t kPoisonA = 0x7fc15501u;
inline constexpr uint32_t kPoisonB1 = 0x7fc23302u;
inline constexpr uint32_t kPoisonB4 = 0x7fc36603u;
inline constexpr uint32_t kPoisonState = 0x7fc47704u;

inline constexpr size_t kMiB = 1024ull * 1024ull;
inline constexpr size_t kMemoryCapBytes = 240ull * kMiB;
inline constexpr int kMaxM = 128;
inline constexpr int kKvRows = 4096;
inline constexpr int kMaxS = 4;

inline constexpr size_t kOutElts = size_t(kMaxM) * H * D;
inline constexpr size_t kIdxElts = size_t(kMaxM) * K;
inline constexpr size_t kStateElts = size_t(kMaxS) * kMaxM * H;

struct Diff {
    double max_abs = 0.0;
    size_t nonfinite = 0u;
    size_t nan_mismatch = 0u;
};

// True only when every pair is finite and NaN-ness matches.
inline bool compare_arrays(const float* a, const float* b, size_t n, Diff& d) {
    for (size_t i = 0; i < n; ++i) {
        const bool fa = std::isfinite(a[i]), fb = std::isfinite(b[i]);
        if (!fa || !fb) {
            ++d.nonfinite;
            if (std::isnan(a[i]) != std::isnan(b[i])) ++d.nan_mismatch;
            continue;
        }
        d.max_abs = std::max(d.max_abs, std::fabs(double(a[i]) - double(b[i])));
    }
    return d.nonfinite == 0u && d.nan_mismatch == 0u;
}

inline void count_output_issues(const float* a, size_t n, uint32_t poison,
                                size_t& nonfinite, size_t& poison_hits) {
    nonfinite = 0u;
    poison_hits = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (bits(a[i]) == poison) ++poison_hits;
        if (!std::isfinite(a[i])) ++nonfinite;
    }
}

struct StateCheck {
    size_t n = 0u;
    size_t identity = 0u;
    size_t poison_hits = 0u;
    size_t nonfinite = 0u;
    size_t invalid = 0u;
    bool ok() const {
        return n > 0u && poison_hits == 0u && nonfinite == 0u && invalid == 0u;
    }
};

// Every used split state must be exact empty identity {-inf, +0, +0s} or
// finite stats with sum > 0 and finite out[]. Raw words must not be poison.
inline StateCheck validate_states(const State* st, int S, int M, uint32_t poison) {
    StateCheck c;
    if (S < 1 || M < 1) {
        c.invalid = 1u;
        return c;
    }
    c.n = size_t(S) * size_t(M) * H;
    const size_t words = c.n * (sizeof(State) / sizeof(uint32_t));
    const uint32_t* raw = reinterpret_cast<const uint32_t*>(st);
    for (size_t i = 0; i < words; ++i)
        if (raw[i] == poison) ++c.poison_hits;
    for (size_t i = 0; i < c.n; ++i) {
        const State& s = st[i];
        const bool ident_stats =
            bits(s.s.max) == 0xff800000u && bits(s.s.sum) == 0x00000000u;
        bool ident_out = true;
        for (int d = 0; d < D; ++d)
            if (bits(s.out[d]) != 0u) ident_out = false;
        if (ident_stats && ident_out) {
            ++c.identity;
            continue;
        }
        bool stats_finite = std::isfinite(s.s.max) && std::isfinite(s.s.sum);
        bool out_finite = true;
        for (int d = 0; d < D; ++d)
            if (!std::isfinite(s.out[d])) out_finite = false;
        if (!stats_finite || !out_finite) {
            ++c.nonfinite;
            continue;
        }
        if (!(s.s.sum > 0.0f)) ++c.invalid;
    }
    return c;
}

struct PosParity {
    float a_vs_emu = 0.0f;
    float b1_vs_emu = 0.0f;
    float b4_vs_emu = 0.0f;
    float a_vs_b1 = 0.0f;
    float b4_vs_b1 = 0.0f;
    float b1_vs_fp64 = 0.0f;
    int spot_tokens = 0;
    unsigned err_a = 0u, err_b1 = 0u, err_b4 = 0u;
    size_t nf_a = 0u, nf_b1 = 0u, nf_b4 = 0u;
    size_t poison_a = 0u, poison_b1 = 0u, poison_b4 = 0u;
    size_t nf_dab = 0u, nf_db41 = 0u;
    size_t nf_da_ref = 0u, nf_db1_ref = 0u, nf_db4_ref = 0u;
    bool emu_cmp_ok = false;
    bool emu_ok = true;
    bool fp64_checked = false;
    bool fp64_ok = false;
    bool state_required = false;
    StateCheck states;
    bool a_ok = false, b1_ok = false, b4_ok = false, ok = false;
};

inline void finalize_positive(PosParity& p, const float* out_a,
                              const float* out_b1, const float* out_b4,
                              size_t qn) {
    count_output_issues(out_a, qn, kPoisonA, p.nf_a, p.poison_a);
    count_output_issues(out_b1, qn, kPoisonB1, p.nf_b1, p.poison_b1);
    count_output_issues(out_b4, qn, kPoisonB4, p.nf_b4, p.poison_b4);
    Diff dab, db41;
    const bool dab_ok = compare_arrays(out_a, out_b1, qn, dab);
    const bool db41_ok = compare_arrays(out_b4, out_b1, qn, db41);
    p.a_vs_b1 = float(dab.max_abs);
    p.b4_vs_b1 = float(db41.max_abs);
    p.nf_dab = dab.nonfinite;
    p.nf_db41 = db41.nonfinite;
    const bool states_ok = !p.state_required || p.states.ok();
    p.a_ok = p.err_a == 0u && p.nf_a == 0u && p.poison_a == 0u &&
             p.a_vs_emu <= 2e-6f;
    p.b1_ok = p.err_b1 == 0u && p.nf_b1 == 0u && p.poison_b1 == 0u &&
              p.b1_vs_emu <= 2e-4f;
    p.b4_ok = p.err_b4 == 0u && p.nf_b4 == 0u && p.poison_b4 == 0u &&
              p.b4_vs_emu <= 2e-4f;
    p.ok = p.a_ok && p.b1_ok && p.b4_ok && dab_ok && db41_ok &&
           p.emu_cmp_ok && p.emu_ok && p.nf_da_ref == 0u &&
           p.nf_db1_ref == 0u && p.nf_db4_ref == 0u && p.fp64_checked &&
           p.fp64_ok && states_ok && p.spot_tokens > 0 &&
           p.a_vs_b1 <= 5e-4f && p.b4_vs_b1 <= 2e-4f &&
           std::isfinite(p.a_vs_emu) && std::isfinite(p.b1_vs_emu) &&
           std::isfinite(p.b4_vs_emu) && std::isfinite(p.b1_vs_fp64);
}

// Whole-run tracked allocation plan: 9 host + 9 device + optional flush buffer.
// Order matches alloc_buffers() so the bench can assert mem.cur == total.
struct TrackedPlan {
    static constexpr int kHostN = 9;
    static constexpr int kDevMax = 10;
    size_t host[kHostN]{};
    size_t dev[kDevMax]{};
    int host_n = kHostN;
    int dev_n = 9;
    size_t host_total = 0u;
    size_t dev_total = 0u;
    size_t total = 0u;
    // Strict: reject total >= cap (matches MemTracker::add semantics).
    bool fits(size_t cap) const { return total < cap; }
};

inline TrackedPlan plan_tracked(unsigned flush_mb) {
    TrackedPlan p;
    static_assert(sizeof(unsigned) == 4u, "err buffer word size");
    const size_t out_bytes = kOutElts * sizeof(float);
    const size_t ref64_bytes = size_t(16) * H * D * sizeof(double);
    const size_t kv_bytes = size_t(kKvRows) * sizeof(F16);
    const size_t idx_bytes = kIdxElts * sizeof(int);
    const size_t state_bytes = kStateElts * sizeof(State);
    p.host[0] = out_bytes;  // q
    p.host[1] = out_bytes;  // out_a
    p.host[2] = out_bytes;  // out_b
    p.host[3] = out_bytes;  // out_s
    p.host[4] = out_bytes;  // emu
    p.host[5] = ref64_bytes;
    p.host[6] = kv_bytes;
    p.host[7] = idx_bytes;
    p.host[8] = state_bytes;
    p.dev[0] = out_bytes;  // q
    p.dev[1] = out_bytes;  // out_a
    p.dev[2] = out_bytes;  // out_b
    p.dev[3] = out_bytes;  // out_s
    p.dev[4] = kv_bytes;
    p.dev[5] = idx_bytes;
    p.dev[6] = state_bytes;
    p.dev[7] = sizeof(uint32_t);  // sink
    p.dev[8] = sizeof(unsigned);  // err
    const size_t flush_bytes = size_t(flush_mb) * kMiB;
    if (flush_bytes > 0u) {
        p.dev[9] = flush_bytes;
        p.dev_n = 10;
    }
    for (int i = 0; i < p.host_n; ++i) p.host_total += p.host[i];
    for (int i = 0; i < p.dev_n; ++i) p.dev_total += p.dev[i];
    p.total = p.host_total + p.dev_total;
    return p;
}

struct AllocCounts {
    int host = 0;
    int dev = 0;
    size_t total = 0u;
};

// Mirrors main(): reject on plan.fits BEFORE any allocation, else allocate all.
inline bool tracked_alloc_flow(unsigned flush_mb, size_t cap, AllocCounts& c) {
    c = AllocCounts{};
    const TrackedPlan p = plan_tracked(flush_mb);
    if (!p.fits(cap)) return false;
    for (int i = 0; i < p.host_n; ++i) {
        ++c.host;
        c.total += p.host[i];
    }
    for (int i = 0; i < p.dev_n; ++i) {
        ++c.dev;
        c.total += p.dev[i];
    }
    return true;
}

struct StickyTeardown {
    int errors = 0;
    void fail() { ++errors; }
};

inline bool final_verdict(bool runs_ok, bool all_parity, bool all_speed,
                          int teardown_errors) {
    return runs_ok && all_parity && all_speed && teardown_errors == 0;
}

inline uint64_t kv_fingerprint(const void* kv, int rows, size_t row_bytes) {
    return fnv64(kv, size_t(rows) * row_bytes);
}

inline size_t count_distinct_rows(const int* lists, int nlists, int n, int rows) {
    if (rows <= 0 || nlists <= 0 || n <= 0) return 0u;
    std::vector<uint8_t> seen(size_t(rows), 0u);
    size_t distinct = 0u;
    for (int l = 0; l < nlists; ++l)
        for (int k = 0; k < n; ++k) {
            const int p = lists[size_t(l) * K + k];
            if (p >= 0 && p < rows && !seen[size_t(p)]) {
                seen[size_t(p)] = 1u;
                ++distinct;
            }
        }
    return distinct;
}

inline const char* bool_word(bool ok) { return ok ? "PASS" : "FAIL"; }

}  // namespace fpdsa_gate
