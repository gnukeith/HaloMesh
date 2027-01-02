// test_hm_continue.cpp -- checks for the isolated continuation core.
//
// Build: g++ -O2 -std=c++20 -I integration -o test_hm_continue test_hm_continue.cpp
// Run:   taskset -c <core> ./test_hm_continue

#include "hm_continue.hpp"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char *what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double u01() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

// 1. Fixed point must track a double reference on random models.
void test_fixed_point_tracks_double() {
    std::printf("test_fixed_point_tracks_double\n");
    Rng rng(99);
    double worst = 0.0;
    for (int trial = 0; trial < 400; ++trial) {
        hmcont::Model m;
        m.init();
        for (int d = 1; d <= hmcont::kMaxK; ++d) {
            m.reach[d] = 65536u * (2u + uint32_t(rng.next() % 40u));
            m.acc[d] = uint32_t((uint64_t(m.reach[d]) * (uint32_t(rng.next()) % 65536u)) >> 16);
        }
        hmcont::Cost c;
        const uint32_t streams = 1u + uint32_t(rng.next() % 8u);
        const uint32_t lq = hmcont::lambda_star(m, c, streams);
        // double reference
        const double v = (double(c.v_q16) / 65536.0) *
                         (1.0 + (double(c.kappa_q16) / 65536.0) * double(streams - 1));
        double best = 0.0;
        for (int K = 1; K <= hmcont::kMaxK; ++K) {
            double S = 1.0, R = 1.0, rej = 0.0;
            for (int d = 1; d <= K; ++d) {
                S *= double(m.marginal(d)) / 65536.0;
                R += S;
                rej += 1.0 - S;
            }
            const double shared = double(c.step_q16) / 65536.0 + double(c.tr0_q16) / 65536.0 +
                                  (double(c.tail_q16) / 65536.0) * double(K - 1);
            const double per = (double(c.tr_q16) / 65536.0) * K + v * double(K + 1) +
                               (double(c.rb_q16) / 65536.0) * rej;
            const double T = shared + double(streams) * per;
            if (T > 0 && double(streams) * R / T > best) best = double(streams) * R / T;
        }
        const double lq_d = double(lq) / 65536.0;
        if (best > 1e-9) worst = std::fmax(worst, std::fabs(lq_d - best) / best);
    }
    std::printf("    worst relative error over 400 random models: %.5f\n", worst);
    check(worst < 0.02, "fixed-point lambda_star tracks the double reference");
}

// 2. The risk set must be censored: a per-round emitted-token summary is biased
//    low, and the model's per-depth marginals must not be.
void test_censoring() {
    std::printf("test_censoring\n");
    const double h = 0.20;
    Rng rng(4242);
    hmcont::Model m;
    m.init();
    double emitted = 0.0, rounds = 0.0;
    for (int r = 0; r < 200000; ++r) {
        const int K = 1 + int(rng.u01() * 8.0);
        int D = hmcont::kMaxK + 1;
        for (int d = 1; d <= K; ++d) if (rng.u01() < h) { D = d; break; }
        m.discount();
        const int lim = D < K ? D : K;   // verified depths only
        for (int d = 1; d <= lim; ++d) m.observe(d, D > d);
        emitted += double((D - 1 < K ? D - 1 : K) + 1);
        rounds += 1.0;
    }
    const double est = double(m.marginal(1)) / 65536.0;
    const double true_len = 1.0 + (1.0 - h) / h;
    const double obs_len = emitted / rounds;
    std::printf("    true P(accept|d=1) %.4f | model %.4f | emitted-length %.3f vs truth %.3f\n",
                1.0 - h, est, obs_len, true_len);
    check(std::fabs(est - (1.0 - h)) < 0.02, "per-depth marginal is unbiased under censoring");
    check(obs_len < true_len * 0.80, "emitted-length summary is biased low (the bug being fixed)");
}

// 3. The extend rule must price the shared tail: a single slot wanting depth
//    must not pay for a tail step alone when the shared price exceeds its value.
// The economic direction of the shared-tail rule is a result, not a premise:
// at more streams lambda* rises, which raises the price of the shared tail, so
// sharing does not automatically make deeper drafting pay. What must be true is
// the pricing itself: per-slot values sum, and the shared tail is charged once.
void test_shared_tail_pricing() {
    std::printf("test_shared_tail_pricing\n");
    hmcont::Model m;
    m.init();
    for (int d = 1; d <= hmcont::kMaxK; ++d) { m.reach[d] = 65536u * 50u; m.acc[d] = 65536u * 40u; }
    hmcont::Cost c;
    c.kappa_q16 = 0u;   // isolate tail sharing from per-stream verify growth
    bool one[hmcont::kMaxSlots] = {true};
    bool all[hmcont::kMaxSlots];
    for (auto &x : all) x = true;

    // (a) per-slot value must be identical whether one slot or eight want it,
    //     and the aggregate must be the sum: the tail is priced once.
    const hmcont::Extend e1 = hmcont::decide_extend(m, c, 8u, one, 2);
    const hmcont::Extend e8 = hmcont::decide_extend(m, c, 8u, all, 2);
    const uint64_t sum = uint64_t(e8.value_q16[0]) * 8u;
    const bool sums = sum <= uint64_t(e8.agg_q16) + 8u &&
                      uint64_t(e8.agg_q16) <= sum + 8u;
    const bool same_slot = e1.value_q16[0] == e8.value_q16[0];
    std::printf("    one slot agg=%u  eight slots agg=%u  8*per-slot=%llu\n",
                e1.agg_q16, e8.agg_q16, (unsigned long long)sum);
    check(same_slot, "a slot's marginal value does not depend on how many others want it");
    check(sums, "aggregate is the sum of per-slot values (tail charged once)");

    // (b) the decision must be monotone in the shared tail price.
    hmcont::Cost free_tail = c; free_tail.tail_q16 = 0u;
    hmcont::Cost dear_tail = c; dear_tail.tail_q16 = 65536u * 64u;
    const bool cheap = hmcont::decide_extend(m, free_tail, 8u, all, 2).extend;
    const bool dear = hmcont::decide_extend(m, dear_tail, 8u, all, 2).extend;
    std::printf("    tail=0 extend=%d | tail=64 units extend=%d\n", int(cheap), int(dear));
    check(cheap, "a free shared tail is taken whenever slots want the depth");
    check(!dear, "an unaffordable shared tail is refused even when slots want the depth");
}

// 4. Integer-only decision path: no floating point may appear in the header.
void test_no_float_in_header() {
    std::printf("test_no_float_in_header\n");
    FILE *f = std::fopen("integration/hm_continue.hpp", "rb");
    bool ok = false;
    if (f) {
        std::string raw;
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) raw.append(buf, n);
        std::fclose(f);
        // Strip comments first, otherwise prose like "no new collective" trips
        // a naive substring scan.
        std::string s;
        for (size_t i = 0; i < raw.size();) {
            if (i + 1 < raw.size() && raw[i] == '/' && raw[i + 1] == '*') {
                const size_t e = raw.find("*/", i + 2);
                i = (e == std::string::npos) ? raw.size() : e + 2;
            } else if (i + 1 < raw.size() && raw[i] == '/' && raw[i + 1] == '/') {
                const size_t e = raw.find('\n', i);
                i = (e == std::string::npos) ? raw.size() : e;
            } else {
                s.push_back(raw[i++]);
            }
        }
        const char *banned[] = {"double", "float", "cmath", "chrono", "malloc",
                                "operator new", "std::vector", "printf"};
        ok = true;
        for (const char *b : banned)
            if (s.find(b) != std::string::npos) { ok = false; std::printf("    found %s\n", b); }
    }
    check(ok, "header decision path has no float, clock, allocation or libm");
}

}  // namespace

int main() {
    std::printf("hm_continue.hpp checks\n");
    test_fixed_point_tracks_double();
    test_censoring();
    test_shared_tail_pricing();
    test_no_float_in_header();
    std::printf("failures: %d\n", failures);
    return failures ? 1 : 0;
}
