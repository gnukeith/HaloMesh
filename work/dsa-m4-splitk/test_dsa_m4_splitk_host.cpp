#include "dsa_m4_splitk_spec.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace dsa;

static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(1);
    }
}

static constexpr int kRows = M * K + M;
static constexpr int kP0 = kRows - M;
static constexpr int kS = 20;

static void conversions() {
    for (unsigned i = 0; i < 65536; ++i) {
        const unsigned e = (i >> 10) & 31u, m = i & 1023u;
        unsigned expect;
        if (e == 31u) {
            expect = 0x7f800000u | (m << 13) | (m ? 0x400000u : 0u);
            expect |= (i & 0x8000u) << 16;
            check(bits(half(uint16_t(i))) == expect, "binary16 special/NaN");
        } else {
            const float v = e == 0u ? std::ldexp(float(m), -24)
                                    : std::ldexp(float(1024u + m), int(e) - 25);
            const float sv = (i & 0x8000u) ? -v : v;
            check(bits(half(uint16_t(i))) == bits(sv), "binary16 decode");
        }
    }
    for (int i = 0; i < 256; ++i) {
        const unsigned e = (i >> 3) & 15u, m = i & 7u;
        if ((i & 127) == 127) {
            const unsigned expect = 0x7fc00000u | (unsigned(i & 128) << 24);
            check(bits(e4m3(uint8_t(i))) == expect, "E4M3FN NaN");
        } else {
            float v = std::ldexp(float(e ? 8u + m : m), e ? int(e) - 10 : -9);
            if (i & 128) v = -v;
            check(bits(e4m3(uint8_t(i))) == bits(v), "E4M3FN decode");
        }
    }
    // Legacy glibc-matching exp sample.
    uint32_t seed = 37;
    for (int i = 0; i < 500000; ++i) {
        seed = seed * 1664525u + 1013904223u;
        const float x = -float(seed) * 0x1.ap-26f;
        check(bits(device_exp(x)) == bits(std::exp(x)), "legacy exp");
    }
    // Deterministic Split-K exp: boundaries + accuracy + ulp.
    check(bits(splitk_exp(0.0f)) == bits(1.0f), "exp +0");
    check(bits(splitk_exp(-0.0f)) == bits(1.0f), "exp -0");
    check(splitk_exp(-INFINITY) == 0.0f && bits(splitk_exp(-INFINITY)) == 0, "exp -inf");
    check(splitk_exp(-104.0f) == 0.0f && splitk_exp(-200.0f) == 0.0f, "exp clamp");
    check(std::isnan(splitk_exp(NAN)), "exp NaN");
    check(splitk_exp(1.0f) == 1.0f && splitk_exp(INFINITY) == 1.0f, "exp nonpositive domain");
    check(bits(splitk_exp(-0x1p-25f)) == bits(1.0f), "exp threshold");
    const float below = std::nextafter(-0x1p-25f, -1.0f);
    check(bits(splitk_exp(below)) == bits(as_float(0x3f7fffff)), "exp below threshold");
    check(splitk_exp(-103.279999f) == as_float(1u), "exp min subnormal");
    check(splitk_exp(-10.0f) > 0, "exp positive");
    seed = 123456789u;
    auto nrand = [&] { seed = seed * 1664525u + 1013904223u; return seed; };
    double max_abs = 0;
    long max_ulp = 0;
    uint64_t exp_fnv = 14695981039346656037ull;
    for (int i = 0; i < 1000000; ++i) {
        float x;
        for (;;) {
            const uint32_t u = 0x80000000u | (nrand() & 0x7fffffffu);
            x = as_float(u);
            if (x < -2.0e-8f && x > -104.0f) break;
        }
        const float y = splitk_exp(x);
        const double ref = std::exp(double(x));
        const double err = std::fabs(double(y) - ref);
        if (err > max_abs) max_abs = err;
        if (x > -86.0f) {
            const float rf = float(ref);
            const long ulp = std::abs(long(bits(y)) - long(bits(rf)));
            if (ulp > max_ulp) max_ulp = ulp;
        }
        exp_fnv ^= bits(y);
        exp_fnv *= 1099511628211ull;
    }
    check(max_abs <= 2.0e-7, "splitk_exp abs error");
    check(max_ulp <= 2, "splitk_exp ulp error");
    std::printf("exp max_abs=%.3e max_ulp=%ld fnv=%016llx\n",
                max_abs, max_ulp, (unsigned long long)exp_fnv);
    // The 4-step DPP tree must give bit-identical results in all 16 lanes.
    float qv[D], kv[D], lanes[16];
    for (int iter = 0; iter < 4096; ++iter) {
        for (int d = 0; d < D; ++d) {
            qv[d] = float(int(nrand() >> 16) - 32768) * 0x1p-15f;
            kv[d] = float(int(nrand() >> 16) - 32768) * 0x1p-15f;
        }
        splitk_dot_lanes(qv, kv, lanes);
        for (int j = 1; j < 16; ++j)
            check(bits(lanes[j]) == bits(lanes[0]), "DPP dot lane uniformity");
    }
}

struct LegacyPin {
    const char* format;
    int u;
    uint64_t out, state, ranks, merged, cp3;
};
static constexpr LegacyPin kLegacyPins[] = {
    {"F16",       2048, 0x66748520e2c491dcull, 0x347bcbe5474e37f8ull, 0xb79a77721c999250ull, 0x0574e5ef5d391a82ull, 0x87416d665d1fcccaull},
    {"F16",       2970, 0x4f3a1574eaacec67ull, 0xfcc9d6b4b515ee86ull, 0x584d81de3b55d7a9ull, 0x41131795b69d10baull, 0x98ae74d60e90028dull},
    {"F16",       5120, 0x99a1e14cbbc01eebull, 0x1a50a83d5ccc8e1full, 0x8dc1f02555369c7eull, 0xfe2aaaf26f2a2a21ull, 0x657a0a2a919694fcull},
    {"F16",       8192, 0xd2ff94298ec35f88ull, 0x6002df71baa11c24ull, 0x7ef34d58d842cdf4ull, 0x8103b82db6b09c63ull, 0x5546f76eae56a104ull},
    {"FP8-row",   2048, 0x4145f22c79c678a1ull, 0x2168c37ff78f83b0ull, 0x41557949ae6104a0ull, 0x214255a39a3d721bull, 0xdd5effe960b4f454ull},
    {"FP8-row",   2970, 0xc57978f9907665c7ull, 0xad29eef23fb06717ull, 0xcab17fa8105c416full, 0xc814cb2be4736e70ull, 0xc755db60f8a75122ull},
    {"FP8-row",   5120, 0x69b064a0f9882739ull, 0xb8db2751c4bf9e10ull, 0x80eda3256078e1beull, 0xa2a8d4a28b8bf4cbull, 0x748f572d06c971f2ull},
    {"FP8-row",   8192, 0xc21c76e61e1f1ab4ull, 0x1fbe9b9f48d2ddb4ull, 0x3386ba1ca3ca31bcull, 0x7f396dbe66796392ull, 0x45436205e67b5860ull},
    {"FP8-block", 2048, 0x38d7884f56491eeeull, 0xdf43fca83f5efab3ull, 0x54c7e39c179dc143ull, 0x80e3b77b6d1e4819ull, 0x7bd55538ab86f304ull},
    {"FP8-block", 2970, 0xb82fc65ddf6367c8ull, 0xa1b7b0e0da20e1fcull, 0x3384c716651df13bull, 0x77f0cd445c35bf21ull, 0xa9212dbf549dcd32ull},
    {"FP8-block", 5120, 0x850567b84e677967ull, 0xa4c934f2dffef24eull, 0x5a77ada38a7b5bdaull, 0x1b2d58d05369e0b5ull, 0x83667cee87d45289ull},
    {"FP8-block", 8192, 0x6ec716920279b9efull, 0x5722d16e54827abcull, 0x1360c3b4c72c5e3cull, 0xc8d309d4a6ee0d0dull, 0xeae6c6bc3d8a8411ull},
};

template<class Row>
static void legacy_case(const char* name, int u) {
    const LegacyPin* pin = nullptr;
    for (const LegacyPin& p : kLegacyPins)
        if (p.u == u && std::strcmp(p.format, name) == 0) pin = &p;
    check(pin != nullptr, "legacy pin lookup");
    auto lists = overlap_lists(u);
    Plan plan;
    check(make_union(lists, kP0, kRows, plan) == ok && int(plan.size()) == u, "legacy union");
    std::vector<Row> kv(kRows);
    std::vector<float> q(N * D), out(N * D);
    fixture(q, kv);
    std::vector<State> ref(N), local(3 * N), merged(N);
    check(dsa_m4_fused_emu<Row>(q.data(), kv, plan, kP0, ref.data(), out.data()) == ok, "legacy M4");
    for (int r = 0; r < 3; ++r) {
        const int lo = u * r / 3, hi = u * (r + 1) / 3;
        Plan slice(plan.begin() + lo, plan.begin() + hi);
        check(dsa_m4_fused_emu<Row>(q.data(), kv, slice, kP0,
                                    local.data() + r * N, nullptr) == ok, "legacy rank");
    }
    std::vector<float> cp(N * D);
    for (int i = 0; i < N; ++i) {
        merged[i] = cp3_merge_serial(local[i], local[N + i], local[2 * N + i]);
        check(normalize(merged[i], cp.data() + i * D) == ok, "legacy CP3 normalize");
    }
    const uint64_t h_out = fnv64(out.data(), out.size() * 4);
    const uint64_t h_state = fnv64(ref.data(), ref.size() * sizeof(State));
    const uint64_t h_ranks = fnv64(local.data(), local.size() * sizeof(State));
    const uint64_t h_merged = fnv64(merged.data(), merged.size() * sizeof(State));
    const uint64_t h_cp = fnv64(cp.data(), cp.size() * 4);
    check(h_out == pin->out && h_state == pin->state && h_ranks == pin->ranks &&
          h_merged == pin->merged && h_cp == pin->cp3, "legacy FNV pins");
    std::printf("legacy %s U=%d out=%016llx state=%016llx ranks=%016llx merged=%016llx cp3=%016llx\n",
                name, u, (unsigned long long)h_out, (unsigned long long)h_state,
                (unsigned long long)h_ranks, (unsigned long long)h_merged,
                (unsigned long long)h_cp);
}

static State poisoned_state() {
    State s;
    s.s.max = as_float(0x5a5a5a5au);
    s.s.sum = as_float(0x5a5a5a5au);
    std::fill_n(s.out, D, as_float(0x5a5a5a5au));
    return s;
}

template<class Row>
static unsigned run_attn_merge(const float* q, const std::vector<Row>& kv, const Plan& plan,
                               int p0, int S, const int* bounds,
                               State* split, int* counts, State* merged, float* out,
                               unsigned* attn_err = nullptr) {
    unsigned aerr = splitk_attn_emu<Row>(q, kv, plan, p0, S, bounds, split, counts);
    if (attn_err) *attn_err = aerr;
    if (aerr & invalid) return aerr;
    unsigned merr = splitk_merge_emu(split, S, counts, merged, out);
    return aerr | merr;
}

// Templated negative/edge tests that need a real fixture row type.
template<class Row>
static void splitk_case(const char* name, int u, bool refs) {
    const SplitKPin* pin = splitk_pin(name, u);
    check(pin != nullptr, "splitk pin lookup");
    auto lists = overlap_lists(u);
    Plan plan;
    check(make_union(lists, kP0, kRows, plan) == ok && int(plan.size()) == u, "splitk union");
    std::vector<Row> kv(kRows);
    std::vector<float> q(N * D);
    fixture(q, kv);
    std::vector<int> bounds;
    check(split_bounds(plan, kS, bounds), "splitk bounds");
    check(splitk_bounds_valid(bounds.data(), kS, int(plan.size())), "bounds valid");
    std::vector<State> split(size_t(kS) * N), merged(N);
    std::vector<int> counts(kS * M);
    std::vector<float> out(N * D);
    std::fill_n(split.data(), split.size(), poisoned_state());
    std::fill_n(merged.data(), merged.size(), poisoned_state());
    std::fill_n(counts.data(), counts.size(), 0x5a5a5a5a);
    std::fill_n(out.data(), out.size(), as_float(0x5a5a5a5au));
    const unsigned err = dsa_m4_splitk_emu<Row>(q.data(), kv, plan, kP0, kS, bounds.data(),
                                                split.data(), counts.data(), merged.data(), out.data());
    check(err == ok, "splitk combined emu");
    const uint64_t hs = fnv64(split.data(), split.size() * sizeof(State));
    const uint64_t hm = fnv64(merged.data(), merged.size() * sizeof(State));
    const uint64_t ho = fnv64(out.data(), out.size() * 4);
    const uint64_t hc = fnv64(counts.data(), counts.size() * 4);
    check(hs == pin->states && hm == pin->merged && ho == pin->out && hc == pin->counts,
          "splitk FNV pins");
    double max32 = 0, max64 = 0;
    if (refs) {
        std::vector<float> r32(N * D);
        std::vector<double> r64(size_t(N) * D);
        check(splitk_ref_fp32<Row>(q.data(), kv, plan, kP0, r32.data()) == ok, "fp32 ref");
        check(splitk_ref_fp64<Row>(q.data(), kv, plan, kP0, r64.data()) == ok, "fp64 ref");
        for (int i = 0; i < N * D; ++i) {
            max32 = std::max(max32, std::fabs(double(out[i]) - double(r32[i])));
            max64 = std::max(max64, std::fabs(double(out[i]) - r64[i]));
        }
        check(max32 <= 2.0e-5, "splitk vs fp32 ref tolerance");
        check(max64 <= 2.0e-5, "splitk vs fp64 ref tolerance");
    }
    std::printf("splitk %s U=%d states=%016llx merged=%016llx out=%016llx counts=%016llx max32=%.3e max64=%.3e\n",
                name, u, (unsigned long long)hs, (unsigned long long)hm,
                (unsigned long long)ho, (unsigned long long)hc, max32, max64);

    // Determinism: identical buffers on repeat.
    {
        std::vector<State> split2(size_t(kS) * N), merged2(N);
        std::vector<int> counts2(kS * M);
        std::vector<float> out2(N * D);
        check(run_attn_merge<Row>(q.data(), kv, plan, kP0, kS, bounds.data(),
                                  split2.data(), counts2.data(), merged2.data(), out2.data()) == ok,
              "splitk repeat");
        check(std::memcmp(split.data(), split2.data(), split.size() * sizeof(State)) == 0 &&
              std::memcmp(merged.data(), merged2.data(), merged.size() * sizeof(State)) == 0 &&
              std::memcmp(counts.data(), counts2.data(), counts.size() * sizeof(int)) == 0 &&
              std::memcmp(out.data(), out2.data(), out.size() * 4) == 0, "splitk determinism");
    }
    // Empty split inserted in the middle must be an exact identity.
    {
        std::vector<int> b2;
        for (int s = 0; s <= kS; ++s) {
            b2.push_back(bounds[s]);
            if (s == 10) b2.push_back(bounds[s]);
        }
        const int S2 = kS + 1;
        check(splitk_bounds_valid(b2.data(), S2, int(plan.size())), "empty-insert bounds");
        std::vector<State> split2(size_t(S2) * N), merged2(N);
        std::vector<int> counts2(S2 * M);
        std::vector<float> out2(N * D);
        check(run_attn_merge<Row>(q.data(), kv, plan, kP0, S2, b2.data(),
                                  split2.data(), counts2.data(), merged2.data(), out2.data()) == ok,
              "empty split run");
        check(std::memcmp(merged.data(), merged2.data(), merged.size() * sizeof(State)) == 0 &&
              std::memcmp(out.data(), out2.data(), out.size() * 4) == 0, "empty split identity");
    }
    // CP3 regroup: fold the 20 splits into 3 rank summaries, then CP3 merge.
    {
        const int cuts[4] = {0, 7, 14, kS};
        std::vector<State> ranks(size_t(3) * N), rev(size_t(3) * N);
        for (int r = 0; r < 3; ++r) {
            check(splitk_merge_emu(split.data() + size_t(cuts[r]) * N, cuts[r + 1] - cuts[r],
                                   nullptr, ranks.data() + r * N, nullptr) == ok, "rank fold");
            std::memcpy(rev.data() + r * N, ranks.data() + (2 - r) * N, N * sizeof(State));
        }
        std::vector<State> merged_cp3(N);
        std::vector<float> out_cp3(N * D), out_rev(N * D);
        check(cp3_merge_emu(ranks.data(), merged_cp3.data(), out_cp3.data()) == ok, "cp3 merge");
        check(cp3_merge_emu(rev.data(), merged_cp3.data(), out_rev.data()) == ok, "cp3 reverse");
        double max_cp = 0;
        int changed = 0, rev_changed = 0;
        for (int i = 0; i < N * D; ++i) {
            max_cp = std::max(max_cp, std::fabs(double(out[i]) - double(out_cp3[i])));
            if (bits(out[i]) != bits(out_cp3[i])) ++changed;
            if (bits(out[i]) != bits(out_rev[i])) ++rev_changed;
        }
        check(max_cp <= 2.0e-5, "CP3 regroup tolerance");
        check(rev_changed > 0, "CP3 reverse detected");
        // One empty rank is an exact identity for the two remaining ranks.
        std::vector<State> ranks_empty(size_t(3) * N, State{});
        std::memcpy(ranks_empty.data(), ranks.data(), N * sizeof(State));
        std::memcpy(ranks_empty.data() + 2 * N, ranks.data() + 2 * N, N * sizeof(State));
        std::vector<State> two(size_t(2) * N), m2(N);
        std::memcpy(two.data(), ranks.data(), N * sizeof(State));
        std::memcpy(two.data() + N, ranks.data() + 2 * N, N * sizeof(State));
        std::vector<State> me(N);
        std::vector<float> out_e(N * D), out_two(N * D);
        check(cp3_merge_emu(ranks_empty.data(), me.data(), out_e.data()) == ok, "cp3 empty rank");
        check(splitk_merge_emu(two.data(), 2, nullptr, m2.data(), out_two.data()) == ok, "two rank");
        check(std::memcmp(out_e.data(), out_two.data(), out_e.size() * 4) == 0 &&
              std::memcmp(me.data(), m2.data(), me.size() * sizeof(State)) == 0, "empty rank identity");
        std::vector<State> all_empty(size_t(3) * N, State{}), me2(N);
        std::vector<float> oe2(N * D);
        check(cp3_merge_emu(all_empty.data(), me2.data(), oe2.data()) == empty, "cp3 all empty");
        std::printf("cp3 %s U=%d max_abs=%.3e changed=%d reverse_changed=%d empty_ok=1\n",
                    name, u, max_cp, changed, rev_changed);
    }

    if (u == 2048) {
        // Bounds validation failures.
        {
            std::vector<State> s2(size_t(kS) * N), m2(N);
            std::vector<int> c2(kS * M);
            std::vector<float> o2(N * D);
            check(splitk_attn_emu<Row>(q.data(), kv, plan, kP0, 0, bounds.data(),
                                       s2.data(), c2.data()) == invalid, "S=0 invalid");
            auto bad_bounds = [&](auto mutate, const char* what) {
                std::vector<int> b = bounds;
                mutate(b);
                check(splitk_attn_emu<Row>(q.data(), kv, plan, kP0, kS, b.data(),
                                           s2.data(), c2.data()) == invalid, what);
            };
            check(splitk_attn_emu<Row>(q.data(), kv, plan, kP0, kS, nullptr,
                                       s2.data(), c2.data()) == invalid, "null bounds invalid");
            bad_bounds([](std::vector<int>& b) { b[0] = 1; }, "bounds b0 != 0");
            bad_bounds([&](std::vector<int>& b) { b[kS] = int(plan.size()) - 1; }, "bounds bS != n");
            bad_bounds([&](std::vector<int>& b) { b[3] = -1; }, "bounds negative");
            bad_bounds([&](std::vector<int>& b) { b[kS] = int(plan.size()) + 1; }, "bounds > n");
            bad_bounds([&](std::vector<int>& b) { b[5] = b[6] + 1; }, "bounds nonmonotonic");
        }
        // Plan validation failures.
        {
            std::vector<State> s2(size_t(kS) * N), m2(N);
            std::vector<int> c2(kS * M);
            std::vector<float> o2(N * D);
            auto bad_plan = [&](Plan p, const char* what) {
                check(splitk_attn_emu<Row>(q.data(), kv, p, kP0, kS, bounds.data(),
                                           s2.data(), c2.data()) == invalid, what);
            };
            {
                Plan p = plan;
                p[10].pos = p[9].pos;
                bad_plan(p, "plan duplicate/order");
            }
            {
                Plan p = plan;
                p[10].mask = 0;
                bad_plan(p, "plan mask zero");
            }
            {
                Plan p = plan;
                p[10].mask = 1u << M;
                bad_plan(p, "plan mask high bit");
            }
            {
                Plan p = plan;
                p[0].pos = -1;
                bad_plan(p, "plan pos negative");
            }
            {
                Plan p = plan;
                p.back().pos = kRows;
                bad_plan(p, "plan pos rows");
            }
            bad_plan({{kP0 + 2, 1u}}, "causal future token0");
            bad_plan({{kP0 + 2, 5u}}, "causal mixed mask");
            bad_plan({{2, 1u}, {1, 1u}}, "plan unsorted");
            bad_plan({{kRows, 1u}}, "plan pos out of range");
            bad_plan({{-1, 1u}}, "plan pos negative small");
            {
                Plan p(size_t(M * K) + 1, Entry{0, 1u});
                bad_plan(p, "plan n > M*K");
            }
            // Valid causal self row for token 2 (pos p0+2) alone.
            Plan one{{kP0 + 2, 4u}};
            std::vector<int> b1{0, 1};
            check(splitk_attn_emu<Row>(q.data(), kv, one, kP0, 1, b1.data(), s2.data(), c2.data()) == ok,
                  "causal self valid");
            check(splitk_merge_emu(s2.data(), 1, c2.data(), m2.data(), o2.data()) == empty,
                  "token-empty pipeline");
            // Token count > K is accepted by attention but rejected by merge counts check.
            Plan big;
            big.reserve(K + 1);
            for (int i = 0; i <= K; ++i) big.push_back({i, 1u});
            std::vector<State> s3(size_t(kS) * N);
            std::vector<int> c3(kS * M);
            std::vector<int> bbig;
            check(split_bounds(big, kS, bbig), "count>K bounds");
            check(splitk_attn_emu<Row>(q.data(), kv, big, kP0, kS, bbig.data(),
                                       s3.data(), c3.data()) == ok, "count>K attention");
            check(splitk_merge_emu(s3.data(), kS, c3.data(), m2.data(), o2.data()) == invalid,
                  "count>K merge invalid");
        }
        // Nonfinite rows / scales / query.
        {
            auto run = [&](const std::vector<Row>& kv2, const std::vector<float>& q2,
                           unsigned& aerr, unsigned& merr) {
                std::vector<State> s2(size_t(kS) * N), m2(N);
                std::vector<int> c2(kS * M);
                std::vector<float> o2(N * D);
                aerr = splitk_attn_emu<Row>(q2.data(), kv2, plan, kP0, kS, bounds.data(),
                                            s2.data(), c2.data());
                merr = (aerr & invalid) ? 0u
                       : splitk_merge_emu(s2.data(), kS, c2.data(), m2.data(), o2.data());
            };
            const int pos = plan[0].pos;
            unsigned aerr = 0, merr = 0;
            if constexpr (std::is_same_v<Row, F16>) {
                {
                    auto k2 = kv;
                    k2[pos].data[0] = 0x7c00u;  // +inf in K -> score inf -> sum NaN
                    run(k2, q, aerr, merr);
                    check(aerr == nonfinite && merr == invalid, "F16 K inf errors");
                }
                {
                    auto k2 = kv;
                    k2[pos].data[0] = 0x7e00u;  // NaN in K
                    run(k2, q, aerr, merr);
                    check(aerr == nonfinite && merr == invalid, "F16 K NaN errors");
                }
                {
                    auto k2 = kv;
                    k2[pos].data[D] = 0x7c00u;  // +inf in V, finite K
                    run(k2, q, aerr, merr);
                    check(aerr == nonfinite && merr == nonfinite, "F16 V inf errors");
                }
                {
                    auto q2 = q;
                    q2[0] = NAN;
                    run(kv, q2, aerr, merr);
                    check(aerr == nonfinite && merr == invalid, "Q NaN errors");
                }
            } else {
                const float bad_scales[4] = {0.0f, -1.0f, INFINITY, NAN};
                for (float bs : bad_scales) {
                    {
                        auto k2 = kv;
                        k2[pos].scale[0] = bs;
                        run(k2, q, aerr, merr);
                        check(aerr == nonfinite && merr == invalid, "FP8 bad K scale");
                    }
                    {
                        auto k2 = kv;
                        k2[pos].scale[Row::blocks / 2] = bs;
                        run(k2, q, aerr, merr);
                        check(aerr == nonfinite && merr == nonfinite, "FP8 bad V scale");
                    }
                }
            }
        }
    }
    if (u == 2970) {
        // Mask skipping: mutate a single-token row; only that token's state changes.
        int row = -1, tok = -1;
        for (const Entry& e : plan) {
            if (__builtin_popcount(e.mask) == 1) {
                row = e.pos;
                tok = __builtin_ctz(e.mask);
                break;
            }
        }
        check(row >= 0 && tok >= 0, "found single-token row");
        auto kv2 = kv;
        if constexpr (std::is_same_v<Row, F16>) {
            for (uint16_t& h : kv2[row].data) h = 0x3c00u;  // all 1.0
        } else {
            for (uint8_t& b : kv2[row].data) b = 0x38u;     // 1.0 E4M3
            for (float& sc : kv2[row].scale) sc = 1.0f;
        }
        std::vector<State> split2(size_t(kS) * N), merged2(N);
        std::vector<int> counts2(kS * M);
        std::vector<float> out2(N * D);
        check(run_attn_merge<Row>(q.data(), kv2, plan, kP0, kS, bounds.data(),
                                  split2.data(), counts2.data(), merged2.data(), out2.data()) == ok,
              "mask-skip run");
        int selected_changed = 0, other_changed = 0;
        for (int i = 0; i < N; ++i) {
            const bool diff = std::memcmp(&merged[i], &merged2[i], sizeof(State)) != 0;
            if ((i / H) == tok) selected_changed += diff ? 1 : 0;
            else other_changed += diff ? 1 : 0;
        }
        check(selected_changed > 0 && other_changed == 0, "mask skipping isolation");
    }
}

int main() {
    conversions();
    for (int u : {2048, 2970, 5120, 8192}) {
        legacy_case<F16>("F16", u);
        legacy_case<FP8<D>>("FP8-row", u);
        legacy_case<FP8<128>>("FP8-block", u);
    }
    for (int u : {2048, 2970, 5120, 8192}) {
        splitk_case<F16>("F16", u, true);
        splitk_case<FP8<D>>("FP8-row", u, true);
    }
    splitk_case<FP8<128>>("FP8-block", 2048, true);
    std::puts("PASS Split-K host parity, refs, pins, empty splits, masks, CP3, negative controls");
    return 0;
}
