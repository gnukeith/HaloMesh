// tests.cpp - discriminating tests for the owner-side greedy tail.
//
// Every check runs twice: once with the source semantics (must pass) and once
// per mutation (must fail). A check that passes under its own mutation is not
// evidence of anything, so the harness reports the full caught matrix.
#include "cost.hpp"
#include "fixture.hpp"
#include "tail.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace osgt;

static int g_fail = 0;
static bool g_verbose = true;

#define REQUIRE(c, msg)                                                       \
    do {                                                                      \
        if (!(c)) {                                                           \
            ++g_fail;                                                         \
            std::printf("  FAIL %s (line %d)\n", msg, __LINE__);              \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------- T1 order
static bool t_reduce_order(const Mut &m) {
    bool ok = true;
    // transport/tests/test_transport.cpp:740-748
    ok &= f32_bits(reduce3_f32(0.1f, 0.1f, 0.5f, m)) == 0x3f333333u;
    ok &= f32_bits((0.5f + 0.1f) + 0.1f) == 0x3f333334u;
    ok &= f32_bits((0.5f + 0.1f) + 0.1f) != f32_bits(reduce3_f32(0.1f, 0.1f, 0.5f, m));
    // tests/test_reference_math.cpp:119-120
    ok &= reduce3_f32(0x1p27f, -0x1p27f, 3.f, m) == 3.f;
    ok &= reduce3_f32(3.f, 0x1p27f, -0x1p27f, m) == 0.f;
    // the native order is genuinely different from a permuted operand order
    ok &= reduce3_f32(0.1f, 0.1f, 0.5f, m) != reduce3_f32(0.5f, 0.1f, 0.1f, Mut{});
    return ok;
}

// ------------------------------------------------------------ T2 NaN order
static bool t_nan_priority(const Mut &m) {
    bool ok = true;
    const float na = bits_f32(0x7fc10000u), nb = bits_f32(0xffc30000u);
    // both operands NaN with different payloads: the first one must survive
    ok &= f32_bits(rank_add(na, nb, m)) == 0x7fc10000u;
    // and a signalling NaN must be quieted, not dropped
    ok &= f32_bits(rank_add(bits_f32(0x7f800001u), 1.f, m)) == 0x7fc00001u;
    // transport/tests/test_transport.cpp:819-846 generator, small n
    static const uint32_t edges[16] = {0x3f808000, 0x3f818000, 0x7f7f8000, 0x00008000,
                                       0x00008001, 0x80000000, 0x7f800000, 0xff800000,
                                       0x7f800001, 0xffc18001, 0x7fc5ffff, 0xff808080,
                                       0x807fffff, 0x00000001, 0xbf808000, 0xbf818000};
    for (size_t n : {1u, 15u, 16u, 17u, 64u}) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t bits = uint32_t(i) * 0x9e3779b9u;
            const float x = bits_f32(i < 32 ? edges[i % 16] : bits);
            const float y = bits_f32(i < 16 ? 0x80000000u : (i < 32 ? 0x7fc10000u : bits * 109u));
            const float z = bits_f32(i < 16 ? 0x80000000u : (i < 32 ? 0xffc30000u : bits * 313u));
            const float ref = ordered_add(ordered_add(x, y), z);
            ok &= f32_bits(reduce3_f32(x, y, z, m)) == f32_bits(ref);
        }
    }
    return ok;
}

// ------------------------------------------------------------- T3 BF16 RNE
static uint16_t nearest_bf16(float v) {
    const uint16_t cand = uint16_t(f32_bits(v) >> 16);
    uint16_t best = cand;
    double bestd = 1e300;
    for (int d = -2; d <= 2; ++d) {
        const uint16_t c = uint16_t(cand + d);
        const double dist = std::fabs(double(bf16_to_f32(c)) - double(v));
        if (dist < bestd || (dist == bestd && ((c & 1u) == 0u))) {
            bestd = dist;
            best = c;
        }
    }
    return best;
}
static bool t_bf16_rne(const Mut &m) {
    bool ok = true;
    for (uint32_t i = 0; i < 4096u; ++i) {
        const float v = bits_f32(i * 0x9e3779b9u);
        if (!std::isfinite(v)) continue;
        ok &= f32_to_bf16_rne(v, m) == nearest_bf16(v);
    }
    // BF16 has a 7-bit mantissa, so in [1,2) its ulp is 2^-7. These are the
    // exact midpoints between neighbouring patterns and must round to even,
    // which truncation cannot do.
    ok &= f32_to_bf16_rne(1.00390625f, m) == 0x3f80u;  // mid(3f80, 3f81)
    ok &= f32_to_bf16_rne(1.01171875f, m) == 0x3f82u;  // mid(3f81, 3f82)
    ok &= f32_to_bf16_rne(1.005859375f, m) == 0x3f81u; // above mid, rounds up
    // NaN is forced quiet, infinity and signed zero survive
    ok &= f32_to_bf16_rne(bits_f32(0x7f800001u), m) == 0x7fc0u;
    ok &= f32_to_bf16_rne(INFINITY, m) == 0x7f80u;
    ok &= f32_to_bf16_rne(-0.0f, m) == 0x8000u;
    return ok;
}

// ---------------------------------------------------------- T4 greedy ties
static bool t_greedy_tie(const Mut &m) {
    bool ok = true;
    const uint32_t vocab = 129280;
    {
        const uint32_t ids[4] = {9u, 5u, 7u, 3u};
        const float sc[4] = {1.f, 1.f, 1.f, 0.5f};
        const Pick p = greedy_select(ids, sc, 4, vocab, m);
        ok &= p.st == OK && p.tok == 5u;  // three tied maxima, lowest id wins
    }
    {
        const uint32_t ids[3] = {100u, 50u, 75u};
        const float sc[3] = {0.f, -0.f, -1.f};
        const Pick p = greedy_select(ids, sc, 3, vocab, m);
        ok &= p.st == OK && p.tok == 50u;
    }
    {
        const uint32_t ids[3] = {1u, 2u, 3u};
        const float sc[3] = {NAN, INFINITY, -INFINITY};
        const Pick p = greedy_select(ids, sc, 3, vocab, m);
        ok &= p.st == E_HIP;
    }
    {
        const uint32_t ids[2] = {vocab, 4u};
        const float sc[2] = {5.f, 1.f};
        const Pick p = greedy_select(ids, sc, 2, vocab, m);
        ok &= p.st == OK && p.tok == 4u;
    }
    return ok;
}

// ------------------------------------------- T5 -0.0 through the real sum
static bool t_neg_zero(const Mut &m) {
    bool ok = true;
    const float nz = -0.0f, pz = 0.0f;
    ok &= f32_bits(reduce3_f32(nz, pz, pz, m)) == 0x00000000u;
    ok &= f32_bits(reduce3_f32(pz, nz, pz, m)) == 0x00000000u;
    ok &= f32_bits(reduce3_f32(pz, pz, nz, m)) == 0x00000000u;
    const float a0[2] = {nz, 1.5f}, a1[2] = {pz, pz}, a2[2] = {pz, pz};
    float out[2];
    reduce3_arrays(a0, a1, a2, out, 2, m);
    ok &= f32_bits(out[0]) == 0x00000000u;
    ok &= f32_bits(out[1]) == f32_bits(1.5f);
    const float b0[1] = {bits_f32(0x7fc10000u)}, b1[1] = {pz}, b2[1] = {pz};
    reduce3_arrays(b0, b1, b2, out, 1, m);
    ok &= f32_bits(out[0]) == 0x7fc10000u;
    return ok;
}

// ------------------------------------------------------- T6 shard ordering
static bool t_shard_order(const Mut &m) {
    bool ok = true;
    std::vector<float> a0(64, 0.1f), a1(64, 0.1f), a2(64, 0.5f), out(64), out2(64);
    reduce3_arrays(a0.data(), a1.data(), a2.data(), out.data(), 64, m);
    for (float v : out) ok &= f32_bits(v) == 0x3f333333u;
    reduce3_arrays(a2.data(), a1.data(), a0.data(), out2.data(), 64, Mut{});
    for (float v : out2) ok &= f32_bits(v) == 0x3f333334u;
    return ok;
}

// ------------------------------------------------- T7 end-to-end equality
static bool t_equivalence(const Mut &m) {
    bool ok = true;
    struct Case {
        Geometry g;
        std::vector<uint8_t> tk;
        double min_cum;
        uint64_t seed;
    };
    const Case cases[3] = {
        {small_geometry(), {8, 5, 3}, 0.0, 0x1234},
        {small_geometry(), {8, 8, 8}, 0.35, 0x9876},
        {small_geometry(), {2, 8, 1}, 0.0, 0x5555},
    };
    for (const Case &cs : cases) {
        const TailState s = make_state(cs.g, 3, cs.tk, cs.seed, cs.min_cum);
        const auto reps = make_replicas(s, s.epoch, s.model_version);
        const TailResult base = run_tail(s, V_BASELINE, reps, Mut{}, Fault{});
        ok &= base.st == OK;
        for (int v : {int(V1_HEAD_REPLICA), int(V1B_ACT_GATHER), int(V2_FULL_REPLICA)}) {
            const TailResult c = run_tail(s, Variant(v), reps, m, Fault{});
            ok &= c.st == base.st;
            for (int r = 0; r < 3; ++r) {
                ok &= c.drafts[r] == base.drafts[r];
                ok &= c.counts[r] == base.counts[r];
                ok &= c.st_by_rank[r] == base.st_by_rank[r];
            }
            ok &= c.masks == base.masks;
            ok &= c.scores.size() == base.scores.size();
            for (size_t d = 0; d < base.scores.size() && d < c.scores.size(); ++d)
                ok &= same_bits(base.scores[d], c.scores[d]);
        }
    }
    return ok;
}

// ------------------------------------------------------- T8 error agreement
static bool t_error(const Mut &m) {
    bool ok = true;
    const Geometry g = small_geometry();
    const TailState s = make_state(g, 2, {8, 8}, 0x99, 0.0);
    const auto reps = make_replicas(s, s.epoch, s.model_version);
    Fault f;
    f.kind = Fault::ERROR_AT;
    f.depth = 2;
    f.rank = 1;
    f.code = E_HIP;
    f.rank2 = 2;
    f.code2 = E_RDMA;
    for (int v : {int(V_BASELINE), int(V1_HEAD_REPLICA), int(V1B_ACT_GATHER)}) {
        const TailResult r = run_tail(s, Variant(v), reps, (v == V_BASELINE ? Mut{} : m), f);
        ok &= r.st == E_HIP;  // the smallest non-OK code wins on every rank
        for (int rk = 0; rk < 3; ++rk) ok &= r.st_by_rank[rk] == E_HIP;
    }
    // a single failing rank still has to be agreed by all three
    Fault one;
    one.kind = Fault::ERROR_AT;
    one.depth = 3;
    one.rank = 2;
    one.code = E_NONFINITE;
    const TailResult r1 = run_tail(s, V1_HEAD_REPLICA, reps, m, one);
    ok &= r1.st == E_NONFINITE;
    for (int rk = 0; rk < 3; ++rk) ok &= r1.st_by_rank[rk] == E_NONFINITE;
    return ok;
}

// ---------------------------------------------------------- T9 stale replica
static bool t_stale(const Mut &m) {
    bool ok = true;
    const Geometry g = small_geometry();
    TailState s = make_state(g, 2, {8, 8}, 0x4242, 0.0);
    ok &= run_tail(s, V1_HEAD_REPLICA, make_replicas(s, s.epoch, s.model_version), Mut{}, Fault{})
              .st == OK;
    // epoch bumped by a cache rebuild
    TailState s2 = s;
    s2.epoch = s.epoch + 1u;
    ok &= run_tail(s2, V1_HEAD_REPLICA, make_replicas(s, s.epoch, s.model_version), m, Fault{})
              .st == E_PROTOCOL;
    // model reloaded underneath a stale replica
    TailState s3 = s;
    s3.model_version = s.model_version + 1u;
    ok &= run_tail(s3, V1_HEAD_REPLICA, make_replicas(s, s.epoch, s.model_version), m, Fault{})
              .st == E_PROTOCOL;
    // a replica for the wrong rank is also rejected
    auto wrong = make_replicas(s, s.epoch, s.model_version);
    wrong[1].rank = 2;
    ok &= run_tail(s, V1_HEAD_REPLICA, wrong, m, Fault{}).st == E_PROTOCOL;
    return ok;
}

// ---------------------------------------------------- T10 owner disagreement
static bool t_owner(const Mut &m) {
    bool ok = true;
    const Geometry g = small_geometry();
    const TailState s = make_state(g, 3, {8, 6, 4}, 0x31337, 0.0);
    const auto reps = make_replicas(s, s.epoch, s.model_version);
    const TailResult clean = run_tail(s, V_BASELINE, reps, Mut{}, Fault{});
    ok &= clean.st == OK;
    // a peer's local selection diverges; the owner's payload must still win
    Fault f;
    f.kind = Fault::PERTURB_LOCAL_SCORES;
    f.rank = 2;
    f.depth = 1;
    const TailResult pert = run_tail(s, V_BASELINE, reps, m, f);
    for (int r = 0; r < 3; ++r) ok &= pert.drafts[r] == clean.drafts[r];
    // V1 peers never select at all, so they must adopt the owner's ids
    const TailResult v1 = run_tail(s, V1_HEAD_REPLICA, reps, m, Fault{});
    for (int r = 0; r < 3; ++r) ok &= v1.drafts[r] == clean.drafts[r];
    // an out-of-range owner is rejected rather than silently defaulted
    TailState bad = s;
    bad.owner_rank = 3;
    ok &= run_tail(bad, V1_HEAD_REPLICA, reps, Mut{}, Fault{}).st == E_INVALID;
    return ok;
}

// ------------------------------------- T11 the mechanism actually removes a
// ------------------------------------- failure mode (property, not a mutation)
static bool t_hcorr_divergence(const Mut &) {
    bool ok = true;
    const Geometry g = small_geometry();
    const TailState s = make_state(g, 3, {8, 8, 8}, 0x2468, 0.0);
    const auto reps = make_replicas(s, s.epoch, s.model_version);
    Fault f;
    f.kind = Fault::PERTURB_HCORR;
    f.rank = 2;
    f.depth = 1;
    const TailResult cb = run_tail(s, V_BASELINE, reps, Mut{}, Fault{});
    const TailResult pb = run_tail(s, V_BASELINE, reps, Mut{}, f);
    const TailResult co = run_tail(s, V1_HEAD_REPLICA, reps, Mut{}, Fault{});
    const TailResult po = run_tail(s, V1_HEAD_REPLICA, reps, Mut{}, f);
    ok &= cb.scores.size() > 0 && co.scores.size() > 0;
    if (cb.scores.empty() || co.scores.empty()) return false;
    ok &= !same_bits(cb.scores[0], pb.scores[0]);  // baseline is sensitive
    ok &= same_bits(co.scores[0], po.scores[0]);   // the owner is not
    return ok;
}

// ------------------------------------------- T12 cost model vs simulation
static bool t_cost_model(const Mut &) {
    bool ok = true;
    const Geometry g = modeflip_geometry();
    for (uint32_t bs : {1u, 2u, 4u}) {
        const TailState s = make_state(g, bs, std::vector<uint8_t>(bs, 8), 0x777, 0.0);
        const auto reps = make_replicas(s, s.epoch, s.model_version);
        for (int v : {int(V_BASELINE), int(V1_HEAD_REPLICA), int(V1B_ACT_GATHER),
                      int(V2_FULL_REPLICA)}) {
            const TailResult sim = run_tail(s, Variant(v), reps, Mut{}, Fault{});
            const Cost c = model_cost(v, g, bs, g.block - 1u);
            ok &= sim.st == OK;
            if (sim.rounds != c.rounds) {
                if (g_verbose)
                    std::printf("  rounds mismatch v=%d bs=%u sim=%llu model=%u\n", v, bs,
                                (unsigned long long)sim.rounds, c.rounds);
                ok = false;
            }
            for (int r = 0; r < 3; ++r)
                if (sim.sent[r] != c.sent[r]) {
                    if (g_verbose)
                        std::printf("  bytes mismatch v=%d bs=%u rank=%d sim=%llu model=%llu\n",
                                    v, bs, r, (unsigned long long)sim.sent[r],
                                    (unsigned long long)c.sent[r]);
                    ok = false;
                }
        }
    }
    // Ragged depths must not change the shipped wire cost at all, because
    // both collectives are sized by bs (dspine2.cpp:1978 and :1995). Only the
    // scored candidate count shrinks, because the compact list is ragged aware.
    {
        const TailState uni = make_state(g, 3, {8, 8, 8}, 0xabc, 0.0);
        const TailState rag = make_state(g, 3, {8, 4, 2}, 0xabc, 0.0);
        const auto reps = make_replicas(uni, uni.epoch, uni.model_version);
        const TailResult a = run_tail(uni, V_BASELINE, reps, Mut{}, Fault{});
        const TailResult b = run_tail(rag, V_BASELINE, reps, Mut{}, Fault{});
        ok &= a.st == OK && b.st == OK;
        ok &= a.rounds == b.rounds;
        for (int r = 0; r < 3; ++r) {
            ok &= a.sent[r] == b.sent[r];
            ok &= b.scored_by[r] < a.scored_by[r];
        }
        if (g_verbose)
            std::printf("  ragged: rounds %llu vs %llu, scored %llu vs %llu\n",
                        (unsigned long long)a.rounds, (unsigned long long)b.rounds,
                        (unsigned long long)a.scored_by[0], (unsigned long long)b.scored_by[0]);
    }
    return ok;
}

struct TestCase {
    const char *name;
    bool (*fn)(const Mut &);
    bool mutation_target;  // false = property test, not expected to catch a mutation
    bool run_mutations;    // false = never run this one under a mutation
};

int main() {
    const TestCase tests[] = {
        {"reduce-order", t_reduce_order, true, true},
        {"nan-priority", t_nan_priority, true, true},
        {"bf16-rne", t_bf16_rne, true, true},
        {"greedy-tie", t_greedy_tie, true, true},
        {"neg-zero-through-reduce3", t_neg_zero, true, true},
        {"shard-order", t_shard_order, true, true},
        {"end-to-end-equivalence", t_equivalence, true, true},
        {"error-agreement", t_error, true, true},
        {"stale-replica", t_stale, true, true},
        {"owner-disagreement", t_owner, true, true},
        {"hcorr-divergence-property", t_hcorr_divergence, false, false},
        {"cost-model-vs-simulation", t_cost_model, false, false},
    };
    const int n_tests = int(sizeof(tests) / sizeof(tests[0]));
    bool caught[M_COUNT][16] = {};
    bool base_ok[16] = {};

    std::printf("== baseline (source semantics) ==\n");
    for (int t = 0; t < n_tests; ++t) {
        base_ok[t] = tests[t].fn(Mut{});
        std::printf("  %-28s %s\n", tests[t].name, base_ok[t] ? "pass" : "FAIL");
        if (!base_ok[t]) ++g_fail;
    }

    std::printf("== mutation coverage (X = the test failed, as required) ==\n");
    g_verbose = false;
    std::printf("  %-28s", "mutation");
    for (int t = 0; t < n_tests; ++t) std::printf(" %c", tests[t].name[0]);
    std::printf("\n");
    for (int mu = 1; mu < M_COUNT; ++mu) {
        std::printf("  %-28s", mut_name(mu));
        for (int t = 0; t < n_tests; ++t) {
            if (!tests[t].run_mutations) {
                std::printf(" -");
                continue;
            }
            const bool failed = !tests[t].fn(Mut{mu});
            caught[mu][t] = failed;
            std::printf(" %c", failed ? 'X' : '.');
        }
        std::printf("\n");
    }
    g_verbose = true;
    std::printf("  (columns: ");
    for (int t = 0; t < n_tests; ++t)
        std::printf("%c=%s%s ", tests[t].name[0], tests[t].name,
                    tests[t].run_mutations ? "" : "(property)");
    std::printf(")\n");

    std::printf("== mutation must be caught by at least one targeted test ==\n");
    for (int mu = 1; mu < M_COUNT; ++mu) {
        bool any = false;
        for (int t = 0; t < n_tests; ++t)
            if (tests[t].mutation_target && caught[mu][t]) any = true;
        std::printf("  %-28s %s\n", mut_name(mu), any ? "caught" : "NOT CAUGHT");
        if (!any) ++g_fail;
    }
    std::printf("%s (%d failures)\n", g_fail ? "FAILED" : "ALL CHECKS PASSED", g_fail);
    return g_fail ? 1 : 0;
}
