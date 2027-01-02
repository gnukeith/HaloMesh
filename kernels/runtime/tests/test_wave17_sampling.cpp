// Deterministic 0-bit oracle suite for exact sampling, speculative
// accept/reject, RNG state, full-vocab and sharded p/k parity.
// Host-only; links the actual runtime math.cpp, forward.cpp (filtered_rng)
// and transport engram hash stubs. No device calls.
#include "runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <tuple>
#include <vector>

using hmrt::kVocab;
using hmrt::Rng;

static int g_failures = 0;
static int g_checks = 0;

static void check(bool ok, const std::string &label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    } else {
        std::printf("PASS: %s\n", label.c_str());
    }
}
static void info(const std::string &text) { std::printf("INFO: %s\n", text.c_str()); }

static uint64_t dbits(double v) {
    uint64_t u;
    std::memcpy(&u, &v, 8);
    return u;
}
static uint64_t fbits(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return u;
}
static bool same_double(double a, double b) { return dbits(a) == dbits(b); }
static std::string hexd(double v) {
    char buf[40];
    std::snprintf(buf, sizeof(buf), "0x%016llx", (unsigned long long)dbits(v));
    return buf;
}

// Independent SplitMix64 oracle for Rng.
struct OracleRng {
    uint64_t state;
    explicit OracleRng(uint64_t seed)
        : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() { return double(next() >> 11) * 0x1.0p-53; }
};

static uint64_t mix64_ref(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static Rng oracle_filtered_rng(uint64_t seed, uint64_t step, uint32_t sequence, uint32_t pos) {
    return Rng(mix64_ref(mix64_ref(seed ^ step) ^ (uint64_t(sequence) << 32) ^ pos));
}

// Independent oracle for the float Gumbel noise formula.
static float oracle_gumbel(uint64_t h) {
    if (h >> 63) {
        float v = (float(~h) + .5f) * 0x1p-64f;
        float u = 1.f - v;
        return -std::log(u == 1.f ? v : -std::log(u) * (v / (1.f - u)));
    }
    return -std::log(-std::log((float(h) + .5f) * 0x1p-64f));
}

struct TokenResult {
    uint32_t token = 0;
    uint64_t state_after = 0;
    int draws = 0;
};


// Canonical full-sort oracle: descending score, lower ID; sorted-order sums.
// `normalize='d'` divides, `normalize='m'` multiplies by a reciprocal.
static void oracle_distribution(const std::vector<float> &l, int n, float temp, uint32_t top_k,
                                float top_p, char normalize, std::vector<double> &probs) {
    probs.assign(size_t(n), 0.0);
    if (n <= 0) return;
    if (!(temp > 0.f)) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (l[size_t(i)] > l[size_t(best)]) best = i;
        probs[size_t(best)] = 1.0;
        return;
    }
    double inv_t = 1.0 / double(std::max(temp, 1e-5f));
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(l[size_t(i)]) * inv_t; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ka = key(a), kb = key(b);
        return ka != kb ? ka > kb : a < b;
    });
    double maxv = key(order[0]);
    int keep = (top_k > 0 && int(top_k) < n) ? int(top_k) : n;
    bool use_top_p = top_p > 0.f && top_p < 1.f;
    std::vector<double> e(static_cast<size_t>(keep));
    if (use_top_p) {
        double s = 0.0;
        for (int i = 0; i < keep; ++i) {
            e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
            s += e[size_t(i)];
        }
        double need = double(top_p) * s, cum = 0.0;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[size_t(i)];
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp < 1) kp = 1;
        keep = kp;
        e.resize(size_t(keep));
    }
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) {
        probs[size_t(order[0])] = 1.0;
        return;
    }
    if (normalize == 'm') {
        double inv = 1.0 / sum;
        for (int i = 0; i < keep; ++i)
            probs[size_t(order[size_t(i)])] = e[size_t(i)] * inv;
    } else {
        for (int i = 0; i < keep; ++i)
            probs[size_t(order[size_t(i)])] = e[size_t(i)] / sum;
    }
}

static TokenResult oracle_sample(const std::vector<float> &l, int n, float temp, uint32_t top_k,
                                 float top_p, uint64_t seed) {
    TokenResult out;
    OracleRng rng(seed);
    out.state_after = rng.state;
    if (n <= 0) return out;
    if (!(temp > 0.f)) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (l[size_t(i)] > l[size_t(best)]) best = i;
        out.token = uint32_t(best);
        return out;
    }
    double inv_t = 1.0 / double(std::max(temp, 1e-5f));
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(l[size_t(i)]) * inv_t; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ka = key(a), kb = key(b);
        return ka != kb ? ka > kb : a < b;
    });
    double maxv = key(order[0]);
    int keep = (top_k > 0 && int(top_k) < n) ? int(top_k) : n;
    bool use_top_p = top_p > 0.f && top_p < 1.f;
    std::vector<double> e(static_cast<size_t>(keep));
    if (use_top_p) {
        double s = 0.0;
        for (int i = 0; i < keep; ++i) {
            e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
            s += e[size_t(i)];
        }
        double need = double(top_p) * s, cum = 0.0;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[size_t(i)];
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp < 1) kp = 1;
        keep = kp;
        e.resize(size_t(keep));
    }
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        e[size_t(i)] = std::exp(key(order[size_t(i)]) - maxv);
        sum += e[size_t(i)];
    }
    if (!(sum > 0.0)) {
        out.token = uint32_t(order[0]);
        return out;
    }
    double u = rng.uniform01() * sum, acc = 0.0;
    out.draws = 1;
    out.token = uint32_t(order[size_t(keep - 1)]);
    for (int i = 0; i < keep; ++i) {
        acc += e[size_t(i)];
        if (u < acc) {
            out.token = uint32_t(order[size_t(i)]);
            break;
        }
    }
    out.state_after = rng.state;
    return out;
}

static void test_rng_state() {
    const uint64_t expected_next[3][3] = {
        {0x6e789e6aa1b965f4ULL, 0x06c45d188009454fULL, 0xf88bb8a8724c81ecULL},
        {0x910a2dec89025cc1ULL, 0xbeeb8da1658eec67ULL, 0xf893a2eefb32555eULL},
        {0x808475f02ee37363ULL, 0x6434ff62b4e8edd1ULL, 0x540d6c3702d41b8cULL},
    };
    const uint64_t seeds[3] = {0, 1, 17};
    bool ok = true;
    for (int s = 0; s < 3; ++s) {
        Rng r(seeds[s]);
        OracleRng o(seeds[s]);
        if (r.state != o.state) ok = false;
        for (int i = 0; i < 3; ++i) {
            uint64_t got = r.next(), want = o.next();
            if (got != want || got != expected_next[s][i]) ok = false;
        }
        // uniform01 consumes the same state and uses the top 53 bits exactly.
        Rng ru(seeds[s]);
        OracleRng ou(seeds[s]);
        for (int i = 0; i < 8; ++i)
            if (dbits(ru.uniform01()) != dbits(ou.uniform01()) || ru.state != ou.state) ok = false;
    }
    check(ok, "Rng next/uniform01 exact SplitMix64 sequence and state");

    bool fr_ok = true;
    struct FC { uint64_t seed, step; uint32_t seq, pos; };
    for (FC c : {FC{17, 2, 7, 0}, FC{17, 1, 0, 0}, FC{1234567, 0, 0, 0}, FC{0, 0, 0, 0},
                 FC{0xffffffffULL, 0xffffffffffffffffULL, 0xffffffffu, 0xffffffffu}}) {
        Rng a = hmrt::filtered_rng(c.seed, c.step, c.seq, c.pos);
        Rng b = oracle_filtered_rng(c.seed, c.step, c.seq, c.pos);
        if (a.state != b.state || dbits(a.uniform01()) != dbits(b.uniform01())) fr_ok = false;
    }
    if (dbits(hmrt::filtered_rng(17, 2, 7, 0).uniform01()) !=
        dbits(0.9551689167991092))
        fr_ok = false;
    // The old (step << 1) ^ position collision is gone.
    if (dbits(hmrt::filtered_rng(17, 2, 7, 1).uniform01()) ==
        dbits(hmrt::filtered_rng(17, 3, 7, 3).uniform01()))
        fr_ok = false;
    check(fr_ok, "filtered_rng exact seed/step/sequence/position mixing");

    bool gum_ok = true;
    for (uint64_t h : {0ULL, 1ULL, 0x7fffffffffffffffULL, 0x8000000000000000ULL,
                       0xffffffffffffffffULL, 0x123456789abcdef0ULL, 0xfedcba9876543210ULL}) {
        if (fbits(hmrt::gumbel_noise(h)) != fbits(oracle_gumbel(h))) gum_ok = false;
    }
    if (!(hmrt::gumbel_noise(UINT64_MAX) - hmrt::gumbel_noise(0) > 41.f)) gum_ok = false;
    check(gum_ok, "gumbel_noise finite bits and range");
}

static void test_ties_full_vocab() {
    const int nv = kVocab;
    std::vector<float> l(static_cast<size_t>(nv));
    // Full-vocab tie pattern plus realistic peaks.
    for (int i = 0; i < nv; ++i) l[size_t(i)] = -2.f;
    for (int i : {0, 1, 17, 42, 43103, 43104, 43105, 86207, 86208, 129278, 129279})
        l[size_t(i)] = 3.f;
    l[9001] = 4.f;
    bool ok_arg = true;
    for (float t : {0.f, -1.f, -0.f, std::nanf("")}) {
        Rng a(7);
        uint32_t ta = 0;
        uint32_t ga = hmrt::sample_logits(l.data(), nv, t, 0, 1.f, a, &ta);
        uint32_t gb = oracle_sample(l, nv, t, 0, 1.f, 7).token;
        if (ga != gb || a.state != Rng(7).state) ok_arg = false;
    }
    // Explicit tie at the top: lower ID must win greedy and top-k ties.
    std::vector<float> tie(static_cast<size_t>(nv), 0.f);
    tie[500] = tie[70000] = tie[129279] = 1.f;
    Rng ga_rng(1);
    uint32_t gt = 0;
    uint32_t got = hmrt::sample_logits(tie.data(), nv, 0.f, 0, 1.f, ga_rng, &gt);
    if (got != 500 || gt != 500) ok_arg = false;
    for (uint32_t k : {1u, 2u, 3u, 4u, 64u}) {
        Rng r(99);
        uint32_t tok = hmrt::sample_logits(tie.data(), nv, 1.f, k, 1.f, r);
        TokenResult want = oracle_sample(tie, nv, 1.f, k, 1.f, 99);
        if (tok != want.token || r.state != want.state_after) ok_arg = false;
        (void)tok;
    }
    check(ok_arg, "greedy/full-vocab tie rule and top-k ties (0-bit/RNG state)");

    // Top-p exact crossing: equal weights, need exactly 0.5 -> retain one item.
    std::vector<float> flat(static_cast<size_t>(nv), 0.f);
    // All equal: exp weights equal, need = 0.5 * sum; cum crosses at kp=1 if
    // sum/2 <= first weight, otherwise around n/2. Compare against oracle.
    bool ok_tp = true;
    for (auto cfg : {std::tuple<float, uint32_t, float>{1.f, 0u, 0.5f},
                     {1.f, 0u, 0.75f}, {1.f, 5u, 0.5f}, {1.f, 5u, 0.999f},
                     {0.75f, 0u, 0.9f}, {0.75f, 10u, 0.9f}}) {
        float t = std::get<0>(cfg);
        uint32_t k = std::get<1>(cfg);
        float p = std::get<2>(cfg);
        for (uint64_t seed : {1ULL, 17ULL, 1234567ULL}) {
            Rng r(seed);
            uint32_t tok = hmrt::sample_logits(flat.data(), nv, t, k, p, r);
            TokenResult want = oracle_sample(flat, nv, t, k, p, seed);
            if (tok != want.token || r.state != want.state_after) ok_tp = false;
        }
    }
    check(ok_tp, "full-vocab top-p exact crossing vs sorted oracle (token/RNG)");

    // Exact boundary: two equal retained items, top_p*sum == first weight,
    // so cum >= need retains the crossing item (kp=1) and token 0 wins.
    {
        bool exact_boundary = true;
        for (uint64_t seed : {1ULL, 17ULL, 1234567ULL}) {
            Rng r(seed);
            uint32_t tok = hmrt::sample_logits(flat.data(), nv, 1.f, 2, 0.5f, r);
            if (tok != 0) exact_boundary = false;
            std::vector<double> probs;
            hmrt::build_distribution(flat.data(), nv, 1.f, 2, 0.5f, probs);
            if (!same_double(probs[0], 1.0)) exact_boundary = false;
            for (int i = 1; i < nv; ++i)
                if (probs[size_t(i)] != 0.0) exact_boundary = false;
        }
        check(exact_boundary, "top-p cum >= need exact boundary retains crossing item");
    }

    // Peaked full-vocab sample parity vs sorted oracle.
    std::vector<float> peaked(static_cast<size_t>(nv));
    Rng gen(424242);
    for (int i = 0; i < nv; ++i) peaked[size_t(i)] = -25.f + float(gen.uniform01() * 10.0);
    peaked[17] = 14.2f;
    peaked[9001] = 13.8f;
    peaked[42] = 13.8f;
    peaked[55555] = 12.1f;
    peaked[120000] = 11.4f;
    peaked[7] = 3.4f;
    bool ok_pk = true;
    for (auto cfg : {std::tuple<float, uint32_t, float>{0.6f, 0u, 0.95f},
                     {0.6f, 40u, 0.95f}, {0.6f, 5u, 1.0f}, {0.8f, 0u, 1.0f},
                     {1.f, 0u, 1.0f}, {1.f, 0u, 0.5f}, {0.6f, 5u, 0.95f},
                     {0.6f, 40u, 1.0f}}) {
        float t = std::get<0>(cfg);
        uint32_t k = std::get<1>(cfg);
        float p = std::get<2>(cfg);
        for (uint64_t seed : {1ULL, 17ULL, 1234567ULL}) {
            Rng r(seed);
            uint32_t tok = hmrt::sample_logits(peaked.data(), nv, t, k, p, r);
            TokenResult want = oracle_sample(peaked, nv, t, k, p, seed);
            if (tok != want.token || r.state != want.state_after) ok_pk = false;
        }
    }
    check(ok_pk, "full-vocab peaked p/k tokens vs sorted oracle (0-bit)");
}

static void test_underflow_rejection() {
    // Temperature clamp and exp underflow behavior.
    std::vector<float> l = {0.f, -744.f, -745.f, -746.f, -1000.f};
    std::vector<double> p;
    hmrt::build_distribution(l.data(), 5, 1.f, 0, 1.f, p);
    double w0 = std::exp(0.0), w1 = std::exp(-744.0), w2 = std::exp(-745.0),
           w3 = std::exp(-746.0), w4 = std::exp(-1000.0);
    double sum = w0 + w1 + w2 + w3 + w4;
    bool under_ok = true;
    if (w4 != 0.0 || w3 != 0.0) under_ok = false;
    double inv = 1.0 / sum;
    std::vector<double> want = {w0 * inv, w1 * inv, w2 * inv, w3 * inv, w4 * inv};
    for (int i = 0; i < 5; ++i)
        if (!same_double(p[size_t(i)], want[size_t(i)])) {
            under_ok = false;
            std::fprintf(stderr, "underflow dist i=%d got=%s want=%s\n", i,
                         hexd(p[size_t(i)]).c_str(), hexd(want[size_t(i)]).c_str());
        }
    check(under_ok, "underflow exp(-744..-1000) exact zeros and normalization");

    // sample_distribution skips zero probabilities and consumes one draw.
    std::vector<double> dz = {0.0, 0.0, 1.0, 0.0};
    Rng r(9);
    uint32_t tok = hmrt::sample_distribution(dz, r);
    OracleRng orng(9);
    double u = orng.uniform01();
    (void)u;
    check(tok == 2u && r.state == orng.state, "sample_distribution zero entries");

    // Invalid sampling states are deterministic and consume no RNG on greedy.
    Rng g(5);
    uint64_t before = g.state;
    uint32_t tie = 0;
    std::vector<float> tied = {1.f, 1.f, 0.f};
    uint32_t gt = hmrt::sample_logits(tied.data(), 3, -1.f, 0, 1.f, g, &tie);
    check(gt == 0 && tie == 0 && g.state == before, "greedy tie invalid temp no RNG draw");
    Rng n0(6);
    uint64_t n0s = n0.state;
    check(hmrt::sample_logits(tied.data(), 0, 1.f, 0, 1.f, n0) == 0 && n0.state == n0s,
          "n<=0 returns 0 with unchanged RNG");
    std::vector<double> empty;
    hmrt::build_distribution(tied.data(), 0, 1.f, 0, 1.f, empty);
    check(empty.empty(), "build_distribution n=0 empty");
    std::vector<double> allzero = {0.0, 0.0, 0.0};
    Rng zr(3);
    check(hmrt::sample_distribution(allzero, zr) == 0, "sample_distribution all-zero fallback");

    // Spec accept predicate underflow: exact rational accepts, double u*q<p
    // rejects (forward.cpp:1983 uses the double expression).
    const double p_units = std::ldexp(1.0, -1074);       // 2^-1074
    const double q_units = 3.0 * std::ldexp(1.0, -1074); // 3 * 2^-1074
    const uint64_t uf = (uint64_t(1) << 53) / 3;         // exact floor(2^53/3)
    const double u_double = double(uf) * std::ldexp(1.0, -53);
    const bool engine_accept = u_double * q_units < p_units;
    const bool exact_accept = (__uint128_t(uf) * 3u) < (__uint128_t(1) << 53);
    check(engine_accept == exact_accept,
          "spec accept underflow p=2^-1074 q=3*2^-1074 exact=true engine=false");
    info("underflow accept example: p=" + hexd(p_units) + " q=" + hexd(q_units) +
         " u=" + std::to_string(u_double) + " exact=" + (exact_accept ? "1" : "0") +
         " engine=" + (engine_accept ? "1" : "0"));

    // Non-finite/edge logits: deterministic behavior recorded against oracle.
    std::vector<float> ninf = {-INFINITY, -INFINITY, -INFINITY};
    std::vector<double> np;
    hmrt::build_distribution(ninf.data(), 3, 1.f, 2, 1.f, np);
    check(same_double(np[0], 1.0) && np[1] == 0.0 && np[2] == 0.0,
          "all -inf logits deterministic argmax fallback");
    std::vector<float> nanl = {NAN, 1.f, 2.f};
    std::vector<double> nanp;
    hmrt::build_distribution(nanl.data(), 3, 1.f, 0, 1.f, nanp);
    double total_nan = nanp[0] + nanp[1] + nanp[2];
    info("NaN logits build_distribution finite total bits=" + hexd(total_nan));
    check(std::isfinite(total_nan), "NaN logits distribution remains finite");
}

static void test_build_distribution_oracles() {
    const int nv = kVocab;
    std::vector<float> peaked(static_cast<size_t>(nv)), flat(static_cast<size_t>(nv)),
        grad(static_cast<size_t>(nv));
    Rng gen(424242);
    for (int i = 0; i < nv; ++i) {
        peaked[size_t(i)] = -25.f + float(gen.uniform01() * 10.0);
        flat[size_t(i)] = float(gen.uniform01() * 0.05);
        grad[size_t(i)] = float(gen.uniform01() * 10.0);
    }
    peaked[17] = 14.2f;
    peaked[9001] = 13.8f;
    peaked[42] = 13.8f;
    peaked[55555] = 12.1f;
    peaked[120000] = 11.4f;
    peaked[7] = 3.4f;
    // Path invariance: hot path (top_k=5) vs fallback full sort (top_k=6,
    // 6th token has zero weight) for the same support must be bit-identical.
    {
        std::vector<float> s(16, -1000.f);
        float v[5] = {2.f, 1.5f, 1.f, 0.5f, 0.f};
        for (int i = 0; i < 5; ++i) s[size_t(i)] = v[i];
        std::vector<double> a, b;
        hmrt::build_distribution(s.data(), 16, 1.f, 5, 1.f, a);
        hmrt::build_distribution(s.data(), 16, 1.f, 6, 1.f, b);
        bool equal = true;
        for (int i = 0; i < 16; ++i)
            if (!same_double(a[size_t(i)], b[size_t(i)])) {
                equal = false;
                std::fprintf(stderr,
                             "hot/fallback path diff i=%d hot=%s fallback=%s\n", i,
                             hexd(a[size_t(i)]).c_str(), hexd(b[size_t(i)]).c_str());
            }
        check(equal, "build_distribution hot-vs-fallback normalization path invariant (0-bit)");
    }
    // Canonical full-sort oracle with division for filtered and unfiltered.
    for (auto *vec : {&peaked, &flat, &grad}) {
        for (auto cfg : {std::tuple<float, uint32_t, float>{0.6f, 0u, 0.95f},
                         {0.6f, 40u, 0.95f}, {0.6f, 5u, 1.0f}, {0.8f, 0u, 1.0f},
                         {1.f, 0u, 1.0f}, {1.f, 0u, 0.5f}}) {
            float t = std::get<0>(cfg);
            uint32_t k = std::get<1>(cfg);
            float p = std::get<2>(cfg);
            std::vector<double> got, want;
            hmrt::build_distribution(vec->data(), nv, t, k, p, got);
            oracle_distribution(*vec, nv, t, k, p, 'd', want);
            size_t diffs = 0;
            double maxd = 0.0;
            for (int i = 0; i < nv; ++i) {
                if (!same_double(got[size_t(i)], want[size_t(i)])) {
                    ++diffs;
                    maxd = std::max(maxd, std::fabs(got[size_t(i)] - want[size_t(i)]));
                }
            }
            char label[160];
            std::snprintf(label, sizeof(label),
                          "build_distribution canonical sorted oracle vec=%d cfg=(%.2f,%u,%.2f)",
                          int(vec == &peaked ? 0 : vec == &flat ? 1 : 2), t, k, p);
            if (diffs) {
                std::fprintf(stderr, "diffbits=%zu maxdiff=%.3g\n", diffs, maxd);
            }
            check(diffs == 0, label);
        }
    }
    // Also compare against actual engine's normalization choice (multiply for
    // hot/unfiltered fast paths) to isolate sum-order from mul-vs-div.
    for (auto *vec : {&peaked, &flat}) {
        for (auto cfg : {std::tuple<float, uint32_t, float>{0.6f, 40u, 0.95f},
                         {0.6f, 5u, 1.0f}, {1.f, 0u, 1.0f}}) {
            float t = std::get<0>(cfg);
            uint32_t k = std::get<1>(cfg);
            float p = std::get<2>(cfg);
            std::vector<double> got, want;
            hmrt::build_distribution(vec->data(), nv, t, k, p, got);
            oracle_distribution(*vec, nv, t, k, p, 'm', want);
            size_t diffs = 0;
            for (int i = 0; i < nv; ++i)
                if (!same_double(got[size_t(i)], want[size_t(i)])) ++diffs;
            char label[160];
            std::snprintf(label, sizeof(label),
                          "build_distribution reciprocal-normalized sorted oracle vec=%d cfg=(%.2f,%u,%.2f)",
                          int(vec == &peaked ? 0 : 1), t, k, p);
            check(diffs == 0, label);
        }
    }
}

// ---------------------------------------------------------------------------
// Sharded exact sampling oracle. Each rank owns a contiguous 32-aligned
// vocabulary shard, computes local max, local hot candidates (within 18 of
// the local max) and local top-k records, then merges in global score order.
// Sums use the exact global accumulation order of the engine path selected.
// ---------------------------------------------------------------------------
struct ShardRec {
    double k;
    int id;
};
struct Shard {
    uint32_t off = 0, len = 0;
    double maxv = 0.0;
    std::vector<ShardRec> hot;
    std::vector<ShardRec> top;
};
struct ShardResult {
    bool needs_gather = false;
    bool exact_hot = false;
    int keep = 0;
    std::vector<double> probs;
    TokenResult token;
};

static bool rec_cmp(const ShardRec &a, const ShardRec &b) {
    if (a.k != b.k) return a.k > b.k;
    return a.id < b.id;
}

static ShardResult sharded_sample(const std::vector<float> &l, int n, float temp, uint32_t top_k,
                                  float top_p, uint64_t seed, bool want_probs) {
    using namespace hmrt;
    ShardResult res;
    if (n <= 0 || n % 32) {
        res.needs_gather = true;
        return res;
    }
    int sizes[3];
    split32_extents(n, sizes);
    const bool greedy = !(temp > 0.f);
    if (greedy) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (l[size_t(i)] > l[size_t(best)]) best = i;
        res.token.token = uint32_t(best);
        res.token.state_after = Rng(seed).state;
        return res;
    }
    double inv_t = 1.0 / double(std::max(temp, 1e-5f));
    auto key = [&](int i) { return double(l[size_t(i)]) * inv_t; };
    std::vector<Shard> shards(3);
    uint32_t cursor = 0;
    for (int r = 0; r < 3; ++r) {
        auto &s = shards[size_t(r)];
        s.off = cursor;
        s.len = uint32_t(sizes[r]);
        s.maxv = key(int(s.off));
        for (uint32_t j = 1; j < s.len; ++j) {
            double v = key(int(s.off + j));
            if (v > s.maxv) s.maxv = v;
        }
        std::vector<ShardRec> all;
        all.reserve(s.len);
        for (uint32_t j = 0; j < s.len; ++j) {
            double k = key(int(s.off + j));
            all.push_back({k, int(s.off + j)});
            if (k >= s.maxv - 18.0) s.hot.push_back({k, int(s.off + j)});
        }
        if (top_k > 0) {
            std::sort(all.begin(), all.end(), rec_cmp);
            size_t take = std::min<size_t>(top_k, all.size());
            s.top.assign(all.begin(), all.begin() + long(take));
        }
        cursor += s.len;
    }
    if (cursor != uint32_t(n)) {
        res.needs_gather = true;
        return res;
    }
    double gmax = shards[0].maxv;
    for (int r = 1; r < 3; ++r)
        if (shards[size_t(r)].maxv > gmax) gmax = shards[size_t(r)].maxv;
    std::vector<ShardRec> hot;
    for (const auto &s : shards)
        for (const auto &rec : s.hot)
            if (rec.k >= gmax - 18.0) hot.push_back(rec);
    std::vector<ShardRec> hot_sorted = hot;
    std::sort(hot_sorted.begin(), hot_sorted.end(), rec_cmp);
    // Any weight outside the global hot set that is nonzero requires the full
    // summation order (or gather) for keep == n paths.
    bool tail_nonzero = false;
    for (int i = 0; i < n; ++i) {
        double k = key(i);
        if (k >= gmax - 18.0) continue;
        if (std::exp(k - gmax) != 0.0) {
            tail_nonzero = true;
            break;
        }
    }
    const bool use_top_p = top_p > 0.f && top_p < 1.f;
    int keep = n;
    if (top_k > 0 && int(top_k) < keep) keep = int(top_k);
    if (keep < 1) keep = 1;
    auto weight_of = [&](const ShardRec &rec) { return std::exp(rec.k - gmax); };
    auto sum_sorted = [&](const std::vector<ShardRec> &v, int count) {
        double sum = 0.0;
        for (int i = 0; i < count; ++i) sum += weight_of(v[size_t(i)]);
        return sum;
    };
    // Top-k fallback records (also covers k>0 when hot is too small).
    std::vector<ShardRec> tops;
    if (top_k > 0) {
        for (const auto &s : shards) tops.insert(tops.end(), s.top.begin(), s.top.end());
        std::sort(tops.begin(), tops.end(), rec_cmp);
        if (int(tops.size()) > keep) tops.resize(size_t(keep));
    }
    const bool hot_exact = int(hot_sorted.size()) >= keep;
    // Actual sample_logits+build_distribution path selection.
    bool exact_hot = false;
    std::vector<ShardRec> support;
    if (!use_top_p && hot_exact) {
        exact_hot = true;
        support.assign(hot_sorted.begin(), hot_sorted.begin() + keep);
    } else if (use_top_p && !hot_sorted.empty() && (keep == n || hot_exact)) {
        std::vector<ShardRec> base;
        if (keep < n) {
            // keep <= hot size, so the first keep sorted hot are the global top-k.
            if (hot_exact)
                base.assign(hot_sorted.begin(), hot_sorted.begin() + keep);
            else
                base.assign(tops.begin(), tops.end());
            double total_for_p = sum_sorted(base, keep);
            double need = double(top_p) * total_for_p;
            double cum = 0.0;
            int kp = -1;
            for (int i = 0; i < keep; ++i) {
                cum += weight_of(base[size_t(i)]);
                if (cum >= need) {
                    kp = i + 1;
                    break;
                }
            }
            if (kp >= 1 && hot_exact) {
                support.assign(base.begin(), base.begin() + kp);
                exact_hot = true;
            }
        } else {
            // keep == n: engine uses sum_all in token-ID order.
            if (tail_nonzero) {
                res.needs_gather = true;
                return res;
            }
            double sum_all = 0.0;
            std::vector<ShardRec> id_order = hot;
            std::sort(id_order.begin(), id_order.end(),
                      [](const ShardRec &a, const ShardRec &b) { return a.id < b.id; });
            for (const auto &rec : id_order) sum_all += weight_of(rec);
            double need = double(top_p) * sum_all;
            double cum = 0.0;
            int kp = -1;
            for (size_t i = 0; i < hot_sorted.size(); ++i) {
                cum += weight_of(hot_sorted[i]);
                if (cum >= need) {
                    kp = int(i) + 1;
                    break;
                }
            }
            if (kp >= 1) {
                support.assign(hot_sorted.begin(), hot_sorted.begin() + kp);
                exact_hot = true;
            }
        }
    }
    if (!exact_hot) {
        // Full-sort fallback. For keep == n this requires all n sorted weights;
        // if the tail underflows exactly to +0, hot_sorted is sufficient.
        if (keep == n) {
            if (tail_nonzero) {
                res.needs_gather = true;
                return res;
            }
            support = hot_sorted;
            if (int(support.size()) > keep) support.resize(size_t(keep));
        } else {
            support = tops;
        }
        if (use_top_p && !support.empty()) {
            double s = 0.0;
            for (int i = 0; i < keep && i < int(support.size()); ++i)
                s += weight_of(support[size_t(i)]);
            double need = double(top_p) * s, cum = 0.0;
            int kp = keep;
            for (int i = 0; i < keep && i < int(support.size()); ++i) {
                cum += weight_of(support[size_t(i)]);
                if (cum >= need) {
                    kp = i + 1;
                    break;
                }
            }
            if (kp < 1) kp = 1;
            if (int(support.size()) > kp) support.resize(size_t(kp));
        }
    }
    if (keep == n && !use_top_p && !exact_hot) {
        // Unfiltered build_distribution always uses ID-order sum_all.
        if (tail_nonzero) {
            res.needs_gather = true;
            return res;
        }
    }
    if (support.empty()) {
        res.needs_gather = true;
        return res;
    }
    res.exact_hot = exact_hot;
    res.keep = int(support.size());
    if (want_probs) {
        res.probs.assign(size_t(n), 0.0);
        // Match engine branch normalization: fast unfiltered / exact hot use
        // reciprocal multiply; full-sort fallback uses division.
        const bool unfiltered_fast = !use_top_p && keep == n;
        if (unfiltered_fast && tail_nonzero) {
            res.needs_gather = true;
            return res;
        }
        if (unfiltered_fast) {
            double sum_all = 0.0;
            std::vector<ShardRec> id_order = hot;
            std::sort(id_order.begin(), id_order.end(),
                      [](const ShardRec &a, const ShardRec &b) { return a.id < b.id; });
            for (const auto &rec : id_order) sum_all += weight_of(rec);
            if (!(sum_all > 0.0)) {
                res.probs[size_t(id_order.empty() ? 0 : id_order[0].id)] = 1.0;
            } else {
                double inv = 1.0 / sum_all;
                for (const auto &rec : hot)
                    res.probs[size_t(rec.id)] = weight_of(rec) * inv;
            }
        } else if (exact_hot) {
            double s = 0.0;
            for (const auto &rec : support) s += weight_of(rec);
            if (!(s > 0.0)) {
                res.probs[size_t(support[0].id)] = 1.0;
            } else {
                double inv = 1.0 / s;
                for (const auto &rec : support)
                    res.probs[size_t(rec.id)] = weight_of(rec) * inv;
            }
        } else {
            double s = 0.0;
            for (const auto &rec : support) s += weight_of(rec);
            if (!(s > 0.0)) {
                res.probs[size_t(support[0].id)] = 1.0;
            } else {
                for (const auto &rec : support)
                    res.probs[size_t(rec.id)] = weight_of(rec) / s;
            }
        }
    }
    // Token draw (sample_logits exact_hot or full-sort branch both sum in
    // sorted order over the kept support).
    double s = 0.0;
    for (const auto &rec : support) s += weight_of(rec);
    OracleRng rng(seed);
    res.token.state_after = rng.state;
    if (!(s > 0.0)) {
        res.token.token = uint32_t(support[0].id);
        return res;
    }
    double u = rng.uniform01() * s, acc = 0.0;
    res.token.draws = 1;
    res.token.token = uint32_t(support.back().id);
    for (const auto &rec : support) {
        acc += weight_of(rec);
        if (u < acc) {
            res.token.token = uint32_t(rec.id);
            break;
        }
    }
    res.token.state_after = rng.state;
    return res;
}

// Mirror of forward.cpp:1979-2000 speculative accept/reject order and errors.
struct SpecOutcome {
    enum Kind { Error, Accept, Residual } kind = Error;
    uint32_t token = UINT32_MAX;
    uint64_t state_after = 0;
    int draws = 0;
};
static SpecOutcome spec_mirror(const std::vector<double> &p_probs, const std::vector<double> &q,
                               uint32_t d, uint64_t seed) {
    SpecOutcome out;
    Rng vrng(seed);
    out.state_after = vrng.state;
    if (d >= p_probs.size() || q.size() < p_probs.size()) return out;
    double qd = q[d];
    if (!(qd > 0 && qd <= 1)) return out;
    double u = vrng.uniform01();
    ++out.draws;
    out.state_after = vrng.state;
    if (u * qd < p_probs[d]) {
        out.kind = SpecOutcome::Accept;
        out.token = d;
        return out;
    }
    std::vector<double> residual(p_probs.size());
    double z = 0.0;
    for (size_t t = 0; t < p_probs.size(); ++t) {
        double qv = q[t];
        double rv = p_probs[t] > qv ? p_probs[t] - qv : 0.0;
        residual[t] = rv;
        z += rv;
    }
    if (!(z > 0.0) || !std::isfinite(z)) return out; // protocol error, no redraw
    out.token = hmrt::sample_distribution(residual, vrng);
    ++out.draws;
    out.kind = SpecOutcome::Residual;
    out.state_after = vrng.state;
    return out;
}

static void test_spec_rejection() {
    std::vector<double> p;
    std::vector<float> logits = {0.f, 0.f, 0.f, 0.f};
    hmrt::build_distribution(logits.data(), 4, 1.f, 0, 1.f, p);
    std::vector<double> q = p;
    const uint64_t seed = 0x123456789abcdef0ULL;
    // Dominating q (every p_i <= q_i) after a forced rejection has Z=0:
    // protocol error after the acceptance draw, no redraw. Seed 1 has
    // u ~= 0.566 so u*0.5 >= 0.25 rejects.
    std::vector<double> pz = {0.25, 0.25, 0.5}, qz = {0.5, 0.5, 1.0};
    auto same = spec_mirror(pz, qz, 0, 1);
    OracleRng orng(1);
    (void)orng.uniform01();
    check(same.kind == SpecOutcome::Error && same.draws == 1 && same.state_after == orng.state,
          "spec rejection Z=0 is protocol error after acceptance draw");
    // q[d] == 0, q[d] > 1 and NaN: error before consuming RNG.
    for (double bad : {0.0, 1.5, 1.0 / 0.0, std::nan(""), -0.25}) {
        std::vector<double> qb = q;
        qb[1] = bad;
        auto e = spec_mirror(p, qb, 1, seed);
        check(e.kind == SpecOutcome::Error && e.draws == 0 && e.state_after == Rng(seed).state,
              "spec rejection invalid q[d] rejects before RNG draw");
    }
    // p[d] = 0, q[d] > 0: forced rejection; residual mass is p-q on others.
    std::vector<double> p0 = {0.0, 0.5, 0.5};
    std::vector<double> q0 = {0.75, 0.25, 0.0};
    auto r = spec_mirror(p0, q0, 0, seed);
    OracleRng rng2(seed);
    (void)rng2.uniform01();
    double u2 = rng2.uniform01();
    double z = 0.25 + 0.5;
    uint32_t want = u2 * z < 0.25 ? 1u : 2u;
    check(r.kind == SpecOutcome::Residual && r.draws == 2 && r.token == want &&
              r.state_after == rng2.state,
          "spec rejection residual draw order and token");
    // Missing q vector / out-of-range draft are protocol errors before draw.
    auto miss = spec_mirror(p, {}, 0, seed);
    auto oor = spec_mirror(p, q, 4, seed);
    check(miss.kind == SpecOutcome::Error && miss.draws == 0 && oor.kind == SpecOutcome::Error &&
              oor.draws == 0,
          "spec rejection missing q / out-of-range draft fail closed");
}

static void test_sharded_pk() {
    const int nv = kVocab;
    std::vector<float> peaked(static_cast<size_t>(nv)), flat(static_cast<size_t>(nv)),
        tie(static_cast<size_t>(nv), -3.f), zero_tail(static_cast<size_t>(nv), -800.f);
    Rng gen(424242);
    for (int i = 0; i < nv; ++i) {
        peaked[size_t(i)] = -25.f + float(gen.uniform01() * 10.0);
        flat[size_t(i)] = float(gen.uniform01() * 0.05);
    }
    peaked[17] = 14.2f;
    peaked[9001] = 13.8f;
    peaked[42] = 13.8f;
    peaked[55555] = 12.1f;
    peaked[120000] = 11.4f;
    peaked[7] = 3.4f;
    // Ties across the exact shard boundaries (43104 and 86208).
    for (int id : {43103, 43104, 43105, 86207, 86208, 86209, 0, 1, 129279})
        tie[size_t(id)] = 2.f;
    tie[129278] = 1.f;
    for (int id : {17, 9001, 42, 55555, 120000, 7, 43104, 86208})
        zero_tail[size_t(id)] = (id == 17 ? 2.f : 1.f);
    zero_tail[17] = 3.f;
    for (int i = 0; i < nv; ++i)
        if (zero_tail[size_t(i)] == -800.f) zero_tail[size_t(i)] = -800.f;

    bool sharded_ok = true;
    int cases = 0, gathers = 0;
    for (auto *vec : {&peaked, &flat, &tie, &zero_tail}) {
        for (auto cfg : {std::tuple<float, uint32_t, float>{0.6f, 0u, 1.0f},
                         {0.6f, 5u, 1.0f}, {0.6f, 40u, 1.0f}, {0.6f, 0u, 0.95f},
                         {0.6f, 5u, 0.95f}, {0.6f, 40u, 0.95f}, {1.f, 1u, 1.0f},
                         {1.f, 5u, 0.5f}, {0.8f, 40u, 0.9f}}) {
            float t = std::get<0>(cfg);
            uint32_t k = std::get<1>(cfg);
            float p = std::get<2>(cfg);
            for (uint64_t seed : {1ULL, 17ULL, 1234567ULL}) {
                auto sh = sharded_sample(*vec, nv, t, k, p, seed, true);
                if (sh.needs_gather) {
                    ++gathers;
                    // Only peaked k=0 needs the full ID-order sum_all tail.
                    if (!(vec == &peaked && k == 0)) {
                        std::fprintf(stderr, "unexpected gather vec=%d cfg=(%.2f,%u,%.2f) seed=%llu\n",
                                     int(vec == &peaked ? 0 : vec == &flat ? 1 : vec == &tie ? 2 : 3),
                                     t, k, p, (unsigned long long)seed);
                        sharded_ok = false;
                    }
                    continue;
                }
                ++cases;
                Rng r(seed);
                uint32_t tok = 0;
                hmrt::sample_logits(vec->data(), nv, t, k, p, r, &tok);
                // Use untied sample for token state; tie_token is checked below.
                if (tok != sh.token.token || r.state != sh.token.state_after) {
                    std::fprintf(stderr,
                                 "sharded token diff vec=%d cfg=(%.2f,%u,%.2f) seed=%llu "
                                 "got=%u want=%u rng_got=%016llx rng_want=%016llx\n",
                                 int(vec == &peaked ? 0 : vec == &flat ? 1 : vec == &tie ? 2 : 3),
                                 t, k, p, (unsigned long long)seed, tok, sh.token.token,
                                 (unsigned long long)r.state,
                                 (unsigned long long)sh.token.state_after);
                    sharded_ok = false;
                }
                std::vector<double> actual;
                hmrt::build_distribution(vec->data(), nv, t, k, p, actual);
                size_t diffs = 0, first = 0;
                for (int i = 0; i < nv; ++i) {
                    if (!same_double(actual[size_t(i)], sh.probs[size_t(i)])) {
                        if (!diffs) first = size_t(i);
                        ++diffs;
                    }
                }
                if (diffs) {
                    std::fprintf(stderr,
                                 "sharded dist diff vec=%d cfg=(%.2f,%u,%.2f) seed=%llu diffs=%zu "
                                 "first=%zu actual=%s sharded=%s\n",
                                 int(vec == &peaked ? 0 : vec == &flat ? 1 : vec == &tie ? 2 : 3),
                                 t, k, p, (unsigned long long)seed, diffs, first,
                                 hexd(actual[first]).c_str(), hexd(sh.probs[first]).c_str());
                    sharded_ok = false;
                }
            }
        }
    }
    info("sharded cases exact=" + std::to_string(cases) + " needs_gather=" +
         std::to_string(gathers));
    check(sharded_ok, "sharded p/k exact vs actual engine (0-bit probs/token/RNG)");
    // Tied sample_logits must include tie_token behavior and merge lower IDs.
    Rng r(99);
    uint32_t tie_tok = 0;
    uint32_t got = hmrt::sample_logits(tie.data(), nv, 1.f, 4, 1.f, r, &tie_tok);
    auto sh = sharded_sample(tie, nv, 1.f, 4, 1.f, 99, false);
    check(got == sh.token.token && tie_tok == got && r.state == sh.token.state_after,
          "sharded tie merge lower global ID and exact RNG state");
    // Known limitation guard: top_p k=0 with nonzero far tail needs gather.
    auto gp = sharded_sample(peaked, nv, 0.6f, 0, 0.95f, 1, true);
    check(gp.needs_gather, "sharded top_p k=0 nonzero-tail correctly requests gather");
}

int main() {
    test_rng_state();
    test_ties_full_vocab();
    test_underflow_rejection();
    test_build_distribution_oracles();
    test_spec_rejection();
    test_sharded_pk();
    std::printf("SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::puts(g_failures ? "{\"correct\": false}" : "{\"correct\": true}");
    return g_failures ? 1 : 0;
}
