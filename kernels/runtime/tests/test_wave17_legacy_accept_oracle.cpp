// Legacy speculative acceptance oracle for the production sharded path.
// Verifies the default call path retains the exact overlay law `u * q < p`
// (IEEE-754 binary64 multiply), including subnormal witnesses, exact ties,
// one-ULP near ties, and normal rounding-boundary cases.
#include "runtime_internal.hpp"
#include "sharded_sampling.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using hmrt::Rng;
using hmrt::ShardedDist;
using hmrt::ShardedSpecOutcome;
using hmrt::ShardLayout;
using hmrt::ShardTransport;
using hmrt::SpecAcceptRule;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const std::string &label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

static uint64_t bits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

static uint64_t inv_xor_right(uint64_t y, unsigned s) {
    uint64_t x = y;
    for (unsigned sh = s; sh < 64u; sh <<= 1) x ^= x >> sh;
    return x;
}

static uint64_t modinv_odd(uint64_t a) {
    uint64_t x = 1;
    for (int i = 0; i < 7; ++i) x *= 2u - a * x;
    return x;
}

static uint64_t inv_splitmix_final(uint64_t out) {
    constexpr uint64_t c1 = 0xbf58476d1ce4e5b9ULL;
    constexpr uint64_t c2 = 0x94d049bb133111ebULL;
    uint64_t z = inv_xor_right(out, 31u);
    z *= modinv_odd(c2);
    z = inv_xor_right(z, 27u);
    z *= modinv_odd(c1);
    z = inv_xor_right(z, 30u);
    return z;
}

// Build an Rng whose first uniform01() is exactly double(k53) * 2^-53.
static Rng rng_with_uniform(uint64_t k53) {
    constexpr uint64_t gamma = 0x9e3779b97f4a7c15ULL;
    const uint64_t state = inv_splitmix_final(k53 << 11) - gamma;
    Rng r(state ? state : 1u);
    r.state = state;
    return r;
}

static ShardedDist sparse_dist(std::vector<ShardedDist::Entry> entries) {
    ShardedDist d{};
    d.kind = ShardedDist::Kind::Sparse;
    d.vocab = hmrt::kVocab;
    d.shard_off = 0u;
    d.shard_len = 0u;
    d.sparse = std::move(entries);
    return d;
}

struct NoWire final : ShardTransport {
    int calls = 0;
    explicit NoWire(uint32_t r = 0u) { rank = r; }
    hm_engine_status_t exchange_inline_by_rank(
        const uint8_t *, uint32_t,
        uint8_t[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
        ++calls;
        return HM_ENGINE_E_PROTOCOL;
    }
    hm_engine_status_t allgather_bytes(const size_t[HM_RDMA_WORLD_SIZE],
                                       const size_t[HM_RDMA_WORLD_SIZE], const void *,
                                       void *) override {
        ++calls;
        return HM_ENGINE_E_PROTOCOL;
    }
};

static ShardedSpecOutcome legacy_reference(const ShardedDist &p, const ShardedDist &q,
                                           uint32_t draft, uint64_t k53, uint64_t &state_out) {
    ShardedSpecOutcome out{};
    Rng ref = rng_with_uniform(k53);
    const double pd = p.prob_at_local(draft);
    const double qd = q.prob_at_local(draft);
    if (!(qd > 0.0 && qd <= 1.0)) return out;
    const double u = ref.uniform01();
    if (u * qd < pd) {
        out.kind = ShardedSpecOutcome::Kind::Accept;
        out.token = draft;
        state_out = ref.state;
        return out;
    }
    std::vector<double> residual(hmrt::kVocab, 0.0);
    for (const auto &e : p.sparse) residual[e.id] = e.prob;
    for (const auto &e : q.sparse)
        if (e.prob > 0.0)
            residual[e.id] = residual[e.id] > e.prob ? residual[e.id] - e.prob : 0.0;
    double z = 0.0;
    for (double v : residual) z += v;
    if (!(z > 0.0) || !std::isfinite(z)) {
        state_out = ref.state;
        return out;
    }
    out.kind = ShardedSpecOutcome::Kind::Residual;
    out.token = hmrt::sample_distribution(residual, ref);
    state_out = ref.state;
    return out;
}

static void check_case(const char *name, const ShardedDist &p, const ShardedDist &q,
                       uint32_t draft, uint64_t k53) {
    NoWire tr;
    Rng r1 = rng_with_uniform(k53);
    Rng r2 = rng_with_uniform(k53);
    Rng r3 = rng_with_uniform(k53);
    ShardedSpecOutcome got{};
    ShardedSpecOutcome legacy{};
    ShardedSpecOutcome exact{};
    const auto st_default = hmrt::sharded_spec_verify_row(tr, p, &q, true, draft, r1, got);
    const auto st_legacy = hmrt::sharded_spec_verify_row(tr, p, &q, true, draft, r2, legacy,
                                                         SpecAcceptRule::LegacyDouble);
    const auto st_exact = hmrt::sharded_spec_verify_row(tr, p, &q, true, draft, r3, exact,
                                                        SpecAcceptRule::ExactRational);
    uint64_t ref_state = 0;
    const auto ref = legacy_reference(p, q, draft, k53, ref_state);
    const hm_engine_status_t want_st =
        ref.kind == ShardedSpecOutcome::Kind::Error ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK;
    const bool ok = st_default == want_st && st_legacy == want_st &&
                    got.kind == ref.kind && got.token == ref.token && r1.state == ref_state &&
                    legacy.kind == ref.kind && legacy.token == ref.token &&
                    r2.state == ref_state && tr.calls == 0 && st_exact == HM_ENGINE_OK;
    check(ok, std::string("default legacy acceptance boundary: ") + name);
}

static void test_rng_inverse() {
    bool ok = true;
    for (uint64_t k : {uint64_t(0), uint64_t(1), (uint64_t(1) << 53) / 3u,
                       uint64_t(0x123456789abcdULL), (uint64_t(1) << 53) - 1u}) {
        Rng r = rng_with_uniform(k);
        const double want = double(k) * 0x1.0p-53;
        if (bits(r.uniform01()) != bits(want)) ok = false;
    }
    check(ok, "splitmix64 inverse constructs exact uniform01 grid values");
}

static void test_acceptance_boundaries() {
    test_rng_inverse();
    const double sub_p = std::ldexp(1.0, -1074);       // 2^-1074
    const double sub_q = 3.0 * std::ldexp(1.0, -1074); // 3 * 2^-1074
    const uint64_t sub_k = (uint64_t(1) << 53) / 3u;
    {
        const ShardedDist p = sparse_dist({{0u, sub_p}, {1u, 0.25}});
        const ShardedDist q = sparse_dist({{0u, sub_q}});
        check_case("subnormal p=2^-1074 q=3*2^-1074 u=floor(2^53/3)/2^53", p, q, 0u, sub_k);
        check_case("subnormal next grid point", p, q, 0u, sub_k + 1u);
        // Explicit exact predicate is intentionally different on this witness.
        NoWire tr;
        Rng r = rng_with_uniform(sub_k);
        ShardedSpecOutcome exact{};
        const auto st = hmrt::sharded_spec_verify_row(tr, p, &q, true, 0u, r, exact,
                                                      SpecAcceptRule::ExactRational);
        check(st == HM_ENGINE_OK && exact.kind == ShardedSpecOutcome::Kind::Accept,
              "explicit ExactRational still available for diagnostic oracle");
    }

    const uint64_t tie_k = 0x123456789abcdULL;
    const double tie_u = double(tie_k) * 0x1.0p-53;
    {
        const ShardedDist p_tie = sparse_dist({{0u, tie_u}, {1u, 0.25}});
        const ShardedDist q_one = sparse_dist({{0u, 1.0}});
        check_case("exact product tie q=1 p=u", p_tie, q_one, 0u, tie_k);

        const double above = std::nextafter(tie_u, std::numeric_limits<double>::infinity());
        const double below = std::nextafter(tie_u, 0.0);
        check_case("one ULP above tie", sparse_dist({{0u, above}, {1u, 0.25}}), q_one, 0u, tie_k);
        check_case("one ULP below tie", sparse_dist({{0u, below}, {1u, 0.25}}), q_one, 0u, tie_k);

        // Exact representable product with q=0.5.
        const uint64_t half_k = uint64_t(0x123456789abcdULL) & ~uint64_t(1);
        const double u_half = double(half_k) * 0x1.0p-53;
        const double prod_half = u_half * 0.5;
        check_case("exact tie with q=0.5",
                   sparse_dist({{0u, prod_half}, {1u, 0.25}}),
                   sparse_dist({{0u, 0.5}}), 0u, half_k);
    }

    // Normal rounding-boundary witness: rounded product is above the exact
    // rational product, so legacy `u*q < p` rejects while exact accepts.
    {
        const uint64_t k = 1954685888851216ULL;
        const double u = double(k) * 0x1.0p-53;
        const double qd = 0.13278819976196854;
        const double pd = u * qd;
        const ShardedDist p = sparse_dist({{0u, pd}, {1u, 0.25}});
        const ShardedDist q = sparse_dist({{0u, qd}});
        check(!(u * qd < pd), "normal rounding witness legacy expression rejects");
        check(hmrt::spec_accept_exact(u, qd, pd), "normal rounding witness exact accepts");
        check_case("normal rounding boundary", p, q, 0u, k);
        NoWire tr;
        Rng r = rng_with_uniform(k);
        ShardedSpecOutcome exact{};
        const auto st = hmrt::sharded_spec_verify_row(tr, p, &q, true, 0u, r, exact,
                                                      SpecAcceptRule::ExactRational);
        check(st == HM_ENGINE_OK && exact.kind == ShardedSpecOutcome::Kind::Accept,
              "exact rational differs from legacy at normal rounding boundary");
    }

    // Invalid qd fails closed before consuming RNG, matching legacy validation.
    for (double bad : {0.0, -1.0, 1.0000000000000002, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        const ShardedDist p = sparse_dist({{0u, 0.5}, {1u, 0.25}});
        const ShardedDist q = sparse_dist({{0u, bad}});
        NoWire tr;
        Rng r(77u);
        const uint64_t before = r.state;
        ShardedSpecOutcome out{};
        const auto st = hmrt::sharded_spec_verify_row(tr, p, &q, true, 0u, r, out);
        check(st == HM_ENGINE_E_PROTOCOL && r.state == before && tr.calls == 0,
              "invalid q[d] fails closed before RNG draw");
    }
}

int main() {
    test_acceptance_boundaries();
    std::printf("LEGACY ACCEPT ORACLE SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
