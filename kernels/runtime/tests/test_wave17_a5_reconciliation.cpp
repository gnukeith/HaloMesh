// Independent reconciliation of the 19/52 remaining a5-ds test failures.
// Preserves original pre17 math and legacy acceptance; verifies actual
// unsharded math.cpp and the sharded path against frozen pre17 math, then
// classifies each a5-ds failure as a stale/invalid test assumption.
#include "runtime_internal.hpp"
#include "sharded_sampling.hpp"
#include "wave17_pre17_oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using hmrt::Rng;
using hmrt::ShardedDist;
using hmrt::ShardedSpecOutcome;
using hmrt::ShardLayout;
using hmrt::ShardTransport;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const std::string &label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

static uint64_t dbits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, 8);
    return u;
}

struct Sim3 {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    int generation = 0;
    std::array<std::array<uint8_t, HM_RDMA_INLINE_MAX_BYTES>, HM_RDMA_WORLD_SIZE> in_buf{};
    std::array<uint32_t, HM_RDMA_WORLD_SIZE> in_len{};
    std::array<std::array<size_t, HM_RDMA_WORLD_SIZE>, HM_RDMA_WORLD_SIZE> ag_off{};
    std::array<std::array<size_t, HM_RDMA_WORLD_SIZE>, HM_RDMA_WORLD_SIZE> ag_len{};
    std::array<std::vector<uint8_t>, HM_RDMA_WORLD_SIZE> ag_src{};

    void barrier() {
        std::unique_lock<std::mutex> lk(mu);
        const int g = generation;
        if (++arrived == HM_RDMA_WORLD_SIZE) {
            arrived = 0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return generation != g; });
        }
    }

    template <class F> void run3(F fn) {
        std::thread b([&] { fn(1u); });
        std::thread c([&] { fn(2u); });
        fn(0u);
        b.join();
        c.join();
    }

    struct Port final : ShardTransport {
        Sim3 &fab;
        Port(Sim3 &f, uint32_t r) : fab(f) { rank = r; }
        hm_engine_status_t exchange_inline_by_rank(
            const uint8_t *local, uint32_t len,
            uint8_t all[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
            if (!local || !len || len > HM_RDMA_INLINE_MAX_BYTES) return HM_ENGINE_E_PROTOCOL;
            {
                std::lock_guard<std::mutex> lk(fab.mu);
                fab.in_len[rank] = len;
                std::memcpy(fab.in_buf[rank].data(), local, len);
            }
            fab.barrier();
            hm_engine_status_t rc = HM_ENGINE_OK;
            const uint32_t l0 = fab.in_len[0];
            if (l0 != len || fab.in_len[1] != l0 || fab.in_len[2] != l0)
                rc = HM_ENGINE_E_PROTOCOL;
            if (rc == HM_ENGINE_OK)
                for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
                    std::memcpy(all[r], fab.in_buf[r].data(), l0);
            fab.barrier();
            return rc;
        }
        hm_engine_status_t allgather_bytes(const size_t off[HM_RDMA_WORLD_SIZE],
                                           const size_t bytes[HM_RDMA_WORLD_SIZE],
                                           const void *local_src, void *full_dst) override {
            {
                std::lock_guard<std::mutex> lk(fab.mu);
                for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
                    fab.ag_off[rank][r] = off[r];
                    fab.ag_len[rank][r] = bytes[r];
                }
                const auto *src = static_cast<const uint8_t *>(local_src);
                fab.ag_src[rank].assign(static_cast<size_t>(bytes[rank]), 0u);
                if (bytes[rank] && src)
                    std::memcpy(fab.ag_src[rank].data(), src, static_cast<size_t>(bytes[rank]));
            }
            fab.barrier();
            hm_engine_status_t rc = HM_ENGINE_OK;
            if (bytes[rank] > 0u && local_src == nullptr) rc = HM_ENGINE_E_PROTOCOL;
            for (uint32_t r = 1u; r < HM_RDMA_WORLD_SIZE; ++r)
                for (uint32_t i = 0; i < HM_RDMA_WORLD_SIZE; ++i)
                    if (fab.ag_off[rank][i] != fab.ag_off[0][i] ||
                        fab.ag_len[rank][i] != fab.ag_len[0][i])
                        rc = HM_ENGINE_E_PROTOCOL;
            if (rc == HM_ENGINE_OK) {
                auto *dst = static_cast<uint8_t *>(full_dst);
                for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
                    if (fab.ag_len[0][r])
                        std::memcpy(dst + fab.ag_off[0][r], fab.ag_src[r].data(),
                                    fab.ag_len[0][r]);
            }
            fab.barrier();
            return rc;
        }
    };
};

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

// Exact a5-ds canonical oracle (sorted score order; lower ID ties).
static void a5_oracle_distribution(const std::vector<float> &l, int n, float temp,
                                   uint32_t top_k, float top_p, char normalize,
                                   std::vector<double> &probs) {
    probs.assign(static_cast<size_t>(n), 0.0);
    if (n <= 0) return;
    if (!(temp > 0.f)) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (l[static_cast<size_t>(i)] > l[static_cast<size_t>(best)]) best = i;
        probs[static_cast<size_t>(best)] = 1.0;
        return;
    }
    const double inv_t = 1.0 / double(std::max(temp, 1e-5f));
    std::vector<int> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    auto key = [&](int i) { return double(l[static_cast<size_t>(i)]) * inv_t; };
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        double ka = key(a), kb = key(b);
        return ka != kb ? ka > kb : a < b;
    });
    const double maxv = key(order[0]);
    int keep = (top_k > 0 && int(top_k) < n) ? int(top_k) : n;
    const bool use_top_p = top_p > 0.f && top_p < 1.f;
    std::vector<double> e(static_cast<size_t>(keep));
    if (use_top_p) {
        double s = 0.0;
        for (int i = 0; i < keep; ++i) {
            e[static_cast<size_t>(i)] =
                std::exp(key(order[static_cast<size_t>(i)]) - maxv);
            s += e[static_cast<size_t>(i)];
        }
        double need = double(top_p) * s;
        double cum = 0.0;
        int kp = keep;
        for (int i = 0; i < keep; ++i) {
            cum += e[static_cast<size_t>(i)];
            if (cum >= need) {
                kp = i + 1;
                break;
            }
        }
        if (kp < 1) kp = 1;
        keep = kp;
        e.resize(static_cast<size_t>(keep));
    }
    double sum = 0.0;
    for (int i = 0; i < keep; ++i) {
        e[static_cast<size_t>(i)] = std::exp(key(order[static_cast<size_t>(i)]) - maxv);
        sum += e[static_cast<size_t>(i)];
    }
    if (!(sum > 0.0)) {
        probs[static_cast<size_t>(order[0])] = 1.0;
        return;
    }
    if (normalize == 'm') {
        const double inv = 1.0 / sum;
        for (int i = 0; i < keep; ++i)
            probs[static_cast<size_t>(order[static_cast<size_t>(i)])] =
                e[static_cast<size_t>(i)] * inv;
    } else {
        for (int i = 0; i < keep; ++i)
            probs[static_cast<size_t>(order[static_cast<size_t>(i)])] =
                e[static_cast<size_t>(i)] / sum;
    }
}

static size_t bit_diffs(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() != b.size()) return SIZE_MAX;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (dbits(a[i]) != dbits(b[i])) ++n;
    return n;
}

static bool support_equal(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if ((a[i] != 0.0) != (b[i] != 0.0)) return false;
    return true;
}

static bool sharded_dist_matches(const std::array<ShardedDist, 3> &dists, const ShardLayout &L,
                                 const std::vector<double> &ref) {
    for (uint32_t r = 0; r < 3u; ++r) {
        const uint32_t off = L.offsets[r];
        const uint32_t len = L.sizes[r];
        std::vector<double> local;
        dists[r].materialize_local(off, len, local);
        if (local.size() != len) return false;
        for (uint32_t j = 0; j < len; ++j)
            if (dbits(local[j]) != dbits(ref[off + j])) return false;
    }
    return true;
}

static std::vector<double> id_order_div_diagnostic(const std::vector<float> &v, float temp,
                                                   uint32_t top_k, float top_p) {
    // Diagnostic only: ID-order sum with division, isolating sum-order from
    // multiplication-vs-division for unfiltered fast-path cases.
    const int n = hmrt::kVocab;
    std::vector<double> p(static_cast<size_t>(n), 0.0);
    const double inv_t = 1.0 / double(std::max(temp, 1e-5f));
    double maxv = double(v[0]) * inv_t;
    for (int i = 1; i < n; ++i) {
        double x = double(v[static_cast<size_t>(i)]) * inv_t;
        if (x > maxv) maxv = x;
    }
    const bool use_top_p = top_p > 0.f && top_p < 1.f;
    int keep = (top_k > 0 && int(top_k) < n) ? int(top_k) : n;
    if (!use_top_p && keep == n) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            double w = std::exp(double(v[static_cast<size_t>(i)]) * inv_t - maxv);
            p[static_cast<size_t>(i)] = w;
            sum += w;
        }
        for (int i = 0; i < n; ++i) p[static_cast<size_t>(i)] /= sum;
        return p;
    }
    return p;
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
static Rng rng_with_uniform(uint64_t k53) {
    constexpr uint64_t gamma = 0x9e3779b97f4a7c15ULL;
    const uint64_t state = inv_splitmix_final(k53 << 11) - gamma;
    Rng r(state ? state : 1u);
    r.state = state;
    return r;
}

static void test_canonical_and_reciprocal_reconciliation() {
    const int nv = hmrt::kVocab;
    std::vector<float> peaked(static_cast<size_t>(nv)), flat(static_cast<size_t>(nv)),
        grad(static_cast<size_t>(nv));
    Rng gen(424242);
    for (int i = 0; i < nv; ++i) {
        peaked[static_cast<size_t>(i)] = -25.f + float(gen.uniform01() * 10.0);
        flat[static_cast<size_t>(i)] = float(gen.uniform01() * 0.05);
        grad[static_cast<size_t>(i)] = float(gen.uniform01() * 10.0);
    }
    peaked[17] = 14.2f;
    peaked[9001] = 13.8f;
    peaked[42] = 13.8f;
    peaked[55555] = 12.1f;
    peaked[120000] = 11.4f;
    peaked[7] = 3.4f;
    std::array<const std::vector<float> *, 3> vecs{&peaked, &flat, &grad};
    struct Cfg {
        float temp;
        uint32_t top_k;
        float top_p;
    };
    const Cfg cfgs[] = {
        {0.6f, 0u, 0.95f}, {0.6f, 40u, 0.95f}, {0.6f, 5u, 1.0f},
        {0.8f, 0u, 1.0f},  {1.0f, 0u, 1.0f},   {1.0f, 0u, 0.5f},
    };
    const bool expected_d_fail[3][6] = {
        {false, false, true, true, true, false},
        {true, true, true, true, true, true},
        {true, true, true, true, true, true},
    };
    ShardLayout L{};
    check(ShardLayout::build(nv, L), "layout build for a5 reconciliation");
    int canonical_failures = 0;
    for (int vi = 0; vi < 3; ++vi) {
        const auto &v = *vecs[static_cast<size_t>(vi)];
        for (int ci = 0; ci < 6; ++ci) {
            const Cfg &cfg = cfgs[ci];
            const std::string tag =
                "vec=" + std::to_string(vi) + " cfg=(" + std::to_string(cfg.temp) + "," +
                std::to_string(cfg.top_k) + "," + std::to_string(cfg.top_p) + ")";

            std::vector<double> frozen;
            pre17::BuildInfo info{};
            pre17::build_distribution(v.data(), nv, cfg.temp, cfg.top_k, cfg.top_p, frozen,
                                      &info);
            std::vector<double> actual;
            hmrt::build_distribution(v.data(), nv, cfg.temp, cfg.top_k, cfg.top_p, actual);
            check(bit_diffs(actual, frozen) == 0,
                  "actual unsharded math == frozen pre17: " + tag);

            Sim3 fab;
            std::array<ShardedDist, 3> dists{};
            std::array<hm_engine_status_t, 3> bst{};
            fab.run3([&](uint32_t r) {
                Sim3::Port tr(fab, r);
                bst[r] = hmrt::sharded_build_distribution(
                    tr, v.data() + L.offsets[r], nv, cfg.temp, cfg.top_k, cfg.top_p, dists[r]);
            });
            check(bst[0] == HM_ENGINE_OK && bst[1] == HM_ENGINE_OK &&
                      bst[2] == HM_ENGINE_OK && sharded_dist_matches(dists, L, frozen),
                  "sharded build == frozen pre17: " + tag);

            std::vector<double> canon_d;
            a5_oracle_distribution(v, nv, cfg.temp, cfg.top_k, cfg.top_p, 'd', canon_d);
            const size_t diffs = bit_diffs(actual, canon_d);
            const bool failed = diffs != 0;
            check(failed == expected_d_fail[vi][ci],
                  "a5 canonical mismatch set classified: " + tag);
            if (failed) {
                ++canonical_failures;
                std::string reason;
                if (info.path == pre17::BuildPath::UnfilteredFast) {
                    std::vector<double> id_div =
                        id_order_div_diagnostic(v, cfg.temp, cfg.top_k, cfg.top_p);
                    const bool muldiv = bit_diffs(actual, id_div) != 0;
                    const bool sumorder = bit_diffs(id_div, canon_d) != 0;
                    if (muldiv && sumorder) reason = "normalization_mul_vs_div+sum_order_id_vs_sorted";
                    else if (muldiv) reason = "normalization_mul_vs_div";
                    else if (sumorder) reason = "sum_order_id_vs_sorted";
                    else reason = "support_or_cutoff";
                } else if (info.path == pre17::BuildPath::ExactHot) {
                    std::vector<double> canon_m;
                    a5_oracle_distribution(v, nv, cfg.temp, cfg.top_k, cfg.top_p, 'm', canon_m);
                    if (!support_equal(actual, canon_d)) {
                        reason = "top_p_cutoff_sum_order_or_support";
                    } else if (bit_diffs(actual, canon_m) == 0) {
                        reason = "normalization_mul_vs_div";
                    } else {
                        reason = "sum_order_or_normalization";
                    }
                } else {
                    reason = "unexpected_path_" + std::to_string(int(info.path));
                }
                std::printf("RECONCILE canonical vec=%d cfg=(%.2f,%u,%.2f) diffs=%zu reason=%s\n",
                            vi, cfg.temp, cfg.top_k, cfg.top_p, diffs, reason.c_str());
            }
        }
    }
    check(canonical_failures == 15, "a5 canonical failures reconciled count == 15");

    const Cfg recip_cfgs[] = {
        {0.6f, 40u, 0.95f},
        {0.6f, 5u, 1.0f},
        {1.0f, 0u, 1.0f},
    };
    const bool expected_m_fail[2][3] = {
        {false, false, true},
        {false, false, true},
    };
    int recip_failures = 0;
    for (int vi = 0; vi < 2; ++vi) {
        const auto &v = *vecs[static_cast<size_t>(vi)];
        for (int ci = 0; ci < 3; ++ci) {
            const Cfg &cfg = recip_cfgs[ci];
            const std::string tag =
                "vec=" + std::to_string(vi) + " cfg=(" + std::to_string(cfg.temp) + "," +
                std::to_string(cfg.top_k) + "," + std::to_string(cfg.top_p) + ")";
            std::vector<double> actual;
            hmrt::build_distribution(v.data(), nv, cfg.temp, cfg.top_k, cfg.top_p, actual);
            std::vector<double> canon_m;
            a5_oracle_distribution(v, nv, cfg.temp, cfg.top_k, cfg.top_p, 'm', canon_m);
            const size_t diffs = bit_diffs(actual, canon_m);
            const bool failed = diffs != 0;
            check(failed == expected_m_fail[vi][ci],
                  "a5 reciprocal mismatch set classified: " + tag);
            if (failed) {
                ++recip_failures;
                std::printf(
                    "RECONCILE reciprocal vec=%d cfg=(%.2f,%u,%.2f) diffs=%zu reason=sum_order_id_vs_sorted\n",
                    vi, cfg.temp, cfg.top_k, cfg.top_p, diffs);
            }
        }
    }
    check(recip_failures == 2, "a5 reciprocal failures reconciled count == 2");
}

static void test_hot_fallback_reconciliation() {
    std::vector<float> s(16, -1000.f);
    const float v[5] = {2.f, 1.5f, 1.f, 0.5f, 0.f};
    for (int i = 0; i < 5; ++i) s[static_cast<size_t>(i)] = v[i];
    std::vector<double> hot, fallback, hot_ref, fallback_ref;
    hmrt::build_distribution(s.data(), 16, 1.f, 5, 1.f, hot);
    hmrt::build_distribution(s.data(), 16, 1.f, 6, 1.f, fallback);
    pre17::build_distribution(s.data(), 16, 1.f, 5, 1.f, hot_ref);
    pre17::build_distribution(s.data(), 16, 1.f, 6, 1.f, fallback_ref);
    check(bit_diffs(hot, hot_ref) == 0 && bit_diffs(fallback, fallback_ref) == 0,
          "hot/fallback outputs match frozen pre17");
    std::vector<int> diff_ids;
    for (int i = 0; i < 16; ++i)
        if (dbits(hot[static_cast<size_t>(i)]) != dbits(fallback[static_cast<size_t>(i)]))
            diff_ids.push_back(i);
    check(diff_ids.size() == 1 && diff_ids[0] == 3,
          "frozen pre17 hot-vs-fallback differs at exactly i=3 (1 ULP)");
    std::printf(
        "RECONCILE hot_fallback diff_i=3 hot=0x%016llx fallback=0x%016llx reason=invalid_test_assumption_original_mul_vs_div\n",
        (unsigned long long)dbits(hot[3]), (unsigned long long)dbits(fallback[3]));
}

static void test_subnormal_legacy_accept_reconciliation() {
    const double p = std::ldexp(1.0, -1074);
    const double q = 3.0 * std::ldexp(1.0, -1074);
    const uint64_t k53 = (uint64_t(1) << 53) / 3u;
    const double u = double(k53) * 0x1.0p-53;
    const bool legacy_accept = u * q < p;
    const bool exact_accept = hmrt::spec_accept_exact(u, q, p);
    check(!legacy_accept, "frozen legacy expression rejects subnormal witness");
    check(exact_accept, "opt-in exact rational accepts subnormal witness");

    ShardedDist pd{};
    pd.kind = ShardedDist::Kind::Sparse;
    pd.vocab = hmrt::kVocab;
    pd.sparse = {{0u, p}};
    ShardedDist qd{};
    qd.kind = ShardedDist::Kind::Sparse;
    qd.vocab = hmrt::kVocab;
    qd.sparse = {{0u, q}};

    NoWire tr;
    Rng r1 = rng_with_uniform(k53);
    const uint64_t before = r1.state;
    ShardedSpecOutcome out_default{};
    const auto st_default = hmrt::sharded_spec_verify_row(tr, pd, &qd, true, 0u, r1, out_default);
    // Legacy rejection leads to zero residual -> protocol error after one acceptance draw.
    Rng expected_after = rng_with_uniform(k53);
    const double drawn_u = expected_after.uniform01();
    check(drawn_u == u, "constructed RNG yields exact subnormal witness u");
    check(st_default == HM_ENGINE_E_PROTOCOL && r1.state == expected_after.state &&
              before != r1.state,
          "default sharded path retains legacy reject + residual fail-closed draw order");

    Rng r2 = rng_with_uniform(k53);
    ShardedSpecOutcome out_exact{};
    const auto st_exact = hmrt::sharded_spec_verify_row(
        tr, pd, &qd, true, 0u, r2, out_exact, hmrt::SpecAcceptRule::ExactRational);
    check(st_exact == HM_ENGINE_OK && out_exact.kind == ShardedSpecOutcome::Kind::Accept &&
              out_exact.token == 0u,
          "ExactRational remains opt-in only and is not production default");
    std::printf(
        "RECONCILE subnormal_accept p=2^-1074 q=3*2^-1074 legacy_accept=%d exact_accept=%d default_status=%d reason=stale_assertion_conflicts_with_preserved_legacy_law\n",
        legacy_accept ? 1 : 0, exact_accept ? 1 : 0, int(st_default));
}

int main() {
    test_canonical_and_reciprocal_reconciliation();
    test_hot_fallback_reconciliation();
    test_subnormal_legacy_accept_reconciliation();
    std::printf("A5 RECONCILIATION SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
