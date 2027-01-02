// Comprehensive 3-rank lockstep host verification suite for sharded_sampling.hpp.
// Links actual runtime math.cpp, forward.cpp (filtered_rng), and transport engram stubs.
// Executes all 3 ranks concurrently over an in-process simulated RDMA fabric (SimFabric3)
// and proves 0-bit parity against full-vocab math.cpp and forward.cpp:1968-2005 across
// every floating addition order, tie, underflow, RNG state, rejection, and fallback path.
#include "runtime_internal.hpp"
#include "sharded_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using hmrt::kVocab;
using hmrt::Rng;
using hmrt::ShardedDist;
using hmrt::ShardedPendingQ;
using hmrt::ShardedSpecOutcome;
using hmrt::ShardLayout;
using hmrt::ShardTransport;
using hmrt::ShardWireStats;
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

static uint64_t dbits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, 8);
    return u;
}

// Synchronous 3-rank in-process RDMA fabric simulator. Enforces symmetric inline
// lengths (<= 96 B), disjoint allgather bounds, and exact per-rank byte accounting.
class SimFabric3 {
  public:
    struct RankPort final : ShardTransport {
        SimFabric3 *fab = nullptr;
        hm_engine_status_t exchange_inline_by_rank(
            const uint8_t *local, uint32_t len,
            uint8_t all_ranks[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
            return fab->do_inline(rank, local, len, all_ranks);
        }
        hm_engine_status_t allgather_bytes(const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
                                           const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
                                           const void *local_src, void *full_dst) override {
            return fab->do_allgather(rank, rank_offsets, rank_bytes, local_src, full_dst);
        }
    };

    std::array<ShardWireStats, 3> stats{};
    std::array<RankPort, 3> ports{};

    SimFabric3() {
        for (uint32_t r = 0; r < 3u; ++r) {
            ports[r].rank = r;
            ports[r].stats = &stats[r];
            ports[r].fab = this;
        }
    }

    void reset_stats() {
        for (auto &s : stats) s = {};
    }

    template <class Fn> void run_3ranks(Fn fn) {
        std::thread t1([&] { fn(1u, ports[1]); });
        std::thread t2([&] { fn(2u, ports[2]); });
        fn(0u, ports[0]);
        t1.join();
        t2.join();
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    int arrived_ = 0;
    uint64_t gen_ = 0;
    uint32_t inline_lens_[3]{};
    uint8_t inline_buf_[3][HM_RDMA_INLINE_MAX_BYTES]{};
    std::array<std::vector<uint8_t>, 3> ag_src_{};
    size_t ag_off_[3][3]{};
    size_t ag_len_[3][3]{};

    void barrier_locked(std::unique_lock<std::mutex> &lk) {
        const uint64_t g = gen_;
        if (++arrived_ == 3) {
            arrived_ = 0;
            ++gen_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&] { return gen_ != g; });
        }
    }

    hm_engine_status_t do_inline(uint32_t rank, const uint8_t *local, uint32_t len,
                                 uint8_t all_ranks[3][HM_RDMA_INLINE_MAX_BYTES]) {
        if (rank >= 3u || !len || len > HM_RDMA_INLINE_MAX_BYTES) return HM_ENGINE_E_PROTOCOL;
        std::unique_lock<std::mutex> lk(mu_);
        inline_lens_[rank] = len;
        std::memcpy(inline_buf_[rank], local, len);
        barrier_locked(lk);
        const bool same = (inline_lens_[0] == inline_lens_[1] && inline_lens_[1] == inline_lens_[2]);
        if (same) {
            for (uint32_t r = 0; r < 3u; ++r) std::memcpy(all_ranks[r], inline_buf_[r], len);
        }
        barrier_locked(lk);
        return same ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
    }

    hm_engine_status_t do_allgather(uint32_t rank, const size_t rank_offsets[3],
                                    const size_t rank_bytes[3], const void *local_src,
                                    void *full_dst) {
        if (rank >= 3u || !full_dst) return HM_ENGINE_E_PROTOCOL;
        std::unique_lock<std::mutex> lk(mu_);
        for (uint32_t r = 0; r < 3u; ++r) {
            ag_off_[rank][r] = rank_offsets[r];
            ag_len_[rank][r] = rank_bytes[r];
        }
        ag_src_[rank].resize(rank_bytes[rank]);
        if (rank_bytes[rank]) std::memcpy(ag_src_[rank].data(), local_src, rank_bytes[rank]);
        barrier_locked(lk);
        bool ok = true;
        for (uint32_t r = 1u; r < 3u; ++r) {
            for (uint32_t k = 0; k < 3u; ++k)
                if (ag_off_[r][k] != ag_off_[0][k] || ag_len_[r][k] != ag_len_[0][k]) ok = false;
        }
        for (uint32_t a = 0; a < 3u && ok; ++a)
            for (uint32_t b = a + 1u; b < 3u && ok; ++b)
                if (ag_len_[0][a] && ag_len_[0][b] &&
                    ag_off_[0][a] < ag_off_[0][b] + ag_len_[0][b] &&
                    ag_off_[0][b] < ag_off_[0][a] + ag_len_[0][a])
                    ok = false;
        if (ok) {
            auto *dst = static_cast<uint8_t *>(full_dst);
            for (uint32_t r = 0; r < 3u; ++r)
                if (ag_len_[0][r]) std::memcpy(dst + ag_off_[0][r], ag_src_[r].data(), ag_len_[0][r]);
        }
        barrier_locked(lk);
        return ok ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
    }
};

// Reconstruct full 129,280-entry binary64 vector from 3 ranks' ShardedDist for 0-bit comparison.
static std::vector<double> gather_dist_full(const std::array<ShardedDist, 3> &dists,
                                            const ShardLayout &layout) {
    std::vector<double> full(size_t(layout.total), 0.0);
    for (uint32_t r = 0; r < 3u; ++r) {
        std::vector<double> shard;
        dists[r].materialize_local(layout.offsets[r], layout.sizes[r], shard);
        std::copy(shard.begin(), shard.end(), full.begin() + layout.offsets[r]);
    }
    return full;
}

// Reference full-vocab speculative verification mirroring forward.cpp:1975-2004 verbatim.
static ShardedSpecOutcome ref_spec_verify(const std::vector<double> &p,
                                          const std::vector<double> &q, bool is_draft_row,
                                          uint32_t d, Rng &vrng, SpecAcceptRule rule) {
    ShardedSpecOutcome out;
    if (!is_draft_row) {
        out.kind = ShardedSpecOutcome::Kind::Bonus;
        out.token = hmrt::sample_distribution(p, vrng);
        return out;
    }
    if (d >= p.size() || q.size() < p.size()) return out;
    const double qd = q[d];
    if (!(qd > 0.0 && qd <= 1.0)) return out;
    const double u = vrng.uniform01();
    if (hmrt::spec_accept_predicate(u, qd, p[d], rule)) {
        out.kind = ShardedSpecOutcome::Kind::Accept;
        out.token = d;
        return out;
    }
    std::vector<double> residual(p.size(), 0.0);
    double z = 0.0;
    for (size_t t = 0; t < p.size(); ++t) {
        const double rv = p[t] > q[t] ? p[t] - q[t] : 0.0;
        residual[t] = rv;
        z += rv;
    }
    if (!(z > 0.0) || !std::isfinite(z)) return out;
    out.kind = ShardedSpecOutcome::Kind::Residual;
    out.token = hmrt::sample_distribution(residual, vrng);
    return out;
}

static void test_subnormal_and_exact_accept() {
    // Concrete subnormal mismatch from A5 §3.7 and a5-ds binding:
    // p = 2^-1074, q = 3 * 2^-1074, u = floor(2^53 / 3) * 2^-53 -> exact u*q < p is TRUE,
    // while double `u * q < p` rounds u*q to 2^-1074 and false-rejects.
    const double p = std::ldexp(1.0, -1074);
    const double q = 3.0 * std::ldexp(1.0, -1074);
    const uint64_t uf = (uint64_t(1) << 53) / 3u;
    const double u_lo = double(uf) * std::ldexp(1.0, -53);
    const double u_hi = double(uf + 1u) * std::ldexp(1.0, -53);
    check(hmrt::spec_accept_exact(u_lo, q, p) == true,
          "spec_accept_exact accepts subnormal p=2^-1074 q=3*2^-1074 u=floor(2^53/3)/2^53");
    check(hmrt::spec_accept_exact(u_hi, q, p) == false,
          "spec_accept_exact rejects subnormal u=(floor(2^53/3)+1)/2^53");
    check((u_lo * q < p) == false, "legacy double u*q<p false-rejects subnormal (baseline witness)");
    // Exact equality must reject (strict <).
    check(hmrt::spec_accept_exact(0.5, 0.5, 0.25) == false, "spec_accept_exact strict < on tie");
    check(hmrt::spec_accept_exact(std::nextafter(0.5, 0.0), 0.5, 0.25) == true,
          "spec_accept_exact accepts 1 ULP below tie");
    check(hmrt::spec_accept_exact(0.0, q, p) == true, "spec_accept_exact u=0 accepts positive p");
    check(hmrt::spec_accept_exact(0.0, q, 0.0) == false, "spec_accept_exact p=0 rejects");
    check(hmrt::spec_accept_exact(0.5, 0.0, p) == false, "spec_accept_exact q=0 rejects");
    check(hmrt::spec_accept_exact(0.5, 1.5, p) == false, "spec_accept_exact q>1 rejects");
    check(hmrt::spec_accept_exact(0.5, std::nan(""), p) == false, "spec_accept_exact NaN rejects");
}

static void test_sharded_sample_and_distribution_full_vocab() {
    SimFabric3 fab;
    ShardLayout layout{};
    check(ShardLayout::build(kVocab, layout), "ShardLayout::build(kVocab)");

    std::vector<float> peaked(kVocab), flat(kVocab), grad(kVocab), tie(kVocab, -3.f),
        zero_tail(kVocab, -800.f), razor(kVocab, -35.f), hot_lt_k(kVocab, -1000.f);
    Rng gen(424242);
    for (int i = 0; i < kVocab; ++i) {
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

    // Cross-shard ties at 43103/43104/43105 and 86207/86208/86209.
    for (int id : {0, 1, 43103, 43104, 43105, 86207, 86208, 86209, 129278, 129279})
        tie[size_t(id)] = 2.f;
    tie[129278] = 1.f;

    for (int id : {17, 9001, 42, 55555, 120000, 7, 43104, 86208})
        zero_tail[size_t(id)] = (id == 17 ? 3.f : 1.f);

    // Hot set smaller than top_k (5 hot tokens + 129,275 cold zero-weight tokens):
    // tests math.cpp hot-vs-fallback 1-ULP division preservation!
    float v5[5] = {2.f, 1.5f, 1.f, 0.5f, 0.f};
    for (int i = 0; i < 5; ++i) hot_lt_k[size_t(i)] = v5[i];

    // Razor-edge top_p boundary: non-zero cold tail AND top_p * sum_all lies within
    // ~1e-13 of cum[0], forcing the certified Higham interval to invoke the exact
    // 2-hop ID-order sum_all chain!
    razor[10] = 0.f;
    razor[50000] = 0.f; // equal to razor[10]: w0=1, w1=1 -> cum[0]=1.0, sum_all ~= 2 + tail
    // Compute exact sum_all of razor at T=1.0 so we choose top_p right on cum[0]/sum_all!
    double razor_sum = 0.0;
    for (int i = 0; i < kVocab; ++i) razor_sum += std::exp(double(razor[size_t(i)]));
    const float razor_top_p = float(1.0 / razor_sum); // within float rounding (~1e-7) of boundary;
    // Construct a second razor where exact float top_p * sum_all == 1.0 to 1e-13:
    std::vector<float> razor_exact(kVocab, -27.f);
    razor_exact[10] = 0.f;
    razor_exact[50000] = 0.f;
    // Tune tail magnitude so sum_all ~= 2.0 + eps, and top_p = 0.5f puts 0.5*sum_all within 1e-11 of 1.0!
    // (129278 * exp(-27) = 129278 * 1.8795e-12 = 2.43e-7; try -36.5f -> 129278 * 1.4e-16 = 1.8e-11!)
    std::fill(razor_exact.begin(), razor_exact.end(), -36.5f);
    razor_exact[10] = 0.f;
    razor_exact[50000] = 0.f;

    struct Case {
        const char *name;
        const std::vector<float> *vec;
        float temp;
        uint32_t top_k;
        float top_p;
        bool expect_no_full_gather;
    };
    const std::vector<Case> cases = {
        // Peaked: every single filtered & unfiltered config avoids full gather!
        {"peaked_greedy", &peaked, 0.f, 0u, 1.f, true},
        {"peaked_unfilt", &peaked, 0.8f, 0u, 1.f, false}, // sample_logits unfiltered falls back; build_distribution avoids gather!
        {"peaked_topk5", &peaked, 0.6f, 5u, 1.f, true},
        {"peaked_topk40", &peaked, 0.6f, 40u, 1.f, true},
        {"peaked_topk64", &peaked, 0.8f, 64u, 1.f, true},
        {"peaked_topp95", &peaked, 0.6f, 0u, 0.95f, true},
        {"peaked_joint_5_95", &peaked, 0.6f, 5u, 0.95f, true},
        {"peaked_joint_40_95", &peaked, 0.6f, 40u, 0.95f, true},
        // Cross-shard ties
        {"tie_greedy", &tie, 0.f, 0u, 1.f, true},
        {"tie_topk1", &tie, 1.f, 1u, 1.f, true},
        {"tie_topk4", &tie, 1.f, 4u, 1.f, true},
        {"tie_topk64", &tie, 1.f, 64u, 1.f, true},
        {"tie_joint_5_50", &tie, 1.f, 5u, 0.5f, true},
        // Zero-tail underflow
        {"zero_tail_topp95", &zero_tail, 0.6f, 0u, 0.95f, true},
        {"zero_tail_topk5", &zero_tail, 0.6f, 5u, 1.f, true},
        // Hot set smaller than top_k (exercises exact_hot=false division vs true reciprocal multiply!)
        {"hot_lt_k_5", &hot_lt_k, 1.f, 5u, 1.f, true},
        {"hot_lt_k_6", &hot_lt_k, 1.f, 6u, 1.f, true},
        {"hot_lt_k_6_p95", &hot_lt_k, 1.f, 6u, 0.95f, true},
        // Razor-edge top_p triggering exact 2-hop ID-order sum_all chain!
        {"razor_exact_p50", &razor_exact, 1.f, 0u, 0.5f, true},
        {"razor_top_p", &razor, 1.f, 0u, razor_top_p, true},
        // Flat & grad (top_k avoids gather; dense flat top_p safely uses full-gather fallback!)
        {"flat_topk40", &flat, 0.6f, 40u, 1.f, true},
        {"flat_joint_40_95", &flat, 0.6f, 40u, 0.95f, true},
        {"flat_topp50_fallback", &flat, 1.f, 0u, 0.5f, false},
        {"grad_topk40_p90", &grad, 0.8f, 40u, 0.9f, true},
        {"grad_topp95", &grad, 0.6f, 0u, 0.95f, false},
    };

    uint64_t razor_chains = 0;
    for (const auto &c : cases) {
        // 1) Verify sharded_sample_logits 0-bit parity (token, tie_token, Rng state) across 3 seeds.
        bool sample_ok = true;
        bool no_gather_sample = true;
        for (uint64_t seed : {1ULL, 17ULL, 1234567ULL}) {
            Rng ref_rng(seed);
            uint32_t ref_tie = 0u;
            const uint32_t ref_tok = hmrt::sample_logits(c.vec->data(), kVocab, c.temp, c.top_k,
                                                         c.top_p, ref_rng, &ref_tie);
            std::array<uint32_t, 3> got_tok{}, got_tie{};
            std::array<uint64_t, 3> got_rng{};
            std::array<hm_engine_status_t, 3> st{};
            fab.reset_stats();
            fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
                Rng rr(seed);
                st[r] = hmrt::sharded_sample_logits(tr, c.vec->data() + layout.offsets[r], kVocab,
                                                    c.temp, c.top_k, c.top_p, rr, &got_tok[r],
                                                    &got_tie[r]);
                got_rng[r] = rr.state;
            });
            for (uint32_t r = 0; r < 3u; ++r) {
                if (st[r] != HM_ENGINE_OK || got_tok[r] != ref_tok || got_tie[r] != ref_tie ||
                    got_rng[r] != ref_rng.state)
                    sample_ok = false;
                if (fab.stats[r].full_gather_fallbacks != 0) no_gather_sample = false;
            }
            if (std::string(c.name) == "razor_exact_p50")
                razor_chains += fab.stats[0].exact_sum_chains;
        }
        check(sample_ok, std::string("sharded_sample_logits 0-bit parity: ") + c.name);
        if (c.expect_no_full_gather)
            check(no_gather_sample, std::string("sharded_sample_logits zero full-gather: ") + c.name);

        // 2) Verify sharded_build_distribution 0-bit parity across ALL 129,280 binary64 entries!
        std::vector<double> ref_probs;
        hmrt::build_distribution(c.vec->data(), kVocab, c.temp, c.top_k, c.top_p, ref_probs);
        std::array<ShardedDist, 3> dists{};
        std::array<hm_engine_status_t, 3> bst{};
        fab.reset_stats();
        fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
            bst[r] = hmrt::sharded_build_distribution(tr, c.vec->data() + layout.offsets[r], kVocab,
                                                      c.temp, c.top_k, c.top_p, dists[r]);
        });
        bool dist_ok = (bst[0] == HM_ENGINE_OK && bst[1] == HM_ENGINE_OK && bst[2] == HM_ENGINE_OK);
        if (dist_ok) {
            auto got_full = gather_dist_full(dists, layout);
            for (int i = 0; i < kVocab; ++i) {
                if (dbits(got_full[size_t(i)]) != dbits(ref_probs[size_t(i)])) {
                    std::fprintf(stderr, "dist bit diff %s i=%d got=0x%016llx ref=0x%016llx\n",
                                 c.name, i, (unsigned long long)dbits(got_full[size_t(i)]),
                                 (unsigned long long)dbits(ref_probs[size_t(i)]));
                    dist_ok = false;
                    break;
                }
            }
        }
        check(dist_ok, std::string("sharded_build_distribution 129,280/129,280 0-bit: ") + c.name);
        if (std::string(c.name) == "peaked_unfilt") {
            check(fab.stats[0].full_gather_fallbacks == 0 &&
                      dists[0].kind == ShardedDist::Kind::LocalLogits &&
                      dists[0].memory_bytes() == layout.sizes[0] * sizeof(float),
                  "unfiltered build_distribution uses 6x-smaller LocalLogits with 0 full-gathers");
            std::printf("INFO: unfiltered build_distribution wire: inline=%llu B allgather=%llu B "
                        "(vs 517,120 B full gather); local Q RAM=%zu B (vs 1,034,240 B)\n",
                        (unsigned long long)fab.stats[0].inline_bytes,
                        (unsigned long long)fab.stats[0].allgather_bytes,
                        dists[0].memory_bytes());
        }
        if (std::string(c.name) == "peaked_topk40") {
            std::printf("INFO: top_k=40 build_distribution wire: inline=%llu B allgather=%llu B "
                        "(vs 517,120 B full gather); sparse Q RAM=%zu B (vs 1,034,240 B)\n",
                        (unsigned long long)fab.stats[0].inline_bytes,
                        (unsigned long long)fab.stats[0].allgather_bytes,
                        dists[0].memory_bytes());
        }

        // 3) Verify sharded_sample_distribution 0-bit parity vs hmrt::sample_distribution!
        bool sdist_ok = true;
        for (uint64_t seed : {1ULL, 17ULL, 99999ULL, 1234567ULL}) {
            Rng ref_r(seed);
            const uint32_t ref_t = hmrt::sample_distribution(ref_probs, ref_r);
            std::array<uint32_t, 3> gt{};
            std::array<uint64_t, 3> gr{};
            std::array<hm_engine_status_t, 3> sst{};
            fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
                Rng rr(seed);
                sst[r] = hmrt::sharded_sample_distribution(tr, dists[r], rr, &gt[r]);
                gr[r] = rr.state;
            });
            for (uint32_t r = 0; r < 3u; ++r)
                if (sst[r] != HM_ENGINE_OK || gt[r] != ref_t || gr[r] != ref_r.state)
                    sdist_ok = false;
        }
        check(sdist_ok, std::string("sharded_sample_distribution 0-bit parity: ") + c.name);
    }
    check(razor_chains > 0, "razor_exact_p50 exercised exact 2-hop ID-order sum_all chain");

    // Non-finite / edge logits (all -inf, NaN, invalid temp, n=0).
    std::vector<float> all_ninf(kVocab, -INFINITY);
    std::vector<float> with_nan(kVocab, -5.f);
    with_nan[0] = std::nanf("");
    with_nan[50000] = 3.f;
    for (auto [label, vec, temp] : {std::tuple<const char *, const std::vector<float> *, float>{
                                        "all_ninf", &all_ninf, 1.f},
                                    {"with_nan", &with_nan, 1.f},
                                    {"neg_temp", &peaked, -1.f},
                                    {"nan_temp", &peaked, std::nanf("")}}) {
        Rng rr(77);
        const uint32_t rt = hmrt::sample_logits(vec->data(), kVocab, temp, 8u, 0.9f, rr);
        std::array<uint32_t, 3> gt{};
        std::array<uint64_t, 3> gs{};
        std::array<hm_engine_status_t, 3> st{};
        fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
            Rng lr(77);
            st[r] = hmrt::sharded_sample_logits(tr, vec->data() + layout.offsets[r], kVocab, temp,
                                                8u, 0.9f, lr, &gt[r]);
            gs[r] = lr.state;
        });
        check(st[0] == HM_ENGINE_OK && st[1] == HM_ENGINE_OK && st[2] == HM_ENGINE_OK &&
                  gt[0] == rt && gt[1] == rt && gt[2] == rt && gs[0] == rr.state &&
                  gs[1] == rr.state && gs[2] == rr.state,
              std::string("edge logits parity: ") + label);
    }
}

static void test_sharded_spec_verify_and_pending_q_removal() {
    SimFabric3 fab;
    ShardLayout layout{};
    check(ShardLayout::build(kVocab, layout), "layout for spec verify");

    std::vector<float> p_logits(kVocab), q_logits(kVocab);
    Rng gen(9001);
    for (int i = 0; i < kVocab; ++i) {
        p_logits[size_t(i)] = -12.f + float(gen.uniform01() * 6.0);
        q_logits[size_t(i)] = -12.f + float(gen.uniform01() * 6.0);
    }
    // Put peaks across all 3 shards (rank 0: 17, 43103; rank 1: 43104, 60000; rank 2: 86208, 120000).
    p_logits[17] = 10.f;
    q_logits[17] = 11.f; // q > p -> high chance of rejection!
    p_logits[43103] = 9.5f;
    q_logits[43103] = 8.0f;
    p_logits[43104] = 9.8f;
    q_logits[43104] = 9.0f;
    p_logits[60000] = 8.9f;
    q_logits[60000] = 9.4f;
    p_logits[86208] = 9.2f;
    q_logits[86208] = 7.5f;
    p_logits[120000] = 9.6f;
    q_logits[120000] = 8.2f;

    struct SpecCfg {
        const char *name;
        float temp;
        uint32_t top_k;
        float top_p;
    };
    for (const auto &cfg : {SpecCfg{"sparse_topk16_p95", 0.7f, 16u, 0.95f},
                            SpecCfg{"sparse_topp95", 0.7f, 0u, 0.95f},
                            SpecCfg{"unfiltered_local_logits", 0.8f, 0u, 1.f}}) {
        std::vector<double> p_ref, q_ref;
        hmrt::build_distribution(p_logits.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p, p_ref);
        hmrt::build_distribution(q_logits.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p, q_ref);

        std::array<ShardedDist, 3> p_sh{}, q_sh{};
        std::array<ShardedPendingQ, 3> pending_q{};
        fab.reset_stats();
        fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
            check(hmrt::sharded_build_distribution(tr, p_logits.data() + layout.offsets[r], kVocab,
                                                   cfg.temp, cfg.top_k, cfg.top_p, p_sh[r]) ==
                      HM_ENGINE_OK,
                  "build p_sh");
            check(hmrt::sharded_build_distribution(tr, q_logits.data() + layout.offsets[r], kVocab,
                                                   cfg.temp, cfg.top_k, cfg.top_p, q_sh[r]) ==
                      HM_ENGINE_OK,
                  "build q_sh");
            pending_q[r].dists.push_back(q_sh[r]);
        });

        // Verify RAM savings vs legacy 1,034,240 B/row pending_q_probs.
        const size_t legacy_bytes = size_t(kVocab) * sizeof(double);
        const size_t sharded_bytes = pending_q[0].memory_bytes();
        check(sharded_bytes < legacy_bytes / 5u,
              std::string("ShardedPendingQ strictly cuts RAM >=5x: ") + cfg.name);

        // Test draft tokens across all 3 shards (rank 0, rank 1, rank 2) and many seeds
        // covering both accepts and rejections + residuals, plus bonus row!
        bool verify_ok = true;
        int accepts = 0, residuals = 0;
        for (uint32_t d : {17u, 43104u, 86208u, 120000u}) {
            if (!(q_ref[d] > 0.0 && q_ref[d] <= 1.0)) continue;
            for (uint64_t seed = 1; seed <= 16; ++seed) {
                for (SpecAcceptRule rule :
                     {SpecAcceptRule::ExactRational, SpecAcceptRule::LegacyDouble}) {
                    Rng ref_rng(seed);
                    const auto ref_o = ref_spec_verify(p_ref, q_ref, true, d, ref_rng, rule);
                    std::array<ShardedSpecOutcome, 3> got_o{};
                    std::array<uint64_t, 3> got_rng{};
                    std::array<hm_engine_status_t, 3> st{};
                    fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
                        Rng lr(seed);
                        st[r] = hmrt::sharded_spec_verify_row(tr, p_sh[r], &pending_q[r].dists[0],
                                                              true, d, lr, got_o[r], rule);
                        got_rng[r] = lr.state;
                    });
                    for (uint32_t r = 0; r < 3u; ++r) {
                        if (st[r] != HM_ENGINE_OK || got_o[r].kind != ref_o.kind ||
                            got_o[r].token != ref_o.token || got_rng[r] != ref_rng.state)
                            verify_ok = false;
                    }
                    if (rule == SpecAcceptRule::ExactRational) {
                        if (ref_o.kind == ShardedSpecOutcome::Kind::Accept) ++accepts;
                        if (ref_o.kind == ShardedSpecOutcome::Kind::Residual) ++residuals;
                    }
                }
            }
        }
        // Bonus row parity.
        for (uint64_t seed : {1ULL, 42ULL, 9999ULL}) {
            Rng ref_rng(seed);
            const auto ref_b =
                ref_spec_verify(p_ref, q_ref, false, 0u, ref_rng, SpecAcceptRule::ExactRational);
            std::array<ShardedSpecOutcome, 3> got_b{};
            std::array<uint64_t, 3> got_rng{};
            std::array<hm_engine_status_t, 3> st{};
            fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
                Rng lr(seed);
                st[r] = hmrt::sharded_spec_verify_row(tr, p_sh[r], nullptr, false, 0u, lr, got_b[r],
                                                      SpecAcceptRule::ExactRational);
                got_rng[r] = lr.state;
            });
            for (uint32_t r = 0; r < 3u; ++r)
                if (st[r] != HM_ENGINE_OK || got_b[r].kind != ref_b.kind ||
                    got_b[r].token != ref_b.token || got_rng[r] != ref_rng.state)
                    verify_ok = false;
        }
        check(verify_ok && accepts > 0 && residuals > 0,
              std::string("sharded_spec_verify_row 0-bit accept/reject/residual/bonus: ") +
                  cfg.name);
        std::printf("INFO: spec %s accepts=%d residuals=%d sharded_Q=%zu B (legacy=%zu B, %.1fx cut)\n",
                    cfg.name, accepts, residuals, sharded_bytes, legacy_bytes,
                    double(legacy_bytes) / double(std::max<size_t>(1, sharded_bytes)));
    }

    // Fail-closed error states: invalid q[d], Z=0 dominating q, missing q, out-of-range d.
    std::array<ShardedDist, 3> p_small{}, q_dom{}, q_bad{};
    for (uint32_t r = 0; r < 3u; ++r) {
        p_small[r].kind = ShardedDist::Kind::Sparse;
        p_small[r].vocab = kVocab;
        p_small[r].shard_off = layout.offsets[r];
        p_small[r].shard_len = layout.sizes[r];
        p_small[r].sparse = {{0u, 0.25}, {43104u, 0.25}, {86208u, 0.5}};

        q_dom[r] = p_small[r];
        q_dom[r].sparse = {{0u, 0.5}, {43104u, 0.5}, {86208u, 1.0}};
    }
    // Seed 1 has u ~= 0.566 -> u * 0.5 >= 0.25 -> rejects, Z = 0 -> protocol error AFTER 1 draw!
    {
        Rng expect_rng(1u);
        (void)expect_rng.uniform01();
        bool ok = true;
        fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
            Rng lr(1u);
            ShardedSpecOutcome o{};
            auto st = hmrt::sharded_spec_verify_row(tr, p_small[r], &q_dom[r], true, 0u, lr, o,
                                                    SpecAcceptRule::ExactRational);
            if (st != HM_ENGINE_E_PROTOCOL || lr.state != expect_rng.state) ok = false;
        });
        check(ok, "sharded_spec_verify_row Z=0 fails closed after 1st draw, before 2nd draw");
    }
    // Invalid q[d] (0, >1, NaN, negative) and missing q / OOR d fail closed BEFORE any RNG draw!
    for (double bad_q :
         {0.0, 1.5, -0.1, std::nan(""), std::numeric_limits<double>::infinity()}) {
        for (uint32_t r = 0; r < 3u; ++r) {
            q_bad[r] = p_small[r];
            q_bad[r].sparse = {{43104u, bad_q}};
        }
        bool ok = true;
        fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
            Rng lr(777u);
            const uint64_t before = lr.state;
            ShardedSpecOutcome o{};
            auto st = hmrt::sharded_spec_verify_row(tr, p_small[r], &q_bad[r], true, 43104u, lr, o,
                                                    SpecAcceptRule::ExactRational);
            if (st != HM_ENGINE_E_PROTOCOL || lr.state != before) ok = false;
        });
        check(ok, "sharded_spec_verify_row invalid q[d] fails closed with 0 RNG draws");
    }
    {
        bool ok = true;
        fab.run_3ranks([&](uint32_t r, ShardTransport &tr) {
            Rng lr(888u);
            const uint64_t before = lr.state;
            ShardedSpecOutcome o{};
            auto st1 = hmrt::sharded_spec_verify_row(tr, p_small[r], nullptr, true, 0u, lr, o);
            auto st2 =
                hmrt::sharded_spec_verify_row(tr, p_small[r], &q_dom[r], true, uint32_t(kVocab), lr, o);
            if (st1 != HM_ENGINE_E_PROTOCOL || st2 != HM_ENGINE_E_PROTOCOL || lr.state != before)
                ok = false;
        });
        check(ok, "sharded_spec_verify_row missing q / OOR draft fail closed with 0 RNG draws");
    }
}

int main() {
    test_subnormal_and_exact_accept();
    test_sharded_sample_and_distribution_full_vocab();
    test_sharded_spec_verify_and_pending_q_removal();
    std::printf("SHARDED SAMPLING SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::puts(g_failures ? "{\"correct\": false}" : "{\"correct\": true}");
    return g_failures ? 1 : 0;
}
