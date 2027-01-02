// Independent reference parity against frozen pre-Wave17 math.cpp.
// Covers full-vocab (129280) rows through both the unsharded hmrt::math.cpp
// functions and the 3-rank sharded path, including ties, top_k/top_p extremes,
// binary64 subnormal support, exp underflow, and RNG draw consumption.
#include "runtime_internal.hpp"
#include "sharded_sampling.hpp"
#include "wave17_pre17_oracle.hpp"

#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using hmrt::Rng;
using hmrt::ShardedDist;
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
    std::array<std::vector<uint8_t>, HM_RDMA_WORLD_SIZE> ag_src;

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

struct Cfg {
    float temp;
    uint32_t top_k;
    float top_p;
};

static std::vector<std::vector<float>> make_patterns() {
    const int n = hmrt::kVocab;
    std::vector<std::vector<float>> out;
    std::vector<float> peaked(static_cast<size_t>(n)), flat(static_cast<size_t>(n)),
        grad(static_cast<size_t>(n));
    Rng gen(424242);
    for (int i = 0; i < n; ++i) {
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
    out.push_back(std::move(peaked));
    out.push_back(std::move(flat));
    out.push_back(std::move(grad));

    // Signed zeros and exact ties at shard boundaries.
    std::vector<float> ties(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i) ties[static_cast<size_t>(i)] = (i & 1) ? -0.0f : 0.0f;
    for (int id : {0, 1, 17, 43103, 43104, 43105, 86207, 86208, 129278, 129279})
        ties[static_cast<size_t>(id)] = 2.0f;
    out.push_back(std::move(ties));

    // Positive binary64 subnormal weights, exp underflow zeros, and a few peaks.
    std::vector<float> sub(static_cast<size_t>(n), -720.0f);
    for (int i = 0; i < n; i += 2) sub[static_cast<size_t>(i)] = -746.0f; // exp -> 0
    for (int i = 1; i < n; i += 7) sub[static_cast<size_t>(i)] = -1000.0f;
    sub[0] = 2.0f;
    sub[43103] = 2.0f;
    sub[43104] = 1.0f;
    sub[86208] = 0.0f;
    sub[129279] = -1.0f;
    out.push_back(std::move(sub));
    return out;
}

static const Cfg kCfgs[] = {
    {0.0f, 0u, 1.0f},
    {-0.0f, 5u, 0.9f},
    {0.6f, 0u, 1.0f},
    {1.0f, 0u, 1.0f},
    {1.0f, hmrt::kVocab, 1.0f},
    {1e-7f, 0u, 1.0f},
    {2.0f, 40u, 0.95f},
    {0.8f, 1u, 1.0f},
    {0.8f, 5u, 1.0f},
    {0.8f, 4096u, 1.0f},
    {0.8f, 4097u, 1.0f},
    {0.8f, 5000u, 1.0f},
    {0.8f, hmrt::kVocab - 1u, 1.0f},
    {0.6f, 0u, 1e-30f},
    {0.6f, 0u, 0.5f},
    {0.6f, 0u, 0.95f},
    {0.6f, 0u, 0.99999994f},
    {0.6f, 5u, 0.95f},
    {0.6f, 40u, 0.5f},
    {0.6f, 4097u, 0.9f},
    {0.6f, 5000u, 0.9f},
    {1.0f, hmrt::kVocab, 0.5f},
};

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

static bool vector_bits_equal(const std::vector<double> &a, const std::vector<double> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (dbits(a[i]) != dbits(b[i])) return false;
    return true;
}

static bool sharded_dist_equals(const std::array<ShardedDist, 3> &dists, const ShardLayout &L,
                                const std::vector<double> &ref) {
    for (uint32_t r = 0; r < 3u; ++r) {
        const uint32_t off = L.offsets[r];
        const uint32_t len = L.sizes[r];
        std::vector<double> tmp;
        dists[r].materialize_local(off, len, tmp);
        if (tmp.size() != len) return false;
        for (uint32_t j = 0; j < len; ++j) {
            const uint32_t id = off + j;
            if (dbits(tmp[j]) != dbits(ref[id])) return false;
            if (dbits(dists[r].prob_at_local(id)) != dbits(ref[id])) return false;
        }
    }
    return true;
}

static void test_full_vocab_parity() {
    ShardLayout L{};
    check(ShardLayout::build(hmrt::kVocab, L), "layout build kVocab");
    check(L.offsets[0] == 0 && L.sizes[0] == 43104 && L.sizes[1] == 43104 &&
              L.sizes[2] == 43072 && L.offsets[2] == 86208,
          "full-vocab 129280 layout extents");
    const auto patterns = make_patterns();
    for (size_t pi = 0; pi < patterns.size(); ++pi) {
        const auto &v = patterns[pi];
        for (size_t ci = 0; ci < sizeof(kCfgs) / sizeof(kCfgs[0]); ++ci) {
            const Cfg &cfg = kCfgs[ci];
            const std::string tag = "pat" + std::to_string(pi) + "/cfg" + std::to_string(ci);
            std::vector<double> frozen;
            pre17::BuildInfo info{};
            pre17::build_distribution(v.data(), hmrt::kVocab, cfg.temp, cfg.top_k, cfg.top_p,
                                      frozen, &info);

            std::vector<double> actual;
            hmrt::build_distribution(v.data(), hmrt::kVocab, cfg.temp, cfg.top_k, cfg.top_p,
                                     actual);
            check(vector_bits_equal(actual, frozen),
                  "unsharded build_distribution equals frozen pre17 " + tag);

            Sim3 fab;
            std::array<ShardedDist, 3> dists{};
            std::array<hm_engine_status_t, 3> bst{};
            fab.run3([&](uint32_t r) {
                Sim3::Port tr(fab, r);
                bst[r] = hmrt::sharded_build_distribution(
                    tr, v.data() + L.offsets[r], hmrt::kVocab, cfg.temp, cfg.top_k, cfg.top_p,
                    dists[r]);
            });
            check(bst[0] == HM_ENGINE_OK && bst[1] == HM_ENGINE_OK &&
                      bst[2] == HM_ENGINE_OK && sharded_dist_equals(dists, L, frozen),
                  "sharded build_distribution equals frozen pre17 " + tag);

            const uint64_t seed = 0x123456789ULL + ci * 17u + pi * 1009u;
            const pre17::SampleResult sref =
                pre17::sample_logits(v.data(), hmrt::kVocab, cfg.temp, cfg.top_k, cfg.top_p, seed);
            const int expected_draws = (cfg.temp > 0.f) ? 1 : 0;
            check(sref.draws == expected_draws, "frozen reference RNG consumption " + tag);

            Rng r1(seed);
            uint32_t tie1 = 0u;
            const uint32_t tok1 = hmrt::sample_logits(
                v.data(), hmrt::kVocab, cfg.temp, cfg.top_k, cfg.top_p, r1, &tie1);
            check(tok1 == sref.token && tie1 == sref.tie_token && r1.state == sref.state_after,
                  "unsharded sample_logits/tie/RNG equals frozen pre17 " + tag);

            Sim3 sf;
            std::array<uint32_t, 3> tok{};
            std::array<uint32_t, 3> tie{};
            std::array<uint64_t, 3> state{};
            std::array<hm_engine_status_t, 3> sst{};
            sf.run3([&](uint32_t r) {
                Sim3::Port tr(sf, r);
                Rng lr(seed);
                sst[r] = hmrt::sharded_sample_logits(
                    tr, v.data() + L.offsets[r], hmrt::kVocab, cfg.temp, cfg.top_k, cfg.top_p,
                    lr, &tok[r], &tie[r]);
                state[r] = lr.state;
            });
            bool sok = sst[0] == HM_ENGINE_OK && sst[1] == HM_ENGINE_OK &&
                       sst[2] == HM_ENGINE_OK;
            for (uint32_t r = 0; r < 3u; ++r)
                if (tok[r] != sref.token || tie[r] != sref.tie_token ||
                    state[r] != sref.state_after)
                    sok = false;
            check(sok, "sharded sample_logits/tie/RNG equals frozen pre17 " + tag);

            const uint64_t dseed = seed ^ 0xb65d9a77ULL;
            const pre17::SampleResult dref = pre17::sample_distribution(frozen, dseed);
            Rng dr1(dseed);
            const uint32_t dtok1 = hmrt::sample_distribution(frozen, dr1);
            check(dtok1 == dref.token && dr1.state == dref.state_after,
                  "unsharded sample_distribution/RNG equals frozen pre17 " + tag);

            Sim3 sd;
            std::array<uint32_t, 3> dtok{};
            std::array<uint64_t, 3> dstate{};
            std::array<hm_engine_status_t, 3> dst{};
            sd.run3([&](uint32_t r) {
                Sim3::Port tr(sd, r);
                Rng lr(dseed);
                dst[r] = hmrt::sharded_sample_distribution(tr, dists[r], lr, &dtok[r]);
                dstate[r] = lr.state;
            });
            bool dok = dst[0] == HM_ENGINE_OK && dst[1] == HM_ENGINE_OK &&
                       dst[2] == HM_ENGINE_OK;
            for (uint32_t r = 0; r < 3u; ++r)
                if (dtok[r] != dref.token || dstate[r] != dref.state_after) dok = false;
            check(dok, "sharded sample_distribution/RNG equals frozen pre17 " + tag);
        }
    }

    // Zero-probability vector consumes no RNG in both branches.
    {
        std::vector<double> zero(static_cast<size_t>(hmrt::kVocab), 0.0);
        const pre17::SampleResult zref = pre17::sample_distribution(zero, 0x77u);
        Rng zr(0x77u);
        const uint32_t ztok = hmrt::sample_distribution(zero, zr);
        check(zref.draws == 0 && ztok == zref.token && zr.state == zref.state_after,
              "unsharded zero distribution consumes no RNG");
        ShardedDist zd{};
        zd.kind = ShardedDist::Kind::Sparse;
        zd.vocab = hmrt::kVocab;
        zd.sparse.clear();
        Rng szr(0x77u);
        uint32_t sztok = 1u;
        // Empty sparse requires no fabric calls.
        struct NoWire final : ShardTransport {
            NoWire() { rank = 0u; }
            hm_engine_status_t exchange_inline_by_rank(
                const uint8_t *, uint32_t,
                uint8_t[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
                return HM_ENGINE_E_PROTOCOL;
            }
            hm_engine_status_t allgather_bytes(const size_t[HM_RDMA_WORLD_SIZE],
                                               const size_t[HM_RDMA_WORLD_SIZE], const void *,
                                               void *) override {
                return HM_ENGINE_E_PROTOCOL;
            }
        } nw;
        const auto st = hmrt::sharded_sample_distribution(nw, zd, szr, &sztok);
        check(st == HM_ENGINE_OK && sztok == 0u && szr.state == 0x77u,
              "sharded empty sparse distribution consumes no RNG");
    }
}

static void test_subnormal_legacy_accept_parity() {
    struct NoWire final : ShardTransport {
        NoWire() { rank = 0u; }
        hm_engine_status_t exchange_inline_by_rank(
            const uint8_t *, uint32_t,
            uint8_t[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
            return HM_ENGINE_E_PROTOCOL;
        }
        hm_engine_status_t allgather_bytes(const size_t[HM_RDMA_WORLD_SIZE],
                                           const size_t[HM_RDMA_WORLD_SIZE], const void *,
                                           void *) override {
            return HM_ENGINE_E_PROTOCOL;
        }
    } tr;
    const double p = std::ldexp(1.0, -1074);
    const double q = 3.0 * std::ldexp(1.0, -1074);
    const uint64_t k53 = (uint64_t(1) << 53) / 3u;
    const double u = double(k53) * 0x1.0p-53;
    const bool legacy = u * q < p;
    check(!legacy, "frozen legacy double rejects subnormal witness");
    check(hmrt::spec_accept_exact(u, q, p),
          "opt-in exact rational accepts subnormal witness");
    ShardedDist pd{};
    pd.kind = ShardedDist::Kind::Sparse;
    pd.vocab = hmrt::kVocab;
    pd.sparse = {{0u, p}};
    ShardedDist qd{};
    qd.kind = ShardedDist::Kind::Sparse;
    qd.vocab = hmrt::kVocab;
    qd.sparse = {{0u, q}};
    Rng r = rng_with_uniform(k53);
    Rng expected = rng_with_uniform(k53);
    const double drawn = expected.uniform01();
    hmrt::ShardedSpecOutcome out{};
    const auto st = hmrt::sharded_spec_verify_row(tr, pd, &qd, true, 0u, r, out);
    check(drawn == u && st == HM_ENGINE_E_PROTOCOL && r.state == expected.state,
          "sharded default legacy accept rejects subnormal with one draw");
    Rng re = rng_with_uniform(k53);
    hmrt::ShardedSpecOutcome exact{};
    const auto ste = hmrt::sharded_spec_verify_row(
        tr, pd, &qd, true, 0u, re, exact, hmrt::SpecAcceptRule::ExactRational);
    check(ste == HM_ENGINE_OK && exact.kind == hmrt::ShardedSpecOutcome::Kind::Accept &&
              exact.token == 0u,
          "explicit ExactRational accepts subnormal witness");

    // Normal rounding-boundary witness where exact rational and legacy differ.
    const uint64_t kb = 1954685888851216ULL;
    const double ub = double(kb) * 0x1.0p-53;
    const double qb = 0.13278819976196854;
    const double pb = ub * qb;
    check(!(ub * qb < pb) && hmrt::spec_accept_exact(ub, qb, pb),
          "normal rounding witness legacy rejects, exact accepts");
    pd.sparse = {{0u, pb}};
    qd.sparse = {{0u, qb}};
    Rng rb = rng_with_uniform(kb);
    Rng rexp = rng_with_uniform(kb);
    (void)rexp.uniform01();
    hmrt::ShardedSpecOutcome outb{};
    const auto stb = hmrt::sharded_spec_verify_row(tr, pd, &qd, true, 0u, rb, outb);
    check(stb == HM_ENGINE_E_PROTOCOL && rb.state == rexp.state,
          "sharded default preserves legacy normal rounding reject");
}

int main() {
    test_full_vocab_parity();
    test_subnormal_legacy_accept_parity();
    std::printf("PRE17 REFERENCE ORACLE SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
