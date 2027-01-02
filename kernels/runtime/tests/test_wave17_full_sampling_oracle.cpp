// Full-vocabulary top-k/top-p sampling and q-reconstruction oracle suite for
// the sharded path. Compares against math.cpp full-vocabulary oracles across
// supported wire policies, verifies exact q without full-vector storage, and
// checks transport failure propagation.
#include "runtime_internal.hpp"
#include "sharded_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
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

static uint64_t dbits(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, 8);
    return u;
}

// Minimal deterministic 3-rank in-process fabric (no hardware).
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
    hm_engine_status_t inject_inline = HM_ENGINE_OK;
    hm_engine_status_t inject_gather = HM_ENGINE_OK;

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
            hm_engine_status_t rc = fab.inject_inline;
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
            hm_engine_status_t rc = fab.inject_gather;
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

struct FailPort final : ShardTransport {
    hm_engine_status_t code;
    int calls = 0;
    FailPort(uint32_t r, hm_engine_status_t c) : code(c) { rank = r; }
    hm_engine_status_t exchange_inline_by_rank(
        const uint8_t *, uint32_t,
        uint8_t[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
        ++calls;
        return code;
    }
    hm_engine_status_t allgather_bytes(const size_t[HM_RDMA_WORLD_SIZE],
                                       const size_t[HM_RDMA_WORLD_SIZE], const void *,
                                       void *) override {
        ++calls;
        return code;
    }
};

// Inline succeeds with rank-0 data and zero peer data; allgather fails.
struct ZeroPeerGatherFail final : ShardTransport {
    hm_engine_status_t gather_code;
    explicit ZeroPeerGatherFail(hm_engine_status_t c) : gather_code(c) {}
    hm_engine_status_t exchange_inline_by_rank(
        const uint8_t *local, uint32_t len,
        uint8_t all[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r)
            std::memset(all[r], 0, HM_RDMA_INLINE_MAX_BYTES);
        if (len) std::memcpy(all[rank], local, len);
        return HM_ENGINE_OK;
    }
    hm_engine_status_t allgather_bytes(const size_t[HM_RDMA_WORLD_SIZE],
                                       const size_t[HM_RDMA_WORLD_SIZE], const void *,
                                       void *) override {
        return gather_code;
    }
};

struct Policy {
    const char *name;
    float temperature;
    uint32_t top_k;
    float top_p;
};

static std::vector<std::vector<float>> make_logits() {
    std::vector<std::vector<float>> out;
    const int n = hmrt::kVocab;
    {
        std::vector<float> v(n, -35.f);
        const int ids[] = {0, 1, 17, 43103, 43104, 86207, 86208, 129279};
        const float vals[] = {9.f, 9.f, 7.5f, 8.f, 8.f, 6.5f, 6.5f, 5.f};
        for (int i = 0; i < 8; ++i) v[ids[i]] = vals[i];
        out.push_back(std::move(v));
    }
    {
        std::vector<float> v(n, 0.0f); // all equal: ties and full hot set
        out.push_back(std::move(v));
    }
    {
        std::vector<float> v(n, -18.1f); // cold weights are non-zero
        for (int i = 0; i < 10; ++i) v[size_t(i * 1000)] = 0.5f;
        v[17] = 1.25f;
        v[43104] = 1.25f;
        v[86208] = 1.25f;
        out.push_back(std::move(v));
    }
    {
        std::vector<float> v(n, -745.0f); // underflowed binary64 tail weights
        v[3] = 4.f;
        v[43103] = 4.f;
        v[43104] = 3.f;
        v[129279] = 2.f;
        out.push_back(std::move(v));
    }
    {
        std::vector<float> v(n, -720.0f); // positive subnormal binary64 support
        v[3] = 0.f;
        v[43103] = 0.f;
        v[43104] = -0.5f;
        v[129279] = -1.f;
        out.push_back(std::move(v));
    }
    return out;
}

static const Policy kPolicies[] = {
    {"greedy_0", 0.0f, 0, 1.0f},
    {"greedy_tk5", 0.0f, 5, 0.9f},
    {"tiny_temp", 1e-30f, 0, 1.0f},
    {"tiny_temp_filtered", 1e-7f, 17, 0.95f},
    {"unfiltered", 0.7f, 0, 1.0f},
    {"unfiltered_kvocab", 1.0f, hmrt::kVocab, 1.0f},
    {"temp2", 2.0f, 0, 1.0f},
    {"tk1", 0.8f, 1, 1.0f},
    {"tk3", 0.8f, 3, 1.0f},
    {"tk17", 0.8f, 17, 1.0f},
    {"tk64", 0.8f, 64, 1.0f},
    {"tk4095", 0.8f, 4095, 1.0f},
    {"tk4096", 0.8f, 4096, 1.0f},
    {"tk4097", 0.8f, 4097, 1.0f},
    {"tk5000", 0.8f, 5000, 1.0f},
    {"tk_km1", 0.8f, hmrt::kVocab - 1, 1.0f},
    {"tk_vocab", 0.8f, hmrt::kVocab, 1.0f},
    {"tp95", 0.8f, 0, 0.95f},
    {"tp50", 0.8f, 0, 0.5f},
    {"tp_tiny", 0.8f, 0, 1e-30f},
    {"tp_near1", 0.8f, 0, 0.99999994f},
    {"joint_5_95", 0.8f, 5, 0.95f},
    {"joint_40_50", 0.8f, 40, 0.5f},
    {"joint_4096_95", 0.8f, 4096, 0.95f},
    {"joint_4097_90", 0.8f, 4097, 0.9f},
    {"joint_5000_90", 0.8f, 5000, 0.9f},
    {"joint_kvocab_90", 0.8f, hmrt::kVocab, 0.9f},
    {"joint_km1_90", 0.8f, hmrt::kVocab - 1, 0.9f},
};

static bool materialize_equal(const ShardedDist &d, const ShardLayout &L, uint32_t rank,
                              const std::vector<double> &ref) {
    const uint32_t off = L.offsets[rank];
    const uint32_t len = L.sizes[rank];
    std::vector<double> tmp;
    d.materialize_local(off, len, tmp);
    if (tmp.size() != len) return false;
    for (uint32_t j = 0; j < len; ++j) {
        if (dbits(tmp[j]) != dbits(ref[off + j])) return false;
        if (dbits(d.prob_at_local(off + j)) != dbits(ref[off + j])) return false;
    }
    return true;
}

static void test_full_oracles() {
    ShardLayout L{};
    check(ShardLayout::build(hmrt::kVocab, L), "layout build");
    const auto patterns = make_logits();
    const size_t legacy_bytes = size_t(hmrt::kVocab) * sizeof(double);
    for (size_t pi = 0; pi < patterns.size(); ++pi) {
        const auto &logits = patterns[pi];
        for (const auto &pol : kPolicies) {
            const std::string tag = std::string(pol.name) + "/pat" + std::to_string(pi);
            std::vector<double> ref;
            hmrt::build_distribution(logits.data(), hmrt::kVocab, pol.temperature, pol.top_k,
                                     pol.top_p, ref);
            Sim3 fab;
            std::array<ShardedDist, 3> dists{};
            std::array<hm_engine_status_t, 3> bst{HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
            fab.run3([&](uint32_t r) {
                Sim3::Port tr(fab, r);
                bst[r] = hmrt::sharded_build_distribution(
                    tr, logits.data() + L.offsets[r], hmrt::kVocab, pol.temperature, pol.top_k,
                    pol.top_p, dists[r]);
            });
            bool ok = bst[0] == HM_ENGINE_OK && bst[1] == HM_ENGINE_OK &&
                      bst[2] == HM_ENGINE_OK;
            for (uint32_t r = 0; r < 3u; ++r) {
                if (dists[r].kind == ShardedDist::Kind::Empty) ok = false;
                if (dists[r].memory_bytes() >= legacy_bytes) ok = false;
                if (!materialize_equal(dists[r], L, r, ref)) ok = false;
            }
            check(ok, "full q oracle + compact memory " + tag);

            for (uint64_t seed : {uint64_t(1), uint64_t(0x9e3779b97f4a7c15ULL)}) {
                Rng rr(seed);
                uint32_t rtie = 0;
                const uint32_t rtok = hmrt::sample_logits(
                    logits.data(), hmrt::kVocab, pol.temperature, pol.top_k, pol.top_p, rr, &rtie);
                Sim3 sf;
                std::array<uint32_t, 3> tok{};
                std::array<uint32_t, 3> tie{};
                std::array<uint64_t, 3> state{};
                std::array<hm_engine_status_t, 3> sst{};
                sf.run3([&](uint32_t r) {
                    Sim3::Port tr(sf, r);
                    Rng lr(seed);
                    sst[r] = hmrt::sharded_sample_logits(
                        tr, logits.data() + L.offsets[r], hmrt::kVocab, pol.temperature,
                        pol.top_k, pol.top_p, lr, &tok[r], &tie[r]);
                    state[r] = lr.state;
                });
                bool sok = sst[0] == HM_ENGINE_OK && sst[1] == HM_ENGINE_OK &&
                           sst[2] == HM_ENGINE_OK;
                for (uint32_t r = 0; r < 3u; ++r)
                    if (tok[r] != rtok || tie[r] != rtie || state[r] != rr.state) sok = false;
                check(sok, "full sample_logits oracle " + tag + "/seed" +
                               std::to_string(seed));
            }

            // Distribution sampling from the same compact q (full oracle path).
            {
                Rng rr(0x1234u);
                const uint32_t rtok = hmrt::sample_distribution(ref, rr);
                Sim3 sd;
                std::array<uint32_t, 3> tok{};
                std::array<uint64_t, 3> state{};
                std::array<hm_engine_status_t, 3> sst{};
                sd.run3([&](uint32_t r) {
                    Sim3::Port tr(sd, r);
                    Rng lr(0x1234u);
                    sst[r] = hmrt::sharded_sample_distribution(tr, dists[r], lr, &tok[r]);
                    state[r] = lr.state;
                });
                bool dok = sst[0] == HM_ENGINE_OK && sst[1] == HM_ENGINE_OK &&
                           sst[2] == HM_ENGINE_OK;
                for (uint32_t r = 0; r < 3u; ++r)
                    if (tok[r] != rtok || state[r] != rr.state) dok = false;
                check(dok, "full sample_distribution oracle " + tag);
            }
        }
    }
}

static void test_failure_propagation() {
    ShardLayout L{};
    check(ShardLayout::build(hmrt::kVocab, L), "layout build fail tests");
    const auto patterns = make_logits();
    const auto &logits = patterns[0];
    const hm_engine_status_t err = HM_ENGINE_E_CAPACITY;
    for (const auto &pol : kPolicies) {
        const std::string tag = pol.name;
        {
            FailPort tr(0u, err);
            ShardedDist d{};
            const auto st = hmrt::sharded_build_distribution(
                tr, logits.data(), hmrt::kVocab, pol.temperature, pol.top_k, pol.top_p, d);
            check(st == err && d.kind == ShardedDist::Kind::Empty && tr.calls == 1,
                  "q build transport failure propagates " + tag);
        }
        {
            FailPort tr(0u, err);
            Rng rng(0xabcdefu);
            const uint64_t before = rng.state;
            uint32_t tok = 0;
            const auto st = hmrt::sharded_sample_logits(
                tr, logits.data(), hmrt::kVocab, pol.temperature, pol.top_k, pol.top_p, rng, &tok);
            check(st == err && rng.state == before && tr.calls == 1,
                  "sample_logits transport failure propagates " + tag);
        }
    }

    // Allgather failure during the explicit top_k > 4096 q fallback.
    {
        const auto pol = Policy{"allgather_fail", 0.8f, 5000, 1.0f};
        ZeroPeerGatherFail tr(HM_ENGINE_E_RDMA);
        ShardedDist d{};
        const auto st = hmrt::sharded_build_distribution(
            tr, logits.data(), hmrt::kVocab, pol.temperature, pol.top_k, pol.top_p, d);
        check(st == HM_ENGINE_E_RDMA && d.kind == ShardedDist::Kind::Empty,
              "q build allgather failure propagates");
    }
    {
        const auto pol = Policy{"allgather_fail", 0.8f, 5000, 1.0f};
        ZeroPeerGatherFail tr(HM_ENGINE_E_RDMA);
        Rng rng(7u);
        uint32_t tok = 0;
        const uint64_t before = rng.state;
        const auto st = hmrt::sharded_sample_logits(
            tr, logits.data(), hmrt::kVocab, pol.temperature, pol.top_k, pol.top_p, rng, &tok);
        check(st == HM_ENGINE_E_RDMA && rng.state == before,
              "sample_logits allgather failure propagates before RNG draw");
    }

    // Verify and distribution-sampling transport failures propagate before RNG draws.
    ShardedDist local{};
    local.kind = ShardedDist::Kind::LocalLogits;
    local.vocab = hmrt::kVocab;
    local.shard_off = 0u;
    local.shard_len = L.sizes[0];
    local.gmax = 0.0;
    local.inv_t = 1.0;
    local.inv_sum = 1.0;
    local.local_logits.assign(L.sizes[0], 0.0f);
    {
        FailPort tr(0u, err);
        Rng rng(9u);
        const uint64_t before = rng.state;
        ShardedSpecOutcome out{};
        const auto st = hmrt::sharded_spec_verify_row(tr, local, &local, true, 17u, rng, out);
        check(st == err && rng.state == before && tr.calls == 1,
              "spec_verify transport failure propagates before RNG draw");
    }
    {
        FailPort tr(0u, err);
        Rng rng(11u);
        const uint64_t before = rng.state;
        uint32_t tok = 0;
        const auto st = hmrt::sharded_sample_distribution(tr, local, rng, &tok);
        check(st == err && rng.state == before && tr.calls == 1,
              "sample_distribution transport failure propagates before RNG draw");
    }
}

int main() {
    test_full_oracles();
    test_failure_propagation();
    std::printf("FULL SAMPLING ORACLE SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
