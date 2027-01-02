// Independent review suite for the RDMA sharded-sampling adapter.
// Exercises the real RdmaShardTransport in sharded_sampling_rdma.cpp,
// collectives.cpp::exchange_inline, and linker-wrapped transport calls across
// 3 ranks with a non-trivial cyclic peer_link permutation, plus missing-peer
// validation and transport error propagation (no silent fallback).
#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace hmrt;

namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() = default;
hm_engine_status_t CpProgram::progress(Engine &) { return HM_ENGINE_E_PROTOCOL; }
void EngramPrefetch::stop() {}
} // namespace hmrt

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const std::string &what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static uint64_t mix64_test(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct FakeRdma {
    uint32_t rank = 0;
    int peer_link[3]{-1, -1, -1};
};

struct WrapFabric {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    uint64_t gen = 0;

    hm_transport_status_t inject_inline = HM_TRANSPORT_OK;
    hm_transport_status_t inject_gather = HM_TRANSPORT_OK;

    uint32_t in_len[3]{};
    uint8_t in_buf[3][HM_RDMA_INLINE_MAX_BYTES]{};

    std::array<std::vector<uint8_t>, 3> ag_src{};
    size_t ag_off[3][3]{};
    size_t ag_len[3][3]{};

    uint64_t inline_calls = 0, gather_calls = 0;

    void reset() {
        inject_inline = inject_gather = HM_TRANSPORT_OK;
        inline_calls = gather_calls = 0;
        for (int r = 0; r < 3; ++r) {
            in_len[r] = 0;
            std::memset(in_buf[r], 0, sizeof(in_buf[r]));
            ag_src[r].clear();
            for (int k = 0; k < 3; ++k) ag_off[r][k] = ag_len[r][k] = 0;
        }
    }

    void barrier_locked(std::unique_lock<std::mutex> &lk) {
        const uint64_t g = gen;
        if (++arrived == 3) {
            arrived = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != g; });
        }
    }
};

static WrapFabric g_fabric;

extern "C" {

hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(hm_rdma_engine_t *eng,
                                                            hm_rdma_inline_exchange_t *ex,
                                                            uint64_t) {
    if (!eng || !ex || !ex->length || ex->length > HM_RDMA_INLINE_MAX_BYTES)
        return HM_TRANSPORT_E_INVALID;
    auto *f = reinterpret_cast<FakeRdma *>(eng);
    const uint32_t me = f->rank;
    std::unique_lock<std::mutex> lk(g_fabric.mu);
    ++g_fabric.inline_calls;
    g_fabric.in_len[me] = ex->length;
    std::memcpy(g_fabric.in_buf[me], ex->local, ex->length);
    g_fabric.barrier_locked(lk);
    hm_transport_status_t rc = g_fabric.inject_inline;
    if (g_fabric.in_len[0] != g_fabric.in_len[1] || g_fabric.in_len[1] != g_fabric.in_len[2])
        rc = HM_TRANSPORT_E_INVALID;
    if (rc == HM_TRANSPORT_OK) {
        for (uint32_t peer = 0; peer < 3u; ++peer) {
            if (peer == me) continue;
            const int link = f->peer_link[peer];
            if (link < 0 || unsigned(link) >= HM_RDMA_LINKS) {
                rc = HM_TRANSPORT_E_INVALID;
                break;
            }
            std::memcpy(ex->peer[link], g_fabric.in_buf[peer], ex->length);
        }
    }
    g_fabric.barrier_locked(lk);
    return rc;
}

hm_transport_status_t __wrap_hm_rdma_allgather_bytes(
    hm_rdma_engine_t *eng, uint32_t, const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
    const size_t rank_bytes[HM_RDMA_WORLD_SIZE], const void *local_src, void *full_dst) {
    if (!eng || !rank_offsets || !rank_bytes || !full_dst) return HM_TRANSPORT_E_INVALID;
    auto *f = reinterpret_cast<FakeRdma *>(eng);
    const uint32_t me = f->rank;
    if (rank_bytes[me] > 0 && !local_src) return HM_TRANSPORT_E_INVALID;
    std::unique_lock<std::mutex> lk(g_fabric.mu);
    ++g_fabric.gather_calls;
    for (int i = 0; i < 3; ++i) {
        g_fabric.ag_off[me][i] = rank_offsets[i];
        g_fabric.ag_len[me][i] = rank_bytes[i];
    }
    g_fabric.ag_src[me].resize(rank_bytes[me]);
    if (rank_bytes[me] && local_src) std::memcpy(g_fabric.ag_src[me].data(), local_src, rank_bytes[me]);
    g_fabric.barrier_locked(lk);
    hm_transport_status_t rc = g_fabric.inject_gather;
    bool same = true;
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            if (g_fabric.ag_off[0][k] != g_fabric.ag_off[i][k] ||
                g_fabric.ag_len[0][k] != g_fabric.ag_len[i][k])
                same = false;
    if (!same) rc = HM_TRANSPORT_E_INVALID;
    if (rc == HM_TRANSPORT_OK) {
        auto *dst = static_cast<uint8_t *>(full_dst);
        for (int i = 0; i < 3; ++i)
            if (g_fabric.ag_len[0][i])
                std::memcpy(dst + g_fabric.ag_off[0][i], g_fabric.ag_src[i].data(),
                            g_fabric.ag_len[0][i]);
    }
    g_fabric.barrier_locked(lk);
    return rc;
}

} // extern "C"

static std::vector<float> make_logits(uint64_t seed, int hot) {
    std::vector<float> v(kVocab, -30.f);
    uint64_t s = seed | 1u;
    auto nxt = [&]() -> uint64_t {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 31)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (int i = 0; i < kVocab; ++i) v[size_t(i)] = -30.f - float(nxt() & 255u) * 0.01f;
    for (int i = 0; i < hot; ++i) {
        uint32_t idx = uint32_t(nxt() % uint64_t(kVocab));
        v[idx] = 12.f - 0.4f * float(i);
    }
    // Cross-rank boundary ties.
    v[43103] = 11.0f;
    v[43104] = 11.0f;
    v[86207] = 11.0f;
    v[86208] = 11.0f;
    return v;
}

static void setup(std::array<Engine, 3> &e, std::array<FakeRdma, 3> &f) {
    // Cyclic permutation: each rank maps peer ranks to different link slots.
    const int links[3][3] = {
        {-1, 1, 0},
        {0, -1, 1},
        {1, 0, -1},
    };
    for (uint32_t r = 0; r < 3; ++r) {
        e[r].cfg.rank = r;
        e[r].fabric.connected = true;
        e[r].fabric.node_id = r;
        f[r].rank = r;
        for (int p = 0; p < 3; ++p) {
            e[r].fabric.peer_link[p] = links[r][p];
            f[r].peer_link[p] = links[r][p];
        }
        e[r].fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&f[r]);
    }
}

static void test_sample_row_adapter() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "layout");
    std::array<Engine, 3> engs{};
    std::array<FakeRdma, 3> fakes{};
    setup(engs, fakes);

    auto run3 = [&](auto fn) {
        std::thread a([&] { fn(1u); });
        std::thread b([&] { fn(2u); });
        fn(0u);
        a.join();
        b.join();
    };

    const auto logits = make_logits(0xabc123, 12);
    struct Case {
        const char *name;
        float temp;
        uint32_t top_k;
        float top_p;
        bool expect_gather;
    };
    const Case cases[] = {
        {"greedy", 0.0f, 0u, 1.0f, false},
        {"topk16_inline", 0.8f, 16u, 1.0f, false},
        {"topk40_allgather", 0.8f, 40u, 1.0f, false},
        {"pure_topp", 0.8f, 0u, 0.95f, false},
        {"unfiltered_gather", 0.8f, 0u, 1.0f, true},
    };
    for (const auto &c : cases) {
        SampleParams sp{};
        sp.temperature = c.temp;
        sp.top_k = c.top_k;
        sp.top_p = c.top_p;
        sp.seed = 0x1234;
        Rng refrng(0x777);
        uint32_t reftok = sample_logits(logits.data(), kVocab, sp.temperature, sp.top_k,
                                        sp.top_p, refrng);
        std::array<uint32_t, 3> got{};
        std::array<hm_engine_status_t, 3> st{};
        std::array<uint64_t, 3> stt{};
        std::array<ShardWireStats, 3> ws{};
        g_fabric.reset();
        run3([&](uint32_t r) {
            Rng rng(0x777);
            st[r] = sharded_sample_row_host(engs[r], logits.data() + L.offsets[r], L.sizes[r],
                                            L.offsets[r], sp, rng, &got[r], &ws[r]);
            stt[r] = rng.state;
        });
        bool ok = st[0] == HM_ENGINE_OK && st[1] == HM_ENGINE_OK && st[2] == HM_ENGINE_OK;
        for (uint32_t r = 0; r < 3; ++r)
            if (got[r] != reftok || stt[r] != refrng.state) ok = false;
        check(ok, std::string("sample_row adapter parity: ") + c.name);
        bool gather_expected = c.expect_gather ? (ws[0].full_gather_fallbacks == 1)
                                               : (ws[0].full_gather_fallbacks == 0);
        check(gather_expected, std::string("sample_row fallback policy: ") + c.name);
        if (c.expect_gather)
            check(ws[0].allgather_bytes == L.sizes[0] * sizeof(float), "unfiltered gather bytes");
        else if (std::string(c.name) == "topk16_inline")
            check(g_fabric.gather_calls == 0, "topk16 uses only inline exchange");
    }
}

static void test_draft_and_verify_adapter() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "layout draft");
    std::array<Engine, 3> engs{};
    std::array<FakeRdma, 3> fakes{};
    setup(engs, fakes);
    auto run3 = [&](auto fn) {
        std::thread a([&] { fn(1u); });
        std::thread b([&] { fn(2u); });
        fn(0u);
        a.join();
        b.join();
    };

    constexpr int K = 3;
    std::array<std::vector<float>, K> q_logits;
    std::array<std::vector<float>, K + 1> p_logits;
    for (int i = 0; i < K; ++i) q_logits[i] = make_logits(0x100u + i, 10);
    for (int i = 0; i <= K; ++i) p_logits[i] = make_logits(0x200u + i, 10);

    struct Cfg {
        const char *name;
        float temp;
        uint32_t top_k;
        float top_p;
    };
    const Cfg cfgs[] = {
        {"filtered_k24_p95", 0.75f, 24u, 0.95f},
        {"unfiltered", 0.8f, 0u, 1.0f},
    };
    for (const auto &cfg : cfgs) {
        SampleParams sp{};
        sp.temperature = cfg.temp;
        sp.top_k = cfg.top_k;
        sp.top_p = cfg.top_p;
        sp.seed = 0x4242;

        std::array<std::vector<double>, K> q_ref{};
        std::array<std::array<std::vector<double>, 3>, K> q_sh{};
        std::array<std::vector<uint32_t>, 3> drafts{};
        std::array<uint32_t, K> ref_drafts{};
        std::array<uint64_t, K> ref_draft_state{};
        for (int i = 0; i < K; ++i) {
            build_distribution(q_logits[i].data(), kVocab, sp.temperature, sp.top_k, sp.top_p,
                               q_ref[i]);
            Rng rr(mix64_test(sp.seed ^ (0x111111u + i)));
            ref_drafts[i] = sample_distribution(q_ref[i], rr);
            ref_draft_state[i] = rr.state;
        }
        std::array<hm_engine_status_t, 3> dst{};
        std::array<std::array<uint64_t, K>, 3> dstt{};
        std::array<ShardedPendingQ, 3> pending{};
        std::array<ShardWireStats, 3> dws{};
        g_fabric.reset();
        run3([&](uint32_t r) {
            drafts[r].resize(K);
            for (int i = 0; i < K; ++i) {
                Rng rr(mix64_test(sp.seed ^ (0x111111u + i)));
                dst[r] = sharded_draft_sample_host(engs[r], q_logits[i].data() + L.offsets[r],
                                                   L.sizes[r], L.offsets[r], sp, rr, pending[r],
                                                   &drafts[r][i], &dws[r]);
                dstt[r][i] = rr.state;
                if (dst[r] != HM_ENGINE_OK) return;
            }
        });
        bool dok = dst[0] == HM_ENGINE_OK && dst[1] == HM_ENGINE_OK && dst[2] == HM_ENGINE_OK;
        for (int i = 0; i < K; ++i)
            for (uint32_t r = 0; r < 3; ++r)
                if (drafts[r][i] != ref_drafts[i] || dstt[r][i] != ref_draft_state[i] ||
                    dst[r] != HM_ENGINE_OK)
                    dok = false;
        check(dok, std::string("draft adapter parity: ") + cfg.name);
        check(pending[0].rows() == size_t(K) && pending[1].rows() == size_t(K) &&
                  pending[2].rows() == size_t(K),
              std::string("draft adapter pending rows: ") + cfg.name);
        if (std::string(cfg.name) == "unfiltered")
            check(pending[0].dists[0].kind == ShardedDist::Kind::LocalLogits &&
                      pending[0].memory_bytes() == size_t(K) * L.sizes[0] * sizeof(float),
                  "unfiltered draft q is local FP32 logits (6x cut)");
        else
            check(pending[0].memory_bytes() < size_t(K) * kVocab * sizeof(double) / 5u,
                  "filtered draft q is sparse (>=5x cut)");

        // Verify rows against old math reference (q from math build_distribution).
        std::array<std::vector<uint32_t>, 3> emitted{};
        std::array<std::array<hm_engine_status_t, K + 1>, 3> vst{};
        std::array<std::array<uint64_t, K + 1>, 3> vstt{};
        std::vector<uint32_t> ref_emitted;
        std::array<uint64_t, K + 1> ref_vstate{};
        for (int i = 0; i <= K; ++i) {
            std::vector<double> pp;
            build_distribution(p_logits[i].data(), kVocab, sp.temperature, sp.top_k, sp.top_p, pp);
            Rng vrng(mix64_test(sp.seed ^ (0x222222u + i)));
            if (i < K) {
                uint32_t d = ref_drafts[i];
                double u = vrng.uniform01();
                if (spec_accept_exact(u, q_ref[i][d], pp[d])) {
                    ref_emitted.push_back(d);
                } else {
                    std::vector<double> res(kVocab, 0.0);
                    for (int t = 0; t < kVocab; ++t)
                        res[size_t(t)] = pp[size_t(t)] > q_ref[i][size_t(t)]
                                             ? pp[size_t(t)] - q_ref[i][size_t(t)]
                                             : 0.0;
                    ref_emitted.push_back(sample_distribution(res, vrng));
                }
            } else {
                ref_emitted.push_back(sample_distribution(pp, vrng));
            }
            ref_vstate[i] = vrng.state;
        }
        g_fabric.reset();
        run3([&](uint32_t r) {
            for (int i = 0; i <= K; ++i) {
                Rng vrng(mix64_test(sp.seed ^ (0x222222u + i)));
                ShardedSpecOutcome out{};
                const bool is_draft = (i < K);
                const uint32_t d = is_draft ? ref_drafts[i] : 0u;
                vst[r][i] = sharded_spec_verify_host(engs[r], p_logits[i].data() + L.offsets[r],
                                                     L.sizes[r], L.offsets[r], sp, pending[r], i,
                                                     is_draft, d, vrng, out);
                vstt[r][i] = vrng.state;
                emitted[r].push_back(out.token);
                if (vst[r][i] != HM_ENGINE_OK) return;
            }
        });
        bool vok = true;
        for (uint32_t r = 0; r < 3; ++r) {
            if (emitted[r] != ref_emitted) vok = false;
            for (int i = 0; i <= K; ++i)
                if (vst[r][i] != HM_ENGINE_OK || vstt[r][i] != ref_vstate[i]) vok = false;
        }
        check(vok, std::string("spec verify adapter parity: ") + cfg.name);
    }
}

static void test_missing_peers_and_failures() {
    ShardLayout L{};
    ShardLayout::build(kVocab, L);
    std::vector<float> dummy(L.sizes[0], 0.5f);
    SampleParams sp{};
    sp.temperature = 0.8f;
    sp.top_k = 16;
    sp.top_p = 0.95f;
    auto expect_error = [&](Engine &e, hm_engine_status_t want, const std::string &label) {
        Rng rng(99u);
        uint64_t before = rng.state;
        uint32_t tok = 0;
        auto st = sharded_sample_row_host(e, dummy.data(), L.sizes[0], L.offsets[0], sp, rng, &tok);
        check(st == want && rng.state == before, label);
    };
    {
        Engine e{};
        e.cfg.rank = 0;
        FakeRdma f{};
        f.rank = 0;
        e.fabric.peer_link[1] = 0;
        e.fabric.peer_link[2] = 1;
        f.peer_link[1] = 0;
        f.peer_link[2] = 1;
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&f);
        e.fabric.connected = false;
        expect_error(e, HM_ENGINE_E_RDMA, "disconnected fabric fails closed");
        e.fabric.connected = true;
        e.fabric.rdma = nullptr;
        expect_error(e, HM_ENGINE_E_RDMA, "null rdma engine fails closed");
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&f);
        e.fabric.peer_link[2] = -1;
        expect_error(e, HM_ENGINE_E_PROTOCOL, "negative peer link fails closed");
        e.fabric.peer_link[2] = 0;
        expect_error(e, HM_ENGINE_E_PROTOCOL, "duplicate peer link fails closed");
        e.fabric.peer_link[2] = HM_RDMA_LINKS;
        expect_error(e, HM_ENGINE_E_PROTOCOL, "out-of-range peer link fails closed");
        e.fabric.peer_link[2] = 1;
        {
            Rng rng(1u);
            check(sharded_sample_row_host(e, dummy.data(), L.sizes[0] - 1, L.offsets[0], sp, rng,
                                          nullptr) == HM_ENGINE_E_PROTOCOL,
                  "short local shard fails closed");
            check(sharded_sample_row_host(e, dummy.data(), L.sizes[0], L.offsets[0] + 32, sp, rng,
                                          nullptr) == HM_ENGINE_E_PROTOCOL,
                  "wrong shard offset fails closed");
        }
        e.cfg.rank = 3;
        expect_error(e, HM_ENGINE_E_PROTOCOL, "invalid rank fails closed");
        e.cfg.rank = 0;
        e.fabric.peer_link[2] = 0; // missing/duplicate peer must fail before exchange
        ShardedPendingQ q{};
        Rng rng(1u);
        uint32_t tok = 0;
        check(sharded_draft_sample_host(e, dummy.data(), L.sizes[0], L.offsets[0], sp, rng, q, &tok,
                                        nullptr) == HM_ENGINE_E_PROTOCOL,
              "draft missing peer fails closed");
        check(sharded_draft_sample_host(e, nullptr, L.sizes[0], L.offsets[0], sp, rng, q, &tok) ==
                  HM_ENGINE_E_PROTOCOL,
              "draft null local host fails closed");
        e.fabric.peer_link[2] = 1;
        ShardedSpecOutcome out{};
        check(sharded_spec_verify_host(e, dummy.data(), L.sizes[0], L.offsets[0], sp, q, 0, true,
                                       17u, rng, out) == HM_ENGINE_E_PROTOCOL,
              "verify missing q / bad idx fails closed");
        check(sharded_spec_verify_host(e, dummy.data(), L.sizes[0], L.offsets[0], sp, q, 0, true,
                                       kVocab, rng, out) == HM_ENGINE_E_PROTOCOL,
              "verify out-of-range draft fails closed");
    }

    // Transport error mapping with all three ranks participating.
    std::array<Engine, 3> engs{};
    std::array<FakeRdma, 3> fakes{};
    setup(engs, fakes);
    auto run3 = [&](auto fn) {
        std::thread a([&] { fn(1u); });
        std::thread b([&] { fn(2u); });
        fn(0u);
        a.join();
        b.join();
    };
    std::vector<float> all(kVocab, 0.5f);
    struct Inj {
        const char *name;
        hm_transport_status_t injected;
        hm_engine_status_t want_gather;
    };
    for (const auto &in : {Inj{"capacity", HM_TRANSPORT_E_CAPACITY, HM_ENGINE_E_CAPACITY},
                           Inj{"invalid", HM_TRANSPORT_E_INVALID, HM_ENGINE_E_PROTOCOL},
                           Inj{"tag", HM_TRANSPORT_E_RDMA_TAG_MISMATCH, HM_ENGINE_E_RDMA}}) {
        // Inline failure during filtered sample (collectives::exchange_inline maps any
        // transport failure to HM_ENGINE_E_RDMA).
        {
            g_fabric.reset();
            g_fabric.inject_inline = in.injected;
            std::array<hm_engine_status_t, 3> st{};
            std::array<uint64_t, 3> stt{};
            run3([&](uint32_t r) {
                Rng rng(5u);
                uint64_t before = rng.state;
                uint32_t tok = 0;
                SampleParams p{};
                p.temperature = 0.8f;
                p.top_k = 16;
                p.top_p = 1.0f;
                st[r] = sharded_sample_row_host(engs[r], all.data() + L.offsets[r], L.sizes[r],
                                                L.offsets[r], p, rng, &tok);
                stt[r] = (rng.state == before) ? 1ULL : 0ULL;
            });
            check(st[0] == HM_ENGINE_E_RDMA && st[1] == HM_ENGINE_E_RDMA &&
                      st[2] == HM_ENGINE_E_RDMA && stt[0] == 1 && stt[1] == 1 && stt[2] == 1,
                  std::string("inline transport error mapping: ") + in.name);
        }
        // Allgather failure during unfiltered sample (full gather fallback).
        {
            g_fabric.reset();
            g_fabric.inject_gather = in.injected;
            std::array<hm_engine_status_t, 3> st{};
            run3([&](uint32_t r) {
                Rng rng(5u);
                uint32_t tok = 0;
                SampleParams p{};
                p.temperature = 0.9f;
                p.top_p = 1.0f;
                st[r] = sharded_sample_row_host(engs[r], all.data() + L.offsets[r], L.sizes[r],
                                                L.offsets[r], p, rng, &tok);
            });
            check(st[0] == in.want_gather && st[1] == in.want_gather && st[2] == in.want_gather,
                  std::string("allgather transport error mapping: ") + in.name);
        }
    }
}

int main() {
    test_sample_row_adapter();
    test_draft_and_verify_adapter();
    test_missing_peers_and_failures();
    std::printf("REVIEW RDMA SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
