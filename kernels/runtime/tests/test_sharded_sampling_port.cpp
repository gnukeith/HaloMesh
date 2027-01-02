// Comprehensive host verification for the pre17 sharded sampling port:
//   1. Default legacy byte-exact mode (`HALOMESH_SHARDED_SAMPLING` unset / 0) vs
//      switchable candidate (`HALOMESH_SHARDED_SAMPLING=1`), invalid env fail-closed.
//   2. Actual upstream q / gather clipping across greedy, top-k (1..kVocab incl.
//      16 inline cap, 17 allgather, 37 fabric_parity, 4096 max exchange, 4097/5000
//      clipping fallback), top-p (peaked Higham, razor 2-hop chain, cold-tail gather),
//      joint top-k + top-p, full vocab (LocalLogits 6x cut), and underflow/subnormals.
//   3. Frozen LegacyDouble acceptance law parity vs opt-in ExactRational diagnostic.
//   4. Test-only dense-Q parity adapter across all 3 native ranks (reversed peer_link)
//      for Sparse, LocalLogits, and LocalProbs distributions without touching frozen
//      fabric_parity.cpp.
//   5. Explicit wrapped-RDMA wire accounting (per-rank payload vs 2-peer triangle egress).

#include "runtime_internal.hpp"
#include "sharded_q_parity_adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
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

static void check(bool ok, const std::string &label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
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

struct FakeRdma {
    uint32_t rank = 0;
    int peer_link[3]{-1, -1, -1};
};

struct WrapFabric3 {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    uint64_t gen = 0;

    uint32_t in_len[3]{};
    uint8_t in_buf[3][HM_RDMA_INLINE_MAX_BYTES]{};

    std::array<std::vector<uint8_t>, 3> ag_src{};
    size_t ag_off[3][3]{};
    size_t ag_len[3][3]{};

    uint64_t inline_calls[3]{};
    uint64_t inline_egress_bytes[3]{};
    uint64_t allgather_calls[3]{};
    uint64_t allgather_payload_bytes[3]{};
    uint64_t allgather_egress_bytes[3]{};

    void reset_counts() {
        for (int r = 0; r < 3; ++r) {
            inline_calls[r] = inline_egress_bytes[r] = 0;
            allgather_calls[r] = allgather_payload_bytes[r] = allgather_egress_bytes[r] = 0;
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

static WrapFabric3 g_fab;

extern "C" {

hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(hm_rdma_engine_t *eng,
                                                            hm_rdma_inline_exchange_t *ex,
                                                            uint64_t /*timeout_ns*/) {
    if (!eng || !ex || !ex->length || ex->length > HM_RDMA_INLINE_MAX_BYTES)
        return HM_TRANSPORT_E_INVALID;
    auto *f = reinterpret_cast<FakeRdma *>(eng);
    const uint32_t r = f->rank;
    std::unique_lock<std::mutex> lk(g_fab.mu);
    ++g_fab.inline_calls[r];
    g_fab.inline_egress_bytes[r] += uint64_t(ex->length) * HM_RDMA_LINKS;
    g_fab.in_len[r] = ex->length;
    std::memcpy(g_fab.in_buf[r], ex->local, ex->length);
    g_fab.barrier_locked(lk);
    const bool same = (g_fab.in_len[0] == g_fab.in_len[1] && g_fab.in_len[1] == g_fab.in_len[2]);
    if (same) {
        for (uint32_t peer = 0; peer < 3u; ++peer) {
            if (peer == r) continue;
            const int link = f->peer_link[peer];
            std::memcpy(ex->peer[link], g_fab.in_buf[peer], ex->length);
        }
    }
    g_fab.barrier_locked(lk);
    return same ? HM_TRANSPORT_OK : HM_TRANSPORT_E_INVALID;
}

hm_transport_status_t __wrap_hm_rdma_allgather_bytes(
    hm_rdma_engine_t *eng, uint32_t /*slot*/, const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
    const size_t rank_bytes[HM_RDMA_WORLD_SIZE], const void *local_src, void *full_dst) {
    if (!eng || !rank_offsets || !rank_bytes || !full_dst) return HM_TRANSPORT_E_INVALID;
    auto *f = reinterpret_cast<FakeRdma *>(eng);
    const uint32_t r = f->rank;
    std::unique_lock<std::mutex> lk(g_fab.mu);
    ++g_fab.allgather_calls[r];
    g_fab.allgather_payload_bytes[r] += rank_bytes[r];
    const uint64_t total = uint64_t(rank_bytes[0]) + rank_bytes[1] + rank_bytes[2];
    if (total > 0u) {
        const uint64_t per_peer = rank_bytes[r] > 0u ? uint64_t(rank_bytes[r]) : 64u;
        g_fab.allgather_egress_bytes[r] += per_peer * HM_RDMA_LINKS;
    }
    for (int i = 0; i < 3; ++i) {
        g_fab.ag_off[r][i] = rank_offsets[i];
        g_fab.ag_len[r][i] = rank_bytes[i];
    }
    g_fab.ag_src[r].resize(rank_bytes[r]);
    if (rank_bytes[r] > 0) std::memcpy(g_fab.ag_src[r].data(), local_src, rank_bytes[r]);
    g_fab.barrier_locked(lk);
    bool match = true;
    for (int i = 0; i < 3; ++i) {
        if (g_fab.ag_off[0][i] != g_fab.ag_off[1][i] ||
            g_fab.ag_off[1][i] != g_fab.ag_off[2][i] ||
            g_fab.ag_len[0][i] != g_fab.ag_len[1][i] ||
            g_fab.ag_len[1][i] != g_fab.ag_len[2][i])
            match = false;
    }
    if (match) {
        auto *dst = static_cast<uint8_t *>(full_dst);
        for (int i = 0; i < 3; ++i) {
            if (g_fab.ag_len[0][i] > 0)
                std::memcpy(dst + g_fab.ag_off[0][i], g_fab.ag_src[i].data(), g_fab.ag_len[0][i]);
        }
    }
    g_fab.barrier_locked(lk);
    return match ? HM_TRANSPORT_OK : HM_TRANSPORT_E_INVALID;
}

} // extern "C"

static void init_cluster(std::array<Engine, 3> &engs, std::array<FakeRdma, 3> &fakes,
                         bool sharded_mode) {
    // Non-uniform peer_link mapping (rank 1 reversed) to verify native rank remapping.
    const int links[3][3] = {
        {-1, 0, 1},
        {1, -1, 0},
        {0, 1, -1},
    };
    for (uint32_t r = 0; r < 3u; ++r) {
        engs[r].cfg.rank = r;
        engs[r].sharded_sampling = sharded_mode;
        engs[r].fabric.connected = true;
        engs[r].fabric.node_id = r;
        fakes[r].rank = r;
        for (int p = 0; p < 3; ++p) {
            engs[r].fabric.peer_link[p] = links[r][p];
            fakes[r].peer_link[p] = links[r][p];
        }
        engs[r].fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&fakes[r]);
    }
}

template <class Fn> static void run3(Fn fn) {
    std::thread t1([&] { fn(1u); });
    std::thread t2([&] { fn(2u); });
    fn(0u);
    t1.join();
    t2.join();
}

static std::vector<float> make_peaked(uint64_t seed, int hot_n, float peak, float base) {
    std::vector<float> v(kVocab, base);
    Rng gen(seed);
    for (int i = 0; i < kVocab; ++i) v[size_t(i)] = base - float(gen.uniform01() * 8.0);
    for (int k = 0; k < hot_n; ++k) {
        const uint32_t idx = uint32_t(gen.next() % uint64_t(kVocab));
        v[idx] = peak - float(k) * 0.25f;
    }
    // Cross-shard ties at exact 43,104 and 86,208 boundaries.
    v[43103] = peak - 0.5f;
    v[43104] = peak - 0.5f;
    v[86207] = peak - 0.5f;
    v[86208] = peak - 0.5f;
    return v;
}

static void test_switch_and_legacy_default() {
    const char *name = "HALOMESH_SHARDED_SAMPLING";
    const char *old = std::getenv(name);
    const std::optional<std::string> saved = old ? std::optional<std::string>(old) : std::nullopt;

    Engine e{};
    check(!e.sharded_sampling, "Engine defaults sharded_sampling=false");
    check(unsetenv(name) == 0 && runtime_options(e) && !e.sharded_sampling,
          "unset HALOMESH_SHARDED_SAMPLING keeps legacy default false");
    check(setenv(name, "0", 1) == 0 && runtime_options(e) && !e.sharded_sampling,
          "HALOMESH_SHARDED_SAMPLING=0 keeps legacy default false");
    check(setenv(name, "1", 1) == 0 && runtime_options(e) && e.sharded_sampling,
          "HALOMESH_SHARDED_SAMPLING=1 enables switchable sharded candidate");
    for (const char *bad : {"", "2", "-1", "true", "0x1", "1 "}) {
        check(setenv(name, bad, 1) == 0 && !runtime_options(e),
              std::string("invalid HALOMESH_SHARDED_SAMPLING fails closed: ") + bad);
    }
    check(unsetenv(name) == 0, "unsetenv restore");
    if (saved) check(setenv(name, saved->c_str(), 1) == 0, "restore prior env");

    // Verify plan_drafts honors legacy reserve when OFF and compact reserve when ON.
    for (bool sharded : {false, true}) {
        Engine eng{};
        eng.cfg.rank = 0;
        eng.dspark_k = 5;
        eng.adaptive = false;
        eng.sharded_sampling = sharded;

        SeqState seq{};
        seq.seq_id = 11;
        seq.slot = 2;
        seq.processed = 8;
        seq.sp.temperature = 0.75f;
        seq.sp.top_k = 37;
        seq.sp.top_p = 0.95f;
        seq.sp.flags = 1u;
        eng.slot_seq.resize(kMaxSeqSlots, nullptr);
        eng.slot_seq[2] = &seq;

        DraftRequest req{&seq, 42u};
        DraftBatch batch{};
        check(plan_drafts(eng, {&req, 1}, 1, batch) == HM_ENGINE_OK && batch.rows == 5,
              std::string("plan_drafts succeeds sharded=") + (sharded ? "1" : "0"));
        if (!sharded) {
            check(seq.pending_q_probs.capacity() >= size_t(5) * kVocab &&
                      seq.pending_q_sharded.empty(),
                  "legacy default plan_drafts preserves dense pending_q_probs reservation");
        } else {
            check(seq.pending_q_probs.empty() && seq.pending_q_probs.capacity() == 0 &&
                      seq.pending_q_sharded.dists.capacity() >= 5,
                  "sharded candidate plan_drafts allocates 0 B pending_q_probs and reserves compact Q");
        }
    }
}

static void test_upstream_clipping_and_underflow() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "ShardLayout build");
    std::array<Engine, 3> engs{};
    std::array<FakeRdma, 3> fakes{};
    init_cluster(engs, fakes, true);

    // 1. Greedy edge cases: boundary ties, signed zero, -Inf, and NaN gather fallback.
    {
        std::vector<float> v_ties(kVocab, -10.f);
        v_ties[43103] = 5.0f;
        v_ties[43104] = 5.0f;
        v_ties[86208] = 5.0f;

        std::vector<float> v_negzero(kVocab, -1.f);
        v_negzero[43103] = -0.0f;
        v_negzero[43104] = +0.0f;

        std::vector<float> v_neginf(kVocab, -std::numeric_limits<float>::infinity());
        v_neginf[86208] = -1e30f;

        std::vector<float> v_nan(kVocab, 0.f);
        v_nan[0] = std::numeric_limits<float>::quiet_NaN();
        v_nan[50000] = 10.f;

        const std::pair<const char *, const std::vector<float> *> gcases[] = {
            {"greedy_boundary_ties", &v_ties},
            {"greedy_signed_zero", &v_negzero},
            {"greedy_neginf", &v_neginf},
            {"greedy_nan_fallback", &v_nan},
        };
        for (const auto &[label, vp] : gcases) {
            SampleParams sp{};
            sp.temperature = 0.0f;
            Rng ref_rng(123u);
            const uint32_t ref_tok = sample_logits(vp->data(), kVocab, 0.f, 0u, 1.f, ref_rng);
            std::vector<double> ref_dist;
            build_distribution(vp->data(), kVocab, 0.f, 0u, 1.f, ref_dist);

            g_fab.reset_counts();
            std::array<uint32_t, 3> got_tok{};
            std::array<ShardedPendingQ, 3> pq{};
            std::array<std::vector<double>, 3> recon{};
            std::array<ShardWireStats, 3> ws{};
            std::array<hm_engine_status_t, 3> sts{};
            run3([&](uint32_t r) {
                Rng rng(123u);
                sts[r] = sharded_sample_row_host(engs[r], vp->data() + L.offsets[r], L.sizes[r],
                                                 L.offsets[r], sp, rng, &got_tok[r], &ws[r]);
                if (sts[r] == HM_ENGINE_OK) {
                    Rng drng(123u);
                    uint32_t dtok = 0;
                    sts[r] = sharded_draft_sample_host(engs[r], vp->data() + L.offsets[r],
                                                       L.sizes[r], L.offsets[r], sp, drng, pq[r],
                                                       &dtok, &ws[r]);
                    if (sts[r] == HM_ENGINE_OK && dtok != ref_tok) sts[r] = HM_ENGINE_E_PROTOCOL;
                }
                if (sts[r] == HM_ENGINE_OK)
                    sts[r] = test_adapter::reconstruct_dense_q_row(engs[r], pq[r].dists[0],
                                                                   recon[r]);
            });
            check(sts[0] == HM_ENGINE_OK && sts[1] == HM_ENGINE_OK && sts[2] == HM_ENGINE_OK &&
                      got_tok[0] == ref_tok && got_tok[1] == ref_tok && got_tok[2] == ref_tok,
                  std::string(label) + " exact token parity");
            for (uint32_t r = 0; r < 3u; ++r) {
                auto diff = test_adapter::compare_reconstructed_q_bitexact(ref_dist, recon[r]);
                check(diff.exact, std::string(label) + " rank " + std::to_string(r) +
                                      " adapter Q bit-exact");
            }
            if (std::string(label) == "greedy_nan_fallback") {
                check(ws[0].full_gather_fallbacks >= 1u,
                      "greedy_nan_fallback triggers explicit gather fallback");
            } else {
                check(ws[0].full_gather_fallbacks == 0u && g_fab.allgather_calls[0] == 0u,
                      std::string(label) + " zero full gather");
            }
        }
    }

    // 2. Upstream q/gather clipping across top_k, top_p, joint, full vocab, and underflow.
    auto v_peaked = make_peaked(0x101u, 32, 14.0f, -25.0f);
    std::vector<float> v_flat(kVocab, 0.0f);
    for (int i = 0; i < kVocab; ++i) v_flat[size_t(i)] = -0.001f * float(i % 97);

    // Joint top_k > 4096 + top_p clipping witness (regression for fix-01).
    std::vector<float> v_large_topk(kVocab, -18.1f);
    for (int i = 0; i < 10; ++i) v_large_topk[size_t(i) * 1000u] = 0.0f;

    // Extreme underflow + subnormal binary64 probability support.
    std::vector<float> v_underflow(kVocab, -1000.0f);
    v_underflow[5] = 0.0f;
    v_underflow[43104] = -715.0f;  // exp(-715) is a positive subnormal binary64!
    v_underflow[86208] = -740.0f;  // exp(-740) is a deeper positive subnormal binary64!
    v_underflow[100000] = -800.0f; // exp(-800) == 0.0 (complete underflow)

    // Razor top_p boundary forcing the 2-hop exact ID-order sum_all chain.
    std::vector<float> v_razor(kVocab, -25.0f);
    v_razor[10] = 0.0f;
    v_razor[50000] = 0.0f;
    v_razor[90000] = -18.5f; // nonzero tail below hot_cut

    struct PolicyCase {
        const char *name;
        const std::vector<float> *logits;
        float temp;
        uint32_t top_k;
        float top_p;
        bool expect_full_gather;
        ShardedDist::Kind expect_kind;
    };
    const PolicyCase pcases[] = {
        {"topk_1_inline", &v_peaked, 0.8f, 1u, 1.0f, false, ShardedDist::Kind::Sparse},
        {"topk_16_inline_cap", &v_peaked, 0.8f, 16u, 1.0f, false, ShardedDist::Kind::Sparse},
        {"topk_17_allgather", &v_peaked, 0.8f, 17u, 1.0f, false, ShardedDist::Kind::Sparse},
        {"fabric_parity_mode1_k37_p95", &v_peaked, 0.75f, 37u, 0.95f, false,
         ShardedDist::Kind::Sparse},
        {"topk_4096_max_exchange", &v_peaked, 0.9f, 4096u, 1.0f, false, ShardedDist::Kind::Sparse},
        {"topk_4097_clip_fallback", &v_flat, 1.0f, 4097u, 1.0f, true,
         ShardedDist::Kind::LocalProbs},
        {"topk_5000_joint_topp_fix01", &v_large_topk, 1.0f, 5000u, 0.09999f, true,
         ShardedDist::Kind::Sparse},
        {"topk_vocab_minus1_clip", &v_flat, 1.0f, uint32_t(kVocab - 1), 1.0f, true,
         ShardedDist::Kind::LocalProbs},
        {"pure_topp_peaked_higham", &v_peaked, 0.75f, 0u, 0.95f, false, ShardedDist::Kind::Sparse},
        {"pure_topp_razor_chain", &v_razor, 1.0f, 0u, 0.5f, false, ShardedDist::Kind::Sparse},
        {"pure_topp_flat_cold_fallback", &v_flat, 1.0f, 0u, 0.95f, true,
         ShardedDist::Kind::LocalProbs},
        {"fabric_parity_mode2_full_vocab", &v_peaked, 0.75f, 0u, 1.0f, false,
         ShardedDist::Kind::LocalLogits},
        {"underflow_full_vocab_subnormal", &v_underflow, 1.0f, 0u, 1.0f, false,
         ShardedDist::Kind::LocalLogits},
        {"underflow_topk_4_subnormal", &v_underflow, 1.0f, 4u, 1.0f, false,
         ShardedDist::Kind::Sparse},
        {"underflow_topp_tiny", &v_underflow, 1.0f, 0u, 1e-30f, false, ShardedDist::Kind::Sparse},
        {"underflow_topp_near1", &v_underflow, 1.0f, 0u, std::nextafter(1.0f, 0.0f), false,
         ShardedDist::Kind::Sparse},
    };

    for (size_t ci = 0; ci < sizeof(pcases) / sizeof(pcases[0]); ++ci) {
        const auto &pc = pcases[ci];
        SampleParams sp{};
        sp.temperature = pc.temp;
        sp.top_k = pc.top_k;
        sp.top_p = pc.top_p;

        // Reference unsharded math.cpp outputs.
        Rng ref_s_rng(0x5000u + ci);
        const uint32_t ref_s_tok =
            sample_logits(pc.logits->data(), kVocab, sp.temperature, sp.top_k, sp.top_p, ref_s_rng);
        std::vector<double> ref_dist;
        build_distribution(pc.logits->data(), kVocab, sp.temperature, sp.top_k, sp.top_p, ref_dist);
        Rng ref_d_rng(0x6000u + ci);
        const uint32_t ref_d_tok = sample_distribution(ref_dist, ref_d_rng);

        // Sharded sample_row_host + draft_sample_host + test-only dense Q reconstruction.
        g_fab.reset_counts();
        std::array<uint32_t, 3> sh_s_tok{}, sh_d_tok{};
        std::array<uint64_t, 3> sh_s_state{}, sh_d_state{};
        std::array<ShardedPendingQ, 3> pq{};
        std::array<ShardWireStats, 3> ws_s{}, ws_d{};
        std::array<hm_engine_status_t, 3> sts{};
        std::array<std::vector<double>, 3> recon{};

        run3([&](uint32_t r) {
            Rng srng(0x5000u + ci);
            sts[r] = sharded_sample_row_host(engs[r], pc.logits->data() + L.offsets[r], L.sizes[r],
                                             L.offsets[r], sp, srng, &sh_s_tok[r], &ws_s[r]);
            sh_s_state[r] = srng.state;
            if (sts[r] == HM_ENGINE_OK) sts[r] = agree_token(engs[r], sh_s_tok[r]);
            if (sts[r] == HM_ENGINE_OK) {
                Rng drng(0x6000u + ci);
                sts[r] = sharded_draft_sample_host(engs[r], pc.logits->data() + L.offsets[r],
                                                   L.sizes[r], L.offsets[r], sp, drng, pq[r],
                                                   &sh_d_tok[r], &ws_d[r]);
                sh_d_state[r] = drng.state;
            }
            if (sts[r] == HM_ENGINE_OK) {
                SeqState tmp_seq{};
                tmp_seq.pending_q_sharded = pq[r];
                sts[r] = test_adapter::reconstruct_dense_pending_q(engs[r], tmp_seq, recon[r]);
            }
        });

        const std::string tag(pc.name);
        check(sts[0] == HM_ENGINE_OK && sts[1] == HM_ENGINE_OK && sts[2] == HM_ENGINE_OK,
              tag + ": 3-rank execution ok");
        check(sh_s_tok[0] == ref_s_tok && sh_s_tok[1] == ref_s_tok && sh_s_tok[2] == ref_s_tok &&
                  sh_s_state[0] == ref_s_rng.state && sh_s_state[1] == ref_s_rng.state &&
                  sh_s_state[2] == ref_s_rng.state,
              tag + ": sample_logits 0-bit token + RNG parity");
        check(sh_d_tok[0] == ref_d_tok && sh_d_tok[1] == ref_d_tok && sh_d_tok[2] == ref_d_tok &&
                  sh_d_state[0] == ref_d_rng.state && sh_d_state[1] == ref_d_rng.state &&
                  sh_d_state[2] == ref_d_rng.state,
              tag + ": draft build+sample 0-bit token + RNG parity");
        check(pq[0].dists[0].kind == pc.expect_kind, tag + ": expected compact ShardedDist kind");
        check((ws_d[0].full_gather_fallbacks > 0u) == pc.expect_full_gather,
              tag + ": gather clipping / fallback trigger matches expectation");
        check(pq[0].memory_bytes() < size_t(kVocab) * sizeof(double),
              tag + ": compact Q strictly smaller than legacy dense pending_q_probs");
        for (uint32_t r = 0; r < 3u; ++r) {
            auto diff = test_adapter::compare_reconstructed_q_bitexact(ref_dist, recon[r]);
            check(diff.exact, tag + ": rank " + std::to_string(r) + " reconstructed dense Q bit-exact");
        }
        if (tag == "fabric_parity_mode1_k37_p95" || tag == "fabric_parity_mode2_full_vocab" ||
            tag == "topk_4097_clip_fallback") {
            const uint64_t cluster_in_egress =
                ws_d[0].inline_egress_bytes + ws_d[1].inline_egress_bytes + ws_d[2].inline_egress_bytes;
            const uint64_t cluster_ag_egress = ws_d[0].allgather_egress_bytes +
                                               ws_d[1].allgather_egress_bytes +
                                               ws_d[2].allgather_egress_bytes;
            std::printf(
                "WIRE_ORACLE_AUDIT %s (wrapped_rdma_host_oracle): rank0_Q=%zu B "
                "rank0_in_payload=%llu B rank0_in_egress=%llu B cluster_in_egress=%llu B "
                "rank0_ag_payload=%llu B rank0_ag_egress=%llu B cluster_ag_egress=%llu B "
                "fallbacks=%llu\n",
                tag.c_str(), pq[0].memory_bytes(),
                static_cast<unsigned long long>(ws_d[0].inline_bytes),
                static_cast<unsigned long long>(ws_d[0].inline_egress_bytes),
                static_cast<unsigned long long>(cluster_in_egress),
                static_cast<unsigned long long>(ws_d[0].allgather_bytes),
                static_cast<unsigned long long>(ws_d[0].allgather_egress_bytes),
                static_cast<unsigned long long>(cluster_ag_egress),
                static_cast<unsigned long long>(ws_d[0].full_gather_fallbacks));
        }
    }
}

static void test_frozen_legacy_accept_and_verify_cycle() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "ShardLayout build");
    std::array<Engine, 3> engs{};
    std::array<FakeRdma, 3> fakes{};
    init_cluster(engs, fakes, true);

    // 1. Subnormal witness: p = 2^-1074, q = 3*2^-1074, u = floor(2^53/3)/2^53.
    //    Frozen LegacyDouble MUST reject (matching pre17 forward.cpp:1983);
    //    opt-in ExactRational accepts.
    {
        const double p = std::ldexp(1.0, -1074);
        const double q = 3.0 * std::ldexp(1.0, -1074);
        const uint64_t k53 = (uint64_t(1) << 53) / 3u;
        const double u = double(k53) * 0x1.0p-53;
        check(!(u * q < p), "frozen LegacyDouble rejects subnormal witness");
        check(spec_accept_exact(u, q, p), "opt-in ExactRational accepts subnormal witness");

        struct DummyTr final : ShardTransport {
            DummyTr() { rank = 0u; }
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
        ShardedDist pd{}, qd{};
        pd.kind = qd.kind = ShardedDist::Kind::Sparse;
        pd.vocab = qd.vocab = kVocab;
        pd.sparse = {{0u, p}};
        qd.sparse = {{0u, q}};

        Rng r_def = rng_with_uniform(k53);
        Rng r_exp = rng_with_uniform(k53);
        (void)r_exp.uniform01();
        ShardedSpecOutcome out_def{};
        const auto st_def = sharded_spec_verify_row(tr, pd, &qd, true, 0u, r_def, out_def);
        check(st_def == HM_ENGINE_E_PROTOCOL && r_def.state == r_exp.state,
              "sharded_spec_verify_row default uses frozen LegacyDouble (rejects + 1 draw)");

        Rng r_ex = rng_with_uniform(k53);
        ShardedSpecOutcome out_ex{};
        const auto st_ex = sharded_spec_verify_row(tr, pd, &qd, true, 0u, r_ex, out_ex,
                                                   SpecAcceptRule::ExactRational);
        check(st_ex == HM_ENGINE_OK && out_ex.kind == ShardedSpecOutcome::Kind::Accept &&
                  out_ex.token == 0u,
              "explicit ExactRational remains opt-in diagnostic");
    }

    // 2. End-to-end K=5 draft -> verify -> residual/bonus cycle across all 3 ranks
    //    for filtered (fabric_parity mode 1), unfiltered (mode 2), and dense fallback (k=4097).
    struct CycleCfg {
        const char *name;
        uint32_t top_k;
        float top_p;
        bool flat;
    };
    const CycleCfg ccfgs[] = {
        {"mode1_k37_p95", 37u, 0.95f, false},
        {"mode2_full_vocab", 0u, 1.0f, false},
        {"clip_k4097_fallback", 4097u, 1.0f, true},
    };
    for (size_t ci = 0; ci < sizeof(ccfgs) / sizeof(ccfgs[0]); ++ci) {
        const auto &cc = ccfgs[ci];
        SampleParams sp{};
        sp.temperature = 0.75f;
        sp.top_k = cc.top_k;
        sp.top_p = cc.top_p;
        const uint32_t K = 5;
        std::vector<std::vector<float>> q_rows(K), p_rows(K + 1);
        for (uint32_t i = 0; i < K; ++i)
            q_rows[i] = cc.flat ? make_peaked(0x3100u + ci * 16 + i, 5000, 1.0f, -0.5f)
                                : make_peaked(0x3100u + ci * 16 + i, 24, 12.0f, -15.0f);
        for (uint32_t i = 0; i <= K; ++i)
            p_rows[i] = cc.flat ? make_peaked(0x4100u + ci * 16 + i, 5000, 1.0f, -0.5f)
                                : make_peaked(0x4100u + ci * 16 + i, 24, 12.0f, -15.0f);

        // Frozen legacy pre17 reference (u * qd < p_probs[d]).
        std::vector<double> ref_dense_q;
        std::vector<uint32_t> ref_drafts(K);
        for (uint32_t i = 0; i < K; ++i) {
            std::vector<double> q;
            build_distribution(q_rows[i].data(), kVocab, sp.temperature, sp.top_k, sp.top_p, q);
            ref_dense_q.insert(ref_dense_q.end(), q.begin(), q.end());
            Rng drng(0x7777u + ci * 16 + i);
            ref_drafts[i] = sample_distribution(q, drng);
        }
        std::vector<uint32_t> ref_emitted;
        for (uint32_t r = 0; r <= K; ++r) {
            std::vector<double> p;
            build_distribution(p_rows[r].data(), kVocab, sp.temperature, sp.top_k, sp.top_p, p);
            Rng vrng(0x8888u + ci * 16 + r);
            if (r < K) {
                const uint32_t d = ref_drafts[r];
                const double *qp = &ref_dense_q[size_t(r) * kVocab];
                const double u = vrng.uniform01();
                if (u * qp[d] < p[d]) {
                    ref_emitted.push_back(d);
                    continue;
                }
                std::vector<double> res(kVocab, 0.0);
                for (int t = 0; t < kVocab; ++t)
                    res[size_t(t)] = p[size_t(t)] > qp[size_t(t)] ? p[size_t(t)] - qp[size_t(t)] : 0.0;
                ref_emitted.push_back(sample_distribution(res, vrng));
                break;
            }
            ref_emitted.push_back(sample_distribution(p, vrng));
        }

        // Sharded 3-rank candidate through RdmaShardTransport + test-only dense Q adapter.
        std::array<SeqState, 3> seqs{};
        std::array<std::vector<uint32_t>, 3> sh_drafts{}, sh_emitted{};
        std::array<std::vector<double>, 3> recon_q{};
        std::array<hm_engine_status_t, 3> sts{};
        run3([&](uint32_t r) {
            sh_drafts[r].resize(K);
            for (uint32_t i = 0; i < K; ++i) {
                Rng drng(0x7777u + ci * 16 + i);
                sts[r] = sharded_draft_sample_host(engs[r], q_rows[i].data() + L.offsets[r],
                                                   L.sizes[r], L.offsets[r], sp, drng,
                                                   seqs[r].pending_q_sharded, &sh_drafts[r][i]);
                if (sts[r] != HM_ENGINE_OK) return;
            }
            sts[r] = test_adapter::reconstruct_dense_pending_q(engs[r], seqs[r], recon_q[r]);
            if (sts[r] != HM_ENGINE_OK) return;
            for (uint32_t row = 0; row <= K; ++row) {
                Rng vrng(0x8888u + ci * 16 + row);
                ShardedSpecOutcome out{};
                const bool is_draft = (row < K);
                const uint32_t d = is_draft ? sh_drafts[r][row] : 0u;
                sts[r] = sharded_spec_verify_host(engs[r], p_rows[row].data() + L.offsets[r],
                                                  L.sizes[r], L.offsets[r], sp,
                                                  seqs[r].pending_q_sharded, row, is_draft, d,
                                                  vrng, out);
                if (sts[r] != HM_ENGINE_OK) return;
                sh_emitted[r].push_back(out.token);
                if (out.kind == ShardedSpecOutcome::Kind::Residual) break;
            }
        });

        const std::string tag(cc.name);
        check(sts[0] == HM_ENGINE_OK && sts[1] == HM_ENGINE_OK && sts[2] == HM_ENGINE_OK,
              tag + ": K=5 cycle ok");
        check(sh_drafts[0] == ref_drafts && sh_drafts[1] == ref_drafts &&
                  sh_drafts[2] == ref_drafts,
              tag + ": K=5 draft tokens bit-exact");
        check(sh_emitted[0] == ref_emitted && sh_emitted[1] == ref_emitted &&
                  sh_emitted[2] == ref_emitted,
              tag + ": K=5 verify emitted tokens bit-exact (LegacyDouble)");
        for (uint32_t r = 0; r < 3u; ++r) {
            auto diff = test_adapter::compare_reconstructed_q_bitexact(ref_dense_q, recon_q[r]);
            check(diff.exact && seqs[r].pending_q_probs.empty(),
                  tag + ": rank " + std::to_string(r) +
                      " reconstructed K*kVocab Q matches legacy bit-for-bit with 0 B pending_q_probs");
        }
    }
}

int main() {
    test_switch_and_legacy_default();
    test_upstream_clipping_and_underflow();
    test_frozen_legacy_accept_and_verify_cycle();
    std::printf("SHARDED SAMPLING PORT SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
