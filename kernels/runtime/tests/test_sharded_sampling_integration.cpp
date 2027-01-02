// Host integration test for Slice 4: exercises the real RdmaShardTransport in
// sharded_sampling_rdma.cpp, real collectives.cpp::exchange_inline, real spec.cpp::plan_drafts
// & spec_verify_mode, and linker-wrapped hm_rdma_engine_exchange_inline / hm_rdma_allgather_bytes
// across 3 concurrent ranks (including non-trivial reversed peer_link mappings).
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

static void check(bool ok, const std::string &label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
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
    uint64_t allgather_calls[3]{};
    uint64_t allgather_bytes[3]{};

    void reset_counts() {
        for (int r = 0; r < 3; ++r) inline_calls[r] = allgather_calls[r] = allgather_bytes[r] = 0;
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
    g_fab.allgather_bytes[r] += rank_bytes[r];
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

static std::vector<float> make_logits(uint64_t seed, int hot_n, float peak, float base) {
    std::vector<float> v(kVocab, base);
    uint64_t s = seed ? seed : 1ULL;
    auto nxt = [&]() -> uint64_t {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    for (int i = 0; i < kVocab; ++i) v[size_t(i)] = base - float(nxt() & 1023u) * 0.01f;
    for (int k = 0; k < hot_n; ++k) {
        uint32_t idx = uint32_t(nxt() % uint64_t(kVocab));
        v[idx] = peak - float(k) * 0.35f;
    }
    // Cross-shard ties at exact 43,104 and 86,208 boundaries.
    v[43103] = peak - 0.5f;
    v[43104] = peak - 0.5f;
    v[86207] = peak - 0.5f;
    v[86208] = peak - 0.5f;
    return v;
}

static void init_cluster(std::array<Engine, 3> &engs, std::array<FakeRdma, 3> &fakes) {
    // Use non-uniform peer_link permutations (rank 1 reversed) to verify link remapping!
    const int links[3][3] = {
        {-1, 0, 1},
        {1, -1, 0},
        {0, 1, -1},
    };
    for (uint32_t r = 0; r < 3u; ++r) {
        engs[r].cfg.rank = r;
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

static void test_plan_drafts_and_spec_verify_mode() {
    Engine e{};
    e.cfg.rank = 0;
    e.dspark_k = 5;
    e.adaptive = false;

    SeqState seq{};
    seq.seq_id = 7;
    seq.slot = 3;
    seq.processed = 12;
    seq.sp.temperature = 0.8f;
    seq.sp.top_k = 40;
    seq.sp.top_p = 0.95f;
    seq.sp.flags = 1u;
    seq.pending_q_probs.push_back(0.5);
    seq.pending_q_sharded.dists.push_back(ShardedDist{});
    e.slot_seq.resize(kMaxSeqSlots, nullptr);
    e.slot_seq[3] = &seq;

    DraftRequest req{&seq, 100u};
    DraftBatch batch{};
    check(plan_drafts(e, {&req, 1}, 1, batch) == HM_ENGINE_OK, "plan_drafts succeeds");
    check(batch.size == 1 && batch.rows == 5, "plan_drafts grants 5 drafts");
    check(seq.pending_q_probs.empty() && seq.pending_q_probs.capacity() <= 1,
          "plan_drafts does not reserve redundant K*kVocab pending_q_probs");
    check(seq.pending_q_sharded.empty() && seq.pending_q_sharded.dists.capacity() >= 5,
          "plan_drafts reserves compact pending_q_sharded");

    // Verify both 4-arg legacy and 5-arg sharded spec_verify_mode overloads.
    SampleParams sp{};
    sp.temperature = 0.7f;
    check(spec_verify_mode(sp, false, 0, 5, 6) == SpecVerifyMode::Lossless,
          "5-arg spec_verify_mode accepts 5 sharded Q rows with 0 legacy pending_q_probs");
    check(spec_verify_mode(sp, false, 0, 4, 6) == SpecVerifyMode::Missing,
          "5-arg spec_verify_mode rejects 4 sharded Q rows for 6 verify rows");
    check(spec_verify_mode(sp, false, size_t(5) * kVocab, 0, 6) == SpecVerifyMode::Lossless,
          "5-arg spec_verify_mode still accepts legacy pending_q_probs");
    check(spec_verify_mode(sp, false, size_t(5) * kVocab - 1, 6) == SpecVerifyMode::Missing,
          "4-arg legacy spec_verify_mode unchanged");
    check(spec_verify_mode(sp, false, size_t(5) * kVocab, 6) == SpecVerifyMode::Lossless,
          "4-arg legacy spec_verify_mode passes");
}

static void test_rdma_adapter_end_to_end() {
    ShardLayout layout{};
    check(ShardLayout::build(kVocab, layout), "ShardLayout build");
    std::array<Engine, 3> engs{};
    std::array<FakeRdma, 3> fakes{};
    init_cluster(engs, fakes);

    auto run3 = [&](auto fn) {
        std::thread t1([&] { fn(1u); });
        std::thread t2([&] { fn(2u); });
        fn(0u);
        t1.join();
        t2.join();
    };

    // 1. sharded_sample_row_host + agree_token over wrapped RDMA transport.
    struct Case {
        const char *name;
        float temp;
        uint32_t top_k;
        float top_p;
        int hot_n;
    };
    const Case cases[] = {
        {"topk_16_inline", 0.8f, 16u, 1.0f, 32},
        {"topk_40_topp_95", 0.7f, 40u, 0.95f, 64},
        {"pure_topp_90", 0.9f, 0u, 0.90f, 12},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto &c = cases[ci];
        auto logits = make_logits(0x700u + ci, c.hot_n, 14.0f, -25.0f);
        SampleParams sp{};
        sp.temperature = c.temp;
        sp.top_k = c.top_k;
        sp.top_p = c.top_p;

        Rng ref_rng(0xabc123ULL + ci);
        uint32_t ref_tok = sample_logits(logits.data(), kVocab, sp.temperature, sp.top_k, sp.top_p,
                                         ref_rng);

        g_fab.reset_counts();
        std::array<uint32_t, 3> got_tok{};
        std::array<uint64_t, 3> got_rng{};
        std::array<hm_engine_status_t, 3> sts{};
        std::array<ShardWireStats, 3> ws{};
        run3([&](uint32_t r) {
            Rng rng(0xabc123ULL + ci);
            sts[r] = sharded_sample_row_host(engs[r], logits.data() + layout.offsets[r],
                                             layout.sizes[r], layout.offsets[r], sp, rng,
                                             &got_tok[r], &ws[r]);
            if (sts[r] == HM_ENGINE_OK) sts[r] = agree_token(engs[r], got_tok[r]);
            got_rng[r] = rng.state;
        });
        check(sts[0] == HM_ENGINE_OK && sts[1] == HM_ENGINE_OK && sts[2] == HM_ENGINE_OK,
              std::string("sharded_sample_row_host + agree_token ok: ") + c.name);
        check(got_tok[0] == ref_tok && got_tok[1] == ref_tok && got_tok[2] == ref_tok,
              std::string("sharded_sample_row_host 0-bit token parity: ") + c.name);
        check(got_rng[0] == ref_rng.state && got_rng[1] == ref_rng.state &&
                  got_rng[2] == ref_rng.state,
              std::string("sharded_sample_row_host 0-bit RNG parity: ") + c.name);
        check(ws[0].full_gather_fallbacks == 0 && g_fab.allgather_bytes[0] < 1024u,
              std::string("sharded_sample_row_host avoids full gather: ") + c.name);
    }

    // 2. Full speculative draft -> verify -> bonus cycle using sharded_draft_sample_host
    //    and sharded_spec_verify_host with ZERO pending_q_probs allocation!
    for (bool unfiltered : {false, true}) {
        SampleParams sp{};
        sp.temperature = 0.8f;
        sp.top_k = unfiltered ? 0u : 24u;
        sp.top_p = unfiltered ? 1.0f : 0.95f;

        const uint32_t K = 4;
        std::vector<std::vector<float>> q_rows(K), p_rows(K + 1);
        for (uint32_t i = 0; i < K; ++i) q_rows[i] = make_logits(0x1000u + i, 12, 12.0f, -8.0f);
        for (uint32_t i = 0; i <= K; ++i) p_rows[i] = make_logits(0x2000u + i, 12, 12.0f, -8.0f);

        // Reference full-vocab draft & verify.
        std::vector<std::vector<double>> ref_q(K);
        std::vector<uint32_t> ref_drafts(K);
        for (uint32_t i = 0; i < K; ++i) {
            build_distribution(q_rows[i].data(), kVocab, sp.temperature, sp.top_k, sp.top_p,
                               ref_q[i]);
            Rng drng(0x5555u + i);
            ref_drafts[i] = sample_distribution(ref_q[i], drng);
        }
        std::vector<uint32_t> ref_emitted;
        for (uint32_t r = 0; r <= K; ++r) {
            std::vector<double> p_probs;
            build_distribution(p_rows[r].data(), kVocab, sp.temperature, sp.top_k, sp.top_p,
                               p_probs);
            Rng vrng(0x9999u + r);
            if (r < K) {
                uint32_t d = ref_drafts[r];
                double u = vrng.uniform01();
                if (spec_accept_exact(u, ref_q[r][d], p_probs[d])) {
                    ref_emitted.push_back(d);
                    continue;
                }
                std::vector<double> res(kVocab, 0.0);
                for (int t = 0; t < kVocab; ++t)
                    res[size_t(t)] = p_probs[size_t(t)] > ref_q[r][size_t(t)]
                                         ? p_probs[size_t(t)] - ref_q[r][size_t(t)]
                                         : 0.0;
                ref_emitted.push_back(sample_distribution(res, vrng));
                break;
            }
            ref_emitted.push_back(sample_distribution(p_probs, vrng));
        }

        // Sharded 3-rank execution through RdmaShardTransport.
        g_fab.reset_counts();
        std::array<ShardedPendingQ, 3> pq{};
        std::array<std::vector<uint32_t>, 3> sh_drafts{};
        std::array<std::vector<uint32_t>, 3> sh_emitted{};
        std::array<hm_engine_status_t, 3> sts{HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        std::array<ShardWireStats, 3> ws{};

        run3([&](uint32_t r) {
            sh_drafts[r].resize(K);
            for (uint32_t i = 0; i < K; ++i) {
                Rng drng(0x5555u + i);
                sts[r] = sharded_draft_sample_host(
                    engs[r], q_rows[i].data() + layout.offsets[r], layout.sizes[r],
                    layout.offsets[r], sp, drng, pq[r], &sh_drafts[r][i], &ws[r]);
                if (sts[r] != HM_ENGINE_OK) return;
            }
            for (uint32_t row = 0; row <= K; ++row) {
                Rng vrng(0x9999u + row);
                ShardedSpecOutcome out{};
                const bool is_draft = (row < K);
                const uint32_t d = is_draft ? sh_drafts[r][row] : 0u;
                sts[r] = sharded_spec_verify_host(
                    engs[r], p_rows[row].data() + layout.offsets[r], layout.sizes[r],
                    layout.offsets[r], sp, pq[r], row, is_draft, d, vrng, out,
                    SpecAcceptRule::ExactRational, &ws[r]);
                if (sts[r] != HM_ENGINE_OK) return;
                sh_emitted[r].push_back(out.token);
                if (out.kind == ShardedSpecOutcome::Kind::Residual) break;
            }
        });

        const std::string tag = unfiltered ? "unfiltered" : "filtered_k24_p95";
        check(sts[0] == HM_ENGINE_OK && sts[1] == HM_ENGINE_OK && sts[2] == HM_ENGINE_OK,
              "rdma spec cycle ok: " + tag);
        check(sh_drafts[0] == ref_drafts && sh_drafts[1] == ref_drafts &&
                  sh_drafts[2] == ref_drafts,
              "rdma draft tokens 0-bit parity: " + tag);
        check(sh_emitted[0] == ref_emitted && sh_emitted[1] == ref_emitted &&
                  sh_emitted[2] == ref_emitted,
              "rdma spec verify emitted tokens 0-bit parity: " + tag);
        check(ws[0].full_gather_fallbacks == 0 && g_fab.allgather_bytes[0] < 4096u,
              "rdma spec cycle zero full-vocab gather: " + tag);
        const size_t legacy_bytes = size_t(K) * kVocab * sizeof(double);
        const size_t cluster_sharded =
            pq[0].memory_bytes() + pq[1].memory_bytes() + pq[2].memory_bytes();
        check(cluster_sharded * 6u <= 3u * legacy_bytes,
              "rdma cluster pending_q_sharded >= 6x smaller than legacy pending_q_probs: " + tag);
        std::printf("INFO: rdma integration %s: sharded_Q=%zu B (legacy=%zu B, %.1fx cut), "
                    "inline_calls=%llu allgather_bytes=%llu\n",
                    tag.c_str(), pq[0].memory_bytes(), legacy_bytes,
                    double(legacy_bytes) / double(std::max<size_t>(pq[0].memory_bytes(), 1u)),
                    static_cast<unsigned long long>(g_fab.inline_calls[0]),
                    static_cast<unsigned long long>(g_fab.allgather_bytes[0]));
    }

    // 3. Fail-closed checks: disconnected fabric, bad peer_link, mismatched shard offset.
    {
        Engine bad{};
        bad.cfg.rank = 0;
        bad.fabric.connected = false;
        std::vector<float> dummy(layout.sizes[0], 0.f);
        SampleParams sp{};
        sp.temperature = 1.f;
        Rng rng(1u);
        uint32_t tok = 0;
        check(sharded_sample_row_host(bad, dummy.data(), layout.sizes[0], layout.offsets[0], sp,
                                      rng, &tok) == HM_ENGINE_E_RDMA,
              "disconnected fabric fails closed with HM_ENGINE_E_RDMA");
        bad.fabric.connected = true;
        bad.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&fakes[0]);
        bad.fabric.peer_link[1] = 0;
        bad.fabric.peer_link[2] = 0; // duplicate link!
        check(sharded_sample_row_host(bad, dummy.data(), layout.sizes[0], layout.offsets[0], sp,
                                      rng, &tok) == HM_ENGINE_E_PROTOCOL,
              "duplicate peer_link fails closed with HM_ENGINE_E_PROTOCOL");
        bad.fabric.peer_link[2] = 1;
        check(sharded_sample_row_host(bad, dummy.data(), layout.sizes[0], layout.offsets[0] + 32,
                                      sp, rng, &tok) == HM_ENGINE_E_PROTOCOL,
              "mismatched col_off fails closed with HM_ENGINE_E_PROTOCOL");
    }
}

int main() {
    test_plan_drafts_and_spec_verify_mode();
    test_rdma_adapter_end_to_end();
    std::printf("SHARDED SAMPLING INTEGRATION SUMMARY checks=%d failures=%d\n", g_checks,
                g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures == 0 ? 0 : 1;
}
