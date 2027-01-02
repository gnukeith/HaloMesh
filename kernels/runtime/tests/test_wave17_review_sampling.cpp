// Independent review test suite for Wave 17 sharded exact sampling.
// Written disjoint from test_sharded_sampling_neon.cpp / test_wave17_sampling.cpp.
// Exercises 0-bit parity of sharded_sample_logits, sharded_build_distribution,
// sharded_sample_distribution, and sharded_spec_verify_row against the real
// runtime math.cpp across greedy/ties/top-k/top-p/joint/full-vocab/rejection.
#include "runtime_internal.hpp"
#include "sharded_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace hmrt;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const std::string &what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

static uint64_t d64(double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, 8);
    return u;
}

static uint64_t splitmix(uint64_t &s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Minimal symmetric 3-rank fabric built on a reusable barrier. Independent of
// any test-local fabric in the implementation patch.
class Fabric3 {
  public:
    struct Port final : ShardTransport {
        Fabric3 *f = nullptr;
        hm_engine_status_t exchange_inline_by_rank(
            const uint8_t *local, uint32_t len,
            uint8_t all[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
            return f->inline_x(rank, local, len, all);
        }
        hm_engine_status_t allgather_bytes(const size_t offsets[HM_RDMA_WORLD_SIZE],
                                           const size_t bytes[HM_RDMA_WORLD_SIZE],
                                           const void *src, void *dst) override {
            return f->gather_x(rank, offsets, bytes, src, dst);
        }
    };

    Fabric3() {
        for (uint32_t r = 0; r < 3; ++r) {
            ports[r].rank = r;
            ports[r].stats = &stats[r];
            ports[r].f = this;
        }
    }

    std::array<Port, 3> ports{};
    std::array<ShardWireStats, 3> stats{};

    void reset() {
        for (auto &s : stats) s = {};
        fail_inline = fail_allgather = HM_ENGINE_OK;
        fail_inline_after = fail_allgather_after = UINT64_MAX;
        inline_calls = gather_calls = 0;
    }

    hm_engine_status_t fail_inline = HM_ENGINE_OK;
    hm_engine_status_t fail_allgather = HM_ENGINE_OK;
    uint64_t fail_inline_after = UINT64_MAX;
    uint64_t fail_allgather_after = UINT64_MAX;
    uint64_t inline_calls = 0, gather_calls = 0;

    template <class Fn> void run(Fn fn) {
        std::thread a([&] { fn(1u, ports[1]); });
        std::thread b([&] { fn(2u, ports[2]); });
        fn(0u, ports[0]);
        a.join();
        b.join();
    }

  private:
    std::mutex mu_;
    std::condition_variable cv_;
    unsigned arrived_ = 0;
    uint64_t gen_ = 0;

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

    // phase 1 data
    uint32_t in_len_[3]{};
    uint8_t in_data_[3][HM_RDMA_INLINE_MAX_BYTES]{};
    size_t ag_off_[3][3]{};
    size_t ag_len_[3][3]{};
    std::array<std::vector<uint8_t>, 3> ag_src_{};

    hm_engine_status_t inline_x(uint32_t rank, const uint8_t *local, uint32_t len,
                                uint8_t all[3][HM_RDMA_INLINE_MAX_BYTES]) {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t call = ++inline_calls;
        in_len_[rank] = len;
        if (len && len <= HM_RDMA_INLINE_MAX_BYTES && local)
            std::memcpy(in_data_[rank], local, len);
        barrier_locked(lk);
        hm_engine_status_t rc = HM_ENGINE_OK;
        if (call > fail_inline_after ? true : false) rc = fail_inline;
        if (in_len_[0] != in_len_[1] || in_len_[1] != in_len_[2]) rc = HM_ENGINE_E_PROTOCOL;
        if (rc == HM_ENGINE_OK) {
            for (uint32_t r = 0; r < 3u; ++r)
                if (in_len_[r] <= HM_RDMA_INLINE_MAX_BYTES)
                    std::memcpy(all[r], in_data_[r], in_len_[r]);
        }
        barrier_locked(lk);
        return rc;
    }

    hm_engine_status_t gather_x(uint32_t rank, const size_t off[3], const size_t len[3],
                                const void *src, void *dst) {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t call = ++gather_calls;
        for (unsigned r = 0; r < 3; ++r) {
            ag_off_[rank][r] = off[r];
            ag_len_[rank][r] = len[r];
        }
        ag_src_[rank].resize(len[rank]);
        if (len[rank] && src) std::memcpy(ag_src_[rank].data(), src, len[rank]);
        barrier_locked(lk);
        hm_engine_status_t rc = HM_ENGINE_OK;
        if (call > fail_allgather_after) rc = fail_allgather;
        for (unsigned r = 1; r < 3; ++r)
            for (unsigned k = 0; k < 3; ++k)
                if (ag_off_[r][k] != ag_off_[0][k] || ag_len_[r][k] != ag_len_[0][k])
                    rc = HM_ENGINE_E_PROTOCOL;
        if (rc == HM_ENGINE_OK && dst) {
            auto *out = static_cast<uint8_t *>(dst);
            for (unsigned r = 0; r < 3; ++r)
                if (ag_len_[0][r]) std::memcpy(out + ag_off_[0][r], ag_src_[r].data(), ag_len_[0][r]);
        }
        barrier_locked(lk);
        return rc;
    }
};

static std::vector<double> materialize(const std::array<ShardedDist, 3> &d, const ShardLayout &L) {
    std::vector<double> full(size_t(L.total), 0.0);
    for (uint32_t r = 0; r < 3; ++r) {
        if (d[r].kind == ShardedDist::Kind::Sparse) {
            for (const auto &e : d[r].sparse)
                if (e.id < full.size()) full[e.id] = e.prob;
        } else {
            std::vector<double> loc;
            d[r].materialize_local(L.offsets[r], L.sizes[r], loc);
            std::copy(loc.begin(), loc.end(), full.begin() + L.offsets[r]);
        }
    }
    return full;
}

static bool same_probs(const std::vector<double> &a, const std::vector<double> &b, std::string &why) {
    if (a.size() != b.size()) {
        why = "size";
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (d64(a[i]) != d64(b[i])) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "i=%zu got=%016llx ref=%016llx", i,
                          (unsigned long long)d64(a[i]), (unsigned long long)d64(b[i]));
            why = buf;
            return false;
        }
    }
    return true;
}

static std::vector<float> make_logits(uint64_t seed, int mode, int n = kVocab) {
    std::vector<float> v(static_cast<size_t>(n));
    uint64_t s = seed | 1u;
    switch (mode) {
    case 0: // peaked with cross-shard ties and a non-zero far tail
        for (int i = 0; i < n; ++i) v[size_t(i)] = -24.f + float(splitmix(s) % 4096u) * 0.006f;
        v[0] = 15.0f;
        v[43103] = 14.0f;
        v[43104] = 14.0f;
        v[86207] = 14.0f;
        v[86208] = 14.0f;
        v[129279] = 13.9f;
        break;
    case 1: // all equal
        std::fill(v.begin(), v.end(), 0.5f);
        break;
    case 2: { // exact signed-zero mix
        for (int i = 0; i < n; ++i) v[size_t(i)] = (i & 1) ? -0.0f : 0.0f;
        break;
    }
    case 3: { // concentrated spikes + far tail near -18..-19 cutoff
        for (int i = 0; i < n; ++i) v[size_t(i)] = -1000.f;
        v[17] = 6.f;
        v[43104] = 5.f;
        v[86208] = 4.f;
        // 900 cold entries just below/above hot_cut with non-zero weight
        for (int i = 0; i < 900; ++i) {
            uint32_t idx = uint32_t((splitmix(s) % uint64_t(n - 10)) + 10);
            if (idx == 43104 || idx == 86208) continue;
            v[idx] = (i & 1) ? (6.f - 18.1f) : (6.f - 17.9f);
        }
        break;
    }
    case 4: { // dense logits with only tiny tail differences
        for (int i = 0; i < n; ++i) v[size_t(i)] = -1.5f + float(splitmix(s) % 1000u) * 1e-3f;
        break;
    }
    case 5: { // subnormal probability regime (differences near underflow)
        for (int i = 0; i < n; ++i) v[size_t(i)] = -700.f;
        v[3] = 0.f;
        v[43105] = -740.f;
        v[90000] = -745.f;
        v[129279] = -800.f;
        break;
    }
    default:
        for (int i = 0; i < n; ++i) v[size_t(i)] = float(int(splitmix(s) % 2001u) - 1000) * 0.01f;
        break;
    }
    return v;
}

struct Cfg {
    const char *name;
    float temp;
    uint32_t top_k;
    float top_p;
};

static void test_sampling_against_math() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "layout");
    Fabric3 fab;

    const Cfg cfgs[] = {
        {"greedy_pos", 0.0f, 0, 1.0f},
        {"greedy_neg", -1.0f, 0, 1.0f},
        {"topk1", 0.7f, 1, 1.0f},
        {"topk4", 0.7f, 4, 1.0f},
        {"topk5", 0.7f, 5, 1.0f},
        {"topk16", 0.7f, 16, 1.0f},
        {"topk64", 0.7f, 64, 1.0f},
        {"topk4096", 0.7f, 4096, 1.0f},
        {"topk4097", 0.7f, 4097, 1.0f},
        {"topk5000_joint", 0.7f, 5000, 0.9f},
        {"topk4096_joint", 0.7f, 4096, 0.95f},
        {"topp05", 0.8f, 0, 0.5f},
        {"topp095", 0.8f, 0, 0.95f},
        {"topp0999", 0.8f, 0, 0.999999f},
        {"joint_5_95", 0.8f, 5, 0.95f},
        {"joint_40_90", 0.8f, 40, 0.9f},
        {"joint_64_50", 1.0f, 64, 0.5f},
        {"unfiltered", 0.9f, 0, 1.0f},
        {"topk_vocab_joint", 0.8f, kVocab, 0.9f},
        {"tiny_temp", 1e-7f, 40, 0.95f},
        {"big_temp", 50.f, 16, 0.9f},
    };

    for (int mode = 0; mode <= 5; ++mode) {
        auto logits = make_logits(0x123400 + uint64_t(mode), mode);
        for (const auto &cfg : cfgs) {
            const std::string tag = std::string(cfg.name) + "/mode" + std::to_string(mode);
            // sampling parity
            for (uint64_t seed : {1ULL, 777ULL}) {
                Rng rr(seed);
                uint32_t rtie = 0;
                uint32_t rtok = sample_logits(logits.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p,
                                              rr, &rtie);
                std::array<uint32_t, 3> got{};
                std::array<uint32_t, 3> gtie{};
                std::array<hm_engine_status_t, 3> st{};
                std::array<uint64_t, 3> stt{};
                fab.run([&](uint32_t r, ShardTransport &tr) {
                    Rng lr(seed);
                    st[r] = sharded_sample_logits(tr, logits.data() + L.offsets[r], kVocab, cfg.temp,
                                                  cfg.top_k, cfg.top_p, lr, &got[r], &gtie[r]);
                    stt[r] = lr.state;
                });
                bool ok = st[0] == HM_ENGINE_OK && st[1] == HM_ENGINE_OK && st[2] == HM_ENGINE_OK;
                for (uint32_t r = 0; r < 3; ++r)
                    if (got[r] != rtok || gtie[r] != rtie || stt[r] != rr.state) ok = false;
                if (!ok) {
                    char buf[256];
                    std::snprintf(buf, sizeof(buf),
                                  "sample_logits parity %s seed=%llu got=%u/%u ref=%u/%u rng=%llx/%llx",
                                  tag.c_str(), (unsigned long long)seed, got[0], gtie[0], rtok, rtie,
                                  (unsigned long long)stt[0], (unsigned long long)rr.state);
                    check(false, buf);
                } else {
                    check(true, "sample_logits parity " + tag);
                }
            }

            // build_distribution 0-bit over full vocab
            std::vector<double> ref_probs;
            build_distribution(logits.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p, ref_probs);
            std::array<ShardedDist, 3> dists{};
            std::array<hm_engine_status_t, 3> bst{};
            fab.run([&](uint32_t r, ShardTransport &tr) {
                bst[r] = sharded_build_distribution(tr, logits.data() + L.offsets[r], kVocab,
                                                    cfg.temp, cfg.top_k, cfg.top_p, dists[r]);
            });
            std::string why;
            bool dok = bst[0] == HM_ENGINE_OK && bst[1] == HM_ENGINE_OK && bst[2] == HM_ENGINE_OK;
            if (dok) {
                auto full = materialize(dists, L);
                dok = same_probs(full, ref_probs, why);
            }
            if (!dok) {
                check(false, "build_distribution 0-bit " + tag + " " + why);
            } else {
                check(true, "build_distribution 0-bit " + tag);
            }

            // q reconstruction used by spec verify: exact prob_at_local vs old pending q
            bool qok = dok;
            if (qok) {
                for (uint32_t r = 0; r < 3 && qok; ++r) {
                    if (dists[r].kind == ShardedDist::Kind::Sparse) {
                        for (uint32_t t = L.offsets[r]; t < L.offsets[r] + L.sizes[r]; ++t) {
                            if (d64(dists[r].prob_at_local(t)) != d64(ref_probs[t])) {
                                qok = false;
                                break;
                            }
                        }
                    } else if (dists[r].kind == ShardedDist::Kind::LocalLogits ||
                               dists[r].kind == ShardedDist::Kind::LocalProbs) {
                        for (uint32_t t = L.offsets[r]; t < L.offsets[r] + L.sizes[r]; ++t) {
                            if (d64(dists[r].prob_at_local(t)) != d64(ref_probs[t])) {
                                qok = false;
                                break;
                            }
                        }
                    } else {
                        qok = false;
                    }
                }
            }
            check(qok, "q prob_at_local vs old build_distribution " + tag);

            // sample_distribution parity
            if (dok) {
                for (uint64_t seed : {3ULL, 99991ULL}) {
                    Rng rr(seed);
                    uint32_t rtok = sample_distribution(ref_probs, rr);
                    std::array<uint32_t, 3> got{};
                    std::array<hm_engine_status_t, 3> st{};
                    std::array<uint64_t, 3> stt{};
                    fab.run([&](uint32_t r, ShardTransport &tr) {
                        Rng lr(seed);
                        st[r] = sharded_sample_distribution(tr, dists[r], lr, &got[r]);
                        stt[r] = lr.state;
                    });
                    bool ok = st[0] == HM_ENGINE_OK && st[1] == HM_ENGINE_OK && st[2] == HM_ENGINE_OK;
                    for (uint32_t r = 0; r < 3; ++r)
                        if (got[r] != rtok || stt[r] != rr.state) ok = false;
                    check(ok, "sample_distribution parity " + tag);
                }
            }
        }
    }
}

// Reference old forward.cpp:1975-2004 logic over full vectors, selectable predicate.
static void test_edge_logits_and_rng_stream() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "layout edge");
    Fabric3 fab;
    std::vector<std::vector<float>> cases;
    {
        std::vector<float> v(kVocab, -5.f);
        v[0] = std::numeric_limits<float>::quiet_NaN();
        cases.push_back(v);
    }
    {
        std::vector<float> v(kVocab, -5.f);
        v[43104] = std::numeric_limits<float>::quiet_NaN();
        v[86208] = 4.f;
        cases.push_back(v);
    }
    {
        std::vector<float> v(kVocab, 1.f);
        v[17] = std::numeric_limits<float>::infinity();
        v[43104] = 2.f;
        cases.push_back(v);
    }
    {
        std::vector<float> v(kVocab, -std::numeric_limits<float>::infinity());
        cases.push_back(v);
    }
    {
        std::vector<float> v(kVocab, -0.0f);
        v[43104] = 0.0f;
        v[86208] = -0.0f;
        cases.push_back(v);
    }
    {
        std::vector<float> v(kVocab, -800.f);
        v[1] = 1.f;
        v[43104] = 1.f;
        v[86208] = 0.5f;
        cases.push_back(v);
    }
    const Cfg cfgs[] = {{"edge_greedy", 0.f, 0, 1.f},
                        {"edge_topk", 0.8f, 40, 1.f},
                        {"edge_topp", 0.8f, 0, 0.9f},
                        {"edge_unfiltered", 1.0f, 0, 1.f}};
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto &v = cases[ci];
        for (const auto &cfg : cfgs) {
            const std::string tag = std::string(cfg.name) + "/case" + std::to_string(ci);
            for (uint64_t seed : {1ULL, 4242ULL}) {
                Rng rr(seed);
                uint32_t rtie = 0;
                uint32_t rtok = sample_logits(v.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p,
                                              rr, &rtie);
                std::array<uint32_t, 3> got{}, gtie{};
                std::array<hm_engine_status_t, 3> st{};
                std::array<uint64_t, 3> stt{};
                fab.run([&](uint32_t r, ShardTransport &tr) {
                    Rng lr(seed);
                    st[r] = sharded_sample_logits(tr, v.data() + L.offsets[r], kVocab, cfg.temp,
                                                  cfg.top_k, cfg.top_p, lr, &got[r], &gtie[r]);
                    stt[r] = lr.state;
                });
                bool ok = st[0] == HM_ENGINE_OK && st[1] == HM_ENGINE_OK && st[2] == HM_ENGINE_OK;
                for (uint32_t r = 0; r < 3; ++r)
                    if (got[r] != rtok || gtie[r] != rtie || stt[r] != rr.state) ok = false;
                check(ok, "edge sample_logits parity " + tag);
            }
            std::vector<double> ref;
            build_distribution(v.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p, ref);
            std::array<ShardedDist, 3> ds{};
            std::array<hm_engine_status_t, 3> bst{};
            fab.run([&](uint32_t r, ShardTransport &tr) {
                bst[r] = sharded_build_distribution(tr, v.data() + L.offsets[r], kVocab, cfg.temp,
                                                    cfg.top_k, cfg.top_p, ds[r]);
            });
            std::string why;
            bool dok = bst[0] == HM_ENGINE_OK && bst[1] == HM_ENGINE_OK && bst[2] == HM_ENGINE_OK;
            if (dok) dok = same_probs(materialize(ds, L), ref, why);
            check(dok, "edge build_distribution parity " + tag + " " + why);
        }
    }

    // RNG / variate stream identity through filtered_rng for fixed (seed, step, pos).
    for (uint64_t seed : {0ULL, 1ULL, 123456789ULL}) {
        for (uint64_t step = 0; step < 4; ++step) {
            for (uint32_t seq = 0; seq < 3; ++seq) {
                for (uint32_t pos = 0; pos < 4; ++pos) {
                    auto v = make_logits(0x555u + step * 17u + pos, 0);
                    Rng ref = filtered_rng(seed, step, seq, pos);
                    uint32_t rt = sample_logits(v.data(), kVocab, 0.7f, 40u, 0.95f, ref);
                    std::array<uint32_t, 3> got{};
                    std::array<hm_engine_status_t, 3> st{};
                    std::array<uint64_t, 3> stt{};
                    fab.run([&](uint32_t r, ShardTransport &tr) {
                        Rng lr = filtered_rng(seed, step, seq, pos);
                        st[r] = sharded_sample_logits(tr, v.data() + L.offsets[r], kVocab, 0.7f,
                                                      40u, 0.95f, lr, &got[r]);
                        stt[r] = lr.state;
                    });
                    bool ok = st[0] == HM_ENGINE_OK && st[1] == HM_ENGINE_OK && st[2] == HM_ENGINE_OK;
                    for (uint32_t r = 0; r < 3; ++r)
                        if (got[r] != rt || stt[r] != ref.state) ok = false;
                    check(ok, "filtered_rng stream identity");
                }
            }
        }
    }
}

static ShardedSpecOutcome ref_spec(const std::vector<double> &p, const std::vector<double> &q,
                                   bool draft_row, uint32_t d, Rng &rng, SpecAcceptRule rule) {
    ShardedSpecOutcome out;
    if (!draft_row) {
        out.kind = ShardedSpecOutcome::Kind::Bonus;
        out.token = sample_distribution(p, rng);
        return out;
    }
    if (d >= p.size() || q.size() < p.size()) return out;
    double qd = q[d];
    if (!(qd > 0.0 && qd <= 1.0)) return out;
    double u = rng.uniform01();
    if (spec_accept_predicate(u, qd, p[d], rule)) {
        out.kind = ShardedSpecOutcome::Kind::Accept;
        out.token = d;
        return out;
    }
    std::vector<double> res(p.size(), 0.0);
    double z = 0.0;
    for (size_t t = 0; t < p.size(); ++t) {
        double rv = p[t] > q[t] ? p[t] - q[t] : 0.0;
        res[t] = rv;
        z += rv;
    }
    if (!(z > 0.0) || !std::isfinite(z)) return out;
    out.kind = ShardedSpecOutcome::Kind::Residual;
    out.token = sample_distribution(res, rng);
    return out;
}

static void test_spec_verify_and_q_reconstruction() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "layout spec");
    Fabric3 fab;

    const Cfg cfgs[] = {
        {"spec_topk16_p95", 0.7f, 16, 0.95f},
        {"spec_topp95", 0.7f, 0, 0.95f},
        {"spec_unfiltered", 0.8f, 0, 1.0f},
        {"spec_joint5_90", 0.6f, 5, 0.9f},
        {"spec_5000_90", 0.7f, 5000, 0.9f},
    };
    for (int mode = 0; mode <= 4; ++mode) {
        auto p_logits = make_logits(0x7000 + uint64_t(mode), mode);
        auto q_logits = make_logits(0x9000 + uint64_t(mode), mode == 0 ? 4 : mode);
        // Make p and q differ at draft candidates to force accepts/rejects/residuals.
        for (int idx : {0, 17, 43103, 43104, 86207, 86208, 129279}) {
            p_logits[size_t(idx)] = 9.f + float(idx % 5);
            q_logits[size_t(idx)] = 8.f + float((idx * 7) % 5);
        }
        for (const auto &cfg : cfgs) {
            const std::string tag = std::string(cfg.name) + "/mode" + std::to_string(mode);
            std::vector<double> p_ref, q_ref;
            build_distribution(p_logits.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p, p_ref);
            build_distribution(q_logits.data(), kVocab, cfg.temp, cfg.top_k, cfg.top_p, q_ref);
            std::array<ShardedDist, 3> p_sh{}, q_sh{};
            std::array<hm_engine_status_t, 3> bst{};
            fab.run([&](uint32_t r, ShardTransport &tr) {
                auto s1 = sharded_build_distribution(tr, p_logits.data() + L.offsets[r], kVocab,
                                                     cfg.temp, cfg.top_k, cfg.top_p, p_sh[r]);
                auto s2 = sharded_build_distribution(tr, q_logits.data() + L.offsets[r], kVocab,
                                                     cfg.temp, cfg.top_k, cfg.top_p, q_sh[r]);
                bst[r] = (s1 == HM_ENGINE_OK && s2 == HM_ENGINE_OK) ? HM_ENGINE_OK : HM_ENGINE_E_PROTOCOL;
            });
            if (bst[0] != HM_ENGINE_OK) {
                check(false, "spec build distributions " + tag);
                continue;
            }
            // Verify q reconstruction at every draft-capable token in each shard.
            bool qbits = true;
            for (uint32_t r = 0; r < 3 && qbits; ++r) {
                for (uint32_t t = L.offsets[r]; t < L.offsets[r] + L.sizes[r]; ++t) {
                    double got = q_sh[r].prob_at_local(t);
                    if (d64(got) != d64(q_ref[t])) {
                        qbits = false;
                        break;
                    }
                }
            }
            check(qbits, "q reconstruction 0-bit all vocab " + tag);

            std::vector<uint32_t> drafts = {0u, 17u, 43104u, 86208u, 129279u};
            bool vok = true;
            int accepts = 0, residuals = 0;
            for (uint32_t d : drafts) {
                if (!(q_ref[d] > 0.0 && q_ref[d] <= 1.0)) continue;
                for (uint64_t seed = 1; seed <= 8; ++seed) {
                    for (SpecAcceptRule rule :
                         {SpecAcceptRule::ExactRational, SpecAcceptRule::LegacyDouble}) {
                        Rng rr(seed);
                        auto ref = ref_spec(p_ref, q_ref, true, d, rr, rule);
                        std::array<ShardedSpecOutcome, 3> got{};
                        std::array<hm_engine_status_t, 3> st{};
                        std::array<uint64_t, 3> stt{};
                        fab.run([&](uint32_t r, ShardTransport &tr) {
                            Rng lr(seed);
                            st[r] = sharded_spec_verify_row(tr, p_sh[r], &q_sh[r], true, d, lr,
                                                            got[r], rule);
                            stt[r] = lr.state;
                        });
                        for (uint32_t r = 0; r < 3; ++r) {
                            if (st[r] != HM_ENGINE_OK || got[r].kind != ref.kind ||
                                got[r].token != ref.token || stt[r] != rr.state)
                                vok = false;
                        }
                        if (rule == SpecAcceptRule::ExactRational && ref.kind == ShardedSpecOutcome::Kind::Accept)
                            ++accepts;
                        if (rule == SpecAcceptRule::ExactRational && ref.kind == ShardedSpecOutcome::Kind::Residual)
                            ++residuals;
                    }
                }
            }
            // Bonus row parity.
            for (uint64_t seed : {2ULL, 15ULL}) {
                Rng rr(seed);
                auto ref = ref_spec(p_ref, q_ref, false, 0, rr, SpecAcceptRule::ExactRational);
                std::array<ShardedSpecOutcome, 3> got{};
                std::array<hm_engine_status_t, 3> st{};
                std::array<uint64_t, 3> stt{};
                fab.run([&](uint32_t r, ShardTransport &tr) {
                    Rng lr(seed);
                    st[r] = sharded_spec_verify_row(tr, p_sh[r], nullptr, false, 0, lr, got[r]);
                    stt[r] = lr.state;
                });
                for (uint32_t r = 0; r < 3; ++r)
                    if (st[r] != HM_ENGINE_OK || got[r].kind != ref.kind ||
                        got[r].token != ref.token || stt[r] != rr.state)
                        vok = false;
            }
            check(vok && accepts > 0 && residuals > 0,
                  "spec verify accept/reject/residual/bonus parity " + tag +
                      " (a=" + std::to_string(accepts) + " r=" + std::to_string(residuals) + ")");
        }
    }

    // Exact rational vs legacy double subnormal witness (A5 binding requirement).
    const double p_sub = std::ldexp(1.0, -1074);
    const double q_sub = 3.0 * std::ldexp(1.0, -1074);
    const double u_sub = double((uint64_t(1) << 53) / 3u) * std::ldexp(1.0, -53);
    check(spec_accept_exact(u_sub, q_sub, p_sub), "exact accepts subnormal A5 witness");
    check(!(u_sub * q_sub < p_sub), "legacy double false-rejects subnormal A5 witness");
    check(!spec_accept_predicate(u_sub, q_sub, p_sub, SpecAcceptRule::LegacyDouble),
          "LegacyDouble rule reproduces old false-reject");
    check(spec_accept_predicate(u_sub, q_sub, p_sub, SpecAcceptRule::ExactRational),
          "ExactRational rule accepts A5 witness");

    // Fail-closed states: invalid q, missing q, out-of-range draft, Z=0, nonfinite.
    std::array<ShardedDist, 3> p_s{}, q_s{};
    for (uint32_t r = 0; r < 3; ++r) {
        p_s[r].kind = ShardedDist::Kind::Sparse;
        p_s[r].vocab = kVocab;
        p_s[r].shard_off = L.offsets[r];
        p_s[r].shard_len = L.sizes[r];
        p_s[r].sparse = {{1u, 0.5}, {43104u, 0.5}};
        q_s[r] = p_s[r];
        q_s[r].sparse = {{1u, 0.5}, {43104u, 0.5}, {86208u, 1.0}}; // dominates -> Z=0 for some
    }
    for (double bad : {0.0, -1.0, 1.0000001, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        std::array<hm_engine_status_t, 3> st{};
        std::array<uint64_t, 3> stt{};
        std::array<ShardedDist, 3> qb{};
        for (uint32_t r = 0; r < 3; ++r) {
            qb[r] = p_s[r];
            qb[r].sparse = {{43104u, bad}};
        }
        fab.run([&](uint32_t r, ShardTransport &tr) {
            Rng lr(5u);
            uint64_t before = lr.state;
            ShardedSpecOutcome o{};
            st[r] = sharded_spec_verify_row(tr, p_s[r], &qb[r], true, 43104u, lr, o);
            stt[r] = (lr.state == before) ? 1ULL : 0ULL;
        });
        check(st[0] == HM_ENGINE_E_PROTOCOL && st[1] == HM_ENGINE_E_PROTOCOL &&
                  st[2] == HM_ENGINE_E_PROTOCOL && stt[0] == 1 && stt[1] == 1 && stt[2] == 1,
              "invalid q fails closed before RNG draw");
    }
    {
        std::array<hm_engine_status_t, 3> st{};
        std::array<uint64_t, 3> stt{};
        fab.run([&](uint32_t r, ShardTransport &tr) {
            Rng lr(9u);
            uint64_t before = lr.state;
            ShardedSpecOutcome o{};
            auto a = sharded_spec_verify_row(tr, p_s[r], nullptr, true, 0u, lr, o);
            auto b = sharded_spec_verify_row(tr, p_s[r], &q_s[r], true, kVocab, lr, o);
            st[r] = (a == HM_ENGINE_E_PROTOCOL && b == HM_ENGINE_E_PROTOCOL) ? HM_ENGINE_OK
                                                                              : HM_ENGINE_E_PROTOCOL;
            stt[r] = (lr.state == before) ? 1ULL : 0ULL;
        });
        check(st[0] == HM_ENGINE_OK && stt[0] == 1, "missing q and OOR draft fail closed no draw");
    }
    {
        // Z=0 after acceptance draw: exact draw count = 1, no residual draw.
        std::array<ShardedDist, 3> pz{};
        for (uint32_t r = 0; r < 3; ++r) {
            pz[r] = p_s[r];
            pz[r].sparse = {{0u, 0.25}, {43104u, 0.25}};
        }
        // q[d]=0.4 dominates p[d]=0.25; seed chosen so u*0.4 >= 0.25 (u>=0.625).
        std::array<ShardedDist, 3> qz{};
        for (uint32_t r = 0; r < 3; ++r) {
            qz[r] = pz[r];
            qz[r].sparse = {{0u, 0.5}, {43104u, 0.5}};
        }
        std::array<hm_engine_status_t, 3> st{};
        std::array<uint64_t, 3> stt{};
        fab.run([&](uint32_t r, ShardTransport &tr) {
            Rng lr(1u);
            Rng expected(1u);
            (void)expected.uniform01();
            ShardedSpecOutcome o{};
            st[r] = sharded_spec_verify_row(tr, pz[r], &qz[r], true, 43104u, lr, o);
            stt[r] = (lr.state == expected.state) ? 1ULL : 0ULL;
        });
        check(st[0] == HM_ENGINE_E_PROTOCOL && stt[0] == 1,
              "Z=0 fails closed after acceptance draw, before residual draw");
    }
}

static void test_large_topk_joint_top_p() {
    ShardLayout L{};
    check(ShardLayout::build(kVocab, L), "layout large-k");
    Fabric3 fab;
    // 10 hot tokens at 0, every cold token at -18.1 (non-zero exp weight).
    // top_k=5000 includes only 4990 cold tokens; the rest are outside the
    // top-k support. top_p=0.09999 puts math.cpp's need (sum over top-k)
    // below 1.0 and the true sum_all need above 1.0, flipping the cutoff.
    std::vector<float> v(kVocab, -18.1f);
    for (int i = 0; i < 10; ++i) v[size_t(i * 1000)] = 0.0f;
    const uint32_t top_k = 5000;
    const float top_p = 0.09999f;
    const float temp = 1.0f;

    std::vector<double> ref;
    build_distribution(v.data(), kVocab, temp, top_k, top_p, ref);
    std::string why;
    std::array<ShardedDist, 3> dists{};
    std::array<hm_engine_status_t, 3> bst{};
    fab.run([&](uint32_t r, ShardTransport &tr) {
        bst[r] = sharded_build_distribution(tr, v.data() + L.offsets[r], kVocab, temp, top_k,
                                            top_p, dists[r]);
    });
    bool ok = bst[0] == HM_ENGINE_OK && bst[1] == HM_ENGINE_OK && bst[2] == HM_ENGINE_OK;
    if (ok) ok = same_probs(materialize(dists, L), ref, why);
    check(ok, "joint top_k>4096 + top_p build_distribution parity " + why);

    for (uint64_t seed : {1ULL, 777ULL, 12345ULL}) {
        Rng rr(seed);
        uint32_t rt = 0, rtie = 0;
        rt = sample_logits(v.data(), kVocab, temp, top_k, top_p, rr, &rtie);
        std::array<uint32_t, 3> got{};
        std::array<uint32_t, 3> gtie{};
        std::array<hm_engine_status_t, 3> st{};
        std::array<uint64_t, 3> stt{};
        fab.run([&](uint32_t r, ShardTransport &tr) {
            Rng lr(seed);
            st[r] = sharded_sample_logits(tr, v.data() + L.offsets[r], kVocab, temp, top_k, top_p,
                                          lr, &got[r], &gtie[r]);
            stt[r] = lr.state;
        });
        bool sok = st[0] == HM_ENGINE_OK && st[1] == HM_ENGINE_OK && st[2] == HM_ENGINE_OK;
        for (uint32_t r = 0; r < 3; ++r)
            if (got[r] != rt || gtie[r] != rtie || stt[r] != rr.state) sok = false;
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "joint top_k>4096 + top_p sample_logits seed=%llu got=%u ref=%u",
                      (unsigned long long)seed, got[0], rt);
        check(sok, buf);
    }
}

// Failure propagation from ShardTransport: every call must fail closed, never
// silently fall back to local-only sampling.
struct FailingPort : ShardTransport {
    hm_engine_status_t code;
    int fail_at = 1;
    int calls = 0;
    FailingPort(uint32_t r, hm_engine_status_t c) : code(c) { rank = r; }
    hm_engine_status_t exchange_inline_by_rank(
        const uint8_t *, uint32_t,
        uint8_t[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]) override {
        if (++calls >= fail_at) return code;
        return HM_ENGINE_OK;
    }
    hm_engine_status_t allgather_bytes(const size_t[HM_RDMA_WORLD_SIZE],
                                       const size_t[HM_RDMA_WORLD_SIZE], const void *,
                                       void *) override {
        if (++calls >= fail_at) return code;
        return HM_ENGINE_OK;
    }
};

static void test_transport_failures() {
    const std::vector<float> logits(kVocab, 1.0f);
    const std::vector<float> qlogits(kVocab, 0.5f);
    for (hm_engine_status_t code : {HM_ENGINE_E_RDMA, HM_ENGINE_E_PROTOCOL, HM_ENGINE_E_CAPACITY}) {
        ShardLayout L{};
        ShardLayout::build(kVocab, L);
        {
            FailingPort tr(0u, code);
            Rng r(1u);
            uint64_t before = r.state;
            uint32_t t = 0;
            auto st = sharded_sample_logits(tr, logits.data(), kVocab, 0.f, 0u, 1.f, r, &t);
            check(st == code && r.state == before, "sample_logits propagates transport failure");
        }
        {
            FailingPort tr(0u, code);
            Rng r(1u);
            uint64_t before = r.state;
            uint32_t t = 0;
            auto st = sharded_sample_logits(tr, logits.data(), kVocab, 0.8f, 40u, 0.9f, r, &t);
            check(st == code && r.state == before, "filtered sample_logits propagates transport failure");
        }
        {
            FailingPort tr(0u, code);
            ShardedDist d{};
            auto st = sharded_build_distribution(tr, logits.data(), kVocab, 0.8f, 40u, 0.95f, d);
            check(st == code, "build_distribution propagates transport failure");
        }
        {
            FailingPort tr(0u, code);
            // Sparse p/q so the first transport call is the draft-owner exchange.
            ShardedDist p{}, q{};
            p.kind = ShardedDist::Kind::LocalLogits;
            p.vocab = kVocab;
            p.shard_off = 0;
            p.shard_len = L.sizes[0];
            p.local_logits.assign(L.sizes[0], 1.0f);
            p.gmax = 0; p.inv_t = 1; p.inv_sum = 1;
            q = p;
            Rng rng(2u);
            uint64_t before = rng.state;
            ShardedSpecOutcome o{};
            auto st = sharded_spec_verify_row(tr, p, &q, true, 17u, rng, o);
            check(st == code && rng.state == before,
                  "spec_verify propagates transport failure before RNG draw");
        }
    }
}

int main() {
    test_sampling_against_math();
    test_edge_logits_and_rng_stream();
    test_spec_verify_and_q_reconstruction();
    test_large_topk_joint_top_p();
    test_transport_failures();
    std::printf("REVIEW SAMPLING SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
