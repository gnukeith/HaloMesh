// Host-only evidence, not part of the delivered patch: the real sampled consumer is
// sensitive to the unordered merge sequence, while the greedy consumer is not.
// Rebuilds row 0 of the first shape of test_dspine2_merge_unordered_sequence exactly.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

enum hm_engine_status_t { HM_ENGINE_OK = 0, HM_ENGINE_E_INVALID = 1, HM_ENGINE_E_HIP = 2 };

constexpr int kVocab = 129280;
constexpr uint32_t kDspine2Pass1TopK = 1024;

uint32_t hm_rdma_engine_peek_slot(const void *) { return UINT32_MAX; }

struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 0;
    uint32_t flags = 0;
};

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next();
    double uniform01();
    double exponential();
};

struct SeqState {
    uint32_t seq_id = 0;
    uint32_t emitted = 0;
    SampleParams sp;
    struct SparseQRow {
        uint32_t count = 0;
        uint32_t ids[kDspine2Pass1TopK]{};
        double probs[kDspine2Pass1TopK]{};
    };
};

struct Engine {
    std::vector<double> p_probs_buf;
};

#include "check_macro.inc"
#include "funcs.inc"

int main() {
    const uint32_t k = kDspine2Pass1TopK;
    const uint32_t n_in = 3 * k;
    std::vector<uint32_t> rids(n_in);
    std::vector<float> rvals(n_in);
    Rng rng(0x6d65726765ULL ^ (uint64_t(k) << 20) ^ k);
    for (uint32_t j = 0; j < n_in; ++j) {
        (void)rng.next(); // The test draws an id first and then overwrites it for kind 0.
        rvals[j] = float(rng.next() % 20001u) * 0.001f - 10.f;
        rids[j] = (j / k) * 43104u + j % k;
    }
    std::vector<uint32_t> oids(k);
    std::vector<float> ovals(k);
    base_impl::dspine2_merge_topk(rids.data(), rvals.data(), 1, k, k, oids.data(), ovals.data(),
                                  false);
    Engine e;
    SeqState sq;
    sq.seq_id = 7;
    sq.emitted = 3;
    sq.sp.temperature = 0.8f;
    sq.sp.top_p = 1.f;
    sq.sp.top_k = 0;
    sq.sp.seed = 12345;
    uint32_t s_fwd = 0, s_rev = 0, g_fwd = 0, g_rev = 0;
    double p_fwd = 0.0, p_rev = 0.0;
    CHECK(base_impl::dspine2_select_token(e, sq, oids.data(), ovals.data(), k, false, 42, 1,
                                          nullptr, &s_fwd, &p_fwd) == HM_ENGINE_OK);
    CHECK(base_impl::dspine2_select_token(e, sq, oids.data(), ovals.data(), k, true, 42, 1,
                                          nullptr, &g_fwd, nullptr) == HM_ENGINE_OK);
    std::reverse(oids.begin(), oids.end());
    std::reverse(ovals.begin(), ovals.end());
    CHECK(base_impl::dspine2_select_token(e, sq, oids.data(), ovals.data(), k, false, 42, 1,
                                          nullptr, &s_rev, &p_rev) == HM_ENGINE_OK);
    CHECK(base_impl::dspine2_select_token(e, sq, oids.data(), ovals.data(), k, true, 42, 1,
                                          nullptr, &g_rev, nullptr) == HM_ENGINE_OK);
    std::printf("sampled forward=%u prob=%.17g\n", s_fwd, p_fwd);
    std::printf("sampled reversed=%u prob=%.17g\n", s_rev, p_rev);
    std::printf("greedy forward=%u reversed=%u\n", g_fwd, g_rev);
    std::printf("sampled_changed=%d greedy_changed=%d\n", int(s_fwd != s_rev), int(g_fwd != g_rev));
    return 0;
}
