// Host-only differential harness for the ma12 test patch. No HIP, no device, no service.
// Reduced state: only the fields the extracted units and the pasted test bodies reference.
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

static uint64_t g_digest = 0xcbf29ce484222325ULL;
static void hm_mix(uint64_t x) { g_digest = (g_digest ^ x) * 0x100000001b3ULL; }

static void hm_digest_merge(const uint32_t *ids, const float *vals, uint32_t rows,
                            uint32_t k_out) {
    hm_mix(rows);
    hm_mix(k_out);
    const size_t n = size_t(rows) * k_out;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &vals[i], sizeof(bits));
        hm_mix(ids[i]);
        hm_mix(bits);
    }
}

static void hm_digest_select(hm_engine_status_t st, const uint32_t *tok, const double *prob,
                             const SeqState::SparseQRow *sparse) {
    hm_mix(uint64_t(st));
    if (tok) hm_mix(*tok);
    if (prob) {
        uint64_t bits = 0;
        std::memcpy(&bits, prob, sizeof(bits));
        hm_mix(bits);
    }
    if (sparse) {
        hm_mix(sparse->count);
        for (uint32_t i = 0; i < sparse->count; ++i) {
            uint64_t bits = 0;
            std::memcpy(&bits, &sparse->probs[i], sizeof(bits));
            hm_mix(sparse->ids[i]);
            hm_mix(bits);
        }
    }
}

#include "funcs.inc"
#include "variants.inc"

#define HM_RUN(NS, CALL, IMPL, TAG)                                                     \
    if (impl == IMPL && which == TAG) {                                                 \
        NS::CALL();                                                                     \
        std::printf("%s %s digest=%016llx\n", IMPL, TAG, (unsigned long long)g_digest); \
        return 0;                                                                        \
    }

int main(int argc, char **argv) {
    const std::string impl = argc > 1 ? argv[1] : "base";
    const std::string which = argc > 2 ? argv[2] : "new";
    HM_RUN(base_new, test_dspine2_merge_unordered_sequence, "base", "new")
    HM_RUN(cand_new, test_dspine2_merge_unordered_sequence, "cand", "new")
    HM_RUN(rev_new, test_dspine2_merge_unordered_sequence, "rev", "new")
    HM_RUN(nz_new, test_dspine2_merge_unordered_sequence, "nz", "new")
    HM_RUN(nomask_new, test_dspine2_merge_unordered_sequence, "nomask", "new")
    HM_RUN(base_old, existing_unordered_checks, "base", "old")
    HM_RUN(cand_old, existing_unordered_checks, "cand", "old")
    HM_RUN(rev_old, existing_unordered_checks, "rev", "old")
    HM_RUN(nz_old, existing_unordered_checks, "nz", "old")
    HM_RUN(nomask_old, existing_unordered_checks, "nomask", "old")
    std::fprintf(stderr, "usage: harness <base|cand|rev|nz|nomask> <new|old>\n");
    return 2;
}
