// y11 CPU shim: runs the VERBATIM permanent test body from
// runtime/tests/test_runtime.cpp against the REAL production functions extracted
// from runtime/src/dspine2.cpp and runtime/src/math.cpp. Verification artifact
// only; not part of the production patch. No HIP, no device.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

// Constants copied from runtime/src/runtime_internal.hpp.
constexpr int kVocab = 129280;
constexpr int kDspine2Block = 8;
constexpr unsigned kDspine2Rows = 8;
constexpr uint32_t kDspine2Pass1TopK = 1024;
constexpr uint32_t kDspine2Slots = 16;

enum hm_engine_status_t {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_CAPACITY = 2,
    HM_ENGINE_E_LOAD = 3,
    HM_ENGINE_E_HIP = 4,
    HM_ENGINE_E_PROTOCOL = 5,
};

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
void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                        float top_p, std::vector<double> &probs);
uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng);

struct SeqState {
    uint32_t seq_id = 0;
    int slot = -1;
    bool active = false;
    uint32_t emitted = 0;
    SampleParams sp;
    struct SparseQRow {
        uint32_t count = 0;
        uint32_t ids[kDspine2Pass1TopK]{};
        double probs[kDspine2Pass1TopK]{};
    };
    std::vector<SparseQRow> pending_q_sparse;
};

struct DraftBatch {
    struct Slot {
        unsigned base, count, anchor, slot, pos;
    };
};

struct Dspine2Batch {
    struct Slot {
        unsigned count, anchor, slot, pos;
        const uint16_t *previous;
        const int32_t *picks;
    } slots[kDspine2Slots]{};
    unsigned size = 0;
    unsigned rows() const { return size * kDspine2Rows; }
    bool add(const DraftBatch::Slot &s, const uint16_t *previous, const int32_t *picks) {
        if (size == kDspine2Slots || !s.count || s.count > kDspine2Block) return false;
        slots[size++] = {s.count, s.anchor, s.slot, s.pos, previous, picks};
        return true;
    }
};

struct ModelWeights {
    struct Dspine2W {};
};

struct Engine {
    struct {
        std::unique_ptr<ModelWeights::Dspine2W> dspine2;
    } w;
    std::vector<SeqState *> slot_seq;
    std::vector<double> p_probs_buf;
};

// Production declarations, verbatim from runtime/src/runtime_internal.hpp.
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered = true, size_t rank_stride = 0);
void dspine2_merge_topk_gathered(const uint8_t *pkt_all, size_t per_rank_bytes, uint32_t rows,
                                 uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids,
                                 float *out_vals, bool ordered, uint32_t max_depth);
hm_engine_status_t dspine2_select_token(Engine &e, SeqState &seq, const uint32_t *cand_ids,
                                        const float *cand_scores, uint32_t k_cand, bool greedy,
                                        uint64_t step_id, uint32_t depth,
                                        SeqState::SparseQRow *out_sparse, uint32_t *out_tok,
                                        double *out_prob = nullptr);
hm_engine_status_t dspine2_pass1_prefix_lengths(Engine &e, const Dspine2Batch &batch,
                                                const uint32_t *merged_ids,
                                                const float *merged_vals, uint32_t k_cand,
                                                double min_cum_prob, uint8_t *out_k);

// math.cpp's exact_exp_into only reaches its thread pool when n >= 4096. Every
// build_distribution call in this test passes n <= kDspine2Pass1TopK = 1024, so
// the pool is unreachable. This stub aborts if that assumption is ever violated,
// and it keeps the shim at one job (no threads spawned).
struct ExpPool {
    static ExpPool &instance() {
        static ExpPool p;
        return p;
    }
    void run(const float *, double *, int n, double, double) {
        if (n >= 4096) {
            std::fprintf(stderr, "ExpPool unexpectedly reached with n=%d\n", n);
            std::exit(3);
        }
    }
};

#include "gen_dspine2.inc"
#include "gen_math.inc"

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #expr);           \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#include "gen_test_fn.inc"

int main() {
    test_dspine2_pass1_merge_row_skip();
    std::printf("PERMANENT TEST BODY OK\n");
    return 0;
}
