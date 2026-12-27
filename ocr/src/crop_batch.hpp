#pragma once

#include "halomesh_ocr.h"
#include "llm.hpp"
#include "model.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::ocr {

// Optional batched greedy decode path for independent recognition crops.
//
// The projections read each BF16 weight matrix once per batch step for all active
// rows instead of once per row. Per-row arithmetic matches run_llm_forward exactly
// (BF16-rounded projections, norms, residual adds, softmax probabilities, and paired
// V accumulation order); each row keeps its own KV cache, mRoPE positions, generated
// tokens, and stopping state. One shared projection pass requires all rows to select
// the same prefill/decode K-block order, so mixed empty and non-empty KV positions
// fail closed with HM_OCR_ERR_UNSUPPORTED.

struct CropBatchForwardRow {
    uint64_t owner_id = 0u;
    uint32_t row_id = 0u;
    KvCache *kv = nullptr;
    const float *input_embed = nullptr; // [hidden_size], FP32
    int32_t pos_t = 0;
    int32_t pos_h = 0;
    int32_t pos_w = 0;
};

struct CropBatchForwardStats {
    uint64_t projection_calls = 0u;
    uint64_t weight_source_bytes = 0u; // BF16 weights read once for this batch forward
};

// Appends one token per row at each row's own kv.seq_len() (all rows use the same
// model/layer loop) and returns FP32 logits [n_rows, vocab_size].
hm_ocr_status_t run_llm_batch_forward(const RecognitionModel &model,
                                      const PackedLlmWeights *packed,
                                      const CropBatchForwardRow *rows, size_t n_rows,
                                      int threads, const std::atomic<bool> *cancel_flag,
                                      std::vector<float> &out_logits,
                                      CropBatchForwardStats &stats, std::string &err);

struct CropBatchDecodeRow {
    uint64_t owner_id = 0u;
    uint32_t row_id = 0u;
    KvCache *kv = nullptr;
    int32_t first_token = -1;
    int32_t rope_delta = 0;
    uint32_t max_new_tokens = 0u;
    hm_ocr_task_t task = HM_OCR_TASK_OCR;
    bool disable_spec = false;
};

struct CropBatchDecodeResult {
    std::vector<int32_t> tokens;
    bool hit_eos = false;
    bool hit_max_tokens = false;
    uint32_t forward_steps = 0u;
    uint32_t spec_proposed = 0u;
    uint32_t spec_accepted = 0u;
    double decode_ms = 0.0;
};

struct CropBatchDecodeStats {
    uint64_t batch_forward_steps = 0u;
    uint64_t row_forward_steps = 0u;
    uint64_t weight_source_bytes_per_forward = 0u;
    uint64_t batched_weight_bytes_read = 0u;
    uint64_t baseline_weight_bytes_read = 0u;
};

// Lossless batched decode matching greedy single-row decode bit-for-bit per row:
// same first-token/EOS/max/KV-token rules, same per-row arithmetic, distinct
// per-row EOS/max stopping points. When enable_speculative is true, lossless
// suffix/structural drafting is unified with batched verification (honoring per-row
// disable_spec and owner_history isolation). All rows must share one non-zero
// owner_id and must not share KV cache pointers. Malformed batches fail before any
// KV or output mutation. On any failure/cancellation the output rows are cleared
// and each KV cache is rolled back to its input seq_len.
hm_ocr_status_t batch_decode_greedy_exact(const RecognitionModel &model,
                                          const PackedLlmWeights *packed, const Tokenizer &tok,
                                          const CropBatchDecodeRow *rows, size_t n_rows,
                                          int threads, const std::atomic<bool> *cancel_flag,
                                          std::chrono::steady_clock::time_point deadline,
                                          CropBatchDecodeResult *out_rows,
                                          CropBatchDecodeStats &stats, std::string &err,
                                          bool enable_speculative = false,
                                          uint32_t draft_k = 0u,
                                          const std::vector<int32_t> *owner_history = nullptr);

// Request-level view owned by the OCR engine call site.
struct CropBatchEngineView {
    const RecognitionModel *model = nullptr;
    const Tokenizer *tokenizer = nullptr;
    const PackedVisionWeights *packed_vision = nullptr; // enabled optional view or nullptr
    const PackedLlmWeights *packed_llm = nullptr;       // enabled optional view or nullptr
    uint32_t min_pixels = HM_OCR_DEFAULT_MIN_PIXELS;
    uint32_t max_pixels = HM_OCR_DEFAULT_MAX_PIXELS;
    uint32_t max_new_tokens = HM_OCR_DEFAULT_MAX_NEW_TOKENS;
    uint32_t worker_slots = 1u; // parallel per-crop vision/prefill slots within a plan group
    uint32_t threads_per_worker = 1u;
    float dram_cap_gbps = 0.0f;
    bool enable_speculative = false;
    uint32_t speculative_draft_k = HM_OCR_DEFAULT_SPEC_DRAFT_K;
    const std::vector<int32_t> *owner_history = nullptr;
};

struct CropBatchResultItem {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
    bool has_region = false;
    hm_ocr_layout_region_t region{};
};

struct CropBatchRequestStats {
    uint64_t batch_groups = 0u;
    uint64_t batch_forward_steps = 0u;
    uint64_t row_forward_steps = 0u;
    uint64_t weight_source_bytes_per_forward = 0u;
    uint64_t batched_weight_bytes_read = 0u;
    uint64_t baseline_weight_bytes_read = 0u;
};

// Executes a multi-crop request under the optional batched greedy plan:
// vision + prefill per crop (parallel up to worker_slots inside each plan group),
// batched LM greedy decode for the group's rows, then exact baseline result formatting.
// `groups` must be a partition of 0..n_crops-1; malformed crops/groups fail closed with
// empty out_items and no owner-visible partial results.
hm_ocr_status_t run_crop_batch_greedy(const CropBatchEngineView &engine, uint64_t owner_id,
                                      const hm_ocr_crop_input_t *crops, size_t n_crops,
                                      const hm_ocr_layout_region_t *regions_opt,
                                      const std::vector<std::vector<uint32_t>> &groups,
                                      std::chrono::steady_clock::time_point deadline,
                                      std::atomic<bool> *cancel_flag,
                                      std::vector<CropBatchResultItem> &out_items,
                                      std::string &err, CropBatchRequestStats *stats = nullptr);

} // namespace hm::ocr
