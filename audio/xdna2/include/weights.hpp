#pragma once

#include "bucket_plan.hpp"

#include <cstdint>
#include <string>

namespace hm::st {
struct Header;
}

namespace hm::audio::xdna2 {

inline constexpr size_t kExpectedTotalTensors = 939;
inline constexpr size_t kExpectedBf16Tensors = 915;
inline constexpr size_t kExpectedI64Counters = 24;
inline constexpr uint64_t kDefaultPinnedRamBudgetBytes = 2684354560ull; // 2.5 GiB

struct WeightAuditSummary {
    size_t total_tensors = 0;
    size_t bf16_tensors = 0;
    size_t i64_counters = 0;
    uint64_t file_size = 0;
    uint64_t data_base = 0;
    uint64_t payload_bytes = 0;
    uint64_t encoder_bf16_bytes = 0;
    uint64_t dec_once_bridge_bytes = 0;
    uint64_t dec_once_cross_kv_bytes = 0;
    uint64_t dec_once_chunk_bytes = 0;
    uint64_t dec_step_linear_and_lm_bytes = 0;
    uint64_t dec_step_norm_bytes = 0;
    uint64_t dec_step_active_bytes = 0;
    uint64_t dec_total_bytes = 0;
    uint64_t aux_ctc_head_bytes = 0;
    uint64_t aux_boundary_head_bytes = 0;
    uint64_t preprocessor_bytes = 0;
};

struct WeightBoLayout {
    uint64_t encoder_bo_bytes = 0;
    uint64_t dec_once_bo_bytes = 0;
    uint64_t dec_step_bo_bytes = 0;
    uint64_t aux_ctc_bo_bytes = 0;
    uint64_t activation_and_kv_ring_bytes = 0;
    uint64_t total_pinned_bytes = 0;
    bool fits_ram_budget = false;
};

// Strictly read-only full 939-tensor audit of Cohere Transcribe 2.0 Nano checkpoint.
// Validates config.json, every BF16/I64 tensor name & shape, non-overlapping aligned extents,
// and exact reconciled decoder/encoder/CTC byte totals. Never writes to model files.
bool validate_full_checkpoint(const std::string &model_dir, WeightAuditSummary &summary,
                              hm::st::Header *out_header, std::string &err);

// Computes aligned pinned-BO layout for pure native BF16 execution and checks memory cap.
bool plan_weight_bos(const WeightAuditSummary &summary, bool include_ctc_head,
                     uint64_t ram_budget_bytes, WeightBoLayout &out, std::string &err);

} // namespace hm::audio::xdna2
