#pragma once

#include "halomesh_ocr.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::ocr {

inline constexpr uint64_t kCropPlanGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kCropPlanMinHeadroomBytes = 3ull * kCropPlanGiB;
inline constexpr uint32_t kCropPlanMaxRegions = 300u;
inline constexpr uint32_t kCropPlanMaxVisualTokens = 2048u;
inline constexpr uint32_t kCropPlanDefaultMaxContext = 32768u;

// Model shape parameters used for deterministic KV, scratch, and MAC accounting.
// Defaults match native BF16 PaddleOCR-VL-1.8 (27L ViT + 18L ERNIE-4.5-0.3B).
struct CropModelShape {
    uint32_t patch_size = 14u;
    uint32_t spatial_merge_size = 2u;
    uint32_t vis_layers = 27u;
    uint32_t vis_hidden = 1152u;
    uint32_t vis_intermediate = 4304u;
    uint32_t llm_layers = 18u;
    uint32_t llm_hidden = 1024u;
    uint32_t llm_intermediate = 3072u;
    uint32_t llm_heads = 16u;
    uint32_t llm_kv_heads = 2u;
    uint32_t llm_head_dim = 128u;
    uint32_t vocab_size = 103424u;
    uint32_t max_context_tokens = kCropPlanDefaultMaxContext;
    uint32_t min_pixels = HM_OCR_DEFAULT_MIN_PIXELS;
    uint32_t max_pixels = HM_OCR_DEFAULT_MAX_PIXELS;
    uint32_t default_max_new_tokens = HM_OCR_DEFAULT_MAX_NEW_TOKENS;
};

// One candidate CPU rank. Remote ranks are never activated implicitly.
struct CpuRankDescriptor {
    uint32_t rank_id = 0u;
    bool available = false;
    bool explicitly_admitted = false;
    uint32_t max_concurrent_crops = 1u;
    uint64_t available_mem_bytes = 0u;
    uint64_t reserved_static_bytes = 0u;
    uint64_t max_kv_and_scratch_bytes = 0u;
};

struct CropPlanPolicy {
    uint32_t coordinator_rank_id = 0u;
    bool allow_remote_ranks = false;
    bool fail_on_unavailable_rank = true;
    uint64_t min_headroom_bytes = kCropPlanMinHeadroomBytes;
    uint32_t max_batch_crops = 8u;
};

// Shape description for one crop in canonical reading order.
// Either visual_tokens > 0 (pre-computed merged tokens) or (src_width, src_height) > 0.
struct CropSpec {
    uint32_t reading_order = 0u;
    hm_ocr_task_t task = HM_OCR_TASK_OCR;
    uint32_t src_width = 0u;
    uint32_t src_height = 0u;
    uint32_t visual_tokens = 0u;
    uint32_t text_tokens = 0u;       // 0 -> exact prompt token count for task (13, or 14 for seal)
    uint32_t max_new_tokens = 0u;    // 0 -> model.default_max_new_tokens
    uint32_t max_pixels_override = 0u;
    bool visual_tokens_upper_bound = false; // true for un-decoded encoded inputs
};

struct PlannedCrop {
    uint32_t canonical_index = 0u;   // index in caller's crop array (0..n-1)
    uint32_t reading_order = 0u;     // D2RO canonical reading order (0..n-1)
    uint32_t rank_id = 0u;
    uint32_t batch_id = 0u;
    hm_ocr_task_t task = HM_OCR_TASK_OCR;
    uint32_t visual_tokens = 0u;
    bool visual_tokens_upper_bound = false;
    uint32_t prompt_tokens = 0u;
    uint32_t max_new_tokens = 0u;
    uint64_t estimated_macs = 0u;
    uint64_t kv_bytes = 0u;
    uint64_t scratch_bytes = 0u;
};

struct PlannedBatch {
    uint32_t rank_id = 0u;
    uint32_t batch_id = 0u;
    hm_ocr_task_t task = HM_OCR_TASK_OCR;
    uint32_t visual_tokens = 0u;
    uint64_t total_macs = 0u;
    uint64_t peak_kv_bytes = 0u;
    uint64_t peak_scratch_bytes = 0u;
    std::vector<uint32_t> canonical_indices;
};

struct RankAssignment {
    uint32_t rank_id = 0u;
    uint64_t total_macs = 0u;
    uint64_t peak_dynamic_bytes = 0u;
    uint64_t remaining_mem_bytes = 0u;
    std::vector<PlannedBatch> batches;
};

struct CropPlan {
    uint64_t owner_id = 0u;
    uint32_t coordinator_rank_id = 0u;
    bool uses_remote_ranks = false;
    uint64_t total_macs = 0u;
    uint64_t makespan_macs = 0u;
    std::vector<PlannedCrop> crops;   // indexed by canonical_index (0..n-1)
    std::vector<RankAssignment> ranks; // sorted by rank_id
};

// Result metadata returned by a local or caller-dispatched CPU worker for one crop.
struct CropOutcome {
    uint64_t owner_id = 0u;
    uint32_t canonical_index = 0u;
    uint32_t reading_order = 0u;
    uint32_t rank_id = 0u;
    hm_ocr_status_t status = HM_OCR_ERR_MODEL;
    uint32_t visual_tokens = 0u;
    uint32_t generated_tokens = 0u;
    uint64_t payload_tag = 0u;
};

// Exact prompt text token count without the image placeholder (14 for seal, 13 otherwise).
uint32_t prompt_text_tokens_for_task(hm_ocr_task_t task);

// Exact BF16 KV bytes per context token (18,432 B for ERNIE-4.5-0.3B).
uint64_t kv_bytes_per_token(const CropModelShape &shape);

// Exact integer MACs for one crop (vision + projector + LLM prefill + incremental decode).
// Matches D1_ocr_roofline.py vl_macs_per_region(M, text, outputs, full_logits=False).
hm_ocr_status_t estimate_crop_macs(const CropModelShape &shape, uint32_t visual_tokens,
                                   uint32_t text_tokens, uint32_t out_tokens, uint64_t &out_macs,
                                   std::string &err);

// Bounded per-crop working scratch (visual bridge + RGB staging + vision/LLM temporaries).
uint64_t estimate_crop_scratch_bytes(const CropModelShape &shape, uint32_t visual_tokens,
                                     uint32_t prompt_tokens);

// Helper to build CropSpecs directly from existing hm_ocr_crop_input_t / regions in ocr_api.cpp.
hm_ocr_status_t build_crop_specs_from_inputs(const hm_ocr_crop_input_t *crops, size_t n_crops,
                                             const hm_ocr_layout_region_t *regions_opt,
                                             const CropModelShape &shape,
                                             std::vector<CropSpec> &out_specs, std::string &err);

// Builds a deterministic, shape-aware, memory-bounded CPU crop placement plan.
// Fails closed on cancellation, owner_id == 0, invalid geometry/order, unavailable admitted rank,
// implicit remote activation, or per-rank memory <= min_headroom_bytes after reservation.
hm_ocr_status_t build_crop_plan(uint64_t owner_id, const std::vector<CropSpec> &specs,
                                const std::vector<CpuRankDescriptor> &ranks,
                                const CropPlanPolicy &policy, const CropModelShape &shape,
                                const std::atomic<bool> *cancel_flag, CropPlan &out_plan,
                                std::string &err);

// Validates outcomes against the plan (owner separation, rank match, completeness, status, bounds)
// and reorders them strictly into canonical reading order 0..n-1.
hm_ocr_status_t assemble_crop_outcomes(const CropPlan &plan,
                                       const std::vector<CropOutcome> &outcomes,
                                       const std::atomic<bool> *cancel_flag,
                                       std::vector<CropOutcome> &ordered_out, std::string &err);

} // namespace hm::ocr
