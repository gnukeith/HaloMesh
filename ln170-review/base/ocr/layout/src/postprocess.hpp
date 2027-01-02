// PP-DocLayoutV4 postprocessing: quad decoding, D2RO/S2R reading order,
// exact quad NMS/containment/overlap filtering, and deformation rectification.
#pragma once

#include "halomesh_ocr_layout.h"
#include "model.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::layout {

struct PostprocessOptions {
    float score_threshold = 0.3f;
    bool enable_nms = true;
    bool enable_merge_bboxes = true;
    bool enable_filter_overlap = true;
    bool enable_large_image_filter = true;
    bool enable_deform_rectify = false;
    bool use_chart_recognition = false;
    bool use_seal_recognition = false;
    float deform_conf_thresh = 0.9f;
    float deform_min_roll = 2.0f;
    float deform_min_shear = 2.0f;
    float deform_min_keystone = 2.0f;
    float unclip_ratio_w = 1.0f;
    float unclip_ratio_h = 1.0f;
};

struct PageCorrectionPlan {
    bool has_homography = false;
    std::array<double, 9> homography = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    int rot90_k = 0; // 0..3 quarter turns when !has_homography
};

struct DecodedRegion {
    uint32_t reading_order = 0;
    uint32_t class_id = 0;
    hm_ocr_task_t suggested_task = HM_OCR_TASK_OCR;
    float score = 0.0f;
    float bbox_xyxy[4] = {0, 0, 0, 0};
    float quad_xy[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    bool is_rectified = false;
    std::vector<uint8_t> rectified_rgb;
    uint32_t rectified_width = 0;
    uint32_t rectified_height = 0;
};

struct PostprocessResult {
    std::vector<DecodedRegion> regions;
    hm_layout_warp_params_t warp_params{};
};

// Exact 2D quad polygon math (convex, concave, and self-intersecting bowties).
double quad_shoelace_area(const float quad_xy[8]) noexcept;
double quad_valid_area(const float quad_xy[8]) noexcept;
double quad_intersection_area(const float q1[8], const float q2[8]) noexcept;

// Exact D2RO / S2R reading-order decoder (DFS cycle removal + connected components +
// Kahn topological sort with Borda-count tie breaking + component vote sorting).
// Returns 0-based reading order rank per entry in `query_indices`.
std::vector<uint32_t> decode_reading_order(const std::vector<uint32_t> &query_indices,
                                           const float *rel_logits_full,
                                           const float *succ_logits_full,
                                           size_t num_queries);

// Exact PaddleX plan_page_correction / build_page_homography port.
PageCorrectionPlan plan_page_correction(uint32_t page_w,
                                        uint32_t page_h,
                                        const std::array<float, 5> &warp_params,
                                        float conf_thresh,
                                        float min_roll,
                                        float min_shear,
                                        float min_keystone) noexcept;

// Full postprocessing pipeline from raw ForwardOutput + source RGB8 page image.
PostprocessResult postprocess_layout(const ForwardOutput &fwd,
                                     const ModelConfig &cfg,
                                     const PostprocessOptions &opt,
                                     const uint8_t *src_rgb,
                                     uint32_t page_w,
                                     uint32_t page_h,
                                     uint32_t src_stride);

// Reject any non-finite score, box, quad coordinate, or warp parameter before publishing output.
bool validate_postprocess_finite(const PostprocessResult &post, std::string &err);

} // namespace hm::layout
