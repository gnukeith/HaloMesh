#pragma once

#include "halomesh_ocr.h"
#include "model.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::ocr {

struct SmartResizeResult {
    uint32_t resized_h = 0;
    uint32_t resized_w = 0;
    uint32_t grid_h = 0;
    uint32_t grid_w = 0;
    uint32_t merged_h = 0;
    uint32_t merged_w = 0;
    uint32_t num_patches = 0;
    uint32_t num_visual_tokens = 0;
};

struct VisionOutput {
    SmartResizeResult geom;
    // [num_visual_tokens, llm_hidden_size] in FP32 (ready for ERNIE input embedding splice).
    std::vector<float> visual_embeds;
    double elapsed_ms = 0.0;
};

// Optional bit-exact N32_K2 packed views for Zen 5 12x32 VDPBF16PS acceleration.
// Original read-only mmap in RecognitionModel stays completely intact and untouched.
struct PackedVisionWeights {
    bool enabled = false;
    std::vector<uint16_t> patch_w;
    struct Layer {
        std::vector<uint16_t> q_w, k_w, v_w, out_w, fc1_w, fc2_w;
    };
    std::vector<Layer> layers;
    std::vector<uint16_t> ar_l1_w, ar_l2_w;

    void build(const RecognitionModel &model);
    void clear();
};

// Validates dimensions and computes exact NaViT smart_resize geometry.
// Fails closed if height==0, width==0, or aspect ratio >= 200.
hm_ocr_status_t compute_smart_resize(uint32_t src_h, uint32_t src_w, uint32_t patch_size,
                                     uint32_t merge_size, uint32_t min_pixels, uint32_t max_pixels,
                                     SmartResizeResult &out, std::string &err);

// Decode PNG/JPEG/WebP bytes to RGB8 with strict magic-byte dispatch and pre-decode dimension caps.
hm_ocr_status_t decode_encoded_image_rgb8(const uint8_t *bytes, size_t len,
                                          std::vector<uint8_t> &out_rgb, uint32_t &out_w,
                                          uint32_t &out_h, std::string &err);

// Separable Catmull-Rom bicubic resize (PIL.Image.BICUBIC, a=-0.5) on RGB8.
void resize_bicubic_rgb8(const uint8_t *src, uint32_t sw, uint32_t sh, uint32_t src_stride,
                         uint32_t dw, uint32_t dh, std::vector<uint8_t> &dst);

// Interpolates [pos_grid * pos_grid, hidden] BF16 position table via bilinear align_corners=false.
void interpolate_pos_embedding_2d(const uint16_t *pos_bf16, uint32_t pos_grid, uint32_t hidden,
                                  uint32_t grid_h, uint32_t grid_w, std::vector<float> &out);

// Computes 2D SigLIP RoPE cos/sin tables [num_patches, head_dim/2] in FP32.
void build_vision_rope_2d(uint32_t grid_h, uint32_t grid_w, uint32_t head_dim, double theta,
                          std::vector<float> &cos_half, std::vector<float> &sin_half);

// Applies NeoX split-half 2D RoPE in-place in FP32 to [num_patches, num_heads * head_dim].
void apply_vision_rope_2d_inplace(float *qk, uint32_t num_patches, uint32_t num_heads,
                                  uint32_t head_dim, const float *cos_half, const float *sin_half);

// Runs full PaddleOCR-VL-1.8 vision preprocessing + 27-layer NaViT SigLIP encoder +
// post_layernorm + mlp_AR pre_norm + 2x2 spatial merge + projector.
// Checks cancel_flag (optional) between layers for responsive owner purge.
hm_ocr_status_t run_vision_encoder(const RecognitionModel &model,
                                   const PackedVisionWeights *packed, const uint8_t *rgb,
                                   uint32_t src_w, uint32_t src_h, uint32_t src_stride,
                                   uint32_t min_pixels, uint32_t max_pixels, int threads,
                                   const std::atomic<bool> *cancel_flag, VisionOutput &out,
                                   std::string &err, std::chrono::steady_clock::time_point deadline =
                                       std::chrono::steady_clock::time_point::max());

} // namespace hm::ocr
