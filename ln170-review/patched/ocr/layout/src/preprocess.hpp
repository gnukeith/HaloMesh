// Exact PP-DocLayoutV4 RGB8 -> CHW FP32 bicubic preprocessing (fixed 800x800).
#pragma once

#include "config.hpp"
#include "halomesh_ocr.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hm::layout {

// Resizes RGB8 image (width x height, row stride `stride_bytes`, 0 -> width * 3)
// to cfg.height x cfg.width using exact Keys bicubic interpolation (a = -0.75,
// align_corners=False, antialias=False), rounds/clamps to uint8 [0, 255] matching
// PPDocLayoutV4ImageProcessor, rescales by cfg.rescale_factor, and normalizes to
// CHW FP32 [3, cfg.height, cfg.width].
// Fails closed on null pointer, zero dimensions, stride < width * 3, or pixel_count > max_pixels.
hm_ocr_status_t preprocess_rgb8_to_chw_f32(const uint8_t *rgb,
                                           uint32_t width,
                                           uint32_t height,
                                           uint32_t stride_bytes,
                                           uint32_t max_image_pixels,
                                           const PreprocessorConfig &cfg,
                                           std::vector<float> &out_chw,
                                           std::string &err);

} // namespace hm::layout
