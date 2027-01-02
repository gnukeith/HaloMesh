// Strict PP-DocLayoutV4 config.json and preprocessor_config.json parser/validator.
#pragma once

#include "halomesh_ocr.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace hm::layout {

struct BackboneConfig {
    uint32_t num_channels = 3;
    std::array<uint32_t, 3> stem_channels = {3, 32, 48};
    std::array<uint32_t, 5> stem_strides = {2, 1, 1, 2, 1};
    std::vector<uint32_t> stage_in_channels;
    std::vector<uint32_t> stage_mid_channels;
    std::vector<uint32_t> stage_out_channels;
    std::vector<uint32_t> stage_num_blocks;
    std::vector<uint32_t> stage_num_layers;
    std::vector<uint32_t> stage_kernel_size;
    std::vector<uint32_t> stage_downsample_strides;
    std::vector<bool> stage_downsample;
    std::vector<bool> stage_light_block;
    std::vector<uint32_t> out_stage_indices; // 0-based stage indices matching out_features
    bool use_learnable_affine_block = false;
};

struct PreprocessorConfig {
    uint32_t height = 800;
    uint32_t width = 800;
    uint32_t resample = 3;
    bool do_resize = true;
    bool do_rescale = true;
    bool do_normalize = true;
    float rescale_factor = 1.0f / 255.0f;
    std::array<float, 3> image_mean = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> image_std = {1.0f, 1.0f, 1.0f};
};

struct ModelConfig {
    BackboneConfig backbone;
    PreprocessorConfig preproc;

    uint32_t hidden_size = 256;
    uint32_t encoder_hidden_dim = 256;
    std::vector<uint32_t> encoder_in_channels;
    std::vector<uint32_t> feat_strides;
    std::vector<uint32_t> encode_proj_layers;
    uint32_t encoder_layers = 1;
    uint32_t encoder_ffn_dim = 1024;
    uint32_t encoder_attention_heads = 8;
    float positional_encoding_temperature = 10000.0f;
    bool normalize_before = false;
    float hidden_expansion = 1.0f;

    std::vector<uint32_t> decoder_in_channels;
    uint32_t decoder_layers = 6;
    uint32_t decoder_ffn_dim = 1024;
    uint32_t decoder_attention_heads = 8;
    uint32_t decoder_n_points = 4;
    uint32_t num_feature_levels = 3;
    uint32_t num_queries = 300;
    uint32_t num_coords = 10;
    uint32_t num_labels = 25;
    uint32_t global_pointer_head_size = 64;

    float batch_norm_eps = 1e-5f;
    float layer_norm_eps = 1e-5f;

    bool deform_pred = true;
    uint32_t deform_level = 1;
    uint32_t deform_conv_width = 128;
    uint32_t deform_kbins = 41;
    float deform_krange = 1.5f;

    bool use_s2r = true;
    uint32_t s2r_steps = 3;
    float s2r_damping = 0.5f;

    std::vector<std::string> id2label;
};

// Reads and strictly validates config.json + preprocessor_config.json in model_dir.
// Rejects missing keys, unsupported architectures/activations/dtypes, and invalid shapes.
hm_ocr_status_t load_model_config(std::string_view model_dir, ModelConfig &out, std::string &err);

// Canonical 25 class labels for PP-DocLayoutV4 (index 0..24).
const char *canonical_class_name(uint32_t class_id) noexcept;

} // namespace hm::layout
