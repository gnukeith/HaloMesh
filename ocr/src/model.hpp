#pragma once

#include "halomesh_ocr.h"
#include "safetensors.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::ocr {

struct ModelConfig {
    // ERNIE-4.5-0.3B language backbone
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_hidden_layers = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_key_value_heads = 0;
    uint32_t head_dim = 0;
    uint32_t vocab_size = 0;
    uint32_t max_position_embeddings = 0;
    double rms_norm_eps = 1e-5;
    double rope_theta = 500000.0;
    std::array<uint32_t, 3> mrope_section{16, 24, 24};
    uint32_t pad_token_id = 0;
    uint32_t image_token_id = 100295;
    uint32_t vision_start_token_id = 101305;
    uint32_t vision_end_token_id = 101306;
    uint32_t video_token_id = 101307;

    // NaViT SigLIP vision encoder
    uint32_t vis_hidden_size = 0;
    uint32_t vis_intermediate_size = 0;
    uint32_t vis_num_hidden_layers = 0;
    uint32_t vis_num_attention_heads = 0;
    uint32_t vis_head_dim = 0;
    uint32_t vis_num_channels = 3;
    uint32_t vis_image_size = 384;
    uint32_t vis_patch_size = 14;
    uint32_t vis_spatial_merge_size = 2;
    uint32_t vis_pos_grid = 27;
    double vis_layer_norm_eps = 1e-6;
    double vis_rope_theta = 10000.0;

    // Preprocessor
    uint32_t min_pixels = 112896;
    uint32_t max_pixels = 1003520;
    uint32_t temporal_patch_size = 1;
    double rescale_factor = 1.0 / 255.0;
    std::array<double, 3> image_mean{0.5, 0.5, 0.5};
    std::array<double, 3> image_std{0.5, 0.5, 0.5};

    // Aux packing position embedding rows (32768 for official VL-1.8, inferred strictly from header).
    uint32_t packing_pos_rows = 0;
};

struct Bf16TensorView {
    const uint16_t *data = nullptr;
    uint64_t elements = 0;
    std::vector<uint64_t> shape;
};

struct VisionLayerWeights {
    Bf16TensorView ln1_w, ln1_b;
    Bf16TensorView ln2_w, ln2_b;
    Bf16TensorView q_w, q_b;
    Bf16TensorView k_w, k_b;
    Bf16TensorView v_w, v_b;
    Bf16TensorView out_w, out_b;
    Bf16TensorView fc1_w, fc1_b;
    Bf16TensorView fc2_w, fc2_b;
};

// Preserved checkpoint tensors that are untouched in place and never discarded.
struct PreservedAuxWeights {
    Bf16TensorView packing_position_embedding;
    Bf16TensorView head_probe;
    Bf16TensorView head_ln_w, head_ln_b;
    Bf16TensorView head_attn_in_w, head_attn_in_b;
    Bf16TensorView head_attn_out_w, head_attn_out_b;
    Bf16TensorView head_mlp_fc1_w, head_mlp_fc1_b;
    Bf16TensorView head_mlp_fc2_w, head_mlp_fc2_b;
};

struct MlpArWeights {
    Bf16TensorView pre_norm_w, pre_norm_b;
    Bf16TensorView linear1_w, linear1_b;
    Bf16TensorView linear2_w, linear2_b;
};

struct LlmLayerWeights {
    Bf16TensorView input_ln_w;
    Bf16TensorView post_attn_ln_w;
    Bf16TensorView q_w, k_w, v_w, o_w;
    Bf16TensorView gate_w, up_w, down_w;
};

class RecognitionModel {
public:
    RecognitionModel() = default;
    ~RecognitionModel() { unload(); }
    RecognitionModel(const RecognitionModel &) = delete;
    RecognitionModel &operator=(const RecognitionModel &) = delete;

    // Header + config audit only (does not mmap payload).
    static hm_ocr_status_t validate(const std::string &model_dir, hm_ocr_model_info_t &info,
                                    std::string &err);

    // Maps model.safetensors read-only in place and binds every tensor with zero discards.
    hm_ocr_status_t load(const std::string &model_dir, bool mlock_weights, std::string &err);
    void unload();

    bool is_loaded() const { return loaded_; }
    const ModelConfig &config() const { return cfg_; }
    const hm_ocr_model_info_t &info() const { return info_; }
    const st::MappedFile &mapped() const { return mapped_; }

    const Bf16TensorView &patch_embed_w() const { return patch_embed_w_; }
    const Bf16TensorView &patch_embed_b() const { return patch_embed_b_; }
    const Bf16TensorView &pos_embed_w() const { return pos_embed_w_; }
    const std::vector<VisionLayerWeights> &vision_layers() const { return vision_layers_; }
    const Bf16TensorView &vision_post_ln_w() const { return vision_post_ln_w_; }
    const Bf16TensorView &vision_post_ln_b() const { return vision_post_ln_b_; }
    const PreservedAuxWeights &preserved_aux() const { return aux_; }
    const MlpArWeights &mlp_ar() const { return mlp_ar_; }
    const Bf16TensorView &embed_tokens_w() const { return embed_tokens_w_; }
    const Bf16TensorView &lm_head_w() const { return lm_head_w_; }
    const Bf16TensorView &llm_norm_w() const { return llm_norm_w_; }
    const std::vector<LlmLayerWeights> &llm_layers() const { return llm_layers_; }

private:
    static hm_ocr_status_t parse_configs(const std::string &model_dir, ModelConfig &cfg,
                                         std::string &err);
    static hm_ocr_status_t verify_header_schema(const st::Header &hdr, ModelConfig &cfg,
                                                hm_ocr_model_info_t &info, std::string &err);
    hm_ocr_status_t bind_all_tensors(std::string &err);

    bool loaded_ = false;
    ModelConfig cfg_;
    hm_ocr_model_info_t info_{};
    st::MappedFile mapped_;

    Bf16TensorView patch_embed_w_, patch_embed_b_, pos_embed_w_;
    std::vector<VisionLayerWeights> vision_layers_;
    Bf16TensorView vision_post_ln_w_, vision_post_ln_b_;
    PreservedAuxWeights aux_;
    MlpArWeights mlp_ar_;
    Bf16TensorView embed_tokens_w_, lm_head_w_, llm_norm_w_;
    std::vector<LlmLayerWeights> llm_layers_;
};

} // namespace hm::ocr
