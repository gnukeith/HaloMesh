// Native FP32 PP-DocLayoutV4 weight bindings and full forward pass.
#pragma once

#include "config.hpp"
#include "halomesh_ocr.h"
#include "halomesh_ocr_layout.h"
#include "ops.hpp"
#include "safetensors.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace hm::layout {

struct ConvBnWeights {
    const float *weight = nullptr;
    ops::BatchNormParams bn{};
    uint32_t c_in = 0;
    uint32_t c_out = 0;
    uint32_t k = 1;
    uint32_t stride = 1;
    uint32_t pad = 0;
    bool depthwise = false;
    ops::Act act = ops::Act::None;
};

struct LinearWeights {
    const float *weight = nullptr; // [out_features, in_features]
    const float *bias = nullptr;   // [out_features]
    std::vector<float> packed_weight; // exact kLinearPanelN=32 panel-transposed copy (no padding)
    uint32_t in_features = 0;
    uint32_t out_features = 0;
};

struct ConvBiasWeights {
    const float *weight = nullptr;
    const float *bias = nullptr;
    uint32_t c_in = 0;
    uint32_t c_out = 0;
    uint32_t k = 1;
    uint32_t pad = 0;
    uint32_t dilation = 1;
};

struct MlpHeadWeights {
    std::vector<LinearWeights> layers;
};

struct SelfAttnWeights {
    LinearWeights q_proj;
    LinearWeights k_proj;
    LinearWeights v_proj;
    LinearWeights out_proj;
};

struct RepVggWeights {
    ConvBnWeights conv1; // 3x3
    ConvBnWeights conv2; // 1x1
};

struct CspRepWeights {
    ConvBnWeights conv1;
    ConvBnWeights conv2;
    std::array<RepVggWeights, 3> bottlenecks;
};

struct AifiLayerWeights {
    SelfAttnWeights self_attn;
    ops::LayerNormParams self_attn_ln;
    LinearWeights fc1;
    LinearWeights fc2;
    ops::LayerNormParams final_ln;
};

struct MsDeformAttnWeights {
    LinearWeights sampling_offsets;
    LinearWeights attention_weights;
    LinearWeights value_proj;
    LinearWeights output_proj;
};

struct DecoderLayerWeights {
    SelfAttnWeights self_attn;
    ops::LayerNormParams self_attn_ln;
    MsDeformAttnWeights encoder_attn;
    ops::LayerNormParams encoder_attn_ln;
    LinearWeights fc1;
    LinearWeights fc2;
    ops::LayerNormParams final_ln;
};

struct GlobalPointerWeights {
    LinearWeights q_proj;
    LinearWeights k_proj;
};

struct HgBlockLayerWeights {
    bool light = false;
    ConvBnWeights conv;  // if !light
    ConvBnWeights conv1; // if light (1x1 no act)
    ConvBnWeights conv2; // if light (kxk dw relu)
};

struct HgBlockWeights {
    bool residual = false;
    std::vector<HgBlockLayerWeights> layers;
    ConvBnWeights agg_squeeze;
    ConvBnWeights agg_excite;
};

struct HgStageWeights {
    bool has_downsample = false;
    ConvBnWeights downsample;
    std::vector<HgBlockWeights> blocks;
};

struct ForwardOutput {
    std::vector<float> logits;                 // [num_queries, num_labels]
    std::vector<float> pred_boxes;             // [num_queries, 10] sigmoid space
    std::vector<float> relative_order_logits;  // [num_queries, num_queries]
    std::vector<float> successor_order_logits; // [num_queries, num_queries]
    bool has_warp_params = false;
    std::array<float, 5> warp_params = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; // roll, conf, shear, kx, ky
};

struct StageStats {
    std::string name;
    size_t count = 0;
    bool all_finite = false;
    float min_val = 0.0f;
    float max_val = 0.0f;
    double l2_norm = 0.0;
};

struct ForwardDiagnostics {
    std::vector<StageStats> stages;
};

class PPDocLayoutV4Model {
public:
    PPDocLayoutV4Model() = default;
    ~PPDocLayoutV4Model() = default;

    PPDocLayoutV4Model(const PPDocLayoutV4Model &) = delete;
    PPDocLayoutV4Model &operator=(const PPDocLayoutV4Model &) = delete;

    // Loads config + read-only mmap'd safetensors and binds/verifies every single
    // active F32 tensor (858) and audits dead aux F32 (31) + I64 (42) tensors.
    hm_ocr_status_t load(std::string_view model_dir,
                         bool check_f32_finite,
                         std::string &err,
                         bool prepack_linear = true);

    void close() noexcept;
    bool is_loaded() const noexcept { return loaded_; }

    const ModelConfig &config() const noexcept { return cfg_; }
    hm_layout_model_info_t info() const noexcept { return info_; }

    // Runs full native FP32 inference on preprocessed CHW input [3, H, W].
    // Optional `check_abort` callback is invoked between major stages to support
    // cancellation and timeout checks; returning non-OK aborts immediately.
    hm_ocr_status_t forward(const ops::ExecPool &pool,
                            const float *input_chw,
                            size_t input_h,
                            size_t input_w,
                            ForwardOutput &out,
                            const std::function<hm_ocr_status_t()> &check_abort,
                            ForwardDiagnostics *diag,
                            std::string &err) const;

private:
    bool loaded_ = false;
    ModelConfig cfg_;
    SafeTensorsFile st_;
    hm_layout_model_info_t info_{};

    // Backbone weights.
    ConvBnWeights stem1_, stem2a_, stem2b_, stem3_, stem4_;
    std::vector<HgStageWeights> stages_;

    // Encoder input projections & hybrid encoder.
    std::vector<ConvBnWeights> enc_in_proj_;
    std::vector<std::vector<AifiLayerWeights>> aifi_;
    std::vector<ConvBnWeights> lateral_convs_;
    std::vector<CspRepWeights> fpn_blocks_;
    std::vector<ConvBnWeights> downsample_convs_;
    std::vector<CspRepWeights> pan_blocks_;

    // Decoder input projections & encoder proposal heads.
    std::vector<ConvBnWeights> dec_in_proj_;
    LinearWeights enc_output_linear_;
    ops::LayerNormParams enc_output_ln_;
    LinearWeights enc_score_head_;
    MlpHeadWeights enc_bbox_head_;

    // Decoder layers & heads.
    MlpHeadWeights query_pos_head_;
    std::vector<DecoderLayerWeights> dec_layers_;
    std::vector<MlpHeadWeights> dec_bbox_embed_;
    LinearWeights dec_class_embed_last_;

    // Reading order heads + S2R.
    LinearWeights rel_order_proj_last_;
    GlobalPointerWeights rel_global_pointer_;
    LinearWeights succ_order_proj_last_;
    GlobalPointerWeights succ_global_pointer_;
    float s2r_closure_weight_ = 0.0f;

    // Optional deformation head.
    bool has_deform_ = false;
    const float *deform_bin_centers_ = nullptr;
    std::array<ConvBiasWeights, 4> deform_body_;

    // Precomputed fixed-resolution static buffers (25x25 AIFI pos embed + 13125x10 anchors).
    std::vector<float> aifi_pos_embed_;
    size_t aifi_pos_h_ = 0;
    size_t aifi_pos_w_ = 0;
};

} // namespace hm::layout
