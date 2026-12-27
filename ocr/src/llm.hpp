#pragma once

#include "halomesh_ocr.h"
#include "model.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::ocr {

// Optional bit-exact N32_K2 packed views for ERNIE-4.5-0.3B layers + untied lm_head.
struct PackedLlmWeights {
    bool enabled = false;
    struct Layer {
        std::vector<uint16_t> q_w, k_w, v_w, o_w, gate_w, up_w, down_w;
    };
    std::vector<Layer> layers;
    std::vector<uint16_t> lm_head_w;

    void build(const RecognitionModel &model);
    void clear();
};

// Strictly per-request / per-owner BF16 KV cache (18,432 B/token for ERNIE-4.5-0.3B).
// Always scrubbed via explicit_bzero on reset, rollback tail, or destruction.
class KvCache {
public:
    KvCache() = default;
    ~KvCache() { scrub_and_release(); }
    KvCache(const KvCache &) = delete;
    KvCache &operator=(const KvCache &) = delete;

    bool init(uint32_t num_layers, uint32_t max_seq_len, uint32_t kv_dim);
    void reset();
    void rollback(uint32_t new_seq_len);
    void scrub_and_release();

    uint32_t num_layers() const { return num_layers_; }
    uint32_t max_seq_len() const { return max_seq_len_; }
    uint32_t kv_dim() const { return kv_dim_; }
    uint32_t seq_len() const { return seq_len_; }
    void set_seq_len(uint32_t len) { seq_len_ = len; }

    uint16_t *k_ptr(uint32_t layer, uint32_t pos) {
        return k_data_.data() + (static_cast<size_t>(layer) * max_seq_len_ + pos) * kv_dim_;
    }
    const uint16_t *k_ptr(uint32_t layer, uint32_t pos) const {
        return k_data_.data() + (static_cast<size_t>(layer) * max_seq_len_ + pos) * kv_dim_;
    }
    uint16_t *v_ptr(uint32_t layer, uint32_t pos) {
        return v_data_.data() + (static_cast<size_t>(layer) * max_seq_len_ + pos) * kv_dim_;
    }
    const uint16_t *v_ptr(uint32_t layer, uint32_t pos) const {
        return v_data_.data() + (static_cast<size_t>(layer) * max_seq_len_ + pos) * kv_dim_;
    }

private:
    uint32_t num_layers_ = 0;
    uint32_t max_seq_len_ = 0;
    uint32_t kv_dim_ = 0;
    uint32_t seq_len_ = 0;
    std::vector<uint16_t> k_data_;
    std::vector<uint16_t> v_data_;
};

// Precomputed exact 3D mRoPE frequency and per-position cos/sin tables reused
// across all decoder layers in one forward call (zero per-layer allocations or trig).
struct MropeTable {
    uint32_t head_dim = 0;
    double rope_theta = 0.0;
    std::vector<float> inv_freq;
    std::vector<float> cos_tbl;
    std::vector<float> sin_tbl;

    ~MropeTable() { scrub(); }
    void build(uint32_t num_tokens, uint32_t hd, const std::array<uint32_t, 3> &mrope_section,
               double theta, const int32_t *pos_t, const int32_t *pos_h, const int32_t *pos_w,
               bool bf16);
    void scrub();
};

// Reusable per-worker scratch workspace for ERNIE forward passes (zero hot-loop heap churn).
struct LlmWorkspace {
    std::vector<float> hidden, norm_f32, q_buf, k_buf, v_buf, attn_out, proj_buf;
    std::vector<float> gate_buf, up_buf, scores, final_norm;
    std::vector<uint16_t> act_bf16;
    std::vector<uint32_t> ap_buf;
    MropeTable mrope;

    ~LlmWorkspace() { scrub(); }
    void ensure_capacity(uint32_t max_batch, uint32_t max_seq, const ModelConfig &cfg,
                         bool use_packed);
    void scrub();
};

// Builds exact 3D mRoPE position IDs (T, H, W) and mrope_position_delta for a multimodal prompt.
hm_ocr_status_t build_mrope_positions(const std::vector<int32_t> &prompt_ids,
                                      uint32_t image_token_id, uint32_t merged_h,
                                      uint32_t merged_w, std::vector<int32_t> &pos_t,
                                      std::vector<int32_t> &pos_h, std::vector<int32_t> &pos_w,
                                      int32_t &rope_delta, std::string &err);

// Applies NeoX split-half 3D mRoPE (mrope_section = [16, 24, 24]) in-place.
void apply_mrope_3d_inplace(float *qk, uint32_t num_tokens, uint32_t num_heads, uint32_t head_dim,
                            const std::array<uint32_t, 3> &mrope_section, double rope_theta,
                            const int32_t *pos_t, const int32_t *pos_h, const int32_t *pos_w,
                            bool bf16 = false);

void apply_mrope_3d_with_table(float *qk, uint32_t num_tokens, uint32_t num_heads,
                               uint32_t head_dim, const MropeTable &table, bool bf16);

// Runs ERNIE-4.5-0.3B on `num_tokens` input embeddings [num_tokens, hidden_size], appends K/V to
// `kv` starting at `kv.seq_len()`, and widens BF16 logits to FP32 for the last `logits_rows` tokens
// (1 for prefill/single-step decode, `num_tokens` for multi-token speculative verification).
// Guaranteed 0-ULP identical row outputs between single-step (B=1) and batched verify (B=K+1).
hm_ocr_status_t run_llm_forward(const RecognitionModel &model, const PackedLlmWeights *packed,
                                KvCache &kv, LlmWorkspace &ws, const float *input_embeds,
                                uint32_t num_tokens, const int32_t *pos_t, const int32_t *pos_h,
                                const int32_t *pos_w, uint32_t logits_rows, int threads,
                                const std::atomic<bool> *cancel_flag,
                                std::vector<float> &out_logits, std::string &err);

// Convenience: looks up BF16 token embeddings [num_tokens] -> FP32 [num_tokens, hidden_size],
// optionally splicing `visual_embeds` into contiguous `image_token_id` positions.
hm_ocr_status_t gather_input_embeddings(const RecognitionModel &model, const int32_t *token_ids,
                                        uint32_t num_tokens, const float *visual_embeds,
                                        uint32_t num_visual_tokens,
                                        std::vector<float> &out_embeds, std::string &err);

// Greedy argmax over FP32 logits [vocab_size]; lowest token ID wins exact ties.
// Returns -1 if any logit is non-finite.
int32_t argmax_logits_f32(const float *logits, uint32_t vocab_size);

} // namespace hm::ocr
