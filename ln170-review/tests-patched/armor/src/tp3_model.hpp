#pragma once

#include "model.hpp"
#include "thread_pool.hpp"
#include "tp3_transport.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hm::tp3 {

struct Tp3Config {
    uint32_t world_size = kWorldSize;
    uint32_t rank = 0;
    uint32_t threads = 1;
    uint32_t max_tokens = 2048;
    bool mlock_weights = false;
    bool pin_threads = false;
    Tp3TransportKind transport_kind = Tp3TransportKind::RoceRdma;
    Tp3ExactnessContract exactness = Tp3ExactnessContract::StrictBaselineZeroUlp;
    Tp3ExecutionMode exec_mode = Tp3ExecutionMode::FullKColumnShardAllGather;
    Tp3WireDtype output_wire_dtype = Tp3WireDtype::Fp32;
    // Optional explicit shard overrides (0 -> auto-derived from model config; for d1-2B
    // H=2048, I=7680, NH=16, NKV=4 this yields 704/672/672 conv and output shards,
    // 2560/2560/2560 FFN shards, 6/5/5 Q heads, and replicated KV heads 0..1, 1..2, 2..3).
    int conv_shards[kWorldSize] = {0, 0, 0};
    int out_shards[kWorldSize] = {0, 0, 0};
    int ffn_shards[kWorldSize] = {0, 0, 0};
    int q_heads[kWorldSize] = {0, 0, 0};
    // Opt in to one fixed-size prefix per rank. Zero retains no prompt state.
    uint32_t prefix_rows = 0;
    // Gather BF16 inputs and FP32 tied output rows before each batch. All ranks must select the same layout.
    bool shard_vocab = false;
};

struct Tp3ShardPlan {
    int conv_shards[kWorldSize] = {0, 0, 0};
    int conv_offsets[kWorldSize] = {0, 0, 0};
    int out_shards[kWorldSize] = {0, 0, 0};
    int out_offsets[kWorldSize] = {0, 0, 0};
    int ffn_shards[kWorldSize] = {0, 0, 0};
    int ffn_offsets[kWorldSize] = {0, 0, 0};
    int q_heads[kWorldSize] = {0, 0, 0};
    int q_head_offsets[kWorldSize] = {0, 0, 0};
    int kv_head_start[kWorldSize] = {0, 0, 0};
    int kv_head_count[kWorldSize] = {0, 0, 0};
    uint32_t total_stages = 0; // 2 * num_layers (= 48 for 24-layer d1-2B)
    size_t packed_n32_linear_bytes[kWorldSize] = {0, 0, 0};
    size_t full_n32_linear_bytes = 0;
    int vocab_begin[kWorldSize] = {};
    int vocab_count[kWorldSize] = {};

    static Tp3Status create(const d1::Config &cfg, const Tp3Config &tp_cfg, Tp3ShardPlan &out,
                            std::string &err);
};

// In-memory raw BF16 weight views for offline oracle & synthetic 3-rank tests (zero model files).
struct RawLayerWeights {
    d1::LayerType type = d1::LayerType::Conv;
    std::vector<uint16_t> op_norm, post_op_norm, ffn_norm, post_ffn_norm;
    std::vector<uint16_t> w1, w2, w3;
    std::vector<uint16_t> conv_in, conv_out, conv_w;
    std::vector<uint16_t> q_proj, k_proj, v_proj, o_proj, gate_proj;
    std::vector<uint16_t> q_norm, k_norm;
};

struct RawModelWeights {
    std::vector<uint16_t> embed;      // [vocab, hidden]
    std::vector<uint16_t> embed_norm; // [hidden]
    // Unique layer weight banks; layer_bank[li] selects which bank layer li uses (enables
    // full-width 2048x7680 24-layer offline testing in bounded RAM without duplicating banks).
    std::vector<RawLayerWeights> banks;
    std::vector<uint32_t> layer_bank; // if empty, defaults to identity 0..layers-1
};

// Multi-owner block-diagonal request descriptor (strict owner isolation, MR=12 aligned).
struct Tp3OwnerRequest {
    std::vector<int> ids;
    int state_len = 0;
    std::vector<int> question;
    std::vector<size_t> answer_slots;
    std::vector<int> option_ids;
    bool pre_cancelled = false;
};

struct Tp3OwnerResult {
    Tp3Status status = Tp3Status::Ok;
    std::vector<float> logits; // [answer_slots.size() * option_ids.size()]
};

// Validates all TP=3 geometry, exactness, wire-dtype, and transport-kind invariants fail-closed.
// Rejects split-K partial-sum execution under StrictBaselineZeroUlp, BF16 output wire truncation,
// TCP fallback, and misaligned shards.
Tp3Status validate_tp3_contract(const d1::Config &cfg, const Tp3Config &tp_cfg,
                                Tp3ShardPlan &out_plan, std::string &err);

// Unsharded single-node 12x32 reference model over RawModelWeights (ground-truth 0-ULP oracle).
class SingleNodeReferenceModel {
public:
    Tp3Status load_from_memory(const d1::Config &cfg, const RawModelWeights &raw, int max_tokens,
                               std::string &err);

    Tp3Status forward_logits(const std::vector<int> &ids, int state_len,
                             const std::vector<int> &question,
                             const std::vector<size_t> &answer_slots,
                             const std::vector<int> &option_ids, std::vector<float> &out,
                             std::string &err) const;

private:
    struct Linear {
        int n = 0, k = 0;
        size_t packed_off = 0;
    };
    struct Layer {
        d1::LayerType type = d1::LayerType::Conv;
        std::vector<uint16_t> op_norm, post_op_norm, ffn_norm, post_ffn_norm;
        Linear w1, w2, w3;
        Linear qkvg, kv, qg, o_proj;
        std::vector<uint16_t> q_norm, k_norm;
        Linear conv_in, conv_out;
        std::vector<float> conv_w_f32;
    };

    void rmsnorm(const float *x, const uint16_t *w, float *y, int dim) const;
    void rope(float *x, int pos, bool full) const;

    d1::Config cfg_;
    int max_tokens_ = 0;
    std::vector<uint16_t> embed_, embed_norm_;
    std::vector<Layer> layers_;
    std::vector<uint16_t> packed_weights_;
    std::vector<float> full_cos_, full_sin_, sliding_cos_, sliding_sin_;
};

// CPU-only 3-way sharded D1 BF16 model executing strictly on the 0-ULP full-K output-column
// shard + lossless AllGather production path (48 exact sync stages for 24-layer d1-2B).
class Tp3Model {
public:
    Tp3Model() = default;
    ~Tp3Model();
    Tp3Model(const Tp3Model &) = delete;
    Tp3Model &operator=(const Tp3Model &) = delete;

    Tp3Status load_from_memory(const d1::Config &cfg, const RawModelWeights &raw,
                               const Tp3Config &tp_cfg, std::string &err);
    Tp3Status load_from_safetensors(const std::string &model_dir, const Tp3Config &tp_cfg,
                                    std::string &err);
    void unload();

    const d1::Config &config() const { return cfg_; }
    const Tp3Config &tp_config() const { return tp_cfg_; }
    const Tp3ShardPlan &shard_plan() const { return plan_; }
    size_t embedding_bytes() const { return embed_.size() * sizeof(uint16_t); }
    uint32_t rank() const { return tp_cfg_.rank; }

    // Single-owner forward pass. On any error, `out` is left completely untouched (fail-closed).
    // A cold call primes prefix_rows. Positive warm_cached_rows must equal prefix_rows,
    // be < T - 12 and match the cached tokens exactly. Serialize calls per model.
    Tp3Status forward_logits(const std::vector<int> &ids, int state_len,
                             const std::vector<int> &question,
                             const std::vector<size_t> &answer_slots,
                             const std::vector<int> &option_ids,
                             std::chrono::steady_clock::time_point deadline,
                             Tp3Transport *transport, std::vector<float> &out, std::string &err,
                             int warm_cached_rows = 0);

    // Multi-owner block-diagonal burst with MR=12 owner-aligned strips and M_cap admission limit.
    // Atomic fail-closed: on any collective/rank/deadline/non-finite error, `results` is untouched.
    Tp3Status forward_logits_burst(const std::vector<Tp3OwnerRequest> &owners, uint32_t m_cap,
                                   std::chrono::steady_clock::time_point deadline,
                                   Tp3Transport *transport, std::vector<Tp3OwnerResult> &results,
                                   std::string &err);

private:
    struct Linear {
        int n = 0, k = 0;
        size_t packed_off = 0;
    };
    struct Layer {
        d1::LayerType type = d1::LayerType::Conv;
        std::vector<uint16_t> op_norm, post_op_norm, ffn_norm, post_ffn_norm;
        Linear w1, w2, w3;
        Linear qkvg, kv, qg, o_proj;
        std::vector<uint16_t> q_norm, k_norm;
        Linear conv_in, conv_out;
        std::vector<float> conv_w_f32; // [L * conv_shard_r]
    };

    Tp3Status begin_forward(Tp3Transport &transport, std::string &err);
    void init_rope_tables();
    void rmsnorm(const float *x, const uint16_t *w, float *y, int dim) const;
    void rope(float *x, int pos, bool full) const;
    Tp3Status check_deadline(std::chrono::steady_clock::time_point deadline,
                             std::string &err) const;

    d1::Config cfg_;
    Tp3Config tp_cfg_;
    Tp3ShardPlan plan_;
    // Model and transport are paired per rank. Never recycle an epoch on reload.
    uint64_t epoch_ = 0;
    bool loaded_ = false;
    bool locked_weights_ = false;
    std::vector<int> prefix_ids_;
    std::vector<float> prefix_hidden_, conv_tail_[2];

    std::unique_ptr<pool::PersistentThreadPool> pool_;
    std::vector<uint16_t> embed_, embed_norm_;
    std::vector<Layer> layers_;
    d1::HugeBuf<uint16_t> packed_weights_;
    std::vector<float> full_cos_, full_sin_, sliding_cos_, sliding_sin_;
};

// Build the exact canonical d1-2B text-tower Config (H=2048, I=7680, NH=16, NKV=4, HD=128, L=24).
d1::Config make_d1_2b_config();

} // namespace hm::tp3
