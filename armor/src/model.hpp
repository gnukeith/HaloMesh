#pragma once

#include "halomesh_armor.h"
#include "halomesh_safetensors.hpp"
#include "thread_pool.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace hm::d1 {

// 2 MiB-aligned buffer with MADV_HUGEPAGE hint to cut dTLB pressure on large buffers.
template <typename T>
struct HugeBuf {
    T *ptr = nullptr;
    size_t count = 0;
    HugeBuf() = default;
    ~HugeBuf() { clear(); }
    HugeBuf(const HugeBuf &) = delete;
    HugeBuf &operator=(const HugeBuf &) = delete;
    bool resize(size_t n);
    void clear() {
        if (ptr) std::free(ptr);
        ptr = nullptr;
        count = 0;
    }
    T *data() { return ptr; }
    const T *data() const { return ptr; }
};

enum class LayerType { Conv, Sliding, Full };

struct Config {
    int hidden = 0;
    int intermediate = 0;
    int vocab = 0;
    int layers = 0;
    int heads = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int sliding_window = 0;
    int conv_l_cache = 0;
    int d1_set_size = 0;
    double norm_eps = 0.0;
    double temp = 1.0;
    double full_theta = 1e6;
    double full_partial = 0.5;
    double sliding_theta = 1e4;
    std::vector<LayerType> layer_types;
};

bool load_config(const std::string &dir, Config &cfg, std::string &err);
bool valid_parameters(const Config &cfg);

// Mask rules from attention.py Sees.rows: full layers are bidirectional over the state
// and within one question; sliding layers stay causal within the window.
inline bool attention_allows(LayerType type, size_t q, size_t kv, size_t state_len,
                             const int *question, int sliding_window) {
    if (type == LayerType::Full) {
        if (q < state_len || kv < state_len) return true;
        int gq = question ? question[q] : -1;
        int gk = question ? question[kv] : -1;
        return gq >= 0 && gq == gk;
    }
    if (kv > q) return false;
    if (type == LayerType::Sliding && sliding_window > 0 &&
        q - kv >= size_t(sliding_window))
        return false;
    return true;
}

// Causal prefix cache for repeated trusted_user_request tokens. Only layers 0-1 and
// the layer-2 pre-attention projections are causal, so later layers still recompute.
struct RequestPrefixSlot {
    std::vector<int> tokens;
    std::vector<float> conv_tail[2], hidden, qkvg;
    uint64_t last_use = 0;
    bool valid = false;
};

// Only immutable template tokens. The first full attention reads the entire state,
// so nothing downstream of its input projections can be reused across requests.
struct GuardTemplate {
    static constexpr int kRequestSlots = 16;
    static constexpr int kRequestMaxTokens = 1024;
    static constexpr size_t kRequestBudgetBytes = 64u * 1024u * 1024u;
    std::vector<int> prefix, suffix;
    std::vector<float> conv_history[2], hidden, qkvg;
    int cached_rows = 0;
    RequestPrefixSlot request_slots[kRequestSlots];
    uint64_t request_tick = 0;
    uint64_t request_hits = 0;
};

class Model {
public:
    Model() = default;
    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    hm_armor_status_t load(const std::string &model_dir, int threads, bool mlock_weights,
                           int max_tokens, std::string &err);
    void unload();

    const Config &config() const { return cfg_; }

    // One packed forward pass (zero output tokens). Returns raw logits
    // [answer_slots.size()][option_ids.size()] at the slot positions.
    hm_armor_status_t forward_logits(const std::vector<int> &ids, int state_len,
                                     const std::vector<int> &question,
                                     const std::vector<size_t> &answer_slots,
                                     const std::vector<int> &option_ids,
                                     std::chrono::steady_clock::time_point deadline,
                                     std::vector<float> &out, std::string &err, GuardTemplate &cache,
                                     int request_end = 0);

private:
    struct Linear {
        const uint16_t *w = nullptr;
        int n = 0, k = 0;
        size_t packed_off = 0;
    };
    struct Layer {
        LayerType type = LayerType::Conv;
        const uint16_t *op_norm = nullptr;
        const uint16_t *post_op_norm = nullptr;
        const uint16_t *ffn_norm = nullptr;
        const uint16_t *post_ffn_norm = nullptr;
        Linear w1, w2, w3;
        Linear q_proj, k_proj, v_proj, o_proj, gate_proj;
        // Fused packed projections (exact same unmodified BF16 rows concatenated along N).
        Linear qkvg; // [H + KV + KV + NH, H] for layers < last_attn
        Linear kv;   // [KV + KV, H] for pruned penultimate attention layer
        Linear qg;   // [H + NH, H] for pruned penultimate attention layer
        const uint16_t *q_norm = nullptr;
        const uint16_t *k_norm = nullptr;
        Linear conv_in, conv_out;
        const uint16_t *conv_w = nullptr;
        // Pre-transposed [L][H] FP32 copy of conv_w for direct AVX-512 loads (exact bf16_to_f32).
        std::vector<float> conv_w_f32;
    };

    bool map_file(const std::string &path, std::string &err);
    const uint16_t *tensor(const std::string &name, std::initializer_list<int> shape,
                           std::string &err);
    bool load_weights(std::string &err);
    bool check_deadline(std::chrono::steady_clock::time_point deadline, std::string &err);

    void rmsnorm(const float *x, const uint16_t *w, float *y, int dim) const;
    void rmsnorm_to_ap_strip(const float *x, const uint16_t *w, uint32_t *ap, int m,
                             int dim) const;
    void rope(float *x, int pos, bool full) const;

    Config cfg_;
    int threads_ = 1;
    int max_tokens_ = 2048;
    mutable std::unique_ptr<pool::PersistentThreadPool> pool_;
    size_t scores_thread_stride_ = 0;
    size_t keys_thread_stride_ = 0;
    st::Header header_;
    const st::Header *st_ = nullptr;
    std::set<std::string> seen_;
    const uint16_t *embed_ = nullptr;
    const uint16_t *embed_norm_ = nullptr;
    std::vector<Layer> layers_;
    std::vector<float> full_cos_, full_sin_, sliding_cos_, sliding_sin_;

    void *map_ = nullptr;
    size_t map_size_ = 0;
    bool locked_ = false;

    // Packed N32_K2 text-tower weights (2 MiB THP-backed bit-exact BF16 copy for 12x32 VDPBF16PS).
    HugeBuf<uint16_t> packed_weights_;

    // Resident workspace, reused across calls.
    std::vector<float> h_, hn_, p1_, p2_, qkvg_, kv_buf_, qg_buf_, k_pack_, v_pack_, scores_;
    std::vector<float> h_sub_, h_out_;
    std::vector<int> keys_, slot_to_out_, s_out_, pos_to_s22_, s_22_;
    std::vector<uint32_t> ap_h_;
    HugeBuf<uint32_t> ap_i_;
};

} // namespace hm::d1
