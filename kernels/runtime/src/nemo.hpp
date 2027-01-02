#ifndef HM_NEMO_RUNTIME_HPP
#define HM_NEMO_RUNTIME_HPP

// Runtime NemoChonk model, scratch and per-sequence state. Included after
// TensorRef/Engine/SeqState exist in runtime_internal.hpp.
#include "nemo_gguf.hpp"

struct NemoLayerW {
    // mixer-independent residual/hyper-connection site
    TensorRef attn_norm, hc_attn_read, hc_attn_write, hc_attn_mix;
    // GDP recurrent
    TensorRef wq, wk, wv, wo, wg, conv, alpha, beta, ssm_a, ssm_dt, ssm_norm;
    // DSA NoPE MQA
    TensorRef aq, ak, av, ao;
    TensorRef idx_qn_w, idx_qn_b, idx_kn_w, idx_kn_b, idx_qb, idx_k, idx_proj;
    int attn_index = -1;
    // FFN site
    bool has_ffn = false, moe = false;
    TensorRef ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix;
    TensorRef hc_moe_read, pre_exp_norm;
    TensorRef dense_up, dense_down;
    TensorRef gate, gate_bias, latent_down, latent_up, routed_norm, sh_up, sh_down;
    uint64_t gate_bias_host_off = UINT64_MAX;
    std::vector<hm_expert> experts; // local contiguous [expert_begin, expert_end)
};

struct NemoScratch;

struct NemoModel {
    nemo::ModelMeta meta;
    std::unique_ptr<NemoScratch> scratch_owner;
    uint8_t *arena_host = nullptr, *arena_dev = nullptr;
    size_t arena_bytes = 0;
    bool arena_host_malloc = false, arena_registered = false;
    std::vector<NemoLayerW> layers;
    TensorRef embed, head, out_norm, hc_head;
    uint32_t expert_begin = 0, expert_end = 0;
    uint64_t nvme_bytes = 0, resident_bytes = 0;
    uint64_t host_meta_bytes = 0; // explicit tokenizer + model metadata requests
    ~NemoModel();
};

struct NemoSeq {
    float *conv = nullptr;     // [kRecLayers][3][kConvCh] raw F32 qkv history
    float *state = nullptr;    // [kRecLayers][kGdpH][kGdpD][kGdpD] F32 delta state
#if HM_NEMO_NANO
    uint32_t owner = HM_ENGINE_WORLD_SIZE;
#endif
    bool failed = false;       // release failed; retained storage is not reusable
    NemoSeq() = default;
    NemoSeq(const NemoSeq &) = delete;
    NemoSeq &operator=(const NemoSeq &) = delete;
};

#if HM_NEMO_NANO
struct NanoPlacement {
    static constexpr size_t hidden_bytes = size_t(nemo::kD) * sizeof(float);
    size_t offsets[HM_ENGINE_WORLD_SIZE]{}, bytes[HM_ENGINE_WORLD_SIZE]{};
    struct Ready {
        uint64_t step;
        struct { uint32_t seq_id, first, count, emit; } runs[HM_ENGINE_WORLD_SIZE];
    } ready{};
    static_assert(std::has_unique_object_representations_v<Ready>);
    uint32_t local_run = UINT32_MAX;
    bool prefill = false;
    hm_engine_status_t prepare(Engine &e, const StepPlan &plan);
};
#endif

struct NemoRun {
    uint32_t row0 = 0, count = 0;
    float *conv = nullptr;      // base of all recurrent layers
    float *state = nullptr;     // base state all layers
};

// One pinned allocation. The stream owns each input slice until the next
// producer fence. Keep route and head copies live even on early returns.
struct NemoHost {
    static constexpr size_t kRoutes = size_t(kMaxRows) * nemo::kTopK;
    static constexpr uint32_t kHeadChunk = 4;
    uint32_t row_pos[kMaxRows], row_slot[kMaxRows], row_tok[kMaxRows];
    NemoRun runs[HM_STEP_MAX_SLOTS];
    float gate[size_t(kMaxRows) * nemo::kExperts], head[size_t(kHeadChunk) * nemo::kV];
    uint32_t ids[kRoutes], route_map[kRoutes], expert_rows[kRoutes], expert_dest[kRoutes];
    float weights[kRoutes], expert_weights[kRoutes];
    uint32_t emit[kMaxRows], offset[nemo::kExperts + 1];

    bool group_routes(uint32_t rows, uint32_t begin, uint32_t end);
    // group_routes bounds each expert by kMaxRows. Keep it whole so a
    // scratch boundary never changes the GEMV/GEMM reduction selected for it.
    uint32_t expert_batch_end(uint32_t start, uint32_t count) const {
        uint32_t end = start;
        while (end < count && offset[end + 1] - offset[start] <= kMaxRows) ++end;
        return end;
    }
#if HM_NEMO_NANO
    uint32_t sort_a[nemo::kV], sort_b[nemo::kV];
    double full_weight[nemo::kV];
    uint32_t sample_row(const float *logits, const SampleParams &sp, Rng &rng);
    uint32_t sample_full(const float *logits, float temperature, Rng &rng);
#endif
};
static_assert(std::is_trivially_destructible_v<NemoHost> &&
              std::is_nothrow_default_constructible_v<NemoHost>);

struct NemoScratch {
    uint32_t rows = 0;
    float *streams = nullptr;            // [rows][3][D] F32 residual stream
    float *x = nullptr;                  // [rows][D] F32 hc-read norm (mixer input)
    float *shortcut = nullptr;           // [rows][D] F32 pre-exp norm (MoE routed)
    float *cur = nullptr;                // [rows][D] F32 ffn norm read / q_norm
#if !HM_NEMO_NANO
    uint16_t *embed_bf16 = nullptr;
#endif
    float *f32_full = nullptr;           // [rows][D] F32 update / ffn out / k v idx temp
    float *f32_temp = nullptr;           // [rows][D] F32 shared partial
    float *f32_local = nullptr;          // [rows][ceil32(dense width / 3)] F32 local row slice
    float *gate_full = nullptr;          // [rows][512] router logits
    float *f32_gate = nullptr;           // [rows][kGdpH * kGdpV] gdp gate projection
    float *alpha = nullptr;              // [rows][kGdpH]
    float *beta = nullptr;               // [rows][kGdpH * kGdpR]
    float *qbuf = nullptr;               // [rows][kAttnDim] F32 attn q / [rows][kIdxProjDim] idx q
    float *mixed = nullptr;              // [rows][kConvCh] F32 conv/attention/dense/latent scratch
    float *gdp_out = nullptr;            // [rows][kGdpH * kGdpV] F32 normed recurrent output -> wo
    float *routed = nullptr;             // [rows][kLatent] F32 expert partial + allreduce
    float *expert_in = nullptr;          // [rows][kLatent] F32 MXFP4 routed input
    float *expert_mid = nullptr;         // [rows][kMoeF] F32 up output -> in-place activation
    float *expert_down = nullptr;        // [rows][kLatent]
#if !HM_NEMO_NANO
    uint32_t *expert_rows = nullptr;     // [rows]
#endif
    float *idx_w = nullptr;              // [rows][kIdxHeads] prescaled indexer weights
    int32_t *idx_topk = nullptr;         // [rows][2048] sorted ascending IDs
    float *idx_scores = nullptr;         // [32M] chunk scores
    uint32_t *row_pos = nullptr;         // [rows]
    uint32_t *row_slot = nullptr;        // [rows]
    uint32_t *row_tok = nullptr;         // [rows]
    NemoRun *runs = nullptr;             // [256] device
    // Head chunking (4 rows x full vocab).
    float *head_x = nullptr;             // [4][D] F32 head norm
    float *head_local = nullptr;         // [4][87392]
    float *head_full = nullptr;          // [4][V]
    // Coherent allgather staging: three rank slices, <=80 MiB each chunk.
    uint8_t *ag_host = nullptr;
    size_t ag_bytes = 0;
    NemoHost *host = nullptr;
    hm_engine_status_t allocate_host();
};

// loader (nemo.cpp)
uint64_t nemo_workspace_bytes();
hm_engine_status_t nemo_load_shards(Engine &e, const hm_load_shards_req_t &req,
                                    hm_load_shards_out_t *out);
hm_engine_status_t nemo_workspace_init(Engine &e);
hm_engine_status_t nemo_forward_execute(Engine &e, const StepPlan &plan, hm_token_cb_t cb,
                                        void *ctx);
hm_engine_status_t nemo_seq_init(Engine &e, SeqState &s);
hm_engine_status_t nemo_seq_free(Engine &e, SeqState &s);

// tokenizer bridge (tokenizer.cpp)
struct NemoTokArgs {
    const nemo::TokenizerMeta *meta = nullptr;
};
hm_engine_status_t tokenizer_load_nemo(Engine &e, const nemo::TokenizerMeta &meta);

// device glue (runtime_ops.hip)
namespace ops {
bool f32w_mm(const float *x, const float *w, float *y, uint32_t m, uint32_t n, uint32_t k);
#if HM_NEMO_NANO
void weighted_row(const float *down, const float *host_weights, float *dst);
void q8_embed(const TensorRef &w, const uint32_t *tokens, float *out, uint32_t rows);
#endif
[[nodiscard]] bool nemo_linear(const float *x, const uint8_t *w, float *y, uint32_t m, uint32_t n,
                   uint32_t k, uint32_t y_stride);
void rmsnorm_f32(const float *x, const float *w, float *y, uint32_t rows, uint32_t width,
                 float eps);
void layernorm_f32(const float *x, const float *w, const float *b, float *y, uint32_t rows,
                   uint32_t width, uint32_t stride, float eps);
void scale_f32(float *x, size_t n, float s);
void hc_read_norm(const float *streams, const float *read, const float *norm, float *out,
                  uint32_t rows, uint32_t width, float eps);
void hc_write(float *streams, const uint8_t *mix, const float *write, const float *update_f32,
              uint32_t rows, uint32_t width);
void expand_streams(const float *x, float *streams, uint32_t rows);
[[nodiscard]] bool conv1d_silu(float *mixed, const float *w, float *state, const NemoRun *runs,
                 uint32_t nruns, uint32_t layer);
[[nodiscard]] bool gdp(const float *mixed, const float *alpha, const float *beta, const float *gate,
         const float *ssm_a, const float *dt, const float *norm, float *out,
         const NemoRun *runs, uint32_t nruns, uint32_t layer, float decay_min, float rms_eps);
void gather_rows_f32(const float *src, uint32_t src_cols, const uint32_t *rows, uint32_t count,
                     float *dst);
void relu2_f32_inplace(float *x, size_t n);
void kv_store_f16(const float *k, const float *v, const float *idxk, uint32_t stride,
                  uint8_t *pages, const uint32_t *tables, const uint32_t *pos,
                  const uint32_t *slot, uint32_t rows, uint32_t layer, uint32_t page_bytes);
void index_scores(const float *idx_q, const float *idx_w, const uint8_t *pages,
                  const uint32_t *tables, const uint32_t *pos, const uint32_t *slot, float *scores,
                  uint32_t row0, uint32_t nrows, uint32_t layer, uint32_t nkeys,
                  uint32_t page_bytes);
void select_top2048(const float *scores, uint32_t nkeys, int32_t *out, uint32_t rows,
                    unsigned *err);
[[nodiscard]] bool mqa_attention(const float *q, const uint8_t *pages, const uint32_t *tables,
                   const uint32_t *pos, const uint32_t *slot, const int32_t *topk,
                   float *out, uint32_t rows, uint32_t layer, uint32_t page_bytes);
void store_weighted_slots(const float *down, const uint32_t *dest, const float *w, float *dst,
                          uint32_t m, uint32_t k);
void ordered_route_sum(const float *gathered, const uint32_t *map, float *dst,
                       uint32_t rows, uint32_t k);
} // namespace ops

#endif
