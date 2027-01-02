#pragma once
// Reduced host state for exercising the actual V scrub_host_staging unit.
enum hm_engine_status_t {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_RDMA = 4,
    HM_ENGINE_E_CAPACITY = 7,
    HM_ENGINE_E_PROTOCOL = 9
};
constexpr int kLayers = 1;
constexpr int kMaxRows = 1;
constexpr int kTopK = 1;
struct AttentionBatch {};
struct Engine {
    struct {
        bool connected = true;
        bool rdma = true;
    } fabric;
    struct {
        unsigned rank = 0;
    } cfg;
    bool pipe = false;
    void *stream{};
    uint8_t *dspine2_pkt_local_pin{};
    std::vector<double> p_probs_buf, residual_buf;
    std::vector<uint32_t> dspine2_rank_ids, plan_words_buf, emitted_buf, dist_idx_buf,
        token_ring[1];
    std::vector<float> dspine2_rank_vals, p_raw_buf, p_raw_batch_buf;
    std::vector<uint8_t> dspine2_pkt_all, gather_stage_buf;
    struct {
        std::vector<int> rows, slots;
        uint32_t spec_drafts[1]{};
        void clear() {
            rows.clear();
            slots.clear();
        }
    } plan;
    uint32_t *host_gate_ids{}, *host_gate_routes{}, *host_job_rows{}, *host_job_routes{},
        *arg_host_buf{};
    AttentionBatch *attention_batches{};
    Engine *lane_b{};
    uint8_t *dspine2_host_stage{};
    size_t dspine2_host_stage_bytes{};
};
