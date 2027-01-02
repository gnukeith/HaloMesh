// engine.hpp - mock Engine, device and fabric for the ma9 real-caller tests.
// Included AFTER the real dspine2_greedy_tail.hpp and BEFORE the real
// dspine2_greedy_tail_engine.hpp, exactly like runtime_internal.hpp does.
#pragma once

#include <memory>

namespace hmrt {

struct Engine;

// ---- replicated per-sequence state used by the real dspine2_select_token -------------------
struct SeqState {
    uint32_t seq_id = 0;
    uint32_t emitted = 0;
    struct SampleParams {
        float temperature = 1.0f, top_p = 1.0f;
        uint32_t top_k = 0;
        uint64_t seed = 0;
    } sp;
    struct SparseQRow {
        uint32_t count = 0;
        uint32_t ids[kDspine2Pass1TopK]{};
        double probs[kDspine2Pass1TopK]{};
    };
    std::vector<SparseQRow> pending_q_sparse;
    uint32_t pending_drafts[kDspine2HybridMaxDrafts]{};
    uint32_t pending_draft_count = 0;
    bool pending_q_deterministic = false;
};

struct Dspine2Batch {
    struct Slot {
        unsigned count, anchor, slot, pos;
        const uint16_t *previous;
        const int32_t *picks;
    } slots[kDspine2Slots]{};
    unsigned size = 0;
    unsigned rows() const { return size * kDspine2Block; }
};

struct F32HostReduction {
    hm_rdma_collective_t slot{};
    uint32_t count = 0;
    uint32_t pad = 0;
    hm_engine_status_t begin(Engine &e, uint32_t n);
    float *dest(float *fallback) const { return slot.tx ? static_cast<float *>(slot.tx) : fallback; }
    hm_engine_status_t finish(Engine &e, float *fallback, float *host_out);
};

// ---- mock device: a producer whose writes land only when the right stream is waited on ----
struct MockDevice {
    struct Op {
        void *dst;
        std::vector<uint8_t> data;
        void *stream;
    };
    std::mutex m;
    std::vector<Op> q;

    void launch(void *dst, const void *src, size_t bytes, void *stream) {
        std::lock_guard<std::mutex> g(m);
        Op op{dst, std::vector<uint8_t>(bytes), stream};
        std::memcpy(op.data.data(), src, bytes);
        q.push_back(std::move(op));
    }
    size_t complete(void *stream) {
        std::lock_guard<std::mutex> g(m);
        size_t n = 0;
        for (size_t i = 0; i < q.size();) {
            if (q[i].stream == stream) {
                std::memcpy(q[i].dst, q[i].data.data(), q[i].data.size());
                q.erase(q.begin() + long(i));
                ++n;
            } else {
                ++i;
            }
        }
        return n;
    }
    size_t inflight() {
        std::lock_guard<std::mutex> g(m);
        return q.size();
    }
};

struct MockFabric;

// ---- mock Engine: only the fields the code under test reads -------------------------------
struct Engine {
    struct {
        uint32_t rank = 0;
    } cfg;
    struct {
        bool connected = true;
        void *rdma = nullptr; // points back at this Engine for the mock transport
        int peer_link[HM_RDMA_WORLD_SIZE] = {-1, -1, -1};
    } fabric;
    struct {
        uint32_t head_off = 0, head_rows = 0;
    } w;
    bool rdma_zero_copy = true, pipe = false, consuming = false;
    void *stream = nullptr;          // consumer / engine stream
    void *producer_stream = nullptr; // stream the mock score kernel is queued on
    uint32_t *dspine2_step_ids_pin = nullptr;
    float *dspine2_step_scores_pin = nullptr;
    float *dspine2_cand_vals = nullptr;
    std::vector<float> tx_buf, result_buf;
    Dspine2GreedyHeadView dspine2_greedy_head;
    std::vector<double> p_probs_buf;
    SeqState *slot_seq[kDspine2Slots]{};
    uint32_t fabric_slots = 8;
    MockDevice *dev = nullptr;
    MockFabric *fab = nullptr;
};

// ---- shared counters and injection switches ------------------------------------------------
struct Stats {
    std::atomic<uint32_t> sync_producer_calls{0}, stream_sync_calls{0}, gather_calls{0},
        retire_calls{0}, exchange_calls{0}, dense_runs{0}, violations{0};
};
inline Stats stats;

struct Inject {
    std::atomic<bool> sync_fail{false};     // producer wait fails
    std::atomic<bool> hip_sync_fail{false}; // hipStreamSynchronize fails
    std::atomic<bool> gather_fail{false};   // transport refuses
    std::atomic<bool> gather_drop{false};   // transport returns OK but delivers nothing
    std::atomic<bool> abort{false};         // fabric_fatal / stop_requested
};
inline Inject inject;

// ---- mock fabric: 3-rank rendezvous with a bounded wait -----------------------------------
struct MockFabric {
    bool solo = false; // single-rank engine: collectives are local no-ops
    std::mutex m;
    std::condition_variable cv;
    uint8_t mailbox[HM_RDMA_WORLD_SIZE][HM_RDMA_INLINE_MAX_BYTES]{};
    uint32_t posted = 0;
    uint64_t epoch = 0;
    std::vector<uint8_t> wire[HM_RDMA_WORLD_SIZE];
    size_t woff[HM_RDMA_WORLD_SIZE]{}, wbytes[HM_RDMA_WORLD_SIZE]{};
    uint32_t gposted = 0;
    uint64_t gepoch = 0;
    std::vector<float> dense[HM_RDMA_WORLD_SIZE];
    uint32_t dposted = 0;
    uint64_t depoch = 0;
};

// ---- declarations the real extracted code needs -------------------------------------------
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
    double uniform01() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double exponential() { return -std::log(1.0 - uniform01()); }
};

void build_distribution(const float *logits, int n, float temperature, uint32_t top_k, float top_p,
                        std::vector<double> &probs);
uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng);

hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout_ns);
hm_engine_status_t dspine2_greedy_gather_bytes(Engine &e, const size_t offsets[HM_RDMA_WORLD_SIZE],
                                               const size_t bytes[HM_RDMA_WORLD_SIZE],
                                               const void *local_src, void *full_dst);
bool sync_producer(Engine &e, unsigned count);
bool sync_producer_stream(Engine &e, void *stream, unsigned count);
hm_engine_status_t acquire(Engine &e, uint32_t payload, uint32_t mode, hm_rdma_collective_t &c);
hm_engine_status_t run(Engine &e, hm_rdma_collective_t &c);
hm_engine_status_t allreduce_f32(Engine &e, float *dev, uint32_t count);
static hm_engine_status_t map_t_at(hm_transport_status_t st, const char *where, uint32_t bytes,
                                   uint32_t mode);
static hm_engine_status_t retire_slot(Engine &e, uint32_t slot);
static hm_engine_status_t retire_next_slot(Engine &e);
uint32_t hm_rdma_engine_peek_slot(void *rdma);
hm_transport_status_t hm_rdma_allgather_bytes(void *engine, uint32_t slot,
                                              const size_t rank_offsets[HM_RDMA_WORLD_SIZE],
                                              const size_t rank_bytes[HM_RDMA_WORLD_SIZE],
                                              const void *local_src, void *full_dst);

namespace ops {
extern thread_local hipStream_t g_stream;
extern thread_local uint32_t *g_err;
void set_ctx(void *stream, uint32_t *device_error);
void *current_stream();
}  // namespace ops

}  // namespace hmrt

// ---- accelerator stand-ins (declaration-only semantics, host behaviour) --------------------
int hipStreamSynchronize(void *stream);
int hipMemcpyAsync(void *dst, const void *src, size_t bytes, int kind, void *stream);