#pragma once

#include "integration.hpp"
#include <mutex>
#include <unordered_map>

namespace hm::audio::xdna2 {

// Whole-model boundary. A GEMM kernel alone cannot implement these operations.
// Each chunk owns fresh cross/self KV. Decode overwrites from kv_start and masks
// rejected positions. Results are NPU argmax IDs, never host-computed logits.
class NpuChunk {
public:
    virtual ~NpuChunk() = default;
    virtual hm_audio_status_t encode(const BucketSelection &, std::span<const uint16_t> mel,
                                     std::span<uint32_t> ctc, std::string &err) = 0;
    virtual hm_audio_status_t decode(uint32_t kv_start, std::span<const uint32_t> input,
                                     std::span<uint32_t> greedy, std::string &err) = 0;
};

struct NpuGraph {
    virtual ~NpuGraph() = default;
    virtual std::unique_ptr<NpuChunk> open(std::string &err) = 0;
    virtual bool is_ready() const { return false; }
    virtual uint32_t active_cols() const { return 0; }
};

struct SessionState {
    std::vector<uint32_t> prompt_ids;
    uint32_t max_decoder_tokens = 512;
    uint32_t expected_chunk_seq = 0;
    bool cancelled = false;
    CtcSpecSession ctc_spec;
    CtcDraftSequence draft;
    std::unique_ptr<NpuChunk> chunk;
    uint32_t kv_len = 0;
    uint32_t last_token = kInvalidTokenId;
    bool first = true;
};

struct PluginContext {
    std::mutex mu;
    CohereTokenizer tokenizer;
    DramPacer pacer;
    AmdxdnaDevice device;
    XrtAotExecutor executor;
    ResidentBos weights{};
    GemmBank gemm;
    uint64_t external_bytes = 0;
    std::unique_ptr<NpuGraph> graph;
    using OpenChunk = std::unique_ptr<NpuChunk> (*)(PluginContext &);
    OpenChunk open_chunk = nullptr;
    uint32_t local_node_id = 0;
    uint64_t next_session_id = 1;
    std::unordered_map<uint64_t, SessionState> sessions;
};

hm_audio_status_t start_chunk(PluginContext &ctx, SessionState &session,
                              const BucketSelection &bucket, const void *data,
                              uint32_t kind, std::string &err);
hm_audio_status_t decode_step(PluginContext &ctx, SessionState &session,
                              const std::vector<uint32_t> &draft, CtcVerifyResult &out,
                              std::string &err);

} // namespace hm::audio::xdna2
