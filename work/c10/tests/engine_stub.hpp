#pragma once
// Minimal stand-in for the members of hmrt::Engine that the two fabric identity
// functions in engine.cpp actually read. Member names and types are copied from
// runtime/src/runtime_internal.hpp so the verbatim-extracted functions compile
// unchanged. Nothing here is used to compute an identity: the extracted functions do.
#include <cstdint>
#include <string>
#include <unordered_map>

namespace hmrt {

struct ModelWeightsStub {
    bool dfly = false;
    bool dspine2 = false;
    std::unordered_map<std::string, int> tensors;
};

struct Engine {
    ModelWeightsStub w;
    uint32_t dfly_kv_page_cap = 2048;
    uint32_t kv_page_slot_count = 0;
    uint64_t preload_bytes = 512ull << 20;
    uint32_t preload_files = 64;
    uint32_t kv_unpack_reuse = 1;
    uint32_t suffix_limit = 128, suffix_min = 4;
    uint32_t dspark_k = 0, dspine2_k = 0;
    float dspine2_min_cum_prob = 0.30f;
    bool dspine2_batch_save = false;
    uint32_t spec_max_active = 3, spec_multi_k = 2;
    uint32_t shortlist = 4096, grouped_min = 65;
    uint32_t pingpong_min = 256;
    bool yoco_skip = true, pair_qkv = true, cp_graph = false, tier1_fusions = false;
    bool dist_index = false;
    bool engram_allgather_embed = false;
    uint32_t engram_allgather_min_rows = 64u;
    bool pingpong = true, rdma_zero_copy = true;
    bool hip_graphs = true, adaptive = true, gpu_spin_sync = true;
    uint32_t multirun_ffn_graphs = 0;
};

}  // namespace hmrt
