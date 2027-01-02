// Independent CPU-only host parity test compiling the real production
// forward.cpp and schedule.cpp with intercepted HIP, kernel, and collective
// boundaries. Proves exact pre17 projection/MoE dispatch on prefix-resumed
// single-slice steps and follow-up 1..16 decodes while preserving canonical
// 4,096-row segmentation and full 4,096-row dual-lane grouped MoE.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "runtime_internal.hpp"

// Compile the real production scheduler and forward dispatch directly in this
// host test translation unit so every internal dispatch path is exercised.
#include "../src/schedule.cpp"
#include "../src/forward.cpp"

namespace {

enum class OpKind {
    HcProj,
    Zip3Pair,
    Bf16Pair,
    Zip3Gemv,
    Zip3Gemm,
    Bf16Gemv,
    Bf16Gemm,
    Fp8Gemv,
    Fp8Wmma,
    Fp8Grouped,
    MoePersistent,
    MoeDedup,
    MoeFusedDedup,
    MoeGrouped,
    EngramGate,
};

struct DispatchEvent {
    OpKind op;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t extra = 0; // original for HcProj, u2 flag for MoE, first for EngramGate
};

std::mutex g_log_mu;
std::vector<DispatchEvent> g_events;

void record(OpKind op, uint32_t m, uint32_t n = 0, uint32_t k = 0, uint32_t extra = 0) {
    std::lock_guard<std::mutex> lock(g_log_mu);
    g_events.push_back({op, m, n, k, extra});
}

void clear_events() {
    std::lock_guard<std::mutex> lock(g_log_mu);
    g_events.clear();
}

size_t count_if_event(auto pred) {
    std::lock_guard<std::mutex> lock(g_log_mu);
    return size_t(std::count_if(g_events.begin(), g_events.end(), pred));
}

void check_impl(bool ok, const char *expr, int line) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
        std::exit(1);
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

} // namespace

// ---------------------- Intercepted HIP runtime API ----------------------
extern "C" {

hipError_t hipGetLastError(void) { return hipSuccess; }
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t bytes, hipMemcpyKind, hipStream_t) {
    if (dst && src && bytes) std::memcpy(dst, src, bytes);
    return hipSuccess;
}
hipError_t hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t) {
    if (dst && bytes) std::memset(dst, value, bytes);
    return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned int) { return hipSuccess; }
hipError_t hipHostMalloc(void **ptr, size_t size, unsigned int) {
    *ptr = std::calloc(1, size ? size : 1);
    return *ptr ? hipSuccess : hipErrorOutOfMemory;
}
hipError_t hipHostFree(void *ptr) {
    std::free(ptr);
    return hipSuccess;
}
hipError_t hipHostGetDevicePointer(void **dev, void *host, unsigned int) {
    *dev = host;
    return hipSuccess;
}

// ---------------------- Intercepted kernel C API -------------------------
hm_status_t hm_zip3_gemv_bf16(hm_context, const hm_bf16 *, hm_zip3, hm_bf16 *, uint32_t n, uint32_t k) {
    record(OpKind::Zip3Gemv, 1, n, k, 2);
    return HM_OK;
}
hm_status_t hm_zip3_gemm_bf16(hm_context, const hm_bf16 *, hm_zip3, hm_bf16 *, uint32_t m, uint32_t n, uint32_t k) {
    record(OpKind::Zip3Gemm, m, n, k, 2);
    return HM_OK;
}
hm_status_t hm_zip3_gemv(hm_context, const hm_bf16 *, hm_zip3, float *, uint32_t n, uint32_t k) {
    record(OpKind::Zip3Gemv, 1, n, k, 4);
    return HM_OK;
}
hm_status_t hm_zip3_gemm(hm_context, const hm_bf16 *, hm_zip3, float *, uint32_t m, uint32_t n, uint32_t k) {
    record(OpKind::Zip3Gemm, m, n, k, 4);
    return HM_OK;
}
hm_status_t hm_zip3_gemm_pair_bf16(hm_context, const hm_bf16 *, hm_zip3, hm_zip3, hm_bf16 *, hm_bf16 *,
                                   uint32_t m, uint32_t na, uint32_t nb, uint32_t k) {
    record(OpKind::Zip3Pair, m, na, k, nb);
    return HM_OK;
}
hm_status_t hm_bf16_gemm_pair_bf16(hm_context, const hm_bf16 *, const hm_bf16 *, const hm_bf16 *,
                                   hm_bf16 *, hm_bf16 *, uint32_t m, uint32_t na, uint32_t nb, uint32_t k) {
    record(OpKind::Bf16Pair, m, na, k, nb);
    return HM_OK;
}
hm_status_t hm_bf16_gemv_bf16(hm_context, const hm_bf16 *, const hm_bf16 *, hm_bf16 *, uint32_t n, uint32_t k) {
    record(OpKind::Bf16Gemv, 1, n, k, 2);
    return HM_OK;
}
hm_status_t hm_bf16_gemm_bf16(hm_context, const hm_bf16 *, const hm_bf16 *, hm_bf16 *, uint32_t m, uint32_t n, uint32_t k) {
    record(OpKind::Bf16Gemm, m, n, k, 2);
    return HM_OK;
}
hm_status_t hm_bf16_gemv(hm_context, const hm_bf16 *, const hm_bf16 *, float *, uint32_t n, uint32_t k) {
    record(OpKind::Bf16Gemv, 1, n, k, 4);
    return HM_OK;
}
hm_status_t hm_bf16_gemm(hm_context, const hm_bf16 *, const hm_bf16 *, float *, uint32_t m, uint32_t n, uint32_t k) {
    record(OpKind::Bf16Gemm, m, n, k, 4);
    return HM_OK;
}
hm_status_t hm_fp8_ue8m0_gemv_bf16(hm_context, const hm_bf16 *, hm_weights, void *, hm_dtype_t, uint32_t n, uint32_t k) {
    record(OpKind::Fp8Gemv, 1, n, k);
    return HM_OK;
}
hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context, const hm_bf16 *, hm_weights, void *, hm_dtype_t,
                                        uint32_t m, uint32_t n, uint32_t k) {
    record(OpKind::Fp8Wmma, m, n, k);
    return HM_OK;
}
hm_status_t hm_fp8_ue8m0_grouped_gemm_bf16(hm_context, const hm_bf16 *, hm_weights, hm_bf16 *,
                                           uint32_t m, uint32_t ng, uint32_t n, uint32_t k) {
    record(OpKind::Fp8Grouped, m, n, k, ng);
    return HM_OK;
}
hm_status_t hm_rmsnorm_bf16(hm_context, const hm_bf16 *, const hm_bf16 *, hm_bf16 *, uint32_t, uint32_t, float) {
    return HM_OK;
}
hm_status_t hm_mhc_sinkhorn_fp32(hm_context, const float *, const float *, const float *, float *, uint32_t) {
    return HM_OK;
}
hm_status_t hm_hc_post_collapse_rmsnorm_bf16(hm_context, const hm_bf16 *, const hm_bf16 *, const float *,
                                             const hm_bf16 *, hm_bf16 *, hm_bf16 *, uint32_t, uint32_t, float) {
    return HM_OK;
}
hm_status_t hm_window_kv_quant_fp8(hm_context, const hm_bf16 *, uint8_t *, uint32_t) { return HM_OK; }
hm_status_t hm_compress(hm_context, const void *, const float *, const hm_bf16 *, hm_bf16 *, uint32_t, uint32_t, float) {
    return HM_OK;
}
hm_status_t hm_kv_pack_pages(hm_context, hm_kv_pages, const uint32_t *, const hm_bf16 *, const hm_bf16 *, uint32_t) {
    return HM_OK;
}
hm_status_t hm_index_iu8(hm_context, hm_index) { return HM_OK; }
hm_status_t hm_index_iu8_with_maxima(hm_context, hm_index, uint32_t *) { return HM_OK; }
hm_status_t hm_select_tiled(hm_context, hm_selection) { return HM_OK; }
hm_status_t hm_select_tiled_with_maxima(hm_context, hm_selection, const uint32_t *) { return HM_OK; }
size_t hm_select_scratch_bytes(uint32_t, uint32_t, int) { return 4096; }
hm_status_t hm_sparse_mla(hm_context, hm_attention) { return HM_OK; }
hm_status_t hm_moe_route_topk6_fp32(hm_context, const float *, const float *, uint32_t *, float *,
                                    uint32_t *, uint32_t *, uint32_t *, uint32_t, uint32_t) {
    return HM_OK;
}
hm_status_t hm_moe_grouped_prefill(hm_context, hm_moe_grouped gp) {
    record(OpKind::MoeGrouped, gp.m, gp.hidden, gp.k, 0);
    return HM_OK;
}
hm_status_t hm_moe_grouped_prefill_u2(hm_context, hm_moe_grouped_u2 gp) {
    record(OpKind::MoeGrouped, gp.base.m, gp.base.hidden, gp.base.k, 1);
    return HM_OK;
}
hm_status_t hm_moe_decode_dedup(hm_context, hm_moe_dedup md) {
    record(OpKind::MoeDedup, md.m, md.hidden, md.k, 0);
    return HM_OK;
}
hm_status_t hm_moe_decode_dedup_u2(hm_context, hm_moe_dedup_u2 md) {
    record(OpKind::MoeDedup, md.base.m, md.base.hidden, md.base.k, 1);
    return HM_OK;
}
hm_status_t hm_topk6_dedup_schedule(hm_context, const float *, const float *, uint32_t *, float *,
                                    hm_moe_dedup md, int) {
    record(OpKind::MoeFusedDedup, md.m, md.hidden, md.k, 0);
    return HM_OK;
}
hm_status_t hm_moe_persistent_fast(hm_context, hm_moe p, uint32_t) {
    record(OpKind::MoePersistent, p.m, p.hidden, p.k, 0);
    return HM_OK;
}
hm_status_t hm_moe_persistent_fast_u2(hm_context, hm_moe_u2 p, uint32_t) {
    record(OpKind::MoePersistent, p.base.m, p.base.hidden, p.base.k, 1);
    return HM_OK;
}
uint64_t hm_engram_bucket_offset(uint32_t, uint32_t) { return 0; }
hm_transport_status_t hm_engram_gather_8col_progressive_flat(
    hm_engram_reader_t *, const hm_engram_tier0_t *, hm_engram_cache_t *, const uint64_t *, uint32_t,
    uint32_t, uint8_t *, uint64_t, uint32_t *, hm_engram_chunk_callback_t, void *, const uint32_t *) {
    return HM_TRANSPORT_OK;
}

} // extern "C"

// ---------------------- Minimal runtime / ops stubs ----------------------
namespace hmrt {

void report_cleanup(int) {}
bool UnpackedRows::update(unsigned, unsigned, unsigned, unsigned) { return false; }
hm_engine_status_t DecodeGraph::begin(void *) { return HM_ENGINE_OK; }
hm_engine_status_t DecodeGraph::end(void *, hm_engine_status_t st) { return st; }
hm_engine_status_t DecodeGraph::replay(void *) { return HM_ENGINE_OK; }
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() = default;
hm_engine_status_t CpProgram::wait_engram(Engine &, int, const uint64_t **) { return HM_ENGINE_OK; }
hm_engine_status_t CpProgram::reduce(Engine &, const void *, uint16_t *, unsigned, bool) { return HM_ENGINE_OK; }
hm_engine_status_t CpProgram::replay(Engine &, unsigned, EngramPrefetch::Job &) { return HM_ENGINE_OK; }

hm_engine_status_t OutputReduction::begin(Engine &, uint32_t, bool, bool) {
    slot = {};
    return HM_ENGINE_OK;
}
hm_engine_status_t OutputReduction::finish(Engine &, const void *, uint16_t *out, const uint16_t **direct) {
    if (direct) *direct = out;
    return HM_ENGINE_OK;
}
hm_engine_status_t drain_reduction(Engine &) { return HM_ENGINE_OK; }
hm_engine_status_t drain_pipe(Engine &) { return HM_ENGINE_OK; }
hm_engine_status_t record_consumed(Engine &) { return HM_ENGINE_OK; }
hm_engine_status_t allreduce_f32_to_bf16(Engine &, const float *, uint16_t *, uint32_t) { return HM_ENGINE_OK; }
hm_engine_status_t allreduce_bf16_inplace(Engine &, uint16_t *, uint32_t, uint16_t *) { return HM_ENGINE_OK; }
hm_engine_status_t allgather_columns(Engine &, const uint16_t *, uint32_t, uint32_t, uint32_t, uint32_t,
                                     uint16_t *, ShardSplit) {
    return HM_ENGINE_OK;
}
hm_engine_status_t allgather_columns(Engine &, const float *, uint32_t, uint32_t, uint32_t, uint32_t,
                                     float *, ShardSplit) {
    return HM_ENGINE_OK;
}
hm_engine_status_t inline_pick_batch(Engine &, const float *, const uint32_t *, uint32_t count, uint32_t *out) {
    for (uint32_t i = 0; i < count; ++i) out[i] = 7;
    return HM_ENGINE_OK;
}
hm_engine_status_t gather_full_logits(Engine &, const float *, uint32_t, uint32_t, float *) { return HM_ENGINE_OK; }
hm_engine_status_t agree_token(Engine &, uint32_t) { return HM_ENGINE_OK; }
hm_engine_status_t check_device_error(Engine &) { return HM_ENGINE_OK; }
bool sync_producer(Engine &, unsigned) { return true; }

SeqState *seq_lookup(Engine &e, uint32_t seq_id, bool) {
    auto it = e.seqs.find(seq_id);
    return it == e.seqs.end() ? nullptr : it->second;
}
void seq_reset(Engine &, SeqState &) {}
uint32_t acquire_page(Engine &) { return 0; }
void release_page(Engine &, uint32_t) {}
bool chain_page(PrefixDigest &, const uint32_t *) { return true; }
uint32_t reserve_prefix(Engine &, const SeqState &) { return kNoPrefix; }
hm_engine_status_t restore_prefix(Engine &, SeqState &, const SlotMeta &) { return HM_ENGINE_OK; }
hm_engine_status_t capture_prefix(Engine &, SeqState &, uint32_t, uint32_t) { return HM_ENGINE_OK; }
void TokenHistory::append(uint32_t) {}
int64_t engram_comp_id(uint32_t, bool, const uint32_t *) { return 0; }
void engram_hash_row(int, const int64_t *, uint32_t *out, int64_t) { std::fill_n(out, 24, 0u); }
void eng_hist_step(int64_t *, int64_t) {}
void eng_hist_rollback(int64_t *, const int64_t *, const uint32_t *, const uint8_t *, uint32_t, const uint32_t *) {}
bool spec_greedy(const SampleParams &sp) { return !(sp.temperature > 0.f); }
SpecVerifyMode spec_verify_mode(const SampleParams &, bool, size_t, uint32_t) { return SpecVerifyMode::Greedy; }
bool valid_spec_batch(const StepPlan &) { return true; }
hm_engine_status_t mtp_seed(Engine &, uint32_t, std::span<const int>, uint32_t, bool) { return HM_ENGINE_OK; }
hm_engine_status_t propose_batch(Engine &, std::span<const DraftRequest>, uint32_t, uint64_t) { return HM_ENGINE_OK; }
void tokenizer_text(Engine &, SeqState &, uint32_t, std::string *) {}
double Rng::uniform01() { return 0.5; }
uint32_t sample_logits(const float *, int, float, uint32_t, float, Rng &, uint32_t *) { return 7; }
void build_distribution(const float *, int, float, uint32_t, float, std::vector<double> &) {}
uint32_t sample_distribution(const std::vector<double> &, Rng &) { return 7; }

namespace ops {
void set_ctx(void *, uint32_t *) {}
void fill_zero(void *, size_t) {}
void embed_gather(const TensorRef &, uint32_t, const uint32_t *, uint16_t *, uint32_t, uint32_t) {}
void image_merge(uint16_t *, const uint8_t *, const uint32_t *, uint32_t, const uint16_t *,
                 const uint16_t *, const uint16_t *, const uint16_t *) {}
void expand_hc(const uint16_t *, uint16_t *, uint32_t) {}
void hc_proj(const uint16_t *, const float *, uint32_t local_rows, uint32_t n_rows,
             uint32_t, uint32_t, float *, float *, uint32_t *, unsigned original) {
    record(OpKind::HcProj, n_rows, local_rows, kHcDim, original);
}
hm_engine_status_t hc_pre_rmsnorm(const uint16_t *, const float *, uint32_t, const uint16_t *, uint32_t, uint16_t *) {
    return HM_ENGINE_OK;
}
void hc_post(const uint16_t *, const uint16_t *, const float *, uint32_t, uint16_t *) {}
void hc_mean(const uint16_t *, uint32_t, uint16_t *, uint32_t, uint32_t) {}
void rope_apply(uint16_t *, const uint32_t *, uint32_t, uint32_t, uint32_t, int, int) {}
void rope_apply_heads(uint16_t *, const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t, int) {}
void pack_q_index(const uint16_t *, uint8_t *, uint32_t) {}
void scale_round_bf16_to_f32(const uint16_t *, float, float *, size_t) {}
void fill_index_lengths(const uint32_t *, uint32_t, uint32_t, uint32_t *) {}
void fill_identity_topk(const uint32_t *, uint32_t, uint32_t, uint32_t *, uint32_t *) {}
void fill_group_bounds(uint32_t, uint32_t, uint32_t, uint32_t *, uint32_t *) {}
void table_fill_rows(uint32_t *, const uint32_t *, uint32_t, uint32_t, uint32_t) {}
void multi_tables(Engine &, const AttentionBatch *, uint32_t, uint32_t, uint32_t, bool, bool) {}
void multi_picks(Engine &, const AttentionBatch *, uint32_t, uint32_t) {}
void compress_multi(Engine &, const AttentionBatch *, uint32_t, const uint16_t *) {}
void compression_step(const float *, const float *, uint32_t, uint32_t, float *, float *,
                      float *, float *, const DecodeState *, uint32_t) {}
void spec_comp_save(float *, float *, const float *, const float *, uint32_t, uint32_t) {}
void window_build_temp(uint8_t *, const uint8_t *, const uint8_t *, uint32_t, uint32_t, uint32_t, uint8_t *) {}
void window_ring_update(uint8_t *, const uint8_t *, uint32_t, uint32_t) {}
void window_restore_span(uint8_t *, const uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t) {}
void attention_kv_build(const uint8_t *, uint32_t, const uint8_t *, const uint32_t *, uint32_t,
                        uint32_t, const int32_t *, uint32_t, uint16_t *, int32_t *, bool) {}
void attention_kv_build_batch(const uint8_t *, LongKvBatch, const uint8_t *, const uint32_t *,
                              uint32_t, uint32_t, const int32_t *, uint16_t *, int32_t *, bool) {}
void attention_kv_build_multi(Engine &, const AttentionBatch &, uint32_t, uint32_t, uint32_t, uint32_t, bool) {}
void shared_kv_indices(int32_t *, const uint32_t *, uint32_t, uint32_t, uint32_t, uint32_t,
                       uint32_t, const uint32_t *, const int32_t *) {}
void decode_groups(Engine &, uint32_t, uint32_t) {}
void decode_gather(Engine &, uint32_t, uint32_t, uint32_t, int, bool) {}
void dfly_global_kv_store(Engine &, uint32_t, uint32_t, bool) {}
void unpack_fp8_rows(const uint8_t *, uint16_t *, uint32_t) {}
void pack_group_cols_bf16(const uint16_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint16_t *) {}
void scatter_group_cols_bf16(const uint16_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint16_t *) {}
void dequant_engram_rows(const uint8_t *, uint16_t *, uint32_t, const DecodeState *, uint32_t, const uint64_t *) {}
void engram_gate(const uint16_t *, const uint16_t *, const uint16_t *, const uint16_t *,
                 const uint8_t *, uint32_t count, uint16_t *) {
    record(OpKind::EngramGate, count);
}
void moe_route(const float *, const float *, const float *, const uint8_t *, uint32_t, uint32_t,
               uint32_t, uint32_t *, float *, bool) {}
bool moe_bucket_jobs(const uint32_t *, uint32_t *, uint32_t *, uint32_t *, uint32_t, uint32_t, uint32_t) {
    return true;
}
void store_u32(uint32_t *, uint32_t) {}
void ring_scatter_bf16(uint16_t *, const uint16_t *, const uint32_t *, uint32_t) {}
void gather_rows_bf16(const uint16_t *, uint32_t, const uint32_t *, uint32_t, uint16_t *) {}
void logits_local_argmax(const float *, uint32_t, uint32_t, uint32_t, uint32_t *, float *, const uint32_t *) {}
void logits_local_gumbel(const float *, uint32_t, uint32_t, uint32_t, float, uint64_t, uint64_t,
                         uint32_t, uint32_t *, float *) {}
hm_engine_status_t dense_rows(const TensorRef &w, const uint16_t *, uint32_t m, void *, hm_dtype_t,
                              const uint32_t *, uint32_t) {
    record(w.is_zip3 ? OpKind::Zip3Gemm : OpKind::Bf16Gemm, m, w.rows, w.cols, 99);
    return HM_ENGINE_OK;
}
} // namespace ops

} // namespace hmrt

namespace {

using namespace hmrt;

struct Harness {
    Engine e;
    std::unique_ptr<Engine> lane_b;
    std::vector<uint8_t> scratch_a, scratch_b;
    std::vector<uint8_t> dummy_buf;
    std::vector<uint8_t> dummy_eng_landing;
    std::vector<AttentionBatch> attn_batches;
    std::array<SeqState, 4> seq_storage;
    std::array<uint32_t, 8> dummy_u32{};
    hm_expert dummy_expert{};
    hm_expert_u2 dummy_expert_u2{};
    EngramPrefetch::Job prefetch;

    explicit Harness(bool u2 = true, bool dual = false) {
        // Large enough for padded_projection (up to 65 * 25600 * 4 = 6.66 MiB).
        constexpr size_t kScratch = 8u << 20;
        scratch_a.resize(kScratch, 0);
        scratch_b.resize(kScratch, 0);
        dummy_buf.resize(kTmpF32Bytes, 0);
        dummy_eng_landing.resize(256, 0);
        attn_batches.resize(kLayers * 2);

        e.cfg.rank = 0;
        e.pair_qkv = true;
        e.grouped_min = 65;
        e.pingpong = dual;
        e.pingpong_min = 256;
        e.yoco_skip = false;
        e.kv_unpack_reuse = 0;
        e.hip_graphs = false;
        e.cp_graph = false;

        auto make_tensor = [&](uint32_t rows, uint32_t cols, DType dtype, bool replicated, bool zip3) {
            TensorRef t{};
            t.ptr = dummy_buf.data();
            t.rows = rows;
            t.cols = cols;
            t.dtype = dtype;
            t.replicated = replicated;
            t.is_zip3 = zip3;
            return t;
        };

        e.w.layers.resize(kLayers);
        for (int l = 0; l < kLayers; ++l) {
            auto &L = e.w.layers[l];
            L.local_heads = 24;
            L.n_groups = 3;
            L.experts_count = kExperts;
            L.moe_topk = kTopK;
            L.hc_attn_fn = make_tensor(24, kHcDim, DType::F32, true, false);
            L.hc_ffn_fn = make_tensor(24, kHcDim, DType::F32, true, false);
            L.wq_a = make_tensor(kQLora, kHidden, DType::BF16, true, true);
            L.wkv = make_tensor(kKVDim, kHidden, DType::BF16, true, true);
            L.wq_b = make_tensor(L.local_heads * kHeadDim, kQLora, DType::BF16, false, true);
            L.wo_a = make_tensor(L.n_groups * kOLora, L.n_groups * kGroupRows, DType::F8, false, false);
            L.wo_a_scale = make_tensor(1, 1, DType::OTHER, false, false);
            L.wo_a_fp8 = true;
            L.wo_b = make_tensor(kHidden, L.n_groups * kOLora, DType::BF16, false, true);
            L.gate_w = make_tensor(kExperts, kHidden, DType::BF16, true, true);
            L.comp_wkv = make_tensor(kKVDim, kHidden, DType::BF16, true, true);
            L.comp_wgate = make_tensor(kKVDim, kHidden, DType::BF16, true, true);
            L.idx_wk = make_tensor(kIndexDim, kKVDim, DType::BF16, true, true);
            L.idx_wq_b = make_tensor(kIndexHeads * kIndexDim, kQLora, DType::F8, true, false);
            L.idx_wq_b_scale = make_tensor(1, 1, DType::OTHER, true, false);
            L.idx_wproj = make_tensor(kIndexHeads, kHidden, DType::BF16, true, false);
            L.engram_wkv = make_tensor(25600, 2048, DType::F8, false, false);
            L.engram_wkv_scale = make_tensor(1, 1, DType::OTHER, false, false);
            L.experts_dev = &dummy_expert;
            L.experts_u2_dev = u2 ? &dummy_expert_u2 : nullptr;
        }

        auto bind_ptrs = [&](Engine &eng, std::vector<uint8_t> &grouped_scratch) {
            auto *p16 = reinterpret_cast<uint16_t *>(dummy_buf.data());
            auto *p32 = reinterpret_cast<float *>(dummy_buf.data());
            auto *pu32 = reinterpret_cast<uint32_t *>(dummy_buf.data());
            auto *p8 = dummy_buf.data();
            eng.h_bf16 = p16;
            eng.h_bf16_b = p16;
            eng.x_norm = p16;
            eng.attn_out_x = p16;
            eng.ffn_out_x = p16;
            eng.kv_full = p16;
            eng.qr_full = p16;
            eng.q_buf = p16;
            eng.tmp_bf16 = p16;
            eng.tmp_f32 = p32;
            eng.tmp_f32_bytes = kTmpF32Bytes;
            eng.tmp_u32 = pu32;
            eng.coll_f32 = p32;
            eng.hc_mix = p32;
            eng.hc_attn24 = p32;
            eng.hc_ffn24 = p32;
            eng.pre_mix = p32;
            eng.hc_partial = p32;
            eng.hc_counters = pu32;
            eng.gate_logits = p32;
            eng.gate_ids = pu32;
            eng.gate_routes = p32;
            eng.moe_f32 = p32;
            eng.moe_counts = pu32;
            eng.moe_offsets = pu32;
            eng.moe_jobs = pu32;
            eng.moe_groups = p8;
            eng.moe_dedup_scratch = p8;
            eng.moe_dedup_bytes = 1u << 20;
            eng.moe_grouped_scratch = grouped_scratch.data();
            eng.moe_grouped_scratch_bytes = grouped_scratch.size();
            eng.eng_embed = p16;
            eng.eng_kv_bf16 = p16;
            eng.eng_reader[0] = reinterpret_cast<hm_engram_reader_t *>(1);
            eng.eng_reader[1] = reinterpret_cast<hm_engram_reader_t *>(1);
            eng.attn_packed = p8;
            eng.packed_qkv = p8;
            eng.window_tmp = p8;
            eng.window_ring = p8;
            eng.spec_snap = p8;
            eng.attn_kv = p16;
            eng.attn_idx = reinterpret_cast<int32_t *>(pu32);
            eng.attn_idx_batch = reinterpret_cast<int32_t *>(pu32);
            eng.comp_in = p16;
            eng.comp_latent = p16;
            eng.comp_key = p16;
            eng.comp_kv_f32 = p32;
            eng.comp_gate_f32 = p32;
            eng.comp_kv_pairs = p32;
            eng.comp_gate_pairs = p32;
            eng.comp_state = p32;
            eng.group_start_dev = pu32;
            eng.group_last_dev = pu32;
            eng.index_q_bf16 = p16;
            eng.index_q_packed = pu32;
            eng.index_weights = p32;
            eng.index_lengths = pu32;
            eng.index_logits = p32;
            eng.index_scratch = pu32;
            eng.topk_pos = pu32;
            eng.cand_ids = pu32;
            eng.main_hidden = p16;
            eng.row_pos_dev = pu32;
            eng.row_token_dev = pu32;
            eng.row_kind_dev = p8;
            eng.row_embed_row_dev = pu32;
            eng.row_mask_dev = p8;
            eng.page_table_dev = pu32;
            eng.seq_page_table_tmp = pu32;
            eng.kv_pages = p8;
            eng.kv_page_slot_count = 64;
            eng.attention_batches = attn_batches.data();
            eng.device_error = dummy_u32.data();
            eng.slot_seq.resize(4);
            for (int i = 0; i < 4; ++i) {
                seq_storage[i].slot = i;
                seq_storage[i].pages.assign(kPageTableStride, 0);
                eng.slot_seq[i] = &seq_storage[i];
            }
        };

        bind_ptrs(e, scratch_a);
        if (dual) {
            e.lane_b = std::make_unique<Engine>();
            auto &b = *e.lane_b;
            b.owner = &e;
            b.cfg = e.cfg;
            b.pair_qkv = e.pair_qkv;
            b.grouped_min = e.grouped_min;
            b.kv_unpack_reuse = e.kv_unpack_reuse;
            bind_ptrs(b, scratch_b);
            e.worker.thread = std::thread([] {});
            CHECK(e.compute_lane.start([]() noexcept { return HM_ENGINE_OK; }) == HM_ENGINE_OK);
        }

        for (unsigned li = 0; li < 2; ++li) {
            prefetch.mapped[li] = dummy_eng_landing.data();
            prefetch.ready[li].store(kMaxRows, std::memory_order_release);
        }
    }

    ~Harness() {
        e.compute_lane.stop();
        if (e.worker.thread.joinable()) e.worker.thread.join();
    }

    hm_engine_status_t run_single_slot(uint8_t kind, uint32_t pos, uint32_t rows,
                                       uint32_t total_prompt_tokens, uint32_t prefix_id,
                                       bool yoco_skip) {
        e.plan.clear();
        e.plan.slots.resize(1);
        auto &s = e.plan.slots[0];
        s.seq_id = 1;
        s.kind = kind;
        s.pos = pos;
        s.token_count = rows;
        s.total_prompt_tokens = total_prompt_tokens;
        s.late_flags = kind == 1 ? HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS : 0;
        s.prefix.id = prefix_id;
        s.flags = (kind == 1 ? 5u : 1u) | (prefix_id != kNoPrefix ? 2u : 0u);
        e.plan.spec_verify = (kind == 0 && rows > 1) ? 1u : 0u;
        e.plan.rows.resize(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            e.plan.rows[i] = {1, pos + i, 42, 0, 0, UINT32_MAX,
                              1u | ((kind == 0 || i + 1 == rows) ? 2u : 0u)};
        }
        Run run{0, 0, rows, pos, 0};
        YocoPlan yoco(e.plan, pos, 0, yoco_skip);
        clear_events();
        return target_layers(e, rows, {&run, 1}, prefetch, yoco);
    }
};

// Verify that a small prefix-hit tail matches pre17's exact decode/GEMV/dedup
// dispatch rather than padding to 17/65 WMMA or grouped MoE.
static void test_prefix_hit_small_tails() {
    for (bool u2 : {false, true}) {
        Harness h(u2, false);
        struct Case {
            uint32_t pos, rows, total, prefix_id;
        };
        // Covers the exact failing 257/258 board traces plus general mid-slice
        // prefix hits (odd 128-multiple 129, 22-row tail 150, 7-row tail 3975).
        for (auto [pos, rows, total, pid] : {
                 Case{256, 1, 257, 0},
                 Case{256, 2, 258, 0},
                 Case{128, 1, 129, 3},
                 Case{128, 22, 150, 7},
                 Case{3968, 7, 3975, 5},
             }) {
            for (bool yoco : {false, true}) {
                CHECK(h.run_single_slot(1, pos, rows, total, pid, yoco) == HM_ENGINE_OK);
                // Every HC projection must retain the live step row count, not total.
                CHECK(count_if_event([&](const DispatchEvent &ev) {
                          return ev.op == OpKind::HcProj && ev.extra != rows;
                      }) == 0);
                CHECK(count_if_event([](const DispatchEvent &ev) {
                          return ev.op == OpKind::HcProj;
                      }) == 80);

                // No padded 17-row BF16 WMMA or padded 65-row FP8 WMMA.
                CHECK(count_if_event([&](const DispatchEvent &ev) {
                          return (ev.op == OpKind::Zip3Gemm || ev.op == OpKind::Bf16Gemm) &&
                                 ev.m != rows && ev.m > rows;
                      }) == 0);
                CHECK(count_if_event([&](const DispatchEvent &ev) {
                          return (ev.op == OpKind::Fp8Grouped || ev.op == OpKind::Fp8Wmma) &&
                                 ev.m != rows;
                      }) == 0);

                // Paired Q/KV must run whenever rows <= 16.
                const size_t expected_paired = rows <= 16 ? 40u : 0u;
                CHECK(count_if_event([&](const DispatchEvent &ev) {
                          return ev.op == OpKind::Zip3Pair && ev.m == rows;
                      }) == expected_paired);

                // MoE must NOT jump into grouped prefill for rows < grouped_min.
                CHECK(count_if_event([](const DispatchEvent &ev) {
                          return ev.op == OpKind::MoeGrouped;
                      }) == 0);
                if (rows == 1) {
                    CHECK(count_if_event([&](const DispatchEvent &ev) {
                              return ev.op == OpKind::MoePersistent && ev.m == 1 &&
                                     ev.extra == unsigned(u2);
                          }) == 40);
                } else if (!u2 && rows >= 2 && rows <= 8) {
                    CHECK(count_if_event([&](const DispatchEvent &ev) {
                              return ev.op == OpKind::MoeFusedDedup && ev.m == rows;
                          }) == 40);
                } else {
                    CHECK(count_if_event([&](const DispatchEvent &ev) {
                              return ev.op == OpKind::MoeDedup && ev.m == rows &&
                                     ev.extra == unsigned(u2);
                          }) == 40);
                }
            }
        }
    }
}

// Verify follow-up 1..16 decode/spec-verify steps on the same engine right
// after a prefix-hit prefill (no stale metadata across engine steps).
static void test_followup_decode_steps() {
    Harness h(true, false);
    for (uint32_t pos : {257u, 258u}) {
        for (uint32_t rows : {1u, 6u, 7u, 8u, 12u, 16u}) {
            CHECK(h.run_single_slot(1, 256, pos - 256, pos, 0, true) == HM_ENGINE_OK);
            CHECK(h.run_single_slot(0, pos, rows, 0, kNoPrefix, true) == HM_ENGINE_OK);
            CHECK(h.e.pipe == nullptr);
            CHECK(count_if_event([&](const DispatchEvent &ev) {
                      return ev.op == OpKind::Zip3Pair && ev.m == rows;
                  }) == 40);
            CHECK(count_if_event([&](const DispatchEvent &ev) {
                      return ev.op == OpKind::HcProj && ev.extra == rows;
                  }) == 80);
            CHECK(count_if_event([](const DispatchEvent &ev) {
                      return ev.op == OpKind::MoeGrouped;
                  }) == 0);
            CHECK(count_if_event([&](const DispatchEvent &ev) {
                      return ev.op == OpKind::Fp8Grouped && ev.m == rows;
                  }) == 40);
            if (rows == 1) {
                CHECK(count_if_event([](const DispatchEvent &ev) {
                          return ev.op == OpKind::MoePersistent && ev.m == 1;
                      }) == 40);
            } else {
                CHECK(count_if_event([&](const DispatchEvent &ev) {
                          return ev.op == OpKind::MoeDedup && ev.m == rows;
                      }) == 40);
            }
        }
    }
}

// Verify canonical 4,096-row segmentation, cold YOCO clipping, unaligned chunks,
// 3-segment 8,192-row rings, mixed batches, and full 4,096-row grouped MoE.
static void test_canonical_4096_and_full_grouped() {
    // 1. Cold 257 with YOCO clipping at layer 39 (n=1 of 257) MUST keep original=257.
    {
        Harness h(true, false);
        CHECK(h.run_single_slot(1, 0, 257, 257, kNoPrefix, true) == HM_ENGINE_OK);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped;
              }) == 40);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoePersistent || ev.op == OpKind::MoeDedup;
              }) == 0);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::HcProj && ev.extra == 257;
              }) == 80);
    }

    // 2. Cold 4,096 split in 2,051-row chunks keeps canonical 4,096 Engram boundaries.
    {
        Harness h(true, false);
        CHECK(h.run_single_slot(1, 2051, 2045, 4096, kNoPrefix, false) == HM_ENGINE_OK);
        // First Engram tile at offset 2051 has 256 - (2051 % 256) = 253 rows.
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::EngramGate && ev.m == 253;
              }) == 2);
    }

    // 3. Cold 4,097 and 69,650 last chunk in an 8,192-row ring split at canonical 4,096.
    {
        Harness h(true, false);
        CHECK(h.run_single_slot(1, 0, 4097, 4097, kNoPrefix, false) == HM_ENGINE_OK);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m == 4096;
              }) == 40);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoePersistent && ev.m == 1;
              }) == 40);

        CHECK(h.run_single_slot(1, 65536, 4114, 69650, kNoPrefix, false) == HM_ENGINE_OK);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m == 4096;
              }) == 40);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeDedup && ev.m == 18;
              }) == 40);
    }

    // 4. Full 4,096-row dual-lane grouped MoE optimization on 8,192 rows.
    {
        Harness h(true, true);
        CHECK(h.run_single_slot(1, 0, 8192, 8192, kNoPrefix, false) == HM_ENGINE_OK);
        CHECK(h.e.pipe == nullptr);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m == 4096;
              }) == 80);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m != 4096;
              }) == 0);
    }

    // 5. Unaligned 3-segment 8,192-row ring (pos=128, rows=8065, total=8193),
    //    both cold and prefix-resumed crossing 4,096, preserves canonical 4,096.
    for (uint32_t pid : {kNoPrefix, 0u}) {
        Harness h(true, false);
        CHECK(h.run_single_slot(1, 128, 8065, 8193, pid, false) == HM_ENGINE_OK);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m == 3968;
              }) == 40);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m == 4096;
              }) == 40);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoePersistent && ev.m == 1;
              }) == 40);
        // Tile 0 starts at offset 128 -> first Engram tile is 128 rows.
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::EngramGate && ev.m == 128;
              }) == 2);
    }

    // 6. Prefix-resumed 512-token prompt (pos=256, rows=256) in dual_prefill
    //    keeps step-wide {256, base} so serial, YOCO, and dual match.
    {
        Harness h(true, true);
        CHECK(h.run_single_slot(1, 256, 256, 512, 0, true) == HM_ENGINE_OK);
        CHECK(h.e.pipe == nullptr);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::HcProj && ev.extra != 256;
              }) == 0);
    }

    // 7. Mixed batch (decode + cold prefill crossing 4,096 + decode) keeps
    //    canonical 4,096 for the clipped 3-row prefill tile at pos=4093.
    {
        Harness h(true, false);
        auto &p = h.e.plan;
        p.clear();
        p.slots.resize(3);
        p.slots[0] = {10, 0, 2, 0, 1, {}, {}, 0, 0, 0};
        p.slots[1] = {11, 4093, 4100, 1, 5, {}, {}, 8193, 0, 0};
        p.slots[2] = {12, 17, 3, 0, 1, {}, {}, 0, 0, 0};
        Run runs[] = {{0, 0, 2, 0, 0}, {1, 2, 4100, 4093, 1}, {2, 4102, 3, 17, 2}};
        p.rows.resize(4105);
        for (auto r : runs)
            for (unsigned j = 0; j < r.count; ++j)
                p.rows[r.row0 + j] = {p.slots[r.slot_index].seq_id, r.p0 + j, 42, 0, r.slot_index, UINT32_MAX, 1};
        YocoPlan yoco(p, 0, 0, false);
        clear_events();
        CHECK(target_layers(h.e, 4105, runs, h.prefetch, yoco) == HM_ENGINE_OK);
        // 3-row prefill tile at 4093..4096 keeps canonical original=4096 -> grouped MoE (m=3)
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m == 3;
              }) == 40);
        // 4096-row prefill tile at 4096..8192 -> grouped MoE (m=4096)
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeGrouped && ev.m == 4096;
              }) == 40);
        // 1-row prefill tile at 8192..8193 -> persistent MoE (m=1)
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoePersistent && ev.m == 1;
              }) == 40);
        // Two decode tiles (m=2 and m=3) -> dedup MoE
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeDedup && (ev.m == 2 || ev.m == 3);
              }) == 80);
    }

    // 8. Prefix hit at an exact 4,096 boundary (start_off == 0) keeps exact
    //    live tail dispatch, and a partial multi-chunk prefix hit stays on
    //    canonical prompt_slice consistently with its continuation chunk.
    {
        Harness h(true, false);
        CHECK(h.run_single_slot(1, 4096, 1, 4097, 2, true) == HM_ENGINE_OK);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoePersistent && ev.m == 1;
              }) == 40);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::Zip3Pair && ev.m == 1;
              }) == 40);

        CHECK(h.run_single_slot(1, 69632, 18, 69650, 4, true) == HM_ENGINE_OK);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::MoeDedup && ev.m == 18;
              }) == 40);

        // Partial chunk after odd-128 prefix hit (pos=128, rows=2051, total=3975):
        // does not finish the prompt in one step, so canonical 4,096 Engram
        // alignment (first tile 128 rows) is preserved consistently with step 2.
        CHECK(h.run_single_slot(1, 128, 2051, 3975, 1, false) == HM_ENGINE_OK);
        CHECK(count_if_event([](const DispatchEvent &ev) {
                  return ev.op == OpKind::EngramGate && ev.m == 128;
              }) == 2);
    }
}

} // namespace

int main() {
    test_prefix_hit_small_tails();
    test_followup_decode_steps();
    test_canonical_4096_and_full_grouped();
    std::puts("test_p7_prefix_parity: all checks passed");
    return 0;
}
