#include "runtime_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include <hip/hip_runtime.h>

namespace hmrt {
struct CpProgram::MemoryOps {};
CpProgram::~CpProgram() = default;
void EngramPrefetch::stop() {}
static std::vector<float> g_sim_full_logits;
static uint32_t g_sim_sizes[3]{};
static uint32_t g_sim_offsets[3]{};

struct WireExchange {
    uint32_t rank = 0;
    std::vector<uint8_t> payload[3];
    size_t cursor = 0;
    uint32_t link(uint32_t r) const { return r > rank ? r - 1u : r; }
};
static WireExchange *g_wire = nullptr;

static void sim_softmax_stats(const float *shard, uint32_t n_local, float inv_t, float &out_max,
                              float &out_sum) {
    float m = -INFINITY;
    for (uint32_t c = 0; c < n_local; ++c) {
        float x = shard[c];
        float v = x * inv_t;
        if (std::isnan(v) || (std::isinf(v) && v > 0.f)) {
            out_max = std::numeric_limits<float>::quiet_NaN();
            out_sum = 0.f;
            return;
        }
        if (v > m) m = v;
    }
    float sum = 0.f;
    if (std::isfinite(m)) {
        for (uint32_t c = 0; c < n_local; ++c) {
            sum += std::exp(shard[c] * inv_t - m);
        }
    }
    out_max = m;
    out_sum = sum;
}

static void sim_sample_shard(const float *shard, uint32_t n_local, uint32_t col_off, float inv_t,
                             float local_max, float local_target, uint32_t &out_tok,
                             float &out_logit) {
    float running = 0.f;
    uint32_t last_pos = UINT32_MAX;
    for (uint32_t c = 0; c < n_local; ++c) {
        const float w = std::exp(shard[c] * inv_t - local_max);
        if (w > 0.f) last_pos = c;
        if (running + w > local_target && w > 0.f) {
            out_tok = col_off + c;
            out_logit = shard[c];
            return;
        }
        running += w;
    }
    const uint32_t idx = (last_pos < n_local) ? last_pos : 0u;
    out_tok = col_off + idx;
    out_logit = shard[idx];
}

namespace ops {
bool signal_seq(void *, uint64_t *, uint64_t) { return true; }
bool signal_seq(void *, uint64_t *, uint64_t, const uint32_t *, uint32_t *) { return true; }
void logits_softmax_stats(const float *logits, const SoftmaxStatsParams *params, uint32_t count,
                          uint32_t n_local, float *out_max, float *out_sum, float *, uint32_t) {
    for (uint32_t b = 0; b < count; ++b) {
        sim_softmax_stats(logits + size_t(params[b].src_row) * n_local, n_local, params[b].inv_t,
                          out_max[b], out_sum[b]);
    }
}

void logits_sample_shard(const float *logits, const SampleShardParams *params, uint32_t count,
                         uint32_t n_local, uint32_t col_off, uint32_t *out_tokens,
                         float *out_logits) {
    for (uint32_t b = 0; b < count; ++b) {
        float lg = 0.f;
        sim_sample_shard(logits + size_t(params[b].src_row) * n_local, n_local, col_off,
                         params[b].inv_t, params[b].local_max, params[b].local_target,
                         out_tokens[b], lg);
        if (out_logits) out_logits[b] = lg;
    }
}
} // namespace ops
} // namespace hmrt

extern "C" {
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t count, hipMemcpyKind, hipStream_t) {
    std::memcpy(dst, src, count);
    return hipSuccess;
}
hipError_t hipGetLastError(void) { return hipSuccess; }
hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipMemsetAsync(void *dst, int value, size_t count, hipStream_t) {
    std::memset(dst, value, count);
    return hipSuccess;
}
hipError_t hipMemcpy(void *dst, const void *src, size_t count, hipMemcpyKind) {
    std::memcpy(dst, src, count);
    return hipSuccess;
}
hm_transport_status_t hm_rdma_engine_exchange_inline(hm_rdma_engine_t *,
                                                     hm_rdma_inline_exchange_t *ex, uint64_t) {
    if (!hmrt::g_wire || !ex || ex->length > HM_RDMA_INLINE_MAX_BYTES) return HM_TRANSPORT_E_INVALID;
    auto &w = *hmrt::g_wire;
    if (w.cursor + ex->length > w.payload[w.rank].size()) return HM_TRANSPORT_E_RDMA_PROTOCOL;
    if (std::memcmp(ex->local, w.payload[w.rank].data() + w.cursor, ex->length) != 0)
        return HM_TRANSPORT_E_RDMA_PROTOCOL;
    for (uint32_t r = 0; r < 3u; ++r) {
        if (r == w.rank) continue;
        std::memcpy(ex->peer[w.link(r)], w.payload[r].data() + w.cursor, ex->length);
    }
    w.cursor += ex->length;
    return HM_TRANSPORT_OK;
}
const char *hm_transport_status_str(hm_transport_status_t) { return "mock"; }
}

#include "src/spec.cpp"

namespace {
#define MUST(cond, msg)                                                                            \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg);                             \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

template <class T, class = void>
struct HasSuffixStatsMember : std::false_type {};
template <class T>
struct HasSuffixStatsMember<T, std::void_t<decltype(std::declval<T &>().suffix_stats)>>
    : std::true_type {};

template <class T, class = void>
struct HasVerifyDraftsMethod : std::false_type {};
template <class T>
struct HasVerifyDraftsMethod<
    T, std::void_t<decltype(std::declval<const T &>().verify_drafts(true, 1u))>> : std::true_type {
};

#ifdef EXPECT_A30B
static_assert(!HasSuffixStatsMember<hmrt::SeqState>::value,
              "SeqState::suffix_stats must be removed in spellbreak-a30b");
static_assert(!HasVerifyDraftsMethod<hmrt::SeqState>::value,
              "SeqState::verify_drafts must be removed in spellbreak-a30b");
#endif

static hm_engine_status_t run_single_draft_case(float peak_logit, uint32_t peak_rank,
                                                uint32_t peak_local_idx, float tail_logit,
                                                float temperature, uint64_t step_id,
                                                double &out_qd, uint32_t &out_pick) {
    using namespace hmrt;
    int sizes[3]{};
    split32_extents(kVocab, sizes);
    for (int r = 0; r < 3; ++r) g_sim_sizes[r] = uint32_t(sizes[r]);
    g_sim_offsets[0] = 0u;
    g_sim_offsets[1] = g_sim_sizes[0];
    g_sim_offsets[2] = g_sim_sizes[0] + g_sim_sizes[1];

    g_sim_full_logits.assign(size_t(kVocab), tail_logit);
    const uint32_t peak_tok = g_sim_offsets[peak_rank] + peak_local_idx;
    g_sim_full_logits[peak_tok] = peak_logit;

    const float inv_t = spec_inv_temp(temperature);
    float lm[3]{}, ls[3]{};
    for (int r = 0; r < 3; ++r) {
        sim_softmax_stats(g_sim_full_logits.data() + g_sim_offsets[r], g_sim_sizes[r], inv_t, lm[r],
                          ls[r]);
    }
    ShardedSoftmaxGlobal g{};
    if (!combine_sharded_softmax_stats(lm, ls, g)) return HM_ENGINE_E_PROTOCOL;

    Rng rng(mix64(42ULL ^ (step_id * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(7u) << 32) ^
                  (0u * 131u + 1000u + 1u)));
    int owner = -1;
    float local_target = 0.f;
    select_sharded_owner(g.w, g.local_sum, rng.uniform01(), owner, local_target);

    uint32_t sampled_tok = 0;
    float sampled_logit = 0.f;
    sim_sample_shard(g_sim_full_logits.data() + g_sim_offsets[owner], g_sim_sizes[owner],
                     g_sim_offsets[owner], inv_t, g.local_max[owner], local_target, sampled_tok,
                     sampled_logit);

    WireExchange wire{};
    for (int r = 0; r < 3; ++r) {
        wire.payload[r].resize(16u, 0u);
        std::memcpy(wire.payload[r].data(), &lm[r], 4u);
        std::memcpy(wire.payload[r].data() + 4u, &ls[r], 4u);
        if (r == owner) {
            std::memcpy(wire.payload[r].data() + 8u, &sampled_tok, 4u);
            std::memcpy(wire.payload[r].data() + 12u, &sampled_logit, 4u);
        }
    }

    hm_engine_status_t last_st = HM_ENGINE_OK;
    std::vector<uint32_t> arg_host(kMaxRows * 2u, 0u);
    std::vector<uint32_t> tmp_dev(49152u, 0u);
    std::vector<float> slab_dev(kSpecQMaxHeadRows, 0.f);
    uint8_t dummy_rdma = 0;

    for (uint32_t rank = 0; rank < 3u; ++rank) {
        wire.rank = rank;
        wire.cursor = 0u;
        g_wire = &wire;

        Engine e{};
        e.cfg.rank = rank;
        e.fabric.connected = true;
        e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(&dummy_rdma);
        e.fabric.peer_link[rank] = -1;
        for (uint32_t p = 0; p < 3u; ++p) {
            if (p != rank) e.fabric.peer_link[p] = int(wire.link(p));
        }
        e.arg_host_buf = arg_host.data();
        e.tmp_u32 = tmp_dev.data();
        e.spec_q_logits = slab_dev.data();
        e.w.head_rows = g_sim_sizes[rank];
        e.w.head_off = g_sim_offsets[rank];

        SeqState seq{};
        seq.seq_id = 7u;
        seq.slot = 0;
        seq.emitted = 0u;
        seq.sp.temperature = temperature;
        seq.sp.top_p = 1.0f;
        seq.sp.top_k = 0u;
        seq.sp.seed = 42ULL;
        seq.sp.flags = 1u;
        if (!spec_q_reserve(e, seq, 1u, e.w.head_rows)) return HM_ENGINE_E_CAPACITY;

        SeqState *seqs[1] = {&seq};
        uint8_t use_sh[1] = {1u};
        uint32_t picks[1] = {UINT32_MAX};
        hm_engine_status_t st = draft_sample_sharded_depth(
            e, g_sim_full_logits.data() + g_sim_offsets[rank], g_sim_sizes[rank],
            g_sim_offsets[rank], 1u, seqs, use_sh, 0u, 1u, step_id, picks);
        g_wire = nullptr;
        if (st != HM_ENGINE_OK) return st;
        out_qd = seq.pending_q_sharded_rows[0].q_d;
        out_pick = picks[0];
        last_st = st;
        spec_q_release(e, seq);
    }
    return last_st;
}
} // namespace

int main() {
    using namespace hmrt;
    // Reproduce Case 3b (409,647-token warm repeat, temperature=0.6, top_p=1.0, top_k=0, seed=42)
    // across all 3 ranks with sharp logits where float(x * inv_t) rounds down vs double(x * inv_t).
    for (float peak : {20.0f, 25.0f, 40.0f}) {
        double qd = 0.0;
        uint32_t pick = 0u;
        hm_engine_status_t st =
            run_single_draft_case(peak, 1u, 777u, -20.0f, 0.6f, 308ULL, qd, pick);
        std::printf("peak=%.1f T=0.6 -> status=%d qd=%.12f pick=%u\n", double(peak), int(st), qd,
                    pick);
        MUST(st == HM_ENGINE_OK, "draft_sample_sharded_depth must succeed on sharp T=0.6 peak");
        MUST(qd == 1.0, "exact dominant sharp peak must have q_d == 1.0");
    }

    // Sweep multiple non-power-of-two temperatures where 1/T is not exact in float32.
    for (float temp : {0.1f, 0.3f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 1.2f}) {
        for (int i = 0; i < 64; ++i) {
            float peak = 10.0f + float(i) * 0.137f;
            double qd = 0.0;
            uint32_t pick = 0u;
            hm_engine_status_t st =
                run_single_draft_case(peak, uint32_t(i % 3), 19u + uint32_t(i * 17), -100.0f, temp,
                                      320ULL + uint64_t(i), qd, pick);
            MUST(st == HM_ENGINE_OK, "sweep must never fail with HM_ENGINE_E_PROTOCOL");
            MUST(qd > 0.0 && qd <= 1.0, "q_d must remain in (0, 1]");
        }
    }

    // Verify forward.cpp's shared sharded_softmax_prob helper invariants when EXPECT_A30B is set.
#ifdef EXPECT_A30B
    for (float peak : {20.0f, 25.0f, 40.0f}) {
        const float inv_t = spec_inv_temp(0.6f);
        const float max_v = peak * inv_t;
        const double pd = sharded_softmax_prob(peak, inv_t, max_v, 1.0);
        MUST(pd == 1.0, "sharded_softmax_prob must return exact 1.0 for dominant peak");
    }
    MUST(sharded_softmax_prob(std::numeric_limits<float>::quiet_NaN(), 1.666f, 10.f, 1.0) == 0.0,
         "NaN logit must return 0.0");
    MUST(sharded_softmax_prob(-INFINITY, 1.666f, 10.f, 1.0) == 0.0,
         "-inf logit must return 0.0");
    MUST(sharded_softmax_prob(INFINITY, 1.666f, 10.f, 1.0) == 0.0,
         "+inf logit must return 0.0");
    MUST(sharded_softmax_prob(1e35f, 1e5f, 1e38f, 1.0) == 0.0,
         "overflowed scaled logit must return 0.0");
    MUST(sharded_softmax_prob(20.0f, spec_inv_temp(0.6f), 33.333332f, 0.0) == 0.0,
         "zero sum_v must return 0.0");
    MUST(sharded_softmax_prob(20.0f, spec_inv_temp(0.6f), 33.333332f, -1.0) == 0.0,
         "negative sum_v must return 0.0");

    // Verify Defect #2: SuffixStats/verify_drafts gone, available_drafts stays untrimmed,
    // and A19 concurrent draft_cap backoff stays intact.
    SeqState greedy;
    greedy.sp.temperature = 0.f;
    greedy.suffix_hit = true;
    greedy.pending_draft_count = 16u;
    for (unsigned i = 0; i < kDraftBackoffRejects; ++i) greedy.observe(17u, 1u);
    MUST(greedy.available_drafts() == 16u, "available_drafts must stay untrimmed");
    MUST(greedy.draft_cap(1u, true) == kSpecMaxDrafts, "solo draft_cap must stay uncapped");
    MUST(greedy.draft_cap(8u, true) == 0u, "A19 concurrent backoff must stay intact");
    MUST(!HasSuffixStatsMember<SeqState>::value, "suffix_stats member must be gone");
    MUST(!HasVerifyDraftsMethod<SeqState>::value, "verify_drafts method must be gone");
    std::printf("ALL spellbreak-a30b host checks PASSED\n");
#else
    std::printf("PASS (baseline probe)\n");
#endif
    return 0;
}
