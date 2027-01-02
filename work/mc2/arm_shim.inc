// arm_shim.inc — included once per arm, inside namespace ARM_NS.
//   ARM_HEADER  real dist_index.hpp (pinned base or candidate), included verbatim
//   ARM_FN      the real index_queries_dist text for this arm
//   ARM_YOCO    1 when the arm takes a YocoPlan parameter
//   ARM_SKIP    1 when the arm can publish the half-rate stride (skips, both)
// Everything the arm text touches is declared here with the real member names.
// Harness-only additions are marked HARNESS.
namespace ARM_NS {

// ---- HIP surface used by the arm text -------------------------------------
using hipStream_t = void *;
enum hipMemcpyKind { hipMemcpyHostToHost = 0, hipMemcpyHostToDevice = 1,
                     hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
constexpr int hipSuccess = 0;
inline int hipMemcpyAsync(void *dst, const void *src, size_t n, hipMemcpyKind kind, hipStream_t s) {
    return hx::copy1d(static_cast<hx::Rank *>(s), dst, src, n, int(kind));
}
inline int hipMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                            size_t width, size_t height, hipMemcpyKind kind, hipStream_t s) {
    return hx::copy2d(static_cast<hx::Rank *>(s), dst, dpitch, src, spitch, width, height,
                      int(kind));
}
inline int hipStreamSynchronize(hipStream_t s) { return hx::sync(static_cast<hx::Rank *>(s)); }

// ---- real declarations sliced from pinned/c13 ------------------------------
#include "shim_types.inc"
#if ARM_YOCO
#include "yoco_candidate.inc"
#endif

// ---- engine status, context, sequence state, batch -------------------------
enum hm_engine_status_t { HM_ENGINE_OK = 0, HM_ENGINE_E_CAPACITY = 1, HM_ENGINE_E_PROTOCOL = 2,
                          HM_ENGINE_E_HIP = 3, HM_ENGINE_E_RDMA = 4 };
struct hm_context { void *stream; uint32_t *device_error; };
// HARNESS: the arm only reads SeqState::pages.
struct SeqState { std::vector<uint32_t> pages; };
// HARNESS: reduced to the members the arm reads (size, entries[].row/count/slot).
struct AttentionBatch {
    struct Entry {
        unsigned row = 0, count = 0, pos = 0, slot = 0, offset = 0, start = 0, span = 0, groups = 0;
        unsigned prefix_end = 0, first_group = 0;
        bool save = false, selected = false, dense = false;
        unsigned window_offset = 0;
        uint8_t *prefix = nullptr;
    } entries[HM_STEP_MAX_SLOTS];
    unsigned size = 0, keys = 0, width = 0, rows = 0, completed = 0, max_groups = 0, windows = 0;
    unsigned reserved = 0;
};

// ---- real dist_index.hpp (verbatim, re-included per arm namespace) ---------
#undef HM_RUNTIME_DIST_INDEX_HPP
#include ARM_HEADER
// HARNESS: the arm reaches the frame from the host only through pack_frame and
// stamp_frame_status, so wrapping those two counts the host frame bytes exactly
// without touching the arm text. Every other name is the real one.
namespace dist_idx_acct {
using hmrt::dist_idx::kHostScratchWords;
using hmrt::dist_idx::kWorldSize;
using hmrt::dist_idx::kTopTokens;
using hmrt::dist_idx::kTopBlocks;
using hmrt::dist_idx::kStatusBadPage;
using hmrt::dist_idx::kStatusProtocol;
using hmrt::dist_idx::kPeerSlotWords;
using hmrt::dist_idx::ChunkPlan;
using hmrt::dist_idx::PeerOut;
using hmrt::dist_idx::eligible;
using hmrt::dist_idx::boundary;
using hmrt::dist_idx::pages_valid_for_row;
using hmrt::dist_idx::map_device_error;
using hmrt::dist_idx::chunk_count;
using hmrt::dist_idx::build_chunk_plan;
using hmrt::dist_idx::per_rank_cap;
using hmrt::dist_idx::validate_chunk_frames;
using hmrt::dist_idx::validate_id_list;
using hmrt::dist_idx::stride_words;
#if ARM_YOCO
using hmrt::dist_idx::kBlockStageRows;
using hmrt::dist_idx::stride_bytes;
using hmrt::dist_idx::validate_block_list;
#endif
inline bool pack_frame(bool candidates, uint32_t status, uint32_t row_count,
                       const uint32_t *tokens, const uint32_t *blocks,
                       uint32_t *out_words, size_t out_cap_words) {
    const bool ok = hmrt::dist_idx::pack_frame(candidates, status, row_count, tokens, blocks,
                                               out_words, out_cap_words);
    if (ok && hx::tls_rank)
        hx::tls_rank->acct.host_frame_bytes +=
            (row_count ? size_t(row_count) * stride_words(candidates) : 1u) * sizeof(uint32_t);
    return ok;
}
#if ARM_YOCO
inline bool stamp_frame_status(bool candidates, uint32_t row_count, uint32_t *frame,
                               size_t frame_words) {
    const bool ok = hmrt::dist_idx::stamp_frame_status(candidates, row_count, frame, frame_words);
    if (ok && hx::tls_rank)
        hx::tls_rank->acct.host_frame_bytes += (row_count ? size_t(row_count) : 1u) * sizeof(uint32_t);
    return ok;
}
#endif
} // namespace dist_idx_acct
namespace dist_idx = dist_idx_acct;
static_assert(dist_idx::kHostScratchWords == hx::kHostScratchWordsV, "harness scratch words");
static_assert(dist_idx::kTopTokens == hx::kTopTokensV && dist_idx::kTopBlocks == hx::kTopBlocksV,
              "harness payload widths");
static_assert(kGatherBytes == hx::kGatherBytesV, "harness gather bytes");

// ---- Engine: real member names, harness-only rs ---------------------------
struct Engine {
    struct Cfg { uint32_t world_size = 3, rank = 0; } cfg;
    Engine *owner = nullptr;
    StepPlan plan;
    uint8_t *gather_buf = nullptr;
    std::vector<uint32_t> dist_idx_buf;
    uint32_t *topk_pos = nullptr;
    uint32_t *cand_ids = nullptr;
    uint32_t *device_error = nullptr;
    void *stream = nullptr;
    std::atomic<bool> fabric_fatal{false};
    std::vector<SeqState *> slot_seq;
    uint32_t kv_page_slot_count = 0;
    bool dist_index = true;
    hx::Rank *rs = nullptr;   // HARNESS
};
static inline hm_context ctx_of(Engine &e) { return hm_context{e.stream, e.device_error}; }

// ---- device compute stand-in: fills this rank's owned rows on the stream ---
// HARNESS: the real index_queries_chunk launches index/selection kernels; here it
// enqueues one stream op that writes the same ids the oracle expects.
static hm_engine_status_t index_queries_chunk(Engine &e, hm_context, unsigned layer,
        unsigned base, unsigned row_first, unsigned count, unsigned, unsigned, bool,
        bool candidates, unsigned, const AttentionBatch *, unsigned) {
    if (!count) return HM_ENGINE_OK;
    return hx::enqueue_compute(e.rs, layer, base, row_first, count, candidates, &e.plan)
               ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}

// ---- collective: real validation shape, emulated 3-rank exchange ----------
static hm_engine_status_t allgather_index_chunk(Engine &e, const size_t *offsets,
                                               const size_t *bytes, uint8_t *wire_buf) {
    return static_cast<hm_engine_status_t>(
        hx::fabric_post(e.rs, offsets, bytes, wire_buf, e.fabric_fatal));
}

// ---- the arm itself: real source text --------------------------------------
#include ARM_FN

// ---- driver ---------------------------------------------------------------
inline hx::Outcome run_arm(hx::Rank &rs, const hx::Scenario &sc) {
    hx::Outcome out;
    Engine e;
    e.cfg.world_size = 3;
    e.cfg.rank = uint32_t(rs.rank);
    e.dist_index = sc.dist_index;
    e.rs = &rs;
    e.stream = &rs;
    e.gather_buf = rs.gather.data();
    e.topk_pos = rs.topk.data();
    e.cand_ids = rs.cand.data();
    e.device_error = &rs.device_error;
    e.dist_idx_buf = rs.scratch;
    e.kv_page_slot_count = sc.page_count;
    e.plan = hx::make_plan<StepPlan, SlotMeta, RowPlan>(sc);
    e.slot_seq.resize(kMaxSeqSlots, nullptr);
    static thread_local SeqState seq;
    seq.pages.assign(sc.page_count, 0u);
    if (sc.inject == hx::INJ_BAD_PAGE && rs.rank == sc.inject_rank) seq.pages[0] = sc.page_count;
    e.slot_seq[sc.slot] = &seq;
    hx::register_ranges(rs, e.gather_buf, e.dist_idx_buf.data(), e.dist_idx_buf.size(),
                        e.topk_pos, rs.topk.size(), e.cand_ids, rs.cand.size(), e.device_error);
    rs.gather_shadow.assign(rs.gather.begin(), rs.gather.end());
    hx::tls_rank = &rs;

    AttentionBatch batch_storage;
    const AttentionBatch *batch = nullptr;
    if (sc.use_batch) {
        batch_storage.size = 1;
        batch_storage.entries[0].row = 0;
        batch_storage.entries[0].count = sc.count;
        batch_storage.entries[0].slot = sc.slot;
        batch = &batch_storage;
    }
    rs.cr = unsigned(compress_ratio(int(sc.layer)));
    const bool elig = dist_idx::eligible(e.dist_index, e.cfg.world_size, e.cfg.rank, sc.count,
                                         sc.n_groups, false, false, sc.is_prefill);
    out.taken = elig;
    if (!elig) {
        out.status = 0;
        return out;
    }
#if ARM_YOCO
    const YocoPlan yoco(e.plan, sc.p0, sc.prefix, sc.yoco_enabled, sc.cuts);
    const YocoPlan *yp = &yoco;
    rs.late_dead = yoco.active() && sc.candidates && !sc.use_batch &&
                   yoco.late_dead(sc.base + sc.row, sc.count);
    rs.expect_skip = ARM_SKIP && rs.late_dead;
    if (sc.inject == hx::INJ_RANK_DISAGREE && rs.rank == sc.inject_rank) { yp = nullptr; rs.expect_skip = false; }
    auto st = index_queries_dist(e, sc.layer, sc.base, sc.row, sc.count, sc.n, rs.cr, sc.stride,
                                 sc.candidates, sc.cap, batch, sc.slot, yp);
#else
    rs.expect_skip = false;
    auto st = index_queries_dist(e, sc.layer, sc.base, sc.row, sc.count, sc.n, rs.cr, sc.stride,
                                 sc.candidates, sc.cap, batch, sc.slot);
#endif
    out.status = int(st);
    out.fabric_fatal = e.fabric_fatal.load();
    // The engine leaves the last round's peer uploads on the stream and retires
    // them at the next step's first sync. The harness retires them here so the
    // content oracle sees the same device state a later step would see.
    hx::sync(&rs);
    hx::finish(rs, sc, out);
    return out;
}

} // namespace ARM_NS
