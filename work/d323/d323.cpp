// D323 3-rank split-prefill boundary: wait queued completion then 1-word status exchange
// before first publish (stage allreduce). Extracted C21 Run/caller + patched fence fn.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using hm_engine_status_t = int;
enum Status : int {
    HM_ENGINE_OK = 0, HM_ENGINE_E_INVALID = 1, HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_RDMA = 4, HM_ENGINE_E_CAPACITY = 7, HM_ENGINE_E_PROTOCOL = 9,
    HM_ENGINE_UNKNOWN = -1
};
enum { HM_OK = 0, HM_HIP_ERROR = 2, HM_INVALID_ARGUMENT = 1 };
using hm_status_t = int;
using hm_bf16 = uint16_t;
struct hm_context { void *stream = nullptr; uint32_t *device_error = nullptr; };
struct hm_kv_pages { const void *data = nullptr; const uint32_t *table = nullptr;
                     uint32_t table_stride = 0, page_count = 0; unsigned source = 0; };
struct hm_attention {
    const hm_bf16 *q = nullptr, *kv = nullptr; const int32_t *indices = nullptr;
    const uint32_t *positions = nullptr; const float *sink = nullptr;
    const uint32_t *tree = nullptr; uint8_t *output = nullptr;
    uint32_t m = 0, heads = 0, width = 0, n = 0, layer = 0, tree_start = 0;
    hm_kv_pages pages{}; const void *gather = nullptr; size_t gather_bytes = 0;
};
namespace hm {
struct attention_split { const hm_bf16 *kv_hi; uint32_t kv_split; };
hm_status_t hm_sparse_mla_split(hm_context, hm_attention, attention_split);
hm_status_t hm_sparse_mla(hm_context, hm_attention);
}

namespace hmrt {
constexpr int kCandidateLayer = 20, kWindow = 128, kHeadDim = 512, kIndexTopK = 512;
constexpr uint32_t kWindowBytes = 528, kAttnBatchRows = 4096, kSoloKvWidth = 164000;
constexpr uint32_t kRollKvRows = 191, kPageTableStride = 128;
constexpr size_t kTmpBf16Bytes = 64u << 20;
constexpr uint32_t HM_CONTEXT_MAX = 1048576u;
inline uint32_t long_attention_rows(uint32_t pos, uint32_t remaining, uint32_t cr) {
    uint32_t rows = std::min(remaining, 64u);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max(uint32_t(kWindow), cr * kIndexTopK)))
        return 32;
    return rows;
}
struct Run { uint32_t slot_index = 0; };
namespace dist_idx {
constexpr uint32_t kWorldSize = 3, kPrefillMinRows = 2048, kMinGroups = 65536;
constexpr bool eligible(bool en, uint32_t world, uint32_t rank, uint32_t rows, uint32_t groups,
                        bool compact, bool graph, bool prefill) {
    uint32_t min_rows = prefill ? kPrefillMinRows : 1;
    return en && world == kWorldSize && rank < kWorldSize && !compact && !graph &&
           groups >= kMinGroups && rows >= min_rows && rows <= kAttnBatchRows;
}
}
struct SinkRef { const void *ptr = nullptr; };
struct FakeEngine {
    FakeEngine *owner = nullptr;
    bool dist_index = false;
    struct { uint32_t world_size = 3, rank = 0; } cfg{};
    struct { struct { unsigned kind = 1; } slots[1]; } plan{};
    bool cp_capture() const { return false; }
    struct { SinkRef sink; } L{};
    uint8_t *window_tmp = nullptr, *attn_packed = nullptr;
    const uint8_t *kv_pages = nullptr;
    uint32_t *page_table_dev = nullptr, kv_page_slot_count = 8;
    uint16_t *attn_kv = nullptr, *tmp_bf16 = nullptr, *q_buf = nullptr;
    int32_t *attn_idx = nullptr, *attn_idx_batch = nullptr;
    uint32_t *row_pos_dev = nullptr, *topk_pos = nullptr;
    bool idx_src = false;
    unsigned local_heads = 1;
};
}
#include "peer_chain.inc"

// ---------- boundary: mock InlineExchange + extracted patched split_peer_status ----------
#define HM_RDMA_WORLD_SIZE 3u
struct hm_rdma_inline_exchange_t {
    uint8_t local[96]{};
    uint8_t peer[2][96]{};
    uint32_t length = 0;
};
struct Engine {
    struct { uint32_t rank = 0, world_size = 3; } cfg{};
    struct { bool connected = true; const void *rdma = reinterpret_cast<const void *>(1); int peer_link[3]{}; } fabric{};
    uint32_t *device_error = nullptr;
    bool pipe = false;
};
using namespace hmrt;
using peer::run_c21;
using peer::run_v;
using namespace hmrt::ops;

// A split-fence "round" shared by 3 simulated ranks; logical ticks (ns-ish, no sleep).
struct FenceRound {
    int rank = 0;
    uint64_t tick = 0;
    uint32_t words[3]{};        // status each participant sends
    uint8_t posted = 0;         // fence exchange posts
    uint8_t ack = 0;
    uint8_t missing_post = 0, missing_done = 0, timeout = 0;
    bool partial_ack = false;
    uint64_t exchange_start = 0, exchange_end = 0;
    bool complete_before = false, complete_during = false;
    uint64_t bytes_egress = 0, bytes_ingress = 0;
};
struct MockState {
    int rank = 0, layer = 0;
    uint32_t gen = 0;
    // failure injection: kind 1 build, 2 remap at chunk, 3 attention at chunk
    int fail_layer = -1, fail_kind = 0, fail_chunk = 0;
    bool delayed = false;       // delayed = launch OK, queued device_error
    uint64_t complete_offset = 0; // ticks after launch until queued op completes
    bool queued_err = false, err_visible = false, stream_drained = false;
    uint64_t busy_until = 0;
    int chunk_i = 0, chunks = 0, poisoned_chunk = 0; // 0 none, -1 all, >0 chunk index
    bool fast = false, contract_ok = true;
    int build_calls = 0, remap_calls = 0, attend_calls = 0, v_build_calls = 0;
    int layer_builds = 0, layer_remaps = 0, layer_attends = 0;
    int stale_cols = 0, stale_rows = 0, fresh_rows = 0, cols = 0;
    bool poisoned = false, v_last_failed = false;
    std::vector<uint32_t> low_gen, tail_gen;
    std::vector<int32_t> map, tail_map;
};
static MockState *g = nullptr;

namespace hmrt::ops {
hm_engine_status_t attention_kv_build_split(const uint8_t *, uint32_t win_span,
        const uint8_t *, const uint32_t *, uint32_t, uint32_t, uint32_t dense,
        uint32_t overflow, uint16_t *, int32_t *idx_out, uint16_t *kv_hi, int32_t *idx_hi) {
    MockState &s = *g;
    ++s.build_calls; ++s.layer_builds;
    if (s.layer == s.fail_layer && s.fail_kind == 1) {
        if (!s.delayed) return HM_ENGINE_E_HIP;
        s.queued_err = true; s.poisoned_chunk = -1; // rows stay old generation
        return HM_ENGINE_OK;
    }
    SplitKv L{}; L.win_span = win_span; L.dense = dense; L.overflow = overflow;
    L.split = win_span + dense; L.slots = L.split + overflow;
    if (!overflow || !dense || L.slots != split_kv_layout(win_span, dense + overflow).slots)
        s.contract_ok = false;
    if (L.slots != s.low_gen.size() + s.tail_gen.size()) s.contract_ok = false;
    if (!s.fast) {
        std::fill(s.low_gen.begin(), s.low_gen.end(), s.gen);
        std::fill(s.tail_gen.begin(), s.tail_gen.end(), s.gen);
        for (uint32_t i = 0; i < L.split; ++i) idx_out[i] = int32_t(i);
    }
    (void)kv_hi;
    for (uint32_t o = 0; o < L.overflow; ++o) idx_hi[o] = int32_t(L.split + o);
    return HM_ENGINE_OK;
}
hm_engine_status_t split_kv_indices(int32_t *out, LongKvBatch batch, const uint32_t *positions,
        uint32_t w_start, uint32_t win_span, uint32_t cr, uint32_t dense, const uint32_t *picks,
        const int32_t *unpacked, const int32_t *overflow_map) {
    MockState &s = *g;
    ++s.remap_calls; ++s.layer_remaps;
    if (s.layer == s.fail_layer && s.fail_kind == 2 && s.layer_remaps == s.fail_chunk) {
        if (!s.delayed) return HM_ENGINE_E_HIP;
        s.queued_err = true; s.poisoned_chunk = s.fail_chunk;
        return HM_ENGINE_OK; // staged indices for this chunk stay stale
    }
    if (!batch.rows || !batch.stride) { s.contract_ok = false; return HM_ENGINE_E_INVALID; }
    if (!s.fast) {
        for (uint32_t bi = 0; bi < batch.rows; ++bi)
            for (uint32_t c = 0; c < batch.stride; ++c) {
                int32_t ix = split_kv_index(positions[bi], c, w_start, win_span, cr, dense,
                        picks ? picks + size_t(bi) * kIndexTopK : nullptr, unpacked, overflow_map);
                out[size_t(bi) * batch.stride + c] = ix < 0 ? -1 : ix;
            }
    }
    return HM_ENGINE_OK;
}
hm_engine_status_t attention_kv_build_batch(const uint8_t *, LongKvBatch batch,
        const uint8_t *, const uint32_t *, uint32_t, uint32_t, const int32_t *, uint16_t *,
        int32_t *, bool, bool, bool) {
    MockState &s = *g;
    ++s.build_calls; ++s.layer_builds; ++s.v_build_calls;
    s.v_last_failed = false;
    if (s.layer == s.fail_layer && s.v_build_calls == 1 && s.fail_kind != 0) {
        s.v_last_failed = true;
        if (s.delayed) s.queued_err = true;
        return HM_ENGINE_E_HIP; // V void wrapper drops immediate too
    }
    (void)batch; s.gen += 0;
    return HM_ENGINE_OK;
}
}
namespace hm {
hm_status_t hm_sparse_mla_split(hm_context, hm_attention p, attention_split side) {
    MockState &s = *g;
    if (p.n == 0 || p.m == 0 || p.width == 0 || !side.kv_hi || !side.kv_split) {
        s.contract_ok = false; return HM_HIP_ERROR;
    }
    uint32_t chunk = uint32_t(s.attend_calls + 1); // 1-based chunk
    const uint32_t flex = uint32_t(s.low_gen.size() + s.tail_gen.size());
    SplitKv lay{}; lay.split = uint32_t(s.low_gen.size()); lay.slots = flex;
    if (p.n != lay.slots || side.kv_split != lay.split) { s.contract_ok = false; return HM_HIP_ERROR; }
    bool chunk_err = (s.layer == s.fail_layer && s.fail_kind == 3 && int(chunk) == s.fail_chunk);
    if (chunk_err) {
        if (!s.delayed) return HM_HIP_ERROR;
        s.queued_err = true; s.poisoned_chunk = s.fail_chunk;
    }
    if (!s.fast) {
        uint32_t row0 = p.positions[0];
        for (uint32_t bi = 0; bi < p.m; ++bi) {
            if (p.positions[bi] != row0 + bi) s.contract_ok = false;
            bool stale_row = (s.poisoned_chunk == -1) ||
                             (s.poisoned_chunk > 0 && int(chunk) == s.poisoned_chunk);
            for (uint32_t c = 0; c < p.width; ++c) {
                int k = p.indices[size_t(bi) * p.width + c];
                if (k < -1 || k >= int(p.n)) { s.contract_ok = false; continue; }
                if (k < 0) continue;
                uint32_t slot = uint32_t(k);
                uint32_t gv = slot < lay.split ? s.low_gen[slot] : s.tail_gen[slot - lay.split];
                ++s.cols;
                if (gv != s.gen) { ++s.stale_cols; stale_row = true; }
                if (s.poisoned_chunk > 0 && int(chunk) == s.poisoned_chunk) {
                    ++s.stale_cols; stale_row = true;
                }
            }
            if (stale_row) { ++s.stale_rows; s.poisoned = true; } else ++s.fresh_rows;
        }
    }
    ++s.attend_calls; ++s.layer_attends;
    return HM_OK;
}
hm_status_t hm_sparse_mla(hm_context, hm_attention p) {
    MockState &s = *g;
    ++s.attend_calls; ++s.layer_attends;
    if (!s.fast) {
        int cols = int(p.m * p.width);
        s.cols += cols;
        if (s.v_last_failed) { s.stale_cols += cols; s.stale_rows += int(p.m); s.poisoned = true; }
        else s.fresh_rows += int(p.m);
    }
    if (p.m == 0 || p.width == 0 || p.n == 0) s.contract_ok = false;
    return HM_OK;
}
}

// One simulated rank + engine boundary state.
struct Rank {
    MockState m;
    FakeEngine e;
    Engine eng;
    uint32_t device_error = 0;
    std::vector<uint32_t> row_pos, topk;
    std::vector<uint16_t> q;
    std::vector<uint8_t> packed, window;
    std::vector<uint16_t> tmp_raw;
    std::vector<int32_t> map, idx;
    std::vector<uint8_t> pages;
    std::vector<uint32_t> table;
    int status = HM_ENGINE_UNKNOWN;
    bool active = true, callback = false, callback_poison = false, accum_poison = false;
    int stages_acked = 0, timeouts = 0, pub_posted = 0;
    int fence_waits = 0;
    uint8_t pub_posts = 0;
    int pub_poison_mask = 0;
    bool local_err_set = false;
};
struct Sim {
    Rank *r = nullptr;
    FenceRound *f = nullptr;       // current fence round
    bool prewait_peers = true;     // wait-before-exchange
    bool snapshot_exchange = false;// exchange-only / exchange-then-wait
    uint8_t force_missing = 0;     // ranks not joining fence (absent or return-early)
    uint8_t partial_ack_rank = 0;  // bit: rank mailbox ack half-visible only
    uint64_t exchange_lat = 2;
    uint64_t timeout_ns = 1000000000ULL;
    bool saw_error_word[3]{};
    uint64_t word3[3]{};
};
static Sim *S = nullptr;
hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout_ns);

// Models check_device_error: stream drain makes queued completion (and error) visible.
hm_engine_status_t check_device_error(Engine &e) {
    MockState &m = *g;
    Rank &R = S->r[e.cfg.rank];
    ++R.fence_waits;
    if (!m.stream_drained) {
        S->f->tick = std::max(S->f->tick, m.busy_until);
        m.stream_drained = true;
        if (m.queued_err) { m.err_visible = true; R.device_error = 1; }
    }
    return R.device_error ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}
#include "fence_fn.inc"
static hm_engine_status_t mock_exchange(Engine &e, hm_rdma_inline_exchange_t &ex);

// Exchange model: all active participants post 1 word to both peers; wait all; 1 s timeout.
static hm_engine_status_t mock_exchange(Engine &e, hm_rdma_inline_exchange_t &ex) {
    FenceRound &F = *S->f;
    const int me = int(e.cfg.rank);
    uint32_t mine = 0;
    std::memcpy(&mine, ex.local, sizeof(mine));
    F.words[me] = mine;
    F.posted |= uint8_t(1u << me);
    F.exchange_start = F.tick;
    // Peers' arrivals: wait-before-exchange drains their own queue; snapshot skips drain.
    const bool prewait = S->prewait_peers;
    for (int p = 0; p < 3; ++p) {
        if (p == me) continue;
        if (S->force_missing & (1u << p)) continue;
        MockState &pm = S->r[p].m;
        if (prewait && !pm.stream_drained && !S->r[p].local_err_set) {
            F.tick = std::max(F.tick, pm.busy_until);
            pm.stream_drained = true;
            if (pm.queued_err) { pm.err_visible = true; S->r[p].device_error = 1; }
        }
        uint32_t w = 0;
        if (S->r[p].local_err_set) w = uint32_t(S->r[p].status);
        else if (S->r[p].device_error) w = uint32_t(HM_ENGINE_E_HIP);
        std::memcpy(ex.peer[e.fabric.peer_link[p]], &w, sizeof(w));
    }
    const uint8_t need = 0b111u & uint8_t(~S->force_missing);
    // Peer that completes during exchange (transitional window) is still only seen after post.
    for (int p = 0; p < 3; ++p) {
        if (p == me || !(need & (1u << p))) continue;
        if (S->r[p].m.busy_until > F.exchange_start && S->r[p].m.busy_until <= F.exchange_start + S->exchange_lat)
            F.complete_during = true;
        if (S->r[p].m.busy_until <= F.exchange_start) F.complete_before = true;
    }
    const bool ok = S->force_missing == 0 && S->partial_ack_rank == 0;
    if (ok) {
        F.tick += S->exchange_lat;
        F.exchange_end = F.tick;
        F.ack |= uint8_t(1u << me);
        F.bytes_egress += 2 * uint32_t(ex.length);
        F.bytes_ingress += 2 * uint32_t(ex.length);
        return HM_ENGINE_OK;
    }
    F.tick += S->timeout_ns; // bounded logical 1 s
    F.exchange_end = F.tick;
    F.timeout |= uint8_t(1u << me);
    return HM_ENGINE_E_RDMA;
}

hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t) {
    return mock_exchange(e, ex);
}
enum class Fence { None, WaitExchange, ExchangeOnly, ExchangeWait };
static hm_engine_status_t fence_call(Engine &e, hm_engine_status_t local, Fence mode) {
    if (mode == Fence::WaitExchange) return split_peer_status(e, local);
    // rivals implemented with the same pieces
    if (mode == Fence::ExchangeOnly || mode == Fence::ExchangeWait) {
        uint32_t word = 0;
        if (local != HM_ENGINE_OK) word = uint32_t(local);
        else if (e.cfg.rank < 3 && S->r[e.cfg.rank].device_error) word = uint32_t(HM_ENGINE_E_HIP);
        hm_rdma_inline_exchange_t ex{};
        ex.length = sizeof(word);
        std::memcpy(ex.local, &word, sizeof(word));
        S->prewait_peers = false; // exchange-first: peers post pre-drain snapshot
        auto st = mock_exchange(e, ex);
        S->prewait_peers = true;
        auto combine = [&](hm_engine_status_t) {
            uint32_t w[3]{}; std::memcpy(&w[e.cfg.rank], ex.local, 4);
            for (int r = 0; r < 3; ++r) if (r != int(e.cfg.rank))
                std::memcpy(&w[r], ex.peer[e.fabric.peer_link[r]], 4);
            uint32_t worst = 0;
            for (int r = 0; r < 3; ++r) worst = std::max(worst, w[r]);
            return worst == 0 ? HM_ENGINE_OK : hm_engine_status_t(worst);
        };
        if (st != HM_ENGINE_OK) return local != HM_ENGINE_OK ? local : st;
        auto cst = combine(st);
        if (mode == Fence::ExchangeWait && local == HM_ENGINE_OK) {
            auto wst = check_device_error(e); // too late: peers already got OK
            if (wst != HM_ENGINE_OK) return wst;
        }
        return cst;
    }
    return local;
}

static constexpr uint32_t kLayers2[2] = {4, 5};
struct ChunkCfg { uint32_t p0, cnt, cr; int chunks; };

struct Stage {
    uint8_t fpost = 0, fack = 0, fmiss = 0, fdone = 0, ftimeout = 0;
    uint32_t fwords[3]{};
    bool complete_before = false, complete_during = false, partial_ack = false;
    uint64_t xbytes = 0;
    uint8_t ppost = 0, pack = 0, pmiss = 0, pdone = 0, ptimeout = 0;
    bool pub_poison = false;
    uint64_t tick = 0;
    int fwaits = 0;
};
struct Case {
    const char *arm, *name;
    bool use_v = false;
    Fence fence = Fence::None;
    bool queued_delayed = false;   // delayed device error queued
    uint64_t complete_offset = 0;  // when queued completion lands
    int fail_kind = 0, fail_chunk = 0; // 1 build,2 remap,3 attend
    bool fail_layer4 = false;      // else layer5
    int fail_rank = 2;
    int absent = -1;
    bool partial_ack = false;
    bool ack_fault = false;
    bool post_wo_b_error = false;  // queued error after fence (uncovered window)
    bool join_on_error = true;     // candidate joins exchange with error word
    ChunkCfg cfg{327416, 640, 2, 10};
    int mode = 0;                  // test mode selector for assertions
};
static Case mk(const char *arm, const char *name, bool use_v = false, Fence fence = Fence::None,
               bool delayed = false, uint64_t off = 0, int kind = 0, int chunk = 0) {
    Case c{}; c.arm = arm; c.name = name; c.use_v = use_v; c.fence = fence;
    c.queued_delayed = delayed; c.complete_offset = off; c.fail_kind = kind; c.fail_chunk = chunk;
    return c;
}
struct Result {
    int host[3]{}; int stale_rows[3]{}; int stale_cols[3]{};
    int stages_acked[3]{}, timeouts[3]{}, fwaits[3]{};
    Stage l4, l5;
    int callback = 0, callback_poison = 0, stale_use = 0;
    int layer_builds = 0, layer_remaps = 0, layer_attends = 0;
    bool contract_ok = true;
};

static void init_rank(Rank &r, int rank, const ChunkCfg &cfg) {
    const ops::SplitKvRequest req{cfg.p0, cfg.cnt, cfg.cr, true, false, false, true};
    const ops::SplitKvPlan plan = ops::split_kv_plan(req);
    if (!plan.use) { std::fprintf(stderr, "split plan rejected cnt=%u\n", cfg.cnt); std::exit(2); }
    const ops::SplitKv &L = plan.layout;
    r.m.rank = rank;
    r.m.low_gen.assign(L.split, 0); r.m.tail_gen.assign(L.overflow, 0);
    r.m.map.assign(kSoloKvWidth, -1); r.m.tail_map.assign(L.overflow, -1);
    r.row_pos.assign(cfg.cnt, 0); r.topk.assign(size_t(cfg.cnt) * kIndexTopK, 0);
    for (uint32_t i = 0; i < cfg.cnt; ++i) {
        r.row_pos[i] = cfg.p0 + i;
        for (uint32_t t = 0; t < kIndexTopK; ++t)
            r.topk[size_t(i) * kIndexTopK + t] = t < 256 ? t : L.dense + ((t - 256) % 400);
    }
    r.q.assign(size_t(cfg.cnt) * kHeadDim, 0x1234);
    r.packed.assign(size_t(cfg.cnt) * kWindowBytes, 0xa5);
    r.window.assign(size_t(L.win_span) * kWindowBytes, 0);
    r.tmp_raw.assign(size_t(L.overflow) * kHeadDim + 2 * size_t(L.overflow), 0);
    r.map.assign(kSoloKvWidth, -1);
    r.idx.assign(size_t(cfg.cnt) * (kWindow + kIndexTopK), 0x11111111);
    r.pages.assign(16, 0); r.table.assign(2 * kPageTableStride, 0);
    FakeEngine &e = r.e;
    e.cfg.rank = uint32_t(rank);
    e.window_tmp = r.window.data(); e.attn_kv = r.tmp_raw.data(); e.tmp_bf16 = r.tmp_raw.data();
    e.attn_idx = r.map.data(); e.attn_idx_batch = r.idx.data();
    e.q_buf = r.q.data(); e.row_pos_dev = r.row_pos.data(); e.topk_pos = r.topk.data();
    e.attn_packed = r.packed.data(); e.kv_pages = r.pages.data();
    e.page_table_dev = r.table.data();
    e.kv_page_slot_count = 8; e.local_heads = 1; e.idx_src = false;
    e.L.sink.ptr = r.tmp_raw.data();
    r.device_error = 0;
    r.eng.cfg.rank = uint32_t(rank);
    r.eng.device_error = &r.device_error;
    // peer_link[rank] = link id (0/1) leading to that rank
    r.eng.fabric.peer_link[0] = rank == 0 ? 0 : 0;
    r.eng.fabric.peer_link[1] = rank == 1 ? 0 : 1;
    r.eng.fabric.peer_link[2] = rank == 2 ? 0 : 1;
    if (rank == 0) { r.eng.fabric.peer_link[1] = 0; r.eng.fabric.peer_link[2] = 1; }
    if (rank == 1) { r.eng.fabric.peer_link[0] = 0; r.eng.fabric.peer_link[2] = 1; }
    if (rank == 2) { r.eng.fabric.peer_link[0] = 0; r.eng.fabric.peer_link[1] = 1; }
}

static Result run_case(const Case &c) {
    Rank ranks[3];
    for (int r = 0; r < 3; ++r) {
        init_rank(ranks[r], r, c.cfg);
        ranks[r].active = r != c.absent;
        ranks[r].status = ranks[r].active ? HM_ENGINE_OK : HM_ENGINE_UNKNOWN;
        ranks[r].m.fail_layer = c.fail_layer4 ? kLayers2[0] : kLayers2[1];
        ranks[r].m.fail_kind = (r == c.fail_rank) ? c.fail_kind : 0;
        ranks[r].m.fail_chunk = c.fail_chunk;
        ranks[r].m.delayed = c.queued_delayed;
        ranks[r].m.complete_offset = c.complete_offset;
        ranks[r].m.chunks = c.cfg.chunks;
    }
    Sim sim; sim.r = ranks; Sim *prev_sim = S; S = &sim;
    Result out;
    uint64_t tick = 0;
    bool all_contract = true;
    for (int li = 0; li < 2; ++li) {
        const int layer = kLayers2[li];
        Stage rep{};
        FenceRound F; F.tick = tick;
        sim.f = &F;
        sim.force_missing = 0; sim.partial_ack_rank = c.partial_ack ? 0b100u : 0;
        if (c.absent >= 0) sim.force_missing |= uint8_t(1u << c.absent);
        for (int r = 0; r < 3; ++r) {
            ranks[r].fence_waits = 0;
            if (!ranks[r].active) continue;
            ranks[r].m.build_calls = ranks[r].m.remap_calls = ranks[r].m.attend_calls = 0;
        }
        // order rank0 -> rank1 -> rank2 (deterministic)
        for (int r = 0; r < 3; ++r) {
            Rank &R = ranks[r];
            if (!R.active || R.status != HM_ENGINE_OK) continue;
            MockState &s = R.m; g = &s; sim.r = ranks;
            s.layer = layer; s.gen = uint32_t(layer - 3);
            s.layer_builds = s.layer_remaps = s.layer_attends = 0;
            s.v_build_calls = 0; s.v_last_failed = false; s.poisoned = false;
            s.queued_err = s.err_visible = s.stream_drained = false;
            s.poisoned_chunk = 0; s.chunk_i = 0;
            s.busy_until = tick + (s.fail_layer == layer && s.fail_kind != 0 ? s.complete_offset : 0);
            const uint32_t w_start = c.cfg.p0 - uint32_t(kWindow - 1);
            hm_context ctx{nullptr, &R.device_error};
            hm_engine_status_t st = c.use_v
                ? run_v(R.e, c.cfg.p0, c.cfg.cnt, c.cfg.cr, layer, 2u, ctx, 0, 0, 0, w_start)
                : run_c21(R.e, c.cfg.p0, c.cfg.cnt, c.cfg.cr, layer, 2u, ctx, 0, 0, 0, w_start);
            R.local_err_set = false;
            R.status = st;
            if (st != HM_ENGINE_OK && c.fence != Fence::None && c.join_on_error && !c.use_v) {
                R.local_err_set = true; // earlier error still joins fence with error word
            }
            if (st == HM_ENGINE_OK && c.queued_delayed && s.fail_layer == layer && s.fail_kind != 0) {
                // queued away from fence-wait: host hasn't drained yet
            }
            if (st != HM_ENGINE_OK && !(c.fence != Fence::None && c.join_on_error && !c.use_v)) {
                // return-early ranks skip boundary exchange
                sim.force_missing |= uint8_t(1u << r);
            }
            g = nullptr;
        }
        // boundary before publish (wo_a/wo_b/allreduce); fence once per rank
        for (int r = 0; r < 3; ++r) {
            Rank &R = ranks[r];
            if (!R.active) continue;
            if (c.fence == Fence::None) continue;
            if (R.status != HM_ENGINE_OK && !R.local_err_set) continue;
            g = &R.m; sim.r = ranks;
            const int before_waits = R.fence_waits;
            hm_engine_status_t st = fence_call(R.eng, R.status, c.fence);
            R.fence_waits = before_waits + (c.fence == Fence::WaitExchange ? R.fence_waits - before_waits : 0);
            g = nullptr;
            if (st != HM_ENGINE_OK) R.status = st;
        }
        // publish: wo_b (queued after fence) -> finish sync_producer -> allreduce; poison if stale
        uint8_t pposts = 0, ppoison = 0;
        for (int r = 0; r < 3; ++r) {
            Rank &R = ranks[r];
            if (!R.active || R.status != HM_ENGINE_OK) continue;
            MockState &s = R.m;
            if (c.post_wo_b_error && s.fail_layer == layer && r == c.fail_rank) {
                s.queued_err = true; s.stream_drained = false;
                s.busy_until = F.tick + c.complete_offset;
            }
            // finish sync_producer drains stream (does NOT read device_error word)
            F.tick = std::max(F.tick, s.busy_until);
            s.stream_drained = true;
            if (s.queued_err) { s.err_visible = true; R.device_error = 1; }
            pposts |= uint8_t(1u << r);
            if (s.poisoned || R.device_error) ppoison |= uint8_t(1u << r);
        }
        uint8_t pack = 0, pmiss = 0, pdone = 0, ptimeout = 0;
        pmiss = uint8_t(0b111u & ~pposts);
        uint8_t need = uint8_t(0b111u & ~(c.absent >= 0 ? (1u << c.absent) : 0u));
        if (!c.ack_fault && (pposts & need) == need && pmiss == 0) pack = 0b111u;
        pdone = uint8_t(0b111u ^ pack);
        for (int r = 0; r < 3; ++r) {
            Rank &R = ranks[r];
            if (!R.active) continue;
            if (R.status != HM_ENGINE_OK) continue;
            if (pposts & (1u << r)) {
                if (pack & (1u << r)) {
                    ++R.stages_acked;
                    if (ppoison) { R.accum_poison = true; R.pub_poison_mask |= ppoison; }
                } else {
                    R.status = HM_ENGINE_E_RDMA; ++R.timeouts;
                    ptimeout |= uint8_t(1u << r);
                }
            }
        }
        tick = F.tick;
        rep.fpost = F.posted; rep.fack = F.ack; rep.fmiss = uint8_t(0b111u & ~F.posted);
        rep.fdone = uint8_t(0b111u ^ F.ack); rep.ftimeout = F.timeout;
        for (int r = 0; r < 3; ++r) rep.fwords[r] = F.words[r];
        rep.complete_before = F.complete_before; rep.complete_during = F.complete_during;
        rep.partial_ack = (sim.partial_ack_rank != 0);
        rep.xbytes = F.bytes_egress + F.bytes_ingress;
        rep.ppost = pposts; rep.pack = pack; rep.pmiss = pmiss; rep.pdone = pdone;
        rep.ptimeout = ptimeout; rep.pub_poison = ppoison != 0;
        rep.tick = F.tick;
        int fw = 0; for (int r = 0; r < 3; ++r) fw += ranks[r].fence_waits;
        rep.fwaits = fw;
        if (li == 0) out.l4 = rep; else out.l5 = rep;
        out.layer_builds = ranks[0].m.layer_builds;
        out.layer_remaps = ranks[0].m.layer_remaps;
        out.layer_attends = ranks[0].m.layer_attends;
        g = nullptr;
    }
    for (int r = 0; r < 3; ++r) {
        Rank &R = ranks[r];
        // forward_execute end: rank-local check_device_error before sink
        if (R.active && R.status == HM_ENGINE_OK && R.device_error) R.status = HM_ENGINE_E_HIP;
        if (peer::sink_gate(r, R.status == HM_ENGINE_OK, R.status)) {
            R.callback = true; R.callback_poison = R.accum_poison;
        }
        out.host[r] = R.status;
        out.stale_rows[r] = R.m.stale_rows; out.stale_cols[r] = R.m.stale_cols;
        out.stages_acked[r] = R.stages_acked; out.timeouts[r] = R.timeouts;
        out.fwaits[r] = R.fence_waits;
        if (!R.m.contract_ok) all_contract = false;
        if (R.callback) { out.callback = 1; out.callback_poison = int(R.callback_poison); }
    }
    out.contract_ok = all_contract;
    out.stale_use = out.callback && out.callback_poison;
    S = prev_sim;
    return out;
}

static const char *st_name(int s) {
    switch (s) {
        case HM_ENGINE_OK: return "OK";
        case HM_ENGINE_E_HIP: return "E_HIP";
        case HM_ENGINE_E_RDMA: return "E_RDMA";
        case HM_ENGINE_UNKNOWN: return "UNKNOWN";
        default: return "ERR";
    }
}
static int g_checks = 0, g_fails = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { ++g_fails; \
    std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

static Result emit(const Case &c) {
    Result r = run_case(c);
    const Stage &L = r.l5, &L4 = r.l4;
    // ticks are logical model nanoseconds/tick units; report fences/waits/bytes
    std::printf("case arm=%-8s name=%-24s host=%s/%s/%s stale=%d/%d/%d (%d/%d/%d) "
        "Fpost=%u Fack=%u Fmiss=%u Ftout=%u Fw=%u/%u/%u words=%u,%u,%u xbytes=%llu "
        "Ppost=%u Pack=%u Pmiss=%u Ptout=%u PubPois=%d waits=%d cb=%d cbPois=%d use=%d "
        "L4F=%u/%u/%u L4P=%u/%u/%u acked=%d/%d/%d calls=%d+%d+%d\n",
        c.arm, c.name, st_name(r.host[0]), st_name(r.host[1]), st_name(r.host[2]),
        r.stale_rows[0], r.stale_rows[1], r.stale_rows[2],
        r.stale_cols[0], r.stale_cols[1], r.stale_cols[2],
        L.fpost, L.fack, L.fmiss, L.ftimeout, L.fwaits, L.fwaits, L.fwaits,
        L.fwords[0], L.fwords[1], L.fwords[2], (unsigned long long)L.xbytes,
        L.ppost, L.pack, L.pmiss, L.ptimeout, int(L.pub_poison), L.fwaits,
        r.callback, r.callback_poison, r.stale_use,
        L4.fpost, L4.fack, L4.ftimeout, L4.ppost, L4.pack, L4.ptimeout,
        r.stages_acked[0], r.stages_acked[1], r.stages_acked[2],
        r.layer_builds, r.layer_remaps, r.layer_attends);
    CHECK(r.contract_ok);
    return r;
}

static void bench_boundary() {
    using C = std::chrono::steady_clock;
    // host-side cost of extracted helper body on stub: since mock exchange needs round,
    // time wait+word pack+peer fold only (no fabricated device time).
    Engine e{}; e.cfg.rank = 0;
    e.fabric.peer_link[0]=0; e.fabric.peer_link[1]=0; e.fabric.peer_link[2]=1;
    uint32_t de = 0; e.device_error = &de;
    MockState m{}; m.stream_drained = true; g = &m;
    Rank R{}; Rank ranks[3]; ranks[0] = R; Sim sim; sim.r = ranks; S = &sim;
    FenceRound F; sim.f = &F;
    const int reps = 200000;
    auto t0 = C::now();
    volatile uint64_t sink = 0;
    for (int i = 0; i < reps; ++i) {
        F = FenceRound{}; F.tick = uint64_t(i);
        auto st = split_peer_status(e, HM_ENGINE_OK);
        sink += st;
    }
    auto t1 = C::now();
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
    std::printf("bench stub fence_ns=%.1f reps=%d sink=%llu\n", ns, reps, (unsigned long long)sink);
    g = nullptr; S = nullptr;
}

int main(int argc, char **argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) { bench_boundary(); return 0; }
    // sanity plan
    const ops::SplitKvPlan plan = split_kv_plan({327416, 640, 2, true, false, false, true});
    CHECK(plan.use && plan.layout.win_span == 767 && plan.layout.split == kSoloKvWidth);
    CHECK(plan.layout.slots == 164795 && plan.layout.overflow == 795);
    const ops::SplitKvPlan tail = split_kv_plan({327416, 544, 2, true, false, false, true});
    CHECK(!tail.use); // below 801-row gate
    const ops::SplitKvPlan tail864 = split_kv_plan({327416, 864, 2, true, false, false, true});
    CHECK(tail864.use);

    // ---- original controls (V + C21 no-fence) ----
    Result clean = emit(mk("c21", "all_success"));
    CHECK(clean.host[0] == 0 && clean.host[1] == 0 && clean.host[2] == 0);
    CHECK(clean.l5.ppost == 7 && clean.l5.pack == 7 && clean.callback == 1 && clean.callback_poison == 0);
    CHECK(clean.layer_builds == 1 && clean.layer_remaps == 10 && clean.layer_attends == 10);

    Result imm = emit(mk("c21", "imm_build_rank2_L5", false, Fence::None, false, 0, 1, 0));
    CHECK(imm.host[0] == HM_ENGINE_E_RDMA && imm.host[1] == HM_ENGINE_E_RDMA && imm.host[2] == HM_ENGINE_E_HIP);
    CHECK(imm.stale_rows[2] == 0 && imm.l5.ppost == 3 && imm.l5.pack == 0 && imm.callback == 0);

    Result remapimm = emit(mk("c21", "imm_remap2_rank2_L5", false, Fence::None, false, 0, 2, 2));
    CHECK(remapimm.host[2] == HM_ENGINE_E_HIP && remapimm.l5.ppost == 3 && remapimm.stale_rows[2] == 0);

    Result del = emit(mk("c21", "delayed_build_rank2", false, Fence::None, true, 5, 1, 0));
    CHECK(del.host[0] == 0 && del.host[1] == 0 && del.host[2] == HM_ENGINE_E_HIP);
    CHECK(del.stale_rows[2] == 640 && del.stale_cols[2] == 640 * 640);
    CHECK(del.l5.pack == 7 && del.callback == 1 && del.callback_poison == 1 && del.stale_use == 1);

    Result abs0 = ([&]{ Case c=mk("c21", "absent_rank2"); c.absent=2; return emit(c); }());
    CHECK(abs0.host[0] == HM_ENGINE_E_RDMA && abs0.host[2] == HM_ENGINE_UNKNOWN && abs0.callback == 0);

    Result vclean = emit(mk("V", "all_success", true));
    CHECK(vclean.layer_builds == 10 && vclean.layer_remaps == 0 && vclean.callback == 1 && !vclean.callback_poison);
    Result vimm = emit(mk("V", "imm_build_rank2", true, Fence::None, false, 0, 1, 0));
    CHECK(vimm.stale_rows[2] == 64 && vimm.callback == 1 && vimm.callback_poison == 1);
    Result vdel = emit(mk("V", "delayed_build_rank2", true, Fence::None, true, 5, 1, 0));
    CHECK(vdel.stale_rows[2] == 64 && vdel.callback == 1 && vdel.stale_use == 1);

    // ---- candidate: wait-before-exchange ----
    Result cand_ok = emit(mk("fix", "all_success", false, Fence::WaitExchange));
    CHECK(cand_ok.host[0] == 0 && cand_ok.host[2] == 0 && cand_ok.callback == 1 && !cand_ok.callback_poison);
    CHECK(cand_ok.l5.fack == 7 && cand_ok.l5.fwords[0] == 0 && cand_ok.l5.fwords[2] == 0);
    CHECK(cand_ok.l5.xbytes == 48 && cand_ok.l5.fwaits == 3 && cand_ok.l5.pack == 7);
    CHECK(cand_ok.layer_remaps == 10 && cand_ok.layer_attends == 10);

    // queued completion before exchange (t=0): wait drains, word carries E_HIP
    Result c_before = emit(mk("fix", "delayed_t0_before", false, Fence::WaitExchange, true, 0, 1, 0));
    CHECK(c_before.host[0] == HM_ENGINE_E_HIP && c_before.host[1] == HM_ENGINE_E_HIP &&
          c_before.host[2] == HM_ENGINE_E_HIP);
    CHECK(c_before.l5.fack == 7 && c_before.l5.fwords[2] == uint32_t(HM_ENGINE_E_HIP));
    CHECK(c_before.l5.ppost == 0 && c_before.l5.pack == 0 && c_before.callback == 0);
    CHECK(c_before.stale_rows[2] == 640 && c_before.stale_use == 0);

    // queued completion lands at t=+5: wait blocks, exchange occurs after completion
    Result c_after = emit(mk("fix", "delayed_t5_after_wait", false, Fence::WaitExchange, true, 5, 1, 0));
    CHECK(c_after.host[0] == HM_ENGINE_E_HIP && c_after.host[2] == HM_ENGINE_E_HIP);
    CHECK(c_after.l5.fack == 7 && c_after.l5.fwords[2] == uint32_t(HM_ENGINE_E_HIP));
    CHECK(c_after.l5.ppost == 0 && c_after.callback == 0 && c_after.stale_use == 0);

    // delayed remap#2 queued: only chunk2 stale (64 rows), caught before publish
    Result c_remap = emit(mk("fix", "delayed_remap2_t5", false, Fence::WaitExchange, true, 5, 2, 2));
    CHECK(c_remap.host[0] == HM_ENGINE_E_HIP && c_remap.stale_rows[2] == 64);
    CHECK(c_remap.l5.fack == 7 && c_remap.l5.ppost == 0 && c_remap.callback == 0);

    // earlier immediate errors: rank2 joins with E_HIP word => fast all-E_HIP, no timeout
    Result c_eimm = emit(mk("fix", "earlier_build", false, Fence::WaitExchange, false, 0, 1, 0));
    CHECK(c_eimm.host[0] == HM_ENGINE_E_HIP && c_eimm.host[1] == HM_ENGINE_E_HIP &&
          c_eimm.host[2] == HM_ENGINE_E_HIP);
    CHECK(c_eimm.l5.fpost == 7 && c_eimm.l5.fack == 7 && c_eimm.l5.ftimeout == 0);
    CHECK(c_eimm.stale_rows[2] == 0 && c_eimm.l5.ppost == 0 && c_eimm.callback == 0);
    Result c_eremap = emit(mk("fix", "earlier_remap2", false, Fence::WaitExchange, false, 0, 2, 2));
    CHECK(c_eremap.host[0] == HM_ENGINE_E_HIP && c_eremap.host[2] == HM_ENGINE_E_HIP);
    CHECK(c_eremap.l5.fack == 7 && c_eremap.l5.ftimeout == 0 && c_eremap.l5.ppost == 0);
    // return-early on error (join_on_error=false): peers bounded timeout, no hang
    Result c_eret = ([&]{ Case c=mk("fix", "earlier_return_early", false, Fence::WaitExchange, false, 0, 1, 0); c.join_on_error=false; return emit(c); }());
    CHECK(c_eret.host[0] == HM_ENGINE_E_RDMA && c_eret.host[2] == HM_ENGINE_E_HIP);
    CHECK(c_eret.l5.fpost == 3 && c_eret.l5.fmiss == 4 && c_eret.l5.ftimeout == 3 && c_eret.l5.ppost == 0);

    // missing worker: bounded exchange timeout, no publish/callback
    Result c_abs = ([&]{ Case c=mk("fix", "absent_rank2", false, Fence::WaitExchange); c.absent=2; return emit(c); }());
    CHECK(c_abs.host[0] == HM_ENGINE_E_RDMA && c_abs.host[1] == HM_ENGINE_E_RDMA &&
          c_abs.host[2] == HM_ENGINE_UNKNOWN);
    CHECK(c_abs.l4.fpost == 3 && c_abs.l4.fack == 0 && c_abs.l4.fmiss == 4 && c_abs.l4.ftimeout == 3);
    CHECK(c_abs.l4.xbytes == 0 && c_abs.l4.ptimeout == 0 && c_abs.callback == 0 && c_abs.stale_use == 0);

    // partial ack: all 3 post words but one mailbox ack is half-visible -> bounded timeout
    {
        Case pc{}; pc.arm="fix"; pc.name="partial_ack_rank2"; pc.fence=Fence::WaitExchange;
        pc.partial_ack=true;
        Result c_part = emit(pc);
        CHECK(c_part.host[0] == HM_ENGINE_E_RDMA && c_part.host[2] == HM_ENGINE_E_RDMA);
        CHECK(c_part.l4.fpost == 7 && c_part.l4.fack == 0 && c_part.l4.fmiss == 0 &&
              c_part.l4.ftimeout == 7);
        CHECK(c_part.l4.xbytes == 0 && c_part.callback == 0 && c_part.stale_use == 0);
    }

    // publish ack-withheld control (all fence OK, allreduce missing ack)
    Result c_ackf = ([&]{ Case c=mk("fix", "publish_ack_withheld", false, Fence::WaitExchange); c.ack_fault=true; return emit(c); }());
    CHECK(c_ackf.host[0] == HM_ENGINE_E_RDMA && c_ackf.host[2] == HM_ENGINE_E_RDMA);
    CHECK(c_ackf.l4.fack == 7 && c_ackf.l4.ppost == 7 && c_ackf.l4.pack == 0 &&
          c_ackf.l4.pmiss == 0 && c_ackf.l4.ptimeout == 7 && c_ackf.callback == 0);

    // final / tail chunk cnt=864 (14 chunks: 13x64 + 32), delayed error on chunk 14
    Case fc = mk("fix", "final_chunk_t5_rank2", false, Fence::WaitExchange, true, 5, 3, 14);
    fc.cfg = {327416, 864, 2, 14};
    Result c_final = emit(fc);
    CHECK(c_final.host[0] == HM_ENGINE_E_HIP && c_final.host[2] == HM_ENGINE_E_HIP);
    CHECK(c_final.stale_rows[2] == 32 && c_final.stale_cols[2] == 32 * 640);
    CHECK(c_final.l5.fack == 7 && c_final.l5.fwords[2] == uint32_t(HM_ENGINE_E_HIP));
    CHECK(c_final.l5.ppost == 0 && c_final.callback == 0 && c_final.stale_use == 0);
    Case fco = fc; fco.arm = "c21"; fco.fence = Fence::None; fco.name = "final_chunk_nofence";
    Result c_final0 = emit(fco);
    CHECK(c_final0.l5.pack == 7 && c_final0.callback == 1 && c_final0.callback_poison == 1);

    // ordering rivals on queued completion t=5:
    Result r_exonly = emit(mk("rival", "exchange_only_t5", false, Fence::ExchangeOnly, true, 5, 1, 0));
    CHECK(r_exonly.l5.fack == 7 && r_exonly.l5.fwords[2] == 0); // status snapshot missed queued err
    CHECK(r_exonly.l5.ppost == 7 && r_exonly.l5.pack == 7 && r_exonly.callback == 1 &&
          r_exonly.callback_poison == 1 && r_exonly.stale_use == 1);
    Result r_exwait = emit(mk("rival", "exchange_then_wait_t5", false, Fence::ExchangeWait, true, 5, 1, 0));
    CHECK(r_exwait.l5.fack == 7 && r_exwait.host[2] == HM_ENGINE_E_HIP &&
          r_exwait.host[0] == HM_ENGINE_E_RDMA && r_exwait.l5.ppost == 3 &&
          r_exwait.l5.pack == 0 && r_exwait.callback == 0);

    // completion during exchange (t=1, exchange latency 2): snapshot-only misses, wait-first catches
    Result r_during = emit(mk("rival", "exchange_only_during", false, Fence::ExchangeOnly, true, 1, 1, 0));
    CHECK(r_during.l5.complete_during && r_during.l5.pack == 7 && r_during.callback_poison == 1);
    Result c_during = emit(mk("fix", "delayed_t1_wait_first", false, Fence::WaitExchange, true, 1, 1, 0));
    CHECK(c_during.host[0] == HM_ENGINE_E_HIP && c_during.l5.pack == 0 && c_during.callback == 0);

    // uncovered post-boundary wo_b queued error (after fence): boundary sees 0, publish poison,
    // rank2 turns E_HIP only at end-of-step; rank0 cb poisoned. Quantifies residual window.
    Result c_post = ([&]{ Case c=mk("fix", "post_wo_b_t5_uncovered", false, Fence::WaitExchange); c.post_wo_b_error=true; c.complete_offset=5; return emit(c); }());
    CHECK(c_post.l5.fack == 7 && c_post.l5.fwords[2] == 0 && c_post.l5.ppost == 7 &&
          c_post.l5.pack == 7 && c_post.host[2] == HM_ENGINE_E_HIP && c_post.host[0] == 0 &&
          c_post.callback == 1 && c_post.callback_poison == 1);
    // delayed layer4 build error caught at layer4 fence; layer5 never runs
    Result c_l4 = ([&]{ Case c=mk("fix", "delayed_build_L4_t5", false, Fence::WaitExchange, true, 5, 1, 0); c.fail_layer4=true; return emit(c); }());
    CHECK(c_l4.host[0] == HM_ENGINE_E_HIP && c_l4.l5.fack == 0 && c_l4.l4.fack == 7 &&
          c_l4.callback == 0 && c_l4.stale_rows[2] == 640 && c_l4.stale_cols[2] > 0);

    // quantify fence/post-boundary coverage on layer5: split launches = 1+10+10=21 kernels,
    // fence drains all 21 + exchange; wo_a(1)+wo_b(1)+HC/allreduce remain after fence.
    std::printf("COST split_layer_kernels=21(fence drains all) post_fence=wo_a+wo_b+allreduce "
                "fence_wait_per_rank_per_layer=1 exchange=4B*2links eg=8 in=8 seq=1 "
                "allreduce_wire_c640=%u ratio_ppm=%.3f %s\n",
                640u * 7168u * 2u,
                1e6 * 16.0 / (640.0 * 7168.0 * 2.0),
                "logical_timeout_ns=1e9");

    std::printf("EDGE C21_delayed_stale=640x640=409600 ack=PACK7 cb_poison=1; "
                "FIX_wait_then_exchange host=E_HIP/E_HIP/E_HIP Fack=7 words=0,0,2 Ppost=0 cb=0 "
                "stale=640x640 (read before fence, not published)\n");
    std::printf("RESULT checks=%d fails=%d %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
