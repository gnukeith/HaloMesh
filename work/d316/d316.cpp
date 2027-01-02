// D316 3-rank split-prefill propagation harness. Compiles extracted C21 wrapper
// + caller and V batch caller against CPU mocks; no HIP/transport linked.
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

using namespace hmrt;
using peer::run_c21;
using peer::run_v;
using namespace hmrt::ops;

enum class Mode { Ok, Immediate, Delayed, RemapImmediate };
struct MockState {
    int rank = 0, layer = 0;
    uint32_t gen = 0;
    Mode mode = Mode::Ok;
    int fail_layer = -1;
    bool device_error = false, fast = false, contract_ok = true;
    int build_calls = 0, remap_calls = 0, attend_calls = 0, v_build_calls = 0;
    int layer_builds = 0, layer_remaps = 0, layer_attends = 0;
    int stale_cols = 0, stale_rows = 0, fresh_rows = 0, cols = 0;
    int remap_elems = 0, attend_elems = 0;
    uint32_t remap_rows = 0, attend_rows = 0;
    bool v_last_failed = false, layer_failed = false, poisoned = false;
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
    if (s.layer == s.fail_layer && s.mode != Mode::Ok) {
        s.layer_failed = true;
        if (s.mode == Mode::Immediate) return HM_ENGINE_E_HIP;
        s.device_error = true;
        return HM_ENGINE_OK;  // launch accepted; execution error is async and rows stay old
    }
    SplitKv L{};
    L.win_span = win_span; L.dense = dense; L.overflow = overflow;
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
    if (s.layer == s.fail_layer && s.mode == Mode::RemapImmediate && s.layer_remaps == 2)
        return HM_ENGINE_E_HIP;
    if (!batch.rows || !batch.stride) { s.contract_ok = false; return HM_ENGINE_E_INVALID; }
    if (!s.fast) {
        for (uint32_t bi = 0; bi < batch.rows; ++bi)
            for (uint32_t c = 0; c < batch.stride; ++c) {
                int32_t ix = split_kv_index(positions[bi], c, w_start, win_span, cr, dense,
                        picks ? picks + size_t(bi) * kIndexTopK : nullptr, unpacked, overflow_map);
                out[size_t(bi) * batch.stride + c] = ix < 0 ? -1 : ix;
            }
    }
    s.remap_rows += batch.rows; s.remap_elems += int(batch.rows * batch.stride);
    return HM_ENGINE_OK;
}
hm_engine_status_t attention_kv_build_batch(const uint8_t *, LongKvBatch batch,
        const uint8_t *, const uint32_t *, uint32_t, uint32_t, const int32_t *, uint16_t *,
        int32_t *, bool, bool, bool) {
    MockState &s = *g;
    ++s.build_calls; ++s.layer_builds; ++s.v_build_calls;
    s.v_last_failed = false;
    if (s.layer == s.fail_layer && s.mode != Mode::Ok && s.v_build_calls == 1) {
        s.v_last_failed = true; s.layer_failed = true;
        if (s.mode == Mode::Delayed) s.device_error = true;
        // V wrapper returns void: launch status is dropped even on Immediate.
        return HM_ENGINE_E_HIP;
    }
    s.gen += 0; (void)batch;
    return HM_ENGINE_OK;
}
}
namespace hm {
hm_status_t hm_sparse_mla_split(hm_context, hm_attention p, attention_split side) {
    MockState &s = *g;
    if (p.n == 0 || p.m == 0 || p.width == 0 || !side.kv_hi || !side.kv_split) {
        s.contract_ok = false; return HM_HIP_ERROR;
    }
    uint32_t base_row = s.attend_rows;
    const uint32_t L = s.map.size(); (void)L;
    const uint32_t flex = uint32_t(s.low_gen.size() + s.tail_gen.size());
    SplitKv lay{}; lay.win_span = 0; lay.dense = 0; lay.overflow = uint32_t(s.tail_gen.size());
    lay.split = uint32_t(s.low_gen.size()); lay.slots = flex;
    if (p.n != lay.slots || side.kv_split != lay.split) { s.contract_ok = false; return HM_HIP_ERROR; }
    if (!s.fast) {
        uint32_t row0 = p.positions[0];
        for (uint32_t bi = 0; bi < p.m; ++bi) {
            if (p.positions[bi] != row0 + bi) s.contract_ok = false;
            bool stale_row = false;
            for (uint32_t c = 0; c < p.width; ++c) {
                int k = p.indices[size_t(bi) * p.width + c];
                if (k < -1 || k >= int(p.n)) { s.contract_ok = false; continue; }
                if (k < 0) continue;
                uint32_t slot = uint32_t(k);
                uint32_t gv = slot < lay.split ? s.low_gen[slot] : s.tail_gen[slot - lay.split];
                ++s.cols;
                if (gv != s.gen) { ++s.stale_cols; stale_row = true; }
            }
            if (stale_row) { ++s.stale_rows; s.poisoned = true; } else ++s.fresh_rows;
        }
    }
    s.attend_rows += p.m; s.attend_elems += int(p.m * p.width); ++s.attend_calls; ++s.layer_attends;
    (void)base_row;
    return HM_OK;
}
hm_status_t hm_sparse_mla(hm_context, hm_attention p) {
    MockState &s = *g;
    ++s.attend_calls; ++s.layer_attends;
    if (!s.fast) {
        int cols = int(p.m * p.width);
        s.cols += cols;
        if (s.v_last_failed) {
            s.stale_cols += cols; s.stale_rows += int(p.m); s.poisoned = true;
        } else s.fresh_rows += int(p.m);
    }
    if (p.m == 0 || p.width == 0 || p.n == 0) s.contract_ok = false;
    return HM_OK;
}
}

static constexpr uint32_t kP0 = 327416, kCnt = 640, kCr = 2;
static constexpr int kLayers2[2] = {4, 5};

struct Rank {
    MockState m;
    FakeEngine e;
    std::vector<uint32_t> row_pos;
    std::vector<uint32_t> topk;
    std::vector<uint16_t> q;
    std::vector<uint8_t> packed, window;
    std::vector<uint16_t> tmp_raw;
    std::vector<int32_t> map;
    std::vector<int32_t> idx;
    std::vector<uint8_t> pages;
    std::vector<uint32_t> table;
    int status = HM_ENGINE_UNKNOWN;
    bool active = true, callback = false, callback_poison = false, accum_poison = false;
    int stages_acked = 0, timeouts = 0;
};

static void init_rank(Rank &r, int rank) {
    const ops::SplitKvRequest req{kP0, kCnt, kCr, true, false, false, true};
    const ops::SplitKvPlan plan = ops::split_kv_plan(req);
    if (!plan.use) { std::fprintf(stderr, "split plan rejected\n"); std::exit(2); }
    const ops::SplitKv &L = plan.layout;
    r.m.rank = rank;
    r.m.low_gen.assign(L.split, 0); r.m.tail_gen.assign(L.overflow, 0);
    r.m.map.assign(kSoloKvWidth, -1); r.m.tail_map.assign(L.overflow, -1);
    r.row_pos.assign(kCnt, 0); r.topk.assign(size_t(kCnt) * kIndexTopK, 0);
    for (uint32_t i = 0; i < kCnt; ++i) {
        r.row_pos[i] = kP0 + i;
        for (uint32_t t = 0; t < kIndexTopK; ++t)
            r.topk[size_t(i) * kIndexTopK + t] = t < 256 ? t : L.dense + ((t - 256) % 400);
    }
    r.q.assign(size_t(kCnt) * kHeadDim, 0x1234);
    r.packed.assign(size_t(kCnt) * kWindowBytes, 0xa5);
    r.window.assign(size_t(L.win_span) * kWindowBytes, 0);
    r.tmp_raw.assign(size_t(L.overflow) * kHeadDim + 2 * size_t(L.overflow), 0);
    r.map.assign(kSoloKvWidth, -1);
    r.idx.assign(size_t(kCnt) * (kWindow + kIndexTopK), 0x11111111);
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
}
struct StageReport {
    uint8_t posted = 0, ack = 0, missing_post = 0, missing_done = 0, timeout = 0;
    bool result_poison = false, any_stale = false;
    int layer_builds = 0, layer_remaps = 0, layer_attends = 0;
};

struct Board {
    uint8_t posts = 0, poison = 0; bool ack_fault = false;
    void post(int rank, bool p) { posts |= uint8_t(1u << rank); if (p) poison |= uint8_t(1u << rank); }
    struct Res { uint8_t ack = 0, missing_post = 0, missing_done = 0, timeout = 0;
                 bool ok[3]{}; bool poison = false; };
    Res resolve() const {
        Res z; z.missing_post = uint8_t(7u ^ posts); z.poison = poison != 0;
        z.ack = (!ack_fault && posts == 7u) ? 7u : 0u;
        z.missing_done = uint8_t(7u ^ z.ack);
        for (int r = 0; r < 3; ++r) {
            if (!(posts & (1u << r))) continue;
            if (z.ack & (1u << r)) z.ok[r] = true;
            else z.timeout |= uint8_t(1u << r);
        }
        return z;
    }
};

static StageReport run_stage(Rank (&ranks)[3], bool use_v, int layer, bool ack_fault) {
    StageReport rep; Board b; b.ack_fault = ack_fault;
    for (int r = 0; r < 3; ++r) {
        Rank &R = ranks[r];
        if (!R.active || R.status != HM_ENGINE_OK) continue;
        MockState &s = R.m; g = &s;
        s.layer = layer; s.gen = uint32_t(layer - 3);
        s.layer_builds = s.layer_remaps = s.layer_attends = 0;
        s.v_build_calls = 0; s.v_last_failed = false; s.poisoned = false;
        const uint32_t w_start = kP0 - uint32_t(kWindow - 1);
        hm_context c{nullptr, nullptr};
        hm_engine_status_t st = use_v
            ? run_v(R.e, kP0, kCnt, kCr, layer, 2u, c, 0, 0, 0, w_start)
            : run_c21(R.e, kP0, kCnt, kCr, layer, 2u, c, 0, 0, 0, w_start);
        g = nullptr;
        rep.any_stale |= s.stale_cols > 0;
        if (st != HM_ENGINE_OK) {
            R.status = st;
            continue;  // fail-stop before TP allreduce post
        }
        b.post(r, s.poisoned);
    }
    Board::Res res = b.resolve();
    rep.posted = b.posts; rep.ack = res.ack; rep.missing_post = res.missing_post;
    rep.missing_done = res.missing_done; rep.timeout = res.timeout; rep.result_poison = res.poison;
    for (int r = 0; r < 3; ++r) {
        Rank &R = ranks[r];
        if (!R.active || R.status == HM_ENGINE_UNKNOWN) continue;
        if (R.status != HM_ENGINE_OK) continue;
        if (b.posts & (1u << r)) {
            if (res.ok[r]) {
                ++R.stages_acked; R.accum_poison |= res.poison;
            } else {
                R.status = HM_ENGINE_E_RDMA; ++R.timeouts;
            }
        }
    }
    rep.layer_builds = ranks[0].m.layer_builds;
    rep.layer_remaps = ranks[0].m.layer_remaps;
    rep.layer_attends = ranks[0].m.layer_attends;
    return rep;
}

struct Case {
    const char *arm, *name;
    bool use_v, ack_fault;
    Mode mode; int absent; bool fail_second;
};
struct Result {
    int host[3]{}; int stale_rows[3]{}; int stale_cols[3]{};
    int stages_acked[3]{}, timeouts[3]{};
    uint8_t ack1 = 0, ack2 = 0, post2 = 0, miss_post2 = 0, miss_done2 = 0, timeout2 = 0;
    uint8_t post1 = 0, miss_post1 = 0, miss_done1 = 0, timeout1 = 0;
    int callback = 0, callback_poison = 0, stale_use = 0;
    int layer_builds = 0, layer_remaps = 0, layer_attends = 0;
    bool contract_ok = true;
};
static Result run_case(const Case &c) {
    Rank ranks[3];
    for (int r = 0; r < 3; ++r) {
        init_rank(ranks[r], r);
        ranks[r].m.mode = (r == 2) ? c.mode : Mode::Ok;
        ranks[r].m.fail_layer = c.fail_second ? kLayers2[1] : kLayers2[0];
        ranks[r].active = r != c.absent;
        ranks[r].status = ranks[r].active ? HM_ENGINE_OK : HM_ENGINE_UNKNOWN;
    }
    Result out;
    for (int li = 0; li < 2; ++li) {
        StageReport sr = run_stage(ranks, c.use_v, kLayers2[li], c.ack_fault);
        if (li == 0) { out.ack1 = sr.ack; out.post1 = sr.posted; out.miss_post1 = sr.missing_post;
            out.miss_done1 = sr.missing_done; out.timeout1 = sr.timeout; }
        else {
            out.ack2 = sr.ack; out.post2 = sr.posted; out.miss_post2 = sr.missing_post;
            out.miss_done2 = sr.missing_done; out.timeout2 = sr.timeout;
            out.layer_builds = sr.layer_builds; out.layer_remaps = sr.layer_remaps;
            out.layer_attends = sr.layer_attends;
        }
    }
    for (int r = 0; r < 3; ++r) {
        Rank &R = ranks[r];
        // forward_execute tail: check_device_error(e) is rank-local after all layers.
        if (R.active && R.status == HM_ENGINE_OK && R.m.device_error) R.status = HM_ENGINE_E_HIP;
        if (peer::sink_gate(r, R.status == HM_ENGINE_OK, R.status)) {
            R.callback = true;
            R.callback_poison = R.accum_poison;
        }
        out.host[r] = R.status;
        out.stale_rows[r] = R.m.stale_rows; out.stale_cols[r] = R.m.stale_cols;
        out.stages_acked[r] = R.stages_acked; out.timeouts[r] = R.timeouts;
        if (!R.m.contract_ok) out.contract_ok = false;
        if (R.callback) { out.callback = 1; out.callback_poison = int(R.callback_poison); }
    }
    out.stale_use = out.callback && out.callback_poison;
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

static Result emit_and_assert(const Case &c) {
    Result r = run_case(c);
    std::printf("case arm=%-3s name=%-22s host=%s/%s/%s stale_rows=%d/%d/%d stale_cols=%d/%d/%d "
                "post1=%u post2=%u ack1=%u ack2=%u miss_post1=%u miss_done1=%u timeout1=%u "
                "miss_post2=%u miss_done2=%u timeout2=%u "
                "cb=%d cb_poison=%d stale_use=%d acked=%d/%d/%d tout=%d/%d/%d calls=%d+%d+%d\n",
                c.arm, c.name, st_name(r.host[0]), st_name(r.host[1]), st_name(r.host[2]),
                r.stale_rows[0], r.stale_rows[1], r.stale_rows[2],
                r.stale_cols[0], r.stale_cols[1], r.stale_cols[2],
                r.post1, r.post2, r.ack1, r.ack2, r.miss_post1, r.miss_done1, r.timeout1,
                r.miss_post2, r.miss_done2, r.timeout2,
                r.callback, r.callback_poison, r.stale_use,
                r.stages_acked[0], r.stages_acked[1], r.stages_acked[2],
                r.timeouts[0], r.timeouts[1], r.timeouts[2],
                r.layer_builds, r.layer_remaps, r.layer_attends);
    CHECK(r.contract_ok);
    return r;
}

static int g_c21_expect_exit = 0;
static void bench() {
    using C = std::chrono::steady_clock;
    for (int arm = 0; arm < 2; ++arm) {
        {
            const bool fast = true;
            Rank r; init_rank(r, 0);
            r.m.mode = Mode::Ok; r.m.fail_layer = -1; r.m.fast = fast;
            const int reps = 4000;
            const uint32_t w_start = kP0 - uint32_t(kWindow - 1);
            auto t0 = C::now();
            for (int i = 0; i < reps; ++i) {
                r.m.layer = kLayers2[i & 1]; r.m.gen = uint32_t(1 + (i & 1));
                r.m.layer_builds = r.m.layer_remaps = r.m.layer_attends = 0;
                r.m.v_build_calls = 0;
                hm_context c{nullptr, nullptr};
                g = &r.m;
                if (arm == 0) run_c21(r.e, kP0, kCnt, kCr, r.m.layer, 2u, c, 0, 0, 0, w_start);
                else run_v(r.e, kP0, kCnt, kCr, r.m.layer, 2u, c, 0, 0, 0, w_start);
                g = nullptr;
            }
            auto t1 = C::now();
            double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
            std::printf("bench arm=%s mode=%s ns_per_layer=%.1f calls=%d+%d+%d\n",
                        arm ? "V" : "C21", "stub", ns,
                        r.m.layer_builds, r.m.layer_remaps, r.m.layer_attends);
        }
    }
}

int main(int argc, char **argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) { bench(); return 0; }
    // Extracted split plan sanity: p0=327416 cnt=640 cr=2 uses split route.
    const ops::SplitKvPlan plan = split_kv_plan({kP0, kCnt, kCr, true, false, false, true});
    CHECK(plan.use && plan.layout.win_span == 767 && plan.layout.split == kSoloKvWidth);
    CHECK(plan.layout.slots == 164795 && plan.layout.overflow == 795);

    Result clean = emit_and_assert({"c21", "all_success", false, false, Mode::Ok, -1, false});
    CHECK(clean.host[0] == HM_ENGINE_OK && clean.host[1] == HM_ENGINE_OK && clean.host[2] == HM_ENGINE_OK);
    CHECK(clean.ack2 == 7 && clean.post2 == 7 && clean.miss_post2 == 0 && clean.timeout2 == 0);
    CHECK(clean.callback == 1 && clean.callback_poison == 0 && clean.stale_use == 0);
    CHECK(clean.stale_cols[0] == 0 && clean.stale_cols[1] == 0 && clean.stale_cols[2] == 0);
    CHECK(clean.layer_builds == 1 && clean.layer_remaps == 10 && clean.layer_attends == 10);

    Result imm = emit_and_assert({"c21", "imm_rank2_layer5", false, false, Mode::Immediate, -1, true});
    CHECK(imm.host[0] == HM_ENGINE_E_RDMA && imm.host[1] == HM_ENGINE_E_RDMA && imm.host[2] == HM_ENGINE_E_HIP);
    CHECK(imm.stale_cols[0] == 0 && imm.stale_cols[1] == 0 && imm.stale_cols[2] == 0);
    CHECK(imm.post2 == 3 && imm.ack2 == 0 && imm.miss_post2 == 4 && imm.miss_done2 == 7);
    CHECK(imm.timeout2 == 3 && imm.callback == 0 && imm.stale_use == 0);
    CHECK(imm.stages_acked[0] == 1 && imm.stages_acked[1] == 1 && imm.stages_acked[2] == 1);

    Result remap = emit_and_assert({"c21", "remap2_rank2_layer5", false, false, Mode::RemapImmediate, -1, true});
    CHECK(remap.host[0] == HM_ENGINE_E_RDMA && remap.host[1] == HM_ENGINE_E_RDMA &&
          remap.host[2] == HM_ENGINE_E_HIP);
    CHECK(remap.stale_cols[2] == 0 && remap.post2 == 3 && remap.ack2 == 0 &&
          remap.miss_post2 == 4 && remap.timeout2 == 3 && remap.callback == 0);

    Result del = emit_and_assert({"c21", "del_rank2_layer5", false, false, Mode::Delayed, -1, true});
    CHECK(del.host[0] == HM_ENGINE_OK && del.host[1] == HM_ENGINE_OK && del.host[2] == HM_ENGINE_E_HIP);
    CHECK(del.stale_rows[2] == int(kCnt) && del.stale_cols[2] == int(kCnt * (kWindow + kIndexTopK)));
    CHECK(del.post2 == 7 && del.ack2 == 7 && del.miss_post2 == 0 && del.timeout2 == 0);
    CHECK(del.callback == 1 && del.callback_poison == 1 && del.stale_use == 1);
    CHECK(del.stages_acked[0] == 2 && del.stages_acked[2] == 2);

    Result abs = emit_and_assert({"c21", "absent_rank2", false, false, Mode::Ok, 2, false});
    CHECK(abs.host[0] == HM_ENGINE_E_RDMA && abs.host[1] == HM_ENGINE_E_RDMA &&
          abs.host[2] == HM_ENGINE_UNKNOWN);
    CHECK(abs.ack1 == 0 && abs.post1 == 3 && abs.miss_post1 == 4 && abs.timeout1 == 3);
    CHECK(abs.callback == 0 && abs.stale_use == 0 && abs.stale_cols[0] == 0 && abs.stale_cols[1] == 0);

    Result ackf = emit_and_assert({"c21", "ack_withheld_control", false, true, Mode::Ok, -1, false});
    CHECK(ackf.host[0] == HM_ENGINE_E_RDMA && ackf.host[1] == HM_ENGINE_E_RDMA &&
          ackf.host[2] == HM_ENGINE_E_RDMA);
    CHECK(ackf.post1 == 7 && ackf.ack1 == 0 && ackf.miss_post1 == 0 && ackf.miss_done1 == 7);
    CHECK(ackf.timeout1 == 7 && ackf.callback == 0 && ackf.stale_use == 0);

    Result vclean = emit_and_assert({"V", "all_success", true, false, Mode::Ok, -1, false});
    CHECK(vclean.host[0] == HM_ENGINE_OK && vclean.host[2] == HM_ENGINE_OK &&
          vclean.callback == 1 && vclean.callback_poison == 0 && vclean.ack2 == 7);
    CHECK(vclean.layer_builds == 10 && vclean.layer_remaps == 0 && vclean.layer_attends == 10);

    Result vimm = emit_and_assert({"V", "imm_rank2_layer5", true, false, Mode::Immediate, -1, true});
    CHECK(vimm.host[0] == HM_ENGINE_OK && vimm.host[1] == HM_ENGINE_OK && vimm.host[2] == HM_ENGINE_OK);
    CHECK(vimm.stale_cols[2] > 0 && vimm.stale_rows[2] == 64);
    CHECK(vimm.ack2 == 7 && vimm.callback == 1 && vimm.callback_poison == 1 && vimm.stale_use == 1);

    Result vdel = emit_and_assert({"V", "del_rank2_layer5", true, false, Mode::Delayed, -1, true});
    CHECK(vdel.host[0] == HM_ENGINE_OK && vdel.host[2] == HM_ENGINE_E_HIP);
    CHECK(vdel.stale_cols[2] > 0 && vdel.ack2 == 7 && vdel.callback == 1 && vdel.stale_use == 1);

    Result vabs = emit_and_assert({"V", "absent_rank2", true, false, Mode::Ok, 2, false});
    CHECK(vabs.host[0] == HM_ENGINE_E_RDMA && vabs.host[2] == HM_ENGINE_UNKNOWN &&
          vabs.ack1 == 0 && vabs.miss_post1 == 4 && vabs.callback == 0);

    std::printf("EDGE first_unprotected=c21.delayed_rank2_layer5 rank2_stale_rows=%d ack2=%u "
                "rank0_host=%s rank0_callback=%d cb_poison=%d stale_use=%d\n",
                del.stale_rows[2], del.ack2, st_name(del.host[0]), del.callback,
                del.callback_poison, del.stale_use);
    std::printf("COST c21_calls=1+10+10 V_calls=10+0+10 added_producer_calls=1\n");
    std::printf("RESULT checks=%d fails=%d %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    (void)g_c21_expect_exit;
    return g_fails ? 1 : 0;
}
