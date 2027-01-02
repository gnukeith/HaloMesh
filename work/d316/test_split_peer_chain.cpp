// D316 additive source-suite regression: 3-rank split chain + delayed-error edge.
// Drop into runtime/tests and add test_split_peer_chain to the split tests foreach.
#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "../../hip/pages.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace hmrt;
using namespace hmrt::ops;
using namespace hm;

static int g_checks = 0, g_fails = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { ++g_fails; \
    std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

enum class Mode { Ok, Imm, Delay };
struct Mock {
    int rank = 0, layer = 0;
    uint32_t gen = 0;
    Mode mode = Mode::Ok;
    int fail_layer = 5;
    bool dev_err = false, poison = false, ok = true;
    int stale_rows = 0, stale_cols = 0, attends = 0;
    std::vector<uint32_t> low_gen, tail_gen;
};
static Mock *g = nullptr;

namespace hmrt::ops {
hm_engine_status_t attention_kv_build_split(const uint8_t *, uint32_t win_span,
        const uint8_t *, const uint32_t *, uint32_t, uint32_t, uint32_t dense, uint32_t overflow,
        uint16_t *, int32_t *idx, uint16_t *, int32_t *idx_hi) {
    Mock &s = *g;
    const uint32_t split = win_span + dense, slots = split + overflow;
    if (slots != s.low_gen.size() + s.tail_gen.size()) s.ok = false;
    if (s.layer == s.fail_layer && s.mode != Mode::Ok) {
        if (s.mode == Mode::Imm) return HM_ENGINE_E_HIP;
        s.dev_err = true; return HM_ENGINE_OK;
    }
    std::fill(s.low_gen.begin(), s.low_gen.end(), s.gen);
    std::fill(s.tail_gen.begin(), s.tail_gen.end(), s.gen);
    for (uint32_t i = 0; i < split; ++i) idx[i] = int32_t(i);
    for (uint32_t o = 0; o < overflow; ++o) idx_hi[o] = int32_t(split + o);
    return HM_ENGINE_OK;
}
hm_engine_status_t split_kv_indices(int32_t *out, LongKvBatch batch, const uint32_t *positions,
        uint32_t w_start, uint32_t win_span, uint32_t cr, uint32_t dense, const uint32_t *picks,
        const int32_t *unpacked, const int32_t *overflow_map) {
    if (!batch.rows || !batch.stride) { g->ok = false; return HM_ENGINE_E_INVALID; }
    for (uint32_t bi = 0; bi < batch.rows; ++bi)
        for (uint32_t c = 0; c < batch.stride; ++c) {
            int32_t ix = split_kv_index(positions[bi], c, w_start, win_span, cr, dense,
                    picks ? picks + size_t(bi) * kIndexTopK : nullptr, unpacked, overflow_map);
            out[size_t(bi) * batch.stride + c] = ix < 0 ? -1 : ix;
        }
    return HM_ENGINE_OK;
}
}
namespace hm {
hm_status_t hm_sparse_mla_split(hm_context, hm_attention p, attention_split side) {
    Mock &s = *g;
    const uint32_t split = uint32_t(s.low_gen.size());
    if (side.kv_split != split || p.n != split + s.tail_gen.size() || !p.m || !p.width) {
        s.ok = false; return HM_HIP_ERROR;
    }
    for (uint32_t bi = 0; bi < p.m; ++bi) {
        bool any = false;
        for (uint32_t c = 0; c < p.width; ++c) {
            int k = p.indices[size_t(bi) * p.width + c];
            if (k < -1 || k >= int(p.n)) { s.ok = false; continue; }
            if (k < 0) continue;
            const uint32_t u = uint32_t(k);
            const uint32_t gen = u < split ? s.low_gen[u] : s.tail_gen[u - split];
            if (gen != s.gen) { ++s.stale_cols; any = true; }
        }
        if (any) { ++s.stale_rows; s.poison = true; }
    }
    ++s.attends; (void)side.kv_hi;
    return HM_OK;
}
}

struct Rank {
    SplitKvRun run{};
    std::vector<uint16_t> bank, q, tmp;
    std::vector<int32_t> map, idx;
    std::vector<uint32_t> pos, topk;
    std::vector<uint8_t> packed, win;
    std::vector<uint32_t> table;
    Mock m;
    int status = HM_ENGINE_OK, acked = 0;
    bool active = true, cb = false, cb_poison = false, acc_poison = false;
};
static constexpr uint32_t P0 = 327416, CNT = 640, CR = 2;

static void init(Rank &r, int rank) {
    const SplitKv L = split_kv_plan({P0, CNT, CR, true, false, false, true}).layout;
    r.m.rank = rank; r.m.low_gen.assign(L.split, 0); r.m.tail_gen.assign(L.overflow, 0);
    r.bank.assign(16, 0); r.map.assign(kSoloKvWidth, -1);
    r.tmp.assign(size_t(L.overflow) * kHeadDim + 2 * size_t(L.overflow), 0);
    r.idx.assign(size_t(CNT) * (kWindow + kIndexTopK), 0x11111111);
    r.pos.resize(CNT); r.topk.resize(size_t(CNT) * kIndexTopK);
    for (uint32_t i = 0; i < CNT; ++i) {
        r.pos[i] = P0 + i;
        for (uint32_t t = 0; t < kIndexTopK; ++t)
            r.topk[size_t(i) * kIndexTopK + t] = t < 256 ? t : L.dense + ((t - 256) % 400);
    }
    r.q.assign(size_t(CNT) * kHeadDim, 0x1234);
    r.packed.assign(size_t(CNT) * kWindowBytes, 0xa5);
    r.win.assign(size_t(L.win_span) * kWindowBytes, 0);
    r.table.assign(2 * kPageTableStride, 0);
    r.run.ctx = hm_context{nullptr, nullptr};
    r.run.layout = L; r.run.p0 = P0; r.run.count = CNT; r.run.cr = CR;
    r.run.w_start = P0 - uint32_t(kWindow - 1); r.run.layer = 5; r.run.source = 2;
    r.run.base = r.run.r0 = 0; r.run.local_heads = 1;
    r.run.window_tmp = r.win.data(); r.run.pages = nullptr; r.run.table = r.table.data();
    r.run.page_count = 8; r.run.bank = r.bank.data(); r.run.map = r.map.data();
    r.run.attn_idx_batch = r.idx.data(); r.run.tmp_bf16 = r.tmp.data();
    r.run.row_pos_dev = r.pos.data(); r.run.topk_pos = r.topk.data();
    r.run.q_buf = r.q.data(); r.run.sink = nullptr; r.run.attn_packed = r.packed.data();
}

struct Stage {
    uint8_t post = 0, ack = 0, miss = 0, tout = 0;
    bool poison = false;
};
static Stage layer(Rank (&rr)[3], int layer, Mode mode, int absent) {
    uint8_t posts = 0, poisons = 0;
    for (int i = 0; i < 3; ++i) {
        Rank &r = rr[i];
        if (i == absent || r.status != HM_ENGINE_OK) continue;
        r.m.layer = layer; r.m.gen = uint32_t(layer - 3);
        r.m.mode = i == 2 ? mode : Mode::Ok; r.m.fail_layer = 5;
        r.m.poison = false; r.m.attends = 0;
        g = &r.m;
        r.run.layer = uint32_t(layer);
        hm_engine_status_t st = r.run.run();
        g = nullptr;
        if (st != HM_ENGINE_OK) { r.status = st; continue; }
        posts |= uint8_t(1u << i);
        if (r.m.poison) poisons |= uint8_t(1u << i);
    }
    Stage s; s.post = posts; s.miss = uint8_t(7u ^ posts);
    s.ack = posts == 7 ? 7 : 0; s.poison = poisons != 0;
    for (int i = 0; i < 3; ++i) {
        Rank &r = rr[i];
        if (i == absent || !(posts & (1u << i)) || r.status != HM_ENGINE_OK) continue;
        if (s.ack & (1u << i)) { ++r.acked; r.acc_poison |= s.poison; }
        else { r.status = HM_ENGINE_E_RDMA; s.tout |= uint8_t(1u << i); }
    }
    return s;
}

static void run_case(int scenario) {
    Rank rr[3];
    for (int i = 0; i < 3; ++i) init(rr[i], i);
    int absent = scenario == 3 ? 2 : -1;
    Mode mode = scenario == 1 ? Mode::Imm : scenario == 2 ? Mode::Delay : Mode::Ok;
    if (absent == 2) rr[2].status = HM_ENGINE_E_INVALID; // sentinel unknown/not started
    Stage l4 = layer(rr, 4, Mode::Ok, absent);
    Stage l5 = layer(rr, 5, mode, absent);
    for (int i = 0; i < 3; ++i) {
        Rank &r = rr[i];
        if (r.status == HM_ENGINE_OK && r.m.dev_err) r.status = HM_ENGINE_E_HIP;
        if (!i && r.status == HM_ENGINE_OK) { r.cb = true; r.cb_poison = r.acc_poison; }
        CHECK(r.m.ok);
    }
    if (scenario == 0) {
        CHECK(l4.ack == 7 && l5.ack == 7 && !l5.poison);
        CHECK(rr[0].status == HM_ENGINE_OK && rr[0].cb && !rr[0].cb_poison);
        CHECK(rr[2].m.stale_rows == 0);
    } else if (scenario == 1) {
        CHECK(l5.post == 3 && l5.ack == 0 && l5.miss == 4 && l5.tout == 3);
        CHECK(rr[0].status == HM_ENGINE_E_RDMA && rr[2].status == HM_ENGINE_E_HIP);
        CHECK(rr[2].m.stale_rows == 0 && !rr[0].cb && l5.poison == false);
    } else if (scenario == 2) {
        CHECK(l5.ack == 7 && rr[2].status == HM_ENGINE_E_HIP && rr[0].status == HM_ENGINE_OK);
        CHECK(rr[2].m.stale_rows == int(CNT) && rr[0].cb && rr[0].cb_poison);
    } else {
        CHECK(l4.post == 3 && l4.ack == 0 && l4.miss == 4 && l4.tout == 3);
        CHECK(rr[0].status == HM_ENGINE_E_RDMA && !rr[0].cb);
    }
}
int main() {
    for (int s = 0; s < 4; ++s) run_case(s);
    std::printf("test_split_peer_chain: checks=%d fails=%d %s\n",
                g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
