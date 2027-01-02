// Independent D191 check: actual planner/index/SplitKvRun + source-sliced
// caller guard + source-sliced build kernel against a separate reference.
#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "../../pinned/c18/candidate/hip/pages.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <vector>

using namespace hmrt;
using namespace hmrt::ops;

static int g_fail = 0, g_checks = 0;
#define REQ(x) do { ++g_checks; if (!(x)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x); } } while (0)

// ---------------- source-sliced caller guard ----------------
struct GSlot { uint8_t kind = 1; };
struct GPlan { std::vector<GSlot> slots; };
struct GCfg { uint32_t world_size = 3, rank = 0; };
struct GEngine {
    const GEngine *owner = nullptr;
    bool dist_index = false;
    uint16_t *tmp_bf16 = nullptr;
    GPlan plan;
    GCfg cfg;
    bool capture = false;
    bool cp_capture() const { return capture; }
};
static SplitKvPlan eval_guard(const GEngine &e, const Run &run, uint32_t p0, uint32_t cnt,
                              int cr, bool graph, bool stable, int layer) {
    using namespace hmrt;
    using namespace hmrt::ops;
    [[maybe_unused]] const bool idx_src = is_index_source(layer);
#include "guard.inc"
    return split;
}

// ---------------- source-sliced build kernel ----------------
struct HIdx { unsigned x = 0; } blockIdx{}, threadIdx{};
static unsigned gb_unpacks = 0;
static std::vector<std::pair<unsigned, unsigned>> gb_calls; // group,slot
static uint32_t gb_table[4] = {5u, 6u, 7u, UINT32_MAX};
static uint32_t gb_page_count = 16;
static void unpack_window_row(const uint8_t *, uint16_t *row, unsigned t, unsigned *) {
    if (t == 0) { row[0] = 1; row[1] = 2; row[511] = 3; ++gb_unpacks; }
}
static void gather_latent(const uint8_t *, const uint32_t *table, unsigned page_count,
                          unsigned source, unsigned group, uint16_t *row, int32_t *map,
                          unsigned slot, unsigned *, bool deferred) {
    REQ(deferred);
    const uint32_t logical = group / 64u;
    const uint32_t page = logical < 4u ? table[logical] : UINT32_MAX;
    gb_calls.push_back({group, slot});
    if (page >= page_count) { row[0] = row[1] = row[511] = 0; *map = -1; return; }
    row[0] = uint16_t(group & 0xffffu);
    row[1] = uint16_t(logical);
    row[511] = uint16_t(64u * source + group % 64u);
    *map = int32_t(slot);
}
#include "kernel.inc"

// ---------------- independent semantics reference ----------------
struct RefL { uint32_t win, dense, overflow, split, slots; };
static RefL ref_layout(uint32_t win, uint32_t n) {
    RefL r{};
    r.win = win; r.slots = win + n;
    r.dense = std::min(n, uint32_t(kSoloKvWidth) - win);
    r.overflow = n - r.dense;
    r.split = win + r.dense;
    return r;
}
static int32_t ref_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win,
                         uint32_t dense, const uint32_t *picks) {
    const uint32_t lo = pos >= 127u ? pos - 127u : 0u;
    const uint32_t wc = pos + 1u - lo;
    if (col < wc) return int32_t(lo - w_start + col);
    const uint32_t t = col - wc;
    const uint32_t avail = (pos + 1u) / 2u;
    if (t >= 512u || t >= avail) return -1;
    const uint32_t g = picks ? picks[t] : t;
    if (g >= avail) return -1;
    if (g < dense) return int32_t(win + g);
    return int32_t(win + dense + (g - dense));
}
static SplitKvRequest mkre(uint32_t p0, uint32_t count, bool prefill = true,
                           bool selected = false, bool distributed = false, bool aligned = true) {
    SplitKvRequest q{};
    q.p0 = p0; q.count = count; q.cr = 2; q.prefill = prefill;
    q.selected = selected; q.distributed = distributed; q.scratch_aligned = aligned;
    return q;
}
static uint64_t ref_batch_rows(uint32_t p0, uint32_t count) {
    uint64_t rows = 0;
    for (uint32_t off = 0; off < count;) {
        LongKvBatch b(p0 + off, count - off, 2);
        rows += uint64_t(b.rows) * b.max_picks + b.span;
        off += b.rows;
    }
    return rows;
}
static void fill_picks(uint32_t *pk, uint32_t pos, uint32_t dense, int mode) {
    const uint32_t avail = (pos + 1u) / 2u;
    for (uint32_t t = 0; t < 512; ++t) {
        uint32_t g;
        if (mode == 0) g = t;
        else if (mode == 1) g = (pos * 2654435761u + t * 40503u) % std::max(avail, 1u);
        else if (mode == 2) g = t % 3 == 0 ? (avail ? avail - 1 : 0)
                                   : t % 3 == 1 ? (dense ? dense - 1 : 0) : dense;
        else g = avail + t;
        if (mode != 3 && g >= avail) g = avail ? avail - 1 : 0;
        pk[t] = g;
    }
}

static std::vector<uint32_t> g_page_tbl(8192, 0u);
static void init_page_tbl() {
    for (uint32_t l = 0; l < 8192; ++l) g_page_tbl[l] = 15u - (l % 15u);
}

static void sweep_index_case(uint32_t p0, uint32_t count, bool expect_use) {
    const SplitKvPlan plan = split_kv_plan(mkre(p0, count));
    const SplitKv &L = plan.layout;
    const uint32_t ws = p0 >= 127u ? p0 - 127u : 0;
    const uint32_t win = p0 + count - ws;
    const RefL R = ref_layout(win, (p0 + count) / 2u);
    REQ(plan.use == expect_use);
    if (L.overflow) {
        REQ(L.win_span == R.win && L.dense == R.dense && L.overflow == R.overflow &&
            L.split == R.split && L.slots == R.slots && L.split <= uint32_t(kSoloKvWidth));
        REQ(size_t(L.overflow) * (1024u + 4u) <= kTmpBf16Bytes);
        const uint64_t split_rows = uint64_t(R.win) + (p0 + count) / 2u;
        const uint64_t br = ref_batch_rows(p0, count);
        REQ(plan.use == (split_rows * kSplitMinGain <= br));
        REQ(L.dense <= uint32_t(kSoloKvWidth) - L.win_span);
    }
    if (!plan.use) return;
    const uint32_t w_start = ws;
    std::vector<int32_t> map(kSoloKvWidth, -777), tail(L.overflow, -888);
    std::set<uint32_t> seen;
    std::vector<uint8_t> kind(L.slots, 0); // 1 win 2 dense 3 tail
    for (uint32_t r = 0; r < R.win; ++r) {
        map[r] = int32_t(r); REQ(seen.insert(r).second); kind[r] = 1;
    }
    for (uint32_t g = 0; g < R.dense; ++g) {
        map[R.win + g] = int32_t(R.win + g); REQ(seen.insert(R.win + g).second); kind[R.win + g] = 2;
    }
    for (uint32_t o = 0; o < R.overflow; ++o) {
        tail[o] = int32_t(R.split + o); REQ(seen.insert(R.split + o).second); kind[R.split + o] = 3;
    }
    REQ(seen.size() == L.slots);
    uint64_t staged = 0;
    std::vector<uint32_t> picks(512);
    for (uint32_t off = 0; off < count;) {
        const LongKvBatch b(p0 + off, count - off, 2);
        REQ(b.rows >= 1 && b.rows <= kAttnLongRowBatch);
        REQ(b.stride <= uint32_t(kWindow + kIndexTopK));
        REQ(staged + uint64_t(b.rows) * b.stride <=
            uint64_t(kAttnBatchRows) * uint32_t(kWindow + kIndexTopK));
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            const uint32_t pos = p0 + off + bi;
            const uint32_t gp = std::min((pos / 2u) % 200000u, 190000u);
            hm_kv_pages hp{reinterpret_cast<uint8_t *>(0x4000),
                           g_page_tbl.data(), 8192, gb_page_count, 2};
            hm::PageRow pr{};
            if (hm::locate(hp, 0, gp, pr)) {
                REQ(pr.latent == size_t(g_page_tbl[gp / 64u]) * HM_KV_PAGE_BYTES +
                                     size_t(64u * 2u + gp % 64u) * HM_LATENT_BYTES);
            }
            for (int mode = 0; mode < 4; ++mode) {
                fill_picks(picks.data(), pos, L.dense, mode);
                const uint32_t *pk = mode == 0 ? nullptr : picks.data();
                for (uint32_t c = 0; c < b.stride; ++c) {
                    const int32_t a = split_kv_index(pos, c, w_start, L.win_span, 2, L.dense,
                                                     pk, map.data(), tail.data());
                    const int32_t e = ref_index(pos, c, w_start, L.win_span, L.dense, pk);
                    REQ(a == e);
                    REQ(a == -1 || (a >= 0 && uint32_t(a) < L.slots));
                    if (a >= 0) {
                        const uint32_t slot = uint32_t(a);
                        if (kind[slot] == 3)
                            REQ(L.dense + (slot - L.split) < (pos + 1u) / 2u);
                        else if (kind[slot] == 2)
                            REQ(slot - L.win_span < (pos + 1u) / 2u);
                        else
                            REQ(slot < L.win_span);
                    }
                }
            }
        }
        staged += uint64_t(b.rows) * b.stride;
        off += b.rows;
    }
    REQ(staged <= uint64_t(kAttnBatchRows) * 640u);
}

static void check_plan_sweep() {
    init_page_tbl();
    const SplitKvPlan g = split_kv_plan(mkre(405504, 4096));
    REQ(g.use && g.layout.win_span == 4223 && g.layout.dense == 159777 &&
        g.layout.overflow == 45023 && g.layout.split == 164000 && g.layout.slots == 209023);
    REQ(ref_batch_rows(405504, 4096) == 2109376);
    const SplitKvPlan ex = split_kv_plan(mkre(327416, 640));
    REQ(ex.use && uint64_t(ex.layout.win_span + (327416u + 640u) / 2u) * 2u ==
              ref_batch_rows(327416, 640));
    REQ(!split_kv_plan(mkre(327416, 639)).use);
    REQ(!split_kv_plan(mkre(409600, 800)).use && split_kv_plan(mkre(409600, 801)).use);
    for (uint32_t c = 1; c <= 900; ++c)
        REQ(split_kv_plan(mkre(409600, c)).use == (c >= 801));
    REQ(split_kv_layout(1, kSoloKvWidth - 1u + 65280u).overflow == 65280u);
    REQ(!split_kv_layout(1, kSoloKvWidth - 1u + 65281u).usable());
    std::vector<std::pair<uint32_t, uint32_t>> cases;
    for (uint32_t p0 : {315440u, 315457u, 315458u, 315500u, 315600u, 327416u, 405504u,
                        409600u, 446000u, 446019u, 446020u, 450000u, HM_CONTEXT_MAX - 4096u})
        for (uint32_t c : {2u, 3u, 31u, 32u, 33u, 63u, 64u, 65u, 801u, 1000u, 4096u}) {
            if (p0 > HM_CONTEXT_MAX - c) continue;
            const auto p = split_kv_plan(mkre(p0, c));
            sweep_index_case(p0, c, p.use);
        }
    for (int f = 0; f < 4; ++f) {
        auto q = mkre(405504, 4096);
        if (f == 0) q.prefill = false;
        if (f == 1) q.selected = true;
        if (f == 2) q.distributed = true;
        if (f == 3) q.scratch_aligned = false;
        const auto p = split_kv_plan(q);
        REQ(!p.use && !p.layout.usable());
    }
    // Build kernel row->slot/map, source/group page row, missing page, extra block.
    const unsigned win = 3, dense = 66, over = 3, slots = win + dense + over;
    std::vector<uint16_t> kv((slots + 1) * 512, 0xa55a), hi((over + 1) * 512, 0x5aa5);
    std::vector<int32_t> idx(slots + 1, 0x33333333), hi_map(over + 1, 0x44444444);
    gb_calls.clear(); gb_unpacks = 0; threadIdx.x = 0;
    for (blockIdx.x = 0; blockIdx.x < slots; ++blockIdx.x)
        host_split_build(nullptr, win, nullptr, gb_table, gb_page_count, 2, dense, over,
                         kv.data(), idx.data(), hi.data(), hi_map.data(), nullptr);
    const auto calls0 = gb_calls;
    blockIdx.x = slots;
    host_split_build(nullptr, win, nullptr, gb_table, gb_page_count, 2, dense, over,
                     kv.data(), idx.data(), hi.data(), hi_map.data(), nullptr);
    REQ(gb_unpacks == win && gb_calls == calls0);
    REQ(idx[0] == 0 && idx[1] == 1 && idx[2] == 2);
    REQ(kv[0] == 1 && kv[511] == 3);
    for (unsigned j = 0; j < dense; ++j) {
        const unsigned slot = win + j;
        REQ(idx[slot] == int32_t(slot));
        REQ(kv[size_t(slot) * 512] == uint16_t(j & 0xffffu));
        REQ(kv[size_t(slot) * 512 + 1] == uint16_t(j / 64u));
        REQ(kv[size_t(slot) * 512 + 511] == uint16_t(64u * 2u + j % 64u));
    }
    for (unsigned o = 0; o < over; ++o) {
        const unsigned slot = win + dense + o;
        const unsigned g = dense + o;
        REQ(hi_map[o] == int32_t(slot));
        REQ(hi[size_t(o) * 512] == uint16_t(g & 0xffffu));
        REQ(hi[size_t(o) * 512 + 1] == uint16_t(g / 64u));
        REQ(hi[size_t(o) * 512 + 511] == uint16_t(64u * 2u + g % 64u));
    }
    // Every non-inert row appears exactly once in build call order.
    REQ(calls0.size() == slots - win);
    for (unsigned i = 0; i < calls0.size(); ++i) {
        REQ(calls0[i].first == i);
        if (i < dense) REQ(calls0[i].second == win + i);
        else REQ(calls0[i].second == win + dense + (i - dense));
    }
    uint32_t tbl2[4] = {5u, UINT32_MAX, 7u, UINT32_MAX};
    std::fill(idx.begin(), idx.end(), 0x55555555);
    std::fill(hi_map.begin(), hi_map.end(), 0x66666666);
    for (blockIdx.x = 0; blockIdx.x < slots; ++blockIdx.x)
        host_split_build(nullptr, win, nullptr, tbl2, gb_page_count, 2, dense, over,
                         kv.data(), idx.data(), hi.data(), hi_map.data(), nullptr);
    for (unsigned j = 64; j < dense; ++j) REQ(idx[win + j] == -1);
    for (unsigned o = 0; o < over; ++o) REQ(hi_map[o] == -1);
    // Guard slots beyond split/overflow untouched by the inert extra block.
    REQ(idx[slots] == 0x55555555 && hi_map[over] == 0x66666666);
    std::printf("plan_sweep: checks=%d fail=%d\n", g_checks, g_fail);
}

// ---------------- SplitKvRun end-to-end mock ----------------
static uint32_t tag_of(uint32_t gen, uint32_t slot) {
    uint32_t x = gen * 0x9e3779b1u + slot * 0x85ebca6bu + 0xa5a55a5au;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
    return x;
}
static void write_row(uint16_t *r, uint32_t gen, uint32_t slot) {
    const uint32_t t = tag_of(gen, slot);
    r[0] = uint16_t(t); r[1] = uint16_t(t >> 16); r[511] = uint16_t(slot ^ 0x5a5au);
}
struct FM {
    SplitKvRun *run = nullptr;
    SplitKv layout{};
    std::vector<uint16_t> bank_store, tmp_store;
    std::vector<int32_t> map_store, indices;
    std::vector<uint32_t> row_pos, topk;
    std::vector<uint16_t> q;
    std::vector<uint8_t> packed;
    std::vector<float> sink;
    std::vector<uint32_t> table;
    uint32_t bank_off = 0, map_off = 0, gen = 1, base = 0, r0 = 0, heads = 0;
    uint32_t p0 = 0, count = 0, layer = 14, source = 2, page_count = 16;
    uint32_t w_start = 0;
    std::vector<uint32_t> malformed_groups;
    int build_calls = 0, remap_calls = 0, attend_calls = 0;
    int fail_build = 0, fail_remap = 0, fail_attend = 0;
    hm_engine_status_t fail_build_st = HM_ENGINE_OK, fail_remap_st = HM_ENGINE_OK;
    bool broken = false;
    uint32_t staged_remap = 0, staged_attend = 0, remap_rows = 0, attend_rows = 0;
    uint64_t remap_cols = 0, attend_cols = 0;
    uint32_t remap_rejects = 0;
    std::vector<int> events;
    uint16_t *bank() { return bank_store.data() + bank_off; }
    int32_t *map() { return map_store.data() + map_off; }
    uint16_t *tmp() { return tmp_store.data(); }
    int32_t *tail_map() { return reinterpret_cast<int32_t *>(tmp() + size_t(layout.overflow) * 512); }
};
static FM *gfm = nullptr;
static bool page_missing(FM &f, uint32_t g) {
    const uint32_t logical = g / 64u;
    const uint32_t pg = logical < f.table.size() ? f.table[logical] : UINT32_MAX;
    return pg >= f.page_count;
}
static bool group_malformed(FM &f, uint32_t g) {
    return std::find(f.malformed_groups.begin(), f.malformed_groups.end(), g) !=
           f.malformed_groups.end();
}

namespace hmrt::ops {
hm_engine_status_t attention_kv_build_split(const uint8_t *win, uint32_t win_span,
        const uint8_t *pages, const uint32_t *table, uint32_t page_count, uint32_t source,
        uint32_t dense, uint32_t overflow, uint16_t *kv, int32_t *idx, uint16_t *kv_hi,
        int32_t *idx_hi) {
    FM &f = *gfm;
    ++f.build_calls; f.events.push_back(1);
    const bool ok = !f.broken && win == f.run->window_tmp && pages == f.run->pages &&
        table == f.run->table && page_count == f.page_count && source == f.source &&
        win_span == f.layout.win_span && dense == f.layout.dense && overflow == f.layout.overflow &&
        kv == f.bank() && idx == f.map() && kv_hi == f.tmp() && idx_hi == f.tail_map();
    if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL build args\n"); f.broken = true; return HM_ENGINE_E_INVALID; }
    if (size_t(f.layout.split) > kSoloKvWidth ||
        dense + overflow != (f.p0 + f.count) / 2u ||
        f.layout.split != win_span + dense || f.layout.slots != f.layout.split + overflow) {
        ++g_fail; std::fprintf(stderr, "FAIL build layout\n"); f.broken = true; return HM_ENGINE_E_INVALID;
    }
    if (f.fail_build && f.build_calls == f.fail_build) { f.broken = true; return f.fail_build_st; }
    uint16_t *b = f.bank(); int32_t *m = f.map();
    for (uint32_t r = 0; r < win_span; ++r) { write_row(b + size_t(r) * 512, f.gen, r); m[r] = int32_t(r); }
    auto put = [&](uint32_t g, uint16_t *dst, int32_t *slotp, uint32_t slot) {
        if (page_missing(f, g)) { dst[0] = dst[1] = dst[511] = 0; *slotp = -1; return; }
        write_row(dst, f.gen, slot);
        *slotp = group_malformed(f, g) ? kInvalidScale : int32_t(slot);
    };
    for (uint32_t j = 0; j < dense; ++j) {
        const uint32_t slot = win_span + j;
        put(j, b + size_t(slot) * 512, m + slot, slot);
    }
    for (uint32_t o = 0; o < overflow; ++o) {
        const uint32_t slot = f.layout.split + o;
        put(dense + o, kv_hi + size_t(o) * 512, idx_hi + o, slot);
    }
    return HM_ENGINE_OK;
}
hm_engine_status_t split_kv_indices(int32_t *out, LongKvBatch batch, const uint32_t *positions,
        uint32_t w_start, uint32_t win_span, uint32_t cr, uint32_t dense, const uint32_t *picks,
        const int32_t *unpacked, const int32_t *overflow_map) {
    FM &f = *gfm;
    ++f.remap_calls; f.events.push_back(2);
    const LongKvBatch ex(f.p0 + f.remap_rows, f.count - f.remap_rows, 2);
    const bool ok = !f.broken && batch.pos == ex.pos && batch.cr == ex.cr && batch.rows == ex.rows &&
        batch.window_start == ex.window_start && batch.span == ex.span &&
        batch.max_picks == ex.max_picks && batch.stride == ex.stride &&
        positions == f.row_pos.data() + f.base + f.r0 + f.remap_rows &&
        picks == f.topk.data() + size_t(f.base + f.r0 + f.remap_rows) * 512 &&
        w_start == f.w_start && win_span == f.layout.win_span && cr == 2 && dense == f.layout.dense &&
        unpacked == f.map() && overflow_map == f.tail_map() &&
        out == f.indices.data() + f.staged_remap;
    if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL remap args chunk=%u\n", f.remap_rows); f.broken = true; return HM_ENGINE_E_INVALID; }
    const uint64_t elems = uint64_t(batch.rows) * batch.stride;
    if (f.staged_remap + elems > size_t(kAttnBatchRows) * 640u) { ++g_fail; f.broken = true; return HM_ENGINE_E_INVALID; }
    if (f.fail_remap && f.remap_calls == f.fail_remap) { f.broken = true; return f.fail_remap_st; }
    for (uint32_t bi = 0; bi < batch.rows; ++bi) {
        if (positions[bi] != f.p0 + f.remap_rows + bi) { ++g_fail; f.broken = true; }
        for (uint32_t c = 0; c < batch.stride; ++c) {
            int32_t v = split_kv_index(positions[bi], c, w_start, win_span, 2, dense,
                                       picks + size_t(bi) * 512, unpacked, overflow_map);
            if (v == kInvalidScale) { ++f.remap_rejects; v = -1; }
            out[size_t(bi) * batch.stride + c] = v;
        }
    }
    f.remap_rows += batch.rows;
    f.staged_remap += uint32_t(elems);
    f.remap_cols += elems;
    return HM_ENGINE_OK;
}
} // namespace hmrt::ops

namespace hm {
hm_status_t hm_sparse_mla_split(hm_context c, hm_attention p, attention_split side) {
    FM &f = *gfm;
    ++f.attend_calls; f.events.push_back(3);
    const LongKvBatch ex(f.p0 + f.attend_rows, f.count - f.attend_rows, 2);
    const bool ok = !f.broken && c.stream == f.run->ctx.stream &&
        c.device_error == f.run->ctx.device_error &&
        side.kv_hi == reinterpret_cast<const hm_bf16 *>(f.tmp()) &&
        side.kv_split == f.layout.split &&
        p.q == reinterpret_cast<const hm_bf16 *>(f.q.data() + size_t(f.r0 + f.attend_rows) * f.heads * 512) &&
        p.kv == reinterpret_cast<const hm_bf16 *>(f.bank()) &&
        p.indices == f.indices.data() + f.staged_attend &&
        p.positions == f.row_pos.data() + f.base + f.r0 + f.attend_rows &&
        p.sink == f.sink.data() && p.tree == nullptr && p.tree_start == 0 &&
        p.output == f.packed.data() + size_t(f.r0 + f.attend_rows) * f.heads * kWindowBytes &&
        p.m == ex.rows && p.heads == f.heads && p.width == ex.stride && p.n == f.layout.slots &&
        p.layer == f.layer && p.gather == nullptr && p.pages.data == nullptr &&
        p.gather_bytes == 0 && p.m > 0 && p.width > 0 && p.n <= INT32_MAX;
    if (!ok) { ++g_fail; std::fprintf(stderr, "FAIL attend args chunk=%u\n", f.attend_rows); f.broken = true; return HM_HIP_ERROR; }
    if (f.fail_attend && f.attend_calls == f.fail_attend) { f.broken = true; return HM_HIP_ERROR; }
    const uint32_t *pk = f.topk.data() + size_t(f.base + f.r0 + f.attend_rows) * 512;
    for (uint32_t bi = 0; bi < ex.rows; ++bi) {
        const uint32_t pos = f.row_pos[f.base + f.r0 + f.attend_rows + bi];
        if (pos != f.p0 + f.attend_rows + bi) { ++g_fail; f.broken = true; }
        for (uint32_t c = 0; c < ex.stride; ++c) {
            int32_t want = split_kv_index(pos, c, f.w_start, f.layout.win_span, 2, f.layout.dense,
                                          pk + size_t(bi) * 512, f.map(), f.tail_map());
            const int32_t e = ref_index(pos, c, f.w_start, f.layout.win_span, f.layout.dense,
                                        pk + size_t(bi) * 512);
            int32_t mapped = -1;
            if (e >= 0) {
                mapped = uint32_t(e) < f.layout.split ? f.map()[e]
                                                      : f.tail_map()[uint32_t(e) - f.layout.split];
                if (mapped == kInvalidScale) mapped = -1;
            }
            if (want == kInvalidScale) want = -1;
            const int32_t got = p.indices[size_t(bi) * ex.stride + c];
            if (got != want || want != mapped) {
                ++g_fail;
                if (g_fail < 20) std::fprintf(stderr, "FAIL index got=%d want=%d ref=%d row=%u col=%u\n",
                                              got, want, e, pos, c);
                f.broken = true;
            }
            if (hm::attention_index(p, bi, c) != got) { ++g_fail; f.broken = true; }
            if (got >= 0) {
                if (uint32_t(got) >= f.layout.slots) { ++g_fail; f.broken = true; continue; }
                const hm_bf16 *row = hm::attention_row<true>(p.kv, side.kv_hi, side.kv_split, got);
                const uint16_t *exp = uint32_t(got) < f.layout.split
                    ? f.bank() + size_t(got) * 512
                    : f.tmp() + size_t(uint32_t(got) - f.layout.split) * 512;
                if (row != reinterpret_cast<const hm_bf16 *>(exp)) { ++g_fail; f.broken = true; }
                const uint32_t tag = tag_of(f.gen, uint32_t(got));
                if (row[0] != uint16_t(tag) || row[1] != uint16_t(tag >> 16) ||
                    row[511] != uint16_t(uint32_t(got) ^ 0x5a5au)) { ++g_fail; f.broken = true; }
            }
            ++f.attend_cols;
        }
        for (uint32_t h = 0; h < f.heads; ++h) {
            uint8_t *dst = f.packed.data() +
                (size_t(f.r0 + f.attend_rows + bi) * f.heads + h) * kWindowBytes;
            dst[0] = uint8_t(f.gen);
            dst[kWindowBytes - 1] = uint8_t(0x80u | (pos & 0x7fu));
        }
    }
    f.attend_rows += ex.rows;
    f.staged_attend += ex.rows * ex.stride;
    if (f.attend_rows == f.count) REQ(f.staged_attend == f.staged_remap);
    return HM_OK;
}
} // namespace hm

struct CaseCfg {
    uint32_t p0, count, base, r0, heads, bank_off;
    std::vector<uint32_t> missing_pages, malformed_groups;
    int fail_build = 0, fail_remap = 0, fail_attend = 0;
    hm_engine_status_t fb_st = HM_ENGINE_OK, fr_st = HM_ENGINE_OK;
};
struct CaseBufs { FM f; SplitKvRun run; };
static uint32_t next_gen = 1;

static void prepare(CaseBufs &cb, const CaseCfg &c, uint32_t gen) {
    FM &f = cb.f;
    f = FM{};
    cb.run = SplitKvRun{};
    const SplitKvPlan pl = split_kv_plan(mkre(c.p0, c.count));
    if (!pl.use) { ++g_fail; std::fprintf(stderr, "case not usable p0=%u c=%u\n", c.p0, c.count); return; }
    f.layout = pl.layout; f.gen = gen; f.p0 = c.p0; f.count = c.count;
    f.base = c.base; f.r0 = c.r0; f.heads = c.heads;
    f.bank_off = c.bank_off; f.map_off = c.bank_off;
    f.w_start = c.p0 >= 127u ? c.p0 - 127u : 0;
    f.malformed_groups = c.malformed_groups;
    f.fail_build = c.fail_build; f.fail_remap = c.fail_remap; f.fail_attend = c.fail_attend;
    f.fail_build_st = c.fb_st; f.fail_remap_st = c.fr_st;
    const SplitKv &L = f.layout;
    const uint32_t rows_len = c.base + c.r0 + c.count;
    f.bank_store.assign(size_t(c.bank_off + kSoloKvWidth) * 512 + 64 * 512, 0xa55au);
    f.map_store.assign(c.bank_off + kSoloKvWidth + 64, 0x5a5a5a5a);
    const size_t tail_words = size_t(L.overflow) * 512 + size_t(L.overflow) * 2u + 64;
    f.tmp_store.assign(tail_words, 0xa55au);
    f.indices.assign(size_t(kAttnBatchRows) * 640u + 64, 0x5a5a5a5a);
    f.row_pos.assign(rows_len, 0);
    f.topk.assign(size_t(rows_len) * 512, UINT32_MAX);
    f.q.assign(size_t(c.r0 + c.count) * c.heads * 512, uint16_t(0x1234));
    f.packed.assign(size_t(c.r0 + c.count) * c.heads * kWindowBytes, 0xa5);
    f.sink.assign(c.heads, 0.f);
    f.table.assign(kPageTableStride, UINT32_MAX);
    for (uint32_t l = 0; l < uint32_t(kPageTableStride); ++l) f.table[l] = 15u - (l % 15u);
    for (uint32_t mp : c.missing_pages) if (mp < f.table.size()) f.table[mp] = UINT32_MAX;
    for (uint32_t i = 0; i < c.count; ++i) {
        const uint32_t r = c.base + c.r0 + i;
        f.row_pos[r] = c.p0 + i;
        uint32_t *pk = f.topk.data() + size_t(r) * 512;
        const uint32_t avail = (c.p0 + i + 1u) / 2u;
        for (uint32_t t = 0; t < 512; ++t) {
            uint32_t g;
            if (t == 0) g = 0;
            else if (t == 1) g = avail ? avail - 1 : 0;
            else if (t == 2) g = L.dense ? L.dense - 1 : 0;
            else if (t == 3) g = L.dense;
            else g = (uint32_t(t) * 2654435761u + i * 40503u) % std::max(avail, 1u);
            pk[t] = g < avail ? g : (avail ? avail - 1 : 0);
        }
    }
    f.run = &cb.run;
    f.run->ctx = hm_context{nullptr, reinterpret_cast<uint32_t *>(0x1000)};
    f.run->layout = L; f.run->p0 = c.p0; f.run->count = c.count; f.run->cr = 2;
    f.run->w_start = f.w_start; f.run->layer = f.layer; f.run->source = f.source;
    f.run->base = c.base; f.run->r0 = c.r0; f.run->local_heads = c.heads;
    f.run->window_tmp = reinterpret_cast<const uint8_t *>(0x2000);
    f.run->pages = reinterpret_cast<const uint8_t *>(0x3000);
    f.run->table = f.table.data(); f.run->page_count = f.page_count;
    f.run->bank = f.bank(); f.run->map = f.map();
    f.run->attn_idx_batch = f.indices.data(); f.run->tmp_bf16 = f.tmp();
    f.run->row_pos_dev = f.row_pos.data(); f.run->topk_pos = f.topk.data();
    f.run->q_buf = f.q.data(); f.run->sink = f.sink.data();
    f.run->attn_packed = f.packed.data();
    gfm = &f;
}
static void poison_writable(FM &f, const CaseCfg &c) {
    const SplitKv &L = f.layout;
    for (size_t i = size_t(c.bank_off) * 512; i < size_t(c.bank_off + L.split) * 512; ++i) f.bank_store[i] = 0xdead;
    for (size_t i = c.bank_off; i < c.bank_off + L.split; ++i) f.map_store[i] = -777;
    for (size_t i = 0; i < size_t(L.overflow) * 512; ++i) f.tmp_store[i] = 0xbeef;
    for (size_t i = 0; i < L.overflow; ++i) f.tail_map()[i] = -888;
    for (size_t i = 0; i < size_t(kAttnBatchRows) * 640u; ++i) f.indices[i] = 0x6b6b6b6b;
    for (auto &b : f.packed) b = 0xa5;
    const size_t bg = size_t(c.bank_off + L.split) * 512;
    for (size_t i = bg; i < bg + 64 * 512; ++i) f.bank_store[i] = 0xa55au;
    const size_t tg = size_t(L.overflow) * 512 + L.overflow * 2u;
    for (size_t i = tg; i < f.tmp_store.size(); ++i) f.tmp_store[i] = 0xa55au;
    const size_t mg = size_t(c.bank_off + L.split);
    for (size_t i = mg; i < f.map_store.size(); ++i) f.map_store[i] = 0x5a5a5a5a;
    const size_t ig = size_t(kAttnBatchRows) * 640u;
    for (size_t i = ig; i < f.indices.size(); ++i) f.indices[i] = 0x5a5a5a5a;
}
static void verify_success(CaseBufs &cb, const CaseCfg &c, uint32_t gen, uint32_t min_rejects) {
    FM &f = cb.f;
    const SplitKv &L = f.layout;
    REQ(f.build_calls == 1 && f.remap_rows == c.count && f.attend_rows == c.count);
    REQ(f.remap_cols == f.attend_cols && f.remap_cols > 0);
    REQ(f.remap_rejects >= min_rejects);
    const uint32_t chunks = uint32_t(f.remap_calls);
    REQ(uint32_t(f.attend_calls) == chunks && int(f.events.size()) == 1 + 2 * int(chunks));
    REQ(f.events[0] == 1);
    for (uint32_t k = 0; k < chunks; ++k) {
        REQ(f.events[1 + k] == 2);
        REQ(f.events[1 + chunks + k] == 3);
    }
    for (uint32_t slot = 0; slot < L.split; ++slot) {
        const uint16_t *r = f.bank() + size_t(slot) * 512;
        const int32_t m = f.map()[slot];
        if (slot < L.win_span) REQ(m == int32_t(slot));
        else {
            const uint32_t g = slot - L.win_span;
            const bool miss = page_missing(f, g), mal = group_malformed(f, g);
            REQ(m == (miss ? -1 : mal ? kInvalidScale : int32_t(slot)));
        }
        if (m == -1) { REQ(r[0] == 0 && r[511] == 0); }
        else {
            const uint32_t t = tag_of(gen, slot);
            REQ(r[0] == uint16_t(t) && r[1] == uint16_t(t >> 16) &&
                r[511] == uint16_t(slot ^ 0x5a5au));
        }
    }
    for (uint32_t o = 0; o < L.overflow; ++o) {
        const uint16_t *r = f.tmp() + size_t(o) * 512;
        const uint32_t g = L.dense + o;
        const int32_t m = f.tail_map()[o];
        const bool miss = page_missing(f, g), mal = group_malformed(f, g);
        REQ(m == (miss ? -1 : mal ? kInvalidScale : int32_t(L.split + o)));
        if (m == -1) { REQ(r[0] == 0 && r[511] == 0); }
        else {
            const uint32_t t = tag_of(gen, L.split + o);
            REQ(r[0] == uint16_t(t) && r[511] == uint16_t((L.split + o) ^ 0x5a5au));
        }
    }
    const size_t bg = size_t(c.bank_off + L.split) * 512;
    for (size_t i = bg; i < bg + 64 * 512; ++i) REQ(f.bank_store[i] == 0xa55au);
    const size_t tg = size_t(L.overflow) * 512 + L.overflow * 2u;
    for (size_t i = tg; i < f.tmp_store.size(); ++i) REQ(f.tmp_store[i] == 0xa55au);
    for (size_t i = size_t(c.bank_off + L.split); i < f.map_store.size(); ++i)
        REQ(f.map_store[i] == 0x5a5a5a5a);
    const size_t ig = size_t(kAttnBatchRows) * 640u;
    for (size_t i = ig; i < f.indices.size(); ++i) REQ(f.indices[i] == 0x5a5a5a5a);
    for (uint32_t r = c.r0; r < c.r0 + c.count; ++r)
        for (uint32_t h = 0; h < c.heads; ++h) {
            const uint8_t *dst = f.packed.data() + (size_t(r) * c.heads + h) * kWindowBytes;
            REQ(dst[0] == uint8_t(gen));
            REQ(dst[kWindowBytes - 1] == uint8_t(0x80u | ((c.p0 + r - c.r0) & 0x7fu)));
        }
}
static void reset_run(FM &f) {
    f.broken = false; f.events.clear();
    f.build_calls = f.remap_calls = f.attend_calls = 0;
    f.remap_rows = f.attend_rows = 0; f.staged_remap = f.staged_attend = 0;
    f.remap_cols = f.attend_cols = 0; f.remap_rejects = 0;
    f.fail_build = f.fail_remap = f.fail_attend = 0;
    f.fail_build_st = f.fail_remap_st = HM_ENGINE_OK;
}
static void run_success(CaseBufs &cb, const CaseCfg &c, uint32_t gen, uint32_t min_rejects = 0) {
    if (cb.f.run == nullptr) { prepare(cb, c, gen); }
    else {
        // fresh prepare resets all config-dependent vectors/table
        prepare(cb, c, gen);
    }
    FM &f = cb.f;
    f.malformed_groups = c.malformed_groups;
    poison_writable(f, c);
    reset_run(f);
    gfm = &f;
    const hm_engine_status_t st = cb.run.run();
    REQ(st == HM_ENGINE_OK && !f.broken);
    verify_success(cb, c, gen, min_rejects);
    for (auto &x : f.tmp_store) x = 0x1111; // post-run scratch overwrite
}
static uint32_t chunk_count(uint32_t p0, uint32_t count) {
    uint32_t n = 0;
    for (uint32_t off = 0; off < count;) { auto b = LongKvBatch(p0 + off, count - off, 2); ++n; off += b.rows; }
    return n;
}
static void run_failure(CaseBufs &cb, const CaseCfg &c, int kind, int at,
                        hm_engine_status_t injected = HM_ENGINE_E_HIP) {
    CaseCfg cc = c;
    if (kind == 1) { cc.fail_build = at; cc.fb_st = injected; }
    if (kind == 2) { cc.fail_remap = at; cc.fr_st = injected; }
    if (kind == 3) { cc.fail_attend = at; }
    const uint32_t gen = next_gen++;
    prepare(cb, cc, gen);
    FM &f = cb.f;
    poison_writable(f, cc);
    for (auto &b : f.packed) b = 0x5c;
    const hm_engine_status_t st = cb.run.run();
    const uint32_t nch = chunk_count(c.p0, c.count);
    if (kind == 1) {
        REQ(st == injected && f.build_calls == 1 && f.remap_calls == 0 && f.attend_calls == 0);
        for (auto &b : f.packed) REQ(b == 0x5c);
        REQ(f.events.size() == 1 && f.events[0] == 1);
    } else if (kind == 2) {
        REQ(st == injected && f.build_calls == 1 && f.remap_calls == at && f.attend_calls == 0);
        REQ(f.events.size() == 1 + size_t(at));
        REQ(f.events[0] == 1);
        for (int i = 1; i < at; ++i) REQ(f.events[i] == 2);
        for (auto &b : f.packed) REQ(b == 0x5c);
    } else {
        REQ(st == HM_ENGINE_E_HIP && f.build_calls == 1 && f.remap_calls == int(nch) &&
            f.attend_calls == at);
        REQ(f.events.size() == 1 + size_t(nch) + size_t(at));
        int ci = 0;
        for (uint32_t off = 0; off < c.count;) {
            auto b = LongKvBatch(c.p0 + off, c.count - off, 2);
            ++ci;
            for (uint32_t r = off; r < off + b.rows; ++r) {
                const uint8_t v = f.packed[(size_t(c.r0 + r) * c.heads) * kWindowBytes];
                REQ(v == (ci < at ? uint8_t(gen) : 0x5c));
            }
            off += b.rows;
        }
    }
}

static CaseCfg mkcase(uint32_t p0, uint32_t count, uint32_t base = 0, uint32_t r0 = 0,
                      uint32_t heads = 24, uint32_t bank_off = 0) {
    CaseCfg c{};
    c.p0 = p0; c.count = count; c.base = base; c.r0 = r0; c.heads = heads; c.bank_off = bank_off;
    return c;
}
static void check_run_cases() {
    // Golden 4096 rows + missing first dense group page and final tail page.
    CaseCfg golden = mkcase(405504, 4096);
    const uint32_t golden_last_logical = ((golden.p0 + golden.count) / 2u - 1u) / 64u;
    golden.missing_pages = {golden_last_logical, 0};
    const SplitKvPlan gp = split_kv_plan(mkre(golden.p0, golden.count));
    golden.malformed_groups = {gp.layout.dense - 1u, gp.layout.dense + 5u};
    uint32_t gen = next_gen++;
    {
        CaseBufs cb;
        run_success(cb, golden, gen, 1);
        REQ(cb.f.remap_rejects > 0);
        // Reuse same buffers next gen without touching pointers: all rows fresh.
        poison_writable(cb.f, golden);
        cb.f.gen = ++gen;
        reset_run(cb.f);
        gfm = &cb.f;
        REQ(cb.run.run() == HM_ENGINE_OK && !cb.f.broken);
        verify_success(cb, golden, gen, 1);
    }
    // Odd final chunk: 801 rows at threshold -> ...,32,1; nonzero base/r0/heads/bank offset.
    {
        CaseCfg odd = mkcase(409600, 801);
        CaseBufs cb;
        run_success(cb, odd, ++gen);
        uint32_t ones = 0, th2 = 0;
        for (uint32_t off = 0; off < odd.count;) {
            auto b = LongKvBatch(odd.p0 + off, odd.count - off, 2);
            if (b.rows == 1) ++ones;
            if (b.max_picks == 512 && b.stride == 640) ++th2;
            off += b.rows;
        }
        REQ(ones == 1 && th2 == chunk_count(odd.p0, odd.count));
    }
    {
        CaseCfg off = mkcase(405504, 1000, 48, 16, 12, 37);
        CaseBufs cb;
        run_success(cb, off, ++gen);
    }
    // First overflow / tiny tail with early rows where available < dense.
    {
        CaseCfg first = mkcase(315460, 4096);
        const auto p = split_kv_plan(mkre(first.p0, first.count));
        REQ(p.layout.overflow > 0 && p.layout.overflow < 100);
        CaseBufs cb;
        run_success(cb, first, ++gen);
    }
    // Failures with timeout/poison; then reuse after failure rewrites all.
    {
        CaseCfg c = mkcase(327416, 640);
        const uint32_t nch = chunk_count(c.p0, c.count);
        REQ(nch == 10);
        CaseBufs cb;
        run_failure(cb, c, 1, 1, HM_ENGINE_E_HIP);
        run_failure(cb, c, 2, 1, HM_ENGINE_E_INVALID);
        for (uint32_t at : {1u, 2u, nch - 1u, nch}) {
            run_failure(cb, c, 2, int(at), HM_ENGINE_E_HIP);
            run_failure(cb, c, 3, int(at));
        }
        // Reuse after last attention failure: stale outputs/tmp/map must be overwritten.
        const uint32_t g2 = ++gen;
        cb.f.gen = g2;
        poison_writable(cb.f, c);
        reset_run(cb.f);
        gfm = &cb.f;
        REQ(cb.run.run() == HM_ENGINE_OK && !cb.f.broken);
        verify_success(cb, c, g2, 0);
    }
    // Invalid SplitKvRun guards.
    {
        FM f{};
        CaseBufs cb;
        cb.f = f;
        gfm = &cb.f;
        SplitKvRun bad{};
        REQ(bad.run() == HM_ENGINE_E_INVALID);
        bad.layout = split_kv_plan(mkre(405504, 4096)).layout;
        bad.count = 0; REQ(bad.run() == HM_ENGINE_E_INVALID);
        bad.count = kAttnBatchRows + 1u; REQ(bad.run() == HM_ENGINE_E_INVALID);
        bad.count = 4; bad.layout.overflow = 0; REQ(bad.run() == HM_ENGINE_E_INVALID);
    }
    std::printf("run_cases: checks=%d fail=%d\n", g_checks, g_fail);
}

// ---------------- caller guard truth table ----------------
static void check_guard() {
    GEngine e{};
    e.dist_index = true;
    e.tmp_bf16 = reinterpret_cast<uint16_t *>(0x1000);
    e.plan.slots.resize(1);
    e.plan.slots[0].kind = 1;
    Run run{0, 0, 4096, 405504, 0};
    int mism_world3 = 0, mism_world2 = 0, idx_layers = 0;
    for (uint32_t rank : {0u, 1u, 2u}) {
        for (int layer = 2; layer < 20; ++layer) {
            const bool idx_src = is_index_source(layer);
            e.cfg.world_size = 3; e.cfg.rank = rank;
            const SplitKvPlan got3 = eval_guard(e, run, 405504, 4096, compress_ratio(layer),
                                                false, false, layer);
            // Truth: only a layer that actually calls index_queries can be distributed-index gated.
            const bool raw_gate =
                dist_idx::eligible(e.dist_index, 3, rank, 4096, (405504u + 4096u) / 2u,
                                   layer > kCandidateLayer, false, true);
            const bool dist_real = idx_src && raw_gate;
            const bool want3 = !dist_real;
            if (got3.use != want3) {
                ++mism_world3;
                if (rank == 0 && got3.use != want3)
                    std::printf("guard_mismatch layer=%d idx_src=%d got_use=%d want_use=%d raw_gate=%d\n",
                                layer, idx_src, got3.use, want3, raw_gate);
            }
            if (rank == 0 && idx_src) ++idx_layers;
            e.cfg.world_size = 2; e.cfg.rank = rank < 2 ? rank : 0;
            const SplitKvPlan got2 = eval_guard(e, run, 405504, 4096, compress_ratio(layer),
                                                false, false, layer);
            REQ(got2.use); // negative control: 2 ranks -> no distributed gate anywhere
            if (rank < 2 && !got2.use) ++mism_world2;
        }
    }
    // Negative controls: dist off, non-prefill, graph, unaligned scratch, selected.
    GEngine off{}; off.plan = e.plan; off.tmp_bf16 = e.tmp_bf16; off.dist_index = false;
    off.cfg = {3, 0};
    REQ(eval_guard(off, run, 405504, 4096, 2, false, false, 15).use);
    REQ(!eval_guard(e, run, 405504, 4096, 0, false, false, 1).use); // cr0 layer 1
    e.tmp_bf16 = reinterpret_cast<uint16_t *>(0x1002);
    REQ(!eval_guard(e, run, 405504, 4096, 2, false, false, 15).use); // unaligned
    e.tmp_bf16 = reinterpret_cast<uint16_t *>(0x1000);
    e.plan.slots[0].kind = 0;
    REQ(!eval_guard(e, run, 405504, 4096, 2, false, false, 15).use); // decode
    e.plan.slots[0].kind = 1;
    std::printf("guard: world3_mismatches=%d (per-rank 15 nonidx falsely gated; %d idx layers gated intentionally) "
                "world2_mismatches=%d\n", mism_world3, idx_layers, mism_world2);
    REQ(mism_world2 == 0);
    // Mark perf-only defect separately from correctness failures.
    if (mism_world3) {
        std::printf("CHECK_RESULT FAIL_PERF_GUARD only: non-index layers falsely gated under world=3; "
                    "correctness/plan/staging/failure checks %s\n",
                    g_fail ? "ALSO_FAILED" : "PASSED");
        std::exit(g_fail ? 1 : 2);
    }
    std::printf("CHECK_RESULT PASS\n");
}

int main() {
    check_plan_sweep();
    check_run_cases();
    check_guard();
    std::printf("TOTAL checks=%d fail=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
