// d160 CPU fault fixture for the split prefill host control flow.
// Compiles the patched candidate headers (no HIP build), executes the real
// hmrt::ops::SplitKvRun::run() sequence, split_kv_plan/layout/index,
// LongKvBatch, attention_index and attention_row, and models the two launch
// wrappers plus the split attention entry at their CPU boundaries.
#include "runtime_internal.hpp"
#include "dist_index.hpp"
#include "pages.hpp"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace hmrt;
using namespace hmrt::ops;

static int g_checks = 0;
static int g_fails = 0;

#define CHECK(cond) do { ++g_checks; if (!(cond)) { ++g_fails; \
    std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

static void mock_fail(const char *what) {
    ++g_checks;
    ++g_fails;
    std::printf("FAIL mock: %s\n", what);
}

static uint32_t row_tag(uint32_t gen, uint32_t slot) {
    uint32_t x = gen * 0x9e3779b1u + slot * 0x85ebca6bu + 0xa5a55a5au;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x;
}

static void write_row(uint16_t *row, uint32_t gen, uint32_t slot) {
    const uint32_t tag = row_tag(gen, slot);
    row[0] = uint16_t(tag & 0xffffu);
    row[1] = uint16_t(tag >> 16);
    row[511] = uint16_t(slot ^ 0x5a5au);
}

static bool check_row(const uint16_t *row, uint32_t gen, uint32_t slot) {
    const uint32_t tag = row_tag(gen, slot);
    return row[0] == uint16_t(tag & 0xffffu) && row[1] == uint16_t(tag >> 16) &&
           row[511] == uint16_t(slot ^ 0x5a5au);
}

struct MockState {
    const uint8_t *window = nullptr, *pages = nullptr;
    const uint32_t *table = nullptr;
    uint32_t page_count = 0, source = 0;
    uint16_t *bank = nullptr, *tmp = nullptr;
    int32_t *map = nullptr, *indices = nullptr;
    size_t bank_words = 0, tmp_words = 0, tmp_used_words = 0;
    size_t map_words = 0, indices_capacity = 0, indices_guard = 0;
    const uint32_t *row_pos = nullptr, *topk = nullptr;
    const uint16_t *q = nullptr;
    const float *sink = nullptr;
    uint8_t *packed = nullptr;
    uint32_t p0 = 0, count = 0, cr = 0, w_start = 0, layer = 0;
    uint32_t base = 0, r0 = 0, local_heads = 0;
    SplitKv layout{};
    uint32_t gen = 0;
    hm_context ctx{};
    int build_calls = 0, remap_calls = 0, attend_calls = 0;
    int fail_build_at = 0, fail_remap_at = 0, fail_attend_at = 0;
    hm_engine_status_t fail_build_status = HM_ENGINE_OK;
    hm_engine_status_t fail_remap_status = HM_ENGINE_OK;
    bool failed = false;
    int post_error_calls = 0;
    uint32_t remap_rows = 0, remap_elements = 0;
    uint32_t attend_rows = 0, attend_elements = 0;
    unsigned long cols_checked = 0;
    std::vector<int> events;
};

static MockState *g = nullptr;

namespace hmrt::ops {

hm_engine_status_t attention_kv_build_split(const uint8_t *window_packed, uint32_t win_span,
                                            const uint8_t *pages, const uint32_t *table,
                                            uint32_t page_count, uint32_t source, uint32_t dense,
                                            uint32_t overflow, uint16_t *kv_out, int32_t *idx_out,
                                            uint16_t *kv_hi, int32_t *idx_hi) {
    MockState &s = *g;
    if (s.failed) ++s.post_error_calls;
    ++s.build_calls;
    s.events.push_back(1);
    const SplitKv &L = s.layout;
    const bool args_ok =
        window_packed == s.window && pages == s.pages && table == s.table &&
        page_count == s.page_count && source == s.source && win_span == L.win_span &&
        dense == L.dense && overflow == L.overflow && kv_out == s.bank && idx_out == s.map &&
        kv_hi == s.tmp &&
        idx_hi == reinterpret_cast<int32_t *>(s.tmp + size_t(L.overflow) * kHeadDim);
    if (!args_ok) {
        mock_fail("build argument/lifetime mismatch");
        s.failed = true;
        return HM_ENGINE_E_HIP;
    }
    const size_t low_words = size_t(L.split) * kHeadDim;
    const size_t tail_words = size_t(L.overflow) * kHeadDim + size_t(L.overflow) * 2u;
    if (L.dense == 0 || L.split != size_t(L.win_span) + L.dense || L.slots != L.split + L.overflow ||
        low_words > s.bank_words || L.split > kSoloKvWidth || L.split > s.map_words ||
        tail_words > s.tmp_words) {
        mock_fail("build layout/buffer bound");
        s.failed = true;
        return HM_ENGINE_E_HIP;
    }
    if (s.fail_build_at && s.build_calls == s.fail_build_at) {
        s.failed = true;
        return s.fail_build_status;
    }
    for (uint32_t r = 0; r < L.win_span; ++r) {
        write_row(s.bank + size_t(r) * kHeadDim, s.gen, r);
        s.map[r] = int32_t(r);
    }
    for (uint32_t j = 0; j < L.dense; ++j) {
        const uint32_t slot = L.win_span + j;
        write_row(s.bank + size_t(slot) * kHeadDim, s.gen, slot);
        s.map[L.win_span + j] = int32_t(slot);
    }
    for (uint32_t o = 0; o < L.overflow; ++o) {
        const uint32_t slot = L.split + o;
        write_row(s.tmp + size_t(o) * kHeadDim, s.gen, slot);
        idx_hi[o] = int32_t(slot);
    }
    s.remap_rows = 0;
    s.remap_elements = 0;
    s.attend_rows = 0;
    s.attend_elements = 0;
    return HM_ENGINE_OK;
}

hm_engine_status_t split_kv_indices(int32_t *out, LongKvBatch batch, const uint32_t *positions,
                                    uint32_t w_start, uint32_t win_span, uint32_t cr,
                                    uint32_t dense, const uint32_t *picks, const int32_t *unpacked,
                                    const int32_t *overflow_map) {
    MockState &s = *g;
    if (s.failed) ++s.post_error_calls;
    ++s.remap_calls;
    s.events.push_back(2);
    const LongKvBatch exp(s.p0 + s.remap_rows, s.count - s.remap_rows, s.cr);
    const int32_t *idx_hi =
        reinterpret_cast<int32_t *>(s.tmp + size_t(s.layout.overflow) * kHeadDim);
    const bool args_ok =
        batch.pos == exp.pos && batch.cr == exp.cr && batch.rows == exp.rows &&
        batch.window_start == exp.window_start && batch.span == exp.span &&
        batch.max_picks == exp.max_picks && batch.stride == exp.stride &&
        positions == s.row_pos + s.base + s.r0 + s.remap_rows &&
        picks == s.topk + size_t(s.base + s.r0 + s.remap_rows) * kIndexTopK &&
        w_start == s.w_start && win_span == s.layout.win_span && cr == s.cr &&
        dense == s.layout.dense && unpacked == s.map && overflow_map == idx_hi &&
        out == s.indices + s.remap_elements;
    if (!args_ok) {
        mock_fail("remap argument/order/offset mismatch");
        s.failed = true;
        return HM_ENGINE_E_HIP;
    }
    const size_t elems = size_t(batch.rows) * batch.stride;
    if (s.remap_elements + elems > s.indices_capacity) {
        mock_fail("remap exceeds attn_idx_batch capacity");
        s.failed = true;
        return HM_ENGINE_E_HIP;
    }
    if (s.fail_remap_at && s.remap_calls == s.fail_remap_at) {
        s.failed = true;
        return s.fail_remap_status;
    }
    for (uint32_t bi = 0; bi < batch.rows; ++bi) {
        if (positions[bi] != s.p0 + s.remap_rows + bi) {
            mock_fail("remap position value");
            s.failed = true;
            return HM_ENGINE_E_HIP;
        }
        for (uint32_t c = 0; c < batch.stride; ++c) {
            int32_t idx = split_kv_index(positions[bi], c, w_start, win_span, cr, dense,
                                         picks + size_t(bi) * kIndexTopK, unpacked, overflow_map);
            if (idx == kInvalidScale) {
                mock_fail("unexpected invalid scale in fixture data");
                s.failed = true;
                return HM_ENGINE_E_HIP;
            }
            out[size_t(bi) * batch.stride + c] = idx < 0 ? -1 : idx;
        }
    }
    s.remap_rows += batch.rows;
    s.remap_elements += uint32_t(elems);
    return HM_ENGINE_OK;
}

} // namespace hmrt::ops

namespace hm {

hm_status_t hm_sparse_mla_split(hm_context c, hm_attention p, attention_split side) {
    MockState &s = *g;
    if (s.failed) ++s.post_error_calls;
    ++s.attend_calls;
    s.events.push_back(3);
    const LongKvBatch exp(s.p0 + s.attend_rows, s.count - s.attend_rows, s.cr);
    const uint32_t *picks = s.topk + size_t(s.base + s.r0 + s.attend_rows) * kIndexTopK;
    const int32_t *idx_hi =
        reinterpret_cast<int32_t *>(s.tmp + size_t(s.layout.overflow) * kHeadDim);
    const bool args_ok =
        c.stream == s.ctx.stream && c.device_error == s.ctx.device_error &&
        p.q == reinterpret_cast<const hm_bf16 *>(
            s.q + size_t(s.r0 + s.attend_rows) * s.local_heads * kHeadDim) &&
        p.kv == reinterpret_cast<const hm_bf16 *>(s.bank) &&
        p.indices == s.indices + s.attend_elements &&
        p.positions == s.row_pos + s.base + s.r0 + s.attend_rows && p.sink == s.sink &&
        p.tree == nullptr && p.tree_start == 0 &&
        p.output == s.packed + size_t(s.r0 + s.attend_rows) * s.local_heads * kWindowBytes &&
        p.m == exp.rows && p.heads == s.local_heads && p.width == exp.stride &&
        p.n == s.layout.slots && p.layer == s.layer && p.gather == nullptr &&
        p.pages.data == nullptr && p.gather_bytes == 0 &&
        side.kv_hi == reinterpret_cast<const hm_bf16 *>(s.tmp) &&
        side.kv_split == s.layout.split && p.m > 0 && p.width > 0;
    if (!args_ok) {
        mock_fail("attention descriptor/lifetime mismatch");
        s.failed = true;
        return HM_HIP_ERROR;
    }
    if (s.fail_attend_at && s.attend_calls == s.fail_attend_at) {
        s.failed = true;
        return HM_HIP_ERROR;
    }
    for (uint32_t bi = 0; bi < exp.rows; ++bi) {
        if (p.positions[bi] != s.p0 + s.attend_rows + bi) {
            mock_fail("attention position value");
            s.failed = true;
            return HM_HIP_ERROR;
        }
        for (uint32_t col = 0; col < p.width; ++col) {
            int32_t expected = split_kv_index(p.positions[bi], col, s.w_start, s.layout.win_span,
                                              s.cr, s.layout.dense,
                                              picks + size_t(bi) * kIndexTopK, s.map, idx_hi);
            if (expected == kInvalidScale) expected = -1;
            const int32_t got = p.indices[size_t(bi) * p.width + col];
            if (got != expected) {
                mock_fail("stale/wrong index consumed");
                s.failed = true;
                return HM_HIP_ERROR;
            }
            if (hm::attention_index(p, bi, col) != got) {
                mock_fail("attention_index rejected fresh index");
                s.failed = true;
                return HM_HIP_ERROR;
            }
            if (got >= 0) {
                if (uint32_t(got) >= s.layout.slots) {
                    mock_fail("index outside n");
                    s.failed = true;
                    return HM_HIP_ERROR;
                }
                const hm_bf16 *row = hm::attention_row<true>(p.kv, side.kv_hi, side.kv_split, got);
                const uint16_t *want = uint32_t(got) < s.layout.split
                    ? s.bank + size_t(got) * kHeadDim
                    : s.tmp + size_t(uint32_t(got) - s.layout.split) * kHeadDim;
                if (row != reinterpret_cast<const hm_bf16 *>(want)) {
                    mock_fail("attention_row bank routing");
                    s.failed = true;
                    return HM_HIP_ERROR;
                }
                if (!check_row(row, s.gen, uint32_t(got))) {
                    mock_fail("row contents stale/wrong generation");
                    s.failed = true;
                    return HM_HIP_ERROR;
                }
            }
            ++s.cols_checked;
        }
    }
    s.attend_rows += exp.rows;
    s.attend_elements += exp.rows * exp.stride;
    return HM_OK;
}

} // namespace hm

// ---------------------------------------------------------------------------
// Fixture data and scenarios
// ---------------------------------------------------------------------------

static constexpr uint32_t kTestP0 = 327416; // exact 2x plan boundary for cnt=640
static constexpr uint32_t kTestCount = 640;
static constexpr uint32_t kTestCr = 2;
static constexpr uint32_t kTestBase = 32;
static constexpr uint32_t kTestR0 = 16;
static constexpr uint32_t kTestHeads = 16;
static constexpr uint32_t kGuard = 64;
static constexpr uint16_t kGuardU16 = 0xa55au;
static constexpr int32_t kGuardI32 = 0x5a5a5a5a;
static constexpr int32_t kStaleIndex = 768;

struct Buffers {
    SplitKvRun run{};
    std::vector<uint16_t> bank;
    std::vector<int32_t> map;
    std::vector<uint32_t> tmp32;
    std::vector<int32_t> indices;
    std::vector<uint32_t> row_pos;
    std::vector<uint32_t> topk;
    std::vector<uint16_t> q;
    std::vector<uint8_t> packed;
    std::vector<float> sink;
    std::vector<uint8_t> window;
    std::vector<uint8_t> pages;
    std::vector<uint32_t> table;
    uint32_t device_error = 0;
    MockState state{};
};

static SplitKvPlan make_plan(bool distributed, bool selected, bool prefill, bool aligned,
                             uint32_t p0, uint32_t count, uint32_t cr) {
    SplitKvRequest q{};
    q.p0 = p0;
    q.count = count;
    q.cr = cr;
    q.prefill = prefill;
    q.selected = selected;
    q.distributed = distributed;
    q.scratch_aligned = aligned;
    return split_kv_plan(q);
}

static void plan_checks() {
    const SplitKvPlan p = make_plan(false, false, true, true, kTestP0, kTestCount, kTestCr);
    CHECK(p.use);
    CHECK(p.layout.win_span == 767);
    CHECK(p.layout.dense == 163233);
    CHECK(p.layout.overflow == 795);
    CHECK(p.layout.split == kSoloKvWidth);
    CHECK(p.layout.slots == 164795);
    CHECK(size_t(p.layout.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) <= kTmpBf16Bytes);

    // Exact max tail boundary from split_kv_layout.
    constexpr uint32_t dense = kSoloKvWidth - 1u;
    constexpr uint32_t max_overflow = kTmpBf16Bytes / (size_t(kHeadDim) * 2u + sizeof(int32_t));
    CHECK(max_overflow == 65280u);
    const SplitKv ok = split_kv_layout(1, dense + max_overflow);
    CHECK(ok.usable() && ok.overflow == max_overflow && ok.split == kSoloKvWidth);
    const SplitKv over = split_kv_layout(1, dense + max_overflow + 1u);
    CHECK(!over.usable() && over.slots == 0);
    CHECK(!split_kv_layout(0, 1).usable());
    CHECK(!split_kv_layout(kSoloKvWidth + 1u, 1).usable());

    // Gate boundaries on the exact-2x shape.
    CHECK(!make_plan(false, true, true, true, kTestP0, kTestCount, kTestCr).use);
    CHECK(!make_plan(false, false, false, true, kTestP0, kTestCount, kTestCr).use);
    CHECK(!make_plan(false, false, true, false, kTestP0, kTestCount, kTestCr).use);
    CHECK(!make_plan(false, false, true, true, kTestP0, kTestCount, 1).use);
    CHECK(!make_plan(false, false, true, true, kTestP0, 0, kTestCr).use);
    CHECK(!make_plan(false, false, true, true, kTestP0, 1, kTestCr).use);
    CHECK(!make_plan(false, false, true, true, kTestP0, kAttnBatchRows + 1u, kTestCr).use);
    CHECK(!make_plan(false, false, true, true, UINT32_MAX - 10u, 20, kTestCr).use);
    const SplitKvPlan below =
        make_plan(false, false, true, true, kTestP0, kTestCount - 1u, kTestCr);
    CHECK(below.layout.usable() && !below.use);

    // Distributed scoring on the root must reject the plan; eligibility mirrors
    // index_queries for a root rank when distributed scoring is active.
    constexpr uint32_t dist_p0 = 409600u, dist_count = 1024u;
    constexpr uint32_t dist_groups = (dist_p0 + dist_count) / kTestCr;
    for (uint32_t rank = 0; rank < 3; ++rank) {
        CHECK(dist_idx::eligible(true, 3, rank, dist_count, dist_groups, false, false, true));
        const SplitKvPlan pd = make_plan(true, false, true, true, dist_p0, dist_count, kTestCr);
        CHECK(!pd.use && !pd.layout.usable());
    }
    CHECK(dist_idx::eligible(true, 2, 0, dist_count, dist_groups, false, false, true) == false);
    CHECK(dist_idx::eligible(true, 3, 3, dist_count, dist_groups, false, false, true) == false);
    CHECK(dist_idx::eligible(false, 3, 0, dist_count, dist_groups, false, false, true) == false);
    CHECK(dist_idx::eligible(true, 3, 0, dist_count, dist_groups, true, false, true) == false);
    CHECK(dist_idx::eligible(true, 3, 0, dist_count, dist_groups, false, true, true) == false);
    CHECK(dist_idx::eligible(true, 3, 0, 2, dist_groups, false, false, false) == false);
    CHECK(dist_idx::eligible(true, 3, 0, 3, dist_groups, false, false, true) == false);
    CHECK(dist_idx::eligible(true, 3, 0, dist_count, 32767, false, false, true) == false);
    const SplitKvPlan pd0 = make_plan(false, false, true, true, dist_p0, dist_count, kTestCr);
    CHECK(pd0.use);
    CHECK(pd0.layout.overflow == 42463);
    CHECK(size_t(pd0.layout.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) <= kTmpBf16Bytes);
}

static void init_buffers(Buffers &b) {
    const SplitKvPlan p = make_plan(false, false, true, true, kTestP0, kTestCount, kTestCr);
    CHECK(p.use);
    const SplitKv &L = p.layout;
    const size_t max_idx = size_t(kAttnBatchRows) * (kWindow + kIndexTopK);
    const size_t tail_words = size_t(L.overflow) * kHeadDim + size_t(L.overflow) * 2u;
    const size_t row_len = kTestBase + kTestR0 + kTestCount;

    b.bank.assign(size_t(L.split) * kHeadDim + kGuard, kGuardU16);
    b.map.assign(kSoloKvWidth + kGuard, kGuardI32);
    b.tmp32.assign((tail_words + kGuard + 1u) / 2u, uint32_t(kGuardU16) | (uint32_t(kGuardU16) << 16));
    b.indices.assign(max_idx + kGuard, kGuardI32);
    b.row_pos.assign(row_len, 0u);
    b.topk.assign(row_len * size_t(kIndexTopK), UINT32_MAX);
    b.q.assign(size_t(kTestR0 + kTestCount) * kTestHeads * kHeadDim, uint16_t(0x1234));
    b.packed.assign(size_t(kTestR0 + kTestCount) * kTestHeads * kWindowBytes, 0xa5);
    b.sink.assign(kTestHeads, 0.0f);
    b.window.assign(size_t(L.win_span) * kWindowBytes, 0u);
    b.pages.assign(16, 0u);
    b.table.assign(kPageTableStride, UINT32_MAX);

    for (uint32_t i = 0; i < kTestCount; ++i) {
        const uint32_t row = kTestBase + kTestR0 + i;
        b.row_pos[row] = kTestP0 + i;
        uint32_t *picks = b.topk.data() + size_t(row) * kIndexTopK;
        for (uint32_t t = 0; t < kIndexTopK; ++t) {
            // 256 dense groups (0..255) and 256 cued tail groups (dense..dense+399).
            picks[t] = t < 256u ? t : L.dense + ((t - 256u) % 400u);
        }
    }
    const uint32_t pos0 = kTestP0;
    const uint32_t min_avail = (pos0 + 1u) / 2u;
    CHECK(min_avail > L.dense + 399u);
    for (uint32_t r = 0; r < L.win_span; ++r)
        write_row(b.bank.data() + size_t(r) * kHeadDim, 0u, r);
    for (uint32_t j = 0; j < L.dense; ++j)
        write_row(b.bank.data() + size_t(L.win_span + j) * kHeadDim, 0u, L.win_span + j);

    MockState &s = b.state;
    s.window = b.window.data();
    s.pages = b.pages.data();
    s.table = b.table.data();
    s.page_count = 8u;
    s.source = 2u;
    s.bank = b.bank.data();
    s.tmp = reinterpret_cast<uint16_t *>(b.tmp32.data());
    s.map = b.map.data();
    s.indices = b.indices.data();
    s.bank_words = size_t(L.split) * kHeadDim + kGuard;
    s.tmp_words = tail_words + kGuard;
    s.tmp_used_words = tail_words;
    s.map_words = kSoloKvWidth + kGuard;
    s.indices_capacity = max_idx;
    s.indices_guard = max_idx + kGuard;
    s.row_pos = b.row_pos.data();
    s.topk = b.topk.data();
    s.q = b.q.data();
    s.sink = b.sink.data();
    s.packed = b.packed.data();
    s.p0 = kTestP0;
    s.count = kTestCount;
    s.cr = kTestCr;
    s.w_start = kTestP0 - uint32_t(kWindow - 1);
    s.layer = 14u;
    s.base = kTestBase;
    s.r0 = kTestR0;
    s.local_heads = kTestHeads;
    s.layout = L;
    s.ctx = hm_context{nullptr, &b.device_error};
    g = &s;

    b.run.ctx = s.ctx;
    b.run.layout = L;
    b.run.p0 = s.p0;
    b.run.count = s.count;
    b.run.cr = s.cr;
    b.run.w_start = s.w_start;
    b.run.layer = s.layer;
    b.run.source = s.source;
    b.run.base = s.base;
    b.run.r0 = s.r0;
    b.run.local_heads = s.local_heads;
    b.run.window_tmp = b.window.data();
    b.run.pages = b.pages.data();
    b.run.table = b.table.data();
    b.run.page_count = s.page_count;
    b.run.bank = b.bank.data();
    b.run.map = b.map.data();
    b.run.attn_idx_batch = b.indices.data();
    b.run.tmp_bf16 = reinterpret_cast<uint16_t *>(b.tmp32.data());
    b.run.row_pos_dev = b.row_pos.data();
    b.run.topk_pos = b.topk.data();
    b.run.q_buf = b.q.data();
    b.run.sink = b.sink.data();
    b.run.attn_packed = b.packed.data();
}

static void reset_run(MockState &s) {
    s.build_calls = s.remap_calls = s.attend_calls = 0;
    s.fail_build_at = s.fail_remap_at = s.fail_attend_at = 0;
    s.fail_build_status = s.fail_remap_status = HM_ENGINE_OK;
    s.failed = false;
    s.post_error_calls = 0;
    s.remap_rows = s.remap_elements = 0;
    s.attend_rows = s.attend_elements = 0;
    s.cols_checked = 0;
    s.events.clear();
}

static void poison_run(Buffers &b) {
    MockState &s = b.state;
    std::fill(b.indices.begin(), b.indices.begin() + s.indices_capacity, kStaleIndex);
    for (size_t i = s.indices_capacity; i < b.indices.size(); ++i) b.indices[i] = kGuardI32;
    for (size_t i = 0; i < s.map_words; ++i) s.map[i] = i < kSoloKvWidth ? -777 : kGuardI32;
    for (size_t i = 0; i < s.tmp_words; ++i) s.tmp[i] = kGuardU16;
    for (size_t i = s.bank_words - kGuard; i < s.bank_words; ++i) b.bank[i] = kGuardU16;
}

static void check_guards_and_rewrite(const Buffers &b, bool require_rewrite) {
    const MockState &s = b.state;
    for (size_t i = s.bank_words - kGuard; i < s.bank_words; ++i) CHECK(b.bank[i] == kGuardU16);
    for (size_t i = s.map_words - kGuard; i < s.map_words; ++i) CHECK(b.map[i] == kGuardI32);
    for (size_t i = s.tmp_used_words; i < s.tmp_words; ++i) CHECK(s.tmp[i] == kGuardU16);
    for (size_t i = s.indices_capacity; i < s.indices_guard; ++i) CHECK(b.indices[i] == kGuardI32);
    if (!require_rewrite) return;
    const SplitKv &L = s.layout;
    CHECK(L.split == kSoloKvWidth);
    for (uint32_t slot = 0; slot < L.split; ++slot) {
        CHECK(check_row(b.bank.data() + size_t(slot) * kHeadDim, s.gen, slot));
        CHECK(s.map[slot] == int32_t(slot));
    }
    const int32_t *idx_hi = reinterpret_cast<int32_t *>(s.tmp + size_t(L.overflow) * kHeadDim);
    for (uint32_t o = 0; o < L.overflow; ++o) {
        CHECK(check_row(s.tmp + size_t(o) * kHeadDim, s.gen, L.split + o));
        CHECK(idx_hi[o] == int32_t(L.split + o));
    }
}

static int expected_chunks(const SplitKvRun &r) {
    int n = 0;
    for (uint32_t off = 0; off < r.count;) {
        const LongKvBatch batch(r.p0 + off, r.count - off, r.cr);
        ++n;
        off += batch.rows;
    }
    return n;
}

static void expect_events(const MockState &s, int chunks, bool expect_attend) {
    std::vector<int> want;
    want.push_back(1);
    for (int i = 0; i < chunks; ++i) want.push_back(2);
    if (expect_attend)
        for (int i = 0; i < chunks; ++i) want.push_back(3);
    CHECK(s.events == want);
}

static void scenario_success_and_lifetime(Buffers &b) {
    MockState &s = b.state;
    const int chunks = expected_chunks(b.run);
    CHECK(chunks == 10);
    for (int cycle = 0; cycle < 2; ++cycle) {
        poison_run(b);
        reset_run(s);
        s.gen = uint32_t(cycle + 1);
        b.run.layout = s.layout;
        const hm_engine_status_t st = b.run.run();
        CHECK(st == HM_ENGINE_OK);
        CHECK(s.build_calls == 1);
        CHECK(s.remap_calls == chunks);
        CHECK(s.attend_calls == chunks);
        CHECK(s.post_error_calls == 0);
        CHECK(s.remap_elements == kTestCount * 640u);
        CHECK(s.attend_elements == kTestCount * 640u);
        CHECK(s.cols_checked == kTestCount * 640u);
        expect_events(s, chunks, true);
        check_guards_and_rewrite(b, true);
        // Exact lifetime: idx_hi begins after overflow*kHeadDim u16 elements and
        // all consumers have run; overwriting the scratch now cannot reach them.
        CHECK(s.build_calls + s.remap_calls + s.attend_calls == 1 + 2 * chunks);
        std::fill(b.tmp32.begin(), b.tmp32.end(), 0xdeadbeefu);
        CHECK(s.attend_calls == chunks);
    }
}

static void scenario_build_failure(Buffers &b, hm_engine_status_t injected) {
    MockState &s = b.state;
    poison_run(b);
    reset_run(s);
    s.gen = 9u;
    s.fail_build_at = 1;
    s.fail_build_status = injected;
    // Sentinel values prove a failed build mutates no scratch and launches no consumer.
    b.bank[0] = 0x1111u;
    b.map[0] = -1234;
    s.tmp[0] = 0x2222u;
    const int before_remap = s.remap_calls, before_attend = s.attend_calls;
    const hm_engine_status_t st = b.run.run();
    CHECK(st == injected);
    CHECK(s.build_calls == 1);
    CHECK(s.remap_calls == before_remap && s.remap_calls == 0);
    CHECK(s.attend_calls == before_attend && s.attend_calls == 0);
    CHECK(s.post_error_calls == 0);
    CHECK(b.bank[0] == 0x1111u && b.map[0] == -1234 && s.tmp[0] == 0x2222u);
    CHECK(s.events.size() == 1 && s.events[0] == 1);
    check_guards_and_rewrite(b, false);
}

static void scenario_remap_failure(Buffers &b, int fail_at, hm_engine_status_t injected) {
    MockState &s = b.state;
    const int chunks = expected_chunks(b.run);
    CHECK(fail_at >= 1 && fail_at <= chunks);
    poison_run(b);
    reset_run(s);
    s.gen = 10u;
    s.fail_remap_at = fail_at;
    s.fail_remap_status = injected;
    const hm_engine_status_t st = b.run.run();
    CHECK(st == injected);
    CHECK(s.build_calls == 1);
    CHECK(s.remap_calls == fail_at);
    // Whole-batch preparation is status-checked before the first consumer.
    CHECK(s.attend_calls == 0);
    CHECK(s.attend_rows == 0 && s.attend_elements == 0);
    CHECK(s.post_error_calls == 0);
    std::vector<int> want;
    want.push_back(1);
    for (int i = 0; i < fail_at; ++i) want.push_back(2);
    CHECK(s.events == want);
    check_guards_and_rewrite(b, false);
}

static void scenario_attention_failure(Buffers &b, int fail_at) {
    MockState &s = b.state;
    const int chunks = expected_chunks(b.run);
    CHECK(fail_at >= 1 && fail_at <= chunks);
    poison_run(b);
    reset_run(s);
    s.gen = 11u;
    s.fail_attend_at = fail_at;
    const hm_engine_status_t st = b.run.run();
    CHECK(st == HM_ENGINE_E_HIP);
    CHECK(s.build_calls == 1);
    CHECK(s.remap_calls == chunks);
    CHECK(s.attend_calls == fail_at);
    CHECK(s.post_error_calls == 0);
    std::vector<int> want;
    want.push_back(1);
    for (int i = 0; i < chunks; ++i) want.push_back(2);
    for (int i = 0; i < fail_at; ++i) want.push_back(3);
    CHECK(s.events == want);
    check_guards_and_rewrite(b, false);
}

static void scenario_invalid_runs(Buffers &b) {
    MockState &s = b.state;
    reset_run(s);
    SplitKvRun bad{};
    g = &s;
    CHECK(bad.run() == HM_ENGINE_E_INVALID);
    bad.layout = s.layout;
    bad.count = 0;
    CHECK(bad.run() == HM_ENGINE_E_INVALID);
    bad.count = kAttnBatchRows + 1u;
    CHECK(bad.run() == HM_ENGINE_E_INVALID);
    bad.count = 1;
    SplitKv bad_layout = s.layout;
    bad_layout.overflow = 0;
    bad.layout = bad_layout;
    CHECK(bad.run() == HM_ENGINE_E_INVALID);
    CHECK(s.build_calls == 0 && s.remap_calls == 0 && s.attend_calls == 0);
    CHECK(s.events.empty());
    g = &s;
}

int main() {
    plan_checks();
    Buffers b;
    init_buffers(b);
    CHECK(g != nullptr);
    scenario_invalid_runs(b);
    scenario_success_and_lifetime(b);
    scenario_build_failure(b, HM_ENGINE_E_HIP);
    scenario_build_failure(b, HM_ENGINE_E_INVALID);
    scenario_remap_failure(b, 1, HM_ENGINE_E_HIP);
    scenario_remap_failure(b, 1, HM_ENGINE_E_INVALID);
    scenario_remap_failure(b, 2, HM_ENGINE_E_HIP);
    scenario_remap_failure(b, 10, HM_ENGINE_E_HIP);
    scenario_attention_failure(b, 1);
    scenario_attention_failure(b, 2);
    // Reuse after error still rewrites the whole scratch and consumes fresh rows.
    scenario_success_and_lifetime(b);
    std::printf("RESULT checks=%d fails=%d %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
