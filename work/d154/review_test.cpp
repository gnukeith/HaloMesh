// d154 blind CPU harness for mc6 split prefill latent rows.
// Calls actual candidate hmrt::ops split plan/layout/index + LongKvBatch,
// hm::attention_row, and models k_attn_kv_split_build / k_attn_kv_build_batch
// + k_split_kv_indices field-for-field on CPU.
#include "runtime_internal.hpp"
#include "pages.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

using namespace hmrt;
using namespace hmrt::ops;

static int fails = 0, checks = 0;
#define CHECK(cond, fmt, ...) do { ++checks; if (!(cond)) { ++fails; \
    std::printf("FAIL %s:%d " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } } while (0)

static uint32_t hash32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

// Logical key identity read by attention at a [row,col].
struct Ref {
    int32_t kind; // -1 skip, -2 reject, 0 window slot, 1 latent group
    uint32_t val;
    bool operator==(const Ref &o) const { return kind == o.kind && (kind < 0 || val == o.val); }
    bool operator!=(const Ref &o) const { return !(*this == o); }
};
static Ref skip() { return {-1, 0}; }
static Ref reject() { return {-2, 0}; }
static Ref win(uint32_t p) { return {0, p}; }
static Ref grp(uint32_t g) { return {1, g}; }

// Synthetic paged latent store: same mapping as gather_latent / k_attn_kv_build_batch.
struct Store {
    static constexpr uint32_t kPageCount = 4096;
    uint32_t source = HM_SOURCE_2;
    std::vector<uint32_t> table;
    Store() : table(kPageTableStride, UINT32_MAX) {
        for (uint32_t l = 0; l < kPageTableStride; ++l) {
            if (l % 37 == 0) table[l] = UINT32_MAX;          // absent (>= page_count)
            else if (l % 53 == 0) table[l] = kPageCount + 7; // out of range
            else table[l] = hash32(l * 2654435761u + 9u) % kPageCount;
        }
    }
    // 0 = good, -1 = missing page, -2 = invalid latent scale
    int status(uint32_t g) const {
        uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
        uint32_t rows_per_page = kWindow / ratio; // 64 for cr=2 sources
        uint32_t logical = g / rows_per_page;
        uint32_t page = logical < kPageTableStride ? table[logical] : UINT32_MAX;
        if (page >= kPageCount) return -1;
        uint32_t rp = 64u * source + g % rows_per_page;
        // deterministic malformed-scale groups (~1/97)
        if (hash32(page * 131u + rp * 17u + g * 3u) % 97u == 0) return -2;
        return 0;
    }
    Ref expect_group(uint32_t g) const {
        int s = status(g);
        return s == 0 ? grp(g) : (s == -1 ? skip() : reject());
    }
};

struct PicksSet {
    std::string name;
    std::vector<uint32_t> flat; // rows * kIndexTopK
    const uint32_t *row(uint32_t r) const { return flat.data() + size_t(r) * kIndexTopK; }
};


// Build topk for all rows [p0,p0+count) matching per-row causal length.
static PicksSet make_picks(const std::string &name, uint32_t p0, uint32_t count, uint32_t dense) {
    PicksSet ps{name, std::vector<uint32_t>(size_t(count) * kIndexTopK, UINT32_MAX)};
    for (uint32_t r = 0; r < count; ++r) {
        uint32_t pos = p0 + r;
        uint32_t avail = (pos + 1) / 2;
        uint32_t len = std::min<uint32_t>(avail, kIndexTopK);
        uint32_t *d = &ps.flat[size_t(r) * kIndexTopK];
        if (name == "identity") {
            for (uint32_t t = 0; t < len; ++t) d[t] = t;
        } else if (name == "reverse") {
            for (uint32_t t = 0; t < len; ++t) d[t] = len - 1 - t;
        } else if (name == "boundary") {
            std::vector<uint32_t> b{0, len ? len - 1 : 0, dense - 1, dense, dense + 1,
                                    avail ? avail - 1 : 0};
            for (uint32_t t = 0; t < len; ++t) d[t] = b[t % b.size()] < avail ? b[t % b.size()] : 0;
        } else if (name == "dup_random") {
            uint32_t s = hash32(pos * 747796405u + 1u);
            for (uint32_t t = 0; t < len; ++t) {
                s = hash32(s + t * 2891336453u);
                d[t] = s % len;
            }
        } else if (name == "future_bad") {
            for (uint32_t t = 0; t < len; ++t) d[t] = t;
            // valid causal otherwise, last 8 slots point to next not-yet-complete group(s)
            uint32_t from = len > 8 ? len - 8 : 0;
            for (uint32_t t = from; t < len; ++t) d[t] = avail + (t - from);
        } else if (name == "future_exact") {
            for (uint32_t t = 0; t < len; ++t) d[t] = t;
            uint32_t from = len > 8 ? len - 8 : 0;
            for (uint32_t t = from; t < len; ++t) d[t] = avail + (t - from);
        } else if (name == "invalid_picks") {
            // negative / UINT32_MAX / huge future in slots that exist
            for (uint32_t t = 0; t < len; ++t) d[t] = t;
            if (len > 0) d[0] = UINT32_MAX;
            if (len > 1) d[1] = 0x80000000u;
        }
    }
    return ps;
}

static Ref split_resolve(int32_t idx, const SplitKv &L, uint32_t w_start,
                         const std::vector<int32_t> &map, const std::vector<int32_t> &idx_hi) {
    if (idx == kInvalidScale) return reject();
    if (idx < 0) return skip();
    uint32_t u = uint32_t(idx);
    if (u < L.win_span) return win(w_start + u);
    if (u < L.split) {
        uint32_t g = u - L.win_span;
        // actual map entry written by build must resolve to this row
        if (map[L.win_span + g] != int32_t(u)) return {-99, g};
        return grp(g);
    }
    uint32_t o = u - L.split;
    if (o >= L.overflow) return {-98, o};
    if (idx_hi[o] != int32_t(u)) return {-97, o};
    return grp(L.dense + o);
}

struct SplitBuild {
    SplitKv L;
    std::vector<int32_t> map, idx_hi;
    void build(const Store &st) {
        map.assign(kSoloKvWidth, -777);
        idx_hi.assign(L.overflow, -777);
        for (uint32_t r = 0; r < L.win_span; ++r) map[r] = int32_t(r);
        for (uint32_t j = 0; j < L.dense; ++j) {
            int s = st.status(j);
            map[L.win_span + j] = s == 0 ? int32_t(L.win_span + j) : (s == -1 ? -1 : -2);
        }
        for (uint32_t o = 0; o < L.overflow; ++o) {
            int s = st.status(L.dense + o);
            idx_hi[o] = s == 0 ? int32_t(L.split + o) : (s == -1 ? -1 : -2);
        }
    }
};

// Full column-by-column differential over a run, exactly mirroring host launch loop.
struct DiffStats { uint64_t cols = 0, bad = 0, win = 0, group = 0, skip = 0, rej = 0; };

static DiffStats diff_run(uint32_t p0, uint32_t count, const Store &st, const PicksSet &ps,
                          const SplitKvPlan &plan, bool split_null_picks = false,
                          bool stop_on_bad = false) {
    DiffStats ds;
    uint32_t cr = 2;
    uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
    SplitBuild sb; sb.L = plan.layout; sb.build(st);
    const SplitKv &L = plan.layout;
    // sanity: build arrays in-bounds/unique
    CHECK(L.win_span + L.dense + L.overflow == L.slots, "grid sum");
    for (uint32_t off = 0; off < count;) {
        LongKvBatch B(p0 + off, count - off, cr);
        for (uint32_t bi = 0; bi < B.rows; ++bi) {
            uint32_t row = off + bi;
            uint32_t pos = p0 + row;
            const uint32_t *prow = ps.row(row);
            auto rowB = B.row(bi);
            int32_t *baseline_idx = nullptr; (void)baseline_idx;
            for (uint32_t c = 0; c < B.stride; ++c) {
                ++ds.cols;
                // ---- baseline per-batch k_attn_kv_build_batch + attention index ----
                Ref base;
                if (c < rowB.windows) {
                    base = win(B.window_start + rowB.window + c);
                } else if (c >= rowB.windows + B.max_picks) {
                    base = skip();
                } else {
                    uint32_t t = c - rowB.windows;
                    if (t >= rowB.picks) base = skip();
                    else {
                        int32_t gi = int32_t(prow[t]); // kernel reads int32_t topk
                        if (gi < 0) base = skip();
                        else base = st.expect_group(uint32_t(gi));
                    }
                }
                // ---- split route: split_kv_indices + attention_row ----
                int32_t idx = split_kv_index(pos, c, w_start, L.win_span, cr, L.dense,
                                             split_null_picks ? nullptr : prow,
                                             sb.map.data(), sb.idx_hi.data());
                // kernel maps -2 -> device error + -1; preserve reject kind
                Ref sp = split_resolve(idx, L, w_start, sb.map, sb.idx_hi);
                // split output also flags -2 before storing -1
                if (split_null_picks) {
                    uint32_t avail = (pos + 1) / 2;
                    uint32_t len = std::min<uint32_t>(avail, kIndexTopK);
                    Ref idbase;
                    if (c < rowB.windows) idbase = win(B.window_start + rowB.window + c);
                    else if (c >= rowB.windows + B.max_picks) idbase = skip();
                    else {
                        uint32_t t = c - rowB.windows;
                        if (t >= rowB.picks) idbase = skip();
                        else idbase = (t < len ? st.expect_group(t) : skip());
                    }
                    base = idbase;
                }
                ++(base.kind == 0 ? ds.win : base.kind == 1 ? ds.group : base.kind == -1 ? ds.skip : ds.rej);
                if (base != sp) {
                    ++ds.bad;
                    if (stop_on_bad && ds.bad <= 5)
                        std::printf("  diff row=%u col=%u base(%d,%u) split(%d,%u)\n",
                                    row, c, base.kind, base.val, sp.kind, sp.val);
                }
                // bounds of split output actually read by attention
                if (idx >= 0) CHECK(uint32_t(idx) < L.slots, "out idx %d < slots %u", idx, L.slots);
                if (idx >= int32_t(L.win_span) && idx < int32_t(L.split))
                    CHECK(uint32_t(idx) - L.win_span < L.dense, "dense bound");
                if (idx >= int32_t(L.split))
                    CHECK(uint32_t(idx) - L.split < L.overflow, "overflow bound");
            }
        }
        off += B.rows;
    }
    // idx_hi byte layout check
    uint32_t bytes = L.overflow * (kHeadDim * 2u + sizeof(int32_t));
    CHECK(bytes <= kTmpBf16Bytes, "tail bytes");
    CHECK((size_t(L.overflow) * kHeadDim * 2u) % 4u == 0, "idx_hi aligned");
    return ds;
}

static uint64_t ref_batch_rows(uint32_t p0, uint32_t count, uint32_t cr) {
    uint64_t r = 0;
    for (uint32_t off = 0; off < count;) {
        LongKvBatch b(p0 + off, count - off, cr);
        r += uint64_t(b.rows) * b.max_picks + b.span;
        off += b.rows;
    }
    return r;
}

static SplitKvPlan req_plan(uint32_t p0, uint32_t count, uint32_t cr = 2, bool prefill = true,
                            bool selected = false, bool graph = false, bool multi = false,
                            bool distributed = false, bool aligned = true) {
    SplitKvRequest q{};
    q.p0 = p0; q.count = count; q.cr = cr; q.prefill = prefill; q.selected = selected;
    q.graph = graph; q.multi = multi; q.distributed = distributed; q.scratch_aligned = aligned;
    return split_kv_plan(q);
}

static bool default_selected(uint32_t count, bool stable = true) {
    return stable && uint64_t(count) * uint64_t(kWindow + kIndexTopK) <= kSoloKvWidth;
}

static void test_plan_flags_and_scan() {
    std::printf("[plan] flags/invalid + scan\n");
    // 1) Each exclusion flag alone kills a known-good use shape.
    uint32_t gp = 0, gc = 0; bool found = false;
    for (uint32_t c : {512u, 640u, 768u, 1024u, 2048u, 4096u}) {
        for (uint32_t p = 320000; p <= 460000; p += 1000) {
            auto pl = req_plan(p, c);
            if (pl.use) { gp = p; gc = c; found = true; break; }
        }
        if (found) break;
    }
    CHECK(found, "found default use shape");
    std::printf("  good shape p0=%u count=%u split=%llu batch=%llu\n", gp, gc,
                (unsigned long long)req_plan(gp, gc).split_rows,
                (unsigned long long)req_plan(gp, gc).batch_rows);
    for (int f = 0; f < 7; ++f) {
        SplitKvPlan r = req_plan(gp, gc, f == 6 ? 1 : 2, f != 3, f == 1, f == 0, f == 2,
                                 f == 4, f != 5);
        // map order: graph=0,multi=2,distributed=4,selected=1,prefill=3,aligned=5,cr=6
        CHECK(!r.use && r.layout.slots == 0 && r.batch_rows == 0 && r.split_rows == 0,
              "flag reject %d", f);
    }
    // Bad count/p0/cr/alignment
    CHECK(!req_plan(0, 0).use && !req_plan(0, 1).use && !req_plan(0, kAttnBatchRows + 1).use,
          "count range");
    CHECK(!req_plan(HM_CONTEXT_MAX - 2 + 1, 2).use, "p0+count > max");
    CHECK(!req_plan(HM_CONTEXT_MAX - 2, 2).use, "p0+count == max still rejected by layout mem");
    CHECK(!req_plan(gp, gc, 1).use && !req_plan(gp, gc, 0).use, "cr must be 2");
    CHECK(!req_plan(gp, gc, 2, true, false, false, false, false, false).use, "alignment reject");

    // 2) Scan shapes: invariants/bounds/exact gate/batch_rows; count boundaries.
    uint64_t plans = 0, uses = 0, eq_gate = 0, layouts_usable_unused = 0;
    const uint32_t counts[] = {2,3,63,64,65,126,127,128,129,255,256,257,300,511,512,513,
                               639,640,641,768,1024,2048,4095,4096};
    for (uint32_t c : counts) {
        std::vector<uint32_t> ps = {0,1,126,127,128,129,1024,200000};
        for (uint32_t p = 310000; p <= 470000; p += 497) ps.push_back(p);
        for (uint32_t p : {HM_CONTEXT_MAX - c, HM_CONTEXT_MAX - c - 1}) ps.push_back(p);
        // add exact long-context chunk positions
        ps.push_back(327168); ps.push_back(405504); ps.push_back(409600 - (c <= 4096 ? c : 0));
        for (uint32_t p : ps) {
            if (p > HM_CONTEXT_MAX - c) continue;
            bool sel = default_selected(c);
            auto r = req_plan(p, c, 2, true, sel);
            ++plans;
            if (!r.use) {
                if (r.layout.usable()) {
                    ++layouts_usable_unused;
                    CHECK(r.split_rows * 2 > r.batch_rows, "unused usable fails gate");
                    CHECK(r.batch_rows == ref_batch_rows(p, c, 2), "unused batch_rows");
                    CHECK(r.split_rows == uint64_t(r.layout.win_span) +
                          (uint64_t(p + c) / 2), "unused split_rows");
                    CHECK(size_t(r.layout.overflow) * (size_t(kHeadDim) * 2u + 4u) <=
                          kTmpBf16Bytes, "unused tail memory");
                } else {
                    CHECK(r.split_rows == 0 && r.batch_rows == 0, "unused no row counts");
                    if (r.layout.slots == 0)
                        CHECK(r.layout.win_span == 0 && r.layout.dense == 0 &&
                              r.layout.split == 0 && r.layout.overflow == 0, "mem-rejected zero");
                    else
                        CHECK(r.layout.overflow == 0, "unusable layout must be zero-overflow");
                }
                continue;
            }
            ++uses;
            CHECK(p + c <= HM_CONTEXT_MAX, "range");
            uint32_t w_end = p + c - 1;
            uint32_t w_start = p >= uint32_t(kWindow - 1) ? p - uint32_t(kWindow - 1) : 0;
            uint32_t win = w_end - w_start + 1;
            uint32_t nrun = (w_end + 1) / 2;
            uint64_t batch = ref_batch_rows(p, c, 2);
            CHECK(r.layout.win_span == win, "win_span");
            CHECK(r.layout.slots == win + nrun, "slots");
            CHECK(r.layout.dense == std::min<uint32_t>(nrun, kSoloKvWidth - win), "dense");
            CHECK(r.layout.overflow == nrun - r.layout.dense, "overflow");
            CHECK(r.layout.overflow > 0, "overflow>0");
            CHECK(r.layout.split == win + r.layout.dense, "split");
            CHECK(r.layout.split <= kSoloKvWidth, "bank/map capacity");
            CHECK(r.layout.win_span + r.layout.dense <= kSoloKvWidth, "bank rows");
            CHECK(r.layout.split + r.layout.overflow == r.layout.slots, "split+ovf slots");
            CHECK(r.batch_rows == batch, "batch_rows exact");
            CHECK(r.split_rows == uint64_t(win) + nrun, "split_rows exact");
            CHECK(r.split_rows * 2 <= r.batch_rows, "gain gate");
            CHECK(size_t(r.layout.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) <=
                  kTmpBf16Bytes, "tail memory");
            CHECK(win + nrun > uint64_t(kSoloKvWidth), "window_tmp forced built");
            CHECK(!sel, "default selected excludes split");
            if (r.split_rows * 2 == r.batch_rows) ++eq_gate;
            // layout usable on reject only via gate
            auto lay = split_kv_layout(win, nrun);
            CHECK(lay.usable() && lay.overflow == r.layout.overflow, "layout consistent");
        }
    }
    CHECK(uses > 100 && layouts_usable_unused > 0, "scan coverage uses=%llu unused=%llu",
          (unsigned long long)uses, (unsigned long long)layouts_usable_unused);
    std::printf("  plans=%llu uses=%llu usable_but_gated=%llu exact_gate_eq=%llu\n",
                (unsigned long long)plans, (unsigned long long)uses,
                (unsigned long long)layouts_usable_unused, (unsigned long long)eq_gate);

    // 3) Exact layout memory / invalid boundary.
    const size_t per = size_t(kHeadDim) * 2u + sizeof(int32_t); // 1028
    const uint32_t maxfit = uint32_t(kTmpBf16Bytes / per);
    CHECK(maxfit == 65280, "maxfit expected 65280 got %u", maxfit);
    uint32_t win0 = 100, dense0 = kSoloKvWidth - win0;
    auto at = split_kv_layout(win0, dense0 + maxfit);
    CHECK(at.usable() && at.overflow == maxfit, "maxfit fits");
    CHECK(size_t(at.overflow) * per <= kTmpBf16Bytes &&
          size_t(at.overflow) * per + per > kTmpBf16Bytes, "exact byte edge");
    CHECK((size_t(at.overflow) * kHeadDim * 2u) % 4u == 0, "idx_hi 4-aligned");
    auto over = split_kv_layout(win0, dense0 + maxfit + 1);
    CHECK(!over.usable() && over.slots == 0 && over.overflow == 0, "maxfit+1 rejected cleanly");
    auto z1 = split_kv_layout(0, 10);
    auto z2 = split_kv_layout(kSoloKvWidth + 1, 10);
    auto z3 = split_kv_layout(1, UINT32_MAX);
    auto z4 = split_kv_layout(kSoloKvWidth, 5); // dense 0, overflow 5 (usable)
    CHECK(!z1.usable() && z1.slots == 0, "win0");
    CHECK(!z2.usable() && z2.slots == 0, "win>solo");
    CHECK(!z3.usable() && z3.slots == 0, "win+nrun wrap");
    CHECK(z4.usable() && z4.dense == 0 && z4.overflow == 5 && z4.split == kSoloKvWidth,
          "dense0 layout");

    // 4) Negative controls for the plan/layout predicates.
    uint64_t mut_gain_diff = 0, mut_mem_diff = 0, mut_sel_diff = 0, mut_pref_diff = 0,
             mut_align_diff = 0, mut_strict_diff = 0;
    for (uint32_t c : {256u, 300u, 511u, 512u, 513u, 640u, 1024u, 2048u, 4096u}) {
        for (uint32_t p = 320000; p <= 466000; p += 211) {
            auto r = req_plan(p, c);
            uint32_t w_end = p + c - 1;
            uint32_t w_start = p >= uint32_t(kWindow - 1) ? p - uint32_t(kWindow - 1) : 0;
            uint32_t win = w_end - w_start + 1, nrun = (w_end + 1) / 2;
            uint64_t br = ref_batch_rows(p, c, 2);
            uint64_t sr = uint64_t(win) + nrun;
            uint32_t dense_raw = std::min<uint32_t>(nrun, kSoloKvWidth - win);
            uint32_t ovf_raw = nrun - dense_raw;
            if (!ovf_raw) continue;
            bool use3 = sr * 3 <= br;
            if (r.use && !use3) ++mut_gain_diff;
            if (r.use && sr * 2 == br) ++mut_strict_diff;
            if (!r.use && sr * 2 == br) ++mut_strict_diff;
            const uint32_t fit_kvonly = uint32_t(kTmpBf16Bytes / (size_t(kHeadDim) * 2u));
            if (ovf_raw <= fit_kvonly && size_t(ovf_raw) * per > kTmpBf16Bytes) ++mut_mem_diff;
            bool strict_bad = (sr * 2 == br) ? !r.use : false; // candidate must use on exact 2x
            if (strict_bad) ++mut_strict_diff;
            auto rs = req_plan(p, c, 2, true, true);
            if (rs.use != r.use) ++mut_sel_diff; // selected true must suppress
            auto rp = req_plan(p, c, 2, false, false);
            if (rp.use != r.use) ++mut_pref_diff;
            auto ra = req_plan(p, c, 2, true, false, false, false, false, false);
            if (ra.use != r.use) ++mut_align_diff;
        }
    }
    // Explicit exact-2x equality point (count=640 multiple of 64): strict < mutant must differ.
    {
        uint32_t c = 640, p = 327416;
        uint64_t br = ref_batch_rows(p, c, 2);
        uint32_t win = c + 127, nrun = (p + c) / 2;
        CHECK(uint64_t(win + nrun) * 2 == br, "constructed equality %llu vs %llu",
              (unsigned long long)(uint64_t(win + nrun) * 2), (unsigned long long)br);
        auto r = req_plan(p, c, 2, true, default_selected(c));
        CHECK(r.use, "<= gate uses exact 2x");
        if (r.use) ++mut_strict_diff;
    }
    CHECK(mut_strict_diff > 0, "mut strict < caught=%llu", (unsigned long long)mut_strict_diff);
    CHECK(mut_gain_diff > 0, "mut 3x gate discriminated=%llu", (unsigned long long)mut_gain_diff);
    CHECK(mut_mem_diff > 0, "mut kv-only memory bound discriminated=%llu", (unsigned long long)mut_mem_diff);
    CHECK(mut_sel_diff > 0, "mut selected allowed discriminated=%llu", (unsigned long long)mut_sel_diff);
    CHECK(mut_pref_diff > 0, "mut prefill ignored discriminated=%llu", (unsigned long long)mut_pref_diff);
    CHECK(mut_align_diff > 0, "mut align ignored discriminated=%llu", (unsigned long long)mut_align_diff);
    std::printf("  negative plan mutants caught: gain3=%llu mem1024=%llu selected=%llu prefill=%llu align=%llu strict_eq=%llu\n",
                (unsigned long long)mut_gain_diff, (unsigned long long)mut_mem_diff,
                (unsigned long long)mut_sel_diff, (unsigned long long)mut_pref_diff,
                (unsigned long long)mut_align_diff, (unsigned long long)mut_strict_diff);
}

static void test_build_index_diff() {
    std::printf("[diff] build+index+row identity vs per-batch\n");
    Store st;
    // Representative active shapes: start of use ~327k, target 409600, near max coverage ~446k, 2048/4096 chunks.
    struct Case { uint32_t p0, count; };
    std::vector<Case> cases = {
        {327168, 512}, {327168, 1024}, {328000, 2048}, {330000, 4096},
        {405504, 4096}, {409600, 640}, {400000, 1024}, {440000, 1024},
        {446000, 4096}, {450000, 256}, {200000, 2}, {0, 16}, {120, 64}, {127, 129},
    };
    uint64_t total_cols = 0, run_diff_zero = 0;
    for (uint32_t c : {512u, 640u, 1024u, 2048u, 4096u}) {
        for (uint32_t p : {327168u, 330000u, 360000u, 405504u, 409600u, 430000u, 446000u}) {
            auto pl = req_plan(p, c, 2, true, default_selected(c));
            if (pl.use) cases.push_back({p, c});
        }
    }
    for (const auto &cs : cases) {
        uint32_t p0 = cs.p0, cnt = cs.count;
        auto pl = req_plan(p0, cnt, 2, true, default_selected(cnt));
        if (!pl.use) continue;
        uint32_t dense = pl.layout.dense;
        uint32_t w_end = p0 + cnt - 1, w_start = p0 >= 127 ? p0 - 127 : 0;
        uint32_t win = w_end - w_start + 1;
        for (const char *nm : {"identity", "reverse", "boundary", "dup_random", "invalid_picks"}) {
            auto ps = make_picks(nm, p0, cnt, dense);
            auto ds = diff_run(p0, cnt, st, ps, pl, false, true);
            CHECK(ds.bad == 0, "diff %s p0=%u cnt=%u bad=%llu/%llu", nm, p0, cnt,
                  (unsigned long long)ds.bad, (unsigned long long)ds.cols);
            total_cols += ds.cols;
            if (ds.bad == 0) ++run_diff_zero;
        }
        // nullptr-picks identity path equals identity topk
        auto idp = make_picks("identity", p0, cnt, dense);
        auto d0 = diff_run(p0, cnt, st, idp, pl, true);
        CHECK(d0.bad == 0, "null-picks identity p0=%u cnt=%u bad=%llu", p0, cnt,
              (unsigned long long)d0.bad);
        // Intentional divergence only for invalid future pick: must be caught
        auto fut = make_picks("future_bad", p0, cnt, dense);
        auto df = diff_run(p0, cnt, st, fut, pl, false, false);
        CHECK(df.bad > 0, "future pick divergence absent p0=%u cnt=%u", p0, cnt);
        // if future pick fell on a missing/malformed group, retry bad_future offset good group
        if (df.bad == 0) {
            // not reached likely; keep control explicit
        }
        (void)win;
    }
    CHECK(total_cols > 1000000, "diff coverage cols=%llu", (unsigned long long)total_cols);
    std::printf("  active runs zero-diff=%llu cols=%llu\n", (unsigned long long)run_diff_zero,
                (unsigned long long)total_cols);

    // Direct early-window split_kv_index vs shared_kv_index (global slot identities).
    // Synthetic layout: win=20, dense=100, overflow=37.
    std::vector<int32_t> map(kSoloKvWidth, -555), idx_hi(37, -666);
    for (uint32_t r = 0; r < 20; ++r) map[r] = r;
    for (uint32_t j = 0; j < 100; ++j) map[20 + j] = st.status(j) == 0 ? int32_t(20 + j) :
                                                  (st.status(j) == -1 ? -1 : -2);
    for (uint32_t o = 0; o < 37; ++o) idx_hi[o] = st.status(100 + o) == 0 ? int32_t(120 + o) :
                                                  (st.status(100 + o) == -1 ? -1 : -2);
    uint64_t direct = 0;
    for (uint32_t p0 = 0; p0 <= 140; ++p0) {
        uint32_t w_start = p0 >= 127 ? p0 - 127 : 0;
        for (uint32_t pos = p0; pos <= p0 + 3; ++pos) {
            uint32_t avail = (pos + 1) / 2;
            for (uint32_t c = 0; c < 160; ++c) {
                uint32_t picks[513];
                uint32_t len = std::min(avail, 512u);
                for (uint32_t t = 0; t < 513; ++t) picks[t] = t < len ? t : UINT32_MAX;
                // shared baseline uses global unpacked map slots & same window w_start
                int32_t base = shared_kv_index(pos, c, w_start, 20, 2, nullptr, map.data());
                int32_t sp = split_kv_index(pos, c, w_start, 20, 2, 100, nullptr, map.data(), idx_hi.data());
                // compare normalized logical out (shared returns bank slot directly; split maps dense/ovf same +20 offset? here map values match split slots bc dense at20, split120 yes)
                CHECK(base == sp, "direct p0=%u pos=%u c=%u base=%d split=%d", p0, pos, c, base, sp);
                // with identity picks pointer matches null path
                int32_t sp2 = split_kv_index(pos, c, w_start, 20, 2, 100, picks, map.data(), idx_hi.data());
                CHECK(sp2 == sp, "direct picks/null mismatch");
                ++direct;
            }
        }
    }
    // col beyond stride/tlimit: t == 512 must be masked
    std::vector<uint32_t> picks513(513, 0);
    CHECK(split_kv_index(400000, 128 + 512, 399873, 2000, 2, 100, picks513.data(),
                         map.data(), idx_hi.data()) == -1, "t==512 masked");
    std::printf("  direct early/window/picks cols=%llu\n", (unsigned long long)direct);

    // Negative controls for index/window/tbase/availability/tlimit mutants.
    uint64_t mut_win = 0, mut_tbase = 0, mut_map = 0, mut_noavail = 0, mut_tlim = 0;
    uint32_t p0 = 405504, cnt = 2048;
    auto pl = req_plan(p0, cnt, 2, true, false);
    CHECK(pl.use, "p0/cnt use");
    SplitBuild sb; sb.L = pl.layout;
    uint32_t w_start = p0 >= 127 ? p0 - 127 : 0;
    sb.build(st);
    auto ps = make_picks("boundary", p0, cnt, pl.layout.dense);
    uint32_t good_dense_g = 0;
    while (good_dense_g < pl.layout.dense &&
           sb.map[pl.layout.win_span + good_dense_g] < 0) ++good_dense_g;
    CHECK(good_dense_g < pl.layout.dense, "found valid dense group");
    for (uint32_t r = 0; r < std::min<uint32_t>(cnt, 128); ++r) {
        uint32_t pos = p0 + r;
        for (uint32_t c = 0; c < 640; ++c) {
            int32_t good = split_kv_index(pos, c, w_start, pl.layout.win_span, 2, pl.layout.dense,
                                          ps.row(r), sb.map.data(), sb.idx_hi.data());
            // mutant window +1
            int32_t mw;
            {
                uint32_t lo = pos >= 127 ? pos - 127 : 0, count = pos + 1 - lo;
                if (c < count) mw = int32_t(lo - w_start + c + 1);
                else mw = split_kv_index(pos, c, w_start, pl.layout.win_span, 2, pl.layout.dense,
                                         ps.row(r), sb.map.data(), sb.idx_hi.data());
            }
            if (mw != good) ++mut_win;
            // mutant tbase dense+1
            int32_t mt;
            {
                uint32_t lo = pos >= 127 ? pos - 127 : 0, count = pos + 1 - lo;
                uint32_t t = c >= count ? c - count : 0;
                uint32_t avail = (pos + 1) / 2;
                if (c < count) mt = int32_t(lo - w_start + c);
                else if (t >= 512 || t >= avail) mt = -1;
                else {
                    uint32_t g = ps.row(r)[t];
                    if (g >= avail) mt = -1;
                    else mt = g < pl.layout.dense + 1 ? sb.map[pl.layout.win_span + g]
                                                      : sb.idx_hi[g - pl.layout.dense];
                }
            }
            if (mt != good) ++mut_tbase;
            // mutant map +1
            int32_t mm;
            {
                uint32_t lo = pos >= 127 ? pos - 127 : 0, count = pos + 1 - lo;
                uint32_t t = c >= count ? c - count : 0;
                uint32_t avail = (pos + 1) / 2;
                if (c < count) mm = int32_t(lo - w_start + c);
                else if (t >= 512 || t >= avail) mm = -1;
                else {
                    uint32_t g = ps.row(r)[t];
                    if (g >= avail) mm = -1;
                    else mm = g < pl.layout.dense ? sb.map[pl.layout.win_span + g + 1]
                                                  : sb.idx_hi[g - pl.layout.dense];
                }
            }
            if (mm != good) ++mut_map;
            // mutant t>=513 allows t=512; compare direct col=128+512=640 on padded row
            if (c == 639) {
                int32_t goodlim = split_kv_index(pos, 128 + 512, w_start, pl.layout.win_span, 2,
                                                 pl.layout.dense, ps.row(r), sb.map.data(), sb.idx_hi.data());
                uint32_t g = good_dense_g;
                int32_t badlim = g < pl.layout.dense ? sb.map[pl.layout.win_span + g] : sb.idx_hi[0];
                if (goodlim != badlim) ++mut_tlim;
            }
        }
        // mutant no-availability checked against explicit future group
        uint32_t avail = (pos + 1) / 2;
        for (uint32_t t = 0; t < 512 && t < pl.layout.dense + pl.layout.overflow; ++t) {
            uint32_t g = t < avail ? avail : (t - avail); // later slots are future >= avail
            if (g < avail) continue;
            uint32_t col = 128 + t;
            if (col >= 640) break;
            uint32_t gp[512]; for (uint32_t q = 0; q < 512; ++q) gp[q] = g;
            int32_t goodf = split_kv_index(pos, col, w_start, pl.layout.win_span, 2, pl.layout.dense,
                                           gp, sb.map.data(), sb.idx_hi.data());
            int32_t noav = g < pl.layout.dense ? sb.map[pl.layout.win_span + g]
                                               : (g - pl.layout.dense < pl.layout.overflow
                                                  ? sb.idx_hi[g - pl.layout.dense] : int32_t(g));
            if (goodf == -1 && noav != -1) ++mut_noavail;
        }
    }
    CHECK(mut_win > 0, "mut window +1 caught=%llu", (unsigned long long)mut_win);
    CHECK(mut_tbase > 0, "mut tbase dense+1 caught=%llu", (unsigned long long)mut_tbase);
    CHECK(mut_map > 0, "mut map +1 caught=%llu", (unsigned long long)mut_map);
    CHECK(mut_noavail > 0, "mut no-availability caught=%llu", (unsigned long long)mut_noavail);
    CHECK(mut_tlim > 0, "mut t>=513 caught=%llu", (unsigned long long)mut_tlim);
    // noavail should not fire on causal boundary except we only counted g>=avail future in boundary variant;
    // make explicit causal variant noavail=0
    uint64_t causal_noavail = 0;
    auto pid = make_picks("identity", p0, 64, pl.layout.dense);
    for (uint32_t r = 0; r < 64; ++r) {
        uint32_t pos = p0 + r, avail = (pos + 1) / 2;
        for (uint32_t t = 0; t < 512; ++t) {
            uint32_t g = pid.row(r)[t];
            if (t < avail && g >= pl.layout.dense && g >= avail) ++causal_noavail;
        }
    }
    CHECK(causal_noavail == 0, "causal picks cannot be >=avail");
    std::printf("  negative index mutants caught: win=%llu tbase=%llu map=%llu noavail=%llu tlim=%llu\n",
                (unsigned long long)mut_win, (unsigned long long)mut_tbase,
                (unsigned long long)mut_map, (unsigned long long)mut_noavail,
                (unsigned long long)mut_tlim);
}

static void test_attention_row() {
    std::printf("[row] attention_row<Split> boundary\n");
    // cache 3 rows, hi 4 rows; distinct elements; split=3
    std::vector<hm_bf16> cache(3 * 512), hi(4 * 512);
    for (size_t i = 0; i < cache.size(); ++i) cache[i] = hm_bf16(i & 0xffffu);
    for (size_t i = 0; i < hi.size(); ++i) hi[i] = hm_bf16((100000 + i) & 0xffffu);
    uint32_t split = 3;
    for (int k = 0; k < 7; ++k) {
        const hm_bf16 *r0 = hm::attention_row<false>(cache.data(), hi.data(), split, k);
        const hm_bf16 *r1 = hm::attention_row<true>(cache.data(), hi.data(), split, k);
        CHECK(r0 == cache.data() + size_t(k) * 512, "single base k=%d", k);
        const hm_bf16 *want = k < int(split) ? cache.data() + size_t(k) * 512
                                             : hi.data() + size_t(k - int(split)) * 512;
        CHECK(r1 == want, "split base k=%d", k);
        CHECK(r1[0] == want[0] && r1[511] == want[511], "row content k=%d", k);
    }
    // Negative control: k<=split mutant misroutes exact boundary k=3
    uint64_t caught = 0;
    for (int k = 0; k < 7; ++k) {
        const hm_bf16 *good = hm::attention_row<true>(cache.data(), hi.data(), split, k);
        const hm_bf16 *mut = k <= int(split) ? cache.data() + size_t(k) * 512
                                             : hi.data() + size_t(k - int(split)) * 512;
        if (mut != good) ++caught;
    }
    CHECK(caught == 1, "mut k<=split caught=%llu", (unsigned long long)caught);
    // split=0 / split=n edge
    CHECK(hm::attention_row<true>(cache.data(), hi.data(), 0, 0) == hi.data(), "split0");
    CHECK(hm::attention_row<true>(cache.data(), hi.data(), 7, 0) == cache.data(), "split=n");
    std::printf("  boundary rows ok, mutant caught=%llu\n", (unsigned long long)caught);
}

static void test_reachability_cost() {
    std::printf("[cost] default reachability + launches/rows\n");
    auto pr = [&](uint32_t p, uint32_t c, bool stable = true) {
        return req_plan(p, c, 2, true, default_selected(c, stable));
    };
    // chunks count helper
    auto chunks = [](uint32_t cnt) { return (cnt + 63) / 64; };
    struct Row { uint32_t p, c; };
    std::vector<Row> rows = {
        {0, 4096}, {200000, 4096}, {327168, 512}, {327168, 1024}, {327168, 4096},
        {405504, 4096}, {409600, 256}, {409600, 639}, {409600, 640}, {409600, 1024},
        {409600, 4096}, {430000, 4096}, {442368, 4096}, {446000, 4096},
        {450000, 4096}, {458000, 4096}, {520192, 4096}, {1044480, 4096},
    };
    for (auto r : rows) {
        auto pl = pr(r.p, r.c);
        uint32_t ch = chunks(r.c);
        int lb = 2 * int(ch);
        int ls = 1 + 2 * int(ch);
        if (pl.use) {
            std::printf("  p0=%7u cnt=%4u USE   win=%4u dense=%6u ovf=%5u slots=%6u split=%6llu base=%7llu rowx=%.2f launch %d->%d (+%d) tail=%.2fMiB\n",
                        r.p, r.c, pl.layout.win_span, pl.layout.dense, pl.layout.overflow,
                        pl.layout.slots, (unsigned long long)pl.split_rows,
                        (unsigned long long)pl.batch_rows,
                        double(pl.batch_rows) / double(pl.split_rows), lb, ls, ls - lb,
                        double(pl.layout.overflow) * 1028.0 / (1024.0 * 1024.0));
        } else {
            auto lay = split_kv_layout(
                r.p >= 127 ? r.c + 127 : r.p + r.c,
                (r.p + r.c) / 2);
            const char *why = default_selected(r.c) ? "selected" :
                              (!lay.usable() ? "layout-mem/zero" : "gain<2");
            std::printf("  p0=%7u cnt=%4u NO    reason=%s\n", r.p, r.c, why);
        }
    }
    // Min/max count where split use at fixed p0 (default stable).
    for (uint32_t p : {327168u, 409600u, 520192u}) {
        uint32_t first = 0, last = 0, n = 0;
        for (uint32_t c = 2; c <= kAttnBatchRows; ++c) {
            if (pr(p, c).use) { if (!first) first = c; last = c; ++n; }
        }
        std::printf("  p0=%u split count range: %u..%u (%u/%u counts)\n", p, first, last, n,
                    kAttnBatchRows - 1);
    }
    // Long-run scan of p0 coverage for count=4096 (chunk grid) and min/max active p0.
    uint32_t minp = UINT32_MAX, maxp = 0; int used = 0, total = 0;
    for (uint32_t p = 0; p + 4096 <= HM_CONTEXT_MAX; p += 4096) {
        ++total;
        if (pr(p, 4096).use) { used++; minp = std::min(minp, p); maxp = std::max(maxp, p); }
    }
    std::printf("  count=4096 chunk grid split coverage p0=%u..%u (%d/%d chunks, %.1f%%)\n",
                minp, maxp, used, total, 100.0 * used / total);
    // stable=false (kv_unpack_reuse=0): selected always false; check low cnt behavior
    for (uint32_t c : {2u, 16u, 64u, 128u, 256u, 257u, 512u}) {
        auto pl = pr(409600, c, false);
        std::printf("  stable=0 p0=409600 cnt=%4u use=%d selected_default=%d\n", c, int(pl.use),
                    int(default_selected(c, false)));
    }
    // Sanity default stable=true selected path <=256, split excluded
    CHECK(pr(409600, 256).use == false, "short cnt selected no split");
    CHECK(pr(405504, 4096).use == true, "target 409600 chunk split");
    CHECK(pr(520192, 4096).use == false, "512k chunk falls back");
}

int main() {
    std::printf("constants: kWindow=%d kIndexTopK=%d kAttnBatchRows=%u kSoloKvWidth=%u kTmpBf16=%zu\n",
                kWindow, kIndexTopK, kAttnBatchRows, kSoloKvWidth, size_t(kTmpBf16Bytes));
    // ABI-ish sanity from header values
#if UINTPTR_MAX == UINT64_MAX
    CHECK(sizeof(hm_attention) == 128 && offsetof(hm_attention, q) == 0 &&
          offsetof(hm_attention, gather_bytes) == 120,
          "hm_attention layout unchanged? size=%zu", sizeof(hm_attention));
#else
    std::printf("hm_attention sizeof=%zu\n", sizeof(hm_attention));
#endif
    test_plan_flags_and_scan();
    test_build_index_diff();
    test_attention_row();
    test_reachability_cost();
    std::printf("RESULT checks=%d fails=%d %s\n", checks, fails, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
