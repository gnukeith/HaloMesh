// d195: exact-source CPU differential for d164 layer20 prefix + C18 SplitKv (cr1/2).
// One job, CPU only. No HIP. Compares baseline C18 vs composed on resolved KV
// row tags per query row/col, hidden/FFN, ring/pages/captures/layer21; split
// Run vs per-batch; faults/inactive gates; mutants print earliest violation.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <cmath>
#include <memory>
#include <map>
#include <set>
#include <unordered_set>
#include <unordered_map>
#include <functional>
#include <optional>

#include "extracted/dist_index.inc"
using namespace hmrt;
#include "extracted/generated.hpp"

using namespace gen;

// ---------------------------- deterministic tags ----------------------------
static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}
static inline uint64_t H(uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0,
                         uint64_t e = 0, uint64_t f = 0) {
    return mix64(a * 0x9e3779b97f4a7c15ULL ^ mix64(b + 0x1234567ULL) ^
                 (mix64(c + 0x89abcdefULL) << 1) ^ (mix64(d) << 3) ^
                 (mix64(e + 0x55aa55ULL) << 5) ^ (mix64(f + 0x7777ULL) << 7));
}
enum : uint64_t {
    T_XN = 1, T_PK, T_LT, T_KY, T_Q, T_IQ, T_IW, T_ATT, T_WO, T_FFN, T_H20,
    T_L21PK, T_L21Q, T_L21H, T_LATPRE, T_KEYPRE, T_STALEP, T_STALEK,
    T_RINGPRE, T_RINGSTALE, T_BADLAT, T_ZERO
};
static inline uint64_t tag_xn(uint32_t slot, uint32_t pos) { return H(T_XN, slot, pos); }
static inline uint64_t tag_pk(uint32_t slot, uint32_t pos) { return H(T_PK, slot, pos); }
static inline uint64_t tag_lt(uint32_t slot, uint32_t pos) { return H(T_LT, slot, pos); }
static inline uint64_t tag_ky(uint32_t slot, uint32_t pos) { return H(T_KY, slot, pos); }
static inline uint64_t tag_q(uint32_t slot, uint32_t pos) { return H(T_Q, slot, pos); }
static inline uint64_t fold_attn(uint64_t q, const std::vector<uint64_t> &tags) {
    uint64_t h = H(T_ATT, q, tags.size());
    for (size_t i = 0; i < tags.size(); ++i) h = mix64(h ^ mix64(tags[i] + (i + 1) * 0x100000001b3ULL));
    return h;
}
static inline uint32_t used_pages(uint32_t tokens) { return (tokens + kWindow - 1) / kWindow; }

// ------------------------------- page store --------------------------------
struct PageStore {
    uint32_t slot = 0;
    std::vector<uint32_t> table;
    uint32_t page_count = 0, initial_pages = 0;
    std::unordered_map<uint64_t, uint64_t> latent, keys;
    std::unordered_set<uint64_t> malformed_lat, malformed_key;
    PageStore() : table(kPageTableStride, UINT32_MAX) {}
    static uint64_t lk(int source, uint32_t page, uint32_t rp) {
        return (uint64_t(source) << 40) | (uint64_t(page) << 8) | rp;
    }
    void seed(uint32_t pos) {
        uint32_t np = used_pages(pos);
        for (uint32_t i = 0; i < np; ++i) table[i] = i;
        page_count = initial_pages = np;
    }
    std::vector<std::pair<uint32_t, uint32_t>> ensure(uint32_t p0, uint32_t cnt) {
        std::vector<std::pair<uint32_t, uint32_t>> touched;
        if (!cnt) return touched;
        for (uint32_t lg = p0 / kWindow; lg <= (p0 + cnt - 1) / kWindow; ++lg)
            if (table[lg] == UINT32_MAX) { table[lg] = page_count++; touched.push_back({lg, table[lg]}); }
        return touched;
    }
    struct Res { uint64_t tag = 0; bool missing = false, bad = false; };
    Res resolve(int source, uint32_t group) const {
        uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
        uint32_t rpp = kWindow / ratio;
        uint32_t logical = group / rpp, rp = group % rpp;
        uint32_t page = logical < uint32_t(kPageTableStride) ? table[logical] : UINT32_MAX;
        if (page >= page_count) return {0, true, false};
        uint64_t k = lk(source, page, rp);
        auto it = latent.find(k);
        uint64_t tag = it != latent.end() ? it->second
            : (page < initial_pages ? H(T_LATPRE, source, slot, group)
                                    : H(T_STALEP, source, slot, (uint64_t(page) << 8) | rp));
        return {tag, false, malformed_lat.count(k) != 0};
    }
    Res resolve_key(int source, uint32_t group) const {
        uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
        uint32_t rpp = kWindow / ratio;
        uint32_t logical = group / rpp, rp = group % rpp;
        uint32_t page = logical < uint32_t(kPageTableStride) ? table[logical] : UINT32_MAX;
        if (page >= page_count) return {0, true, false};
        uint64_t k = lk(source, page, rp);
        auto it = keys.find(k);
        uint64_t tag = it != keys.end() ? it->second
            : (page < initial_pages ? H(T_KEYPRE, source, slot, group)
                                    : H(T_STALEK, source, slot, (uint64_t(page) << 8) | rp));
        return {tag, false, malformed_key.count(k) != 0};
    }
    void write_latent(int source, uint32_t group, uint64_t tag) {
        auto res = resolve(source, group);
        uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
        uint32_t rpp = kWindow / ratio;
        uint32_t page = table[group / rpp];
        latent[lk(source, page, group % rpp)] = tag;
        (void)res;
    }
    void write_key(int source, uint32_t group, uint64_t tag) {
        uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
        uint32_t rpp = kWindow / ratio;
        uint32_t page = table[group / rpp];
        keys[lk(source, page, group % rpp)] = tag;
    }
};

// ------------------------------ split mocks --------------------------------
struct SplitSim {
    SplitKv layout{};
    uint32_t p0 = 0, count = 0, cr = 0, w_start = 0, layer = 0, source = 0, base = 0, r0 = 0;
    uint32_t local_heads = 2;
    const PageStore *ps = nullptr;
    std::vector<uint8_t> *win_buf = nullptr;
    std::vector<uint16_t> *bank = nullptr, *tmp = nullptr;
    std::vector<int32_t> *map = nullptr;
    std::vector<int32_t> *idx_batch = nullptr;
    std::vector<uint32_t> *rowpos = nullptr, *topk = nullptr;
    std::vector<uint16_t> *qbuf = nullptr;
    std::vector<uint8_t> *outbuf = nullptr;
    std::vector<float> *sink = nullptr;
    const void *pages_ptr = nullptr;
    int build_calls = 0, remap_calls = 0, attend_calls = 0, post_error_calls = 0;
    int fail_build_at = 0, fail_remap_at = 0, fail_attend_at = 0;
    int fail_status = HM_ENGINE_E_HIP;
    bool failed = false, arg_bad = false;
    uint64_t dev_err = 0;
    int map_mutant = 0; // 0 exact, 1 tail+1, 2 dense <=
    uint32_t remap_rows = 0, remap_elems = 0, attend_rows = 0, attend_elems = 0;
    unsigned long cols = 0;
    std::vector<int> events;
    std::vector<std::vector<uint64_t>> kvseq;
    std::vector<uint64_t> out, qtags;
    std::vector<uint32_t> widths;
    std::vector<uint8_t> valid;
};
static SplitSim *g_ss = nullptr;
static inline void s_fail(const char *what) {
    if (g_ss && !g_ss->arg_bad) { g_ss->arg_bad = true; std::fprintf(stderr, "mock arg fail: %s\n", what); }
}

namespace gen {
hm_engine_status_t attention_kv_build_split(const uint8_t *window_packed, uint32_t win_span,
                                            const uint8_t *pages, const uint32_t *table,
                                            uint32_t page_count, uint32_t source, uint32_t dense,
                                            uint32_t overflow, uint16_t *kv_out, int32_t *idx_out,
                                            uint16_t *kv_hi, int32_t *idx_hi) {
    SplitSim &s = *g_ss;
    if (s.failed) ++s.post_error_calls;
    ++s.build_calls; s.events.push_back(1);
    const SplitKv &L = s.layout;
    if (!(window_packed == s.win_buf->data() && pages == s.pages_ptr && table == s.ps->table.data() &&
          page_count == s.ps->page_count && source == s.source && win_span == L.win_span &&
          dense == L.dense && overflow == L.overflow && kv_out == s.bank->data() &&
          idx_out == s.map->data() && kv_hi == s.tmp->data() &&
          idx_hi == reinterpret_cast<int32_t *>(s.tmp->data() + size_t(L.overflow) * kHeadDim))) {
        s_fail("build args");
        s.failed = true;
        return HM_ENGINE_E_INVALID;
    }
    if (s.fail_build_at && s.build_calls == s.fail_build_at) {
        s.failed = true; return s.fail_status;
    }
    // window rows
    for (uint32_t r = 0; r < win_span; ++r) {
        uint64_t tag = *reinterpret_cast<const uint64_t *>(window_packed + size_t(r) * kWindowBytes);
        *reinterpret_cast<uint64_t *>(kv_out + size_t(r) * kHeadDim) = tag;
        idx_out[r] = int32_t(r);
    }
    for (uint32_t j = 0; j < dense; ++j) {
        auto res = s.ps->resolve(int(source), j);
        uint32_t slot = win_span + j;
        uint64_t tag = res.missing ? 0 : (res.bad ? H(T_BADLAT, slot) : res.tag);
        *reinterpret_cast<uint64_t *>(kv_out + size_t(slot) * kHeadDim) = tag;
        idx_out[slot] = res.missing ? -1 : (res.bad ? kInvalidScale : int32_t(slot));
    }
    for (uint32_t o = 0; o < overflow; ++o) {
        auto res = s.ps->resolve(int(source), dense + o);
        uint32_t slot = win_span + dense + o;
        uint64_t tag = res.missing ? 0 : (res.bad ? H(T_BADLAT, slot) : res.tag);
        *reinterpret_cast<uint64_t *>(kv_hi + size_t(o) * kHeadDim) = tag;
        idx_hi[o] = res.missing ? -1 : (res.bad ? kInvalidScale : int32_t(slot));
    }
    return HM_ENGINE_OK;
}

static inline int32_t pick_split_index(int mut, uint32_t pos, uint32_t col, uint32_t w_start,
                                       uint32_t win_span, uint32_t cr, uint32_t dense,
                                       const uint32_t *picks, const int32_t *unpacked,
                                       const int32_t *overflow_map) {
    if (mut == 1)
        return split_kv_index_mut_tail(pos, col, w_start, win_span, cr, dense, picks, unpacked, overflow_map);
    if (mut == 2)
        return split_kv_index_mut_dense(pos, col, w_start, win_span, cr, dense, picks, unpacked, overflow_map);
    return split_kv_index(pos, col, w_start, win_span, cr, dense, picks, unpacked, overflow_map);
}

hm_engine_status_t split_kv_indices(int32_t *out, LongKvBatch batch, const uint32_t *positions,
                                    uint32_t w_start, uint32_t win_span, uint32_t cr,
                                    uint32_t dense, const uint32_t *picks, const int32_t *unpacked,
                                    const int32_t *overflow_map) {
    SplitSim &s = *g_ss;
    if (s.failed) ++s.post_error_calls;
    ++s.remap_calls; s.events.push_back(2);
    const LongKvBatch exp(s.p0 + s.remap_rows, s.count - s.remap_rows, s.cr);
    const int32_t *idx_hi = reinterpret_cast<int32_t *>(s.tmp->data() + size_t(s.layout.overflow) * kHeadDim);
    if (!(batch.pos == exp.pos && batch.cr == exp.cr && batch.rows == exp.rows &&
          batch.window_start == exp.window_start && batch.span == exp.span &&
          batch.max_picks == exp.max_picks && batch.stride == exp.stride &&
          positions == s.rowpos->data() + s.base + s.r0 + s.remap_rows &&
          picks == s.topk->data() + size_t(s.base + s.r0 + s.remap_rows) * kIndexTopK &&
          w_start == s.w_start && win_span == s.layout.win_span && cr == s.cr &&
          dense == s.layout.dense && unpacked == s.map->data() && overflow_map == idx_hi &&
          out == s.idx_batch->data() + s.remap_elems)) {
        s_fail("remap args/order");
        s.failed = true; return HM_ENGINE_E_INVALID;
    }
    const size_t elems = size_t(batch.rows) * batch.stride;
    if (s.remap_elems + elems > s.idx_batch->size()) {
        s_fail("remap capacity"); s.failed = true; return HM_ENGINE_E_CAPACITY;
    }
    if (s.fail_remap_at && s.remap_calls == s.fail_remap_at) {
        s.failed = true; return s.fail_status;
    }
    for (uint32_t bi = 0; bi < batch.rows; ++bi) {
        if (positions[bi] != s.p0 + s.remap_rows + bi) { s_fail("remap positions"); s.failed = true; return HM_ENGINE_E_INVALID; }
        const uint32_t *rp = picks + size_t(bi) * kIndexTopK;
        for (uint32_t c = 0; c < batch.stride; ++c) {
            int32_t v = pick_split_index(s.map_mutant, positions[bi], c, w_start, win_span, cr,
                                         dense, rp, unpacked, overflow_map);
            if (v == kInvalidScale) { s.dev_err |= 1u; v = -1; }
            out[size_t(bi) * batch.stride + c] = v < 0 ? -1 : v;
        }
    }
    s.remap_rows += batch.rows;
    s.remap_elems += uint32_t(elems);
    return HM_ENGINE_OK;
}

} // namespace gen
namespace hm {
hm_status_t hm_sparse_mla_split(hm_context c, hm_attention p, attention_split side) {
    SplitSim &s = *g_ss;
    if (s.failed) ++s.post_error_calls;
    ++s.attend_calls; s.events.push_back(3);
    (void)c;
    const LongKvBatch exp(s.p0 + s.attend_rows, s.count - s.attend_rows, s.cr);
    const int32_t *idx_hi = reinterpret_cast<int32_t *>(s.tmp->data() + size_t(s.layout.overflow) * kHeadDim);
    if (!(side.kv_hi == reinterpret_cast<const hm_bf16 *>(s.tmp->data()) &&
          idx_hi == reinterpret_cast<const int32_t *>(s.tmp->data() + size_t(s.layout.overflow) * kHeadDim) &&
          p.kv == reinterpret_cast<const hm_bf16 *>(s.bank->data()) &&
          p.q == reinterpret_cast<const hm_bf16 *>(s.qbuf->data() + size_t(s.r0 + s.attend_rows) * s.local_heads * kHeadDim) &&
          p.indices == s.idx_batch->data() + s.attend_elems &&
          p.positions == s.rowpos->data() + s.base + s.r0 + s.attend_rows &&
          p.sink == s.sink->data() && p.tree == nullptr &&
          p.output == s.outbuf->data() + size_t(s.r0 + s.attend_rows) * s.local_heads * kWindowBytes &&
          p.m == exp.rows && p.heads == s.local_heads && p.width == exp.stride &&
          p.n == s.layout.slots && p.layer == s.layer && side.kv_split == s.layout.split &&
          p.tree_start == 0)) {
        s_fail("attention descriptor");
        s.failed = true; return HM_HIP_ERROR;
    }
    if (s.fail_attend_at && s.attend_calls == s.fail_attend_at) {
        s.failed = true; return HM_HIP_ERROR;
    }
    for (uint32_t bi = 0; bi < exp.rows; ++bi) {
        const uint32_t lr = s.r0 + s.attend_rows + bi;
        std::vector<uint64_t> tags(exp.stride, 0);
        for (uint32_t col = 0; col < exp.stride; ++col) {
            int k = attention_index(p, bi, col);
            if (k < -1) { s_fail("attention_index -2"); s.failed = true; return HM_HIP_ERROR; }
            if (k < 0) { tags[col] = 0; continue; }
            const hm_bf16 *row = attention_row<true>(p.kv, side.kv_hi, side.kv_split, k);
            if (k < int(s.layout.split)) {
                if (row < p.kv || row >= p.kv + size_t(s.layout.split) * kHeadDim) { s_fail("bank ptr"); }
            } else {
                if (row < side.kv_hi || row >= side.kv_hi + size_t(s.layout.overflow) * kHeadDim) { s_fail("tail ptr"); }
            }
            tags[col] = *reinterpret_cast<const uint64_t *>(row);
            ++s.cols;
        }
        uint64_t out = fold_attn(s.qtags[lr], tags);
        *reinterpret_cast<uint64_t *>(p.output + size_t(bi) * p.heads * kWindowBytes) = out;
        if (lr < s.kvseq.size()) { s.kvseq[lr] = std::move(tags); s.out[lr] = out; s.valid[lr] = 1; }
    }
    s.attend_rows += exp.rows;
    s.attend_elems += exp.rows * exp.stride;
    return HM_OK;
}
} // namespace hm

// --------------------------- split runner helper ---------------------------
struct SplitOut {
    int status = HM_ENGINE_E_INVALID;
    std::vector<int> events;
    std::vector<std::vector<uint64_t>> kvseq;
    std::vector<uint64_t> out;
    std::vector<uint32_t> widths;
    int build = 0, remap = 0, attend = 0, post = 0;
    uint64_t dev_err = 0;
    unsigned long cols = 0;
    bool arg_bad = false;
};
struct FaultCfg {
    int fail_build_at = 0, fail_remap_at = 0, fail_attend_at = 0;
    int fail_status = HM_ENGINE_E_HIP;
    int map_mutant = 0;
    std::set<uint32_t> malformed_groups; // source20 groups marked bad scale
};

static SplitOut exec_split(const Choice &ch, uint32_t p0, uint32_t count, uint32_t cr,
                           uint32_t layer, uint32_t source, const std::vector<uint64_t> &win_tags,
                           const PageStore &ps, const std::vector<uint32_t> &picks_flat,
                           const std::vector<uint64_t> &q_tags, bool force_map_mut_on_base,
                           const FaultCfg &fc = {}, SplitSim **keep = nullptr) {
    static std::vector<uint8_t> win_buf;
    static std::vector<uint16_t> bank, tmp, qbuf;
    static std::vector<int32_t> map, idx_batch;
    static std::vector<uint32_t> rowpos, topk;
    static std::vector<uint8_t> outbuf;
    static std::vector<float> sink;
    const uint32_t H = ch.layout.overflow;
    win_buf.assign(size_t(ch.layout.win_span) * kWindowBytes, 0);
    for (uint32_t i = 0; i < ch.layout.win_span; ++i)
        *reinterpret_cast<uint64_t *>(win_buf.data() + size_t(i) * kWindowBytes) = win_tags[i];
    bank.assign(size_t(ch.layout.split) * kHeadDim, 0);
    tmp.assign(size_t(H) * kHeadDim + size_t(H) * 2u, 0);
    map.assign(size_t(ch.layout.split) + 8u, 0);
    idx_batch.assign(size_t(count) * ch.stride + 64u, 0);
    rowpos.resize(count);
    for (uint32_t i = 0; i < count; ++i) rowpos[i] = p0 + i;
    topk.resize(size_t(count) * kIndexTopK);
    std::memcpy(topk.data(), picks_flat.data(), topk.size() * sizeof(uint32_t));
    const uint32_t heads = 2;
    qbuf.assign(size_t(count) * heads * kHeadDim, 0);
    outbuf.assign(size_t(count) * heads * kWindowBytes, 0x5a);
    sink.assign(heads, 0.f);

    SplitSim ss;
    ss.layout = ch.layout; ss.p0 = p0; ss.count = count; ss.cr = cr;
    ss.w_start = ch.w_start; ss.layer = layer; ss.source = source; ss.base = 0; ss.r0 = 0;
    ss.local_heads = heads; ss.ps = &ps;
    ss.win_buf = &win_buf; ss.bank = &bank; ss.tmp = &tmp; ss.map = &map;
    ss.idx_batch = &idx_batch; ss.rowpos = &rowpos; ss.topk = &topk;
    ss.qbuf = &qbuf; ss.outbuf = &outbuf; ss.sink = &sink;
    ss.pages_ptr = reinterpret_cast<const void *>(uintptr_t(0x2000));
    ss.fail_build_at = fc.fail_build_at; ss.fail_remap_at = fc.fail_remap_at;
    ss.fail_attend_at = fc.fail_attend_at; ss.fail_status = fc.fail_status;
    ss.map_mutant = fc.map_mutant;
    ss.kvseq.assign(count, {}); ss.out.assign(count, 0); ss.widths.assign(count, 0);
    ss.valid.assign(count, 0); ss.qtags = q_tags;
    if (keep) *keep = &ss;
    g_ss = &ss;
    SplitKvRun run{};
    run.ctx = hm_context{};
    run.layout = ch.layout; run.p0 = p0; run.count = count; run.cr = cr;
    run.w_start = ch.w_start; run.layer = layer; run.source = source;
    run.base = 0; run.r0 = 0; run.local_heads = heads;
    run.window_tmp = win_buf.data();
    run.pages = reinterpret_cast<const uint8_t *>(uintptr_t(0x2000));
    run.table = ps.table.data(); run.page_count = ps.page_count;
    run.bank = bank.data(); run.map = map.data();
    run.attn_idx_batch = idx_batch.data(); run.tmp_bf16 = tmp.data();
    run.row_pos_dev = rowpos.data(); run.topk_pos = topk.data();
    run.q_buf = qbuf.data(); run.sink = sink.data(); run.attn_packed = outbuf.data();
    for (uint32_t off = 0; off < count;) {
        LongKvBatch b(p0 + off, count - off, cr);
        for (uint32_t i = 0; i < b.rows; ++i) ss.widths[off + i] = b.stride;
        off += b.rows;
    }
    int st = run.run();
    SplitOut o;
    o.status = st; o.events = ss.events; o.kvseq = ss.kvseq; o.out = ss.out;
    o.widths = ss.widths; o.build = ss.build_calls; o.remap = ss.remap_calls;
    o.attend = ss.attend_calls; o.post = ss.post_error_calls; o.dev_err = ss.dev_err;
    o.cols = ss.cols; o.arg_bad = ss.arg_bad;
    // output rows not consumed remain 0
    for (uint32_t i = 0; i < count; ++i) {
        if (!ss.valid[i]) {
            const uint32_t heads2 = heads;
            o.out[i] = *reinterpret_cast<const uint64_t *>(outbuf.data() + size_t(i) * heads2 * kWindowBytes);
        }
    }
    g_ss = nullptr;
    return o;
}

static std::vector<uint32_t> make_picks(uint32_t pos, uint32_t cr, uint32_t end_pos,
                                        uint32_t dense_ref) {
    (void)dense_ref;
    std::vector<uint32_t> p(kIndexTopK, 0);
    const uint32_t avail = cr ? (pos + 1) / cr : 0;
    if (!avail) return p;
    if (end_pos / cr <= uint32_t(kIndexTopK)) {
        for (uint32_t t = 0; t < uint32_t(kIndexTopK); ++t) p[t] = t < avail ? t : avail - 1;
        return p;
    }
    auto c = [&](uint64_t v) { return uint32_t(v % avail); };
    // Span-independent causal picks that always cover tail, dense boundary, and
    // dense-1 for every layout in this study (same formula baseline/candidate).
    static const uint32_t fixed[] = {
        0xffffffffu /*avail-1*/, 161313u, 161314u, 162625u, 162950u, 163232u,
        163233u, 159776u, 159777u, 162689u, 163072u, 3000u, 2741u
    };
    for (uint32_t t = 0; t < uint32_t(kIndexTopK); ++t) {
        if (t == 0) p[t] = avail - 1;
        else if (t == 1) p[t] = avail > 1 ? avail - 2 : 0;
        else if (t - 2 < std::size(fixed)) {
            uint32_t v = fixed[t - 2];
            p[t] = v == 0xffffffffu ? avail - 1 : c(v);
        } else {
            p[t] = c((pos + 7u) * 0x9e3779b1u + t * 0x85ebca6bu + 0x12345u);
        }
    }
    return p;
}

// --------------------------- baseline/result types --------------------------
struct RowQ {
    bool did = false;
    uint64_t xn = 0, q = 0, iq = 0, iw = 0, att = 0, wo = 0, ffn = 0, h20 = 0;
    uint32_t len = 0;
    Path path = Path::SINGLE;
    bool split_use = false, selected = false, distributed = false, tier1 = false;
    SplitKv layout{};
    std::vector<uint32_t> picks;
    std::vector<uint64_t> kvseq;
};
struct RowL21 {
    bool pk = false, full = false;
    uint64_t pk_tag = 0, h = 0;
    bool missing_h20 = false;
};
struct ChunkOut {
    int status = HM_ENGINE_OK;
    std::string err_stage;
    uint32_t err_row = 0;
    std::vector<uint64_t> packed, lat_tag, key_tag;
    std::vector<uint32_t> gstart, glast;
    std::vector<std::pair<uint32_t, uint32_t>> touched_pages;
    std::vector<RowQ> q;
    std::vector<RowL21> l21;
    std::array<uint64_t, kWindow> ring20{}, ring21{};
    std::map<uint32_t, std::array<uint64_t, kWindow>> captures;
    SplitOut split_info;
    bool l20_source = false, l20_split = false, multi = false;
    int split_runs = 0;
    uint32_t live_expected = 0;
};

struct SeqState {
    PageStore ps;
    std::array<std::array<uint64_t, kWindow>, kLayers> ring{};
};
struct Sim {
    const struct Scenario *sc = nullptr;
    bool composed = false;
    std::array<SeqState, 4> st;
    std::array<bool, 4> used{};
    void init(const struct Scenario *s, bool comp);
};

struct Scenario {
    const char *name = "";
    uint32_t E = 0;
    std::vector<uint32_t> cut_list;
    struct C { uint32_t step_abs0, batch_start, count; };
    std::vector<C> chunks;
    bool tier1 = false, dist = false, kv_reuse = true, scratch_ok = true;
    bool owner = false, pipe = false, cp_capture = false, shape_ge0 = false;
    bool yoco_enabled = true, late = true;
    uint8_t slot_kind = 1;
    uint32_t n_image_rows = 0, spec_verify = 0;
    bool multi = false;
    // multi runs: slot0/1 seqslot same index
    struct MR { uint32_t abs0, count, E; uint8_t kind; };
    std::vector<MR> runs;
    uint32_t seed_pos = 0;
    bool cr2_mutant = false, packed0_mutant = false, no127_mutant = false;
    bool ring_skip_mutant = false, drop_page_mutant = false;
    uint32_t drop_page_abs = 0;
    int split_map_mutant = 0;
    bool force_no_split_base = false;
    std::set<uint32_t> malformed20;
    // fault injection for layer20 source prepass
    int prepass_fail_at_local = -1;
    // choose overrides (inactive flags)
    bool flag_selected = false, flag_prefill_off = false, flag_scratch_off = false;
    uint32_t split_cr_override = 0;
};

static void init_seqstate(SeqState &q, uint32_t slot, uint32_t seed_pos) {
    q.ps = PageStore{}; q.ps.slot = slot; q.ps.seed(seed_pos);
    for (auto &r : q.ring) r.fill(H(T_RINGSTALE, slot, 0x77));
    for (int l : {20, 21}) {
        uint32_t from = seed_pos > kWindow ? seed_pos - kWindow : 0;
        for (uint32_t pos = from; pos < seed_pos; ++pos)
            q.ring[l][pos % kWindow] = H(T_RINGPRE, l, slot, pos);
    }
}
void Sim::init(const struct Scenario *s, bool comp) {
    sc = s; composed = comp;
    st = {}; used = {};
    if (s->multi) {
        for (size_t i = 0; i < s->runs.size() && i < 4; ++i) {
            init_seqstate(st[i], uint32_t(i), s->seed_pos);
            used[i] = true;
        }
    } else {
        init_seqstate(st[0], 0, s->seed_pos);
        used[0] = true;
    }
}

// earliest violation
struct Viol {
    bool bad = false;
    uint32_t chunk = 0, row = 0, col = 0;
    std::string stage;
    uint64_t exp = 0, got = 0;
    std::string note;
};
static void set_viol(Viol &v, uint32_t chunk, uint32_t row, const std::string &stage,
                     uint32_t col, uint64_t exp, uint64_t got, const std::string &note = "") {
    if (v.bad) return;
    v.bad = true; v.chunk = chunk; v.row = row; v.stage = stage; v.col = col;
    v.exp = exp; v.got = got; v.note = note;
}

static uint32_t dense_ref_for(uint32_t p0, uint32_t count, uint32_t cr) {
    uint32_t w_end = p0 + count - 1;
    uint32_t w_start = p0 >= 127 ? p0 - 127 : 0;
    uint32_t win = w_end - w_start + 1;
    uint32_t n_run = cr ? (w_end + 1) / cr : 0;
    if (win >= kSoloKvWidth) return 1;
    return std::min(n_run, kSoloKvWidth - win);
}

// Build layer20/layer21 for one step (single or multi).
static int run_step(Sim &sim, const Scenario &sc, uint32_t chunk_id,
                    const Scenario::C &cs, ChunkOut &out);

// canonical per-batch rope for a span
static void build_perbatch(const std::vector<uint64_t> &win_tags, uint32_t w_start,
                           uint32_t p0, uint32_t count, uint32_t cr, uint32_t source,
                           const PageStore &ps, const std::vector<uint32_t> &picks_flat,
                           std::vector<uint64_t> &qtag, std::vector<std::vector<uint64_t>> &seqs) {
    seqs.assign(count, {});
    for (uint32_t off = 0; off < count;) {
        LongKvBatch b(p0 + off, count - off, cr);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            const uint32_t lr = off + bi;
            const LongKvBatch::Row row = b.row(bi);
            const uint32_t pos = b.pos + bi;
            const uint32_t avail = cr ? (pos + 1) / cr : 0;
            seqs[lr].resize(b.stride, 0);
            uint32_t lo = pos + 1 - std::min<uint32_t>(pos + 1, kWindow);
            for (uint32_t col = 0; col < b.stride; ++col) {
                if (col < row.windows) {
                    uint32_t abs = lo + col;
                    uint64_t tag = (abs >= w_start && abs - w_start < win_tags.size())
                        ? win_tags[abs - w_start] : H(T_ZERO, abs);
                    seqs[lr][col] = tag;
                } else {
                    uint32_t t = col - row.windows;
                    if (t >= row.picks || t >= uint32_t(kIndexTopK)) { seqs[lr][col] = 0; continue; }
                    uint32_t group = picks_flat[size_t(lr) * kIndexTopK + t];
                    if (group == UINT32_MAX || group >= avail) { seqs[lr][col] = 0; continue; }
                    auto res = ps.resolve(int(source), group);
                    seqs[lr][col] = res.missing ? 0 : res.tag;
                }
            }
            (void)qtag;
        }
        off += b.rows;
    }
}

static void build_shared(const Choice &ch, const std::vector<uint64_t> &win_tags,
                         uint32_t p0, uint32_t count, uint32_t cr, uint32_t source,
                         const PageStore &ps, const std::vector<uint32_t> &picks_flat,
                         std::vector<std::vector<uint64_t>> &seqs) {
    const uint32_t n_run = ch.n_run, ws = ch.win_span, w_start = ch.w_start, stride = ch.stride;
    std::vector<int32_t> map(size_t(ws) + n_run, -1);
    std::vector<uint64_t> lat(size_t(n_run), 0);
    for (uint32_t i = 0; i < ws; ++i) map[i] = int32_t(i);
    for (uint32_t j = 0; j < n_run; ++j) {
        auto res = ps.resolve(int(source), j);
        map[ws + j] = res.missing ? -1 : (res.bad ? kInvalidScale : int32_t(ws + j));
        lat[j] = res.missing ? 0 : res.tag;
    }
    seqs.assign(count, {});
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pos = p0 + i;
        const uint32_t *pickp = n_run > uint32_t(kIndexTopK) ? &picks_flat[size_t(i) * kIndexTopK] : nullptr;
        seqs[i].resize(stride, 0);
        for (uint32_t col = 0; col < stride; ++col) {
            int32_t idx = shared_kv_index(pos, col, w_start, ws, cr, pickp, map.data());
            if (idx < 0) { seqs[i][col] = 0; continue; }
            if (uint32_t(idx) < ws) seqs[i][col] = win_tags[idx];
            else if (uint32_t(idx) < ws + n_run) seqs[i][col] = lat[uint32_t(idx) - ws];
            else seqs[i][col] = H(T_ZERO, idx);
        }
    }
}

static void build_single(const std::vector<uint64_t> &win_tags, uint32_t w_start,
                         uint32_t p0, uint32_t count, uint32_t cr, uint32_t source,
                         const PageStore &ps, const std::vector<uint32_t> &picks_flat,
                         std::vector<std::vector<uint64_t>> &seqs) {
    seqs.assign(count, {});
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t pos = p0 + i;
        const uint32_t win_count = pos - w_start + 1;
        const uint32_t n_row = cr ? (pos + 1) / cr : 0;
        const uint32_t topk_n = std::min<uint32_t>(uint32_t(kIndexTopK), n_row);
        const uint32_t width = win_count + topk_n;
        seqs[i].resize(width, 0);
        // window rows in single path w_start is pos-127 (live p0=pos for cnt1)
        for (uint32_t c = 0; c < win_count; ++c) {
            uint32_t abs = w_start + c;
            seqs[i][c] = (abs >= w_start && abs - w_start < win_tags.size()) ? win_tags[abs - w_start] : 0;
        }
        for (uint32_t t = 0; t < topk_n; ++t) {
            uint32_t group = picks_flat[size_t(i) * kIndexTopK + t];
            auto res = ps.resolve(int(source), group);
            seqs[i][win_count + t] = res.missing ? 0 : res.tag;
        }
    }
}

static int run_step(Sim &sim, const Scenario &sc, uint32_t chunk_id,
                    const Scenario::C &cs, ChunkOut &out) {
    out = ChunkOut{};
    const bool comp = sim.composed;
    // ------------------------ build plan / lane ----------------------------
    Lane lane{};
    lane.kv_unpack_reuse = sc.kv_reuse;
    lane.tier1_fusions = sc.tier1;
    lane.dist_index = sc.dist;
    lane.owner = sc.owner ? &lane : nullptr;
    lane.cp_capture_ok = sc.cp_capture;
    if (!sc.scratch_ok) lane.tmp_bf16 = reinterpret_cast<uint16_t *>(uintptr_t(0x1001));
    StepPlan plan;
    auto make_plan_single = [&](uint32_t step_abs0, uint32_t rows_len, uint8_t kind) {
        SlotMeta sm{};
        sm.kind = kind; sm.total_prompt_tokens = sc.E;
        sm.late_flags = sc.late ? 1u : 0u;
        plan.slots.push_back(sm);
        plan.spec_verify = sc.spec_verify; plan.n_image_rows = sc.n_image_rows;
        plan.rows.resize(rows_len);
        for (uint32_t r = 0; r < rows_len; ++r) {
            plan.rows[r].abs_pos = step_abs0 + r;
            plan.rows[r].slot_index = 0;
            plan.rows[r].kind = 0;
        }
    };
    if (sc.multi) {
        // build multi-slot plan: rows contiguous in slots/runs order
        plan.spec_verify = sc.spec_verify; plan.n_image_rows = sc.n_image_rows;
        uint32_t total = 0;
        for (auto &mr : sc.runs) {
            SlotMeta sm{}; sm.kind = mr.kind; sm.total_prompt_tokens = mr.E;
            sm.late_flags = sc.late ? 1u : 0u;
            plan.slots.push_back(sm);
            for (uint32_t r = 0; r < mr.count; ++r) {
                RowPlan rp{}; rp.abs_pos = mr.abs0 + r; rp.slot_index = uint32_t(plan.slots.size() - 1);
                plan.rows.push_back(rp);
            }
            total += mr.count;
        }
        (void)total;
    } else {
        make_plan_single(cs.step_abs0, cs.batch_start + cs.count, sc.slot_kind);
    }
    lane.plan = plan;
    Engine genE{}; genE.plan = plan; genE.pipe = sc.pipe;
    if (sc.owner) genE.owner = &genE;
    const uint32_t batch_start = sc.multi ? 0 : cs.batch_start;
    const uint32_t count = sc.multi ? uint32_t(plan.rows.size()) : cs.count;
    const uint32_t abs0 = sc.multi ? plan.rows[0].abs_pos : (cs.step_abs0 + cs.batch_start);
    const uint32_t step_abs0 = sc.multi ? plan.rows[0].abs_pos : cs.step_abs0;
    out.multi = sc.multi;

    // YocoPlan
    bool yoco_skip = sc.yoco_enabled;
    PrefixCuts cuts{};
    for (size_t i = 0; i < sc.cut_list.size() && i < cuts.size(); ++i) cuts[i] = sc.cut_list[i];
    // YocoPlan objects (optional, branch-specific)
    std::optional<YP_comp> yc;
    std::optional<YP_base> yb;
    std::optional<YP_mut_no127> ym;
    struct YocoView {
        bool active = false;
        struct SP { uint32_t first, count; bool kv; };
        std::vector<SP> l20, l21;
    } yv;
    if (comp && sc.no127_mutant) {
        ym.emplace(plan, step_abs0, 0u, yoco_skip, cuts);
        yv.active = ym->active();
        auto a = sc.multi ? ym->spans(20, 0, count) : ym->spans(20, batch_start, count);
        auto b = sc.multi ? ym->spans(21, 0, count) : ym->spans(21, batch_start, count);
        for (auto &s : b) yv.l21.push_back({s.first, s.count, s.kv_only});
        if (!sc.multi) {
            auto l = ym->layer20(batch_start, count);
            for (auto &s : l) yv.l20.push_back({s.first, s.count, s.kv_only});
        } else for (auto &s : a) yv.l20.push_back({s.first, s.count, false});
    } else if (!comp) {
        yb.emplace(plan, step_abs0, 0u, yoco_skip, cuts);
        yv.active = yb->active();
        auto a = sc.multi ? yb->spans(20, 0, count) : yb->spans(20, batch_start, count);
        auto b = sc.multi ? yb->spans(21, 0, count) : yb->spans(21, batch_start, count);
        for (auto &s : a) yv.l20.push_back({s.first, s.count, s.kv_only});
        for (auto &s : b) yv.l21.push_back({s.first, s.count, s.kv_only});
    } else {
        yc.emplace(plan, step_abs0, 0u, yoco_skip, cuts);
        yv.active = yc->active();
        auto a = sc.multi ? yc->spans(20, 0, count) : yc->spans(20, batch_start, count);
        auto b = sc.multi ? yc->spans(21, 0, count) : yc->spans(21, batch_start, count);
        for (auto &s : b) yv.l21.push_back({s.first, s.count, s.kv_only});
        if (!sc.multi) {
            auto l = yc->layer20(batch_start, count);
            for (auto &s : l) yv.l20.push_back({s.first, s.count, s.kv_only});
        } else for (auto &s : a) yv.l20.push_back({s.first, s.count, false});
    }
    if (sc.multi) {
        yv.active = false; yv.l20.clear(); yv.l21.clear();
        yv.l20.push_back({0, count, false});
        yv.l21.push_back({0, count, false});
    }

    // l20_source gate (verbatim d164 condition fields)
    const bool batch_used1 = !sc.multi;
    const uint32_t storage_row0 = 0;
    const uint32_t slot_index = 0;
    const bool l20_source = comp && yv.active && !sc.pipe && !sc.owner && !sc.shape_ge0 &&
        !sc.cp_capture && batch_used1 && count && storage_row0 == 0 &&
        slot_index < plan.slots.size() && plan.slots[slot_index].kind == 1;
    ProjectionSlice l20_slice = prompt_shape(genE, batch_start, count, ProjectionSlice{count, 0});
    bool l20_split = l20_source && l20_slice.original > 16u;
    out.l20_source = l20_source; out.l20_split = l20_split;

    // ------------------------- persistent source --------------------------
    const uint32_t seqslot0 = 0;
    // packed/local chunk buffer indexed local batch rows r=0..count-1 (abs=abs0+r)
    std::vector<uint64_t> packed(count, 0), latent(count, 0), key(count, 0);
    std::vector<uint32_t> gstart(count), glast(count);
    auto do_source_write = [&]() -> int {
        SeqState &sq = sim.st[sc.multi ? 0 : 0];
        if (sc.multi) {
            // multi: per-run seqslot/table writes
            uint32_t rowbase = 0;
            for (size_t ri = 0; ri < sc.runs.size(); ++ri) {
                const auto &mr = sc.runs[ri];
                SeqState &ms = sim.st[ri];
                ms.ps.ensure(mr.abs0, mr.count);
                for (uint32_t r = 0; r < mr.count; ++r) {
                    uint32_t abs = mr.abs0 + r, idx = rowbase + r;
                    packed[idx] = tag_pk(uint32_t(ri), abs);
                    latent[idx] = tag_lt(uint32_t(ri), abs);
                    key[idx] = tag_ky(uint32_t(ri), abs);
                    gstart[idx] = glast[idx] = abs;
                    ms.ps.write_latent(HM_SOURCE_20, abs, latent[idx]);
                    ms.ps.write_key(HM_SOURCE_20, abs, key[idx]);
                }
                rowbase += mr.count;
            }
            return HM_ENGINE_OK;
        }
        sq.ps.ensure(abs0, count);
        for (uint32_t r = 0; r < count; ++r) {
            if (sc.prepass_fail_at_local >= 0 && int(r) == sc.prepass_fail_at_local) {
                out.status = HM_ENGINE_E_HIP; out.err_stage = "pack_window"; out.err_row = abs0 + r;
                return out.status;
            }
            uint32_t abs = abs0 + r;
            packed[r] = tag_pk(seqslot0, abs);
            latent[r] = tag_lt(seqslot0, abs);
            key[r] = tag_ky(seqslot0, abs);
            gstart[r] = glast[r] = abs;
            if (sc.drop_page_mutant && comp && abs == sc.drop_page_abs) {
                // mutant: omit pack_pages write for this late prefix row
            } else if (sc.malformed20.count(abs))
                sq.ps.malformed_lat.insert(PageStore::lk(HM_SOURCE_20, sq.ps.table[abs / kWindow], abs % kWindow));
            else {
                sq.ps.write_latent(HM_SOURCE_20, abs, latent[r]);
                sq.ps.write_key(HM_SOURCE_20, abs, key[r]);
            }
        }
        return HM_ENGINE_OK;
    };
    // source pass happens before spans in composed split; fallback full span writes
    if (l20_split) {
        int st = do_source_write();
        if (st != HM_ENGINE_OK) return st;
    }

    // result row arrays
    out.packed = packed; out.lat_tag.assign(count, 0); out.key_tag.assign(count, 0);
    out.gstart = gstart; out.glast = glast;
    out.q.resize(count);
    out.l21.resize(count);
    // absolute row helper -> step local row index (for plan rows) = abs - abs0? for single yes
    // query span function
    auto query_span = [&](uint32_t part_first_step, uint32_t n, bool source_already,
                          bool query_only, bool kv_only, uint32_t rel,
                          const std::vector<uint32_t> &capture_ends) -> int {
        const uint32_t absP = step_abs0 + part_first_step;
        if (kv_only) {
            if (sc.multi) return HM_ENGINE_OK;
            if (sc.ring_skip_mutant && comp) return HM_ENGINE_OK; // mutant: skip kv_only ring update
            SeqState &sq = sim.st[0];
            uint32_t tail = std::min(n, uint32_t(kWindow));
            uint32_t skip = n - tail;
            for (uint32_t r = 0; r < tail; ++r)
                sq.ring[20][(absP + skip + r) % kWindow] = packed[rel + skip + r];
            return HM_ENGINE_OK;
        }
        if (!source_already && !sc.multi) {
            // non-query-only full span (fallback baseline) writes source here
            int st = do_source_write();
            if (st != HM_ENGINE_OK) return st;
            out.packed = packed; out.gstart = gstart; out.glast = glast;
        }
        // build choice
        Run run{};
        run.slot_index = 0; run.row0 = 0; run.count = n; run.p0 = absP; run.seqslot = 0;
        Lane clane = lane;
        if (sc.flag_scratch_off) clane.tmp_bf16 = reinterpret_cast<uint16_t *>(uintptr_t(0x1001));
        Choice ch;
        if (sc.multi) {
            // multi handled outside
            ch.path = Path::PER_BATCH;
            ch.w_start = absP >= 127 ? absP - 127 : 0;
            ch.w_end = absP + n - 1; ch.win_span = ch.w_end - ch.w_start + 1;
            ch.stride = 128 + 512;
            ch.n_run = ch.w_end + 1;
        } else {
            int cr_override = sc.cr2_mutant ? 2 : 0;
            bool has_cap = false;
            for (uint32_t ce : capture_ends) if (ce > absP && ce <= absP + n) has_cap = true;
            ch = comp ? choose(clane, run, 20, has_cap, cr_override)
                      : choose_base(clane, run, 20, has_cap);
            if (sc.flag_selected) { ch.selected = true; ch.split_use = false; ch.path = Path::PER_BATCH; }
            if (sc.flag_prefill_off) { ch.split_use = false; ch.path = Path::PER_BATCH; }
            if (comp && !ch.selected && !sc.dist && sc.scratch_ok && !sc.flag_selected &&
                !sc.flag_prefill_off) {
                // ensure expected split_use path unless mutant overrides already
            }
        }
        const int cr = sc.multi ? 1 : ((sc.cr2_mutant && comp) ? 2 : compress_ratio(20));
        uint32_t ptr_off = 0;
        if (!sc.multi) {
            ptr_off = query_only ? rel : 0;
            if (sc.packed0_mutant && query_only) ptr_off = 0;
        } else {
            ptr_off = rel; // multi packed full step local? packed indexed chunk step rows 0..count; run rows step local
        }
        // window_tmp tags
        std::vector<uint64_t> win_tags(ch.win_span, 0);
        for (uint32_t wi = 0; wi < ch.win_span; ++wi) {
            uint32_t pos = ch.w_start + wi;
            if (pos < absP) {
                int slot = sc.multi ? int(rel) : 0; // dummy, multi handled separately
                (void)slot;
                // find seq slot for this absP in multi
                uint32_t sidx = 0;
                if (sc.multi) {
                    uint32_t rb = 0;
                    for (size_t ri = 0; ri < sc.runs.size(); ++ri) {
                        if (absP >= sc.runs[ri].abs0 && absP < sc.runs[ri].abs0 + sc.runs[ri].count) sidx = uint32_t(ri);
                    }
                    (void)rb;
                    int rslot = int(sidx);
                    win_tags[wi] = sim.st[rslot].ring[20][pos % kWindow];
                } else {
                    win_tags[wi] = sim.st[0].ring[20][pos % kWindow];
                }
            } else {
                int64_t pidx = int64_t(ptr_off) + int64_t(pos - absP);
                if (pidx >= 0 && pidx < (int64_t)packed.size()) win_tags[wi] = packed[size_t(pidx)];
                else win_tags[wi] = H(T_ZERO, 0x00dead, pos);
            }
        }
        // captures from window_tmp before update
        for (uint32_t end : capture_ends) {
            if (end > absP && end <= absP + n) {
                std::array<uint64_t, kWindow> snap{};
                int64_t base = int64_t(end) - kWindow - int64_t(ch.w_start);
                for (uint32_t c = 0; c < uint32_t(kWindow); ++c) {
                    int64_t wi = base + c;
                    snap[c] = (wi >= 0 && wi < (int64_t)win_tags.size()) ? win_tags[size_t(wi)] : 0;
                }
                out.captures[end] = snap;
            }
        }
        // ring update tail (only non-multi here; multi per-run handled)
        if (!sc.multi) {
            SeqState &sq = sim.st[0];
            uint32_t tail = std::min(n, uint32_t(kWindow));
            uint32_t skip = n - tail;
            for (uint32_t r = 0; r < tail; ++r) {
                int64_t pidx = int64_t(ptr_off) + skip + r;
                uint64_t tag = (pidx >= 0 && pidx < (int64_t)packed.size()) ? packed[size_t(pidx)] : 0;
                sq.ring[20][(absP + skip + r) % kWindow] = tag;
            }
        }
        // picks for span rows
        const uint32_t end_pos = absP + n;
        const uint32_t dense_ref = dense_ref_for(absP, n, cr);
        std::vector<uint32_t> picks_flat(size_t(n) * kIndexTopK);
        std::vector<uint64_t> qtags(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint64_t qq = tag_q(seqslot0, absP + i);
            qtags[i] = qq;
            auto p = make_picks(absP + i, cr, end_pos, dense_ref);
            std::memcpy(&picks_flat[size_t(i) * kIndexTopK], p.data(), kIndexTopK * 4);
        }
        // need_idx_q for this span runs
        bool need_idx_q = ((absP + n) / uint32_t(cr)) > uint32_t(kIndexTopK);
        // kvseq computation
        std::vector<std::vector<uint64_t>> kvseq;
        SplitOut spout;
        const PageStore &ps = sim.st[0].ps;
        if (ch.path == Path::SPLIT) {
            out.split_runs++;
            FaultCfg fc; fc.map_mutant = sc.split_map_mutant;
            PageStore ps_mut = ps;
            for (uint32_t g : sc.malformed20) {
                // page/rp under current table
                if (g / kWindow < uint32_t(kPageTableStride)) {
                    uint32_t page = ps_mut.table[g / kWindow];
                    if (page < ps_mut.page_count)
                        ps_mut.malformed_lat.insert(PageStore::lk(HM_SOURCE_20, page, g % kWindow));
                }
            }
            spout = exec_split(ch, absP, n, uint32_t(cr), 20, HM_SOURCE_20, win_tags, ps_mut,
                               picks_flat, qtags, false, fc);
            out.split_info = spout;
            if (spout.status != HM_ENGINE_OK) {
                out.status = spout.status; out.err_stage = "split_run"; out.err_row = absP; return spout.status;
            }
            kvseq = spout.kvseq;
        } else if (ch.path == Path::SHARED) {
            build_shared(ch, win_tags, absP, n, cr, HM_SOURCE_20, ps, picks_flat, kvseq);
        } else if (ch.path == Path::PER_BATCH) {
            build_perbatch(win_tags, ch.w_start, absP, n, cr, HM_SOURCE_20, ps, picks_flat, qtags, kvseq);
        } else {
            build_single(win_tags, ch.w_start, absP, n, cr, HM_SOURCE_20, ps, picks_flat, kvseq);
        }
        // row records
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t abs = absP + i;
            const int64_t rloc = int64_t(abs) - int64_t(abs0);
            if (rloc < 0 || rloc >= int64_t(count)) continue;
            RowQ &rq = out.q[size_t(rloc)];
            rq.did = true;
            rq.xn = tag_xn(seqslot0, abs);
            rq.q = qtags[i];
            rq.iq = need_idx_q ? H(T_IQ, seqslot0, abs) : 0;
            rq.iw = need_idx_q ? H(T_IW, seqslot0, abs) : 0;
            rq.len = need_idx_q ? (abs + 1u) / uint32_t(cr) : 0;
            rq.path = ch.path;
            rq.split_use = ch.split_use; rq.selected = ch.selected;
            rq.distributed = ch.distributed; rq.tier1 = ch.tier1_direct;
            rq.layout = ch.layout;
            rq.picks.assign(picks_flat.begin() + size_t(i) * kIndexTopK,
                            picks_flat.begin() + size_t(i + 1) * kIndexTopK);
            rq.kvseq = std::move(kvseq[i]);
            rq.att = fold_attn(rq.q, rq.kvseq);
            rq.wo = H(T_WO, seqslot0, abs, rq.att);
            rq.ffn = H(T_FFN, seqslot0, abs, rq.xn, rq.att);
            rq.h20 = H(T_H20, seqslot0, abs, rq.xn, rq.wo, rq.ffn);
        }
        return HM_ENGINE_OK;
    };

    // capture ends = cuts + E
    std::vector<uint32_t> cap_ends = sc.cut_list;
    if (sc.E % uint32_t(kWindow) == 0) cap_ends.push_back(sc.E);
    std::sort(cap_ends.begin(), cap_ends.end());
    cap_ends.erase(std::unique(cap_ends.begin(), cap_ends.end()), cap_ends.end());

    if (sc.multi) {
        // multi path: source already written; each run processed as per-run full span,
        // no split (multi gate), rings per run, captures E per run.
        uint32_t rowbase = 0;
        for (size_t ri = 0; ri < sc.runs.size(); ++ri) {
            const auto &mr = sc.runs[ri];
            SeqState &ms = sim.st[ri];
            // packed buffer offset rowbase; subwindow
            uint32_t p0 = mr.abs0, n = mr.count;
            uint32_t w_start = p0 >= 127 ? p0 - 127 : 0, w_end = p0 + n - 1;
            uint32_t win = w_end - w_start + 1;
            std::vector<uint64_t> win_tags(win, 0);
            for (uint32_t wi = 0; wi < win; ++wi) {
                uint32_t pos = w_start + wi;
                if (pos < p0) win_tags[wi] = ms.ring[20][pos % kWindow];
                else win_tags[wi] = packed[rowbase + (pos - p0)];
            }
            for (uint32_t end : cap_ends) {
                if (end > p0 && end <= p0 + n) {
                    std::array<uint64_t, kWindow> snap{};
                    int64_t base = int64_t(end) - kWindow - int64_t(w_start);
                    for (uint32_t c = 0; c < uint32_t(kWindow); ++c) {
                        int64_t wi = base + c;
                        snap[c] = (wi >= 0 && wi < (int64_t)win_tags.size()) ? win_tags[size_t(wi)] : 0;
                    }
                    out.captures[end] = snap;
                }
            }
            uint32_t tail = std::min(n, uint32_t(kWindow)), skip = n - tail;
            for (uint32_t r = 0; r < tail; ++r)
                ms.ring[20][(p0 + skip + r) % kWindow] = packed[rowbase + skip + r];
            const uint32_t cr = 1;
            std::vector<uint32_t> picks_flat(size_t(n) * kIndexTopK);
            std::vector<uint64_t> qtags(n);
            uint32_t dense_ref = dense_ref_for(p0, n, cr);
            for (uint32_t i = 0; i < n; ++i) {
                qtags[i] = tag_q(uint32_t(ri), p0 + i);
                auto p = make_picks(p0 + i, cr, p0 + n, dense_ref);
                std::memcpy(&picks_flat[size_t(i) * kIndexTopK], p.data(), kIndexTopK * 4);
            }
            std::vector<std::vector<uint64_t>> kvseq;
            build_perbatch(win_tags, w_start, p0, n, cr, HM_SOURCE_20, ms.ps, picks_flat, qtags, kvseq);
            bool need_iq = ((p0 + n) / cr) > uint32_t(kIndexTopK);
            for (uint32_t i = 0; i < n; ++i) {
                RowQ &rq = out.q[rowbase + i];
                rq.did = true; rq.xn = tag_xn(uint32_t(ri), p0 + i); rq.q = qtags[i];
                rq.iq = need_iq ? H(T_IQ, uint32_t(ri), p0 + i) : 0;
                rq.iw = need_iq ? H(T_IW, uint32_t(ri), p0 + i) : 0;
                rq.len = need_iq ? p0 + i + 1 : 0;
                rq.path = Path::MULTI;
                rq.picks.assign(picks_flat.begin() + size_t(i) * kIndexTopK,
                                picks_flat.begin() + size_t(i + 1) * kIndexTopK);
                rq.kvseq = std::move(kvseq[i]);
                rq.att = fold_attn(rq.q, rq.kvseq);
                rq.wo = H(T_WO, uint32_t(ri), p0 + i, rq.att);
                rq.ffn = H(T_FFN, uint32_t(ri), p0 + i, rq.xn, rq.att);
                rq.h20 = H(T_H20, uint32_t(ri), p0 + i, rq.xn, rq.wo, rq.ffn);
            }
            rowbase += n;
        }
    } else {
        const bool source_done = l20_split;
        for (const auto &part : yv.l20) {
            const uint32_t rel = part.first - batch_start;
            int st = query_span(part.first, part.count, source_done || part.kv, l20_split,
                                part.kv, rel, part.kv ? std::vector<uint32_t>{} : cap_ends);
            if (st != HM_ENGINE_OK) return st;
        }
    }

    // ------------------------- layer21 model ------------------------------
    // layer21 uses yoco spans(21) (or full for multi); pointwise compare boundary.
    std::vector<uint8_t> h20v(count, 0);
    std::vector<uint64_t> h20t(count, 0);
    for (uint32_t r = 0; r < count; ++r)
        if (out.q[r].did) { h20v[r] = 1; h20t[r] = out.q[r].h20; }
    // packed21 buffer local span reuse per layer21 part
    std::vector<uint64_t> pk21(count, 0);
    if (sc.multi) {
        // full span layer21 all rows, per-run ring update (approximate but baseline==cand)
        uint32_t rowbase = 0;
        for (size_t ri = 0; ri < sc.runs.size(); ++ri) {
            const auto &mr = sc.runs[ri];
            SeqState &ms = sim.st[ri];
            uint32_t p0 = mr.abs0, n = mr.count;
            uint32_t w_start = p0 >= 127 ? p0 - 127 : 0, w_end = p0 + n - 1;
            uint32_t win = w_end - w_start + 1;
            std::vector<uint64_t> pkv(n, 0), win_tags(win, 0);
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t h = h20v[rowbase + i] ? h20t[rowbase + i] : 0;
                pkv[i] = H(T_L21PK, uint32_t(ri), p0 + i, h);
            }
            for (uint32_t wi = 0; wi < win; ++wi) {
                uint32_t pos = w_start + wi;
                win_tags[wi] = pos < p0 ? ms.ring[21][pos % kWindow] : pkv[pos - p0];
            }
            uint32_t temp = 0; (void)temp;
            std::vector<uint32_t> picks_flat(size_t(n) * kIndexTopK);
            // layer21 picks from layer20 row picks (already there)
            for (uint32_t i = 0; i < n; ++i)
                std::memcpy(&picks_flat[size_t(i) * kIndexTopK], out.q[rowbase + i].picks.data(), kIndexTopK * 4);
            std::vector<std::vector<uint64_t>> kvseq;
            std::vector<uint64_t> dummy_q(n);
            build_perbatch(win_tags, w_start, p0, n, 1, HM_SOURCE_20, ms.ps, picks_flat, dummy_q, kvseq);
            for (uint32_t i = 0; i < n; ++i) {
                uint64_t li = H(T_L21Q, uint32_t(ri), p0 + i, h20t[rowbase + i]);
                uint64_t a = fold_attn(li, kvseq[i]);
                RowL21 &lr = out.l21[rowbase + i];
                lr.pk = true; lr.full = true; lr.missing_h20 = !h20v[rowbase + i];
                lr.pk_tag = pkv[i];
                lr.h = H(T_L21H, uint32_t(ri), p0 + i, h20t[rowbase + i], a);
            }
            uint32_t tail = std::min(n, uint32_t(kWindow)), skip = n - tail;
            for (uint32_t r = 0; r < tail; ++r)
                ms.ring[21][(p0 + skip + r) % kWindow] = pkv[skip + r];
            rowbase += n;
        }
    } else {
        SeqState &sq = sim.st[0];
        // process layer21 parts; each part uses its own temp packed segment, ring21 carries
        for (const auto &part : yv.l21) {
            const uint32_t absP = step_abs0 + part.first;
            const uint32_t n = part.count;
            // pack21 for this part
            std::vector<uint64_t> pkv(n, 0);
            bool any_missing = false;
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t abs = absP + i;
                int64_t rl = int64_t(abs) - int64_t(abs0);
                bool hv = rl >= 0 && rl < int64_t(count) && h20v[size_t(rl)];
                if (!hv) any_missing = true;
                uint64_t ht = hv ? h20t[size_t(rl)] : 0;
                pkv[i] = H(T_L21PK, seqslot0, abs, ht);
            }
            // window build / capture? layer21 captures not needed; ring update
            uint32_t p0 = absP;
            if (part.kv) {
                uint32_t tail = std::min(n, uint32_t(kWindow)), skip = n - tail;
                for (uint32_t r = 0; r < tail; ++r)
                    sq.ring[21][(p0 + skip + r) % kWindow] = pkv[skip + r];
                // kv_only prologue does no query/FFN; record pk per row
                for (uint32_t i = 0; i < n; ++i) {
                    int64_t rl = int64_t(p0 + i) - int64_t(abs0);
                    if (rl < 0 || rl >= int64_t(count)) continue;
                    RowL21 &lr = out.l21[size_t(rl)];
                    lr.pk = true; lr.full = false; lr.missing_h20 = any_missing && !h20v[size_t(rl)];
                    lr.pk_tag = pkv[i];
                }
            } else {
                uint32_t w_start = p0 >= 127 ? p0 - 127 : 0, w_end = p0 + n - 1;
                uint32_t win = w_end - w_start + 1;
                std::vector<uint64_t> win_tags(win, 0);
                for (uint32_t wi = 0; wi < win; ++wi) {
                    uint32_t pos = w_start + wi;
                    win_tags[wi] = pos < p0 ? sq.ring[21][pos % kWindow] : pkv[pos - p0];
                }
                uint32_t tail = std::min(n, uint32_t(kWindow)), skip = n - tail;
                for (uint32_t r = 0; r < tail; ++r)
                    sq.ring[21][(p0 + skip + r) % kWindow] = pkv[skip + r];
                // picks from layer20 rows
                std::vector<uint32_t> picks_flat(size_t(n) * kIndexTopK);
                for (uint32_t i = 0; i < n; ++i) {
                    int64_t rl = int64_t(p0 + i) - int64_t(abs0);
                    if (rl >= 0 && rl < int64_t(count) && out.q[size_t(rl)].did)
                        std::memcpy(&picks_flat[size_t(i) * kIndexTopK], out.q[size_t(rl)].picks.data(), kIndexTopK * 4);
                }
                std::vector<std::vector<uint64_t>> kvseq;
                std::vector<uint64_t> dummy_q(n);
                build_perbatch(win_tags, w_start, p0, n, 1, HM_SOURCE_20, sq.ps, picks_flat, dummy_q, kvseq);
                for (uint32_t i = 0; i < n; ++i) {
                    int64_t rl = int64_t(p0 + i) - int64_t(abs0);
                    if (rl < 0 || rl >= int64_t(count)) continue;
                    bool hv = h20v[size_t(rl)];
                    uint64_t ht = hv ? h20t[size_t(rl)] : 0;
                    uint64_t li = H(T_L21Q, seqslot0, p0 + i, ht);
                    uint64_t a = fold_attn(li, kvseq[i]);
                    RowL21 &lr = out.l21[size_t(rl)];
                    lr.pk = true; lr.full = true; lr.missing_h20 = !hv;
                    lr.pk_tag = pkv[i];
                    lr.h = H(T_L21H, seqslot0, p0 + i, ht, a);
                }
            }
        }
    }

    // ---------------------- post state captures ---------------------------
    if (!sc.multi) {
        SeqState &sq = sim.st[0];
        // resolve row state tags after all writes
        for (uint32_t r = 0; r < count; ++r) {
            uint32_t abs = abs0 + r;
            auto lr = sq.ps.resolve(HM_SOURCE_20, abs);
            out.lat_tag[r] = lr.missing ? 0 : lr.tag;
            out.key_tag[r] = [&]() {
                auto kr = sq.ps.resolve_key(HM_SOURCE_20, abs);
                return kr.missing ? 0 : kr.tag;
            }();
        }
        for (uint32_t lg = abs0 / kWindow; lg <= (abs0 + count - 1) / kWindow; ++lg)
            out.touched_pages.push_back({lg, sq.ps.table[lg]});
        out.ring20 = sq.ring[20];
        out.ring21 = sq.ring[21];
    } else {
        // resolve multi row state with slot-specific ps
        uint32_t rowbase = 0;
        for (size_t ri = 0; ri < sc.runs.size(); ++ri) {
            const auto &mr = sc.runs[ri];
            SeqState &ms = sim.st[ri];
            for (uint32_t r = 0; r < mr.count; ++r) {
                uint32_t abs = mr.abs0 + r, idx = rowbase + r;
                auto lr = ms.ps.resolve(HM_SOURCE_20, abs);
                out.lat_tag[idx] = lr.missing ? 0 : lr.tag;
                auto kr = ms.ps.resolve_key(HM_SOURCE_20, abs);
                out.key_tag[idx] = kr.missing ? 0 : kr.tag;
            }
            for (uint32_t lg = mr.abs0 / kWindow; lg <= (mr.abs0 + mr.count - 1) / kWindow; ++lg)
                out.touched_pages.push_back({lg, ms.ps.table[lg]});
            rowbase += mr.count;
        }
    }
    // expected live rows for composed vs baseline compare (planner reference)
    {
        // true law planner comp spans(20) layer20; computed by caller compare.
        out.live_expected = 0;
    }
    return HM_ENGINE_OK;
}

// Compare baseline vs candidate chunk, earliest violation in row-major order.
static void compare_chunk(uint32_t chunk_id, const Scenario &sc, const ChunkOut &base,
                          const ChunkOut &cand, Viol &v,
                          const std::vector<uint8_t> &expected_live) {
    const uint32_t count = uint32_t(base.packed.size());
    auto eq = [&](uint32_t r, const char *stage, uint64_t a, uint64_t b, uint32_t col = 0) {
        if (!v.bad && a != b) set_viol(v, chunk_id, r, stage, col, a, b);
    };
    for (uint32_t r = 0; r < count; ++r) {
        eq(r, "packed", base.packed[r], cand.packed[r]);
        eq(r, "latent", base.lat_tag[r], cand.lat_tag[r]);
        eq(r, "key", base.key_tag[r], cand.key_tag[r]);
        eq(r, "gstart", base.gstart[r], cand.gstart[r]);
        eq(r, "glast", base.glast[r], cand.glast[r]);
        const RowQ &b = base.q[r], &c = cand.q[r];
        if (b.did != c.did) {
            if (v.bad) {}
            else if (!c.did && expected_live[r]) set_viol(v, chunk_id, r, "missing_live_query", 0, 1, 0);
            else if (c.did && !expected_live[r]) set_viol(v, chunk_id, r, "extra_live_query", 0, 0, 1);
        }
        if (b.did && c.did) {
            eq(r, "xnorm", b.xn, c.xn);
            eq(r, "q", b.q, c.q);
            eq(r, "idx_q", b.iq, c.iq);
            eq(r, "idx_w", b.iw, c.iw);
            eq(r, "length", b.len, c.len);
            if (b.picks.size() == c.picks.size()) {
                for (uint32_t t = 0; t < b.picks.size() && !v.bad; ++t)
                    if (b.picks[t] != c.picks[t]) set_viol(v, chunk_id, r, "pick", t, b.picks[t], c.picks[t]);
            } else if (!v.bad) set_viol(v, chunk_id, r, "pick_len", 0, b.picks.size(), c.picks.size());
            if (b.kvseq.size() == c.kvseq.size()) {
                for (uint32_t col = 0; col < b.kvseq.size() && !v.bad; ++col)
                    if (b.kvseq[col] != c.kvseq[col])
                        set_viol(v, chunk_id, r, "kvseq_tag", col, b.kvseq[col], c.kvseq[col]);
            } else if (!v.bad) set_viol(v, chunk_id, r, "kvseq_len", 0, b.kvseq.size(), c.kvseq.size());
            eq(r, "attn_out", b.att, c.att);
            eq(r, "wo", b.wo, c.wo);
            eq(r, "ffn", b.ffn, c.ffn);
            eq(r, "h20", b.h20, c.h20);
        }
        // layer21 boundary
        const RowL21 &lb = base.l21[r], &lc = cand.l21[r];
        if (lb.pk != lc.pk) {
            if (!v.bad) set_viol(v, chunk_id, r, "l21_pk_presence", 0, lb.pk ? 1 : 0, lc.pk ? 1 : 0);
        }
        if (lb.pk && lc.pk) {
            if (lb.missing_h20 && !lc.missing_h20) {}
            if (!lc.missing_h20 && lb.missing_h20) {}
            if (!lb.missing_h20 && lc.missing_h20)
                set_viol(v, chunk_id, r, "l21_missing_h20", 0, 0, 1);
            eq(r, "l21_pk", lb.pk_tag, lc.pk_tag);
            if (lb.full != lc.full) set_viol(v, chunk_id, r, "l21_full_presence", 0, lb.full, lc.full);
            if (lb.full && lc.full) eq(r, "l21_out", lb.h, lc.h);
        }
    }
    if (!v.bad) {
        for (auto &kv : base.captures) {
            auto it = cand.captures.find(kv.first);
            if (it == cand.captures.end()) { set_viol(v, chunk_id, count, "capture_missing", kv.first, 1, 0); break; }
            for (uint32_t c = 0; c < uint32_t(kWindow); ++c)
                if (kv.second[c] != it->second[c]) { set_viol(v, chunk_id, count, "capture_slot", c, kv.second[c], it->second[c], "end=" + std::to_string(kv.first)); break; }
            if (v.bad) break;
        }
    }
    if (!v.bad) {
        for (uint32_t s = 0; s < uint32_t(kWindow); ++s)
            if (base.ring20[s] != cand.ring20[s]) { set_viol(v, chunk_id, count, "ring20", s, base.ring20[s], cand.ring20[s]); break; }
    }
    if (!v.bad) {
        for (uint32_t s = 0; s < uint32_t(kWindow); ++s)
            if (base.ring21[s] != cand.ring21[s]) { set_viol(v, chunk_id, count, "ring21", s, base.ring21[s], cand.ring21[s]); break; }
    }
    if (!v.bad) {
        if (base.touched_pages.size() != cand.touched_pages.size()) set_viol(v, chunk_id, count, "pages_len", 0, base.touched_pages.size(), cand.touched_pages.size());
        else for (size_t i = 0; i < base.touched_pages.size(); ++i) {
            if (base.touched_pages[i].first != cand.touched_pages[i].first || base.touched_pages[i].second != cand.touched_pages[i].second) {
                set_viol(v, chunk_id, count, "page_table", uint32_t(i), base.touched_pages[i].second, cand.touched_pages[i].second, "lg=" + std::to_string(base.touched_pages[i].first));
                break;
            }
        }
    }
}

// -------------------------- scenarios runner -------------------------------
struct RunReport {
    Viol viol;
    uint32_t chunks = 0;
    uint64_t total_cols = 0;
    int split_runs = 0, split_cols = 0, split_rows = 0;
    int base_split_runs = 0;
    uint32_t l20_split_chunks = 0;
    Path last_cand_path = Path::SINGLE;
    Choice last_cand_choice{}, last_base_choice{};
    std::vector<std::string> notes;
};

static RunReport run_scenario(const Scenario &sc, uint32_t only_chunk = UINT32_MAX) {
    Sim base, cand;
    base.init(&sc, false); cand.init(&sc, true);
    RunReport rep;
    // precompute expected live rows law from YP_comp for each chunk
    for (uint32_t ci = 0; ci < sc.chunks.size(); ++ci) {
        if (only_chunk != UINT32_MAX && ci != only_chunk) continue;
        const auto &cs = sc.chunks[ci];
        StepPlan plan;
        SlotMeta sm{}; sm.kind = sc.slot_kind; sm.total_prompt_tokens = sc.E;
        sm.late_flags = sc.late ? 1u : 0u;
        plan.slots.push_back(sm);
        plan.spec_verify = sc.spec_verify; plan.n_image_rows = sc.n_image_rows;
        plan.rows.resize(cs.batch_start + cs.count);
        for (uint32_t r = 0; r < plan.rows.size(); ++r) { plan.rows[r].abs_pos = cs.step_abs0 + r; plan.rows[r].slot_index = 0; }
        PrefixCuts cuts{};
        for (size_t i = 0; i < sc.cut_list.size() && i < cuts.size(); ++i) cuts[i] = sc.cut_list[i];
        YP_comp yc(plan, cs.step_abs0, 0u, sc.yoco_enabled, cuts);
        std::vector<uint8_t> live(cs.count, 0);
        // law: l20_split gate as composed source code
        bool l20_source = yc.active() && !sc.pipe && !sc.owner && !sc.shape_ge0 && !sc.cp_capture &&
                          !sc.multi && cs.count && sc.slot_kind == 1;
        ProjectionSlice sl = prompt_shape(Engine{nullptr, sc.pipe, plan}, cs.batch_start, cs.count, ProjectionSlice{cs.count, 0});
        bool split = l20_source && sl.original > 16u;
        if (split) {
            auto spans = yc.layer20(cs.batch_start, cs.count);
            for (auto &sp : spans) if (!sp.kv_only)
                for (uint32_t i = 0; i < sp.count; ++i) live[size_t(sp.first - cs.batch_start) + i] = 1;
        } else {
            for (auto &r : live) r = 1;
        }
        ChunkOut bo, co;
        Scenario::C cc = cs;
        int bst = run_step(base, sc, ci, cc, bo);
        int cst = run_step(cand, sc, ci, cc, co);
        rep.chunks++;
        if (bst != cst) {
            if (!rep.viol.bad) set_viol(rep.viol, ci, 0, "status", 0, bst, cst);
        } else if (bst != HM_ENGINE_OK) {
            if (!rep.viol.bad && (bo.err_stage != co.err_stage || bo.err_row != co.err_row))
                set_viol(rep.viol, ci, bo.err_row, "err_stage", 0, 0, 1, bo.err_stage + "/" + std::to_string(bo.err_row) + " vs " + co.err_stage + "/" + std::to_string(co.err_row));
        } else {
            compare_chunk(ci, sc, bo, co, rep.viol, live);
        }
        for (uint32_t r = 0; r < cs.count; ++r) {
            if (r < bo.q.size() && bo.q[r].did) { rep.total_cols += bo.q[r].kvseq.size(); rep.base_split_runs += bo.q[r].split_use ? 1 : 0; }
        }
        rep.split_runs += co.split_runs;
        if (co.l20_split) rep.l20_split_chunks++;
        rep.split_cols += int(co.split_info.cols);
        for (uint32_t r = 0; r < cs.count; ++r) if (r < co.q.size() && co.q[r].split_use) rep.split_rows++;
        if (cs.count && co.q.size() >= cs.count) {
            auto &q = co.q[cs.count - 1];
            rep.last_cand_path = q.path; rep.last_cand_choice.split_use = q.split_use;
            rep.last_cand_choice.layout = q.layout; rep.last_cand_choice.selected = q.selected;
            rep.last_cand_choice.distributed = q.distributed;
            rep.last_cand_choice.tier1_direct = q.tier1;
        }
        if (bo.q.size() >= cs.count && bo.q[cs.count - 1].did) rep.last_base_choice.path = bo.q[cs.count - 1].path;
    }
    return rep;
}

// print helper
static void print_viol(const char *label, const Viol &v, const char *scope = "") {
    if (!v.bad) { std::printf("PASS %s%s\n", label, scope); return; }
    std::printf("VIOLATION %s%s chunk=%u row=%u stage=%s col=%u exp=0x%016" PRIx64 " got=0x%016" PRIx64 "%s%s\n",
                label, scope, v.chunk, v.row, v.stage.c_str(), v.col, v.exp, v.got,
                v.note.empty() ? "" : " note=", v.note.c_str());
}

// ------------------------------- tests -------------------------------------
static int g_checks = 0, g_fails = 0;
#define CK(cond, msg) do { ++g_checks; if (!(cond)) { ++g_fails; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); } } while (0)

static bool check_plan_inactive(const SplitKvPlan &p) {
    return !p.use && !p.layout.usable() && !p.layout.win_span && !p.layout.dense &&
           !p.layout.overflow && !p.layout.split && !p.layout.slots;
}

static void test_plan() {
    // C18 golden cr2
    auto req = [](uint32_t p0, uint32_t count, uint32_t cr) {
        SplitKvRequest q{}; q.p0 = p0; q.count = count; q.cr = cr; q.prefill = true;
        q.scratch_aligned = true; return q;
    };
    auto gbase = split_kv_plan_base(req(405504, 4096, 2));
    auto gcomp = split_kv_plan(req(405504, 4096, 2));
    CK(gbase.use && gcomp.use, "cr2 golden use");
    CK(gcomp.layout.win_span == 4223 && gcomp.layout.dense == 159777 &&
       gcomp.layout.overflow == 45023 && gcomp.layout.split == kSoloKvWidth &&
       gcomp.layout.slots == 209023, "cr2 golden layout");
    CK(split_kv_batch_rows(405504, 4096, 2) == 2109376 && (4223u + 204800u) == 209023,
       "cr2 golden rows");
    CK(gcomp.layout.win_span == gbase.layout.win_span && gcomp.layout.dense == gbase.layout.dense &&
       gcomp.layout.overflow == gbase.layout.overflow && gcomp.layout.split == gbase.layout.split &&
       gcomp.layout.slots == gbase.layout.slots && gcomp.use == gbase.use, "cr2 base==comp");
    // 2x boundary count 801 at p0=409600
    for (uint32_t c = 1; c <= 801; ++c) {
        auto a = split_kv_plan_base(req(409600, c, 2));
        auto b = split_kv_plan(req(409600, c, 2));
        if (a.use != (c >= 801) || b.use != a.use) CK(false, "cr2 start boundary");
    }
    // cr1 golden live split E=167936 p0=165377 count=2559
    auto r1b = split_kv_plan_base(req(165377, 2559, 1));
    auto r1c = split_kv_plan(req(165377, 2559, 1));
    CK(check_plan_inactive(r1b), "c18 rejects cr1");
    CK(r1c.use, "cr1 live plan use");
    CK(r1c.layout.win_span == 2686 && r1c.layout.dense == 161314 &&
       r1c.layout.overflow == 6622 && r1c.layout.split == kSoloKvWidth &&
       r1c.layout.slots == 170622, "cr1 live layout");
    CK(r1c.layout.overflow <= 65280, "cr1 tail cap");
    // exact 2x gain gate scan cr1 -- search both sides
    unsigned exact = 0, use_true = 0, usable_not_use = 0;
    for (uint32_t c = 2; c <= 4096; c += 7) {
        for (uint32_t p0 : {165377u, 166000u, 180000u, 409600u}) {
            auto p = split_kv_plan(req(p0, c, 1));
            if (p.use) { ++use_true; CK(p.layout.usable() && (uint64_t(p.layout.win_span) + p.layout.dense + p.layout.overflow) == p.layout.slots, "cr1 use layout"); }
            else if (p.layout.usable()) {
                ++usable_not_use;
                uint64_t br = split_kv_batch_rows(p0, c, 1);
                uint64_t sr = uint64_t(p.layout.win_span) + (p0 + c);
                CK(sr * kSplitMinGain > br, "cr1 reject only if gain<thresh");
            }
        }
    }
    for (uint32_t p0 = 163000; p0 < 170000; ++p0) {
        auto p = split_kv_plan(req(p0, 640, 1));
        if (p.use && p.layout.usable()) {
            uint64_t br = split_kv_batch_rows(p0, 640, 1);
            uint64_t sr = uint64_t(p.layout.win_span) + (p0 + 640);
            if (sr * kSplitMinGain == br) ++exact;
        }
    }
    CK(use_true > 0 && usable_not_use > 0, "cr1 scan sees both sides");
    std::printf("plan cr1 scan: use_true=%u usable_not_use=%u exact2x=%u\n", use_true, usable_not_use, exact);
    // rejected flags leave layout/counters zero
    auto rejects = [&](void (*mut)(SplitKvRequest &)) {
        auto q = req(165377, 2559, 1); mut(q);
        CK(check_plan_inactive(split_kv_plan(q)), "cr1 reject clean layout");
    };
    rejects([](SplitKvRequest &q) { q.distributed = true; });
    rejects([](SplitKvRequest &q) { q.selected = true; });
    rejects([](SplitKvRequest &q) { q.prefill = false; });
    rejects([](SplitKvRequest &q) { q.scratch_aligned = false; });
    for (uint32_t cr : {0u, 3u, 4u}) { auto q = req(165377, 2559, 1); q.cr = cr; CK(check_plan_inactive(split_kv_plan(q)), "cr reject"); }
    for (uint32_t c : {0u, 1u, 4097u}) { auto q = req(165377, c, 1); CK(check_plan_inactive(split_kv_plan(q)), "count reject"); }
    { auto q = req(HM_CONTEXT_MAX - 1, 2, 1); CK(check_plan_inactive(split_kv_plan(q)), "p0 wrap reject"); }
    // overflow == 0 (short context) -> unusable
    { auto ov0 = split_kv_plan(req(385, 2615, 1));
      CK(!ov0.use && !ov0.layout.usable() && ov0.layout.overflow == 0, "cr1 overflow0 reject"); }
    // E=409600 last live -> overflow cap reject
    auto big = split_kv_plan(req(407041, 2559, 1));
    CK(check_plan_inactive(big), "cr1 400k overflow cap reject");
    std::printf("plan checks ok: golden cr2 use=%d, cr1 live slots=%u dense=%u tail=%u\n",
                int(gcomp.use), r1c.layout.slots, r1c.layout.dense, r1c.layout.overflow);
}

// helper create one-chunk scenario
static Scenario make_s1(const char *name, uint32_t E, uint32_t p0, uint32_t count,
                        uint32_t seed_pos, std::vector<uint32_t> cuts = {}) {
    Scenario s; s.name = name; s.E = E; s.cut_list = std::move(cuts);
    s.chunks.push_back({p0, 0, count});
    s.seed_pos = seed_pos;
    return s;
}

// ratio-2 split vs perbatch exact on cr2 golden shapes (layer19 source14)
static void test_ratio2_differential() {
    for (auto [p0, count] : {std::pair<uint32_t,uint32_t>{327416, 640}, {405504, 4096}}) {
        const uint32_t cr = 2, layer = 19, source = HM_SOURCE_14;
        PageStore ps; ps.slot = 0; ps.seed(0);
        // seed enough pages/groups for causal picks; source14 uses rows_per_page64
        uint32_t max_group = (p0 + count) / cr + 4;
        for (uint32_t g = 0; g < max_group; ++g) {
            uint32_t lg = g / 64;
            if (ps.table[lg] == UINT32_MAX) ps.table[lg] = ps.page_count++;
            ps.write_latent(source, g, H(0x1414, g));
            ps.write_key(source, g, H(0x1515, g));
        }
        ps.initial_pages = ps.page_count; // treat as prewritten
        Choice ch;
        Lane lane{};
        lane.plan.slots.resize(1); lane.plan.slots[0].kind = 1;
        Run run{}; run.p0 = p0; run.count = count; run.row0 = 0;
        ch = choose(lane, run, layer);
        Choice cb = choose_base(lane, run, layer);
        CK(ch.split_use && ch.path == Path::SPLIT && cb.split_use &&
           ch.layout.slots == cb.layout.slots && ch.layout.dense == cb.layout.dense &&
           ch.layout.overflow == cb.layout.overflow && ch.stride == cb.stride, "ratio2 choices equal+split");
        // window tags seeded
        std::vector<uint64_t> win_tags(ch.win_span);
        for (uint32_t i = 0; i < ch.win_span; ++i)
            win_tags[i] = H(0x20, p0 + count /*unused*/, ch.w_start + i);
        uint32_t dense_ref = ch.layout.dense;
        std::vector<uint32_t> picks(size_t(count) * kIndexTopK);
        std::vector<uint64_t> qtags(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto p = make_picks(p0 + i, cr, p0 + count, dense_ref);
            std::memcpy(&picks[size_t(i) * kIndexTopK], p.data(), kIndexTopK * 4);
            qtags[i] = tag_q(0, p0 + i);
        }
        SplitOut sp = exec_split(ch, p0, count, cr, layer, source, win_tags, ps, picks, qtags, false);
        CK(sp.status == HM_ENGINE_OK && !sp.arg_bad && sp.post == 0, "ratio2 split run ok");
        long chunks = 0;
        for (uint32_t off = 0; off < count;) { LongKvBatch b(p0 + off, count - off, cr); ++chunks; off += b.rows; }
        CK(sp.build == 1 && sp.remap == chunks && sp.attend == chunks, "ratio2 split call counts");
        // perbatch canonical
        std::vector<std::vector<uint64_t>> seq;
        build_perbatch(win_tags, ch.w_start, p0, count, cr, source, ps, picks, qtags, seq);
        Viol v;
        for (uint32_t r = 0; r < count && !v.bad; ++r) {
            if (sp.kvseq[r].size() != seq[r].size()) { set_viol(v, 0, r, "r2_len", 0, seq[r].size(), sp.kvseq[r].size()); break; }
            for (uint32_t c = 0; c < seq[r].size(); ++c)
                if (seq[r][c] != sp.kvseq[r][c]) { set_viol(v, 0, r, "r2_kvseq", c, seq[r][c], sp.kvseq[r][c]); break; }
            uint64_t base_out = fold_attn(qtags[r], seq[r]);
            if (!v.bad && base_out != sp.out[r]) set_viol(v, 0, r, "r2_out", 0, base_out, sp.out[r]);
        }
        print_viol("ratio2 p0=", v, (std::string(std::to_string(p0)) + " cnt=" + std::to_string(count)).c_str());
        CK(!v.bad, "ratio2 split==perbatch exact");
        std::printf("ratio2 p0=%u count=%u chunks=%ld cols=%lu layout(w=%u d=%u o=%u slots=%u)\n",
                    p0, count, chunks, sp.cols, ch.layout.win_span, ch.layout.dense,
                    ch.layout.overflow, ch.layout.slots);
    }
}

static void test_faults_and_inactive() {
    // S1 shape split run fault injection directly via exec_split
    uint32_t p0 = 165377, count = 2559, cr = 1;
    Choice ch; Lane lane{};
    lane.plan.slots.resize(1); lane.plan.slots[0].kind = 1;
    Run run{}; run.p0 = p0; run.count = count;
    ch = choose(lane, run, 20);
    CK(ch.split_use && ch.path == Path::SPLIT, "fault base split use");
    PageStore ps; ps.slot = 0; ps.seed(p0);
    ps.ensure(p0, count);
    for (uint32_t r = 0; r < count; ++r) {
        uint32_t abs = p0 + r;
        ps.write_latent(HM_SOURCE_20, abs, tag_lt(0, abs));
        ps.write_key(HM_SOURCE_20, abs, tag_ky(0, abs));
    }
    std::vector<uint64_t> win_tags(ch.win_span, 0);
    for (uint32_t i = 0; i < ch.win_span; ++i) {
        uint32_t pos = ch.w_start + i;
        win_tags[i] = pos < p0 ? H(0x77, pos) : tag_pk(0, pos);
    }
    std::vector<uint32_t> picks(size_t(count) * kIndexTopK);
    std::vector<uint64_t> qtags(count);
    for (uint32_t i = 0; i < count; ++i) {
        auto p = make_picks(p0 + i, cr, p0 + count, ch.layout.dense);
        std::memcpy(&picks[size_t(i) * kIndexTopK], p.data(), kIndexTopK * 4);
        qtags[i] = tag_q(0, p0 + i);
    }
    int chunks = 0;
    for (uint32_t off = 0; off < count;) { LongKvBatch b(p0 + off, count - off, cr); ++chunks; off += b.rows; }
    // build fault
    for (int st : {HM_ENGINE_E_HIP, HM_ENGINE_E_INVALID}) {
        FaultCfg fc; fc.fail_build_at = 1; fc.fail_status = st;
        auto o = exec_split(ch, p0, count, cr, 20, HM_SOURCE_20, win_tags, ps, picks, qtags, false, fc);
        CK(o.status == st && o.build == 1 && o.remap == 0 && o.attend == 0 && o.post == 0 &&
           o.events.size() == 1 && o.events[0] == 1, "build fault sequencing");
        print_viol("fault_build", Viol{}, (" status=" + std::to_string(st)).c_str());
    }
    // remap fault each chunk boundary representative (1, chunks/2, chunks)
    for (int at : {1, chunks / 2, chunks}) {
        FaultCfg fc; fc.fail_remap_at = at; fc.fail_status = HM_ENGINE_E_HIP;
        auto o = exec_split(ch, p0, count, cr, 20, HM_SOURCE_20, win_tags, ps, picks, qtags, false, fc);
        CK(o.status == HM_ENGINE_E_HIP && o.build == 1 && o.remap == at && o.attend == 0 && o.post == 0,
           "remap fault whole-batch before attend");
        std::vector<int> want{1};
        for (int i = 0; i < at; ++i) want.push_back(2);
        CK(o.events == want, "remap event order");
    }
    // attend fault at chunk1 and last
    for (int at : {1, chunks}) {
        FaultCfg fc; fc.fail_attend_at = at;
        auto o = exec_split(ch, p0, count, cr, 20, HM_SOURCE_20, win_tags, ps, picks, qtags, false, fc);
        CK(o.status == HM_ENGINE_E_HIP && o.build == 1 && o.remap == chunks && o.attend == at && o.post == 0,
           "attend fault order");
        std::vector<int> want{1};
        for (int i = 0; i < chunks; ++i) want.push_back(2);
        for (int i = 0; i < at; ++i) want.push_back(3);
        CK(o.events == want, "attend event order");
    }
    // invalid scale sentinel on picked dense boundary group (group=ch.layout.dense)
    {
        PageStore pm = ps;
        uint32_t badg = ch.layout.dense;
        uint32_t page = pm.table[badg / kWindow];
        pm.malformed_lat.insert(PageStore::lk(HM_SOURCE_20, page, badg % kWindow));
        FaultCfg fc;
        auto o = exec_split(ch, p0, count, cr, 20, HM_SOURCE_20, win_tags, pm, picks, qtags, false, fc);
        CK(o.status == HM_ENGINE_OK && o.dev_err == 1 && o.cols > 0, "sentinel dev_err propagated, consumers run");
        // first row col 129 is group=dense -> -1 masked; no bad tag leaked (consume tags: tag not BAD hash)
        CK(o.kvseq[0].size() == 640 && o.kvseq[0][132] == 0 && o.kvseq[0][131] != 0, "sentinel row0 col132 masked/zero tag");
        print_viol("sentinel_dev_err", Viol{}, (" dev_err=" + std::to_string(o.dev_err)).c_str());
    }
    // map mutants
    for (int mut : {1, 2}) {
        FaultCfg fc; fc.map_mutant = mut;
        auto om = exec_split(ch, p0, count, cr, 20, HM_SOURCE_20, win_tags, ps, picks, qtags, false, fc);
        // baseline perbatch tags
        std::vector<std::vector<uint64_t>> seq;
        build_perbatch(win_tags, ch.w_start, p0, count, cr, HM_SOURCE_20, ps, picks, qtags, seq);
        Viol v;
        for (uint32_t r = 0; r < count && !v.bad; ++r)
            for (uint32_t c = 0; c < seq[r].size(); ++c)
                if (seq[r][c] != om.kvseq[r][c]) { set_viol(v, 0, r, mut == 1 ? "mut_tail" : "mut_dense", c, seq[r][c], om.kvseq[r][c]); break; }
        print_viol(mut == 1 ? "mut_split_tail" : "mut_split_dense", v);
        CK(v.bad && v.row == 0 && v.col >= 128 && v.col < 140, "map mutant caught near boundary");
        if (!v.bad) std::printf("map mutant %d NOT caught?\n", mut);
    }
}

int main(int argc, char **argv) {
    std::string only_mut = argc > 1 ? argv[1] : "";

    if (only_mut.empty() || only_mut == "plan") test_plan();
    if (only_mut.empty() || only_mut == "ratio2") test_ratio2_differential();
    if (only_mut.empty() || only_mut == "faults") test_faults_and_inactive();

    // ----------------------- layer20 scenarios ---------------------------
    struct Named { Scenario s; const char *label; };
    std::vector<Named> scen;

    // S1 live-aligned chunk (split cr1)
    scen.push_back({make_s1("live_aligned", 167936, 165377, 2559, 165377), "S1_live_aligned"});
    // S2 seam + late prefix (cut capture at 165248, kv_only 129 rows, live 923; then live 1636)
    {
        Scenario s; s.name = "seam_late_prefix"; s.E = 167936;
        s.cut_list = {165248};
        s.seed_pos = 164000;
        s.chunks = {{164000, 0, 2300}, {166300, 0, 1636}};
        scen.push_back({s, "S2_seam_late_prefix"});
    }
    // S3 trailing prefix last chunk (aligned end chunk start 163840)
    scen.push_back({make_s1("aligned_last_chunk", 167936, 163840, 4096, 163840), "S3_aligned_last_chunk"});
    // S4 400k overflow cap -> per-batch fallback
    scen.push_back({make_s1("big_fallback", 409600, 405504, 4096, 405504), "S4_400k_overflow_fallback"});
    // S5 small context tier1 direct shared path E=3000 whole prompt
    {
        Scenario s = make_s1("tier1_direct", 3000, 0, 3000, 0);
        s.tier1 = true;
        scen.push_back({s, "S5_tier1_direct"});
    }
    // S6 original<=16 final block fallback E=4100 chunk 4 rows at 4096
    scen.push_back({make_s1("orig16_fallback", 4100, 4096, 4, 4096), "S6_orig16_fallback"});
    // S7 nonzero batch.start (ordered tile) + packed offset rel=577
    {
        Scenario s = make_s1("tile_nonzero_start", 167936, 164800, 3136, 164800);
        s.chunks[0].step_abs0 = 164000; s.chunks[0].batch_start = 800;
        // step abs0 =164000 -> abs0 = 164800, count 3136 end 167936
        s.seed_pos = 164800;
        scen.push_back({s, "S7_tile_nonzero_start"});
    }
    // S8 selected small live span (123 rows <=256 -> selected true, no split)
    scen.push_back({make_s1("selected_small", 167936, 165377, 123, 165377), "S8_selected_small"});
    // S9 scratch unaligned -> split rejected per-batch
    {
        Scenario s = make_s1("unaligned_scratch", 167936, 165377, 2559, 165377);
        s.scratch_ok = false;
        scen.push_back({s, "S9_unaligned_scratch"});
    }
    // S10 distributed index => split rejected
    {
        Scenario s = make_s1("dist_flag", 167936, 165377, 2559, 165377);
        s.dist = true;
        scen.push_back({s, "S10_distributed_inactive"});
    }

    // run active scenarios + print earliest violations
    for (auto &ns : scen) {
        RunReport r = run_scenario(ns.s);
        if (r.viol.bad) {
            print_viol(ns.label, r.viol);
        } else {
            std::printf("PASS %s chunks=%u split_runs=%d split_rows=%d split_cols=%d base_cols=%" PRIu64
                        " last_path=%d split_use=%d sel=%d dist=%d tier1=%d slots=%u dense=%u tail=%u\n",
                        ns.label, r.chunks, r.split_runs, r.split_rows, r.split_cols, r.total_cols,
                        int(r.last_cand_path), int(r.last_cand_choice.split_use),
                        int(r.last_cand_choice.selected), int(r.last_cand_choice.distributed),
                        int(r.last_cand_choice.tier1_direct), r.last_cand_choice.layout.slots,
                        r.last_cand_choice.layout.dense, r.last_cand_choice.layout.overflow);
        }
        CK(!r.viol.bad, ns.label);
    }

    // multi concurrent 2-slot step
    {
        Scenario s; s.name = "concurrent"; s.E = 167936; s.multi = true; s.seed_pos = 160000;
        s.runs = {{165000, 200, 167936, 1}, {166000, 180, 3000, 1}};
        s.chunks.push_back({165000, 0, 380});
        RunReport r = run_scenario(s);
        print_viol("S11_concurrent_multi", r.viol,
                   (" chunks=" + std::to_string(r.chunks) + " split_runs=" + std::to_string(r.split_runs)).c_str());
        CK(!r.viol.bad && r.split_runs == 0, "concurrent fallback exact no split");
    }

    // fallback gate matrix on S1 chunk shape (single chunk, live): toggle flags
    auto gate_case = [&](const char *name, std::function<void(Scenario&)> mut) {
        Scenario s = make_s1(name, 167936, 165377, 2559, 165377);
        mut(s);
        RunReport r = run_scenario(s);
        print_viol(name, r.viol, (" l20split=" + std::to_string(r.l20_split_chunks) + " split_runs=" + std::to_string(r.split_runs)).c_str());
        CK(!r.viol.bad, name);
    };
    gate_case("G_late_flags0", [](Scenario &s) { s.late = false; });
    gate_case("G_yoco_off", [](Scenario &s) { s.yoco_enabled = false; });
    gate_case("G_owner", [](Scenario &s) { s.owner = true; });
    gate_case("G_pipe", [](Scenario &s) { s.pipe = true; });
    gate_case("G_shape", [](Scenario &s) { s.shape_ge0 = true; });
    gate_case("G_cp_capture", [](Scenario &s) { s.cp_capture = true; });
    gate_case("G_slot_kind0", [](Scenario &s) { s.slot_kind = 0; });
    gate_case("G_image_rows", [](Scenario &s) { s.n_image_rows = 1; });
    gate_case("G_spec_verify", [](Scenario &s) { s.spec_verify = 1; });

    // source prepass error vs baseline failure at same row
    {
        Scenario s = make_s1("prepass_err", 167936, 163840, 4096, 163840);
        s.prepass_fail_at_local = 3000; // abs 166840
        RunReport r = run_scenario(s);
        print_viol("E_prepass_stage", r.viol, (" chunks=" + std::to_string(r.chunks)).c_str());
        CK(!r.viol.bad, "prepass error same stage/row baseline");
    }

    // ------------------------------ mutants ------------------------------
    // Each mutant names a concrete source/logic fault; print earliest violation.
    auto run_mut = [&](const char *name, Scenario s, bool expect_bad = true) {
        RunReport r = run_scenario(s);
        if (expect_bad) {
            if (!r.viol.bad) { std::printf("MUTANT %s: NOT CAUGHT\n", name); ++g_fails; }
            else print_viol(name, r.viol);
        } else print_viol(name, r.viol);
    };
    if (only_mut.empty() || only_mut == "mut_no127") {
        Scenario s = make_s1("mut_no127", 167936, 163840, 4096, 163840);
        s.no127_mutant = true;
        run_mut("mut_no127", s);
    }
    if (only_mut.empty() || only_mut == "mut_packed0") {
        Scenario s; s.name = "mut_packed0"; s.E = 167936; s.cut_list = {165248}; s.seed_pos = 164000;
        s.chunks = {{164000, 0, 2300}, {166300, 0, 1636}};
        s.packed0_mutant = true;
        run_mut("mut_packed0", s);
    }
    if (only_mut.empty() || only_mut == "mut_split_tail") {
        Scenario s = make_s1("mut_split_tail", 167936, 165377, 2559, 165377);
        s.split_map_mutant = 1;
        run_mut("mut_split_tail", s);
    }
    if (only_mut.empty() || only_mut == "mut_split_dense") {
        Scenario s = make_s1("mut_split_dense", 167936, 165377, 2559, 165377);
        s.split_map_mutant = 2;
        run_mut("mut_split_dense", s);
    }
    if (only_mut.empty() || only_mut == "mut_cr2") {
        Scenario s = make_s1("mut_cr2", 167936, 165377, 2559, 165377);
        s.cr2_mutant = true;
        run_mut("mut_cr2", s);
    }
    if (only_mut.empty() || only_mut == "mut_ring_skip") {
        Scenario s; s.name = "mut_ring_skip"; s.E = 167936; s.cut_list = {165248}; s.seed_pos = 164000;
        s.chunks = {{164000, 0, 2300}, {166300, 0, 1636}};
        s.ring_skip_mutant = true;
        run_mut("mut_ring_skip", s);
    }
    if (only_mut.empty() || only_mut == "mut_drop_page") {
        Scenario s = make_s1("mut_drop_page", 167936, 165377, 2559, 165377);
        s.drop_page_mutant = true; s.drop_page_abs = 166000;
        run_mut("mut_drop_page", s);
    }

    std::printf("RESULT checks=%d fails=%d %s\n", g_checks, g_fails, g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
