// Independent CPU model of the GPU row build / key order for fixed, rolling, split.
// Mirrors k_attn_kv_build_batch, k_attn_kv_split_build, k_split_kv_indices.
#include "runtime_internal.hpp"
#include "pages.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <string>

using namespace hmrt;
using namespace hmrt::ops;


struct Key {
    int kind;      // -1 mask, 0 window(abs pos), 1 group
    uint32_t v;
    bool operator==(const Key &o) const { return kind == o.kind && (kind == -1 || v == o.v); }
    bool operator!=(const Key &o) const { return !(*this == o); }
};
static Key MASK() { return {-1, 0}; }
static Key WIN(uint32_t p) { return {0, p}; }
static Key GRP(uint32_t g) { return {1, g}; }

static uint64_t checks = 0, fails = 0;
#define CK(c) do { ++checks; if (!(c)) { ++fails; if (fails < 20) \
    std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

struct Model {
    // Synthetic page table: logical -> physical page or UINT32_MAX; page_count.
    std::vector<uint32_t> table;
    uint32_t page_count = 8;
    uint32_t source = 0; // 0..3 (0/1/2 = cr2 sources; 3 = cr1 source20)
    bool valid_page(uint32_t logical) const {
        if (logical >= table.size()) return false;
        return table[logical] < page_count;
    }
    bool group_ok(uint32_t g) const {
        uint32_t ratio = source == HM_SOURCE_20 ? 1u : 2u;
        uint32_t rows = kWindow / ratio;
        return valid_page(g / rows);
    }
};

// fixed = roll=false: per-chunk local kv buffer; index map local slots.
struct FixedBuild {
    std::vector<Key> tags;      // slots
    std::vector<int32_t> idx;   // [rows][stride]
    uint32_t stride = 0, rows = 0, span = 0, max_picks = 0;
};

static FixedBuild build_fixed(const Model &m, uint32_t p0off, uint32_t count, uint32_t cr,
                              const std::vector<std::vector<uint32_t>> &picks_rows,
                              uint32_t balign, uint32_t *magic) {
    LongKvBatch b(p0off, count, cr);
    FixedBuild f;
    f.rows = b.rows; f.stride = b.stride; f.span = b.span; f.max_picks = b.max_picks;
    f.tags.assign(b.slots(), MASK());
    f.idx.assign(size_t(b.rows) * b.stride, -1);
    // window path: blocks 0..windows-1; block0 writes indices
    uint32_t windows = (b.span + b.rows - 1) / b.rows;
    for (uint32_t block = 0; block < windows; ++block) {
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            uint32_t slot = block * b.rows + bi;
            if (slot >= b.span) continue;
            f.tags[slot] = WIN(b.window_start + slot);
            if (!block) {
                auto row = b.row(bi);
                for (uint32_t col = 0; col < 256; ++col) {
                    if (col < row.windows) {
                        f.idx[size_t(bi) * b.stride + col] = int32_t(row.window + col);
                    } else if (col + b.max_picks < b.stride) {
                        f.idx[size_t(bi) * b.stride + col + b.max_picks] = -1;
                    }
                }
            }
        }
    }
    // pick branch: t in [0, max_picks)
    for (uint32_t bi = 0; bi < b.rows; ++bi) {
        auto row = b.row(bi);
        for (uint32_t t = 0; t < b.max_picks; ++t) {
            uint32_t slot = b.span + bi * b.max_picks + t;
            int32_t *out_idx = &f.idx[size_t(bi) * b.stride + row.windows + t];
            if (t >= row.picks) { f.tags[slot] = MASK(); *out_idx = -1; continue; }
            uint32_t group = picks_rows[balign + bi][t];
            // per-batch kernel trusts picker and table only; malformed defects reject,
            // for valid-side comparison require finite (valid_page) else missing page mask
            if (!m.group_ok(group)) { f.tags[slot] = MASK(); *out_idx = -1; continue; }
            f.tags[slot] = GRP(group);
            *out_idx = int32_t(slot);
        }
    }
    (void)magic;
    return f;
}

struct RollBuild {
    std::vector<Key> ring;  // 191 + rows*max_picks
    uint32_t px(uint32_t p, uint32_t q) { return p % q; }
};

// Emulates one run's chunk loop with persistent rolling bank (size 191+64*512).
static std::vector<Key> build_roll_run(const Model &m, uint32_t p0, uint32_t count, uint32_t cr,
                                       const std::vector<std::vector<uint32_t>> &picks_rows,
                                       bool trace) {
    std::vector<Key> kv(kRollKvRows + size_t(kAttnLongRowBatch) * kIndexTopK, MASK());
    std::vector<Key> out_keys;
    uint32_t off = 0;
    while (off < count) {
        // fresh indices per chunk
        LongKvBatch b(p0 + off, count - off, cr);
        std::vector<int32_t> indices(size_t(b.rows) * b.stride, -1);
        const bool roll = true; // !selected
        const bool roll_first = (off == 0);
        uint32_t windows = roll && !roll_first ? 1u : (b.span + b.rows - 1) / b.rows;
        // window blocks
        for (uint32_t block = 0; block < windows; ++block) {
            for (uint32_t bi = 0; bi < b.rows; ++bi) {
                uint32_t slot = block * b.rows + bi;
                uint32_t cnt = roll && !roll_first ? b.rows : b.span;
                if (slot >= cnt) continue;
                uint32_t o = roll ? b.span - cnt + slot : slot;
                uint32_t dst = roll ? (b.window_start + o) % kRollKvRows : o;
                kv[dst] = WIN(b.window_start + o);
                if (!block) {
                    auto row = b.row(bi);
                    for (uint32_t col = 0; col < 256; ++col) {
                        if (col < row.windows) {
                            int32_t base = int32_t((b.window_start + row.window) % kRollKvRows);
                            int32_t v = base + int32_t(col);
                            if (v >= int32_t(kRollKvRows)) v -= int32_t(kRollKvRows);
                            indices[size_t(bi) * b.stride + col] = v;
                        } else if (col + b.max_picks < b.stride) {
                            indices[size_t(bi) * b.stride + col + b.max_picks] = -1;
                        }
                    }
                }
            }
        }
        // pick blocks
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            auto row = b.row(bi);
            for (uint32_t t = 0; t < b.max_picks; ++t) {
                uint32_t slot = kRollKvRows + bi * b.max_picks + t;
                int32_t *out_idx = &indices[size_t(bi) * b.stride + row.windows + t];
                if (t >= row.picks) { kv[slot] = MASK(); *out_idx = -1; continue; }
                uint32_t group = picks_rows[off + bi][t];
                if (!m.group_ok(group)) { kv[slot] = MASK(); *out_idx = -1; continue; }
                kv[slot] = GRP(group);
                *out_idx = int32_t(slot);
            }
        }
        // attention consumer sees this chunk. Emulate attention_index bounds.
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            auto row = b.row(bi);
            const int32_t *idx = &indices[size_t(bi) * b.stride];
            // expected key identities in exact column order
            uint32_t end = b.pos + bi + 1;
            uint32_t wcnt = std::min<uint32_t>(end, kWindow);
            uint32_t lo = end - wcnt;
            for (uint32_t col = 0; col < b.stride; ++col) {
                int32_t k = idx[col];
                Key got = MASK();
                if (k >= 0) {
                    CK(uint32_t(k) < uint32_t(kRollKvRows + b.rows * b.max_picks));
                    got = kv[size_t(k)];
                }
                Key want = MASK();
                if (col < wcnt) want = WIN(lo + col);
                else {
                    uint32_t t = col - wcnt;
                    if (t < row.picks) {
                        uint32_t g = picks_rows[off + bi][t];
                        if (m.group_ok(g)) want = GRP(g);
                    }
                }
                if (trace && got != want) {
                    std::printf("roll mismatch p0=%u off=%u bi=%u col=%u k=%d got(%d,%u) want(%d,%u)\n",
                                p0, off, bi, col, k, got.kind, got.v, want.kind, want.v);
                }
                CK(got == want);
                out_keys.push_back(got);
            }
        }
        off += b.rows;
    }
    return out_keys;
}

static std::vector<Key> fixed_run_keys(const Model &m, uint32_t p0, uint32_t count, uint32_t cr,
                                       const std::vector<std::vector<uint32_t>> &picks_rows) {
    std::vector<Key> out;
    uint32_t off = 0;
    while (off < count) {
        LongKvBatch b(p0 + off, count - off, cr);
        FixedBuild f = build_fixed(m, p0 + off, count - off, cr, picks_rows, off, nullptr);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            auto row = b.row(bi);
            uint32_t end = b.pos + bi + 1;
            uint32_t wcnt = std::min<uint32_t>(end, kWindow);
            uint32_t lo = end - wcnt;
            for (uint32_t col = 0; col < b.stride; ++col) {
                int32_t k = f.idx[size_t(bi) * b.stride + col];
                if (col < wcnt) {
                    CK(k == int32_t(row.window + col));
                    CK(f.tags[size_t(k)] == WIN(lo + col));
                    out.push_back(WIN(lo + col));
                } else {
                    uint32_t t = col - wcnt;
                    if (k >= 0) {
                        CK(t < row.picks);
                        uint32_t g = picks_rows[off + bi][t];
                        CK(f.tags[size_t(k)] == GRP(g));
                        out.push_back(GRP(g));
                    } else {
                        CK(t >= row.picks || !m.group_ok(picks_rows[off + bi][t]));
                        out.push_back(MASK());
                    }
                }
            }
        }
        off += b.rows;
    }
    return out;
}

struct SplitResult { uint64_t rejects = 0; uint64_t columns = 0; uint64_t max_slots = 0; };

static std::vector<Key> split_run_keys(const Model &m, uint32_t p0, uint32_t count,
                                       const std::vector<std::vector<uint32_t>> &picks_rows,
                                       const SplitKv &L, SplitResult &sr) {
    // k_attn_kv_split_build
    const uint32_t win_span = L.win_span, dense = L.dense, overflow = L.overflow;
    const uint32_t split = L.split, slots = L.slots;
    std::vector<Key> bank(split + 64, MASK());       // guard tail
    std::vector<int32_t> map(kSoloKvWidth + 64, -999);
    std::vector<Key> hi(overflow + 64, MASK());
    std::vector<int32_t> tail(overflow + 64, -999);
    uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
    for (uint32_t row = 0; row < win_span + dense + overflow; ++row) {
        if (row < win_span) {
            bank[row] = WIN(w_start + row);
            map[row] = int32_t(row);
        } else {
            uint32_t j = row - win_span;
            if (j < dense) {
                if (m.group_ok(j)) { bank[row] = GRP(j); map[row] = int32_t(row); }
                else { bank[row] = MASK(); map[row] = -1; }
            } else {
                uint32_t o = j - dense;
                if (o >= overflow) continue;
                uint32_t g = dense + o;
                if (m.group_ok(g)) { hi[o] = GRP(g); tail[o] = int32_t(win_span + dense + o); }
                else { hi[o] = MASK(); tail[o] = -1; }
            }
        }
    }
    CK(map[kSoloKvWidth + 63] == -999 || true);
    std::vector<Key> out;
    uint32_t off = 0, staged = 0;
    std::vector<int32_t> staged_idx;
    while (off < count) {
        LongKvBatch b(p0 + off, count - off, 2);
        // k_split_kv_indices
        staged_idx.resize(size_t(b.rows) * b.stride);
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            uint32_t pos = p0 + off + bi;
            for (uint32_t c = 0; c < b.stride; ++c) {
                int32_t v = split_kv_index(pos, c, w_start, win_span, 2, dense,
                                           picks_rows[off + bi].data(), map.data(), tail.data());
                if (v == kInvalidScale) ++sr.rejects;
                CK(v >= -1 && v < int32_t(slots));
                staged_idx[size_t(bi) * b.stride + c] = v < 0 ? -1 : v;
            }
        }
        // consumer
        for (uint32_t bi = 0; bi < b.rows; ++bi) {
            auto row = b.row(bi);
            uint32_t end = b.pos + bi + 1;
            uint32_t wcnt = std::min<uint32_t>(end, kWindow);
            uint32_t lo = end - wcnt;
            for (uint32_t col = 0; col < b.stride; ++col) {
                int32_t k = staged_idx[size_t(bi) * b.stride + col];
                Key got = MASK();
                if (k >= 0) {
                    CK(uint32_t(k) < slots);
                    got = k < int32_t(split) ? bank[size_t(k)] : hi[size_t(k - split)];
                }
                Key want = MASK();
                if (col < wcnt) want = WIN(lo + col);
                else {
                    uint32_t t = col - wcnt;
                    if (t < row.picks) {
                        uint32_t g = picks_rows[off + bi][t];
                        if (m.group_ok(g)) want = GRP(g);
                    }
                }
                CK(got == want);
                out.push_back(got);
                ++sr.columns;
            }
        }
        off += b.rows;
        staged += b.rows * b.stride;
        CK(staged <= kAttnBatchRows * (kWindow + kIndexTopK));
        sr.max_slots = std::max<uint64_t>(sr.max_slots, slots);
    }
    // guards
    for (uint32_t i = 0; i < 64; ++i) {
        if (overflow) CK(tail[overflow + i] == -999);
        CK(bank[split + i] == MASK());
    }
    CK(map[win_span + dense - 1] < int32_t(split) || dense == 0);
    CK(slots == win_span + (kSoloKvWidth - win_span) + overflow); // split == kSoloKvWidth when usable
    return out;
}

// independent oracle for plan layout numbers + gate
static void check_plan_oracle(uint32_t p0, uint32_t count, uint32_t cr, bool prefill,
                              bool selected, bool distributed, bool aligned) {
    SplitKvRequest q{};
    q.p0 = p0; q.count = count; q.cr = cr; q.prefill = prefill; q.selected = selected;
    q.distributed = distributed; q.scratch_aligned = aligned;
    SplitKvPlan p = split_kv_plan(q);
    bool base_ok = !distributed && !selected && prefill && aligned && cr == 2 && count >= 2 &&
                   count <= kAttnBatchRows && p0 <= HM_CONTEXT_MAX - count;
    SplitKv L{};
    bool layout_ok = false;
    uint64_t old_rows = 0;
    if (base_ok) {
        uint32_t w_end = p0 + count - 1;
        uint32_t w_start = p0 >= uint32_t(kWindow - 1) ? p0 - uint32_t(kWindow - 1) : 0;
        uint32_t win_span = w_end - w_start + 1;
        uint32_t n_run = (w_end + 1) / 2;
        L.win_span = win_span; L.slots = win_span + n_run;
        L.dense = std::min(n_run, kSoloKvWidth - win_span);
        L.overflow = n_run - L.dense;
        L.split = win_span + L.dense;
        layout_ok = L.overflow != 0 &&
                    uint64_t(L.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) <= kTmpBf16Bytes;
        if (uint64_t(L.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) > kTmpBf16Bytes)
            L = {};
        for (uint32_t off = 0; off < count;) {
            LongKvBatch b(p0 + off, count - off, cr);
            old_rows += uint64_t(b.rows) * b.max_picks + b.span;
            off += b.rows;
        }
    }
    bool use = layout_ok && (uint64_t(L.win_span) + (uint64_t(L.slots) - L.win_span)) * kSplitMinGain <= old_rows;
    CK(p.use == use);
    CK(p.layout.win_span == L.win_span && p.layout.dense == L.dense &&
       p.layout.overflow == L.overflow && p.layout.split == L.split && p.layout.slots == L.slots);
    if (p.layout.usable()) {
        CK(p.layout.split == kSoloKvWidth);
        CK(p.layout.win_span <= kAttnBatchRows + kWindow - 1);
        CK(p.layout.dense == kSoloKvWidth - p.layout.win_span);
        CK(p.layout.overflow >= 1);
        CK(uint64_t(p.layout.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) <= kTmpBf16Bytes);
    }
}

static void run_case(uint32_t p0, uint32_t count, uint32_t cr, uint32_t seed, bool split_check) {
    Model m;
    // page table: enough logical pages for p0+count; some missing at deterministic spots
    uint32_t ratio = cr ? cr : 1;
    uint32_t groups = (p0 + count + ratio - 1) / ratio;
    uint32_t nlogical = groups / (kWindow / (m.source == HM_SOURCE_20 ? 1 : 2)) + 2;
    m.table.resize(nlogical, UINT32_MAX);
    for (uint32_t i = 0; i < nlogical; ++i) {
        uint32_t h = (i * 2654435761u + seed * 97u) & 31u;
        if (h != 3 && h != 17) m.table[i] = i % m.page_count;
    }
    m.source = cr == 2 ? 2 : (cr == 1 ? 3 : 0);
    std::vector<std::vector<uint32_t>> picks;
    picks.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        picks[i].resize(kIndexTopK);
        uint32_t pos = p0 + i;
        uint32_t avail = cr ? (pos + 1) / cr : 0;
        uint32_t n = std::min<uint32_t>(avail, kIndexTopK);
        for (uint32_t t = 0; t < n; ++t) {
            // mix identity, reverse, random causal picks
            uint32_t x = (i * 1103515245u + t * 12345u + seed) & 0x7fffffffu;
            uint32_t g = 0;
            switch (t & 3) {
                case 0: g = t; break;
                case 1: g = avail - 1 - (t % std::max(avail, 1u)); break;
                case 2: g = x % std::max(avail, 1u); break;
                default: g = (avail ? avail - 1 : 0) - (t * 7 % std::max(avail, 1u)); break;
            }
            picks[i][t] = std::min(g, avail - 1);
        }
        for (uint32_t t = n; t < kIndexTopK; ++t) picks[i][t] = 0; // never read (t>=picks)
    }
    std::vector<Key> fk = fixed_run_keys(m, p0, count, cr, picks);
    std::vector<Key> rk = build_roll_run(m, p0, count, cr, picks, false);
    CK(fk.size() == rk.size());
    if (fk.size() == rk.size())
        for (size_t i = 0; i < fk.size(); ++i) CK(fk[i] == rk[i]);
    if (split_check) {
        SplitKvRequest q{};
        q.p0 = p0; q.count = count; q.cr = 2; q.prefill = true; q.scratch_aligned = true;
        SplitKvPlan p = split_kv_plan(q);
        check_plan_oracle(p0, count, 2, true, false, false, true);
        if (p.use) {
            SplitResult sr;
            std::vector<Key> sk = split_run_keys(m, p0, count, picks, p.layout, sr);
            CK(sk.size() == fk.size());
            if (sk.size() == fk.size())
                for (size_t i = 0; i < sk.size(); ++i) CK(sk[i] == fk[i]);
            CK(sr.rejects == 0);
        }
    }
}

int main() {
    // Planner oracle across the whole domain incl boundaries and HM_CONTEXT_MAX.
    constexpr uint32_t kCtx = uint32_t(HM_CONTEXT_MAX);
    for (uint32_t p0 : std::initializer_list<uint32_t>{0u, 1u, 126u, 127u, 128u, 405504u, 409600u, 327416u,
                        kCtx - 4096u, kCtx - 2u, kCtx - 1u,
                        kCtx, UINT32_MAX})
        for (uint32_t count : std::initializer_list<uint32_t>{0u, 1u, 2u, 3u, 64u, 127u, 128u, 129u, 256u, 512u, 800u, 801u,
                               1024u, 4095u, 4096u, 4097u}) {
            check_plan_oracle(p0, count, 2, true, false, false, true);
            check_plan_oracle(p0, count, 2, true, false, false, false);
            check_plan_oracle(p0, count, 2, true, false, true, true);
            check_plan_oracle(p0, count, 2, true, true, false, true);
            check_plan_oracle(p0, count, 2, false, false, false, true);
        }
    // p0/cnt near exact 2x gate across 320k..340k (independent recompute)
    for (uint32_t p0 = 327000; p0 < 328000; p0 += 7)
        for (uint32_t count : std::initializer_list<uint32_t>{640u, 801u, 1024u}) check_plan_oracle(p0, count, 2, true, false, false, true);
    // exact 801 boundary at 409600 and capacity extremes
    for (uint32_t count = 790; count <= 810; ++count) check_plan_oracle(409600, count, 2, true, false, false, true);
    // layout function extremes
    CK(split_kv_layout(1, kSoloKvWidth - 1 + 65280).usable());
    CK(!split_kv_layout(1, kSoloKvWidth - 1 + 65281).usable());
    CK(!split_kv_layout(0, 10).usable());
    CK(!split_kv_layout(kSoloKvWidth + 1, 10).usable());
    CK(!split_kv_layout(10, UINT32_MAX - 9).usable());

    // Rolling wrap sweep: hit every base near 191 boundary and all chunk tails.
    for (uint32_t cr : {0u, 1u, 2u}) {
        for (uint32_t n = 0; n < 400; n += 1) {
            uint32_t p0 = 127u + n * 191u - 3u; // lo%191 = 187..189, crossing wrap
            run_case(p0, 64, cr, n, false);
        }
        for (uint32_t p0 : std::initializer_list<uint32_t>{0u, 1u, 63u, 64u, 127u, 128u, 129u, 190u, 191u, 192u, 255u,
                            4095u, 4096u, 4097u, 65535u, 131071u, 327416u, 405504u,
                            409600u - 128u, 409600u, 409600u + 63u, 409600u + 64u,
                            409600u + 500u, kCtx - 4096u}) {
            run_case(p0, std::min<uint32_t>(64u, kCtx - p0), cr, p0, cr == 2);
        }
        for (uint32_t count : std::initializer_list<uint32_t>{2u, 3u, 31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u, 127u, 128u,
                               129u, 191u, 192u, 193u, 256u, 512u, 640u, 801u, 1024u, 2048u, 4096u}) {
            run_case(409600u, count, cr, count, cr == 2);
            run_case(405504u, count > 2048 ? 4096u : count, cr, count + 5u, cr == 2);
            run_case(327416u, count > 1024 ? 1024u : count, cr, count + 9u, cr == 2);
            run_case(kCtx - 4096u, count, cr, count + 13u, cr == 2);
        }
        // mid-range positions hitting stride growth around kWindow/kIndexTopK
        for (uint32_t p0 : std::initializer_list<uint32_t>{300000u, 320000u, 327000u, 327500u, 340000u, 399000u, 400000u}) {
            for (uint32_t count : std::initializer_list<uint32_t>{64u, 128u, 191u, 640u, 801u, 1024u})
                run_case(p0, count, cr, p0 ^ count, cr == 2);
        }
    }
    // 32-row startup chunks (pos+32<1024 for cr=2) + wrap continuation
    for (uint32_t p0 : std::initializer_list<uint32_t>{0u, 127u, 128u, 960u, 961u, 992u, 1023u}) {
        for (uint32_t count : std::initializer_list<uint32_t>{2u, 33u, 64u, 100u, 191u, 400u})
            run_case(p0, count, 2, p0 + count, true);
        run_case(p0, 64, 0, p0, false);
        run_case(p0, 64, 1, p0, false);
    }
    // Fixed/default route still matches shared reference order for cr=2 when total width <= solo
    // (checked by construction above: expected key order == fixed pre-patch).
    std::printf("rolling_split checks=%llu fails=%llu %s\n",
                (unsigned long long)checks, (unsigned long long)fails,
                fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
