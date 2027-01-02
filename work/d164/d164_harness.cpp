// d164 host harness: source-bound planner checks, logical state simulator,
// negative controls, and 409600 logical counters. No HIP, no upstream execution.
#include "extracted/planners.hpp"
#include "extracted/dist_index_c17.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

using std::uint32_t;
using std::uint64_t;

static uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static uint64_t hx(uint64_t a, uint64_t b) { return mix64(a ^ (mix64(b) + 0x517cc1b727220a95ULL)); }

static constexpr int kLayers = 40, kWindow = 128, kCandidateLayer = 20;
static constexpr uint32_t kAttnBatchRows = 4096;

struct Val { uint64_t h = 0; bool bad = false; };

struct Scenario {
    std::string name;
    uint32_t total = 0;
    std::vector<uint32_t> chunks;       // cyclic chunk sizes; empty -> single chunk total
    uint32_t prefix = 0;
    std::array<uint32_t, 7> cuts{};
    std::vector<uint32_t> emits;        // absolute positions with flags bit1
    bool emit_last = true;
    bool spec_verify = false;
    bool image_rows = false;
    bool image_row_kind = false;
    int malformed_abs = -1;             // inject nonfinite at layer-20 input
    bool poison_dead_l20 = false;       // candidate: poison skipped layer-20 output rows
    bool continuation = false;          // decode/spec continuation after prefill
};

template<class Space>
struct Adapter {
    using SpaceT = Space;
    static typename Space::StepPlan make_plan(const Scenario &sc, uint32_t start, uint32_t count,
                                              uint32_t chunk_index) {
        typename Space::StepPlan p;
        p.spec_verify = sc.spec_verify ? 1u : 0u;
        p.n_image_rows = sc.image_rows ? 1u : 0u;
        p.slots.resize(1);
        auto &s = p.slots[0];
        s.kind = 1;
        s.total_prompt_tokens = sc.total;
        s.late_flags = Space::HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS;
        p.rows.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto &r = p.rows[i];
            r.abs_pos = start + i;
            r.kind = (sc.image_row_kind && i == count / 2) ? 2u : 0u;
            r.flags = 0;
            for (uint32_t e : sc.emits)
                if (r.abs_pos == e) r.flags |= 2u;
            if (sc.emit_last && r.abs_pos + 1 == sc.total) r.flags |= 2u;
        }
        (void)chunk_index;
        return p;
    }
    static typename Space::PrefixCuts cuts_of(const Scenario &sc) {
        typename Space::PrefixCuts c{};
        for (size_t i = 0; i < c.size(); ++i) c[i] = sc.cuts[i];
        return c;
    }
    static typename Space::YocoPlan make_yoco(const typename Space::StepPlan &p, uint32_t start,
                                              const Scenario &sc, bool enabled) {
        return typename Space::YocoPlan(p, start, sc.prefix, enabled, cuts_of(sc));
    }
    static auto spans(const typename Space::YocoPlan &y, unsigned layer, unsigned base,
                     unsigned count) { return y.spans(layer, base, count); }
};

struct VSpace {
    using StepPlan = src_v::StepPlan;
    using YocoPlan = src_v::YocoPlan;
    using PrefixCuts = src_v::PrefixCuts;
    static constexpr uint32_t HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS = 1u;
    static StepPlan make_plan(const Scenario &sc, uint32_t start, uint32_t count, uint32_t ci) {
        return Adapter<VSpace>::make_plan(sc, start, count, ci);
    }
    static PrefixCuts cuts_of(const Scenario &sc) { return Adapter<VSpace>::cuts_of(sc); }
    static YocoPlan make_yoco(const StepPlan &p, uint32_t start, const Scenario &sc, bool en) {
        return Adapter<VSpace>::make_yoco(p, start, sc, en);
    }
    static auto spans(const YocoPlan &y, unsigned l, unsigned b, unsigned c) { return y.spans(l, b, c); }
    static constexpr bool split_capable() { return false; }
};
struct C17Space {
    using StepPlan = src_c17::StepPlan;
    using YocoPlan = src_c17::YocoPlan;
    using PrefixCuts = src_c17::PrefixCuts;
    static constexpr uint32_t HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS = 1u;
    static StepPlan make_plan(const Scenario &sc, uint32_t start, uint32_t count, uint32_t ci) {
        return Adapter<C17Space>::make_plan(sc, start, count, ci);
    }
    static PrefixCuts cuts_of(const Scenario &sc) { return Adapter<C17Space>::cuts_of(sc); }
    static YocoPlan make_yoco(const StepPlan &p, uint32_t start, const Scenario &sc, bool en) {
        return Adapter<C17Space>::make_yoco(p, start, sc, en);
    }
    static auto spans(const YocoPlan &y, unsigned l, unsigned b, unsigned c) { return y.spans(l, b, c); }
    static constexpr bool split_capable() { return false; }
};
struct D164Space {
    using StepPlan = src_d164::StepPlan;
    using YocoPlan = src_d164::YocoPlan;
    using PrefixCuts = src_d164::PrefixCuts;
    static constexpr uint32_t HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS = 1u;
    static StepPlan make_plan(const Scenario &sc, uint32_t start, uint32_t count, uint32_t ci) {
        return Adapter<D164Space>::make_plan(sc, start, count, ci);
    }
    static PrefixCuts cuts_of(const Scenario &sc) { return Adapter<D164Space>::cuts_of(sc); }
    static YocoPlan make_yoco(const StepPlan &p, uint32_t start, const Scenario &sc, bool en) {
        return Adapter<D164Space>::make_yoco(p, start, sc, en);
    }
    static auto spans(const YocoPlan &y, unsigned l, unsigned b, unsigned c) { return y.spans(l, b, c); }
    static auto layer20(const YocoPlan &y, unsigned b, unsigned c) { return y.layer20(b, c); }
    static constexpr bool split_capable() { return true; }
};
struct C17D164Space {
    using StepPlan = src_c17d164::StepPlan;
    using YocoPlan = src_c17d164::YocoPlan;
    using PrefixCuts = src_c17d164::PrefixCuts;
    static constexpr uint32_t HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS = 1u;
    static StepPlan make_plan(const Scenario &sc, uint32_t start, uint32_t count, uint32_t ci) {
        return Adapter<C17D164Space>::make_plan(sc, start, count, ci);
    }
    static PrefixCuts cuts_of(const Scenario &sc) { return Adapter<C17D164Space>::cuts_of(sc); }
    static YocoPlan make_yoco(const StepPlan &p, uint32_t start, const Scenario &sc, bool en) {
        return Adapter<C17D164Space>::make_yoco(p, start, sc, en);
    }
    static auto spans(const YocoPlan &y, unsigned l, unsigned b, unsigned c) { return y.spans(l, b, c); }
    static auto layer20(const YocoPlan &y, unsigned b, unsigned c) { return y.layer20(b, c); }
    static constexpr bool split_capable() { return true; }
};

// ------------------------- model state / hash simulation ----------------------

struct RingEnt { uint64_t pos = UINT64_MAX; uint64_t val = 0; };
struct CaptureRing { std::array<uint64_t, kLayers> layer{}; };
struct State {
    std::vector<uint64_t> kv[4];
    std::vector<uint8_t> kv_ok[4];
    std::vector<uint64_t> ikey;
    std::vector<uint8_t> ikey_ok;
    RingEnt ring[kLayers][kWindow];
    uint64_t comp[3]{};
    std::map<uint32_t, CaptureRing> cap_ring;
    std::map<uint32_t, uint64_t> cap_xnorm;
    std::map<uint32_t, uint64_t> seed_snap;
    uint32_t processed = 0;
    uint32_t prompt = 0;
    void init(uint32_t n) {
        prompt = n;
        for (int s = 0; s < 4; ++s) {
            kv[s].assign(size_t(n) + 32, 0);
            kv_ok[s].assign(size_t(n) + 32, 0);
        }
        ikey.assign(size_t(n) + 32, 0);
        ikey_ok.assign(size_t(n) + 32, 0);
        for (int l = 0; l < kLayers; ++l)
            for (int w = 0; w < kWindow; ++w) ring[l][w] = {};
    }
    uint64_t digest() const {
        uint64_t h = 0x164d164ULL;
        h = hx(h, processed);
        for (int s = 0; s < 4; ++s) {
            h = hx(h, uint64_t(s) << 48 ^ kv[s].size());
            for (size_t i = 0; i < kv[s].size(); ++i) {
                if (kv_ok[s][i]) h = hx(h, mix64(uint64_t(s) * 0x100000001ULL + i) ^ kv[s][i]);
            }
            for (size_t i = 0; i < kv_ok[s].size(); ++i)
                h = hx(h, uint64_t(s) * 0x200000003ULL + i + uint64_t(kv_ok[s][i]) * 0x80000000ULL);
        }
        for (size_t i = 0; i < ikey.size(); ++i) {
            if (ikey_ok[i]) h = hx(h, 0x900000000ULL + i + ikey[i]);
            h = hx(h, 0xa00000000ULL + i + (uint64_t(ikey_ok[i]) << 33));
        }
        for (int l = 0; l < kLayers; ++l)
            for (int w = 0; w < kWindow; ++w)
                h = hx(h, mix64(uint64_t(l) * 1009 + w) ^ (ring[l][w].pos + 1) ^ ring[l][w].val);
        for (int c = 0; c < 3; ++c) h = hx(h, 0xc00000000ULL + c + comp[c]);
        auto ih = [&](const std::map<uint32_t, CaptureRing> &m) {
            h = hx(h, 0xd00000000ULL + m.size());
            for (auto &[e, cr] : m) {
                h = hx(h, e);
                for (int l = 0; l < kLayers; ++l) h = hx(h, cr.layer[l]);
            }
        };
        ih(cap_ring);
        h = hx(h, 0xe00000000ULL + cap_xnorm.size());
        for (auto &[e, v] : cap_xnorm) h = hx(h, e + mix64(v));
        h = hx(h, 0xf00000000ULL + seed_snap.size());
        for (auto &[e, v] : seed_snap) h = hx(h, e + mix64(v));
        return h;
    }
};

enum class Fault {
    None,
    DropL20GlobalDead,
    DropL20IkeyDead,
    DropL20RingSource,
    WrongL20Boundary,
    DropL20FfnLive,
    PrewriteRingBeforeAttn,
    DropL20IndexLive
};

struct SimError {
    bool failed = false;
    int layer = -1;
    int ffn = -1;
    int op = -1;
    uint64_t row = 0;
    std::string msg;
    void set(int l, int f, int o, uint64_t r, const char *m) {
        if (!failed) { failed = true; layer = l; ffn = f; op = o; row = r; msg = m; }
    }
};

static uint32_t kv_owner_idx(int layer) {
    if (layer < 8) return 0;
    if (layer < 14) return 1;
    if (layer < 20) return 2;
    return 3;
}
static bool is_kv_source_l(int l) { return l == 2 || l == 8 || l == 14 || l == 20; }
static bool is_index_source_l(int l) {
    return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
}
static uint32_t cr_of(int l) { return l < 2 || l >= kLayers ? 0u : (l < 20 ? 2u : 1u); }

template<class Space>
auto planner_layer20(const typename Space::YocoPlan &y, unsigned base, unsigned count) {
    if constexpr (requires { Space::layer20(y, base, count); }) {
        return Space::layer20(y, base, count);
    } else {
        return y.spans(20, base, count);
    }
}

static Val make_h0(uint32_t pos) {
    return {hx(0x1000 + pos, mix64(pos + 0x77)), false};
}
static Val norm_val(int layer, const Val &in, uint64_t pos) {
    if (in.bad) return {0, true};
    return {hx(in.h ^ (uint64_t(layer) + 1) * 0x9ddfea08eb382d69ULL, pos + 0x111), false};
}
static uint64_t wkv_val(int layer, const Val &x, uint64_t pos) {
    return hx(x.h ^ (0x2222 + uint64_t(layer)), pos * 1315423911ULL);
}
static uint64_t gkv_val(int layer, const Val &x, uint64_t pos) {
    return hx(x.h ^ (0x3333 + uint64_t(layer)), pos * 2654435761ULL);
}
static uint64_t ikey_val(const Val &x, uint64_t pos) {
    return hx(x.h ^ 0x4444, pos * 40503ULL);
}
static uint64_t ffn_val(int layer, const Val &x, uint64_t pos) {
    return hx(x.h ^ (0x5555 + uint64_t(layer) * 97), pos * 1099511628211ULL);
}
static uint64_t attn_val(int layer, const uint64_t xh, uint64_t window_hash, uint64_t global_hash,
                         uint64_t idx_hash, uint64_t pos) {
    uint64_t h = hx(xh, layer + 0x6666);
    h = hx(h, window_hash);
    h = hx(h, global_hash);
    h = hx(h, idx_hash);
    return hx(h, pos);
}

struct Sim {
    Scenario sc;
    State st;
    bool candidate = false;
    Fault fault = Fault::None;
    bool yoco_enabled = true;
    bool use_c17_planner = false;
    SimError err;
    uint64_t ring_err = 0;
    uint64_t final_out = 0;
    uint64_t final_out_rows = 0;
    uint64_t cont_out_dec = 0, cont_dig_dec = 0;
    uint64_t cont_out_spec = 0, cont_dig_spec = 0;
    uint64_t hidden_trace = 0;
    uint64_t prefill_out = 0, prefill_out_rows = 0;
    uint64_t l20_split_steps = 0;
    uint64_t l20_fallback_small = 0;
    uint64_t wrong_used = 0;
    // per-step
    uint32_t chunk_start = 0, chunk_n = 0;
    std::vector<Val> h;
    std::vector<uint8_t> full39;
    std::vector<uint8_t> full20;
    std::vector<uint64_t> taps;
    std::vector<uint8_t> tap_ok;
    std::vector<uint8_t> cand_ok;
    std::vector<uint64_t> cand_val;
    std::vector<uint64_t> topk20;
    std::vector<uint8_t> topk20_ok;
    std::vector<uint64_t> prepack;
    std::vector<Val> prex;
    std::vector<uint32_t> cap_ends;
    std::vector<uint8_t> live_row;

    void init(const Scenario &s, bool cand, Fault f) {
        sc = s;
        candidate = cand;
        fault = f;
        st.init(s.total + 32);
    }
    uint64_t step_abs(uint32_t step_row) const { return uint64_t(chunk_start) + step_row; }

    bool norm_check(int layer, int ffn, uint64_t step_row, const Val &v, const char *where) {
        (void)where;
        if (v.bad) {
            err.set(layer, ffn, 0, step_abs((uint32_t)step_row), "normalize");
            return false;
        }
        return true;
    }
    bool ring_read(int layer, uint32_t span_start_abs, uint64_t pos, const std::vector<uint64_t> &packed,
                   uint64_t &out) {
        if (pos >= span_start_abs) {
            uint64_t idx = pos - span_start_abs;
            if (idx >= packed.size()) { ++ring_err; return false; }
            out = packed[size_t(idx)];
            return true;
        }
        auto &e = st.ring[layer][pos % kWindow];
        if (e.pos != pos) { ++ring_err; return false; }
        out = e.val;
        return true;
    }
    void ring_update(int layer, uint32_t span_start_abs, const std::vector<uint64_t> &packed) {
        uint32_t cnt = uint32_t(packed.size());
        uint32_t tail = std::min<uint32_t>(cnt, kWindow);
        uint32_t skip = cnt - tail;
        for (uint32_t i = 0; i < tail; ++i) {
            uint32_t r = skip + i;
            uint64_t pos = uint64_t(span_start_abs) + r;
            st.ring[layer][pos % kWindow] = {pos, packed[r]};
        }
    }
    void record_capture(int layer, uint32_t span_start_abs, const std::vector<uint64_t> &packed) {
        for (uint32_t e : cap_ends) {
            if (!(e > span_start_abs && e <= uint64_t(span_start_abs) + packed.size())) continue;
            uint64_t h = 0x0ca7c0deULL;
            for (uint64_t pos = uint64_t(e) - kWindow; pos < e; ++pos) {
                uint64_t v = 0;
                if (!ring_read(layer, span_start_abs, pos, packed, v)) {
                    err.set(layer, 0, 6, pos, "capture ring read");
                    return;
                }
                h = hx(h, v ^ (pos * 0x9e3779b9ULL));
            }
            st.cap_ring[e].layer[layer] = h;
        }
    }
    void record_xnorm_capture(int layer) {
        for (uint32_t e : cap_ends) {
            if (e <= chunk_start || e > chunk_start + chunk_n) continue;
            uint32_t r = e - 1 - chunk_start;
            if (r >= h.size()) continue;
            if (h[r].bad) { err.set(layer, 1, 7, e - 1, "capture xnorm bad"); return; }
            if (!st.cap_xnorm.count(e))
                st.cap_xnorm[e] = hx(h[r].h, st.comp[0] ^ mix64(st.comp[1]) ^ mix64(st.comp[2] + 7));
        }
    }
    uint64_t global_sample_hash(int layer, uint64_t abs_pos, uint64_t step_row, uint64_t span_start_abs,
                                const std::vector<uint64_t> &packed) {
        uint32_t cr = cr_of(layer);
        if (!cr) return 0x77777777ULL;
        uint32_t owner = kv_owner_idx(layer);
        if (!st.kv_ok[owner].empty()) {
            uint64_t have = cr ? (abs_pos + 1) / cr : 0;
            if (!have) return 0x88888888ULL;
            std::array<uint64_t, 5> picks = {0, have - 1, have / 2, (have * 3) / 4, have / 5};
            uint64_t h = 0x99999999ULL;
            for (uint64_t g : picks) {
                if (g >= st.kv_ok[owner].size() || !st.kv_ok[owner][size_t(g)]) {
                    err.set(layer, 0, 4, span_start_abs + step_row, "missing global KV");
                    return 0;
                }
                h = hx(h, st.kv[owner][size_t(g)] ^ (g * 0x1000003ULL));
            }
            return h;
        }
        return 0xaaaaULL;
    }
    uint64_t window_hash(int layer, uint64_t abs_pos, uint32_t span_start_abs,
                         const std::vector<uint64_t> &packed) {
        uint64_t h = 0xbbbbULL ^ uint64_t(layer);
        uint64_t lo = abs_pos >= kWindow - 1 ? abs_pos - (kWindow - 1) : 0;
        if (layer < 20) {
            // Layers 0..19 are not modified by the patch; keep their hash O(1)
            // but still read the current row and prior ring slot.
            uint64_t v = 0;
            if (!ring_read(layer, span_start_abs, abs_pos, packed, v)) {
                err.set(layer, 0, 5, abs_pos, "ring read");
                return 0;
            }
            uint64_t old = 0;
            if (lo < abs_pos && !ring_read(layer, span_start_abs, abs_pos - 1, packed, old)) {
                err.set(layer, 0, 5, abs_pos - 1, "ring read prior");
                return 0;
            }
            return hx(hx(h, v), old);
        }
        for (uint64_t pos = lo; pos <= abs_pos; ++pos) {
            uint64_t v = 0;
            if (!ring_read(layer, span_start_abs, pos, packed, v)) {
                err.set(layer, 0, 5, pos, "ring read");
                return 0;
            }
            h = hx(h, v ^ (pos * 0x9e3779b97f4a7c15ULL));
        }
        return h;
    }
    bool check_index_deps(int layer, uint64_t abs_pos, uint64_t step_row) {
        if (layer > 20 && is_index_source_l(layer)) {
            if (!st.ikey_ok.empty()) {
                uint64_t have = abs_pos + 1;
                std::array<uint64_t, 4> picks = {0, abs_pos / 2, abs_pos ? abs_pos - 1 : 0, abs_pos};
                for (uint64_t p : picks) {
                    if (p >= have || p >= st.ikey_ok.size() || !st.ikey_ok[size_t(p)]) {
                        err.set(layer, 0, 3, abs_pos, "missing layer20 index key");
                        return false;
                    }
                }
            }
            if (step_row >= cand_ok.size() || !cand_ok[step_row]) {
                err.set(layer, 0, 2, abs_pos, "missing layer20 candidate blocks");
                return false;
            }
        }
        return true;
    }
    uint64_t index_dep_hash(int layer, uint64_t abs_pos, uint64_t step_row) {
        if (!is_index_source_l(layer)) return 0xccccULL;
        if (layer > 20) {
            uint64_t h = 0xddddULL;
            std::array<uint64_t, 4> picks = {0, abs_pos / 2, abs_pos ? abs_pos - 1 : 0, abs_pos};
            for (uint64_t p : picks) {
                if (p < st.ikey.size() && st.ikey_ok[size_t(p)]) h = hx(h, st.ikey[size_t(p)]);
            }
            h = hx(h, cand_val[step_row]);
            return h;
        }
        return hx(0xeeeeULL, abs_pos);
    }
    void write_global(int source_layer, uint32_t step_row, uint64_t abs_pos, const Val &x,
                      bool skip_dead, bool skip_ikey_dead, bool full_mask_row) {
        if (skip_dead && !full_mask_row) return;
        uint32_t cr = cr_of(source_layer);
        uint64_t pos = cr == 2 ? (abs_pos / 2) : abs_pos;
        if (cr == 2) {
            int ci = source_layer == 2 ? 0 : source_layer == 8 ? 1 : 2;
            st.comp[ci] = hx(st.comp[ci] ^ mix64(pos), gkv_val(source_layer, x, step_row));
        }
        uint32_t owner = kv_owner_idx(source_layer);
        if (pos < st.kv[owner].size()) {
            st.kv[owner][size_t(pos)] = gkv_val(source_layer, x, step_row);
            st.kv_ok[owner][size_t(pos)] = 1;
        }
        if (source_layer == 20) {
            if (skip_ikey_dead && !full_mask_row) return;
            uint64_t ipos = cr == 2 ? (abs_pos / 2) : abs_pos;
            if (ipos < st.ikey.size()) {
                st.ikey[size_t(ipos)] = ikey_val(x, step_row);
                st.ikey_ok[size_t(ipos)] = 1;
            }
        }
    }

    struct Seg { uint32_t first, count; bool kv_only; };
    template<class Yoco>
    std::vector<Seg> wrong_l20_spans(const Yoco &y, uint32_t base, uint32_t count) const {
        std::vector<Seg> out;
        std::vector<uint8_t> full(count, 0);
        auto s21 = y.spans(21, base, count);
        for (auto &p : s21)
            if (!p.kv_only)
                for (uint32_t i = 0; i < p.count; ++i) full[p.first - base + i] = 1;
        uint32_t i = 0;
        while (i < count) {
            uint8_t k = full[i];
            uint32_t j = i + 1;
            while (j < count && full[j] == k) ++j;
            out.push_back({base + i, j - i, k == 0});
            i = j;
        }
        return out;
    }

    template<class Space>
    void simulate_batch_stage(const typename Space::YocoPlan &y, uint32_t batch_start,
                              uint32_t batch_count, int layer, int ffn) {
        if (err.failed) return;
        const bool l20_candidate = candidate && Space::split_capable() && layer == kCandidateLayer &&
                                   y.active() && !sc.spec_verify && !sc.image_rows && !sc.image_row_kind;
        // Gate mirrors target_stage: prompt_block original > 16 (paired fallback).
        bool split_gate = false;
        uint32_t block_orig = 0;
        if (l20_candidate) {
            uint32_t pos = chunk_start + batch_start;
            uint32_t offset = pos % kAttnBatchRows;
            block_orig = std::min<uint32_t>(kAttnBatchRows, sc.total - (pos - offset));
            split_gate = block_orig > 16u;
            if (ffn == 0) {
                if (split_gate) ++l20_split_steps;
                else if (block_orig <= 16u) ++l20_fallback_small;
            }
        }
        // Build span list.
        std::vector<Seg> segs;
        if (split_gate) {
            if (fault == Fault::WrongL20Boundary && layer == 20 && ffn == 0) {
                ++wrong_used;
                segs = wrong_l20_spans(y, batch_start, batch_count);
            } else {
                auto sp = planner_layer20<Space>(y, batch_start, batch_count);
                for (auto &p : sp) segs.push_back({p.first, p.count, p.kv_only});
            }
        } else {
            auto sp = Space::spans(y, layer, batch_start, batch_count);
            for (auto &p : sp) segs.push_back({p.first, p.count, p.kv_only});
        }
        if (split_gate && layer == 20) {
            for (auto &s : segs) {
                if (s.kv_only) continue;
                for (uint32_t i = 0; i < s.count; ++i)
                    if (s.first + i >= batch_start && s.first + i < batch_start + batch_count)
                        full20[s.first + i] = 1;
            }
        }
        if (split_gate && ffn == 0) {
            // Source prepass over the full batch: normalize all rows first.
            uint32_t b0 = batch_start, b1 = batch_start + batch_count;
            for (uint32_t r = b0; r < b1; ++r) {
                uint64_t abs = step_abs(r);
                prex[r] = norm_val(20, h[r], abs);
                if (!norm_check(20, 0, r, prex[r], "l20 source normalize")) return;
            }
            for (uint32_t r = b0; r < b1; ++r) {
                uint64_t abs = step_abs(r);
                prepack[r] = wkv_val(20, prex[r], abs);
            }
            bool drop_global = (fault == Fault::DropL20GlobalDead);
            bool drop_ikey = (fault == Fault::DropL20GlobalDead || fault == Fault::DropL20IkeyDead);
            for (uint32_t r = b0; r < b1; ++r) {
                uint64_t abs = step_abs(r);
                write_global(20, r, abs, prex[r], drop_global, drop_ikey, full20[r] != 0);
            }
            if (fault == Fault::PrewriteRingBeforeAttn) {
                std::vector<uint64_t> all(batch_count);
                for (uint32_t r = 0; r < batch_count; ++r) all[r] = prepack[b0 + r];
                // Prewrite the full batch tail before any span query.
                ring_update(20, uint32_t(chunk_start + batch_start), all);
            }
        }
        // Process spans in order.
        for (auto &s : segs) {
            if (err.failed) return;
            uint32_t span_step = s.first, cnt = s.count;
            uint64_t span_abs_start = uint64_t(chunk_start) + span_step;
            if (s.kv_only) {
                if (ffn) continue;
                if (split_gate) {
                    std::vector<uint64_t> packed(cnt);
                    for (uint32_t i = 0; i < cnt; ++i) packed[i] = prepack[span_step + i];
                    if (!(fault == Fault::DropL20RingSource) &&
                        !(fault == Fault::PrewriteRingBeforeAttn))
                        ring_update(20, uint32_t(span_abs_start), packed);
                    continue;
                }
                // Existing layers >20 kv_only prologue: normalize, wkv, ring update.
                std::vector<uint64_t> packed(cnt);
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t r = span_step + i;
                    uint64_t abs = step_abs(r);
                    Val x = norm_val(layer, h[r], abs);
                    if (!norm_check(layer, 0, r, x, "late kv normalize")) return;
                    packed[i] = wkv_val(layer, x, abs);
                }
                ring_update(layer, uint32_t(span_abs_start), packed);
                continue;
            }
            // Full span.
            if (ffn) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t r = span_step + i;
                    uint64_t abs = step_abs(r);
                    Val x = norm_val(layer, h[r], abs);
                    if (!norm_check(layer, 1, r, x, "ffn normalize")) return;
                    if (candidate && Space::split_capable() && layer == 20 &&
                        fault == Fault::DropL20FfnLive)
                        continue;
                    h[r] = {ffn_val(layer, x, abs), false};
                    if (layer < 20 || (r < live_row.size() && live_row[r]))
                        hidden_trace = hx(hidden_trace,
                            mix64(uint64_t(layer) * 2 + 1) ^ abs ^ h[r].h);
                    if (layer == kLayers - 1) {
                        full39[r] = 1;
                        final_out = hx(final_out, h[r].h ^ (abs * 0x1000003ULL));
                        ++final_out_rows;
                    }
                }
                continue;
            }
            // Attention stage full span.
            std::vector<uint64_t> packed(cnt);
            std::vector<Val> xvals(cnt);
            if (split_gate && layer == 20) {
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t r = span_step + i;
                    packed[i] = prepack[r];
                    xvals[i] = prex[r];
                }
            } else {
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t r = span_step + i;
                    uint64_t abs = step_abs(r);
                    Val x = norm_val(layer, h[r], abs);
                    if (!norm_check(layer, 0, r, x, "attn normalize")) return;
                    xvals[i] = x;
                    packed[i] = wkv_val(layer, x, abs);
                }
                // Source writes for layers <= 20 (original path and layers 2/8/14).
                if (layer <= 20) {
                    for (uint32_t i = 0; i < cnt; ++i) {
                        uint32_t r = span_step + i;
                        uint64_t abs = step_abs(r);
                        if (is_kv_source_l(layer) || layer == 20)
                            write_global(layer == 20 ? 20 : layer, r, abs, xvals[i], false, false, true);
                    }
                }
            }
            if (layer == 20 && split_gate) {
                // Index query for live span rows (query work).
                bool drop_idx = (fault == Fault::DropL20IndexLive);
                if (!drop_idx) {
                    for (uint32_t i = 0; i < cnt; ++i) {
                        uint32_t r = span_step + i;
                        uint64_t abs = step_abs(r);
                        if (!check_index_deps(20, abs, r)) return;
                        cand_ok[r] = 1;
                        cand_val[r] = hx(xvals[i].h ^ 0x2468ULL, abs);
                        topk20_ok[r] = 1;
                        topk20[r] = hx(xvals[i].h ^ 0x1357ULL, abs);
                    }
                }
            } else if (layer == 20) {
                // Original layer 20 index query for all full rows.
                for (uint32_t i = 0; i < cnt; ++i) {
                    uint32_t r = span_step + i;
                    uint64_t abs = step_abs(r);
                    cand_ok[r] = 1;
                    cand_val[r] = hx(xvals[i].h ^ 0x2468ULL, abs);
                    topk20_ok[r] = 1;
                    topk20[r] = hx(xvals[i].h ^ 0x1357ULL, abs);
                }
            }
            // Attention and captures for each full row.
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t r = span_step + i;
                uint64_t abs = step_abs(r);
                if (layer == 20 && split_gate) {
                    if (!topk20_ok[r]) { err.set(20, 0, 8, abs, "missing layer20 topk"); return; }
                }
                if (layer > 20 && !check_index_deps(layer, abs, r)) return;
                uint64_t wh = window_hash(layer, abs, uint32_t(span_abs_start), packed);
                if (err.failed) return;
                uint64_t gh = global_sample_hash(layer, abs, r, uint32_t(span_abs_start), packed);
                if (err.failed) return;
                uint64_t ih = index_dep_hash(layer, abs, r);
                uint64_t pre_h = h[r].h;
                uint64_t ah = attn_val(layer, xvals[i].h, wh, gh, ih, abs);
                h[r] = {ah, false};
                if (layer < 20 || (r < live_row.size() && live_row[r]))
                    hidden_trace = hx(hidden_trace,
                        mix64(uint64_t(layer) * 2) ^ abs ^ h[r].h);
                if (layer >= 37) {
                    taps[r] = hx(taps[r], pre_h ^ (uint64_t(layer) * 0x7777ULL));
                    tap_ok[r] = 1;
                }
            }
            // Capture ring snapshots in this span before ring update.
            record_capture(layer, uint32_t(span_abs_start), packed);
            if (err.failed) return;
            // Ring update (for multi-span layers>20, each full span updates tail).
            if (!(split_gate && layer == 20 && fault == Fault::PrewriteRingBeforeAttn)) {
                bool skip_ring = (split_gate && layer == 20 && fault == Fault::DropL20RingSource && false);
                if (!skip_ring) ring_update(layer, uint32_t(span_abs_start), packed);
            }
        }
        // Poison skipped layer-20 output rows after layer-20 FFN stage.
        if (sc.poison_dead_l20 && candidate && Space::split_capable() && split_gate &&
            layer == 20 && ffn && fault == Fault::None) {
            for (uint32_t r = batch_start; r < batch_start + batch_count; ++r)
                if (!full20[r]) { h[r].bad = true; h[r].h = 0xdeadbeefULL; }
        }
    }

    // Batch splitting matching target_layers prompt_partition/prompt_tile_end.
    struct Batch { uint32_t start, count; };
    struct BatchPlan { std::vector<std::vector<Batch>> groups; bool tile_outer = false; };

    template<class Space>
    void run_chunk(uint32_t start, uint32_t n, uint32_t ci) {
        if (err.failed) return;
        chunk_start = start;
        chunk_n = n;
        h.assign(n, {});
        full39.assign(n, 0);
        full20.assign(n, 0);
        taps.assign(n, 0);
        tap_ok.assign(n, 0);
        cand_ok.assign(n, 0);
        cand_val.assign(n, 0);
        topk20.assign(n, 0);
        topk20_ok.assign(n, 0);
        prepack.assign(n, 0);
        prex.assign(n, {});
        for (uint32_t i = 0; i < n; ++i) h[i] = make_h0(start + i);
        cap_ends.clear();
        for (uint32_t e : sc.cuts)
            if (e && e % kWindow == 0 && e > start && e <= start + n) cap_ends.push_back(e);
        if (sc.prefix && sc.prefix % kWindow == 0 && sc.prefix > start && sc.prefix <= start + n)
            cap_ends.push_back(sc.prefix);

        auto plan = Space::make_plan(sc, start, n, ci);
        auto yoco = Space::make_yoco(plan, start, sc, yoco_enabled);
        live_row.assign(n, 0);
        if (!yoco.active()) {
            std::fill(live_row.begin(), live_row.end(), 1);
        } else {
            for (int layer = 21; layer < kLayers; ++layer) {
                auto sp = Space::spans(yoco, layer, 0, n);
                for (auto &p : sp)
                    for (uint32_t i = 0; i < p.count; ++i)
                        if (p.first + i < n) live_row[p.first + i] = 1;
            }
        }
        BatchPlan bp;
        {
            // make_batches only depends on shim fields; use V-shaped computation.
            if (!n) return;
            uint32_t pos = chunk_start;
            uint32_t offset = pos % kAttnBatchRows;
            uint32_t block_orig = sc.total > (pos - offset)
                ? std::min<uint32_t>(kAttnBatchRows, sc.total - (pos - offset)) : 0;
            uint32_t left = block_orig - offset;
            bool ordered = false;
            uint32_t cut = n;
            if (left && left < n) {
                cut = left;
                ordered = (n - left) > kAttnBatchRows;
            } else {
                bool split = n > kAttnBatchRows;
                if (split) {
                    uint32_t begin1 = ((n + kWindow) / (2 * kWindow)) * kWindow;
                    cut = begin1;
                    if (!cut || cut >= n) cut = n / 2;
                } else cut = n;
            }
            if (ordered) {
                bp.tile_outer = true;
                for (uint32_t first = 0; first < n;) {
                    uint32_t stop = first + 1;
                    uint32_t row_pos = chunk_start + first;
                    uint32_t o = row_pos % kAttnBatchRows;
                    uint32_t orig = sc.total > (row_pos - o)
                        ? std::min<uint32_t>(kAttnBatchRows, sc.total - (row_pos - o)) : 0;
                    if (orig) stop = std::min(n, first + orig - o);
                    else if (n > kAttnBatchRows)
                        stop = std::min(n, first + ((n + kWindow) / (2 * kWindow)) * kWindow);
                    if (stop <= first) stop = first + 1;
                    bp.groups.push_back({{first, stop - first}});
                    first = stop;
                }
            } else if (cut < n) {
                bp.groups.push_back({{0, cut}, {cut, n - cut}});
            } else {
                bp.groups.push_back({{0, n}});
            }
        }
        auto stage_all = [&](Batch b, int layer, int ffn) {
            if (err.failed) return;
            simulate_batch_stage<Space>(yoco, b.start, b.count, layer, ffn);
        };
        if (bp.tile_outer) {
            for (auto &g : bp.groups) {
                if (err.failed) return;
                for (int layer = 0; layer < kLayers && !err.failed; ++layer) {
                    for (int ffn = 0; ffn < 2 && !err.failed; ++ffn) {
                        if (layer == 20 && ffn == 0 && sc.malformed_abs >= 0) {
                            for (auto &b : g) {
                                uint32_t abs_r = uint32_t(sc.malformed_abs) - chunk_start;
                                if (abs_r >= b.start && abs_r < b.start + b.count)
                                    h[abs_r].bad = true;
                            }
                        }
                        for (auto &b : g) {
                            stage_all(b, layer, ffn);
                            if (err.failed) break;
                        }
                    }
                }
            }
        } else {
            for (int layer = 0; layer < kLayers && !err.failed; ++layer) {
                for (int ffn = 0; ffn < 2 && !err.failed; ++ffn) {
                    for (auto &g : bp.groups) {
                        if (layer == 20 && ffn == 0 && sc.malformed_abs >= 0) {
                            for (auto &b : g) {
                                uint32_t abs_r = uint32_t(sc.malformed_abs) - chunk_start;
                                if (abs_r >= b.start && abs_r < b.start + b.count)
                                    h[abs_r].bad = true;
                            }
                        }
                        for (auto &b : g) {
                            stage_all(b, layer, ffn);
                            if (err.failed) break;
                        }
                        if (err.failed) break;
                    }
                }
            }
        }
        if (err.failed) return;
        // Record capture x_norm / final normalized rows.
        record_xnorm_capture(kLayers - 1);
        if (err.failed) return;
        // Draft seed snapshot (mtp_seed uses seeds()/seed_padding at layer 39).
        std::vector<uint64_t> seed_ring(kWindow, 0);
        auto seed_spans = yoco.seeds(n);
        for (auto &sp : seed_spans) {
            for (uint32_t i = sp.first; i < sp.first + sp.count; ++i) {
                uint64_t v = 0;
                uint32_t r = i;
                if (r < n && tap_ok[r] && full39[r]) v = taps[r];
                seed_ring[(start + i) % kWindow] = v;
            }
        }
        for (uint32_t e : sc.cuts) {
            if (e && e % kWindow == 0 && e > start && e <= start + n) {
                uint64_t hh = 0;
                for (uint32_t w = 0; w < kWindow; ++w) hh = hx(hh, seed_ring[w] ^ (w * 0x1551ULL));
                st.seed_snap[e] = hh;
            }
        }
        if (sc.prefix && sc.prefix % kWindow == 0 && sc.prefix > start && sc.prefix <= start + n) {
            uint64_t hh = 0;
            for (uint32_t w = 0; w < kWindow; ++w) hh = hx(hh, seed_ring[w] ^ (w * 0x1551ULL));
            st.seed_snap[sc.prefix] = hh;
        }
        st.processed = start + n;
    }

    // Decode / speculative continuation on the persistent state.
    template<class Space>
    void run_continuation(uint32_t rows, bool spec) {
        if (err.failed) return;
        uint32_t start = st.processed;
        Scenario dummy = sc;
        dummy.name = "continuation";
        dummy.total = start + rows;
        dummy.cuts = {};
        dummy.prefix = 0;
        dummy.emits.clear();
        dummy.emit_last = false;
        dummy.poison_dead_l20 = false;
        dummy.continuation = false;
        auto plan = Space::make_plan(dummy, start, rows, 0);
        // Force inactive YocoPlan via spec_replay/spec_verify flag for spec path;
        // for decode plan slots kind stays prefill? Mark spec_verify for spec and
        // use kind=0 for decode so YocoPlan is inactive either way.
        for (auto &s : plan.slots) s.kind = 0;
        if (spec) plan.spec_verify = 1;
        auto yoco = Space::make_yoco(plan, start, dummy, true);
        chunk_start = start;
        chunk_n = rows;
        h.assign(rows, {});
        full39.assign(rows, 0);
        full20.assign(rows, 0);
        taps.assign(rows, 0);
        tap_ok.assign(rows, 0);
        cand_ok.assign(rows, 0);
        cand_val.assign(rows, 0);
        topk20.assign(rows, 0);
        topk20_ok.assign(rows, 0);
        prepack.assign(rows, 0);
        prex.assign(rows, {});
        cap_ends.clear();
        live_row.assign(rows, 1);
        for (uint32_t i = 0; i < rows; ++i) h[i] = make_h0(start + i);
        for (int layer = 0; layer < kLayers && !err.failed; ++layer) {
            for (int ffn = 0; ffn < 2 && !err.failed; ++ffn) {
                simulate_batch_stage<Space>(yoco, 0, rows, layer, ffn);
            }
        }
        if (!err.failed) st.processed = start + rows;
    }
};

// ------------------------------ planner checks --------------------------------

static std::vector<uint32_t> emit_abs_list(const Scenario &sc, uint32_t start, uint32_t count) {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t abs = start + i;
        bool emit = false;
        for (uint32_t e : sc.emits) if (abs == e) emit = true;
        if (sc.emit_last && abs + 1 == sc.total) emit = true;
        if (emit) out.push_back(abs + 1);
    }
    return out;
}

// ------------------------------ planner checks --------------------------------

template<class Space>
static uint64_t check_plan_invariants(const Scenario &sc, uint32_t start, uint32_t count,
                                      uint64_t &checks, uint64_t &failures,
                                      bool expect_inactive = false) {
    typename Space::StepPlan plan = Space::make_plan(sc, start, count, 0);
    auto y = Space::make_yoco(plan, start, sc, true);
    ++checks;
    if (expect_inactive && y.active()) { ++failures; std::printf("FAIL inactive %s start=%u\n", sc.name.c_str(), start); }
    // layer20 coverage/partition and equality with layer21 processed rows.
    auto l20 = planner_layer20<Space>(y, 0, count);
    if (!y.active()) {
        ++checks;
        if (l20.size() != 1 || l20.begin()->first != 0 || l20.begin()->count != count || l20.begin()->kv_only)
            { ++failures; std::printf("FAIL inactive layer20 span %s\n", sc.name.c_str()); }
        return 0;
    }
    if constexpr (!Space::split_capable()) {
        ++checks;
        if (l20.size() != 1 || l20.begin()->first != 0 || l20.begin()->count != count ||
            l20.begin()->kv_only) {
            ++failures;
            std::printf("FAIL base layer20 not full span %s\n", sc.name.c_str());
        }
        return 0;
    }
    uint32_t cursor = 0;
    std::vector<uint8_t> live20(count, 0), live21(count, 0);
    for (auto &p : l20) {
        ++checks;
        if (p.count == 0 || p.first != cursor || uint64_t(p.first) + p.count > count) {
            ++failures;
            std::printf("FAIL layer20 coverage %s first=%u count=%u cursor=%u\n",
                        sc.name.c_str(), p.first, p.count, cursor);
            break;
        }
        if (!p.kv_only)
            for (uint32_t i = 0; i < p.count; ++i) live20[p.first + i] = 1;
        cursor += p.count;
    }
    ++checks;
    if (cursor != count) { ++failures; std::printf("FAIL layer20 gap %s cursor=%u count=%u\n", sc.name.c_str(), cursor, count); }
    for (int layer : {21, 24, 28, 32, 36, 39}) {
        auto s = y.spans(layer, 0, count);
        for (auto &p : s)
            for (uint32_t i = 0; i < p.count; ++i)
                if (p.first + i < count) live21[p.first + i] = 1;
    }
    ++checks;
    for (uint32_t r = 0; r < count; ++r) {
        if (live20[r] != live21[r]) {
            ++failures;
            std::printf("FAIL layer20_live_vs_layer21 %s row=%u l20=%u l21=%u\n",
                        sc.name.c_str(), r, live20[r], live21[r]);
            break;
        }
    }
    // Direct endpoint formula for layer20 live rows: exists endpoint E with
    // r in [max(0, begin(21,E)-(kWindow-1)), E).
    // Recover endpoints via observable spans at layer 21 only is circular; use
    // explicit scenario endpoints + constructor rules.
    std::vector<uint32_t> eps;
    eps.push_back(sc.total);
    for (auto c : sc.cuts) if (c > start) eps.push_back(c);
    if (sc.prefix > start) eps.push_back(sc.prefix);
    for (uint32_t e : emit_abs_list(sc, start, count)) if (e > start) eps.push_back(e);
    ++checks;
    for (uint32_t r = 0; r < count; ++r) {
        uint64_t abs = uint64_t(start) + r;
        bool live = false;
        for (uint32_t E : eps) {
            int64_t d = (int64_t(kLayers) - 21) * kWindow;
            uint32_t page = E / kWindow * kWindow;
            uint32_t full = uint64_t(page) > uint64_t(d) ? page - uint32_t(d) : 0;
            uint32_t lo = full ? full - (kWindow - 1) : 0;
            if (abs >= lo && abs < E) live = true;
        }
        if (live != (live20[r] != 0)) {
            ++failures;
            std::printf("FAIL endpoint formula %s row=%u got=%u want=%u\n",
                        sc.name.c_str(), r, live20[r], (unsigned)live);
            break;
        }
    }
    return 0;
}

// Run one scenario over all its sequential chunks.
template<class Space>
static Sim run_scenario(const Scenario &sc, bool candidate, Fault fault = Fault::None,
                        bool yoco_enabled = true) {
    Sim sim;
    sim.init(sc, candidate, fault);
    sim.yoco_enabled = yoco_enabled;
    uint32_t start = 0, ci = 0;
    while (start < sc.total) {
        uint32_t n = sc.chunks.empty() ? sc.total - start : sc.chunks[ci % sc.chunks.size()];
        if (!n) n = 1;
        if (start + n > sc.total) n = sc.total - start;
        sim.run_chunk<Space>(start, n, ci);
        if (sim.err.failed) break;
        start += n;
        ++ci;
    }
    if (!sim.err.failed && sc.continuation) {
        sim.prefill_out = sim.final_out;
        sim.prefill_out_rows = sim.final_out_rows;
        sim.final_out = 0;
        sim.final_out_rows = 0;
        sim.run_continuation<Space>(1, false);
        sim.cont_out_dec = sim.final_out;
        sim.cont_dig_dec = sim.st.digest();
        if (!sim.err.failed) {
            sim.final_out = 0;
            sim.final_out_rows = 0;
            sim.run_continuation<Space>(4, true);
            sim.cont_out_spec = sim.final_out;
            sim.cont_dig_spec = sim.st.digest();
        }
    }
    return sim;
}

struct Compare {
    bool equal = false;
    std::string why;
};
static Compare compare_sims(const Sim &a, const Sim &b) {
    auto neq = [](uint64_t x, uint64_t y, const char *what, std::string &why) {
        if (x == y) return false;
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s %llu != %llu", what,
                      (unsigned long long)x, (unsigned long long)y);
        why = buf;
        return true;
    };
    if (a.err.failed || b.err.failed) {
        if (a.err.failed != b.err.failed) return {false, "one arm failed"};
        if (a.err.layer != b.err.layer || a.err.ffn != b.err.ffn ||
            a.err.op != b.err.op || a.err.row != b.err.row ||
            a.err.msg != b.err.msg) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "fail mismatch A(%d,%d,%d,%llu,%s) B(%d,%d,%d,%llu,%s)",
                          a.err.layer, a.err.ffn, a.err.op,
                          (unsigned long long)a.err.row, a.err.msg.c_str(),
                          b.err.layer, b.err.ffn, b.err.op,
                          (unsigned long long)b.err.row, b.err.msg.c_str());
            return {false, buf};
        }
        return {true, "both rejected identically"};
    }
    std::string why;
    if (neq(a.st.digest(), b.st.digest(), "state_digest", why)) return {false, why};
    if (neq(a.hidden_trace, b.hidden_trace, "hidden_trace", why)) return {false, why};
    if (neq(a.prefill_out, b.prefill_out, "prefill_out", why)) return {false, why};
    if (neq(a.prefill_out_rows, b.prefill_out_rows, "prefill_out_rows", why)) return {false, why};
    if (neq(a.final_out, b.final_out, "final_out", why)) return {false, why};
    if (neq(a.final_out_rows, b.final_out_rows, "final_out_rows", why)) return {false, why};
    if (neq(a.st.processed, b.st.processed, "processed", why)) return {false, why};
    if (neq(a.ring_err, b.ring_err, "ring_err", why)) return {false, why};
    if (neq(a.cont_out_dec, b.cont_out_dec, "cont_out_dec", why)) return {false, why};
    if (neq(a.cont_dig_dec, b.cont_dig_dec, "cont_dig_dec", why)) return {false, why};
    if (neq(a.cont_out_spec, b.cont_out_spec, "cont_out_spec", why)) return {false, why};
    if (neq(a.cont_dig_spec, b.cont_dig_spec, "cont_dig_spec", why)) return {false, why};
    return {true, "exact persistent state, progress, captures, seeds, outputs and continuation"};
}

// ------------------------------ counters -----------------------------------

template<class Space>
constexpr bool space_has_shared_table() {
    return std::is_same_v<Space, C17Space> || std::is_same_v<Space, C17D164Space>;
}
template<class Space>
bool planner_late_dead(const typename Space::YocoPlan &y, unsigned row, unsigned count) {
    if constexpr (requires { y.late_dead(row, count); }) return y.late_dead(row, count);
    else return false;
}

struct Arm {
    std::string name;
    std::map<std::string, uint64_t> c;
};

template<class Space>
static std::map<std::string, uint64_t> count_arm(bool split, bool yoco_enabled,
                                                 bool dist_enabled, bool c17_wire_skip) {
    using namespace hmrt::dist_idx;
    Scenario sc;
    sc.total = 409600;
    sc.chunks = {4096};
    std::map<std::string, uint64_t> c;
    auto inc = [&](const char *k, uint64_t v) { c[k] += v; };
    uint32_t start = 0, ci = 0;
    while (start < sc.total) {
        uint32_t n = std::min<uint32_t>(4096, sc.total - start);
        auto plan = Space::make_plan(sc, start, n, ci);
        auto y = Space::make_yoco(plan, start, sc, yoco_enabled);
        // Per-layer rows and spans.
        for (int layer = 0; layer < kLayers; ++layer) {
            auto sp = (split && yoco_enabled && Space::split_capable() && layer == 20)
                ? planner_layer20<Space>(y, 0, n)
                : y.spans(layer, 0, n);
            uint32_t kv_rows = 0, full_rows = 0;
            for (auto &p : sp) {
                if (p.kv_only) kv_rows += p.count;
                else full_rows += p.count;
            }
            if (layer < 20) {
                inc("layers0_19_full_rows", full_rows);
            } else if (layer == 20) {
                inc("layer20_source_rows", n);
                inc("layer20_full_query_rows", full_rows);
                inc("layer20_full_attn_rows", full_rows);
                inc("layer20_wo_rows", full_rows);
                inc("layer20_ffn_rows", full_rows);
                inc("layer20_residual_rows", full_rows);
                inc("layer20_index_query_rows", full_rows);
                inc("layer20_candidate_block_rows", full_rows);
                inc("layer20_q_projection_rows", full_rows);
                // Ring update tail rows: one window_ring_update per processed span.
                for (auto &p : sp)
                    inc("layer20_ring_update_rows", std::min<uint32_t>(p.count, 128));
                // Dist-index layer-20 calls for full spans with n>512 and eligible.
                for (auto &p : sp) {
                    if (p.kv_only) continue;
                    uint32_t base = p.first, count = p.count;
                    uint32_t abs_start = start + base;
                    uint32_t ctx_n = abs_start + count; // cr=1
                    if (ctx_n <= 512) continue;
                    if (dist_enabled && count >= kPrefillMinRows && count <= kMaxBatchRows &&
                        ctx_n >= kMinGroups) {
                        bool wire_blocks = c17_wire_skip
                            ? !planner_late_dead<Space>(y, base, count) : true;
                        uint32_t rounds = chunk_count(count, wire_blocks, kDefaultWireCapBytes);
                        ChunkPlan cp{};
                        for (uint32_t r = 0; r < rounds; ++r) {
                            if (!build_chunk_plan(count, wire_blocks, r, kDefaultWireCapBytes, cp))
                                break;
                            inc("layer20_dist_wire_posted_bytes", cp.total_bytes);
                            inc("layer20_dist_wire_received_bytes", 2 * cp.total_bytes);
                            for (uint32_t k = 0; k < kWorldSize; ++k)
                                inc("layer20_dist_validate_wire_rows", cp.row_count[k]);
                            if (!wire_blocks && count) {
                                // c17 validates owned candidate blocks per rank in slices.
                                for (uint32_t k = 0; k < kWorldSize; ++k) {
                                    uint32_t owned = cp.row_count[k];
                                    inc("layer20_dist_dead_validate_rows", owned);
                                    inc("layer20_dist_dead_validate_d2h_bytes",
                                        uint64_t(owned) * 2048u * 4u);
                                }
                            }
                        }
                        inc("layer20_dist_calls", 1);
                        inc("layer20_dist_rounds", rounds);
                    }
                }
            } else {
                inc("layers21_39_kv_only_rows", kv_rows);
                inc("layers21_39_full_rows", full_rows);
                if (is_index_source_l(layer)) inc("layers21_39_index_query_rows", full_rows);
            }
        }
        // Table fill rows in layer 20 for the non-shared V path.
        if (!space_has_shared_table<Space>() && !split)
            inc("layer20_table_fill_rows", n);
        // Exact required KV/global rows are all rows at layer 20 in every arm.
        inc("layer20_source_normalize_rows", n);
        inc("layer20_source_wkv_rows", n);
        inc("layer20_source_pack_window_rows", n);
        inc("layer20_source_comp_kv_rows", n);
        inc("layer20_source_comp_key_rows", n);
        inc("layer20_source_pages_rows", n);
        inc("layer20_source_ikey_rows", n);
        start += n;
        ++ci;
    }
    return c;
}

static std::vector<Scenario> make_scenarios() {
    std::vector<Scenario> v;
    {
        Scenario s; s.name = "endpoint_aligned"; s.total = 4096; v.push_back(s);
    }
    {
        Scenario s; s.name = "endpoint_unaligned"; s.total = 3975;
        s.cuts[0] = 1024; s.prefix = 3968; v.push_back(s);
    }
    {
        Scenario s; s.name = "endpoint_emit_gap"; s.total = 10000;
        s.chunks = {4096, 4096, 1808}; s.prefix = 9984;
        s.cuts[0] = 3456; s.emits = {3499}; s.continuation = true;
        v.push_back(s);
    }
    {
        Scenario s; s.name = "nonaligned_chunks"; s.total = 69650;
        s.chunks = {2051, 7925, 4096, 8192}; s.prefix = 69632;
        s.cuts = {5888, 8192, 12032, 24832, 0, 0, 0};
        s.continuation = true; v.push_back(s);
    }
    {
        Scenario s; s.name = "ragged_small"; s.total = 4096;
        s.chunks = {16, 100, 3980}; v.push_back(s);
    }
    {
        Scenario s; s.name = "small_fallback"; s.total = 4100;
        s.chunks = {4096, 4}; v.push_back(s);
    }
    {
        Scenario s; s.name = "image_fallback"; s.total = 4096;
        s.image_rows = true; s.image_row_kind = true; v.push_back(s);
    }
    {
        Scenario s; s.name = "spec_plan"; s.total = 4096;
        s.spec_verify = true; v.push_back(s);
    }
    {
        Scenario s; s.name = "malformed_dead"; s.total = 4096;
        s.malformed_abs = 100; v.push_back(s);
    }
    {
        Scenario s; s.name = "malformed_live"; s.total = 4096;
        s.malformed_abs = 2000; v.push_back(s);
    }
    {
        Scenario s; s.name = "poison_dead_l20"; s.total = 10000;
        s.chunks = {4096, 4096, 1808}; s.prefix = 9984; s.cuts[0] = 3456;
        s.poison_dead_l20 = true; s.continuation = true; v.push_back(s);
    }
    {
        Scenario s; s.name = "max_endpoints"; s.total = 100000;
        s.chunks = {4096};
        s.cuts = {128, 256, 384, 512, 640, 768, 896};
        s.prefix = 9984; s.emits = {100}; v.push_back(s);
    }
    {
        Scenario s; s.name = "full_409600"; s.total = 409600;
        s.chunks = {4096}; v.push_back(s);
    }
    return v;
}

static bool scenario_expect_inactive(const Scenario &s) {
    return s.spec_verify || s.image_rows || s.image_row_kind;
}

template<class Space>
static bool run_planner_checks(const std::vector<Scenario> &scs, uint64_t &checks,
                               uint64_t &fails) {
    bool ok = true;
    for (auto &sc : scs) {
        uint32_t start = 0, ci = 0;
        while (start < sc.total) {
            uint32_t n = sc.chunks.empty() ? sc.total - start : sc.chunks[ci % sc.chunks.size()];
            if (!n) n = 1;
            if (start + n > sc.total) n = sc.total - start;
            uint64_t f0 = fails;
            check_plan_invariants<Space>(sc, start, n, checks, fails,
                                         scenario_expect_inactive(sc));
            if (fails != f0) ok = false;
            start += n;
            ++ci;
        }
    }
    return ok;
}

static void check_adverse(std::string &out, uint64_t &fails) {
    auto one = [&](auto SpaceTag, const char *label) {
        using S = std::remove_reference_t<decltype(SpaceTag)>;
        Scenario sc; sc.total = 4096;
        auto p = S::make_plan(sc, 0, 4096, 0);
        auto expect_inactive = [&](auto &plan, const char *why) {
            auto y = S::make_yoco(plan, 0, sc, true);
            if (y.active()) {
                ++fails;
                std::printf("FAIL adverse %s %s active\n", label, why);
            } else {
                auto l20 = planner_layer20<S>(y, 0, 4096);
                if (l20.size() != 1 || l20.begin()->first != 0 || l20.begin()->count != 4096 ||
                    l20.begin()->kv_only) {
                    ++fails;
                    std::printf("FAIL adverse %s %s fallback spans\n", label, why);
                }
            }
        };
        { auto q = p; q.slots[0].late_flags = 0; expect_inactive(q, "late_flags=0"); }
        { auto q = p; q.spec_verify = 1; expect_inactive(q, "spec_verify"); }
        { auto q = p; q.n_image_rows = 1; expect_inactive(q, "image_rows"); }
        { auto q = p; q.slots[0].kind = 0; expect_inactive(q, "decode_slot"); }
        { auto q = p; q.rows[0].kind = 1; expect_inactive(q, "image_row_kind"); }
        { auto q = p; q.slots.emplace_back(); expect_inactive(q, "two_slots"); }
        { auto q = p; q.slots[0].total_prompt_tokens = 0; expect_inactive(q, "zero_prompt"); }
        out += std::string(label) + " adverse ok\n";
    };
    one(VSpace{}, "V");
    one(C17Space{}, "c17");
    one(D164Space{}, "d164");
    one(C17D164Space{}, "c17d164");
}

static void print_counters(const std::vector<Arm> &arms, std::FILE *f) {
    static const char *keys[] = {
        "layers0_19_full_rows", "layer20_source_rows", "layer20_full_query_rows",
        "layer20_full_attn_rows", "layer20_wo_rows", "layer20_ffn_rows",
        "layer20_residual_rows", "layer20_index_query_rows", "layer20_candidate_block_rows",
        "layer20_q_projection_rows", "layer20_source_normalize_rows",
        "layer20_source_wkv_rows", "layer20_source_pack_window_rows",
        "layer20_source_comp_kv_rows", "layer20_source_comp_key_rows",
        "layer20_source_pages_rows", "layer20_source_ikey_rows",
        "layer20_ring_update_rows", "layer20_table_fill_rows",
        "layer20_dist_calls", "layer20_dist_rounds", "layer20_dist_wire_posted_bytes",
        "layer20_dist_wire_received_bytes", "layer20_dist_validate_wire_rows",
        "layer20_dist_dead_validate_rows", "layer20_dist_dead_validate_d2h_bytes",
        "layers21_39_kv_only_rows", "layers21_39_full_rows", "layers21_39_index_query_rows"
    };
    std::fprintf(f, "\n=== 409600 logical counters (100 x 4096 chunks, endpoint 409600) ===\n");
    std::fprintf(f, "%-38s", "counter");
    for (auto &a : arms) std::fprintf(f, " %24s", a.name.c_str());
    std::fprintf(f, "\n");
    for (auto *k : keys) {
        std::fprintf(f, "%-38s", k);
        for (auto &a : arms) {
            auto it = a.c.find(k);
            std::fprintf(f, " %24llu", (unsigned long long)(it == a.c.end() ? 0 : it->second));
        }
        std::fprintf(f, "\n");
    }
    std::fprintf(f, "\n-- deltas vs strongest qualifying mode (C17_strong) --\n");
    if (arms.size() >= 5) {
        const auto &strong = arms[3];
        const auto &cand = arms[4];
        for (auto *k : keys) {
            uint64_t s = strong.c.count(k) ? strong.c.at(k) : 0;
            uint64_t c = cand.c.count(k) ? cand.c.at(k) : 0;
            if (s != c)
                std::fprintf(f, "%-38s %llu -> %llu (%+lld)\n", k,
                             (unsigned long long)s, (unsigned long long)c,
                             (long long)c - (long long)s);
        }
    }
}

int main() {
    std::FILE *f = std::fopen("results.txt", "w");
    if (!f) { std::perror("results.txt"); return 2; }
    auto emit = [&](const char *fmt, auto... args) {
        std::printf(fmt, args...);
        std::fprintf(f, fmt, args...);
    };
    auto scs = make_scenarios();

    uint64_t pchecks = 0, pfails = 0;
    run_planner_checks<VSpace>(scs, pchecks, pfails);
    run_planner_checks<C17Space>(scs, pchecks, pfails);
    run_planner_checks<D164Space>(scs, pchecks, pfails);
    run_planner_checks<C17D164Space>(scs, pchecks, pfails);
    emit("planner invariants: checks=%llu failures=%llu\n",
         (unsigned long long)pchecks, (unsigned long long)pfails);
    std::string adverse;
    check_adverse(adverse, pfails);
    std::fprintf(f, "%s", adverse.c_str());
    emit("adverse failures=%llu\n", (unsigned long long)pfails);

    uint64_t parity_checks = 0, parity_fails = 0;
    for (auto &sc : scs) {
        if (sc.name == "full_409600") continue;
        Sim orig_v = run_scenario<VSpace>(sc, false);
        Sim cand = run_scenario<D164Space>(sc, true);
        Compare cmp = compare_sims(orig_v, cand);
        ++parity_checks;
        if (!cmp.equal) {
            ++parity_fails;
            emit("FAIL parity V/d164 %-22s %s\n", sc.name.c_str(), cmp.why.c_str());
        } else {
            emit("PASS parity V/d164 %-22s %s | split=%llu fallback_small=%llu\n",
                 sc.name.c_str(), cmp.why.c_str(),
                 (unsigned long long)cand.l20_split_steps,
                 (unsigned long long)cand.l20_fallback_small);
        }
        if (sc.name == "image_fallback" || sc.name == "spec_plan") {
            if (cand.l20_split_steps != 0) {
                ++parity_fails;
                emit("FAIL fallback split active %s split=%llu\n", sc.name.c_str(),
                     (unsigned long long)cand.l20_split_steps);
            }
        }
        if (sc.name == "small_fallback" && cand.l20_fallback_small == 0) {
            ++parity_fails;
            emit("FAIL small fallback gate not observed\n");
        }
        if (sc.malformed_abs >= 0) {
            if (!cand.err.failed || cand.err.layer != 20 || cand.err.ffn != 0 ||
                cand.err.op != 0) {
                ++parity_fails;
                emit("FAIL malformed expected layer20 normalize rejection\n");
            } else {
                emit("  malformed rejection: layer=%d ffn=%d op=%d row=%llu msg=%s\n",
                     cand.err.layer, cand.err.ffn, cand.err.op,
                     (unsigned long long)cand.err.row, cand.err.msg.c_str());
            }
        }
        Sim orig_c = run_scenario<C17Space>(sc, false);
        Sim cand_c = run_scenario<C17D164Space>(sc, true);
        Compare cmpc = compare_sims(orig_c, cand_c);
        ++parity_checks;
        if (!cmpc.equal) {
            ++parity_fails;
            emit("FAIL parity c17/c17d164 %-18s %s\n", sc.name.c_str(), cmpc.why.c_str());
        }
    }

    struct Neg { const char *scenario; Fault fault; const char *why; };
    Neg negs[] = {
        {"endpoint_emit_gap", Fault::DropL20GlobalDead, "drop layer20 global KV for source-only rows"},
        {"endpoint_emit_gap", Fault::DropL20IkeyDead, "drop layer20 index keys for source-only rows"},
        {"endpoint_emit_gap", Fault::DropL20RingSource, "drop layer20 ring update on source-only spans"},
        {"endpoint_emit_gap", Fault::WrongL20Boundary, "use begin(21,E) instead of begin(21,E)-127"},
        {"endpoint_unaligned", Fault::DropL20FfnLive, "drop layer20 FFN on live rows"},
        {"endpoint_emit_gap", Fault::PrewriteRingBeforeAttn, "prewrite ring before live attention"},
        {"endpoint_aligned", Fault::DropL20IndexLive, "drop layer20 index query on live rows"},
    };
    uint64_t neg_checks = 0, neg_detected = 0;
    for (auto &n : negs) {
        Scenario sc;
        for (auto &s : scs) if (s.name == n.scenario) sc = s;
        Sim orig = run_scenario<D164Space>(sc, false);
        Sim bad = run_scenario<D164Space>(sc, true, n.fault);
        Compare cmp = compare_sims(orig, bad);
        ++neg_checks;
        if (!cmp.equal) {
            ++neg_detected;
            emit("NEG detected %-34s | %s | %s\n", n.why, n.scenario, cmp.why.c_str());
        } else {
            emit("NEG MISSED  %-34s | %s (wrong_used=%llu)\n", n.why, n.scenario,
                 (unsigned long long)bad.wrong_used);
        }
    }
    emit("negative controls: %llu/%llu detected\n",
         (unsigned long long)neg_detected, (unsigned long long)neg_checks);

    {
        const Scenario *large = nullptr;
        for (auto &s : scs) if (s.name == "full_409600") large = &s;
        Sim orig = run_scenario<VSpace>(*large, false);
        Sim cand = run_scenario<D164Space>(*large, true);
        Compare cmp = compare_sims(orig, cand);
        ++parity_checks;
        if (!cmp.equal) {
            ++parity_fails;
            emit("FAIL parity V/d164 full_409600 %s\n", cmp.why.c_str());
        } else {
            emit("PASS parity V/d164 full_409600 %s | split_steps=%llu\n",
                 cmp.why.c_str(), (unsigned long long)cand.l20_split_steps);
        }
        Sim orig_c = run_scenario<C17Space>(*large, false);
        Sim cand_c = run_scenario<C17D164Space>(*large, true);
        Compare cmpc = compare_sims(orig_c, cand_c);
        ++parity_checks;
        if (!cmpc.equal) {
            ++parity_fails;
            emit("FAIL parity c17/c17d164 full_409600 %s\n", cmpc.why.c_str());
        } else {
            emit("PASS parity c17/c17d164 full_409600 %s | split_steps=%llu\n",
                 cmpc.why.c_str(), (unsigned long long)cand_c.l20_split_steps);
        }
    }

    std::vector<Arm> arms;
    {
        Arm a; a.name = "V_orig_default"; a.c = count_arm<VSpace>(false, true, false, false);
        arms.push_back(a);
        Arm b; b.name = "V_no_cone"; b.c = count_arm<VSpace>(false, false, false, false);
        arms.push_back(b);
        Arm c; c.name = "V_dist_default"; c.c = count_arm<VSpace>(false, true, true, false);
        arms.push_back(c);
        Arm d; d.name = "C17_strong"; d.c = count_arm<C17Space>(false, true, true, true);
        arms.push_back(d);
        Arm e; e.name = "D164_candidate"; e.c = count_arm<C17D164Space>(true, true, true, true);
        arms.push_back(e);
    }
    print_counters(arms, f);
    emit("\nSUMMARY planner_failures=%llu parity_checks=%llu parity_failures=%llu neg=%llu/%llu\n",
         (unsigned long long)pfails, (unsigned long long)parity_checks,
         (unsigned long long)parity_fails, (unsigned long long)neg_detected,
         (unsigned long long)neg_checks);
    std::fclose(f);
    return (pfails || parity_fails || neg_detected != neg_checks) ? 1 : 0;
}

