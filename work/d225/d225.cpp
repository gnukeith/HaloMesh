#include "caller.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::d225;

static int g_checks = 0, g_fails = 0;
static uint64_t g_digest = 1469598103934665603ULL;
static void dig_bytes(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        g_digest ^= b[i];
        g_digest *= 1099511628211ULL;
    }
}
static void dig_u64(uint64_t v) { dig_bytes(&v, 8); }
static void dig_str(const std::string &s) { dig_bytes(s.data(), s.size()); dig_u64(s.size()); }

#define CHECK(c, ...)                                                                              \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(c)) {                                                                                \
            ++g_fails;                                                                             \
            std::printf("FAIL %d: ", __LINE__);                                                    \
            std::printf(__VA_ARGS__);                                                              \
            std::printf("\n");                                                                     \
        }                                                                                          \
    } while (0)

static const char *mode_name(int m) {
    return m == 0 ? "greedy" : m == 1 ? "1hot" : "sparse";
}
struct Summary {
    unsigned steps = 0, tokens = 0, bonus = 0, corr = 0, eos = 0;
    unsigned rb_slots = 0, rb_rows = 0, ring_rows = 0, comp_rep = 0, pages_rel = 0;
    unsigned callbacks = 0, sink_rej = 0, terms_stop = 0, terms_len = 0, terms_err = 0;
    unsigned gate_rounds = 0, gate_bytes_events = 0, gate_timeouts = 0;
    unsigned inner_rounds = 0, inner_mismatch = 0;
    unsigned plan_min = 0, plan_max = 0, draft_tokens = 0, max_k = 0;
    size_t packet = 0, trim = 0, plan_wire = 0, gate_bytes = 0, inner_bytes = 0;
    uint64_t journal = 0, ring = 0, comp = 0;
    std::array<double, ST_COUNT> ns{};
    double wall = 0;
    unsigned entries_last[3] = {0, 0, 0};
    unsigned offer_last[3] = {0, 0, 0};
    unsigned status_last[3] = {0, 0, 0};
    std::vector<unsigned> plan_counts;
};

static Summary acc_summary;
static unsigned acc_total_steps = 0;

static void add_step(Summary &s, const StepStats &st) {
    ++s.steps;
    s.packet += st.packet[0] * 3u;
    s.trim += st.trim[0] * 3u;
    s.plan_wire += st.plan_wire_bytes;
    s.gate_bytes += st.gate_bytes;
    s.inner_bytes += st.inner_bytes;
    s.journal += st.journal_bytes;
    s.ring += st.ring_bytes;
    s.comp += st.comp_bytes;
    s.rb_slots += st.rollback_slots;
    s.rb_rows += st.rollback_rows;
    s.ring_rows += st.ring_restore_rows;
    s.comp_rep += st.comp_replays;
    s.pages_rel += st.pages_released;
    s.callbacks += st.callbacks;
    s.sink_rej += st.sink_rejects;
    s.terms_stop += st.term_stop;
    s.terms_len += st.term_len;
    s.terms_err += st.term_err;
    s.bonus += st.bonuses;
    s.corr += st.corrections;
    s.eos += st.eos_stops;
    s.gate_rounds += st.gate_rounds;
    s.gate_timeouts += st.gate_timeouts;
    s.inner_rounds += st.inner_rounds;
    s.inner_mismatch += st.inner_mismatch;
    s.max_k = std::max(s.max_k, st.max_k);
    s.plan_min = st.plan_count_min;
    s.plan_max = st.plan_count_max;
    s.plan_counts = st.plan_counts;
    for (int i = 0; i < 3; ++i) {
        s.entries_last[i] = st.entries[i];
        s.offer_last[i] = st.offer0[i];
        s.status_last[i] = st.status[i];
        for (int q = 0; q < ST_COUNT; ++q) s.ns[q] += st.per_ns[i][q];
    }
}

struct Result {
    Summary sum;
    std::vector<std::vector<uint32_t>> streams;
    std::vector<int> terms;
    bool ok = true;
};

static void dig_result(const std::string &name, const Result &r) {
    dig_str(name);
    dig_u64(r.sum.steps);
    dig_u64(r.sum.tokens);
    dig_u64(r.sum.bonus);
    dig_u64(r.sum.corr);
    dig_u64(r.sum.eos);
    dig_u64(r.sum.rb_rows);
    dig_u64(r.sum.callbacks);
    for (auto &s : r.streams) {
        dig_u64(s.size());
        for (uint32_t t : s) dig_u64(t);
    }
    for (int t : r.terms) dig_u64(uint32_t(t));
}

static Result run_positive(const std::string &name, const ScenarioCfg &cfg,
                           const std::vector<StepInput> &steps, bool gate_on,
                           bool check_ragged = false, bool print = true) {
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = gate_on;
    Result res;
    res.streams.assign(cfg.S, {});
    res.terms.assign(cfg.S, 0);
    for (size_t ti = 0; ti < steps.size(); ++ti) {
        StepInput in = steps[ti];
        in.propose_step = ti + 1;
        in.plan_step = ti + 2;
        StepStats st{};
        double wall = 0;
        rp.step(in, st, &wall);
        res.sum.wall += wall;
        add_step(res.sum, st);
        // status / rank agreement
        CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
              "%s step %zu status %u/%u/%u", name.c_str(), ti, st.status[0], st.status[1],
              st.status[2]);
        CHECK(st.emitted[0] == st.emitted[1] && st.emitted[1] == st.emitted[2],
              "%s step %zu emitted ranks differ", name.c_str(), ti);
        CHECK(st.events[0] == st.events[1] && st.events[1] == st.events[2],
              "%s step %zu events ranks differ", name.c_str(), ti);
        CHECK(st.terms[0] == st.terms[1] && st.terms[1] == st.terms[2],
              "%s step %zu terms ranks differ", name.c_str(), ti);
        CHECK(st.inner_mismatch == 0, "%s step %zu inner payload mismatch %u", name.c_str(), ti,
              st.inner_mismatch);
        for (unsigned si = 0; si < cfg.S; ++si) {
            uint64_t h0 = rp.state_hash(rp.eng[0].slots[si]);
            uint64_t h1 = rp.state_hash(rp.eng[1].slots[si]);
            uint64_t h2 = rp.state_hash(rp.eng[2].slots[si]);
            CHECK(h0 == h1 && h1 == h2, "%s step %zu slot %u state rank diverge", name.c_str(), ti,
                  si);
        }
        if (st.emitted[0].size() != cfg.S) {
            CHECK(false, "%s step %zu emitted slots %zu", name.c_str(), ti, st.emitted[0].size());
            res.ok = false;
            break;
        }
        for (unsigned si = 0; si < cfg.S; ++si) {
            for (uint32_t t : st.emitted[0][si]) res.streams[si].push_back(t);
            res.sum.tokens += st.emitted[0][si].size();
        }
        // per-step rollback/commit state equals regenerated committed prefix
        for (unsigned si = 0; si < cfg.S; ++si) {
            SlotState oracle;
            rp.sequential_oracle(int(si), uint32_t(res.streams[si].size()), oracle);
            uint64_t oh = rp.state_hash(oracle);
            uint64_t rh = rp.state_hash(rp.eng[0].slots[si]);
            CHECK(oh == rh, "%s step %zu slot %u rollback/commit state mismatch", name.c_str(),
                  ti, si);
        }
        if (check_ragged && cfg.S >= 2) {
            std::set<unsigned> distinct(st.plan_counts.begin(), st.plan_counts.end());
            CHECK(distinct.size() >= 2, "%s step %zu not ragged (%zu counts, min=%u max=%u)",
                  name.c_str(), ti, distinct.size(), st.plan_count_min, st.plan_count_max);
        }
        for (unsigned si = 0; si < cfg.S; ++si) {
            if (st.terms[0].size() > si) res.terms[si] = st.terms[0][si];
        }
    }
    // final sequential oracle equality (stream + full state hash)
    for (unsigned si = 0; si < cfg.S; ++si) {
        SlotState oracle;
        rp.sequential_oracle(int(si), uint32_t(res.streams[si].size()), oracle);
        CHECK(rp.state_hash(oracle) == rp.state_hash(rp.eng[0].slots[si]),
              "%s slot %u final state != sequential", name.c_str(), si);
        CHECK(oracle.tr.count == rp.eng[0].slots[si].tr.count &&
                  oracle.tr.next_index == rp.eng[0].slots[si].tr.next_index,
              "%s slot %u callback count mismatch", name.c_str(), si);
    }
    // fold into global accumulator
    for (int q = 0; q < ST_COUNT; ++q) acc_summary.ns[q] += res.sum.ns[q];
    acc_summary.steps += res.sum.steps;
    acc_summary.tokens += res.sum.tokens;
    acc_summary.packet += res.sum.packet;
    acc_summary.trim += res.sum.trim;
    acc_summary.plan_wire += res.sum.plan_wire;
    acc_summary.gate_bytes += res.sum.gate_bytes;
    acc_summary.inner_bytes += res.sum.inner_bytes;
    acc_summary.journal += res.sum.journal;
    acc_summary.ring += res.sum.ring;
    acc_summary.comp += res.sum.comp;
    acc_summary.rb_rows += res.sum.rb_rows;
    acc_summary.callbacks += res.sum.callbacks;
    acc_summary.bonus += res.sum.bonus;
    acc_summary.corr += res.sum.corr;
    acc_summary.eos += res.sum.eos;
    acc_summary.gate_rounds += res.sum.gate_rounds;
    acc_summary.inner_rounds += res.sum.inner_rounds;
    acc_summary.wall += res.sum.wall;
    acc_total_steps += res.sum.steps;
    dig_result(name, res);
    if (print) {
        std::printf(
            "%-34s S=%u K=%u %-6s st=%2u ent=%u/%u/%u plan=%u..%u tok=%3u bon=%2u cor=%2u eos=%2u "
            "rb=%2u/%2u cb=%3u pkt=%7zu trim=%6zu gate=%3u/%5zu inn=%2u/%5zu wall=%7.0fus\n",
            name.c_str(), cfg.S, cfg.K, mode_name(cfg.mode), res.sum.steps,
            res.sum.entries_last[0], res.sum.entries_last[1], res.sum.entries_last[2],
            res.sum.plan_min, res.sum.plan_max, res.sum.tokens, res.sum.bonus, res.sum.corr,
            res.sum.eos, res.sum.rb_slots, res.sum.rb_rows, res.sum.callbacks, res.sum.packet,
            res.sum.trim, res.sum.gate_rounds, res.sum.gate_bytes, res.sum.inner_rounds,
            res.sum.inner_bytes, res.sum.wall * 1e-3);
    }
    return res;
}

static ScenarioCfg base_cfg(unsigned S, unsigned K, int mode) {
    ScenarioCfg c;
    c.S = S;
    c.K = K;
    c.mode = mode;
    c.temp = 0.7f;
    c.top_p = 0.95f;
    c.top_k = 0;
    c.suffix_limit = 128;
    c.suffix_min = 4;
    c.dspine2_k = K;
    c.multi_k = K;
    c.max_active = 8;
    c.min_cum_prob = 0.30f;
    c.ema.assign(S, 3.f);
    c.max_tokens.assign(S, 8192u);
    c.start_pos.resize(S);
    c.seeds.resize(S);
    for (unsigned i = 0; i < S; ++i) {
        c.start_pos[i] = 384u + uint32_t(i) * 7u + (i % 3u);
        c.seeds[i] = 0x1234ULL + uint64_t(i) * 977u;
    }
    return c;
}

static StepInput mk_step(unsigned S, int miss, int eos_m = -1) {
    StepInput in;
    in.miss_rel.assign(S, miss);
    in.eos_m = eos_m;
    return in;
}

// ---------------- original agreement-wide fixture ----------------
static void orig_wide(const std::array<int, 3> &modes, bool gate_on, bool print) {
    ScenarioCfg c;
    c.S = 2;
    c.K = 2;
    c.mode = 0;
    c.suffix_limit = 128;
    c.suffix_min = 4;
    c.dspine2_k = 8;
    c.multi_k = 2;
    c.max_active = 3;
    c.min_cum_prob = 0.30f;
    c.ema = {3.f, 3.f};
    c.max_tokens = {8192u, 8192u};
    c.start_pos = {409600u, 409600u};
    c.full_history = true;
    c.rounding = modes;
    c.seeds = {0, 0}; // overwritten below to agreement-like distinct seeds? agreement default 0
    c.seeds = {0, 0};
    Replay rp;
    rp.init(c);
    rp.gate.enabled = false;
    rp.gate.timeout_ms = 25.0;
    const char *history = "222231122321212";
    for (size_t t = 0; t < std::strlen(history); ++t) {
        int req = history[t] - '0';
        StepInput in;
        in.miss_rel.assign(2, -1);
        for (int si = 0; si < 2; ++si)
            if (req < 3) in.miss_rel[si] = req - 1;
        in.propose_step = t + 1;
        in.plan_step = t + 2;
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
              "orig-wide history t=%zu status %u/%u/%u", t, st.status[0], st.status[1],
              st.status[2]);
        CHECK(st.emitted[0].size() == 2 && st.emitted[0][0].size() == size_t(req) &&
                  st.emitted[0][1].size() == size_t(req),
              "orig-wide history t=%zu req=%d emitted=%zu/%zu", t, req,
              st.emitted[0].size() ? st.emitted[0][0].size() : 0,
              st.emitted[0].size() > 1 ? st.emitted[0][1].size() : 0);
    }
    rp.gate.enabled = gate_on;
    StepInput probe;
    probe.probe_only = true;
    probe.propose_step = 16;
    probe.plan_step = 17;
    probe.miss_rel.assign(2, -1);
    StepStats st{};
    double w = 0;
    rp.step(probe, st, &w);
    Summary s;
    s.entries_last[0] = st.entries[0];
    s.entries_last[1] = st.entries[1];
    s.entries_last[2] = st.entries[2];
    s.offer_last[0] = st.offer0[0];
    s.offer_last[1] = st.offer0[1];
    s.offer_last[2] = st.offer0[2];
    s.status_last[0] = st.status[0];
    s.status_last[1] = st.status[1];
    s.status_last[2] = st.status[2];
    if (print) {
        std::printf(
            "orig-wide %s gate=%d offers=%u/%u/%u ent=%u/%u/%u status=%u/%u/%u gate_rounds=%u "
            "gate_bytes=%zu wall=%.0fus\n",
            std::string(std::string(modes[0] == FE_UPWARD ? "U" : "N") +
                        (modes[1] == FE_UPWARD ? "U" : "N") +
                        (modes[2] == FE_UPWARD ? "U" : "N")).c_str(),
            int(gate_on), st.offer0[0], st.offer0[1], st.offer0[2], st.entries[0], st.entries[1],
            st.entries[2], st.status[0], st.status[1], st.status[2], st.gate_rounds,
            st.gate_bytes, w * 1e-3);
    }
    // fold deterministic digest of probe result
    dig_str("orig-wide");
    for (int i = 0; i < 3; ++i) {
        dig_u64(modes[i]);
        dig_u64(gate_on);
        dig_u64(st.offer0[i]);
        dig_u64(st.entries[i]);
        dig_u64(st.status[i]);
    }
    if (!gate_on) {
        // preserved original failing case: offers 2/2/1, entries 1/1/0, status 0/0/9 for UUN
        if (modes == std::array<int, 3>{FE_UPWARD, FE_UPWARD, FE_TONEAREST}) {
            CHECK(st.offer0[0] == 2 && st.offer0[1] == 2 && st.offer0[2] == 1,
                  "orig-wide UUN offers %u/%u/%u", st.offer0[0], st.offer0[1], st.offer0[2]);
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 0,
                  "orig-wide UUN entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
            CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 9,
                  "orig-wide UUN status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
        }
    } else {
        CHECK(st.status[0] == st.status[1] && st.status[1] == st.status[2],
              "orig-wide gate statuses unequal %u/%u/%u", st.status[0], st.status[1], st.status[2]);
        if (st.status[0] == 0)
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 1,
                  "orig-wide gate success entries %u/%u/%u", st.entries[0], st.entries[1],
                  st.entries[2]);
        else
            CHECK(st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0,
                  "orig-wide gate reject entries %u/%u/%u", st.entries[0], st.entries[1],
                  st.entries[2]);
        if (modes == std::array<int, 3>{FE_TONEAREST, FE_UPWARD, FE_UPWARD}) {
            CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
                  "orig-wide gate NUU status %u/%u/%u", st.status[0], st.status[1],
                  st.status[2]);
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 1,
                  "orig-wide gate NUU entries %u/%u/%u", st.entries[0], st.entries[1],
                  st.entries[2]);
        }
        if (modes == std::array<int, 3>{FE_UPWARD, FE_UPWARD, FE_TONEAREST}) {
            CHECK(st.status[0] == 9 && st.status[1] == 9 && st.status[2] == 9,
                  "orig-wide gate UUN status %u/%u/%u", st.status[0], st.status[1],
                  st.status[2]);
            CHECK(st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0,
                  "orig-wide gate UUN entries %u/%u/%u", st.entries[0], st.entries[1],
                  st.entries[2]);
        }
    }
}

// ---------------- merge parity + host cost ----------------
static uint64_t xs(uint64_t &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}
static void merge_parity() {
    struct Shape { uint32_t rows, k, out; };
    Shape shapes[] = {{2, 1024, 1024}, {8, 1024, 1024}, {64, 1024, 1024}, {8, 40, 40},
                      {8, 1024, 65}, {8, 1024, 500}, {0, 1024, 1024}};
    uint64_t digest_src = 0x6d65726765ULL;
    size_t comparisons = 0, mism = 0;
    for (auto sh : shapes) {
        size_t stride = size_t(sh.rows) * sh.k;
        std::vector<uint32_t> rids(3 * stride, UINT32_MAX);
        std::vector<float> rvals(3 * stride, -INFINITY);
        for (uint32_t r = 0; r < sh.rows; ++r) {
            uint32_t kind = r % 7;
            for (uint32_t rank = 0; rank < 3; ++rank) {
                for (uint32_t i = 0; i < sh.k; ++i) {
                    size_t o = size_t(rank) * stride + size_t(r) * sh.k + i;
                    uint32_t id = uint32_t((xs(digest_src) % 120000u));
                    double fv = double(int(xs(digest_src) % 20001u) - 10000) * 0.001;
                    if (kind == 1 && (i % 97 == 0)) id = UINT32_MAX;
                    if (kind == 2 && (i % 89 == 0)) fv = (i % 178) ? NAN : INFINITY;
                    if (kind == 3 && (i % 71 == 0)) fv = -INFINITY;
                    if (kind == 4 && (i % 11 < 3)) fv = (i & 1) ? -0.0 : 0.0;
                    if (kind == 5 && i == sh.k / 2) id = 0x80000001u;
                    if (kind == 6 && (i % 13 == 0)) fv = 1e-40;
                    rids[o] = id;
                    rvals[o] = float(fv);
                }
            }
        }
        std::vector<uint32_t> ci(size_t(sh.rows) * sh.out), bi(size_t(sh.rows) * sh.out);
        std::vector<float> cv(size_t(sh.rows) * sh.out), bv(size_t(sh.rows) * sh.out);
        dspine2_merge_topk(rids.data(), rvals.data(), sh.rows, sh.k, sh.out, ci.data(), cv.data(),
                           false);
        dspine2_merge_topk_base(rids.data(), rvals.data(), sh.rows, sh.k, sh.out, bi.data(),
                                bv.data(), false);
        for (size_t i = 0; i < ci.size(); ++i) {
            uint32_t cb, bb;
            std::memcpy(&cb, &cv[i], 4);
            std::memcpy(&bb, &bv[i], 4);
            ++comparisons;
            if (ci[i] != bi[i] || cb != bb) ++mism;
        }
    }
    CHECK(mism == 0, "merge parity mismatches %zu/%zu", mism, comparisons);
    // measured host cost, same rows=64 k=1024 unordered shape
    const uint32_t rows = 64, k = 1024;
    const size_t stride = size_t(rows) * k;
    std::vector<uint32_t> rids(3 * stride), oids(stride), bids(stride);
    std::vector<float> rvals(3 * stride), ovals(stride), bvals(stride);
    uint64_t s = 0x1234567;
    for (size_t i = 0; i < 3 * stride; ++i) {
        rids[i] = uint32_t(xs(s) % 120000u);
        rvals[i] = float(int(xs(s) % 20001u) - 10000) * 0.001f;
    }
    std::vector<double> tc, tb;
    for (int rep = 0; rep < 61; ++rep) {
        double t0 = now_ns();
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, oids.data(), ovals.data(), false);
        double t1 = now_ns();
        dspine2_merge_topk_base(rids.data(), rvals.data(), rows, k, k, bids.data(), bvals.data(),
                                false);
        double t2 = now_ns();
        tc.push_back(t1 - t0);
        tb.push_back(t2 - t1);
    }
    std::sort(tc.begin(), tc.end());
    std::sort(tb.begin(), tb.end());
    double mc = tc[tc.size() / 2], mb = tb[tb.size() / 2];
    uint32_t cb, bb;
    std::memcpy(&cb, &ovals[0], 4);
    std::memcpy(&bb, &bvals[0], 4);
    CHECK(oids[0] == bids[0] && cb == bb, "merge hot shape differs");
    std::printf("merge parity: shapes=%zu cells=%zu mismatches=%zu host_median rows=64 k=1024 "
                "y20=%.1fus base=%.1fus ratio=%.2fx\n",
                sizeof(shapes) / sizeof(shapes[0]), comparisons, mism, mc * 1e-3, mb * 1e-3,
                mb / mc);
    dig_u64(comparisons);
    dig_u64(mism);
}

// ---------------- fabricated original 1/2/8 x K=2/3 x modes matrix ----------------
static void matrix() {
    for (unsigned S : {1u, 2u, 8u}) {
        for (unsigned K : {2u, 3u}) {
            for (int mode = 0; mode < 3; ++mode) {
                ScenarioCfg c = base_cfg(S, K, mode);
                std::vector<StepInput> steps;
                for (unsigned p = 0; p < K; ++p) {
                    steps.push_back(mk_step(S, -1));
                    steps.push_back(mk_step(S, int(p)));
                }
                steps.push_back(mk_step(S, -1));
                std::string nm = "am/S" + std::to_string(S) + "/K" + std::to_string(K) + "/" + mode_name(mode);
                Result cand = run_positive(nm, c, steps, true, false, true);
                // expected accept/miss sizes (sharp all slots rows=K+1)
                CHECK(cand.sum.bonus == S * (K + 1) && cand.sum.corr == S * K,
                      "%s bonus/corr %u/%u", nm.c_str(), cand.sum.bonus, cand.sum.corr);
                CHECK(cand.sum.packet > 0 && cand.sum.plan_wire > 0 && cand.sum.gate_rounds > 0,
                      "%s stage bytes missing", nm.c_str());
                // stock full-packet control
                Result stock = run_positive(nm + "/stock", c, steps, false, false, true);
                CHECK(stock.streams == cand.streams, "%s stock streams differ", nm.c_str());
                CHECK(stock.sum.gate_rounds == 0 && stock.sum.packet == cand.sum.packet &&
                          stock.sum.plan_wire == cand.sum.plan_wire,
                      "%s stock packet/plan differ", nm.c_str());
                (void)stock;
            }
        }
    }
}

static void ragged_and_clip() {
    for (unsigned S : {2u, 8u}) {
        for (unsigned K : {2u, 3u}) {
            for (int mode = 0; mode < 3; ++mode) {
                ScenarioCfg c = base_cfg(S, K, mode);
                float pat[3] = {3.0f, 1.6f, 2.0f};
                for (unsigned i = 0; i < S; ++i) c.ema[i] = pat[i % 3];
                std::vector<StepInput> steps;
                steps.push_back(mk_step(S, -1));
                StepInput miss;
                miss.miss_rel.assign(S, -1);
                for (unsigned b = 0; b < S; ++b) {
                    unsigned cap = b % 3 == 0 ? K : b % 3 == 1 ? 1u : std::min(K, 2u);
                    miss.miss_rel[b] = int((b % cap)) % int(cap);
                }
                steps.push_back(miss);
                steps.push_back(mk_step(S, -1));
                std::string nm = "rag/S" + std::to_string(S) + "/K" + std::to_string(K) + "/" +
                                 mode_name(mode);
                Result r = run_positive(nm, c, steps, true, true, true);
                CHECK(r.sum.plan_counts.size() == S, "%s plan_counts size", nm.c_str());
            }
        }
    }
    for (unsigned S : {1u, 2u, 8u}) {
        for (unsigned K : {2u, 3u}) {
            for (int mode = 0; mode < 3; ++mode) {
                ScenarioCfg c = base_cfg(S, K, mode);
                for (unsigned i = 0; i < S; ++i) c.max_tokens[i] = K + 2u;
                std::vector<StepInput> steps = {mk_step(S, -1), mk_step(S, -1)};
                std::string nm = "clip/S" + std::to_string(S) + "/K" + std::to_string(K) + "/" +
                                 mode_name(mode);
                Result r = run_positive(nm, c, steps, true, false, true);
                CHECK(r.sum.terms_len == S, "%s length terms %u", nm.c_str(), r.sum.terms_len);
                CHECK(r.sum.tokens == S * (K + 2u), "%s tokens %u", nm.c_str(), r.sum.tokens);
                CHECK(!r.sum.plan_counts.empty() &&
                          (r.sum.plan_counts[0] == 1 || S == 0),
                      "%s last plan count %u", nm.c_str(),
                      r.sum.plan_counts.empty() ? 0 : r.sum.plan_counts[0]);
            }
        }
    }
}

static void eos_matrix() {
    for (unsigned S : {1u, 2u, 8u}) {
        for (unsigned K : {2u, 3u}) {
            for (int mode = 0; mode < 3; ++mode) {
                for (unsigned p = 0; p <= K; ++p) {
                    ScenarioCfg c = base_cfg(S, K, mode);
                    c.eos_m = int(p);
                    std::vector<StepInput> steps = {mk_step(S, -1, int(p))};
                    std::string nm = "eos/S" + std::to_string(S) + "/K" + std::to_string(K) + "/" +
                                     mode_name(mode) + "/p" + std::to_string(p);
                    Result r = run_positive(nm, c, steps, true, false, true);
                    CHECK(r.sum.terms_stop == S, "%s stop terms %u", nm.c_str(), r.sum.terms_stop);
                    CHECK(r.sum.tokens == S * (p + 1u), "%s tokens %u", nm.c_str(), r.sum.tokens);
                    CHECK(r.sum.eos == S, "%s eos count %u", nm.c_str(), r.sum.eos);
                    for (auto &st : r.streams)
                        CHECK(!st.empty() && st.back() == c.eos_id, "%s last not eos", nm.c_str());
                }
            }
        }
    }
}

static void orig_all_rounds() {
    for (int bits = 0; bits < 8; ++bits) {
        std::array<int, 3> m{bits & 1 ? FE_UPWARD : FE_TONEAREST,
                             bits & 2 ? FE_UPWARD : FE_TONEAREST,
                             bits & 4 ? FE_UPWARD : FE_TONEAREST};
        orig_wide(m, false, true);
        orig_wide(m, true, true);
    }
}

static void out_of_order() {
    for (bool gate_on : {false, true}) {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = 0; // direct batch carries request order
        Replay rp;
        rp.init(c);
        rp.gate.enabled = gate_on;
        StepInput in = mk_step(2, -1);
        in.swap_rank2 = true;
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        if (!gate_on) {
            // stock catches payload order inside the batch (after entering all 3)
            CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
                  "order stock status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 1,
                  "order stock entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
            unsigned tot = 0;
            for (unsigned si = 0; si < 2; ++si)
                tot += unsigned(st.emitted[0][si].size());
            CHECK(tot < 6, "order stock emitted %u (expected misses from swapped drafts)", tot);
        } else {
            CHECK(st.status[0] == 9 && st.status[1] == 9 && st.status[2] == 9,
                  "order gate status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
            CHECK(st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0,
                  "order gate entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
            CHECK(st.inner_rounds == 0 && st.gate_rounds == 1,
                  "order gate inner=%u gate=%u", st.inner_rounds, st.gate_rounds);
        }
        unsigned emit_tot = 0;
        for (auto &v : st.emitted[0]) emit_tot += unsigned(v.size());
        std::printf(
            "out-of-order S=2 K=2 greedy suffix=0 gate=%d ent=%u/%u/%u status=%u/%u/%u "
            "inner_rounds=%u inner_mismatch=%u emitted=%u gate_bytes=%zu wall=%.0fus\n",
            int(gate_on), st.entries[0], st.entries[1], st.entries[2], st.status[0], st.status[1],
            st.status[2], st.inner_rounds, st.inner_mismatch, emit_tot, st.gate_bytes, w * 1e-3);
        dig_str("order");
        dig_u64(gate_on);
        for (int i = 0; i < 3; ++i) {
            dig_u64(st.entries[i]);
            dig_u64(st.status[i]);
        }
        dig_u64(st.inner_mismatch);
    }
}

static void missing_rank() {
    ScenarioCfg c = base_cfg(2, 2, 0);
    Replay rp;
    rp.init(c);
    rp.gate.enabled = true;
    StepInput in = mk_step(2, -1);
    in.missing_rank = true;
    in.missing_id = 2;
    StepStats st{};
    double w = 0;
    rp.step(in, st, &w);
    CHECK(st.status[0] == 9 && st.status[1] == 9 && st.status[2] == 99,
          "missing status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
    CHECK(st.entries[0] == 0 && st.entries[1] == 0, "missing entries %u/%u", st.entries[0],
          st.entries[1]);
    CHECK(st.gate_timeouts >= 1 && w < 300e6, "missing timeout=%u wall=%.0fus", st.gate_timeouts,
          w * 1e-3);
    std::printf("missing-rank rank2 absent: status=%u/%u/%u entries=%u/%u/%u timeouts=%u "
                "gate_bytes=%zu wall=%.0fus\n",
                st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                st.entries[2], st.gate_timeouts, st.gate_bytes, w * 1e-3);
    dig_str("missing");
    dig_u64(st.status[0]);
    dig_u64(st.status[1]);
    dig_u64(st.status[2]);
    dig_u64(st.gate_timeouts);
}

static void callback_controls() {
    // sink close at token index 1 on slot 0 (engine OK, H apply_track err-sink)
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        StepInput in = mk_step(2, -1);
        in.sink_close = true;
        in.sink_slot = 0;
        in.sink_at = 1;
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
              "sink status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
        CHECK(st.terms[0][0] == 3 && st.terms[0][1] == 0, "sink terms %d/%d", st.terms[0][0],
              st.terms[0][1]);
        CHECK(st.emitted[0][0].size() == 3 && st.events[0].size() == 6,
              "sink events %zu emitted %zu", st.events[0].size(),
              st.emitted[0][0].size());
        CHECK(st.sink_rejects == 1, "sink reject count %u", st.sink_rejects);
        CHECK(st.events[0] == st.events[1] && st.events[1] == st.events[2],
              "sink events rank diverge");
        std::printf("sink-close slot0 idx1: status=%u/%u/%u terms=%d/%d events=%zu sink_rej=%u "
                    "stream=%zu tokens\n",
                    st.status[0], st.status[1], st.status[2], st.terms[0][0], st.terms[0][1],
                    st.events[0].size(), st.sink_rejects, st.emitted[0][0].size());
        dig_str("sink");
        dig_u64(st.terms[0][0]);
        dig_u64(st.events[0].size());
    }
    // callback index fault -> kernel status protocol, rank-local state still equal
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        StepInput in = mk_step(2, -1);
        in.cb_bad = true;
        in.cb_slot = 0;
        in.cb_at = 0;
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        CHECK(st.status[0] == 9 && st.status[1] == 9 && st.status[2] == 9,
              "cb-bad status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
        for (unsigned si = 0; si < 2; ++si)
            CHECK(rp.state_hash(rp.eng[0].slots[si]) == rp.state_hash(rp.eng[1].slots[si]) &&
                      rp.state_hash(rp.eng[1].slots[si]) == rp.state_hash(rp.eng[2].slots[si]),
                  "cb-bad rank state diverge");
        std::printf("callback-bad slot0 idx0: status=%u/%u/%u terms=%d/%d/%d/%d events=%zu\n",
                    st.status[0], st.status[1], st.status[2], st.terms[0][0], st.terms[0][1],
                    st.terms[1][0], st.terms[1][1], st.events[0].size());
        dig_str("cbbad");
        dig_u64(st.status[0]);
        dig_u64(st.events[0].size());
    }
}

static void selector_and_plan_controls() {
    SampleParams sp{};
    sp.temperature = 0.f;
    sp.top_p = 1.f;
    sp.eos_token_id = 1;
    CHECK(spec_verify_mode(sp, false, 0, 3) == SpecVerifyMode::Greedy, "mode greedy");
    sp.temperature = 0.7f;
    CHECK(spec_verify_mode(sp, true, 0, 3) == SpecVerifyMode::OneHot, "mode onehot");
    CHECK(spec_verify_mode(sp, false, 0, 3, 0, 2) == SpecVerifyMode::Lossless, "mode sparse");
    CHECK(spec_verify_mode(sp, false, 2 * kVocab, 3) == SpecVerifyMode::Lossless, "mode dense");
    CHECK(spec_verify_mode(sp, false, 0, 3) == SpecVerifyMode::Missing, "mode missing");
    uint32_t drafts[2] = {10, 11};
    auto vp = spec_verify_plan(2, drafts, 100, 0, 0);
    CHECK(vp.rows == 3 && vp.drafts == 2, "verify plan full %u/%u", vp.rows, vp.drafts);
    vp = spec_verify_plan(2, drafts, 100, 0, 2);
    CHECK(vp.rows == 2 && vp.drafts == 1, "verify plan clip %u/%u", vp.rows, vp.drafts);
    vp = spec_verify_plan(2, drafts, HM_CONTEXT_MAX - 1, 0, 0);
    CHECK(vp.rows == 1 && vp.drafts == 0, "verify plan ctx %u/%u", vp.rows, vp.drafts);
    uint32_t tgt[4] = {10, 11, 12, 13};
    CHECK(greedy_commit_count(tgt, drafts, 3, 5, 1) == 3, "greedy all accept");
    tgt[0] = 9;
    CHECK(greedy_commit_count(tgt, drafts, 3, 5, 1) == 1, "greedy miss0");
    tgt[0] = 10; tgt[1] = 9;
    CHECK(greedy_commit_count(tgt, drafts, 3, 5, 1) == 2, "greedy miss1");
    tgt[1] = 11; tgt[2] = 1;
    CHECK(greedy_commit_count(tgt, drafts, 4, 5, 1) == 3, "greedy eos");
    CHECK(spec_valid_rows(3, 0) == 1 && spec_valid_rows(3, 2) == 2 && spec_valid_rows(3, 5) == 3,
          "valid_rows clamp");
    // verify_one_hot
    std::vector<uint32_t> out;
    uint32_t pd2[2] = {5, 6};
    std::vector<uint32_t> seqs = {5, 6, 7};
    auto st = verify_one_hot({pd2, 2}, 4, 1, out, [&](unsigned i, uint32_t *t) {
        *t = seqs[i];
        return HM_ENGINE_OK;
    });
    CHECK(st == HM_ENGINE_OK && out.size() == 3 && out[0] == 5 && out[1] == 6 && out[2] == 7,
          "verify_one_hot bonus");
    out.clear();
    seqs = {5, 1, 7};
    st = verify_one_hot({pd2, 2}, 4, 1, out, [&](unsigned i, uint32_t *t) {
        *t = seqs[i];
        return HM_ENGINE_OK;
    });
    CHECK(st == HM_ENGINE_OK && out.size() == 2 && out[1] == 1, "verify_one_hot eos");
    // plan words roundtrip + invalid parse
    StepPlan p{};
    p.step_id = 2;
    p.spec_verify = 1;
    SlotMeta sm{};
    sm.seq_id = 1;
    sm.pos = 5;
    sm.token_count = 2;
    sm.sp = sp;
    sm.sp.flags = 1;
    sm.flags = 1;
    p.slots.push_back(sm);
    p.rows.push_back({1, 5, 600, 0, 0, UINT32_MAX, 3u});
    p.rows.push_back({1, 6, 601, 0, 0, UINT32_MAX, 3u});
    p.spec_drafts[0] = 601;
    p.spec_drafts[1] = 0;
    std::vector<uint32_t> words;
    CHECK(plan_build_words(p, words) == HM_ENGINE_OK, "plan build");
    StepPlan q{};
    plan_parse_words(words, q);
    CHECK(q.step_id == 2 && q.slots.size() == 1 && q.rows.size() == 2 &&
              q.spec_drafts[0] == 601 && q.slots[0].sp.top_p == 1.f,
          "plan parse roundtrip");
    auto bad = words;
    bad[1] = uint32_t(bad.size() + 1);
    StepPlan q2{};
    plan_parse_words(bad, q2);
    CHECK(q2.rows.empty() && q2.slots.empty(), "plan parse rejects total");
    bad = words;
    bad[0] ^= 1u;
    plan_parse_words(bad, q2);
    CHECK(q2.rows.empty(), "plan parse rejects magic");
    std::printf("mode-selector: Greedy/OneHot/Lossless(sparse,dense)/Missing, plan roundtrip+bad "
                "reject OK\n");
    dig_str("selectors");

    // direct gate unit: mismatch words / status code / terminal / missing timeout
    {
        Gate g;
        g.enabled = true;
        std::array<GateResult, 3> res{};
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            std::vector<uint32_t> w = {1, 2, 3};
            if (r == 2) w[2] = 4;
            res[r] = g.decide(uint32_t(r), false, 0, std::move(w));
        });
        CHECK(!res[0].pass && res[0].status == 9 && res[1].status == 9 && res[2].status == 9,
              "gate words mismatch");
        g.reset_step();
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            res[r] = g.decide(uint32_t(r), false, r == 2 ? 7 : 0, {1, 2});
        });
        CHECK(!res[0].pass && res[0].status == 7, "gate code precedence %u", res[0].status);
        g.reset_step();
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            res[r] = g.decide(uint32_t(r), r == 1, 0, {1, 2});
        });
        CHECK(!res[0].pass && res[0].status == 9, "gate terminal mismatch");
        g.reset_step();
        g.rounds = 0;
        g.timeouts = 0;
        g.timeout_ms = 5.0;
        double t0 = now_ns();
        std::array<GateResult, 2> rr{};
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            if (r < 2) rr[r] = g.decide(uint32_t(r), false, 0, {9});
        });
        double dt = now_ns() - t0;
        CHECK(!rr[0].pass && rr[0].timeout && dt < 200e6 && g.timeouts >= 1,
              "gate timeout pass=%d to=%d dt=%.0fus", int(rr[0].pass), int(rr[0].timeout),
              dt * 1e-3);
        std::printf("gate-unit: words mismatch=9/9/9 code=7 term-mismatch timeout=%.0fus OK\n",
                    dt * 1e-3);
    }
}

int main() {
    std::printf("d225 integrated decode caller replay {g++/clang, CPU host mock only}\n");
    std::printf("V=y20 candidate merge+selectors ; base=v8 unordered ; H callback/task track\n");

    selector_and_plan_controls();
    merge_parity();
    orig_all_rounds();
    out_of_order();
    missing_rank();
    callback_controls();
    matrix();
    ragged_and_clip();
    eos_matrix();

    double wall_total = acc_summary.wall;
    unsigned nst = std::max(1u, acc_total_steps);
    std::printf("\n== stage thread-time over %u positive steps (avg per rank per step; wall=\n"
                "   whole-step wall; overlaps across 3 ranks are not additive) ==\n",
                acc_total_steps);
    double stage_sum = 0;
    for (int s = 0; s < ST_COUNT; ++s) {
        std::printf("  %-12s total3=%9.1fus per_step_rank=%7.2fus\n", kStageName[s],
                    acc_summary.ns[s] * 1e-3, acc_summary.ns[s] * 1e-3 / (3.0 * nst));
        stage_sum += acc_summary.ns[s];
    }
    std::printf("  %-12s total3=%9.1fus per_step_rank=%7.2fus\n", "sum_stages",
                stage_sum * 1e-3, stage_sum * 1e-3 / (3.0 * nst));
    std::printf("  %-12s total=%9.1fus per_step=%7.2fus (main wall incl. 3-thread sync)\n", "wall",
                wall_total * 1e-3, wall_total * 1e-3 / nst);
    std::printf("bytes: full_packet=%zu trim_hyp=%zu plan_wire=%zu gate_desc=%zu inner=%zu "
                "journal=%llu ring_rb=%llu comp=%llu\n",
                acc_summary.packet, acc_summary.trim, acc_summary.plan_wire,
                acc_summary.gate_bytes, acc_summary.inner_bytes,
                (unsigned long long)acc_summary.journal, (unsigned long long)acc_summary.ring,
                (unsigned long long)acc_summary.comp);
    std::printf("semantic: tokens=%u bonus=%u corr=%u eos=%u rb_rows=%u callbacks=%u\n",
                acc_summary.tokens, acc_summary.bonus, acc_summary.corr, acc_summary.eos,
                acc_summary.rb_rows, acc_summary.callbacks);
    std::printf("unknown/unmeasured: device target GEMM+attn+MoE+head kernels, target logit "
                "readback/exchange, RDMA wire latency, block/BF16 layout, comp_state float "
                "arithmetic, NVMe/Engram IO, HIP launch/sync, tokenizer+client receipt, "
                "cancel/resume races, sampled law variance, long ctx>window prefix\n");
    std::printf("digest=%016llx checks=%d failures=%d\n", (unsigned long long)g_digest, g_checks,
                g_fails);
    return g_fails ? 1 : 0;
}
