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
        dspine2_merge_topk_v8(rids.data(), rvals.data(), sh.rows, sh.k, sh.out, bi.data(),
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
        dspine2_merge_topk_v8(rids.data(), rvals.data(), rows, k, k, bids.data(), bvals.data(),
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

// ---------------- D268 additions: Y21 selector controls, source verify, workloads ----------------
static bool same_live_page(const SlotState &a, const SlotState &b, uint32_t lg, uint32_t processed) {
    auto ia = a.page_rec.find(lg);
    auto ib = b.page_rec.find(lg);
    if (ia == a.page_rec.end() && ib == b.page_rec.end()) return true;
    std::array<uint32_t, 128> la{}, lb{};
    uint64_t base = uint64_t(lg) * kWindow;
    if (ia != a.page_rec.end())
        for (uint32_t i = 0; i < 128u; ++i)
            if (base + i < processed) la[i] = ia->second[i];
    if (ib != b.page_rec.end())
        for (uint32_t i = 0; i < 128u; ++i)
            if (base + i < processed) lb[i] = ib->second[i];
    return la == lb;
}
static bool slot_state_equal(const SlotState &a, const SlotState &b) {
    if (a.ring.size() != b.ring.size()) return false;
    if (!a.ring.empty() && std::memcmp(a.ring.data(), b.ring.data(), a.ring.size() * sizeof(Row528)) != 0)
        return false;
    if (a.comp != b.comp) return false;
    if (a.pages.size() != b.pages.size()) return false;
    if (std::memcmp(a.eng, b.eng, sizeof(a.eng)) != 0) return false;
    if (a.seq.processed != b.seq.processed || a.seq.emitted != b.seq.emitted ||
        a.seq.finished != b.seq.finished || a.seq.history.end != b.seq.history.end)
        return false;
    uint32_t la = a.seq.history.end ? a.seq.history.at(a.seq.history.end - 1) : 0u;
    uint32_t lb = b.seq.history.end ? b.seq.history.at(b.seq.history.end - 1) : 0u;
    if (la != lb) return false;
    if (a.pred_valid != b.pred_valid || a.pred_pos != b.pred_pos || a.pred_tok != b.pred_tok)
        return false;
    if (a.term != b.term || a.tr.count != b.tr.count || a.tr.next_index != b.tr.next_index ||
        a.tr.last_token_id != b.tr.last_token_id || a.tr.last_flags != b.tr.last_flags)
        return false;
    if (std::memcmp(a.seq.eng_hist, b.seq.eng_hist, sizeof(a.seq.eng_hist)) != 0) return false;
    for (uint32_t lg = 0; lg < a.pages.size(); ++lg)
        if ((a.pages[lg] != UINT32_MAX) != (b.pages[lg] != UINT32_MAX)) return false;
    std::set<uint32_t> keys;
    for (const auto &kv : a.page_rec) keys.insert(kv.first);
    for (const auto &kv : b.page_rec) keys.insert(kv.first);
    for (uint32_t lg : keys)
        if (!same_live_page(a, b, lg, a.seq.processed)) return false;
    return true;
}
static bool slot_engine_equal(const SlotState &a, const SlotState &b) {
    if (a.ring.size() != b.ring.size()) return false;
    if (!a.ring.empty() && std::memcmp(a.ring.data(), b.ring.data(), a.ring.size() * sizeof(Row528)) != 0)
        return false;
    if (a.comp != b.comp) return false;
    if (a.pages.size() != b.pages.size()) return false;
    if (std::memcmp(a.eng, b.eng, sizeof(a.eng)) != 0) return false;
    if (a.seq.processed != b.seq.processed || a.seq.emitted != b.seq.emitted ||
        a.seq.finished != b.seq.finished || a.seq.history.end != b.seq.history.end)
        return false;
    uint32_t la = a.seq.history.end ? a.seq.history.at(a.seq.history.end - 1) : 0u;
    uint32_t lb = b.seq.history.end ? b.seq.history.at(b.seq.history.end - 1) : 0u;
    if (la != lb) return false;
    if (a.pred_valid != b.pred_valid || a.pred_pos != b.pred_pos || a.pred_tok != b.pred_tok)
        return false;
    if (std::memcmp(a.seq.eng_hist, b.seq.eng_hist, sizeof(a.seq.eng_hist)) != 0) return false;
    for (uint32_t lg = 0; lg < a.pages.size(); ++lg)
        if ((a.pages[lg] != UINT32_MAX) != (b.pages[lg] != UINT32_MAX)) return false;
    std::set<uint32_t> keys;
    for (const auto &kv : a.page_rec) keys.insert(kv.first);
    for (const auto &kv : b.page_rec) keys.insert(kv.first);
    for (uint32_t lg : keys)
        if (!same_live_page(a, b, lg, a.seq.processed)) return false;
    return a.stream == b.stream;
}
static bool full_state_equal(const SlotState &a, const SlotState &b) {
    if (!slot_state_equal(a, b)) return false;
    if (a.seq.history.tokens != b.seq.history.tokens ||
        a.seq.history.previous != b.seq.history.previous ||
        a.seq.history.latest != b.seq.history.latest)
        return false;
    if (a.stream != b.stream) return false;
    return true;
}

static unsigned expected_k(const ScenarioCfg &c, unsigned active) {
    if (!c.spec_enabled) return 0u;
    unsigned cap = 0;
    if (!c.adaptive || active <= 1u) cap = kSpecMaxDrafts;
    else if (active > c.max_active) cap = 0u;
    else {
        unsigned limit = std::min<unsigned>(kMaxDraftBlock, c.multi_k);
        if (limit) cap = std::min(limit, 8u); // ema=3: min(limit, max(2,6))
    }
    return std::min(cap, c.dspine2_k);
}
static ScenarioCfg work_cfg(int arm, unsigned S, int mode) {
    ScenarioCfg c;
    c.S = S;
    c.K = 0;
    c.mode = mode;
    c.spec_enabled = arm != 0;
    c.selector = 0;
    c.temp = 0.7f;
    c.top_p = mode == 1 ? 0.95f : 1.f;
    c.top_k = 0;
    c.suffix_limit = 128;
    c.suffix_min = 4;
    c.dspine2_k = kDspine2Block;
    c.adaptive = true;
    c.multi_k = arm == 2 ? 3u : 2u;
    c.max_active = arm == 2 ? 8u : (arm == 1 ? 3u : 8u);
    c.min_cum_prob = 0.30f;
    c.ema.assign(S, 3.f);
    c.max_tokens.assign(S, 8192u);
    c.start_pos.assign(S, 409600u);
    c.seeds.resize(S);
    for (unsigned i = 0; i < S; ++i) c.seeds[i] = 0x1234ULL + uint64_t(i) * 977u;
    c.full_history = true;
    c.eos_id = 1;
    c.eos_m = -1;
    return c;
}
static const char *arm_name(int a) {
    return a == 0 ? "ordinary" : a == 1 ? "spec-defaults" : "k3-active8";
}

struct WorkAgg {
    unsigned steps = 0, tokens = 0, callbacks = 0, rb_rows = 0, rb_slots = 0;
    unsigned ring_rows = 0, comp_rep = 0, verify_calls = 0, draw_events = 0;
    uint64_t packet = 0, trim = 0, plan_wire = 0, gate = 0, inner = 0;
    uint64_t journal = 0, ring = 0, comp = 0;
    std::array<uint64_t, CP_COUNT> copies{};
    double wall = 0, event_sum = 0;
    unsigned event_count = 0, first_n = 0;
    double first_min = 0, first_sum = 0, first_max = 0;
    unsigned cancel_released = 0;
    unsigned no_eff_natural = 0, no_eff_forced = 0;
};
static uint64_t g_draw_mismatch = 0, g_draw_tokens = 0, g_mode2_unknown = 0;
static bool g_witness_set = false;
static char g_witness[320] = {0};

static void record_draw_parity(const ScenarioCfg &cfg, unsigned si, uint32_t token_index,
                               uint32_t e0, const std::vector<DrawEvent> &draws,
                               uint32_t emitted_abs, int eos_m) {
    std::vector<const DrawEvent *> matches;
    for (const auto &d : draws)
        if (d.seq_id == si + 1 && d.emitted == emitted_abs) matches.push_back(&d);
    ++g_draw_tokens;
    if (cfg.mode == 0) {
        if (!matches.empty()) {
            ++g_draw_mismatch;
            if (!g_witness_set) {
                g_witness_set = true;
                std::snprintf(g_witness, sizeof(g_witness),
                              "seq=%u idx=%u greedy drew %zu", si + 1, token_index, matches.size());
            }
        }
        return;
    }
    unsigned serial_step = 2u + token_index;
    unsigned serial_pos = e0 + token_index;
    if (cfg.mode == 1) {
        Rng expected = filtered_rng(cfg.seeds[si], serial_step, si + 1, serial_pos);
        uint64_t exp_seed = expected.state;
        Rng probe(exp_seed);
        uint64_t exp_w1 = probe.next();
        uint32_t exp_tok = true_token(si + 1, serial_pos, eos_m, cfg.eos_id);
        bool ok = matches.size() == 1 && matches[0]->step_id == serial_step &&
                  matches[0]->seed == exp_seed && matches[0]->draws == 1 &&
                  matches[0]->w1 == exp_w1 && matches[0]->token == exp_tok;
        if (!ok) {
            ++g_draw_mismatch;
            if (!g_witness_set) {
                g_witness_set = true;
                std::snprintf(g_witness, sizeof(g_witness),
                              "seq=%u idx=%u mode=filtered replay step=%llu seed=%016llx draws=%u "
                              "tok=%u vs serial step=%u seed=%016llx w1=%016llx tok=%u (matches=%zu)",
                              si + 1, token_index,
                              (unsigned long long)(matches.empty() ? 0 : matches[0]->step_id),
                              (unsigned long long)(matches.empty() ? 0 : matches[0]->seed),
                              matches.empty() ? 0u : unsigned(matches[0]->draws),
                              matches.empty() ? 0u : matches[0]->token, serial_step,
                              (unsigned long long)exp_seed, (unsigned long long)exp_w1, exp_tok,
                              matches.size());
            }
        }
    } else {
        ++g_mode2_unknown;
        uint64_t ser_step_exp = serial_step;
        bool coord_ok = matches.size() == 1 && matches[0]->step_id == ser_step_exp;
        if (!coord_ok) {
            ++g_draw_mismatch;
            if (!g_witness_set) {
                g_witness_set = true;
                std::snprintf(g_witness, sizeof(g_witness),
                              "seq=%u idx=%u mode=unfiltered replay step=%llu vs serial step=%u "
                              "(word unknown/GPU Gumbel; matches=%zu)",
                              si + 1, token_index,
                              (unsigned long long)(matches.empty() ? 0 : matches[0]->step_id),
                              serial_step, matches.size());
            }
        }
    }
}

static void run_work_case(const ScenarioCfg &cfg, const char *label,
                          const std::vector<StepInput> &steps, WorkAgg &agg) {
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    SerialModel ser;
    ser.init(cfg);
    const uint32_t e0 = cfg.full_history ? 1u : 0u;
    ensure_full_hist();
    {
        bool ok = true;
        for (unsigned si = 0; si < cfg.S; ++si)
            ok &= slot_state_equal(rp.eng[0].slots[si], ser.eng.slots[si]) &&
                  slot_state_equal(rp.eng[0].slots[si], rp.eng[1].slots[si]) &&
                  slot_state_equal(rp.eng[0].slots[si], rp.eng[2].slots[si]);
        CHECK(ok, "%s initial state mismatch", label);
    }
    std::vector<uint32_t> slot_tokens(cfg.S, 0);
    for (size_t ti = 0; ti < steps.size(); ++ti) {
        StepInput in = steps[ti];
        in.propose_step = ti + 1;
        in.plan_step = ti + 2;
        StepStats st{};
        double wall = 0;
        unsigned cancel_pages_before = 0;
        if (in.cancel_slot >= 0) {
            const auto &ps = rp.eng[0].slots[in.cancel_slot].pages;
            for (uint32_t p : ps) if (p != UINT32_MAX) ++cancel_pages_before;
        }
        rp.step(in, st, &wall);
        unsigned active = cfg.S - unsigned(in.cancel_slot >= 0 ? 1 : 0);
        unsigned k_offer = (in.no_propose || !cfg.spec_enabled) ? 0u : expected_k(cfg, cfg.S);
        unsigned k_cap = expected_k(cfg, active);
        unsigned exp_k = std::min(k_offer, k_cap);
        unsigned exp_count_norm = exp_k + 1u;
        unsigned exp_spec_verify = 0;
        for (unsigned si = 0; si < cfg.S; ++si)
            if (int(si) != in.cancel_slot && exp_count_norm > 1u) exp_spec_verify = 1;
        CHECK(st.plan_counts.size() == cfg.S, "%s %zu plan_counts size %zu", label, ti,
              st.plan_counts.size());
        for (unsigned si = 0; si < cfg.S; ++si) {
            unsigned want = int(si) == in.cancel_slot ? 0u : exp_count_norm;
            if (si < st.plan_counts.size())
                CHECK(st.plan_counts[si] == want, "%s %zu slot %u plan_count=%u want=%u",
                      label, ti, si, st.plan_counts[si], want);
        }
        CHECK(st.plan_spec_verify == exp_spec_verify, "%s %zu plan spec_verify=%u want=%u",
              label, ti, st.plan_spec_verify, exp_spec_verify);
        if (in.no_propose) {
            ++agg.no_eff_forced;
            CHECK(exp_spec_verify == 0u && st.plan_rows == cfg.S, "%s forced no-proposal rows",
                  label);
        } else if (cfg.spec_enabled && expected_k(cfg, cfg.S) == 0u && in.cancel_slot < 0) {
            ++agg.no_eff_natural;
        }
        bool s_ok = st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0;
        CHECK(s_ok, "%s %zu status %u/%u/%u", label, ti, st.status[0], st.status[1], st.status[2]);
        CHECK(st.events[0] == st.events[1] && st.events[1] == st.events[2],
              "%s %zu events rank diverge", label, ti);
        CHECK(st.terms[0] == st.terms[1] && st.terms[1] == st.terms[2],
              "%s %zu terms rank diverge", label, ti);
        CHECK(st.inner_mismatch == 0, "%s %zu inner mismatch %u", label, ti, st.inner_mismatch);
        CHECK(st.draws[0] == st.draws[1] && st.draws[1] == st.draws[2],
              "%s %zu draw order rank diverge", label, ti);
        CHECK(st.emitted[0].size() == cfg.S, "%s %zu emitted slot count %zu", label, ti,
              st.emitted[0].size());
        if (st.draws[0].size() > 1) {
            bool canon = true;
            for (size_t di = 1; di < st.draws[0].size(); ++di) {
                const auto &a = st.draws[0][di - 1];
                const auto &b = st.draws[0][di];
                if (b.slot_index < a.slot_index) canon = false;
                if (b.slot_index == a.slot_index && b.r <= a.r) canon = false;
            }
            CHECK(canon, "%s %zu draw canonical order", label, ti);
        }
        if (cfg.mode == 0) CHECK(st.draws[0].empty(), "%s %zu greedy produced draws", label, ti);
        unsigned exp_rb_slots = 0, exp_rb_rows = 0, exp_ring_rows = 0, exp_comp_rep = 0;
        std::vector<HexEvent> exp_events;
        for (unsigned si = 0; si < cfg.S; ++si) {
            if (int(si) == in.cancel_slot) {
                CHECK(st.emitted[0][si].empty(), "%s %zu cancel slot emitted", label, ti);
                ser.cancel(int(si));
                CHECK(st.terms[0][si] == 6, "%s %zu cancel term %d", label, ti, st.terms[0][si]);
                CHECK(cancel_pages_before > 0 && st.cancel_pages_released == cancel_pages_before,
                      "%s %zu cancel released %u want %u", label, ti, st.cancel_pages_released,
                      cancel_pages_before);
                agg.cancel_released += st.cancel_pages_released;
                continue;
            }
            const auto &toks = st.emitted[0][si];
            uint32_t proc_before = ser.eng.slots[si].seq.processed;
            uint32_t hist_before = ser.eng.slots[si].seq.history.end;
            bool tok_ok = true;
            for (uint32_t k = 0; k < toks.size(); ++k) {
                uint32_t m = e0 + slot_tokens[si] + k;
                uint32_t want_tok = true_token(si + 1, m, in.eos_m, cfg.eos_id);
                tok_ok &= toks[k] == want_tok;
                uint32_t emit_abs = e0 + slot_tokens[si] + k;
                record_draw_parity(cfg, si, slot_tokens[si] + k, e0, st.draws[0], emit_abs,
                                   in.eos_m);
                ser.emit_one(int(si), toks[k]);
                uint32_t idx = e0 + slot_tokens[si] + k;
                bool eos = cfg.eos_id != 0 && toks[k] == cfg.eos_id;
                HexEvent ev{};
                ev.step_id = uint64_t(ti + 2);
                ev.seq_id = si + 1;
                ev.index = idx;
                ev.flags = (idx ? 0u : 1u) | (eos ? 2u : 0u);
                ev.slot_index = si;
                ev.token_id = toks[k];
                exp_events.push_back(ev);
            }
            CHECK(tok_ok, "%s %zu slot %u emitted stream != T", label, ti, si);
            bool row_ok = true, hist_ok = true;
            for (uint32_t k = 0; k < toks.size(); ++k) {
                uint32_t pos = proc_before + k;
                uint32_t win = pos % kWindow;
                for (uint32_t layer = 0; layer < uint32_t(kLayers); ++layer)
                    row_ok &= rp.eng[0].slots[si].ring[size_t(layer) * kWindow + win] ==
                              ser.eng.slots[si].ring[size_t(layer) * kWindow + win];
                hist_ok &= rp.eng[0].slots[si].seq.history.at(hist_before + k) == toks[k];
                hist_ok &= ser.eng.slots[si].seq.history.at(hist_before + k) == toks[k];
            }
            CHECK(row_ok, "%s %zu slot %u per-token ring state mismatch", label, ti, si);
            CHECK(hist_ok, "%s %zu slot %u per-token history mismatch", label, ti, si);
            bool st_ok = slot_state_equal(rp.eng[0].slots[si], ser.eng.slots[si]) &&
                         slot_state_equal(rp.eng[0].slots[si], rp.eng[1].slots[si]) &&
                         slot_state_equal(rp.eng[0].slots[si], rp.eng[2].slots[si]);
            CHECK(st_ok, "%s %zu slot %u state vs serial/ranks mismatch", label, ti, si);
            if (toks.size() < exp_count_norm) {
                exp_rb_slots++;
                exp_rb_rows += exp_count_norm - uint32_t(toks.size());
                exp_ring_rows += std::min<uint32_t>(exp_count_norm - uint32_t(toks.size()),
                                                    uint32_t(kWindow));
                exp_comp_rep++;
            }
            if (!toks.empty()) {
                uint32_t last = toks.back();
                bool eos = cfg.eos_id != 0 && last == cfg.eos_id;
                int want_term = eos ? 1 : 0;
                CHECK(st.terms[0][si] == want_term, "%s %zu slot %u term %d want %d", label, ti,
                      si, st.terms[0][si], want_term);
            }
            slot_tokens[si] += uint32_t(toks.size());
        }
        CHECK(st.rollback_slots == exp_rb_slots, "%s %zu rb_slots %u want %u", label, ti,
              st.rollback_slots, exp_rb_slots);
        CHECK(st.rollback_rows == exp_rb_rows, "%s %zu rb_rows %u want %u", label, ti,
              st.rollback_rows, exp_rb_rows);
        CHECK(st.ring_restore_rows == exp_ring_rows, "%s %zu ring_rows %u want %u", label, ti,
              st.ring_restore_rows, exp_ring_rows);
        CHECK(st.comp_replays == exp_comp_rep, "%s %zu comp_replays %u want %u", label, ti,
              st.comp_replays, exp_comp_rep);
        CHECK(st.events[0].size() == exp_events.size(), "%s %zu event count %zu want %zu",
              label, ti, st.events[0].size(), exp_events.size());
        for (size_t ei = 0; ei < std::min(st.events[0].size(), exp_events.size()); ++ei)
            CHECK(st.events[0][ei] == exp_events[ei], "%s %zu event %zu mismatch", label, ti, ei);
        if (in.cancel_slot >= 0) {
            bool c_ok = true;
            unsigned csi = unsigned(in.cancel_slot);
            c_ok &= slot_state_equal(rp.eng[0].slots[csi], ser.eng.slots[csi]);
            c_ok &= slot_state_equal(rp.eng[0].slots[csi], rp.eng[1].slots[csi]);
            c_ok &= slot_state_equal(rp.eng[0].slots[csi], rp.eng[2].slots[csi]);
            CHECK(c_ok, "%s %zu cancel state mismatch", label, ti);
        }
        // aggregate host cost / copies / bytes
        ++agg.steps;
        for (const auto &v : st.emitted[0]) agg.tokens += uint32_t(v.size());
        agg.callbacks += st.callbacks;
        agg.rb_rows += st.rollback_rows;
        agg.rb_slots += st.rollback_slots;
        agg.ring_rows += st.ring_restore_rows;
        agg.comp_rep += st.comp_replays;
        agg.verify_calls += st.verify_one_row_calls;
        agg.draw_events += st.draws[0].size();
        agg.packet += uint64_t(st.packet[0]) * 3u;
        agg.trim += uint64_t(st.trim[0]) * 3u;
        agg.plan_wire += st.plan_wire_bytes;
        agg.gate += st.gate_bytes;
        agg.inner += st.inner_bytes;
        agg.journal += st.journal_bytes;
        agg.ring += st.ring_bytes;
        agg.comp += st.comp_bytes;
        for (int r = 0; r < 3; ++r)
            for (int k = 0; k < CP_COUNT; ++k) agg.copies[k] += st.copy_rank[r][k];
        agg.wall += wall;
        for (int r = 0; r < 3; ++r)
            if (!st.event_ns[r].empty()) {
                double f = st.first_event_ns[r];
                if (agg.first_n == 0 || f < agg.first_min) agg.first_min = f;
                if (agg.first_n == 0 || f > agg.first_max) agg.first_max = f;
                agg.first_sum += f;
                ++agg.first_n;
            }
        agg.event_count += uint32_t(st.event_ns[0].size());
        for (double t : st.event_ns[0]) agg.event_sum += t;
    }
    for (unsigned si = 0; si < cfg.S; ++si) {
        CHECK(full_state_equal(rp.eng[0].slots[si], ser.eng.slots[si]),
              "%s final slot %u full state != serial", label, si);
        CHECK(full_state_equal(rp.eng[0].slots[si], rp.eng[1].slots[si]) &&
                  full_state_equal(rp.eng[0].slots[si], rp.eng[2].slots[si]),
              "%s final slot %u full state ranks diverge", label, si);
    }
}

static void verify_one_row_unit_and_merge_controls() {
    // Y21 vs Y20 vs v8 live merge parity and dead-row preservation.
    struct Shape { uint32_t rows, k, out, depth; };
    const Shape shapes[] = {{8, 40, 40, 1}, {8, 40, 40, 3}, {16, 1024, 1024, 2},
                            {8, 1024, 1024, 8}};
    size_t cells = 0;
    for (const Shape &sh : shapes) {
        const size_t stride = size_t(sh.rows) * sh.k;
        std::vector<uint32_t> rids(3 * stride), y21(3 * stride), y20(3 * stride), v8(3 * stride);
        std::vector<float> rvals(3 * stride), y21v(3 * stride), y20v(3 * stride), v8v(3 * stride);
        for (uint32_t r = 0; r < sh.rows; ++r) {
            for (uint32_t rk = 0; rk < 3; ++rk)
                for (uint32_t i = 0; i < sh.k; ++i) {
                    size_t o = size_t(rk) * stride + size_t(r) * sh.k + i;
                    uint32_t id = uint32_t((r * 7919u + rk * 43104u + i * 3u) % 120000u);
                    float v = float(int((i * 2654435761u + r * 97u + rk * 13u) >> 8) % 20001u) *
                                  0.001f - 10.f;
                    if (r % 5 == 0 && i % 131u == 7u) { id = UINT32_MAX; v = -INFINITY; }
                    if (r % 7 == 0 && i % 197u == 19u) v = NAN;
                    if (r % 11 == 0 && i % 211u == 31u) v = -0.0f;
                    rids[o] = id;
                    rvals[o] = v;
                }
        }
        std::fill(y21.begin(), y21.end(), 0xDEADBEEFu);
        for (float &f : y21v) { uint32_t p = 0xDEADBEEFu; std::memcpy(&f, &p, 4); }
        dspine2_merge_topk(rids.data(), rvals.data(), sh.rows, sh.k, sh.out, y21.data(),
                           y21v.data(), false, sh.depth);
        dspine2_merge_topk_y20(rids.data(), rvals.data(), sh.rows, sh.k, sh.out, y20.data(),
                               y20v.data(), false);
        dspine2_merge_topk_v8(rids.data(), rvals.data(), sh.rows, sh.k, sh.out, v8.data(),
                              v8v.data(), false);
        bool live_eq = true, dead_poison = true;
        for (uint32_t r = 0; r < sh.rows; ++r) {
            uint32_t j = r % uint32_t(kDspine2Block);
            for (uint32_t i = 0; i < sh.out; ++i) {
                size_t o = size_t(r) * sh.out + i;
                uint32_t a21 = y21[o], a20 = y20[o], a8 = v8[o];
                uint32_t b21, b20, b8;
                std::memcpy(&b21, &y21v[o], 4); std::memcpy(&b20, &y20v[o], 4);
                std::memcpy(&b8, &v8v[o], 4);
                if (j < sh.depth) {
                    live_eq &= a21 == a20 && a21 == a8 && b21 == b20 && b21 == b8;
                } else {
                    dead_poison &= a21 == 0xDEADBEEFu && b21 == 0xDEADBEEFu;
                }
                ++cells;
            }
        }
        CHECK(live_eq, "merge y21/y20/v8 live mismatch rows=%u depth=%u", sh.rows, sh.depth);
        CHECK(dead_poison, "merge y21 dead-row poison rows=%u depth=%u", sh.rows, sh.depth);
    }
    // depth clamp: 0 untouched, >8 clamps to 8.
    {
        const uint32_t rows = 8, k = 40;
        const size_t n = size_t(rows) * k;
        std::vector<uint32_t> rids(3 * n), rvals_bits(3 * n), out(n, 0xDEADBEEFu);
        std::vector<float> rvals(3 * n), outv(n, 1.f);
        for (size_t q = 0; q < 3 * n; ++q) { rids[q] = uint32_t(q % 50000u); rvals[q] = 0.5f; }
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, out.data(), outv.data(),
                           false, 0);
        bool untouched = true;
        for (uint32_t q : out) untouched &= q == 0xDEADBEEFu;
        CHECK(untouched, "merge depth0 not untouched");
        std::vector<uint32_t> full(n), clamp(n);
        std::vector<float> fullv(n), clampv(n);
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, full.data(), fullv.data(),
                           false, 8);
        dspine2_merge_topk(rids.data(), rvals.data(), rows, k, k, clamp.data(), clampv.data(),
                           false, 1000);
        CHECK(full == clamp && fullv == clampv, "merge depth clamp mismatch");
        cells += n;
    }
    std::printf("merge controls: y21/y20/v8 live parity + dead poison + clamp cells=%zu OK\n",
                cells);

    // Direct source verify_one_row: sparse accept/reject bonus, dense Q, invalid qd.
    StepPlan plan{};
    plan.step_id = 2;
    SeqState seq{};
    seq.seq_id = 7;
    seq.emitted = 3;
    seq.sp.temperature = 0.7f;
    seq.sp.top_p = 0.95f;
    seq.sp.top_k = 0;
    seq.sp.seed = 99;
    uint32_t drafts[2] = {200, 201};
    uint32_t want0 = 200, want1 = 201, want2 = 202;
    std::vector<float> batch(size_t(3) * kVocab, -200.f);
    batch[0 * kVocab + want0] = 30.f;
    batch[1 * kVocab + want1] = 30.f;
    batch[2 * kVocab + want2] = 30.f;
    std::vector<double> p_probs, residual(size_t(kVocab), 0.0);
    if (true) {
        seq.pending_q_sparse.resize(2);
        seq.pending_q_sparse[0].count = 1;
        seq.pending_q_sparse[0].ids[0] = want0;
        seq.pending_q_sparse[0].probs[0] = 1.0;
        seq.pending_q_sparse[1].count = 1;
        seq.pending_q_sparse[1].ids[0] = want1;
        seq.pending_q_sparse[1].probs[0] = 1.0;
        uint32_t tok = 0; bool acc = false;
        CHECK(invoke_verify_one_row(0, batch, seq.sp, plan, &seq, drafts, 3, p_probs, residual,
                                    0, tok, acc) == HM_ENGINE_OK && tok == want0 && acc,
              "verify_one_row sparse accept");
        tok = 0; acc = true;
        CHECK(invoke_verify_one_row(0, batch, seq.sp, plan, &seq, drafts, 3, p_probs, residual,
                                    2, tok, acc) == HM_ENGINE_OK && tok == want2 && !acc,
              "verify_one_row bonus");
        drafts[0] = 12345;
        seq.pending_q_sparse[0].ids[0] = 12345;
        tok = 0; acc = false;
        CHECK(invoke_verify_one_row(0, batch, seq.sp, plan, &seq, drafts, 3, p_probs, residual,
                                    0, tok, acc) == HM_ENGINE_OK && tok == want0 && !acc,
              "verify_one_row sparse correction");
        seq.pending_q_sparse[0].count = 0;
        CHECK(invoke_verify_one_row(0, batch, seq.sp, plan, &seq, drafts, 3, p_probs, residual,
                                    0, tok, acc) == HM_ENGINE_E_PROTOCOL,
              "verify_one_row invalid qd");
    }
    // dense Q branch
    if (true) {
        SeqState seq2 = seq;
        seq2.pending_q_sparse.clear();
        seq2.pending_q_probs.assign(size_t(2) * kVocab, 0.0);
        seq2.pending_q_probs[0 * kVocab + want0] = 1.0;
        seq2.pending_q_probs[1 * kVocab + want1] = 1.0;
        uint32_t dd[2] = {want0, want1};
        uint32_t tok = 0; bool acc = false;
        CHECK(invoke_verify_one_row(0, batch, seq2.sp, plan, &seq2, dd, 3, p_probs, residual,
                                    0, tok, acc) == HM_ENGINE_OK && tok == want0 && acc,
              "verify_one_row dense accept");
        tok = 0; acc = true;
        CHECK(invoke_verify_one_row(0, batch, seq2.sp, plan, &seq2, dd, 3, p_probs, residual,
                                    2, tok, acc) == HM_ENGINE_OK && tok == want2 && !acc,
              "verify_one_row dense bonus");
    }
    // plan words cancel slot roundtrip
    {
        StepPlan p{};
        p.step_id = 3;
        p.spec_verify = 1;
        SlotMeta a{}, b{};
        a.seq_id = 1; a.pos = 10; a.token_count = 2; a.sp.flags = 1; a.flags = 1;
        b.seq_id = 2; b.pos = 12; b.kind = 3; b.token_count = 0; b.sp.flags = 1;
        p.slots = {a, b};
        p.rows.push_back({1, 10, 5, 0, 0, UINT32_MAX, 3u});
        p.rows.push_back({1, 11, 6, 0, 0, UINT32_MAX, 3u});
        p.spec_drafts[0] = 6;
        std::vector<uint32_t> words;
        CHECK(plan_build_words(p, words) == HM_ENGINE_OK, "cancel plan build");
        StepPlan q{};
        plan_parse_words(words, q);
        CHECK(q.slots.size() == 2 && q.slots[1].kind == 3 && q.slots[1].token_count == 0 &&
                  q.rows.size() == 2,
              "cancel plan parse");
    }
}

static void selector_replay_controls() {
    for (int ctl : {1, 2}) {
        ScenarioCfg base = work_cfg(2, 2, 1);
        ScenarioCfg alt = base;
        alt.selector = ctl;
        Replay a, b;
        a.init(base);
        b.init(alt);
        a.gate.enabled = b.gate.enabled = true;
        std::vector<StepInput> steps = {mk_step(2, -1), mk_step(2, 0)};
        bool same = true;
        for (size_t ti = 0; ti < steps.size(); ++ti) {
            StepInput in = steps[ti];
            in.propose_step = ti + 1;
            in.plan_step = ti + 2;
            StepStats sa, sb;
            double wa = 0, wb = 0;
            a.step(in, sa, &wa);
            b.step(in, sb, &wb);
            same &= sa.status == sb.status && sa.emitted == sb.emitted && sa.events == sb.events;
            same &= sa.terms == sb.terms && sa.draws == sb.draws;
            for (unsigned si = 0; si < 2; ++si)
                same &= slot_state_equal(a.eng[0].slots[si], b.eng[0].slots[si]) &&
                        slot_state_equal(a.eng[1].slots[si], b.eng[1].slots[si]);
        }
        CHECK(same, "selector replay control %d differs from y21", ctl);
    }
    std::printf("selector replay controls: y20/v8 vs y21 live stream/state identical OK\n");
}

static void workload_matrix() {
    ensure_full_hist();
    bool distinct = true;
    for (unsigned i = 0; i < 8; ++i)
        for (unsigned j = 0; j < i; ++j)
            distinct &= full_hist().digest[i] != full_hist().digest[j];
    CHECK(distinct, "full synthetic histories not distinct");
    for (int arm = 0; arm < 3; ++arm) {
        for (unsigned S : {1u, 2u, 3u, 4u, 8u}) {
            for (int mode = 0; mode < 3; ++mode) {
                ScenarioCfg cfg = work_cfg(arm, S, mode);
                WorkAgg agg;
                char nm[128];
                std::snprintf(nm, sizeof(nm), "%s/S%u/m%d/accept", arm_name(arm), S, mode);
                run_work_case(cfg, nm, {mk_step(S, -1), mk_step(S, -1)}, agg);
                std::snprintf(nm, sizeof(nm), "%s/S%u/m%d/first-miss", arm_name(arm), S, mode);
                run_work_case(cfg, nm, {mk_step(S, 0)}, agg);
                {
                    StepInput ci = mk_step(S, -1);
                    ci.cancel_slot = 0;
                    std::snprintf(nm, sizeof(nm), "%s/S%u/m%d/cancel", arm_name(arm), S, mode);
                    run_work_case(cfg, nm, {ci}, agg);
                }
                unsigned e0 = cfg.full_history ? 1u : 0u;
                std::snprintf(nm, sizeof(nm), "%s/S%u/m%d/eos0", arm_name(arm), S, mode);
                run_work_case(cfg, nm, {mk_step(S, -1, int(e0))}, agg);
                unsigned keff = expected_k(cfg, S);
                if (keff > 0) {
                    std::snprintf(nm, sizeof(nm), "%s/S%u/m%d/eos-bonus", arm_name(arm), S, mode);
                    run_work_case(cfg, nm, {mk_step(S, -1, int(e0 + keff))}, agg);
                }
                {
                    StepInput ne = mk_step(S, -1);
                    ne.no_propose = true;
                    std::snprintf(nm, sizeof(nm), "%s/S%u/m%d/no-effective", arm_name(arm), S,
                                  mode);
                    run_work_case(cfg, nm, {ne}, agg);
                }
                double per_tok_us = agg.tokens ? agg.wall * 1e-3 / agg.tokens : 0.0;
                double first_avg_us = agg.first_n ? agg.first_sum * 1e-3 / agg.first_n : 0.0;
                double avg_event_us = agg.event_count ? agg.event_sum * 1e-3 / agg.event_count : 0.0;
                std::printf(
                    "WL %-13s S=%u m=%d steps=%u tok=%u cb=%u rb=%u/%u ring=%u comp=%u "
                    "v1row=%u draws=%u pkt=%llu plan=%llu gate=%llu inner=%llu "
                    "jrnl=%llu rr=%llu compB=%llu first_us=%.1f/%.1f/%.1f ev_us=%.1f wall_us=%.1f "
                    "tok_us=%.2f copies[proj/pkt/merge/tgt/jrnl/ring/comp/plan/parse/hist]="
                    "%llu/%llu/%llu/%llu/%llu/%llu/%llu/%llu/%llu/%llu noeff=%u/%u\n",
                    arm_name(arm), S, mode, agg.steps, agg.tokens, agg.callbacks, agg.rb_slots,
                    agg.rb_rows, agg.ring_rows, agg.comp_rep, agg.verify_calls, agg.draw_events,
                    (unsigned long long)agg.packet, (unsigned long long)agg.plan_wire,
                    (unsigned long long)agg.gate, (unsigned long long)agg.inner,
                    (unsigned long long)agg.journal, (unsigned long long)agg.ring,
                    (unsigned long long)agg.comp, first_avg_us, agg.first_min * 1e-3,
                    agg.first_max * 1e-3, avg_event_us, agg.wall * 1e-3, per_tok_us,
                    (unsigned long long)agg.copies[CP_PROJ], (unsigned long long)agg.copies[CP_PACKET],
                    (unsigned long long)agg.copies[CP_MERGE_OUT],
                    (unsigned long long)agg.copies[CP_TARGET],
                    (unsigned long long)agg.copies[CP_JOURNAL],
                    (unsigned long long)agg.copies[CP_RING_RB],
                    (unsigned long long)agg.copies[CP_COMP_RB],
                    (unsigned long long)agg.copies[CP_PLAN],
                    (unsigned long long)agg.copies[CP_PARSE],
                    (unsigned long long)agg.copies[CP_HIST], agg.no_eff_forced,
                    agg.no_eff_natural);
            }
        }
    }
}

static void failure_sink_serial_compare() {
    ScenarioCfg c = base_cfg(2, 2, 0);
    {
        Replay rp; rp.init(c); rp.gate.enabled = true;
        StepInput in = mk_step(2, -1);
        in.cb_bad = true; in.cb_slot = 0; in.cb_at = 0;
        StepStats st{}; double w = 0;
        rp.step(in, st, &w);
        CHECK(st.status[0] == 9 && st.status[1] == 9 && st.status[2] == 9, "cb-bad status");
        SerialModel ser; ser.init(c);
        for (unsigned si = 0; si < 2; ++si)
            for (uint32_t tok : rp.eng[0].slots[si].stream) ser.emit_one(int(si), tok);
        bool ok = true;
        for (unsigned si = 0; si < 2; ++si)
            ok &= slot_engine_equal(rp.eng[0].slots[si], ser.eng.slots[si]) &&
                  slot_engine_equal(rp.eng[1].slots[si], ser.eng.slots[si]);
        CHECK(ok, "cb-bad rank-local engine state != serial emitted prefix");
        dig_str("cb-bad-state");
    }
    {
        Replay rp; rp.init(c); rp.gate.enabled = true;
        StepInput in = mk_step(2, -1);
        in.sink_close = true; in.sink_slot = 0; in.sink_at = 1;
        StepStats st{}; double w = 0;
        rp.step(in, st, &w);
        CHECK(st.terms[0][0] == 3 && st.terms[0][1] == 0, "sink terms");
        SerialModel ser; ser.init(c);
        for (unsigned si = 0; si < 2; ++si)
            for (uint32_t tok : rp.eng[0].slots[si].stream) ser.emit_one(int(si), tok);
        bool ok = true;
        for (unsigned si = 0; si < 2; ++si)
            ok &= slot_engine_equal(rp.eng[0].slots[si], ser.eng.slots[si]);
        CHECK(ok, "sink-close engine state != serial emitted prefix");
    }
    std::printf("failure controls: cb-bad and sink-close committed state == serial prefix OK\n");
}

static int serial_draw_witness() {
    // Minimal source-bound witness: actual Y21 verify_one_row vs consecutive
    // ordinary filtered_rng target draw at the same first-token coordinate.
    ScenarioCfg c = work_cfg(1, 1, 1); // spec defaults S=1 filtered
    Replay rp;
    rp.init(c);
    rp.gate.enabled = true;
    StepInput in = mk_step(1, -1);
    in.propose_step = 1;
    in.plan_step = 2;
    StepStats st{};
    double w = 0;
    rp.step(in, st, &w);
    const DrawEvent *d = nullptr;
    for (const auto &ev : st.draws[0])
        if (ev.verify_one_row) { d = &ev; break; }
    if (!d) return 2;
    Rng er = filtered_rng(c.seeds[0], 2, 1, 1);
    uint64_t exp_seed = er.state;
    Rng probe(exp_seed);
    uint64_t exp_w1 = probe.next();
    bool equal = d->step_id == 2 && d->seed == exp_seed && d->draws == 1 && d->w1 == exp_w1;
    std::printf("SERIAL_DRAW_WITNESS seq=%u step=%llu seed=%016llx draws=%u w1=%016llx "
                "vs ordinary filtered_rng step=2 seed=%016llx draws=1 w1=%016llx => %s\n",
                d->seq_id, (unsigned long long)d->step_id, (unsigned long long)d->seed,
                unsigned(d->draws), (unsigned long long)d->w1, (unsigned long long)exp_seed,
                (unsigned long long)exp_w1, equal ? "PASS" : "FAIL");
    return equal ? 0 : 1;
}

int main(int argc, char **argv) {
    const bool new_only = argc > 1 && std::string(argv[1]) == "--new-only";
    if (argc > 1 && std::string(argv[1]) == "--serial-draw-test") return serial_draw_witness();
    std::printf("d268 Y21 reachable decode caller replay {CPU host mock only; actual verify_one_row}\n");
    std::printf("selector=y21 max_depth=max_count; controls=y20/v8; plan/parse/resolve source-bound\n");

    int legacy_checks = 0, legacy_fails = 0;
    if (!new_only) {
        selector_and_plan_controls();
        merge_parity();
        orig_all_rounds();
        out_of_order();
        missing_rank();
        callback_controls();
        matrix();
        ragged_and_clip();
        eos_matrix();
        legacy_checks = g_checks;
        legacy_fails = g_fails;
        std::printf("\n== legacy D225 section: checks=%d failures=%d (expected 6542/0) ==\n",
                    legacy_checks, legacy_fails);
        CHECK(legacy_checks == 6542 && legacy_fails == 0, "legacy section %d/%d", legacy_checks,
              legacy_fails);
    }

    verify_one_row_unit_and_merge_controls();
    selector_replay_controls();
    failure_sink_serial_compare();
    workload_matrix();
    std::printf("DRAW_PARITY mode1/2 serial-consecutive vs physical: tokens=%llu mismatches=%llu "
                "mode2_unfiltered_words_unknown=%llu\n",
                (unsigned long long)g_draw_tokens, (unsigned long long)g_draw_mismatch,
                (unsigned long long)g_mode2_unknown);
    if (g_witness_set)
        std::printf("DRAW_PARITY_WITNESS %s\n", g_witness);
    std::printf("DRAW_PARITY_STATUS %s\n", g_draw_mismatch ? "OBSTRUCTION-FAIL" : "PASS");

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
