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
static std::string g_arm = "new";
static bool gated_arm() { return g_arm != "orig"; }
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
    unsigned hybrid_rounds = 0, hybrid_timeouts = 0;
    size_t hybrid_bytes = 0;
    std::array<size_t, 3> gate_bytes_r{}, hybrid_bytes_r{};
    std::array<double, 3> gate_ns_r{}, hybrid_ns_r{};
    unsigned proj_calls = 0, pkt_calls = 0, merge_calls = 0, hybrid_calls = 0;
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
    s.hybrid_rounds += st.hybrid_rounds;
    s.hybrid_timeouts += st.hybrid_timeouts;
    s.hybrid_bytes += st.hybrid_bytes;
    s.proj_calls += st.proj_calls;
    s.pkt_calls += st.pkt_calls;
    s.merge_calls += st.merge_calls;
    s.hybrid_calls += st.hybrid_calls;
    for (int i = 0; i < 3; ++i) {
        s.gate_bytes_r[i] += st.gate_bytes_r[i];
        s.hybrid_bytes_r[i] += st.hybrid_bytes_r[i];
        s.gate_ns_r[i] += st.gate_ns_r[i];
        s.hybrid_ns_r[i] += st.hybrid_ns_r[i];
    }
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
    acc_summary.hybrid_rounds += res.sum.hybrid_rounds;
    acc_summary.hybrid_timeouts += res.sum.hybrid_timeouts;
    acc_summary.hybrid_bytes += res.sum.hybrid_bytes;
    acc_summary.proj_calls += res.sum.proj_calls;
    acc_summary.pkt_calls += res.sum.pkt_calls;
    acc_summary.merge_calls += res.sum.merge_calls;
    acc_summary.hybrid_calls += res.sum.hybrid_calls;
    for (int i = 0; i < 3; ++i) {
        acc_summary.gate_bytes_r[i] += res.sum.gate_bytes_r[i];
        acc_summary.hybrid_bytes_r[i] += res.sum.hybrid_bytes_r[i];
        acc_summary.gate_ns_r[i] += res.sum.gate_ns_r[i];
        acc_summary.hybrid_ns_r[i] += res.sum.hybrid_ns_r[i];
    }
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
    } else if (!gated_arm()) {
        // Original path has no gate: the divergent triples stay asymmetric.
        const bool divergent =
            modes == std::array<int, 3>{FE_UPWARD, FE_TONEAREST, FE_TONEAREST} ||
            modes == std::array<int, 3>{FE_UPWARD, FE_UPWARD, FE_TONEAREST} ||
            modes == std::array<int, 3>{FE_UPWARD, FE_TONEAREST, FE_UPWARD};
        if (divergent) {
            CHECK(!(st.status[0] == st.status[1] && st.status[1] == st.status[2]),
                  "orig-wide orig divergent statuses equal %u/%u/%u", st.status[0], st.status[1],
                  st.status[2]);
            CHECK(!(st.entries[0] == st.entries[1] && st.entries[1] == st.entries[2]),
                  "orig-wide orig divergent entries equal %u/%u/%u", st.entries[0],
                  st.entries[1], st.entries[2]);
        } else {
            CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
                  "orig-wide orig pass status %u/%u/%u", st.status[0], st.status[1],
                  st.status[2]);
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 1,
                  "orig-wide orig pass entries %u/%u/%u", st.entries[0], st.entries[1],
                  st.entries[2]);
        }
        if (modes == std::array<int, 3>{FE_TONEAREST, FE_UPWARD, FE_UPWARD}) {
            CHECK(st.offer0[0] == 1 && st.offer0[1] == 2 && st.offer0[2] == 2,
                  "orig-wide NUU offers %u/%u/%u", st.offer0[0], st.offer0[1], st.offer0[2]);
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
            CHECK(st.offer0[0] == 1 && st.offer0[1] == 2 && st.offer0[2] == 2,
                  "orig-wide gate NUU offers %u/%u/%u", st.offer0[0], st.offer0[1],
                  st.offer0[2]);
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
                CHECK(cand.sum.packet > 0 && cand.sum.plan_wire > 0 &&
                          (!gated_arm() || cand.sum.gate_rounds > 0),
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
        } else if (!gated_arm()) {
            CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
                  "order orig status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 1,
                  "order orig entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
            unsigned tot = 0;
            for (unsigned si = 0; si < 2; ++si) tot += unsigned(st.emitted[0][si].size());
            CHECK(tot == 2, "order orig emitted %u (expected 2 silent)", tot);
        } else {
            CHECK(st.status[0] == 9 && st.status[1] == 9 && st.status[2] == 9,
                  "order gate status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
            CHECK(st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0,
                  "order gate entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
            const unsigned want_rounds = g_arm == "mb4" ? 2u : 1u;
            CHECK(st.inner_rounds == 0 && st.gate_rounds == want_rounds,
                  "order gate inner=%u gate=%u want=%u", st.inner_rounds, st.gate_rounds,
                  want_rounds);
            CHECK(st.proj_calls == 0 && st.pkt_calls == 0 && st.merge_calls == 0 &&
                      st.hybrid_calls == 0,
                  "order gate extra work proj=%u pkt=%u merge=%u hyb=%u", st.proj_calls,
                  st.pkt_calls, st.merge_calls, st.hybrid_calls);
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
    if (gated_arm()) {
        CHECK(st.status[0] == 4 && st.status[1] == 4 && st.status[2] == 99,
              "missing status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
        CHECK(st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0,
              "missing entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
        CHECK(st.gate_timeouts >= 1 && w < 300e6, "missing timeout=%u wall=%.0fus",
              st.gate_timeouts, w * 1e-3);
        CHECK(st.proj_calls == 0 && st.pkt_calls == 0 && st.merge_calls == 0 &&
                  st.hybrid_calls == 0 && st.inner_rounds == 0,
              "missing extra work proj=%u pkt=%u merge=%u hyb=%u inner=%u", st.proj_calls,
              st.pkt_calls, st.merge_calls, st.hybrid_calls, st.inner_rounds);
    } else {
        CHECK(st.status[0] != 0 && st.status[1] != 0 && st.status[2] == 99,
              "missing orig status %u/%u/%u", st.status[0], st.status[1], st.status[2]);
        CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 0,
              "missing orig entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
        CHECK(w < 600e6, "missing orig wall=%.0fus", w * 1e-3);
    }
    std::printf("missing-rank rank2 absent: status=%u/%u/%u entries=%u/%u/%u timeouts=%u "
                "gate_bytes=%zu proj=%u pkt=%u inner=%u wall=%.0fus\n",
                st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                st.entries[2], st.gate_timeouts, st.gate_bytes, st.proj_calls, st.pkt_calls,
                st.inner_rounds, w * 1e-3);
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

    (void)0;
}


static void add_suffix_hit(SlotState &sl) {
    auto &h = sl.seq.history;
    const uint32_t anchor = h.at(h.end - 1u);
    const uint32_t p1 = 70001u, p2 = 70002u, p3 = 70003u, f1 = 70011u, f2 = 70012u;
    for (uint32_t t : {p1, p2, p3, anchor, f1, f2, p1, p2, p3, anchor}) h.append(t, true);
}

static void report_case(const char *name, const StepStats &st, double wall, bool gate_ok,
                        bool no_work) {
    std::printf("%-22s gate=%s status=%u/%u/%u ent=%u/%u/%u gate_r=%u gate_b_r0=%zu "
                "gate_to=%u hyb_r=%u hyb_b_r0=%zu proj=%u pkt=%u merge=%u hyb=%u inner=%u "
                "cb=%u wall=%.0fus gate_ok=%d no_work=%d\n",
                name, g_arm.c_str(), st.status[0], st.status[1], st.status[2], st.entries[0],
                st.entries[1], st.entries[2], st.gate_rounds, st.gate_bytes_r[0],
                st.gate_timeouts, st.hybrid_rounds, st.hybrid_bytes_r[0], st.proj_calls,
                st.pkt_calls, st.merge_calls, st.hybrid_calls, st.inner_rounds, st.callbacks,
                wall * 1e-3, int(gate_ok), int(no_work));
    dig_str(name);
    dig_u64(st.status[0]); dig_u64(st.status[1]); dig_u64(st.status[2]);
    dig_u64(st.entries[0]); dig_u64(st.entries[1]); dig_u64(st.entries[2]);
    dig_u64(st.gate_rounds); dig_u64(st.gate_bytes_r[0]); dig_u64(st.hybrid_rounds);
}

static void extra_controls() {
    // Disjoint suffix hits: rank0 hits slot0, rank1 hits slot1, anchors unchanged.
    for (unsigned suffix : {0u, 128u}) {
        if (suffix == 0u) continue; // suffix_hit is only computed when suffix_limit != 0
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = suffix;
        c.ema = {1.0f, 1.0f};
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        add_suffix_hit(rp.eng[0].slots[0]);
        add_suffix_hit(rp.eng[1].slots[1]);
        StepInput in = mk_step(2, -1);
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        const bool gated_ok = !gated_arm() || (st.status[0] == 9 && st.status[1] == 9 &&
            st.status[2] == 9 && st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0);
        const bool no_work = st.proj_calls == 0 && st.pkt_calls == 0 && st.merge_calls == 0 &&
            st.hybrid_calls == 0 && st.inner_rounds == 0;
        if (gated_arm()) {
            CHECK(gated_ok, "disjoint suffix statuses/entries %u/%u/%u %u/%u/%u",
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
            CHECK(no_work, "disjoint suffix extra work proj=%u pkt=%u merge=%u hyb=%u inner=%u",
                  st.proj_calls, st.pkt_calls, st.merge_calls, st.hybrid_calls,
                  st.inner_rounds);
        } else {
            CHECK(!(st.status[0] == st.status[1] && st.status[1] == st.status[2]) ||
                      !(st.entries[0] == st.entries[1] && st.entries[1] == st.entries[2]) ||
                      st.callbacks == 0,
                  "disjoint suffix orig unexpectedly clean status=%u/%u/%u entries=%u/%u/%u",
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
        }
        report_case("disjoint-suffix", st, w, gated_ok, no_work);
    }

    // Identical sequence with unequal anchor (rank2 anchor XOR) in both paths.
    for (unsigned suffix : {0u, 128u}) {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = suffix;
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        StepInput in = mk_step(2, -1);
        in.anchor_rank = 2;
        in.anchor_slot = 0;
        in.anchor_xor = 0x5a5a;
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        const bool gated_ok = !gated_arm() || (st.status[0] == 9 && st.status[1] == 9 &&
            st.status[2] == 9 && st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0);
        const bool no_work = st.proj_calls == 0 && st.pkt_calls == 0 && st.merge_calls == 0 &&
            st.hybrid_calls == 0 && st.inner_rounds == 0;
        if (gated_arm()) {
            CHECK(gated_ok, "anchor suffix=%u statuses/entries %u/%u/%u %u/%u/%u", suffix,
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
            CHECK(no_work, "anchor suffix=%u extra work proj=%u pkt=%u merge=%u hyb=%u inner=%u",
                  suffix, st.proj_calls, st.pkt_calls, st.merge_calls, st.hybrid_calls,
                  st.inner_rounds);
        } else {
            CHECK(st.entries[0] > 0 || st.status[0] != st.status[2],
                  "anchor orig suffix=%u unexpected status=%u/%u/%u entries=%u/%u/%u", suffix,
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
        }
        report_case(suffix ? "anchor-mismatch-def" : "anchor-mismatch-eager", st, w, gated_ok,
                    no_work);
    }

    // Reversed slot mapping in deferred path (eager is out_of_order above).
    {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = 128;
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        StepInput in = mk_step(2, -1);
        in.swap_rank2 = true;
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        // Deferred resolution orders by plan slot, so a request-order swap that
        // preserves per-seq offers is harmless; verify no divergence.
        CHECK(st.status[0] == st.status[1] && st.status[1] == st.status[2],
              "order-deferred statuses %u/%u/%u", st.status[0], st.status[1], st.status[2]);
        CHECK(st.entries[0] == st.entries[1] && st.entries[1] == st.entries[2],
              "order-deferred entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
        CHECK(st.emitted[0] == st.emitted[1] && st.emitted[1] == st.emitted[2],
              "order-deferred streams differ");
        report_case("order-deferred-reqswap", st, w, true, false);
    }

    // Reversed slot mapping on rank2 (seq.slot fields swapped) in both paths.
    for (unsigned suffix : {0u, 128u}) {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = suffix;
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        rp.eng[2].slots[0].seq.slot = 1;
        rp.eng[2].slots[1].seq.slot = 0;
        StepInput in = mk_step(2, -1);
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        const bool gated_ok = !gated_arm() || (st.status[0] == 9 && st.status[1] == 9 &&
            st.status[2] == 9 && st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0);
        const bool no_work = st.proj_calls == 0 && st.pkt_calls == 0 && st.merge_calls == 0 &&
            st.hybrid_calls == 0 && st.inner_rounds == 0;
        if (gated_arm()) {
            CHECK(gated_ok, "slot-map suffix=%u statuses/entries %u/%u/%u %u/%u/%u", suffix,
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
            CHECK(no_work, "slot-map suffix=%u extra work proj=%u pkt=%u merge=%u hyb=%u inner=%u",
                  suffix, st.proj_calls, st.pkt_calls, st.merge_calls, st.hybrid_calls,
                  st.inner_rounds);
        } else {
            CHECK(!(st.status[0] == st.status[1] && st.status[1] == st.status[2]) ||
                      !(st.entries[0] == st.entries[1] && st.entries[1] == st.entries[2]) ||
                      st.callbacks == 0,
                  "slot-map orig unexpectedly clean status=%u/%u/%u entries=%u/%u/%u",
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
        }
        report_case(suffix ? "slot-map-def" : "slot-map-eager", st, w, gated_ok, no_work);
    }

    // One rank refuses before group entry (invalid dfly predecessor on rank2).
    for (unsigned suffix : {0u, 128u}) {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = suffix;
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        rp.eng[2].slots[0].seq.dfly_prev_valid = true;
        rp.eng[2].slots[0].seq.dfly_prev_pos = 0;
        StepInput in = mk_step(2, -1);
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        const bool gated_ok = !gated_arm() || (st.status[0] == 9 && st.status[1] == 9 &&
            st.status[2] == 9 && st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0);
        const bool no_work = st.proj_calls == 0 && st.pkt_calls == 0 && st.merge_calls == 0 &&
            st.hybrid_calls == 0 && st.inner_rounds == 0;
        if (gated_arm()) {
            CHECK(gated_ok, "preentry suffix=%u statuses/entries %u/%u/%u %u/%u/%u", suffix,
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
            CHECK(no_work, "preentry suffix=%u extra work", suffix);
        } else {
            CHECK(!(st.status[0] == st.status[1] && st.status[1] == st.status[2]),
                  "preentry orig statuses equal %u/%u/%u", st.status[0], st.status[1],
                  st.status[2]);
        }
        report_case(suffix ? "preentry-refuse-def" : "preentry-refuse-eager", st, w, gated_ok,
                    no_work);
    }

    // One rank refuses at terminal (rank2 has no work) while peers would group.
    for (unsigned suffix : {0u, 128u}) {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = suffix;
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        for (unsigned si = 0; si < c.S; ++si) rp.eng[2].slots[si].seq.finished = true;
        StepInput in = mk_step(2, -1);
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        const bool gated_ok = !gated_arm() || (st.status[0] == 9 && st.status[1] == 9 &&
            st.status[2] == 9 && st.entries[0] == 0 && st.entries[1] == 0 && st.entries[2] == 0);
        const bool no_work = st.proj_calls == 0 && st.pkt_calls == 0 && st.merge_calls == 0 &&
            st.hybrid_calls == 0 && st.inner_rounds == 0;
        if (gated_arm()) {
            CHECK(gated_ok, "terminal suffix=%u statuses/entries %u/%u/%u %u/%u/%u", suffix,
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
            CHECK(no_work, "terminal suffix=%u extra work", suffix);
        } else {
            CHECK(st.entries[0] > 0 || st.status[0] != st.status[2],
                  "terminal orig unexpectedly clean status=%u/%u/%u entries=%u/%u/%u",
                  st.status[0], st.status[1], st.status[2], st.entries[0], st.entries[1],
                  st.entries[2]);
        }
        report_case(suffix ? "terminal-refuse-def" : "terminal-refuse-eager", st, w, gated_ok,
                    no_work);
    }

    // Late local error after one admitted group (rank2 fails at the end of the group).
    for (unsigned suffix : {0u, 128u}) {
        ScenarioCfg c = base_cfg(2, 2, 0);
        c.suffix_limit = suffix;
        Replay rp;
        rp.init(c);
        rp.gate.enabled = true;
        StepInput in = mk_step(2, -1);
        in.late_error_rank2 = true;
        StepStats st{};
        double w = 0;
        rp.step(in, st, &w);
        if (gated_arm()) {
            CHECK(st.status[0] == 9 && st.status[1] == 9 && st.status[2] == 9,
                  "late suffix=%u status %u/%u/%u", suffix, st.status[0], st.status[1],
                  st.status[2]);
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 1,
                  "late suffix=%u entries %u/%u/%u", suffix, st.entries[0], st.entries[1],
                  st.entries[2]);
            CHECK(st.proj_calls == 3 && st.pkt_calls == 3 && st.merge_calls == 3 &&
                      st.hybrid_calls == 3,
                  "late suffix=%u group work proj=%u pkt=%u merge=%u hyb=%u", suffix,
                  st.proj_calls, st.pkt_calls, st.merge_calls, st.hybrid_calls);
            CHECK(st.callbacks == 0 && st.emitted[0].empty() && st.emitted[1].empty() &&
                      st.emitted[2].empty(),
                  "late suffix=%u partial disposition callbacks=%u", suffix, st.callbacks);
            for (int r = 0; r < 3; ++r)
                CHECK(st.terms[r].size() == 2 && st.terms[r][0] == 4 && st.terms[r][1] == 4,
                      "late suffix=%u rank %d terms", suffix, r);
            const unsigned want_rounds = (g_arm == "mb4" ? 3u : 2u) + (suffix ? 1u : 0u);
            CHECK(st.gate_rounds == want_rounds, "late suffix=%u gate_rounds=%u want=%u",
                  suffix, st.gate_rounds, want_rounds);
        } else {
            CHECK(!(st.status[0] == st.status[1] && st.status[1] == st.status[2]),
                  "late orig status equal %u/%u/%u", st.status[0], st.status[1], st.status[2]);
            CHECK(st.entries[0] == 1 && st.entries[1] == 1 && st.entries[2] == 1,
                  "late orig entries %u/%u/%u", st.entries[0], st.entries[1], st.entries[2]);
            CHECK(st.callbacks > 0, "late orig no partial commit");
        }
        report_case(suffix ? "late-error-def" : "late-error-eager", st, w,
                    gated_arm() ? st.status[0] == 9 : true, st.proj_calls == 0);
    }
}

#ifdef D269_GATE
static void init_direct_fixture(Fixture &f, GateWire &w, int rank, double timeout_ms) {
    f = Fixture{};
    w.timeout_ms = timeout_ms;
    f.cfg.rank = rank;
    f.wire = &w;
    f.w.dspine2 = true;
    f.w.head_rows = 43093;
    f.w.head_off = uint32_t(rank) * 43093u;
    f.fabric.connected = true;
    f.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(uintptr_t(1));
    f.fabric.peer_link[0] = 1; f.fabric.peer_link[1] = 0; f.fabric.peer_link[2] = 0;
    f.adaptive = true;
    f.suffix_limit = 128; f.suffix_min = 4;
    f.dspine2_k = kDspine2Block; f.spec_multi_k = 2; f.spec_max_active = 3;
    f.dspine2_min_cum_prob = 0.30f;
    f.rdma_zero_copy = true; f.tier1_fusions = false; f.pipe = nullptr;
}

static void direct_gate_controls() {
    // Terminal error precedence: sorted smallest nonzero wins over record mismatch.
    {
        GateWire w;
        std::array<Fixture, 3> f;
        std::array<Dspine2GroupGate, 3> g;
        for (int r = 0; r < 3; ++r) { init_direct_fixture(f[r], w, r, 25.0); g[r].step = 9; g[r].phase = 1; }
        std::array<hm_engine_status_t, 3> st{};
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            st[r] = dspine2_group_close(f[r], g[r], r == 1 ? HM_ENGINE_E_CAPACITY : HM_ENGINE_OK);
        });
        CHECK(st[0] == HM_ENGINE_E_CAPACITY && st[1] == HM_ENGINE_E_CAPACITY &&
                  st[2] == HM_ENGINE_E_CAPACITY,
              "direct terminal precedence %u/%u/%u", unsigned(st[0]), unsigned(st[1]),
              unsigned(st[2]));
        CHECK(g[0].rounds == 1 && g[1].rounds == 1 && g[2].rounds == 1,
              "direct terminal rounds %u/%u/%u", g[0].rounds, g[1].rounds, g[2].rounds);
        std::printf("direct-gate terminal-error-precedence status=%u/%u/%u rounds=%u\n",
                    unsigned(st[0]), unsigned(st[1]), unsigned(st[2]), g[0].rounds);
    }
    // Kind mismatch (one rank group record, two terminal records, all status OK) -> 9.
    {
        GateWire w;
        std::array<Fixture, 3> f;
        std::array<Dspine2GroupGate, 3> g;
        SeqState seq{};
        seq.seq_id = 1; seq.slot = 0; seq.processed = 16; seq.emitted = 1;
        seq.sp.temperature = 0.f; seq.sp.top_p = 1.f; seq.sp.max_tokens = 8192;
        seq.sp.flags = 1;
        Dspine2GateSlot slot{&seq, 1, 77, 0, 16, false, false, 0};
        for (int r = 0; r < 3; ++r) {
            init_direct_fixture(f[r], w, r, 25.0);
            f[r].slot_seq.push_back(&seq);
            g[r].step = 9; g[r].phase = 0;
        }
        std::array<hm_engine_status_t, 3> st{};
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            if (r == 2)
                st[r] = dspine2_group_admit(f[r], g[r], {&slot, 1}, 1, true, 1, nullptr, false,
                                            HM_ENGINE_OK);
            else
                st[r] = dspine2_group_close(f[r], g[r], HM_ENGINE_OK);
        });
        CHECK(st[0] == HM_ENGINE_E_PROTOCOL && st[1] == HM_ENGINE_E_PROTOCOL &&
                  st[2] == HM_ENGINE_E_PROTOCOL,
              "direct kind mismatch %u/%u/%u", unsigned(st[0]), unsigned(st[1]), unsigned(st[2]));
        std::printf("direct-gate kind-mismatch status=%u/%u/%u\n", unsigned(st[0]),
                    unsigned(st[1]), unsigned(st[2]));
    }
    // Retained timeout: one absent rank; present ranks fail after configured timeout.
    {
        GateWire w;
        std::array<Fixture, 3> f;
        std::array<Dspine2GroupGate, 3> g;
        for (int r = 0; r < 3; ++r) { init_direct_fixture(f[r], w, r, 5.0); g[r].step = 9; g[r].phase = 1; }
        std::array<hm_engine_status_t, 3> st{HM_ENGINE_OK, HM_ENGINE_OK, HM_ENGINE_OK};
        double t0 = now_ns();
        run_ranks({FE_TONEAREST, FE_TONEAREST, FE_TONEAREST}, [&](int r) {
            if (r < 2) st[r] = dspine2_group_close(f[r], g[r], HM_ENGINE_OK);
        });
        double dt = now_ns() - t0;
        CHECK(st[0] == HM_ENGINE_E_RDMA && st[1] == HM_ENGINE_E_RDMA && st[2] == HM_ENGINE_OK,
              "direct timeout status %u/%u/%u", unsigned(st[0]), unsigned(st[1]), unsigned(st[2]));
        CHECK(w.ag_timeouts[0] + w.ag_timeouts[1] + w.ginl_timeouts[0] + w.ginl_timeouts[1] >= 2,
              "direct timeout count");
        CHECK(dt < 200e6, "direct timeout wall %.0fus", dt * 1e-3);
        std::printf("direct-gate timeout status=%u/%u/%u wall=%.0fus to=%llu\n", unsigned(st[0]),
                    unsigned(st[1]), unsigned(st[2]), dt * 1e-3,
                    (unsigned long long)(w.ag_timeouts[0] + w.ag_timeouts[1] +
                                         w.ginl_timeouts[0] + w.ginl_timeouts[1]));
    }
}
#endif

int main(int argc, char **argv) {
    g_arm = argc > 1 ? argv[1] : "new";
    std::printf("d269 integrated decode caller replay arm=%s {g++/clang, CPU host mock only}\n",
                g_arm.c_str());
    std::printf("V=Y21 candidate merge+selectors ; base=v8 unordered ; H callback/task track\n");

    selector_and_plan_controls();
    merge_parity();
    orig_all_rounds();
    out_of_order();
    missing_rank();
    callback_controls();
    extra_controls();
#ifdef D269_GATE
    direct_gate_controls();
#endif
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
    std::printf("d269_metrics: arm=%s steps=%u gate_rounds=%u gate_bytes_total=%zu "
                "gate_bytes_r0=%zu gate_timeouts=%u hybrid_rounds=%u hybrid_bytes_total=%zu "
                "hybrid_bytes_r0=%zu hybrid_timeouts=%u proj_calls=%u pkt_calls=%u "
                "merge_calls=%u hybrid_calls=%u gate_ns_total3=%.0f hybrid_ns_total3=%.0f\n",
                g_arm.c_str(), acc_total_steps, acc_summary.gate_rounds, acc_summary.gate_bytes,
                acc_summary.gate_bytes_r[0], acc_summary.gate_timeouts, acc_summary.hybrid_rounds,
                acc_summary.hybrid_bytes, acc_summary.hybrid_bytes_r[0],
                acc_summary.hybrid_timeouts, acc_summary.proj_calls, acc_summary.pkt_calls,
                acc_summary.merge_calls, acc_summary.hybrid_calls,
                acc_summary.gate_ns_r[0] + acc_summary.gate_ns_r[1] + acc_summary.gate_ns_r[2],
                acc_summary.hybrid_ns_r[0] + acc_summary.hybrid_ns_r[1] + acc_summary.hybrid_ns_r[2]);
    std::printf("unknown/unmeasured: device target GEMM+attn+MoE+head kernels, target logit "
                "readback/exchange, RDMA wire latency, block/BF16 layout, comp_state float "
                "arithmetic, NVMe/Engram IO, HIP launch/sync, tokenizer+client receipt, "
                "cancel/resume races, sampled law variance, long ctx>window prefix\n");
    std::printf("digest=%016llx checks=%d failures=%d\n", (unsigned long long)g_digest, g_checks,
                g_fails);
    return g_fails ? 1 : 0;
}
