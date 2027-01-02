// D292: drive D270 held-out acceptance outcomes through the source-bound D268
// three-rank replay at equal completed tasks. Host CPU L3 only; no model rates.
#include "caller.hpp"
#include "adapter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace hmrt;
using namespace hmrt::d225;

#ifndef D314_FWD
#define D314_FWD 0
#endif
static constexpr uint64_t kD314Gamma = 0x9e3779b97f4a7c15ULL;
static constexpr uint64_t kD314Salt = 0xD1B54A32D192ED03ULL;
static uint64_t d314_spec_mix(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static int g_checks = 0, g_fails = 0;
static uint64_t g_o_checks = 0, g_o_fails = 0;
#define OCHECK(c, ...)                                                                             \
    do {                                                                                           \
        ++g_o_checks;                                                                              \
        if (!(c)) {                                                                                \
            ++g_o_fails;                                                                           \
            std::printf("OBSFAIL %d: ", __LINE__);                                                 \
            std::printf(__VA_ARGS__);                                                              \
            std::printf("\n");                                                                     \
        }                                                                                          \
    } while (0)
static uint64_t g_digest = 1469598103934665603ULL;
static void dig_bytes(const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) { g_digest ^= b[i]; g_digest *= 1099511628211ULL; }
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

static constexpr uint32_t kStopTokens = 128;
static constexpr uint32_t kSlots = 3;
static constexpr uint32_t kPromptN = 16;

struct TaskSpec {
    std::string fam;
    uint64_t seed = 0;
    uint32_t idx = 0;
    uint64_t base_step = 0;
    std::vector<uint32_t> prompt;
};
struct SimStep {
    uint32_t rows = 1;
    uint32_t visited = 1;
    int miss = -1; // draft index, -1 = no rejection
    bool suffix_hit = false;
};
struct SimSum {
    uint32_t steps = 0, rows = 0, committed = 0, early = 0, late = 0, all_accept = 0,
             suffix_hits = 0;
};

static const std::array<const char *, 3> kFamOrder = {"edit", "code", "reason"};
static const std::array<d270::Family, 3> kFamEnum = {
    d270::Family::Edit, d270::Family::Code, d270::Family::Reason};
static const std::array<uint64_t, 3> kFamSeed = {500000ULL, 510000ULL, 520000ULL};
static const std::array<const char *, 6> kArmOrder = {"ord", "suffix", "k2", "k3", "tc2", "tc3"};
static const std::array<d270::Arm, 6> kArmEnum = {
    d270::Arm::Ord, d270::Arm::Suffix, d270::Arm::K2, d270::Arm::K3,
    d270::Arm::TC2, d270::Arm::TC3};

static double p_of_law(const d270::RowLaw &r, uint32_t tok) {
    for (uint32_t i = 0; i < d270::SUP; ++i)
        if (r.ids[i] == tok) return r.p[i];
    return 0.0;
}
static uint32_t draw_from_p(const d270::RowLaw &r, Rng &rng) {
    double total = 0.0;
    for (uint32_t i = 0; i < d270::SUP; ++i) total += r.p[i];
    double u = rng.uniform01() * total, acc = 0.0;
    for (uint32_t i = 0; i < d270::SUP; ++i) {
        acc += r.p[i];
        if (u < acc) return r.ids[i];
    }
    return r.ids[d270::SUP - 1];
}
static uint64_t lossless_key(uint64_t seed, uint64_t S, uint32_t seq, uint32_t emit) {
    return d270::mix(seed ^ (S * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq) << 32) ^
                     uint64_t(emit) ^ 0xD1B54A32D192ED03ULL);
}

// ---------------- D270 frozen schedule generator (freeze mode only) ----------------
static std::vector<uint32_t> task_prompt(const d270::TaskCtx &t, uint64_t seed) {
    std::vector<uint32_t> p(kPromptN);
    for (uint32_t i = 0; i < kPromptN; ++i)
        p[i] = t.pal[d270::mix(seed ^ (0x70726F6DULL + i)) % 16u];
    return p;
}

static std::vector<SimStep> simulate_schedule(const TaskSpec &task, d270::Arm arm) {
    d270::TaskCtx t = d270::make_task(
        kFamEnum[std::find(kFamOrder.begin(), kFamOrder.end(), task.fam) - kFamOrder.begin()],
        task.seed);
    TokenHistory hist;
    hist.append(0, true); // D270 make_task_state scratch allocation
    for (uint32_t tok : task.prompt) hist.append(tok, true);
    uint32_t prev = task.prompt.back();
    uint32_t emitted = 0;
    std::vector<SimStep> out;
    while (emitted < kStopTokens) {
        const uint32_t e0 = emitted;
        const uint64_t S = task.base_step + e0;
        const uint32_t cap = std::min<uint32_t>(d270::arm_rows(arm), kStopTokens - e0);
        SimStep ss;
        std::vector<uint32_t> em;
        if (arm == d270::Arm::Ord) {
            const d270::RowLaw law = d270::make_row(t, e0, prev);
            em.push_back(d270::sample_row(law, t.seed, S, 1, e0));
            ss.rows = 1;
            ss.visited = 1;
        } else if (arm == d270::Arm::Suffix) {
            uint32_t buf[512]{};
            const uint32_t n = cap > 1 ? ngram_draft(hist, buf, 128, 4) : 0;
            if (n >= 4) {
                const uint32_t k = std::min<uint32_t>(n, cap - 1);
                ss.suffix_hit = true;
                ss.rows = k + 1;
                for (uint32_t i = 0; i <= k; ++i) {
                    const uint32_t pv = i ? buf[i - 1] : prev;
                    const d270::RowLaw law = d270::make_row(t, e0 + i, pv);
                    const uint32_t y = d270::sample_row(law, t.seed, S + i, 1, e0 + i);
                    em.push_back(y);
                    if (i == k) break;
                    if (y != buf[i]) { ss.miss = int(i); break; }
                }
                ss.visited = uint32_t(em.size());
            } else {
                const d270::RowLaw law = d270::make_row(t, e0, prev);
                em.push_back(d270::sample_row(law, t.seed, S, 1, e0));
                ss.rows = 1;
                ss.visited = 1;
            }
        } else {
            const uint32_t k_nom = (arm == d270::Arm::K2 || arm == d270::Arm::TC2) ? 2u : 3u;
            const uint32_t k = cap > 1 ? std::min<uint32_t>(k_nom, cap - 1) : 0u;
            if (k == 0) {
                const d270::RowLaw law = d270::make_row(t, e0, prev);
                em.push_back(d270::sample_row(law, t.seed, S, 1, e0));
                ss.rows = 1;
            } else {
                const d270::ChainProp cp = d270::build_chain(
                    t, arm, e0, prev, k, d270::h64(t.seed ^ 0x570BULL, S), 1);
                ss.rows = k + 1;
                d270::RowLaw law[d270::MAXD + 1]{};
                for (uint32_t r = 0; r <= k; ++r)
                    law[r] = d270::make_row(t, e0 + r, r ? cp.draft[r - 1] : prev);
                for (uint32_t r = 0; r <= k; ++r) {
                    Rng vr(lossless_key(t.seed, S + r, 1, e0 + r));
                    if (r == k) {
                        em.push_back(draw_from_p(law[r], vr));
                        break;
                    }
                    const double u = vr.uniform01();
                    const uint32_t d = cp.draft[r];
                    const double qd = d270::q_of(cp.q[r], d);
                    const double pd = p_of_law(law[r], d);
                    if (u * qd < pd) { em.push_back(d); continue; }
                    double rv[d270::SUP], z = 0.0;
                    for (uint32_t i = 0; i < d270::SUP; ++i) {
                        const double qi = d270::q_of(cp.q[r], law[r].ids[i]);
                        const double tval = law[r].p[i] - qi;
                        rv[i] = tval > 0.0 ? tval : 0.0;
                        z += rv[i];
                    }
                    if (!(z > 0.0)) { rv[0] += 1e-12; z += 1e-12; }
                    const double uu = vr.uniform01() * z;
                    double acc = 0.0;
                    uint32_t y = law[r].ids[d270::SUP - 1];
                    for (uint32_t i = 0; i < d270::SUP; ++i) {
                        acc += rv[i];
                        if (uu < acc) { y = law[r].ids[i]; break; }
                    }
                    em.push_back(y);
                    ss.miss = int(r);
                    break;
                }
            }
            ss.visited = uint32_t(em.size());
        }
        for (uint32_t y : em) { hist.append(y, true); prev = y; ++emitted; }
        out.push_back(ss);
    }
    return out;
}

static SimSum summarize(const std::vector<SimStep> &s) {
    SimSum u;
    u.steps = uint32_t(s.size());
    for (const auto &x : s) {
        u.rows += x.rows;
        u.committed += x.visited;
        u.all_accept += x.miss < 0 ? 1u : 0u;
        if (x.suffix_hit) ++u.suffix_hits;
        if (x.miss == 0) ++u.early;
        if (x.miss >= 0 && x.rows >= 2 && uint32_t(x.miss + 1) == x.rows - 1) ++u.late;
    }
    return u;
}

static int freeze_main(const char *out_path) {
    std::ofstream f(out_path);
    if (!f) { std::fprintf(stderr, "cannot write %s\n", out_path); return 2; }
    f << "# D292_FROZEN_V1 tasks=edit,code,reason stop=" << kStopTokens
      << " slots=" << kSlots << " arms=ord,suffix,k2,k3,tc2,tc3\n";
    for (size_t fi = 0; fi < kFamOrder.size(); ++fi) {
        TaskSpec task;
        task.fam = kFamOrder[fi];
        task.seed = kFamSeed[fi];
        task.idx = 0;
        task.base_step = 1000ULL + uint64_t(task.idx) * 100000ULL +
                         (task.seed % 7919ULL) * 31ULL;
        const d270::TaskCtx ctx = d270::make_task(kFamEnum[fi], task.seed);
        task.prompt = task_prompt(ctx, task.seed);
        f << "TASK " << task.fam << " " << task.seed << " " << task.idx << " "
          << task.base_step;
        for (uint32_t tok : task.prompt) f << " " << tok;
        f << "\n";
        for (size_t ai = 0; ai < kArmOrder.size(); ++ai) {
            const auto sched = simulate_schedule(task, kArmEnum[ai]);
            const SimSum sm = summarize(sched);
            if (sm.committed != kStopTokens) {
                std::fprintf(stderr, "freeze committed %u task %s arm %s\n", sm.committed,
                             task.fam.c_str(), kArmOrder[ai]);
                return 3;
            }
            for (size_t si = 0; si < sched.size(); ++si) {
                const auto &s = sched[si];
                f << "S " << task.fam << " " << kArmOrder[ai] << " " << si << " " << s.rows
                  << " " << s.visited << " " << s.miss << " " << (s.suffix_hit ? 1 : 0) << "\n";
            }
            f << "SUM " << task.fam << " " << kArmOrder[ai] << " " << sm.steps << " "
              << sm.rows << " " << sm.committed << " " << sm.early << " " << sm.late << " "
              << sm.all_accept << " " << sm.suffix_hits << "\n";
        }
    }
    f.flush();
    if (!f) return 2;
    std::printf("FREEZE wrote %s tasks=%zu arms=%zu stop=%u\n", out_path, kFamOrder.size(),
                kArmOrder.size(), kStopTokens);
    return 0;
}

// ---------------- custom seed (D268 seed_slot_state with frozen prompt history) ----------
static void seed_custom_slot(EngineState &es, unsigned si, const ScenarioCfg &cfg,
                             const std::vector<uint32_t> &hist) {
    if (hist.size() < 2) std::abort();
    const uint32_t P0 = uint32_t(hist.size() - 1);
    SlotState &sl = es.slots[si];
    sl = SlotState{};
    SeqState &s = sl.seq;
    s.seq_id = si + 1;
    s.slot = int(si);
    s.active = true;
    s.processed = P0;
    s.emitted = 0;
    s.sp.temperature = cfg.mode == 0 ? 0.f : cfg.temp;
    s.sp.top_p = cfg.mode == 1 ? cfg.top_p : 1.f;
    s.sp.top_k = cfg.top_k;
    s.sp.seed = cfg.seeds.empty() ? (0x1234ULL + uint64_t(si) * 977u) : cfg.seeds[si];
    s.sp.max_tokens = cfg.max_tokens.empty() ? 8192u : cfg.max_tokens[si];
    s.sp.eos_token_id = cfg.eos_id;
    s.sp.flags = cfg.spec_enabled ? 1u : 0u;
    s.ema_accept = cfg.ema.empty() ? 3.f : cfg.ema[si];
    sl.ring.assign(size_t(kLayers) * kWindow, Row528{});
    sl.comp.assign(24576, 0);
    sl.pages.assign(kPageTableStride, UINT32_MAX);
    sl.eng[0] = sl.eng[1] = sl.eng[2] = -1;
    const bool index = cfg.suffix_limit != 0;
    for (uint32_t tok : hist) sl.seq.history.append(tok, index);
    sl.anchor = hist.back();
    const uint32_t last_lg = P0 ? (P0 - 1u) / kWindow : 0u;
    for (uint32_t lg = 0; lg <= last_lg; ++lg) {
        sl.pages[lg] = acquire_page(es);
        sl.page_rec[lg].fill(0);
    }
    const uint32_t start = P0 > uint32_t(kWindow) ? P0 - uint32_t(kWindow) : 0u;
    for (uint32_t p = start; p < P0; ++p) {
        const uint32_t tok = hist[p], win = p % kWindow;
        for (uint32_t layer = 0; layer < uint32_t(kLayers); ++layer)
            row_fill(sl.ring[size_t(layer) * kWindow + win], layer, p, tok, si + 1);
        sl.page_rec[p / kWindow][win] = tok;
        if (p + 4 >= P0) comp_write(sl, p, tok);
        if (p + 3 >= P0) eng_hist_step(sl.eng, int64_t(tok));
        sl.pred_pos = p;
        sl.pred_tok = tok;
        sl.pred_valid = true;
    }
    sl.tr = SeqTrack{};
    sl.tr.seq_id = si + 1;
    sl.tr.emitted_base = 0;
    sl.tr.next_index = 0;
    sl.tr.count = 0;
    sl.tr.max_tokens = s.sp.max_tokens;
}

static ScenarioCfg make_cfg(bool spec_enabled, bool adaptive, uint32_t dspine2_k,
                            uint32_t multi_k, uint32_t max_active, uint32_t suffix_limit,
                            float temp, float top_p) {
    ScenarioCfg c;
    c.S = kSlots;
    c.K = dspine2_k;
    c.mode = 1;
    c.spec_enabled = spec_enabled;
    c.selector = 0;
    c.temp = temp;
    c.top_p = top_p;
    c.top_k = 0;
    c.suffix_limit = suffix_limit;
    c.suffix_min = 4;
    c.dspine2_k = dspine2_k;
    c.multi_k = multi_k;
    c.max_active = max_active;
    c.min_cum_prob = 0.30f;
    c.adaptive = adaptive;
    c.ema.assign(kSlots, 3.f);
    c.max_tokens.assign(kSlots, kStopTokens);
    c.start_pos.assign(kSlots, 15u);
    c.seeds.resize(kSlots);
    for (unsigned i = 0; i < kSlots; ++i) c.seeds[i] = 0x1234ULL + uint64_t(i) * 977u;
    c.full_history = false;
    c.eos_id = 0;
    c.eos_m = -1;
    c.rounding = {FE_TONEAREST, FE_TONEAREST, FE_TONEAREST};
    return c;
}

static bool hist_equal(const TokenHistory &a, const TokenHistory &b) {
    return a.end == b.end && a.begin == b.begin && a.tokens == b.tokens &&
           a.previous == b.previous && a.latest == b.latest;
}

struct FirstDiff {
    bool set = false;
    std::string stage;
    size_t step = 0;
    unsigned slot = 0, r = 0;
};
struct KindObs {
    uint64_t n = 0, step_eq = 0, sed_o = 0, sed_n = 0, w1_o = 0, w1_n = 0;
    uint64_t draws1 = 0, tok_eq = 0, on_seed = 0, on_w1 = 0;
};
struct CaseObs {
    KindObs k[4];
    std::set<unsigned> widths;
    unsigned ds_max_k = 0;
    uint64_t draw_sig = 1469598103934665603ULL;
    uint64_t on_seed_tot = 0, on_w1_tot = 0;
    FirstDiff first_on, first_ser, first_drift;
};
static CaseObs g_obs;
static void obs_reset() { g_obs = CaseObs{}; }
static void obs_sig_bytes(uint64_t &h, const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
}
static void obs_step(size_t ti, unsigned rows, const ScenarioCfg &cfg, const StepStats &st) {
    if (st.plan_count_max) {
        if (st.plan_count_min) g_obs.widths.insert(st.plan_count_min);
        g_obs.widths.insert(st.plan_count_max);
    }
    g_obs.ds_max_k = std::max(g_obs.ds_max_k, st.max_k);
    for (const DrawEvent &de : st.draws[0]) {
        const unsigned si = de.slot_index;
        const uint32_t m = de.emitted;
        const bool vrow = de.verify_one_row;
        int kind = 0;
        if (vrow) kind = (de.r + 1 < rows) ? (de.accepted ? 1 : 2) : 3;
        uint64_t os, ns;
        if (vrow) {
            const uint64_t key = cfg.seeds[si] ^ (de.step_id * kD314Gamma) ^
                                 (uint64_t(de.seq_id) << 32) ^ uint64_t(m) ^ kD314Salt;
            os = d314_spec_mix(key);
            ns = fwd_mix64(key);
        } else {
            os = ns = filtered_rng(cfg.seeds[si], de.step_id, de.seq_id, m).state;
        }
        const uint64_t es = D314_FWD ? ns : os;
        OCHECK(de.seed == es, "seed formula ti=%zu slot=%u r=%u", ti, si, de.r);
        Rng po(os), pn(ns), pe(es);
        const uint64_t ow1 = po.next(), nw1 = pn.next(), ew1 = pe.next();
        OCHECK(de.w1 == ew1, "w1 formula ti=%zu slot=%u r=%u", ti, si, de.r);
        if (de.draws >= 2) {
            const uint64_t ow2 = po.next(), nw2 = pn.next(), ew2 = pe.next();
            (void)ow2; (void)nw2;
            OCHECK(de.w2 == ew2, "w2 formula ti=%zu slot=%u r=%u", ti, si, de.r);
        } else {
            OCHECK(de.w2 == 0, "w2 absent ti=%zu slot=%u r=%u", ti, si, de.r);
        }
        const uint32_t want_draws = (vrow && de.r + 1 < rows && !de.accepted) ? 2u : 1u;
        OCHECK(de.draws == want_draws, "draws ti=%zu slot=%u r=%u got=%u want=%u", ti, si,
               de.r, unsigned(de.draws), want_draws);
        const uint32_t tgt = true_token(de.seq_id, m, -1, cfg.eos_id);
        OCHECK(de.token == tgt, "token target ti=%zu slot=%u r=%u", ti, si, de.r);
        const uint32_t ser_step = 2u + m;
        const uint64_t ser_seed = filtered_rng(cfg.seeds[si], ser_step, de.seq_id, m).state;
        const uint64_t ser_w1 = Rng(ser_seed).next();
        const bool step_eq = de.step_id == ser_step;
        const bool sed_o = os == ser_seed, sed_n = ns == ser_seed;
        const bool w1_o = ow1 == ser_w1, w1_n = nw1 == ser_w1;
        KindObs &k = g_obs.k[kind];
        ++k.n;
        k.step_eq += step_eq;
        k.sed_o += sed_o; k.sed_n += sed_n;
        k.w1_o += w1_o; k.w1_n += w1_n;
        k.draws1 += de.draws == 1;
        k.tok_eq += de.token == tgt;
        if (os != ns) ++k.on_seed;
        if (ow1 != nw1) ++k.on_w1;
        g_obs.on_seed_tot += os != ns;
        g_obs.on_w1_tot += ow1 != nw1;
        obs_sig_bytes(g_obs.draw_sig, &de.seed, 8);
        obs_sig_bytes(g_obs.draw_sig, &de.w1, 8);
        obs_sig_bytes(g_obs.draw_sig, &de.w2, 8);
        obs_sig_bytes(g_obs.draw_sig, &de.draws, 1);
        if (!g_obs.first_on.set && (os != ns || ow1 != nw1)) {
            g_obs.first_on = {true, vrow ? "verify_mix64(seed,w1)" : "other", ti, si, de.r};
        }
        if (!g_obs.first_drift.set && !step_eq) {
            g_obs.first_drift = {true, "phys_step<serial", ti, si, de.r};
        }
        if (!g_obs.first_ser.set) {
            std::string stage;
            if (es != ser_seed)
                stage = (de.step_id == ser_step) ? "row0_mixer" : "step_drift+seed";
            else if (ew1 != ser_w1) stage = "w1";
            else if (de.draws != 1) stage = "draws";
            else if (de.token != tgt) stage = "token";
            if (!stage.empty())
                g_obs.first_ser = {true, stage, ti, si, de.r};
        }
    }
}

static double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double r = q * double(v.size() - 1);
    size_t lo = size_t(std::floor(r)), hi = size_t(std::ceil(r));
    if (lo == hi) return v[lo];
    return v[lo] + (v[hi] - v[lo]) * (r - double(lo));
}

struct Agg {
    std::string fam, arm;
    unsigned steps = 0, tokens = 0, callbacks = 0, rows = 0, drafts_offered = 0;
    unsigned rb_slots = 0, rb_rows = 0, ring_rows = 0, comp_rep = 0, pages_rel = 0;
    unsigned verify_calls = 0, draw_events = 0, gate_rounds = 0, gate_timeouts = 0;
    unsigned inner_rounds = 0, inner_mismatch = 0;
    unsigned miss_steps = 0, early = 0, late = 0, suffix_hits = 0;
    uint64_t packet = 0, trim = 0, plan_wire = 0, gate_bytes = 0, inner_bytes = 0;
    uint64_t journal = 0, ring = 0, comp = 0;
    double wall_ns = 0, prop_ns = 0, verify_ns = 0, rollback_ns = 0, commit_ns = 0;
    double total_run_wall_ns = 0;
    std::vector<double> step_wall, first_ev, prop_to_first, prop_to_last, propose;
    CaseObs obs;
};

static Agg run_case(const TaskSpec &task, const std::string &arm, const ScenarioCfg &cfg,
                    const std::vector<SimStep> &sched, bool suffix_replay, bool expect_zero_gate) {
    Agg a;
    a.fam = task.fam;
    a.arm = arm;
    obs_reset();
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    for (int r = 0; r < 3; ++r) {
        rp.eng[r] = EngineState{};
        rp.eng[r].slots.resize(cfg.S);
        rp.eng[r].journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
        rp.eng[r].fx = Fixture{};
        for (unsigned si = 0; si < cfg.S; ++si) seed_custom_slot(rp.eng[r], si, cfg, task.prompt);
        rp.relink(r);
    }
    SerialModel ser;
    ser.cfg = cfg;
    ser.eng = EngineState{};
    ser.eng.slots.resize(cfg.S);
    ser.eng.journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
    for (unsigned si = 0; si < cfg.S; ++si) seed_custom_slot(ser.eng, si, cfg, task.prompt);
    // initial serial/replay equality
    for (unsigned si = 0; si < cfg.S; ++si) {
        CHECK(rp.state_hash(rp.eng[0].slots[si]) == rp.state_hash(ser.eng.slots[si]),
              "%s/%s initial slot %u != serial", task.fam.c_str(), arm.c_str(), si);
        CHECK(rp.state_hash(rp.eng[0].slots[si]) == rp.state_hash(rp.eng[1].slots[si]) &&
                  rp.state_hash(rp.eng[0].slots[si]) == rp.state_hash(rp.eng[2].slots[si]),
              "%s/%s initial slot %u rank diverge", task.fam.c_str(), arm.c_str(), si);
    }
    std::vector<uint32_t> before(cfg.S, 0);
    const double case_t0 = now_ns();
    for (size_t ti = 0; ti < sched.size(); ++ti) {
        const SimStep &ss = sched[ti];
        StepInput in;
        in.propose_step = ti + 1;
        in.plan_step = ti + 2;
        const bool use_np = suffix_replay && !ss.suffix_hit;
        in.no_propose = use_np;
        if (use_np || ss.miss < 0) in.miss_rel.assign(cfg.S, -1);
        else in.miss_rel.assign(cfg.S, ss.miss);
        if (ss.miss >= 0) {
            CHECK(uint32_t(ss.miss + 1) == ss.visited && ss.visited < ss.rows,
                  "%s/%s step %zu bad frozen miss/visited %d/%u/%u", task.fam.c_str(),
                  arm.c_str(), ti, ss.miss, ss.visited, ss.rows);
        }
        StepStats st{};
        double wall = 0.0;
        rp.step(in, st, &wall);
        obs_step(ti, ss.rows, cfg, st);
        ++a.steps;
        a.wall_ns += wall;
        double prop_max = 0.0;
        for (int r = 0; r < 3; ++r) prop_max = std::max(prop_max, st.per_ns[r][ST_PROPOSE]);
        a.prop_ns += prop_max;
        a.verify_ns += st.per_ns[0][ST_VERIFY];
        a.rollback_ns += st.per_ns[0][ST_ROLLBACK];
        a.commit_ns += st.per_ns[0][ST_COMMIT_CB];
        a.step_wall.push_back(wall);
        a.propose.push_back(prop_max);
        if (!st.event_ns[0].empty()) {
            const double first = st.first_event_ns[0];
            const double last = st.event_ns[0].back();
            a.first_ev.push_back(first);
            a.prop_to_first.push_back(first - prop_max);
            a.prop_to_last.push_back(last - prop_max);
        }
        CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
              "%s/%s step %zu status %u/%u/%u", task.fam.c_str(), arm.c_str(), ti,
              st.status[0], st.status[1], st.status[2]);
        CHECK(st.inner_mismatch == 0 && st.gate_timeouts == 0,
              "%s/%s step %zu inner=%u gate_timeouts=%u", task.fam.c_str(), arm.c_str(), ti,
              st.inner_mismatch, st.gate_timeouts);
        CHECK(st.events[0] == st.events[1] && st.events[1] == st.events[2],
              "%s/%s step %zu events rank diverge", task.fam.c_str(), arm.c_str(), ti);
        CHECK(st.emitted[0] == st.emitted[1] && st.emitted[1] == st.emitted[2],
              "%s/%s step %zu emitted rank diverge", task.fam.c_str(), arm.c_str(), ti);
        CHECK(st.terms[0] == st.terms[1] && st.terms[1] == st.terms[2],
              "%s/%s step %zu terms rank diverge", task.fam.c_str(), arm.c_str(), ti);
        CHECK(st.emitted[0].size() == cfg.S, "%s/%s step %zu emitted slots %zu",
              task.fam.c_str(), arm.c_str(), ti, st.emitted[0].size());
        CHECK(st.plan_rows == cfg.S * ss.rows, "%s/%s step %zu plan_rows %u want %u",
              task.fam.c_str(), arm.c_str(), ti, st.plan_rows, cfg.S * ss.rows);
        const unsigned want_sv = ss.rows > 1 ? 1u : 0u;
        CHECK(st.plan_spec_verify == want_sv, "%s/%s step %zu spec_verify %u want %u",
              task.fam.c_str(), arm.c_str(), ti, st.plan_spec_verify, want_sv);
        const unsigned rej = ss.rows - ss.visited;
        CHECK(st.rollback_rows == cfg.S * rej, "%s/%s step %zu rb_rows %u want %u",
              task.fam.c_str(), arm.c_str(), ti, st.rollback_rows, cfg.S * rej);
        CHECK(st.rollback_slots == (rej ? cfg.S : 0u), "%s/%s step %zu rb_slots %u want %u",
              task.fam.c_str(), arm.c_str(), ti, st.rollback_slots, rej ? cfg.S : 0u);
        CHECK(st.ring_restore_rows == cfg.S * std::min<unsigned>(rej, kWindow),
              "%s/%s step %zu ring_rows %u want %u", task.fam.c_str(), arm.c_str(), ti,
              st.ring_restore_rows, cfg.S * std::min<unsigned>(rej, kWindow));
        CHECK(st.comp_replays == (rej ? cfg.S : 0u), "%s/%s step %zu comp_replays %u want %u",
              task.fam.c_str(), arm.c_str(), ti, st.comp_replays, rej ? cfg.S : 0u);
        const unsigned want_v1 = ss.rows > 1 ? cfg.S * ss.visited : 0u;
        CHECK(st.verify_one_row_calls == want_v1, "%s/%s step %zu v1row %u want %u",
              task.fam.c_str(), arm.c_str(), ti, st.verify_one_row_calls, want_v1);
        CHECK(st.callbacks == cfg.S * ss.visited, "%s/%s step %zu callbacks %u want %u",
              task.fam.c_str(), arm.c_str(), ti, st.callbacks, cfg.S * ss.visited);
        CHECK(st.draws[0] == st.draws[1] && st.draws[1] == st.draws[2],
              "%s/%s step %zu draws rank diverge", task.fam.c_str(), arm.c_str(), ti);
        CHECK(st.draws[0].size() == cfg.S * ss.visited, "%s/%s step %zu draws %zu want %u",
              task.fam.c_str(), arm.c_str(), ti, st.draws[0].size(), cfg.S * ss.visited);
        // consumed index: per slot r = 0..visited-1 in slot order
        {
            size_t di = 0;
            for (unsigned si = 0; si < cfg.S; ++si) {
                for (unsigned r = 0; r < ss.visited; ++r) {
                    if (di >= st.draws[0].size()) break;
                    const DrawEvent &de = st.draws[0][di++];
                    CHECK(de.slot_index == si && de.r == r && de.emitted == before[si] + r &&
                              de.verify_one_row == (ss.rows > 1),
                          "%s/%s step %zu draw idx slot=%u r=%u want slot=%u r=%u v1=%d",
                          task.fam.c_str(), arm.c_str(), ti, de.slot_index, de.r, si, r,
                          int(ss.rows > 1));
                }
            }
        }
        // rank plan offered work (slot0 replicated across slots)
        const unsigned offer_slot0 = st.offer0[0];
        a.drafts_offered += offer_slot0 * cfg.S;
        std::vector<HexEvent> exp_events;
        for (unsigned si = 0; si < cfg.S; ++si) {
            const auto &toks = st.emitted[0][si];
            CHECK(toks.size() == ss.visited, "%s/%s step %zu slot %u emitted %zu want %u",
                  task.fam.c_str(), arm.c_str(), ti, si, toks.size(), ss.visited);
            for (uint32_t k = 0; k < toks.size(); ++k) {
                const uint32_t m = before[si] + k;
                const uint32_t want = true_token(si + 1, m, -1, cfg.eos_id);
                CHECK(toks[k] == want, "%s/%s step %zu slot %u tok %u want T(%u)=%u",
                      task.fam.c_str(), arm.c_str(), ti, si, toks[k], m, want);
                HexEvent ev;
                ev.step_id = ti + 2;
                ev.seq_id = si + 1;
                ev.index = m;
                ev.flags = (m == 0 ? 1u : 0u);
                ev.slot_index = si;
                ev.token_id = toks[k];
                exp_events.push_back(ev);
                ser.emit_one(int(si), toks[k]);
            }
            before[si] += uint32_t(toks.size());
        }
        CHECK(st.events[0] == exp_events, "%s/%s step %zu callback events mismatch",
              task.fam.c_str(), arm.c_str(), ti);
        const bool final_step = (ti + 1 == sched.size());
        std::vector<int> want_terms(cfg.S, final_step ? 2 : 0);
        CHECK(st.terms[0] == want_terms, "%s/%s step %zu terms mismatch", task.fam.c_str(),
              arm.c_str(), ti);
        // per-step state vs serial/ranks
        for (unsigned si = 0; si < cfg.S; ++si) {
            const uint64_t h0 = rp.state_hash(rp.eng[0].slots[si]);
            const uint64_t hs = rp.state_hash(ser.eng.slots[si]);
            CHECK(h0 == hs, "%s/%s step %zu slot %u state != serial", task.fam.c_str(),
                  arm.c_str(), ti, si);
            CHECK(h0 == rp.state_hash(rp.eng[1].slots[si]) &&
                      h0 == rp.state_hash(rp.eng[2].slots[si]),
                  "%s/%s step %zu slot %u rank state diverge", task.fam.c_str(), arm.c_str(), ti,
                  si);
            CHECK(rp.eng[0].slots[si].stream == ser.eng.slots[si].stream,
                  "%s/%s step %zu slot %u stream != serial", task.fam.c_str(), arm.c_str(), ti,
                  si);
            CHECK(hist_equal(rp.eng[0].slots[si].seq.history, ser.eng.slots[si].seq.history),
                  "%s/%s step %zu slot %u history != serial", task.fam.c_str(), arm.c_str(), ti,
                  si);
        }
        a.rows += st.plan_rows;
        a.callbacks += st.callbacks;
        a.tokens += uint32_t(exp_events.size());
        a.rb_slots += st.rollback_slots;
        a.rb_rows += st.rollback_rows;
        a.ring_rows += st.ring_restore_rows;
        a.comp_rep += st.comp_replays;
        a.pages_rel += st.pages_released;
        a.verify_calls += st.verify_one_row_calls;
        a.draw_events += uint32_t(st.draws[0].size());
        a.gate_rounds += st.gate_rounds;
        a.inner_rounds += st.inner_rounds;
        a.packet += uint64_t(st.packet[0]) * 3u;
        a.trim += uint64_t(st.trim[0]) * 3u;
        a.plan_wire += st.plan_wire_bytes;
        a.gate_bytes += st.gate_bytes;
        a.inner_bytes += st.inner_bytes;
        a.journal += st.journal_bytes;
        a.ring += st.ring_bytes;
        a.comp += st.comp_bytes;
        if (ss.miss >= 0) ++a.miss_steps;
        if (ss.miss == 0) ++a.early;
        if (ss.miss >= 0 && ss.rows >= 2 && uint32_t(ss.miss + 1) == ss.rows - 1) ++a.late;
        if (ss.suffix_hit || rp.eng[0].slots[0].seq.suffix_hit) ++a.suffix_hits;
        if (expect_zero_gate && ss.rows > 1) {
            CHECK(st.gate_rounds == 1, "%s/%s step %zu gate_rounds %u want 1",
                  task.fam.c_str(), arm.c_str(), ti, st.gate_rounds);
        }
    }
    a.total_run_wall_ns = now_ns() - case_t0;
    for (unsigned si = 0; si < cfg.S; ++si) {
        CHECK(before[si] == kStopTokens, "%s/%s slot %u emitted %u want %u", task.fam.c_str(),
              arm.c_str(), si, before[si], kStopTokens);
        CHECK(rp.state_hash(rp.eng[0].slots[si]) == rp.state_hash(ser.eng.slots[si]),
              "%s/%s final slot %u state != serial", task.fam.c_str(), arm.c_str(), si);
        CHECK(rp.eng[0].slots[si].stream == ser.eng.slots[si].stream,
              "%s/%s final slot %u stream != serial", task.fam.c_str(), arm.c_str(), si);
        CHECK(hist_equal(rp.eng[0].slots[si].seq.history, ser.eng.slots[si].seq.history),
              "%s/%s final slot %u history != serial", task.fam.c_str(), arm.c_str(), si);
        CHECK(rp.eng[0].slots[si].term == 2, "%s/%s final slot %u term %d", task.fam.c_str(),
              arm.c_str(), si, rp.eng[0].slots[si].term);
    }
    CHECK(a.tokens == kSlots * kStopTokens, "%s/%s committed %u want %u", task.fam.c_str(),
          arm.c_str(), a.tokens, kSlots * kStopTokens);
    CHECK(a.callbacks == a.tokens, "%s/%s callbacks %u tokens %u", task.fam.c_str(), arm.c_str(),
          a.callbacks, a.tokens);
    dig_str(task.fam + "/" + arm);
    dig_u64(a.steps);
    dig_u64(a.tokens);
    for (unsigned si = 0; si < cfg.S; ++si) dig_u64(rp.state_hash(rp.eng[0].slots[si]));
    a.obs = g_obs;
    return a;
}

struct ParsedFrozen {
    std::map<std::string, TaskSpec> tasks;
    std::map<std::string, std::vector<SimStep>> sched; // key fam+"/"+arm
    std::map<std::string, SimSum> sum;
};
static std::string skey(const std::string &fam, const std::string &arm) {
    return fam + "/" + arm;
}
static bool parse_frozen(const char *path, ParsedFrozen &pf) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open frozen %s\n", path); return false; }
    std::string line;
    bool header = false;
    while (std::getline(f, line)) {
        if (line.rfind("# D292_FROZEN_V1", 0) == 0) { header = true; continue; }
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        std::string tag;
        is >> tag;
        if (tag == "D292_FROZEN_V1") { header = true; continue; }
        if (tag == "TASK") {
            TaskSpec t;
            is >> t.fam >> t.seed >> t.idx >> t.base_step;
            t.prompt.resize(kPromptN);
            for (uint32_t i = 0; i < kPromptN; ++i) is >> t.prompt[i];
            if (!is) return false;
            pf.tasks[t.fam] = t;
        } else if (tag == "S") {
            std::string fam, arm;
            uint32_t si = 0, rows = 0, vis = 0;
            int miss = -1, sh = 0;
            is >> fam >> arm >> si >> rows >> vis >> miss >> sh;
            if (!is) return false;
            pf.sched[skey(fam, arm)].push_back({rows, vis, miss, sh != 0});
        } else if (tag == "SUM") {
            std::string fam, arm;
            SimSum s;
            is >> fam >> arm >> s.steps >> s.rows >> s.committed >> s.early >> s.late >>
                s.all_accept >> s.suffix_hits;
            if (!is) return false;
            pf.sum[skey(fam, arm)] = s;
        } else {
            return false;
        }
    }
    return header;
}

static void print_timing(const Agg &a) {
    std::vector<double> p2f = a.prop_to_first;
    double avg_step = a.steps ? a.wall_ns / a.steps * 1e-3 : 0.0;
    double avg_prop = a.steps ? a.prop_ns / a.steps * 1e-3 : 0.0;
    double avg_ev = a.first_ev.empty()
                        ? 0.0
                        : std::accumulate(a.first_ev.begin(), a.first_ev.end(), 0.0) /
                              double(a.first_ev.size()) * 1e-3;
    double avg_p2f = p2f.empty() ? 0.0
                                 : std::accumulate(p2f.begin(), p2f.end(), 0.0) /
                                       double(p2f.size()) * 1e-3;
    double p99_p2f = pct(p2f, 0.99) * 1e-3;
    double p99_step = pct(a.step_wall, 0.99) * 1e-3;
    const uint32_t unused = a.rows >= a.tokens ? a.rows - a.tokens : 0;
    const uint32_t drafts_sched = a.rows >= a.steps * kSlots
                                      ? a.rows - a.steps * kSlots
                                      : 0;
    std::printf(
        "CASE %-6s %-6s steps=%4u tok=%3u cb=%3u rows=%4u unused=%3u offers=%4u dsched=%4u "
        "rb=%3u/%4u ring=%4u comp=%3u miss=%3u early=%u late=%u v1row=%4u draws=%4u "
        "gate=%3u/%5llu pkt=%9llu planB=%6llu jrnl=%8llu ringB=%8llu compB=%8llu "
        "wall_us=%8.1f step_us=%7.2f step99=%7.2f prop_us=%6.2f p2first_us=%7.2f p99=%7.2f "
        "first_ev_us=%7.2f run_us=%9.1f\n",
        a.fam.c_str(), a.arm.c_str(), a.steps, a.tokens, a.callbacks, a.rows, unused,
        a.drafts_offered, drafts_sched, a.rb_slots, a.rb_rows, a.ring_rows, a.comp_rep, a.miss_steps,
        a.early, a.late, a.verify_calls, a.draw_events, a.gate_rounds,
        (unsigned long long)a.gate_bytes, (unsigned long long)a.packet,
        (unsigned long long)a.plan_wire, (unsigned long long)a.journal,
        (unsigned long long)a.ring, (unsigned long long)a.comp, a.wall_ns * 1e-3, avg_step,
        p99_step, avg_prop, avg_p2f, p99_p2f, avg_ev, a.total_run_wall_ns * 1e-3);
}

static std::string widths_str(const CaseObs &o) {
    std::string s;
    for (unsigned w : o.widths) {
        if (!s.empty()) s += ",";
        s += std::to_string(w);
    }
    return s.empty() ? "-" : s;
}
static std::string first_str(const FirstDiff &d) {
    if (!d.set) return "none";
    return d.stage + "@" + std::to_string(d.step) + "/" + std::to_string(d.slot) + "/" +
           std::to_string(d.r);
}
static std::string kind_str(const char *nm, const KindObs &k) {
    return std::string(nm) + "=" + std::to_string(k.n) + "/" + std::to_string(k.step_eq) + "/" +
           std::to_string(k.sed_o) + "/" + std::to_string(k.sed_n) + "/" +
           std::to_string(k.w1_o) + "/" + std::to_string(k.w1_n) + "/" +
           std::to_string(k.draws1) + "/" + std::to_string(k.on_seed) + "+" +
           std::to_string(k.on_w1);
}
static std::string obs_core(const CaseObs &o) {
    char sb[32];
    std::snprintf(sb, sizeof(sb), "%016llx", (unsigned long long)o.draw_sig);
    return "widths=" + widths_str(o) + " maxk=" + std::to_string(o.ds_max_k) +
           " ons=" + std::to_string(o.on_seed_tot) + "/" + std::to_string(o.on_w1_tot) +
           " sig=" + sb + " " + kind_str("ord", o.k[0]) + " " + kind_str("acc", o.k[1]) + " " +
           kind_str("rej", o.k[2]) + " " + kind_str("bonus", o.k[3]) + " first_on=" +
           first_str(o.first_on) + " first_ser=" + first_str(o.first_ser) + " first_drift=" +
           first_str(o.first_drift);
}
static void print_obs(const Agg &a) {
    std::printf("OBS %-6s %-6s %s\n", a.fam.c_str(), a.arm.c_str(), obs_core(a.obs).c_str());
}

// ---------------- mixed exceptional / adverse-mask replay (temp>0 filtered) ----------------
struct MaskAgg {
    unsigned steps = 0, tokens = 0, callbacks = 0, rows = 0, cancels = 0;
    unsigned v1 = 0, rb_slots = 0, rb_rows = 0, ring_rows = 0, comp = 0, draws = 0;
    unsigned late = 0, early = 0, mid = 0, all_acc = 0, ord_steps = 0;
    unsigned s_early = 0, s_mid = 0, s_late = 0, s_acc = 0, s_ord = 0;
    double wall_ns = 0, verify_ns = 0, rollback_ns = 0;
    CaseObs obs;
};
static MaskAgg run_mixed_case(const TaskSpec &task, unsigned S, uint64_t mask) {
    ScenarioCfg cfg = make_cfg(true, false, 3, 3, 8, 0, 1.f, 1.f);
    cfg.S = S;
    cfg.ema.assign(S, 3.f);
    cfg.max_tokens.assign(S, kStopTokens);
    cfg.start_pos.assign(S, 15u);
    cfg.seeds.resize(S);
    for (unsigned i = 0; i < S; ++i) cfg.seeds[i] = 0x1234ULL + uint64_t(i) * 977u;
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    for (int r = 0; r < 3; ++r) {
        rp.eng[r] = EngineState{};
        rp.eng[r].slots.resize(S);
        rp.eng[r].journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
        rp.eng[r].fx = Fixture{};
        for (unsigned si = 0; si < S; ++si) seed_custom_slot(rp.eng[r], si, cfg, task.prompt);
        rp.relink(r);
    }
    SerialModel ser;
    ser.cfg = cfg;
    ser.eng = EngineState{};
    ser.eng.slots.resize(S);
    ser.eng.journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
    for (unsigned si = 0; si < S; ++si) seed_custom_slot(ser.eng, si, cfg, task.prompt);
    std::vector<uint32_t> emitted(S, 0);
    obs_reset();
    MaskAgg a;
    // 40 equal steps: 8 ordinary rows=1 (t%5==4) + 32 rows=4. Every slot has total
    // deficit 8 from 4*token rows so all complete exactly 128 on the last step.
    // benign (mask bit clear): 8 late rejections (depth rows-2 = 2) at k in 1,5,...,29.
    // adverse (mask bit set): early/mid/late deficits 3+2+1+1+1 at k 2,10,18,26,30.
    for (unsigned ti = 0; ti < 40; ++ti) {
        const bool ordinary = (ti % 5u) == 4u;
        const unsigned rows = ordinary ? 1u : 4u;
        const unsigned k = ordinary ? 32u : (ti - ti / 5u);
        std::vector<int> ms(S, -1);
        if (!ordinary) {
            for (unsigned s = 0; s < S; ++s) {
                const bool adv = ((mask >> s) & 1u) != 0;
                if (adv) {
                    if (k == 2) ms[s] = 0;
                    else if (k == 10) ms[s] = 1;
                    else if (k == 18 || k == 26 || k == 30) ms[s] = 2;
                } else {
                    if (k == 1 || k == 5 || k == 9 || k == 13 || k == 17 || k == 21 || k == 25 ||
                        k == 29)
                        ms[s] = 2;
                }
            }
        }
        StepInput in;
        in.propose_step = ti + 1;
        in.plan_step = ti + 2;
        in.no_propose = ordinary;
        in.miss_rel = ms;
        std::vector<unsigned> exp_emit(S, 0);
        unsigned exp_rows = 0, exp_v1 = 0, exp_cb = 0;
        for (unsigned s = 0; s < S; ++s) {
            exp_emit[s] = ordinary ? 1u : (ms[s] >= 0 ? unsigned(ms[s] + 1) : 4u);
            exp_rows += rows;
            exp_cb += exp_emit[s];
            if (!ordinary) exp_v1 += exp_emit[s];
            if (ordinary) ++a.s_ord;
            else if (ms[s] == 0) ++a.s_early;
            else if (ms[s] == 1) ++a.s_mid;
            else if (ms[s] == 2) ++a.s_late;
            else ++a.s_acc;
        }
        StepStats st{};
        double wall = 0.0;
        rp.step(in, st, &wall);
        obs_step(ti, rows, cfg, st);
        a.wall_ns += wall;
        a.verify_ns += st.per_ns[0][ST_VERIFY];
        a.rollback_ns += st.per_ns[0][ST_ROLLBACK];
        ++a.steps;
        if (ordinary) ++a.ord_steps;
        else if (std::find(ms.begin(), ms.end(), 0) != ms.end()) ++a.early;
        else if (std::find(ms.begin(), ms.end(), 1) != ms.end()) ++a.mid;
        else if (std::find(ms.begin(), ms.end(), 2) != ms.end()) ++a.late;
        else ++a.all_acc;
        OCHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
               "%s/S%u/m%llu status", task.fam.c_str(), S, (unsigned long long)mask);
        OCHECK(st.inner_mismatch == 0 && st.gate_timeouts == 0, "mixed inner/gate");
        OCHECK(st.events[0] == st.events[1] && st.events[1] == st.events[2], "mixed events");
        OCHECK(st.emitted[0] == st.emitted[1] && st.emitted[1] == st.emitted[2], "mixed emitted");
        OCHECK(st.terms[0] == st.terms[1] && st.terms[1] == st.terms[2], "mixed terms");
        OCHECK(st.plan_rows == exp_rows, "mixed rows %u want %u", st.plan_rows, exp_rows);
        OCHECK(st.plan_spec_verify == (ordinary ? 0u : 1u), "mixed spec_verify");
        if (!ordinary) OCHECK(st.gate_rounds == 1, "mixed gate rounds");
        OCHECK(st.verify_one_row_calls == exp_v1, "mixed v1 %u want %u",
               st.verify_one_row_calls, exp_v1);
        OCHECK(st.callbacks == exp_cb, "mixed cb %u want %u", st.callbacks, exp_cb);
        OCHECK(st.emitted[0].size() == S, "mixed emitted slots");
        OCHECK(st.draws[0].size() == exp_cb, "mixed draws");
        unsigned exp_rb_slots = 0, exp_rb_rows = 0, exp_ring = 0;
        std::vector<HexEvent> evs;
        for (unsigned s = 0; s < S; ++s) {
            const unsigned rej = rows - exp_emit[s];
            if (rej > 0) {
                ++exp_rb_slots;
                exp_rb_rows += rej;
                exp_ring += std::min<unsigned>(rej, kWindow);
            }
            const auto &toks = st.emitted[0][s];
            OCHECK(toks.size() == exp_emit[s], "mixed slot %u emit %zu want %u", s, toks.size(),
                   exp_emit[s]);
            for (unsigned kk = 0; kk < toks.size(); ++kk) {
                const uint32_t m = emitted[s] + kk;
                OCHECK(toks[kk] == true_token(s + 1, m, -1, cfg.eos_id), "mixed tok");
                HexEvent ev;
                ev.step_id = ti + 2;
                ev.seq_id = s + 1;
                ev.index = m;
                ev.flags = (m == 0 ? 1u : 0u);
                ev.slot_index = s;
                ev.token_id = toks[kk];
                evs.push_back(ev);
                ser.emit_one(int(s), toks[kk]);
            }
            emitted[s] += uint32_t(toks.size());
        }
        OCHECK(st.rollback_slots == exp_rb_slots, "mixed rb slots %u want %u", st.rollback_slots,
               exp_rb_slots);
        OCHECK(st.rollback_rows == exp_rb_rows, "mixed rb rows %u want %u", st.rollback_rows,
               exp_rb_rows);
        OCHECK(st.ring_restore_rows == exp_ring, "mixed ring %u want %u", st.ring_restore_rows,
               exp_ring);
        OCHECK(st.comp_replays == exp_rb_slots, "mixed comp %u want %u", st.comp_replays,
               exp_rb_slots);
        OCHECK(st.events[0] == evs, "mixed events content");
        for (unsigned s = 0; s < S; ++s) {
            const uint64_t h0 = rp.state_hash(rp.eng[0].slots[s]);
            const uint64_t hs = rp.state_hash(ser.eng.slots[s]);
            OCHECK(h0 == hs, "mixed state != serial ti=%u s=%u", ti, s);
            OCHECK(h0 == rp.state_hash(rp.eng[1].slots[s]) &&
                       h0 == rp.state_hash(rp.eng[2].slots[s]),
                   "mixed rank state ti=%u s=%u", ti, s);
            OCHECK(rp.eng[0].slots[s].stream == ser.eng.slots[s].stream &&
                       hist_equal(rp.eng[0].slots[s].seq.history, ser.eng.slots[s].seq.history),
                   "mixed stream/hist ti=%u s=%u", ti, s);
        }
        a.rows += st.plan_rows;
        a.tokens += uint32_t(evs.size());
        a.callbacks += st.callbacks;
        a.v1 += st.verify_one_row_calls;
        a.rb_slots += st.rollback_slots;
        a.rb_rows += st.rollback_rows;
        a.ring_rows += st.ring_restore_rows;
        a.comp += st.comp_replays;
        a.draws += uint32_t(st.draws[0].size());
    }
    for (unsigned s = 0; s < S; ++s) {
        OCHECK(emitted[s] == kStopTokens, "mixed final emitted s=%u got=%u", s, emitted[s]);
        OCHECK(rp.eng[0].slots[s].term == 2 && rp.eng[1].slots[s].term == 2 &&
                   rp.eng[2].slots[s].term == 2,
               "mixed final term s=%u", s);
    }
    OCHECK(a.tokens == S * kStopTokens, "mixed tokens %u want %u", a.tokens, S * kStopTokens);
    OCHECK(a.callbacks == a.tokens, "mixed callbacks");
    a.obs = g_obs;
    a.obs.widths.erase(0);
    return a;
}

// ---------------- executable unavailable-mode / missing-API witness ----------------
static void api_and_tree_witness(const TaskSpec &task) {
    const size_t fi = size_t(std::find(kFamOrder.begin(), kFamOrder.end(), task.fam) -
                             kFamOrder.begin());
    const d270::TaskCtx ctx = d270::make_task(kFamEnum[fi], task.seed);
    const uint64_t base_step = task.base_step;
    // 1. D270 tree proposal is refused by V's actual chain/multi-slot gates.
    unsigned tree_refused = 0;
    for (uint32_t R : {4u, 8u, 16u}) {
        d270::StepInput in;
        in.arm = R == 4 ? d270::Arm::Tree4 : (R == 8 ? d270::Arm::Tree8 : d270::Arm::Tree16);
        in.row_cap = R;
        d270::StepProposal sp = d270::propose(ctx, in, 0, task.prompt.back(), 1);
        CHECK(sp.is_tree && sp.tree.R == R && !sp.v_plan_ok && sp.refuse[0] != 0,
              "tree R=%u proposal shape", R);
        StepPlan p{};
        p.step_id = base_step;
        p.kv_generation = 1;
        p.spec_verify = 1;
        SlotMeta sm{};
        sm.seq_id = 1;
        sm.pos = 0;
        sm.token_count = R;
        sm.kind = 0;
        sm.flags = 1;
        sm.sp.flags = 1;
        sm.sp.temperature = 1.f;
        sm.sp.top_p = 1.f;
        sm.sp.max_tokens = kStopTokens;
        sm.sp.seed = task.seed;
        p.slots.push_back(sm);
        for (uint32_t i = 0; i < R; ++i) {
            RowPlan rp{};
            rp.seq_id = 1;
            rp.abs_pos = sp.tree.nodes[i].depth;
            rp.token_id = sp.tree.nodes[i].tok;
            rp.kind = 0;
            rp.slot_index = 0;
            rp.flags = 3;
            p.rows.push_back(rp);
            if (i + 1 < R) p.spec_drafts[i] = sp.tree.nodes[i + 1].tok;
        }
        const bool ok1 = plan_ok(p);
        StepPlan two = p;
        SlotMeta a{}, b{};
        a.seq_id = 1; a.pos = 0; a.token_count = R; a.kind = 0; a.flags = 1; a.sp.flags = 1;
        a.sp.temperature = 1.f; a.sp.top_p = 1.f; a.sp.max_tokens = kStopTokens;
        b = a; b.seq_id = 2; b.token_count = 1;
        two.slots = {a, b};
        two.rows.push_back({2, 0, 0, 0, 1, UINT32_MAX, 3});
        const bool ok2 = valid_spec_batch(two);
        CHECK(!ok1 && !ok2, "tree R=%u unexpectedly passed plan_ok/valid_spec_batch", R);
        ++tree_refused;
    }
    const d270::TreeProp t32 = d270::build_best2(ctx, 0, task.prompt.back(), 32,
                                                 d270::h64(ctx.seed ^ 0x7EE0ULL, base_step));
    CHECK(t32.R == 32 && t32.R > d270::kTreeMaxRows, "tree32 attention gate witness");
    // 2. Real V verify_one_row can consume D270 U2 sparse-q row shape directly when
    //    injected, but d268::StepInput/Replay has no API to inject it.
    d270::StepInput uin;
    uin.arm = d270::Arm::TC2;
    uin.row_cap = 3;
    uin.propose_step = base_step;
    d270::StepProposal tc = d270::propose(ctx, uin, 0, task.prompt.back(), 1);
    CHECK(tc.rows == 3 && tc.chain.kind == 3 && tc.chain.k == 2 &&
              tc.chain.q[0].count == 2 && tc.chain.q[0].q[0] == 0.5 &&
              tc.chain.q[0].q[1] == 0.5,
          "TC2 proposal shape");
    SeqState qs{};
    qs.seq_id = 1;
    qs.slot = 0;
    qs.emitted = 0;
    qs.sp.temperature = 1.f;
    qs.sp.top_p = 1.f;
    qs.sp.top_k = 0;
    qs.sp.seed = task.seed;
    qs.sp.max_tokens = kStopTokens;
    qs.sp.eos_token_id = 0;
    qs.sp.flags = 1;
    qs.pending_draft_count = 2;
    for (uint32_t r = 0; r < 2; ++r) qs.pending_drafts[r] = tc.chain.draft[r];
    qs.pending_q_sparse.resize(2);
    for (uint32_t r = 0; r < 2; ++r) {
        qs.pending_q_sparse[r].count = tc.chain.q[r].count;
        for (uint32_t i = 0; i < tc.chain.q[r].count; ++i) {
            qs.pending_q_sparse[r].ids[i] = tc.chain.q[r].ids[i];
            qs.pending_q_sparse[r].probs[i] = tc.chain.q[r].q[i];
        }
    }
    const d270::RowLaw law0 = d270::make_row(ctx, 0, task.prompt.back());
    std::vector<float> batch(size_t(kVocab), -200.f);
    for (uint32_t i = 0; i < d270::SUP; ++i) batch[law0.ids[i]] = law0.logit[i];
    SampleParams sp = qs.sp;
    StepPlan plan{};
    plan.step_id = base_step;
    plan.kv_generation = 1;
    plan.spec_verify = 1;
    SlotMeta meta{};
    meta.seq_id = 1; meta.pos = 0; meta.token_count = 3; meta.flags = 1; meta.sp = sp;
    plan.slots.push_back(meta);
    for (uint32_t r = 0; r < 3; ++r) {
        RowPlan rp{};
        rp.seq_id = 1; rp.abs_pos = r; rp.token_id = r == 0 ? task.prompt.back() : tc.chain.draft[r - 1];
        rp.slot_index = 0; rp.flags = 3;
        plan.rows.push_back(rp);
    }
    plan.spec_drafts[0] = tc.chain.draft[0];
    plan.spec_drafts[1] = tc.chain.draft[1];
    std::vector<double> p_probs, residual;
    std::array<uint32_t, 3> drafts{tc.chain.draft[0], tc.chain.draft[1], 0};
    uint32_t out_tok = 0;
    bool accepted = false;
    const hm_engine_status_t vst = invoke_verify_one_row(
        0, batch, sp, plan, &qs, drafts.data(), 3, p_probs, residual, 0, out_tok, accepted);
    CHECK(vst == HM_ENGINE_OK && out_tok < uint32_t(kVocab) &&
              (accepted ? out_tok == drafts[0] : true),
          "verify_one_row U2 sparse-q shape injection");
    // Missing API executable witness: StepInput has no external proposal/target hook.
    auto has_proposal = [](auto &t) -> bool {
        if constexpr (requires { t.proposal; }) return true;
        else return false;
    };
    auto has_target = [](auto &t) -> bool {
        if constexpr (requires { t.target_rows; }) return true;
        else return false;
    };
    d225::StepInput base_in;
    CHECK(!has_proposal(base_in) && !has_target(base_in), "StepInput unexpectedly has hook");
    std::printf(
        "API_WITNESS tree_refused=%u tree32_R=%u tree32_limit=%u u2_verify_status=%d "
        "u2_verify_tok=%u u2_verify_acc=%d step_input_proposal_hook=%d target_hook=%d "
        "first_missing=d225::Replay::step has no external proposal/ChainProp/RowLaw or q-row "
        "injection; d225::make_plan/verify_commit_slot use production propose_batch/"
        "true_token/dspine2_mock only\n",
        tree_refused, t32.R, d270::kTreeMaxRows, int(vst), out_tok, int(accepted),
        int(has_proposal(base_in)), int(has_target(base_in)));
    dig_str("api-witness");
    dig_u64(tree_refused);
    dig_u64(out_tok);
}

// ---------------- auxiliary controls ----------------
static void suffix_real_probe(const TaskSpec &task) {
    const size_t fi = size_t(std::find(kFamOrder.begin(), kFamOrder.end(), task.fam) -
                             kFamOrder.begin());
    const d270::TaskCtx ctx = d270::make_task(kFamEnum[fi], task.seed);
    std::vector<uint32_t> hist = task.prompt;
    for (int rep = 0; rep < 3; ++rep)
        for (uint32_t i = 0; i < ctx.motif_len; ++i) hist.push_back(ctx.motif[i]);
    ScenarioCfg cfg = make_cfg(true, true, 8, 2, 3, 6, 1.f, 1.f);
    // suffix_limit=6, adaptive default cap; histories are causal periodic motif.
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    for (int r = 0; r < 3; ++r) {
        rp.eng[r] = EngineState{};
        rp.eng[r].slots.resize(cfg.S);
        rp.eng[r].journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
        rp.eng[r].fx = Fixture{};
        for (unsigned si = 0; si < cfg.S; ++si) seed_custom_slot(rp.eng[r], si, cfg, hist);
        rp.relink(r);
    }
    SerialModel ser;
    ser.cfg = cfg;
    ser.eng = EngineState{};
    ser.eng.slots.resize(cfg.S);
    ser.eng.journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
    for (unsigned si = 0; si < cfg.S; ++si) seed_custom_slot(ser.eng, si, cfg, hist);
    StepInput in;
    in.propose_step = 1;
    in.plan_step = 2;
    StepStats st{};
    double wall = 0.0;
    rp.step(in, st, &wall);
    CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0, "suffix status");
    CHECK(st.plan_rows == cfg.S * 7, "suffix plan_rows %u want %u", st.plan_rows,
          cfg.S * 7);
    CHECK(st.plan_spec_verify == 1 && st.verify_one_row_calls == 0 && st.rollback_rows == cfg.S * 6,
          "suffix rejection shape rows=%u v1=%u rb=%u", st.plan_rows, st.verify_one_row_calls,
          st.rollback_rows);
    bool hit = false;
    for (unsigned si = 0; si < cfg.S; ++si) {
        hit |= rp.eng[0].slots[si].seq.suffix_hit;
        CHECK(st.emitted[0][si].size() == 1, "suffix slot %u emitted %zu", si,
              st.emitted[0][si].size());
        if (!st.emitted[0][si].empty())
            ser.emit_one(int(si), st.emitted[0][si][0]);
        CHECK(rp.state_hash(rp.eng[0].slots[si]) == rp.state_hash(ser.eng.slots[si]),
              "suffix slot %u state != serial", si);
    }
    CHECK(hit, "suffix real control did not hit ngram_draft");
    std::printf("SUFFIX_REAL hit=1 plan_rows=%u tokens=%u rb=%u/%u v1row=%u draws=%u "
                "state=serial/ranks OK\n",
                st.plan_rows, st.callbacks, st.rollback_slots, st.rollback_rows,
                st.verify_one_row_calls, unsigned(st.draws[0].size()));
    dig_str("suffix-real");
    dig_u64(st.plan_rows);
    dig_u64(st.rollback_rows);
}

static void adaptive_control(const TaskSpec &task) {
    ScenarioCfg cfg = make_cfg(true, true, 8, 2, 3, 0, 1.f, 1.f);
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    for (int r = 0; r < 3; ++r) {
        rp.eng[r] = EngineState{};
        rp.eng[r].slots.resize(cfg.S);
        rp.eng[r].journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
        rp.eng[r].fx = Fixture{};
        for (unsigned si = 0; si < cfg.S; ++si) seed_custom_slot(rp.eng[r], si, cfg, task.prompt);
        rp.relink(r);
    }
    SerialModel ser;
    ser.cfg = cfg;
    ser.eng = EngineState{};
    ser.eng.slots.resize(cfg.S);
    ser.eng.journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
    for (unsigned si = 0; si < cfg.S; ++si) seed_custom_slot(ser.eng, si, cfg, task.prompt);
    std::string rows_seq;
    for (unsigned step = 0; step < 5; ++step) {
        StepInput in;
        in.propose_step = step + 1;
        in.plan_step = step + 2;
        in.miss_rel.assign(cfg.S, 0); // force first-draft rejection where drafts exist
        StepStats st{};
        double wall = 0.0;
        rp.step(in, st, &wall);
        if (step) rows_seq += ",";
        rows_seq += std::to_string(st.plan_rows);
        CHECK(st.status[0] == 0 && st.status[1] == 0 && st.status[2] == 0,
              "adaptive step %u status", step);
        for (unsigned si = 0; si < cfg.S; ++si) {
            CHECK(st.emitted[0][si].size() == 1, "adaptive step %u slot %u emitted %zu", step,
                  si, st.emitted[0][si].size());
            if (!st.emitted[0][si].empty())
                ser.emit_one(int(si), st.emitted[0][si][0]);
            CHECK(rp.state_hash(rp.eng[0].slots[si]) == rp.state_hash(ser.eng.slots[si]),
                  "adaptive step %u slot %u state != serial", step, si);
        }
    }
    CHECK(rows_seq.find("9,9,9,3") != std::string::npos,
          "adaptive control expected EMA/backoff shrink got %s", rows_seq.c_str());
    std::printf("ADAPTIVE_CONTROL spec-on adaptive=1 max_active=3 multi_k=2 dspine2_k=8 "
                "suffix_limit=0 forced-miss0 plan_rows=%s state=serial/ranks OK\n",
                rows_seq.c_str());
    dig_str("adaptive-control");
    dig_u64(uint64_t(rows_seq.size()));
}

// Negative detector control: deliberately mismatch schedule vs forced miss.
static void negative_schedule_detector(const TaskSpec &task) {
    ScenarioCfg cfg = make_cfg(true, false, 2, 2, 8, 0, 1.f, 1.f);
    Replay rp;
    rp.init(cfg);
    rp.gate.enabled = true;
    for (int r = 0; r < 3; ++r) {
        rp.eng[r] = EngineState{};
        rp.eng[r].slots.resize(cfg.S);
        rp.eng[r].journal.assign(size_t(kLayers) * kSpecBatchRows, Row528{});
        rp.eng[r].fx = Fixture{};
        for (unsigned si = 0; si < cfg.S; ++si) seed_custom_slot(rp.eng[r], si, cfg, task.prompt);
        rp.relink(r);
    }
    StepInput in;
    in.propose_step = 1;
    in.plan_step = 2;
    in.miss_rel.assign(cfg.S, 0); // force rejection but pretend schedule visited=3
    StepStats st{};
    double wall = 0.0;
    rp.step(in, st, &wall);
    const bool detected = !(st.emitted[0].size() == cfg.S && !st.emitted[0].empty() &&
                            st.emitted[0][0].size() == 3u);
    CHECK(detected, "negative schedule detector failed to see forced-miss mismatch");
    std::printf("NEGCTL mismatch_detector=%d observed_visited=%zu expected_visited=3\n",
                int(detected), st.emitted[0].empty() ? 0 : st.emitted[0][0].size());
    dig_str("negctl");
    dig_u64(detected ? 1u : 0u);
}

int main(int argc, char **argv) {
    if (argc >= 3 && std::string(argv[1]) == "--freeze") return freeze_main(argv[2]);
    const char *frozen_path = argc >= 3 ? argv[2]
                                       : "/workspace/HaloMesh"
                                         "10423ca0097b9953/work/d292/frozen.txt";
    if (argc >= 2 && std::string(argv[1]) == "--masks") {
        const double t0 = now_ns();
        ParsedFrozen pf;
        if (!parse_frozen(frozen_path, pf)) {
            std::fprintf(stderr, "bad frozen file %s\n", frozen_path);
            return 2;
        }
        std::printf("D314_MASKS variant_fwd=%d tasks=edit,code,reason rows_pattern=4x32+1x8 "
                    "stop=128 temp=1 filtered\n", D314_FWD);
        struct Cfg { unsigned S; std::vector<uint64_t> masks; };
        const std::vector<Cfg> cfgs = {
            {1, {1}},
            {3, {0, 1, 2, 3, 4, 5, 6, 7}},
            {8, {0, 1, 3, 8, 255}},
        };
        for (const auto &fam : kFamOrder) {
            const TaskSpec &task = pf.tasks.at(fam);
            for (const Cfg &cc : cfgs) {
                for (uint64_t mask : cc.masks) {
                    const MaskAgg a = run_mixed_case(task, cc.S, mask);
                    const double avg_step = a.wall_ns / std::max(1u, a.steps) * 1e-3;
                    const double avg_v = a.verify_ns / std::max(1u, a.steps) * 1e-3;
                    const double avg_rb = a.rollback_ns / std::max(1u, a.steps) * 1e-3;
                    std::printf("MASK %-6s S=%u mask=%3llu steps=%2u tok=%3u cb=%3u rows=%4u "
                                "v1=%4u rb=%3u/%4u ring=%4u comp=%3u draws=%4u "
                                "ordstep=%2u slotrej=%u/%u/%u/%u/%u %s "
                                "wall_us=%9.1f step_us=%6.2f verify_us=%6.2f rollback_us=%5.2f\n",
                                fam, cc.S, (unsigned long long)mask, a.steps, a.tokens,
                                a.callbacks, a.rows, a.v1, a.rb_slots, a.rb_rows, a.ring_rows,
                                a.comp, a.draws, a.ord_steps, a.s_ord, a.s_early, a.s_mid,
                                a.s_late, a.s_acc, obs_core(a.obs).c_str(), a.wall_ns * 1e-3, avg_step, avg_v,
                                avg_rb);
                }
            }
        }
        std::printf("OBS_CHECK checks=%llu failures=%llu masks_wall_us=%.1f\n",
                    (unsigned long long)g_o_checks, (unsigned long long)g_o_fails,
                    (now_ns() - t0) * 1e-6);
        return (g_fails || g_o_fails) ? 1 : 0;
    }
    if (argc >= 2 && std::string(argv[1]) != "--eval") {
        std::fprintf(stderr, "usage: %s --freeze OUT | --eval FROZEN | --masks FROZEN\n", argv[0]);
        return 2;
    }
    const double eval_t0 = now_ns();
    ParsedFrozen pf;
    if (!parse_frozen(frozen_path, pf)) {
        std::fprintf(stderr, "bad frozen file %s\n", frozen_path);
        return 2;
    }
    CHECK(pf.tasks.size() == kFamOrder.size(), "frozen tasks %zu", pf.tasks.size());
    for (size_t fi = 0; fi < kFamOrder.size(); ++fi) {
        const std::string fam = kFamOrder[fi];
        auto it = pf.tasks.find(fam);
        CHECK(it != pf.tasks.end(), "missing task %s", fam.c_str());
        if (it == pf.tasks.end()) return 1;
        CHECK(it->second.seed == kFamSeed[fi] && it->second.prompt.size() == kPromptN,
              "frozen task %s seed/prompt mismatch", fam.c_str());
        for (size_t ai = 0; ai < kArmOrder.size(); ++ai) {
            const std::string &arm = kArmOrder[ai];
            auto sit = pf.sched.find(skey(fam, arm));
            CHECK(sit != pf.sched.end() && !sit->second.empty(), "missing schedule %s/%s",
                  fam.c_str(), arm.c_str());
            if (sit == pf.sched.end()) return 1;
            SimSum sm = summarize(sit->second);
            auto mit = pf.sum.find(skey(fam, arm));
            CHECK(mit != pf.sum.end(), "missing sum %s/%s", fam.c_str(), arm.c_str());
            if (mit != pf.sum.end()) {
                const SimSum &fs = mit->second;
                CHECK(sm.steps == fs.steps && sm.rows == fs.rows &&
                          sm.committed == fs.committed && sm.early == fs.early &&
                          sm.late == fs.late && sm.all_accept == fs.all_accept &&
                          sm.suffix_hits == fs.suffix_hits,
                      "frozen sum mismatch %s/%s", fam.c_str(), arm.c_str());
            }
            CHECK(sm.committed == kStopTokens, "schedule %s/%s committed %u", fam.c_str(),
                  arm.c_str(), sm.committed);
        }
    }
    std::printf("d314 D314_FWD=%d d292 froz=%s tasks=edit,code,reason stop=%u slots=%u "
                "arms=ord,suffix,k2,k3,tc2,tc3\n",
                D314_FWD, frozen_path, kStopTokens, kSlots);

    unsigned total_early = 0, total_late = 0, total_cases = 0;
    double sum_run_us = 0.0;
    for (size_t fi = 0; fi < kFamOrder.size(); ++fi) {
        const std::string fam = kFamOrder[fi];
        const TaskSpec &task = pf.tasks.at(fam);
        for (size_t ai = 0; ai < kArmOrder.size(); ++ai) {
            const std::string &arm = kArmOrder[ai];
            const auto &sched = pf.sched.at(skey(fam, arm));
            ScenarioCfg cfg;
            bool suffix_replay = false;
            bool expect_zero_gate = true;
            if (arm == "ord") {
                cfg = make_cfg(false, false, 2, 0, 3, 0, 1.f, 1.f);
            } else if (arm == "suffix") {
                // Replayed D270 suffix acceptance depths on the source-bound K3 nonadaptive
                // frame; miss steps use no_propose ordinary rows (replay, not a suffix proposer).
                cfg = make_cfg(true, false, 3, 3, 8, 0, 1.f, 1.f);
                suffix_replay = true;
                expect_zero_gate = false;
            } else if (arm == "k2" || arm == "tc2") {
                cfg = make_cfg(true, false, 2, 2, 8, 0, 1.f, 1.f);
            } else { // k3/tc3
                cfg = make_cfg(true, false, 3, 3, 8, 0, 1.f, 1.f);
            }
            const Agg a = run_case(task, arm, cfg, sched, suffix_replay, expect_zero_gate);
            print_timing(a);
            print_obs(a);
            total_early += a.early;
            total_late += a.late;
            ++total_cases;
            sum_run_us += a.total_run_wall_ns * 1e-3;
        }
    }
    CHECK(total_early >= 1 && total_late >= 1, "mandatory early/late rejections missing %u/%u",
          total_early, total_late);
    const TaskSpec &code_task = pf.tasks.at("code");
    suffix_real_probe(code_task);
    adaptive_control(code_task);
    api_and_tree_witness(code_task);
    negative_schedule_detector(code_task);
    const double eval_wall = now_ns() - eval_t0;
    std::printf("TOTALS cases=%u early=%u late=%u run_wall_us=%.1f eval_wall_us=%.1f\n",
                total_cases, total_early, total_late, sum_run_us, eval_wall * 1e-6);
    std::printf("UNKNOWN device target GEMM/attn/MoE/head, RDMA collectives, real proposal "
                "quality/rates, native parity, client receipt, adaptive production schedules; "
                "replayed D270 misses are forced acceptance schedules, not a real proposer\n");
    std::printf("OBS_CHECK checks=%llu failures=%llu\n", (unsigned long long)g_o_checks,
                (unsigned long long)g_o_fails);
    std::printf("digest=%016llx checks=%d failures=%d\n", (unsigned long long)g_digest, g_checks,
                g_fails);
    return (g_fails || g_o_fails) ? 1 : 0;
}
