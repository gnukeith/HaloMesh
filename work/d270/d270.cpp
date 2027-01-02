// D270 executable: held-out synthetic workload x proposal arm matrix on V slices.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <span>
#include <numeric>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

enum hm_engine_status_t : int { HM_ENGINE_OK = 0, HM_ENGINE_E_INVALID = 1, HM_ENGINE_E_CAPACITY = 2,
                                HM_ENGINE_E_PROTOCOL = 3, HM_ENGINE_E_HIP = 4 };
namespace V {
constexpr int kWindow = 128;
constexpr uint32_t kMaxRows = 8192;
constexpr uint32_t kSpecMaxDrafts = 512;
constexpr uint32_t kSpecMaxRows = 513;
constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kSpecCompMaxRows = 576;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr uint32_t kPlanHeaderWords = 18;
constexpr uint32_t kPlanSlotWords = 27;
constexpr unsigned kPrefixTargets = 8;
constexpr uint32_t kNoPrefix = 128;
constexpr uint32_t HM_STEP_MAX_SLOTS = 256;
constexpr uint32_t HM_CONTEXT_MAX = 1048576;
constexpr uint32_t kPrefillRing = 2;
constexpr uint32_t HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS = 1;
constexpr uint32_t HM_DRAFT_SOURCE_POOL = 2;
constexpr int kVocab = 129280;
constexpr uint32_t kSpecSlots = HM_STEP_MAX_SLOTS;
static void push32(std::vector<uint32_t> &v, uint32_t x) { v.push_back(x); }
static uint32_t rd32(const std::vector<uint32_t> &v, size_t &i) { return i < v.size() ? v[i++] : 0; }
using PrefixPins = std::array<uint64_t, 2>;
using PrefixCuts = std::array<uint32_t, kPrefixTargets - 1>;
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next();
    double uniform01();
    double exponential();
};
struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 1;
    uint32_t flags = 0;
};
struct PrefixRequest {
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoPrefix;
    PrefixCuts cuts{};
    bool valid() const;
};
struct RowPlan {
    uint32_t seq_id = 0, abs_pos = 0, token_id = 0, kind = 0, slot_index = 0;
    uint32_t image_embed_row = UINT32_MAX;
    uint32_t flags = 0;
};
struct SlotMeta {
    uint32_t seq_id = 0, pos = 0, token_count = 0;
    uint8_t kind = 0, flags = 0;
    PrefixRequest prefix;
    SampleParams sp;
    uint32_t total_prompt_tokens = 0, late_flags = 0, draft_source = 0, prefix_start = 0;
    bool deferred = false;
};
struct StepPlan {
    uint64_t step_id = 0, kv_generation = 0;
    PrefixPins prefix_pins{};
    uint32_t flags = 0, tree_lo = 0, tree_hi = 0, n_image_rows = 0, spec_verify = 0, spec_replay = 0;
    uint32_t spec_drafts[kSpecCompMaxRows] = {};
    std::vector<SlotMeta> slots;
    std::vector<RowPlan> rows;
    void clear() {
        rows.clear(); slots.clear(); prefix_pins = {};
        step_id = kv_generation = flags = tree_lo = tree_hi = 0;
        n_image_rows = spec_verify = spec_replay = 0;
        std::fill_n(spec_drafts, kSpecCompMaxRows, 0u);
    }
};
struct TokenHistory {
    static constexpr uint32_t capacity = 65536;
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }
    void append(uint32_t token, bool index = true);
private:
    uint64_t key = 0;
    void grow(uint32_t slot, bool index);
};
inline void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(double(logits[i]) * inv_t - maxv);
}
#include "v_slices.inc"
} // namespace V

#include "adapter.hpp"
using namespace d270;

static constexpr uint32_t L_TASK = 128;
static constexpr uint32_t PROMPT_N = 16;
static constexpr uint32_t W_ROWS = 1024;
static constexpr double kRowBytes = 40.0 * 528.0;

struct Counters {
    uint64_t steps = 0, rows = 0, visited = 0, unused = 0, commits = 0;
    uint64_t accepted = 0, bonus = 0, corr = 0, rej_early = 0, rej_late = 0;
    uint64_t prop_nodes = 0, prop_entries = 0, suffix_probes = 0, suffix_hits = 0;
    uint64_t tdraws = 0, acc_draws = 0, resid_draws = 0, bonus_draws = 0, prop_draws = 0;
    uint64_t journal_bytes = 0, ring_restore_rows = 0, comp_bytes = 0, replay_rows = 0;
    uint64_t mask_bytes = 0, rescatter_rows = 0, pos_restore_rows = 0;
    uint64_t plan_words = 0, plan_bytes = 0, gate_bytes = 0, packet_bytes = 0, q_bytes = 0;
    uint64_t r_gate = 0, r_plan = 0, r_prop = 0, r_verify = 0;
    uint64_t tasks_done = 0, tokens_done = 0, tokens_partial = 0, mismatches = 0, tape_diff = 0, law_fails = 0, v_refuse = 0;
    uint64_t acc_opp[4]{}, acc_hit[4]{};
    uint64_t stream_digest = 1469598103934665603ULL;
    void mix_tok(uint32_t t) { stream_digest = (stream_digest ^ t) * 1099511628211ULL; }
};

struct TaskState {
    TaskCtx ctx;
    uint32_t emitted = 0;
    uint64_t base_step = 0;
    V::TokenHistory hist;
    std::vector<uint32_t> serial;
    uint32_t prompt_last = 0;
};

static TaskState make_task_state(Family f, uint64_t seed, uint32_t idx) {
    TaskState ts;
    ts.ctx = make_task(f, seed);
    ts.base_step = 1000ULL + uint64_t(idx) * 100000ULL + (seed % 7919ULL) * 31ULL;
    ts.serial.resize(L_TASK);
    ts.hist.append(0, true); // keep table allocated; begin starts after scratch
    // prompt tokens
    uint32_t prev = 0;
    for (uint32_t i = 0; i < PROMPT_N; ++i) {
        uint32_t tok = ts.ctx.pal[mix(seed ^ (0x70726F6DULL + i)) % 16u];
        ts.hist.append(tok, true);
        prev = tok;
    }
    ts.prompt_last = prev;
    // clear suffix index? V TokenHistory begin stays 0; prompt is real seed history.
    for (uint32_t e = 0; e < L_TASK; ++e) {
        RowLaw r = make_row(ts.ctx, e, prev);
        uint32_t tok = sample_row(r, seed, ts.base_step + e, 1, e);
        ts.serial[e] = tok;
        prev = tok;
    }
    return ts;
}

static inline double p_of(const RowLaw &r, uint32_t tok) {
    for (uint32_t i = 0; i < SUP; ++i)
        if (r.ids[i] == tok) return r.p[i];
    return 0.0;
}
static inline uint32_t draw_from_p(const RowLaw &r, V::Rng &rng) {
    double total = 0.0;
    for (uint32_t i = 0; i < SUP; ++i) total += r.p[i];
    double u = rng.uniform01() * total, acc = 0.0;
    for (uint32_t i = 0; i < SUP; ++i) {
        acc += r.p[i];
        if (u < acc) return r.ids[i];
    }
    return r.ids[SUP - 1];
}
static inline uint64_t lossless_key(uint64_t seed, uint64_t S, uint32_t seq, uint32_t emit) {
    return V::fwd_mix64(seed ^ (S * 0x9e3779b97f4a7c15ULL) ^ (uint64_t(seq) << 32) ^
                        uint64_t(emit) ^ 0xD1B54A32D192ED03ULL);
}
static inline V::Rng lossless_rng(uint64_t seed, uint64_t S, uint32_t seq, uint32_t emit) {
    return V::Rng(lossless_key(seed, S, seq, emit));
}

// -------- V plan bind: build words -> parse -> compare; single/multi check --------
struct PlanBind {
    bool words_ok = false, roundtrip_ok = false, v_ok = true;
    uint32_t words = 0;
    std::string why;
};

static PlanBind bind_chain_plan(const TaskState &ts, const ChainProp &cp, uint32_t rows_s,
                                uint32_t anchor, uint32_t emitted, uint32_t cap) {
    PlanBind pb;
    V::StepPlan p;
    p.step_id = ts.base_step + emitted;
    p.kv_generation = 1;
    p.flags = 0;
    p.spec_verify = rows_s > 1 ? 1u : 0u;
    V::SlotMeta sm;
    sm.seq_id = 1;
    sm.pos = emitted;
    sm.token_count = rows_s;
    sm.kind = 0;
    sm.flags = 1;
    sm.sp.temperature = 1.0f;
    sm.sp.top_p = 1.0f;
    sm.sp.top_k = 0;
    sm.sp.seed = ts.ctx.seed;
    sm.sp.max_tokens = L_TASK;
    sm.sp.eos_token_id = 0;
    sm.sp.flags = 1;
    sm.flags = 2; // emit last row? single slot spec rows all flags 3 per make_plan
    p.slots.push_back(sm);
    for (uint32_t r = 0; r < rows_s; ++r) {
        V::RowPlan rp;
        rp.seq_id = 1;
        rp.abs_pos = emitted + r;
        rp.token_id = r == 0 ? anchor : cp.draft[r - 1];
        rp.kind = 0;
        rp.slot_index = 0;
        rp.flags = 3;
        p.rows.push_back(rp);
    }
    for (uint32_t r = 0; r + 1 < rows_s; ++r) p.spec_drafts[r] = cp.draft[r];
    std::vector<uint32_t> w;
    if (V::plan_build_words(p, w) != HM_ENGINE_OK) { pb.why = "build_words"; return pb; }
    pb.words = uint32_t(w.size());
    pb.words_ok = true;
    V::StepPlan q;
    V::plan_parse_words(w, q);
    pb.roundtrip_ok = q.rows.size() == p.rows.size() && q.slots.size() == p.slots.size() &&
                      q.spec_verify == p.spec_verify && q.step_id == p.step_id &&
                      q.spec_drafts[0] == p.spec_drafts[0];
    if (pb.roundtrip_ok) {
        uint64_t h1 = 0, h2 = 0;
        for (auto &r : p.rows) h1 = mix(h1 ^ r.token_id ^ (uint64_t(r.abs_pos) << 20));
        for (auto &r : q.rows) h2 = mix(h2 ^ r.token_id ^ (uint64_t(r.abs_pos) << 20));
        pb.roundtrip_ok = h1 == h2;
    }
    // forward.cpp:2771 single-slot check: rows[i].token_id==spec_drafts[i-1] & contiguous
    pb.v_ok = true;
    if (p.spec_verify) {
        if (p.slots.size() != 1 || p.rows.empty() || p.rows.size() > V::kSpecMaxRows) {
            pb.v_ok = false; pb.why = "shape";
        }
        for (uint32_t i = 1; i < p.rows.size() && pb.v_ok; ++i)
            if (p.rows[i].token_id != p.spec_drafts[i - 1] ||
                p.rows[i].abs_pos != p.rows[0].abs_pos + i) {
                pb.v_ok = false; pb.why = "chain_contiguity";
            }
    }
    (void)cap;
    return pb;
}

static PlanBind bind_tree_plan(const TaskState &ts, const TreeProp &tp, uint32_t emitted) {
    PlanBind pb;
    V::StepPlan p;
    p.step_id = ts.base_step + emitted;
    p.kv_generation = 1;
    p.spec_verify = 1;
    p.rows.reserve(tp.R);
    // linearize spec_drafts as row token ids (what a naive chain wire carries)
    for (uint32_t i = 0; i < tp.R; ++i) {
        V::RowPlan rp;
        rp.seq_id = 1;
        rp.abs_pos = emitted + tp.nodes[i].depth;
        rp.token_id = tp.nodes[i].tok;
        rp.slot_index = 0;
        rp.flags = 3;
        p.rows.push_back(rp);
        if (i + 1 < tp.R) p.spec_drafts[i] = tp.nodes[i + 1].tok;
    }
    // Evaluate V's real single-slot gate + valid_spec_batch (2 slots dummy) on it.
    bool fwd_ok = p.rows.size() <= V::kSpecMaxRows;
    std::string why;
    for (uint32_t i = 1; i < p.rows.size() && fwd_ok; ++i) {
        if (p.rows[i].token_id != p.spec_drafts[i - 1] ||
            p.rows[i].abs_pos != p.rows[0].abs_pos + i) {
            fwd_ok = false;
            why = "forward.cpp:2768-2769 chain row/token/abs_pos fails at row " +
                  std::to_string(i) + " (fork sibling)";
        }
    }
    // valid_spec_batch on a 2-slot clone
    V::StepPlan two = p;
    V::SlotMeta a, b;
    a.seq_id = 1; a.pos = emitted; a.token_count = tp.R; a.flags = 1;
    b.seq_id = 2; b.pos = emitted; b.token_count = 1; b.flags = 1;
    two.slots = {a, b};
    two.rows.push_back({2, emitted, 0, 0, 1, UINT32_MAX, 3});
    two.spec_drafts[tp.R] = 0;
    bool multi_ok = V::valid_spec_batch(two);
    bool gate16 = tp.R <= kTreeMaxRows;
    pb.words = 0;
    pb.words_ok = true;
    pb.roundtrip_ok = true;
    pb.v_ok = fwd_ok && multi_ok && gate16;
    pb.why = why;
    if (!multi_ok && pb.why.empty()) pb.why = "valid_spec_batch: abs_pos not slot.pos+j";
    if (!gate16) pb.why += " + attention.hip:385-386 tree m<=16 (m=" + std::to_string(tp.R) + ")";
    if (pb.why.empty()) pb.why = "chain-only single-slot (no tree mask, pa.tree=nullptr)";
    pb.words = V::kPlanHeaderWords + V::kPlanSlotWords + 7u * tp.R + tp.R; // estimated wire
    return pb;
}

// ------------------------------- one step -------------------------------
struct StepOut {
    uint32_t committed[64]{};
    uint32_t ncom = 0;
    uint32_t miss_depth = 0xffffffffu;
};

static StepOut run_chain_step(TaskState &ts, Arm arm, Counters &c, uint32_t cap,
                              bool mutate_after_miss, uint32_t *mut_count) {
    const uint32_t e0 = ts.emitted;
    const uint64_t S = ts.base_step + e0;
    StepOut out;
    RowLaw law[MAXD + 1];
    uint32_t rows_s = 1;
    ChainProp cp;
    bool use_suffix = (arm == Arm::Suffix);
    if (use_suffix) {
        c.suffix_probes++;
        uint32_t lim = 128;
        uint32_t buf[512]{};
        uint32_t n = cap > 1 ? V::ngram_draft(ts.hist, buf, lim, 4) : 0;
        if (n >= 4) {
            cp.kind = 1;
            cp.k = std::min(n, cap - 1);
            for (uint32_t i = 0; i < cp.k; ++i) cp.draft[i] = buf[i];
            cp.freeze();
            rows_s = cp.k + 1;
            c.suffix_hits++;
            c.prop_nodes += cp.k;
        } else {
            cp.kind = 0;
            cp.k = 0;
            rows_s = 1;
        }
    } else if (arm != Arm::Ord) {
        uint32_t k_nom = (arm == Arm::K2 || arm == Arm::TC2) ? 2u : 3u;
        uint32_t k = std::min(k_nom, cap > 1 ? cap - 1 : 0u);
        uint64_t stepkey = h64(ts.ctx.seed ^ 0x570BULL, S);
        if (k == 0) {
            cp.kind = 0; cp.k = 0; rows_s = 1;
        } else {
            cp = build_chain(ts.ctx, arm, e0, ts.prompt_last, k, stepkey, 1);
            cp.freeze();
            cp.k = k;
            rows_s = k + 1;
        }
        c.prop_nodes += k;
        uint32_t ent = (cp.kind == 3 ? 2u : SUP);
        c.prop_entries += k * ent;
        c.q_bytes += k * ent * 12ULL;
        c.prop_draws += k;
    }
    // plan bind (every step: real build/parse; mismatches fail hard)
    PlanBind pb = bind_chain_plan(ts, cp, rows_s, ts.prompt_last, e0, cap);
    if (!pb.words_ok || !pb.roundtrip_ok) { c.mismatches++; if (getenv("D270DBG")) printf("PLANFAIL fam=%s arm=%s rows=%u e0=%u why=%s\n", fam_name(ts.ctx.fam), arm_name(arm), rows_s, e0, pb.why.c_str()); }
    c.plan_words += pb.words;
    c.plan_bytes += uint64_t(pb.words) * 4ULL * 2ULL;
    c.r_plan++;
    if (arm_learned(arm)) {
        c.r_gate++;
        uint32_t W = 17u + 16u * 1u;
        c.gate_bytes += uint64_t(4u * W + 8u) * 3u;
        c.packet_bytes += 3ULL * 8ULL * 1024ULL * 8ULL;
        c.r_prop += (arm_qchain(arm) ? (cp.k + 2u) : 1u);
    }
    c.r_verify++;
    c.steps++;
    // row laws: row r inputs anchor if r=0 else draft[r-1], phase e0+r
    for (uint32_t r = 0; r < rows_s; ++r) {
        uint32_t prev = r == 0 ? ts.prompt_last : cp.draft[r - 1];
        law[r] = make_row(ts.ctx, e0 + r, prev);
    }
    uint32_t visited = 0;
    if (cp.kind == 0) {
        uint32_t y = sample_row(law[0], ts.ctx.seed, S, 1, e0);
        c.tdraws++;
        out.committed[out.ncom++] = y;
        visited = 1;
    } else if (cp.kind == 1) {
        std::vector<uint32_t> em;
        V::verify_one_hot(std::span<const uint32_t>(cp.draft, cp.k), L_TASK - e0, 0u, em,
                          [&](unsigned r, uint32_t *t) -> hm_engine_status_t {
                              *t = sample_row(law[r], ts.ctx.seed, S + r, 1, e0 + r);
                              c.tdraws++;
                              return HM_ENGINE_OK;
                          });
        for (uint32_t y : em) out.committed[out.ncom++] = y;
        visited = out.ncom;
        bool all = (visited == cp.k + 1);
        if (all) {
            for (uint32_t r = 0; r < cp.k; ++r) {
                c.acc_opp[r < 4 ? r : 3]++;
                c.acc_hit[r < 4 ? r : 3]++;
                c.accepted++;
            }
            c.bonus++;
        } else {
            for (uint32_t r = 0; r + 1 < visited; ++r) {
                c.acc_opp[r < 4 ? r : 3]++;
                c.acc_hit[r < 4 ? r : 3]++;
                c.accepted++;
            }
            uint32_t r = visited - 1;
            c.acc_opp[r < 4 ? r : 3]++;
            c.corr++;
            out.miss_depth = r;
            if (r == 0) c.rej_early++;
            if (r + 1 == cp.k) c.rej_late++;
            if (mutate_after_miss) {
                for (uint32_t j = r + 1; j < cp.k; ++j) {
                    uint32_t old = cp.draft[j];
                    cp.draft[j] = cp.draft[j] == 7 ? 8 : 7;
                    if (cp.draft[j] != old) (*mut_count)++;
                }
                cp.freeze();
            }
        }
    } else {
        bool stopped = false;
        for (uint32_t r = 0; r <= cp.k && !stopped; ++r) {
            if (r == cp.k) {
                V::Rng vr(lossless_key(ts.ctx.seed, S + r, 1, e0 + r));
                uint32_t y = draw_from_p(law[r], vr);
                c.bonus_draws++;
                out.committed[out.ncom++] = y;
                visited++;
                c.bonus++;
                break;
            }
            c.acc_opp[r < 4 ? r : 3]++;
            V::Rng vr(lossless_key(ts.ctx.seed, S + r, 1, e0 + r));
            double u = vr.uniform01();
            c.acc_draws++;
            uint32_t d = cp.draft[r];
            double qd = q_of(cp.q[r], d);
            double pd = p_of(law[r], d);
            { // exact law parity: mech PMF(q,q,p,q) == P on support
                double a = 0.0, rv2[SUP], z2 = 0.0;
                for (uint32_t i = 0; i < SUP; ++i) {
                    a += std::min(law[r].p[i], q_of(cp.q[r], law[r].ids[i]));
                    double t = law[r].p[i] - q_of(cp.q[r], law[r].ids[i]);
                    rv2[i] = t > 0 ? t : 0; z2 += rv2[i];
                }
                for (uint32_t i = 0; i < SUP; ++i) {
                    double qi = q_of(cp.q[r], law[r].ids[i]);
                    double mech = std::min(law[r].p[i], qi) + (z2 > 0 ? (1.0 - a) * rv2[i] / z2 : 0.0);
                    if (std::fabs(mech - law[r].p[i]) > 1e-12) c.law_fails++;
                }
            }
            if (u * qd < pd) {
                out.committed[out.ncom++] = d;
                visited++;
                c.accepted++;
                if (r < 4) c.acc_hit[r]++;
                continue;
            }
            // residual = p - q over support (id order), z sum, sample with next word
            double rv[SUP], z = 0.0;
            for (uint32_t i = 0; i < SUP; ++i) {
                double qi = q_of(cp.q[r], law[r].ids[i]);
                rv[i] = law[r].p[i] - qi;
                if (rv[i] < 0.0) rv[i] = 0.0;
                z += rv[i];
            }
            if (!(z > 0.0)) { // p == q on support: fall back target draw
                rv[0] += 1e-12; z += 1e-12;
            }
            double uu = vr.uniform01() * z, acc = 0.0;
            uint32_t y = law[r].ids[SUP - 1];
            for (uint32_t i = 0; i < SUP; ++i) {
                acc += rv[i];
                if (uu < acc) { y = law[r].ids[i]; break; }
            }
            c.resid_draws++;
            out.committed[out.ncom++] = y;
            visited++;
            c.corr++;
            out.miss_depth = r;
            if (r == 0) c.rej_early++;
            if (r + 1 == cp.k) c.rej_late++;
            stopped = true;
            if (mutate_after_miss) {
                for (uint32_t j = r + 1; j < cp.k; ++j) {
                    uint32_t old = cp.draft[j];
                    cp.draft[j] = cp.draft[j] == 7 ? 8 : 7;
                    if (cp.draft[j] != old) (*mut_count)++;
                }
                cp.freeze();
            }
        }
    }
    c.rows += rows_s;
    c.visited += visited;
    c.unused += rows_s - visited;
    c.commits += visited;
    c.tokens_done += visited;
    // replay charges: spec saves journal all rows; reject restores suffix + comp
    bool spec = rows_s > 1;
    if (spec) {
        c.journal_bytes += uint64_t(rows_s) * kRowBytes;
        c.comp_bytes += 24576ULL;
    }
    uint32_t valid = V::spec_valid_rows(rows_s, out.ncom);
    uint32_t rej = rows_s - valid;
    if (spec && rej) {
        c.ring_restore_rows += std::min(rej, uint32_t(V::kWindow));
        c.replay_rows += valid;
        if ((e0 + rows_s - 1) / 128 > (e0 + valid - 1) / 128 && e0 % 128 == 0) c.comp_bytes += 0;
    }
    // append emitted to history and serial check
    for (uint32_t i = 0; i < out.ncom; ++i) {
        uint32_t tok = out.committed[i];
        if (tok != ts.serial[e0 + i]) { if (arm_qchain(arm)) c.tape_diff++; else c.mismatches++; }
        ts.hist.append(tok, true);
        c.mix_tok(tok);
        ts.prompt_last = tok;
    }
    ts.emitted += out.ncom;
    return out;
}

static StepOut run_tree_step(TaskState &ts, Arm arm, Counters &c, uint32_t cap,
                             bool mutate_after_miss, uint32_t *mut_count) {
    const uint32_t e0 = ts.emitted;
    const uint64_t S = ts.base_step + e0;
    StepOut out;
    uint32_t R = std::min(arm_rows(arm), cap);
    uint64_t stepkey = h64(ts.ctx.seed ^ 0x7EE0ULL, S);
    TreeProp tp = build_best2(ts.ctx, e0, ts.prompt_last, R, stepkey);
    c.prop_nodes += R > 1 ? R - 1 : 0;
    c.prop_entries += 2ULL * (R > 1 ? R - 1 : 0);
    c.steps++;
    c.r_plan++;
    c.r_gate++;
    uint32_t W = 17u + 16u;
    c.gate_bytes += uint64_t(4u * W + 8u) * 3u;
    c.packet_bytes += 3ULL * 8ULL * 1024ULL * 8ULL;
    c.r_prop += 1u + (R > 1 ? R - 1 : 0);
    c.r_verify++;
    c.plan_words += V::kPlanHeaderWords + V::kPlanSlotWords + 7u * R + R;
    c.plan_bytes += uint64_t(V::kPlanHeaderWords + V::kPlanSlotWords + 7u * R + R) * 4ULL * 2ULL;
    RowLaw law[32];
    uint32_t max_internal_depth = 0;
    for (uint32_t i = 0; i < R; ++i) {
        law[i] = make_row(ts.ctx, e0 + tp.nodes[i].depth, tp.nodes[i].tok);
        if (tp.nodes[i].ch[0] >= 0) max_internal_depth = std::max(max_internal_depth, tp.nodes[i].depth);
    }
    uint32_t idx = 0, visited = 0, maxdepth = 0;
    for (const auto &n : tp.nodes) maxdepth = std::max(maxdepth, n.depth);
    while (true) {
        const TNode &nd = tp.nodes[idx];
        uint32_t y = sample_row(law[idx], ts.ctx.seed, S + nd.depth, 1, e0 + nd.depth);
        c.tdraws++;
        out.committed[out.ncom++] = y;
        visited++;
        bool has_ch = nd.ch[0] >= 0;
        if (has_ch) c.acc_opp[nd.depth < 4 ? nd.depth : 3]++;
        int next = -1;
        if (has_ch) {
            if (tp.nodes[nd.ch[0]].tok == y) next = nd.ch[0];
            else if (nd.ch[1] >= 0 && tp.nodes[nd.ch[1]].tok == y) next = nd.ch[1];
        }
        if (next >= 0) {
            c.accepted++;
            if (nd.depth < 4) c.acc_hit[nd.depth < 4 ? nd.depth : 3]++;
            idx = uint32_t(next);
            continue;
        }
        out.miss_depth = nd.depth;
        if (has_ch) {
            c.corr++;
            if (nd.depth == 0) c.rej_early++;
            if (nd.depth == max_internal_depth) c.rej_late++;
            if (mutate_after_miss) {
                for (int ci = 0; ci < 2; ++ci) {
                    int ch = nd.ch[ci];
                    if (ch >= 0) {
                        uint32_t old = tp.nodes[ch].tok;
                        tp.nodes[ch].tok = old == 7 ? 8 : 7;
                        if (tp.nodes[ch].tok != old) (*mut_count)++;
                    }
                }
                tp.freeze();
            }
        } else {
            c.bonus++;
        }
        break;
    }
    c.rows += R;
    c.visited += visited;
    c.unused += R - visited;
    c.commits += visited;
    c.tokens_done += visited;
    // position-indexed journal for unique depths touched; committed rescatter
    uint32_t touched = maxdepth + 1;
    c.journal_bytes += uint64_t(touched) * kRowBytes;
    uint32_t committed_positions = 0;
    {
        // unique committed depths
        uint32_t seen_depth[32]{};
        for (uint32_t i = 0; i < out.ncom; ++i) {
            // approximate unique positions: count strict increases of emitted-depth path
        }
        committed_positions = out.ncom; // path has one node per depth (root→leaf), strictly increasing
        (void)seen_depth;
    }
    c.pos_restore_rows += touched > committed_positions ? touched - committed_positions : 0;
    c.ring_restore_rows += touched > committed_positions ? touched - committed_positions : 0;
    c.rescatter_rows += committed_positions;
    c.replay_rows += committed_positions;
    if (R > 1) c.comp_bytes += 24576ULL; // V snapshot comp on every spec step
    c.mask_bytes += uint64_t(R) * ((R + 7) / 8);
    for (uint32_t i = 0; i < out.ncom; ++i) {
        uint32_t tok = out.committed[i];
        if (tok != ts.serial[e0 + i]) c.mismatches++;
        ts.hist.append(tok, true);
        c.mix_tok(tok);
        ts.prompt_last = tok;
    }
    ts.emitted += out.ncom;
    return out;
}

static void run_stream(Family f, Arm arm, const std::vector<uint64_t> &seeds, uint32_t W,
                       Counters &c, bool mutate_after_miss = false, uint32_t *mut_count = nullptr,
                       bool count_tasks = true) {
    uint32_t rows_used = 0;
    uint32_t mut_local = 0;
    if (!mut_count) mut_count = &mut_local;
    for (size_t ti = 0; ti < seeds.size() && rows_used < W; ++ti) {
        TaskState ts = make_task_state(f, seeds[ti], uint32_t(ti));
        while (ts.emitted < L_TASK && rows_used < W) {
            uint32_t rem_rows = W - rows_used;
            uint32_t cap = std::min({arm_rows(arm), L_TASK - ts.emitted, rem_rows});
            if (!cap) break;
            uint64_t rows_before = c.rows;
            StepOut so;
            if (is_tree(arm))
                so = run_tree_step(ts, arm, c, cap, mutate_after_miss, mut_count);
            else
                so = run_chain_step(ts, arm, c, cap, mutate_after_miss, mut_count);
            rows_used += uint32_t(c.rows - rows_before);
            if (ts.emitted == L_TASK) {
                bool ok = true;
                for (uint32_t e = 0; e < L_TASK; ++e) ok &= (ts.serial[e] > 0);
                if (ok) c.tasks_done++;
                if (!count_tasks) c.tasks_done--;
                break;
            }
        }
        if (ts.emitted < L_TASK) { c.tokens_partial += ts.emitted; break; }
    }
}

// ------------------------- frozen table & controls -------------------------
static std::vector<uint64_t> calib_seeds(Family f) {
    std::vector<uint64_t> v;
    for (uint32_t i = 0; i < 8; ++i) v.push_back(1000ULL + uint64_t(int(f)) * 100ULL + i);
    return v;
}
static std::vector<uint64_t> eval_seeds(Family f) {
    std::vector<uint64_t> v;
    for (uint32_t i = 0; i < 12; ++i) v.push_back(500000ULL + uint64_t(int(f)) * 10000ULL + i * 37ULL);
    return v;
}

struct ArmList { static constexpr int N = 9; };
static const Arm kArms[ArmList::N] = {Arm::Ord, Arm::Suffix, Arm::K2, Arm::K3,
                                      Arm::TC2, Arm::TC3, Arm::Tree4, Arm::Tree8, Arm::Tree16};

static void freeze_table(const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) { perror("frozen"); exit(2); }
    fprintf(fp, "# D270_FROZEN_V1 held-out calib=8 eval=12 L=%u W=%u ranges:\n", L_TASK, W_ROWS);
    for (int f = 0; f < NFAM; ++f) {
        const auto &sp = kSpec[f];
        fprintf(fp, "RANGE %s m=%u..%u g1=%.2f..%.2f g2x=%.2f..%.2f g3x=%.2f..%.2f "
                    "spread=%.2f..%.2f qtemp=%.2f..%.2f qnoise=%.2f..%.2f\n",
                sp.name, sp.motif_lo, sp.motif_hi, sp.g1.lo, sp.g1.hi, sp.g2x.lo, sp.g2x.hi,
                sp.g3x.lo, sp.g3x.hi, sp.spread.lo, sp.spread.hi, sp.qtemp.lo, sp.qtemp.hi,
                sp.qnoise.lo, sp.qnoise.hi);
    }
    for (int f = 0; f < NFAM; ++f) {
        auto es = eval_seeds(Family(f));
        fprintf(fp, "EVALSEEDS %s", fam_name(Family(f)));
        for (auto s : es) fprintf(fp, " %llu", (unsigned long long)s);
        fprintf(fp, "\n");
        for (auto s : es) {
            TaskCtx t = make_task(Family(f), s);
            fprintf(fp, "PARAM %s %llu m=%u g1=%.4f g2x=%.4f g3x=%.4f spread=%.4f qtemp=%.4f qnoise=%.4f\n",
                    fam_name(Family(f)), (unsigned long long)s, t.motif_len, t.g1, t.g2x,
                    t.g3x, t.spread, t.qtemp, t.qnoise);
        }
    }
    // predicted acceptance-by-depth from calibration streams (arms that have draft depths)
    for (int f = 0; f < NFAM; ++f) {
        auto cs = calib_seeds(Family(f));
        for (int ai = 0; ai < ArmList::N; ++ai) {
            if (is_tree(kArms[ai]) || kArms[ai] == Arm::Ord) continue;
            Counters c;
            run_stream(Family(f), kArms[ai], cs, 256, c);
            for (int d = 0; d < 4; ++d) {
                double rate = c.acc_opp[d] ? double(c.acc_hit[d]) / double(c.acc_opp[d]) : 0.0;
                // task-clustered spread across the 8 calibration tasks
                double mean = 0, sumsq = 0; int nt = 0;
                for (auto s1 : cs) {
                    Counters tc;
                    run_stream(Family(f), kArms[ai], {s1}, 256, tc);
                    if (tc.acc_opp[d] > 8) {
                        double rt = double(tc.acc_hit[d]) / double(tc.acc_opp[d]);
                        mean += rt; sumsq += rt * rt; nt++;
                    }
                }
                double sd = 0;
                if (nt > 1) { mean /= nt; sd = std::sqrt(std::max(0.0, sumsq / nt - mean * mean)); }
                fprintf(fp, "ACC %s %s %d %lld %llu %.6f sd=%.6f\n", fam_name(Family(f)),
                        arm_name(kArms[ai]), d, (long long)c.acc_hit[d],
                        (unsigned long long)c.acc_opp[d], rate, sd);
            }
        }
        // top1/top2 mass of target law over calibration tasks (depth-avg)
        double t1 = 0, t2 = 0;
        uint32_t n = 0;
        for (auto s : cs) {
            TaskCtx t = make_task(Family(f), s);
            for (uint32_t ph = 0; ph < 32; ++ph) {
                RowLaw r = make_row(t, ph * 3, 0);
                // top1/top2 masses are order-independent; compute sorted p
                double ps[SUP];
                for (uint32_t i = 0; i < SUP; ++i) ps[i] = r.p[i];
                std::sort(ps, ps + SUP, std::greater<double>());
                t1 += ps[0];
                t2 += ps[0] + ps[1];
                n++;
            }
        }
        fprintf(fp, "TOP %s top1=%.6f top2=%.6f\n", fam_name(Family(f)), t1 / n, t2 / n);
    }
    fclose(fp);
}

struct FrozenPred {
    double rate[NFAM][ArmList::N][4]{};
    double sd[NFAM][ArmList::N][4]{};
    uint64_t hit[NFAM][ArmList::N][4]{}, opp[NFAM][ArmList::N][4]{};
    double top1[NFAM]{}, top2[NFAM]{};
    bool load(const char *path) {
        FILE *fp = fopen(path, "r");
        if (!fp) return false;
        char line[512];
        while (fgets(line, sizeof line, fp)) {
            char fam[32], arm[32];
            int d;
            long long h;
            unsigned long long o;
            double r, sdv = 0;
            if (sscanf(line, "ACC %31s %31s %d %lld %llu %lf sd=%lf", fam, arm, &d, &h, &o, &r, &sdv) == 7) {
                int fi = -1, ai = -1;
                for (int i = 0; i < NFAM; ++i) if (!strcmp(fam, fam_name(Family(i)))) fi = i;
                for (int i = 0; i < ArmList::N; ++i) if (!strcmp(arm, arm_name(kArms[i]))) ai = i;
                if (fi >= 0 && ai >= 0 && d >= 0 && d < 4) {
                    rate[fi][ai][d] = r; sd[fi][ai][d] = sdv;
                    hit[fi][ai][d] = uint64_t(h); opp[fi][ai][d] = uint64_t(o);
                }
            }
            if (sscanf(line, "TOP %31s top1=%lf top2=%lf", fam, &r, &r) == 2) {}
        }
        fclose(fp);
        return true;
    }
};

// bind equivalence: our fast support math vs extracted V full-vocab funcs
static uint64_t bind_math_check(int &checked) {
    uint64_t fails = 0;
    uint32_t seq = 1, emit = 17;
    uint64_t seed = 0xABC123ULL;
    for (int f = 0; f < NFAM; ++f) {
        TaskCtx t = make_task(Family(f), 777 + f);
        for (int j = 0; j < 16; ++j) {
            uint32_t ph = uint32_t(j * 7);
            RowLaw r = make_row(t, ph, 0);
            std::vector<float> full(VOCAB, -1000.f);
            std::vector<uint8_t> is_sup(VOCAB, 0);
            for (uint32_t i = 0; i < SUP; ++i) { full[r.ids[i]] = r.logit[i]; is_sup[r.ids[i]] = 1; }
            std::vector<double> pv;
            V::build_distribution(full.data(), VOCAB, 1.f, 0, 1.f, pv);
            for (uint32_t i = 0; i < SUP; ++i)
                if (std::memcmp(&pv[r.ids[i]], &r.p[i], 8) != 0) {
                    if (fails < 5) printf("DBGP f=%d j=%d id=%u V=%.17g ours=%.17g\n", f, j, r.ids[i], pv[r.ids[i]], r.p[i]);
                    fails++;
                }
            for (uint32_t i = 0; i < VOCAB; ++i)
                if (!is_sup[i] && pv[i] != 0.0) { fails++; break; }
            V::Rng vr = V::filtered_rng(seed, 100 + j, seq, emit);
            uint32_t vt = V::sample_logits(full.data(), VOCAB, 1.f, 0, 1.f, vr, nullptr);
            uint32_t mt = sample_row(r, seed, 100 + j, seq, emit);
            if (vt != mt) {
                printf("DBGS f=%d j=%d V=%u ours=%u\n", f, j, vt, mt);
                fails++;
            }
            V::Rng dr = V::filtered_rng(seed, 200 + j, seq, emit);
            uint32_t vd = V::sample_distribution(pv, dr);
            uint32_t md = sample_pmf(r, seed, 200 + j, seq, emit);
            if (vd != md) {
                printf("DBGD f=%d j=%d V=%u ours=%u\n", f, j, vd, md);
                fails++;
            }
            V::Rng lr = lossless_rng(seed, 300 + j, seq, emit);
            V::Rng lr2 = lossless_rng(seed, 300 + j, seq, emit);
            uint32_t vl = V::sample_distribution(pv, lr);
            uint32_t ml = draw_from_p(r, lr2);
            if (vl != ml) {
                printf("DBGL f=%d j=%d V=%u ours=%u\n", f, j, vl, ml);
                fails++;
            }
            checked += 4;
        }
    }
    return fails;
}

// search a step coordinate S where chain outcome pattern matches target
struct Outcome { uint32_t visited; uint32_t rej_at; bool bonus; };
static Outcome chain_outcome(const RowLaw *law, const ChainProp &cp, uint32_t k, uint64_t seed,
                             uint64_t S) {
    Outcome o{};
    if (cp.kind == 1) {
        for (uint32_t r = 0; r <= k; ++r) {
            uint32_t y = sample_row(law[r], seed, S + r, 1, r);
            o.visited++;
            if (r < k && y == cp.draft[r]) continue;
            o.rej_at = r;
            o.bonus = (r == k);
            return o;
        }
    } else {
        for (uint32_t r = 0; r <= k; ++r) {
            if (r == k) { o.bonus = true; o.rej_at = k; o.visited++; return o; }
            V::Rng vr(lossless_key(seed, S + r, 1, r));
            double u = vr.uniform01();
            uint32_t d = cp.draft[r];
            double qd = q_of(cp.q[r], d), pd = p_of(law[r], d);
            o.visited++;
            if (u * qd < pd) continue;
            o.rej_at = r;
            o.bonus = false;
            return o;
        }
    }
    return o;
}

static void reject_probe() {
    // one early (reject at draft depth 0) and one late (reject at last draft depth)
    // per family/arm on a fixed synthetic state; print exact single-step charges.
    for (int f = 0; f < NFAM; ++f) {
        Family fam = Family(f);
        TaskCtx ctx = make_task(fam, 424242 + f);
        // build history from serial 24 tokens
        V::TokenHistory hist;
        uint32_t prev = ctx.pal[0];
        hist.append(prev, true);
        for (int i = 0; i < 24; ++i) {
            RowLaw rr = make_row(ctx, uint32_t(i), prev);
            prev = sample_row(rr, ctx.seed, 100 + i, 1, uint32_t(i));
            hist.append(prev, true);
        }
        for (int ai = 0; ai < ArmList::N; ++ai) {
            Arm arm = kArms[ai];
            if (arm == Arm::Ord || is_tree(arm)) continue;
            ChainProp cp;
            uint32_t k = 0;

            uint32_t phase_base = 24, probe_phase = 24;
            if (arm == Arm::Suffix) {
                // find a fixed 4-cycle x0..x3 of target top tokens at phase_base..+3
                auto top_of = [&](uint32_t ph, uint32_t pv) {
                    RowLaw L = make_row(ctx, ph, pv);
                    int bi = 0;
                    for (uint32_t i = 1; i < SUP; ++i) if (L.p[i] > L.p[bi]) bi = int(i);
                    return L.ids[bi];
                };
                uint32_t cyc[4]{};
                bool got = false;
                for (uint32_t pb = 0; pb < ctx.motif_len + 8 && !got; ++pb) {
                    for (uint32_t t = 0; t < 16 && !got; ++t) {
                        uint32_t c[4], pv = ctx.pal[t];
                        for (uint32_t i = 0; i < 4; ++i) {
                            c[i] = top_of(pb + i, pv);
                            pv = c[i];
                        }
                        if (pv == ctx.pal[t]) {
                            for (int i = 0; i < 4; ++i) cyc[i] = c[i];
                            probe_phase = pb;
                            got = true;
                        }
                    }
                }
                if (got) {
                    V::TokenHistory h2;
                    for (int rep = 0; rep < 3; ++rep)
                        for (int i = 0; i < 4; ++i) h2.append(cyc[i], true);
                    prev = cyc[3];
                    uint32_t buf[512]{};
                    uint32_t n = V::ngram_draft(h2, buf, 128, 4);
                    if (n >= 4) {
                        k = std::min(n, 3u);
                        cp.kind = 1; cp.k = k;
                        for (uint32_t i = 0; i < k; ++i) cp.draft[i] = buf[i];
                    }
                    phase_base = probe_phase;
                }
            } else {
                k = (arm == Arm::K2 || arm == Arm::TC2) ? 2u : 3u;
                cp = build_chain(ctx, arm, 24, prev, k, h64(ctx.seed ^ 0x570BULL, 999), 1);
            }
            if (!k) continue;
            uint64_t probe_key = h64(ctx.seed ^ 0x570BULL, 999);
            auto variant_chain = [&](int variant) {
                ChainProp pc = cp;
                if (cp.kind >= 2) {
                    uint32_t prefix_prev = prev;
                    for (uint32_t r = 0; r < k; ++r) {
                        uint64_t pkey = h64(probe_key, 0xB000ULL + r * 64u + 1u);
                        QRow qr = make_q(ctx, phase_base + r, prefix_prev, pkey);
                        RowLaw L = make_row(ctx, phase_base + r, prefix_prev);
                        bool want_reject = (variant == 0 && r == 0) ||
                                           (variant == 1 && r + 1 == k);
                        double best = -1e300; uint32_t bt = L.ids[0];
                        for (uint32_t i = 0; i < SUP; ++i) {
                            double qv = q_of(qr, L.ids[i]), pv = L.p[i];
                            double sc = want_reject ? (qv - pv) : (qv > 0 ? pv / qv : 0.0);
                            if (sc > best) { best = sc; bt = L.ids[i]; }
                        }
                        pc.q[r] = qr;
                        pc.draft[r] = bt;
                        prefix_prev = bt;
                    }
                    pc.freeze();
                }
                return pc;
            };
            ChainProp pvcp[3] = {variant_chain(0), variant_chain(1), variant_chain(2)};
            int fe = -1, fl = -1, fb = -1;
            for (int variant = 0; variant < 3; ++variant) {
                const ChainProp &pc = pvcp[variant];
                RowLaw lw[MAXD + 1];
                for (uint32_t r = 0; r <= k; ++r)
                    lw[r] = make_row(ctx, phase_base + r, r == 0 ? prev : pc.draft[r - 1]);
                int found = -1;
                for (uint64_t S = 100000; S < 200000; ++S) {
                    Outcome o = chain_outcome(lw, pc, k, ctx.seed, S);
                    bool ok = variant == 0 ? (!o.bonus && o.rej_at == 0)
                              : variant == 1 ? (!o.bonus && o.rej_at == k - 1) : o.bonus;
                    if (ok) { found = int(S); break; }
                }
                if (variant == 0) fe = found; else if (variant == 1) fl = found; else fb = found;
            }
            auto emit_row = [&](const char *kind, uint32_t visited, uint32_t rej_at, bool bonus,
                                long long S) {
                uint32_t rows = k + 1;
                uint32_t rej = rows - V::spec_valid_rows(rows, visited);
                uint32_t ring = std::min(rej, uint32_t(V::kWindow));
                uint64_t jb = uint64_t(rows) * kRowBytes;
                uint64_t comp = 24576, replay = rej ? visited : 0;
                uint32_t resid = (!bonus && cp.kind != 1) ? 1 : 0;
                printf("REJECT %s %s %s k=%u rows=%u visited=%u commits=%u rej=%llu rej_at=%u "
                       "ring=%u resid=%u journal=%.0f comp=%llu replay=%llu S=%lld\n",
                       fam_name(fam), arm_name(arm), kind, k, rows, visited, visited,
                       (unsigned long long)rej, rej_at, ring, resid, double(jb),
                       (unsigned long long)comp, (unsigned long long)replay, S);
            };
            if (fe >= 0) emit_row("early", 1, 0, false, fe);
            if (fl >= 0) emit_row("late", k, k - 1, false, fl);
            if (fb >= 0) emit_row("bonus", k + 1, k, true, fb);
        }
        // tree probe
        for (uint32_t R : {4u, 8u, 16u}) {
            Arm arm = R == 4 ? Arm::Tree4 : R == 8 ? Arm::Tree8 : Arm::Tree16;
            TreeProp tp = build_best2(ctx, 24, prev, R, h64(ctx.seed ^ 0x7EE0ULL, 999));
            RowLaw law[32];
            uint32_t maxint = 0;
            for (uint32_t i = 0; i < R; ++i) {
                law[i] = make_row(ctx, 24 + tp.nodes[i].depth, tp.nodes[i].tok);
                if (tp.nodes[i].ch[0] >= 0) maxint = std::max(maxint, tp.nodes[i].depth);
            }
            int fe = -1, fl = -1, fb = -1;
            for (uint64_t S = 100000; S < 100000 + 200000 && (fe < 0 || fl < 0 || fb < 0); ++S) {
                uint32_t idx = 0, vis = 0, rejdepth = 999;
                bool bonus = false;
                while (true) {
                    const TNode &nd = tp.nodes[idx];
                    uint32_t y = sample_row(law[idx], ctx.seed, S + nd.depth, 1, nd.depth);
                    vis++;
                    int nx = -1;
                    if (nd.ch[0] >= 0) {
                        if (tp.nodes[nd.ch[0]].tok == y) nx = nd.ch[0];
                        else if (nd.ch[1] >= 0 && tp.nodes[nd.ch[1]].tok == y) nx = nd.ch[1];
                    }
                    if (nx >= 0) { idx = uint32_t(nx); continue; }
                    rejdepth = nd.depth;
                    bonus = nd.ch[0] < 0;
                    break;
                }
                if (rejdepth == 0 && !bonus && fe < 0) fe = int(S);
                if (rejdepth == maxint && !bonus && fl < 0) fl = int(S);
                if (bonus && fb < 0) fb = int(S);
                if (fe >= 0 && fl >= 0 && fb >= 0) {
                    printf("REJECT %s %s early rows=%u visited=1 commits=1 rej=%u S=%d\n",
                           fam_name(fam), arm_name(arm), R, R - 1, fe);
                    printf("REJECT %s %s late rows=%u visited=%u commits=%u rej=%u S=%d\n",
                           fam_name(fam), arm_name(arm), R, vis, vis, R - vis, fl);
                    printf("REJECT %s %s bonus rows=%u visited=%u commits=%u rej=0 S=%d\n",
                           fam_name(fam), arm_name(arm), R, vis, vis, fb);
                    break;
                }
            }
        }
    }
}

// main -------------------------------------------------------------
static void print_header() {
    printf("CSV fam,arm,steps,rows,visited,unused,commits,accepted,bonus,corr,rej_early,rej_late,"
           "prop_nodes,prop_entries,suffix_probes,suffix_hits,tdraws,acc_draws,resid_draws,"
           "bonus_draws,prop_draws,journal_bytes,ring_restore_rows,comp_bytes,replay_rows,"
           "mask_bytes,rescatter_rows,pos_restore_rows,plan_words,plan_bytes,gate_bytes,"
           "packet_bytes,q_bytes,r_gate,r_plan,r_prop,r_verify,tasks_done,tokens_done,"
           "tokens_partial,mismatches,stream_digest\n");
}
static void print_row(const char *fam, const char *arm, const Counters &c) {
    printf("CSV %s,%s,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
           "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
           "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llx\n",
           fam, arm, (unsigned long long)c.steps, (unsigned long long)c.rows,
           (unsigned long long)c.visited, (unsigned long long)c.unused,
           (unsigned long long)c.commits, (unsigned long long)c.accepted,
           (unsigned long long)c.bonus, (unsigned long long)c.corr,
           (unsigned long long)c.rej_early, (unsigned long long)c.rej_late,
           (unsigned long long)c.prop_nodes, (unsigned long long)c.prop_entries,
           (unsigned long long)c.suffix_probes, (unsigned long long)c.suffix_hits,
           (unsigned long long)c.tdraws, (unsigned long long)c.acc_draws,
           (unsigned long long)c.resid_draws, (unsigned long long)c.bonus_draws,
           (unsigned long long)c.prop_draws, (unsigned long long)c.journal_bytes,
           (unsigned long long)c.ring_restore_rows, (unsigned long long)c.comp_bytes,
           (unsigned long long)c.replay_rows, (unsigned long long)c.mask_bytes,
           (unsigned long long)c.rescatter_rows, (unsigned long long)c.pos_restore_rows,
           (unsigned long long)c.plan_words, (unsigned long long)c.plan_bytes,
           (unsigned long long)c.gate_bytes, (unsigned long long)c.packet_bytes,
           (unsigned long long)c.q_bytes, (unsigned long long)c.r_gate,
           (unsigned long long)c.r_plan, (unsigned long long)c.r_prop,
           (unsigned long long)c.r_verify, (unsigned long long)c.tasks_done,
           (unsigned long long)c.tokens_done, (unsigned long long)c.tokens_partial,
           (unsigned long long)c.mismatches, (unsigned long long)c.stream_digest);
}

static uint64_t refusal_checks() {
    uint64_t ok = 0;
    for (int f = 0; f < NFAM; ++f) {
        TaskState ts = make_task_state(Family(f), 424242 + f, 0);
        uint64_t stepkey = h64(ts.ctx.seed ^ 0x7EE0ULL, 77);
        for (uint32_t R : {3u, 4u, 8u, 16u, 32u}) {
            TreeProp tp = build_best2(ts.ctx, 16, ts.prompt_last, R, stepkey);
            PlanBind pb = bind_tree_plan(ts, tp, 16);
            if (!pb.v_ok) ok++;
        }
    }
    return ok;
}

int main(int argc, char **argv) {
    // default: full eval printing csv/controls
    std::string mode = argc > 1 ? argv[1] : "eval";
    if (mode == "freeze") {
        freeze_table(argc > 2 ? argv[2] : "frozen.txt");
        return 0;
    }
    if (mode == "bind") {
        int checked = 0;
        uint64_t fails = bind_math_check(checked);
        printf("BIND math_checked=%d fails=%llu\n", checked, (unsigned long long)fails);
        return fails ? 1 : 0;
    }
    // eval
    const char *frozen_path = argc > 2 ? argv[2] : "frozen.txt";
    FrozenPred fp;
    if (!fp.load(frozen_path)) { fprintf(stderr, "missing frozen %s\n", frozen_path); return 2; }
    printf("START d270 eval frozen=%s\n", frozen_path);
    int bchecked = 0;
    uint64_t bfails = bind_math_check(bchecked);
    printf("BIND math_checked=%d fails=%llu\n", bchecked, (unsigned long long)bfails);
    print_header();
    double obs_top1[NFAM]{}, obs_top2[NFAM]{};
    Counters clean[NFAM][ArmList::N];
    uint64_t negctl_fail = 0, mut_steps_total = 0;
    uint64_t acc_fail = 0, acc_cells = 0;
    for (int f = 0; f < NFAM; ++f) {
        Family fam = Family(f);
        auto es = eval_seeds(fam);
        // top1/top2 observed over eval task rows (stationary average)
        double t1 = 0, t2 = 0; uint32_t n = 0;
        for (auto s : es) {
            TaskCtx t = make_task(fam, s);
            for (uint32_t ph = 0; ph < 32; ++ph) {
                RowLaw r = make_row(t, ph * 3, 0);
                double ps[SUP];
                for (uint32_t i = 0; i < SUP; ++i) ps[i] = r.p[i];
                std::sort(ps, ps + SUP, std::greater<double>());
                t1 += ps[0]; t2 += ps[0] + ps[1]; n++;
            }
        }
        obs_top1[f] = t1 / n; obs_top2[f] = t2 / n;
        printf("TOP %s obs_top1=%.6f obs_top2=%.6f\n", fam_name(fam), obs_top1[f], obs_top2[f]);
        for (int ai = 0; ai < ArmList::N; ++ai) {
            Arm arm = kArms[ai];
            Counters c;
            run_stream(fam, arm, es, W_ROWS, c);
            clean[f][ai] = c;
            print_row(fam_name(fam), arm_name(arm), c);
            printf("TAPE %s %s mismatches=%llu tape_diff=%llu law_fails=%llu\n", fam_name(fam),
                   arm_name(arm), (unsigned long long)c.mismatches,
                   (unsigned long long)c.tape_diff, (unsigned long long)c.law_fails);
            if (c.mismatches || c.law_fails) negctl_fail++;
            // negative control: mutate predicted tokens after an earlier miss
            uint32_t mc = 0;
            Counters cm;
            run_stream(fam, arm, es, W_ROWS, cm, true, &mc);
            mut_steps_total += mc;
            if (cm.stream_digest != c.stream_digest || cm.tasks_done != c.tasks_done ||
                cm.commits != c.commits || cm.mismatches != c.mismatches ||
                cm.tape_diff != c.tape_diff) {
                negctl_fail++;
                printf("NEGCTL_FAIL %s %s\n", fam_name(fam), arm_name(arm));
            }
            printf("NEGCTL %s %s mutated=%u digest_equal=%d commits_equal=%d tasks=%llu\n",
                   fam_name(fam), arm_name(arm), mc,
                   int(cm.stream_digest == c.stream_digest),
                   int(cm.commits == c.commits), (unsigned long long)c.tasks_done);
            // frozen vs observed acceptance-by-depth
            if (arm != Arm::Ord && !is_tree(arm)) {
                for (int d = 0; d < 4; ++d) {
                    double pr = fp.rate[f][ai][d];
                    double ob = c.acc_opp[d] ? double(c.acc_hit[d]) / double(c.acc_opp[d]) : 0.0;
                    double se = c.acc_opp[d]
                        ? std::sqrt(std::max(pr * (1 - pr), 1e-4) / double(c.acc_opp[d])) : 0.0;
                    double tol = 3.0 * se + 2.0 * fp.sd[f][ai][d] + 1e-3;
                    bool bad = c.acc_opp[d] >= 160 && std::fabs(ob - pr) > tol;
                    acc_cells++;
                    if (bad) acc_fail++;
                    printf("DEPTH %s %s d=%d frozen=%.6f obs=%.6f opp=%llu se=%.5f %s\n",
                           fam_name(fam), arm_name(arm), d, pr, ob,
                           (unsigned long long)c.acc_opp[d], se, bad ? "FAIL" : "ok");
                }
            }
        }
    }
    printf("BIND_TOTAL fails=%llu\n", (unsigned long long)bfails);
    printf("NEGCTL_TOTAL mutated=%llu failures=%llu\n", (unsigned long long)mut_steps_total,
           (unsigned long long)negctl_fail);
    printf("DEPTH_TOTAL cells=%llu failures=%llu\n", (unsigned long long)acc_cells,
           (unsigned long long)acc_fail);
    // positive control: corrupt draft before miss changes commits (one step search)
    {
        uint64_t changed = 0, tried = 0;
        for (int f = 0; f < NFAM; ++f) {
            TaskCtx ctx = make_task(Family(f), 900 + f);
            uint32_t anchor = ctx.pal[3];
            for (Arm arm : {Arm::K2, Arm::K3, Arm::TC2, Arm::TC3}) {
                ChainProp cp = build_chain(ctx, arm, 0, anchor, 2, h64(ctx.seed, 55), 1);
                RowLaw law[3];
                for (uint32_t r = 0; r < 3; ++r)
                    law[r] = make_row(ctx, r, r == 0 ? anchor : cp.draft[r - 1]);
                for (uint64_t S = 1; S < 40; ++S) {
                    Outcome a = chain_outcome(law, cp, 2, ctx.seed, S);
                    ChainProp bad = cp;
                    bad.draft[0] = bad.draft[0] == ctx.pal[5] ? ctx.pal[6] : ctx.pal[5];
                    Outcome b = chain_outcome(law, bad, 2, ctx.seed, S);
                    tried++;
                    if (b.visited != a.visited || b.rej_at != a.rej_at) changed++;
                }
            }
        }
        printf("POSCTL premiss_mutations tried=%llu changed=%llu\n",
               (unsigned long long)tried, (unsigned long long)changed);
    }
    printf("REFUSAL tree_shapes_refused=%llu\n", (unsigned long long)refusal_checks());
    reject_probe();
    return (bfails || negctl_fail || acc_fail) ? 1 : 0;
}
