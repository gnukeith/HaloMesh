// MA18: decoder challenged at equal completed workload, fixed history, priced proposal.
// D270's driver is compiled into this TU (its run_chain_step/run_stream are the control
// implementation) - no second D268 caller rewrite. Nothing in Q/ or V/ is modified.
#define main d270_main_unused
#include "d270.cpp"
#undef main

#include <chrono>

namespace ma18 {
using namespace d270;
using clk = std::chrono::steady_clock;

static constexpr uint32_t kTasks = 8;      // predeclared equal completed tasks per family
static constexpr uint32_t kUsers = 8;      // S=8: 8 users x 1 task
static constexpr uint64_t kPubBytes = 12;  // modelled publication event (token id + ordinal)
static constexpr double kWRow = 1.0, kWNode = 0.25, kWEnt = 0.05, kWProbe = 0.05,
                        kWDraw = 0.15, kWByte = 1.0 / 65536.0, kWRound = 2.0, kWStepRef = 8.0;
static constexpr uint64_t kSalt = 0x5EEDC0DE5EEDULL;
static constexpr uint32_t kSaltFrom = 64;

static inline double ns(clk::duration d) {
    return double(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
}

struct Tot {
    uint64_t steps = 0, rows = 0, visited = 0, unused = 0, commits = 0;
    uint64_t accepted = 0, bonus = 0, corr = 0, rej_early = 0, rej_late = 0;
    uint64_t prop_nodes = 0, prop_entries = 0, suffix_probes = 0, suffix_hits = 0;
    uint64_t tdraws = 0, acc_draws = 0, resid_draws = 0, bonus_draws = 0, prop_draws = 0;
    uint64_t journal_bytes = 0, ring_restore_rows = 0, comp_bytes = 0, replay_rows = 0;
    uint64_t plan_words = 0, plan_bytes = 0, gate_bytes = 0, packet_bytes = 0, q_bytes = 0;
    uint64_t pub_tokens = 0, pub_bytes = 0;
    uint64_t r_gate = 0, r_plan = 0, r_prop = 0, r_verify = 0;
    uint64_t tasks_done = 0, tokens_done = 0;
    uint64_t denials = 0, plan_fail = 0, v_refuse = 0, tree_unavailable = 0;
    uint64_t mismatch = 0, tape_diff = 0, law_fails = 0;
    uint64_t draw_dup = 0, draw_leak = 0, draw_missing = 0, pos_no_draw = 0;
    uint64_t draw_override = 0, diverged_streams = 0;
    uint64_t decisions = 0, cold_miss = 0;
    uint64_t digest = 1469598103934665603ULL;
    void mix_tok(uint32_t t) { digest = (digest ^ t) * 1099511628211ULL; }
    uint64_t bytes() const {
        return journal_bytes + comp_bytes + plan_bytes + gate_bytes + packet_bytes + q_bytes + pub_bytes;
    }
    uint64_t draws() const { return tdraws + acc_draws + resid_draws + bonus_draws + prop_draws; }
    uint64_t rounds() const { return r_gate + r_plan + r_prop + r_verify; }
    double cost0() const { // cost with w_step = 0
        return double(rows) * kWRow + double(prop_nodes) * kWNode + double(prop_entries) * kWEnt +
               double(suffix_probes) * kWProbe + double(draws()) * kWDraw +
               double(bytes()) * kWByte + double(rounds()) * kWRound;
    }
    double cost(double w_step) const { return cost0() + double(steps) * w_step; }
};

struct Sl { double prop = 0, plan = 0, verify = 0, commit = 0, pub = 0; double total() const {
    return prop + plan + verify + commit + pub; } };

struct Stream {
    TaskState ts;
    uint32_t tape[L_TASK]{};
    uint8_t drawcnt[L_TASK]{};
    uint8_t draftpos[L_TASK]{}; // position committed from an accepted draft (no target draw)
    bool diverged = false;      // a q-arm committed a law-equivalent token != serial tape
    bool done() const { return ts.emitted >= L_TASK; }
};

static inline uint64_t key_step(uint64_t S, uint32_t e, uint64_t salt, uint32_t salt_from) {
    return (salt && e >= salt_from) ? (S ^ salt) : S;
}

static void build_tape(Stream &s, uint64_t salt, uint32_t salt_from) {
    uint32_t prev = s.ts.prompt_last;
    for (uint32_t e = 0; e < L_TASK; ++e) {
        RowLaw r = make_row(s.ts.ctx, e, prev);
        uint32_t tok = sample_row(r, s.ts.ctx.seed, key_step(s.ts.base_step + e, e, salt, salt_from), 1, e);
        s.tape[e] = tok;
        prev = tok;
    }
}

static Stream make_stream(Family f, uint64_t seed, uint32_t idx, uint64_t salt, uint32_t salt_from) {
    Stream s;
    s.ts = make_task_state(f, seed, idx);
    build_tape(s, salt, salt_from);
    return s;
}

struct StepRes {
    uint32_t ncom = 0;
    uint32_t committed[64]{};
    uint32_t miss_depth = UINT32_MAX;
    uint32_t rows = 0;
    bool denied = false;
};

// One step on the valid caller path: propose() -> plan bind -> verify -> commit -> publish.
static StepRes step(Stream &s, Arm arm, uint32_t cap, Tot &t, Sl &sl, bool batch, bool mutate,
                    uint32_t *mut, uint64_t salt, uint32_t salt_from) {
    TaskState &ts = s.ts;
    const uint32_t e0 = ts.emitted;
    const uint64_t S = ts.base_step + e0;
    StepRes out;
    auto T0 = clk::now();
    StepInput in;
    in.arm = arm;
    in.row_cap = cap;
    in.propose_step = S;
    in.plan_step = S;
    uint32_t sbuf[512]{};
    uint32_t sn = 0;
    if (arm == Arm::Suffix) {
        sn = V::ngram_draft(ts.hist, sbuf, 128, 4);
        t.suffix_probes++;
    }
    StepProposal sp = propose(ts.ctx, in, e0, ts.prompt_last, 1, sbuf, sn);
    if (sp.is_tree || !sp.v_plan_ok) {
        t.tree_unavailable++;
        t.denials++;
        out.denied = true;
        return out;
    }
    const ChainProp &cp = sp.chain;
    const uint32_t rows_s = sp.rows;
    if (cp.kind == 1) { t.suffix_hits++; t.prop_nodes += cp.k; }
    else if (cp.kind >= 2) {
        uint32_t ent = (cp.kind == 3 ? 2u : SUP);
        t.prop_nodes += cp.k;
        t.prop_entries += uint64_t(cp.k) * ent;
        t.q_bytes += uint64_t(cp.k) * ent * 12ULL;
        t.prop_draws += cp.k;
    }
    auto T1 = clk::now();
    sl.prop += ns(T1 - T0);

    PlanBind pb = bind_chain_plan(ts, cp, rows_s, ts.prompt_last, e0, cap);
    t.plan_words += pb.words;
    t.plan_bytes += uint64_t(pb.words) * 4ULL * 2ULL;
    if (!pb.words_ok || !pb.roundtrip_ok) { t.plan_fail++; t.denials++; out.denied = true; return out; }
    if (!pb.v_ok) { t.v_refuse++; t.denials++; out.denied = true; return out; }
    if (!batch) {
        t.steps++;
        t.r_plan++;
        t.r_verify++;
        if (arm_learned(arm)) {
            t.r_gate++;
            t.gate_bytes += uint64_t(4u * (17u + 16u) + 8u) * 3u;
            t.packet_bytes += 3ULL * 8ULL * 1024ULL * 8ULL;
            t.r_prop += (arm_qchain(arm) ? (cp.k + 2u) : 1u);
        }
    }
    auto T2 = clk::now();
    sl.plan += ns(T2 - T1);

    RowLaw law[MAXD + 1];
    for (uint32_t r = 0; r < rows_s; ++r)
        law[r] = make_row(ts.ctx, e0 + r, r == 0 ? ts.prompt_last : cp.draft[r - 1]);
    uint32_t visited = 0;
    if (cp.kind == 0) {
        uint32_t y = sample_row(law[0], ts.ctx.seed, key_step(S, e0, salt, salt_from), 1, e0);
        t.tdraws++;
        s.drawcnt[e0]++;
        out.committed[out.ncom++] = y;
        visited = 1;
    } else if (cp.kind == 1) {
        std::vector<uint32_t> em;
        V::verify_one_hot(std::span<const uint32_t>(cp.draft, cp.k), L_TASK - e0, 0u, em,
                          [&](unsigned r, uint32_t *tk) -> hm_engine_status_t {
                              *tk = sample_row(law[r], ts.ctx.seed,
                                               key_step(S + r, e0 + r, salt, salt_from), 1, e0 + r);
                              t.tdraws++;
                              s.drawcnt[e0 + r]++;
                              return HM_ENGINE_OK;
                          });
        for (uint32_t y : em) out.committed[out.ncom++] = y;
        visited = out.ncom;
        if (visited == cp.k + 1) {
            t.accepted += cp.k;
            t.bonus++;
        } else {
            t.accepted += visited - 1;
            uint32_t r = visited - 1;
            t.corr++;
            out.miss_depth = r;
            if (r == 0) t.rej_early++;
            if (r + 1 == cp.k) t.rej_late++;
            if (mutate) {
                for (uint32_t j = r + 1; j < cp.k; ++j) {
                    uint32_t old = cp.draft[j];
                    const_cast<ChainProp &>(cp).draft[j] = old == 7 ? 8 : 7;
                    if (cp.draft[j] != old) (*mut)++;
                }
            }
        }
    } else {
        bool stopped = false;
        for (uint32_t r = 0; r <= cp.k && !stopped; ++r) {
            if (r == cp.k) {
                V::Rng vr(lossless_key(ts.ctx.seed, key_step(S + r, e0 + r, salt, salt_from), 1, e0 + r));
                uint32_t y = draw_from_p(law[r], vr);
                t.bonus_draws++;
                s.drawcnt[e0 + r]++;
                out.committed[out.ncom++] = y;
                visited++;
                t.bonus++;
                break;
            }
            V::Rng vr(lossless_key(ts.ctx.seed, key_step(S + r, e0 + r, salt, salt_from), 1, e0 + r));
            double u = vr.uniform01();
            t.acc_draws++;
            uint32_t d = cp.draft[r];
            double qd = q_of(cp.q[r], d);
            double pd = p_of(law[r], d);
            { // exact law parity: mechanism PMF == p on support
                double a = 0.0, rv2[SUP], z2 = 0.0;
                for (uint32_t i = 0; i < SUP; ++i) {
                    a += std::min(law[r].p[i], q_of(cp.q[r], law[r].ids[i]));
                    double d2 = law[r].p[i] - q_of(cp.q[r], law[r].ids[i]);
                    rv2[i] = d2 > 0 ? d2 : 0;
                    z2 += rv2[i];
                }
                for (uint32_t i = 0; i < SUP; ++i) {
                    double qi = q_of(cp.q[r], law[r].ids[i]);
                    double mech = std::min(law[r].p[i], qi) + (z2 > 0 ? (1.0 - a) * rv2[i] / z2 : 0.0);
                    if (std::fabs(mech - law[r].p[i]) > 1e-12) t.law_fails++;
                }
            }
            if (u * qd < pd) {
                out.committed[out.ncom++] = d;
                s.draftpos[e0 + r] = 1;
                visited++;
                t.accepted++;
                continue;
            }
            double rv[SUP], z = 0.0;
            for (uint32_t i = 0; i < SUP; ++i) {
                double qi = q_of(cp.q[r], law[r].ids[i]);
                rv[i] = law[r].p[i] - qi;
                if (rv[i] < 0.0) rv[i] = 0.0;
                z += rv[i];
            }
            if (!(z > 0.0)) { rv[0] += 1e-12; z += 1e-12; }
            double uu = vr.uniform01() * z, acc = 0.0;
            uint32_t y = law[r].ids[SUP - 1];
            for (uint32_t i = 0; i < SUP; ++i) {
                acc += rv[i];
                if (uu < acc) { y = law[r].ids[i]; break; }
            }
            t.resid_draws++;
            s.drawcnt[e0 + r]++;
            out.committed[out.ncom++] = y;
            visited++;
            t.corr++;
            out.miss_depth = r;
            if (r == 0) t.rej_early++;
            if (r + 1 == cp.k) t.rej_late++;
            stopped = true;
            if (mutate) {
                for (uint32_t j = r + 1; j < cp.k; ++j) {
                    uint32_t old = cp.draft[j];
                    const_cast<ChainProp &>(cp).draft[j] = old == 7 ? 8 : 7;
                    if (cp.draft[j] != old) (*mut)++;
                }
            }
        }
    }
    auto T3 = clk::now();
    sl.verify += ns(T3 - T2);

    t.rows += rows_s;
    t.visited += visited;
    t.unused += rows_s - visited;
    t.commits += visited;
    t.tokens_done += visited;
    bool spec = rows_s > 1;
    if (spec) {
        t.journal_bytes += uint64_t(rows_s) * kRowBytes;
        t.comp_bytes += 24576ULL;
    }
    uint32_t valid = V::spec_valid_rows(rows_s, out.ncom);
    uint32_t rej = rows_s - valid;
    if (spec && rej) {
        t.ring_restore_rows += std::min(rej, uint32_t(V::kWindow));
        t.replay_rows += valid;
    }
    bool qarm = arm_qchain(arm);
    for (uint32_t i = 0; i < out.ncom; ++i) {
        uint32_t tok = out.committed[i];
        if (tok != s.tape[e0 + i] && !s.diverged) {
            if (qarm) { t.tape_diff++; s.diverged = true; }
            else t.mismatch++;
        }
        ts.hist.append(tok, true);
        t.mix_tok(tok);
        ts.prompt_last = tok;
    }
    ts.emitted += out.ncom;
    auto T4 = clk::now();
    sl.commit += ns(T4 - T3);

    t.pub_tokens += out.ncom;
    t.pub_bytes += uint64_t(out.ncom) * kPubBytes;
    auto T5 = clk::now();
    sl.pub += ns(T5 - T4);
    out.rows = rows_s;
    return out;
}

static void audit_stream(const Stream &s, Tot &t) {
    if (s.diverged) t.diverged_streams++;
    for (uint32_t e = 0; e < L_TASK; ++e) {
        if (e < s.ts.emitted) {
            if (s.drawcnt[e] > 1) t.draw_dup++;
            if (s.draftpos[e] && s.drawcnt[e] > 0) t.draw_override++;
            if (s.drawcnt[e] == 0) {
                if (s.draftpos[e]) t.pos_no_draw++;
                else t.draw_missing++;
            }
        } else if (s.drawcnt[e] != 0) {
            t.draw_leak++;
        }
    }
}

// ----------------------------- policy -----------------------------------
static const Arm kPolArms[6] = {Arm::Ord, Arm::Suffix, Arm::K2, Arm::K3, Arm::TC2, Arm::TC3};

struct Pol {
    double ema[6]{};
    uint64_t n[6]{};
    uint32_t idx = 0;
    uint64_t ddigest = 1469598103934665603ULL;
};

static Arm pol_choose(Pol &p, uint32_t remaining, uint32_t *cap_out) {
    Arm a;
    if (remaining <= 1) a = Arm::Ord;             // no proposal can be valid at the last token
    else if (p.idx < 6) a = kPolArms[p.idx];      // deterministic round-robin exploration
    else {
        int best = -1;
        double bv = -1e300;
        for (int i = 0; i < 6; ++i) {
            if (p.n[i] == 0) continue;
            if (best < 0 || p.ema[i] > bv) { bv = p.ema[i]; best = i; }
        }
        a = (best < 0) ? Arm::Ord : kPolArms[best];
    }
    p.idx++;
    uint32_t cap = std::min(arm_rows(a), remaining);
    *cap_out = cap;
    p.ddigest = (p.ddigest ^ (uint64_t(a) + 1u) ^ (uint64_t(cap) << 8)) * 1099511628211ULL;
    return a;
}

static void pol_update(Pol &p, Arm a, double value, double cost) {
    int i = int(a);
    double r = cost > 0 ? value / cost : 0.0;
    p.ema[i] = (p.n[i] == 0) ? r : 0.7 * p.ema[i] + 0.3 * r;
    p.n[i]++;
}

// Disallowed counterfactual: chooses with knowledge of the future tape (power control only).
static Arm peek_choose(const Stream &s, uint32_t remaining, uint32_t *cap_out, Pol *shadow) {
    uint32_t e0 = s.ts.emitted;
    Arm best = Arm::Ord;
    uint32_t bestm = 0, bestrows = 1;
    for (int i = 0; i < 6; ++i) {
        Arm a = kPolArms[i];
        uint32_t cap = std::min(arm_rows(a), remaining);
        StepInput in;
        in.arm = a;
        in.row_cap = cap;
        in.propose_step = s.ts.base_step + e0;
        uint32_t sbuf[512]{};
        uint32_t sn = 0;
        if (a == Arm::Suffix) sn = V::ngram_draft(s.ts.hist, sbuf, 128, 4);
        StepProposal sp = propose(s.ts.ctx, in, e0, s.ts.prompt_last, 1, sbuf, sn);
        uint32_t m = 0;
        for (uint32_t r = 0; r < sp.chain.k && e0 + r < L_TASK; ++r)
            if (sp.chain.draft[r] == s.tape[e0 + r]) m++;
        if (m > bestm || (m == bestm && sp.rows < bestrows)) { best = a; bestm = m; bestrows = sp.rows; }
    }
    (void)shadow;
    *cap_out = std::min(arm_rows(best), remaining);
    return best;
}

// ----------------------------- runners ----------------------------------
struct RunOut {
    Tot t;
    Sl sl;
    uint64_t ddigest = 0;
    bool completed = false;
    uint32_t tasks = 0;
    double stream_max_ns = 0, stream_mean_ns = 0;
};

struct StepInfo { bool learned = false; uint32_t prop_rounds = 0; };

enum Mode { MOrd = 0, MSuffix, MK2, MK3, MTC2, MTC3, MPolicy, MNoPeek, MPeek };
static const char *mode_name(int m) {
    static const char *n[] = {"ord", "suffix", "k2", "k3", "tc2", "tc3", "policy", "nopeek", "peek"};
    return n[m];
}

static RunOut run_mode(Family f, const std::vector<uint64_t> &seeds, uint32_t S, int mode,
                       uint64_t salt, uint32_t salt_from, uint32_t *mut_total) {
    RunOut r;
    const uint32_t nstream = (S == 1) ? 1u : kUsers;
    std::vector<Stream> st;
    std::vector<Pol> pol(nstream);
    std::vector<double> stream_ns(nstream, 0.0);
    for (uint32_t u = 0; u < nstream; ++u) st.push_back(make_stream(f, seeds[u], u, salt, salt_from));
    uint32_t task_cursor = nstream;
    uint32_t started = nstream;
    auto drive = [&](uint32_t u, StepInfo &si) -> bool {
        Stream &s = st[u];
        if (s.done()) {
            if (started >= kTasks || task_cursor >= seeds.size()) return false;
            s = make_stream(f, seeds[task_cursor], task_cursor, salt, salt_from);
            pol[u] = Pol();
            task_cursor++;
            started++;
        }
        uint32_t remaining = L_TASK - s.ts.emitted;
        uint32_t cap = 1;
        Arm arm = Arm::Ord;
        if (mode <= MTC3) {
            arm = (mode == MOrd) ? Arm::Ord : (mode == MSuffix) ? Arm::Suffix
                  : (mode == MK2) ? Arm::K2 : (mode == MK3) ? Arm::K3
                  : (mode == MTC2) ? Arm::TC2 : Arm::TC3;
            cap = std::min(arm_rows(arm), remaining);
        } else if (mode == MPolicy || mode == MNoPeek) {
            arm = pol_choose(pol[u], remaining, &cap);
            r.ddigest = (r.ddigest ^ pol[u].ddigest) * 1099511628211ULL;
        } else {
            arm = peek_choose(s, remaining, &cap, &pol[u]);
        }
        r.t.decisions++;
        si.learned = arm_learned(arm);
        uint32_t knom = (arm == Arm::K2 || arm == Arm::TC2) ? 2u : 3u;
        uint32_t kq = arm_qchain(arm) ? std::min(knom, cap > 1 ? cap - 1 : 0u) : 0u;
        si.prop_rounds = arm_qchain(arm) ? (kq + 2u) : 1u;
        uint64_t before_rows = r.t.rows, before_nodes = r.t.prop_nodes, before_ent = r.t.prop_entries,
                 before_probe = r.t.suffix_probes, before_draws = r.t.draws(),
                 before_bytes = r.t.bytes(), before_rounds = r.t.rounds();
        StepRes so = step(s, arm, cap, r.t, r.sl, S > 1, false, mut_total, salt, salt_from);
        if (mode == MPolicy || mode == MNoPeek) {
            double dcost = double(r.t.rows - before_rows) * kWRow +
                           double(r.t.prop_nodes - before_nodes) * kWNode +
                           double(r.t.prop_entries - before_ent) * kWEnt +
                           double(r.t.suffix_probes - before_probe) * kWProbe +
                           double(r.t.draws() - before_draws) * kWDraw +
                           double(r.t.bytes() - before_bytes) * kWByte +
                           double(r.t.rounds() - before_rounds) * kWRound + kWStepRef;
            pol_update(pol[u], arm, double(so.ncom), dcost);
        }
        if (s.done()) {
            audit_stream(s, r.t);
            r.tasks++;
        }
        return true;
    };
    while (r.tasks < kTasks) {
        bool any = false, learned = false;
        uint32_t max_prop = 0;
        for (uint32_t u = 0; u < nstream; ++u) {
            StepInfo one;
            auto t0 = clk::now();
            bool did = drive(u, one);
            stream_ns[u] += ns(clk::now() - t0);
            if (did) {
                any = true;
                learned |= one.learned;
                max_prop = std::max(max_prop, one.prop_rounds);
            }
        }
        if (!any) break;
        if (S > 1) { // one batch step: gate/plan/verify rounds and the learned packet are shared
            r.t.steps++;
            r.t.r_plan++;
            r.t.r_verify++;
            r.t.r_gate++;
            r.t.gate_bytes += uint64_t(4u * (17u + 16u * S) + 8u) * 3u;
            if (learned) {
                r.t.packet_bytes += 3ULL * 8ULL * 1024ULL * 8ULL;
                r.t.r_prop += max_prop;
            }
        }
    }
    r.completed = (r.tasks == kTasks) && (r.t.tokens_done == uint64_t(kTasks) * L_TASK);
    double sum = 0.0;
    for (double v : stream_ns) { sum += v; r.stream_max_ns = std::max(r.stream_max_ns, v); }
    r.stream_mean_ns = nstream ? sum / double(nstream) : 0.0;
    return r;
}

// --------------------------- controls -----------------------------------
static void ctrl_d270_equal_rows(Family f) {
    static const Arm arms[6] = {Arm::Ord, Arm::Suffix, Arm::K2, Arm::K3, Arm::TC2, Arm::TC3};
    for (Arm a : arms) {
        Counters c;
        run_stream(f, a, eval_seeds(f), W_ROWS, c, false, nullptr, true);
        printf("CTRL_D270 fam=%s arm=%s rows=%llu commits=%llu tasks=%llu tokens=%llu partial=%llu\n",
               fam_name(f), arm_name(a), (unsigned long long)c.rows, (unsigned long long)c.commits,
               (unsigned long long)c.tasks_done, (unsigned long long)c.tokens_done,
               (unsigned long long)c.tokens_partial);
    }
}

static void xcheck(Family f, uint64_t seed, uint32_t idx) {
    static const Arm arms[6] = {Arm::Ord, Arm::Suffix, Arm::K2, Arm::K3, Arm::TC2, Arm::TC3};
    for (Arm a : arms) {
        TaskState ta = make_task_state(f, seed, idx);
        Stream sb = make_stream(f, seed, idx, 0, 0);
        Counters ca;
        Tot tb;
        Sl sl;
        uint64_t diff_tokens = 0, diff_counters = 0;
        for (uint32_t i = 0; i < 40 && ta.emitted < L_TASK; ++i) {
            uint32_t cap = std::min(arm_rows(a), L_TASK - ta.emitted);
            StepOut sa = run_chain_step(ta, a, ca, cap, false, nullptr);
            StepRes sb2 = step(sb, a, cap, tb, sl, false, false, nullptr, 0, 0);
            if (sa.ncom != sb2.ncom) diff_counters++;
            for (uint32_t j = 0; j < sa.ncom && j < sb2.ncom; ++j)
                if (sa.committed[j] != sb2.committed[j]) diff_tokens++;
        }
        printf("XCHK fam=%s arm=%s token_diff=%llu counter_diff=%llu rows=%llu/%llu commits=%llu/%llu\n",
               fam_name(f), arm_name(a), (unsigned long long)diff_tokens, (unsigned long long)diff_counters,
               (unsigned long long)ca.rows, (unsigned long long)tb.rows,
               (unsigned long long)ca.commits, (unsigned long long)tb.commits);
    }
}

static void tape_control(Family f, uint64_t seed, uint32_t idx) {
    Stream s = make_stream(f, seed, idx, 0, 0);
    uint64_t diff = 0;
    for (uint32_t e = 0; e < L_TASK; ++e) diff += (s.tape[e] != s.ts.serial[e]);
    printf("TAPE_CTRL fam=%s seed=%llu diff=%llu\n", fam_name(f), (unsigned long long)seed,
           (unsigned long long)diff);
}

static void tree_census(Family f, uint64_t seed, uint32_t idx) {
    static const Arm trees[3] = {Arm::Tree4, Arm::Tree8, Arm::Tree16};
    for (Arm a : trees) {
        Stream s = make_stream(f, seed, idx, 0, 0);
        Tot t;
        Sl sl;
        StepRes r = step(s, a, arm_rows(a), t, sl, false, false, nullptr, 0, 0);
        printf("UNAVAIL fam=%s arm=%s denied=%d tree_unavailable=%llu denials=%llu\n",
               fam_name(f), arm_name(a), r.denied ? 1 : 0, (unsigned long long)t.tree_unavailable,
               (unsigned long long)t.denials);
    }
}

static void falsify(Family f, const std::vector<uint64_t> &seeds) {
    // (a) post-miss mutation must not change committed tokens
    uint32_t mut = 0;
    RunOut a = run_mode(f, seeds, 1, MPolicy, 0, 0, &mut);
    Tot tmut;
    Sl slmut;
    uint64_t changed = 0;
    std::vector<uint32_t> base_tokens;
    {
        Stream s = make_stream(f, seeds[0], 0, 0, 0);
        Pol p;
        std::vector<uint32_t> got;
        while (!s.done()) {
            uint32_t cap = 1;
            Arm arm = pol_choose(p, L_TASK - s.ts.emitted, &cap);
            uint64_t r0 = tmut.rows, n0 = tmut.prop_nodes, e0c = tmut.prop_entries,
                     p0 = tmut.suffix_probes, d0 = tmut.draws(), b0 = tmut.bytes(), q0 = tmut.rounds();
            StepRes so = step(s, arm, cap, tmut, slmut, false, true, &mut, 0, 0);
            double dcost = double(tmut.rows - r0) * kWRow + double(tmut.prop_nodes - n0) * kWNode +
                           double(tmut.prop_entries - e0c) * kWEnt +
                           double(tmut.suffix_probes - p0) * kWProbe +
                           double(tmut.draws() - d0) * kWDraw + double(tmut.bytes() - b0) * kWByte +
                           double(tmut.rounds() - q0) * kWRound + kWStepRef;
            pol_update(p, arm, double(so.ncom), dcost);
            for (uint32_t i = 0; i < so.ncom; ++i) got.push_back(so.committed[i]);
        }
        base_tokens = got;
    }
    {
        Stream s = make_stream(f, seeds[0], 0, 0, 0);
        Pol p;
        Tot t2;
        Sl sl2;
        std::vector<uint32_t> got;
        while (!s.done()) {
            uint32_t cap = 1;
            Arm arm = pol_choose(p, L_TASK - s.ts.emitted, &cap);
            uint64_t r0 = t2.rows, n0 = t2.prop_nodes, e0c = t2.prop_entries, p0 = t2.suffix_probes,
                     d0 = t2.draws(), b0 = t2.bytes(), q0 = t2.rounds();
            StepRes so = step(s, arm, cap, t2, sl2, false, false, nullptr, 0, 0);
            double dcost = double(t2.rows - r0) * kWRow + double(t2.prop_nodes - n0) * kWNode +
                           double(t2.prop_entries - e0c) * kWEnt + double(t2.suffix_probes - p0) * kWProbe +
                           double(t2.draws() - d0) * kWDraw + double(t2.bytes() - b0) * kWByte +
                           double(t2.rounds() - q0) * kWRound + kWStepRef;
            pol_update(p, arm, double(so.ncom), dcost);
            for (uint32_t i = 0; i < so.ncom; ++i) got.push_back(so.committed[i]);
        }
        for (size_t i = 0; i < got.size() && i < base_tokens.size(); ++i)
            if (got[i] != base_tokens[i]) changed++;
    }
    printf("FALSIFY_MUT fam=%s mutated=%u changed_tokens=%llu\n", fam_name(f), mut,
           (unsigned long long)changed);

    // (b) no-peek: mutating every position >= cut must not change decisions before the cut
    uint64_t dd_clean = 0, dd_salt = 0;
    {
        Stream s = make_stream(f, seeds[0], 0, 0, 0);
        Pol p;
        Tot t;
        Sl sl;
        uint64_t h = 1469598103934665603ULL;
        while (s.ts.emitted < kSaltFrom) {
            uint32_t cap = 1;
            Arm arm = pol_choose(p, L_TASK - s.ts.emitted, &cap);
            h = (h ^ (uint64_t(arm) + 1u) ^ (uint64_t(cap) << 8)) * 1099511628211ULL;
            StepRes so = step(s, arm, cap, t, sl, false, false, nullptr, 0, 0);
            pol_update(p, arm, double(so.ncom), double(so.rows) + kWStepRef);
        }
        dd_clean = h;
    }
    {
        Stream s = make_stream(f, seeds[0], 0, kSalt, kSaltFrom);
        Pol p;
        Tot t;
        Sl sl;
        uint64_t h = 1469598103934665603ULL;
        while (s.ts.emitted < kSaltFrom) {
            uint32_t cap = 1;
            Arm arm = pol_choose(p, L_TASK - s.ts.emitted, &cap);
            h = (h ^ (uint64_t(arm) + 1u) ^ (uint64_t(cap) << 8)) * 1099511628211ULL;
            StepRes so = step(s, arm, cap, t, sl, false, false, nullptr, kSalt, kSaltFrom);
            pol_update(p, arm, double(so.ncom), double(so.rows) + kWStepRef);
        }
        dd_salt = h;
    }
    // power: the peeking counterfactual must differ somewhere
    uint64_t peek_diff = 0;
    {
        Stream s = make_stream(f, seeds[0], 0, 0, 0);
        Pol p;
        Tot t;
        Sl sl;
        while (!s.done()) {
            uint32_t cap = 1;
            Arm pa = peek_choose(s, L_TASK - s.ts.emitted, &cap, &p);
            uint32_t cap2 = 1;
            Arm na = pol_choose(p, L_TASK - s.ts.emitted, &cap2);
            if (pa != na) peek_diff++;
            StepRes so = step(s, pa, cap, t, sl, false, false, nullptr, 0, 0);
            pol_update(p, pa, double(so.ncom), double(so.rows) + kWStepRef);
        }
    }
    printf("FALSIFY_NOPEEK fam=%s decision_digest_clean=%llu salted=%llu identical=%d peek_diff=%llu\n",
           fam_name(f), (unsigned long long)dd_clean, (unsigned long long)dd_salt,
           dd_clean == dd_salt ? 1 : 0, (unsigned long long)peek_diff);
    (void)a;
}

static void micro_cold_miss(Family f, const std::vector<uint64_t> &seeds) {
    for (uint64_t seed : seeds) {
        Stream base = make_stream(f, seed, 0, 0, 0);
        Tot tord;
        Sl slord;
        while (base.ts.emitted < L_TASK - 2) {
            step(base, Arm::Ord, 1, tord, slord, false, false, nullptr, 0, 0);
        }
        // fixed history: every arm starts from this identical prefix
        StepInput in;
        in.arm = Arm::K3;
        in.row_cap = 2;
        in.propose_step = base.ts.base_step + base.ts.emitted;
        StepProposal sp = propose(base.ts.ctx, in, base.ts.emitted, base.ts.prompt_last, 1, nullptr, 0);
        bool cold = sp.chain.k >= 1 && sp.chain.draft[0] != base.tape[base.ts.emitted];
        if (!cold) continue;
        static const Arm arms[6] = {Arm::Ord, Arm::Suffix, Arm::K2, Arm::K3, Arm::TC2, Arm::TC3};
        for (Arm a : arms) {
            Stream s = base;
            Tot t;
            Sl sl;
            uint32_t cap = std::min(arm_rows(a), L_TASK - s.ts.emitted);
            StepRes r = step(s, a, cap, t, sl, false, false, nullptr, 0, 0);
            printf("MICRO fam=%s seed=%llu e0=%u arm=%s rows=%u commits=%u unused=%llu miss=%d "
                   "cold_miss=%d remaining_after=%u steps_to_finish=%u\n",
                   fam_name(f), (unsigned long long)seed, L_TASK - 2, arm_name(a), r.rows, r.ncom,
                   (unsigned long long)(r.rows - r.ncom), r.miss_depth != UINT32_MAX ? 1 : 0,
                   r.miss_depth == 0 ? 1 : 0, L_TASK - s.ts.emitted,
                   (L_TASK - s.ts.emitted) + 1u);
        }
        return;
    }
    printf("MICRO fam=%s none_found=1\n", fam_name(f));
}

// --------------------------- crossovers ---------------------------------
static void crossovers(Family f, uint32_t S, const std::vector<RunOut> &runs, const int *modes,
                       int nmodes) {
    for (int i = 0; i < nmodes; ++i) {
        const RunOut &A = runs[size_t(i)];
        double lo = 0.0, hi = 1e300;
        bool dominates = true;
        char buf[512];
        int off = 0;
        for (int j = 0; j < nmodes; ++j) {
            if (i == j) continue;
            const RunOut &B = runs[size_t(j)];
            double cA = A.t.cost0(), cB = B.t.cost0();
            double dS = double(A.t.steps) - double(B.t.steps);
            if (dS == 0.0) { // equal step count: decided at every w_step by cost0
                if (!(cA < cB)) { dominates = false; hi = -1e9; }
                continue;
            }
            double w = (cB - cA) / dS; // A beats B for w_step > w when dS<0, else for w < w
            if (dS < 0) { if (w > lo) lo = w; }
            else { if (w < hi) hi = w; if (w < 0) dominates = false; }
            off += snprintf(buf + off, sizeof(buf) - size_t(off), " %s:w*=%.3f", mode_name(modes[j]), w);
        }
        dominates = (lo < hi);
        printf("CROSS fam=%s S=%u arm=%s cost0=%.3f steps=%llu rows=%llu beats_all=%d "
               "w_lo=%.3f w_hi=%.3f at_ref=%.3f |%s\n",
               fam_name(f), S, mode_name(modes[i]), A.t.cost0(), (unsigned long long)A.t.steps,
               (unsigned long long)A.t.rows, dominates ? 1 : 0, lo, hi,
               A.t.cost(kWStepRef), buf);
    }
}

static std::vector<uint64_t> fresh_seeds(Family f) {
    std::vector<uint64_t> v;
    for (uint32_t i = 0; i < 12; ++i) v.push_back(600000ULL + uint64_t(int(f)) * 10000ULL + i * 37ULL);
    return v;
}

static void freeze(const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
    fprintf(fp, "# MA18_FROZEN_V1 tasks=%u len=%u users=1,%u\n", kTasks, L_TASK, kUsers);
    for (int fi = 0; fi < NFAM; ++fi) {
        Family f = Family(fi);
        fprintf(fp, "SEEDS %s", fam_name(f));
        for (uint64_t s : fresh_seeds(f)) fprintf(fp, " %llu", (unsigned long long)s);
        fprintf(fp, "\n");
    }
    fprintf(fp, "WEIGHTS row=1 step=%.1f node=%.2f ent=%.2f probe=%.2f draw=%.2f byte=1/65536 "
                "round=%.1f pubbytes=%llu\n",
            kWStepRef, kWNode, kWEnt, kWProbe, kWDraw, kWRound, (unsigned long long)kPubBytes);
    fprintf(fp, "POLICY arms=ord,suffix,k2,k3,tc2,tc3 explore=6 ema=0.7 last_token_forces=ord\n");
    fprintf(fp, "SALT 0x%llx from=%u\n", (unsigned long long)kSalt, kSaltFrom);
    fprintf(fp, "PRED winner_edit=suffix winner_code=ord winner_reason=k3 winner_prose=k3\n");
    // strongest compatible two-choice chosen on D270 calibration seeds only
    for (int fi = 0; fi < NFAM; ++fi) {
        Family f = Family(fi);
        std::vector<uint64_t> cs = calib_seeds(f);
        RunOut r2 = run_mode(f, cs, 1, MTC2, 0, 0, nullptr);
        RunOut r3 = run_mode(f, cs, 1, MTC3, 0, 0, nullptr);
        const char *pick = (r2.t.rows <= r3.t.rows) ? "tc2" : "tc3";
        fprintf(fp, "TCSTRONG %s %s calib_rows_tc2=%llu calib_rows_tc3=%llu\n", fam_name(f), pick,
                (unsigned long long)r2.t.rows, (unsigned long long)r3.t.rows);
    }
    fclose(fp);
    printf("FROZEN written %s\n", path);
}

static void eval(const char *frozen_path) {
    (void)frozen_path;
    static const int modes[9] = {MOrd, MSuffix, MK2, MK3, MTC2, MTC3, MPolicy, MNoPeek, MPeek};
    for (int fi = 0; fi < NFAM; ++fi) {
        Family f = Family(fi);
        std::vector<uint64_t> seeds = fresh_seeds(f);
        printf("== family %s seeds %llu..%llu tasks=%u len=%u ==\n", fam_name(f),
               (unsigned long long)seeds.front(), (unsigned long long)seeds.back(), kTasks, L_TASK);
        ctrl_d270_equal_rows(f);
        xcheck(f, seeds[0], 0);
        tape_control(f, seeds[0], 0);
        tree_census(f, seeds[0], 0);
        for (uint32_t S : {1u, 8u}) {
            std::vector<RunOut> runs;
            for (int m = 0; m < 9; ++m) {
                RunOut r = run_mode(f, seeds, S, modes[m], 0, 0, nullptr);
                runs.push_back(r);
                printf("MAIN fam=%s S=%u mode=%s completed=%d tasks=%u tokens=%llu rows=%llu "
                       "steps=%llu commits=%llu accepted=%llu bonus=%llu corr=%llu unused=%llu "
                       "cost0=%.3f costref=%.3f denials=%llu mismatch=%llu tape_diff=%llu "
                       "law_fails=%llu draw_dup=%llu draw_leak=%llu draw_missing=%llu "
                       "pos_no_draw=%llu draw_override=%llu diverged=%llu\n",
                       fam_name(f), S, mode_name(modes[m]), r.completed ? 1 : 0, r.tasks,
                       (unsigned long long)r.t.tokens_done, (unsigned long long)r.t.rows,
                       (unsigned long long)r.t.steps, (unsigned long long)r.t.commits,
                       (unsigned long long)r.t.accepted, (unsigned long long)r.t.bonus,
                       (unsigned long long)r.t.corr, (unsigned long long)r.t.unused, r.t.cost0(),
                       r.t.cost(kWStepRef), (unsigned long long)r.t.denials,
                       (unsigned long long)r.t.mismatch, (unsigned long long)r.t.tape_diff,
                       (unsigned long long)r.t.law_fails, (unsigned long long)r.t.draw_dup,
                       (unsigned long long)r.t.draw_leak, (unsigned long long)r.t.draw_missing,
                       (unsigned long long)r.t.pos_no_draw, (unsigned long long)r.t.draw_override,
                       (unsigned long long)r.t.diverged_streams);
                printf("DETAIL fam=%s S=%u mode=%s prop_nodes=%llu prop_entries=%llu probes=%llu "
                       "hits=%llu tdraws=%llu acc=%llu resid=%llu bonus_d=%llu prop_d=%llu "
                       "journal=%llu restore=%llu comp=%llu replay=%llu plan_words=%llu gate=%llu "
                       "packet=%llu qbytes=%llu pub_tok=%llu pub_bytes=%llu rounds=%llu digest=%llu\n",
                       fam_name(f), S, mode_name(modes[m]), (unsigned long long)r.t.prop_nodes,
                       (unsigned long long)r.t.prop_entries, (unsigned long long)r.t.suffix_probes,
                       (unsigned long long)r.t.suffix_hits, (unsigned long long)r.t.tdraws,
                       (unsigned long long)r.t.acc_draws, (unsigned long long)r.t.resid_draws,
                       (unsigned long long)r.t.bonus_draws, (unsigned long long)r.t.prop_draws,
                       (unsigned long long)r.t.journal_bytes,
                       (unsigned long long)r.t.ring_restore_rows, (unsigned long long)r.t.comp_bytes,
                       (unsigned long long)r.t.replay_rows, (unsigned long long)r.t.plan_words,
                       (unsigned long long)r.t.gate_bytes, (unsigned long long)r.t.packet_bytes,
                       (unsigned long long)r.t.q_bytes, (unsigned long long)r.t.pub_tokens,
                       (unsigned long long)r.t.pub_bytes, (unsigned long long)r.t.rounds(),
                       (unsigned long long)r.t.digest);
                printf("TIME fam=%s S=%u mode=%s prop_ns=%.0f plan_ns=%.0f verify_ns=%.0f "
                       "commit_ns=%.0f pub_ns=%.0f total_ns=%.0f stream_max_ns=%.0f "
                       "stream_mean_ns=%.0f\n",
                       fam_name(f), S, mode_name(modes[m]), r.sl.prop, r.sl.plan, r.sl.verify,
                       r.sl.commit, r.sl.pub, r.sl.total(), r.stream_max_ns, r.stream_mean_ns);
            }
            crossovers(f, S, runs, modes, 8); // legal arms only; peek is a disallowed bound
            {
                const RunOut &pk = runs[size_t(MPeek)];
                int bi = 0;
                for (int i = 1; i < 8; ++i)
                    if (runs[size_t(i)].t.cost(kWStepRef) < runs[size_t(bi)].t.cost(kWStepRef)) bi = i;
                printf("PEEKBOUND fam=%s S=%u peek_costref=%.3f best_legal=%s best_legal_costref=%.3f "
                       "gap=%.3f\n",
                       fam_name(f), S, pk.t.cost(kWStepRef), mode_name(modes[bi]),
                       runs[size_t(bi)].t.cost(kWStepRef),
                       runs[size_t(bi)].t.cost(kWStepRef) - pk.t.cost(kWStepRef));
            }
        }
        falsify(f, seeds);
        micro_cold_miss(f, seeds);
    }
}
} // namespace ma18

int main(int argc, char **argv) {
    if (argc >= 3 && std::string(argv[1]) == "freeze") { ma18::freeze(argv[2]); return 0; }
    if (argc >= 3 && std::string(argv[1]) == "eval") { ma18::eval(argv[2]); return 0; }
    fprintf(stderr, "usage: %s freeze <out> | eval <frozen>\n", argv[0]);
    return 2;
}
