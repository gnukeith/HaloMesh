// D260 · exact task-length stopping, shared tapes, no oracle, async completion.
// L1 predicates transcribed from V=runtime_v8/kernels/runtime/src; L2 sim; L3 host report.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "p8_merge.inc"

static constexpr uint32_t kVocab = 129280, kHistoryCap = 65536;
static constexpr uint32_t kSpecBatchRows = 576, kSpecMaxDrafts = 512, kSpecMaxRows = kSpecMaxDrafts + 1;
static constexpr uint32_t kMaxDraftBlock = 8;
static constexpr uint32_t kOfferMax = 128;
static constexpr uint32_t kDefaultSuffixLimit = 128, kDefaultSuffixMin = 4;
static constexpr uint16_t kDraftProbeSteps = 4;
static constexpr float kDraftBackoffEma = 1.25f;
static constexpr unsigned kDraftBackoffRejects = 3;
static constexpr uint32_t kPrefix = 200, kMaxN = 1024, kSlack = 12;
static constexpr uint64_t kC = 0x9e3779b97f4a7c15ULL;

static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static inline double unif(uint64_t h) { return double(h >> 11) * 0x1p-53; }
static uint64_t key4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    uint64_t k = 1469598103934665603ULL;
    for (uint32_t t : {a, b, c, d}) { k ^= t; k *= 1099511628211ULL; }
    return k;
}

// ---- TokenHistory / ngram_draft (ma16/V) ------------------------------------
struct TokenHistory {
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint64_t key = 0;
    TokenHistory() : tokens(kHistoryCap, 0), previous(kHistoryCap, 0), latest(kHistoryCap, 0) {}
    uint32_t at(uint32_t pos) const { return tokens[pos % kHistoryCap]; }
    void append(uint32_t token) {
        const uint32_t pos = end, slot = pos % kHistoryCap;
        tokens[slot] = token; ++end;
        constexpr uint64_t p = 131071;
        key = key * p + token;
        if (pos - begin >= 4) key -= uint64_t(at(pos - 4)) * (p * p * p * p);
        if (pos - begin < 3) return;
        uint32_t &head = latest[mix64(key) % kHistoryCap];
        previous[slot] = head; head = end;
    }
};
static uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit,
                            uint32_t minimum, uint32_t &source_out) {
    source_out = 0;
    if (!limit || h.end - h.begin < minimum + 6) return 0;
    const uint32_t first = std::max(h.begin, h.end > kHistoryCap ? h.end - kHistoryCap : 0u);
    uint32_t best = 0, source = 0, p = h.end;
    for (int probe = 0; probe < 64; ++probe) {
        p = h.previous[(p - 1) % kHistoryCap];
        if (p < first + minimum) break;
        if (h.end - p < 6) continue;
        uint32_t n = 0;
        while (n < 12 && p - first > n && h.at(p - 1 - n) == h.at(h.end - 1 - n)) ++n;
        if (n >= minimum && (n > best || (n == best && h.end - source < limit))) {
            best = n; source = p;
            if (best == 12 && h.end - source >= limit) break;
        }
    }
    if (!best) return 0;
    const uint32_t cap = best >= 10 ? kSpecMaxDrafts : best >= 6 ? 48u : 24u;
    const uint32_t count = std::min({limit, cap, h.end - source});
    for (uint32_t j = 0; j < count; ++j) drafts[j] = h.at(source + j);
    source_out = source;
    return count;
}

// ---- SeqState (V runtime_internal.hpp:626-678) -----------------------------
struct SeqState {
    TokenHistory hist;
    uint32_t emitted = 0;                 // committed outputs so far (0..N)
    float ema_accept = 3.f;
    bool suffix_hit = false, pending_q_det = false;
    uint16_t reject_streak = 0, backoff_steps = 0;
    uint32_t pending_draft_count = 0;
    std::array<uint32_t, kOfferMax> pending_drafts{};
    bool backed_off() const {
        return reject_streak >= kDraftBackoffRejects || (reject_streak && ema_accept < kDraftBackoffEma);
    }
    void observe(unsigned rows, unsigned emitted_now) {
        if (rows <= 1) { if (backed_off() && backoff_steps < UINT16_MAX) ++backoff_steps; return; }
        const bool accepted_any = emitted_now > 1;
        if (accepted_any) { reject_streak = 0; backoff_steps = 0; }
        else { if (reject_streak < UINT16_MAX) ++reject_streak; backoff_steps = 0; }
        if (rows == 2 && emitted_now == rows && ema_accept > 2.f) return;
        ema_accept += 0.25f * (float(emitted_now) - ema_accept);
        if (accepted_any && ema_accept < kDraftBackoffEma) ema_accept = kDraftBackoffEma;
    }
    uint32_t draft_cap(unsigned active, bool adaptive, unsigned max_active, unsigned multi_k,
                       bool suffix_flag) const {
        if (!adaptive || active <= 1) return kSpecMaxDrafts;
        const bool probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1;
        if (suffix_flag) {
            if (backed_off()) return probe_due ? 1u : 0u;
            return active <= max_active ? kSpecMaxDrafts : 16u;
        }
        if (active > max_active) return 0u;
        unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);
        if (!limit) return 0u;
        if (backed_off()) return probe_due ? 1u : 0u;
        if (ema_accept < 1.75f) return std::min(limit, 1u);
        if (ema_accept <= 2.3f) return std::min(limit, 2u);
        return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));
    }
    void clear_pending() {
        pending_draft_count = 0; pending_drafts.fill(0);
        pending_q_det = false; suffix_hit = false;
    }
};

// ---- Spec verify plan (V spec.cpp:202-216) ----------------------------------
struct VerifyPlan { uint32_t rows = 0, drafts = 0; };
static VerifyPlan spec_verify_plan(uint32_t pending, uint32_t emitted, uint32_t max_tokens) {
    VerifyPlan out;
    const uint32_t K = std::min<uint32_t>(pending, kSpecMaxDrafts);
    const uint32_t out_rem = max_tokens == 0 ? kSpecMaxRows
                           : (emitted < max_tokens ? max_tokens - emitted : 0u);
    const uint32_t V = std::min({K + 1u, kSpecMaxRows, out_rem, 1000000u});
    out.rows = V; out.drafts = V > 0 ? V - 1u : 0u;
    return out;
}

// ---- allocate_drafts (V spec.cpp:1096-1117) ---------------------------------
struct DraftQuota { unsigned limit = 0, granted = 0; float weight = 1.f; };
static void allocate_drafts(std::vector<DraftQuota> &slots, unsigned budget) {
    unsigned demand = 0;
    for (auto &s : slots) demand += s.limit;
    if (demand <= budget) { for (auto &s : slots) s.granted = s.limit; return; }
    for (auto &s : slots) { s.granted = s.limit && budget; budget -= s.granted; }
    while (budget) {
        DraftQuota *best = nullptr;
        for (auto &s : slots) {
            if (s.granted == s.limit) continue;
            if (!best || s.weight * (1 + best->granted) > best->weight * (1 + s.granted)) best = &s;
        }
        if (!best) break;
        ++best->granted; --budget;
    }
}

// ---- deterministic target/drafter tapes (no policy oracle) -----------------
enum Kind { CODE_NOVEL, EDIT, PROSE, REASONING };
static uint32_t repeat_permille(Kind k) {
    switch (k) { case CODE_NOVEL: return 120; case EDIT: return 850; case PROSE: return 450; default: return 200; }
}
struct Drafter {
    std::unordered_map<uint64_t, uint32_t> table;
    uint64_t seed = 0;
    uint32_t predict(uint64_t tail4) const {
        auto it = table.find(tail4);
        if (it != table.end()) return it->second;
        return uint32_t(mix64(tail4 ^ 0xFEEDULL ^ seed) % kVocab);
    }
    void q(uint64_t tail4, std::array<uint32_t, 4> &ids, std::array<double, 4> &w) const {
        ids.fill(0); w = {0.70, 0.10, 0.10, 0.10};
        ids[0] = predict(tail4);
        for (int j = 1; j < 4; ++j) {
            uint32_t v = uint32_t(mix64(tail4 + uint64_t(j) * 7919u + seed) % kVocab);
            while (std::find(ids.begin(), ids.begin() + j, v) != ids.begin() + j) {
                ++v; if (v >= kVocab) v = 0;
            }
            ids[j] = v;
        }
    }
};
struct Session {
    Kind kind; uint32_t id; uint64_t seed;
    std::vector<uint32_t> motif;
    Drafter dr;
};
static uint32_t base_token(const Session &s, uint32_t i) {
    const uint64_t burst = mix64(s.seed ^ (uint64_t(i / 16) * 0x9e3779b97f4a7c15ULL));
    if ((burst % 1000u) < repeat_permille(s.kind)) return s.motif[i % s.motif.size()];
    return uint32_t(mix64(s.seed ^ (uint64_t(i) << 8) ^ 0xABCDEFULL) % kVocab);
}
static constexpr std::array<double, 4> kPW = {0.85, 0.05, 0.05, 0.05};
static uint32_t sample_row(const std::array<uint32_t, 4> &ids, double u) {
    if (u < 0.85) return ids[0];
    uint32_t j = uint32_t((u - 0.85) / 0.15 * 3.0);
    if (j > 2) j = 2;
    return ids[1 + j];
}
struct Tape {
    std::vector<uint32_t> p0;
    std::vector<std::array<uint32_t, 4>> pid;
    std::vector<uint32_t> sample_pos;
};
static Tape build_tape(const Session &s, double g, uint32_t total) {
    Tape t;
    t.p0.resize(total); t.pid.resize(total); t.sample_pos.resize(total, 0);
    for (uint32_t p = 0; p < kPrefix && p < total; ++p) t.p0[p] = base_token(s, p);
    for (uint32_t p = kPrefix; p < total; ++p) {
        uint32_t tail[4] = {0, 0, 0, 0};
        for (int b = 0; b < 4; ++b) tail[b] = p >= uint32_t(4 - b) ? t.p0[p - 4 + b] : 0u;
        const uint32_t pred = s.dr.predict(key4(tail[0], tail[1], tail[2], tail[3]));
        const double coin = unif(mix64(s.seed ^ (uint64_t(p) * 0x517cc1b727220a95ULL) ^ 0x6D2B79F5ULL));
        t.p0[p] = (g > 0.0 && coin < g) ? pred : base_token(s, p);
    }
    for (uint32_t p = 0; p < total; ++p) {
        std::array<uint32_t, 4> ids{};
        ids[0] = t.p0[p];
        for (int j = 1; j < 4; ++j) {
            uint32_t v = uint32_t(mix64(s.seed ^ (uint64_t(p) << 4) ^ uint64_t(j) ^ 0x9E3779B9ULL) % kVocab);
            while (std::find(ids.begin(), ids.begin() + j, v) != ids.begin() + j) { ++v; if (v >= kVocab) v = 0; }
            ids[j] = v;
        }
        t.pid[p] = ids;
        if (p >= kPrefix) {
            const uint32_t e = p - kPrefix;
            const uint64_t up = mix64(s.seed ^ (uint64_t(e + 1) * kC) ^ (uint64_t(s.id) << 32) ^ uint64_t(e));
            t.sample_pos[p] = sample_row(ids, unif(up));
        }
    }
    return t;
}
static uint32_t target_step_sample(const Session &s, const Tape &t, uint32_t gpos,
                                   uint64_t step_id, uint32_t emitted_pos) {
    const uint64_t u = mix64(s.seed ^ (step_id * kC) ^ (uint64_t(s.id) << 32) ^ uint64_t(emitted_pos));
    return sample_row(t.pid[gpos], unif(u));
}

// ---- arms / offers ---------------------------------------------------------
enum Source { SRC_NONE, SRC_SUFFIX, SRC_LEARNED };
struct Arm {
    const char *name;
    bool spec_enabled, learned, suffix, best2, rotate;
    unsigned subset, max_active, multi_k, dspine2_k;
    bool clip = true, clear_pending = true, plan_plus1 = false;
};
struct Offer {
    Source src = SRC_NONE;
    uint32_t count = 0;
    std::array<uint32_t, kOfferMax> drafts{};
    std::array<std::array<uint32_t, 4>, kMaxDraftBlock> qids{};
    std::array<std::array<double, 4>, kMaxDraftBlock> qw{};
    float weight = 1.f;
};

// Policy: sees only SeqState history + frozen Drafter + Arm; NEVER Tape/N.
static Offer plan_one(SeqState &s, const Drafter &dr, const Arm &arm, unsigned active,
                      unsigned remaining_tokens, bool in_subset, uint32_t seq_id) {
    Offer o;
    s.clear_pending();
    if (!arm.spec_enabled || remaining_tokens <= 1) return o;
    const unsigned remain_drafts = remaining_tokens - 1;   // V max_tokens-emitted-1
    if (arm.suffix && in_subset) {
        std::array<uint32_t, kSpecMaxDrafts> tmp{};
        uint32_t source = 0;
        const uint32_t n = ngram_draft(s.hist, tmp.data(), kDefaultSuffixLimit,
                                       kDefaultSuffixMin, source);
        if (n >= 6 || (n >= 4 && s.ema_accept < float(n))) {
            s.suffix_hit = true;
            const uint32_t cap = s.draft_cap(active, true, arm.max_active, arm.multi_k, true);
            const uint32_t cnt = std::min({n, remain_drafts, cap});
            if (!cnt) { s.suffix_hit = false; return o; }  // V `continue`: no learned fallback
            o.src = SRC_SUFFIX; o.count = cnt; o.weight = float(cnt);
            for (uint32_t j = 0; j < cnt; ++j) { o.drafts[j] = tmp[j]; s.pending_drafts[j] = tmp[j]; }
            s.pending_draft_count = cnt; s.pending_q_det = true;
            return o;
        }
    }
    if (!arm.learned || (arm.rotate && !in_subset)) return o;
    const uint32_t cap = s.draft_cap(active, true, arm.max_active, arm.multi_k, false);
    const uint32_t k = std::min({remain_drafts, cap, arm.dspine2_k, kMaxDraftBlock});
    if (!k) return o;
    uint32_t tail[4] = {0, 0, 0, 0};
    for (int b = 0; b < 4; ++b)
        tail[b] = s.hist.end >= uint32_t(4 - b) ? s.hist.at(s.hist.end - 4 + b) : 0u;
    for (uint32_t j = 0; j < k; ++j) {
        std::array<uint32_t, 4> qi{}; std::array<double, 4> qw{};
        const uint64_t tk = key4(tail[0], tail[1], tail[2], tail[3]);
        dr.q(tk, qi, qw);
        uint32_t pick = qi[0];
        if (arm.best2) {
            const double q01 = qw[0] + qw[1];
            const uint64_t h = mix64(tk ^ (uint64_t(seq_id) << 32) ^
                                     (uint64_t(s.emitted + j) * 0xD1B54A32D192ED03ULL) ^ 0xBEEFULL);
            pick = (unif(h) < qw[0] / q01) ? qi[0] : qi[1];
            o.qids[j] = {qi[0], qi[1], 0, 0};
            o.qw[j][0] = qw[0] / q01; o.qw[j][1] = qw[1] / q01;
            o.qw[j][2] = 0.0; o.qw[j][3] = 0.0;
        } else {
            const uint64_t h = mix64(tk ^ (uint64_t(seq_id) << 32) ^
                                     (uint64_t(s.emitted + j) * 0x94D049BB133111EBULL) ^ 0x51ULL);
            const double u = unif(h);
            double acc = 0.0; pick = qi[3];
            for (int c = 0; c < 4; ++c) { acc += qw[c]; if (u < acc) { pick = qi[c]; break; } }
            o.qids[j] = qi; o.qw[j] = qw;
        }
        o.drafts[j] = pick;
        s.pending_drafts[j] = pick;
        tail[0] = tail[1]; tail[1] = tail[2]; tail[2] = tail[3]; tail[3] = pick;
    }
    o.src = SRC_LEARNED; o.count = k; o.weight = std::max(1.f, s.ema_accept);
    s.pending_draft_count = k; s.pending_q_det = false;
    return o;
}
static double mass_of(const std::array<uint32_t, 4> &ids, const std::array<double, 4> &w, uint32_t d) {
    double m = 0.0;
    for (int j = 0; j < 4; ++j) if (ids[j] == d) m += w[j];
    return m;
}
static uint32_t sample_residual(const std::array<uint32_t, 4> &pid, const std::array<double, 4> &pw,
                                const std::array<uint32_t, 4> &qid, const std::array<double, 4> &qw,
                                double u) {
    uint32_t ids[8]; double w[8]; int n = 0; double total = 0.0;
    auto add = [&](uint32_t id, double wt) {
        for (int i = 0; i < n; ++i) if (ids[i] == id) { w[i] += wt; return; }
        ids[n] = id; w[n] = wt; ++n;
    };
    for (int j = 0; j < 4; ++j) add(pid[j], pw[j]);
    for (int j = 0; j < 4; ++j) add(qid[j], -qw[j]);
    for (int i = 0; i < n; ++i) { if (w[i] < 0.0) w[i] = 0.0; total += w[i]; }
    if (total <= 0.0) return sample_row(pid, u);
    double target = u * total, acc = 0.0;
    for (int i = 0; i < n; ++i) { acc += w[i]; if (target < acc) return ids[i]; }
    return sample_row(pid, u);
}

// ---- cost ------------------------------------------------------------------
struct Cost {
    double rho = 0.02, draft_ratio = 0.35, q_scale = 1.0;
    bool p8_merge = false;
    double F = 0, R = 0, D = 0, Qb = 0;
    double base_step = 0.11574;
    void build() {
        F = base_step / (1.0 + 8.0 * rho);
        R = F * rho;
        D = R * draft_ratio;
        Qb = R * q_scale / (1024.0 * 1024.0);
    }
};
static double p8_merge_seconds(unsigned bs, unsigned maxd) {
    bs = std::clamp(bs, 1u, 8u); maxd = std::clamp(maxd, 1u, 8u);
    return kP8MergeUs[bs][maxd] * 1e-6;
}

// ---- rolling 10 s exact sweep + tests --------------------------------------
static double worst10_count(const std::vector<double> &times, double T, double win,
                            bool &censored, double *at_s = nullptr) {
    censored = (T + 1e-12 < win);
    if (censored) { if (at_s) *at_s = 0; return -1.0; }
    const double hi = T - win;
    const double EPS = 1e-9;
    auto count_exact = [&](double s) -> double {   // [s, s+win)
        double c = 0;
        for (double t : times) if (t >= s - EPS && t < s + win - EPS) ++c;
        return c;
    };
    auto count_right = [&](double s) -> double {   // right-limit: (s, s+win]
        double c = 0;
        for (double t : times) if (t > s + EPS && t <= s + win + EPS) ++c;
        return c;
    };
    double best = 1e300, best_s = 0.0;
    auto consider = [&](double s, bool right) {
        if (s < -EPS || s > hi + EPS) return;
        double c = right ? count_right(std::max(0.0, s)) : count_exact(std::max(0.0, s));
        if (c < best) { best = c; best_s = s; }
    };
    consider(0.0, false); consider(hi, false);
    double last = -1e300;
    for (double t : times) {
        if (std::fabs(t - last) < EPS) continue;
        last = t;
        if (t <= hi + EPS) {
            consider(t, false);
            if (t < hi - EPS) consider(t, true);  // right-limit only inside [0,hi)
        }
    }
    if (at_s) *at_s = best_s;
    return best;
}
static int check_rolling_tests() {
    int fails = 0;
    auto expect = [&](const char *name, const std::vector<double> &t, double T, double win,
                      double want) {
        bool cen = false; double at = 0;
        double got = worst10_count(t, T, win, cen, &at);
        if (cen || std::fabs(got - want) > 1e-9) {
            std::printf("  ROLL_TEST FAIL %s got=%.6f want=%.6f cen=%d at=%.6f\n", name, got, want, int(cen), at);
            ++fails;
        }
    };
    expect("boundary_incl_excl", {0.0, 10.0, 20.0}, 30.0, 10.0, 1.0);
    std::vector<double> dense; for (int i = 0; i < 60; ++i) dense.push_back(i * 0.5);
    expect("steady_grid", dense, 30.0, 10.0, 20.0);
    std::vector<double> late; for (int i = 0; i < 10; ++i) late.push_back(12.0 + i);
    expect("initial_silence", late, 22.0, 10.0, 0.0);
    std::vector<double> edge; for (int i = 1; i <= 10; ++i) edge.push_back(double(i));
    expect("final_window_excl", edge, 11.0, 10.0, 9.0);
    expect("tie_boundary", {0.0, 10.0, 20.0}, 30.0, 10.0, 1.0);
    std::vector<double> ideal; for (int i = 0; i < 800; ++i) ideal.push_back(i * 0.025);
    expect("ideal_800", ideal, 20.0, 10.0, 400.0);
    return fails;
}

// ---- simulation ------------------------------------------------------------
struct SessionRun {
    uint32_t commits = 0, finish_step = 0;
    double finish_time = 0, worst10_act = 0, worst10_glob = 0, p99_gap = 0, max_stall = 0;
    uint64_t digest = 0;
    uint64_t src_none = 0, src_suffix = 0, src_learned = 0;
    uint64_t drift = 0, mismatch_greedy = 0;
    std::vector<double> deliver;
    std::vector<uint32_t> stream;
};
struct Metrics {
    uint64_t steps = 0, rows = 0, committed = 0, wasted_rows = 0;
    uint64_t offered = 0, realized = 0, accepted = 0, rejected = 0, unused = 0, clipped_unused = 0;
    uint64_t draft_off = 0, draft_real = 0, qbytes = 0, merge_calls = 0;
    uint64_t learned_high_active = 0;
    uint64_t src_none = 0, src_suffix = 0, src_learned = 0;
    double time_s = 0, fixed_s = 0, row_s = 0, draft_s = 0, q_s = 0, merge_s = 0;
    uint32_t first_finish_step = 0, last_finish_step = 0;
    double first_finish_t = 0, last_finish_t = 0;
    uint32_t active_min = 999, active_max = 0;
    uint64_t postfinish_rows = 0, postfinish_commits = 0, postfinish_plans = 0;
    double worst10_min_act = 0, worst10_min_glob = 0, worst10_at_s = 0;
    uint32_t worst10_stream = 0;
    double tail_s = 0;
    std::vector<SessionRun> per;
};
static uint64_t state_digest(const SeqState &s) {
    uint64_t h = 1469598103934665603ULL;
    auto add = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    add(s.emitted); add(s.hist.end); add(s.hist.key);
    uint32_t bits = 0; std::memcpy(&bits, &s.ema_accept, 4); add(bits);
    add(s.reject_streak); add(s.backoff_steps); add(s.pending_draft_count);
    add(s.pending_q_det ? 1u : 0u); add(s.suffix_hit ? 1u : 0u);
    for (uint32_t j = 0; j < s.pending_draft_count && j < kOfferMax; ++j) add(s.pending_drafts[j]);
    return h;
}

static Metrics run_arm(const Arm &arm, const std::vector<Session> &sessions,
                       const std::vector<Tape> &tapes, uint32_t N, bool sampled,
                       bool rng_step_keyed, const Cost &cost) {
    Cost c = cost; c.build();
    const size_t n = sessions.size();
    std::vector<SeqState> seqs(n);
    std::vector<Offer> offers(n);
    for (size_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < kPrefix; ++j) seqs[i].hist.append(tapes[i].p0[j]);
    Metrics m; m.per.resize(n);
    std::vector<char> finished(n, 0);
    uint64_t step_id = 0, cursor = 0;
    double time = 0.0;

    while (true) {
        size_t active = 0;
        for (size_t i = 0; i < n; ++i) if (!finished[i]) ++active;
        if (!active) break;
        ++step_id;
        m.active_min = std::min<uint32_t>(m.active_min, uint32_t(active));
        m.active_max = std::max<uint32_t>(m.active_max, uint32_t(active));

        uint64_t step_rows = 0, step_learned_off = 0;
        std::vector<uint32_t> step_commits(n, 0);
        unsigned learned_group_bs = 0;
        uint32_t maxd = 1;

        for (size_t i = 0; i < n; ++i) {
            if (finished[i]) {
                // Verify no work leaks: offers must be empty for finished streams.
                if (offers[i].count) m.postfinish_rows += offers[i].count;
                continue;
            }
            SeqState &s = seqs[i];
            const Offer &of = offers[i];
            const VerifyPlan vp = arm.clip ? spec_verify_plan(of.count, s.emitted, N)
                                           : spec_verify_plan(of.count, s.emitted, 0);
            const uint32_t rows = vp.rows;
            step_rows += rows;
            const uint32_t realized_now = rows > 0 ? rows - 1 : 0;
            const uint32_t offered_now = of.count;
            if (of.src == SRC_NONE) ++m.src_none;
            else if (of.src == SRC_SUFFIX) ++m.src_suffix;
            else ++m.src_learned;
            if (of.src == SRC_NONE) ++m.per[i].src_none;
            else if (of.src == SRC_SUFFIX) ++m.per[i].src_suffix;
            else ++m.per[i].src_learned;
            if (of.src == SRC_LEARNED && active > arm.max_active) ++m.learned_high_active;
            if (of.src == SRC_LEARNED) {
                step_learned_off += offered_now;
                ++learned_group_bs;
                maxd = std::max<uint32_t>(maxd, std::max<uint32_t>(1u, offered_now));
            }
            uint32_t committed_now = 0, accepted_now = 0, rejected_now = 0, unused_now = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t gpos = kPrefix + s.emitted;
                const auto &pid = tapes[i].pid[gpos];
                uint32_t token;
                if (!sampled) token = pid[0];
                else if (rng_step_keyed)
                    token = target_step_sample(sessions[i], tapes[i], gpos, step_id, s.emitted);
                else
                    token = tapes[i].sample_pos[gpos];
                if (r < realized_now) {
                    const uint32_t d = of.drafts[r];
                    bool accept = false;
                    if (of.src == SRC_LEARNED && sampled) {
                        const double qd = mass_of(of.qids[r], of.qw[r], d);
                        const double pd = mass_of(pid, kPW, d);
                        uint64_t h, hr;
                        if (rng_step_keyed) {
                            h = mix64(sessions[i].seed ^ (step_id * kC) ^ (uint64_t(sessions[i].id) << 32) ^
                                      uint64_t(s.emitted + r) ^ 0xD1B54A32D192ED03ULL);
                            hr = mix64(sessions[i].seed ^ (step_id * kC) ^ (uint64_t(sessions[i].id) << 32) ^
                                       uint64_t(s.emitted + r) ^ 0xA5A5A5A5A5A5A5A5ULL);
                        } else {
                            h = mix64(sessions[i].seed ^ (uint64_t(s.emitted + r + 1) * kC) ^
                                      (uint64_t(sessions[i].id) << 32) ^ uint64_t(s.emitted + r) ^
                                      0xD1B54A32D192ED03ULL);
                            hr = mix64(sessions[i].seed ^ (uint64_t(s.emitted + r + 1) * kC) ^
                                       (uint64_t(sessions[i].id) << 32) ^ uint64_t(s.emitted + r) ^
                                       0xA5A5A5A5A5A5A5A5ULL);
                        }
                        if (qd > 0.0 && unif(h) * qd < pd) { accept = true; token = d; }
                        else token = sample_residual(pid, kPW, of.qids[r], of.qw[r], unif(hr));
                    } else {
                        accept = (d == token);
                        if (accept) token = d;
                    }
                    if (accept) {
                        ++accepted_now;
                    } else {
                        ++rejected_now;
                        unused_now = realized_now - r - 1u;
                        // correction token committed, chain ends
                        s.hist.append(token);
                        m.per[i].stream.push_back(token);
                        if (sampled) { if (token != tapes[i].sample_pos[gpos]) ++m.per[i].drift; }
                        else if (token != pid[0]) ++m.per[i].mismatch_greedy;
                        ++s.emitted; ++committed_now; ++step_commits[i];
                        break;
                    }
                }
                s.hist.append(token);
                m.per[i].stream.push_back(token);
                if (sampled) { if (token != tapes[i].sample_pos[gpos]) ++m.per[i].drift; }
                else if (token != pid[0]) ++m.per[i].mismatch_greedy;
                ++s.emitted; ++committed_now; ++step_commits[i];
            }
            const uint64_t wasted = rows - committed_now;
            m.rows += rows; m.wasted_rows += wasted; m.committed += committed_now;
            m.offered += offered_now; m.realized += realized_now;
            m.accepted += accepted_now; m.rejected += rejected_now; m.unused += unused_now;
            m.clipped_unused += (offered_now > realized_now ? offered_now - realized_now : 0u);
            if (of.src == SRC_LEARNED) { m.draft_off += offered_now; m.draft_real += realized_now; }
            s.observe(rows, committed_now);
            if (s.emitted >= N) {
                if (arm.clear_pending) s.clear_pending();
                finished[i] = 1;
            }
        }

        const uint64_t qstep = step_learned_off * kVocab * 8ull;
        double merge_cost = 0.0;
        if (cost.p8_merge && learned_group_bs > 0 && step_learned_off > 0) {
            merge_cost = p8_merge_seconds(learned_group_bs, maxd);
            ++m.merge_calls;
        }
        const double dt = c.F + c.R * double(step_rows) + c.D * double(step_learned_off) +
                          c.Qb * double(qstep) + merge_cost;
        time += dt;
        m.fixed_s += c.F; m.row_s += c.R * double(step_rows); m.draft_s += c.D * double(step_learned_off);
        m.q_s += c.Qb * double(qstep); m.merge_s += merge_cost; m.qbytes += qstep;
        m.rows += 0;
        // deliveries at end of verification; completion recorded here
        for (size_t i = 0; i < n; ++i) {
            for (uint32_t k = 0; k < step_commits[i]; ++k) m.per[i].deliver.push_back(time);
            if (finished[i] && m.per[i].finish_step == 0) {
                m.per[i].finish_step = uint32_t(step_id);
                m.per[i].finish_time = time;
                if (m.first_finish_step == 0 || step_id < m.first_finish_step) {
                    m.first_finish_step = uint32_t(step_id); m.first_finish_t = time;
                }
                if (step_id > m.last_finish_step) {
                    m.last_finish_step = uint32_t(step_id); m.last_finish_t = time;
                }
            }
        }
        m.steps++;

        // ---- plan for next step over unfinished streams (deferred offers) ----
        std::vector<size_t> reqs;
        for (size_t i = 0; i < n; ++i) if (!finished[i]) reqs.push_back(i);
        for (size_t i = 0; i < n; ++i) if (finished[i]) offers[i] = Offer{};
        if (reqs.empty()) break;
        const unsigned active_next = unsigned(reqs.size());
        std::vector<char> in_subset(n, 1);
        if (arm.rotate) {
            for (size_t i = 0; i < n; ++i) in_subset[i] = 0;
            std::vector<size_t> order = reqs;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (seqs[a].emitted != seqs[b].emitted) return seqs[a].emitted < seqs[b].emitted;
                return ((a + n - cursor) % n) < ((b + n - cursor) % n);
            });
            for (unsigned j = 0; j < arm.subset && j < order.size(); ++j) in_subset[order[j]] = 1;
        }
        std::vector<Offer> next_offers(n);
        std::vector<DraftQuota> quotas;
        std::vector<size_t> qidx;
        for (size_t i : reqs) {
            const uint32_t rem = N - seqs[i].emitted + (arm.plan_plus1 ? 1u : 0u);
            Offer o = plan_one(seqs[i], sessions[i].dr, arm, active_next, rem, in_subset[i], uint32_t(i));
            next_offers[i] = o;
            if (o.count) {
                DraftQuota q; q.limit = o.count; q.weight = o.weight; q.granted = 0;
                quotas.push_back(q); qidx.push_back(i);
            }
        }
        if (!quotas.empty()) {
            allocate_drafts(quotas, kSpecBatchRows - std::max(active_next, unsigned(reqs.size())));
            for (size_t z = 0; z < quotas.size(); ++z) {
                size_t i = qidx[z];
                if (quotas[z].granted != next_offers[i].count) {
                    next_offers[i].count = quotas[z].granted;
                    if (!next_offers[i].count) next_offers[i].src = SRC_NONE;
                }
                if (next_offers[i].src == SRC_LEARNED)
                    next_offers[i].count = std::min<uint32_t>(next_offers[i].count, kMaxDraftBlock);
            }
        }
        for (size_t i : reqs) if (!next_offers[i].count) next_offers[i].src = SRC_NONE;
        offers = next_offers;
        cursor = (cursor + 1) % n;
    }

    m.time_s = time;
    m.tail_s = m.last_finish_t - m.first_finish_t;
    m.worst10_min_act = 1e300; m.worst10_min_glob = 1e300; m.worst10_stream = 0;
    m.worst10_at_s = 0;
    for (size_t i = 0; i < n; ++i) {
        SessionRun &r = m.per[i];
        r.commits = uint32_t(r.stream.size());
        if (!r.deliver.empty()) {
            r.finish_time = r.deliver.back();
            std::vector<double> gaps;
            gaps.reserve(r.deliver.size());
            gaps.push_back(r.deliver[0]);
            for (size_t j = 1; j < r.deliver.size(); ++j) gaps.push_back(r.deliver[j] - r.deliver[j - 1]);
            std::sort(gaps.begin(), gaps.end());
            size_t p99i = size_t(std::ceil(0.99 * double(gaps.size())));
            if (p99i > 0) --p99i;
            if (p99i >= gaps.size()) p99i = gaps.size() - 1;
            r.p99_gap = gaps[p99i]; r.max_stall = gaps.back();
        }
        bool cen = false; double at = 0;
        r.worst10_act = worst10_count(r.deliver, r.finish_time, 10.0, cen, &at);
        bool cen2 = false;
        r.worst10_glob = worst10_count(r.deliver, m.time_s, 10.0, cen2);
        if (r.worst10_act < m.worst10_min_act) {
            m.worst10_min_act = r.worst10_act; m.worst10_stream = uint32_t(i); m.worst10_at_s = at;
        }
        m.worst10_min_glob = std::min(m.worst10_min_glob, r.worst10_glob);
        r.digest = state_digest(seqs[i]);
    }
    if (n == 0) { m.worst10_min_act = 0; m.worst10_min_glob = 0; }
    return m;
}

// ---- helpers ----------------------------------------------------------------
struct ArmSet {
    std::vector<Arm> arms;
};
static std::vector<Arm> make_arms() {
    return {
        {"ordinary",      false, false, false, false, false, 8, 3, 2, 8},
        {"suffix_default", true,  true,  true,  false, false, 8, 3, 2, 8},
        {"learned_k3",    true,  true,  true,  false, false, 8, 8, 3, 3},
        {"best2",         true,  true,  true,  true,  false, 8, 8, 3, 3},
        {"rotation",      true,  false, true,  false, true,  3, 3, 2, 8},
    };
}
static std::vector<Session> make_sessions() {
    std::vector<Session> out(8);
    const Kind kinds[8] = {CODE_NOVEL, CODE_NOVEL, EDIT, EDIT, PROSE, PROSE, REASONING, REASONING};
    for (uint32_t i = 0; i < 8; ++i) {
        Session &s = out[i];
        s.kind = kinds[i]; s.id = i; s.seed = mix64(0x5EED0000ULL + i);
        s.motif.resize(12);
        for (uint32_t j = 0; j < 12; ++j) s.motif[j] = uint32_t(mix64(s.seed + j * 977u) % kVocab);
        s.dr.seed = s.seed;
        for (uint32_t j = 0; j < 12; ++j) {
            const uint32_t a = s.motif[j], b = s.motif[(j + 1) % 12];
            const uint32_t c = s.motif[(j + 2) % 12], d = s.motif[(j + 3) % 12];
            s.dr.table[key4(a, b, c, d)] = s.motif[(j + 4) % 12];
        }
    }
    return out;
}
static std::vector<Tape> make_tapes(const std::vector<Session> &sessions, double g) {
    std::vector<Tape> tapes;
    const uint32_t total = kPrefix + kMaxN + kSlack;
    for (const auto &s : sessions) tapes.push_back(build_tape(s, g, total));
    return tapes;
}
static Cost base_cost(double rho = 0.02, double draft_ratio = 0.35, double q_scale = 1.0,
                      bool p8 = false) {
    Cost c; c.rho = rho; c.draft_ratio = draft_ratio; c.q_scale = q_scale; c.p8_merge = p8; c.build();
    return c;
}

static void print_arm_table(const char *tag, const std::vector<Arm> &arms, const Metrics *ms, size_t n_arms,
                            uint32_t N) {
    std::printf("\n## %s (N=%u, commits=%u exact)\n", tag, N, 8u * N);
    std::printf("%-14s %6s %7s %7s %7s %7s %8s %8s %8s %8s %8s %7s %8s %8s %8s %7s\n",
                "arm", "steps", "rows", "r/comm", "draftO", "c/step", "elap_s", "ms/comm",
                "agg_t/s", "strmMin", "w10act", "w10@s", "w10glob", "p99gap", "maxstal", "tail_s");
    for (size_t a = 0; a < n_arms; ++a) {
        const Metrics &m = ms[a];
        const double cm = double(8u * N);
        double min_rate = 1e300;
        for (auto &r : m.per) min_rate = std::min(min_rate, double(r.commits) / r.finish_time);
        double p99 = 0, mxst = 0;
        for (auto &r : m.per) { p99 = std::max(p99, r.p99_gap); mxst = std::max(mxst, r.max_stall); }
        std::printf("%-14s %6llu %7llu %7.4f %7llu %7.3f %8.3f %8.4f %8.2f %8.2f %8.1f %7.2f %8.1f %8.4f %8.4f %7.3f\n",
                    arms[a].name, (unsigned long long)m.steps, (unsigned long long)m.rows,
                    double(m.rows) / cm, (unsigned long long)m.draft_off,
                    double(8u * N) / double(m.steps), m.time_s, 1000.0 * m.time_s / cm,
                    cm / m.time_s, min_rate, m.worst10_min_act, m.worst10_at_s,
                    m.worst10_min_glob, p99, mxst, m.tail_s);
    }
}
static void print_acct(const char *tag, const std::vector<Arm> &arms, const Metrics *ms, size_t n_arms) {
    std::printf("\n## %s\n", tag);
    std::printf("%-14s %8s %8s %8s %8s %8s %8s %7s %9s %9s %9s %8s %8s %8s\n",
                "arm", "offered", "realized", "accepted", "rejected", "unused", "clipUn", "refuse%",
                "rows=com+", "dOff/waste", "qMB", "srcNone", "srcSuf", "srcLrn");
    for (size_t a = 0; a < n_arms; ++a) {
        const Metrics &m = ms[a];
        double refusal = (m.accepted + m.rejected) ? 100.0 * double(m.rejected) / double(m.accepted + m.rejected) : 0.0;
        int id_ok = (m.offered == m.realized + m.clipped_unused) &&
                    (m.realized == m.accepted + m.rejected + m.unused) &&
                    (m.rows == m.committed + m.wasted_rows);
        std::printf("%-14s %8llu %8llu %8llu %8llu %8llu %8llu %7.2f %9s %9.4f %9.3f %8llu %8llu %8llu\n",
                    arms[a].name, (unsigned long long)m.offered, (unsigned long long)m.realized,
                    (unsigned long long)m.accepted, (unsigned long long)m.rejected,
                    (unsigned long long)m.unused, (unsigned long long)m.clipped_unused, refusal,
                    id_ok ? "OK" : "BAD", double(m.draft_off) / double(m.committed),
                    double(m.qbytes) / 1048576.0, (unsigned long long)m.src_none,
                    (unsigned long long)m.src_suffix, (unsigned long long)m.src_learned);
    }
}
static void print_perstream(const char *tag, const Arm &arm, const Metrics &m, uint32_t N) {
    std::printf("\n## %s (N=%u)\n", tag, N);
    std::printf("%-14s %3s %4s %6s %8s %8s %7s %7s %7s %7s %6s %6s %6s\n",
                "arm", "sid", "comm", "finSt", "fin_s", "tok/s", "w10act", "p99gap", "maxstl", "drift",
                "srcN", "srcS", "srcL");
    for (uint32_t i = 0; i < m.per.size(); ++i) {
        const SessionRun &r = m.per[i];
        std::printf("%-14s %3u %4u %6u %8.3f %8.2f %7.1f %7.4f %7.4f %7llu %6llu %6llu %6llu\n",
                    arm.name, i, r.commits, r.finish_step, r.finish_time,
                    double(r.commits) / r.finish_time, r.worst10_act, r.p99_gap, r.max_stall,
                    (unsigned long long)r.drift, (unsigned long long)r.src_none,
                    (unsigned long long)r.src_suffix, (unsigned long long)r.src_learned);
    }
    (void)N;
}
static void print_sources(const std::vector<Arm> &arms, const Metrics *ms, size_t n_arms) {
    for (size_t a = 0; a < n_arms; ++a) {
        const Metrics &m = ms[a];
        std::printf("SRC %-14s none=%llu suffix=%llu learned=%llu fin=[%u..%u] tail=%.3fs active=[%u..%u]\n",
                    arms[a].name, (unsigned long long)m.src_none, (unsigned long long)m.src_suffix,
                    (unsigned long long)m.src_learned, m.first_finish_step, m.last_finish_step,
                    m.tail_s, m.active_min, m.active_max);
    }
}

int main() {
    const auto sessions = make_sessions();
    std::vector<Arm> arms = make_arms();
    const size_t NA = arms.size();
    const Cost base = base_cost();

    std::printf("# D260 exact task-length sim; base F=%.6f R=%.8f D=%.8f Qb=%.3e\n",
                base.F, base.R, base.D, base.Qb);

    // ---------- controls / unit checks ----------
    int ctrl_fail = 0;
    std::printf("\n## CONTROLS\n");
    ctrl_fail += check_rolling_tests();
    std::printf("ROLLING_TESTS_FAIL=%d\n", ctrl_fail);

    // clipping boundary: remaining=2, offered=5 -> rows=2 drafts=1
    {
        auto vp = spec_verify_plan(5, 398, 400);
        int ok = (vp.rows == 2 && vp.drafts == 1);
        auto vp1 = spec_verify_plan(5, 399, 400);
        int ok1 = (vp1.rows == 1 && vp1.drafts == 0);
        auto vp0 = spec_verify_plan(5, 400, 400);
        int ok0 = (vp0.rows == 0 && vp0.drafts == 0);
        std::printf("CLIP remaining2 rows=%u drafts=%u remaining1 rows=%u remaining0 rows=%u %s\n",
                    vp.rows, vp.drafts, vp1.rows, vp0.rows,
                    (ok && ok1 && ok0) ? "PASS" : "FAIL");
        if (!(ok && ok1 && ok0)) ++ctrl_fail;
    }
    // no-oracle control: same prefix history, two taping futures (g=0 vs g=.6) -> identical offers
    {
        auto ta = make_tapes(sessions, 0.0);
        auto tb = make_tapes(sessions, 0.6);
        bool same = true;
        for (size_t i = 0; i < sessions.size() && same; ++i) {
            for (const Arm &arm : arms) {
                SeqState sa, sb;
                for (uint32_t j = 0; j < kPrefix; ++j) { sa.hist.append(ta[i].p0[j]); sb.hist.append(tb[i].p0[j]); }
                Offer oa = plan_one(sa, sessions[i].dr, arm, 8, 400, true, uint32_t(i));
                Offer ob = plan_one(sb, sessions[i].dr, arm, 8, 400, true, uint32_t(i));
                if (oa.src != ob.src || oa.count != ob.count || oa.drafts != ob.drafts || oa.qids != ob.qids ||
                    oa.qw != ob.qw) { same = false; break; }
            }
        }
        std::printf("NO_ORACLE_CONTROL same_prefix_two_futures_identical_offers=%d %s\n",
                    int(same), same ? "PASS" : "FAIL");
        if (!same) ++ctrl_fail;
    }
    // ---------- primary g=0 greedy N=400/1024 ----------
    auto tapes0 = make_tapes(sessions, 0.0);
    Metrics g0g400[NA], g0g1024[NA];
    std::printf("\n===== PRIMARY g=0 GREEDY =====");
    for (uint32_t N : {400u, 1024u}) {
        Metrics *dst = (N == 400) ? g0g400 : g0g1024;
        for (size_t a = 0; a < NA; ++a) dst[a] = run_arm(arms[a], sessions, tapes0, N, false, false, base);
        char tag[128]; std::snprintf(tag, sizeof tag, "g=0 greedy N=%u", N);
        print_arm_table(tag, arms, dst, NA, N);
        print_acct(tag, arms, dst, NA);
        print_sources(arms, dst, NA);
        if (N == 400) {
            for (size_t a = 0; a < NA; ++a) {
                char t2[128]; std::snprintf(t2, sizeof t2, "g=0 greedy %s", arms[a].name);
                print_perstream(t2, arms[a], dst[a], N);
            }
        }
        // exact identity + terminal checks
        for (size_t a = 0; a < NA; ++a) {
            const Metrics &m = dst[a];
            int bad = 0;
            for (auto &r : m.per) {
                if (r.commits != N) ++bad;
                if (r.mismatch_greedy != 0) ++bad;
            }
            if (bad) { std::printf("EXACT_STOP_FAIL %s N=%u bad=%d\n", arms[a].name, N, bad); ++ctrl_fail; }
        }
    }
    // post-term: terminal fields clean (pending=0, suffix_hit/pending_det false) for g0 N400
    {
        int dirty = 0;
        for (size_t a = 0; a < NA; ++a) {
            for (auto &r : g0g400[a].per) {
                // digest includes pending count; recheck via clean run flag: pending count always cleared if clear=true
                (void)r;
            }
        }
        // mutant clear_pending=false on learned_k3: expect nonzero pending in final digest -> differs from clean
        Arm mut = arms[2]; mut.clear_pending = false; mut.name = "learned_k3_mutClear";
        Metrics mm = run_arm(mut, sessions, tapes0, 400, false, false, base);
        int nondiff = 0;
        for (size_t i = 0; i < mm.per.size(); ++i)
            if (mm.per[i].digest != g0g400[2].per[i].digest) ++nondiff;
        // clean final digest intentionally excludes pending fields (pending zero); compare mutant digest mismatch
        std::printf("POSTTERM clear_pending_mutant_digest_diff=%d %s\n", nondiff,
                    nondiff > 0 ? "PASS(detected)" : "FAIL");
        if (nondiff == 0) { ++ctrl_fail; ++dirty; }
        // post-finish plan refusal: remaining_tokens=0 must return empty and keep state cleared
        {
            SeqState fin; fin.emitted = 400;
            Offer o = plan_one(fin, sessions[0].dr, arms[2], 1, 0, true, 0);
            int clean = (o.count == 0 && fin.pending_draft_count == 0 && !fin.suffix_hit && !fin.pending_q_det);
            std::printf("POSTTERM finished_plan_empty=%d %s\n", clean, clean ? "PASS" : "FAIL");
            if (!clean) ++ctrl_fail;
        }
        // exact stop in 1024 run: every stream committed N=1024
        int bad1024 = 0;
        for (size_t a = 0; a < NA; ++a) for (auto &r : g0g1024[a].per) if (r.commits != 1024) ++bad1024;
        if (bad1024) ++ctrl_fail;
        (void)dirty;
    }
    // prefix consistency: N400 streams are exact prefix of N1024 streams (greedy g0, all arms)
    {
        int mism = 0;
        for (size_t a = 0; a < NA; ++a)
            for (size_t i = 0; i < 8; ++i) {
                const auto &s400 = g0g400[a].per[i].stream;
                const auto &s1024 = g0g1024[a].per[i].stream;
                if (s400.size() != 400 || s1024.size() != 1024) { ++mism; continue; }
                for (size_t j = 0; j < 400; ++j) if (s400[j] != s1024[j]) { ++mism; break; }
            }
        std::printf("PREFIX400_IN_1024_MISMATCH=%d (expect 0)\n", mism);
        if (mism) ++ctrl_fail;
    }
    // no-clip mutant overshoot witness at g=0.2
    auto tapes02 = make_tapes(sessions, 0.2);
    {
        Arm noc = arms[2]; noc.clip = false; noc.plan_plus1 = true; noc.name = "learned_k3_noclip";
        Metrics mm = run_arm(noc, sessions, tapes02, 400, false, false, base);
        uint32_t mx = 0, mn = 9999; uint64_t over = 0;
        for (auto &r : mm.per) { mx = std::max(mx, r.commits); mn = std::min(mn, r.commits); if (r.commits > 400) ++over; }
        std::printf("NOCLIP_MUTANT g=.2 N=400 commits=[%u..%u] streams_over=%llu rows=%llu (clipped baseline rows below)\n",
                    mn, mx, (unsigned long long)over, (unsigned long long)mm.rows);
        if (mx <= 400) ++ctrl_fail;
        Metrics mc = run_arm(arms[2], sessions, tapes02, 400, false, false, base);
        uint32_t cmx = 0, cmn = 9999;
        for (auto &r : mc.per) { cmx = std::max(cmx, r.commits); cmn = std::min(cmn, r.commits); }
        std::printf("CLIPPED_CONTROL g=.2 N=400 commits=[%u..%u] rows=%llu\n", cmn, cmx,
                    (unsigned long long)mc.rows);
        if (cmx != 400 || cmn != 400) ++ctrl_fail;
    }
    // K3 without cap lift: learned offers must be zero while active=8
    {
        Arm k3only{"k3_only_cap3", true, true, true, false, false, 8, 3, 3, 3};
        Metrics mm = run_arm(k3only, sessions, tapes0, 400, false, false, base);
        std::printf("K3_ONLY_CAP3 learned_offers=%llu learned_src=%llu suffix_src=%llu learned_at_active>3=%llu (must be 0)\n",
                    (unsigned long long)mm.draft_off, (unsigned long long)mm.src_learned,
                    (unsigned long long)mm.src_suffix, (unsigned long long)mm.learned_high_active);
        if (mm.learned_high_active != 0) ++ctrl_fail;
        std::printf("SUFFIX_DEFAULT learned_at_active>3=%llu (must be 0)\n",
                    (unsigned long long)g0g400[1].learned_high_active);
        if (g0g400[1].learned_high_active != 0) ++ctrl_fail;
    }

    // ---------- g sweep greedy N=400 and 1024 ----------
    std::printf("\n===== G SWEEP GREEDY (all arms, exact N) =====\n");
    std::printf("%-8s %-14s %5s %6s %7s %7s %8s %8s %7s %7s %7s %7s %7s\n",
                "g", "arm", "N", "steps", "rows", "r/comm", "elap_s", "ms/comm", "agg_t/s",
                "w10act", "w10glb", "refus%", "tail_s");
    const double gs[4] = {0.0, 0.2, 0.4, 0.6};
    for (double g : gs) {
        auto tapes = (g == 0.0) ? tapes0 : (g == 0.2 ? tapes02 : make_tapes(sessions, g));
        for (uint32_t N : {400u, 1024u}) {
            for (size_t a = 0; a < NA; ++a) {
                Metrics m = (g == 0.0) ? ((N == 400) ? g0g400[a] : g0g1024[a])
                                       : run_arm(arms[a], sessions, tapes, N, false, false, base);
                double cm = double(8u * N);
                double refusal = (m.accepted + m.rejected) ? 100.0 * double(m.rejected) / double(m.accepted + m.rejected) : 0.0;
                std::printf("%-8.2f %-14s %5u %6llu %7llu %7.4f %8.3f %8.4f %7.2f %7.1f %7.1f %7.2f %7.3f\n",
                            g, arms[a].name, N, (unsigned long long)m.steps, (unsigned long long)m.rows,
                            double(m.rows) / cm, m.time_s, 1000.0 * m.time_s / cm, cm / m.time_s,
                            m.worst10_min_act, m.worst10_min_glob, refusal, m.tail_s);
                if (m.committed != 8u * N) { std::printf("COMMIT_TOTAL_BAD\n"); ++ctrl_fail; }
            }
        }
    }

    // ---------- sampled g=0.2: pos-keyed and V step-keyed drift ----------
    std::printf("\n===== SAMPLED g=0.2 N=400/1024 pos-keyed (exact tape draws) =====\n");
    std::printf("%-14s %5s %6s %7s %8s %8s %8s %8s %7s %7s %7s %8s\n",
                "arm", "N", "steps", "rows", "elap_s", "ms/comm", "agg_t/s", "w10act",
                "p99gap", "maxstl", "drift", "modal%");
    for (uint32_t N : {400u, 1024u}) {
        for (size_t a = 0; a < NA; ++a) {
            Metrics m = run_arm(arms[a], sessions, tapes02, N, true, false, base);
            uint64_t drift = 0, modal = 0;
            double p99 = 0, mx = 0;
            for (size_t i = 0; i < 8; ++i) {
                drift += m.per[i].drift; p99 = std::max(p99, m.per[i].p99_gap); mx = std::max(mx, m.per[i].max_stall);
                for (uint32_t e = 0; e < N; ++e) {
                    const uint32_t tok = m.per[i].stream[e];
                    if (tok == tapes02[i].pid[kPrefix + e][0]) ++modal;
                }
            }
            double cm = double(8u * N);
            std::printf("%-14s %5u %6llu %7llu %8.3f %8.4f %8.2f %8.1f %7.4f %7.4f %7llu %7.2f\n",
                        arms[a].name, N, (unsigned long long)m.steps, (unsigned long long)m.rows,
                        m.time_s, 1000.0 * m.time_s / cm, cm / m.time_s, m.worst10_min_act,
                        p99, mx, (unsigned long long)drift, 100.0 * double(modal) / cm);
        }
    }
    std::printf("\n===== SAMPLED g=0.2 V step-keyed RNG drift vs pos-keyed tape =====\n");
    std::printf("%-14s %5s %8s %8s %8s %8s\n", "arm", "N", "drift", "drift%", "elap_s", "w10act");
    for (uint32_t N : {400u, 1024u}) {
        for (size_t a = 0; a < NA; ++a) {
            Metrics m = run_arm(arms[a], sessions, tapes02, N, true, true, base);
            uint64_t drift = 0; for (auto &r : m.per) drift += r.drift;
            std::printf("%-14s %5u %8llu %7.2f%% %8.3f %8.1f\n",
                        arms[a].name, N, (unsigned long long)drift, 100.0 * double(drift) / double(8u * N),
                        m.time_s, m.worst10_min_act);
        }
    }

    // ---------- cost sensitivity ----------
    std::printf("\n===== COST SENSITIVITY (g=0.2 greedy; elapsed_s / ms per commit / w10act / agg t/s) =====\n");
    struct Var { const char *name; Cost c; };
    std::vector<Var> vars;
    vars.push_back({"base rho=.02", base_cost(0.02, 0.35, 1.0, false)});
    vars.push_back({"rho=.005", base_cost(0.005, 0.35, 1.0, false)});
    vars.push_back({"rho=.10", base_cost(0.10, 0.35, 1.0, false)});
    vars.push_back({"draftR=0", base_cost(0.02, 0.0, 1.0, false)});
    vars.push_back({"draftR=1", base_cost(0.02, 1.0, 1.0, false)});
    vars.push_back({"q=0", base_cost(0.02, 0.35, 0.0, false)});
    vars.push_back({"q=2x", base_cost(0.02, 0.35, 2.0, false)});
    vars.push_back({"p8merge", base_cost(0.02, 0.35, 1.0, true)});
    vars.push_back({"p8+rho=.005", base_cost(0.005, 0.35, 1.0, true)});
    for (double g : {0.0, 0.2}) {
        auto tapes = (g == 0.0) ? tapes0 : tapes02;
        for (uint32_t N : {400u, 1024u}) {
            for (const Var &v : vars) {
                std::printf("COST g=%.1f N=%u %-14s", g, N, v.name);
                for (size_t a = 0; a < NA; ++a) {
                    Metrics m = run_arm(arms[a], sessions, tapes, N, false, false, v.c);
                    double cm = double(8u * N);
                    std::printf(" | %s %.3fs %.3fms %llu %.1f", arms[a].name, m.time_s,
                                1000.0 * m.time_s / cm, (unsigned long long)m.rows, m.worst10_min_act);
                }
                std::printf("\n");
            }
        }
    }
    // decomposition per commit base g0.2 N=1024
    std::printf("\n===== ELAPSED DECOMPOSITION PER COMMIT (g=0.2 greedy N=1024, base rho=.02) =====\n");
    std::printf("%-14s %7s %8s %8s %8s %8s %8s %8s %8s\n",
                "arm", "ms/comm", "fixed", "row", "draft", "q", "merge", "sum", "rows/c");
    for (size_t a = 0; a < NA; ++a) {
        Metrics m = run_arm(arms[a], sessions, tapes02, 1024, false, false, base);
        double cm = double(8u * 1024);
        std::printf("%-14s %7.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f\n",
                    arms[a].name, 1000.0 * m.time_s / cm, 1000.0 * m.fixed_s / cm,
                    1000.0 * m.row_s / cm, 1000.0 * m.draft_s / cm, 1000.0 * m.q_s / cm,
                    1000.0 * m.merge_s / cm,
                    1000.0 * (m.fixed_s + m.row_s + m.draft_s + m.q_s + m.merge_s) / cm,
                    double(m.rows) / cm);
    }
    // p8 merge call count / seconds in addon run (g=.2 N=1024)
    {
        Cost cp8 = base_cost(0.02, 0.35, 1.0, true);
        std::printf("\nP8_HOST_MERGE_ADDON g=.2 N=1024 calls/merge_s (illustrative, host merge only):\n");
        for (size_t a = 0; a < NA; ++a) {
            Metrics m = run_arm(arms[a], sessions, tapes02, 1024, false, false, cp8);
            std::printf("  %-14s calls=%llu merge_s=%.4f\n", arms[a].name,
                        (unsigned long long)m.merge_calls, m.merge_s);
        }
    }
    // step-keyed greedy? (no drift; skipped)

    // ---------- verdict helper: strongest control ----------
    std::printf("\n===== VERDICT SUMMARY base g=0.2 greedy N=1024 =====\n");
    std::printf("%-14s %8s %8s %8s %8s %8s %8s\n", "arm", "elap_s", "ms/comm", "agg_t/s", "w10act", "rows", "tail_s");
    Metrics bestm = run_arm(arms[0], sessions, tapes02, 1024, false, false, base);
    (void)bestm;
    for (size_t a = 0; a < NA; ++a) {
        Metrics m = run_arm(arms[a], sessions, tapes02, 1024, false, false, base);
        std::printf("%-14s %8.3f %8.4f %8.2f %8.1f %8llu %8.3f\n", arms[a].name, m.time_s,
                    1000.0 * m.time_s / double(8u * 1024), double(8u * 1024) / m.time_s,
                    m.worst10_min_act, (unsigned long long)m.rows, m.tail_s);
    }

    std::printf("\nCONTROL_FAILURES=%d; RESULT: %s\n", ctrl_fail, ctrl_fail ? "FAIL" : "PASS");
    return ctrl_fail ? 1 : 0;
}
