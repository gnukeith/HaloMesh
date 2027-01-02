// a01.cpp -- A01 decode lead: confidence-conditioned per-position continuation.
//
// Host-only prototype. Single pinned core, no network, no target, no weights.
//
// ALL ACCEPTANCE DATA HERE IS SYNTHETIC. No real drafter/target acceptance
// measurement was available to this lane. Nothing in this file is evidence
// about the real model's acceptance profile, and no number here is a tok/s
// prediction. What is testable here is the policy machinery: the cost model,
// the censored-depth learner, the joint stopping rule, and their behaviour
// relative to fixed K and to an oracle built from the generator's own true
// parameters.
//
// Build: g++ -O2 -std=c++20 -o a01 a01.cpp
// Run:   taskset -c <core> ./a01

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------- utilities

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() { return mix64(s += 0x9e3779b97f4a7c15ULL); }
    double u01() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u = u01(), v = u01();
        if (u < 1e-300) u = 1e-300;
        return std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v);
    }
    double logistic() {
        double u = u01();
        if (u < 1e-300) u = 1e-300;
        if (u > 1.0 - 1e-300) u = 1.0 - 1e-300;
        return std::log(u / (1.0 - u));
    }
};

inline double clip01(double p) { return p < 1e-6 ? 1e-6 : (p > 1.0 - 1e-6 ? 1.0 - 1e-6 : p); }
inline double logit(double p) { p = clip01(p); return std::log(p / (1.0 - p)); }
inline double sigmoid(double z) { return z > 40 ? 1.0 : (z < -40 ? 0.0 : 1.0 / (1.0 + std::exp(-z))); }

constexpr int kMaxK = 8;      // kDspine2Block / dspine2_k
constexpr int kMaxStreams = 8;
constexpr int kNF = 4;        // hazard feature count

// ------------------------------------------------------------- cost model
//
// Dimensionless and clock-free: one unit is one solo target verify row.
// Mirrors the reference structure. The trunk is paid for every offered row and
// is sunk before any stop decision; the tail is one shared step for all slots
// (3 RDMA collectives + a sharded GEMM at bs rows); verify rows and rollback
// rows are per slot; c_fix is per engine step.

//
// Unit: c_step = 1 is one engine step's fixed target-forward floor (the weight
// read that every step pays whatever the row count). The marginal cost of an
// extra verify row is c_v << c_step, which is the whole reason speculative
// decoding pays: extra committed tokens amortise a floor that is already paid.
// Getting this structure wrong (treating a verify row as a full forward) makes
// drafting look unprofitable at every depth, which is what the first version
// of this model did.
//
// None of these numbers is measured. They are a chosen operating point; the
// sweep section reports the win region across a wide range of ratios.
struct Cost {
    double c_step = 1.0;   // fixed per engine step: target weight read + host overhead
    double c_tr0 = 0.05;   // draft trunk, fixed per step
    double c_tr = 0.02;    // draft trunk, per offered row (sunk before any stop)
    double c_tail = 0.10;  // one shared draft tail step (3 collectives + GEMM)
    double c_v = 0.10;     // marginal cost of one extra target verify row, solo
    double c_rb = 0.02;    // rollback per rejected row
    double kappa = 0.15;   // c_v growth per extra active stream (MoE expert reads)
    double cv(int streams) const { return c_v * (1.0 + kappa * double(streams - 1)); }
    double prior_step_cost() const {
        return c_step + c_tr0 + 8 * c_tr + 7 * c_tail + 3 * c_v;
    }
};

// ----------------------------------------------------------- workload model
//
// Per depth d the generator draws
//   Ltail_d  = conf_mu + conf_sd*N + conf_decay*(d-1)     true draft logit
//   pass1_d  = sigmoid(Ltail_d + tail_noise*N)            pre-tail proxy
//   tail_d   = sigmoid(Ltail_d)                           draft distribution
//   La_d     = link_bias + link_slope*Ltail_d - depth_slope*(d-1) + noise*Logistic
//   a_d      = sigmoid(La_d)                              true acceptance prob
//   accepted = Bernoulli(a_d)
// link_slope is the feature-predictiveness axis: 1 = perfectly calibrated,
// 0 = confidence carries no information, <0 = adversarial (confidently wrong).

struct Regime {
    double conf_mu = 0.5, conf_sd = 1.0, conf_decay = -0.35;
    double link_slope = 1.0, link_bias = 0.0, depth_slope = 0.25;
    double noise = 0.4, tail_noise = 0.35;
};

struct Phase { Regime r; int rounds; };

struct Domain {
    std::string name;
    std::vector<Phase> phases;
    int period() const { int t = 0; for (auto &p : phases) t += p.rounds; return t; }
    const Regime &at(int round) const {
        int t = period(), m = round % t;
        for (auto &p : phases) { if (m < p.rounds) return p.r; m -= p.rounds; }
        return phases.back().r;
    }
};

Domain make_domain(int which) {
    Domain d;
    switch (which) {
    case 0:  // unfamiliar coding: fluent stretches, then confidently wrong API regions
        d.name = "coding_unfamiliar";
        d.phases = {
            {Regime{1.6, 0.9, -0.30, 0.90, 0.10, 0.20, 0.35, 0.30}, 900},
            {Regime{1.9, 0.7, -0.15, 0.15, -1.60, 0.10, 0.35, 0.30}, 500},
            {Regime{1.2, 1.1, -0.40, 0.80, -0.20, 0.30, 0.40, 0.35}, 700},
            {Regime{2.2, 0.6, -0.10, 0.10, -2.20, 0.05, 0.30, 0.25}, 400},
        };
        break;
    case 1:  // reasoning: moderate confidence, steep depth decay, abrupt algebra/prose flips
        d.name = "reasoning";
        d.phases = {
            {Regime{0.9, 1.0, -0.55, 0.85, 0.20, 0.45, 0.45, 0.40}, 800},
            {Regime{0.3, 1.2, -0.70, 0.60, -0.90, 0.60, 0.50, 0.45}, 800},
            {Regime{1.3, 0.8, -0.45, 0.95, 0.50, 0.35, 0.40, 0.35}, 600},
        };
        break;
    case 2:  // tools: near-deterministic template bursts, then an abrupt schema change
        d.name = "tools";
        d.phases = {
            {Regime{3.4, 0.5, -0.10, 1.00, 1.20, 0.05, 0.20, 0.20}, 600},
            {Regime{0.2, 1.0, -0.60, 0.30, -1.40, 0.50, 0.50, 0.40}, 300},
            {Regime{3.8, 0.4, -0.05, 1.00, 1.60, 0.02, 0.15, 0.15}, 500},
            {Regime{1.0, 1.0, -0.50, 0.20, -0.60, 0.55, 0.55, 0.45}, 300},
        };
        break;
    case 3:  // repetitive: near-perfect acceptance, long runs
        d.name = "repetitive";
        d.phases = {
            {Regime{3.6, 0.6, -0.12, 1.00, 1.50, 0.08, 0.20, 0.20}, 1200},
            {Regime{2.8, 0.8, -0.20, 0.95, 0.90, 0.15, 0.25, 0.25}, 600},
        };
        break;
    default:  // adversarial: the confidence-acceptance link flips sign
        d.name = "adversarial";
        d.phases = {
            {Regime{1.5, 0.9, -0.30, 0.80, 0.30, 0.25, 0.40, 0.30}, 600},
            {Regime{1.8, 0.8, -0.20, -0.90, -1.20, 0.20, 0.40, 0.30}, 600},
            {Regime{0.4, 1.3, -0.50, 0.00, 0.20, 0.40, 0.60, 0.50}, 500},
            {Regime{2.4, 0.6, -0.15, -1.30, -2.40, 0.10, 0.30, 0.25}, 500},
        };
        break;
    }
    return d;
}

// -------------------------------------------------------------- hazard model
//
// Discrete-time survival with right censoring. If a round stops at depth J and
// the first rejection is at depth D, the likelihood contribution is
//   sum_{d=1..min(D,J)} [ y_d log h_d + (1-y_d) log(1-h_d) ],  y_d = 1[d == D]
// Depths past min(D,J) are never scored. That is exactly the censored
// likelihood, so no imputation and no bias correction is needed. The bias only
// appears if you summarise a round by its emitted-token count, which is what
// the reference ema_accept does.
//
// Fit: discounted online IRLS (4x4 Fisher solve). Discounting handles gradual
// drift; a two-sided CUSUM on the standardized martingale residual handles
// abrupt change.

struct HazardModel {
    // Prior sign matters and was wrong at first. phi[2] is logit(pass-1
    // confidence), so a higher value means the drafter is more confident and
    // the hazard must be LOWER: w[2] < 0. The first version used +0.55, which
    // says the opposite. Measured by the calibration table, not guessed: on the
    // tools domain the model predicted survival 0.55 where the realized value
    // was 0.96, and the learned policy lost 20-35% of the rate as a result.
    double w[kNF] = {-0.9, 0.0, -0.55, -0.55};
    // Inverse information, updated by an extended-Kalman / RLS recursion.
    // An accumulated Fisher matrix was tried first and rejected: with gamma=1 it
    // grows without bound, the Newton step decays as 1/t, and the estimate only
    // creeps to the MLE logarithmically. The EKF form keeps the step scale-free
    // and needs no matrix solve, so it is both cheaper and better behaved.
    double P[kNF][kNF];
    double gamma = 0.995;
    double cusum_up = 0.0, cusum_dn = 0.0;
    double cusum_delta = 0.5, cusum_thresh = 6.0;
    double shrink_on_alarm = 0.25;
    uint64_t alarms = 0, rounds = 0;

    HazardModel() { reset_information(); }

    void reset_information() {
        for (int i = 0; i < kNF; ++i)
            for (int j = 0; j < kNF; ++j) P[i][j] = (i == j) ? 0.25 : 0.0;
    }
    void shrink_to_prior() {
        static const double wp[kNF] = {-0.9, 0.0, -0.55, -0.55};
        for (int i = 0; i < kNF; ++i) w[i] = (1.0 - shrink_on_alarm) * w[i] + shrink_on_alarm * wp[i];
    }
    static void features(double pass1, double tail, bool tail_known, int depth, double *phi) {
        const double lp = logit(pass1);
        phi[0] = 1.0;
        phi[1] = double(depth - 1) / double(kMaxK - 1);
        phi[2] = lp;
        phi[3] = tail_known ? (logit(tail) - lp) : 0.0;
    }
    double hazard(const double *phi) const {
        double z = 0.0;
        for (int i = 0; i < kNF; ++i) z += w[i] * phi[i];
        return sigmoid(z);
    }
    void update(const std::vector<std::array<double, kNF>> &phi, const std::vector<int> &y) {
        ++rounds;
        for (int i = 0; i < kNF; ++i)
            for (int j = 0; j < kNF; ++j) P[i][j] /= gamma;   // forgetting
        double rsum = 0.0, vsum = 0.0;
        for (size_t k = 0; k < phi.size(); ++k) {
            const double *p = phi[k].data();
            const double h = hazard(p);
            double s = h * (1.0 - h);
            if (s < 1e-6) s = 1e-6;
            double Pphi[kNF];
            double q = 0.0;
            for (int i = 0; i < kNF; ++i) {
                double acc = 0.0;
                for (int j = 0; j < kNF; ++j) acc += P[i][j] * p[j];
                Pphi[i] = acc;
                q += p[i] * acc;
            }
            const double denom = 1.0 / s + q;
            if (!(denom > 0.0) || !std::isfinite(denom)) continue;
            double gain[kNF];
            for (int i = 0; i < kNF; ++i) gain[i] = Pphi[i] / denom;
            const double err = double(y[k]) - h;
            for (int i = 0; i < kNF; ++i) w[i] += gain[i] * err;
            for (int i = 0; i < kNF; ++i)
                for (int j = 0; j < kNF; ++j) P[i][j] -= gain[i] * Pphi[j];
            rsum += err;
            vsum += s;
        }
        if (phi.empty()) return;
        const double z = vsum > 1e-9 ? rsum / std::sqrt(vsum) : 0.0;
        cusum_up = std::max(0.0, cusum_up + z - cusum_delta);
        cusum_dn = std::max(0.0, cusum_dn - z - cusum_delta);
        if (cusum_up > cusum_thresh || cusum_dn > cusum_thresh) {
            ++alarms;
            cusum_up = cusum_dn = 0.0;
            reset_information();
            shrink_to_prior();
        }
    }
};

// Two-timescale mixture over the same feature set.
//
// A single global hazard model cannot represent a confidence-to-acceptance map
// that itself changes abruptly: the tools domain has one phase with link slope
// 1.0 and another with slope 0.3, and no single additive logistic fits both.
// Measured, not assumed: after the prior-sign fix the single model still
// predicted survival 0.66 where the realized value was 0.90 on that domain.
//
// The mixture keeps a slow model (long memory, stable regimes) and a fast model
// (short memory, tracks a switch), scores both by discounted predictive
// log-likelihood on the censored risk set, and decides with the better one.
// Both see all data; they differ only in forgetting, which is what makes the
// fast model win right after a switch and lose again once the slow one catches
// up.
struct MixtureHazard {
    HazardModel m[2];
    double score[2] = {0.0, 0.0};
    double score_gamma = 0.995;
    double switch_margin = 2.0;   // log-likelihood units of hysteresis
    uint64_t switches = 0;
    int last = 0;

    MixtureHazard() {
        m[0].gamma = 0.998;   // slow
        m[1].gamma = 0.960;   // fast
        m[0].cusum_thresh = 1e9;   // resets live on the fast model only
        m[1].cusum_thresh = 6.0;
    }
    // Hysteresis: without it the mixture thrashed (98 switches in 3000 rounds
    // on a domain with about six real phase changes).
    int pick() const {
        const int cur = last;
        const int alt = 1 - cur;
        return score[alt] > score[cur] + switch_margin ? alt : cur;
    }
    double hazard(const double *phi) const { return m[pick()].hazard(phi); }
    uint64_t alarms() const { return m[0].alarms + m[1].alarms; }
    void update(const std::vector<std::array<double, kNF>> &phi,
                const std::vector<int> &y) {
        if (phi.empty()) return;
        for (int k = 0; k < 2; ++k) {
            score[k] *= score_gamma;
            double ll = 0.0;
            for (size_t i = 0; i < phi.size(); ++i) {
                const double h = std::clamp(m[k].hazard(phi[i].data()), 1e-9, 1.0 - 1e-9);
                ll += y[i] ? std::log(h) : std::log(1.0 - h);
            }
            score[k] += ll;
        }
        const int p = pick();
        if (p != last) { ++switches; last = p; }
        (void)0;
        m[0].update(phi, y);
        m[1].update(phi, y);
    }
};

// ------------------------------------------------------- online rate (lambda)
//
// lambda = committed tokens per cost unit, from counts only. No clock. This is
// exactly the Dinkelbach iterate for max E[R]/E[T].

struct RateEst {
    double num = 0.0, den = 0.0, gamma = 0.985;
    double ratchet = 0.0;
    double decay = 0.002;
    bool use_ratchet = true;
    double achieved() const { return den > 1e-12 ? num / den : 0.0; }
    // Monotone-from-below Dinkelbach with slow decay.
    //
    // The plain iterate lambda <- rate(policy(lambda)) converges only when the
    // policy is the exact maximiser of E[R] - lambda E[T]. With a learned
    // survival it is not, and the map becomes unstable in one direction:
    // over-estimating survival drafts more, which lowers the rate, which lowers
    // lambda, which lowers the threshold, which drafts more. That spiral was
    // measured here (learned_costaware_K8 fell to 0.973 against a 1.235 best
    // fixed K on the reasoning domain). Ratcheting lambda up and letting it
    // decay slowly keeps the error on the safe side, because a threshold that
    // is too high stops early and wastes little, while one that is too low
    // wastes whole trunk and tail steps.
    double lambda() const { return use_ratchet ? std::max(ratchet, achieved()) : achieved(); }
    void add(double tokens, double cost) {
        num = gamma * num + tokens;
        den = gamma * den + cost;
        ratchet = std::max(achieved(), ratchet * (1.0 - decay));
    }
    void reset_ratchet() { ratchet = 0.0; }
};

// ------------------------------------------- per-depth pass-1 feature histogram
//
// Used only by the offer decision. The value of offering row K+1 is an option
// value, E[max(0, g(S(K+1)))] - lambda*c_tr, and that expectation needs the
// distribution of the depth-(K+1) feature, not just its mean.

struct DepthHist {
    static constexpr int kBins = 16;
    static constexpr double kMinEvidence = 8.0;
    double hist[kMaxK + 1][kBins];
    double total[kMaxK + 1];
    double mean_surv[kMaxK + 1];
    double reach[kMaxK + 1];
    double pooled[kBins];
    double pooled_total = 0.0;
    double gamma = 0.985;
    DepthHist() {
        for (int d = 0; d <= kMaxK; ++d) {
            total[d] = 0.0;
            // Optimistic prior. Without it the offer rule deadlocks at K=1,
            // because a depth with no evidence can never become worth offering.
            mean_surv[d] = 0.6;
            reach[d] = 1.0;
            for (int b = 0; b < kBins; ++b) hist[d][b] = 0.0;
        }
        for (int b = 0; b < kBins; ++b) pooled[b] = 0.0;
    }
    void discount() {
        for (int d = 0; d <= kMaxK; ++d) {
            total[d] *= gamma;
            mean_surv[d] = 0.6 + gamma * (mean_surv[d] - 0.6);
            reach[d] = 1.0 + gamma * (reach[d] - 1.0);
            for (int b = 0; b < kBins; ++b) hist[d][b] *= gamma;
        }
        pooled_total *= gamma;
        for (int b = 0; b < kBins; ++b) pooled[b] *= gamma;
    }
    static int bin_of(double lp) { return std::clamp(int((lp + 6.0) / 12.0 * kBins), 0, kBins - 1); }
    static double bin_center(int b) { return -6.0 + 12.0 * (double(b) + 0.5) / kBins; }
    void add_feature(int depth, double pass1) {
        const int b = bin_of(std::clamp(logit(pass1), -6.0, 6.0));
        hist[depth][b] += 1.0;
        total[depth] += 1.0;
        pooled[b] += 1.0;
        pooled_total += 1.0;
    }
    void add_outcome(int depth, bool accepted) {
        reach[depth] += 1.0;
        if (accepted) mean_surv[depth] += 1.0;
    }
    double marginal_surv(int depth) const {
        return reach[depth] > 1e-9 ? mean_surv[depth] / reach[depth] : 0.0;
    }
    double reach_prob(int depth) const {  // P(reach depth d) via the KM product
        double p = 1.0;
        for (int d = 1; d < depth; ++d) p *= marginal_surv(d);
        return p;
    }
};

// ------------------------------------------------------------------ policies

enum class Kind {
    FixedK,             // offer k, never stop early
    EngineRule,         // reference: cum-prod of max_p vs stream-scaled 0.30, K=8
    KStar,              // control plane: K proportional to acceptance, no early stop
    LearnedConstTheta,  // learned hazard, constant 0.30 threshold, K=8
    LearnedFixedOffer,  // learned hazard, cost-aware threshold, K=8 (PLAN.md fallback)
    Learned,            // learned hazard, cost-aware threshold, learned offer
    OracleCal,          // true E[a|features] + true costs
    Oracle              // true realized a + true costs
};

const char *kind_name(Kind k) {
    switch (k) {
    case Kind::FixedK: return "fixedK";
    case Kind::EngineRule: return "engine_rule";
    case Kind::KStar: return "k_star";
    case Kind::LearnedConstTheta: return "learned_theta0.30";
    case Kind::LearnedFixedOffer: return "learned_costaware_K8";
    case Kind::Learned: return "learned_full";
    case Kind::OracleCal: return "oracle_cal";
    default: return "oracle";
    }
}

struct RoundFeat {
    double pass1[kMaxStreams][kMaxK + 2];
    double tail[kMaxStreams][kMaxK + 2];
    double a[kMaxStreams][kMaxK + 2];
    double acal[kMaxStreams][kMaxK + 2];
    int K[kMaxStreams];
    int J[kMaxStreams];
    int D[kMaxStreams];
};

struct Policy {
    Kind kind = Kind::FixedK;
    int fixed_k = 8;
    int offer_cap = kMaxK;
    bool frozen = false;
    Cost cost;
    MixtureHazard hz;
    RateEst rate;
    DepthHist hist;
    double stream_theta_base = 0.30;
    double acc_ema[kMaxStreams] = {0};

    void init(Kind k, int fk, const Cost &c, int cap = kMaxK, double rate_gamma = 0.985) {
        kind = k;
        fixed_k = fk;
        cost = c;
        offer_cap = cap;
        rate.gamma = rate_gamma;
        rate.use_ratchet = (k != Kind::Oracle && k != Kind::OracleCal);
        rate.num = 2.0;
        rate.den = c.prior_step_cost();
    }

    // Reference stream scaling from dspine2_stream_min_cum_prob
    // (kLayers=40, kExperts=384, kTopK=6, kAlphaIntra=0.5303).
    static double stream_theta(double base, int streams) {
        if (!(base > 0.0)) return 0.0;
        const double cb = std::min(base, 1.0);
        if (streams <= 1) return cb;
        constexpr double kAlphaIntra = 0.5303;
        constexpr double kSharedEq = 14505089344.0 / (40.0 * 18800640.0);
        constexpr double kStepP = (6.0 * (1.0 - kAlphaIntra)) / 384.0;
        auto u_batch = [&](uint32_t s, double m) {
            const double u_seq = 384.0 - (384.0 - 6.0) * std::pow(1.0 - kStepP, m - 1.0);
            return 384.0 * (1.0 - std::pow(1.0 - u_seq / 384.0, double(s)));
        };
        auto theta = [&](uint32_t s) {
            const double u1 = u_batch(s, 4.0), u2 = u_batch(s, 5.0);
            return (u2 - u1) / (kSharedEq + u2);
        };
        const double t1 = theta(1u);
        double best = t1;
        const uint32_t lim = std::min<uint32_t>(uint32_t(streams), 16u);
        for (uint32_t s = 2; s <= lim; ++s) best = std::max(best, theta(s));
        return std::min(1.0, cb * (best / t1));
    }

    // lambda* = max over fixed depth K of E[R(K)] / E[T(K)], computed analytically
    // from the discounted Kaplan-Meier marginals. This replaces "use the rate we
    // are currently achieving" as the Dinkelbach lambda.
    //
    // Why: the plain iterate lambda <- rate(policy(lambda)) only converges when
    // the policy is the exact maximiser of E[R] - lambda E[T]. A learned
    // survival is not, and the map then has an unstable direction: an
    // over-optimistic survival drafts more, which lowers the achieved rate,
    // which lowers lambda, which lowers the threshold, which drafts more. That
    // was measured here, not assumed. Computing lambda* from the survival model
    // removes the loop entirely and costs about 60 flops.
    double lambda_star(int streams) const {
        const double cv = cost.cv(streams);
        double best = 0.0;
        for (int K = 1; K <= kMaxK; ++K) {
            double S = 1.0, R1 = 1.0, rej = 0.0;
            for (int d = 1; d <= K; ++d) {
                S *= hist.marginal_surv(d);
                R1 += S;
                rej += 1.0 - S;
            }
            // c_step, c_tr0 and c_tail are paid ONCE per engine step no matter
            // how many slots are active; only trunk rows, verify rows and
            // rollback scale with the stream count. Charging the shared terms per
            // stream understates the aggregate rate, which lowers lambda, which
            // lowers the threshold, which over-drafts. That was measured: fine at
            // S=1, 10-13% rate loss at S=4 and S=8.
            const double shared = cost.c_step + cost.c_tr0 + cost.c_tail * double(K - 1);
            const double per_stream =
                cost.c_tr * double(K) + cv * double(K + 1) + cost.c_rb * rej;
            const double T = shared + double(streams) * per_stream;
            const double R = double(streams) * R1;
            if (T > 0.0 && R / T > best) best = R / T;
        }
        return best;
    }
    bool uses_lambda_star() const {
        return kind == Kind::Learned || kind == Kind::LearnedFixedOffer;
    }
    double lambda_for(int streams) const {
        return uses_lambda_star() ? lambda_star(streams) : rate.lambda();
    }

    double theta_per_slot(int streams) const {
        if (kind == Kind::EngineRule) return stream_theta(stream_theta_base, streams);
        if (kind == Kind::LearnedConstTheta) return 0.30;
        return 0.0;
    }
    bool joint_rule() const {
        return kind == Kind::Learned || kind == Kind::LearnedFixedOffer ||
               kind == Kind::Oracle || kind == Kind::OracleCal;
    }
    bool no_early_stop() const { return kind == Kind::FixedK || kind == Kind::KStar; }

    // S_b(d): probability that drafts 1..d are all accepted.
    double surv(const RoundFeat &f, int b, int d, int upto_tail) const {
        double s = 1.0;
        for (int i = 1; i <= d; ++i) {
            if (kind == Kind::EngineRule) { s *= f.pass1[b][i]; continue; }
            // a / acal are acceptance probabilities, so S(d) = prod a_i.
            // (An earlier version used 1 - a here and made the oracle believe
            // every prefix was almost certainly rejected, so it never drafted.)
            if (kind == Kind::Oracle) { s *= f.a[b][i]; continue; }
            if (kind == Kind::OracleCal) { s *= f.acal[b][i]; continue; }
            if (kind == Kind::FixedK || kind == Kind::KStar) continue;
            double phi[kNF];
            HazardModel::features(f.pass1[b][i], f.tail[b][i], i <= upto_tail, i, phi);
            s *= 1.0 - hz.hazard(phi);
        }
        return s;
    }

    int offer(int b, int streams) {
        switch (kind) {
        case Kind::FixedK: return fixed_k;
        case Kind::KStar: {
            // adaptive_k_star: clamp(acc_permille * max_k / 1000, 1, max_k).
            // The reference returns 0 at zero acceptance; a per-step floor of 1
            // is used here because this simulator has no non-speculative path.
            const double acc = std::clamp(acc_ema[b], 0.0, 1.0);
            return std::clamp(int(acc * double(kMaxK)), 1, kMaxK);
        }
        case Kind::Learned: {
            // Option-value offer rule. Offer row K+1 iff
            //   E[max(0, g(S_mean(K) * (1 - h_{K+1})))] > lambda * c_tr
            const double lam = lambda_for(streams);
            const double cv = cost.cv(streams);
            const double g0 = lam * (cv + cost.c_rb);
            const double gs = 1.0 + lam * cost.c_rb;
            int k = 1;
            for (int cand = 2; cand <= kMaxK; ++cand) {
                const double sk = hist.reach_prob(cand - 1);
                const bool per_depth = hist.total[cand] >= DepthHist::kMinEvidence;
                const double tot = per_depth ? hist.total[cand] : hist.pooled_total;
                const double *h = per_depth ? hist.hist[cand] : hist.pooled;
                double opt = 0.0;
                if (tot > 1e-9) {
                    for (int bi = 0; bi < DepthHist::kBins; ++bi) {
                        const double p = h[bi] / tot;
                        if (p <= 0.0) continue;
                        double phi[kNF];
                        const double lp = DepthHist::bin_center(bi);
                        HazardModel::features(sigmoid(lp), sigmoid(lp), false, cand, phi);
                        const double g = sk * (1.0 - hz.hazard(phi)) * gs - g0;
                        if (g > 0.0) opt += p * g;
                    }
                }
                if (!(opt > lam * cost.c_tr)) break;
                k = cand;
            }
            return k;
        }
        default: return offer_cap;
        }
    }

    void on_round(const RoundFeat &f, int streams, double tokens, double cost_spent) {
        const bool learns = kind == Kind::Learned || kind == Kind::LearnedConstTheta ||
                            kind == Kind::LearnedFixedOffer;
        if (learns && !frozen) hz.update(build_obs(f, streams), build_y(f, streams));
        if (learns && !frozen) {
            hist.discount();
            for (int b = 0; b < streams; ++b) {
                for (int d = 1; d <= f.K[b]; ++d) hist.add_feature(d, f.pass1[b][d]);
                for (int d = 1; d <= risk_set(f.D[b], f.J[b]); ++d)
                    hist.add_outcome(d, f.D[b] > d);
            }
        }
        if (kind == Kind::KStar) {
            for (int b = 0; b < streams; ++b) {
                const int A = std::min(f.D[b] - 1, f.J[b]);
                const double acc = f.J[b] > 0 ? double(A) / double(f.J[b]) : 0.0;
                acc_ema[b] += 0.25 * (acc - acc_ema[b]);
            }
        }
        rate.add(tokens, cost_spent);
    }

    // Censored risk set: only depths d <= min(D, J) were actually verified.
    // Scoring d > D as "accepted" would treat never-verified rows as evidence
    // and bias the hazard low, which is the exact failure this lane exists to
    // avoid.
    static int risk_set(int D, int J) { return std::min(D, J); }
    std::vector<std::array<double, kNF>> build_obs(const RoundFeat &f, int streams) const {
        std::vector<std::array<double, kNF>> out;
        for (int b = 0; b < streams; ++b) {
            const int lim = risk_set(f.D[b], f.J[b]);
            for (int d = 1; d <= lim; ++d) {
                std::array<double, kNF> phi{};
                HazardModel::features(f.pass1[b][d], f.tail[b][d], true, d, phi.data());
                out.push_back(phi);
            }
        }
        return out;
    }
    std::vector<int> build_y(const RoundFeat &f, int streams) const {
        std::vector<int> y;
        for (int b = 0; b < streams; ++b) {
            const int lim = risk_set(f.D[b], f.J[b]);
            for (int d = 1; d <= lim; ++d) y.push_back(f.D[b] == d ? 1 : 0);
        }
        return y;
    }
};

// ---------------------------------------------------------------- simulator

struct Metrics {
    double tokens = 0, cost = 0;
    double trunk = 0, tail = 0, verify = 0, rollback = 0, step = 0;
    double trunk_unused = 0, rows_offered = 0, rows_used = 0, rows_rejected = 0;
    double tail_steps = 0, rounds = 0;
    double rate() const { return cost > 0 ? tokens / cost : 0.0; }
};

struct RunResult {
    Metrics m;
    std::vector<uint32_t> stream_tokens;
    double policy_ns = 0.0;
    uint64_t alarms = 0;
};

// Calibration collector: bin predicted survival S(d) and record whether drafts
// 1..d were in fact all accepted. Only depths that were actually materialised
// are scored, so this is the same censored risk set the learner uses.
struct Calib {
    static constexpr int kBins = 10;
    double pred_sum[kBins] = {0}, real_sum[kBins] = {0}, cnt[kBins] = {0};
    void add(double pred, bool real) {
        const int b = std::clamp(int(pred * kBins), 0, kBins - 1);
        pred_sum[b] += pred;
        real_sum[b] += real ? 1.0 : 0.0;
        cnt[b] += 1.0;
    }
    void print(const char *tag) const {
        std::printf("# calibration %s: bin,pred_mean,real_mean,n\n", tag);
        for (int b = 0; b < kBins; ++b) {
            if (cnt[b] < 1.0) continue;
            std::printf("# calib %s,%d,%.4f,%.4f,%.0f\n", tag, b,
                        pred_sum[b] / cnt[b], real_sum[b] / cnt[b], cnt[b]);
        }
    }
};

struct SimConfig {
    int domain = 0;
    int streams = 1;
    int rounds = 8000;
    int warmup = 0;
    uint64_t seed = 12345;
    Cost cost;
    double link_override = 1e9;
    double noise_override = 1e9;
    bool sampled_key_has_step = false;
    bool greedy = true;
};

void draw_round(Rng &rng, const Domain &dom, int round, int streams, RoundFeat &f,
                const SimConfig &cfg) {
    Regime r = dom.at(round);
    if (cfg.link_override < 1e8) r.link_slope = cfg.link_override;
    if (cfg.noise_override < 1e8) r.noise = cfg.noise_override;
    for (int b = 0; b < streams; ++b) {
        for (int d = 1; d <= kMaxK + 1; ++d) {
            const double lt = r.conf_mu + r.conf_sd * rng.normal() + r.conf_decay * double(d - 1);
            const double lpass = lt + r.tail_noise * rng.normal();
            f.tail[b][d] = sigmoid(lt);
            f.pass1[b][d] = sigmoid(lpass);
            if (d == 1) f.tail[b][1] = f.pass1[b][1];  // slot-0 selection comes from pass-1
            const double la = r.link_bias + r.link_slope * lt - r.depth_slope * double(d - 1);
            f.acal[b][d] = sigmoid(la);
            f.a[b][d] = sigmoid(la + r.noise * rng.logistic());
        }
    }
}

RunResult simulate(Policy &pol, const SimConfig &cfg, bool collect_tokens,
                   Calib *calib = nullptr) {
    const Domain dom = make_domain(cfg.domain);
    Rng rng(cfg.seed);
    RunResult out;
    Metrics &m = out.m;
    RoundFeat f{};
    std::vector<uint32_t> toks;
    if (collect_tokens) toks.reserve(size_t(cfg.rounds) * 4);
    uint64_t ctx[kMaxStreams] = {0};
    uint64_t pos[kMaxStreams] = {0};
    for (int b = 0; b < kMaxStreams; ++b) ctx[b] = mix64(cfg.seed ^ (uint64_t(b) << 32));
    double acc_ns = 0.0;
    const int S = cfg.streams;

    for (int round = 0; round < cfg.rounds; ++round) {
        draw_round(rng, dom, round, S, f, cfg);

        auto t0 = std::chrono::steady_clock::now();
        for (int b = 0; b < S; ++b) f.K[b] = pol.offer(b, S);
        auto t1 = std::chrono::steady_clock::now();
        acc_ns += std::chrono::duration<double, std::nano>(t1 - t0).count();

        // Outcomes are drawn for every offered depth; only depths <= J are observed.
        for (int b = 0; b < S; ++b) {
            f.J[b] = 1;
            f.D[b] = kMaxK + 1;
            for (int d = 1; d <= f.K[b]; ++d) {
                if (rng.u01() < f.a[b][d]) continue;
                f.D[b] = d;
                break;
            }
        }

        const double cv = pol.cost.cv(S);
        double trunk = pol.cost.c_tr0;
        for (int b = 0; b < S; ++b) trunk += pol.cost.c_tr * double(f.K[b]);

        // Joint tail walk.
        int jmax = 1;
        bool stopped[kMaxStreams] = {false};
        double pred[kMaxStreams][kMaxK + 2] = {{0}};
        for (int j = 1;; ++j) {
            bool any = false;
            bool want[kMaxStreams] = {false};
            double agg = 0.0;
            if (pol.no_early_stop()) {
                for (int b = 0; b < S; ++b) {
                    if (!stopped[b] && j + 1 <= f.K[b]) { want[b] = true; any = true; }
                    else stopped[b] = true;
                }
            } else if (pol.joint_rule()) {
                const double lam = pol.lambda_for(S);
                for (int b = 0; b < S; ++b) {
                    if (stopped[b] || j + 1 > f.K[b]) { stopped[b] = true; continue; }
                    const double s = pol.surv(f, b, j + 1, j);
                    pred[b][j + 1] = s;
                    const double g = s * (1.0 + lam * pol.cost.c_rb) - lam * (cv + pol.cost.c_rb);
                    if (g > 0.0) { want[b] = true; agg += g; }
                    else stopped[b] = true;
                }
                any = agg > lam * pol.cost.c_tail;
            } else {
                const double th = pol.theta_per_slot(S);
                for (int b = 0; b < S; ++b) {
                    if (stopped[b] || j + 1 > f.K[b]) { stopped[b] = true; continue; }
                    if (pol.surv(f, b, j + 1, j) > th) { want[b] = true; any = true; }
                    else stopped[b] = true;
                }
            }
            if (!any) break;
            jmax = j + 1;
            for (int b = 0; b < S; ++b) if (want[b]) f.J[b] = j + 1;
        }

        const double tail = pol.cost.c_tail * double(jmax - 1);
        double verify = 0.0, rollback = 0.0, tokens = 0.0, unused = 0.0;
        for (int b = 0; b < S; ++b) {
            const int A = std::min(f.D[b] - 1, f.J[b]);
            tokens += double(A + 1);
            verify += cv * double(f.J[b] + 1);
            rollback += pol.cost.c_rb * double(f.J[b] - A);
            unused += pol.cost.c_tr * double(f.K[b] - f.J[b]);
        }
        const double total = pol.cost.c_step + trunk + tail + verify + rollback;

        if (round >= cfg.warmup) {
            m.trunk += trunk; m.tail += tail; m.verify += verify;
            m.rollback += rollback; m.step += pol.cost.c_step;
            m.trunk_unused += unused;
            m.tokens += tokens; m.cost += total; m.rounds += 1.0;
            m.tail_steps += double(jmax - 1);
            for (int b = 0; b < S; ++b) {
                const int A = std::min(f.D[b] - 1, f.J[b]);
                m.rows_offered += double(f.K[b]);
                m.rows_used += double(f.J[b]);
                m.rows_rejected += double(f.J[b] - A);
            }
        }

        // Exactness model. The target's decision at a position is a function of
        // the committed prefix (a rolling context hash), so committing any token
        // that is not the target's own decision diverges the stream from there
        // on. This makes the exactness test non-vacuous.
        if (collect_tokens) {
            for (int b = 0; b < S; ++b) {
                const int A = std::min(f.D[b] - 1, f.J[b]);
                uint64_t c = ctx[b];
                for (int d = 1; d <= A + 1; ++d) {
                    uint64_t k = 0;
                    if (!cfg.greedy) {
                        k = cfg.seed ^ (uint64_t(b) << 32) ^ (pos[b] + uint64_t(d));
                        if (cfg.sampled_key_has_step) k ^= uint64_t(round) * 0x9e3779b97f4a7c15ULL;
                    }
                    const uint32_t t = uint32_t(mix64(c ^ k) >> 32);
                    c = mix64(c + uint64_t(t) + 1u);
                    if (b == 0) toks.push_back(t);
                }
                ctx[b] = c;
                pos[b] += uint64_t(A + 1);
            }
        }

        if (calib) {
            for (int b = 0; b < S; ++b)
                for (int d = 2; d <= f.J[b]; ++d)
                    if (pred[b][d] > 0.0) calib->add(pred[b][d], f.D[b] > d);
        }

        auto t2 = std::chrono::steady_clock::now();
        pol.on_round(f, S, tokens, total);
        auto t3 = std::chrono::steady_clock::now();
        acc_ns += std::chrono::duration<double, std::nano>(t3 - t2).count();
    }
    out.policy_ns = acc_ns;
    out.alarms = pol.hz.alarms() + pol.hz.switches;
    out.stream_tokens = std::move(toks);
    return out;
}

// --------------------------------------------------------------- self tests

int failures = 0;
void check(bool ok, const char *what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}

void test_greedy_exactness() {
    std::printf("test_greedy_exactness\n");
    SimConfig cfg;
    cfg.domain = 0; cfg.streams = 3; cfg.rounds = 4000; cfg.seed = 777; cfg.greedy = true;
    const Kind kinds[] = {Kind::FixedK, Kind::EngineRule, Kind::KStar, Kind::LearnedConstTheta,
                          Kind::LearnedFixedOffer, Kind::Learned, Kind::Oracle, Kind::OracleCal};
    const int fks[] = {1, 8, 3, 8, 8, 8, 8, 8};
    // Policies commit different token counts over a fixed round budget, so the
    // property under test is: the committed token at every absolute position is
    // the target's own decision there. With the context chain, a single wrong
    // commit corrupts everything after it, so a common-prefix match is a strong
    // test, not a weak one.
    auto prefix_match = [](const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
        const size_t n = std::min(a.size(), b.size());
        for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) return false;
        return n > 1000;
    };
    std::vector<uint32_t> ref;
    bool all_same = true;
    for (int i = 0; i < 8; ++i) {
        Policy p;
        p.init(kinds[i], fks[i], cfg.cost);
        RunResult r = simulate(p, cfg, true);
        if (i == 0) ref = r.stream_tokens;
        else if (!prefix_match(r.stream_tokens, ref)) {
            all_same = false;
            std::printf("    %s diverged (%zu vs %zu tokens)\n", kind_name(kinds[i]),
                        r.stream_tokens.size(), ref.size());
        }
    }
    check(all_same, "greedy committed stream identical across all 8 policies");

    SimConfig s1 = cfg; s1.greedy = false; s1.sampled_key_has_step = false;
    Policy a; a.init(Kind::FixedK, 8, s1.cost);
    Policy b; b.init(Kind::Learned, 8, s1.cost);
    check(prefix_match(simulate(a, s1, true).stream_tokens,
                       simulate(b, s1, true).stream_tokens),
          "sampled stream identical when the verify key omits step_id");
    SimConfig s2 = cfg; s2.greedy = false; s2.sampled_key_has_step = true;
    Policy c; c.init(Kind::FixedK, 8, s2.cost);
    Policy d; d.init(Kind::Learned, 8, s2.cost);
    check(!prefix_match(simulate(c, s2, true).stream_tokens,
                        simulate(d, s2, true).stream_tokens),
          "sampled stream DIVERGES when the key includes step_id (reference behaviour)");
}

void test_rule_vs_bruteforce() {
    std::printf("test_rule_vs_bruteforce\n");
    const double h[2][4] = {{0.10, 0.20, 0.35, 0.50}, {0.05, 0.40, 0.60, 0.70}};
    Cost c; c.c_step = 0; c.c_tr0 = 0; c.c_tr = 0; c.c_tail = 1.2; c.c_v = 1.0; c.c_rb = 0.1;
    c.kappa = 0;
    bool ok = true;
    for (double lam : {0.05, 0.15, 0.30, 0.60, 1.20}) {
        double S[2][5];
        for (int b = 0; b < 2; ++b) {
            S[b][0] = 1.0;
            for (int d = 1; d <= 4; ++d) S[b][d] = S[b][d - 1] * (1.0 - h[b][d - 1]);
        }
        auto value = [&](int J0, int J1) {
            const int J[2] = {J0, J1};
            double R = 0, T = c.c_tail * double(std::max(J0, J1) - 1);
            for (int b = 0; b < 2; ++b) {
                R += 1.0;
                double rej = 0;
                for (int d = 1; d <= J[b]; ++d) { R += S[b][d]; rej += 1.0 - S[b][d]; }
                T += c.c_v * double(J[b] + 1) + c.c_rb * rej;
            }
            return R - lam * T;
        };
        double best = -1e18;
        for (int J0 = 1; J0 <= 4; ++J0)
            for (int J1 = 1; J1 <= 4; ++J1) best = std::max(best, value(J0, J1));
        int J[2] = {1, 1};
        bool stopped[2] = {false, false};
        for (int j = 1;; ++j) {
            double agg = 0; bool want[2] = {false, false};
            for (int b = 0; b < 2; ++b) {
                if (stopped[b] || j + 1 > 4) { stopped[b] = true; continue; }
                const double g = S[b][j + 1] * (1.0 + lam * c.c_rb) - lam * (c.c_v + c.c_rb);
                if (g > 0) { want[b] = true; agg += g; } else stopped[b] = true;
            }
            if (!(agg > lam * c.c_tail)) break;
            for (int b = 0; b < 2; ++b) if (want[b]) J[b] = j + 1;
        }
        if (value(J[0], J[1]) < best - 1e-9) {
            ok = false;
            std::printf("    lam=%.2f rule=(%d,%d) %.6f < best %.6f\n", lam, J[0], J[1],
                        value(J[0], J[1]), best);
        }
    }
    check(ok, "joint threshold rule attains the brute-force optimum at 5 lambda values");
}

void test_censoring_unbiased() {
    std::printf("test_censoring_unbiased\n");
    const double h_true = 0.20;
    Rng rng(4242);
    HazardModel hz;
    hz.gamma = 0.9995;      // long memory: this test is about bias, not drift
    hz.cusum_thresh = 1e9;  // no resets, so nothing masks a censoring bias
    double naive_num = 0, naive_den = 0, emitted = 0, rounds = 0;
    for (int round = 0; round < 60000; ++round) {
        const int K = 1 + int(rng.u01() * 8.0);
        int D = kMaxK + 1;
        for (int d = 1; d <= K; ++d) if (rng.u01() < h_true) { D = d; break; }
        std::vector<std::array<double, kNF>> phi;
        std::vector<int> y;
        const int lim = std::min(D, K);  // verified depths only
        for (int d = 1; d <= lim; ++d) {
            std::array<double, kNF> p{};
            HazardModel::features(0.5, 0.5, false, d, p.data());
            phi.push_back(p);
            y.push_back(D == d ? 1 : 0);
        }
        hz.update(phi, y);
        const int A = std::min(D - 1, K);
        naive_num += double(A); naive_den += double(K);
        emitted += double(A + 1); rounds += 1.0;
    }
    double phi[kNF];
    HazardModel::features(0.5, 0.5, false, 1, phi);
    const double h_hat = hz.hazard(phi);
    const double naive_h = 1.0 - naive_num / naive_den;
    const double true_len = 1.0 + (1.0 - h_true) / h_true;   // 1 + E[accepted] uncensored
    const double obs_len = emitted / rounds;
    std::printf("    true hazard %.4f | censored-EKF %.4f | naive 1-A/J %.4f\n",
                h_true, h_hat, naive_h);
    std::printf("    emitted-length estimate %.3f vs uncensored truth %.3f (bias %.1f%%)\n",
                obs_len, true_len, 100.0 * (obs_len - true_len) / true_len);
    check(std::fabs(h_hat - h_true) < 0.025, "censored EKF recovers the true hazard");
    check(naive_h > h_true + 0.10, "naive 1-accepted/used hazard is badly wrong");
    check(obs_len < true_len * 0.80, "emitted-length summary is biased low by censoring");
}

}  // namespace

// ------------------------------------------------------------ experiment driver

namespace {

RunResult run_one(Kind k, int fk, const SimConfig &cfg, int cap = kMaxK,
                  double gamma = 0.985, Policy *out_policy = nullptr) {
    Policy p;
    p.init(k, fk, cfg.cost, cap, gamma);
    RunResult r = simulate(p, cfg, false);
    if (out_policy) *out_policy = p;
    return r;
}

// Oracle: exact stopping rule with the generator's true survival and the true
// costs, swept over every fixed offer cap. This bounds any policy in the
// (fixed offer, optimal stop) class. It does NOT bound policies with an
// adaptive per-stream offer, and learned_full is measured to exceed it at some
// stream counts, which is a result about adaptive offering, not a contradiction.
RunResult run_oracle(Kind k, const SimConfig &cfg, const std::vector<int> &caps, int *won = nullptr) {
    RunResult best;
    int bcap = 0;
    for (int cap : caps) {
        double lam = 0.0;
        RunResult r;
        for (int pass = 0; pass < 3; ++pass) {
            Policy p;
            p.init(k, 8, cfg.cost, cap, 1.0);
            if (lam > 0.0) { p.rate.num = lam; p.rate.den = 1.0; }
            r = simulate(p, cfg, false);
            lam = r.m.rate();
        }
        if (r.m.rate() > best.m.rate()) { best = r; bcap = cap; }
    }
    if (won) *won = bcap;
    return best;
}

RunResult run_oracle_at_cap(Kind k, const SimConfig &cfg, int cap) {
    return run_oracle(k, cfg, {cap});
}

double best_fixed_k(const SimConfig &cfg, int *which) {
    double best = 0.0; int bk = 1;
    for (int k = 1; k <= kMaxK; ++k) {
        RunResult r = run_one(Kind::FixedK, k, cfg);
        if (r.m.rate() > best) { best = r.m.rate(); bk = k; }
    }
    if (which) *which = bk;
    return best;
}

void print_row(const char *tag, const SimConfig &cfg, const char *name, const RunResult &r,
               double oracle_rate) {
    const Metrics &m = r.m;
    const double waste = m.cost > 0 ? (m.trunk_unused + m.rollback) / m.cost : 0.0;
    std::printf("%s,%d,%s,%.5f,%.4f,%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.1f,%.2f,%llu,%s\n",
                tag, cfg.streams, name, m.rate(), m.tokens / std::max(1.0, m.rounds),
                m.rows_offered / std::max(1.0, m.rounds),
                m.rows_used / std::max(1.0, m.rounds),
                m.rows_rejected / std::max(1.0, m.rounds),
                m.tail_steps / std::max(1.0, m.rounds),
                100.0 * m.trunk / std::max(1e-9, m.cost),
                100.0 * m.tail / std::max(1e-9, m.cost),
                100.0 * m.verify / std::max(1e-9, m.cost),
                100.0 * waste,
                (unsigned long long)r.alarms,
                oracle_rate > 0 ? std::to_string(100.0 * (oracle_rate - m.rate()) / oracle_rate).c_str()
                                : "na");
}

void experiments(int rounds) {
    std::printf("\n# ALL ACCEPTANCE DATA IS SYNTHETIC. Rates are tokens per cost unit,\n");
    std::printf("# not tok/s. cost unit = one solo target verify row.\n");
    std::printf("# columns: tag,streams,policy,rate,tok/round,offered/round,used/round,"
                "rejected/round,tailsteps/round,trunk%%,tail%%,verify%%,waste%%,alarms,oracle_gap%%\n");

    std::printf("\n# SECTION main: 5 synthetic domains x streams, central cost point\n");
    const int stream_set[] = {1, 2, 4, 8};
    for (int dom = 0; dom < 5; ++dom) {
        for (int S : stream_set) {
            SimConfig cfg;
            cfg.domain = dom; cfg.streams = S; cfg.rounds = rounds;
            const std::string tag = make_domain(dom).name;
            const RunResult lf = run_one(Kind::Learned, 8, cfg);
            const int lcap = std::clamp(
                int(std::lround(lf.m.rows_offered / std::max(1.0, lf.m.rounds) / double(S))),
                1, kMaxK);
            int ocap = 0;
            const RunResult orc = run_oracle(Kind::Oracle, cfg, {1, 2, 3, 4, 5, 6, 7, 8}, &ocap);
            const RunResult orcc = run_oracle(Kind::OracleCal, cfg, {1, 2, 3, 4, 5, 6, 7, 8});
            const RunResult orm = run_oracle_at_cap(Kind::Oracle, cfg, lcap);
            const double orate = orc.m.rate();
            int bk = 1;
            best_fixed_k(cfg, &bk);
            const RunResult rbf = run_one(Kind::FixedK, bk, cfg);
            const RunResult reng = run_one(Kind::EngineRule, 8, cfg);
            const RunResult rks = run_one(Kind::KStar, 8, cfg);
            const RunResult rth = run_one(Kind::LearnedConstTheta, 8, cfg);
            const RunResult rca = run_one(Kind::LearnedFixedOffer, 8, cfg);
            print_row(tag.c_str(), cfg, "bestFixedK", rbf, orate);
            print_row(tag.c_str(), cfg, "engine_rule", reng, orate);
            print_row(tag.c_str(), cfg, "k_star", rks, orate);
            print_row(tag.c_str(), cfg, "learned_theta0.30", rth, orate);
            print_row(tag.c_str(), cfg, "learned_costaware_K8", rca, orate);
            print_row(tag.c_str(), cfg, "learned_full", lf, orate);
            print_row(tag.c_str(), cfg, "oracle_cal", orcc, orate);
            print_row(tag.c_str(), cfg, "oracle_matchedcap", orm, orate);
            print_row(tag.c_str(), cfg, "oracle", orc, orate);
            const double bf = rbf.m.rate();
            std::printf("#   %s S=%d | bestFixedK=%d | oracle best cap=%d | learned mean offer=%.2f\n",
                        tag.c_str(), S, bk, ocap,
                        lf.m.rows_offered / std::max(1.0, lf.m.rounds) / double(S));
            std::printf("#   vs bestFixedK: engine_rule %+.1f%%  k_star %+.1f%%"
                        "  learned_theta0.30 %+.1f%%  learned_costaware %+.1f%%"
                        "  learned_full %+.1f%%  | stop-gap at matched cap %+.1f%%\n",
                        100.0 * (reng.m.rate() / bf - 1.0),
                        100.0 * (rks.m.rate() / bf - 1.0),
                        100.0 * (rth.m.rate() / bf - 1.0),
                        100.0 * (rca.m.rate() / bf - 1.0),
                        100.0 * (lf.m.rate() / bf - 1.0),
                        100.0 * (lf.m.rate() / orm.m.rate() - 1.0));
        }
    }

    std::printf("\n# SECTION costgrid: one-at-a-time around the central cost point\n");
    std::printf("# (domain=tools, streams as given)\n");
    for (int S : {1, 4}) {
        for (double ct : {0.02, 0.05, 0.10, 0.25, 0.60}) {
            SimConfig cfg; cfg.domain = 2; cfg.streams = S; cfg.rounds = rounds;
            cfg.cost.c_tail = ct;
            const RunResult orc = run_oracle(Kind::Oracle, cfg, {1, 2, 3, 4, 5, 6, 7, 8});
            const double orate = orc.m.rate();
            int bk = 1; best_fixed_k(cfg, &bk);
            print_row("cost_tail", cfg, "bestFixedK", run_one(Kind::FixedK, bk, cfg), orate);
            print_row("cost_tail", cfg, "engine_rule", run_one(Kind::EngineRule, 8, cfg), orate);
            print_row("cost_tail", cfg, "learned_full", run_one(Kind::Learned, 8, cfg), orate);
            print_row("cost_tail", cfg, "oracle", orc, orate);
            std::printf("#   c_tail=%.2f bestFixedK=%d\n", ct, bk);
        }
        for (double ctr : {0.005, 0.02, 0.10, 0.40}) {
            SimConfig cfg; cfg.domain = 2; cfg.streams = S; cfg.rounds = rounds;
            cfg.cost.c_tr = ctr;
            const RunResult orc = run_oracle(Kind::Oracle, cfg, {1, 2, 3, 4, 5, 6, 7, 8});
            const double orate = orc.m.rate();
            int bk = 1; best_fixed_k(cfg, &bk);
            print_row("cost_trunk", cfg, "bestFixedK", run_one(Kind::FixedK, bk, cfg), orate);
            print_row("cost_trunk", cfg, "learned_full", run_one(Kind::Learned, 8, cfg), orate);
            print_row("cost_trunk", cfg, "oracle", orc, orate);
            std::printf("#   c_tr=%.2f bestFixedK=%d\n", ctr, bk);
        }
        for (double kp : {0.0, 0.15, 0.40, 1.00}) {
            SimConfig cfg; cfg.domain = 0; cfg.streams = S; cfg.rounds = rounds;
            cfg.cost.kappa = kp;
            const RunResult orc = run_oracle(Kind::Oracle, cfg, {1, 2, 3, 4, 5, 6, 7, 8});
            const double orate = orc.m.rate();
            int bk = 1; best_fixed_k(cfg, &bk);
            print_row("cost_kappa", cfg, "bestFixedK", run_one(Kind::FixedK, bk, cfg), orate);
            print_row("cost_kappa", cfg, "engine_rule", run_one(Kind::EngineRule, 8, cfg), orate);
            print_row("cost_kappa", cfg, "learned_full", run_one(Kind::Learned, 8, cfg), orate);
            print_row("cost_kappa", cfg, "oracle", orc, orate);
            std::printf("#   kappa=%.2f bestFixedK=%d\n", kp, bk);
        }
    }

    std::printf("\n# SECTION predictiveness: confidence-acceptance link slope swept\n");
    std::printf("# (domain=reasoning, noise fixed at 0.45, link forced)\n");
    for (int S : {1, 4}) {
        for (double ls : {-0.5, 0.0, 0.25, 0.5, 1.0}) {
            SimConfig cfg; cfg.domain = 1; cfg.streams = S; cfg.rounds = rounds;
            cfg.link_override = ls;
            const RunResult orc = run_oracle(Kind::Oracle, cfg, {1, 2, 3, 4, 5, 6, 7, 8});
            const RunResult orcc = run_oracle(Kind::OracleCal, cfg, {1, 2, 3, 4, 5, 6, 7, 8});
            const double orate = orc.m.rate();
            int bk = 1; best_fixed_k(cfg, &bk);
            print_row("link", cfg, "bestFixedK", run_one(Kind::FixedK, bk, cfg), orate);
            print_row("link", cfg, "engine_rule", run_one(Kind::EngineRule, 8, cfg), orate);
            print_row("link", cfg, "learned_full", run_one(Kind::Learned, 8, cfg), orate);
            print_row("link", cfg, "oracle_cal", orcc, orate);
            print_row("link", cfg, "oracle", orc, orate);
            std::printf("#   link_slope=%.2f bestFixedK=%d\n", ls, bk);
        }
    }

    std::printf("\n# SECTION transfer: hazard weights frozen on source, evaluated on target\n");
    std::printf("# rate measured after a 30%% warmup; frozen = no learning at all\n");
    for (int src = 0; src < 5; ++src) {
        SimConfig train; train.domain = src; train.streams = 1; train.rounds = rounds;
        Policy trained;
        run_one(Kind::Learned, 8, train, kMaxK, 0.985, &trained);
        for (int dst = 0; dst < 5; ++dst) {
            SimConfig ev; ev.domain = dst; ev.streams = 1; ev.rounds = rounds;
            ev.warmup = rounds * 3 / 10;
            Policy frozen = trained;
            frozen.frozen = true;
            frozen.rate.num = 2.0;
            frozen.rate.den = ev.cost.prior_step_cost();
            const RunResult rf = simulate(frozen, ev, false);
            Policy fresh; fresh.init(Kind::Learned, 8, ev.cost);
            const RunResult rc = simulate(fresh, ev, false);
            int bk = 1; best_fixed_k(ev, &bk);
            const RunResult rb = run_one(Kind::FixedK, bk, ev);
            std::printf("transfer,%d,%s->%s,frozen=%.5f,cold_adapt=%.5f,bestFixedK=%.5f(K=%d)\n",
                        1, make_domain(src).name.c_str(), make_domain(dst).name.c_str(),
                        rf.m.rate(), rc.m.rate(), rb.m.rate(), bk);
        }
    }

    std::printf("\n# SECTION calibration: predicted survival vs realized, learned_full\n");
    for (int dom : {0, 2, 3}) {
        for (int S : {1, 8}) {
            SimConfig cfg; cfg.domain = dom; cfg.streams = S; cfg.rounds = rounds;
            Policy p; p.init(Kind::Learned, 8, cfg.cost);
            Calib cal;
            simulate(p, cfg, false, &cal);
            const std::string t = make_domain(dom).name + "/S" + std::to_string(S);
            cal.print(t.c_str());
        }
    }

    std::printf("\n# SECTION overhead: policy CPU cost on this host, ns per round\n");
    for (int S : {1, 8}) {
        SimConfig cfg; cfg.domain = 2; cfg.streams = S; cfg.rounds = rounds;
        const Kind ks[] = {Kind::EngineRule, Kind::LearnedConstTheta, Kind::LearnedFixedOffer,
                           Kind::Learned, Kind::Oracle};
        for (Kind k : ks) {
            Policy p; p.init(k, 8, cfg.cost);
            const RunResult r = simulate(p, cfg, false);
            std::printf("overhead,%d,%s,%.1f\n", S, kind_name(k), r.policy_ns / cfg.rounds);
        }
    }
}

}  // namespace

int main(int argc, char **argv) {
    std::printf("A01 continuation prototype. ALL ACCEPTANCE DATA IS SYNTHETIC.\n");
    std::printf("No real drafter/target acceptance measurement exists in this lane.\n\n");
    std::printf("== self tests ==\n");
    test_greedy_exactness();
    test_rule_vs_bruteforce();
    test_censoring_unbiased();
    std::printf("failures: %d\n", failures);
    if (failures) return 1;
    if (argc > 1 && std::string(argv[1]) == "--tests-only") return 0;
    int rounds = 8000;
    if (argc > 1) rounds = std::max(200, std::atoi(argv[1]));
    experiments(rounds);
    return 0;
}
