// ma8_walk.hpp — verification walks (chain and d92 single fork), the causal
// estimator and the branch-vs-chain optimizer. Host CPU only.
//
// Rules mirrored from V (reference-v8/kernels):
//   greedy_commit_count      runtime_internal.hpp:1664-1671
//   verify_one_hot           runtime_internal.hpp:1636-1649
//   Lossless q walk          forward.cpp:3139-3215 (accept test + residual draw,
//                            one Rng per row seeded by verify_row_seed)
//   rollback is a contiguous suffix from valid_rows  forward.cpp:3236-3275
// Fork layout and isolation contract: cycle/d92/single_fork_plan.hpp.
// Fork-row sample-and-match: cycle/y05/y05_leaf_fork.hpp:609-640.
#ifndef MA8_WALK_HPP
#define MA8_WALK_HPP

#include "ma8_core.hpp"

namespace ma8 {

struct WalkSpec {
    bool broken_continue_a = false;    // negative control: keep walking A after B
    bool broken_best_sibling = false;  // negative control: adopt the likelier sibling
};

// The drafter row q and the target row p at one context.
inline void row_dist(const Model &m, const Ctx &ctx, std::vector<double> &q,
                     std::vector<double> &p) {
    uint32_t top1 = 0, top2 = 0;
    double rho = 0.0, nu = 0.0;
    m.drafter(ctx, q, top1, top2, rho, nu);
    m.target(ctx, q, top1, top2, p);
}

// Walk one frozen proposal. The walk is the only place the target is read.
inline WalkResult walk(const Model &m, const Ctx &anchor, const Proposal &pr, Mode mode,
                       uint64_t seed, uint64_t step_id, uint32_t seq_id, uint32_t emitted,
                       const WalkSpec &spec = {}) {
    WalkResult out;
    const uint32_t n = m.p.vocab;
    const Shape &s = pr.shape;
    std::vector<double> q(n), p(n), resid(n);
    Ctx ctx = anchor;
    uint32_t row = 0, depth = 0;
    int32_t branch = -1;  // -1 trunk, 0 branch A, 1 branch B
    for (;;) {
        row_dist(m, ctx, q, p);
        Rng vrng(verify_row_seed(seed, step_id, seq_id, emitted + row));
        // Which depth does this row predict, and is there a draft for it?
        const uint32_t pred = depth + 1u;
        bool has_draft = false, fork_row = false;
        uint32_t draft = 0, alt = 0;
        if (s.kind == Kind::Chain) {
            if (pred <= s.K) { has_draft = true; draft = pr.x[pred - 1u]; alt = pr.b[pred - 1u]; }
        } else if (branch < 0) {
            if (pred <= s.j) {
                has_draft = true;
                draft = pr.x[pred - 1u];
                alt = pr.b[pred - 1u];
                fork_row = (pred == s.j);
            }
        } else if (branch == 0 || spec.broken_continue_a) {
            // branch A rows sit at plan index == depth and draft up to depth K-1
            if (pred <= s.K - 1u) { has_draft = true; draft = pr.x[pred - 1u]; alt = pr.b[pred - 1u]; }
        }
        // branch B holds the runner-up token and yields exactly one bonus token
        uint32_t tok = 0;
        bool accepted = false;
        if (!has_draft) {
            tok = (mode == Mode::Greedy) ? argmax_id(p) : sample_distribution(p, vrng);
            out.emitted.push_back(tok);
            break;
        }
        if (mode == Mode::Greedy) {
            tok = argmax_id(p);
            accepted = (tok == draft) || (fork_row && tok == alt);
        } else if (mode == Mode::OneHot) {
            tok = sample_distribution(p, vrng);
            accepted = (tok == draft) || (fork_row && tok == alt);
        } else {
            const size_t base = size_t(pred - 1u) * n;
            if (pr.qrow.size() < base + n || !(pr.qrow[base + draft] > 0.0)) {
                // No silent fallback: without the drafter's q the accept test is undefined.
                std::fprintf(stderr, "ma8: frozen proposal has no usable q row at depth %u\n", pred);
                std::abort();
            }
            if (vrng.uniform01() * pr.qrow[base + draft] < p[draft]) {
                tok = draft;
                accepted = true;
            } else {
                double z = 0.0;
                for (uint32_t t = 0; t < n; ++t) {
                    const double qv = pr.qrow[base + t];
                    resid[t] = p[t] > qv ? p[t] - qv : 0.0;
                    z += resid[t];
                }
                if (!(z > 0.0)) {
                    // Unreachable for normalised p, q: a failed accept test implies p < q
                    // somewhere, so the residual is non-empty. Fail fast instead of guessing.
                    std::fprintf(stderr, "ma8: empty residual at depth %u\n", pred);
                    std::abort();
                }
                tok = sample_distribution(resid, vrng);
                accepted = fork_row && tok == alt;
            }
        }
        if (spec.broken_best_sibling && fork_row) {
            // negative control: adopt whichever sibling the target prefers
            tok = p[draft] >= p[alt] ? draft : alt;
            accepted = true;
        }
        out.emitted.push_back(tok);
        if (!accepted) break;
        if (fork_row) {
            branch = (tok == draft) ? 0 : 1;
            if (branch == 1) out.alt_hit = true;
            // The plan row carries the drafted token, not the committed one. A walk that
            // keeps following branch A after the runner-up matched therefore
            // evaluates the wrong context, exactly as it would in the engine.
            ctx.toks.push_back((spec.broken_continue_a && branch == 1) ? draft : tok);
            depth = pred;
            row = (branch == 0 || spec.broken_continue_a) ? s.baseA() : s.baseB();
            continue;
        }
        ctx.toks.push_back(tok);
        depth = pred;
        row = depth;  // chain rows and branch A rows both sit at index == depth
        // No early exit here: the chain's last plan row (row K) has no draft, so the
        // next iteration emits the bonus token and stops. Breaking early would cap the
        // chain at K commits and hide exactly the P_K term the fork pays.
    }
    out.commits = uint32_t(out.emitted.size());
    return out;
}

// ---------------------------------------------------------------------------
// Causal per-session estimator. Only completed steps are recorded.
// ---------------------------------------------------------------------------
struct SessionStats {
    std::vector<double> reach;   // reach[d-1] : steps that evaluated depth d
    std::vector<double> accept;  // accept[d-1]: steps that accepted depth d
    std::vector<double> althit;  // althit[d-1]: steps whose emitted token at depth d == runner-up

    void ensure(uint32_t K) {
        if (reach.size() < K + 2u) {
            reach.resize(K + 2u, 0.0);
            accept.resize(K + 2u, 0.0);
            althit.resize(K + 2u, 0.0);
        }
    }
    double rate_accept(uint32_t d) const {  // A_d with a Jeffreys prior
        const double r = d - 1u < reach.size() ? reach[d - 1u] : 0.0;
        const double a = d - 1u < accept.size() ? accept[d - 1u] : 0.0;
        return (a + 0.5) / (r + 1.0);
    }
    double rate_alt(uint32_t d) const {     // D_d with a Jeffreys prior
        const double r = d - 1u < reach.size() ? reach[d - 1u] : 0.0;
        const double a = d - 1u < althit.size() ? althit[d - 1u] : 0.0;
        return (a + 0.5) / (r + 1.0);
    }
};

// ---------------------------------------------------------------------------
// Optimizer. Input is the frozen proposal's own numbers plus causal history.
// It never sees the target for the step it is planning.
// ---------------------------------------------------------------------------
enum class Policy : uint8_t {
    ChainAlways,      // production-equivalent control
    DrafterOnly,      // O1: zero target feedback, drafter numbers only
    CausalCalibrated  // O2: causal history of completed steps
};

// Predicted law under a policy. Neither policy reads the target of the step
// being planned: O1 uses the drafter's own numbers, O2 the completed history.
inline Law predicted_law(Policy pol, const Proposal &pr, const SessionStats &st, uint32_t K) {
    Law l;
    l.A.resize(K, 0.0);
    l.D.resize(K, 0.0);
    for (uint32_t d = 1; d <= K; ++d) {
        if (pol == Policy::DrafterOnly) {
            l.A[d - 1u] = d - 1u < pr.rho.size() ? std::min(1.0, pr.rho[d - 1u]) : 0.0;
            l.D[d - 1u] = d - 1u < pr.nu.size() ? std::min(1.0, pr.nu[d - 1u]) : 0.0;
        } else {
            l.A[d - 1u] = st.rate_accept(d);
            l.D[d - 1u] = st.rate_alt(d);
        }
    }
    return l;
}

// Choose the shape that maximises predicted commits per charged step cost.
inline Shape choose(Policy pol, const Proposal &pr_drafter_only, const SessionStats &st,
                    uint32_t K, const Cost &cost) {
    const Law l = predicted_law(pol, pr_drafter_only, st, K);
    const double base = chain_commits(l.A, K);
    Shape best = chain_shape(K);
    double best_value = base / cost.step(best);
    if (pol == Policy::ChainAlways) return best;
    for (uint32_t j = 1; j + 1 <= K; ++j) {
        const Shape f = fork_shape(K, j);
        if (!f.valid()) continue;
        const double g = fork_gain(l.A, l.D, K, j);
        if (g <= 0.0) continue;
        const double value = (base + g) / cost.step(f);
        if (value > best_value) {
            best_value = value;
            best = f;
        }
    }
    return best;
}

} // namespace ma8
#endif // MA8_WALK_HPP
