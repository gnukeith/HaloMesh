// ma8_exact.hpp — exact rational enumeration of one frozen proposal for the
// chain and the d92 single fork, walked jointly on shared randomness.
//
// This is the L1 core: it proves the closed-form gain, the +-1 coupling and
// the per-row emitted law without any sampling. Host CPU only.
#ifndef MA8_EXACT_HPP
#define MA8_EXACT_HPP

#include "ma8_walk.hpp"

namespace ma8 {

// A first-order target/drafter pair with rational transition rows.
struct RatModel {
    uint32_t n = 3;
    std::vector<std::vector<Frac>> p;  // p[last][token]
    std::vector<std::vector<Frac>> q;  // q[last][token]
};

struct EnumOut {
    Frac e_chain{0, 1}, e_fork{0, 1};
    Frac diff_prob[3];                        // index 0,1,2 -> commits diff -1,0,+1
    std::vector<std::vector<Frac>> emit_law;  // [ctx][token] accumulated probability
    std::vector<Frac> ctx_weight;             // [ctx]
    std::vector<Frac> reach, accept, althit;  // [depth-1], chain arm only
    uint64_t leaves = 0;
    uint64_t drafter_paths = 0;
    bool bad_q = false;
    bool coupling_violated = false;
    EnumOut() { for (auto &d : diff_prob) d = Frac{0, 1}; }
};

struct Cell {
    uint32_t token = 0;
    Frac prob{0, 1};
    bool accept_draft = false;
};

// Outcome cells at one row. LosslessQ mirrors forward.cpp:3157-3186.
inline void row_cells(Mode mode, const std::vector<Frac> &p, const std::vector<Frac> &q,
                      bool has_draft, uint32_t draft, std::vector<Cell> &cells,
                      std::vector<Frac> &resid, bool &bad_q) {
    cells.clear();
    const uint32_t n = uint32_t(p.size());
    if (!has_draft) {
        if (mode == Mode::Greedy) {  // the bonus row still emits the target argmax
            uint32_t best = 0;
            for (uint32_t t = 1; t < n; ++t)
                if (fdbl(p[t]) > fdbl(p[best]) || (p[t].n * p[best].d == p[best].n * p[t].d && t < best))
                    best = t;
            cells.push_back(Cell{best, Frac{1, 1}, false});
            return;
        }
        for (uint32_t t = 0; t < n; ++t)
            if (fpositive(p[t])) cells.push_back(Cell{t, p[t], false});
        return;
    }
    if (mode == Mode::Greedy) {
        uint32_t best = 0;
        for (uint32_t t = 1; t < n; ++t)
            if (fdbl(p[t]) > fdbl(p[best]) || (p[t].n * p[best].d == p[best].n * p[t].d && t < best))
                best = t;
        cells.push_back(Cell{best, Frac{1, 1}, best == draft});
        return;
    }
    if (mode == Mode::OneHot) {
        for (uint32_t t = 0; t < n; ++t)
            if (fpositive(p[t])) cells.push_back(Cell{t, p[t], t == draft});
        return;
    }
    if (!fpositive(q[draft])) { bad_q = true; return; }
    Frac a = fr(p[draft].n * q[draft].d, p[draft].d * q[draft].n);  // p(d)/q(d)
    if (a.n >= a.d) a = Frac{1, 1};
    const Frac rej = fsub(Frac{1, 1}, a);
    cells.push_back(Cell{draft, a, true});
    if (!fpositive(rej)) return;
    resid.assign(n, Frac{0, 1});
    Frac z{0, 1};
    for (uint32_t t = 0; t < n; ++t) {
        const Frac d = fsub(p[t], q[t]);
        if (fpositive(d)) { resid[t] = d; z = fadd(z, d); }
    }
    if (!fpositive(z)) return;
    for (uint32_t t = 0; t < n; ++t)
        if (fpositive(resid[t]))
            cells.push_back(Cell{t, fmul(rej, fr(resid[t].n * z.d, resid[t].d * z.n)), false});
}

struct EnumCtx {
    const RatModel *rm = nullptr;
    Mode mode = Mode::Greedy;
    Shape shape;
    uint32_t anchor = 0;
    std::vector<uint32_t> x, b;           // frozen drafter proposal
    std::vector<std::vector<Frac>> qrow;  // drafter row per proposed depth
    EnumOut *out = nullptr;
    std::vector<Cell> cells;
    std::vector<Frac> resid;
    bool bad_q = false;
};

inline void enum_walk(EnumCtx &ec, uint32_t depth, uint32_t ctx_tok, bool chain_alive,
                      bool fork_alive, bool fork_on_b, Frac prob, uint32_t cc, uint32_t cf) {
    if (!fpositive(prob)) return;
    EnumOut &o = *ec.out;
    if (!chain_alive && !fork_alive) {
        ++o.leaves;
        o.e_chain = fadd(o.e_chain, fmul(prob, Frac{i128(cc), 1}));
        o.e_fork = fadd(o.e_fork, fmul(prob, Frac{i128(cf), 1}));
        const int32_t d = int32_t(cf) - int32_t(cc);
        if (d < -1 || d > 1) { o.coupling_violated = true; o.diff_prob[1] = fadd(o.diff_prob[1], prob); return; }
        o.diff_prob[d + 1] = fadd(o.diff_prob[d + 1], prob);
        return;
    }
    const RatModel &rm = *ec.rm;
    const std::vector<Frac> &p = rm.p[ctx_tok];
    const uint32_t pred = depth + 1u;
    const uint32_t K = ec.shape.K;
    const bool is_fork_row = (ec.shape.kind == Kind::Fork) && !fork_on_b && pred == ec.shape.j;
    const bool chain_has_draft = chain_alive && pred <= K;
    const bool fork_has_draft = fork_alive && !fork_on_b && pred <= K - 1u;
    const bool any_draft = chain_has_draft || fork_has_draft;
    const uint32_t draft = (pred - 1u < ec.x.size()) ? ec.x[pred - 1u] : 0u;
    const uint32_t alt = (pred - 1u < ec.b.size()) ? ec.b[pred - 1u] : 0u;
    if (chain_alive && pred - 1u < o.reach.size())
        o.reach[pred - 1u] = fadd(o.reach[pred - 1u], prob);
    // Local per invocation: the recursion must not alias the parent's cells.
    std::vector<Cell> cells;
    std::vector<Frac> resid;
    bool bad_q = false;
    row_cells(ec.mode, p, rm.q[ctx_tok], any_draft, draft, cells, resid, bad_q);
    if (bad_q) { o.bad_q = true; return; }
    for (const Cell &c : cells) {
        const Frac np = fmul(prob, c.prob);
        if (!fpositive(np)) continue;
        o.ctx_weight[ctx_tok] = fadd(o.ctx_weight[ctx_tok], np);
        o.emit_law[ctx_tok][c.token] = fadd(o.emit_law[ctx_tok][c.token], np);
        bool chain_next = false;
        bool fork_alive_next = fork_alive, fork_on_b_next = fork_on_b;
        uint32_t ncc = cc, ncf = cf;
        if (chain_alive) {
            ncc += 1u;
            if (chain_has_draft && c.accept_draft) {
                chain_next = true;
                if (pred - 1u < o.accept.size()) o.accept[pred - 1u] = fadd(o.accept[pred - 1u], np);
            }
            if (pred - 1u < o.althit.size() && c.token == alt)
                o.althit[pred - 1u] = fadd(o.althit[pred - 1u], np);
        }
        if (fork_alive) {
            ncf += 1u;
            if (!fork_has_draft) {
                fork_alive_next = false;  // branch B's bonus row, or branch A exhausted
            } else if (is_fork_row) {
                if (c.token == alt) fork_on_b_next = true;       // adopt branch B
                else if (c.token != draft) fork_alive_next = false;
            } else if (!c.accept_draft) {
                fork_alive_next = false;
            }
        }
        enum_walk(ec, depth + 1u, c.token, chain_next, fork_alive_next, fork_on_b_next, np, ncc, ncf);
    }
}

// Enumerate the drafter's own proposal path, then the joint walk for it.
inline void enum_proposal(EnumCtx &ec, uint32_t depth, uint32_t ctx_tok, Frac prob) {
    const RatModel &rm = *ec.rm;
    const uint32_t K = ec.shape.K;
    const uint32_t depth_max = K;  // the chain arm needs the K-th token too
    if (depth > depth_max) {
        ++ec.out->drafter_paths;
        enum_walk(ec, 0u, ec.anchor, true, ec.shape.kind == Kind::Fork, false, prob, 0u, 0u);
        return;
    }
    const std::vector<Frac> &q = rm.q[ctx_tok];
    uint32_t argmax = 0;
    for (uint32_t v = 1; v < rm.n; ++v)
        if (fdbl(q[v]) > fdbl(q[argmax])) argmax = v;
    for (uint32_t t = 0; t < rm.n; ++t) {
        if (!fpositive(q[t])) continue;
        const bool deterministic = (ec.mode != Mode::LosslessQ);
        if (deterministic && t != argmax) continue;
        uint32_t second = t;
        Frac secondv{0, 1};
        for (uint32_t v = 0; v < rm.n; ++v)
            if (v != t && fpositive(q[v]) && (second == t || fdbl(q[v]) > fdbl(secondv))) {
                second = v;
                secondv = q[v];
            }
        const size_t saved = ec.x.size();
        ec.x.push_back(t);
        ec.b.push_back(second);
        ec.qrow.push_back(q);
        const Frac np = deterministic ? prob : fmul(prob, q[t]);
        enum_proposal(ec, depth + 1u, t, np);
        ec.x.resize(saved);
        ec.b.resize(saved);
        ec.qrow.resize(saved);
    }
}

inline EnumOut enumerate(const RatModel &rm, Mode mode, const Shape &shape, uint32_t anchor) {
    EnumOut out;
    out.emit_law.assign(rm.n, std::vector<Frac>(rm.n, Frac{0, 1}));
    out.ctx_weight.assign(rm.n, Frac{0, 1});
    out.reach.assign(shape.K + 2u, Frac{0, 1});
    out.accept.assign(shape.K + 2u, Frac{0, 1});
    out.althit.assign(shape.K + 2u, Frac{0, 1});
    EnumCtx ec;
    ec.rm = &rm;
    ec.mode = mode;
    ec.shape = shape;
    ec.anchor = anchor;
    ec.out = &out;
    enum_proposal(ec, 1u, anchor, Frac{1, 1});
    out.bad_q = out.bad_q || ec.bad_q;
    return out;
}

} // namespace ma8
#endif // MA8_EXACT_HPP
