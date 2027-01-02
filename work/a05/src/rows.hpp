#pragma once
// A05: the two unmodified reference-v8 verify-row paths, expressed as
// deterministic functions of the engine's own lattice draws, plus exact
// lattice-count machinery. No probabilities are ever compared in floating point:
// every law below is an exact integer count over the draw lattice.

#include "fp32_model.hpp"
#include "ref_v8.hpp"

#include <cstdint>
#include <vector>

namespace a05 {

// The engine's uniform01 is double(next() >> 11) * 0x1.0p-53, i.e. k * 2^-53 for
// k in [0, 2^53). A reduced lattice keeps the identical structure with fewer points.
struct Lattice {
    unsigned bits;
    explicit Lattice(unsigned b) : bits(b) {}
    uint64_t size() const { return uint64_t(1) << bits; }
    double u(uint64_t k) const { return std::ldexp(double(k), -int(bits)); }
};

struct Row {
    int V = 0;
    std::vector<float> p_logits;   // target row
    std::vector<float> q_logits;   // draft row
    float temperature = 1.f;       // sp.temperature
    float q_temperature = 1.f;     // pending_q_temp
    uint32_t top_k = 0;            // penalties only reach the CPU path
    float top_p = 1.f;
    uint32_t draft_tok = 0;
    bool draft_row = true;         // false = bonus row (pure target sample)
};

// ---------------------------------------------------------------- CPU FP64 row
// forward.cpp:3135-3205 (verify_one_row) and forward.cpp:2696-2713 (CPU residual
// fallback). Two draws for a draft row, one for a bonus row.
struct CpuRow {
    Row cfg;
    std::vector<double> p_probs, q_probs, residual;
    std::vector<double> p_acc, res_acc;   // FP64 running prefix sums, index order
    double p_total = 0.0, res_total = 0.0;
    double p_d = 0.0, q_d = 0.0;
    bool residual_ok = false;             // z > 0 && finite, else the engine errors out

    explicit CpuRow(const Row &r) : cfg(r) {
        ref::build_distribution(cfg.p_logits.data(), cfg.V, cfg.temperature, cfg.top_k,
                                cfg.top_p, p_probs);
        ref::build_distribution(cfg.q_logits.data(), cfg.V, cfg.q_temperature, 0u, 1.f, q_probs);
        p_d = p_probs[cfg.draft_tok];
        q_d = q_probs[cfg.draft_tok];
        prefix(p_probs, p_acc, p_total);
        residual.assign(size_t(cfg.V), 0.0);
        double z = 0.0;
        for (int t = 0; t < cfg.V; ++t) {
            const double qv = q_probs[size_t(t)];
            const double rv = p_probs[size_t(t)] > qv ? p_probs[size_t(t)] - qv : 0.0;
            residual[size_t(t)] = rv;
            z += rv;
        }
        residual_ok = (z > 0.0) && std::isfinite(z);
        prefix(residual, res_acc, res_total);
    }

    static void prefix(const std::vector<double> &p, std::vector<double> &acc, double &total) {
        acc.assign(p.size(), 0.0);
        double a = 0.0;
        for (size_t i = 0; i < p.size(); ++i) {
            a += p[i];
            acc[i] = a;
        }
        total = a;   // math.cpp:675-676 recomputes the same sum in the same order
    }

    // forward.cpp:3157 / 3168 accept test, FP64.
    bool accepts(double u) const { return u * q_d < p_d; }

    // forward.cpp:2696-2713 and math.cpp:674-687: first index with u < acc, else
    // the last index carrying positive mass (the terminal mass).
    static uint32_t scan(const std::vector<double> &probs, const std::vector<double> &acc,
                         double total, double u_unit) {
        const double u = u_unit * total;
        uint32_t last = 0;
        bool found = false;
        uint32_t picked = 0;
        for (size_t t = 0; t < probs.size(); ++t) {
            if (probs[t] > 0.0) last = uint32_t(t);
            if (!found && u < acc[t]) {
                picked = uint32_t(t);
                found = true;
            }
        }
        return found ? picked : last;
    }

    uint32_t residual_token(double u_res) const {
        return scan(residual, res_acc, res_total, u_res);
    }
    uint32_t bonus_token(double u) const { return scan(p_probs, p_acc, p_total, u); }

    uint32_t emit(double u1, double u2) const {
        if (!cfg.draft_row) return bonus_token(u1);
        if (accepts(u1)) return cfg.draft_tok;
        return residual_token(u2);
    }
};

// ------------------------------------------------------------ sharded FP32 row
// forward.cpp:2352-2745 (verify_sharded_unfiltered_batch) with the device kernels
// modelled in fp32_model.hpp. Requires spec_unfiltered (top_k == 0, top_p not in (0,1)).
struct ShardRow {
    Row cfg;
    fp32::Exp ex;
    int ext[3] = {0, 0, 0};
    uint32_t off[3] = {0, 0, 0};
    float inv_t_p = 1.f, inv_t_q = 1.f;
    fp32::Stats p_stats[3], q_stats[3];
    ref::ShardedSoftmaxGlobal p_glob, q_glob;
    double p_d = 0.0, q_d = 0.0;
    float r_sums[3] = {0.f, 0.f, 0.f};
    bool residual_gpu = false;   // total > 0 && finite -> device residual path
    CpuRow fallback;             // forward.cpp:2696-2713 CPU residual fallback

    ShardRow(const Row &r, const fp32::Exp &e) : cfg(r), ex(e), fallback(unfiltered(r)) {
        ref::split32_extents(cfg.V, ext);
        off[0] = 0;
        off[1] = uint32_t(ext[0]);
        off[2] = uint32_t(ext[0] + ext[1]);
        inv_t_p = ref::spec_inv_temp(cfg.temperature);
        inv_t_q = ref::spec_inv_temp(cfg.q_temperature);
        for (int k = 0; k < 3; ++k) {
            p_stats[k] = fp32::verify_stats(cfg.p_logits.data() + off[k], uint32_t(ext[k]), off[k],
                                            inv_t_p, cfg.draft_tok, ex);
            q_stats[k] = fp32::verify_stats(cfg.q_logits.data() + off[k], uint32_t(ext[k]), off[k],
                                            inv_t_q, UINT32_MAX, ex);
        }
        float pm[3], ps[3], qm[3], qs[3];
        for (int k = 0; k < 3; ++k) {
            pm[k] = p_stats[k].local_max;
            ps[k] = p_stats[k].local_sum;
            qm[k] = q_stats[k].local_max;
            qs[k] = q_stats[k].local_sum;
        }
        ref::combine_sharded_softmax_stats(pm, ps, p_glob);
        ref::combine_sharded_softmax_stats(qm, qs, q_glob);
        // forward.cpp:2549-2553 (p_d) and spec.cpp:174-179 (q_d).
        const float dl = cfg.p_logits[cfg.draft_tok];
        p_d = std::isfinite(dl)
                  ? std::exp(double(dl) * double(inv_t_p) - double(p_glob.max_v)) / p_glob.sum_v
                  : 0.0;
        q_d = std::exp(double(cfg.q_logits[cfg.draft_tok]) * double(inv_t_q) -
                       double(q_glob.max_v)) /
              q_glob.sum_v;
        // forward.cpp:2610-2617 logits_residual_sum on every rank.
        const float inv_z_p = float(1.0 / p_glob.sum_v);
        const float inv_z_q = float(1.0 / q_glob.sum_v);
        double total = 0.0;
        for (int k = 0; k < 3; ++k) {
            r_sums[k] = fp32::residual_sum(cfg.p_logits.data() + off[k],
                                           cfg.q_logits.data() + off[k], uint32_t(ext[k]), inv_t_p,
                                           p_glob.max_v, inv_z_p, inv_t_q, q_glob.max_v, inv_z_q,
                                           ex);
            total += double(r_sums[k]);
        }
        residual_gpu = (total > 0.0) && std::isfinite(total);
    }

    static Row unfiltered(Row r) {
        r.top_k = 0;
        r.top_p = 1.f;
        return r;
    }

    bool accepts(double u) const { return u * q_d < p_d; }

    // forward.cpp:2629-2643: owner selection then the device residual scan.
    uint32_t residual_token(double u_res, bool *terminal = nullptr) const {
        if (!residual_gpu) return fallback.residual_token(u_res);
        const double w[3] = {double(r_sums[0]), double(r_sums[1]), double(r_sums[2])};
        int owner = 0;
        float local_target = 0.f;
        ref::select_sharded_owner(w, r_sums, u_res, owner, local_target);
        const float inv_z_p = float(1.0 / p_glob.sum_v);
        const float inv_z_q = float(1.0 / q_glob.sum_v);
        return fp32::sample_residual(cfg.p_logits.data() + off[owner],
                                     cfg.q_logits.data() + off[owner], uint32_t(ext[owner]),
                                     off[owner], inv_t_p, p_glob.max_v, inv_z_p, inv_t_q,
                                     q_glob.max_v, inv_z_q, local_target, ex, terminal);
    }

    // forward.cpp:2540-2546 bonus row: owner selection then the device shard scan.
    uint32_t bonus_token(double u, bool *terminal = nullptr) const {
        int owner = 0;
        float local_target = 0.f;
        ref::select_sharded_owner(p_glob.w, p_glob.local_sum, u, owner, local_target);
        return fp32::sample_shard(cfg.p_logits.data() + off[owner], uint32_t(ext[owner]),
                                  off[owner], inv_t_p, p_glob.local_max[owner], local_target, ex,
                                  terminal);
    }

    uint32_t emit(double u1, double u2) const {
        if (!cfg.draft_row) return bonus_token(u1);
        if (accepts(u1)) return cfg.draft_tok;
        return residual_token(u2);
    }
};

// ------------------------------------------------------------------ exact laws
// Count of lattice points k in [0, hi) with pred(k) true, for a predicate that is
// monotone (true then false) in k. 53 probes on the real lattice.
template <class Pred> uint64_t count_prefix(uint64_t hi, Pred pred) {
    uint64_t a = 0, b = hi;   // invariant: all of [0,a) satisfies pred
    while (a < b) {
        const uint64_t m = a + (b - a) / 2;
        if (pred(m)) a = m + 1;
        else b = m;
    }
    return a;
}

// Exact law of a map k -> token, by following its runs. One bisection per DISTINCT
// token value, so the cost is (#distinct tokens) * log2(L) * cost(token_of). This is
// only correct if the map is monotone; monotone reports whether the runs observed
// were non-decreasing, and callers must treat a false as an invalid law.
template <class Map>
std::vector<uint64_t> law_by_runs(const Lattice &lat, uint32_t n_tokens, Map token_of,
                                  bool *monotone = nullptr) {
    const uint64_t L = lat.size();
    std::vector<uint64_t> counts(n_tokens, 0);
    bool mono = true;
    if (L == 0) {
        if (monotone) *monotone = mono;
        return counts;
    }
    uint64_t lo = 0;
    uint32_t cur = token_of(lo);
    while (lo < L) {
        uint64_t a = lo, b = L;   // token_of(a) == cur
        while (a + 1 < b) {
            const uint64_t m = a + (b - a) / 2;
            if (token_of(m) == cur) a = m;
            else b = m;
        }
        counts[cur] += b - lo;
        lo = b;
        if (lo < L) {
            const uint32_t nxt = token_of(lo);
            if (nxt < cur) mono = false;
            cur = nxt;
        }
    }
    if (monotone) *monotone = mono;
    return counts;
}

// Exact law of the CPU FP64 residual / bonus scan, one scalar bisection per token
// boundary: O(V log L) probes, each a single FP64 multiply and compare. This method
// does not assume the token map is monotone, so it is the cross-check for law_by_runs.
inline std::vector<uint64_t> cpu_scan_law(const Lattice &lat, const std::vector<double> &probs,
                                          const std::vector<double> &acc, double total) {
    const uint64_t L = lat.size();
    std::vector<uint64_t> counts(probs.size(), 0);
    uint64_t prev = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const double bound = acc[i];
        const uint64_t c = count_prefix(L, [&](uint64_t k) { return lat.u(k) * total < bound; });
        counts[i] = c - prev;
        prev = c;
    }
    counts[probs.size() - 1] += L - prev;   // terminal mass: u >= acc_final
    return counts;
}

inline uint64_t cpu_accept_count(const Lattice &lat, const CpuRow &row) {
    const double qd = row.q_d, pd = row.p_d;
    return count_prefix(lat.size(), [&](uint64_t k) { return lat.u(k) * qd < pd; });
}
inline uint64_t shard_accept_count(const Lattice &lat, const ShardRow &row) {
    const double qd = row.q_d, pd = row.p_d;
    return count_prefix(lat.size(), [&](uint64_t k) { return lat.u(k) * qd < pd; });
}

} // namespace a05
