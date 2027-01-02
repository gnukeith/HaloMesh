#ifdef NDEBUG
#error assertions required
#endif
#include "core.hpp"
vector<U> trace;                 // RNG entry states, pushed by the extracted reference
#include "ref.hpp"                // dense reference extracted from reference-v8

// ------------------------------------------------------------------ geometry
int edge(int n, int r) { return r == 3 ? n : (n == V ? split32_offset(V, r) : r * n / 3); }

// ------------------------------------------------------------------ utilities
struct Params { float temperature; U seed; unsigned top_k = 0; float top_p = 1; unsigned eos_token_id = 0; };
struct Decision { int token = -1; bool accepted = false; bool error = false; };
inline bool operator==(const Decision &a, const Decision &b) {
    return a.token == b.token && a.accepted == b.accepted && a.error == b.error;
}
struct Shard {
    vector<float> lg;
    vector<double> w;      // unnormalized weights, filled after the max round
    vector<double> L;      // ordered prefix at block ends
    double M = 0;          // ordered subtotal from zero
    int lo = 0, n = 0;     // global offset and length
    int lastpos = -1;      // last global index with w > 0
    void index() {
        L.clear();
        L.reserve(size_t((n + BLOCK - 1) / BLOCK));
        double s = 0;
        for (int i = 0; i < n; ++i) {
            s += w[size_t(i)];
            if ((i + 1) % BLOCK == 0 || i + 1 == n) L.push_back(s);
        }
        M = s;
        lastpos = -1;
        for (int i = n - 1; i >= 0; --i)
            if (w[size_t(i)] > 0) { lastpos = lo + i; break; }
    }
};
struct Row {
    array<Shard, RANKS> sh;
    double inv = 1;          // 1/max(T,1e-5) as binary64
    double maxv = 0;         // reference maxv
    array<double, RANKS> lmax{};  // per-rank local maxima from the max round (NaN sentinel if bad)
    bool fallback = false;   // reference one-hot path (NaN, +inf or an all -inf row)
    bool frozen = false;     // logits[0] is NaN: the reference argmax scan cannot move
    int best = 0;            // the one-hot index when fallback
    array<double, RANKS> M{};      // grouped local subtotals
    double Tgrp = 0;               // grouped total
    Box sbox{0, 0};                // interval for s = RN(1/T)
    bool exact = false;
    double T = 0, s = 0;           // exact ordered total and reciprocal
    // exact rescaled state
    array<vector<double>, RANKS> pr;
    array<vector<double>, RANKS> Lp;
    array<double, RANKS> Mp{};
    array<int, RANKS> lastp{{-1, -1, -1}};
    int size() const { return sh[0].n + sh[1].n + sh[2].n; }
};

// Reference max scan semantics: strict '>' from index 0, so a NaN at index 0
// freezes the scan. NaN or +inf anywhere sends the row to the one-hot path.
struct MaxScan { double mx; int arg; bool bad; };
MaxScan scan_max(const vector<float> &a, double inv, Acct &acct) {
    int n = int(a.size());
    acct.visits += n;
    double m = double(a[0]) * inv;
    int arg = 0;
    bool bad = std::isnan(a[0]) || (std::isinf(a[0]) && a[0] > 0.f);
    for (int i = 1; i < n; ++i) {
        double v = double(a[size_t(i)]) * inv;
        if (v > m) { m = v; arg = i; }
        if (std::isnan(a[size_t(i)]) || (std::isinf(a[size_t(i)]) && a[size_t(i)] > 0.f)) bad = true;
    }
    return {m, arg, bad};
}

// ------------------------------------------------------------------- boxes
// Interval for the exact ordered prefix of the rescaled probabilities up to a
// global index, from the grouped carry-in and my own exact ordered prefix of w.
// Tprev: grouped subtotal of the previous shards, nprev: their term count,
// Li: my ordered prefix of w over m terms, N = nprev + m total terms.
Box prefix_box(double Tprev, long nprev, double Li, long m, Box sb) {
    double gp = gam(nprev + 8), gm = gam(m + 2), gN = gam(nprev + m + 2);
    double Wlo = Tprev * (1 - gp) + Li * (1 - gm);
    double Whi = Tprev * (1 + gp) + Li * (1 + gm);
    double Alo = sb.lo * Wlo * (1 - UNIT), Ahi = sb.hi * Whi * (1 + UNIT);
    return mk(dn(Alo * (1 - gN)), up(Ahi * (1 + gN)));
}
bool g_force_miss = false;   // force every certificate to miss, exercising the repair

Box total_box(double Tgrp, Box sb) {
    double gG = V02_TOTAL_EXACT ? 0.0 : gam(V + 8), gV = V02_TOTAL_EXACT ? 0.0 : gam(V + 2);
    return mk(dn(sb.lo * Tgrp * (1 - gG) * (1 - UNIT) * (1 - gV)),
              up(sb.hi * Tgrp * (1 + gG) * (1 + UNIT) * (1 + gV)));
}

#include "proto.hpp"
#include "proto2.hpp"
#include "proto3.hpp"
#include "tests.hpp"
#include "gap.hpp"
#include "main.hpp"
