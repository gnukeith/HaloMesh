// v02 protocol: certified statistics rounds, decision fused into the token round,
// exact packet repair on a certificate miss.
#pragma once

template <class T> void put_at(vector<uint8_t> &b, size_t off, const T &v) {
    assert(off + sizeof(T) <= b.size());
    memcpy(b.data() + off, &v, sizeof(T));
}
template <class T> T get_at(const vector<uint8_t> &b, size_t off) {
    assert(off + sizeof(T) <= b.size());
    T v;
    memcpy(&v, b.data() + off, sizeof(T));
    return v;
}
constexpr int32_t NONE = -1;

struct Sim {
    Acct a;
    Fabric fab{a};
    // one collective; each row owns a fixed-size slot in every rank's field
    void round(int nrows, int stride, array<vector<uint8_t>, 3> &msg) {
        for (int r = 0; r < RANKS; ++r) msg[r].resize(size_t(nrows) * size_t(stride));
        fab.round(msg);
    }
};

// ------------------------------------------------------------- max and sums
void phase_max(Sim &S, vector<Row *> &rows) {
    int nr = int(rows.size());
    array<vector<uint8_t>, 3> msg;
    for (int r = 0; r < RANKS; ++r) msg[r].assign(size_t(nr) * 8, 0);
    for (int j = 0; j < nr; ++j)
        for (int r = 0; r < RANKS; ++r) {
            MaxScan ms = scan_max((*rows[size_t(j)]).sh[size_t(r)].lg, (*rows[size_t(j)]).inv, S.a);
            double v = ms.bad ? numeric_limits<double>::quiet_NaN() : ms.mx;
            put_at(msg[size_t(r)], size_t(j) * 8, v);
        }
    S.round(nr, 8, msg);
    for (int j = 0; j < nr; ++j) {
        Row &row = (*rows[size_t(j)]);
        double mx = 0;
        bool bad = false, inf = false;
        for (int r = 0; r < RANKS; ++r) {
            double v = get_at<double>(S.fab.post[size_t(r)], size_t(j) * 8);
            row.lmax[size_t(r)] = v;
            if (std::isnan(v)) bad = true;
            else if (r == 0) mx = v;
            else if (v > mx) mx = v;
            if (std::isinf(v) && v > 0) inf = true;
        }
        row.fallback = bad || inf || mx == -numeric_limits<double>::infinity();
        row.maxv = bad ? numeric_limits<double>::quiet_NaN() : mx;
        if (row.fallback) { ++S.a.fallback_rows; continue; }
        for (int r = 0; r < RANKS; ++r) {
            Shard &sh = row.sh[size_t(r)];
            sh.w.resize(size_t(sh.n));
            for (int i = 0; i < sh.n; ++i)
                sh.w[size_t(i)] = std::exp(double(sh.lg[size_t(i)]) * row.inv - row.maxv);
            sh.index();
            S.a.exps += sh.n;
            S.a.visits += sh.n;
        }
        ++S.a.rows;
    }
}

// Second round. Normal rows ship the local ordered subtotal; when a draft index
// is supplied the owner of that index also ships its unnormalized weight, which
// lets every rank evaluate the acceptance interval without another message.
// Fallback rows ship their reference argmax instead.
void phase_sums(Sim &S, vector<Row *> &rows, const vector<int> &d, vector<double> *wpd) {
    int nr = int(rows.size());
    bool wide = false;
    for (int j = 0; j < nr && j < int(d.size()); ++j) wide |= d[size_t(j)] >= 0;
    int stride = wide ? 16 : 8;
    array<vector<uint8_t>, 3> msg;
    for (int r = 0; r < RANKS; ++r) msg[r].assign(size_t(nr) * size_t(stride), 0);
    bool need_true_max = false;
    for (int j = 0; j < nr; ++j) {
        Row &row = (*rows[size_t(j)]);
        for (int r = 0; r < RANKS; ++r) {
            size_t off = size_t(j) * size_t(stride);
            if (row.fallback) {
                MaxScan ms = scan_max(row.sh[size_t(r)].lg, row.inv, S.a);
                int32_t arg = ms.arg;
                if (r == 0 && std::isnan(double(row.sh[0].lg[0]) * row.inv)) arg = INT32_MAX;
                put_at(msg[size_t(r)], off, arg);
                // A bad shard sent the NaN sentinel in the max round, so its true
                // local maximum has to be shipped again for the argmax combination.
                if (std::isnan(row.lmax[size_t(r)])) need_true_max = true;
            } else {
                put_at(msg[size_t(r)], off, row.sh[size_t(r)].M);
                if (wide) {
                    int dj = d[size_t(j)];
                    double w = 0;
                    if (dj >= row.sh[size_t(r)].lo && dj < row.sh[size_t(r)].lo + row.sh[size_t(r)].n)
                        w = row.sh[size_t(r)].w[size_t(dj - row.sh[size_t(r)].lo)];
                    put_at(msg[size_t(r)], off + 8, w);
                }
            }
        }
    }
    S.round(nr, stride, msg);
    const array<vector<uint8_t>, 3> sums = S.fab.post;   // the extra round below overwrites post
    if (need_true_max) {
        // A shard that carried a NaN logit sent the NaN sentinel in the max round;
        // its true local maximum is needed for the reference argmax combination.
        for (int r = 0; r < RANKS; ++r) msg[r].assign(size_t(nr) * 8, 0);
        for (int j = 0; j < nr; ++j)
            for (int r = 0; r < RANKS; ++r) {
                Row &row = (*rows[size_t(j)]);
                if (!row.fallback) continue;
                MaxScan ms = scan_max(row.sh[size_t(r)].lg, row.inv, S.a);
                put_at(msg[size_t(r)], size_t(j) * 8, ms.mx);
            }
        S.round(nr, 8, msg);
        for (int j = 0; j < nr; ++j) {
            Row &row = (*rows[size_t(j)]);
            if (!row.fallback) continue;
            for (int r = 0; r < RANKS; ++r)
                row.lmax[size_t(r)] = get_at<double>(S.fab.post[size_t(r)], size_t(j) * 8);
        }
    }
    for (int j = 0; j < nr; ++j) {
        Row &row = (*rows[size_t(j)]);
        size_t off = size_t(j) * size_t(stride);
        if (row.fallback) {
            array<double, RANKS> L{};
            array<int, RANKS> B{};
            for (int r = 0; r < RANKS; ++r) {
                B[size_t(r)] = get_at<int32_t>(sums[size_t(r)], off);
                L[size_t(r)] = row.lmax[size_t(r)];
            }
            if (B[0] == INT32_MAX) { row.best = 0; row.frozen = true; continue; }
            double key = L[0];
            int best = row.sh[0].lo + B[0];
            for (int r = 1; r < RANKS; ++r)
                if (L[size_t(r)] > key) { key = L[size_t(r)]; best = row.sh[size_t(r)].lo + B[size_t(r)]; }
            row.best = best;
            continue;
        }
        for (int r = 0; r < RANKS; ++r) row.M[size_t(r)] = get_at<double>(sums[size_t(r)], off);
        row.Tgrp = (row.M[0] + row.M[1]) + row.M[2];
        if (!(row.Tgrp > 0 && std::isfinite(row.Tgrp))) {
            // Diagnostic for the failed precondition: which row, and what state.
            cout << "TGRP PRECONDITION FAILED maxv=" << row.maxv << " inv=" << row.inv
                 << " Tgrp=" << row.Tgrp << " fallback=" << row.fallback << endl;
            for (int r = 0; r < RANKS; ++r) {
                const Shard &sh = row.sh[size_t(r)];
                cout << "  rank " << r << " lo=" << sh.lo << " n=" << sh.n << " M=" << row.M[size_t(r)];
                for (int i = 0; i < min(sh.n, 3); ++i)
                    cout << " lg[" << i << "]=" << double(sh.lg[size_t(i)]) * row.inv;
                cout << endl;
            }
            cout << flush;
        }
        assert(row.Tgrp > 0 && std::isfinite(row.Tgrp));
        double g = V02_TOTAL_EXACT ? 0.0 : 3 * gam(V + 8);
        row.sbox = mk(dn(1.0 / up(row.Tgrp * (1 + g))), up(1.0 / dn(row.Tgrp * (1 - g))));
        if (wide && wpd) {
            int dj = d[size_t(j)];
            int owner = dj < row.sh[1].lo ? 0 : (dj < row.sh[2].lo ? 1 : 2);
            (*wpd)[size_t(j)] = get_at<double>(sums[size_t(owner)], off + 8);
        }
    }
}

// ------------------------------------------------------- certificate, scaled
// Certified token for a draw from RN(w*s) with s only known inside an interval.
int certify_scaled(const Row &row, int r, double u, Acct &acct) {
    const Shard &sh = row.sh[size_t(r)];
    if (sh.n == 0 || g_force_miss) return -1;
    double Tprev = 0;
    if (r == 1) Tprev = row.M[0];
    else if (r == 2) Tprev = V02_BAD_CARRY ? row.M[0] : row.M[0] + row.M[1];
    long nprev = sh.lo;
    Box tot = total_box(row.Tgrp, row.sbox);
    double clo = u * tot.lo, chi = u * tot.hi;
    int nb = int(sh.L.size());
    int k = -1;
    for (int b = 0; b < nb; ++b) {
        long m = (b + 1 == nb) ? sh.n : (long)(b + 1) * BLOCK;
        Box pb = prefix_box(Tprev, nprev, sh.L[size_t(b)], m, row.sbox);
        if (chi CERT_LT pb.lo) { k = b; break; }
    }
    if (k < 0) return -1;
    int start = k * BLOCK, stop = min(start + BLOCK, sh.n);
    double acc = k > 0 ? sh.L[size_t(k - 1)] : 0.0;
    double prev = acc;
    long prevm = start;
    for (int i = start; i < stop; ++i) {
        prev = acc;
        prevm = i;
        acc += sh.w[size_t(i)];
        Box pi = prefix_box(Tprev, nprev, acc, i + 1, row.sbox);
        acct.visits += 1;
        if (chi CERT_LT pi.lo) {
            Box pp = prefix_box(Tprev, nprev, prev, prevm, row.sbox);
            return pp.hi <= clo ? sh.lo + i : -1;
        }
    }
    return -1;
}

// ------------------------------------------------ certificate, boxed terms
// Generic certificate for a draw from per-term intervals (the residual vector).
struct TermBox {
    const Row *P = nullptr, *Q = nullptr;
    Box scaled(int r, int i) const {
        Box bp{0, 0}, bq{0, 0};
        auto one = [&](const Row &row, Box &out) {
            if (row.fallback) { double e = (row.sh[size_t(r)].lo + i == row.best) ? 1.0 : 0.0; out = {e, e}; }
            else if (row.exact) { double e = row.pr[size_t(r)][size_t(i)]; out = {e, e}; }
            else {
                double w = row.sh[size_t(r)].w[size_t(i)];
                out = {dn(w * row.sbox.lo), up(w * row.sbox.hi)};
            }
        };
        one(*P, bp);
        one(*Q, bq);
        double lo = bp.lo > bq.hi ? dn(bp.lo - bq.hi) : 0.0;
        double hi = bp.hi > bq.lo ? up(bp.hi - bq.lo) : 0.0;
        return mk(lo, hi);
    }
};
struct TermIndex {
    vector<double> Llo, Lhi;
    double Mlo = 0, Mhi = 0;
};
TermIndex index_terms(const TermBox &tb, int r, Acct &acct) {
    const Shard &sh = tb.P->sh[size_t(r)];
    TermIndex ix;
    double lo = 0, hi = 0;
    for (int i = 0; i < sh.n; ++i) {
        Box b = tb.scaled(r, i);
        lo += b.lo;
        hi += b.hi;
        if ((i + 1) % BLOCK == 0 || i + 1 == sh.n) { ix.Llo.push_back(lo); ix.Lhi.push_back(hi); }
    }
    ix.Mlo = lo;
    ix.Mhi = hi;
    acct.visits += 2 * sh.n;
    return ix;
}
int certify_terms(const TermBox &tb, const array<TermIndex, RANKS> &ix, int r, double u, Acct &acct) {
    const Shard &sh = tb.P->sh[size_t(r)];
    if (sh.n == 0 || g_force_miss) return -1;
    double Tlo = ix[0].Mlo, Thi = ix[0].Mhi;
    for (int k = 1; k < RANKS; ++k) { Tlo += ix[size_t(k)].Mlo; Thi += ix[size_t(k)].Mhi; }
    double gV = gam(V + 8);
    double zlo = dn(Tlo * (1 - gV) * (1 - gV)), zhi = up(Thi * (1 + gV) * (1 + gV));
    double clo = u * zlo, chi = u * zhi;
    double carry_lo = 0, carry_hi = 0;
    for (int k = 0; k < r; ++k) { carry_lo += ix[size_t(k)].Mlo; carry_hi += ix[size_t(k)].Mhi; }
    auto pbox = [&](double llo, double lhi, long m) {
        double gN = gam(sh.lo + m + 8);
        return mk(dn((carry_lo + llo) * (1 - gN)), up((carry_hi + lhi) * (1 + gN)));
    };
    int nb = int(ix[size_t(r)].Llo.size());
    int k = -1;
    for (int b = 0; b < nb; ++b) {
        long m = (b + 1 == nb) ? sh.n : (long)(b + 1) * BLOCK;
        Box pb = pbox(ix[size_t(r)].Llo[size_t(b)], ix[size_t(r)].Lhi[size_t(b)], m);
        if (chi CERT_LT pb.lo) { k = b; break; }
    }
    if (k < 0) return -1;
    int start = k * BLOCK, stop = min(start + BLOCK, sh.n);
    double lo = k > 0 ? ix[size_t(r)].Llo[size_t(k - 1)] : 0.0;
    double hi = k > 0 ? ix[size_t(r)].Lhi[size_t(k - 1)] : 0.0;
    double plo = lo, phi = hi;
    long pm = start;
    for (int i = start; i < stop; ++i) {
        plo = lo; phi = hi; pm = i;
        Box b = tb.scaled(r, i);
        lo += b.lo;
        hi += b.hi;
        acct.visits += 1;
        Box pi = pbox(lo, hi, i + 1);
        if (chi CERT_LT pi.lo) {
            Box pp = pbox(plo, phi, pm);
            return pp.hi <= clo ? sh.lo + i : -1;
        }
    }
    return -1;
}
