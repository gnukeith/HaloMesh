// v02 exact repair path and the batched stage drivers.
#pragma once

inline double exact_prob(const Row &row, int r, int i) {
    if (row.fallback) return row.sh[size_t(r)].lo + i == row.best ? 1.0 : 0.0;
    assert(row.exact);
    return row.pr[size_t(r)][size_t(i)];
}

// Exact ordered total of the unnormalized weights. Rank 1 ships its exact
// carry-out (its carry-in is rank 0's subtotal, already broadcast in the sums
// round); rank 2 ships a translated-fold packet built from the grouped guess.
// One round, plus one scalar round when the packet does not apply.
void exact_norm(Sim &S, Row &row) {
    assert(!row.exact && !row.fallback);
    double B1 = row.M[0];
    for (double x : row.sh[1].w) B1 += x;
    double guess = row.M[0] + row.M[1];
    long cross = 0;
    Packet pk = summarize(row.sh[2].w, guess, cross);
    S.a.visits += row.sh[1].n + 2 * row.sh[2].n;
    array<vector<uint8_t>, 3> msg;
    for (int r = 0; r < RANKS; ++r) msg[size_t(r)].assign(32, 0);
    put_at(msg[0], 0, row.M[0]);
    put_at(msg[1], 0, B1);
    put_at(msg[2], 0, pk);
    S.round(1, 32, msg);
    double T = B1;
    if (!pk.apply(guess, T)) {
        ++S.a.packet_miss;
        double t = B1;
        for (double x : row.sh[2].w) t += x;
        S.a.visits += row.sh[2].n;
        for (int r = 0; r < RANKS; ++r) { msg[size_t(r)].assign(8, 0); put_at(msg[size_t(r)], 0, t); }
        S.round(1, 8, msg);
        T = t;
    }
    assert(T > 0 && std::isfinite(T));
    row.T = T;
    row.s = 1.0 / T;
    row.exact = true;
    for (int r = 0; r < RANKS; ++r) {
        Shard &sh = row.sh[size_t(r)];
        vector<double> &pr = row.pr[size_t(r)];
        vector<double> &Lp = row.Lp[size_t(r)];
        pr.resize(size_t(sh.n));
        Lp.clear();
        double acc = 0;
        for (int i = 0; i < sh.n; ++i) {
            pr[size_t(i)] = sh.w[size_t(i)] * row.s;
            acc += pr[size_t(i)];
            if ((i + 1) % BLOCK == 0 || i + 1 == sh.n) Lp.push_back(acc);
        }
        row.Mp[size_t(r)] = acc;
        row.lastp[size_t(r)] = -1;
        for (int i = sh.n - 1; i >= 0; --i)
            if (pr[size_t(i)] > 0) { row.lastp[size_t(r)] = sh.lo + i; break; }
        S.a.visits += sh.n;
    }
}

// Exact draw from the rescaled probabilities, then the token round. One packet
// round for the rescaled total, plus scalar rounds on a packet miss.
int exact_draw(Sim &S, Row &row, double u, double *wout) {
    assert(row.exact);
    double g1 = row.s * row.M[0];
    double g2 = g1 + row.s * row.M[1];
    long c1 = 0, c2 = 0;
    Packet p1 = summarize(row.pr[1], g1, c1), p2 = summarize(row.pr[2], g2, c2);
    S.a.visits += 2 * (row.sh[1].n + row.sh[2].n);
    array<vector<uint8_t>, 3> msg;
    for (int r = 0; r < RANKS; ++r) msg[size_t(r)].assign(32, 0);
    put_at(msg[0], 0, row.Mp[0]);
    put_at(msg[1], 0, p1);
    put_at(msg[2], 0, p2);
    S.round(1, 32, msg);
    double A1 = row.Mp[0];
    double B1 = A1;
    if (!p1.apply(g1, B1)) {
        ++S.a.packet_miss;
        double b = A1;
        for (double x : row.pr[1]) b += x;
        S.a.visits += row.sh[1].n;
        for (int r = 0; r < RANKS; ++r) { msg[size_t(r)].assign(8, 0); put_at(msg[size_t(r)], 0, b); }
        S.round(1, 8, msg);
        B1 = b;
    }
    double Tp = B1;
    if (!p2.apply(g2, Tp)) {
        ++S.a.packet_miss;
        double t = B1;
        for (double x : row.pr[2]) t += x;
        S.a.visits += row.sh[2].n;
        for (int r = 0; r < RANKS; ++r) { msg[size_t(r)].assign(8, 0); put_at(msg[size_t(r)], 0, t); }
        S.round(1, 8, msg);
        Tp = t;
    }
    double cut = u * Tp;
    array<int32_t, 3> tok{NONE, NONE, NONE};
    array<double, 3> wv{0, 0, 0};
    if (cut >= Tp) {
        ++S.a.terminal;
        for (int r = 0; r < RANKS; ++r) tok[size_t(r)] = row.lastp[size_t(r)];
    } else {
        int owner = cut < A1 ? 0 : (cut < B1 ? 1 : 2);
        double acc = owner == 0 ? 0.0 : (owner == 1 ? A1 : B1);
        const vector<double> &v = row.pr[size_t(owner)];
        for (int i = 0; i < int(v.size()); ++i) {
            acc += v[size_t(i)];
            if (cut SCAN_LT acc) {
                tok[size_t(owner)] = row.sh[size_t(owner)].lo + i;
                wv[size_t(owner)] = row.sh[size_t(owner)].w[size_t(i)];
                break;
            }
        }
        assert(tok[size_t(owner)] != NONE);
        S.a.visits += int(v.size());
    }
    int stride = wout ? 12 : 4;
    for (int r = 0; r < RANKS; ++r) msg[size_t(r)].assign(size_t(stride), 0);
    for (int r = 0; r < RANKS; ++r) {
        put_at(msg[size_t(r)], 0, tok[size_t(r)]);
        if (wout) put_at(msg[size_t(r)], 4, wv[size_t(r)]);
    }
    S.round(1, stride, msg);
    int best = -1;
    double wbest = 0;
    for (int r = 0; r < RANKS; ++r) {
        int32_t t = get_at<int32_t>(S.fab.post[size_t(r)], 0);
        if (t > best) { best = t; if (wout) wbest = get_at<double>(S.fab.post[size_t(r)], 4); }
    }
    if (wout) *wout = wbest;
    return best;
}

// Third round of a draft row: the certificate outcome plus the unnormalized
// weight at the drawn index, which the verification stage needs for Q[d].
void phase_draft_token(Sim &S, vector<Row *> &rows, vector<Rng> &rngs, vector<int> &tokens,
                       vector<double> &wqd, vector<vector<U>> &traces) {
    int nr = int(rows.size());
    array<vector<uint8_t>, 3> msg;
    for (int r = 0; r < RANKS; ++r) msg[size_t(r)].assign(size_t(nr) * 12, 0);
    vector<double> us(size_t(nr), 0);
    vector<int> hits(size_t(nr), 0);
    for (int j = 0; j < nr; ++j) {
        Row &row = *rows[size_t(j)];
        trace.clear();
        double u = rngs[size_t(j)].uniform01();   // the reference draws once, after its total
        traces[size_t(j)] = trace;
        us[size_t(j)] = u;
        for (int r = 0; r < RANKS; ++r) {
            int t = NONE;
            if (row.fallback) {
                if (row.sh[size_t(r)].lo <= row.best && row.best < row.sh[size_t(r)].lo + row.sh[size_t(r)].n)
                    t = row.best;
            } else {
                t = certify_scaled(row, r, u, S.a);
                if (t >= 0) ++hits[size_t(j)];
            }
            put_at(msg[size_t(r)], size_t(j) * 12, int32_t(t));
            double w = (t >= 0 && !row.fallback) ? row.sh[size_t(r)].w[size_t(t - row.sh[size_t(r)].lo)] : 0.0;
            put_at(msg[size_t(r)], size_t(j) * 12 + 4, w);
        }
        if (row.fallback) hits[size_t(j)] = 1;
    }
    S.round(nr, 12, msg);
    const array<vector<uint8_t>, 3> tokr = S.fab.post;   // repairs below overwrite post
    for (int j = 0; j < nr; ++j) {
        Row &row = *rows[size_t(j)];
        int best = -1, count = 0;
        double wbest = 0;
        for (int r = 0; r < RANKS; ++r) {
            int32_t t = get_at<int32_t>(tokr[size_t(r)], size_t(j) * 12);
            if (t >= 0) { ++count; best = t; wbest = get_at<double>(tokr[size_t(r)], size_t(j) * 12 + 4); }
        }
        if (count == 1) {
            tokens[size_t(j)] = best;
            wqd[size_t(j)] = wbest;
            ++S.a.cert_hit;
            continue;
        }
        // No certificate, or (impossible if the intervals are sound) more than one.
        ++S.a.cert_miss;
        ++S.a.repairs;
        if (!row.exact && !row.fallback) exact_norm(S, row);
        int t = row.fallback ? row.best : exact_draw(S, row, us[size_t(j)], &wbest);
        tokens[size_t(j)] = t;
        wqd[size_t(j)] = row.fallback ? 0.0 : wbest;
    }
}
