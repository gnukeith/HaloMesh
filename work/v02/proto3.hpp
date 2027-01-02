// v02 residual carry (repair only) and the verification stage.
#pragma once

struct Residual {
    array<vector<double>, 3> R;
    double A1 = 0, B1 = 0, Tp = 0;
};
// Exact residual vector and its ordered total on the plain carry: three scalar
// rounds. Only reached when the residual certificate misses or the total is
// ambiguous, and it needs both rows exact.
Residual residual_carry(Sim &S, const Row &P, const Row &Q) {
    Residual res;
    for (int r = 0; r < RANKS; ++r) {
        int n = P.sh[size_t(r)].n;
        res.R[size_t(r)].resize(size_t(n));
        for (int i = 0; i < n; ++i) {
            double p = exact_prob(P, r, i), q = exact_prob(Q, r, i);
            res.R[size_t(r)][size_t(i)] = p > q ? p - q : 0.0;
        }
        S.a.visits += n;
    }
    array<vector<uint8_t>, 3> msg;
    double A1 = 0;
    for (double x : res.R[0]) A1 += x;
    for (int r = 0; r < RANKS; ++r) { msg[size_t(r)].assign(8, 0); put_at(msg[size_t(r)], 0, A1); }
    S.round(1, 8, msg);
    double B1 = A1;
    for (double x : res.R[1]) B1 += x;
    for (int r = 0; r < RANKS; ++r) { msg[size_t(r)].assign(8, 0); put_at(msg[size_t(r)], 0, B1); }
    S.round(1, 8, msg);
    double Tp = B1;
    for (double x : res.R[2]) Tp += x;
    for (int r = 0; r < RANKS; ++r) { msg[size_t(r)].assign(8, 0); put_at(msg[size_t(r)], 0, Tp); }
    S.round(1, 8, msg);
    res.A1 = A1;
    res.B1 = B1;
    res.Tp = Tp;
    return res;
}
int residual_pick(Sim &S, const Row &P, const Residual &res, double u) {
    double cut = u * res.Tp;
    array<int32_t, 3> tok{NONE, NONE, NONE};
    if (cut >= res.Tp) {
        ++S.a.terminal;
        for (int r = 0; r < RANKS; ++r) {
            int lp = -1;
            for (int i = int(res.R[size_t(r)].size()) - 1; i >= 0; --i)
                if (res.R[size_t(r)][size_t(i)] > 0) { lp = P.sh[size_t(r)].lo + i; break; }
            tok[size_t(r)] = lp;
        }
    } else {
        int owner = cut < res.A1 ? 0 : (cut < res.B1 ? 1 : 2);
        double acc = owner == 0 ? 0.0 : (owner == 1 ? res.A1 : res.B1);
        for (int i = 0; i < int(res.R[size_t(owner)].size()); ++i) {
            acc += res.R[size_t(owner)][size_t(i)];
            if (cut SCAN_LT acc) { tok[size_t(owner)] = P.sh[size_t(owner)].lo + i; break; }
        }
        assert(tok[size_t(owner)] != NONE);
    }
    array<vector<uint8_t>, 3> msg;
    for (int r = 0; r < RANKS; ++r) { msg[size_t(r)].assign(4, 0); put_at(msg[size_t(r)], 0, tok[size_t(r)]); }
    S.round(1, 4, msg);
    int best = -1;
    for (int r = 0; r < RANKS; ++r) best = max(best, get_at<int32_t>(S.fab.post[size_t(r)], 0));
    return best;
}

// --------------------------------------------------------------- rng seeding
inline Rng draft_rng(const Params &dp, U step_id, U seq_id, U emitted, unsigned depth) {
    uint32_t e = uint32_t(emitted) * 131u + 1000u + uint32_t(depth);
    return Rng(draft::mix64(dp.seed ^ (step_id * phi) ^ (seq_id << 32) ^ U(e)));
}
inline Rng verify_rng(const Params &sp, U step_id, U seq_id, U emitted, unsigned r) {
    uint32_t e = uint32_t(emitted) + uint32_t(r);
    return Rng(mix64(sp.seed ^ (step_id * phi) ^ (seq_id << 32) ^ U(e) ^ domain));
}

inline Box prob_box(const Row &row, int d, double w) {
    if (row.fallback) { double e = d == row.best ? 1.0 : 0.0; return {e, e}; }
    if (row.exact) { double e = w * row.s; return {e, e}; }
    return mk(dn(w * row.sbox.lo), up(w * row.sbox.hi));
}

struct Stream {
    Params dp, sp;
    vector<Row> q, p;          // K draft rows, K+1 target rows
    vector<int> drafts;
    vector<double> wqd;
    vector<vector<U>> dtr;
    vector<Decision> rows;     // visible rows only
    vector<vector<U>> tr;      // per visible row RNG entry states
    int status = 0;
    bool stopped = false;
    int mode = 0;              // 0 finished, 1 bonus, 2 rejection pending
    int rej = -1;
    Rng rng{0};
    vector<U> tr1;
    double bonus_u = 0;
    vector<U> bonus_tr;
    U step_id = 2, seq_id = 1, emitted0 = 1;
};

void repair_norm(Sim &S, Row &P, Row &Q) {
    ++S.a.cert_miss;
    ++S.a.repairs;
    if (!P.fallback && !P.exact) exact_norm(S, P);
    if (!Q.fallback && !Q.exact) exact_norm(S, Q);
}

// Verification stage: max, sums (with the unnormalized weight at each draft
// index), then either the bonus token or the residual's boxed subtotals and the
// residual token. Acceptance is a certified interval test, so no fold is needed
// for a decision.
void verify_stage(Sim &S, vector<Stream> &st) {
    int K = int(st[0].q.size()), ns = int(st.size());
    vector<Row *> rows;
    vector<int> d;
    for (auto &s : st)
        for (int j = 0; j <= K; ++j) {
            rows.push_back(&s.p[size_t(j)]);
            d.push_back(j < K ? s.drafts[size_t(j)] : -1);
        }
    vector<double> wpd(rows.size(), 0.0);
    phase_max(S, rows);
    phase_sums(S, rows, d, &wpd);
    for (int si = 0; si < ns; ++si) {
        Stream &s = st[size_t(si)];
        for (int j = 0; j < K; ++j) {
            Row &P = s.p[size_t(j)], &Q = s.q[size_t(j)];
            int dd = s.drafts[size_t(j)];
            double wp = wpd[size_t(si * (K + 1) + j)];
            Box pd = prob_box(P, dd, wp), qd = prob_box(Q, dd, s.wqd[size_t(j)]);
            int valid = (qd.lo > 0 && qd.hi <= 1) ? 1 : ((qd.hi <= 0 || qd.lo > 1) ? 0 : -1);
            if (valid >= 0) ++S.a.dec_hit;
            if (valid < 0) {
                ++S.a.dec_miss;
                repair_norm(S, P, Q);
                pd = prob_box(P, dd, wp);
                qd = prob_box(Q, dd, s.wqd[size_t(j)]);
                valid = (qd.lo > 0 && qd.hi <= 1) ? 1 : 0;
            }
            if (valid == 0) {
                s.rows.push_back({-1, false, true});
                s.tr.push_back({});
                s.status = HM_ENGINE_E_PROTOCOL;
                s.stopped = true;
                break;
            }
            Rng rng = verify_rng(s.sp, s.step_id, s.seq_id, s.emitted0, unsigned(j));
            trace.clear();
            double u1 = rng.uniform01();
            ++S.a.draws;
            vector<U> t1 = trace;
            int dec = (u1 * qd.hi < pd.lo) ? 1 : ((u1 * qd.lo >= pd.hi) ? 0 : -1);
            if (dec >= 0) ++S.a.dec_hit;
            if (dec < 0) {
                ++S.a.dec_miss;
                repair_norm(S, P, Q);
                pd = prob_box(P, dd, wp);
                qd = prob_box(Q, dd, s.wqd[size_t(j)]);
                dec = (u1 * qd.lo < pd.lo) ? 1 : 0;
            }
            if (dec == 1) {
                s.rows.push_back({dd, true, false});
                s.tr.push_back(t1);
                if (s.sp.eos_token_id && dd == int(s.sp.eos_token_id)) { s.stopped = true; break; }
                continue;
            }
            s.mode = 2;
            s.rej = j;
            s.rng = rng;
            s.tr1 = t1;
            break;
        }
        if (s.mode == 0 && !s.stopped) s.mode = 1;
    }
    // Third round: per stream, the bonus certificate outcome or the residual's
    // boxed subtotal. Sixteen bytes per stream.
    array<vector<uint8_t>, 3> msg;
    for (int r = 0; r < RANKS; ++r) msg[size_t(r)].assign(size_t(ns) * 16, 0);
    vector<array<TermIndex, RANKS>> ix;
    vector<TermBox> tb;
    ix.resize(size_t(ns));
    tb.resize(size_t(ns));
    for (int si = 0; si < ns; ++si) {
        Stream &s = st[size_t(si)];
        size_t off = size_t(si) * 16;
        if (s.mode == 2) {
            tb[size_t(si)] = TermBox{&s.p[size_t(s.rej)], &s.q[size_t(s.rej)]};
            for (int r = 0; r < RANKS; ++r) ix[size_t(si)][size_t(r)] = index_terms(tb[size_t(si)], r, S.a);
            for (int r = 0; r < RANKS; ++r) {
                put_at(msg[size_t(r)], off, ix[size_t(si)][size_t(r)].Mlo);
                put_at(msg[size_t(r)], off + 8, ix[size_t(si)][size_t(r)].Mhi);
            }
        } else if (s.mode == 1) {
            Row &B = s.p[size_t(K)];
            Rng rng = verify_rng(s.sp, s.step_id, s.seq_id, s.emitted0, unsigned(K));
            trace.clear();
            double u = rng.uniform01();
            ++S.a.draws;
            s.bonus_u = u;
            s.bonus_tr = trace;
            int t = NONE, cnt = 0;
            for (int r = 0; r < RANKS; ++r) {
                int x = B.fallback
                            ? ((B.sh[size_t(r)].lo <= B.best && B.best < B.sh[size_t(r)].lo + B.sh[size_t(r)].n)
                                   ? B.best : NONE)
                            : certify_scaled(B, r, u, S.a);
                if (x >= 0) { t = x; ++cnt; }
            }
            put_at(msg[0], off, int32_t(t));
            put_at(msg[0], off + 4, int32_t(cnt));
        }
    }
    S.round(ns, 16, msg);
    const array<vector<uint8_t>, 3> third = S.fab.post;   // repairs below overwrite post
    vector<int> need;
    vector<int> owner(size_t(ns), -1), ptok(size_t(ns), -1);
    vector<vector<U>> t2;
    t2.resize(size_t(ns));
    for (int si = 0; si < ns; ++si) {
        Stream &s = st[size_t(si)];
        size_t off = size_t(si) * 16;
        if (s.mode == 1) {
            int32_t t = get_at<int32_t>(third[0], off);
            int32_t c = get_at<int32_t>(third[0], off + 4);
            Row &B = s.p[size_t(K)];
            if (c == 1) { s.rows.push_back({t, false, false}); ++S.a.cert_hit; }
            else {
                ++S.a.cert_miss;
                ++S.a.repairs;
                if (!B.fallback && !B.exact) exact_norm(S, B);
                int tt = B.fallback ? B.best : exact_draw(S, B, s.bonus_u, nullptr);
                s.rows.push_back({tt, false, false});
            }
            s.tr.push_back(s.bonus_tr);
            continue;
        }
        if (s.mode != 2) continue;
        Row &P = s.p[size_t(s.rej)], &Q = s.q[size_t(s.rej)];
        array<TermIndex, RANKS> rx = ix[size_t(si)];
        double Tlo = 0, Thi = 0;
        for (int r = 0; r < RANKS; ++r) {
            rx[size_t(r)].Mlo = get_at<double>(third[size_t(r)], off);
            rx[size_t(r)].Mhi = get_at<double>(third[size_t(r)], off + 8);
            Tlo += rx[size_t(r)].Mlo;
            Thi += rx[size_t(r)].Mhi;
        }
        double gV = gam(V + 8);
        double zlo = dn(Tlo * (1 - gV) * (1 - gV)), zhi = up(Thi * (1 + gV) * (1 + gV));
        int zv = (zlo > 0 && std::isfinite(zhi)) ? 1 : (zhi <= 0 ? 0 : -1);
        if (zv == 0) {
            s.rows.push_back({-1, false, true});
            s.tr.push_back(s.tr1);
            s.status = HM_ENGINE_E_PROTOCOL;
            s.stopped = true;
            continue;
        }
        if (zv < 0) {
            repair_norm(S, P, Q);
            Residual res = residual_carry(S, P, Q);
            if (!(res.Tp > 0 && std::isfinite(res.Tp))) {
                s.rows.push_back({-1, false, true});
                s.tr.push_back(s.tr1);
                s.status = HM_ENGINE_E_PROTOCOL;
                s.stopped = true;
                continue;
            }
            trace.clear();
            double u2 = s.rng.uniform01();
            ++S.a.draws;
            vector<U> tt = trace;
            int tok = residual_pick(S, P, res, u2);
            s.rows.push_back({tok, false, false});
            s.tr.push_back(s.tr1);
            s.tr.back().insert(s.tr.back().end(), tt.begin(), tt.end());
            continue;
        }
        trace.clear();
        double u2 = s.rng.uniform01();
        ++S.a.draws;
        t2[size_t(si)] = trace;
        int t = NONE, cnt = 0, ow = -1;
        for (int r = 0; r < RANKS; ++r) {
            int x = certify_terms(tb[size_t(si)], rx, r, u2, S.a);
            if (x >= 0) { t = x; ++cnt; ow = r; }
        }
        if (cnt == 1) { need.push_back(si); owner[size_t(si)] = ow; ptok[size_t(si)] = t; }
        else {
            ++S.a.cert_miss;
            ++S.a.repairs;
            repair_norm(S, P, Q);
            Residual res = residual_carry(S, P, Q);
            int tok = residual_pick(S, P, res, u2);
            s.rows.push_back({tok, false, false});
            s.tr.push_back(s.tr1);
            s.tr.back().insert(s.tr.back().end(), t2[size_t(si)].begin(), t2[size_t(si)].end());
        }
    }
    if (!need.empty()) {
        for (int r = 0; r < RANKS; ++r) msg[size_t(r)].assign(size_t(ns) * 4, 0);
        for (int si : need) {
            for (int r = 0; r < RANKS; ++r)
                put_at(msg[size_t(r)], size_t(si) * 4,
                       int32_t(r == owner[size_t(si)] ? ptok[size_t(si)] : NONE));
        }
        S.round(ns, 4, msg);
        for (int si : need) {
            Stream &s = st[size_t(si)];
            int best = -1;
            for (int r = 0; r < RANKS; ++r)
                best = max(best, get_at<int32_t>(S.fab.post[size_t(r)], size_t(si) * 4));
            assert(best >= 0);
            s.rows.push_back({best, false, false});
            s.tr.push_back(s.tr1);
            s.tr.back().insert(s.tr.back().end(), t2[size_t(si)].begin(), t2[size_t(si)].end());
            ++S.a.cert_hit;
        }
    }
}
