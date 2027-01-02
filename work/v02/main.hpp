// v02 test suite and entry point.
#pragma once


void controls() {
    double h = 0x1p-53;
    assert(1. + h + h != 1. + (h + h));
    double one = 1., odd = nextafter(one, 2.);
    U code = pack(base_of(one), one + h, odd + h);
    assert(advance_run(base_of(one), code, odd) && odd == 1. + 4 * h);
    double near2 = nextafter(2., 0.), two = 2.;
    assert(!advance_run(base_of(one), code, near2));
    assert(!advance_run(base_of(one), code, two));
    mt19937_64 gen(88);
    long hit = 0, miss = 0;
    for (int i = 0; i < 20000; ++i) {
        U b = (gen() % 1040) << 52;
        U f = (i % 2 == 0) ? (MASK - (gen() % 128)) : (gen() & MASK);
        double x = fpd(b + f);
        double guess = fpd(b + ((f + (gen() % 64)) & MASK));
        double step = fpd(b + 1) - fpd(b);
        vector<double> w(size_t(1 + gen() % 49));
        for (double &t : w) t = step * double(gen() % 11) * .5;
        long cross = 0;
        Packet pk = summarize(w, guess, cross);
        double y = x;
        if (pk.apply(guess, y)) ++hit;
        else { ++miss; double z = x; for (double v : w) z += v; y = z; }
        assert(y == accumulate(w.begin(), w.end(), x));
    }
    cout << "packet controls hit=" << hit << " miss=" << miss << " PASS\n";
}

// Adversarial rows: A92 loss-of-tail, D109 boundary, the A88 full-replay law,
// the subnormal terminal case, and the reference's nonfinite one-hot fallback.
void adversarial() {
    vector<float> flat(V, 0.f);
    // A92 loss of tail: all mass in shard 0, two ~2^-54 tails, cutoffs near the top.
    vector<float> tail(V, -80.f);
    tail[0] = 0.f;
    tail[size_t(edge(V, 1)) + 1] = -37.4f;
    tail[size_t(edge(V, 2)) + 1] = -37.4f;
    // D109 boundary shape: two equal masses on different shards. The grid-exact
    // case is the exact-boundary witness in gap_controls(), which puts the drawn
    // target exactly on a prefix.
    vector<float> two(V, -1000.f);
    two[3] = 0.f;
    two[size_t(edge(V, 2)) + 5] = 0.f;
    // A88 full replay: the middle shard's grouped mass crosses 2 while each term is absorbed.
    vector<float> replay(V, 0.f);
    replay[0] = nextafterf(2.f, 0.f);
    for (int i = edge(V, 1); i < edge(V, 2); ++i) replay[size_t(i)] = 0.f;
    // subnormal terminal: a single minimum subnormal mass
    vector<float> tiny(V, -1000.f);
    tiny[0] = 0.f;
    tiny[1] = -745.f;
    vector<float> onehot(V, -1000.f);
    onehot[0] = 0.f;
    vector<float> nanrow(V, -1000.f);
    nanrow[0] = 0.f;
    nanrow[size_t(edge(V, 1)) + 3] = numeric_limits<float>::quiet_NaN();
    vector<float> infrow(V, -1000.f);
    infrow[0] = 0.f;
    infrow[size_t(edge(V, 2))] = numeric_limits<float>::infinity();
    vector<float> neginf(V, -numeric_limits<float>::infinity());
    vector<float> frozen(V, -1000.f);
    frozen[0] = numeric_limits<float>::quiet_NaN();
    frozen[size_t(edge(V, 1))] = 0.f;
    vector<float> under(V, -1000.f);
    under[0] = 0.f;
    under[43210] = -120.f;
    vector<vector<float>> qs{tail, two, replay, tiny, onehot, nanrow, infrow, neginf, frozen, under, flat};
    vector<vector<float>> ps{tail, two, replay, tiny, onehot, nanrow, infrow, neginf, frozen, under, flat,
                             tail, two, replay};
    // A92's own witness seeds are included so those draws are exercised here too.
    for (U seed : {0ULL, 1ULL, 7ULL, 88ULL, 1229ULL, 4000000007ULL,
                   80454285ULL ^ 1000u ^ 1131u, 55757586ULL, 40101590ULL}) {
        Sim S;
        vector<Stream> st;
        for (int i = 0; i < 4; ++i)
            st.push_back(make_stream({qs[size_t(i)]}, {ps[size_t(i)], ps[size_t(i + 1)]},
                                     {1.f, seed + U(i)}, {1.f, seed + U(i)}));
        check_batch(S, st, "adversarial");
    }
    // The same rows with certificates enabled, so the forced-miss depth below has
    // a measured counterpart on identical rows.
    for (U seed : {0ULL, 88ULL, 1229ULL}) {
        Sim S;
        vector<Stream> st;
        for (int i = 0; i < 4; ++i)
            st.push_back(make_stream({qs[size_t(i)]}, {ps[size_t(i)], ps[size_t(i + 1)]},
                                     {1.f, seed + U(i)}, {1.f, seed + U(i)}));
        check_batch(S, st, "certified");
        if (seed == 0) S.a.print("certified S4 K1");
    }
    // Where the natural misses above come from: the same seed-0 rows, one family
    // per batch, so a certificate miss is attributable to a row shape.
    const char *family[] = {"a92-tail", "d109-boundary", "a88-replay", "subnormal"};
    for (int i = 0; i < 4; ++i) {
        Sim S;
        vector<Stream> st;
        st.push_back(make_stream({qs[size_t(i)]}, {ps[size_t(i)], ps[size_t(i + 1)]},
                                 {1.f, U(i)}, {1.f, U(i)}));
        check_batch(S, st, "certified-row");
        char label[64];
        snprintf(label, sizeof label, "certified row%d %s S1 K1", i, family[i]);
        S.a.print(label);
    }
    // The same rows with every certificate forced to miss: the packet repair must
    // reproduce the reference exactly, including the terminal and fallback rows.
    g_force_miss = true;
    for (U seed : {0ULL, 88ULL, 1229ULL}) {
        Sim S;
        vector<Stream> st;
        for (int i = 0; i < 4; ++i)
            st.push_back(make_stream({qs[size_t(i)]}, {ps[size_t(i)], ps[size_t(i + 1)]},
                                     {1.f, seed + U(i)}, {1.f, seed + U(i)}));
        check_batch(S, st, "forced-miss");
        if (seed == 0) S.a.print("forced-miss S4 K1");
    }
    g_force_miss = false;
    // The remaining row families, including every nonfinite shape: the reference's
    // own one-hot fallback must be reproduced with certificates on and forced off.
    // One family per batch, with a flushed marker, so a failure names its row.
    const char *rest[] = {"onehot", "nan", "inf", "neginf", "frozen-nan0", "under", "flat"};
    for (int mode = 0; mode < 2; ++mode) {
        g_force_miss = mode == 1;
        for (int i = 4; i < 11; ++i) {
            Sim S;
            vector<Stream> st;
            st.push_back(make_stream({qs[size_t(i)]}, {ps[size_t(i)], ps[size_t(i + 1)]},
                                     {1.f, U(i)}, {1.f, U(i)}));
            cout << "nonfinite " << rest[i - 4] << (mode ? " forced-miss" : " certified") << endl;
            check_batch(S, st, "nonfinite");
            char label[64];
            snprintf(label, sizeof label, "nonfinite %s %s S1 K1", rest[i - 4],
                     mode ? "forced-miss" : "certified");
            S.a.print(label);
        }
    }
    // The same seven families batched into one round: batching must not change any
    // outcome, so this must agree with the per-family runs above.
    for (int mode = 0; mode < 2; ++mode) {
        g_force_miss = mode == 1;
        Sim S;
        vector<Stream> st;
        for (int i = 4; i < 11; ++i)
            st.push_back(make_stream({qs[size_t(i)]}, {ps[size_t(i)], ps[size_t(i + 1)]},
                                     {1.f, U(i)}, {1.f, U(i)}));
        cout << "nonfinite batched" << (mode ? " forced-miss" : " certified") << endl;
        check_batch(S, st, "nonfinite-batched");
        S.a.print(mode ? "nonfinite batched forced-miss S7 K1" : "nonfinite batched certified S7 K1");
    }
    g_force_miss = false;
    cout << "adversarial rows=11 seeds=9 certified=3 forced_miss=3 nonfinite_batches=16 PASS\n";
}

void generated() {
    mt19937_64 gen(1229);
    constexpr float hi = numeric_limits<float>::max();
    constexpr float temps[] = {1e-10f, .7f, 1.f, 1.8f, hi};
    constexpr float law[] = {-hi, -1000.f, -746.f, -745.f, -744.f, -120.f, -38.f, -18.f, -1.f, -0.f, 0.f, 1.f, hi};
    for (int k = 0; k < 40; ++k) {
        vector<float> q(V), p(V);
        for (int i = 0; i < V; ++i) {
            q[size_t(i)] = k % 3 ? float(int(gen() % 5000) - 2500) / 137 : law[gen() % size(law)];
            p[size_t(i)] = k % 5 ? q[size_t(i)] : float(int(gen() % 5000) - 2500) / 137;
        }
        if (k % 4 == 1) p[size_t(gen() % V)] = nextafterf(.1f, 0);
        Sim S;
        vector<Stream> st;
        st.push_back(make_stream({q}, {p, q}, {temps[gen() % 5], gen()}, {temps[gen() % 5], gen()}));
        check_batch(S, st, "generated");
    }
    cout << "generated rows=40 PASS\n";
}

// Exact-boundary witnesses. The seed is chosen so the drawn target sits just
// below 1, which puts the front mass near 1e-6 and keeps both knob steps far
// under one ulp of the boundary. Both witness rows then go through the full
// differential check, so a collapsed box or a relaxed scan fails here.
void gap_controls() {
    mt19937_64 gen(4242);
    vector<float> plain(V);
    for (int i = 0; i < V; ++i) plain[size_t(i)] = float(int(gen() % 5000) - 2500) / 137;
    U first = 0, used = 0;
    for (U s = 1; s < 2000000 && !first; ++s) {
        double u = draft_rng(Params{1.f, s, 0, 1.f, 0}, 1, 1, 1, 0).uniform01();
        if (u > 1.0 - 2e-5 && u < 1.0 - 1e-6) first = s;
    }
    assert(first && "no seed with a target just below 1");
    GapPair gp;
    for (U s = first; s < first + 64 && !used; ++s)
        if (gap_search(s, gp)) used = s;
    assert(used && "knobs never bracketed the boundary");
    const GapProbe &c = gp.collapsed.probe;
    cout << "gap probe seed=" << used << " l1=" << gp.collapsed.l1 << " l2=" << gp.collapsed.l2
         << " dref=" << c.dref << " ref=" << c.ref_tok << " mut=" << c.mut_tok
         << " mut_cert=" << c.mut_cert << " exact=" << gp.have_exact << endl;
    assert(c.ref_tok == 0 && c.mut_cert && c.mut_tok == 1 && "collapsed-box witness");
    assert(gp.have_exact && gp.exact.probe.ref_tok == 1 && "exact-boundary witness");
    Sim S;
    vector<Stream> st;
    st.push_back(make_stream({gap_row(gp.collapsed.l1, gp.collapsed.l2)}, {plain, plain},
                             {1.f, used}, {1.f, 77}));
    st.push_back(make_stream({gap_row(gp.exact.l1, gp.exact.l2)}, {plain, plain},
                             {1.f, used}, {1.f, 78}));
    check_batch(S, st, "gap");
    cout << "gap witnesses seed=" << used << " collapsed dref=" << c.dref
         << " ref=" << c.ref_tok << " collapsed_box=" << c.mut_tok
         << " exact dref=0 ref=" << gp.exact.probe.ref_tok << " PASS\n";
}

// Round, byte, copy, scan and synchronization accounting at S1/S8 x K3/K8. Two
// fixtures: identical draft and target rows accept every draft (the bonus path,
// 3K+3 rounds), and shifted target rows force one rejection (3K+4 rounds).
void cost_matrix() {
    mt19937_64 gen(7);
    vector<float> base(V);
    for (int i = 0; i < V; ++i) base[size_t(i)] = float(int(gen() % 5000) - 2500) / 137;
    vector<float> shifted(V);
    for (int i = 0; i < V; ++i) shifted[size_t(i)] = base[size_t((i + 4099) % V)] + 0.5f;
    for (int S : {1, 8})
        for (int K : {3, 8})
            for (int rej = 0; rej < 2; ++rej) {
                Sim S1;
                vector<Stream> st;
                vector<vector<float>> qrows, prows;
                for (int j = 0; j < K; ++j) qrows.push_back(base);
                for (int j = 0; j <= K; ++j) prows.push_back(rej ? shifted : base);
                for (int i = 0; i < S; ++i)
                    st.push_back(make_stream(qrows, prows, {1.f, U(100 + i)}, {1.f, U(200 + i)}));
                check_batch(S1, st, "cost");
                char label[64];
                snprintf(label, sizeof label, "S%d K%d %s", S, K, rej ? "rej" : "hit");
                S1.a.print(label);
            }
}

int main() {
    static_assert(numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    assert(fegetround() == FE_TONEAREST && exp(-745.) == 0x1p-1074);
    controls();
    adversarial();
    gap_controls();
    generated();
    cost_matrix();
    cout << "cycles=" << g_cycles << " accepts=" << g_accept << " rejects=" << g_reject
         << " bonus=" << g_bonus << " errors=" << g_error << " PASS\n";
    return 0;
}
