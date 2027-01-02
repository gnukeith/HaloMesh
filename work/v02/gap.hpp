// v02 exact-boundary witnesses. A random row cannot reach either control: the
// collapsed certificate box only errs when the drawn target lands inside the
// rounding gap between the ordered and the grouped total (~5e-12 relative), and
// the relaxed exact scan only errs when the target lands exactly on a prefix.
// The row below makes both reachable. Every large mass sits at the front, so the
// ordered total absorbs the subnormal tail while each shard's grouped subtotal
// keeps it, and index 0 becomes the boundary that two logit knobs walk onto the
// target.
#pragma once

constexpr float GAP_TAIL = -37.429947f;   // exp ~ 2^-54: under half an ulp of the running sum

inline vector<float> gap_row(float l1, float l2) {
    vector<float> full(V, GAP_TAIL);
    full[0] = 0.f;   // the whole mass
    full[1] = l1;    // front mass, placed analytically
    full[2] = l2;    // medium knob, bisected onto the boundary
    return full;
}

struct GapProbe {
    double dref = 0;   // reference arithmetic: u*total - probs[0]
    int ref_tok = -1, mut_tok = -1;
    bool mut_cert = false;
};

// One evaluation: the reference's own decision plus, on request, the token a
// zero-width certificate box would certify for the same draw.
inline GapProbe gap_probe(U seed, float l1, float l2, bool want_mut) {
    vector<float> full = gap_row(l1, l2);
    Params dp{1.f, seed, 0, 1.f, 0};
    Seq seq;
    vector<double> prob;
    build_distribution(full.data(), V, 1.f, 0, 1, prob);
    GapProbe out;
    double total = 0;
    for (double p : prob) total += p;
    double u = draft_rng(dp, 1, 1, 1, 0).uniform01();
    out.dref = u * total - prob[0];
    out.ref_tok = int(draft::ref(dp, seq, 0, prob));
    if (want_mut) {
        Row row = make_row(full, 1.f);
        Sim S;
        vector<Row *> rows{&row};
        vector<int> none;
        double keep = g_gam_scale;
        g_gam_scale = 0;
        phase_max(S, rows);
        phase_sums(S, rows, none, nullptr);
        int cnt = 0;
        for (int r = 0; r < RANKS; ++r) {
            int t = certify_scaled(row, r, u, S.a);
            if (t >= 0) { out.mut_tok = t; ++cnt; }
        }
        g_gam_scale = keep;
        out.mut_cert = cnt == 1;
    }
    return out;
}

inline float fbits(uint32_t b) { return bit_cast<float>(b); }

// Smallest bit pattern whose predicate holds; requires !pred(lo) && pred(hi).
// Negative floats order by pattern, so a larger pattern is a smaller weight and
// therefore a larger boundary at index 0.
template <class P> uint32_t knob_first(uint32_t lo, uint32_t hi, P pred) {
    while (hi - lo > 1) {
        uint32_t mid = lo + (hi - lo) / 2;
        if (pred(mid)) hi = mid; else lo = mid;
    }
    return hi;
}

struct GapWitness {
    float l1 = 0, l2 = 0;
    GapProbe probe;
};
struct GapPair {
    GapWitness collapsed;   // dref < 0: the reference still picks index 0, a zero-width box does not
    GapWitness exact;       // dref == 0: the target sits exactly on the reference's prefix
    bool have_exact = false;
};

// Place the front mass analytically, bisect the medium knob over the last few
// ulps, then scan the neighbourhood for the exact hit. Returns false when the
// knobs do not bracket, so the caller can move to another seed.
inline bool gap_search(U seed, GapPair &out) {
    Params dp{1.f, seed, 0, 1.f, 0};
    double u = draft_rng(dp, 1, 1, 1, 0).uniform01();
    float guess = float(log(1.0 / u - 1.0));
    uint32_t c_lo = bit_cast<uint32_t>(guess + 0.5f), c_hi = bit_cast<uint32_t>(guess - 0.5f);
    auto coarse = [&](uint32_t b) { return gap_probe(seed, fbits(b), -1000.f, false).dref < 0; };
    if (coarse(c_lo) || !coarse(c_hi)) return false;
    float l1 = fbits(knob_first(c_lo, c_hi, coarse));
    uint32_t m_lo = bit_cast<uint32_t>(-20.7f), m_hi = bit_cast<uint32_t>(-34.5f);
    auto medium = [&](uint32_t b) { return gap_probe(seed, l1, fbits(b), false).dref < 0; };
    if (medium(m_lo) || !medium(m_hi)) return false;
    uint32_t m = knob_first(m_lo, m_hi, medium);
    out.collapsed.l1 = l1;
    out.collapsed.l2 = fbits(m);
    out.collapsed.probe = gap_probe(seed, l1, fbits(m), true);
    out.have_exact = false;
    for (int d = 0; d <= 48 && !out.have_exact; ++d)
        for (uint32_t b : {m - uint32_t(d), m + uint32_t(d)}) {
            GapProbe p = gap_probe(seed, l1, fbits(b), false);
            if (p.dref != 0.0) continue;
            out.exact.l1 = l1;
            out.exact.l2 = fbits(b);
            out.exact.probe = p;
            out.have_exact = true;
            break;
        }
    return true;
}
