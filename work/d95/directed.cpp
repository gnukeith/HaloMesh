// D95 blind directed differential review of cycle/a79/check.cpp against
// extracted reference-v8 production scalar dense path. Scratch only.
#ifndef CANDIDATE_SRC
#define CANDIDATE_SRC "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/a79/check.cpp"
#endif
#define main a79_original_main
#include CANDIDATE_SRC
#undef main

#include <iomanip>
#include <sstream>

static long g_fail = 0;
static std::string g_where;

static bool bit_eq(double a, double b) {
    uint64_t x = 0, y = 0;
    memcpy(&x, &a, 8);
    memcpy(&y, &b, 8);
    return x == y;
}
static void fail(const std::string& msg) {
    if (g_fail < 25) std::cout << "FAIL " << msg << "\n";
    ++g_fail;
}
static Prob dense_probs_from_w(const Prob& w) {
    double sum = 0.0;
    for (double x : w) sum += x;
    double inv = 1.0 / sum;
    Prob p(w.size());
    for (size_t i = 0; i < w.size(); ++i) p[i] = w[i] * inv;
    return p;
}
static double dense_total(const Prob& p) {
    double t = 0.0;
    for (double x : p) t += x;
    return t;
}
static double dense_scan(const Prob& p, double u_unit) {
    double total = dense_total(p);
    double u = u_unit * total;
    double acc = 0.0;
    int last = -1;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0) last = int(i);
        acc += p[i];
        if (u < acc) return double(i);
    }
    return last;
}

// ---------------- synthetic bound stress ----------------
struct BoundStat {
    long cases = 0, box_viol = 0, sum_viol = 0, prefix_viol = 0, total_viol = 0;
    long res_prefix_viol = 0;
    double max_sum_rel = 0, max_prefix_g = 0, max_total_g = 0, max_res_g = 0;
    double max_box_abs = 0;
} bs;
static Row tiny3{0.f, 0.f, 0.f};

static bool check_bound_vec(const Prob& w, const std::string& label) {
    int n = int(w.size());
    ++bs.cases;
    double Sd = 0.0;
    for (double x : w) Sd += x;
    if (!(Sd > 0 && std::isfinite(Sd))) { fail(label + " bad Sd"); return false; }
    Index idx(n, [&](int i) { return w[i]; });
    double t = idx.sum();
    if (!(t > 0 && std::isfinite(t))) { fail(label + " bad idx.sum"); return false; }
    Box z = around(t, 4 * g * t);
    if (!(z.lo <= Sd && Sd <= z.hi)) {
        if (++bs.sum_viol <= 3)
            fail(label + " Sd outside 4g box Sd=" + std::to_string(Sd) + " t=" +
                 std::to_string(t));
    }
    bs.max_sum_rel = std::max(bs.max_sum_rel, std::fabs(Sd - t) / t);
    Prob exact = dense_probs_from_w(w);
    Weights fw(tiny3.data(), 3, 1.f);
    fw.w = w;
    fw.idx = idx;
    fw.inv = 1.0 / t;
    double densePref = 0.0;
    for (int r = 0; r < 3; ++r) {
        double local = 0.0;
        for (int i = idx.off[r]; i < idx.off[r + 1]; ++i) {
            Box b = fw.at(i);
            if (!(b.lo <= exact[i] && exact[i] <= b.hi)) {
                ++bs.box_viol;
                double v = std::max(b.lo - exact[i], exact[i] - b.hi);
                bs.max_box_abs = std::max(bs.max_box_abs, v);
                if (bs.box_viol <= 3)
                    fail(label + " at() violation i=" + std::to_string(i) + " w=" +
                         std::to_string(w[i]) + " exact=" + std::to_string(exact[i]));
            }
            local += w[i];
            densePref += exact[i];
            double gp = (idx.before[r] + local) * fw.inv;
            double e = std::fabs(densePref - gp);
            bs.max_prefix_g = std::max(bs.max_prefix_g, e / g);
            if (e > 16 * g + 0x1p-50 && ++bs.prefix_viol <= 3)
                fail(label + " prefix err >16g at i=" + std::to_string(i) + " e=" +
                     std::to_string(e));
        }
    }
    double tot = dense_total(exact);
    double te = std::fabs(tot - 1.0);
    bs.max_total_g = std::max(bs.max_total_g, te / g);
    if (te > 16 * g + 0x1p-50 && ++bs.total_viol <= 3)
        fail(label + " total err >16g tot=" + std::to_string(tot));
    return true;
}

static bool check_residual_synthetic(const Prob& wp, const Prob& wq, const std::string& label) {
    int n = int(wp.size());
    Index ip(n, [&](int i) { return wp[i]; });
    Index iq(n, [&](int i) { return wq[i]; });
    double invp = 1.0 / ip.sum(), invq = 1.0 / iq.sum();
    Prob ep = dense_probs_from_w(wp), eq = dense_probs_from_w(wq);
    Index ir(n, [&](int i) { return std::max(0.0, wp[i] * invp - wq[i] * invq); });
    double dense = 0.0;
    for (int r = 0; r < 3; ++r) {
        double local = 0.0;
        for (int i = ir.off[r]; i < ir.off[r + 1]; ++i) {
            dense += std::max(0.0, ep[i] - eq[i]);
            local += std::max(0.0, wp[i] * invp - wq[i] * invq);
            double gp = ir.before[r] + local;
            double e = std::fabs(dense - gp);
            bs.max_res_g = std::max(bs.max_res_g, e / g);
            if (e > 32 * g + 0x1p-50 && ++bs.res_prefix_viol <= 3)
                fail(label + " residual prefix err >32g i=" + std::to_string(i) +
                     " e=" + std::to_string(e));
        }
    }
    return true;
}

static void test_bounds_synthetic() {
    int n = V;
    std::mt19937_64 rng(0xd95ULL);
    std::vector<std::pair<std::string, Prob>> pats;
    auto add = [&](std::string name, Prob v) {
        if (int(v.size()) != n) v.resize(n);
        pats.emplace_back(std::move(name), std::move(v));
    };
    add("flat1", Prob(n, 1.0));
    add("flat_tiny_exp", [&] { Prob v(n); for (int i = 0; i < n; ++i) v[i] = std::ldexp(1.0, -(i % 80) - 1); v[0] = 1.0; return v; }());
    add("one_plus_near_half_ulp", [&] { Prob v(n, nextafter(0x1p-53, 0.0)); v[0] = 1.0; return v; }());
    add("one_at_end_plus_near_half_ulp", [&] { Prob v(n, nextafter(0x1p-53, 0.0)); v[n - 1] = 1.0; return v; }());
    add("one_rank1_plus_tiny_rank2", [&] {
        Prob v(n, 0.0);
        int e1 = split32_offset(V, 1), e2 = split32_offset(V, 2);
        v[e1] = 1.0;
        for (int i = e2; i < n; ++i) v[i] = nextafter(0x1p-53, 0.0);
        return v;
    }());
    add("alternating_ulp", [&] {
        Prob v(n);
        for (int i = 0; i < n; ++i) v[i] = (i & 1) ? nextafter(0x1p-52, 0.0) : 0x1p-54;
        v[split32_offset(V, 1) - 1] = 1.0;
        return v;
    }());
    add("subnormal_heavy", [&] {
        Prob v(n);
        for (int i = 0; i < n; ++i)
            v[i] = double(rng() % 1000) * std::numeric_limits<double>::denorm_min();
        v[split32_offset(V, 2)] = 1.0;
        return v;
    }());
    add("dominant_plus_all_just_below_half_ulp", [&] {
        Prob v(n, nextafter(0x1p-53, 0.0));
        v[split32_offset(V, 1)] = 1.0;
        return v;
    }());
    for (int k = 0; k < 60; ++k) {
        Prob v(n);
        for (int i = 0; i < n; ++i) {
            int e = int(rng() % 70) - 64;
            v[i] = std::ldexp(1.0 + double(rng() % 1024) / 1024.0, e);
            if (v[i] > 1.0) v[i] = 1.0;
        }
        v[size_t(rng() % n)] = 1.0;
        add("rand_scale_" + std::to_string(k), std::move(v));
    }
    for (int k = 0; k < 30; ++k) {
        Prob v(n);
        for (int i = 0; i < n; ++i) v[i] = double(rng() % 1024) / 1024.0;
        double s = 0; for (double x : v) s += x;
        double scale = 1.0 / s; // sum ~1 after normalization, one near 1
        for (double& x : v) x *= scale;
        v[size_t(rng() % n)] = 1.0;
        add("rand_uniform_" + std::to_string(k), std::move(v));
    }
    for (auto& pr : pats) check_bound_vec(pr.second, pr.first);
    // residual combinations
    for (int k = 0; k < 20; ++k) {
        Prob wp = pats[size_t(k * 7 % pats.size())].second;
        Prob wq = pats[size_t((k * 13 + 3) % pats.size())].second;
        if (k & 1) std::reverse(wq.begin(), wq.end());
        check_residual_synthetic(wp, wq, "respat_" + std::to_string(k));
    }
    // small synthetic
    for (int sn : {3, 6, 9}) {
        for (int k = 0; k < 12; ++k) {
            Prob v(sn); for (int i = 0; i < sn; ++i) v[i] = double(rng() % 1000) / 1000.0;
            v[size_t(rng() % sn)] = 1.0;
            check_bound_vec(v, "small_" + std::to_string(sn) + "_" + std::to_string(k));
        }
    }
    std::cout << "BOUNDS cases=" << bs.cases << " sum_viol=" << bs.sum_viol
              << " box_viol=" << bs.box_viol << " prefix_viol=" << bs.prefix_viol
              << " total_viol=" << bs.total_viol << " res_viol=" << bs.res_prefix_viol
              << " max_sum_rel=" << std::setprecision(6) << bs.max_sum_rel
              << " max_prefix_g=" << bs.max_prefix_g << " max_tot_g=" << bs.max_total_g
              << " max_res_g=" << bs.max_res_g << " max_box_abs=" << bs.max_box_abs << "\n";
}

// ---------------- max float exchange ----------------
static void test_max_float() {
    std::mt19937 rng(0x95ULL);
    long checked = 0, bad = 0, monobad = 0;
    std::vector<float> pool;
    pool.push_back(0.f); pool.push_back(-0.f);
    pool.push_back(std::numeric_limits<float>::denorm_min());
    pool.push_back(-std::numeric_limits<float>::denorm_min());
    pool.push_back(std::numeric_limits<float>::min());
    pool.push_back(std::numeric_limits<float>::max());
    pool.push_back(-std::numeric_limits<float>::max());
    pool.push_back(-745.f); pool.push_back(-744.44007192f);
    pool.push_back(3.4028234e38f); pool.push_back(-3.4028234e38f);
    for (int i = 0; i < 20000; ++i) {
        uint32_t u = rng();
        float f; memcpy(&f, &u, 4);
        if (std::isfinite(f)) pool.push_back(f);
    }
    std::vector<float> temps = {1e-8f, 1e-5f, 0.3f, 0.7f, 1.f, 1.3f, 1e10f, 3e38f};
    for (float temp : temps) {
        double invt = 1.0 / double(std::max(temp, 1e-5f));
        for (int trial = 0; trial < 200; ++trial) {
            int base = trial * 3;
            float x[3];
            for (int r = 0; r < 3; ++r) x[r] = pool[size_t((base + r * 17) % pool.size())];
            float local[3];
            for (int r = 0; r < 3; ++r) {
                float mf = x[r];
                // simulate a shard with additional values
                for (int j = 0; j < 10; ++j)
                    if (pool[size_t((base + r * 7 + j * 11) % pool.size())] > mf)
                        mf = pool[size_t((base + r * 7 + j * 11) % pool.size())];
                local[r] = mf;
            }
            float mf = local[0];
            for (int r = 1; r < 3; ++r) if (local[r] > mf) mf = local[r];
            double m_float = double(mf) * invt;
            double maxv = -INFINITY;
            for (int r = 0; r < 3; ++r) {
                float mfr = x[r];
                for (int j = 0; j < 10; ++j)
                    if (pool[size_t((base + r * 7 + j * 11) % pool.size())] > mfr)
                        mfr = pool[size_t((base + r * 7 + j * 11) % pool.size())];
                double v = double(mfr) * invt;
                if (v > maxv) maxv = v;
            }
            ++checked;
            if (!bit_eq(m_float, maxv)) {
                if (++bad < 5) fail("max float mismatch temp=" + std::to_string(temp));
            }
            float a = pool[size_t((base * 3 + 1) % pool.size())];
            float b = pool[size_t((base * 3 + 2) % pool.size())];
            if (a < b && !(double(a) * invt <= double(b) * invt)) ++monobad;
        }
    }
    std::cout << "MAXFLOAT checked=" << checked << " bad=" << bad << " monobad=" << monobad << "\n";
    if (bad || monobad) ++g_fail;
}

// ---------------- audit (non-aborting) ----------------
static long g_audit_viol = 0, g_audit_checks = 0;
static void audit_report(const Weights& p, const Prob& exact, const Weights* q = nullptr,
                         const Prob* qp = nullptr) {
    double sum = 0, local = 0, base = 0;
    for (int r = 0; r < 3; ++r) {
        local = 0;
        for (int i = p.idx.off[r]; i < p.idx.off[r + 1]; ++i) {
            auto t = p.at(i);
            if (!(t.lo <= exact[i] && t.hi >= exact[i])) {
                if (++g_audit_viol <= 5) fail("audit at() containment");
            }
            sum += q ? std::max(0., exact[i] - qp->at(size_t(i))) : exact[i];
            local += q ? std::max(0., p.w[i] * p.inv - q->w[i] * q->inv) : p.w[i];
            Box b = around((base + local) * (q ? 1. : p.inv), (q ? 32 : 16) * g);
            if (!(b.lo <= sum && sum <= b.hi)) {
                if (++g_audit_viol <= 5) fail("audit prefix box containment");
            }
            ++g_audit_checks;
        }
        base += local;
    }
    if (!q) {
        Box b = around(1, 16 * g);
        if (!(b.lo <= sum && sum <= b.hi)) {
            if (++g_audit_viol <= 5) fail("audit total containment");
        }
    }
}

// ---------------- differential row case ----------------
static long g_row_cases = 0, g_draft_cases = 0;
static bool check_row_case(const Row& q, const Row& p, float temp, uint64_t seed,
                           unsigned cap, int forced, const std::string& label,
                           float ptemp_override = 0.f) {
    float ptemp = ptemp_override > 0.f ? ptemp_override : temp;
    int n = int(q.size() / 3);
    if (q.size() != size_t(3 * n) || p.size() != size_t(4 * n) || n < 3) {
        fail(label + " bad shape"); return false;
    }
    std::vector<Prob> qp(3);
    std::vector<Weights> kept;
    kept.reserve(3);
    for (int r = 0; r < 3; ++r) {
        build_distribution(q.data() + size_t(r) * n, n, temp, 0, 1, qp[r]);
        kept.emplace_back(q.data() + size_t(r) * n, n, temp);
        audit_report(kept.back(), qp[r]);
        ++g_audit_checks;
        // draft draw differential
        Seq ds;
        Params dp{seed, temp, 0, 0, 1.f};
        draws.clear();
        uint32_t dprod = draft::reference(dp, ds, unsigned(r), qp[r]);
        auto tref = draws;
        draws.clear();
        // candidate uses same seed formula and depth r
        Rng rng(draft::mix64(seed ^ phi ^ (uint64_t(1) << 32) ^ (1131u + unsigned(r))));
        int dgot = draw(kept.back(), rng, 0);
        auto tgot = draws;
        ++g_draft_cases;
        if (int(dprod) != dgot || tref != tgot ||
            (!tgot.empty() && rng.state != tgot.back() + phi)) {
            fail(label + " draft mismatch r=" + std::to_string(r) + " seed=" +
                 std::to_string(seed) + " temp=" + std::to_string(temp) + " prod=" +
                 std::to_string(dprod) + " got=" + std::to_string(dgot) + " draws=" +
                 std::to_string(tgot.size()) + " vs " + std::to_string(tref.size()));
            return false;
        }
    }
    Tokens drafts;
    for (int r = 0; r < 3; ++r) {
        // re-derive production draft token deterministically
        Seq ds;
        Params dp{seed, temp, 0, 0, 1.f};
        draws.clear();
        drafts.push_back(draft::reference(dp, ds, unsigned(r), qp[r]));
        draws.clear();
    }
    if (forced >= 0) drafts[0] = uint32_t(forced);
    Seq s;
    for (int r = 0; r < 3; ++r) s.pending_q_probs.insert(s.pending_q_probs.end(), qp[r].begin(), qp[r].end());
    Params sp{seed, ptemp, 0, 0, 1.f};
    Row batch(4 * size_t(n));
    for (int r = 0; r < 4; ++r) copy_n(p.begin() + size_t(r) * n, n, batch.begin() + size_t(r) * n);
    for (unsigned r = 0; r < cap; ++r) {
        draws.clear();
        Decision exp = refrow(batch, drafts, &s, sp, n, r);
        auto tref = draws;
        auto rowp = [&](int t) -> const float* { return p.data() + size_t(t) * n; };
        Prob pp;
        build_distribution(rowp(int(r)), n, ptemp, 0, 1, pp);
        Weights wp(rowp(int(r)), n, ptemp);
        audit_report(wp, pp);
        if (r < 3) audit_report(wp, pp, &kept[r], &qp[r]);
        draws.clear();
        Rng rng = verify_rng(sp.seed, r);
        Decision got = (r < 3) ? verify(wp, kept[r], drafts[r], rng)
                               : Decision{draw(wp, rng, 1), false};
        auto tgot = draws;
        ++g_row_cases;
        if (exp.token != got.token || exp.accepted != got.accepted || tref != tgot ||
            (!tgot.empty() && rng.state != tgot.back() + phi)) {
            fail(label + " verify mismatch row=" + std::to_string(r) + " seed=" +
                 std::to_string(seed) + " temp=" + std::to_string(temp) + " token " +
                 std::to_string(exp.token) + "/" + std::to_string(got.token) + " acc " +
                 std::to_string(exp.accepted) + "/" + std::to_string(got.accepted) +
                 " draws " + std::to_string(tref.size()) + "/" + std::to_string(tgot.size()));
            return false;
        }
    }
    return true;
}

static bool check_draw_arbitrary_u(const Row& row, int n, float temp, const std::string& label) {
    Prob prod;
    build_distribution(row.data(), n, temp, 0, 1, prod);
    Weights w(row.data(), n, temp);
    double total = dense_total(prod);
    // candidate unnormalized candidate vs production unit-u decision
    std::vector<double> us;
    us.push_back(0.0);
    us.push_back(nextafter(1.0, 0.0));
    us.push_back(0.5);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        if (prod[i] > 0) {
            acc += prod[i];
            double b = acc / total;
            if (i < 64 || (i % 997) == 0 || i + 1 == n || i == split32_offset(V, 1) ||
                i == split32_offset(V, 2) || i + 1 == split32_offset(V, 1) ||
                i + 1 == split32_offset(V, 2)) {
                for (int d = -3; d <= 3; ++d) {
                    double u = b;
                    if (d < 0) for (int k = 0; k < -d; ++k) u = nextafter(u, -1.0);
                    if (d > 0) for (int k = 0; k < d; ++k) u = nextafter(u, 2.0);
                    if (u >= 0.0 && u < 1.0) us.push_back(u);
                }
            }
        }
    }
    for (int k = 0; k < 200; ++k) us.push_back(double(k) / 200.0);
    for (double u : us) {
        int got = w.idx.candidate(u, [&](int i) { return w.w[i]; }, false);
        if (got >= 0) {
            int want = int(dense_scan(prod, u));
            if (got != want) {
                fail(label + " direct u mismatch line=" + std::to_string(__LINE__) +
                     " u=" + std::to_string(u) + " got=" + std::to_string(got) +
                     " want=" + std::to_string(want));
                return false;
            }
        }
    }
    return true;
}

static void test_direct_synthetic() {
    int n = V;
    std::mt19937_64 rng(0x195ULL);
    std::vector<Prob> vecs;
    vecs.push_back(Prob(n, 1.0));
    {
        Prob v(n, nextafter(0x1p-53, 0.0)); v[split32_offset(V, 1)] = 1.0; vecs.push_back(v);
    }
    {
        Prob v(n, 0.0); v[split32_offset(V, 1)] = 1.0;
        for (int i = split32_offset(V, 2); i < V; ++i) v[i] = nextafter(0x1p-53, 0.0);
        vecs.push_back(v);
    }
    for (int k = 0; k < 6; ++k) {
        Prob v(n);
        for (int i = 0; i < n; ++i) {
            int e = int(rng() % 70) - 64;
            v[i] = std::ldexp(1.0 + double(rng() % 1024) / 1024.0, e);
            if (v[i] > 1.0) v[i] = 1.0;
        }
        v[size_t(rng() % n)] = 1.0;
        vecs.push_back(v);
    }
    long checked = 0, bad = 0;
    for (size_t vi = 0; vi < vecs.size(); ++vi) {
        const auto& w = vecs[vi];
        Index idx(n, [&](int i) { return w[i]; });
        auto exact = dense_probs_from_w(w);
        double tot = dense_total(exact);
        std::vector<double> us = {0.0, nextafter(1.0, 0.0), 0.5, 0.25, 0.75};
        for (int k = 0; k < 400; ++k)
            us.push_back(double(rng() >> 11) * 0x1p-53);
        double acc = 0.0;
        int off1 = split32_offset(V, 1), off2 = split32_offset(V, 2);
        for (int i = 0; i < n; ++i) {
            acc += exact[i];
            if (i < 32 || i + 1 == n || i == off1 - 1 || i == off1 || i == off2 - 1 ||
                i == off2 || (i % 4096) == 0) {
                double b = acc / tot;
                for (int d = -2; d <= 2; ++d) {
                    double u = b;
                    if (d < 0) for (int k = 0; k < -d; ++k) u = nextafter(u, -1.0);
                    if (d > 0) for (int k = 0; k < d; ++k) u = nextafter(u, 2.0);
                    if (u >= 0.0 && u < 1.0) us.push_back(u);
                }
            }
        }
        for (double u : us) {
            int got = idx.candidate(u, [&](int i) { return w[i]; }, false);
            if (got >= 0) {
                int want = int(dense_scan(exact, u));
                ++checked;
                if (got != want) {
                    if (++bad <= 5)
                        fail("synthetic direct u mismatch vec=" + std::to_string(vi) +
                             " u=" + std::to_string(u) + " got=" + std::to_string(got) +
                             " want=" + std::to_string(want));
                }
            }
        }
    }
    // residual direct guard on synthetic p/q with cancellation / adversarial order
    for (size_t vi = 0; vi < vecs.size(); ++vi) {
        const auto& wp = vecs[vi];
        Prob wq = vecs[(vi + 1) % vecs.size()];
        Index ip(n, [&](int i) { return wp[i]; });
        Index iq(n, [&](int i) { return wq[i]; });
        double invp = 1.0 / ip.sum(), invq = 1.0 / iq.sum();
        auto ep = dense_probs_from_w(wp), eq = dense_probs_from_w(wq);
        Prob rex(n);
        double rtot = 0;
        for (int i = 0; i < n; ++i) { rex[i] = std::max(0.0, ep[i] - eq[i]); rtot += rex[i]; }
        if (!(rtot > 0)) continue;
        auto rw = [&](int i) { return std::max(0.0, wp[i] * invp - wq[i] * invq); };
        Index ir(n, rw);
        std::vector<double> us = {0.0, nextafter(1.0, 0.0), 0.5, 0.25, 0.75};
        for (int k = 0; k < 400; ++k)
            us.push_back(double(rng() >> 11) * 0x1p-53);
        double acc = 0.0;
        for (int i = 0; i < n; ++i) {
            acc += rex[i];
            if (i < 16 || i + 1 == n || i == split32_offset(V, 1) - 1 ||
                i == split32_offset(V, 1) || i == split32_offset(V, 2) - 1 ||
                i == split32_offset(V, 2) || (i % 4096) == 0) {
                double b = acc / rtot;
                for (int d = -2; d <= 2; ++d) {
                    double u = b;
                    if (d < 0) for (int k = 0; k < -d; ++k) u = nextafter(u, -1.0);
                    if (d > 0) for (int k = 0; k < d; ++k) u = nextafter(u, 2.0);
                    if (u >= 0.0 && u < 1.0) us.push_back(u);
                }
            }
        }
        for (double u : us) {
            int got = ir.candidate(u, rw, true);
            if (got >= 0) {
                int want = int(dense_scan(rex, u));
                ++checked;
                if (got != want) {
                    if (++bad <= 5)
                        fail("synthetic residual direct u mismatch vec=" +
                             std::to_string(vi) + " u=" + std::to_string(u) +
                             " got=" + std::to_string(got) + " want=" + std::to_string(want));
                }
            }
        }
    }
    std::cout << "SYNTH_DIRECT checked=" << checked << " bad=" << bad << "\n";
}

static void test_direct_u() {
    auto runrow = [&](const Row& r, int n, const std::string& name, float temp) {
        check_draw_arbitrary_u(r, n, temp, name);
    };
    Row flat(V, 0.f);
    runrow(flat, V, "flat", 1.f);
    Row peak(V, -80.f); peak[0] = 0.f;
    runrow(peak, V, "peak", 1.f);
    for (unsigned seed = 0; seed < 8; ++seed) {
        Rng g_rng = verify_rng(seed, 3);
        double u = g_rng.uniform01();
        Row t = tail(u);
        runrow(t, V, "tail_seed_" + std::to_string(seed), 1.f);
    }
    for (int n : {3, 6, 9}) {
        Row r(n, -30.f); r[0] = 0; r[n - 1] = -0.5f;
        runrow(r, n, "small_" + std::to_string(n), 1.f);
    }
}

// ---------------- main ----------------
int main() {
    std::cout << std::setprecision(17);
    static_assert(numeric_limits<double>::is_iec559 && numeric_limits<double>::digits == 53);
    assert(fegetround() == FE_TONEAREST);
    test_bounds_synthetic();
    test_max_float();
    test_direct_u();
    test_direct_synthetic();

    // small grid including float exp-underflow corners and ties
    vector<float> vals = {-1000.f, -745.f, -744.f, -120.f, -104.f, -88.f, -37.f, -1.f, -0.f, 0.f};
    for (float a : vals) for (float b : vals) for (float c : vals) {
        Row r = {a, b, c};
        Row q = copies(r, 3), p = copies(r, 4);
        for (uint64_t seed : {0ULL, 1ULL, 2ULL, 79ULL}) {
            check_row_case(q, p, 1.f, seed, 4, -1, "small3");
        }
        if (a == b || b == c) {
            check_row_case(q, p, 0.7f, 3, 4, 1, "small3forced");
        }
    }
    // forced invalid / zero qd / subnormal qd
    {
        Row z3(V, -1000.f); z3[0] = 0.f;
        Row t3 = z3; t3[1] = -745.f;
        check_row_case(copies(z3, 3), copies(t3, 4), 1.f, 1, 4, 1, "forced_subnormal_qd");
        check_row_case(copies(z3, 3), copies(t3, 4), 1.f, 1, 4, int(V), "forced_invalid_d");
        check_row_case(copies(t3, 3), copies(z3, 4), 1.f, 1, 4, 1, "forced_zero_pd");
    }
    // full patterns
    Row flat(V, 0.f);
    check_row_case(copies(flat, 3), copies(flat, 4), 1.f, 0, 4, -1, "full_flat");
    check_row_case(copies(flat, 3), copies(flat, 4), 1e-8f, 5, 4, -1, "full_flat_tinyT");
    Row peak(V, -80.f); peak[0] = 0.f;
    check_row_case(copies(peak, 3), copies(peak, 4), 1.f, 0, 4, -1, "full_peak");
    // near-boundary acceptance and draft rows
    for (unsigned seed = 0; seed < 12; ++seed) {
        Rng g_rng = verify_rng(seed, 0);
        double u = g_rng.uniform01();
        Row close = tail(u);
        check_row_case(copies(peak, 3), copies(close, 4), 1.f, seed, 4, 0, "accept_boundary");
        Rng d_rng = verify_rng(seed, 3);
        double ud = d_rng.uniform01();
        Row td = tail(ud);
        check_row_case(copies(td, 3), copies(td, 4), 1.f, seed, 4, -1, "draft_boundary");
    }
    // hostile 256-mass row
    Row hostile(V, -17.32868f);
    for (int i = 0; i < 256; ++i) hostile[i] = 0.f;
    check_row_case(copies(hostile, 3), copies(hostile, 4), 1.f, 4, 4, -1, "full_256_hostile");
    // rank-boundary mass row
    Row boundsrow(V, -1000.f);
    boundsrow[split32_offset(V, 1) - 1] = 0.f;
    boundsrow[split32_offset(V, 1)] = -0.5f;
    boundsrow[split32_offset(V, 2) - 1] = -1.f;
    boundsrow[split32_offset(V, 2)] = -2.f;
    check_row_case(copies(boundsrow, 3), copies(boundsrow, 4), 1.f, 7, 4, -1, "rank_boundary_mass");
    // different draft/target temperatures and extreme finite floats
    {
        Row qrow(V, -1000.f), prow(V, -1000.f);
        qrow[0] = 1.f; qrow[17] = -1.f; prow[0] = 2.f; prow[50000] = 0.f;
        check_row_case(copies(qrow, 3), copies(prow, 4), 0.7f, 9, 4, 1, "diff_temp_rej", 1e-8f);
        check_row_case(copies(qrow, 3), copies(prow, 4), 1e-8f, 9, 4, 1, "diff_temp2_rej", 0.7f);
        Row ex(6, 0.f);
        ex[0] = std::numeric_limits<float>::max();
        ex[1] = -std::numeric_limits<float>::max();
        ex[2] = std::numeric_limits<float>::denorm_min();
        ex[3] = -std::numeric_limits<float>::denorm_min();
        ex[4] = 1e38f; ex[5] = -1e38f;
        Row f6(6, 0.f);
        for (float t : {1e-5f, 3.4e38f, 1e30f, 0.7f}) {
            check_row_case(copies(ex, 3), copies(ex, 4), t, 11, 4, -1, "extreme_float");
            check_row_case(copies(ex, 3), copies(f6, 4), t, 11, 4, 0, "extreme_vs_flat");
        }
        Row allneg(V, -1000.f);
        check_row_case(copies(allneg, 3), copies(allneg, 4), 1.f, 12, 4, -1, "full_allneg");
    }
    // tiny cancellation / residual underflow style
    Row qc(V, -1000.f), pc(V, -1000.f);
    qc[0] = 0.f; pc[0] = 0.f;
    qc[1] = -80.f; pc[1] = -1000.f;
    check_row_case(copies(qc, 3), copies(pc, 4), 1.f, 1, 4, 1, "tiny_residual_rej");
    Row qd(V, -1000.f), pd(V, -1000.f);
    qd[0] = 0.f; pd[0] = 0.f;
    qd[1] = -1000.f; pd[1] = -745.f;
    check_row_case(copies(qd, 3), copies(pd, 4), 1.f, 1, 4, 1, "subnormal_residual_rej");

    // random small/full rows
    std::mt19937 rng(0xd95);
    for (int k = 0; k < 12; ++k) {
        int n = (k % 3 == 0) ? 3 : ((k % 3 == 1) ? 6 : 12);
        Row q(3 * size_t(n)), p(4 * size_t(n));
        for (auto& x : q) x = float(int(rng() % 2001) - 1000) / 100.f;
        for (auto& x : p) x = float(int(rng() % 2001) - 1000) / 100.f;
        float t = (k % 4 == 0) ? 1e-5f : ((k % 4 == 1) ? 0.7f : ((k % 4 == 2) ? 1.f : 1.1f));
        check_row_case(q, p, t, uint64_t(k), 4, -1, "random_small");
    }
    for (int k = 0; k < 8; ++k) {
        Row q(3 * size_t(V)), p(4 * size_t(V));
        for (auto& x : q) x = float(int(rng() % 20001) - 10000) / 256.f;
        for (auto& x : p) x = float(int(rng() % 20001) - 10000) / 256.f;
        copy_n(q.begin(), (k % 4) * size_t(V), p.begin());
        float t = (k % 3 == 0) ? 0.7f : ((k % 3 == 1) ? 1.f : 1e-8f);
        check_row_case(q, p, t, uint64_t(k), 4, -1, "random_full");
    }

    std::cout << "DIFF rows=" << g_row_cases << " drafts=" << g_draft_cases
              << " audit_checks=" << g_audit_checks << " audit_viol=" << g_audit_viol
              << " fails=" << g_fail << "\n";
    std::cout << "STAT rows=" << stat.rows << " sameMax=" << stat.equal
              << " extraExp=" << stat.extra << " acc=" << stat.acc
              << " accFix=" << stat.accFix << " repair=" << stat.repair
              << " zero=" << stat.zero << " early=" << stat.early << " tries="
              << stat.tries[0] << "," << stat.tries[1] << "," << stat.tries[2]
              << " miss=" << stat.miss[0] << "," << stat.miss[1] << "," << stat.miss[2]
              << "\n";
    return g_fail ? 1 : 0;
}
