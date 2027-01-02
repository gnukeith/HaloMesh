// y08_ce.inc - counterexample suite (naive variants vs the verbatim baseline decision).
// Included by y08_main.cpp.  Table driven so every variant sees the same probes.
namespace {

struct Row {
    const uint32_t *ids;
    const float *dots;
    uint32_t k;
};

double base_prob(const Row &r, float &best_v, uint32_t &tok, uint64_t &exp_calls) {
    Engine e;
    SeqState s;
    double p = 0.0;
    dspine2_select_token(e, s, r.ids, r.dots, r.k, true, 1, 1, nullptr, &tok, &p);
    best_v = -INFINITY;
    for (uint32_t i = 0; i < r.k; ++i)
        if (r.ids[i] < 129280u && std::isfinite(r.dots[i]) && r.dots[i] > best_v)
            best_v = r.dots[i];
    exp_calls = 0;
    for (uint32_t i = 0; i < r.k; ++i)
        if (r.ids[i] < 129280u && std::isfinite(r.dots[i])) ++exp_calls;
    return p;
}

// Device-style exp: 2^k * poly6(r), ~1.6e-7 relative error.  Stands in for a GPU libm,
// which is not the host libm that defines the baseline value.
inline double fast_exp(double x) {
    if (x < -700.0) return 0.0;
    const double t = x * 1.4426950408889634;
    const double k = std::floor(t + 0.5);
    const double r = x - k * 0.6931471805599453;
    const double p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 +
                    r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    return std::ldexp(p, int(k));
}

inline bool stays(double prob, double cum, double theta) { return !(cum * prob < theta); }

struct Probe {
    const Case *c;
    double theta;
    uint32_t S, K;
    const char *pat;
};

struct Variant {
    const char *name;
    const char *why;
    double (*prob)(const Row &, float, uint64_t &);
    bool nan_row = false;  // probe with a non-finite score in the row (CE-G only)
};

double v_winner_only(const Row &r, float bv, uint64_t &nf) {
    (void)nf;
    double lo = 0.0;
    for (int rr = 0; rr < 3; ++rr) {
        float best = -INFINITY;
        for (uint32_t i = 0; i < r.k; ++i) {
            if (r.ids[i] >= 129280u || y08::owner_of(r.ids[i], g_vocab) != rr) continue;
            if (!std::isfinite(r.dots[i])) continue;
            if (r.dots[i] > best) best = r.dots[i];
        }
        if (std::isfinite(best)) lo += std::exp(double(best) - double(bv));
    }
    return 1.0 / std::max(lo, 1e-300);
}

double v_local_shift(const Row &r, float bv, uint64_t &nf) {
    (void)bv;
    (void)nf;
    double d = 0.0;
    for (int rr = 0; rr < 3; ++rr) {
        float best = -INFINITY;
        for (uint32_t i = 0; i < r.k; ++i) {
            if (r.ids[i] >= 129280u || y08::owner_of(r.ids[i], g_vocab) != rr) continue;
            if (!std::isfinite(r.dots[i])) continue;
            if (r.dots[i] > best) best = r.dots[i];
        }
        if (!std::isfinite(best)) continue;
        for (uint32_t i = 0; i < r.k; ++i) {
            if (r.ids[i] >= 129280u || y08::owner_of(r.ids[i], g_vocab) != rr) continue;
            if (!std::isfinite(r.dots[i])) continue;
            d += std::exp(double(r.dots[i]) - double(best));
        }
    }
    return 1.0 / std::max(d, 1.0);
}

double v_sorted_tail(const Row &r, float bv, uint64_t &nf) {
    (void)nf;
    const uint32_t M = 8;
    double d = 0.0;
    uint32_t seen = 0;
    float tail = -INFINITY;
    for (uint32_t i = 0; i < r.k; ++i) {
        if (r.ids[i] >= 129280u || !std::isfinite(r.dots[i])) continue;
        if (seen < M) {
            d += std::exp(double(r.dots[i]) - double(bv));
            tail = r.dots[i];
            ++seen;
        }
    }
    if (std::isfinite(tail) && r.k > M) d += double(r.k - M) * std::exp(double(tail) - double(bv));
    return 1.0 / std::max(d, 1.0);
}

double v_device_exp(const Row &r, float bv, uint64_t &nf) {
    (void)nf;
    double d = 0.0;
    for (uint32_t i = 0; i < r.k; ++i) {
        if (r.ids[i] >= 129280u || !std::isfinite(r.dots[i])) continue;
        d += fast_exp(double(r.dots[i]) - double(bv));
    }
    return (d >= 1.0) ? 1.0 / d : 0.0;
}

double v_one_ulp(const Row &r, float bv, uint64_t &nf) {
    (void)nf;
    double d = 0.0;
    bool first = true;
    for (uint32_t i = 0; i < r.k; ++i) {
        if (r.ids[i] >= 129280u || !std::isfinite(r.dots[i])) continue;
        double y = std::exp(double(r.dots[i]) - double(bv));
        if (first) {
            y = std::nextafter(y, 1e300);
            first = false;
        }
        d += y;
    }
    return (d >= 1.0) ? 1.0 / d : 0.0;
}

double v_midpoint(const Row &r, float bv, uint64_t &nf) {
    (void)nf;
    std::array<double, 3> lo{}, hi{};
    bool ok = true;
    std::array<float, 3> s3{};
    for (int rr = 0; rr < 3; ++rr) {
        double s = 0.0;
        for (uint32_t i = 0; i < r.k; ++i) {
            if (r.ids[i] >= 129280u || y08::owner_of(r.ids[i], g_vocab) != rr) continue;
            if (!std::isfinite(r.dots[i])) continue;
            s += std::exp(double(r.dots[i]) - double(bv));
        }
        s3[size_t(rr)] = float(s);
    }
    y08::f32_boxes(s3, r.k, lo, hi, ok);
    const y08::DenomBox d =
        y08::denom_box(lo, hi, ok, r.k, std::exp(double(bv) - double(bv)));
    return 1.0 / std::max(0.5 * (d.lo + d.hi), 1.0);
}

double v_no_filter(const Row &r, float bv, uint64_t &nf) {
    double d = 0.0;
    for (uint32_t i = 0; i < r.k; ++i)
        if (r.ids[i] < 129280u) d += std::exp(double(r.dots[i]) - double(bv));
    if (!std::isfinite(d)) ++nf;
    return (d >= 1.0 && std::isfinite(d)) ? 1.0 / d : 0.0;
}

// CE-K: rank 1's std::exp is N ULP high on every argument, as a different libm build
// could be.  The baseline is immune (rank 0 alone defines denom and the agree exchange
// adopts its decision); the certificate sums three per-rank partial sums, so a per-rank
// libm divergence can silently change the decision.  The sweep below finds how large the
// divergence has to be.
uint32_t g_rank1_ulp = 1u;
double v_rank_exp_divergence(const Row &r, float bv, uint64_t &nf) {
    (void)nf;
    double d = 0.0;
    for (int rr = 0; rr < 3; ++rr) {
        for (uint32_t i = 0; i < r.k; ++i) {
            if (r.ids[i] >= 129280u || y08::owner_of(r.ids[i], g_vocab) != rr) continue;
            if (!std::isfinite(r.dots[i])) continue;
            double y = std::exp(double(r.dots[i]) - double(bv));
            if (rr == 1)
                for (uint32_t u = 0; u < g_rank1_ulp; ++u) y = std::nextafter(y, 1e300);
            d += y;
        }
    }
    return (d >= 1.0 && std::isfinite(d)) ? 1.0 / d : 0.0;
}

double v_float32(const Row &r, float bv, uint64_t &nf) {
    (void)nf;
    float f = 0.0f;
    for (uint32_t i = 0; i < r.k; ++i) {
        if (r.ids[i] >= 129280u || !std::isfinite(r.dots[i])) continue;
        f += float(std::exp(double(r.dots[i]) - double(bv)));
    }
    const double d = double(f);
    return (d >= 1.0) ? 1.0 / d : 0.0;
}

// Constructed knife edge.  The random probe matrix cannot land on the threshold: the
// window is ~1e-7 wide for the float32 score grid and ~1e-16 wide for a 1-ULP
// perturbation.  So build a row that IS on the threshold (vernier cascade), then find the
// knob value where the baseline's decision flips and the knob value where the variant's
// decision flips.  Two different flip points give a concrete counterexample row.
struct KnifeResult {
    bool found = false;
    uint32_t families = 0;
    double x = 0.0;
    double base_prob = 0.0, var_prob = 0.0, base_rel = 0.0;
    bool truth = false, naive = false;
};

KnifeResult knife_search(const Variant &v, const Case &proto, double theta, bool with_nan,
                         uint32_t max_families) {
    KnifeResult res;
    for (uint32_t fam = 0; fam < max_families && !res.found; ++fam) {
        KnifeRow r;
        r.k = proto.k_cand;
        r.ids.assign(proto.row_ids(0, 1), proto.row_ids(0, 1) + proto.k_cand);
        r.dots.assign(proto.k_cand, 0.0f);
        const uint64_t jitter = fam ? (0x51ed270bULL + uint64_t(fam) * 7919ULL) : 0ULL;
        const double target = theta * (1.0 + 1e-10);
        shape_alpha(r, target, with_nan, jitter);
        double rel = 0.0;
        tune_row(r, target, rel);
        ++res.families;
        const uint32_t slot = r.search;
        auto set = [&](double x) { r.dots[slot] = float(-x); };
        auto base_p = [&]() { return row_step_prob(r.ids.data(), r.dots.data(), r.k); };
        auto var_p = [&]() {
            const Row row{r.ids.data(), r.dots.data(), r.k};
            float bv = 0.0f;
            uint32_t tok = 0;
            uint64_t ec = 0;
            base_prob(row, bv, tok, ec);
            uint64_t nf = 0;
            return v.prob(row, bv, nf);
        };
        double ab = 0.0, av = 0.0;
        const double xb = bisect_value(1e-4, 40.0, set, base_p, theta, ab);
        const double xv = bisect_value(1e-4, 40.0, set, var_p, theta, av);
        const double cands[3] = {xb, xv, 40.0};
        for (int ci = 0; ci < 3 && !res.found; ++ci) {
            set(cands[ci]);
            const double pb = base_p(), pv = var_p();
            const bool tb = stays(pb, 1.0, theta), nv = stays(pv, 1.0, theta);
            if (tb != nv) {
                res.found = true;
                res.x = cands[ci];
                res.base_prob = pb;
                res.var_prob = pv;
                res.base_rel = std::fabs(pb - theta) / theta;
                res.truth = tb;
                res.naive = nv;
            }
        }
        if (!res.found) {
            const double lo = std::min(xb, xv), hi = std::max(xb, xv);
            float f = float(-hi);
            const float f_end = float(-lo);
            for (int step = 0; step < 512 && f <= f_end && !res.found; ++step) {
                r.dots[slot] = f;
                const double pb = base_p(), pv = var_p();
                const bool tb = stays(pb, 1.0, theta), nv = stays(pv, 1.0, theta);
                if (tb != nv) {
                    res.found = true;
                    res.x = -double(f);
                    res.base_prob = pb;
                    res.var_prob = pv;
                    res.base_rel = std::fabs(pb - theta) / theta;
                    res.truth = tb;
                    res.naive = nv;
                }
                f = std::nextafter(f, 0.0f);
            }
        }
    }
    return res;
}

void counterexamples(Log &lg, const std::vector<Case> (&cases)[3][2], const uint32_t Ss[3],
                     const uint32_t Ks[2]) {
    std::vector<Probe> probes;
    static const char *pn[8] = {"peaked.45", "peaked.9", "peaked1.6", "flat",
                                "ties", "extremes", "wide.3", "gap.5"};
    for (int si = 0; si < 3; ++si)
        for (int ki = 0; ki < 2; ++ki)
            for (size_t ci = 0; ci < cases[si][ki].size(); ++ci)
                probes.push_back({&cases[si][ki][ci],
                                  theta_for(Ss[si]), Ss[si], Ks[ki], pn[ci % 8]});

    const Variant variants[] = {
        {"CE-A winner-payload-only",
         "tier 0 gives only a denom LOWER bound, so 'stay' is never certified; assuming "
         "'stay unless proven to stop' is wrong whenever the row is flat enough to stop",
         v_winner_only},
        {"CE-B local-best shift",
         "partial sums taken at each rank's OWN best overestimate the denominator by "
         "exp(best_v - local_best)", v_local_shift},
        {"CE-C assume-sorted tail",
         "the Pass-1 merge is unordered (dspine2_merge_topk(..., false)), so bounding the "
         "tail by the 8th score is unsound", v_sorted_tail},
        {"CE-D device-style exp",
         "a GPU libm is not the host libm that defines the baseline value", v_device_exp},
        {"CE-D' 1-ULP perturbation",
         "even a 1-ULP difference in one term is a knife edge on the threshold", v_one_ulp},
        {"CE-F interval midpoint",
         "carrying the midpoint of the enclosure as a point loses the boundary cases",
         v_midpoint},
        {"CE-G no non-finite filter",
         "the baseline skips non-finite scores; not filtering poisons the denominator",
         v_no_filter, true},
        {"CE-H float32 accumulation",
         "accumulating the partial sums in float32 loses real precision", v_float32},
        {"CE-K per-rank exp divergence (1 ULP)",
         "one rank's std::exp is 1 ULP high on every argument; the certificate sums three "
         "per-rank partial sums, so a per-rank libm divergence is the one new precondition "
         "the baseline does not need.  At 1 ULP the perturbation is smaller than one ULP of "
         "the accumulated denominator - see the sweep below", v_rank_exp_divergence},
    };

    lg.note("");
    lg.note("== Counterexamples: naive variants vs the verbatim baseline decision ==");
    lg.note("   (each probe is one row of one synthetic block; theta is the real "
            "stream-scaled value)");
    for (const Variant &v : variants) {
        uint64_t trials = 0, flips = 0, nonfinite = 0;
        std::string first;
        for (const Probe &pr : probes) {
            const Case &c = *pr.c;
            for (uint32_t j = 1; j < c.K; ++j)
                for (uint32_t b = 0; b < c.bs; ++b) {
                    std::vector<uint32_t> ids(c.k_cand);
                    std::memcpy(ids.data(), c.row_ids(b, j), c.k_cand * 4);
                    std::vector<float> dots(c.k_cand);
                    std::memcpy(dots.data(), c.row_dots(b, j), c.k_cand * 4);
                    const Row row{ids.data(), dots.data(), c.k_cand};
                    float bv;
                    uint32_t tok;
                    uint64_t ec;
                    const double pb = base_prob(row, bv, tok, ec);
                    const bool truth = stays(pb, 1.0, pr.theta);
                    const double pn = v.prob(row, bv, nonfinite);
                    const bool naive = stays(pn, 1.0, pr.theta);
                    ++trials;
                    if (naive != truth) {
                        ++flips;
                        if (first.empty()) {
                            std::ostringstream o;
                            o << "S=" << pr.S << " K=" << pr.K << " pat=" << pr.pat
                              << " depth=" << j << " b=" << b << " theta="
                              << std::setprecision(17) << pr.theta << " base_prob=" << pb
                              << " naive_prob=" << pn << " truth_stays=" << truth
                              << " naive_stays=" << naive;
                            first = o.str();
                        }
                    }
                }
        }
        const KnifeResult kr =
            knife_search(v, cases[0][0][1], theta_for(1u), v.nan_row, v.nan_row ? 2u : 16u);
        std::ostringstream o;
        o << v.name << ": random_flips=" << flips << "/" << trials
          << "  knife_flips=" << (kr.found ? 1 : 0) << "/1 (families=" << kr.families << ")";
        if (nonfinite) o << " nonfinite_denom=" << nonfinite;
        o << "\n    why: " << v.why;
        if (!first.empty()) o << "\n    first(random): " << first;
        if (kr.found)
            o << "\n    knife edge: knob=" << std::setprecision(17) << kr.x << " base_prob="
              << kr.base_prob << " naive_prob=" << kr.var_prob << " base_rel_to_theta="
              << kr.base_rel << " truth_stays=" << kr.truth << " naive_stays=" << kr.naive;
        else
            o << "\n    knife edge: no flip found in " << kr.families
              << " constructed families";
        lg.note(o.str());
        const std::string nm(v.name);
        const bool must_flip = nm.rfind("CE-A", 0) == 0 || nm.rfind("CE-B", 0) == 0 ||
                               nm.rfind("CE-C", 0) == 0 || nm.rfind("CE-D ", 0) == 0 ||
                               nm.rfind("CE-D'", 0) == 0 ||
                               nm.rfind("CE-F", 0) == 0 || nm.rfind("CE-G", 0) == 0 ||
                               nm.rfind("CE-H", 0) == 0;
        if (must_flip)
            lg.check(flips + (kr.found ? 1 : 0) > 0, nm + " produces a decision flip");
    }

    // --- CE-K sweep: how large must a per-rank exp divergence be to flip a decision? --
    {
        const uint32_t ulps[4] = {1u, 2u, 4u, 8u};
        std::ostringstream o;
        o << "CE-K sweep (rank 1 std::exp high by N ULP on every argument, knife-edge rows):";
        bool any = false;
        uint32_t first = 0;
        for (uint32_t n : ulps) {
            g_rank1_ulp = n;
            const Variant v{"CE-K", "", v_rank_exp_divergence, false};
            const KnifeResult kr = knife_search(v, cases[0][0][1], theta_for(1u), false, 16u);
            o << "  " << n << "ULP=" << (kr.found ? "FLIP" : "none");
            if (kr.found && !any) {
                any = true;
                first = n;
            }
        }
        g_rank1_ulp = 1u;
        if (any) o << "  => smallest divergence that flips a decision: " << first << " ULP";
        lg.note(o.str());
        lg.check(any, "some per-rank exp divergence flips the decision at the knife edge");
    }

    // --- CE-E: is std::exp correctly rounded? ---------------------------------------
    {
        uint64_t n = 0, bad = 0;
        double fx = 0.0, fh = 0.0, ft = 0.0;
        for (int i = 0; i < 200000; ++i) {
            const double x = -700.0 + 700.0 * (double(i) * 0.6180339887498949 -
                                                double(int64_t(double(i) * 0.6180339887498949)));
            const double r = double(expl(x));
            const double h = std::exp(x);
            ++n;
            if (std::memcmp(&r, &h, sizeof(double)) != 0) {
                if (!bad) {
                    fx = x;
                    fh = h;
                    ft = r;
                }
                ++bad;
            }
        }
        std::ostringstream o;
        o << "CE-E std::exp vs the correctly rounded value (long double reference): "
             "mismatches="
          << bad << "/" << n;
        if (bad)
            o << "  first x=" << std::setprecision(17) << fx << " host=" << fh
              << " correctly_rounded=" << ft;
        lg.note(o.str());
        lg.check(bad > 0, "CE-E finds a case where std::exp is not correctly rounded");
    }

    // --- CE-J: is std::exp monotone on the range the certificate uses? ---------------
    {
        uint64_t n = 0, viol = 0;
        double prev = -1.0, vx = 0.0, px = 0.0;
        for (int i = 0; i <= 4000000; ++i) {
            const double x = -745.0 + 745.0 * double(i) / 4000000.0;
            const double y = std::exp(x);
            ++n;
            if (y < prev) {
                if (!viol) {
                    vx = x;
                    px = prev;
                }
                ++viol;
            }
            prev = y;
        }
        std::ostringstream o;
        o << "CE-J std::exp monotonicity scan over [-745,0]: violations=" << viol << "/" << n;
        if (viol) o << "  first x=" << std::setprecision(17) << vx << " prev=" << px;
        o << "\n    note: no violation found is evidence, not proof.  A ONE-round "
             "certificate would need monotonicity (its receiver must bound std::exp at "
             "arguments it does not hold); the two-round certificate in y08_cert.hpp does "
             "not, which is why tier 1 is a second round.";
        lg.note(o.str());
    }
}

}  // namespace
