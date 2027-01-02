// A05 host prototype: exact discrete-mass overlap coupling for the reference-v8
// sampled verify row. Single translation unit, no dependencies beyond libstdc++.
//
// Build and run on the assigned core:
//   g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -fexcess-precision=standard //       -mfpmath=sse -Isrc -o a05 src/a05.cpp
//   taskset -c 4 ./a05 <laws|exhaust|search|bench|replay|all>

#include "coupling.hpp"
#include "fp32_model.hpp"
#include "ref_v8.hpp"
#include "rows.hpp"

#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace a05;

namespace {

int g_fail = 0;
void check(bool ok, const char *what) {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

// ------------------------------------------------------------------ fixtures
Row row_from_sparse(int V, const std::vector<std::pair<uint32_t, float>> &p,
                    const std::vector<std::pair<uint32_t, float>> &q, uint32_t draft_tok,
                    float temperature = 1.f) {
    Row r;
    r.V = V;
    r.p_logits.assign(size_t(V), -1024.0f);
    r.q_logits.assign(size_t(V), -1024.0f);
    for (const auto &kv : p) r.p_logits[kv.first] = kv.second;
    for (const auto &kv : q) r.q_logits[kv.first] = kv.second;
    r.temperature = temperature;
    r.q_temperature = temperature;
    r.draft_tok = draft_tok;
    return r;
}

// d52 test_sampling.cpp:126-146 (caseA) and :298-320 (caseB), full 129280 geometry.
Row case_a() {
    const int V = 129280;
    int ext[3];
    ref::split32_extents(V, ext);
    const uint32_t t0 = 0, t1 = uint32_t(ext[0]), t2 = uint32_t(ext[0] + ext[1]);
    return row_from_sparse(V, {{t0, -0x1p-26f}, {t1, 0.0f}, {t2, -6.1875f}},
                           {{t0, 0.0f}, {t1, 0.0f}, {t2, -6.1875f}}, t0);
}
Row case_b() {
    const int V = 129280;
    int ext[3];
    ref::split32_extents(V, ext);
    const uint32_t t2 = uint32_t(ext[0] + ext[1]);
    return row_from_sparse(V, {{0u, 0.0f}, {1u, 0.0f}}, {{t2, 0.0f}}, t2);
}
// A small-V row that still exercises three shards and several 256-column tiles.
Row small_row(int V = 768) {
    int ext[3];
    ref::split32_extents(V, ext);
    const uint32_t o1 = uint32_t(ext[0]), o2 = uint32_t(ext[0] + ext[1]);
    // The draft token carries MORE mass under q than under p, so the row has a
    // genuine accept/reject split (0 < A < L) and the residual is non-degenerate.
    return row_from_sparse(V,
                           {{0u, 0.0f}, {1u, -0.5f}, {o1 + 3u, 0.25f}, {o1 + 200u, -2.0f},
                            {o2 + 7u, -0.75f}, {o2 + 255u, -1.5f}},
                           {{0u, 0.5f}, {1u, -0.5f}, {o1 + 3u, 0.0f}, {o1 + 200u, -1.0f},
                            {o2 + 7u, -0.75f}, {o2 + 255u, -2.5f}},
                           0u);
}

// ------------------------------------------------------------------ reporting
void print_support(const char *tag, const std::vector<uint64_t> &c, uint64_t denom) {
    std::printf("  %s:", tag);
    uint64_t tot = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        tot += c[i];
        if (c[i]) std::printf(" [%zu]=%" PRIu64, i, c[i]);
    }
    std::printf("  sum=%" PRIu64 "/%" PRIu64 "\n", tot, denom);
}
void print_support128(const char *tag, const std::vector<u128> &c, u128 denom) {
    std::printf("  %s:", tag);
    u128 tot = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        tot += c[i];
        if (c[i]) std::printf(" [%zu]=%s", i, u128_str(c[i]).c_str());
    }
    std::printf("  sum=%s/%s\n", u128_str(tot).c_str(), u128_str(denom).c_str());
}
size_t support_size(const std::vector<uint64_t> &c) {
    size_t n = 0;
    for (uint64_t v : c)
        if (v) ++n;
    return n;
}

// ------------------------------------------------------------------ laws
struct RowLaws {
    uint64_t A = 0;
    std::vector<uint64_t> B;      // residual law over the L lattice
    std::vector<uint64_t> bonus;  // bonus law over the L lattice
    bool mono_res = true, mono_bonus = true;
};

RowLaws shard_laws(const Lattice &lat, const ShardRow &row) {
    RowLaws out;
    out.A = shard_accept_count(lat, row);
    out.B = law_by_runs(lat, uint32_t(row.cfg.V),
                        [&](uint64_t k) { return row.residual_token(lat.u(k)); }, &out.mono_res);
    out.bonus = law_by_runs(lat, uint32_t(row.cfg.V),
                            [&](uint64_t k) { return row.bonus_token(lat.u(k)); },
                            &out.mono_bonus);
    return out;
}

RowLaws cpu_laws(const Lattice &lat, const CpuRow &row) {
    RowLaws out;
    out.A = cpu_accept_count(lat, row);
    out.B = cpu_scan_law(lat, row.residual, row.res_acc, row.res_total);
    out.bonus = cpu_scan_law(lat, row.p_probs, row.p_acc, row.p_total);
    return out;
}

void report_row(const char *name, const Row &cfg, unsigned bits, const fp32::Exp &ex) {
    const Lattice lat(bits);
    std::printf("== %s  V=%d lattice=2^%u\n", name, cfg.V, bits);
    ShardRow srow(cfg, ex);
    CpuRow crow(cfg);
    std::printf("  shard: p_d=%.17g q_d=%.17g max_v=%g sum_v=%.17g inv_t=%a\n", srow.p_d, srow.q_d,
                double(srow.p_glob.max_v), srow.p_glob.sum_v, double(srow.inv_t_p));
    std::printf("  shard: r_sums={%.9g,%.9g,%.9g} residual_gpu=%d\n", double(srow.r_sums[0]),
                double(srow.r_sums[1]), double(srow.r_sums[2]), int(srow.residual_gpu));
    std::printf("  cpu  : p_d=%.17g q_d=%.17g inv_t=%.17g\n", crow.p_d, crow.q_d,
                1.0 / double(std::max(cfg.temperature, 1e-5f)));

    const RowLaws sl = shard_laws(lat, srow);
    const RowLaws cl = cpu_laws(lat, crow);
    std::printf("  accept counts: shard=%" PRIu64 " cpu=%" PRIu64 " of %" PRIu64 "\n", sl.A, cl.A,
                lat.size());
    print_support("shard residual law", sl.B, lat.size());
    print_support("cpu   residual law", cl.B, lat.size());
    print_support("shard bonus law   ", sl.bonus, lat.size());
    print_support("cpu   bonus law   ", cl.bonus, lat.size());

    TwoDrawLaw st{lat.size(), sl.A, sl.B, cfg.draft_tok};
    TwoDrawLaw ct{lat.size(), cl.A, cl.B, cfg.draft_tok};
    const std::vector<u128> sc = st.counts(), cc = ct.counts();
    print_support128("shard two-draw law", sc, st.total());
    print_support128("cpu   two-draw law", cc, ct.total());
    const double tv_row = tv_from_counts(sc, cc, st.total());
    const double tv_res = [&] {
        u128 diff = 0;
        for (size_t i = 0; i < sl.B.size(); ++i) {
            const u128 a = sl.B[i], b = cl.B[i];
            diff += a > b ? a - b : b - a;
        }
        return double(diff) / double(lat.size()) / 2.0;
    }();
    const double tv_bonus = [&] {
        u128 diff = 0;
        for (size_t i = 0; i < sl.bonus.size(); ++i) {
            const u128 a = sl.bonus[i], b = cl.bonus[i];
            diff += a > b ? a - b : b - a;
        }
        return double(diff) / double(lat.size()) / 2.0;
    }();
    std::printf("  TV(shard, cpu) emitted row law     = %.6e\n", tv_row);
    std::printf("  TV(shard, cpu) conditional residual = %.6e\n", tv_res);
    std::printf("  TV(shard, cpu) bonus row law        = %.6e\n", tv_bonus);
    std::printf("  one-draw lower bound TV (shard)     = %.6e\n", one_draw_lower_bound_tv(st));
    std::printf("  one-draw lower bound TV (cpu)       = %.6e\n", one_draw_lower_bound_tv(ct));
    std::printf("  monotone: shard residual=%d bonus=%d\n", int(sl.mono_res), int(sl.mono_bonus));
    check(sl.mono_res, "shard residual map monotone");
    check(sl.mono_bonus, "shard bonus map monotone");
    if (cfg.V <= 4096) {
        // The CPU scan law must agree with the generic run-following law. This is the
        // independent-method cross-check; it is O(V log L * V) so it is small-V only.
        bool mono = true;
        const std::vector<uint64_t> byruns = law_by_runs(
            lat, uint32_t(cfg.V), [&](uint64_t k) { return crow.residual_token(lat.u(k)); }, &mono);
        check(mono, "cpu residual map monotone");
        check(byruns == cl.B, "cpu residual law: run-following == per-boundary");
        std::printf("  cross-check cpu residual law (two independent methods): %s\n",
                    byruns == cl.B ? "identical" : "MISMATCH");
    }
}

// ------------------------------------------------------------------ exhaust
// Exhaust a reduced lattice: the unmodified row, the exact overlap coupling, and the
// one-draw fused variant are all enumerated point by point.
void exhaust(const Row &cfg, unsigned bits, const fp32::Exp &ex, bool shard) {
    const Lattice lat(bits);
    const uint64_t L = lat.size();
    std::printf("== exhaust %s V=%d lattice=2^%u (composite 2^%u points)\n",
                shard ? "shard" : "cpu", cfg.V, bits, 2 * bits);
    ShardRow srow(cfg, ex);
    CpuRow crow(cfg);

    auto token = [&](uint64_t k1, uint64_t k2) -> uint32_t {
        return shard ? srow.emit(lat.u(k1), lat.u(k2)) : crow.emit(lat.u(k1), lat.u(k2));
    };

    std::vector<uint64_t> direct(size_t(cfg.V), 0);
    for (uint64_t k1 = 0; k1 < L; ++k1)
        for (uint64_t k2 = 0; k2 < L; ++k2) direct[token(k1, k2)]++;
    print_support("direct enumeration", direct, L * L);

    RowLaws laws = shard ? shard_laws(lat, srow) : cpu_laws(lat, crow);
    TwoDrawLaw law{L, laws.A, laws.B, cfg.draft_tok};
    const std::vector<u128> fac = law.counts();
    bool same = true;
    for (size_t i = 0; i < direct.size(); ++i)
        if (u128(direct[i]) != fac[i]) same = false;
    std::printf("  factorised law == direct enumeration: %s\n", same ? "yes" : "NO");
    check(same, "factorised two-draw law matches direct enumeration");

    FusedCoupled fc;
    fc.build(law);
    std::vector<uint64_t> coupled(size_t(cfg.V), 0);
    for (uint64_t K = 0; K < L * L; ++K) coupled[fc.emit(u128(K))]++;
    bool coupled_same = true;
    for (size_t i = 0; i < direct.size(); ++i)
        if (coupled[i] != direct[i]) coupled_same = false;
    std::printf("  overlap coupling == unmodified law: %s\n", coupled_same ? "yes" : "NO");
    check(coupled_same, "overlap coupling reproduces the unmodified law exactly");

    std::vector<uint64_t> fused(size_t(cfg.V), 0);
    const uint64_t A = laws.A;
    for (uint64_t k = 0; k < L; ++k) {
        uint32_t t;
        if (k < A) t = cfg.draft_tok;
        else {
            const double u2 = double(k - A) / double(L - A);
            t = shard ? srow.residual_token(u2) : crow.residual_token(u2);
        }
        fused[t]++;
    }
    // Compare over the common denominator L^3: the two-draw law has counts over L^2,
    // the one-draw law over L.
    u128 diff = 0;
    for (size_t i = 0; i < direct.size(); ++i) {
        const u128 a = u128(direct[i]) * u128(L);
        const u128 b = u128(fused[i]) * u128(L) * u128(L);
        diff += a > b ? a - b : b - a;
    }
    const double tv = double(diff) / double(u128(L) * u128(L) * u128(L)) / 2.0;
    print_support("one-draw fused    ", fused, L);
    std::printf("  one-draw fused TV vs unmodified = %.6e (lower bound %.6e)\n", tv,
                one_draw_lower_bound_tv(law));
    check(tv > 0.0, "one-draw fused variant is NOT exactly law-equal");

    bool mono = true;
    uint32_t prev = 0;
    for (uint64_t k = 0; k < L; ++k) {
        const uint32_t t = shard ? srow.residual_token(lat.u(k)) : crow.residual_token(lat.u(k));
        if (k && t < prev) mono = false;
        prev = t;
    }
    std::printf("  residual map monotone over the whole lattice: %s\n", mono ? "yes" : "NO");
    check(mono, "residual map monotone");
}

// ------------------------------------------------------------------ search
void search_worst(unsigned bits, const fp32::Exp &ex) {
    const Lattice lat(bits);
    const int V = 96;
    int ext[3];
    ref::split32_extents(V, ext);
    const uint32_t o1 = uint32_t(ext[0]), o2 = uint32_t(ext[0] + ext[1]);
    const uint32_t toks[6] = {0u, 1u, o1, o1 + 1u, o2, o2 + 1u};
    const float base[6] = {0.0f, -0.5f, 0.25f, -1.0f, -0.75f, -2.0f};
    double worst_row = 0.0, worst_cond = 0.0, worst_bonus = 0.0;
    std::string row_desc, cond_desc, bonus_desc;
    int n = 0;
    for (int d = 0; d < 6; ++d)
        for (int s = 0; s < 8; ++s)
            for (int t = 0; t < 8; ++t)
                for (int jitter = 0; jitter < 2; ++jitter) {
                    const float scale_p = 0.25f * float(s);
                    const float scale_q = 0.25f * float(t);
                    std::vector<std::pair<uint32_t, float>> p, q;
                    for (int i = 0; i < 6; ++i) {
                        // jitter=1 perturbs the draft row by a sub-ulp-scale amount on the
                        // top token, which is the caseA mechanism (expf rounds to 1.0f).
                        p.push_back({toks[i], base[i] * scale_p});
                        q.push_back({toks[i], base[i] * scale_q});
                    }
                    if (jitter) p[0].second = -0x1p-26f;
                    const Row cfg = row_from_sparse(V, p, q, toks[d]);
                    ShardRow sr(cfg, ex);
                    CpuRow cr(cfg);
                    // z <= 0 makes the engine return HM_ENGINE_E_PROTOCOL on the CPU path,
                    // and a non-finite device residual total routes to that same CPU path.
                    // Neither is a valid row, so such configurations are skipped.
                    if (!cr.residual_ok || !sr.residual_gpu) continue;
                    const RowLaws sl = shard_laws(lat, sr);
                    const RowLaws cl = cpu_laws(lat, cr);
                    TwoDrawLaw st{lat.size(), sl.A, sl.B, cfg.draft_tok};
                    TwoDrawLaw ct{lat.size(), cl.A, cl.B, cfg.draft_tok};
                    const double tv_row = tv_from_counts(st.counts(), ct.counts(), st.total());
                    u128 dcond = 0, dbonus = 0;
                    for (size_t i = 0; i < sl.B.size(); ++i) {
                        const u128 a = sl.B[i], b = cl.B[i];
                        dcond += a > b ? a - b : b - a;
                        const u128 c = sl.bonus[i], e = cl.bonus[i];
                        dbonus += c > e ? c - e : e - c;
                    }
                    const double tv_cond = double(dcond) / double(lat.size()) / 2.0;
                    const double tv_bonus = double(dbonus) / double(lat.size()) / 2.0;
                    ++n;
                    char buf[320];
                    std::snprintf(buf, sizeof buf,
                                  "draft=%u scale_p=%.2f scale_q=%.2f jitter=%d p0=%g q0=%g",
                                  toks[d], double(scale_p), double(scale_q), jitter,
                                  double(p[0].second), double(q[0].second));
                    if (tv_row > worst_row) { worst_row = tv_row; row_desc = buf; }
                    if (tv_cond > worst_cond) { worst_cond = tv_cond; cond_desc = buf; }
                    if (tv_bonus > worst_bonus) { worst_bonus = tv_bonus; bonus_desc = buf; }
                }
    std::printf("== search: %d configurations at V=%d lattice=2^%u\n", n, V, bits);
    std::printf("  worst emitted-row TV(shard,cpu)   = %.6e  %s\n", worst_row, row_desc.c_str());
    std::printf("  worst conditional-residual TV     = %.6e  %s\n", worst_cond, cond_desc.c_str());
    std::printf("  worst bonus-row TV                = %.6e  %s\n", worst_bonus, bonus_desc.c_str());
}

// ------------------------------------------------------------------ bench
double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void bench(int V, int reps) {
    std::printf("== bench V=%d reps=%d (dense pseudo-random rows)\n", V, reps);
    int ext[3];
    ref::split32_extents(V, ext);
    const uint32_t o1 = uint32_t(ext[0]), o2 = uint32_t(ext[0] + ext[1]);
    Row cfg = row_from_sparse(V, {}, {}, 0u);
    uint64_t s = 0x1234567;
    for (int i = 0; i < V; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        const float n = float(int32_t(s >> 33)) * 0x1p-31f;
        cfg.p_logits[size_t(i)] = -4.0f + 3.0f * n;
        cfg.q_logits[size_t(i)] = -4.0f + 2.7f * n;
    }
    (void)o1;
    (void)o2;
    const fp32::Exp ex;
    ShardRow srow(cfg, ex);
    CpuRow crow(cfg);

    double t_stats = 0, t_res = 0, t_scan = 0, t_bonus = 0, t_cpubuild = 0, t_cpuscan = 0;
    uint64_t sink = 0;
    for (int r = 0; r < reps; ++r) {
        const double u1 = 0.37, u2 = 0.61;
        double t0 = now_ms();
        for (int k = 0; k < 3; ++k)
            sink += uint64_t(fp32::verify_stats(cfg.p_logits.data() + srow.off[k],
                                                uint32_t(srow.ext[k]), srow.off[k], srow.inv_t_p,
                                                cfg.draft_tok, ex)
                                 .local_sum);
        double t1 = now_ms();
        t_stats += t1 - t0;

        t0 = now_ms();
        for (int k = 0; k < 3; ++k)
            sink += uint64_t(fp32::residual_sum(cfg.p_logits.data() + srow.off[k],
                                                cfg.q_logits.data() + srow.off[k],
                                                uint32_t(srow.ext[k]), srow.inv_t_p,
                                                srow.p_glob.max_v, float(1.0 / srow.p_glob.sum_v),
                                                srow.inv_t_q, srow.q_glob.max_v,
                                                float(1.0 / srow.q_glob.sum_v), ex));
        t1 = now_ms();
        t_res += t1 - t0;

        t0 = now_ms();
        sink += srow.residual_token(u2);
        t1 = now_ms();
        t_scan += t1 - t0;

        t0 = now_ms();
        sink += srow.bonus_token(u1);
        t1 = now_ms();
        t_bonus += t1 - t0;

        t0 = now_ms();
        std::vector<double> tmp;
        ref::build_distribution(cfg.p_logits.data(), V, cfg.temperature, 0u, 1.f, tmp);
        t1 = now_ms();
        t_cpubuild += t1 - t0;

        t0 = now_ms();
        sink += crow.residual_token(u2);
        t1 = now_ms();
        t_cpuscan += t1 - t0;
    }
    const double n = double(reps);
    std::printf("  host FP32 stats pass (3 shards)      : %.3f ms\n", t_stats / n);
    std::printf("  host FP32 residual sum (3 shards)    : %.3f ms\n", t_res / n);
    std::printf("  host FP32 residual scan (owner)      : %.3f ms\n", t_scan / n);
    std::printf("  host FP32 bonus scan (owner)         : %.3f ms\n", t_bonus / n);
    std::printf("  host FP64 build_distribution         : %.3f ms\n", t_cpubuild / n);
    std::printf("  host FP64 residual scan              : %.3f ms\n", t_cpuscan / n);

    // Exact-law audit cost on the real 2^53 lattice.
    const Lattice lat(53);
    double t0 = now_ms();
    const std::vector<uint64_t> exact = cpu_scan_law(lat, crow.residual, crow.res_acc,
                                                     crow.res_total);
    double t1 = now_ms();
    std::printf("  exact 2^53 CPU residual law (audit)  : %.3f ms, support=%zu\n", t1 - t0,
                support_size(exact));

    // The shard law needs one 53-probe bisection per DISTINCT residual token, and each
    // probe is a full FP32 shard scan. Measure one bisection and extrapolate.
    const int probes = 53;
    t0 = now_ms();
    for (int i = 0; i < probes; ++i) sink += srow.residual_token(lat.u(uint64_t(i) << 40));
    t1 = now_ms();
    const double per_bisect = t1 - t0;
    std::printf("  shard exact law: one 53-probe bisection = %.3f ms; a dense row with S distinct\n"
                "    residual tokens therefore costs S x %.3f ms (S ~ %zu for this row)\n",
                per_bisect, per_bisect, support_size(exact));

    // Fused coupling: prefix array over the composite lattice. The build cost depends
    // only on V, so a synthetic count vector of the right shape is a valid timing.
    TwoDrawLaw synth;
    synth.L = lat.size();
    synth.A = lat.size() / 3;
    synth.d = 0;
    synth.B.assign(size_t(V), 0);
    for (int i = 0; i < V; ++i) synth.B[size_t(i)] = (i % 7 == 0) ? 1000 : 0;
    uint64_t sumB = 0;
    for (uint64_t v : synth.B) sumB += v;
    for (int i = 0; i < V; ++i) synth.B[size_t(i)] = uint64_t(double(synth.B[size_t(i)]) /
                                                             double(sumB) * double(lat.size()));
    t0 = now_ms();
    FusedCoupled fc;
    fc.build(synth);
    t1 = now_ms();
    const double build_ms = t1 - t0;
    t0 = now_ms();
    for (int r = 0; r < reps * 1000; ++r) sink += fc.emit(u128(r) * u128(12345));
    t1 = now_ms();
    std::printf("  fused coupling prefix build          : %.3f ms\n", build_ms);
    std::printf("  fused coupling emit (binary search)  : %.6f ms\n",
                (t1 - t0) / (n * 1000.0));
    std::printf("  fused prefix memory                  : %zu bytes (%zu x u128)\n",
                fc.prefix.size() * sizeof(u128), fc.prefix.size());
    std::printf("  sink=%" PRIu64 "\n", sink);
}

// ------------------------------------------------------------------ replay
// Bitwise replay against the unmodified sampler, and the seed-path check.
// caseA's mechanism at a small V: p and q agree on the top token up to a sub-ulp
// logit difference, so expf rounds both to 1.0f and the FP32 residual picks up a
// spurious mass on the draft token that the exact residual does not have.
Row pathological_row(int V = 768) {
    int ext[3];
    ref::split32_extents(V, ext);
    const uint32_t o1 = uint32_t(ext[0]), o2 = uint32_t(ext[0] + ext[1]);
    return row_from_sparse(V, {{0u, -0x1p-26f}, {o1, 0.0f}, {o2, -6.1875f}},
                           {{0u, 0.0f}, {o1, 0.0f}, {o2, -6.1875f}}, 0u);
}

void replay_one(const char *tag, const Row &cfg, unsigned bits, const fp32::Exp &ex) {
    const Lattice lat(bits);
    ShardRow srow(cfg, ex);
    const RowLaws laws = shard_laws(lat, srow);
    TwoDrawLaw law{lat.size(), laws.A, laws.B, cfg.draft_tok};
    FusedCoupled fc;
    fc.build(law);

    const uint64_t L = lat.size();
    uint64_t same = 0, total = 0;
    std::vector<uint64_t> a(size_t(cfg.V), 0), b(size_t(cfg.V), 0);
    for (uint64_t k1 = 0; k1 < L; ++k1)
        for (uint64_t k2 = 0; k2 < L; ++k2) {
            const uint32_t ref = srow.emit(lat.u(k1), lat.u(k2));
            const uint32_t cpl = fc.emit(u128(k1) * u128(L) + u128(k2));
            if (ref == cpl) ++same;
            ++total;
            a[ref]++;
            b[cpl]++;
        }
    std::printf("== replay %s shard V=%d lattice=2^%u\n", tag, cfg.V, bits);
    std::printf("  residual mass on the draft token B_d = %" PRIu64 " of %" PRIu64 "\n",
                law.B[cfg.draft_tok], L);
    std::printf("  identical token for the same (k1,k2): %" PRIu64 "/%" PRIu64 " = %.6f\n", same,
                total, double(same) / double(total));
    const bool eq = a == b;
    std::printf("  identical count vector (distribution equality): %s\n", eq ? "yes" : "NO");
    check(eq, "coupling law equals the unmodified law");

    // The real engine seed path: forward.cpp:3141 / 2516. uniform01 must land exactly
    // on k * 2^-53, and the reduced-lattice index must be the top bits of that k.
    const Lattice full(53);
    uint64_t bad = 0, checked = 0;
    for (uint64_t seed = 1; seed <= 64; ++seed)
        for (uint32_t pos = 0; pos < 8; ++pos) {
            ref::Rng vrng(ref::fwd::mix64(seed ^ (uint64_t(7) * ref::kGamma) ^
                                          (uint64_t(3) << 32) ^ uint64_t(pos) ^ ref::kVerifyXor));
            for (int draw = 0; draw < 2; ++draw) {
                const double u = vrng.uniform01();
                const uint64_t k = uint64_t(u * 0x1p53);
                if (full.u(k) != u) ++bad;
                const uint64_t kred = k >> (53 - bits);
                if (lat.u(kred) > u || (kred + 1 < L && lat.u(kred + 1) <= u)) ++bad;
                ++checked;
            }
        }
    std::printf("  engine RNG draws land exactly on k*2^-53 and bracket the reduced lattice: "
                "%" PRIu64 "/%" PRIu64 " ok\n",
                checked - bad, checked);
    check(bad == 0, "engine RNG stream lands on the modelled lattice");

    // The unmodified residual is a function of k2 alone, so its region for token i is a
    // stripe {K : K mod L in R_i}; the fused coupling makes it one contiguous block.
    // The two therefore disagree whenever 0 < A < L and the residual has two or more
    // atoms, and agree exactly when the residual region is empty or a single atom.
    const size_t atoms = [&] {
        size_t c = 0;
        for (uint64_t v : law.B)
            if (v) ++c;
        return c;
    }();
    std::printf("  accept count A=%" PRIu64 "/%" PRIu64 ", residual atoms=%zu\n", law.A, L, atoms);
    const bool expect_identical = (law.A == 0) || (law.A == L) || atoms <= 1;
    const bool identical = (same == total);
    std::printf("  bitwise identical: %s (expected %s)\n", identical ? "yes" : "no",
                expect_identical ? "yes" : "no");
    check(identical == expect_identical, "bitwise identity matches the structural prediction");
}

void replay(unsigned bits, const fp32::Exp &ex) {
    for (unsigned b : {8u, 10u, 12u}) replay_one("small", small_row(768), b, ex);
    replay_one("pathological", pathological_row(768), bits, ex);
}

// Terminal mass: lattice points whose scan never hits and falls back to the last
// positive column (FP32) or to the last positive index (FP64).
void terminal_mass(unsigned bits, const fp32::Exp &ex) {
    std::printf("== terminal mass\n");
    struct Cfg { const char *name; Row row; };
    const Cfg cfgs[] = {{"caseA", case_a()}, {"caseB", case_b()}, {"small", small_row(768)}};
    for (const Cfg &c : cfgs) {
        const Lattice full(53);
        CpuRow cr(c.row);
        // FP64: the terminal atom is exactly the set {k : u_k >= acc_final}, which is
        // an up-set in k, so count_prefix on its complement is exact.
        const uint64_t cres = full.size() - count_prefix(full.size(), [&](uint64_t k) {
            return full.u(k) * cr.res_total < cr.res_acc.back();
        });
        const uint64_t cbon = full.size() - count_prefix(full.size(), [&](uint64_t k) {
            return full.u(k) * cr.p_total < cr.p_acc.back();
        });
        std::printf("  %-6s cpu   terminal atom: residual=%" PRIu64 " bonus=%" PRIu64
                    " of 2^53 (%.3e)\n",
                    c.name, cres, cbon, double(cres) / double(full.size()));
        // FP32: the owner boundary can reset the flag, so the indicator is not globally
        // monotone in u. Enumerate a reduced lattice instead of assuming monotonicity.
        const Lattice red(bits);
        ShardRow sr(c.row, ex);
        uint64_t tres = 0, tbon = 0;
        for (uint64_t k = 0; k < red.size(); ++k) {
            bool t = false;
            sr.residual_token(red.u(k), &t);
            if (t) ++tres;
            t = false;
            sr.bonus_token(red.u(k), &t);
            if (t) ++tbon;
        }
        std::printf("  %-6s shard terminal atom on 2^%u: residual=%" PRIu64 " bonus=%" PRIu64
                    " (%.3e)\n",
                    c.name, bits, tres, tbon, double(tres) / double(red.size()));
        // Reachability bound. The fallback needs local_target >= the scan's own FP32
        // total, and local_target = float(frac * local_sum_o) with frac < 1, so the
        // fallback can only occur when the two FP32 reduction orders disagree by more
        // than (1 - frac), i.e. when scan_total_o < local_sum_o.
        const float inv_z_p = float(1.0 / sr.p_glob.sum_v);
        const float inv_z_q = float(1.0 / sr.q_glob.sum_v);
        for (int o = 0; o < 3; ++o) {
            if (!(sr.r_sums[o] > 0.f)) continue;
            float fs = 0.f;
            fp32::sample_residual(c.row.p_logits.data() + sr.off[o],
                                  c.row.q_logits.data() + sr.off[o], uint32_t(sr.ext[o]),
                                  sr.off[o], sr.inv_t_p, sr.p_glob.max_v, inv_z_p, sr.inv_t_q,
                                  sr.q_glob.max_v, inv_z_q, INFINITY, ex, nullptr, &fs);
            std::printf("  %-6s shard owner %d: residual local_sum=%.9g scan_total=%.9g "
                        "relative gap=%.3e\n",
                        c.name, o, double(sr.r_sums[o]), double(fs),
                        double(sr.r_sums[o] - fs) / double(sr.r_sums[o]));
        }
        for (int o = 0; o < 3; ++o) {
            if (!(sr.p_glob.local_sum[o] > 0.f)) continue;
            float fs = 0.f;
            fp32::sample_shard(c.row.p_logits.data() + sr.off[o], uint32_t(sr.ext[o]), sr.off[o],
                               sr.inv_t_p, sr.p_glob.local_max[o], INFINITY, ex, nullptr, &fs);
            std::printf("  %-6s shard owner %d: bonus    local_sum=%.9g scan_total=%.9g "
                        "relative gap=%.3e\n",
                        c.name, o, double(sr.p_glob.local_sum[o]), double(fs),
                        double(sr.p_glob.local_sum[o] - fs) / double(sr.p_glob.local_sum[o]));
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    const std::string what = argc > 1 ? argv[1] : "all";
    const fp32::Exp ex;
    if (what == "laws" || what == "all") {
        report_row("caseA (d52)", case_a(), 53, ex);
        report_row("caseB (d52)", case_b(), 53, ex);
        report_row("small", small_row(768), 53, ex);
    }
    if (what == "exhaust" || what == "all") {
        exhaust(small_row(768), 8, ex, true);
        exhaust(small_row(768), 8, ex, false);
        exhaust(small_row(768), 10, ex, true);
    }
    if (what == "search" || what == "all") search_worst(53, ex);
    if (what == "replay" || what == "all") replay(8, ex);
    if (what == "terminal" || what == "all") terminal_mass(16, ex);
    if (what == "sensitivity" || what == "all") {
        for (int ulps : {-1, 0, 1}) {
            fp32::Exp e;
            e.ulps = ulps;
            std::printf("-- expf perturbation %+d ulp\n", ulps);
            report_row("caseB (d52)", case_b(), 53, e);
        }
    }
    if (what == "bench" || what == "all") bench(129280, 20);
    std::printf("failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
