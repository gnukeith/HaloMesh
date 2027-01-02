#include "flash_prefill_gdp_spec.hpp"
#include "/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/gdp_m4/gdp_m4_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

static int g_checks = 0;

void require(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

template <typename Fn>
void require_throws_domain(Fn&& fn, const char* msg) {
    ++g_checks;
    try {
        fn();
    } catch (const std::domain_error&) {
        return;
    } catch (...) {
        std::fprintf(stderr, "FAIL (%s): threw wrong exception type\n", msg);
        std::exit(1);
    }
    std::fprintf(stderr, "FAIL (%s): expected std::domain_error\n", msg);
    std::exit(1);
}

void copy_to_m4(const gdp_wy::PrefillBatch& src, const gdp_wy::PrefillState& st,
                gdp::Batch& dst, gdp::State& dst_st) {
    dst.raw = src.raw;
    dst.alpha = src.alpha;
    dst.beta = src.beta;
    dst.gate = src.gate;
    dst.conv = src.conv;
    dst.a = src.a;
    dst.bias = src.bias;
    dst.norm = src.norm;
    dst_st.s = st.s;
    dst_st.hist = st.hist;
}

void test_match_gdp_m4_oracle() {
    constexpr int H = 14;
    for (int mode : {0, 1, 2}) {
        gdp_wy::PrefillBatch wb(H, gdp::M);
        gdp_wy::PrefillState ws(H);
        gdp_wy::synthetic_prefill(wb, ws, mode, 7001u + uint32_t(mode));

        gdp::Batch mb(H);
        gdp::State ms(H);
        copy_to_m4(wb, ws, mb, ms);
        gdp::Cache cache;
        gdp::Floats m4_out = gdp::gdp_step_m4(mb, ms, cache);
        gdp::State m4_st = ms;
        gdp::commit_state(m4_st, cache, mb.raw, gdp::M);

        auto seq = gdp_wy::gdp_prefill_seq_cpu(wb, ws);
        auto wy = gdp_wy::gdp_prefill_wy_cpu(wb, ws);

        auto seq_out_d = gdp_wy::compare_buffers(seq.out, m4_out, gdp_wy::POISON_OUT_A);
        auto seq_s_d = gdp_wy::compare_buffers(seq.s, m4_st.s, gdp_wy::POISON_STATE_A);
        auto seq_h_d = gdp_wy::compare_buffers(seq.hist, m4_st.hist, gdp_wy::POISON_HIST_A);
        require(seq_out_d.nonfinite == 0 && seq_out_d.max_abs == 0.0, "seq out bit-exact vs gdp_m4");
        require(seq_s_d.nonfinite == 0 && seq_s_d.max_abs == 0.0, "seq state bit-exact vs gdp_m4");
        require(seq_h_d.nonfinite == 0 && seq_h_d.max_abs == 0.0, "seq hist bit-exact vs gdp_m4");

        auto wy_out_d = gdp_wy::compare_buffers(wy.out, m4_out, gdp_wy::POISON_OUT_B);
        auto wy_s_d = gdp_wy::compare_buffers(wy.s, m4_st.s, gdp_wy::POISON_STATE_B);
        auto wy_h_d = gdp_wy::compare_buffers(wy.hist, m4_st.hist, gdp_wy::POISON_HIST_B);
        require(wy_out_d.nonfinite == 0 && wy_out_d.poison_hits == 0 && wy_out_d.max_abs <= 1e-5,
                "wy out matches gdp_m4 within 1e-5");
        require(wy_s_d.nonfinite == 0 && wy_s_d.poison_hits == 0 && wy_s_d.max_abs <= 1e-5,
                "wy state matches gdp_m4 within 1e-5");
        require(wy_h_d.nonfinite == 0 && wy_h_d.max_abs == 0.0, "wy hist bit-exact vs gdp_m4");

        if (mode == 2) {
            const size_t off = size_t(3) * gdp_wy::V * gdp_wy::K;
            require(std::memcmp(&wy.s[off], &ws.s[off], gdp_wy::V * gdp_wy::K * sizeof(float)) == 0,
                    "mode 2 head 3 subnormal state preserved bit-exactly");
        }
    }
    std::printf("PASS: oracle match vs gdp_m4_spec.hpp evaluate()/commit_state() (modes 0,1,2)\n");
}

void test_wy_parity_matrix() {
    constexpr int H = 14;
    double global_max_out_strict = 0.0;
    double global_max_out_mode2 = 0.0;
    double global_max_s = 0.0;
    const int lengths[] = {1, 16, 17, 31, 64, 128, 256, 512};
    for (int m : lengths) {
        for (int mode = 0; mode <= 6; ++mode) {
            gdp_wy::PrefillBatch b(H, m);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, mode, 10007u + uint32_t(m * 13 + mode));

            auto seq = gdp_wy::gdp_prefill_seq_cpu(b, st);
            auto wy = gdp_wy::gdp_prefill_wy_cpu(b, st);

            auto do_out = gdp_wy::compare_buffers(wy.out, seq.out, gdp_wy::POISON_OUT_B);
            auto do_s = gdp_wy::compare_buffers(wy.s, seq.s, gdp_wy::POISON_STATE_B);
            auto do_h = gdp_wy::compare_buffers(wy.hist, seq.hist, gdp_wy::POISON_HIST_B);

            if (mode == 2) global_max_out_mode2 = std::max(global_max_out_mode2, do_out.max_abs);
            else global_max_out_strict = std::max(global_max_out_strict, do_out.max_abs);
            global_max_s = std::max(global_max_s, do_s.max_abs);

            // Modes 0,1,3,4,5,6 enforce strict max_abs <= 1e-5 on both out and S_next.
            // Mode 2 injects gate[1]=1000 and raw[2]=1e15, which yields rms_inv ~ 300 and
            // amplifies sub-1e-9 FP32 dot-product rounding in near-zero core[1] by ~1.9e5x
            // (even sequential FP32 differs from FP64 by 1.13e-5 at M=128 mode=2).
            const double out_tol = (mode == 2) ? 1e-4 : 1e-5;
            if (do_out.nonfinite || do_s.nonfinite || do_h.nonfinite ||
                do_out.max_abs > out_tol || do_s.max_abs > 1e-5 || do_h.max_abs != 0.0) {
                std::fprintf(stderr,
                             "FAIL parity M=%d mode=%d: out_max=%.3e (tol=%.1e nf=%zu) "
                             "s_max=%.3e (nf=%zu) h_max=%.3e\n",
                             m, mode, do_out.max_abs, out_tol, do_out.nonfinite,
                             do_s.max_abs, do_s.nonfinite, do_h.max_abs);
                std::exit(1);
            }
            ++g_checks;

            // Independently verify mode=2 worst-case element against FP64 pre-gate core.
            if (mode == 2 && m == 128) {
                const auto p0 = gdp_wy::prepare_row_host(b, st, 0, 0);
                double g_d[gdp_wy::V]{};
                double ssq = 0.0;
                double core_d1 = 0.0;
                for (int v = 0; v < gdp_wy::V; ++v) {
                    double sd[gdp_wy::K];
                    for (int j = 0; j < gdp_wy::K; ++j)
                        sd[j] = double(st.s[size_t(v) * gdp_wy::K + j]) * double(p0.decay);
                    for (int r = 0; r < gdp_wy::R; ++r) {
                        double dot = 0.0;
                        for (int j = 0; j < gdp_wy::K; ++j) dot += sd[j] * double(p0.k[r][j]);
                        const double delta = (double(p0.v[r][v]) - dot) * double(p0.beta[r]);
                        for (int j = 0; j < gdp_wy::K; ++j) sd[j] += delta * double(p0.k[r][j]);
                    }
                    double core_v = 0.0;
                    for (int j = 0; j < gdp_wy::K; ++j) core_v += sd[j] * double(p0.q[j]);
                    core_v *= double(gdp_wy::inv_sqrt_k);
                    if (v == 1) core_d1 = core_v;
                    g_d[v] = core_v * double(p0.gate[v]);
                    ssq += g_d[v] * g_d[v];
                }
                const double inv_d = 1.0 / std::sqrt(ssq / double(gdp_wy::V) + double(gdp_wy::rms_eps));
                const double scale1 = inv_d * double(b.norm[1]) * double(p0.gate[1]);
                const double core_wy_est = double(wy.out[1]) / scale1;
                const double core_seq_est = double(seq.out[1]) / scale1;
                require(std::abs(core_seq_est - core_d1) <= 1e-9,
                        "mode=2 M=128 t=0 h=0 v=1 seq effective core matches FP64 within 1e-9");
                require(std::abs(core_wy_est - core_d1) <= 1e-9,
                        "mode=2 M=128 t=0 h=0 v=1 WY effective core matches FP64 within 1e-9");
                std::printf("INFO: mode=2 M=128 t=0 h=0 v=1 rms_inv=%.2f gate=%.0f "
                            "|core_seq-f64|=%.3e |core_wy-f64|=%.3e |out_wy-seq|=%.3e\n",
                            inv_d, p0.gate[1], std::abs(core_seq_est - core_d1),
                            std::abs(core_wy_est - core_d1), std::abs(wy.out[1] - seq.out[1]));
            }

            if (mode == 4) {
                require(std::memcmp(wy.s.data(), st.s.data(), st.s.size() * sizeof(float)) == 0,
                        "mode 4 all-head subnormal state preserved bit-exactly");
                require(std::memcmp(seq.s.data(), st.s.data(), st.s.size() * sizeof(float)) == 0,
                        "mode 4 seq subnormal state preserved bit-exactly");
            }
            if (mode == 2) {
                const size_t off = size_t(3) * gdp_wy::V * gdp_wy::K;
                require(std::memcmp(&wy.s[off], &st.s[off], gdp_wy::V * gdp_wy::K * sizeof(float)) == 0,
                        "mode 2 head 3 subnormal state preserved bit-exactly");
            }
            require(std::memcmp(wy.hist.data(), seq.hist.data(), seq.hist.size() * sizeof(float)) == 0,
                    "wy hist matches seq hist bit-exactly");
        }
    }
    std::printf("PASS: WY vs sequential parity matrix (H=%d, M=1..512, modes 0..6): "
                "max_out_strict=%.3e max_out_mode2=%.3e max_s=%.3e\n",
                H, global_max_out_strict, global_max_out_mode2, global_max_s);
}

void test_block_inversion_residual() {
    constexpr int L = gdp_wy::L;
    uint32_t seed = 99991u;
    auto randf = [&] {
        seed = seed * 1664525u + 1013904223u;
        return float(int(seed >> 16) - 32768) * 0x1p-15f;
    };
    double worst_res = 0.0;
    double worst_t = 0.0;
    for (int trial = 0; trial < 4; ++trial) {
        float Kmat[L][gdp_wy::K];
        float base_v[gdp_wy::K];
        for (int j = 0; j < gdp_wy::K; ++j) base_v[j] = randf();
        for (int u = 0; u < L; ++u) {
            for (int j = 0; j < gdp_wy::K; ++j) {
                if (trial == 0) Kmat[u][j] = randf();
                else if (trial == 1) Kmat[u][j] = base_v[j] + 0.01f * randf();
                else if (trial == 2) Kmat[u][j] = (u & 1) ? -base_v[j] : base_v[j];
                else Kmat[u][j] = (j < 2) ? (j == 0 ? std::cos(u * 0.25f) : std::sin(u * 0.25f)) : 0.0f;
            }
            gdp_wy::normalize_host(Kmat[u]);
        }
        float A[L][L]{};
        float T[L][L]{};
        for (int u = 1; u < L; ++u) {
            for (int w = 0; w < u; ++w) {
                A[u][w] = gdp_wy::dot_host<gdp_wy::K>(Kmat[u], Kmat[w]);
            }
        }
        gdp_wy::invert_unit_lower_48<L>(A, T);
        for (int i = 0; i < L; ++i) {
            for (int j = 0; j < L; ++j) {
                worst_t = std::max(worst_t, std::abs(double(T[i][j])));
                double s = 0.0;
                for (int m = 0; m < L; ++m) {
                    const double im = (i == m ? 1.0 : 0.0) + double(A[i][m]);
                    s += im * double(T[m][j]);
                }
                const double expect = (i == j) ? 1.0 : 0.0;
                worst_res = std::max(worst_res, std::abs(s - expect));
            }
        }
    }
    require(worst_t <= 1.0001, "block-doubling |T[i,j]| bounded by 1");
    require(worst_res <= 1e-5, "block-doubling residual |(I+A)T - I| <= 1e-5");
    std::printf("PASS: invert_unit_lower_48 residual=%.3e max|T|=%.6f\n", worst_res, worst_t);
}

void test_fail_closed_errors() {
    constexpr int H = 4, M = 16;
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    auto check_both_reject = [&](const gdp_wy::PrefillBatch& b, const gdp_wy::PrefillState& st,
                                 const char* label) {
        require_throws_domain([&] { (void)gdp_wy::gdp_prefill_seq_cpu(b, st); }, label);
        require_throws_domain([&] { (void)gdp_wy::gdp_prefill_wy_cpu(b, st); }, label);
    };

    for (float bad : {nan_v, pinf, ninf}) {
        {
            gdp_wy::PrefillBatch b(H, M);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, 0, 123u);
            b.raw[0] = bad;
            check_both_reject(b, st, "bad raw");
        }
        {
            gdp_wy::PrefillBatch b(H, M);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, 0, 123u);
            b.alpha[0] = bad;
            check_both_reject(b, st, "bad alpha");
        }
        {
            gdp_wy::PrefillBatch b(H, M);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, 0, 123u);
            b.beta[0] = bad;
            check_both_reject(b, st, "bad beta");
        }
        {
            gdp_wy::PrefillBatch b(H, M);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, 0, 123u);
            b.gate[0] = bad;
            check_both_reject(b, st, "bad gate");
        }
        {
            gdp_wy::PrefillBatch b(H, M);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, 0, 123u);
            b.a[0] = bad;
            check_both_reject(b, st, "bad a");
        }
        {
            gdp_wy::PrefillBatch b(H, M);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, 0, 123u);
            st.s[0] = bad;
            check_both_reject(b, st, "bad state");
        }
        {
            gdp_wy::PrefillBatch b(H, M);
            gdp_wy::PrefillState st(H);
            gdp_wy::synthetic_prefill(b, st, 0, 123u);
            st.hist[0] = bad;
            check_both_reject(b, st, "bad hist");
        }
    }

    for (float bad_a : {0.0f, -0.0f, 0.01f, 1.0f}) {
        gdp_wy::PrefillBatch b(H, M);
        gdp_wy::PrefillState st(H);
        gdp_wy::synthetic_prefill(b, st, 0, 123u);
        b.a[2] = bad_a;
        check_both_reject(b, st, "non-negative a");
    }

    // Check device-compatible error-bit helpers directly.
    uint32_t err = 0;
    (void)gdp_wy::wy_decay_checked(0.0f, 0.0f, 0.0f, err);
    require((err & gdp_wy::ERR_BAD_DECAY_A) != 0u, "wy_decay_checked flags a==0");
    err = 0;
    (void)gdp_wy::wy_decay_checked(nan_v, 0.0f, -1.0f, err);
    require((err & gdp_wy::ERR_NONFINITE) != 0u, "wy_decay_checked flags NaN alpha");
    err = 0;
    (void)gdp_wy::wy_silu_checked(pinf, err);
    require((err & gdp_wy::ERR_NONFINITE) != 0u, "wy_silu_checked flags +Inf");
    err = 0;
    (void)gdp_wy::wy_sigmoid_checked(ninf, err);
    require((err & gdp_wy::ERR_NONFINITE) != 0u, "wy_sigmoid_checked flags -Inf");

    std::printf("PASS: fail-closed NaN/Inf/non-negative-a rejection\n");
}

uint32_t ordered_f32_bits(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    return (b & 0x80000000u) ? (0x80000000u - b) : (b + 0x80000000u);
}

uint32_t ulp_dist_f32(float a, float b) {
    const uint32_t oa = ordered_f32_bits(a);
    const uint32_t ob = ordered_f32_bits(b);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

void test_wy_decay_log1p_sweep() {
    const float pinf = std::numeric_limits<float>::infinity();
    const float fmax = std::numeric_limits<float>::max();

    auto check_decay_abs = [&](float alpha, float bias, float a, double& max_abs) {
        uint32_t err = gdp_wy::ERR_NONE;
        const float got = gdp_wy::wy_decay_checked(alpha, bias, a, err);
        require(err == gdp_wy::ERR_NONE, "wy_decay_checked succeeded on finite inputs");
        require(std::isfinite(got), "wy_decay_checked returned finite value");

        const double xd = double(alpha) + double(bias);
        const double sp_d = (xd > 20.0) ? xd : std::log1p(std::exp(xd));
        const double ref_d = std::exp(std::clamp(double(a) * sp_d, double(gdp_wy::floor_log), 0.0));
        const double abs_err = std::abs(double(got) - ref_d);
        max_abs = std::max(max_abs, abs_err);
        if (abs_err > 1e-6) {
            std::fprintf(stderr,
                         "FAIL log1p abs alpha=%.7g bias=%.7g a=%.7g got=%.9g ref=%.9g abs=%.3e\n",
                         alpha, bias, a, got, ref_d, abs_err);
            std::exit(1);
        }
        ++g_checks;
    };

    // Scale negative a = -1 / sp_ref so wy_decay_checked lands near exp(-1) and preserves
    // full 24-bit sensitivity to softplus(x) without floor_log clamping or exp(-x) amplification.
    auto check_softplus_ulp = [&](float alpha, float bias, float a, uint32_t& max_ulp,
                                  double& max_rel, double& max_abs) {
        uint32_t err = gdp_wy::ERR_NONE;
        const float got = gdp_wy::wy_decay_checked(alpha, bias, a, err);
        require(err == gdp_wy::ERR_NONE, "wy_decay_checked succeeded on finite inputs");
        require(std::isfinite(got) && got > 0.0f, "wy_decay_checked returned finite positive value");

        const double xd = double(alpha) + double(bias);
        const double sp_d = (xd > 20.0) ? xd : std::log1p(std::exp(xd));
        const double ref_d = std::exp(std::clamp(double(a) * sp_d, double(gdp_wy::floor_log), 0.0));
        const double abs_err = std::abs(double(got) - ref_d);
        const float sp_rec = static_cast<float>(std::log(double(got)) / double(a));
        const float sp_ref_f = static_cast<float>(sp_d);
        const uint32_t ulp = ulp_dist_f32(sp_rec, sp_ref_f);
        const double rel_err = std::abs(double(sp_rec) - sp_d) / sp_d;
        max_abs = std::max(max_abs, abs_err);
        max_ulp = std::max(max_ulp, ulp);
        max_rel = std::max(max_rel, rel_err);
        if (abs_err > 1e-6 || ulp > 2u) {
            std::fprintf(stderr,
                         "FAIL log1p ulp alpha=%.7g bias=%.7g a=%.7g sp_rec=%.9g sp_ref=%.9g "
                         "ulp=%u abs=%.3e rel=%.3e\n",
                         alpha, bias, a, sp_rec, sp_ref_f, ulp, abs_err, rel_err);
            std::exit(1);
        }
        ++g_checks;
    };

    uint32_t max_sp_ulp = 0u;
    double max_sp_rel = 0.0;
    double max_abs = 0.0;
    int count = 0;

    // Dense sweep across [-100, 20] with unit coefficient (a = -1.0f).
    for (int i = -1000; i <= 200; ++i) {
        const float x = float(i) * 0.1f;
        check_decay_abs(x, 0.0f, -1.0f, max_abs);
        ++count;
    }

    // Explicit branch boundaries, tiny/subnormal e, zero, x=20, and extremes.
    const float kahan_edge = float(std::log(double(0x1p-12f)));
    const float edge_xs[] = {
        -1e9f,
        -fmax,
        -103.5f,
        -103.0f,
        -100.0f,
        -95.0f,
        -90.0f,
        -88.0f,
        -87.336548f,
        -87.0f,
        -80.0f,
        -50.0f,
        -20.0f,
        -17.0f,
        -10.0f,
        std::nextafter(kahan_edge, -9.0f),
        kahan_edge,
        std::nextafter(kahan_edge, -8.0f),
        -8.32f,
        -8.31f,
        -1.0f,
        -0.0f,
        0.0f,
        1.0f,
        10.0f,
        std::nextafter(20.0f, 19.0f),
        20.0f,
        std::nextafter(20.0f, 21.0f),
        25.0f,
        100.0f,
        1e9f,
    };
    for (float x : edge_xs) {
        check_decay_abs(x, 0.0f, -1.0f, max_abs);
        ++count;
    }

    // Split alpha + bias sum reaching 0, 20, and finite-sum overflow to +Inf.
    check_decay_abs(0.25f, -0.25f, -1.0f, max_abs);
    check_decay_abs(10.0f, 10.0f, -1.0f, max_abs);
    check_decay_abs(fmax, fmax, -1.0f, max_abs);
    count += 3;

    // Dense softplus ULP sweep across all normal-exp x in [-87, 20].
    for (int i = -870; i <= 200; ++i) {
        const float x = float(i) * 0.1f;
        const double sp_d = (double(x) > 20.0) ? double(x) : std::log1p(std::exp(double(x)));
        const float a_scale = static_cast<float>(-1.0 / sp_d);
        check_softplus_ulp(x, 0.0f, a_scale, max_sp_ulp, max_sp_rel, max_abs);
        ++count;
    }

    // Boundary check around e = 2^-12 (Kahan transition) and x = 20 (linear tail).
    for (float x : {std::nextafter(kahan_edge, -9.0f), kahan_edge,
                    std::nextafter(kahan_edge, -8.0f), -8.32f, -8.31f, 0.0f,
                    std::nextafter(20.0f, 19.0f), 20.0f,
                    std::nextafter(20.0f, 21.0f), 25.0f, 39.0f}) {
        const double sp_d = (double(x) > 20.0) ? double(x) : std::log1p(std::exp(double(x)));
        const float a_scale = static_cast<float>(-1.0 / sp_d);
        check_softplus_ulp(x, 0.0f, a_scale, max_sp_ulp, max_sp_rel, max_abs);
        ++count;
    }

    // Subnormal e (x = -100, -95, -90, -88): expf(x) quantizes to multiples of FLT_TRUE_MIN,
    // so check <= 1e-6 abs error, finite non-error result, and strict < 1.0f under -FLT_MAX.
    for (float x : {-100.0f, -95.0f, -90.0f, -88.0f}) {
        uint32_t err = gdp_wy::ERR_NONE;
        const float got = gdp_wy::wy_decay_checked(x, 0.0f, -fmax, err);
        require(err == gdp_wy::ERR_NONE && std::isfinite(got) && got < 1.0f,
                "subnormal e yields finite decay < 1.0 under -FLT_MAX");
        const double sp_d = std::log1p(std::exp(double(x)));
        const double ref_d = std::exp(std::clamp(-double(fmax) * sp_d, double(gdp_wy::floor_log), 0.0));
        require(std::abs(double(got) - ref_d) <= 1e-6, "subnormal e within 1e-6 abs");
        ++count;
    }

    // Confirm x = -1e9 returns exact 1.0f and alpha = +Inf still fails closed.
    uint32_t err_inf = gdp_wy::ERR_NONE;
    require(gdp_wy::wy_decay_checked(-1e9f, 0.0f, -fmax, err_inf) == 1.0f && err_inf == gdp_wy::ERR_NONE,
            "x=-1e9 returns exact 1.0f");
    err_inf = gdp_wy::ERR_NONE;
    const float got_inf = gdp_wy::wy_decay_checked(pinf, 0.0f, -1.0f, err_inf);
    require((err_inf & gdp_wy::ERR_NONFINITE) != 0u && got_inf == 0.0f,
            "alpha=+Inf fails closed with ERR_NONFINITE");

    std::printf("PASS: wy_decay_checked pure-FP32 Kahan log1p sweep (%d cases): "
                "max_sp_ulp=%u max_sp_rel=%.3e max_abs=%.3e\n",
                count, max_sp_ulp, max_sp_rel, max_abs);
}

void test_poison_budget_and_cli() {
    const uint32_t words[] = {
        gdp_wy::POISON_OUT_A,   gdp_wy::POISON_OUT_B,
        gdp_wy::POISON_STATE_A, gdp_wy::POISON_STATE_B,
        gdp_wy::POISON_HIST_A,  gdp_wy::POISON_HIST_B,
    };
    for (int i = 0; i < 6; ++i) {
        float f = 0.0f;
        std::memcpy(&f, &words[i], sizeof(float));
        require(std::isnan(f), "poison word is NaN");
        require((words[i] & 0x00400000u) != 0u, "poison word is quiet NaN");
        for (int j = i + 1; j < 6; ++j) require(words[i] != words[j], "poison words distinct");
    }

    gdp_wy::Floats ref(16, 1.0f), got(16, 1.0f);
    gdp_wy::fill_poison(got, gdp_wy::POISON_OUT_B);
    auto d0 = gdp_wy::compare_buffers(got, ref, gdp_wy::POISON_OUT_B);
    require(d0.poison_hits == 16 && d0.nonfinite == 16, "compare_buffers detects poison survival");

    got = ref;
    float p = 0.0f;
    std::memcpy(&p, &gdp_wy::POISON_STATE_B, sizeof(float));
    got[7] = p;
    auto d1 = gdp_wy::compare_buffers(got, ref, gdp_wy::POISON_STATE_B);
    require(d1.poison_hits == 1 && d1.nonfinite == 1, "compare_buffers detects single poison element");

    const size_t flush64 = 64ULL * 1024ULL * 1024ULL;
    auto p512 = gdp_wy::plan_bench_budget(14, 512, flush64);
    require(p512.fits && p512.total_bytes < gdp_wy::MAX_BUDGET_BYTES,
            "H=14 M=512 fits under 240 MiB budget");
    require(p512.work_bytes < p512.row_bytes,
            "super-chunk WY workspace smaller than Arm A Row cache at M=512");
    std::printf("INFO: H=14 M=512 budget host=%.2f MiB dev=%.2f MiB total=%.2f MiB "
                "(ArmB_work=%.2f MiB vs ArmA_rows=%.2f MiB)\n",
                p512.host_bytes / 1048576.0, p512.device_bytes / 1048576.0,
                p512.total_bytes / 1048576.0, p512.work_bytes / 1048576.0,
                p512.row_bytes / 1048576.0);

    auto p_over = gdp_wy::plan_bench_budget(40, 512, flush64);
    require(!p_over.fits, "H=40 M=512 rejected before alloc (>240 MiB)");
    auto p_ovf = gdp_wy::plan_bench_budget(14, 512, std::numeric_limits<size_t>::max() - 8);
    require(!p_ovf.fits, "overflowing flush_bytes rejected");
    require(!gdp_wy::plan_bench_budget(0, 64, 0).fits, "H=0 rejected");
    require(!gdp_wy::plan_bench_budget(41, 64, 0).fits, "H=41 rejected");
    require(!gdp_wy::plan_bench_budget(14, 0, 0).fits, "M=0 rejected");
    require(!gdp_wy::plan_bench_budget(14, 4097, 0).fits, "M=4097 rejected");

    uint32_t v = 999u;
    require(gdp_wy::parse_u32_strict("0", v) && v == 0u, "parse 0");
    require(gdp_wy::parse_u32_strict("14", v) && v == 14u, "parse 14");
    require(gdp_wy::parse_u32_strict("4294967295", v) && v == 4294967295u, "parse u32 max");
    const char* const bad_cli[] = {nullptr, "", " 1", "1 ", "+1", "-1", "0x10", "12x",
                                   "4294967296", "99999999999999999999", "1.0"};
    for (const char* bad : bad_cli) {
        require(!gdp_wy::parse_u32_strict(bad, v), "reject malformed CLI uint32");
    }

    std::printf("PASS: poison words, budget planner, and strict CLI parser\n");
}

} // namespace

int main() {
    test_match_gdp_m4_oracle();
    test_block_inversion_residual();
    test_wy_parity_matrix();
    test_fail_closed_errors();
    test_wy_decay_log1p_sweep();
    test_poison_budget_and_cli();
    std::printf("ALL PASSED (%d checks)\n", g_checks);
    return 0;
}
