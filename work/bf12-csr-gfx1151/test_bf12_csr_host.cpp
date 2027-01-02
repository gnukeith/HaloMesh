// Host verification suite for BF12+CSR spec (g++ and clang++: -std=c++20 -O2 -Wall -Wextra -Werror).
// Tests: exhaustive 65536 patterns, M=1..4 vs raw vs 4xM1 bit parity over distributions,
// tree/subnormal witnesses, nonfinite flags, 18 malformed-container negative controls.
#include "bf12_csr_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace bf12_csr;

namespace {

struct Harness {
    int checks = 0;
    int fails = 0;
    void check(bool ok, const char *name) {
        ++checks;
        if (!ok) {
            ++fails;
            std::printf("FAIL %s\n", name);
        }
    }
};

uint64_t sm64(uint64_t &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}
double u01(uint64_t &s) {
    return double(sm64(s) >> 11) * (1.0 / 9007199254740992.0); // [0,1)
}
uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = f32_bits(f);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
float gauss_f(float std, uint64_t &s) {
    const double u1 = std::max(u01(s), 1e-12);
    const double u2 = u01(s);
    return static_cast<float>(std * std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.28318530717958647692 * u2));
}

std::vector<uint16_t> gen_dist(const std::string &dist, uint32_t N, uint32_t K, uint64_t seed) {
    const size_t n = size_t(N) * size_t(K);
    std::vector<uint16_t> w(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        if (dist == "gaussian_0.02") {
            w[i] = f32_to_bf16_rne(gauss_f(0.02f, s));
        } else if (dist == "laplace_0.03") {
            const double scale = 0.03 / std::sqrt(2.0);
            const double u = u01(s);
            const double e = -scale * std::log(1.0 - u);
            const float v = static_cast<float>((sm64(s) & 1ull) ? -e : e);
            w[i] = f32_to_bf16_rne(v);
        } else if (dist == "zero_infl_5pct") {
            if (u01(s) < 0.05) w[i] = (sm64(s) & 1ull) ? 0x8000u : 0x0000u;
            else w[i] = f32_to_bf16_rne(gauss_f(0.02f, s));
        } else if (dist == "extreme_outliers") {
            if (u01(s) < 0.02) {
                const uint32_t r = static_cast<uint32_t>(sm64(s));
                const uint32_t sign = (r >> 31) & 1u;
                const uint32_t exp = 180u + (r % 41u); // 2^53 .. 2^93 (finite, F32-sum safe)
                const uint32_t mant = (r >> 8) & 0x7Fu;
                w[i] = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
            } else {
                w[i] = f32_to_bf16_rne(gauss_f(0.02f, s));
            }
        } else if (dist == "subnormals") {
            const uint32_t r = static_cast<uint32_t>(sm64(s));
            const uint32_t mant = 1u + (r % 127u);
            const uint32_t sign = (r >> 31) & 1u;
            w[i] = static_cast<uint16_t>((sign << 15) | mant);
        } else if (dist == "subnormal_mix") {
            if (u01(s) < 0.20) {
                const uint32_t r = static_cast<uint32_t>(sm64(s));
                w[i] = static_cast<uint16_t>(((r >> 31) << 15) | (1u + (r % 127u)));
            } else {
                w[i] = f32_to_bf16_rne(gauss_f(0.02f, s));
            }
        } else if (dist == "subnormal_csr") {
            // 2% exp0 subnormals + 98% uniform exps 1..30: top-15 LUT = exps 1..15, so
            // every subnormal + exp16..30 (~51% of weights) lands in per-row CSR.
            const uint32_t r = static_cast<uint32_t>(sm64(s));
            if (u01(s) < 0.02) {
                w[i] = static_cast<uint16_t>(((r >> 31) << 15) | (1u + (r % 127u)));
            } else {
                const uint32_t exp = 1u + (r % 30u);
                const uint32_t mant = (r >> 8) & 0x7Fu;
                const uint32_t sign = (r >> 31) & 1u;
                w[i] = static_cast<uint16_t>((sign << 15) | (exp << 7) | mant);
            }
        } else if (dist == "signed_zero") {
            w[i] = (sm64(s) & 1ull) ? 0x8000u : 0x0000u;
        } else {
            w[i] = 0u;
        }
    }
    return w;
}

uint32_t diff_u16(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) ++d;
    return d;
}
uint32_t diff_f32(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_bits(a[i]) != f32_bits(b[i])) ++d;
    return d;
}

void test_exhaustive(Harness &h) {
    // 128 x 512 = 65536 weights = every BF16 bit pattern exactly once.
    const uint32_t N = 128u, K = 512u;
    std::vector<uint16_t> w(size_t(N) * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<uint16_t>(i);
    EncodeStats st{};
    const std::vector<uint8_t> c = encode(w.data(), N, K, &st);
    View v{};
    const uint32_t verr = validate_container(c.data(), c.size(), &v);
    std::vector<uint16_t> dec(size_t(N) * K, 0u);
    const uint32_t derr = decode_container(c.data(), c.size(), dec.data(), dec.size());
    const uint32_t d = diff_u16(w, dec);
    h.check(verr == kValOk, "exhaustive.validate");
    h.check(derr == kValOk, "exhaustive.decode_err");
    h.check(v.n_rows == N && v.k_cols == K && v.nnz == st.nnz, "exhaustive.view_dims");
    h.check(d == 0u, "exhaustive.bitdiff_0");
    // Also decode via row API to exercise CSR row patch path.
    std::vector<uint16_t> row(K);
    uint32_t row_diff = 0u;
    for (uint32_t r = 0u; r < N; ++r) {
        decode_row(v, r, row.data());
        for (uint32_t k = 0u; k < K; ++k)
            if (row[k] != static_cast<uint16_t>(r * K + k)) ++row_diff;
    }
    h.check(row_diff == 0u, "exhaustive.row_bitdiff_0");
    std::printf("EXHAUSTIVE patterns=65536 diffs=%u row_diffs=%u nnz=%u outlier_frac=%.4f "
                "bits_per_weight=%.3f bytes=%llu\n",
                d, row_diff, st.nnz, double(st.outlier_weights) / double(uint64_t(N) * K),
                st.bits_per_weight, (unsigned long long)st.total_bytes);
}

void test_distribution(Harness &h, const std::string &dist, uint32_t N, uint32_t K, uint64_t seed) {
    const std::vector<uint16_t> w = gen_dist(dist, N, K, seed);
    const uint32_t T = 4u;
    std::vector<float> x(size_t(T) * K);
    uint64_t xs = seed ^ 0xA5A55A5A12345678ull;
    for (auto &xv : x) xv = gauss_f(1.0f, xs);

    EncodeStats st{};
    const std::vector<uint8_t> c = encode(w.data(), N, K, &st);
    View v{};
    const uint32_t verr = validate_container(c.data(), c.size(), &v);

    std::vector<uint16_t> dec(size_t(N) * K, 0u);
    const uint32_t derr = decode_container(c.data(), c.size(), dec.data(), dec.size());
    const uint32_t dec_diff = diff_u16(w, dec);

    std::vector<float> y_raw(size_t(T) * N, 0.0f);
    std::vector<float> y_pk(size_t(T) * N, 0.0f);
    std::vector<float> y_m1(size_t(T) * N, 0.0f);
    const uint32_t eraw = reference_matmul_raw<4u>(w.data(), x.data(), y_raw.data(), N, K, T);
    const uint32_t epk = reference_matmul_view<4u>(v, x.data(), y_pk.data(), T);
    uint32_t em1 = kErrNone;
    for (uint32_t t = 0u; t < T; ++t) {
        em1 = reference_matmul_view<1u>(v, x.data() + size_t(t) * K,
                                        y_m1.data() + size_t(t) * N, 1u) | em1;
    }
    const uint32_t d_pk_raw = diff_f32(y_pk, y_raw);
    const uint32_t d_pk_m1 = diff_f32(y_pk, y_m1);
    const uint32_t d_raw_m1 = diff_f32(y_raw, y_m1);

    const std::string tag = dist + "_N" + std::to_string(N) + "_K" + std::to_string(K);
    h.check(verr == kValOk, (tag + ".validate").c_str());
    h.check(derr == kValOk && dec_diff == 0u, (tag + ".decode_0").c_str());
    h.check(eraw == kErrNone && epk == kErrNone && em1 == kErrNone, (tag + ".errs_0").c_str());
    h.check(d_pk_raw == 0u, (tag + ".bf12M4_vs_rawM4_0").c_str());
    h.check(d_pk_m1 == 0u, (tag + ".bf12M4_vs_4xM1_0").c_str());
    h.check(d_raw_m1 == 0u, (tag + ".rawM4_vs_4xM1_0").c_str());
    h.check(st.outlier_weights == v.nnz, (tag + ".csr_count").c_str());
    std::printf("DIST %-18s N=%u K=%u bits_w=%.3f outliers=%llu/%.1f%% "
                "bytes=%llu ratio=%.4f diffs(rawM4,4xM1)=%u/%u\n",
                dist.c_str(), N, K, st.bits_per_weight,
                (unsigned long long)st.outlier_weights,
                100.0 * double(st.outlier_weights) / double(uint64_t(N) * K),
                (unsigned long long)st.total_bytes,
                double(st.total_bytes) / double(st.raw_bytes), d_pk_raw, d_pk_m1);
}

void test_m1_to_m4_dispatch(Harness &h) {
    const uint32_t N = 13u, K = 512u;
    const std::vector<uint16_t> w = gen_dist("gaussian_0.02", N, K, 0x7777ull);
    EncodeStats st{};
    const std::vector<uint8_t> c = encode(w.data(), N, K, &st);
    View v{};
    h.check(validate_container(c.data(), c.size(), &v) == kValOk, "dispatch.validate");
    const uint32_t Tmax = 4u;
    std::vector<float> x(size_t(Tmax) * K);
    uint64_t s = 0x12345678ull;
    for (auto &xv : x) xv = gauss_f(1.0f, s);
    for (uint32_t T = 1u; T <= 4u; ++T) {
        std::vector<float> yr(size_t(T) * N), yp(size_t(T) * N);
        uint32_t er = kErrInvalidDim, ep = kErrInvalidDim;
        switch (T) {
            case 1u:
                er = reference_matmul_raw<1u>(w.data(), x.data(), yr.data(), N, K, T);
                ep = reference_matmul_view<1u>(v, x.data(), yp.data(), T);
                break;
            case 2u:
                er = reference_matmul_raw<2u>(w.data(), x.data(), yr.data(), N, K, T);
                ep = reference_matmul_view<2u>(v, x.data(), yp.data(), T);
                break;
            case 3u:
                er = reference_matmul_raw<3u>(w.data(), x.data(), yr.data(), N, K, T);
                ep = reference_matmul_view<3u>(v, x.data(), yp.data(), T);
                break;
            default:
                er = reference_matmul_raw<4u>(w.data(), x.data(), yr.data(), N, K, T);
                ep = reference_matmul_view<4u>(v, x.data(), yp.data(), T);
                break;
        }
        const std::string tag = "dispatch.M" + std::to_string(T);
        h.check(er == kErrNone && ep == kErrNone, (tag + ".errs").c_str());
        h.check(diff_f32(yr, yp) == 0u, (tag + ".diff0").c_str());
    }
}

void test_witnesses(Harness &h) {
    // Tree witness (LD318 contract): canonical 0x3f80000f, subnormal 0x00000001.
    const uint32_t K = 128u;
    std::vector<uint16_t> w(K, 0x3f80u);
    std::vector<float> x(size_t(4u) * K, 0.0f);
    for (uint32_t t = 0u; t < 4u; ++t) {
        x[t * K + 0u] = 1.0f;
        for (uint32_t k = 32u; k < 64u; ++k) x[t * K + k] = std::ldexp(1.0f, -24);
    }
    EncodeStats st{};
    const std::vector<uint8_t> c = encode(w.data(), 1u, K, &st);
    View v{};
    h.check(validate_container(c.data(), c.size(), &v) == kValOk, "witness.tree.validate");
    std::vector<float> yr(4u), yp(4u);
    const uint32_t er = reference_matmul_raw<4u>(w.data(), x.data(), yr.data(), 1u, K, 4u);
    const uint32_t ep = reference_matmul_view<4u>(v, x.data(), yp.data(), 4u);
    h.check(er == kErrNone && ep == kErrNone, "witness.tree.errs");
    h.check(diff_f32(yr, yp) == 0u, "witness.tree.raw_vs_bf12");
    h.check(f32_bits(yr[0]) == 0x3f80000fu, "witness.tree.0x3f80000f");
    std::printf("WITNESS tree=%08x bf12=%08x expected=3f80000f\n",
                f32_bits(yr[0]), f32_bits(yp[0]));

    // Subnormal witness.
    std::fill(w.begin(), w.end(), 0u);
    w[0] = 0x3f80u;
    std::fill(x.begin(), x.end(), 0.0f);
    for (uint32_t t = 0u; t < 4u; ++t) x[t * K + 0u] = std::ldexp(1.0f, -149);
    const std::vector<uint8_t> c2 = encode(w.data(), 1u, K, &st);
    View v2{};
    h.check(validate_container(c2.data(), c2.size(), &v2) == kValOk, "witness.sub.validate");
    std::fill(yr.begin(), yr.end(), 0.0f);
    std::fill(yp.begin(), yp.end(), 0.0f);
    const uint32_t er2 = reference_matmul_raw<4u>(w.data(), x.data(), yr.data(), 1u, K, 4u);
    const uint32_t ep2 = reference_matmul_view<4u>(v2, x.data(), yp.data(), 4u);
    h.check(er2 == kErrNone && ep2 == kErrNone, "witness.sub.errs");
    h.check(diff_f32(yr, yp) == 0u, "witness.sub.raw_vs_bf12");
    h.check(f32_bits(yr[0]) == 0x00000001u, "witness.sub.0x00000001");
    std::printf("WITNESS subnormal=%08x bf12=%08x expected=00000001\n",
                f32_bits(yr[0]), f32_bits(yp[0]));

    // Nonfinite weight flag parity (skip FMA on NaN/Inf weights, flag Weight).
    std::vector<uint16_t> wnf = w;
    wnf[0] = 0x7FC0u; // NaN
    wnf[1] = 0x7F80u; // +Inf
    wnf[2] = 0x3F80u; // 1.0
    std::vector<float> xnf(size_t(4u) * K, 1.0f);
    const std::vector<uint8_t> c3 = encode(wnf.data(), 1u, K, &st);
    View v3{};
    h.check(validate_container(c3.data(), c3.size(), &v3) == kValOk, "witness.nf.validate");
    const uint32_t er3 = reference_matmul_raw<4u>(wnf.data(), xnf.data(), yr.data(), 1u, K, 4u);
    const uint32_t ep3 = reference_matmul_view<4u>(v3, xnf.data(), yp.data(), 4u);
    h.check((er3 & kErrNonFiniteWeight) != 0u, "witness.nf.raw_flag_weight");
    h.check(er3 == ep3, "witness.nf.flags_equal");
    h.check(diff_f32(yr, yp) == 0u, "witness.nf.diff0");
    // Nonfinite input flag parity.
    xnf[5] = std::numeric_limits<float>::infinity();
    const uint32_t er4 = reference_matmul_raw<4u>(wnf.data(), xnf.data(), yr.data(), 1u, K, 4u);
    const uint32_t ep4 = reference_matmul_view<4u>(v3, xnf.data(), yp.data(), 4u);
    h.check((er4 & kErrNonFiniteInput) != 0u, "witness.nf.raw_flag_input");
    h.check(er4 == ep4, "witness.nf.input_flags_equal");
    h.check(diff_f32(yr, yp) == 0u, "witness.nf.input_diff0");
}

void test_negative_controls(Harness &h) {
    const uint32_t N = 16u, K = 512u;
    const std::vector<uint16_t> w = gen_dist("extreme_outliers", N, K, 0xBADF00Dull);
    EncodeStats st{};
    const std::vector<uint8_t> good = encode(w.data(), N, K, &st);
    View gv{};
    h.check(validate_container(good.data(), good.size(), &gv) == kValOk, "neg.good_valid");
    h.check(st.nnz >= 8u && gv.row_ptr[N] == st.nnz, "neg.good_outliers_exist");
    const Layout L = [&]() {
        Layout l{};
        (void)layout_for(N, K, st.nnz, l);
        return l;
    }();

    auto expect_reject = [&](const char *name, uint32_t want_bit,
                             const std::vector<uint8_t> &bad) {
        View v{};
        const uint32_t e = validate_container(bad.data(), bad.size(), &v);
        const bool ok = e != kValOk && (e & want_bit) != 0u && v.n_rows == 0u;
        h.check(ok, name);
        if (!ok)
            std::printf("  negative control %s: e=0x%x want=0x%x v.n_rows=%u\n",
                        name, e, want_bit, v.n_rows);
    };
    std::vector<uint8_t> bad;

    bad = good; put32(bad.data() + 0, kMagic ^ 1u);
    expect_reject("neg.bad_magic", kValMagic, bad);

    bad = good; put16(bad.data() + 4, 2u);
    expect_reject("neg.bad_version", kValVersion, bad);

    bad = good; put16(bad.data() + 6, 1u);
    expect_reject("neg.bad_flags", kValFlags, bad);

    bad = good; bad[100] = 1u;
    expect_reject("neg.nonzero_reserved", kValFlags, bad);

    bad = good; put32(bad.data() + 8, 0u);
    expect_reject("neg.n_rows_zero", kValDims, bad);

    bad = good; put32(bad.data() + 12, 0u);
    expect_reject("neg.k_cols_zero", kValDims, bad);

    bad = good; put32(bad.data() + 12, 300u);
    expect_reject("neg.k_not_mult128", kValDims, bad);

    bad = good; put32(bad.data() + 16, L.k_pad + 128u);
    expect_reject("neg.bad_k_pad", kValDims, bad);

    bad = good; put32(bad.data() + 20, N * K + 1u);
    expect_reject("neg.nnz_too_large", kValLayout, bad);

    bad = good; put32(bad.data() + 40, L.row_ptr_off + 4u);
    expect_reject("neg.bad_row_ptr_off", kValLayout, bad);

    bad = good; put32(bad.data() + 44, L.csr_off + 16u);
    expect_reject("neg.bad_csr_off", kValLayout, bad);

    bad = good; put32(bad.data() + 48, L.sm_off + 64u);
    expect_reject("neg.bad_sm_off", kValLayout, bad);

    bad = good; put32(bad.data() + 52, L.nib_off + 64u);
    expect_reject("neg.bad_nib_off_aligned", kValLayout, bad);

    bad = good; put64(bad.data() + 56, L.total_bytes - 1ull);
    expect_reject("neg.bad_total_bytes", kValLayout, bad);

    bad = good; bad.resize(bad.size() - 1u);
    expect_reject("neg.truncated_tail", kValTruncated, bad);

    bad = good; bad.push_back(0u);
    expect_reject("neg.trailing_byte", kValLayout, bad);

    {
        View v{};
        const uint32_t e = validate_container(good.data(), 64u, &v);
        h.check(e == kValTruncated && v.n_rows == 0u, "neg.truncated_header");
        if (!(e == kValTruncated && v.n_rows == 0u))
            std::printf("  negative control neg.truncated_header: e=0x%x\n", e);
    }

    bad = good; put32(bad.data() + L.row_ptr_off, 1u);
    expect_reject("neg.row_ptr_nonzero_start", kValRowPtr, bad);

    bad = good; put32(bad.data() + L.row_ptr_off + 4u * N, st.nnz - 1u);
    expect_reject("neg.row_ptr_last_mismatch", kValRowPtr, bad);

    // Find a row with a growing then declining pointer: set row_ptr[1] > row_ptr[2].
    bad = good;
    {
        uint32_t rp1 = get32(bad.data() + L.row_ptr_off + 4u);
        uint32_t rp2 = get32(bad.data() + L.row_ptr_off + 8u);
        put32(bad.data() + L.row_ptr_off + 4u, rp2 + 1u);
        (void)rp1;
    }
    expect_reject("neg.row_ptr_non_monotone", kValRowPtr, bad);

    bad = good;
    {
        // Locate a row with at least one CSR entry and push its col to K (out of range).
        bool found = false;
        for (uint32_t r = 0u; r < N && !found; ++r) {
            const uint32_t b = get32(good.data() + L.row_ptr_off + 4u * r);
            const uint32_t e = get32(good.data() + L.row_ptr_off + 4u * (r + 1u));
            if (e > b) {
                const uint32_t ent = get32(good.data() + L.csr_off + 4u * b);
                put32(bad.data() + L.csr_off + 4u * b, (ent & 0xFFFF0000u) | K);
                found = true;
            }
        }
        h.check(found, "neg.csr_col_oob_found_row");
        expect_reject("neg.csr_col_oob", kValCsrCol, bad);
    }

    bad = good;
    {
        bool found = false;
        for (uint32_t r = 0u; r < N && !found; ++r) {
            const uint32_t b = get32(good.data() + L.row_ptr_off + 4u * r);
            const uint32_t e = get32(good.data() + L.row_ptr_off + 4u * (r + 1u));
            if (e >= b + 2u) {
                const uint32_t ent0 = get32(good.data() + L.csr_off + 4u * b);
                const uint32_t ent1 = get32(good.data() + L.csr_off + 4u * (b + 1u));
                put32(bad.data() + L.csr_off + 4u * (b + 1u),
                      (ent1 & 0xFFFF0000u) | (ent0 & 0xFFFFu)); // duplicate col
                found = true;
            }
        }
        h.check(found, "neg.csr_order_found_row");
        expect_reject("neg.csr_col_duplicate_order", kValCsrOrder, bad);
    }

    // Extra: declared K=k_pad=256 with original row_ptr/CSR (col<K still, but total bytes
    // no longer match canonical layout -> truncated/layout fail closed).
    bad = good;
    put32(bad.data() + 12, 256u);
    put32(bad.data() + 16, 256u);
    {
        View v{};
        const uint32_t e = validate_container(bad.data(), bad.size(), &v);
        h.check(e != kValOk && v.n_rows == 0u, "neg.dim_shrink_layout_mismatch");
    }
}

} // namespace

int main() {
    Harness h;
    test_exhaustive(h);
    const char *dists[] = {"gaussian_0.02", "laplace_0.03", "zero_infl_5pct",
                           "extreme_outliers", "subnormals", "subnormal_mix",
                           "subnormal_csr", "signed_zero"};
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    for (const char *d : dists) {
        test_distribution(h, d, 37u, 1024u, seed);
        seed += 0x100000001B3ull;
    }
    test_distribution(h, "gaussian_0.02", 19u, 5632u, 0x5632563256325632ull);
    test_distribution(h, "laplace_0.03", 11u, 128u, 0x128128128128128ull);
    test_m1_to_m4_dispatch(h);
    test_witnesses(h);
    test_negative_controls(h);
    std::printf("HOST_TEST checks=%d fails=%d verdict=%s\n", h.checks, h.fails,
                h.fails == 0 ? "PASS" : "FAIL");
    return h.fails == 0 ? 0 : 1;
}
