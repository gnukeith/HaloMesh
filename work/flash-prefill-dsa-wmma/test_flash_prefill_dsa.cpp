// LD-DEC29 host verification for flash_prefill_dsa_spec.hpp (no GPU).
#include "flash_prefill_dsa_spec.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace fpdsa;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "TEST_FAIL: %s\n", what);
        ++g_fail;
    }
}

template <class Row>
const char* fmt_name() {
    if constexpr (Row::blocks == 0) return "F16";
    else if constexpr (Row::blocks == 256) return "FP8-row";
    else return "FP8-block";
}

// Independent float->half RNE via compiler _Float16 conversion.
uint16_t ref_f16_bits(float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t b;
    std::memcpy(&b, &h, sizeof b);
    return b;
}

bool bits_match(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (bits(a[i]) != bits(b[i])) return false;
    return true;
}

// Independent e4m3 -> float via ldexpf.
float ref_e4m3(uint8_t x) {
    const int sgn = (x & 0x80u) ? -1 : 1;
    const int e = (x >> 3) & 15;
    const int m = x & 7;
    if (e == 15 && m == 7) return NAN;
    if (e == 0) return float(sgn) * std::ldexp(float(m), -9);
    return float(sgn) * std::ldexp(1.0f + float(m) / 8.0f, e - 7);
}

void test_conversions() {
    // Exhaustive half patterns.
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t bits16 = uint16_t(h);
        const float got = half(bits16);
        const _Float16 hv = __builtin_bit_cast(_Float16, bits16);
        const float ref = float(hv);
        if ((h & 0x7c00u) == 0x7c00u && (h & 0x3ffu) != 0u) {
            if (!(std::isnan(got) && std::isnan(ref))) {
                std::fprintf(stderr, "half NaN mismatch h=0x%04x\n", h);
                ++g_fail;
                break;
            }
        } else if (bits(got) != bits(ref)) {
            std::fprintf(stderr, "half mismatch h=0x%04x got=0x%08x ref=0x%08x\n",
                         h, bits(got), bits(ref));
            ++g_fail;
            break;
        }
    }
    // Exhaustive e4m3 patterns.
    for (uint32_t x = 0; x < 256u; ++x) {
        const float got = e4m3(uint8_t(x));
        const float ref = ref_e4m3(uint8_t(x));
        if (std::isnan(ref)) {
            if (!std::isnan(got)) { check(false, "e4m3 NaN"); break; }
        } else if (bits(got) != bits(ref)) {
            std::fprintf(stderr, "e4m3 mismatch x=0x%02x got=%g ref=%g\n", x, got, ref);
            ++g_fail;
            break;
        }
    }
    // f32 -> f16 RNE: ties, subnormals, overflow, random.
    uint32_t s = 0x12345678u;
    int f16_diffs = 0;
    for (int i = 0; i < 200000; ++i) {
        const uint32_t u = lcg(s);
        float f;
        if ((i & 15) == 0) {
            // Values in the f16 subnormal/overflow boundary neighborhoods.
            const int k = int(lcg(s) % 64) - 40;
            f = std::ldexp(float(int(lcg(s) >> 16) - 32768), k - 10);
        } else {
            f = as_float(u);
        }
        if (!std::isfinite(f)) continue;
        const uint16_t got = f32_to_f16_bits(f);
        const uint16_t ref = ref_f16_bits(f);
        if (got != ref) {
            if (f16_diffs < 5)
                std::fprintf(stderr, "f16 rne mismatch f=%g (0x%08x) got=0x%04x ref=0x%04x\n",
                             f, bits(f), got, ref);
            ++f16_diffs;
        }
    }
    check(f16_diffs == 0, "f32_to_f16_bits RNE matches _Float16");
    check(f32_to_f16_bits(INFINITY) == 0x7c00u, "f16 +inf");
    check(f32_to_f16_bits(-INFINITY) == 0xfc00u, "f16 -inf");
    check(f32_to_f16_bits(65504.0f) == 0x7bffu, "f16 max");
    check(f32_to_f16_bits(65520.0f) == 0x7c00u, "f16 overflow rounds inf");
    check(f32_to_f16_bits(std::ldexp(1.0f, -24)) == 0x0001u, "f16 min subnormal");
    check(f32_to_f16_bits(std::ldexp(3.0f, -25)) == 0x0002u, "f16 subnormal tie to even");
    check(f32_to_f16_bits(std::ldexp(1.0f, -26)) == 0x0000u, "f16 underflow to +0");
}

void test_exp() {
    check(splitk_exp(0.0f) == 1.0f, "exp(0)=1");
    check(splitk_exp(-0.0f) == 1.0f, "exp(-0)=1");
    check(splitk_exp(-INFINITY) == 0.0f, "exp(-inf)=0");
    check(std::isnan(splitk_exp(NAN)), "exp(NaN)=NaN");
    check(splitk_exp(1.0f) == 1.0f, "exp(positive)=1");
    check(splitk_exp(-104.5f) == 0.0f, "exp(-104.5)=0");
    uint32_t s = 999u;
    double max_rel = 0.0;
    int max_ulp = 0;
    for (int i = 0; i < 100000; ++i) {
        const float x = -float(lcg(s) & 0x7fffffu) * (104.0f / 8388608.0f);
        if (x == 0.0f) continue;
        const float got = splitk_exp(x);
        const double ref = std::exp(double(x));
        if (ref > 1e-37) {
            max_rel = std::max(max_rel, std::fabs(double(got) - ref) / ref);
        }
        if (got > 1e-37f) {
            const int32_t ulp = std::abs(int32_t(bits(got)) - int32_t(bits(float(ref))));
            max_ulp = std::max(max_ulp, ulp);
        }
    }
    check(max_rel < 5e-7, "splitk_exp rel < 5e-7");
    // -2^-25 boundary and next-below.
    check(splitk_exp(-0x1p-25f) == 1.0f, "exp(-2^-25)=1");
    check(splitk_exp(-0x1p-26f) == 1.0f, "exp(-2^-26)=1");
    check(splitk_exp(-0x1p-24f) < 1.0f, "exp(-2^-24)<1");
    std::printf("CAL_EXP max_rel=%.3e max_ulp=%d\n", max_rel, max_ulp);
}

void test_dpp() {
    float p[16];
    for (int i = 0; i < 16; ++i) p[i] = float(i + 1) * 0.25f;
    float o[16];
    dpp_reduce16_add(p, o);
    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) sum += p[i];
    bool same = true;
    for (int i = 0; i < 16; ++i) same = same && (bits(o[i]) == bits(o[0]));
    check(same, "dpp add uniform");
    check(std::fabs(o[0] - sum) == 0.0f, "dpp add sum");
    dpp_reduce16_max(p, o);
    same = true;
    for (int i = 0; i < 16; ++i) same = same && (bits(o[i]) == bits(o[0]));
    check(same && o[0] == 4.0f, "dpp max uniform");
    // Non-associative addition: exact tree order matches manual 4-step.
    float q[16];
    for (int i = 0; i < 16; ++i) q[i] = float(i + 1) * 0.1f;
    float t1[16], t2[16], t3[16], t4[16];
    for (int n = 0; n < 16; ++n) t1[n] = q[(n - 8) & 15] + q[n];
    for (int n = 0; n < 16; ++n) t2[n] = t1[n ^ 1] + t1[n];
    for (int n = 0; n < 16; ++n) t3[n] = t2[n ^ 2] + t2[n];
    for (int n = 0; n < 16; ++n) t4[n] = t3[(n - 4) & 15] + t3[n];
    dpp_reduce16_add(q, o);
    check(bits(o[0]) == bits(t4[0]), "dpp add tree order");
}

template <class Row>
void compare_outputs(const char* label, const std::vector<float>& got,
                     const std::vector<float>& ref, double tol) {
    if (got.size() != ref.size()) { check(false, label); return; }
    double m = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::isnan(got[i]) || std::isnan(ref[i])) {
            if (std::isnan(got[i]) != std::isnan(ref[i])) {
                std::fprintf(stderr, "%s NaN mismatch at %zu got=%g ref=%g\n",
                             label, i, got[i], ref[i]);
                ++g_fail;
                return;
            }
            continue;
        }
        m = std::max(m, std::fabs(double(got[i]) - double(ref[i])));
    }
    if (m > tol) {
        std::fprintf(stderr, "%s max_abs=%.3e > tol=%.1e\n", label, m, tol);
        ++g_fail;
    }
}

template <class Row>
void test_family(const char* fmt) {
    const int rows = 512;
    std::vector<Row> kv(rows);
    fill_kv<Row>(kv, 173u);
    for (int mode = 0; mode < 2; ++mode) {
        const bool shared = mode == 1;
        for (int M : {1, 4, 16}) {
            for (int n : {1, 7, 16, 33, 256}) {
                if (n == 256 && M == 16) continue;
                std::vector<float> q(size_t(M) * H * D);
                fill_q(q, 1000u + uint32_t(M * 31 + n));
                std::vector<int> idx;
                fill_indices(idx, M, n, rows, shared, 2000u + uint32_t(n + M));
                std::vector<float> out_a(size_t(M) * H * D, 0.0f);
                std::vector<float> out_b(size_t(M) * H * D, 0.0f);
                std::vector<float> out_s(size_t(M) * H * D, 0.0f);
                const unsigned ea = arm_a_emu<Row>(q.data(), kv.data(), rows, idx.data(),
                                                   M, n, shared, out_a.data());
                const unsigned eb = wmma_prefill_emu<Row>(q.data(), kv.data(), rows, idx.data(),
                                                          M, n, shared, 1, nullptr, out_b.data());
                const unsigned es = serial_ref_fp32<Row>(q.data(), kv.data(), rows, idx.data(),
                                                         M, n, shared, out_s.data());
                check(ea == ok, "arm_a err ok");
                check(eb == ok, "arm_b err ok");
                check(es == ok, "serial fp32 err ok");
                char lab[128];
                std::snprintf(lab, sizeof lab, "%s %s M=%d n=%d A-vs-serial",
                              fmt, shared ? "tile" : "row", M, n);
                compare_outputs<Row>(lab, out_a, out_s, 5e-6);
                std::snprintf(lab, sizeof lab, "%s %s M=%d n=%d B-vs-serial",
                              fmt, shared ? "tile" : "row", M, n);
                compare_outputs<Row>(lab, out_b, out_s, 5e-4);
                std::snprintf(lab, sizeof lab, "%s %s M=%d n=%d B-vs-A",
                              fmt, shared ? "tile" : "row", M, n);
                compare_outputs<Row>(lab, out_b, out_a, 5e-4);
                if (M <= 4 && n <= 64) {
                    std::vector<double> out64(size_t(M) * H * D);
                    const unsigned e64 = serial_ref_fp64<Row>(
                        q.data(), kv.data(), rows, idx.data(), M, n, shared, out64.data());
                    check(e64 == ok, "serial fp64 err ok");
                    const double ma = max_abs_f64(out_a, out64);
                    const double mb = max_abs_f64(out_b, out64);
                    if (ma > 2e-5 || mb > 1e-3) {
                        std::fprintf(stderr, "%s %s M=%d n=%d fp64 errs A=%.2e B=%.2e\n",
                                     fmt, shared ? "tile" : "row", M, n, ma, mb);
                        ++g_fail;
                    }
                }
            }
        }
    }
    // Long K=2048 single token sanity (A vs serial fp32, B vs A).
    {
        const int M = 2, n = K;
        std::vector<Row> kvb(2088);
        fill_kv<Row>(kvb, 174u);
        std::vector<float> q(size_t(M) * H * D), oa(size_t(M) * H * D), ob(size_t(M) * H * D),
            os(size_t(M) * H * D);
        fill_q(q, 77u);
        std::vector<int> idx;
        fill_indices(idx, M, n, 2088, false, 88u);
        const unsigned ea = arm_a_emu<Row>(q.data(), kvb.data(), 2088, idx.data(), M, n, false, oa.data());
        const unsigned eb = wmma_prefill_emu<Row>(q.data(), kvb.data(), 2088, idx.data(), M, n, false, 1, nullptr, ob.data());
        const unsigned es = serial_ref_fp32<Row>(q.data(), kvb.data(), 2088, idx.data(), M, n, false, os.data());
        check(ea == ok && eb == ok && es == ok, "K=2048 err ok");
        char lab[128];
        std::snprintf(lab, sizeof lab, "%s K=2048 A-vs-serial", fmt);
        compare_outputs<Row>(lab, oa, os, 5e-6);
        std::snprintf(lab, sizeof lab, "%s K=2048 B-vs-A", fmt);
        compare_outputs<Row>(lab, ob, oa, 5e-4);
        std::printf("CAL_K2048 fmt=%s max_A_serial=%.3e max_B_A=%.3e fnv_A=%016llx fnv_B=%016llx\n",
                    fmt, max_abs_f32(oa, os), max_abs_f32(ob, oa),
                    (unsigned long long)fnv64(oa.data(), oa.size() * 4),
                    (unsigned long long)fnv64(ob.data(), ob.size() * 4));
    }
    // Split-K emu: S=4 matches S=1; empty splits allowed.
    {
        const int M = 5, n = 300;
        std::vector<float> q(size_t(M) * H * D), o1(size_t(M) * H * D), o4(size_t(M) * H * D);
        fill_q(q, 4242u);
        std::vector<int> idx;
        fill_indices(idx, M, n, 512, false, 4243u, true);
        std::vector<State> states(size_t(4) * M * H);
        const unsigned e1 = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, n, false, 1, nullptr, o1.data());
        const unsigned e4 = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, n, false, 4, states.data(), o4.data());
        check(e1 == ok && e4 == ok, "split err ok");
        char lab[128];
        std::snprintf(lab, sizeof lab, "%s split4-vs-1", fmt);
        compare_outputs<Row>(lab, o4, o1, 2e-4);
        // S=7 on n=17 -> 2 blocks: 5 empty splits, must still be valid.
        std::vector<State> st7(size_t(7) * M * H);
        fill_indices(idx, M, 17, 512, true, 99u, false);
        const unsigned e7 = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, 17, true, 7, st7.data(), o4.data());
        check(e7 == ok, "split7 empty splits ok");
    }
    // Determinism.
    {
        const int M = 3, n = 128;
        std::vector<float> q(size_t(M) * H * D), o1(size_t(M) * H * D), o2(size_t(M) * H * D);
        fill_q(q, 55u);
        std::vector<int> idx;
        fill_indices(idx, M, n, 512, false, 56u);
        const unsigned e1 = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, n, false, 1, nullptr, o1.data());
        const unsigned e2 = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, n, false, 1, nullptr, o2.data());
        check(e1 == ok && e2 == ok && bits_match(o1, o2), "deterministic repeat");
    }
    // Sharp peak: output must equal row0 V = 1+((d+3)%7).
    {
        const int M = 2;
        std::vector<float> q;
        std::vector<Row> kvp;
        std::vector<int> idx;
        make_sharp_peak<Row>(q, kvp, idx, M, 8);
        std::vector<float> oa(size_t(M) * H * D), ob(size_t(M) * H * D), os(size_t(M) * H * D);
        const unsigned ea = arm_a_emu<Row>(q.data(), kvp.data(), 8, idx.data(), M, K, false, oa.data());
        const unsigned eb = wmma_prefill_emu<Row>(q.data(), kvp.data(), 8, idx.data(), M, K, false, 1, nullptr, ob.data());
        const unsigned es = serial_ref_fp32<Row>(q.data(), kvp.data(), 8, idx.data(), M, K, false, os.data());
        check(ea == ok && eb == ok && es == ok, "sharp err ok");
        double max_exp = 0.0;
        for (int m = 0; m < M; ++m)
            for (int h = 0; h < H; ++h)
                for (int d = 0; d < D; ++d) {
                    const float want = float(1 + ((d + 3) % 7));
                    const size_t i = (size_t(m) * H + h) * D + d;
                    max_exp = std::max(max_exp, std::fabs(double(ob[i]) - want));
                    if (!(std::fabs(double(oa[i]) - want) < 1e-4) ||
                        !(std::fabs(double(ob[i]) - want) < 1e-4) ||
                        !(std::fabs(double(os[i]) - want) < 1e-4)) {
                        std::fprintf(stderr, "%s sharp mismatch m=%d h=%d d=%d A=%g B=%g S=%g\n",
                                     fmt, m, h, d, oa[i], ob[i], os[i]);
                        ++g_fail;
                        m = M; h = H; d = D;
                    }
                }
        std::printf("CAL_SHARP fmt=%s max_abs_B_vs_V=%.3e\n", fmt, max_exp);
    }
    // Tails: n not multiple of 16, padded -1 inside list.
    {
        const int M = 4, n = 37;
        std::vector<float> q(size_t(M) * H * D), oa(size_t(M) * H * D), ob(size_t(M) * H * D);
        fill_q(q, 321u);
        std::vector<int> idx;
        fill_indices(idx, M, n, 512, false, 322u, true);
        const unsigned ea = arm_a_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, n, false, oa.data());
        const unsigned eb = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, n, false, 1, nullptr, ob.data());
        check(ea == ok && eb == ok, "tail err ok");
        char lab[128];
        std::snprintf(lab, sizeof lab, "%s tail B-vs-A", fmt);
        compare_outputs<Row>(lab, ob, oa, 5e-4);
    }
    // Negative controls.
    {
        const int M = 2, n = 16;
        std::vector<float> q(size_t(M) * H * D), oa(size_t(M) * H * D), ob(size_t(M) * H * D);
        fill_q(q, 11u);
        std::vector<int> idx;
        fill_indices(idx, M, n, 512, false, 12u);
        auto run = [&](const std::vector<float>& qq, const std::vector<Row>& kvv,
                       const std::vector<int>& ii, int nn, unsigned& ea, unsigned& eb) {
            ea = arm_a_emu<Row>(qq.data(), kvv.data(), 512, ii.data(), M, nn, false, oa.data());
            eb = wmma_prefill_emu<Row>(qq.data(), kvv.data(), 512, ii.data(), M, nn, false, 1, nullptr, ob.data());
        };
        // OOB idx = rows and < -1.
        for (int badv : {512, -2}) {
            auto ii = idx;
            ii[3] = badv;
            unsigned ea, eb;
            run(q, kv, ii, n, ea, eb);
            check((ea & invalid) != 0, "OOB idx arm_a invalid");
            check((eb & invalid) != 0, "OOB idx arm_b invalid");
        }
        // Empty: n=0 and all -1.
        unsigned ea, eb;
        run(q, kv, idx, 0, ea, eb);
        check(ea == empty && eb == empty, "n=0 empty");
        auto ei = idx;
        for (auto& v : ei) v = -1;
        run(q, kv, ei, n, ea, eb);
        check(ea == empty && eb == empty, "all -1 empty");
        // Q NaN.
        auto qn = q;
        qn[0] = NAN;
        run(qn, kv, idx, n, ea, eb);
        check((ea & nonfinite) != 0 && (eb & nonfinite) != 0, "Q NaN nonfinite");
        // Duplicates legal (same token counted twice).
        auto dup = idx;
        dup[0] = dup[1];
        std::vector<float> oa2(size_t(M) * H * D), ob2(size_t(M) * H * D), os2(size_t(M) * H * D);
        unsigned ea2 = arm_a_emu<Row>(q.data(), kv.data(), 512, dup.data(), M, n, false, oa2.data());
        unsigned eb2 = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, dup.data(), M, n, false, 1, nullptr, ob2.data());
        unsigned es2 = serial_ref_fp32<Row>(q.data(), kv.data(), 512, dup.data(), M, n, false, os2.data());
        check(ea2 == ok && eb2 == ok && es2 == ok, "duplicate idx ok");
        compare_outputs<Row>("dup B-vs-A", ob2, oa2, 5e-4);
        // n > K invalid.
        ea = arm_a_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, K + 1, false, oa.data());
        eb = wmma_prefill_emu<Row>(q.data(), kv.data(), 512, idx.data(), M, K + 1, false, 1, nullptr, ob.data());
        check(ea == invalid && eb == invalid, "n>K invalid");
    }
    // Special value propagation: F16 Inf K/V; FP8 bad scales/e4m3 NaN.
    {
        const int M = 1, n = 16;
        std::vector<float> q(size_t(M) * H * D), oa(size_t(M) * H * D), ob(size_t(M) * H * D);
        fill_q(q, 700u);
        std::vector<int> idx;
        fill_indices(idx, M, n, 512, false, 701u);
        auto run = [&](const std::vector<Row>& kvv, unsigned& ea, unsigned& eb) {
            ea = arm_a_emu<Row>(q.data(), kvv.data(), 512, idx.data(), M, n, false, oa.data());
            eb = wmma_prefill_emu<Row>(q.data(), kvv.data(), 512, idx.data(), M, n, false, 1, nullptr, ob.data());
        };
        unsigned ea, eb;
        const int hit = idx[2];
        if constexpr (Row::blocks == 0) {
            auto kvi = kv;
            kvi[hit].data[3] = 0x7c00u;  // +Inf K on a selected row
            run(kvi, ea, eb);
            check((ea & nonfinite) && (eb & nonfinite), "F16 K Inf nonfinite");
            auto kvv = kv;
            kvv[hit].data[D + 3] = 0x7c00u;  // +Inf V
            run(kvv, ea, eb);
            check((ea & nonfinite) && (eb & nonfinite), "F16 V Inf nonfinite");
        } else {
            const float bad_scales[] = {0.0f, -1.0f, INFINITY, NAN};
            for (float bs : bad_scales) {
                auto kvk = kv;
                kvk[hit].scale[0] = bs;
                run(kvk, ea, eb);
                check((ea & nonfinite) && (eb & nonfinite), "FP8 bad K scale nonfinite");
                auto kvv = kv;
                kvv[hit].scale[Row::blocks - 1] = bs;
                run(kvv, ea, eb);
                check((ea & nonfinite) && (eb & nonfinite), "FP8 bad V scale nonfinite");
            }
            auto kvn = kv;
            kvn[hit].data[0] = 0x7fu;  // e4m3 NaN
            run(kvn, ea, eb);
            check((ea & nonfinite) && (eb & nonfinite), "FP8 e4m3 NaN nonfinite");
        }
    }
}

void test_merge_states() {
    // Direct splitk_join/combine identity: merging two identical half blocks
    // equals one block path approximately; empty state is identity.
    Stats a{neg_inf, 0.0f};
    Stats b{-1.0f, 2.0f};
    const Factors f0 = splitk_join(a, Stats{neg_inf, 0.0f});
    check(f0.old == 1.0f && f0.next == 0.0f, "join empty identity");
    const Factors f1 = splitk_join(a, b);
    check(f1.old == 0.0f && f1.next == 1.0f && a.sum == 2.0f && a.max == -1.0f,
          "join first");
    Stats c{-2.0f, 1.0f};
    const Factors f2 = splitk_join(a, c);
    check(f2.old == 1.0f && f2.next > 0.0f && f2.next < 1.0f &&
              fabsf(a.sum - add(2.0f, f2.next)) < 1e-6f,
          "join rescale");
    // Left fold order determinism is covered by split4-vs-1 in family tests.
}

}  // namespace

int main() {
    test_conversions();
    test_exp();
    test_dpp();
    test_merge_states();
    test_family<F16>("F16");
    test_family<FP8<256>>("FP8-row");
    test_family<FP8<128>>("FP8-block");
    if (g_fail == 0) {
        std::printf("HOST_TESTS_PASS\n");
        return 0;
    }
    std::printf("HOST_TESTS_FAIL count=%d\n", g_fail);
    return 1;
}
