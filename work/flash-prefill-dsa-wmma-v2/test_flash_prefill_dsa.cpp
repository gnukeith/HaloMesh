// LD-DEC29 host verification for flash_prefill_dsa_spec.hpp (no GPU).
#include "flash_prefill_dsa_spec.hpp"
#include "flash_prefill_dsa_gate.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace fpdsa;
using namespace fpdsa_gate;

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
void test_positive_gate_trials(const char* fmt) {
    const int rows = kKvRows, M = 16, n = K;
    std::vector<Row> kv(rows);
    fill_kv<Row>(kv, 0x1000u);
    // Old bench fixture order: sharp specials overwrite rows 0..7 before timing.
    {
        std::vector<float> sq(size_t(16) * H * D);
        std::vector<int> si(size_t(16) * K);
        make_sharp_peak_ptr<Row>(sq.data(), kv.data(), si.data(), 16, 8);
    }
    std::vector<float> q(size_t(M) * H * D);
    fill_q(q, 0x3000u + uint32_t(M * 17));
    std::vector<int> idx;
    fill_indices(idx, M, n, rows, false, 0x4000u + uint32_t(M * 13));
    const size_t qn = size_t(M) * H * D;
    std::vector<float> out_a(qn), out_b1(qn), out_b4(qn);
    std::vector<State> states(size_t(kMaxS) * M * H);
    const unsigned ea = arm_a_emu<Row>(q.data(), kv.data(), rows, idx.data(), M, n,
                                       false, out_a.data());
    const unsigned eb1 = wmma_prefill_emu<Row>(q.data(), kv.data(), rows, idx.data(),
                                               M, n, false, 1, nullptr, out_b1.data());
    const unsigned eb4 = wmma_prefill_emu<Row>(q.data(), kv.data(), rows, idx.data(),
                                               M, n, false, kMaxS, states.data(),
                                               out_b4.data());
    check(ea == ok && eb1 == ok && eb4 == ok, "trial emu ok");
    std::vector<double> ref64(size_t(H) * D);
    const unsigned e64 = serial_ref_fp64<Row>(q.data(), kv.data(), rows, idx.data(),
                                              1, n, false, ref64.data());
    check(e64 == ok, "trial fp64 ref ok");

    PosParity base;
    base.err_a = base.err_b1 = base.err_b4 = 0u;
    base.spot_tokens = M;
    base.emu_ok = true;
    base.emu_cmp_ok = true;
    base.state_required = true;
    base.states = validate_states(states.data(), kMaxS, M, kPoisonState);
    base.fp64_checked = true;
    base.fp64_ok = true;
    double mx64 = 0.0;
    for (int i = 0; i < H * D; ++i)
        mx64 = std::max(mx64, std::fabs(double(out_b1[size_t(i)]) - ref64[size_t(i)]));
    base.b1_vs_fp64 = float(mx64);

    auto run_gate = [&](const std::vector<float>& a, const std::vector<float>& b1,
                        const std::vector<float>& b4, PosParity p) {
        Diff da, db1, db4;
        p.emu_cmp_ok = compare_arrays(out_a.data(), a.data(), qn, da) &&
                       compare_arrays(out_b1.data(), b1.data(), qn, db1) &&
                       compare_arrays(out_b4.data(), b4.data(), qn, db4);
        p.nf_da_ref = da.nonfinite;
        p.nf_db1_ref = db1.nonfinite;
        p.nf_db4_ref = db4.nonfinite;
        p.a_vs_emu = float(da.max_abs);
        p.b1_vs_emu = float(db1.max_abs);
        p.b4_vs_emu = float(db4.max_abs);
        finalize_positive(p, a.data(), b1.data(), b4.data(), qn);
        return p;
    };
    // Old (LA-REV-MICRO23) gate: discards compare returns/nonfinite, checks only
    // B1 nonfinite, old 0x33 poison finite near zero.
    auto legacy_gate = [&](const std::vector<float>& a, const std::vector<float>& b1,
                           const std::vector<float>& b4) {
        Diff dab, db41, d1, d2, d4;
        compare_arrays(a.data(), b1.data(), qn, dab);
        compare_arrays(b4.data(), b1.data(), qn, db41);
        compare_arrays(out_a.data(), a.data(), qn, d1);
        compare_arrays(out_b1.data(), b1.data(), qn, d2);
        compare_arrays(out_b4.data(), b4.data(), qn, d4);
        size_t nf_b1 = 0u;
        for (float v : b1)
            if (!std::isfinite(v)) ++nf_b1;
        return nf_b1 == 0u && dab.max_abs <= 5e-4 && db41.max_abs <= 2e-4 &&
               d1.max_abs <= 2e-6 && d2.max_abs <= 2e-4 && d4.max_abs <= 2e-4;
    };

    const PosParity clean = run_gate(out_a, out_b1, out_b4, base);
    check(clean.ok && clean.a_ok && clean.b1_ok && clean.b4_ok && clean.states.ok(),
          "positive gate baseline passes");
    check(legacy_gate(out_a, out_b1, out_b4), "legacy gate baseline passes");

    // Trial 1: A[0] = NaN (old gate passes, new gate rejects).
    {
        auto a = out_a;
        a[0] = as_float(0x7fc00000u);
        check(legacy_gate(a, out_b1, out_b4), "the operator T1 A[0]=NaN legacy passes");
        const PosParity p = run_gate(a, out_b1, out_b4, base);
        check(!p.ok && p.nf_a == 1u && p.nf_da_ref == 1u && p.nf_dab == 1u,
              "the operator T1 A[0]=NaN strict rejects");
    }
    // Trial 2: B4[1] = +Inf (old gate passes, new gate rejects).
    {
        auto b4 = out_b4;
        b4[1] = INFINITY;
        check(legacy_gate(out_a, out_b1, b4), "the operator T2 B4[1]=+Inf legacy passes");
        const PosParity p = run_gate(out_a, out_b1, b4, base);
        check(!p.ok && p.nf_b4 == 1u && p.nf_db41 == 1u && p.nf_db4_ref == 1u,
              "the operator T2 B4[1]=+Inf strict rejects");
    }
    // Trial 3: B1[min_idx] restored to poison (old 0x33333333 legacy pass;
    // new NaN poison unwritten word rejected).
    {
        size_t min_idx = 0u;
        double min_abs = INFINITY;
        for (size_t i = 0; i < qn; ++i) {
            const double av = std::fabs(double(out_b1[i]));
            if (av < min_abs) { min_abs = av; min_idx = i; }
        }
        const size_t expect_idx =
            Row::blocks == 0 ? 21459u : (Row::block_elems == 256 ? 26708u : 15656u);
        char lab[160];
        std::snprintf(lab, sizeof lab, "%s the operator T3 min_idx=%zu expect=%zu",
                      fmt, min_idx, expect_idx);
        check(min_idx == expect_idx, lab);
        auto b1_old = out_b1;
        b1_old[min_idx] = as_float(0x33333333u);
        check(legacy_gate(out_a, b1_old, out_b4), "the operator T3 old poison legacy passes");
        auto b1_new = out_b1;
        b1_new[min_idx] = as_float(kPoisonB1);
        const PosParity p = run_gate(out_a, b1_new, out_b4, base);
        check(!p.ok && p.nf_b1 == 1u && p.poison_b1 == 1u &&
                  p.nf_db1_ref == 1u && p.nf_dab == 1u && p.nf_db41 == 1u,
              "the operator T3 B1[min_idx]=poison strict rejects");
    }
    // Split states poison, nonfinite, exact identity.
    {
        std::vector<State> st = states;
        st[0].out[3] = as_float(kPoisonState);
        StateCheck sc = validate_states(st.data(), kMaxS, M, kPoisonState);
        check(!sc.ok() && sc.poison_hits == 1u && sc.nonfinite == 1u,
              "states poison word rejected");
        st = states;
        st[1].s.sum = NAN;
        sc = validate_states(st.data(), kMaxS, M, kPoisonState);
        check(!sc.ok() && sc.nonfinite >= 1u, "states NaN rejected");
        st = states;
        st[2].s.max = neg_inf;
        st[2].s.sum = 0.0f;
        for (int d = 0; d < D; ++d) st[2].out[d] = 0.0f;
        sc = validate_states(st.data(), kMaxS, M, kPoisonState);
        check(sc.ok() && sc.identity == 1u, "state exact identity accepted");
        st[2].out[7] = 1.0f;
        sc = validate_states(st.data(), kMaxS, M, kPoisonState);
        check(!sc.ok(), "state identity nonzero out rejected");
    }
    // Required FP64 reference: missing or failed must reject.
    {
        PosParity p = base;
        p.fp64_checked = false;
        p.fp64_ok = false;
        check(!run_gate(out_a, out_b1, out_b4, p).ok, "missing fp64 ref rejected");
        p = base;
        p.fp64_ok = false;
        check(!run_gate(out_a, out_b1, out_b4, p).ok, "failed fp64 ref rejected");
    }
    // compare_arrays return now fails on any nonfinite pair.
    {
        const float x[2] = {NAN, 0.0f};
        const float y[2] = {0.0f, 0.0f};
        Diff d;
        check(!compare_arrays(x, y, 2u, d) && d.nonfinite == 1u,
              "compare_arrays rejects nonfinite");
    }
    std::printf("POS_GATE fmt=%s baseline=PASS trials=3/3_REJECT states_checks=PASS\n",
                fmt);
}

template <class Row>
void test_timing_fixture_and_traffic(const char* fmt) {
    const int rows = kKvRows;
    std::vector<Row> kv(rows);
    fill_kv_ptr<Row>(kv.data(), rows, 0x1000u);
    const uint64_t fp0 = kv_fingerprint(kv.data(), rows, sizeof(Row));
    const std::vector<Row> before = kv;
    std::vector<float> q(size_t(16) * H * D);
    std::vector<int> idx(size_t(16) * K);
    make_sharp_peak_ptr<Row>(q.data(), kv.data(), idx.data(), 16, 8);
    size_t changed = 0u;
    for (int r = 0; r < rows; ++r)
        if (std::memcmp(&before[size_t(r)], &kv[size_t(r)], sizeof(Row)) != 0)
            ++changed;
    check(changed == 8u, "sharp special changes exactly 8 kv rows");
    const uint64_t fp_dirty = kv_fingerprint(kv.data(), rows, sizeof(Row));
    check(fp_dirty != fp0, "sharp special dirties seed fingerprint");
    fill_kv_ptr<Row>(kv.data(), rows, 0x1000u);
    const uint64_t fp1 = kv_fingerprint(kv.data(), rows, sizeof(Row));
    check(fp1 == fp0, "timing reseed restores exact kv fingerprint");
    check(std::memcmp(before.data(), kv.data(), before.size() * sizeof(Row)) == 0,
          "timing pool rows byte-identical after reseed");
    const int Ms[] = {16, 32, 64, 128};
    const size_t expect_row[] = {4093u, 4095u, 4095u, 4095u};
    const size_t expect_tile[] = {2048u, 3073u, 3840u, 4080u};
    for (int mode = 0; mode < 2; ++mode) {
        const bool shared = mode == 1;
        for (int mi = 0; mi < 4; ++mi) {
            const int M = Ms[mi], n = K;
            const size_t nlists =
                shared ? size_t((M + TILE_Q - 1) / TILE_Q) : size_t(M);
            std::vector<int> lists(size_t(nlists) * K, -1);
            fill_indices_ptr(lists.data(), M, n, rows, shared,
                             0x4000u + uint32_t(M * 13 + mode * 7));
            const size_t distinct =
                count_distinct_rows(lists.data(), int(nlists), n, rows);
            char lab[128];
            std::snprintf(lab, sizeof lab, "%s %s M=%d distinct=%zu expect=%zu",
                          fmt, shared ? "tile" : "row", M, distinct,
                          shared ? expect_tile[mi] : expect_row[mi]);
            check(distinct == (shared ? expect_tile[mi] : expect_row[mi]), lab);
        }
    }
    const size_t pool_bytes = size_t(rows) * sizeof(Row);
    const size_t expect_pool =
        Row::blocks == 0 ? 4194304u : (Row::block_elems == 256 ? 2129920u : 2162688u);
    check(pool_bytes == expect_pool, "kv pool bytes");
    std::printf("TIMING_FIXTURE fmt=%s fp=%016llx changed=%zu pool_bytes=%zu\n",
                fmt, (unsigned long long)fp1, changed, pool_bytes);
}

void test_budget_preflight() {
    const size_t cap = 240ull * 1024ull * 1024ull;
    check(cap == 251658240u && cap == kMemoryCapBytes, "cap is 240 MiB");
    const TrackedPlan p0 = plan_tracked(0);
    const TrackedPlan p64 = plan_tracked(64);
    const TrackedPlan p160 = plan_tracked(160);
    const TrackedPlan p161 = plan_tracked(161);
    const TrackedPlan p256 = plan_tracked(256);
    check(p0.total == 83099656u && p0.dev_n == 9 && p0.host_n == 9 &&
              p0.fits(cap), "flush0 18-allocation plan");
    check(p64.host_total == 44171264u && p64.dev_total == 106037256u &&
              p64.total == 150208520u && p64.host_n == 9 && p64.dev_n == 10,
          "flush64 exact 150,208,520 B (19 allocs)");
    check(p160.host_total == 44171264u && p160.dev_total == 206700552u &&
              p160.total == 250871816u && p160.fits(cap),
          "flush160 exact 250,871,816 B fits");
    check(p161.total == 251920392u && !p161.fits(cap),
          "flush161 exact 251,920,392 B rejected >= cap");
    check(p256.total == 351535112u && !p256.fits(cap),
          "flush256 exact 351,535,112 B rejected");
    AllocCounts c;
    check(!tracked_alloc_flow(161, cap, c) && c.host == 0 && c.dev == 0 &&
              c.total == 0u, "flush161 fails with 0 host/0 dev allocs");
    check(!tracked_alloc_flow(256, cap, c) && c.host == 0 && c.dev == 0 &&
              c.total == 0u, "flush256 fails with 0 host/0 dev allocs");
    check(tracked_alloc_flow(64, cap, c) && c.host == 9 && c.dev == 10 &&
              c.total == 150208520u, "flush64 allocates 9 host + 10 dev");
    check(tracked_alloc_flow(160, cap, c) && c.host == 9 && c.dev == 10 &&
              c.total == 250871816u, "flush160 allocates 9 host + 10 dev");
    check(tracked_alloc_flow(0, cap, c) && c.host == 9 && c.dev == 9 &&
              c.total == 83099656u, "flush0 allocates 9 host + 9 dev");
    check(double(p64.total) / double(1024ull * 1024ull) == 143.25000762939453,
          "flush64 MiB matches 143.2500076");
    std::printf("BUDGET_PLAN flush0=%zu flush64=%zu flush160=%zu flush161=%zu "
                "flush256=%zu cap=%zu host=%zu\n",
                p0.total, p64.total, p160.total, p161.total, p256.total, cap,
                p64.host_total);
}

void test_teardown_verdict() {
    check(final_verdict(true, true, true, 0), "verdict clean passes");
    check(!final_verdict(true, true, true, 1), "teardown error fails verdict");
    check(!final_verdict(false, true, true, 0), "runs_ok false fails verdict");
    check(!final_verdict(true, false, true, 0), "parity false fails verdict");
    check(!final_verdict(true, true, false, 0), "speed false fails verdict");
    StickyTeardown td;
    check(td.errors == 0, "teardown counter starts 0");
    td.fail();
    td.fail();
    check(td.errors == 2 && !final_verdict(true, true, true, td.errors),
          "sticky teardown errors counted and reject");
    std::printf("TEARDOWN_GATE errors=%d clean=%d fail=%d\n", td.errors,
                int(final_verdict(true, true, true, 0)),
                int(final_verdict(true, true, true, td.errors)));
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
    test_budget_preflight();
    test_teardown_verdict();
    test_positive_gate_trials<F16>("F16");
    test_positive_gate_trials<FP8<256>>("FP8-row");
    test_positive_gate_trials<FP8<128>>("FP8-block");
    test_timing_fixture_and_traffic<F16>("F16");
    test_timing_fixture_and_traffic<FP8<256>>("FP8-row");
    test_timing_fixture_and_traffic<FP8<128>>("FP8-block");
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
