// Host-only tests for dense_persistent_model.hpp (no GPU/libamdhip64 link).
#include "dense_persistent_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
using namespace dpd;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "host test failed: %s\n", msg);
        std::exit(1);
    }
}

void test_shapes_and_eligibility() {
    check(kK == 5120u, "K must be 5120");
    check(std::find(kActualM.begin(), kActualM.end(), 3975u) != kActualM.end(),
          "M table must contain 3975 tail");
    check(std::find(kActualM.begin(), kActualM.end(), 4096u) != kActualM.end(),
          "M table must contain 4096 full");
    for (uint32_t n : {512u, 1280u, 448u, 416u, 160u, 192u, 768u, 5120u})
        check(is_allowed_n(n), "missing actual N/tail");
    check(is_allowed_n(416u) && is_allowed_n(448u) && is_allowed_n(160u) && is_allowed_n(192u),
          "N tail set");
    check(!is_allowed_n(0u) && !is_allowed_n(1024u), "unsupported N must be rejected");
    check(!is_allowed_m(3976u) && !is_allowed_m(0u), "unsupported M must be rejected");

    for (uint32_t m : {3975u, 4096u}) {
        check(raw_persistent_cols(m, 448u) == 128u, "N=448 tail must select 128 persistent");
        check(raw_persistent_cols(m, 416u) == 128u, "N=416 tail must select 128 persistent");
        check(raw_persistent_cols(m, 512u) == 128u, "N=512 must select 128 persistent");
        check(raw_persistent_cols(m, 1280u) == 128u, "N=1280 must select 128 persistent");
        check(raw_persistent_cols(m, 768u) == 128u, "N=768 must select 128 persistent");
        check(raw_persistent_cols(m, 5120u) == 128u, "N=5120 must select 128 persistent");
        check(raw_persistent_cols(m, 160u) == 64u, "N=160 tail must select 64 persistent");
        check(raw_persistent_cols(m, 192u) == 64u, "N=192 tail must select 64 persistent");
        check(raw_persistent_eligible(m, 448u), "m>=128 K=5120 must be persistent eligible");
        check(raw_persistent_eligible(m, 160u), "col64 shape still uses persistent dispatch");
        check(!is_full_raw(m, 448u), "N=448 tail must be raw non-full");
        if (m == 3975u)
            check(!is_full_raw(m, 5120u), "M=3975 tail must be raw non-full");
        else
            check(is_full_raw(m, 5120u) && is_full_raw(m, 1280u),
                  "4096 x multiple-128 N must be raw full");
        check(!is_full_raw(4095u, 1280u), "odd M must be raw tail");
        check(!is_full_zip3(3975u, 1280u), "3975 must be zip3 tail");
        check(is_full_zip3(4096u, 1280u) && !is_full_zip3(4096u, 416u),
              "zip3 full/tail rules");
        check(zip3_eligible(m, 512u) && zip3_eligible(m, 416u), "zip3 eligibility");
    }
    for (uint32_t m : kActualM) check(raw_persistent_eligible(m, 512u), "all actual M persistent");
}

void test_workspace_and_budget() {
    bool ok = false;
    const size_t bytes = workspace_bytes(4096u, 5120u, true, ok);
    check(ok, "workspace estimate must succeed");
    check(bytes > 0u, "workspace estimate nonzero");
    check(double(bytes) < 2.75 * double(1ull << 30), "workspace must be under 2.75 GiB");
    check(kMaxDeviceBytes == (2816ull << 20), "cap constant equals 2.75 GiB");
    check(double(kMaxDeviceBytes) == 2.75 * double(1ull << 30), "cap arithmetic");
    check(kMaxStdoutBytes == 16384u, "stdout cap equals 16 KiB");

    Options opt;
    opt.run_gfx1151 = true;
    opt.mode = Mode::Parity;
    opt.weights = Weights::All;
    string err;
    check(validate_full(opt, err), "default parity selection/budget must validate");
    const size_t pbytes = projected_output_bytes(opt);
    check(pbytes > 0u && pbytes < kMaxStdoutBytes, "default parity projected stdout < 16 KiB");
    check(projected_output_bytes(opt) == pbytes, "projected output deterministic");

    opt.mode = Mode::Abba;
    opt.saw_m = false;
    check(validate_full(opt, err), "default abba selection/budget must validate");
    const size_t abytes = projected_output_bytes(opt);
    check(abytes > 0u && abytes < kMaxStdoutBytes, "default abba projected stdout < 16 KiB");
    std::printf("projected stdout bytes: parity=%zu abba=%zu cap=%zu; workspace(4096,5120)=%zu\n",
                pbytes, abytes, kMaxStdoutBytes, bytes);

    opt.saw_m = true;
    opt.m_all = true;
    check(!validate_full(opt, err), "all-M abba selection must fail closed on >16 KiB output");
    opt.saw_m = false;
    opt.cycles = 16u;
    // May or may not fit; validate_full must agree with the formatter budget.
    check(validate_full(opt, err) == output_budget_ok(opt), "budget gate consistent");

    check(workspace_bytes(0u, 5120u, true, ok) == 0u && !ok, "zero M allocation fails closed");
}

void test_zip3_encoder() {
    std::vector<hm_bf16> w(256u);
    for (size_t i = 0; i < w.size(); ++i) {
        const uint32_t sign = (i & 1u) ? 0x8000u : 0u;
        const uint32_t mant = uint32_t(i * 37u) & 0x7fu;
        uint32_t exp;
        if (i % 7u == 0u) exp = 116u + uint32_t(i % 4u);   // escape low
        else if (i % 11u == 0u) exp = 127u;                 // escape 127
        else exp = 120u + uint32_t(i % 7u);                 // direct code
        w[i] = hm_bf16(sign | (exp << 7) | mant);
    }
    w[0] = 0x0000u;
    w[1] = 0x8000u;
    w[2] = 0x7f00u | 0x7fu;  // exponent 254, finite
    ZipHost z;
    check(encode_zip3(w, z), "encode_zip3 valid");
    check(z.sm.size() == w.size(), "sm size");
    check(z.planes.size() == 3u * w.size() / 32u, "planes size");
    check(z.prefix.size() == w.size() / 32u, "prefix size");
    check(z.escape.back() == 0u, "escape sentinel");
    check(z.escape.size() > 1u, "escapes exercised");
    check(!z.escape.empty() && z.prefix[1] >= z.prefix[0], "prefix nondecreasing");
    hm_zip3 view{z.sm.data(), z.planes.data(), z.prefix.data(), z.escape.data(), z.first};
    for (size_t i = 0; i < w.size(); ++i)
        check(hm::unzip(view, i) == w[i], "zip3 encode/unzip roundtrip");
    std::vector<hm_bf16> bad(33u, 0u);
    check(!encode_zip3(bad, z), "zip3 invalid block count fails closed");
    std::vector<hm_bf16> empty;
    check(!encode_zip3(empty, z), "zip3 empty fails closed");
}

void test_guards_and_mismatch() {
    const size_t used = 7u;
    std::vector<float> fb(used + 2u * kGuardElems, 0.f);
    std::memset(fb.data(), kGuardByte, fb.size() * sizeof(float));
    for (size_t i = 0; i < used; ++i) fb[kGuardElems + i] = float(i) + 0.25f;
    check(check_f32_guards(fb, used), "f32 guards pass");
    fb[0] = 1.f;
    check(!check_f32_guards(fb, used), "f32 head guard mutation fails");
    fb[0] = std::bit_cast<float>(0xa5a5a5a5u);
    fb[kGuardElems + used] = 0.f;
    check(!check_f32_guards(fb, used), "f32 tail guard mutation fails");

    std::vector<hm_bf16> bb(used + 2u * kGuardElems, 0u);
    std::memset(bb.data(), kGuardByte, bb.size() * sizeof(hm_bf16));
    for (size_t i = 0; i < used; ++i) bb[kGuardElems + i] = hm_bf16(0x3f80u + i);
    check(check_bf16_guards(bb, used), "bf16 guards pass");
    bb.back() ^= 1u;
    check(!check_bf16_guards(bb, used), "bf16 tail guard mutation fails");

    uint8_t head[8], tail[8];
    std::memset(head, kGuardByte, sizeof(head));
    std::memset(tail, kGuardByte, sizeof(tail));
    check(check_u8_guards(head, tail, sizeof(head)), "u8 guards pass");
    tail[3] = 0u;
    check(!check_u8_guards(head, tail, sizeof(head)), "u8 tail mutation fails");

    float got[4] = {1.f, -2.f, 0.5f, 7.f};
    float want[4] = {1.f, -2.f, 0.5f, 7.f};
    check(first_bit_mismatch_f32(got, want, 4) == SIZE_MAX, "exact f32 match");
    got[3] = std::nextafter(want[3], 100.f);
    check(first_bit_mismatch_f32(got, want, 4) == 3u, "f32 bit mismatch index");
    got[3] = std::numeric_limits<float>::quiet_NaN();
    check(first_bit_mismatch_f32(got, want, 4) == 3u, "f32 NaN rejected");
    hm_bf16 gb[2] = {expected_bf16(1.25f), expected_bf16(-3.f)};
    hm_bf16 wb[2] = {expected_bf16(1.25f), expected_bf16(-3.f)};
    check(first_bit_mismatch_bf16(gb, wb, 2) == SIZE_MAX, "exact bf16 match");
    gb[1] ^= 1u;
    check(first_bit_mismatch_bf16(gb, wb, 2) == 1u, "bf16 bit mismatch index");
}

void test_abba_and_format() {
    for (uint32_t cycles : {3u, 4u, 7u, 16u}) {
        uint32_t a = 0, b = 0;
        for (uint32_t c = 0; c < cycles; ++c) {
            uint32_t ca = 0, cb = 0;
            for (uint32_t s = 0; s < 4u; ++s) {
                if (abba_is_arm_b(c, s)) ++cb;
                else ++ca;
            }
            check(ca == 2u && cb == 2u, "each cycle has two A and two B slots");
            for (uint32_t p = 0; p < 2u; ++p) {
                uint32_t pa = 0, pb = 0;
                for (uint32_t s = 0; s < 4u; ++s)
                    if (s / 2u == p) {
                        if (abba_is_arm_b(c, s)) ++pb;
                        else ++pa;
                    }
                check(pa == 1u && pb == 1u, "matched ABBA pair");
            }
            a += ca;
            b += cb;
        }
        check(a == b && a == cycles * 2u, "ABBA balanced");
    }
    std::vector<float> a{2.f, 4.f, 2.f, 4.f}, b{1.f, 2.f, 1.f, 2.f};
    TimingStats st = compute_abba_stats(a, b, 1000u);
    check(st.valid && st.n == 4u, "abba stats valid");
    check(std::abs(st.a_med_ms - 3.0) < 1e-9 && std::abs(st.b_med_ms - 1.5) < 1e-9,
          "abba medians");
    check(std::abs(st.speedup - 2.0) < 1e-9 && std::abs(st.pair_med_ratio - 2.0) < 1e-9,
          "abba ratio");
    std::vector<float> z{0.f, 1.f, 2.f, 3.f};
    check(!compute_abba_stats(z, b, 1000u).valid, "zero sample rejected");
    std::vector<float> nanv{1.f, std::numeric_limits<float>::quiet_NaN(), 1.f, 1.f};
    check(!compute_abba_stats(nanv, b, 1000u).valid, "NaN sample rejected");
    check(!compute_abba_stats(a, b, 0u).valid, "zero flops rejected");

    ParityRecord pr{};
    pr.weight = "raw";
    pr.m = 3975u;
    pr.n = 448u;
    pr.cols = 128u;
    pr.ntag = n_tag(448u);
    pr.raw_full = false;
    pr.zip_full = false;
    string line;
    check(format_parity_jsonl(pr, line), "format parity");
    check(line.find("\"bd\":0") != string::npos && line.back() == '\n', "parity fields");

    AbbaRecord ar{};
    ar.weight = "zip3";
    ar.arm_a = "raw_actual";
    ar.arm_b = "zip3_actual";
    ar.m = 4096u;
    ar.n = 416u;
    ar.cols = 128u;
    ar.ntag = n_tag(416u);
    ar.raw_full = false;
    ar.zip_full = false;
    ar.timing = st;
    check(format_abba_jsonl(ar, line), "format abba");
    check(line.find("\"ams\":[2,4,2,4]") != string::npos &&
              line.find("\"bms\":[1,2,1,2]") != string::npos,
          "raw timing samples");
    ar.timing.valid = false;
    check(!format_abba_jsonl(ar, line), "invalid timing record rejected");
}

void test_args() {
    Options opt;
    string err;
    auto parse_arr = [&](const auto &a) {
        return parse_args(int(sizeof(a) / sizeof(a[0])), a, opt, err);
    };
    const char *ok1[] = {"prog", "--run-gfx1151", "--mode", "parity", "--weights", "all",
                         "--run"};
    check(parse_arr(ok1), "parse parity all");
    check(opt.mode == Mode::Parity && opt.weights == Weights::All, "parsed mode/weights");
    check(validate_full(opt, err), "parity all selection valid/budget");

    const char *ab[] = {"prog", "--run-gfx1151", "--mode", "abba", "--m", "3975",
                        "--weights", "zip3", "--cycles", "3", "--warmups", "1"};
    check(parse_arr(ab), "parse abba zip3");
    check(opt.mode == Mode::Abba && opt.weights == Weights::Zip3 && opt.saw_m && opt.m == 3975u &&
              opt.cycles == 3u,
          "parsed abba fields");
    check(validate_full(opt, err), "abba zip3 narrow valid");

    const char *allm[] = {"prog", "--run-gfx1151", "--mode", "abba", "--m", "all"};
    check(parse_arr(allm), "parse abba all M");
    check(!validate_full(opt, err), "abba all M fails closed on stdout budget");

    const char *bad_stride[] = {"prog", "--run-gfx1151", "--stride", "padded"};
    check(!parse_arr(bad_stride), "padded stride fails closed");
    check(err.find("stride") != string::npos, "stride error message");
    const char *bad_mode[] = {"prog", "--run-gfx1151", "--mode", "timing"};
    check(!parse_arr(bad_mode), "unknown mode rejected");
    const char *bad_m[] = {"prog", "--run-gfx1151", "--m", "3976"};
    check(!parse_arr(bad_m), "unknown M rejected");
    const char *bad_n[] = {"prog", "--run-gfx1151", "--n", "1024"};
    check(!parse_arr(bad_n), "unknown N rejected");
    const char *bad_cyc[] = {"prog", "--run-gfx1151", "--mode", "abba", "--cycles", "2"};
    check(!parse_arr(bad_cyc), "cycles <3 rejected");
    const char *bad_warm[] = {"prog", "--run-gfx1151", "--mode", "abba", "--warmups", "0"};
    check(!parse_arr(bad_warm), "warmups <1 rejected");
    const char *par_cyc[] = {"prog", "--run-gfx1151", "--mode", "parity", "--cycles", "4"};
    check(!parse_arr(par_cyc), "cycles with parity rejected");
    const char *bad_run[] = {"prog", "--run", "--run-gfx1151"};
    check(!parse_arr(bad_run), "run-gfx1151 must be first");
    const char *run_mid[] = {"prog", "--run-gfx1151", "--run", "--mode", "parity"};
    check(!parse_arr(run_mid), "--run must be final");
    const char *bad_dup_n[] = {"prog", "--run-gfx1151", "--n", "all", "--n", "512"};
    check(!parse_arr(bad_dup_n), "duplicate --n rejected");
    const char *good_n[] = {"prog", "--run-gfx1151", "--n", "all"};
    check(parse_arr(good_n), "--n all accepted");
    vector<uint32_t> ns;
    selected_n(opt, ns);
    check(ns.size() == kActualN.size(), "--n all selects all actual N");
    const char *good_n1[] = {"prog", "--run-gfx1151", "--n", "416"};
    check(parse_arr(good_n1), "--n 416 accepted");
    selected_n(opt, ns);
    check(ns.size() == 1u && ns[0] == 416u, "--n 416 selects one");
}

}  // namespace

int main() {
    test_shapes_and_eligibility();
    test_workspace_and_budget();
    test_zip3_encoder();
    test_guards_and_mismatch();
    test_abba_and_format();
    test_args();
    std::puts("ALL DENSE PERSISTENT HOST TESTS PASSED");
    return 0;
}
