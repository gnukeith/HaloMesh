// Standalone native differential diagnostic for the genuine pre17 FP8 linear
// and grouped FP8 paths.  Built with g++ against the prebuilt gfx1151
// libhalomesh_kernels.a, like the other host-linked kernel probes:
//
//   g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -ffp-contract=off
//       -fno-fast-math -D__HIP_PLATFORM_AMD__ -Ikernels/include -Ikernels/hip
//       -Ikernels/tests kernels/tests/pre17_fp8_linear_diag.cpp
//       "$LIB" -lamdhip64 -o pre17_fp8_linear_diag
//
// Nothing in --self-test touches HIP.  --run-device is required for every
// production call and is intended for the parent hardware run only.
#include "pre17_linear_moe_common.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace pre17diag;

namespace {

constexpr const char *kTest = "fp8";
constexpr unsigned kGroups = 3;
constexpr unsigned kN = 1024;
constexpr unsigned kK = 4096;
constexpr unsigned kMaxM = 513;
constexpr uint64_t kSeed = 0x1700f8a1b2c3d4e5ull;
const vector<unsigned> kDefaultM = {1, 2, 6, 7, 8, 12, 16, 17, 32, 33, 64, 65, 193, 513};

void usage(const char *argv0) {
    std::fprintf(stderr,
                 "usage: %s --self-test | --run-device [--m-list a,b,...] "
                 "[--oracle-rows N]\n",
                 argv0);
}

bool parse_m_list(const char *text, vector<unsigned> &out) {
    out.clear();
    const char *p = text;
    while (*p) {
        char *end = nullptr;
        unsigned long v = std::strtoul(p, &end, 10);
        if (end == p || v == 0 || v > kMaxM) return false;
        out.push_back(unsigned(v));
        p = end;
        if (*p == ',') ++p;
        else if (*p != '\0') return false;
    }
    return !out.empty();
}

void check_hip(hipError_t rc, const char *where) {
    if (rc == hipSuccess) return;
    std::fprintf(stderr, "pre17_fp8_linear_diag: HIP error at %s: %s\n", where,
                 hipGetErrorString(rc));
    std::printf("{\"k\":\"fatal\",\"test\":\"%s\",\"where\":\"%s\"}\n", kTest, where);
    std::exit(3);
}

template <class T> struct DevBuf {
    T *p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        check_hip(hipMalloc(&p, count * sizeof(T)), "hipMalloc");
    }
    explicit DevBuf(const vector<T> &v) : DevBuf(v.size()) {
        if (!v.empty()) check_hip(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
                                   "hipMemcpy H2D");
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() {
        if (p) check_hip(hipFree(p), "hipFree");
    }
};

struct DeviceContext {
    DevBuf<uint32_t> err{1};
    hm_context ctx{nullptr, err.p};
    void clear_error() { check_hip(hipMemsetAsync(err.p, 0, sizeof(uint32_t), nullptr), "clear error"); }
    uint32_t read_error() {
        check_hip(hipStreamSynchronize(nullptr), "stream sync");
        uint32_t v = 0;
        check_hip(hipMemcpy(&v, err.p, sizeof(v), hipMemcpyDeviceToHost), "read error");
        return v;
    }
};

bool launch_valid(DeviceContext &d, const char *name, hm_status_t st, uint32_t want_err,
                  bool expected_ok, bool &any_error) {
    uint32_t err = d.read_error();
    bool ok = expected_ok ? (st == HM_OK && err == 0) : (st == want_err && err == 0);
    if (!ok) {
        any_error = true;
        print_event("api_fail", kTest, name, expected_ok ? "valid" : "invalid", err, st, err, false);
    }
    return ok;
}

// Exact pre17 host oracle: reference.hpp::project order (sequential 32-value
// dot, sequential K32 accumulation).  Returns BF16 after the production
// output rounding.
vector<hm_bf16> oracle_grouped(const vector<vector<hm_bf16>> &x_group, const Fp8GroupedWeights &w,
                               unsigned rows) {
    const unsigned groups = w.groups, n = w.n, k = w.k;
    vector<hm_bf16> out(size_t(rows) * groups * n);
    for (unsigned g = 0; g < groups; ++g) {
        vector<hm_bf16> xg(x_group[g].begin(), x_group[g].begin() + size_t(rows) * k);
        vector<float> f = oracle_fp8_group(xg, w.data.data() + size_t(g) * n * k,
                                           w.scales.data() + size_t(g) * w.stride, rows, n, k, true);
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned c = 0; c < n; ++c)
                out[(size_t(r) * groups + g) * n + c] = ref::bf(f[size_t(r) * n + c]);
    }
    return out;
}

vector<hm_bf16> oracle_dense(const vector<hm_bf16> &x_group, const Fp8GroupedWeights &w,
                             unsigned rows) {
    vector<hm_bf16> xg(x_group.begin(), x_group.begin() + size_t(rows) * w.k);
    vector<float> f = oracle_fp8_group(xg, w.data.data(), w.scales.data(), rows, w.n, w.k, true);
    vector<hm_bf16> out(f.size());
    for (size_t i = 0; i < f.size(); ++i) out[i] = ref::bf(f[i]);
    return out;
}

// ------------------------------ self-test ------------------------------
bool self_test_fp8() {
    if (!self_test_common()) return false;

    // Generator is bounded and block-exact on the pre17 grid: every activation
    // is exactly the E4M3*2^(p-8) value, every weight is E4M3 0x38..0x3f, and
    // the sequential oracle agrees with the production-order model.
    {
        constexpr unsigned rows = 2, n = 32, k = 4096;
        auto x = make_activation_rows(0xabcdu, rows, 1, k);
        auto w = make_fp8_weights(0xdef0u, 1, n, k);
        MoeMatrix mm;
        mm.eight = true;
        mm.rows = n;
        mm.cols = k;
        mm.blocks = k / 32u;
        mm.scale_rows = (n + 31u) / 32u;
        mm.data = w.data;
        mm.scales = w.scales;
        auto refout = ref::project(x, mm.data, mm.scales, n, k, true);
        auto seq = model_fp8_group(x, mm, rows, Fp8Order::Sequential);
        auto lane = model_fp8_group(x, mm, rows, Fp8Order::Lane32);
        auto waves = model_fp8_group(x, mm, rows, Fp8Order::Waves8);
        CompareResult a = compare_f32(seq.data(), refout.data(), refout.size());
        PRE17_EXPECT(a.exact());
        // Exercise order sensitivity on this deterministic channel pattern.
        CompareResult b = compare_f32(lane.data(), refout.data(), refout.size());
        CompareResult c = compare_f32(waves.data(), refout.data(), refout.size());
        std::printf("{\"k\":\"selftest\",\"test\":\"fp8\",\"what\":\"order\","
                    "\"lane_mis\":%zu,\"waves_mis\":%zu,\"n\":%zu}\n",
                    b.mismatches, c.mismatches, refout.size());
        // The fixture is useful only if the reduction-order models differ from
        // sequential on at least one value; otherwise the bounded pattern is
        // not a control for reduction order.
        PRE17_EXPECT(b.mismatches > 0 || c.mismatches > 0);
    }
    return true;
}

// --------------------------- device execution ---------------------------
struct MisuseStats {
    unsigned checks = 0, failed = 0;
};

void record_misuse(MisuseStats &s, const char *name, hm_status_t st, uint32_t err, bool ok) {
    ++s.checks;
    if (!ok) {
        ++s.failed;
        print_event("misuse", kTest, name, "HM_INVALID_ARGUMENT", err, st, err, false);
    }
}

void run_misuse(DeviceContext &d, const DevBuf<hm_bf16> &x, const DevBuf<uint8_t> &wdata,
                const DevBuf<uint8_t> &wscale, const DevBuf<hm_bf16> &y, MisuseStats &stats) {
    auto clear = [&] { d.clear_error(); };
    hm_weights good{wdata.p, wscale.p};
    auto expect_invalid = [&](const char *name, hm_status_t st) {
        uint32_t err = d.read_error();
        record_misuse(stats, name, st, err, st == HM_INVALID_ARGUMENT && err == 0);
        clear();
    };
    clear();
    expect_invalid("gemv_null_x", hm_fp8_ue8m0_gemv_bf16(d.ctx, nullptr, good, y.p, HM_BF16, kN, kK));
    expect_invalid("gemv_null_data", hm_fp8_ue8m0_gemv_bf16(d.ctx, x.p, {nullptr, wscale.p}, y.p,
                                                             HM_BF16, kN, kK));
    expect_invalid("gemv_null_scales", hm_fp8_ue8m0_gemv_bf16(d.ctx, x.p, {wdata.p, nullptr}, y.p,
                                                              HM_BF16, kN, kK));
    expect_invalid("gemv_null_y", hm_fp8_ue8m0_gemv_bf16(d.ctx, x.p, good, nullptr, HM_BF16, kN, kK));
    expect_invalid("gemv_zero_n", hm_fp8_ue8m0_gemv_bf16(d.ctx, x.p, good, y.p, HM_BF16, 0, kK));
    expect_invalid("gemv_zero_k", hm_fp8_ue8m0_gemv_bf16(d.ctx, x.p, good, y.p, HM_BF16, kN, 0));
    expect_invalid("gemv_bad_k", hm_fp8_ue8m0_gemv_bf16(d.ctx, x.p, good, y.p, HM_BF16, kN, kK - 1));
    expect_invalid("gemv_misaligned_x", hm_fp8_ue8m0_gemv_bf16(
                                            d.ctx, x.p + 1, good, y.p, HM_BF16, kN, kK));
    expect_invalid("gemm_zero_m", hm_fp8_ue8m0_gemm_wmma_bf16(d.ctx, x.p, good, y.p, HM_BF16, 0,
                                                              kN, kK));
    expect_invalid("gemm_bad_k", hm_fp8_ue8m0_gemm_wmma_bf16(d.ctx, x.p, good, y.p, HM_BF16, 2,
                                                             kN, kK - 1));
    expect_invalid("gemm_null_y", hm_fp8_ue8m0_gemm_wmma_bf16(d.ctx, x.p, good, nullptr, HM_BF16,
                                                              2, kN, kK));
    expect_invalid("grouped_zero_groups", hm_fp8_ue8m0_grouped_gemm_bf16(
                                              d.ctx, x.p, good, y.p, 1, 0, kN, kK));
    expect_invalid("grouped_bad_groups", hm_fp8_ue8m0_grouped_gemm_bf16(
                                             d.ctx, x.p, good, y.p, 1, 65536, kN, kK));
    expect_invalid("grouped_zero_m", hm_fp8_ue8m0_grouped_gemm_bf16(
                                         d.ctx, x.p, good, y.p, 0, 1, kN, kK));
    expect_invalid("grouped_bad_k", hm_fp8_ue8m0_grouped_gemm_bf16(
                                        d.ctx, x.p, good, y.p, 1, 1, kN, kK - 1));
    expect_invalid("grouped_null_data", hm_fp8_ue8m0_grouped_gemm_bf16(
                                            d.ctx, x.p, {nullptr, wscale.p}, y.p, 1, 1, kN, kK));
}

void run_invalid_marks(DeviceContext &d, bool &any_error, unsigned &invalid_marks) {
    (void)invalid_marks;
    constexpr unsigned n = 32, k = 64, m = 2;
    auto w = make_fp8_weights(0x5151u, 1, n, k);
    vector<hm_bf16> x(size_t(m) * k);
    for (auto &v : x) v = ref::bf(0.5f);
    vector<uint8_t> bad_scales = w.scales;
    bad_scales[0] = 255u; // NaN UE8M0 scale
    vector<uint8_t> bad_data = w.data;
    bad_data[0] = 0x7fu; // E4M3 NaN
    vector<hm_bf16> bad_x = x;
    bad_x[0] = 0x7fc0u; // BF16 NaN

    auto check_case = [&](const char *name, const vector<uint8_t> &data,
                          const vector<uint8_t> &scales, const vector<hm_bf16> &in,
                          uint32_t want_code) {
        DevBuf<uint8_t> dd(data), ds(scales);
        DevBuf<hm_bf16> dx(in), dy(size_t(m) * n);
        d.clear_error();
        hm_status_t st = hm_fp8_ue8m0_gemm_wmma_bf16(d.ctx, dx.p, {dd.p, ds.p}, dy.p, HM_BF16,
                                                      m, n, k);
        uint32_t err = d.read_error();
        bool ok = st == HM_OK && err == want_code;
        if (!ok) any_error = true;
        print_event("invalid_case", kTest, name, ok ? "expected" : "unexpected", err, st, err, ok);
        vector<hm_bf16> out(size_t(m) * n);
        if (ok) {
            check_hip(hipMemcpy(out.data(), dy.p, out.size() * sizeof(hm_bf16),
                                hipMemcpyDeviceToHost), "copy invalid output");
            unsigned bad = 0;
            for (hm_bf16 v : out) if (!bf16_finite(v)) ++bad;
            print_event("invalid_mark", kTest, name, "error_case", bad, st, err, true);
        }
    };
    check_case("scale_255", w.data, bad_scales, x, HM_NONFINITE);
    check_case("fp8_nan", bad_data, w.scales, x, HM_NONFINITE);
    check_case("bf16_nan", w.data, w.scales, bad_x, HM_NONFINITE);
}

bool run_device(const vector<unsigned> &m_list, unsigned oracle_rows_limit) {
    const unsigned max_m = *std::max_element(m_list.begin(), m_list.end());
    const unsigned oracle_rows = oracle_rows_limit ? std::min(max_m, oracle_rows_limit) : max_m;

    Fp8GroupedWeights w = make_fp8_weights(kSeed, kGroups, kN, kK);
    vector<hm_bf16> x_row = make_activation_rows(kSeed ^ 0x2222u, max_m, kGroups, kK);
    vector<vector<hm_bf16>> x_group(kGroups);
    for (unsigned g = 0; g < kGroups; ++g)
        x_group[g] = extract_fp8_group_input(x_row, max_m, kGroups, kK, g);

    std::printf("{\"k\":\"run\",\"test\":\"%s\",\"shape\":\"g3_n1024_k4096\",\"max_m\":%u,"
                "\"oracle_rows\":%u}\n", kTest, max_m, oracle_rows);

    vector<hm_bf16> oracle_g = oracle_grouped(x_group, w, oracle_rows);
    vector<hm_bf16> oracle_d = oracle_dense(x_group[0], w, oracle_rows);

    // Device allocations: shared rows, per-group contiguous rows, grouped and
    // dense weights, and bounded output/reference scratch.
    DeviceContext d;
    DevBuf<hm_bf16> dx(x_row);
    const size_t group_rows = size_t(max_m) * kK;
    DevBuf<hm_bf16> dxg(kGroups * group_rows);
    for (unsigned g = 0; g < kGroups; ++g)
        check_hip(hipMemcpy(dxg.p + size_t(g) * group_rows, x_group[g].data(),
                            group_rows * sizeof(hm_bf16), hipMemcpyHostToDevice),
                  "hipMemcpy group rows");
    auto xg_ptr = [&](unsigned g) { return dxg.p + size_t(g) * group_rows; };
    DevBuf<uint8_t> dw(w.data), dws(w.scales);
    DevBuf<hm_bf16> dy(size_t(max_m) * kGroups * kN);
    DevBuf<hm_bf16> dyd(size_t(max_m) * kN);
    DevBuf<hm_bf16> dtmp(size_t(max_m) * kN);
    hm_weights wg_all{dw.p, dws.p};

    bool any_mismatch = false, any_error = false, any_misuse = false;
    unsigned invalid_marks = 0;
    MisuseStats misuse;

    run_misuse(d, dx, dw, dws, dy, misuse);
    run_invalid_marks(d, any_error, invalid_marks);
    if (misuse.failed) any_misuse = true;

    std::map<unsigned, vector<hm_bf16>> grouped_out;
    std::map<unsigned, vector<hm_bf16>> dense_out;
    for (unsigned m : m_list) {
        // Genuine grouped FP8 production path at width m.
        d.clear_error();
        hm_status_t st_g = hm_fp8_ue8m0_grouped_gemm_bf16(
            d.ctx, dx.p, wg_all, dy.p, m, kGroups, kN, kK);
        launch_valid(d, "grouped_production", st_g, 0, true, any_error);
        vector<hm_bf16> got_g(size_t(m) * kGroups * kN);
        check_hip(hipMemcpy(got_g.data(), dy.p, got_g.size() * sizeof(hm_bf16),
                            hipMemcpyDeviceToHost), "copy grouped");
        grouped_out[m] = got_g;
        if (oracle_rows) {
            const unsigned rows = std::min(m, oracle_rows);
            CompareResult cr = compare_bf16(got_g.data(), oracle_g.data(),
                                            size_t(rows) * kGroups * kN);
            if (cr.mismatches > 0) any_mismatch = true;
            if (cr.invalid_want > 0) any_error = true;
            invalid_marks += unsigned(cr.invalid_got + cr.invalid_want);
            print_compare(kTest, "g3_n1024_k4096", m, "grouped", "oracle_pre17", "bf16", cr, st_g,
                          0);
        }

        // Genuine dense FP8 linear production path at width m (group 0 rows).
        d.clear_error();
        hm_status_t st_d = hm_fp8_ue8m0_gemm_wmma_bf16(
            d.ctx, xg_ptr(0), {dw.p, dws.p}, dyd.p, HM_BF16, m, kN, kK);
        launch_valid(d, "dense_production", st_d, 0, true, any_error);
        vector<hm_bf16> got_d(size_t(m) * kN);
        check_hip(hipMemcpy(got_d.data(), dyd.p, got_d.size() * sizeof(hm_bf16),
                            hipMemcpyDeviceToHost), "copy dense");
        dense_out[m] = got_d;
        if (oracle_rows) {
            const unsigned rows = std::min(m, oracle_rows);
            CompareResult cr = compare_bf16(got_d.data(), oracle_d.data(), size_t(rows) * kN);
            if (cr.mismatches > 0) any_mismatch = true;
            if (cr.invalid_want > 0) any_error = true;
            invalid_marks += unsigned(cr.invalid_got + cr.invalid_want);
            print_compare(kTest, "g1_n1024_k4096", m, "dense", "oracle_pre17", "bf16", cr, st_d, 0);
        }

        // Exact pre17 grouped contract from kernels/tests/bench_v10.hpp:
        // m<=16 per-row GEMV, m>16 the ungrouped WMMA GEMM path per group.
        vector<hm_bf16> ref_g(size_t(m) * kGroups * kN);
        for (unsigned g = 0; g < kGroups; ++g) {
            hm_weights wg{dw.p + size_t(g) * kN * kK, dws.p + size_t(g) * w.stride};
            if (m <= 16) {
                for (unsigned r = 0; r < m; ++r) {
                    d.clear_error();
                    hm_status_t st = hm_fp8_ue8m0_gemv_bf16(
                        d.ctx, xg_ptr(g) + size_t(r) * kK, wg, dtmp.p, HM_BF16, kN, kK);
                    launch_valid(d, "pre17_row_gemv", st, 0, true, any_error);
                    check_hip(hipMemcpy(ref_g.data() + (size_t(r) * kGroups + g) * kN,
                                        dtmp.p, size_t(kN) * sizeof(hm_bf16),
                                        hipMemcpyDeviceToHost), "copy row ref");
                }
            } else {
                d.clear_error();
                hm_status_t st = hm_fp8_ue8m0_gemm_wmma_bf16(
                    d.ctx, xg_ptr(g), wg, dtmp.p, HM_BF16, m, kN, kK);
                launch_valid(d, "pre17_dense_ref", st, 0, true, any_error);
                vector<hm_bf16> tmp(size_t(m) * kN);
                check_hip(hipMemcpy(tmp.data(), dtmp.p, tmp.size() * sizeof(hm_bf16),
                                    hipMemcpyDeviceToHost), "copy dense ref");
                for (unsigned r = 0; r < m; ++r)
                    std::copy_n(tmp.begin() + size_t(r) * kN, kN,
                                ref_g.begin() + (size_t(r) * kGroups + g) * kN);
            }
        }
        CompareResult cg = compare_bf16(got_g.data(), ref_g.data(), ref_g.size());
        if (cg.mismatches > 0) any_mismatch = true;
        if (cg.invalid_want > 0) any_error = true;
        invalid_marks += unsigned(cg.invalid_got + cg.invalid_want);
        print_compare(kTest, "g3_n1024_k4096", m, "grouped", "pre17_ref", "bf16", cg, st_g, 0);

        // Direct grouped-vs-dense control on the same group-0 rows/weights.
        vector<hm_bf16> g0(size_t(m) * kN);
        for (unsigned r = 0; r < m; ++r)
            std::copy_n(got_g.begin() + size_t(r) * kGroups * kN, kN,
                        g0.begin() + size_t(r) * kN);
        CompareResult cdg = compare_bf16(g0.data(), got_d.data(), g0.size());
        if (cdg.mismatches > 0) any_mismatch = true;
        if (cdg.invalid_want > 0) any_error = true;
        invalid_marks += unsigned(cdg.invalid_got + cdg.invalid_want);
        print_compare(kTest, "g3_vs_g1_n1024_k4096", m, "grouped_g0", "dense", "bf16", cdg, st_g,
                      0);
    }

    // Shared-row prefix controls against the target-only width M=7.
    auto it7g = grouped_out.find(7u);
    auto it7d = dense_out.find(7u);
    if (it7g != grouped_out.end() && it7d != dense_out.end()) {
        for (unsigned m : m_list) {
            if (m == 7) continue;
            const unsigned rows = std::min(m, 7u);
            {
                const auto &got = grouped_out[m];
                const auto &want = it7g->second;
                CompareResult c = compare_bf16(got.data(), want.data(),
                                               size_t(rows) * kGroups * kN);
                if (c.mismatches > 0) any_mismatch = true;
                if (c.invalid_want > 0) any_error = true;
                invalid_marks += unsigned(c.invalid_got + c.invalid_want);
                print_compare(kTest, "g3_n1024_k4096", m, "grouped", "m7_prefix", "bf16", c,
                              HM_OK, 0);
            }
            {
                const auto &got = dense_out[m];
                const auto &want = it7d->second;
                CompareResult c = compare_bf16(got.data(), want.data(), size_t(rows) * kN);
                if (c.mismatches > 0) any_mismatch = true;
                if (c.invalid_want > 0) any_error = true;
                invalid_marks += unsigned(c.invalid_got + c.invalid_want);
                print_compare(kTest, "g1_n1024_k4096", m, "dense", "m7_prefix", "bf16", c, HM_OK,
                              0);
            }
        }
    }

    std::printf("{\"k\":\"summary\",\"test\":\"%s\",\"body\":\"fp8_linear\","
                "\"mismatch\":%d,\"misuse_failed\":%u,\"misuse_checks\":%u,"
                "\"invalid_marks\":%u,\"runtime_error\":%d}\n",
                kTest, any_mismatch ? 1 : 0, misuse.failed, misuse.checks, invalid_marks,
                any_error ? 1 : 0);
    if (any_misuse) return 2;
    if (any_error || invalid_marks) return 3;
    if (any_mismatch) return 1;
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    bool self_test = false, run = false;
    vector<unsigned> m_list = kDefaultM;
    unsigned oracle_rows = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) self_test = true;
        else if (std::strcmp(argv[i], "--run-device") == 0) run = true;
        else if (std::strcmp(argv[i], "--m-list") == 0 && i + 1 < argc) {
            if (!parse_m_list(argv[++i], m_list)) { usage(argv[0]); return 4; }
        } else if (std::strcmp(argv[i], "--oracle-rows") == 0 && i + 1 < argc) {
            char *end = nullptr;
            unsigned long v = std::strtoul(argv[++i], &end, 10);
            if (!end || *end != '\0' || v > kMaxM) { usage(argv[0]); return 4; }
            oracle_rows = unsigned(v);
        } else { usage(argv[0]); return 4; }
    }
    if (self_test == run) { usage(argv[0]); return 4; }
    if (self_test) return self_test_fp8() ? 0 : 1;
    return run_device(m_list, oracle_rows);
}
