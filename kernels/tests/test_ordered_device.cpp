// Standalone device differential. The existing wide GEMM is a diagnostic
// control. Only the ordered projection is required to equal row-wise GEMV.
#include "ordered_cases.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

namespace {
void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP failure %s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}
void check(hm_status_t rc) {
    if (rc != HM_OK) {
        std::fprintf(stderr, "projection launch failed %d\n", rc);
        std::exit(2);
    }
}

bool compare(ordered_test::Shape s) {
    auto [m, n, k] = s;
    std::vector<hm_bf16> x(m * k), w(n * k);
    ordered_test::inputs(x, w, k);
    hm_bf16 *a, *b, *out;
    unsigned *err;
    check(hipMalloc(&a, x.size() * sizeof(*a)));
    check(hipMalloc(&b, w.size() * sizeof(*b)));
    check(hipMalloc(&out, (m * n + 16) * sizeof(*out)));
    check(hipMalloc(&err, sizeof(*err)));
    check(hipMemcpy(a, x.data(), x.size() * sizeof(*a), hipMemcpyHostToDevice));
    check(hipMemcpy(b, w.data(), w.size() * sizeof(*b), hipMemcpyHostToDevice));
    hm_context ctx{nullptr, err};
    auto run = [&](auto launch) {
        std::vector<hm_bf16> y(m * n + 16);
        check(hipMemset(err, 0, sizeof(*err)));
        check(hipMemset(out, 0xff, y.size() * sizeof(*out)));
        launch();
        check(hipMemcpy(y.data(), out, y.size() * sizeof(*out), hipMemcpyDeviceToHost));
        unsigned status;
        check(hipMemcpy(&status, err, sizeof(status), hipMemcpyDeviceToHost));
        if (status ||
            !std::all_of(y.begin(), y.begin() + m * n,
                         [](auto v) { return std::isfinite(ref::expand(v)); }) ||
            !std::all_of(y.begin() + m * n, y.end(), [](auto v) { return v == 0xffff; })) {
            std::fprintf(stderr, "invalid output or guard M=%u N=%u K=%u status=%u\n", m, n, k,
                         status);
            std::exit(2);
        }
        return y;
    };
    auto narrow = run([&] {
        for (unsigned r = 0; r < m; ++r)
            check(hm_bf16_gemv_bf16(ctx, a + r * k, b, out + r * n, n, k));
    });
    auto wide = run([&] { check(hm_bf16_gemm_bf16(ctx, a, b, out, m, n, k)); });
    auto ordered = run([&] { check(hm_bf16_gemm_ordered_bf16(ctx, a, b, out, m, n, k)); });
    check(hipFree(err));
    check(hipFree(out));
    check(hipFree(b));
    check(hipFree(a));
    unsigned diffs = 0, control = 0;
    for (unsigned i = 0; i < m * n; ++i) {
        control += narrow[i] != wide[i];
        if (narrow[i] == ordered[i]) continue;
        ++diffs;
        if (diffs == 1)
            std::fprintf(stderr, "first mismatch row=%u col=%u GEMV=%04x ordered=%04x\n", i / n,
                         i % n, narrow[i], ordered[i]);
    }
    std::printf("M=%u N=%u K=%u outputs=%u GEMV/ordered/default[0]=%04x/%04x/%04x "
                "ordered_diff=%u default_diff=%u\n",
                m, n, k, m * n, narrow[0], ordered[0], wide[0], diffs, control);
    return !diffs && (k <= 256 || narrow[0] == 0x3e00);
}
} // namespace

int main() {
    unsigned failures = 0;
    constexpr ordered_test::Shape cases[] = {
        {17, 512, 5120},  {18, 1, 32},    {23, 9, 288},     {24, 8, 256},   {31, 7, 224},
        {32, 1280, 5120}, {33, 17, 1280}, {63, 15, 4096},   {64, 16, 5120}, {65, 19, 5120},
        {127, 3, 96},     {128, 8, 512},  {129, 9, 544},    {255, 1, 32},   {256, 64, 512},
        {257, 7, 5120},   {511, 5, 1056}, {512, 512, 5120},
    };
    for (auto s : cases) failures += !compare(s);
    return failures != 0;
}
