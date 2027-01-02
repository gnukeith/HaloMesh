// Standalone input-side control for a BF16 attention projection, N=512 K=5120.
#include "reference.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

static void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "HIP error %s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}

int main() {
    constexpr unsigned k = 5120, n = 512, rows = 17;
    std::vector<hm_bf16> x(k * rows, ref::bf(1)), w(k * n);
    // A single nonzero product per K16 slice. Columns 0 and 256 feed
    // the same lane and FMA chain in the small-row projection.
    w[0] = ref::bf(.5f);
    w[16] = ref::bf(-.5f);
    w[32] = ref::bf(.125f);
    w[48] = ref::bf(0x1p-11f);
    w[256] = ref::bf(0x1p-13f);
    for (unsigned r = 0; r < rows; ++r) {
        x[r * k] = x[r * k + 16] = ref::bf(2);
        x[r * k + 256] = ref::bf(0x1p-12f);
    }
    hm_bf16 *a, *b, *y;
    uint32_t *error;
    check(hipMalloc(&a, x.size() * 2));
    check(hipMalloc(&b, w.size() * 2));
    check(hipMalloc(&y, rows * n * 2));
    check(hipMalloc(&error, sizeof(uint32_t)));
    check(hipMemset(error, 0, sizeof(uint32_t)));
    check(hipMemcpy(a, x.data(), x.size() * 2, hipMemcpyHostToDevice));
    check(hipMemcpy(b, w.data(), w.size() * 2, hipMemcpyHostToDevice));
    hm_context ctx{nullptr, error};
    // At M=1 the +2^-25 term rounds away at 1. The remaining
    // 1/8 + 2^-11 is a BF16 midpoint and ties to 1/8.
    int result = 0;
    for (unsigned m = 1; m <= rows; ++m) {
        check(hipMemset(y, 0xff, rows * n * 2));
        auto rc = m == 1 ? hm_bf16_gemv_bf16(ctx, a, b, y, n, k)
                         : hm_bf16_gemm_bf16(ctx, a, b, y, m, n, k);
        hm_bf16 value;
        uint32_t status;
        check(hipMemcpy(&value, y, sizeof(value), hipMemcpyDeviceToHost));
        check(hipMemcpy(&status, error, sizeof(status), hipMemcpyDeviceToHost));
        if (rc != HM_OK || status || !std::isfinite(ref::expand(value))) {
            std::fprintf(stderr, "projection M=%u launch=%d device=%u value=%04x\n", m, rc, status,
                         value);
            result = 2;
            break;
        }
        std::printf("projection M=%u first=%04x\n", m, value);
        if (value != ref::bf(.125f)) result = 1;
    }
    check(hipFree(error));
    check(hipFree(y));
    check(hipFree(b));
    check(hipFree(a));
    return result;
}
