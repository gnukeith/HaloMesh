#include "bench_check.hpp"
#include "ordered_cases.hpp"
#include "../hip/ordered.hpp"

namespace {
using Tile = hm::OrderedProjection;
using ordered_test::Shape;

void arguments() {
    alignas(16) hm_bf16 x[32]{}, w[32]{}, y[32]{};
    unsigned error = 0;
    hm_context ctx{nullptr, &error};
    auto invalid = [](hm_status_t rc) {
        if (rc != HM_INVALID_ARGUMENT) fail("invalid ordered projection accepted");
    };
    for (Shape s : {Shape{0, 1, 32}, {16, 1, 32}, {513, 1, 32}, {17, 0, 32},
                    {17, INT32_MAX / 32 + 1, 32}, {17, 1, 0}, {17, 1, 16}, {17, 1, 33}})
        invalid(hm_bf16_gemm_ordered_bf16(ctx, x, w, y, s.m, s.n, s.k));
    invalid(hm_bf16_gemm_ordered_bf16({}, x, w, y, 17, 1, 32));
    invalid(hm_bf16_gemm_ordered_bf16(ctx, x + 1, w, y, 17, 1, 32));
    invalid(hm_bf16_gemm_ordered_bf16(ctx, x, w + 1, y, 17, 1, 32));
    invalid(hm_bf16_gemm_ordered_bf16(ctx, x, w, nullptr, 17, 1, 32));
    if (error) fail("invalid projection enqueued");
}

void check(Shape s) {
    auto [m, n, k] = s;
    vector<hm_bf16> x(m * k), w(n * k);
    ordered_test::inputs(x, w, k);
    for (unsigned row = 0; row < m; row += Tile::rows) {
        for (unsigned col = 0; col < n; col += Tile::cols) {
            unsigned nr = std::min(Tile::rows, m - row), nc = std::min(Tile::cols, n - col);
            Tile lanes[32];
            for (unsigned l = 0; l < 32; ++l)
                lanes[l].accumulate(x.data() + row * k, w.data() + col * k, nr, nc, k, l);
            for (unsigned r = 0; r < nr; ++r) {
                for (unsigned c = 0; c < nc; ++c) {
                    // Independent scalar GEMV mapping, including lanes with no K tail.
                    float parts[32][4]{}, want[32], got[32];
                    for (unsigned j = 0; j < k; ++j) {
                        float &a = parts[j / 8 % 32][j % 4];
                        a = std::fma(ref::expand(w[(col + c) * k + j]),
                                     ref::expand(x[(row + r) * k + j]), a);
                    }
                    for (unsigned l = 0; l < 32; ++l) {
                        auto &v = lanes[l].acc[r][c];
                        auto &p = parts[l];
                        for (unsigned i = 0; i < 4; ++i)
                            if (hm::bits(v[i]) != hm::bits(p[i])) fail("GEMV chain mismatch");
                        want[l] = (p[0] + p[1]) + (p[2] + p[3]);
                        got[l] = hm::dense_sum(v);
                    }
                    for (unsigned step = 16; step; step /= 2)
                        for (unsigned l = 0; l < step; ++l) {
                            want[l] += want[l + step];
                            got[l] += got[l + step];
                        }
                    if (hm::bits(got[0]) != hm::bits(want[0]) || hm::bf16(got[0]) != ref::bf(want[0]))
                        fail("ordered FP32 or BF16 mismatch");
                    if (k > 256 && row + r == 0 && col + c == 0 && hm::bf16(got[0]) != 0x3e00)
                        fail("lost narrow BF16 midpoint");
                }
            }
        }
    }
}
} // namespace

int main() {
    arguments();
    size_t outputs = 0;
    auto run = [&](Shape s) {
        check(s);
        outputs += s.m * s.n;
    };
    for (unsigned m = 17; m <= 512; ++m)
        run({m, 1 + m % 9, 32 * (1 + m % 8)});
    for (Shape s : {Shape{17, 3, 5120}, {23, 9, 288}, {32, 8, 1280}, {65, 5, 4096},
                    {257, 3, 5120}, {511, 1, 1056}, {512, 7, 5120}})
        run(s);
    std::printf("ordered M=17..512: %zu outputs, %zu FP32 chains exact\n", outputs, outputs * 128);
}
