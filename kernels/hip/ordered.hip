#include "common.hpp"
#include "ordered.hpp"

namespace {
using namespace hm;
constexpr unsigned waves = 4;

__global__ void ordered_projection(const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y, unsigned m,
                                   unsigned n, unsigned k, unsigned *err) {
    using Tile = OrderedProjection;
    unsigned lane = threadIdx.x % 32;
    unsigned row = blockIdx.y * Tile::rows;
    unsigned col = (blockIdx.x * waves + threadIdx.x / 32) * Tile::cols;
    if (col >= n) return;
    unsigned nr = min(Tile::rows, m - row), nc = min(Tile::cols, n - col);
    Tile tile;
    tile.accumulate(x + size_t(row) * k, w + size_t(col) * k, nr, nc, k, lane);
#pragma unroll
    for (unsigned r = 0; r < Tile::rows; ++r) {
        if (r >= nr) break;
#pragma unroll
        for (unsigned c = 0; c < Tile::cols; ++c) {
            if (c >= nc) break;
            float v = sum_wave(dense_sum(tile.acc[r][c]));
            if (!lane) store(y, HM_BF16, size_t(row + r) * n + col + c, v, err);
        }
    }
}
} // namespace

hm_status_t hm_bf16_gemm_ordered_bf16(hm_context c, const hm_bf16 *x, const hm_bf16 *w, hm_bf16 *y,
                                       unsigned m, unsigned n, unsigned k) {
    if (!valid(c) || !aligned(x) || !aligned(w) || !aligned(y, 2) || m < 17 || m > 512 ||
        !n || n > INT32_MAX / 32 || !k || k % 32)
        return HM_INVALID_ARGUMENT;
    constexpr unsigned cols = waves * OrderedProjection::cols, rows = OrderedProjection::rows;
    dim3 grid((n + cols - 1) / cols, (m + rows - 1) / rows);
    ordered_projection<<<grid, 32 * waves, 0, stream(c)>>>(x, w, y, m, n, k, c.device_error);
    return launched();
}
