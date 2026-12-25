#pragma once

#include <cstddef>

namespace hm::ocr::detail {

using std::size_t;

// Preserve the two independent FP32 accumulators of the padded vision
// value reduction. All inputs are BF16 values represented in FP32.
template <size_t Rows, size_t Cols>
void weighted_value_tile(const float *weights, const float *v, float *out, size_t n, size_t width) {
    for (size_t col = 0; col < width; col += Cols) {
        float even[Rows][Cols]{}, odd[Rows][Cols]{};
        size_t k = 0;
        for (; k + 1 < n; k += 2) {
            const float *row = v + k * width + col;
            for (size_t r = 0; r < Rows; ++r) {
                for (size_t j = 0; j < Cols; ++j) {
                    even[r][j] += weights[r * n + k] * row[j];
                    odd[r][j] += weights[r * n + k + 1] * row[width + j];
                }
            }
        }
        for (size_t r = 0; r < Rows; ++r) {
            if (k < n) {
                const float *row = v + k * width + col;
                for (size_t j = 0; j < Cols; ++j) even[r][j] += weights[r * n + k] * row[j];
            }
            for (size_t j = 0; j < Cols; ++j) out[r * width + col + j] = even[r][j] + odd[r][j];
        }
    }
}

inline void weighted_values(const float *weights, const float *v, float *out, size_t rows, size_t n,
                     size_t width) {
    size_t r = 0;
    // Two queries share one pass over a 72-channel SigLIP head padded to 80.
    if (width == 80) {
        for (; r + 1 < rows; r += 2)
            weighted_value_tile<2, 80>(weights + r * n, v, out + r * width, n, width);
    }
    for (; r < rows; ++r)
        weighted_value_tile<1, 16>(weights + r * n, v, out + r * width, n, width);
}

} // namespace hm::ocr::detail
