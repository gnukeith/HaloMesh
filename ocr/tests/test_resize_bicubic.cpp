#include "test_common.hpp"
#include "vision.hpp"

#include <stdexcept>
#include <vector>

using hm::ocr::resize_bicubic_rgb8;

namespace {

using Bytes = std::vector<uint8_t>;

// Independent Pillow 13.0.0 RGB Image.resize(..., Resampling.BICUBIC) outputs.
// Deliberately leave the final row unpadded, as for a crop ending at the page edge.
void check(uint32_t w, uint32_t h, uint32_t u, uint32_t v, const Bytes &expected) {
    for (uint32_t pad : {0u, 7u}) {
        const uint32_t stride = w * 3 + pad;
        Bytes rgb((h - 1) * stride + w * 3, 0xa5), out;
        for (uint32_t y = 0; y < h; ++y)
            for (uint32_t x = 0; x < w * 3; ++x)
                rgb[y * stride + x] = static_cast<uint8_t>((y * w * 3 + x) * 73 + 19);
        resize_bicubic_rgb8(rgb.data(), w, h, stride, u, v, out);
        HM_CHECK(out == expected);
        resize_bicubic_rgb8(rgb.data(), w, h, stride, w, h, out);
        HM_CHECK(out.size() == w * h * 3);
        for (uint32_t i = 0; i < w * h * 3; ++i)
            HM_CHECK(out.at(i) == static_cast<uint8_t>(i * 73 + 19));
    }
}

void invalid(const uint8_t *src, uint32_t w, uint32_t h, uint32_t stride, uint32_t u, uint32_t v) {
    Bytes out{42};
    try {
        resize_bicubic_rgb8(src, w, h, stride, u, v, out);
        HM_CHECK(false);
    } catch (const std::invalid_argument &) {
        HM_CHECK(out == Bytes{42});
    }
}

} // namespace

int main() {
    check(2, 3, 3, 2, {78, 55, 145, 151, 91, 119, 223, 126, 92,
                       163, 129, 32, 137, 165, 105, 110, 200, 177});
    // Equality at the pass-order boundary and one row beyond it.
    check(3, 4, 2, 2, {111, 151, 105, 162, 93, 135, 115, 119, 120, 138, 149, 89});
    check(3, 4, 2, 1, {114, 134, 113, 151, 122, 111});
    check(2, 2, 3, 3, {0, 100, 172, 125, 70, 152, 255, 40, 131,
                       104, 49, 130, 156, 101, 110, 207, 152, 89,
                       216, 0, 88, 187, 132, 68, 156, 255, 47});
    check(2, 1, 4, 1, {0, 95, 168, 64, 84, 157, 193, 63, 136, 255, 52, 125});
    check(1, 2, 1, 4, {0, 95, 168, 64, 84, 157, 193, 63, 136, 255, 52, 125});
    check(3, 3, 1, 1, {127, 122, 125});
    check(16384, 1, 3, 1, {127, 127, 127, 128, 128, 128, 128, 128, 128});
    check(1, 16384, 1, 3, {127, 127, 127, 128, 128, 128, 128, 128, 128});

    const uint8_t src[6]{};
    invalid(nullptr, 1, 1, 3, 1, 1);
    invalid(src, 0, 1, 3, 1, 1);
    invalid(src, 1, 0, 3, 1, 1);
    invalid(src, 1, 1, 3, 0, 1);
    invalid(src, 1, 1, 3, 1, 0);
    invalid(src, 2, 1, 5, 2, 1);
    invalid(src, UINT32_MAX, 1, UINT32_MAX, 1, 1);
    invalid(src, 1, 16385, 3, 1, 1);
    invalid(src, 4096, 4097, 12288, 1, 1);
    invalid(src, 1, 1, 3, 16385, 1);
    invalid(src, 1, 1, 3, 4097, 4096);
    invalid(src, 1, 1, 3, UINT32_MAX, UINT32_MAX);
}
