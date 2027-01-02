#pragma once
#include "reference.hpp"
#include <random>

namespace ordered_test {
struct Shape {
    unsigned m, n, k;
};

// Binary fractions with different exponents make reordering observable.
inline void inputs(std::vector<hm_bf16> &x, std::vector<hm_bf16> &w, unsigned k) {
    std::mt19937 rng(k);
    for (auto *array : {&x, &w})
        for (auto &v : *array) {
            int mantissa = int(rng() % 513) - 256;
            v = ref::bf(std::ldexp(float(mantissa), -7 - int(rng() % 15)));
        }
    if (k <= 256) return;
    // Lane 0 loses the last product (2^-25) when adding it to 1.
    // A sequential K16 reduction cancels the 1 first and crosses a BF16 midpoint.
    std::fill_n(w.begin(), k, 0);
    w[0] = ref::bf(.5f);
    w[16] = ref::bf(-.5f);
    w[32] = ref::bf(.125f);
    w[48] = ref::bf(0x1p-11f);
    w[256] = ref::bf(0x1p-13f);
    x[0] = x[16] = ref::bf(2.f);
    x[32] = x[48] = ref::bf(1.f);
    x[256] = ref::bf(0x1p-12f);
}
} // namespace ordered_test
