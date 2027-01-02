#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>

// Always-on test assertions (never compiled out under -DNDEBUG).
#define HM_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "HM_CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

#define HM_CHECK_NEAR(a, b, tol)                                                                   \
    do {                                                                                           \
        const double hm_a_ = static_cast<double>(a);                                               \
        const double hm_b_ = static_cast<double>(b);                                               \
        const double hm_diff_ = std::fabs(hm_a_ - hm_b_);                                          \
        if (!(hm_diff_ <= static_cast<double>(tol))) {                                             \
            std::fprintf(stderr, "HM_CHECK_NEAR failed at %s:%d: |%.9g - %.9g| = %.9g > %.9g\n",   \
                         __FILE__, __LINE__, hm_a_, hm_b_, hm_diff_, static_cast<double>(tol));    \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)
