#pragma once
#include <algorithm>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <strings.h>
#include <type_traits>
#include <utility>
#include <vector>

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "failure line %d %s\n", __LINE__, #cond);     \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

using U = uint32_t;
static inline U raw(float x) { return std::bit_cast<U>(x); }
static inline float val(U x) { return std::bit_cast<float>(x); }
