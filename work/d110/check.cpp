#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "halomesh_engine.h"

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

#include "kv.inc"
#include "struct.inc"
#ifndef PROD_FILE
#define PROD_FILE "prod.inc"
#endif
#include PROD_FILE
#include "math.inc"

static void run_permanent_tests() {
#include "sim.inc"
#include "tests.inc"
}

int main() {
    run_permanent_tests();
    std::puts("d110 permanent tests passed");
    return 0;
}
