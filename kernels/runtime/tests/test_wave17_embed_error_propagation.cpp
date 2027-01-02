// Host-side error-propagation check for runtime_ops.hip::embed_gather.
// Invalid HMZ3-v2 embed views must return an error from embed_gather instead
// of silently succeeding; rows==0 remains a successful no-op.
#include <hip/hip_runtime.h>

#include "runtime_internal.hpp"

#include <cstdint>
#include <cstdio>

using hmrt::TensorRef;

static int g_checks = 0;
static int g_failures = 0;

static void check(bool ok, const char *label) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", label);
    }
}

int main() {
    uint32_t device_error = 0;
    hmrt::ops::set_ctx(nullptr, &device_error);
    uint16_t out[64]{};
    TensorRef bad{};
    bad.rows = 1;
    bad.cols = 32;
    bad.col_off = 0;
    bad.is_zip3_v2 = true;

    check(hmrt::ops::embed_gather(bad, 1, nullptr, out, 32, 0) == HM_ENGINE_E_INVALID,
          "invalid HMZ3-v2 embed view returns E_INVALID");
    check(hmrt::ops::embed_gather(bad, 0, nullptr, out, 32, 0) == HM_ENGINE_OK,
          "zero-row embed_gather remains a no-op");

    // Structurally valid pointers make valid_zip3_v2() pass; the v2 host
    // validation then rejects col_off + cols > out_cols and must propagate.
    alignas(16) uint8_t dummy[256]{};
    TensorRef bad_cols{};
    bad_cols.rows = 1;
    bad_cols.cols = 32;
    bad_cols.col_off = 32;
    bad_cols.is_zip3_v2 = true;
    bad_cols.zip3_v2.sign_mantissa = dummy;
    bad_cols.zip3_v2.planes = reinterpret_cast<const uint32_t *>(dummy + 64);
    bad_cols.zip3_v2.super_prefix = reinterpret_cast<const uint32_t *>(dummy + 128);
    bad_cols.zip3_v2.exponents = dummy + 192;
    bad_cols.zip3_v2.first = 0;
    check(hmrt::ops::embed_gather(bad_cols, 1, nullptr, out, 32, 0) == HM_ENGINE_E_INVALID,
          "embed_gather propagates HMZ3-v2 column-range validation failure");

    std::printf("EMBED ERROR PROPAGATION SUMMARY checks=%d failures=%d\n", g_checks, g_failures);
    std::printf("{\"correct\": %s}\n", g_failures == 0 ? "true" : "false");
    return g_failures ? 1 : 0;
}
