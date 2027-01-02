// Host-only qualification of the Engram operand instrument. hip/formats.hpp and
// hip/engram_operand.hpp are plain C++ when __HIPCC__ is undefined, so this runs
// without a GPU and is compiled in both A/B arms. It refuses to build unless the
// build made an explicit arm choice, and it reports the arm it was compiled for.
#include "../../hip/engram_operand.hpp"

#include <cstdio>

#ifndef HM_ENGRAM_OPERAND_ARM
#error "HM_ENGRAM_OPERAND_ARM must be defined by the build (0 stock, 1 operand arm)"
#endif

namespace {

unsigned failures = 0;

void expect(bool ok, const char *what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}

} // namespace

int main() {
    // One 2048-value row is 64 groups of 32, so a plane row is 64 scale bytes
    // and the largest index a projection can read is 255 * 64 + 63.
    expect(hm::operand_rows == 256u && hm::operand_k == 2048u && hm::operand_n == 25600u,
           "operand geometry is the Engram row shape");
    expect(hm::operand_k % 32u == 0u && hm::operand_k / 32u == 64u, "64 groups per row");
    const size_t plane = size_t(hm::operand_rows) * hm::operand_k;
    expect(plane * 2u == 1048576u, "operand plane is 1 MiB");
    expect(plane / 32u == 16384u, "scale plane is 16 KiB");
    expect(size_t(hm::operand_rows - 1) * 64u + 63u == plane / 32u - 1u,
           "largest scale index is inside the plane");

    // The stored biased exponent must reproduce activation_scale bit for bit
    // over every reachable peak and must never land on a reserved byte. The
    // peak is clamped to 1e-4 from below and reaches +inf from above.
    expect(hm::operand_floor_byte() == 105u, "a zero strip keeps the 1e-4 floor scale");
    expect(hm::operand_scale_byte(hm::activation_scale(1.0e-4f)) == 105u, "floor peak byte");
    expect(hm::operand_scale_byte(hm::activation_scale(3.402823466e38f)) == 247u,
           "largest finite peak byte");
    expect(hm::operand_scale_byte(hm::activation_scale(INFINITY)) == 247u, "+inf peak byte");
    float peak = 1.0e-4f;
    for (unsigned step = 0; step < 200000u && peak < 3.0e38f; ++step) {
        const float sx = hm::activation_scale(peak);
        const unsigned byte = hm::operand_scale_byte(sx);
        if (byte < 105u || byte > 247u) {
            expect(false, "biased exponent stays in 105..247");
            break;
        }
        if (hm::bits(hm::operand_scale_value(uint8_t(byte))) != hm::bits(sx)) {
            expect(false, "scale byte round-trips activation_scale");
            break;
        }
        peak *= 1.0009765625f;
    }

    // At this width the stock launcher picks 16-column tiles only for m <= 32,
    // so its small_gemm always runs eight waves. The operand producer depends
    // on that when it chooses the peak width.
    for (unsigned rows = 1; rows <= hm::operand_rows; ++rows) {
        const unsigned cols = hm::gemm_cols(rows, hm::operand_n);
        if (cols == 16u) expect(rows <= 32u, "16-column tiles stay inside 32 rows");
        const hm::OperandKernel kernel = hm::operand_kernel(rows);
        if (rows == 1u)
            expect(kernel == hm::OperandKernel::gemv, "one row uses the GEMV");
        else if (cols == 16u)
            expect(kernel == (rows > 16u ? hm::OperandKernel::small2 : hm::OperandKernel::small1),
                   "16-column tiles pick the matching band count");
        else
            expect(kernel == (cols == 64u ? hm::OperandKernel::gemm64 : hm::OperandKernel::gemm128),
                   "wide tiles pick the matching column count");
        // The producer must combine peaks over the width the projection uses.
        expect(hm::operand_half_peak(rows) ==
                   (kernel == hm::OperandKernel::small1 || kernel == hm::OperandKernel::small2),
               "producer peak width follows the projection kernel");
    }

    std::printf("engram operand arm %d: %s\n", HM_ENGRAM_OPERAND_ARM,
                HM_ENGRAM_OPERAND_ARM
                    ? "operand plane drives the unpadded Engram projection"
                    : "stock Engram producer and projection, no operand plane reserved");
    if (failures) {
        std::fprintf(stderr, "%u check(s) failed\n", failures);
        return 1;
    }
    return 0;
}
