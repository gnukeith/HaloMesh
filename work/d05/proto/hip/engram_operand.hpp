#pragma once
// Engram operand plane: the producer rounds each 32-value activation group
// once, so the projection kernels do not repeat it.
//
// The Engram producer already materialises the 2048-value BF16 row, and every
// output-column tile of the projection then repeats peak -> activation_scale
// -> round_e4m3 on the same group: 3200, 1600, 400 or 200 times per row. Those
// three steps depend on no output column, weight, peer or user, so the producer
// runs them once and stores the rounded operand beside the group's biased
// exponent byte: 32 BF16 codes plus one byte, 65 B per group, against the 64 B
// the stock consumer reads and converts again.
//
// Nothing here is a cache. There is no key, no lookup, no eviction, no
// cross-request or cross-user state, and no weight is touched.
//
// Requires common.hpp for hm::reject and wave.hpp for hm::maximum; every
// including translation unit has both.
#include <cmath>
#include <cstdint>
#include "formats.hpp"

// formats.hpp undefines HM_INLINE on the way out, so this header carries its own.
#ifdef __HIPCC__
#define HM_OP_INLINE __host__ __device__ __forceinline__
#else
#define HM_OP_INLINE inline
#endif

namespace hm {

// The one shape that has an operand specialisation: Engram rows.
constexpr unsigned operand_rows = 256, operand_n = 25600, operand_k = 2048;

// The group scale is always a normal positive power of two, so one biased
// exponent byte reproduces activation_scale() bit for bit. Only bytes 105..247
// are reachable, which host/diff.cpp proves over the whole 16-bit activation
// space, so no byte has to be reserved.
HM_OP_INLINE uint8_t operand_scale_byte(float sx) { return uint8_t(bits(sx) >> 23); }
HM_OP_INLINE float operand_scale_value(uint8_t e) { return real(uint32_t(e) << 23); }

// The scale a zero strip produces in the stock path. A masked tile must not
// read outside the operand plane, so it takes this byte instead.
HM_OP_INLINE uint8_t operand_floor_byte() {
    return operand_scale_byte(activation_scale(fmaxf(1.e-4f, 0.f)));
}

// Which kernel a row count selects. This repeats the stock launch_gemv and
// launch_gemm rules at the one shape that has an operand specialisation, so a
// change to either must be mirrored here; host/diff.cpp checks every row count
// against the stock rules. k is fixed, so blocks is always 64: the GEMV takes
// 32 lanes and small_gemm takes eight waves.
enum class OperandKernel { gemv, small1, small2, gemm64, gemm128 };
HM_OP_INLINE OperandKernel operand_kernel(unsigned rows) {
    if (rows == 1) return OperandKernel::gemv;
    unsigned cols = gemm_cols(rows, operand_n);
    if (cols == 16) return rows > 16 ? OperandKernel::small2 : OperandKernel::small1;
    return cols == 64 ? OperandKernel::gemm64 : OperandKernel::gemm128;
}
} // namespace hm
#undef HM_OP_INLINE
