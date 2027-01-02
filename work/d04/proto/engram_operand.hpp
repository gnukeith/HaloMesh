#pragma once
// D04 prototype: compute-once Engram activation operand.
//
// The Engram producer already materialises the 2048-value BF16 row. The three
// Engram consumers (gemv at M=1, small_gemm at M<=32, gemm at M>32) then redo
// peak -> activation_scale -> round_e4m3 for the same 32-value group once per
// output-column tile: 3200, 1600, 400 or 200 times per row. Those three steps
// depend on no output column, weight, peer or user, so the producer can run
// them once and store the already rounded operand.
//
// Two operand planes are defined so the trade-off can be measured, not argued:
//   pre-expanded  32 BF16 codes + 1 biased exponent byte = 65 B/group
//   packed        32 E4M3 codes  + 1 biased exponent byte = 33 B/group
// The stock consumer reads 64 B/group and recomputes.
//
// Nothing here is a cache. There is no key, no lookup, no eviction, no
// cross-request or cross-user state, and no weight is touched.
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

// The group scale is always a normal positive power of two, so one biased
// exponent byte reproduces activation_scale() bit for bit. Only bytes
// 105..247 are reachable, which the differential proves over the whole
// 16-bit activation space, so no byte has to be reserved.
HM_OP_INLINE uint8_t operand_scale_byte(float sx) { return uint8_t(bits(sx) >> 23); }
HM_OP_INLINE float operand_scale_byte_value(uint8_t e) { return real(uint32_t(e) << 23); }

// The scale a zero strip produces in the stock path. A masked tile must not
// read outside the operand plane, so it takes this byte instead.
HM_OP_INLINE uint8_t operand_floor_byte() {
    return operand_scale_byte(activation_scale(fmaxf(1.e-4f, 0.f)));
}

// Verbatim twin of linear.hip peak<8>, kept here so the producer does not
// depend on a device-only header. host/diff.cpp proves the two agree on every
// 16-bit input, so the duplication cannot drift.
template <int Count, class Vector > HM_OP_INLINE float operand_strip_peak(Vector v, uint32_t *err) {
    unsigned high = 0;
    for (int i = 0; i < Count; i++) high = high > (unsigned(v[i]) & 0x7fffu)
                                             ? high : (unsigned(v[i]) & 0x7fffu);
    if (high >= 0x7f80u) reject(err);
    return fmaxf(1.e-4f, expand(uint16_t(high)));
}

// ---- pre-expanded arm ----------------------------------------------------
// The producer stores the round_e4m3 result itself, so the consumer performs
// no arithmetic on the operand at all.
HM_OP_INLINE uint16_t operand_expand_one(uint16_t v, float inv) {
    return round_e4m3(expand(v) * inv);
}

// ---- packed arm ----------------------------------------------------------
// The operand the consumer uses is round_e4m3(expand(v) * inv): it is already
// divided by the group scale, and the consumer multiplies the partial back by
// sx afterwards. So the operand is itself an E4M3 grid point in [0, 448] and
// the packed code needs no exponent arithmetic at all. The exponent byte plane
// still carries sx, separately.
//
// +-0 keeps its sign. E4M3 cannot hold +-inf or NaN, so those operands are
// written as the E4M3 NaN encoding and the consumer detects them with the
// existing fp8_nan_flags idiom: no second plane, no reserved exponent byte,
// and the cold path re-reads the BF16 row.
HM_OP_INLINE uint8_t operand_pack_code(uint16_t code) {
    unsigned mag = code & 0x7fffu, sign = (code >> 8) & 0x80u;
    if (!mag) return uint8_t(sign);
    if (mag >= 0x7f80u) return uint8_t(sign | 0x7fu);   // inf or NaN, escaped
    unsigned ef = mag >> 7, mf = mag & 0x7fu;
    // E4M3 normals have BF16 exponent field 121..135 and map to E = ef - 120.
    // E4M3 subnormals are the multiples of 2^-9 below 2^-6, whose BF16
    // exponent field is 118, 119 or 120 depending on the multiple, so the
    // multiple is recovered arithmetically instead of by a single shift.
    if (ef <= 120u) return uint8_t(sign | (((128u + mf) << (ef - 118u)) >> 7));
    return uint8_t(sign | ((ef - 120u) << 3) | (mf >> 4));
}
HM_OP_INLINE bool operand_escape_word(unsigned word) {
    return (fp8_nan_flags(word) & 0x80808080u) != 0u;
}

// Inverse of operand_pack_code. fp8_bf16x4 is v8's own E4M3 decode, so the two
// directions of this arm do not share a hand-written table, and because no
// exponent is added there is no zero mask and no packed-lane add.
HM_OP_INLINE uint16_t operand_unpack_code(uint8_t e) {
    return uint16_t(fp8_bf16x4(unsigned(e)).lo & 0xffffu);
}
HM_OP_INLINE BfPairs operand_unpack_x4(unsigned word) { return fp8_bf16x4(word); }

// ---- producer ------------------------------------------------------------
// One wave32 owns one 32-value group, because the producer keeps the stock
// lane assignment (thread d owns element d of a 256-value column). The peak is
// taken per 8-value strip with the 1e-4 floor applied per strip, exactly as
// the consumer does: a single 32-lane maximum would differ when one strip
// holds a NaN, because fmaxf(1e-4f, NaN) hides that strip's magnitude.
struct OperandGroup {
    uint16_t code[32];
    uint8_t exponent;
    uint8_t packed[32];
    bool escape;
};
} // namespace hm
