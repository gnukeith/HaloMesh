// ---- runtime/src/runtime_ops.hip:12-43  ops bits real expand bf16 e8m0 fp8
__device__ __forceinline__ uint32_t bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}
__device__ __forceinline__ float real(uint32_t u) {
    return __builtin_bit_cast(float, u);
}
__device__ __forceinline__ float expand(uint16_t b) {
    return real(uint32_t(b) << 16);
}
__device__ __forceinline__ uint16_t bf16(float f) {
    uint32_t u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float e8m0(uint8_t s) {
    if (s == 255) return real(0x7fc00000u);
    return real(s ? uint32_t(s) << 23 : 0x00400000u);
}
__device__ __forceinline__ uint8_t ceil_scale(float x) {
    return uint8_t((bits(x) + 0x7fffffu) >> 23);
}
__device__ __forceinline__ float fp8(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? bits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return real(mag | ((u & 128u) << 24));
}
__device__ __forceinline__ float fp4(unsigned u) {
    unsigned m = u & 7u;
    unsigned mag = m < 2u ? m * 0x3f000000u : (252u + m) << 22;
    return real(mag | ((u & 8u) << 28));
}
