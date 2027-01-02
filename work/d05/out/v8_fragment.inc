// ---- hip/common.hpp:66-75  BfFragment and other_half
using BfFragment = short __attribute__((ext_vector_type(16)));
__device__ inline BfFragment other_half(BfFragment v) {
    using Words = unsigned __attribute__((ext_vector_type(8)));
    auto u = __builtin_bit_cast(Words, v);
#pragma unroll
    for (int i = 0; i < 8; i++)
        u[i] = exchange<16>(u[i]);
    return __builtin_bit_cast(BfFragment, u);
}

