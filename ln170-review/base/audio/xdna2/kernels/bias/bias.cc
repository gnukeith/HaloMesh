// Keep the K reduction and final BF16 conversion identical to the unbiased graph.
#include "../gemm_bf16_mac_elem_64.cc"

// Each B packet ends in 64 extra BF16 lanes. Only the last packet's suffix
// participates, after the final valid K, while all four sums are still FP32.
extern "C" int hm_bias_acc(const bfloat16 *__restrict a, const v64bfloat16 *__restrict b,
                            v64accfloat *__restrict partial, const volatile int *__restrict shape,
                            int tile) {
    const int tiles = hm_aie2p_gemm_bf16_4x64_acc(a, b, partial, shape, tile);
    if (tile + 1 == tiles) {
        const auto one = splat(bfloat16(1.0f));
        const auto bias = b[64];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            partial[i] = mac_elem_64(one, bias, partial[i]);
    }
    return tiles;
}
