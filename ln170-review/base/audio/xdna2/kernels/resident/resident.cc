#include "../gemm_bf16_mac_elem_64.cc"

// The third RTP word selects the bias epilogue for the entire invocation.
// Unbiased GEMMs leave the suffix unread, including when the sum is signed zero.
extern "C" int hm_audio_acc(const bfloat16 *__restrict a, const v64bfloat16 *__restrict b,
                             v64accfloat *__restrict partial, const volatile int *__restrict shape,
                             int tile) {
    const int tiles = hm_aie2p_gemm_bf16_4x64_acc(a, b, partial, shape, tile);
    if (tile + 1 == tiles && shape[2]) {
        const auto one = splat(bfloat16(1.0f));
        const auto bias = b[64];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            partial[i] = mac_elem_64(one, bias, partial[i]);
    }
    return tiles;
}
