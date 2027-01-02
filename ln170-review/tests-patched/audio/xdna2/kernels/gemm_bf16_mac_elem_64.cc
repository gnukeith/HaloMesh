// Peano supplies the AIE2p intrinsics as target builtins.
#if !defined(__AIE_ARCH__) || __AIE_ARCH__ != 21
#error "This microkernel requires AIE2p"
#endif

static inline v64bfloat16 splat(bfloat16 x) {
    const auto half = broadcast_to_v32bfloat16(x);
    return concat(half, half);
}

// The first pair of FIFO acquires fences the shape update. Read the RTP here,
// inside the call using those buffers, so the optimizer cannot hoist the load.
extern "C" int hm_aie2p_gemm_bf16_4x64_acc(
    const bfloat16 *__restrict a, const v64bfloat16 *__restrict b,
    v64accfloat *__restrict partial, const volatile int *__restrict shape, int tile) {
    const int tiles = shape[0];
    const int valid = tile + 1 == tiles ? shape[1] : 64;
    const auto zero = broadcast_zero_to_v64accfloat();
    auto p0 = tile ? partial[0] : zero;
    auto p1 = tile ? partial[1] : zero;
    auto p2 = tile ? partial[2] : zero;
    auto p3 = tile ? partial[3] : zero;
    for (int k = 0; k < valid; ++k) {
        const auto w = b[k];
        p0 = mac_elem_64(splat(a[4 * k]), w, p0);
        p1 = mac_elem_64(splat(a[4 * k + 1]), w, p1);
        p2 = mac_elem_64(splat(a[4 * k + 2]), w, p2);
        p3 = mac_elem_64(splat(a[4 * k + 3]), w, p3);
    }
    partial[0] = p0;
    partial[1] = p1;
    partial[2] = p2;
    partial[3] = p3;
    return tiles;
}

extern "C" void hm_aie2p_gemm_bf16_4x64_finalize(
    const v32accfloat *__restrict partial, v32bfloat16 *__restrict c) {
    set_rnd(rnd_conv_even);
#pragma clang loop unroll(full)
    for (int i = 0; i < 8; ++i)
        c[i] = to_v32bfloat16(partial[i]);
}
