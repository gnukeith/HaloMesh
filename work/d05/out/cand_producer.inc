// ---- runtime/src/runtime_ops.hip:767-801  operand producer kernel
__global__ void k_dequant_engram_operand(const uint8_t *payload, uint16_t *operand,
                                         uint8_t *operand_scale, const DecodeState *decode,
                                         unsigned layer, const uint64_t *guard, uint32_t *err) {
    uint32_t r = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    if (blockDim.x != 256) {
        if (!threadIdx.x) hm::reject(err);
        return;
    }
    if (decode) {
        auto seen = __hip_atomic_load(guard,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        if (!valid_signal(seen,1)) {
            if (!threadIdx.x) hm::reject(err);
            const uint8_t floor_byte = hm::operand_floor_byte();
            for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x) operand[r*2048+i] = 0;
            for (unsigned i = threadIdx.x; i < 64; i += blockDim.x)
                operand_scale[r*64+i] = floor_byte;
            return;
        }
        payload = decode->engram[layer];
    }
    for (int col = 0; col < 8; ++col) {
        const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
        const uint32_t d = threadIdx.x;
        const uint16_t v = bf16(fp8(p[d]) * e8m0(p[256 + d / 32]));
        unsigned high = unsigned(v) & 0x7fffu;
        for (int m = 1; m < 8; m <<= 1) high = max(high, __shfl_xor(high, m, 8));
        if (high >= 0x7f80u) hm::reject(err);
        float sx = hm::activation_scale(hm::maximum<32>(fmaxf(1.e-4f, expand(uint16_t(high)))));
        float inv = hm::inverse_activation_scale(sx);
        if (!lane)
            operand_scale[size_t(r) * 64 + col * 8 + (d >> 5)] = hm::operand_scale_byte(sx);
        operand[size_t(r) * 2048 + col * 256 + d] = hm::round_e4m3(expand(v) * inv);
    }
}
