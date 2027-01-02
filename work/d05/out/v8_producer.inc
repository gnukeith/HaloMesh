// ---- runtime/src/runtime_ops.hip:731-749  stock producer kernel
__global__ void k_dequant_engram(const uint8_t *payload, uint16_t *out, const DecodeState *decode,
                                 unsigned layer, const uint64_t *guard, uint32_t *err) {
    uint32_t r = blockIdx.x;
    if (decode) {
        auto seen = __hip_atomic_load(guard,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM);
        if (!valid_signal(seen,1)) {
            if (!threadIdx.x) hm::reject(err);
            for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x) out[r*2048+i] = 0;
            return;
        }
        payload = decode->engram[layer];
    }
    for (int col = 0; col < 8; ++col) {
        const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
        uint16_t *dst = out + size_t(r) * 2048 + col * 256;
        for (uint32_t d = threadIdx.x; d < 256; d += blockDim.x)
            dst[d] = bf16(fp8(p[d]) * e8m0(p[256 + d / 32]));
    }
}
