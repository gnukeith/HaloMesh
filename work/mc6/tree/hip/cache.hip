#include "common.hpp"
#include "pages.hpp"
// Separate code objects keep the decode kernels' PC-relative rotation table offsets fixed.
#include "attention_prefill.hpp"

namespace {
using namespace hm;

// A lane owns two adjacent codes, so writers never share a packed byte.
template <bool Window, bool Compressed, bool Pack>
__device__ inline void group(const hm_bf16 *input, hm_bf16 *output, const uint8_t *src,
                             uint8_t *dst, unsigned scale_pos, unsigned lane, uint32_t *err) {
    constexpr int width = Compressed ? 8 : 16;
    unsigned offset = lane * 2, byte = Window ? offset : lane;
    unsigned si = scale_pos + lane / width;
    if constexpr (Pack) {
        float x = expand(input[offset]), y = expand(input[offset + 1]);
        if (!isfinite(x) || !isfinite(y)) reject(err);
        float peak = maximum<width>(fmaxf(fabsf(x), fabsf(y)));
        uint8_t code;
        if constexpr (Compressed)
            code = encode8(fmaxf(peak, 6 * 0x1p-9f) / 6.f);
        else if constexpr (Window)
            code = ceil_scale(fmaxf(peak, 1.e-4f) / 448.f);
        else
            code = ceil_scale(fmaxf(peak, 6 * 0x1p-126f) / 6.f);
        if (lane % width == 0) dst[si] = code;
        float s = Compressed ? fp8(code) : scale(code);
        if constexpr (Window) {
            dst[byte] = encode8(x / s);
            dst[byte + 1] = encode8(y / s);
        } else
            dst[byte] = encode4(x / s) | (encode4(y / s) << 4);
    } else {
        uint8_t code = src[si];
        float s = Compressed ? fp8(code) : scale(code);
        if (!(s > 0.f) || !isfinite(s)) reject(err);
        uint8_t v = src[byte];
        float x = (Window ? fp8(v) : fp4(v)) * s;
        float y = (Window ? fp8(src[byte + 1]) : fp4(v >> 4)) * s;
        store(output, HM_BF16, offset, x, err);
        store(output, HM_BF16, offset + 1, y, err);
    }
}

__global__ void pack_pages(hm_kv_pages p, const uint32_t *positions, const hm_bf16 *x,
                           const hm_bf16 *key, uint32_t *err) {
    unsigned r = blockIdx.x, lane = threadIdx.x, pos = positions[r];
    PageRow row;
    if (!complete(p, pos) || !locate(p, r, pos / ratio(p), row)) {
        if (!lane) reject(err, HM_INVALID_ARGUMENT);
        return;
    }
    if (lane < 256)
        group<false, true, true>(x + size_t(r) * 512, nullptr, nullptr, p.data + row.latent,
                                 256, lane, err);
    else
        group<false, false, true>(key + size_t(r) * 128, nullptr, nullptr, p.data + row.key,
                                  64, lane - 256, err);
}

template <bool Window, bool Pack>
__global__ void cache(const hm_bf16 *x, const hm_bf16 *key, hm_bf16 *y, hm_bf16 *decoded_key,
                      const uint8_t *src, uint8_t *dst, uint32_t *err) {
    size_t r = blockIdx.x, pos = r * (Window ? HM_WINDOW_BYTES : HM_KV_BYTES);
    if constexpr (Pack)
        dst += pos;
    else
        src += pos;
    unsigned lane = threadIdx.x;
    if (lane < 256) {
        group<Window, !Window, Pack>(Pack ? x + 512 * r : nullptr, Pack ? nullptr : y + 512 * r,
                                     src, dst, Window ? 512 : 256, lane, err);
    } else if constexpr (!Window) {
        group<false, false, Pack>(
            Pack ? key + 128 * r : nullptr, Pack ? nullptr : decoded_key + 128 * r,
            Pack ? nullptr : src + 288, Pack ? dst + 288 : nullptr, 64, lane - 256, err);
    }
}

template <bool Window, bool Pack>
hm_status_t run(hm_context c, const hm_bf16 *x, const hm_bf16 *key, hm_bf16 *y, hm_bf16 *out,
                const uint8_t *src, uint8_t *dst, uint32_t rows) {
    if (!valid(c) || !rows || rows > INT32_MAX / (Window ? 256 : 320) || !(Pack ? dst : src) ||
        !aligned(Pack ? x : y, 2) || (!Window && !aligned(Pack ? key : out, 2)))
        return HM_INVALID_ARGUMENT;
    cache<Window, Pack>
        <<<rows, Window ? 256 : 320, 0, stream(c)>>>(x, key, y, out, src, dst, c.device_error);
    return launched();
}
} // namespace

hm_status_t hm::launch_attention_prefill(hm_context c, hm_attention p) {
    dim3 grid((p.heads + 31) / 32, p.m);
    attention_prefill<false><<<grid, 512, 0, stream(c)>>>(p, nullptr, 0, c.device_error);
    return launched();
}

hm_status_t hm::launch_attention_prefill_split(hm_context c, hm_attention p,
                                               const hm_bf16 *kv_hi, uint32_t kv_split) {
    dim3 grid((p.heads + 31) / 32, p.m);
    attention_prefill<true><<<grid, 512, 0, stream(c)>>>(p, kv_hi, kv_split, c.device_error);
    return launched();
}

hm_status_t hm_kv_pack_pages(hm_context c, hm_kv_pages p, const uint32_t *positions,
                             const hm_bf16 *x, const hm_bf16 *key, uint32_t m) {
    if (!valid(c) || !valid_pages(p) || !aligned(positions, 4) || !aligned(x, 2) ||
        !aligned(key, 2) || !m || m > 65535)
        return HM_INVALID_ARGUMENT;
    pack_pages<<<m, 320, 0, stream(c)>>>(p, positions, x, key, c.device_error);
    return launched();
}

hm_status_t hm_kv_pack_fp4_e4m3(hm_context c, const hm_bf16 *x, const hm_bf16 *key, uint8_t *dst,
                                uint32_t groups) {
    return run<false, true>(c, x, key, nullptr, nullptr, nullptr, dst, groups);
}
hm_status_t hm_kv_unpack_fp4_e4m3(hm_context c, const uint8_t *src, hm_bf16 *x, hm_bf16 *key,
                                  uint32_t groups) {
    return run<false, false>(c, nullptr, nullptr, x, key, src, nullptr, groups);
}
hm_status_t hm_window_kv_quant_fp8(hm_context c, const hm_bf16 *x, uint8_t *dst, uint32_t rows) {
    return run<true, true>(c, x, nullptr, nullptr, nullptr, nullptr, dst, rows);
}
hm_status_t hm_window_kv_unpack_fp8(hm_context c, const uint8_t *src, hm_bf16 *x, uint32_t rows) {
    return run<true, false>(c, nullptr, nullptr, x, nullptr, src, nullptr, rows);
}
