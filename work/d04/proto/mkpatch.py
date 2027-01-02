#!/usr/bin/env python3
"""Build the D04 kernel patch in a private scratch copy of reference-v8.

Copies the read-only tree, applies the minimal producer and consumer edits,
and writes a unified diff. Nothing outside work/d04 is written.
"""
import os, shutil, subprocess, sys

SRC = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels"
DST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v8")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")

EDITS = []


def edit(path, old, new):
    EDITS.append((path, old, new))


# ---- new header -----------------------------------------------------------
NEW_HEADER = "hip/engram_operand.hpp"

# ---- runtime_ops.hip ------------------------------------------------------
edit("runtime/src/runtime_ops.hip",
     '#include "../../hip/hc.hpp"\n',
     '#include "../../hip/hc.hpp"\n#include "../../hip/engram_operand.hpp"\n')

edit("runtime/src/runtime_ops.hip",
     "__global__ void k_engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw,",
     """// D04: the stock producer arithmetic plus the once-per-group operand plane.
// The lane assignment is unchanged (thread d owns element d of a 256-value
// column), so one 32-value group is exactly one wave32 and the launcher must
// keep 256 threads per row; any other block size fails fast instead of reading
// the scale bytes as data. The group peak is taken per 8-value strip with the
// 1e-4 floor applied per strip, exactly as the consumer does: a single 32-lane
// maximum would differ when one strip holds a NaN, because fmaxf(1e-4f, NaN)
// hides that strip's magnitude. No extra launch, no lookup, no cross-row state.
__global__ void k_dequant_engram_operand(const uint8_t *payload, uint16_t *out,
                                         uint16_t *operand, uint8_t *operand_scale,
                                         const DecodeState *decode, unsigned layer,
                                         const uint64_t *guard, uint32_t *err) {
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
            for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x) {
                out[r*2048+i] = 0;
                operand[r*2048+i] = 0;
            }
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
        out[size_t(r) * 2048 + col * 256 + d] = v;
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
__global__ void k_engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw,""")

edit("runtime/src/runtime_ops.hip",
     """    if (rows) k_dequant_engram<<<rows,256,0,g_stream>>>(payload,out,decode,layer,guard,g_err);
}
""",
     """    if (rows) k_dequant_engram<<<rows,256,0,g_stream>>>(payload,out,decode,layer,guard,g_err);
}
void dequant_engram_operand_rows(const uint8_t *payload, uint16_t *out, uint16_t *operand,
                                 uint8_t *operand_scale, uint32_t rows,
                                 const DecodeState *decode, unsigned layer,
                                 const uint64_t *guard) {
    if (rows) k_dequant_engram_operand<<<rows,256,0,g_stream>>>(
        payload,out,operand,operand_scale,decode,layer,guard,g_err);
}
""")

# ---- linear.hip -----------------------------------------------------------
edit("hip/linear.hip", '#include "common.hpp"\n',
     '#include "common.hpp"\n#include "engram_operand.hpp"\n')

edit("hip/linear.hip",
     """template <bool EightBit, bool Fused, unsigned Lanes, bool Grouped, bench::Load Policy>
__global__ void gemv(const hm_bf16 *x, hm_weights w, hm_weights up, void *y, hm_dtype_t type,
                     unsigned n, unsigned blocks, uint32_t *err) {""",
     """template <bool EightBit, bool Fused, unsigned Lanes, bool Grouped, bench::Load Policy,
          bool Operand = false>
__global__ void gemv(const hm_bf16 *x, hm_weights w, hm_weights up, void *y, hm_dtype_t type,
                     unsigned n, unsigned blocks, uint32_t *err, const uint8_t *xs = nullptr) {""")

edit("hip/linear.hip",
     """            Eight v = load<Eight>(x + start * 32 + j * 8);
            quant_strip(a[j / 4], j % 4, v, err);""",
     """            Eight v = load<Eight>(x + start * 32 + j * 8);
            if constexpr (Operand) {
                // The producer already rounded these operands. Only the group
                // scale is read, and the GEMV group holds FP16 pairs, so widen.
                if (!(j % 4)) a[j / 4].scale = operand_scale_byte_value(xs[start + j / 4]);
#pragma unroll
                for (unsigned k = 0; k < 4; ++k)
                    a[j / 4].pairs[(j % 4) * 4 + k] =
                        Pair{_Float16(expand(v[2 * k])), _Float16(expand(v[2 * k + 1]))};
            } else
                quant_strip(a[j / 4], j % 4, v, err);""")

edit("hip/linear.hip",
     """template <bool EightBit, unsigned Waves, unsigned Bands, class X>
__global__ void small_gemm(const X *x, hm_weights w, void *y, hm_dtype_t type, unsigned m,
                           unsigned n, unsigned blocks, uint32_t *err) {""",
     """template <bool EightBit, unsigned Waves, unsigned Bands, class X, bool Operand = false>
__global__ void small_gemm(const X *x, hm_weights w, void *y, hm_dtype_t type, unsigned m,
                           unsigned n, unsigned blocks, uint32_t *err,
                           const uint8_t *xs = nullptr) {""")

edit("hip/linear.hip",
     """            float high = peak<16>(a, err);
            float sx = activation_scale(fmaxf(high, exchange<16>(high)));
            float inv = inverse_activation_scale(sx);
#pragma unroll
            for (int i = 0; i < 16; i++) a[i] = round_e4m3(expand(a[i]) * inv);""",
     """            float sx;
            if constexpr (Operand) {
                // Every lane owns its own row of the band, so the scale index
                // carries the lane, and a masked row keeps the value a zero
                // strip produces instead of reading outside the plane.
                const unsigned lane_row = row + b * 16 + lane;
                sx = operand_scale_byte_value(
                    lane_row < m ? xs[size_t(lane_row) * groups * blocks + z]
                                 : operand_floor_byte());
            } else {
                float high = peak<16>(a, err);
                sx = activation_scale(fmaxf(high, exchange<16>(high)));
                float inv = inverse_activation_scale(sx);
#pragma unroll
                for (int i = 0; i < 16; i++) a[i] = round_e4m3(expand(a[i]) * inv);
            }""")

edit("hip/linear.hip",
     """template <bool EightBit, unsigned Cols, class X>
__global__ __launch_bounds__(2 * Cols) void gemm(const X *x, hm_weights w, void *y,
                                                 hm_dtype_t type, unsigned m, unsigned n,
                                                 unsigned blocks, uint32_t *err) {""",
     """template <bool EightBit, unsigned Cols, class X, bool Operand = false>
__global__ __launch_bounds__(2 * Cols) void gemm(const X *x, hm_weights w, void *y,
                                                 hm_dtype_t type, unsigned m, unsigned n,
                                                 unsigned blocks, uint32_t *err,
                                                 const uint8_t *xs = nullptr) {""")

edit("hip/linear.hip",
     """                    auto v = next_x[i][phase + b];
                    float high = peak<8>(v, err);
                    if constexpr (EightBit && !packed && Cols == 128) {
                        // Keep the wide FP8 tile's original LDS shuffle schedule.
                        for (int mask = 2; mask; mask >>= 1)
                            high = fmaxf(high, __shfl_xor(high, mask, 4));
                    } else
                        high = maximum<4>(high);
                    float sx = activation_scale(high);
                    float inv = inverse_activation_scale(sx);
                    if (!q) a[b].scale[r] = sx;
#pragma unroll
                    for (unsigned j = 0; j < 8; ++j) v[j] = round_e4m3(expand(v[j]) * inv);
                    a[b].data.put_strip(r, q, v);""",
     """                    auto v = next_x[i][phase + b];
                    if constexpr (Operand) {
                        if (!q) {
                            // The stock fetch masks a row or group that is out
                            // of range, so the scale read is masked the same way.
                            const size_t plane = size_t(row + r) * groups * blocks;
                            a[b].scale[r] = operand_scale_byte_value(
                                row + r < m && z + phase + b < blocks
                                    ? xs[plane + z + phase + b]
                                    : operand_floor_byte());
                        }
                    } else {
                        float high = peak<8>(v, err);
                        if constexpr (EightBit && !packed && Cols == 128) {
                            // Keep the wide FP8 tile's original LDS shuffle schedule.
                            for (int mask = 2; mask; mask >>= 1)
                                high = fmaxf(high, __shfl_xor(high, mask, 4));
                        } else
                            high = maximum<4>(high);
                        float sx = activation_scale(high);
                        float inv = inverse_activation_scale(sx);
                        if (!q) a[b].scale[r] = sx;
#pragma unroll
                        for (unsigned j = 0; j < 8; ++j) v[j] = round_e4m3(expand(v[j]) * inv);
                    }
                    a[b].data.put_strip(r, q, v);""")

edit("hip/linear.hip",
     """void launch_gemm(hm_context c, const X *x, hm_weights w, void *y, hm_dtype_t type,
                 unsigned m, unsigned n, unsigned blocks, unsigned groups = 1) {
    auto run = [&]<unsigned Cols>() {
        dim3 grid((n + Cols - 1) / Cols, (m + 63) / 64, groups);
        gemm<EightBit, Cols><<<grid, 2 * Cols, 0, stream(c)>>>(
            x, w, y, type, m, n, blocks, c.device_error);
    };""",
     """void launch_gemm(hm_context c, const X *x, hm_weights w, void *y, hm_dtype_t type,
                 unsigned m, unsigned n, unsigned blocks, unsigned groups = 1,
                 bool operand = false, const uint8_t *xs = nullptr) {
    auto run = [&]<unsigned Cols>() {
        dim3 grid((n + Cols - 1) / Cols, (m + 63) / 64, groups);
        if (operand)
            gemm<EightBit, Cols, X, true><<<grid, 2 * Cols, 0, stream(c)>>>(
                x, w, y, type, m, n, blocks, c.device_error, xs);
        else
            gemm<EightBit, Cols><<<grid, 2 * Cols, 0, stream(c)>>>(
                x, w, y, type, m, n, blocks, c.device_error);
    };""")

edit("hip/linear.hip",
     """            if (blocks >= 64 && m <= 32)
                small_gemm<EightBit, 8, Bands>
                    <<<small, 256, 0, stream(c)>>>(x, w, y, type, m, n, blocks, c.device_error);
            else
                small_gemm<EightBit, 4, Bands>
                    <<<small, 128, 0, stream(c)>>>(x, w, y, type, m, n, blocks, c.device_error);""",
     """            if (operand) {
                if (blocks >= 64 && m <= 32)
                    small_gemm<EightBit, 8, Bands, X, true>
                        <<<small, 256, 0, stream(c)>>>(x, w, y, type, m, n, blocks,
                                                        c.device_error, xs);
                else
                    small_gemm<EightBit, 4, Bands, X, true>
                        <<<small, 128, 0, stream(c)>>>(x, w, y, type, m, n, blocks,
                                                        c.device_error, xs);
            } else if (blocks >= 64 && m <= 32)
                small_gemm<EightBit, 8, Bands>
                    <<<small, 256, 0, stream(c)>>>(x, w, y, type, m, n, blocks, c.device_error);
            else
                small_gemm<EightBit, 4, Bands>
                    <<<small, 128, 0, stream(c)>>>(x, w, y, type, m, n, blocks, c.device_error);""")

edit("hip/linear.hip",
     """void launch_gemv(hm_context c, const hm_bf16 *x, hm_weights w, hm_weights up, void *y,
                 hm_dtype_t type, unsigned n, unsigned blocks, unsigned groups = 1) {""",
     """void launch_gemv(hm_context c, const hm_bf16 *x, hm_weights w, hm_weights up, void *y,
                 hm_dtype_t type, unsigned n, unsigned blocks, unsigned groups = 1,
                 bool operand = false, const uint8_t *xs = nullptr) {""")

edit("hip/linear.hip",
     """        gemv<EightBit, Fused, Lanes, Grouped, Policy>
            <<<grid, threads, lds, stream(c)>>>(x, w, up, y, type, n, blocks, c.device_error);""",
     """        if (operand)
            gemv<EightBit, Fused, Lanes, Grouped, Policy, true>
                <<<grid, threads, lds, stream(c)>>>(x, w, up, y, type, n, blocks,
                                                     c.device_error, xs);
        else
            gemv<EightBit, Fused, Lanes, Grouped, Policy>
                <<<grid, threads, lds, stream(c)>>>(x, w, up, y, type, n, blocks, c.device_error);""")

edit("hip/linear.hip",
     """template <bool EightBit>
hm_status_t linear(hm_context c, const hm_bf16 *x, hm_weights w, hm_weights up, void *y,
                   hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k) {
    if (!valid(c) || !aligned(x) || !aligned(w.data) || !w.scales || !valid_output(y, type) || !m ||
        m > 65535 * 32 || !n || n > INT32_MAX || !k || k % 32 ||
        ((up.data || up.scales) && (!aligned(up.data) || !up.scales)))
        return HM_INVALID_ARGUMENT;
    unsigned blocks = k / 32;
    if (!EightBit && up.data) {
        launch_gemv<false, true>(c, x, w, up, y, type, n, blocks);
    } else if (m == 1) {
        launch_gemv<EightBit, false>(c, x, w, up, y, type, n, blocks);
    } else {
        launch_gemm<EightBit>(c, x, w, y, type, m, n, blocks);
    }
    return launched();
}""",
     """template <bool EightBit>
hm_status_t linear(hm_context c, const hm_bf16 *x, hm_weights w, hm_weights up, void *y,
                   hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k,
                   bool operand = false, const uint8_t *xs = nullptr) {
    if (!valid(c) || !aligned(x) || !aligned(w.data) || !w.scales || !valid_output(y, type) || !m ||
        m > 65535 * 32 || !n || n > INT32_MAX || !k || k % 32 || (operand && !xs) ||
        ((up.data || up.scales) && (!aligned(up.data) || !up.scales)))
        return HM_INVALID_ARGUMENT;
    unsigned blocks = k / 32;
    if (operand && (up.data || up.scales)) return HM_INVALID_ARGUMENT;
    if (!EightBit && up.data) {
        launch_gemv<false, true>(c, x, w, up, y, type, n, blocks);
    } else if (m == 1) {
        launch_gemv<EightBit, false>(c, x, w, up, y, type, n, blocks, 1, operand, xs);
    } else {
        launch_gemm<EightBit>(c, x, w, y, type, m, n, blocks, 1, operand, xs);
    }
    return launched();
}""")

edit("hip/linear.hip",
     """hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context c, const hm_bf16 *x, hm_weights w, void *y,
                                        hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k) {
    return linear<true>(c, x, w, {}, y, type, m, n, k);
}""",
     """hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context c, const hm_bf16 *x, hm_weights w, void *y,
                                        hm_dtype_t type, uint32_t m, uint32_t n, uint32_t k) {
    return linear<true>(c, x, w, {}, y, type, m, n, k);
}

// Same projection from a pre-rounded operand plane. operand[M,K] holds the
// round_e4m3 result of each 32-value activation group and scale[M,K/32] holds
// the biased exponent of that group's activation scale, so no activation
// conversion runs here. Weights and every other caller are untouched.
hm_status_t hm_fp8_ue8m0_linear_operand_bf16(hm_context c, const hm_bf16 *operand,
                                             const uint8_t *scale, hm_weights w, void *y,
                                             hm_dtype_t type, uint32_t m, uint32_t n,
                                             uint32_t k) {
    return linear<true>(c, operand, w, {}, y, type, m, n, k, true, scale);
}""")

# ---- public header --------------------------------------------------------
edit("include/halomesh_kernels.h",
     """hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context, const hm_bf16 *x, hm_weights, void *y,
                                        hm_dtype_t, uint32_t m, uint32_t n, uint32_t k);""",
     """hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context, const hm_bf16 *x, hm_weights, void *y,
                                        hm_dtype_t, uint32_t m, uint32_t n, uint32_t k);
// Same projection from a pre-rounded operand plane: operand[M,K] holds the
// round_e4m3 result of each 32-value activation group, scale[M,K/32] holds the
// biased exponent of that group's activation scale. No activation conversion.
hm_status_t hm_fp8_ue8m0_linear_operand_bf16(hm_context, const hm_bf16 *operand,
                                             const uint8_t *scale, hm_weights, void *y,
                                             hm_dtype_t, uint32_t m, uint32_t n, uint32_t k);""")

# ---- engine scratch -------------------------------------------------------
edit("runtime/src/runtime_internal.hpp",
     "constexpr size_t kEngramEmbedBytes = size_t(kEngramChunkRows) * 2048u * 2u;\n",
     "constexpr size_t kEngramEmbedBytes = size_t(kEngramChunkRows) * 2048u * 2u;\n"
     "constexpr size_t kEngramOperandBytes = kEngramEmbedBytes;\n"
     "constexpr size_t kEngramOperandScaleBytes = size_t(kEngramChunkRows) * 64u;\n")

edit("runtime/src/runtime_internal.hpp",
     "    uint16_t *eng_embed = nullptr;  /* [kEngramChunkRows*2048] bf16 */\n",
     "    uint16_t *eng_embed = nullptr;  /* [kEngramChunkRows*2048] bf16 */\n"
     "    uint16_t *eng_operand = nullptr; /* [kEngramChunkRows*2048] bf16 rounded operands */\n"
     "    uint8_t *eng_operand_scale = nullptr; /* [kEngramChunkRows*64] biased exponent */\n")

edit("runtime/src/workspace.cpp",
     "    scratch(&Engine::eng_embed,kEngramEmbedBytes);\n",
     "    scratch(&Engine::eng_embed,kEngramEmbedBytes);\n"
     "    scratch(&Engine::eng_operand,kEngramOperandBytes);\n"
     "    scratch(&Engine::eng_operand_scale,kEngramOperandScaleBytes);\n")

edit("runtime/src/prefix.cpp",
     "                uniq(lane->eng_embed, kEngramEmbedBytes, other ? other->eng_embed : nullptr);\n",
     "                uniq(lane->eng_embed, kEngramEmbedBytes, other ? other->eng_embed : nullptr);\n"
     "                uniq(lane->eng_operand, kEngramOperandBytes,\n"
     "                     other ? other->eng_operand : nullptr);\n"
     "                uniq(lane->eng_operand_scale, kEngramOperandScaleBytes,\n"
     "                     other ? other->eng_operand_scale : nullptr);\n")

edit("runtime/src/runtime_internal.hpp",
     "bool cp_transfer(const CpBuffers *slot, const uint64_t *guard, const void *src, void *dst,",
     """void dequant_engram_operand_rows(const uint8_t *payload, uint16_t *out, uint16_t *operand,
                                 uint8_t *operand_scale, uint32_t rows,
                                 const DecodeState *decode = nullptr, unsigned layer = 0,
                                 const uint64_t *guard = nullptr);
bool cp_transfer(const CpBuffers *slot, const uint64_t *guard, const void *src, void *dst,""")

# ---- forward.cpp ----------------------------------------------------------
edit("runtime/src/forward.cpp",
     """        if (e.cp_capture()) {
            const uint64_t *guard = nullptr;
            auto status = e.cp->wait_engram(e,layer_idx,&guard);
            if (status != HM_ENGINE_OK) return status;
            ops::dequant_engram_rows(nullptr,e.eng_embed,cnt,e.decode,layer_idx,guard);
        } else {
            if (!prefetch.wait(layer_idx,base+r0+cnt)) return HM_ENGINE_E_LOAD;
            ops::dequant_engram_rows(all_payloads+size_t(r0)*8*HM_ENGRAM_ROW_SLOT_BYTES,e.eng_embed,cnt);
        }
        hm_context ctx = ctx_of(e);
        hm_weights ww{wkv.ptr, wkv_scale.ptr};
        auto project = [&](const uint16_t *x, unsigned n, float *out) {
            return hm_fp8_ue8m0_gemm_wmma_bf16(ctx,x,ww,out,HM_FP32,n,25600,2048) == HM_OK
                ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
        };
        unsigned launch = tile.launch(cnt,true);
        auto st = launch == cnt ? project(e.eng_embed,cnt,e.tmp_f32) :
            padded_projection(e,e.eng_embed,e.tmp_f32,cnt,launch,2048,25600,project);""",
     """        // The padded branch copies a fixed 2048-element stride and keeps the
        // stock conversion, so it must not pay for the operand plane either.
        const unsigned launch = tile.launch(cnt,true);
        if (e.cp_capture()) {
            const uint64_t *guard = nullptr;
            auto status = e.cp->wait_engram(e,layer_idx,&guard);
            if (status != HM_ENGINE_OK) return status;
            if (launch == cnt)
                ops::dequant_engram_operand_rows(nullptr,e.eng_embed,e.eng_operand,
                                                e.eng_operand_scale,cnt,e.decode,layer_idx,guard);
            else
                ops::dequant_engram_rows(nullptr,e.eng_embed,cnt,e.decode,layer_idx,guard);
        } else {
            if (!prefetch.wait(layer_idx,base+r0+cnt)) return HM_ENGINE_E_LOAD;
            if (launch == cnt)
                ops::dequant_engram_operand_rows(
                    all_payloads+size_t(r0)*8*HM_ENGRAM_ROW_SLOT_BYTES,
                    e.eng_embed,e.eng_operand,e.eng_operand_scale,cnt);
            else
                ops::dequant_engram_rows(all_payloads+size_t(r0)*8*HM_ENGRAM_ROW_SLOT_BYTES,
                                         e.eng_embed,cnt);
        }
        hm_context ctx = ctx_of(e);
        hm_weights ww{wkv.ptr, wkv_scale.ptr};
        auto project = [&](const uint16_t *x, unsigned n, float *out) {
            return hm_fp8_ue8m0_gemm_wmma_bf16(ctx,x,ww,out,HM_FP32,n,25600,2048) == HM_OK
                ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
        };
        auto st = launch == cnt
            ? (hm_fp8_ue8m0_linear_operand_bf16(ctx,e.eng_operand,e.eng_operand_scale,ww,
                                                e.tmp_f32,HM_FP32,cnt,25600,2048) == HM_OK
                   ? HM_ENGINE_OK : HM_ENGINE_E_HIP)
            : padded_projection(e,e.eng_embed,e.tmp_f32,cnt,launch,2048,25600,project);""")


def main():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    hdr = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engram_operand.hpp")
    shutil.copy(hdr, os.path.join(DST, NEW_HEADER))
    missing = []
    for path, old, new in EDITS:
        full = os.path.join(DST, path)
        with open(full, "r", encoding="utf-8") as f:
            text = f.read()
        if text.count(old) != 1:
            missing.append((path, text.count(old), old.splitlines()[0][:70]))
            continue
        with open(full, "w", encoding="utf-8") as f:
            f.write(text.replace(old, new))
    if missing:
        for m in missing:
            sys.stderr.write("anchor %s count=%d  %s\n" % m)
        return 1
    os.makedirs(OUT, exist_ok=True)
    patch = os.path.join(OUT, "d04.patch")
    files = sorted({p for p, _, _ in EDITS} | {NEW_HEADER})
    with open(patch, "w", encoding="utf-8") as out:
        for rel in files:
            a = os.path.join(SRC, rel)
            b = os.path.join(DST, rel)
            if not os.path.exists(a):
                a = "/dev/null"
            r = subprocess.run(["diff", "-u", "--label", "a/" + rel, "--label", "b/" + rel, a, b],
                               capture_output=True, text=True)
            out.write(r.stdout)
    print("wrote %s (%d edits, %d files)" % (patch, len(EDITS), len(files)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
