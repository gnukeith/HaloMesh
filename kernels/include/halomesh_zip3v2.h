#ifndef HALOMESH_ZIP3V2_H
#define HALOMESH_ZIP3V2_H

#include "halomesh_kernels.h"

#ifdef __cplusplus
#pragma GCC visibility push(default)
extern "C" {
#endif

/* HMZ3-v2 (format version 3, zero-LUT 256-weight superblock prefix) BF16 view.
 *
 * Container layout (little-endian, 40-byte header + payload + 1-byte sentinel):
 *   magic[4] = "HMZ3" | u32 version = 3 | u64 n | u8 first (<= 249) | u8 pad[7] = 0
 *   | u64 blocks = ceil(n / 32) | u64 esc_count (<= n)
 *   | uint8_t  sign_mantissa[n]
 *   | uint32_t planes[blocks * 3]
 *   | uint32_t super_prefix[ceil(blocks / 8)]
 *   | uint8_t  exponents[esc_count]
 *   | uint8_t  sentinel = 0
 *
 * Exact container byte size:
 *   40 + n + 12 * blocks + 4 * ceil(blocks / 8) + esc_count + 1
 *
 * super_prefix[s] stores the exact cumulative escape count before block 8 * s.
 * Never reinterpret HMZ3 v2 (per-block prefix) blobs as v3 or vice versa.
 */
typedef struct {
    const uint8_t *sign_mantissa;
    const uint32_t *planes;       /* [ceil(n/32), 3], little-endian 3-bit code, 7 escapes */
    const uint32_t *super_prefix; /* [ceil(ceil(n/32)/8)], cumulative escapes per 256 weights */
    const uint8_t *exponents;     /* escape bytes including trailing zero sentinel */
    uint8_t first;
} hm_zip3_v2;

/* GPU consumer entry points (gfx1151 Wave32, exact 0-ULP parity with hm_zip3 / raw BF16). */
hm_status_t hm_zip3_v2_gemv(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, float *y,
                            uint32_t n, uint32_t k);
hm_status_t hm_zip3_v2_gemv_bf16(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, hm_bf16 *y,
                                 uint32_t n, uint32_t k);
hm_status_t hm_zip3_v2_gemv_indexed(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w,
                                    const uint32_t *row_ids, float *y, uint32_t count,
                                    uint32_t total_n, uint32_t k);
hm_status_t hm_zip3_v2_gemm(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, float *y,
                            uint32_t m, uint32_t n, uint32_t k);
hm_status_t hm_zip3_v2_gemm_bf16(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w, hm_bf16 *y,
                                 uint32_t m, uint32_t n, uint32_t k);
hm_status_t hm_zip3_v2_gemm_pair_bf16(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 a,
                                      hm_zip3_v2 b, hm_bf16 *ya, hm_bf16 *yb,
                                      uint32_t m, uint32_t na, uint32_t nb, uint32_t k);
/* Fixed 4-chain row projection (DFly/shortlist exact reduction order, optional row_ids). */
hm_status_t hm_zip3_v2_dense_rows(hm_context ctx, const hm_bf16 *x, hm_zip3_v2 w,
                                  const uint32_t *row_ids, uint32_t count, void *y,
                                  hm_dtype_t dtype, uint32_t m, uint32_t n, uint32_t k);
/* Embedding gather from a row-major [vocab_rows, cols] HMZ3-v2 weight table. */
hm_status_t hm_zip3_v2_embed_gather(hm_context ctx, hm_zip3_v2 w, uint32_t cols,
                                    uint32_t vocab_rows, const uint32_t *tokens, uint32_t rows,
                                    hm_bf16 *out, uint32_t col_off, uint32_t out_cols,
                                    uint32_t single_token);

#ifdef __cplusplus
}
#pragma GCC visibility pop
#endif

#endif /* HALOMESH_ZIP3V2_H */
