#ifndef HALOMESH_HMB16_H
#define HALOMESH_HMB16_H

/* Thin C ABI for lossless host BF16 HMB16 (HMB1 Dual-Huffman) and DF11-Lockstep
 * (HMD1 exponent-only) codecs plus silicon-gate codec selection helpers.
 *
 * Rules:
 *   - 100% bit-exact on all 65,536 BF16 bit patterns (+0, -0, subnormals, Inf,
 *     all sNaN/qNaN payloads). Operates purely on raw uint16_t bits.
 *   - Wave32 lockstep consumption order (uint16_t word streams per row group)
 *     with canonical LSB-first length-limited (<=8 bit) Huffman tables and
 *     explicit invalid-code sentinel (0xFF) for incomplete trees.
 *   - Fail closed on bad magic/version/flags, cols % 32 != 0, Kraft errors,
 *     non-monotonic group offsets, truncated streams, invalid codes, cursor
 *     mismatch, or nonzero trailing bits.
 *   - Silicon-gate policy defaults HMB16 and DF11-Lockstep OFF until ABBA
 *     hardware gates pass on target GPU (HMZ3-v2 remains default safe).
 *   - Does not modify GPU wo_a/shared or HMZ3 code.
 */

#include "halomesh_transport.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HM_HMB16_MAGIC_DUAL 0x31424d48u /* "HMB1" little-endian */
#define HM_HMB16_MAGIC_DF11 0x31444d48u /* "HMD1" little-endian */
#define HM_HMB16_VERSION 1u
#define HM_HMB16_HEADER_BYTES 64u
#define HM_HMB16_MAX_CODE_LEN 8u
#define HM_HMB16_EXP_SYMBOLS 256u
#define HM_HMB16_LOW4_SYMBOLS 16u
#define HM_HMB16_EXP_LEN_PACKED_BYTES 128u
#define HM_HMB16_LOW4_LEN_PACKED_BYTES 8u
#define HM_HMB16_DEFAULT_ROWS_PER_GROUP 4u

typedef enum hm_hmb16_codec_kind {
    HM_HMB16_CODEC_RAW = 0,
    HM_HMB16_CODEC_HMZ3_V2 = 1,
    HM_HMB16_CODEC_DF11_LOCK = 2, /* HMD1: 8-bit raw sign+mant7 + huff8(exp) */
    HM_HMB16_CODEC_DUAL_HUFF = 3  /* HMB1: 4-bit raw sign+hi3 + huff8(exp) + huff8(low4) */
} hm_hmb16_codec_kind_t;

typedef struct hm_hmb16_encode_options {
    hm_hmb16_codec_kind_t codec; /* HM_HMB16_CODEC_DF11_LOCK or HM_HMB16_CODEC_DUAL_HUFF */
    uint32_t rows_per_group;     /* 0 => HM_HMB16_DEFAULT_ROWS_PER_GROUP (4) */
    int reject_non_shrinking;    /* 1 => fail with HM_TRANSPORT_E_CAPACITY if stored >= logical */
} hm_hmb16_encode_options_t;

typedef struct hm_hmb16_header_info {
    uint32_t magic;
    uint32_t version;
    hm_hmb16_codec_kind_t codec;
    uint32_t rows;
    uint32_t cols;
    uint32_t rows_per_group;
    uint32_t lanes_per_row;
    uint32_t group_count;
    uint8_t max_code_len_exp;
    uint8_t max_code_len_low4;
    uint64_t word_count_exp;
    uint64_t word_count_low4;
    uint64_t logical_bytes;
    uint64_t stored_bytes;
} hm_hmb16_header_info_t;

typedef struct hm_hmb16_policy_input {
    uint32_t rows;
    uint32_t cols;
    int hmb16_silicon_abba_passed; /* default 0: must pass M=1..16 GPU ABBA vs HMZ3-v2 */
    int df11_silicon_abba_passed;  /* default 0: must pass M=1..16 GPU ABBA vs HMZ3-v2 */
    double min_hmb16_gain_over_df11_pct; /* 0 => default 1.5% per A5 section 4.2 */
    double min_low4_zero_skew_pct;       /* 0 => default 12.0% (uniform is 6.25%) */
} hm_hmb16_policy_input_t;

typedef struct hm_hmb16_policy_decision {
    hm_hmb16_codec_kind_t selected;
    double p_low4_zero_pct;
    double h_exp_bits;
    double h_low4_bits;
    uint64_t logical_bytes;
    uint64_t est_hmz3_v2_bytes;
    uint64_t est_df11_bytes;
    uint64_t est_hmb16_bytes;
    double hmb16_gain_over_df11_pct;
    int low4_skew_passed;
    int hmb16_eligible_by_size;
} hm_hmb16_policy_decision_t;

/* Compute maximum safe output buffer capacity for encoding rows*cols BF16 values. */
hm_transport_status_t hm_hmb16_max_encoded_size(
    uint32_t rows,
    uint32_t cols,
    const hm_hmb16_encode_options_t *opts,
    size_t *out_max_bytes);

/* Encode a row-major [rows x cols] BF16 matrix (cols % 32 == 0) into HMB1 or HMD1. */
hm_transport_status_t hm_hmb16_encode(
    const uint16_t *bf16_weights,
    uint32_t rows,
    uint32_t cols,
    const hm_hmb16_encode_options_t *opts,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len);

/* Inspect and strictly validate the header & framing of an HMB1/HMD1 blob. */
hm_transport_status_t hm_hmb16_inspect(
    const uint8_t *blob,
    size_t blob_len,
    hm_hmb16_header_info_t *out_info);

/* Decode an HMB1 or HMD1 blob bit-exactly into out_bf16[rows * cols].
 * Fails closed without partially writing out_bf16 on any malformed input. */
hm_transport_status_t hm_hmb16_decode(
    const uint8_t *blob,
    size_t blob_len,
    uint16_t *out_bf16,
    size_t out_elem_cap,
    hm_hmb16_header_info_t *out_info);

/* Evaluate BF16 tensor skew, entropy, modeled/exact sizes, and silicon gates
 * to pick between HMB1, HMD1, HMZ3-v2, and RAW without silently activating
 * ungated LUT codecs. */
hm_transport_status_t hm_hmb16_select_codec(
    const uint16_t *bf16_weights,
    const hm_hmb16_policy_input_t *input,
    hm_hmb16_policy_decision_t *out_decision);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_HMB16_H */
