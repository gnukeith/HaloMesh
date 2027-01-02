#ifndef HALOMESH_ENGRAM_HMF8_H
#define HALOMESH_ENGRAM_HMF8_H

/* Thin C ABI for lossless flat HMF8-Engram (HME8) row codec and RAM arena.
 *
 * Rules:
 *   - Bit-exact on every published Engram byte: restores all 256 FP8 E4M3
 *     weight bytes and all 8 UE8M0 scale bytes, and zeroes the 8 slot pad bytes
 *     of hm_engram_row_t::payload[272].
 *   - Fail closed on corrupt headers, Kraft violations, truncated streams,
 *     nonzero trailing bits, non-monotonic offsets, or nonzero slot pad bytes.
 *     On error, output buffers are never partially populated.
 *   - No C++ exceptions cross this boundary; all entry points return explicit
 *     hm_transport_status_t codes.
 *   - No activation or automatic pinning of real weight data happens here.
 */

#include "halomesh_transport.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HM_ENGRAM_HMF8_MAGIC 0x38454d48u /* "HME8" little-endian */
#define HM_ENGRAM_HMF8_VERSION 1u
#define HM_ENGRAM_HMF8_HEADER_BYTES 64u
#define HM_ENGRAM_HMF8_MAX_CODE_LEN 8u
#define HM_ENGRAM_HMF8_EXP_SYMBOLS 16u
#define HM_ENGRAM_HMF8_SCALE_LUT_LEN 4u
#define HM_ENGRAM_HMF8_SM_PACKED_BYTES 128u
#define HM_ENGRAM_HMF8_SCALE_HDR_BYTES 3u
#define HM_ENGRAM_HMF8_MIN_EXP_BYTES 32u
#define HM_ENGRAM_HMF8_MAX_EXP_BYTES 256u
#define HM_ENGRAM_HMF8_MIN_ROW_BYTES \
    (HM_ENGRAM_HMF8_SM_PACKED_BYTES + HM_ENGRAM_HMF8_SCALE_HDR_BYTES + \
     HM_ENGRAM_HMF8_MIN_EXP_BYTES) /* 163 B */
#define HM_ENGRAM_HMF8_MAX_ROW_BYTES \
    (HM_ENGRAM_HMF8_SM_PACKED_BYTES + HM_ENGRAM_HMF8_SCALE_HDR_BYTES + \
     HM_ENGRAM_SCALE_BYTES + HM_ENGRAM_HMF8_MAX_EXP_BYTES) /* 395 B */
#define HM_ENGRAM_HMF8_SEG_ROWS 65536u
#define HM_ENGRAM_HMF8_INVALID_SYM 0xFFu

/* Canonical LSB-first length-limited (<=8 bit) exponent Huffman table +
 * top-4 UE8M0 scale LUT + 10-bit multi-symbol fast decode LUT (4 KiB). */
typedef struct hm_engram_hmf8_table {
    uint8_t scale_lut[HM_ENGRAM_HMF8_SCALE_LUT_LEN];
    uint8_t exp_len[HM_ENGRAM_HMF8_EXP_SYMBOLS];
    uint8_t exp_rev_code[HM_ENGRAM_HMF8_EXP_SYMBOLS];
    uint8_t scale_map_idx[256]; /* 0..3 if in scale_lut, 0xFF if escaped */
    /* 1-symbol 8-bit LUT: sym is pre-shifted << 3 (0xFF = invalid code). */
    uint8_t lut1_sym[256];
    uint8_t lut1_len[256]; /* 1..8 valid, 0 = invalid code */
    /* Multi-symbol 10-bit LUT: up to 4 pre-shifted (sym << 3) bytes in LE order. */
    uint32_t lut10_syms[1024];
    /* High nibble: symbol count (0..4; 0 = invalid first symbol). Low nibble: bits used (0..10). */
    uint8_t lut10_meta[1024];
} hm_engram_hmf8_table_t;

typedef struct hm_engram_hmf8_arena_config {
    uint32_t layer_idx;
    uint32_t rank;
    uint32_t ngram_idx;       /* 0=2-gram, 1=3-gram, 2=4-gram, UINT32_MAX=custom */
    uint32_t offset_stride;   /* 0 or 1 => per-row 4 B offset; 8 => compact 8-row group (1.50 B/row) */
    uint64_t local_row_start;
    uint64_t row_count;
    int use_thp;              /* 1 => advise MADV_HUGEPAGE on large arenas (best-effort hint) */
} hm_engram_hmf8_arena_config_t;

typedef struct hm_engram_hmf8_arena_stats {
    uint64_t row_count;
    uint64_t payload_bytes;
    uint64_t offset_bytes;
    uint64_t seg_base_bytes;
    uint64_t total_bytes;
    uint32_t offset_stride;
    uint32_t max_row_bytes;
    uint32_t min_row_bytes;
    double mean_row_bytes;
} hm_engram_hmf8_arena_stats_t;

#ifndef HM_ENGRAM_HMF8_ARENA_TYPEDEF
#define HM_ENGRAM_HMF8_ARENA_TYPEDEF
typedef struct hm_engram_hmf8_arena hm_engram_hmf8_arena_t;
#endif

/* Returns 1 if the host CPU supports the AVX-512 fast path, 0 otherwise. */
int hm_engram_hmf8_has_avx512(void);

/* Build an exact length-limited (<=8 bit) Package-Merge canonical Huffman table
 * and top-4 scale LUT from symbol histograms. Fails closed on empty exp_hist. */
hm_transport_status_t hm_engram_hmf8_build_table(
    const uint64_t exp_hist[HM_ENGRAM_HMF8_EXP_SYMBOLS],
    const uint64_t scale_hist[256],
    hm_engram_hmf8_table_t *out_table);

/* Initialize a validated codec table directly from scale_lut[4] and exp_len[16].
 * Rejects lengths > 8, zero active symbols, or Kraft sum > 256 (and incomplete
 * multi-symbol codes where 2+ symbols have Kraft sum != 256). */
hm_transport_status_t hm_engram_hmf8_init_table_from_spec(
    const uint8_t scale_lut[HM_ENGRAM_HMF8_SCALE_LUT_LEN],
    const uint8_t exp_len[HM_ENGRAM_HMF8_EXP_SYMBOLS],
    hm_engram_hmf8_table_t *out_table);

/* Encode one raw 272-byte Engram slot into HME8 row format. Validates that the
 * 8 trailing slot pad bytes are zero and every active exponent has a valid code. */
hm_transport_status_t hm_engram_hmf8_encode_row(
    const hm_engram_hmf8_table_t *table,
    const uint8_t raw_payload[HM_ENGRAM_ROW_SLOT_BYTES],
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len);

/* Scalar reference decoder (exact oracle). Writes out_payload only after all
 * header, bitstream, length, and trailing-zero checks pass. */
hm_transport_status_t hm_engram_hmf8_decode_row_scalar(
    const hm_engram_hmf8_table_t *table,
    const uint8_t *src,
    size_t src_len,
    uint8_t out_payload[HM_ENGRAM_ROW_SLOT_BYTES]);

/* AVX-512 fast decoder (multi-symbol LUT + AVX-512 nibble/exponent assembly).
 * Falls back cleanly to scalar if AVX-512 is unavailable on the host CPU. */
hm_transport_status_t hm_engram_hmf8_decode_row_avx512(
    const hm_engram_hmf8_table_t *table,
    const uint8_t *src,
    size_t src_len,
    uint8_t out_payload[HM_ENGRAM_ROW_SLOT_BYTES]);

/* Runtime-dispatched row decoder (AVX-512 on capable x86-64 CPUs, scalar else). */
hm_transport_status_t hm_engram_hmf8_decode_row(
    const hm_engram_hmf8_table_t *table,
    const uint8_t *src,
    size_t src_len,
    uint8_t out_payload[HM_ENGRAM_ROW_SLOT_BYTES]);

/* Build an immutable flat HME8 RAM arena from contiguous 272-byte raw rows. */
hm_transport_status_t hm_engram_hmf8_arena_build_from_rows(
    const hm_engram_hmf8_arena_config_t *config,
    const uint8_t *raw_rows_272,
    hm_engram_hmf8_arena_t **out_arena);

/* Build an immutable flat HME8 RAM arena directly from a read-only raw
 * 4 KiB / 15-row Engram shard file (O_RDONLY | O_CLOEXEC; never writes file). */
hm_transport_status_t hm_engram_hmf8_arena_load_raw_shard(
    const hm_engram_hmf8_arena_config_t *config,
    const char *shard_path,
    uint64_t timeout_ns,
    hm_engram_hmf8_arena_t **out_arena);

/* Direct O(1) lookup + bit-exact decode into payload_out[272].
 * Sets *hit_out = 0 if local_row is outside the arena's [start, start+count).
 * Returns HM_TRANSPORT_E_BAD_LAYOUT (without touching payload_out) if corrupt. */
hm_transport_status_t hm_engram_hmf8_arena_lookup(
    const hm_engram_hmf8_arena_t *arena,
    uint64_t local_row,
    uint8_t payload_out[HM_ENGRAM_ROW_SLOT_BYTES],
    int *hit_out);

/* Query arena byte/row statistics and header metadata. */
hm_transport_status_t hm_engram_hmf8_arena_stats(
    const hm_engram_hmf8_arena_t *arena,
    hm_engram_hmf8_arena_stats_t *out_stats);

/* Serialize an arena to the validated HME8 binary container format. */
hm_transport_status_t hm_engram_hmf8_arena_serialized_size(
    const hm_engram_hmf8_arena_t *arena,
    size_t *out_size);
hm_transport_status_t hm_engram_hmf8_arena_serialize(
    const hm_engram_hmf8_arena_t *arena,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_written);

/* Deserialize and fully validate an HME8 binary container (magic, version,
 * Kraft, super-segment/offset monotonicity, and row-length bounds). */
hm_transport_status_t hm_engram_hmf8_arena_deserialize(
    const uint8_t *buf,
    size_t buf_len,
    int use_thp,
    hm_engram_hmf8_arena_t **out_arena);

void hm_engram_hmf8_arena_destroy(hm_engram_hmf8_arena_t *arena);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_ENGRAM_HMF8_H */
