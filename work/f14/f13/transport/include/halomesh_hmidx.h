#ifndef HALOMESH_HMIDX_H
#define HALOMESH_HMIDX_H

/* Binary per-rank index emitted by ops/shard_model.py (rank{r}.hmidx) and
 * consumed by hm_engine_load_shards (kernels/include/halomesh_engine.h:113).
 *
 * Layout (little-endian, packed):
 *   hm_hmidx_header_t
 *   hm_hmidx_section_t[section_count]
 *   hm_hmidx_tensor_t[tensor_count]   (dense-first, then numeric layer/expert)
 *   uint8_t string_bytes[]            (NUL-terminated names/source filenames)
 *
 * All offsets and lengths are 64-bit. stored_length <= logical_length is
 * enforced by the emitter: a packed storage mode is never selected when it
 * would grow the tensor. Digests are 32 bytes, selected by digest_alg.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define HM_HMIDX_ASSERT static_assert
#else
#define HM_HMIDX_ASSERT _Static_assert
#endif

#define HM_HMIDX_MAGIC "HMID"
#define HM_HMIDX_VERSION 1u
#define HM_HMIDX_ENGINE_ABI_VERSION 2u
#define HM_HMIDX_DIGEST_SHA256 1u
#define HM_HMIDX_DIGEST_BLAKE3 2u

#define HM_HMIDX_FLAG_REPLICATED 0x1u
#define HM_HMIDX_FLAG_SCALE 0x2u

typedef enum hm_hmidx_dtype {
    HM_HMIDX_DTYPE_BF16 = 0,
    HM_HMIDX_DTYPE_F16 = 1,
    HM_HMIDX_DTYPE_F32 = 2,
    HM_HMIDX_DTYPE_F64 = 3,
    HM_HMIDX_DTYPE_I8 = 4,
    HM_HMIDX_DTYPE_F8_E4M3 = 5,
    HM_HMIDX_DTYPE_F8_E8M0 = 6,
    HM_HMIDX_DTYPE_I64 = 7
} hm_hmidx_dtype_t;

typedef enum hm_hmidx_axis {
    HM_HMIDX_AXIS_FULL = 0,
    HM_HMIDX_AXIS_ROW = 1,
    HM_HMIDX_AXIS_COL = 2,
    HM_HMIDX_AXIS_FLAT = 3
} hm_hmidx_axis_t;

typedef enum hm_hmidx_section {
    HM_HMIDX_SECTION_TEXT = 0,
    HM_HMIDX_SECTION_MTP = 1,
    HM_HMIDX_SECTION_VISION = 2,
    HM_HMIDX_SECTION_DFLY = 3,
    HM_HMIDX_SECTION_DSPINE2 = 4
} hm_hmidx_section_kind_t;

typedef enum hm_hmidx_storage {
    HM_HMIDX_STORAGE_RAW = 0,
    HM_HMIDX_STORAGE_UE8M0_2BIT = 1,
    HM_HMIDX_STORAGE_ZIPSERV3B = 2,
    HM_HMIDX_STORAGE_MODE_A = 3
} hm_hmidx_storage_t;

typedef struct __attribute__((packed)) hm_hmidx_header_t {
    uint8_t magic[4]; /* "HMID" */
    uint32_t version;
    uint32_t engine_abi;
    uint32_t rank;
    uint32_t world_size;
    uint32_t digest_alg;
    uint32_t section_count;
    uint32_t tensor_count;
    uint64_t string_bytes;
    uint64_t section_offset;
    uint64_t string_offset;
    uint64_t file_bytes;
    uint8_t model_sha256[32];
    uint8_t manifest_sha256[32];
} hm_hmidx_header_t;

typedef struct __attribute__((packed)) hm_hmidx_section_t {
    uint32_t section;
    uint32_t name_offset;
    uint32_t name_len;
    uint32_t reserved;
    uint64_t size;
    uint8_t sha256[32];
    uint64_t reserved2;
} hm_hmidx_section_t;

typedef struct __attribute__((packed)) hm_hmidx_tensor_t {
    uint64_t source_offset;
    uint64_t source_length;
    uint64_t destination_offset;
    uint64_t logical_length;
    uint64_t stored_length;
    uint32_t tensor_id;
    uint32_t layer;  /* numeric layer, UINT32_MAX when absent */
    uint32_t expert; /* numeric expert, UINT32_MAX when absent */
    uint32_t section;
    uint32_t storage;
    uint32_t dtype;
    uint32_t axis;
    uint32_t flags;
    uint32_t name_offset;
    uint32_t name_len;
    uint32_t source_file_offset;
    uint32_t source_file_len;
    uint8_t source_sha256[32];
    uint8_t stored_sha256[32];
} hm_hmidx_tensor_t;

HM_HMIDX_ASSERT(sizeof(hm_hmidx_header_t) == 128, "hmidx header size");
HM_HMIDX_ASSERT(sizeof(hm_hmidx_section_t) == 64, "hmidx section size");
HM_HMIDX_ASSERT(sizeof(hm_hmidx_tensor_t) == 152, "hmidx tensor size");
HM_HMIDX_ASSERT(offsetof(hm_hmidx_header_t, model_sha256) == 64, "hmidx model digest");
HM_HMIDX_ASSERT(offsetof(hm_hmidx_header_t, manifest_sha256) == 96, "hmidx manifest digest");

#undef HM_HMIDX_ASSERT

#ifdef __cplusplus
}
#endif
#endif /* HALOMESH_HMIDX_H */
