#ifndef HALOMESH_ENGINE_H
#define HALOMESH_ENGINE_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#define HM_ASSERT static_assert
#else
#define HM_ASSERT _Static_assert
#endif

#define HM_ENGINE_ABI_VERSION 4u
#define HM_ENGINE_WORLD_SIZE 3u
#define HM_STEP_MAX_SLOTS 256u
#define HM_STEP_PAGE_MAP 4u
#define HM_STEP_INLINE_TOKENS 256u
#define HM_STEP_PREFETCH_ROWS 48u
#define HM_STEP_PREFILL_RING_TOKENS 8192u
#define HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS 1u
#define HM_ENGRAM_LAYERS 2u
#define HM_ENGRAM_COLS 24u
#define HM_KV_PAGE_BYTES 113920u
#define HM_KV_PAGE_SLOTS 37701u /* floor(4 GiB / 113920) */

typedef struct hm_engine hm_engine_t;

typedef enum {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_ABI = 3,
    HM_ENGINE_E_RDMA = 4,
    HM_ENGINE_E_LOAD = 5,
    HM_ENGINE_E_BUDGET = 6,
    HM_ENGINE_E_CAPACITY = 7,
    HM_ENGINE_E_TOKENIZER = 8,
    HM_ENGINE_E_PROTOCOL = 9,
    HM_ENGINE_E_NONFINITE = 10
} hm_engine_status_t;

/* One slot of one lockstep step. 48 bytes, static_asserted. */
typedef struct {
    uint32_t seq_id;
    uint32_t pos;          /* absolute first position of this span */
    uint16_t token_offset; /* index into inline tokens or token ring */
    uint16_t token_count;  /* decode: 1; prefill: <= 8192; verify: <= 512 */
    uint8_t kind;          /* 0 decode, 1 prefill, 2 verify, 3 cancel */
    uint8_t flags;         /* bit0 emit token, bit1 first prefill, bit2 last chunk */
    uint16_t reserved0;
    uint32_t kv_page_cur;    /* physical page slot of current tail page, UINT32_MAX = none */
    uint16_t kv_tok_in_page; /* valid tokens already in tail page, 0..127 */
    uint16_t reserved1;
    uint32_t new_pages[HM_STEP_PAGE_MAP]; /* physical slots appended this step, UINT32_MAX = none */
    uint32_t total_prompt_tokens;         /* absolute prompt length; 0 = unknown/disable skip */
    uint32_t late_flags;                  /* bit0: HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS */
} hm_step_slot_t;

/* Lockstep step descriptor. Same bytes are used locally and sent to peers.
 * Size is 13560 bytes. Pointer-free, position-independent. */
typedef struct {
    uint64_t step_id; /* strictly consecutive, starts at 1 */
    uint32_t abi_version;
    uint16_t world_size; /* must be 3 */
    uint16_t flags; /* bit0 prefetch_rows valid, bit1 prefill ring valid, bit2 tree mask valid */
    uint32_t n_slots;
    uint32_t reserved0; /* zero on the wire */
    uint64_t kv_generation;
    uint32_t tree_mask_lo; /* speculative parent/child mask */
    uint32_t tree_mask_hi;
    uint32_t n_inline_tokens; /* <= 256, used for decode/verify */
    uint32_t token_ring_slot; /* prefill ring slot written before this descriptor */
    uint32_t token_ring_offset;
    uint32_t token_ring_count; /* <= 8192 */
    uint32_t
        prefetch_rows[HM_STEP_PREFETCH_ROWS]; /* layer 0..1 x 24 columns for first next token */
    hm_step_slot_t slots[HM_STEP_MAX_SLOTS];
    uint32_t inline_tokens[HM_STEP_INLINE_TOKENS];
} hm_step_batch_t;

HM_ASSERT(sizeof(hm_step_slot_t) == 48, "step slot");
HM_ASSERT(offsetof(hm_step_slot_t, new_pages) == 24, "page map");
HM_ASSERT(offsetof(hm_step_slot_t, total_prompt_tokens) == 40, "slot tail");
HM_ASSERT(offsetof(hm_step_slot_t, late_flags) == 44, "slot late flags");
HM_ASSERT(sizeof(hm_step_batch_t) == 13560, "step descriptor");
HM_ASSERT(offsetof(hm_step_batch_t, kv_generation) == 24, "generation");
HM_ASSERT(offsetof(hm_step_batch_t, prefetch_rows) == 56, "prefetch");
HM_ASSERT(offsetof(hm_step_batch_t, slots) == 248, "slots");
HM_ASSERT(offsetof(hm_step_batch_t, inline_tokens) == 12536, "tokens");
HM_ASSERT(offsetof(hm_step_batch_t, reserved0) == 20, "reserved");

/* Per-rank little-endian .hmidx: header, section and tensor descriptors,
 * then the string table. All file and tensor byte ranges are 64-bit. */
#ifndef HALOMESH_HMIDX_H
#define HALOMESH_HMIDX_H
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

HM_ASSERT(sizeof(hm_hmidx_header_t) == 128, "hmidx header size");
HM_ASSERT(sizeof(hm_hmidx_section_t) == 64, "hmidx section size");
HM_ASSERT(sizeof(hm_hmidx_tensor_t) == 152, "hmidx tensor size");
HM_ASSERT(offsetof(hm_hmidx_header_t, model_sha256) == 64, "hmidx model digest");
HM_ASSERT(offsetof(hm_hmidx_header_t, manifest_sha256) == 96, "hmidx manifest digest");

#endif
/* On-disk .hmidx v1 format remains stable at HM_HMIDX_ENGINE_ABI_VERSION (2u)
 * across live step-batch ABI revisions so existing shard files need no rebuild. */
HM_ASSERT(HM_HMIDX_ENGINE_ABI_VERSION == 2u, "index ABI");

typedef struct {
    uint32_t seq_id;
    uint32_t token_id;
    uint32_t index; /* 0-based generated index */
    uint32_t flags; /* bit0 first, bit1 final, bit2 cancelled, bit3 prefill_done */
    uint64_t step_id;
    const uint8_t *text; /* valid only during callback, engine-owned, valid UTF-8, or NULL in token-id mode */
    uint32_t text_len;
    uint32_t slot_index; /* 0..255 slot index in step batch, or UINT32_MAX when unknown */
} hm_token_event_t;

/* Called synchronously on the orchestrator thread during hm_engine_step_batch. */
typedef int (*hm_token_cb_t)(void *ctx, const hm_token_event_t *event);

typedef struct {
    uint32_t abi_version;
    uint32_t rank;       /* 0, 1, 2 */
    uint32_t world_size; /* 3 */
    uint32_t reserved0;
    uint64_t kv_pool_bytes; /* 4 GiB */
    uint64_t hot_cache_bytes;
    uint32_t load_queue_depth; /* io_uring in-flight chunks per file */
    uint32_t reserved1;
    const char *index_path;     /* binary .hmidx, produced at shard time on dev PC */
    const char *tokenizer_path; /* rank 0 only; NULL on workers */
} hm_engine_config_t;

typedef struct {
    const char *text_path;
    const char *mtp_path;    /* optional draft shard */
    const char *vision_path; /* optional */
    uint64_t expected_bytes[3];
    uint32_t text_role;
    uint32_t mtp_role;
    uint32_t vision_role;
    uint32_t verify_blake3; /* 0 or 1 */
    /* Native NemoChonk target6: six ordered, nonempty, distinct GGUF split
     * paths (shard 0..5). Must not be combined with legacy shard fields;
     * mixed requests are rejected. */
    const char *const *gguf_paths;
    uint32_t gguf_count;
} hm_load_shards_req_t;

HM_ASSERT(sizeof(hm_load_shards_req_t) == 80, "load shards request size");
HM_ASSERT(offsetof(hm_load_shards_req_t, gguf_paths) == 64, "gguf paths offset");
HM_ASSERT(offsetof(hm_load_shards_req_t, gguf_count) == 72, "gguf count offset");
#undef HM_ASSERT

typedef struct {
    uint64_t resident_bytes;
    uint64_t nvme_read_bytes;
    uint64_t elapsed_ns;
    uint64_t per_file_ns[3];
    uint32_t files_loaded;
    uint32_t verify_ok;
    uint32_t error_stage;
    uint32_t error_file;
    uint64_t error_tensor_id;
    uint32_t vocab_size;
    uint32_t eos_token_id;
    uint32_t bos_token_id;
    uint32_t pad_token_id;
} hm_load_shards_out_t;

typedef struct {
    const uint8_t *text;
    uint32_t text_len;
    uint32_t flags;    /* bit0 add_special_tokens; chat template already rendered */
    uint32_t *out_ids; /* caller-owned, 4-byte aligned */
    uint32_t out_cap;
} hm_tokenize_req_t;

typedef struct {
    uint32_t out_len; /* tokens written, or required length on E_CAPACITY */
    uint32_t truncated;
} hm_tokenize_out_t;

hm_engine_status_t hm_engine_create(const hm_engine_config_t *cfg, hm_engine_t **out);
void hm_engine_destroy(hm_engine_t *eng);

/* Parallel local-NVMe load into the final GPU-accessible arena. No weight copies after DMA. */
hm_engine_status_t hm_engine_load_shards(hm_engine_t *eng, const hm_load_shards_req_t *req,
                                         hm_load_shards_out_t *out);

/* Exact HF tokenizer.json encode. CPU only, called at request ingress, not per token. */
hm_engine_status_t hm_engine_tokenize(hm_engine_t *eng, const hm_tokenize_req_t *req,
                                      hm_tokenize_out_t *out);

/* Execute one lockstep step. Blocks the caller (orchestrator thread) until the step
 * completes and all token events have been delivered through cb. Token events are
 * produced on rank 0 only; workers receive cb = NULL. */
hm_engine_status_t hm_engine_step_batch(hm_engine_t *eng, const hm_step_batch_t *batch,
                                        hm_token_cb_t cb, void *cb_ctx);

/* Engine allocator for buffers shared with HIP/RDMA; Rust treats them as leased. */
hm_engine_status_t hm_engine_alloc(hm_engine_t *eng, uint64_t bytes, void **out_ptr);
void hm_engine_free(hm_engine_t *eng, void *ptr);

#ifdef __cplusplus
}
#endif
#endif
