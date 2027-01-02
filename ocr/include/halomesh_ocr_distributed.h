/* HaloMesh CPU OCR multi-rank crop distribution over project CPU RoCE C ABI.
 *
 * This is an opt-in new ABI only; no existing hm_ocr_* signature or engine
 * path is changed. The distributor exchanges framed batches over the supplied
 * RoCE transport vtable, validates every rank and owner identity, reassembles
 * results strictly by reading order, and fails closed on any transport,
 * identity, ownership, completeness, cancellation or deadline error.
 */
#ifndef HALOMESH_OCR_DISTRIBUTED_H
#define HALOMESH_OCR_DISTRIBUTED_H

#include "halomesh_ocr.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HM_OCR_DISTRIBUTED_ABI_VERSION 1u
#define HM_OCR_DISTRIBUTED_WORLD_SIZE 3u
#define HM_OCR_DISTRIBUTED_HEADER_BYTES 256u
#define HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2 1u

typedef struct hm_ocr_distributed hm_ocr_distributed_t;

/* Transport vtable matching the project CPU RoCE transport C ABI:
 * health + one-round allgather of disjoint per-rank byte slices. Only
 * HM_OCR_CROP_TRANSPORT_KIND_ROCE_V2 is accepted; TCP/local fallbacks fail.
 * `timeout_ms` bounds the caller waiting budget; a live adapter must reject
 * before entering a blocking verbs operation whose configured timeout exceeds
 * the remaining budget. */
typedef struct hm_ocr_crop_transport_vtable {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t kind;
    uint32_t world_size;
    uint32_t slots;
    uint32_t reserved;
    void *ctx;
    hm_ocr_status_t (*health)(void *ctx, uint32_t timeout_ms,
                              char *err, size_t err_len);
    hm_ocr_status_t (*allgather)(void *ctx, uint32_t slot,
                                 const uint64_t rank_offsets[HM_OCR_DISTRIBUTED_WORLD_SIZE],
                                 const uint64_t rank_bytes[HM_OCR_DISTRIBUTED_WORLD_SIZE],
                                 const void *local_src, void *full_dst,
                                 uint32_t timeout_ms,
                                 char *err, size_t err_len);
} hm_ocr_crop_transport_vtable_t;

/* Per-rank executor callback table. When config->handler is NULL the rank
 * uses config->local_engine through the existing hm_ocr_recognize_crops and
 * hm_ocr_purge_owner C ABI. */
typedef struct hm_ocr_rank_handler_vtable {
    uint32_t abi_version;
    uint32_t struct_size;
    void *ctx;
    hm_ocr_status_t (*recognize)(void *ctx, uint64_t owner_id,
                                 const hm_ocr_crop_input_t *crops, size_t n_crops,
                                 uint32_t timeout_ms, hm_ocr_result_t **out_result,
                                 char *err, size_t err_len);
    hm_ocr_status_t (*purge_owner)(void *ctx, uint64_t owner_id,
                                   char *err, size_t err_len);
} hm_ocr_rank_handler_vtable_t;

typedef struct hm_ocr_distributed_shape {
    uint32_t patch_size;
    uint32_t spatial_merge_size;
    uint32_t vis_layers;
    uint32_t vis_hidden;
    uint32_t vis_intermediate;
    uint32_t llm_layers;
    uint32_t llm_hidden;
    uint32_t llm_intermediate;
    uint32_t llm_heads;
    uint32_t llm_kv_heads;
    uint32_t llm_head_dim;
    uint32_t vocab_size;
    uint32_t max_context_tokens;
    uint32_t min_pixels;
    uint32_t max_pixels;
    uint32_t default_max_new_tokens;
} hm_ocr_distributed_shape_t;

typedef struct hm_ocr_distributed_rank_desc {
    uint32_t rank_id;
    uint32_t max_concurrent_crops;
    uint64_t available_mem_bytes;
    uint64_t reserved_static_bytes;
    uint64_t max_kv_and_scratch_bytes;
} hm_ocr_distributed_rank_desc_t;

typedef struct hm_ocr_distributed_policy {
    uint32_t coordinator_rank;
    uint32_t allow_remote_ranks;
    uint32_t fail_on_unavailable_rank;
    uint32_t max_batch_crops;
    uint64_t min_headroom_bytes;
} hm_ocr_distributed_policy_t;

typedef struct hm_ocr_distributed_config {
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t local_rank;
    uint32_t coordinator_rank;
    uint32_t transport_kind;
    uint32_t max_in_flight_crops;
    uint32_t max_message_bytes;
    uint32_t reserved;
    /* Non-zero, distinct rank identities checked in every frame. */
    uint64_t expected_identity[HM_OCR_DISTRIBUTED_WORLD_SIZE];
    /* vtable/callbacks must be RoCE v2, world_size 3, slots 1..64; copied at open. */
    const hm_ocr_crop_transport_vtable_t *transport;
    const hm_ocr_rank_handler_vtable_t *handler;
    hm_ocr_engine_t *local_engine;
    hm_ocr_distributed_shape_t shape;
    hm_ocr_distributed_rank_desc_t ranks[HM_OCR_DISTRIBUTED_WORLD_SIZE];
    hm_ocr_distributed_policy_t policy;
} hm_ocr_distributed_config_t;

HM_OCR_API hm_ocr_status_t hm_ocr_distributed_open(
    const hm_ocr_distributed_config_t *config,
    hm_ocr_distributed_t **out,
    char *err, size_t err_len);

HM_OCR_API void hm_ocr_distributed_close(hm_ocr_distributed_t *distributor);

/* Coordinator (coordinator_rank == 0): distribute one crop request across all
 * three independently loaded ranks and return a result ordered strictly by
 * reading order 0..n_crops-1. Every participating rank must complete before
 * publication; malformed/incomplete/cross-owner/cross-rank replies fail with
 * *out_result == NULL. regions_opt may be NULL; when present its reading_order
 * values must form a 0..n_crops-1 bijection. */
HM_OCR_API hm_ocr_status_t hm_ocr_distributed_recognize(
    hm_ocr_distributed_t *distributor, uint64_t owner_id,
    const hm_ocr_crop_input_t *crops,
    const hm_ocr_layout_region_t *regions_opt,
    size_t n_crops, uint32_t timeout_ms,
    hm_ocr_result_t **out_result,
    char *err, size_t err_len);

/* Worker rank: participate in one coordinator request or purge round. Must run
 * concurrently on ranks 1 and 2 while the coordinator calls recognize/purge.
 * A transport/collective error is fatal; callers must not retry on the same
 * distributor after a broken exchange. */
HM_OCR_API hm_ocr_status_t hm_ocr_distributed_serve(
    hm_ocr_distributed_t *rank, uint32_t timeout_ms,
    char *err, size_t err_len);

/* Per-owner purge. On the coordinator this requests short-circuiting of an
 * active matching-owner request (its recognize returns HM_OCR_ERR_CANCELLED
 * after broadcasting purge and collecting all rank purge acknowledgements), or
 * runs a standalone purge exchange when idle. Returns HM_OCR_OK once the
 * request has been flagged; active-request callers observe completion when
 * recognize returns. On a worker rank it purges the local handler owner state. */
HM_OCR_API hm_ocr_status_t hm_ocr_distributed_purge_owner(
    hm_ocr_distributed_t *distributor, uint64_t owner_id, uint32_t timeout_ms,
    char *err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif
