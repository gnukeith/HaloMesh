#ifndef HALOMESH_RUNTIME_H
#define HALOMESH_RUNTIME_H

/* HaloMesh runtime ABI v3: fabric, vision, sampling, draft seeding and worker loop
 * on top of kernels/include/halomesh_engine.h. Every symbol is plain C and returns an
 * explicit hm_engine_status_t; no exception crosses this boundary. */

#include <stdint.h>
#include "halomesh_engine.h"

#ifdef __cplusplus
#define HM_RUNTIME_ASSERT static_assert
#else
#define HM_RUNTIME_ASSERT _Static_assert
#endif

#if defined(__GNUC__) || defined(__clang__)
#define HM_RUNTIME_API __attribute__((visibility("default")))
#else
#define HM_RUNTIME_API
#endif

#define HM_RUNTIME_ABI_VERSION 3u
#define HM_DRAFT_SOURCE_SUFFIX 1u
#define HM_DRAFT_SOURCE_TEMPLATE 2u
#define HM_DRAFT_SOURCE_POOL 3u
#define HM_PARKED_FLAG_HAS_IMAGES 1u
#define HM_PARKED_FLAG_PREFIX_END 2u
#define HM_PARKED_FLAG_PRUNED_TARGET 4u
#define HM_PARKED_FLAG_FINISHED 8u

typedef struct {
    const char *dev_name;
    const char *netdev;
    const char *local_ip;
    const char *peer_ip;
    uint32_t peer_id;
    uint8_t gid_index;
    uint8_t port_num;
    uint16_t reserved;
} hm_runtime_link_cfg_t;

typedef struct {
    uint32_t abi_version;
    uint32_t node_id;      /* 0, 1, 2 */
    uint32_t qps_per_peer; /* 1, 2, or 4 */
    uint32_t timeout_ms;
    const char *key_path;
    hm_runtime_link_cfg_t links[2];
    const char *engram_layer1_path;
    const char *engram_layer14_path;
    const char *engram_token_map_path;
    uint64_t engram_hot_bytes;
} hm_runtime_fabric_config_t;

typedef struct {
    const uint8_t *bytes;
    uint64_t byte_len;
    const char *media_type; /* "image/png", "image/jpeg", "image/webp" */
    uint32_t seq_id;
    uint32_t image_index;
} hm_runtime_image_t;

typedef struct {
    uint32_t seq_id;
    float temperature;
    float top_p;
    uint32_t top_k;
    uint64_t seed;
    uint32_t max_tokens;
    uint32_t eos_token_id;
    uint32_t flags; /* bit0: enable_speculation */
} hm_runtime_sample_params_t;

typedef struct {
    uint64_t scope_hash;
    uint32_t image_index;
    int32_t n_llm_h;
    int32_t n_llm_w;
    uint32_t policy;
    uint32_t encoded;
    uint32_t reserved0;
    uint8_t vision_key[32];
} hm_runtime_parked_image_t;

typedef struct {
    uint64_t scope_hash;
    uint32_t processed;      /* KV rows computed (H - 1) */
    uint32_t history_end;    /* expanded history end (H) */
    uint32_t emitted;        /* cumulative emitted tokens */
    uint32_t image_count;    /* total bound images */
    uint32_t next_image;     /* consumed images (must equal image_count) */
    uint32_t last_token_id;  /* pending token at history.end - 1 */
    uint32_t flags;          /* HM_PARKED_FLAG_* */
    uint32_t reserved0;
} hm_runtime_parked_state_t;

HM_RUNTIME_ASSERT(sizeof(hm_runtime_link_cfg_t) == 40, "link cfg");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_fabric_config_t) == 136, "fabric cfg");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_image_t) == 32, "image");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_sample_params_t) == 40, "sample params");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_parked_image_t) == 64, "parked image");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_parked_state_t) == 40, "parked state");

#ifdef __cplusplus
extern "C" {
#endif

HM_RUNTIME_API hm_engine_status_t hm_engine_connect_fabric(
    hm_engine_t *eng, const hm_runtime_fabric_config_t *cfg);
/* Optional, rank zero, text only. Call once before the first prefill, including on a miss.
 * The caller derives scope_hash from authenticated identity, model and tokenizer.
 * Stage only tokens[matched..] with FIRST_PREFILL and pos=matched. A hit always
 * leaves a tail token. Cancel unused sequence IDs through the normal step API. */
HM_RUNTIME_API hm_engine_status_t hm_engine_attach_prefix(
    hm_engine_t *eng, uint32_t seq_id, uint64_t scope_hash, const uint32_t *tokens,
    uint32_t token_count, uint32_t *out_matched_tokens);
/* Sorted, positive page-aligned boundaries in token units. The optional
 * telemetry outputs are page numbers. UINT32_MAX means no known difference. */
HM_RUNTIME_API hm_engine_status_t hm_engine_attach_prefix_ex(
    hm_engine_t *eng, uint32_t seq_id, uint64_t scope_hash,
    const uint32_t *tokens, uint32_t token_count,
    const uint32_t *boundaries, uint32_t boundary_count,
    uint32_t *out_matched_tokens, uint32_t *out_first_diff_page,
    uint32_t *out_system_tools_page);
HM_RUNTIME_API hm_engine_status_t hm_engine_stage_prefill_tokens(
    hm_engine_t *eng, uint32_t ring_slot, const uint32_t *tokens, uint32_t count);
HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_images(
    hm_engine_t *eng, uint32_t seq_id, const hm_runtime_image_t *images, uint32_t n_images);
/* The legacy setter and scope zero bypass embedding reuse. Use the same
 * authenticated scope as prefix attachment. Purge on rank zero before
 * reauthorizing access. The purge waits for all connected ranks. */
HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_images_scoped(
    hm_engine_t *eng, uint32_t seq_id, uint64_t scope_hash,
    const hm_runtime_image_t *images, uint32_t n_images);
/* Rank zero, optional. Start the next submitted image with *cursor = 0.
 * Each call finishes at most one layer. Pass back the updated cursor after
 * servicing decode/purge. When *ready is 1, place this image first in the
 * next image batch. Text-only steps may run between calls. One image may be
 * staged at a time. Cancel its sequence or purge to discard the cursor.
 * Any scope purge clears shared scratch and invalidates outstanding cursors. */
HM_RUNTIME_API hm_engine_status_t hm_engine_vision_slice(
    hm_engine_t *eng, uint32_t seq_id, uint64_t *cursor, uint32_t *ready);
/* Rank zero. Cache invalidation for scope_hash across connected ranks during
 * live work: drops cached prefix/vision entries and cancels future captures
 * without failing on in-flight sequences. Do not use as key revocation. */
HM_RUNTIME_API hm_engine_status_t hm_engine_purge_scope(
    hm_engine_t *eng, uint64_t scope_hash);
/* Rank zero, mandatory for administrative key/scope revocation. Caller must
 * cancel and drain every active, queued, and parked sequence of scope_hash
 * before calling. Requires connected, ready multi-rank fabric (versioned
 * kCmdRevoke v3 two-phase protocol negotiated at startup), fails closed on any violated native
 * precondition, scrubs GPU/host/vision/checkpoint/transport residue on all
 * ranks, and preserves unrelated live tenant state (including active unrelated
 * vision slices and concurrent unrelated image staging). */
HM_RUNTIME_API hm_engine_status_t hm_engine_revoke_scope(
    hm_engine_t *eng, uint64_t scope_hash);
HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_sampling(
    hm_engine_t *eng, const hm_runtime_sample_params_t *params);
/* Optional, rank zero. Read expanded history/image coordinates for a live
 * sequence before parking or resuming a multimodal parked session. Never
 * called on the decode hot path. */
HM_RUNTIME_API hm_engine_status_t hm_engine_get_parked_state(
    hm_engine_t *eng, uint32_t seq_id, hm_runtime_parked_state_t *out_state,
    hm_runtime_parked_image_t *out_images, uint32_t image_cap);
/* Optional, rank zero. Seed external speculative draft tokens (suffix/template/pool)
 * for a sequence before its next decode step. Overwrites any unconsumed seed for seq_id.
 * Pass count == 0 to clear. */
HM_RUNTIME_API hm_engine_status_t hm_engine_seed_drafts(
    hm_engine_t *eng, uint32_t seq_id, const uint32_t *tokens, uint32_t count,
    uint32_t source);
/* Optional, rank zero. mode == 0: engine detokenizes UTF-8 into event.text (default);
 * mode == 1: engine omits event.text (NULL, len 0) for API-side detokenization. */
HM_RUNTIME_API hm_engine_status_t hm_engine_set_text_mode(
    hm_engine_t *eng, uint32_t mode);
/* Lock-free health probe: returns HM_ENGINE_OK while fabric is connected and healthy,
 * HM_ENGINE_E_RDMA after any fatal GPU or RDMA fault, HM_ENGINE_E_INVALID on null. */
HM_RUNTIME_API hm_engine_status_t hm_engine_health(const hm_engine_t *eng);
HM_RUNTIME_API hm_engine_status_t hm_engine_run_worker_loop(hm_engine_t *eng);

#ifdef __cplusplus
}
#endif

HM_RUNTIME_ASSERT(HM_RUNTIME_ABI_VERSION == HM_ENGINE_ABI_VERSION, "abi versions");

#endif
