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

/* Opt-in offline-only DF2TRC2 capture ABI (compiled out in default builds where
 * HALOMESH_ENABLE_DF2_CAPTURE=OFF; every hm_engine_df2_* call fails closed with
 * HM_ENGINE_E_INVALID on default or non-capture engines). */
#define HM_DF2_CAPTURE_ABI_VERSION 1u
#define HM_DF2_MODE_FEATURE_ONLY 1u
#define HM_DF2_MODE_TEACHER 2u
#define HM_DF2_SESSION_SYNTHETIC (1u << 0)
#define HM_DF2_SESSION_FULL_HIDDEN (1u << 2)
#define HM_DF2_SESSION_SAMPLED (1u << 3)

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
    uint32_t abi_version; /* must equal HM_DF2_CAPTURE_ABI_VERSION (1) */
    uint32_t seq_id;      /* single bound offline sequence ID (nonzero) */
    uint32_t mode;        /* HM_DF2_MODE_FEATURE_ONLY or HM_DF2_MODE_TEACHER */
    uint32_t teacher_k;   /* 0 for FEATURE_ONLY; 32..512 for TEACHER */
    uint32_t flags;       /* HM_DF2_SESSION_* mask */
    float sample_temp;    /* > 0 when HM_DF2_SESSION_SAMPLED, else 0 */
    float sample_top_p;   /* (0, 1] when HM_DF2_SESSION_SAMPLED, else 0 */
    int32_t sample_top_k; /* 0..129280 when HM_DF2_SESSION_SAMPLED, else 0 */
} hm_df2_session_cfg_t;

typedef struct {
    uint32_t abi_version; /* must equal HM_DF2_CAPTURE_ABI_VERSION (1) */
    uint32_t seq_id;      /* must match active bound offline seq_id */
    const char *out_path; /* must end in .features.df2trc2 or .teacher.df2trc2 */
} hm_df2_flush_req_t;

typedef struct {
    uint64_t bytes_written;
    uint32_t committed_rows;
    uint32_t prompt_rows;
    uint32_t mode;
    uint32_t teacher_k;
    uint8_t sha256[32];
} hm_df2_flush_out_t;

HM_RUNTIME_ASSERT(sizeof(hm_runtime_link_cfg_t) == 40, "link cfg");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_fabric_config_t) == 136, "fabric cfg");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_image_t) == 32, "image");
HM_RUNTIME_ASSERT(sizeof(hm_runtime_sample_params_t) == 40, "sample params");
HM_RUNTIME_ASSERT(sizeof(hm_df2_session_cfg_t) == 32, "df2 session cfg");
HM_RUNTIME_ASSERT(sizeof(hm_df2_flush_req_t) == 16, "df2 flush req");
HM_RUNTIME_ASSERT(sizeof(hm_df2_flush_out_t) == 56, "df2 flush out");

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
HM_RUNTIME_API hm_engine_status_t hm_engine_purge_scope(
    hm_engine_t *eng, uint64_t scope_hash);
HM_RUNTIME_API hm_engine_status_t hm_engine_set_seq_sampling(
    hm_engine_t *eng, const hm_runtime_sample_params_t *params);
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
HM_RUNTIME_API hm_engine_status_t hm_engine_run_worker_loop(hm_engine_t *eng);
/* Offline-only DF2TRC2 capture session control (rank 0, capture-enabled builds only).
 * Fails closed with HM_ENGINE_E_INVALID on default builds or engines without capture armed. */
HM_RUNTIME_API hm_engine_status_t hm_engine_df2_begin_session(
    hm_engine_t *eng, const hm_df2_session_cfg_t *cfg);
HM_RUNTIME_API hm_engine_status_t hm_engine_df2_flush_session(
    hm_engine_t *eng, const hm_df2_flush_req_t *req, hm_df2_flush_out_t *out);
HM_RUNTIME_API hm_engine_status_t hm_engine_df2_abort_session(
    hm_engine_t *eng, uint32_t seq_id);
/* Rank-agreed offline DF2TRC2 batch boundary (rank 0 only). phase 0 = before an
 * isolated sequence, phase 1 = after its cancel/reset. Requires every rank to
 * have empty sequence/pending capture state, enforces strictly ordered
 * pre/post boundaries with matching seq_id, and fails closed on disagreement. */
HM_RUNTIME_API hm_engine_status_t hm_engine_df2_sequence_boundary(
    hm_engine_t *eng, uint32_t seq_ordinal, uint32_t seq_phase, uint32_t seq_id);

#ifdef __cplusplus
}
#endif

HM_RUNTIME_ASSERT(HM_RUNTIME_ABI_VERSION == HM_ENGINE_ABI_VERSION, "abi versions");

#endif
