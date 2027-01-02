/* Additive shared physical NPU context ABI for XDNA 2 audio.
 *
 * One process-wide instance represents the one NPU on a node and owns the
 * single authenticated co-resident resident context. Callers attach to that
 * instance and submit work through one bounded FIFO arbiter queue. There is
 * no per-caller context, no competing-context creation and no automatic
 * fallback. Aggregate DRAM bandwidth is a first-class context field enforced
 * across all callers through one token bucket; per-job charges are the
 * conservative official chunk traffic estimate. This ABI is available only
 * in the opt-in resident development candidate; other builds fail closed.
 * Node-level cross-process exclusivity is a deployment requirement and is
 * not claimed by this in-process ABI. No runtime unlock, driver change,
 * artifact replacement, device probing or external service is used.
 */
#ifndef HALOMESH_AUDIO_SHARED_CONTEXT_ABI_H
#define HALOMESH_AUDIO_SHARED_CONTEXT_ABI_H

#include "halomesh_audio.h"
#include "halomesh_audio_xdna2_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define HM_AUDIO_SHARED_CONTEXT_ABI_VERSION 1u

typedef struct hm_audio_shared_context hm_audio_shared_context_t;

typedef struct {
    uint32_t struct_size;   /* sizeof(hm_audio_shared_context_config_t) */
    uint32_t abi_version;   /* HM_AUDIO_SHARED_CONTEXT_ABI_VERSION */
    uint32_t flags;         /* must be 0 */
    uint32_t node_id;       /* must match local node id; one NPU per node */
    uint32_t max_callers;   /* required 1..16 */
    uint32_t max_queue_depth; /* required 1..64; active + waiting jobs */
    uint32_t active_cols;   /* must be 2 (co-resident fixed partition) */
    uint32_t reserved0;     /* must be 0 */
    double aggregate_bandwidth_gbs; /* required [0.25, 2.436] aggregate cap */
    const char *model_dir;  /* required read-only model directory */
    const char *resident_package_dir; /* required authenticated resident package */
    uint64_t reserved[4];   /* must be zero */
} hm_audio_shared_context_config_t;

typedef struct {
    uint32_t struct_size;   /* sizeof(hm_audio_shared_caller_t) */
    uint32_t caller_slot;   /* 1-based caller slot within max_callers */
    uint64_t caller_token;  /* opaque attachment token */
} hm_audio_shared_caller_t;

typedef struct {
    uint32_t struct_size;   /* sizeof(hm_audio_shared_context_status_t) */
    uint32_t node_id;
    uint32_t caller_count;
    uint32_t max_callers;
    uint32_t queue_depth;   /* active + waiting jobs */
    uint32_t max_queue_depth;
    uint32_t active_cols;
    uint32_t competing_contexts; /* always 0 on a valid shared context */
    uint32_t faulted;       /* 1 after fail-closed backend/NPU fault */
    uint32_t reserved0;
    uint64_t jobs_completed;
    uint64_t jobs_failed;
    uint64_t bytes_accounted; /* aggregate bytes charged by shared pacer */
    double aggregate_bandwidth_gbs;
    uint64_t reserved[4];
} hm_audio_shared_context_status_t;

/* Open the exclusive single shared context for this node. Rejects a second
 * shared context, a competing resident plugin context, invalid configuration,
 * missing/tampered artifacts and any unavailable native adapter. */
HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_open(
    const hm_audio_shared_context_config_t *cfg,
    hm_audio_shared_context_t **out_ctx, char *err, size_t err_len);

/* Attach a caller to the one shared context. Callers cannot create contexts. */
HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_attach(
    hm_audio_shared_context_t *ctx, hm_audio_shared_caller_t *out_caller,
    char *err, size_t err_len);

/* Detach a caller; rejects while that caller has queued or active work. */
HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_detach(
    hm_audio_shared_context_t *ctx, const hm_audio_shared_caller_t *caller,
    char *err, size_t err_len);

/* Synchronous transcribe submitted by an attached caller. Calls from all
 * callers are serialized in bounded FIFO order; the aggregate bandwidth field
 * charges and paces every job before it reaches the single NPU context. */
HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_transcribe(
    hm_audio_shared_context_t *ctx, const hm_audio_shared_caller_t *caller,
    const float *log_mel, int frames, const uint8_t *frame_mask, int num_mels,
    const char *language, int transcript_mode, char *out_text, size_t out_text_cap,
    char *err, size_t err_len);

HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_status(
    hm_audio_shared_context_t *ctx, hm_audio_shared_context_status_t *out,
    char *err, size_t err_len);

/* Close only when idle; releases the one NPU context, host adapter and
 * process exclusivity. Busy close fails closed and requires caller drain. */
HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_close(
    hm_audio_shared_context_t *ctx, char *err, size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_AUDIO_SHARED_CONTEXT_ABI_H */
