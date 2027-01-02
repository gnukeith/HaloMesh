/* Additive v2 NPU plug-in C ABI for HaloMesh XDNA 2 audio backend.
 *
 * Byte-for-byte aligned with Track B2 Section 4.4 and compatible with Pod 1's
 * halomesh_audio.h v2 additions via the HM_AUDIO_ABI_VERSION_V2 include guard.
 * Keeps HM_AUDIO_ABI_VERSION == 1u and hm_audio_npu_vtable_t untouched.
 */
#ifndef HALOMESH_AUDIO_XDNA2_ABI_H
#define HALOMESH_AUDIO_XDNA2_ABI_H

#include "halomesh_audio.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef HM_AUDIO_ABI_VERSION_V2
#define HM_AUDIO_ABI_VERSION_V2 2u

#define HM_AUDIO_CAP_V2           (1ull << 0)
#define HM_AUDIO_CAP_ZERO_COPY_BO (1ull << 1) /* AMDXDNA_BO_SHMEM + bounds-checked SYNC_BO */
#define HM_AUDIO_CAP_SESSIONS     (1ull << 2)
#define HM_AUDIO_CAP_BATCH_DECODE (1ull << 3)
#define HM_AUDIO_CAP_CTC_SPEC_K8  (1ull << 4) /* aux_ctc.heads.8 lossless K=8 verify */
#define HM_AUDIO_CAP_REMOTE_MTLS  (1ull << 5) /* non-PFC 100GbE TCP/mTLS forwarding */
#define HM_AUDIO_CAP_NATIVE_BF16  (1ull << 6) /* required default: lossless BF16 mac_elem_64 */
#define HM_AUDIO_CAP_OPTIN_BFP16  (1ull << 7) /* explicit opt-in frontier mode (off by default) */
#define HM_AUDIO_CAP_POWER_PACING (1ull << 8) /* DRM_AMDXDNA_SET_POWER_MODE + col partitioning */

typedef enum {
    HM_AUDIO_BO_SYNC_TO_DEVICE   = 0u, /* maps to SYNC_DIRECT_TO_DEVICE (0U) */
    HM_AUDIO_BO_SYNC_FROM_DEVICE = 1u, /* maps to SYNC_DIRECT_FROM_DEVICE (1U) */
} hm_audio_bo_sync_dir_t;

typedef enum {
    HM_AUDIO_BO_KIND_PCM_F32  = 0u,
    HM_AUDIO_BO_KIND_MEL_F32  = 1u,
    HM_AUDIO_BO_KIND_MEL_BF16 = 2u,
    HM_AUDIO_BO_KIND_BYTES    = 3u,
} hm_audio_bo_kind_t;

typedef enum {
    HM_AUDIO_BO_READ     = 1u << 0,
    HM_AUDIO_BO_WRITE    = 1u << 1,
    HM_AUDIO_BO_HOST_MAP = 1u << 2,
    HM_AUDIO_BO_SHMEM    = 1u << 3,
} hm_audio_bo_flags_t;

typedef struct {
    int32_t  fd;       /* sync_file / dma-fence fd, -1 if none */
    uint32_t flags;    /* bit0: signal on complete, bit1: wait before submit */
    uint64_t user_data;
    uint64_t reserved[2];
} hm_audio_fence_t;

typedef struct {
    uint32_t        struct_size; /* sizeof(hm_audio_session_cfg_t) */
    uint32_t        flags;
    const char     *language;         /* two-letter code or NULL for auto-detect */
    uint32_t        transcript_mode;  /* hm_audio_transcript_mode_t */
    uint32_t        max_decoder_tokens; /* 0 = model default 512 */
    uint32_t        node_id;          /* sticky target NPU node id */
    const char     *node_endpoint;    /* remote endpoint, NULL for local */
    const uint32_t *prompt_token_ids; /* optional override; NULL = Cohere prompt */
    uint32_t        n_prompt_tokens;  /* 0 when prompt_token_ids == NULL */
    uint64_t        reserved[4];
} hm_audio_session_cfg_t;

#define HM_AUDIO_DECODE_GREEDY 0u
#define HM_AUDIO_DECODE_VERIFY 1u

typedef struct {
    uint64_t        session;
    const uint32_t *input_tokens; /* GREEDY: 1 token or NULL; VERIFY: 1..K draft tokens */
    uint32_t        n_input;
    uint32_t        mode;         /* HM_AUDIO_DECODE_GREEDY / HM_AUDIO_DECODE_VERIFY */
    uint32_t        flags;
    uint32_t        out_next_token;
    uint32_t        out_accepted; /* VERIFY: accepted prefix count 0..n_input */
    uint32_t        out_eos;      /* 1 if next token is EOS */
    uint32_t        status;       /* per-item hm_audio_status_t */
    uint64_t        reserved[2];
} hm_audio_decode_item_t;

struct hm_audio_remote_vtable;

typedef struct {
    uint32_t abi_version; /* == HM_AUDIO_ABI_VERSION_V2 */
    uint32_t struct_size; /* >= sizeof(hm_audio_npu_vtable_v2_t) */
    /* v1 compatibility functions */
    hm_audio_status_t (*load)(const char *model_dir, void **ctx, char *err, size_t err_len);
    void (*unload)(void *ctx);
    hm_audio_status_t (*transcribe_features)(void *ctx, const float *log_mel, int frames,
                                             const uint8_t *frame_mask, int num_mels,
                                             const char *language, int transcript_mode,
                                             char *out_text, size_t out_text_cap,
                                             char *err, size_t err_len);
    /* v2 capability, firmware health, and dynamic power/column pacing */
    hm_audio_status_t (*query_caps)(void *ctx, uint64_t *caps, uint32_t *max_batch,
                                    uint32_t *max_verify_k, uint64_t *sram_bytes,
                                    char *err, size_t err_len);
    hm_audio_status_t (*probe_health)(void *ctx, uint32_t *fw_major, uint32_t *fw_minor,
                                      uint32_t *fatal_error_type, char *err, size_t err_len);
    hm_audio_status_t (*set_power_mode)(void *ctx, uint32_t power_mode, uint32_t active_cols,
                                        char *err, size_t err_len);
    /* zero-copy non-coherent SHMEM BOs + explicit bounds-checked SYNC_BO + fences */
    hm_audio_status_t (*bo_create)(void *ctx, uint64_t size, uint32_t kind, uint32_t flags,
                                   uint64_t *out_handle, void **out_map_ptr,
                                   char *err, size_t err_len);
    hm_audio_status_t (*bo_destroy)(void *ctx, uint64_t handle, char *err, size_t err_len);
    hm_audio_status_t (*bo_sync)(void *ctx, uint64_t handle, uint32_t sync_dir,
                                 uint64_t offset, uint64_t size,
                                 char *err, size_t err_len);
    /* stateful sticky sessions + batched/CTC-Spec decode */
    hm_audio_status_t (*session_open)(void *ctx, const hm_audio_session_cfg_t *cfg,
                                      uint64_t *out_session, char *err, size_t err_len);
    hm_audio_status_t (*session_push_chunk)(void *ctx, uint64_t session,
                                            uint64_t mel_bo_handle, uint64_t mel_offset,
                                            uint32_t frames, uint32_t valid_frames,
                                            uint32_t chunk_seq, uint32_t flags,
                                            hm_audio_fence_t *fence,
                                            char *err, size_t err_len);
    hm_audio_status_t (*session_decode_batch)(void *ctx, hm_audio_decode_item_t *items,
                                              uint32_t n_items, uint32_t flags,
                                              hm_audio_fence_t *fence,
                                              char *err, size_t err_len);
    hm_audio_status_t (*fence_wait)(void *ctx, hm_audio_fence_t *fence, uint32_t timeout_ms,
                                    hm_audio_status_t *op_status, char *err, size_t err_len);
    hm_audio_status_t (*session_cancel)(void *ctx, uint64_t session, char *err, size_t err_len);
    hm_audio_status_t (*session_close)(void *ctx, uint64_t session, char *err, size_t err_len);
    /* optional non-PFC 100GbE TCP/mTLS remote worker proxy; NULL on local-only plugins */
    const struct hm_audio_remote_vtable *remote;
} hm_audio_npu_vtable_v2_t;

#endif /* HM_AUDIO_ABI_VERSION_V2 */

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_AUDIO_XDNA2_ABI_H */
