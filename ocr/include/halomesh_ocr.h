/* HaloMesh CPU OCR plane: native BF16 PaddleOCR-VL-1.8 recognition engine
 * with pluggable native F32 PP-DocLayoutV4 layout provider interface.
 *
 * Contracts:
 * - Read-only access to sealed weights in place; all weight bytes and tensors
 *   are preserved unmodified with zero re-quantization or silent discarding.
 * - Strict CPU execution only (never touches GPU or NPU, no silent fallback).
 * - Fail-closed on any non-zero status (HM_OCR_OK == 0; all errors < 0).
 * - Per-owner isolation: every inference and purge call requires a non-zero
 *   owner_id; purge cancels, drains, and explicit_bzero-scrubs owner state.
 * - No C++ exceptions cross this C ABI boundary.
 */
#ifndef HALOMESH_OCR_H
#define HALOMESH_OCR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define HM_OCR_API
#else
#define HM_OCR_API __attribute__((visibility("default")))
#endif

#define HM_OCR_ABI_VERSION 1u

#define HM_OCR_DEFAULT_MIN_PIXELS 112896u
#define HM_OCR_DEFAULT_MAX_PIXELS 1003520u
#define HM_OCR_SPOTTING_MAX_PIXELS 1605632u
#define HM_OCR_DEFAULT_MAX_NEW_TOKENS 4096u
#define HM_OCR_DEFAULT_SPEC_DRAFT_K 4u
#define HM_OCR_MAX_SPEC_DRAFT_K 16u

typedef enum {
    HM_OCR_OK = 0,
    HM_OCR_ERR_INVALID = -1,
    HM_OCR_ERR_IO = -2,
    HM_OCR_ERR_WEIGHTS = -3,
    HM_OCR_ERR_MODEL = -4,
    HM_OCR_ERR_OOM = -5,
    HM_OCR_ERR_NUMERIC = -6,
    HM_OCR_ERR_TIMEOUT = -7,
    HM_OCR_ERR_CANCELLED = -8,
    HM_OCR_ERR_UNSUPPORTED = -9,
    HM_OCR_ERR_LAYOUT = -10,
    HM_OCR_ERR_BUSY = -11,
    HM_OCR_ERR_PURGE = -12
} hm_ocr_status_t;

typedef enum {
    HM_OCR_TASK_OCR = 0,
    HM_OCR_TASK_TABLE = 1,
    HM_OCR_TASK_FORMULA = 2,
    HM_OCR_TASK_CHART = 3,
    HM_OCR_TASK_SPOTTING = 4,
    HM_OCR_TASK_SEAL = 5
} hm_ocr_task_t;

typedef enum {
    HM_OCR_PIXFMT_RGB8 = 0,    /* raw 8-bit RGB, 3 bytes/pixel */
    HM_OCR_PIXFMT_ENCODED = 1  /* PNG / JPEG / WebP bytes */
} hm_ocr_pixel_format_t;

/* Engine configuration flags (hm_ocr_config_t.flags). */
#define HM_OCR_FLAG_NONE 0u
#define HM_OCR_FLAG_ENABLE_SPECULATIVE (1u << 0) /* lossless suffix/structural proposal + exact verify */
#define HM_OCR_FLAG_PACK_N32 (1u << 1)           /* build bit-exact N32_K2 views alongside mmap */
#define HM_OCR_FLAG_MLOCK_WEIGHTS (1u << 2)      /* mlock resident weight buffers */
#define HM_OCR_FLAG_BATCH_DECODE (1u << 3)       /* opt-in shared-weight multi-crop greedy decode */

/* Per-crop flags (hm_ocr_crop_input_t.flags). */
#define HM_OCR_CROP_FLAG_NONE 0u
#define HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML (1u << 0) /* convert OTSL table output to HTML */
#define HM_OCR_CROP_FLAG_DISABLE_SPEC (1u << 1)      /* force step-by-step greedy on this crop */

typedef struct hm_ocr_engine hm_ocr_engine_t;
typedef struct hm_ocr_result hm_ocr_result_t;

/* One detected layout region from an external F32 PP-DocLayoutV4 provider. */
typedef struct {
    uint32_t reading_order;      /* 0-based D2RO reading order index */
    uint32_t class_id;           /* 0..24 PP-DocLayoutV4 class ID */
    hm_ocr_task_t suggested_task;
    float score;                 /* F32 confidence in [0, 1] */
    float bbox_xyxy[4];          /* [x0, y0, x1, y1] in source page pixels */
    float quad_xy[8];            /* [x0,y0, x1,y1, x2,y2, x3,y3] quadrilateral */
    uint8_t is_rectified;        /* 1 if rectified_rgb holds a pre-warped RGB8 crop */
    uint8_t _reserved[3];
    const uint8_t *rectified_rgb; /* optional; owned by provider until release_regions */
    uint32_t rectified_width;
    uint32_t rectified_height;
    uint32_t rectified_stride;   /* bytes per row (0 -> rectified_width * 3) */
} hm_ocr_layout_region_t;

/* Pluggable F32 PP-DocLayoutV4 layout provider interface (ocr/layout/ separate). */
typedef struct {
    uint32_t abi_version;        /* must equal HM_OCR_ABI_VERSION */
    uint32_t struct_size;        /* must equal sizeof(hm_ocr_layout_vtable_t) */
    void *ctx;                   /* opaque layout context owned by caller */
    /* Detect reading-ordered regions on an RGB8 page image. Must fail closed
     * on non-F32 weights or invalid dimensions. */
    hm_ocr_status_t (*detect_page)(void *ctx, uint64_t owner_id,
                                   const uint8_t *rgb, uint32_t width, uint32_t height,
                                   uint32_t stride_bytes, uint32_t timeout_ms,
                                   const hm_ocr_layout_region_t **out_regions,
                                   size_t *out_count, void **out_token,
                                   char *err, size_t err_len);
    /* Release and scrub memory associated with one detect_page call. */
    void (*release_regions)(void *ctx, void *token);
    /* Optional: cancel/drain/scrub any per-owner layout state during purge. */
    hm_ocr_status_t (*purge_owner)(void *ctx, uint64_t owner_id,
                                   char *err, size_t err_len);
} hm_ocr_layout_vtable_t;

typedef struct {
    uint32_t abi_version;        /* must equal HM_OCR_ABI_VERSION */
    uint32_t struct_size;        /* must equal sizeof(hm_ocr_config_t) */
    const char *recognition_model_dir; /* dir with config.json, preprocessor_config.json,
                                          tokenizer.json, model.safetensors */
    uint32_t dp_workers;         /* 0 -> 1; parallel CPU DP crop workers */
    uint32_t threads_per_worker; /* 0 -> 1; max 256; keep dp_workers * threads_per_worker <= physical cores (cap on GPU-active nodes) */
    uint32_t max_in_flight_crops;/* 0 -> dp_workers * 4 */
    uint32_t min_pixels;         /* 0 -> preprocessor_config.json (112896) */
    uint32_t max_pixels;         /* 0 -> preprocessor_config.json (1003520) */
    uint32_t max_new_tokens;     /* 0 -> 4096 */
    uint32_t default_timeout_ms; /* 0 -> 60000 ms */
    uint32_t flags;              /* bitmask of HM_OCR_FLAG_* */
    uint32_t speculative_draft_k;/* 0 -> 4; valid 1..HM_OCR_MAX_SPEC_DRAFT_K */
    float dram_cap_gbps;         /* 0.0f -> unlimited; >0 enables DRAM pacing */
    const hm_ocr_layout_vtable_t *layout; /* optional; NULL if layout not attached */
} hm_ocr_config_t;

typedef struct {
    uint64_t file_size;
    uint64_t header_bytes;
    uint64_t payload_bytes;
    uint32_t total_tensors;      /* 620 for PaddleOCR-VL-1.8 */
    uint32_t bf16_tensors;       /* 620 for PaddleOCR-VL-1.8 */
    uint32_t preserved_tensors;  /* must equal total_tensors (zero discarded) */
    uint32_t vision_layers;      /* 27 */
    uint32_t vision_hidden;      /* 1152 */
    uint32_t llm_layers;         /* 18 */
    uint32_t llm_hidden;         /* 1024 */
    uint32_t vocab_size;         /* 103424 */
    uint32_t min_pixels;         /* 112896 */
    uint32_t max_pixels;         /* 1003520 */
} hm_ocr_model_info_t;

typedef struct {
    uint64_t file_size;
    uint64_t header_bytes;
    uint64_t payload_bytes;
    uint32_t total_tensors;      /* 931 for published PP-DocLayoutV4 */
    uint32_t f32_tensors;        /* 889 for published PP-DocLayoutV4 */
    uint32_t i64_tensors;        /* 42 for published PP-DocLayoutV4 */
    uint32_t active_f32_tensors; /* 858 active inference F32 tensors */
    uint32_t dead_f32_tensors;   /* 31 training-only aux F32 tensors */
    uint32_t input_height;       /* 800 */
    uint32_t input_width;        /* 800 */
    uint32_t num_classes;        /* 25 */
    uint32_t num_queries;        /* 300 */
    uint32_t num_coords;         /* 10 */
} hm_ocr_layout_model_info_t;

/* Complete native readiness proof. hm_ocr_readiness returns HM_OCR_OK only
 * when both the published BF16 recognition model and the published F32
 * PP-DocLayoutV4 layout model are loaded, validated, and attached. */
typedef struct {
    uint32_t abi_version;       /* must equal HM_OCR_ABI_VERSION */
    uint32_t struct_size;       /* must equal sizeof(hm_ocr_readiness_t) */
    uint32_t recognition_ready; /* 1 when recognition model is published/loaded */
    uint32_t layout_attached;   /* 1 when a layout provider is attached */
    uint32_t layout_ready;      /* 1 when published layout model is loaded */
    uint32_t _reserved;
    hm_ocr_model_info_t recognition;
    hm_ocr_layout_model_info_t layout;
} hm_ocr_readiness_t;

typedef struct {
    uint32_t struct_size;        /* must equal sizeof(hm_ocr_crop_input_t) */
    hm_ocr_task_t task;
    hm_ocr_pixel_format_t format;
    const uint8_t *data;         /* RGB8 pixels or encoded PNG/JPEG/WebP bytes */
    size_t data_len;
    uint32_t width;              /* required for RGB8; 0 for ENCODED */
    uint32_t height;             /* required for RGB8; 0 for ENCODED */
    uint32_t stride_bytes;       /* 0 -> width * 3 for RGB8 */
    uint32_t max_new_tokens;     /* 0 -> engine default */
    uint32_t max_pixels_override;/* 0 -> engine default */
    uint32_t flags;              /* bitmask of HM_OCR_CROP_FLAG_* */
} hm_ocr_crop_input_t;

typedef struct {
    hm_ocr_status_t status;
    uint32_t resized_width;
    uint32_t resized_height;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t visual_tokens;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint32_t spec_proposed;
    uint32_t spec_accepted;
    uint32_t spec_verify_steps;
    uint8_t hit_eos;
    uint8_t hit_max_tokens;
    uint8_t hit_repetition_guard;
    uint8_t _reserved;
    double vision_ms;
    double prefill_ms;
    double decode_ms;
} hm_ocr_crop_stats_t;

/* ABI version and constant diagnostic name for any hm_ocr_status_t value. */
HM_OCR_API uint32_t hm_ocr_abi_version(void);
HM_OCR_API const char *hm_ocr_status_string(hm_ocr_status_t status);

/* Read-only strict validation of config.json, preprocessor_config.json,
 * tokenizer.json presence, and all 620 BF16 tensors in model.safetensors. */
HM_OCR_API hm_ocr_status_t hm_ocr_validate_model(const char *recognition_model_dir,
                                                 hm_ocr_model_info_t *info,
                                                 char *err, size_t err_len);

/* Opens the resident CPU OCR engine, mapping sealed weights read-only in place
 * with zero copies/modifications and starting the DP crop worker pool. */
HM_OCR_API hm_ocr_status_t hm_ocr_open(const hm_ocr_config_t *cfg,
                                       hm_ocr_engine_t **out,
                                       char *err, size_t err_len);

/* Opens both CPU models or returns an error with *out == NULL. cfg->layout
 * must be NULL. The engine owns the native F32 provider until hm_ocr_close.
 * Layout uses default detection settings and cfg->threads_per_worker. */
HM_OCR_API hm_ocr_status_t hm_ocr_open_native(const hm_ocr_config_t *cfg,
                                              const char *layout_model_dir,
                                              hm_ocr_engine_t **out,
                                              char *err, size_t err_len);

/* Joins workers, explicit_bzero-scrubs resident scratch/owner state, unmaps
 * read-only weights, and frees the engine handle. Safe on NULL. */
HM_OCR_API void hm_ocr_close(hm_ocr_engine_t *engine);

/* Query validated model metadata from an open engine. */
HM_OCR_API hm_ocr_status_t hm_ocr_model_info(const hm_ocr_engine_t *engine,
                                             hm_ocr_model_info_t *out);

/* Query complete native readiness proof for an open engine. Fails closed
 * unless recognition and native layout models are both loaded and validated. */
HM_OCR_API hm_ocr_status_t hm_ocr_readiness(const hm_ocr_engine_t *engine,
                                            hm_ocr_readiness_t *out,
                                            char *err, size_t err_len);

/* Live pacing hook for GPU-active vs GPU-idle coexistence.
 * dram_cap_gbps == 0 disables pacing; negative or non-finite values fail with HM_OCR_ERR_INVALID.
 * active_dp_workers == 0 restores configured dp_workers. */
HM_OCR_API hm_ocr_status_t hm_ocr_set_pacing(hm_ocr_engine_t *engine,
                                             float dram_cap_gbps,
                                             uint32_t active_dp_workers);

/* Recognize 1..n_crops in parallel across configured DP workers.
 * owner_id MUST be non-zero. Results preserve exact input crop ordering.
 * Caller owns *out_result and MUST release it via hm_ocr_result_free(). */
HM_OCR_API hm_ocr_status_t hm_ocr_recognize_crops(hm_ocr_engine_t *engine,
                                                  uint64_t owner_id,
                                                  const hm_ocr_crop_input_t *crops,
                                                  size_t n_crops,
                                                  uint32_t timeout_ms,
                                                  hm_ocr_result_t **out_result,
                                                  char *err, size_t err_len);

/* Full page parse using the attached F32 PP-DocLayoutV4 provider + DP crop
 * recognition. Returns HM_OCR_ERR_UNSUPPORTED if no layout provider is attached. */
HM_OCR_API hm_ocr_status_t hm_ocr_parse_page(hm_ocr_engine_t *engine,
                                             uint64_t owner_id,
                                             const hm_ocr_crop_input_t *page_image,
                                             uint32_t timeout_ms,
                                             hm_ocr_result_t **out_result,
                                             char *err, size_t err_len);

/* Per-owner isolation barrier: cancels and drains in-flight jobs for owner_id,
 * calls layout->purge_owner if set,
 * explicit_bzero-scrubs all owner-associated buffers/caches, and removes owner state.
 * Fails closed on owner_id == 0 or incomplete purge. */
HM_OCR_API hm_ocr_status_t hm_ocr_purge_owner(hm_ocr_engine_t *engine,
                                              uint64_t owner_id,
                                              char *err, size_t err_len);

/* Opaque result inspection helpers. Returned pointers stay valid until
 * hm_ocr_result_free(res). */
HM_OCR_API size_t hm_ocr_result_count(const hm_ocr_result_t *res);

HM_OCR_API hm_ocr_status_t hm_ocr_result_text(const hm_ocr_result_t *res,
                                              size_t index,
                                              const char **out_utf8,
                                              size_t *out_len);

HM_OCR_API hm_ocr_status_t hm_ocr_result_tokens(const hm_ocr_result_t *res,
                                                size_t index,
                                                const int32_t **out_ids,
                                                size_t *out_count);

HM_OCR_API hm_ocr_status_t hm_ocr_result_stats(const hm_ocr_result_t *res,
                                               size_t index,
                                               hm_ocr_crop_stats_t *out_stats);

/* Copies detected layout metadata for region `index` (from hm_ocr_parse_page;
 * returns HM_OCR_ERR_INVALID for recognize_crops results or out-of-range index).
 * Pointer fields inside out_region (rectified_rgb) are cleared to NULL. */
HM_OCR_API hm_ocr_status_t hm_ocr_result_region(const hm_ocr_result_t *res,
                                                size_t index,
                                                hm_ocr_layout_region_t *out_region);

/* Scrubs all text, token, and metadata buffers via explicit_bzero and frees res.
 * Safe on NULL. */
HM_OCR_API void hm_ocr_result_free(hm_ocr_result_t *res);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_OCR_H */
