/* HaloMesh CPU OCR Layout Engine: Native FP32 PP-DocLayoutV4 C ABI.
 *
 * Contracts:
 * - Direct read-only mmap of unmodified published FP32 safetensors weights
 *   (zero re-quantization, zero casting, zero silent fallback).
 * - Strict CPU execution only (never touches GPU or NPU).
 * - Implements hm_ocr_layout_vtable_t from halomesh_ocr.h (ABI version 1).
 * - Fail-closed on invalid inputs, unsupported config/dtypes, or errors.
 * - Per-owner isolation: owner_id must be non-zero; release_regions and
 *   purge_owner explicit_bzero-scrub all transient owner buffers.
 * - No C++ exceptions cross this C ABI boundary.
 */
#ifndef HALOMESH_OCR_LAYOUT_H
#define HALOMESH_OCR_LAYOUT_H

#include "halomesh_ocr.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HM_LAYOUT_ABI_VERSION HM_OCR_ABI_VERSION
#define HM_LAYOUT_NUM_CLASSES 25u
#define HM_LAYOUT_DEFAULT_MAX_IMAGE_PIXELS 67108864u /* 64M pixels cap */

/* Configuration flags (hm_layout_config_t.flags). */
#define HM_LAYOUT_FLAG_NONE 0u
#define HM_LAYOUT_FLAG_SKIP_WEIGHT_FINITE_CHECK (1u << 0) /* skip full F32 NaN/Inf scan at open */

typedef struct hm_layout_engine hm_layout_engine_t;

typedef struct {
    uint32_t abi_version;        /* must equal HM_LAYOUT_ABI_VERSION */
    uint32_t struct_size;        /* must equal sizeof(hm_layout_config_t) */
    const char *model_dir;       /* dir with config.json, preprocessor_config.json, model.safetensors */
    uint32_t threads;            /* 0 -> 1; max 256; CPU compute threads */
    float score_threshold;       /* <= 0 -> 0.3f (PaddleOCR-VL-1.8 default) */
    uint8_t enable_nms;          /* 1 -> quad NMS (iou_same=0.6, iou_diff=0.98) */
    uint8_t enable_merge_bboxes; /* 1 -> per-class containment merge */
    uint8_t enable_filter_overlap; /* 1 -> PaddleX filter_boxes overlap pruning */
    uint8_t enable_large_image_filter; /* 1 -> drop near-full-page image box when >1 boxes */
    uint8_t enable_deform_rectify; /* 0 -> off (PaddleOCR-VL-1.8 default); 1 -> rectify crops */
    uint8_t use_chart_recognition; /* 1 -> map chart class to HM_OCR_TASK_CHART */
    uint8_t use_seal_recognition;  /* 1 -> map seal class to HM_OCR_TASK_SEAL */
    uint8_t _reserved;
    float deform_conf_thresh;    /* <= 0 -> 0.9f */
    float deform_min_roll;       /* <= 0 -> 2.0f deg */
    float deform_min_shear;      /* <= 0 -> 2.0f deg */
    float deform_min_keystone;   /* <= 0 -> 2.0f deg */
    float unclip_ratio_w;        /* <= 0 -> 1.0f */
    float unclip_ratio_h;        /* <= 0 -> 1.0f */
    uint32_t max_image_pixels;   /* 0 -> HM_LAYOUT_DEFAULT_MAX_IMAGE_PIXELS */
    uint32_t flags;              /* bitmask of HM_LAYOUT_FLAG_* */
} hm_layout_config_t;

typedef struct {
    uint64_t file_size;
    uint64_t header_bytes;
    uint64_t payload_bytes;
    uint32_t total_tensors;      /* 931 for published PP-DocLayoutV4_safetensors */
    uint32_t f32_tensors;        /* 889 for published PP-DocLayoutV4_safetensors */
    uint32_t i64_tensors;        /* 42 for published PP-DocLayoutV4_safetensors */
    uint32_t active_f32_tensors; /* 858 active inference F32 tensors */
    uint32_t dead_f32_tensors;   /* 31 training-only aux F32 tensors */
    uint32_t input_height;       /* 800 */
    uint32_t input_width;        /* 800 */
    uint32_t num_classes;        /* 25 */
    uint32_t num_queries;        /* 300 */
    uint32_t num_coords;         /* 10 */
    uint32_t has_deform_head;    /* 1 if deform_pred enabled */
    uint32_t deform_kbins;       /* 41 */
    uint32_t s2r_steps;          /* 3 */
    float s2r_closure_weight;    /* learned scalar model.s2r_fusion.a */
} hm_layout_model_info_t;

typedef struct {
    float roll_deg;              /* rectifying roll in [-180, 180) */
    float quadrant_conf;         /* max quadrant softmax probability in [0, 1] */
    float shear_deg;             /* shear in degrees */
    float kx;                    /* horizontal perspective parameter */
    float ky;                    /* vertical perspective parameter */
    uint8_t valid;               /* 1 if deform head executed */
    uint8_t applied_homography;  /* 1 if full perspective rectification applied */
    uint8_t applied_rot90_k;     /* 0..3 quarter turns applied without homography */
    uint8_t _reserved;
} hm_layout_warp_params_t;

/* Populate cfg with canonical PP-DocLayoutV4 PaddleOCR-VL-1.8 defaults. */
HM_OCR_API void hm_layout_config_init(hm_layout_config_t *cfg);

/* Canonical label name for class_id in 0..24, or NULL if out of range. */
HM_OCR_API const char *hm_layout_class_name(uint32_t class_id);

/* Map PP-DocLayoutV4 class_id to hm_ocr_task_t matching PaddleOCR-VL-1.8. */
HM_OCR_API hm_ocr_task_t hm_layout_suggested_task(uint32_t class_id,
                                                  uint8_t use_chart,
                                                  uint8_t use_seal);

/* Read-only strict validation of config.json, preprocessor_config.json, and
 * unmodified F32/I64 model.safetensors without keeping the model resident. */
HM_OCR_API hm_ocr_status_t hm_layout_validate_model(const char *model_dir,
                                                    hm_layout_model_info_t *info,
                                                    char *err, size_t err_len);

/* Open the resident CPU FP32 PP-DocLayoutV4 engine, mapping weights read-only
 * in place with zero modification or re-quantization. */
HM_OCR_API hm_ocr_status_t hm_layout_open(const hm_layout_config_t *cfg,
                                          hm_layout_engine_t **out,
                                          char *err, size_t err_len);

/* Drain/verify idle, explicit_bzero-scrub scratch state, unmap weights, free.
 * Safe on NULL. */
HM_OCR_API void hm_layout_close(hm_layout_engine_t *engine);

/* Query validated model metadata from an open engine. */
HM_OCR_API hm_ocr_status_t hm_layout_model_info(const hm_layout_engine_t *engine,
                                                hm_layout_model_info_t *out);

/* Populate an hm_ocr_layout_vtable_t bound to `engine` for attachment to
 * hm_ocr_config_t.layout. `engine` must outlive the OCR engine using it. */
HM_OCR_API hm_ocr_status_t hm_layout_fill_vtable(hm_layout_engine_t *engine,
                                                 hm_ocr_layout_vtable_t *out_vtable);

/* Inspect page warp_params recorded for a live detect_page result token
 * (valid until release_regions is called on `token`). */
HM_OCR_API hm_ocr_status_t hm_layout_token_warp_params(const hm_layout_engine_t *engine,
                                                       const void *token,
                                                       hm_layout_warp_params_t *out);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_OCR_LAYOUT_H */
