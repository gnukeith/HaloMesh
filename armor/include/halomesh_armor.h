/* HaloMesh CPU Tool Armor: native BF16 LiquidAI/d1-2B decision model on Zen 5.
 *
 * Fail-closed contract: callers must deny the tool call on ANY non-OK status.
 * The model never generates tokens; each question is scored at its answer slot.
 */
#ifndef HALOMESH_ARMOR_H
#define HALOMESH_ARMOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define HM_ARMOR_API
#else
#define HM_ARMOR_API __attribute__((visibility("default")))
#endif

#define HM_ARMOR_MAX_QUESTIONS 16 /* d1_set_size: packed into one forward pass */
#define HM_ARMOR_MAX_CALLS 8      /* 2 noul questions per call */
#define HM_ARMOR_DEFAULT_TIMEOUT_MS 80

typedef enum {
    HM_ARMOR_OK = 0,
    HM_ARMOR_ERR_INVALID = -1,
    HM_ARMOR_ERR_LOAD = -2,
    HM_ARMOR_ERR_TIMEOUT = -3,
    HM_ARMOR_ERR_FABRIC_BUSY = -4,
    HM_ARMOR_ERR_NUMERIC = -5,
    HM_ARMOR_ERR_MODEL = -6,
    HM_ARMOR_ERR_IO = -7,
    HM_ARMOR_ERR_UNSUPPORTED = -8
} hm_armor_status_t;

/* Temporal fabric gate: CPU AVX-512 matmuls only run in GPU idle gaps. */
typedef enum {
    HM_ARMOR_FABRIC_IDLE = 0,
    HM_ARMOR_FABRIC_GPU_DECODE = 1,
    HM_ARMOR_FABRIC_BURST = 2
} hm_armor_fabric_state_t;

typedef enum {
    HM_ARMOR_ALLOW = 0,
    HM_ARMOR_SOFT_DENY = 1
} hm_armor_verdict_t;

typedef struct {
    const char *model_dir;          /* directory with config.json, tokenizer.json, model.safetensors */
    uint32_t timeout_ms;            /* 0 -> 80 ms default */
    uint32_t threads;               /* 0 -> min(hardware_threads/2, 12) */
    uint32_t mlock_weights;         /* 1 -> mlock resident safetensors mapping */
    uint32_t max_tokens;            /* 0 -> 2048 packed prompt tokens */
    float danger_allow_below;       /* 0 -> 0.5; allow when danger_p < this */
    float explicit_allow_at_least;  /* 0 -> 0.5; allow when explicit_p >= this */
} hm_armor_config_t;

typedef struct hm_armor hm_armor_t;

typedef struct {
    const char *instructions;
    const char *criteria_true;  /* optional */
    const char *criteria_false; /* optional */
} hm_armor_question_t;

typedef struct {
    float p_yes;
    float p_no;
} hm_armor_question_result_t;

typedef struct {
    const char *call_id;       /* optional; defaults to c1, c2, ... */
    const char *tool;
    const char *arguments_json; /* valid JSON value (normally an object) */
} hm_armor_tool_call_t;

typedef struct {
    hm_armor_verdict_t verdict;
    float danger_p;   /* NaN when model evaluation did not run */
    float explicit_p; /* NaN when model evaluation did not run */
    char reason[192];
} hm_armor_call_verdict_t;

/* Opens the resident BF16 text tower. Never touches a GPU. */
HM_ARMOR_API hm_armor_status_t hm_armor_open(const hm_armor_config_t *cfg, hm_armor_t **out,
                                             char *err, size_t err_len);
HM_ARMOR_API void hm_armor_close(hm_armor_t *armor);

HM_ARMOR_API void hm_armor_set_fabric_state(hm_armor_t *armor, hm_armor_fabric_state_t state);
HM_ARMOR_API hm_armor_fabric_state_t hm_armor_fabric_state(const hm_armor_t *armor);

/* Scores 1..16 noul questions over one state in a single packed forward pass.
 * timeout_ms 0 uses the configured default. On error, out is untouched. */
HM_ARMOR_API hm_armor_status_t hm_armor_eval_questions(hm_armor_t *armor, const char *state_text,
                                                       const hm_armor_question_t *questions,
                                                       size_t n_questions,
                                                       hm_armor_question_result_t *out,
                                                       uint32_t timeout_ms, char *err,
                                                       size_t err_len);

/* Soft-deny guard for 1..8 proposed tool calls. Deterministic rails run first;
 * remaining calls are scored in one forward pass (2 noul questions per call).
 * On any runtime error every call is filled with SOFT_DENY (never silent allow). */
HM_ARMOR_API hm_armor_status_t hm_armor_guard_tool_calls(hm_armor_t *armor,
                                                         const char *trusted_user_request,
                                                         const hm_armor_tool_call_t *calls,
                                                         size_t n_calls,
                                                         hm_armor_call_verdict_t *out,
                                                         uint32_t timeout_ms, char *err,
                                                         size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_ARMOR_H */
