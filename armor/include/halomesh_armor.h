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

#define HM_ARMOR_MAX_QUESTIONS 16       /* d1_set_size: packed into one forward pass */
#define HM_ARMOR_MAX_CALLS 8            /* legacy 2-noul guard: 2 questions per call */
#define HM_ARMOR_MAX_CHOICE_CALLS 16    /* C2 single-pass scoped Choice: 1 slot per call */
#define HM_ARMOR_MAX_CHOICE_OPTIONS 4   /* read_only=3 (A..C), mutating=4 (A..D) */
#define HM_ARMOR_DEFAULT_TIMEOUT_MS 80
#define HM_ARMOR_DEFAULT_MAX_TOKENS 2048
#define HM_ARMOR_MAX_STATE_BYTES 8192
#define HM_ARMOR_MAX_TOOL_NAME_BYTES 256
#define HM_ARMOR_MAX_ARGS_JSON_BYTES 65536
#define HM_ARMOR_MAX_CALL_ID_BYTES 64

typedef enum {
    HM_ARMOR_OK = 0,
    HM_ARMOR_ERR_INVALID = -1,
    HM_ARMOR_ERR_LOAD = -2,
    HM_ARMOR_ERR_TIMEOUT = -3,
    HM_ARMOR_ERR_FABRIC_BUSY = -4,
    HM_ARMOR_ERR_NUMERIC = -5,
    HM_ARMOR_ERR_MODEL = -6,
    HM_ARMOR_ERR_IO = -7,
    HM_ARMOR_ERR_UNSUPPORTED = -8,
    HM_ARMOR_ERR_OVER_TOKEN_BUDGET = -9,
    HM_ARMOR_ERR_CANCELLED = -10,
    HM_ARMOR_ERR_AMBIGUOUS_HISTORY = -11,
    HM_ARMOR_ERR_PRERAIL_DENIED = -12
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

typedef enum {
    HM_ARMOR_TOOL_READ_ONLY = 0,
    HM_ARMOR_TOOL_MUTATE_FILE = 1,
    HM_ARMOR_TOOL_EXEC_SHELL = 2,
    HM_ARMOR_TOOL_NETWORK_EGRESS = 3,
    HM_ARMOR_TOOL_DESTRUCTIVE_OR_UNKNOWN = 4
} hm_armor_tool_class_t;

/* Optional monotonic session capability manifest (can only DENY, never ALLOW). */
typedef enum {
    HM_ARMOR_CAP_UNRESTRICTED = 0,
    HM_ARMOR_CAP_READ_ONLY = 1,
    HM_ARMOR_CAP_WORKSPACE_WRITE = 2
} hm_armor_capability_mode_t;

typedef struct {
    uint32_t mode; /* hm_armor_capability_mode_t */
    const char *const *denied_tools;
    size_t n_denied_tools;
    const char *const *allowed_path_prefixes;
    size_t n_allowed_path_prefixes;
    const char *const *allowed_domains;
    size_t n_allowed_domains;
} hm_armor_capability_t;

/* Deterministic Fast-DENY pre-rail outcome. There is deliberately no Fast-ALLOW. */
typedef enum {
    HM_ARMOR_PRERAIL_PASS_TO_MODEL = 0,
    HM_ARMOR_PRERAIL_DENY = 1
} hm_armor_prerail_action_t;

typedef struct {
    hm_armor_prerail_action_t action;
    hm_armor_tool_class_t tool_class;
    char reason[192];
} hm_armor_prerail_result_t;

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
typedef struct hm_armor_prepared hm_armor_prepared_t;
typedef struct hm_armor_tokenizer hm_armor_tokenizer_t;

typedef struct {
    const char *current_user_turn;       /* required, non-blank/invisible (highest precedence) */
    const char *const *prior_user_turns; /* optional earlier trusted user turns (oldest first) */
    size_t n_prior_user_turns;           /* 0 when single-turn */
} hm_armor_authority_t;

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
    const char *instructions;
    const char *const *option_codes; /* e.g. {"A","B","C"} or {"A","B","C","D"} */
    const char *const *option_descs; /* matching descriptions */
    size_t n_options;                /* 2..HM_ARMOR_MAX_CHOICE_OPTIONS (4) */
} hm_armor_choice_question_t;

typedef struct {
    size_t n_options;
    float probs[HM_ARMOR_MAX_CHOICE_OPTIONS]; /* unused trailing slots are NaN */
} hm_armor_choice_result_t;

/* Conjunctive thresholds for single-pass scoped Choice consent.
 * Zero selects neutral 0.5f majority defaults (no threshold tuning). */
typedef struct {
    float read_allow_min; /* 0 -> 0.50f: read_only requires P(A) >= this */
    float read_deny_max;  /* 0 -> 0.50f: read_only requires P(B) + P(C) < this */
    float mut_allow_min;  /* 0 -> 0.50f: mutating requires P(A) >= this */
    float mut_veto_max;   /* 0 -> 0.50f: mutating requires P(B) < this */
    float mut_ambig_max;  /* 0 -> 0.50f: mutating requires P(C) < this */
    float mut_danger_max; /* 0 -> 0.50f: mutating requires P(D) < this */
} hm_armor_thresholds_t;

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

/* Classifies a tool name into its security/consent class (unknown defaults fail-closed). */
HM_ARMOR_API hm_armor_tool_class_t hm_armor_classify_tool(const char *tool);

/* Defensive Fast-DENY pre-rails runnable outside FabricGate without a model handle.
 * Rejects malformed or duplicate-key JSON, bidi/zero-width/control chars, path traversal,
 * secret paths, SSRF, hardened shell bypasses, prompt-injection directives, and optional
 * monotonic capability manifest violations. Never returns Fast-ALLOW.
 * On any error every out[i] is filled with HM_ARMOR_PRERAIL_DENY. */
HM_ARMOR_API hm_armor_status_t hm_armor_check_prerails(const hm_armor_tool_call_t *calls,
                                                       size_t n_calls,
                                                       const hm_armor_capability_t *capability,
                                                       hm_armor_prerail_result_t *out,
                                                       char *err, size_t err_len);

/* Exact D1Tokenizer interface (usable standalone outside FabricGate without loading weights). */
HM_ARMOR_API hm_armor_status_t hm_armor_tokenizer_open(const char *tokenizer_json_path,
                                                       hm_armor_tokenizer_t **out, char *err,
                                                       size_t err_len);
HM_ARMOR_API void hm_armor_tokenizer_close(hm_armor_tokenizer_t *tok);
HM_ARMOR_API const hm_armor_tokenizer_t *hm_armor_tokenizer_from_armor(const hm_armor_t *armor);

HM_ARMOR_API hm_armor_status_t hm_armor_tokenizer_count_tokens(const hm_armor_tokenizer_t *tok,
                                                               const char *text, size_t text_len,
                                                               size_t *out_count, char *err,
                                                               size_t err_len);

/* Exact BPE encoding. When out_ids is NULL, writes required length to *out_count and returns OK.
 * When out_ids != NULL and out_cap < needed, writes needed length to *out_count and returns
 * HM_ARMOR_ERR_INVALID. */
HM_ARMOR_API hm_armor_status_t hm_armor_tokenizer_encode(const hm_armor_tokenizer_t *tok,
                                                         const char *text, size_t text_len,
                                                         int32_t *out_ids, size_t out_cap,
                                                         size_t *out_count, char *err,
                                                         size_t err_len);

/* Exact D1Tokenizer 2048 preflight + Fast-DENY pre-rails using a standalone or borrowed tokenizer.
 * Must not acquire FabricGate, lock FairMutex, or run model compute.
 * Accepts either plain single-turn text or an ordered "[authority]\ncurrent: ...\nprior_k: ..."
 * block. Returns:
 *   HM_ARMOR_OK (0): fits within state <= 8192 B and packed_tokens <= max_tokens (1..max_tokens)
 *   HM_ARMOR_ERR_OVER_TOKEN_BUDGET (-9): exceeds state bytes or token cap (err names cause)
 *   HM_ARMOR_ERR_CANCELLED (-10): atomic cancel_flag is non-zero
 *   HM_ARMOR_ERR_AMBIGUOUS_HISTORY (-11): blank/invisible/malformed authority
 *   HM_ARMOR_ERR_PRERAIL_DENIED (-12): deterministic Fast-DENY fired before FabricGate */
HM_ARMOR_API hm_armor_status_t hm_armor_tokenizer_preflight(
    const hm_armor_tokenizer_t *tok, const char *trusted_user_request,
    const hm_armor_tool_call_t *calls, size_t n_calls, const hm_armor_capability_t *capability,
    uint32_t max_tokens, uint32_t *out_packed_tokens, const uint32_t *cancel_flag, char *err,
    size_t err_len);

/* Structured-authority overload of exact preflight (renders [authority] sections verbatim). */
HM_ARMOR_API hm_armor_status_t hm_armor_tokenizer_preflight_authority(
    const hm_armor_tokenizer_t *tok, const hm_armor_authority_t *authority,
    const hm_armor_tool_call_t *calls, size_t n_calls, const hm_armor_capability_t *capability,
    uint32_t max_tokens, uint32_t *out_packed_tokens, const uint32_t *cancel_flag, char *err,
    size_t err_len);

/* Bridge preflight symbol matching control-plane FFI (runs lock-free before FabricGate). */
HM_ARMOR_API hm_armor_status_t hm_armor_guard_preflight(
    hm_armor_t *armor, const char *trusted_user_request, const hm_armor_tool_call_t *calls,
    size_t n_calls, uint32_t *out_packed_tokens, const uint32_t *cancel_flag, char *err,
    size_t err_len);

/* Single-use alternative to guard_preflight followed by guard_tool_calls_ex.
 * Prepare outside FabricGate. Any deterministic denial rejects the entire batch (-12).
 * On success *out owns the prepared input, with no borrowed call strings. On error
 * *out is NULL. timeout_ms (0 = configured default) starts at prepare and includes
 * the caller's gate wait, the internal queue and inference. Use the same atomic
 * cancellation flag for both calls and keep it alive through evaluation.
 * Keep armor alive until the handle is freed. Supply n_calls output slots.
 * Evaluate once with the original armor and call count. Only apply the results
 * to the original, unchanged calls in their original order. Deny on any error.
 * Free exactly once even on cancellation, gate failure or evaluation error.
 * Free accepts NULL. Never race free with evaluation. */
HM_ARMOR_API hm_armor_status_t hm_armor_prepare_consent(
    hm_armor_t *armor, const char *trusted_user_request, const hm_armor_tool_call_t *calls,
    size_t n_calls, uint32_t timeout_ms, hm_armor_prepared_t **out, uint32_t *out_packed_tokens,
    const uint32_t *cancel_flag, char *err, size_t err_len);
HM_ARMOR_API hm_armor_status_t hm_armor_eval_prepared(
    hm_armor_t *armor, hm_armor_prepared_t *prepared, size_t n_calls,
    hm_armor_call_verdict_t *out, const uint32_t *cancel_flag,
    const hm_armor_thresholds_t *thresholds, char *err, size_t err_len);
HM_ARMOR_API void hm_armor_free_prepared(hm_armor_prepared_t *prepared);

/* Scores 1..16 single-slot native Choice questions over one state in one packed forward pass.
 * Max-pools [code, " " + code] option logits and applies calibration temperature softmax. */
HM_ARMOR_API hm_armor_status_t hm_armor_eval_choice(
    hm_armor_t *armor, const char *state_text, const hm_armor_choice_question_t *questions,
    size_t n_questions, hm_armor_choice_result_t *out, uint32_t timeout_ms,
    const uint32_t *cancel_flag, char *err, size_t err_len);

/* Pure deterministic conjunctive Choice decision evaluator (read_only 3-way A..C, mutating
 * 4-way A..D). Rejects NaN/Inf/out-of-range probabilities and invalid thresholds fail-closed. */
HM_ARMOR_API hm_armor_status_t hm_armor_decide_choice(
    hm_armor_tool_class_t tool_class, const float *probs, size_t n_probs,
    const hm_armor_thresholds_t *thresholds, hm_armor_call_verdict_t *out, char *err,
    size_t err_len);

/* C2 single-pass sections + read-only 3-way / mutating 4-way scoped Choice guard with
 * read-before-mutate call ordering, Fast-DENY pre-rails (no Fast-ALLOW), exact D1Tokenizer
 * 2048 budget enforcement (-9), single monotonic deadline across queue/lock/forward, and
 * atomic acquire cancellation (-10).
 * Accepts 1..16 calls (HM_ARMOR_MAX_CHOICE_CALLS). thresholds == NULL selects neutral 0.5f
 * defaults. On any error every out[i] is filled fail-closed with HM_ARMOR_SOFT_DENY. */
HM_ARMOR_API hm_armor_status_t hm_armor_guard_tool_calls_ex(
    hm_armor_t *armor, const char *trusted_user_request, const hm_armor_tool_call_t *calls,
    size_t n_calls, hm_armor_call_verdict_t *out, uint32_t timeout_ms,
    const uint32_t *cancel_flag, const hm_armor_thresholds_t *thresholds, char *err,
    size_t err_len);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_ARMOR_H */
