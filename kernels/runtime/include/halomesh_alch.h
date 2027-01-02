#ifndef HALOMESH_ALCH_H
#define HALOMESH_ALCH_H

/* Thin C ABI for ALCH mixed-batch scheduling, parity-safe overlap planning,
 * ITL conservation preconditions, ProjectionSlice shape auditing, PrefillState
 * suspension-arena isolation, and tight exact YOCO cone helpers (Track A3).
 *
 * Hard safety invariants:
 *   - ALCH fused mixed batching is DISABLED by default and MUST NOT activate
 *     until ALL preconditions pass:
 *       1. explicit_enable == 1
 *       2. actual measured decode step T_dec > 0 and T_dec <= max_decode_step_ms
 *          (default 55 ms; strict ITL conservation law rho = T_dec / 72 ms < 1)
 *       3. canonical_parity_proven == 1 (because c=1024 and M=1024+b launch
 *          shapes diverge from the 50427182 canonical M=4096 parity reference)
 *       4. suspension arena reserved >= 48 MiB (40 MiB h_bf16 + 8 MiB cand_ids)
 *       5. every cluster rank retains strictly > 3 GiB real available RAM
 *   - Parity-safe overlap planning (separate canonical C=2048..4096 launches)
 *     is provided alongside ALCH so host code can stay bit-exact before ALCH
 *     parity and decode-speed preconditions are satisfied.
 *   - No C++ exceptions cross this boundary; no device or weight access.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HM_ALCH_WORLD_SIZE 3u
#define HM_ALCH_LAYERS 40u
#define HM_ALCH_WINDOW 128u
#define HM_ALCH_EXPERTS 384u
#define HM_ALCH_TOPK 6u
#define HM_ALCH_CANONICAL_SLICE_ROWS 4096u
#define HM_ALCH_TEXT_CHUNK_ROWS 1024u
#define HM_ALCH_VISION_MAX_CHUNK_ROWS 512u
#define HM_ALCH_MIN_SARATHI_SAFE_CHUNK 512u
#define HM_ALCH_OVERLAP_MIN_CHUNK 2048u
#define HM_ALCH_OVERLAP_MAX_CHUNK 4096u
#define HM_ALCH_MIN_SUSPENSION_ARENA_BYTES (48ULL * 1024ULL * 1024ULL) /* 48 MiB */
#define HM_ALCH_HARD_HEADROOM_FLOOR_BYTES (3ULL * 1024ULL * 1024ULL * 1024ULL) /* 3 GiB */
#define HM_ALCH_DEFAULT_TARGET_ITL_MS 75.0
#define HM_ALCH_DEFAULT_ITL_CAP_MS 72.0
#define HM_ALCH_DEFAULT_MAX_DECODE_MS 55.0
#define HM_ALCH_TIGHT_YOCO_4K_ROW_LAYERS 21736u
#define HM_ALCH_CURRENT_YOCO_4K_ROW_LAYERS 24320u

typedef enum hm_alch_status {
    HM_ALCH_OK = 0,
    HM_ALCH_E_INVALID = 1,
    HM_ALCH_E_BLOCKED = 2,
    HM_ALCH_E_BAD_TRANSITION = 3
} hm_alch_status_t;

typedef enum hm_alch_mode {
    HM_ALCH_MODE_DISABLED = 0,
    HM_ALCH_MODE_PARITY_SAFE_OVERLAP = 1,
    HM_ALCH_MODE_LAYERED_FUSION = 2
} hm_alch_mode_t;

enum hm_alch_block_bits {
    HM_ALCH_BLOCK_NONE = 0u,
    HM_ALCH_BLOCK_DISABLED = 1u << 0,
    HM_ALCH_BLOCK_NO_DECODE_MEASUREMENT = 1u << 1,
    HM_ALCH_BLOCK_DECODE_CONSERVATION_VIOLATED = 1u << 2, /* rho = T_dec / cap >= 1 */
    HM_ALCH_BLOCK_DECODE_TOO_SLOW = 1u << 3,              /* T_dec > max_decode_step_ms */
    HM_ALCH_BLOCK_PARITY_UNPROVEN = 1u << 4,
    HM_ALCH_BLOCK_ARENA_UNRESERVED = 1u << 5,
    HM_ALCH_BLOCK_NO_MEM_PROBE = 1u << 6,
    HM_ALCH_BLOCK_MEM_HEADROOM_FLOOR = 1u << 7,
    HM_ALCH_BLOCK_UNSAFE_SHAPE = 1u << 8
};

typedef enum hm_alch_prefill_state {
    HM_ALCH_PREFILL_IDLE = 0,
    HM_ALCH_PREFILL_NEW = 1,
    HM_ALCH_PREFILL_YOCO = 2,
    HM_ALCH_PREFILL_BUDGETED = 3,
    HM_ALCH_PREFILL_SUSPENDED = 4,
    HM_ALCH_PREFILL_DONE = 5,
    HM_ALCH_PREFILL_ABORTED = 6
} hm_alch_prefill_state_t;

typedef struct hm_alch_gate_input {
    int explicit_enable;              /* default 0: must be 1 to enable ALCH */
    int canonical_parity_proven;      /* default 0: must be 1 after canonical shape parity proof */
    int has_real_decode_measurement;  /* default 0: must be 1 with measured T_dec */
    int has_real_memory_probe;        /* default 0: must be 1 with measured MemAvailable[3] */
    double measured_decode_step_ms;   /* actual live decode step time T_dec(b) */
    double max_decode_step_ms;        /* 0 => 55.0 ms (must be < target_itl_cap_ms) */
    double target_itl_cap_ms;         /* 0 => 72.0 ms (for <75 ms p99 target) */
    uint64_t suspension_arena_bytes;  /* must be >= 48 MiB */
    uint64_t real_avail_bytes[HM_ALCH_WORLD_SIZE];
    uint64_t concurrent_workload_bytes[HM_ALCH_WORLD_SIZE];
} hm_alch_gate_input_t;

typedef struct hm_alch_gate_verdict {
    int enabled; /* 1 only when block_mask == 0 */
    uint32_t block_mask;
    double rho;             /* T_dec / target_itl_cap_ms */
    double headroom_ms;     /* max(0, target_itl_cap_ms - T_dec) */
    double max_decode_ms;
    double target_itl_cap_ms;
    int64_t post_avail_bytes[HM_ALCH_WORLD_SIZE];
    int headroom_ok[HM_ALCH_WORLD_SIZE];
} hm_alch_gate_verdict_t;

typedef struct hm_alch_shape_audit {
    uint32_t original_slice;
    uint32_t prefill_rows;
    uint32_t decode_rows;
    uint32_t canonical_launch;
    uint32_t prefill_only_launch;
    uint32_t fused_launch;
    int matches_canonical_prefill;
    int matches_canonical_fused;
    int requires_parity_proof;
} hm_alch_shape_audit_t;

typedef struct hm_alch_overlap_input {
    double measured_decode_step_ms;
    double target_itl_cap_ms;      /* 0 => 72.0 ms */
    uint32_t pending_prefill_tokens;
    uint32_t active_decoders;
    uint32_t requested_chunk_rows; /* 0 => auto 2048 or 4096 */
    int has_vision_rows;
} hm_alch_overlap_input_t;

typedef struct hm_alch_overlap_plan {
    hm_alch_mode_t mode;
    uint32_t chunk_rows;        /* canonical 2048 or 4096 for text, <=512 for vision */
    uint32_t yield_layer_width; /* w in 1..4 (or 1..8 at 64K) */
    int separate_launch_shapes; /* always 1 for parity-safe overlap */
    int can_meet_75ms_itl;      /* 0 when T_dec >= target_itl_cap_ms (ITL conservation wall) */
    double expected_p99_floor_ms;
    double expected_moe_experts;
} hm_alch_overlap_plan_t;

typedef struct hm_alch_fused_step_input {
    hm_alch_gate_input_t gate;
    uint32_t pending_prefill_tokens;
    uint32_t active_decoders;
    uint32_t current_layer;         /* 0..39 */
    uint32_t requested_chunk_rows;  /* 0 => 1024 (text) or 512 (vision) */
    int has_vision_rows;
    double marginal_layer_ms;       /* 0 => default 9.92 ms (c=1024 @ 36 TF) */
    double engram_layer_extra_ms;   /* 0 => default 8.0 ms on layers 1,14 */
    double idx20_extra_ms;          /* 0 => default 12.0 ms on layer 20 at >=16K ctx */
    uint32_t prompt_total_tokens;
} hm_alch_fused_step_input_t;

typedef struct hm_alch_fused_step_plan {
    hm_alch_mode_t mode; /* HM_ALCH_MODE_DISABLED unless gate passes */
    hm_alch_gate_verdict_t verdict;
    uint32_t chunk_rows;
    uint32_t layers_this_step; /* g in 1..3 (clamped to remaining layers & ITL headroom) */
    double projected_step_ms;
    hm_alch_shape_audit_t shape_audit_bf16;
    hm_alch_shape_audit_t shape_audit_fp8;
} hm_alch_fused_step_plan_t;

typedef struct hm_alch_prefill_fsm {
    hm_alch_prefill_state_t state;
    uint32_t seq_id;
    uint32_t current_layer;
    uint32_t chunk_rows;
    uint32_t arena_generation;
    int arena_reserved;
    int yoco_active;
} hm_alch_prefill_fsm_t;

/* Evaluate strict ALCH activation preconditions. Fails closed by default. */
hm_alch_status_t hm_alch_check_preconditions(
    const hm_alch_gate_input_t *input,
    hm_alch_gate_verdict_t *out_verdict);

/* Exact ProjectionSlice::launch(live, original, fp8) mirror (runtime_internal.hpp:1358). */
uint32_t hm_alch_projection_launch(uint32_t live, uint32_t original, int fp8);

/* Audit whether sub-4096 prefill or fused mixed rows diverge from canonical launch shapes. */
hm_alch_status_t hm_alch_audit_mixed_shape(
    uint32_t prefill_rows,
    uint32_t decode_rows,
    uint32_t original_slice,
    int fp8,
    hm_alch_shape_audit_t *out_audit);

/* Exact MoE active-expert expectation: 384 * (1 - (383/384)^(6 * rows)). */
double hm_alch_moe_expected_experts(uint32_t total_rows);

/* Modeled extra 4K MoE weight read (GB) for chunk size c with active_decoders (A3 section 3.6). */
double hm_alch_sarathi_extra_4k_gb(uint32_t chunk_rows, uint32_t active_decoders);

/* Plan parity-safe overlap step (separate canonical launch shapes, no row fusion). */
hm_alch_status_t hm_alch_plan_overlap_step(
    const hm_alch_overlap_input_t *input,
    hm_alch_overlap_plan_t *out_plan);

/* Plan ALCH layered-fusion step (strictly disabled until preconditions pass). */
hm_alch_status_t hm_alch_plan_fused_step(
    const hm_alch_fused_step_input_t *input,
    hm_alch_fused_step_plan_t *out_plan);

/* PrefillState FSM lifecycle and suspension-arena isolation checks. */
void hm_alch_fsm_init(hm_alch_prefill_fsm_t *fsm);
hm_alch_status_t hm_alch_fsm_transition(
    hm_alch_prefill_fsm_t *fsm,
    hm_alch_prefill_state_t next_state,
    uint32_t seq_id,
    uint32_t layer,
    uint32_t chunk_rows);
/* Returns 0 (forbidden) if a decode step or speculative rollback for decode_seq_id
 * attempts to touch a suspended prefill's arena/state; returns 1 only when safe. */
int hm_alch_fsm_decode_isolation_ok(
    const hm_alch_prefill_fsm_t *fsm,
    uint32_t decode_seq_id,
    int writes_suspension_arena);

/* Tight exact YOCO cone helpers (A3 section 4.6):
 * layer 39 needs full compute only on the final emitting row {T-1} plus
 * 127 KV-only prologue rows [T-128, T-1). */
uint32_t hm_alch_tight_yoco_layer39_full_rows(uint32_t total_tokens);
uint32_t hm_alch_tight_yoco_late_row_layers(uint32_t total_tokens);
double hm_alch_prefix_cut_min_reuse_prob(void);
int hm_alch_prefix_cut_worthwhile(double expected_reuse_prob);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_ALCH_H */
