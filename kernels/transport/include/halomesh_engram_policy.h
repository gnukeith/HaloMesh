#ifndef HALOMESH_ENGRAM_POLICY_H
#define HALOMESH_ENGRAM_POLICY_H

/* Thin C ABI for Engram hot-row memory admission, 6/6/4 live-ownership proof,
 * and conditioned 5/5/6 rebalance policy helpers.
 *
 * Hard safety invariants (A5 + C1 + D1):
 *   - Admit ONLY when every rank retains STRICTLY > 3 GiB of real available
 *     memory after concurrent workloads (C1 Armor, A4 Vision, B1 STT, D1 OCR).
 *   - Never guess free memory from configured cache budgets: real measured
 *     MemAvailable is mandatory (fail closed otherwise).
 *   - Default disabled: explicit_enable must be set by caller.
 *   - Exact 5/5/6 both-layer 2-gram admission requires:
 *       (1) 6/6/4 live-split proof verified (proving live shards are 6/6/4 and
 *           overflow node-0 without rebalance),
 *       (2) on-disk 5/5/6 reshard & unique per-rank file sizes verified,
 *       (3) proven reclaimed RAM (e.g., C1 TP=3 Armor + A4/A5 reclaim) so all
 *           ranks remain strictly > 3 GiB free.
 *   - No activation or real-weight pinning is performed by these helpers.
 */

#include "halomesh_transport.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HM_ENGRAM_HARD_HEADROOM_FLOOR_BYTES (3ULL * 1024ULL * 1024ULL * 1024ULL) /* 3 GiB */
#define HM_ENGRAM_S3FIFO_ACTUAL_BYTES_PER_ROW 348u
#define HM_ENGRAM_S3FIFO_BUDGET_BYTES_PER_ROW 384u
#define HM_ENGRAM_HMF8_REF_PAYLOAD_MILLIBYTES 216565u      /* 216.565 B/row */
#define HM_ENGRAM_HMF8_MODEL_OFF8_MILLIBYTES 217065u       /* +0.5 B/row A5 model */
#define HM_ENGRAM_HMF8_STRIDE8_O1_MILLIBYTES 218065u       /* +1.50 B/row O(1) colocated 12B/8-row dir */
#define HM_ENGRAM_HMF8_STRIDE1_O1_MILLIBYTES 220565u       /* +4.0 B/row direct O(1) */
#define HM_ENGRAM_DEFAULT_RESERVE_BYTES (256ULL * 1024ULL * 1024ULL)
#define HM_ENGRAM_556_CANONICAL_L1_ROTATION 2u
#define HM_ENGRAM_556_CANONICAL_L14_ROTATION 1u

typedef enum hm_engram_pin_scope {
    HM_ENGRAM_SCOPE_NONE = 0,
    HM_ENGRAM_SCOPE_L1_2GRAM = 1,          /* Safe default: 25.88 GiB (9.70/9.70/6.47) */
    HM_ENGRAM_SCOPE_L1_2GRAM_3GRAM = 2,    /* Tight optional: 51.75 GiB (16.17/19.41/16.17) */
    HM_ENGRAM_SCOPE_BOTH_2GRAM_664 = 3,    /* Live 6/6/4: 51.75 GiB (19.41/19.41/12.94) */
    HM_ENGRAM_SCOPE_BOTH_2GRAM_556 = 4     /* Rebalanced 5/5/6: 51.75 GiB (16.17/16.17/19.41) */
} hm_engram_pin_scope_t;

/* Bitmask of policy rejection reasons (0 => admitted). */
enum hm_engram_policy_reject_bits {
    HM_ENGRAM_POLICY_REJECT_NONE = 0u,
    HM_ENGRAM_POLICY_REJECT_DISABLED = 1u << 0,
    HM_ENGRAM_POLICY_REJECT_NO_MEM_PROBE = 1u << 1,
    HM_ENGRAM_POLICY_REJECT_HEADROOM_FLOOR = 1u << 2,
    HM_ENGRAM_POLICY_REJECT_NODE_CAP = 1u << 3,
    HM_ENGRAM_POLICY_REJECT_MISSING_664_PROOF = 1u << 4,
    HM_ENGRAM_POLICY_REJECT_MISSING_556_RESHARD = 1u << 5,
    HM_ENGRAM_POLICY_REJECT_MISSING_RAM_RECLAIM = 1u << 6,
    HM_ENGRAM_POLICY_REJECT_INVALID_SCOPE = 1u << 7,
    HM_ENGRAM_POLICY_REJECT_LAYOUT_INVALID = 1u << 8
};

/* Exact column/row/file-size ownership proof across both layers and 3 ranks. */
typedef struct hm_engram_layout_proof {
    uint32_t l1_rotation;
    uint32_t l14_rotation;
    uint32_t cols_per_layer[HM_ENGRAM_LAYERS][HM_RDMA_WORLD_SIZE];
    uint32_t cols_2g_per_layer[HM_ENGRAM_LAYERS][HM_RDMA_WORLD_SIZE];
    uint32_t cols_2g_both[HM_RDMA_WORLD_SIZE];
    uint64_t rows_2g_l1[HM_RDMA_WORLD_SIZE];
    uint64_t rows_2g_l14[HM_RDMA_WORLD_SIZE];
    uint64_t rows_2g_both[HM_RDMA_WORLD_SIZE];
    uint64_t rows_3g_l1[HM_RDMA_WORLD_SIZE];
    uint64_t rows_total_layer[HM_ENGRAM_LAYERS][HM_RDMA_WORLD_SIZE];
    uint64_t raw_file_bytes[HM_ENGRAM_LAYERS][HM_RDMA_WORLD_SIZE];
    int all_ranks_8_cols_per_layer;
    int unique_file_sizes_per_layer;
    int is_exact_664;
    int is_exact_556;
    int has_heavy_six_col_rank;
} hm_engram_layout_proof_t;

typedef struct hm_engram_cluster_policy_input {
    int explicit_enable;              /* default 0: must be 1 to admit */
    int has_real_memory_probe;        /* default 0: must be 1 with measured real_avail_bytes */
    int proof_664_checked;            /* required for 5/5/6 admission */
    int reshard_556_verified;         /* required for 5/5/6 admission */
    int ram_reclaim_verified;         /* required for 5/5/6 admission */
    hm_engram_pin_scope_t scope;
    uint32_t bytes_per_row_millibytes; /* 0 => HM_ENGRAM_HMF8_STRIDE1_O1_MILLIBYTES (220.565 B) */
    uint32_t live_rotation;           /* 0 for live manifests */
    int use_custom_rebal_rotations;   /* 0 => canonical (2, 1); 1 => use fields below */
    uint32_t rebal_l1_rotation;
    uint32_t rebal_l14_rotation;
    uint64_t real_avail_bytes[HM_RDMA_WORLD_SIZE];
    uint64_t current_engram_resident_bytes[HM_RDMA_WORLD_SIZE];
    uint64_t reclaimed_bytes[HM_RDMA_WORLD_SIZE];
    uint64_t concurrent_workload_bytes[HM_RDMA_WORLD_SIZE];
    uint64_t node_engram_cap_bytes[HM_RDMA_WORLD_SIZE]; /* 0 => no extra cap beyond >3 GiB floor */
} hm_engram_cluster_policy_input_t;

typedef struct hm_engram_cluster_policy_result {
    int admitted; /* 1 only if reject_mask == 0 */
    uint32_t reject_mask;
    hm_engram_pin_scope_t scope;
    uint64_t planned_rows[HM_RDMA_WORLD_SIZE];
    uint64_t planned_engram_bytes[HM_RDMA_WORLD_SIZE];
    int64_t post_avail_bytes[HM_RDMA_WORLD_SIZE]; /* signed so shortfalls are exact */
    int headroom_ok[HM_RDMA_WORLD_SIZE];          /* 1 iff post_avail_bytes[r] > 3 GiB */
    uint64_t total_planned_bytes;
    hm_engram_layout_proof_t layout_proof;
} hm_engram_cluster_policy_result_t;

typedef struct hm_engram_node_policy_input {
    uint32_t rank;
    uint32_t l1_cols[HM_ENGRAM_COLS_PER_RANK];
    uint64_t l1_col_starts[HM_ENGRAM_COLS_PER_RANK];
    uint64_t hot_budget_bytes;
    uint64_t reserve_bytes;                 /* 0 => HM_ENGRAM_DEFAULT_RESERVE_BYTES */
    uint64_t real_avail_bytes;              /* measured MemAvailable; 0 => fail closed */
    uint64_t current_engram_resident_bytes; /* replaced Engram RAM */
    uint64_t reclaimed_bytes;               /* proven reclaimed RAM */
    uint64_t concurrent_workload_bytes;
    uint32_t tier0_bytes_per_row_millibytes; /* 0 => HM_ENGRAM_HMF8_STRIDE1_O1_MILLIBYTES */
    uint32_t tier1_bytes_per_row;            /* 0 => HM_ENGRAM_S3FIFO_BUDGET_BYTES_PER_ROW (384) */
    uint32_t tier1_layer_count;              /* 0 => 2 layers (L1+L14); 1 or 2 valid */
    int explicit_enable;
    int has_real_memory_probe;
} hm_engram_node_policy_input_t;

typedef struct hm_engram_node_policy_result {
    int admitted;
    uint32_t reject_mask;
    int pin_valid;
    uint32_t pin_family; /* prefers 2-gram (0), then 3-gram (1), then 4-gram (2) */
    uint64_t pin_local_row_start;
    uint64_t pin_row_count;
    uint64_t pin_estimated_bytes;
    uint32_t tier1_rows_per_layer;
    uint64_t tier1_estimated_bytes_actual; /* at 348 B/row */
    uint64_t tier1_estimated_bytes_budget; /* at 384 B/row */
    uint64_t total_estimated_bytes;
    int64_t post_avail_bytes;
} hm_engram_node_policy_result_t;

/* Prove exact column/row/file-size ownership for uniform rotation across L1+L14. */
hm_transport_status_t hm_engram_prove_664_layout(
    uint32_t rotation,
    hm_engram_layout_proof_t *out_proof);

/* Verify exact 5/5/6 rebalanced layout across L1+L14, 8 cols/rank/layer,
 * and unique raw file sizes per rank per layer (preserving resolve_engram_files). */
hm_transport_status_t hm_engram_verify_556_layout(
    uint32_t l1_rotation,
    uint32_t l14_rotation,
    hm_engram_layout_proof_t *out_proof);

/* Evaluate 3-node cluster admission with strict >3 GiB real headroom per node
 * after concurrent workloads and explicit conditioning for 5/5/6 rebalance. */
hm_transport_status_t hm_engram_evaluate_cluster_policy(
    const hm_engram_cluster_policy_input_t *input,
    hm_engram_cluster_policy_result_t *out_result);

/* Evaluate single-node 2-gram-first, full-budget hot-row policy with >3 GiB check. */
hm_transport_status_t hm_engram_plan_node_policy(
    const hm_engram_node_policy_input_t *input,
    hm_engram_node_policy_result_t *out_result);

/* Read real MemAvailable from Linux /proc/meminfo (in bytes). Fail closed on error. */
hm_transport_status_t hm_engram_read_proc_memavailable_bytes(uint64_t *out_bytes);

#ifdef __cplusplus
}
#endif

#endif /* HALOMESH_ENGRAM_POLICY_H */
