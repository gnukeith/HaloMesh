// Engram hot-row memory admission, 6/6/4 proof, and conditioned 5/5/6 policy helpers.

#include "halomesh_engram_policy.h"
#include "halomesh_engram_hmf8.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

constexpr uint32_t kMaxTier1Rows = 10000000u;

inline uint32_t owner_for(uint32_t col, uint32_t rotation) {
    const uint32_t ngram = col / HM_ENGRAM_N_HEADS;
    const uint32_t head = col % HM_ENGRAM_N_HEADS;
    return (head + ngram + rotation) % HM_RDMA_WORLD_SIZE;
}

inline uint64_t raw_shard_bytes(uint64_t rows) {
    return ((rows + HM_ENGRAM_ROWS_PER_BLOCK - 1u) / HM_ENGRAM_ROWS_PER_BLOCK) *
           HM_ENGRAM_BLOCK_BYTES;
}

inline uint64_t estimate_arena_bytes(uint64_t rows, uint32_t bpr_milli) {
    if (rows == 0u) return 0u;
    const unsigned __int128 prod =
        static_cast<unsigned __int128>(rows) * static_cast<unsigned __int128>(bpr_milli);
    const unsigned __int128 payload_and_off = (prod + 999u) / 1000u;
    const uint64_t segs = (rows + HM_ENGRAM_HMF8_SEG_ROWS - 1u) / HM_ENGRAM_HMF8_SEG_ROWS;
    const unsigned __int128 overhead =
        HM_ENGRAM_HMF8_HEADER_BYTES + (segs + 1u) * sizeof(uint64_t);
    const unsigned __int128 total = payload_and_off + overhead;
    if (total > UINT64_MAX) return UINT64_MAX;
    return static_cast<uint64_t>(total);
}

void populate_layout_proof(uint32_t l1_rot, uint32_t l14_rot,
                           hm_engram_layout_proof_t &proof) {
    std::memset(&proof, 0, sizeof(proof));
    proof.l1_rotation = l1_rot % HM_RDMA_WORLD_SIZE;
    proof.l14_rotation = l14_rot % HM_RDMA_WORLD_SIZE;
    const uint32_t rots[HM_ENGRAM_LAYERS] = {proof.l1_rotation, proof.l14_rotation};

    for (uint32_t li = 0; li < HM_ENGRAM_LAYERS; ++li) {
        for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
            const uint32_t r = owner_for(col, rots[li]);
            const uint32_t ng = col / HM_ENGRAM_N_HEADS;
            const uint64_t prime = hm_engram_bucket_prime(li, col);
            ++proof.cols_per_layer[li][r];
            proof.rows_total_layer[li][r] += prime;
            if (ng == 0u) {
                ++proof.cols_2g_per_layer[li][r];
                ++proof.cols_2g_both[r];
                if (li == 0u) {
                    proof.rows_2g_l1[r] += prime;
                } else {
                    proof.rows_2g_l14[r] += prime;
                }
                proof.rows_2g_both[r] += prime;
            } else if (ng == 1u && li == 0u) {
                proof.rows_3g_l1[r] += prime;
            }
        }
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            proof.raw_file_bytes[li][r] = raw_shard_bytes(proof.rows_total_layer[li][r]);
        }
    }

    proof.all_ranks_8_cols_per_layer = 1;
    proof.unique_file_sizes_per_layer = 1;
    for (uint32_t li = 0; li < HM_ENGRAM_LAYERS; ++li) {
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            if (proof.cols_per_layer[li][r] != HM_ENGRAM_COLS_PER_RANK) {
                proof.all_ranks_8_cols_per_layer = 0;
            }
        }
        const uint64_t b0 = proof.raw_file_bytes[li][0];
        const uint64_t b1 = proof.raw_file_bytes[li][1];
        const uint64_t b2 = proof.raw_file_bytes[li][2];
        if (b0 == b1 || b0 == b2 || b1 == b2) {
            proof.unique_file_sizes_per_layer = 0;
        }
    }

    proof.is_exact_664 = (proof.cols_2g_both[0] == 6u && proof.cols_2g_both[1] == 6u &&
                          proof.cols_2g_both[2] == 4u)
                             ? 1
                             : 0;
    proof.is_exact_556 = (proof.cols_2g_both[0] == 5u && proof.cols_2g_both[1] == 5u &&
                          proof.cols_2g_both[2] == 6u)
                             ? 1
                             : 0;
    proof.has_heavy_six_col_rank =
        (proof.cols_2g_both[0] >= 6u || proof.cols_2g_both[1] >= 6u ||
         proof.cols_2g_both[2] >= 6u)
            ? 1
            : 0;
}

int64_t clamp_i128_to_i64(__int128 v) {
    if (v > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
        return std::numeric_limits<int64_t>::max();
    }
    if (v < static_cast<__int128>(std::numeric_limits<int64_t>::min())) {
        return std::numeric_limits<int64_t>::min();
    }
    return static_cast<int64_t>(v);
}

}  // namespace

extern "C" {

hm_transport_status_t hm_engram_prove_664_layout(
    uint32_t rotation,
    hm_engram_layout_proof_t *out_proof) {
    if (out_proof == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    populate_layout_proof(rotation, rotation, *out_proof);
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_verify_556_layout(
    uint32_t l1_rotation,
    uint32_t l14_rotation,
    hm_engram_layout_proof_t *out_proof) {
    if (out_proof == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    populate_layout_proof(l1_rotation, l14_rotation, *out_proof);
    if (!out_proof->is_exact_556 || !out_proof->all_ranks_8_cols_per_layer ||
        !out_proof->unique_file_sizes_per_layer) {
        return HM_TRANSPORT_E_BAD_LAYOUT;
    }
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_evaluate_cluster_policy(
    const hm_engram_cluster_policy_input_t *input,
    hm_engram_cluster_policy_result_t *out_result) {
    if (input == nullptr || out_result == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_result, 0, sizeof(*out_result));
    out_result->scope = input->scope;

    uint32_t reject = HM_ENGRAM_POLICY_REJECT_NONE;
    if (!input->explicit_enable) {
        reject |= HM_ENGRAM_POLICY_REJECT_DISABLED;
    }
    if (!input->has_real_memory_probe) {
        reject |= HM_ENGRAM_POLICY_REJECT_NO_MEM_PROBE;
    } else {
        for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
            if (input->real_avail_bytes[r] == 0u) {
                reject |= HM_ENGRAM_POLICY_REJECT_NO_MEM_PROBE;
            }
        }
    }

    const uint32_t bpr_milli =
        input->bytes_per_row_millibytes == 0u
            ? HM_ENGRAM_HMF8_STRIDE1_O1_MILLIBYTES
            : input->bytes_per_row_millibytes;

    if (input->scope == HM_ENGRAM_SCOPE_BOTH_2GRAM_556) {
        const uint32_t l1_rot =
            input->use_custom_rebal_rotations ? input->rebal_l1_rotation
                                              : HM_ENGRAM_556_CANONICAL_L1_ROTATION;
        const uint32_t l14_rot =
            input->use_custom_rebal_rotations ? input->rebal_l14_rotation
                                              : HM_ENGRAM_556_CANONICAL_L14_ROTATION;
        hm_engram_layout_proof_t live_proof{};
        populate_layout_proof(input->live_rotation, input->live_rotation, live_proof);
        if (!input->proof_664_checked || !live_proof.has_heavy_six_col_rank) {
            reject |= HM_ENGRAM_POLICY_REJECT_MISSING_664_PROOF;
        }
        if (!input->reshard_556_verified) {
            reject |= HM_ENGRAM_POLICY_REJECT_MISSING_556_RESHARD;
        }
        const unsigned __int128 total_reclaim =
            static_cast<unsigned __int128>(input->reclaimed_bytes[0]) +
            static_cast<unsigned __int128>(input->reclaimed_bytes[1]) +
            static_cast<unsigned __int128>(input->reclaimed_bytes[2]);
        if (!input->ram_reclaim_verified || total_reclaim == 0u) {
            reject |= HM_ENGRAM_POLICY_REJECT_MISSING_RAM_RECLAIM;
        }
        if (hm_engram_verify_556_layout(l1_rot, l14_rot, &out_result->layout_proof) !=
            HM_TRANSPORT_OK) {
            reject |= HM_ENGRAM_POLICY_REJECT_LAYOUT_INVALID;
        }
    } else {
        populate_layout_proof(input->live_rotation, input->live_rotation,
                              out_result->layout_proof);
    }

    for (uint32_t r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {
        uint64_t rows = 0u;
        switch (input->scope) {
            case HM_ENGRAM_SCOPE_NONE:
                rows = 0u;
                break;
            case HM_ENGRAM_SCOPE_L1_2GRAM:
                rows = out_result->layout_proof.rows_2g_l1[r];
                break;
            case HM_ENGRAM_SCOPE_L1_2GRAM_3GRAM:
                rows = out_result->layout_proof.rows_2g_l1[r] +
                       out_result->layout_proof.rows_3g_l1[r];
                break;
            case HM_ENGRAM_SCOPE_BOTH_2GRAM_664:
            case HM_ENGRAM_SCOPE_BOTH_2GRAM_556:
                rows = out_result->layout_proof.rows_2g_both[r];
                break;
            default:
                reject |= HM_ENGRAM_POLICY_REJECT_INVALID_SCOPE;
                rows = 0u;
                break;
        }
        out_result->planned_rows[r] = rows;
        const uint64_t planned = estimate_arena_bytes(rows, bpr_milli);
        out_result->planned_engram_bytes[r] = planned;
        out_result->total_planned_bytes += planned;

        if (input->node_engram_cap_bytes[r] > 0u &&
            planned > input->node_engram_cap_bytes[r]) {
            reject |= HM_ENGRAM_POLICY_REJECT_NODE_CAP;
        }

        const __int128 post =
            static_cast<__int128>(input->real_avail_bytes[r]) +
            static_cast<__int128>(input->current_engram_resident_bytes[r]) +
            static_cast<__int128>(input->reclaimed_bytes[r]) -
            static_cast<__int128>(input->concurrent_workload_bytes[r]) -
            static_cast<__int128>(planned);
        out_result->post_avail_bytes[r] = clamp_i128_to_i64(post);

        /* Strictly > 3 GiB required on every rank. */
        if (post > static_cast<__int128>(HM_ENGRAM_HARD_HEADROOM_FLOOR_BYTES)) {
            out_result->headroom_ok[r] = 1;
        } else {
            out_result->headroom_ok[r] = 0;
            reject |= HM_ENGRAM_POLICY_REJECT_HEADROOM_FLOOR;
        }
    }

    out_result->reject_mask = reject;
    out_result->admitted = (reject == HM_ENGRAM_POLICY_REJECT_NONE) ? 1 : 0;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_plan_node_policy(
    const hm_engram_node_policy_input_t *input,
    hm_engram_node_policy_result_t *out_result) {
    if (input == nullptr || out_result == nullptr || input->rank >= HM_RDMA_WORLD_SIZE) {
        return HM_TRANSPORT_E_INVALID;
    }
    std::memset(out_result, 0, sizeof(*out_result));

    uint32_t reject = HM_ENGRAM_POLICY_REJECT_NONE;
    if (!input->explicit_enable) {
        reject |= HM_ENGRAM_POLICY_REJECT_DISABLED;
    }
    if (!input->has_real_memory_probe || input->real_avail_bytes == 0u) {
        reject |= HM_ENGRAM_POLICY_REJECT_NO_MEM_PROBE;
    }

    const uint64_t reserve =
        input->reserve_bytes == 0u ? HM_ENGRAM_DEFAULT_RESERVE_BYTES : input->reserve_bytes;
    const uint32_t t0_bpr_milli =
        input->tier0_bytes_per_row_millibytes == 0u
            ? HM_ENGRAM_HMF8_STRIDE1_O1_MILLIBYTES
            : input->tier0_bytes_per_row_millibytes;
    const uint32_t t1_bpr =
        input->tier1_bytes_per_row == 0u ? HM_ENGRAM_S3FIFO_BUDGET_BYTES_PER_ROW
                                         : input->tier1_bytes_per_row;
    const uint32_t t1_layers =
        input->tier1_layer_count == 0u ? HM_ENGRAM_LAYERS : input->tier1_layer_count;
    if (t1_layers == 0u || t1_layers > HM_ENGRAM_LAYERS) {
        return HM_TRANSPORT_E_INVALID;
    }

    /* Compute maximum Engram spend that keeps post_avail strictly > 3 GiB. */
    const __int128 max_safe_total_128 =
        static_cast<__int128>(input->real_avail_bytes) +
        static_cast<__int128>(input->current_engram_resident_bytes) +
        static_cast<__int128>(input->reclaimed_bytes) -
        static_cast<__int128>(input->concurrent_workload_bytes) -
        static_cast<__int128>(HM_ENGRAM_HARD_HEADROOM_FLOOR_BYTES) - 1;
    uint64_t safe_cap = max_safe_total_128 > 0 ? static_cast<uint64_t>(max_safe_total_128) : 0u;
    if (input->hot_budget_bytes > 0u) {
        safe_cap = std::min(safe_cap, input->hot_budget_bytes);
    }

    uint64_t remaining = safe_cap > reserve ? (safe_cap - reserve) : 0u;

    /* Family preference order: 2-gram (0), then 3-gram (1), then 4-gram (2). */
    const uint32_t family_order[3] = {0u, 1u, 2u};
    for (uint32_t family : family_order) {
        uint64_t first = 0;
        uint64_t rows = 0;
        bool contiguous = true;
        for (uint32_t i = 0; i < HM_ENGRAM_COLS_PER_RANK; ++i) {
            const uint32_t col = input->l1_cols[i];
            if (col >= HM_ENGRAM_COLS || col / HM_ENGRAM_N_HEADS != family) continue;
            if (rows == 0u) {
                first = input->l1_col_starts[i];
            } else if (first + rows != input->l1_col_starts[i]) {
                contiguous = false;
            }
            rows += hm_engram_bucket_prime(0u, col);
        }
        if (rows == 0u || !contiguous) continue;
        const uint64_t need_bytes = estimate_arena_bytes(rows, t0_bpr_milli);
        if (need_bytes > remaining) continue;
        out_result->pin_valid = 1;
        out_result->pin_family = family;
        out_result->pin_local_row_start = first;
        out_result->pin_row_count = rows;
        out_result->pin_estimated_bytes = need_bytes;
        remaining -= need_bytes;
        break;
    }

    /* Distribute full remaining budget across active Tier-1 layers. */
    const uint64_t per_layer_budget = remaining / t1_layers;
    uint32_t tier1_rows = static_cast<uint32_t>(
        std::min<uint64_t>(per_layer_budget / t1_bpr, kMaxTier1Rows));
    if (tier1_rows < 2u) {
        tier1_rows = 0u;
    }
    out_result->tier1_rows_per_layer = tier1_rows;
    out_result->tier1_estimated_bytes_actual =
        static_cast<uint64_t>(tier1_rows) * t1_layers *
        HM_ENGRAM_S3FIFO_ACTUAL_BYTES_PER_ROW;
    out_result->tier1_estimated_bytes_budget =
        static_cast<uint64_t>(tier1_rows) * t1_layers * t1_bpr;
    out_result->total_estimated_bytes =
        out_result->pin_estimated_bytes + out_result->tier1_estimated_bytes_budget;

    const __int128 post =
        static_cast<__int128>(input->real_avail_bytes) +
        static_cast<__int128>(input->current_engram_resident_bytes) +
        static_cast<__int128>(input->reclaimed_bytes) -
        static_cast<__int128>(input->concurrent_workload_bytes) -
        static_cast<__int128>(out_result->total_estimated_bytes);
    out_result->post_avail_bytes = clamp_i128_to_i64(post);
    if (post <= static_cast<__int128>(HM_ENGRAM_HARD_HEADROOM_FLOOR_BYTES)) {
        reject |= HM_ENGRAM_POLICY_REJECT_HEADROOM_FLOOR;
    }

    out_result->reject_mask = reject;
    out_result->admitted = (reject == HM_ENGRAM_POLICY_REJECT_NONE) ? 1 : 0;
    return HM_TRANSPORT_OK;
}

hm_transport_status_t hm_engram_read_proc_memavailable_bytes(uint64_t *out_bytes) {
    if (out_bytes == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    *out_bytes = 0u;
    FILE *f = std::fopen("/proc/meminfo", "r");
    if (f == nullptr) {
        return HM_TRANSPORT_E_IO;
    }
    char line[256];
    bool found = false;
    uint64_t kib = 0;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long val = 0;
            if (std::sscanf(line + 13, " %llu kB", &val) == 1 && val > 0ULL) {
                kib = static_cast<uint64_t>(val);
                found = true;
            }
            break;
        }
    }
    std::fclose(f);
    if (!found || kib > (UINT64_MAX / 1024ULL)) {
        return HM_TRANSPORT_E_IO;
    }
    *out_bytes = kib * 1024ULL;
    return HM_TRANSPORT_OK;
}

}  // extern "C"
