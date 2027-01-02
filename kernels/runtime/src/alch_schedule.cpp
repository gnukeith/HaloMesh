// ALCH mixed-batch scheduling, parity-safe overlap planning, ITL conservation
// preconditions, ProjectionSlice shape audit, PrefillState FSM, and tight YOCO
// cone helpers (Track A3). Zero device or weight access.

#include "halomesh_alch.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace {

constexpr double kDenseLayerBytes = 108.4e6;
constexpr double kExpertLayerBytes = 6.267e6;
constexpr double kEffYocoLayers4K = 26.94;
constexpr double kDefaultMarginalLayerMs = 9.92;  /* c=1024 @ 36 TF (A3 section 3.6) */
constexpr double kDefaultEngramExtraMs = 8.0;
constexpr double kDefaultIdx20ExtraMs = 12.0;

int64_t clamp_i128_to_i64(__int128 v) {
    if (v > static_cast<__int128>(std::numeric_limits<int64_t>::max())) {
        return std::numeric_limits<int64_t>::max();
    }
    if (v < static_cast<__int128>(std::numeric_limits<int64_t>::min())) {
        return std::numeric_limits<int64_t>::min();
    }
    return static_cast<int64_t>(v);
}

inline bool is_engram_layer_u(uint32_t layer) {
    return layer == 1u || layer == 14u;
}

}  // namespace

extern "C" {

hm_alch_status_t hm_alch_check_preconditions(
    const hm_alch_gate_input_t *input,
    hm_alch_gate_verdict_t *out_verdict) {
    if (input == nullptr || out_verdict == nullptr) {
        return HM_ALCH_E_INVALID;
    }
    std::memset(out_verdict, 0, sizeof(*out_verdict));

    uint32_t mask = HM_ALCH_BLOCK_NONE;
    if (!input->explicit_enable) {
        mask |= HM_ALCH_BLOCK_DISABLED;
    }
    if (!input->canonical_parity_proven) {
        mask |= HM_ALCH_BLOCK_PARITY_UNPROVEN;
    }

    if (!std::isfinite(input->target_itl_cap_ms) || input->target_itl_cap_ms < 0.0 ||
        !std::isfinite(input->max_decode_step_ms) || input->max_decode_step_ms < 0.0) {
        return HM_ALCH_E_INVALID;
    }
    const double cap_ms =
        input->target_itl_cap_ms == 0.0 ? HM_ALCH_DEFAULT_ITL_CAP_MS : input->target_itl_cap_ms;
    const double max_dec_ms =
        input->max_decode_step_ms == 0.0 ? HM_ALCH_DEFAULT_MAX_DECODE_MS : input->max_decode_step_ms;
    if (cap_ms <= 1.0 || max_dec_ms <= 0.0 || max_dec_ms >= cap_ms) {
        return HM_ALCH_E_INVALID;
    }
    out_verdict->target_itl_cap_ms = cap_ms;
    out_verdict->max_decode_ms = max_dec_ms;

    if (!input->has_real_decode_measurement || !std::isfinite(input->measured_decode_step_ms) ||
        input->measured_decode_step_ms <= 0.0) {
        mask |= HM_ALCH_BLOCK_NO_DECODE_MEASUREMENT;
        out_verdict->rho = std::numeric_limits<double>::infinity();
        out_verdict->headroom_ms = 0.0;
    } else {
        out_verdict->rho = input->measured_decode_step_ms / cap_ms;
        out_verdict->headroom_ms = std::max(0.0, cap_ms - input->measured_decode_step_ms);
        if (out_verdict->rho >= 1.0) {
            mask |= HM_ALCH_BLOCK_DECODE_CONSERVATION_VIOLATED;
            mask |= HM_ALCH_BLOCK_DECODE_TOO_SLOW;
        } else if (input->measured_decode_step_ms > max_dec_ms) {
            mask |= HM_ALCH_BLOCK_DECODE_TOO_SLOW;
        }
    }

    if (input->suspension_arena_bytes < HM_ALCH_MIN_SUSPENSION_ARENA_BYTES) {
        mask |= HM_ALCH_BLOCK_ARENA_UNRESERVED;
    }

    if (!input->has_real_memory_probe) {
        mask |= HM_ALCH_BLOCK_NO_MEM_PROBE;
    } else {
        for (uint32_t r = 0; r < HM_ALCH_WORLD_SIZE; ++r) {
            if (input->real_avail_bytes[r] == 0u) {
                mask |= HM_ALCH_BLOCK_NO_MEM_PROBE;
            }
        }
    }

    const uint64_t arena_charge = std::max<uint64_t>(
        input->suspension_arena_bytes, HM_ALCH_MIN_SUSPENSION_ARENA_BYTES);
    for (uint32_t r = 0; r < HM_ALCH_WORLD_SIZE; ++r) {
        const __int128 post =
            static_cast<__int128>(input->real_avail_bytes[r]) -
            static_cast<__int128>(input->concurrent_workload_bytes[r]) -
            static_cast<__int128>(arena_charge);
        out_verdict->post_avail_bytes[r] = clamp_i128_to_i64(post);
        if (post > static_cast<__int128>(HM_ALCH_HARD_HEADROOM_FLOOR_BYTES)) {
            out_verdict->headroom_ok[r] = 1;
        } else {
            out_verdict->headroom_ok[r] = 0;
            mask |= HM_ALCH_BLOCK_MEM_HEADROOM_FLOOR;
        }
    }

    out_verdict->block_mask = mask;
    out_verdict->enabled = (mask == HM_ALCH_BLOCK_NONE) ? 1 : 0;
    return HM_ALCH_OK;
}

uint32_t hm_alch_projection_launch(uint32_t live, uint32_t original, int fp8) {
    const uint32_t limit = fp8 ? 64u : 16u;
    if (live == 0u || live >= original || live > limit || (!fp8 && original <= limit)) {
        return live;
    }
    return std::min(original, limit + 1u);
}

hm_alch_status_t hm_alch_audit_mixed_shape(
    uint32_t prefill_rows,
    uint32_t decode_rows,
    uint32_t original_slice,
    int fp8,
    hm_alch_shape_audit_t *out_audit) {
    if (out_audit == nullptr || original_slice == 0u ||
        prefill_rows > UINT32_MAX - decode_rows) {
        return HM_ALCH_E_INVALID;
    }
    std::memset(out_audit, 0, sizeof(*out_audit));
    out_audit->original_slice = original_slice;
    out_audit->prefill_rows = prefill_rows;
    out_audit->decode_rows = decode_rows;
    out_audit->canonical_launch =
        hm_alch_projection_launch(original_slice, original_slice, fp8);
    out_audit->prefill_only_launch =
        hm_alch_projection_launch(prefill_rows, original_slice, fp8);
    out_audit->fused_launch =
        hm_alch_projection_launch(prefill_rows + decode_rows, original_slice, fp8);
    out_audit->matches_canonical_prefill =
        (out_audit->prefill_only_launch == out_audit->canonical_launch) ? 1 : 0;
    out_audit->matches_canonical_fused =
        (out_audit->fused_launch == out_audit->canonical_launch) ? 1 : 0;
    out_audit->requires_parity_proof =
        (!out_audit->matches_canonical_prefill || !out_audit->matches_canonical_fused) ? 1 : 0;
    return HM_ALCH_OK;
}

double hm_alch_moe_expected_experts(uint32_t total_rows) {
    if (total_rows == 0u) return 0.0;
    const double slots = static_cast<double>(HM_ALCH_TOPK) * static_cast<double>(total_rows);
    const double miss = std::pow(383.0 / 384.0, slots);
    return static_cast<double>(HM_ALCH_EXPERTS) * (1.0 - miss);
}

double hm_alch_sarathi_extra_4k_gb(uint32_t chunk_rows, uint32_t active_decoders) {
    if (chunk_rows == 0u) return 0.0;
    const double u_mix = hm_alch_moe_expected_experts(active_decoders + chunk_rows);
    const double u_dec = hm_alch_moe_expected_experts(active_decoders);
    const double n_chunks = std::ceil(4096.0 / static_cast<double>(chunk_rows));
    const double bytes_layer = kDenseLayerBytes + u_mix * kExpertLayerBytes;
    const double bytes_dec = kDenseLayerBytes + u_dec * kExpertLayerBytes;
    const double extra_bytes =
        n_chunks * (kEffYocoLayers4K * bytes_layer +
                    (static_cast<double>(HM_ALCH_LAYERS) - kEffYocoLayers4K) * bytes_dec) -
        n_chunks * static_cast<double>(HM_ALCH_LAYERS) * bytes_dec;
    return extra_bytes / 1e9;
}

hm_alch_status_t hm_alch_plan_overlap_step(
    const hm_alch_overlap_input_t *input,
    hm_alch_overlap_plan_t *out_plan) {
    if (input == nullptr || out_plan == nullptr || input->pending_prefill_tokens == 0u ||
        !std::isfinite(input->measured_decode_step_ms) || input->measured_decode_step_ms <= 0.0) {
        return HM_ALCH_E_INVALID;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));
    if (!std::isfinite(input->target_itl_cap_ms) || input->target_itl_cap_ms < 0.0) {
        return HM_ALCH_E_INVALID;
    }
    const double cap_ms =
        input->target_itl_cap_ms == 0.0 ? HM_ALCH_DEFAULT_ITL_CAP_MS : input->target_itl_cap_ms;
    if (cap_ms <= 1.0) {
        return HM_ALCH_E_INVALID;
    }

    uint32_t chunk = input->requested_chunk_rows;
    if (input->has_vision_rows) {
        if (chunk == 0u) chunk = HM_ALCH_VISION_MAX_CHUNK_ROWS;
        if (chunk > HM_ALCH_VISION_MAX_CHUNK_ROWS) {
            return HM_ALCH_E_INVALID; /* 513-row latent expansion cliff */
        }
    } else {
        if (chunk == 0u) {
            chunk = input->pending_prefill_tokens >= HM_ALCH_OVERLAP_MAX_CHUNK
                        ? HM_ALCH_OVERLAP_MAX_CHUNK
                        : HM_ALCH_OVERLAP_MIN_CHUNK;
        }
        /* Reject small Sarathi chunks that trigger MoE sparsity erosion. */
        if (chunk < HM_ALCH_MIN_SARATHI_SAFE_CHUNK || chunk > HM_ALCH_OVERLAP_MAX_CHUNK) {
            return HM_ALCH_E_INVALID;
        }
    }
    const uint32_t eff_chunk = std::min(chunk, input->pending_prefill_tokens);

    out_plan->mode = HM_ALCH_MODE_PARITY_SAFE_OVERLAP;
    out_plan->chunk_rows = eff_chunk;
    out_plan->separate_launch_shapes = 1;
    out_plan->expected_moe_experts = hm_alch_moe_expected_experts(eff_chunk);

    if (input->measured_decode_step_ms >= cap_ms) {
        out_plan->can_meet_75ms_itl = 0;
        out_plan->yield_layer_width = 4u;
        out_plan->expected_p99_floor_ms = input->measured_decode_step_ms;
    } else {
        out_plan->can_meet_75ms_itl = 1;
        const double headroom = cap_ms - input->measured_decode_step_ms;
        if (headroom >= 25.0 && eff_chunk <= HM_ALCH_OVERLAP_MIN_CHUNK) {
            out_plan->yield_layer_width = 4u;
        } else if (headroom >= 15.0) {
            out_plan->yield_layer_width = 2u;
        } else {
            out_plan->yield_layer_width = 1u;
        }
        out_plan->expected_p99_floor_ms = input->measured_decode_step_ms;
    }
    return HM_ALCH_OK;
}

hm_alch_status_t hm_alch_plan_fused_step(
    const hm_alch_fused_step_input_t *input,
    hm_alch_fused_step_plan_t *out_plan) {
    if (input == nullptr || out_plan == nullptr || input->pending_prefill_tokens == 0u ||
        input->current_layer >= HM_ALCH_LAYERS) {
        return HM_ALCH_E_INVALID;
    }
    std::memset(out_plan, 0, sizeof(*out_plan));

    hm_alch_status_t st = hm_alch_check_preconditions(&input->gate, &out_plan->verdict);
    if (st != HM_ALCH_OK) {
        return st;
    }

    const uint32_t default_chunk =
        input->has_vision_rows ? HM_ALCH_VISION_MAX_CHUNK_ROWS : HM_ALCH_TEXT_CHUNK_ROWS;
    const uint32_t req_chunk =
        input->requested_chunk_rows == 0u ? default_chunk : input->requested_chunk_rows;

    /* Shape guard:
     * - Vision strictly capped at 512 (513-row latent expansion cliff).
     * - Text ALCH capped at 1024 (c=2048 breaks <75 ms on Engram 84.9 ms and 64K idx20 102.1 ms)
     *   and >= 512 (small Sarathi chunks blow up MoE reads). */
    const bool bad_shape =
        input->has_vision_rows
            ? (req_chunk == 0u || req_chunk > HM_ALCH_VISION_MAX_CHUNK_ROWS)
            : (req_chunk < HM_ALCH_MIN_SARATHI_SAFE_CHUNK || req_chunk > HM_ALCH_TEXT_CHUNK_ROWS);
    if (bad_shape) {
        out_plan->verdict.block_mask |= HM_ALCH_BLOCK_UNSAFE_SHAPE;
        out_plan->verdict.enabled = 0;
    }

    const uint32_t eff_chunk = std::min(req_chunk, input->pending_prefill_tokens);
    (void)hm_alch_audit_mixed_shape(
        eff_chunk, input->active_decoders, HM_ALCH_CANONICAL_SLICE_ROWS, 0,
        &out_plan->shape_audit_bf16);
    (void)hm_alch_audit_mixed_shape(
        eff_chunk, input->active_decoders, HM_ALCH_CANONICAL_SLICE_ROWS, 1,
        &out_plan->shape_audit_fp8);

    if (!out_plan->verdict.enabled) {
        out_plan->mode = HM_ALCH_MODE_DISABLED;
        out_plan->chunk_rows = 0u;
        out_plan->layers_this_step = 0u;
        out_plan->projected_step_ms = input->gate.measured_decode_step_ms;
        return HM_ALCH_E_BLOCKED;
    }

    if (!std::isfinite(input->marginal_layer_ms) || input->marginal_layer_ms < 0.0 ||
        !std::isfinite(input->engram_layer_extra_ms) || input->engram_layer_extra_ms < 0.0 ||
        !std::isfinite(input->idx20_extra_ms) || input->idx20_extra_ms < 0.0) {
        return HM_ALCH_E_INVALID;
    }
    const double base_layer_ms =
        input->marginal_layer_ms == 0.0 ? kDefaultMarginalLayerMs : input->marginal_layer_ms;
    const double engram_extra =
        input->engram_layer_extra_ms == 0.0 ? kDefaultEngramExtraMs : input->engram_layer_extra_ms;
    const double idx20_extra =
        input->idx20_extra_ms == 0.0 ? kDefaultIdx20ExtraMs : input->idx20_extra_ms;

    auto layer_marginal = [&](uint32_t layer) -> double {
        double cost = base_layer_ms *
                      (static_cast<double>(eff_chunk) / static_cast<double>(HM_ALCH_TEXT_CHUNK_ROWS));
        if (is_engram_layer_u(layer)) cost += engram_extra;
        if (layer == 20u && input->prompt_total_tokens >= 16384u) cost += idx20_extra;
        return cost;
    };

    const double headroom = out_plan->verdict.headroom_ms;
    const uint32_t max_rem = HM_ALCH_LAYERS - input->current_layer;
    const uint32_t max_g = std::min<uint32_t>(3u, max_rem);

    uint32_t chosen_g = 0u;
    double accum = 0.0;
    for (uint32_t k = 0; k < max_g; ++k) {
        const double lc = layer_marginal(input->current_layer + k);
        if (accum + lc <= headroom) {
            accum += lc;
            chosen_g = k + 1u;
            /* Never fuse past an Engram or 64K candidate-indexing layer in one step. */
            if (is_engram_layer_u(input->current_layer + k) ||
                (input->current_layer + k == 20u && input->prompt_total_tokens >= 16384u)) {
                break;
            }
        } else {
            break;
        }
    }

    if (chosen_g == 0u) {
        /* Even 1 fused layer exceeds remaining ITL headroom => fail closed for this step. */
        out_plan->verdict.block_mask |= HM_ALCH_BLOCK_DECODE_TOO_SLOW;
        out_plan->verdict.enabled = 0;
        out_plan->mode = HM_ALCH_MODE_DISABLED;
        out_plan->chunk_rows = 0u;
        out_plan->layers_this_step = 0u;
        out_plan->projected_step_ms = input->gate.measured_decode_step_ms;
        return HM_ALCH_E_BLOCKED;
    }

    out_plan->mode = HM_ALCH_MODE_LAYERED_FUSION;
    out_plan->chunk_rows = eff_chunk;
    out_plan->layers_this_step = chosen_g;
    out_plan->projected_step_ms = input->gate.measured_decode_step_ms + accum;
    return HM_ALCH_OK;
}

void hm_alch_fsm_init(hm_alch_prefill_fsm_t *fsm) {
    if (fsm == nullptr) return;
    std::memset(fsm, 0, sizeof(*fsm));
    fsm->state = HM_ALCH_PREFILL_IDLE;
}

hm_alch_status_t hm_alch_fsm_transition(
    hm_alch_prefill_fsm_t *fsm,
    hm_alch_prefill_state_t next_state,
    uint32_t seq_id,
    uint32_t layer,
    uint32_t chunk_rows) {
    if (fsm == nullptr || layer > HM_ALCH_LAYERS) {
        return HM_ALCH_E_INVALID;
    }
    const hm_alch_prefill_state_t cur = fsm->state;
    bool ok = false;
    switch (cur) {
        case HM_ALCH_PREFILL_IDLE:
            ok = (next_state == HM_ALCH_PREFILL_NEW && seq_id != 0u);
            break;
        case HM_ALCH_PREFILL_NEW:
            ok = (next_state == HM_ALCH_PREFILL_YOCO ||
                  next_state == HM_ALCH_PREFILL_BUDGETED ||
                  next_state == HM_ALCH_PREFILL_ABORTED);
            break;
        case HM_ALCH_PREFILL_YOCO:
            ok = (next_state == HM_ALCH_PREFILL_DONE ||
                  next_state == HM_ALCH_PREFILL_ABORTED);
            break;
        case HM_ALCH_PREFILL_BUDGETED:
            ok = (next_state == HM_ALCH_PREFILL_SUSPENDED ||
                  next_state == HM_ALCH_PREFILL_DONE ||
                  next_state == HM_ALCH_PREFILL_ABORTED);
            break;
        case HM_ALCH_PREFILL_SUSPENDED:
            ok = (next_state == HM_ALCH_PREFILL_BUDGETED ||
                  next_state == HM_ALCH_PREFILL_ABORTED);
            break;
        case HM_ALCH_PREFILL_DONE:
        case HM_ALCH_PREFILL_ABORTED:
            ok = (next_state == HM_ALCH_PREFILL_IDLE);
            break;
        default:
            ok = false;
            break;
    }
    if (!ok) {
        return HM_ALCH_E_BAD_TRANSITION;
    }
    if (cur != HM_ALCH_PREFILL_IDLE && next_state != HM_ALCH_PREFILL_IDLE &&
        seq_id != fsm->seq_id) {
        return HM_ALCH_E_BAD_TRANSITION;
    }
    if (next_state == HM_ALCH_PREFILL_SUSPENDED &&
        (layer == 0u || layer >= HM_ALCH_LAYERS || chunk_rows == 0u)) {
        return HM_ALCH_E_BAD_TRANSITION;
    }

    fsm->state = next_state;
    if (next_state == HM_ALCH_PREFILL_IDLE) {
        fsm->seq_id = 0u;
        fsm->current_layer = 0u;
        fsm->chunk_rows = 0u;
        fsm->arena_reserved = 0;
        fsm->yoco_active = 0;
    } else if (next_state == HM_ALCH_PREFILL_NEW) {
        fsm->seq_id = seq_id;
        fsm->current_layer = 0u;
        fsm->chunk_rows = chunk_rows;
        fsm->arena_reserved = 0;
        fsm->yoco_active = 0;
    } else if (next_state == HM_ALCH_PREFILL_YOCO) {
        fsm->yoco_active = 1;
        fsm->current_layer = layer;
        fsm->chunk_rows = chunk_rows;
    } else if (next_state == HM_ALCH_PREFILL_SUSPENDED) {
        fsm->current_layer = layer;
        fsm->chunk_rows = chunk_rows;
        fsm->arena_reserved = 1;
        ++fsm->arena_generation;
    } else if (next_state == HM_ALCH_PREFILL_BUDGETED) {
        fsm->current_layer = layer;
        fsm->chunk_rows = chunk_rows;
    } else if (next_state == HM_ALCH_PREFILL_DONE || next_state == HM_ALCH_PREFILL_ABORTED) {
        fsm->current_layer = layer;
        fsm->arena_reserved = 0;
        fsm->yoco_active = 0;
    }
    return HM_ALCH_OK;
}

int hm_alch_fsm_decode_isolation_ok(
    const hm_alch_prefill_fsm_t *fsm,
    uint32_t decode_seq_id,
    int writes_suspension_arena) {
    if (fsm == nullptr) return 0;
    if (fsm->state != HM_ALCH_PREFILL_SUSPENDED && !fsm->arena_reserved) {
        return 1;
    }
    /* No decode step or speculative rollback may ever touch a suspended prefill's
     * arena or share its sequence ID. */
    if (writes_suspension_arena) return 0;
    if (decode_seq_id == fsm->seq_id) return 0;
    return 1;
}

uint32_t hm_alch_tight_yoco_layer39_full_rows(uint32_t total_tokens) {
    return total_tokens == 0u ? 0u : 1u;
}

uint32_t hm_alch_tight_yoco_late_row_layers(uint32_t total_tokens) {
    if (total_tokens == 0u) return 0u;
    /* Exact minimum late full row-layers (layers 21..39):
     * layer 39 needs only the 1 emitting row {T-1};
     * layers 21..38 need min(T, 128 + 127 * (38 - layer)) rows (A3 section 4.6). */
    uint32_t sum = hm_alch_tight_yoco_layer39_full_rows(total_tokens);
    for (uint32_t k = 0u; k <= 17u; ++k) {
        const uint32_t need = HM_ALCH_WINDOW + (HM_ALCH_WINDOW - 1u) * k;
        sum += std::min(total_tokens, need);
    }
    return sum;
}

double hm_alch_prefix_cut_min_reuse_prob(void) {
    return static_cast<double>(HM_ALCH_TIGHT_YOCO_4K_ROW_LAYERS) /
           (50694.0 + static_cast<double>(HM_ALCH_TIGHT_YOCO_4K_ROW_LAYERS));
}

int hm_alch_prefix_cut_worthwhile(double expected_reuse_prob) {
    if (!std::isfinite(expected_reuse_prob) || expected_reuse_prob < 0.0 ||
        expected_reuse_prob > 1.0) {
        return 0;
    }
    return expected_reuse_prob > hm_alch_prefix_cut_min_reuse_prob() ? 1 : 0;
}

}  // extern "C"
