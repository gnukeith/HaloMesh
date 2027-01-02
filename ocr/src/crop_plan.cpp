#include "crop_plan.hpp"

#include "scrub.hpp"
#include "vision.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace hm::ocr {

namespace {

bool is_valid_task(hm_ocr_task_t task) {
    return task >= HM_OCR_TASK_OCR && task <= HM_OCR_TASK_SEAL;
}

bool is_cancelled(const std::atomic<bool> *cancel_flag) {
    return cancel_flag && cancel_flag->load(std::memory_order_acquire);
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

struct AdmittedRank {
    CpuRankDescriptor desc;
    uint64_t dynamic_cap_bytes = 0u;
    uint64_t total_macs = 0u;
    uint64_t peak_dynamic_bytes = 0u;
    std::vector<uint32_t> assigned_indices;
};

// Checks that assigning crop_bytes to rank can execute in at least one valid bounded batch
// without exceeding rank.dynamic_cap_bytes (preserving > min_headroom_bytes).
bool crop_fits_rank(const AdmittedRank &rank, uint64_t crop_bytes) {
    return crop_bytes <= rank.dynamic_cap_bytes;
}

// Worst-case merged visual-token count for an un-decoded encoded image.
// compute_smart_resize can round both resized sides up to the next multiple of
// patch*merge on the min_pixels upscale path, so the result can exceed
// max_px / (patch*merge)^2 when min_pixels is close to max_px. With the clamped
// aspect ratio below 200, ceil(a)*ceil(b) <= R + 14.25*sqrt(R) + 2 for a*b = R.
uint64_t encoded_visual_tokens_bound(const CropModelShape &shape, uint32_t max_px) {
    const uint64_t tile =
        static_cast<uint64_t>(shape.patch_size) * static_cast<uint64_t>(shape.spatial_merge_size);
    if (tile == 0u || max_px == 0u) return 0u;
    const uint64_t tile_area = tile * tile;
    uint64_t bound = max_px / tile_area;
    const uint64_t upscale_px = std::min<uint64_t>(shape.min_pixels, max_px);
    const double r = static_cast<double>(upscale_px) / static_cast<double>(tile_area);
    if (r > 0.0) {
        const double uported = std::ceil(r + 14.25 * std::sqrt(r) + 2.0);
        if (uported > static_cast<double>(bound)) bound = static_cast<uint64_t>(uported);
    }
    if (bound < 1u) bound = 1u;
    if (bound > kCropPlanMaxVisualTokens) bound = kCropPlanMaxVisualTokens;
    return bound;
}

} // namespace

uint32_t prompt_text_tokens_for_task(hm_ocr_task_t task) {
    return task == HM_OCR_TASK_SEAL ? 14u : 13u;
}

uint64_t kv_bytes_per_token(const CropModelShape &shape) {
    // BF16 (2 B) * 2 (K and V) * num_layers * num_kv_heads * head_dim.
    return static_cast<uint64_t>(shape.llm_layers) * shape.llm_kv_heads * shape.llm_head_dim * 4ull;
}

hm_ocr_status_t estimate_crop_macs(const CropModelShape &shape, uint32_t visual_tokens,
                                   uint32_t text_tokens, uint32_t out_tokens, uint64_t &out_macs,
                                   std::string &err) {
    out_macs = 0u;
    if (visual_tokens == 0u || visual_tokens > kCropPlanMaxVisualTokens || text_tokens == 0u ||
        out_tokens == 0u) {
        err = "crop token shape out of bounds";
        return HM_OCR_ERR_INVALID;
    }
    const uint64_t M = visual_tokens;
    const uint64_t merge = shape.spatial_merge_size;
    if (merge == 0u || shape.patch_size == 0u) {
        err = "invalid model patch or merge size";
        return HM_OCR_ERR_INVALID;
    }
    const uint64_t N = M * merge * merge;
    const uint64_t S = M + text_tokens;
    if (S + out_tokens > shape.max_context_tokens) {
        err = "crop prompt and output exceed model context";
        return HM_OCR_ERR_INVALID;
    }

    const uint64_t vh = shape.vis_hidden;
    const uint64_t vi = shape.vis_intermediate;
    const uint64_t lh = shape.llm_hidden;
    const uint64_t li = shape.llm_intermediate;
    const uint64_t q_dim = static_cast<uint64_t>(shape.llm_heads) * shape.llm_head_dim;
    const uint64_t kv_dim = static_cast<uint64_t>(shape.llm_kv_heads) * shape.llm_head_dim;
    const uint64_t proj_in = vh * merge * merge;

    uint64_t patch_conv = 0u, enc_lin = 0u, enc_attn = 0u, proj = 0u, vis_total = 0u;
    uint64_t t0 = 0u, t1 = 0u, t2 = 0u;
    if (!mul_u64(vh, 3ull * shape.patch_size * shape.patch_size, t0) ||
        !mul_u64(t0, N, patch_conv) ||
        !mul_u64(4ull * vh, vh, t0) || !mul_u64(2ull * vh, vi, t1) || !add_u64(t0, t1, t2) ||
        !mul_u64(shape.vis_layers, t2, t0) || !mul_u64(t0, N, enc_lin) ||
        !mul_u64(N, N, t0) || !mul_u64(t0, 2ull * vh, t1) ||
        !mul_u64(shape.vis_layers, t1, enc_attn) ||
        !mul_u64(proj_in, proj_in, t0) || !mul_u64(lh, proj_in, t1) || !add_u64(t0, t1, t2) ||
        !mul_u64(t2, M, proj) ||
        !add_u64(patch_conv, enc_lin, t0) || !add_u64(t0, enc_attn, t1) ||
        !add_u64(t1, proj, vis_total)) {
        err = "vision MAC arithmetic overflow";
        return HM_OCR_ERR_NUMERIC;
    }

    // LLM per-token linear MACs + triangular prefill attention + last-token LM head.
    const uint64_t per_layer_lin = 2ull * lh * q_dim + 2ull * lh * kv_dim + 3ull * lh * li;
    uint64_t llm_lin = 0u, lm_head = 0u, pref_lin = 0u, pref_attn = 0u, prefill = 0u;
    if (!mul_u64(shape.llm_layers, per_layer_lin, llm_lin) ||
        !mul_u64(lh, shape.vocab_size, lm_head) ||
        !mul_u64(S, llm_lin, pref_lin) ||
        !mul_u64(S, S + 1ull, t0) || !mul_u64(t0, q_dim, t1) ||
        !mul_u64(shape.llm_layers, t1, pref_attn) ||
        !add_u64(vis_total, pref_lin, t0) || !add_u64(t0, pref_attn, t1) ||
        !add_u64(t1, lm_head, prefill)) {
        err = "prefill MAC arithmetic overflow";
        return HM_OCR_ERR_NUMERIC;
    }

    // Incremental decode steps (out_tokens - 1 steps; first token comes from prefill).
    const uint64_t steps = out_tokens - 1u;
    uint64_t decode = 0u;
    if (steps > 0u) {
        uint64_t step_fixed = 0u, dec_fixed = 0u, ctx_sum = 0u, dec_attn = 0u;
        if (!add_u64(llm_lin, lm_head, step_fixed) ||
            !mul_u64(steps, step_fixed, dec_fixed) ||
            !mul_u64(steps, S, t0) || !add_u64(t0, steps * (steps + 1ull) / 2ull, ctx_sum) ||
            !mul_u64(2ull * q_dim, ctx_sum, t1) || !mul_u64(shape.llm_layers, t1, dec_attn) ||
            !add_u64(dec_fixed, dec_attn, decode)) {
            err = "decode MAC arithmetic overflow";
            return HM_OCR_ERR_NUMERIC;
        }
    }

    if (!add_u64(prefill, decode, out_macs)) {
        err = "total MAC arithmetic overflow";
        return HM_OCR_ERR_NUMERIC;
    }
    return HM_OCR_OK;
}

uint64_t estimate_crop_scratch_bytes(const CropModelShape &shape, uint32_t visual_tokens,
                                     uint32_t prompt_tokens) {
    const uint64_t M = visual_tokens;
    const uint64_t merge = shape.spatial_merge_size;
    const uint64_t N = M * merge * merge;
    const uint64_t rgb_bytes = M * shape.patch_size * shape.patch_size * merge * merge * 3ull;
    const uint64_t bridge_f32 = M * shape.llm_hidden * sizeof(float);
    // Vision encoder peak activations: hidden + norm + QKV + MLP intermediate in FP32.
    const uint64_t vis_act_f32 =
        N * (static_cast<uint64_t>(shape.vis_hidden) * 6ull + shape.vis_intermediate) * sizeof(float);
    // LLM prefill workspace: hidden + Q/K/V + gate/up in FP32.
    const uint64_t llm_act_f32 =
        static_cast<uint64_t>(prompt_tokens) *
        (static_cast<uint64_t>(shape.llm_hidden) * 4ull + shape.llm_intermediate * 2ull) *
        sizeof(float);
    return rgb_bytes + bridge_f32 + std::max(vis_act_f32, llm_act_f32);
}

hm_ocr_status_t build_crop_specs_from_inputs(const hm_ocr_crop_input_t *crops, size_t n_crops,
                                             const hm_ocr_layout_region_t *regions_opt,
                                             const CropModelShape &shape,
                                             std::vector<CropSpec> &out_specs, std::string &err) {
    out_specs.clear();
    if (!crops || n_crops == 0u || n_crops > kCropPlanMaxRegions) {
        err = "invalid crop input count";
        return HM_OCR_ERR_INVALID;
    }
    out_specs.reserve(n_crops);
    for (size_t i = 0; i < n_crops; ++i) {
        const auto &in = crops[i];
        if (in.struct_size != sizeof(hm_ocr_crop_input_t) || !is_valid_task(in.task)) {
            err = "invalid crop input struct or task";
            return HM_OCR_ERR_INVALID;
        }
        CropSpec spec{};
        spec.reading_order = regions_opt ? regions_opt[i].reading_order : static_cast<uint32_t>(i);
        spec.task = in.task;
        spec.max_new_tokens = in.max_new_tokens ? in.max_new_tokens : shape.default_max_new_tokens;
        spec.max_pixels_override = in.max_pixels_override;
        if (in.format == HM_OCR_PIXFMT_RGB8) {
            spec.src_width = in.width;
            spec.src_height = in.height;
        } else {
            // Encoded crops whose pixel dimensions are not yet decoded use the bounded max_pixels
            // worst-case token budget so memory admission remains strictly conservative.
            const uint32_t max_px =
                in.max_pixels_override
                    ? in.max_pixels_override
                    : (in.task == HM_OCR_TASK_SPOTTING ? HM_OCR_SPOTTING_MAX_PIXELS
                                                       : shape.max_pixels);
            const uint64_t bound = encoded_visual_tokens_bound(shape, max_px);
            if (bound == 0u) {
                err = "invalid model patch or merge size";
                return HM_OCR_ERR_INVALID;
            }
            spec.visual_tokens = static_cast<uint32_t>(bound);
            spec.visual_tokens_upper_bound = true;
        }
        out_specs.push_back(spec);
    }
    return HM_OCR_OK;
}

hm_ocr_status_t build_crop_plan(uint64_t owner_id, const std::vector<CropSpec> &specs,
                                const std::vector<CpuRankDescriptor> &ranks,
                                const CropPlanPolicy &policy, const CropModelShape &shape,
                                const std::atomic<bool> *cancel_flag, CropPlan &out_plan,
                                std::string &err) {
    out_plan = CropPlan{};
    if (is_cancelled(cancel_flag)) {
        err = "crop planning cancelled";
        return HM_OCR_ERR_CANCELLED;
    }
    if (owner_id == 0u) {
        err = "owner_id must be non-zero";
        return HM_OCR_ERR_INVALID;
    }
    if (specs.empty() || specs.size() > kCropPlanMaxRegions) {
        err = "crop count out of bounds";
        return HM_OCR_ERR_INVALID;
    }
    if (ranks.empty() || policy.max_batch_crops == 0u || policy.min_headroom_bytes == 0u) {
        err = "invalid rank list or plan policy";
        return HM_OCR_ERR_INVALID;
    }

    // 1. Strictly admit CPU ranks: fail closed on duplicate IDs, implicit remote activation,
    // unavailable admitted ranks, or per-rank memory <= min_headroom_bytes after reservation.
    std::vector<AdmittedRank> admitted;
    std::unordered_set<uint32_t> seen_rank_ids;
    bool has_coordinator = false;
    for (const auto &r : ranks) {
        if (!seen_rank_ids.insert(r.rank_id).second) {
            err = "duplicate CPU rank_id";
            return HM_OCR_ERR_INVALID;
        }
        const bool is_remote = (r.rank_id != policy.coordinator_rank_id);
        if (!r.explicitly_admitted) continue;
        if (is_remote && !policy.allow_remote_ranks) {
            err = "remote CPU rank activation is disabled";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        if (!r.available) {
            if (policy.fail_on_unavailable_rank) {
                err = "admitted CPU rank is unavailable";
                return HM_OCR_ERR_BUSY;
            }
            continue;
        }
        if (r.max_concurrent_crops == 0u || r.max_kv_and_scratch_bytes == 0u) {
            err = "admitted CPU rank has zero crop or memory capacity";
            return HM_OCR_ERR_INVALID;
        }
        // Strictly > min_headroom_bytes after static reservation.
        if (r.available_mem_bytes <= r.reserved_static_bytes ||
            r.available_mem_bytes - r.reserved_static_bytes <= policy.min_headroom_bytes) {
            err = "CPU rank violates >3 GiB headroom floor after static reservation";
            return HM_OCR_ERR_OOM;
        }
        const uint64_t headroom_slack =
            (r.available_mem_bytes - r.reserved_static_bytes) - policy.min_headroom_bytes - 1ull;
        if (headroom_slack == 0u) {
            err = "CPU rank has zero dynamic headroom above 3 GiB floor";
            return HM_OCR_ERR_OOM;
        }
        AdmittedRank ar{};
        ar.desc = r;
        ar.dynamic_cap_bytes = std::min(r.max_kv_and_scratch_bytes, headroom_slack);
        if (!is_remote) has_coordinator = true;
        admitted.push_back(std::move(ar));
    }

    if (admitted.empty() || !has_coordinator) {
        err = "coordinator CPU rank is not admitted and available";
        return HM_OCR_ERR_BUSY;
    }
    std::sort(admitted.begin(), admitted.end(),
              [](const AdmittedRank &a, const AdmittedRank &b) {
                  return a.desc.rank_id < b.desc.rank_id;
              });

    // 2. Validate crops, enforce strict 0..n-1 canonical reading order, and compute exact costs.
    const size_t n = specs.size();
    std::vector<PlannedCrop> planned(n);
    std::vector<uint8_t> seen_order(n, 0u);
    const uint64_t kv_per_tok = kv_bytes_per_token(shape);

    for (size_t i = 0; i < n; ++i) {
        if (is_cancelled(cancel_flag)) {
            err = "crop planning cancelled";
            return HM_OCR_ERR_CANCELLED;
        }
        const auto &sp = specs[i];
        if (!is_valid_task(sp.task)) {
            err = "invalid crop task";
            return HM_OCR_ERR_INVALID;
        }
        if (sp.reading_order >= n || seen_order[sp.reading_order] != 0u) {
            err = "crop reading_order must be a 0..n-1 bijection";
            return HM_OCR_ERR_INVALID;
        }
        seen_order[sp.reading_order] = 1u;

        uint32_t vis_toks = sp.visual_tokens;
        if (vis_toks == 0u) {
            if (sp.src_width == 0u || sp.src_height == 0u) {
                err = "crop missing both visual_tokens and pixel dimensions";
                return HM_OCR_ERR_INVALID;
            }
            const uint32_t max_px =
                sp.max_pixels_override
                    ? sp.max_pixels_override
                    : (sp.task == HM_OCR_TASK_SPOTTING ? HM_OCR_SPOTTING_MAX_PIXELS
                                                       : shape.max_pixels);
            const uint32_t min_px = std::min(shape.min_pixels, max_px);
            SmartResizeResult geom{};
            hm_ocr_status_t st = compute_smart_resize(sp.src_height, sp.src_width, shape.patch_size,
                                                      shape.spatial_merge_size, min_px, max_px,
                                                      geom, err);
            if (st != HM_OCR_OK) return st;
            vis_toks = geom.num_visual_tokens;
        }
        if (vis_toks == 0u || vis_toks > kCropPlanMaxVisualTokens) {
            err = "crop visual_tokens out of bounds";
            return HM_OCR_ERR_INVALID;
        }

        const uint32_t text_toks =
            sp.text_tokens ? sp.text_tokens : prompt_text_tokens_for_task(sp.task);
        const uint32_t max_new =
            sp.max_new_tokens ? sp.max_new_tokens : shape.default_max_new_tokens;
        uint64_t macs = 0u;
        hm_ocr_status_t st = estimate_crop_macs(shape, vis_toks, text_toks, max_new, macs, err);
        if (st != HM_OCR_OK) return st;

        const uint32_t prompt_toks = vis_toks + text_toks;
        const uint64_t kv_bytes = static_cast<uint64_t>(prompt_toks + max_new) * kv_per_tok;
        const uint64_t scratch_bytes = estimate_crop_scratch_bytes(shape, vis_toks, prompt_toks);

        auto &pc = planned[i];
        pc.canonical_index = static_cast<uint32_t>(i);
        pc.reading_order = sp.reading_order;
        pc.task = sp.task;
        pc.visual_tokens = vis_toks;
        pc.visual_tokens_upper_bound = sp.visual_tokens_upper_bound;
        pc.prompt_tokens = prompt_toks;
        pc.max_new_tokens = max_new;
        pc.estimated_macs = macs;
        pc.kv_bytes = kv_bytes;
        pc.scratch_bytes = scratch_bytes;
    }

    // 3. Deterministic LPT (Longest-Processing-Time-first) placement across admitted CPU ranks.
    std::vector<uint32_t> lpt_order(n);
    std::iota(lpt_order.begin(), lpt_order.end(), 0u);
    std::sort(lpt_order.begin(), lpt_order.end(), [&](uint32_t a, uint32_t b) {
        const auto &ca = planned[a];
        const auto &cb = planned[b];
        if (ca.estimated_macs != cb.estimated_macs) return ca.estimated_macs > cb.estimated_macs;
        if (ca.visual_tokens != cb.visual_tokens) return ca.visual_tokens > cb.visual_tokens;
        if (ca.max_new_tokens != cb.max_new_tokens) return ca.max_new_tokens > cb.max_new_tokens;
        return ca.reading_order < cb.reading_order;
    });

    for (uint32_t idx : lpt_order) {
        if (is_cancelled(cancel_flag)) {
            err = "crop planning cancelled";
            return HM_OCR_ERR_CANCELLED;
        }
        auto &pc = planned[idx];
        uint64_t crop_dyn_bytes = 0u;
        if (!add_u64(pc.kv_bytes, pc.scratch_bytes, crop_dyn_bytes)) {
            err = "crop dynamic memory overflow";
            return HM_OCR_ERR_NUMERIC;
        }

        size_t best_r = admitted.size();
        for (size_t r = 0; r < admitted.size(); ++r) {
            if (!crop_fits_rank(admitted[r], crop_dyn_bytes)) continue;
            if (best_r == admitted.size()) {
                best_r = r;
                continue;
            }
            const auto &cur = admitted[r];
            const auto &best = admitted[best_r];
            if (cur.total_macs != best.total_macs) {
                if (cur.total_macs < best.total_macs) best_r = r;
            } else if (cur.assigned_indices.size() != best.assigned_indices.size()) {
                if (cur.assigned_indices.size() < best.assigned_indices.size()) best_r = r;
            } else if (cur.desc.rank_id < best.desc.rank_id) {
                best_r = r;
            }
        }
        if (best_r == admitted.size()) {
            err = "no admitted CPU rank can fit crop KV+scratch above 3 GiB headroom floor";
            return HM_OCR_ERR_OOM;
        }

        auto &chosen = admitted[best_r];
        pc.rank_id = chosen.desc.rank_id;
        chosen.total_macs += pc.estimated_macs;
        chosen.assigned_indices.push_back(idx);
    }

    // 4. Pack each rank's crops into deterministic, shape-compatible, memory-bounded batches.
    out_plan.owner_id = owner_id;
    out_plan.coordinator_rank_id = policy.coordinator_rank_id;
    out_plan.ranks.reserve(admitted.size());

    uint64_t total_macs = 0u;
    uint64_t makespan_macs = 0u;
    for (auto &ar : admitted) {
        RankAssignment ra{};
        ra.rank_id = ar.desc.rank_id;
        ra.total_macs = ar.total_macs;

        // Group same (task, visual_tokens) together, largest MACs first, tie-broken by reading_order.
        auto &idxs = ar.assigned_indices;
        std::sort(idxs.begin(), idxs.end(), [&](uint32_t a, uint32_t b) {
            const auto &ca = planned[a];
            const auto &cb = planned[b];
            if (ca.visual_tokens != cb.visual_tokens) return ca.visual_tokens > cb.visual_tokens;
            if (ca.task != cb.task) return ca.task < cb.task;
            if (ca.estimated_macs != cb.estimated_macs) return ca.estimated_macs > cb.estimated_macs;
            return ca.reading_order < cb.reading_order;
        });

        const uint32_t max_b = std::min(ar.desc.max_concurrent_crops, policy.max_batch_crops);
        uint32_t next_batch_id = 0u;
        size_t pos = 0u;
        while (pos < idxs.size()) {
            PlannedBatch batch{};
            batch.rank_id = ar.desc.rank_id;
            batch.batch_id = next_batch_id++;
            batch.task = planned[idxs[pos]].task;
            batch.visual_tokens = planned[idxs[pos]].visual_tokens;

            uint64_t batch_dyn = 0u;
            while (pos < idxs.size() && batch.canonical_indices.size() < max_b) {
                const uint32_t idx = idxs[pos];
                const auto &pc = planned[idx];
                if (!batch.canonical_indices.empty() &&
                    (pc.task != batch.task || pc.visual_tokens != batch.visual_tokens)) {
                    break;
                }
                const uint64_t crop_dyn = pc.kv_bytes + pc.scratch_bytes;
                if (!batch.canonical_indices.empty() &&
                    batch_dyn + crop_dyn > ar.dynamic_cap_bytes) {
                    break;
                }
                planned[idx].batch_id = batch.batch_id;
                batch.canonical_indices.push_back(idx);
                batch.total_macs += pc.estimated_macs;
                batch.peak_kv_bytes += pc.kv_bytes;
                batch.peak_scratch_bytes += pc.scratch_bytes;
                batch_dyn += crop_dyn;
                ++pos;
            }
            if (batch_dyn > ra.peak_dynamic_bytes) ra.peak_dynamic_bytes = batch_dyn;
            ra.batches.push_back(std::move(batch));
        }

        // Order batches by descending total_macs, tie-broken by smallest canonical index.
        std::sort(ra.batches.begin(), ra.batches.end(), [](const PlannedBatch &a,
                                                           const PlannedBatch &b) {
            if (a.total_macs != b.total_macs) return a.total_macs > b.total_macs;
            return a.canonical_indices.front() < b.canonical_indices.front();
        });
        for (uint32_t b = 0; b < ra.batches.size(); ++b) {
            ra.batches[b].batch_id = b;
            for (uint32_t idx : ra.batches[b].canonical_indices) {
                planned[idx].batch_id = b;
            }
        }

        ra.remaining_mem_bytes =
            ar.desc.available_mem_bytes - ar.desc.reserved_static_bytes - ra.peak_dynamic_bytes;
        if (ra.remaining_mem_bytes <= policy.min_headroom_bytes) {
            err = "post-batch remaining memory violates >3 GiB headroom floor";
            return HM_OCR_ERR_OOM;
        }
        if (ra.rank_id != policy.coordinator_rank_id && !ra.batches.empty()) {
            out_plan.uses_remote_ranks = true;
        }
        total_macs += ra.total_macs;
        makespan_macs = std::max(makespan_macs, ra.total_macs);
        out_plan.ranks.push_back(std::move(ra));
    }

    out_plan.total_macs = total_macs;
    out_plan.makespan_macs = makespan_macs;
    out_plan.crops = std::move(planned);
    return HM_OCR_OK;
}

hm_ocr_status_t assemble_crop_outcomes(const CropPlan &plan,
                                       const std::vector<CropOutcome> &outcomes,
                                       const std::atomic<bool> *cancel_flag,
                                       std::vector<CropOutcome> &ordered_out, std::string &err) {
    ordered_out.clear();
    if (is_cancelled(cancel_flag)) {
        err = "crop assembly cancelled";
        return HM_OCR_ERR_CANCELLED;
    }
    if (plan.owner_id == 0u || plan.crops.empty()) {
        err = "invalid crop plan for assembly";
        return HM_OCR_ERR_INVALID;
    }
    if (outcomes.size() != plan.crops.size()) {
        err = "crop outcome count does not match plan";
        return HM_OCR_ERR_MODEL;
    }

    const size_t n = plan.crops.size();
    std::vector<CropOutcome> staging(n);
    ScrubOnExit wipe_staging{staging};
    std::vector<uint8_t> seen(n, 0u);

    for (const auto &o : outcomes) {
        if (is_cancelled(cancel_flag)) {
            err = "crop assembly cancelled";
            return HM_OCR_ERR_CANCELLED;
        }
        if (o.owner_id != plan.owner_id) {
            err = "cross-owner crop outcome rejected";
            return HM_OCR_ERR_INVALID;
        }
        if (o.status != HM_OCR_OK) {
            err = "crop execution failed";
            return o.status;
        }
        if (o.canonical_index >= n) {
            err = "malformed crop canonical_index";
            return HM_OCR_ERR_MODEL;
        }
        const auto &pc = plan.crops[o.canonical_index];
        if (o.reading_order != pc.reading_order || o.rank_id != pc.rank_id) {
            err = "malformed crop reading_order or rank_id mismatch";
            return HM_OCR_ERR_MODEL;
        }
        const bool vis_ok = pc.visual_tokens_upper_bound
                                ? (o.visual_tokens > 0u && o.visual_tokens <= pc.visual_tokens)
                                : (o.visual_tokens == pc.visual_tokens);
        if (!vis_ok || o.generated_tokens == 0u || o.generated_tokens > pc.max_new_tokens) {
            err = "malformed crop token stats";
            return HM_OCR_ERR_MODEL;
        }
        if (seen[pc.reading_order] != 0u) {
            err = "duplicate crop outcome for reading_order";
            return HM_OCR_ERR_MODEL;
        }
        seen[pc.reading_order] = 1u;
        staging[pc.reading_order] = o;
    }

    for (size_t i = 0; i < n; ++i) {
        if (seen[i] == 0u) {
            err = "missing crop outcome in canonical reading order";
            return HM_OCR_ERR_MODEL;
        }
    }

    ordered_out = staging;
    return HM_OCR_OK;
}

} // namespace hm::ocr
