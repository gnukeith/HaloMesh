#include "halomesh_ocr.h"
#include "halomesh_ocr_layout.h"
#include "../layout/src/cancellation.hpp"
#include "../layout/src/thread_pool.hpp"
#include "crop_plan.hpp"
#include "crop_batch.hpp"
#include "distributed_result.hpp"
#include "kernels.hpp"
#include "llm.hpp"
#include "model.hpp"
#include "speculative.hpp"
#include "scrub.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr size_t kMaxOwnerSuffixHistory = 2048u;
constexpr uint64_t kMaxRawDim = 16384ull;
constexpr uint64_t kMaxRawPixels = 16ull * 1024ull * 1024ull;

void write_err(char *err, size_t err_len, std::string_view msg) {
    if (!err || err_len == 0) return;
    const size_t n = msg.size() < err_len - 1 ? msg.size() : err_len - 1;
    if (n > 0) std::memcpy(err, msg.data(), n);
    err[n] = '\0';
}

void scrub_bytes(void *ptr, size_t len) {
    if (ptr && len > 0) ::explicit_bzero(ptr, len);
}

struct OwnerState {
    uint32_t purging = 0;
    std::vector<std::atomic<bool> *> active_cancels;
    std::vector<int32_t> suffix_history;
};

struct CropResultItem {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
    bool has_region = false;
    hm_ocr_layout_region_t region{};
};

bool valid_aspect(uint32_t w, uint32_t h) {
    return std::max(w, h) < 200ull * std::min(w, h);
}

bool valid_task(hm_ocr_task_t t) {
    return t >= HM_OCR_TASK_OCR && t <= HM_OCR_TASK_SEAL;
}

bool valid_pixfmt(hm_ocr_pixel_format_t f) {
    return f == HM_OCR_PIXFMT_RGB8 || f == HM_OCR_PIXFMT_ENCODED;
}

hm_ocr_status_t validate_crop_input(const hm_ocr_crop_input_t &in, std::string &err) {
    if (in.struct_size != sizeof(hm_ocr_crop_input_t)) {
        err = "crop input struct_size mismatch";
        return HM_OCR_ERR_INVALID;
    }
    if (!valid_task(in.task) || !valid_pixfmt(in.format)) {
        err = "invalid crop task or pixel format";
        return HM_OCR_ERR_INVALID;
    }
    if (in.flags & ~(HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML | HM_OCR_CROP_FLAG_DISABLE_SPEC)) {
        err = "unsupported crop flags";
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (!in.data || in.data_len == 0) {
        err = "crop input data is null or empty";
        return HM_OCR_ERR_INVALID;
    }
    if (in.format == HM_OCR_PIXFMT_RGB8) {
        if (!valid_aspect(in.width, in.height) || in.width > kMaxRawDim || in.height > kMaxRawDim ||
            static_cast<uint64_t>(in.width) * in.height > kMaxRawPixels) {
            err = "RGB8 crop dimensions out of bounds";
            return HM_OCR_ERR_INVALID;
        }
        const uint64_t min_stride = static_cast<uint64_t>(in.width) * 3ull;
        const uint64_t stride = in.stride_bytes ? static_cast<uint64_t>(in.stride_bytes) : min_stride;
        if (stride < min_stride) {
            err = "RGB8 stride smaller than width * 3";
            return HM_OCR_ERR_INVALID;
        }
        const uint64_t needed = (static_cast<uint64_t>(in.height) - 1ull) * stride + min_stride;
        if (in.data_len < needed) {
            err = "RGB8 data_len smaller than required image bytes";
            return HM_OCR_ERR_INVALID;
        }
    }
    return HM_OCR_OK;
}

void pace_dram_bytes(double bytes_read, float cap_gbps,
                     const std::atomic<bool> *cancel_flag,
                     std::chrono::steady_clock::time_point deadline) {
    if (cap_gbps <= 0.0f || bytes_read <= 0.0) return;
    const double target_ms = (bytes_read / (static_cast<double>(cap_gbps) * 1e9)) * 1e3;
    if (target_ms <= 0.05) return;
    const auto now = std::chrono::steady_clock::now();
    const auto until = target_ms >= std::chrono::duration<double, std::milli>(deadline - now).count()
                           ? deadline : now + std::chrono::microseconds(static_cast<int64_t>(target_ms * 1000.0));
    while (std::chrono::steady_clock::now() < until) {
        if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) break;
        const auto rem = until - std::chrono::steady_clock::now();
        const auto step = std::min<std::chrono::steady_clock::duration>(
            rem, std::chrono::milliseconds(2));
        if (step > std::chrono::steady_clock::duration::zero()) {
            std::this_thread::sleep_for(step);
        }
    }
}

} // namespace

struct hm_ocr_result {
    std::vector<CropResultItem> items;

    ~hm_ocr_result() {
        for (auto &it : items) {
            if (!it.text.empty()) scrub_bytes(it.text.data(), it.text.size());
            if (!it.tokens.empty()) {
                scrub_bytes(it.tokens.data(), it.tokens.size() * sizeof(int32_t));
            }
            scrub_bytes(&it.stats, sizeof(it.stats));
            scrub_bytes(&it.region, sizeof(it.region));
        }
    }
};

namespace hm::ocr {
hm_ocr_status_t build_distributed_result(std::vector<DistributedResultItem> &items,
                                         hm_ocr_result_t **out, std::string &err) {
    if (!out || *out != nullptr) {
        err = "invalid distributed result output";
        return HM_OCR_ERR_INVALID;
    }
    try {
        auto res = std::make_unique<hm_ocr_result>();
        res->items.reserve(items.size());
        for (auto &src : items) {
            CropResultItem dst;
            dst.text = std::move(src.text);
            dst.tokens = std::move(src.tokens);
            dst.stats = src.stats;
            dst.has_region = src.has_region;
            dst.region = src.region;
            dst.region.rectified_rgb = nullptr;
            res->items.push_back(std::move(dst));
            src.clear();
        }
        *out = res.release();
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        err = "out of memory building distributed result";
        return HM_OCR_ERR_OOM;
    }
}
} // namespace hm::ocr

struct hm_ocr_engine {
    hm::ocr::RecognitionModel model;
    hm::ocr::Tokenizer tokenizer;
    hm::ocr::PackedVisionWeights packed_vision;
    hm::ocr::PackedLlmWeights packed_llm;

    uint32_t configured_dp_workers = 1;
    uint32_t threads_per_worker = 1;
    uint32_t max_in_flight_crops = 4;
    uint32_t min_pixels = HM_OCR_DEFAULT_MIN_PIXELS;
    uint32_t max_pixels = HM_OCR_DEFAULT_MAX_PIXELS;
    uint32_t max_new_tokens = HM_OCR_DEFAULT_MAX_NEW_TOKENS;
    uint32_t default_timeout_ms = 60000;
    uint32_t flags = HM_OCR_FLAG_NONE;
    uint32_t speculative_draft_k = HM_OCR_DEFAULT_SPEC_DRAFT_K;

    std::atomic<float> dram_cap_gbps{0.0f};
    std::atomic<uint32_t> active_dp_workers{1};

    std::unique_ptr<hm_layout_engine_t, decltype(&hm_layout_close)> native_layout{nullptr, hm_layout_close};
    bool has_layout = false;
    hm_ocr_layout_vtable_t layout{};

    std::mutex owner_mu;
    std::condition_variable owner_cv;
    bool closing = false;
    uint32_t in_flight_slots = 0;
    std::unordered_map<uint64_t, OwnerState> owners;
};

namespace {

hm_ocr_status_t run_single_crop(hm_ocr_engine_t *eng, const hm_ocr_crop_input_t &crop,
                                const std::vector<int32_t> &owner_history,
                                std::chrono::steady_clock::time_point deadline,
                                const std::atomic<bool> *cancel_flag, CropResultItem &out_item,
                                std::string &err) {
    out_item = CropResultItem{};
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        err = "crop cancelled by owner purge";
        return HM_OCR_ERR_CANCELLED;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        err = "crop timed out before vision";
        return HM_OCR_ERR_TIMEOUT;
    }

    // 1. Obtain RGB8 pixel buffer (decode if encoded).
    std::vector<uint8_t> decoded_rgb;
    hm::ocr::ScrubOnExit wipe_rgb{decoded_rgb};
    const uint8_t *rgb = crop.data;
    uint32_t src_w = crop.width;
    uint32_t src_h = crop.height;
    uint32_t src_stride = crop.stride_bytes ? crop.stride_bytes : (crop.width * 3u);
    if (crop.format == HM_OCR_PIXFMT_ENCODED) {
        hm_ocr_status_t st = hm::ocr::decode_encoded_image_rgb8(crop.data, crop.data_len,
                                                                decoded_rgb, src_w, src_h, err);
        if (st != HM_OCR_OK) return st;
        rgb = decoded_rgb.data();
        src_stride = src_w * 3u;
    }

    const uint32_t max_px =
        crop.max_pixels_override
            ? crop.max_pixels_override
            : (crop.task == HM_OCR_TASK_SPOTTING ? HM_OCR_SPOTTING_MAX_PIXELS : eng->max_pixels);
    const uint32_t min_px = std::min(eng->min_pixels, max_px);
    const uint32_t max_new = crop.max_new_tokens ? crop.max_new_tokens : eng->max_new_tokens;
    if (max_new > eng->model.config().max_position_embeddings) {
        err = "generation exceeds model context";
        return HM_OCR_ERR_INVALID;
    }
    const int threads = static_cast<int>(eng->threads_per_worker);

    // 2. Vision encoder + mlp_AR spatial merge.
    hm::ocr::VisionOutput vout{};
    const hm::ocr::PackedVisionWeights *pvis =
        eng->packed_vision.enabled ? &eng->packed_vision : nullptr;
    hm_ocr_status_t st = hm::ocr::run_vision_encoder(eng->model, pvis, rgb, src_w, src_h,
                                                     src_stride, min_px, max_px, threads,
                                                     cancel_flag, vout, err, deadline);
    if (st != HM_OCR_OK) return st;

    if (std::chrono::steady_clock::now() >= deadline) {
        if (!vout.visual_embeds.empty()) {
            scrub_bytes(vout.visual_embeds.data(), vout.visual_embeds.size() * sizeof(float));
        }
        err = "crop timed out after vision";
        return HM_OCR_ERR_TIMEOUT;
    }

    // 3. Build exact task prompt and 3D mRoPE positions.
    std::vector<int32_t> prompt_ids;
    st = eng->tokenizer.build_task_prompt(crop.task, vout.geom.num_visual_tokens, prompt_ids, err);
    if (st != HM_OCR_OK) {
        scrub_bytes(vout.visual_embeds.data(), vout.visual_embeds.size() * sizeof(float));
        return st;
    }

    std::vector<int32_t> pos_t, pos_h, pos_w;
    int32_t rope_delta = 0;
    st = hm::ocr::build_mrope_positions(prompt_ids, eng->model.config().image_token_id,
                                        vout.geom.merged_h, vout.geom.merged_w, pos_t, pos_h, pos_w,
                                        rope_delta, err);
    if (st != HM_OCR_OK) {
        scrub_bytes(vout.visual_embeds.data(), vout.visual_embeds.size() * sizeof(float));
        return st;
    }

    std::vector<float> pref_embeds;
    st = hm::ocr::gather_input_embeddings(eng->model, prompt_ids.data(),
                                          static_cast<uint32_t>(prompt_ids.size()),
                                          vout.visual_embeds.data(), vout.geom.num_visual_tokens,
                                          pref_embeds, err);
    scrub_bytes(vout.visual_embeds.data(), vout.visual_embeds.size() * sizeof(float));
    vout.visual_embeds.clear();
    if (st != HM_OCR_OK) return st;

    // 4. Prefill ERNIE-4.5-0.3B with per-crop KV cache (always forced ON).
    const auto &mc = eng->model.config();
    const uint32_t kv_dim = mc.num_key_value_heads * mc.head_dim;
    if (prompt_ids.size() > mc.max_position_embeddings - max_new) {
        scrub_bytes(pref_embeds.data(), pref_embeds.size() * sizeof(float));
        err = "prompt and generation exceed model context";
        return HM_OCR_ERR_INVALID;
    }
    const uint32_t max_seq = static_cast<uint32_t>(prompt_ids.size()) + max_new;
    hm::ocr::KvCache kv;
    if (!kv.init(mc.num_hidden_layers, max_seq, kv_dim)) {
        scrub_bytes(pref_embeds.data(), pref_embeds.size() * sizeof(float));
        err = "failed to allocate per-crop KV cache";
        return HM_OCR_ERR_OOM;
    }
    hm::ocr::LlmWorkspace ws;
    const hm::ocr::PackedLlmWeights *pllm = eng->packed_llm.enabled ? &eng->packed_llm : nullptr;

    const auto t_pref0 = std::chrono::steady_clock::now();
    std::vector<float> pref_logits;
    st = hm::ocr::run_llm_forward(eng->model, pllm, kv, ws, pref_embeds.data(),
                                  static_cast<uint32_t>(prompt_ids.size()), pos_t.data(),
                                  pos_h.data(), pos_w.data(), 1, threads, cancel_flag, pref_logits,
                                  err);
    scrub_bytes(pref_embeds.data(), pref_embeds.size() * sizeof(float));
    if (st != HM_OCR_OK) return st;
    const auto t_pref1 = std::chrono::steady_clock::now();

    const int32_t first_tok = hm::ocr::argmax_logits_f32(pref_logits.data(), mc.vocab_size);
    scrub_bytes(pref_logits.data(), pref_logits.size() * sizeof(float));
    if (first_tok < 0) {
        err = "non-finite prefill logits";
        return HM_OCR_ERR_NUMERIC;
    }

    // Apply DRAM pacer budget if configured for GPU-active coexistence.
    const float cap_gbps = eng->dram_cap_gbps.load(std::memory_order_relaxed);
    if (cap_gbps > 0.0f) {
        pace_dram_bytes(static_cast<double>(eng->model.info().payload_bytes), cap_gbps, cancel_flag,
                        deadline);
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        err = "crop cancelled by owner purge";
        return HM_OCR_ERR_CANCELLED;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
        err = "crop timed out before decode";
        return HM_OCR_ERR_TIMEOUT;
    }

    // 5. Exact greedy decode (with optional lossless structural/suffix proposal + exact verify).
    const bool use_spec = ((eng->flags & HM_OCR_FLAG_ENABLE_SPECULATIVE) != 0) &&
                          ((crop.flags & HM_OCR_CROP_FLAG_DISABLE_SPEC) == 0);
    auto &generated = out_item.tokens;
    hm::ocr::SpeculativeStats sp_stats{};
    st = hm::ocr::decode_greedy_exact(eng->model, pllm, eng->tokenizer, kv, ws, crop.task,
                                      first_tok, rope_delta, max_new, use_spec,
                                      eng->speculative_draft_k, owner_history, threads, cancel_flag,
                                      generated, sp_stats, err, deadline);
    if (st != HM_OCR_OK) return st;

    if (cap_gbps > 0.0f && sp_stats.verify_steps > 0) {
        // Approximate LLM active decode step weight traffic (~721.5 MB/step on full VL-1.8).
        const double step_bytes =
            static_cast<double>(mc.num_hidden_layers) *
                (2.0 * mc.num_attention_heads * mc.head_dim * mc.hidden_size +
                 2.0 * mc.num_key_value_heads * mc.head_dim * mc.hidden_size +
                 3.0 * mc.intermediate_size * mc.hidden_size) *
                2.0 +
            static_cast<double>(mc.vocab_size) * mc.hidden_size * 2.0;
        pace_dram_bytes(step_bytes * sp_stats.verify_steps, cap_gbps, cancel_flag, deadline);
    }
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
        err = "crop cancelled by owner purge";
        return HM_OCR_ERR_CANCELLED;
    }

    // 6. Strip terminal EOS before repetition guard + decoding.
    std::vector<int32_t> content_tokens = generated;
    hm::ocr::ScrubOnExit wipe_content{content_tokens};
    while (!content_tokens.empty() && eng->tokenizer.is_eos(content_tokens.back())) {
        content_tokens.pop_back();
    }
    const bool hit_rep = hm::ocr::truncate_repetitive_tokens(content_tokens);

    const bool skip_special = !hm::ocr::Tokenizer::task_preserves_special_tokens(crop.task);
    std::string text = eng->tokenizer.decode(content_tokens, skip_special);
    if (crop.task == HM_OCR_TASK_TABLE &&
        (crop.flags & HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML) != 0) {
        std::string html = hm::ocr::convert_otsl_to_html(text);
        if (!text.empty()) scrub_bytes(text.data(), text.size());
        text = std::move(html);
    }

    out_item.text = std::move(text);
    out_item.stats.status = HM_OCR_OK;
    out_item.stats.resized_width = vout.geom.resized_w;
    out_item.stats.resized_height = vout.geom.resized_h;
    out_item.stats.grid_h = vout.geom.grid_h;
    out_item.stats.grid_w = vout.geom.grid_w;
    out_item.stats.visual_tokens = vout.geom.num_visual_tokens;
    out_item.stats.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
    out_item.stats.generated_tokens = static_cast<uint32_t>(out_item.tokens.size());
    out_item.stats.spec_proposed = sp_stats.proposed;
    out_item.stats.spec_accepted = sp_stats.accepted;
    out_item.stats.spec_verify_steps = sp_stats.verify_steps;
    out_item.stats.hit_eos = sp_stats.hit_eos ? 1u : 0u;
    out_item.stats.hit_max_tokens = sp_stats.hit_max_tokens ? 1u : 0u;
    out_item.stats.hit_repetition_guard = hit_rep ? 1u : 0u;
    out_item.stats.vision_ms = vout.elapsed_ms;
    out_item.stats.prefill_ms =
        std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count();
    out_item.stats.decode_ms = sp_stats.decode_ms;
    return HM_OCR_OK;
}

// A page holds one admission slot from decode through provider release. More slots
// may be borrowed after detection. Purge cannot scrub a region while it is in use.
struct Job {
    hm_ocr_engine_t *engine;
    uint64_t owner;
    std::chrono::steady_clock::time_point deadline;
    std::atomic<bool> cancelled{false};
    uint32_t slots = 0;
    std::vector<int32_t> history;

    Job(hm_ocr_engine_t *eng, uint64_t id, uint32_t timeout)
        : engine(eng), owner(id), deadline(std::chrono::steady_clock::now() +
              std::chrono::milliseconds(timeout ? timeout : eng->default_timeout_ms)) {}

    hm_ocr_status_t begin(char *err, size_t len) {
        std::lock_guard lock(engine->owner_mu);
        auto it = engine->owners.find(owner);
        if (engine->closing || (it != engine->owners.end() && it->second.purging)) {
            write_err(err, len, "engine closing or owner purge in progress");
            return HM_OCR_ERR_CANCELLED;
        }
        if (engine->in_flight_slots >= engine->max_in_flight_crops) {
            write_err(err, len, "engine max_in_flight_crops capacity reached");
            return HM_OCR_ERR_BUSY;
        }
        auto &state = engine->owners[owner];
        state.active_cancels.push_back(&cancelled);
        ++engine->in_flight_slots;
        slots = 1;
        history = state.suffix_history;
        return HM_OCR_OK;
    }

    void claim_workers(size_t count) {
        std::lock_guard lock(engine->owner_mu);
        const auto wanted = std::min<size_t>(count, engine->active_dp_workers.load());
        const auto extra = std::min<size_t>(wanted - 1, engine->max_in_flight_crops - engine->in_flight_slots);
        engine->in_flight_slots += extra;
        slots += extra;
    }

    hm_ocr_status_t publish(std::unique_ptr<hm_ocr_result> result, hm_ocr_result_t **out,
                            char *err, size_t len) {
        std::lock_guard lock(engine->owner_mu);
        if (cancelled.load()) {
            write_err(err, len, "owner cancelled before publication");
            return HM_OCR_ERR_CANCELLED;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            write_err(err, len, "request timed out");
            return HM_OCR_ERR_TIMEOUT;
        }
        if (engine->flags & HM_OCR_FLAG_ENABLE_SPECULATIVE) {
            auto &suffix = engine->owners.at(owner).suffix_history;
            suffix.reserve(kMaxOwnerSuffixHistory);
            for (const auto &item : result->items) {
                const auto keep = std::min(item.tokens.size(), kMaxOwnerSuffixHistory);
                if (suffix.size() + keep > kMaxOwnerSuffixHistory)
                    suffix.erase(suffix.begin(), suffix.end() - (kMaxOwnerSuffixHistory - keep));
                suffix.insert(suffix.end(), item.tokens.end() - keep, item.tokens.end());
            }
        }
        *out = result.release();
        return HM_OCR_OK;
    }

    ~Job() {
        if (!slots) return;
        scrub_bytes(history.data(), history.size() * sizeof(int32_t));
        std::lock_guard lock(engine->owner_mu);
        engine->in_flight_slots -= slots;
        auto &state = engine->owners.at(owner);
        std::erase(state.active_cancels, &cancelled);
        if (state.active_cancels.empty()) {
            if (!state.purging && state.suffix_history.empty()) engine->owners.erase(owner);
            engine->owner_cv.notify_all();
        }
    }
};

hm_ocr_status_t execute_crops_dp(Job &job, const hm_ocr_crop_input_t *crops, size_t n_crops,
                                 const hm_ocr_layout_region_t *regions_opt,
                                 hm_ocr_result_t **out_result, char *err, size_t err_len) {
    for (size_t i = 0; i < n_crops; ++i) {
        std::string verr;
        hm_ocr_status_t vst = validate_crop_input(crops[i], verr);
        if (vst != HM_OCR_OK) {
            write_err(err, err_len, verr);
            return vst;
        }
    }
    job.claim_workers(n_crops);

    const auto &mc = job.engine->model.config();
    hm::ocr::CropModelShape shape{};
    shape.patch_size = mc.vis_patch_size;
    shape.spatial_merge_size = mc.vis_spatial_merge_size;
    shape.vis_layers = mc.vis_num_hidden_layers;
    shape.vis_hidden = mc.vis_hidden_size;
    shape.vis_intermediate = mc.vis_intermediate_size;
    shape.llm_layers = mc.num_hidden_layers;
    shape.llm_hidden = mc.hidden_size;
    shape.llm_intermediate = mc.intermediate_size;
    shape.llm_heads = mc.num_attention_heads;
    shape.llm_kv_heads = mc.num_key_value_heads;
    shape.llm_head_dim = mc.head_dim;
    shape.vocab_size = mc.vocab_size;
    shape.max_context_tokens = mc.max_position_embeddings;
    shape.min_pixels = job.engine->min_pixels;
    shape.max_pixels = job.engine->max_pixels;
    shape.default_max_new_tokens = job.engine->max_new_tokens;

    std::vector<hm::ocr::CropSpec> specs;
    std::string perr;
    hm_ocr_status_t pst =
        hm::ocr::build_crop_specs_from_inputs(crops, n_crops, regions_opt, shape, specs, perr);
    if (pst != HM_OCR_OK) {
        write_err(err, err_len, perr);
        return pst;
    }

    const bool batch_decode = (job.engine->flags & HM_OCR_FLAG_BATCH_DECODE) != 0u;
    const uint32_t batch_cap =
        batch_decode ? std::max(job.slots, job.engine->max_in_flight_crops) : job.slots;

    hm::ocr::CpuRankDescriptor local_rank{};
    local_rank.rank_id = 0u;
    local_rank.available = true;
    local_rank.explicitly_admitted = true;
    local_rank.max_concurrent_crops = batch_cap;
    local_rank.reserved_static_bytes = job.engine->model.info().payload_bytes;
    local_rank.max_kv_and_scratch_bytes = 2ull * hm::ocr::kCropPlanGiB;
    local_rank.available_mem_bytes =
        local_rank.reserved_static_bytes + hm::ocr::kCropPlanMinHeadroomBytes +
        local_rank.max_kv_and_scratch_bytes + 1ull;
    hm::ocr::CropPlanPolicy policy{};
    policy.coordinator_rank_id = 0u;
    policy.allow_remote_ranks = false;
    policy.max_batch_crops = batch_cap;

    hm::ocr::CropPlan plan{};
    pst = hm::ocr::build_crop_plan(job.owner, specs, {local_rank}, policy, shape, &job.cancelled,
                                   plan, perr);
    if (pst != HM_OCR_OK) {
        write_err(err, err_len, perr);
        return pst;
    }

    if (plan.ranks.size() != 1u || plan.ranks[0].rank_id != local_rank.rank_id ||
        plan.uses_remote_ranks) {
        write_err(err, err_len, "crop plan is not local-only coordinator placement");
        return HM_OCR_ERR_MODEL;
    }
    std::vector<uint32_t> exec_order;
    exec_order.reserve(n_crops);
    std::vector<uint8_t> planned(n_crops, 0u);
    for (const auto &batch : plan.ranks[0].batches) {
        for (uint32_t idx : batch.canonical_indices) {
            if (idx >= n_crops || planned[idx] != 0u) {
                write_err(err, err_len, "crop plan has duplicate or out-of-range crop index");
                return HM_OCR_ERR_MODEL;
            }
            planned[idx] = 1u;
            exec_order.push_back(idx);
        }
    }
    if (exec_order.size() != n_crops) {
        write_err(err, err_len, "crop plan does not cover every crop exactly once");
        return HM_OCR_ERR_MODEL;
    }

    if ((job.engine->flags & HM_OCR_FLAG_BATCH_DECODE) != 0u) {
        std::vector<std::vector<uint32_t>> groups;
        groups.reserve(plan.ranks[0].batches.size());
        for (const auto &batch : plan.ranks[0].batches) {
            groups.push_back(batch.canonical_indices);
        }
        hm::ocr::CropBatchEngineView view{};
        view.model = &job.engine->model;
        view.tokenizer = &job.engine->tokenizer;
        view.packed_vision =
            job.engine->packed_vision.enabled ? &job.engine->packed_vision : nullptr;
        view.packed_llm = job.engine->packed_llm.enabled ? &job.engine->packed_llm : nullptr;
        view.min_pixels = job.engine->min_pixels;
        view.max_pixels = job.engine->max_pixels;
        view.max_new_tokens = job.engine->max_new_tokens;
        view.worker_slots = job.slots;
        view.threads_per_worker = job.engine->threads_per_worker;
        view.dram_cap_gbps = job.engine->dram_cap_gbps.load(std::memory_order_relaxed);
        view.enable_speculative = (job.engine->flags & HM_OCR_FLAG_ENABLE_SPECULATIVE) != 0u;
        view.speculative_draft_k = job.engine->speculative_draft_k;
        view.owner_history = &job.history;
        std::vector<hm::ocr::CropBatchResultItem> batch_items;
        std::string berr;
        const auto bst = hm::ocr::run_crop_batch_greedy(
            view, job.owner, crops, n_crops, regions_opt, groups, job.deadline, &job.cancelled,
            batch_items, berr);
        if (bst != HM_OCR_OK) {
            write_err(err, err_len, berr);
            return bst;
        }
        auto result = std::make_unique<hm_ocr_result>();
        result->items.resize(n_crops);
        std::vector<hm::ocr::CropOutcome> outcomes(n_crops);
        for (size_t i = 0; i < n_crops; ++i) {
            auto &dst = result->items[i];
            dst.text = std::move(batch_items[i].text);
            dst.tokens = std::move(batch_items[i].tokens);
            dst.stats = batch_items[i].stats;
            dst.has_region = batch_items[i].has_region;
            dst.region = batch_items[i].region;
            dst.region.rectified_rgb = nullptr;
            auto &oc = outcomes[i];
            oc.owner_id = job.owner;
            oc.canonical_index = static_cast<uint32_t>(i);
            oc.reading_order = plan.crops[i].reading_order;
            oc.rank_id = plan.crops[i].rank_id;
            oc.status = HM_OCR_OK;
            oc.visual_tokens = dst.stats.visual_tokens;
            oc.generated_tokens = dst.stats.generated_tokens;
        }
        std::vector<hm::ocr::CropOutcome> ordered_outcomes;
        pst = hm::ocr::assemble_crop_outcomes(plan, outcomes, &job.cancelled, ordered_outcomes,
                                              perr);
        if (pst != HM_OCR_OK) {
            write_err(err, err_len, perr);
            return pst;
        }
        return job.publish(std::move(result), out_result, err, err_len);
    }

    auto result = std::make_unique<hm_ocr_result>();
    result->items.resize(n_crops);
    std::vector<hm::ocr::CropOutcome> outcomes(n_crops);

    std::atomic<size_t> next_idx{0};
    std::mutex err_mu;
    hm_ocr_status_t first_err = HM_OCR_OK;
    auto fail = [&](hm_ocr_status_t st, std::string_view message) {
        std::lock_guard lock(err_mu);
        if (first_err != HM_OCR_OK) return;
        first_err = st;
        write_err(err, err_len, message);
        job.cancelled.store(true);
    };

    auto worker = [&]() {
        try {
            while (!job.cancelled.load()) {
                const size_t pos = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (pos >= exec_order.size()) break;
                const size_t idx = exec_order[pos];
                auto &item = result->items[idx];
                std::string message;
                const auto st = run_single_crop(job.engine, crops[idx], job.history, job.deadline,
                                                &job.cancelled, item, message);
                if (st != HM_OCR_OK) return fail(st, message);
                if (regions_opt) {
                    item.has_region = true;
                    item.region = regions_opt[idx];
                    item.region.rectified_rgb = nullptr;
                }
                auto &oc = outcomes[idx];
                oc.owner_id = job.owner;
                oc.canonical_index = static_cast<uint32_t>(idx);
                oc.reading_order = plan.crops[idx].reading_order;
                oc.rank_id = plan.crops[idx].rank_id;
                oc.status = HM_OCR_OK;
                oc.visual_tokens = item.stats.visual_tokens;
                oc.generated_tokens = item.stats.generated_tokens;
            }
        } catch (const std::bad_alloc &) {
            fail(HM_OCR_ERR_OOM, "out of memory in crop worker");
        } catch (...) {
            fail(HM_OCR_ERR_MODEL, "crop worker failed");
        }
    };
    {
        auto lease = hm::ocr_pool::acquire_slot(hm::ocr_pool::PoolRole::CropPrep, job.slots);
        lease.parallel_for(static_cast<int>(job.slots), [&](int, int, int) { worker(); });
    }
    if (first_err != HM_OCR_OK) return first_err;
    std::vector<hm::ocr::CropOutcome> ordered_outcomes;
    pst = hm::ocr::assemble_crop_outcomes(plan, outcomes, &job.cancelled, ordered_outcomes, perr);
    if (pst != HM_OCR_OK) {
        write_err(err, err_len, perr);
        return pst;
    }
    return job.publish(std::move(result), out_result, err, err_len);
}

} // namespace

extern "C" {

HM_OCR_API uint32_t hm_ocr_abi_version(void) { return HM_OCR_ABI_VERSION; }

HM_OCR_API const char *hm_ocr_status_string(hm_ocr_status_t status) {
    switch (status) {
        case HM_OCR_OK: return "ok";
        case HM_OCR_ERR_INVALID: return "invalid_argument";
        case HM_OCR_ERR_IO: return "io_error";
        case HM_OCR_ERR_WEIGHTS: return "weights_error";
        case HM_OCR_ERR_MODEL: return "model_error";
        case HM_OCR_ERR_OOM: return "out_of_memory";
        case HM_OCR_ERR_NUMERIC: return "numeric_error";
        case HM_OCR_ERR_TIMEOUT: return "timeout";
        case HM_OCR_ERR_CANCELLED: return "cancelled";
        case HM_OCR_ERR_UNSUPPORTED: return "unsupported";
        case HM_OCR_ERR_LAYOUT: return "layout_error";
        case HM_OCR_ERR_BUSY: return "busy";
        case HM_OCR_ERR_PURGE: return "purge_error";
    }
    return "unknown_status";
}

HM_OCR_API hm_ocr_status_t hm_ocr_validate_model(const char *recognition_model_dir,
                                                 hm_ocr_model_info_t *info,
                                                 char *err, size_t err_len) {
    write_err(err, err_len, "");
    if (!recognition_model_dir || recognition_model_dir[0] == '\0') {
        write_err(err, err_len, "recognition_model_dir is null or empty");
        return HM_OCR_ERR_INVALID;
    }
    try {
        hm_ocr_model_info_t local{};
        std::string emsg;
        hm_ocr_status_t st =
            hm::ocr::RecognitionModel::validate(recognition_model_dir, local, emsg);
        if (st != HM_OCR_OK) {
            write_err(err, err_len, emsg);
            return st;
        }
        if (info) *info = local;
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        write_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        write_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API hm_ocr_status_t hm_ocr_open(const hm_ocr_config_t *cfg,
                                       hm_ocr_engine_t **out,
                                       char *err, size_t err_len) {
    write_err(err, err_len, "");
    if (out) *out = nullptr;
    if (!cfg || !out) {
        write_err(err, err_len, "cfg or out is null");
        return HM_OCR_ERR_INVALID;
    }
    if (cfg->abi_version != HM_OCR_ABI_VERSION || cfg->struct_size != sizeof(hm_ocr_config_t)) {
        write_err(err, err_len, "ABI version or struct_size mismatch");
        return HM_OCR_ERR_INVALID;
    }
    if (!cfg->recognition_model_dir || cfg->recognition_model_dir[0] == '\0') {
        write_err(err, err_len, "recognition_model_dir is null or empty");
        return HM_OCR_ERR_INVALID;
    }
    if (cfg->speculative_draft_k > HM_OCR_MAX_SPEC_DRAFT_K) {
        write_err(err, err_len, "speculative_draft_k exceeds maximum");
        return HM_OCR_ERR_INVALID;
    }
    if (cfg->flags & ~(HM_OCR_FLAG_ENABLE_SPECULATIVE | HM_OCR_FLAG_PACK_N32 |
                       HM_OCR_FLAG_MLOCK_WEIGHTS | HM_OCR_FLAG_BATCH_DECODE)) {
        write_err(err, err_len, "unsupported OCR flags");
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (cfg->threads_per_worker > hm::ocr_pool::BoundedSpinBarrier::kMaxParticipants ||
        cfg->dp_workers > UINT32_MAX / 4) {
        write_err(err, err_len, "threads_per_worker exceeds 256 or dp_workers out of range");
        return HM_OCR_ERR_INVALID;
    }
    if (!std::isfinite(cfg->dram_cap_gbps) || cfg->dram_cap_gbps < 0.0f) {
        write_err(err, err_len, "dram_cap_gbps must be finite and nonnegative");
        return HM_OCR_ERR_INVALID;
    }
    if (cfg->layout) {
        if (cfg->layout->abi_version != HM_OCR_ABI_VERSION ||
            cfg->layout->struct_size != sizeof(hm_ocr_layout_vtable_t) ||
            !cfg->layout->detect_page || !cfg->layout->release_regions) {
            write_err(err, err_len, "invalid layout vtable");
            return HM_OCR_ERR_INVALID;
        }
    }

    try {
        auto eng = std::make_unique<hm_ocr_engine>();
        const bool mlock_w = (cfg->flags & HM_OCR_FLAG_MLOCK_WEIGHTS) != 0;
        std::string emsg;
        hm_ocr_status_t st = eng->model.load(cfg->recognition_model_dir, mlock_w, emsg);
        if (st != HM_OCR_OK) {
            write_err(err, err_len, emsg);
            return st;
        }
        st = eng->tokenizer.load(std::string(cfg->recognition_model_dir) + "/tokenizer.json", emsg);
        if (st != HM_OCR_OK) {
            write_err(err, err_len, emsg);
            return st;
        }

        if ((cfg->flags & HM_OCR_FLAG_PACK_N32) != 0) {
            eng->packed_vision.build(eng->model);
            eng->packed_llm.build(eng->model);
        }

        eng->configured_dp_workers = cfg->dp_workers ? cfg->dp_workers : 1u;
        eng->threads_per_worker = cfg->threads_per_worker ? cfg->threads_per_worker : 1u;
        eng->max_in_flight_crops =
            cfg->max_in_flight_crops ? cfg->max_in_flight_crops : eng->configured_dp_workers * 4u;
        eng->min_pixels = cfg->min_pixels ? cfg->min_pixels : eng->model.config().min_pixels;
        eng->max_pixels = cfg->max_pixels ? cfg->max_pixels : eng->model.config().max_pixels;
        if (eng->min_pixels > eng->max_pixels) {
            write_err(err, err_len, "min_pixels > max_pixels");
            return HM_OCR_ERR_INVALID;
        }
        eng->max_new_tokens =
            cfg->max_new_tokens ? cfg->max_new_tokens : HM_OCR_DEFAULT_MAX_NEW_TOKENS;
        eng->default_timeout_ms = cfg->default_timeout_ms ? cfg->default_timeout_ms : 60000u;
        eng->flags = cfg->flags;
        eng->speculative_draft_k =
            cfg->speculative_draft_k ? cfg->speculative_draft_k : HM_OCR_DEFAULT_SPEC_DRAFT_K;
        eng->dram_cap_gbps.store(cfg->dram_cap_gbps, std::memory_order_relaxed);
        eng->active_dp_workers.store(eng->configured_dp_workers, std::memory_order_relaxed);

        if (cfg->layout) {
            eng->has_layout = true;
            eng->layout = *cfg->layout;
        }

        *out = eng.release();
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        write_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        write_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API hm_ocr_status_t hm_ocr_open_native(const hm_ocr_config_t *cfg,
                                              const char *layout_model_dir,
                                              hm_ocr_engine_t **out,
                                              char *err, size_t err_len) {
    if (out) *out = nullptr;
    if (!out || !cfg || cfg->abi_version != HM_OCR_ABI_VERSION || cfg->struct_size != sizeof(*cfg) ||
        cfg->layout || !layout_model_dir || !*layout_model_dir) {
        write_err(err, err_len, "native OCR requires v1 config, null layout and a layout model directory");
        return HM_OCR_ERR_INVALID;
    }
    if (cfg->threads_per_worker > hm::ocr_pool::BoundedSpinBarrier::kMaxParticipants) {
        write_err(err, err_len, "threads_per_worker exceeds maximum (256)");
        return HM_OCR_ERR_INVALID;
    }
    const uint32_t resolved_threads = cfg->threads_per_worker ? cfg->threads_per_worker : 1u;
    hm_layout_config_t layout_cfg;
    hm_layout_config_init(&layout_cfg);
    layout_cfg.model_dir = layout_model_dir;
    layout_cfg.threads = resolved_threads;
    hm_layout_engine_t *raw = nullptr;
    auto st = hm_layout_open(&layout_cfg, &raw, err, err_len);
    if (st != HM_OCR_OK) return st;
    std::unique_ptr<hm_layout_engine_t, decltype(&hm_layout_close)> layout(raw, hm_layout_close);
    hm_layout_model_info_t info{};
    if (hm_layout_model_info(raw, &info) != HM_OCR_OK || info.total_tensors != 931 ||
        info.active_f32_tensors != 858 || info.num_queries != 300) {
        write_err(err, err_len, "unexpected PP-DocLayoutV4 inventory");
        return HM_OCR_ERR_WEIGHTS;
    }
    hm_ocr_layout_vtable_t provider{};
    st = hm_layout_fill_vtable(raw, &provider);
    if (st != HM_OCR_OK || !provider.purge_owner) {
        write_err(err, err_len, "native layout provider unavailable");
        return HM_OCR_ERR_LAYOUT;
    }
    hm_ocr_config_t native_cfg = *cfg;
    native_cfg.threads_per_worker = resolved_threads;
    native_cfg.layout = &provider;
    hm_ocr_engine_t *engine = nullptr;
    st = hm_ocr_open(&native_cfg, &engine, err, err_len);
    if (st != HM_OCR_OK) return st;
    const auto &rec = engine->model.info();
    if (rec.bf16_tensors != 620 || rec.vision_layers != 27 || rec.vision_hidden != 1152 ||
        rec.llm_layers != 18 || rec.llm_hidden != 1024 || rec.vocab_size != 103424 ||
        engine->tokenizer.merge_count() != 182926) {
        hm_ocr_close(engine);
        write_err(err, err_len, "unexpected PaddleOCR-VL-1.8 inventory");
        return HM_OCR_ERR_WEIGHTS;
    }
    engine->native_layout = std::move(layout);
    *out = engine;
    return HM_OCR_OK;
}

HM_OCR_API void hm_ocr_close(hm_ocr_engine_t *engine) {
    if (!engine) return;
    {
        std::unique_lock<std::mutex> lk(engine->owner_mu);
        engine->closing = true;
        for (auto &[id, st] : engine->owners) {
            if (engine->native_layout) hm::layout::interrupt(engine->native_layout.get(), id);
            for (auto &cf : st.active_cancels) cf->store(true, std::memory_order_release);
        }
        engine->owner_cv.wait(lk, [&]() {
            for (const auto &[id, st] : engine->owners) {
                (void)id;
                if (!st.active_cancels.empty() || st.purging > 0) return false;
            }
            return true;
        });
        for (auto &[id, st] : engine->owners) {
            (void)id;
            if (!st.suffix_history.empty()) {
                scrub_bytes(st.suffix_history.data(),
                            st.suffix_history.size() * sizeof(int32_t));
                st.suffix_history.clear();
            }
        }
        engine->owners.clear();
    }
    engine->packed_vision.clear();
    engine->packed_llm.clear();
    engine->model.unload();
    const bool had_native_layout = static_cast<bool>(engine->native_layout);
    engine->native_layout.reset();
    if (!had_native_layout) {
        hm::ocr_pool::scrub_all_thread_pools();
    }
    delete engine;
}

HM_OCR_API hm_ocr_status_t hm_ocr_model_info(const hm_ocr_engine_t *engine,
                                             hm_ocr_model_info_t *out) {
    if (!engine || !out || !engine->model.is_loaded()) return HM_OCR_ERR_INVALID;
    *out = engine->model.info();
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_ocr_readiness(const hm_ocr_engine_t *engine,
                                            hm_ocr_readiness_t *out,
                                            char *err, size_t err_len) {
    write_err(err, err_len, "");
    if (!engine || !out) {
        write_err(err, err_len, "engine or out is null");
        return HM_OCR_ERR_INVALID;
    }
    *out = hm_ocr_readiness_t{};
    hm_ocr_readiness_t proof{};
    proof.abi_version = HM_OCR_ABI_VERSION;
    proof.struct_size = sizeof(proof);
    if (!engine->model.is_loaded() || engine->tokenizer.merge_count() != 182926u ||
        !engine->has_layout || !engine->layout.detect_page || !engine->layout.release_regions ||
        !engine->layout.purge_owner || !engine->native_layout) {
        write_err(err, err_len, "native OCR layout or recognition provider is not attached");
        return HM_OCR_ERR_LAYOUT;
    }
    hm_ocr_model_info_t rec{};
    if (hm_ocr_model_info(engine, &rec) != HM_OCR_OK || rec.file_size == 0 ||
        rec.header_bytes == 0 || rec.payload_bytes == 0 || rec.total_tensors != 620u ||
        rec.bf16_tensors != 620u || rec.preserved_tensors != 620u || rec.vision_layers != 27u ||
        rec.vision_hidden != 1152u || rec.llm_layers != 18u || rec.llm_hidden != 1024u ||
        rec.vocab_size != 103424u || rec.min_pixels != HM_OCR_DEFAULT_MIN_PIXELS ||
        rec.max_pixels != HM_OCR_DEFAULT_MAX_PIXELS) {
        write_err(err, err_len, "published PaddleOCR-VL-1.8 recognition model is not loaded");
        return HM_OCR_ERR_WEIGHTS;
    }
    hm_layout_model_info_t layout{};
    if (hm_layout_model_info(engine->native_layout.get(), &layout) != HM_OCR_OK ||
        layout.file_size == 0 || layout.header_bytes == 0 || layout.payload_bytes == 0 ||
        layout.total_tensors != 931u || layout.f32_tensors != 889u || layout.i64_tensors != 42u ||
        layout.active_f32_tensors != 858u || layout.dead_f32_tensors != 31u ||
        layout.input_height != 800u || layout.input_width != 800u || layout.num_classes != 25u ||
        layout.num_queries != 300u || layout.num_coords != 10u) {
        write_err(err, err_len, "published PP-DocLayoutV4 layout model is not loaded");
        return HM_OCR_ERR_WEIGHTS;
    }
    proof.recognition_ready = 1u;
    proof.layout_attached = 1u;
    proof.layout_ready = 1u;
    proof.recognition = rec;
    proof.layout.file_size = layout.file_size;
    proof.layout.header_bytes = layout.header_bytes;
    proof.layout.payload_bytes = layout.payload_bytes;
    proof.layout.total_tensors = layout.total_tensors;
    proof.layout.f32_tensors = layout.f32_tensors;
    proof.layout.i64_tensors = layout.i64_tensors;
    proof.layout.active_f32_tensors = layout.active_f32_tensors;
    proof.layout.dead_f32_tensors = layout.dead_f32_tensors;
    proof.layout.input_height = layout.input_height;
    proof.layout.input_width = layout.input_width;
    proof.layout.num_classes = layout.num_classes;
    proof.layout.num_queries = layout.num_queries;
    proof.layout.num_coords = layout.num_coords;
    *out = proof;
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_ocr_set_pacing(hm_ocr_engine_t *engine,
                                             float dram_cap_gbps,
                                             uint32_t active_dp_workers) {
    if (!engine || !std::isfinite(dram_cap_gbps) || dram_cap_gbps < 0.0f) return HM_OCR_ERR_INVALID;
    uint32_t workers =
        active_dp_workers == 0 ? engine->configured_dp_workers
                               : std::min(active_dp_workers, engine->configured_dp_workers);
    engine->dram_cap_gbps.store(dram_cap_gbps, std::memory_order_relaxed);
    engine->active_dp_workers.store(workers, std::memory_order_relaxed);
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_ocr_recognize_crops(hm_ocr_engine_t *engine,
                                                  uint64_t owner_id,
                                                  const hm_ocr_crop_input_t *crops,
                                                  size_t n_crops,
                                                  uint32_t timeout_ms,
                                                  hm_ocr_result_t **out_result,
                                                  char *err, size_t err_len) {
    write_err(err, err_len, "");
    if (out_result) *out_result = nullptr;
    if (!engine || owner_id == 0 || !crops || n_crops == 0 || !out_result) {
        write_err(err, err_len, "invalid recognize_crops arguments");
        return HM_OCR_ERR_INVALID;
    }
    try {
        Job job(engine, owner_id, timeout_ms);
        auto st = job.begin(err, err_len);
        if (st != HM_OCR_OK) return st;
        return execute_crops_dp(job, crops, n_crops, nullptr, out_result, err, err_len);
    } catch (const std::bad_alloc &) {
        write_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        write_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API hm_ocr_status_t hm_ocr_parse_page(hm_ocr_engine_t *engine,
                                             uint64_t owner_id,
                                             const hm_ocr_crop_input_t *page_image,
                                             uint32_t timeout_ms,
                                             hm_ocr_result_t **out_result,
                                             char *err, size_t err_len) {
    write_err(err, err_len, "");
    if (out_result) *out_result = nullptr;
    if (!engine || owner_id == 0 || !page_image || !out_result) {
        write_err(err, err_len, "invalid parse_page arguments");
        return HM_OCR_ERR_INVALID;
    }
    if (!engine->has_layout) {
        write_err(err, err_len, "no PP-DocLayoutV4 layout provider attached");
        return HM_OCR_ERR_UNSUPPORTED;
    }

    try {
        std::string verr;
        hm_ocr_status_t vst = validate_crop_input(*page_image, verr);
        if (vst != HM_OCR_OK) {
            write_err(err, err_len, verr);
            return vst;
        }

        Job job(engine, owner_id, timeout_ms);
        vst = job.begin(err, err_len);
        if (vst != HM_OCR_OK) return vst;

        std::vector<uint8_t> decoded_page;
        hm::ocr::ScrubOnExit wipe_page{decoded_page};
        const uint8_t *rgb = page_image->data;
        uint32_t pw = page_image->width;
        uint32_t ph = page_image->height;
        uint32_t pstride = page_image->stride_bytes ? page_image->stride_bytes : (pw * 3u);
        if (page_image->format == HM_OCR_PIXFMT_ENCODED) {
            hm_ocr_status_t dst = hm::ocr::decode_encoded_image_rgb8(
                page_image->data, page_image->data_len, decoded_page, pw, ph, verr);
            if (dst != HM_OCR_OK) {
                write_err(err, err_len, verr);
                return dst;
            }
            rgb = decoded_page.data();
            pstride = pw * 3u;
        }

        if (!valid_aspect(pw, ph)) {
            write_err(err, err_len, "page aspect ratio must be below 200");
            return HM_OCR_ERR_INVALID;
        }
        if (job.cancelled.load()) {
            write_err(err, err_len, "page cancelled before layout");
            return HM_OCR_ERR_CANCELLED;
        }
        const auto remaining = job.deadline - std::chrono::steady_clock::now();
        if (remaining <= std::chrono::steady_clock::duration::zero()) {
            write_err(err, err_len, "page timed out before layout");
            return HM_OCR_ERR_TIMEOUT;
        }
        const auto eff_timeout = std::chrono::ceil<std::chrono::milliseconds>(remaining).count();
        const hm_ocr_layout_region_t *raw_regions = nullptr;
        size_t n_regions = 0;
        void *layout_token = nullptr;
        hm_ocr_status_t lst = engine->layout.detect_page(engine->layout.ctx, owner_id, rgb, pw, ph,
                                                         pstride, eff_timeout, &raw_regions,
                                                         &n_regions, &layout_token, err, err_len);
        if (lst != HM_OCR_OK) {
            if (err && err_len > 0 && err[0] == '\0') {
                write_err(err, err_len, "layout detect_page failed");
            }
            return lst;
        }

        struct RegionGuard {
            hm_ocr_layout_vtable_t vtable;
            void *token;
            ~RegionGuard() {
                if (vtable.release_regions) vtable.release_regions(vtable.ctx, token);
            }
        } rguard{engine->layout, layout_token};

        if (!n_regions)
            return job.publish(std::make_unique<hm_ocr_result>(), out_result, err, err_len);
        if (!raw_regions || n_regions > 300) {
            write_err(err, err_len, "invalid layout region count or pointer");
            return HM_OCR_ERR_LAYOUT;
        }

        // Order regions deterministically by reading_order.
        std::vector<size_t> order(n_regions);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return raw_regions[a].reading_order < raw_regions[b].reading_order;
        });

        std::vector<hm_ocr_layout_region_t> ordered_regions(n_regions);
        std::vector<hm_ocr_crop_input_t> crop_inputs(n_regions);

        for (size_t i = 0; i < n_regions; ++i) {
            const auto &reg = raw_regions[order[i]];
            const auto &box = reg.bbox_xyxy;
            if (reg.reading_order != i || reg.class_id >= HM_LAYOUT_NUM_CLASSES ||
                !valid_task(reg.suggested_task) || !(reg.score >= 0 && reg.score <= 1) ||
                !(0 <= box[0] && box[0] < box[2] && box[2] <= pw &&
                  0 <= box[1] && box[1] < box[3] && box[3] <= ph) ||
                reg.is_rectified > 1u ||
                (reg.is_rectified && (!reg.rectified_rgb || !reg.rectified_width || !reg.rectified_height))) {
                write_err(err, err_len, "invalid layout region");
                return HM_OCR_ERR_LAYOUT;
            }
            ordered_regions[i] = reg;
            auto &ci = crop_inputs[i];
            ci.struct_size = sizeof(hm_ocr_crop_input_t);
            ci.task = reg.suggested_task;
            ci.format = HM_OCR_PIXFMT_RGB8;
            ci.max_new_tokens = page_image->max_new_tokens;
            ci.max_pixels_override = page_image->max_pixels_override;
            ci.flags = page_image->flags;

            if (reg.is_rectified) {
                const uint32_t rs =
                    reg.rectified_stride ? reg.rectified_stride : (reg.rectified_width * 3u);
                ci.data = reg.rectified_rgb;
                ci.width = reg.rectified_width;
                ci.height = reg.rectified_height;
                ci.stride_bytes = rs;
                ci.data_len = static_cast<size_t>(reg.rectified_height) * rs;
            } else {
                // The input and the provider lease outlive all joined workers.
                const auto x = static_cast<uint32_t>(box[0]);
                const auto y = static_cast<uint32_t>(box[1]);
                ci.width = static_cast<uint32_t>(std::ceil(box[2])) - x;
                ci.height = static_cast<uint32_t>(std::ceil(box[3])) - y;
                ci.data = rgb + static_cast<size_t>(y) * pstride + x * 3u;
                ci.stride_bytes = pstride;
                ci.data_len = static_cast<size_t>(ci.height - 1) * pstride + ci.width * 3u;
            }
        }
        return execute_crops_dp(job, crop_inputs.data(), n_regions, ordered_regions.data(),
                                out_result, err, err_len);
    } catch (const std::bad_alloc &) {
        write_err(err, err_len, "out of memory");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &e) {
        write_err(err, err_len, e.what());
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API hm_ocr_status_t hm_ocr_purge_owner(hm_ocr_engine_t *engine,
                                              uint64_t owner_id,
                                              char *err, size_t err_len) {
    write_err(err, err_len, "");
    if (!engine || owner_id == 0) {
        write_err(err, err_len, "engine is null or owner_id is zero");
        return HM_OCR_ERR_INVALID;
    }
    try {
        std::unique_lock lock(engine->owner_mu);
        if (engine->closing) {
            write_err(err, err_len, "engine closing");
            return HM_OCR_ERR_PURGE;
        }
        auto &state = engine->owners[owner_id];
        ++state.purging;
        for (auto *flag : state.active_cancels) flag->store(true);
        if (engine->native_layout) hm::layout::interrupt(engine->native_layout.get(), owner_id);
        engine->owner_cv.wait(lock, [&] { return state.active_cancels.empty(); });
        scrub_bytes(state.suffix_history.data(), state.suffix_history.size() * sizeof(int32_t));
        state.suffix_history.clear();

        // Keep the owner closed to admission while the provider drains and
        // persistent worker scratch is scrubbed.
        lock.unlock();
        hm_ocr_status_t status = HM_OCR_OK;
        bool provider_scrubbed = false;
        if (engine->has_layout && engine->layout.purge_owner) {
            try {
                status = engine->layout.purge_owner(engine->layout.ctx, owner_id, err, err_len);
                if (status == HM_OCR_OK && engine->native_layout) {
                    provider_scrubbed = true;
                }
            } catch (...) {
                status = HM_OCR_ERR_PURGE;
            }
        }
        if (!provider_scrubbed) {
            hm::ocr_pool::scrub_all_thread_pools();
        }
        lock.lock();
        if (--state.purging == 0) engine->owners.erase(owner_id);
        engine->owner_cv.notify_all();
        if (status != HM_OCR_OK) {
            if (err && err_len && !*err) write_err(err, err_len, "layout provider owner purge failed");
            return HM_OCR_ERR_PURGE;
        }
        return HM_OCR_OK;
    } catch (const std::exception &e) {
        write_err(err, err_len, e.what());
        return HM_OCR_ERR_PURGE;
    }
}

HM_OCR_API size_t hm_ocr_result_count(const hm_ocr_result_t *res) {
    return res ? res->items.size() : 0u;
}

HM_OCR_API hm_ocr_status_t hm_ocr_result_text(const hm_ocr_result_t *res,
                                              size_t index,
                                              const char **out_utf8,
                                              size_t *out_len) {
    if (!res || !out_utf8 || index >= res->items.size()) return HM_OCR_ERR_INVALID;
    *out_utf8 = res->items[index].text.c_str();
    if (out_len) *out_len = res->items[index].text.size();
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_ocr_result_tokens(const hm_ocr_result_t *res,
                                                size_t index,
                                                const int32_t **out_ids,
                                                size_t *out_count) {
    if (!res || !out_ids || !out_count || index >= res->items.size()) return HM_OCR_ERR_INVALID;
    const auto &toks = res->items[index].tokens;
    *out_ids = toks.empty() ? nullptr : toks.data();
    *out_count = toks.size();
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_ocr_result_stats(const hm_ocr_result_t *res,
                                               size_t index,
                                               hm_ocr_crop_stats_t *out_stats) {
    if (!res || !out_stats || index >= res->items.size()) return HM_OCR_ERR_INVALID;
    *out_stats = res->items[index].stats;
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_ocr_result_region(const hm_ocr_result_t *res,
                                                size_t index,
                                                hm_ocr_layout_region_t *out_region) {
    if (!res || !out_region || index >= res->items.size() || !res->items[index].has_region) {
        return HM_OCR_ERR_INVALID;
    }
    *out_region = res->items[index].region;
    out_region->rectified_rgb = nullptr;
    return HM_OCR_OK;
}

HM_OCR_API void hm_ocr_result_free(hm_ocr_result_t *res) { delete res; }

} // extern "C"
