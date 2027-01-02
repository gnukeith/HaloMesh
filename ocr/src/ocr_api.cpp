#include "halomesh_ocr.h"
#include "kernels.hpp"
#include "llm.hpp"
#include "model.hpp"
#include "speculative.hpp"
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
    uint64_t epoch = 1;
    uint32_t active_jobs = 0;
    uint32_t purging = 0;
    std::vector<std::shared_ptr<std::atomic<bool>>> active_cancels;
    std::vector<int32_t> suffix_history;
};

struct CropResultItem {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
    bool has_region = false;
    hm_ocr_layout_region_t region{};
};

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
    if (!in.data || in.data_len == 0) {
        err = "crop input data is null or empty";
        return HM_OCR_ERR_INVALID;
    }
    if (in.format == HM_OCR_PIXFMT_RGB8) {
        if (in.width == 0 || in.height == 0 || in.width > kMaxRawDim || in.height > kMaxRawDim ||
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
    auto until = std::chrono::steady_clock::now() +
                 std::chrono::microseconds(static_cast<int64_t>(target_ms * 1000.0));
    if (until > deadline) until = deadline;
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
    const int threads = static_cast<int>(eng->threads_per_worker);

    // 2. Vision encoder + mlp_AR spatial merge.
    hm::ocr::VisionOutput vout{};
    const hm::ocr::PackedVisionWeights *pvis =
        eng->packed_vision.enabled ? &eng->packed_vision : nullptr;
    hm_ocr_status_t st = hm::ocr::run_vision_encoder(eng->model, pvis, rgb, src_w, src_h,
                                                     src_stride, min_px, max_px, threads,
                                                     cancel_flag, vout, err);
    if (!decoded_rgb.empty()) scrub_bytes(decoded_rgb.data(), decoded_rgb.size());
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
    const uint32_t max_seq = static_cast<uint32_t>(prompt_ids.size()) + max_new + 16u;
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
    std::vector<int32_t> generated;
    hm::ocr::SpeculativeStats sp_stats{};
    st = hm::ocr::decode_greedy_exact(eng->model, pllm, eng->tokenizer, kv, ws, crop.task,
                                      first_tok, rope_delta, max_new, use_spec,
                                      eng->speculative_draft_k, owner_history, threads, cancel_flag,
                                      generated, sp_stats, err);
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
    out_item.tokens = std::move(generated);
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

hm_ocr_status_t execute_crops_dp(hm_ocr_engine_t *eng, uint64_t owner_id,
                                 const hm_ocr_crop_input_t *crops, size_t n_crops,
                                 const hm_ocr_layout_region_t *regions_opt, uint32_t timeout_ms,
                                 hm_ocr_result_t **out_result, char *err, size_t err_len) {
    // Validate all inputs before registering owner job.
    for (size_t i = 0; i < n_crops; ++i) {
        std::string verr;
        hm_ocr_status_t vst = validate_crop_input(crops[i], verr);
        if (vst != HM_OCR_OK) {
            write_err(err, err_len, verr);
            return vst;
        }
    }

    // Register per-owner active job, enforce backpressure, and create cancellation token atomically.
    const uint32_t avail_workers =
        std::max<uint32_t>(1u, eng->active_dp_workers.load(std::memory_order_relaxed));
    const uint32_t wanted_slots =
        static_cast<uint32_t>(std::min<size_t>(avail_workers, n_crops));
    uint32_t granted_slots = 0;
    uint64_t job_epoch = 0;
    auto cancel_flag = std::make_shared<std::atomic<bool>>(false);
    std::vector<int32_t> owner_hist_snapshot;
    {
        std::lock_guard<std::mutex> lk(eng->owner_mu);
        if (eng->closing) {
            write_err(err, err_len, "engine is closing");
            return HM_OCR_ERR_CANCELLED;
        }
        auto existing = eng->owners.find(owner_id);
        if (existing != eng->owners.end() && existing->second.purging > 0) {
            write_err(err, err_len, "owner purge in progress");
            return HM_OCR_ERR_CANCELLED;
        }
        if (eng->in_flight_slots >= eng->max_in_flight_crops) {
            write_err(err, err_len, "engine max_in_flight_crops capacity reached");
            return HM_OCR_ERR_BUSY;
        }
        granted_slots =
            std::min(wanted_slots, eng->max_in_flight_crops - eng->in_flight_slots);
        eng->in_flight_slots += granted_slots;
        auto &ost = eng->owners[owner_id];
        job_epoch = ost.epoch;
        ++ost.active_jobs;
        ost.active_cancels.push_back(cancel_flag);
        owner_hist_snapshot = ost.suffix_history;
    }

    auto unregister_job = [&](const hm_ocr_result *res_for_hist, hm_ocr_status_t final_st) {
        std::lock_guard<std::mutex> lk(eng->owner_mu);
        if (eng->in_flight_slots >= granted_slots) {
            eng->in_flight_slots -= granted_slots;
        } else {
            eng->in_flight_slots = 0;
        }
        auto it = eng->owners.find(owner_id);
        if (it != eng->owners.end()) {
            auto &ost = it->second;
            auto &vec = ost.active_cancels;
            vec.erase(std::remove(vec.begin(), vec.end(), cancel_flag), vec.end());
            // Append tokens to per-owner history ONLY if job succeeded AND no purge bumped epoch.
            if (final_st == HM_OCR_OK && res_for_hist && ost.epoch == job_epoch &&
                ost.purging == 0) {
                for (const auto &item : res_for_hist->items) {
                    ost.suffix_history.insert(ost.suffix_history.end(), item.tokens.begin(),
                                              item.tokens.end());
                }
                if (ost.suffix_history.size() > kMaxOwnerSuffixHistory) {
                    const size_t drop = ost.suffix_history.size() - kMaxOwnerSuffixHistory;
                    ost.suffix_history.erase(ost.suffix_history.begin(),
                                             ost.suffix_history.begin() +
                                                 static_cast<ptrdiff_t>(drop));
                }
            }
            if (ost.active_jobs > 0) --ost.active_jobs;
            if (ost.active_jobs == 0) eng->owner_cv.notify_all();
        }
        if (!owner_hist_snapshot.empty()) {
            scrub_bytes(owner_hist_snapshot.data(), owner_hist_snapshot.size() * sizeof(int32_t));
        }
    };

    const uint32_t eff_timeout = timeout_ms ? timeout_ms : eng->default_timeout_ms;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout);

    auto result = std::make_unique<hm_ocr_result>();
    result->items.resize(n_crops);

    const size_t n_workers = std::max<size_t>(1u, granted_slots);

    std::atomic<size_t> next_idx{0};
    std::mutex err_mu;
    hm_ocr_status_t first_err = HM_OCR_OK;
    std::string first_err_msg;

    auto worker_fn = [&]() {
        for (;;) {
            if (cancel_flag->load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err == HM_OCR_OK) {
                    first_err = HM_OCR_ERR_CANCELLED;
                    first_err_msg = "cancelled by owner purge";
                }
                return;
            }
            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_crops) return;

            CropResultItem item;
            std::string local_err;
            hm_ocr_status_t st = run_single_crop(eng, crops[idx], owner_hist_snapshot, deadline,
                                                 cancel_flag.get(), item, local_err);
            if (st != HM_OCR_OK) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err == HM_OCR_OK) {
                    first_err = st;
                    first_err_msg = std::move(local_err);
                }
                if (st == HM_OCR_ERR_CANCELLED || st == HM_OCR_ERR_TIMEOUT) {
                    cancel_flag->store(true, std::memory_order_release);
                }
                return;
            }
            if (regions_opt) {
                item.has_region = true;
                item.region = regions_opt[idx];
                item.region.rectified_rgb = nullptr;
            }
            result->items[idx] = std::move(item);
        }
    };

    if (n_workers <= 1) {
        worker_fn();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_workers);
        for (size_t w = 0; w < n_workers; ++w) pool.emplace_back(worker_fn);
        for (auto &t : pool) t.join();
    }

    // Re-check if owner purge occurred concurrently right before publishing result!
    bool purged_during_run = false;
    {
        std::lock_guard<std::mutex> lk(eng->owner_mu);
        auto it = eng->owners.find(owner_id);
        if (it == eng->owners.end() || it->second.epoch != job_epoch) {
            purged_during_run = true;
        }
    }
    if (purged_during_run && first_err == HM_OCR_OK) {
        first_err = HM_OCR_ERR_CANCELLED;
        first_err_msg = "owner purged before result publication";
    }

    unregister_job(first_err == HM_OCR_OK ? result.get() : nullptr, first_err);

    if (first_err != HM_OCR_OK) {
        write_err(err, err_len, first_err_msg);
        result.reset(); // destructor scrubs all partial crop outputs
        return first_err;
    }

    *out_result = result.release();
    return HM_OCR_OK;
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
    if (cfg->dram_cap_gbps < 0.0f) {
        write_err(err, err_len, "dram_cap_gbps cannot be negative");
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

HM_OCR_API void hm_ocr_close(hm_ocr_engine_t *engine) {
    if (!engine) return;
    {
        std::unique_lock<std::mutex> lk(engine->owner_mu);
        engine->closing = true;
        for (auto &[id, st] : engine->owners) {
            (void)id;
            ++st.epoch;
            for (auto &cf : st.active_cancels) cf->store(true, std::memory_order_release);
        }
        engine->owner_cv.wait(lk, [&]() {
            for (const auto &[id, st] : engine->owners) {
                (void)id;
                if (st.active_jobs > 0 || st.purging > 0) return false;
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
    delete engine;
}

HM_OCR_API hm_ocr_status_t hm_ocr_model_info(const hm_ocr_engine_t *engine,
                                             hm_ocr_model_info_t *out) {
    if (!engine || !out || !engine->model.is_loaded()) return HM_OCR_ERR_INVALID;
    *out = engine->model.info();
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_ocr_set_pacing(hm_ocr_engine_t *engine,
                                             float dram_cap_gbps,
                                             uint32_t active_dp_workers) {
    if (!engine || dram_cap_gbps < 0.0f) return HM_OCR_ERR_INVALID;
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
        return execute_crops_dp(engine, owner_id, crops, n_crops, nullptr, timeout_ms, out_result,
                                err, err_len);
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

        std::vector<uint8_t> decoded_page;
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

        const uint32_t eff_timeout = timeout_ms ? timeout_ms : engine->default_timeout_ms;
        const hm_ocr_layout_region_t *raw_regions = nullptr;
        size_t n_regions = 0;
        void *layout_token = nullptr;
        hm_ocr_status_t lst = engine->layout.detect_page(engine->layout.ctx, owner_id, rgb, pw, ph,
                                                         pstride, eff_timeout, &raw_regions,
                                                         &n_regions, &layout_token, err, err_len);
        if (lst != HM_OCR_OK) {
            if (!decoded_page.empty()) scrub_bytes(decoded_page.data(), decoded_page.size());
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

        if (n_regions == 0 || !raw_regions) {
            if (!decoded_page.empty()) scrub_bytes(decoded_page.data(), decoded_page.size());
            auto empty_res = std::make_unique<hm_ocr_result>();
            *out_result = empty_res.release();
            return HM_OCR_OK;
        }

        // Order regions deterministically by reading_order.
        std::vector<size_t> order(n_regions);
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return raw_regions[a].reading_order < raw_regions[b].reading_order;
        });

        std::vector<hm_ocr_layout_region_t> ordered_regions(n_regions);
        std::vector<std::vector<uint8_t>> cropped_bufs(n_regions);
        std::vector<hm_ocr_crop_input_t> crop_inputs(n_regions);

        for (size_t i = 0; i < n_regions; ++i) {
            const auto &reg = raw_regions[order[i]];
            ordered_regions[i] = reg;
            auto &ci = crop_inputs[i];
            ci.struct_size = sizeof(hm_ocr_crop_input_t);
            ci.task = valid_task(reg.suggested_task) ? reg.suggested_task : HM_OCR_TASK_OCR;
            ci.format = HM_OCR_PIXFMT_RGB8;
            ci.max_new_tokens = page_image->max_new_tokens;
            ci.max_pixels_override = page_image->max_pixels_override;
            ci.flags = page_image->flags;

            if (reg.is_rectified && reg.rectified_rgb && reg.rectified_width > 0 &&
                reg.rectified_height > 0) {
                const uint32_t rs =
                    reg.rectified_stride ? reg.rectified_stride : (reg.rectified_width * 3u);
                ci.data = reg.rectified_rgb;
                ci.width = reg.rectified_width;
                ci.height = reg.rectified_height;
                ci.stride_bytes = rs;
                ci.data_len = static_cast<size_t>(reg.rectified_height) * rs;
            } else {
                const int x0 = std::clamp(static_cast<int>(std::floor(reg.bbox_xyxy[0])), 0,
                                          static_cast<int>(pw) - 1);
                const int y0 = std::clamp(static_cast<int>(std::floor(reg.bbox_xyxy[1])), 0,
                                          static_cast<int>(ph) - 1);
                const int x1 = std::clamp(static_cast<int>(std::ceil(reg.bbox_xyxy[2])), x0 + 1,
                                          static_cast<int>(pw));
                const int y1 = std::clamp(static_cast<int>(std::ceil(reg.bbox_xyxy[3])), y0 + 1,
                                          static_cast<int>(ph));
                const uint32_t cw = static_cast<uint32_t>(x1 - x0);
                const uint32_t ch = static_cast<uint32_t>(y1 - y0);
                cropped_bufs[i].resize(static_cast<size_t>(cw) * ch * 3u);
                for (uint32_t ry = 0; ry < ch; ++ry) {
                    std::memcpy(cropped_bufs[i].data() + static_cast<size_t>(ry) * cw * 3u,
                                rgb + static_cast<size_t>(y0 + static_cast<int>(ry)) * pstride +
                                    static_cast<size_t>(x0) * 3u,
                                static_cast<size_t>(cw) * 3u);
                }
                ci.data = cropped_bufs[i].data();
                ci.data_len = cropped_bufs[i].size();
                ci.width = cw;
                ci.height = ch;
                ci.stride_bytes = cw * 3u;
            }
        }

        hm_ocr_status_t st =
            execute_crops_dp(engine, owner_id, crop_inputs.data(), n_regions,
                             ordered_regions.data(), eff_timeout, out_result, err, err_len);

        for (auto &b : cropped_bufs) {
            if (!b.empty()) scrub_bytes(b.data(), b.size());
        }
        if (!decoded_page.empty()) scrub_bytes(decoded_page.data(), decoded_page.size());
        return st;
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
        {
            std::unique_lock<std::mutex> lk(engine->owner_mu);
            auto &st = engine->owners[owner_id];
            ++st.epoch;
            ++st.purging;
            for (auto &cf : st.active_cancels) cf->store(true, std::memory_order_release);
            engine->owner_cv.wait(lk, [&]() {
                auto it = engine->owners.find(owner_id);
                return it == engine->owners.end() || it->second.active_jobs == 0;
            });
            auto it = engine->owners.find(owner_id);
            if (it != engine->owners.end()) {
                if (!it->second.suffix_history.empty()) {
                    scrub_bytes(it->second.suffix_history.data(),
                                it->second.suffix_history.size() * sizeof(int32_t));
                    it->second.suffix_history.clear();
                    it->second.suffix_history.shrink_to_fit();
                }
                if (it->second.purging > 0) --it->second.purging;
                if (it->second.purging == 0 && it->second.active_jobs == 0) {
                    engine->owners.erase(it);
                }
            }
            engine->owner_cv.notify_all();
        }
        if (engine->has_layout && engine->layout.purge_owner) {
            hm_ocr_status_t lst =
                engine->layout.purge_owner(engine->layout.ctx, owner_id, err, err_len);
            if (lst != HM_OCR_OK) {
                if (err && err_len > 0 && err[0] == '\0') {
                    write_err(err, err_len, "layout provider owner purge failed");
                }
                return HM_OCR_ERR_PURGE;
            }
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
