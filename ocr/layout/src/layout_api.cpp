#include "halomesh_ocr_layout.h"

#include "cancellation.hpp"
#include "config.hpp"
#include "model.hpp"
#include "ops.hpp"
#include "postprocess.hpp"
#include "preprocess.hpp"
#include "thread_pool.hpp"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

void write_err(char *err, size_t err_len, std::string_view msg) noexcept {
    if (!err || err_len == 0) return;
    const size_t n = msg.size() < (err_len - 1u) ? msg.size() : (err_len - 1u);
    if (n > 0) std::memcpy(err, msg.data(), n);
    err[n] = '\0';
}

void scrub_bytes(void *ptr, size_t len) noexcept {
    if (ptr && len > 0) ::explicit_bzero(ptr, len);
}

template <typename T>
void scrub_vector(std::vector<T> &v) noexcept {
    if (!v.empty()) scrub_bytes(v.data(), v.size() * sizeof(T));
    v.clear();
}

struct OwnerState {
    uint64_t cancel_epoch = 0;
    uint32_t in_flight = 0;
    uint32_t live_tokens = 0;
};

struct ResultToken {
    uint64_t owner_id = 0;
    hm_layout_warp_params_t warp_params{};
    std::vector<hm_ocr_layout_region_t> regions;
    std::vector<std::vector<uint8_t>> rectified_bufs;
};

} // namespace

struct hm_layout_engine {
    hm::layout::PPDocLayoutV4Model model;
    hm::layout::ops::ExecPool pool{1};
    hm::layout::PostprocessOptions post_opt{};
    uint32_t max_image_pixels = HM_LAYOUT_DEFAULT_MAX_IMAGE_PIXELS;

    mutable std::mutex mu;
    std::condition_variable cv;
    bool closing = false;
    uint32_t total_in_flight = 0;
    std::unordered_map<uint64_t, OwnerState> owners;
    std::unordered_set<ResultToken *> live_tokens;
};

void hm::layout::interrupt(hm_layout_engine_t *engine, uint64_t owner) {
    std::lock_guard lock(engine->mu);
    auto it = engine->owners.find(owner);
    if (it != engine->owners.end()) ++it->second.cancel_epoch;
}

namespace {

hm_ocr_status_t vtable_detect_page(void *ctx,
                                   uint64_t owner_id,
                                   const uint8_t *rgb,
                                   uint32_t width,
                                   uint32_t height,
                                   uint32_t stride_bytes,
                                   uint32_t timeout_ms,
                                   const hm_ocr_layout_region_t **out_regions,
                                   size_t *out_count,
                                   void **out_token,
                                   char *err,
                                   size_t err_len) noexcept {
    if (!ctx || !rgb || !out_regions || !out_count || !out_token) {
        write_err(err, err_len, "null argument to detect_page");
        return HM_OCR_ERR_INVALID;
    }
    *out_regions = nullptr;
    *out_count = 0;
    *out_token = nullptr;
    if (owner_id == 0) {
        write_err(err, err_len, "owner_id must be non-zero");
        return HM_OCR_ERR_INVALID;
    }

    auto *eng = static_cast<hm_layout_engine_t *>(ctx);
    uint64_t my_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(eng->mu);
        if (eng->closing) {
            write_err(err, err_len, "layout engine is closing");
            return HM_OCR_ERR_CANCELLED;
        }
        try {
            OwnerState &os = eng->owners[owner_id];
            my_epoch = os.cancel_epoch;
            ++os.in_flight;
        } catch (const std::bad_alloc &) {
            write_err(err, err_len, "out of memory registering layout owner");
            return HM_OCR_ERR_OOM;
        }
        ++eng->total_in_flight;
    }

    struct InFlightGuard {
        hm_layout_engine_t *eng;
        uint64_t owner_id;
        ~InFlightGuard() {
            std::lock_guard<std::mutex> lk(eng->mu);
            auto it = eng->owners.find(owner_id);
            if (it != eng->owners.end()) {
                if (it->second.in_flight > 0) --it->second.in_flight;
                if (it->second.in_flight == 0 && it->second.live_tokens == 0) {
                    eng->owners.erase(it);
                }
            }
            if (eng->total_in_flight > 0) --eng->total_in_flight;
            eng->cv.notify_all();
        }
    } guard{eng, owner_id};

    try {
        const auto start = std::chrono::steady_clock::now();
        const bool has_deadline = (timeout_ms > 0);
        const auto deadline = start + std::chrono::milliseconds(timeout_ms);

        auto check_abort = [&]() -> hm_ocr_status_t {
            if (has_deadline && std::chrono::steady_clock::now() >= deadline) {
                return HM_OCR_ERR_TIMEOUT;
            }
            std::lock_guard<std::mutex> lk(eng->mu);
            if (eng->closing) return HM_OCR_ERR_CANCELLED;
            auto it = eng->owners.find(owner_id);
            if (it == eng->owners.end() || it->second.cancel_epoch != my_epoch) {
                return HM_OCR_ERR_CANCELLED;
            }
            return HM_OCR_OK;
        };

        hm_ocr_status_t st = check_abort();
        if (st != HM_OCR_OK) {
            write_err(err, err_len, st == HM_OCR_ERR_TIMEOUT ? "layout detect timed out" : "layout detect cancelled");
            return st;
        }

        std::vector<float> input_chw;
        std::string err_str;
        st = hm::layout::preprocess_rgb8_to_chw_f32(rgb, width, height, stride_bytes,
                                                    eng->max_image_pixels,
                                                    eng->model.config().preproc,
                                                    input_chw, err_str);
        if (st != HM_OCR_OK) {
            scrub_vector(input_chw);
            write_err(err, err_len, err_str);
            return st;
        }

        hm::layout::ForwardOutput fwd;
        st = eng->model.forward(eng->pool, input_chw.data(),
                                eng->model.config().preproc.height,
                                eng->model.config().preproc.width,
                                fwd, check_abort, nullptr, err_str);
        scrub_vector(input_chw);
        if (st != HM_OCR_OK) {
            scrub_vector(fwd.logits);
            scrub_vector(fwd.pred_boxes);
            scrub_vector(fwd.relative_order_logits);
            scrub_vector(fwd.successor_order_logits);
            write_err(err, err_len,
                      err_str.empty()
                          ? (st == HM_OCR_ERR_TIMEOUT ? "layout detect timed out" : "layout detect cancelled")
                          : err_str);
            return st;
        }

        st = check_abort();
        if (st != HM_OCR_OK) {
            scrub_vector(fwd.logits);
            scrub_vector(fwd.pred_boxes);
            scrub_vector(fwd.relative_order_logits);
            scrub_vector(fwd.successor_order_logits);
            write_err(err, err_len, st == HM_OCR_ERR_TIMEOUT ? "layout detect timed out" : "layout detect cancelled");
            return st;
        }

        hm::layout::PostprocessResult post =
            hm::layout::postprocess_layout(fwd, eng->model.config(), eng->post_opt,
                                           rgb, width, height, stride_bytes);
        scrub_vector(fwd.logits);
        scrub_vector(fwd.pred_boxes);
        scrub_vector(fwd.relative_order_logits);
        scrub_vector(fwd.successor_order_logits);

        if (!hm::layout::validate_postprocess_finite(post, err_str)) {
            for (auto &dr : post.regions) scrub_vector(dr.rectified_rgb);
            post.regions.clear();
            scrub_bytes(&post.warp_params, sizeof(post.warp_params));
            write_err(err, err_len, err_str);
            return HM_OCR_ERR_NUMERIC;
        }

        auto tok = std::make_unique<ResultToken>();
        tok->owner_id = owner_id;
        tok->warp_params = post.warp_params;
        tok->regions.reserve(post.regions.size());
        tok->rectified_bufs.reserve(post.regions.size());

        for (auto &dr : post.regions) {
            hm_ocr_layout_region_t reg{};
            // The OCR ABI requires contiguous region indices even for tied query ranks.
            reg.reading_order = static_cast<uint32_t>(tok->regions.size());
            reg.class_id = dr.class_id;
            reg.suggested_task = dr.suggested_task;
            reg.score = dr.score;
            std::memcpy(reg.bbox_xyxy, dr.bbox_xyxy, sizeof(reg.bbox_xyxy));
            std::memcpy(reg.quad_xy, dr.quad_xy, sizeof(reg.quad_xy));
            if (dr.is_rectified && !dr.rectified_rgb.empty()) {
                tok->rectified_bufs.push_back(std::move(dr.rectified_rgb));
                reg.is_rectified = 1u;
                reg.rectified_rgb = tok->rectified_bufs.back().data();
                reg.rectified_width = dr.rectified_width;
                reg.rectified_height = dr.rectified_height;
                reg.rectified_stride = dr.rectified_width * 3u;
            }
            tok->regions.push_back(reg);
        }

        // Atomic publish check under lock: ensure owner was not purged concurrently.
        {
            std::lock_guard<std::mutex> lk(eng->mu);
            auto it = eng->owners.find(owner_id);
            if (eng->closing || it == eng->owners.end() || it->second.cancel_epoch != my_epoch) {
                for (auto &b : tok->rectified_bufs) scrub_vector(b);
                scrub_vector(tok->regions);
                write_err(err, err_len, "layout detect cancelled during publish");
                return HM_OCR_ERR_CANCELLED;
            }
            eng->live_tokens.insert(tok.get());
            ++it->second.live_tokens;
            ResultToken *raw = tok.release();
            *out_regions = raw->regions.empty() ? nullptr : raw->regions.data();
            *out_count = raw->regions.size();
            *out_token = raw;
        }
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        write_err(err, err_len, "out of memory in layout detect_page");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &ex) {
        write_err(err, err_len, ex.what());
        return HM_OCR_ERR_LAYOUT;
    } catch (...) {
        write_err(err, err_len, "unknown exception in layout detect_page");
        return HM_OCR_ERR_LAYOUT;
    }
}

void vtable_release_regions(void *ctx, void *token) noexcept {
    if (!ctx || !token) return;
    auto *eng = static_cast<hm_layout_engine_t *>(ctx);
    auto *tok = static_cast<ResultToken *>(token);
    bool owned = false;
    {
        std::lock_guard<std::mutex> lk(eng->mu);
        auto it = eng->live_tokens.find(tok);
        if (it != eng->live_tokens.end()) {
            eng->live_tokens.erase(it);
            owned = true;
            auto oit = eng->owners.find(tok->owner_id);
            if (oit != eng->owners.end() && oit->second.live_tokens > 0) {
                --oit->second.live_tokens;
                if (oit->second.in_flight == 0 && oit->second.live_tokens == 0) {
                    eng->owners.erase(oit);
                }
            }
        }
    }
    if (!owned) return;
    for (auto &buf : tok->rectified_bufs) scrub_vector(buf);
    scrub_vector(tok->regions);
    scrub_bytes(&tok->warp_params, sizeof(tok->warp_params));
    delete tok;
}

hm_ocr_status_t vtable_purge_owner(void *ctx,
                                   uint64_t owner_id,
                                   char *err,
                                   size_t err_len) noexcept {
    if (!ctx || owner_id == 0) {
        write_err(err, err_len, "invalid ctx or owner_id == 0 in purge_owner");
        return HM_OCR_ERR_INVALID;
    }
    auto *eng = static_cast<hm_layout_engine_t *>(ctx);
    try {
        std::unique_lock<std::mutex> lk(eng->mu);
        OwnerState &os = eng->owners[owner_id];
        ++os.cancel_epoch;

        const bool drained = eng->cv.wait_for(lk, std::chrono::seconds(10), [&]() {
            auto it = eng->owners.find(owner_id);
            return it == eng->owners.end() || it->second.in_flight == 0;
        });
        if (!drained) {
            write_err(err, err_len, "timed out waiting for owner layout calls to drain");
            return HM_OCR_ERR_PURGE;
        }

        // Scrub any live tokens belonging to owner_id in place (memory-safe until caller releases).
        for (ResultToken *tok : eng->live_tokens) {
            if (tok->owner_id != owner_id) continue;
            for (auto &buf : tok->rectified_bufs) {
                if (!buf.empty()) scrub_bytes(buf.data(), buf.size());
            }
            if (!tok->regions.empty()) {
                scrub_bytes(tok->regions.data(), tok->regions.size() * sizeof(hm_ocr_layout_region_t));
            }
            scrub_bytes(&tok->warp_params, sizeof(tok->warp_params));
        }

        auto it = eng->owners.find(owner_id);
        if (it != eng->owners.end() && it->second.live_tokens == 0) {
            eng->owners.erase(it);
        }
        lk.unlock();
        hm::ocr_pool::scrub_all_thread_pools();
        return HM_OCR_OK;
    } catch (...) {
        write_err(err, err_len, "unexpected failure in layout purge_owner");
        return HM_OCR_ERR_PURGE;
    }
}

} // namespace

extern "C" {

HM_OCR_API void hm_layout_config_init(hm_layout_config_t *cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->abi_version = HM_LAYOUT_ABI_VERSION;
    cfg->struct_size = sizeof(hm_layout_config_t);
    cfg->threads = 1u;
    cfg->score_threshold = 0.3f;
    cfg->enable_nms = 1u;
    cfg->enable_merge_bboxes = 1u;
    cfg->enable_filter_overlap = 1u;
    cfg->enable_large_image_filter = 1u;
    cfg->enable_deform_rectify = 0u;
    cfg->use_chart_recognition = 0u;
    cfg->use_seal_recognition = 0u;
    cfg->deform_conf_thresh = 0.9f;
    cfg->deform_min_roll = 2.0f;
    cfg->deform_min_shear = 2.0f;
    cfg->deform_min_keystone = 2.0f;
    cfg->unclip_ratio_w = 1.0f;
    cfg->unclip_ratio_h = 1.0f;
    cfg->max_image_pixels = HM_LAYOUT_DEFAULT_MAX_IMAGE_PIXELS;
    cfg->flags = HM_LAYOUT_FLAG_NONE;
}

HM_OCR_API const char *hm_layout_class_name(uint32_t class_id) {
    return hm::layout::canonical_class_name(class_id);
}

HM_OCR_API hm_ocr_task_t hm_layout_suggested_task(uint32_t class_id,
                                                  uint8_t use_chart,
                                                  uint8_t use_seal) {
    if (class_id == 21u) return HM_OCR_TASK_TABLE;
    if (class_id == 5u || class_id == 15u) return HM_OCR_TASK_FORMULA;
    if (class_id == 3u && use_chart) return HM_OCR_TASK_CHART;
    if (class_id == 20u && use_seal) return HM_OCR_TASK_SEAL;
    return HM_OCR_TASK_OCR;
}

HM_OCR_API hm_ocr_status_t hm_layout_validate_model(const char *model_dir,
                                                    hm_layout_model_info_t *info,
                                                    char *err,
                                                    size_t err_len) {
    if (!model_dir || model_dir[0] == '\0') {
        write_err(err, err_len, "model_dir is null or empty");
        return HM_OCR_ERR_INVALID;
    }
    try {
        hm::layout::PPDocLayoutV4Model m;
        std::string err_str;
        hm_ocr_status_t st = m.load(model_dir, true, err_str, false);
        if (st != HM_OCR_OK) {
            write_err(err, err_len, err_str);
            return st;
        }
        if (info) *info = m.info();
        m.close();
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        write_err(err, err_len, "out of memory validating layout model");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &ex) {
        write_err(err, err_len, ex.what());
        return HM_OCR_ERR_MODEL;
    } catch (...) {
        write_err(err, err_len, "unknown error validating layout model");
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API hm_ocr_status_t hm_layout_open(const hm_layout_config_t *cfg,
                                          hm_layout_engine_t **out,
                                          char *err,
                                          size_t err_len) {
    if (!cfg || !out) {
        write_err(err, err_len, "null cfg or out pointer");
        return HM_OCR_ERR_INVALID;
    }
    *out = nullptr;
    if (cfg->abi_version != HM_LAYOUT_ABI_VERSION || cfg->struct_size != sizeof(hm_layout_config_t)) {
        write_err(err, err_len, "hm_layout_config_t abi_version or struct_size mismatch");
        return HM_OCR_ERR_INVALID;
    }
    if (!cfg->model_dir || cfg->model_dir[0] == '\0') {
        write_err(err, err_len, "model_dir is null or empty");
        return HM_OCR_ERR_INVALID;
    }
    const uint32_t known_flags = HM_LAYOUT_FLAG_SKIP_WEIGHT_FINITE_CHECK;
    if ((cfg->flags & ~known_flags) != 0u) {
        write_err(err, err_len, "unsupported hm_layout_config_t flags");
        return HM_OCR_ERR_UNSUPPORTED;
    }
    if (cfg->threads > hm::ocr_pool::BoundedSpinBarrier::kMaxParticipants) {
        write_err(err, err_len, "threads exceeds maximum (256)");
        return HM_OCR_ERR_INVALID;
    }
    if (!std::isfinite(cfg->score_threshold) || cfg->score_threshold >= 1.0f ||
        !std::isfinite(cfg->deform_conf_thresh) || cfg->deform_conf_thresh > 1.0f ||
        !std::isfinite(cfg->deform_min_roll) || !std::isfinite(cfg->deform_min_shear) ||
        !std::isfinite(cfg->deform_min_keystone) ||
        !std::isfinite(cfg->unclip_ratio_w) || !std::isfinite(cfg->unclip_ratio_h)) {
        write_err(err, err_len, "non-finite or out-of-range float field in hm_layout_config_t");
        return HM_OCR_ERR_INVALID;
    }

    try {
        auto eng = std::make_unique<hm_layout_engine_t>();
        std::string err_str;
        const bool check_finite = (cfg->flags & HM_LAYOUT_FLAG_SKIP_WEIGHT_FINITE_CHECK) == 0u;
        hm_ocr_status_t st = eng->model.load(cfg->model_dir, check_finite, err_str);
        if (st != HM_OCR_OK) {
            write_err(err, err_len, err_str);
            return st;
        }
        eng->pool = hm::layout::ops::ExecPool(cfg->threads == 0 ? 1u : cfg->threads);
        eng->max_image_pixels = cfg->max_image_pixels == 0 ? HM_LAYOUT_DEFAULT_MAX_IMAGE_PIXELS : cfg->max_image_pixels;
        eng->post_opt.score_threshold = cfg->score_threshold > 0.0f ? cfg->score_threshold : 0.3f;
        eng->post_opt.enable_nms = cfg->enable_nms != 0u;
        eng->post_opt.enable_merge_bboxes = cfg->enable_merge_bboxes != 0u;
        eng->post_opt.enable_filter_overlap = cfg->enable_filter_overlap != 0u;
        eng->post_opt.enable_large_image_filter = cfg->enable_large_image_filter != 0u;
        eng->post_opt.enable_deform_rectify = cfg->enable_deform_rectify != 0u;
        eng->post_opt.use_chart_recognition = cfg->use_chart_recognition != 0u;
        eng->post_opt.use_seal_recognition = cfg->use_seal_recognition != 0u;
        eng->post_opt.deform_conf_thresh = cfg->deform_conf_thresh > 0.0f ? cfg->deform_conf_thresh : 0.9f;
        eng->post_opt.deform_min_roll = cfg->deform_min_roll > 0.0f ? cfg->deform_min_roll : 2.0f;
        eng->post_opt.deform_min_shear = cfg->deform_min_shear > 0.0f ? cfg->deform_min_shear : 2.0f;
        eng->post_opt.deform_min_keystone = cfg->deform_min_keystone > 0.0f ? cfg->deform_min_keystone : 2.0f;
        eng->post_opt.unclip_ratio_w = cfg->unclip_ratio_w > 0.0f ? cfg->unclip_ratio_w : 1.0f;
        eng->post_opt.unclip_ratio_h = cfg->unclip_ratio_h > 0.0f ? cfg->unclip_ratio_h : 1.0f;

        *out = eng.release();
        return HM_OCR_OK;
    } catch (const std::bad_alloc &) {
        write_err(err, err_len, "out of memory opening layout engine");
        return HM_OCR_ERR_OOM;
    } catch (const std::exception &ex) {
        write_err(err, err_len, ex.what());
        return HM_OCR_ERR_MODEL;
    } catch (...) {
        write_err(err, err_len, "unknown error opening layout engine");
        return HM_OCR_ERR_MODEL;
    }
}

HM_OCR_API void hm_layout_close(hm_layout_engine_t *engine) {
    if (!engine) return;
    {
        std::unique_lock<std::mutex> lk(engine->mu);
        engine->closing = true;
        for (auto &kv : engine->owners) ++kv.second.cancel_epoch;
        engine->cv.wait(lk, [&]() { return engine->total_in_flight == 0; });
        for (ResultToken *tok : engine->live_tokens) {
            for (auto &buf : tok->rectified_bufs) scrub_vector(buf);
            scrub_vector(tok->regions);
            scrub_bytes(&tok->warp_params, sizeof(tok->warp_params));
            delete tok;
        }
        engine->live_tokens.clear();
        engine->owners.clear();
    }
    engine->model.close();
    hm::ocr_pool::scrub_all_thread_pools();
    delete engine;
}

HM_OCR_API hm_ocr_status_t hm_layout_model_info(const hm_layout_engine_t *engine,
                                                hm_layout_model_info_t *out) {
    if (!engine || !out) return HM_OCR_ERR_INVALID;
    *out = engine->model.info();
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_layout_fill_vtable(hm_layout_engine_t *engine,
                                                 hm_ocr_layout_vtable_t *out_vtable) {
    if (!engine || !out_vtable) return HM_OCR_ERR_INVALID;
    std::memset(out_vtable, 0, sizeof(*out_vtable));
    out_vtable->abi_version = HM_OCR_ABI_VERSION;
    out_vtable->struct_size = sizeof(hm_ocr_layout_vtable_t);
    out_vtable->ctx = engine;
    out_vtable->detect_page = &vtable_detect_page;
    out_vtable->release_regions = &vtable_release_regions;
    out_vtable->purge_owner = &vtable_purge_owner;
    return HM_OCR_OK;
}

HM_OCR_API hm_ocr_status_t hm_layout_token_warp_params(const hm_layout_engine_t *engine,
                                                       const void *token,
                                                       hm_layout_warp_params_t *out) {
    if (!engine || !token || !out) return HM_OCR_ERR_INVALID;
    std::lock_guard<std::mutex> lk(engine->mu);
    auto *tok = static_cast<ResultToken *>(const_cast<void *>(token));
    if (engine->live_tokens.find(tok) == engine->live_tokens.end()) {
        return HM_OCR_ERR_INVALID;
    }
    *out = tok->warp_params;
    return HM_OCR_OK;
}

} // extern "C"
