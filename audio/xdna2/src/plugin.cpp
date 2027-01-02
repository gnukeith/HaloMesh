#include "bucket_plan.hpp"
#include "ctc_spec.hpp"
#include "halomesh_audio_xdna2_abi.h"
#include "runtime.hpp"
#include "tokenizer.hpp"
#include "weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace hm::audio::xdna2 {

namespace {

constexpr uint32_t kMaxBatchSize = 16u;
constexpr uint32_t kMaxVerifyK = 8u;
constexpr uint32_t kDefaultMaxDecoderTokens = 512u;
constexpr uint32_t kHardMaxDecoderTokens = 4096u;

constexpr uint64_t kPluginCaps =
    HM_AUDIO_CAP_V2 | HM_AUDIO_CAP_ZERO_COPY_BO | HM_AUDIO_CAP_SESSIONS |
    HM_AUDIO_CAP_BATCH_DECODE | HM_AUDIO_CAP_CTC_SPEC_K8 | HM_AUDIO_CAP_NATIVE_BF16 |
    HM_AUDIO_CAP_POWER_PACING;

void set_err(char *err, size_t n, const std::string &msg) {
    if (!err || n == 0) return;
    const size_t c = std::min(msg.size(), n - 1);
    std::memcpy(err, msg.data(), c);
    err[c] = '\0';
}

void clear_err(char *err, size_t n) {
    if (err && n > 0) err[0] = '\0';
}

struct SessionState {
    uint64_t id = 0;
    uint32_t node_id = 0;
    uint32_t transcript_mode = HM_AUDIO_VERBATIM;
    uint32_t max_decoder_tokens = kDefaultMaxDecoderTokens;
    std::string language;
    std::vector<uint32_t> prompt_ids;
    CtcSpecSession ctc_spec;
    uint32_t expected_chunk_seq = 0;
    uint32_t kv_len = 0;
    bool has_chunk = false;
    bool cancelled = false;
};

struct PluginContext {
    std::mutex mu;
    std::string model_dir;
    std::string aot_dir;
    PrecisionMode precision = PrecisionMode::PureBf16MacElem64;
    WeightAuditSummary weights_summary{};
    WeightBoLayout bo_layout{};
    CohereTokenizer tokenizer;
    AotManifest aot_manifest{};
    DramPacer pacer;
    AmdxdnaDevice device;
    XrtAotExecutor executor;
    uint32_t local_node_id = 0;
    uint64_t next_session_id = 1;
    std::unordered_map<uint64_t, SessionState> sessions;
};

bool parse_env_u32(const char *name, uint32_t &out, std::string &err) {
    const char *raw = std::getenv(name);
    if (!raw || !*raw) return true;
    char *end = nullptr;
    const unsigned long v = std::strtoul(raw, &end, 10);
    if (!end || *end != '\0' || v > 0xfffffffful) {
        err = std::string("invalid integer env ") + name;
        return false;
    }
    out = uint32_t(v);
    return true;
}

bool parse_env_double(const char *name, double &out, double min_val, double max_val,
                      std::string &err) {
    const char *raw = std::getenv(name);
    if (!raw || !*raw) return true;
    char *end = nullptr;
    const double v = std::strtod(raw, &end);
    if (!end || *end != '\0' || !std::isfinite(v) || v < min_val || v > max_val) {
        err = std::string("invalid floating-point env ") + name;
        return false;
    }
    out = v;
    return true;
}

hm_audio_status_t xdna2_load(const char *model_dir, void **ctx_out, char *err, size_t err_len) {
    try {
        if (!model_dir || !*model_dir || !ctx_out) {
            set_err(err, err_len, "xdna2 load: model_dir and ctx_out required");
            return HM_AUDIO_ERR_INVALID;
        }
        *ctx_out = nullptr;

        std::string e;
        PrecisionMode precision = PrecisionMode::PureBf16MacElem64;
        if (!parse_precision_mode(std::getenv("HALOMESH_AUDIO_PRECISION"), precision, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        auto *ctx = new (std::nothrow) PluginContext();
        if (!ctx) {
            set_err(err, err_len, "xdna2 load: out of memory");
            return HM_AUDIO_ERR_BACKEND;
        }
        ctx->model_dir = model_dir;
        ctx->precision = precision;

        PacingPolicy policy{};
        if (!parse_env_double("HALOMESH_AUDIO_DRAM_CAP_GBS", policy.dram_cap_gbs_when_gpu_active,
                              0.25, 24.36, e) ||
            !parse_env_u32("HALOMESH_AUDIO_NODE_ID", ctx->local_node_id, e)) {
            delete ctx;
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }
        ctx->pacer.set_policy(policy);

        // 1. Strict read-only full 939-tensor BF16 checkpoint validation.
        if (!validate_full_checkpoint(ctx->model_dir, ctx->weights_summary, nullptr, e)) {
            delete ctx;
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_WEIGHTS;
        }
        if (!plan_weight_bos(ctx->weights_summary, true, kDefaultPinnedRamBudgetBytes,
                             ctx->bo_layout, e)) {
            delete ctx;
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_WEIGHTS;
        }

        // 2. Load Cohere tokenizer + alignment_tokenizer (ctc_to_dec[14965]).
        if (!ctx->tokenizer.load(ctx->model_dir, e)) {
            delete ctx;
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_MODEL;
        }

        // 3. Require live XDNA 2 char device + firmware >= 1.1.0.0 + AIE2p metadata.
        const char *dev_path = std::getenv("HALOMESH_AUDIO_DEVICE");
        hm_audio_status_t st =
            ctx->device.open(dev_path, default_linux_syscall_ops(), e);
        if (st != HM_AUDIO_OK) {
            delete ctx;
            set_err(err, err_len, e);
            return st;
        }

        // 4. Require pinned AOT pure-BF16 xclbin/switches manifest + XRT 2.25.0 runtime.
        const char *aot_env = std::getenv("HALOMESH_AUDIO_XDNA2_AOT_DIR");
        ctx->aot_dir = (aot_env && *aot_env) ? aot_env : "";
        if (!load_and_verify_aot_manifest(ctx->aot_dir, ctx->aot_manifest, e)) {
            delete ctx;
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        st = ctx->executor.initialize(ctx->aot_dir, ctx->aot_manifest, e);
        if (st != HM_AUDIO_OK) {
            delete ctx;
            set_err(err, err_len, e);
            return st;
        }

        clear_err(err, err_len);
        *ctx_out = ctx;
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 load exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 load unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

void xdna2_unload(void *raw_ctx) {
    if (!raw_ctx) return;
    auto *ctx = static_cast<PluginContext *>(raw_ctx);
    ctx->executor.shutdown();
    ctx->device.close();
    delete ctx;
}

hm_audio_status_t xdna2_transcribe_features(void *raw_ctx, const float *log_mel, int frames,
                                            const uint8_t *frame_mask, int num_mels,
                                            const char *language, int transcript_mode,
                                            char *out_text, size_t out_text_cap, char *err,
                                            size_t err_len) {
    try {
        if (!raw_ctx || !log_mel || !frame_mask || !out_text || out_text_cap == 0) {
            set_err(err, err_len, "xdna2 transcribe_features: invalid null arguments");
            return HM_AUDIO_ERR_INVALID;
        }
        if (num_mels != HM_AUDIO_MEL_BINS || frames < int(kMinMelFrames) ||
            frames > int(kMaxMelFrames)) {
            set_err(err, err_len, "xdna2 transcribe_features: invalid mel feature shape");
            return HM_AUDIO_ERR_INVALID;
        }

        uint32_t valid_frames = 0;
        bool saw_zero = false;
        for (int t = 0; t < frames; ++t) {
            const uint8_t m = frame_mask[t];
            if (m != 0 && m != 1) {
                set_err(err, err_len, "xdna2 transcribe_features: frame_mask must be 0 or 1");
                return HM_AUDIO_ERR_INVALID;
            }
            if (m == 1) {
                if (saw_zero) {
                    set_err(err, err_len, "xdna2 transcribe_features: non-contiguous frame_mask");
                    return HM_AUDIO_ERR_INVALID;
                }
                ++valid_frames;
            } else {
                saw_zero = true;
            }
        }
        if (valid_frames == 0 || valid_frames >= uint32_t(frames)) {
            set_err(err, err_len, "xdna2 transcribe_features: bad valid_frames count");
            return HM_AUDIO_ERR_INVALID;
        }
        for (uint32_t t = 0; t < valid_frames; ++t) {
            const float *row = log_mel + size_t(t) * HM_AUDIO_MEL_BINS;
            for (int m = 0; m < HM_AUDIO_MEL_BINS; ++m) {
                if (!std::isfinite(row[m])) {
                    set_err(err, err_len, "xdna2 transcribe_features: non-finite mel value");
                    return HM_AUDIO_ERR_INVALID;
                }
            }
        }

        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);

        std::string e;
        std::array<uint32_t, 6> prompt{};
        if (!ctx->tokenizer.build_prompt_ids(language, transcript_mode, prompt, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }
        BucketSelection sel{};
        if (!select_bucket(uint32_t(frames), valid_frames, 32u, sel, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        // Dispatch strictly to XDNA 2 AOT executor (zero CPU/GPU fallback).
        const hm_audio_status_t st = ctx->executor.run_encoder_bucket(sel, 0, 0, true, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        set_err(err, err_len, XrtAotExecutor::missing_toolchain_diagnostic());
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 transcribe_features exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 transcribe_features unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_query_caps(void *, uint64_t *caps, uint32_t *max_batch,
                                   uint32_t *max_verify_k, uint64_t *sram_bytes, char *err,
                                   size_t err_len) {
    if (!caps || !max_batch || !max_verify_k || !sram_bytes) {
        set_err(err, err_len, "xdna2 query_caps: output pointers required");
        return HM_AUDIO_ERR_INVALID;
    }
    *caps = kPluginCaps;
    *max_batch = kMaxBatchSize;
    *max_verify_k = kMaxVerifyK;
    *sram_bytes = kMemTileTotalBytes;
    clear_err(err, err_len);
    return HM_AUDIO_OK;
}

hm_audio_status_t xdna2_probe_health(void *raw_ctx, uint32_t *fw_major, uint32_t *fw_minor,
                                     uint32_t *fatal_error_type, char *err, size_t err_len) {
    try {
        if (!raw_ctx || !fw_major || !fw_minor || !fatal_error_type) {
            set_err(err, err_len, "xdna2 probe_health: invalid arguments");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);
        std::string e;
        const hm_audio_status_t st =
            ctx->device.probe_health(*fw_major, *fw_minor, *fatal_error_type, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 probe_health exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 probe_health unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_set_power_mode(void *raw_ctx, uint32_t power_mode, uint32_t active_cols,
                                       char *err, size_t err_len) {
    try {
        if (!raw_ctx) {
            set_err(err, err_len, "xdna2 set_power_mode: null context");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);
        std::string e;
        const hm_audio_status_t st =
            ctx->device.set_power_mode(power_mode, active_cols, ctx->pacer, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 set_power_mode exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 set_power_mode unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_bo_create(void *raw_ctx, uint64_t size, uint32_t kind, uint32_t flags,
                                  uint64_t *out_handle, void **out_map_ptr, char *err,
                                  size_t err_len) {
    try {
        if (!raw_ctx || !out_handle) {
            set_err(err, err_len, "xdna2 bo_create: invalid arguments");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);
        std::string e;
        const hm_audio_status_t st =
            ctx->device.bo_create(size, kind, flags, *out_handle, out_map_ptr, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 bo_create exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 bo_create unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_bo_destroy(void *raw_ctx, uint64_t handle, char *err, size_t err_len) {
    try {
        if (!raw_ctx) {
            set_err(err, err_len, "xdna2 bo_destroy: null context");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);
        std::string e;
        const hm_audio_status_t st = ctx->device.bo_destroy(handle, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 bo_destroy exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 bo_destroy unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_bo_sync(void *raw_ctx, uint64_t handle, uint32_t sync_dir, uint64_t offset,
                                uint64_t size, char *err, size_t err_len) {
    try {
        if (!raw_ctx) {
            set_err(err, err_len, "xdna2 bo_sync: null context");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);
        std::string e;
        const hm_audio_status_t st = ctx->device.bo_sync(handle, sync_dir, offset, size, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 bo_sync exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 bo_sync unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_session_open(void *raw_ctx, const hm_audio_session_cfg_t *cfg,
                                     uint64_t *out_session, char *err, size_t err_len) {
    try {
        if (!raw_ctx || !cfg || !out_session) {
            set_err(err, err_len, "xdna2 session_open: invalid arguments");
            return HM_AUDIO_ERR_INVALID;
        }
        *out_session = 0;
        if (cfg->struct_size < sizeof(hm_audio_session_cfg_t)) {
            set_err(err, err_len, "xdna2 session_open: struct_size too small");
            return HM_AUDIO_ERR_INVALID;
        }
        if (cfg->node_endpoint && *cfg->node_endpoint) {
            set_err(err, err_len,
                    "xdna2 session_open: local NPU plugin refuses remote node_endpoint (use "
                    "non-PFC TCP/mTLS remote proxy)");
            return HM_AUDIO_ERR_UNSUPPORTED;
        }
        if (cfg->max_decoder_tokens > kHardMaxDecoderTokens) {
            set_err(err, err_len, "xdna2 session_open: max_decoder_tokens exceeds 4096");
            return HM_AUDIO_ERR_INVALID;
        }

        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);

        if (cfg->node_id != ctx->local_node_id) {
            set_err(err, err_len,
                    "xdna2 session_open: sticky node_id mismatch (requested " +
                        std::to_string(cfg->node_id) + ", local " +
                        std::to_string(ctx->local_node_id) + ")");
            return HM_AUDIO_ERR_INVALID;
        }

        SessionState s;
        s.id = ctx->next_session_id++;
        s.node_id = cfg->node_id;
        s.transcript_mode = cfg->transcript_mode;
        s.max_decoder_tokens =
            (cfg->max_decoder_tokens == 0u) ? kDefaultMaxDecoderTokens : cfg->max_decoder_tokens;
        if (cfg->language && *cfg->language) s.language = cfg->language;

        std::string e;
        if (cfg->prompt_token_ids && cfg->n_prompt_tokens > 0) {
            if (cfg->n_prompt_tokens > 32u) {
                set_err(err, err_len, "xdna2 session_open: n_prompt_tokens exceeds 32");
                return HM_AUDIO_ERR_INVALID;
            }
            for (uint32_t i = 0; i < cfg->n_prompt_tokens; ++i) {
                if (cfg->prompt_token_ids[i] >= kDecoderVocabSize) {
                    set_err(err, err_len, "xdna2 session_open: prompt token out of vocab range");
                    return HM_AUDIO_ERR_INVALID;
                }
            }
            s.prompt_ids.assign(cfg->prompt_token_ids,
                                cfg->prompt_token_ids + cfg->n_prompt_tokens);
        } else {
            std::array<uint32_t, 6> prompt{};
            if (!ctx->tokenizer.build_prompt_ids(cfg->language, int(cfg->transcript_mode), prompt,
                                                 e)) {
                set_err(err, err_len, e);
                return HM_AUDIO_ERR_INVALID;
            }
            s.prompt_ids.assign(prompt.begin(), prompt.end());
        }

        CtcSpecConfig scfg{};
        scfg.k_verify = kDefaultCtcVerifyK;
        scfg.pnc_enabled = true;
        scfg.english_cap_i = (s.language.empty() || s.language == "en");
        s.ctc_spec = CtcSpecSession(scfg);

        const uint64_t sid = s.id;
        ctx->sessions.emplace(sid, std::move(s));
        *out_session = sid;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 session_open exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 session_open unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_session_push_chunk(void *raw_ctx, uint64_t session_id,
                                           uint64_t mel_bo_handle, uint64_t mel_offset,
                                           uint32_t frames, uint32_t valid_frames,
                                           uint32_t chunk_seq, uint32_t flags,
                                           hm_audio_fence_t *fence, char *err, size_t err_len) {
    try {
        (void)flags;
        if (!raw_ctx) {
            set_err(err, err_len, "xdna2 session_push_chunk: null context");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);

        const auto sit = ctx->sessions.find(session_id);
        if (sit == ctx->sessions.end()) {
            set_err(err, err_len, "xdna2 session_push_chunk: unknown session");
            return HM_AUDIO_ERR_INVALID;
        }
        if (sit->second.cancelled) {
            set_err(err, err_len, "xdna2 session_push_chunk: session already cancelled");
            return HM_AUDIO_ERR_INVALID;
        }
        if (chunk_seq != sit->second.expected_chunk_seq) {
            set_err(err, err_len, "xdna2 session_push_chunk: non-monotonic chunk_seq");
            return HM_AUDIO_ERR_INVALID;
        }

        std::string e;
        BucketSelection sel{};
        if (!select_bucket(frames, valid_frames, 32u, sel, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        const BoRecord *bo = ctx->device.find_bo(mel_bo_handle);
        if (!bo) {
            set_err(err, err_len, "xdna2 session_push_chunk: unknown mel BO handle");
            return HM_AUDIO_ERR_INVALID;
        }
        const uint64_t elem_bytes = (bo->kind == HM_AUDIO_BO_KIND_MEL_F32) ? 4ull : 2ull;
        const uint64_t mel_bytes = uint64_t(frames) * kMelBins * elem_bytes;
        if (!validate_bo_sync_args(bo->requested_size, HM_AUDIO_BO_SYNC_TO_DEVICE, mel_offset,
                                   mel_bytes, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        if (fence) {
            fence->fd = -1;
            fence->flags = 0;
        }
        const hm_audio_status_t st =
            ctx->executor.run_encoder_bucket(sel, bo->xdna_addr, mel_offset, true, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        ++sit->second.expected_chunk_seq;
        sit->second.has_chunk = true;
        sit->second.kv_len = uint32_t(sit->second.prompt_ids.size());
        sit->second.ctc_spec.reset();
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 session_push_chunk exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 session_push_chunk unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_session_decode_batch(void *raw_ctx, hm_audio_decode_item_t *items,
                                             uint32_t n_items, uint32_t flags,
                                             hm_audio_fence_t *fence, char *err, size_t err_len) {
    try {
        (void)flags;
        if (!raw_ctx || !items || n_items == 0 || n_items > kMaxBatchSize) {
            set_err(err, err_len, "xdna2 session_decode_batch: invalid batch arguments");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);

        uint32_t max_k = 1u;
        for (uint32_t i = 0; i < n_items; ++i) {
            const auto sit = ctx->sessions.find(items[i].session);
            if (sit == ctx->sessions.end() || sit->second.cancelled || !sit->second.has_chunk) {
                set_err(err, err_len,
                        "xdna2 session_decode_batch: inactive or unprimed session at item " +
                            std::to_string(i));
                return HM_AUDIO_ERR_INVALID;
            }
            if (items[i].mode == HM_AUDIO_DECODE_VERIFY) {
                if (!items[i].input_tokens || items[i].n_input == 0 ||
                    items[i].n_input >= kMaxVerifyK) {
                    set_err(err, err_len,
                            "xdna2 session_decode_batch: VERIFY requires 1..7 draft tokens");
                    return HM_AUDIO_ERR_INVALID;
                }
                max_k = std::max(max_k, items[i].n_input + 1u);
            } else if (items[i].mode != HM_AUDIO_DECODE_GREEDY) {
                set_err(err, err_len, "xdna2 session_decode_batch: invalid decode mode");
                return HM_AUDIO_ERR_INVALID;
            }
        }

        if (fence) {
            fence->fd = -1;
            fence->flags = 0;
        }
        std::string e;
        const hm_audio_status_t st = ctx->executor.run_decoder_verify(n_items, max_k, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 session_decode_batch exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 session_decode_batch unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_fence_wait(void *raw_ctx, hm_audio_fence_t *fence, uint32_t timeout_ms,
                                   hm_audio_status_t *op_status, char *err, size_t err_len) {
    (void)timeout_ms;
    if (!raw_ctx || !fence || !op_status) {
        set_err(err, err_len, "xdna2 fence_wait: invalid arguments");
        return HM_AUDIO_ERR_INVALID;
    }
    if (fence->fd < 0) {
        *op_status = HM_AUDIO_OK;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    }
    set_err(err, err_len, "xdna2 fence_wait: async sync_file wait requires active XRT runlist");
    *op_status = HM_AUDIO_ERR_NPU_UNAVAILABLE;
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
}

hm_audio_status_t xdna2_session_cancel(void *raw_ctx, uint64_t session_id, char *err,
                                       size_t err_len) {
    try {
        if (!raw_ctx) {
            set_err(err, err_len, "xdna2 session_cancel: null context");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);
        const auto sit = ctx->sessions.find(session_id);
        if (sit == ctx->sessions.end()) {
            set_err(err, err_len, "xdna2 session_cancel: unknown session");
            return HM_AUDIO_ERR_INVALID;
        }
        sit->second.cancelled = true;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 session_cancel exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 session_cancel unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_session_close(void *raw_ctx, uint64_t session_id, char *err,
                                      size_t err_len) {
    try {
        if (!raw_ctx) {
            set_err(err, err_len, "xdna2 session_close: null context");
            return HM_AUDIO_ERR_INVALID;
        }
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);
        const auto sit = ctx->sessions.find(session_id);
        if (sit == ctx->sessions.end()) {
            set_err(err, err_len, "xdna2 session_close: unknown session");
            return HM_AUDIO_ERR_INVALID;
        }
        ctx->sessions.erase(sit);
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (const std::exception &ex) {
        set_err(err, err_len, std::string("xdna2 session_close exception: ") + ex.what());
        return HM_AUDIO_ERR_BACKEND;
    } catch (...) {
        set_err(err, err_len, "xdna2 session_close unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

} // namespace

} // namespace hm::audio::xdna2

extern "C" HM_AUDIO_API const hm_audio_npu_vtable_t hm_audio_xdna2_backend = {
    HM_AUDIO_ABI_VERSION,
    hm::audio::xdna2::xdna2_load,
    hm::audio::xdna2::xdna2_unload,
    hm::audio::xdna2::xdna2_transcribe_features,
};

extern "C" HM_AUDIO_API const hm_audio_npu_vtable_v2_t hm_audio_xdna2_backend_v2 = {
    HM_AUDIO_ABI_VERSION_V2,
    uint32_t(sizeof(hm_audio_npu_vtable_v2_t)),
    hm::audio::xdna2::xdna2_load,
    hm::audio::xdna2::xdna2_unload,
    hm::audio::xdna2::xdna2_transcribe_features,
    hm::audio::xdna2::xdna2_query_caps,
    hm::audio::xdna2::xdna2_probe_health,
    hm::audio::xdna2::xdna2_set_power_mode,
    hm::audio::xdna2::xdna2_bo_create,
    hm::audio::xdna2::xdna2_bo_destroy,
    hm::audio::xdna2::xdna2_bo_sync,
    hm::audio::xdna2::xdna2_session_open,
    hm::audio::xdna2::xdna2_session_push_chunk,
    hm::audio::xdna2::xdna2_session_decode_batch,
    hm::audio::xdna2::xdna2_fence_wait,
    hm::audio::xdna2::xdna2_session_cancel,
    hm::audio::xdna2::xdna2_session_close,
    nullptr,
};
