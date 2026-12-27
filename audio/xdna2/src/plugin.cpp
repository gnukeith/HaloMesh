#include "session.hpp"
#include "dpm.hpp"
#include "halomesh_audio_shared_context_abi.h"
#ifdef HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE
#include "graph_resident.hpp"
#include <atomic>
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <unordered_map>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace hm::audio::xdna2 {

#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE) && defined(HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK)
namespace resident_dev_test {
using HostFactory = std::unique_ptr<XrtHostApi> (*)();
}
#endif

namespace {

constexpr uint32_t kMaxBatchSize = 16u;
constexpr uint32_t kMaxVerifyK = 8u;
constexpr uint32_t kDefaultMaxDecoderTokens = 512u;
constexpr uint32_t kHardMaxDecoderTokens = 4096u;

constexpr uint64_t kPluginCaps =
    HM_AUDIO_CAP_V2 | HM_AUDIO_CAP_ZERO_COPY_BO | HM_AUDIO_CAP_SESSIONS |
    HM_AUDIO_CAP_CTC_SPEC_K8 | HM_AUDIO_CAP_NATIVE_BF16 |
    HM_AUDIO_CAP_POWER_PACING;

void set_err(char *err, size_t n, std::string_view msg) {
    if (!err || n == 0) return;
    const size_t c = std::min(msg.size(), n - 1);
    std::memcpy(err, msg.data(), c);
    err[c] = '\0';
}

void clear_err(char *err, size_t n) {
    if (err && n > 0) err[0] = '\0';
}

bool parse_env_u32(const char *name, uint32_t &out, std::string &err) {
    const char *raw = std::getenv(name);
    if (!raw) return true;
    const char *end = raw + std::strlen(raw);
    auto result = std::from_chars(raw, end, out);
    if (result.ec != std::errc{} || result.ptr != end) {
        err = std::string("invalid integer env ") + name;
        return false;
    }
    return true;
}

bool parse_pacing(PacingPolicy &policy, OperationLimits &limits, std::string &err) {
    if (const char *raw = std::getenv("HALOMESH_AUDIO_DRAM_CAP_GBS")) {
        const char *end = raw + std::strlen(raw);
        double cap = 0;
        auto result = std::from_chars(raw, end, cap);
        if (result.ec != std::errc{} || result.ptr != end ||
            !(cap >= 0.25 && cap <= policy.dram_cap_gbs_when_gpu_active)) {
            err = "HALOMESH_AUDIO_DRAM_CAP_GBS must be within [0.25, 2.436]";
            return false;
        }
        policy.dram_cap_gbs_when_gpu_active = cap;
    }
    const char *dpm = std::getenv("HALOMESH_AUDIO_DPM");
    if (dpm && std::string_view(dpm) != "low") {
        err = "HALOMESH_AUDIO_DPM must be low (DPM0)";
        return false;
    }
    return parse_env_u32("HALOMESH_AUDIO_COLUMNS", limits.active_cols, err) &&
           validate_operation_limits(limits, policy, err);
}

#ifdef HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE
namespace {
std::atomic<bool> g_resident_dev_active{false};
#if defined(HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK)
std::atomic<resident_dev_test::HostFactory> g_resident_dev_test_factory{nullptr};
#endif

#ifdef HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK
std::unique_ptr<XrtHostApi> make_resident_dev_host() {
    const auto factory = g_resident_dev_test_factory.load(std::memory_order_acquire);
    return factory ? factory() : std::unique_ptr<XrtHostApi>{};
}
#else
std::unique_ptr<XrtHostApi> make_resident_dev_host() {
    // Supported SDK native XRT host adapter. Null when built without XRT 2.25;
    // load fails closed with the pinned toolchain diagnostic.
    return make_default_host_api();
}
#endif

class ResidentOwnedGraph final : public NpuGraph {
public:
    ResidentOwnedGraph(std::unique_ptr<XrtHostApi> host, std::unique_ptr<NpuGraph> inner)
        : host_(std::move(host)), inner_(std::move(inner)) {}
    ~ResidentOwnedGraph() override {
        inner_.reset(); // binder closes/unloads/shuts down through host_ first
        host_.reset();
        g_resident_dev_active.store(false, std::memory_order_release);
    }
    ResidentOwnedGraph(const ResidentOwnedGraph &) = delete;
    ResidentOwnedGraph &operator=(const ResidentOwnedGraph &) = delete;
    std::unique_ptr<NpuChunk> open(std::string &err) override {
        return inner_ ? inner_->open(err) : std::unique_ptr<NpuChunk>{};
    }
    bool is_ready() const override { return inner_ && inner_->is_ready(); }
    uint32_t active_cols() const override { return inner_ ? inner_->active_cols() : 0u; }

private:
    std::unique_ptr<XrtHostApi> host_;
    std::unique_ptr<NpuGraph> inner_;
};

hm_audio_status_t resident_dev_load_impl(const char *model_dir, const char *package_override,
                                         void **ctx_out, char *err, size_t err_len) {
    try {
        if (ctx_out) *ctx_out = nullptr;
        if (!model_dir || !*model_dir || !ctx_out) {
            set_err(err, err_len, "xdna2 resident dev load: model_dir and ctx_out required");
            return HM_AUDIO_ERR_INVALID;
        }
        std::string e;
        PrecisionMode precision = PrecisionMode::PureBf16MacElem64;
        if (!parse_precision_mode(std::getenv("HALOMESH_AUDIO_PRECISION"), precision, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }
        if (precision != PrecisionMode::PureBf16MacElem64) {
            set_err(err, err_len, "resident dev candidate requires native Pure BF16");
            return HM_AUDIO_ERR_INVALID;
        }
        auto ctx = std::make_unique<PluginContext>();
        PacingPolicy policy{};
        XrtExecutionConfig config;
        if (!parse_pacing(policy, config.limits, e) ||
            !parse_env_u32("HALOMESH_AUDIO_NODE_ID", ctx->local_node_id, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }
        ctx->pacer.set_policy(policy);
        ctx->executor.set_pacing_policy(policy);
        if (ctx->executor.configure(config, e) != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }
        const char *pkg_env = package_override ? package_override :
                              std::getenv("HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE");
        if (!pkg_env || !*pkg_env) {
            set_err(err, err_len,
                    "resident dev candidate requires HALOMESH_AUDIO_XDNA2_RESIDENT_PACKAGE");
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        std::string package_dir(pkg_env);
        // Validate tokenizer/model presence before constructing the native adapter
        // or entering the exclusive resident-context gate.
        if (!ctx->tokenizer.load(model_dir, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_MODEL;
        }
        bool expected = false;
        if (!g_resident_dev_active.compare_exchange_strong(expected, true,
                                                            std::memory_order_acq_rel)) {
            set_err(err, err_len,
                    "resident dev candidate already active in this process; exclusive ownership "
                    "gate refuses a second context");
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        struct ActiveGuard {
            bool armed = true;
            ~ActiveGuard() {
                if (armed) g_resident_dev_active.store(false, std::memory_order_release);
            }
        } guard;
        std::unique_ptr<XrtHostApi> host = make_resident_dev_host();
        if (!host) {
            set_err(err, err_len,
                    XrtAotExecutor::missing_toolchain_diagnostic() +
                        "; resident dev candidate requires the supported XRT 2.25 native host adapter");
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        const hm_audio_status_t st =
            graph::prepare_resident_host_graph(*ctx, *host, model_dir, package_dir, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e.empty() ? "resident graph preparation failed" : e);
            return st;
        }
        auto inner = std::move(ctx->graph);
        if (!inner) {
            set_err(err, err_len, "resident graph preparation returned no graph");
            return HM_AUDIO_ERR_BACKEND;
        }
        ctx->graph = std::make_unique<ResidentOwnedGraph>(std::move(host), std::move(inner));
#ifndef HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK
        const hm_audio_status_t dev_st = ctx->device.open(
            std::getenv("HALOMESH_AUDIO_DEVICE"), default_linux_syscall_ops(), e);
        if (dev_st != HM_AUDIO_OK) {
            ctx->graph.reset();
            set_err(err, err_len, e);
            return dev_st;
        }
#endif
        guard.armed = false; // ResidentOwnedGraph releases the exclusive flag on teardown
        *ctx_out = ctx.release();
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (...) {
        set_err(err, err_len, "xdna2 resident dev load unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t resident_dev_load(const char *model_dir, void **ctx_out, char *err,
                                    size_t err_len) {
    return resident_dev_load_impl(model_dir, nullptr, ctx_out, err, err_len);
}
} // namespace
#endif

hm_audio_status_t xdna2_load(const char *model_dir, void **ctx_out, char *err, size_t err_len) {
#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE)
    return resident_dev_load(model_dir, ctx_out, err, err_len);
#else
    try {
        if (ctx_out) *ctx_out = nullptr;
        if (!model_dir || !*model_dir || !ctx_out) {
            set_err(err, err_len, "xdna2 load: model_dir and ctx_out required");
            return HM_AUDIO_ERR_INVALID;
        }

        std::string e;
        PrecisionMode precision = PrecisionMode::PureBf16MacElem64;
        if (!parse_precision_mode(std::getenv("HALOMESH_AUDIO_PRECISION"), precision, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        auto ctx = std::make_unique<PluginContext>();

        PacingPolicy policy{};
        XrtExecutionConfig config;
        if (!parse_pacing(policy, config.limits, e) ||
            !parse_env_u32("HALOMESH_AUDIO_NODE_ID", ctx->local_node_id, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }
        ctx->pacer.set_policy(policy);
        ctx->executor.set_pacing_policy(policy);
        if (ctx->executor.configure(config, e) != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        // 1. Strict read-only full 939-tensor BF16 checkpoint validation.
        WeightAuditSummary summary;
        if (!validate_full_checkpoint(model_dir, summary, nullptr, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_WEIGHTS;
        }
        // 2. Load Cohere tokenizer + alignment_tokenizer (ctc_to_dec[14965]).
        if (!ctx->tokenizer.load(model_dir, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_MODEL;
        }

        // 3. Require pinned AOT pure-BF16 xclbin/switches manifest + XRT 2.25.0 runtime.
        const char *aot_env = std::getenv("HALOMESH_AUDIO_XDNA2_AOT_DIR");
        DpmPrograms programs;
        const std::string aot_dir = (aot_env && *aot_env) ? aot_env : "";
        if (!load_dpm_programs(aot_dir, config.limits.active_cols, programs, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        // Each selected xclbin consumes the full configured column width.
        // The split loader keeps both contexts alive even between dispatches.
        // Reject before opening the device, changing DPM or creating XRT units.
        const auto &decoder = programs.manifest.dec_one_xclbin;
        for (const auto &bucket : programs.manifest.buckets) {
            if (bucket.xclbin.rel_path != decoder.rel_path || bucket.xclbin.sha256 != decoder.sha256) {
                set_err(err, err_len, "independent encoder and decoder contexts exceed the DPM0 column cap");
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            }
        }
        if (!ctx->open_chunk) {
            set_err(err, err_len, "no proven shared native ASR graph");
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }

        // 4. Require live XDNA 2 char device + firmware >= 1.1.0.0 + AIE2p metadata.
        const char *dev_path = std::getenv("HALOMESH_AUDIO_DEVICE");
        hm_audio_status_t st =
            ctx->device.open(dev_path, default_linux_syscall_ops(), e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }

        st = ctx->device.set_power_mode(config.limits.power_mode, config.limits.active_cols,
                                        ctx->pacer, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        st = ctx->executor.initialize(aot_dir, programs.manifest, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }

        st = ctx->gemm.prepare(ctx->executor, programs, e);
        if (st == HM_AUDIO_OK)
            st = load_resident_weights(model_dir, ctx->executor, ctx->weights, e, &ctx->gemm);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        *ctx_out = ctx.release();
        return HM_AUDIO_OK;
    } catch (...) {
        set_err(err, err_len, "xdna2 load unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
#endif
}

void xdna2_unload(void *raw_ctx) {
    if (!raw_ctx) return;
    auto *ctx = static_cast<PluginContext *>(raw_ctx);
    delete ctx;
}

} // namespace

uint64_t shared_context_extra_bytes(const BucketSelection &sel, uint32_t verify_passes,
                                    uint64_t precharged_bytes) {
    if (verify_passes <= 1u) return 0u;
    const uint64_t actual_bytes = estimate_chunk_bf16_bytes(sel, verify_passes, true, 1u);
    return actual_bytes > precharged_bytes ? actual_bytes - precharged_bytes : 0u;
}

hm_audio_status_t transcribe_features_impl(void *raw_ctx, const float *log_mel, int frames,
                                            const uint8_t *frame_mask, int num_mels,
                                            const char *language, int transcript_mode,
                                            char *out_text, size_t out_text_cap,
                                            uint32_t *out_verify_passes, char *err,
                                            size_t err_len) {
    if (out_verify_passes) *out_verify_passes = 0;
    try {
        if (out_text && out_text_cap) out_text[0] = 0;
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
        auto *ctx = static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx->mu);

        std::string e;
        std::array<uint32_t, 6> prompt{};
        if (!ctx->tokenizer.build_prompt_ids(language, transcript_mode, prompt, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }
        BucketSelection sel{};
        if (!select_bucket(uint32_t(frames), valid_frames, kDefaultMaxDecoderTokens, sel, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        SessionState s;
        s.prompt_ids.assign(prompt.begin(), prompt.end());
        CtcSpecConfig cfg;
        cfg.english_cap_i = language && std::string_view(language) == "en";
        s.ctc_spec = CtcSpecSession(cfg);
        auto st = start_chunk(*ctx, s, sel, log_mel, HM_AUDIO_BO_KIND_MEL_F32, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        std::vector<uint32_t> tokens, proposed;
        tokens.reserve(s.max_decoder_tokens);
        CtcVerifyResult result;
        uint32_t verify_passes = 0;
        while (s.chunk) {
            s.ctc_spec.propose_draft(s.draft, ctx->tokenizer, proposed);
            const size_t remaining = s.max_decoder_tokens - tokens.size();
            if (proposed.size() >= remaining) proposed.resize(remaining - 1);
            ++verify_passes;
            if (out_verify_passes) *out_verify_passes = verify_passes;
            st = decode_step(*ctx, s, proposed, result, e);
            if (st != HM_AUDIO_OK) {
                set_err(err, err_len, e);
                return st;
            }
            tokens.insert(tokens.end(), result.emitted_tokens.begin(), result.emitted_tokens.end());
        }
        if (!result.hit_eos) {
            set_err(err, err_len, "decoder reached token limit without EOS");
            return HM_AUDIO_ERR_BACKEND;
        }
        std::string text;
        if (!ctx->tokenizer.detokenize(tokens.data(), tokens.size(), text, e) ||
            text.find('\0') != std::string::npos) {
            set_err(err, err_len, "invalid decoder text");
            return HM_AUDIO_ERR_BACKEND;
        }
        if (text.size() >= out_text_cap) {
            set_err(err, err_len, "transcript exceeds output capacity");
            return HM_AUDIO_ERR_INVALID;
        }
        std::memcpy(out_text, text.c_str(), text.size() + 1);
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (...) {
        set_err(err, err_len, "xdna2 transcribe_features unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

namespace {

hm_audio_status_t xdna2_transcribe_features(void *raw_ctx, const float *log_mel, int frames,
                                            const uint8_t *frame_mask, int num_mels,
                                            const char *language, int transcript_mode,
                                            char *out_text, size_t out_text_cap, char *err,
                                            size_t err_len) {
    return transcribe_features_impl(raw_ctx, log_mel, frames, frame_mask, num_mels, language,
                                    transcript_mode, out_text, out_text_cap, nullptr, err,
                                    err_len);
}

hm_audio_status_t xdna2_query_caps(void *raw_ctx, uint64_t *caps, uint32_t *max_batch,
                                   uint32_t *max_verify_k, uint64_t *sram_bytes, char *err,
                                   size_t err_len) {
    if (!caps || !max_batch || !max_verify_k || !sram_bytes) {
        set_err(err, err_len, "xdna2 query_caps: output pointers required");
        return HM_AUDIO_ERR_INVALID;
    }
    // A null query describes static v2 interface limits, never device readiness.
    if (!raw_ctx) {
        *caps = kPluginCaps;
        *max_batch = kMaxBatchSize;
        *max_verify_k = kMaxVerifyK;
        *sram_bytes = kMemTileTotalBytes;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    }
    try {
        auto &ctx = *static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx.mu);
        const bool legacy_ready = ctx.open_chunk && ctx.executor.weights_resident() &&
                                  ctx.executor.is_ready() && !ctx.executor.faulted() &&
                                  ctx.device.is_open();
        const uint32_t resident_cols = ctx.graph ? ctx.graph->active_cols() : 0u;
        const bool resident_ready = ctx.graph && ctx.graph->is_ready() &&
                                    resident_cols > 0u && resident_cols <= 8u &&
                                    ctx.device.is_open() &&
                                    ctx.device.info().aie_cols >= resident_cols &&
                                    !ctx.executor.faulted();
        const bool ready = legacy_ready || resident_ready;
        const uint32_t cols = resident_ready ? resident_cols : ctx.device.active_cols();
        *caps = HM_AUDIO_CAP_V2;
        if (ready) *caps |= HM_AUDIO_CAP_NATIVE_BF16 | HM_AUDIO_CAP_POWER_PACING |
                             HM_AUDIO_CAP_CTC_SPEC_K8 | HM_AUDIO_CAP_SESSIONS;
        *max_batch = ready ? 1u : 0u;
        *max_verify_k = ready ? kMaxVerifyK : 0u;
        *sram_bytes = ready ? uint64_t(cols) * (kMemTileTotalBytes / 8u) : 0;
    } catch (...) {
        set_err(err, err_len, "cannot query live XDNA2 capabilities");
        return HM_AUDIO_ERR_BACKEND;
    }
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
        // Changing the partition requires reloading matching AOT artifacts.
        if (power_mode != kDpm0PowerMode ||
            active_cols != ctx->executor.config().limits.active_cols) {
            set_err(err, err_len, "power request differs from loaded DPM0 partition");
            return HM_AUDIO_ERR_INVALID;
        }
        const hm_audio_status_t st =
            ctx->device.set_power_mode(power_mode, active_cols, ctx->pacer, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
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
        *out_handle = 0;
        if (out_map_ptr) *out_map_ptr = nullptr;
        const auto aligned = pinned_size(size);
        const auto limit = ctx->executor.config().max_total_bo_bytes;
        if (!aligned || ctx->gemm.pinned_bytes > limit ||
            ctx->external_bytes > limit - ctx->gemm.pinned_bytes ||
            aligned > limit - ctx->gemm.pinned_bytes - ctx->external_bytes) {
            set_err(err, err_len, "invalid BO size or combined pinned memory limit exceeded");
            return HM_AUDIO_ERR_INVALID;
        }
        const hm_audio_status_t st =
            ctx->device.bo_create(size, kind, flags, *out_handle, out_map_ptr, e);
        if (st == HM_AUDIO_OK) ctx->external_bytes += aligned;
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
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
        const auto *bo = ctx->device.find_bo(handle);
        if (!bo || bo->mapped_size > ctx->external_bytes) {
            set_err(err, err_len, "unknown external BO");
            return HM_AUDIO_ERR_INVALID;
        }
        const auto bytes = bo->mapped_size;
        const hm_audio_status_t st = ctx->device.bo_destroy(handle, e);
        if (st == HM_AUDIO_OK) ctx->external_bytes -= bytes;
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        clear_err(err, err_len);
        return HM_AUDIO_OK;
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
        if (ctx->sessions.size() >= kMaxBatchSize || ctx->next_session_id == 0) {
            set_err(err, err_len, "session capacity exhausted");
            return HM_AUDIO_ERR_BACKEND;
        }
        s.max_decoder_tokens =
            (cfg->max_decoder_tokens == 0u) ? kDefaultMaxDecoderTokens : cfg->max_decoder_tokens;
        if ((cfg->prompt_token_ids == nullptr) != (cfg->n_prompt_tokens == 0) ||
            cfg->flags || cfg->transcript_mode > HM_AUDIO_CLEAN) {
            set_err(err, err_len, "invalid prompt, flags or transcript mode");
            return HM_AUDIO_ERR_INVALID;
        }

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
        scfg.pnc_enabled = std::find(s.prompt_ids.begin(), s.prompt_ids.end(),
                                     ctx->tokenizer.find_decoder_id("<|pnc|>")) != s.prompt_ids.end();
        scfg.english_cap_i = cfg->language && std::string_view(cfg->language) == "en";
        s.ctc_spec = CtcSpecSession(scfg);

        const uint64_t sid = ctx->next_session_id++;
        ctx->sessions.emplace(sid, std::move(s));
        *out_session = sid;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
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
        if (!raw_ctx || flags || (fence && fence->flags)) {
            set_err(err, err_len, "session_push_chunk requires synchronous operation");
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
        if (chunk_seq == UINT32_MAX || chunk_seq != sit->second.expected_chunk_seq) {
            set_err(err, err_len, "xdna2 session_push_chunk: non-monotonic chunk_seq");
            return HM_AUDIO_ERR_INVALID;
        }

        std::string e;
        BucketSelection sel{};
        if (!select_bucket(frames, valid_frames, sit->second.max_decoder_tokens, sel, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        const BoRecord *bo = ctx->device.find_bo(mel_bo_handle);
        if (!bo || !bo->map_ptr || (bo->kind != HM_AUDIO_BO_KIND_MEL_F32 &&
                                    bo->kind != HM_AUDIO_BO_KIND_MEL_BF16)) {
            set_err(err, err_len, "session_push_chunk requires mapped mel BO");
            return HM_AUDIO_ERR_INVALID;
        }
        const uint64_t elem_bytes = (bo->kind == HM_AUDIO_BO_KIND_MEL_F32) ? 4ull : 2ull;
        const uint64_t mel_bytes = uint64_t(frames) * kMelBins * elem_bytes;
        if (mel_offset % elem_bytes != 0) {
            set_err(err, err_len, "misaligned mel BO offset");
            return HM_AUDIO_ERR_INVALID;
        }
        if (!validate_bo_sync_args(bo->requested_size, HM_AUDIO_BO_SYNC_TO_DEVICE, mel_offset,
                                   mel_bytes, e)) {
            set_err(err, err_len, e);
            return HM_AUDIO_ERR_INVALID;
        }

        const auto *src = static_cast<const uint8_t *>(bo->map_ptr) + mel_offset;
        const auto st = start_chunk(*ctx, sit->second, sel, src, bo->kind, e);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        if (fence) fence->fd = -1;
        ++sit->second.expected_chunk_seq;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (...) {
        set_err(err, err_len, "xdna2 session_push_chunk unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t xdna2_session_decode_batch(void *raw_ctx, hm_audio_decode_item_t *items,
                                             uint32_t n_items, uint32_t flags,
                                             hm_audio_fence_t *fence, char *err, size_t err_len) {
    try {
        if (!raw_ctx || !items || !n_items || n_items > kMaxBatchSize) {
            set_err(err, err_len, "invalid decode batch");
            return HM_AUDIO_ERR_INVALID;
        }
        if (n_items != 1 || flags || (fence && fence->flags)) {
            set_err(err, err_len, "only synchronous single-session decode is available");
            return HM_AUDIO_ERR_UNSUPPORTED;
        }
        auto &ctx = *static_cast<PluginContext *>(raw_ctx);
        std::lock_guard<std::mutex> lock(ctx.mu);
        auto &item = items[0];
        item.status = uint32_t(HM_AUDIO_ERR_INVALID);
        item.out_next_token = kInvalidTokenId;
        item.out_eos = item.out_accepted = 0;
        const auto it = ctx.sessions.find(item.session);
        if (it == ctx.sessions.end() || !it->second.chunk || it->second.cancelled || item.flags) {
            set_err(err, err_len, "inactive decode session or unsupported flags");
            return HM_AUDIO_ERR_INVALID;
        }
        auto &s = it->second;
        std::vector<uint32_t> draft;
        if (item.mode == HM_AUDIO_DECODE_VERIFY && item.input_tokens &&
            item.n_input > 0 && item.n_input < kMaxVerifyK) {
            draft.assign(item.input_tokens, item.input_tokens + item.n_input);
        } else if (item.mode != HM_AUDIO_DECODE_GREEDY ||
                   !((!item.input_tokens && !item.n_input) ||
                     (item.input_tokens && item.n_input == 1 &&
                      item.input_tokens[0] == (s.first ? s.prompt_ids.back() : s.last_token)))) {
            set_err(err, err_len, "invalid decode mode, draft, or preceding token");
            return HM_AUDIO_ERR_INVALID;
        }
        std::string e;
        CtcVerifyResult result;
        const auto st = decode_step(ctx, s, draft, result, e);
        item.status = uint32_t(st);
        if (st != HM_AUDIO_OK) {
            set_err(err, err_len, e);
            return st;
        }
        item.out_next_token = result.emitted_tokens.back();
        item.out_accepted = result.accepted_draft_count;
        item.out_eos = result.hit_eos;
        if (fence) fence->fd = -1;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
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
    if (fence->fd == -1 && !fence->flags) {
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
        sit->second.chunk.reset();
        sit->second.draft = {};
        sit->second.ctc_spec.reset();
        sit->second.cancelled = true;
        clear_err(err, err_len);
        return HM_AUDIO_OK;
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
    } catch (...) {
        set_err(err, err_len, "xdna2 session_close unknown exception");
        return HM_AUDIO_ERR_BACKEND;
    }
}

} // namespace

#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE)
namespace {

struct SharedCallerRec {
    uint32_t slot = 0;
    uint32_t active_jobs = 0;
};

struct SharedContextImpl {
    PluginContext *ctx = nullptr;
    uint32_t node_id = 0;
    uint32_t max_callers = 0;
    uint32_t max_queue_depth = 0;
    uint32_t active_cols = 2;
    double aggregate_bandwidth_gbs = 0.0;
    PacingPolicy policy{};
    DramPacer pacer{};
    ExecutionClock clock = default_execution_clock();
    std::mutex mu;
    std::condition_variable cv;
    std::unordered_map<uint64_t, SharedCallerRec> callers;
    uint32_t next_caller_slot = 1;
    uint64_t next_caller_token = 1;
    uint64_t next_ticket = 0;
    uint64_t now_serving = 0;
    uint32_t queue_depth = 0;
    uint64_t jobs_completed = 0;
    uint64_t jobs_failed = 0;
    bool faulted = false;
    bool closing = false;
};

std::mutex g_shared_lifecycle_mu;
SharedContextImpl *g_shared_context = nullptr;

bool shared_finite(double v) { return std::isfinite(v); }

bool prepare_shared_transcribe(const float *log_mel, int frames, const uint8_t *frame_mask,
                               int num_mels, const char *language, int transcript_mode,
                               const char *out_text, size_t out_text_cap, BucketSelection &sel,
                               std::string &e) {
    (void)language;
    if (!log_mel || !frame_mask || !out_text || out_text_cap == 0) {
        e = "shared transcribe: invalid null arguments";
        return false;
    }
    if (num_mels != HM_AUDIO_MEL_BINS || frames < int(kMinMelFrames) ||
        frames > int(kMaxMelFrames)) {
        e = "shared transcribe: invalid mel feature shape";
        return false;
    }
    if (transcript_mode != HM_AUDIO_VERBATIM && transcript_mode != HM_AUDIO_CLEAN) {
        e = "shared transcribe: invalid transcript_mode";
        return false;
    }
    uint32_t valid_frames = 0;
    bool saw_zero = false;
    for (int t = 0; t < frames; ++t) {
        const uint8_t m = frame_mask[t];
        if (m != 0 && m != 1) {
            e = "shared transcribe: frame_mask must be 0 or 1";
            return false;
        }
        if (m == 1) {
            if (saw_zero) {
                e = "shared transcribe: non-contiguous frame_mask";
                return false;
            }
            ++valid_frames;
        } else {
            saw_zero = true;
        }
    }
    if (valid_frames == 0 || valid_frames >= uint32_t(frames)) {
        e = "shared transcribe: bad valid_frames count";
        return false;
    }
    return select_bucket(uint32_t(frames), valid_frames, kDefaultMaxDecoderTokens, sel, e);
}

hm_audio_status_t shared_context_open_impl(const hm_audio_shared_context_config_t *cfg,
                                           hm_audio_shared_context_t **out_ctx, char *err,
                                           size_t err_len) {
    if (out_ctx) *out_ctx = nullptr;
    if (!cfg || !out_ctx) {
        set_err(err, err_len, "shared context open: config and out_ctx required");
        return HM_AUDIO_ERR_INVALID;
    }
    if (cfg->struct_size != sizeof(hm_audio_shared_context_config_t) ||
        cfg->abi_version != HM_AUDIO_SHARED_CONTEXT_ABI_VERSION || cfg->flags != 0 ||
        cfg->reserved0 != 0 || cfg->reserved[0] != 0 || cfg->reserved[1] != 0 ||
        cfg->reserved[2] != 0 || cfg->reserved[3] != 0) {
        set_err(err, err_len, "shared context open: ABI/config fields invalid");
        return HM_AUDIO_ERR_INVALID;
    }
    if (cfg->max_callers < 1u || cfg->max_callers > 16u ||
        cfg->max_queue_depth < 1u || cfg->max_queue_depth > 64u ||
        cfg->active_cols != 2u) {
        set_err(err, err_len, "shared context open: caller/queue/fixed two-column bounds invalid");
        return HM_AUDIO_ERR_INVALID;
    }
    const double max_cap = PacingPolicy{}.dram_cap_gbs_when_gpu_active;
    if (!shared_finite(cfg->aggregate_bandwidth_gbs) ||
        cfg->aggregate_bandwidth_gbs < 0.25 || cfg->aggregate_bandwidth_gbs > max_cap) {
        set_err(err, err_len, "shared context open: aggregate bandwidth must be in [0.25, 2.436] GB/s");
        return HM_AUDIO_ERR_INVALID;
    }
    if (!cfg->model_dir || !*cfg->model_dir || !cfg->resident_package_dir ||
        !*cfg->resident_package_dir) {
        set_err(err, err_len, "shared context open: model and resident package paths required");
        return HM_AUDIO_ERR_INVALID;
    }
    std::string e;
    uint32_t local_node = 0;
    if (!parse_env_u32("HALOMESH_AUDIO_NODE_ID", local_node, e)) {
        set_err(err, err_len, e);
        return HM_AUDIO_ERR_INVALID;
    }
    if (cfg->node_id != local_node) {
        set_err(err, err_len, "shared context open: node_id does not match local node; one NPU per node");
        return HM_AUDIO_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lifecycle(g_shared_lifecycle_mu);
    if (g_shared_context) {
        set_err(err, err_len, "shared context already open; no competing contexts");
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    void *raw_ctx = nullptr;
    const hm_audio_status_t st =
        resident_dev_load_impl(cfg->model_dir, cfg->resident_package_dir, &raw_ctx, err, err_len);
    if (st != HM_AUDIO_OK) return st;
    auto *pctx = static_cast<PluginContext *>(raw_ctx);
    if (pctx->local_node_id != cfg->node_id) {
        xdna2_unload(raw_ctx);
        set_err(err, err_len, "shared context open: local node mismatch after load");
        return HM_AUDIO_ERR_INVALID;
    }
    try {
        auto shared = std::make_unique<SharedContextImpl>();
        shared->ctx = pctx;
        shared->node_id = cfg->node_id;
        shared->max_callers = cfg->max_callers;
        shared->max_queue_depth = cfg->max_queue_depth;
        shared->active_cols = cfg->active_cols;
        shared->aggregate_bandwidth_gbs = cfg->aggregate_bandwidth_gbs;
        shared->policy = PacingPolicy{};
        shared->policy.dram_cap_gbs_when_gpu_active = cfg->aggregate_bandwidth_gbs;
        shared->policy.gpu_active = true;
        shared->pacer.set_policy(shared->policy);
        g_shared_context = shared.release();
        *out_ctx = reinterpret_cast<hm_audio_shared_context_t *>(g_shared_context);
        clear_err(err, err_len);
        return HM_AUDIO_OK;
    } catch (...) {
        xdna2_unload(raw_ctx);
        set_err(err, err_len, "shared context open: allocation failure");
        return HM_AUDIO_ERR_BACKEND;
    }
}

hm_audio_status_t shared_context_attach_impl(hm_audio_shared_context_t *opaque,
                                             hm_audio_shared_caller_t *out_caller, char *err,
                                             size_t err_len) {
    if (!out_caller) {
        set_err(err, err_len, "shared context attach: out_caller required");
        return HM_AUDIO_ERR_INVALID;
    }
    out_caller->struct_size = uint32_t(sizeof(*out_caller));
    out_caller->caller_slot = 0;
    out_caller->caller_token = 0;
    if (!opaque) {
        set_err(err, err_len, "shared context attach: context required");
        return HM_AUDIO_ERR_INVALID;
    }
    auto *s = reinterpret_cast<SharedContextImpl *>(opaque);
    std::lock_guard<std::mutex> lock(s->mu);
    if (s->closing) {
        set_err(err, err_len, "shared context attach: context closing");
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (s->faulted) {
        set_err(err, err_len, "shared context attach: context faulted");
        return HM_AUDIO_ERR_BACKEND;
    }
    if (s->callers.size() >= s->max_callers) {
        set_err(err, err_len, "shared context attach: caller capacity reached");
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    uint32_t slot = 0;
    for (uint32_t candidate = 1; candidate <= s->max_callers; ++candidate) {
        bool used = false;
        for (const auto &[undef_token, rec] : s->callers) {
            (void)undef_token;
            if (rec.slot == candidate) { used = true; break; }
        }
        if (!used) { slot = candidate; break; }
    }
    if (slot == 0) {
        set_err(err, err_len, "shared context attach: no free caller slot");
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const uint64_t token = s->next_caller_token++;
    if (token == 0) {
        set_err(err, err_len, "shared context attach: caller token exhausted");
        return HM_AUDIO_ERR_BACKEND;
    }
    s->callers.emplace(token, SharedCallerRec{slot, 0});
    out_caller->caller_slot = slot;
    out_caller->caller_token = token;
    clear_err(err, err_len);
    return HM_AUDIO_OK;
}

hm_audio_status_t shared_context_detach_impl(hm_audio_shared_context_t *opaque,
                                             const hm_audio_shared_caller_t *caller, char *err,
                                             size_t err_len) {
    if (!opaque || !caller ||
        caller->struct_size != uint32_t(sizeof(*caller)) || caller->caller_token == 0) {
        set_err(err, err_len, "shared context detach: invalid context/caller");
        return HM_AUDIO_ERR_INVALID;
    }
    auto *s = reinterpret_cast<SharedContextImpl *>(opaque);
    std::lock_guard<std::mutex> lock(s->mu);
    const auto it = s->callers.find(caller->caller_token);
    if (it == s->callers.end() || it->second.slot != caller->caller_slot) {
        set_err(err, err_len, "shared context detach: unknown caller");
        return HM_AUDIO_ERR_INVALID;
    }
    if (it->second.active_jobs != 0) {
        set_err(err, err_len, "shared context detach: caller has active or queued work");
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    s->callers.erase(it);
    clear_err(err, err_len);
    return HM_AUDIO_OK;
}

hm_audio_status_t shared_context_transcribe_impl(
    hm_audio_shared_context_t *opaque, const hm_audio_shared_caller_t *caller,
    const float *log_mel, int frames, const uint8_t *frame_mask, int num_mels,
    const char *language, int transcript_mode, char *out_text, size_t out_text_cap,
    char *err, size_t err_len) {
    if (out_text && out_text_cap) out_text[0] = 0;
    if (!opaque || !caller || caller->struct_size != uint32_t(sizeof(*caller)) ||
        caller->caller_token == 0) {
        set_err(err, err_len, "shared transcribe: invalid context/caller");
        return HM_AUDIO_ERR_INVALID;
    }
    BucketSelection sel{};
    std::string pre_err;
    if (!prepare_shared_transcribe(log_mel, frames, frame_mask, num_mels, language,
                                   transcript_mode, out_text, out_text_cap, sel, pre_err)) {
        set_err(err, err_len, pre_err);
        return HM_AUDIO_ERR_INVALID;
    }
    auto *s = reinterpret_cast<SharedContextImpl *>(opaque);
    uint64_t ticket = 0;
    {
        std::unique_lock<std::mutex> lock(s->mu);
        if (s->faulted) {
            set_err(err, err_len, "shared transcribe: context faulted");
            return HM_AUDIO_ERR_BACKEND;
        }
        if (s->closing) {
            set_err(err, err_len, "shared transcribe: context closing");
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        const auto cit = s->callers.find(caller->caller_token);
        if (cit == s->callers.end() || cit->second.slot != caller->caller_slot) {
            set_err(err, err_len, "shared transcribe: unknown caller");
            return HM_AUDIO_ERR_INVALID;
        }
        if (s->queue_depth >= s->max_queue_depth) {
            set_err(err, err_len, "shared transcribe: arbitration queue full; no fallback");
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        ++cit->second.active_jobs;
        ++s->queue_depth;
        ticket = s->next_ticket++;
        s->cv.wait(lock, [&] { return s->faulted || s->now_serving == ticket; });
        if (s->faulted) {
            --s->queue_depth;
            --cit->second.active_jobs;
            s->cv.notify_all();
            set_err(err, err_len, "shared transcribe: context faulted while queued");
            return HM_AUDIO_ERR_BACKEND;
        }
    }
    // Pre-charge the 1-pass minimum before starting work, then reconcile any
    // additional verify passes so short clips are not over-paced by kMaxVerifyK=8
    // and longer clips are not under-paced. Lock pacer updates with s->mu while
    // keeping sleep_ns outside the lock so status queries stay race-free and responsive.
    auto pace_bytes = [&](uint64_t bytes) {
        uint64_t delay = 0;
        {
            std::lock_guard<std::mutex> lock(s->mu);
            const uint64_t now = s->clock.now_ns ? s->clock.now_ns(s->clock.user) : 0;
            delay = s->pacer.consume_bytes(bytes, now);
        }
        if (delay != 0 && s->clock.sleep_ns) (void)s->clock.sleep_ns(delay, s->clock.user);
    };
    const uint64_t min_job_bytes = estimate_chunk_bf16_bytes(sel, 1u, true, 1u);
    pace_bytes(min_job_bytes);
    uint32_t verify_passes = 0;
    const hm_audio_status_t st = transcribe_features_impl(
        s->ctx, log_mel, frames, frame_mask, num_mels, language, transcript_mode, out_text,
        out_text_cap, &verify_passes, err, err_len);
    const uint64_t extra_bytes =
        shared_context_extra_bytes(sel, verify_passes, min_job_bytes);
    if (extra_bytes != 0u) pace_bytes(extra_bytes);
    {
        std::lock_guard<std::mutex> lock(s->mu);
        const auto cit = s->callers.find(caller->caller_token);
        if (cit != s->callers.end() && cit->second.slot == caller->caller_slot &&
            cit->second.active_jobs != 0)
            --cit->second.active_jobs;
        if (st == HM_AUDIO_OK) ++s->jobs_completed;
        else ++s->jobs_failed;
        if (st == HM_AUDIO_ERR_BACKEND || st == HM_AUDIO_ERR_NPU_UNAVAILABLE ||
            st == HM_AUDIO_ERR_MODEL || st == HM_AUDIO_ERR_WEIGHTS)
            s->faulted = true;
        --s->queue_depth;
        ++s->now_serving;
        s->cv.notify_all();
    }
    return st;
}

hm_audio_status_t shared_context_status_impl(hm_audio_shared_context_t *opaque,
                                             hm_audio_shared_context_status_t *out, char *err,
                                             size_t err_len) {
    if (!out) {
        set_err(err, err_len, "shared context status: out required");
        return HM_AUDIO_ERR_INVALID;
    }
    *out = hm_audio_shared_context_status_t{};
    out->struct_size = uint32_t(sizeof(*out));
    if (!opaque) {
        set_err(err, err_len, "shared context status: context required");
        return HM_AUDIO_ERR_INVALID;
    }
    auto *s = reinterpret_cast<SharedContextImpl *>(opaque);
    std::lock_guard<std::mutex> lock(s->mu);
    out->node_id = s->node_id;
    out->caller_count = uint32_t(s->callers.size());
    out->max_callers = s->max_callers;
    out->queue_depth = s->queue_depth;
    out->max_queue_depth = s->max_queue_depth;
    out->active_cols = s->active_cols;
    out->competing_contexts = 0;
    out->faulted = s->faulted ? 1u : 0u;
    out->jobs_completed = s->jobs_completed;
    out->jobs_failed = s->jobs_failed;
    out->bytes_accounted = s->pacer.total_bytes_accounted();
    out->aggregate_bandwidth_gbs = s->aggregate_bandwidth_gbs;
    clear_err(err, err_len);
    return HM_AUDIO_OK;
}

hm_audio_status_t shared_context_close_impl(hm_audio_shared_context_t *opaque, char *err,
                                            size_t err_len) {
    if (!opaque) {
        set_err(err, err_len, "shared context close: null context");
        return HM_AUDIO_ERR_INVALID;
    }
    std::lock_guard<std::mutex> lifecycle(g_shared_lifecycle_mu);
    auto *s = reinterpret_cast<SharedContextImpl *>(opaque);
    if (g_shared_context != s) {
        set_err(err, err_len, "shared context close: not the active exclusive context");
        return HM_AUDIO_ERR_INVALID;
    }
    {
        std::lock_guard<std::mutex> lock(s->mu);
        if (s->queue_depth != 0 || !s->callers.empty()) {
            set_err(err, err_len, "shared context close: callers active or queued; drain first");
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        s->closing = true;
    }
    g_shared_context = nullptr;
    xdna2_unload(s->ctx);
    delete s;
    clear_err(err, err_len);
    return HM_AUDIO_OK;
}

} // namespace
#endif

} // namespace hm::audio::xdna2

#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE) && defined(HALOMESH_XDNA2_RESIDENT_DEV_TEST_HOOK)
namespace hm::audio::xdna2::resident_dev_test {
void set_host_factory(HostFactory factory) {
    hm::audio::xdna2::g_resident_dev_test_factory.store(factory, std::memory_order_release);
}
} // namespace hm::audio::xdna2::resident_dev_test
#endif

#if defined(HALOMESH_XDNA2_RESIDENT_DEV_CANDIDATE)
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_open(
    const hm_audio_shared_context_config_t *cfg, hm_audio_shared_context_t **out_ctx,
    char *err, size_t err_len) {
    try { return hm::audio::xdna2::shared_context_open_impl(cfg, out_ctx, err, err_len); }
    catch (...) { if (out_ctx) *out_ctx = nullptr; return HM_AUDIO_ERR_BACKEND; }
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_attach(
    hm_audio_shared_context_t *ctx, hm_audio_shared_caller_t *out_caller, char *err,
    size_t err_len) {
    try { return hm::audio::xdna2::shared_context_attach_impl(ctx, out_caller, err, err_len); }
    catch (...) { return HM_AUDIO_ERR_BACKEND; }
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_detach(
    hm_audio_shared_context_t *ctx, const hm_audio_shared_caller_t *caller, char *err,
    size_t err_len) {
    try { return hm::audio::xdna2::shared_context_detach_impl(ctx, caller, err, err_len); }
    catch (...) { return HM_AUDIO_ERR_BACKEND; }
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_transcribe(
    hm_audio_shared_context_t *ctx, const hm_audio_shared_caller_t *caller,
    const float *log_mel, int frames, const uint8_t *frame_mask, int num_mels,
    const char *language, int transcript_mode, char *out_text, size_t out_text_cap,
    char *err, size_t err_len) {
    try {
        return hm::audio::xdna2::shared_context_transcribe_impl(
            ctx, caller, log_mel, frames, frame_mask, num_mels, language, transcript_mode,
            out_text, out_text_cap, err, err_len);
    } catch (...) { return HM_AUDIO_ERR_BACKEND; }
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_status(
    hm_audio_shared_context_t *ctx, hm_audio_shared_context_status_t *out, char *err,
    size_t err_len) {
    try { return hm::audio::xdna2::shared_context_status_impl(ctx, out, err, err_len); }
    catch (...) { return HM_AUDIO_ERR_BACKEND; }
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_close(
    hm_audio_shared_context_t *ctx, char *err, size_t err_len) {
    try { return hm::audio::xdna2::shared_context_close_impl(ctx, err, err_len); }
    catch (...) { return HM_AUDIO_ERR_BACKEND; }
}
#else
static void shared_unavailable(char *err, size_t err_len) {
    const char *msg = "shared context ABI requires the resident dev candidate";
    if (err && err_len) {
        const size_t n = std::min(std::strlen(msg), err_len - 1);
        std::memcpy(err, msg, n);
        err[n] = 0;
    }
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_open(
    const hm_audio_shared_context_config_t *, hm_audio_shared_context_t **out_ctx,
    char *err, size_t err_len) {
    if (out_ctx) *out_ctx = nullptr;
    shared_unavailable(err, err_len);
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_attach(
    hm_audio_shared_context_t *, hm_audio_shared_caller_t *, char *err, size_t err_len) {
    shared_unavailable(err, err_len);
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_detach(
    hm_audio_shared_context_t *, const hm_audio_shared_caller_t *, char *err, size_t err_len) {
    shared_unavailable(err, err_len);
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_transcribe(
    hm_audio_shared_context_t *, const hm_audio_shared_caller_t *, const float *, int,
    const uint8_t *, int, const char *, int, char *, size_t, char *err, size_t err_len) {
    shared_unavailable(err, err_len);
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_status(
    hm_audio_shared_context_t *, hm_audio_shared_context_status_t *, char *err, size_t err_len) {
    shared_unavailable(err, err_len);
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
}
extern "C" HM_AUDIO_API hm_audio_status_t hm_audio_shared_context_close(
    hm_audio_shared_context_t *, char *err, size_t err_len) {
    shared_unavailable(err, err_len);
    return HM_AUDIO_ERR_NPU_UNAVAILABLE;
}
#endif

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
