#include "graph_runtime.hpp"
#include "graph_bias_runtime.hpp"
#include "rowops_runtime.hpp"
#include <cstdlib>
#include <cstring>

namespace hm::audio::xdna2 {
namespace {

class NativeGraph final : public NpuGraph, private RowTransport {
public:
    explicit NativeGraph(PluginContext &ctx) : ctx(ctx), runtime(ctx.executor) {}

    hm_audio_status_t initialize(const std::string &dir, RowManifest source, std::string &err) {
        auto &exec = ctx.executor;
        if (!exec.weights_resident() || !exec.is_ready() || exec.faulted() ||
            ctx.gemm.pinned_bytes < kActivationKvRingBytes || ctx.external_bytes) {
            err = "expected a newly loaded executor with a reserved activation ring";
            return HM_AUDIO_ERR_INVALID;
        }
        // This is an internal host integration path. Count every distinct
        // loaded context, even when dispatch is serialized. The public plugin
        // cannot request this path or relax its stock DPM0 cap.
        const bool fused = !ctx.gemm.fused.empty();
        const unsigned columns = exec.config().limits.active_cols;
        const auto physical = ctx.device.info().aie_cols;
        if (!physical || (2u + unsigned(fused)) * columns + 1 > physical) {
            err = "physical partition count unavailable or overcommitted";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        // Check already loaded units before allocating any additional context.
        // All six regular encoder buckets must share one unit for B binding.
        ContextActivationRequest request;
        request.phase = ContextPhase::Encode;
        request.require_proven = true;
        request.physical_col_cap = physical;
        request.active_slots = {XrtKernelSlot::Encoder1s, XrtKernelSlot::DecoderVerify};
        ContextActivationReport report;
        auto st = exec.validate_context_activation(request, report, err);
        if (st != HM_AUDIO_OK) return st;
        if (!report.all_proven || report.proven_total_cols != 2 * columns) {
            err = "cannot prove encoder and decoder partition widths";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (!load_row_package(dir, source, package, err)) return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        const auto extra = pinned_size(package.switches.size()) + pinned_size(sizeof(rowops::Input)) +
                           pinned_size(sizeof(rowops::Aux)) + pinned_size(sizeof(rowops::Output));
        const auto cap = exec.config().max_total_bo_bytes;
        if (extra > cap || ctx.gemm.pinned_bytes > cap - extra) {
            err = "slot 7 exceeds combined pinned budget";
            return HM_AUDIO_ERR_INVALID;
        }
        // One reservation. The runtime marshals rows through fixed slot-7
        // buffers, so the host ring requires no second XRT ring allocation.
        memory.reset(std::aligned_alloc(64, kActivationKvRingBytes));
        if (!memory) {
            err = "cannot allocate activation ring";
            return HM_AUDIO_ERR_BACKEND;
        }
        ring = std::make_unique<GraphRing>(GraphRing::View{
            static_cast<uint16_t *>(memory.get()), kActivationKvRingBytes / sizeof(uint16_t)});
        RowOpsInit init;
        init.instr_switches = package.switches;
        init.silu_bf16 = package.silu;
        init.sigmoid_f32.resize(package.sigmoid.size() * 2);
        std::memcpy(init.sigmoid_f32.data(), package.sigmoid.data(), init.sigmoid_f32.size());
        st = exec.load_rowops_unit(package.binary_path, package.binary.sha256,
                                        package.switches_path, err);
        if (st != HM_AUDIO_OK) return st;
        st = runtime.initialize(init, err);
        if (st != HM_AUDIO_OK) return st;
        ctx.gemm.pinned_bytes += extra;
        charged = extra;
        request.active_slots.push_back(XrtKernelSlot::RowOps);
        if (fused) {
            BiasPackage pkg;
            if (source != RowManifest::Combined || !load_bias_package(dir, columns, pkg, err))
                return HM_AUDIO_ERR_NPU_UNAVAILABLE;
            bias = std::make_unique<FusedProjections>(ctx);
            st = bias->initialize(pkg, err);
            if (st != HM_AUDIO_OK) return st;
            request.active_slots.push_back(XrtKernelSlot::BiasGemm);
        }
        st = exec.validate_context_activation(request, report, err);
        if (st != HM_AUDIO_OK) return st;
        if (!report.all_proven || report.proven_total_cols != (2u + unsigned(fused)) * columns + 1) {
            err = "loaded partitions cannot prove the requested physical widths";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        return HM_AUDIO_OK;
    }

    ~NativeGraph() override {
        runtime.close();
        ctx.gemm.pinned_bytes -= charged;
    }

    std::unique_ptr<NpuChunk> open(std::string &err) override {
        if (!runtime.is_open() || runtime.faulted() || (bias && !bias->ready())) {
            err = "required graph runtime unavailable";
            return {};
        }
        return make_graph_chunk(ctx.executor, ctx.gemm, ctx.weights, *ring, *this,
                                package.tables(), err);
    }

private:
    PluginContext &ctx;
    RowOpsRuntime runtime;
    RowPackage package;
    std::unique_ptr<FusedProjections> bias;
    std::unique_ptr<void, decltype(&std::free)> memory{nullptr, std::free};
    std::unique_ptr<GraphRing> ring;
    uint64_t charged = 0;

    hm_audio_status_t project_bias(std::string_view name, std::span<const uint16_t> src,
                                   std::span<uint16_t> dst, std::string &err) override {
        if (!bias) {
            err = "requested fused projection without slot 8";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        return bias->project(name, src, dst, err);
    }
    hm_audio_status_t read(uint64_t id, uint64_t offset, std::span<uint16_t> dst,
                           std::string &err) override {
        return runtime.read(id, offset, dst, err);
    }
    hm_audio_status_t submit(const rowops::Input &a, const rowops::Aux &b,
                             rowops::Output &out, std::string &err) override {
        return runtime.submit(a, b, out, err);
    }
};

} // namespace

hm_audio_status_t prepare_native_graph(PluginContext &ctx, const std::string &model_dir,
                                      const std::string &dir, RowManifest source, std::string &err) {
    if (ctx.graph || !ctx.sessions.empty() || ctx.open_chunk) {
        err = "graph setup must precede sessions";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!validate_graph_config(model_dir, err)) return HM_AUDIO_ERR_MODEL;
    auto graph = std::make_unique<NativeGraph>(ctx);
    auto st = graph->initialize(dir, source, err);
    if (st == HM_AUDIO_OK) ctx.graph = std::move(graph);
    return st;
}

} // namespace hm::audio::xdna2
