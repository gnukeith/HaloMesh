#include "graph_resident_internal.hpp"
#include "graph_runtime.hpp"
#include <cstring>

#ifdef HALOMESH_AUDIO_ALLOW_HOST_ROWOPS
#define hm_rowops hm_audio_host_rowops_kernel
#include "../kernels/rowops/rowops.cc"
#undef hm_rowops
#endif

namespace hm::audio::xdna2::graph {
namespace {
struct Temp {
    std::vector<uint16_t> bits;
    ~Temp() { if (!bits.empty()) ::explicit_bzero(bits.data(), bits.size() * 2); }
};
} // namespace

ResidentGraph::~ResidentGraph() {
    binder.close();
    if (ring) ctx.gemm.pinned_bytes = 0;
}

void ResidentGraph::check(hm_audio_status_t st) {
    if (st != HM_AUDIO_OK) throw Failure{st, why};
}

void ResidentGraph::initialize(XrtHostApi &api, const std::string &model_dir,
                               const std::string &package_dir) {
    const auto &cfg = ctx.executor.config();
    require(!ctx.device.is_open() && !ctx.executor.is_ready() && !ctx.executor.faulted() &&
            !ctx.graph && !ctx.open_chunk && ctx.sessions.empty() && !ctx.external_bytes &&
            !ctx.gemm.pinned_bytes && ctx.weights == ResidentBos{},
            "resident graph requires a fresh context");
    require(cfg.limits.active_cols == resident::physical_columns &&
            cfg.limits.power_mode == kDpm0PowerMode && ctx.pacer.policy().gpu_active &&
            ctx.pacer.policy().dram_cap_gbs_when_gpu_active == PacingPolicy{}.dram_cap_gbs_when_gpu_active &&
            ctx.executor.pacing_policy().gpu_active &&
            ctx.executor.pacing_policy().dram_cap_gbs_when_gpu_active ==
                ctx.pacer.policy().dram_cap_gbs_when_gpu_active &&
            validate_execution_clock(cfg.clock, why), "expected the fixed resident DPM0 policy");
    if (!validate_graph_config(model_dir, why)) throw Failure{HM_AUDIO_ERR_MODEL, why};
    if (!build_cohere_weight_plan(true, plan, why) || !plan_bias_pairs(plan, bank.fused, why))
        throw Failure{HM_AUDIO_ERR_WEIGHTS, why};
    // The binder registers instruction BOs as it opens. Even the maximum
    // instruction size must fit before asking it to create a single unit.
    require(plan.total_pinned_bytes <= cfg.max_total_bo_bytes &&
            cfg.max_single_bo_bytes >= kCombinedAudioMaxSwitchesBytes,
            "resident base plan exceeds configured BO limits");
    for (const auto &bo : plan.bos)
        require(!bo.used_bytes || bo.bo_bytes <= cfg.max_single_bo_bytes,
                "canonical weight BO exceeds configured limit");
    if (const char *raw = std::getenv("HALOMESH_AUDIO_HOST_ROWOPS")) {
        const std::string_view v(raw);
        if (v == "1") {
#ifdef HALOMESH_AUDIO_ALLOW_HOST_ROWOPS
            host_rowops = true;
#else
            throw Failure{HM_AUDIO_ERR_UNSUPPORTED,
                          "HALOMESH_AUDIO_HOST_ROWOPS=1 is disabled in production builds; "
                          "no CPU rowops fallback"};
#endif
        } else if (v != "0") {
            throw Failure{HM_AUDIO_ERR_INVALID,
                          "HALOMESH_AUDIO_HOST_ROWOPS must be 0 or 1"};
        }
    }
    std::string pace_err;
    if (!binder.set_execution_clock(cfg.clock, pace_err) ||
        !binder.set_pacing_policy(ctx.pacer.policy(), pace_err)) {
        throw Failure{HM_AUDIO_ERR_INVALID, pace_err};
    }
    binder.set_host_api(&api);
    check(binder.open_resident_package(package_dir, why));
    if (!programs.resolve(binder, why)) throw Failure{HM_AUDIO_ERR_NPU_UNAVAILABLE, why};
    charge(programs.instruction_pages);
    charge(kActivationKvRingBytes);
    upload(model_dir);
    bind_panels();
    packet_a = operand(3, sizeof(rowops::Input));
    packet_aux = allocate(4, sizeof(rowops::Aux));
    packet_c = operand(5, sizeof(rowops::Output));
    memory.reset(std::aligned_alloc(64, kActivationKvRingBytes));
    if (!memory) throw Failure{HM_AUDIO_ERR_BACKEND, "cannot allocate resident ring"};
    ring = std::make_unique<GraphRing>(GraphRing::View{
        static_cast<uint16_t *>(memory.get()), kActivationKvRingBytes / 2});
    ctx.gemm.pinned_bytes = reserved;
}

bool ResidentGraph::is_ready() const {
    return !failed && binder.is_open() && !binder.faulted() &&
           binder.columns_proven_by_xrt() &&
           binder.resident_info().partition.verified &&
           binder.resident_info().cols == resident::physical_columns &&
           ring != nullptr;
}

uint32_t ResidentGraph::active_cols() const {
    return is_ready() ? binder.resident_info().cols : 0u;
}

std::unique_ptr<NpuChunk> ResidentGraph::open(std::string &err) {
    if (failed || binder.faulted() || !binder.is_open() || !ring) {
        err = "resident graph unavailable after fault";
        return {};
    }
    try {
        auto fn = [this](std::string_view name, const OperationBudgetRequest &budget, uint32_t m,
                         In x, std::vector<uint16_t> &out, std::string &why) {
            return project(name, budget, m, x, out, why);
        };
        return std::make_unique<Chunk>(plan, bank, bos, ring->acquire(), static_cast<RowTransport &>(*this),
                                       programs.tables.tables(), fn);
    } catch (const Failure &e) {
        err = e.reason;
        return {};
    }
}

hm_audio_status_t ResidentGraph::read(uint64_t id, uint64_t off, Out out, std::string &err) {
    if (failed) return HM_AUDIO_ERR_BACKEND;
    auto st = binder.read_bo(id, off, out.data(), out.size_bytes(), err);
    if (st != HM_AUDIO_OK) failed = true;
    return st;
}

hm_audio_status_t ResidentGraph::submit(const rowops::Input &a, const rowops::Aux &b,
                                        rowops::Output &c, std::string &err) {
    if (failed || !rowops::valid_command(a.command)) {
        err = "invalid resident packet or faulted graph";
        return HM_AUDIO_ERR_BACKEND;
    }
#ifdef HALOMESH_AUDIO_ALLOW_HOST_ROWOPS
    if (host_rowops) {
        hm::audio::xdna2::rowops::hm_audio_host_rowops_kernel(&a, &b, &c);
        return HM_AUDIO_OK;
    }
#endif
    failed = true;
    auto st = binder.write_bo(packet_a, 0, &a, sizeof(a), err);
    if (st == HM_AUDIO_OK) st = binder.write_bo(packet_aux, 0, &b, sizeof(b), err);
    if (st == HM_AUDIO_OK) st = binder.dispatch(programs.packet, packet_a, packet_aux, packet_c, err);
    if (st == HM_AUDIO_OK) st = binder.read_bo(packet_c, 0, &c, sizeof(c), err);
    failed = st != HM_AUDIO_OK;
    return st;
}

void ResidentGraph::dispatch(const Panel &p, uint32_t slot, uint32_t padded, In x, Out y) {
    const ShapeKey key{slot, padded, p.k, p.padded};
    const auto spec = matrix_spec(key);
    const auto rows = x.size() / p.k;
    require(!failed && spec.family == p.family && spec.accepts(slot, rows) &&
            rows * p.k == x.size() && rows * p.n == y.size(), "resident dispatch shape mismatch");
    failed = true;
    kernel::Layout layout{};
    Temp panel, cropped;
    require(combined_gemm_layout(padded, p.k, p.padded, layout, why) &&
            combined_pack_activation(layout, x.data(), rows, p.k, panel.bits, why) &&
            panel.bits.size() * 2 == spec.a_bytes(), "invalid resident activation layout");
    const auto a = scratch.at({3, spec.a_bytes()}), c = scratch.at({5, spec.c_bytes()});
    check(binder.write_bo(a, 0, panel.bits.data(), spec.a_bytes(), why));
    check(binder.dispatch(programs.ids.at(key), a, p.handle, c, why));
    ::explicit_bzero(panel.bits.data(), spec.a_bytes());
    panel.bits.resize(spec.c_bytes() / 2);
    check(binder.read_bo(c, 0, panel.bits.data(), spec.c_bytes(), why));
    if (!combined_unpack_output(layout, panel.bits.data(), rows, p.n, cropped.bits, why) ||
        cropped.bits.size() != y.size() ||
        std::any_of(cropped.bits.begin(), cropped.bits.end(),
                    [](uint16_t v) { return (v & 0x7f80u) == 0x7f80u; }))
        throw Failure{HM_AUDIO_ERR_BACKEND, "invalid resident matrix readback"};
    std::copy(cropped.bits.begin(), cropped.bits.end(), y.begin());
    failed = false;
}

hm_audio_status_t ResidentGraph::project(std::string_view name, const OperationBudgetRequest &budget,
                                         uint32_t rows, In x, std::vector<uint16_t> &out,
                                         std::string &) {
    const auto &p = panels.at(name);
    const bool dec = p.family == resident::Family::Decoder;
    require(rows && x.size() == size_t(rows) * p.k &&
            (dec ? budget.kind == OperationKind::DecoderVerify && budget.batch_size == 1 &&
                   rows == budget.verify_k && rows <= kMaxCtcVerifyK
                 : budget.kind == OperationKind::EncoderBucket && rows == budget.bucket.valid_enc_frames &&
                   budget.bucket.bucket.index < kNumBuckets), "invalid resident projection budget");
    const auto slot = dec ? 6u : budget.bucket.bucket.index;
    out.resize(size_t(rows) * p.n);
    dispatch(p, slot, dec ? 16 : resident_m[slot], x, out);
    return HM_AUDIO_OK;
}

hm_audio_status_t ResidentGraph::project_bias(std::string_view name, In x, Out y, std::string &) {
    const auto &p = panels.at(name);
    auto rows = x.size() / p.k;
    require(p.family == resident::Family::Bias && rows && rows <= 112000 &&
            x.size() == rows * p.k && y.size() == rows * p.n, "invalid resident bias request");
    while (rows) {
        const auto count = std::min<size_t>(rows, resident_m.back());
        const auto m = *std::lower_bound(resident_m.begin(), resident_m.end(), count);
        dispatch(p, 8, m, x.first(count * p.k), y.first(count * p.n));
        x = x.subspan(count * p.k);
        y = y.subspan(count * p.n);
        rows -= count;
    }
    return HM_AUDIO_OK;
}

bool host_rowops_compiled_in() {
#ifdef HALOMESH_AUDIO_ALLOW_HOST_ROWOPS
    return true;
#else
    return false;
#endif
}

hm_audio_status_t prepare_resident_host_graph(PluginContext &ctx, XrtHostApi &api,
                                             const std::string &model, const std::string &dir,
                                             std::string &err) {
    try {
        auto graph = std::make_unique<ResidentGraph>(ctx);
        graph->initialize(api, model, dir);
        ctx.graph = std::move(graph);
        err.clear();
        return HM_AUDIO_OK;
    } catch (const Failure &e) {
        err = e.reason;
        return e.code;
    } catch (const std::exception &e) {
        err = e.what();
        return HM_AUDIO_ERR_BACKEND;
    }
}

} // namespace hm::audio::xdna2::graph
