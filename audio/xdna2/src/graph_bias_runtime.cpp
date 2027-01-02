#include "graph_bias_runtime.hpp"
#include <algorithm>
#include <cstring>
#include <set>

namespace hm::audio::xdna2 {

FusedProjections::~FusedProjections() {
    runtime.close();
    ctx.gemm.pinned_bytes -= charge;
}

hm_audio_status_t FusedProjections::initialize(const BiasPackage &pkg, std::string &err) {
    auto &exec = ctx.executor;
    const auto cols = exec.config().limits.active_cols;
    if (cols != pkg.cols || pkg.shapes.size() != 48 || !exec.weights_resident() ||
        ctx.gemm.fused.size() != 221 || runtime.is_open() || charge) {
        err = "inconsistent fused partition, shapes or weights";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t required = 0, logical = 0, loaded = 0;
    std::set<std::array<uint32_t, 3>> seen;
    for (const auto &s : pkg.shapes) {
        const bias::Layout layout{cols, s.m, s.k, s.n};
        if (!layout.valid() || !seen.insert({s.m, s.k, s.n}).second || s.switches.empty() ||
            s.switches.size() % 4 || s.switches.size() > kBiasGemmMaxSwitchesBytes) {
            err = "invalid fused program";
            return HM_AUDIO_ERR_INVALID;
        }
        logical += s.switches.size() + layout.a_bytes() + layout.c_bytes();
        loaded += s.switches.size();
        required += pinned_size(s.switches.size()) + pinned_size(layout.a_bytes()) +
                    pinned_size(layout.c_bytes());
    }
    for (const auto &[name, p] : ctx.gemm.fused) {
        const bias::Layout layout{cols, 16, p.k, p.n == 14965 ? 15104u : p.n};
        if (!layout.valid() || !p.matrix || !p.bias || ctx.gemm.weights.contains(name)) {
            err = "invalid or duplicated bias panel";
            return HM_AUDIO_ERR_WEIGHTS;
        }
        logical += layout.b_bytes();
        loaded += layout.b_bytes();
        required += pinned_size(layout.b_bytes());
    }
    const auto cap = exec.config().max_total_bo_bytes;
    if (ctx.external_bytes || required > cap || ctx.gemm.pinned_bytes > cap - required) {
        err = "combined host BO budget exceeded by slot 8";
        return HM_AUDIO_ERR_INVALID;
    }

    auto st = exec.load_bias_gemm_unit(cols, pkg.binary_path, pkg.binary.sha256, pkg.switches_path, err);
    if (st != HM_AUDIO_OK) return st;
    st = runtime.initialize(cols, err);
    if (st != HM_AUDIO_OK) return st;
    for (const auto &s : pkg.shapes) {
        auto &shape = shapes[{s.m, s.k, s.n}];
        st = runtime.register_shape({s.m, s.k, s.n}, shape.id, err);
        if (st != HM_AUDIO_OK) return st;
        st = runtime.prepare_switches(shape.id, s.switches.data(), s.switches.size(), err);
        if (st != HM_AUDIO_OK) return st;
        st = runtime.allocate_activation(shape.id, shape.a, err);
        if (st != HM_AUDIO_OK) return st;
        st = runtime.allocate_output(shape.id, shape.c, err);
        if (st != HM_AUDIO_OK) return st;
    }

    // Read only validated canonical spans. There is one M-independent B panel
    // per weight/bias pair, including the 3x3 front-end and CTC padding.
    std::vector<uint16_t> w, b, packed;
    auto read = [&](const PlannedTensor &t, std::vector<uint16_t> &out) {
        out.resize(t.bytes / 2);
        return exec.read_bo_range(ctx.weights[size_t(t.bo)], t.bo_offset, out.data(), t.bytes, err);
    };
    for (const auto &[name, p] : ctx.gemm.fused) {
        const auto n = p.n == 14965 ? 15104u : p.n;
        const auto &shape = shapes.at({16, p.k, n});
        st = read(*p.matrix, w);
        if (st != HM_AUDIO_OK) return st;
        st = read(*p.bias, b);
        if (st != HM_AUDIO_OK) return st;
        if (w.size() != uint64_t(p.n) * p.k || b.size() != p.n) {
            err = "wrong canonical fused tensor sizes";
            return HM_AUDIO_ERR_WEIGHTS;
        }
        if (!pack_bias_gemm_weights({cols, 16, p.k, n}, w.data(), b.data(), packed, err))
            return HM_AUDIO_ERR_WEIGHTS;
        auto &handle = handles[name];
        st = runtime.allocate_weights(shape.id, handle, err);
        if (st != HM_AUDIO_OK) return st;
        st = exec.write_bo_range(handle, 0, packed.data(), packed.size() * 2, err);
        if (st != HM_AUDIO_OK) return st;
        st = runtime.bind_weights(shape.id, handle, err);
        if (st != HM_AUDIO_OK) return st;
    }
    const auto report = runtime.memory_report();
    if (report.host_bo_bytes != logical || report.load_dma_bytes_total != loaded ||
        report.bound_weight_count != handles.size() ||
        report.live_shape_count != shapes.size()) {
        err = "fused runtime memory or binding count mismatch";
        return HM_AUDIO_ERR_BACKEND;
    }
    charge = required;
    ctx.gemm.pinned_bytes += charge;
    return HM_AUDIO_OK;
}

hm_audio_status_t FusedProjections::project(std::string_view name, std::span<const uint16_t> src,
                                          std::span<uint16_t> dst, std::string &err) {
    const auto weight = handles.find(name);
    const auto pair = ctx.gemm.fused.find(name);
    if (!ready() || weight == handles.end() || pair == ctx.gemm.fused.end()) {
        err = "fused projection is not bound";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto &p = pair->second;
    const auto n = p.n == 14965 ? 15104u : p.n;
    size_t remaining = src.size() / p.k;
    if (!remaining || src.size() % p.k || remaining > 112000 || dst.size() != remaining * p.n) {
        err = "invalid fused projection input";
        return HM_AUDIO_ERR_INVALID;
    }
    while (remaining) {
        const unsigned rows = std::min<size_t>(remaining, kBiasRows.back());
        unsigned m;
        if (!bias_gemm_mpad_for_chunk(rows, m, err)) return HM_AUDIO_ERR_INVALID;
        const auto &s = shapes.at({m, p.k, n});
        auto st = runtime.pack_activation(s.id, s.a, src.data(), rows, err);
        if (st != HM_AUDIO_OK) return st;
        st = runtime.execute(s.id, weight->second, s.a, s.c, err);
        if (st != HM_AUDIO_OK) return st;
        std::vector<uint16_t> cropped;
        st = runtime.read_output(s.id, s.c, rows, cropped, err);
        if (st != HM_AUDIO_OK) return st;
        if (cropped.size() != size_t(rows) * p.n) {
            err = "fused readback returned padded rows or columns";
            return HM_AUDIO_ERR_BACKEND;
        }
        std::copy(cropped.begin(), cropped.end(), dst.begin());
        ::explicit_bzero(cropped.data(), cropped.size() * 2);
        src = src.subspan(rows * p.k);
        dst = dst.subspan(rows * p.n);
        remaining -= rows;
    }
    return HM_AUDIO_OK;
}

} // namespace hm::audio::xdna2
