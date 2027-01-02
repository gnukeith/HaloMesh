#include "integration.hpp"
#include "graph_bias.hpp"

namespace hm::audio::xdna2 {
namespace {

bool reserve_bo(const XrtAotExecutor &exec, uint64_t &total, uint64_t bytes, std::string &err) {
    const auto aligned = pinned_size(bytes);
    const auto cap = exec.config().max_total_bo_bytes;
    if (!aligned || total > cap || aligned > cap - total) {
        err = "GEMM and resident BOs exceed pinned memory budget";
        return false;
    }
    total += aligned;
    return true;
}

} // namespace

bool plan_bias_pairs(const CohereWeightPlan &plan, std::map<std::string, BiasPair, std::less<>> &out,
                     std::string &err) {
    out.clear();
    if (!plan.includes_ctc_head || !validate_cohere_weight_plan(plan, err)) return false;
    std::map<std::string_view, const PlannedTensor *> all;
    for (auto t : resident_tensors(plan)) all.emplace(t->name, t);
    std::map<std::string, BiasPair, std::less<>> pairs;
    for (auto [name, t] : all) {
        if (!name.ends_with(".weight") || t->rank < 2 ||
            (t->bo != WeightBoId::Encoder && t->bo != WeightBoId::AuxCtc)) continue;
        // The depthwise stencils stay on slot 7. The first regular 3x3
        // convolution uses packed image patches with nine logical columns.
        if (name.ends_with(".depthwise_conv.weight") || name == "encoder.pre_encode.conv.2.weight" ||
            name == "encoder.pre_encode.conv.5.weight") continue;
        auto b = all.find(std::string(name.substr(0, name.size() - 6)) + "bias");
        if (b == all.end()) continue; // Unbiased Q, K and V.
        const auto n = t->shape[0];
        if (!n || t->bytes % (2ull * n) || t->bytes / (2ull * n) > UINT32_MAX) {
            err = "invalid fused matrix extent";
            return false;
        }
        const auto k = uint32_t(t->bytes / (2ull * n));
        if (b->second->rank != 1 || b->second->shape[0] != n || b->second->bo != t->bo ||
            !bias::Layout{1, 16, k, n == 14965 ? 15104u : n}.valid()) {
            err = "invalid fused tensor pair";
            return false;
        }
        pairs.emplace(t->name, BiasPair{t, b->second, k, n});
    }
    // Five front/CTC pairs plus nine projections per encoder block.
    if (pairs.size() != 5 + 9 * kEncoderLayerCount) {
        err = "incomplete fused encoder weight plan";
        return false;
    }
    out = std::move(pairs);
    return true;
}

hm_audio_status_t GemmBank::prepare(XrtAotExecutor &exec, const DpmPrograms &programs,
                                   std::string &err, EncoderBias mode) {
    const auto &limits = exec.config().limits;
    if (limits.power_mode != kDpm0PowerMode || limits.active_cols < 1 || limits.active_cols > 2 ||
        programs.cols != limits.active_cols || pinned_bytes ||
        !exec.pacing_policy().gpu_active || exec.faulted() || !exec.is_ready()) {
        err = "expected initialized, paced DPM0 executor";
        return HM_AUDIO_ERR_INVALID;
    }
    if (mode == EncoderBias::Fused && !plan_bias_pairs(exec.weight_plan(), fused, err))
        return HM_AUDIO_ERR_WEIGHTS;
    pinned_bytes = exec.weight_plan().total_pinned_bytes;
    for (unsigned i = 0; i < slots.size(); ++i) {
        const auto slot = XrtKernelSlot(i);
        const bool dec = xrt_slot_is_decoder(slot);
        const auto &shapes = dec ? programs.decoder : programs.encoder[i];
        std::vector<GemmBf16ShapeArtifact> specs;
        for (const auto &s : shapes) specs.push_back({s.key, s.artifact, s.m, s.k, s.n});
        if (specs.empty() || !slots[i].empty()) {
            err = "missing shapes or duplicate GEMM initialization";
            return HM_AUDIO_ERR_INVALID;
        }
        if (dec ? !validate_gemm_bf16_decoder_shapes(limits.active_cols, specs, err)
                : !validate_gemm_bf16_encoder_shapes(limits.active_cols, i, shapes[0].m, specs, err))
            return HM_AUDIO_ERR_INVALID;

        auto st = exec.install_gemm_bf16_abi(slot, err);
        if (st != HM_AUDIO_OK) return st;
        for (const auto &s : shapes) {
            // Fused graphs only use regular encoder GEMM for Q/K/V, the
            // bridge and cross K/V. Avoid unused A/C and instruction BOs.
            if (!dec && !fused.empty() && !(s.k == 768 && (s.n == 768 || s.n == 1024)) &&
                !(s.k == 1024 && s.n == 1024)) continue;
            const auto kind = dec ? GemmBf16LayoutKind::DecOne : GemmBf16LayoutKind::Encoder;
            GemmBf16ShapeSpec spec{kind, limits.active_cols, s.m, s.k, s.n};
            Projection p{};
            if (!make_gemm_bf16_layout(spec, p.layout, err)) return HM_AUDIO_ERR_INVALID;
            if (!reserve_bo(exec, pinned_bytes, s.switches.size(), err) ||
                !reserve_bo(exec, pinned_bytes, 2 * p.layout.a_elements, err) ||
                !reserve_bo(exec, pinned_bytes, 2 * p.layout.c_elements, err))
                return HM_AUDIO_ERR_INVALID;
            st = exec.register_gemm_bf16_shape(spec, slot, p.id, err);
            if (st != HM_AUDIO_OK) return st;
            st = exec.prepare_gemm_bf16_switches(p.id, s.switches.data(), s.switches.size(), err);
            if (st != HM_AUDIO_OK) return st;
            st = exec.allocate_gemm_bo(slot, kCohereGemmArgA, 2 * p.layout.a_elements,
                                       KernelBoFlag::HostOnly, p.a, err);
            if (st != HM_AUDIO_OK) return st;
            st = exec.allocate_gemm_bo(slot, kCohereGemmArgC, 2 * p.layout.c_elements,
                                       KernelBoFlag::HostOnly, p.c, err);
            if (st != HM_AUDIO_OK) return st;
            slots[i].push_back(p);
        }
    }
    return HM_AUDIO_OK;
}

hm_audio_status_t GemmBank::bind(XrtAotExecutor &exec, const PlannedTensor &t,
                                 std::span<const uint16_t> src, std::string &err) {
    // The fused runtime reads the canonical W and bias after commit.
    if (fused.contains(t.name)) return HM_AUDIO_OK;
    // Pointwise conv and the CTC head are [N,K,1]. Other convolutions need their own kernels.
    if (t.rank != 2 && !(t.rank == 3 && t.shape[2] == 1)) return HM_AUDIO_OK;
    const auto n = t.shape[0], k = t.shape[1];
    const bool dec = t.bo == WeightBoId::DecStep;
    const uint32_t padded = t.bo == WeightBoId::AuxCtc ? 15104u : n;
    if (!n || !k || src.size() != uint64_t(n) * k || weights.contains(t.name)) {
        err = "invalid or duplicate GEMM weight";
        return HM_AUDIO_ERR_WEIGHTS;
    }
    uint64_t handle = 0;
    for (unsigned i = 0; i < slots.size(); ++i) {
        const auto slot = XrtKernelSlot(i);
        if (xrt_slot_is_decoder(slot) != dec) continue;
        unsigned matched = 0;
        for (const auto &p : slots[i]) {
            if (p.layout.k_padded != k || p.layout.n_padded != padded) continue;
            if (!handle) {
                std::vector<uint16_t> bits;
                if (!pack_gemm_bf16_weights(p.layout, src.data(), n, k, bits, err))
                    return HM_AUDIO_ERR_WEIGHTS;
                const auto bytes = bits.size() * sizeof(uint16_t);
                if (!reserve_bo(exec, pinned_bytes, bytes, err)) return HM_AUDIO_ERR_INVALID;
                auto st = exec.allocate_gemm_bo(slot, kCohereGemmArgB, bytes,
                                                KernelBoFlag::HostOnly, handle, err);
                if (st != HM_AUDIO_OK) return st;
                st = exec.write_bo_range(handle, 0, bits.data(), bytes, err);
                if (st != HM_AUDIO_OK) return st;
            }
            // Refuse unshared slots. Six copies of the encoder would exceed the pinned cap.
            auto st = exec.bind_gemm_bf16_weights(p.id, handle, err);
            if (st != HM_AUDIO_OK) return st;
            ++matched;
        }
        if (matched != (dec ? 2u : 1u)) {
            err = "missing GEMM program for " + t.name;
            return HM_AUDIO_ERR_WEIGHTS;
        }
    }
    weights.emplace(t.name, Matrix{handle, k, n, padded, dec});
    return HM_AUDIO_OK;
}

hm_audio_status_t GemmBank::project(XrtAotExecutor &exec, std::string_view tensor,
                                    const OperationBudgetRequest &request, uint32_t rows,
                                    std::span<const uint16_t> in, std::vector<uint16_t> &out,
                                    std::string &err) const {
    const auto it = weights.find(tensor);
    if (it == weights.end() || !rows || in.size() != uint64_t(rows) * it->second.k ||
        !exec.weights_resident() || exec.faulted()) {
        err = "unavailable projection or invalid BF16 input shape";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &w = it->second;
    const auto index = w.decoder ? uint32_t(XrtKernelSlot::DecoderVerify) : request.bucket.bucket.index;
    if ((!w.decoder && (index >= kNumBuckets || request.kind != OperationKind::EncoderBucket ||
                        rows > request.bucket.bucket.enc_frames)) ||
        (w.decoder && (request.kind != OperationKind::DecoderVerify ||
                       uint64_t(request.batch_size) * request.verify_k != rows))) {
        err = "GEMM projection and operation budget disagree";
        return HM_AUDIO_ERR_INVALID;
    }
    for (const auto &p : slots[index]) {
        if (p.layout.k_padded != w.k || p.layout.n_padded != w.padded_n ||
            rows > p.layout.m_padded || (w.decoder && p.layout.m_padded != (rows <= 8 ? 8u : 16u)))
            continue;
        auto st = exec.pack_gemm_bf16_activation_into_bo(p.id, p.a, in.data(), rows, w.k, err);
        if (st != HM_AUDIO_OK) return st;
        auto budget = request;
        budget.host_dma_bytes = 2 * (p.layout.a_elements + p.layout.c_elements);
        st = exec.execute_gemm_bf16(p.id, w.handle, p.a, p.c, budget, err);
        if (st != HM_AUDIO_OK) return st;
        return exec.read_gemm_bf16_output_from_bo(p.id, p.c, rows, w.n, out, err);
    }
    err = "no matching GEMM shape";
    return HM_AUDIO_ERR_INVALID;
}

} // namespace hm::audio::xdna2
