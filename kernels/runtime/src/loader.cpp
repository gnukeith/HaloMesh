#include "runtime_internal.hpp"
#include "vision_shard.hpp"

#include <openssl/sha.h>
#include <hip/hip_runtime.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <string_view>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

namespace hmrt {

static uint32_t itemsize(DType d) {
    switch (d) {
    case DType::BF16: return 2;
    case DType::F32: return 4;
    case DType::F8: case DType::I8: case DType::E8M0: return 1;
    case DType::I64: return 8;
    default: return 0;
    }
}
static DType dtype_from_name(const std::string &s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F32") return DType::F32;
    if (s == "F8_E4M3") return DType::F8;
    if (s == "F8_E8M0") return DType::E8M0;
    if (s == "I8") return DType::I8;
    if (s == "I64") return DType::I64;
    return DType::OTHER;
}
static DType dtype_from_code(uint32_t c) {
    switch (c) {
    case HM_HMIDX_DTYPE_BF16: return DType::BF16;
    case HM_HMIDX_DTYPE_F32: return DType::F32;
    case HM_HMIDX_DTYPE_I8: return DType::I8;
    case HM_HMIDX_DTYPE_F8_E4M3: return DType::F8;
    case HM_HMIDX_DTYPE_F8_E8M0: return DType::E8M0;
    case HM_HMIDX_DTYPE_I64: return DType::I64;
    default: return DType::OTHER;
    }
}

static void kv_extents(int rank, uint32_t *local, uint32_t *off) {
    int q[3], c[3];
    split32_extents(kQLora, q);
    split32_extents(kQLora + kKVDim, c);
    uint32_t cursor = 0;
    for (int r = 0; r < 3; ++r) {
        uint32_t ext = uint32_t(c[r] - q[r]);
        if (r == rank) {
            *local = ext;
            *off = cursor;
        }
        cursor += ext;
    }
}

using Layout = std::unordered_map<std::string, IndexTensor>;

// Generate the canonical name set and the actual bindings from the same TP rules.
// Packed expert offsets use physical bytes, including for the 24-column scales.
static bool dfly_table(uint32_t rank, ModelWeights::DflyW &w, Layout *layout,
                       const std::unordered_map<std::string, TensorRef> *refs) {
    bool ok = true;
    int layer = -1, expert = -1;
    auto tensor = [&](const std::string &name, uint32_t rows, uint32_t cols = 1,
                      DType dtype = DType::BF16, int axis = 0, int group = -1) {
        std::string key = "model." + name;
        if (refs) {
            auto it = refs->find(key);
            if (it != refs->end()) return it->second;
            ok = false;
            return TensorRef{};
        }
        auto &t = (*layout)[key];
        t.glob_rows = t.local_rows = rows;
        t.glob_cols = t.local_cols = cols;
        t.dtype = dtype;
        t.scale = dtype == DType::E8M0;
        t.layer = layer;
        t.expert = expert;
        t.axis = axis;
        t.replicated = !axis;
        if (axis) {
            uint32_t dim = axis == 1 ? rows : cols;
            uint32_t &offset = axis == 1 ? t.row_off : t.col_off;
            uint32_t &local = axis == 1 ? t.local_rows : t.local_cols;
            if (group >= 0) {
                int first, count;
                group_alloc(group, rank, &first, &count);
                offset = first * (dim / kOGroups);
                local = count * (dim / kOGroups);
            } else if (expert >= 0) {
                local = dim / 3;
                offset = rank * local;
            } else {
                int widths[3];
                split32_extents(dim, widths);
                offset = split32_offset(dim, rank);
                local = widths[rank];
            }
        }
        return TensorRef{};
    };
    constexpr auto bf = DType::BF16, fp = DType::F32;
    w.final_norm = tensor("final_norm.weight", kHidden);
    w.enorm = tensor("mtp_fusion.enorm.weight", kHidden);
    w.hnorm = tensor("mtp_fusion.hnorm.weight", kHidden);
    w.gate = tensor("mtp_fusion.gate", kHidden);
    w.eh_proj = tensor("mtp_fusion.eh_proj.weight", kHidden, 2*kHidden, bf, 2);
    auto attention = [&](ModelWeights::LayerW &a, std::string p, int g, bool corr) {
        group_alloc(g, rank, &a.first_group, &a.n_groups);
        a.local_heads = a.n_groups * kHeadsPerGroup;
        a.wq_a = tensor(p + (corr ? "q_in.weight" : "wq_a.weight"), kQLora, corr ? 10240 : 5120);
        a.wkv = tensor(p + (corr ? "kv_in.weight" : "wkv.weight"), kKVDim, corr ? 10240 : 5120);
        a.q_norm = tensor(p + "q_norm.weight", kQLora);
        a.kv_norm = tensor(p + "kv_norm.weight", kKVDim);
        a.wq_b = tensor(p + "wq_b.weight", kHeads*kHeadDim, kQLora, bf, 1, g);
        a.sink = tensor(p + "attn_sink", kHeads, 1, fp, 1, g);
        a.wo_a = tensor(p + "wo_a.weight", kOGroups*kOLora, kGroupRows, bf, 1, g);
        a.wo_b = tensor(p + "wo_b.weight", kHidden, kOGroups*kOLora, bf, 2, g);
    };
    std::string hc = "hidden_correction.";
    w.hidden_norm = tensor(hc + "hidden_norm.weight", kHidden);
    w.embed_norm = tensor(hc + "embed_norm.weight", kHidden);
    w.gate_proj = tensor(hc + "gate_proj.weight", kHidden, 2*kHidden, bf, 1);
    w.up_proj = tensor(hc + "up_proj.weight", kHidden, 2*kHidden, bf, 1);
    w.down_proj = tensor(hc + "down_proj.weight", kHidden, kHidden, bf, 2);
    hc += "attention.";
    attention(w.correction, hc, 0, true);
    w.block_gate = tensor(hc + "block_gate.weight", kHeads, 2*kHidden, bf, 1, 0);
    w.block_sink = tensor(hc + "block_sink", kHeads, 1, fp, 1, 0);
    w.rel_bias = tensor(hc + "block_rel_bias", kHeads, 16, fp, 1, 0);
    w.gate_bias = tensor(hc + "block_gate_bias", kHeads, 16, fp, 1, 0);
    for (layer = 0; layer < 3; ++layer) {
        auto &a = w.layers[layer];
        std::string p = "layers." + std::to_string(layer) + ".";
        attention(a, p + "attn.", layer, false);
        a.attn_norm = tensor(p + "attn_norm.weight", kHidden);
        a.ffn_norm = tensor(p + "ffn_norm.weight", kHidden);
        a.hc_attn_fn = tensor(p + "hc_attn_fn", 24, kHcDim, fp);
        a.hc_ffn_fn = tensor(p + "hc_ffn_fn", 24, kHcDim, fp);
        a.hc_attn_base = tensor(p + "hc_attn_base", 24, 1, fp);
        a.hc_ffn_base = tensor(p + "hc_ffn_base", 24, 1, fp);
        a.hc_attn_scale = tensor(p + "hc_attn_scale", 3, 1, fp);
        a.hc_ffn_scale = tensor(p + "hc_ffn_scale", 3, 1, fp);
        p += "ffn.";
        a.experts_count = kMtpExperts;
        a.moe_topk = kMtpTopK;
        a.gate_w = tensor(p + "gate.weight", kMtpExperts, kHidden);
        a.gate_bias = tensor(p + "gate.bias", kMtpExperts, 1, fp);
        a.gate_bias_vl = tensor(p + "gate.bias_vl", kMtpExperts, 1, fp);
        a.gate_bias_all = reinterpret_cast<const float *>(a.gate_bias.ptr);
        a.sh_w1 = tensor(p + "shared_experts.w1.weight", kMoeInter, kHidden, bf, 1);
        a.sh_w3 = tensor(p + "shared_experts.w3.weight", kMoeInter, kHidden, bf, 1);
        a.sh_w2 = tensor(p + "shared_experts.w2.weight", kHidden, kMoeInter, bf, 2);
        for (expert = 0; expert < kMtpExperts; ++expert) {
            std::string ep = p + "experts." + std::to_string(expert) + ".";
            auto pair = [&](std::string proj, uint32_t r, uint32_t k, int axis) {
                auto mat = tensor(ep + proj + ".weight", r, k/2, DType::I8, axis);
                auto scale = tensor(ep + proj + ".scale", r, k/32, DType::E8M0, axis);
                return hm_weights{mat.ptr, scale.ptr};
            };
            a.experts.push_back({pair("w1", kMoeInter, kHidden, 1),
                                 pair("w3", kMoeInter, kHidden, 1),
                                 pair("w2", kHidden, kMoeInter, 2)});
        }
        expert = -1;
    }
    return ok;
}

bool bind_dfly(ModelWeights &w, uint32_t rank) {
    w.dfly = std::make_unique<ModelWeights::DflyW>();
    return dfly_table(rank, *w.dfly, nullptr, &w.tensors);
}

static bool resolve_dfly(uint32_t rank, IndexTensor &t, bool binary) {
    static const auto layouts = [] {
        std::array<Layout, 3> tables;
        for (uint32_t i = 0; i < 3; ++i) {
            ModelWeights::DflyW w;
            dfly_table(i, w, &tables[i], nullptr);
        }
        return tables;
    }();
    auto it = layouts[rank].find(t.name);
    if (it == layouts[rank].end()) return false;
    const auto &ref = it->second;
    if (t.axis != ref.axis || t.replicated != ref.replicated || t.dtype != ref.dtype ||
        (binary && (t.scale != ref.scale || t.layer != ref.layer || t.expert != ref.expert)))
        return false;
    t.glob_rows = ref.glob_rows;
    t.glob_cols = ref.glob_cols;
    t.local_rows = ref.local_rows;
    t.local_cols = ref.local_cols;
    t.row_off = ref.row_off;
    t.col_off = ref.col_off;
    t.scale = ref.scale;
    t.layer = ref.layer;
    t.expert = ref.expert;
    return true;
}

static bool dspine2_table(uint32_t rank, ModelWeights::Dspine2W &w, Layout *layout,
                          const std::unordered_map<std::string, TensorRef> *refs) {
    bool ok = true;
    int layer = -1, expert = -1;
    auto tensor = [&](const std::string &name, uint32_t rows, uint32_t cols = 1,
                      DType dtype = DType::BF16, int axis = 0, int group = -1,
                      uint32_t scale_div = 1) {
        if (refs) {
            auto it = refs->find(name);
            if (it != refs->end()) return it->second;
            ok = false;
            return TensorRef{};
        }
        auto &t = (*layout)[name];
        t.glob_rows = t.local_rows = rows;
        t.glob_cols = t.local_cols = cols;
        t.dtype = dtype;
        t.scale = dtype == DType::E8M0;
        t.layer = layer;
        t.expert = expert;
        t.axis = axis;
        t.replicated = !axis;
        if (axis) {
            uint32_t dim = axis == 1 ? rows : cols;
            uint32_t &offset = axis == 1 ? t.row_off : t.col_off;
            uint32_t &local = axis == 1 ? t.local_rows : t.local_cols;
            if (group >= 0) {
                int first, count;
                group_alloc(group, rank, &first, &count);
                offset = uint32_t(first) * (dim / kOGroups);
                local = uint32_t(count) * (dim / kOGroups);
            } else if (expert >= 0) {
                local = dim / 3;
                offset = rank * local;
            } else {
                uint32_t logical_dim = dim * scale_div;
                int widths[3];
                split32_extents(int(logical_dim), widths);
                offset = uint32_t(split32_offset(int(logical_dim), int(rank))) / scale_div;
                local = uint32_t(widths[rank]) / scale_div;
            }
        }
        return TensorRef{};
    };
    constexpr auto bf = DType::BF16, fp = DType::F32, f8 = DType::F8, e8 = DType::E8M0;
    for (uint32_t i = 0; i < kDspine2AuxLayers; ++i)
        w.aux_norms[i] = tensor("aux_hidden_fusion.aux_norms." + std::to_string(i) + ".weight", kHidden);
    w.aux_l40_norm = tensor("aux_hidden_fusion.l40_norm.weight", kHidden);
    w.aux_down = tensor("aux_hidden_fusion.down.weight", kDspine2AuxRank, kDspine2AuxLayers * kHidden, bf, 1);
    w.aux_gate = tensor("aux_hidden_fusion.gate.weight", kDspine2AuxRank, kHidden, bf, 1);
    w.aux_gate_bias = tensor("aux_hidden_fusion.gate.bias", kDspine2AuxRank, 1, bf, 1);
    w.aux_up = tensor("aux_hidden_fusion.up.weight", kHidden, kDspine2AuxRank, bf, 2);

    const std::string sb = "selected_prefix_bridge.";
    w.core_ids = tensor(sb + "core_ids", kDspine2CoreK, 1, DType::I64);
    w.raw_inv_temp = tensor(sb + "fp32_controls.raw_inv_temp", 2, 1, fp);
    w.read_res_scales = tensor(sb + "fp32_controls.read_res_scales", 2, 1, fp);
    w.write_scales = tensor(sb + "fp32_controls.write_scales", 2, 1, fp);
    w.tail_scales = tensor(sb + "fp32_controls.tail_scales", 3, 1, fp);
    w.rec_gate_biases = tensor(sb + "fp32_controls.rec_gate_biases", 1, kDspine2SpineDim, fp);
    for (int h = 0; h < 2; ++h) {
        std::string hs = std::to_string(h);
        w.emb_norms[h] = tensor(sb + "emb_norms." + hs + ".weight", kHidden);
        w.read_norms[h] = tensor(sb + "read_norms." + hs + ".weight", kHidden);
        w.state_norms[h] = tensor(sb + "state_norms." + hs + ".weight", kHidden);
        w.read_down[h] = tensor(sb + "read_down." + hs + ".weight", kDspine2TransRank, kHidden, bf, 1);
        w.read_gate[h] = tensor(sb + "read_gate." + hs + ".weight", kDspine2TransRank, kHidden, bf, 1);
        w.read_up[h] = tensor(sb + "read_up." + hs + ".weight", kHidden, kDspine2TransRank, bf, 2);
        w.write_projs[h] = tensor(sb + "write_projs." + hs + ".weight", kHidden, kDspine2SpineDim, bf, 2);
    }
    w.spine_pfx_q = tensor(sb + "spine_pfx_q.weight", kDspine2SpineDim, kHidden, bf, 2);
    w.spine_pfx_k = tensor(sb + "spine_pfx_k.weight", kDspine2SpineDim, kHidden, bf, 2);
    w.spine_pfx_v = tensor(sb + "spine_pfx_v.weight", kDspine2SpineDim, kHidden, bf, 2);
    w.tail_h_norm = tensor(sb + "tail_h_norm.weight", kHidden);
    w.tail_embed_norm = tensor(sb + "tail_embed_norm.weight", kHidden);
    w.tail_gate_proj = tensor(sb + "tail_gate_proj.weight", kDspine2TailInter, 2 * kHidden, bf, 1);
    w.tail_up_proj = tensor(sb + "tail_up_proj.weight", kDspine2TailInter, 2 * kHidden, bf, 1);
    w.tail_down_proj = tensor(sb + "tail_down_proj.weight", kHidden, kDspine2TailInter, bf, 2);

    for (layer = 0; layer < 3; ++layer) {
        auto &a = w.layers[layer];
        std::string p = "mtp." + std::to_string(layer) + ".";
        group_alloc(layer, int(rank), &a.first_group, &a.n_groups);
        a.local_heads = uint32_t(a.n_groups) * kHeadsPerGroup;
        a.wq_a = tensor(p + "attn.wq_a.weight", kQLora, kHidden, f8);
        a.wq_a_scale = tensor(p + "attn.wq_a.scale", kQLora / 32, kHidden / 32, e8);
        a.wkv = tensor(p + "attn.wkv.weight", kKVDim, kHidden, f8);
        a.wkv_scale = tensor(p + "attn.wkv.scale", kKVDim / 32, kHidden / 32, e8);
        a.q_norm = tensor(p + "attn.q_norm.weight", kQLora);
        a.kv_norm = tensor(p + "attn.kv_norm.weight", kKVDim);
        a.wq_b = tensor(p + "attn.wq_b.weight", kHeads * kHeadDim, kQLora, f8, 1, layer);
        a.wq_b_scale = tensor(p + "attn.wq_b.scale", (kHeads * kHeadDim) / 32, kQLora / 32, e8, 1, layer);
        a.sink = tensor(p + "attn.attn_sink", kHeads, 1, fp, 1, layer);
        a.wo_a = tensor(p + "attn.wo_a.weight", kOGroups * kOLora, kGroupRows, f8, 1, layer);
        a.wo_a_scale = tensor(p + "attn.wo_a.scale", (kOGroups * kOLora) / 32, kGroupRows / 32, e8, 1, layer);
        a.wo_b = tensor(p + "attn.wo_b.weight", kHidden, kOGroups * kOLora, f8, 2, layer);
        a.wo_b_scale = tensor(p + "attn.wo_b.scale", kHidden / 32, (kOGroups * kOLora) / 32, e8, 2, layer);
        a.wq_a_fp8 = a.wq_b_fp8 = a.wkv_fp8 = a.wo_a_fp8 = a.wo_b_fp8 = true;
        w.swa_in_norm[layer] = tensor(p + "attn.swa_in_norm.weight", kHidden);
        w.swa_wkv[layer] = tensor(p + "attn.swa_wkv.weight", kKVDim, kHidden, bf, 2);
        w.swa_kv_norm[layer] = tensor(p + "attn.swa_kv_norm.weight", kKVDim);
        w.swa_gate[layer] = tensor(p + "attn.swa_gate", kKVDim);
        a.attn_norm = tensor(p + "attn_norm.weight", kHidden);
        a.ffn_norm = tensor(p + "ffn_norm.weight", kHidden);
        a.hc_attn_fn = tensor(p + "hc_attn_fn", 24, kHcDim, fp);
        a.hc_ffn_fn = tensor(p + "hc_ffn_fn", 24, kHcDim, fp);
        a.hc_attn_base = tensor(p + "hc_attn_base", 24, 1, fp);
        a.hc_ffn_base = tensor(p + "hc_ffn_base", 24, 1, fp);
        a.hc_attn_scale = tensor(p + "hc_attn_scale", 3, 1, fp);
        a.hc_ffn_scale = tensor(p + "hc_ffn_scale", 3, 1, fp);
        if (layer == 0) {
            w.enorm = tensor(p + "mtp_fusion.enorm.weight", kHidden);
            w.hnorm = tensor(p + "mtp_fusion.hnorm.weight", kHidden);
            w.gate = tensor(p + "mtp_fusion.gate", kHidden);
            w.eh_proj = tensor(p + "mtp_fusion.eh_proj.weight", kHidden, 2 * kHidden, bf, 2);
            w.slot_embed = tensor(p + "slot_conv.slot_embed", kHidden, kDspine2Block - 1, bf);
            w.ctx_enorm = tensor(p + "ctx_slot_init.enorm.weight", kHidden);
            w.ctx_hnorm = tensor(p + "ctx_slot_init.hnorm.weight", kHidden);
            w.ctx_down = tensor(p + "ctx_slot_init.down.weight", (kDspine2Block - 1) * kDspine2CtxRank, 2 * kHidden, bf, 2);
            for (int j = 0; j < kDspine2Block - 1; ++j)
                w.ctx_up[j] = tensor(p + "ctx_slot_init.up." + std::to_string(j) + ".weight", kHidden, kDspine2CtxRank, bf, 2);
        }
        if (layer == 2) w.final_norm = tensor(p + "norm.weight", kHidden);
        std::string fp_pre = p + "ffn.";
        a.experts_count = kMtpExperts;
        a.moe_topk = kMtpTopK;
        a.gate_w = tensor(fp_pre + "gate.weight", kMtpExperts, kHidden);
        a.gate_bias = tensor(fp_pre + "gate.bias", kMtpExperts, 1, fp);
        a.gate_bias_all = reinterpret_cast<const float *>(a.gate_bias.ptr);
        a.sh_w1 = tensor(fp_pre + "shared_experts.w1.weight", kMoeInter, kHidden, f8, 1);
        a.sh_s1 = tensor(fp_pre + "shared_experts.w1.scale", kMoeInter / 32, kHidden / 32, e8, 1, -1, 32);
        a.sh_w3 = tensor(fp_pre + "shared_experts.w3.weight", kMoeInter, kHidden, f8, 1);
        a.sh_s3 = tensor(fp_pre + "shared_experts.w3.scale", kMoeInter / 32, kHidden / 32, e8, 1, -1, 32);
        a.sh_w2 = tensor(fp_pre + "shared_experts.w2.weight", kHidden, kMoeInter, f8, 2);
        a.sh_s2 = tensor(fp_pre + "shared_experts.w2.scale", kHidden / 32, kMoeInter / 32, e8, 2, -1, 32);
        if (refs) {
            a.experts.resize(kMtpExperts + 1);
            a.experts_u2.clear();
        }
        for (expert = 0; expert < kMtpExperts; ++expert) {
            std::string ep = fp_pre + "experts." + std::to_string(expert) + ".";
            TensorRef w1 = tensor(ep + "w1.weight", kMoeInter, kHidden / 2, DType::I8, 1);
            TensorRef s1 = tensor(ep + "w1.scale", kMoeInter, kHidden / 32, e8, 1);
            TensorRef w3 = tensor(ep + "w3.weight", kMoeInter, kHidden / 2, DType::I8, 1);
            TensorRef s3 = tensor(ep + "w3.scale", kMoeInter, kHidden / 32, e8, 1);
            TensorRef w2 = tensor(ep + "w2.weight", kHidden, kMoeInter / 2, DType::I8, 2);
            TensorRef s2 = tensor(ep + "w2.scale", kHidden, kMoeInter / 32, e8, 2);
            if (refs) {
                bool packed = s1.scales2.codes != nullptr;
                if (packed != bool(s3.scales2.codes) || packed != bool(s2.scales2.codes) ||
                    (expert && packed != !a.experts_u2.empty())) {
                    ok = false;
                } else if (packed) {
                    hm_expert_u2 u{{w1.ptr, s1.scales2}, {w3.ptr, s3.scales2}, {w2.ptr, s2.scales2}};
                    if (!hm::valid_u2(u.w1) || !hm::valid_u2(u.w3) || !hm::valid_u2(u.w2)) ok = false;
                    a.experts_u2.push_back(u);
                    a.experts[expert] = {};
                } else {
                    a.experts[expert] = hm_expert{{w1.ptr, s1.ptr}, {w3.ptr, s3.ptr}, {w2.ptr, s2.ptr}};
                }
            }
        }
        if (refs) {
            a.experts[kMtpExperts] = hm_expert{{a.sh_w1.ptr, a.sh_s1.ptr},
                                               {a.sh_w3.ptr, a.sh_s3.ptr},
                                               {a.sh_w2.ptr, a.sh_s2.ptr}};
        }
        expert = -1;
    }
    return ok;
}

bool bind_dspine2(ModelWeights &w, uint32_t rank) {
    w.dspine2 = std::make_unique<ModelWeights::Dspine2W>();
    return dspine2_table(rank, *w.dspine2, nullptr, &w.tensors);
}

static bool resolve_dspine2(uint32_t rank, IndexTensor &t, bool binary) {
    static const auto layouts = [] {
        std::array<Layout, 3> tables;
        for (uint32_t i = 0; i < 3; ++i) {
            ModelWeights::Dspine2W w;
            dspine2_table(i, w, &tables[i], nullptr);
        }
        return tables;
    }();
    auto it = layouts[rank].find(t.name);
    if (it == layouts[rank].end()) return false;
    const auto &ref = it->second;
    if (t.axis != ref.axis || t.replicated != ref.replicated || t.dtype != ref.dtype ||
        (binary && (t.scale != ref.scale || t.layer != ref.layer || t.expert != ref.expert)))
        return false;
    t.glob_rows = ref.glob_rows;
    t.glob_cols = ref.glob_cols;
    t.local_rows = ref.local_rows;
    t.local_cols = ref.local_cols;
    t.row_off = ref.row_off;
    t.col_off = ref.col_off;
    t.scale = ref.scale;
    t.layer = ref.layer;
    t.expert = ref.expert;
    return true;
}

/* Resolve global/local shapes and shard offsets for one tensor name. */
static bool resolve_layout(const std::string &name, uint32_t rank, IndexTensor &t) {
    uint32_t gr = 1, gc = 1, lr = 1, lc = 1, ro = 0, co = 0;
    int axis = 0;
    bool rep = t.replicated;
    t.scale = t.dtype == DType::E8M0 || (name.size() > 6 && name.compare(name.size() - 6, 6, ".scale") == 0);
    auto full = [&](uint32_t r, uint32_t c) { gr = lr = r; gc = lc = c; ro = co = 0; axis = 0; };
    auto flat = [&](uint64_t total) {
        uint64_t e[3];
        flat_extents(total, e);
        gr = uint32_t(total > 0xffffffffu ? 0xffffffffu : total);
        gc = 1;
        lr = uint32_t(e[rank]);
        lc = 1;
        ro = 0;
        co = 0;
        axis = 3;
    };
    auto row32 = [&](uint32_t rows, uint32_t cols, uint32_t scale_div = 1) {
        int ext[3];
        split32_extents(int(rows), ext);
        gr = rows; gc = cols;
        lr = uint32_t(ext[rank]) / scale_div;
        lc = cols;
        ro = uint32_t(split32_offset(int(rows), int(rank))) / scale_div;
        co = 0;
        axis = 1;
    };
    auto rowsany = [&](uint32_t rows, uint32_t cols) {
        uint32_t base = rows / 3, rem = rows % 3;
        gr = rows; gc = cols;
        lr = base + (rank < rem ? 1 : 0);
        lc = cols;
        ro = uint32_t(split_rows_any_offset(int(rows), int(rank)));
        co = 0;
        axis = 1;
    };
    auto group_row = [&](int L, uint32_t rows, uint32_t cols, uint32_t units) {
        int fg, ng;
        group_alloc(L, int(rank), &fg, &ng);
        gr = rows; gc = cols;
        lr = uint32_t(ng) * units;
        lc = cols;
        ro = uint32_t(fg) * units;
        co = 0;
        axis = 1;
    };
    auto group_col = [&](int L, uint32_t rows, uint32_t cols, uint32_t units) {
        int fg, ng;
        group_alloc(L, int(rank), &fg, &ng);
        gr = rows; gc = cols;
        lr = rows;
        lc = uint32_t(ng) * units;
        ro = 0;
        co = uint32_t(fg) * units;
        axis = 2;
    };
    auto engram_col = [&](uint32_t rows, uint32_t cols, uint32_t local_cols) {
        gr = rows; gc = cols; lr = rows; lc = local_cols; ro = 0; co = 0; axis = 2;
    };

    if (name == "embed.weight") {
        gr = kVocab; gc = kHidden;
        int ext[3]; split32_extents(kHidden, ext);
        lr = kVocab; lc = uint32_t(ext[rank]);
        ro = 0; co = uint32_t(split32_offset(kHidden, int(rank))); axis = 2;
    } else if (name == "head.weight") {
        row32(kVocab, kHidden);
    } else if (name == "norm.weight") {
        full(kHidden, 1); lc = 1;
    } else if (name == "image_start" || name == "image_end" || name == "image_newline") {
        flat(kHidden);
    } else if (name == "aligner.w1.weight") {
        flat(uint64_t(kHidden) * 9216);
    } else if (name == "aligner.w1.bias" || name == "aligner.w2.bias") {
        flat(kHidden);
    } else if (name == "aligner.w2.weight") {
        flat(uint64_t(kHidden) * kHidden);
    } else if (name.rfind("vision.blocks.", 0) == 0) {
        uint64_t total = 0;
        if (name.find(".attn.wqkv.weight") != std::string::npos) total = uint64_t(3 * 1024) * 1024;
        else if (name.find(".attn.wqkv.bias") != std::string::npos) total = 3 * 1024;
        else if (name.find(".attn.wo.weight") != std::string::npos) total = uint64_t(1024) * 1024;
        else if (name.find(".attn.wo.bias") != std::string::npos) total = 1024;
        else if (name.find(".mlp.w1.weight") != std::string::npos) total = uint64_t(5632) * 1024;
        else if (name.find(".mlp.w2.weight") != std::string::npos) total = uint64_t(1024) * 2816;
        else if (name.find(".norm1.weight") != std::string::npos || name.find(".norm2.weight") != std::string::npos) total = 1024;
        else return false;
        flat(total);
    } else if (name == "vision.patch_embed.proj.weight") {
        flat(uint64_t(1024) * 588);
    } else if (name == "vision.patch_embed.proj.bias" || name == "vision.norm.weight") {
        flat(1024);
    } else {
        int L = -1;
        std::string rest;
        if (name.rfind("layers.", 0) == 0) {
            size_t dot = name.find('.', 7);
            if (dot == std::string::npos) return false;
            L = std::atoi(name.substr(7, dot - 7).c_str());
            rest = name.substr(dot + 1);
        } else if (name.rfind("mtp.", 0) == 0) {
            size_t dot = name.find('.', 4);
            if (dot == std::string::npos) return false;
            L = std::atoi(name.substr(4, dot - 4).c_str());
            rest = name.substr(dot + 1);
            /* mtp top-level tensors have rest such as main_proj.weight */
        } else {
            return false;
        }
        t.layer = int16_t(L);
        bool text = name.rfind("layers.", 0) == 0;
        uint32_t experts = text ? kExperts : kMtpExperts;
        auto is = [&](const char *s) { return rest == s; };
        if (is("attn.wq_a.weight")) {
            if (rep) full(kQLora, kHidden); else row32(kQLora, kHidden);
        } else if (is("attn.wq_a.scale")) {
            if (rep) {
                full(kQLora / 32, kHidden / 32);
            } else {
                int ext[3]; split32_extents(kQLora, ext);
                gr = kQLora / 32; gc = kHidden / 32; lr = uint32_t(ext[rank]) / 32;
                lc = kHidden / 32; ro = uint32_t(split32_offset(kQLora, int(rank))) / 32;
                co = 0; axis = 1;
            }
        } else if (is("attn.q_norm.weight")) {
            full(kQLora, 1); lc = 1;
        } else if (is("attn.wq_b.weight")) {
            group_row(L, kHeads * kHeadDim, kQLora, kGroupRows);
        } else if (is("attn.wq_b.scale")) {
            group_row(L, (kHeads * kHeadDim) / 32, kQLora / 32, kGroupRows / 32);
        } else if (is("attn.attn_sink")) {
            group_row(L, kHeads, 1, kHeadsPerGroup);
            lc = 1;
        } else if (is("attn.wkv.weight")) {
            if (rep) full(kKVDim, kHidden);
            else { uint32_t l = 0, o = 0; kv_extents(int(rank), &l, &o); gr = kKVDim; gc = kHidden; lr = l; lc = kHidden; ro = o; co = 0; axis = 1; }
        } else if (is("attn.wkv.scale")) {
            if (rep) full(kKVDim / 32, kHidden / 32);
            else { uint32_t l = 0, o = 0; kv_extents(int(rank), &l, &o); gr = kKVDim / 32; gc = kHidden / 32; lr = l / 32; lc = kHidden / 32; ro = o / 32; co = 0; axis = 1; }
        } else if (is("attn.kv_norm.weight")) {
            full(kKVDim, 1); lc = 1;
        } else if (is("attn.wo_a.weight")) {
            group_row(L, kOGroups * kOLora, kGroupRows, kOLora);
        } else if (is("attn.wo_a.scale")) {
            group_row(L, (kOGroups * kOLora) / 32, kGroupRows / 32, kOLora / 32);
        } else if (is("attn.wo_b.weight")) {
            group_col(L, kHidden, kOGroups * kOLora, kOLora);
        } else if (is("attn.wo_b.scale")) {
            group_col(L, kHidden / 32, (kOGroups * kOLora) / 32, kOLora / 32);
        } else if (is("attn.compressor.wkv.weight")) {
            if (rep) full(kKVDim, kHidden); else row32(kKVDim, kHidden);
        } else if (is("attn.compressor.wgate.weight")) {
            if (rep) full(kKVDim, kHidden); else row32(kKVDim, kHidden);
        } else if (is("attn.compressor.norm.weight")) {
            full(kKVDim, 1); lc = 1;
        } else if (is("attn.indexer.wq_b.weight")) {
            full(kIndexHeads * kIndexDim, kQLora); rep = true;
        } else if (is("attn.indexer.wq_b.scale")) {
            full((kIndexHeads * kIndexDim) / 32, kQLora / 32); rep = true;
        } else if (is("attn.indexer.wk.weight")) {
            full(kIndexDim, kKVDim); rep = true;
        } else if (is("attn.indexer.k_norm.weight")) {
            full(kIndexDim, 1); lc = 1; rep = true;
        } else if (is("attn.indexer.weights_proj.weight")) {
            full(kIndexHeads, kHidden); rep = true;
        } else if (is("attn_norm.weight") || is("ffn_norm.weight") || is("norm.weight") ||
                   is("main_norm.weight")) {
            full(kHidden, 1); lc = 1; rep = true;
        } else if (is("hc_attn_fn") || is("hc_ffn_fn")) {
            if (rep) full(24, kHcDim);
            else rowsany(24, kHcDim);
        } else if (is("hc_attn_base") || is("hc_ffn_base")) {
            full(24, 1); lc = 1; rep = true;
        } else if (is("hc_attn_scale") || is("hc_ffn_scale")) {
            full(3, 1); lc = 1; rep = true;
        } else if (is("ffn.gate.weight")) {
            if (rep) full(experts, kHidden); else rowsany(experts, kHidden);
        } else if (is("ffn.gate.bias") || is("ffn.gate.bias_vl")) {
            if (rep) { full(experts, 1); lc = 1; } else { rowsany(experts, 1); lc = 1; }
        } else if (is("ffn.shared_experts.w1.weight") || is("ffn.shared_experts.w3.weight")) {
            row32(kMoeInter, kHidden);
        } else if (is("ffn.shared_experts.w2.weight")) {
            int ext[3]; split32_extents(kMoeInter, ext);
            gr = kHidden; gc = kMoeInter; lr = kHidden; lc = uint32_t(ext[rank]);
            ro = 0; co = uint32_t(split32_offset(kMoeInter, int(rank))); axis = 2;
        } else if (is("ffn.shared_experts.w1.scale") || is("ffn.shared_experts.w3.scale")) {
            int ext[3]; split32_extents(kMoeInter, ext);
            gr = kMoeInter / 32; gc = kHidden / 32; lr = uint32_t(ext[rank]) / 32;
            lc = kHidden / 32; ro = uint32_t(split32_offset(kMoeInter, int(rank))) / 32;
            co = 0; axis = 1;
        } else if (is("ffn.shared_experts.w2.scale")) {
            int ext[3]; split32_extents(kMoeInter / 32 * 32, ext);
            gr = kHidden / 32; gc = kMoeInter / 32;
            lr = kHidden / 32; lc = uint32_t(ext[rank] / 32);
            ro = 0; co = uint32_t(split32_offset(kMoeInter, int(rank)) / 32); axis = 2;
        } else if (rest.rfind("ffn.experts.", 0) == 0) {
            size_t p1 = rest.find('.', 12);
            if (p1 == std::string::npos) return false;
            t.expert = std::atoi(rest.substr(12, p1 - 12).c_str());
            std::string sub = rest.substr(p1 + 1);
            if (sub == "w1.weight" || sub == "w3.weight") {
                row32(kMoeInter, kHidden / 2);
            } else if (sub == "w1.scale" || sub == "w3.scale") {
                row32(kMoeInter, kHidden / 32);
            } else if (sub == "w2.weight") {
                int ext[3]; split32_extents(kMoeInter, ext);
                gr = kHidden; gc = kMoeInter / 2; lr = kHidden; lc = uint32_t(ext[rank] / 2);
                ro = 0; co = uint32_t(split32_offset(kMoeInter, int(rank)) / 2); axis = 2;
            } else if (sub == "w2.scale") {
                int ext[3]; split32_extents(kMoeInter, ext);
                gr = kHidden; gc = kMoeInter / 32; lr = kHidden; lc = uint32_t(ext[rank] / 32);
                ro = 0; co = uint32_t(split32_offset(kMoeInter, int(rank)) / 32); axis = 2;
            } else return false;
        } else if (is("engram.wkv.weight")) {
            engram_col(25600, 6144, 2048);
        } else if (is("engram.wkv.scale")) {
            engram_col(800, 192, 64);
        } else if (is("engram.q_weight") || is("engram.k_weight")) {
            full(kHcMult, kHidden); rep = true;
        } else if (!text && is("main_proj.weight")) {
            int ext[3]; split32_extents(kMtpLayers * kHidden, ext);
            gr = kHidden; gc = kMtpLayers * kHidden; lr = kHidden; lc = uint32_t(ext[rank]);
            ro = 0; co = uint32_t(split32_offset(kMtpLayers * kHidden, int(rank))); axis = 2;
        } else if (!text && is("main_proj.scale")) {
            int ext[3]; split32_extents(kMtpLayers * kHidden, ext);
            gr = kHidden / 32; gc = (kMtpLayers * kHidden) / 32; lr = kHidden / 32;
            lc = uint32_t(ext[rank] / 32);
            ro = 0; co = uint32_t(split32_offset(kMtpLayers * kHidden, int(rank)) / 32); axis = 2;
        } else if (!text && is("markov_head.embed.weight")) {
            int ext[3]; split32_extents(256, ext);
            gr = kVocab; gc = 256; lr = kVocab; lc = uint32_t(ext[rank]);
            ro = 0; co = uint32_t(split32_offset(256, int(rank))); axis = 2;
        } else if (!text && is("markov_head.head.weight")) {
            row32(kVocab, 256);
        } else if (!text && is("confidence_head.proj.weight")) {
            full(1, kHidden + 256); rep = true;
        } else {
            return false;
        }
    }
    t.axis = axis;
    t.replicated = rep;
    t.glob_rows = gr;
    t.glob_cols = gc;
    t.local_rows = lr;
    t.local_cols = lc;
    t.row_off = ro;
    t.col_off = co;
    return true;
}

/* ------------------------- JSON manifest parser ------------------------- */
static bool find_matching(const std::string &s, size_t start, char open, char close, size_t *end) {
    if (start >= s.size() || s[start] != open) return false;
    int depth = 0;
    bool in_str = false, esc = false;
    for (size_t i = start; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open) ++depth;
        else if (c == close) {
            if (--depth == 0) { *end = i + 1; return true; }
        }
    }
    return false;
}
static bool get_str(const std::string &s, size_t b, size_t e, const char *key, std::string *out) {
    std::string pat = std::string("\"") + key + "\":";
    size_t p = std::string_view(s).substr(0, e).find(pat, b);
    if (p == std::string::npos || p >= e) return false;
    p += pat.size();
    if (p >= e || s[p] != '"') return false;
    ++p;
    std::string v;
    while (p < e && s[p] != '"') {
        if (s[p] == '\\' && p + 1 < e) { ++p; v.push_back(s[p]); }
        else v.push_back(s[p]);
        ++p;
    }
    *out = v;
    return true;
}
static bool get_num(const std::string &s, size_t b, size_t e, const char *key, double *out) {
    std::string pat = std::string("\"") + key + "\":";
    size_t p = std::string_view(s).substr(0, e).find(pat, b);
    if (p == std::string::npos || p >= e) return false;
    p += pat.size();
    bool quoted = p < e && s[p] == '"';
    if (quoted) ++p;
    char *endp = nullptr;
    double v = std::strtod(s.c_str() + p, &endp);
    if (endp == s.c_str() + p || !std::isfinite(v) || v < 0 || v > 0x1p52 ||
        std::floor(v) != v) return false;
    size_t end = size_t(endp - s.c_str());
    if (quoted && (end >= e || s[end++] != '"')) return false;
    if (end >= e || (s[end] != ',' && s[end] != '}')) return false;
    *out = v;
    return true;
}
static bool get_bool(const std::string &s, size_t b, size_t e, const char *key, bool *out) {
    std::string pat = std::string("\"") + key + "\":";
    size_t p = std::string_view(s).substr(0, e).find(pat, b);
    if (p == std::string::npos || p >= e) return false;
    p += pat.size();
    *out = p < e && s[p] == 't';
    return true;
}
static bool get_shape(const std::string &s, size_t b, size_t e, const char *key, uint32_t out[2]) {
    std::string pat = std::string("\"") + key + "\":[";
    size_t p = std::string_view(s).substr(0, e).find(pat, b);
    if (p == std::string::npos || p >= e) return false;
    p += pat.size();
    out[0] = out[1] = 0;
    int k = 0;
    while (p < e && s[p] != ']') {
        while (p < e && (s[p] == ' ' || s[p] == ',')) ++p;
        if (p >= e || s[p] == ']') break;
        char *endp = nullptr;
        unsigned long long v = std::strtoull(s.c_str() + p, &endp, 10);
        if (endp == s.c_str() + p || k >= 2 || !v || v > UINT32_MAX) return false;
        out[k++] = uint32_t(v);
        p = size_t(endp - s.c_str());
    }
    return k != 0 && p < e && s[p] == ']';
}
static void hex32(const std::string &h, uint8_t out[32], bool *ok) {
    *ok = h.size() == 64;
    if (!*ok) return;
    for (int i = 0; i < 32; ++i) {
        auto nib = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int hi = nib(h[2 * i]), lo = nib(h[2 * i + 1]);
        if (hi < 0 || lo < 0) { *ok = false; return; }
        out[i] = uint8_t((hi << 4) | lo);
    }
}

static bool parse_slice_origins(const std::string &s, size_t b, size_t e,
                                std::vector<uint32_t> &origins) {
    origins.clear();
    size_t sp = s.find("\"slices\":[", b);
    if (sp == std::string::npos || sp >= e) return false;
    size_t arr = s.find('[', sp), arr_end = 0;
    if (!find_matching(s, arr, '[', ']', &arr_end) || arr_end > e) return false;
    size_t p = arr + 1;
    while (p < arr_end) {
        size_t ob = s.find('{', p);
        if (ob == std::string::npos || ob >= arr_end) break;
        size_t oe = 0;
        if (!find_matching(s, ob, '{', '}', &oe) || oe > arr_end) return false;
        double orig = 0;
        if (!get_num(s, ob, oe, "origin", &orig) || orig < 0 || orig > double(UINT32_MAX))
            return false;
        origins.push_back(uint32_t(orig));
        p = oe;
    }
    return !origins.empty();
}

static hm_engine_status_t parse_manifest(const std::string &text, uint32_t rank, IndexFile *out) {
    out->binary = false;
    out->rank = rank;
    size_t tpos = text.find("\"tensors\":");
    if (tpos == std::string::npos) return HM_ENGINE_E_LOAD;
    double mrank = -1;
    if (!get_num(text, 0, tpos, "rank", &mrank) || mrank != rank) return HM_ENGINE_E_LOAD;
    double mworld = -1;
    if (get_num(text, 0, tpos, "world_size", &mworld) && mworld != 3)
        return HM_ENGINE_E_LOAD;
    size_t arr = text.find('[', tpos);
    if (arr == std::string::npos) return HM_ENGINE_E_LOAD;
    size_t sec = text.find("\"sections\":{");
    if (sec != std::string::npos) {
        size_t send = 0;
        if (find_matching(text, text.find('{', sec), '{', '}', &send)) {
            const char *names[kHmidxSections] = {"text", "mtp", "vision", "dfly", "dspine2"};
            for (int k = 0; k < int(kHmidxSections); ++k) {
                std::string pat = std::string("\"") + names[k] + "\":{";
                size_t p = text.find(pat, sec);
                if (p == std::string::npos || p >= send) continue;
                size_t ob = p + pat.size() - 1, oe = 0;
                if (!find_matching(text, ob, '{', '}', &oe)) return HM_ENGINE_E_LOAD;
                double sz = 0;
                std::string sha;
                if (get_num(text, ob, oe, "size", &sz)) out->section_sizes[k] = uint64_t(sz);
                if (get_str(text, ob, oe, "sha256", &sha)) {
                    bool ok = false;
                    hex32(sha, out->section_sha[k], &ok);
                    out->section_has_sha[k] = ok;
                }
            }
        }
    }
    std::unordered_map<std::string, bool> seen_names;
    size_t i = arr + 1;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == ',' || text[i] == '\n' || text[i] == '\r' || text[i] == '\t')) ++i;
        if (i >= text.size()) return HM_ENGINE_E_LOAD;
        if (text[i] == ']') break;
        if (text[i] != '{') return HM_ENGINE_E_LOAD;
        size_t end = 0;
        if (!find_matching(text, i, '{', '}', &end)) return HM_ENGINE_E_LOAD;
        std::string name, dt, axis, secname, sha;
        if (!get_str(text, i, end, "name", &name) || !get_str(text, i, end, "dtype", &dt))
            return HM_ENGINE_E_LOAD;
        if (!seen_names.emplace(name, true).second) return HM_ENGINE_E_LOAD;
        get_str(text, i, end, "axis", &axis);
        bool rep = false;
        get_bool(text, i, end, "replicated", &rep);
        uint32_t ls[2] = {0, 0}, gs[2] = {0, 0};
        bool has_ls = get_shape(text, i, end, "local_shape", ls);
        bool has_gs = get_shape(text, i, end, "logical_shape", gs);
        double dest_off = 0, dest_len = 0;
        std::string dest_s;
        size_t dp = text.find("\"destination\":{", i);
        if (dp == std::string::npos || dp >= end) return HM_ENGINE_E_LOAD;
        size_t dstart = text.find('{', dp), dend = 0;
        if (!find_matching(text, dstart, '{', '}', &dend)) return HM_ENGINE_E_LOAD;
        if (!get_num(text, dstart, dend, "offset", &dest_off) ||
            !get_num(text, dstart, dend, "length", &dest_len)) return HM_ENGINE_E_LOAD;
        get_str(text, dstart, dend, "section", &secname);
        get_str(text, dstart, dend, "sha256", &sha);
        IndexTensor t;
        t.name = name;
        t.dtype = dtype_from_name(dt);
        if (t.dtype == DType::OTHER) return HM_ENGINE_E_LOAD;
        t.replicated = rep;
        t.dest_off = uint64_t(dest_off);
        t.stored_len = uint64_t(dest_len);
        t.logical_len = t.stored_len;
        t.storage = HM_HMIDX_STORAGE_RAW;
        std::string storage;
        if (get_str(text, dstart, dend, "storage", &storage)) {
            double logical = dest_len, stored = dest_len;
            get_num(text, dstart, dend, "logical_length", &logical);
            get_num(text, dstart, dend, "stored_length", &stored);
            t.logical_len = uint64_t(logical);
            t.stored_len = uint64_t(stored);
            if (storage == "zipserv3b_bf16") t.storage = HM_HMIDX_STORAGE_ZIPSERV3B;
            else if (storage == "ue8m0_2bit") t.storage = HM_HMIDX_STORAGE_UE8M0_2BIT;
            else if (storage == "mode_a_attn") t.storage = HM_HMIDX_STORAGE_MODE_A;
            else if (storage != "raw") return HM_ENGINE_E_LOAD;
            get_str(text, dstart, dend, "stored_sha256", &sha);
            if (t.storage == HM_HMIDX_STORAGE_RAW && t.stored_len != t.logical_len)
                return HM_ENGINE_E_LOAD;
        }
        if (secname == "text") t.section = HM_HMIDX_SECTION_TEXT;
        else if (secname == "mtp") t.section = HM_HMIDX_SECTION_MTP;
        else if (secname == "vision") t.section = HM_HMIDX_SECTION_VISION;
        else if (secname == "dfly") t.section = HM_HMIDX_SECTION_DFLY;
        else if (secname == "dspine2") t.section = HM_HMIDX_SECTION_DSPINE2;
        else return HM_ENGINE_E_LOAD;
        if (axis == "full") t.axis = 0;
        else if (axis == "row") t.axis = 1;
        else if (axis == "col") t.axis = 2;
        else if (axis == "flat") t.axis = 3;
        else return HM_ENGINE_E_LOAD;
        parse_slice_origins(text, i, end, t.slice_origins);
        if (t.section == HM_HMIDX_SECTION_DFLY || t.section == HM_HMIDX_SECTION_DSPINE2) {
            uint32_t physical[2];
            const bool resolved = t.section == HM_HMIDX_SECTION_DSPINE2
                                      ? resolve_dspine2(rank, t, false)
                                      : resolve_dfly(rank, t, false);
            if (!resolved || !has_ls || !has_gs ||
                !get_shape(text, i, end, "stored_shape", physical) ||
                physical[0] != t.glob_rows || std::max(1u, physical[1]) != t.glob_cols ||
                gs[0] != t.glob_rows || std::max(1u, gs[1]) != t.glob_cols * (t.dtype == DType::I8 ? 2u : 1u) ||
                ls[0] != t.local_rows || std::max(1u, ls[1]) != t.local_cols ||
                t.slice_origins.size() != 1 || t.slice_origins[0] != t.row_off + t.col_off)
                return HM_ENGINE_E_LOAD;
            double extent = 0, local_extent = 0, local_origin = 0;
            auto width = t.axis == 1 ? t.local_rows : t.axis == 2 ? t.local_cols : t.local_rows*t.local_cols;
            if (!get_num(text, i, end, "extent", &extent) || extent != width ||
                !get_num(text, i, end, "local_extent", &local_extent) || local_extent != width ||
                !get_num(text, i, end, "local_origin", &local_origin) || local_origin != 0)
                return HM_ENGINE_E_LOAD;
            if (t.expert >= 0) {
                std::string partner;
                if (!get_str(text, i, end, "scale_partner", &partner) ||
                    partner != name.substr(0, name.rfind('.') + 1) + (t.scale ? "weight" : "scale"))
                    return HM_ENGINE_E_LOAD;
            }
        } else if (!resolve_layout(name, rank, t)) return HM_ENGINE_E_LOAD;
        double origin = 0;
        if (get_num(text, i, end, "origin", &origin)) {
            if (t.axis == 1) { t.row_off = uint32_t(origin); t.col_off = 0; }
            else if (t.axis == 2) { t.col_off = uint32_t(origin); t.row_off = 0; }
        }
        if (has_ls) {
            t.local_rows = ls[0];
            t.local_cols = has_gs && gs[1] != 0 && ls[1] != 0 ? ls[1] : (ls[1] ? ls[1] : 1);
        }
        if (has_gs && t.section != HM_HMIDX_SECTION_DFLY && t.section != HM_HMIDX_SECTION_DSPINE2) {
            t.glob_rows = gs[0];
            t.glob_cols = gs[1] ? gs[1] : 1;
        }
        uint32_t isz = itemsize(t.dtype);
        if (!isz) return HM_ENGINE_E_LOAD;
        uint64_t want = uint64_t(t.local_rows) * t.local_cols * isz;
        if (t.axis != 3 && want != t.logical_len) return HM_ENGINE_E_LOAD;
        if (t.axis == 3 && uint64_t(t.local_rows) * isz != t.logical_len) return HM_ENGINE_E_LOAD;
        uint64_t sec_sz = out->section_sizes[t.section];
        if (t.dest_off > sec_sz || t.stored_len > sec_sz - t.dest_off || (t.dest_off & 15u) != 0)
            return HM_ENGINE_E_LOAD;
        if (!sha.empty()) {
            bool ok = false;
            hex32(sha, t.sha, &ok);
            t.has_sha = ok;
        }
        out->tensors.push_back(std::move(t));
        i = end;
    }
    if (i >= text.size() || text[i] != ']' || out->tensors.empty()) return HM_ENGINE_E_LOAD;
    return HM_ENGINE_OK;
}

static bool compact_json(std::string &data) {
    // The field scanner expects compact JSON. Preserve whitespace inside quoted values.
    size_t write = 0;
    bool quoted = false, escape = false;
    for (char ch : data) {
        if (!quoted && (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r')) continue;
        data[write++] = ch;
        if (escape) escape = false;
        else if (quoted && ch == '\\') escape = true;
        else if (ch == '"') quoted = !quoted;
    }
    data.resize(write);
    return !quoted && !data.empty() && data.front() == '{' && data.back() == '}';
}

// Binary HMIDX v2 omits column slices. Read the Engram weights and scales
// from the companion manifest after authenticating its bytes against HMIDX.
static bool manifest_slices(const char *path, const hm_hmidx_header_t &header, IndexFile &idx) {
    if (!idx.section_sizes[HM_HMIDX_SECTION_TEXT]) return true;
    std::string name(path);
    if (!name.ends_with(".hmidx")) return true;
    name.replace(name.size()-6,6,".manifest.json");
    struct stat sb{};
    if (stat(name.c_str(),&sb)) return errno == ENOENT;
    if (!S_ISREG(sb.st_mode) || sb.st_size <= 0 || sb.st_size > (512<<20)) return false;
    std::ifstream input(name,std::ios::binary);
    std::string data(size_t(sb.st_size),'\0');
    if (!input.read(data.data(),sb.st_size)) return false;
    uint8_t digest[SHA256_DIGEST_LENGTH];
    if (!SHA256(reinterpret_cast<const uint8_t *>(data.data()),data.size(),digest) ||
        std::memcmp(header.manifest_sha256,digest,sizeof(digest))) return false;
    if (data.find("\"name\":\"layers.1.engram.wkv.weight\"") == std::string::npos &&
        !compact_json(data)) return false;
    for (auto &t : idx.tensors) {
        if (t.name != "layers.1.engram.wkv.weight" && t.name != "layers.14.engram.wkv.weight" &&
            t.name != "layers.1.engram.wkv.scale" && t.name != "layers.14.engram.wkv.scale") continue;
        auto pos = data.find("\"name\":\""+t.name+"\"");
        if (pos == std::string::npos) return false;
        auto end = data.find("\"name\":",pos+1);
        if (!parse_slice_origins(data,pos,std::min(end,data.size()),t.slice_origins) ||
            t.slice_origins.size() != 8) return false;
    }
    return true;
}

hm_engine_status_t parse_index_file(const char *path, uint32_t rank, IndexFile *out) {
    if (!path || !out || rank >= 3) return HM_ENGINE_E_INVALID;
    *out = IndexFile{};
    out->rank = rank;
    std::ifstream in(path, std::ios::binary);
    if (!in) return HM_ENGINE_E_LOAD;
    in.seekg(0, std::ios::end);
    if (in.tellg() <= 0 || in.tellg() > (512 << 20)) return HM_ENGINE_E_LOAD;
    in.seekg(0);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!SHA256(reinterpret_cast<const uint8_t *>(data.data()),data.size(),out->digest.data()))
        return HM_ENGINE_E_LOAD;
    out->manifest = out->digest;
    if (data.size() >= 4 && std::memcmp(data.data(), HM_HMIDX_MAGIC, 4) == 0) {
        out->binary = true;
        if (data.size() < sizeof(hm_hmidx_header_t)) return HM_ENGINE_E_LOAD;
        hm_hmidx_header_t h;
        std::memcpy(&h, data.data(), sizeof(h));
        std::copy_n(h.manifest_sha256,32,out->manifest.begin());
        if (h.version != HM_HMIDX_VERSION || h.engine_abi != HM_HMIDX_ENGINE_ABI_VERSION ||
            h.rank != rank || h.world_size != 3 ||
            (h.digest_alg != HM_HMIDX_DIGEST_SHA256 && h.digest_alg != HM_HMIDX_DIGEST_BLAKE3) ||
            h.section_count == 0 || h.tensor_count == 0 ||
            h.section_offset != sizeof(h))
            return HM_ENGINE_E_ABI;
        uint64_t tensor_off = h.section_offset + uint64_t(h.section_count) * sizeof(hm_hmidx_section_t);
        uint64_t string_off = tensor_off + uint64_t(h.tensor_count) * sizeof(hm_hmidx_tensor_t);
        if (string_off > data.size() || h.string_bytes > data.size() - string_off ||
            h.string_offset != string_off || h.file_bytes != string_off + h.string_bytes ||
            h.file_bytes != data.size() || h.string_bytes == 0 ||
            data[string_off + h.string_bytes - 1] != 0)
            return HM_ENGINE_E_LOAD;
        out->digest_alg = h.digest_alg;
        const char *strings = data.data() + string_off;
        auto str_at = [&](uint32_t off, uint32_t len, std::string *s) -> bool {
            if (uint64_t(off) + len >= h.string_bytes || strings[off + len] != 0) return false;
            s->assign(strings + off, len);
            return true;
        };
        for (uint32_t k = 0; k < h.section_count; ++k) {
            hm_hmidx_section_t s;
            std::memcpy(&s, data.data() + h.section_offset + uint64_t(k) * sizeof(s), sizeof(s));
            if (s.reserved != 0 || s.reserved2 != 0 || s.section >= kHmidxSections || out->section_has_sha[s.section]) return HM_ENGINE_E_LOAD;
            out->section_sizes[s.section] = s.size;
            std::memcpy(out->section_sha[s.section], s.sha256, 32);
            out->section_has_sha[s.section] = true;
            std::string file;
            if (!str_at(s.name_offset, s.name_len, &file)) return HM_ENGINE_E_LOAD;
        }
        std::unordered_map<std::string, bool> seen_names;
        for (uint32_t k = 0; k < h.tensor_count; ++k) {
            hm_hmidx_tensor_t t;
            std::memcpy(&t, data.data() + tensor_off + uint64_t(k) * sizeof(t), sizeof(t));
            if (t.tensor_id != k || t.section >= kHmidxSections) return HM_ENGINE_E_LOAD;
            std::string name;
            if (!str_at(t.name_offset, t.name_len, &name)) return HM_ENGINE_E_LOAD;
            if (!seen_names.emplace(name, true).second) return HM_ENGINE_E_LOAD;
            std::string src;
            if (!str_at(t.source_file_offset, t.source_file_len, &src)) return HM_ENGINE_E_LOAD;
            IndexTensor it;
            it.name = name;
            it.dtype = dtype_from_code(t.dtype);
            if (it.dtype == DType::OTHER) return HM_ENGINE_E_LOAD;
            it.replicated = (t.flags & HM_HMIDX_FLAG_REPLICATED) != 0;
            it.scale = (t.flags & HM_HMIDX_FLAG_SCALE) != 0;
            it.dest_off = t.destination_offset;
            it.stored_len = t.stored_length;
            it.logical_len = t.logical_length;
            it.section = t.section;
            it.storage = t.storage;
            it.layer = t.layer == UINT32_MAX ? -1 : int(t.layer);
            it.expert = t.expert == UINT32_MAX ? -1 : int(t.expert);
            if (t.axis > 3 || t.storage > HM_HMIDX_STORAGE_MODE_A) return HM_ENGINE_E_LOAD;
            it.axis = int(t.axis);
            if (it.section == HM_HMIDX_SECTION_DFLY || it.section == HM_HMIDX_SECTION_DSPINE2) {
                const bool resolved = it.section == HM_HMIDX_SECTION_DSPINE2
                                          ? resolve_dspine2(rank, it, true)
                                          : resolve_dfly(rank, it, true);
                if (!resolved || t.flags > 3 ||
                    t.source_length != uint64_t(it.glob_rows)*it.glob_cols*itemsize(it.dtype))
                    return HM_ENGINE_E_LOAD;
            } else if (!resolve_layout(name, rank, it)) return HM_ENGINE_E_LOAD;
            uint64_t want = uint64_t(it.local_rows) * it.local_cols * itemsize(it.dtype);
            if (want != it.logical_len) return HM_ENGINE_E_LOAD;
            if (it.storage == HM_HMIDX_STORAGE_RAW && it.stored_len != it.logical_len)
                return HM_ENGINE_E_LOAD;
            uint64_t sec_sz = out->section_sizes[it.section];
            if (it.dest_off > sec_sz || it.stored_len > sec_sz - it.dest_off ||
                (it.dest_off & 15u) != 0)
                return HM_ENGINE_E_LOAD;
            std::memcpy(it.sha, t.stored_sha256, 32);
            it.has_sha = true;
            out->tensors.push_back(std::move(it));
        }
        return manifest_slices(path,h,*out) ? HM_ENGINE_OK : HM_ENGINE_E_LOAD;
    }
    if (!compact_json(data)) return HM_ENGINE_E_LOAD;
    return parse_manifest(data, rank, out);
}

/* ------------------------- packed lossless decoders --------------------- */
static float e4m3_val(uint8_t code) {
    int e = (code >> 3) & 15, m = code & 7;
    float v = e == 0 ? float(m) * 0x1p-9f : (1.f + float(m) / 8.f) * std::ldexp(1.f, e - 7);
    return (code & 0x80) ? -v : v;
}
static uint16_t f32_bf16(float f) { return f32_to_bf16(f); }

static bool apply_patches(std::vector<uint8_t> &out, size_t off, uint32_t total,
                          const uint8_t *pages_raw, uint32_t pages_count,
                          const uint8_t *exc_raw, uint32_t exc_count,
                          const uint8_t *vals_raw, uint32_t vals_count, uint32_t value_bytes) {
    if (pages_count == 0) return exc_count == 0 && vals_count == 0;
    uint32_t blocks_n = (uint64_t(total) + 31) / 32;
    uint32_t zero_span = std::min<uint32_t>(32, blocks_n);
    if (exc_count < zero_span || !vals_count) return false;
    for (uint32_t i = 0; i < zero_span; ++i) {
        uint32_t m, b;
        std::memcpy(&m, exc_raw + size_t(i) * 8, 4);
        std::memcpy(&b, exc_raw + size_t(i) * 8 + 4, 4);
        if (m != 0 || b != 0) return false;
    }
    uint64_t total_masks = 0;
    for (uint32_t pi = 0; pi < pages_count; ++pi) {
        uint32_t pbase;
        std::memcpy(&pbase, pages_raw + size_t(pi) * 4, 4);
        if (pbase == 0) continue;
        uint32_t span = std::min<uint32_t>(32, blocks_n - pi * 32);
        if (pi * 32 >= blocks_n || uint64_t(pbase) + span > exc_count) return false;
        for (uint32_t bi = 0; bi < span; ++bi) {
            uint32_t mask, base;
            std::memcpy(&mask, exc_raw + size_t(pbase + bi) * 8, 4);
            std::memcpy(&base, exc_raw + size_t(pbase + bi) * 8 + 4, 4);
            if (base > vals_count) return false;
            total_masks += __builtin_popcount(mask);
            for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t bit = 1u << lane;
                if (!(mask & bit)) continue;
                uint64_t idx = uint64_t(pi * 32 + bi) * 32 + lane;
                if (idx >= total) return false;
                uint64_t vpos = uint64_t(base) + __builtin_popcount(mask & (bit - 1));
                if (vpos + 1 >= vals_count) return false;
                if (value_bytes == 1) out[off + idx] = vals_raw[vpos];
                else {
                    uint16_t v;
                    std::memcpy(&v, vals_raw + size_t(vpos) * 2, 2);
                    out[off + idx * 2] = uint8_t(v);
                    out[off + idx * 2 + 1] = uint8_t(v >> 8);
                }
            }
        }
    }
    return total_masks == uint64_t(vals_count - 1);
}
static bool is_routed_scale(const IndexTensor &t) {
    return t.dtype == DType::E8M0 &&
           (t.section <= HM_HMIDX_SECTION_MTP || t.section == HM_HMIDX_SECTION_DSPINE2) &&
           t.name.find(".ffn.experts.") != std::string::npos &&
           (t.name.ends_with(".w1.scale") || t.name.ends_with(".w3.scale") ||
            t.name.ends_with(".w2.scale"));
}
bool routed_u2(const IndexTensor &t) {
    return t.storage == HM_HMIDX_STORAGE_UE8M0_2BIT && is_routed_scale(t);
}
LayerU2Table compute_layer_u2_ok(std::span<const IndexTensor> tensors) {
    LayerU2Table ok;
    for (auto &sec : ok) sec.fill(true);
    for (const auto &t : tensors) {
        if (is_routed_scale(t) && t.storage != HM_HMIDX_STORAGE_UE8M0_2BIT &&
            t.section < kHmidxSections && t.layer >= 0 && t.layer < kLayers) {
            ok[t.section][t.layer] = false;
        }
    }
    return ok;
}
bool layer_allows_u2(const LayerU2Table &ok, const IndexTensor &t) {
    return !(is_routed_scale(t) && t.section < kHmidxSections && t.layer >= 0 &&
             t.layer < kLayers && !ok[t.section][t.layer]);
}

// Validate host bytes before publishing a device address. Page offsets are
// mask indices. Every nonempty page owns consecutive records, and each base
// counts exception values preceding its mask, excluding the final sentinel.
bool scales2_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical,
                  hm_scales2 &view) {
    view = {};
    if (!host || !dev || (uintptr_t(dev)&3u) || !logical || logical > UINT32_MAX ||
        len < 60 || std::memcmp(host,"HMU2",4)) return false;
    auto u32 = [&](size_t off) { uint32_t v; std::memcpy(&v,host+off,4); return v; };
    auto u64 = [&](size_t off) { uint64_t v; std::memcpy(&v,host+off,8); return v; };
    const uint64_t words = u64(24), pages = u64(32), records = u64(40), values = u64(48);
    const uint64_t blocks = (logical+31)/32;
    const uint64_t empty = std::min<uint64_t>(blocks,32);
    if (u32(4) != 1 || u64(8) != logical || u32(20) || words != (logical+15)/16 ||
        pages > (logical+1023)/1024 || records > blocks+empty || values > logical+1)
        return false;
    const size_t dir = 56+4*words, masks = dir+4*pages, vals = masks+8*records;
    if (vals+values != len) return false;
    hm_scales2 s{reinterpret_cast<const uint32_t *>(dev+56),u32(16),nullptr,nullptr,nullptr};
    if (pages || records || values) {
        if (pages != (logical+1023)/1024 || records < empty || !values || host[len-1]) return false;
        for (size_t j = 0; j < empty; ++j) if (u64(masks+8*j)) return false;
        size_t next = empty, prefix = 0;
        for (size_t i = 0; i < pages; ++i) {
            size_t base = u32(dir+4*i);
            if (!base) continue;
            const size_t span = std::min<uint64_t>(32,blocks-i*32);
            if (base != next || span > records-next) return false;
            for (size_t j = 0; j < span; ++j) {
                size_t offset = masks+8*(base+j);
                uint32_t mask = u32(offset);
                unsigned live = unsigned(std::min<uint64_t>(32,logical-32*(i*32+j)));
                if ((live < 32 && mask >> live) || u32(offset+4) != prefix) return false;
                prefix += __builtin_popcount(mask);
            }
            next += span;
        }
        if (next != records || prefix+1 != values) return false;
        s.pages = reinterpret_cast<const uint32_t *>(dev+dir);
        s.exceptions = reinterpret_cast<const hm_exceptions *>(dev+masks);
        s.values = dev+vals;
    }
    view = s;
    return true;
}

static bool unpack_u2(const uint8_t *src, size_t len, uint64_t logical, std::vector<uint8_t> &out) {
    hm_scales2 view;
    if (!scales2_view(src,src,len,logical,view)) return false;
    const auto n = uint32_t(logical);
    const auto *codes = reinterpret_cast<const uint8_t *>(view.codes);
    out.assign(n, 0);
    uint8_t lutb[4];
    std::memcpy(lutb, &view.lut, 4);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t word;
        std::memcpy(&word, codes + size_t(i / 16) * 4, 4);
        out[i] = lutb[(word >> (2 * (i % 16))) & 3];
    }
    if (view.pages) {
        uint64_t counts[3];
        std::memcpy(counts,src+32,sizeof(counts));
        if (counts[2] > UINT32_MAX ||
            !apply_patches(out,0,n,reinterpret_cast<const uint8_t *>(view.pages),uint32_t(counts[0]),
                           reinterpret_cast<const uint8_t *>(view.exceptions),uint32_t(counts[1]),
                           view.values,uint32_t(counts[2]),1)) return false;
    }
    return true;
}
bool zip3_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical, hm_zip3 &view) {
    if (!host || !dev || len < 41 || std::memcmp(host, "HMZ3", 4) != 0) return false;
    uint32_t version;
    uint64_t n, blocks, escapes;
    std::memcpy(&version, host + 4, 4);
    std::memcpy(&n, host + 8, 8);
    std::memcpy(&blocks, host + 24, 8);
    std::memcpy(&escapes, host + 32, 8);
    if (version != 2 || !n || n > len - 41 || n % 32 || logical != n * 2 || host[16] > 249 ||
        blocks != n / 32 || blocks > (len - 41 - n) / 16 || escapes > UINT32_MAX ||
        escapes != len - 41 - n - blocks * 16 || host[len - 1] != 0 ||
        (uintptr_t(dev + 40 + n) & 3u)) return false;
    uint64_t count = 0;
    const uint8_t *planes = host + 40 + n, *prefix = planes + blocks * 12;
    for (size_t b = 0; b < blocks; ++b) {
        uint32_t words[3], start;
        std::memcpy(words, planes + b*12, 12);
        std::memcpy(&start, prefix + b*4, 4);
        if (start != count) return false;
        count += __builtin_popcount(words[0] & words[1] & words[2]);
    }
    if (count != escapes) return false;
    view = {dev + 40, reinterpret_cast<const uint32_t *>(dev + 40 + n),
            reinterpret_cast<const uint32_t *>(dev + 40 + n + blocks*12),
            dev + 40 + n + blocks*16, host[16]};
    return true;
}

static bool unpack_z3(const uint8_t *src, size_t len, uint64_t logical, std::vector<uint8_t> &out) {
    if (len < 40 || std::memcmp(src, "HMZ3", 4) != 0) return false;
    const uint8_t *p = src + 4;
    auto rd32 = [&]() { uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
    uint32_t version = rd32();
    uint64_t n; std::memcpy(&n, p, 8); p += 8;
    uint8_t first = *p++;
    p += 7;
    uint64_t blocks, esc;
    std::memcpy(&blocks, p, 8); p += 8;
    std::memcpy(&esc, p, 8); p += 8;
    if (version != 2 || n == 0 || first > 249 || n > len || esc > n || blocks != (n + 31) / 32 || src[len - 1]) return false;
    uint64_t expected = 40 + n + blocks * 12 + blocks * 4 + esc + 1;
    if (len != expected || logical != n * 2) return false;
    const uint8_t *sm = p;
    p += n;
    const uint8_t *planes = p;
    p += blocks * 12;
    const uint8_t *prefix = p;
    p += blocks * 4;
    const uint8_t *exps = p;
    out.resize(size_t(n) * 2);
    uint64_t escaped = 0;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t b = i / 32, lane = i % 32;
        uint32_t pl[3];
        std::memcpy(pl, planes + b * 12, 12);
        uint32_t pref;
        std::memcpy(&pref, prefix + b * 4, 4);
        if (!lane && pref != escaped) return false;
        uint32_t code = ((pl[0] >> lane) & 1u) | (((pl[1] >> lane) & 1u) << 1) |
                        (((pl[2] >> lane) & 1u) << 2);
        uint32_t mask = pl[0] & pl[1] & pl[2];
        uint32_t bit = 1u << lane;
        uint32_t exponent = (first + code) & 0xff;
        if (mask & bit) {
            uint64_t vpos = uint64_t(pref) + __builtin_popcount(mask & (bit - 1));
            if (vpos >= esc) return false;
            ++escaped;
            exponent = exps[vpos];
        }
        uint8_t s = sm[i];
        uint16_t word = uint16_t((s & 0x7f) | (exponent << 7) | ((s & 0x80) << 8));
        out[i * 2] = uint8_t(word);
        out[i * 2 + 1] = uint8_t(word >> 8);
    }
    return escaped == esc;
}
static bool unpack_mda2(const uint8_t *src, size_t len, uint64_t logical, std::vector<uint8_t> &out) {
    struct __attribute__((packed)) H {
        char magic[4];
        uint32_t version, rows, cols, rank, flags;
        uint64_t data_len, scales_len, a_count, b_count, pages, exc, vals;
        uint64_t data_off, scales_off, a_off, b_off, pages_off, exc_off, vals_off;
    };
    if (len < sizeof(H)) return false;
    H h;
    std::memcpy(&h, src, sizeof(h));
    if (std::memcmp(h.magic, "MDA2", 4) != 0 || h.version != 2 || h.rank != 32 || h.flags != 0 ||
        h.rows == 0 || h.cols == 0 || h.rows % 32 || h.cols % 32 || h.data_len != uint64_t(h.rows) * h.cols ||
        h.scales_len != uint64_t(h.rows / 32) * (h.cols / 32) || h.a_count != uint64_t(32) * h.cols ||
        h.b_count != uint64_t(h.rows) * 32)
        return false;
    if (logical != uint64_t(h.rows) * h.cols * 2) return false;
    auto check = [&](uint64_t off, uint64_t bytes) { return off >= sizeof(H) && (off % 16) == 0 && off + bytes <= len; };
    if (!check(h.data_off, h.data_len) || !check(h.scales_off, h.scales_len) ||
        !check(h.a_off, h.a_count * 4) || !check(h.b_off, h.b_count * 4) ||
        !check(h.pages_off, h.pages * 4) || !check(h.exc_off, h.exc * 8) ||
        !check(h.vals_off, h.vals * 2))
        return false;
    const uint8_t *codes = src + h.data_off;
    const uint8_t *scales = src + h.scales_off;
    const float *a = reinterpret_cast<const float *>(src + h.a_off);
    const float *b = reinterpret_cast<const float *>(src + h.b_off);
    uint32_t rows = h.rows, cols = h.cols;
    std::vector<uint16_t> flat(size_t(rows) * cols);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            float delta = 0.f;
            for (int j = 0; j < 32; ++j)
                delta = std::fmaf(b[size_t(r) * 32 + j], a[size_t(j) * cols + c], delta);
            uint8_t code = codes[size_t(r) * cols + c];
            float mag = e4m3_val(code & 0x7f);
            if (code & 0x80) mag = -mag;
            float sc = std::ldexp(1.f, int(scales[size_t(r / 32) * (cols / 32) + c / 32]) - 127);
            float v = mag * sc;
            flat[size_t(r) * cols + c] = f32_bf16(v + delta);
        }
    }
    out.assign(size_t(rows) * cols * 2, 0);
    std::memcpy(out.data(), flat.data(), out.size());
    if (h.pages) {
        if (h.pages != (logical / 2 + 1023) / 1024 || h.exc == 0 || h.vals == 0) return false;
        if (!apply_patches(out, 0, rows * cols, src + h.pages_off, uint32_t(h.pages), src + h.exc_off,
                           uint32_t(h.exc), src + h.vals_off, uint32_t(h.vals), 2))
            return false;
    } else if (h.exc || h.vals) return false;
    return true;
}

/* --------------------------- digest verification ------------------------ */
static void sha256(const uint8_t *data, size_t n, uint8_t out[32]) {
    SHA256(data, n, out);
}
/* Compact single-threaded BLAKE3. */
void blake3_digest(const uint8_t *data, size_t n, uint8_t out[32]) {
    static const uint32_t IV[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
                                   0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    static const uint8_t MSG[7][16] = {
        {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
        {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
        {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
        {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
        {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
        {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
        {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13}};
    auto rotr = [](uint32_t x, int c) { return (x >> c) | (x << (32 - c)); };
    auto G = [&](uint32_t *s, int a, int b, int c, int d, uint32_t x, uint32_t y) {
        s[a] = s[a] + s[b] + x;
        s[d] = rotr(s[d] ^ s[a], 16);
        s[c] += s[d];
        s[b] = rotr(s[b] ^ s[c], 12);
        s[a] = s[a] + s[b] + y;
        s[d] = rotr(s[d] ^ s[a], 8);
        s[c] += s[d];
        s[b] = rotr(s[b] ^ s[c], 7);
    };
    auto compress = [&](const uint32_t cv[8], const uint32_t block[16], uint64_t counter,
                        uint32_t blen, uint32_t flags, uint32_t out16[16]) {
        uint32_t s[16];
        for (int i = 0; i < 8; ++i) s[i] = cv[i];
        for (int i = 0; i < 4; ++i) s[8 + i] = IV[i];
        s[12] = uint32_t(counter);
        s[13] = uint32_t(counter >> 32);
        s[14] = blen;
        s[15] = flags;
        for (int r = 0; r < 7; ++r) {
            const uint8_t *m = MSG[r];
            G(s, 0, 4, 8, 12, block[m[0]], block[m[1]]);
            G(s, 1, 5, 9, 13, block[m[2]], block[m[3]]);
            G(s, 2, 6, 10, 14, block[m[4]], block[m[5]]);
            G(s, 3, 7, 11, 15, block[m[6]], block[m[7]]);
            G(s, 0, 5, 10, 15, block[m[8]], block[m[9]]);
            G(s, 1, 6, 11, 12, block[m[10]], block[m[11]]);
            G(s, 2, 7, 8, 13, block[m[12]], block[m[13]]);
            G(s, 3, 4, 9, 14, block[m[14]], block[m[15]]);
        }
        for (int i = 0; i < 8; ++i) {
            out16[i] = s[i] ^ s[i + 8];
            out16[8 + i] = s[8 + i] ^ cv[i];
        }
    };
    auto load_block = [&](const uint8_t *p, size_t len, uint32_t w[16]) {
        std::memset(w, 0, 64);
        std::memcpy(w, p, len);
    };
    auto chunk_cv = [&](size_t ci, uint32_t cv[8]) {
        size_t base = ci * 1024;
        size_t clen = base < n ? std::min<size_t>(1024, n - base) : 0;
        uint32_t cur[8];
        for (int i = 0; i < 8; ++i) cur[i] = IV[i];
        size_t blocks = clen == 0 ? 1 : (clen + 63) / 64;
        uint32_t last[16];
        for (size_t b = 0; b < blocks; ++b) {
            uint32_t w[16];
            size_t bo = base + b * 64;
            size_t bl = b * 64 < clen ? std::min<size_t>(64, clen - b * 64) : 0;
            load_block(data + bo, bl, w);
            uint32_t flags = (b == 0 ? 1u : 0u) | (b == blocks - 1 ? 2u : 0u);
            uint32_t out16[16];
            compress(cur, w, ci, uint32_t(bl), flags, out16);
            for (int i = 0; i < 8; ++i) cur[i] = out16[i];
            std::memcpy(last, w, sizeof(last));
        }
        std::memcpy(cv, cur, 32);
    };
    auto parent = [&](const uint32_t l[8], const uint32_t r[8], bool root, uint32_t cv[8]) {
        uint32_t w[16], out16[16];
        std::memcpy(w, l, 32);
        std::memcpy(w + 8, r, 32);
        compress(IV, w, 0, 64, 4u | (root ? 8u : 0u), out16);
        std::memcpy(cv, out16, 32);
    };
    size_t chunks = n == 0 ? 1 : (n + 1023) / 1024;
    auto write_root = [&](const uint32_t words[8]) {
        for (int i = 0; i < 8; ++i)
            for (int b = 0; b < 4; ++b) out[i * 4 + b] = uint8_t(words[i] >> (8 * b));
    };
    if (chunks == 1) {
        uint32_t w[16], cv[8];
        for (int i = 0; i < 8; ++i) cv[i] = IV[i];
        size_t blocks = n == 0 ? 1 : (n + 63) / 64;
        for (size_t b = 0; b < blocks; ++b) {
            size_t bo = b * 64, bl = bo < n ? std::min<size_t>(64, n - bo) : 0;
            load_block(data + bo, bl, w);
            uint32_t flags = (b == 0 ? 1u : 0u) | (b == blocks - 1 ? 2u : 0u);
            if (b == blocks - 1) {
                uint32_t out16[16];
                compress(cv, w, 0, uint32_t(bl), flags | 8u, out16);
                write_root(out16);
                return;
            }
            uint32_t out16[16];
            compress(cv, w, 0, uint32_t(bl), flags, out16);
            for (int i = 0; i < 8; ++i) cv[i] = out16[i];
        }
    }
    std::vector<std::array<uint32_t, 8>> level;
    for (size_t ci = 0; ci < chunks; ++ci) {
        std::array<uint32_t, 8> cv;
        chunk_cv(ci, cv.data());
        level.push_back(cv);
    }
    while (level.size() > 2) {
        std::vector<std::array<uint32_t, 8>> next;
        for (size_t i = 0; i + 1 < level.size(); i += 2) {
            std::array<uint32_t, 8> p;
            parent(level[i].data(), level[i + 1].data(), false, p.data());
            next.push_back(p);
        }
        if (level.size() & 1) next.push_back(level.back());
        level.swap(next);
    }
    uint32_t root[8];
    if (level.size() == 2) parent(level[0].data(), level[1].data(), true, root);
    else std::memcpy(root, level[0].data(), 32);
    write_root(root);
}

/* ------------------------------ io_uring -------------------------------- */
struct Uring {
    int fd = -1;
    io_uring_params p{};
    unsigned *sq_head = nullptr, *sq_tail = nullptr, *sq_mask = nullptr, *sq_array = nullptr,
             *cq_head = nullptr, *cq_tail = nullptr, *cq_mask = nullptr;
    io_uring_sqe *sqes = nullptr;
    io_uring_cqe *cqes = nullptr;
    void *sq_ptr = nullptr, *cq_ptr = nullptr;
    size_t sq_sz = 0, cq_sz = 0;
    ~Uring() {
        if (sqes) munmap(sqes, p.sq_entries * sizeof(io_uring_sqe));
        if (sq_ptr) munmap(sq_ptr, sq_sz);
        if (cq_ptr && cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        if (fd >= 0) close(fd);
    }
    bool init(unsigned entries) {
        fd = int(syscall(__NR_io_uring_setup, entries, &p));
        if (fd < 0) return false;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) sq_sz = cq_sz;
            sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                          IORING_OFF_SQ_RING);
            if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; return false; }
            cq_ptr = sq_ptr;
        } else {
            sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                          IORING_OFF_SQ_RING);
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                          IORING_OFF_CQ_RING);
            if (sq_ptr == MAP_FAILED || cq_ptr == MAP_FAILED) {
                if (sq_ptr == MAP_FAILED) sq_ptr = nullptr;
                else if (cq_ptr == MAP_FAILED) cq_ptr = nullptr;
                return false;
            }
        }
        sqes = static_cast<io_uring_sqe *>(
            mmap(nullptr, p.sq_entries * sizeof(io_uring_sqe), PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES));
        if (sqes == MAP_FAILED) { sqes = nullptr; return false; }
        sq_head = static_cast<unsigned *>(static_cast<void *>(static_cast<uint8_t *>(sq_ptr) + p.sq_off.head));
        sq_tail = static_cast<unsigned *>(static_cast<void *>(static_cast<uint8_t *>(sq_ptr) + p.sq_off.tail));
        sq_mask = static_cast<unsigned *>(static_cast<void *>(static_cast<uint8_t *>(sq_ptr) + p.sq_off.ring_mask));
        sq_array = static_cast<unsigned *>(static_cast<void *>(static_cast<uint8_t *>(sq_ptr) + p.sq_off.array));
        cq_head = static_cast<unsigned *>(static_cast<void *>(static_cast<uint8_t *>(cq_ptr) + p.cq_off.head));
        cq_tail = static_cast<unsigned *>(static_cast<void *>(static_cast<uint8_t *>(cq_ptr) + p.cq_off.tail));
        cq_mask = static_cast<unsigned *>(static_cast<void *>(static_cast<uint8_t *>(cq_ptr) + p.cq_off.ring_mask));
        cqes = static_cast<io_uring_cqe *>(static_cast<void *>(static_cast<uint8_t *>(cq_ptr) + p.cq_off.cqes));
        return true;
    }
};
struct ReadJob {
    int fd;
    uint64_t off;
    uint8_t *dst;
    uint32_t len;
};
static bool uring_read_jobs(Uring &ring, const std::vector<ReadJob> &jobs, uint64_t *bytes_done) {
    size_t queued = 0, submitted = 0, done = 0;
    while (done < jobs.size()) {
        unsigned head = __atomic_load_n(ring.cq_head, __ATOMIC_RELAXED);
        unsigned tail = __atomic_load_n(ring.cq_tail, __ATOMIC_ACQUIRE);
        while (head != tail) {
            io_uring_cqe &cqe = ring.cqes[head & *ring.cq_mask];
            size_t idx = size_t(cqe.user_data);
            if (idx >= jobs.size() || cqe.res != int(jobs[idx].len)) return false;
            ++done;
            if (bytes_done) *bytes_done += uint64_t(cqe.res);
            ++head;
        }
        __atomic_store_n(ring.cq_head, head, __ATOMIC_RELEASE);
        unsigned sq_head = __atomic_load_n(ring.sq_head, __ATOMIC_ACQUIRE);
        unsigned sq_tail = __atomic_load_n(ring.sq_tail, __ATOMIC_RELAXED);
        unsigned room = ring.p.sq_entries - (sq_tail - sq_head);
        while (queued < jobs.size() && room > 0) {
            unsigned idx = sq_tail & *ring.sq_mask;
            io_uring_sqe *sqe = &ring.sqes[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = jobs[queued].fd;
            sqe->off = jobs[queued].off;
            sqe->addr = reinterpret_cast<uint64_t>(jobs[queued].dst);
            sqe->len = jobs[queued].len;
            sqe->user_data = queued;
            ring.sq_array[idx] = idx;
            ++sq_tail;
            ++queued;
            --room;
        }
        __atomic_store_n(ring.sq_tail, sq_tail, __ATOMIC_RELEASE);
        unsigned to_submit = unsigned(queued - submitted);
        unsigned min_complete = (to_submit == 0 && done < jobs.size()) ? 1u : 0u;
        unsigned flags = min_complete ? IORING_ENTER_GETEVENTS : 0u;
        if (to_submit || min_complete) {
            int r = int(syscall(__NR_io_uring_enter, ring.fd, to_submit, min_complete, flags,
                                nullptr, 0));
            if (r < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                return false;
            }
            submitted += size_t(r);
        }
    }
    return true;
}

/* ------------------------------ arena ----------------------------------- */
static bool alloc_arena(size_t bytes, uint8_t **host, uint8_t **dev, bool *host_malloc,
                        bool *registered) {
    *host = nullptr;
    *dev = nullptr;
    *host_malloc = false;
    *registered = false;
    size_t align = 2u * 1024u * 1024u;
    size_t total = bytes + align;
    void *raw = mmap(nullptr, total, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << MAP_HUGE_SHIFT), -1, 0);
    if (raw == MAP_FAILED)
        raw = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return false;
    uintptr_t rawp = reinterpret_cast<uintptr_t>(raw);
    uintptr_t base = (rawp + align - 1) & ~(align - 1);
    if (base > rawp) munmap(raw, base - rawp);
    size_t tail = total - (base - rawp) - bytes;
    if (tail) munmap(reinterpret_cast<void *>(base + bytes), tail);
    madvise(reinterpret_cast<void *>(base), bytes, MADV_HUGEPAGE);
    void *dptr = nullptr;
    if (hipHostRegister(reinterpret_cast<void *>(base), bytes,
                        hipHostRegisterMapped | hipHostRegisterPortable) == hipSuccess) {
        if (hipHostGetDevicePointer(&dptr, reinterpret_cast<void *>(base), 0) == hipSuccess) {
            *host = reinterpret_cast<uint8_t *>(base);
            *dev = static_cast<uint8_t *>(dptr);
            *registered = true;
            return true;
        }
        report_cleanup(hipHostUnregister(reinterpret_cast<void *>(base)));
    }
    munmap(reinterpret_cast<void *>(base), bytes);
    void *m = nullptr;
    if (hipHostMalloc(&m, bytes, hipHostMallocMapped) != hipSuccess) return false;
    if (hipHostGetDevicePointer(&dptr, m, 0) != hipSuccess) {
        report_cleanup(hipHostFree(m));
        return false;
    }
    *host = static_cast<uint8_t *>(m);
    *dev = static_cast<uint8_t *>(dptr);
    *host_malloc = true;
    return true;
}
static void release_arena(uint8_t *host, bool host_malloc, bool registered, size_t bytes) {
    if (!host) return;
    if (host_malloc) report_cleanup(hipHostFree(host));
    else {
        if (registered) report_cleanup(hipHostUnregister(host));
        munmap(host, bytes);
    }
}

uint8_t storage_unpack(uint32_t storage, const uint8_t *src, uint64_t stored,
                       uint64_t logical, std::vector<uint8_t> &out) {
    switch (storage) {
    case HM_HMIDX_STORAGE_RAW: return stored == logical ? 1 : 0;
    case HM_HMIDX_STORAGE_UE8M0_2BIT:
        return unpack_u2(src, size_t(stored), logical, out) ? 1 : 0;
    case HM_HMIDX_STORAGE_ZIPSERV3B:
        return unpack_z3(src, size_t(stored), logical, out) ? 1 : 0;
    case HM_HMIDX_STORAGE_MODE_A:
        return unpack_mda2(src, size_t(stored), logical, out) ? 1 : 0;
    default: return 0;
    }
}

static bool native_zip3(const IndexTensor &t) {
    return t.storage == HM_HMIDX_STORAGE_ZIPSERV3B && t.dtype == DType::BF16 &&
           t.local_rows && t.local_cols && !(t.local_cols%32) &&
           !(t.section == HM_HMIDX_SECTION_DFLY && t.name.find(".shared_experts.") != std::string::npos);
}

size_t tensor_side_bytes(const IndexTensor &t, bool allow_u2) {
    if (t.storage == HM_HMIDX_STORAGE_RAW || native_zip3(t) || (allow_u2 && routed_u2(t))) return 0;
    return (t.logical_len+255)&~size_t(255);
}

// Only formats without a device reader consume the side arena. The host
// and device addresses can differ, including for the native scale directory.
bool TensorSide::bind(const IndexTensor &t, const uint8_t *src, const uint8_t *dev,
                      std::vector<uint8_t> &raw, TensorRef &tr, bool allow_u2) {
    if (!src || !dev || !t.stored_len || t.stored_len > t.logical_len) return false;
    tr = {dev,t.logical_len,t.dtype,t.axis,t.local_rows,t.local_cols,t.glob_rows,
          t.glob_cols,t.row_off,t.col_off,t.replicated,t.scale};
    if (t.section == HM_HMIDX_SECTION_DFLY && t.name.ends_with(".gate.bias_vl")) {
        if (t.stored_len%sizeof(float)) return false;
        for (size_t b = 0; b < t.stored_len; b += sizeof(float)) {
            float bias;
            std::memcpy(&bias,src+b,sizeof(bias));
            if (bias != 0.f) return false;
        }
    }
    if (t.storage == HM_HMIDX_STORAGE_RAW) return t.stored_len == t.logical_len;
    if (allow_u2 && routed_u2(t)) return scales2_view(src,dev,t.stored_len,t.logical_len,tr.scales2);
    if (native_zip3(t)) {
        tr.is_zip3 = zip3_view(src,dev,t.stored_len,t.logical_len,tr.zip3);
        return tr.is_zip3;
    }
    const auto advance = tensor_side_bytes(t, allow_u2);
    if (!host || !device || advance > remaining ||
        !storage_unpack(t.storage,src,t.stored_len,t.logical_len,raw) || raw.size() != t.logical_len)
        return false;
    std::memcpy(host,raw.data(),raw.size());
    tr.ptr = device;
    host += advance;
    device += advance;
    remaining -= advance;
    return true;
}

/* ------------------------- weight table build --------------------------- */
hm_engine_status_t build_model_table(Engine &e) {
    ModelWeights &w = e.w;
    bool ok = true;
    TensorRef missing{};
    auto get = [&](const std::string &name) -> TensorRef * {
        auto it = w.tensors.find(name);
        if (it == w.tensors.end()) {
            ok = false;
            return &missing;
        }
        return &it->second;
    };
    auto opt = [&](const std::string &name) -> TensorRef * {
        auto it = w.tensors.find(name);
        return it == w.tensors.end() ? nullptr : &it->second;
    };
    w.embed = *get("embed.weight");
    w.head = *get("head.weight");
    w.norm = *get("norm.weight");
    if (!ok) return HM_ENGINE_E_LOAD;
    w.head_rows = w.head.rows;
    w.head_off = w.head.row_off;
    w.layers.resize(w.has_ext_draft() ? kLayers : kLayers + kMtpLayers);
    for (int l = 0; l < int(w.layers.size()); ++l) {
        auto &L = w.layers[l];
        bool text = l < kLayers;
        std::string p = text ? ("layers." + std::to_string(l) + ".") : ("mtp." + std::to_string(l - kLayers) + ".");
        L.wq_a = *get(p + "attn.wq_a.weight");
        L.q_norm = *get(p + "attn.q_norm.weight");
        L.wq_b = *get(p + "attn.wq_b.weight");
        L.sink = *get(p + "attn.attn_sink");
        L.wkv = *get(p + "attn.wkv.weight");
        L.kv_norm = *get(p + "attn.kv_norm.weight");
        L.wo_a = *get(p + "attn.wo_a.weight");
        L.wo_b = *get(p + "attn.wo_b.weight");
        if (!ok) return HM_ENGINE_E_LOAD;
        L.wq_a_fp8 = L.wq_a.dtype == DType::F8;
        L.wq_b_fp8 = L.wq_b.dtype == DType::F8;
        L.wkv_fp8 = L.wkv.dtype == DType::F8;
        L.wo_a_fp8 = L.wo_a.dtype == DType::F8;
        L.wo_b_fp8 = L.wo_b.dtype == DType::F8;
        if (L.wq_a_fp8) {
            TensorRef *s = get(p + "attn.wq_a.scale");
            if (!s) return HM_ENGINE_E_LOAD;
            L.wq_a_scale = *s;
        }
        if (L.wq_b_fp8) {
            TensorRef *s = get(p + "attn.wq_b.scale");
            if (!s) return HM_ENGINE_E_LOAD;
            L.wq_b_scale = *s;
        }
        if (L.wkv_fp8) {
            TensorRef *s = get(p + "attn.wkv.scale");
            if (!s) return HM_ENGINE_E_LOAD;
            L.wkv_scale = *s;
        }
        if (L.wo_a_fp8) {
            TensorRef *s = get(p + "attn.wo_a.scale");
            if (!s) return HM_ENGINE_E_LOAD;
            L.wo_a_scale = *s;
        }
        if (L.wo_b_fp8) {
            TensorRef *s = get(p + "attn.wo_b.scale");
            if (!s) return HM_ENGINE_E_LOAD;
            L.wo_b_scale = *s;
        }
        L.wq_a_off = L.wq_a.row_off;
        L.wkv_off = L.wkv.row_off;
        group_alloc(text ? l : (l - kLayers), int(e.cfg.rank), &L.first_group, &L.n_groups);
        if (L.wq_b.rows % 512 != 0 || L.wq_b.rows / 512 != uint32_t(L.n_groups * 8))
            return HM_ENGINE_E_LOAD;
        L.local_heads = L.wq_b.rows / 512;
        if (L.wo_a.rows != uint32_t(L.n_groups * kOLora) || L.wo_b.cols != uint32_t(L.n_groups * kOLora))
            return HM_ENGINE_E_LOAD;
        if (text && compress_ratio(l) > 0) {
            if (is_kv_source(l)) {
                L.comp_wkv = *get(p + "attn.compressor.wkv.weight");
                L.comp_norm = *get(p + "attn.compressor.norm.weight");
                if (compress_ratio(l) > 1) {
                    L.comp_wgate = *get(p + "attn.compressor.wgate.weight");
                } else {
                    L.comp_wgate = TensorRef{};
                }
                if (!ok) return HM_ENGINE_E_LOAD;
                L.comp_wkv_fp8 = L.comp_wkv.dtype == DType::F8;
                L.comp_wgate_fp8 = L.comp_wgate.dtype == DType::F8;
                L.comp_wkv_off = L.comp_wkv.row_off;
                L.comp_wgate_off = L.comp_wgate.row_off;
            }
            if (is_index_source(l)) {
                L.idx_wq_b = *get(p + "attn.indexer.wq_b.weight");
                L.idx_wq_b_scale = *get(p + "attn.indexer.wq_b.scale");
                L.idx_wproj = *get(p + "attn.indexer.weights_proj.weight");
                if (!ok) return HM_ENGINE_E_LOAD;
                if (is_kv_source(l)) {
                    L.idx_wk = *get(p + "attn.indexer.wk.weight");
                    L.idx_k_norm = *get(p + "attn.indexer.k_norm.weight");
                    if (!ok) return HM_ENGINE_E_LOAD;
                }
            }
        }
        L.gate_w = *get(p + "ffn.gate.weight");
        L.gate_bias = *get(p + "ffn.gate.bias");
        L.gate_bias_vl = *get(p + "ffn.gate.bias_vl");
        L.sh_w1 = *get(p + "ffn.shared_experts.w1.weight");
        L.sh_s1 = *get(p + "ffn.shared_experts.w1.scale");
        L.sh_w3 = *get(p + "ffn.shared_experts.w3.weight");
        L.sh_s3 = *get(p + "ffn.shared_experts.w3.scale");
        L.sh_w2 = *get(p + "ffn.shared_experts.w2.weight");
        L.sh_s2 = *get(p + "ffn.shared_experts.w2.scale");
        L.attn_norm = *get(p + "attn_norm.weight");
        L.ffn_norm = *get(p + "ffn_norm.weight");
        L.hc_attn_fn = *get(p + "hc_attn_fn");
        L.hc_attn_base = *get(p + "hc_attn_base");
        L.hc_attn_scale = *get(p + "hc_attn_scale");
        L.hc_ffn_fn = *get(p + "hc_ffn_fn");
        L.hc_ffn_base = *get(p + "hc_ffn_base");
        L.hc_ffn_scale = *get(p + "hc_ffn_scale");
        if (!ok) return HM_ENGINE_E_LOAD;
        L.hc_off = L.hc_attn_fn.row_off;
        L.gate_fp8 = L.gate_w.dtype == DType::F8;
        L.gate_rows = L.gate_w.rows;
        L.gate_off = L.gate_w.row_off;
        L.experts_count = text ? kExperts : kMtpExperts;
        L.moe_topk = text ? kTopK : kMtpTopK;
        L.experts.resize(L.experts_count + 1);
        L.experts_u2.clear();
        for (uint32_t ex = 0; ex < L.experts_count; ++ex) {
            std::string ep = p + "ffn.experts." + std::to_string(ex) + ".";
            TensorRef *w1 = get(ep + "w1.weight"), *s1 = get(ep + "w1.scale");
            TensorRef *w3 = get(ep + "w3.weight"), *s3 = get(ep + "w3.scale");
            TensorRef *w2 = get(ep + "w2.weight"), *s2 = get(ep + "w2.scale");
            if (!ok) return HM_ENGINE_E_LOAD;
            bool packed = s1->scales2.codes;
            if (packed != bool(s3->scales2.codes) || packed != bool(s2->scales2.codes) ||
                (ex && packed != !L.experts_u2.empty())) return HM_ENGINE_E_LOAD;
            if (packed) {
                hm_expert_u2 u{{w1->ptr,s1->scales2},{w3->ptr,s3->scales2},{w2->ptr,s2->scales2}};
                if (!hm::valid_u2(u.w1) || !hm::valid_u2(u.w3) || !hm::valid_u2(u.w2))
                    return HM_ENGINE_E_LOAD;
                L.experts_u2.push_back(u);
                L.experts[ex] = {};
            } else {
                L.experts[ex] = hm_expert{{w1->ptr, s1->ptr}, {w3->ptr, s3->ptr}, {w2->ptr, s2->ptr}};
            }
        }
        L.experts[L.experts_count] = hm_expert{{L.sh_w1.ptr, L.sh_s1.ptr},
                                               {L.sh_w3.ptr, L.sh_s3.ptr},
                                               {L.sh_w2.ptr, L.sh_s2.ptr}};
        if (text && is_engram_layer(l)) {
            L.has_engram = true;
            L.engram_idx = l == 1 ? 0 : 1;
            L.engram_wkv = *get(p + "engram.wkv.weight");
            L.engram_wkv_scale = *get(p + "engram.wkv.scale");
            L.engram_q = *get(p + "engram.q_weight");
            L.engram_k = *get(p + "engram.k_weight");
            if (!ok) return HM_ENGINE_E_LOAD;
        }
    }
    w.patch_w.local = *get("vision.patch_embed.proj.weight");
    w.patch_b.local = *get("vision.patch_embed.proj.bias");
    w.norm_w.local = *get("vision.norm.weight");
    w.aligner_w1.local = *get("aligner.w1.weight");
    w.aligner_w1_b.local = *get("aligner.w1.bias");
    w.aligner_w2.local = *get("aligner.w2.weight");
    w.aligner_w2_b.local = *get("aligner.w2.bias");
    w.image_start.local = *get("image_start");
    w.image_end.local = *get("image_end");
    w.image_newline.local = *get("image_newline");
    if (!ok) return HM_ENGINE_E_LOAD;
    w.vision_blocks.resize(32);
    for (int b = 0; b < 32; ++b) {
        auto &V = w.vision_blocks[b];
        std::string p = "vision.blocks." + std::to_string(b) + ".";
        V.wqkv_w.local = *get(p + "attn.wqkv.weight");
        V.wqkv_b.local = *get(p + "attn.wqkv.bias");
        V.wo_w.local = *get(p + "attn.wo.weight");
        V.wo_b.local = *get(p + "attn.wo.bias");
        V.mlp_w1.local = *get(p + "mlp.w1.weight");
        V.mlp_w2.local = *get(p + "mlp.w2.weight");
        V.norm1.local = *get(p + "norm1.weight");
        V.norm2.local = *get(p + "norm2.weight");
        if (!ok) return HM_ENGINE_E_LOAD;
    }
    if (auto *r = opt("mtp.0.main_proj.weight")) {
        w.mtp_main_proj = *r;
        TensorRef *s = get("mtp.0.main_proj.scale");
        if (!s) return HM_ENGINE_E_LOAD;
        w.mtp_main_proj_scale = *s;
        w.mtp_main_norm = *get("mtp.0.main_norm.weight");
    }
    if (auto *r = opt("mtp.2.markov_head.embed.weight")) {
        w.markov_embed = *r;
        w.markov_head = *get("mtp.2.markov_head.head.weight");
        w.confidence_proj = *get("mtp.2.confidence_head.proj.weight");
        w.mtp_norm = *get("mtp.2.norm.weight");
        if (!ok) return HM_ENGINE_E_LOAD;
    }
    return HM_ENGINE_OK;
}

/* ------------------------------ loader ---------------------------------- */
void ModelWeights::Arena::release() {
    release_arena(host, host_malloc, registered, bytes);
    *this = {};
}

static hm_engine_status_t load_fail(Engine &e, hm_load_shards_out_t *out, hm_engine_status_t st,
                                    uint32_t stage, uint32_t file, uint64_t tensor) {
    if (out) {
        out->error_stage = stage;
        out->error_file = file;
        out->error_tensor_id = tensor;
    }
    ModelWeights &w = e.w;
    release_arena(w.arena_host, w.arena_host_malloc, w.arena_registered, w.arena_bytes);
    release_arena(w.side_host, w.side_host_malloc, w.side_registered, w.side_bytes);
    w.vision_arena.release();
    w.dfly_arena.release();
    w.dfly_side.release();
    w.dfly.reset();
    w.dspine2.reset();
    w.arena_host = w.side_host = nullptr;
    w.arena_dev = w.side_dev = nullptr;
    w.tensors.clear();
    w.layers.clear();
    return st;
}

static void engram_offsets(ModelWeights &w, unsigned li) {
    uint64_t cursor = 0;
    for (unsigned j = 0; j < 8; ++j) {
        w.engram_col_starts[li][j] = cursor;
        cursor += hm_engram_bucket_prime(li,w.engram_cols[li][j]);
    }
    w.engram_total_rows[li] = cursor;
}

bool bind_engram_layout(ModelWeights &w, const IndexFile &idx, unsigned rank) {
    if (rank >= HM_RDMA_WORLD_SIZE || rank != idx.rank) return false;
    for (unsigned li = 0; li < 2; ++li) {
        const auto key = "layers."+std::to_string(kEngramLayers[li])+".engram.wkv.";
        const IndexTensor *weight = nullptr, *scale = nullptr;
        const auto wname = key+"weight", sname = key+"scale";
        for (const auto &d : idx.tensors) {
            if (d.name == wname) weight = &d;
            if (d.name == sname) scale = &d;
        }
        if (!weight) return false;
        w.engram_cols_loaded[li] = true;
        w.engram_sliced[li] = !weight->slice_origins.empty();
        if (!w.engram_sliced[li]) {
            if (!idx.binary || (scale && !scale->slice_origins.empty())) return false;
            continue; // Binary-only shards are resolved against both files at connect.
        }
        if (weight->slice_origins.size() != 8 || !scale || scale->slice_origins.size() != 8)
            return false;
        uint32_t used = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const auto origin = weight->slice_origins[j], col = origin/256;
            if (origin%256 || col >= HM_ENGRAM_COLS || (used & (1u<<col)) ||
                scale->slice_origins[j] != origin/32) return false;
            used |= 1u<<col;
            w.engram_cols[li][j] = col;
        }
        engram_offsets(w,li);
    }
    return w.engram_sliced[0] == w.engram_sliced[1];
}

bool resolve_engram_files(ModelWeights &w, const EngramSizes &bytes) {
    if (!w.engram_cols_loaded[0] || !w.engram_cols_loaded[1]) return false;
    auto valid = [](uint64_t rows, uint64_t bytes) {
        return bytes == (rows+HM_ENGRAM_ROWS_PER_BLOCK-1)/HM_ENGRAM_ROWS_PER_BLOCK*HM_ENGRAM_BLOCK_BYTES;
    };
    if (w.engram_sliced[0] || w.engram_sliced[1])
        return w.engram_sliced[0] && w.engram_sliced[1] &&
               valid(w.engram_total_rows[0],bytes[0]) && valid(w.engram_total_rows[1],bytes[1]);
    // The three rotations permute the same sorted column sets. Their prime
    // bucket sizes distinguish them. Require a unique match across both files.
    unsigned matches = 0;
    for (unsigned owner = 0; owner < HM_RDMA_WORLD_SIZE; ++owner) {
        unsigned cols[8], n = 0;
        EngramSizes rows{};
        for (unsigned col = 0; col < HM_ENGRAM_COLS; ++col) {
            if (hm_engram_column_owner(col) != owner) continue;
            if (n == std::size(cols)) return false;
            cols[n++] = col;
            for (unsigned li = 0; li < 2; ++li) rows[li] += hm_engram_bucket_prime(li,col);
        }
        if (n != std::size(cols) || !valid(rows[0],bytes[0]) || !valid(rows[1],bytes[1])) continue;
        ++matches;
        for (unsigned li = 0; li < 2; ++li) {
            std::copy_n(cols,n,w.engram_cols[li]);
            engram_offsets(w,li);
        }
    }
    return matches == 1;
}

hm_engine_status_t load_shards(Engine &e, const hm_load_shards_req_t &req, hm_load_shards_out_t *out) {
    if (out) std::memset(out, 0, sizeof(*out));
    if (req.gguf_paths || req.gguf_count) {
        if (has_legacy_shard_fields(req)) return HM_ENGINE_E_INVALID;
        return nemo_load_shards(e, req, out);
    }
    if (!e.cfg.index_path) return HM_ENGINE_E_INVALID;
    double t0 = mono_ns();
    IndexFile idx;
    hm_engine_status_t st = parse_index_file(e.cfg.index_path, e.cfg.rank, &idx);
    if (st != HM_ENGINE_OK) return load_fail(e, out, st, 1, 0, 0);
    e.manifest = idx.manifest;
    e.index_digest = idx.digest;
    const char *dfly_index = std::getenv("HALOMESH_DFLY_INDEX");
    const char *dfly_shard = std::getenv("HALOMESH_DFLY_SHARD");
    const char *ds2_index = std::getenv("HALOMESH_DSPINE2_INDEX");
    const char *ds2_shard = std::getenv("HALOMESH_DSPINE2_SHARD");
    if (bool(dfly_index) != bool(dfly_shard) || (dfly_index && (!*dfly_index || !*dfly_shard)))
        return HM_ENGINE_E_INVALID;
    if (bool(ds2_index) != bool(ds2_shard) || (ds2_index && (!*ds2_index || !*ds2_shard)))
        return HM_ENGINE_E_INVALID;
    if (dfly_index && ds2_index) return HM_ENGINE_E_INVALID;
    const bool use_dspine2 = ds2_index != nullptr;
    const char *index = use_dspine2 ? ds2_index : dfly_index;
    const char *shard = use_dspine2 ? ds2_shard : dfly_shard;
    const uint32_t draft_sec = use_dspine2 ? HM_HMIDX_SECTION_DSPINE2 : HM_HMIDX_SECTION_DFLY;
    const char *paths[kHmidxSections] = {req.text_path, req.mtp_path, req.vision_path,
                                         use_dspine2 ? nullptr : shard,
                                         use_dspine2 ? shard : nullptr};
    if (idx.section_sizes[HM_HMIDX_SECTION_DFLY] != 0 ||
        idx.section_sizes[HM_HMIDX_SECTION_DSPINE2] != 0)
        return load_fail(e, out, HM_ENGINE_E_LOAD, 1, 3, 0);
    if (index) {
        IndexFile draft;
        st = parse_index_file(index, e.cfg.rank, &draft);
        e.draft_digest = draft.digest;
        const size_t want_tensors = use_dspine2 ? 2456u : 2392u;
        if (st != HM_ENGINE_OK || draft.tensors.size() != want_tensors ||
            !draft.section_sizes[draft_sec] ||
            draft.digest_alg != HM_HMIDX_DIGEST_SHA256 ||
            draft.section_sizes[draft_sec] > (uint64_t(4) << 30))
            return load_fail(e, out, HM_ENGINE_E_LOAD, 1, draft_sec, 0);
        std::erase_if(idx.tensors, [](const auto &t) { return t.section == HM_HMIDX_SECTION_MTP; });
        idx.section_sizes[HM_HMIDX_SECTION_MTP] = 0;
        idx.section_sizes[draft_sec] = draft.section_sizes[draft_sec];
        idx.section_has_sha[draft_sec] = draft.section_has_sha[draft_sec];
        std::memcpy(idx.section_sha[draft_sec], draft.section_sha[draft_sec], 32);
        std::sort(draft.tensors.begin(), draft.tensors.end(),
                  [](auto &x, auto &y) { return x.dest_off < y.dest_off; });
        uint64_t prev = 0;
        for (auto &t : draft.tensors) {
            const bool valid_storage =
                t.storage == HM_HMIDX_STORAGE_RAW ||
                (t.storage == HM_HMIDX_STORAGE_ZIPSERV3B && t.dtype == DType::BF16) ||
                (use_dspine2 && t.storage == HM_HMIDX_STORAGE_UE8M0_2BIT && t.dtype == DType::E8M0);
            if (t.section != draft_sec || t.dest_off < prev || !t.stored_len ||
                t.stored_len > t.logical_len || !t.has_sha || !valid_storage)
                return load_fail(e, out, HM_ENGINE_E_LOAD, 1, draft_sec, 0);
            prev = t.dest_off + t.stored_len;
            idx.tensors.push_back(std::move(t));
        }
    }
    for (int k = 0; k < 3; ++k)
        if (idx.section_sizes[k] > (uint64_t(1) << 40)) return HM_ENGINE_E_CAPACITY;
    const LoadArenaLayout layout = load_arena_layout(idx.section_sizes);
    const uint64_t bases[2] = {layout.base[0], layout.base[1]};
    const uint64_t total = layout.main_arena_bytes;
    if (layout.resident_total_bytes == 0) return load_fail(e, out, HM_ENGINE_E_LOAD, 1, 0, 0);
    ModelWeights &w = e.w;
    if (total && !alloc_arena(size_t(total), &w.arena_host, &w.arena_dev,
                              &w.arena_host_malloc, &w.arena_registered))
        return load_fail(e, out, HM_ENGINE_E_HIP, 2, 0, 0);
    w.arena_bytes = size_t(total);
    auto allocate = [](ModelWeights::Arena &a, size_t n) {
        a.bytes = arena_align_2m(n);
        return !n || alloc_arena(a.bytes, &a.host, &a.dev, &a.host_malloc, &a.registered);
    };
    if (!allocate(w.vision_arena, idx.section_sizes[2]))
        return load_fail(e, out, HM_ENGINE_E_HIP, 2, 2, 0);
    const uint64_t ext_draft_bytes = idx.section_sizes[3] + idx.section_sizes[4];
    if (!allocate(w.dfly_arena, ext_draft_bytes))
        return load_fail(e, out, HM_ENGINE_E_HIP, 2, draft_sec, 0);
    uint8_t *host[kHmidxSections] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    uint8_t *dev[kHmidxSections] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int k = 0; k < 2; ++k) {
        if (!idx.section_sizes[k]) continue;
        host[k] = w.arena_host + bases[k];
        dev[k] = w.arena_dev + bases[k];
    }
    host[2] = w.vision_arena.host;
    dev[2] = w.vision_arena.dev;
    host[draft_sec] = w.dfly_arena.host;
    dev[draft_sec] = w.dfly_arena.dev;
    struct FdGuard {
        int fds[kHmidxSections] = {-1, -1, -1, -1, -1};
        ~FdGuard() {
            for (int &fd : fds)
                if (fd >= 0) { close(fd); fd = -1; }
        }
    } direct_guard;
    int (&direct_fd)[kHmidxSections] = direct_guard.fds;
    bool files_present[kHmidxSections] = {};
    std::vector<ReadJob> jobs;
    uint64_t dense_end = 0;
    for (const auto &t : idx.tensors) {
        if (t.section == HM_HMIDX_SECTION_TEXT && t.expert < 0 &&
            t.name.find(".ffn.experts.") == std::string::npos)
            dense_end = std::max(dense_end, t.dest_off + t.stored_len);
    }
    dense_end = (dense_end + 4095) & ~uint64_t(4095);
    for (int k = 0; k < int(kHmidxSections); ++k) {
        uint64_t sz = idx.section_sizes[k];
        if (!sz) continue;
        if (!paths[k]) return load_fail(e, out, HM_ENGINE_E_LOAD, 2, uint32_t(k), 0);
        struct stat sb;
        if (stat(paths[k], &sb) != 0 || uint64_t(sb.st_size) != sz)
            return load_fail(e, out, HM_ENGINE_E_LOAD, 2, uint32_t(k), 0);
        if (k < 3 && req.expected_bytes[k] != 0 && req.expected_bytes[k] != sz)
            return load_fail(e, out, HM_ENGINE_E_LOAD, 2, uint32_t(k), 0);
        files_present[k] = true;
        uint64_t aligned = sz / 4096 * 4096;
        if (dense_end > aligned && k == HM_HMIDX_SECTION_TEXT) dense_end = aligned;
        if (aligned) {
            direct_fd[k] = open(paths[k], O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (direct_fd[k] < 0) return load_fail(e, out, HM_ENGINE_E_LOAD, 2, uint32_t(k), 0);
        }
    }
    auto add_jobs = [&](int k, uint64_t start, uint64_t end) {
        uint64_t sz = idx.section_sizes[k];
        uint64_t aligned = sz / 4096 * 4096;
        end = std::min(end, aligned);
        const uint64_t chunk = 4u << 20;
        for (uint64_t off = start; off < end; off += chunk) {
            uint32_t len = uint32_t(std::min(chunk, end - off));
            jobs.push_back({direct_fd[k], off, host[k] + off, len});
        }
    };
    if (files_present[0] && direct_fd[0] >= 0) add_jobs(0, 0, dense_end);
    if (files_present[2] && direct_fd[2] >= 0) add_jobs(2, 0, idx.section_sizes[2]);
    if (files_present[3] && direct_fd[3] >= 0) add_jobs(3, 0, idx.section_sizes[3]);
    if (files_present[4] && direct_fd[4] >= 0) add_jobs(4, 0, idx.section_sizes[4]);
    if (files_present[1] && direct_fd[1] >= 0) add_jobs(1, 0, idx.section_sizes[1]);
    if (files_present[0] && direct_fd[0] >= 0 && dense_end < idx.section_sizes[0])
        add_jobs(0, dense_end, idx.section_sizes[0]);
    uint64_t nvme_bytes = 0;
    if (!jobs.empty()) {
        Uring ring;
        unsigned depth = e.cfg.load_queue_depth ? e.cfg.load_queue_depth : 8;
        depth = std::clamp<unsigned>(depth, 4, 256);
        if (!ring.init(depth) || !uring_read_jobs(ring, jobs, &nvme_bytes))
            return load_fail(e, out, HM_ENGINE_E_LOAD, 2, 0, 0);
    }
    for (int k = 0; k < int(kHmidxSections); ++k) {
        if (!files_present[k]) continue;
        uint64_t sz = idx.section_sizes[k];
        uint64_t aligned = sz / 4096 * 4096;
        if (aligned < sz) {
            int fd = open(paths[k], O_RDONLY | O_CLOEXEC);
            if (fd < 0) return load_fail(e, out, HM_ENGINE_E_LOAD, 2, uint32_t(k), 0);
            size_t tail = size_t(sz - aligned), got = 0;
            while (got < tail) {
                ssize_t n = pread(fd, host[k] + aligned + got, tail - got,
                                  off_t(aligned + got));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    close(fd);
                    return load_fail(e, out, HM_ENGINE_E_LOAD, 2, uint32_t(k), 0);
                }
                if (n == 0) { close(fd); return load_fail(e, out, HM_ENGINE_E_LOAD, 2, uint32_t(k), 0); }
                got += size_t(n);
            }
            if (direct_fd[k] >= 0) close(direct_fd[k]);
            direct_fd[k] = fd;
            nvme_bytes += tail;
        }
        int fd = direct_fd[k];
        const int advice = posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED);
        if (advice)
            std::fprintf(stderr,"halomesh_runtime: drop-behind section %d: %s\n",k,std::strerror(advice));
        close(fd);
        direct_fd[k] = -1;
    }
    if (req.verify_blake3) {
        uint32_t alg = idx.binary ? idx.digest_alg : HM_HMIDX_DIGEST_SHA256;
        auto digest = [&](uint32_t section, const uint8_t *p, size_t n, uint8_t o[32]) {
            if (section < 3 && alg == HM_HMIDX_DIGEST_BLAKE3) blake3_digest(p, n, o);
            else sha256(p, n, o);
        };
        for (int k = 0; k < int(kHmidxSections); ++k) {
            if (!idx.section_sizes[k]) continue;
            if (!idx.section_has_sha[k]) return load_fail(e, out, HM_ENGINE_E_LOAD, 3, uint32_t(k), 0);
            uint8_t got[32];
            digest(k, host[k], size_t(idx.section_sizes[k]), got);
            if (std::memcmp(got, idx.section_sha[k], 32) != 0)
                return load_fail(e, out, HM_ENGINE_E_LOAD, 3, uint32_t(k), 0);
        }
        for (size_t t = 0; t < idx.tensors.size(); ++t) {
            const auto &d = idx.tensors[t];
            if (!d.has_sha) return load_fail(e, out, HM_ENGINE_E_LOAD, 3, d.section, t);
            uint8_t got[32];
            digest(d.section, host[d.section] + d.dest_off, size_t(d.stored_len), got);
            if (std::memcmp(got, d.sha, 32) != 0)
                return load_fail(e, out, HM_ENGINE_E_LOAD, 3, d.section, t);
        }
    }
    // Layers with any raw routed-expert scale unpack all routed scales in that layer so
    // the MoE kernel always sees uniform storage per layer.
    const LayerU2Table layer_u2_ok = compute_layer_u2_ok(idx.tensors);
    auto allow_u2_for = [&](const IndexTensor &t) { return layer_allows_u2(layer_u2_ok, t); };
    uint64_t side[2] = {};
    for (const auto &t : idx.tensors) side[t.section >= 3] += tensor_side_bytes(t, allow_u2_for(t));
    w.side_bytes = arena_align_2m(side[0]);
    if ((side[0] && !alloc_arena(w.side_bytes, &w.side_host, &w.side_dev,
                                 &w.side_host_malloc, &w.side_registered)) ||
        !allocate(w.dfly_side, side[1]))
        return load_fail(e, out, HM_ENGINE_E_HIP, 4, 0, 0);
    TensorSide extra[] = {{w.side_host,w.side_dev,w.side_bytes},
                          {w.dfly_side.host,w.dfly_side.dev,w.dfly_side.bytes}};
    std::vector<uint8_t> raw;
    for (size_t i = 0; i < idx.tensors.size(); ++i) {
        const auto &t = idx.tensors[i];
        const auto *src = host[t.section] + t.dest_off;
        TensorRef tr;
        if (!extra[t.section >= 3].bind(t,src,dev[t.section]+t.dest_off,raw,tr,allow_u2_for(t)))
            return load_fail(e,out,HM_ENGINE_E_LOAD,4,t.section,i);
        if (!w.tensors.emplace(t.name, tr).second)
            return load_fail(e, out, HM_ENGINE_E_LOAD, 4, t.section, i);
    }
    if (index) {
        const bool bound = use_dspine2 ? bind_dspine2(w, e.cfg.rank) : bind_dfly(w, e.cfg.rank);
        if (!bound) return load_fail(e, out, HM_ENGINE_E_LOAD, 5, draft_sec, 0);
    }
    if (!bind_engram_layout(w,idx,e.cfg.rank)) return load_fail(e,out,HM_ENGINE_E_LOAD,5,0,0);
    st = build_model_table(e);
    if (st != HM_ENGINE_OK) return load_fail(e, out, st, 5, 0, 0);
    w.loaded = true;
    e.load_done = true;
    double elapsed = mono_ns() - t0;
    w.meta.nvme_read_bytes = nvme_bytes;
    w.meta.resident_bytes = layout.resident_total_bytes + w.side_bytes + w.dfly_arena.bytes +
                            w.dfly_side.bytes;
    if (out) {
        out->resident_bytes = w.meta.resident_bytes;
        out->nvme_read_bytes = nvme_bytes;
        out->elapsed_ns = uint64_t(elapsed);
        for (int k = 0; k < 3; ++k)
            out->per_file_ns[k] = files_present[k] ? uint64_t(elapsed) : 0;
        out->files_loaded = uint32_t(files_present[0] + files_present[1] + files_present[2] +
                                     files_present[3] + files_present[4]);
        out->verify_ok = req.verify_blake3 ? 1u : 0u;
        out->vocab_size = kVocab;
        out->eos_token_id = kEosId;
        out->bos_token_id = kBosId;
        out->pad_token_id = kPadId;
    }
    return HM_ENGINE_OK;
}

void release_vision_shard(ModelWeights &w) {
    (void)release_vision_shard_arena(w);
}

} // namespace hmrt
