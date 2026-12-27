#include "execution_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <drm/amdxdna_accel.h>
#include <fcntl.h>
#include <limits>
#include <thread>
#include <unordered_set>
#include <unistd.h>

namespace hm::audio::xdna2 {

static_assert(kDpm0PowerMode == uint64_t(POWER_MODE_LOW), "DPM0 must map to POWER_MODE_LOW");

namespace {

constexpr uint64_t kMaxAbiNameLength = 256ull;
constexpr uint32_t kMaxBatchInstances = 16u;
constexpr uint32_t kMaxVerifyPositions = 8u;
constexpr uint64_t kMaxSelfKvBytesRequest = uint64_t(4096u) * kSelfKvBytesPerToken;
constexpr uint32_t kMaxDrainTimeoutMs = 60000u;
constexpr uint32_t kMaxOperationTimeoutMs = 300000u;

uint64_t sat_add(uint64_t a, uint64_t b) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return std::numeric_limits<uint64_t>::max();
    return a + b;
}

uint64_t sat_mul(uint64_t a, uint64_t b) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

uint64_t align_up_checked(uint64_t value, uint64_t align, bool &ok) {
    ok = false;
    if (align == 0 || (align & (align - 1ull)) != 0) return 0;
    if (value > std::numeric_limits<uint64_t>::max() - (align - 1ull)) return 0;
    ok = true;
    return (value + align - 1ull) & ~(align - 1ull);
}

bool tensor_bytes_from_shape(const std::array<uint32_t, 4> &shape, uint8_t rank, uint64_t &out,
                             std::string &err) {
    if (rank == 0 || rank > 4) {
        err = "planned tensor has invalid rank";
        return false;
    }
    uint64_t elems = 1;
    for (uint8_t i = 0; i < rank; ++i) {
        if (shape[i] == 0) {
            err = "planned tensor has zero dimension";
            return false;
        }
        elems = sat_mul(elems, uint64_t(shape[i]));
        if (elems == std::numeric_limits<uint64_t>::max()) {
            err = "planned tensor shape overflows";
            return false;
        }
    }
    if (elems > std::numeric_limits<uint64_t>::max() / 2ull) {
        err = "planned tensor BF16 byte size overflows";
        return false;
    }
    out = elems * 2ull;
    return true;
}

bool append_tensor(std::vector<PlannedTensor> &dst, PlannedTensorRole role, WeightBoId bo,
                   std::string name, std::initializer_list<uint32_t> shape, uint64_t &cursor,
                   std::string &err) {
    if (shape.size() == 0 || shape.size() > 4) {
        err = "planned tensor " + name + " has unsupported rank";
        return false;
    }
    PlannedTensor t;
    t.name = std::move(name);
    t.role = role;
    t.bo = bo;
    uint8_t idx = 0;
    for (uint32_t dim : shape) t.shape[idx++] = dim;
    t.rank = idx;
    if (!tensor_bytes_from_shape(t.shape, t.rank, t.bytes, err)) {
        err = "planned tensor " + t.name + ": " + err;
        return false;
    }
    t.bo_offset = cursor;
    if (cursor > std::numeric_limits<uint64_t>::max() - t.bytes) {
        err = "planned tensor " + t.name + " offset overflows";
        return false;
    }
    cursor += t.bytes;
    dst.push_back(std::move(t));
    return true;
}

bool append_module_tensor(PlannedWeightModule &module, PlannedTensorRole role, WeightBoId bo,
                          std::string name, std::initializer_list<uint32_t> shape,
                          uint64_t &cursor, std::string &err) {
    const size_t before = module.tensors.size();
    if (!append_tensor(module.tensors, role, bo, std::move(name), shape, cursor, err)) return false;
    module.bytes += module.tensors[before].bytes;
    return true;
}

bool build_encoder_layer(uint32_t i, uint64_t &cursor, CohereEncoderLayerPlan &layer,
                         std::string &err) {
    layer = CohereEncoderLayerPlan{};
    layer.index = i;
    const std::string base = "encoder.layers." + std::to_string(i) + ".";

    layer.conv.name = base + "conv";
    if (!append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.batch_norm.bias", {768u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.batch_norm.running_mean", {768u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.batch_norm.running_var", {768u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.batch_norm.weight", {768u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.depthwise_conv.bias", {768u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.depthwise_conv.weight", {768u, 1u, 9u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.pointwise_conv1.bias", {1536u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.pointwise_conv1.weight", {1536u, 768u, 1u}, cursor,
                              err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.pointwise_conv2.bias", {768u}, cursor, err) ||
        !append_module_tensor(layer.conv, PlannedTensorRole::EncoderConv, WeightBoId::Encoder,
                              base + "conv.pointwise_conv2.weight", {768u, 768u, 1u}, cursor,
                              err)) {
        return false;
    }

    layer.attention.name = base + "self_attn";
    if (!append_module_tensor(layer.attention, PlannedTensorRole::EncoderAttention,
                              WeightBoId::Encoder, base + "self_attn.k_norm.weight", {96u},
                              cursor, err) ||
        !append_module_tensor(layer.attention, PlannedTensorRole::EncoderAttention,
                              WeightBoId::Encoder, base + "self_attn.q_norm.weight", {96u},
                              cursor, err) ||
        !append_module_tensor(layer.attention, PlannedTensorRole::EncoderAttention,
                              WeightBoId::Encoder, base + "self_attn.linear_k.weight",
                              {768u, 768u}, cursor, err) ||
        !append_module_tensor(layer.attention, PlannedTensorRole::EncoderAttention,
                              WeightBoId::Encoder, base + "self_attn.linear_out.bias", {768u},
                              cursor, err) ||
        !append_module_tensor(layer.attention, PlannedTensorRole::EncoderAttention,
                              WeightBoId::Encoder, base + "self_attn.linear_out.weight",
                              {768u, 768u}, cursor, err) ||
        !append_module_tensor(layer.attention, PlannedTensorRole::EncoderAttention,
                              WeightBoId::Encoder, base + "self_attn.linear_q.weight",
                              {768u, 768u}, cursor, err) ||
        !append_module_tensor(layer.attention, PlannedTensorRole::EncoderAttention,
                              WeightBoId::Encoder, base + "self_attn.linear_v.weight",
                              {768u, 768u}, cursor, err)) {
        return false;
    }

    auto build_ffn = [&](PlannedWeightModule &mod, const std::string &sub) -> bool {
        mod.name = base + sub;
        const std::string p = base + sub + ".";
        return append_module_tensor(mod, PlannedTensorRole::EncoderFeedForward, WeightBoId::Encoder,
                                    p + "down_proj.bias", {768u}, cursor, err) &&
               append_module_tensor(mod, PlannedTensorRole::EncoderFeedForward, WeightBoId::Encoder,
                                    p + "down_proj.weight", {768u, 2304u}, cursor, err) &&
               append_module_tensor(mod, PlannedTensorRole::EncoderFeedForward, WeightBoId::Encoder,
                                    p + "gate_proj.bias", {2304u}, cursor, err) &&
               append_module_tensor(mod, PlannedTensorRole::EncoderFeedForward, WeightBoId::Encoder,
                                    p + "gate_proj.weight", {2304u, 768u}, cursor, err) &&
               append_module_tensor(mod, PlannedTensorRole::EncoderFeedForward, WeightBoId::Encoder,
                                    p + "up_proj.bias", {2304u}, cursor, err) &&
               append_module_tensor(mod, PlannedTensorRole::EncoderFeedForward, WeightBoId::Encoder,
                                    p + "up_proj.weight", {2304u, 768u}, cursor, err);
    };
    if (!build_ffn(layer.feed_forward1, "feed_forward1") ||
        !build_ffn(layer.feed_forward2, "feed_forward2")) {
        return false;
    }

    layer.norms.name = base + "norms";
    if (!append_module_tensor(layer.norms, PlannedTensorRole::EncoderNorm, WeightBoId::Encoder,
                              base + "norm_conv.weight", {768u}, cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::EncoderNorm, WeightBoId::Encoder,
                              base + "norm_feed_forward1.weight", {768u}, cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::EncoderNorm, WeightBoId::Encoder,
                              base + "norm_feed_forward2.weight", {768u}, cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::EncoderNorm, WeightBoId::Encoder,
                              base + "norm_self_att.weight", {768u}, cursor, err)) {
        return false;
    }

    if (layer.conv.bytes != kEncConvModuleBytes ||
        layer.attention.bytes != kEncAttentionModuleBytes ||
        layer.feed_forward1.bytes != kEncFeedForwardBytes ||
        layer.feed_forward2.bytes != kEncFeedForwardBytes ||
        layer.norms.bytes != kEncNormBytes) {
        err = "encoder layer " + std::to_string(i) + " module byte totals drifted";
        return false;
    }
    layer.bytes = layer.conv.bytes + layer.attention.bytes + layer.feed_forward1.bytes +
                  layer.feed_forward2.bytes + layer.norms.bytes;
    if (layer.bytes != kEncLayerBytes) {
        err = "encoder layer " + std::to_string(i) + " total byte invariant failed";
        return false;
    }
    return true;
}

bool build_decoder_layer(uint32_t i, uint64_t &step_cursor, uint64_t &once_cursor,
                         CohereDecoderLayerPlan &layer, std::string &err) {
    layer = CohereDecoderLayerPlan{};
    layer.index = i;
    const std::string base = "transf_decoder._decoder.layers." + std::to_string(i) + ".";

    layer.self_attention.name = base + "self_attention";
    if (!append_module_tensor(layer.self_attention, PlannedTensorRole::DecoderSelfAttention,
                              WeightBoId::DecStep, base + "self_attention.q_proj.weight",
                              {1024u, 1024u}, step_cursor, err) ||
        !append_module_tensor(layer.self_attention, PlannedTensorRole::DecoderSelfAttention,
                              WeightBoId::DecStep, base + "self_attention.k_proj.weight",
                              {512u, 1024u}, step_cursor, err) ||
        !append_module_tensor(layer.self_attention, PlannedTensorRole::DecoderSelfAttention,
                              WeightBoId::DecStep, base + "self_attention.v_proj.weight",
                              {512u, 1024u}, step_cursor, err) ||
        !append_module_tensor(layer.self_attention, PlannedTensorRole::DecoderSelfAttention,
                              WeightBoId::DecStep, base + "self_attention.o_proj.weight",
                              {1024u, 1024u}, step_cursor, err)) {
        return false;
    }

    layer.cross_attention.name = base + "cross_attention";
    if (!append_module_tensor(layer.cross_attention, PlannedTensorRole::DecoderCrossAttention,
                              WeightBoId::DecStep, base + "cross_attention.q_proj.weight",
                              {1024u, 1024u}, step_cursor, err) ||
        !append_module_tensor(layer.cross_attention, PlannedTensorRole::DecoderCrossAttention,
                              WeightBoId::DecStep, base + "cross_attention.o_proj.weight",
                              {1024u, 1024u}, step_cursor, err)) {
        return false;
    }

    layer.cross_kv_once.name = base + "cross_attention_kv_once";
    if (!append_module_tensor(layer.cross_kv_once, PlannedTensorRole::DecoderCrossKvOnce,
                              WeightBoId::DecOnce, base + "cross_attention.k_proj.weight",
                              {1024u, 1024u}, once_cursor, err) ||
        !append_module_tensor(layer.cross_kv_once, PlannedTensorRole::DecoderCrossKvOnce,
                              WeightBoId::DecOnce, base + "cross_attention.v_proj.weight",
                              {1024u, 1024u}, once_cursor, err)) {
        return false;
    }

    layer.ffn.name = base + "ffn";
    if (!append_module_tensor(layer.ffn, PlannedTensorRole::DecoderFeedForward, WeightBoId::DecStep,
                              base + "ffn.gate_proj.weight", {3072u, 1024u}, step_cursor, err) ||
        !append_module_tensor(layer.ffn, PlannedTensorRole::DecoderFeedForward, WeightBoId::DecStep,
                              base + "ffn.up_proj.weight", {3072u, 1024u}, step_cursor, err) ||
        !append_module_tensor(layer.ffn, PlannedTensorRole::DecoderFeedForward, WeightBoId::DecStep,
                              base + "ffn.down_proj.weight", {1024u, 3072u}, step_cursor, err)) {
        return false;
    }

    layer.norms.name = base + "norms";
    if (!append_module_tensor(layer.norms, PlannedTensorRole::DecoderNorm, WeightBoId::DecStep,
                              base + "self_norm.weight", {1024u}, step_cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::DecoderNorm, WeightBoId::DecStep,
                              base + "cross_norm.weight", {1024u}, step_cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::DecoderNorm, WeightBoId::DecStep,
                              base + "ffn_norm.weight", {1024u}, step_cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::DecoderNorm, WeightBoId::DecStep,
                              base + "self_attention.q_norm.weight", {128u}, step_cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::DecoderNorm, WeightBoId::DecStep,
                              base + "self_attention.k_norm.weight", {128u}, step_cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::DecoderNorm, WeightBoId::DecStep,
                              base + "cross_attention.q_norm.weight", {128u}, step_cursor, err) ||
        !append_module_tensor(layer.norms, PlannedTensorRole::DecoderNorm, WeightBoId::DecStep,
                              base + "cross_attention.k_norm.weight", {128u}, step_cursor, err)) {
        return false;
    }

    layer.step_bytes = layer.self_attention.bytes + layer.cross_attention.bytes + layer.ffn.bytes +
                       layer.norms.bytes;
    layer.once_bytes = layer.cross_kv_once.bytes;
    if (layer.step_bytes != kDecLayerStepBytes || layer.once_bytes != kDecCrossKvBytesPerLayer) {
        err = "decoder layer " + std::to_string(i) + " byte invariant failed";
        return false;
    }
    return true;
}

bool validate_plan_bo_layout(const CohereWeightPlan &plan, std::string &err) {
    struct Span {
        WeightBoId bo;
        uint64_t offset;
        uint64_t bytes;
        std::string name;
    };
    std::vector<Span> spans;
    std::unordered_set<std::string> names;

    auto collect = [&](const std::vector<PlannedTensor> &tensors) -> bool {
        for (const auto &t : tensors) {
            if (t.name.empty() || !names.insert(t.name).second) {
                err = "planned tensor name missing or duplicated: '" + t.name + "'";
                return false;
            }
            uint64_t want = 0;
            if (!tensor_bytes_from_shape(t.shape, t.rank, want, err) || want != t.bytes) {
                err = "planned tensor " + t.name + " bytes do not match its BF16 shape";
                return false;
            }
            spans.push_back(Span{t.bo, t.bo_offset, t.bytes, t.name});
        }
        return true;
    };

    if (!collect(plan.pre_encode) || !collect(plan.encoder_final_norm) ||
        !collect(plan.decoder_bridge_once) || !collect(plan.decoder_lm_head) ||
        !collect(plan.decoder_final_norm) || !collect(plan.aux_ctc_head)) {
        return false;
    }
    for (const auto &layer : plan.encoder_layers) {
        if (!collect(layer.conv.tensors) || !collect(layer.attention.tensors) ||
            !collect(layer.feed_forward1.tensors) || !collect(layer.feed_forward2.tensors) ||
            !collect(layer.norms.tensors)) {
            return false;
        }
    }
    for (const auto &layer : plan.decoder_layers) {
        if (!collect(layer.self_attention.tensors) || !collect(layer.cross_attention.tensors) ||
            !collect(layer.cross_kv_once.tensors) || !collect(layer.ffn.tensors) ||
            !collect(layer.norms.tensors)) {
            return false;
        }
    }

    std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) {
        if (a.bo != b.bo) return uint32_t(a.bo) < uint32_t(b.bo);
        if (a.offset != b.offset) return a.offset < b.offset;
        return a.name < b.name;
    });
    std::array<uint64_t, kWeightBoCount> cursor{};
    for (const auto &s : spans) {
        const size_t idx = size_t(s.bo);
        if (idx >= kWeightBoCount) {
            err = "planned tensor " + s.name + " references invalid BO";
            return false;
        }
        if (s.offset != cursor[idx]) {
            err = "planned tensor " + s.name + " has gap/overlap at BO offset " +
                  std::to_string(s.offset) + " (expected " + std::to_string(cursor[idx]) + ")";
            return false;
        }
        if (s.bytes == 0 || cursor[idx] > std::numeric_limits<uint64_t>::max() - s.bytes) {
            err = "planned tensor " + s.name + " offset overflow";
            return false;
        }
        cursor[idx] += s.bytes;
    }

    for (size_t i = 0; i < kWeightBoCount; ++i) {
        const auto &bo = plan.bos[i];
        const auto want_id = static_cast<WeightBoId>(i);
        if (bo.id != want_id) {
            err = "weight plan BO id ordering mismatch";
            return false;
        }
        if (bo.used_bytes != cursor[i]) {
            err = "weight plan BO " + std::to_string(i) + " used_bytes mismatch";
            return false;
        }
        if (bo.used_bytes > bo.bo_bytes) {
            err = "weight plan BO " + std::to_string(i) + " used bytes exceed allocated BO";
            return false;
        }
        if (i == size_t(WeightBoId::ActivationKvRing)) {
            if (bo.used_bytes != 0 || bo.bo_bytes != kActivationKvRingBytes) {
                err = "activation/KV ring BO invariant failed";
                return false;
            }
            continue;
        }
        bool align_ok = false;
        const uint64_t aligned = align_up_checked(bo.used_bytes, kCohereBoAlignment, align_ok);
        if (!align_ok) {
            err = "weight plan BO alignment overflow";
            return false;
        }
        const uint64_t want_bo = (bo.used_bytes == 0) ? 0ull : aligned;
        if (bo.bo_bytes != want_bo) {
            err = "weight plan BO " + std::to_string(i) + " alignment mismatch";
            return false;
        }
    }

    if (plan.bos[size_t(WeightBoId::Encoder)].used_bytes != kEncoderAllBf16Bytes ||
        plan.bos[size_t(WeightBoId::DecOnce)].used_bytes != kDecOnceChunkBytes ||
        plan.bos[size_t(WeightBoId::DecStep)].used_bytes != kDecStepActiveBytes) {
        err = "weight plan reconciled BO byte totals drifted";
        return false;
    }
    const uint64_t want_ctc = plan.includes_ctc_head ? kAuxCtcHeadBytes : 0ull;
    if (plan.bos[size_t(WeightBoId::AuxCtc)].used_bytes != want_ctc) {
        err = "weight plan aux_ctc BO byte total mismatch";
        return false;
    }

    uint64_t pinned = 0;
    for (const auto &bo : plan.bos) pinned = sat_add(pinned, bo.bo_bytes);
    // Ring bytes are not resident weights.
    const uint64_t resident = plan.bos[size_t(WeightBoId::Encoder)].used_bytes +
                              plan.bos[size_t(WeightBoId::DecOnce)].used_bytes +
                              plan.bos[size_t(WeightBoId::DecStep)].used_bytes + want_ctc;
    if (plan.resident_weight_bytes != resident || plan.total_pinned_bytes != pinned) {
        err = "weight plan resident/total pinned byte totals mismatch";
        return false;
    }

    WeightAuditSummary summary{};
    summary.encoder_bf16_bytes = kEncoderAllBf16Bytes;
    summary.dec_once_bridge_bytes = kDecOnceBridgeBytesConst;
    summary.dec_once_cross_kv_bytes = kDecoderLayerCount * kDecCrossKvBytesPerLayer;
    summary.dec_once_chunk_bytes = kDecOnceChunkBytes;
    summary.dec_step_linear_and_lm_bytes = kDecStepActiveBytes - kDecStepNormBytes;
    summary.dec_step_norm_bytes = kDecStepNormBytes;
    summary.dec_step_active_bytes = kDecStepActiveBytes;
    summary.dec_total_bytes = kDecTotalBytes;
    summary.aux_ctc_head_bytes = kAuxCtcHeadBytes;
    WeightBoLayout layout{};
    if (!plan_weight_bos(summary, plan.includes_ctc_head, kDefaultPinnedRamBudgetBytes, layout,
                         err)) {
        return false;
    }
    if (plan.bos[size_t(WeightBoId::Encoder)].bo_bytes != layout.encoder_bo_bytes ||
        plan.bos[size_t(WeightBoId::DecOnce)].bo_bytes != layout.dec_once_bo_bytes ||
        plan.bos[size_t(WeightBoId::DecStep)].bo_bytes != layout.dec_step_bo_bytes ||
        plan.bos[size_t(WeightBoId::AuxCtc)].bo_bytes != layout.aux_ctc_bo_bytes ||
        plan.bos[size_t(WeightBoId::ActivationKvRing)].bo_bytes !=
            layout.activation_and_kv_ring_bytes ||
        plan.total_pinned_bytes != layout.total_pinned_bytes) {
        err = "weight plan BO sizes do not match plan_weight_bos contract";
        return false;
    }

    uint64_t want_tensors = plan.pre_encode.size() + plan.encoder_final_norm.size() +
                            plan.decoder_bridge_once.size() + plan.decoder_lm_head.size() +
                            plan.decoder_final_norm.size() + plan.aux_ctc_head.size();
    for (const auto &layer : plan.encoder_layers) {
        want_tensors += layer.conv.tensors.size() + layer.attention.tensors.size() +
                        layer.feed_forward1.tensors.size() + layer.feed_forward2.tensors.size() +
                        layer.norms.tensors.size();
    }
    for (const auto &layer : plan.decoder_layers) {
        want_tensors += layer.self_attention.tensors.size() + layer.cross_attention.tensors.size() +
                        layer.cross_kv_once.tensors.size() + layer.ffn.tensors.size() +
                        layer.norms.tensors.size();
    }
    if (plan.planned_tensor_count != want_tensors || spans.size() != want_tensors) {
        err = "weight plan tensor count mismatch";
        return false;
    }
    if (plan.arena.ring_bytes != kActivationKvRingBytes ||
        plan.arena.max_mel_bytes != kMaxMelSlotBytes ||
        plan.arena.mel_ping_pong_slots != 2u ||
        plan.arena.max_cross_kv_bytes != kMaxCrossKvBytes ||
        plan.arena.self_kv_bytes_per_token != kSelfKvBytesPerToken) {
        err = "weight plan arena invariants failed";
        return false;
    }
    return true;
}

uint64_t scalar_max_for_kind(KernelArgKind kind) {
    switch (kind) {
    case KernelArgKind::ScalarU8:
        return 0xffull;
    case KernelArgKind::ScalarU16:
        return 0xffffull;
    case KernelArgKind::ScalarU32:
        return 0xffffffffull;
    case KernelArgKind::ScalarU64:
        return std::numeric_limits<uint64_t>::max();
    case KernelArgKind::Buffer:
        return 0;
    }
    return 0;
}

bool valid_kind(KernelArgKind kind) {
    switch (kind) {
    case KernelArgKind::Buffer:
    case KernelArgKind::ScalarU8:
    case KernelArgKind::ScalarU16:
    case KernelArgKind::ScalarU32:
    case KernelArgKind::ScalarU64:
        return true;
    }
    return false;
}

uint64_t default_now_ns(void *) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

bool default_sleep_ns(uint64_t delay_ns, void *) {
    if (delay_ns == 0) return true;
    constexpr uint64_t kMaxSleepNs = 60000000000ull;
    const uint64_t bounded = std::min(delay_ns, kMaxSleepNs);
    std::this_thread::sleep_for(std::chrono::nanoseconds(bounded));
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Cohere invariant plan
// ---------------------------------------------------------------------------

bool build_cohere_weight_plan(bool include_ctc_head, CohereWeightPlan &out, std::string &err) {
    out = CohereWeightPlan{};
    out.includes_ctc_head = include_ctc_head;
    std::array<uint64_t, kWeightBoCount> cursor{};

    // Pre-encode 3x stride-2 subsampler (12 BF16 tensors, 6,571,520 B).
    if (!append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.0.weight", {256u, 1u, 3u, 3u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.0.bias", {256u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.2.weight", {256u, 1u, 3u, 3u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.2.bias", {256u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.3.weight", {256u, 256u, 1u, 1u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.3.bias", {256u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.5.weight", {256u, 1u, 3u, 3u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.5.bias", {256u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.6.weight", {256u, 256u, 1u, 1u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.conv.6.bias", {256u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.out.weight", {768u, 4096u},
                       cursor[size_t(WeightBoId::Encoder)], err) ||
        !append_tensor(out.pre_encode, PlannedTensorRole::PreEncode, WeightBoId::Encoder,
                       "encoder.pre_encode.out.bias", {768u},
                       cursor[size_t(WeightBoId::Encoder)], err)) {
        return false;
    }
    uint64_t pre_bytes = 0;
    for (const auto &t : out.pre_encode) pre_bytes += t.bytes;
    if (pre_bytes != kEncPreEncodeBytes) {
        err = "encoder pre_encode plan byte total mismatch";
        return false;
    }

    out.encoder_layers.resize(kEncoderLayerCount);
    for (uint32_t i = 0; i < kEncoderLayerCount; ++i) {
        if (!build_encoder_layer(i, cursor[size_t(WeightBoId::Encoder)], out.encoder_layers[i],
                                 err)) {
            return false;
        }
    }
    if (!append_tensor(out.encoder_final_norm, PlannedTensorRole::EncoderNorm,
                       WeightBoId::Encoder, "encoder.final_norm.weight", {768u},
                       cursor[size_t(WeightBoId::Encoder)], err)) {
        return false;
    }

    // Decoder once-per-chunk bridge + 4 layers of cross K/V projections.
    if (!append_tensor(out.decoder_bridge_once, PlannedTensorRole::DecoderBridgeOnce,
                       WeightBoId::DecOnce, "transf_decoder._decoder.encoder_bridge.weight",
                       {1024u, 768u}, cursor[size_t(WeightBoId::DecOnce)], err)) {
        return false;
    }
    out.decoder_layers.resize(kDecoderLayerCount);
    for (uint32_t i = 0; i < kDecoderLayerCount; ++i) {
        if (!build_decoder_layer(i, cursor[size_t(WeightBoId::DecStep)],
                                 cursor[size_t(WeightBoId::DecOnce)], out.decoder_layers[i],
                                 err)) {
            return false;
        }
    }
    if (!append_tensor(out.decoder_lm_head, PlannedTensorRole::LmHead, WeightBoId::DecStep,
                       "transf_decoder._decoder.embedding.token_embedding.weight",
                       {16384u, 1024u}, cursor[size_t(WeightBoId::DecStep)], err) ||
        !append_tensor(out.decoder_final_norm, PlannedTensorRole::DecoderNorm,
                       WeightBoId::DecStep, "transf_decoder._decoder.final_norm.weight", {1024u},
                       cursor[size_t(WeightBoId::DecStep)], err)) {
        return false;
    }

    if (include_ctc_head) {
        if (!append_tensor(out.aux_ctc_head, PlannedTensorRole::AuxCtcHead, WeightBoId::AuxCtc,
                           "aux_ctc.heads.8.net.1.weight", {14965u, 768u, 1u},
                           cursor[size_t(WeightBoId::AuxCtc)], err) ||
            !append_tensor(out.aux_ctc_head, PlannedTensorRole::AuxCtcHead, WeightBoId::AuxCtc,
                           "aux_ctc.heads.8.net.1.bias", {14965u},
                           cursor[size_t(WeightBoId::AuxCtc)], err)) {
            return false;
        }
    }

    auto make_bo = [&](WeightBoId id, uint64_t used, uint64_t bo_bytes) {
        const size_t idx = size_t(id);
        out.bos[idx] = CoherePlanBo{id, used, bo_bytes};
    };
    bool align_ok = false;
    const uint64_t enc_bo =
        align_up_checked(cursor[size_t(WeightBoId::Encoder)], kCohereBoAlignment, align_ok);
    if (!align_ok) {
        err = "encoder BO size alignment overflow";
        return false;
    }
    const uint64_t once_bo =
        align_up_checked(cursor[size_t(WeightBoId::DecOnce)], kCohereBoAlignment, align_ok);
    if (!align_ok) {
        err = "dec_once BO size alignment overflow";
        return false;
    }
    const uint64_t step_bo =
        align_up_checked(cursor[size_t(WeightBoId::DecStep)], kCohereBoAlignment, align_ok);
    if (!align_ok) {
        err = "dec_step BO size alignment overflow";
        return false;
    }
    uint64_t ctc_bo = 0;
    if (include_ctc_head) {
        ctc_bo = align_up_checked(cursor[size_t(WeightBoId::AuxCtc)], kCohereBoAlignment, align_ok);
        if (!align_ok) {
            err = "aux_ctc BO size alignment overflow";
            return false;
        }
    }
    make_bo(WeightBoId::Encoder, cursor[size_t(WeightBoId::Encoder)], enc_bo);
    make_bo(WeightBoId::DecOnce, cursor[size_t(WeightBoId::DecOnce)], once_bo);
    make_bo(WeightBoId::DecStep, cursor[size_t(WeightBoId::DecStep)], step_bo);
    make_bo(WeightBoId::AuxCtc, cursor[size_t(WeightBoId::AuxCtc)], ctc_bo);
    make_bo(WeightBoId::ActivationKvRing, 0, kActivationKvRingBytes);
    out.arena = CohereArenaPlan{};

    uint64_t count = 0;
    auto add_count = [&](const std::vector<PlannedTensor> &v) { count += v.size(); };
    add_count(out.pre_encode);
    for (const auto &l : out.encoder_layers) {
        add_count(l.conv.tensors);
        add_count(l.attention.tensors);
        add_count(l.feed_forward1.tensors);
        add_count(l.feed_forward2.tensors);
        add_count(l.norms.tensors);
    }
    add_count(out.encoder_final_norm);
    add_count(out.decoder_bridge_once);
    for (const auto &l : out.decoder_layers) {
        add_count(l.self_attention.tensors);
        add_count(l.cross_attention.tensors);
        add_count(l.cross_kv_once.tensors);
        add_count(l.ffn.tensors);
        add_count(l.norms.tensors);
    }
    add_count(out.decoder_lm_head);
    add_count(out.decoder_final_norm);
    add_count(out.aux_ctc_head);
    out.planned_tensor_count = count;
    const uint64_t ctc_bytes = include_ctc_head ? kAuxCtcHeadBytes : 0ull;
    out.resident_weight_bytes = sat_add(
        sat_add(kEncoderAllBf16Bytes, kDecOnceChunkBytes),
        sat_add(kDecStepActiveBytes, ctc_bytes));
    out.total_pinned_bytes =
        sat_add(sat_add(enc_bo, once_bo), sat_add(step_bo, sat_add(ctc_bo, kActivationKvRingBytes)));
    return validate_cohere_weight_plan(out, err);
}

bool validate_cohere_weight_plan(const CohereWeightPlan &plan, std::string &err) {
    if (plan.encoder_layers.size() != kEncoderLayerCount ||
        plan.decoder_layers.size() != kDecoderLayerCount) {
        err = "weight plan requires 24 encoder layers and 4 decoder layers";
        return false;
    }
    if (!plan.includes_ctc_head && !plan.aux_ctc_head.empty()) {
        err = "weight plan includes aux_ctc tensors while includes_ctc_head=false";
        return false;
    }
    if (plan.includes_ctc_head && plan.aux_ctc_head.empty()) {
        err = "weight plan missing aux_ctc head tensors";
        return false;
    }
    for (uint32_t i = 0; i < kEncoderLayerCount; ++i) {
        const auto &l = plan.encoder_layers[i];
        if (l.index != i || l.bytes != kEncLayerBytes || l.conv.bytes != kEncConvModuleBytes ||
            l.attention.bytes != kEncAttentionModuleBytes ||
            l.feed_forward1.bytes != kEncFeedForwardBytes ||
            l.feed_forward2.bytes != kEncFeedForwardBytes || l.norms.bytes != kEncNormBytes) {
            err = "encoder layer plan invariant failed at layer " + std::to_string(i);
            return false;
        }
    }
    for (uint32_t i = 0; i < kDecoderLayerCount; ++i) {
        const auto &l = plan.decoder_layers[i];
        if (l.index != i || l.step_bytes != kDecLayerStepBytes ||
            l.once_bytes != kDecCrossKvBytesPerLayer ||
            l.self_attention.bytes != kDecSelfLinearBytes ||
            l.cross_attention.bytes != kDecCrossQoBytes || l.ffn.bytes != kDecFfnBytes ||
            l.norms.bytes != kDecNormBytesPerLayer) {
            err = "decoder layer plan invariant failed at layer " + std::to_string(i);
            return false;
        }
    }
    if (plan.decoder_bridge_once.size() != 1 ||
        plan.decoder_bridge_once[0].bytes != kDecOnceBridgeBytesConst ||
        plan.decoder_lm_head.size() != 1 || plan.decoder_lm_head[0].bytes != kDecLmHeadBytes ||
        plan.decoder_final_norm.size() != 1 ||
        plan.decoder_final_norm[0].bytes != kDecFinalNormBytes) {
        err = "decoder non-layer tensor plan invariant failed";
        return false;
    }
    if (plan.encoder_final_norm.size() != 1 ||
        plan.encoder_final_norm[0].bytes != kEncFinalNormBytes) {
        err = "encoder final norm plan invariant failed";
        return false;
    }
    const uint64_t want_count = 805ull + 75ull + (plan.includes_ctc_head ? 2ull : 0ull);
    if (plan.planned_tensor_count != want_count) {
        err = "weight plan tensor count does not match 805 encoder + 75 decoder + aux_ctc";
        return false;
    }
    return validate_plan_bo_layout(plan, err);
}

// ---------------------------------------------------------------------------
// Bounded BO ranges & DMA plans
// ---------------------------------------------------------------------------

bool validate_bo_range(uint64_t bo_size, uint64_t offset, uint64_t size, std::string &err) {
    if (bo_size == 0) {
        err = "cannot operate on zero-sized BO";
        return false;
    }
    if (size == 0) {
        err = "BO range size must be > 0";
        return false;
    }
    if (offset > bo_size || size > bo_size - offset) {
        err = "BO range [offset=" + std::to_string(offset) + ", size=" + std::to_string(size) +
              "] exceeds BO size " + std::to_string(bo_size);
        return false;
    }
    return true;
}

bool find_bo_size(const std::vector<BoSize> &bos, uint64_t handle, uint64_t &out_size) {
    out_size = 0;
    for (const auto &b : bos) {
        if (b.handle == handle) {
            out_size = b.size;
            return true;
        }
    }
    return false;
}

bool validate_dma_plan(const DmaPlan &plan, const std::vector<BoSize> &bos, std::string &err) {
    for (const auto &t : plan.transfers) {
        if (t.direction != DmaDirection::ToDevice && t.direction != DmaDirection::FromDevice) {
            err = "DMA transfer has invalid direction";
            return false;
        }
        uint64_t bo_size = 0;
        if (!find_bo_size(bos, t.bo_handle, bo_size)) {
            err = "DMA transfer references unknown BO handle " + std::to_string(t.bo_handle);
            return false;
        }
        if (!validate_bo_range(bo_size, t.offset, t.size, err)) {
            err = "DMA transfer BO " + std::to_string(t.bo_handle) + ": " + err;
            return false;
        }
    }
    return true;
}

bool build_resident_weight_upload_plan(const CohereWeightPlan &plan,
                                       const std::array<uint64_t, kWeightBoCount> &bo_handles,
                                       ResidentWeightUploadPlan &out, std::string &err) {
    out = ResidentWeightUploadPlan{};
    if (!validate_cohere_weight_plan(plan, err)) return false;
    for (size_t i = 0; i < kWeightBoCount; ++i) {
        const auto &bo = plan.bos[i];
        if (bo.used_bytes == 0) continue;
        if (bo_handles[i] == 0) {
            err = "missing BO handle for resident weight BO " + std::to_string(i);
            return false;
        }
        if (!validate_bo_range(bo.bo_bytes, 0, bo.used_bytes, err)) return false;
        DmaTransfer t;
        t.bo_handle = bo_handles[i];
        t.direction = DmaDirection::ToDevice;
        t.offset = 0;
        t.size = bo.used_bytes;
        out.dma.transfers.push_back(t);
        out.bo_handles[i] = bo_handles[i];
        out.total_bytes = sat_add(out.total_bytes, bo.used_bytes);
    }
    if (out.total_bytes != plan.resident_weight_bytes) {
        err = "resident weight upload plan byte total mismatch";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Kernel ABI / invocation validation
// ---------------------------------------------------------------------------

bool validate_kernel_abi(const KernelAbi &abi, std::string &err) {
    if (abi.kernel_name.empty() || abi.kernel_name.size() > kMaxAbiNameLength ||
        abi.kernel_name.find('\0') != std::string::npos) {
        err = "kernel ABI name is empty, too long, or contains NUL";
        return false;
    }
    if (abi.args.size() > kKernelAbiMaxArgs) {
        err = "kernel ABI exceeds 64 argument safety cap";
        return false;
    }
    std::unordered_set<std::string> names;
    for (size_t i = 0; i < abi.args.size(); ++i) {
        const auto &a = abi.args[i];
        if (a.index != i) {
            err = "kernel ABI argument indices must be contiguous from 0";
            return false;
        }
        if (!valid_kind(a.kind)) {
            err = "kernel ABI argument " + std::to_string(i) + " has invalid kind";
            return false;
        }
        if (a.name.empty() || a.name.size() > kMaxAbiNameLength ||
            a.name.find('\0') != std::string::npos) {
            err = "kernel ABI argument name invalid at index " + std::to_string(i);
            return false;
        }
        if (!names.insert(a.name).second) {
            err = "duplicate kernel ABI argument name: " + a.name;
            return false;
        }
        if (a.kind != KernelArgKind::Buffer && a.min_buffer_bytes != 0) {
            err = "scalar kernel ABI argument has min_buffer_bytes";
            return false;
        }
        if (a.kind != KernelArgKind::Buffer &&
            (a.bo_flag != KernelBoFlag::Normal || a.memory_group != -1)) {
            err = "scalar kernel ABI argument has buffer flags or memory group";
            return false;
        }
        if (a.memory_group < -1) {
            err = "kernel ABI argument has invalid memory group";
            return false;
        }
        if (a.bo_flag != KernelBoFlag::Normal && a.bo_flag != KernelBoFlag::Cacheable &&
            a.bo_flag != KernelBoFlag::HostOnly) {
            err = "kernel ABI argument has invalid BO flag";
            return false;
        }
    }
    return true;
}

bool validate_kernel_invocation(const KernelAbi &abi, const KernelInvocation &invocation,
                                const std::vector<BoSize> &bos, std::string &err) {
    if (!validate_kernel_abi(abi, err)) return false;
    std::vector<uint8_t> bound(abi.args.size(), 0);
    auto mark = [&](uint32_t index, KernelArgKind want, const char *what,
                    std::string &out_err) -> bool {
        if (index >= abi.args.size()) {
            out_err = std::string("kernel ") + what + " binding references unknown arg index " +
                      std::to_string(index);
            return false;
        }
        if (bound[index] != 0) {
            out_err = std::string("kernel ") + what + " binding duplicates arg index " +
                      std::to_string(index);
            return false;
        }
        if (abi.args[index].kind != want) {
            out_err = std::string("kernel ") + what + " binding at index " + std::to_string(index) +
                      " does not match ABI argument kind";
            return false;
        }
        bound[index] = 1;
        return true;
    };

    for (const auto &b : invocation.buffers) {
        if (!mark(b.index, KernelArgKind::Buffer, "buffer", err)) return false;
        uint64_t bo_size = 0;
        if (!find_bo_size(bos, b.bo_handle, bo_size) || bo_size == 0) {
            err = "kernel buffer arg index " + std::to_string(b.index) +
                  " references unknown or zero-sized BO " + std::to_string(b.bo_handle);
            return false;
        }
        const uint64_t min_bytes = abi.args[b.index].min_buffer_bytes;
        if (min_bytes > 0 && bo_size < min_bytes) {
            err = "kernel buffer arg index " + std::to_string(b.index) + " requires " +
                  std::to_string(min_bytes) + " B but BO " + std::to_string(b.bo_handle) +
                  " is " + std::to_string(bo_size) + " B";
            return false;
        }
    }
    for (const auto &s : invocation.scalars) {
        if (s.index >= abi.args.size()) {
            err = "kernel scalar binding references unknown arg index " + std::to_string(s.index);
            return false;
        }
        const KernelArgKind kind = abi.args[s.index].kind;
        if (kind == KernelArgKind::Buffer) {
            err = "kernel scalar binding at index " + std::to_string(s.index) +
                  " targets a buffer argument";
            return false;
        }
        if (!mark(s.index, kind, "scalar", err)) return false;
        if (s.value > scalar_max_for_kind(kind)) {
            err = "kernel scalar value overflows argument width at index " + std::to_string(s.index);
            return false;
        }
    }
    for (size_t i = 0; i < bound.size(); ++i) {
        if (bound[i] == 0) {
            err = "kernel invocation missing binding for ABI arg index " + std::to_string(i) +
                  " (" + abi.args[i].name + ")";
            return false;
        }
    }
    return validate_dma_plan(invocation.dma, bos, err);
}

// ---------------------------------------------------------------------------
// Cohere AIE2p Pure BF16 GEMM xclbin binding (Layout Version 1)
// ---------------------------------------------------------------------------

KernelAbi cohere_gemm_kernel_abi() {
    KernelAbi abi;
    abi.kernel_name = kMlirAieKernelName;
    abi.args = {
        KernelArgSpec{kCohereGemmArgOpcode, KernelArgKind::ScalarU64, "opcode", 0, 0x00u,
                      KernelBoFlag::Normal, -1},
        KernelArgSpec{kCohereGemmArgInstr, KernelArgKind::Buffer, "instr_bo", 4, 0x08u,
                      KernelBoFlag::Cacheable, 1},
        KernelArgSpec{kCohereGemmArgNinstr, KernelArgKind::ScalarU32, "ninstr", 0, 0x10u,
                      KernelBoFlag::Normal, -1},
        KernelArgSpec{kCohereGemmArgA, KernelArgKind::Buffer, "bo0", 2, 0x14u,
                      KernelBoFlag::HostOnly, 3},
        KernelArgSpec{kCohereGemmArgB, KernelArgKind::Buffer, "bo1", 2, 0x1cu,
                      KernelBoFlag::HostOnly, 4},
        KernelArgSpec{kCohereGemmArgC, KernelArgKind::Buffer, "bo2", 2, 0x24u,
                      KernelBoFlag::HostOnly, 5},
    };
    return abi;
}

bool validate_cohere_gemm_kernel_abi(const KernelAbi &abi, std::string &err) {
    if (!validate_kernel_abi(abi, err)) return false;
    if (abi.kernel_name != kMlirAieKernelName) {
        err = "Cohere GEMM ABI kernel name must be 'MLIR_AIE'";
        return false;
    }
    if (abi.args.size() != kCohereGemmArgCount) {
        err = "Cohere GEMM ABI requires exactly 6 arguments";
        return false;
    }
    const KernelArgSpec expected[kCohereGemmArgCount] = {
        KernelArgSpec{kCohereGemmArgOpcode, KernelArgKind::ScalarU64, "", 0, 0x00u,
                      KernelBoFlag::Normal, -1},
        KernelArgSpec{kCohereGemmArgInstr, KernelArgKind::Buffer, "", 4, 0x08u,
                      KernelBoFlag::Cacheable, 1},
        KernelArgSpec{kCohereGemmArgNinstr, KernelArgKind::ScalarU32, "", 0, 0x10u,
                      KernelBoFlag::Normal, -1},
        KernelArgSpec{kCohereGemmArgA, KernelArgKind::Buffer, "", 2, 0x14u,
                      KernelBoFlag::HostOnly, 3},
        KernelArgSpec{kCohereGemmArgB, KernelArgKind::Buffer, "", 2, 0x1cu,
                      KernelBoFlag::HostOnly, 4},
        KernelArgSpec{kCohereGemmArgC, KernelArgKind::Buffer, "", 2, 0x24u,
                      KernelBoFlag::HostOnly, 5},
    };
    for (uint32_t i = 0; i < kCohereGemmArgCount; ++i) {
        const auto &a = abi.args[i];
        const auto &e = expected[i];
        if (a.index != e.index || a.kind != e.kind || a.min_buffer_bytes != e.min_buffer_bytes ||
            a.byte_offset != e.byte_offset || a.bo_flag != e.bo_flag ||
            a.memory_group != e.memory_group) {
            err = "Cohere GEMM ABI argument " + std::to_string(i) +
                  " does not match xclbin EMBEDDED_METADATA contract";
            return false;
        }
    }
    return true;
}

namespace {

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool safe_shape_artifact_path(const std::string &rel) {
    if (rel.empty() || rel.front() == '/') return false;
    size_t pos = 0;
    while (pos <= rel.size()) {
        const size_t slash = rel.find('/', pos);
        const size_t end = (slash == std::string::npos) ? rel.size() : slash;
        const std::string_view part(rel.data() + pos, end - pos);
        if (part.empty() || part == "." || part == "..") return false;
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    for (char c : rel) {
        if (c == '\\' || c == '\0') return false;
    }
    return true;
}

bool validate_shape_artifact_common(const GemmBf16ShapeArtifact &s, uint32_t m_padded,
                                    uint32_t k, uint32_t n, std::string &err) {
    if (s.key.empty() || !safe_shape_artifact_path(s.switches.rel_path) ||
        s.switches.sha256.size() != 64u) {
        err = "GEMM shape artifact missing/unsafe key or path/sha256";
        return false;
    }
    for (char c : s.switches.sha256) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                         (c >= 'A' && c <= 'F');
        if (!hex) {
            err = "GEMM shape artifact sha256 is not hex: " + s.key;
            return false;
        }
    }
    if (s.m_padded != m_padded || s.k != k || s.n != n) {
        err = "GEMM shape artifact metadata mismatch for " + s.key;
        return false;
    }
    return true;
}

bool checked_layout_elements(const GemmBf16Layout &layout, std::string &err) {
    uint64_t elems = 0;
    if (!checked_mul_u64(layout.m_padded, layout.k_padded, elems) ||
        elems != layout.a_elements) {
        err = "GEMM layout A element count overflow/mismatch";
        return false;
    }
    if (!checked_mul_u64(layout.k_padded, layout.n_padded, elems) ||
        elems != layout.b_elements) {
        err = "GEMM layout B element count overflow/mismatch";
        return false;
    }
    if (!checked_mul_u64(layout.m_padded, layout.n_padded, elems) ||
        elems != layout.c_elements) {
        err = "GEMM layout C element count overflow/mismatch";
        return false;
    }
    return true;
}

} // namespace

bool make_gemm_bf16_layout(const GemmBf16ShapeSpec &spec, GemmBf16Layout &out, std::string &err) {
    return make_gemm_bf16_layout(spec.kind, spec.cols, spec.m_padded, spec.k_padded, spec.n_padded,
                                 out, err);
}

bool make_gemm_bf16_layout(GemmBf16LayoutKind kind, uint32_t cols, uint32_t m_padded,
                           uint32_t k_padded, uint32_t n_padded, GemmBf16Layout &out,
                           std::string &err) {
    out = GemmBf16Layout{};
    if (m_padded == 0 || k_padded == 0 || n_padded == 0) {
        err = "GEMM layout dimensions must be non-zero";
        return false;
    }
    if (k_padded % kCohereGemmKChunk != 0) {
        err = "GEMM K_pad must be a multiple of 64";
        return false;
    }
    GemmBf16Layout l;
    l.kind = kind;
    l.cols = cols;
    l.m_padded = m_padded;
    l.k_padded = k_padded;
    l.n_padded = n_padded;
    if (kind == GemmBf16LayoutKind::Encoder) {
        if (cols != 1u && cols != 2u && cols != 4u && cols != 8u) {
            err = "encoder GEMM cols must be in {1,2,4,8}";
            return false;
        }
        l.m_groups = (cols == 8u) ? 2u : 1u;
        l.n_groups = (cols == 8u) ? 4u : cols;
        l.m_step = 16u * l.m_groups;
        l.n_step = 64u * l.n_groups;
    } else {
        if (cols != 1u && cols != 2u && cols != 4u) {
            err = "dec_one GEMM cols must be in {1,2,4}";
            return false;
        }
        if (m_padded != 8u && m_padded != 16u) {
            err = "dec_one GEMM supports only M_pad 8 or 16";
            return false;
        }
        l.m_groups = 1u;
        l.n_groups = cols;
        l.m_step = 8u;
        l.n_step = 128u * cols;
    }
    if (m_padded % l.m_step != 0) {
        err = "GEMM M_pad must be a multiple of m_step";
        return false;
    }
    if (n_padded % l.n_step != 0) {
        err = "GEMM N_pad must be a multiple of n_step";
        return false;
    }
    l.m_iters = m_padded / l.m_step;
    l.k_tiles = k_padded / kCohereGemmKChunk;
    l.n_tiles_per_col = n_padded / l.n_step;
    if (l.m_iters == 0 || l.k_tiles == 0 || l.n_tiles_per_col == 0) {
        err = "GEMM layout iteration/tile counts must be non-zero";
        return false;
    }
    uint64_t elems = 0;
    if (!checked_mul_u64(m_padded, k_padded, elems) || elems > std::numeric_limits<uint32_t>::max() / 2ull) {
        err = "GEMM A element count out of supported range";
        return false;
    }
    l.a_elements = elems;
    if (!checked_mul_u64(k_padded, n_padded, elems) || elems > std::numeric_limits<uint32_t>::max() / 2ull) {
        err = "GEMM B element count out of supported range";
        return false;
    }
    l.b_elements = elems;
    if (!checked_mul_u64(m_padded, n_padded, elems) || elems > std::numeric_limits<uint32_t>::max() / 2ull) {
        err = "GEMM C element count out of supported range";
        return false;
    }
    l.c_elements = elems;
    if (!checked_layout_elements(l, err)) return false;
    out = l;
    return true;
}

bool encoder_bucket_m_padded(uint32_t cols, uint32_t bucket_index, uint32_t &out,
                             std::string &err) {
    out = 0;
    if (bucket_index >= kNumBuckets) {
        err = "encoder bucket index out of range";
        return false;
    }
    if (cols != 1u && cols != 2u && cols != 4u && cols != 8u) {
        err = "encoder bucket cols must be in {1,2,4,8}";
        return false;
    }
    static constexpr uint32_t kEncFrames[kNumBuckets] = {13u, 26u, 51u, 101u, 201u, 438u};
    const uint32_t m_step = (cols == 8u) ? 32u : 16u;
    const uint32_t t = kEncFrames[bucket_index];
    out = ((t + m_step - 1u) / m_step) * m_step;
    return true;
}

bool gemm_bf16_encoder_shape_key(uint32_t k, uint32_t n, std::string &out) {
    out = "k" + std::to_string(k) + "_n" + std::to_string(n);
    return k > 0 && n > 0;
}

bool gemm_bf16_decoder_shape_key(uint32_t m, uint32_t k, uint32_t n, std::string &out) {
    out = "m" + std::to_string(m) + "_k" + std::to_string(k) + "_n" + std::to_string(n);
    return m > 0 && k > 0 && n > 0;
}

bool gemm_bf16_a_index(const GemmBf16Layout &l, uint32_t m, uint32_t k, uint64_t &out,
                       std::string &err) {
    out = 0;
    if (m >= l.m_padded || k >= l.k_padded) {
        err = "GEMM A index out of padded bounds";
        return false;
    }
    if (l.kind == GemmBf16LayoutKind::Encoder) {
        const uint32_t m_it = m / l.m_step;
        const uint32_t mg = (m % l.m_step) / 16u;
        const uint32_t r_core = (m % 16u) / 4u;
        const uint32_t r_in = m % 4u;
        const uint32_t k_it = k / 64u;
        const uint32_t k_in = k % 64u;
        const uint64_t outer = uint64_t(mg * l.m_iters + m_it) * l.k_tiles + k_it;
        out = outer * 1024ull + uint64_t(r_core) * 256ull + uint64_t(k_in) * 4ull + r_in;
    } else {
        const uint32_t m_it = m / 8u;
        const uint32_t m_half = (m % 8u) / 4u;
        const uint32_t r_in = m % 4u;
        const uint32_t k_it = k / 64u;
        const uint32_t k_in = k % 64u;
        const uint64_t outer = uint64_t(m_it) * l.k_tiles + k_it;
        out = outer * 512ull + uint64_t(m_half) * 256ull + uint64_t(k_in) * 4ull + r_in;
    }
    return out < l.a_elements;
}

bool gemm_bf16_b_index(const GemmBf16Layout &l, uint32_t k, uint32_t n, uint64_t &out,
                       std::string &err) {
    out = 0;
    if (k >= l.k_padded || n >= l.n_padded) {
        err = "GEMM B index out of padded bounds";
        return false;
    }
    const uint32_t k_it = k / 64u;
    const uint32_t k_in = k % 64u;
    const uint32_t n_it = n / l.n_step;
    const uint32_t n_in = n % 64u;
    if (l.kind == GemmBf16LayoutKind::Encoder) {
        const uint32_t ng = (n % l.n_step) / 64u;
        const uint64_t outer =
            uint64_t(ng * l.n_tiles_per_col + n_it) * l.k_tiles + k_it;
        out = outer * 4096ull + uint64_t(k_in) * 64ull + n_in;
    } else {
        const uint32_t ng = (n % l.n_step) / 128u;
        const uint32_t n_half = (n % 128u) / 64u;
        const uint64_t outer =
            uint64_t(ng * l.n_tiles_per_col + n_it) * l.k_tiles + k_it;
        out = outer * 8192ull + uint64_t(n_half) * 4096ull + uint64_t(k_in) * 64ull + n_in;
    }
    return out < l.b_elements;
}

bool gemm_bf16_c_index(const GemmBf16Layout &l, uint32_t m, uint32_t n, uint64_t &out,
                       std::string &err) {
    out = 0;
    if (m >= l.m_padded || n >= l.n_padded) {
        err = "GEMM C index out of padded bounds";
        return false;
    }
    const uint32_t m_it = m / l.m_step;
    const uint32_t n_it = n / l.n_step;
    const uint32_t n_in = n % 64u;
    if (l.kind == GemmBf16LayoutKind::Encoder) {
        const uint32_t mg = (m % l.m_step) / 16u;
        const uint32_t ng = (n % l.n_step) / 64u;
        const uint32_t c = mg * l.n_groups + ng;
        const uint64_t outer =
            uint64_t(c * l.m_iters + m_it) * l.n_tiles_per_col + n_it;
        out = outer * 1024ull + uint64_t(m % 16u) * 64ull + n_in;
    } else {
        const uint32_t ng = (n % l.n_step) / 128u;
        const uint32_t m_half = (m % 8u) / 4u;
        const uint32_t n_half = (n % 128u) / 64u;
        const uint32_t r_in = m % 4u;
        const uint32_t r_core = m_half * 2u + n_half;
        const uint64_t outer =
            uint64_t(ng * l.m_iters + m_it) * l.n_tiles_per_col + n_it;
        out = outer * 1024ull + uint64_t(r_core) * 256ull + uint64_t(r_in) * 64ull + n_in;
    }
    return out < l.c_elements;
}

bool pack_gemm_bf16_activation(const GemmBf16Layout &layout, const uint16_t *src_mk,
                               uint32_t m_valid, uint32_t k_valid, std::vector<uint16_t> &out,
                               std::string &err) {
    if (!src_mk || m_valid == 0 || k_valid == 0 || m_valid > layout.m_padded ||
        k_valid > layout.k_padded) {
        err = "activation pack source/valid bounds invalid";
        return false;
    }
    if (layout.a_elements > size_t(std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
        err = "activation pack target too large";
        return false;
    }
    std::vector<uint16_t> packed(size_t(layout.a_elements), 0u);
    for (uint32_t m = 0; m < m_valid; ++m) {
        for (uint32_t k = 0; k < k_valid; ++k) {
            uint64_t idx = 0;
            if (!gemm_bf16_a_index(layout, m, k, idx, err)) return false;
            packed[size_t(idx)] = src_mk[size_t(m) * k_valid + k];
        }
    }
    out.swap(packed);
    return true;
}

bool pack_gemm_bf16_weights(const GemmBf16Layout &layout, const uint16_t *w_nk, uint32_t n_valid,
                            uint32_t k_valid, std::vector<uint16_t> &out, std::string &err) {
    if (!w_nk || n_valid == 0 || k_valid == 0 || n_valid > layout.n_padded ||
        k_valid > layout.k_padded) {
        err = "weight pack source/valid bounds invalid";
        return false;
    }
    if (layout.b_elements > size_t(std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
        err = "weight pack target too large";
        return false;
    }
    std::vector<uint16_t> packed(size_t(layout.b_elements), 0u);
    for (uint32_t n = 0; n < n_valid; ++n) {
        for (uint32_t k = 0; k < k_valid; ++k) {
            uint64_t idx = 0;
            if (!gemm_bf16_b_index(layout, k, n, idx, err)) return false;
            packed[size_t(idx)] = w_nk[size_t(n) * k_valid + k];
        }
    }
    out.swap(packed);
    return true;
}

bool unpack_gemm_bf16_output(const GemmBf16Layout &layout, const uint16_t *packed_c,
                             uint32_t m_valid, uint32_t n_valid, std::vector<uint16_t> &out,
                             std::string &err) {
    if (!packed_c || m_valid == 0 || n_valid == 0 || m_valid > layout.m_padded ||
        n_valid > layout.n_padded) {
        err = "output unpack valid bounds invalid";
        return false;
    }
    uint64_t elems = 0;
    if (!checked_mul_u64(m_valid, n_valid, elems) ||
        elems > size_t(std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
        err = "output unpack size overflow";
        return false;
    }
    std::vector<uint16_t> unpacked(size_t(elems), 0u);
    for (uint32_t m = 0; m < m_valid; ++m) {
        for (uint32_t n = 0; n < n_valid; ++n) {
            uint64_t idx = 0;
            if (!gemm_bf16_c_index(layout, m, n, idx, err)) return false;
            unpacked[size_t(m) * n_valid + n] = packed_c[size_t(idx)];
        }
    }
    out.swap(unpacked);
    return true;
}

bool pack_gemm_bf16_switches(const uint8_t *bytes, size_t size, GemmBf16Switches &out,
                             std::string &err) {
    out.words.clear();
    if (!bytes || size == 0) {
        err = "switches bytes must be non-null and non-empty";
        return false;
    }
    if ((size & 3u) != 0) {
        err = "switches length must be a multiple of 4 bytes";
        return false;
    }
    if (size > kMaxGemmSwitchesBytes) {
        err = "switches length exceeds 1 MiB safety cap";
        return false;
    }
    out.words.resize(size / 4u);
    for (size_t i = 0; i < out.words.size(); ++i) {
        out.words[i] = uint32_t(bytes[i * 4u]) | (uint32_t(bytes[i * 4u + 1u]) << 8u) |
                       (uint32_t(bytes[i * 4u + 2u]) << 16u) |
                       (uint32_t(bytes[i * 4u + 3u]) << 24u);
    }
    return true;
}

bool gemm_bf16_switches_to_le_bytes(const GemmBf16Switches &switches, std::vector<uint8_t> &out,
                                    std::string &err) {
    out.clear();
    if (switches.words.empty()) {
        err = "switches word array is empty";
        return false;
    }
    if (switches.words.size() > kMaxGemmSwitchesBytes / 4u) {
        err = "switches word count exceeds 1 MiB safety cap";
        return false;
    }
    out.resize(switches.words.size() * 4u);
    for (size_t i = 0; i < switches.words.size(); ++i) {
        const uint32_t w = switches.words[i];
        out[i * 4u] = uint8_t(w & 0xffu);
        out[i * 4u + 1u] = uint8_t((w >> 8u) & 0xffu);
        out[i * 4u + 2u] = uint8_t((w >> 16u) & 0xffu);
        out[i * 4u + 3u] = uint8_t((w >> 24u) & 0xffu);
    }
    return true;
}

bool read_gemm_bf16_switches(const std::string &path, GemmBf16Switches &out, std::string &err) {
    out.words.clear();
    if (path.empty()) {
        err = "switches path is empty";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open switches artifact " + path;
        return false;
    }
    std::vector<uint8_t> raw;
    raw.reserve(4096);
    uint8_t buf[4096];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r == 0) break;
        if (r < 0) {
            ::close(fd);
            err = "read failed for switches artifact " + path;
            return false;
        }
        if (raw.size() + size_t(r) > kMaxGemmSwitchesBytes) {
            ::close(fd);
            err = "switches artifact exceeds 1 MiB safety cap: " + path;
            return false;
        }
        raw.insert(raw.end(), buf, buf + size_t(r));
    }
    ::close(fd);
    if (raw.empty()) {
        err = "switches artifact is empty: " + path;
        return false;
    }
    return pack_gemm_bf16_switches(raw.data(), raw.size(), out, err);
}

bool build_gemm_bf16_invocation(const KernelAbi &abi, const GemmBf16Layout &layout,
                                const GemmBf16KernelArgs &args, KernelInvocation &out,
                                std::string &err) {
    out = KernelInvocation{};
    if (!validate_cohere_gemm_kernel_abi(abi, err)) return false;
    GemmBf16Layout checked;
    if (!make_gemm_bf16_layout(layout.kind, layout.cols, layout.m_padded, layout.k_padded,
                               layout.n_padded, checked, err)) {
        return false;
    }
    if (args.instr_bo == 0 || args.bo_a == 0 || args.bo_b == 0 || args.bo_c == 0) {
        err = "GEMM invocation requires non-zero instr/A/B/C BO handles";
        return false;
    }
    if (args.instr_words == 0 || uint64_t(args.instr_words) * 4ull > kMaxGemmSwitchesBytes) {
        err = "GEMM invocation ninstr is zero or exceeds switches cap";
        return false;
    }
    if (checked.a_elements > std::numeric_limits<uint64_t>::max() / 2ull ||
        checked.b_elements > std::numeric_limits<uint64_t>::max() / 2ull ||
        checked.c_elements > std::numeric_limits<uint64_t>::max() / 2ull) {
        err = "GEMM invocation byte size overflow";
        return false;
    }
    out.scalars = {
        KernelScalarBinding{kCohereGemmArgOpcode, kCohereGemmOpcode},
        KernelScalarBinding{kCohereGemmArgNinstr, args.instr_words},
    };
    out.buffers = {
        KernelBufferBinding{kCohereGemmArgInstr, args.instr_bo},
        KernelBufferBinding{kCohereGemmArgA, args.bo_a},
        KernelBufferBinding{kCohereGemmArgB, args.bo_b},
        KernelBufferBinding{kCohereGemmArgC, args.bo_c},
    };
    // Instruction and weight BOs are synced once at prepare/bind; per-call DMA is A in, C out.
    out.dma.transfers = {
        DmaTransfer{args.bo_a, DmaDirection::ToDevice, 0, checked.a_elements * 2ull},
        DmaTransfer{args.bo_c, DmaDirection::FromDevice, 0, checked.c_elements * 2ull},
    };
    return true;
}

bool validate_gemm_bf16_encoder_shapes(uint32_t cols, uint32_t bucket_index, uint32_t m_padded,
                                       const std::vector<GemmBf16ShapeArtifact> &shapes,
                                       std::string &err) {
    uint32_t want_m = 0;
    if (!encoder_bucket_m_padded(cols, bucket_index, want_m, err)) return false;
    if (m_padded != want_m) {
        err = "encoder manifest m_padded does not match established bucket table";
        return false;
    }
    struct ShapeDef {
        uint32_t k;
        uint32_t n;
    };
    static constexpr ShapeDef kShapes[8] = {
        {768u, 768u}, {768u, 1536u}, {768u, 2304u},   {2304u, 768u},
        {768u, 1024u}, {1024u, 1024u}, {4096u, 768u}, {768u, 15104u},
    };
    if (shapes.size() != 8u) {
        err = "encoder manifest must declare exactly 8 GEMM shapes";
        return false;
    }
    for (const auto &def : kShapes) {
        std::string key;
        gemm_bf16_encoder_shape_key(def.k, def.n, key);
        const auto *s = find_gemm_bf16_shape_artifact(shapes, key);
        if (!s) {
            err = "encoder manifest missing shape " + key;
            return false;
        }
        if (!validate_shape_artifact_common(*s, m_padded, def.k, def.n, err)) return false;
        GemmBf16Layout layout;
        if (!make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, cols, m_padded, def.k, def.n,
                                   layout, err)) {
            return false;
        }
    }
    return true;
}

bool validate_gemm_bf16_decoder_shapes(uint32_t cols,
                                       const std::vector<GemmBf16ShapeArtifact> &shapes,
                                       std::string &err) {
    struct ShapeDef {
        uint32_t m;
        uint32_t k;
        uint32_t n;
    };
    static constexpr ShapeDef kShapes[10] = {
        {8u, 1024u, 512u},  {8u, 1024u, 1024u}, {8u, 1024u, 3072u},
        {8u, 3072u, 1024u}, {8u, 1024u, 16384u}, {16u, 1024u, 512u},
        {16u, 1024u, 1024u}, {16u, 1024u, 3072u}, {16u, 3072u, 1024u},
        {16u, 1024u, 16384u},
    };
    if (shapes.size() != 10u) {
        err = "dec_one manifest must declare exactly 10 GEMM shapes";
        return false;
    }
    for (const auto &def : kShapes) {
        std::string key;
        gemm_bf16_decoder_shape_key(def.m, def.k, def.n, key);
        const auto *s = find_gemm_bf16_shape_artifact(shapes, key);
        if (!s) {
            err = "dec_one manifest missing shape " + key;
            return false;
        }
        if (!validate_shape_artifact_common(*s, def.m, def.k, def.n, err)) return false;
        GemmBf16Layout layout;
        if (!make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, cols, def.m, def.k, def.n, layout,
                                   err)) {
            return false;
        }
    }
    return true;
}

const GemmBf16ShapeArtifact *find_gemm_bf16_shape_artifact(
    const std::vector<GemmBf16ShapeArtifact> &shapes, const std::string &key) {
    for (const auto &s : shapes) {
        if (s.key == key) return &s;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// DPM0-paced per-operation budget
// ---------------------------------------------------------------------------

bool validate_operation_limits(const OperationLimits &limits, const PacingPolicy &policy,
                               std::string &err) {
    if (limits.min_timeout_ms == 0 || limits.max_timeout_ms < limits.min_timeout_ms ||
        limits.max_timeout_ms > kMaxOperationTimeoutMs) {
        err = "invalid operation timeout limits";
        return false;
    }
    if (limits.drain_timeout_ms == 0 || limits.drain_timeout_ms > kMaxDrainTimeoutMs) {
        err = "invalid drain timeout limit";
        return false;
    }
    if (limits.max_pacing_delay_ms == 0 || limits.max_pacing_delay_ms > kMaxDrainTimeoutMs) {
        err = "invalid max pacing delay limit";
        return false;
    }
    if (!(limits.timeout_margin >= 1.0 && limits.timeout_margin <= 8.0)) {
        err = "operation timeout margin must be finite and within [1.0, 8.0]";
        return false;
    }
    if (limits.fixed_slack_ms > 10000u) {
        err = "operation fixed slack exceeds 10000 ms";
        return false;
    }
    if (policy.gpu_active) {
        if (!(policy.dram_cap_gbs_when_gpu_active > 0.0) ||
            !std::isfinite(policy.dram_cap_gbs_when_gpu_active)) {
            err = "GPU-active DRAM cap must be finite and > 0";
            return false;
        }
        if (limits.power_mode != kDpm0PowerMode) {
            err = "GPU-active operations require DPM0 (POWER_MODE_LOW) power mode";
            return false;
        }
    }
    if (limits.power_mode > uint32_t(POWER_MODE_TURBO)) {
        err = "invalid operation power mode";
        return false;
    }
    DramPacer probe(policy);
    return probe.validate_power_request(limits.power_mode, limits.active_cols, err);
}

uint64_t encoder_operation_dram_bytes(const BucketSelection &sel, bool run_ctc_head,
                                      uint64_t host_dma_bytes) {
    uint64_t bytes = sat_add(kEncoderAllBf16Bytes, kDecOnceChunkBytes);
    if (run_ctc_head) bytes = sat_add(bytes, kAuxCtcHeadBytes);
    bytes = sat_add(bytes, sel.bucket.mel_bf16_bytes);
    bytes = sat_add(bytes, sel.bucket.cross_kv_bytes);
    return sat_add(bytes, host_dma_bytes);
}

uint64_t decoder_operation_dram_bytes(uint32_t batch_size, uint32_t verify_k,
                                      uint64_t cross_kv_bytes, uint64_t self_kv_bytes,
                                      uint64_t host_dma_bytes) {
    const uint64_t kv_per_stream = sat_add(cross_kv_bytes, self_kv_bytes);
    const uint64_t streams = batch_size == 0 ? 1ull : uint64_t(batch_size);
    const uint64_t positions = verify_k == 0 ? 1ull : uint64_t(verify_k);
    const uint64_t kv_bytes = sat_mul(streams, sat_mul(positions, kv_per_stream));
    return sat_add(sat_add(kDecStepActiveBytes, kv_bytes), host_dma_bytes);
}

bool plan_operation_budget(const OperationBudgetRequest &request, const OperationLimits &limits,
                           const PacingPolicy &policy, DramPacer &pacer, uint64_t now_ns,
                           OperationBudget &out, std::string &err) {
    out = OperationBudget{};
    if (!validate_operation_limits(limits, policy, err)) return false;

    uint64_t bytes = 0;
    switch (request.kind) {
    case OperationKind::EncoderBucket: {
        const uint32_t idx = request.bucket.bucket.index;
        if (idx >= kNumBuckets) {
            err = "encoder bucket index out of range";
            return false;
        }
        const auto &spec = bucket_table()[idx];
        const auto &b = request.bucket.bucket;
        if (b.duration_s != spec.duration_s || b.mel_frames_cap != spec.mel_frames_cap ||
            b.enc_frames != spec.enc_frames || b.mel_bf16_bytes != spec.mel_bf16_bytes ||
            b.cross_kv_bytes != spec.cross_kv_bytes) {
            err = "encoder bucket selection does not match bucket_table invariant";
            return false;
        }
        if (request.bucket.input_frames < kMinMelFrames ||
            request.bucket.input_frames > spec.mel_frames_cap ||
            request.bucket.valid_frames == 0 ||
            request.bucket.valid_frames >= request.bucket.input_frames ||
            request.bucket.valid_enc_frames != subsample_enc_frames(request.bucket.valid_frames)) {
            err = "encoder bucket selection frame counts violate contract";
            return false;
        }
        bytes = encoder_operation_dram_bytes(request.bucket, request.run_ctc_head,
                                             request.host_dma_bytes);
        break;
    }
    case OperationKind::DecoderVerify: {
        if (request.batch_size == 0 || request.batch_size > kMaxBatchInstances) {
            err = "decoder batch_size must be within 1..16";
            return false;
        }
        if (request.verify_k == 0 || request.verify_k > kMaxVerifyPositions) {
            err = "decoder verify_k must be within 1..8";
            return false;
        }
        if (request.cross_kv_bytes == 0 || request.cross_kv_bytes > kMaxCrossKvBytes) {
            err = "decoder cross_kv_bytes out of established range";
            return false;
        }
        if (request.self_kv_bytes > kMaxSelfKvBytesRequest) {
            err = "decoder self_kv_bytes exceeds 4096-token KV cap";
            return false;
        }
        bytes = decoder_operation_dram_bytes(request.batch_size, request.verify_k,
                                             request.cross_kv_bytes, request.self_kv_bytes,
                                             request.host_dma_bytes);
        break;
    }
    case OperationKind::WeightLoad: {
        if (request.explicit_bytes == 0) {
            err = "weight load budget requires explicit_bytes > 0";
            return false;
        }
        bytes = sat_add(request.explicit_bytes, request.host_dma_bytes);
        break;
    }
    case OperationKind::RowOps: {
        bytes = sat_add(request.explicit_bytes, request.host_dma_bytes);
        break;
    }
    case OperationKind::BiasGemm: {
        if (request.explicit_bytes == 0) {
            err = "BiasGemm budget requires explicit_bytes > 0 for resident weight reads";
            return false;
        }
        bytes = sat_add(request.explicit_bytes, request.host_dma_bytes);
        break;
    }
    default:
        err = "unknown operation budget kind";
        return false;
    }
    if (bytes == 0 || bytes == std::numeric_limits<uint64_t>::max()) {
        err = "operation DRAM byte budget is zero or overflows";
        return false;
    }

    DramPacer probe = pacer;
    const uint64_t probe_delay = probe.consume_bytes(bytes, now_ns);
    const uint64_t max_delay_ns = uint64_t(limits.max_pacing_delay_ms) * 1000000ull;
    if (probe_delay > max_delay_ns) {
        err = "per-operation pacing delay " + std::to_string(probe_delay / 1000000ull) +
              " ms exceeds budget " + std::to_string(limits.max_pacing_delay_ms) + " ms";
        return false;
    }

    uint32_t timeout_ms = limits.max_timeout_ms;
    if (policy.gpu_active && policy.dram_cap_gbs_when_gpu_active > 0.0) {
        const double base_ms =
            double(bytes) / (policy.dram_cap_gbs_when_gpu_active * 1.0e6); // GB/s -> B/ms
        const double raw_ms =
            base_ms * limits.timeout_margin + double(limits.fixed_slack_ms);
        if (!std::isfinite(raw_ms) || raw_ms > double(limits.max_timeout_ms)) {
            err = "per-operation timeout budget exceeds configured max_timeout_ms";
            return false;
        }
        uint32_t computed = uint32_t(std::ceil(raw_ms));
        if (computed < limits.min_timeout_ms) computed = limits.min_timeout_ms;
        timeout_ms = computed;
    }

    const uint64_t delay_ns = pacer.consume_bytes(bytes, now_ns);
    if (delay_ns != probe_delay) {
        err = "DRAM pacer accounting diverged during budget planning";
        return false;
    }

    out.dram_bytes = bytes;
    out.pacing_delay_ns = delay_ns;
    out.timeout_ms = timeout_ms;
    out.drain_timeout_ms = limits.drain_timeout_ms;
    out.power_mode = limits.power_mode;
    out.active_cols = limits.active_cols;
    return true;
}

// ---------------------------------------------------------------------------
// Clock, host API seam, and paced runner
// ---------------------------------------------------------------------------

ExecutionClock default_execution_clock() {
    ExecutionClock clock;
    clock.now_ns = default_now_ns;
    clock.sleep_ns = default_sleep_ns;
    clock.user = nullptr;
    return clock;
}

bool validate_execution_clock(const ExecutionClock &clock, std::string &err) {
    if ((clock.now_ns == nullptr) != (clock.sleep_ns == nullptr)) {
        err = "execution clock requires both now_ns and sleep_ns callbacks";
        return false;
    }
    return true;
}

hm_audio_status_t execute_paced_kernel(XrtHostApi &api, const std::vector<BoSize> &bos,
                                       uint64_t unit, const KernelAbi &abi,
                                       const KernelInvocation &invocation,
                                       const OperationBudget &budget, const ExecutionClock &clock,
                                       bool &faulted, std::string &err) {
    if (faulted) {
        err = "XRT executor is faulted after a prior kernel timeout/error; re-initialize required";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (!validate_execution_clock(clock, err)) return HM_AUDIO_ERR_INVALID;
    if (budget.timeout_ms == 0 || budget.drain_timeout_ms == 0 ||
        budget.drain_timeout_ms > kMaxDrainTimeoutMs ||
        budget.timeout_ms > kMaxOperationTimeoutMs) {
        err = "invalid per-operation timeout/drain budget";
        return HM_AUDIO_ERR_INVALID;
    }
    if (budget.power_mode > uint32_t(POWER_MODE_TURBO) ||
        (budget.active_cols != 1u && budget.active_cols != 2u && budget.active_cols != 4u &&
         budget.active_cols != 8u)) {
        err = "invalid per-operation DPM power/column budget";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!validate_kernel_invocation(abi, invocation, bos, err)) return HM_AUDIO_ERR_INVALID;
    if (unit == 0) {
        err = "invalid zero kernel unit handle";
        return HM_AUDIO_ERR_INVALID;
    }

    if (budget.pacing_delay_ns > 0) {
        if (!clock.sleep_ns || !clock.sleep_ns(budget.pacing_delay_ns, clock.user)) {
            err = "DPM0 pacing wait failed before kernel launch";
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    for (const auto &t : invocation.dma.transfers) {
        if (t.direction != DmaDirection::ToDevice) continue;
        const hm_audio_status_t st = api.sync_bo(t.bo_handle, t.direction, t.offset, t.size, err);
        if (st != HM_AUDIO_OK) {
            const std::string detail = err;
            err = "pre-launch BO sync failed";
            if (!detail.empty()) err += ": " + detail;
            return st;
        }
    }

    uint64_t run = 0;
    const hm_audio_status_t launch_st =
        api.launch(unit, abi, invocation, run, err);
    if (launch_st != HM_AUDIO_OK) {
        if (err.empty()) err = "XRT kernel launch failed";
        return launch_st;
    }
    if (run == 0) {
        err = "XRT host API returned zero run handle";
        return HM_AUDIO_ERR_BACKEND;
    }

    std::string wait_err;
    const HostWaitResult wait_res = api.wait_run(run, budget.timeout_ms, wait_err);
    if (wait_res == HostWaitResult::Timeout) {
        faulted = true;
        err = "XRT kernel timed out after " + std::to_string(budget.timeout_ms) + " ms";
        std::string abort_err;
        const hm_audio_status_t abort_st = api.abort_run(run, abort_err);
        if (abort_st != HM_AUDIO_OK) {
            err += "; abort failed: " + (abort_err.empty() ? std::string("unknown") : abort_err);
        }
        std::string drain_err;
        const HostWaitResult drain_res =
            api.drain_run(run, budget.drain_timeout_ms, drain_err);
        if (drain_res != HostWaitResult::Completed) {
            err += "; drain " + std::string(drain_res == HostWaitResult::Timeout ? "timed out"
                                                                                : "failed");
            if (!drain_err.empty()) err += ": " + drain_err;
            // Keep the run handle alive for fail-closed shutdown/abort; never release a run
            // whose terminal state could not be confirmed.
            return HM_AUDIO_ERR_BACKEND;
        }
        api.release_run(run);
        return HM_AUDIO_ERR_BACKEND;
    }
    if (wait_res == HostWaitResult::Error) {
        faulted = true;
        err = "XRT kernel failed: " + (wait_err.empty() ? std::string("unknown error") : wait_err);
        std::string drain_err;
        const HostWaitResult drain_res =
            api.drain_run(run, budget.drain_timeout_ms, drain_err);
        if (drain_res != HostWaitResult::Completed) {
            err += "; drain " + std::string(drain_res == HostWaitResult::Timeout ? "timed out"
                                                                                : "failed");
            if (!drain_err.empty()) err += ": " + drain_err;
            return HM_AUDIO_ERR_BACKEND;
        }
        api.release_run(run);
        return HM_AUDIO_ERR_BACKEND;
    }

    for (const auto &t : invocation.dma.transfers) {
        if (t.direction != DmaDirection::FromDevice) continue;
        const hm_audio_status_t st = api.sync_bo(t.bo_handle, t.direction, t.offset, t.size, err);
        if (st != HM_AUDIO_OK) {
            faulted = true;
            const std::string detail = err;
            err = "post-completion BO sync failed";
            if (!detail.empty()) err += ": " + detail;
            api.release_run(run);
            return st;
        }
    }
    api.release_run(run);
    err.clear();
    return HM_AUDIO_OK;
}

} // namespace hm::audio::xdna2
