#include "weights.hpp"
#include "graph_checkpoint.hpp"
#include "integration.hpp"
#include "graph_runtime.hpp"
#include "halomesh_json.hpp"
#include "halomesh_safetensors.hpp"

#include <algorithm>
#include <cerrno>
#include <sys/stat.h>
#include <fcntl.h>
#include <initializer_list>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace hm::audio::xdna2 {

namespace {

bool read_file_ro(const std::string &path, std::string &out, std::string &err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open read-only: " + path;
        return false;
    }
    out.clear();
    char buf[16384];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r == 0) break;
        if (r < 0) {
            ::close(fd);
            err = "read failed: " + path;
            return false;
        }
        out.append(buf, size_t(r));
        if (out.size() > 8ull * 1024 * 1024) {
            ::close(fd);
            err = "config file exceeds 8 MiB limit: " + path;
            return false;
        }
    }
    ::close(fd);
    return true;
}

bool require_tensor(const hm::st::Header &h, const std::string &name, std::string_view dtype,
                    std::initializer_list<uint64_t> shape, std::string &err) {
    const auto it = h.tensors.find(name);
    if (it == h.tensors.end()) {
        err = "missing required tensor: " + name;
        return false;
    }
    if (it->second.dtype != dtype) {
        err = "unexpected dtype for " + name + " (got " + it->second.dtype + ", expected " +
              std::string(dtype) + ")";
        return false;
    }
    if (it->second.shape.size() != shape.size()) {
        err = "unexpected rank for " + name;
        return false;
    }
    size_t idx = 0;
    for (uint64_t dim : shape) {
        if (it->second.shape[idx] != dim) {
            err = "unexpected shape dim " + std::to_string(idx) + " for " + name;
            return false;
        }
        ++idx;
    }
    return true;
}

bool validate_config_json(const std::string &model_dir, std::string &err) {
    std::string raw;
    if (!read_file_ro(model_dir + "/config.json", raw, err)) return false;
    try {
        const hm::json::Value root = hm::json::parse(raw);
        if (root.at("model_type").string() != "cohere_asr_v2" ||
            root.at("dtype").string() != "bfloat16") {
            err = "config.json is not a native bfloat16 cohere_asr_v2 checkpoint";
            return false;
        }
        const hm::json::Value &tie = root.at("tie_word_embeddings");
        if (tie.kind != hm::json::Value::Kind::Bool || !tie.boolean) {
            err = "config.json tie_word_embeddings must be true";
            return false;
        }
        const hm::json::Value &enc = root.at("encoder_config");
        if (enc.at("hidden_size").integer() != 768 ||
            enc.at("num_hidden_layers").integer() != 24 ||
            enc.at("num_attention_heads").integer() != 8 ||
            enc.at("intermediate_size").integer() != 2304 ||
            enc.at("conv_kernel_size").integer() != 9 ||
            enc.at("subsampling_factor").integer() != 8 ||
            enc.at("num_mel_bins").integer() != 128) {
            err = "encoder_config does not match Cohere Transcribe 2.0 Nano";
            return false;
        }
        const hm::json::Value &dec = root.at("decoder_config");
        if (dec.at("vocab_size").integer() != 16384 ||
            dec.at("hidden_size").integer() != 1024 ||
            dec.at("num_hidden_layers").integer() != 4 ||
            dec.at("num_attention_heads").integer() != 8 ||
            dec.at("num_key_value_heads").integer() != 4 ||
            dec.at("head_dim").integer() != 128 ||
            dec.at("intermediate_size").integer() != 3072 ||
            dec.at("eos_token_id").integer() != 3) {
            err = "decoder_config does not match Cohere Transcribe 2.0 Nano";
            return false;
        }
        const hm::json::Value &aln = root.at("alignment_head_config");
        if (aln.at("word_timestamp_layer").integer() != 8 ||
            aln.at("vocab_size").integer() != 14965 ||
            aln.at("word_boundary_layer").integer() != 18 ||
            aln.at("hidden_size").integer() != 256 ||
            aln.at("kernel_size").integer() != 5) {
            err = "alignment_head_config does not match Cohere Transcribe 2.0 Nano";
            return false;
        }
    } catch (const std::exception &e) {
        err = std::string("config.json validation failed: ") + e.what();
        return false;
    }
    return true;
}

uint64_t align_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1ull) & ~(alignment - 1ull);
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool starts_with(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

} // namespace

bool validate_graph_config(const std::string &dir, std::string &err) {
    std::string raw;
    if (!read_file_ro(dir + "/config.json", raw, err)) return false;
    try {
        using json::Value;
        const auto root = json::parse(raw);
        const auto &enc = root.at("encoder_config"), &dec = root.at("decoder_config");
        auto flag = [](const Value &v, bool want) {
            return v.kind == Value::Kind::Bool && v.boolean == want;
        };
        auto compatible = [&](const Value &v, bool mlp_bias) {
            const auto &rope = v.at("rope_parameters");
            const auto *factor = rope.find("partial_rotary_factor");
            return v.at("hidden_act").string() == "silu" &&
                   v.at("rms_norm_eps").number() == 2.44140625e-10 &&
                   flag(v.at("mlp_bias"), mlp_bias) && flag(v.at("attention_bias"), false) &&
                   rope.at("rope_type").string() == "default" &&
                   rope.at("rope_theta").number() == rowops::kRopeTheta &&
                   (!factor || factor->number() == 1);
        };
        const auto *act = enc.find("subsampler_hidden_act");
        const auto *channels = enc.find("subsampling_conv_channels");
        if (root.at("model_type").string() == "cohere_asr_v2" && compatible(enc, true) &&
            compatible(dec, false) && flag(enc.at("qk_norm"), true) &&
            flag(enc.at("attention_output_bias"), true) && flag(enc.at("convolution_bias"), true) &&
            enc.at("feed_forward_residual_scale").number() == 0.5 &&
            enc.at("subsampling_conv_kernel_size").integer() == 3 &&
            enc.at("subsampling_conv_stride").integer() == 2 &&
            (!channels || channels->integer() == 256) && (!act || act->string() == "silu") &&
            dec.at("encoder_hidden_size").integer() == 768 &&
            dec.at("max_position_embeddings").integer() == rowops::kDecoderPositions)
            return true;
        err = "unsupported native graph configuration";
    } catch (const std::exception &e) {
        err = std::string("invalid graph configuration: ") + e.what();
    }
    return false;
}

bool validate_checkpoint_at(const std::string &model_dir, const std::string &path,
                                   WeightAuditSummary &summary, hm::st::Header *out_header,
                                   std::string &err) {
    summary = WeightAuditSummary{};
    if (model_dir.empty()) {
        err = "model_dir is empty";
        return false;
    }
    if (!validate_config_json(model_dir, err)) return false;

    hm::st::Header h;
    if (!hm::st::read_header(path, h, err)) return false;

    const uint64_t payload_bytes = h.file_size - h.data_base;
    if (h.data_end != payload_bytes) {
        err = "safetensors payload extent does not match file size";
        return false;
    }

    // Verify exact tensor count, dtypes, alignment, and non-overlapping contiguous extents.
    struct Span {
        uint64_t begin;
        uint64_t end;
        std::string name;
    };
    std::vector<Span> spans;
    spans.reserve(h.tensors.size());

    size_t bf16 = 0;
    size_t i64 = 0;
    for (const auto &[name, t] : h.tensors) {
        if (t.dtype == "BF16") {
            if ((t.begin & 1ull) != 0 || (t.end & 1ull) != 0) {
                err = "unaligned BF16 tensor offset for " + name;
                return false;
            }
            ++bf16;
        } else if (t.dtype == "I64") {
            if (!ends_with(name, ".num_batches_tracked") || !t.shape.empty()) {
                err = "unexpected non-BF16 tensor " + name;
                return false;
            }
            if ((t.begin & 7ull) != 0 || (t.end & 7ull) != 0) {
                err = "unaligned I64 tensor offset for " + name;
                return false;
            }
            ++i64;
        } else {
            err = "non-BF16 weight tensor " + name + " (" + t.dtype + "); refusing re-quantized "
                  "weights";
            return false;
        }
        spans.push_back(Span{t.begin, t.end, name});
    }

    if (h.tensors.size() != kExpectedTotalTensors || bf16 != kExpectedBf16Tensors ||
        i64 != kExpectedI64Counters) {
        err = "unexpected tensor counts: got total=" + std::to_string(h.tensors.size()) +
              " bf16=" + std::to_string(bf16) + " i64=" + std::to_string(i64) +
              " (expected 939/915/24)";
        return false;
    }

    std::sort(spans.begin(), spans.end(),
              [](const Span &a, const Span &b) { return a.begin < b.begin; });
    uint64_t expected_begin = 0;
    for (const auto &span : spans) {
        if (span.begin != expected_begin || span.end > payload_bytes) {
            err = "non-contiguous safetensors offsets at " + span.name;
            return false;
        }
        expected_begin = span.end;
    }
    if (expected_begin != payload_bytes) {
        err = "safetensors payload has trailing unaccounted bytes";
        return false;
    }

    // Validate all 939 tensor names and exact shapes.
    if (!require_tensor(h, "preprocessor.featurizer.fb", "BF16", {1, 128, 257}, err) ||
        !require_tensor(h, "preprocessor.featurizer.window", "BF16", {400}, err) ||
        !require_tensor(h, "encoder.final_norm.weight", "BF16", {768}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.0.weight", "BF16", {256, 1, 3, 3}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.0.bias", "BF16", {256}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.2.weight", "BF16", {256, 1, 3, 3}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.2.bias", "BF16", {256}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.3.weight", "BF16", {256, 256, 1, 1}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.3.bias", "BF16", {256}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.5.weight", "BF16", {256, 1, 3, 3}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.5.bias", "BF16", {256}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.6.weight", "BF16", {256, 256, 1, 1}, err) ||
        !require_tensor(h, "encoder.pre_encode.conv.6.bias", "BF16", {256}, err) ||
        !require_tensor(h, "encoder.pre_encode.out.weight", "BF16", {768, 4096}, err) ||
        !require_tensor(h, "encoder.pre_encode.out.bias", "BF16", {768}, err)) {
        return false;
    }

    for (int i = 0; i < 24; ++i) {
        const std::string p = "encoder.layers." + std::to_string(i) + ".";
        if (!require_tensor(h, p + "conv.batch_norm.bias", "BF16", {768}, err) ||
            !require_tensor(h, p + "conv.batch_norm.num_batches_tracked", "I64", {}, err) ||
            !require_tensor(h, p + "conv.batch_norm.running_mean", "BF16", {768}, err) ||
            !require_tensor(h, p + "conv.batch_norm.running_var", "BF16", {768}, err) ||
            !require_tensor(h, p + "conv.batch_norm.weight", "BF16", {768}, err) ||
            !require_tensor(h, p + "conv.depthwise_conv.bias", "BF16", {768}, err) ||
            !require_tensor(h, p + "conv.depthwise_conv.weight", "BF16", {768, 1, 9}, err) ||
            !require_tensor(h, p + "conv.pointwise_conv1.bias", "BF16", {1536}, err) ||
            !require_tensor(h, p + "conv.pointwise_conv1.weight", "BF16", {1536, 768, 1}, err) ||
            !require_tensor(h, p + "conv.pointwise_conv2.bias", "BF16", {768}, err) ||
            !require_tensor(h, p + "conv.pointwise_conv2.weight", "BF16", {768, 768, 1}, err) ||
            !require_tensor(h, p + "feed_forward1.down_proj.bias", "BF16", {768}, err) ||
            !require_tensor(h, p + "feed_forward1.down_proj.weight", "BF16", {768, 2304}, err) ||
            !require_tensor(h, p + "feed_forward1.gate_proj.bias", "BF16", {2304}, err) ||
            !require_tensor(h, p + "feed_forward1.gate_proj.weight", "BF16", {2304, 768}, err) ||
            !require_tensor(h, p + "feed_forward1.up_proj.bias", "BF16", {2304}, err) ||
            !require_tensor(h, p + "feed_forward1.up_proj.weight", "BF16", {2304, 768}, err) ||
            !require_tensor(h, p + "feed_forward2.down_proj.bias", "BF16", {768}, err) ||
            !require_tensor(h, p + "feed_forward2.down_proj.weight", "BF16", {768, 2304}, err) ||
            !require_tensor(h, p + "feed_forward2.gate_proj.bias", "BF16", {2304}, err) ||
            !require_tensor(h, p + "feed_forward2.gate_proj.weight", "BF16", {2304, 768}, err) ||
            !require_tensor(h, p + "feed_forward2.up_proj.bias", "BF16", {2304}, err) ||
            !require_tensor(h, p + "feed_forward2.up_proj.weight", "BF16", {2304, 768}, err) ||
            !require_tensor(h, p + "norm_conv.weight", "BF16", {768}, err) ||
            !require_tensor(h, p + "norm_feed_forward1.weight", "BF16", {768}, err) ||
            !require_tensor(h, p + "norm_feed_forward2.weight", "BF16", {768}, err) ||
            !require_tensor(h, p + "norm_self_att.weight", "BF16", {768}, err) ||
            !require_tensor(h, p + "self_attn.k_norm.weight", "BF16", {96}, err) ||
            !require_tensor(h, p + "self_attn.linear_k.weight", "BF16", {768, 768}, err) ||
            !require_tensor(h, p + "self_attn.linear_out.bias", "BF16", {768}, err) ||
            !require_tensor(h, p + "self_attn.linear_out.weight", "BF16", {768, 768}, err) ||
            !require_tensor(h, p + "self_attn.linear_q.weight", "BF16", {768, 768}, err) ||
            !require_tensor(h, p + "self_attn.linear_v.weight", "BF16", {768, 768}, err) ||
            !require_tensor(h, p + "self_attn.q_norm.weight", "BF16", {96}, err)) {
            return false;
        }
    }

    if (!require_tensor(h, "transf_decoder._decoder.embedding.token_embedding.weight", "BF16",
                        {16384, 1024}, err) ||
        !require_tensor(h, "transf_decoder._decoder.encoder_bridge.weight", "BF16", {1024, 768},
                        err) ||
        !require_tensor(h, "transf_decoder._decoder.final_norm.weight", "BF16", {1024}, err)) {
        return false;
    }

    for (int i = 0; i < 4; ++i) {
        const std::string p = "transf_decoder._decoder.layers." + std::to_string(i) + ".";
        if (!require_tensor(h, p + "cross_attention.k_norm.weight", "BF16", {128}, err) ||
            !require_tensor(h, p + "cross_attention.k_proj.weight", "BF16", {1024, 1024}, err) ||
            !require_tensor(h, p + "cross_attention.o_proj.weight", "BF16", {1024, 1024}, err) ||
            !require_tensor(h, p + "cross_attention.q_norm.weight", "BF16", {128}, err) ||
            !require_tensor(h, p + "cross_attention.q_proj.weight", "BF16", {1024, 1024}, err) ||
            !require_tensor(h, p + "cross_attention.v_proj.weight", "BF16", {1024, 1024}, err) ||
            !require_tensor(h, p + "cross_norm.weight", "BF16", {1024}, err) ||
            !require_tensor(h, p + "ffn.down_proj.weight", "BF16", {1024, 3072}, err) ||
            !require_tensor(h, p + "ffn.gate_proj.weight", "BF16", {3072, 1024}, err) ||
            !require_tensor(h, p + "ffn.up_proj.weight", "BF16", {3072, 1024}, err) ||
            !require_tensor(h, p + "ffn_norm.weight", "BF16", {1024}, err) ||
            !require_tensor(h, p + "self_attention.k_norm.weight", "BF16", {128}, err) ||
            !require_tensor(h, p + "self_attention.k_proj.weight", "BF16", {512, 1024}, err) ||
            !require_tensor(h, p + "self_attention.o_proj.weight", "BF16", {1024, 1024}, err) ||
            !require_tensor(h, p + "self_attention.q_norm.weight", "BF16", {128}, err) ||
            !require_tensor(h, p + "self_attention.q_proj.weight", "BF16", {1024, 1024}, err) ||
            !require_tensor(h, p + "self_attention.v_proj.weight", "BF16", {512, 1024}, err) ||
            !require_tensor(h, p + "self_norm.weight", "BF16", {1024}, err)) {
            return false;
        }
    }

    if (!require_tensor(h, "aux_ctc.heads.8.net.1.weight", "BF16", {14965, 768, 1}, err) ||
        !require_tensor(h, "aux_ctc.heads.8.net.1.bias", "BF16", {14965}, err) ||
        !require_tensor(h, "aux_ctc.boundary_head.enc_proj.weight", "BF16", {256, 768}, err) ||
        !require_tensor(h, "aux_ctc.boundary_head.enc_proj.bias", "BF16", {256}, err) ||
        !require_tensor(h, "aux_ctc.boundary_head.mel_proj.weight", "BF16", {256, 128, 5}, err) ||
        !require_tensor(h, "aux_ctc.boundary_head.mel_proj.bias", "BF16", {256}, err) ||
        !require_tensor(h, "aux_ctc.boundary_head.out.weight", "BF16", {2, 256, 1}, err) ||
        !require_tensor(h, "aux_ctc.boundary_head.out.bias", "BF16", {2}, err) ||
        !require_tensor(h, "aux_ctc.boundary_head.sub", "BF16", {8, 256}, err)) {
        return false;
    }

    for (int j = 0; j < 4; ++j) {
        const std::string p = "aux_ctc.boundary_head.blocks." + std::to_string(j) + ".";
        if (!require_tensor(h, p + "conv.bias", "BF16", {256}, err) ||
            !require_tensor(h, p + "conv.weight", "BF16", {256, 256, 5}, err) ||
            !require_tensor(h, p + "norm.bias", "BF16", {256}, err) ||
            !require_tensor(h, p + "norm.weight", "BF16", {256}, err) ||
            !require_tensor(h, p + "pw.bias", "BF16", {256}, err) ||
            !require_tensor(h, p + "pw.weight", "BF16", {256, 256, 1}, err)) {
            return false;
        }
    }

    // Reconcile exact component byte totals.
    for (const auto &[name, t] : h.tensors) {
        if (t.dtype != "BF16") continue;
        const uint64_t bytes = t.end - t.begin;
        if (starts_with(name, "encoder.")) {
            summary.encoder_bf16_bytes += bytes;
        } else if (starts_with(name, "preprocessor.")) {
            summary.preprocessor_bytes += bytes;
        } else if (starts_with(name, "aux_ctc.heads.")) {
            summary.aux_ctc_head_bytes += bytes;
        } else if (starts_with(name, "aux_ctc.boundary_head.")) {
            summary.aux_boundary_head_bytes += bytes;
        } else if (starts_with(name, "transf_decoder._decoder.")) {
            if (ends_with(name, "encoder_bridge.weight")) {
                summary.dec_once_bridge_bytes += bytes;
            } else if (name.find(".cross_attention.k_proj.") != std::string::npos ||
                       name.find(".cross_attention.v_proj.") != std::string::npos) {
                summary.dec_once_cross_kv_bytes += bytes;
            } else if (name.find("_norm") != std::string::npos) {
                summary.dec_step_norm_bytes += bytes;
            } else {
                summary.dec_step_linear_and_lm_bytes += bytes;
            }
        }
    }

    summary.total_tensors = h.tensors.size();
    summary.bf16_tensors = bf16;
    summary.i64_counters = i64;
    summary.file_size = h.file_size;
    summary.data_base = h.data_base;
    summary.payload_bytes = payload_bytes;
    summary.dec_once_chunk_bytes = summary.dec_once_bridge_bytes + summary.dec_once_cross_kv_bytes;
    summary.dec_step_active_bytes =
        summary.dec_step_linear_and_lm_bytes + summary.dec_step_norm_bytes;
    summary.dec_total_bytes = summary.dec_step_active_bytes + summary.dec_once_chunk_bytes;

    if (summary.encoder_bf16_bytes != kEncoderAllBf16Bytes ||
        summary.dec_step_active_bytes != kDecStepActiveBytes ||
        summary.dec_once_chunk_bytes != kDecOnceChunkBytes ||
        summary.dec_total_bytes != kDecTotalBytes ||
        summary.aux_ctc_head_bytes != kAuxCtcHeadBytes) {
        err = "reconciled BF16 byte totals do not match Cohere Transcribe 2.0 Nano contract";
        return false;
    }

    if (out_header) *out_header = std::move(h);
    return true;
}

bool validate_full_checkpoint(const std::string &model_dir, WeightAuditSummary &summary,
                              hm::st::Header *out_header, std::string &err) {
    return validate_checkpoint_at(model_dir, model_dir + "/model.safetensors", summary,
                                  out_header, err);
}

bool plan_weight_bos(const WeightAuditSummary &summary, bool include_ctc_head,
                     uint64_t ram_budget_bytes, WeightBoLayout &out, std::string &err) {
    constexpr uint64_t kBoPageAlign = 65536ull; // 64 KiB alignment for AIE2p ShimDMA panels
    out = WeightBoLayout{};
    out.encoder_bo_bytes = align_up(summary.encoder_bf16_bytes, kBoPageAlign);
    out.dec_once_bo_bytes = align_up(summary.dec_once_chunk_bytes, kBoPageAlign);
    out.dec_step_bo_bytes = align_up(summary.dec_step_active_bytes, kBoPageAlign);
    out.aux_ctc_bo_bytes =
        include_ctc_head ? align_up(summary.aux_ctc_head_bytes, kBoPageAlign) : 0ull;
    // Ping-pong mel input (2 x 3501 x 128 x 2 B) + cross/self KV spill rings + scratch (256 MiB).
    out.activation_and_kv_ring_bytes = 256ull * 1024ull * 1024ull;
    out.total_pinned_bytes = out.encoder_bo_bytes + out.dec_once_bo_bytes + out.dec_step_bo_bytes +
                             out.aux_ctc_bo_bytes + out.activation_and_kv_ring_bytes;
    out.fits_ram_budget = (ram_budget_bytes == 0 || out.total_pinned_bytes <= ram_budget_bytes);
    if (!out.fits_ram_budget) {
        err = "pinned BF16 BO layout (" + std::to_string(out.total_pinned_bytes) +
              " B) exceeds configured RAM budget (" + std::to_string(ram_budget_bytes) + " B)";
        return false;
    }
    return true;
}

std::vector<const PlannedTensor *> resident_tensors(const CohereWeightPlan &plan) {
    std::vector<const PlannedTensor *> result;
    result.reserve(plan.planned_tensor_count);
    auto append = [&](const auto &list) {
        for (const auto &tensor : list) result.push_back(&tensor);
    };
    append(plan.pre_encode);
    for (const auto &layer : plan.encoder_layers) {
        append(layer.conv.tensors);
        append(layer.attention.tensors);
        append(layer.feed_forward1.tensors);
        append(layer.feed_forward2.tensors);
        append(layer.norms.tensors);
    }
    append(plan.encoder_final_norm);
    append(plan.decoder_bridge_once);
    for (const auto &layer : plan.decoder_layers) {
        append(layer.self_attention.tensors);
        append(layer.cross_attention.tensors);
        append(layer.cross_kv_once.tensors);
        append(layer.ffn.tensors);
        append(layer.norms.tensors);
    }
    append(plan.decoder_lm_head);
    append(plan.decoder_final_norm);
    append(plan.aux_ctc_head);
    return result;
}

hm_audio_status_t load_resident_weights(const std::string &model_dir, XrtAotExecutor &executor,
                                        ResidentBos &out, std::string &err, GemmBank *bank) {
    if (!executor.is_ready() || executor.weights_resident() || executor.faulted()) {
        err = "resident upload requires a newly initialized executor";
        return HM_AUDIO_ERR_BACKEND;
    }
    out = {};
    struct Upload {
        XrtAotExecutor &executor;
        GemmBank *bank;
        int fd;
        bool committed = false;
        ~Upload() {
            if (fd >= 0) ::close(fd);
            if (!committed) {
                if (bank) *bank = {};
                executor.shutdown();
            }
        }
    } upload{executor, bank, ::open((model_dir + "/model.safetensors").c_str(),
                              O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    struct stat before{};
    if (upload.fd < 0 || ::fstat(upload.fd, &before) || !S_ISREG(before.st_mode)) {
        err = "cannot open regular safetensors file read-only";
        return HM_AUDIO_ERR_WEIGHTS;
    }
    // The path-based parser must inspect the same inode used by pread, even across rename.
    hm::st::Header header;
    WeightAuditSummary audit;
    if (!validate_checkpoint_at(model_dir, "/proc/self/fd/" + std::to_string(upload.fd),
                                audit, &header, err))
        return HM_AUDIO_ERR_WEIGHTS;

    const auto &plan = executor.weight_plan();
    WeightBoLayout layout;
    if (!plan_weight_bos(audit, plan.includes_ctc_head, kDefaultPinnedRamBudgetBytes, layout, err) ||
        !validate_cohere_weight_plan(plan, err) || layout.total_pinned_bytes != plan.total_pinned_bytes) {
        if (err.empty()) err = "resident weight plan differs from checkpoint";
        return HM_AUDIO_ERR_WEIGHTS;
    }
    ResidentBos handles{};
    for (const auto &bo : plan.bos) {
        if (!bo.used_bytes) continue;
        // Use the weight memory group for storage only. A canonical BO is never a GEMM B panel.
        const auto slot = bo.id == WeightBoId::DecStep ? XrtKernelSlot::DecoderVerify
                                                       : XrtKernelSlot::Encoder1s;
        auto &id = handles[size_t(bo.id)];
        auto st = executor.allocate_bo(uint32_t(slot), kCohereGemmArgB, bo.bo_bytes, false, id, err);
        if (st != HM_AUDIO_OK) return st;
        if (std::count(handles.begin(), handles.end(), id) != 1) {
            err = "duplicate resident BO handle";
            return HM_AUDIO_ERR_BACKEND;
        }
    }

    // Bound host staging too. The executor accounts for the final device flush separately.
    DramPacer staging(executor.pacing_policy());
    const auto &clock = executor.config().clock;
    std::vector<uint16_t> tensor;
    uint64_t copied = 0;
    for (const auto *t : resident_tensors(plan)) {
        const auto it = header.tensors.find(t->name);
        if (it == header.tensors.end() || it->second.dtype != "BF16" ||
            !std::equal(it->second.shape.begin(), it->second.shape.end(),
                        t->shape.begin(), t->shape.begin() + t->rank) ||
            it->second.end - it->second.begin != t->bytes ||
            !validate_bo_range(audit.payload_bytes, it->second.begin, t->bytes, err) ||
            !validate_bo_range(plan.bos[size_t(t->bo)].used_bytes, t->bo_offset, t->bytes, err)) {
            err = "resident tensor disagrees with validated header: " + t->name;
            return HM_AUDIO_ERR_WEIGHTS;
        }
        const auto offset = header.data_base + it->second.begin;
        tensor.resize(t->bytes / sizeof(uint16_t));
        auto *raw = reinterpret_cast<uint8_t *>(tensor.data());
        for (uint64_t pos = 0; pos < t->bytes;) {
            const size_t want = std::min<uint64_t>(1024 * 1024, t->bytes - pos);
            const auto delay = staging.consume_bytes(2 * want, clock.now_ns(clock.user));
            if (delay && !clock.sleep_ns(delay, clock.user)) {
                err = "DPM0 host staging wait failed";
                return HM_AUDIO_ERR_BACKEND;
            }
            const auto n = ::pread(upload.fd, raw + pos, want, off_t(offset + pos));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                err = "short read in resident tensor: " + t->name;
                return HM_AUDIO_ERR_WEIGHTS;
            }
            auto st = executor.write_bo_range(handles[size_t(t->bo)], t->bo_offset + pos,
                                              raw + pos, size_t(n), err);
            if (st != HM_AUDIO_OK) return st;
            pos += uint64_t(n);
            copied += uint64_t(n);
        }
        if (bank) {
            const auto st = bank->bind(executor, *t, tensor, err);
            if (st != HM_AUDIO_OK) return st;
        }
    }
    struct stat after{};
    if (copied != plan.resident_weight_bytes || ::fstat(upload.fd, &after) ||
        after.st_size != before.st_size || after.st_ctim.tv_sec != before.st_ctim.tv_sec ||
        after.st_ctim.tv_nsec != before.st_ctim.tv_nsec) {
        err = "checkpoint changed or upload was incomplete";
        return HM_AUDIO_ERR_WEIGHTS;
    }
    const auto st = executor.commit_resident_weights(handles, err);
    if (st != HM_AUDIO_OK) return st;
    out = handles;
    upload.committed = true;
    return HM_AUDIO_OK;
}

} // namespace hm::audio::xdna2
