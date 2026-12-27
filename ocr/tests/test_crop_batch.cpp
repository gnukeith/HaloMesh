#include "crop_batch.hpp"
#include "kernels.hpp"
#include "speculative.hpp"
#include "test_common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace hm::ocr;

enum class SynthKind { Chain, Dense, Prod };

struct SynthShape {
    const char *dir_name;
    uint32_t hidden, intermediate, heads, kv_heads, head_dim, vocab;
    uint32_t mrope_t, mrope_h, mrope_w;
};

SynthShape synth_shape(SynthKind kind) {
    if (kind == SynthKind::Prod) {
        return {"hm_ocr_test_crop_batch_prod", 1024u, 3072u, 16u, 2u, 128u, 100u, 16u, 24u,
                24u};
    }
    return {kind == SynthKind::Chain ? "hm_ocr_test_crop_batch_chain"
                                     : "hm_ocr_test_crop_batch_dense",
            8u, 16u, 2u, 1u, 8u, 32u, 1u, 1u, 2u};
}

void write_synth_file(const fs::path &p, const std::string &s) {
    std::ofstream out(p, std::ios::binary);
    HM_CHECK(out.good());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
}

fs::path build_synth_model(SynthKind kind) {
    const SynthShape sh = synth_shape(kind);
    const fs::path dir = fs::temp_directory_path() / sh.dir_name;
    const uint64_t LQ = static_cast<uint64_t>(sh.heads) * sh.head_dim;
    const uint64_t LKV = static_cast<uint64_t>(sh.kv_heads) * sh.head_dim;
    fs::remove_all(dir);
    fs::create_directories(dir);
    std::ostringstream cfg_json;
    cfg_json << "{\n"
             << "  \"model_type\": \"paddleocr_vl\",\n"
             << "  \"torch_dtype\": \"bfloat16\",\n"
             << "  \"tie_word_embeddings\": false,\n"
             << "  \"use_bias\": false,\n"
             << "  \"use_cache\": false,\n"
             << "  \"hidden_act\": \"silu\",\n"
             << "  \"use_3d_rope\": true,\n"
             << "  \"rope_is_neox_style\": true,\n"
             << "  \"hidden_size\": " << sh.hidden << ",\n"
             << "  \"intermediate_size\": " << sh.intermediate << ",\n"
             << "  \"num_hidden_layers\": 1,\n"
             << "  \"num_attention_heads\": " << sh.heads << ",\n"
             << "  \"num_key_value_heads\": " << sh.kv_heads << ",\n"
             << "  \"head_dim\": " << sh.head_dim << ",\n"
             << "  \"vocab_size\": " << sh.vocab << ",\n"
             << "  \"max_position_embeddings\": 1024,\n"
             << "  \"rms_norm_eps\": 1e-05,\n"
             << "  \"rope_theta\": 500000,\n"
             << "  \"rope_scaling\": { \"mrope_section\": [" << sh.mrope_t << ", "
             << sh.mrope_h << ", " << sh.mrope_w << "], \"type\": \"default\" },\n"
             << "  \"pad_token_id\": 0,\n"
             << "  \"image_token_id\": 10,\n"
             << "  \"vision_start_token_id\": 11,\n"
             << "  \"vision_end_token_id\": 12,\n"
             << "  \"video_token_id\": 13,\n"
             << "  \"vision_config\": {\n"
             << "    \"torch_dtype\": \"bfloat16\",\n"
             << "    \"hidden_act\": \"gelu_pytorch_tanh\",\n"
             << "    \"hidden_size\": 8,\n"
             << "    \"intermediate_size\": 16,\n"
             << "    \"num_hidden_layers\": 1,\n"
             << "    \"num_attention_heads\": 2,\n"
             << "    \"num_channels\": 3,\n"
             << "    \"image_size\": 4,\n"
             << "    \"patch_size\": 2,\n"
             << "    \"spatial_merge_size\": 2,\n"
             << "    \"layer_norm_eps\": 1e-06\n"
             << "  }\n"
             << "}";
    write_synth_file(dir / "config.json", cfg_json.str());
    write_synth_file(dir / "preprocessor_config.json", R"({
        "min_pixels": 16,
        "max_pixels": 256,
        "patch_size": 2,
        "merge_size": 2,
        "temporal_patch_size": 1,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    })");
    write_synth_file(dir / "tokenizer.json", R"({
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": true},
            {"id": 2, "content": "</s>", "special": true},
            {"id": 9, "content": "<|begin_of_sentence|>", "special": true},
            {"id": 10, "content": "<|IMAGE_PLACEHOLDER|>", "special": true},
            {"id": 11, "content": "<|IMAGE_START|>", "special": true},
            {"id": 12, "content": "<|IMAGE_END|>", "special": true},
            {"id": 14, "content": "<|end_of_sentence|>", "special": true}
        ],
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0, "</s>": 2, "U": 3, "s": 4, "e": 5, "r": 6, ":": 7,
                "▁": 8, "O": 15, "C": 16, "R": 17, "\n": 18, "A": 19, "i": 20, "t": 21, "a": 22, "n": 23
            },
            "merges": []
        }
    })");

    struct SynthTensor {
        std::string name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> vals;
    };
    std::vector<SynthTensor> ts;
    auto make_tensor = [&](const std::string &name, std::vector<uint64_t> shape) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        ts.push_back({name, std::move(shape), std::vector<uint16_t>(static_cast<size_t>(n), 0u)});
        return static_cast<size_t>(ts.size() - 1);
    };
    auto add_const = [&](const std::string &name, std::vector<uint64_t> shape, float v) {
        const size_t idx = make_tensor(name, std::move(shape));
        const uint16_t b = hm::ocr::kernels::f32_to_bf16(v);
        std::fill(ts[idx].vals.begin(), ts[idx].vals.end(), b);
    };
    auto add_pattern = [&](const std::string &name, std::vector<uint64_t> shape, float base) {
        const size_t idx = make_tensor(name, std::move(shape));
        auto &vals = ts[idx].vals;
        for (size_t i = 0; i < vals.size(); ++i) {
            const float v = base + 0.001f * static_cast<float>(static_cast<int>(i % 7) - 3);
            vals[i] = hm::ocr::kernels::f32_to_bf16(v);
        }
    };
    auto zero_or_pattern = [&](const std::string &name, std::vector<uint64_t> shape,
                               float dense_base) {
        if (kind == SynthKind::Chain) {
            add_const(name, std::move(shape), 0.0f);
        } else {
            add_pattern(name, std::move(shape), dense_base);
        }
    };

    zero_or_pattern("visual.vision_model.embeddings.patch_embedding.weight", {8, 3, 2, 2}, 0.05f);
    add_const("visual.vision_model.embeddings.patch_embedding.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.embeddings.position_embedding.weight", {4, 8}, 0.01f);
    add_const("visual.vision_model.embeddings.packing_position_embedding.weight", {16, 8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm1.weight", {8}, 1.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm1.bias", {8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm2.weight", {8}, 1.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm2.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.encoder.layers.0.self_attn.q_proj.weight", {8, 8}, 0.05f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.q_proj.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.encoder.layers.0.self_attn.k_proj.weight", {8, 8}, 0.05f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.k_proj.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.encoder.layers.0.self_attn.v_proj.weight", {8, 8}, 0.05f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.v_proj.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.encoder.layers.0.self_attn.out_proj.weight", {8, 8}, 0.05f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.out_proj.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.encoder.layers.0.mlp.fc1.weight", {16, 8}, 0.05f);
    add_const("visual.vision_model.encoder.layers.0.mlp.fc1.bias", {16}, 0.0f);
    zero_or_pattern("visual.vision_model.encoder.layers.0.mlp.fc2.weight", {8, 16}, 0.05f);
    add_const("visual.vision_model.encoder.layers.0.mlp.fc2.bias", {8}, 0.0f);
    add_const("visual.vision_model.post_layernorm.weight", {8}, 1.0f);
    add_const("visual.vision_model.post_layernorm.bias", {8}, 0.0f);
    add_const("visual.vision_model.head.probe", {1, 1, 8}, 0.0f);
    add_const("visual.vision_model.head.layernorm.weight", {8}, 1.0f);
    add_const("visual.vision_model.head.layernorm.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.head.attention.in_proj_weight", {24, 8}, 0.01f);
    add_const("visual.vision_model.head.attention.in_proj_bias", {24}, 0.0f);
    zero_or_pattern("visual.vision_model.head.attention.out_proj.weight", {8, 8}, 0.01f);
    add_const("visual.vision_model.head.attention.out_proj.bias", {8}, 0.0f);
    zero_or_pattern("visual.vision_model.head.mlp.fc1.weight", {16, 8}, 0.01f);
    add_const("visual.vision_model.head.mlp.fc1.bias", {16}, 0.0f);
    zero_or_pattern("visual.vision_model.head.mlp.fc2.weight", {8, 16}, 0.01f);
    add_const("visual.vision_model.head.mlp.fc2.bias", {8}, 0.0f);
    add_const("mlp_AR.pre_norm.weight", {8}, 1.0f);
    add_const("mlp_AR.pre_norm.bias", {8}, 0.0f);
    zero_or_pattern("mlp_AR.linear_1.weight", {32, 32}, 0.02f);
    add_const("mlp_AR.linear_1.bias", {32}, 0.0f);
    zero_or_pattern("mlp_AR.linear_2.weight", {sh.hidden, 32}, 0.02f);
    add_const("mlp_AR.linear_2.bias", {sh.hidden}, 0.0f);

    const size_t embed_idx = make_tensor("model.embed_tokens.weight", {sh.vocab, sh.hidden});
    auto &embed = ts[embed_idx].vals;
    if (kind == SynthKind::Chain) {
        // Default rows map to dim5 -> token 21 self loop. Specific tokens implement
        // 15->16->17->EOS(2), 19->20->EOS(14), 22->23->EOS(14.
        for (size_t t = 0; t < sh.vocab; ++t) {
            embed[t * sh.hidden + 5] = hm::ocr::kernels::f32_to_bf16(1.0f);
        }
        const std::pair<uint32_t, uint32_t> overrides[] = {
            {15, 0}, {16, 1}, {17, 2}, {19, 3}, {20, 4}, {22, 6}, {23, 7}};
        for (const auto &ov : overrides) {
            for (uint32_t d = 0; d < sh.hidden; ++d) {
                embed[ov.first * static_cast<size_t>(sh.hidden) + d] = 0u;
            }
            embed[ov.first * static_cast<size_t>(sh.hidden) + ov.second] =
                hm::ocr::kernels::f32_to_bf16(1.0f);
        }
    } else {
        for (size_t i = 0; i < embed.size(); ++i) {
            const float v = 0.1f + 0.001f * static_cast<float>(static_cast<int>(i % 7) - 3);
            embed[i] = hm::ocr::kernels::f32_to_bf16(v);
        }
    }

    const size_t lm_idx = make_tensor("lm_head.weight", {sh.vocab, sh.hidden});
    auto &lm = ts[lm_idx].vals;
    if (kind == SynthKind::Chain) {
        auto set_lm = [&](uint32_t tok, uint32_t dim) {
            lm[tok * static_cast<size_t>(sh.hidden) + dim] =
                hm::ocr::kernels::f32_to_bf16(1.0f);
        };
        set_lm(16u, 0u); // 15 -> 16
        set_lm(17u, 1u); // 16 -> 17
        set_lm(2u, 2u);  // 17 -> EOS </s>
        set_lm(20u, 3u); // 19 -> 20
        set_lm(14u, 4u); // 20 -> EOS <|end_of_sentence|>
        set_lm(21u, 5u); // 21 -> 21 (and default prompt tokens -> 21)
        set_lm(23u, 6u); // 22 -> 23
        set_lm(14u, 7u); // 23 -> EOS <|end_of_sentence|>
    } else {
        for (size_t i = 0; i < lm.size(); ++i) {
            const float v = 0.01f + 0.001f * static_cast<float>(static_cast<int>(i % 7) - 3);
            lm[i] = hm::ocr::kernels::f32_to_bf16(v);
        }
        for (uint32_t d = 0; d < sh.hidden; ++d) {
            lm[15u * static_cast<size_t>(sh.hidden) + d] =
                hm::ocr::kernels::f32_to_bf16(0.5f);
        }
    }

    add_const("model.norm.weight", {sh.hidden}, 1.0f);
    add_const("model.layers.0.input_layernorm.weight", {sh.hidden}, 1.0f);
    add_const("model.layers.0.post_attention_layernorm.weight", {sh.hidden}, 1.0f);
    zero_or_pattern("model.layers.0.self_attn.q_proj.weight", {LQ, sh.hidden}, 0.05f);
    zero_or_pattern("model.layers.0.self_attn.k_proj.weight", {LKV, sh.hidden}, 0.05f);
    zero_or_pattern("model.layers.0.self_attn.v_proj.weight", {LKV, sh.hidden}, 0.05f);
    zero_or_pattern("model.layers.0.self_attn.o_proj.weight", {sh.hidden, LQ}, 0.05f);
    zero_or_pattern("model.layers.0.mlp.gate_proj.weight", {sh.intermediate, sh.hidden}, 0.05f);
    zero_or_pattern("model.layers.0.mlp.up_proj.weight", {sh.intermediate, sh.hidden}, 0.05f);
    zero_or_pattern("model.layers.0.mlp.down_proj.weight", {sh.hidden, sh.intermediate}, 0.05f);

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t off = 0;
    for (const auto &t : ts) {
        const uint64_t nb = static_cast<uint64_t>(t.vals.size()) * 2u;
        hdr << ",\"" << t.name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << (off + nb) << "]}";
        off += nb;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8) != 0) hstr.push_back(' ');
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    HM_CHECK(out.good());
    const uint64_t hlen = hstr.size();
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<const char *>(lb), 8);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto &t : ts) {
        out.write(reinterpret_cast<const char *>(t.vals.data()),
                  static_cast<std::streamsize>(t.vals.size() * 2u));
    }
    HM_CHECK(out.good());
    return dir;
}

std::unique_ptr<KvCache> make_prefilled_kv(const RecognitionModel &model,
                                           const PackedLlmWeights *packed,
                                           const std::vector<int32_t> &prompt, uint32_t max_seq,
                                           std::string &err) {
    const auto &c = model.config();
    auto kv = std::make_unique<KvCache>();
    HM_CHECK(kv->init(c.num_hidden_layers, max_seq, c.num_key_value_heads * c.head_dim));
    std::vector<float> emb;
    HM_CHECK(gather_input_embeddings(model, prompt.data(), static_cast<uint32_t>(prompt.size()),
                                     nullptr, 0, emb, err) == HM_OCR_OK);
    std::vector<int32_t> pos(prompt.size());
    for (size_t i = 0; i < prompt.size(); ++i) pos[i] = static_cast<int32_t>(i);
    LlmWorkspace ws;
    std::vector<float> logits;
    HM_CHECK(run_llm_forward(model, packed, *kv, ws, emb.data(),
                             static_cast<uint32_t>(prompt.size()), pos.data(), pos.data(),
                             pos.data(), 1, 1, nullptr, logits, err) == HM_OCR_OK);
    return kv;
}

std::unique_ptr<KvCache> make_empty_kv(const RecognitionModel &model, uint32_t max_seq) {
    const auto &c = model.config();
    auto kv = std::make_unique<KvCache>();
    HM_CHECK(kv->init(c.num_hidden_layers, max_seq, c.num_key_value_heads * c.head_dim));
    return kv;
}

bool kv_slot_is_zero(const KvCache &kv, uint32_t pos, uint32_t kv_dim) {
    if (pos >= kv.max_seq_len()) return false;
    for (uint32_t l = 0; l < kv.num_layers(); ++l) {
        const uint16_t *kp = kv.k_ptr(l, pos);
        const uint16_t *vp = kv.v_ptr(l, pos);
        for (uint32_t d = 0; d < kv_dim; ++d) {
            if (kp[d] != 0u || vp[d] != 0u) return false;
        }
    }
    return true;
}

bool kv_equal(const KvCache &a, const KvCache &b) {
    if (a.num_layers() != b.num_layers() || a.kv_dim() != b.kv_dim() ||
        a.seq_len() != b.seq_len()) {
        return false;
    }
    const size_t bytes = static_cast<size_t>(a.kv_dim()) * sizeof(uint16_t);
    for (uint32_t l = 0; l < a.num_layers(); ++l) {
        for (uint32_t p = 0; p < a.seq_len(); ++p) {
            if (std::memcmp(a.k_ptr(l, p), b.k_ptr(l, p), bytes) != 0) return false;
            if (std::memcmp(a.v_ptr(l, p), b.v_ptr(l, p), bytes) != 0) return false;
        }
    }
    return true;
}

uint64_t expected_weight_bytes(const RecognitionModel &model, const PackedLlmWeights *packed) {
    const auto &c = model.config();
    const uint64_t H = c.hidden_size;
    const uint64_t I = c.intermediate_size;
    const uint64_t Q = static_cast<uint64_t>(c.num_attention_heads) * c.head_dim;
    const uint64_t KV = static_cast<uint64_t>(c.num_key_value_heads) * c.head_dim;
    const uint64_t V = c.vocab_size;
    if (packed && packed->enabled) {
        uint64_t total = 0;
        for (const auto &pl : packed->layers) {
            total += pl.q_w.size() + pl.k_w.size() + pl.v_w.size() + pl.o_w.size() +
                     pl.gate_w.size() + pl.up_w.size() + pl.down_w.size();
        }
        total += packed->lm_head_w.size();
        return total * sizeof(uint16_t);
    }
    const uint64_t per_layer = Q * H + KV * H + KV * H + H * Q + I * H + I * H + H * I;
    return (static_cast<uint64_t>(c.num_hidden_layers) * per_layer + V * H) *
           sizeof(uint16_t);
}

void test_batch_forward_parity_and_bytes() {
    const fs::path dir = build_synth_model(SynthKind::Dense);
    RecognitionModel model;
    std::string err;
    HM_CHECK(model.load(dir.string(), false, err) == HM_OCR_OK);
    PackedLlmWeights packed;
    packed.build(model);
    const auto &c = model.config();
    const uint64_t H = c.hidden_size;
    const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;
    Tokenizer tok;
    HM_CHECK(tok.load((dir / "tokenizer.json").string(), err) == HM_OCR_OK);

    constexpr size_t kN = 14; // crosses the kPackM=12 strip boundary (M tail 2)
    const std::vector<std::vector<int32_t>> prompts = {
        {3}, {3, 4}, {3, 4, 5}, {4}, {4, 5}, {5}, {3, 5}};
    for (bool use_packed : {false, true}) {
        const PackedLlmWeights *packed_ptr = use_packed ? &packed : nullptr;
        std::vector<std::unique_ptr<KvCache>> kv_ref, kv_batch;
        std::vector<CropBatchForwardRow> frows(kN);
        std::vector<std::vector<float>> row_embed(kN);
        for (size_t r = 0; r < kN; ++r) {
            const auto &prompt = prompts[r % prompts.size()];
            kv_ref.push_back(make_prefilled_kv(model, packed_ptr, prompt, 32u, err));
            kv_batch.push_back(make_prefilled_kv(model, packed_ptr, prompt, 32u, err));
            const int32_t tok = static_cast<int32_t>(1u + (r % 7u));
            std::vector<float> emb;
            HM_CHECK(gather_input_embeddings(model, &tok, 1, nullptr, 0, emb, err) ==
                     HM_OCR_OK);
            row_embed[r] = std::move(emb);
            auto &fr = frows[r];
            fr.owner_id = 9u;
            fr.row_id = static_cast<uint32_t>(r + 1u);
            fr.kv = kv_batch[r].get();
            fr.input_embed = row_embed[r].data();
            const int32_t base = static_cast<int32_t>(kv_batch[r]->seq_len());
            fr.pos_t = base + 2;
            fr.pos_h = base + 5;
            fr.pos_w = base + 1;
        }
        std::vector<std::vector<float>> ref_logits(kN);
        for (size_t r = 0; r < kN; ++r) {
            LlmWorkspace ws;
            HM_CHECK(run_llm_forward(model, packed_ptr, *kv_ref[r], ws, row_embed[r].data(), 1,
                                     &frows[r].pos_t, &frows[r].pos_h, &frows[r].pos_w, 1, 1,
                                     nullptr, ref_logits[r], err) == HM_OCR_OK);
        }
        std::vector<float> batch_logits;
        CropBatchForwardStats stats{};
        HM_CHECK(run_llm_batch_forward(model, packed_ptr, frows.data(), kN, 1, nullptr,
                                       batch_logits, stats, err) == HM_OCR_OK);
        HM_CHECK(batch_logits.size() == kN * c.vocab_size);
        const uint64_t expected = expected_weight_bytes(model, packed_ptr);
        HM_CHECK(stats.projection_calls == static_cast<uint64_t>(c.num_hidden_layers) * 7u + 1u);
        // One shared pass per projection, not kN passes.
        HM_CHECK(stats.weight_source_bytes == expected);
        HM_CHECK(expected > 0u && kN > 1u);
        for (size_t r = 0; r < kN; ++r) {
            HM_CHECK(std::memcmp(batch_logits.data() + r * c.vocab_size, ref_logits[r].data(),
                                 static_cast<size_t>(c.vocab_size) * sizeof(float)) == 0);
            HM_CHECK(kv_equal(*kv_ref[r], *kv_batch[r]));
        }

        // Reversed row order must keep each row's logits bit-identical.
        std::vector<std::unique_ptr<KvCache>> kv_rev;
        std::vector<CropBatchForwardRow> rrows(kN);
        for (size_t r = 0; r < kN; ++r) {
            kv_rev.push_back(make_prefilled_kv(model, packed_ptr, prompts[r % prompts.size()], 32u,
                                               err));
        }
        for (size_t j = 0; j < kN; ++j) {
            const size_t r = kN - 1u - j;
            rrows[j] = frows[r];
            rrows[j].kv = kv_rev[r].get();
            rrows[j].row_id = static_cast<uint32_t>(100u + r);
        }
        std::vector<float> rev_logits;
        CropBatchForwardStats rev_stats{};
        HM_CHECK(run_llm_batch_forward(model, packed_ptr, rrows.data(), kN, 1, nullptr,
                                       rev_logits, rev_stats, err) == HM_OCR_OK);
        HM_CHECK(rev_stats.weight_source_bytes == expected);
        for (size_t r = 0; r < kN; ++r) {
            const size_t j = kN - 1u - r;
            HM_CHECK(std::memcmp(rev_logits.data() + j * c.vocab_size, ref_logits[r].data(),
                                 static_cast<size_t>(c.vocab_size) * sizeof(float)) == 0);
        }
        // Multi-threaded projection threads (4 and 16) must preserve the same per-row bits.
        for (int threads : {4, 16}) {
            std::vector<std::unique_ptr<KvCache>> kv_mt;
            std::vector<CropBatchForwardRow> mrows = frows;
            for (size_t r = 0; r < kN; ++r) {
                kv_mt.push_back(make_prefilled_kv(model, packed_ptr, prompts[r % prompts.size()],
                                                  32u, err));
                mrows[r].kv = kv_mt[r].get();
            }
            std::vector<float> mt_logits;
            CropBatchForwardStats mt_stats{};
            HM_CHECK(run_llm_batch_forward(model, packed_ptr, mrows.data(), kN, threads, nullptr,
                                           mt_logits, mt_stats, err) == HM_OCR_OK);
            HM_CHECK(mt_logits.size() == batch_logits.size());
            for (size_t r = 0; r < kN; ++r) {
                HM_CHECK(std::memcmp(mt_logits.data() + r * c.vocab_size, ref_logits[r].data(),
                                     static_cast<size_t>(c.vocab_size) * sizeof(float)) == 0);
            }
            HM_CHECK(mt_stats.weight_source_bytes == expected);
        }
        (void)H;
        (void)kv_dim;

        // Token-level decode parity on the nonzero-attention Dense model.
        const uint32_t dmax[3] = {5u, 4u, 3u};
        const int32_t dfirst[3] = {15, 21, 3};
        const int32_t drope[3] = {-1, 0, 2};
        const std::vector<std::vector<int32_t>> dpro = {{3}, {3, 4}, {4, 5}};
        std::vector<std::unique_ptr<KvCache>> dk_ref, dk_batch;
        std::vector<CropBatchDecodeRow> drow(3);
        for (size_t r = 0; r < 3; ++r) {
            dk_ref.push_back(make_prefilled_kv(model, packed_ptr, dpro[r], 32u, err));
            dk_batch.push_back(make_prefilled_kv(model, packed_ptr, dpro[r], 32u, err));
            drow[r] = {91u, static_cast<uint32_t>(r + 1u), dk_batch[r].get(), dfirst[r],
                       drope[r], dmax[r]};
        }
        std::vector<std::vector<int32_t>> dt_ref(3);
        std::vector<SpeculativeStats> ds_ref(3);
        for (size_t r = 0; r < 3; ++r) {
            LlmWorkspace ws;
            HM_CHECK(decode_greedy_exact(model, packed_ptr, tok, *dk_ref[r], ws, HM_OCR_TASK_OCR,
                                         dfirst[r], drope[r], dmax[r], false, 0, {}, 1, nullptr,
                                         dt_ref[r], ds_ref[r], err) == HM_OCR_OK);
        }
        std::vector<CropBatchDecodeResult> dout(3);
        CropBatchDecodeStats dstat{};
        HM_CHECK(batch_decode_greedy_exact(
                     model, packed_ptr, tok, drow.data(), 3, 1, nullptr,
                     std::chrono::steady_clock::time_point::max(), dout.data(), dstat, err) ==
                 HM_OCR_OK);
        HM_CHECK(dstat.weight_source_bytes_per_forward == expected);
        HM_CHECK(dstat.batched_weight_bytes_read == dstat.batch_forward_steps * expected);
        HM_CHECK(dstat.baseline_weight_bytes_read == dstat.row_forward_steps * expected);
        for (size_t r = 0; r < 3; ++r) {
            HM_CHECK(dout[r].tokens == dt_ref[r]);
            HM_CHECK(dout[r].hit_eos == ds_ref[r].hit_eos);
            HM_CHECK(dout[r].hit_max_tokens == ds_ref[r].hit_max_tokens);
            HM_CHECK(dout[r].forward_steps == ds_ref[r].verify_steps);
            HM_CHECK(kv_equal(*dk_ref[r], *dk_batch[r]));
        }
    }
    fs::remove_all(dir);
    std::printf("[PASS] test_batch_forward_parity_and_bytes\n");
}

struct DecodeDef {
    uint32_t row_id;
    int32_t first_token;
    uint32_t max_new_tokens;
    int32_t rope_delta;
};

void test_batch_decode_parity_distinct_eos() {
    const fs::path dir = build_synth_model(SynthKind::Chain);
    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    HM_CHECK(model.load(dir.string(), false, err) == HM_OCR_OK);
    HM_CHECK(tok.load((dir / "tokenizer.json").string(), err) == HM_OCR_OK);
    PackedLlmWeights packed;
    packed.build(model);
    const auto &c = model.config();

    // Distinct EOS tokens (</s> = 2 and <|end_of_sentence|> = 14,]) and distinct stop steps,
    // plus immediate-EOS, immediate-max, short-max, max_new=0, and 6 extra rows to cross the
    // packed M=12 strip boundary.
    std::vector<DecodeDef> defs = {
        {10u, 15, 8u, 0},  // 15 -> 16 -> 17 -> 2 (steps 3, hit_eos)
        {11u, 19, 8u, -1}, // 19 -> 20 -> 14 (steps 2, hit_eos)
        {12u, 22, 8u, 2},  // 22 -> 23 -> 14 (steps 2, hit_eos)
        {13u, 21, 4u, 0},  // 21 repeated 4x (steps 3, hit_max)
        {14u, 2, 8u, 0},   // immediate EOS [2] (steps 0)
        {15u, 21, 1u, 0},  // immediate max [21] (steps 0)
        {16u, 15, 2u, 3},  // 15 -> 16 (steps 1, hit_max)
        {17u, 15, 0u, 0},  // max_new=0 -> empty (steps 0)
        {18u, 21, 4u, 7},  // steps 3
        {19u, 21, 4u, -2}, // steps 3
        {20u, 21, 4u, 1},  // steps 3
        {21u, 21, 2u, 0},  // steps 1
        {22u, 21, 2u, 0},  // steps 1
        {23u, 21, 3u, 0},  // steps 2
    };
    const size_t n = defs.size();
    const std::vector<std::vector<int32_t>> prompts = {{3}, {3, 4}, {4}};

    for (bool use_packed : {false, true}) {
        const PackedLlmWeights *packed_ptr = use_packed ? &packed : nullptr;
        std::vector<std::unique_ptr<KvCache>> kv_ref, kv_batch;
        std::vector<CropBatchDecodeRow> drows(n);
        for (size_t r = 0; r < n; ++r) {
            const auto &prompt = prompts[r % prompts.size()];
            kv_ref.push_back(make_prefilled_kv(model, packed_ptr, prompt, 64u, err));
            kv_batch.push_back(make_prefilled_kv(model, packed_ptr, prompt, 64u, err));
            drows[r] = {77u, defs[r].row_id, kv_batch[r].get(), defs[r].first_token,
                        defs[r].rope_delta, defs[r].max_new_tokens};
        }
        std::vector<std::vector<int32_t>> ref_tokens(n);
        std::vector<SpeculativeStats> ref_stats(n);
        for (size_t r = 0; r < n; ++r) {
            LlmWorkspace ws;
            HM_CHECK(decode_greedy_exact(model, packed_ptr, tok, *kv_ref[r], ws, HM_OCR_TASK_OCR,
                                         defs[r].first_token, defs[r].rope_delta,
                                         defs[r].max_new_tokens, false, 0, {}, 1, nullptr,
                                         ref_tokens[r], ref_stats[r], err) == HM_OCR_OK);
        }
        std::vector<CropBatchDecodeResult> out(n);
        CropBatchDecodeStats stats{};
        HM_CHECK(batch_decode_greedy_exact(model, packed_ptr, tok, drows.data(), n, 1, nullptr,
                                           std::chrono::steady_clock::time_point::max(), out.data(),
                                           stats, err) == HM_OCR_OK);
        uint64_t sum_steps = 0u;
        uint32_t max_steps = 0u;
        for (size_t r = 0; r < n; ++r) {
            HM_CHECK(out[r].tokens == ref_tokens[r]);
            HM_CHECK(out[r].hit_eos == ref_stats[r].hit_eos);
            HM_CHECK(out[r].hit_max_tokens == ref_stats[r].hit_max_tokens);
            HM_CHECK(out[r].forward_steps == ref_stats[r].verify_steps);
            HM_CHECK(kv_equal(*kv_ref[r], *kv_batch[r]));
            sum_steps += out[r].forward_steps;
            max_steps = std::max(max_steps, out[r].forward_steps);
        }
        // Concrete distinct-EOS/stop-step expectations.
        HM_CHECK(out[0].tokens == (std::vector<int32_t>{15, 16, 17, 2}));
        HM_CHECK(out[1].tokens == (std::vector<int32_t>{19, 20, 14}));
        HM_CHECK(out[2].tokens == (std::vector<int32_t>{22, 23, 14}));
        HM_CHECK(out[3].tokens == (std::vector<int32_t>{21, 21, 21, 21}));
        HM_CHECK(out[4].tokens == (std::vector<int32_t>{2}));
        HM_CHECK(out[5].tokens == (std::vector<int32_t>{21}));
        HM_CHECK(out[6].tokens == (std::vector<int32_t>{15, 16}));
        HM_CHECK(out[7].tokens.empty());
        HM_CHECK(out[0].hit_eos && !out[0].hit_max_tokens);
        HM_CHECK(out[1].hit_eos && out[2].hit_eos);
        HM_CHECK(out[3].hit_max_tokens && !out[3].hit_eos);
        HM_CHECK(!out[7].hit_eos && !out[7].hit_max_tokens);
        HM_CHECK(out[0].forward_steps == 3u && out[1].forward_steps == 2u &&
                 out[4].forward_steps == 0u && out[5].forward_steps == 0u);

        const uint64_t per_forward = expected_weight_bytes(model, packed_ptr);
        HM_CHECK(stats.weight_source_bytes_per_forward == per_forward);
        HM_CHECK(stats.row_forward_steps == sum_steps);
        HM_CHECK(stats.batch_forward_steps == max_steps);
        HM_CHECK(stats.batched_weight_bytes_read == stats.batch_forward_steps * per_forward);
        HM_CHECK(stats.baseline_weight_bytes_read == sum_steps * per_forward);
        HM_CHECK(stats.batched_weight_bytes_read < stats.baseline_weight_bytes_read);
        HM_CHECK(max_steps > 0u && sum_steps > max_steps);

        // Reversed row order yields identical per-row results and byte counts.
        std::vector<std::unique_ptr<KvCache>> kv_rev;
        std::vector<CropBatchDecodeRow> rrows(n);
        for (size_t r = 0; r < n; ++r) {
            kv_rev.push_back(make_prefilled_kv(model, packed_ptr, prompts[r % prompts.size()], 64u,
                                               err));
        }
        for (size_t j = 0; j < n; ++j) {
            const size_t r = n - 1u - j;
            rrows[j] = {77u, defs[r].row_id, kv_rev[r].get(), defs[r].first_token,
                        defs[r].rope_delta, defs[r].max_new_tokens};
        }
        std::vector<CropBatchDecodeResult> rout(n);
        CropBatchDecodeStats rstats{};
        HM_CHECK(batch_decode_greedy_exact(model, packed_ptr, tok, rrows.data(), n, 1, nullptr,
                                           std::chrono::steady_clock::time_point::max(),
                                           rout.data(), rstats, err) == HM_OCR_OK);
        for (size_t j = 0; j < n; ++j) {
            const size_t r = n - 1u - j;
            HM_CHECK(rout[j].tokens == ref_tokens[r]);
            HM_CHECK(rout[j].hit_eos == ref_stats[r].hit_eos);
            HM_CHECK(rout[j].hit_max_tokens == ref_stats[r].hit_max_tokens);
            HM_CHECK(rout[j].forward_steps == ref_stats[r].verify_steps);
        }
        HM_CHECK(rstats.batch_forward_steps == stats.batch_forward_steps);
        HM_CHECK(rstats.row_forward_steps == stats.row_forward_steps);
        HM_CHECK(rstats.batched_weight_bytes_read == stats.batched_weight_bytes_read);
    }
    // KV-full row coexisting with an active row: the full row stops without a forward call.
    {
        auto kf_ref = make_prefilled_kv(model, nullptr, {3}, 1u, err);
        auto kf_batch = make_prefilled_kv(model, nullptr, {3}, 1u, err);
        auto kn_ref = make_prefilled_kv(model, nullptr, {3}, 64u, err);
        auto kn_batch = make_prefilled_kv(model, nullptr, {3}, 64u, err);
        LlmWorkspace ws;
        std::vector<int32_t> tf_ref, tn_ref;
        SpeculativeStats sf_ref{}, sn_ref{};
        HM_CHECK(decode_greedy_exact(model, nullptr, tok, *kf_ref, ws, HM_OCR_TASK_OCR, 15, 0, 5u,
                                     false, 0, {}, 1, nullptr, tf_ref, sf_ref, err) == HM_OCR_OK);
        HM_CHECK(decode_greedy_exact(model, nullptr, tok, *kn_ref, ws, HM_OCR_TASK_OCR, 21, 0, 3u,
                                     false, 0, {}, 1, nullptr, tn_ref, sn_ref, err) == HM_OCR_OK);
        CropBatchDecodeRow rr[2] = {
            {70u, 1u, kf_batch.get(), 15, 0, 5u},
            {70u, 2u, kn_batch.get(), 21, 0, 3u},
        };
        CropBatchDecodeResult ro[2];
        CropBatchDecodeStats rs{};
        HM_CHECK(batch_decode_greedy_exact(model, nullptr, tok, rr, 2, 1, nullptr,
                                           std::chrono::steady_clock::time_point::max(), ro, rs,
                                           err) == HM_OCR_OK);
        HM_CHECK(ro[0].tokens == tf_ref && ro[0].hit_max_tokens && ro[0].forward_steps == 0u);
        HM_CHECK(ro[1].tokens == tn_ref && ro[1].forward_steps == sn_ref.verify_steps);
        HM_CHECK(kv_equal(*kf_ref, *kf_batch) && kv_equal(*kn_ref, *kn_batch));
        HM_CHECK(rs.batch_forward_steps == 2u && rs.row_forward_steps == 2u);
    }
    (void)c;
    fs::remove_all(dir);
    std::printf("[PASS] test_batch_decode_parity_distinct_eos\n");
}

void test_batch_decode_rejections_cancel_timeout() {
    const fs::path dir = build_synth_model(SynthKind::Chain);
    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    HM_CHECK(model.load(dir.string(), false, err) == HM_OCR_OK);
    HM_CHECK(tok.load((dir / "tokenizer.json").string(), err) == HM_OCR_OK);
    const auto &c = model.config();
    const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;

    auto make_pair = [&](std::unique_ptr<KvCache> &a, std::unique_ptr<KvCache> &b,
                         uint32_t max_new) {
        a = make_prefilled_kv(model, nullptr, {3}, 32u, err);
        b = make_prefilled_kv(model, nullptr, {3}, 32u, err);
        (void)max_new;
    };

    std::unique_ptr<KvCache> kv0, kv1;
    make_pair(kv0, kv1, 8u);
    const uint32_t init0 = kv0->seq_len();
    CropBatchDecodeRow rows[2] = {
        {5u, 1u, kv0.get(), 15, 0, 8u},
        {5u, 2u, kv1.get(), 15, 0, 8u},
    };
    CropBatchDecodeResult out[2];
    out[0].tokens = {1, 2, 3};
    out[1].tokens = {4};

    // Null / empty batch.
    CropBatchDecodeStats stats{};
    CropBatchDecodeResult empty_out[2];
    HM_CHECK(batch_decode_greedy_exact(model, nullptr, tok, rows, 0, 1, nullptr,
                                       std::chrono::steady_clock::time_point::max(), empty_out,
                                       stats, err) == HM_OCR_ERR_INVALID);
    HM_CHECK(empty_out[0].tokens.empty() && empty_out[1].tokens.empty());
    out[0].tokens = {1, 2, 3};
    out[1].tokens = {4};
    HM_CHECK(batch_decode_greedy_exact(model, nullptr, tok, nullptr, 2, 1, nullptr,
                                       std::chrono::steady_clock::time_point::max(), out, stats,
                                       err) == HM_OCR_ERR_INVALID);
    HM_CHECK(batch_decode_greedy_exact(model, nullptr, tok, rows, 2, 1, nullptr,
                                       std::chrono::steady_clock::time_point::max(), nullptr,
                                       stats, err) == HM_OCR_ERR_INVALID);

    auto check_invalid_untouched = [&](CropBatchDecodeRow *bad, size_t n) {
        CropBatchDecodeResult o[4];
        CropBatchDecodeStats s{};
        const auto st = batch_decode_greedy_exact(
            model, nullptr, tok, bad, n, 1, nullptr,
            std::chrono::steady_clock::time_point::max(), o, s, err);
        HM_CHECK(st == HM_OCR_ERR_INVALID);
        HM_CHECK(s.batch_forward_steps == 0u && s.batched_weight_bytes_read == 0u);
        for (size_t i = 0; i < n; ++i) HM_CHECK(o[i].tokens.empty());
        HM_CHECK(kv0->seq_len() == init0 && kv1->seq_len() == init0);
    };

    {
        CropBatchDecodeRow bad[2] = {rows[0], rows[1]};
        bad[1].owner_id = 6u;
        check_invalid_untouched(bad, 2);
    }
    {
        CropBatchDecodeRow bad[2] = {rows[0], rows[1]};
        bad[1].row_id = 1u;
        check_invalid_untouched(bad, 2);
    }
    {
        CropBatchDecodeRow bad[2] = {rows[0], rows[1]};
        bad[1].kv = kv0.get();
        check_invalid_untouched(bad, 2);
    }
    {
        CropBatchDecodeRow bad[1] = {rows[0]};
        bad[0].kv = nullptr;
        check_invalid_untouched(bad, 1);
    }
    {
        CropBatchDecodeRow bad[1] = {rows[0]};
        bad[0].first_token = static_cast<int32_t>(c.vocab_size);
        check_invalid_untouched(bad, 1);
    }
    {
        CropBatchDecodeRow bad[1] = {rows[0]};
        KvCache wrong;
        HM_CHECK(wrong.init(c.num_hidden_layers + 1u, 16u, kv_dim));
        bad[0].kv = &wrong;
        check_invalid_untouched(bad, 1);
    }
    {
        CropBatchDecodeRow bad[1] = {rows[0]};
        KvCache wrong;
        HM_CHECK(wrong.init(c.num_hidden_layers, 16u, kv_dim));
        wrong.set_seq_len(17u); // > max_seq_len
        bad[0].kv = &wrong;
        check_invalid_untouched(bad, 1);
    }
    {
        // Malformed packed view fails closed before touching KV.
        PackedLlmWeights bad_packed;
        bad_packed.enabled = true;
        CropBatchDecodeResult o[2];
        CropBatchDecodeStats s{};
        HM_CHECK(batch_decode_greedy_exact(
                     model, &bad_packed, tok, rows, 2, 1, nullptr,
                     std::chrono::steady_clock::time_point::max(), o, s, err) ==
                 HM_OCR_ERR_MODEL);
        HM_CHECK(kv0->seq_len() == init0 && kv1->seq_len() == init0);
        HM_CHECK(o[0].tokens.empty() && o[1].tokens.empty());
    }

    // Pre-cancelled flag -> CANCELLED, outputs cleared, KV untouched.
    {
        std::atomic<bool> cancel{true};
        CropBatchDecodeResult o[2];
        CropBatchDecodeStats s{};
        HM_CHECK(batch_decode_greedy_exact(model, nullptr, tok, rows, 2, 1, &cancel,
                                           std::chrono::steady_clock::time_point::max(), o, s,
                                           err) == HM_OCR_ERR_CANCELLED);
        HM_CHECK(o[0].tokens.empty() && o[1].tokens.empty());
        HM_CHECK(kv0->seq_len() == init0 && kv1->seq_len() == init0);
        HM_CHECK(s.batch_forward_steps == 0u);

        std::vector<CropBatchForwardRow> frows(2);
        std::vector<float> emb0, emb1;
        const int32_t t0 = 15;
        HM_CHECK(gather_input_embeddings(model, &t0, 1, nullptr, 0, emb0, err) == HM_OCR_OK);
        HM_CHECK(gather_input_embeddings(model, &t0, 1, nullptr, 0, emb1, err) == HM_OCR_OK);
        frows[0] = {5u, 1u, kv0.get(), emb0.data(), 1, 1, 1};
        frows[1] = {5u, 2u, kv1.get(), emb1.data(), 1, 1, 1};
        std::vector<float> logits;
        CropBatchForwardStats fs{};
        HM_CHECK(run_llm_batch_forward(model, nullptr, frows.data(), 2, 1, &cancel, logits, fs,
                                       err) == HM_OCR_ERR_CANCELLED);
        HM_CHECK(logits.empty());
        HM_CHECK(kv0->seq_len() == init0 && kv1->seq_len() == init0);
    }

    // Past deadline -> TIMEOUT, outputs cleared, KV rolled back to input seq_len.
    {
        const auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        CropBatchDecodeResult o[2];
        CropBatchDecodeStats s{};
        HM_CHECK(batch_decode_greedy_exact(model, nullptr, tok, rows, 2, 1, nullptr, past, o, s,
                                           err) == HM_OCR_ERR_TIMEOUT);
        HM_CHECK(o[0].tokens.empty() && o[1].tokens.empty());
        HM_CHECK(kv0->seq_len() == init0 && kv1->seq_len() == init0);
        HM_CHECK(s.batch_forward_steps == 0u);
    }

    // Malformed forward rows reject without touching KV.
    {
        std::vector<float> logits;
        CropBatchForwardStats fs{};
        std::vector<CropBatchForwardRow> frows(2);
        std::vector<float> emb(static_cast<size_t>(c.hidden_size), 0.25f);
        frows[0] = {5u, 1u, kv0.get(), emb.data(), 1, 1, 1};
        frows[1] = {6u, 2u, kv1.get(), emb.data(), 1, 1, 1}; // mixed owner
        HM_CHECK(run_llm_batch_forward(model, nullptr, frows.data(), 2, 1, nullptr, logits, fs,
                                       err) == HM_OCR_ERR_INVALID);
        HM_CHECK(logits.empty() && fs.weight_source_bytes == 0u);
        HM_CHECK(kv0->seq_len() == init0 && kv1->seq_len() == init0);
    }
    fs::remove_all(dir);
    std::printf("[PASS] test_batch_decode_rejections_cancel_timeout\n");
}

struct ResultSnap {
    std::string text;
    std::vector<int32_t> tokens;
    hm_ocr_crop_stats_t stats{};
};

ResultSnap snap_result(const hm_ocr_result_t *res, size_t idx) {
    ResultSnap s;
    const char *txt = nullptr;
    size_t len = 0;
    HM_CHECK(hm_ocr_result_text(res, idx, &txt, &len) == HM_OCR_OK);
    s.text.assign(txt, len);
    const int32_t *ids = nullptr;
    size_t count = 0;
    HM_CHECK(hm_ocr_result_tokens(res, idx, &ids, &count) == HM_OCR_OK);
    if (count) s.tokens.assign(ids, ids + count);
    HM_CHECK(hm_ocr_result_stats(res, idx, &s.stats) == HM_OCR_OK);
    s.stats.vision_ms = 0.0;
    s.stats.prefill_ms = 0.0;
    s.stats.decode_ms = 0.0;
    return s;
}

void check_snap_equal(const ResultSnap &a, const ResultSnap &b) {
    HM_CHECK(a.text == b.text);
    HM_CHECK(a.tokens == b.tokens);
    HM_CHECK(a.stats.status == b.stats.status);
    HM_CHECK(a.stats.resized_width == b.stats.resized_width);
    HM_CHECK(a.stats.resized_height == b.stats.resized_height);
    HM_CHECK(a.stats.grid_h == b.stats.grid_h);
    HM_CHECK(a.stats.grid_w == b.stats.grid_w);
    HM_CHECK(a.stats.visual_tokens == b.stats.visual_tokens);
    HM_CHECK(a.stats.prompt_tokens == b.stats.prompt_tokens);
    HM_CHECK(a.stats.generated_tokens == b.stats.generated_tokens);
    HM_CHECK(a.stats.spec_proposed == b.stats.spec_proposed);
    HM_CHECK(a.stats.spec_accepted == b.stats.spec_accepted);
    HM_CHECK(a.stats.spec_verify_steps == b.stats.spec_verify_steps);
    HM_CHECK(a.stats.hit_eos == b.stats.hit_eos);
    HM_CHECK(a.stats.hit_max_tokens == b.stats.hit_max_tokens);
    HM_CHECK(a.stats.hit_repetition_guard == b.stats.hit_repetition_guard);
}

hm_ocr_engine_t *open_test_engine(const fs::path &dir, uint32_t flags, uint32_t dp_workers,
                                  uint32_t max_new_tokens,
                                  const hm_ocr_layout_vtable_t *layout = nullptr) {
    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = dir.c_str();
    cfg.dp_workers = dp_workers;
    cfg.threads_per_worker = 1u;
    cfg.max_new_tokens = max_new_tokens;
    cfg.flags = flags;
    cfg.speculative_draft_k = 3u;
    cfg.layout = layout;
    char err[256]{};
    hm_ocr_engine_t *eng = nullptr;
    const hm_ocr_status_t st = hm_ocr_open(&cfg, &eng, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "hm_ocr_open failed: %s\n", err);
    HM_CHECK(st == HM_OCR_OK && eng);
    return eng;
}

struct CropSet {
    std::vector<std::vector<uint8_t>> pixels;
    std::vector<hm_ocr_crop_input_t> crops;
};

CropSet make_crop_set(const std::vector<std::pair<uint32_t, uint32_t>> &dims,
                      const std::vector<hm_ocr_task_t> &tasks,
                      const std::vector<uint32_t> &max_new,
                      const std::vector<uint32_t> &crop_flags) {
    CropSet cs;
    cs.pixels.resize(dims.size());
    cs.crops.resize(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        const uint32_t w = dims[i].first;
        const uint32_t h = dims[i].second;
        cs.pixels[i].assign(static_cast<size_t>(w) * h * 3u,
                            static_cast<uint8_t>(32u + (i * 17u) % 200u));
        auto &c = cs.crops[i];
        c.struct_size = sizeof(hm_ocr_crop_input_t);
        c.task = tasks[i];
        c.format = HM_OCR_PIXFMT_RGB8;
        c.data = cs.pixels[i].data();
        c.data_len = cs.pixels[i].size();
        c.width = w;
        c.height = h;
        c.max_new_tokens = max_new[i];
        c.flags = crop_flags[i];
    }
    return cs;
}

std::vector<ResultSnap> run_recognize(hm_ocr_engine_t *eng, uint64_t owner,
                                      const hm_ocr_crop_input_t *crops, size_t n,
                                      const char *label) {
    hm_ocr_result_t *res = nullptr;
    char err[256]{};
    const hm_ocr_status_t st =
        hm_ocr_recognize_crops(eng, owner, crops, n, 20000u, &res, err, sizeof(err));
    if (st != HM_OCR_OK) std::fprintf(stderr, "%s recognize failed: %s\n", label, err);
    HM_CHECK(st == HM_OCR_OK && res);
    HM_CHECK(hm_ocr_result_count(res) == n);
    std::vector<ResultSnap> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = snap_result(res, i);
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, owner, err, sizeof(err)) == HM_OCR_OK);
    return out;
}

struct MiniLayoutCtx {
    int detect_calls = 0;
    int release_calls = 0;
    uint64_t last_purged_owner = 0u;
};

struct MiniLayoutToken {
    std::vector<hm_ocr_layout_region_t> regions;
};

hm_ocr_layout_region_t mini_region(uint32_t ro, float x0, float y0, float x1, float y1) {
    hm_ocr_layout_region_t r{};
    r.reading_order = ro;
    r.class_id = 22u;
    r.suggested_task = HM_OCR_TASK_OCR;
    r.score = 0.9f;
    r.bbox_xyxy[0] = x0;
    r.bbox_xyxy[1] = y0;
    r.bbox_xyxy[2] = x1;
    r.bbox_xyxy[3] = y1;
    return r;
}

hm_ocr_status_t mini_detect(void *ctx, uint64_t owner_id, const uint8_t *rgb, uint32_t width,
                            uint32_t height, uint32_t stride, uint32_t timeout,
                            const hm_ocr_layout_region_t **out_regions, size_t *out_count,
                            void **out_token, char *err, size_t err_len) {
    (void)rgb;
    (void)width;
    (void)height;
    (void)stride;
    (void)timeout;
    (void)err;
    (void)err_len;
    HM_CHECK(owner_id != 0u);
    auto *c = static_cast<MiniLayoutCtx *>(ctx);
    c->detect_calls++;
    auto *tok = new MiniLayoutToken();
    tok->regions.push_back(mini_region(1u, 0.0f, 0.0f, 8.0f, 8.0f));
    tok->regions.push_back(mini_region(0u, 8.0f, 0.0f, 16.0f, 12.0f));
    *out_regions = tok->regions.data();
    *out_count = tok->regions.size();
    *out_token = tok;
    return HM_OCR_OK;
}

void mini_release(void *ctx, void *token) {
    static_cast<MiniLayoutCtx *>(ctx)->release_calls++;
    delete static_cast<MiniLayoutToken *>(token);
}

hm_ocr_status_t mini_purge(void *ctx, uint64_t owner_id, char *err, size_t err_len) {
    (void)err;
    (void)err_len;
    static_cast<MiniLayoutCtx *>(ctx)->last_purged_owner = owner_id;
    return HM_OCR_OK;
}

void test_full_request_equivalence_and_bytes() {
    const fs::path dir = build_synth_model(SynthKind::Chain);
    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    HM_CHECK(model.load(dir.string(), false, err) == HM_OCR_OK);
    HM_CHECK(tok.load((dir / "tokenizer.json").string(), err) == HM_OCR_OK);

    // Unified batch decode + lossless speculative verification succeeds and
    // preserves exact greedy parity across multi-region crops.
    {
        const CropSet spec_cs = make_crop_set(
            {{8u, 8u}, {8u, 8u}, {8u, 8u}},
            {HM_OCR_TASK_OCR, HM_OCR_TASK_OCR, HM_OCR_TASK_OCR},
            {12u, 12u, 12u},
            {0u, 0u, HM_OCR_CROP_FLAG_DISABLE_SPEC});
        // Seed same-owner history with the Chain self-loop (token 21 repeated) so
        // speculative suffix matching proposes and accepts multiple draft tokens.
        hm_ocr_engine_t *spec_only =
            open_test_engine(dir, HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_ENABLE_SPECULATIVE, 2u, 12u);
        hm_ocr_engine_t *unified = open_test_engine(
            dir, HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_BATCH_DECODE | HM_OCR_FLAG_ENABLE_SPECULATIVE,
            2u, 12u);

        auto seed = make_crop_set({{8u, 8u}}, {HM_OCR_TASK_OCR}, {12u}, {0u});
        hm_ocr_result_t *r0 = nullptr;
        hm_ocr_result_t *r1 = nullptr;
        char e0[256]{}, e1[256]{};
        HM_CHECK(hm_ocr_recognize_crops(spec_only, 901u, seed.crops.data(), 1u, 20000u, &r0, e0,
                                        sizeof(e0)) == HM_OCR_OK && r0);
        HM_CHECK(hm_ocr_recognize_crops(unified, 901u, seed.crops.data(), 1u, 20000u, &r1, e1,
                                        sizeof(e1)) == HM_OCR_OK && r1);
        hm_ocr_result_free(r0);
        hm_ocr_result_free(r1);

        r0 = r1 = nullptr;
        HM_CHECK(hm_ocr_recognize_crops(spec_only, 901u, spec_cs.crops.data(),
                                        spec_cs.crops.size(), 20000u, &r0, e0, sizeof(e0)) ==
                     HM_OCR_OK && r0);
        HM_CHECK(hm_ocr_recognize_crops(unified, 901u, spec_cs.crops.data(),
                                        spec_cs.crops.size(), 20000u, &r1, e1, sizeof(e1)) ==
                     HM_OCR_OK && r1);
        HM_CHECK(hm_ocr_result_count(r0) == 3u && hm_ocr_result_count(r1) == 3u);
        for (size_t i = 0; i < 3u; ++i) {
            const auto s0 = snap_result(r0, i);
            const auto s1 = snap_result(r1, i);
            HM_CHECK(s0.tokens == s1.tokens);
            HM_CHECK(s0.text == s1.text);
            HM_CHECK(s1.stats.generated_tokens == 12u);
            if (i < 2u) {
                HM_CHECK(s1.stats.spec_proposed > 0u);
                HM_CHECK(s1.stats.spec_accepted > 0u);
                HM_CHECK(s1.stats.spec_verify_steps < 11u);
            } else {
                HM_CHECK(s1.stats.spec_proposed == 0u);
                HM_CHECK(s1.stats.spec_accepted == 0u);
            }
        }
        hm_ocr_result_free(r0);
        hm_ocr_result_free(r1);

        // Purging owner 901 isolates history: owner 902 starts clean without 901's seed.
        HM_CHECK(hm_ocr_purge_owner(unified, 901u, e1, sizeof(e1)) == HM_OCR_OK);
        hm_ocr_result_t *r_other = nullptr;
        auto short_cs = make_crop_set({{8u, 8u}}, {HM_OCR_TASK_OCR}, {2u}, {0u});
        HM_CHECK(hm_ocr_recognize_crops(unified, 902u, short_cs.crops.data(), 1u, 20000u, &r_other,
                                        e1, sizeof(e1)) == HM_OCR_OK && r_other);
        const auto so = snap_result(r_other, 0u);
        HM_CHECK(so.stats.spec_proposed == 0u);
        hm_ocr_result_free(r_other);
        HM_CHECK(hm_ocr_purge_owner(unified, 902u, e1, sizeof(e1)) == HM_OCR_OK);
        HM_CHECK(hm_ocr_purge_owner(spec_only, 901u, e0, sizeof(e0)) == HM_OCR_OK);
        hm_ocr_close(spec_only);
        hm_ocr_close(unified);

        // Multi-threaded (threads_per_worker=4) unified batch+spec parity vs spec_only.
        auto open_mt = [&](uint32_t flags) {
            hm_ocr_config_t cfg{};
            cfg.abi_version = HM_OCR_ABI_VERSION;
            cfg.struct_size = sizeof(cfg);
            cfg.recognition_model_dir = dir.c_str();
            cfg.dp_workers = 2u;
            cfg.threads_per_worker = 4u;
            cfg.max_new_tokens = 12u;
            cfg.flags = flags;
            cfg.speculative_draft_k = 3u;
            char merr[256]{};
            hm_ocr_engine_t *eng = nullptr;
            HM_CHECK(hm_ocr_open(&cfg, &eng, merr, sizeof(merr)) == HM_OCR_OK && eng);
            return eng;
        };
        hm_ocr_engine_t *spec_mt = open_mt(HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_ENABLE_SPECULATIVE);
        hm_ocr_engine_t *uni_mt = open_mt(
            HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_BATCH_DECODE | HM_OCR_FLAG_ENABLE_SPECULATIVE);
        r0 = r1 = nullptr;
        HM_CHECK(hm_ocr_recognize_crops(spec_mt, 903u, seed.crops.data(), 1u, 20000u, &r0, e0,
                                        sizeof(e0)) == HM_OCR_OK && r0);
        HM_CHECK(hm_ocr_recognize_crops(uni_mt, 903u, seed.crops.data(), 1u, 20000u, &r1, e1,
                                        sizeof(e1)) == HM_OCR_OK && r1);
        hm_ocr_result_free(r0);
        hm_ocr_result_free(r1);
        r0 = r1 = nullptr;
        HM_CHECK(hm_ocr_recognize_crops(spec_mt, 903u, spec_cs.crops.data(),
                                        spec_cs.crops.size(), 20000u, &r0, e0, sizeof(e0)) ==
                     HM_OCR_OK && r0);
        HM_CHECK(hm_ocr_recognize_crops(uni_mt, 903u, spec_cs.crops.data(),
                                        spec_cs.crops.size(), 20000u, &r1, e1, sizeof(e1)) ==
                     HM_OCR_OK && r1);
        HM_CHECK(hm_ocr_result_count(r0) == 3u && hm_ocr_result_count(r1) == 3u);
        for (size_t i = 0; i < 3u; ++i) {
            const auto s0 = snap_result(r0, i);
            const auto s1 = snap_result(r1, i);
            HM_CHECK(s0.tokens == s1.tokens);
            HM_CHECK(s0.text == s1.text);
            if (i < 2u) {
                HM_CHECK(s1.stats.spec_proposed > 0u);
                HM_CHECK(s1.stats.spec_accepted > 0u);
                HM_CHECK(s1.stats.spec_verify_steps < 11u);
            } else {
                HM_CHECK(s1.stats.spec_proposed == 0u);
                HM_CHECK(s1.stats.spec_accepted == 0u);
            }
        }
        hm_ocr_result_free(r0);
        hm_ocr_result_free(r1);
        HM_CHECK(hm_ocr_purge_owner(spec_mt, 903u, e0, sizeof(e0)) == HM_OCR_OK);
        HM_CHECK(hm_ocr_purge_owner(uni_mt, 903u, e1, sizeof(e1)) == HM_OCR_OK);
        hm_ocr_close(spec_mt);
        hm_ocr_close(uni_mt);
    }

    const std::vector<std::pair<uint32_t, uint32_t>> dims = {
        {8u, 8u}, {8u, 8u}, {8u, 8u}, {8u, 8u}, {8u, 8u}, {8u, 8u}, {12u, 12u}, {12u, 12u}};
    const std::vector<hm_ocr_task_t> tasks = {
        HM_OCR_TASK_OCR, HM_OCR_TASK_OCR, HM_OCR_TASK_OCR, HM_OCR_TASK_OCR,
        HM_OCR_TASK_OCR, HM_OCR_TASK_OCR, HM_OCR_TASK_TABLE, HM_OCR_TASK_TABLE};
    const std::vector<uint32_t> max_new = {2u, 3u, 4u, 5u, 6u, 7u, 3u, 4u};
    const std::vector<uint32_t> cflags = {0u, 0u, 0u, 0u, 0u, 0u,
                                          HM_OCR_CROP_FLAG_CONVERT_OTSL_HTML, 0u};
    const CropSet cs = make_crop_set(dims, tasks, max_new, cflags);

    hm_ocr_engine_t *base =
        open_test_engine(dir, HM_OCR_FLAG_PACK_N32, 3u, 6u);
    hm_ocr_engine_t *batch =
        open_test_engine(dir, HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_BATCH_DECODE, 3u, 6u);
    const auto base_res = run_recognize(base, 711u, cs.crops.data(), cs.crops.size(), "base");
    const auto batch_res = run_recognize(batch, 711u, cs.crops.data(), cs.crops.size(), "batch");
    HM_CHECK(base_res.size() == cs.crops.size() && batch_res.size() == cs.crops.size());
    for (size_t i = 0; i < cs.crops.size(); ++i) {
        check_snap_equal(base_res[i], batch_res[i]);
        HM_CHECK(batch_res[i].stats.generated_tokens == max_new[i]);
        HM_CHECK(batch_res[i].stats.hit_max_tokens == 1u);
        HM_CHECK(batch_res[i].stats.hit_eos == 0u);
        HM_CHECK(batch_res[i].stats.spec_verify_steps == max_new[i] - 1u);
        HM_CHECK(batch_res[i].tokens == std::vector<int32_t>(max_new[i], 21));
    }

    // parse_page through the same optional call site with a scrambled layout provider.
    {
        MiniLayoutCtx ctx_base, ctx_batch;
        hm_ocr_layout_vtable_t vb{}, vbat{};
        vb.abi_version = HM_OCR_ABI_VERSION;
        vb.struct_size = sizeof(vb);
        vb.ctx = &ctx_base;
        vb.detect_page = mini_detect;
        vb.release_regions = mini_release;
        vb.purge_owner = mini_purge;
        vbat = vb;
        vbat.ctx = &ctx_batch;
        hm_ocr_engine_t *eb = open_test_engine(dir, HM_OCR_FLAG_PACK_N32, 3u, 4u, &vb);
        hm_ocr_engine_t *ebat = open_test_engine(
            dir, HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_BATCH_DECODE, 3u, 4u, &vbat);
        std::vector<uint8_t> page(16u * 12u * 3u, 128u);
        hm_ocr_crop_input_t page_in{};
        page_in.struct_size = sizeof(page_in);
        page_in.task = HM_OCR_TASK_OCR;
        page_in.format = HM_OCR_PIXFMT_RGB8;
        page_in.data = page.data();
        page_in.data_len = page.size();
        page_in.width = 16u;
        page_in.height = 12u;
        page_in.max_new_tokens = 3u;

        hm_ocr_result_t *rb = nullptr;
        hm_ocr_result_t *rbat = nullptr;
        char e1[256]{}, e2[256]{};
        HM_CHECK(hm_ocr_parse_page(eb, 721u, &page_in, 20000u, &rb, e1, sizeof(e1)) ==
                 HM_OCR_OK);
        HM_CHECK(hm_ocr_parse_page(ebat, 721u, &page_in, 20000u, &rbat, e2, sizeof(e2)) ==
                 HM_OCR_OK);
        HM_CHECK(hm_ocr_result_count(rb) == 2u && hm_ocr_result_count(rbat) == 2u);
        for (size_t i = 0; i < 2u; ++i) {
            const auto sb = snap_result(rb, i);
            const auto sbat = snap_result(rbat, i);
            check_snap_equal(sb, sbat);
            hm_ocr_layout_region_t regb{}, regbat{};
            HM_CHECK(hm_ocr_result_region(rb, i, &regb) == HM_OCR_OK);
            HM_CHECK(hm_ocr_result_region(rbat, i, &regbat) == HM_OCR_OK);
            HM_CHECK(regb.reading_order == i && regbat.reading_order == i);
            HM_CHECK(regbat.bbox_xyxy[0] == regb.bbox_xyxy[0] &&
                     regbat.bbox_xyxy[1] == regb.bbox_xyxy[1] &&
                     regbat.bbox_xyxy[2] == regb.bbox_xyxy[2] &&
                     regbat.bbox_xyxy[3] == regb.bbox_xyxy[3]);
            HM_CHECK(regbat.rectified_rgb == nullptr);
        }
        hm_ocr_result_free(rb);
        hm_ocr_result_free(rbat);
        HM_CHECK(ctx_base.release_calls == 1 && ctx_batch.release_calls == 1);
        HM_CHECK(hm_ocr_purge_owner(eb, 721u, e1, sizeof(e1)) == HM_OCR_OK);
        HM_CHECK(hm_ocr_purge_owner(ebat, 721u, e2, sizeof(e2)) == HM_OCR_OK);
        HM_CHECK(ctx_batch.last_purged_owner == 721u);
        hm_ocr_close(eb);
        hm_ocr_close(ebat);
    }

    // Direct request path also proves the byte-sharing contract.
    PackedVisionWeights packed_vis;
    PackedLlmWeights packed_llm;
    packed_vis.build(model);
    packed_llm.build(model);
    const CropSet three = make_crop_set({{8u, 8u}, {8u, 8u}, {8u, 8u}},
                                        {HM_OCR_TASK_OCR, HM_OCR_TASK_OCR, HM_OCR_TASK_OCR},
                                        {4u, 4u, 4u}, {0u, 0u, 0u});
    for (bool use_packed : {false, true}) {
        CropBatchEngineView view{};
        view.model = &model;
        view.tokenizer = &tok;
        view.packed_vision = use_packed ? &packed_vis : nullptr;
        view.packed_llm = use_packed ? &packed_llm : nullptr;
        view.min_pixels = model.config().min_pixels;
        view.max_pixels = model.config().max_pixels;
        view.max_new_tokens = 6u;
        view.worker_slots = 3u;
        view.threads_per_worker = 1u;
        std::vector<CropBatchResultItem> items;
        std::string berr;
        CropBatchRequestStats stats{};
        const std::vector<std::vector<uint32_t>> groups = {{0u, 1u, 2u}};
        HM_CHECK(run_crop_batch_greedy(view, 712u, three.crops.data(), 3u, nullptr, groups,
                                       std::chrono::steady_clock::now() + std::chrono::seconds(10),
                                       nullptr, items, berr, &stats) == HM_OCR_OK);
        HM_CHECK(items.size() == 3u);
        for (const auto &it : items) {
            HM_CHECK(it.tokens == std::vector<int32_t>(4, 21));
            HM_CHECK(it.stats.generated_tokens == 4u);
            HM_CHECK(it.stats.hit_max_tokens == 1u);
            HM_CHECK(it.stats.spec_verify_steps == 3u);
            HM_CHECK(it.stats.visual_tokens == 4u);
        }
        const uint64_t expected = expected_weight_bytes(model, use_packed ? &packed_llm : nullptr);
        HM_CHECK(stats.batch_groups == 1u);
        HM_CHECK(stats.batch_forward_steps == 3u);
        HM_CHECK(stats.row_forward_steps == 9u);
        HM_CHECK(stats.weight_source_bytes_per_forward == expected);
        HM_CHECK(stats.batched_weight_bytes_read == 3u * expected);
        HM_CHECK(stats.baseline_weight_bytes_read == 9u * expected);
        HM_CHECK(stats.batched_weight_bytes_read < stats.baseline_weight_bytes_read);
    }

    // Malformed groups/crops fail closed with empty outputs.
    {
        CropBatchEngineView view{};
        view.model = &model;
        view.tokenizer = &tok;
        view.min_pixels = model.config().min_pixels;
        view.max_pixels = model.config().max_pixels;
        view.max_new_tokens = 6u;
        view.worker_slots = 2u;
        view.threads_per_worker = 1u;
        std::vector<CropBatchResultItem> items(1);
        items[0].text = "stale";
        items[0].tokens = {1, 2};
        std::string berr;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        HM_CHECK(run_crop_batch_greedy(view, 713u, three.crops.data(), 3u, nullptr,
                                       {{0u, 1u}}, deadline, nullptr, items, berr) ==
                 HM_OCR_ERR_INVALID);
        HM_CHECK(items.empty());
        items.resize(1);
        HM_CHECK(run_crop_batch_greedy(view, 713u, three.crops.data(), 3u, nullptr,
                                       {{0u, 0u, 1u, 2u}}, deadline, nullptr, items, berr) ==
                 HM_OCR_ERR_INVALID);
        HM_CHECK(items.empty());
        items.resize(1);
        HM_CHECK(run_crop_batch_greedy(view, 713u, three.crops.data(), 3u, nullptr, {{}},
                                       deadline, nullptr, items, berr) == HM_OCR_ERR_INVALID);
        HM_CHECK(items.empty());
        hm_ocr_crop_input_t bad_crop = three.crops[0];
        bad_crop.struct_size = 1u;
        items.resize(1);
        HM_CHECK(run_crop_batch_greedy(view, 713u, &bad_crop, 1u, nullptr, {{0u}}, deadline, nullptr,
                                       items, berr) == HM_OCR_ERR_INVALID);
        HM_CHECK(items.empty());
    }

    hm_ocr_close(base);
    hm_ocr_close(batch);
    fs::remove_all(dir);
    std::printf("[PASS] test_full_request_equivalence_and_bytes\n");
}

void test_dense_full_request_differential() {
    const fs::path dir = build_synth_model(SynthKind::Dense);
    const CropSet cs = make_crop_set(
        {{8u, 8u}, {8u, 8u}, {8u, 8u}, {8u, 8u}},
        {HM_OCR_TASK_OCR, HM_OCR_TASK_OCR, HM_OCR_TASK_OCR, HM_OCR_TASK_OCR},
        {2u, 3u, 4u, 5u}, {0u, 0u, 0u, 0u});
    for (uint32_t base_flags : {0u, static_cast<uint32_t>(HM_OCR_FLAG_PACK_N32)}) {
        hm_ocr_engine_t *base = open_test_engine(dir, base_flags, 2u, 6u);
        hm_ocr_engine_t *batch = open_test_engine(
            dir, base_flags | HM_OCR_FLAG_BATCH_DECODE, 2u, 6u);
        const auto br = run_recognize(base, 731u, cs.crops.data(), cs.crops.size(), "dense-base");
        const auto btr = run_recognize(batch, 731u, cs.crops.data(), cs.crops.size(), "dense-batch");
        HM_CHECK(br.size() == cs.crops.size() && btr.size() == cs.crops.size());
        for (size_t i = 0; i < cs.crops.size(); ++i) {
            check_snap_equal(br[i], btr[i]);
            HM_CHECK(btr[i].stats.generated_tokens ==
                     static_cast<uint32_t>(2u + i));
        }
        hm_ocr_close(base);
        hm_ocr_close(batch);
    }
    fs::remove_all(dir);
    std::printf("[PASS] test_dense_full_request_differential\n");
}

void test_full_request_cancel_and_purge() {
    const fs::path dir = build_synth_model(SynthKind::Chain);
    hm_ocr_engine_t *eng = open_test_engine(
        dir, HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_BATCH_DECODE, 3u, 6u);
    const CropSet valid = make_crop_set({{8u, 8u}}, {HM_OCR_TASK_OCR}, {4u}, {0u});
    hm_ocr_result_t *res = nullptr;
    char err[256]{};

    hm_ocr_crop_input_t bad = valid.crops[0];
    bad.struct_size = 1u;
    HM_CHECK(hm_ocr_recognize_crops(eng, 801u, &bad, 1u, 20000u, &res, err, sizeof(err)) ==
             HM_OCR_ERR_INVALID);
    HM_CHECK(res == nullptr && err[0] != '\0');
    HM_CHECK(hm_ocr_recognize_crops(eng, 801u, valid.crops.data(), 1u, 20000u, &res, err,
                                    sizeof(err)) == HM_OCR_OK && res);
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, 801u, err, sizeof(err)) == HM_OCR_OK);

    std::vector<uint8_t> buf(8u * 8u * 3u, 190u);
    hm_ocr_crop_input_t slow[3]{};
    for (auto &c : slow) {
        c = hm_ocr_crop_input_t{};
        c.struct_size = sizeof(c);
        c.task = HM_OCR_TASK_OCR;
        c.format = HM_OCR_PIXFMT_RGB8;
        c.data = buf.data();
        c.data_len = buf.size();
        c.width = 8u;
        c.height = 8u;
        c.max_new_tokens = 300u;
    }
    HM_CHECK(hm_ocr_set_pacing(eng, 0.00005f, 0u) == HM_OCR_OK);
    std::atomic<bool> started{false};
    std::atomic<hm_ocr_status_t> async_st{HM_OCR_OK};
    std::thread worker([&]() {
        hm_ocr_result_t *local_res = nullptr;
        char lerr[256]{};
        started.store(true, std::memory_order_release);
        const auto st = hm_ocr_recognize_crops(eng, 802u, slow, 3u, 20000u, &local_res, lerr,
                                               sizeof(lerr));
        if (local_res) hm_ocr_result_free(local_res);
        async_st.store(st, std::memory_order_release);
    });
    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    HM_CHECK(hm_ocr_purge_owner(eng, 802u, err, sizeof(err)) == HM_OCR_OK);
    worker.join();
    HM_CHECK(async_st.load(std::memory_order_acquire) == HM_OCR_ERR_CANCELLED);
    HM_CHECK(hm_ocr_set_pacing(eng, 0.0f, 0u) == HM_OCR_OK);
    HM_CHECK(hm_ocr_recognize_crops(eng, 802u, valid.crops.data(), 1u, 20000u, &res, err,
                                    sizeof(err)) == HM_OCR_OK && res);
    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, 802u, err, sizeof(err)) == HM_OCR_OK);
    hm_ocr_close(eng);
    fs::remove_all(dir);
    std::printf("[PASS] test_full_request_cancel_and_purge\n");
}

void test_production_tile_batch_forward_parity() {
    const fs::path dir = build_synth_model(SynthKind::Prod);
    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    HM_CHECK(model.load(dir.string(), false, err) == HM_OCR_OK);
    HM_CHECK(tok.load((dir / "tokenizer.json").string(), err) == HM_OCR_OK);
    const auto &c = model.config();
    HM_CHECK(c.hidden_size == 1024u && c.intermediate_size == 3072u &&
             c.num_attention_heads == 16u && c.num_key_value_heads == 2u &&
             c.head_dim == 128u && c.vocab_size == 100u);
    PackedLlmWeights packed;
    packed.build(model);
    const std::vector<std::vector<int32_t>> prompts = {
        {3}, {3, 4}, {4, 5}, {3, 4, 5}, {5, 4, 3}, {4, 3}};

    // Row counts 12 (one full kPackM strip) and 13 (full strip + tail row) with
    // production-width K blocks (1024/2048/3072) and a non-%32 N tail.
    for (bool use_packed : {false, true}) {
        const PackedLlmWeights *pp = use_packed ? &packed : nullptr;
        const uint64_t expected = expected_weight_bytes(model, pp);
        for (size_t nrows : {size_t{12}, size_t{13}}) {
            std::vector<std::unique_ptr<KvCache>> kv_ref, kv_batch;
            std::vector<CropBatchForwardRow> frows(nrows);
            std::vector<std::vector<float>> row_embed(nrows);
            for (size_t r = 0; r < nrows; ++r) {
                const auto &prompt = prompts[r % prompts.size()];
                kv_ref.push_back(make_prefilled_kv(model, pp, prompt, 64u, err));
                kv_batch.push_back(make_prefilled_kv(model, pp, prompt, 64u, err));
                const int32_t tok = static_cast<int32_t>(3u + (r % 6u));
                HM_CHECK(gather_input_embeddings(model, &tok, 1, nullptr, 0, row_embed[r],
                                                 err) == HM_OCR_OK);
                auto &fr = frows[r];
                fr.owner_id = 61u;
                fr.row_id = static_cast<uint32_t>(r + 1u);
                fr.kv = kv_batch[r].get();
                fr.input_embed = row_embed[r].data();
                const int32_t base = static_cast<int32_t>(kv_batch[r]->seq_len());
                fr.pos_t = base + 1 + static_cast<int32_t>(r % 3u);
                fr.pos_h = base + 2 + static_cast<int32_t>(r % 5u);
                fr.pos_w = base + 9 + static_cast<int32_t>(r % 7u);
            }
            std::vector<std::vector<float>> ref_logits(nrows);
            for (size_t r = 0; r < nrows; ++r) {
                LlmWorkspace ws;
                HM_CHECK(run_llm_forward(model, pp, *kv_ref[r], ws, row_embed[r].data(), 1,
                                         &frows[r].pos_t, &frows[r].pos_h, &frows[r].pos_w, 1, 1,
                                         nullptr, ref_logits[r], err) == HM_OCR_OK);
            }
            std::vector<float> batch_logits;
            CropBatchForwardStats stats{};
            for (int threads : {1, 4, 16}) {
                for (size_t r = 0; r < nrows; ++r) {
                    if (kv_batch[r]->seq_len() > prompts[r % prompts.size()].size()) {
                        kv_batch[r]->rollback(static_cast<uint32_t>(prompts[r % prompts.size()].size()));
                    }
                }
                HM_CHECK(run_llm_batch_forward(model, pp, frows.data(), nrows, threads, nullptr,
                                               batch_logits, stats, err) == HM_OCR_OK);
                HM_CHECK(batch_logits.size() == nrows * c.vocab_size);
                HM_CHECK(stats.projection_calls ==
                         static_cast<uint64_t>(c.num_hidden_layers) * 7u + 1u);
                HM_CHECK(stats.weight_source_bytes == expected);
                for (size_t r = 0; r < nrows; ++r) {
                    HM_CHECK(std::memcmp(batch_logits.data() + r * c.vocab_size,
                                         ref_logits[r].data(),
                                         static_cast<size_t>(c.vocab_size) * sizeof(float)) == 0);
                    HM_CHECK(kv_equal(*kv_ref[r], *kv_batch[r]));
                }
            }
        }
    }

    // Empty KV caches select the prefill arithmetic order; serial vs batch must match.
    {
        constexpr size_t nrows = 13;
        std::vector<std::unique_ptr<KvCache>> kv_ref, kv_batch;
        std::vector<CropBatchForwardRow> frows(nrows);
        std::vector<std::vector<float>> row_embed(nrows);
        for (size_t r = 0; r < nrows; ++r) {
            kv_ref.push_back(make_empty_kv(model, 16u));
            kv_batch.push_back(make_empty_kv(model, 16u));
            const int32_t tok = static_cast<int32_t>(3u + (r % 6u));
            HM_CHECK(gather_input_embeddings(model, &tok, 1, nullptr, 0, row_embed[r], err) ==
                     HM_OCR_OK);
            auto &fr = frows[r];
            fr.owner_id = 62u;
            fr.row_id = static_cast<uint32_t>(r + 1u);
            fr.kv = kv_batch[r].get();
            fr.input_embed = row_embed[r].data();
            fr.pos_t = static_cast<int32_t>(r % 3u);
            fr.pos_h = static_cast<int32_t>(r % 5u);
            fr.pos_w = static_cast<int32_t>(r % 7u);
        }
        std::vector<std::vector<float>> ref_logits(nrows);
        for (size_t r = 0; r < nrows; ++r) {
            LlmWorkspace ws;
            HM_CHECK(run_llm_forward(model, nullptr, *kv_ref[r], ws, row_embed[r].data(), 1,
                                     &frows[r].pos_t, &frows[r].pos_h, &frows[r].pos_w, 1, 1,
                                     nullptr, ref_logits[r], err) == HM_OCR_OK);
        }
        std::vector<float> batch_logits;
        CropBatchForwardStats stats{};
        HM_CHECK(run_llm_batch_forward(model, nullptr, frows.data(), nrows, 1, nullptr,
                                       batch_logits, stats, err) == HM_OCR_OK);
        HM_CHECK(stats.weight_source_bytes == expected_weight_bytes(model, nullptr));
        for (size_t r = 0; r < nrows; ++r) {
            HM_CHECK(std::memcmp(batch_logits.data() + r * c.vocab_size, ref_logits[r].data(),
                                 static_cast<size_t>(c.vocab_size) * sizeof(float)) == 0);
            HM_CHECK(kv_equal(*kv_ref[r], *kv_batch[r]));
        }
    }

    // Mixed prefill/decode KV positions fail closed before touching any cache.
    {
        auto empty = make_empty_kv(model, 16u);
        auto pref = make_prefilled_kv(model, nullptr, {3}, 16u, err);
        auto empty_snap = make_empty_kv(model, 16u);
        auto pref_snap = make_prefilled_kv(model, nullptr, {3}, 16u, err);
        std::vector<float> emb0(static_cast<size_t>(c.hidden_size), 0.25f);
        std::vector<float> emb1(static_cast<size_t>(c.hidden_size), 0.25f);
        CropBatchForwardRow rows[2]{};
        rows[0] = {63u, 1u, empty.get(), emb0.data(), 0, 0, 0};
        rows[1] = {63u, 2u, pref.get(), emb1.data(), 3, 3, 3};
        std::vector<float> logits(1, 7.0f);
        CropBatchForwardStats stats{};
        HM_CHECK(run_llm_batch_forward(model, nullptr, rows, 2, 1, nullptr, logits, stats, err) ==
                 HM_OCR_ERR_UNSUPPORTED);
        HM_CHECK(logits.empty());
        HM_CHECK(stats.projection_calls == 0u && stats.weight_source_bytes == 0u);
        HM_CHECK(kv_equal(*empty, *empty_snap) && kv_equal(*pref, *pref_snap));
    }

    // A non-finite row fails mid-forward after K/V writes; every row's slot is scrubbed
    // and sequence lengths are restored before returning the error.
    {
        auto k0 = make_prefilled_kv(model, nullptr, {3, 4}, 16u, err);
        auto k1 = make_prefilled_kv(model, nullptr, {4, 5}, 16u, err);
        auto k0_snap = make_prefilled_kv(model, nullptr, {3, 4}, 16u, err);
        auto k1_snap = make_prefilled_kv(model, nullptr, {4, 5}, 16u, err);
        const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;
        std::vector<float> emb0(static_cast<size_t>(c.hidden_size), 0.25f);
        std::vector<float> emb1(static_cast<size_t>(c.hidden_size),
                                std::numeric_limits<float>::quiet_NaN());
        CropBatchForwardRow rows[2]{};
        rows[0] = {64u, 1u, k0.get(), emb0.data(), 4, 4, 4};
        rows[1] = {64u, 2u, k1.get(), emb1.data(), 5, 5, 5};
        std::vector<float> logits(1, 7.0f);
        CropBatchForwardStats stats{};
        HM_CHECK(run_llm_batch_forward(model, nullptr, rows, 2, 1, nullptr, logits, stats, err) ==
                 HM_OCR_ERR_NUMERIC);
        HM_CHECK(logits.empty());
        HM_CHECK(stats.projection_calls == 0u && stats.weight_source_bytes == 0u);
        HM_CHECK(kv_equal(*k0, *k0_snap) && kv_equal(*k1, *k1_snap));
        HM_CHECK(kv_slot_is_zero(*k0, 2u, kv_dim));
        HM_CHECK(kv_slot_is_zero(*k1, 2u, kv_dim));
    }
    fs::remove_all(dir);
    std::printf("[PASS] test_production_tile_batch_forward_parity\n");
}

void test_batch_decode_fine_grained_kv_positions() {
    const fs::path dir = build_synth_model(SynthKind::Dense);
    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    HM_CHECK(model.load(dir.string(), false, err) == HM_OCR_OK);
    HM_CHECK(tok.load((dir / "tokenizer.json").string(), err) == HM_OCR_OK);
    PackedLlmWeights packed;
    packed.build(model);

    // Prompt lengths span the kPackM=12 row boundary and the softmax 16-lane boundary,
    // with distinct per-row KV sequence lengths, mRoPE deltas, and first tokens.
    const std::vector<size_t> prompt_lens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 18};
    const std::vector<int32_t> first_tokens = {15, 16, 17, 19, 20, 21, 22, 23,
                                               3,  4,  5,  6,  7,  8};
    const size_t n = prompt_lens.size();
    for (bool use_packed : {false, true}) {
        const PackedLlmWeights *pp = use_packed ? &packed : nullptr;
        std::vector<std::unique_ptr<KvCache>> kv_ref, kv_batch;
        std::vector<CropBatchDecodeRow> drows(n);
        std::vector<int32_t> deltas(n);
        for (size_t r = 0; r < n; ++r) {
            std::vector<int32_t> prompt(prompt_lens[r]);
            for (size_t i = 0; i < prompt.size(); ++i) {
                prompt[i] = static_cast<int32_t>(3u + ((i + r) % 3u));
            }
            kv_ref.push_back(make_prefilled_kv(model, pp, prompt, 32u, err));
            kv_batch.push_back(make_prefilled_kv(model, pp, prompt, 32u, err));
            deltas[r] = static_cast<int32_t>(r % 5u) - 2;
            drows[r] = {71u, static_cast<uint32_t>(r + 1u), kv_batch[r].get(), first_tokens[r],
                        deltas[r], 3u};
        }
        std::vector<std::vector<int32_t>> ref_tokens(n);
        std::vector<SpeculativeStats> ref_stats(n);
        for (size_t r = 0; r < n; ++r) {
            LlmWorkspace ws;
            HM_CHECK(decode_greedy_exact(model, pp, tok, *kv_ref[r], ws, HM_OCR_TASK_OCR,
                                         first_tokens[r], deltas[r], 3u, false, 0, {}, 1, nullptr,
                                         ref_tokens[r], ref_stats[r], err) == HM_OCR_OK);
        }
        std::vector<CropBatchDecodeResult> out(n);
        CropBatchDecodeStats stats{};
        HM_CHECK(batch_decode_greedy_exact(model, pp, tok, drows.data(), n, 1, nullptr,
                                           std::chrono::steady_clock::time_point::max(),
                                           out.data(), stats, err) == HM_OCR_OK);
        uint64_t sum_steps = 0u;
        uint64_t max_steps = 0u;
        for (size_t r = 0; r < n; ++r) {
            HM_CHECK(out[r].tokens == ref_tokens[r]);
            HM_CHECK(out[r].hit_eos == ref_stats[r].hit_eos);
            HM_CHECK(out[r].hit_max_tokens == ref_stats[r].hit_max_tokens);
            HM_CHECK(out[r].forward_steps == ref_stats[r].verify_steps);
            HM_CHECK(kv_equal(*kv_ref[r], *kv_batch[r]));
            sum_steps += out[r].forward_steps;
            max_steps = std::max(max_steps, static_cast<uint64_t>(out[r].forward_steps));
        }
        HM_CHECK(max_steps > 0u && sum_steps > max_steps);
        const uint64_t per_fwd = expected_weight_bytes(model, pp);
        HM_CHECK(stats.weight_source_bytes_per_forward == per_fwd);
        HM_CHECK(stats.batch_forward_steps == max_steps);
        HM_CHECK(stats.row_forward_steps == sum_steps);
        HM_CHECK(stats.batched_weight_bytes_read < stats.baseline_weight_bytes_read);
    }

    // Decode starting from empty KV caches uses the prefill order on its first step.
    {
        auto k_ref = make_empty_kv(model, 16u);
        auto k_batch = make_empty_kv(model, 16u);
        LlmWorkspace ws;
        std::vector<int32_t> ref_tokens;
        SpeculativeStats ref_stats{};
        HM_CHECK(decode_greedy_exact(model, nullptr, tok, *k_ref, ws, HM_OCR_TASK_OCR, 15, -1, 3u,
                                     false, 0, {}, 1, nullptr, ref_tokens, ref_stats, err) ==
                 HM_OCR_OK);
        CropBatchDecodeRow row = {72u, 1u, k_batch.get(), 15, -1, 3u};
        CropBatchDecodeResult out{};
        CropBatchDecodeStats stats{};
        HM_CHECK(batch_decode_greedy_exact(model, nullptr, tok, &row, 1, 1, nullptr,
                                           std::chrono::steady_clock::time_point::max(), &out,
                                           stats, err) == HM_OCR_OK);
        HM_CHECK(out.tokens == ref_tokens);
        HM_CHECK(out.hit_eos == ref_stats.hit_eos);
        HM_CHECK(out.hit_max_tokens == ref_stats.hit_max_tokens);
        HM_CHECK(out.forward_steps == ref_stats.verify_steps);
        HM_CHECK(kv_equal(*k_ref, *k_batch));
    }
    fs::remove_all(dir);
    std::printf("[PASS] test_batch_decode_fine_grained_kv_positions\n");
}

void test_batch_request_cancel_and_timeout() {
    const fs::path dir = build_synth_model(SynthKind::Dense);
    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    HM_CHECK(model.load(dir.string(), false, err) == HM_OCR_OK);
    HM_CHECK(tok.load((dir / "tokenizer.json").string(), err) == HM_OCR_OK);
    const CropSet crops = make_crop_set({{8u, 8u}, {8u, 8u}},
                                       {HM_OCR_TASK_OCR, HM_OCR_TASK_OCR}, {4u, 4u},
                                       {0u, 0u});
    CropBatchEngineView view{};
    view.model = &model;
    view.tokenizer = &tok;
    view.min_pixels = model.config().min_pixels;
    view.max_pixels = model.config().max_pixels;
    view.max_new_tokens = 6u;
    view.worker_slots = 2u;
    view.threads_per_worker = 1u;
    const std::vector<std::vector<uint32_t>> groups = {{0u, 1u}};

    {
        std::atomic<bool> cancel{true};
        std::vector<CropBatchResultItem> items(1);
        items[0].text = "stale";
        items[0].tokens = {1, 2};
        CropBatchRequestStats stats{};
        HM_CHECK(run_crop_batch_greedy(view, 811u, crops.crops.data(), 2u, nullptr, groups,
                                       std::chrono::steady_clock::now() + std::chrono::seconds(10),
                                       &cancel, items, err, &stats) == HM_OCR_ERR_CANCELLED);
        HM_CHECK(items.empty());
        HM_CHECK(stats.batch_groups == 0u && stats.batch_forward_steps == 0u &&
                 stats.batched_weight_bytes_read == 0u);
    }
    {
        std::vector<CropBatchResultItem> items(1);
        items[0].text = "stale";
        CropBatchRequestStats stats{};
        const auto past = std::chrono::steady_clock::now() - std::chrono::seconds(1);
        HM_CHECK(run_crop_batch_greedy(view, 812u, crops.crops.data(), 2u, nullptr, groups, past,
                                       nullptr, items, err, &stats) == HM_OCR_ERR_TIMEOUT);
        HM_CHECK(items.empty());
        HM_CHECK(stats.batch_groups == 0u && stats.batch_forward_steps == 0u);
    }
    {
        std::vector<CropBatchResultItem> items;
        CropBatchRequestStats stats{};
        HM_CHECK(run_crop_batch_greedy(view, 813u, crops.crops.data(), 2u, nullptr, groups,
                                       std::chrono::steady_clock::now() + std::chrono::seconds(10),
                                       nullptr, items, err, &stats) == HM_OCR_OK);
        HM_CHECK(items.size() == 2u);
        HM_CHECK(stats.batch_groups == 1u && stats.batch_forward_steps > 0u);
        for (auto &it : items) {
            if (!it.text.empty()) ::explicit_bzero(it.text.data(), it.text.size());
            if (!it.tokens.empty()) {
                ::explicit_bzero(it.tokens.data(), it.tokens.size() * sizeof(int32_t));
            }
        }
    }
    fs::remove_all(dir);
    std::printf("[PASS] test_batch_request_cancel_and_timeout\n");
}

} // namespace

int main() {
    test_batch_forward_parity_and_bytes();
    test_batch_decode_parity_distinct_eos();
    test_batch_decode_rejections_cancel_timeout();
    test_full_request_equivalence_and_bytes();
    test_dense_full_request_differential();
    test_full_request_cancel_and_purge();
    test_production_tile_batch_forward_parity();
    test_batch_decode_fine_grained_kv_positions();
    test_batch_request_cancel_and_timeout();
    std::printf("ALL crop_batch tests passed.\n");
    return 0;
}
