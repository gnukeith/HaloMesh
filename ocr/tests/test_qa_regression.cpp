// Standalone offline synthetic regression tests for Wave 17 CPU OCR candidate:
// 1. 0-ULP batch vs serial attn_scale parity for head_dim=24 (1.0f/sqrtf vs (float)(1.0/sqrt))
// 2. Shared-weight DRAM pacing under batch decode (no gsz-times over-sleep)
// 3. Batch decode activation under default/single-worker configs (dp_workers=0/1)
// 4. C ABI contracts: hm_ocr_set_pacing(<=0), is_rectified>1 fail-closed,
//    hm_ocr_readiness fail-closed without native layout, concurrent purge/close.
#include "crop_batch.hpp"
#include "crop_plan.hpp"
#include "halomesh_ocr.h"
#include "kernels.hpp"
#include "llm.hpp"
#include "model.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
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
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace hm::ocr;

int g_failed = 0;

bool qa_check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "QA FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
    return cond;
}

#define QA_CHECK(expr) qa_check((expr), #expr, __LINE__)

struct TempDir {
    fs::path path;
    explicit TempDir(const char *tag) {
        static std::atomic<uint64_t> seq{0};
        path = fs::temp_directory_path() /
               ("hm_ocr_qa_reg_" + std::string(tag) + "_" + std::to_string(::getpid()) + "_" +
                std::to_string(seq.fetch_add(1u)));
        fs::remove_all(path);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text_file(const fs::path &p, const std::string &s) {
    std::ofstream out(p, std::ios::binary);
    QA_CHECK(out.good());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
    QA_CHECK(out.good());
}

struct SynthSpec {
    uint32_t hidden;
    uint32_t intermediate;
    uint32_t heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t vocab;
    uint32_t mrope_t;
    uint32_t mrope_h;
    uint32_t mrope_w;
    bool self_loop_chain;
};

void build_synth_model_dir(const fs::path &dir, const SynthSpec &sh) {
    const uint64_t LQ = static_cast<uint64_t>(sh.heads) * sh.head_dim;
    const uint64_t LKV = static_cast<uint64_t>(sh.kv_heads) * sh.head_dim;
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
    write_text_file(dir / "config.json", cfg_json.str());
    write_text_file(dir / "preprocessor_config.json", R"({
        "min_pixels": 16,
        "max_pixels": 256,
        "patch_size": 2,
        "merge_size": 2,
        "temporal_patch_size": 1,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    })");
    write_text_file(dir / "tokenizer.json", R"({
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

    struct TensorDef {
        std::string name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> vals;
    };
    std::vector<TensorDef> ts;
    auto make_t = [&](const std::string &name, std::vector<uint64_t> shape) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        ts.push_back({name, std::move(shape), std::vector<uint16_t>(static_cast<size_t>(n), 0u)});
        return ts.size() - 1u;
    };
    auto add_const = [&](const std::string &name, std::vector<uint64_t> shape, float v) {
        const size_t idx = make_t(name, std::move(shape));
        std::fill(ts[idx].vals.begin(), ts[idx].vals.end(), kernels::f32_to_bf16(v));
    };
    auto add_pattern = [&](const std::string &name, std::vector<uint64_t> shape, uint32_t seed,
                           float scale) {
        const size_t idx = make_t(name, std::move(shape));
        auto &vals = ts[idx].vals;
        uint32_t st = seed;
        for (size_t i = 0; i < vals.size(); ++i) {
            st = st * 1664525u + 1013904223u;
            const int signed_q = static_cast<int>((st >> 24) & 0xFFu) - 128;
            vals[i] = kernels::f32_to_bf16(scale * static_cast<float>(signed_q) / 128.0f);
        }
    };

    if (sh.self_loop_chain) {
        add_const("visual.vision_model.embeddings.patch_embedding.weight", {8, 3, 2, 2}, 0.0f);
        add_const("visual.vision_model.embeddings.position_embedding.weight", {4, 8}, 0.0f);
        add_const("visual.vision_model.encoder.layers.0.self_attn.q_proj.weight", {8, 8}, 0.0f);
        add_const("visual.vision_model.encoder.layers.0.self_attn.k_proj.weight", {8, 8}, 0.0f);
        add_const("visual.vision_model.encoder.layers.0.self_attn.v_proj.weight", {8, 8}, 0.0f);
        add_const("visual.vision_model.encoder.layers.0.self_attn.out_proj.weight", {8, 8}, 0.0f);
        add_const("visual.vision_model.encoder.layers.0.mlp.fc1.weight", {16, 8}, 0.0f);
        add_const("visual.vision_model.encoder.layers.0.mlp.fc2.weight", {8, 16}, 0.0f);
        add_const("visual.vision_model.head.attention.in_proj_weight", {24, 8}, 0.0f);
        add_const("visual.vision_model.head.attention.out_proj.weight", {8, 8}, 0.0f);
        add_const("visual.vision_model.head.mlp.fc1.weight", {16, 8}, 0.0f);
        add_const("visual.vision_model.head.mlp.fc2.weight", {8, 16}, 0.0f);
        add_const("mlp_AR.linear_1.weight", {32, 32}, 0.0f);
        add_const("mlp_AR.linear_2.weight", {sh.hidden, 32}, 0.0f);
    } else {
        add_pattern("visual.vision_model.embeddings.patch_embedding.weight", {8, 3, 2, 2}, 1u, 0.2f);
        add_pattern("visual.vision_model.embeddings.position_embedding.weight", {4, 8}, 2u, 0.2f);
        add_pattern("visual.vision_model.encoder.layers.0.self_attn.q_proj.weight", {8, 8}, 3u, 0.2f);
        add_pattern("visual.vision_model.encoder.layers.0.self_attn.k_proj.weight", {8, 8}, 4u, 0.2f);
        add_pattern("visual.vision_model.encoder.layers.0.self_attn.v_proj.weight", {8, 8}, 5u, 0.2f);
        add_pattern("visual.vision_model.encoder.layers.0.self_attn.out_proj.weight", {8, 8}, 6u, 0.2f);
        add_pattern("visual.vision_model.encoder.layers.0.mlp.fc1.weight", {16, 8}, 7u, 0.2f);
        add_pattern("visual.vision_model.encoder.layers.0.mlp.fc2.weight", {8, 16}, 8u, 0.2f);
        add_pattern("visual.vision_model.head.attention.in_proj_weight", {24, 8}, 9u, 0.2f);
        add_pattern("visual.vision_model.head.attention.out_proj.weight", {8, 8}, 10u, 0.2f);
        add_pattern("visual.vision_model.head.mlp.fc1.weight", {16, 8}, 11u, 0.2f);
        add_pattern("visual.vision_model.head.mlp.fc2.weight", {8, 16}, 12u, 0.2f);
        add_pattern("mlp_AR.linear_1.weight", {32, 32}, 13u, 0.2f);
        add_pattern("mlp_AR.linear_2.weight", {sh.hidden, 32}, 14u, 0.2f);
    }

    add_const("visual.vision_model.embeddings.patch_embedding.bias", {8}, 0.0f);
    add_const("visual.vision_model.embeddings.packing_position_embedding.weight", {16, 8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm1.weight", {8}, 1.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm1.bias", {8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm2.weight", {8}, 1.0f);
    add_const("visual.vision_model.encoder.layers.0.layer_norm2.bias", {8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.q_proj.bias", {8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.k_proj.bias", {8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.v_proj.bias", {8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.self_attn.out_proj.bias", {8}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.mlp.fc1.bias", {16}, 0.0f);
    add_const("visual.vision_model.encoder.layers.0.mlp.fc2.bias", {8}, 0.0f);
    add_const("visual.vision_model.post_layernorm.weight", {8}, 1.0f);
    add_const("visual.vision_model.post_layernorm.bias", {8}, 0.0f);
    add_const("visual.vision_model.head.probe", {1, 1, 8}, 0.0f);
    add_const("visual.vision_model.head.layernorm.weight", {8}, 1.0f);
    add_const("visual.vision_model.head.layernorm.bias", {8}, 0.0f);
    add_const("visual.vision_model.head.attention.in_proj_bias", {24}, 0.0f);
    add_const("visual.vision_model.head.attention.out_proj.bias", {8}, 0.0f);
    add_const("visual.vision_model.head.mlp.fc1.bias", {16}, 0.0f);
    add_const("visual.vision_model.head.mlp.fc2.bias", {8}, 0.0f);
    add_const("mlp_AR.pre_norm.weight", {8}, 1.0f);
    add_const("mlp_AR.pre_norm.bias", {8}, 0.0f);
    add_const("mlp_AR.linear_1.bias", {32}, 0.0f);
    add_const("mlp_AR.linear_2.bias", {sh.hidden}, 0.0f);

    if (sh.self_loop_chain) {
        const size_t eidx = make_t("model.embed_tokens.weight", {sh.vocab, sh.hidden});
        for (size_t t = 0; t < sh.vocab; ++t) {
            ts[eidx].vals[t * sh.hidden + 5u] = kernels::f32_to_bf16(1.0f);
        }
        const size_t lidx = make_t("lm_head.weight", {sh.vocab, sh.hidden});
        ts[lidx].vals[21u * sh.hidden + 5u] = kernels::f32_to_bf16(1.0f);
        add_const("model.layers.0.self_attn.q_proj.weight", {LQ, sh.hidden}, 0.0f);
        add_const("model.layers.0.self_attn.k_proj.weight", {LKV, sh.hidden}, 0.0f);
        add_const("model.layers.0.self_attn.v_proj.weight", {LKV, sh.hidden}, 0.0f);
        add_const("model.layers.0.self_attn.o_proj.weight", {sh.hidden, LQ}, 0.0f);
        add_const("model.layers.0.mlp.gate_proj.weight", {sh.intermediate, sh.hidden}, 0.0f);
        add_const("model.layers.0.mlp.up_proj.weight", {sh.intermediate, sh.hidden}, 0.0f);
        add_const("model.layers.0.mlp.down_proj.weight", {sh.hidden, sh.intermediate}, 0.0f);
    } else {
        // High-contrast weights so QK^T attention logits are sensitive to 1-ULP attn_scale drift.
        add_pattern("model.embed_tokens.weight", {sh.vocab, sh.hidden}, 101u, 1.5f);
        add_pattern("lm_head.weight", {sh.vocab, sh.hidden}, 102u, 1.2f);
        add_pattern("model.layers.0.self_attn.q_proj.weight", {LQ, sh.hidden}, 103u, 0.8f);
        add_pattern("model.layers.0.self_attn.k_proj.weight", {LKV, sh.hidden}, 104u, 0.8f);
        add_pattern("model.layers.0.self_attn.v_proj.weight", {LKV, sh.hidden}, 105u, 0.9f);
        add_pattern("model.layers.0.self_attn.o_proj.weight", {sh.hidden, LQ}, 106u, 0.9f);
        add_pattern("model.layers.0.mlp.gate_proj.weight", {sh.intermediate, sh.hidden}, 107u, 0.3f);
        add_pattern("model.layers.0.mlp.up_proj.weight", {sh.intermediate, sh.hidden}, 108u, 0.3f);
        add_pattern("model.layers.0.mlp.down_proj.weight", {sh.hidden, sh.intermediate}, 109u, 0.3f);
    }
    add_const("model.norm.weight", {sh.hidden}, 1.0f);
    add_const("model.layers.0.input_layernorm.weight", {sh.hidden}, 1.0f);
    add_const("model.layers.0.post_attention_layernorm.weight", {sh.hidden}, 1.0f);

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
    while ((hstr.size() % 8u) != 0u) hstr.push_back(' ');
    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    QA_CHECK(out.good());
    const uint64_t hlen = hstr.size();
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<const char *>(lb), 8);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto &t : ts) {
        out.write(reinterpret_cast<const char *>(t.vals.data()),
                  static_cast<std::streamsize>(t.vals.size() * 2u));
    }
    QA_CHECK(out.good());
}

// 1. Regression: batch vs serial 0-ULP parity for head_dim=24 where
//    1.0f / sqrtf(24.0f) differs by 1 ULP from (float)(1.0 / sqrt(24.0)).
void test_batch_serial_attn_scale_hd24_parity() {
    TempDir tmp("hd24");
    const SynthSpec spec{48u, 64u, 2u, 1u, 24u, 32u, 2u, 5u, 5u, false};
    build_synth_model_dir(tmp.path, spec);

    RecognitionModel model;
    std::string err;
    if (!QA_CHECK(model.load(tmp.path.string(), false, err) == HM_OCR_OK)) return;
    const auto &c = model.config();
    QA_CHECK(c.head_dim == 24u);

    PackedLlmWeights packed;
    packed.build(model);

    const std::vector<int32_t> prompt = {3, 4, 5, 6, 7, 15, 16, 17};
    const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;

    for (bool use_packed : {false, true}) {
        const PackedLlmWeights *pp = use_packed ? &packed : nullptr;
        auto make_kv = [&]() {
            auto kv = std::make_unique<KvCache>();
            QA_CHECK(kv->init(c.num_hidden_layers, 32u, kv_dim));
            std::vector<float> emb;
            QA_CHECK(gather_input_embeddings(model, prompt.data(),
                                             static_cast<uint32_t>(prompt.size()), nullptr, 0, emb,
                                             err) == HM_OCR_OK);
            std::vector<int32_t> pos(prompt.size());
            for (size_t i = 0; i < prompt.size(); ++i) pos[i] = static_cast<int32_t>(i);
            LlmWorkspace ws;
            std::vector<float> logits;
            QA_CHECK(run_llm_forward(model, pp, *kv, ws, emb.data(),
                                     static_cast<uint32_t>(prompt.size()), pos.data(), pos.data(),
                                     pos.data(), 1, 1, nullptr, logits, err) == HM_OCR_OK);
            return kv;
        };

        auto kv_ref = make_kv();
        auto kv_batch = make_kv();

        // Check multiple decode query tokens so 1-ULP attn_scale divergence is guaranteed to surface.
        bool any_mismatch = false;
        for (int32_t tok : {15, 16, 19, 20, 22, 23}) {
            std::vector<float> row_emb;
            QA_CHECK(gather_input_embeddings(model, &tok, 1, nullptr, 0, row_emb, err) == HM_OCR_OK);
            int32_t p = static_cast<int32_t>(kv_ref->seq_len());

            LlmWorkspace ws;
            std::vector<float> ref_logits;
            QA_CHECK(run_llm_forward(model, pp, *kv_ref, ws, row_emb.data(), 1, &p, &p, &p, 1, 1,
                                     nullptr, ref_logits, err) == HM_OCR_OK);

            CropBatchForwardRow frow{42u, 1u, kv_batch.get(), row_emb.data(), p, p, p};
            std::vector<float> batch_logits;
            CropBatchForwardStats stats{};
            QA_CHECK(run_llm_batch_forward(model, pp, &frow, 1, 1, nullptr, batch_logits, stats,
                                           err) == HM_OCR_OK);
            if (batch_logits.size() != ref_logits.size() ||
                std::memcmp(batch_logits.data(), ref_logits.data(),
                            ref_logits.size() * sizeof(float)) != 0) {
                any_mismatch = true;
            }
        }
        QA_CHECK(!any_mismatch);
    }
    std::printf("[DONE] test_batch_serial_attn_scale_hd24_parity\n");
}

// 2. Regression: run_crop_batch_greedy DRAM pacing must charge shared batch
//    weight sweeps (batch_forward_steps), not gsz * per-crop forward_steps, AND
//    hm_ocr_recognize_crops with HM_OCR_FLAG_BATCH_DECODE + default dp_workers=0
//    must actually batch crops rather than capping batch size to 1.
void test_batch_decode_pacing_and_default_single_worker_activation() {
    TempDir tmp("batch_pacing");
    const SynthSpec spec{8u, 16u, 2u, 1u, 8u, 32u, 1u, 1u, 2u, true};
    build_synth_model_dir(tmp.path, spec);

    RecognitionModel model;
    Tokenizer tok;
    std::string err;
    if (!QA_CHECK(model.load(tmp.path.string(), false, err) == HM_OCR_OK)) return;
    if (!QA_CHECK(tok.load((tmp.path / "tokenizer.json").string(), err) == HM_OCR_OK)) return;

    const auto &mc = model.config();
    const double decode_step_bytes =
        static_cast<double>(mc.num_hidden_layers) *
            (2.0 * mc.num_attention_heads * mc.head_dim * mc.hidden_size +
             2.0 * mc.num_key_value_heads * mc.head_dim * mc.hidden_size +
             3.0 * mc.intermediate_size * mc.hidden_size) *
            2.0 +
        static_cast<double>(mc.vocab_size) * mc.hidden_size * 2.0;
    const double payload_bytes = static_cast<double>(model.info().payload_bytes);

    constexpr size_t n_crops = 4;
    constexpr uint32_t max_new = 40; // 39 decode forward steps in self-loop chain
    const double shared_bytes =
        n_crops * payload_bytes + static_cast<double>(max_new - 1u) * decode_step_bytes;
    const double unbatched_bytes =
        n_crops * payload_bytes +
        static_cast<double>(n_crops * (max_new - 1u)) * decode_step_bytes;
    QA_CHECK(unbatched_bytes > shared_bytes * 2.5);

    // Calibrate dram_cap_gbps so shared-weight pacing sleeps ~50 ms while
    // unbatched / per-crop over-pacing sleeps > 150 ms.
    const float cap_gbps = static_cast<float>(shared_bytes / (0.050 * 1e9));

    std::vector<uint8_t> rgb(4u * 4u * 3u, 128u);
    std::vector<hm_ocr_crop_input_t> crops(n_crops);
    for (size_t i = 0; i < n_crops; ++i) {
        crops[i].struct_size = sizeof(hm_ocr_crop_input_t);
        crops[i].task = HM_OCR_TASK_OCR;
        crops[i].format = HM_OCR_PIXFMT_RGB8;
        crops[i].data = rgb.data();
        crops[i].data_len = rgb.size();
        crops[i].width = 4u;
        crops[i].height = 4u;
        crops[i].max_new_tokens = max_new;
    }

    // (a) Direct run_crop_batch_greedy: single group of 4 crops with DRAM pacing.
    {
        CropBatchEngineView view{};
        view.model = &model;
        view.tokenizer = &tok;
        view.min_pixels = mc.min_pixels;
        view.max_pixels = mc.max_pixels;
        view.max_new_tokens = max_new;
        view.worker_slots = 1u;
        view.threads_per_worker = 1u;
        view.dram_cap_gbps = cap_gbps;

        std::vector<CropBatchResultItem> items;
        CropBatchRequestStats stats{};
        const auto t0 = std::chrono::steady_clock::now();
        const hm_ocr_status_t st = run_crop_batch_greedy(
            view, 901u, crops.data(), n_crops, nullptr, {{0u, 1u, 2u, 3u}},
            t0 + std::chrono::seconds(5), nullptr, items, err, &stats);
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        QA_CHECK(st == HM_OCR_OK);
        QA_CHECK(stats.batch_groups == 1u);
        QA_CHECK(stats.batch_forward_steps == max_new - 1u);
        QA_CHECK(stats.row_forward_steps == n_crops * (max_new - 1u));
        if (elapsed_ms >= 130.0) {
            std::fprintf(stderr, "batch pacing over-slept: %.1f ms (expected ~50 ms)\n",
                         elapsed_ms);
            QA_CHECK(false);
        }
    }

    // (b) Public C ABI: dp_workers=0 (defaults to 1 worker) + HM_OCR_FLAG_BATCH_DECODE
    //     must still form a multi-crop batch up to max_in_flight_crops (=4), not cap to 1.
    {
        hm_ocr_config_t cfg{};
        cfg.abi_version = HM_OCR_ABI_VERSION;
        cfg.struct_size = sizeof(cfg);
        cfg.recognition_model_dir = tmp.path.c_str();
        cfg.dp_workers = 0u; // default single worker
        cfg.threads_per_worker = 1u;
        cfg.max_in_flight_crops = 0u; // defaults to 4
        cfg.max_new_tokens = max_new;
        cfg.flags = HM_OCR_FLAG_PACK_N32 | HM_OCR_FLAG_BATCH_DECODE;
        cfg.dram_cap_gbps = cap_gbps;

        char c_err[256]{};
        hm_ocr_engine_t *eng = nullptr;
        if (QA_CHECK(hm_ocr_open(&cfg, &eng, c_err, sizeof(c_err)) == HM_OCR_OK &&
                     eng != nullptr)) {
            hm_ocr_result_t *res = nullptr;
            const auto t0 = std::chrono::steady_clock::now();
            const hm_ocr_status_t st = hm_ocr_recognize_crops(
                eng, 902u, crops.data(), n_crops, 5000u, &res, c_err, sizeof(c_err));
            const double elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();
            QA_CHECK(st == HM_OCR_OK && res != nullptr);
            if (res) {
                QA_CHECK(hm_ocr_result_count(res) == n_crops);
                hm_ocr_result_free(res);
            }
            if (elapsed_ms >= 130.0) {
                std::fprintf(stderr,
                             "dp_workers=0 batch decode silently unbatched (elapsed=%.1f ms)\n",
                             elapsed_ms);
                QA_CHECK(false);
            }
            hm_ocr_close(eng);
        }
    }

    std::printf("[DONE] test_batch_decode_pacing_and_default_single_worker_activation\n");
}

// 3. Regression: C ABI contracts (hm_ocr_set_pacing <= 0, is_rectified > 1 fail-closed,
//    hm_ocr_readiness fail-closed without native layout, concurrent purge/close).
struct BadRectLayoutCtx {
    hm_ocr_layout_region_t region{};
    uint8_t pixel_buf[4 * 4 * 3]{};
    std::atomic<int> release_calls{0};
    std::atomic<int> purge_calls{0};
};

hm_ocr_status_t bad_rect_detect(void *ctx, uint64_t, const uint8_t *, uint32_t, uint32_t,
                                uint32_t, uint32_t, const hm_ocr_layout_region_t **out_regions,
                                size_t *out_count, void **out_token, char *, size_t) {
    auto *c = static_cast<BadRectLayoutCtx *>(ctx);
    *out_regions = &c->region;
    *out_count = 1u;
    *out_token = c;
    return HM_OCR_OK;
}

void bad_rect_release(void *ctx, void *token) {
    auto *c = static_cast<BadRectLayoutCtx *>(ctx);
    if (token == c) c->release_calls.fetch_add(1);
}

hm_ocr_status_t bad_rect_purge(void *ctx, uint64_t, char *, size_t) {
    auto *c = static_cast<BadRectLayoutCtx *>(ctx);
    c->purge_calls.fetch_add(1);
    return HM_OCR_OK;
}

void test_c_abi_contracts_and_lifetime() {
    TempDir tmp("abi_contracts");
    const SynthSpec spec{8u, 16u, 2u, 1u, 8u, 32u, 1u, 1u, 2u, true};
    build_synth_model_dir(tmp.path, spec);

    BadRectLayoutCtx lctx{};
    lctx.region.reading_order = 0u;
    lctx.region.class_id = 0u;
    lctx.region.suggested_task = HM_OCR_TASK_OCR;
    lctx.region.score = 0.9f;
    lctx.region.bbox_xyxy[0] = 0.0f;
    lctx.region.bbox_xyxy[1] = 0.0f;
    lctx.region.bbox_xyxy[2] = 4.0f;
    lctx.region.bbox_xyxy[3] = 4.0f;
    lctx.region.is_rectified = 2u; // Invalid boolean flag (> 1): must fail closed.
    lctx.region.rectified_rgb = lctx.pixel_buf;
    lctx.region.rectified_width = 4u;
    lctx.region.rectified_height = 4u;
    lctx.region.rectified_stride = 12u;

    hm_ocr_layout_vtable_t vtable{};
    vtable.abi_version = HM_OCR_ABI_VERSION;
    vtable.struct_size = sizeof(vtable);
    vtable.ctx = &lctx;
    vtable.detect_page = &bad_rect_detect;
    vtable.release_regions = &bad_rect_release;
    vtable.purge_owner = &bad_rect_purge;

    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = tmp.path.c_str();
    cfg.dp_workers = 2u;
    cfg.threads_per_worker = 1u;
    cfg.max_new_tokens = 4u;
    cfg.layout = &vtable;

    char err[256]{};
    hm_ocr_engine_t *eng = nullptr;
    // Reject threads_per_worker > 256 fail-closed on both open entry points
    // (before touching the layout directory on hm_ocr_open_native).
    {
        hm_ocr_config_t bad = cfg;
        bad.threads_per_worker = 257u;
        QA_CHECK(hm_ocr_open(&bad, &eng, err, sizeof(err)) == HM_OCR_ERR_INVALID);
        QA_CHECK(eng == nullptr);
        bad.layout = nullptr;
        QA_CHECK(hm_ocr_open_native(&bad, "/nonexistent-layout-dir", &eng, err, sizeof(err)) ==
                 HM_OCR_ERR_INVALID);
        QA_CHECK(eng == nullptr);
        QA_CHECK(std::strstr(err, "256") != nullptr);
    }
    if (!QA_CHECK(hm_ocr_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_OK && eng != nullptr)) return;

    // (a) hm_ocr_readiness must fail closed on non-native vtable / synthetic model.
    hm_ocr_readiness_t proof{};
    proof.recognition_ready = 99u;
    QA_CHECK(hm_ocr_readiness(eng, &proof, err, sizeof(err)) == HM_OCR_ERR_LAYOUT);
    QA_CHECK(proof.recognition_ready == 0u && proof.layout_attached == 0u &&
             proof.layout_ready == 0u);

    // (b) hm_ocr_set_pacing fails closed on negative and non-finite dram_cap_gbps,
    //     and disables pacing at 0.0f.
    QA_CHECK(hm_ocr_set_pacing(eng, 10.0f, 1u) == HM_OCR_OK);
    QA_CHECK(hm_ocr_set_pacing(eng, 0.0f, 0u) == HM_OCR_OK);
    QA_CHECK(hm_ocr_set_pacing(eng, -1.0f, 0u) == HM_OCR_ERR_INVALID);
    QA_CHECK(hm_ocr_set_pacing(eng, std::numeric_limits<float>::quiet_NaN(), 0u) ==
             HM_OCR_ERR_INVALID);
    QA_CHECK(hm_ocr_set_pacing(eng, std::numeric_limits<float>::infinity(), 0u) ==
             HM_OCR_ERR_INVALID);

    // (c) hm_ocr_parse_page must reject is_rectified > 1 and still release regions token.
    std::vector<uint8_t> page(4u * 4u * 3u, 200u);
    hm_ocr_crop_input_t pin{};
    pin.struct_size = sizeof(pin);
    pin.task = HM_OCR_TASK_OCR;
    pin.format = HM_OCR_PIXFMT_RGB8;
    pin.data = page.data();
    pin.data_len = page.size();
    pin.width = 4u;
    pin.height = 4u;
    hm_ocr_result_t *res = nullptr;
    const auto pst = hm_ocr_parse_page(eng, 101u, &pin, 5000u, &res, err, sizeof(err));
    QA_CHECK(pst == HM_OCR_ERR_LAYOUT);
    if (res) hm_ocr_result_free(res);
    QA_CHECK(res == nullptr);
    QA_CHECK(lctx.release_calls.load() == 1);

    // (d) Concurrent crop work + owner purge + clean shutdown under ASan/UBSan.
    std::atomic<bool> stop{false};
    std::thread worker([&]() {
        char werr[128]{};
        for (int iter = 0; iter < 12 && !stop.load(); ++iter) {
            hm_ocr_result_t *r = nullptr;
            const auto st = hm_ocr_recognize_crops(eng, 202u, &pin, 1u, 5000u, &r, werr, sizeof(werr));
            if (st == HM_OCR_OK) {
                QA_CHECK(r != nullptr);
                hm_ocr_result_free(r);
            } else {
                QA_CHECK(r == nullptr);
                QA_CHECK(st == HM_OCR_ERR_CANCELLED || st == HM_OCR_ERR_BUSY);
            }
        }
    });
    for (int p = 0; p < 4; ++p) {
        QA_CHECK(hm_ocr_purge_owner(eng, 202u, err, sizeof(err)) == HM_OCR_OK);
    }
    stop.store(true);
    worker.join();
    QA_CHECK(lctx.purge_calls.load() >= 4);

    hm_ocr_close(eng);
    std::printf("[DONE] test_c_abi_contracts_and_lifetime\n");
}

} // namespace

int main() {
    test_batch_serial_attn_scale_hd24_parity();
    test_batch_decode_pacing_and_default_single_worker_activation();
    test_c_abi_contracts_and_lifetime();
    if (g_failed != 0) {
        std::fprintf(stderr, "%d QA OCR regression checks failed\n", g_failed);
        return 1;
    }
    std::printf("ALL QA OCR regression tests passed.\n");
    return 0;
}
