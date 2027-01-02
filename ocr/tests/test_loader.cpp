#include "halomesh_ocr.h"
#include "model.hpp"
#include "test_common.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct SynthTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    std::vector<uint16_t> bf16_values;
};

void write_file_str(const fs::path &p, const std::string &s) {
    std::ofstream out(p, std::ios::binary);
    HM_CHECK(out.good());
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
    HM_CHECK(out.good());
}

void write_safetensors(const fs::path &p, const std::vector<SynthTensor> &tensors,
                       bool overlap = false, bool duplicate_key = false) {
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto &t = tensors[i];
        uint64_t nbytes = static_cast<uint64_t>(t.bf16_values.size()) * 2u;
        uint64_t begin = off;
        if (overlap && i > 0 && begin >= 2) begin -= 2;
        uint64_t end = begin + nbytes;
        hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
        if (duplicate_key && i == 0) {
            hdr << ",\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
            for (size_t d = 0; d < t.shape.size(); ++d) {
                if (d) hdr << ",";
                hdr << t.shape[d];
            }
            hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
        }
        off = end;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    // Pad header length to a multiple of 8 so 8 + hlen is aligned for BF16.
    while ((hstr.size() % 8) != 0) hstr.push_back(' ');

    std::ofstream out(p, std::ios::binary);
    HM_CHECK(out.good());
    uint64_t hlen = hstr.size();
    uint8_t lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<uint8_t>((hlen >> (8 * i)) & 0xffu);
    out.write(reinterpret_cast<const char *>(lb), 8);
    out.write(hstr.data(), static_cast<std::streamsize>(hstr.size()));
    for (const auto &t : tensors) {
        out.write(reinterpret_cast<const char *>(t.bf16_values.data()),
                  static_cast<std::streamsize>(t.bf16_values.size() * 2u));
    }
    HM_CHECK(out.good());
}

std::vector<SynthTensor> build_tiny_vl_tensors() {
    // Tiny valid PaddleOCR-VL schema: vis_h=8 (2 heads, hd=4), vis_i=16, vis_l=1, patch=2,
    // image=4 (2x2 pos grid), merge=2 (ar_in=32), llm_h=8, llm_i=16, llm_l=1, q=2, kv=1, hd=8,
    // vocab=64, pack_rows=16.
    std::vector<SynthTensor> ts;
    uint16_t seed = 0x3f80u;
    auto add = [&](const std::string &name, std::vector<uint64_t> shape) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        SynthTensor st;
        st.name = name;
        st.dtype = "BF16";
        st.shape = std::move(shape);
        st.bf16_values.resize(static_cast<size_t>(n));
        for (uint64_t i = 0; i < n; ++i) {
            st.bf16_values[static_cast<size_t>(i)] = static_cast<uint16_t>(seed + (i & 0x7fu));
        }
        seed = static_cast<uint16_t>(seed + 1u);
        ts.push_back(std::move(st));
    };

    add("visual.vision_model.embeddings.patch_embedding.weight", {8, 3, 2, 2});
    add("visual.vision_model.embeddings.patch_embedding.bias", {8});
    add("visual.vision_model.embeddings.position_embedding.weight", {4, 8});
    add("visual.vision_model.embeddings.packing_position_embedding.weight", {16, 8});
    add("visual.vision_model.encoder.layers.0.layer_norm1.weight", {8});
    add("visual.vision_model.encoder.layers.0.layer_norm1.bias", {8});
    add("visual.vision_model.encoder.layers.0.layer_norm2.weight", {8});
    add("visual.vision_model.encoder.layers.0.layer_norm2.bias", {8});
    add("visual.vision_model.encoder.layers.0.self_attn.q_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.q_proj.bias", {8});
    add("visual.vision_model.encoder.layers.0.self_attn.k_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.k_proj.bias", {8});
    add("visual.vision_model.encoder.layers.0.self_attn.v_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.v_proj.bias", {8});
    add("visual.vision_model.encoder.layers.0.self_attn.out_proj.weight", {8, 8});
    add("visual.vision_model.encoder.layers.0.self_attn.out_proj.bias", {8});
    add("visual.vision_model.encoder.layers.0.mlp.fc1.weight", {16, 8});
    add("visual.vision_model.encoder.layers.0.mlp.fc1.bias", {16});
    add("visual.vision_model.encoder.layers.0.mlp.fc2.weight", {8, 16});
    add("visual.vision_model.encoder.layers.0.mlp.fc2.bias", {8});
    add("visual.vision_model.post_layernorm.weight", {8});
    add("visual.vision_model.post_layernorm.bias", {8});
    add("visual.vision_model.head.probe", {1, 1, 8});
    add("visual.vision_model.head.layernorm.weight", {8});
    add("visual.vision_model.head.layernorm.bias", {8});
    add("visual.vision_model.head.attention.in_proj_weight", {24, 8});
    add("visual.vision_model.head.attention.in_proj_bias", {24});
    add("visual.vision_model.head.attention.out_proj.weight", {8, 8});
    add("visual.vision_model.head.attention.out_proj.bias", {8});
    add("visual.vision_model.head.mlp.fc1.weight", {16, 8});
    add("visual.vision_model.head.mlp.fc1.bias", {16});
    add("visual.vision_model.head.mlp.fc2.weight", {8, 16});
    add("visual.vision_model.head.mlp.fc2.bias", {8});
    add("mlp_AR.pre_norm.weight", {8});
    add("mlp_AR.pre_norm.bias", {8});
    add("mlp_AR.linear_1.weight", {32, 32});
    add("mlp_AR.linear_1.bias", {32});
    add("mlp_AR.linear_2.weight", {8, 32});
    add("mlp_AR.linear_2.bias", {8});
    add("model.embed_tokens.weight", {64, 8});
    add("lm_head.weight", {64, 8});
    add("model.norm.weight", {8});
    add("model.layers.0.input_layernorm.weight", {8});
    add("model.layers.0.post_attention_layernorm.weight", {8});
    add("model.layers.0.self_attn.q_proj.weight", {16, 8});
    add("model.layers.0.self_attn.k_proj.weight", {8, 8});
    add("model.layers.0.self_attn.v_proj.weight", {8, 8});
    add("model.layers.0.self_attn.o_proj.weight", {8, 16});
    add("model.layers.0.mlp.gate_proj.weight", {16, 8});
    add("model.layers.0.mlp.up_proj.weight", {16, 8});
    add("model.layers.0.mlp.down_proj.weight", {8, 16});
    return ts;
}

void write_tiny_configs(const fs::path &dir) {
    write_file_str(dir / "config.json", R"({
        "model_type": "paddleocr_vl",
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": false,
        "use_bias": false,
        "use_cache": false,
        "hidden_act": "silu",
        "use_3d_rope": true,
        "rope_is_neox_style": true,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 64,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-05,
        "rope_theta": 500000,
        "rope_scaling": { "mrope_section": [1, 1, 2], "type": "default" },
        "pad_token_id": 0,
        "image_token_id": 10,
        "vision_start_token_id": 11,
        "vision_end_token_id": 12,
        "video_token_id": 13,
        "vision_config": {
            "torch_dtype": "bfloat16",
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_channels": 3,
            "image_size": 4,
            "patch_size": 2,
            "spatial_merge_size": 2,
            "layer_norm_eps": 1e-06
        }
    })");
    write_file_str(dir / "preprocessor_config.json", R"({
        "min_pixels": 16,
        "max_pixels": 1024,
        "patch_size": 2,
        "merge_size": 2,
        "temporal_patch_size": 1,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    })");
    write_file_str(dir / "tokenizer.json", R"({
        "version":"1.0",
        "added_tokens":[
            {"id":0,"content":"<unk>","special":true},
            {"id":2,"content":"</s>","special":true}
        ],
        "model":{"type":"BPE","vocab":{"<unk>":0,"</s>":2,"A":3},"merges":[]}
    })");
}

void test_synthetic_and_negative() {
    fs::path tmp = fs::temp_directory_path() / "hm_ocr_test_loader_synth";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    write_tiny_configs(tmp);
    auto tensors = build_tiny_vl_tensors();
    write_safetensors(tmp / "model.safetensors", tensors);

    char err[256];
    hm_ocr_model_info_t info{};
    HM_CHECK(hm_ocr_abi_version() == HM_OCR_ABI_VERSION);
    HM_CHECK(std::strcmp(hm_ocr_status_string(HM_OCR_OK), "ok") == 0);

    hm_ocr_status_t st = hm_ocr_validate_model(tmp.c_str(), &info, err, sizeof(err));
    if (st != HM_OCR_OK) {
        std::cerr << "validate_model failed: " << err << "\n";
        std::abort();
    }
    HM_CHECK(info.total_tensors == tensors.size());
    HM_CHECK(info.bf16_tensors == tensors.size());
    HM_CHECK(info.preserved_tensors == tensors.size());

    // Open via public C API and verify exact byte preservation.
    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = tmp.c_str();
    cfg.dp_workers = 2;
    cfg.threads_per_worker = 1;

    hm_ocr_engine_t *eng = nullptr;
    st = hm_ocr_open(&cfg, &eng, err, sizeof(err));
    HM_CHECK(st == HM_OCR_OK && eng != nullptr);
    hm_ocr_model_info_t info2{};
    HM_CHECK(hm_ocr_model_info(eng, &info2) == HM_OCR_OK);
    HM_CHECK(info2.preserved_tensors == tensors.size());

    // Per-owner purge rejects owner_id == 0 and succeeds on valid owner.
    HM_CHECK(hm_ocr_purge_owner(eng, 0, err, sizeof(err)) == HM_OCR_ERR_INVALID);
    HM_CHECK(hm_ocr_purge_owner(eng, 42, err, sizeof(err)) == HM_OCR_OK);
    HM_CHECK(hm_ocr_set_pacing(eng, 4.87f, 1) == HM_OCR_OK);
    HM_CHECK(hm_ocr_set_pacing(eng, -1.0f, 1) == HM_OCR_ERR_INVALID);
    hm_ocr_close(eng);

    // Direct C++ model check: verify preserved aux tensors match written BF16 values bit-for-bit.
    {
        hm::ocr::RecognitionModel m;
        std::string emsg;
        HM_CHECK(m.load(tmp.string(), false, emsg) == HM_OCR_OK);
        const auto &pack = m.preserved_aux().packing_position_embedding;
        HM_CHECK(pack.data != nullptr && pack.elements == 16 * 8);
        HM_CHECK(std::memcmp(pack.data, tensors[3].bf16_values.data(), 16 * 8 * 2) == 0);
        HM_CHECK(m.preserved_aux().head_probe.data != nullptr);
        HM_CHECK(m.preserved_aux().head_mlp_fc2_b.data != nullptr);
    }

    // Negative 1: wrong ABI / struct_size.
    hm_ocr_config_t bad_cfg = cfg;
    bad_cfg.struct_size = 4;
    HM_CHECK(hm_ocr_open(&bad_cfg, &eng, err, sizeof(err)) == HM_OCR_ERR_INVALID);

    // Negative 2: non-BF16 dtype rejected.
    {
        auto bad_t = tensors;
        bad_t[0].dtype = "F16";
        write_safetensors(tmp / "model.safetensors", bad_t);
        HM_CHECK(hm_ocr_validate_model(tmp.c_str(), &info, err, sizeof(err)) == HM_OCR_ERR_WEIGHTS);
    }
    // Negative 3: overlapping offsets rejected.
    {
        write_safetensors(tmp / "model.safetensors", tensors, /*overlap=*/true);
        HM_CHECK(hm_ocr_validate_model(tmp.c_str(), &info, err, sizeof(err)) == HM_OCR_ERR_WEIGHTS);
    }
    // Negative 4: duplicate JSON key rejected.
    {
        write_safetensors(tmp / "model.safetensors", tensors, false, /*duplicate_key=*/true);
        HM_CHECK(hm_ocr_validate_model(tmp.c_str(), &info, err, sizeof(err)) == HM_OCR_ERR_WEIGHTS);
    }
    // Negative 5: missing tensor rejected.
    {
        auto missing = tensors;
        missing.pop_back();
        write_safetensors(tmp / "model.safetensors", missing);
        HM_CHECK(hm_ocr_validate_model(tmp.c_str(), &info, err, sizeof(err)) == HM_OCR_ERR_WEIGHTS);
    }
    // Negative 6: extra unexpected tensor rejected.
    {
        auto extra = tensors;
        extra.push_back({"unexpected.extra.weight", "BF16", {4}, {1, 2, 3, 4}});
        write_safetensors(tmp / "model.safetensors", extra);
        HM_CHECK(hm_ocr_validate_model(tmp.c_str(), &info, err, sizeof(err)) == HM_OCR_ERR_WEIGHTS);
    }

    fs::remove_all(tmp);
    std::cout << "[PASS] synthetic + 6 negative loader tests\n";
}

void test_real_weights_if_present() {
    const char *dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    if (!dir || dir[0] == '\0') {
        std::cout << "[SKIP] real weights check (set HALOMESH_OCR_MODEL_DIR)\n";
        return;
    }
    char err[512];
    hm_ocr_model_info_t info{};
    hm_ocr_status_t st = hm_ocr_validate_model(dir, &info, err, sizeof(err));
    if (st != HM_OCR_OK) {
        std::cerr << "real validate_model failed: " << err << "\n";
        std::abort();
    }
    HM_CHECK(info.file_size == 1917255968ull);
    HM_CHECK(info.header_bytes == 78488ull);
    HM_CHECK(info.payload_bytes == 1917177472ull);
    HM_CHECK(info.total_tensors == 620u);
    HM_CHECK(info.bf16_tensors == 620u);
    HM_CHECK(info.preserved_tensors == 620u);
    HM_CHECK(info.vision_layers == 27u);
    HM_CHECK(info.vision_hidden == 1152u);
    HM_CHECK(info.llm_layers == 18u);
    HM_CHECK(info.llm_hidden == 1024u);
    HM_CHECK(info.vocab_size == 103424u);
    HM_CHECK(info.min_pixels == 112896u);
    HM_CHECK(info.max_pixels == 1003520u);

    hm::ocr::RecognitionModel model;
    std::string emsg;
    st = model.load(dir, false, emsg);
    if (st != HM_OCR_OK) {
        std::cerr << "real RecognitionModel::load failed: " << emsg << "\n";
        std::abort();
    }
    // Verify all 620 tensors including packing_position_embedding and head.* are preserved in place.
    HM_CHECK(model.preserved_aux().packing_position_embedding.elements == 32768ull * 1152ull);
    HM_CHECK(model.preserved_aux().head_attn_in_w.elements == 3456ull * 1152ull);
    HM_CHECK(model.embed_tokens_w().elements == 103424ull * 1024ull);
    HM_CHECK(model.lm_head_w().elements == 103424ull * 1024ull);
    // Read first and last BF16 words across all 620 mapped tensors to verify valid in-place mmap.
    uint64_t xor_check = 0;
    for (const std::string &name : model.mapped().header().tensor_order) {
        const auto *t = model.mapped().find(name);
        HM_CHECK(t != nullptr);
        std::string berr;
        const uint16_t *p = model.mapped().bf16_data(*t, berr);
        HM_CHECK(p != nullptr && t->elements > 0);
        xor_check ^= static_cast<uint64_t>(p[0]) ^ (static_cast<uint64_t>(p[t->elements - 1]) << 16);
    }
    HM_CHECK(xor_check != 0);
    std::cout << "[PASS] real PaddleOCR-VL-1.8 loader verified: 620/620 BF16 tensors preserved in place (xor=0x"
              << std::hex << xor_check << std::dec << ")\n";
}

} // namespace

int main() {
    test_synthetic_and_negative();
    test_real_weights_if_present();
    return 0;
}
