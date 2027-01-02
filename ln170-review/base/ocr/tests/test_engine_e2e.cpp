#include "halomesh_ocr.h"
#include "kernels.hpp"
#include "test_common.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Glyph5x7 {
    char ch;
    uint8_t rows[7];
};

const Glyph5x7 kFont[] = {
    {'A', {0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11}},
    {'B', {0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e}},
    {'H', {0x11, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11}},
    {'E', {0x1f, 0x10, 0x10, 0x1e, 0x10, 0x10, 0x1f}},
    {'L', {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1f}},
    {'O', {0x0e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0e}},
    {'C', {0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e}},
    {'R', {0x1e, 0x11, 0x11, 0x1e, 0x14, 0x12, 0x11}},
    {' ', {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}},
    {'0', {0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e}},
    {'1', {0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e}},
    {'2', {0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f}},
    {'6', {0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e}},
};

std::vector<uint8_t> render_text_rgb8(const char *text, uint32_t w, uint32_t h, uint32_t scale) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * h * 3u, 255u);
    const size_t len = std::strlen(text);
    const uint32_t char_w = 6u * scale;
    const uint32_t char_h = 7u * scale;
    const uint32_t total_w = static_cast<uint32_t>(len) * char_w;
    const uint32_t x0 = (w > total_w) ? (w - total_w) / 2u : 0u;
    const uint32_t y0 = (h > char_h) ? (h - char_h) / 2u : 0u;

    for (size_t ci = 0; ci < len; ++ci) {
        const Glyph5x7 *g = nullptr;
        for (const auto &entry : kFont) {
            if (entry.ch == text[ci]) {
                g = &entry;
                break;
            }
        }
        if (!g) continue;
        for (uint32_t r = 0; r < 7; ++r) {
            for (uint32_t c = 0; c < 5; ++c) {
                if ((g->rows[r] & (1u << (4u - c))) == 0) continue;
                for (uint32_t sy = 0; sy < scale; ++sy) {
                    const uint32_t py = y0 + r * scale + sy;
                    if (py >= h) continue;
                    for (uint32_t sx = 0; sx < scale; ++sx) {
                        const uint32_t px = x0 + static_cast<uint32_t>(ci) * char_w + c * scale + sx;
                        if (px >= w) continue;
                        uint8_t *p = img.data() + (static_cast<size_t>(py) * w + px) * 3u;
                        p[0] = 16u;
                        p[1] = 16u;
                        p[2] = 16u;
                    }
                }
            }
        }
    }
    return img;
}

struct MockLayoutCtx {
    std::atomic<int> detect_calls{0};
    std::atomic<int> release_calls{0};
    std::atomic<uint64_t> last_purged_owner{0};
    bool fail_purge = false;
};

struct MockLayoutToken {
    std::vector<hm_ocr_layout_region_t> regions;
};

hm_ocr_status_t mock_detect_page(void *ctx, uint64_t owner_id, const uint8_t *rgb, uint32_t width,
                                 uint32_t height, uint32_t stride_bytes, uint32_t timeout_ms,
                                 const hm_ocr_layout_region_t **out_regions, size_t *out_count,
                                 void **out_token, char *err, size_t err_len) {
    (void)rgb;
    (void)stride_bytes;
    (void)timeout_ms;
    (void)err;
    (void)err_len;
    HM_CHECK(owner_id != 0);
    auto *m = static_cast<MockLayoutCtx *>(ctx);
    m->detect_calls.fetch_add(1);
    auto *tok = new MockLayoutToken();
    // Deliberately return out-of-order reading_order (1 then 0) to verify deterministic sorting!
    hm_ocr_layout_region_t r1{};
    r1.reading_order = 1;
    r1.class_id = 22;
    r1.suggested_task = HM_OCR_TASK_OCR;
    r1.score = 0.95f;
    r1.bbox_xyxy[0] = 0.0f;
    r1.bbox_xyxy[1] = static_cast<float>(height / 2);
    r1.bbox_xyxy[2] = static_cast<float>(width);
    r1.bbox_xyxy[3] = static_cast<float>(height);

    hm_ocr_layout_region_t r0{};
    r0.reading_order = 0;
    r0.class_id = 22;
    r0.suggested_task = HM_OCR_TASK_OCR;
    r0.score = 0.99f;
    r0.bbox_xyxy[0] = 0.0f;
    r0.bbox_xyxy[1] = 0.0f;
    r0.bbox_xyxy[2] = static_cast<float>(width);
    r0.bbox_xyxy[3] = static_cast<float>(height / 2);

    tok->regions.push_back(r1);
    tok->regions.push_back(r0);
    *out_regions = tok->regions.data();
    *out_count = tok->regions.size();
    *out_token = tok;
    return HM_OCR_OK;
}

void mock_release_regions(void *ctx, void *token) {
    auto *m = static_cast<MockLayoutCtx *>(ctx);
    m->release_calls.fetch_add(1);
    delete static_cast<MockLayoutToken *>(token);
}

hm_ocr_status_t mock_purge_owner(void *ctx, uint64_t owner_id, char *err, size_t err_len) {
    auto *m = static_cast<MockLayoutCtx *>(ctx);
    m->last_purged_owner.store(owner_id);
    if (m->fail_purge) {
        if (err && err_len > 0) std::snprintf(err, err_len, "mock layout purge failed");
        return HM_OCR_ERR_PURGE;
    }
    return HM_OCR_OK;
}

// Build a tiny self-contained synthetic PaddleOCR-VL checkpoint to test DP workers,
// layout vtable integration, per-owner purge, and ASan/UBSan end-to-end in milliseconds!
fs::path create_tiny_e2e_checkpoint() {
    fs::path dir = fs::temp_directory_path() / "hm_ocr_test_e2e_synth";
    fs::remove_all(dir);
    fs::create_directories(dir);

    auto write_str = [&](const char *name, const std::string &s) {
        std::ofstream out(dir / name, std::ios::binary);
        HM_CHECK(out.good());
        out.write(s.data(), static_cast<std::streamsize>(s.size()));
    };

    write_str("config.json", R"({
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
        "vocab_size": 32,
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

    write_str("preprocessor_config.json", R"({
        "min_pixels": 16,
        "max_pixels": 256,
        "patch_size": 2,
        "merge_size": 2,
        "temporal_patch_size": 1,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5]
    })");

    write_str("tokenizer.json", R"({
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

    struct T {
        std::string name;
        std::vector<uint64_t> shape;
        std::vector<uint16_t> vals;
    };
    std::vector<T> ts;
    auto add = [&](const std::string &name, std::vector<uint64_t> shape, float val) {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        T t{name, std::move(shape), std::vector<uint16_t>(static_cast<size_t>(n))};
        for (uint64_t i = 0; i < n; ++i) {
            float v = val + 0.001f * static_cast<float>(static_cast<int>(i % 7) - 3);
            t.vals[static_cast<size_t>(i)] = hm::ocr::kernels::f32_to_bf16(v);
        }
        ts.push_back(std::move(t));
    };

    add("visual.vision_model.embeddings.patch_embedding.weight", {8, 3, 2, 2}, 0.05f);
    add("visual.vision_model.embeddings.patch_embedding.bias", {8}, 0.0f);
    add("visual.vision_model.embeddings.position_embedding.weight", {4, 8}, 0.01f);
    add("visual.vision_model.embeddings.packing_position_embedding.weight", {16, 8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm1.weight", {8}, 1.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm1.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm2.weight", {8}, 1.0f);
    add("visual.vision_model.encoder.layers.0.layer_norm2.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.q_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.q_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.k_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.k_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.v_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.v_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.self_attn.out_proj.weight", {8, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.self_attn.out_proj.bias", {8}, 0.0f);
    add("visual.vision_model.encoder.layers.0.mlp.fc1.weight", {16, 8}, 0.05f);
    add("visual.vision_model.encoder.layers.0.mlp.fc1.bias", {16}, 0.0f);
    add("visual.vision_model.encoder.layers.0.mlp.fc2.weight", {8, 16}, 0.05f);
    add("visual.vision_model.encoder.layers.0.mlp.fc2.bias", {8}, 0.0f);
    add("visual.vision_model.post_layernorm.weight", {8}, 1.0f);
    add("visual.vision_model.post_layernorm.bias", {8}, 0.0f);
    add("visual.vision_model.head.probe", {1, 1, 8}, 0.0f);
    add("visual.vision_model.head.layernorm.weight", {8}, 1.0f);
    add("visual.vision_model.head.layernorm.bias", {8}, 0.0f);
    add("visual.vision_model.head.attention.in_proj_weight", {24, 8}, 0.01f);
    add("visual.vision_model.head.attention.in_proj_bias", {24}, 0.0f);
    add("visual.vision_model.head.attention.out_proj.weight", {8, 8}, 0.01f);
    add("visual.vision_model.head.attention.out_proj.bias", {8}, 0.0f);
    add("visual.vision_model.head.mlp.fc1.weight", {16, 8}, 0.01f);
    add("visual.vision_model.head.mlp.fc1.bias", {16}, 0.0f);
    add("visual.vision_model.head.mlp.fc2.weight", {8, 16}, 0.01f);
    add("visual.vision_model.head.mlp.fc2.bias", {8}, 0.0f);
    add("mlp_AR.pre_norm.weight", {8}, 1.0f);
    add("mlp_AR.pre_norm.bias", {8}, 0.0f);
    add("mlp_AR.linear_1.weight", {32, 32}, 0.02f);
    add("mlp_AR.linear_1.bias", {32}, 0.0f);
    add("mlp_AR.linear_2.weight", {8, 32}, 0.02f);
    add("mlp_AR.linear_2.bias", {8}, 0.0f);
    add("model.embed_tokens.weight", {32, 8}, 0.1f);
    // Boost row 15 ('O') in lm_head so synthetic checkpoint deterministically emits token 15.
    add("lm_head.weight", {32, 8}, 0.01f);
    for (int j = 0; j < 8; ++j) {
        ts.back().vals[15u * 8u + j] = hm::ocr::kernels::f32_to_bf16(0.5f);
    }
    add("model.norm.weight", {8}, 1.0f);
    add("model.layers.0.input_layernorm.weight", {8}, 1.0f);
    add("model.layers.0.post_attention_layernorm.weight", {8}, 1.0f);
    add("model.layers.0.self_attn.q_proj.weight", {16, 8}, 0.05f);
    add("model.layers.0.self_attn.k_proj.weight", {8, 8}, 0.05f);
    add("model.layers.0.self_attn.v_proj.weight", {8, 8}, 0.05f);
    add("model.layers.0.self_attn.o_proj.weight", {8, 16}, 0.05f);
    add("model.layers.0.mlp.gate_proj.weight", {16, 8}, 0.05f);
    add("model.layers.0.mlp.up_proj.weight", {16, 8}, 0.05f);
    add("model.layers.0.mlp.down_proj.weight", {8, 16}, 0.05f);

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"pt\"}";
    uint64_t off = 0;
    for (const auto &t : ts) {
        uint64_t nb = static_cast<uint64_t>(t.vals.size()) * 2u;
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
    uint64_t hlen = hstr.size();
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

// Build a valid minimal uncompressed 8-bit RGB PNG (zlib stored block + CRC32 + Adler32).
std::vector<uint8_t> make_valid_rgb_png(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
    auto put_be32 = [](std::vector<uint8_t> &dst, uint32_t v) {
        dst.push_back(static_cast<uint8_t>((v >> 24) & 0xffu));
        dst.push_back(static_cast<uint8_t>((v >> 16) & 0xffu));
        dst.push_back(static_cast<uint8_t>((v >> 8) & 0xffu));
        dst.push_back(static_cast<uint8_t>(v & 0xffu));
    };
    auto crc32 = [](const uint8_t *data, size_t len) -> uint32_t {
        uint32_t c = 0xffffffffu;
        for (size_t i = 0; i < len; ++i) {
            c ^= data[i];
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
            }
        }
        return c ^ 0xffffffffu;
    };
    auto add_chunk = [&](std::vector<uint8_t> &out, const char type[4],
                         const std::vector<uint8_t> &payload) {
        put_be32(out, static_cast<uint32_t>(payload.size()));
        const size_t crc_start = out.size();
        out.insert(out.end(), type, type + 4);
        out.insert(out.end(), payload.begin(), payload.end());
        const uint32_t c = crc32(out.data() + crc_start, out.size() - crc_start);
        put_be32(out, c);
    };

    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    std::vector<uint8_t> ihdr;
    put_be32(ihdr, w);
    put_be32(ihdr, h);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // color type 2 = RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    add_chunk(png, "IHDR", ihdr);

    // Raw filtered scanlines (filter byte 0 per row)
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 3u));
    for (uint32_t y = 0; y < h; ++y) {
        raw.push_back(0);
        for (uint32_t x = 0; x < w; ++x) {
            raw.push_back(r);
            raw.push_back(g);
            raw.push_back(b);
        }
    }
    HM_CHECK(raw.size() <= 65535u);
    uint32_t a1 = 1u, a2 = 0u;
    for (uint8_t byte : raw) {
        a1 = (a1 + byte) % 65521u;
        a2 = (a2 + a1) % 65521u;
    }
    const uint32_t adler = (a2 << 16) | a1;

    std::vector<uint8_t> zdata;
    zdata.push_back(0x78); // CMF: deflate 32K window
    zdata.push_back(0x01); // FLG: no preset dict, check bits valid
    zdata.push_back(0x01); // BFINAL=1, BTYPE=00 (stored)
    const uint16_t len16 = static_cast<uint16_t>(raw.size());
    const uint16_t nlen16 = static_cast<uint16_t>(~len16);
    zdata.push_back(static_cast<uint8_t>(len16 & 0xffu));
    zdata.push_back(static_cast<uint8_t>((len16 >> 8) & 0xffu));
    zdata.push_back(static_cast<uint8_t>(nlen16 & 0xffu));
    zdata.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xffu));
    zdata.insert(zdata.end(), raw.begin(), raw.end());
    put_be32(zdata, adler);
    add_chunk(png, "IDAT", zdata);
    add_chunk(png, "IEND", {});
    return png;
}

void test_synthetic_dp_workers_layout_and_purge() {
    fs::path dir = create_tiny_e2e_checkpoint();
    MockLayoutCtx lctx;
    hm_ocr_layout_vtable_t lvtable{};
    lvtable.abi_version = HM_OCR_ABI_VERSION;
    lvtable.struct_size = sizeof(lvtable);
    lvtable.ctx = &lctx;
    lvtable.detect_page = mock_detect_page;
    lvtable.release_regions = mock_release_regions;
    lvtable.purge_owner = mock_purge_owner;

    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = dir.c_str();
    cfg.dp_workers = 3;
    cfg.threads_per_worker = 1;
    cfg.max_new_tokens = 6;
    cfg.flags = HM_OCR_FLAG_ENABLE_SPECULATIVE | HM_OCR_FLAG_PACK_N32;
    cfg.speculative_draft_k = 3;
    cfg.layout = &lvtable;

    char err[256];
    hm_ocr_engine_t *eng = nullptr;
    HM_CHECK(hm_ocr_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_OK);

    // 1. Multi-crop DP parallel recognition across 3 workers with 4 crops.
    std::vector<uint8_t> img(8u * 8u * 3u, 128u);
    hm_ocr_crop_input_t crops[4]{};
    for (int i = 0; i < 4; ++i) {
        crops[i].struct_size = sizeof(hm_ocr_crop_input_t);
        crops[i].task = HM_OCR_TASK_OCR;
        crops[i].format = HM_OCR_PIXFMT_RGB8;
        crops[i].data = img.data();
        crops[i].data_len = img.size();
        crops[i].width = 8;
        crops[i].height = 8;
        crops[i].max_new_tokens = 6;
    }

    // Reject owner_id == 0 fail-closed.
    hm_ocr_result_t *res = nullptr;
    HM_CHECK(hm_ocr_recognize_crops(eng, 0, crops, 4, 5000, &res, err, sizeof(err)) ==
             HM_OCR_ERR_INVALID);
    HM_CHECK(res == nullptr);

    // Valid owner_id = 101 runs 4 crops in parallel across 3 DP workers.
    hm_ocr_status_t r_st = hm_ocr_recognize_crops(eng, 101, crops, 4, 5000, &res, err, sizeof(err));
    if (r_st != HM_OCR_OK) {
        std::cerr << "synthetic recognize_crops failed: " << hm_ocr_status_string(r_st) << " ("
                  << err << ")\n";
        std::abort();
    }
    HM_CHECK(res != nullptr && hm_ocr_result_count(res) == 4u);
    for (size_t i = 0; i < 4; ++i) {
        const char *txt = nullptr;
        size_t len = 0;
        hm_ocr_crop_stats_t st{};
        HM_CHECK(hm_ocr_result_text(res, i, &txt, &len) == HM_OCR_OK);
        HM_CHECK(hm_ocr_result_stats(res, i, &st) == HM_OCR_OK);
        HM_CHECK(st.generated_tokens == 6u);
        HM_CHECK(len > 0 && txt != nullptr);
    }
    hm_ocr_result_free(res);

    // 2. Full page parse through F32 PP-DocLayoutV4 vtable interface (verifies reading-order sort + release).
    hm_ocr_crop_input_t page = crops[0];
    HM_CHECK(hm_ocr_parse_page(eng, 202, &page, 5000, &res, err, sizeof(err)) == HM_OCR_OK);
    HM_CHECK(res != nullptr && hm_ocr_result_count(res) == 2u);
    hm_ocr_layout_region_t reg0{}, reg1{};
    HM_CHECK(hm_ocr_result_region(res, 0, &reg0) == HM_OCR_OK);
    HM_CHECK(hm_ocr_result_region(res, 1, &reg1) == HM_OCR_OK);
    HM_CHECK(reg0.reading_order == 0 && reg1.reading_order == 1);
    HM_CHECK(reg0.rectified_rgb == nullptr && reg1.rectified_rgb == nullptr);
    HM_CHECK(lctx.detect_calls.load() == 1 && lctx.release_calls.load() == 1);
    hm_ocr_result_free(res);

    // 3. Per-owner purge propagates to layout provider and fails closed if layout purge fails.
    HM_CHECK(hm_ocr_purge_owner(eng, 202, err, sizeof(err)) == HM_OCR_OK);
    HM_CHECK(lctx.last_purged_owner.load() == 202u);

    lctx.fail_purge = true;
    HM_CHECK(hm_ocr_purge_owner(eng, 101, err, sizeof(err)) == HM_OCR_ERR_PURGE);
    lctx.fail_purge = false;
    HM_CHECK(hm_ocr_purge_owner(eng, 101, err, sizeof(err)) == HM_OCR_OK);

    // 4. Encoded PNG decode path + pixel-bomb & bad-magic fail-closed tests.
    auto png_bytes = make_valid_rgb_png(8, 8, 64, 128, 192);
    hm_ocr_crop_input_t png_crop{};
    png_crop.struct_size = sizeof(png_crop);
    png_crop.task = HM_OCR_TASK_OCR;
    png_crop.format = HM_OCR_PIXFMT_ENCODED;
    png_crop.data = png_bytes.data();
    png_crop.data_len = png_bytes.size();
    png_crop.max_new_tokens = 4;
    hm_ocr_status_t png_st = hm_ocr_recognize_crops(eng, 404, &png_crop, 1, 5000, &res, err, sizeof(err));
    if (png_st != HM_OCR_OK && png_st != HM_OCR_ERR_UNSUPPORTED) {
        std::cerr << "encoded PNG recognize failed: " << hm_ocr_status_string(png_st) << " (" << err
                  << ")\n";
        std::abort();
    }
    if (png_st == HM_OCR_OK) {
        HM_CHECK(res != nullptr && hm_ocr_result_count(res) == 1u);
        hm_ocr_result_free(res);
        std::cout << "  [PASS] live libpng16 encoded PNG decode path verified\n";
    }

    // Pixel-bomb PNG header (20000 x 20000 > 16M pixel cap) must fail closed before decode.
    auto bomb_png = png_bytes;
    bomb_png[16] = 0x00; bomb_png[17] = 0x00; bomb_png[18] = 0x4e; bomb_png[19] = 0x20; // 20000
    bomb_png[20] = 0x00; bomb_png[21] = 0x00; bomb_png[22] = 0x4e; bomb_png[23] = 0x20; // 20000
    png_crop.data = bomb_png.data();
    png_crop.data_len = bomb_png.size();
    HM_CHECK(hm_ocr_recognize_crops(eng, 404, &png_crop, 1, 5000, &res, err, sizeof(err)) ==
             HM_OCR_ERR_INVALID);
    HM_CHECK(res == nullptr);

    // Unknown magic bytes must fail closed.
    const uint8_t junk[16] = {'B', 'A', 'D', 'F', 'I', 'L', 'E', '0', 1, 2, 3, 4, 5, 6, 7, 8};
    png_crop.data = junk;
    png_crop.data_len = sizeof(junk);
    HM_CHECK(hm_ocr_recognize_crops(eng, 404, &png_crop, 1, 5000, &res, err, sizeof(err)) ==
             HM_OCR_ERR_INVALID);
    HM_CHECK(res == nullptr);

    // 5. Concurrent live purge during active inference cancels & drains cleanly with zero races.
    // Use pacing + many synthetic tokens so the worker is definitely active when purge fires.
    HM_CHECK(hm_ocr_set_pacing(eng, 0.00005f, 1) == HM_OCR_OK);
    hm_ocr_crop_input_t slow_crop = crops[0];
    slow_crop.max_new_tokens = 200;
    std::atomic<hm_ocr_status_t> async_st{HM_OCR_OK};
    std::atomic<bool> started{false};
    std::thread worker([&]() {
        hm_ocr_result_t *local_res = nullptr;
        char lerr[256];
        started.store(true, std::memory_order_release);
        hm_ocr_status_t st =
            hm_ocr_recognize_crops(eng, 505, &slow_crop, 1, 15000, &local_res, lerr, sizeof(lerr));
        if (local_res) hm_ocr_result_free(local_res);
        async_st.store(st, std::memory_order_release);
    });
    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    HM_CHECK(hm_ocr_purge_owner(eng, 505, err, sizeof(err)) == HM_OCR_OK);
    worker.join();
    HM_CHECK(async_st.load(std::memory_order_acquire) == HM_OCR_ERR_CANCELLED);
    HM_CHECK(hm_ocr_set_pacing(eng, 0.0f, 0) == HM_OCR_OK);

    // 6. Enforce max_in_flight_crops fail-closed HM_OCR_ERR_BUSY backpressure under saturation.
    hm_ocr_close(eng);
    cfg.layout = nullptr;
    cfg.dp_workers = 1;
    cfg.max_in_flight_crops = 1;
    cfg.dram_cap_gbps = 0.00005f;
    HM_CHECK(hm_ocr_open(&cfg, &eng, err, sizeof(err)) == HM_OCR_OK);
    std::atomic<bool> holder_started{false};
    std::thread holder([&]() {
        hm_ocr_result_t *r = nullptr;
        char lerr[256];
        holder_started.store(true, std::memory_order_release);
        (void)hm_ocr_recognize_crops(eng, 606, &slow_crop, 1, 10000, &r, lerr, sizeof(lerr));
        if (r) hm_ocr_result_free(r);
    });
    while (!holder_started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    HM_CHECK(hm_ocr_recognize_crops(eng, 607, &crops[0], 1, 5000, &res, err, sizeof(err)) ==
             HM_OCR_ERR_BUSY);
    HM_CHECK(res == nullptr);
    HM_CHECK(hm_ocr_purge_owner(eng, 606, err, sizeof(err)) == HM_OCR_OK);
    holder.join();

    // 7. Reject parse_page when no layout provider is attached (fail-closed HM_OCR_ERR_UNSUPPORTED).
    HM_CHECK(hm_ocr_parse_page(eng, 303, &page, 5000, &res, err, sizeof(err)) ==
             HM_OCR_ERR_UNSUPPORTED);
    HM_CHECK(res == nullptr);
    hm_ocr_close(eng);

    fs::remove_all(dir);
    std::cout << "[PASS] synthetic DP crop parallelism, layout vtable, & per-owner purge tests\n";
}

void test_real_c_api_end_to_end_if_present() {
    const char *dir = std::getenv("HALOMESH_OCR_MODEL_DIR");
    if (!dir || dir[0] == '\0') {
        std::cout << "[SKIP] real C API end-to-end check (set HALOMESH_OCR_MODEL_DIR)\n";
        return;
    }

    hm_ocr_config_t cfg{};
    cfg.abi_version = HM_OCR_ABI_VERSION;
    cfg.struct_size = sizeof(cfg);
    cfg.recognition_model_dir = dir;
    cfg.dp_workers = 2; // 2 DP crop workers running 2 independent crops in parallel!
    cfg.threads_per_worker = 1;
    cfg.max_new_tokens = 24;
    cfg.flags = HM_OCR_FLAG_ENABLE_SPECULATIVE | HM_OCR_FLAG_PACK_N32;
    cfg.speculative_draft_k = 4;

    char err[512];
    hm_ocr_engine_t *eng = nullptr;
    hm_ocr_status_t st = hm_ocr_open(&cfg, &eng, err, sizeof(err));
    if (st != HM_OCR_OK) {
        std::cerr << "real hm_ocr_open failed: " << err << "\n";
        std::abort();
    }

    auto img0 = render_text_rgb8("HELLO 2026", 336, 336, 4);
    auto img1 = render_text_rgb8("OCR 120", 336, 336, 4);

    hm_ocr_crop_input_t crops[2]{};
    crops[0].struct_size = sizeof(hm_ocr_crop_input_t);
    crops[0].task = HM_OCR_TASK_OCR;
    crops[0].format = HM_OCR_PIXFMT_RGB8;
    crops[0].data = img0.data();
    crops[0].data_len = img0.size();
    crops[0].width = 336;
    crops[0].height = 336;

    crops[1].struct_size = sizeof(hm_ocr_crop_input_t);
    crops[1].task = HM_OCR_TASK_OCR;
    crops[1].format = HM_OCR_PIXFMT_RGB8;
    crops[1].data = img1.data();
    crops[1].data_len = img1.size();
    crops[1].width = 336;
    crops[1].height = 336;

    hm_ocr_result_t *res = nullptr;
    st = hm_ocr_recognize_crops(eng, 777, crops, 2, 120000, &res, err, sizeof(err));
    if (st != HM_OCR_OK) {
        std::cerr << "real hm_ocr_recognize_crops failed: " << err << "\n";
        std::abort();
    }
    HM_CHECK(hm_ocr_result_count(res) == 2u);
    const char *t0 = nullptr;
    const char *t1 = nullptr;
    size_t l0 = 0, l1 = 0;
    hm_ocr_crop_stats_t s0{}, s1{};
    HM_CHECK(hm_ocr_result_text(res, 0, &t0, &l0) == HM_OCR_OK);
    HM_CHECK(hm_ocr_result_text(res, 1, &t1, &l1) == HM_OCR_OK);
    HM_CHECK(hm_ocr_result_stats(res, 0, &s0) == HM_OCR_OK);
    HM_CHECK(hm_ocr_result_stats(res, 1, &s1) == HM_OCR_OK);

    std::cout << "  [REAL C API DP=2] crop0=\"" << t0 << "\" (vis=" << s0.vision_ms
              << "ms pre=" << s0.prefill_ms << "ms dec=" << s0.decode_ms << "ms)\n"
              << "  [REAL C API DP=2] crop1=\"" << t1 << "\" (vis=" << s1.vision_ms
              << "ms pre=" << s1.prefill_ms << "ms dec=" << s1.decode_ms << "ms)\n";
    HM_CHECK(std::string(t0, l0).find("HELLO") != std::string::npos);
    HM_CHECK(std::string(t0, l0).find("2026") != std::string::npos);
    HM_CHECK(std::string(t1, l1).find("OCR") != std::string::npos);
    HM_CHECK(std::string(t1, l1).find("120") != std::string::npos);

    hm_ocr_result_free(res);
    HM_CHECK(hm_ocr_purge_owner(eng, 777, err, sizeof(err)) == HM_OCR_OK);
    hm_ocr_close(eng);
    std::cout << "[PASS] real PaddleOCR-VL-1.8 C API DP=2 parallel multi-crop + purge verified!\n";
}

} // namespace

int main() {
    test_synthetic_dp_workers_layout_and_purge();
    test_real_c_api_end_to_end_if_present();
    return 0;
}
