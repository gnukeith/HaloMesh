#include "config.hpp"
#include "safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failed = 0;

void check(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failed;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void write_bytes(const fs::path &p, const void *data, size_t len) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char *>(data), static_cast<std::streamsize>(len));
}

void write_safetensors(const fs::path &p, std::string hdr_json, const std::vector<uint8_t> &payload) {
    // Pad header JSON with spaces so 8 + hdr.size() is 8-byte aligned (standard safetensors practice).
    while (((8u + hdr_json.size()) % 8u) != 0) hdr_json.push_back(' ');
    uint64_t hlen = hdr_json.size();
    std::vector<uint8_t> buf(8 + hdr_json.size() + payload.size());
    std::memcpy(buf.data(), &hlen, 8);
    std::memcpy(buf.data() + 8, hdr_json.data(), hdr_json.size());
    if (!payload.empty()) std::memcpy(buf.data() + 8 + hdr_json.size(), payload.data(), payload.size());
    write_bytes(p, buf.data(), buf.size());
}

void test_safetensors_synthetic(const fs::path &tmp) {
    // 1. Valid F32 + I64 file.
    {
        fs::path p = tmp / "valid.safetensors";
        std::vector<uint8_t> payload(8 + 16, 0);
        int64_t iv = 42;
        float fv[4] = {1.5f, -2.25f, 0.0f, 3.75f};
        std::memcpy(payload.data(), &iv, 8);
        std::memcpy(payload.data() + 8, fv, 16);
        std::string hdr =
            R"({"__metadata__":{"format":"pt"},"c":{"dtype":"I64","shape":[],"data_offsets":[0,8]},"w":{"dtype":"F32","shape":[2,2],"data_offsets":[8,24]}})";
        write_safetensors(p, hdr, payload);

        hm::layout::SafeTensorsFile sf;
        std::string err;
        CHECK(sf.open(p.string(), true, err) == HM_OCR_OK);
        CHECK(sf.f32_count() == 1);
        CHECK(sf.i64_count() == 1);
        const hm::layout::TensorView *tv = nullptr;
        CHECK(sf.require_f32("w", {2, 2}, &tv, err) == HM_OCR_OK);
        CHECK(tv != nullptr && tv->f32()[0] == 1.5f && tv->f32()[3] == 3.75f);
        const hm::layout::TensorView *iv_tv = nullptr;
        CHECK(sf.require_i64_scalar("c", &iv_tv, err) == HM_OCR_OK);
        CHECK(iv_tv != nullptr && iv_tv->i64()[0] == 42);
        // Shape mismatch fails closed.
        CHECK(sf.require_f32("w", {4, 1}, &tv, err) == HM_OCR_ERR_WEIGHTS);
        // Missing tensor fails closed.
        CHECK(sf.require_f32("nope", {2, 2}, &tv, err) == HM_OCR_ERR_WEIGHTS);
    }

    // 2. BF16 dtype must fail closed (never silently cast).
    {
        fs::path p = tmp / "bf16.safetensors";
        std::vector<uint8_t> payload(4, 0);
        std::string hdr = R"({"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}})";
        write_safetensors(p, hdr, payload);

        hm::layout::SafeTensorsFile sf;
        std::string err;
        CHECK(sf.open(p.string(), true, err) == HM_OCR_ERR_WEIGHTS);
    }

    // 3. Overlapping offsets must fail closed.
    {
        fs::path p = tmp / "overlap.safetensors";
        std::vector<uint8_t> payload(16, 0);
        std::string hdr =
            R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,12]},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}})";
        write_safetensors(p, hdr, payload);

        hm::layout::SafeTensorsFile sf;
        std::string err;
        CHECK(sf.open(p.string(), true, err) == HM_OCR_ERR_WEIGHTS);
    }

    // 4. NaN weight must fail closed when finite check enabled.
    {
        fs::path p = tmp / "nan.safetensors";
        std::vector<uint8_t> payload(8, 0);
        float fv[2] = {1.0f, std::numeric_limits<float>::quiet_NaN()};
        std::memcpy(payload.data(), fv, 8);
        std::string hdr = R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        write_safetensors(p, hdr, payload);

        hm::layout::SafeTensorsFile sf;
        std::string err;
        CHECK(sf.open(p.string(), true, err) == HM_OCR_ERR_NUMERIC);
    }

    // 5. Truncated payload must fail closed.
    {
        fs::path p = tmp / "trunc.safetensors";
        std::vector<uint8_t> payload(4, 0);
        std::string hdr = R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})";
        write_safetensors(p, hdr, payload);

        hm::layout::SafeTensorsFile sf;
        std::string err;
        CHECK(sf.open(p.string(), true, err) == HM_OCR_ERR_WEIGHTS);
    }

    // 6. Duplicate key in JSON must fail closed.
    {
        fs::path p = tmp / "dup.safetensors";
        std::vector<uint8_t> payload(8, 0);
        std::string hdr =
            R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})";
        write_safetensors(p, hdr, payload);

        hm::layout::SafeTensorsFile sf;
        std::string err;
        CHECK(sf.open(p.string(), true, err) == HM_OCR_ERR_WEIGHTS);
    }
}

void test_config_fail_closed(const fs::path &tmp) {
    // Missing directory / files fails closed.
    {
        hm::layout::ModelConfig mc;
        std::string err;
        CHECK(hm::layout::load_model_config((tmp / "nonexistent").string(), mc, err) == HM_OCR_ERR_IO);
    }
    // Unsupported dtype in config.json fails closed.
    {
        fs::path d = tmp / "bad_dtype";
        fs::create_directories(d);
        std::string bad_cfg = R"({"model_type":"pp_doclayout_v4","dtype":"bfloat16"})";
        std::string pre_cfg =
            R"({"do_normalize":true,"do_rescale":true,"do_resize":true,"image_mean":[0,0,0],"image_std":[1,1,1],"resample":3,"rescale_factor":0.00392156862745098,"size":{"height":800,"width":800}})";
        write_bytes(d / "config.json", bad_cfg.data(), bad_cfg.size());
        write_bytes(d / "preprocessor_config.json", pre_cfg.data(), pre_cfg.size());
        hm::layout::ModelConfig mc;
        std::string err;
        CHECK(hm::layout::load_model_config(d.string(), mc, err) == HM_OCR_ERR_UNSUPPORTED);
    }
    // num_queries > total encoder sequence length (100*100 + 50*50 + 25*25 = 13125) must fail closed.
    {
        fs::path d = tmp / "bad_queries";
        fs::create_directories(d);
        std::string id2l = "{";
        for (int i = 0; i < 25; ++i) {
            if (i) id2l += ",";
            id2l += "\"" + std::to_string(i) + "\":\"c" + std::to_string(i) + "\"";
        }
        id2l += "}";
        std::string cfg_json =
            R"({"model_type":"pp_doclayout_v4","dtype":"float32",)"
            R"("architectures":["PPDocLayoutV4ForObjectDetection"],)"
            R"("activation_function":"silu","encoder_activation_function":"gelu","decoder_activation_function":"relu",)"
            R"("hidden_size":256,"encoder_hidden_dim":256,"encoder_in_channels":[512,1024,2048],)"
            R"("feat_strides":[8,16,32],"encode_proj_layers":[2],"encoder_layers":1,"encoder_ffn_dim":1024,)"
            R"("encoder_attention_heads":8,"positional_encoding_temperature":10000.0,"normalize_before":false,)"
            R"("hidden_expansion":1.0,"decoder_in_channels":[256,256,256],"decoder_layers":6,"decoder_ffn_dim":1024,)"
            R"("decoder_attention_heads":8,"decoder_n_points":4,"num_feature_levels":3,"num_queries":13126,)"
            R"("num_coords":10,"global_pointer_head_size":64,"batch_norm_eps":1e-5,"layer_norm_eps":1e-5,)"
            R"("deform_pred":false,"use_s2r":true,"s2r_steps":3,"s2r_damping":0.5,"id2label":)" + id2l +
            R"(,"backbone_config":{"model_type":"hgnet_v2","hidden_act":"relu","use_learnable_affine_block":false,)"
            R"("num_channels":3,"stem_channels":[3,32,48],"stem_strides":[2,1,1,2,1],)"
            R"("stage_in_channels":[48,128,512,1024],"stage_mid_channels":[48,96,192,384],)"
            R"("stage_out_channels":[128,512,1024,2048],"stage_num_blocks":[1,1,3,1],)"
            R"("stage_numb_of_layers":[6,6,6,6],"stage_kernel_size":[3,3,5,5],)"
            R"("stage_downsample_strides":[1,2,2,2],"stage_downsample":[false,true,true,true],)"
            R"("stage_light_block":[false,false,true,true],"out_features":["stage2","stage3","stage4"]}})";
        std::string pre_cfg =
            R"({"do_normalize":true,"do_rescale":true,"do_resize":true,"image_mean":[0,0,0],"image_std":[1,1,1],"resample":3,"rescale_factor":0.00392156862745098,"size":{"height":800,"width":800}})";
        write_bytes(d / "config.json", cfg_json.data(), cfg_json.size());
        write_bytes(d / "preprocessor_config.json", pre_cfg.data(), pre_cfg.size());
        hm::layout::ModelConfig mc;
        std::string err;
        CHECK(hm::layout::load_model_config(d.string(), mc, err) == HM_OCR_ERR_MODEL);
    }
}

void test_real_dev_model() {
    const char *env = std::getenv("HALOMESH_LAYOUT_MODEL_DIR");
    if (!env || env[0] == '\0') {
        std::printf("SKIP real dev model check (HALOMESH_LAYOUT_MODEL_DIR unset)\n");
        return;
    }
    std::string dir(env);
    hm::layout::ModelConfig mc;
    std::string err;
    hm_ocr_status_t st = hm::layout::load_model_config(dir, mc, err);
    if (st != HM_OCR_OK) std::fprintf(stderr, "load_model_config err: %s\n", err.c_str());
    CHECK(st == HM_OCR_OK);
    CHECK(mc.preproc.height == 800 && mc.preproc.width == 800);
    CHECK(mc.num_labels == 25);
    CHECK(mc.num_queries == 300);
    CHECK(mc.num_coords == 10);
    CHECK(mc.decoder_layers == 6);
    CHECK(mc.deform_pred == true && mc.deform_kbins == 41 && mc.deform_level == 1);
    CHECK(mc.s2r_steps == 3 && std::fabs(mc.s2r_damping - 0.5f) < 1e-6f);
    for (uint32_t i = 0; i < 25; ++i) {
        CHECK(mc.id2label[i] == hm::layout::canonical_class_name(i));
    }

    hm::layout::SafeTensorsFile sf;
    st = sf.open(dir + "/model.safetensors", true, err);
    if (st != HM_OCR_OK) std::fprintf(stderr, "safetensors open err: %s\n", err.c_str());
    CHECK(st == HM_OCR_OK);
    CHECK(sf.file_size() == 137713624ull);
    CHECK(sf.header_bytes() == 121888ull);
    CHECK(sf.payload_bytes() == 137591728ull);
    CHECK(sf.f32_count() == 889u);
    CHECK(sf.i64_count() == 42u);
    CHECK(sf.tensors().size() == 931u);

    const hm::layout::TensorView *s2r_a = nullptr;
    CHECK(sf.require_f32("model.s2r_fusion.a", {1}, &s2r_a, err) == HM_OCR_OK);
    CHECK(s2r_a != nullptr && std::fabs(s2r_a->f32()[0] - 44.7935257f) < 1e-4f);

    const hm::layout::TensorView *bins = nullptr;
    CHECK(sf.require_f32("model.deform_head.bin_centers", {41}, &bins, err) == HM_OCR_OK);
    CHECK(bins != nullptr && std::fabs(bins->f32()[0] - (-1.5f)) < 1e-6f &&
          std::fabs(bins->f32()[40] - 1.5f) < 1e-6f);

    std::printf("PASS real dev model Slice 1 audit: %u F32 + %u I64 = %zu tensors, all finite\n",
                sf.f32_count(), sf.i64_count(), sf.tensors().size());
}

} // namespace

int main() {
    fs::path tmp = fs::temp_directory_path() / ("hm_layout_s1_" + std::to_string(::getpid()));
    fs::create_directories(tmp);
    test_safetensors_synthetic(tmp);
    test_config_fail_closed(tmp);
    test_real_dev_model();
    std::error_code ec;
    fs::remove_all(tmp, ec);
    if (g_failed != 0) {
        std::fprintf(stderr, "Slice 1 tests FAILED (%d failures)\n", g_failed);
        return 1;
    }
    std::printf("Slice 1 tests PASSED\n");
    return 0;
}
