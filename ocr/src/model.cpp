#include "model.hpp"
#include "halomesh_json.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace hm::ocr {

namespace json = hm::json;

namespace {

constexpr size_t kMaxConfigBytes = 4u * 1024u * 1024u;

hm_ocr_status_t read_small_file(const std::string &path, std::string &out, std::string &err) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + path + ": " + std::strerror(errno);
        return HM_OCR_ERR_IO;
    }
    struct stat sb {};
    if (::fstat(fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        ::close(fd);
        err = "not a regular file: " + path;
        return HM_OCR_ERR_IO;
    }
    if (sb.st_size <= 0 || static_cast<size_t>(sb.st_size) > kMaxConfigBytes) {
        ::close(fd);
        err = "config file out of bounds: " + path;
        return HM_OCR_ERR_MODEL;
    }
    out.assign(static_cast<size_t>(sb.st_size), '\0');
    size_t got = 0;
    while (got < out.size()) {
        ssize_t r = ::pread(fd, out.data() + got, out.size() - got, static_cast<off_t>(got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            ::close(fd);
            err = "short read on " + path;
            return HM_OCR_ERR_IO;
        }
        got += static_cast<size_t>(r);
    }
    ::close(fd);
    return HM_OCR_OK;
}

uint32_t req_pos_u32(const json::Value &obj, std::string_view key) {
    int64_t v = obj.at(key).integer();
    if (v <= 0 || v > INT32_MAX) {
        throw std::runtime_error("key must be positive u32: " + std::string(key));
    }
    return static_cast<uint32_t>(v);
}

uint32_t req_nonneg_u32(const json::Value &obj, std::string_view key) {
    int64_t v = obj.at(key).integer();
    if (v < 0 || v > INT32_MAX) {
        throw std::runtime_error("key must be non-negative u32: " + std::string(key));
    }
    return static_cast<uint32_t>(v);
}

bool check_tensor_entry(const st::Header &hdr, const std::string &name,
                        std::initializer_list<uint64_t> expected_shape,
                        std::unordered_set<std::string> &seen, std::string &err) {
    auto it = hdr.tensors.find(name);
    if (it == hdr.tensors.end()) {
        err = "missing required tensor: " + name;
        return false;
    }
    const st::TensorInfo &t = it->second;
    if (t.dtype != "BF16") {
        err = "non-BF16 tensor " + name + " (dtype=" + t.dtype + ")";
        return false;
    }
    if (t.shape.size() != expected_shape.size()) {
        err = "rank mismatch for tensor " + name;
        return false;
    }
    size_t idx = 0;
    for (uint64_t dim : expected_shape) {
        if (t.shape[idx++] != dim) {
            err = "shape mismatch for tensor " + name;
            return false;
        }
    }
    seen.insert(name);
    return true;
}

} // namespace

hm_ocr_status_t RecognitionModel::parse_configs(const std::string &model_dir, ModelConfig &cfg,
                                                std::string &err) {
    std::string cfg_raw, prep_raw;
    hm_ocr_status_t st = read_small_file(model_dir + "/config.json", cfg_raw, err);
    if (st != HM_OCR_OK) return st;
    st = read_small_file(model_dir + "/preprocessor_config.json", prep_raw, err);
    if (st != HM_OCR_OK) return st;

    // Require tokenizer.json to exist as a readable regular file.
    struct stat tok_sb {};
    const std::string tok_path = model_dir + "/tokenizer.json";
    if (::stat(tok_path.c_str(), &tok_sb) != 0 || !S_ISREG(tok_sb.st_mode) || tok_sb.st_size <= 0) {
        err = "missing or unreadable tokenizer.json in " + model_dir;
        return HM_OCR_ERR_IO;
    }

    try {
        json::Value root = json::parse(cfg_raw, true);
        if (root.at("model_type").string() != "paddleocr_vl") {
            err = "unsupported model_type (expected paddleocr_vl)";
            return HM_OCR_ERR_MODEL;
        }
        if (root.at("torch_dtype").string() != "bfloat16") {
            err = "config torch_dtype must be bfloat16";
            return HM_OCR_ERR_WEIGHTS;
        }
        if (root.at("tie_word_embeddings").boolean_value()) {
            err = "expected untied embeddings (tie_word_embeddings=false)";
            return HM_OCR_ERR_MODEL;
        }
        if (root.at("use_bias").boolean_value()) {
            err = "expected ERNIE LLM use_bias=false";
            return HM_OCR_ERR_MODEL;
        }
        if (root.at("hidden_act").string() != "silu") {
            err = "expected ERNIE hidden_act=silu";
            return HM_OCR_ERR_MODEL;
        }
        if (!root.at("use_3d_rope").boolean_value() || !root.at("rope_is_neox_style").boolean_value()) {
            err = "expected 3D NeoX mRoPE enabled";
            return HM_OCR_ERR_MODEL;
        }

        cfg = ModelConfig{};
        cfg.hidden_size = req_pos_u32(root, "hidden_size");
        cfg.intermediate_size = req_pos_u32(root, "intermediate_size");
        cfg.num_hidden_layers = req_pos_u32(root, "num_hidden_layers");
        cfg.num_attention_heads = req_pos_u32(root, "num_attention_heads");
        cfg.num_key_value_heads = req_pos_u32(root, "num_key_value_heads");
        cfg.head_dim = req_pos_u32(root, "head_dim");
        cfg.vocab_size = req_pos_u32(root, "vocab_size");
        cfg.max_position_embeddings = req_pos_u32(root, "max_position_embeddings");
        cfg.rms_norm_eps = root.at("rms_norm_eps").number();
        cfg.rope_theta = root.at("rope_theta").number();
        cfg.pad_token_id = req_nonneg_u32(root, "pad_token_id");
        cfg.image_token_id = req_nonneg_u32(root, "image_token_id");
        cfg.vision_start_token_id = req_nonneg_u32(root, "vision_start_token_id");
        cfg.vision_end_token_id = req_nonneg_u32(root, "vision_end_token_id");
        cfg.video_token_id = req_nonneg_u32(root, "video_token_id");

        if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
            err = "num_attention_heads must be divisible by num_key_value_heads";
            return HM_OCR_ERR_MODEL;
        }
        if ((cfg.head_dim & 1u) != 0) {
            err = "LLM head_dim must be even";
            return HM_OCR_ERR_MODEL;
        }

        const json::Value &mrope = root.at("rope_scaling").at("mrope_section");
        if (mrope.kind != json::Value::Kind::Array || mrope.array.size() != 3) {
            err = "rope_scaling.mrope_section must have 3 entries";
            return HM_OCR_ERR_MODEL;
        }
        uint32_t mrope_sum = 0;
        for (size_t i = 0; i < 3; ++i) {
            int64_t sec = mrope.array[i].integer();
            if (sec <= 0 || sec > INT32_MAX) {
                err = "invalid mrope_section entry";
                return HM_OCR_ERR_MODEL;
            }
            cfg.mrope_section[i] = static_cast<uint32_t>(sec);
            mrope_sum += cfg.mrope_section[i];
        }
        if (mrope_sum != cfg.head_dim / 2) {
            err = "mrope_section sum must equal head_dim / 2";
            return HM_OCR_ERR_MODEL;
        }

        const json::Value &vc = root.at("vision_config");
        if (vc.at("torch_dtype").string() != "bfloat16") {
            err = "vision_config torch_dtype must be bfloat16";
            return HM_OCR_ERR_WEIGHTS;
        }
        if (vc.at("hidden_act").string() != "gelu_pytorch_tanh") {
            err = "vision_config hidden_act must be gelu_pytorch_tanh";
            return HM_OCR_ERR_MODEL;
        }
        cfg.vis_hidden_size = req_pos_u32(vc, "hidden_size");
        cfg.vis_intermediate_size = req_pos_u32(vc, "intermediate_size");
        cfg.vis_num_hidden_layers = req_pos_u32(vc, "num_hidden_layers");
        cfg.vis_num_attention_heads = req_pos_u32(vc, "num_attention_heads");
        cfg.vis_num_channels = req_pos_u32(vc, "num_channels");
        if (cfg.vis_num_channels != 3) {
            err = "patch embedding requires RGB input";
            return HM_OCR_ERR_MODEL;
        }
        cfg.vis_image_size = req_pos_u32(vc, "image_size");
        cfg.vis_patch_size = req_pos_u32(vc, "patch_size");
        cfg.vis_spatial_merge_size = req_pos_u32(vc, "spatial_merge_size");
        cfg.vis_layer_norm_eps = vc.at("layer_norm_eps").number();

        if (cfg.vis_hidden_size % cfg.vis_num_attention_heads != 0) {
            err = "vision hidden_size not divisible by num_attention_heads";
            return HM_OCR_ERR_MODEL;
        }
        cfg.vis_head_dim = cfg.vis_hidden_size / cfg.vis_num_attention_heads;
        if ((cfg.vis_head_dim % 4u) != 0) {
            err = "vision head_dim must be divisible by 4 for 2D RoPE";
            return HM_OCR_ERR_MODEL;
        }
        cfg.vis_pos_grid = cfg.vis_image_size / cfg.vis_patch_size;
        if (cfg.vis_pos_grid == 0) {
            err = "invalid vision image_size / patch_size";
            return HM_OCR_ERR_MODEL;
        }

        json::Value prep = json::parse(prep_raw, true);
        cfg.min_pixels = req_pos_u32(prep, "min_pixels");
        cfg.max_pixels = req_pos_u32(prep, "max_pixels");
        if (cfg.min_pixels > cfg.max_pixels) {
            err = "preprocessor min_pixels > max_pixels";
            return HM_OCR_ERR_MODEL;
        }
        uint32_t prep_patch = req_pos_u32(prep, "patch_size");
        uint32_t prep_merge = req_pos_u32(prep, "merge_size");
        cfg.temporal_patch_size = req_pos_u32(prep, "temporal_patch_size");
        if (prep_patch != cfg.vis_patch_size || prep_merge != cfg.vis_spatial_merge_size) {
            err = "preprocessor patch/merge disagrees with vision_config";
            return HM_OCR_ERR_MODEL;
        }
        if (cfg.temporal_patch_size != 1) {
            err = "preprocessor temporal_patch_size must be 1 for image OCR";
            return HM_OCR_ERR_MODEL;
        }
        cfg.rescale_factor = prep.at("rescale_factor").number();
        const json::Value &mean = prep.at("image_mean");
        const json::Value &stdv = prep.at("image_std");
        if (mean.kind != json::Value::Kind::Array || mean.array.size() != 3 ||
            stdv.kind != json::Value::Kind::Array || stdv.array.size() != 3) {
            err = "image_mean / image_std must have 3 elements";
            return HM_OCR_ERR_MODEL;
        }
        for (size_t i = 0; i < 3; ++i) {
            cfg.image_mean[i] = mean.array[i].number();
            cfg.image_std[i] = stdv.array[i].number();
            if (cfg.image_std[i] <= 0.0) {
                err = "image_std must be positive";
                return HM_OCR_ERR_MODEL;
            }
        }
    } catch (const std::exception &e) {
        err = std::string("config parse error: ") + e.what();
        return HM_OCR_ERR_MODEL;
    }

    return HM_OCR_OK;
}

hm_ocr_status_t RecognitionModel::verify_header_schema(const st::Header &hdr, ModelConfig &cfg,
                                                       hm_ocr_model_info_t &info,
                                                       std::string &err) {
    const uint64_t vh = cfg.vis_hidden_size;
    const uint64_t vi = cfg.vis_intermediate_size;
    const uint64_t vc = cfg.vis_num_channels;
    const uint64_t vp = cfg.vis_patch_size;
    const uint64_t vpos = static_cast<uint64_t>(cfg.vis_pos_grid) * cfg.vis_pos_grid;
    const uint64_t vm = cfg.vis_spatial_merge_size;
    const uint64_t ar_in = vh * vm * vm;

    const uint64_t lh = cfg.hidden_size;
    const uint64_t li = cfg.intermediate_size;
    const uint64_t lq = static_cast<uint64_t>(cfg.num_attention_heads) * cfg.head_dim;
    const uint64_t lkv = static_cast<uint64_t>(cfg.num_key_value_heads) * cfg.head_dim;
    const uint64_t lv = cfg.vocab_size;

    // Infer packing_position_embedding rows strictly from checkpoint while preserving all bytes.
    const std::string pack_name = "visual.vision_model.embeddings.packing_position_embedding.weight";
    auto pack_it = hdr.tensors.find(pack_name);
    if (pack_it == hdr.tensors.end() || pack_it->second.shape.size() != 2 ||
        pack_it->second.shape[0] == 0 || pack_it->second.shape[1] != vh) {
        err = "invalid or missing " + pack_name;
        return HM_OCR_ERR_WEIGHTS;
    }
    cfg.packing_pos_rows = static_cast<uint32_t>(pack_it->second.shape[0]);

    std::unordered_set<std::string> seen;
    seen.reserve(hdr.tensors.size() * 2 + 1);

    auto req = [&](const std::string &name, std::initializer_list<uint64_t> shape) -> bool {
        return check_tensor_entry(hdr, name, shape, seen, err);
    };

    // Vision embeddings (all 4 tensors preserved).
    if (!req("visual.vision_model.embeddings.patch_embedding.weight", {vh, vc, vp, vp}) ||
        !req("visual.vision_model.embeddings.patch_embedding.bias", {vh}) ||
        !req("visual.vision_model.embeddings.position_embedding.weight", {vpos, vh}) ||
        !req(pack_name, {cfg.packing_pos_rows, vh})) {
        return HM_OCR_ERR_WEIGHTS;
    }

    // Vision encoder layers.
    for (uint32_t l = 0; l < cfg.vis_num_hidden_layers; ++l) {
        const std::string p = "visual.vision_model.encoder.layers." + std::to_string(l) + ".";
        if (!req(p + "layer_norm1.weight", {vh}) || !req(p + "layer_norm1.bias", {vh}) ||
            !req(p + "layer_norm2.weight", {vh}) || !req(p + "layer_norm2.bias", {vh}) ||
            !req(p + "self_attn.q_proj.weight", {vh, vh}) ||
            !req(p + "self_attn.q_proj.bias", {vh}) ||
            !req(p + "self_attn.k_proj.weight", {vh, vh}) ||
            !req(p + "self_attn.k_proj.bias", {vh}) ||
            !req(p + "self_attn.v_proj.weight", {vh, vh}) ||
            !req(p + "self_attn.v_proj.bias", {vh}) ||
            !req(p + "self_attn.out_proj.weight", {vh, vh}) ||
            !req(p + "self_attn.out_proj.bias", {vh}) ||
            !req(p + "mlp.fc1.weight", {vi, vh}) || !req(p + "mlp.fc1.bias", {vi}) ||
            !req(p + "mlp.fc2.weight", {vh, vi}) || !req(p + "mlp.fc2.bias", {vh})) {
            return HM_OCR_ERR_WEIGHTS;
        }
    }

    // Vision post_layernorm + preserved head.* tensors (zero discarded).
    if (!req("visual.vision_model.post_layernorm.weight", {vh}) ||
        !req("visual.vision_model.post_layernorm.bias", {vh}) ||
        !req("visual.vision_model.head.probe", {1, 1, vh}) ||
        !req("visual.vision_model.head.layernorm.weight", {vh}) ||
        !req("visual.vision_model.head.layernorm.bias", {vh}) ||
        !req("visual.vision_model.head.attention.in_proj_weight", {3 * vh, vh}) ||
        !req("visual.vision_model.head.attention.in_proj_bias", {3 * vh}) ||
        !req("visual.vision_model.head.attention.out_proj.weight", {vh, vh}) ||
        !req("visual.vision_model.head.attention.out_proj.bias", {vh}) ||
        !req("visual.vision_model.head.mlp.fc1.weight", {vi, vh}) ||
        !req("visual.vision_model.head.mlp.fc1.bias", {vi}) ||
        !req("visual.vision_model.head.mlp.fc2.weight", {vh, vi}) ||
        !req("visual.vision_model.head.mlp.fc2.bias", {vh})) {
        return HM_OCR_ERR_WEIGHTS;
    }

    // mlp_AR 2x2 spatial-merge projector.
    if (!req("mlp_AR.pre_norm.weight", {vh}) || !req("mlp_AR.pre_norm.bias", {vh}) ||
        !req("mlp_AR.linear_1.weight", {ar_in, ar_in}) || !req("mlp_AR.linear_1.bias", {ar_in}) ||
        !req("mlp_AR.linear_2.weight", {lh, ar_in}) || !req("mlp_AR.linear_2.bias", {lh})) {
        return HM_OCR_ERR_WEIGHTS;
    }

    // ERNIE-4.5-0.3B embeddings, layers, norm, untied lm_head.
    if (!req("model.embed_tokens.weight", {lv, lh}) || !req("lm_head.weight", {lv, lh}) ||
        !req("model.norm.weight", {lh})) {
        return HM_OCR_ERR_WEIGHTS;
    }
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        if (!req(p + "input_layernorm.weight", {lh}) ||
            !req(p + "post_attention_layernorm.weight", {lh}) ||
            !req(p + "self_attn.q_proj.weight", {lq, lh}) ||
            !req(p + "self_attn.k_proj.weight", {lkv, lh}) ||
            !req(p + "self_attn.v_proj.weight", {lkv, lh}) ||
            !req(p + "self_attn.o_proj.weight", {lh, lq}) ||
            !req(p + "mlp.gate_proj.weight", {li, lh}) ||
            !req(p + "mlp.up_proj.weight", {li, lh}) ||
            !req(p + "mlp.down_proj.weight", {lh, li})) {
            return HM_OCR_ERR_WEIGHTS;
        }
    }

    if (seen.size() != hdr.tensors.size()) {
        for (const std::string &name : hdr.tensor_order) {
            if (seen.find(name) == seen.end()) {
                err = "unexpected extra tensor in safetensors: " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
        }
        err = "tensor count mismatch in safetensors";
        return HM_OCR_ERR_WEIGHTS;
    }

    info = hm_ocr_model_info_t{};
    info.file_size = hdr.file_size;
    info.header_bytes = hdr.header_bytes;
    info.payload_bytes = hdr.payload_bytes;
    info.total_tensors = static_cast<uint32_t>(hdr.tensors.size());
    info.bf16_tensors = static_cast<uint32_t>(hdr.tensors.size());
    info.preserved_tensors = static_cast<uint32_t>(seen.size());
    info.vision_layers = cfg.vis_num_hidden_layers;
    info.vision_hidden = cfg.vis_hidden_size;
    info.llm_layers = cfg.num_hidden_layers;
    info.llm_hidden = cfg.hidden_size;
    info.vocab_size = cfg.vocab_size;
    info.min_pixels = cfg.min_pixels;
    info.max_pixels = cfg.max_pixels;
    return HM_OCR_OK;
}

hm_ocr_status_t RecognitionModel::validate(const std::string &model_dir, hm_ocr_model_info_t &info,
                                           std::string &err) {
    ModelConfig cfg;
    hm_ocr_status_t st = parse_configs(model_dir, cfg, err);
    if (st != HM_OCR_OK) return st;
    st::Header hdr;
    st = st::read_header(model_dir + "/model.safetensors", hdr, err);
    if (st != HM_OCR_OK) return st;
    return verify_header_schema(hdr, cfg, info, err);
}

hm_ocr_status_t RecognitionModel::bind_all_tensors(std::string &err) {
    auto bind = [&](const std::string &name, Bf16TensorView &dst) -> bool {
        const st::TensorInfo *t = mapped_.find(name);
        if (!t) {
            err = "missing tensor while binding: " + name;
            return false;
        }
        const uint16_t *ptr = mapped_.bf16_data(*t, err);
        if (!ptr) return false;
        dst.data = ptr;
        dst.elements = t->elements;
        dst.shape = t->shape;
        return true;
    };

    if (!bind("visual.vision_model.embeddings.patch_embedding.weight", patch_embed_w_) ||
        !bind("visual.vision_model.embeddings.patch_embedding.bias", patch_embed_b_) ||
        !bind("visual.vision_model.embeddings.position_embedding.weight", pos_embed_w_) ||
        !bind("visual.vision_model.embeddings.packing_position_embedding.weight",
              aux_.packing_position_embedding)) {
        return HM_OCR_ERR_WEIGHTS;
    }

    vision_layers_.resize(cfg_.vis_num_hidden_layers);
    for (uint32_t l = 0; l < cfg_.vis_num_hidden_layers; ++l) {
        const std::string p = "visual.vision_model.encoder.layers." + std::to_string(l) + ".";
        auto &v = vision_layers_[l];
        if (!bind(p + "layer_norm1.weight", v.ln1_w) ||
            !bind(p + "layer_norm1.bias", v.ln1_b) ||
            !bind(p + "layer_norm2.weight", v.ln2_w) ||
            !bind(p + "layer_norm2.bias", v.ln2_b) ||
            !bind(p + "self_attn.q_proj.weight", v.q_w) ||
            !bind(p + "self_attn.q_proj.bias", v.q_b) ||
            !bind(p + "self_attn.k_proj.weight", v.k_w) ||
            !bind(p + "self_attn.k_proj.bias", v.k_b) ||
            !bind(p + "self_attn.v_proj.weight", v.v_w) ||
            !bind(p + "self_attn.v_proj.bias", v.v_b) ||
            !bind(p + "self_attn.out_proj.weight", v.out_w) ||
            !bind(p + "self_attn.out_proj.bias", v.out_b) ||
            !bind(p + "mlp.fc1.weight", v.fc1_w) || !bind(p + "mlp.fc1.bias", v.fc1_b) ||
            !bind(p + "mlp.fc2.weight", v.fc2_w) || !bind(p + "mlp.fc2.bias", v.fc2_b)) {
            return HM_OCR_ERR_WEIGHTS;
        }
    }

    if (!bind("visual.vision_model.post_layernorm.weight", vision_post_ln_w_) ||
        !bind("visual.vision_model.post_layernorm.bias", vision_post_ln_b_) ||
        !bind("visual.vision_model.head.probe", aux_.head_probe) ||
        !bind("visual.vision_model.head.layernorm.weight", aux_.head_ln_w) ||
        !bind("visual.vision_model.head.layernorm.bias", aux_.head_ln_b) ||
        !bind("visual.vision_model.head.attention.in_proj_weight", aux_.head_attn_in_w) ||
        !bind("visual.vision_model.head.attention.in_proj_bias", aux_.head_attn_in_b) ||
        !bind("visual.vision_model.head.attention.out_proj.weight", aux_.head_attn_out_w) ||
        !bind("visual.vision_model.head.attention.out_proj.bias", aux_.head_attn_out_b) ||
        !bind("visual.vision_model.head.mlp.fc1.weight", aux_.head_mlp_fc1_w) ||
        !bind("visual.vision_model.head.mlp.fc1.bias", aux_.head_mlp_fc1_b) ||
        !bind("visual.vision_model.head.mlp.fc2.weight", aux_.head_mlp_fc2_w) ||
        !bind("visual.vision_model.head.mlp.fc2.bias", aux_.head_mlp_fc2_b)) {
        return HM_OCR_ERR_WEIGHTS;
    }

    if (!bind("mlp_AR.pre_norm.weight", mlp_ar_.pre_norm_w) ||
        !bind("mlp_AR.pre_norm.bias", mlp_ar_.pre_norm_b) ||
        !bind("mlp_AR.linear_1.weight", mlp_ar_.linear1_w) ||
        !bind("mlp_AR.linear_1.bias", mlp_ar_.linear1_b) ||
        !bind("mlp_AR.linear_2.weight", mlp_ar_.linear2_w) ||
        !bind("mlp_AR.linear_2.bias", mlp_ar_.linear2_b)) {
        return HM_OCR_ERR_WEIGHTS;
    }

    if (!bind("model.embed_tokens.weight", embed_tokens_w_) ||
        !bind("lm_head.weight", lm_head_w_) || !bind("model.norm.weight", llm_norm_w_)) {
        return HM_OCR_ERR_WEIGHTS;
    }

    llm_layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        auto &m = llm_layers_[l];
        if (!bind(p + "input_layernorm.weight", m.input_ln_w) ||
            !bind(p + "post_attention_layernorm.weight", m.post_attn_ln_w) ||
            !bind(p + "self_attn.q_proj.weight", m.q_w) ||
            !bind(p + "self_attn.k_proj.weight", m.k_w) ||
            !bind(p + "self_attn.v_proj.weight", m.v_w) ||
            !bind(p + "self_attn.o_proj.weight", m.o_w) ||
            !bind(p + "mlp.gate_proj.weight", m.gate_w) ||
            !bind(p + "mlp.up_proj.weight", m.up_w) ||
            !bind(p + "mlp.down_proj.weight", m.down_w)) {
            return HM_OCR_ERR_WEIGHTS;
        }
    }

    return HM_OCR_OK;
}

hm_ocr_status_t RecognitionModel::load(const std::string &model_dir, bool mlock_weights,
                                       std::string &err) {
    unload();
    hm_ocr_status_t st = parse_configs(model_dir, cfg_, err);
    if (st != HM_OCR_OK) return st;

    st = mapped_.open(model_dir + "/model.safetensors", mlock_weights, err);
    if (st != HM_OCR_OK) return st;

    st = verify_header_schema(mapped_.header(), cfg_, info_, err);
    if (st != HM_OCR_OK) {
        unload();
        return st;
    }

    st = bind_all_tensors(err);
    if (st != HM_OCR_OK) {
        unload();
        return st;
    }
    loaded_ = true;
    return HM_OCR_OK;
}

void RecognitionModel::unload() {
    loaded_ = false;
    vision_layers_.clear();
    llm_layers_.clear();
    patch_embed_w_ = {};
    patch_embed_b_ = {};
    pos_embed_w_ = {};
    vision_post_ln_w_ = {};
    vision_post_ln_b_ = {};
    aux_ = {};
    mlp_ar_ = {};
    embed_tokens_w_ = {};
    lm_head_w_ = {};
    llm_norm_w_ = {};
    info_ = {};
    cfg_ = {};
    mapped_.close();
}

} // namespace hm::ocr
