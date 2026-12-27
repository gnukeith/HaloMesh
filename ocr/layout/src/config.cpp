#include "config.hpp"
#include "halomesh_json.hpp"

#include <cmath>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace hm::layout {

namespace json = hm::json;

namespace {

constexpr uint64_t kMaxConfigFileBytes = 4ull * 1024ull * 1024ull;

constexpr const char *kCanonicalLabels[25] = {
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
};

hm_ocr_status_t read_text_file(const std::string &path, std::string &out, std::string &err) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open file: " + path;
        return HM_OCR_ERR_IO;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        err = "not a regular file: " + path;
        return HM_OCR_ERR_IO;
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > kMaxConfigFileBytes) {
        ::close(fd);
        err = "config file too large: " + path;
        return HM_OCR_ERR_MODEL;
    }
    out.assign(static_cast<size_t>(st.st_size), '\0');
    size_t got = 0;
    while (got < out.size()) {
        ssize_t r = ::pread(fd, out.data() + got, out.size() - got, static_cast<off_t>(got));
        if (r <= 0) {
            ::close(fd);
            err = "short read on file: " + path;
            return HM_OCR_ERR_IO;
        }
        got += static_cast<size_t>(r);
    }
    ::close(fd);
    return HM_OCR_OK;
}

uint32_t as_pos_u32(const json::Value &v, const char *name) {
    int64_t x = v.as_int();
    if (x <= 0 || x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(std::string("field must be positive integer: ") + name);
    }
    return static_cast<uint32_t>(x);
}

uint32_t as_u32(const json::Value &v, const char *name) {
    int64_t x = v.as_int();
    if (x < 0 || x > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error(std::string("field must be non-negative integer: ") + name);
    }
    return static_cast<uint32_t>(x);
}

std::vector<uint32_t> as_u32_vec(const json::Value &v, const char *name, bool require_positive) {
    if (v.kind != json::Value::Kind::Array || v.array.empty()) {
        throw std::runtime_error(std::string("expected non-empty array: ") + name);
    }
    std::vector<uint32_t> out;
    out.reserve(v.array.size());
    for (const auto &e : v.array) {
        out.push_back(require_positive ? as_pos_u32(e, name) : as_u32(e, name));
    }
    return out;
}

std::vector<bool> as_bool_vec(const json::Value &v, const char *name) {
    if (v.kind != json::Value::Kind::Array || v.array.empty()) {
        throw std::runtime_error(std::string("expected non-empty bool array: ") + name);
    }
    std::vector<bool> out;
    out.reserve(v.array.size());
    for (const auto &e : v.array) {
        out.push_back(e.as_bool());
    }
    return out;
}

std::string join_path(std::string_view dir, std::string_view leaf) {
    std::string p(dir);
    if (!p.empty() && p.back() != '/') p.push_back('/');
    p.append(leaf);
    return p;
}

} // namespace

const char *canonical_class_name(uint32_t class_id) noexcept {
    if (class_id >= 25u) return nullptr;
    return kCanonicalLabels[class_id];
}

hm_ocr_status_t load_model_config(std::string_view model_dir, ModelConfig &out, std::string &err) {
    if (model_dir.empty()) {
        err = "model_dir is empty";
        return HM_OCR_ERR_INVALID;
    }

    std::string cfg_raw;
    hm_ocr_status_t st = read_text_file(join_path(model_dir, "config.json"), cfg_raw, err);
    if (st != HM_OCR_OK) return st;

    std::string pre_raw;
    st = read_text_file(join_path(model_dir, "preprocessor_config.json"), pre_raw, err);
    if (st != HM_OCR_OK) return st;

    try {
        json::Value cfg = json::parse(cfg_raw, true, 64);
        if (cfg.kind != json::Value::Kind::Object) {
            err = "config.json root must be an object";
            return HM_OCR_ERR_MODEL;
        }

        if (cfg.at("model_type").as_string() != "pp_doclayout_v4") {
            err = "unsupported model_type (expected pp_doclayout_v4)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        if (const auto *dt = cfg.find("dtype")) {
            if (dt->kind != json::Value::Kind::String || dt->as_string() != "float32") {
                err = "unsupported model dtype (expected float32)";
                return HM_OCR_ERR_UNSUPPORTED;
            }
        }
        if (const auto *archs = cfg.find("architectures")) {
            if (archs->kind != json::Value::Kind::Array || archs->array.empty() ||
                archs->array[0].as_string() != "PPDocLayoutV4ForObjectDetection") {
                err = "unsupported architecture (expected PPDocLayoutV4ForObjectDetection)";
                return HM_OCR_ERR_UNSUPPORTED;
            }
        }

        if (cfg.at("activation_function").as_string() != "silu") {
            err = "unsupported activation_function (expected silu)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        if (cfg.at("encoder_activation_function").as_string() != "gelu") {
            err = "unsupported encoder_activation_function (expected gelu)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        if (cfg.at("decoder_activation_function").as_string() != "relu") {
            err = "unsupported decoder_activation_function (expected relu)";
            return HM_OCR_ERR_UNSUPPORTED;
        }

        ModelConfig mc;
        mc.hidden_size = as_pos_u32(cfg.at("hidden_size"), "hidden_size");
        mc.encoder_hidden_dim = as_pos_u32(cfg.at("encoder_hidden_dim"), "encoder_hidden_dim");
        if (mc.hidden_size != mc.encoder_hidden_dim || (mc.hidden_size % 4u) != 0) {
            err = "unsupported hidden_size/encoder_hidden_dim geometry";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.encoder_in_channels = as_u32_vec(cfg.at("encoder_in_channels"), "encoder_in_channels", true);
        mc.feat_strides = as_u32_vec(cfg.at("feat_strides"), "feat_strides", true);
        mc.encode_proj_layers = as_u32_vec(cfg.at("encode_proj_layers"), "encode_proj_layers", false);
        mc.encoder_layers = as_u32(cfg.at("encoder_layers"), "encoder_layers");
        mc.encoder_ffn_dim = as_pos_u32(cfg.at("encoder_ffn_dim"), "encoder_ffn_dim");
        mc.encoder_attention_heads = as_pos_u32(cfg.at("encoder_attention_heads"), "encoder_attention_heads");
        if ((mc.encoder_hidden_dim % mc.encoder_attention_heads) != 0) {
            err = "encoder_hidden_dim not divisible by encoder_attention_heads";
            return HM_OCR_ERR_MODEL;
        }
        mc.positional_encoding_temperature = static_cast<float>(cfg.at("positional_encoding_temperature").as_double());
        if (mc.positional_encoding_temperature <= 0.0f) {
            err = "positional_encoding_temperature must be positive";
            return HM_OCR_ERR_MODEL;
        }
        mc.normalize_before = cfg.at("normalize_before").as_bool();
        if (mc.normalize_before) {
            err = "unsupported normalize_before=true";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.hidden_expansion = static_cast<float>(cfg.at("hidden_expansion").as_double());
        if (std::fabs(mc.hidden_expansion - 1.0f) > 1e-6f) {
            err = "unsupported hidden_expansion != 1.0";
            return HM_OCR_ERR_UNSUPPORTED;
        }

        mc.decoder_in_channels = as_u32_vec(cfg.at("decoder_in_channels"), "decoder_in_channels", true);
        mc.decoder_layers = as_pos_u32(cfg.at("decoder_layers"), "decoder_layers");
        mc.decoder_ffn_dim = as_pos_u32(cfg.at("decoder_ffn_dim"), "decoder_ffn_dim");
        mc.decoder_attention_heads = as_pos_u32(cfg.at("decoder_attention_heads"), "decoder_attention_heads");
        if ((mc.hidden_size % mc.decoder_attention_heads) != 0) {
            err = "hidden_size not divisible by decoder_attention_heads";
            return HM_OCR_ERR_MODEL;
        }
        mc.decoder_n_points = as_pos_u32(cfg.at("decoder_n_points"), "decoder_n_points");
        mc.num_feature_levels = as_pos_u32(cfg.at("num_feature_levels"), "num_feature_levels");
        mc.num_queries = as_pos_u32(cfg.at("num_queries"), "num_queries");
        mc.num_coords = as_pos_u32(cfg.at("num_coords"), "num_coords");
        if (mc.num_coords != 10u) {
            err = "unsupported num_coords (PP-DocLayoutV4 requires 10)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.global_pointer_head_size = as_pos_u32(cfg.at("global_pointer_head_size"), "global_pointer_head_size");

        if (mc.encoder_in_channels.size() != mc.num_feature_levels ||
            mc.feat_strides.size() != mc.num_feature_levels ||
            mc.decoder_in_channels.size() != mc.num_feature_levels ||
            mc.num_feature_levels != 3u) {
            err = "unsupported multi-scale feature level count (expected 3)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        for (uint32_t idx : mc.encode_proj_layers) {
            if (idx >= mc.num_feature_levels) {
                err = "encode_proj_layers index out of bounds";
                return HM_OCR_ERR_MODEL;
            }
        }

        mc.batch_norm_eps = static_cast<float>(cfg.at("batch_norm_eps").as_double());
        mc.layer_norm_eps = static_cast<float>(cfg.at("layer_norm_eps").as_double());
        if (mc.batch_norm_eps <= 0.0f || mc.layer_norm_eps <= 0.0f) {
            err = "normalization eps must be positive";
            return HM_OCR_ERR_MODEL;
        }

        if (const auto *eval_size = cfg.find("eval_size")) {
            if (eval_size->kind != json::Value::Kind::Null) {
                err = "unsupported non-null eval_size";
                return HM_OCR_ERR_UNSUPPORTED;
            }
        }
        if (const auto *anchor_sz = cfg.find("anchor_image_size")) {
            if (anchor_sz->kind != json::Value::Kind::Null) {
                err = "unsupported non-null anchor_image_size";
                return HM_OCR_ERR_UNSUPPORTED;
            }
        }

        mc.deform_pred = cfg.find("deform_pred") ? cfg.at("deform_pred").as_bool() : false;
        if (mc.deform_pred) {
            mc.deform_level = as_u32(cfg.at("deform_level"), "deform_level");
            mc.deform_conv_width = as_pos_u32(cfg.at("deform_conv_width"), "deform_conv_width");
            mc.deform_kbins = as_pos_u32(cfg.at("deform_kbins"), "deform_kbins");
            mc.deform_krange = static_cast<float>(cfg.at("deform_krange").as_double());
            if (mc.deform_level >= mc.num_feature_levels || mc.deform_kbins < 2u || mc.deform_krange <= 0.0f) {
                err = "invalid deform_head config";
                return HM_OCR_ERR_MODEL;
            }
        }

        mc.use_s2r = cfg.find("use_s2r") ? cfg.at("use_s2r").as_bool() : true;
        mc.s2r_steps = as_pos_u32(cfg.at("s2r_steps"), "s2r_steps");
        mc.s2r_damping = static_cast<float>(cfg.at("s2r_damping").as_double());
        if (mc.s2r_damping < 0.0f || mc.s2r_damping > 1.0f) {
            err = "s2r_damping out of range";
            return HM_OCR_ERR_MODEL;
        }

        // Parse id2label strictly.
        const json::Value &id2label = cfg.at("id2label");
        if (id2label.kind != json::Value::Kind::Object || id2label.object_keys.empty()) {
            err = "config.json missing non-empty id2label";
            return HM_OCR_ERR_MODEL;
        }
        mc.num_labels = static_cast<uint32_t>(id2label.object_keys.size());
        if (mc.num_labels != 25u) {
            err = "unsupported num_labels (PP-DocLayoutV4 requires 25 classes)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.id2label.assign(mc.num_labels, "");
        for (size_t i = 0; i < id2label.object_keys.size(); ++i) {
            size_t used = 0;
            int64_t cid = std::stoll(id2label.object_keys[i], &used);
            if (used != id2label.object_keys[i].size() || cid < 0 ||
                static_cast<uint64_t>(cid) >= mc.num_labels) {
                err = "invalid id2label class index: " + id2label.object_keys[i];
                return HM_OCR_ERR_MODEL;
            }
            mc.id2label[static_cast<size_t>(cid)] = std::string(id2label.object_values[i].as_string());
        }
        for (uint32_t cid = 0; cid < mc.num_labels; ++cid) {
            if (mc.id2label[cid].empty()) {
                err = "missing label for class " + std::to_string(cid);
                return HM_OCR_ERR_MODEL;
            }
        }

        // Parse backbone_config (HGNetV2).
        const json::Value &bb = cfg.at("backbone_config");
        if (bb.kind != json::Value::Kind::Object) {
            err = "backbone_config must be an object";
            return HM_OCR_ERR_MODEL;
        }
        if (bb.at("model_type").as_string() != "hgnet_v2") {
            err = "unsupported backbone model_type (expected hgnet_v2)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        if (bb.at("hidden_act").as_string() != "relu") {
            err = "unsupported backbone hidden_act (expected relu)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.backbone.use_learnable_affine_block = bb.at("use_learnable_affine_block").as_bool();
        if (mc.backbone.use_learnable_affine_block) {
            err = "unsupported backbone use_learnable_affine_block=true";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.backbone.num_channels = as_pos_u32(bb.at("num_channels"), "backbone.num_channels");
        if (mc.backbone.num_channels != 3u) {
            err = "unsupported backbone num_channels (expected 3)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        auto stem_ch = as_u32_vec(bb.at("stem_channels"), "backbone.stem_channels", true);
        auto stem_st = as_u32_vec(bb.at("stem_strides"), "backbone.stem_strides", true);
        if (stem_ch.size() != 3 || stem_st.size() != 5 || stem_ch[0] != 3u || (stem_ch[1] % 2u) != 0) {
            err = "unsupported backbone stem_channels/stem_strides";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        for (size_t i = 0; i < 3; ++i) mc.backbone.stem_channels[i] = stem_ch[i];
        for (size_t i = 0; i < 5; ++i) mc.backbone.stem_strides[i] = stem_st[i];

        mc.backbone.stage_in_channels = as_u32_vec(bb.at("stage_in_channels"), "stage_in_channels", true);
        mc.backbone.stage_mid_channels = as_u32_vec(bb.at("stage_mid_channels"), "stage_mid_channels", true);
        mc.backbone.stage_out_channels = as_u32_vec(bb.at("stage_out_channels"), "stage_out_channels", true);
        mc.backbone.stage_num_blocks = as_u32_vec(bb.at("stage_num_blocks"), "stage_num_blocks", true);
        mc.backbone.stage_num_layers = as_u32_vec(bb.at("stage_numb_of_layers"), "stage_numb_of_layers", true);
        mc.backbone.stage_kernel_size = as_u32_vec(bb.at("stage_kernel_size"), "stage_kernel_size", true);
        mc.backbone.stage_downsample_strides =
            as_u32_vec(bb.at("stage_downsample_strides"), "stage_downsample_strides", true);
        mc.backbone.stage_downsample = as_bool_vec(bb.at("stage_downsample"), "stage_downsample");
        mc.backbone.stage_light_block = as_bool_vec(bb.at("stage_light_block"), "stage_light_block");

        const size_t nstages = mc.backbone.stage_in_channels.size();
        if (nstages != 4 ||
            mc.backbone.stage_mid_channels.size() != nstages ||
            mc.backbone.stage_out_channels.size() != nstages ||
            mc.backbone.stage_num_blocks.size() != nstages ||
            mc.backbone.stage_num_layers.size() != nstages ||
            mc.backbone.stage_kernel_size.size() != nstages ||
            mc.backbone.stage_downsample_strides.size() != nstages ||
            mc.backbone.stage_downsample.size() != nstages ||
            mc.backbone.stage_light_block.size() != nstages) {
            err = "inconsistent HGNetV2 stage array lengths";
            return HM_OCR_ERR_MODEL;
        }
        if (mc.backbone.stage_in_channels[0] != mc.backbone.stem_channels[2]) {
            err = "backbone stage0 in_channels != stem_channels[2]";
            return HM_OCR_ERR_MODEL;
        }
        for (size_t s = 0; s < nstages; ++s) {
            if ((mc.backbone.stage_out_channels[s] % 2u) != 0) {
                err = "backbone stage_out_channels must be even";
                return HM_OCR_ERR_MODEL;
            }
            if ((mc.backbone.stage_kernel_size[s] % 2u) == 0) {
                err = "backbone stage_kernel_size must be odd";
                return HM_OCR_ERR_UNSUPPORTED;
            }
            if (s > 0 && mc.backbone.stage_in_channels[s] != mc.backbone.stage_out_channels[s - 1]) {
                err = "backbone stage channel chain mismatch";
                return HM_OCR_ERR_MODEL;
            }
        }

        const json::Value &out_feats = bb.at("out_features");
        if (out_feats.kind != json::Value::Kind::Array || out_feats.array.size() != mc.num_feature_levels) {
            err = "backbone out_features length mismatch";
            return HM_OCR_ERR_MODEL;
        }
        mc.backbone.out_stage_indices.clear();
        for (size_t i = 0; i < out_feats.array.size(); ++i) {
            std::string_view fname = out_feats.array[i].as_string();
            uint32_t sidx = 0;
            if (fname == "stage1") sidx = 0;
            else if (fname == "stage2") sidx = 1;
            else if (fname == "stage3") sidx = 2;
            else if (fname == "stage4") sidx = 3;
            else {
                err = "unsupported backbone out_feature: " + std::string(fname);
                return HM_OCR_ERR_UNSUPPORTED;
            }
            if (mc.backbone.stage_out_channels[sidx] != mc.encoder_in_channels[i]) {
                err = "backbone out_feature channels != encoder_in_channels";
                return HM_OCR_ERR_MODEL;
            }
            mc.backbone.out_stage_indices.push_back(sidx);
        }

        // Parse preprocessor_config.json.
        json::Value pre = json::parse(pre_raw, true, 64);
        if (pre.kind != json::Value::Kind::Object) {
            err = "preprocessor_config.json root must be an object";
            return HM_OCR_ERR_MODEL;
        }
        const json::Value &sz = pre.at("size");
        if (sz.kind != json::Value::Kind::Object) {
            err = "preprocessor size must be an object";
            return HM_OCR_ERR_MODEL;
        }
        mc.preproc.height = as_pos_u32(sz.at("height"), "preproc.size.height");
        mc.preproc.width = as_pos_u32(sz.at("width"), "preproc.size.width");
        if (mc.preproc.height != 800u || mc.preproc.width != 800u) {
            err = "unsupported PP-DocLayoutV4 input resolution (expected fixed 800x800)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.preproc.do_resize = pre.at("do_resize").as_bool();
        mc.preproc.do_rescale = pre.at("do_rescale").as_bool();
        mc.preproc.do_normalize = pre.at("do_normalize").as_bool();
        mc.preproc.resample = as_u32(pre.at("resample"), "preproc.resample");
        if (!mc.preproc.do_resize || mc.preproc.resample != 3u) {
            err = "unsupported preprocessor resize/resample setting (expected do_resize=true, resample=3 bicubic)";
            return HM_OCR_ERR_UNSUPPORTED;
        }
        mc.preproc.rescale_factor = static_cast<float>(pre.at("rescale_factor").as_double());
        if (mc.preproc.rescale_factor <= 0.0f) {
            err = "preprocessor rescale_factor must be positive";
            return HM_OCR_ERR_MODEL;
        }
        const json::Value &mean = pre.at("image_mean");
        const json::Value &stdv = pre.at("image_std");
        if (mean.kind != json::Value::Kind::Array || mean.array.size() != 3 ||
            stdv.kind != json::Value::Kind::Array || stdv.array.size() != 3) {
            err = "preprocessor image_mean/image_std must be 3-element arrays";
            return HM_OCR_ERR_MODEL;
        }
        for (size_t c = 0; c < 3; ++c) {
            mc.preproc.image_mean[c] = static_cast<float>(mean.array[c].as_double());
            mc.preproc.image_std[c] = static_cast<float>(stdv.array[c].as_double());
            if (mc.preproc.image_std[c] <= 0.0f) {
                err = "preprocessor image_std must be positive";
                return HM_OCR_ERR_MODEL;
            }
        }

        uint64_t total_seq = 0;
        for (uint32_t stride : mc.feat_strides) {
            if (stride == 0u || (mc.preproc.height % stride) != 0u ||
                (mc.preproc.width % stride) != 0u) {
                err = "feat_stride does not evenly divide input resolution";
                return HM_OCR_ERR_MODEL;
            }
            const uint64_t fh = mc.preproc.height / stride;
            const uint64_t fw = mc.preproc.width / stride;
            total_seq += fh * fw;
        }
        if (mc.num_queries == 0u || static_cast<uint64_t>(mc.num_queries) > total_seq) {
            err = "num_queries exceeds total encoder sequence length";
            return HM_OCR_ERR_MODEL;
        }

        out = std::move(mc);
        return HM_OCR_OK;
    } catch (const std::exception &ex) {
        err = std::string("config validation error: ") + ex.what();
        return HM_OCR_ERR_MODEL;
    }
}

} // namespace hm::layout
