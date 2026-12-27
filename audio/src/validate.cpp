#include "validate.hpp"
#include "halomesh_json.hpp"
#include "mel.hpp"
#include "halomesh_safetensors.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>

namespace hm::audio {

namespace {

bool read_text(const std::string &path, std::string &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool shape_is(const hm::st::Header &h, const std::string &name, const char *dtype,
              std::initializer_list<uint64_t> shape, std::string &err) {
    auto it = h.tensors.find(name);
    if (it == h.tensors.end()) { err = "missing tensor " + name; return false; }
    if (it->second.dtype != dtype) { err = "unexpected dtype for " + name; return false; }
    if (it->second.shape.size() != shape.size()) { err = "unexpected shape rank for " + name; return false; }
    size_t i = 0;
    for (uint64_t d : shape) {
        if (it->second.shape[i] != d) { err = "unexpected shape for " + name; return false; }
        ++i;
    }
    return true;
}

} // namespace

bool load_model_config(const std::string &model_dir, ModelConfig &out, std::string &err) {
    std::string raw;
    if (!read_text(model_dir + "/config.json", raw)) { err = "cannot read config.json"; return false; }
    try {
        json::Value root = json::parse(raw);
        if (root.at("model_type").string() != "cohere_asr_v2" ||
            root.at("dtype").string() != "bfloat16") {
            err = "not a BF16 cohere_asr_v2 checkpoint";
            return false;
        }
        const json::Value &enc = root.at("encoder_config");
        const json::Value &dec = root.at("decoder_config");
        const json::Value &align = root.at("alignment_head_config");
        out.encoder_hidden = int(enc.at("hidden_size").integer());
        out.encoder_layers = int(enc.at("num_hidden_layers").integer());
        out.mel_bins = int(enc.at("num_mel_bins").integer());
        out.subsampling_factor = int(enc.at("subsampling_factor").integer());
        out.decoder_vocab = int(dec.at("vocab_size").integer());
        out.decoder_hidden = int(dec.at("hidden_size").integer());
        out.decoder_layers = int(dec.at("num_hidden_layers").integer());
        if (align.at("hidden_size").integer() != 256 || align.at("kernel_size").integer() != 5) {
            err = "unexpected alignment head config";
            return false;
        }
    } catch (const std::exception &e) {
        err = std::string("config.json: ") + e.what();
        return false;
    }
    if (out.mel_bins != HM_AUDIO_MEL_BINS || out.subsampling_factor != 8 ||
        out.encoder_hidden != 768 || out.encoder_layers != 24 ||
        out.decoder_hidden != 1024 || out.decoder_layers != 4 || out.decoder_vocab != 16384) {
        err = "config shapes do not match Cohere Transcribe 2.0 Nano";
        return false;
    }
    if (!load_mel_config(model_dir, out.mel, err)) return false;
    return true;
}

hm_audio_status_t validate_model(const std::string &model_dir, hm_audio_model_info_t *info,
                                 std::string &err) {
    ModelConfig cfg;
    if (!load_model_config(model_dir, cfg, err)) return HM_AUDIO_ERR_MODEL;
    hm::st::Header h;
    if (!hm::st::read_header(model_dir + "/model.safetensors", h, err)) return HM_AUDIO_ERR_WEIGHTS;
    if (h.data_end != h.file_size - h.data_base) {
        err = "safetensors data extent does not match file size";
        return HM_AUDIO_ERR_WEIGHTS;
    }
    size_t bf16 = 0, i64 = 0;
    for (const auto &kv : h.tensors) {
        const auto &t = kv.second;
        if (t.dtype == "BF16") {
            ++bf16;
        } else if (t.dtype == "I64") {
            // Batch-norm step counters are metadata, not weights.
            static const std::string suffix = ".num_batches_tracked";
            if (kv.first.size() < suffix.size() ||
                kv.first.compare(kv.first.size() - suffix.size(), suffix.size(), suffix) != 0 ||
                !t.shape.empty()) {
                err = "unexpected non-BF16 tensor " + kv.first;
                return HM_AUDIO_ERR_WEIGHTS;
            }
            ++i64;
        } else {
            err = "non-BF16 weight tensor " + kv.first + " (" + t.dtype + ")";
            return HM_AUDIO_ERR_WEIGHTS;
        }
    }
    if (!shape_is(h, "preprocessor.featurizer.fb", "BF16", {1, 128, 257}, err) ||
        !shape_is(h, "preprocessor.featurizer.window", "BF16", {400}, err) ||
        !shape_is(h, "encoder.final_norm.weight", "BF16", {768}, err) ||
        !shape_is(h, "transf_decoder._decoder.embedding.token_embedding.weight", "BF16",
                  {16384, 1024}, err) ||
        !shape_is(h, "aux_ctc.boundary_head.out.weight", "BF16", {2, 256, 1}, err) ||
        !shape_is(h, "aux_ctc.heads.8.net.1.weight", "BF16", {14965, 768, 1}, err) ||
        !shape_is(h, "aux_ctc.boundary_head.mel_proj.weight", "BF16", {256, 128, 5}, err))
        return HM_AUDIO_ERR_WEIGHTS;
    // Check every encoder/decoder layer block is present.
    for (int i = 0; i < cfg.encoder_layers; ++i) {
        std::string p = "encoder.layers." + std::to_string(i) + ".self_attn.linear_q.weight";
        if (h.tensors.find(p) == h.tensors.end()) { err = "missing " + p; return HM_AUDIO_ERR_WEIGHTS; }
    }
    for (int i = 0; i < cfg.decoder_layers; ++i) {
        std::string p = "transf_decoder._decoder.layers." + std::to_string(i) + ".self_attention.q_proj.weight";
        if (h.tensors.find(p) == h.tensors.end()) { err = "missing " + p; return HM_AUDIO_ERR_WEIGHTS; }
    }
    if (info) {
        info->total_tensors = h.tensors.size();
        info->bf16_tensors = bf16;
        info->i64_counters = i64;
        info->file_size = h.file_size;
        info->sample_rate = cfg.mel.sampling_rate;
        info->mel_bins = cfg.mel.feature_size;
        info->encoder_layers = cfg.encoder_layers;
        info->decoder_layers = cfg.decoder_layers;
        info->max_audio_clip_s = cfg.mel.max_audio_clip_s;
    }
    return HM_AUDIO_OK;
}

} // namespace hm::audio
