#pragma once

#include "halomesh_audio.h"
#include "mel.hpp"

#include <string>

namespace hm::audio {

struct ModelConfig {
    int encoder_hidden = 0;
    int encoder_layers = 0;
    int mel_bins = 0;
    int subsampling_factor = 0;
    int decoder_vocab = 0;
    int decoder_hidden = 0;
    int decoder_layers = 0;
    MelConfig mel;
};

bool load_model_config(const std::string &model_dir, ModelConfig &out, std::string &err);
hm_audio_status_t validate_model(const std::string &model_dir, hm_audio_model_info_t *info,
                                 std::string &err);

} // namespace hm::audio
