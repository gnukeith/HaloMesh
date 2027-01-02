#pragma once

#include "halomesh_audio.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hm::audio {

struct WavData {
    std::vector<float> pcm; // mono float [-1, 1], 16 kHz
    int sample_rate = 0;
    int channels = 0;
};

bool read_wav(const std::string &path, WavData &out, std::string &err);
bool parse_wav_bytes(const uint8_t *bytes, size_t size, WavData &out, std::string &err);

} // namespace hm::audio
