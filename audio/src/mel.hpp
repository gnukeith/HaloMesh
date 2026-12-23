#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::audio {

struct MelConfig {
    int feature_size = 128;
    int sampling_rate = 16000;
    int n_fft = 512;
    int win_length = 400;
    int hop_length = 160;
    double preemphasis = 0.97;
    double dither = 1e-5;
    double max_audio_clip_s = 35.0;
    double overlap_chunk_second = 5.0;
    int min_energy_window_samples = 1600;
};

struct MelResult {
    int frames = 0;
    int valid_frames = 0;
    int bins = 0;
    std::vector<float> data;   // frames * bins, normalized log-mel
    std::vector<uint8_t> mask; // 1 for valid frames, 0 for the trailing masked frame
};

struct PcmChunk {
    size_t begin = 0;
    size_t end = 0;
};

bool load_mel_config(const std::string &model_dir, MelConfig &cfg, std::string &err);
bool compute_mel(const float *pcm, size_t n_samples, const MelConfig &cfg, MelResult &out,
                 std::string &err);
std::vector<float> mel_filterbank(const MelConfig &cfg); // [feature_size, n_fft/2+1]
std::vector<float> hann_window(int win_length);
std::vector<PcmChunk> split_pcm_chunks(const float *pcm, size_t n_samples, const MelConfig &cfg);

} // namespace hm::audio
