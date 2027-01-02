#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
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

// Immutable, reusable frontend plan: Hann window, bit-reversal and twiddle tables for
// the real-input FFT, plus the Slaney mel filterbank compressed to non-zero CSR entries.
struct MelPlan {
    MelConfig cfg;
    bool valid = false;
    int n_fft = 0;
    int n_bins = 0;   // n_fft / 2 + 1
    int n_mels = 0;
    int win = 0;
    int hop = 0;
    int left_pad = 0;
    int center_pad = 0;
    int fft_n = 0;    // complex FFT size for the packed real input (n_fft / 2)
    bool fft_radix4 = false;
    int pack_q_first = 0;
    int pack_q_last = -1;
    bool pack_pairs = false;
    std::vector<float> window;
    std::vector<uint32_t> bitrev;
    std::vector<double> fft_stage_cos; // per-stage contiguous twiddles (256-pt complex FFT)
    std::vector<double> fft_stage_sin;
    std::vector<int> fft_stage_off;    // start offset per stage, size log2(fft_n)+1
    std::vector<double> unpack_cos;
    std::vector<double> unpack_sin;
    std::vector<int> mel_start;        // first non-zero FFT bin per mel filter
    std::vector<int> mel_count;        // triangle taps per mel filter (contiguous)
    std::vector<int> mel_val_off;      // offset into mel_val per mel filter
    std::vector<double> mel_val;
    std::vector<int> mel_order;        // mel indices grouped by exact tap count
    std::vector<int> mel_group_off;    // 19 boundaries: group g rows [g,g+1), 17 = >16 taps
};

bool load_mel_config(const std::string &model_dir, MelConfig &cfg, std::string &err);
// Cached, thread-safe plan lookup for standalone compute_mel calls.
std::shared_ptr<const MelPlan> get_mel_plan(const MelConfig &cfg);
bool compute_mel(const float *pcm, size_t n_samples, const MelConfig &cfg, MelResult &out,
                 std::string &err);
bool compute_mel(const MelPlan &plan, const float *pcm, size_t n_samples, MelResult &out,
                 std::string &err);
std::vector<float> mel_filterbank(const MelConfig &cfg); // [feature_size, n_fft/2+1]
std::vector<float> hann_window(int win_length);
std::vector<PcmChunk> split_pcm_chunks(const float *pcm, size_t n_samples, const MelConfig &cfg);
// First chunk cut for a stream of n_samples > chunk_samples: quietest min-energy window
// inside the trailing context_samples lookback, else chunk_samples.
size_t pick_quiet_split(const float *pcm, size_t n_samples, size_t chunk_samples,
                        size_t context_samples, int min_energy_window_samples);

} // namespace hm::audio
