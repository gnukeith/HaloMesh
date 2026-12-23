#include "mel.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace hm::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLogZeroGuard = 5.9604644775390625e-08; // 2^-24
constexpr double kNormEps = 1e-5;

double hz_to_mel(double hz) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (hz >= min_log_hz) return min_log_mel + std::log(hz / min_log_hz) / logstep;
    return hz / f_sp;
}

double mel_to_hz(double mel) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * std::exp(logstep * (mel - min_log_mel));
    return mel * f_sp;
}

bool read_file(const std::string &path, std::string &out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

struct Cx {
    double re = 0.0, im = 0.0;
};

inline Cx mul(const Cx &a, const Cx &b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// In-place radix-2 FFT using precomputed cos/sin tables for n=power of two.
void fft(std::vector<Cx> &a, const std::vector<double> &cos_tab,
         const std::vector<double> &sin_tab) {
    const int n = int(a.size());
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[size_t(i)], a[size_t(j)]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        const int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                const int idx = j * step;
                Cx w{cos_tab[size_t(idx)], -sin_tab[size_t(idx)]};
                Cx u = a[size_t(i + j)];
                Cx v = mul(a[size_t(i + j + half)], w);
                a[size_t(i + j)] = {u.re + v.re, u.im + v.im};
                a[size_t(i + j + half)] = {u.re - v.re, u.im - v.im};
            }
        }
    }
}

uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

} // namespace

bool load_mel_config(const std::string &model_dir, MelConfig &cfg, std::string &err) {
    std::string raw;
    if (!read_file(model_dir + "/processor_config.json", raw)) {
        err = "cannot read processor_config.json";
        return false;
    }
    try {
        json::Value root = json::parse(raw);
        const json::Value &fe = root.at("feature_extractor");
        cfg.feature_size = int(fe.at("feature_size").integer());
        cfg.sampling_rate = int(fe.at("sampling_rate").integer());
        cfg.n_fft = int(fe.at("n_fft").integer());
        cfg.win_length = int(fe.at("win_length").integer());
        cfg.hop_length = int(fe.at("hop_length").integer());
        cfg.preemphasis = fe.at("preemphasis").number();
        cfg.dither = fe.at("dither").number();
        cfg.max_audio_clip_s = fe.at("max_audio_clip_s").number();
        cfg.overlap_chunk_second = fe.at("overlap_chunk_second").number();
    } catch (const std::exception &e) {
        err = std::string("processor_config.json: ") + e.what();
        return false;
    }
    if (cfg.feature_size != 128 || cfg.sampling_rate != 16000 || cfg.n_fft != 512 ||
        cfg.win_length != 400 || cfg.hop_length != 160 || cfg.preemphasis < 0.0 ||
        cfg.preemphasis > 1.0 || cfg.dither < 0.0 || cfg.max_audio_clip_s <= 0.0 ||
        cfg.overlap_chunk_second < 0.0 || cfg.n_fft < cfg.win_length) {
        err = "unsupported Cohere ASR feature extractor config";
        return false;
    }
    return true;
}

std::vector<float> mel_filterbank(const MelConfig &cfg) {
    const int n_bins = cfg.n_fft / 2 + 1;
    const int n_filters = cfg.feature_size;
    const double mel_min = hz_to_mel(0.0);
    const double mel_max = hz_to_mel(cfg.sampling_rate / 2.0);
    std::vector<double> points(static_cast<size_t>(n_filters + 2));
    for (int i = 0; i < n_filters + 2; ++i) {
        double t = double(i) / double(n_filters + 1);
        points[size_t(i)] = mel_to_hz(mel_min + t * (mel_max - mel_min));
    }
    std::vector<double> fft_freqs(static_cast<size_t>(n_bins));
    for (int k = 0; k < n_bins; ++k)
        fft_freqs[size_t(k)] = double(k) * (cfg.sampling_rate / 2.0) / double(n_bins - 1);
    std::vector<float> fb(size_t(n_filters) * size_t(n_bins), 0.0f);
    for (int i = 0; i < n_filters; ++i) {
        double lo = points[size_t(i)], center = points[size_t(i + 1)], hi = points[size_t(i + 2)];
        for (int k = 0; k < n_bins; ++k) {
            double f = fft_freqs[size_t(k)];
            double up = (center > lo) ? (f - lo) / (center - lo) : 0.0;
            double down = (hi > center) ? (hi - f) / (hi - center) : 0.0;
            double tri = std::max(0.0, std::min(up, down));
            double norm = (hi > lo) ? 2.0 / (hi - lo) : 0.0;
            fb[size_t(i) * size_t(n_bins) + size_t(k)] = float(tri * norm);
        }
    }
    return fb;
}

std::vector<float> hann_window(int win_length) {
    std::vector<float> w(size_t(win_length), 0.0f);
    if (win_length <= 1) return w;
    for (int i = 0; i < win_length; ++i) {
        double phase = 2.0 * kPi * double(i) / double(win_length - 1);
        w[size_t(i)] = float(0.5 * (1.0 - std::cos(phase)));
    }
    return w;
}

bool compute_mel(const float *pcm, size_t n_samples, const MelConfig &cfg, MelResult &out,
                 std::string &err) {
    if (!pcm || n_samples == 0) { err = "empty PCM input"; return false; }
    const size_t max_samples = size_t(std::llround(cfg.max_audio_clip_s * cfg.sampling_rate));
    if (n_samples > max_samples) {
        err = "audio exceeds max_audio_clip_s; split into chunks first";
        return false;
    }
    const int valid = int(n_samples / size_t(cfg.hop_length));
    if (valid < 2) {
        err = "audio is too short for mel normalization (need at least 2 frames)";
        return false;
    }
    const int frames = valid + 1;
    const int n_fft = cfg.n_fft;
    const int n_bins = n_fft / 2 + 1;
    const int win = cfg.win_length;
    const int left_pad = (n_fft - win) / 2;
    const int center_pad = n_fft / 2;

    std::vector<float> x(pcm, pcm + n_samples);
    for (float &v : x)
        if (!std::isfinite(v)) { err = "non-finite PCM sample"; return false; }
    // Deterministic dither (seeded by length like the reference, independent RNG stream).
    if (cfg.dither > 0.0) {
        uint64_t state = uint64_t(n_samples) ^ 0x243f6a8885a308d3ull;
        bool have_spare = false;
        double spare = 0.0;
        for (size_t i = 0; i < n_samples; ++i) {
            double g = 0.0;
            if (have_spare) { g = spare; have_spare = false; }
            else {
                double u1 = (double(splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double u2 = (double(splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double r = std::sqrt(-2.0 * std::log(u1));
                g = r * std::cos(2.0 * kPi * u2);
                spare = r * std::sin(2.0 * kPi * u2);
                have_spare = true;
            }
            x[i] += float(cfg.dither * g);
        }
    }
    // Pre-emphasis: y[0] = x[0], y[n] = x[n] - preemphasis * x[n-1].
    if (cfg.preemphasis != 0.0) {
        for (size_t i = n_samples - 1; i > 0; --i)
            x[i] = x[i] - float(cfg.preemphasis) * x[i - 1];
    }
    const std::vector<float> window = hann_window(win);
    const std::vector<float> fb = mel_filterbank(cfg);
    std::vector<double> cos_tab(size_t(n_fft / 2)), sin_tab(size_t(n_fft / 2));
    for (int k = 0; k < n_fft / 2; ++k) {
        double ang = 2.0 * kPi * double(k) / double(n_fft);
        cos_tab[size_t(k)] = std::cos(ang);
        sin_tab[size_t(k)] = std::sin(ang);
    }
    out.frames = frames;
    out.valid_frames = valid;
    out.bins = cfg.feature_size;
    out.data.assign(size_t(frames) * size_t(cfg.feature_size), 0.0f);
    std::vector<Cx> buf(static_cast<size_t>(n_fft));
    std::vector<double> power(static_cast<size_t>(n_bins));
    std::vector<double> logmel(static_cast<size_t>(cfg.feature_size));

    for (int t = 0; t < valid; ++t) {
        std::fill(buf.begin(), buf.end(), Cx{});
        for (int i = 0; i < win; ++i) {
            int64_t idx = int64_t(t) * cfg.hop_length - center_pad + left_pad + i;
            float sample = 0.0f;
            if (idx >= 0 && idx < int64_t(n_samples)) sample = x[size_t(idx)];
            buf[size_t(left_pad + i)].re = double(sample * window[size_t(i)]);
        }
        fft(buf, cos_tab, sin_tab);
        for (int k = 0; k < n_bins; ++k)
            power[size_t(k)] = buf[size_t(k)].re * buf[size_t(k)].re + buf[size_t(k)].im * buf[size_t(k)].im;
        for (int m = 0; m < cfg.feature_size; ++m) {
            double acc = 0.0;
            const float *row = fb.data() + size_t(m) * size_t(n_bins);
            for (int k = 0; k < n_bins; ++k) acc += double(row[k]) * power[size_t(k)];
            logmel[size_t(m)] = std::log(acc + kLogZeroGuard);
        }
        float *dst = out.data.data() + size_t(t) * size_t(cfg.feature_size);
        for (int m = 0; m < cfg.feature_size; ++m) dst[m] = float(logmel[size_t(m)]);
    }
    // The trailing STFT frame (t == valid) is masked out in the reference extractor.
    // Per-mel-bin normalization over the valid frames only.
    for (int m = 0; m < cfg.feature_size; ++m) {
        double mean = 0.0;
        for (int t = 0; t < valid; ++t) mean += out.data[size_t(t) * cfg.feature_size + m];
        mean /= double(valid);
        double var = 0.0;
        for (int t = 0; t < valid; ++t) {
            double d = out.data[size_t(t) * cfg.feature_size + m] - mean;
            var += d * d;
        }
        var /= double(valid - 1);
        double stdv = std::sqrt(var);
        for (int t = 0; t < valid; ++t) {
            double v = out.data[size_t(t) * cfg.feature_size + m];
            out.data[size_t(t) * cfg.feature_size + m] = float((v - mean) / (stdv + kNormEps));
        }
    }
    out.mask.assign(size_t(frames), 0);
    for (int t = 0; t < valid; ++t) out.mask[size_t(t)] = 1;
    return true;
}

std::vector<PcmChunk> split_pcm_chunks(const float *pcm, size_t n_samples, const MelConfig &cfg) {
    std::vector<PcmChunk> out;
    if (!pcm || n_samples == 0) return out;
    const size_t chunk_size =
        std::max<size_t>(1, size_t(std::llround(cfg.max_audio_clip_s * cfg.sampling_rate)));
    const size_t context =
        std::max<size_t>(1, size_t(std::llround(cfg.overlap_chunk_second * cfg.sampling_rate)));
    if (n_samples <= chunk_size) {
        out.push_back({0, n_samples});
        return out;
    }
    size_t idx = 0;
    while (idx < n_samples) {
        if (idx + chunk_size >= n_samples) {
            out.push_back({idx, n_samples});
            break;
        }
        size_t search_start = std::max(idx, idx + chunk_size - context);
        size_t search_end = std::min(idx + chunk_size, n_samples);
        size_t split = idx + chunk_size;
        if (search_end > search_start) {
            size_t seg_len = search_end - search_start;
            if (seg_len <= size_t(cfg.min_energy_window_samples)) {
                split = (search_start + search_end) / 2;
            } else {
                double min_energy = INFINITY;
                size_t quietest = search_start;
                size_t upper = seg_len - size_t(cfg.min_energy_window_samples);
                for (size_t i = 0; i < upper; i += size_t(cfg.min_energy_window_samples)) {
                    size_t wlen = size_t(cfg.min_energy_window_samples);
                    double acc = 0.0;
                    for (size_t j = 0; j < wlen; ++j) {
                        double v = pcm[search_start + i + j];
                        acc += v * v;
                    }
                    double energy = std::sqrt(acc / double(wlen));
                    if (energy < min_energy) {
                        min_energy = energy;
                        quietest = search_start + i;
                    }
                }
                split = quietest;
            }
        }
        split = std::max(idx + 1, std::min(split, n_samples));
        out.push_back({idx, split});
        idx = split;
    }
    return out;
}

} // namespace hm::audio
