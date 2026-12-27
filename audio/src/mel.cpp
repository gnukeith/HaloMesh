#include "mel.hpp"
#include "halomesh_json.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>

namespace hm::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLogZeroGuard = 5.9604644775390625e-08; // 2^-24
constexpr double kNormEps = 1e-5;
constexpr int kMelMaxExactTaps = 16;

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

constexpr uint64_t kSplitmixInc = 0x9e3779b97f4a7c15ull;

[[gnu::always_inline]] inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

[[gnu::always_inline]] inline uint64_t splitmix64(uint64_t &state) {
    return mix64(state += kSplitmixInc);
}

// Branchless natural log accurate to ~5e-13 absolute for positive normal doubles
// (Guard/energy inputs and Box-Muller uniforms). Keeps parity well inside float output.
[[gnu::always_inline]] inline double fast_log(double x) {
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    double e = double(int((bits >> 52) & 0x7ffu) - 1023);
    const uint64_t mb = (bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
    double m = std::bit_cast<double>(mb);
    const double hi = double(m > 1.4142135623730951);
    m *= 1.0 - 0.5 * hi;
    e += hi;
    const double y = (m - 1.0) / (m + 1.0);
    const double y2 = y * y;
    double p = 2.0 / 13.0;
    p = 2.0 / 11.0 + y2 * p;
    p = 2.0 / 9.0 + y2 * p;
    p = 2.0 / 7.0 + y2 * p;
    p = 2.0 / 5.0 + y2 * p;
    p = 2.0 / 3.0 + y2 * p;
    p = 2.0 + y2 * p;
    return e * 0.693147180559945309417232121458 + y * p;
}

// sin/cos of 2*pi*u with quadrant reduction and degree-13/12 polynomials (~1e-13 error).
[[gnu::always_inline]] inline void fast_sincos_2pi(double u, double &sin_out, double &cos_out) {
    const double angle = 2.0 * kPi * u;
    const int q = int(4.0 * u + 0.5);
    const double qd = double(q);
    const double r = angle - qd * 1.5707963267948966 - qd * 6.123233995736766e-17;
    const double r2 = r * r;
    double sp = 1.0 / 6227020800.0;
    sp = -1.0 / 39916800.0 + r2 * sp;
    sp = 1.0 / 362880.0 + r2 * sp;
    sp = -1.0 / 5040.0 + r2 * sp;
    sp = 1.0 / 120.0 + r2 * sp;
    sp = -1.0 / 6.0 + r2 * sp;
    sp = 1.0 + r2 * sp;
    sp *= r;
    double cp = 1.0 / 479001600.0;
    cp = -1.0 / 3628800.0 + r2 * cp;
    cp = 1.0 / 40320.0 + r2 * cp;
    cp = -1.0 / 720.0 + r2 * cp;
    cp = 1.0 / 24.0 + r2 * cp;
    cp = -1.0 / 2.0 + r2 * cp;
    cp = 1.0 + r2 * cp;
    const int q3 = q & 3;
    const double odd = double(q3 & 1);
    const double sin_sign = 1.0 - 2.0 * double((q3 >> 1) & 1);
    const double cos_sign = 1.0 - 2.0 * double((q3 ^ (q3 >> 1)) & 1);
    sin_out = (sp + odd * (cp - sp)) * sin_sign;
    cos_out = (cp + odd * (sp - cp)) * cos_sign;
}

struct Scratch {
    std::vector<float> x;
    std::vector<double> re;
    std::vector<double> im;
    std::vector<double> power;
    std::vector<double> acc;
    std::vector<double> mean;
    std::vector<double> var;
    std::vector<double> stdv;
};

Scratch &scratch() {
    thread_local Scratch s;
    return s;
}

MelPlan build_mel_plan(const MelConfig &cfg) {
    MelPlan p;
    p.cfg = cfg;
    if (cfg.feature_size <= 0 || cfg.sampling_rate <= 0 || cfg.hop_length <= 0 ||
        cfg.win_length <= 0 || cfg.win_length > cfg.n_fft || cfg.n_fft < 4 ||
        (cfg.n_fft & (cfg.n_fft - 1)) != 0) {
        return p;
    }
    p.n_fft = cfg.n_fft;
    p.n_bins = cfg.n_fft / 2 + 1;
    p.n_mels = cfg.feature_size;
    p.win = cfg.win_length;
    p.hop = cfg.hop_length;
    p.left_pad = (cfg.n_fft - cfg.win_length) / 2;
    p.center_pad = cfg.n_fft / 2;
    p.fft_n = cfg.n_fft / 2;
    if (p.fft_n < 2 || (p.fft_n & (p.fft_n - 1)) != 0) return p;
    if ((p.win & 1) == 0 && (p.left_pad & 1) == 0) {
        p.pack_pairs = true;
        p.pack_q_first = p.left_pad / 2;
        p.pack_q_last = (p.left_pad + p.win) / 2 - 1;
    }

    p.window = hann_window(cfg.win_length);
    p.bitrev.resize(size_t(p.fft_n));
    int bits = 0;
    while ((1 << bits) < p.fft_n) ++bits;
    p.fft_radix4 = (bits % 2) == 0;
    if (p.fft_radix4) {
        const int digits = bits / 2;
        for (int i = 0; i < p.fft_n; ++i) {
            uint32_t r = 0;
            uint32_t x = uint32_t(i);
            for (int d = 0; d < digits; ++d) {
                r = (r << 2) | (x & 3u);
                x >>= 2;
            }
            p.bitrev[size_t(i)] = r;
        }
        p.fft_stage_off.push_back(0);
        for (int len = 4; len <= p.fft_n; len <<= 2) {
            const int quarter = len >> 2;
            for (int n0 = 1; n0 <= 3; ++n0) {
                for (int j = 0; j < quarter; ++j) {
                    double ang = 2.0 * kPi * double(n0 * j) / double(len);
                    p.fft_stage_cos.push_back(std::cos(ang));
                    p.fft_stage_sin.push_back(std::sin(ang));
                }
            }
            p.fft_stage_off.push_back(int(p.fft_stage_cos.size()));
        }
    } else {
        for (int i = 0; i < p.fft_n; ++i) {
            uint32_t r = 0;
            for (int b = 0; b < bits; ++b) r = (r << 1) | uint32_t((i >> b) & 1);
            p.bitrev[size_t(i)] = r;
        }
        p.fft_stage_off.push_back(0);
        for (int len = 2; len <= p.fft_n; len <<= 1) {
            const int half = len >> 1;
            const int step = p.fft_n / len;
            for (int j = 0; j < half; ++j) {
                double ang = 2.0 * kPi * double(j * step) / double(p.fft_n);
                p.fft_stage_cos.push_back(std::cos(ang));
                p.fft_stage_sin.push_back(std::sin(ang));
            }
            p.fft_stage_off.push_back(int(p.fft_stage_cos.size()));
        }
    }
    p.unpack_cos.resize(size_t(p.n_bins));
    p.unpack_sin.resize(size_t(p.n_bins));
    for (int k = 0; k < p.n_bins; ++k) {
        double ang = 2.0 * kPi * double(k) / double(p.n_fft);
        p.unpack_cos[size_t(k)] = std::cos(ang);
        p.unpack_sin[size_t(k)] = std::sin(ang);
    }
    std::vector<float> dense = mel_filterbank(cfg);
    p.mel_start.resize(size_t(p.n_mels));
    p.mel_count.resize(size_t(p.n_mels));
    p.mel_val_off.resize(size_t(p.n_mels));
    for (int m = 0; m < p.n_mels; ++m) {
        const float *row = dense.data() + size_t(m) * size_t(p.n_bins);
        int first = -1;
        int last = -1;
        for (int k = 0; k < p.n_bins; ++k) {
            if (row[k] != 0.0f) {
                if (first < 0) first = k;
                last = k;
            }
        }
        p.mel_val_off[size_t(m)] = int(p.mel_val.size());
        if (first < 0) {
            p.mel_start[size_t(m)] = 0;
            p.mel_count[size_t(m)] = 0;
        } else {
            p.mel_start[size_t(m)] = first;
            p.mel_count[size_t(m)] = last - first + 1;
            for (int k = first; k <= last; ++k) p.mel_val.push_back(double(row[k]));
        }
    }
    std::vector<int> group_counts(size_t(kMelMaxExactTaps + 2), 0);
    for (int m = 0; m < p.n_mels; ++m) {
        const int g = std::min(p.mel_count[size_t(m)], kMelMaxExactTaps + 1);
        ++group_counts[size_t(g)];
    }
    p.mel_group_off.assign(size_t(kMelMaxExactTaps + 3), 0);
    for (int g = 0; g <= kMelMaxExactTaps + 1; ++g)
        p.mel_group_off[size_t(g + 1)] =
            p.mel_group_off[size_t(g)] + group_counts[size_t(g)];
    p.mel_order.resize(size_t(p.n_mels));
    std::vector<int> fill(size_t(kMelMaxExactTaps + 2), 0);
    for (int g = 0; g <= kMelMaxExactTaps + 1; ++g)
        fill[size_t(g)] = p.mel_group_off[size_t(g)];
    for (int m = 0; m < p.n_mels; ++m) {
        const int g = std::min(p.mel_count[size_t(m)], kMelMaxExactTaps + 1);
        p.mel_order[size_t(fill[size_t(g)]++)] = m;
    }
    p.valid = true;
    return p;
}

bool same_config(const MelConfig &a, const MelConfig &b) {
    return a.feature_size == b.feature_size && a.sampling_rate == b.sampling_rate &&
           a.n_fft == b.n_fft && a.win_length == b.win_length &&
           a.hop_length == b.hop_length && a.preemphasis == b.preemphasis &&
           a.dither == b.dither && a.max_audio_clip_s == b.max_audio_clip_s &&
           a.overlap_chunk_second == b.overlap_chunk_second &&
           a.min_energy_window_samples == b.min_energy_window_samples;
}

std::mutex &plan_mutex() {
    static std::mutex mu;
    return mu;
}

std::vector<std::weak_ptr<const MelPlan>> &plan_cache() {
    static std::vector<std::weak_ptr<const MelPlan>> cache;
    return cache;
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

std::shared_ptr<const MelPlan> get_mel_plan(const MelConfig &cfg) {
    std::lock_guard<std::mutex> lock(plan_mutex());
    auto &cache = plan_cache();
    for (auto it = cache.begin(); it != cache.end();) {
        auto existing = it->lock();
        if (!existing) {
            it = cache.erase(it);
            continue;
        }
        if (same_config(existing->cfg, cfg)) return existing;
        ++it;
    }
    auto plan = std::make_shared<MelPlan>(build_mel_plan(cfg));
    cache.push_back(plan);
    while (cache.size() > 16) cache.erase(cache.begin());
    return plan;
}

bool compute_mel(const float *pcm, size_t n_samples, const MelConfig &cfg, MelResult &out,
                 std::string &err) {
    if (!pcm || n_samples == 0) {
        err = "empty PCM input";
        return false;
    }
    // Per-thread fast path keeps repeat standalone calls off the plan-cache mutex; the
    // worker path holds its own shared_ptr and never touches the cache while streaming.
    thread_local std::shared_ptr<const MelPlan> cached;
    if (!cached || !same_config(cached->cfg, cfg)) cached = get_mel_plan(cfg);
    return compute_mel(*cached, pcm, n_samples, out, err);
}

// Runtime ISA dispatch (default/AVX2/AVX-512) for the hot vector loops; exact arithmetic
// order is preserved via -ffp-contract=off so parity stays inside float rounding.
#if defined(__GNUC__) && !defined(__clang__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target_clones("default", "avx2", "avx512f")))
#endif
bool compute_mel(const MelPlan &plan, const float *pcm, size_t n_samples, MelResult &out,
                 std::string &err) {
    if (!pcm || n_samples == 0) { err = "empty PCM input"; return false; }
    if (!plan.valid) { err = "unsupported mel config"; return false; }
    const MelConfig &cfg = plan.cfg;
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
    const int n_bins = plan.n_bins;
    const int bins = plan.n_mels;
    const int win = plan.win;
    const int hop = plan.hop;
    const int left_pad = plan.left_pad;
    const int center_pad = plan.center_pad;
    const int fft_n = plan.fft_n;

    Scratch &sc = scratch();
    sc.x.resize(n_samples);
    float *xs = sc.x.data();
    // Deterministic dither (same splitmix64/Box-Muller stream as the reference) fused with
    // forward pre-emphasis. Transcendentals use ~1e-13-accurate local polynomials and are
    // evaluated in batches so the math loop vectorizes; the stream order stays identical.
    uint32_t nonfinite = 0;
    for (size_t i = 0; i < n_samples; ++i) {
        const uint32_t u = std::bit_cast<uint32_t>(pcm[i]);
        nonfinite |= uint32_t((u & 0x7f800000u) == 0x7f800000u);
    }
    if (nonfinite) { err = "non-finite PCM sample"; return false; }
    const bool use_dither = cfg.dither > 0.0;
    const bool use_preemph = cfg.preemphasis != 0.0;
    const float preemph_f = float(cfg.preemphasis);
    float prev = 0.0f;
    if (!use_dither) {
        for (size_t i = 0; i < n_samples; ++i) {
            const float in = pcm[i];
            xs[i] = (use_preemph && i > 0) ? (in - preemph_f * prev) : in;
            prev = in;
        }
    } else {
        uint64_t state = uint64_t(n_samples) ^ 0x243f6a8885a308d3ull;
        constexpr size_t kBatch = 64;
        double u1_buf[kBatch], u2_buf[kBatch], g0_buf[kBatch], g1_buf[kBatch];
        constexpr double kInv2p53 = 1.0 / 9007199254740992.0;
        size_t processed = 0;
        while (processed + 2 <= n_samples) {
            const size_t pairs = std::min(kBatch, (n_samples - processed) / 2);
            size_t j = 0;
            for (; j + 4 <= pairs; j += 4) {
                const uint64_t s1 = state + kSplitmixInc;
                const uint64_t s2 = s1 + kSplitmixInc;
                const uint64_t s3 = s2 + kSplitmixInc;
                const uint64_t s4 = s3 + kSplitmixInc;
                const uint64_t s5 = s4 + kSplitmixInc;
                const uint64_t s6 = s5 + kSplitmixInc;
                const uint64_t s7 = s6 + kSplitmixInc;
                state = s7 + kSplitmixInc;
                const uint64_t z1 = mix64(s1), z2 = mix64(s2);
                const uint64_t z3 = mix64(s3), z4 = mix64(s4);
                const uint64_t z5 = mix64(s5), z6 = mix64(s6);
                const uint64_t z7 = mix64(s7), z8 = mix64(state);
                u1_buf[j + 0] = (double(z1 >> 11) + 0.5) * kInv2p53;
                u2_buf[j + 0] = (double(z2 >> 11) + 0.5) * kInv2p53;
                u1_buf[j + 1] = (double(z3 >> 11) + 0.5) * kInv2p53;
                u2_buf[j + 1] = (double(z4 >> 11) + 0.5) * kInv2p53;
                u1_buf[j + 2] = (double(z5 >> 11) + 0.5) * kInv2p53;
                u2_buf[j + 2] = (double(z6 >> 11) + 0.5) * kInv2p53;
                u1_buf[j + 3] = (double(z7 >> 11) + 0.5) * kInv2p53;
                u2_buf[j + 3] = (double(z8 >> 11) + 0.5) * kInv2p53;
            }
            for (; j < pairs; ++j) {
                const uint64_t z1 = splitmix64(state);
                const uint64_t z2 = splitmix64(state);
                u1_buf[j] = (double(z1 >> 11) + 0.5) * kInv2p53;
                u2_buf[j] = (double(z2 >> 11) + 0.5) * kInv2p53;
            }
            for (size_t j = 0; j < pairs; ++j) {
                const double r = __builtin_sqrt(-2.0 * fast_log(u1_buf[j]));
                double s = 0.0, c = 0.0;
                fast_sincos_2pi(u2_buf[j], s, c);
                g0_buf[j] = r * c;
                g1_buf[j] = r * s;
            }
            for (size_t j = 0; j < pairs; ++j) {
                const size_t idx = processed + 2 * j;
                const float cur0 = pcm[idx] + float(cfg.dither * g0_buf[j]);
                xs[idx] = (use_preemph && idx > 0) ? (cur0 - preemph_f * prev) : cur0;
                prev = cur0;
                const float cur1 = pcm[idx + 1] + float(cfg.dither * g1_buf[j]);
                xs[idx + 1] = use_preemph ? (cur1 - preemph_f * prev) : cur1;
                prev = cur1;
            }
            processed += 2 * pairs;
        }
        if (processed < n_samples) {
            const double u1 = (double(splitmix64(state) >> 11) + 0.5) * kInv2p53;
            const double u2 = (double(splitmix64(state) >> 11) + 0.5) * kInv2p53;
            const double r = __builtin_sqrt(-2.0 * fast_log(u1));
            double s = 0.0, c = 0.0;
            fast_sincos_2pi(u2, s, c);
            (void)s;
            const float cur0 = pcm[processed] + float(cfg.dither * (r * c));
            xs[processed] = (use_preemph && processed > 0) ? (cur0 - preemph_f * prev) : cur0;
        }
    }

    out.frames = frames;
    out.valid_frames = valid;
    out.bins = bins;
    out.data.assign(size_t(frames) * size_t(bins), 0.0f);

    sc.re.resize(size_t(fft_n));
    sc.im.resize(size_t(fft_n));
    sc.power.resize(size_t(n_bins));
    sc.acc.resize(size_t(bins));
    sc.mean.assign(size_t(bins), 0.0);
    sc.var.assign(size_t(bins), 0.0);
    sc.stdv.resize(size_t(bins));
    double *__restrict re = sc.re.data();
    double *__restrict im = sc.im.data();
    double *__restrict power = sc.power.data();
    double *acc_buf = sc.acc.data();
    const float *win_tab = plan.window.data();
    const uint32_t *bitrev = plan.bitrev.data();
    const double *stage_cos = plan.fft_stage_cos.data();
    const double *stage_sin = plan.fft_stage_sin.data();
    const int *stage_off = plan.fft_stage_off.data();
    const double *unpack_cos = plan.unpack_cos.data();
    const double *unpack_sin = plan.unpack_sin.data();
    const int *mel_start = plan.mel_start.data();
    const int *mel_count = plan.mel_count.data();
    const int *mel_val_off = plan.mel_val_off.data();
    const double *mel_val = plan.mel_val.data();
    const int *mel_order = plan.mel_order.data();
    const int *mel_group_off = plan.mel_group_off.data();
    const int active_end = left_pad + win;
    const int fft_mid = fft_n / 2;
    const bool pack_pairs = plan.pack_pairs;
    const int pack_q_first = plan.pack_q_first;
    const int pack_q_last = plan.pack_q_last;
    // Sparse triangle mel bank grouped by exact tap count so each row runs a
    // compile-time unrolled dot product (no dynamic inner loop per mel bin).
    auto dot_group = [&]<int C>(int g) {
        for (int gi = mel_group_off[g]; gi < mel_group_off[g + 1]; ++gi) {
            const int m = mel_order[gi];
            const double *vv = mel_val + mel_val_off[m];
            const double *pw = power + mel_start[m];
            double acc = 0.0;
            for (int j = 0; j < C; ++j) acc += vv[j] * pw[j];
            acc_buf[m] = acc + kLogZeroGuard;
        }
    };

    for (int t = 0; t < valid; ++t) {
        // Pack the real frame as a half-length complex FFT input in bit-reversed order:
        // z[q] = a[2q] + i*a[2q+1]. Zero outside the centred Hann window via memset, then
        // write only the active pairs (both even/odd taps inside the window).
        const int64_t base = int64_t(t) * hop - center_pad;
        std::memset(re, 0, size_t(fft_n) * sizeof(double));
        std::memset(im, 0, size_t(fft_n) * sizeof(double));
        if (pack_pairs) {
            const int64_t first_idx = base + 2 * pack_q_first;
            const int64_t last_idx = base + 2 * pack_q_last + 1;
            if (first_idx >= 0 && last_idx < int64_t(n_samples)) {
                for (int q = pack_q_first; q <= pack_q_last; ++q) {
                    const int i0 = 2 * q - left_pad;
                    const int64_t idx = base + 2 * q;
                    const double r0 = double(xs[size_t(idx)] * win_tab[size_t(i0)]);
                    const double i1 = double(xs[size_t(idx + 1)] * win_tab[size_t(i0 + 1)]);
                    const uint32_t r = bitrev[size_t(q)];
                    re[r] = r0;
                    im[r] = i1;
                }
            } else {
                for (int q = pack_q_first; q <= pack_q_last; ++q) {
                    const int i0 = 2 * q - left_pad;
                    const int64_t idx = base + 2 * q;
                    const double r0 =
                        (idx >= 0 && idx < int64_t(n_samples))
                            ? double(xs[size_t(idx)] * win_tab[size_t(i0)])
                            : 0.0;
                    const double i1 =
                        (idx + 1 >= 0 && idx + 1 < int64_t(n_samples))
                            ? double(xs[size_t(idx + 1)] * win_tab[size_t(i0 + 1)])
                            : 0.0;
                    const uint32_t r = bitrev[size_t(q)];
                    re[r] = r0;
                    im[r] = i1;
                }
            }
        } else {
            for (int q = 0; q < fft_n; ++q) {
                const int p0 = 2 * q;
                const int p1 = p0 + 1;
                double r0 = 0.0;
                double i1 = 0.0;
                if (p0 >= left_pad && p0 < active_end) {
                    const int64_t idx = base + p0;
                    const float sample =
                        (idx >= 0 && idx < int64_t(n_samples)) ? xs[size_t(idx)] : 0.0f;
                    r0 = double(sample * win_tab[size_t(p0 - left_pad)]);
                }
                if (p1 >= left_pad && p1 < active_end) {
                    const int64_t idx = base + p1;
                    const float sample =
                        (idx >= 0 && idx < int64_t(n_samples)) ? xs[size_t(idx)] : 0.0f;
                    i1 = double(sample * win_tab[size_t(p1 - left_pad)]);
                }
                const uint32_t r = bitrev[size_t(q)];
                re[r] = r0;
                im[r] = i1;
            }
        }
        if (plan.fft_radix4) {
            // Radix-4 DIT: len=4 needs no twiddles, larger stages use W_len^{n0*j}.
            for (int i = 0; i < fft_n; i += 4) {
                const double a0r = re[i], a0i = im[i];
                const double a1r = re[i + 1], a1i = im[i + 1];
                const double a2r = re[i + 2], a2i = im[i + 2];
                const double a3r = re[i + 3], a3i = im[i + 3];
                const double s0r = a0r + a2r, s0i = a0i + a2i;
                const double d0r = a0r - a2r, d0i = a0i - a2i;
                const double s1r = a1r + a3r, s1i = a1i + a3i;
                const double d1r = a1r - a3r, d1i = a1i - a3i;
                re[i] = s0r + s1r;
                im[i] = s0i + s1i;
                re[i + 1] = d0r + d1i;
                im[i + 1] = d0i - d1r;
                re[i + 2] = s0r - s1r;
                im[i + 2] = s0i - s1i;
                re[i + 3] = d0r - d1i;
                im[i + 3] = d0i + d1r;
            }
            int stage = 1;
            for (int len = 16; len <= fft_n; len <<= 2, ++stage) {
                const int quarter = len >> 2;
                const int off = stage_off[stage];
                const double *c1 = stage_cos + off;
                const double *s1 = stage_sin + off;
                const double *c2 = c1 + quarter;
                const double *s2 = s1 + quarter;
                const double *c3 = c2 + quarter;
                const double *s3 = s2 + quarter;
                for (int i = 0; i < fft_n; i += len) {
                    for (int j = 0; j < quarter; ++j) {
                        const int a0 = i + j;
                        const int a1 = a0 + quarter;
                        const int a2 = a1 + quarter;
                        const int a3 = a2 + quarter;
                        const double a0r = re[a0], a0i = im[a0];
                        const double z1r = re[a1], z1i = im[a1];
                        const double z2r = re[a2], z2i = im[a2];
                        const double z3r = re[a3], z3i = im[a3];
                        const double a1r = z1r * c1[j] + z1i * s1[j];
                        const double a1i = z1i * c1[j] - z1r * s1[j];
                        const double a2r = z2r * c2[j] + z2i * s2[j];
                        const double a2i = z2i * c2[j] - z2r * s2[j];
                        const double a3r = z3r * c3[j] + z3i * s3[j];
                        const double a3i = z3i * c3[j] - z3r * s3[j];
                        const double s0r = a0r + a2r, s0i = a0i + a2i;
                        const double d0r = a0r - a2r, d0i = a0i - a2i;
                        const double t1r = a1r + a3r, t1i = a1i + a3i;
                        const double d1r = a1r - a3r, d1i = a1i - a3i;
                        re[a0] = s0r + t1r;
                        im[a0] = s0i + t1i;
                        re[a1] = d0r + d1i;
                        im[a1] = d0i - d1r;
                        re[a2] = s0r - t1r;
                        im[a2] = s0i - t1i;
                        re[a3] = d0r - d1i;
                        im[a3] = d0i + d1r;
                    }
                }
            }
        } else {
            // Radix-2 DIT fallback for FFT sizes with an odd number of bits.
            for (int i = 0; i < fft_n; i += 2) {
                const double ur = re[i], ui = im[i];
                const double vr = re[i + 1], vi = im[i + 1];
                re[i] = ur + vr;
                im[i] = ui + vi;
                re[i + 1] = ur - vr;
                im[i + 1] = ui - vi;
            }
            int stage = 1;
            for (int len = 4; len <= fft_n; len <<= 1, ++stage) {
                const int half = len >> 1;
                const double *twc = stage_cos + stage_off[stage];
                const double *tws = stage_sin + stage_off[stage];
                for (int i = 0; i < fft_n; i += len) {
                    for (int j = 0; j < half; ++j) {
                        const double wr = twc[j];
                        const double wi = -tws[j];
                        const int a = i + j;
                        const int b = a + half;
                        const double br = re[b] * wr - im[b] * wi;
                        const double bi = re[b] * wi + im[b] * wr;
                        const double ur = re[a];
                        const double ui = im[a];
                        re[a] = ur + br;
                        im[a] = ui + bi;
                        re[b] = ur - br;
                        im[b] = ui - bi;
                    }
                }
            }
        }
        // Unpack and square the real spectrum. Bin pairs (k, fft_n-k) share the same
        // Z[k], Z[fft_n-k] loads: X2 = conj(E - W*O), so both powers come from E +/- W*O.
        const double sum0 = re[0] + im[0];
        power[0] = sum0 * sum0;
        const double diff0 = re[0] - im[0];
        power[fft_n] = diff0 * diff0;
        {
            const double rr = re[fft_mid];
            const double ri = im[fft_mid];
            const double xr = rr + unpack_cos[size_t(fft_mid)] * ri;
            const double xi = -unpack_sin[size_t(fft_mid)] * ri;
            power[fft_mid] = xr * xr + xi * xi;
        }
        for (int k = 1; k < fft_mid; ++k) {
            const int mk = fft_n - k;
            const double zr = re[k], zi = im[k];
            const double zr2 = re[mk], zi2 = im[mk];
            const double er = 0.5 * (zr + zr2);
            const double ei = 0.5 * (zi - zi2);
            const double or_ = 0.5 * (zi + zi2);
            const double oi = -0.5 * (zr - zr2);
            const double wc = unpack_cos[size_t(k)];
            const double ws = unpack_sin[size_t(k)];
            const double u = wc * or_ + ws * oi;
            const double v = wc * oi - ws * or_;
            const double xr1 = er + u, xi1 = ei + v;
            const double xr2 = er - u, xi2 = ei - v;
            power[k] = xr1 * xr1 + xi1 * xi1;
            power[mk] = xr2 * xr2 + xi2 * xi2;
        }
        dot_group.operator()<0>(0);
        dot_group.operator()<1>(1);
        dot_group.operator()<2>(2);
        dot_group.operator()<3>(3);
        dot_group.operator()<4>(4);
        dot_group.operator()<5>(5);
        dot_group.operator()<6>(6);
        dot_group.operator()<7>(7);
        dot_group.operator()<8>(8);
        dot_group.operator()<9>(9);
        dot_group.operator()<10>(10);
        dot_group.operator()<11>(11);
        dot_group.operator()<12>(12);
        dot_group.operator()<13>(13);
        dot_group.operator()<14>(14);
        dot_group.operator()<15>(15);
        dot_group.operator()<16>(16);
        for (int gi = mel_group_off[17]; gi < mel_group_off[18]; ++gi) {
            const int m = mel_order[gi];
            const int count = mel_count[m];
            const double *vv = mel_val + mel_val_off[m];
            const double *pw = power + mel_start[m];
            double acc = 0.0;
            for (int j = 0; j < count; ++j) acc += vv[j] * pw[j];
            acc_buf[m] = acc + kLogZeroGuard;
        }
        float *dst = out.data.data() + size_t(t) * size_t(bins);
        for (int m = 0; m < bins; ++m) dst[m] = float(fast_log(acc_buf[m]));
    }
    // The trailing STFT frame (t == valid) is masked out in the reference extractor.
    // Per-mel-bin normalization over the valid frames only. Row-major passes keep the
    // per-bin summation order identical to the reference while streaming contiguous memory.
    double *mean = sc.mean.data();
    double *var = sc.var.data();
    double *stdv = sc.stdv.data();
    for (int t = 0; t < valid; ++t) {
        const float *row = out.data.data() + size_t(t) * size_t(bins);
        for (int m = 0; m < bins; ++m) mean[m] += double(row[m]);
    }
    for (int m = 0; m < bins; ++m) mean[m] /= double(valid);
    for (int t = 0; t < valid; ++t) {
        const float *row = out.data.data() + size_t(t) * size_t(bins);
        for (int m = 0; m < bins; ++m) {
            const double d = double(row[m]) - mean[m];
            var[m] += d * d;
        }
    }
    for (int m = 0; m < bins; ++m) {
        var[m] /= double(valid - 1);
        stdv[m] = std::sqrt(var[m]);
    }
    for (int t = 0; t < valid; ++t) {
        float *row = out.data.data() + size_t(t) * size_t(bins);
        for (int m = 0; m < bins; ++m)
            row[m] = float((double(row[m]) - mean[m]) / (stdv[m] + kNormEps));
    }
    out.mask.assign(size_t(frames), 1);
    out.mask[size_t(frames - 1)] = 0;
    return true;
}

size_t pick_quiet_split(const float *pcm, size_t n_samples, size_t chunk_samples,
                        size_t context_samples, int min_energy_window_samples) {
    const size_t search_start = chunk_samples > context_samples ? chunk_samples - context_samples : 0;
    const size_t search_end = std::min(chunk_samples, n_samples);
    size_t split = chunk_samples;
    if (search_end > search_start) {
        const size_t seg_len = search_end - search_start;
        const size_t minwin = size_t(std::max(1, min_energy_window_samples));
        if (seg_len <= minwin) {
            split = (search_start + search_end) / 2;
        } else {
            double min_energy = std::numeric_limits<double>::infinity();
            size_t quietest = search_start;
            const size_t upper = seg_len - minwin;
            for (size_t i = 0; i < upper; i += minwin) {
                double acc = 0.0;
                for (size_t j = 0; j < minwin; ++j) {
                    const double v = pcm[search_start + i + j];
                    acc += v * v;
                }
                const double energy = std::sqrt(acc / double(minwin));
                if (energy < min_energy) {
                    min_energy = energy;
                    quietest = search_start + i;
                }
            }
            split = quietest;
        }
    }
    return std::max<size_t>(1, std::min(split, n_samples));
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
        size_t split =
            idx + pick_quiet_split(pcm + idx, n_samples - idx, chunk_size, context,
                                   cfg.min_energy_window_samples);
        split = std::max(idx + 1, std::min(split, n_samples));
        out.push_back({idx, split});
        idx = split;
    }
    return out;
}

} // namespace hm::audio
