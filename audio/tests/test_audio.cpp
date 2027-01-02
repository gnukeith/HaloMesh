#include "halomesh_audio.h"
#include "../src/mel.hpp"
#include "../src/safetensors.hpp"
#include "../src/validate.hpp"
#include "../src/wav.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {

uint16_t f32_to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

template <typename T>
void put(std::vector<uint8_t> &b, T v) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}
void tag(std::vector<uint8_t> &b, const char *t) {
    b.insert(b.end(), t, t + 4);
}

std::vector<uint8_t> make_wav(int channels, int rate, int bits, int format,
                              const std::vector<uint8_t> &data) {
    std::vector<uint8_t> b;
    tag(b, "RIFF");
    put<uint32_t>(b, 0);
    tag(b, "WAVE");
    tag(b, "fmt ");
    put<uint32_t>(b, 16);
    put<uint16_t>(b, uint16_t(format));
    put<uint16_t>(b, uint16_t(channels));
    put<uint32_t>(b, uint32_t(rate));
    put<uint32_t>(b, uint32_t(rate * channels * bits / 8));
    put<uint16_t>(b, uint16_t(channels * bits / 8));
    put<uint16_t>(b, uint16_t(bits));
    tag(b, "data");
    put<uint32_t>(b, uint32_t(data.size()));
    b.insert(b.end(), data.begin(), data.end());
    if (data.size() & 1) b.push_back(0);
    uint32_t riff = uint32_t(b.size() - 8);
    std::memcpy(b.data() + 4, &riff, 4);
    return b;
}

bool read_tensor_at(const std::string &path, uint64_t base, const hm::st::Tensor &t,
                    std::vector<uint8_t> &out) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    out.resize(size_t(t.end - t.begin));
    size_t got = 0;
    while (got < out.size()) {
        ssize_t r = ::pread(fd, out.data() + got, out.size() - got, off_t(base + t.begin + got));
        if (r <= 0) { ::close(fd); return false; }
        got += size_t(r);
    }
    ::close(fd);
    return true;
}

// Frozen copy of the original frontend, kept only as the parity oracle for the plan-based
// implementation. It must stay independent of MelPlan/CSR/real-FFT changes.
struct RefCx {
    double re = 0.0, im = 0.0;
};

RefCx ref_mul(const RefCx &a, const RefCx &b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

void ref_fft(std::vector<RefCx> &a, const std::vector<double> &cos_tab,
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
                RefCx w{cos_tab[size_t(idx)], -sin_tab[size_t(idx)]};
                RefCx u = a[size_t(i + j)];
                RefCx v = ref_mul(a[size_t(i + j + half)], w);
                a[size_t(i + j)] = {u.re + v.re, u.im + v.im};
                a[size_t(i + j + half)] = {u.re - v.re, u.im - v.im};
            }
        }
    }
}

uint64_t ref_splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

bool reference_compute_mel(const float *pcm, size_t n_samples, const hm::audio::MelConfig &cfg,
                           hm::audio::MelResult &out, std::string &err) {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kLogZeroGuard = 5.9604644775390625e-08;
    constexpr double kNormEps = 1e-5;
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
    if (cfg.dither > 0.0) {
        uint64_t state = uint64_t(n_samples) ^ 0x243f6a8885a308d3ull;
        bool have_spare = false;
        double spare = 0.0;
        for (size_t i = 0; i < n_samples; ++i) {
            double g = 0.0;
            if (have_spare) {
                g = spare;
                have_spare = false;
            } else {
                double u1 = (double(ref_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double u2 = (double(ref_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                double r = std::sqrt(-2.0 * std::log(u1));
                g = r * std::cos(2.0 * kPi * u2);
                spare = r * std::sin(2.0 * kPi * u2);
                have_spare = true;
            }
            x[i] += float(cfg.dither * g);
        }
    }
    if (cfg.preemphasis != 0.0) {
        for (size_t i = n_samples - 1; i > 0; --i)
            x[i] = x[i] - float(cfg.preemphasis) * x[i - 1];
    }
    const std::vector<float> window = hm::audio::hann_window(win);
    const std::vector<float> fb = hm::audio::mel_filterbank(cfg);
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
    std::vector<RefCx> buf(static_cast<size_t>(n_fft));
    std::vector<double> power(static_cast<size_t>(n_bins));
    std::vector<double> logmel(static_cast<size_t>(cfg.feature_size));

    for (int t = 0; t < valid; ++t) {
        std::fill(buf.begin(), buf.end(), RefCx{});
        for (int i = 0; i < win; ++i) {
            int64_t idx = int64_t(t) * cfg.hop_length - center_pad + left_pad + i;
            float sample = 0.0f;
            if (idx >= 0 && idx < int64_t(n_samples)) sample = x[size_t(idx)];
            buf[size_t(left_pad + i)].re = double(sample * window[size_t(i)]);
        }
        ref_fft(buf, cos_tab, sin_tab);
        for (int k = 0; k < n_bins; ++k)
            power[size_t(k)] =
                buf[size_t(k)].re * buf[size_t(k)].re + buf[size_t(k)].im * buf[size_t(k)].im;
        for (int m = 0; m < cfg.feature_size; ++m) {
            double acc = 0.0;
            const float *row = fb.data() + size_t(m) * size_t(n_bins);
            for (int k = 0; k < n_bins; ++k) acc += double(row[k]) * power[size_t(k)];
            logmel[size_t(m)] = std::log(acc + kLogZeroGuard);
        }
        float *dst = out.data.data() + size_t(t) * size_t(cfg.feature_size);
        for (int m = 0; m < cfg.feature_size; ++m) dst[m] = float(logmel[size_t(m)]);
    }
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

std::vector<float> make_clip(size_t n_samples) {
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> pcm(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
        const double t = double(i) / 16000.0;
        pcm[i] = float(0.35 * std::sin(2.0 * kPi * 440.0 * t) +
                       0.20 * std::sin(2.0 * kPi * 1320.0 * t +
                                   0.4 * std::sin(2.0 * kPi * 2.5 * t)) +
                       0.08 * std::sin(2.0 * kPi * 2900.0 * t));
    }
    return pcm;
}

void test_mel_parity(const hm::audio::MelConfig &cfg) {
    const size_t lengths[] = {size_t(8000), size_t(80000), size_t(560000)};
    for (size_t n : lengths) {
        std::vector<float> pcm = make_clip(n);
        hm::audio::MelResult ref, got;
        std::string err;
        CHECK(reference_compute_mel(pcm.data(), pcm.size(), cfg, ref, err));
        CHECK(hm::audio::compute_mel(pcm.data(), pcm.size(), cfg, got, err));
        CHECK(got.frames == ref.frames && got.valid_frames == ref.valid_frames &&
              got.bins == ref.bins);
        CHECK(got.data.size() == ref.data.size());
        CHECK(got.mask == ref.mask);
        double max_abs_diff = 0.0;
        for (size_t i = 0; i < got.data.size(); ++i)
            max_abs_diff = std::max(max_abs_diff, double(std::fabs(got.data[i] - ref.data[i])));
        CHECK(max_abs_diff < 1e-5);
    }
}

void test_wav() {
    std::vector<uint8_t> data;
    put<int16_t>(data, 0);
    put<int16_t>(data, 16384);
    put<int16_t>(data, -16384);
    put<int16_t>(data, -32768);
    auto wav = make_wav(1, 16000, 16, 1, data);
    hm::audio::WavData out;
    std::string err;
    CHECK(hm::audio::parse_wav_bytes(wav.data(), wav.size(), out, err));
    CHECK(out.sample_rate == 16000 && out.channels == 1 && out.pcm.size() == 4);
    CHECK(out.pcm[0] == 0.0f && out.pcm[1] == 0.5f && out.pcm[2] == -0.5f && out.pcm[3] == -1.0f);

    // Stereo averages channels; float32 accepted.
    std::vector<uint8_t> fd;
    put<float>(fd, 0.5f); put<float>(fd, 1.0f);
    put<float>(fd, -0.5f); put<float>(fd, -0.5f);
    auto fwav = make_wav(2, 16000, 32, 3, fd);
    CHECK(hm::audio::parse_wav_bytes(fwav.data(), fwav.size(), out, err));
    CHECK(out.channels == 2 && out.pcm.size() == 2);
    CHECK(std::fabs(out.pcm[0] - 0.75f) < 1e-6f && std::fabs(out.pcm[1] + 0.5f) < 1e-6f);

    // Bounds / malformed WAVs fail with an error.
    auto bad = wav;
    bad.resize(bad.size() - 2);
    CHECK(!hm::audio::parse_wav_bytes(bad.data(), bad.size(), out, err));
    CHECK(!err.empty());
    auto bad_rate = make_wav(1, 8000, 16, 1, data);
    CHECK(!hm::audio::parse_wav_bytes(bad_rate.data(), bad_rate.size(), out, err));
    auto bad_bits = make_wav(1, 16000, 24, 1, data);
    CHECK(!hm::audio::parse_wav_bytes(bad_bits.data(), bad_bits.size(), out, err));
    auto bad_ch = make_wav(3, 16000, 16, 1, data);
    CHECK(!hm::audio::parse_wav_bytes(bad_ch.data(), bad_ch.size(), out, err));
    std::vector<uint8_t> empty;
    auto empty_wav = make_wav(1, 16000, 16, 1, empty);
    CHECK(!hm::audio::parse_wav_bytes(empty_wav.data(), empty_wav.size(), out, err));
    std::vector<uint8_t> odd;
    put<int16_t>(odd, 1);
    auto odd_wav = make_wav(1, 16000, 16, 1, odd);
    // Remove the fmt chunk's data size mismatch by truncating the data payload.
    odd_wav.resize(odd_wav.size() - 3);
    CHECK(!hm::audio::parse_wav_bytes(odd_wav.data(), odd_wav.size(), out, err));
    std::vector<uint8_t> nanf;
    put<float>(nanf, NAN);
    auto nan_wav = make_wav(1, 16000, 32, 3, nanf);
    CHECK(!hm::audio::parse_wav_bytes(nan_wav.data(), nan_wav.size(), out, err));
}

void test_mel_math(const hm::audio::MelConfig &cfg) {
    hm::audio::MelConfig c = cfg;
    c.dither = 0.0;
    const int n = 1600;
    std::vector<float> x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        double t = double(i) / 16000.0;
        x[size_t(i)] = float(0.5 * std::sin(2.0 * 3.14159265358979323846 * 1000.0 * t) +
                             0.2 * std::sin(2.0 * 3.14159265358979323846 * 3000.0 * t));
    }
    hm::audio::MelResult res;
    std::string err;
    CHECK(hm::audio::compute_mel(x.data(), x.size(), c, res, err));
    CHECK(res.frames == 11 && res.valid_frames == 10 && res.bins == 128);
    CHECK(res.data.size() == size_t(11 * 128));
    CHECK(res.mask.size() == 11);
    CHECK(res.mask[9] == 1 && res.mask[10] == 0);
    for (int m = 0; m < 128; ++m) CHECK(res.data[size_t(10 * 128 + m)] == 0.0f);
    // Expected values from an independent NumPy float64 reference of the HF extractor.
    struct Ref { int f, m; float v; };
    const Ref refs[] = {
        {0, 0, 1.893105f}, {0, 10, 2.052570f}, {0, 32, 2.537840f}, {0, 64, 2.101814f},
        {0, 100, 2.163515f}, {0, 127, 2.294245f}, {1, 0, -0.015618f}, {1, 10, 0.693971f},
        {5, 32, -0.523094f}, {9, 127, 0.688088f},
    };
    for (const auto &r : refs) {
        float got = res.data[size_t(r.f * 128 + r.m)];
        CHECK(std::fabs(got - r.v) < 2e-3f);
    }
    // Per-bin normalization over valid frames: mean 0, sample std ~1.
    for (int m = 0; m < 128; ++m) {
        double mean = 0.0;
        for (int f = 0; f < 10; ++f) mean += res.data[size_t(f * 128 + m)];
        mean /= 10.0;
        CHECK(std::fabs(mean) < 1e-4);
    }
    // Silence normalizes to all zeros.
    std::vector<float> zeros(size_t(n), 0.0f);
    hm::audio::MelResult zres;
    CHECK(hm::audio::compute_mel(zeros.data(), zeros.size(), c, zres, err));
    for (float v : zres.data) CHECK(v == 0.0f);
    // Dither is deterministic and tiny.
    hm::audio::MelConfig dc = cfg;
    dc.dither = 1e-5;
    hm::audio::MelResult d1, d2;
    CHECK(hm::audio::compute_mel(x.data(), x.size(), dc, d1, err));
    CHECK(hm::audio::compute_mel(x.data(), x.size(), dc, d2, err));
    CHECK(d1.data == d2.data);
    float maxd = 0.0f;
    for (size_t i = 0; i < d1.data.size(); ++i)
        maxd = std::max(maxd, std::fabs(d1.data[i] - res.data[i]));
    CHECK(maxd < 5e-2f); // dither 1e-5 stays small through normalization
    // Bounds.
    CHECK(!hm::audio::compute_mel(x.data(), 100, c, res, err));
    hm::audio::MelConfig shortc = c;
    shortc.max_audio_clip_s = 0.05;
    CHECK(!hm::audio::compute_mel(x.data(), x.size(), shortc, res, err));
}

void test_chunking(const hm::audio::MelConfig &cfg) {
    const int sr = 16000;
    const size_t chunk = size_t(cfg.max_audio_clip_s * sr);
    std::vector<float> pcm(size_t(sr * 40), 0.25f);
    // Make a quiet 0.1 s window at 32.0 s.
    for (size_t i = size_t(sr * 32); i < size_t(sr * 32 + 1600); ++i) pcm[i] = 0.0f;
    auto chunks = hm::audio::split_pcm_chunks(pcm.data(), pcm.size(), cfg);
    CHECK(chunks.size() == 2);
    CHECK(chunks[0].begin == 0);
    CHECK(chunks[0].end == size_t(sr * 32));
    CHECK(chunks[1].begin == chunks[0].end);
    CHECK(chunks[1].end == pcm.size());
    CHECK(chunks[0].end - chunks[0].begin <= chunk);
    auto one = hm::audio::split_pcm_chunks(pcm.data(), size_t(sr * 10), cfg);
    CHECK(one.size() == 1 && one[0].begin == 0 && one[0].end == size_t(sr * 10));

    // Packet-boundary invariance across exact 35.0 s (chunk = 560,000 samples):
    // retaining 1-sample lookahead (buf.size() > chunk) must match offline split_pcm_chunks
    // regardless of whether packet 1 lands on exactly 560,000 or 400,000 samples.
    auto stream_cuts = [&](const std::vector<size_t> &packet_sizes) {
        std::vector<float> buf;
        std::vector<size_t> cut_lens;
        size_t pos = 0;
        for (size_t psz : packet_sizes) {
            buf.insert(buf.end(), pcm.begin() + std::ptrdiff_t(pos),
                       pcm.begin() + std::ptrdiff_t(pos + psz));
            pos += psz;
            while (buf.size() > chunk) {
                auto cs = hm::audio::split_pcm_chunks(buf.data(), buf.size(), cfg);
                CHECK(!cs.empty());
                cut_lens.push_back(cs[0].end);
                buf.erase(buf.begin(), buf.begin() + std::ptrdiff_t(cs[0].end));
            }
        }
        if (!buf.empty()) cut_lens.push_back(buf.size());
        return cut_lens;
    };
    auto cuts_exact_35s = stream_cuts({chunk, pcm.size() - chunk});
    auto cuts_25s = stream_cuts({size_t(sr * 25), pcm.size() - size_t(sr * 25)});
    auto cuts_oneshot = stream_cuts({pcm.size()});
    CHECK(cuts_exact_35s == cuts_oneshot);
    CHECK(cuts_25s == cuts_oneshot);
    CHECK(cuts_exact_35s.size() == 2 && cuts_exact_35s[0] == size_t(sr * 32));
}

void test_tts_hook() {
    char err[256] = {0};
    float pcm[8] = {0};
    size_t used = 0;
    hm_audio_status_t st = hm_tts_synthesize(nullptr, "hello", "en", pcm, 8, &used, err, sizeof(err));
    CHECK(st == HM_AUDIO_ERR_UNSUPPORTED);
    CHECK(std::strstr(err, "no TTS model") != nullptr);
    hm_tts_vtable_t vt{};
    vt.abi_version = HM_AUDIO_ABI_VERSION;
    vt.synthesize = [](void *, const char *, const char *, float *out, size_t cap, size_t *samples,
                       char *, size_t) -> hm_audio_status_t {
        if (cap < 1) return HM_AUDIO_ERR_INVALID;
        out[0] = 0.25f;
        *samples = 1;
        return HM_AUDIO_OK;
    };
    st = hm_tts_synthesize(&vt, "hello", "en", pcm, 8, &used, err, sizeof(err));
    CHECK(st == HM_AUDIO_OK && used == 1 && pcm[0] == 0.25f);
}

#ifndef HALOMESH_MOCK_BACKEND
#define HALOMESH_MOCK_BACKEND ""
#endif

struct FakeModel {
    std::string dir;
};

FakeModel make_fake_model() {
    char tmpl[] = "/tmp/hm_audio_test_XXXXXX";
    char *mk = ::mkdtemp(tmpl);
    CHECK(mk != nullptr);
    FakeModel fm{mk};
    {
        std::ofstream f(fm.dir + "/config.json", std::ios::binary);
        f << R"({"model_type":"cohere_asr_v2","dtype":"bfloat16",)"
             R"("encoder_config":{"hidden_size":768,"num_hidden_layers":24,)"
             R"("num_mel_bins":128,"subsampling_factor":8},)"
             R"("decoder_config":{"vocab_size":16384,"hidden_size":1024,"num_hidden_layers":4},)"
             R"("alignment_head_config":{"hidden_size":256,"kernel_size":5}})";
        CHECK(f.good());
    }
    {
        std::ofstream f(fm.dir + "/processor_config.json", std::ios::binary);
        f << R"({"feature_extractor":{"feature_size":128,"sampling_rate":16000,)"
             R"("n_fft":512,"win_length":400,"hop_length":160,"preemphasis":0.97,)"
             R"("dither":1e-05,"max_audio_clip_s":35,"overlap_chunk_second":5}})";
        CHECK(f.good());
    }
    struct TensorShape {
        std::string name;
        std::vector<uint64_t> shape;
    };
    std::vector<TensorShape> tensors = {
        {"preprocessor.featurizer.fb", {1, 128, 257}},
        {"preprocessor.featurizer.window", {400}},
        {"encoder.final_norm.weight", {768}},
        {"transf_decoder._decoder.embedding.token_embedding.weight", {16384, 1024}},
        {"aux_ctc.boundary_head.out.weight", {2, 256, 1}},
        {"aux_ctc.heads.8.net.1.weight", {14965, 768, 1}},
        {"aux_ctc.boundary_head.mel_proj.weight", {256, 128, 5}},
    };
    for (int i = 0; i < 24; ++i)
        tensors.push_back(
            {"encoder.layers." + std::to_string(i) + ".self_attn.linear_q.weight", {1}});
    for (int i = 0; i < 4; ++i)
        tensors.push_back({"transf_decoder._decoder.layers." + std::to_string(i) +
                               ".self_attention.q_proj.weight",
                           {1}});
    std::ostringstream hdr;
    hdr << "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        uint64_t elements = 1;
        for (uint64_t d : tensors[i].shape) elements *= d;
        const uint64_t bytes = elements * 2;
        if (i > 0) hdr << ",";
        hdr << '"' << tensors[i].name << "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t d = 0; d < tensors[i].shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << tensors[i].shape[d];
        }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        offset += bytes;
    }
    hdr << "}";
    const std::string hjson = hdr.str();
    const uint64_t hlen = uint64_t(hjson.size());
    const std::string st_path = fm.dir + "/model.safetensors";
    {
        std::ofstream f(st_path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(&hlen), 8);
        f.write(hjson.data(), std::streamsize(hjson.size()));
        CHECK(f.good());
    }
    CHECK(::truncate(st_path.c_str(), off_t(8 + hlen + offset)) == 0);
    return fm;
}

struct ChunkLog {
    std::vector<std::string> pieces;
    std::vector<int> indices;
};

void record_chunk(void *user, const char *text, int chunk_index) {
    auto *log = static_cast<ChunkLog *>(user);
    log->pieces.emplace_back(text);
    log->indices.push_back(chunk_index);
}

int chunk_frames(const std::string &piece) {
    CHECK(!piece.empty() && piece[0] == 'F');
    size_t pos = 1;
    int v = 0;
    while (pos < piece.size() && piece[pos] >= '0' && piece[pos] <= '9') {
        v = v * 10 + (piece[pos] - '0');
        ++pos;
    }
    CHECK(pos > 1 && pos < piece.size() && piece[pos] == ':');
    return v;
}

std::vector<float> make_speech(size_t n, double freq, float amp) {
    constexpr double kPi = 3.14159265358979323846;
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = float(amp * std::sin(2.0 * kPi * freq * double(i) / 16000.0));
    return out;
}

void test_stream_vad(hm_audio_worker_t *worker) {
    ChunkLog log;
    hm_audio_stream_options_t opts{};
    opts.target_chunk_ms = 3000;
    opts.silence_ms = 350;
    opts.silence_rms_threshold = 0.02f;
    opts.min_speech_ms = 400;
    hm_audio_options_t tx{};
    tx.language = "fr";
    tx.transcript_mode = HM_AUDIO_CLEAN;
    opts.options = &tx;
    hm_audio_stream_t *stream = nullptr;
    char err[256] = {0};
    CHECK(hm_audio_stream_begin_ex(worker, &opts, record_chunk, &log, &stream, err, sizeof(err)) ==
          HM_AUDIO_OK);
    CHECK(stream != nullptr);
    std::vector<float> pcm = make_speech(size_t(12800), 500.0, 0.4f); // 800 ms speech
    pcm.resize(size_t(19200), 0.0f);                                 // + 400 ms silence
    constexpr size_t kPacket = 1000;
    for (size_t pos = 0; pos < pcm.size(); pos += kPacket) {
        const size_t n = std::min(kPacket, pcm.size() - pos);
        CHECK(hm_audio_stream_push(stream, pcm.data() + pos, n, err, sizeof(err)) == HM_AUDIO_OK);
    }
    // 1.2 s of audio triggers immediately on the 350 ms pause, long before finish.
    CHECK(log.pieces.size() == 1);
    CHECK(log.indices.size() == 1 && log.indices[0] == 0);
    CHECK(log.pieces[0] == "F81:fr:1");
    char out[512] = {0};
    size_t used = 0;
    CHECK(hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(std::string(out) == "F81:fr:1");
    CHECK(log.pieces.size() == 1);
    CHECK(used == std::strlen(out));
    CHECK(hm_audio_stream_push(stream, pcm.data(), 1000, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    CHECK(hm_audio_stream_flush(stream, err, sizeof(err)) == HM_AUDIO_ERR_INVALID);
    hm_audio_stream_free(stream);

    // Default opts == nullptr selects the low-latency preset (3 s cap, 350 ms pause).
    ChunkLog dlog;
    hm_audio_stream_t *def = nullptr;
    CHECK(hm_audio_stream_begin_ex(worker, nullptr, record_chunk, &dlog, &def, err, sizeof(err)) ==
          HM_AUDIO_OK);
    CHECK(def != nullptr);
    std::vector<float> def_pcm = make_speech(size_t(8000), 500.0, 0.4f); // 500 ms speech
    def_pcm.resize(def_pcm.size() + size_t(5600), 0.0f);                 // + 350 ms silence
    CHECK(hm_audio_stream_push(def, def_pcm.data(), def_pcm.size(), err, sizeof(err)) ==
          HM_AUDIO_OK);
    CHECK(dlog.pieces.size() == 1);
    CHECK(dlog.pieces[0] == "F51:auto:0");
    CHECK(hm_audio_stream_finish(def, out, sizeof(out), &used, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(std::string(out) == "F51:auto:0");
    hm_audio_stream_free(def);
}

void test_stream_continuous_cap(hm_audio_worker_t *worker) {
    const size_t target_samples = size_t(24000); // 1500 ms
    std::vector<float> pcm = make_speech(size_t(160000), 440.0, 0.35f); // 10 s continuous
    for (size_t i = 20800; i < 22400; ++i) pcm[i] = 0.0f;              // 0.1 s quiet dip
    ChunkLog log;
    hm_audio_stream_options_t opts{};
    opts.target_chunk_ms = 1500;
    opts.silence_ms = 350;
    opts.silence_rms_threshold = 0.02f;
    opts.min_speech_ms = 400;
    hm_audio_stream_t *stream = nullptr;
    char err[256] = {0};
    CHECK(hm_audio_stream_begin_ex(worker, &opts, record_chunk, &log, &stream, err, sizeof(err)) ==
          HM_AUDIO_OK);
    constexpr size_t kPacket = 1000;
    for (size_t pos = 0; pos < pcm.size(); pos += kPacket) {
        const size_t n = std::min(kPacket, pcm.size() - pos);
        CHECK(hm_audio_stream_push(stream, pcm.data() + pos, n, err, sizeof(err)) == HM_AUDIO_OK);
    }
    CHECK(log.pieces.size() == 7);
    CHECK(log.pieces[0] == "F131:auto:0"); // quietest split at 1.30 s (20800 samples)
    for (size_t i = 1; i < log.pieces.size(); ++i) CHECK(log.pieces[i] == "F121:auto:0");
    for (size_t i = 0; i < log.pieces.size(); ++i) {
        CHECK(log.indices[i] == int(i));
        CHECK(size_t(chunk_frames(log.pieces[i]) - 1) * 160 <= target_samples);
    }
    char out[1024] = {0};
    size_t used = 0;
    CHECK(hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(log.pieces.size() == 8);
    CHECK(log.pieces[7] == "F151:auto:0"); // 24000-sample tail
    CHECK(log.indices[7] == 7);
    for (size_t i = 0; i < log.pieces.size(); ++i)
        CHECK(size_t(chunk_frames(log.pieces[i]) - 1) * 160 <= target_samples);
    CHECK(std::string(out).find("F131:auto:0") == 0);
    hm_audio_stream_free(stream);
}

void test_stream_legacy_parity(hm_audio_worker_t *worker) {
    std::vector<float> pcm(size_t(640000), 0.25f); // 40 s
    for (size_t i = size_t(512000); i < size_t(513600); ++i) pcm[i] = 0.0f;
    auto run = [&](bool use_ex, bool one_push, ChunkLog &log, std::string &text) {
        hm_audio_stream_t *stream = nullptr;
        char err[256] = {0};
        if (use_ex) {
            hm_audio_stream_options_t opts{};
            opts.target_chunk_ms = 35000;
            opts.silence_ms = -1; // VAD disabled: exact legacy chunker
            CHECK(hm_audio_stream_begin_ex(worker, &opts, record_chunk, &log, &stream, err,
                                           sizeof(err)) == HM_AUDIO_OK);
        } else {
            CHECK(hm_audio_stream_begin(worker, record_chunk, &log, &stream, err, sizeof(err)) ==
                  HM_AUDIO_OK);
        }
        CHECK(stream != nullptr);
        if (one_push) {
            CHECK(hm_audio_stream_push(stream, pcm.data(), pcm.size(), err, sizeof(err)) ==
                  HM_AUDIO_OK);
        } else {
            constexpr size_t kPacket = 100000;
            for (size_t pos = 0; pos < pcm.size(); pos += kPacket) {
                const size_t n = std::min(kPacket, pcm.size() - pos);
                CHECK(hm_audio_stream_push(stream, pcm.data() + pos, n, err, sizeof(err)) ==
                      HM_AUDIO_OK);
            }
        }
        char out[256] = {0};
        size_t used = 0;
        CHECK(hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err)) ==
              HM_AUDIO_OK);
        CHECK(used == std::strlen(out));
        text = out;
        hm_audio_stream_free(stream);
        CHECK(log.pieces.size() == 2);
        CHECK(log.pieces[0] == "F3201:auto:0"); // 512000 samples
        CHECK(log.pieces[1] == "F801:auto:0");  // 128000 samples
        CHECK(log.indices.size() == 2 && log.indices[0] == 0 && log.indices[1] == 1);
        CHECK(text == "F3201:auto:0 F801:auto:0");
    };
    ChunkLog l1, l2, l3;
    std::string t1, t2, t3;
    run(false, false, l1, t1);
    run(true, false, l2, t2);
    run(false, true, l3, t3);
    CHECK(t1 == t2 && t2 == t3);
}

void test_stream_flush_and_options(hm_audio_worker_t *worker) {
    char err[256] = {0};
    auto expect_invalid = [&](const hm_audio_stream_options_t &opts) {
        hm_audio_stream_t *s = reinterpret_cast<hm_audio_stream_t *>(0x1);
        std::memset(err, 0, sizeof(err));
        CHECK(hm_audio_stream_begin_ex(worker, &opts, nullptr, nullptr, &s, err, sizeof(err)) ==
              HM_AUDIO_ERR_INVALID);
        CHECK(s == nullptr);
        CHECK(err[0] != '\0');
    };
    hm_audio_stream_options_t o{};
    o.target_chunk_ms = 1499;
    expect_invalid(o);
    o.target_chunk_ms = 35001;
    expect_invalid(o);
    o.target_chunk_ms = -1;
    expect_invalid(o);
    o = hm_audio_stream_options_t{};
    o.silence_ms = 10;
    expect_invalid(o);
    o.silence_ms = 4000;
    expect_invalid(o);
    o = hm_audio_stream_options_t{};
    o.min_speech_ms = 10;
    expect_invalid(o);
    o.min_speech_ms = 4000;
    expect_invalid(o);
    o = hm_audio_stream_options_t{};
    o.silence_rms_threshold = -0.1f;
    expect_invalid(o);
    o.silence_rms_threshold = 1.5f;
    expect_invalid(o);
    o.silence_rms_threshold = std::numeric_limits<float>::quiet_NaN();
    expect_invalid(o);
    o = hm_audio_stream_options_t{};
    hm_audio_options_t long_tx{};
    const std::string long_lang(40, 'x');
    long_tx.language = long_lang.c_str();
    o.options = &long_tx;
    expect_invalid(o);

    // Flush force-emits buffered audio and keeps the stream usable.
    ChunkLog flog;
    hm_audio_stream_t *stream = nullptr;
    CHECK(hm_audio_stream_begin_ex(worker, nullptr, record_chunk, &flog, &stream, err,
                                   sizeof(err)) == HM_AUDIO_OK);
    CHECK(hm_audio_stream_flush(stream, err, sizeof(err)) == HM_AUDIO_OK); // empty
    CHECK(flog.pieces.empty());
    std::vector<float> speech = make_speech(size_t(8000), 500.0, 0.4f);
    CHECK(hm_audio_stream_push(stream, speech.data(), speech.size(), err, sizeof(err)) ==
          HM_AUDIO_OK);
    CHECK(flog.pieces.empty()); // 500 ms speech, no pause yet
    CHECK(hm_audio_stream_flush(stream, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(flog.pieces.size() == 1 && flog.pieces[0] == "F51:auto:0");
    CHECK(hm_audio_stream_push(stream, speech.data(), speech.size(), err, sizeof(err)) ==
          HM_AUDIO_OK);
    char out[256] = {0};
    size_t used = 0;
    CHECK(hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(flog.pieces.size() == 2 && flog.pieces[1] == "F51:auto:0");
    CHECK(std::string(out) == "F51:auto:0 F51:auto:0");
    hm_audio_stream_free(stream);

    // silence_ms < 0 disables VAD: 1.2 s of speech+silence waits for finish.
    ChunkLog nlog;
    hm_audio_stream_options_t no_vad{};
    no_vad.target_chunk_ms = 3000;
    no_vad.silence_ms = -1;
    CHECK(hm_audio_stream_begin_ex(worker, &no_vad, record_chunk, &nlog, &stream, err,
                                   sizeof(err)) == HM_AUDIO_OK);
    std::vector<float> one = make_speech(size_t(12800), 500.0, 0.4f);
    one.resize(size_t(19200), 0.0f);
    CHECK(hm_audio_stream_push(stream, one.data(), one.size(), err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(nlog.pieces.empty());
    CHECK(hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(nlog.pieces.size() == 1 && nlog.pieces[0] == "F121:auto:0");
    hm_audio_stream_free(stream);

    // Fail-closed NPU checks stay intact even with the mock plug-in present.
    std::memset(err, 0, sizeof(err));
    CHECK(hm_audio_probe_npu("/nonexistent/accel0", HALOMESH_MOCK_BACKEND, err, sizeof(err)) ==
          HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(std::strstr(err, "fallback") != nullptr);
    std::memset(err, 0, sizeof(err));
    CHECK(hm_audio_probe_npu("/dev/null", "/nonexistent/libhalomesh_audio_xdna2.so", err,
                             sizeof(err)) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(std::strstr(err, "fallback") != nullptr);
}

struct MockStats {
    void *handle = nullptr;
    int (*unload_count)() = nullptr;
    int (*transcribe_count)() = nullptr;
    int (*after_unload_count)() = nullptr;

    MockStats() {
        handle = ::dlopen(HALOMESH_MOCK_BACKEND, RTLD_NOW | RTLD_LOCAL);
        CHECK(handle != nullptr);
        unload_count = reinterpret_cast<int (*)()>(::dlsym(handle, "hm_mock_unload_count"));
        transcribe_count = reinterpret_cast<int (*)()>(::dlsym(handle, "hm_mock_transcribe_count"));
        after_unload_count =
            reinterpret_cast<int (*)()>(::dlsym(handle, "hm_mock_transcribe_after_unload_count"));
        CHECK(unload_count && transcribe_count && after_unload_count);
    }

    ~MockStats() {
        if (handle) ::dlclose(handle);
    }

    int unloads() const { return unload_count(); }
    int transcribes() const { return transcribe_count(); }
    int after_unload() const { return after_unload_count(); }
};

void test_backend_error_propagation(hm_audio_worker_t *worker) {
    std::vector<float> pcm = make_speech(size_t(16000), 440.0, 0.4f);
    hm_audio_options_t tx{};
    tx.language = "mock-error";
    tx.transcript_mode = HM_AUDIO_VERBATIM;
    char out[512] = {0};
    size_t used = 0;
    char err[256] = {0};
    hm_audio_status_t st = hm_audio_transcribe_pcm(worker, pcm.data(), pcm.size(), &tx, out,
                                                   sizeof(out), &used, err, sizeof(err));
    CHECK(st == HM_AUDIO_ERR_BACKEND);
    CHECK(std::strstr(err, "mock backend injected deterministic failure") != nullptr);

    ChunkLog log;
    hm_audio_stream_options_t opts{};
    opts.target_chunk_ms = 1500;
    opts.silence_ms = -1;
    opts.options = &tx;
    hm_audio_stream_t *stream = nullptr;
    std::memset(err, 0, sizeof(err));
    CHECK(hm_audio_stream_begin_ex(worker, &opts, record_chunk, &log, &stream, err, sizeof(err)) ==
          HM_AUDIO_OK);
    std::vector<float> longer = make_speech(size_t(32000), 440.0, 0.4f);
    std::memset(err, 0, sizeof(err));
    st = hm_audio_stream_push(stream, longer.data(), longer.size(), err, sizeof(err));
    CHECK(st == HM_AUDIO_ERR_BACKEND);
    CHECK(std::strstr(err, "mock backend injected deterministic failure") != nullptr);
    hm_audio_stream_free(stream);
}

void test_auto_lid_default_chunk_floor(hm_audio_worker_t *worker) {
    ChunkLog log;
    hm_audio_stream_t *stream = nullptr;
    char err[256] = {0};
    CHECK(hm_audio_stream_begin_ex(worker, nullptr, record_chunk, &log, &stream, err,
                                   sizeof(err)) == HM_AUDIO_OK);
    CHECK(stream != nullptr);
    std::vector<float> pcm = make_speech(size_t(12 * 16000), 440.0, 0.35f);
    constexpr size_t kPacket = 1600;
    for (size_t pos = 0; pos < pcm.size(); pos += kPacket) {
        const size_t n = std::min(kPacket, pcm.size() - pos);
        CHECK(hm_audio_stream_push(stream, pcm.data() + pos, n, err, sizeof(err)) == HM_AUDIO_OK);
    }
    CHECK(!log.pieces.empty());
    for (const std::string &piece : log.pieces) {
        const int frames = chunk_frames(piece);
        const size_t duration_ms = size_t(frames - 1) * 10;
        CHECK(duration_ms >= 4000);
    }
    char out[1024] = {0};
    size_t used = 0;
    CHECK(hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err)) == HM_AUDIO_OK);
    hm_audio_stream_free(stream);
}

void test_safe_close_free_order() {
    MockStats stats;
    FakeModel fm = make_fake_model();
    hm_audio_config_t acfg{};
    acfg.model_dir = fm.dir.c_str();
    acfg.npu_backend_lib = HALOMESH_MOCK_BACKEND;
    acfg.device_path = "/dev/null";
    char err[256] = {0};
    hm_audio_worker_t *worker = nullptr;
    CHECK(hm_audio_worker_open(&acfg, &worker, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(worker != nullptr);
    hm_audio_stream_t *stream = nullptr;
    CHECK(hm_audio_stream_begin(worker, nullptr, nullptr, &stream, err, sizeof(err)) ==
          HM_AUDIO_OK);
    CHECK(stream != nullptr);
    hm_audio_worker_close(worker);

    // The stream may outlive its worker reference; it must either fail closed
    // or stay safely backed by a live worker, and it must never call the
    // unloaded backend or touch freed worker state.
    std::vector<float> pcm = make_speech(size_t(8000), 440.0, 0.4f);
    (void)hm_audio_stream_push(stream, pcm.data(), pcm.size(), err, sizeof(err));
    char out[512] = {0};
    size_t used = 0;
    (void)hm_audio_stream_finish(stream, out, sizeof(out), &used, err, sizeof(err));
    CHECK(stats.after_unload() == 0);
    hm_audio_stream_free(stream);
    CHECK(stats.unloads() == 1);

    std::error_code ec;
    std::filesystem::remove_all(fm.dir, ec);
    CHECK(!ec);
}

void test_streaming() {
    FakeModel fm = make_fake_model();
    hm_audio_config_t acfg{};
    acfg.model_dir = fm.dir.c_str();
    acfg.npu_backend_lib = HALOMESH_MOCK_BACKEND;
    acfg.device_path = "/dev/null";
    char err[256] = {0};
    hm_audio_worker_t *worker = nullptr;
    CHECK(hm_audio_worker_open(&acfg, &worker, err, sizeof(err)) == HM_AUDIO_OK);
    CHECK(worker != nullptr);
    test_stream_vad(worker);
    test_stream_continuous_cap(worker);
    test_stream_legacy_parity(worker);
    test_stream_flush_and_options(worker);
    test_auto_lid_default_chunk_floor(worker);
    test_backend_error_propagation(worker);
    hm_audio_worker_close(worker);
    std::error_code ec;
    std::filesystem::remove_all(fm.dir, ec);
    CHECK(!ec);
}

void test_real_model(const std::string &dir) {
    hm::audio::MelConfig cfg;
    std::string err;
    CHECK(hm::audio::load_mel_config(dir, cfg, err));
    CHECK(cfg.feature_size == 128 && cfg.sampling_rate == 16000 && cfg.n_fft == 512 &&
          cfg.win_length == 400 && cfg.hop_length == 160);
    CHECK(std::fabs(cfg.preemphasis - 0.97) < 1e-9);
    CHECK(std::fabs(cfg.dither - 1e-5) < 1e-12);
    CHECK(std::fabs(cfg.max_audio_clip_s - 35.0) < 1e-9);
    CHECK(std::fabs(cfg.overlap_chunk_second - 5.0) < 1e-9);

    hm_audio_model_info_t info{};
    hm_audio_status_t st = hm_audio_validate_model(dir.c_str(), &info, nullptr, 0);
    // Re-run through the C ABI with an error buffer.
    char errbuf[256] = {0};
    st = hm_audio_validate_model(dir.c_str(), &info, errbuf, sizeof(errbuf));
    CHECK(st == HM_AUDIO_OK);
    CHECK(info.total_tensors == 939);
    CHECK(info.bf16_tensors == 915);
    CHECK(info.i64_counters == 24);
    CHECK(info.file_size == 912147414ull);
    CHECK(info.sample_rate == 16000 && info.mel_bins == 128);
    CHECK(info.encoder_layers == 24 && info.decoder_layers == 4);
    CHECK(std::fabs(info.max_audio_clip_s - 35.0) < 1e-9);

    // Computed mel filterbank and Hann window must match the untouched BF16 tensors on disk.
    hm::st::Header h;
    CHECK(hm::st::read_header(dir + "/model.safetensors", h, err));
    std::vector<uint8_t> raw;
    CHECK(read_tensor_at(dir + "/model.safetensors", h.data_base,
                         h.tensors.at("preprocessor.featurizer.fb"), raw));
    std::vector<float> fb = hm::audio::mel_filterbank(cfg);
    CHECK(raw.size() == fb.size() * 2);
    for (size_t i = 0; i < fb.size(); ++i) {
        uint16_t stored;
        std::memcpy(&stored, raw.data() + i * 2, 2);
        uint16_t got = f32_to_bf16(fb[i]);
        // Signed zero is preserved as -0.0 in the exported tensor.
        CHECK(got == stored || (fb[i] == 0.0f && (stored & 0x7fffu) == 0));
    }
    CHECK(read_tensor_at(dir + "/model.safetensors", h.data_base,
                         h.tensors.at("preprocessor.featurizer.window"), raw));
    std::vector<float> win = hm::audio::hann_window(cfg.win_length);
    CHECK(raw.size() == win.size() * 2);
    for (size_t i = 0; i < win.size(); ++i) {
        uint16_t stored;
        std::memcpy(&stored, raw.data() + i * 2, 2);
        CHECK(f32_to_bf16(win[i]) == stored);
    }

    // Real 16 kHz mono WAV from the model repository.
    hm::audio::WavData wav;
    CHECK(hm::audio::read_wav(dir + "/tests/audio/en_us-1671__row_000110.wav", wav, err));
    CHECK(wav.sample_rate == 16000 && wav.channels == 1 && wav.pcm.size() > 100000);
    double duration = double(wav.pcm.size()) / 16000.0;
    CHECK(std::fabs(duration - 10.02) < 0.2);
    for (size_t i = 0; i < wav.pcm.size(); i += 997)
        CHECK(std::isfinite(wav.pcm[i]));

    // NPU-absent fail-closed behavior on this dev PC (no /dev/accel/accel0).
    struct stat dstat {};
    bool npu_present = ::stat("/dev/accel/accel0", &dstat) == 0;
    if (!npu_present) {
        char nerr[256] = {0};
        CHECK(hm_audio_probe_npu(nullptr, nullptr, nerr, sizeof(nerr)) ==
              HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(std::strstr(nerr, "XDNA 2 NPU") != nullptr);
        CHECK(std::strstr(nerr, "/dev/accel/accel0") != nullptr);
        CHECK(std::strstr(nerr, "fallback") != nullptr);
        hm_audio_config_t acfg{};
        acfg.model_dir = dir.c_str();
        hm_audio_worker_t *worker = reinterpret_cast<hm_audio_worker_t *>(0x1);
        std::memset(nerr, 0, sizeof(nerr));
        CHECK(hm_audio_worker_open(&acfg, &worker, nerr, sizeof(nerr)) ==
              HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(worker == nullptr);
        CHECK(std::strstr(nerr, "XDNA 2 NPU") != nullptr);
    }
}

} // namespace

int main() {
    hm::audio::MelConfig cfg; // default matches processor_config.json
    test_wav();
    test_mel_math(cfg);
    test_mel_parity(cfg);
    test_chunking(cfg);
    test_tts_hook();
    test_streaming();
    test_safe_close_free_order();

    const char *env = std::getenv("HALOMESH_COHERE_MODEL");
    if (env && *env) {
        test_real_model(env);
    } else {
        std::printf("audio real-model checks skipped (set HALOMESH_COHERE_MODEL)\n");
    }
    std::printf("audio_unit: ok\n");
    return 0;
}
