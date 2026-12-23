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
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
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
    test_chunking(cfg);
    test_tts_hook();

    const char *env = std::getenv("HALOMESH_COHERE_MODEL");
    if (env && *env) {
        test_real_model(env);
    } else {
        std::printf("audio real-model checks skipped (set HALOMESH_COHERE_MODEL)\n");
    }
    std::printf("audio_unit: ok\n");
    return 0;
}
