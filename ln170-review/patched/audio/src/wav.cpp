#include "wav.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace hm::audio {

namespace {

constexpr size_t kMaxWavBytes = 64ull * 1024 * 1024;
constexpr uint32_t kMaxSamples = HM_AUDIO_SAMPLE_RATE * 3600u; // 1 hour cap

uint16_t u16(const uint8_t *p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

} // namespace

bool parse_wav_bytes(const uint8_t *bytes, size_t size, WavData &out, std::string &err) {
    out = WavData{};
    if (!bytes || size < 12) { err = "WAV too short"; return false; }
    if (size > kMaxWavBytes) { err = "WAV exceeds 64 MiB cap"; return false; }
    if (std::memcmp(bytes, "RIFF", 4) != 0 || std::memcmp(bytes + 8, "WAVE", 4) != 0) {
        err = "not a RIFF/WAVE file";
        return false;
    }
    const uint32_t riff_size = u32(bytes + 4);
    if (uint64_t(riff_size) + 8 > size) { err = "RIFF size exceeds file"; return false; }

    bool have_fmt = false, have_data = false;
    uint16_t format = 0, channels = 0, bits = 0, block_align = 0;
    uint32_t sample_rate = 0;
    const uint8_t *data = nullptr;
    uint32_t data_bytes = 0;
    size_t pos = 12;
    while (pos + 8 <= size) {
        const uint8_t *hdr = bytes + pos;
        const uint32_t chunk_size = u32(hdr + 4);
        const size_t body = pos + 8;
        if (body + chunk_size > size) { err = "truncated WAV chunk"; return false; }
        if (std::memcmp(hdr, "fmt ", 4) == 0) {
            if (have_fmt) { err = "duplicate fmt chunk"; return false; }
            if (chunk_size < 16) { err = "short fmt chunk"; return false; }
            format = u16(bytes + body);
            channels = u16(bytes + body + 2);
            sample_rate = u32(bytes + body + 4);
            block_align = u16(bytes + body + 12);
            bits = u16(bytes + body + 14);
            if (format == 0xfffe) { err = "WAVE_FORMAT_EXTENSIBLE is not supported"; return false; }
            have_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            if (have_data) { err = "duplicate data chunk"; return false; }
            data = bytes + body;
            data_bytes = chunk_size;
            have_data = true;
        }
        size_t next = body + chunk_size + (chunk_size & 1u);
        if (next > size) next = size;
        pos = next;
    }
    if (!have_fmt || !have_data) { err = "WAV missing fmt or data chunk"; return false; }
    if (sample_rate != HM_AUDIO_SAMPLE_RATE) {
        err = "WAV must be 16 kHz (got " + std::to_string(sample_rate) + " Hz)";
        return false;
    }
    if (channels != 1 && channels != 2) { err = "WAV must be mono or stereo"; return false; }
    const size_t bytes_per_sample =
        (format == 1 && bits == 16) ? 2 : ((format == 3 && bits == 32) ? 4 : 0);
    if (bytes_per_sample == 0) { err = "WAV must be PCM16 or float32"; return false; }
    const size_t frame_bytes = size_t(channels) * bytes_per_sample;
    if (block_align != frame_bytes) { err = "WAV block_align mismatch"; return false; }
    if (data_bytes % block_align != 0) { err = "WAV data chunk is not whole frames"; return false; }
    const size_t frames = size_t(data_bytes) / frame_bytes;
    if (frames == 0 || frames > kMaxSamples) { err = "WAV sample count out of bounds"; return false; }
    out.pcm.resize(frames);
    for (size_t i = 0; i < frames; ++i) {
        float acc = 0.0f;
        for (int c = 0; c < channels; ++c) {
            const uint8_t *p = data + i * frame_bytes + size_t(c) * bytes_per_sample;
            float v;
            if (format == 1) {
                int16_t s = int16_t(u16(p));
                v = float(s) / 32768.0f;
            } else {
                uint32_t u = u32(p);
                std::memcpy(&v, &u, sizeof(v));
                if (!std::isfinite(v)) { err = "non-finite float32 WAV sample"; return false; }
            }
            acc += v;
        }
        out.pcm[i] = acc / float(channels);
    }
    out.sample_rate = int(sample_rate);
    out.channels = int(channels);
    return true;
}

bool read_wav(const std::string &path, WavData &out, std::string &err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open WAV: " + path; return false; }
    std::streamoff len = f.tellg();
    if (len < 0 || uint64_t(len) > kMaxWavBytes) { err = "WAV size out of bounds"; return false; }
    std::vector<uint8_t> buf(static_cast<size_t>(len));
    f.seekg(0);
    if (!buf.empty() && !f.read(reinterpret_cast<char *>(buf.data()), len)) {
        err = "failed reading WAV";
        return false;
    }
    return parse_wav_bytes(buf.data(), buf.size(), out, err);
}

} // namespace hm::audio
