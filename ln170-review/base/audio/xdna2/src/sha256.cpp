#include "sha256.hpp"

#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace hm::audio::xdna2 {

namespace {

constexpr uint32_t kRoundConstants[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u,
};

constexpr uint32_t rotr(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

char lower_hex(char c) {
    return (c >= 'A' && c <= 'F') ? char(c - 'A' + 'a') : c;
}

} // namespace

Sha256::Sha256() {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        const size_t o = size_t(i) * 4;
        w[i] = (uint32_t(block[o]) << 24) | (uint32_t(block[o + 1]) << 16) |
               (uint32_t(block[o + 2]) << 8) | uint32_t(block[o + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kRoundConstants[i] + w[i];
        const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const uint8_t *data, size_t len) {
    if (!data || len == 0) return;
    total_bits_ += uint64_t(len) * 8ull;
    size_t pos = 0;
    if (buffer_len_ > 0) {
        const size_t take = (64 - buffer_len_ < len) ? (64 - buffer_len_) : len;
        std::memcpy(buffer_ + buffer_len_, data, take);
        buffer_len_ += take;
        pos += take;
        if (buffer_len_ == 64) {
            transform(buffer_);
            buffer_len_ = 0;
        }
    }
    while (pos + 64 <= len) {
        transform(data + pos);
        pos += 64;
    }
    if (pos < len) {
        buffer_len_ = len - pos;
        std::memcpy(buffer_, data + pos, buffer_len_);
    }
}

std::array<uint8_t, 32> Sha256::finish() {
    buffer_[buffer_len_++] = 0x80u;
    if (buffer_len_ > 56) {
        std::memset(buffer_ + buffer_len_, 0, 64 - buffer_len_);
        transform(buffer_);
        buffer_len_ = 0;
    }
    std::memset(buffer_ + buffer_len_, 0, 56 - buffer_len_);
    for (int i = 0; i < 8; ++i)
        buffer_[56 + i] = uint8_t((total_bits_ >> (56 - i * 8)) & 0xffu);
    transform(buffer_);
    buffer_len_ = 0;

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[size_t(i) * 4 + 0] = uint8_t((state_[i] >> 24) & 0xffu);
        out[size_t(i) * 4 + 1] = uint8_t((state_[i] >> 16) & 0xffu);
        out[size_t(i) * 4 + 2] = uint8_t((state_[i] >> 8) & 0xffu);
        out[size_t(i) * 4 + 3] = uint8_t(state_[i] & 0xffu);
    }
    return out;
}

std::string sha256_hex(const uint8_t *data, size_t len) {
    Sha256 h;
    h.update(data, len);
    const auto digest = h.finish();
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2] = kHex[(digest[i] >> 4) & 0xfu];
        out[i * 2 + 1] = kHex[digest[i] & 0xfu];
    }
    return out;
}

bool sha256_file_hex(const std::string &path, std::string &out_hex, std::string &err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open file for SHA-256: " + path;
        return false;
    }
    Sha256 h;
    uint8_t buf[65536];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof(buf));
        if (r == 0) break;
        if (r < 0) {
            ::close(fd);
            err = "read failed while hashing: " + path;
            return false;
        }
        h.update(buf, size_t(r));
    }
    ::close(fd);
    const auto digest = h.finish();
    static constexpr char kHex[] = "0123456789abcdef";
    out_hex.assign(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out_hex[i * 2] = kHex[(digest[i] >> 4) & 0xfu];
        out_hex[i * 2 + 1] = kHex[digest[i] & 0xfu];
    }
    return true;
}

bool constant_time_hex_equal(const std::string &a, const std::string &b) {
    if (a.size() != 64 || b.size() != 64) return false;
    uint8_t diff = 0;
    for (size_t i = 0; i < 64; ++i) {
        const char ca = lower_hex(a[i]);
        const char cb = lower_hex(b[i]);
        diff |= uint8_t(ca ^ cb);
    }
    return diff == 0;
}

} // namespace hm::audio::xdna2
