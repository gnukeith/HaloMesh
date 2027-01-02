#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace hm::audio::xdna2 {

class Sha256 {
public:
    Sha256();
    void update(const uint8_t *data, size_t len);
    std::array<uint8_t, 32> finish();

private:
    void transform(const uint8_t block[64]);

    uint32_t state_[8];
    uint64_t total_bits_ = 0;
    uint8_t buffer_[64]{};
    size_t buffer_len_ = 0;
};

std::string sha256_hex(const uint8_t *data, size_t len);
bool sha256_file_hex(const std::string &path, std::string &out_hex, std::string &err);
bool constant_time_hex_equal(const std::string &a, const std::string &b);

} // namespace hm::audio::xdna2
