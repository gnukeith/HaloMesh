#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace hm::st {

struct Tensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

struct Header {
    std::map<std::string, Tensor> tensors;
    uint64_t data_base = 0;
    uint64_t file_size = 0;
};

// Reads + validates the safetensors header and per-tensor byte ranges.
bool read_header(std::string_view path, Header &out, std::string &err);

} // namespace hm::st
