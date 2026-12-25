#pragma once

#include "halomesh_ocr.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm::ocr::st {

struct TensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0; // byte offset relative to data_base
    uint64_t end = 0;   // exclusive byte offset relative to data_base
    uint64_t elements = 0;

    uint64_t nbytes() const { return end - begin; }
};

struct Header {
    uint64_t file_size = 0;
    uint64_t header_bytes = 0;
    uint64_t data_base = 0;
    uint64_t payload_bytes = 0;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::string> tensor_order;
};

// Strict read-only safetensors header parser: validates header length bounds,
// rejects duplicate keys, verifies dtype/shape/overflow/offset extents and
// non-overlapping coverage across the entire payload.
hm_ocr_status_t read_header(std::string_view path, Header &out, std::string &err);

// Read-only in-place memory-mapped safetensors container. Preserves all weight
// bytes untouched (PROT_READ, MAP_PRIVATE). Never writes or modifies disk files.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;

    hm_ocr_status_t open(std::string_view path, bool mlock_pages, std::string &err);
    void close();

    bool is_open() const { return base_ != nullptr; }
    const Header &header() const { return header_; }
    const uint8_t *file_bytes() const { return base_; }
    uint64_t file_size() const { return header_.file_size; }

    const TensorInfo *find(const std::string &name) const;
    const uint8_t *raw_data(const TensorInfo &t) const;
    const uint16_t *bf16_data(const TensorInfo &t, std::string &err) const;

private:
    Header header_;
    const uint8_t *base_ = nullptr;
    size_t map_size_ = 0;
    bool locked_ = false;
};

} // namespace hm::ocr::st
