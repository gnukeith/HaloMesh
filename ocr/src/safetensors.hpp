#pragma once

#include "halomesh_ocr.h"
#include "halomesh_safetensors.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace hm::ocr::st {

using TensorInfo = hm::st::Tensor;
using Header = hm::st::Header;

// Strict read-only safetensors header parser: validates header length bounds,
// rejects duplicate keys, verifies dtype/shape/overflow/offset extents and
// non-overlapping coverage across the entire payload.
hm_ocr_status_t read_header(std::string_view path, Header &out, std::string &err);

// Read-only in-place memory-mapped safetensors container. Preserves all weight
// bytes untouched (PROT_READ, MAP_PRIVATE). Never writes or modifies disk files.
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() = default;
    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;

    hm_ocr_status_t open(std::string_view path, bool mlock_pages, std::string &err);
    void close() { file_.close(); }

    bool is_open() const { return file_.is_open(); }
    const Header &header() const { return file_.header(); }
    const uint8_t *file_bytes() const { return file_.file_bytes(); }
    uint64_t file_size() const { return file_.file_size(); }

    const TensorInfo *find(const std::string &name) const { return file_.find(name); }
    const uint8_t *raw_data(const TensorInfo &t) const { return file_.raw_data(t); }
    const uint16_t *bf16_data(const TensorInfo &t, std::string &err) const {
        return file_.bf16_data(t, err);
    }

private:
    hm::st::MappedFile file_;
};

} // namespace hm::ocr::st
