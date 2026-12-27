// Shared strict read-only safetensors header parser and mmap container for
// HaloMesh C++ subsystems (armor, audio, ocr, ocr/layout).
// Never writes or modifies weight files on disk.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace hm::st {

enum class Status {
    Ok = 0,
    Io,
    Weights,
    Oom,
    Numeric,
};

enum DtypeBit : uint32_t {
    kDtypeBf16 = 1u << 0,
    kDtypeF16 = 1u << 1,
    kDtypeF32 = 1u << 2,
    kDtypeF64 = 1u << 3,
    kDtypeI8 = 1u << 4,
    kDtypeU8 = 1u << 5,
    kDtypeI32 = 1u << 6,
    kDtypeU32 = 1u << 7,
    kDtypeI64 = 1u << 8,
    kDtypeU64 = 1u << 9,
    kDtypeF8E4M3 = 1u << 10,
    kDtypeF8E5M2 = 1u << 11,
    kDtypeBool = 1u << 12,
    kDtypeAllKnown = (1u << 13) - 1u,
};

struct ParseOptions {
    uint64_t min_file_size = 8;
    uint64_t max_header_bytes = 64ull * 1024ull * 1024ull;
    uint32_t allowed_dtypes = kDtypeAllKnown;
    bool require_alignment = false;
    bool check_overlap = false;
    bool require_full_coverage = false;
    bool require_end_matches_payload = false;
    bool require_nonempty = false;
    bool strict_metadata_object = false;
    int json_max_depth = 128;
};

struct Tensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t begin = 0; // byte offset relative to data_base
    uint64_t end = 0;   // exclusive byte offset relative to data_base
    uint64_t elements = 0;

    uint64_t nbytes() const { return end - begin; }
};

struct Header {
    std::map<std::string, Tensor, std::less<>> tensors;
    std::vector<std::string> tensor_order;
    uint64_t file_size = 0;
    uint64_t header_bytes = 0;
    uint64_t data_base = 0;
    uint64_t payload_bytes = 0;
    uint64_t data_end = 0;
};

// Configurable strict safetensors header reader.
Status read_header_ex(std::string_view path, Header &out, const ParseOptions &opts,
                      std::string &err);

// Convenience header reader with strict bounds, overflow, and duplicate-key checks.
bool read_header(std::string_view path, Header &out, std::string &err);

// Read-only in-place memory-mapped safetensors container (PROT_READ, MAP_PRIVATE).
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile &) = delete;
    MappedFile &operator=(const MappedFile &) = delete;
    MappedFile(MappedFile &&other) noexcept;
    MappedFile &operator=(MappedFile &&other) noexcept;

    Status open(std::string_view path, const ParseOptions &opts, bool mlock_pages,
                bool check_f32_finite, std::string &err);
    void close() noexcept;

    bool is_open() const noexcept { return base_ != nullptr; }
    const Header &header() const noexcept { return header_; }
    const uint8_t *file_bytes() const noexcept { return base_; }
    uint64_t file_size() const noexcept { return header_.file_size; }

    const Tensor *find(std::string_view name) const;
    const uint8_t *raw_data(const Tensor &t) const;
    const uint16_t *bf16_data(const Tensor &t, std::string &err) const;

private:
    Header header_;
    const uint8_t *base_ = nullptr;
    size_t map_size_ = 0;
    bool locked_ = false;
};

} // namespace hm::st
