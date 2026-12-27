// Read-only unmodified safetensors mmap loader for native FP32 PP-DocLayoutV4.
#pragma once

#include "halomesh_ocr.h"
#include "halomesh_safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace hm::layout {

enum class DType : uint8_t {
    F32 = 0,
    I64 = 1,
};

struct TensorView {
    DType dtype = DType::F32;
    std::vector<uint64_t> shape;
    uint64_t begin = 0;    // offset from data_base
    uint64_t end = 0;      // exclusive offset from data_base
    uint64_t elements = 0; // product of shape (1 for 0-D scalar)
    const void *data = nullptr;

    const float *f32() const { return static_cast<const float *>(data); }
    const int64_t *i64() const { return static_cast<const int64_t *>(data); }
};

class SafeTensorsFile {
public:
    SafeTensorsFile() = default;
    ~SafeTensorsFile() = default;

    SafeTensorsFile(const SafeTensorsFile &) = delete;
    SafeTensorsFile &operator=(const SafeTensorsFile &) = delete;
    SafeTensorsFile(SafeTensorsFile &&other) noexcept
        : file_(std::move(other.file_)),
          f32_count_(other.f32_count_),
          i64_count_(other.i64_count_),
          tensors_(std::move(other.tensors_)) {
        other.f32_count_ = 0;
        other.i64_count_ = 0;
    }
    SafeTensorsFile &operator=(SafeTensorsFile &&other) noexcept {
        if (this != &other) {
            file_ = std::move(other.file_);
            f32_count_ = other.f32_count_;
            i64_count_ = other.i64_count_;
            tensors_ = std::move(other.tensors_);
            other.f32_count_ = 0;
            other.i64_count_ = 0;
        }
        return *this;
    }

    // Maps `path` read-only (PROT_READ, MAP_PRIVATE) and strictly validates:
    // - regular file, valid header length <= 64 MiB, valid JSON header
    // - ONLY F32 and I64 dtypes allowed (fails closed on BF16/F16/I8/F64/etc.)
    // - exact byte extent match, alignment, non-overlapping spans within file
    // - optional full-tensor finite check on all F32 payloads
    hm_ocr_status_t open(std::string_view path, bool check_f32_finite, std::string &err);
    void close() noexcept;

    bool is_open() const noexcept { return file_.is_open(); }
    uint64_t file_size() const noexcept { return file_.header().file_size; }
    uint64_t header_bytes() const noexcept { return file_.header().header_bytes; }
    uint64_t payload_bytes() const noexcept { return file_.header().payload_bytes; }
    uint32_t f32_count() const noexcept { return f32_count_; }
    uint32_t i64_count() const noexcept { return i64_count_; }
    const std::unordered_map<std::string, TensorView> &tensors() const noexcept { return tensors_; }

    const TensorView *find(std::string_view name) const;

    // Strict lookup: returns HM_OCR_OK and sets *out iff tensor exists, has
    // exact dtype F32, and matches expected_shape element-for-element.
    hm_ocr_status_t require_f32(std::string_view name,
                                const std::vector<uint64_t> &expected_shape,
                                const TensorView **out,
                                std::string &err) const;

    hm_ocr_status_t require_i64_scalar(std::string_view name,
                                       const TensorView **out,
                                       std::string &err) const;

private:
    hm::st::MappedFile file_;
    uint32_t f32_count_ = 0;
    uint32_t i64_count_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;
};

} // namespace hm::layout
