#include "safetensors.hpp"
#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hm::layout {

namespace {

constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a == 0 || b == 0) {
        out = 0;
        return false;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) return true;
    out = a * b;
    return false;
}

std::string format_shape(const std::vector<uint64_t> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    s += "]";
    return s;
}

} // namespace

SafeTensorsFile::~SafeTensorsFile() { close(); }

SafeTensorsFile::SafeTensorsFile(SafeTensorsFile &&other) noexcept
    : mapped_(other.mapped_),
      mapped_len_(other.mapped_len_),
      file_size_(other.file_size_),
      header_bytes_(other.header_bytes_),
      payload_bytes_(other.payload_bytes_),
      f32_count_(other.f32_count_),
      i64_count_(other.i64_count_),
      tensors_(std::move(other.tensors_)) {
    other.mapped_ = nullptr;
    other.mapped_len_ = 0;
    other.file_size_ = 0;
    other.header_bytes_ = 0;
    other.payload_bytes_ = 0;
    other.f32_count_ = 0;
    other.i64_count_ = 0;
}

SafeTensorsFile &SafeTensorsFile::operator=(SafeTensorsFile &&other) noexcept {
    if (this != &other) {
        close();
        mapped_ = other.mapped_;
        mapped_len_ = other.mapped_len_;
        file_size_ = other.file_size_;
        header_bytes_ = other.header_bytes_;
        payload_bytes_ = other.payload_bytes_;
        f32_count_ = other.f32_count_;
        i64_count_ = other.i64_count_;
        tensors_ = std::move(other.tensors_);
        other.mapped_ = nullptr;
        other.mapped_len_ = 0;
        other.file_size_ = 0;
        other.header_bytes_ = 0;
        other.payload_bytes_ = 0;
        other.f32_count_ = 0;
        other.i64_count_ = 0;
    }
    return *this;
}

void SafeTensorsFile::close() noexcept {
    tensors_.clear();
    if (mapped_ != nullptr) {
        ::munmap(mapped_, mapped_len_);
        mapped_ = nullptr;
    }
    mapped_len_ = 0;
    file_size_ = 0;
    header_bytes_ = 0;
    payload_bytes_ = 0;
    f32_count_ = 0;
    i64_count_ = 0;
}

hm_ocr_status_t SafeTensorsFile::open(std::string_view path, bool check_f32_finite, std::string &err) {
    close();
    std::string p(path);
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open safetensors file: " + p;
        return HM_OCR_ERR_IO;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        err = "fstat failed for safetensors file: " + p;
        return HM_OCR_ERR_IO;
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 16) {
        ::close(fd);
        err = "safetensors path is not a valid regular file: " + p;
        return HM_OCR_ERR_WEIGHTS;
    }
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);
    if (fsize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        ::close(fd);
        err = "safetensors file exceeds address space";
        return HM_OCR_ERR_OOM;
    }

    void *ptr = ::mmap(nullptr, static_cast<size_t>(fsize), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) {
        err = "mmap failed for safetensors file: " + p;
        return HM_OCR_ERR_IO;
    }

    mapped_ = ptr;
    mapped_len_ = static_cast<size_t>(fsize);
    file_size_ = fsize;

    const auto *bytes = static_cast<const uint8_t *>(mapped_);
    uint64_t hlen = 0;
    std::memcpy(&hlen, bytes, sizeof(hlen));
    if (hlen == 0 || hlen > kMaxHeaderBytes || hlen > fsize - 8u) {
        close();
        err = "invalid safetensors header length";
        return HM_OCR_ERR_WEIGHTS;
    }
    header_bytes_ = hlen;
    const uint64_t data_base = 8u + hlen;
    payload_bytes_ = fsize - data_base;

    json::Value root;
    try {
        std::string_view hdr_view(reinterpret_cast<const char *>(bytes + 8), static_cast<size_t>(hlen));
        root = json::parse(hdr_view);
    } catch (const std::exception &e) {
        close();
        err = std::string("malformed safetensors header JSON: ") + e.what();
        return HM_OCR_ERR_WEIGHTS;
    }
    if (root.kind != json::Value::Kind::Object) {
        close();
        err = "safetensors header root must be a JSON object";
        return HM_OCR_ERR_WEIGHTS;
    }

    struct Span {
        uint64_t begin;
        uint64_t end;
        std::string name;
    };
    std::vector<Span> spans;
    spans.reserve(root.object_keys.size());

    for (size_t i = 0; i < root.object_keys.size(); ++i) {
        const std::string &name = root.object_keys[i];
        const json::Value &entry = root.object_values[i];
        if (name == "__metadata__") {
            if (entry.kind != json::Value::Kind::Object) {
                close();
                err = "safetensors __metadata__ must be an object";
                return HM_OCR_ERR_WEIGHTS;
            }
            continue;
        }
        if (entry.kind != json::Value::Kind::Object) {
            close();
            err = "tensor entry is not an object: " + name;
            return HM_OCR_ERR_WEIGHTS;
        }

        TensorView tv;
        size_t elem_size = 0;
        size_t elem_align = 0;
        try {
            std::string_view dt = entry.at("dtype").as_string();
            if (dt == "F32") {
                tv.dtype = DType::F32;
                elem_size = 4;
                elem_align = alignof(float);
                ++f32_count_;
            } else if (dt == "I64") {
                tv.dtype = DType::I64;
                elem_size = 8;
                elem_align = alignof(int64_t);
                ++i64_count_;
            } else {
                close();
                err = "unsupported non-FP32/I64 tensor dtype '" + std::string(dt) + "' in " + name;
                return HM_OCR_ERR_WEIGHTS;
            }

            const json::Value &shape = entry.at("shape");
            if (shape.kind != json::Value::Kind::Array) {
                close();
                err = "tensor shape is not an array: " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            uint64_t elems = 1;
            tv.shape.reserve(shape.array.size());
            for (const auto &d : shape.array) {
                int64_t dim = d.as_int();
                if (dim < 0) {
                    close();
                    err = "negative tensor dimension in " + name;
                    return HM_OCR_ERR_WEIGHTS;
                }
                uint64_t udim = static_cast<uint64_t>(dim);
                if (mul_overflow_u64(elems, udim, elems)) {
                    close();
                    err = "tensor element count overflow in " + name;
                    return HM_OCR_ERR_WEIGHTS;
                }
                tv.shape.push_back(udim);
            }
            tv.elements = elems;

            const json::Value &offs = entry.at("data_offsets");
            if (offs.kind != json::Value::Kind::Array || offs.array.size() != 2) {
                close();
                err = "invalid data_offsets in " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            int64_t b = offs.array[0].as_int();
            int64_t e = offs.array[1].as_int();
            if (b < 0 || e < b) {
                close();
                err = "negative or inverted data_offsets in " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            tv.begin = static_cast<uint64_t>(b);
            tv.end = static_cast<uint64_t>(e);
        } catch (const std::exception &ex) {
            close();
            err = "bad tensor metadata for " + name + ": " + ex.what();
            return HM_OCR_ERR_WEIGHTS;
        }

        uint64_t expected_bytes = 0;
        if (mul_overflow_u64(tv.elements, static_cast<uint64_t>(elem_size), expected_bytes) ||
            tv.end - tv.begin != expected_bytes) {
            close();
            err = "tensor byte size mismatch for " + name;
            return HM_OCR_ERR_WEIGHTS;
        }
        if (tv.end > payload_bytes_) {
            close();
            err = "tensor data_offsets exceed file size for " + name;
            return HM_OCR_ERR_WEIGHTS;
        }
        const uint64_t abs_off = data_base + tv.begin;
        if ((abs_off % elem_align) != 0) {
            close();
            err = "unaligned tensor payload offset for " + name;
            return HM_OCR_ERR_WEIGHTS;
        }
        tv.data = bytes + abs_off;

        if (check_f32_finite && tv.dtype == DType::F32) {
            const float *fp = tv.f32();
            for (uint64_t k = 0; k < tv.elements; ++k) {
                if (!std::isfinite(fp[k])) {
                    close();
                    err = "non-finite F32 weight detected in " + name;
                    return HM_OCR_ERR_NUMERIC;
                }
            }
        }

        spans.push_back(Span{tv.begin, tv.end, name});
        tensors_.emplace(name, std::move(tv));
    }

    if (tensors_.empty()) {
        close();
        err = "safetensors file contains zero tensors";
        return HM_OCR_ERR_WEIGHTS;
    }

    std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) {
        return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
    });
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].begin < spans[i - 1].end) {
            close();
            err = "overlapping tensor data_offsets between " + spans[i - 1].name + " and " + spans[i].name;
            return HM_OCR_ERR_WEIGHTS;
        }
    }
    if (spans.back().end != payload_bytes_) {
        close();
        err = "safetensors payload size does not match tensor extents";
        return HM_OCR_ERR_WEIGHTS;
    }

    return HM_OCR_OK;
}

const TensorView *SafeTensorsFile::find(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    return it == tensors_.end() ? nullptr : &it->second;
}

hm_ocr_status_t SafeTensorsFile::require_f32(std::string_view name,
                                             const std::vector<uint64_t> &expected_shape,
                                             const TensorView **out,
                                             std::string &err) const {
    const TensorView *tv = find(name);
    if (!tv) {
        err = "missing required F32 tensor: " + std::string(name);
        return HM_OCR_ERR_WEIGHTS;
    }
    if (tv->dtype != DType::F32) {
        err = "tensor " + std::string(name) + " is not F32";
        return HM_OCR_ERR_WEIGHTS;
    }
    if (tv->shape != expected_shape) {
        err = "tensor shape mismatch for " + std::string(name) + ": got " + format_shape(tv->shape) +
              ", expected " + format_shape(expected_shape);
        return HM_OCR_ERR_WEIGHTS;
    }
    *out = tv;
    return HM_OCR_OK;
}

hm_ocr_status_t SafeTensorsFile::require_i64_scalar(std::string_view name,
                                                    const TensorView **out,
                                                    std::string &err) const {
    const TensorView *tv = find(name);
    if (!tv) {
        err = "missing I64 scalar tensor: " + std::string(name);
        return HM_OCR_ERR_WEIGHTS;
    }
    if (tv->dtype != DType::I64 || !tv->shape.empty() || tv->elements != 1) {
        err = "tensor " + std::string(name) + " is not an I64 scalar";
        return HM_OCR_ERR_WEIGHTS;
    }
    *out = tv;
    return HM_OCR_OK;
}

} // namespace hm::layout
