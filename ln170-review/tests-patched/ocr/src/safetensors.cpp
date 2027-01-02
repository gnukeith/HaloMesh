#include "safetensors.hpp"
#include "json.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hm::ocr::st {

namespace {

constexpr uint64_t kMaxHeaderBytes = 64ull * 1024ull * 1024ull;

size_t dtype_bytes(std::string_view dtype) {
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "I8" || dtype == "U8" || dtype == "F8_E4M3" || dtype == "F8_E5M2" ||
        dtype == "BOOL") {
        return 1;
    }
    return 0;
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t &out) {
    __uint128_t prod = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    if (prod > static_cast<__uint128_t>(UINT64_MAX)) return false;
    out = static_cast<uint64_t>(prod);
    return true;
}

hm_ocr_status_t parse_header_fd(int fd, std::string_view path, Header &out, std::string &err) {
    struct stat sb {};
    if (::fstat(fd, &sb) != 0) {
        err = "fstat failed for " + std::string(path) + ": " + std::strerror(errno);
        return HM_OCR_ERR_IO;
    }
    if (!S_ISREG(sb.st_mode)) {
        err = "safetensors path is not a regular file: " + std::string(path);
        return HM_OCR_ERR_WEIGHTS;
    }
    if (sb.st_size < 8) {
        err = "safetensors file too small: " + std::string(path);
        return HM_OCR_ERR_WEIGHTS;
    }

    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
    uint8_t len_buf[8];
    if (::pread(fd, len_buf, 8, 0) != 8) {
        err = "cannot read 8-byte safetensors header length";
        return HM_OCR_ERR_IO;
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= static_cast<uint64_t>(len_buf[i]) << (8 * i);

    if (hlen == 0 || hlen > kMaxHeaderBytes || hlen > file_size - 8) {
        err = "invalid safetensors header length";
        return HM_OCR_ERR_WEIGHTS;
    }

    std::string raw(static_cast<size_t>(hlen), '\0');
    size_t got = 0;
    while (got < raw.size()) {
        ssize_t r = ::pread(fd, raw.data() + got, raw.size() - got, static_cast<off_t>(8 + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            err = "truncated safetensors header";
            return HM_OCR_ERR_WEIGHTS;
        }
        got += static_cast<size_t>(r);
    }

    json::Value root;
    try {
        root = json::parse(raw, /*reject_duplicate_keys=*/true);
    } catch (const std::exception &e) {
        err = std::string("bad safetensors header JSON: ") + e.what();
        return HM_OCR_ERR_WEIGHTS;
    }
    if (root.kind != json::Value::Kind::Object) {
        err = "safetensors header JSON root is not an object";
        return HM_OCR_ERR_WEIGHTS;
    }

    out = Header{};
    out.file_size = file_size;
    out.header_bytes = hlen;
    out.data_base = 8 + hlen;
    out.payload_bytes = file_size - out.data_base;

    struct Span {
        uint64_t begin;
        uint64_t end;
        std::string_view name;
    };
    std::vector<Span> spans;
    spans.reserve(root.object_keys.size());
    out.tensors.reserve(root.object_keys.size() * 2 + 1);
    out.tensor_order.reserve(root.object_keys.size());

    for (size_t i = 0; i < root.object_keys.size(); ++i) {
        const std::string &name = root.object_keys[i];
        if (name == "__metadata__") continue;
        const json::Value &entry = root.object_values[i];
        if (entry.kind != json::Value::Kind::Object) {
            err = "tensor entry is not an object: " + name;
            return HM_OCR_ERR_WEIGHTS;
        }
        try {
            TensorInfo info;
            info.dtype = std::string(entry.at("dtype").string());
            const size_t elem_size = dtype_bytes(info.dtype);
            if (elem_size == 0) {
                err = "unsupported tensor dtype " + info.dtype + " for " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            const json::Value &shape = entry.at("shape");
            if (shape.kind != json::Value::Kind::Array) {
                err = "tensor shape is not an array for " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            uint64_t elems = 1;
            info.shape.reserve(shape.array.size());
            for (const auto &d : shape.array) {
                uint64_t dim = d.uinteger();
                info.shape.push_back(dim);
                if (!mul_u64_checked(elems, dim, elems)) {
                    err = "tensor element count overflow for " + name;
                    return HM_OCR_ERR_WEIGHTS;
                }
            }
            info.elements = elems;
            uint64_t expected_bytes = 0;
            if (!mul_u64_checked(elems, static_cast<uint64_t>(elem_size), expected_bytes)) {
                err = "tensor byte count overflow for " + name;
                return HM_OCR_ERR_WEIGHTS;
            }

            const json::Value &offs = entry.at("data_offsets");
            if (offs.kind != json::Value::Kind::Array || offs.array.size() != 2) {
                err = "invalid data_offsets for " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            info.begin = offs.array[0].uinteger();
            info.end = offs.array[1].uinteger();
            if (info.end < info.begin || info.end - info.begin != expected_bytes ||
                info.end > out.payload_bytes) {
                err = "tensor offset/extent mismatch for " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            if (elem_size > 1 && ((out.data_base + info.begin) % elem_size) != 0) {
                // Header base is 8 + hlen; require dtype alignment for safe typed views.
                err = "unaligned tensor offset for " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            out.tensor_order.push_back(name);
            auto [it, inserted] = out.tensors.emplace(name, std::move(info));
            if (!inserted) {
                err = "duplicate tensor name: " + name;
                return HM_OCR_ERR_WEIGHTS;
            }
            spans.push_back({it->second.begin, it->second.end, it->first});
        } catch (const std::exception &e) {
            err = "bad tensor metadata for " + name + ": " + e.what();
            return HM_OCR_ERR_WEIGHTS;
        }
    }

    if (spans.empty()) {
        err = "safetensors file contains zero tensors";
        return HM_OCR_ERR_WEIGHTS;
    }

    std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) {
        return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
    });
    uint64_t covered = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (i > 0 && spans[i].begin < spans[i - 1].end) {
            err = "overlapping tensor byte ranges between " + std::string(spans[i - 1].name) +
                  " and " + std::string(spans[i].name);
            return HM_OCR_ERR_WEIGHTS;
        }
        covered += (spans[i].end - spans[i].begin);
    }
    if (covered != out.payload_bytes) {
        err = "safetensors payload has unaccounted bytes (covered=" + std::to_string(covered) +
              ", payload=" + std::to_string(out.payload_bytes) + ")";
        return HM_OCR_ERR_WEIGHTS;
    }

    return HM_OCR_OK;
}

} // namespace

hm_ocr_status_t read_header(std::string_view path, Header &out, std::string &err) {
    std::string p(path);
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + p + ": " + std::strerror(errno);
        return HM_OCR_ERR_IO;
    }
    hm_ocr_status_t status = parse_header_fd(fd, path, out, err);
    ::close(fd);
    return status;
}

MappedFile::~MappedFile() { close(); }

hm_ocr_status_t MappedFile::open(std::string_view path, bool mlock_pages, std::string &err) {
    close();
    std::string p(path);
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + p + ": " + std::strerror(errno);
        return HM_OCR_ERR_IO;
    }
    hm_ocr_status_t st = parse_header_fd(fd, path, header_, err);
    if (st != HM_OCR_OK) {
        ::close(fd);
        return st;
    }
    void *mem = ::mmap(nullptr, static_cast<size_t>(header_.file_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mem == MAP_FAILED) {
        err = "mmap failed for " + p + ": " + std::strerror(errno);
        header_ = Header{};
        return HM_OCR_ERR_IO;
    }
    base_ = static_cast<const uint8_t *>(mem);
    map_size_ = static_cast<size_t>(header_.file_size);
    if (mlock_pages) {
        if (::mlock(mem, map_size_) == 0) {
            locked_ = true;
        }
    }
    return HM_OCR_OK;
}

void MappedFile::close() {
    if (base_) {
        if (locked_) {
            ::munlock(base_, map_size_);
            locked_ = false;
        }
        ::munmap(const_cast<uint8_t *>(base_), map_size_);
        base_ = nullptr;
        map_size_ = 0;
    }
    header_ = Header{};
}

const TensorInfo *MappedFile::find(const std::string &name) const {
    auto it = header_.tensors.find(name);
    return it == header_.tensors.end() ? nullptr : &it->second;
}

const uint8_t *MappedFile::raw_data(const TensorInfo &t) const {
    if (!base_ || header_.data_base + t.end > header_.file_size) return nullptr;
    return base_ + header_.data_base + t.begin;
}

const uint16_t *MappedFile::bf16_data(const TensorInfo &t, std::string &err) const {
    if (t.dtype != "BF16") {
        err = "expected BF16 tensor, got " + t.dtype;
        return nullptr;
    }
    const uint8_t *ptr = raw_data(t);
    if (!ptr) {
        err = "tensor out of mapped bounds";
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(ptr) & 1u) != 0) {
        err = "BF16 tensor is not 2-byte aligned";
        return nullptr;
    }
    return reinterpret_cast<const uint16_t *>(ptr);
}

} // namespace hm::ocr::st
