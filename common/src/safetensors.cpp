#include "halomesh_safetensors.hpp"
#include "halomesh_json.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace hm::st {

namespace {

struct DtypeInfo {
    size_t size;
    uint32_t bit;
};

DtypeInfo lookup_dtype(std::string_view dtype) {
    if (dtype == "BF16") return {2, kDtypeBf16};
    if (dtype == "F16") return {2, kDtypeF16};
    if (dtype == "F32") return {4, kDtypeF32};
    if (dtype == "I32") return {4, kDtypeI32};
    if (dtype == "U32") return {4, kDtypeU32};
    if (dtype == "F64") return {8, kDtypeF64};
    if (dtype == "I64") return {8, kDtypeI64};
    if (dtype == "U64") return {8, kDtypeU64};
    if (dtype == "I8") return {1, kDtypeI8};
    if (dtype == "U8") return {1, kDtypeU8};
    if (dtype == "F8_E4M3") return {1, kDtypeF8E4M3};
    if (dtype == "F8_E5M2") return {1, kDtypeF8E5M2};
    if (dtype == "BOOL") return {1, kDtypeBool};
    return {0, 0};
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t &out) {
    __uint128_t prod = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    if (prod > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) return false;
    out = static_cast<uint64_t>(prod);
    return true;
}

bool pread_exact(int fd, void *buf, size_t n, uint64_t off) {
    auto *dst = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, dst + got, n - got, static_cast<off_t>(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

Status parse_header_fd(int fd, std::string_view path, const ParseOptions &opts, Header &out,
                       std::string &err) {
    struct stat sb {};
    if (::fstat(fd, &sb) != 0) {
        err = "fstat failed for " + std::string(path) + ": " + std::strerror(errno);
        return Status::Io;
    }
    if (!S_ISREG(sb.st_mode)) {
        err = "safetensors path is not a regular file: " + std::string(path);
        return Status::Weights;
    }
    if (sb.st_size < 0 || static_cast<uint64_t>(sb.st_size) < std::max<uint64_t>(8u, opts.min_file_size)) {
        err = "safetensors file too small: " + std::string(path);
        return Status::Weights;
    }

    const uint64_t file_size = static_cast<uint64_t>(sb.st_size);
    uint8_t len_buf[8];
    if (!pread_exact(fd, len_buf, sizeof(len_buf), 0)) {
        err = "cannot read 8-byte safetensors header length";
        return Status::Io;
    }
    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) hlen |= static_cast<uint64_t>(len_buf[i]) << (8 * i);

    if (hlen == 0 || hlen > opts.max_header_bytes || hlen > file_size - 8u) {
        err = "invalid safetensors header length";
        return Status::Weights;
    }

    std::string raw(static_cast<size_t>(hlen), '\0');
    if (!pread_exact(fd, raw.data(), raw.size(), 8u)) {
        err = "truncated safetensors header";
        return Status::Weights;
    }

    json::Value root;
    try {
        root = json::parse(raw, /*reject_duplicate_keys=*/true, opts.json_max_depth);
    } catch (const std::exception &e) {
        err = std::string("bad safetensors header JSON: ") + e.what();
        return Status::Weights;
    }
    if (root.kind != json::Value::Kind::Object) {
        err = "safetensors header JSON root is not an object";
        return Status::Weights;
    }

    out = Header{};
    out.file_size = file_size;
    out.header_bytes = hlen;
    out.data_base = 8u + hlen;
    out.payload_bytes = file_size - out.data_base;
    out.data_end = 0;
    out.tensor_order.reserve(root.object_keys.size());

    struct Span {
        uint64_t begin;
        uint64_t end;
        std::string_view name;
    };
    std::vector<Span> spans;
    if (opts.check_overlap || opts.require_full_coverage || opts.require_end_matches_payload) {
        spans.reserve(root.object_keys.size());
    }

    for (size_t i = 0; i < root.object_keys.size(); ++i) {
        const std::string &name = root.object_keys[i];
        const json::Value &entry = root.object_values[i];
        if (name == "__metadata__") {
            if (opts.strict_metadata_object && entry.kind != json::Value::Kind::Object) {
                err = "safetensors __metadata__ must be an object";
                return Status::Weights;
            }
            continue;
        }
        if (entry.kind != json::Value::Kind::Object) {
            err = "tensor entry is not an object: " + name;
            return Status::Weights;
        }
        try {
            Tensor info;
            info.dtype = std::string(entry.at("dtype").string());
            const DtypeInfo dt = lookup_dtype(info.dtype);
            if (dt.size == 0 || (dt.bit & opts.allowed_dtypes) == 0) {
                err = "unsupported tensor dtype " + info.dtype + " for " + name;
                return Status::Weights;
            }
            const json::Value &shape = entry.at("shape");
            if (shape.kind != json::Value::Kind::Array) {
                err = "tensor shape is not an array for " + name;
                return Status::Weights;
            }
            uint64_t elems = 1;
            info.shape.reserve(shape.array.size());
            for (const auto &d : shape.array) {
                uint64_t dim = d.uinteger();
                info.shape.push_back(dim);
                if (!mul_u64_checked(elems, dim, elems)) {
                    err = "tensor element count overflow for " + name;
                    return Status::Weights;
                }
            }
            info.elements = elems;

            uint64_t expected_bytes = 0;
            if (!mul_u64_checked(elems, static_cast<uint64_t>(dt.size), expected_bytes)) {
                err = "tensor byte count overflow for " + name;
                return Status::Weights;
            }

            const json::Value &offs = entry.at("data_offsets");
            if (offs.kind != json::Value::Kind::Array || offs.array.size() != 2) {
                err = "invalid data_offsets for " + name;
                return Status::Weights;
            }
            info.begin = offs.array[0].uinteger();
            info.end = offs.array[1].uinteger();
            if (info.end < info.begin || info.end - info.begin != expected_bytes ||
                info.end > out.payload_bytes) {
                err = "tensor offset/extent mismatch for " + name;
                return Status::Weights;
            }
            if (opts.require_alignment && dt.size > 1 &&
                ((out.data_base + info.begin) % dt.size) != 0) {
                err = "unaligned tensor offset for " + name;
                return Status::Weights;
            }
            out.data_end = std::max(out.data_end, info.end);
            out.tensor_order.push_back(name);
            auto [it, inserted] = out.tensors.emplace(name, std::move(info));
            if (!inserted) {
                err = "duplicate tensor name: " + name;
                return Status::Weights;
            }
            if (opts.check_overlap || opts.require_full_coverage ||
                opts.require_end_matches_payload) {
                spans.push_back({it->second.begin, it->second.end, it->first});
            }
        } catch (const std::exception &e) {
            err = "bad tensor metadata for " + name + ": " + e.what();
            return Status::Weights;
        }
    }

    if (opts.require_nonempty && out.tensors.empty()) {
        err = "safetensors file contains zero tensors";
        return Status::Weights;
    }

    if (opts.check_overlap || opts.require_full_coverage || opts.require_end_matches_payload) {
        const bool enforce_overlap = opts.check_overlap || opts.require_full_coverage;
        std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) {
            return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
        });
        uint64_t covered = 0;
        for (size_t i = 0; i < spans.size(); ++i) {
            if (enforce_overlap && i > 0 && spans[i].begin < spans[i - 1].end) {
                err = "overlapping tensor byte ranges between " + std::string(spans[i - 1].name) +
                      " and " + std::string(spans[i].name);
                return Status::Weights;
            }
            covered += (spans[i].end - spans[i].begin);
        }
        if (opts.require_full_coverage && covered != out.payload_bytes) {
            err = "safetensors payload has unaccounted bytes (covered=" + std::to_string(covered) +
                  ", payload=" + std::to_string(out.payload_bytes) + ")";
            return Status::Weights;
        }
        if (opts.require_end_matches_payload) {
            const uint64_t last_end = spans.empty() ? 0 : spans.back().end;
            if (last_end != out.payload_bytes) {
                err = "safetensors payload size does not match tensor extents";
                return Status::Weights;
            }
        }
    }

    return Status::Ok;
}

} // namespace

Status read_header_ex(std::string_view path, Header &out, const ParseOptions &opts,
                      std::string &err) {
    std::string p(path);
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + p + ": " + std::strerror(errno);
        return Status::Io;
    }
    Status status = parse_header_fd(fd, path, opts, out, err);
    ::close(fd);
    return status;
}

bool read_header(std::string_view path, Header &out, std::string &err) {
    ParseOptions opts{};
    return read_header_ex(path, out, opts, err) == Status::Ok;
}

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile &&other) noexcept
    : header_(std::move(other.header_)),
      base_(other.base_),
      map_size_(other.map_size_),
      locked_(other.locked_) {
    other.base_ = nullptr;
    other.map_size_ = 0;
    other.locked_ = false;
    other.header_ = Header{};
}

MappedFile &MappedFile::operator=(MappedFile &&other) noexcept {
    if (this != &other) {
        close();
        header_ = std::move(other.header_);
        base_ = other.base_;
        map_size_ = other.map_size_;
        locked_ = other.locked_;
        other.base_ = nullptr;
        other.map_size_ = 0;
        other.locked_ = false;
        other.header_ = Header{};
    }
    return *this;
}

Status MappedFile::open(std::string_view path, const ParseOptions &opts, bool mlock_pages,
                        bool check_f32_finite, std::string &err) {
    close();
    std::string p(path);
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        err = "cannot open " + p + ": " + std::strerror(errno);
        return Status::Io;
    }
    Status st = parse_header_fd(fd, path, opts, header_, err);
    if (st != Status::Ok) {
        ::close(fd);
        header_ = Header{};
        return st;
    }
    if (header_.file_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        ::close(fd);
        header_ = Header{};
        err = "safetensors file exceeds address space";
        return Status::Oom;
    }
    void *mem = ::mmap(nullptr, static_cast<size_t>(header_.file_size), PROT_READ, MAP_PRIVATE, fd,
                       0);
    const int mmap_errno = errno;
    ::close(fd);
    if (mem == MAP_FAILED) {
        err = "mmap failed for " + p + ": " + std::strerror(mmap_errno);
        header_ = Header{};
        return Status::Io;
    }
    base_ = static_cast<const uint8_t *>(mem);
    map_size_ = static_cast<size_t>(header_.file_size);
    if (mlock_pages) {
        if (::mlock(mem, map_size_) == 0) {
            locked_ = true;
        }
    }
    if (check_f32_finite) {
        for (const auto &name : header_.tensor_order) {
            const auto it = header_.tensors.find(name);
            if (it == header_.tensors.end() || it->second.dtype != "F32") continue;
            const uint8_t *ptr = raw_data(it->second);
            if (!ptr || (reinterpret_cast<uintptr_t>(ptr) % alignof(float)) != 0) {
                err = "unaligned F32 tensor for finite check: " + name;
                close();
                return Status::Weights;
            }
            const auto *fp = reinterpret_cast<const float *>(ptr);
            for (uint64_t k = 0; k < it->second.elements; ++k) {
                if (!std::isfinite(fp[k])) {
                    err = "non-finite F32 weight detected in " + name;
                    close();
                    return Status::Numeric;
                }
            }
        }
    }
    return Status::Ok;
}

void MappedFile::close() noexcept {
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

const Tensor *MappedFile::find(std::string_view name) const {
    auto it = header_.tensors.find(name);
    return it == header_.tensors.end() ? nullptr : &it->second;
}

const uint8_t *MappedFile::raw_data(const Tensor &t) const {
    if (!base_ || header_.data_base > header_.file_size || t.begin > t.end ||
        t.end > header_.file_size - header_.data_base) {
        return nullptr;
    }
    return base_ + header_.data_base + t.begin;
}

const uint16_t *MappedFile::bf16_data(const Tensor &t, std::string &err) const {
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

} // namespace hm::st
