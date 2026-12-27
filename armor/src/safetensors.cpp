#include "safetensors.hpp"
#include "json.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace hm::st {

namespace {

size_t dtype_bytes(std::string_view dtype) {
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
    if (dtype == "I8" || dtype == "U8" || dtype == "F8_E4M3" || dtype == "F8_E5M2") return 1;
    if (dtype == "BOOL") return 1;
    return 0;
}

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t &out) {
    __uint128_t prod = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
    if (prod > static_cast<__uint128_t>(std::numeric_limits<uint64_t>::max())) return false;
    out = static_cast<uint64_t>(prod);
    return true;
}

} // namespace

bool read_header(std::string_view path, Header &out, std::string &err) {
    std::string p(path);
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { err = "cannot open " + p; return false; }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        err = "invalid safetensors file " + p;
        return false;
    }
    out.file_size = uint64_t(st.st_size);
    uint8_t lenbuf[8];
    if (::pread(fd, lenbuf, 8, 0) != 8) { ::close(fd); err = "truncated safetensors header"; return false; }
    uint64_t hlen = 0;
    std::memcpy(&hlen, lenbuf, 8);
    if (hlen == 0 || hlen > 64ull * 1024 * 1024 || hlen > out.file_size - 8) {
        ::close(fd);
        err = "invalid safetensors header length";
        return false;
    }
    std::string raw(size_t(hlen), '\0');
    size_t got = 0;
    while (got < raw.size()) {
        ssize_t r = ::pread(fd, raw.data() + got, raw.size() - got, off_t(8 + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) { ::close(fd); err = "truncated safetensors header"; return false; }
        got += size_t(r);
    }
    ::close(fd);

    json::Value root;
    try {
        root = json::parse(raw);
    } catch (const std::exception &e) {
        err = std::string("bad safetensors JSON: ") + e.what();
        return false;
    }
    if (root.kind != json::Value::Kind::Object) { err = "safetensors header is not an object"; return false; }
    out.tensors.clear();
    out.data_base = 8 + hlen;
    const uint64_t payload_bytes = out.file_size - out.data_base;
    for (const auto &kv : root.object) {
        if (kv.first == "__metadata__") continue;
        const json::Value &t = kv.second;
        try {
            Tensor tensor;
            tensor.dtype = std::string(t.at("dtype").string());
            size_t es = dtype_bytes(tensor.dtype);
            if (es == 0) { err = "unsupported dtype " + tensor.dtype; return false; }
            const json::Value &shape = t.at("shape");
            if (shape.kind != json::Value::Kind::Array) { err = "tensor shape is not an array"; return false; }
            uint64_t elements = 1;
            for (const auto &d : shape.array) {
                int64_t dim = d.integer();
                if (dim < 0) { err = "negative tensor dimension"; return false; }
                tensor.shape.push_back(uint64_t(dim));
                if (!mul_u64_checked(elements, uint64_t(dim), elements)) {
                    err = "tensor element count overflow for " + kv.first;
                    return false;
                }
            }
            uint64_t expected_bytes = 0;
            if (!mul_u64_checked(elements, uint64_t(es), expected_bytes)) {
                err = "tensor byte count overflow for " + kv.first;
                return false;
            }
            const json::Value &offs = t.at("data_offsets");
            if (offs.kind != json::Value::Kind::Array || offs.array.size() != 2) {
                err = "bad data_offsets";
                return false;
            }
            int64_t begin_i = offs.array[0].integer();
            int64_t end_i = offs.array[1].integer();
            if (begin_i < 0 || end_i < 0) {
                err = "negative data_offsets for " + kv.first;
                return false;
            }
            tensor.begin = uint64_t(begin_i);
            tensor.end = uint64_t(end_i);
            if (tensor.end < tensor.begin || tensor.end - tensor.begin != expected_bytes ||
                tensor.end > payload_bytes) {
                err = "tensor extent mismatch for " + kv.first;
                return false;
            }
            auto [it, inserted] = out.tensors.emplace(kv.first, std::move(tensor));
            if (!inserted) {
                err = "duplicate tensor name " + kv.first;
                return false;
            }
        } catch (const std::exception &e) {
            err = "bad tensor entry " + kv.first + ": " + e.what();
            return false;
        }
    }
    return true;
}

} // namespace hm::st
