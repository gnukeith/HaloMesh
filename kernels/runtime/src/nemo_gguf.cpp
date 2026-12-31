#include "nemo_gguf.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <utility>
#include <sys/stat.h>
#include <unistd.h>

namespace nemo {
namespace {

constexpr uint32_t kU8 = 0, kI8 = 1, kU16 = 2, kI16 = 3, kU32 = 4, kI32 = 5,
                   kF32 = 6, kBool = 7, kString = 8, kArray = 9, kU64 = 10, kI64 = 11,
                   kF64 = 12;

bool stamp_of(int fd, SplitFileStamp &st) {
    struct stat sb{};
    if (fstat(fd, &sb) || !S_ISREG(sb.st_mode) || sb.st_size < 0) return false;
    st.dev = uint64_t(sb.st_dev);
    st.ino = uint64_t(sb.st_ino);
    st.bytes = uint64_t(sb.st_size);
    st.mtime_s = int64_t(sb.st_mtim.tv_sec);
    st.mtime_ns = int64_t(sb.st_mtim.tv_nsec);
    st.ctime_s = int64_t(sb.st_ctim.tv_sec);
    st.ctime_ns = int64_t(sb.st_ctim.tv_nsec);
    return true;
}

bool same_stamp(const SplitFileStamp &a, const SplitFileStamp &b) {
    return a.dev == b.dev && a.ino == b.ino && a.bytes == b.bytes && a.mtime_s == b.mtime_s &&
           a.mtime_ns == b.mtime_ns && a.ctime_s == b.ctime_s && a.ctime_ns == b.ctime_ns;
}

bool pread_exact(int fd, void *dst, size_t n, uint64_t off) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, p + got, n - got, off_t(off + got));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        got += size_t(r);
    }
    return true;
}

struct Fd {
    int fd = -1;
    uint64_t size = 0;
    Fd() = default;
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
    ~Fd() { if (fd >= 0) ::close(fd); }
    int release() { return std::exchange(fd, -1); }
    bool read_at(uint64_t off, void *dst, size_t n) const {
        return off <= size && n <= size - off && pread_exact(fd, dst, n, off);
    }
};

int open_input(const std::string &path) {
    if (path.empty() || path.find('\0') != std::string::npos) return -1;
    return ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
}

bool sha256_fd(int fd, uint64_t bytes, uint8_t out[32]) {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!ctx || !EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr)) return false;
    std::vector<uint8_t> buf(4u << 20);
    uint64_t off = 0;
    while (off < bytes) {
        const size_t want = size_t(std::min<uint64_t>(buf.size(), bytes - off));
        if (!pread_exact(fd, buf.data(), want, off) ||
            !EVP_DigestUpdate(ctx.get(), buf.data(), want)) return false;
        off += want;
    }
    unsigned int n = 0;
    return EVP_DigestFinal_ex(ctx.get(), out, &n) == 1 && n == SHA256_DIGEST_LENGTH;
}

bool read_manifest(const std::string &path, std::string &text, SplitFileStamp &stamp,
                   std::string &err) {
    Fd file;
    file.fd = open_input(path);
    if (file.fd < 0) { err = "open manifest"; return false; }
    if (!stamp_of(file.fd, stamp)) { err = "manifest not regular"; return false; }
    if (!stamp.bytes || stamp.bytes > 1024) { err = "manifest size"; return false; }
    text.resize(size_t(stamp.bytes));
    if (!pread_exact(file.fd, text.data(), text.size(), 0)) { err = "manifest read"; return false; }
    SplitFileStamp after{};
    if (!stamp_of(file.fd, after) || !same_stamp(stamp, after)) {
        err = "manifest changed";
        return false;
    }
    return true;
}

struct Cursor {
    const Fd &fd;
    uint64_t pos = 0;
    bool ok = true;
    bool bytes(void *dst, size_t n) {
        if (!fd.read_at(pos, dst, n)) { ok = false; return false; }
        pos += n;
        return true;
    }
    bool skip(uint64_t n) {
        if (pos > fd.size || n > fd.size - pos) { ok = false; return false; }
        pos += n;
        return true;
    }
    template <class T> T num() {
        T v{};
        if (!bytes(&v, sizeof(T))) return T{};
        return v;
    }
    std::string str(uint64_t cap = 64ull << 20) {
        uint64_t n = num<uint64_t>();
        if (!ok || n > cap) { ok = false; return {}; }
        std::string s;
        s.resize(size_t(n));
        if (n && !bytes(s.data(), size_t(n))) return {};
        return s;
    }
};

struct KV {
    uint32_t type = 0, sub = 0;
    uint64_t u = 0;
    double f = 0;
    bool b = false;
    std::string s;
    std::vector<int64_t> ints;
    uint64_t arr_n = 0;
};

bool read_scalar(Cursor &c, uint32_t t, KV &kv) {
    switch (t) {
    case kU8: kv.u = c.num<uint8_t>(); break;
    case kI8: kv.u = uint64_t(int64_t(c.num<int8_t>())); break;
    case kU16: kv.u = c.num<uint16_t>(); break;
    case kI16: kv.u = uint64_t(int64_t(c.num<int16_t>())); break;
    case kU32: kv.u = c.num<uint32_t>(); break;
    case kI32: kv.u = uint64_t(int64_t(c.num<int32_t>())); break;
    case kF32: { float v = c.num<float>(); kv.f = v; break; }
    case kBool: kv.b = c.num<uint8_t>() != 0; break;
    case kU64: kv.u = c.num<uint64_t>(); break;
    case kI64: kv.u = uint64_t(c.num<int64_t>()); break;
    case kF64: kv.f = c.num<double>(); break;
    default: return false;
    }
    return c.ok;
}

uint64_t expected_bytes(uint32_t dt, const uint64_t *dims, uint32_t nd) {
    uint64_t blk = 1, tmpl = 0;
    switch (dt) {
    case kGgufF32: blk = 1; tmpl = 4; break;
    case kGgufBF16: blk = 1; tmpl = 2; break;
    case kGgufMXFP4: blk = 32; tmpl = 17; break;
    default: return UINT64_MAX;
    }
    if (!nd || !dims[0] || dims[0] % blk) return UINT64_MAX;
    __uint128_t n = __uint128_t(dims[0] / blk) * tmpl;
    for (uint32_t i = 1; i < nd; ++i) n *= dims[i];
    if (n > UINT64_MAX) return UINT64_MAX;
    return uint64_t(n);
}

bool require_kv(const std::unordered_map<std::string, KV> &kv, const char *key,
                uint32_t type, uint64_t value, std::string &err) {
    auto it = kv.find(key);
    if (it == kv.end()) { err = std::string("missing metadata ") + key; return false; }
    if (it->second.type != type) { err = std::string("metadata type ") + key; return false; }
    if (it->second.u != value) {
        err = std::string("metadata value ") + key + "=" + std::to_string(it->second.u) +
              " expected " + std::to_string(value);
        return false;
    }
    return true;
}

bool require_float(const std::unordered_map<std::string, KV> &kv, const char *key,
                   float want, std::string &err) {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.type != kF32) {
        err = std::string("missing/typed metadata ") + key;
        return false;
    }
    if (std::fabs(double(it->second.f) - double(want)) > 1e-6 * std::max(1.0, double(std::fabs(want)))) {
        err = std::string("metadata float ") + key;
        return false;
    }
    return true;
}

bool require_i32_array(const std::unordered_map<std::string, KV> &kv, const char *key,
                       const std::vector<int64_t> &want, std::string &err) {
    auto it = kv.find(key);
    if (it == kv.end() || it->second.type != kArray || it->second.sub != kI32 ||
        it->second.ints != want) {
        err = std::string("metadata array ") + key;
        return false;
    }
    return true;
}

void add_tensor(std::unordered_map<std::string, TensorMeta> &map, std::string name,
                uint32_t dtype, std::initializer_list<uint64_t> dims) {
    TensorMeta t;
    t.name = std::move(name);
    t.dtype = dtype;
    t.nd = uint32_t(dims.size());
    uint32_t i = 0;
    for (uint64_t d : dims) t.dims[i++] = d;
    t.bytes = expected_bytes(dtype, t.dims, t.nd);
    map.emplace(t.name, std::move(t));
}

void wrap(std::unordered_map<std::string, TensorMeta> &map, std::string name, uint32_t dt,
          std::initializer_list<uint64_t> dims) {
    std::string full = "_t.";
    full += name;
    // temporary namespace avoids collisions with real tensor names; stripped below.
    add_tensor(map, std::move(full), dt, dims);
}

std::unordered_map<std::string, TensorMeta> schema_map() {
    std::unordered_map<std::string, TensorMeta> m;
    auto D = uint64_t(kD);
    wrap(m, "token_embd.weight", kGgufBF16, {D, uint64_t(kV)});
    wrap(m, "output.weight", kGgufBF16, {D, uint64_t(kV)});
    wrap(m, "output_norm.weight", kGgufF32, {D});
    wrap(m, "hc_head_read.weight", kGgufF32, {uint64_t(kHc)});
    for (int i = 0; i < kLayers; ++i) {
        auto p = "blk." + std::to_string(i) + ".";
        wrap(m, p + "attn_norm.weight", kGgufF32, {D});
        wrap(m, p + "hc_attn_read.weight", kGgufF32, {uint64_t(kHc)});
        wrap(m, p + "hc_attn_write.weight", kGgufF32, {uint64_t(kHc)});
        wrap(m, p + "hc_attn_mix.weight", kGgufF32, {uint64_t(kHc), uint64_t(kHc)});
        const auto &ls = layer_shapes()[i];
        if (ls.recurrent) {
            wrap(m, p + "attn_q.weight", kGgufBF16, {D, uint64_t(kGdpH * kGdpD)});
            wrap(m, p + "attn_k.weight", kGgufBF16, {D, uint64_t(kGdpH * kGdpD * kGdpR)});
            wrap(m, p + "attn_v.weight", kGgufBF16, {D, uint64_t(kGdpH * kGdpV * kGdpR)});
            wrap(m, p + "attn_output.weight", kGgufBF16, {uint64_t(kGdpH * kGdpV), D});
            wrap(m, p + "attn_gate.weight", kGgufBF16, {D, uint64_t(kGdpH * kGdpV)});
            wrap(m, p + "ssm_conv1d.weight", kGgufF32, {uint64_t(kGdpConv), uint64_t(kConvCh)});
            wrap(m, p + "ssm_alpha.weight", kGgufBF16, {D, uint64_t(kGdpH)});
            wrap(m, p + "ssm_beta.weight", kGgufBF16, {D, uint64_t(kGdpH * kGdpR)});
            wrap(m, p + "ssm_a.weight", kGgufF32, {uint64_t(kGdpH)});
            wrap(m, p + "ssm_dt.bias", kGgufF32, {uint64_t(kGdpH)});
            wrap(m, p + "ssm_norm.weight", kGgufF32, {uint64_t(kGdpH * kGdpV)});
        } else {
            wrap(m, p + "attn_q.weight", kGgufBF16, {D, uint64_t(kHeads * kHeadDim)});
            wrap(m, p + "attn_k.weight", kGgufBF16, {D, uint64_t(kHeadDim)});
            wrap(m, p + "attn_v.weight", kGgufBF16, {D, uint64_t(kHeadDim)});
            wrap(m, p + "attn_output.weight", kGgufBF16, {uint64_t(kHeads * kHeadDim), D});
            wrap(m, p + "indexer.q_norm.weight", kGgufF32, {D});
            wrap(m, p + "indexer.q_norm.bias", kGgufF32, {D});
            wrap(m, p + "indexer.k_norm.weight", kGgufF32, {uint64_t(kIdxDim)});
            wrap(m, p + "indexer.k_norm.bias", kGgufF32, {uint64_t(kIdxDim)});
            wrap(m, p + "indexer.attn_q_b.weight", kGgufBF16, {D, uint64_t(kIdxDim * kIdxHeads)});
            wrap(m, p + "indexer.attn_k.weight", kGgufBF16, {D, uint64_t(kIdxDim)});
            wrap(m, p + "indexer.proj.weight", kGgufF32, {D, uint64_t(kIdxHeads)});
        }
        if (ls.moe) {
            wrap(m, p + "ffn_norm.weight", kGgufF32, {D});
            wrap(m, p + "hc_ffn_read.weight", kGgufF32, {uint64_t(kHc)});
            wrap(m, p + "hc_ffn_write.weight", kGgufF32, {uint64_t(kHc)});
            wrap(m, p + "hc_ffn_mix.weight", kGgufF32, {uint64_t(kHc), uint64_t(kHc)});
            wrap(m, p + "hc_moe_read.weight", kGgufF32, {uint64_t(kHc)});
            wrap(m, p + "ffn_pre_exp_norm.weight", kGgufF32, {D});
            wrap(m, p + "ffn_gate_inp.weight", kGgufF32, {D, uint64_t(kExperts)});
            wrap(m, p + "exp_probs_b.bias", kGgufF32, {uint64_t(kExperts)});
            wrap(m, p + "ffn_latent_down.weight", kGgufBF16, {D, uint64_t(kLatent)});
            wrap(m, p + "ffn_latent_up.weight", kGgufBF16, {uint64_t(kLatent), D});
            wrap(m, p + "ffn_routed_norm.weight", kGgufF32, {uint64_t(kLatent)});
            wrap(m, p + "ffn_up_exps.weight", kGgufMXFP4,
                 {uint64_t(kLatent), uint64_t(kMoeF), uint64_t(kExperts)});
            wrap(m, p + "ffn_down_exps.weight", kGgufMXFP4,
                 {uint64_t(kMoeF), uint64_t(kLatent), uint64_t(kExperts)});
            wrap(m, p + "ffn_up_shexp.weight", kGgufBF16, {D, uint64_t(kMoeF)});
            wrap(m, p + "ffn_down_shexp.weight", kGgufBF16, {uint64_t(kMoeF), D});
        } else if (ls.dense) {
            wrap(m, p + "ffn_norm.weight", kGgufF32, {D});
            wrap(m, p + "hc_ffn_read.weight", kGgufF32, {uint64_t(kHc)});
            wrap(m, p + "hc_ffn_write.weight", kGgufF32, {uint64_t(kHc)});
            wrap(m, p + "hc_ffn_mix.weight", kGgufF32, {uint64_t(kHc), uint64_t(kHc)});
            wrap(m, p + "ffn_up.weight", kGgufBF16, {D, uint64_t(kDenseF)});
            wrap(m, p + "ffn_down.weight", kGgufBF16, {uint64_t(kDenseF), D});
        }
    }
    return m;
}

} // namespace

bool parse_split_manifest(const std::string &text, SplitIdentities &out, std::string &err) {
    out = {};
    err.clear();
    auto fail = [&](std::string e) { err = std::move(e); return false; };
    if (text.empty() || text.size() > 1024) return fail("manifest length");
    if (!SHA256(reinterpret_cast<const uint8_t *>(text.data()), text.size(), out.manifest_sha256.data()))
        return fail("manifest digest");
    if (text.back() != '\n') return fail("manifest missing final newline");
    size_t pos = 0;
    auto hexval = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    for (int s = 0; s < kParts; ++s) {
        const size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) return fail("manifest truncated shard " + std::to_string(s));
        const std::string line = text.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.size() < 66 || line[64] != ' ')
            return fail("manifest format shard " + std::to_string(s));
        std::array<uint8_t, 32> digest{};
        for (int i = 0; i < 32; ++i) {
            const int hi = hexval(line[size_t(2 * i)]);
            const int lo = hexval(line[size_t(2 * i + 1)]);
            if (hi < 0 || lo < 0) return fail("manifest hex shard " + std::to_string(s));
            digest[size_t(i)] = uint8_t((hi << 4) | lo);
        }
        const size_t ds = 65;
        if (line.size() - ds > 20) return fail("manifest size overflow shard " + std::to_string(s));
        uint64_t bytes = 0;
        for (size_t i = ds; i < line.size(); ++i) {
            const char c = line[i];
            if (c < '0' || c > '9') return fail("manifest digits shard " + std::to_string(s));
            if (i == ds && c == '0') return fail("manifest leading zero shard " + std::to_string(s));
            const uint64_t d = uint64_t(c - '0');
            if (bytes > (UINT64_MAX - d) / 10)
                return fail("manifest size overflow shard " + std::to_string(s));
            bytes = bytes * 10 + d;
        }
        if (!bytes || bytes > uint64_t(INT64_MAX))
            return fail("manifest size range shard " + std::to_string(s));
        for (int j = 0; j < s; ++j)
            if (out.part[j].sha256 == digest)
                return fail("manifest alias shard " + std::to_string(s));
        out.part[s].sha256 = digest;
        out.part[s].bytes = bytes;
    }
    if (pos != text.size()) return fail("manifest trailing bytes");
    return true;
}

bool verify_split_files(const std::array<std::string, kParts> &paths,
                        const std::string &manifest_path, SplitIdentities &ids,
                        std::array<int, kParts> &fds,
                        std::array<SplitFileStamp, kParts> &stamps, std::string &err) {
    ids = {};
    stamps = {};
    err.clear();
    fds.fill(-1);
    std::array<Fd, kParts> owned;
    auto fail = [&](const std::string &e) { err = e; return false; };
    for (int s = 0; s < kParts; ++s) {
        if (paths[size_t(s)].empty()) return fail("empty shard path");
        for (int j = 0; j < s; ++j)
            if (paths[size_t(s)] == paths[size_t(j)]) return fail("alias shard path");
        owned[s].fd = open_input(paths[s]);
        if (owned[s].fd < 0) return fail("open shard " + std::to_string(s));
        if (!stamp_of(owned[s].fd, stamps[size_t(s)]))
            return fail("non-regular shard " + std::to_string(s));
        if (!stamps[size_t(s)].bytes) return fail("empty shard " + std::to_string(s));
        for (int j = 0; j < s; ++j)
            if (stamps[size_t(s)].dev == stamps[size_t(j)].dev &&
                stamps[size_t(s)].ino == stamps[size_t(j)].ino)
                return fail("alias shard inode " + std::to_string(s));
    }
    std::string text;
    SplitFileStamp mstamp{};
    if (!read_manifest(manifest_path, text, mstamp, err)) {
        const std::string e = err;
        return fail("manifest: " + e);
    }
    for (int s = 0; s < kParts; ++s)
        if (mstamp.dev == stamps[size_t(s)].dev && mstamp.ino == stamps[size_t(s)].ino)
            return fail("manifest aliases shard " + std::to_string(s));
    if (!parse_split_manifest(text, ids, err)) {
        const std::string e = err;
        return fail("manifest: " + e);
    }
    for (int s = 0; s < kParts; ++s) {
        if (stamps[size_t(s)].bytes != ids.part[size_t(s)].bytes)
            return fail("size mismatch shard " + std::to_string(s));
        uint8_t got[32]{};
        if (!sha256_fd(owned[s].fd, stamps[size_t(s)].bytes, got))
            return fail("hash read shard " + std::to_string(s));
        if (std::memcmp(got, ids.part[size_t(s)].sha256.data(), 32) != 0)
            return fail("sha256 mismatch shard " + std::to_string(s));
        SplitFileStamp after{};
        if (!stamp_of(owned[s].fd, after) ||
            !same_stamp(stamps[size_t(s)], after))
            return fail("shard changed during verify " + std::to_string(s));
    }
    for (int s = 0; s < kParts; ++s) fds[s] = owned[s].release();
    return true;
}

bool split_fds_unchanged(const std::array<int, kParts> &fds,
                         const std::array<SplitFileStamp, kParts> &stamps) {
    for (int s = 0; s < kParts; ++s) {
        if (fds[size_t(s)] < 0) return false;
        SplitFileStamp now{};
        if (!stamp_of(fds[size_t(s)], now) || !same_stamp(stamps[size_t(s)], now))
            return false;
    }
    return true;
}

std::vector<std::string> schema_tensor_names() {
    auto m = schema_map();
    std::vector<std::string> names;
    names.reserve(m.size());
    for (const auto &kv : m) names.push_back(kv.first.substr(3));
    return names;
}

const std::array<LayerShape, kLayers> &layer_shapes() {
    static const std::array<LayerShape, kLayers> shapes = [] {
        std::array<LayerShape, kLayers> out{};
        std::string s(kPattern);
        int li = 0, ai = 0, ri = 0;
        for (size_t i = 0; i < s.size();) {
            LayerShape ls{};
            char mixer = s[i++];
            ls.recurrent = mixer == 'M';
            ls.attention = mixer == '*';
            if (ls.attention) ls.attn_index = ai++;
            if (ls.recurrent) ls.rec_index = ri++;
            if (i < s.size() && (s[i] == '-' || s[i] == 'E')) {
                char f = s[i++];
                ls.dense = f == '-';
                ls.moe = f == 'E';
            }
            if (li < kLayers) out[size_t(li++)] = ls;
        }
        return out;
    }();
    return shapes;
}

std::vector<BindSpec> expected_2d_binds() {
    using S = Split;
    std::vector<BindSpec> v;
    auto add = [&](std::string name, uint32_t dt, uint32_t r, uint32_t c, S s) {
        v.push_back({std::move(name), dt, r, c, s});
    };
    const uint32_t D = kD;
    add("token_embd.weight", kGgufBF16, kV, D, S::Col32);
    add("output.weight", kGgufBF16, kV, D, S::Row32);
    for (int i = 0; i < kLayers; ++i) {
        auto p = "blk." + std::to_string(i) + ".";
        const auto &ls = layer_shapes()[i];
        if (ls.recurrent) {
            add(p + "attn_q.weight", kGgufBF16, kGdpH * kGdpD, D, S::Row32);
            add(p + "attn_k.weight", kGgufBF16, kGdpH * kGdpD * kGdpR, D, S::Row32);
            add(p + "attn_v.weight", kGgufBF16, kGdpH * kGdpV * kGdpR, D, S::Row32);
            add(p + "attn_output.weight", kGgufBF16, D, kGdpH * kGdpV, S::Row32);
            add(p + "attn_gate.weight", kGgufBF16, kGdpH * kGdpV, D, S::Row32);
            // alpha/beta are replicated: N 40/120 is not a multiple of 32.
        } else {
            add(p + "attn_q.weight", kGgufBF16, kHeads * kHeadDim, D, S::Row32);
            add(p + "attn_k.weight", kGgufBF16, kHeadDim, D, S::Row32);
            add(p + "attn_v.weight", kGgufBF16, kHeadDim, D, S::Row32);
            add(p + "attn_output.weight", kGgufBF16, D, kHeads * kHeadDim, S::Row32);
            add(p + "indexer.attn_q_b.weight", kGgufBF16, kIdxDim * kIdxHeads, D, S::Row32);
            add(p + "indexer.attn_k.weight", kGgufBF16, kIdxDim, D, S::Row32);
        }
        if (ls.moe) {
            add(p + "ffn_gate_inp.weight", kGgufF32, kExperts, D, S::Row32);
            add(p + "ffn_latent_down.weight", kGgufBF16, kLatent, D, S::Row32);
            add(p + "ffn_latent_up.weight", kGgufBF16, D, kLatent, S::Row32);
            add(p + "ffn_up_shexp.weight", kGgufBF16, kMoeF, D, S::Row32);
            add(p + "ffn_down_shexp.weight", kGgufBF16, D, kMoeF, S::Col32);
        } else if (ls.dense) {
            add(p + "ffn_up.weight", kGgufBF16, kDenseF, D, S::Row32);
            add(p + "ffn_down.weight", kGgufBF16, D, kDenseF, S::Row32);
        }
    }
    return v;
}

bool parse_gguf(const std::array<std::string, kParts> &paths,
                const std::string &manifest_path, ModelMeta &out,
                bool require_sizes, bool load_tokenizer,
                std::array<int, kParts> *keep_fds) {
    out = {};
    out.paths = paths;
    if (keep_fds) keep_fds->fill(-1);
    auto fail = [&](const std::string &e) { out.error = e; return false; };
    SplitIdentities ids;
    std::array<int, kParts> opened;
    std::array<SplitFileStamp, kParts> stamps;
    std::string ierr;
    if (!verify_split_files(paths, manifest_path, ids, opened, stamps, ierr))
        return fail(ierr);
    Fd fds[kParts];
    for (int s = 0; s < kParts; ++s) {
        fds[s].fd = opened[s];
        fds[s].size = stamps[s].bytes;
        opened[s] = -1;
        out.file_size[s] = fds[s].size;
    }
    out.split_stamp = stamps;
    out.split_identity = ids.part;
    out.manifest_sha256 = ids.manifest_sha256;
    std::unordered_map<std::string, KV> meta;
    std::vector<std::pair<std::string, TensorMeta>> shard_tensors[kParts];
    for (int s = 0; s < kParts; ++s) {
        Cursor c{fds[s]};
        char magic[4];
        if (!c.bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0)
            return fail("GGUF magic shard " + std::to_string(s));
        uint32_t ver = c.num<uint32_t>();
        uint64_t n_tensors = c.num<uint64_t>();
        uint64_t n_kv = c.num<uint64_t>();
        if (ver != 3 || n_tensors > 4096 || n_kv > 4096) return fail("GGUF version/count");
        uint32_t split_no = 0, split_count = 0;
        uint64_t split_tensors = 0;
        for (uint64_t ki = 0; ki < n_kv; ++ki) {
            std::string key = c.str();
            if (!c.ok) return fail("GGUF kv key");
            uint32_t type = c.num<uint32_t>();
            KV val{};
            val.type = type;
            bool need_store = s == 0 || key == "split.no" || key == "split.count" ||
                              key == "split.tensors.count" || key == "general.alignment";
            if (type == kString) {
                val.s = c.str();
                if (!c.ok) return fail("GGUF string " + key);
            } else if (type == kArray) {
                val.sub = c.num<uint32_t>();
                val.arr_n = c.num<uint64_t>();
                if (val.arr_n > (1ull << 30)) return fail("GGUF array len " + key);
                if (val.sub == kString) {
                    bool store = need_store && (key == "tokenizer.ggml.tokens" ||
                                                key == "tokenizer.ggml.merges") && load_tokenizer;
                    if (store) val.ints.reserve(0); // unused
                    std::vector<std::string> tmp;
                    if (store) tmp.reserve(size_t(val.arr_n));
                    for (uint64_t i = 0; i < val.arr_n; ++i) {
                        std::string str = c.str();
                        if (!c.ok) return fail("GGUF str array " + key);
                        if (store) tmp.push_back(std::move(str));
                    }
                    if (key == "tokenizer.ggml.tokens" && s == 0 && load_tokenizer)
                        out.tok.tokens = std::move(tmp);
                    else if (key == "tokenizer.ggml.merges" && s == 0 && load_tokenizer)
                        out.tok.merges = std::move(tmp);
                    val.arr_n = tmp.size();
                } else {
                    bool store_nums = need_store &&
                        (val.sub == kI32 || val.sub == kU32) && val.arr_n <= 128;
                    if (store_nums) val.ints.reserve(size_t(val.arr_n));
                    for (uint64_t i = 0; i < val.arr_n; ++i) {
                        if (val.sub == kI32) {
                            int32_t x = c.num<int32_t>();
                            if (store_nums) val.ints.push_back(x);
                        } else if (val.sub == kU32) {
                            uint32_t x = c.num<uint32_t>();
                            if (store_nums) val.ints.push_back(x);
                        } else if (val.sub == kF32) {
                            float x = c.num<float>();
                            (void)x;
                        } else if (val.sub == kBool) {
                            uint8_t x = c.num<uint8_t>();
                            (void)x;
                        } else if (val.sub == kI8 || val.sub == kU8) {
                            uint8_t x = c.num<uint8_t>();
                            (void)x;
                        } else if (val.sub == kI64 || val.sub == kU64) {
                            uint64_t x = c.num<uint64_t>();
                            (void)x;
                        } else return fail("GGUF array subtype " + key);
                    }
                    // token_type is needed in full for tokenizer specials.
                    if (s == 0 && key == "tokenizer.ggml.token_type" && load_tokenizer) {
                        // Re-read compactly from a second cursor: header metadata is
                        // small; a dedicated pass keeps the streaming loop simple.
                        out.tok.types.clear();
                    }
                }
            } else {
                if (!read_scalar(c, type, val)) return fail("GGUF scalar " + key);
            }
            if (!c.ok) return fail("GGUF kv " + key);
            if (key == "split.no") split_no = uint32_t(val.u);
            if (key == "split.count") split_count = uint32_t(val.u);
            if (key == "split.tensors.count") split_tensors = val.u;
            if (need_store) meta.emplace(key, std::move(val));
        }
        if (split_no != uint32_t(s) || split_count != kParts || split_tensors != kTensors)
            return fail("split metadata shard " + std::to_string(s));
        if (s == 0 && meta.count("general.alignment"))
            out.align = uint32_t(meta["general.alignment"].u ? meta["general.alignment"].u : 32);
        for (uint64_t ti = 0; ti < n_tensors; ++ti) {
            TensorMeta t;
            t.name = c.str();
            if (!c.ok || t.name.empty()) return fail("tensor name");
            uint32_t nd = c.num<uint32_t>();
            if (nd < 1 || nd > 4) return fail("tensor nd " + t.name);
            t.nd = nd;
            for (uint32_t d = 0; d < nd; ++d) t.dims[d] = c.num<uint64_t>();
            t.dtype = c.num<uint32_t>();
            t.rel_off = c.num<uint64_t>();
            t.bytes = expected_bytes(t.dtype, t.dims, t.nd);
            if (t.bytes == UINT64_MAX) return fail("tensor dtype/dims " + t.name);
            if (t.rel_off % out.align) return fail("tensor align " + t.name);
            t.shard = uint32_t(s);
            shard_tensors[s].push_back({t.name, t});
        }
        if (!c.ok) return fail("tensor info shard " + std::to_string(s));
        uint64_t data_off = (c.pos + out.align - 1) / out.align * out.align;
        out.data_off[s] = data_off;
        out.tensor_count[s] = uint32_t(n_tensors);
    }
    // Model metadata (shard 0) exact contract.
    auto &kv = meta;
    std::string err;
    if (kv["general.architecture"].s != "nemochonk") return fail("architecture");
    if (!require_kv(kv, "nemochonk.block_count", kU32, kLayers, err) ||
        !require_kv(kv, "nemochonk.embedding_length", kU32, kD, err) ||
        !require_kv(kv, "nemochonk.vocab_size", kU32, kV, err) ||
        !require_kv(kv, "nemochonk.context_length", kU32, 1048576, err) ||
        !require_kv(kv, "nemochonk.attention.head_count", kU32, kHeads, err) ||
        !require_kv(kv, "nemochonk.attention.key_length", kU32, kHeadDim, err) ||
        !require_kv(kv, "nemochonk.attention.value_length", kU32, kHeadDim, err) ||
        !require_kv(kv, "nemochonk.attention.indexer.head_count", kU32, kIdxHeads, err) ||
        !require_kv(kv, "nemochonk.attention.indexer.key_length", kU32, kIdxDim, err) ||
        !require_kv(kv, "nemochonk.attention.indexer.top_k", kU32, kIdxTopK, err) ||
        !require_kv(kv, "nemochonk.expert_count", kU32, kExperts, err) ||
        !require_kv(kv, "nemochonk.expert_used_count", kU32, kTopK, err) ||
        !require_kv(kv, "nemochonk.expert_shared_count", kU32, 1, err) ||
        !require_kv(kv, "nemochonk.expert_gating_func", kU32, 2, err) ||
        !require_kv(kv, "nemochonk.moe_latent_size", kU32, kLatent, err) ||
        !require_kv(kv, "nemochonk.ssm.conv_kernel", kU32, kGdpConv, err) ||
        !require_kv(kv, "nemochonk.ssm.group_count", kU32, kGdpH, err) ||
        !require_kv(kv, "nemochonk.ssm.state_size", kU32, kGdpD, err) ||
        !require_kv(kv, "nemochonk.ssm.time_step_rank", kU32, kGdpH, err) ||
        !require_kv(kv, "nemochonk.ssm.inner_size", kU32, kGdpH * kGdpV, err) ||
        !require_kv(kv, "nemochonk.hyper_connection.count", kU32, kHc, err))
        return fail(err);
    if (!require_float(kv, "nemochonk.attention.layer_norm_rms_epsilon", kRmsEps, err) ||
        !require_float(kv, "nemochonk.attention.layer_norm_epsilon", kIdxEps, err) ||
        !require_float(kv, "nemochonk.expert_weights_scale", kRoutedScale, err) ||
        !require_float(kv, "nemochonk.ssm.decay_min", kDecayMin, err))
        return fail(err);
    out.rms_eps = float(kv["nemochonk.attention.layer_norm_rms_epsilon"].f);
    out.idx_eps = float(kv["nemochonk.attention.layer_norm_epsilon"].f);
    out.routed_scale = float(kv["nemochonk.expert_weights_scale"].f);
    out.decay_min = float(kv["nemochonk.ssm.decay_min"].f);
    if (kv["nemochonk.router_bias_space"].s != "logit") return fail("router_bias_space");
    if (kv.count("nemochonk.nextn_predict_layers")) return fail("MTP block forbidden in target6");
    const auto &shapes = layer_shapes();
    std::vector<int64_t> kv_arr, ff_arr, exp_arr;
    for (int i = 0; i < kLayers; ++i) {
        kv_arr.push_back(shapes[i].attention ? 1 : 0);
        ff_arr.push_back(shapes[i].dense ? kDenseF : 0);
        exp_arr.push_back(shapes[i].moe ? kMoeF : 0);
    }
    const auto &pat = layer_shapes();
    // Validate pattern matches the pinned string by checking layer flags.
    int nrec = 0, nattn = 0, nmoe = 0, ndense = 0;
    for (const auto &ls : pat) {
        nrec += ls.recurrent; nattn += ls.attention; nmoe += ls.moe; ndense += ls.dense;
    }
    if (nrec != 40 || nattn != 12 || nmoe != 36 || ndense != 4) return fail("layer pattern");
    if (!require_i32_array(kv, "nemochonk.attention.head_count_kv", kv_arr, err) ||
        !require_i32_array(kv, "nemochonk.feed_forward_length", ff_arr, err) ||
        !require_i32_array(kv, "nemochonk.expert_feed_forward_length", exp_arr, err))
        return fail(err);
    if (kv["tokenizer.ggml.model"].s != "gpt2" || kv["tokenizer.ggml.pre"].s != "tekken-num3")
        return fail("tokenizer model/pre");
    if (load_tokenizer) {
        out.tok.pre = kv["tokenizer.ggml.pre"].s;
        out.tok.model = kv["tokenizer.ggml.model"].s;
        out.tok.bos = uint32_t(kv["tokenizer.ggml.bos_token_id"].u);
        out.tok.eos = uint32_t(kv["tokenizer.ggml.eos_token_id"].u);
        out.tok.unk = uint32_t(kv["tokenizer.ggml.unknown_token_id"].u);
        out.tok.pad = uint32_t(kv["tokenizer.ggml.padding_token_id"].u);
        out.tok.add_bos = kv["tokenizer.ggml.add_bos_token"].b;
        out.tok.add_eos = kv["tokenizer.ggml.add_eos_token"].b;
        out.tok.chat_template = kv["tokenizer.chat_template"].s;
        if (out.tok.tokens.size() != kV || out.tok.merges.empty())
            return fail("tokenizer arrays");
        // Second pass: token types array (streamed compactly from shard 0).
        {
            Fd &f = fds[0];
            Cursor c{f};
            c.pos = 4 + 4;
            c.num<uint64_t>(); // n_tensors
            uint64_t n_kv = c.num<uint64_t>();
            bool found = false;
            for (uint64_t ki = 0; ki < n_kv && !found; ++ki) {
                std::string key = c.str();
                uint32_t type = c.num<uint32_t>();
                if (type == kString) { c.str(); continue; }
                if (type != kArray) { KV x; if (!read_scalar(c, type, x)) break; continue; }
                uint32_t sub = c.num<uint32_t>();
                uint64_t n = c.num<uint64_t>();
                if (key == "tokenizer.ggml.token_type" && sub == kI32 && n == kV) {
                    out.tok.types.resize(size_t(n));
                    if (!c.bytes(out.tok.types.data(), size_t(n) * 4)) return fail("token types read");
                    found = true;
                    break;
                }
                if (sub == kString) { for (uint64_t i = 0; i < n; ++i) c.str(); }
                else {
                    uint64_t esz = 0;
                    switch (sub) {
                    case kU8: case kI8: case kBool: esz = 1; break;
                    case kU16: case kI16: esz = 2; break;
                    case kU32: case kI32: case kF32: esz = 4; break;
                    case kU64: case kI64: case kF64: esz = 8; break;
                    default: return fail("array subtype scan");
                    }
                    c.skip(n * esz);
                }
                if (!c.ok) return fail("kv rescan");
            }
            if (!found) return fail("token_type array missing");
        }
    }
    // Collect tensors and validate exact schema.
    auto schema = schema_map();
    std::unordered_map<std::string, TensorMeta> seen;
    for (int s = 0; s < kParts; ++s) {
        for (auto &[name, t] : shard_tensors[s]) {
            t.abs_off = out.data_off[s] + t.rel_off;
            if (require_sizes) {
                if (t.rel_off > fds[s].size - std::min<uint64_t>(fds[s].size, out.data_off[s]) ||
                    t.abs_off > fds[s].size || t.bytes > fds[s].size - t.abs_off)
                    return fail("tensor span outside file " + t.name);
            }
            if (!seen.emplace(name, t).second) return fail("duplicate tensor " + name);
        }
    }
    if (seen.size() != schema.size()) return fail("tensor count seen=" + std::to_string(seen.size()) + " schema=" + std::to_string(schema.size()));
    for (auto &[wname, want] : schema) {
        std::string name = wname.substr(3);
        auto it = seen.find(name);
        if (it == seen.end()) return fail("missing tensor " + name);
        const auto &t = it->second;
        if (t.dtype != want.dtype || t.nd != want.nd) return fail("tensor dtype/nd " + name);
        for (uint32_t i = 0; i < t.nd; ++i)
            if (t.dims[i] != want.dims[i]) return fail("tensor dims " + name);
        if (t.bytes != want.bytes) return fail("tensor bytes " + name);
    }
    out.tensors = std::move(seen);
    if (keep_fds) {
        for (int s = 0; s < kParts; ++s) {
            (*keep_fds)[s] = fds[s].release();
        }
    }
    return true;
}

RankSlice plan_slice(const TensorMeta &t, uint32_t rank, Split split) {
    RankSlice s{};
    if (t.nd != 2 && t.nd != 1) {
        s.shard = t.shard;
        return s;
    }
    const uint32_t elemsz = t.dtype == kGgufF32 ? 4 : 2;
    // A 1-D vector split by rows is [total][1].
    const uint32_t N = t.nd == 2 ? uint32_t(t.dims[1]) : (split == Split::Full ? 1u : uint32_t(t.dims[0]));
    const uint32_t K = t.nd == 2 ? uint32_t(t.dims[0]) : (split == Split::Full ? uint32_t(t.dims[0]) : 1u);
    s.shard = t.shard;
    s.glob_rows = N;
    s.glob_cols = K;
    auto ext = [&](uint32_t total, uint32_t &local, uint32_t &off) {
        uint32_t blocks = total / 32, base = blocks / 3, rem = blocks % 3;
        local = (base + (rank < rem ? 1u : 0u)) * 32;
        off = (rank * base + (rank < rem ? rank : rem)) * 32;
    };
    if (split == Split::Full) {
        s.replicated = true;
        s.rows = N; s.cols = K; s.row_off = 0; s.col_off = 0;
        s.src_off = t.abs_off;
        s.src_row_bytes = uint64_t(K) * elemsz;
        s.src_row_stride = 1;
        s.bytes = uint64_t(N) * K * elemsz;
        return s;
    }
    if (split == Split::Row32) {
        ext(N, s.rows, s.row_off);
        s.cols = K;
        s.col_off = 0;
        s.src_off = t.abs_off + uint64_t(s.row_off) * K * elemsz;
        s.src_row_bytes = uint64_t(K) * elemsz;
        s.src_row_stride = 1;
        s.bytes = uint64_t(s.rows) * K * elemsz;
        return s;
    }
    // Col32: full rows, local contiguous col block per row.
    s.rows = N;
    s.col_off = 0;
    uint32_t lc = 0;
    ext(K, lc, s.col_off);
    s.cols = lc;
    s.src_off = t.abs_off + uint64_t(s.col_off) * elemsz;
    s.src_row_bytes = uint64_t(lc) * elemsz;
    s.src_row_stride = 0; // row by row with source stride K*elemsz
    s.bytes = uint64_t(N) * lc * elemsz;
    return s;
}

namespace {

size_t string_request_bytes(const std::string &s) {
    // libstdc++ stores strings of up to 15 bytes inline; larger strings request
    // capacity + 1 heap bytes.
    return s.capacity() > 15 ? s.capacity() + 1 : 0;
}

size_t string_vector_request_bytes(const std::vector<std::string> &v) {
    size_t total = v.capacity() * sizeof(std::string);
    for (const auto &s : v) total += string_request_bytes(s);
    return total;
}

} // namespace

size_t nemo_tokenizer_meta_bytes(const TokenizerMeta &tok) {
    size_t total = string_vector_request_bytes(tok.tokens);
    total += string_vector_request_bytes(tok.merges);
    total += tok.types.capacity() * sizeof(int32_t);
    total += string_request_bytes(tok.pre);
    total += string_request_bytes(tok.model);
    total += string_request_bytes(tok.chat_template);
    return total;
}

size_t nemo_model_meta_bytes(const ModelMeta &meta) {
    size_t total = 0;
    for (const auto &path : meta.paths) total += string_request_bytes(path);
    total += meta.tensors.bucket_count() * sizeof(void *);
    total += meta.tensors.size() *
        (sizeof(std::pair<const std::string, TensorMeta>) + sizeof(void *));
    for (const auto &entry : meta.tensors) {
        total += string_request_bytes(entry.first);
        total += string_request_bytes(entry.second.name);
    }
    return total;
}

bool nemo_arena_accounting(uint32_t rank, NemoArenaAccounting &out) {
    out = {};
    if (rank >= 3) return false;
    const auto schema = schema_map();
    std::unordered_map<std::string, Split> splits;
    for (const auto &b : expected_2d_binds()) splits.emplace(b.name, b.split);
    uint64_t cursor = 0;
    uint64_t binds_bytes = 0;
    uint32_t bind_count = 0;
    for (const auto &entry : schema) {
        const TensorMeta &t = entry.second;
        const std::string name = entry.first.substr(3);
        if (is_expert_table_name(name)) continue;
        auto sit = splits.find(name);
        const Split split = sit == splits.end() ? Split::Full : sit->second;
        const RankSlice rs = plan_slice(t, rank, split);
        if (!rs.bytes) return false;
        cursor = (cursor + 255u) / 256u * 256u;
        const uint64_t bytes = (uint64_t(rs.bytes) + 255u) / 256u * 256u;
        cursor += bytes;
        binds_bytes += bytes;
        ++bind_count;
    }
    const uint32_t nex = kExpertEnd[rank] - kExpertBegin[rank];
    uint64_t experts_bytes = 0;
    uint32_t expert_tables = 0;
    for (int li = 0; li < kLayers; ++li) {
        if (!layer_shapes()[li].moe) continue;
        for (int up = 0; up < 2; ++up) {
            const uint32_t K = uint32_t(up ? kLatent : kMoeF);
            const uint32_t N = uint32_t(up ? kMoeF : kLatent);
            const uint32_t B = K / 32;
            const uint64_t dbytes = uint64_t(N) * uint64_t(K) / 2u;
            const uint64_t sbytes = uint64_t(N) * uint64_t(B);
            const uint64_t dslot = (dbytes + 255u) / 256u * 256u;
            const uint64_t sslot = (sbytes + 255u) / 256u * 256u;
            for (uint32_t i = 0; i < nex; ++i) {
                cursor = (cursor + 255u) / 256u * 256u;
                cursor += dslot;
                cursor = (cursor + 255u) / 256u * 256u;
                cursor += sslot;
                experts_bytes += dslot + sslot;
                ++expert_tables;
            }
        }
    }
    out.binds_bytes = binds_bytes;
    out.experts_bytes = experts_bytes;
    out.arena_cursor = cursor;
    out.arena_bytes =
        (cursor + kNemoArenaAlign - 1u) / kNemoArenaAlign * kNemoArenaAlign;
    out.bind_count = bind_count;
    out.expert_tables = expert_tables;
    return true;
}

void deinterleave_mxfp4_rows(const uint8_t *src, uint32_t rows, uint32_t blocks_per_row,
                             uint8_t *data, uint8_t *scales) {
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *s = src + size_t(r) * blocks_per_row * 17;
        uint8_t *d = data + size_t(r) * blocks_per_row * 16;
        uint8_t *e = scales + size_t(r) * blocks_per_row;
        for (uint32_t b = 0; b < blocks_per_row; ++b) {
            *e++ = s[b * 17];
            std::memcpy(d + size_t(b) * 16, s + b * 17 + 1, 16);
        }
    }
}

void ordered_route_layout(const uint32_t *ids, uint32_t total_rows, uint32_t row_start,
                          uint32_t chunk_rows, uint32_t *map, OrderedRouteLayout *layout) {
    OrderedRouteLayout out{};
    if (row_start > total_rows) row_start = total_rows;
    if (chunk_rows > total_rows - row_start) chunk_rows = total_rows - row_start;
    for (uint32_t r = 0; r < row_start; ++r) {
        for (uint32_t k = 0; k < uint32_t(kTopK); ++k)
            ++out.local_start[expert_owner(ids[size_t(r) * kTopK + k])];
    }
    for (uint32_t r = 0; r < chunk_rows; ++r) {
        for (uint32_t k = 0; k < uint32_t(kTopK); ++k)
            ++out.counts[expert_owner(ids[size_t(row_start + r) * kTopK + k])];
    }
    uint32_t offsets[3] = {0u, out.counts[0] * uint32_t(kLatent),
                           (out.counts[0] + out.counts[1]) * uint32_t(kLatent)};
    uint32_t cursor[3] = {0u, 0u, 0u};
    for (uint32_t r = 0; r < chunk_rows; ++r) {
        for (uint32_t k = 0; k < uint32_t(kTopK); ++k) {
            uint32_t owner = expert_owner(ids[size_t(row_start + r) * kTopK + k]);
            map[size_t(r) * kTopK + k] = offsets[owner] + cursor[owner] * uint32_t(kLatent);
            ++cursor[owner];
        }
    }
    if (layout) *layout = out;
}

bool route_topk_ref(const float *logits, const float *bias, uint32_t *ids, float *weights,
                    float routed_scale) {
    float sig[kExperts];
    uint8_t used[kExperts] = {};
    if (!std::isfinite(routed_scale)) return false;
    for (int e = 0; e < kExperts; ++e) {
        if (!std::isfinite(logits[e] + bias[e])) return false;
        sig[e] = 1.f / (1.f + std::exp(-logits[e]));
    }
    float total = 0.f;
    for (int k = 0; k < kTopK; ++k) {
        int best = -1;
        float bv = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < kExperts; ++e) {
            if (used[e]) continue;
            float v = logits[e] + bias[e];
            if (v > bv) { bv = v; best = e; }
        }
        if (best < 0) return false;
        used[best] = 1;
        ids[k] = uint32_t(best);
        weights[k] = sig[best];
        total += sig[best];
    }
    for (int k = 0; k < kTopK; ++k)
        weights[k] = route_norm_weight_f32(weights[k], total, routed_scale);
    return true;
}

} // namespace nemo
