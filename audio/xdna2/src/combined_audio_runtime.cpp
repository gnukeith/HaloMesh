#include "combined_audio_runtime.hpp"

#include "sha256.hpp"
#include "json.hpp"
#include "../kernels/resident/resident_abi.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sys/stat.h>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace hm::audio::xdna2 {
namespace {

bool mul_overflow(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool is_hex64(const std::string &s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
                         (c >= 'A' && c <= 'F');
        if (!hex) return false;
    }
    return true;
}

int32_t group_id_for(uint32_t index) {
    switch (index) {
    case 1: return 1;
    case 3: return 3;
    case 4: return 4;
    case 5: return 5;
    default: return -1;
    }
}

KernelArgKind arg_kind(kernel::Argument const &a) {
    if (a.storage != kernel::Storage::Scalar) return KernelArgKind::Buffer;
    return a.bytes == 8 ? KernelArgKind::ScalarU64 : KernelArgKind::ScalarU32;
}

KernelBoFlag map_bo_flag(kernel::Storage storage) {
    switch (storage) {
    case kernel::Storage::Cacheable: return KernelBoFlag::Cacheable;
    case kernel::Storage::HostOnly: return KernelBoFlag::HostOnly;
    default: return KernelBoFlag::Normal;
    }
}

bool same_abi(const KernelAbi &a, const KernelAbi &b) {
    if (a.kernel_name != b.kernel_name || a.args.size() != b.args.size()) return false;
    for (size_t i = 0; i < a.args.size(); ++i) {
        const auto &x = a.args[i];
        const auto &y = b.args[i];
        if (x.index != y.index || x.kind != y.kind || x.name != y.name ||
            x.min_buffer_bytes != y.min_buffer_bytes || x.byte_offset != y.byte_offset ||
            x.bo_flag != y.bo_flag || x.memory_group != y.memory_group) return false;
    }
    return true;
}

bool set_contains(const std::vector<int32_t> &v, uint32_t i, int32_t want) {
    return i < v.size() && v[i] == want;
}

bool safe_relative_path(const std::string &p) {
    if (p.empty() || p.find('\0') != std::string::npos || p[0] == '/') return false;
    size_t start = 0;
    while (start <= p.size()) {
        const size_t end = p.find('/', start);
        const size_t len = (end == std::string::npos ? p.size() : end) - start;
        if (len == 0 || (len == 1 && p[start] == '.') ||
            (len == 2 && p[start] == '.' && p[start + 1] == '.')) return false;
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return true;
}

bool read_file_capped(const std::string &path, size_t max_bytes, std::vector<uint8_t> &out,
                      std::string &err) {
    out.clear();
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.good()) {
        err = "cannot open package file: " + path;
        return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz < 0 || uint64_t(sz) > max_bytes) {
        err = "package file exceeds allowed size: " + path;
        return false;
    }
    out.resize(size_t(sz));
    in.seekg(0);
    if (sz > 0 && !in.read(reinterpret_cast<char *>(out.data()), sz)) {
        err = "cannot read package file: " + path;
        return false;
    }
    return true;
}

std::string json_string(const hm::json::Value &obj, const char *key, std::string &err) {
    const auto *v = obj.find(key);
    if (!v || v->kind != hm::json::Value::Kind::String) {
        err = std::string("resident manifest missing string field: ") + key;
        return {};
    }
    return std::string(v->string());
}

uint64_t json_uint(const hm::json::Value &obj, const char *key, std::string &err) {
    const auto *v = obj.find(key);
    if (!v || v->kind != hm::json::Value::Kind::Number) {
        err = std::string("resident manifest missing integer field: ") + key;
        return 0;
    }
    try {
        const int64_t n = v->integer();
        if (n < 0) {
            err = std::string("resident manifest negative field: ") + key;
            return 0;
        }
        return uint64_t(n);
    } catch (...) {
        err = std::string("resident manifest invalid integer field: ") + key;
        return 0;
    }
}

struct SumsEntry {
    std::string sha256;
    std::string path;
};

struct AuthenticatedResident {
    ResidentPackageInfo info;
    std::vector<std::pair<std::string, CombinedProgramSpec>> programs;
    std::string rowops_switches_abs;
};

bool verify_package_ref(const hm::json::Value &obj, const std::string &label,
                        const std::string &package_dir,
                        const std::unordered_map<std::string, std::string> &sums,
                        std::string &out_abs, std::string &out_sha, std::string &err) {
    const std::string path = json_string(obj, "path", err);
    if (err.empty()) err.clear();
    if (path.empty() || !safe_relative_path(path)) {
        err = "resident manifest " + label + " path is unsafe";
        return false;
    }
    const std::string sha = json_string(obj, "sha256", err);
    if (!is_hex64(sha)) {
        err = "resident manifest " + label + " sha256 invalid";
        return false;
    }
    const auto it = sums.find(path);
    if (it == sums.end() || !constant_time_hex_equal(it->second, sha)) {
        err = "resident manifest " + label + " is not authenticated by SHA256SUMS";
        return false;
    }
    out_abs = package_dir + "/" + path;
    out_sha = sha;
    return true;
}

std::vector<std::string> expected_resident_keys(
    std::unordered_map<std::string, std::tuple<uint32_t, uint32_t, uint32_t, uint32_t,
                                               CombinedProgramKind>> &specs) {
    specs.clear();
    std::vector<std::string> keys;
    const std::array<uint32_t, 6> mpads = {16, 32, 64, 112, 208, 448};
    const std::array<std::pair<uint32_t, uint32_t>, 8> enc_pairs = {{
        {768, 768}, {768, 1024}, {768, 1536}, {768, 2304},
        {768, 15104}, {1024, 1024}, {4096, 768}, {2304, 768},
    }};
    const std::array<std::pair<uint32_t, uint32_t>, 8> bias_pairs = {{
        {9, 256}, {256, 256}, {768, 768}, {768, 1536},
        {768, 2304}, {768, 15104}, {2304, 768}, {4096, 768},
    }};
    const std::array<std::pair<uint32_t, uint32_t>, 5> dec_pairs = {{
        {1024, 512}, {1024, 1024}, {1024, 3072}, {1024, 16384}, {3072, 1024},
    }};
    auto add = [&](const std::string &key, uint32_t slot, uint32_t m, uint32_t k, uint32_t n,
                   CombinedProgramKind kind) {
        specs.emplace(key, std::make_tuple(slot, m, k, n, kind));
        keys.push_back(key);
    };
    for (uint32_t s = 0; s < 6u; ++s) {
        for (const auto &[k, n] : enc_pairs) {
            add("enc_m" + std::to_string(mpads[s]) + "_k" + std::to_string(k) + "_n" +
                    std::to_string(n), s, mpads[s], k, n, CombinedProgramKind::GemmUnbiased);
        }
    }
    for (const auto &[k, n] : dec_pairs) {
        add("dec_m16_k" + std::to_string(k) + "_n" + std::to_string(n), 6, 16, k, n,
            CombinedProgramKind::GemmUnbiased);
    }
    for (uint32_t s = 0; s < 6u; ++s) {
        for (const auto &[k, n] : bias_pairs) {
            add("bias_m" + std::to_string(mpads[s]) + "_k" + std::to_string(k) + "_n" +
                    std::to_string(n), 8, mpads[s], k, n, CombinedProgramKind::GemmBiased);
        }
    }
    return keys;
}

// ---- Trustworthy xclbin AIE_PARTITION metadata parser (host-side, no XRT) ----
uint16_t xcl_le16(const uint8_t *p) {
    return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8u);
}
uint32_t xcl_le32(const uint8_t *p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8u | uint32_t(p[2]) << 16u |
           uint32_t(p[3]) << 24u;
}
uint64_t xcl_le64(const uint8_t *p) {
    return uint64_t(xcl_le32(p)) | uint64_t(xcl_le32(p + 4)) << 32u;
}
struct XclSection {
    uint32_t kind = 0;
    std::string name;
    uint64_t offset = 0;
    uint64_t size = 0;
};
bool parse_xclbin_sections(const uint8_t *bytes, size_t size, std::vector<XclSection> &out,
                           std::string &err) {
    out.clear();
    if (!bytes || size < 496 || std::memcmp(bytes, "xclbin2\0", 8) != 0) {
        err = "xclbin magic or header truncated";
        return false;
    }
    if (xcl_le64(bytes + 304) != size) {
        err = "xclbin file length field mismatch";
        return false;
    }
    const uint32_t count = xcl_le32(bytes + 448);
    if (count == 0 || count > 64) {
        err = "xclbin section count out of range";
        return false;
    }
    const uint64_t table_end = 456ull + uint64_t(count) * 40ull;
    if (table_end > size) {
        err = "xclbin section table truncated";
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *h = bytes + 456 + uint64_t(i) * 40;
        XclSection sec;
        sec.kind = xcl_le32(h);
        const uint8_t *name = h + 4;
        size_t nlen = 0;
        while (nlen < 16 && name[nlen] != 0) ++nlen;
        sec.name.assign(reinterpret_cast<const char *>(name), nlen);
        sec.offset = xcl_le64(h + 24);
        sec.size = xcl_le64(h + 32);
        if (sec.offset > size || sec.size > size - sec.offset ||
            (sec.size != 0 && sec.offset < table_end)) {
            err = "xclbin section range invalid or overlaps header table";
            return false;
        }
        out.push_back(std::move(sec));
    }
    return true;
}
bool has_exact_text(std::string_view text, std::string_view needle) {
    return text.find(needle) != std::string_view::npos;
}

bool authenticate_resident_package(const std::string &package_dir, AuthenticatedResident &out,
                                   std::string &err) {
    err.clear();
    if (package_dir.empty() || package_dir.find('\0') != std::string::npos) {
        err = "resident package directory is empty or invalid";
        return false;
    }
    std::vector<uint8_t> sums_bytes;
    if (!read_file_capped(package_dir + "/SHA256SUMS", 1u << 20, sums_bytes, err)) return false;
    const std::string sums_sha = sha256_hex(sums_bytes.data(), sums_bytes.size());
    if (!constant_time_hex_equal(sums_sha, kResidentFinalSumsSha256)) {
        err = "resident SHA256SUMS is not the authenticated deployment manifest anchor";
        return false;
    }
    std::unordered_map<std::string, std::string> sums;
    const std::string sums_text(sums_bytes.begin(), sums_bytes.end());
    size_t pos = 0;
    size_t entries = 0;
    while (pos < sums_text.size()) {
        size_t eol = sums_text.find('\n', pos);
        if (eol == std::string::npos) eol = sums_text.size();
        std::string line = sums_text.substr(pos, eol - pos);
        pos = eol + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line.size() < 67 || line[64] != ' ' || line[65] != ' ') {
            err = "resident SHA256SUMS malformed line";
            return false;
        }
        const std::string sha = line.substr(0, 64);
        const std::string path = line.substr(66);
        if (!is_hex64(sha) || !safe_relative_path(path)) {
            err = "resident SHA256SUMS invalid digest or unsafe path";
            return false;
        }
        if (!sums.emplace(path, sha).second) {
            err = "resident SHA256SUMS duplicate path: " + path;
            return false;
        }
        std::string actual;
        if (!sha256_file_hex(package_dir + "/" + path, actual, err)) return false;
        if (!constant_time_hex_equal(actual, sha)) {
            err = "resident package file digest mismatch: " + path;
            return false;
        }
        ++entries;
    }
    if (entries == 0) {
        err = "resident SHA256SUMS is empty";
        return false;
    }
    const auto man_it = sums.find("resident.json");
    if (man_it == sums.end()) {
        err = "resident SHA256SUMS does not cover resident.json";
        return false;
    }
    std::vector<uint8_t> man_bytes;
    if (!read_file_capped(package_dir + "/resident.json", 1u << 20, man_bytes, err)) return false;
    const std::string man_sha = sha256_hex(man_bytes.data(), man_bytes.size());
    if (!constant_time_hex_equal(man_sha, kResidentFinalManifestSha256) ||
        !constant_time_hex_equal(man_it->second, kResidentFinalManifestSha256)) {
        err = "resident.json is not the authenticated deployment manifest";
        return false;
    }
    hm::json::Value root;
    try {
        root = hm::json::parse(std::string_view(reinterpret_cast<const char *>(man_bytes.data()),
                                                man_bytes.size()));
    } catch (const std::exception &e) {
        err = std::string("resident.json parse failed: ") + e.what();
        return false;
    }
    const auto *res = root.find("resident");
    if (!res || res->kind != hm::json::Value::Kind::Object) {
        err = "resident.json missing resident object";
        return false;
    }
    if (json_string(*res, "kernel_name", err) != kCombinedAudioKernelName ||
        !err.empty() ||
        json_string(*res, "instance", err) != kCombinedAudioInstance ||
        !err.empty()) {
        err = "resident.json kernel identity mismatch";
        return false;
    }
    const std::string type = json_string(*res, "type", err);
    if (type != "dpu" || json_uint(*res, "dpu_kernel_id", err) != kCombinedAudioDpuKernelId ||
        json_uint(*res, "opcode", err) != kCombinedAudioOpcode ||
        json_uint(*res, "layout_version", err) != 1u ||
        json_uint(*res, "units", err) != 1u ||
        json_uint(*res, "cols", err) != kCombinedAudioPhysicalCols) {
        err = "resident.json contradicts verified HM_AUDIO 2-column single-unit contract";
        return false;
    }
    if (!err.empty()) {
        err = "resident.json numeric manifest field invalid";
        return false;
    }
    out.info.package_dir = package_dir;
    out.info.manifest_sha256 = man_sha;
    out.info.sums_sha256 = sums_sha;
    out.info.cols = kCombinedAudioPhysicalCols;
    out.info.units = 1;
    out.info.kernel_id = kCombinedAudioDpuKernelId;
    out.info.pdi_sha256 = json_string(*res, "pdi_sha256", err);
    if (!is_hex64(out.info.pdi_sha256)) {
        err = "resident.json pdi_sha256 invalid";
        return false;
    }
    std::string xcl_sha;
    if (!verify_package_ref(res->at("xclbin"), "xclbin", package_dir, sums,
                            out.info.xclbin_path, xcl_sha, err)) return false;
    out.info.xclbin_sha256 = xcl_sha;
    std::vector<uint8_t> xclbin_bytes;
    if (!read_file_capped(out.info.xclbin_path, 4u << 20, xclbin_bytes, err)) return false;
    ResidentPartitionEvidence partition_evidence;
    if (!verify_resident_xclbin_partition(xclbin_bytes.data(), xclbin_bytes.size(),
                                          out.info.pdi_sha256, partition_evidence, err)) {
        return false;
    }
    out.info.partition = std::move(partition_evidence);

    auto verify_abi = [&](const char *key, const char *expected_sha, std::string &abs,
                          std::string &sha) {
        const auto *v = res->find(key);
        if (!v || v->kind != hm::json::Value::Kind::Object) {
            err = std::string("resident.json missing ABI field: ") + key;
            return false;
        }
        if (!verify_package_ref(*v, key, package_dir, sums, abs, sha, err)) return false;
        if (!constant_time_hex_equal(sha, expected_sha)) {
            err = std::string("resident.json ABI digest mismatch: ") + key;
            return false;
        }
        return true;
    };
    std::string tmp_path, tmp_sha;
    if (!verify_abi("abi", "fe6d989c8b71347d7918cb965c76f416c811f53e34093c59efae474db2159053",
                    tmp_path, tmp_sha) ||
        !verify_abi("bias_layout",
                    "f5877dd679557854bbd0d2a43a82d4a8f86828b724535b4f4f00f532ffe3d4b8",
                    tmp_path, tmp_sha) ||
        !verify_abi("base_layout",
                    "916cd0a04e1e8a1c7e172b42fbf35eb86711875c4c609c7479c90925eae8485e",
                    tmp_path, tmp_sha) ||
        !verify_abi("packet_abi",
                    "c0cdaa0397681e35880c47ee7f2ffe1220b8bb076d71d2629ca93e07a5943a67",
                    tmp_path, tmp_sha)) return false;

    const auto *rowops = res->find("rowops");
    if (!rowops || rowops->kind != hm::json::Value::Kind::Object ||
        json_uint(*rowops, "slot", err) != 7u) {
        err = "resident.json rowops slot must be 7";
        return false;
    }
    const auto *rsw = rowops->find("switches");
    if (!rsw || rsw->kind != hm::json::Value::Kind::Object ||
        !verify_package_ref(*rsw, "rowops.switches", package_dir, sums,
                            out.rowops_switches_abs, tmp_sha, err)) return false;
    out.info.rowops_switches_path = out.rowops_switches_abs;
    std::vector<uint8_t> rsw_bytes;
    if (!read_file_capped(out.rowops_switches_abs, kCombinedAudioMaxSwitchesBytes, rsw_bytes, err))
        return false;
    if (rsw_bytes.empty() || (rsw_bytes.size() & 3u) != 0) {
        err = "resident rowops.switches length invalid";
        return false;
    }
    CombinedProgramSpec row_spec;
    row_spec.kind = CombinedProgramKind::RowOps;
    row_spec.alias_slot = 7;
    row_spec.switches = rsw_bytes;
    out.programs.emplace_back(kResidentRowOpsKey, std::move(row_spec));

    const auto *tables = rowops->find("tables");
    if (!tables || tables->kind != hm::json::Value::Kind::Object) {
        err = "resident.json missing rowops tables";
        return false;
    }
    auto table_ref = [&](const char *name, uint64_t expected_size, std::string &out_path) {
        const auto *v = tables->find(name);
        if (!v || v->kind != hm::json::Value::Kind::Object) {
            err = std::string("resident.json missing table ") + name;
            return false;
        }
        std::string sha;
        if (!verify_package_ref(*v, name, package_dir, sums, out_path, sha, err)) return false;
        struct stat st {};
        if (stat(out_path.c_str(), &st) != 0 || uint64_t(st.st_size) != expected_size) {
            err = std::string("resident table size mismatch: ") + name;
            return false;
        }
        return true;
    };
    if (!table_ref("silu.bf16", 8192, out.info.silu_path) ||
        !table_ref("sigmoid.f32", 16384, out.info.sigmoid_path) ||
        !table_ref("rope96.bf16", 168192, out.info.rope96_path) ||
        !table_ref("rope128.bf16", 2097152, out.info.rope128_path)) return false;

    const auto *shapes = res->find("shapes");
    if (!shapes || shapes->kind != hm::json::Value::Kind::Object) {
        err = "resident.json missing shapes";
        return false;
    }
    std::unordered_map<std::string, std::tuple<uint32_t, uint32_t, uint32_t, uint32_t,
                                                CombinedProgramKind>> expected;
    const auto expected_keys = expected_resident_keys(expected);
    if (shapes->object_keys.size() != expected.size()) {
        err = "resident shapes count does not match 101 authenticated shapes";
        return false;
    }
    size_t matched = 0;
    for (const auto &kv : shapes->object_keys) {
        const auto eit = expected.find(kv);
        if (eit == expected.end()) {
            err = "resident.json unexpected shape key: " + kv;
            return false;
        }
        const auto &val = shapes->at(kv);
        if (val.kind != hm::json::Value::Kind::Object) {
            err = "resident shape entry is not object: " + kv;
            return false;
        }
        const uint64_t slot = json_uint(val, "slot", err);
        const uint64_t m = json_uint(val, "m_padded", err);
        const uint64_t k = json_uint(val, "k", err);
        const uint64_t n = json_uint(val, "n", err);
        if (!err.empty()) return false;
        const auto [eslot, em, ek, en, ekind] = eit->second;
        if (slot != eslot || m != em || k != ek || n != en) {
            err = "resident shape dimensions/slot mismatch: " + kv;
            return false;
        }
        if (json_string(val, "path", err) != "resident/" + kv + ".switches" || !err.empty()) {
            err = "resident shape path mismatch: " + kv;
            return false;
        }
        std::string abs, sha;
        if (!verify_package_ref(val, kv, package_dir, sums, abs, sha, err)) return false;
        std::vector<uint8_t> sw;
        if (!read_file_capped(abs, kCombinedAudioMaxSwitchesBytes, sw, err)) return false;
        if (sw.empty() || (sw.size() & 3u) != 0) {
            err = "resident shape switches length invalid: " + kv;
            return false;
        }
        CombinedProgramSpec spec;
        spec.kind = ekind;
        spec.alias_slot = uint32_t(slot);
        spec.m_padded = uint32_t(m);
        spec.k_logical = uint32_t(k);
        spec.n_padded = uint32_t(n);
        spec.n_logical = n == 15104u ? 14965u : uint32_t(n);
        spec.switches = std::move(sw);
        out.programs.emplace_back(kv, std::move(spec));
        ++matched;
    }
    if (matched != expected_keys.size()) {
        err = "resident shapes set incomplete";
        return false;
    }
    out.info.shape_count = matched;
    return true;
}

} // namespace

bool verify_resident_xclbin_partition(const uint8_t *bytes, size_t size,
                                      const std::string &expected_pdi_sha256,
                                      ResidentPartitionEvidence &out, std::string &err) {
    out = ResidentPartitionEvidence{};
    err.clear();
    if (!bytes || !is_hex64(expected_pdi_sha256)) {
        err = "resident xclbin partition proof requires bytes and pinned PDI digest";
        return false;
    }
    std::vector<XclSection> sections;
    if (!parse_xclbin_sections(bytes, size, sections, err)) return false;
    auto find_one = [&](uint32_t kind, const XclSection *&sec) {
        sec = nullptr;
        for (const auto &s : sections) {
            if (s.kind != kind) continue;
            if (sec) {
                err = "resident xclbin has duplicate required section kind " + std::to_string(kind);
                return false;
            }
            sec = &s;
        }
        if (!sec) {
            err = "resident xclbin missing required section kind " + std::to_string(kind);
            return false;
        }
        return true;
    };
    const XclSection *partition_sec = nullptr, *meta_sec = nullptr, *conn_sec = nullptr;
    if (!find_one(32, partition_sec) || !find_one(2, meta_sec) || !find_one(7, conn_sec))
        return false;
    const uint8_t *d = bytes + partition_sec->offset;
    const uint64_t n = partition_sec->size;
    if (n < 184 || d[0] != 0) {
        err = "resident xclbin AIE_PARTITION schema/size unsupported";
        return false;
    }
    const uint16_t width = xcl_le16(d + 32);
    if (width != kCombinedAudioPhysicalCols) {
        err = "resident xclbin AIE_PARTITION column_width is not 2";
        return false;
    }
    const uint32_t start_n = xcl_le32(d + 40);
    const uint32_t start_off = xcl_le32(d + 44);
    if (start_n == 0 || start_n > 64 || uint64_t(start_off) > n ||
        uint64_t(start_n) * 2ull > n - uint64_t(start_off)) {
        err = "resident xclbin AIE_PARTITION start_columns array invalid";
        return false;
    }
    std::vector<uint16_t> starts;
    starts.reserve(start_n);
    for (uint32_t i = 0; i < start_n; ++i)
        starts.push_back(xcl_le16(d + start_off + i * 2u));
    const uint32_t pdi_n = xcl_le32(d + 120);
    const uint32_t pdi_off = xcl_le32(d + 124);
    if (pdi_n != 1u || uint64_t(pdi_off) + 96ull > n) {
        err = "resident xclbin AIE_PARTITION must contain one PDI descriptor";
        return false;
    }
    const uint8_t *pdi = d + pdi_off;
    const uint32_t img_n = xcl_le32(pdi + 16);
    const uint32_t img_off = xcl_le32(pdi + 20);
    const uint32_t cdo_n = xcl_le32(pdi + 24);
    const uint32_t cdo_off = xcl_le32(pdi + 28);
    if (img_n == 0 || uint64_t(img_off) > n || uint64_t(img_n) > n - img_off) {
        err = "resident xclbin PDI image array invalid";
        return false;
    }
    if (cdo_n != 1u || uint64_t(cdo_off) > n || uint64_t(cdo_n) * 96ull > n - cdo_off) {
        err = "resident xclbin PDI must contain one CDO group";
        return false;
    }
    const uint8_t *cdo = d + cdo_off;
    const uint32_t ids_n = xcl_le32(cdo + 16);
    const uint32_t ids_off = xcl_le32(cdo + 20);
    if (ids_n != 1u || uint64_t(ids_off) > n || 8ull > n - ids_off) {
        err = "resident xclbin CDO DPU kernel id array invalid";
        return false;
    }
    const uint64_t dpu_id = xcl_le64(d + ids_off);
    if (dpu_id != kCombinedAudioDpuKernelId) {
        err = "resident xclbin CDO DPU kernel id is not 0x904";
        return false;
    }
    const std::string actual_pdi_sha =
        sha256_hex(d + img_off, size_t(img_n));
    if (!constant_time_hex_equal(actual_pdi_sha, expected_pdi_sha256)) {
        err = "resident xclbin embedded PDI digest contradicts signed manifest";
        return false;
    }
    const std::string_view meta(reinterpret_cast<const char *>(bytes + meta_sec->offset),
                                size_t(meta_sec->size));
    static constexpr const char *kMetaRequired[] = {
        "<kernel name=\"HM_AUDIO\" language=\"c\" type=\"dpu\">",
        "<extended-data subtype=\"1\" functional=\"0\" dpu_kernel_id=\"0x904\"/>",
        "<instance name=\"HMAUDIO\"/>",
        "<arg name=\"opcode\" addressQualifier=\"0\" id=\"0\" size=\"0x8\" offset=\"0x00\" hostOffset=\"0x0\" hostSize=\"0x8\" type=\"uint64_t\"/>",
        "<arg name=\"instr\" addressQualifier=\"1\" id=\"1\" size=\"0x8\" offset=\"0x8\" hostOffset=\"0x0\" hostSize=\"0x8\" type=\"char *\"/>",
        "<arg name=\"ninstr\" addressQualifier=\"0\" id=\"2\" size=\"0x4\" offset=\"0x10\" hostOffset=\"0x0\" hostSize=\"0x4\" type=\"uint32_t\"/>",
        "<arg name=\"bo0\" addressQualifier=\"1\" id=\"3\" size=\"0x8\" offset=\"0x14\" hostOffset=\"0x0\" hostSize=\"0x8\" type=\"void*\"/>",
        "<arg name=\"bo1\" addressQualifier=\"1\" id=\"4\" size=\"0x8\" offset=\"0x1c\" hostOffset=\"0x0\" hostSize=\"0x8\" type=\"void*\"/>",
        "<arg name=\"bo2\" addressQualifier=\"1\" id=\"5\" size=\"0x8\" offset=\"0x24\" hostOffset=\"0x0\" hostSize=\"0x8\" type=\"void*\"/>",
    };
    for (const char *needle : kMetaRequired) {
        if (!has_exact_text(meta, needle)) {
            err = std::string("resident xclbin metadata mismatch: missing ") + needle;
            return false;
        }
    }
    const uint8_t *cbytes = bytes + conn_sec->offset;
    const uint64_t cn = conn_sec->size;
    if (cn < 4 || xcl_le32(cbytes) != 4u || 4ull + 4ull * 12ull > cn) {
        err = "resident xclbin connectivity table invalid";
        return false;
    }
    static constexpr uint32_t kConnArg[4] = {1, 3, 4, 5};
    static constexpr uint32_t kConnMem[4] = {1, 0, 0, 0};
    for (uint32_t i = 0; i < 4; ++i) {
        const uint8_t *c = cbytes + 4 + i * 12u;
        if (xcl_le32(c) != kConnArg[i] || xcl_le32(c + 8) != kConnMem[i]) {
            err = "resident xclbin connectivity contradicts HM_AUDIO ABI";
            return false;
        }
    }
    out.verified = true;
    out.partition_count = 1;
    out.column_width = width;
    out.start_columns = std::move(starts);
    out.pdi_count = pdi_n;
    out.cdo_group_count = cdo_n;
    out.dpu_kernel_id = uint32_t(dpu_id);
    out.pdi_digest_matches_manifest = true;
    out.embedded_metadata_matches = true;
    out.connectivity_matches = true;
    return true;
}

KernelAbi combined_audio_kernel_abi() {
    KernelAbi abi;
    abi.kernel_name = kCombinedAudioKernelName;
    for (uint32_t i = 0; i < std::size(kernel::arguments); ++i) {
        const auto &a = kernel::arguments[i];
        KernelArgSpec arg;
        arg.index = i;
        arg.kind = arg_kind(a);
        arg.name = a.name;
        arg.min_buffer_bytes =
            a.storage != kernel::Storage::Scalar ? (i == 1 ? 4ull : 2ull) : 0ull;
        arg.byte_offset = a.offset;
        arg.bo_flag = map_bo_flag(a.storage);
        arg.memory_group = a.storage != kernel::Storage::Scalar ? group_id_for(i) : -1;
        abi.args.push_back(arg);
    }
    return abi;
}

bool validate_combined_audio_kernel_abi(const KernelAbi &abi, std::string &err) {
    if (!validate_kernel_abi(abi, err)) return false;
    if (!same_abi(abi, combined_audio_kernel_abi())) {
        err = "combined HM_AUDIO ABI mismatch (must be common six-argument opcode 3 ABI)";
        return false;
    }
    return true;
}

bool combined_gemm_layout(uint32_t m_padded, uint32_t k_logical, uint32_t n_padded,
                          kernel::Layout &out, std::string &err) {
    bool m_ok = false;
    for (uint32_t v : {16u, 32u, 64u, 112u, 208u, 448u}) m_ok |= (m_padded == v);
    if (!m_ok) {
        err = "combined GEMM Mpad must be one of 16/32/64/112/208/448";
        return false;
    }
    if (k_logical == 0) {
        err = "combined GEMM logical K must be > 0";
        return false;
    }
    if (n_padded == 0 || (n_padded % 64u) != 0) {
        err = "combined GEMM Npad must be a positive multiple of 64";
        return false;
    }
    uint64_t kpad = (uint64_t(k_logical) + 63ull) / 64ull * 64ull;
    if (kpad == 0 || kpad > std::numeric_limits<uint32_t>::max()) {
        err = "combined GEMM Kpad overflow";
        return false;
    }
    out = kernel::Layout{false, 1u, m_padded, size_t(kpad), n_padded};
    return true;
}

bool combined_pack_weight_biased(const kernel::Layout &layout, const uint16_t *w_nk,
                                 const uint16_t *bias_n, uint32_t n_valid, uint32_t k_valid,
                                 std::vector<uint16_t> &out, std::string &err) {
    if (layout.dec_one || layout.cols != 1 || !w_nk || !bias_n || n_valid == 0 ||
        k_valid == 0 || n_valid > layout.n || k_valid > layout.k) {
        err = "invalid combined biased weight layout/input";
        return false;
    }
    uint64_t elems = 0;
    if (!mul_overflow(layout.n, layout.k / 64u * 65u, elems) ||
        elems > std::numeric_limits<size_t>::max()) {
        err = "combined biased B element count overflow";
        return false;
    }
    out.assign(size_t(elems), 0u);
    for (uint32_t n = 0; n < n_valid; ++n) {
        for (uint32_t k = 0; k < k_valid; ++k) {
            const size_t t = layout.b(k, n);
            const size_t idx = (t / 4096u) * 4160u + (t % 4096u);
            if (idx >= out.size()) {
                err = "combined biased weight offset out of range";
                return false;
            }
            out[idx] = w_nk[size_t(n) * k_valid + k];
        }
    }
    for (uint32_t n = 0; n < n_valid; ++n) {
        const size_t t = layout.b(k_valid - 1u, n);
        const size_t idx = (t / 4096u) * 4160u + 4096u + (n % 64u);
        if (idx >= out.size()) {
            err = "combined biased bias offset out of range";
            return false;
        }
        out[idx] = bias_n[n];
    }
    return true;
}

bool combined_pack_weight_unbiased(const kernel::Layout &layout, const uint16_t *w_nk,
                                   uint32_t n_valid, uint32_t k_valid,
                                   std::vector<uint16_t> &out, std::string &err) {
    if (layout.dec_one || layout.cols != 1 || !w_nk || n_valid == 0 || k_valid == 0 ||
        n_valid > layout.n || k_valid > layout.k) {
        err = "invalid combined unbiased weight layout/input";
        return false;
    }
    uint64_t elems = 0;
    if (!mul_overflow(layout.n, layout.k / 64u * 65u, elems) ||
        elems > std::numeric_limits<size_t>::max()) {
        err = "combined unbiased B element count overflow";
        return false;
    }
    out.assign(size_t(elems), 0u);
    for (uint32_t n = 0; n < n_valid; ++n) {
        for (uint32_t k = 0; k < k_valid; ++k) {
            const size_t t = layout.b(k, n);
            const size_t idx = (t / 4096u) * 4160u + (t % 4096u);
            if (idx >= out.size()) {
                err = "combined unbiased weight offset out of range";
                return false;
            }
            out[idx] = w_nk[size_t(n) * k_valid + k];
        }
    }
    return true;
}

bool combined_pack_activation(const kernel::Layout &layout, const uint16_t *src_mk,
                              uint32_t m_valid, uint32_t k_valid,
                              std::vector<uint16_t> &out, std::string &err) {
    if (layout.dec_one || layout.cols != 1 || !src_mk || m_valid == 0 || k_valid == 0 ||
        m_valid > layout.m || k_valid > layout.k) {
        err = "invalid combined activation layout/input";
        return false;
    }
    uint64_t elems = 0;
    if (!mul_overflow(layout.m, layout.k, elems) || elems > std::numeric_limits<size_t>::max()) {
        err = "combined A element count overflow";
        return false;
    }
    out.assign(size_t(elems), 0u);
    for (uint32_t row = 0; row < m_valid; ++row) {
        for (uint32_t inner = 0; inner < k_valid; ++inner) {
            const size_t idx = layout.a(row, inner);
            if (idx >= out.size()) {
                err = "combined activation offset out of range";
                return false;
            }
            out[idx] = src_mk[size_t(row) * k_valid + inner];
        }
    }
    return true;
}

bool combined_unpack_output(const kernel::Layout &layout, const uint16_t *c_packed,
                            uint32_t m_valid, uint32_t n_valid,
                            std::vector<uint16_t> &out, std::string &err) {
    if (layout.dec_one || layout.cols != 1 || !c_packed || m_valid == 0 || n_valid == 0 ||
        m_valid > layout.m || n_valid > layout.n) {
        err = "invalid combined output layout/input";
        return false;
    }
    uint64_t elems = 0;
    if (!mul_overflow(m_valid, n_valid, elems) || elems > std::numeric_limits<size_t>::max()) {
        err = "combined output element count overflow";
        return false;
    }
    out.assign(size_t(elems), 0u);
    const size_t c_elems = size_t(layout.m) * size_t(layout.n);
    for (uint32_t row = 0; row < m_valid; ++row) {
        for (uint32_t col = 0; col < n_valid; ++col) {
            const size_t idx = layout.c(row, col);
            if (idx >= c_elems) {
                err = "combined output offset out of range";
                return false;
            }
            out[size_t(row) * n_valid + col] = c_packed[idx];
        }
    }
    return true;
}

struct CombinedAudioBinder::Impl {
    XrtHostApi *injected = nullptr;
    std::unique_ptr<XrtHostApi> owned_api;
    XrtHostApi *api = nullptr;
    bool device_initialized = false;
    bool open = false;
    bool faulted = false;
    std::string fault_reason;
    bool cols_proven_by_xrt = false;
    uint64_t unit = 0;
    KernelAbi abi = combined_audio_kernel_abi();
    uint64_t next_program = 1;
    ResidentPackageInfo resident_info{};
    std::array<uint64_t, 9> alias_units{};
    uint64_t matrix_tiles_consumed = 0;
    uint64_t rowops_packets_consumed = 0;

    struct ProgramRec {
        uint32_t id = 0;
        std::string resident_key;
        CombinedProgramSpec spec{};
        bool gemm = false;
        kernel::Layout layout{};
        uint64_t a_bytes = 0;
        uint64_t b_bytes = 0;
        uint64_t c_bytes = 0;
        uint64_t instr_handle = 0;
        uint32_t instr_words = 0;
        std::unordered_set<uint64_t> weights;
    };
    struct OwnedBo {
        uint64_t handle = 0;
        uint64_t size = 0;
        uint32_t arg_index = 0;
        KernelBoFlag flag = KernelBoFlag::Normal;
        bool instr = false;
        uint32_t program_id = 0;
    };
    struct WeightRec {
        uint64_t handle = 0;
        uint64_t size = 0;
        bool biased = false;
        uint32_t k_logical = 0;
        uint32_t k_padded = 0;
        uint32_t n_padded = 0;
        uint32_t programs_bound = 0;
    };

    std::unordered_map<uint32_t, ProgramRec> programs;
    std::unordered_map<std::string, uint32_t> program_keys;
    std::unordered_map<uint64_t, OwnedBo> bos;
    std::unordered_map<uint64_t, WeightRec> weights;

    std::mutex dispatch_mu;
    OperationLimits limits{};
    PacingPolicy pacing_policy{};
    ExecutionClock clock = default_execution_clock();
    DramPacer pacer{pacing_policy};

    std::vector<BoSize> bo_sizes() const {
        std::vector<BoSize> out;
        out.reserve(bos.size());
        for (const auto &[handle, rec] : bos) out.push_back(BoSize{handle, rec.size});
        return out;
    }

    bool check_open(std::string &err) const {
        if (!open) {
            err = "combined HM_AUDIO binder is not open";
            return false;
        }
        if (faulted) {
            err = "combined HM_AUDIO binder is faulted: " + fault_reason;
            return false;
        }
        return true;
    }

    bool verify_bo(uint64_t handle, uint32_t arg_index, KernelBoFlag flag, uint64_t size,
                   std::string &err) const {
        const auto it = bos.find(handle);
        if (it == bos.end()) {
            err = "BO handle is not owned by this combined context";
            return false;
        }
        const auto &b = it->second;
        if (b.arg_index != arg_index || b.flag != flag || b.size != size) {
            err = "BO identity/arg/flag/size mismatch in combined context";
            return false;
        }
        return true;
    }

    bool range_ok(uint64_t size, uint64_t offset, uint64_t bytes) const {
        return offset <= size && bytes <= size - offset;
    }
};

CombinedAudioBinder::CombinedAudioBinder() : impl_(std::make_unique<Impl>()) {}
CombinedAudioBinder::~CombinedAudioBinder() { close(); }

void CombinedAudioBinder::set_host_api(XrtHostApi *api) {
    if (!impl_ || impl_->open) return;
    impl_->injected = api;
    impl_->api = api;
}

bool CombinedAudioBinder::set_execution_clock(const ExecutionClock &clock, std::string &err) {
    if (!impl_ || impl_->open) {
        err = "combined binder clock must be set before open";
        return false;
    }
    if (!validate_execution_clock(clock, err)) return false;
    impl_->clock = (clock.now_ns && clock.sleep_ns) ? clock : default_execution_clock();
    err.clear();
    return true;
}

bool CombinedAudioBinder::set_pacing_policy(const PacingPolicy &policy, std::string &err) {
    if (!impl_ || impl_->open) {
        err = "combined binder pacing policy must be set before open";
        return false;
    }
    if (!validate_operation_limits(impl_->limits, policy, err)) return false;
    impl_->pacing_policy = policy;
    impl_->pacer.set_policy(policy);
    err.clear();
    return true;
}

uint64_t CombinedAudioBinder::pacing_bytes_accounted() const {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->dispatch_mu);
    return impl_->pacer.total_bytes_accounted();
}

hm_audio_status_t CombinedAudioBinder::open_resident_package(const std::string &package_dir,
                                                             std::string &err) {
    if (!impl_) {
        err = "combined binder unavailable";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (impl_->open) {
        err = "combined HM_AUDIO binder is already open; no hot swap";
        return HM_AUDIO_ERR_INVALID;
    }
    err.clear();
    AuthenticatedResident pkg;
    if (!authenticate_resident_package(package_dir, pkg, err)) {
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    std::string abi_err;
    if (!validate_combined_audio_kernel_abi(impl_->abi, abi_err)) {
        err = abi_err;
        return HM_AUDIO_ERR_BACKEND;
    }
    std::string actual_sha;
    if (!sha256_file_hex(pkg.info.xclbin_path, actual_sha, err)) return HM_AUDIO_ERR_IO;
    if (!constant_time_hex_equal(actual_sha, pkg.info.xclbin_sha256)) {
        err = "authenticated resident xclbin file digest mismatch";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->injected) {
        impl_->api = impl_->injected;
    } else {
        impl_->owned_api = make_default_host_api();
        if (!impl_->owned_api) {
            err = XrtAotExecutor::missing_toolchain_diagnostic();
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        impl_->api = impl_->owned_api.get();
    }
    hm_audio_status_t st = impl_->api->initialize_device(0, err);
    if (st != HM_AUDIO_OK) {
        impl_->api = nullptr;
        impl_->owned_api.reset();
        return st;
    }
    impl_->device_initialized = true;
    HostUnitInfo info;
    uint64_t unit = 0;
    st = impl_->api->load_unit(pkg.info.xclbin_path, pkg.rowops_switches_abs,
                               kCombinedAudioKernelName, unit, info, err);
    if (st != HM_AUDIO_OK) {
        impl_->api->shutdown_device();
        impl_->device_initialized = false;
        impl_->api = impl_->injected ? impl_->injected : nullptr;
        impl_->owned_api.reset();
        return st;
    }
    auto fail_open = [&](hm_audio_status_t status, const std::string &message) {
        err = message;
        impl_->api->unload_unit(unit);
        impl_->api->shutdown_device();
        impl_->device_initialized = false;
        impl_->api = impl_->injected ? impl_->injected : nullptr;
        impl_->owned_api.reset();
        return status;
    };
    if (info.kernel_name != kCombinedAudioKernelName) {
        return fail_open(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                         "combined unit kernel name is not HM_AUDIO");
    }
    if (info.arg_count != 6u) {
        return fail_open(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                         "combined HM_AUDIO unit must expose exactly six arguments");
    }
    if (info.arg_metadata_known) {
        const std::vector<bool> expected = {false, true, false, true, true, true};
        if (info.arg_is_buffer != expected) {
            return fail_open(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                             "combined HM_AUDIO argument metadata mismatch");
        }
    }
    const auto bank_idx = [&](uint32_t i) -> int32_t {
        if (i >= info.arg_group_ids.size() || info.arg_group_ids[i] < 0) return -1;
        return info.arg_group_ids[i] & 0xFFFF;
    };
    const bool real_xclbin_groups =
        bank_idx(1) == 1 && bank_idx(3) == 0 && bank_idx(4) == 0 && bank_idx(5) == 0 &&
        info.arg_group_ids[3] == info.arg_group_ids[4] &&
        info.arg_group_ids[4] == info.arg_group_ids[5];
    const bool arg_index_groups =
        set_contains(info.arg_group_ids, 1, 1) &&
        set_contains(info.arg_group_ids, 3, 3) &&
        set_contains(info.arg_group_ids, 4, 4) &&
        set_contains(info.arg_group_ids, 5, 5);
    if (info.arg_group_ids.size() != 6u || (!real_xclbin_groups && !arg_index_groups)) {
        std::string got = "[";
        for (size_t i = 0; i < info.arg_group_ids.size(); ++i) {
            if (i) got += ",";
            got += std::to_string(info.arg_group_ids[i]);
        }
        got += "]";
        return fail_open(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                         "combined HM_AUDIO exact bank group IDs (1/0/0/0 or 1/3/4/5) are unproven; got " +
                             got + " meta_known=" + std::to_string(int(info.arg_metadata_known)));
    }
    if (info.partition_cols != 0 && info.partition_cols != kCombinedAudioPhysicalCols) {
        return fail_open(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                         "combined HM_AUDIO xclbin metadata contradicts authenticated 2-column manifest");
    }
    impl_->cols_proven_by_xrt = (info.partition_cols == kCombinedAudioPhysicalCols);
    impl_->unit = unit;
    impl_->alias_units.fill(unit);
    if (!resident::one_unit(impl_->alias_units)) {
        return fail_open(HM_AUDIO_ERR_NPU_UNAVAILABLE,
                         "combined HM_AUDIO alias slots 0..8 do not share one nonzero unit");
    }
    impl_->open = true;
    impl_->faulted = false;
    impl_->fault_reason.clear();
    impl_->programs.clear();
    impl_->program_keys.clear();
    impl_->bos.clear();
    impl_->weights.clear();
    impl_->next_program = 1;
    impl_->matrix_tiles_consumed = 0;
    impl_->rowops_packets_consumed = 0;
    for (const auto &[key, spec] : pkg.programs) {
        uint32_t id = 0;
        const auto rst = register_program(spec, id, err);
        if (rst != HM_AUDIO_OK) {
            close();
            return rst;
        }
        impl_->programs.at(id).resident_key = key;
        impl_->program_keys.emplace(key, id);
    }
    impl_->resident_info = pkg.info;
    err.clear();
    return HM_AUDIO_OK;
}

void CombinedAudioBinder::close() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->dispatch_mu);
    if (impl_->api && impl_->device_initialized) {
        for (const auto &[handle, rec] : impl_->bos) {
            (void)rec;
            impl_->api->destroy_bo(handle);
        }
        impl_->bos.clear();
        impl_->programs.clear();
        impl_->program_keys.clear();
        impl_->weights.clear();
        if (impl_->unit != 0) impl_->api->unload_unit(impl_->unit);
        impl_->api->shutdown_device();
    }
    impl_->unit = 0;
    impl_->alias_units.fill(0);
    impl_->open = false;
    impl_->device_initialized = false;
    impl_->faulted = false;
    impl_->fault_reason.clear();
    impl_->cols_proven_by_xrt = false;
    impl_->program_keys.clear();
    impl_->resident_info = ResidentPackageInfo{};
    impl_->matrix_tiles_consumed = 0;
    impl_->rowops_packets_consumed = 0;
    impl_->owned_api.reset();
    impl_->api = impl_->injected;
}

bool CombinedAudioBinder::is_open() const { return impl_ && impl_->open; }
bool CombinedAudioBinder::columns_proven_by_xrt() const {
    return impl_ && impl_->cols_proven_by_xrt;
}
uint64_t CombinedAudioBinder::unit_handle() const { return impl_ ? impl_->unit : 0; }
uint32_t CombinedAudioBinder::physical_cols() const { return kCombinedAudioPhysicalCols; }
bool CombinedAudioBinder::faulted() const { return impl_ && impl_->faulted; }
std::string CombinedAudioBinder::fault_reason() const { return impl_ ? impl_->fault_reason : ""; }
std::array<uint64_t, 9> CombinedAudioBinder::alias_units() const {
    return impl_ ? impl_->alias_units : std::array<uint64_t, 9>{};
}
bool CombinedAudioBinder::one_unit_aliases() const {
    return impl_ && resident::one_unit(impl_->alias_units);
}
uint64_t CombinedAudioBinder::matrix_tiles_consumed() const {
    return impl_ ? impl_->matrix_tiles_consumed : 0;
}
uint64_t CombinedAudioBinder::rowops_packets_consumed() const {
    return impl_ ? impl_->rowops_packets_consumed : 0;
}
const ResidentPackageInfo &CombinedAudioBinder::resident_info() const {
    static const ResidentPackageInfo empty{};
    return impl_ ? impl_->resident_info : empty;
}
size_t CombinedAudioBinder::program_count() const { return impl_ ? impl_->programs.size() : 0; }
hm_audio_status_t CombinedAudioBinder::program_id_for_key(const std::string &key,
                                                         uint32_t &out_program_id,
                                                         std::string &err) const {
    out_program_id = 0;
    if (!impl_ || !impl_->open) {
        err = "combined HM_AUDIO binder is not open";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto it = impl_->program_keys.find(key);
    if (it == impl_->program_keys.end()) {
        err = "unknown resident program key: " + key;
        return HM_AUDIO_ERR_INVALID;
    }
    out_program_id = it->second;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t CombinedAudioBinder::register_program(const CombinedProgramSpec &spec,
                                                        uint32_t &out_program_id,
                                                        std::string &err) {
    out_program_id = 0;
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    if (spec.alias_slot >= kCombinedAudioAliasSlotCount) {
        err = "combined program alias slot must be 0..8";
        return HM_AUDIO_ERR_INVALID;
    }
    if (spec.kind == CombinedProgramKind::RowOps) {
        if (spec.alias_slot != kCombinedAudioRowOpsAliasSlot) {
            err = "row-ops combined programs must use alias slot 7 (column 1)";
            return HM_AUDIO_ERR_INVALID;
        }
    } else if (spec.alias_slot == kCombinedAudioRowOpsAliasSlot) {
        err = "GEMM combined programs cannot use row-ops alias slot 7";
        return HM_AUDIO_ERR_INVALID;
    }
    if (spec.switches.empty() || (spec.switches.size() & 3u) != 0 ||
        spec.switches.size() > kCombinedAudioMaxSwitchesBytes) {
        err = "combined program switches must be non-empty 4-byte aligned raw LE <= 1 MiB";
        return HM_AUDIO_ERR_INVALID;
    }
    Impl::ProgramRec rec;
    rec.spec = spec;
    rec.gemm = spec.kind == CombinedProgramKind::GemmBiased ||
               spec.kind == CombinedProgramKind::GemmUnbiased;
    if (rec.gemm) {
        if (spec.n_logical == 0 || spec.n_logical > spec.n_padded ||
            spec.k_logical == 0) {
            err = "combined GEMM logical K/N dimensions invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        if (!combined_gemm_layout(spec.m_padded, spec.k_logical, spec.n_padded, rec.layout, err))
            return HM_AUDIO_ERR_INVALID;
        uint64_t a_elems = 0, b_elems = 0, c_elems = 0;
        if (!mul_overflow(spec.m_padded, rec.layout.k, a_elems) ||
            !mul_overflow(spec.m_padded, spec.n_padded, c_elems) ||
            !mul_overflow(spec.n_padded, rec.layout.k / 64u * 65u, b_elems) ||
            a_elems > std::numeric_limits<uint64_t>::max() / 2u ||
            b_elems > std::numeric_limits<uint64_t>::max() / 2u ||
            c_elems > std::numeric_limits<uint64_t>::max() / 2u) {
            err = "combined GEMM BO size overflow";
            return HM_AUDIO_ERR_INVALID;
        }
        rec.a_bytes = 2ull * a_elems;
        rec.b_bytes = 2ull * b_elems;
        rec.c_bytes = 2ull * c_elems;
    } else {
        if (spec.m_padded != 0 || spec.k_logical != 0 || spec.n_logical != 0 ||
            spec.n_padded != 0) {
            err = "row-ops combined program must not carry GEMM shape fields";
            return HM_AUDIO_ERR_INVALID;
        }
        rec.a_bytes = sizeof(rowops::Input);
        rec.b_bytes = sizeof(rowops::Aux);
        rec.c_bytes = sizeof(rowops::Output);
    }
    const uint32_t id = uint32_t(impl_->next_program++);
    if (id == 0 || impl_->next_program == 0) {
        err = "combined program id exhausted";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t instr = 0;
    hm_audio_status_t st = impl_->api->create_bo_ex(impl_->unit, 1, spec.switches.size(),
                                                    KernelBoFlag::Cacheable, instr, err);
    if (st != HM_AUDIO_OK) {
        impl_->next_program--;
        return st;
    }
    st = impl_->api->write_bo(instr, 0, spec.switches.data(), spec.switches.size(), err);
    if (st == HM_AUDIO_OK) {
        st = impl_->api->sync_bo(instr, DmaDirection::ToDevice, 0, spec.switches.size(), err);
    }
    if (st != HM_AUDIO_OK) {
        impl_->api->destroy_bo(instr);
        impl_->next_program--;
        return st;
    }
    rec.id = id;
    rec.instr_handle = instr;
    rec.instr_words = uint32_t(spec.switches.size() / 4u);
    impl_->bos.emplace(instr, Impl::OwnedBo{instr, spec.switches.size(), 1,
                                            KernelBoFlag::Cacheable, true, id});
    impl_->programs.emplace(id, std::move(rec));
    out_program_id = id;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t CombinedAudioBinder::program_sizes(uint32_t program_id, uint64_t &bo0_bytes,
                                                     uint64_t &bo1_bytes, uint64_t &bo2_bytes,
                                                     std::string &err) const {
    bo0_bytes = bo1_bytes = bo2_bytes = 0;
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    const auto it = impl_->programs.find(program_id);
    if (it == impl_->programs.end()) {
        err = "unknown combined program id";
        return HM_AUDIO_ERR_INVALID;
    }
    bo0_bytes = it->second.a_bytes;
    bo1_bytes = it->second.b_bytes;
    bo2_bytes = it->second.c_bytes;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t CombinedAudioBinder::allocate_bo(uint32_t arg_index, uint64_t size,
                                                   KernelBoFlag flag, uint64_t &out_handle,
                                                   std::string &err) {
    out_handle = 0;
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    if (arg_index < 3u || arg_index > 5u || flag != KernelBoFlag::HostOnly || size == 0 ||
        size > kMaxSingleBoBytes) {
        err = "combined operand BO must use arg3/4/5 host_only with bounded non-zero size";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t handle = 0;
    const auto st = impl_->api->create_bo_ex(impl_->unit, arg_index, size, flag, handle, err);
    if (st != HM_AUDIO_OK) return st;
    impl_->bos.emplace(handle, Impl::OwnedBo{handle, size, arg_index, flag, false, 0});
    out_handle = handle;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t CombinedAudioBinder::write_bo(uint64_t handle, uint64_t offset,
                                                const void *data, size_t size,
                                                std::string &err) {
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end() || !data || size == 0 ||
        !impl_->range_ok(it->second.size, offset, size)) {
        err = "combined BO write invalid handle/range";
        return HM_AUDIO_ERR_INVALID;
    }
    if (impl_->weights.count(handle) != 0) {
        err = "combined GEMM weights are immutable after bind";
        return HM_AUDIO_ERR_INVALID;
    }
    return impl_->api->write_bo(handle, offset, data, size, err);
}

hm_audio_status_t CombinedAudioBinder::read_bo(uint64_t handle, uint64_t offset, void *data,
                                               size_t size, std::string &err) {
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end() || !data || size == 0 ||
        !impl_->range_ok(it->second.size, offset, size)) {
        err = "combined BO read invalid handle/range";
        return HM_AUDIO_ERR_INVALID;
    }
    return impl_->api->read_bo(handle, offset, data, size, err);
}

hm_audio_status_t CombinedAudioBinder::sync_bo(uint64_t handle, DmaDirection dir, uint64_t offset,
                                               uint64_t size, std::string &err) {
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end() || size == 0 || !impl_->range_ok(it->second.size, offset, size)) {
        err = "combined BO sync invalid handle/range";
        return HM_AUDIO_ERR_INVALID;
    }
    return impl_->api->sync_bo(handle, dir, offset, size, err);
}

hm_audio_status_t CombinedAudioBinder::release_bo(uint64_t handle, std::string &err) {
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    const auto it = impl_->bos.find(handle);
    if (it == impl_->bos.end()) {
        err = "combined BO handle is not owned by this context";
        return HM_AUDIO_ERR_INVALID;
    }
    if (it->second.instr) {
        err = "combined per-program instruction BO cannot be released while registered";
        return HM_AUDIO_ERR_INVALID;
    }
    if (impl_->weights.count(handle) != 0) {
        err = "combined bound weight BO cannot be released before close";
        return HM_AUDIO_ERR_INVALID;
    }
    impl_->api->destroy_bo(handle);
    impl_->bos.erase(it);
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t CombinedAudioBinder::bind_gemm_weights(uint32_t program_id, uint64_t bo_b,
                                                         std::string &err) {
    if (!impl_ || !impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    const auto pit = impl_->programs.find(program_id);
    if (pit == impl_->programs.end() || !pit->second.gemm) {
        err = "bind_gemm_weights requires a GEMM combined program";
        return HM_AUDIO_ERR_INVALID;
    }
    auto &prog = pit->second;
    if (!impl_->verify_bo(bo_b, 4, KernelBoFlag::HostOnly, prog.b_bytes, err))
        return HM_AUDIO_ERR_INVALID;
    const bool biased = prog.spec.kind == CombinedProgramKind::GemmBiased;
    const uint32_t kpad = uint32_t(prog.layout.k);
    const auto wit = impl_->weights.find(bo_b);
    if (wit != impl_->weights.end()) {
        const auto &w = wit->second;
        if (w.biased != biased || w.k_logical != prog.spec.k_logical ||
            w.k_padded != kpad || w.n_padded != prog.spec.n_padded) {
            err = "combined weight BO layout signature mismatch";
            return HM_AUDIO_ERR_INVALID;
        }
        if (prog.weights.insert(bo_b).second) wit->second.programs_bound++;
        err.clear();
        return HM_AUDIO_OK;
    }
    const auto st = impl_->api->sync_bo(bo_b, DmaDirection::ToDevice, 0, prog.b_bytes, err);
    if (st != HM_AUDIO_OK) return st;
    impl_->weights.emplace(bo_b, Impl::WeightRec{bo_b, prog.b_bytes, biased,
                                                 prog.spec.k_logical, kpad,
                                                 prog.spec.n_padded, 1u});
    prog.weights.insert(bo_b);
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t CombinedAudioBinder::dispatch(uint32_t program_id, uint64_t bo0, uint64_t bo1,
                                                uint64_t bo2, std::string &err) {
    if (!impl_) {
        err = "combined binder unavailable";
        return HM_AUDIO_ERR_BACKEND;
    }
    std::lock_guard<std::mutex> lk(impl_->dispatch_mu);
    if (!impl_->check_open(err)) return HM_AUDIO_ERR_INVALID;
    const auto pit = impl_->programs.find(program_id);
    if (pit == impl_->programs.end()) {
        err = "unknown combined program id";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &prog = pit->second;
    uint64_t next_work = 0;
    constexpr uint64_t kWorkerLoopLimit = 0x7fffffffull;
    if (prog.gemm) {
        const uint64_t tiles = uint64_t(prog.layout.m / 16u) * uint64_t(prog.layout.n / 64u);
        if (tiles == 0 || impl_->matrix_tiles_consumed > kWorkerLoopLimit - tiles) {
            err = "resident matrix worker output-tile limit reached; drained reload required";
            return HM_AUDIO_ERR_BACKEND;
        }
        next_work = tiles;
    } else {
        if (impl_->rowops_packets_consumed >= kWorkerLoopLimit) {
            err = "resident packet worker loop limit reached; drained reload required";
            return HM_AUDIO_ERR_BACKEND;
        }
        next_work = 1;
    }
    if (bo0 == bo1 || bo0 == bo2 || bo1 == bo2 || bo0 == prog.instr_handle ||
        bo1 == prog.instr_handle || bo2 == prog.instr_handle) {
        err = "combined dispatch BO handles must be distinct (no aliasing)";
        return HM_AUDIO_ERR_INVALID;
    }
    KernelInvocation invocation;
    invocation.scalars = {{0, kCombinedAudioOpcode}, {2, prog.instr_words}};
    invocation.buffers = {{1, prog.instr_handle}, {3, bo0}, {4, bo1}, {5, bo2}};
    OperationBudgetRequest req;
    if (prog.gemm) {
        if (!impl_->verify_bo(bo0, 3, KernelBoFlag::HostOnly, prog.a_bytes, err) ||
            !impl_->verify_bo(bo1, 4, KernelBoFlag::HostOnly, prog.b_bytes, err) ||
            !impl_->verify_bo(bo2, 5, KernelBoFlag::HostOnly, prog.c_bytes, err)) {
            return HM_AUDIO_ERR_INVALID;
        }
        if (prog.weights.count(bo1) == 0) {
            err = "combined GEMM B BO is not bound to this program";
            return HM_AUDIO_ERR_INVALID;
        }
        const auto &w = impl_->weights.at(bo1);
        if (w.biased != (prog.spec.kind == CombinedProgramKind::GemmBiased) ||
            w.k_logical != prog.spec.k_logical ||
            w.k_padded != uint32_t(prog.layout.k) ||
            w.n_padded != prog.spec.n_padded) {
            err = "combined GEMM weight signature does not match program";
            return HM_AUDIO_ERR_INVALID;
        }
        invocation.dma.transfers = {
            DmaTransfer{bo0, DmaDirection::ToDevice, 0, prog.a_bytes},
            DmaTransfer{bo2, DmaDirection::FromDevice, 0, prog.c_bytes},
        };
        req.kind = OperationKind::BiasGemm;
        // Charge resident weight panel reads alongside per-call A/C host DMA.
        req.explicit_bytes = prog.b_bytes;
        req.host_dma_bytes = prog.a_bytes + prog.c_bytes;
    } else {
        if (!impl_->verify_bo(bo0, 3, KernelBoFlag::HostOnly, sizeof(rowops::Input), err) ||
            !impl_->verify_bo(bo1, 4, KernelBoFlag::HostOnly, sizeof(rowops::Aux), err) ||
            !impl_->verify_bo(bo2, 5, KernelBoFlag::HostOnly, sizeof(rowops::Output), err)) {
            return HM_AUDIO_ERR_INVALID;
        }
        invocation.dma.transfers = {
            DmaTransfer{bo0, DmaDirection::ToDevice, 0, sizeof(rowops::Input)},
            DmaTransfer{bo1, DmaDirection::ToDevice, 0, sizeof(rowops::Aux)},
            DmaTransfer{bo2, DmaDirection::FromDevice, 0, sizeof(rowops::Output)},
        };
        req.kind = OperationKind::RowOps;
        req.explicit_bytes = 0;
        req.host_dma_bytes = sizeof(rowops::Input) + sizeof(rowops::Aux) + sizeof(rowops::Output);
    }
    OperationBudget budget;
    const uint64_t now = impl_->clock.now_ns ? impl_->clock.now_ns(impl_->clock.user) : 0;
    if (!plan_operation_budget(req, impl_->limits, impl_->pacing_policy, impl_->pacer, now,
                               budget, err)) {
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto sizes = impl_->bo_sizes();
    const auto st = execute_paced_kernel(*impl_->api, sizes, impl_->unit, impl_->abi,
                                         invocation, budget, impl_->clock, impl_->faulted, err);
    if (st != HM_AUDIO_OK && impl_->faulted) impl_->fault_reason = err;
    if (st == HM_AUDIO_OK) {
        if (prog.gemm) impl_->matrix_tiles_consumed += next_work;
        else impl_->rowops_packets_consumed += next_work;
        err.clear();
    }
    return st;
}

} // namespace hm::audio::xdna2
