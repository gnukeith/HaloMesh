#include "dpm.hpp"
#include "graph_package.hpp"
#include "graph_bias.hpp"
#include <cstring>
#include "halomesh_json.hpp"
#include "sha256.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <set>

namespace hm::audio::xdna2 {
namespace {

using json::Value;

void require(bool valid, const char *msg) {
    if (!valid) throw std::runtime_error(msg);
}

void check_keys(const Value &obj, size_t count) {
    const auto &keys = obj.object_keys;
    require(obj.kind == Value::Kind::Object && keys.size() == count &&
            std::set<std::string_view>(keys.begin(), keys.end()).size() == count,
            "unexpected or duplicate DPM0 keys");
}

void check_binding(const Value &abi) {
    check_keys(abi, 10);
    require(abi.at("kernel_name").string() == "MLIR_AIE" &&
            abi.at("instance").string() == "MLIRAIE" &&
            abi.at("dpu_kernel_id").integer() == 0x901 &&
            abi.at("opcode").integer() == 3 &&
            abi.at("tile_m").integer() == 4 && abi.at("tile_n").integer() == 64 &&
            abi.at("k_chunk").integer() == 64 &&
            abi.at("rounding").string() == "rnd_conv_even" &&
            abi.at("layout_version").integer() == 1, "incorrect BF16 binding ABI");
    const auto &indices = abi.at("arg_indices");
    check_keys(indices, 6);
    int i = 0;
    for (auto arg : {"opcode", "instr", "ninstr", "a", "b", "c"})
        require(indices.at(arg).integer() == i++, "incorrect GEMM argument index");
}

AotArtifact artifact(const Value &obj) {
    AotArtifact a{std::string(obj.at("path").string()), std::string(obj.at("sha256").string())};
    const auto &path = a.rel_path;
    require(!path.empty() && path.front() != '/' && path.find('\0') == std::string::npos &&
            path.find('\\') == std::string::npos && path.find("//") == std::string::npos &&
            a.sha256.size() == 64 && a.sha256.find_first_not_of("0123456789abcdef") == std::string::npos,
            "invalid artifact path or SHA-256");
    for (const auto &part : std::filesystem::path(path))
        require(!part.empty() && part != "." && part != "..", "invalid path component");
    return a;
}

std::string checked_path(const std::string &dir, const AotArtifact &a) {
    auto path = std::filesystem::canonical(dir);
    for (const auto &part : std::filesystem::path(a.rel_path)) {
        path /= part;
        require(!std::filesystem::is_symlink(path), "artifact symlink rejected");
    }
    require(std::filesystem::is_regular_file(path), "expected regular artifact file");
    return path.string();
}

AotArtifact xclbin(const std::string &dir, const Value &obj) {
    check_keys(obj, 2);
    auto a = artifact(obj);
    std::string actual, err;
    require(sha256_file_hex(checked_path(dir, a), actual, err) &&
            constant_time_hex_equal(actual, a.sha256), "DPM0 xclbin digest mismatch");
    return a;
}

std::vector<uint8_t> read_bytes(const std::string &path, size_t limit) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto size = f.tellg();
    require(size > 0 && uint64_t(size) <= limit, "missing or oversized program file");
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    f.seekg(0);
    require(bool(f.read(reinterpret_cast<char *>(bytes.data()), size)), "short program read");
    return bytes;
}

AotArtifact shapes(const std::string &dir, const Value &entry, uint32_t enc_m,
                   std::vector<DpmShape> &programs) {
    const auto &obj = entry.at("shapes");
    check_keys(obj, enc_m ? 8 : 10);
    check_keys(entry.at("switches"), 2);
    const auto def = artifact(entry.at("switches"));
    auto append = [&](uint32_t m, uint32_t k, uint32_t n) {
        std::string key;
        if (!enc_m) key = "m" + std::to_string(m) + "_";
        key += "k" + std::to_string(k) + "_n" + std::to_string(n);
        const auto &spec = obj.at(key);
        check_keys(spec, 5);
        require(spec.at("m_padded").integer() == m && spec.at("k").integer() == k &&
                spec.at("n").integer() == n, "DPM0 shape mismatch");
        auto a = artifact(spec);
        if (key == "k768_n768" || key == "m8_k1024_n1024")
            require(def.rel_path == a.rel_path && def.sha256 == a.sha256,
                    "DPM0 default switches mismatch");
        auto bytes = read_bytes(checked_path(dir, a), 1024 * 1024);
        require(bytes.size() % 4 == 0 &&
                constant_time_hex_equal(sha256_hex(bytes.data(), bytes.size()), a.sha256),
                "invalid DPM0 switch length or digest");
        programs.push_back({key, m, k, n, std::move(a), std::move(bytes)});
    };
    if (enc_m) {
        for (auto [k, n] : {std::pair{768, 768}, {768, 1536}, {768, 2304}, {2304, 768},
                             {768, 1024}, {1024, 1024}, {4096, 768}, {768, 15104}})
            append(enc_m, k, n);
    } else {
        for (unsigned m : {8, 16})
            for (auto [k, n] : {std::pair{1024, 512}, {1024, 1024}, {1024, 3072},
                                 {3072, 1024}, {1024, 16384}})
                append(m, k, n);
    }
    return def;
}

} // namespace

bool load_dpm_programs(const std::string &dir, uint32_t cols, DpmPrograms &out, std::string &err) {
    out = {};
    DpmPrograms selected;
    try {
        require(cols == 1 || cols == 2, "expected DPM0 1 or 2 columns");
        selected.cols = cols;
        auto &manifest = selected.manifest;
        if (!load_and_verify_aot_manifest(dir, manifest, err)) return false;
        auto raw = read_bytes(dir + "/manifest.json", 1024 * 1024);
        const auto root = json::parse({reinterpret_cast<const char *>(raw.data()), raw.size()});
        check_keys(root, root.object_keys.size());
        check_binding(root.at("binding_abi"));
        const auto &dpm = root.at("dpm0");
        check_keys(dpm, 4);
        // The driver may not report partition width. Never accept an alias of
        // the legacy wide binaries or another partition under a different path.
        std::set<std::string> partitions{manifest.dec_one_xclbin.sha256};
        for (const auto &b : manifest.buckets) partitions.insert(b.xclbin.sha256);
        for (unsigned count : {1, 2}) {
            const auto suffix = std::to_string(count) + "col";
            const auto &enc = dpm.at("enc_" + suffix);
            const auto &dec = dpm.at("dec_one_" + suffix);
            check_keys(enc, 3);
            check_keys(dec, 4);
            require(enc.at("cols").integer() == count && dec.at("cols").integer() == count,
                    "DPM0 partition mismatch");
            const auto &buckets = enc.at("buckets");
            require(buckets.kind == Value::Kind::Array && buckets.array.size() == kNumBuckets,
                    "missing DPM0 buckets");
            const auto xcl = xclbin(dir, enc.at("xclbin"));
            auto dx = xclbin(dir, dec.at("xclbin"));
            require(partitions.insert(xcl.sha256).second && partitions.insert(dx.sha256).second,
                    "DPM0 xclbin aliases another partition");
            for (const auto &b : bucket_table()) {
                const auto &entry = buckets.array[b.index];
                check_keys(entry, 4);
                const uint32_t m = (b.enc_frames + 15u) / 16u * 16u;
                require(entry.at("duration_s").integer() == b.duration_s &&
                        entry.at("m_padded").integer() == m, "DPM0 bucket mismatch");
                std::vector<DpmShape> unused;
                auto sw = shapes(dir, entry, m, count == cols ? selected.encoder[b.index] : unused);
                if (count == cols) manifest.buckets[b.index] = {b.duration_s, xcl, sw};
            }
            std::vector<DpmShape> unused;
            auto ds = shapes(dir, dec, 0, count == cols ? selected.decoder : unused);
            if (count == cols) {
                manifest.dec_one_xclbin = dx;
                manifest.dec_one_switches = ds;
            }
        }
    } catch (const std::exception &ex) {
        err = std::string("DPM0 manifest rejected: ") + ex.what();
        return false;
    }
    out = std::move(selected);
    return true;
}

bool load_row_package(const std::string &dir, RowManifest source, RowPackage &out, std::string &err) {
    out = {};
    RowPackage pkg;
    try {
        const bool fragment = source == RowManifest::Fragment;
        require(!dir.empty() && (fragment || source == RowManifest::Combined), "invalid manifest source");
        auto raw = read_bytes(checked_path(dir, {fragment ? "rowops.json" : "manifest.json", {}}),
                              1024 * 1024);
        const auto root = json::parse({reinterpret_cast<const char *>(raw.data()), raw.size()});
        check_keys(root, fragment ? 1 : root.object_keys.size());
        if (!fragment) check_binding(root.at("binding_abi"));
        const auto &r = root.at("rowops");
        check_keys(r, 16);
        constexpr auto &abi = rowops::kAbi;
        require(r.at("kernel_name").string() == abi.name && r.at("instance").string() == abi.instance &&
                r.at("type").string() == abi.type && r.at("dpu_kernel_id").integer() == abi.dpu_id &&
                r.at("opcode").integer() == int64_t(abi.opcode) && r.at("slot").integer() == abi.slot &&
                r.at("layout_version").integer() == abi.version && r.at("cols").integer() == 1,
                "row kernel ABI mismatch");
        const auto &ops = r.at("ops");
        constexpr unsigned first = unsigned(rowops::Op::RmsNorm), last = unsigned(rowops::Op::Scale128);
        require(ops.kind == Value::Kind::Array && ops.array.size() == last - first + 1,
                "missing row operations");
        for (unsigned i = first; i <= last; ++i)
            require(ops.array[i - first].integer() == i, "unexpected row operation");
        auto load = [&](const char *key, size_t limit) {
            const auto &entry = r.at(key);
            check_keys(entry, 2);
            const auto a = artifact(entry);
            auto data = read_bytes(checked_path(dir, a), limit);
            require(constant_time_hex_equal(sha256_hex(data.data(), data.size()), a.sha256),
                    "row artifact digest mismatch");
            return data;
        };
        // ABI v1 with Scale96 and Scale128. Earlier headers also identify as v1.
        require(artifact(r.at("abi")).sha256 ==
                "c0cdaa0397681e35880c47ee7f2ffe1220b8bb076d71d2629ca93e07a5943a67",
                "wrong row command header revision");
        load("abi", 1024 * 1024);
        pkg.binary = xclbin(dir, r.at("xclbin"));
        pkg.binary_path = checked_path(dir, pkg.binary);
        require(std::filesystem::file_size(pkg.binary_path) > 0, "empty row binary");
        pkg.switches_path = checked_path(dir, artifact(r.at("switches")));
        pkg.switches = load("switches", abi.args[1].max_bytes);
        require(pkg.switches.size() % sizeof(uint32_t) == 0, "unaligned row switches");
        auto table = [&](const char *key, size_t words, std::vector<uint16_t> &dst) {
            auto data = load(key, 2 * words);
            require(data.size() == 2 * words, "wrong row table length");
            dst.resize(words);
            std::memcpy(dst.data(), data.data(), data.size());
        };
        table("silu", 4096, pkg.silu);
        table("sigmoid", 8192, pkg.sigmoid);
        table("rope96", 438 * 192, pkg.rope96);
        table("rope128", rowops::kDecoderPositions * 256, pkg.rope128);
    } catch (const std::exception &e) {
        err = std::string("row program rejected: ") + e.what();
        return false;
    }
    out = std::move(pkg);
    return true;
}

bool load_bias_package(const std::string &dir, unsigned cols, BiasPackage &out, std::string &err) {
    out = {};
    BiasPackage pkg;
    try {
        require(!dir.empty() && (cols == 1 || cols == 2), "invalid bias partition");
        auto raw = read_bytes(checked_path(dir, {"manifest.json", {}}), 1024 * 1024);
        const auto root = json::parse({reinterpret_cast<const char *>(raw.data()), raw.size()});
        check_keys(root, root.object_keys.size());
        check_binding(root.at("binding_abi"));
        const auto &r = root.at("bias_gemm");
        check_keys(r, 10);
        require(r.at("kernel_name").string() == bias::name &&
                r.at("instance").string() == bias::instance && r.at("type").string() == "dpu" &&
                r.at("dpu_kernel_id").integer() == bias::dpu_kernel_id &&
                r.at("opcode").integer() == int64_t(bias::opcode) &&
                r.at("slot").integer() == bias::slot &&
                r.at("layout_version").integer() == bias::layout_version, "bias kernel ABI mismatch");
        const auto header = xclbin(dir, r.at("abi"));
        require(header.rel_path == "bias_gemm/bias_abi.hpp" &&
                header.sha256 == "f5877dd679557854bbd0d2a43a82d4a8f86828b724535b4f4f00f532ffe3d4b8",
                "bias ABI revision mismatch");
        std::set<std::string> binaries, paths;
        for (unsigned count : {1, 2}) {
            const auto &block = r.at("enc_" + std::to_string(count) + "col");
            check_keys(block, 3);
            require(block.at("cols").integer() == count, "bias column count mismatch");
            const auto binary = xclbin(dir, block.at("xclbin"));
            require(binaries.insert(binary.sha256).second, "bias partitions alias");
            if (count == cols) {
                pkg.cols = count;
                pkg.binary = binary;
                pkg.binary_path = checked_path(dir, binary);
            }
            const auto &specs = block.at("shapes");
            check_keys(specs, std::size(kBiasRows) * std::size(kBiasShapes));
            for (auto m : kBiasRows) for (auto [k,n] : kBiasShapes) {
                const auto key = "m" + std::to_string(m) + "_k" + std::to_string(k) +
                                 "_n" + std::to_string(n);
                const auto &s = specs.at(key);
                check_keys(s, 5);
                require(s.at("m_padded").integer() == m && s.at("k").integer() == k &&
                        s.at("n").integer() == n && bias::Layout{count,m,k,n}.valid(),
                        "incorrect bias shape");
                auto a = artifact(s);
                require(paths.insert(a.rel_path).second, "reused bias switches path");
                auto path = checked_path(dir, a);
                auto bytes = read_bytes(path, 1024 * 1024);
                require(bytes.size() % 4 == 0 &&
                        constant_time_hex_equal(sha256_hex(bytes.data(), bytes.size()), a.sha256),
                        "invalid bias switches");
                if (count == cols) {
                    if (pkg.shapes.empty()) pkg.switches_path = path;
                    pkg.shapes.push_back({key, m, k, n, std::move(a), std::move(bytes)});
                }
            }
        }
    } catch (const std::exception &e) {
        err = std::string("bias program rejected: ") + e.what();
        return false;
    }
    out = std::move(pkg);
    return true;
}

} // namespace hm::audio::xdna2
