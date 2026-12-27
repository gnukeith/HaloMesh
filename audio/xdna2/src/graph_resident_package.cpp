#include "graph_resident.hpp"
#include "halomesh_json.hpp"
#include "sha256.hpp"
#include <fstream>
#include <set>

namespace hm::audio::xdna2::graph {

resident::Matrix matrix_spec(ShapeKey key) {
    const auto [slot, m, k, n] = key;
    using enum resident::Family;
    return {slot == 8 ? Bias : slot == 6 ? Decoder : Encoder, m, k, n};
}

std::string program_name(ShapeKey key) {
    const auto [slot, m, k, n] = key;
    return std::string(slot == 8 ? "bias_m" : slot == 6 ? "dec_m" : "enc_m") +
           std::to_string(m) + "_k" + std::to_string(k) + "_n" + std::to_string(n);
}

std::vector<ShapeKey> resident_shapes() {
    std::vector<ShapeKey> keys;
    // Enumerate legal shapes from the compiled ABI, independently of the package.
    for (uint32_t slot = 0; slot <= 8; ++slot) {
        if (slot == 7) continue;
        for (auto m : resident_m)
            for (uint32_t k : {9, 256, 768, 1024, 2304, 3072, 4096})
                for (uint32_t n : {256, 512, 768, 1024, 1536, 2304, 3072, 15104, 16384}) {
                    ShapeKey key{slot, m, k, n};
                    if (matrix_spec(key).accepts(slot, 1)) keys.push_back(key);
                }
    }
    return keys;
}

namespace {
void check(bool condition, const char *reason) {
    if (!condition) throw std::runtime_error(reason);
}

// Verify the actual bytes retained by the graph, including a second read of
// the pinned manifest after the binder has authenticated and opened the unit.
template<class T>
std::vector<T> read_exact(const std::string &path, size_t count, std::string_view digest) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto n = f.tellg();
    check(n > 0 && n <= 2 * 1024 * 1024 && (!count || size_t(n) == count * sizeof(T)),
          "resident file size mismatch");
    std::vector<T> data(size_t(n) / sizeof(T));
    f.seekg(0);
    check(size_t(n) == data.size() * sizeof(T) && bool(f.read(reinterpret_cast<char *>(data.data()), n)) &&
          sha256_hex(reinterpret_cast<const uint8_t *>(data.data()), n) == digest,
          "resident file read or digest mismatch");
    return data;
}
} // namespace

bool ResidentPrograms::resolve(const CombinedAudioBinder &binder, std::string &err) {
    *this = {};
    const auto &info = binder.resident_info();
    if (!binder.is_open() || binder.faulted() || !binder.columns_proven_by_xrt() ||
        !resident::one_unit(binder.alias_units()) || binder.unit_handle() != binder.alias_units()[0] ||
        info.units != resident::units || info.cols != resident::physical_columns ||
        info.kernel_id != resident::dpu_kernel_id || info.shape_count != 101 ||
        binder.program_count() != 102 || info.manifest_sha256 != kResidentFinalManifestSha256 ||
        info.sums_sha256 != kResidentFinalSumsSha256) {
        err = "resident graph requires one proven two-column HM_AUDIO unit";
        return false;
    }
    try {
        const auto raw = read_exact<char>(info.package_dir + "/resident.json", 0, kResidentFinalManifestSha256);
        const auto root = json::parse({raw.data(), raw.size()});
        const auto &manifest = root.at("resident"), &row = manifest.at("rowops");
        const auto &tbl = row.at("tables");
        auto table = [&](const char *key, const std::string &path, size_t words) {
            return read_exact<uint16_t>(path, words, tbl.at(key).at("sha256").string());
        };
        tables.rope96 = table("rope96.bf16", info.rope96_path, 438 * 192);
        tables.rope128 = table("rope128.bf16", info.rope128_path, rowops::kDecoderPositions * 256);
        tables.silu = table("silu.bf16", info.silu_path, 4096);
        tables.sigmoid = table("sigmoid.f32", info.sigmoid_path, 8192);
        std::set<uint32_t> unique;
        auto resolve_id = [&](const std::string &name, const json::Value &sw, uint64_t a, uint64_t b,
                              uint64_t c) {
            uint32_t id = 0;
            uint64_t actual_a, actual_b, actual_c;
            check(binder.program_id_for_key(name, id, err) == HM_AUDIO_OK && id && unique.insert(id).second &&
                  binder.program_sizes(id, actual_a, actual_b, actual_c, err) == HM_AUDIO_OK &&
                  actual_a == a && actual_b == b && actual_c == c, "resident program identity or BO size mismatch");
            const auto path = info.package_dir + "/resident/" + name + ".switches";
            const auto bytes = read_exact<char>(path, 0, sw.at("sha256").string()).size();
            check(bytes % 4 == 0 && bytes <= kCombinedAudioMaxSwitchesBytes, "bad instruction size");
            instruction_bytes += bytes;
            instruction_pages += pinned_size(bytes);
            return id;
        };
        packet = resolve_id(kResidentRowOpsKey, row.at("switches"), sizeof(rowops::Input),
                            sizeof(rowops::Aux), sizeof(rowops::Output));
        for (const auto &key : resident_shapes()) {
            const auto name = program_name(key);
            const auto &sw = manifest.at("shapes").at(name);
            const auto m = matrix_spec(key);
            check(sw.at("slot").integer() == key[0], "wrong physical program alias");
            ids.emplace(key, resolve_id(name, sw, m.a_bytes(), m.b_bytes(), m.c_bytes()));
        }
        check(ids.size() == 101 && unique.size() == 102, "resident graph program coverage incomplete");
        return true;
    } catch (const std::exception &e) {
        *this = {};
        err = e.what();
        return false;
    }
}

} // namespace hm::audio::xdna2::graph
