#include "combined_audio_runtime.hpp"

#include "sha256.hpp"
#include "../kernels/resident/resident_abi.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                                        \
    do {                                                                                   \
        if (!(expr)) {                                                                     \
            std::fprintf(stderr, "%s:%d: CHECK FAILED: %s\n", __FILE__, __LINE__, #expr);  \
            std::abort();                                                                  \
        }                                                                                  \
    } while (0)

namespace {

using namespace hm::audio::xdna2;

const char *package_dir() {
    const char *p = std::getenv("HALOMESH_RESIDENT_FINAL_DIR");
    return (p && *p) ? p : nullptr;
}

struct FakeCombinedHost final : XrtHostApi {
    struct BoRec {
        uint64_t unit = 0;
        uint32_t arg_index = 0;
        uint64_t size = 0;
        KernelBoFlag flag = KernelBoFlag::Normal;
        std::vector<uint8_t> mem;
    };
    HostUnitInfo load_info;
    bool fail_load = false;
    bool fail_sync = false;
    bool fail_launch = false;
    int fail_create_call = 0;
    HostWaitResult wait_result = HostWaitResult::Completed;
    uint64_t next_id = 1;
    uint64_t next_run = 1000;
    uint64_t unit_id = 1;
    std::unordered_map<uint64_t, BoRec> bos;
    std::vector<std::string> order;
    std::vector<KernelInvocation> invocations;
    std::vector<KernelAbi> abis;
    uint64_t last_unit = 0;
    int init_calls = 0, shutdown_calls = 0, load_calls = 0, unload_calls = 0;
    int create_calls = 0, destroy_calls = 0, write_calls = 0, sync_calls = 0, read_calls = 0;
    int launch_calls = 0, wait_calls = 0, abort_calls = 0, drain_calls = 0, release_calls = 0;
    int active_launches = 0;
    int max_active_launches = 0;

    FakeCombinedHost() {
        load_info.kernel_name = kCombinedAudioKernelName;
        load_info.arg_count = 6;
        load_info.arg_metadata_known = true;
        load_info.arg_is_buffer = {false, true, false, true, true, true};
        load_info.arg_group_ids = {-1, 1, -1, 3, 4, 5};
        load_info.partition_cols = 0;
    }

    hm_audio_status_t initialize_device(uint32_t, std::string &) override {
        ++init_calls;
        order.push_back("init");
        return HM_AUDIO_OK;
    }
    void shutdown_device() override {
        ++shutdown_calls;
        order.push_back("shutdown");
    }
    hm_audio_status_t load_unit(const std::string &, const std::string &, const std::string &,
                                uint64_t &out_unit, HostUnitInfo &out_info,
                                std::string &err) override {
        ++load_calls;
        order.push_back("load");
        if (fail_load) {
            err = "injected load failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        out_unit = unit_id;
        out_info = load_info;
        return HM_AUDIO_OK;
    }
    void unload_unit(uint64_t) override {
        ++unload_calls;
        order.push_back("unload");
    }
    hm_audio_status_t create_bo(uint64_t unit, uint32_t arg, uint64_t size, bool cacheable,
                                uint64_t &out, std::string &err) override {
        return create_bo_ex(unit, arg, size, cacheable ? KernelBoFlag::Cacheable
                                                        : KernelBoFlag::Normal, out, err);
    }
    hm_audio_status_t create_bo_ex(uint64_t unit, uint32_t arg, uint64_t size, KernelBoFlag flag,
                                   uint64_t &out, std::string &err) override {
        ++create_calls;
        order.push_back("create");
        if (fail_create_call != 0 && create_calls == fail_create_call) {
            err = "injected create_bo failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        if (unit != unit_id || size == 0) {
            err = "invalid BO create";
            return HM_AUDIO_ERR_INVALID;
        }
        out = next_id++;
        bos.emplace(out, BoRec{unit, arg, size, flag, std::vector<uint8_t>(size_t(size), 0)});
        return HM_AUDIO_OK;
    }
    void destroy_bo(uint64_t bo) override {
        ++destroy_calls;
        order.push_back("destroy");
        bos.erase(bo);
    }
    hm_audio_status_t write_bo(uint64_t bo, uint64_t offset, const void *data, size_t size,
                               std::string &err) override {
        const auto it = bos.find(bo);
        if (it == bos.end() || !data || size == 0 || offset > it->second.size ||
            size > it->second.size - offset) {
            err = "fake write range";
            return HM_AUDIO_ERR_INVALID;
        }
        ++write_calls;
        std::memcpy(it->second.mem.data() + offset, data, size);
        return HM_AUDIO_OK;
    }
    hm_audio_status_t read_bo(uint64_t bo, uint64_t offset, void *data, size_t size,
                              std::string &err) override {
        const auto it = bos.find(bo);
        if (it == bos.end() || !data || size == 0 || offset > it->second.size ||
            size > it->second.size - offset) {
            err = "fake read range";
            return HM_AUDIO_ERR_INVALID;
        }
        ++read_calls;
        std::memcpy(data, it->second.mem.data() + offset, size);
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t bo, DmaDirection, uint64_t offset, uint64_t size,
                              std::string &err) override {
        const auto it = bos.find(bo);
        if (it == bos.end() || offset > it->second.size || size > it->second.size - offset) {
            err = "fake sync range";
            return HM_AUDIO_ERR_INVALID;
        }
        if (fail_sync) {
            err = "injected sync failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        ++sync_calls;
        return HM_AUDIO_OK;
    }
    hm_audio_status_t launch(uint64_t unit, const KernelAbi &abi, const KernelInvocation &inv,
                             uint64_t &out_run, std::string &err) override {
        ++launch_calls;
        order.push_back("launch");
        if (fail_launch) {
            err = "injected launch failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        std::vector<BoSize> sizes;
        sizes.reserve(bos.size());
        for (const auto &[h, b] : bos) sizes.push_back(BoSize{h, b.size});
        if (!validate_kernel_invocation(abi, inv, sizes, err)) return HM_AUDIO_ERR_INVALID;
        ++active_launches;
        max_active_launches = std::max(max_active_launches, active_launches);
        if (active_launches != 1) {
            err = "combined dispatch queue overlap";
            --active_launches;
            return HM_AUDIO_ERR_BACKEND;
        }
        last_unit = unit;
        abis.push_back(abi);
        invocations.push_back(inv);
        out_run = next_run++;
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t, uint32_t, std::string &) override {
        ++wait_calls;
        --active_launches;
        return wait_result;
    }
    hm_audio_status_t abort_run(uint64_t, std::string &) override {
        ++abort_calls;
        return HM_AUDIO_OK;
    }
    HostWaitResult drain_run(uint64_t, uint32_t, std::string &) override {
        ++drain_calls;
        return HostWaitResult::Completed;
    }
    void release_run(uint64_t) override { ++release_calls; }
};

void write_packed_bo(CombinedAudioBinder &b, uint64_t handle,
                     const std::vector<uint16_t> &bits) {
    std::vector<uint8_t> bytes(bits.size() * 2u);
    for (size_t i = 0; i < bits.size(); ++i) {
        bytes[i * 2u] = uint8_t(bits[i] & 0xffu);
        bytes[i * 2u + 1u] = uint8_t(bits[i] >> 8u);
    }
    std::string err;
    CHECK(b.write_bo(handle, 0, bytes.data(), bytes.size(), err) == HM_AUDIO_OK);
}

size_t file_size_of(const std::string &path) {
    return size_t(std::filesystem::file_size(path));
}

void test_abi_and_packing() {
    std::string err;
    const KernelAbi abi = combined_audio_kernel_abi();
    CHECK(validate_combined_audio_kernel_abi(abi, err));
    CHECK(abi.kernel_name == "HM_AUDIO" && abi.args.size() == 6u);
    KernelAbi bad = abi;
    bad.kernel_name = "MLIR_AIE";
    CHECK(!validate_combined_audio_kernel_abi(bad, err));
    bad = abi;
    bad.args[3].memory_group = 4;
    CHECK(!validate_combined_audio_kernel_abi(bad, err));

    kernel::Layout lb{};
    CHECK(combined_gemm_layout(16, 1024, 512, lb, err));
    CHECK(!lb.dec_one && lb.cols == 1 && lb.m == 16 && lb.k == 1024 && lb.n == 512);
    CHECK(!combined_gemm_layout(17, 1024, 512, lb, err));
    CHECK(!combined_gemm_layout(16, 1024, 500, lb, err));

    kernel::Layout lay_b{};
    CHECK(combined_gemm_layout(16, 9, 256, lay_b, err));
    std::vector<uint16_t> wb(256u * 9u), bias(256u);
    for (size_t i = 0; i < wb.size(); ++i) wb[i] = uint16_t(0x100u + i);
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = uint16_t(0x800u + i);
    const auto wb_snapshot = wb;
    const auto bias_snapshot = bias;
    std::vector<uint16_t> packed_b;
    CHECK(combined_pack_weight_biased(lay_b, wb.data(), bias.data(), 256, 9, packed_b, err));
    CHECK(packed_b.size() == 256u * 65u);
    for (uint32_t n = 0; n < 256; ++n) {
        for (uint32_t k = 0; k < 9; ++k) {
            const size_t t = lay_b.b(k, n);
            CHECK(packed_b[(t / 4096u) * 4160u + (t % 4096u)] == wb[n * 9u + k]);
        }
        const size_t tl = lay_b.b(8, n);
        CHECK(packed_b[(tl / 4096u) * 4160u + 4096u + (n % 64u)] == bias[n]);
    }
    CHECK(wb == wb_snapshot && bias == bias_snapshot);
    size_t nonzero_extra = 0;
    for (size_t chunk = 0; chunk < packed_b.size() / 4160u; ++chunk)
        for (size_t j = 4096; j < 4160u; ++j) nonzero_extra += packed_b[chunk * 4160u + j] != 0;
    size_t nonzero_bias = 0;
    for (uint16_t v : bias) if (v != 0u) ++nonzero_bias;
    CHECK(nonzero_extra == nonzero_bias);

    kernel::Layout lay_u{};
    CHECK(combined_gemm_layout(16, 256, 256, lay_u, err));
    std::vector<uint16_t> wu(256u * 256u);
    for (size_t i = 0; i < wu.size(); ++i) wu[i] = uint16_t(0x200u + i);
    std::vector<uint16_t> packed_u;
    CHECK(combined_pack_weight_unbiased(lay_u, wu.data(), 256, 256, packed_u, err));
    CHECK(packed_u.size() == 256u * 4u * 65u);
    for (uint32_t n = 0; n < 256; ++n) {
        for (uint32_t k = 0; k < 256; ++k) {
            const size_t t = lay_u.b(k, n);
            CHECK(packed_u[(t / 4096u) * 4160u + (t % 4096u)] == wu[n * 256u + k]);
        }
    }
    // Unbiased B has no bias content in the 64-element suffixes.
    for (size_t chunk = 0; chunk < packed_u.size() / 4160u; ++chunk)
        for (size_t j = 4096; j < 4160u; ++j) CHECK(packed_u[chunk * 4160u + j] == 0u);

    std::vector<uint16_t> src_a(5u * 9u);
    for (size_t i = 0; i < src_a.size(); ++i) src_a[i] = uint16_t(0x300u + i);
    std::vector<uint16_t> packed_a;
    CHECK(combined_pack_activation(lay_b, src_a.data(), 5, 9, packed_a, err));
    CHECK(packed_a.size() == 16u * 64u);
    for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t k = 0; k < 64; ++k) {
            const uint16_t want = (r < 5 && k < 9) ? src_a[r * 9u + k] : 0u;
            CHECK(packed_a[lay_b.a(r, k)] == want);
        }
    std::vector<uint16_t> cpacked(16u * 256u, 0);
    for (uint32_t r = 0; r < 16; ++r)
        for (uint32_t c = 0; c < 256; ++c) cpacked[lay_b.c(r, c)] = uint16_t(0x900u + r * 256u + c);
    std::vector<uint16_t> out;
    CHECK(combined_unpack_output(lay_b, cpacked.data(), 5, 255, out, err));
    CHECK(out.size() == 5u * 255u);
    for (uint32_t r = 0; r < 5; ++r)
        for (uint32_t c = 0; c < 255; ++c)
            CHECK(out[r * 255u + c] == uint16_t(0x900u + r * 256u + c));
}

void test_manifest_authentication_and_open_failures(const std::string &pkg) {
    std::string err;
    // Wrong/tampered manifests must fail before any device call.
    {
        char tmp_name[] = "/tmp/hm_res_bad_XXXXXX";
        CHECK(mkdtemp(tmp_name) != nullptr);
        const std::string dir = tmp_name;
        {
            std::ofstream f(dir + "/SHA256SUMS");
            f << "deadbeef resident.json\n";
        }
        {
            std::ofstream f(dir + "/resident.json");
            f << "{}";
        }
        FakeCombinedHost fake;
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(dir, err) != HM_AUDIO_OK);
        CHECK(fake.init_calls == 0 && fake.load_calls == 0);
        std::filesystem::remove_all(dir);
    }
    // Tamper one real switch file inside a copy; authenticated SHA256SUMS must reject.
    {
        char tmp_name[] = "/tmp/hm_res_copy_XXXXXX";
        CHECK(mkdtemp(tmp_name) != nullptr);
        const std::string root = tmp_name;
        const std::string dir = root + "/pkg";
        std::filesystem::copy(pkg, dir, std::filesystem::copy_options::recursive);
        {
            std::ofstream f(dir + "/resident/enc_m16_k768_n768.switches",
                            std::ios::binary | std::ios::app);
            const char x = 0x7f;
            f.write(&x, 1);
        }
        FakeCombinedHost fake;
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(dir, err) != HM_AUDIO_OK);
        CHECK(fake.init_calls == 0 && fake.load_calls == 0);
        std::filesystem::remove_all(root);
    }
    // Open success against real authenticated package, all 102 programs/switches.
    {
        FakeCombinedHost fake;
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(pkg, err) == HM_AUDIO_OK);
        CHECK(binder.is_open());
        CHECK(binder.resident_info().manifest_sha256 == kResidentFinalManifestSha256);
        CHECK(binder.resident_info().sums_sha256 == kResidentFinalSumsSha256);
        CHECK(binder.resident_info().xclbin_sha256 ==
              "dc02cd5abee143c200ff31aebd6d8e672ef851cbad295fef4e8a1a19dac0a4f1");
        CHECK(binder.resident_info().pdi_sha256 ==
              "a27ae56e45ca52a2d54eac4661519f87132b851da6b58c662878a2c2e5931b70");
        CHECK(binder.resident_info().cols == 2 && binder.resident_info().units == 1 &&
              binder.resident_info().kernel_id == 0x904 &&
              binder.resident_info().shape_count == 101);
        CHECK(binder.resident_info().partition.verified);
        CHECK(binder.resident_info().partition.column_width == 2);
        CHECK(binder.resident_info().partition.partition_count == 1);
        CHECK(binder.resident_info().partition.pdi_count == 1);
        CHECK(binder.resident_info().partition.cdo_group_count == 1);
        CHECK(binder.resident_info().partition.dpu_kernel_id == 0x904);
        CHECK(binder.resident_info().partition.start_columns ==
              std::vector<uint16_t>({1, 2, 3}));
        CHECK(binder.resident_info().partition.pdi_digest_matches_manifest);
        CHECK(binder.resident_info().partition.embedded_metadata_matches);
        CHECK(binder.resident_info().partition.connectivity_matches);
        CHECK(!binder.columns_proven_by_xrt());
        CHECK(binder.program_count() == 102u);
        CHECK(fake.init_calls == 1 && fake.load_calls == 1);
        CHECK(fake.create_calls == 102); // one immutable switch BO per manifest program
        uint32_t id = 0;
        CHECK(binder.program_id_for_key("enc_m16_k768_n768", id, err) == HM_AUDIO_OK);
        uint64_t a = 0, b = 0, c = 0;
        CHECK(binder.program_sizes(id, a, b, c, err) == HM_AUDIO_OK);
        CHECK(a == 2ull * 16u * 768u && b == 2ull * 768u * 12u * 65u &&
              c == 2ull * 16u * 768u);
        CHECK(binder.program_id_for_key("dec_m16_k1024_n16384", id, err) == HM_AUDIO_OK);
        CHECK(binder.program_sizes(id, a, b, c, err) == HM_AUDIO_OK);
        CHECK(a == 2ull * 16u * 1024u && b == 2ull * 16384u * 16u * 65u &&
              c == 2ull * 16u * 16384u);
        CHECK(binder.program_id_for_key("bias_m16_k768_n15104", id, err) == HM_AUDIO_OK);
        CHECK(binder.program_sizes(id, a, b, c, err) == HM_AUDIO_OK);
        CHECK(a == 2ull * 16u * 768u && b == 2ull * 15104u * 12u * 65u &&
              c == 2ull * 16u * 15104u);
        CHECK(binder.program_id_for_key(kResidentRowOpsKey, id, err) == HM_AUDIO_OK);
        CHECK(binder.program_sizes(id, a, b, c, err) == HM_AUDIO_OK);
        CHECK(a == sizeof(rowops::Input) && b == sizeof(rowops::Aux) &&
              c == sizeof(rowops::Output));
        CHECK(binder.one_unit_aliases());
        const auto aliases = binder.alias_units();
        for (uint64_t u : aliases) CHECK(u == 1u);
        {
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
            auto check_shape = [&](const std::string &key, resident::Family family,
                                   uint32_t m, uint32_t k, uint32_t n) {
                const resident::Matrix mat{family, m, k, n};
                CHECK(mat.valid());
                uint32_t pid = 0;
                CHECK(binder.program_id_for_key(key, pid, err) == HM_AUDIO_OK);
                uint64_t pa = 0, pb = 0, pc = 0;
                CHECK(binder.program_sizes(pid, pa, pb, pc, err) == HM_AUDIO_OK);
                CHECK(pa == mat.a_bytes() && pb == mat.b_bytes() && pc == mat.c_bytes());
            };
            for (uint32_t slot = 0; slot < 6u; ++slot) {
                for (const auto &[k, n] : enc_pairs) {
                    check_shape("enc_m" + std::to_string(mpads[slot]) + "_k" +
                                    std::to_string(k) + "_n" + std::to_string(n),
                                resident::Family::Encoder, mpads[slot], k, n);
                }
            }
            for (const auto &[k, n] : dec_pairs) {
                check_shape("dec_m16_k" + std::to_string(k) + "_n" + std::to_string(n),
                            resident::Family::Decoder, 16, k, n);
            }
            for (uint32_t slot = 0; slot < 6u; ++slot) {
                for (const auto &[k, n] : bias_pairs) {
                    check_shape("bias_m" + std::to_string(mpads[slot]) + "_k" +
                                    std::to_string(k) + "_n" + std::to_string(n),
                                resident::Family::Bias, mpads[slot], k, n);
                }
            }
        }
        CHECK(binder.program_id_for_key("missing_key", id, err) == HM_AUDIO_ERR_INVALID);
        CHECK(binder.open_resident_package(pkg, err) == HM_AUDIO_ERR_INVALID);
        const int creates = fake.create_calls;
        const int destroys = fake.destroy_calls;
        binder.close();
        CHECK(fake.destroy_calls == destroys + creates);
        CHECK(fake.unload_calls == 1 && fake.shutdown_calls == 1);
        CHECK(std::find(fake.order.begin(), fake.order.end(), "destroy") <
              std::find(fake.order.begin(), fake.order.end(), "unload"));
    }
    // Device metadata mismatch fails closed and unloads the single unit.
    {
        FakeCombinedHost fake;
        fake.load_info.kernel_name = "HM_BIAS";
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(pkg, err) != HM_AUDIO_OK);
        CHECK(fake.unload_calls == 1 && fake.shutdown_calls == 1);
    }
    {
        FakeCombinedHost fake;
        fake.load_info.arg_group_ids = {-1, 1, -1, 5, 4, 3};
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(pkg, err) != HM_AUDIO_OK);
        CHECK(fake.unload_calls == 1 && fake.shutdown_calls == 1);
    }
    {
        FakeCombinedHost fake;
        fake.load_info.partition_cols = 1;
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(pkg, err) != HM_AUDIO_OK);
        CHECK(fake.unload_calls == 1 && fake.shutdown_calls == 1);
    }
    {
        FakeCombinedHost fake;
        fake.load_info.partition_cols = 2;
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(pkg, err) == HM_AUDIO_OK);
        CHECK(binder.columns_proven_by_xrt());
        binder.close();
    }
    // Failure during manifest auto-registration rolls back all BOs/context.
    {
        FakeCombinedHost fake;
        fake.fail_create_call = 3;
        CombinedAudioBinder binder;
        binder.set_host_api(&fake);
        CHECK(binder.open_resident_package(pkg, err) != HM_AUDIO_OK);
        CHECK(!binder.is_open());
        CHECK(fake.create_calls == 3);
        CHECK(fake.destroy_calls == 2);
        CHECK(fake.unload_calls == 1 && fake.shutdown_calls == 1);
    }
}

void test_dispatch_real_switches_concurrency_and_failures(const std::string &pkg) {
    std::string err;
    FakeCombinedHost fake;
    CombinedAudioBinder binder;
    binder.set_host_api(&fake);
    CHECK(binder.open_resident_package(pkg, err) == HM_AUDIO_OK);

    // Unbiased encoder dispatch with real per-program switches.
    uint32_t enc_id = 0, bias_id = 0, dec_id = 0, row_id = 0;
    CHECK(binder.program_id_for_key("enc_m16_k768_n768", enc_id, err) == HM_AUDIO_OK);
    CHECK(binder.program_id_for_key("bias_m16_k9_n256", bias_id, err) == HM_AUDIO_OK);
    CHECK(binder.program_id_for_key("dec_m16_k1024_n512", dec_id, err) == HM_AUDIO_OK);
    CHECK(binder.program_id_for_key(kResidentRowOpsKey, row_id, err) == HM_AUDIO_OK);

    uint64_t ea = 0, eb = 0, ec = 0;
    CHECK(binder.program_sizes(enc_id, ea, eb, ec, err) == HM_AUDIO_OK);
    uint64_t a = 0, b = 0, c = 0;
    CHECK(binder.allocate_bo(3, ea, KernelBoFlag::HostOnly, a, err) == HM_AUDIO_OK);
    CHECK(binder.allocate_bo(4, eb, KernelBoFlag::HostOnly, b, err) == HM_AUDIO_OK);
    CHECK(binder.allocate_bo(5, ec, KernelBoFlag::HostOnly, c, err) == HM_AUDIO_OK);
    kernel::Layout lay{};
    CHECK(combined_gemm_layout(16, 768, 768, lay, err));
    std::vector<uint16_t> w(768u * 768u, 0x3f80), pb;
    CHECK(combined_pack_weight_unbiased(lay, w.data(), 768, 768, pb, err));
    CHECK(pb.size() * 2u == eb);
    write_packed_bo(binder, b, pb);
    const int sync0 = fake.sync_calls;
    CHECK(binder.bind_gemm_weights(enc_id, b, err) == HM_AUDIO_OK);
    CHECK(fake.sync_calls == sync0 + 1); // B synced once at bind
    CHECK(binder.bind_gemm_weights(enc_id, b, err) == HM_AUDIO_OK);
    CHECK(fake.sync_calls == sync0 + 1);
    CHECK(binder.dispatch(enc_id, a, b, c, err) == HM_AUDIO_OK);
    CHECK(fake.launch_calls == 1);
    CHECK(binder.matrix_tiles_consumed() == 12u); // (16/16)*(768/64)
    uint64_t expected_paced = ea + eb + ec;
    CHECK(binder.pacing_bytes_accounted() == expected_paced);
    const auto &inv = fake.invocations.back();
    CHECK(inv.scalars.size() == 2 && inv.scalars[0].index == 0 &&
          inv.scalars[0].value == 3 && inv.scalars[1].index == 2);
    CHECK(inv.buffers.size() == 4);
    CHECK(fake.bos.at(inv.buffers[0].bo_handle).size ==
          file_size_of(pkg + "/resident/enc_m16_k768_n768.switches"));
    CHECK(inv.scalars[1].value ==
          file_size_of(pkg + "/resident/enc_m16_k768_n768.switches") / 4u);
    CHECK(inv.dma.transfers.size() == 2);
    CHECK(inv.dma.transfers[0].bo_handle == a &&
          inv.dma.transfers[0].direction == DmaDirection::ToDevice &&
          inv.dma.transfers[0].size == ea);
    CHECK(inv.dma.transfers[1].bo_handle == c &&
          inv.dma.transfers[1].direction == DmaDirection::FromDevice &&
          inv.dma.transfers[1].size == ec);
    CHECK(fake.last_unit == 1);
    CHECK(binder.write_bo(b, 0, &w[0], 2, err) == HM_AUDIO_ERR_INVALID); // bound immutable B

    // Biased K9->256 real program and packing.
    uint64_t ba = 0, bb = 0, bc = 0;
    CHECK(binder.program_sizes(bias_id, ba, bb, bc, err) == HM_AUDIO_OK);
    uint64_t b_a = 0, b_b = 0, b_c = 0;
    CHECK(binder.allocate_bo(3, ba, KernelBoFlag::HostOnly, b_a, err) == HM_AUDIO_OK);
    CHECK(binder.allocate_bo(4, bb, KernelBoFlag::HostOnly, b_b, err) == HM_AUDIO_OK);
    CHECK(binder.allocate_bo(5, bc, KernelBoFlag::HostOnly, b_c, err) == HM_AUDIO_OK);
    kernel::Layout lay_b{};
    CHECK(combined_gemm_layout(16, 9, 256, lay_b, err));
    std::vector<uint16_t> wb(256u * 9u, 0x3f80), bias(256u, 0x3f00), pbb;
    CHECK(combined_pack_weight_biased(lay_b, wb.data(), bias.data(), 256, 9, pbb, err));
    CHECK(pbb.size() * 2u == bb);
    write_packed_bo(binder, b_b, pbb);
    CHECK(binder.bind_gemm_weights(bias_id, b_b, err) == HM_AUDIO_OK);
    CHECK(binder.dispatch(bias_id, b_a, b_b, b_c, err) == HM_AUDIO_OK);
    CHECK(binder.matrix_tiles_consumed() == 16u);
    expected_paced += ba + bb + bc;
    CHECK(binder.pacing_bytes_accounted() == expected_paced);
    const auto &binv = fake.invocations.back();
    CHECK(binv.scalars[1].value ==
          file_size_of(pkg + "/resident/bias_m16_k9_n256.switches") / 4u);
    CHECK(binv.dma.transfers.size() == 2);

    // Decoder unbiased shape uses encoder 1-column layout with Mpad=16.
    uint64_t da = 0, db = 0, dc = 0;
    CHECK(binder.program_sizes(dec_id, da, db, dc, err) == HM_AUDIO_OK);
    uint64_t d_a = 0, d_b = 0, d_c = 0;
    CHECK(binder.allocate_bo(3, da, KernelBoFlag::HostOnly, d_a, err) == HM_AUDIO_OK);
    CHECK(binder.allocate_bo(4, db, KernelBoFlag::HostOnly, d_b, err) == HM_AUDIO_OK);
    CHECK(binder.allocate_bo(5, dc, KernelBoFlag::HostOnly, d_c, err) == HM_AUDIO_OK);
    kernel::Layout lay_d{};
    CHECK(combined_gemm_layout(16, 1024, 512, lay_d, err));
    std::vector<uint16_t> wd(512u * 1024u, 0x3f80), pbd;
    CHECK(combined_pack_weight_unbiased(lay_d, wd.data(), 512, 1024, pbd, err));
    CHECK(pbd.size() * 2u == db);
    write_packed_bo(binder, d_b, pbd);
    CHECK(binder.bind_gemm_weights(dec_id, d_b, err) == HM_AUDIO_OK);
    CHECK(binder.dispatch(dec_id, d_a, d_b, d_c, err) == HM_AUDIO_OK);
    CHECK(binder.matrix_tiles_consumed() == 24u);
    expected_paced += da + db + dc;
    CHECK(binder.pacing_bytes_accounted() == expected_paced);
    CHECK(fake.invocations.back().scalars[1].value ==
          file_size_of(pkg + "/resident/dec_m16_k1024_n512.switches") / 4u);

    // Row-ops packet ABI unchanged with real 420-byte switches (105 words).
    uint64_t r0 = 0, r1 = 0, r2 = 0;
    CHECK(binder.allocate_bo(3, sizeof(rowops::Input), KernelBoFlag::HostOnly, r0, err) ==
          HM_AUDIO_OK);
    CHECK(binder.allocate_bo(4, sizeof(rowops::Aux), KernelBoFlag::HostOnly, r1, err) ==
          HM_AUDIO_OK);
    CHECK(binder.allocate_bo(5, sizeof(rowops::Output), KernelBoFlag::HostOnly, r2, err) ==
          HM_AUDIO_OK);
    CHECK(binder.dispatch(row_id, r0, r1, r2, err) == HM_AUDIO_OK);
    CHECK(binder.rowops_packets_consumed() == 1u);
    expected_paced += sizeof(rowops::Input) + sizeof(rowops::Aux) + sizeof(rowops::Output);
    CHECK(binder.pacing_bytes_accounted() == expected_paced);
    const auto &rinv = fake.invocations.back();
    CHECK(rinv.scalars[1].value ==
          file_size_of(pkg + "/resident/rowops.switches") / 4u);
    CHECK(rinv.dma.transfers.size() == 3);
    CHECK(rinv.dma.transfers[0].bo_handle == r0 &&
          rinv.dma.transfers[0].direction == DmaDirection::ToDevice);
    CHECK(rinv.dma.transfers[1].bo_handle == r1 &&
          rinv.dma.transfers[1].direction == DmaDirection::ToDevice);
    CHECK(rinv.dma.transfers[2].bo_handle == r2 &&
          rinv.dma.transfers[2].direction == DmaDirection::FromDevice);

    // Cross-context handle refusal.
    uint64_t foreign = 0;
    CHECK(fake.create_bo_ex(1, 3, 64, KernelBoFlag::HostOnly, foreign, err) == HM_AUDIO_OK);
    CHECK(binder.dispatch(enc_id, foreign, b, c, err) == HM_AUDIO_ERR_INVALID);

    // Concurrent graph scheduler requests serialize through one queue.
    fake.max_active_launches = 0;
    const int launches_before = fake.launch_calls;
    std::atomic<int> ok{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&]() {
            for (int i = 0; i < 4; ++i) {
                std::string e;
                if (binder.dispatch(enc_id, a, b, c, e) == HM_AUDIO_OK) ++ok;
            }
        });
    }
    for (auto &t : threads) t.join();
    CHECK(ok.load() == 32);
    CHECK(fake.launch_calls == launches_before + 32);
    CHECK(fake.max_active_launches == 1);

    // Injected launch failure retries.
    fake.fail_launch = true;
    CHECK(binder.dispatch(enc_id, a, b, c, err) == HM_AUDIO_ERR_BACKEND);
    fake.fail_launch = false;
    CHECK(binder.dispatch(enc_id, a, b, c, err) == HM_AUDIO_OK);

    // Injected timeout latches fault and blocks further dispatch.
    fake.wait_result = HostWaitResult::Timeout;
    CHECK(binder.dispatch(enc_id, a, b, c, err) == HM_AUDIO_ERR_BACKEND);
    CHECK(binder.faulted());
    const int launches_after_fault = fake.launch_calls;
    CHECK(binder.dispatch(enc_id, a, b, c, err) == HM_AUDIO_ERR_INVALID);
    CHECK(fake.launch_calls == launches_after_fault);
    CHECK(fake.abort_calls == 1 && fake.drain_calls == 1);

    // Release rules and close ordering.
    uint64_t instr_handle = 0;
    for (const auto &[h, rec] : fake.bos)
        if (rec.arg_index == 1 && rec.unit == 1) { instr_handle = h; break; }
    CHECK(instr_handle != 0);
    CHECK(binder.release_bo(instr_handle, err) == HM_AUDIO_ERR_INVALID);
    CHECK(binder.release_bo(b, err) == HM_AUDIO_ERR_INVALID);
    const int destroys_before_close = fake.destroy_calls;
    binder.close();
    CHECK(fake.destroy_calls > destroys_before_close);
    CHECK(std::find(fake.order.begin(), fake.order.end(), "destroy") <
          std::find(fake.order.begin(), fake.order.end(), "unload"));
}

uint32_t t_le32(const uint8_t *p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8u | uint32_t(p[2]) << 16u | uint32_t(p[3]) << 24u;
}
uint64_t t_le64(const uint8_t *p) { return uint64_t(t_le32(p)) | uint64_t(t_le32(p + 4)) << 32u; }
bool t_section(const std::vector<uint8_t> &b, uint32_t kind, uint64_t &off, uint64_t &size) {
    if (b.size() < 496) return false;
    const uint32_t n = t_le32(b.data() + 448);
    for (uint32_t i = 0; i < n; ++i) {
        const uint8_t *h = b.data() + 456 + uint64_t(i) * 40;
        if (t_le32(h) == kind) {
            off = t_le64(h + 24);
            size = t_le64(h + 32);
            return off <= b.size() && size <= b.size() - off;
        }
    }
    return false;
}
std::vector<uint8_t> read_bin_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    CHECK(in.good());
    const std::streamoff n = in.tellg();
    CHECK(n > 0);
    std::vector<uint8_t> out(static_cast<size_t>(n));
    in.seekg(0);
    CHECK(bool(in.read(reinterpret_cast<char *>(out.data()), n)));
    return out;
}

void test_xclbin_partition_evidence_and_mutations(const std::string &pkg) {
    std::string err;
    const std::string pdi = "a27ae56e45ca52a2d54eac4661519f87132b851da6b58c662878a2c2e5931b70";
    const auto xcl = read_bin_file(pkg + "/resident/audio.xclbin");
    ResidentPartitionEvidence ev;
    CHECK(verify_resident_xclbin_partition(xcl.data(), xcl.size(), pdi, ev, err));
    CHECK(ev.verified && ev.partition_count == 1 && ev.column_width == 2 &&
          ev.start_columns == std::vector<uint16_t>({1, 2, 3}) && ev.pdi_count == 1 &&
          ev.cdo_group_count == 1 && ev.dpu_kernel_id == 0x904 &&
          ev.pdi_digest_matches_manifest && ev.embedded_metadata_matches &&
          ev.connectivity_matches);
    uint64_t part_off = 0, part_size = 0, meta_off = 0, meta_size = 0, conn_off = 0, conn_size = 0;
    CHECK(t_section(xcl, 32, part_off, part_size));
    CHECK(t_section(xcl, 2, meta_off, meta_size));
    CHECK(t_section(xcl, 7, conn_off, conn_size));
    auto reject = [&](std::vector<uint8_t> bad) {
        ResidentPartitionEvidence bad_ev;
        std::string bad_err;
        CHECK(!verify_resident_xclbin_partition(bad.data(), bad.size(), pdi, bad_ev, bad_err));
        CHECK(!bad_ev.verified);
    };
    { auto bad = xcl; bad[part_off + 32] = 1; reject(bad); }
    { auto bad = xcl; bad[part_off + 32] = 3; reject(bad); }
    { auto bad = xcl; bad[part_off + 44] = 0xff; bad[part_off + 45] = 0xff; bad[part_off + 46] = 0xff; bad[part_off + 47] = 0xff; reject(bad); }
    { auto bad = xcl; bad[part_off + 120] = 2; reject(bad); }
    uint64_t pdi_off = uint64_t(t_le32(xcl.data() + part_off + 124));
    uint64_t img_off = uint64_t(t_le32(xcl.data() + part_off + pdi_off + 20));
    uint64_t img_size = uint64_t(t_le32(xcl.data() + part_off + pdi_off + 16));
    CHECK(img_size != 0 && part_off + img_off + img_size <= xcl.size());
    { auto bad = xcl; bad[part_off + img_off] ^= 1; reject(bad); }
    uint64_t cdo_off = uint64_t(t_le32(xcl.data() + part_off + pdi_off + 28));
    uint64_t ids_off = uint64_t(t_le32(xcl.data() + part_off + cdo_off + 20));
    { auto bad = xcl; bad[part_off + ids_off] ^= 1; reject(bad); }
    { auto bad = xcl; const std::string from = "HM_AUDIO", to = "HM_AUDIX";
      auto it = std::search(bad.begin() + meta_off, bad.begin() + meta_off + meta_size,
                            from.begin(), from.end());
      CHECK(it != bad.begin() + meta_off + meta_size);
      std::copy(to.begin(), to.end(), it); reject(bad); }
    { auto bad = xcl; bad[conn_off + 4 + 8] = 2; reject(bad); }
    { auto bad = xcl; bad.resize(bad.size() - 8); reject(bad); }
    bool has_elf = false;
    size_t switches = 0;
    for (const auto &ent : std::filesystem::directory_iterator(pkg + "/resident")) {
        if (!ent.is_regular_file() || ent.path().extension() != ".switches") continue;
        ++switches;
        const auto sw = read_bin_file(ent.path().string());
        CHECK(sw.size() % 4 == 0 && sw.size() <= kCombinedAudioMaxSwitchesBytes);
        const bool elf = sw.size() >= 4 && sw[0] == 0x7f && sw[1] == 'E' &&
                         sw[2] == 'L' && sw[3] == 'F';
        has_elf = has_elf || elf;
    }
    CHECK(switches == 102u && !has_elf);
}

void test_binder_pacing_config_guards() {
    CombinedAudioBinder binder;
    std::string err;
    CHECK(binder.pacing_bytes_accounted() == 0u);
    ExecutionClock half_clock{};
    half_clock.now_ns = [](void *) -> uint64_t { return 0; };
    CHECK(!binder.set_execution_clock(half_clock, err));
    PacingPolicy bad_policy{};
    bad_policy.gpu_active = true;
    bad_policy.dram_cap_gbs_when_gpu_active = 0.0;
    CHECK(!binder.set_pacing_policy(bad_policy, err));
    PacingPolicy ok_policy{};
    CHECK(binder.set_pacing_policy(ok_policy, err));
    CHECK(binder.set_execution_clock(default_execution_clock(), err));
}

} // namespace

int main() {
    test_abi_and_packing();
    test_binder_pacing_config_guards();
    const char *pkg = package_dir();
    if (!pkg) {
        std::printf("xdna2_combined_audio_runtime: package env not set; ran ABI/packing tests\n");
        return 0;
    }
    test_manifest_authentication_and_open_failures(pkg);
    test_xclbin_partition_evidence_and_mutations(pkg);
    test_dispatch_real_switches_concurrency_and_failures(pkg);
    std::printf("xdna2_combined_audio_runtime: ok (authenticated resident package)\n");
    return 0;
}
