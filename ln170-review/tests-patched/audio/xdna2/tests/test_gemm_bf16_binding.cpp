#include "bucket_plan.hpp"
#include "execution_policy.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) {                                                                             \
            std::fprintf(stderr, "%s:%d: CHECK FAILED: %s\n", __FILE__, __LINE__, #expr);          \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (false)

namespace {

using namespace hm::audio::xdna2;

struct FakeClock {
    uint64_t now_ns = 1000000000ull;
    std::vector<uint64_t> sleeps;
    bool fail_sleep = false;
};

uint64_t fake_now(void *user) { return static_cast<FakeClock *>(user)->now_ns; }
bool fake_sleep(uint64_t delay, void *user) {
    auto *c = static_cast<FakeClock *>(user);
    c->sleeps.push_back(delay);
    if (c->fail_sleep) return false;
    c->now_ns += delay;
    return true;
}

class FakeGemmXrt final : public XrtHostApi {
public:
    struct Unit {
        HostUnitInfo info;
    };
    struct Bo {
        uint64_t size = 0;
        uint64_t unit = 0;
        uint32_t arg_index = 0;
        KernelBoFlag flag = KernelBoFlag::Normal;
    };
    struct SyncCall {
        uint64_t bo = 0;
        DmaDirection dir = DmaDirection::ToDevice;
        uint64_t offset = 0;
        uint64_t size = 0;
    };

    std::unordered_map<uint64_t, Unit> units;
    std::unordered_map<uint64_t, Bo> bos;
    std::unordered_map<uint64_t, std::vector<uint8_t>> memory;
    std::vector<SyncCall> syncs;
    std::vector<KernelInvocation> invocations;
    std::vector<KernelAbi> abis;
    std::vector<uint32_t> launched_units;
    uint64_t next_id = 1;
    uint64_t next_run = 1000;
    int load_calls = 0;
    int unload_calls = 0;
    int create_calls = 0;
    int destroy_calls = 0;
    int launch_calls = 0;
    uint32_t last_timeout = 0;

    hm_audio_status_t initialize_device(uint32_t device_index, std::string &err) override {
        (void)device_index;
        err.clear();
        return HM_AUDIO_OK;
    }
    void shutdown_device() override {}

    hm_audio_status_t load_unit(const std::string &xclbin_path, const std::string &switches_path,
                                const std::string &kernel_name_hint, uint64_t &out_unit,
                                HostUnitInfo &out_info, std::string &err) override {
        (void)xclbin_path;
        (void)switches_path;
        (void)kernel_name_hint;
        ++load_calls;
        const uint64_t id = next_id++;
        Unit u;
        u.info.kernel_name = kMlirAieKernelName;
        u.info.arg_count = 6;
        u.info.arg_metadata_known = true;
        u.info.arg_is_buffer = {false, true, false, true, true, true};
        units.emplace(id, u);
        out_unit = id;
        out_info = u.info;
        err.clear();
        return HM_AUDIO_OK;
    }
    void unload_unit(uint64_t unit) override {
        ++unload_calls;
        units.erase(unit);
    }

    hm_audio_status_t create_bo(uint64_t unit, uint32_t arg_index, uint64_t size, bool cacheable,
                                uint64_t &out_bo, std::string &err) override {
        return create_bo_ex(unit, arg_index, size,
                            cacheable ? KernelBoFlag::Cacheable : KernelBoFlag::Normal, out_bo,
                            err);
    }
    hm_audio_status_t create_bo_ex(uint64_t unit, uint32_t arg_index, uint64_t size,
                                   KernelBoFlag flag, uint64_t &out_bo, std::string &err) override {
        ++create_calls;
        if (!units.count(unit) || size == 0) {
            err = "fake create_bo_ex invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        Bo b;
        b.size = size;
        b.unit = unit;
        b.arg_index = arg_index;
        b.flag = flag;
        const uint64_t id = next_id++;
        bos.emplace(id, b);
        out_bo = id;
        err.clear();
        return HM_AUDIO_OK;
    }
    hm_audio_status_t write_bo(uint64_t bo, uint64_t offset, const void *data, size_t size,
                               std::string &err) override {
        const auto it = bos.find(bo);
        if (it == bos.end() || !data || size == 0 ||
            !validate_bo_range(it->second.size, offset, uint64_t(size), err)) {
            if (err.empty()) err = "fake write_bo invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        auto &mem = memory[bo];
        if (mem.size() < offset + size) mem.resize(offset + size, 0u);
        std::memcpy(mem.data() + offset, data, size);
        err.clear();
        return HM_AUDIO_OK;
    }
    hm_audio_status_t read_bo(uint64_t bo, uint64_t offset, void *data, size_t size,
                              std::string &err) override {
        const auto it = bos.find(bo);
        if (it == bos.end() || !data || size == 0 ||
            !validate_bo_range(it->second.size, offset, uint64_t(size), err)) {
            if (err.empty()) err = "fake read_bo invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        const auto mit = memory.find(bo);
        if (mit == memory.end() || mit->second.size() < offset + size) {
            err = "fake BO has no written bytes for readback";
            return HM_AUDIO_ERR_BACKEND;
        }
        std::memcpy(data, mit->second.data() + offset, size);
        err.clear();
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t bo, DmaDirection dir, uint64_t offset, uint64_t size,
                              std::string &err) override {
        const auto it = bos.find(bo);
        if (it == bos.end() || !validate_bo_range(it->second.size, offset, size, err)) {
            if (err.empty()) err = "fake sync invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        syncs.push_back(SyncCall{bo, dir, offset, size});
        err.clear();
        return HM_AUDIO_OK;
    }
    void destroy_bo(uint64_t bo) override {
        ++destroy_calls;
        bos.erase(bo);
        memory.erase(bo);
    }
    hm_audio_status_t launch(uint64_t unit, const KernelAbi &abi,
                             const KernelInvocation &invocation, uint64_t &out_run,
                             std::string &err) override {
        ++launch_calls;
        std::vector<BoSize> sizes;
        for (const auto &[id, b] : bos) sizes.push_back(BoSize{id, b.size});
        if (!validate_kernel_invocation(abi, invocation, sizes, err)) {
            return HM_AUDIO_ERR_INVALID;
        }
        abis.push_back(abi);
        invocations.push_back(invocation);
        launched_units.push_back(uint32_t(unit));
        out_run = next_run++;
        err.clear();
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        (void)run;
        last_timeout = timeout_ms;
        err.clear();
        return HostWaitResult::Completed;
    }
    hm_audio_status_t abort_run(uint64_t run, std::string &err) override {
        (void)run;
        err.clear();
        return HM_AUDIO_OK;
    }
    HostWaitResult drain_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        (void)run;
        (void)timeout_ms;
        err.clear();
        return HostWaitResult::Completed;
    }
    void release_run(uint64_t run) override { (void)run; }
};

AotManifest make_shared_manifest() {
    AotManifest m;
    m.fastflowlm_version = kPinnedFlmVersion;
    m.fastflowlm_commit = kPinnedFlmCommit;
    m.fastflowlm_license = kPinnedFlmLicense;
    m.aie_build_image = kPinnedAieBuildImage;
    m.xrt_version = kPinnedXrtVersion;
    m.mlir_aie_commit = kPinnedMlirAieCommit;
    m.peano_version = kPinnedPeanoVersion;
    m.precision = kPureBf16PrecisionId;
    const std::array<uint32_t, kNumBuckets> durs = {1u, 2u, 4u, 8u, 16u, 35u};
    for (uint32_t i = 0; i < kNumBuckets; ++i) {
        m.buckets[i].duration_s = durs[i];
        m.buckets[i].xclbin.rel_path = "xclbins/enc_shared.xclbin";
        m.buckets[i].switches.rel_path = "xclbins/default.switches";
    }
    m.dec_one_xclbin.rel_path = "xclbins/dec_one.xclbin";
    m.dec_one_switches.rel_path = "xclbins/default.switches";
    return m;
}

struct Fixture {
    FakeGemmXrt fake;
    FakeClock clock;
    XrtAotExecutor exec;
    AotManifest manifest;
};

bool setup(Fixture &f, std::string &err) {
    f.manifest = make_shared_manifest();
    f.exec.set_host_api(&f.fake);
    XrtExecutionConfig cfg;
    ExecutionClock c;
    c.now_ns = fake_now;
    c.sleep_ns = fake_sleep;
    c.user = &f.clock;
    cfg.clock = c;
    if (f.exec.configure(cfg, err) != HM_AUDIO_OK) return false;
    if (f.exec.initialize("/fake/aot", f.manifest, err) != HM_AUDIO_OK) return false;
    return true;
}

void test_abi_contract() {
    const KernelAbi abi = cohere_gemm_kernel_abi();
    std::string err;
    CHECK(validate_cohere_gemm_kernel_abi(abi, err));
    CHECK(abi.kernel_name == "MLIR_AIE");
    CHECK(abi.args.size() == 6u);
    CHECK(abi.args[0].kind == KernelArgKind::ScalarU64 && abi.args[0].byte_offset == 0x00u);
    CHECK(abi.args[1].kind == KernelArgKind::Buffer && abi.args[1].byte_offset == 0x08u &&
          abi.args[1].bo_flag == KernelBoFlag::Cacheable && abi.args[1].memory_group == 1);
    CHECK(abi.args[2].kind == KernelArgKind::ScalarU32 && abi.args[2].byte_offset == 0x10u);
    CHECK(abi.args[3].kind == KernelArgKind::Buffer && abi.args[3].byte_offset == 0x14u &&
          abi.args[3].bo_flag == KernelBoFlag::HostOnly && abi.args[3].memory_group == 3);
    CHECK(abi.args[4].kind == KernelArgKind::Buffer && abi.args[4].byte_offset == 0x1cu &&
          abi.args[4].bo_flag == KernelBoFlag::HostOnly && abi.args[4].memory_group == 4);
    CHECK(abi.args[5].kind == KernelArgKind::Buffer && abi.args[5].byte_offset == 0x24u &&
          abi.args[5].bo_flag == KernelBoFlag::HostOnly && abi.args[5].memory_group == 5);
    CHECK(kCohereGemmOpcode == 3ull);
    CHECK(std::string(kMlirAieKernelInstance) == "MLIRAIE");
    CHECK(std::string(kMlirAieKernelType) == "dpu");
    CHECK(kMlirAieDpuKernelId == 0x901u);
    CHECK(kCohereGemmTileM == 4u && kCohereGemmTileN == 64u && kCohereGemmKChunk == 64u);
    CHECK(std::string(kCohereGemmRounding) == "rnd_conv_even");

    KernelAbi bad = abi;
    bad.kernel_name = "other";
    CHECK(!validate_cohere_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args[1].bo_flag = KernelBoFlag::HostOnly;
    CHECK(!validate_cohere_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args[3].memory_group = 4;
    CHECK(!validate_cohere_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args[0].byte_offset = 8;
    CHECK(!validate_cohere_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args.pop_back();
    CHECK(!validate_cohere_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args[0].bo_flag = KernelBoFlag::HostOnly;
    CHECK(!validate_cohere_gemm_kernel_abi(bad, err));
}

void test_bucket_m_pad_and_layouts() {
    std::string err;
    const uint32_t want8[6] = {32, 32, 64, 128, 224, 448};
    const uint32_t want16[6] = {16, 32, 64, 112, 208, 448};
    for (uint32_t i = 0; i < 6; ++i) {
        uint32_t m = 0;
        CHECK(encoder_bucket_m_padded(8, i, m, err) && m == want8[i]);
        CHECK(encoder_bucket_m_padded(2, i, m, err) && m == want16[i]);
        CHECK(encoder_bucket_m_padded(1, i, m, err) && m == want16[i]);
        CHECK(encoder_bucket_m_padded(4, i, m, err) && m == want16[i]);
    }
    uint32_t m = 0;
    CHECK(!encoder_bucket_m_padded(8, 6, m, err));
    CHECK(!encoder_bucket_m_padded(3, 0, m, err));

    GemmBf16Layout l;
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 8, 32, 768, 15104, l, err));
    CHECK(l.m_groups == 2 && l.n_groups == 4 && l.m_step == 32 && l.n_step == 256);
    CHECK(l.m_iters == 1 && l.k_tiles == 12 && l.n_tiles_per_col == 59);
    CHECK(l.a_elements == 32ull * 768ull);
    CHECK(l.b_elements == 768ull * 15104ull);
    CHECK(l.c_elements == 32ull * 15104ull);
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 2, 32, 768, 768, l, err));
    CHECK(l.n_step == 128 && l.n_tiles_per_col == 6 && l.n_groups == 2);
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 4, 64, 768, 768, l, err));
    CHECK(l.n_step == 256 && l.n_tiles_per_col == 3 && l.n_groups == 4);
    CHECK(!make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 8, 31, 768, 768, l, err));
    CHECK(!make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 8, 32, 770, 768, l, err));
    CHECK(!make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 8, 32, 768, 128, l, err));

    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, 4, 8, 1024, 1024, l, err));
    CHECK(l.n_step == 512 && l.n_tiles_per_col == 2 && l.n_groups == 4 && l.m_step == 8);
    CHECK(l.m_iters == 1 && l.k_tiles == 16);
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, 2, 16, 1024, 512, l, err));
    CHECK(l.n_step == 256 && l.n_tiles_per_col == 2 && l.m_iters == 2 && l.n_groups == 2);
    CHECK(!make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, 8, 8, 1024, 1024, l, err));
    CHECK(!make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, 4, 4, 1024, 1024, l, err));
    CHECK(!make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, 4, 8, 1024, 511, l, err));

    std::string key;
    CHECK(gemm_bf16_encoder_shape_key(768, 15104, key) && key == "k768_n15104");
    CHECK(gemm_bf16_decoder_shape_key(16, 1024, 16384, key) && key == "m16_k1024_n16384");
}

void test_layout_indices() {
    std::string err;
    GemmBf16Layout e;
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 8, 32, 768, 15104, e, err));
    uint64_t idx = 0;
    CHECK(gemm_bf16_a_index(e, 0, 0, idx, err) && idx == 0);
    CHECK(gemm_bf16_a_index(e, 1, 0, idx, err) && idx == 1);
    CHECK(gemm_bf16_a_index(e, 4, 0, idx, err) && idx == 256);
    CHECK(gemm_bf16_a_index(e, 0, 1, idx, err) && idx == 4);
    CHECK(gemm_bf16_a_index(e, 16, 0, idx, err) && idx == 12288);
    CHECK(gemm_bf16_b_index(e, 0, 0, idx, err) && idx == 0);
    CHECK(gemm_bf16_b_index(e, 0, 1, idx, err) && idx == 1);
    CHECK(gemm_bf16_b_index(e, 0, 64, idx, err) && idx == 708ull * 4096ull);
    CHECK(gemm_bf16_b_index(e, 1, 0, idx, err) && idx == 64);
    CHECK(gemm_bf16_c_index(e, 0, 0, idx, err) && idx == 0);
    CHECK(gemm_bf16_c_index(e, 1, 0, idx, err) && idx == 64);
    CHECK(gemm_bf16_c_index(e, 4, 0, idx, err) && idx == 256);
    CHECK(gemm_bf16_c_index(e, 16, 0, idx, err) && idx == 236ull * 1024ull);
    CHECK(gemm_bf16_c_index(e, 0, 1, idx, err) && idx == 1);
    CHECK(!gemm_bf16_a_index(e, 32, 0, idx, err));
    CHECK(!gemm_bf16_b_index(e, 0, 15104, idx, err));
    CHECK(!gemm_bf16_c_index(e, 0, 15104, idx, err));

    GemmBf16Layout d;
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, 4, 8, 1024, 1024, d, err));
    CHECK(gemm_bf16_a_index(d, 4, 0, idx, err) && idx == 256);
    CHECK(gemm_bf16_a_index(d, 4, 1, idx, err) && idx == 260);
    CHECK(gemm_bf16_b_index(d, 0, 64, idx, err) && idx == 4096);
    CHECK(gemm_bf16_b_index(d, 0, 128, idx, err) && idx == 262144);
    CHECK(gemm_bf16_c_index(d, 0, 64, idx, err) && idx == 256);
    CHECK(gemm_bf16_c_index(d, 4, 0, idx, err) && idx == 512);
    CHECK(gemm_bf16_c_index(d, 0, 128, idx, err) && idx == 2048);
    CHECK(gemm_bf16_c_index(d, 0, 512, idx, err) && idx == 1024);
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::DecOne, 4, 16, 1024, 1024, d, err));
    CHECK(gemm_bf16_c_index(d, 8, 0, idx, err) && idx == 2048);
    CHECK(gemm_bf16_a_index(d, 8, 0, idx, err) && idx == 16ull * 512ull);
}

void test_pack_unpack_and_zero_padding() {
    std::string err;
    GemmBf16Layout l;
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 1, 16, 64, 64, l, err));
    CHECK(l.a_elements == 1024 && l.b_elements == 4096 && l.c_elements == 1024);

    std::vector<uint16_t> a_src(5u * 8u);
    for (size_t i = 0; i < a_src.size(); ++i) a_src[i] = uint16_t(0x100u + i);
    std::vector<uint16_t> a_packed;
    CHECK(pack_gemm_bf16_activation(l, a_src.data(), 5, 8, a_packed, err));
    CHECK(a_packed.size() == 1024);
    CHECK(a_packed[0] == 0x100);
    CHECK(a_packed[4] == 0x101); // k=1 -> k_in*4
    CHECK(a_packed[256] == 0x120); // row 4 (src row base 4*8=32) -> r_core=1 -> 256
    CHECK(a_packed[260] == 0x121); // row 4, k=1
    uint64_t idx = 0;
    CHECK(gemm_bf16_a_index(l, 3, 7, idx, err) && a_packed[idx] == a_src[3u * 8u + 7u]);
    const uint16_t sentinel = 0xbeefu;
    size_t nonzero = 0;
    for (size_t i = 0; i < a_packed.size(); ++i) {
        if (a_packed[i] == sentinel) ++nonzero;
    }
    CHECK(nonzero == 0);
    // Padded rows >=4 and k>=8 are zero: count nonzero equals valid count.
    size_t non_zero = 0;
    for (uint16_t v : a_packed)
        if (v != 0) ++non_zero;
    CHECK(non_zero == a_src.size());

    std::vector<uint16_t> w_src(5u * 8u); // W[n,k], n_valid=5, k_valid=8
    for (size_t i = 0; i < w_src.size(); ++i) w_src[i] = uint16_t(0x200u + i);
    std::vector<uint16_t> b_packed;
    CHECK(pack_gemm_bf16_weights(l, w_src.data(), 5, 8, b_packed, err));
    CHECK(b_packed.size() == 4096);
    CHECK(gemm_bf16_b_index(l, 0, 0, idx, err) && b_packed[idx] == w_src[0]);
    CHECK(gemm_bf16_b_index(l, 3, 2, idx, err) && b_packed[idx] == w_src[2u * 8u + 3u]);
    size_t b_nonzero = 0;
    for (uint16_t v : b_packed)
        if (v != 0) ++b_nonzero;
    CHECK(b_nonzero == w_src.size());

    std::vector<uint16_t> c_packed(1024, 0xdeadu);
    for (uint32_t m = 0; m < 3; ++m) {
        for (uint32_t n = 0; n < 5; ++n) {
            uint64_t ci = 0;
            CHECK(gemm_bf16_c_index(l, m, n, ci, err));
            c_packed[size_t(ci)] = uint16_t(0x300u + m * 5u + n);
        }
    }
    std::vector<uint16_t> c_out;
    CHECK(unpack_gemm_bf16_output(l, c_packed.data(), 3, 5, c_out, err));
    CHECK(c_out.size() == 15);
    for (uint32_t m = 0; m < 3; ++m) {
        for (uint32_t n = 0; n < 5; ++n) {
            CHECK(c_out[m * 5u + n] == uint16_t(0x300u + m * 5u + n));
        }
    }
    CHECK(!pack_gemm_bf16_activation(l, nullptr, 4, 8, a_packed, err));
    CHECK(!pack_gemm_bf16_activation(l, a_src.data(), 17, 8, a_packed, err));
    CHECK(!pack_gemm_bf16_weights(l, w_src.data(), 5, 65, b_packed, err));
    CHECK(!unpack_gemm_bf16_output(l, c_packed.data(), 0, 5, c_out, err));
}

void test_switches_packing() {
    std::string err;
    const uint8_t raw[8] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};
    GemmBf16Switches sw;
    CHECK(pack_gemm_bf16_switches(raw, sizeof(raw), sw, err));
    CHECK(sw.words.size() == 2u);
    CHECK(sw.words[0] == 0x04030201u);
    CHECK(sw.words[1] == 0x08070605u);
    std::vector<uint8_t> out;
    CHECK(gemm_bf16_switches_to_le_bytes(sw, out, err));
    CHECK(out.size() == sizeof(raw));
    CHECK(std::memcmp(out.data(), raw, sizeof(raw)) == 0);
    CHECK(!pack_gemm_bf16_switches(nullptr, 4, sw, err));
    CHECK(!pack_gemm_bf16_switches(raw, 0, sw, err));
    CHECK(!pack_gemm_bf16_switches(raw, 7, sw, err));
    std::vector<uint8_t> huge(size_t(kMaxGemmSwitchesBytes) + 4u, 0u);
    CHECK(!pack_gemm_bf16_switches(huge.data(), huge.size(), sw, err));
    const uint8_t word[4] = {0xff, 0x00, 0x00, 0x00};
    CHECK(pack_gemm_bf16_switches(word, sizeof(word), sw, err));
    CHECK(sw.words.size() == 1 && sw.words[0] == 0xffu);
    GemmBf16Switches empty;
    CHECK(!gemm_bf16_switches_to_le_bytes(empty, out, err));

    // File reader uses bounded binary read and rejects missing/empty files.
    char tmpl[] = "/tmp/hm_xdna_sw_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0);
    CHECK(::write(fd, raw, sizeof(raw)) == ssize_t(sizeof(raw)));
    CHECK(::close(fd) == 0);
    GemmBf16Switches file_sw;
    CHECK(read_gemm_bf16_switches(tmpl, file_sw, err));
    CHECK(file_sw.words.size() == 2u);
    CHECK(file_sw.words[0] == 0x04030201u && file_sw.words[1] == 0x08070605u);
    CHECK(::unlink(tmpl) == 0);
    CHECK(!read_gemm_bf16_switches(tmpl, file_sw, err));
    CHECK(!read_gemm_bf16_switches("", file_sw, err));
}

void test_invocation_builder() {
    std::string err;
    GemmBf16Layout l;
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 8, 32, 64, 256, l, err));
    const KernelAbi abi = cohere_gemm_kernel_abi();
    GemmBf16KernelArgs ka{10, 20, 30, 40, 3};
    KernelInvocation inv;
    CHECK(build_gemm_bf16_invocation(abi, l, ka, inv, err));
    CHECK(inv.scalars.size() == 2u);
    CHECK(inv.scalars[0].index == 0 && inv.scalars[0].value == 3);
    CHECK(inv.scalars[1].index == 2 && inv.scalars[1].value == 3);
    CHECK(inv.buffers.size() == 4u);
    CHECK(inv.buffers[0].index == 1 && inv.buffers[0].bo_handle == 10);
    CHECK(inv.buffers[1].index == 3 && inv.buffers[1].bo_handle == 20);
    CHECK(inv.buffers[2].index == 4 && inv.buffers[2].bo_handle == 30);
    CHECK(inv.buffers[3].index == 5 && inv.buffers[3].bo_handle == 40);
    CHECK(inv.dma.transfers.size() == 2u);
    CHECK(inv.dma.transfers[0].bo_handle == 20 &&
          inv.dma.transfers[0].direction == DmaDirection::ToDevice &&
          inv.dma.transfers[0].size == l.a_elements * 2ull);
    CHECK(inv.dma.transfers[1].bo_handle == 40 &&
          inv.dma.transfers[1].direction == DmaDirection::FromDevice &&
          inv.dma.transfers[1].size == l.c_elements * 2ull);
    // B and instr are not per-call DMA transfers.
    for (const auto &t : inv.dma.transfers) {
        CHECK(t.bo_handle != 10 && t.bo_handle != 30);
    }
    ka.instr_words = 0;
    CHECK(!build_gemm_bf16_invocation(abi, l, ka, inv, err));
    ka = GemmBf16KernelArgs{10, 20, 30, 40, 3};
    ka.bo_b = 0;
    CHECK(!build_gemm_bf16_invocation(abi, l, ka, inv, err));
    KernelAbi bad = abi;
    bad.kernel_name = "wrong";
    CHECK(!build_gemm_bf16_invocation(bad, l, GemmBf16KernelArgs{10, 20, 30, 40, 3}, inv, err));
}

std::vector<GemmBf16ShapeArtifact> make_encoder_shapes(uint32_t m_padded) {
    struct S {
        uint32_t k, n;
    };
    const S defs[8] = {{768, 768},  {768, 1536},  {768, 2304},   {2304, 768},
                       {768, 1024}, {1024, 1024}, {4096, 768}, {768, 15104}};
    std::vector<GemmBf16ShapeArtifact> out;
    for (const auto &d : defs) {
        GemmBf16ShapeArtifact s;
        gemm_bf16_encoder_shape_key(d.k, d.n, s.key);
        s.switches.rel_path = "xclbins/" + s.key + ".switches";
        s.switches.sha256 = std::string(64, 'a');
        s.m_padded = m_padded;
        s.k = d.k;
        s.n = d.n;
        out.push_back(s);
    }
    return out;
}

std::vector<GemmBf16ShapeArtifact> make_decoder_shapes() {
    struct S {
        uint32_t m, k, n;
    };
    const S defs[10] = {{8, 1024, 512},  {8, 1024, 1024},  {8, 1024, 3072},
                        {8, 3072, 1024}, {8, 1024, 16384}, {16, 1024, 512},
                        {16, 1024, 1024}, {16, 1024, 3072}, {16, 3072, 1024},
                        {16, 1024, 16384}};
    std::vector<GemmBf16ShapeArtifact> out;
    for (const auto &d : defs) {
        GemmBf16ShapeArtifact s;
        gemm_bf16_decoder_shape_key(d.m, d.k, d.n, s.key);
        s.switches.rel_path = "xclbins/" + s.key + ".switches";
        s.switches.sha256 = std::string(64, 'b');
        s.m_padded = d.m;
        s.k = d.k;
        s.n = d.n;
        out.push_back(s);
    }
    return out;
}

void test_manifest_shape_validators() {
    std::string err;
    auto enc = make_encoder_shapes(64);
    CHECK(validate_gemm_bf16_encoder_shapes(8, 2, 64, enc, err));
    CHECK(validate_gemm_bf16_encoder_shapes(2, 2, 64, enc, err));
    CHECK(!validate_gemm_bf16_encoder_shapes(8, 2, 128, enc, err));
    CHECK(validate_gemm_bf16_encoder_shapes(8, 2, 64, enc, err));
    CHECK(!validate_gemm_bf16_encoder_shapes(8, 6, 64, enc, err));
    auto enc_bad = enc;
    enc_bad[0].switches.sha256 = "zz";
    CHECK(!validate_gemm_bf16_encoder_shapes(8, 2, 64, enc_bad, err));
    enc_bad = enc;
    enc_bad[0].k = 1;
    CHECK(!validate_gemm_bf16_encoder_shapes(8, 2, 64, enc_bad, err));
    enc_bad = enc;
    enc_bad[0].switches.rel_path = "../escape.switches";
    CHECK(!validate_gemm_bf16_encoder_shapes(8, 2, 64, enc_bad, err));
    enc_bad = enc;
    enc_bad.pop_back();
    CHECK(!validate_gemm_bf16_encoder_shapes(8, 2, 64, enc_bad, err));
    CHECK(find_gemm_bf16_shape_artifact(enc, "k768_n15104") != nullptr);
    CHECK(find_gemm_bf16_shape_artifact(enc, "missing") == nullptr);

    auto dec = make_decoder_shapes();
    CHECK(validate_gemm_bf16_decoder_shapes(4, dec, err));
    CHECK(validate_gemm_bf16_decoder_shapes(2, dec, err));
    CHECK(!validate_gemm_bf16_decoder_shapes(8, dec, err));
    auto dec_bad = dec;
    dec_bad[0].m_padded = 16;
    CHECK(!validate_gemm_bf16_decoder_shapes(4, dec_bad, err));
    dec_bad = dec;
    dec_bad[3].switches.rel_path.clear();
    CHECK(!validate_gemm_bf16_decoder_shapes(4, dec_bad, err));
}

OperationBudgetRequest encoder_request(const BucketSelection &bucket) {
    OperationBudgetRequest r;
    r.kind = OperationKind::EncoderBucket;
    r.bucket = bucket;
    r.host_dma_bytes = 0;
    return r;
}

OperationBudgetRequest decoder_request(const BucketSelection &bucket, uint32_t batch) {
    OperationBudgetRequest r;
    r.kind = OperationKind::DecoderVerify;
    r.batch_size = batch;
    r.verify_k = 4;
    r.cross_kv_bytes = bucket.bucket.cross_kv_bytes;
    r.self_kv_bytes = 8ull * kSelfKvBytesPerToken;
    r.host_dma_bytes = 0;
    return r;
}

void test_executor_binding_execute_and_sharing() {
    std::string err;
    Fixture f;
    CHECK(setup(f, err));
    // All six encoder buckets reference one xclbin -> one shared hw_context/unit.
    CHECK(f.fake.load_calls == 2); // shared encoder xclbin + dec_one
    CHECK(f.exec.install_gemm_bf16_abi(XrtKernelSlot::Encoder2s, err) == HM_AUDIO_OK);
    CHECK(f.exec.install_gemm_bf16_abi(XrtKernelSlot::Encoder4s, err) == HM_AUDIO_OK);
    CHECK(f.exec.install_gemm_bf16_abi(XrtKernelSlot::DecoderVerify, err) == HM_AUDIO_OK);
    CHECK(f.exec.has_kernel_abi(XrtKernelSlot::Encoder2s));
    CHECK(!f.exec.has_kernel_abi(XrtKernelSlot::Encoder1s));

    // 2s (slot 1, M_pad 32) and 4s (slot 2, M_pad 64) shapes with identical B layout.
    GemmBf16ShapeSpec enc2;
    enc2.kind = GemmBf16LayoutKind::Encoder;
    enc2.cols = 8;
    enc2.m_padded = 32;
    enc2.k_padded = 64;
    enc2.n_padded = 256;
    uint32_t shape2 = 0;
    CHECK(f.exec.register_gemm_bf16_shape(enc2, XrtKernelSlot::Encoder2s, shape2, err) ==
          HM_AUDIO_OK);
    GemmBf16ShapeSpec enc4 = enc2;
    enc4.m_padded = 64;
    uint32_t shape4 = 0;
    CHECK(f.exec.register_gemm_bf16_shape(enc4, XrtKernelSlot::Encoder4s, shape4, err) ==
          HM_AUDIO_OK);
    // M_pad must match established bucket table for slot.
    GemmBf16ShapeSpec bad_m = enc2;
    bad_m.m_padded = 64;
    uint32_t bad_id = 0;
    CHECK(f.exec.register_gemm_bf16_shape(bad_m, XrtKernelSlot::Encoder2s, bad_id, err) ==
          HM_AUDIO_ERR_INVALID);
    // Kind/slot mismatch and missing ABI fail closed.
    CHECK(f.exec.register_gemm_bf16_shape(enc2, XrtKernelSlot::DecoderVerify, bad_id, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.register_gemm_bf16_shape(enc2, XrtKernelSlot::Encoder1s, bad_id, err) ==
          HM_AUDIO_ERR_BACKEND);

    GemmBf16Layout l2;
    CHECK(make_gemm_bf16_layout(enc2, l2, err));
    GemmBf16Layout l4;
    CHECK(make_gemm_bf16_layout(enc4, l4, err));

    // BO flag/arg validation.
    uint64_t wrong_bo = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 1, 8, KernelBoFlag::HostOnly, wrong_bo,
                                  err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 3, 8, KernelBoFlag::Cacheable,
                                  wrong_bo, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 2, 8, KernelBoFlag::Normal, wrong_bo,
                                  err) == HM_AUDIO_ERR_INVALID);

    uint64_t b1 = 0, b2 = 0, a2 = 0, c2 = 0, a4 = 0, c4 = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 4, l2.b_elements * 2ull,
                                  KernelBoFlag::HostOnly, b1, err) == HM_AUDIO_OK);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 4, l2.b_elements * 2ull,
                                  KernelBoFlag::HostOnly, b2, err) == HM_AUDIO_OK);
    CHECK(f.fake.bos[b1].flag == KernelBoFlag::HostOnly && f.fake.bos[b1].arg_index == 4);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 3, l2.a_elements * 2ull,
                                  KernelBoFlag::HostOnly, a2, err) == HM_AUDIO_OK);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 5, l2.c_elements * 2ull,
                                  KernelBoFlag::HostOnly, c2, err) == HM_AUDIO_OK);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder4s, 3, l4.a_elements * 2ull,
                                  KernelBoFlag::HostOnly, a4, err) == HM_AUDIO_OK);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder4s, 5, l4.c_elements * 2ull,
                                  KernelBoFlag::HostOnly, c4, err) == HM_AUDIO_OK);

    // Bind two layer weights of the same compact shape; each syncs TO_DEVICE once.
    CHECK(f.exec.bind_gemm_bf16_weights(shape2, b1, err) == HM_AUDIO_OK);
    CHECK(f.exec.is_gemm_bf16_weight_bound(b1));
    CHECK(f.exec.bind_gemm_bf16_weights(shape2, b2, err) == HM_AUDIO_OK);
    CHECK(f.exec.is_gemm_bf16_weight_bound(b2));
    const uint64_t syncs_after_bind = f.fake.syncs.size();
    CHECK(syncs_after_bind == 2u);
    for (const auto &s : f.fake.syncs) {
        CHECK(s.dir == DmaDirection::ToDevice && s.offset == 0 && s.size == l2.b_elements * 2ull);
    }
    // Idempotent rebound weight does not sync again; bad weight BO/size rejected.
    CHECK(f.exec.bind_gemm_bf16_weights(shape2, b1, err) == HM_AUDIO_OK);
    CHECK(f.fake.syncs.size() == syncs_after_bind);
    CHECK(f.exec.bind_gemm_bf16_weights(shape2, a2, err) == HM_AUDIO_ERR_INVALID);
    uint64_t b_wrong = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 4, l2.b_elements * 2ull + 2ull,
                                  KernelBoFlag::HostOnly, b_wrong, err) == HM_AUDIO_OK);
    CHECK(f.exec.bind_gemm_bf16_weights(shape2, b_wrong, err) == HM_AUDIO_ERR_INVALID);

    // Switches: raw little-endian uint32_t[] packed into cacheable arg1 BO, synced once.
    const uint8_t sw_bytes[8] = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    CHECK(f.exec.prepare_gemm_bf16_switches(shape2, sw_bytes, sizeof(sw_bytes), err) ==
          HM_AUDIO_OK);
    CHECK(f.fake.syncs.size() == syncs_after_bind + 1u);
    CHECK(f.fake.syncs.back().dir == DmaDirection::ToDevice &&
          f.fake.syncs.back().size == sizeof(sw_bytes));
    // Find the cacheable instr BO via future launch; verify flags in fake.
    // Prepare shape4 switches from a file (different M shape, separate switches).
    char sw_tmpl[] = "/tmp/hm_xdna_sw4_XXXXXX";
    const int sw_fd = ::mkstemp(sw_tmpl);
    CHECK(sw_fd >= 0);
    CHECK(::write(sw_fd, sw_bytes, sizeof(sw_bytes)) == ssize_t(sizeof(sw_bytes)));
    CHECK(::close(sw_fd) == 0);
    CHECK(f.exec.prepare_gemm_bf16_switches_from_file(shape4, sw_tmpl, err) == HM_AUDIO_OK);
    CHECK(::unlink(sw_tmpl) == 0);

    // Pack activation bits into A BO (4s shape M_pad 64).
    std::vector<uint16_t> src(5u * 7u);
    for (size_t i = 0; i < src.size(); ++i) src[i] = uint16_t(0x400u + i);
    CHECK(f.exec.pack_gemm_bf16_activation_into_bo(shape4, a4, src.data(), 5, 7, err) ==
          HM_AUDIO_OK);
    CHECK(f.fake.memory[a4].size() == l4.a_elements * 2ull);
    size_t nonzero_a = 0;
    for (size_t i = 0; i < f.fake.memory[a4].size(); i += 2) {
        const uint16_t v = uint16_t(f.fake.memory[a4][i]) |
                           (uint16_t(f.fake.memory[a4][i + 1]) << 8);
        if (v != 0) ++nonzero_a;
    }
    CHECK(nonzero_a == src.size());

    // Execute 4s shape with b1; only A ToDevice and C FromDevice are per-call.
    const BucketSelection b4 = [&]() {
        BucketSelection s;
        CHECK(select_bucket(401, 400, 20, s, err));
        return s;
    }();
    CHECK(b4.bucket.duration_s == 4u);
    f.fake.syncs.clear();
    f.fake.invocations.clear();
    f.fake.abis.clear();
    CHECK(f.exec.execute_gemm_bf16(shape4, b1, a4, c4, encoder_request(b4), err) == HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == 1);
    CHECK(f.fake.syncs.size() == 2u);
    CHECK(f.fake.syncs[0].bo == a4 && f.fake.syncs[0].dir == DmaDirection::ToDevice &&
          f.fake.syncs[0].size == l4.a_elements * 2ull);
    CHECK(f.fake.syncs[1].bo == c4 && f.fake.syncs[1].dir == DmaDirection::FromDevice &&
          f.fake.syncs[1].size == l4.c_elements * 2ull);
    CHECK(f.fake.invocations.size() == 1u);
    const KernelInvocation &inv = f.fake.invocations[0];
    CHECK(inv.scalars.size() == 2u && inv.scalars[0].value == 3u && inv.scalars[1].value == 2u);
    CHECK(inv.buffers.size() == 4u);
    uint64_t instr_bo = 0;
    for (const auto &b : inv.buffers) {
        if (b.index == 1) instr_bo = b.bo_handle;
        if (b.index == 3) CHECK(b.bo_handle == a4);
        if (b.index == 4) CHECK(b.bo_handle == b1);
        if (b.index == 5) CHECK(b.bo_handle == c4);
    }
    CHECK(instr_bo != 0);
    CHECK(f.fake.bos[instr_bo].flag == KernelBoFlag::Cacheable &&
          f.fake.bos[instr_bo].arg_index == 1 && f.fake.bos[instr_bo].size == sizeof(sw_bytes));
    CHECK(validate_cohere_gemm_kernel_abi(f.fake.abis[0], err));

    // Execute 2s shape (M=32) with the same shared weight b1: no weight re-sync.
    const BucketSelection b2s = [&]() {
        BucketSelection s;
        CHECK(select_bucket(120, 119, 4, s, err));
        return s;
    }();
    CHECK(b2s.bucket.duration_s == 2u);
    std::vector<uint16_t> src2(3u * 4u, 0x1234u);
    CHECK(f.exec.pack_gemm_bf16_activation_into_bo(shape2, a2, src2.data(), 3, 4, err) ==
          HM_AUDIO_OK);
    f.fake.syncs.clear();
    f.fake.invocations.clear();
    const uint64_t sync_before = f.fake.syncs.size();
    CHECK(f.exec.execute_gemm_bf16(shape2, b1, a2, c2, encoder_request(b2s), err) == HM_AUDIO_OK);
    CHECK(f.fake.syncs.size() == sync_before + 2u);
    CHECK(f.fake.syncs[0].bo == a2 && f.fake.syncs[1].bo == c2);
    CHECK(f.fake.launch_calls == 2);
    // Second weight b2 selected explicitly for same shape.
    CHECK(f.exec.execute_gemm_bf16(shape2, b2, a2, c2, encoder_request(b2s), err) == HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == 3);
    CHECK(f.fake.invocations.back().buffers.size() == 4u);
    CHECK(f.fake.invocations.back().buffers[2].bo_handle == b2);

    // Wrong weight handle / shape kind request rejected before launch.
    CHECK(f.exec.execute_gemm_bf16(shape2, 999999, a2, c2, encoder_request(b2s), err) ==
          HM_AUDIO_ERR_BACKEND);
    CHECK(f.exec.execute_gemm_bf16(shape2, b1, a2, c2, decoder_request(b4, 8), err) ==
          HM_AUDIO_ERR_INVALID);
    BucketSelection b4_for_slot1 = b4;
    CHECK(f.exec.execute_gemm_bf16(shape2, b1, a2, c2, encoder_request(b4_for_slot1), err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.fake.launch_calls == 3);

    // Readback: place a packed C pattern into c2, unpack only valid 2x3 footprint.
    GemmBf16Layout d2;
    CHECK(make_gemm_bf16_layout(GemmBf16LayoutKind::Encoder, 8, 32, 64, 256, d2, err));
    std::vector<uint16_t> packed_c(size_t(d2.c_elements), 0xdeadu);
    for (uint32_t m = 0; m < 2; ++m) {
        for (uint32_t n = 0; n < 3; ++n) {
            uint64_t ci = 0;
            CHECK(gemm_bf16_c_index(d2, m, n, ci, err));
            packed_c[size_t(ci)] = uint16_t(0x700u + m * 3u + n);
        }
    }
    std::vector<uint8_t> raw_c(packed_c.size() * 2u);
    std::memcpy(raw_c.data(), packed_c.data(), raw_c.size());
    CHECK(f.exec.write_bo_range(c2, 0, raw_c.data(), raw_c.size(), err) == HM_AUDIO_OK);
    std::vector<uint16_t> out;
    CHECK(f.exec.read_gemm_bf16_output_from_bo(shape2, c2, 2, 3, out, err) == HM_AUDIO_OK);
    CHECK(out.size() == 6u);
    for (uint32_t m = 0; m < 2; ++m) {
        for (uint32_t n = 0; n < 3; ++n) {
            CHECK(out[m * 3u + n] == uint16_t(0x700u + m * 3u + n));
        }
    }
    CHECK(f.exec.read_gemm_bf16_output_from_bo(shape2, c2, 33, 3, out, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.read_gemm_bf16_output_from_bo(shape2, a2, 2, 3, out, err) ==
          HM_AUDIO_ERR_INVALID);

    // Replacing switches destroys the old cacheable BO; release shape removes it.
    CHECK(f.exec.prepare_gemm_bf16_switches(shape4, sw_bytes, sizeof(sw_bytes), err) ==
          HM_AUDIO_OK);
    CHECK(f.exec.release_gemm_bf16_shape(shape4, err) == HM_AUDIO_OK);
    CHECK(f.exec.execute_gemm_bf16(shape4, b1, a4, c4, encoder_request(b4), err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.release_gemm_bf16_shape(shape4, err) == HM_AUDIO_ERR_INVALID);
    // Weight BOs survive shape release and can release explicitly afterwards (unbinds).
    CHECK(f.exec.release_gemm_bf16_shape(shape2, err) == HM_AUDIO_OK);
    CHECK(f.exec.release_bo(b2, err) == HM_AUDIO_OK);
    CHECK(!f.exec.is_gemm_bf16_weight_bound(b2));
    CHECK(f.exec.release_bo(b1, err) == HM_AUDIO_OK);
    CHECK(!f.exec.is_gemm_bf16_weight_bound(b1));
}

void test_decoder_gemm_path() {
    std::string err;
    Fixture f;
    CHECK(setup(f, err));
    CHECK(f.exec.install_gemm_bf16_abi(XrtKernelSlot::DecoderVerify, err) == HM_AUDIO_OK);
    GemmBf16ShapeSpec dec;
    dec.kind = GemmBf16LayoutKind::DecOne;
    dec.cols = 4;
    dec.m_padded = 8;
    dec.k_padded = 64;
    dec.n_padded = 512;
    uint32_t shape = 0;
    CHECK(f.exec.register_gemm_bf16_shape(dec, XrtKernelSlot::DecoderVerify, shape, err) ==
          HM_AUDIO_OK);
    GemmBf16Layout layout;
    CHECK(make_gemm_bf16_layout(dec, layout, err));
    uint64_t a = 0, b = 0, c = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::DecoderVerify, 3, layout.a_elements * 2ull,
                                  KernelBoFlag::HostOnly, a, err) == HM_AUDIO_OK);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::DecoderVerify, 4, layout.b_elements * 2ull,
                                  KernelBoFlag::HostOnly, b, err) == HM_AUDIO_OK);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::DecoderVerify, 5, layout.c_elements * 2ull,
                                  KernelBoFlag::HostOnly, c, err) == HM_AUDIO_OK);
    CHECK(f.exec.bind_gemm_bf16_weights(shape, b, err) == HM_AUDIO_OK);
    const uint8_t sw[4] = {1, 2, 3, 4};
    CHECK(f.exec.prepare_gemm_bf16_switches(shape, sw, sizeof(sw), err) == HM_AUDIO_OK);
    std::vector<uint16_t> src(8u * 4u, 0x2222u);
    CHECK(f.exec.pack_gemm_bf16_activation_into_bo(shape, a, src.data(), 8, 4, err) ==
          HM_AUDIO_OK);
    BucketSelection bucket;
    CHECK(select_bucket(401, 400, 20, bucket, err));
    f.fake.syncs.clear();
    CHECK(f.exec.execute_gemm_bf16(shape, b, a, c, decoder_request(bucket, 8), err) ==
          HM_AUDIO_OK);
    CHECK(f.fake.syncs.size() == 2u);
    CHECK(f.fake.syncs[0].bo == a && f.fake.syncs[0].dir == DmaDirection::ToDevice);
    CHECK(f.fake.syncs[1].bo == c && f.fake.syncs[1].dir == DmaDirection::FromDevice);
    CHECK(f.fake.launch_calls == 1);
    CHECK(f.fake.invocations[0].scalars[1].value == 1u);
    CHECK(f.exec.execute_gemm_bf16(shape, b, a, c, decoder_request(bucket, 9), err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.fake.launch_calls == 1);
}

} // namespace

int main() {
    test_abi_contract();
    test_bucket_m_pad_and_layouts();
    test_layout_indices();
    test_pack_unpack_and_zero_padding();
    test_switches_packing();
    test_invocation_builder();
    test_manifest_shape_validators();
    test_executor_binding_execute_and_sharing();
    test_decoder_gemm_path();
    std::printf("xdna2_gemm_binding: ok\n");
    return 0;
}
