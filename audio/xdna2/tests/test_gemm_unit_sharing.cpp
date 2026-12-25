#include "bucket_plan.hpp"
#include "execution_policy.hpp"
#include "runtime.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
};

uint64_t fake_now(void *user) { return static_cast<FakeClock *>(user)->now_ns; }
bool fake_sleep(uint64_t delay, void *user) {
    auto *c = static_cast<FakeClock *>(user);
    c->sleeps.push_back(delay);
    c->now_ns += delay;
    return true;
}

struct SharedUnitFake : XrtHostApi {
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
    std::vector<SyncCall> syncs;
    std::vector<KernelInvocation> invocations;
    std::vector<KernelAbi> abis;
    std::vector<uint32_t> launched_units;
    uint64_t next_id = 1;
    uint64_t next_run = 1000;
    int init_calls = 0;
    int shutdown_calls = 0;
    int load_calls = 0;
    int unload_calls = 0;
    int create_calls = 0;
    int destroy_calls = 0;
    int write_calls = 0;
    int launch_calls = 0;
    int load_fail_call = 0;
    uint32_t partition_cols = 0;
    uint32_t arg_count = 6;
    bool arg_metadata_known = true;
    bool fail_launch = false;

    hm_audio_status_t initialize_device(uint32_t device_index, std::string &err) override {
        (void)device_index;
        ++init_calls;
        err.clear();
        return HM_AUDIO_OK;
    }
    void shutdown_device() override { ++shutdown_calls; }

    hm_audio_status_t load_unit(const std::string &xclbin_path, const std::string &switches_path,
                                const std::string &kernel_name_hint, uint64_t &out_unit,
                                HostUnitInfo &out_info, std::string &err) override {
        (void)xclbin_path;
        (void)switches_path;
        (void)kernel_name_hint;
        ++load_calls;
        if (load_fail_call > 0 && load_calls == load_fail_call) {
            err = "injected XRT unit load failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        const uint64_t id = next_id++;
        Unit u;
        u.info.kernel_name = kMlirAieKernelName;
        u.info.arg_count = arg_count;
        u.info.arg_metadata_known = arg_metadata_known;
        if (arg_metadata_known) {
            u.info.arg_is_buffer = {false, true, false, true, true, true};
            if (arg_count != 6) {
                u.info.arg_is_buffer.resize(arg_count, false);
            }
        }
        u.info.partition_cols = partition_cols;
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
        ++write_calls;
        err.clear();
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t bo, DmaDirection dir, uint64_t offset, uint64_t size,
                              std::string &err) override {
        const auto it = bos.find(bo);
        if (it == bos.end() || !validate_bo_range(it->second.size, offset, size, err)) {
            if (err.empty()) err = "fake sync_bo invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        syncs.push_back(SyncCall{bo, dir, offset, size});
        err.clear();
        return HM_AUDIO_OK;
    }
    void destroy_bo(uint64_t bo) override {
        ++destroy_calls;
        bos.erase(bo);
    }
    hm_audio_status_t launch(uint64_t unit, const KernelAbi &abi,
                             const KernelInvocation &invocation, uint64_t &out_run,
                             std::string &err) override {
        ++launch_calls;
        if (fail_launch) {
            err = "injected launch failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        std::vector<BoSize> sizes;
        for (const auto &[id, b] : bos) sizes.push_back(BoSize{id, b.size});
        if (!validate_kernel_invocation(abi, invocation, sizes, err)) return HM_AUDIO_ERR_INVALID;
        abis.push_back(abi);
        invocations.push_back(invocation);
        launched_units.push_back(uint32_t(unit));
        out_run = next_run++;
        err.clear();
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        (void)run;
        (void)timeout_ms;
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

std::string sha(char c) { return std::string(64, c); }

AotManifest make_manifest(bool shared_encoder, bool same_path_different_digest = false) {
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
        m.buckets[i].xclbin.rel_path =
            shared_encoder ? "xclbins/enc_shared.xclbin"
                           : "xclbins/enc_" + std::to_string(durs[i]) + "s.xclbin";
        m.buckets[i].xclbin.sha256 =
            (same_path_different_digest && i == 5) ? sha('f') : sha('a');
        m.buckets[i].switches.rel_path =
            "xclbins/sw_" + std::to_string(durs[i]) + "s.switches";
        m.buckets[i].switches.sha256 = sha('c');
    }
    m.dec_one_xclbin.rel_path = "xclbins/dec_one.xclbin";
    m.dec_one_xclbin.sha256 = sha('b');
    m.dec_one_switches.rel_path = "xclbins/dec_one.switches";
    m.dec_one_switches.sha256 = sha('d');
    return m;
}

BucketSelection selection_for(uint32_t bucket_index) {
    const auto &spec = bucket_table()[bucket_index];
    BucketSelection s;
    s.bucket = spec;
    s.input_frames = spec.mel_frames_cap;
    s.valid_frames = spec.mel_frames_cap - 1u;
    s.valid_enc_frames = subsample_enc_frames(s.valid_frames);
    return s;
}

OperationBudgetRequest encoder_req(uint32_t bucket_index) {
    OperationBudgetRequest r;
    r.kind = OperationKind::EncoderBucket;
    r.bucket = selection_for(bucket_index);
    return r;
}

OperationBudgetRequest decoder_req() {
    OperationBudgetRequest r;
    r.kind = OperationKind::DecoderVerify;
    r.batch_size = 8;
    r.verify_k = 4;
    r.cross_kv_bytes = bucket_table()[2].cross_kv_bytes;
    r.self_kv_bytes = 8ull * kSelfKvBytesPerToken;
    return r;
}

GemmBf16ShapeSpec enc_spec(uint32_t cols, uint32_t bucket_index, uint32_t k, uint32_t n) {
    GemmBf16ShapeSpec s;
    s.kind = GemmBf16LayoutKind::Encoder;
    s.cols = cols;
    s.k_padded = k;
    s.n_padded = n;
    std::string err;
    CHECK(encoder_bucket_m_padded(cols, bucket_index, s.m_padded, err));
    return s;
}

struct Fixture {
    SharedUnitFake fake;
    FakeClock clock;
    XrtAotExecutor exec;
};

bool configure_and_init(Fixture &f, const AotManifest &m, uint64_t max_single, uint64_t max_total,
                        std::string &err) {
    f.exec.set_host_api(&f.fake);
    XrtExecutionConfig cfg;
    ExecutionClock c;
    c.now_ns = fake_now;
    c.sleep_ns = fake_sleep;
    c.user = &f.clock;
    cfg.clock = c;
    cfg.max_single_bo_bytes = max_single;
    cfg.max_total_bo_bytes = max_total;
    if (f.exec.configure(cfg, err) != HM_AUDIO_OK) return false;
    return f.exec.initialize("/fake/aot", m, err) == HM_AUDIO_OK;
}

uint32_t install_abi(Fixture &f, XrtKernelSlot slot) {
    std::string err;
    CHECK(f.exec.install_gemm_bf16_abi(slot, err) == HM_AUDIO_OK);
    return uint32_t(slot);
}

void test_digest_and_identity_precheck() {
    std::string err;
    {
        Fixture f;
        AotManifest m = make_manifest(true);
        CHECK(configure_and_init(f, m, 1024 * 1024, 4 * 1024 * 1024, err));
        CHECK(f.fake.load_calls == 2); // shared encoder xclbin + dec_one
        f.exec.shutdown();
        CHECK(f.fake.unload_calls == 2);
        CHECK(f.fake.shutdown_calls == 1);
    }
    {
        Fixture f;
        AotManifest m = make_manifest(true, true); // same path, bucket 5 conflicting digest
        CHECK(!configure_and_init(f, m, 1024 * 1024, 4 * 1024 * 1024, err));
        CHECK(err.find("conflicting SHA-256") != std::string::npos);
        CHECK(f.fake.init_calls == 0);
        CHECK(f.fake.load_calls == 0);
        CHECK(f.fake.unload_calls == 0);
        CHECK(!f.exec.is_ready());
    }
    {
        Fixture f;
        AotManifest m = make_manifest(true);
        m.buckets[2].xclbin.sha256 = "not-a-sha";
        CHECK(!configure_and_init(f, m, 1024 * 1024, 4 * 1024 * 1024, err));
        CHECK(err.find("invalid SHA-256") != std::string::npos);
        CHECK(f.fake.init_calls == 0);
        CHECK(f.fake.load_calls == 0);
    }
    {
        Fixture f;
        AotManifest m = make_manifest(true);
        m.buckets[1].switches.sha256 = "xyz";
        CHECK(!configure_and_init(f, m, 1024 * 1024, 4 * 1024 * 1024, err));
        CHECK(err.find("invalid SHA-256") != std::string::npos);
        CHECK(f.fake.load_calls == 0);
    }
    {
        Fixture f;
        AotManifest m = make_manifest(true);
        // Same xclbin path and digest used for encoder 8-col and dec_one 4-col must fail.
        m.dec_one_xclbin = m.buckets[0].xclbin;
        CHECK(!configure_and_init(f, m, 1024 * 1024, 4 * 1024 * 1024, err));
        CHECK(err.find("incompatible column configurations") != std::string::npos);
        CHECK(f.fake.load_calls == 0);
    }
    {
        Fixture f;
        AotManifest m = make_manifest(true);
        // Same path/digest across encoder buckets is reused, but dec_one remains separate.
        CHECK(configure_and_init(f, m, 1024 * 1024, 4 * 1024 * 1024, err));
        CHECK(f.fake.load_calls == 2);
        f.exec.shutdown();
        CHECK(f.fake.unload_calls == 2); // unique unit handles only
    }
}

void test_shared_six_buckets_memory_and_lifetime() {
    std::string err;
    Fixture f;
    const uint64_t max_single = 300000;
    const uint64_t max_total = 1100000;
    CHECK(configure_and_init(f, make_manifest(true), max_single, max_total, err));
    CHECK(f.fake.load_calls == 2);

    const uint32_t k = 256, n = 256;
    std::array<uint32_t, 6> shape_ids{};
    std::array<GemmBf16Layout, 6> layouts{};
    for (uint32_t i = 0; i < 6; ++i) {
        install_abi(f, XrtKernelSlot(i));
        const GemmBf16ShapeSpec spec = enc_spec(8, i, k, n);
        CHECK(f.exec.register_gemm_bf16_shape(spec, XrtKernelSlot(i), shape_ids[i], err) ==
              HM_AUDIO_OK);
        CHECK(make_gemm_bf16_layout(spec, layouts[i], err));
    }
    const GemmBf16Layout &l0 = layouts[0];
    uint64_t b = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder1s, kCohereGemmArgB, l0.b_elements * 2ull,
                                  KernelBoFlag::HostOnly, b, err) == HM_AUDIO_OK);
    CHECK(f.exec.bind_gemm_bf16_weights(shape_ids[0], b, err) == HM_AUDIO_OK);
    CHECK(f.fake.syncs.size() == 1u && f.fake.syncs[0].bo == b);

    // One A/C allocation pair per unique M_pad, reused by 1s/2s (both M_pad=32).
    std::array<uint64_t, 6> a{};
    std::array<uint64_t, 6> c{};
    uint64_t a32 = 0, c32 = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder1s, kCohereGemmArgA,
                                  layouts[0].a_elements * 2ull, KernelBoFlag::HostOnly, a32,
                                  err) == HM_AUDIO_OK);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder1s, kCohereGemmArgC,
                                  layouts[0].c_elements * 2ull, KernelBoFlag::HostOnly, c32,
                                  err) == HM_AUDIO_OK);
    a[0] = a32;
    c[0] = c32;
    a[1] = a32;
    c[1] = c32;
    for (uint32_t i = 2; i < 6; ++i) {
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot(i), kCohereGemmArgA, layouts[i].a_elements * 2ull,
                                      KernelBoFlag::HostOnly, a[i], err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot(i), kCohereGemmArgC, layouts[i].c_elements * 2ull,
                                      KernelBoFlag::HostOnly, c[i], err) == HM_AUDIO_OK);
    }
    // Six per-shape switch BOs are required even when the unit is shared.
    const uint8_t sw[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (uint32_t i = 0; i < 6; ++i) {
        CHECK(f.exec.prepare_gemm_bf16_switches(shape_ids[i], sw, sizeof(sw), err) ==
              HM_AUDIO_OK);
    }
    uint64_t instr0 = 0;
    CHECK(f.fake.launch_calls == 0);
    for (uint32_t i = 0; i < 6; ++i) {
        f.fake.syncs.clear();
        std::vector<uint16_t> act(4u * 8u, 0x1000u + i);
        CHECK(f.exec.pack_gemm_bf16_activation_into_bo(shape_ids[i], a[i], act.data(), 4, 8,
                                                       err) == HM_AUDIO_OK);
        CHECK(f.exec.execute_gemm_bf16(shape_ids[i], b, a[i], c[i], encoder_req(i), err) ==
              HM_AUDIO_OK);
        CHECK(f.fake.syncs.size() == 2u);
        CHECK(f.fake.syncs[0].bo == a[i] && f.fake.syncs[0].dir == DmaDirection::ToDevice);
        CHECK(f.fake.syncs[1].bo == c[i] && f.fake.syncs[1].dir == DmaDirection::FromDevice);
        CHECK(f.fake.invocations.back().buffers[2].index == kCohereGemmArgB);
        CHECK(f.fake.invocations.back().buffers[2].bo_handle == b);
        if (i == 0) {
            instr0 = f.fake.invocations.back().buffers[0].bo_handle;
        }
        std::vector<uint16_t> packed_c(size_t(layouts[i].c_elements), 0xdead);
        std::vector<uint8_t> raw(packed_c.size() * 2u);
        std::memcpy(raw.data(), packed_c.data(), raw.size());
        CHECK(f.exec.write_bo_range(c[i], 0, raw.data(), raw.size(), err) == HM_AUDIO_OK);
    }
    CHECK(f.fake.launch_calls == 6);
    CHECK(f.fake.syncs.size() == 2u);
    CHECK(f.fake.bos[b].arg_index == kCohereGemmArgB);
    CHECK(f.fake.bos[b].size == 131072u);
    // Only one arg4 B BO was created across all six buckets; shared unit avoided 6x replication.
    size_t arg4_bos = 0;
    for (const auto &[id, bo] : f.fake.bos) {
        (void)id;
        if (bo.arg_index == kCohereGemmArgB) ++arg4_bos;
    }
    CHECK(arg4_bos == 1u);
    CHECK(instr0 != 0);

    // Lifetime: active switch BO cannot be released; releasing shape keeps shared weight and unit.
    CHECK(f.exec.release_bo(instr0, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.release_gemm_bf16_shape(shape_ids[0], err) == HM_AUDIO_OK);
    CHECK(f.exec.is_gemm_bf16_weight_bound(b));
    CHECK(f.exec.release_bo(instr0, err) == HM_AUDIO_ERR_INVALID); // already destroyed by shape
    f.fake.syncs.clear();
    CHECK(f.exec.execute_gemm_bf16(shape_ids[1], b, a[1], c[1], encoder_req(1), err) ==
          HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == 7);
    CHECK(f.exec.release_gemm_bf16_shape(shape_ids[1], err) == HM_AUDIO_OK);
    // Releasing bound weight unbinds it and removes it from the cap accounting.
    CHECK(f.exec.release_bo(b, err) == HM_AUDIO_OK);
    CHECK(!f.exec.is_gemm_bf16_weight_bound(b));
    CHECK(f.exec.execute_gemm_bf16(shape_ids[2], b, a[2], c[2], encoder_req(2), err) ==
          HM_AUDIO_ERR_BACKEND);

    // Shutdown destroys every remaining BO once and unloads each unique unit once.
    const int destroys_before = f.fake.destroy_calls;
    const size_t remaining_bo = f.fake.bos.size();
    f.exec.shutdown();
    CHECK(f.fake.destroy_calls == destroys_before + int(remaining_bo));
    CHECK(f.fake.unload_calls == 2);
    CHECK(f.fake.shutdown_calls == 1);
}

void test_different_unit_rejects_cross_slot_readiness() {
    std::string err;
    {
        Fixture f;
        CHECK(configure_and_init(f, make_manifest(false), 1024 * 1024, 8 * 1024 * 1024, err));
        CHECK(f.fake.load_calls == 7); // no sharing: six distinct encoder units + dec
        install_abi(f, XrtKernelSlot::Encoder1s);
        install_abi(f, XrtKernelSlot::Encoder2s);
        uint32_t s0 = 0, s1 = 0;
        const GemmBf16ShapeSpec spec0 = enc_spec(8, 0, 64, 256);
        const GemmBf16ShapeSpec spec1 = enc_spec(8, 1, 64, 256);
        CHECK(f.exec.register_gemm_bf16_shape(spec0, XrtKernelSlot::Encoder1s, s0, err) ==
              HM_AUDIO_OK);
        CHECK(f.exec.register_gemm_bf16_shape(spec1, XrtKernelSlot::Encoder2s, s1, err) ==
              HM_AUDIO_OK);
        GemmBf16Layout l0, l1;
        CHECK(make_gemm_bf16_layout(spec0, l0, err));
        CHECK(make_gemm_bf16_layout(spec1, l1, err));
        uint64_t b = 0, a0 = 0, c0 = 0, a1 = 0, c1 = 0;
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder1s, 4, l0.b_elements * 2ull,
                                      KernelBoFlag::HostOnly, b, err) == HM_AUDIO_OK);
        CHECK(f.exec.bind_gemm_bf16_weights(s0, b, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder1s, 3, l0.a_elements * 2ull,
                                      KernelBoFlag::HostOnly, a0, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder1s, 5, l0.c_elements * 2ull,
                                      KernelBoFlag::HostOnly, c0, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 3, l1.a_elements * 2ull,
                                      KernelBoFlag::HostOnly, a1, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 5, l1.c_elements * 2ull,
                                      KernelBoFlag::HostOnly, c1, err) == HM_AUDIO_OK);
        const uint8_t sw[4] = {1, 2, 3, 4};
        CHECK(f.exec.prepare_gemm_bf16_switches(s0, sw, sizeof(sw), err) == HM_AUDIO_OK);
        CHECK(f.exec.prepare_gemm_bf16_switches(s1, sw, sizeof(sw), err) == HM_AUDIO_OK);
        CHECK(f.exec.execute_gemm_bf16(s0, b, a0, c0, encoder_req(0), err) == HM_AUDIO_OK);
        CHECK(f.fake.launch_calls == 1);
        // Missing cross-slot unit sharing must reject readiness/execution.
        const int launches = f.fake.launch_calls;
        CHECK(f.exec.execute_gemm_bf16(s1, b, a1, c1, encoder_req(1), err) ==
              HM_AUDIO_ERR_INVALID);
        CHECK(err.find("layout/unit") != std::string::npos);
        CHECK(f.fake.launch_calls == launches);
    }
    {
        // Same digest but different path must not silently merge units.
        Fixture f;
        AotManifest m = make_manifest(false);
        m.buckets[0].xclbin.rel_path = "xclbins/a.xclbin";
        m.buckets[0].xclbin.sha256 = sha('e');
        m.buckets[1].xclbin.rel_path = "xclbins/b.xclbin";
        m.buckets[1].xclbin.sha256 = sha('e');
        CHECK(configure_and_init(f, m, 1024 * 1024, 8 * 1024 * 1024, err));
        CHECK(f.fake.load_calls == 7);
    }
}

void test_aliasing_and_failure_paths() {
    std::string err;
    {
        Fixture f;
        CHECK(configure_and_init(f, make_manifest(true), 1024 * 1024, 4 * 1024 * 1024, err));
        install_abi(f, XrtKernelSlot::Encoder1s);
        uint32_t same_size_a = 0, same_size_b = 0;
        const GemmBf16ShapeSpec spec_a = enc_spec(8, 0, 256, 256);
        const GemmBf16ShapeSpec spec_b = enc_spec(8, 0, 128, 512); // same B bytes, different K/N
        CHECK(f.exec.register_gemm_bf16_shape(spec_a, XrtKernelSlot::Encoder1s, same_size_a, err) ==
              HM_AUDIO_OK);
        CHECK(f.exec.register_gemm_bf16_shape(spec_b, XrtKernelSlot::Encoder1s, same_size_b, err) ==
              HM_AUDIO_OK);
        GemmBf16Layout la, lb;
        CHECK(make_gemm_bf16_layout(spec_a, la, err));
        CHECK(make_gemm_bf16_layout(spec_b, lb, err));
        CHECK(la.b_elements == lb.b_elements);
        uint64_t b = 0;
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder1s, 4, la.b_elements * 2ull,
                                      KernelBoFlag::HostOnly, b, err) == HM_AUDIO_OK);
        CHECK(f.exec.bind_gemm_bf16_weights(same_size_a, b, err) == HM_AUDIO_OK);
        // Same size does not make a different B layout aliasable.
        CHECK(f.exec.bind_gemm_bf16_weights(same_size_b, b, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.exec.is_gemm_bf16_weight_bound(b));
        CHECK(f.exec.release_gemm_bf16_shape(same_size_b, err) == HM_AUDIO_OK);
        // Bound weight remains after source shape release, but cannot be rebound to a new shape.
        CHECK(f.exec.release_gemm_bf16_shape(same_size_a, err) == HM_AUDIO_OK);
        CHECK(f.exec.is_gemm_bf16_weight_bound(b));
        uint32_t third = 0;
        CHECK(f.exec.register_gemm_bf16_shape(spec_b, XrtKernelSlot::Encoder1s, third, err) ==
              HM_AUDIO_OK);
        CHECK(f.exec.bind_gemm_bf16_weights(third, b, err) == HM_AUDIO_ERR_INVALID);
    }
    {
        // Failure during the second distinct unit load tears down the first shared unit once.
        Fixture f;
        f.fake.load_fail_call = 2;
        CHECK(!configure_and_init(f, make_manifest(true), 1024 * 1024, 4 * 1024 * 1024, err));
        CHECK(f.fake.init_calls == 1);
        CHECK(f.fake.load_calls == 2);
        CHECK(f.fake.unload_calls == 1);
        CHECK(!f.exec.is_ready());
        f.fake.load_fail_call = 0;
        CHECK(f.exec.initialize("/fake/aot", make_manifest(true), err) == HM_AUDIO_OK);
        CHECK(f.exec.is_ready());
        CHECK(f.fake.load_calls == 4); // second attempt: enc shared + dec
        f.exec.shutdown();
        CHECK(f.fake.unload_calls == 3); // one from failed init + two unique from success
    }
}

void test_dpm0_checked_bindings() {
    std::string err;
    {
        Fixture f;
        f.fake.partition_cols = 2;
        CHECK(configure_and_init(f, make_manifest(true), 1024 * 1024, 4 * 1024 * 1024, err));
        install_abi(f, XrtKernelSlot::Encoder2s);
        install_abi(f, XrtKernelSlot::Encoder4s);
        uint32_t s1 = 0, s2 = 0;
        const GemmBf16ShapeSpec spec1 = enc_spec(2, 1, 64, 256);
        const GemmBf16ShapeSpec spec2 = enc_spec(2, 2, 64, 256);
        CHECK(f.exec.register_gemm_bf16_shape(spec1, XrtKernelSlot::Encoder2s, s1, err) ==
              HM_AUDIO_OK);
        CHECK(f.exec.register_gemm_bf16_shape(spec2, XrtKernelSlot::Encoder4s, s2, err) ==
              HM_AUDIO_OK);
        // Checked DPM0 bindings reject wrong cols or wrong bucket M_pad on the same unit.
        uint32_t bad = 0;
        CHECK(f.exec.register_gemm_bf16_shape(enc_spec(1, 1, 64, 256), XrtKernelSlot::Encoder2s,
                                              bad, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.exec.register_gemm_bf16_shape(enc_spec(8, 1, 64, 256), XrtKernelSlot::Encoder2s,
                                              bad, err) == HM_AUDIO_ERR_INVALID);
        const GemmBf16ShapeSpec wrong_m = enc_spec(2, 2, 64, 256);
        CHECK(f.exec.register_gemm_bf16_shape(wrong_m, XrtKernelSlot::Encoder2s, bad, err) ==
              HM_AUDIO_ERR_INVALID);

        GemmBf16Layout l1, l2;
        CHECK(make_gemm_bf16_layout(spec1, l1, err));
        CHECK(make_gemm_bf16_layout(spec2, l2, err));
        uint64_t b = 0, a1 = 0, c1 = 0, a2 = 0, c2 = 0;
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 4, l1.b_elements * 2ull,
                                      KernelBoFlag::HostOnly, b, err) == HM_AUDIO_OK);
        CHECK(f.exec.bind_gemm_bf16_weights(s1, b, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 3, l1.a_elements * 2ull,
                                      KernelBoFlag::HostOnly, a1, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder2s, 5, l1.c_elements * 2ull,
                                      KernelBoFlag::HostOnly, c1, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder4s, 3, l2.a_elements * 2ull,
                                      KernelBoFlag::HostOnly, a2, err) == HM_AUDIO_OK);
        CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::Encoder4s, 5, l2.c_elements * 2ull,
                                      KernelBoFlag::HostOnly, c2, err) == HM_AUDIO_OK);
        const uint8_t sw[4] = {9, 8, 7, 6};
        CHECK(f.exec.prepare_gemm_bf16_switches(s1, sw, sizeof(sw), err) == HM_AUDIO_OK);
        CHECK(f.exec.prepare_gemm_bf16_switches(s2, sw, sizeof(sw), err) == HM_AUDIO_OK);
        f.fake.syncs.clear();
        CHECK(f.exec.execute_gemm_bf16(s1, b, a1, c1, encoder_req(1), err) == HM_AUDIO_OK);
        const int launches_before = f.fake.launch_calls;
        CHECK(f.exec.execute_gemm_bf16(s2, b, a2, c2, encoder_req(2), err) == HM_AUDIO_OK);
        CHECK(f.fake.launch_calls == launches_before + 1);
        CHECK(f.fake.syncs.size() == 4u); // A/C for each executed M
        // DPM0 same-size alias with different K/N is rejected by binding checks.
        uint32_t alias = 0;
        const GemmBf16ShapeSpec spec_alias = enc_spec(2, 2, 128, 128); // same B bytes 64*256
        CHECK(f.exec.register_gemm_bf16_shape(spec_alias, XrtKernelSlot::Encoder4s, alias, err) ==
              HM_AUDIO_OK);
        CHECK(f.exec.bind_gemm_bf16_weights(alias, b, err) == HM_AUDIO_ERR_INVALID);
    }
    {
        // DPM0 decoder 1-col checked binding and partition metadata rejection.
        Fixture f;
        f.fake.partition_cols = 1;
        CHECK(configure_and_init(f, make_manifest(true), 1024 * 1024, 4 * 1024 * 1024, err));
        install_abi(f, XrtKernelSlot::DecoderVerify);
        GemmBf16ShapeSpec dec;
        dec.kind = GemmBf16LayoutKind::DecOne;
        dec.cols = 1;
        dec.m_padded = 8;
        dec.k_padded = 64;
        dec.n_padded = 256;
        uint32_t shape = 0;
        CHECK(f.exec.register_gemm_bf16_shape(dec, XrtKernelSlot::DecoderVerify, shape, err) ==
              HM_AUDIO_OK);
        GemmBf16ShapeSpec bad = dec;
        bad.cols = 2;
        uint32_t bad_id = 0;
        CHECK(f.exec.register_gemm_bf16_shape(bad, XrtKernelSlot::DecoderVerify, bad_id, err) ==
              HM_AUDIO_ERR_INVALID);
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
        const uint8_t sw[4] = {5, 4, 3, 2};
        CHECK(f.exec.prepare_gemm_bf16_switches(shape, sw, sizeof(sw), err) == HM_AUDIO_OK);
        CHECK(f.exec.execute_gemm_bf16(shape, b, a, c, decoder_req(), err) == HM_AUDIO_OK);
        CHECK(f.fake.launch_calls == 1);
    }
}

} // namespace

int main() {
    test_digest_and_identity_precheck();
    test_shared_six_buckets_memory_and_lifetime();
    test_different_unit_rejects_cross_slot_readiness();
    test_aliasing_and_failure_paths();
    test_dpm0_checked_bindings();
    std::printf("xdna2_gemm_unit_sharing: ok\n");
    return 0;
}
