#include "bucket_plan.hpp"
#include "execution_policy.hpp"
#include "runtime.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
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

struct SharedLog {
    std::vector<std::string> events;
};

struct ClockState {
    uint64_t now_ns = 1000000000ull;
    std::vector<uint64_t> sleeps;
    bool fail_sleep = false;
    SharedLog *log = nullptr;
};

uint64_t fake_clock_now(void *user) {
    auto *s = static_cast<ClockState *>(user);
    return s->now_ns;
}

bool fake_clock_sleep(uint64_t delay_ns, void *user) {
    auto *s = static_cast<ClockState *>(user);
    s->sleeps.push_back(delay_ns);
    if (s->log) s->log->events.push_back("sleep:" + std::to_string(delay_ns));
    if (s->fail_sleep) return false;
    s->now_ns += delay_ns;
    return true;
}

ExecutionClock make_clock(ClockState &state) {
    ExecutionClock c;
    c.now_ns = fake_clock_now;
    c.sleep_ns = fake_clock_sleep;
    c.user = &state;
    return c;
}

class FakeXrtApi final : public XrtHostApi {
public:
    struct Unit {
        HostUnitInfo info;
    };
    struct Bo {
        uint64_t size = 0;
        uint64_t unit = 0;
        uint32_t arg_index = 0;
        bool cacheable = false;
    };
    struct WriteCall {
        uint64_t handle = 0;
        uint64_t offset = 0;
        std::vector<uint8_t> data;
    };

    SharedLog *log = nullptr;
    uint64_t next_id = 1;
    std::unordered_map<uint64_t, Unit> units;
    std::unordered_map<uint64_t, Bo> bos;
    uint64_t next_run = 1000;

    int initialize_calls = 0;
    int shutdown_calls = 0;
    int load_calls = 0;
    int unload_calls = 0;
    int create_bo_calls = 0;
    int write_calls = 0;
    int sync_calls = 0;
    int launch_calls = 0;
    int wait_calls = 0;
    int abort_calls = 0;
    int drain_calls = 0;
    int release_calls = 0;
    int destroy_calls = 0;

    bool unit_metadata_known = false;
    uint32_t unit_arg_count = 0;
    std::vector<bool> unit_arg_is_buffer;
    std::string unit_kernel_name = "MLIR_AIE";

    bool fail_sync_to = false;
    bool fail_sync_from = false;
    bool fail_launch = false;
    bool fail_abort = false;
    HostWaitResult wait_result = HostWaitResult::Completed;
    HostWaitResult drain_result = HostWaitResult::Completed;

    std::vector<DmaTransfer> sync_log;
    std::vector<WriteCall> writes;
    std::vector<KernelAbi> launched_abis;
    std::vector<KernelInvocation> launched_invocations;
    uint32_t last_wait_timeout = 0;
    uint32_t last_drain_timeout = 0;

    hm_audio_status_t initialize_device(uint32_t device_index, std::string &err) override {
        (void)device_index;
        ++initialize_calls;
        if (log) log->events.push_back("initialize_device");
        err.clear();
        return HM_AUDIO_OK;
    }

    void shutdown_device() override {
        ++shutdown_calls;
        if (log) log->events.push_back("shutdown_device");
        units.clear();
        bos.clear();
    }

    hm_audio_status_t load_unit(const std::string &xclbin_path, const std::string &switches_path,
                                const std::string &kernel_name_hint, uint64_t &out_unit,
                                HostUnitInfo &out_info, std::string &err) override {
        (void)xclbin_path;
        (void)switches_path;
        (void)kernel_name_hint;
        ++load_calls;
        const uint64_t id = next_id++;
        Unit u;
        u.info.kernel_name = unit_kernel_name;
        u.info.arg_count = unit_arg_count;
        u.info.arg_metadata_known = unit_metadata_known;
        u.info.arg_is_buffer = unit_metadata_known ? unit_arg_is_buffer : std::vector<bool>{};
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
        ++create_bo_calls;
        if (!units.count(unit) || size == 0) {
            err = "fake create_bo invalid arguments";
            return HM_AUDIO_ERR_INVALID;
        }
        const uint64_t id = next_id++;
        Bo b;
        b.size = size;
        b.unit = unit;
        b.arg_index = arg_index;
        b.cacheable = cacheable;
        bos.emplace(id, b);
        out_bo = id;
        err.clear();
        return HM_AUDIO_OK;
    }

    hm_audio_status_t write_bo(uint64_t bo, uint64_t offset, const void *data, size_t size,
                               std::string &err) override {
        ++write_calls;
        const auto it = bos.find(bo);
        if (it == bos.end() || !data || size == 0 ||
            !validate_bo_range(it->second.size, offset, uint64_t(size), err)) {
            if (err.empty()) err = "fake write_bo invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        WriteCall c;
        c.handle = bo;
        c.offset = offset;
        const auto *p = static_cast<const uint8_t *>(data);
        c.data.assign(p, p + size);
        writes.push_back(std::move(c));
        err.clear();
        return HM_AUDIO_OK;
    }

    hm_audio_status_t sync_bo(uint64_t bo, DmaDirection dir, uint64_t offset, uint64_t size,
                              std::string &err) override {
        ++sync_calls;
        const auto it = bos.find(bo);
        if (it == bos.end() || !validate_bo_range(it->second.size, offset, size, err)) {
            if (err.empty()) err = "fake sync_bo invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        if (dir == DmaDirection::ToDevice && fail_sync_to) {
            err = "fake ToDevice sync failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        if (dir == DmaDirection::FromDevice && fail_sync_from) {
            err = "fake FromDevice sync failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        sync_log.push_back(DmaTransfer{bo, dir, offset, size});
        if (log) {
            log->events.push_back(std::string("sync:") +
                                  (dir == DmaDirection::ToDevice ? "to" : "from"));
        }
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
        if (log) log->events.push_back("launch");
        if (!units.count(unit)) {
            err = "fake launch unknown unit";
            return HM_AUDIO_ERR_INVALID;
        }
        if (fail_launch) {
            err = "fake launch failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        std::vector<BoSize> sizes;
        for (const auto &[id, b] : bos) sizes.push_back(BoSize{id, b.size});
        if (!validate_kernel_invocation(abi, invocation, sizes, err)) {
            return HM_AUDIO_ERR_INVALID;
        }
        launched_abis.push_back(abi);
        launched_invocations.push_back(invocation);
        out_run = next_run++;
        err.clear();
        return HM_AUDIO_OK;
    }

    HostWaitResult wait_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        ++wait_calls;
        (void)run;
        last_wait_timeout = timeout_ms;
        if (log) log->events.push_back("wait");
        if (wait_result == HostWaitResult::Timeout) {
            err = "fake wait timeout";
            return HostWaitResult::Timeout;
        }
        if (wait_result == HostWaitResult::Error) {
            err = "fake kernel error";
            return HostWaitResult::Error;
        }
        err.clear();
        return HostWaitResult::Completed;
    }

    hm_audio_status_t abort_run(uint64_t run, std::string &err) override {
        ++abort_calls;
        (void)run;
        if (log) log->events.push_back("abort");
        if (fail_abort) {
            err = "fake abort failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        err.clear();
        return HM_AUDIO_OK;
    }

    HostWaitResult drain_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        ++drain_calls;
        (void)run;
        last_drain_timeout = timeout_ms;
        if (log) log->events.push_back("drain");
        if (drain_result == HostWaitResult::Timeout) {
            err = "fake drain timeout";
            return HostWaitResult::Timeout;
        }
        if (drain_result == HostWaitResult::Error) {
            err = "fake drain error";
            return HostWaitResult::Error;
        }
        err.clear();
        return HostWaitResult::Completed;
    }

    void release_run(uint64_t run) override {
        ++release_calls;
        (void)run;
        if (log) log->events.push_back("release");
    }
};

AotManifest make_manifest() {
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
            "xclbins/enc_" + std::to_string(durs[i]) + "s.xclbin";
        m.buckets[i].switches.rel_path =
            "xclbins/enc_" + std::to_string(durs[i]) + "s.switches";
    }
    m.dec_one_xclbin.rel_path = "xclbins/dec_one.xclbin";
    m.dec_one_switches.rel_path = "xclbins/dec_one.switches";
    return m;
}

KernelAbi make_encoder_abi() {
    KernelAbi abi;
    abi.kernel_name = "MLIR_AIE";
    abi.args.push_back(KernelArgSpec{0, KernelArgKind::Buffer, "mel", 1024});
    abi.args.push_back(KernelArgSpec{1, KernelArgKind::Buffer, "encoder_weights", 0});
    abi.args.push_back(KernelArgSpec{2, KernelArgKind::ScalarU32, "frames", 0});
    abi.args.push_back(KernelArgSpec{3, KernelArgKind::ScalarU16, "flags", 0});
    abi.args.push_back(KernelArgSpec{4, KernelArgKind::Buffer, "cross_kv_out", 32});
    return abi;
}

KernelAbi make_decoder_abi() {
    KernelAbi abi;
    abi.kernel_name = "MLIR_AIE";
    abi.args.push_back(KernelArgSpec{0, KernelArgKind::Buffer, "tokens_in", 64});
    abi.args.push_back(KernelArgSpec{1, KernelArgKind::Buffer, "decoder_weights", 0});
    abi.args.push_back(KernelArgSpec{2, KernelArgKind::ScalarU32, "batch", 0});
    abi.args.push_back(KernelArgSpec{3, KernelArgKind::ScalarU32, "verify_k", 0});
    abi.args.push_back(KernelArgSpec{4, KernelArgKind::Buffer, "tokens_out", 32});
    return abi;
}

struct ReadyFixture {
    FakeXrtApi fake;
    ClockState clock;
    SharedLog log;
    XrtAotExecutor exec;
    AotManifest manifest;
    std::array<uint64_t, kWeightBoCount> resident_handles{};
    uint64_t ring_handle = 0;
    KernelAbi encoder_abi;
    KernelAbi decoder_abi;
    KernelInvocation encoder_invocation;
    KernelInvocation decoder_invocation;
    BucketSelection bucket4s{};
};

bool setup_ready_fixture(ReadyFixture &f, bool commit_weights, bool install_abis,
                         std::string &err) {
    f.clock.log = &f.log;
    f.fake.log = &f.log;
    f.manifest = make_manifest();
    f.exec.set_host_api(&f.fake);
    XrtExecutionConfig cfg;
    cfg.clock = make_clock(f.clock);
    if (f.exec.configure(cfg, err) != HM_AUDIO_OK) return false;
    if (f.exec.initialize("/fake/aot", f.manifest, err) != HM_AUDIO_OK) return false;
    if (!select_bucket(401, 400, 20, f.bucket4s, err)) return false;

    const auto &plan = f.exec.weight_plan();
    for (size_t i = 0; i < kWeightBoCount; ++i) {
        if (f.exec.allocate_bo(0, 0, plan.bos[i].bo_bytes, true, f.resident_handles[i], err) !=
            HM_AUDIO_OK) {
            return false;
        }
    }
    f.ring_handle = f.resident_handles[size_t(WeightBoId::ActivationKvRing)];
    if (commit_weights) {
        if (f.exec.commit_resident_weights(f.resident_handles, err) != HM_AUDIO_OK) return false;
    }
    f.encoder_abi = make_encoder_abi();
    f.decoder_abi = make_decoder_abi();
    if (install_abis) {
        if (f.exec.install_kernel_abi(XrtKernelSlot::Encoder4s, f.encoder_abi, err) !=
            HM_AUDIO_OK) {
            return false;
        }
        if (f.exec.install_kernel_abi(XrtKernelSlot::DecoderVerify, f.decoder_abi, err) !=
            HM_AUDIO_OK) {
            return false;
        }
    }
    f.encoder_invocation.buffers = {
        KernelBufferBinding{0, f.ring_handle},
        KernelBufferBinding{1, f.resident_handles[size_t(WeightBoId::Encoder)]},
        KernelBufferBinding{4, f.ring_handle},
    };
    f.encoder_invocation.scalars = {
        KernelScalarBinding{2, 401},
        KernelScalarBinding{3, 3},
    };
    f.encoder_invocation.dma.transfers = {
        DmaTransfer{f.ring_handle, DmaDirection::ToDevice, 0, 1024},
        DmaTransfer{f.ring_handle, DmaDirection::FromDevice, 64, 32},
    };
    f.decoder_invocation.buffers = {
        KernelBufferBinding{0, f.ring_handle},
        KernelBufferBinding{1, f.resident_handles[size_t(WeightBoId::DecStep)]},
        KernelBufferBinding{4, f.ring_handle},
    };
    f.decoder_invocation.scalars = {
        KernelScalarBinding{2, 1},
        KernelScalarBinding{3, 8},
    };
    f.decoder_invocation.dma.transfers = {
        DmaTransfer{f.ring_handle, DmaDirection::ToDevice, 0, 64},
        DmaTransfer{f.ring_handle, DmaDirection::FromDevice, 128, 32},
    };
    return true;
}

OperationBudgetRequest encoder_request(const BucketSelection &sel) {
    OperationBudgetRequest req;
    req.kind = OperationKind::EncoderBucket;
    req.bucket = sel;
    req.run_ctc_head = true;
    req.host_dma_bytes = 1024;
    return req;
}

OperationBudgetRequest decoder_request(const BucketSelection &sel) {
    OperationBudgetRequest req;
    req.kind = OperationKind::DecoderVerify;
    req.batch_size = 1;
    req.verify_k = 8;
    req.cross_kv_bytes = sel.bucket.cross_kv_bytes;
    req.self_kv_bytes = 16ull * kSelfKvBytesPerToken;
    req.host_dma_bytes = 64;
    return req;
}

uint32_t expected_timeout_ms(uint64_t bytes, const OperationLimits &limits, double cap_gbs) {
    const double base_ms = double(bytes) / (cap_gbs * 1.0e6);
    const double raw = base_ms * limits.timeout_margin + double(limits.fixed_slack_ms);
    uint32_t ms = uint32_t(std::ceil(raw));
    if (ms < limits.min_timeout_ms) ms = limits.min_timeout_ms;
    return ms;
}

// ---------------------------------------------------------------------------
// 1. Established Cohere encoder 24-layer / decoder 4-layer plan invariants
// ---------------------------------------------------------------------------
void test_cohere_weight_plan() {
    CohereWeightPlan plan;
    std::string err;
    CHECK(build_cohere_weight_plan(true, plan, err));
    CHECK(validate_cohere_weight_plan(plan, err));
    CHECK(plan.includes_ctc_head);
    CHECK(plan.encoder_layers.size() == 24u);
    CHECK(plan.decoder_layers.size() == 4u);
    CHECK(plan.planned_tensor_count == 882u);
    CHECK(plan.resident_weight_bytes == 908090090ull);
    CHECK(plan.bos[0].used_bytes == 715698176ull);
    CHECK(plan.bos[1].used_bytes == 18350080ull);
    CHECK(plan.bos[2].used_bytes == 151025664ull);
    CHECK(plan.bos[3].used_bytes == 23016170ull);
    CHECK(plan.bos[4].used_bytes == 0u);
    CHECK(plan.bos[4].bo_bytes == 256ull * 1024ull * 1024ull);
    for (size_t i = 0; i < kWeightBoCount; ++i) {
        CHECK(plan.bos[i].bo_bytes == ((plan.bos[i].used_bytes + 65535ull) & ~65535ull) ||
              (plan.bos[i].used_bytes == 0 && plan.bos[i].bo_bytes == 0) ||
              i == size_t(WeightBoId::ActivationKvRing));
    }
    CHECK(plan.arena.max_mel_bytes == 896256ull);
    CHECK(plan.arena.max_cross_kv_bytes == 7176192ull);
    CHECK(plan.arena.self_kv_bytes_per_token == 8192ull);
    CHECK(plan.pre_encode.size() == 12u);
    CHECK(plan.pre_encode.front().name == "encoder.pre_encode.conv.0.weight");
    CHECK(plan.pre_encode.front().bytes == 4608ull);
    CHECK(plan.encoder_final_norm.size() == 1u);
    CHECK(plan.encoder_final_norm[0].bo_offset + 1536ull == 715698176ull);
    CHECK(plan.decoder_bridge_once.size() == 1u);
    CHECK(plan.decoder_bridge_once[0].bo_offset == 0ull);
    CHECK(plan.decoder_bridge_once[0].bytes == 1572864ull);
    CHECK(plan.decoder_layers[0].cross_kv_once.tensors.size() == 2u);
    CHECK(plan.decoder_layers[3].cross_kv_once.tensors.back().bo_offset + 2097152ull ==
          18350080ull);
    CHECK(plan.decoder_final_norm[0].bo_offset + 2048ull == 151025664ull);
    CHECK(plan.decoder_layers[0].norms.tensors.size() == 7u);
    CHECK(plan.aux_ctc_head.size() == 2u);
    CHECK(plan.aux_ctc_head[1].bo_offset + 29930ull == 23016170ull);

    // Compare against plan_weight_bos exact BO layout.
    WeightAuditSummary summary;
    summary.encoder_bf16_bytes = kEncoderAllBf16Bytes;
    summary.dec_once_bridge_bytes = 1572864ull;
    summary.dec_once_cross_kv_bytes = 16777216ull;
    summary.dec_once_chunk_bytes = kDecOnceChunkBytes;
    summary.dec_step_linear_and_lm_bytes = 150994944ull;
    summary.dec_step_norm_bytes = 30720ull;
    summary.dec_step_active_bytes = kDecStepActiveBytes;
    summary.dec_total_bytes = kDecTotalBytes;
    summary.aux_ctc_head_bytes = kAuxCtcHeadBytes;
    WeightBoLayout layout;
    CHECK(plan_weight_bos(summary, true, kDefaultPinnedRamBudgetBytes, layout, err));
    CHECK(plan.bos[0].bo_bytes == layout.encoder_bo_bytes);
    CHECK(plan.bos[1].bo_bytes == layout.dec_once_bo_bytes);
    CHECK(plan.bos[2].bo_bytes == layout.dec_step_bo_bytes);
    CHECK(plan.bos[3].bo_bytes == layout.aux_ctc_bo_bytes);
    CHECK(plan.total_pinned_bytes == layout.total_pinned_bytes);
    CHECK(plan.total_pinned_bytes <= kDefaultPinnedRamBudgetBytes);

    // Text-only plan without aux_ctc head still validates and totals reconcile.
    CohereWeightPlan no_ctc;
    CHECK(build_cohere_weight_plan(false, no_ctc, err));
    CHECK(validate_cohere_weight_plan(no_ctc, err));
    CHECK(no_ctc.planned_tensor_count == 880u);
    CHECK(no_ctc.bos[3].used_bytes == 0u && no_ctc.bos[3].bo_bytes == 0u);
    CHECK(no_ctc.resident_weight_bytes == 885073920ull);
    WeightBoLayout layout_no_ctc;
    CHECK(plan_weight_bos(summary, false, kDefaultPinnedRamBudgetBytes, layout_no_ctc, err));
    CHECK(no_ctc.total_pinned_bytes == layout_no_ctc.total_pinned_bytes);

    // Corrupt plans must fail strict validation.
    CohereWeightPlan bad = plan;
    bad.encoder_layers[0].bytes += 2;
    CHECK(!validate_cohere_weight_plan(bad, err));
    bad = plan;
    bad.pre_encode[0].bo_offset += 2;
    CHECK(!validate_cohere_weight_plan(bad, err));
    bad = plan;
    bad.encoder_layers[0].conv.tensors.pop_back();
    CHECK(!validate_cohere_weight_plan(bad, err));
    bad = plan;
    bad.pre_encode[0].bytes -= 2;
    CHECK(!validate_cohere_weight_plan(bad, err));
    bad = plan;
    bad.includes_ctc_head = false;
    CHECK(!validate_cohere_weight_plan(bad, err));

    // Resident weight upload DMA plan.
    std::array<uint64_t, kWeightBoCount> handles = {11, 22, 33, 44, 55};
    ResidentWeightUploadPlan upload;
    CHECK(build_resident_weight_upload_plan(plan, handles, upload, err));
    CHECK(upload.total_bytes == 908090090ull);
    CHECK(upload.dma.transfers.size() == 4u);
    CHECK(upload.dma.transfers[0].bo_handle == 11 && upload.dma.transfers[0].offset == 0 &&
          upload.dma.transfers[0].size == 715698176ull &&
          upload.dma.transfers[0].direction == DmaDirection::ToDevice);
    CHECK(upload.dma.transfers[1].size == 18350080ull);
    CHECK(upload.dma.transfers[2].size == 151025664ull);
    CHECK(upload.dma.transfers[3].size == 23016170ull);
    ResidentWeightUploadPlan upload_no_ctc;
    CHECK(build_resident_weight_upload_plan(no_ctc, handles, upload_no_ctc, err));
    CHECK(upload_no_ctc.dma.transfers.size() == 3u);
    std::array<uint64_t, kWeightBoCount> missing = handles;
    missing[0] = 0;
    CHECK(!build_resident_weight_upload_plan(plan, missing, upload, err));
}

// ---------------------------------------------------------------------------
// 2. Bounded BO ranges and DMA plan validation
// ---------------------------------------------------------------------------
void test_bo_range_and_dma() {
    std::string err;
    CHECK(validate_bo_range(4096, 0, 4096, err));
    CHECK(validate_bo_range(4096, 4095, 1, err));
    CHECK(!validate_bo_range(0, 0, 1, err));
    CHECK(!validate_bo_range(4096, 0, 0, err));
    CHECK(!validate_bo_range(4096, 4096, 1, err));
    CHECK(!validate_bo_range(4096, 4097, 1, err));
    CHECK(!validate_bo_range(4096, 4095, 2, err));
    CHECK(!validate_bo_range(4096, std::numeric_limits<uint64_t>::max() - 15ull, 32ull, err));
    CHECK(validate_bo_range(std::numeric_limits<uint64_t>::max(), 0,
                            std::numeric_limits<uint64_t>::max(), err));
    CHECK(!validate_bo_range(std::numeric_limits<uint64_t>::max(), 1,
                             std::numeric_limits<uint64_t>::max(), err));

    std::vector<BoSize> bos = {{1, 1000}, {2, 4096}};
    uint64_t size = 0;
    CHECK(find_bo_size(bos, 2, size) && size == 4096);
    CHECK(!find_bo_size(bos, 3, size));

    DmaPlan ok;
    ok.transfers.push_back(DmaTransfer{1, DmaDirection::ToDevice, 0, 1000});
    ok.transfers.push_back(DmaTransfer{2, DmaDirection::FromDevice, 4096 - 64, 64});
    CHECK(validate_dma_plan(ok, bos, err));
    DmaPlan bad = ok;
    bad.transfers.push_back(DmaTransfer{3, DmaDirection::ToDevice, 0, 1});
    CHECK(!validate_dma_plan(bad, bos, err));
    bad = ok;
    bad.transfers.push_back(DmaTransfer{1, DmaDirection::ToDevice, 999, 2});
    CHECK(!validate_dma_plan(bad, bos, err));
    bad = ok;
    bad.transfers.push_back(DmaTransfer{1, DmaDirection::ToDevice, 0, 0});
    CHECK(!validate_dma_plan(bad, bos, err));
    bad = ok;
    bad.transfers.push_back(
        DmaTransfer{1, static_cast<DmaDirection>(7), 0, 1});
    CHECK(!validate_dma_plan(bad, bos, err));
}

// ---------------------------------------------------------------------------
// 3. Kernel ABI and invocation validation
// ---------------------------------------------------------------------------
void test_kernel_abi_and_invocation() {
    std::string err;
    KernelAbi abi;
    abi.kernel_name = "MLIR_AIE";
    abi.args.push_back(KernelArgSpec{0, KernelArgKind::Buffer, "mel", 1024});
    abi.args.push_back(KernelArgSpec{1, KernelArgKind::ScalarU32, "frames", 0});
    abi.args.push_back(KernelArgSpec{2, KernelArgKind::ScalarU16, "flags", 0});
    abi.args.push_back(KernelArgSpec{3, KernelArgKind::ScalarU64, "boundary", 0});
    CHECK(validate_kernel_abi(abi, err));

    KernelAbi bad = abi;
    bad.kernel_name.clear();
    CHECK(!validate_kernel_abi(bad, err));
    bad = abi;
    bad.args[1].index = 2;
    CHECK(!validate_kernel_abi(bad, err));
    bad = abi;
    bad.args[1].name = "mel";
    CHECK(!validate_kernel_abi(bad, err));
    bad = abi;
    bad.args[1].min_buffer_bytes = 4;
    CHECK(!validate_kernel_abi(bad, err));
    bad = abi;
    bad.args[1].kind = static_cast<KernelArgKind>(99);
    CHECK(!validate_kernel_abi(bad, err));

    KernelAbi empty_abi;
    empty_abi.kernel_name = "dpu";
    CHECK(validate_kernel_abi(empty_abi, err));
    KernelInvocation empty_inv;
    CHECK(validate_kernel_invocation(empty_abi, empty_inv, {}, err));

    std::vector<BoSize> bos = {{100, 4096}, {200, 64}};
    KernelInvocation inv;
    inv.buffers.push_back(KernelBufferBinding{0, 100});
    inv.scalars.push_back(KernelScalarBinding{1, 0xffffffffull});
    inv.scalars.push_back(KernelScalarBinding{2, 0xffffull});
    inv.scalars.push_back(KernelScalarBinding{3, std::numeric_limits<uint64_t>::max()});
    inv.dma.transfers.push_back(DmaTransfer{100, DmaDirection::ToDevice, 0, 1024});
    inv.dma.transfers.push_back(DmaTransfer{100, DmaDirection::FromDevice, 1024, 64});
    CHECK(validate_kernel_invocation(abi, inv, bos, err));

    KernelInvocation bad_inv = inv;
    bad_inv.scalars.pop_back();
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.scalars.push_back(KernelScalarBinding{1, 1});
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.scalars.push_back(KernelScalarBinding{9, 1});
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.scalars[1].value = 0x10000ull; // U16 overflow
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.buffers[0].bo_handle = 999;
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.buffers[0].bo_handle = 200; // < min_buffer_bytes 1024
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.scalars.push_back(KernelScalarBinding{0, 1});
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.buffers.push_back(KernelBufferBinding{1, 100});
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
    bad_inv = inv;
    bad_inv.dma.transfers.push_back(DmaTransfer{100, DmaDirection::ToDevice, 4096, 1});
    CHECK(!validate_kernel_invocation(abi, bad_inv, bos, err));
}

// ---------------------------------------------------------------------------
// 4. DPM0-paced per-operation budget
// ---------------------------------------------------------------------------
void test_operation_budgets() {
    std::string err;
    PacingPolicy policy;
    OperationLimits limits;
    CHECK(validate_operation_limits(limits, policy, err));

    OperationLimits bad = limits;
    bad.power_mode = 3u; // POWER_MODE_HIGH
    CHECK(!validate_operation_limits(bad, policy, err));
    bad = limits;
    bad.active_cols = 3u;
    CHECK(!validate_operation_limits(bad, policy, err));
    bad = limits;
    bad.active_cols = 8u;
    CHECK(!validate_operation_limits(bad, policy, err));
    bad = limits;
    bad.timeout_margin = std::numeric_limits<double>::quiet_NaN();
    CHECK(!validate_operation_limits(bad, policy, err));
    bad = limits;
    bad.max_timeout_ms = 10u;
    bad.min_timeout_ms = 20u;
    CHECK(!validate_operation_limits(bad, policy, err));
    bad = limits;
    bad.drain_timeout_ms = 0;
    CHECK(!validate_operation_limits(bad, policy, err));
    bad = limits;
    bad.max_pacing_delay_ms = 0;
    CHECK(!validate_operation_limits(bad, policy, err));
    PacingPolicy no_cap = policy;
    no_cap.dram_cap_gbs_when_gpu_active = 0.0;
    CHECK(!validate_operation_limits(limits, no_cap, err));

    PacingPolicy idle = policy;
    idle.gpu_active = false;
    OperationLimits idle_limits = limits;
    idle_limits.power_mode = 3u;
    idle_limits.active_cols = 8u;
    CHECK(validate_operation_limits(idle_limits, idle, err));

    BucketSelection sel4{};
    CHECK(select_bucket(401, 400, 20, sel4, err));
    CHECK(sel4.bucket.duration_s == 4u);
    const uint64_t enc_expected =
        715698176ull + 18350080ull + 23016170ull + sel4.bucket.mel_bf16_bytes +
        sel4.bucket.cross_kv_bytes + 4096ull;
    CHECK(encoder_operation_dram_bytes(sel4, true, 4096) == enc_expected);
    CHECK(encoder_operation_dram_bytes(sel4, false, 0) ==
          715698176ull + 18350080ull + sel4.bucket.mel_bf16_bytes + sel4.bucket.cross_kv_bytes);
    const uint64_t dec_expected =
        151025664ull + 2ull * 8ull * (64512ull + 32768ull) + 64ull;
    CHECK(decoder_operation_dram_bytes(2, 8, 64512, 32768, 64) == dec_expected);

    DramPacer pacer(policy);
    OperationBudgetRequest req;
    req.kind = OperationKind::EncoderBucket;
    req.bucket = sel4;
    req.run_ctc_head = true;
    req.host_dma_bytes = 4096;
    OperationBudget budget;
    CHECK(plan_operation_budget(req, limits, policy, pacer, 1000000000ull, budget, err));
    CHECK(budget.dram_bytes == enc_expected);
    CHECK(budget.pacing_delay_ns > 200000000ull && budget.pacing_delay_ns < 400000000ull);
    CHECK(budget.power_mode == uint32_t(kDpm0PowerMode));
    CHECK(budget.active_cols == 2u);
    CHECK(budget.timeout_ms == expected_timeout_ms(enc_expected, limits, 2.436));
    CHECK(budget.drain_timeout_ms == limits.drain_timeout_ms);
    CHECK(pacer.total_bytes_accounted() == enc_expected);

    // Immediate second operation sees a larger deficit and reports a larger delay.
    OperationBudget second;
    CHECK(plan_operation_budget(req, limits, policy, pacer, 1000000000ull, second, err));
    CHECK(second.pacing_delay_ns > budget.pacing_delay_ns * 2ull);
    CHECK(pacer.total_bytes_accounted() == 2ull * enc_expected);

    // Minimum timeout clamp on a tiny WeightLoad request.
    DramPacer small_pacer(policy);
    OperationBudgetRequest small_req;
    small_req.kind = OperationKind::WeightLoad;
    small_req.explicit_bytes = 1000000ull;
    OperationBudget small_budget;
    CHECK(plan_operation_budget(small_req, limits, policy, small_pacer, 0ull, small_budget, err));
    CHECK(small_budget.timeout_ms == limits.min_timeout_ms);
    small_req.explicit_bytes = 0;
    CHECK(!plan_operation_budget(small_req, limits, policy, small_pacer, 0ull, small_budget, err));

    // Decoder budget.
    DramPacer dec_pacer(policy);
    OperationBudgetRequest dreq;
    dreq.kind = OperationKind::DecoderVerify;
    dreq.batch_size = 2;
    dreq.verify_k = 8;
    dreq.cross_kv_bytes = 64512;
    dreq.self_kv_bytes = 32768;
    dreq.host_dma_bytes = 64;
    OperationBudget dbudget;
    CHECK(plan_operation_budget(dreq, limits, policy, dec_pacer, 0ull, dbudget, err));
    CHECK(dbudget.dram_bytes == dec_expected);
    CHECK(dbudget.timeout_ms == expected_timeout_ms(dec_expected, limits, 2.436));
    OperationBudgetRequest bad_dreq = dreq;
    bad_dreq.batch_size = 0;
    CHECK(!plan_operation_budget(bad_dreq, limits, policy, dec_pacer, 0ull, dbudget, err));
    bad_dreq = dreq;
    bad_dreq.batch_size = 17;
    CHECK(!plan_operation_budget(bad_dreq, limits, policy, dec_pacer, 0ull, dbudget, err));
    bad_dreq = dreq;
    bad_dreq.verify_k = 0;
    CHECK(!plan_operation_budget(bad_dreq, limits, policy, dec_pacer, 0ull, dbudget, err));
    bad_dreq = dreq;
    bad_dreq.verify_k = 9;
    CHECK(!plan_operation_budget(bad_dreq, limits, policy, dec_pacer, 0ull, dbudget, err));
    bad_dreq = dreq;
    bad_dreq.cross_kv_bytes = 0;
    CHECK(!plan_operation_budget(bad_dreq, limits, policy, dec_pacer, 0ull, dbudget, err));
    bad_dreq = dreq;
    bad_dreq.cross_kv_bytes = kMaxCrossKvBytes + 1;
    CHECK(!plan_operation_budget(bad_dreq, limits, policy, dec_pacer, 0ull, dbudget, err));
    bad_dreq = dreq;
    bad_dreq.self_kv_bytes = 4096ull * kSelfKvBytesPerToken + 1;
    CHECK(!plan_operation_budget(bad_dreq, limits, policy, dec_pacer, 0ull, dbudget, err));

    // Invalid encoder selection rejected before pacer accounting.
    DramPacer guard_pacer(policy);
    OperationBudgetRequest bad_ereq = req;
    bad_ereq.bucket.bucket.index = kNumBuckets;
    CHECK(!plan_operation_budget(bad_ereq, limits, policy, guard_pacer, 0ull, budget, err));
    CHECK(guard_pacer.total_bytes_accounted() == 0u);
    bad_ereq = req;
    bad_ereq.bucket.valid_frames = bad_ereq.bucket.input_frames;
    CHECK(!plan_operation_budget(bad_ereq, limits, policy, guard_pacer, 0ull, budget, err));
    CHECK(guard_pacer.total_bytes_accounted() == 0u);

    // Pacing-delay budget refusal must not consume the pacer.
    OperationLimits tight = limits;
    tight.max_pacing_delay_ms = 1u;
    DramPacer tight_pacer(policy);
    CHECK(!plan_operation_budget(req, tight, policy, tight_pacer, 0ull, budget, err));
    CHECK(tight_pacer.total_bytes_accounted() == 0u);
    // Timeout budget refusal must not consume the pacer.
    OperationLimits tiny_timeout = limits;
    tiny_timeout.min_timeout_ms = 1u;
    tiny_timeout.max_timeout_ms = 100u;
    DramPacer timeout_pacer(policy);
    CHECK(!plan_operation_budget(req, tiny_timeout, policy, timeout_pacer, 0ull, budget, err));
    CHECK(timeout_pacer.total_bytes_accounted() == 0u);

    // BiasGemm must reject omitted weight-read bytes and pace actual A+B+C traffic.
    DramPacer gemm_pacer(policy);
    OperationBudgetRequest greq;
    greq.kind = OperationKind::BiasGemm;
    greq.explicit_bytes = 0u;
    greq.host_dma_bytes = 32768ull + 524288ull;
    CHECK(!plan_operation_budget(greq, limits, policy, gemm_pacer, 0ull, budget, err));
    CHECK(gemm_pacer.total_bytes_accounted() == 0u);

    constexpr uint64_t kDecLmWeightBytes = 34078720ull; // dec_m16_k1024_n16384
    constexpr uint64_t kDecLmHostDmaBytes = 32768ull + 524288ull;
    constexpr uint64_t kDecLmTotalBytes = kDecLmWeightBytes + kDecLmHostDmaBytes;
    greq.explicit_bytes = kDecLmWeightBytes;
    greq.host_dma_bytes = kDecLmHostDmaBytes;
    for (int i = 0; i < 4; ++i) {
        CHECK(plan_operation_budget(greq, limits, policy, gemm_pacer, 0ull, budget, err));
        CHECK(budget.dram_bytes == kDecLmTotalBytes);
        CHECK(budget.pacing_delay_ns == 0ull);
    }
    CHECK(plan_operation_budget(greq, limits, policy, gemm_pacer, 0ull, budget, err));
    CHECK(budget.dram_bytes == kDecLmTotalBytes);
    CHECK(gemm_pacer.total_bytes_accounted() == 5ull * kDecLmTotalBytes);
    // 5 * 34,635,776 - 2.436 * 62e6 = 22,146,880 B deficit => 9,091,495 ns at 2.436 GB/s.
    CHECK(budget.pacing_delay_ns == 9091495ull);
    CHECK(plan_operation_budget(greq, limits, policy, gemm_pacer, budget.pacing_delay_ns, second,
                                err));
    CHECK(second.pacing_delay_ns == 14218299ull); // ceil(34,635,776 / 2.436)
    CHECK(gemm_pacer.total_bytes_accounted() == 6ull * kDecLmTotalBytes);

    // Verify 1-pass vs kMaxVerifyK=8 chunk byte delta (eliminating phantom over-pacing).
    // 1s bucket (13 * 16 KiB cross-KV) + 512 dec tokens (512 * 8 KiB self-KV) = 4,407,296 B,
    // which spills 737,280 B past the 3.5 MiB (3,670,016 B) MemTile budget per verify pass.
    BucketSelection sel1{};
    CHECK(select_bucket(2, 1, 512, sel1, err));
    const uint64_t one_pass = estimate_chunk_bf16_bytes(sel1, 1u, true, 1u);
    const uint64_t eight_pass = estimate_chunk_bf16_bytes(sel1, 8u, true, 1u);
    CHECK(eight_pass - one_pass == 7ull * (kDecStepActiveBytes + 737280ull));
}

// ---------------------------------------------------------------------------
// 5. Paced host runner + XrtAotExecutor with mock host API
// ---------------------------------------------------------------------------
void test_config_and_metadata_validation() {
    std::string err;
    XrtAotExecutor exec;
    XrtExecutionConfig cfg;
    cfg.clock = ExecutionClock{};
    CHECK(exec.configure(cfg, err) == HM_AUDIO_OK);
    CHECK(exec.config().clock.now_ns != nullptr && exec.config().clock.sleep_ns != nullptr);

    ExecutionClock partial;
    partial.now_ns = fake_clock_now;
    CHECK(exec.set_clock(partial, err) == HM_AUDIO_ERR_INVALID);
    cfg = XrtExecutionConfig{};
    cfg.clock = ExecutionClock{};
    cfg.clock.now_ns = fake_clock_now; // partial clock in configure
    CHECK(exec.configure(cfg, err) == HM_AUDIO_ERR_INVALID);
    cfg = XrtExecutionConfig{};
    cfg.max_single_bo_bytes = 0;
    CHECK(exec.configure(cfg, err) == HM_AUDIO_ERR_INVALID);
    cfg = XrtExecutionConfig{};
    cfg.max_total_bo_bytes = cfg.max_single_bo_bytes - 1;
    CHECK(exec.configure(cfg, err) == HM_AUDIO_ERR_INVALID);
    cfg = XrtExecutionConfig{};
    cfg.limits.power_mode = 3u; // HIGH rejected while GPU active
    CHECK(exec.configure(cfg, err) == HM_AUDIO_ERR_INVALID);
    cfg = XrtExecutionConfig{};
    cfg.limits.active_cols = 8u;
    CHECK(exec.configure(cfg, err) == HM_AUDIO_ERR_INVALID);

    PacingPolicy idle;
    idle.gpu_active = false;
    exec.set_pacing_policy(idle);
    cfg = XrtExecutionConfig{};
    cfg.limits.power_mode = 3u;
    cfg.limits.active_cols = 8u;
    CHECK(exec.configure(cfg, err) == HM_AUDIO_OK);
    CHECK(exec.pacing_policy().gpu_active == false);

    // ABI metadata mismatch checks with a fake unit describing 2 args (buffer, scalar).
    FakeXrtApi fake;
    fake.unit_metadata_known = true;
    fake.unit_arg_count = 2;
    fake.unit_arg_is_buffer = {true, false};
    SharedLog log;
    ClockState clock;
    clock.log = &log;
    fake.log = &log;
    XrtAotExecutor meta_exec;
    meta_exec.set_host_api(&fake);
    XrtExecutionConfig mcfg;
    mcfg.clock = make_clock(clock);
    CHECK(meta_exec.configure(mcfg, err) == HM_AUDIO_OK);
    const AotManifest manifest = make_manifest();
    CHECK(meta_exec.initialize("/fake/aot", manifest, err) == HM_AUDIO_OK);
    CHECK(fake.load_calls == 7);

    KernelAbi wrong_count;
    wrong_count.kernel_name = "MLIR_AIE";
    wrong_count.args.push_back(KernelArgSpec{0, KernelArgKind::Buffer, "b", 0});
    CHECK(meta_exec.install_kernel_abi(XrtKernelSlot::Encoder4s, wrong_count, err) ==
          HM_AUDIO_ERR_INVALID);
    KernelAbi wrong_kind;
    wrong_kind.kernel_name = "MLIR_AIE";
    wrong_kind.args.push_back(KernelArgSpec{0, KernelArgKind::Buffer, "b", 0});
    wrong_kind.args.push_back(KernelArgSpec{1, KernelArgKind::Buffer, "s", 0});
    CHECK(meta_exec.install_kernel_abi(XrtKernelSlot::Encoder4s, wrong_kind, err) ==
          HM_AUDIO_ERR_INVALID);
    KernelAbi right;
    right.kernel_name = "MLIR_AIE";
    right.args.push_back(KernelArgSpec{0, KernelArgKind::Buffer, "b", 0});
    right.args.push_back(KernelArgSpec{1, KernelArgKind::ScalarU32, "s", 0});
    CHECK(meta_exec.install_kernel_abi(XrtKernelSlot::Encoder4s, right, err) == HM_AUDIO_OK);
    CHECK(meta_exec.has_kernel_abi(XrtKernelSlot::Encoder4s));
    CHECK(!meta_exec.has_kernel_abi(XrtKernelSlot::Encoder8s));

    uint64_t bo = 0;
    CHECK(meta_exec.allocate_bo(0, 1, 4096, true, bo, err) == HM_AUDIO_ERR_INVALID);
    CHECK(meta_exec.allocate_bo(0, 2, 4096, true, bo, err) == HM_AUDIO_ERR_INVALID);
    CHECK(meta_exec.allocate_bo(0, 0, 4096, true, bo, err) == HM_AUDIO_OK && bo != 0);
    CHECK(meta_exec.allocate_bo(7, 0, 4096, true, bo, err) == HM_AUDIO_ERR_INVALID);

    // Invalid manifest fail-closed before touching host API.
    AotManifest bad_manifest = manifest;
    bad_manifest.precision = "bfp16";
    XrtAotExecutor bad_exec;
    bad_exec.set_host_api(&fake);
    const int prev_init = fake.initialize_calls;
    CHECK(bad_exec.initialize("/fake/aot", bad_manifest, err) ==
          HM_AUDIO_ERR_NPU_UNAVAILABLE);
    CHECK(fake.initialize_calls == prev_init);
    bad_manifest = manifest;
    bad_manifest.buckets[0].xclbin.rel_path = "../escape.xclbin";
    CHECK(bad_exec.initialize("/fake/aot", bad_manifest, err) != HM_AUDIO_OK);
    bad_manifest = manifest;
    bad_manifest.xrt_version = "2.21.75";
    CHECK(bad_exec.initialize("/fake/aot", bad_manifest, err) != HM_AUDIO_OK);

    // Loaded unit metadata rejects an arg-count mismatch (including a zero-arg ABI).
    KernelAbi zero_abi;
    zero_abi.kernel_name = "dpu";
    CHECK(meta_exec.install_kernel_abi(XrtKernelSlot::Encoder1s, zero_abi, err) ==
          HM_AUDIO_ERR_INVALID);

    // The 8-char mlir-aie commit prefix accepted by load_and_verify_aot_manifest also works.
    FakeXrtApi prefix_fake;
    SharedLog prefix_log;
    ClockState prefix_clock;
    prefix_clock.log = &prefix_log;
    prefix_fake.log = &prefix_log;
    XrtAotExecutor prefix_exec;
    prefix_exec.set_host_api(&prefix_fake);
    XrtExecutionConfig pcfg;
    pcfg.clock = make_clock(prefix_clock);
    CHECK(prefix_exec.configure(pcfg, err) == HM_AUDIO_OK);
    AotManifest prefix_manifest = manifest;
    prefix_manifest.mlir_aie_commit = std::string(kPinnedMlirAieCommit).substr(0, 8);
    CHECK(prefix_exec.initialize("/fake/aot", prefix_manifest, err) == HM_AUDIO_OK);
}

void test_executor_invocation_and_budget() {
    std::string err;
    ReadyFixture f;
    CHECK(setup_ready_fixture(f, true, true, err));
    CHECK(f.exec.is_ready());
    CHECK(f.exec.weights_resident());
    CHECK(f.exec.weight_plan().planned_tensor_count == 882u);
    CHECK(f.exec.pacing_bytes_accounted() == 908090090ull);
    CHECK(f.fake.sync_log.size() == 4u);
    for (const auto &t : f.fake.sync_log) CHECK(t.direction == DmaDirection::ToDevice);
    CHECK(!f.clock.sleeps.empty());
    CHECK(f.clock.sleeps.back() > 0);

    // Bounded BO write/sync/release behavior.
    const uint64_t enc_handle = f.resident_handles[size_t(WeightBoId::Encoder)];
    uint64_t enc_bo_size = 0;
    CHECK(f.exec.find_bo_size(enc_handle, enc_bo_size));
    CHECK(enc_bo_size >= 715698176ull);
    const uint8_t pattern[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(f.exec.write_bo_range(enc_handle, 0, pattern, sizeof(pattern), err) == HM_AUDIO_OK);
    CHECK(f.fake.writes.size() == 1 && f.fake.writes[0].offset == 0 &&
          f.fake.writes[0].data.size() == sizeof(pattern));
    const int write_before = f.fake.write_calls;
    CHECK(f.exec.write_bo_range(enc_handle, enc_bo_size - 4, pattern, sizeof(pattern), err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.write_bo_range(enc_handle, 0, nullptr, 8, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.write_bo_range(999999, 0, pattern, 8, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.fake.write_calls == write_before);
    const int sync_before = f.fake.sync_calls;
    CHECK(f.exec.sync_bo_range(enc_handle, DmaDirection::ToDevice, enc_bo_size, 1, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.sync_bo_range(enc_handle, DmaDirection::ToDevice,
                               enc_bo_size - 1, 2, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.fake.sync_calls == sync_before);

    uint64_t temp_bo = 0;
    CHECK(f.exec.allocate_bo(1, 0, 8192, false, temp_bo, err) == HM_AUDIO_OK);
    CHECK(temp_bo != 0);
    CHECK(f.exec.sync_bo_range(temp_bo, DmaDirection::ToDevice, 0, 8192, err) == HM_AUDIO_OK);
    CHECK(f.exec.release_bo(temp_bo, err) == HM_AUDIO_OK);
    CHECK(f.exec.release_bo(temp_bo, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.sync_bo_range(temp_bo, DmaDirection::ToDevice, 0, 1, err) ==
          HM_AUDIO_ERR_INVALID);

    // Successful paced encoder invocation.
    f.log.events.clear();
    f.fake.sync_log.clear();
    const int launch_before = f.fake.launch_calls;
    const int wait_before = f.fake.wait_calls;
    const int release_before = f.fake.release_calls;
    const uint64_t accounted_before = f.exec.pacing_bytes_accounted();
    const OperationLimits limits = f.exec.config().limits;
    const OperationBudgetRequest ereq = encoder_request(f.bucket4s);
    const uint64_t enc_bytes = encoder_operation_dram_bytes(f.bucket4s, true, 1024);
    CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation, ereq, err) ==
          HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == launch_before + 1);
    CHECK(f.fake.wait_calls == wait_before + 1);
    CHECK(f.fake.abort_calls == 0);
    CHECK(f.fake.drain_calls == 0);
    CHECK(f.fake.release_calls == release_before + 1);
    CHECK(!f.exec.faulted());
    CHECK(f.exec.pacing_bytes_accounted() == accounted_before + enc_bytes);
    CHECK(f.fake.last_wait_timeout == expected_timeout_ms(enc_bytes, limits, 2.436));
    CHECK(f.fake.sync_log.size() == 2u);
    CHECK(f.fake.sync_log[0].direction == DmaDirection::ToDevice &&
          f.fake.sync_log[0].offset == 0 && f.fake.sync_log[0].size == 1024u);
    CHECK(f.fake.sync_log[1].direction == DmaDirection::FromDevice &&
          f.fake.sync_log[1].offset == 64 && f.fake.sync_log[1].size == 32u);
    CHECK(f.log.events.size() == 6u);
    CHECK(f.log.events[0].rfind("sleep:", 0) == 0);
    CHECK(f.log.events[1] == "sync:to");
    CHECK(f.log.events[2] == "launch");
    CHECK(f.log.events[3] == "wait");
    CHECK(f.log.events[4] == "sync:from");
    CHECK(f.log.events[5] == "release");
    CHECK(f.fake.launched_abis.size() == 1u);
    CHECK(f.fake.launched_abis[0].kernel_name == f.encoder_abi.kernel_name);
    CHECK(f.fake.launched_abis[0].args.size() == f.encoder_abi.args.size());
    CHECK(f.fake.launched_invocations.size() == 1u);
    CHECK(f.fake.launched_invocations[0].buffers.size() == 3u);
    CHECK(f.fake.launched_invocations[0].scalars.size() == 2u);
    CHECK(f.fake.launched_invocations[0].scalars[0].value == 401u);
    CHECK(f.fake.launched_invocations[0].scalars[1].value == 3u);

    // Successful paced decoder invocation.
    f.log.events.clear();
    f.fake.sync_log.clear();
    const OperationBudgetRequest dreq = decoder_request(f.bucket4s);
    const uint64_t dec_bytes = decoder_operation_dram_bytes(
        dreq.batch_size, dreq.verify_k, dreq.cross_kv_bytes, dreq.self_kv_bytes,
        dreq.host_dma_bytes);
    CHECK(f.exec.execute_kernel(XrtKernelSlot::DecoderVerify, f.decoder_invocation, dreq, err) ==
          HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == launch_before + 2);
    CHECK(f.fake.last_wait_timeout == expected_timeout_ms(dec_bytes, limits, 2.436));
    CHECK(f.log.events.size() == 6u);
    CHECK(f.log.events[1] == "sync:to" && f.log.events[4] == "sync:from");
    CHECK(f.fake.sync_log.size() == 2u);
    CHECK(f.fake.sync_log[0].size == 64u && f.fake.sync_log[1].size == 32u);
    CHECK(f.fake.launched_invocations.back().scalars[0].value == 1u);
    CHECK(f.fake.launched_invocations.back().scalars[1].value == 8u);

    // Per-operation budget refusal must not launch, sleep, or consume the pacer.
    XrtExecutionConfig tight = f.exec.config();
    tight.limits.max_pacing_delay_ms = 1u;
    CHECK(f.exec.configure(tight, err) == HM_AUDIO_OK);
    f.log.events.clear();
    const int launches_before_refusal = f.fake.launch_calls;
    const uint64_t accounted_before_refusal = f.exec.pacing_bytes_accounted();
    CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation, ereq, err) ==
          HM_AUDIO_ERR_BACKEND);
    CHECK(err.find("pacing delay") != std::string::npos ||
          err.find("exceeds budget") != std::string::npos);
    CHECK(f.fake.launch_calls == launches_before_refusal);
    CHECK(f.log.events.empty());
    CHECK(f.exec.pacing_bytes_accounted() == accounted_before_refusal);
    CHECK(!f.exec.faulted());
    XrtExecutionConfig normal = f.exec.config();
    normal.limits = limits;
    CHECK(f.exec.configure(normal, err) == HM_AUDIO_OK);

    // Invalid invocation arguments fail at validation before pacer/launch.
    KernelInvocation bad_inv = f.encoder_invocation;
    bad_inv.scalars.pop_back();
    const uint64_t accounted_before_invalid = f.exec.pacing_bytes_accounted();
    CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, bad_inv, ereq, err) ==
          HM_AUDIO_ERR_INVALID);
    bad_inv = f.encoder_invocation;
    bad_inv.buffers[0].bo_handle = 999999;
    CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, bad_inv, ereq, err) ==
          HM_AUDIO_ERR_INVALID);
    bad_inv = f.encoder_invocation;
    bad_inv.dma.transfers[0].size = 0;
    CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, bad_inv, ereq, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.fake.launch_calls == launches_before_refusal);
    CHECK(f.exec.pacing_bytes_accounted() == accounted_before_invalid);

    // Request kind mismatch / missing ABI slot fail closed.
    CHECK(f.exec.execute_kernel(XrtKernelSlot::DecoderVerify, f.decoder_invocation, ereq, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder1s, f.encoder_invocation, ereq, err) ==
          HM_AUDIO_ERR_BACKEND);
    CHECK(f.fake.launch_calls == launches_before_refusal);

    // Legacy signatures stay fail-closed with explicit pending-ABI / BO-import diagnostics.
    CHECK(f.exec.run_encoder_bucket(f.bucket4s, 0x1000, 0, true, err) ==
          HM_AUDIO_ERR_UNSUPPORTED);
    CHECK(err.find("xrt::bo") != std::string::npos);
    CHECK(f.exec.run_decoder_verify(0, 1, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.run_decoder_verify(17, 1, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.run_decoder_verify(1, 0, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.run_decoder_verify(1, 9, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.run_decoder_verify(1, 8, err) == HM_AUDIO_ERR_UNSUPPORTED);
}

void test_executor_pending_abi_and_weights_gate() {
    std::string err;
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, false, false, err));
        // No ABI installed -> legacy and generic entry points fail closed without launching.
        CHECK(f.exec.run_encoder_bucket(f.bucket4s, 0x1000, 0, true, err) ==
              HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("ABI") != std::string::npos);
        CHECK(f.exec.run_decoder_verify(1, 8, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.launch_calls == 0);
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.launch_calls == 0);
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, false, true, err));
        // ABI installed but resident weights not committed -> fail closed.
        CHECK(!f.exec.weights_resident());
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("resident BF16") != std::string::npos);
        CHECK(f.fake.launch_calls == 0);
        CHECK(f.fake.sync_calls == 0);
    }
    {
        // Resident weight commit fails closed on bad handles/sizes and partial sync.
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, false, false, err));
        auto handles = f.resident_handles;
        std::array<uint64_t, kWeightBoCount> missing = handles;
        missing[0] = 0;
        CHECK(f.exec.commit_resident_weights(missing, err) == HM_AUDIO_ERR_INVALID);
        CHECK(!f.exec.weights_resident());
        missing = handles;
        missing[1] = 999999;
        CHECK(f.exec.commit_resident_weights(missing, err) == HM_AUDIO_ERR_INVALID);
        f.fake.fail_sync_to = true;
        CHECK(f.exec.commit_resident_weights(handles, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(!f.exec.weights_resident());
        f.fake.fail_sync_to = false;
        CHECK(f.exec.commit_resident_weights(handles, err) == HM_AUDIO_OK);
        CHECK(f.exec.weights_resident());
    }
}

void test_executor_timeout_drain_and_faults() {
    std::string err;
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.log.events.clear();
        f.fake.sync_log.clear();
        f.fake.wait_result = HostWaitResult::Timeout;
        f.fake.drain_result = HostWaitResult::Completed;
        const OperationBudgetRequest ereq = encoder_request(f.bucket4s);
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation, ereq, err) ==
              HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("timed out") != std::string::npos);
        CHECK(f.fake.abort_calls == 1);
        CHECK(f.fake.drain_calls == 1);
        CHECK(f.fake.last_drain_timeout == f.exec.config().limits.drain_timeout_ms);
        CHECK(f.fake.release_calls == 1);
        CHECK(f.exec.faulted());
        CHECK(f.exec.fault_reason().find("timed out") != std::string::npos);
        // From-device output sync must not run after a timed-out kernel.
        CHECK(f.fake.sync_log.size() == 1u);
        CHECK(f.fake.sync_log[0].direction == DmaDirection::ToDevice);
        CHECK(f.log.events.size() == 7u);
        CHECK(f.log.events[1] == "sync:to");
        CHECK(f.log.events[2] == "launch");
        CHECK(f.log.events[3] == "wait");
        CHECK(f.log.events[4] == "abort");
        CHECK(f.log.events[5] == "drain");
        CHECK(f.log.events[6] == "release");
        const int launches = f.fake.launch_calls;
        const int waits = f.fake.wait_calls;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation, ereq, err) ==
              HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("faulted") != std::string::npos);
        CHECK(f.fake.launch_calls == launches && f.fake.wait_calls == waits);
        // Re-initialize clears the fault and reloads units.
        CHECK(f.exec.initialize("/fake/aot", f.manifest, err) == HM_AUDIO_OK);
        CHECK(!f.exec.faulted());
        CHECK(f.exec.is_ready());
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.fake.wait_result = HostWaitResult::Timeout;
        f.fake.drain_result = HostWaitResult::Timeout;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("drain timed out") != std::string::npos);
        CHECK(f.exec.faulted());
        CHECK(f.fake.abort_calls == 1 && f.fake.drain_calls == 1);
        // A run whose terminal state could not be confirmed is kept for shutdown abort.
        CHECK(f.fake.release_calls == 0);
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.fake.wait_result = HostWaitResult::Timeout;
        f.fake.fail_abort = true;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("abort failed") != std::string::npos);
        CHECK(f.fake.abort_calls == 1 && f.fake.drain_calls == 1);
        CHECK(f.exec.faulted());
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.fake.sync_log.clear();
        f.fake.wait_result = HostWaitResult::Error;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("failed") != std::string::npos);
        CHECK(f.exec.faulted());
        CHECK(f.fake.abort_calls == 0);
        CHECK(f.fake.drain_calls == 1);
        CHECK(f.fake.release_calls == 1);
        CHECK(f.fake.sync_log.size() == 1u);
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.fake.fail_sync_to = true;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(!f.exec.faulted());
        CHECK(f.fake.launch_calls == 0);
        CHECK(f.fake.release_calls == 0);
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.fake.fail_launch = true;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(!f.exec.faulted());
        CHECK(f.fake.wait_calls == 0);
        CHECK(f.fake.release_calls == 0);
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.fake.fail_sync_from = true;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("post-completion") != std::string::npos);
        CHECK(f.exec.faulted());
        CHECK(f.fake.launch_calls == 1 && f.fake.wait_calls == 1);
        CHECK(f.fake.release_calls == 1);
    }
    {
        ReadyFixture f;
        CHECK(setup_ready_fixture(f, true, true, err));
        f.clock.fail_sleep = true;
        CHECK(f.exec.execute_kernel(XrtKernelSlot::Encoder4s, f.encoder_invocation,
                                    encoder_request(f.bucket4s), err) == HM_AUDIO_ERR_BACKEND);
        CHECK(err.find("pacing wait failed") != std::string::npos);
        CHECK(!f.exec.faulted());
        CHECK(f.fake.sync_calls == 4); // only resident weight upload syncs
        CHECK(f.fake.launch_calls == 0);
    }
}

void test_bo_caps_and_preconditions() {
    std::string err;
    {
        FakeXrtApi fake;
        XrtAotExecutor exec;
        exec.set_host_api(&fake);
        uint64_t handle = 0;
        CHECK(exec.allocate_bo(0, 0, 4096, true, handle, err) ==
              HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(exec.execute_kernel(XrtKernelSlot::Encoder4s, KernelInvocation{},
                                  OperationBudgetRequest{}, err) ==
              HM_AUDIO_ERR_NPU_UNAVAILABLE);
        CHECK(exec.install_kernel_abi(XrtKernelSlot::Encoder4s, KernelAbi{}, err) ==
              HM_AUDIO_ERR_NPU_UNAVAILABLE);
    }
    {
        FakeXrtApi fake;
        ClockState clock;
        SharedLog log;
        clock.log = &log;
        fake.log = &log;
        XrtAotExecutor exec;
        exec.set_host_api(&fake);
        XrtExecutionConfig cfg;
        cfg.clock = make_clock(clock);
        cfg.max_single_bo_bytes = 4096;
        cfg.max_total_bo_bytes = 4096;
        CHECK(exec.configure(cfg, err) == HM_AUDIO_OK);
        const AotManifest manifest = make_manifest();
        CHECK(exec.initialize("/fake/aot", manifest, err) == HM_AUDIO_OK);
        uint64_t bo1 = 0;
        uint64_t bo2 = 0;
        CHECK(exec.allocate_bo(0, 0, 0, true, bo1, err) == HM_AUDIO_ERR_INVALID);
        CHECK(exec.allocate_bo(0, 0, 8192, true, bo1, err) == HM_AUDIO_ERR_INVALID);
        CHECK(exec.allocate_bo(0, 0, 4096, true, bo1, err) == HM_AUDIO_OK);
        CHECK(exec.allocate_bo(0, 0, 1, true, bo2, err) == HM_AUDIO_ERR_INVALID);
        CHECK(exec.allocate_bo(0, 0, 4096, true, bo2, err) == HM_AUDIO_ERR_INVALID);
        CHECK(exec.release_bo(bo1, err) == HM_AUDIO_OK);
        CHECK(exec.allocate_bo(0, 0, 4096, true, bo2, err) == HM_AUDIO_OK);
        CHECK(exec.release_bo(bo2, err) == HM_AUDIO_OK);
        CHECK(exec.release_bo(bo2, err) == HM_AUDIO_ERR_INVALID);
    }
}

} // namespace

int main() {
    test_cohere_weight_plan();
    test_bo_range_and_dma();
    test_kernel_abi_and_invocation();
    test_operation_budgets();
    test_config_and_metadata_validation();
    test_executor_invocation_and_budget();
    test_executor_pending_abi_and_weights_gate();
    test_executor_timeout_drain_and_faults();
    test_bo_caps_and_preconditions();
    std::printf("xdna2_execution_policy: ok\n");
    return 0;
}
