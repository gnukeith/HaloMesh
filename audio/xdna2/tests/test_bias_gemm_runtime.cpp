#include "bias_gemm_runtime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK FAILED: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (false)

namespace {
using namespace hm::audio::xdna2;

struct ClockState {
    uint64_t now_ns = 1000000000ull;
    std::vector<uint64_t> sleeps;
};

uint64_t fake_now(void *user) { return static_cast<ClockState *>(user)->now_ns; }
bool fake_sleep(uint64_t delay_ns, void *user) {
    static_cast<ClockState *>(user)->sleeps.push_back(delay_ns);
    static_cast<ClockState *>(user)->now_ns += delay_ns;
    return true;
}

std::string sha(char c) { return std::string(64u, c); }

AotManifest make_manifest() {
    AotManifest m;
    m.precision = kPureBf16PrecisionId;
    m.xrt_version = kPinnedXrtVersion;
    m.fastflowlm_version = kPinnedFlmVersion;
    m.fastflowlm_commit = kPinnedFlmCommit;
    m.fastflowlm_license = kPinnedFlmLicense;
    m.aie_build_image = kPinnedAieBuildImage;
    m.mlir_aie_commit = kPinnedMlirAieCommit;
    m.peano_version = kPinnedPeanoVersion;
    for (uint32_t i = 0; i < kNumBuckets; ++i) {
        m.buckets[i].duration_s = bucket_table()[i].duration_s;
        m.buckets[i].xclbin.rel_path = "xclbins/enc_" + std::to_string(i) + ".xclbin";
        m.buckets[i].xclbin.sha256 = sha('a');
        m.buckets[i].switches.rel_path = "xclbins/enc_" + std::to_string(i) + ".switches";
        m.buckets[i].switches.sha256 = sha('a');
    }
    m.dec_one_xclbin.rel_path = "xclbins/dec_one.xclbin";
    m.dec_one_xclbin.sha256 = sha('a');
    m.dec_one_switches.rel_path = "xclbins/dec_one.switches";
    m.dec_one_switches.sha256 = sha('a');
    return m;
}

uint16_t float_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16u);
}

float bf16_to_float(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<uint16_t> le_u16(const std::vector<uint8_t> &raw, size_t count) {
    std::vector<uint16_t> out(count);
    for (size_t i = 0; i < count; ++i) {
        out[i] = uint16_t(uint16_t(raw[i * 2]) | (uint16_t(raw[i * 2 + 1]) << 8u));
    }
    return out;
}

struct FakeBiasHost final : XrtHostApi {
    enum class Mutation { None, PostRoundBias, NoBias };
    struct UnitRec {
        HostUnitInfo info;
    };
    struct BoRec {
        uint64_t size = 0;
        uint64_t unit = 0;
        uint32_t arg = 0;
        KernelBoFlag flag = KernelBoFlag::Normal;
        std::vector<uint8_t> mem;
    };
    struct RunRec {};
    std::unordered_map<uint64_t, UnitRec> units;
    std::unordered_map<uint64_t, BoRec> bos;
    std::unordered_map<uint64_t, RunRec> runs;
    uint64_t next_id = 1;
    uint64_t next_run = 1000;

    HostUnitInfo default_bias_info;
    HostUnitInfo default_rowops_info;
    uint32_t bias_partition_cols = 0;
    uint32_t rowops_partition_cols = 1;
    std::vector<int32_t> bias_group_ids = {-1, 1, -1, 3, 4, 5};
    std::vector<int32_t> rowops_group_ids = {-1, 1, -1, 3, 4, 5};
    std::string bias_kernel_name = "HM_BIAS";
    std::string rowops_kernel_name = "HM_ROWOPS";
    uint32_t bias_arg_count = 6;
    std::vector<bool> bias_arg_is_buffer = {false, true, false, true, true, true};
    bool bias_arg_metadata_known = true;

    HostWaitResult wait_result = HostWaitResult::Completed;
    bool fail_launch = false;
    bool fail_sync = false;
    bool fail_write = false;

    int init_calls = 0;
    int shutdown_calls = 0;
    int load_calls = 0;
    int unload_calls = 0;
    int create_calls = 0;
    int destroy_calls = 0;
    int write_calls = 0;
    int sync_calls = 0;
    int launch_calls = 0;
    int wait_calls = 0;
    int abort_calls = 0;
    int drain_calls = 0;
    int release_run_calls = 0;

    struct SyncCall {
        uint64_t bo = 0;
        DmaDirection dir = DmaDirection::ToDevice;
        uint64_t offset = 0;
        uint64_t size = 0;
    };
    std::vector<SyncCall> syncs;
    struct LaunchCall {
        uint64_t unit = 0;
        KernelAbi abi;
        KernelInvocation invocation;
    };
    std::vector<LaunchCall> launches;

    bool compute_bias = false;
    bias::Layout layout{0, 0, 0, 0};
    Mutation mutation = Mutation::None;

    hm_audio_status_t initialize_device(uint32_t, std::string &) override {
        ++init_calls;
        return HM_AUDIO_OK;
    }
    void shutdown_device() override {
        ++shutdown_calls;
        units.clear();
        bos.clear();
        runs.clear();
    }
    hm_audio_status_t load_unit(const std::string &, const std::string &,
                                const std::string &kernel_name_hint, uint64_t &out_unit,
                                HostUnitInfo &out_info, std::string &err) override {
        ++load_calls;
        HostUnitInfo info;
        if (kernel_name_hint == "HM_BIAS") {
            info.kernel_name = bias_kernel_name;
            info.arg_count = bias_arg_count;
            info.arg_metadata_known = bias_arg_metadata_known;
            info.arg_is_buffer = bias_arg_is_buffer;
            info.arg_group_ids = bias_group_ids;
            info.partition_cols = bias_partition_cols;
        } else if (kernel_name_hint == "HM_ROWOPS") {
            info.kernel_name = rowops_kernel_name;
            info.arg_count = 6;
            info.arg_metadata_known = true;
            info.arg_is_buffer = {false, true, false, true, true, true};
            info.arg_group_ids = rowops_group_ids;
            info.partition_cols = rowops_partition_cols;
        } else {
            info.kernel_name = kernel_name_hint;
            info.arg_count = 0;
            info.arg_metadata_known = false;
            info.arg_group_ids.clear();
            info.partition_cols = 0;
        }
        const uint64_t unit = next_id++;
        units.emplace(unit, UnitRec{std::move(info)});
        out_unit = unit;
        out_info = units.at(unit).info;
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
                            cacheable ? KernelBoFlag::Cacheable : KernelBoFlag::Normal, out_bo, err);
    }
    hm_audio_status_t create_bo_ex(uint64_t unit, uint32_t arg_index, uint64_t size,
                                   KernelBoFlag flag, uint64_t &out_bo, std::string &err) override {
        ++create_calls;
        out_bo = 0;
        if (units.find(unit) == units.end() || size == 0) {
            err = "invalid BO create";
            return HM_AUDIO_ERR_INVALID;
        }
        BoRec rec;
        rec.size = size;
        rec.unit = unit;
        rec.arg = arg_index;
        rec.flag = flag;
        const uint64_t h = next_id++;
        bos.emplace(h, std::move(rec));
        out_bo = h;
        err.clear();
        return HM_AUDIO_OK;
    }
    BoRec *find_bo(uint64_t handle, std::string &err) {
        auto it = bos.find(handle);
        if (it == bos.end()) {
            err = "unknown BO";
            return nullptr;
        }
        return &it->second;
    }
    hm_audio_status_t write_bo(uint64_t bo, uint64_t offset, const void *data, size_t size,
                               std::string &err) override {
        ++write_calls;
        if (fail_write) {
            err = "injected write failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        BoRec *rec = find_bo(bo, err);
        if (!rec) return HM_AUDIO_ERR_INVALID;
        if (!data || size == 0 || offset > rec->size || size > rec->size - offset) {
            err = "bad write range";
            return HM_AUDIO_ERR_INVALID;
        }
        if (rec->mem.size() < offset + size) rec->mem.resize(size_t(offset + size), 0);
        std::memcpy(rec->mem.data() + offset, data, size);
        err.clear();
        return HM_AUDIO_OK;
    }
    hm_audio_status_t read_bo(uint64_t bo, uint64_t offset, void *data, size_t size,
                              std::string &err) override {
        BoRec *rec = find_bo(bo, err);
        if (!rec) return HM_AUDIO_ERR_INVALID;
        if (!data || size == 0 || offset > rec->size || size > rec->size - offset ||
            rec->mem.size() < offset + size) {
            err = "bad read range";
            return HM_AUDIO_ERR_INVALID;
        }
        std::memcpy(data, rec->mem.data() + offset, size);
        err.clear();
        return HM_AUDIO_OK;
    }
    hm_audio_status_t sync_bo(uint64_t bo, DmaDirection dir, uint64_t offset, uint64_t size,
                              std::string &err) override {
        ++sync_calls;
        if (fail_sync) {
            err = "injected sync failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        BoRec *rec = find_bo(bo, err);
        if (!rec) return HM_AUDIO_ERR_INVALID;
        if (size == 0 || offset > rec->size || size > rec->size - offset) {
            err = "bad sync range";
            return HM_AUDIO_ERR_INVALID;
        }
        syncs.push_back(SyncCall{bo, dir, offset, size});
        err.clear();
        return HM_AUDIO_OK;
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
        for (const auto &[h, rec] : bos) sizes.push_back(BoSize{h, rec.size});
        if (!validate_kernel_invocation(abi, invocation, sizes, err)) return HM_AUDIO_ERR_INVALID;
        launches.push_back(LaunchCall{unit, abi, invocation});
        if (compute_bias) {
            if (!layout.valid()) {
                err = "fake bias layout invalid";
                return HM_AUDIO_ERR_BACKEND;
            }
            std::array<uint64_t, 6> bh{};
            for (const auto &b : invocation.buffers) {
                if (b.index < bh.size()) bh[b.index] = b.bo_handle;
            }
            BoRec *A = find_bo(bh[3], err);
            BoRec *B = find_bo(bh[4], err);
            BoRec *C = find_bo(bh[5], err);
            if (!A || !B || !C) return HM_AUDIO_ERR_INVALID;
            const size_t a_elems = layout.a_bytes() / 2u;
            const size_t b_elems = layout.b_bytes() / 2u;
            const size_t c_elems = layout.c_bytes() / 2u;
            if (A->mem.size() != layout.a_bytes() || B->mem.size() != layout.b_bytes()) {
                err = "fake bias A/B BO size mismatch";
                return HM_AUDIO_ERR_BACKEND;
            }
            const auto abits = le_u16(A->mem, a_elems);
            const auto bbits = le_u16(B->mem, b_elems);
            std::vector<uint16_t> cbits(c_elems, 0);
            for (size_t row = 0; row < layout.m; ++row) {
                for (size_t col = 0; col < layout.logical_n(); ++col) {
                    float acc = 0.0f;
                    for (size_t k = 0; k < layout.k; ++k) {
                        const float av = bf16_to_float(abits[layout.a(row, k)]);
                        const float wv = bf16_to_float(bbits[layout.b(k, col)]);
                        acc += av * wv; // contract: K FP32 accumulation; dyadic test data is exact
                    }
                    const float bias = bf16_to_float(bbits[layout.bias(col)]);
                    uint16_t out = 0;
                    if (mutation == Mutation::NoBias) {
                        out = float_to_bf16(acc);
                    } else if (mutation == Mutation::PostRoundBias) {
                        out = float_to_bf16(bf16_to_float(float_to_bf16(acc)) + bias);
                    } else {
                        out = float_to_bf16(acc + bias);
                    }
                    cbits[layout.c(row, col)] = out;
                }
            }
            C->mem.resize(layout.c_bytes(), 0);
            for (size_t i = 0; i < cbits.size(); ++i) {
                C->mem[i * 2] = uint8_t(cbits[i] & 0xffu);
                C->mem[i * 2 + 1] = uint8_t(cbits[i] >> 8u);
            }
        }
        const uint64_t run = next_run++;
        runs.emplace(run, RunRec{});
        out_run = run;
        err.clear();
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t, uint32_t, std::string &err) override {
        ++wait_calls;
        if (wait_result == HostWaitResult::Error) {
            err = "injected wait error";
            return HostWaitResult::Error;
        }
        if (wait_result == HostWaitResult::Timeout) {
            err = "injected wait timeout";
            return HostWaitResult::Timeout;
        }
        err.clear();
        return HostWaitResult::Completed;
    }
    hm_audio_status_t abort_run(uint64_t, std::string &) override {
        ++abort_calls;
        return HM_AUDIO_OK;
    }
    HostWaitResult drain_run(uint64_t, uint32_t, std::string &err) override {
        ++drain_calls;
        if (wait_result == HostWaitResult::Timeout) {
            err = "injected drain timeout";
            return HostWaitResult::Timeout;
        }
        err.clear();
        return HostWaitResult::Completed;
    }
    void destroy_bo(uint64_t bo) override {
        ++destroy_calls;
        bos.erase(bo);
    }
    void release_run(uint64_t run) override {
        ++release_run_calls;
        runs.erase(run);
    }
};

struct Fixture {
    FakeBiasHost fake;
    ClockState clock;
    XrtAotExecutor exec;
    std::unique_ptr<BiasGemmRuntime> rt;
};

ExecutionClock make_clock(ClockState &c) {
    ExecutionClock clk;
    clk.now_ns = fake_now;
    clk.sleep_ns = fake_sleep;
    clk.user = &c;
    return clk;
}

bool setup_fixture(Fixture &f, uint32_t cols, const BiasGemmLimits &limits, bool initialize_rt,
                   std::string &err) {
    f.exec.set_host_api(&f.fake);
    XrtExecutionConfig cfg;
    cfg.clock = make_clock(f.clock);
    if (f.exec.configure(cfg, err) != HM_AUDIO_OK) return false;
    AotManifest m = make_manifest();
    if (f.exec.initialize("/fake/aot", m, err) != HM_AUDIO_OK) return false;
    if (f.exec.load_bias_gemm_unit(cols, "xclbin", sha('b'), "switches", err) != HM_AUDIO_OK)
        return false;
    f.rt = std::make_unique<BiasGemmRuntime>(f.exec, limits);
    if (!initialize_rt) return true;
    return f.rt->initialize(cols, err) == HM_AUDIO_OK;
}

void write_b_bo(Fixture &f, uint64_t bo, const std::vector<uint16_t> &bits, std::string &err) {
    std::vector<uint8_t> raw(bits.size() * 2u);
    for (size_t i = 0; i < bits.size(); ++i) {
        raw[i * 2] = uint8_t(bits[i] & 0xffu);
        raw[i * 2 + 1] = uint8_t(bits[i] >> 8u);
    }
    CHECK(f.exec.write_bo_range(bo, 0, raw.data(), raw.size(), err) == HM_AUDIO_OK);
}

// ---------------------------------------------------------------------------
// ABI, derivation, and manifest shape tests
// ---------------------------------------------------------------------------
void test_abi_plan_and_frontend() {
    std::string err;
    const KernelAbi abi = bias_gemm_kernel_abi();
    CHECK(validate_bias_gemm_kernel_abi(abi, err));
    CHECK(abi.kernel_name == "HM_BIAS" && abi.args.size() == 6u);
    CHECK(abi.args[0].byte_offset == 0x00 && abi.args[1].byte_offset == 0x08 &&
          abi.args[2].byte_offset == 0x10 && abi.args[3].byte_offset == 0x14 &&
          abi.args[4].byte_offset == 0x1c && abi.args[5].byte_offset == 0x24);
    CHECK(abi.args[1].memory_group == 1 && abi.args[3].memory_group == 3 &&
          abi.args[4].memory_group == 4 && abi.args[5].memory_group == 5);
    CHECK(abi.args[1].bo_flag == KernelBoFlag::Cacheable &&
          abi.args[3].bo_flag == KernelBoFlag::HostOnly &&
          abi.args[4].bo_flag == KernelBoFlag::HostOnly &&
          abi.args[5].bo_flag == KernelBoFlag::HostOnly);

    KernelAbi bad = abi;
    bad.kernel_name = "MLIR_AIE";
    CHECK(!validate_bias_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args[3].byte_offset = 0x18;
    CHECK(!validate_bias_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args[4].bo_flag = KernelBoFlag::Normal;
    CHECK(!validate_bias_gemm_kernel_abi(bad, err));
    bad = abi;
    bad.args[5].memory_group = 6;
    CHECK(!validate_bias_gemm_kernel_abi(bad, err));

    HostUnitInfo info;
    info.kernel_name = "HM_BIAS";
    info.arg_count = 6;
    info.arg_metadata_known = true;
    info.arg_is_buffer = {false, true, false, true, true, true};
    info.arg_group_ids = {-1, 1, -1, 3, 4, 5};
    CHECK(validate_bias_gemm_bank_groups(info, err));
    info.arg_group_ids[3] = 2;
    CHECK(!validate_bias_gemm_bank_groups(info, err));
    info.arg_group_ids.clear();
    CHECK(!validate_bias_gemm_bank_groups(info, err));
    info.arg_group_ids = {-1, 1, -1, 3, 4, 5};
    info.kernel_name = "MLIR_AIE";
    CHECK(!validate_bias_gemm_bank_groups(info, err));

    uint32_t m_valid = 0, m_pad = 0;
    CHECK(bias_gemm_mpad_for_valid_mel(1, m_valid, m_pad, err) && m_valid == 1 && m_pad == 16);
    CHECK(bias_gemm_mpad_for_valid_mel(128, m_valid, m_pad, err) && m_valid == 16 && m_pad == 16);
    CHECK(bias_gemm_mpad_for_valid_mel(129, m_valid, m_pad, err) && m_valid == 17 && m_pad == 32);
    CHECK(bias_gemm_mpad_for_valid_mel(512, m_valid, m_pad, err) && m_valid == 64 && m_pad == 64);
    CHECK(bias_gemm_mpad_for_valid_mel(3501, m_valid, m_pad, err) && m_valid == 438 && m_pad == 448);
    CHECK(!bias_gemm_mpad_for_valid_mel(0, m_valid, m_pad, err));
    CHECK(!bias_gemm_mpad_for_valid_mel(3502, m_valid, m_pad, err));
    uint32_t chunk_mpad = 0;
    CHECK(bias_gemm_mpad_for_chunk(1, chunk_mpad, err) && chunk_mpad == 16);
    CHECK(bias_gemm_mpad_for_chunk(209, chunk_mpad, err) && chunk_mpad == 448);
    CHECK(!bias_gemm_mpad_for_chunk(449, chunk_mpad, err));

    BiasGemmFrontendPlan p1;
    CHECK(bias_gemm_frontend_plan(BiasGemmFrontendKind::FirstConv9x256, 100, p1, err));
    CHECK(p1.m_total == 3200 && p1.chunks.size() == 8u);
    CHECK(p1.chunks.back().offset_m == 3136 && p1.chunks.back().valid_m == 64 &&
          p1.chunks.back().m_padded == 64);
    BiasGemmFrontendPlan p2;
    CHECK(bias_gemm_frontend_plan(BiasGemmFrontendKind::PointwiseStage1, 100, p2, err));
    CHECK(p2.m_total == 800 && p2.chunks.size() == 2u && p2.chunks.back().m_padded == 448);
    BiasGemmFrontendPlan p3;
    CHECK(bias_gemm_frontend_plan(BiasGemmFrontendKind::PointwiseStage2, 100, p3, err));
    CHECK(p3.m_total == 208 && p3.chunks.size() == 1u && p3.chunks.back().m_padded == 208);
    BiasGemmFrontendPlan p35a, p35b, p35c;
    CHECK(bias_gemm_frontend_plan(BiasGemmFrontendKind::FirstConv9x256, 3501, p35a, err));
    CHECK(bias_gemm_frontend_plan(BiasGemmFrontendKind::PointwiseStage1, 3501, p35b, err));
    CHECK(bias_gemm_frontend_plan(BiasGemmFrontendKind::PointwiseStage2, 3501, p35c, err));
    CHECK(p35a.m_total == 112064 && p35a.chunks.size() == 251u);
    CHECK(p35b.m_total == 28032 && p35b.chunks.size() == 63u);
    CHECK(p35c.m_total == 7008 && p35c.chunks.size() == 16u);
    CHECK(p35a.chunks.size() + p35b.chunks.size() + p35c.chunks.size() == 330u);
    for (const auto *p : {&p35a, &p35b, &p35c}) {
        uint64_t covered = 0;
        for (const auto &c : p->chunks) {
            CHECK(c.valid_m >= 1 && c.valid_m <= 448 && c.offset_m == covered);
            uint32_t want = 0;
            CHECK(bias_gemm_mpad_for_chunk(c.valid_m, want, err) && c.m_padded == want);
            covered += c.valid_m;
        }
        CHECK(covered == p->m_total);
    }
    CHECK(!bias_gemm_frontend_plan(BiasGemmFrontendKind::FirstConv9x256, 0, p1, err));
    CHECK(!bias_gemm_frontend_plan(BiasGemmFrontendKind::FirstConv9x256, 3502, p1, err));

    for (uint32_t cols : {1u, 2u}) {
        const auto shapes = bias_gemm_manifest_shapes(cols);
        CHECK(shapes.size() == 48u);
        for (const auto &s : shapes) {
            bias::Layout layout{0, 0, 0, 0};
            CHECK(bias_gemm_valid_shape(cols, s, layout, err));
            std::string key;
            CHECK(bias_gemm_shape_key(s, key));
            CHECK(key.rfind("m" + std::to_string(s.m_padded) + "_k" + std::to_string(s.k_valid) +
                                "_n" + std::to_string(s.n_padded),
                            0) == 0);
        }
    }
    CHECK(bias_gemm_manifest_shapes(3).empty());
    BiasGemmShapeSpec bad_shape{17, 9, 256};
    bias::Layout bad_layout{0, 0, 0, 0};
    CHECK(!bias_gemm_valid_shape(1, bad_shape, bad_layout, err));
    CHECK(!bias_gemm_valid_shape(1, BiasGemmShapeSpec{16, 9, 15104}, bad_layout, err));
    CHECK(bias_gemm_valid_shape(1, BiasGemmShapeSpec{16, 768, 15104}, bad_layout, err) &&
          bad_layout.logical_n() == 14965u);

    const auto &plan = bias_gemm_plan_table();
    uint32_t total = 0;
    for (const auto &e : plan) total += e.count;
    CHECK(total == 221u);
    CHECK(plan[0].count == 96u && plan[0].priority == BiasGemmPriority::Ffn);
    CHECK(plan[1].count == 48u && plan[1].priority == BiasGemmPriority::Ffn);
    CHECK(plan[2].count == 48u && plan[2].priority == BiasGemmPriority::PointwiseOutput);
    CHECK(plan[3].count == 24u && plan[3].priority == BiasGemmPriority::PointwiseOutput);
    CHECK(plan[4].k_valid == 768u && plan[4].n_padded == 15104u);
    CHECK(plan[5].k_valid == 4096u && plan[5].n_padded == 768u);
    CHECK(plan[6].frontend && plan[6].frontend_kind == BiasGemmFrontendKind::FirstConv9x256);
    CHECK(plan[7].frontend_kind == BiasGemmFrontendKind::PointwiseStage1);
    CHECK(plan[8].frontend_kind == BiasGemmFrontendKind::PointwiseStage2);
}

// ---------------------------------------------------------------------------
// Packing, bias placement, padded-row cropping, and mutation/parity oracle
// ---------------------------------------------------------------------------
std::vector<uint16_t> reference_biased_gemm(const bias::Layout &layout, const uint16_t *w,
                                            const uint16_t *bias, const uint16_t *a,
                                            uint32_t m_valid, bool post_round_bias,
                                            bool omit_bias) {
    std::vector<uint16_t> out(size_t(m_valid) * layout.logical_n(), 0);
    for (uint32_t row = 0; row < m_valid; ++row) {
        for (uint32_t col = 0; col < layout.logical_n(); ++col) {
            float acc = 0.0f;
            for (size_t k = 0; k < layout.k; ++k) {
                acc += bf16_to_float(a[row * layout.k + k]) *
                       bf16_to_float(w[size_t(col) * layout.k + k]);
            }
            if (omit_bias) {
                out[size_t(row) * layout.logical_n() + col] = float_to_bf16(acc);
            } else if (post_round_bias) {
                out[size_t(row) * layout.logical_n() + col] =
                    float_to_bf16(bf16_to_float(float_to_bf16(acc)) + bf16_to_float(bias[col]));
            } else {
                out[size_t(row) * layout.logical_n() + col] =
                    float_to_bf16(acc + bf16_to_float(bias[col]));
            }
        }
    }
    return out;
}

void test_packing_and_mutations() {
    std::string err;
    // K=9 -> Kpad=64; verify bias tail in each n-tile's only chunk and zero padding.
    bias::Layout l{1, 16, 9, 256};
    CHECK(l.valid());
    std::vector<uint16_t> w(256u * 9u);
    std::vector<uint16_t> bias(256u);
    for (size_t i = 0; i < w.size(); ++i) w[i] = float_to_bf16(float(int(i % 7) - 3) * 0.25f);
    for (size_t i = 0; i < bias.size(); ++i) bias[i] = float_to_bf16(float(int(i % 5) - 2) * 0.5f);
    const auto w_snapshot = w;
    const auto bias_snapshot = bias;
    std::vector<uint16_t> packed;
    CHECK(pack_bias_gemm_weights(l, w.data(), bias.data(), packed, err));
    CHECK(packed.size() == l.b_bytes() / 2u);
    CHECK(w == w_snapshot && bias == bias_snapshot);
    for (size_t n = 0; n < 256u; ++n) {
        CHECK(packed[l.bias(n)] == bias[n]);
        for (size_t k = 0; k < 9u; ++k) CHECK(packed[l.b(k, n)] == w[n * 9u + k]);
        for (size_t k = 9u; k < 64u; ++k) CHECK(packed[l.b(k, n)] == 0u);
    }
    size_t nonzero_extra = 0;
    for (size_t chunk = 0; chunk < packed.size() / 4160u; ++chunk) {
        for (size_t j = 4096u; j < 4160u; ++j) {
            if (packed[chunk * 4160u + j] != 0u) ++nonzero_extra;
        }
    }
    size_t nonzero_bias = 0;
    for (uint16_t v : bias) if (v != 0u) ++nonzero_bias;
    CHECK(nonzero_extra == nonzero_bias);

    // K=256 -> 4 K tiles; bias must appear only in the final K chunk extra slots.
    bias::Layout l256{2, 16, 256, 256};
    CHECK(l256.valid());
    std::vector<uint16_t> w256(256u * 256u, float_to_bf16(0.0f));
    std::vector<uint16_t> b256(256u, float_to_bf16(0.5f));
    for (size_t i = 0; i < w256.size(); ++i) w256[i] = float_to_bf16(float(int(i % 3) - 1));
    std::vector<uint16_t> p256;
    CHECK(pack_bias_gemm_weights(l256, w256.data(), b256.data(), p256, err));
    CHECK(p256.size() == l256.b_bytes() / 2u);
    for (size_t chunk = 0; chunk < p256.size() / 4160u; ++chunk) {
        const size_t k_tile = chunk % 4u;
        const size_t extra_nonzero = [&]() {
            size_t c = 0;
            for (size_t j = 4096u; j < 4160u; ++j)
                if (p256[chunk * 4160u + j] != 0u) ++c;
            return c;
        }();
        if (k_tile == 3u) CHECK(extra_nonzero == 64u);
        else CHECK(extra_nonzero == 0u);
    }
    for (size_t n = 0; n < 256u; ++n) CHECK(p256[l256.bias(n)] == b256[n]);

    // CTC padded N: logical_n=14965, padded rows/columns zero.
    bias::Layout ctc{1, 16, 768, 15104};
    CHECK(ctc.valid() && ctc.logical_n() == 14965u);
    CHECK(ctc.b_bytes() == 2ull * 15104ull * (ctc.padded_k() / 64ull) * 65ull);
    CHECK(ctc.b_bytes() == 2ull * 15104ull * 12ull * 65ull);

    // Activation pack zero-pads rows/inner; output unpack crops valid rows/columns.
    std::vector<uint16_t> a(5u * 9u);
    for (size_t i = 0; i < a.size(); ++i) a[i] = uint16_t(0x3f80u + i);
    std::vector<uint16_t> ap;
    CHECK(pack_bias_gemm_activation(l, a.data(), 5, ap, err));
    CHECK(ap.size() == l.a_bytes() / 2u);
    for (size_t r = 0; r < 5u; ++r)
        for (size_t k = 0; k < 9u; ++k) CHECK(ap[l.a(r, k)] == a[r * 9u + k]);
    for (size_t r = 0; r < l.m; ++r) {
        if (r < 5u) {
            for (size_t k = 9u; k < 64u; ++k) CHECK(ap[l.a(r, k)] == 0u);
        } else {
            for (size_t k = 0; k < 64u; ++k) CHECK(ap[l.a(r, k)] == 0u);
        }
    }
    std::vector<uint16_t> cpack(l.c_bytes() / 2u, 0);
    for (size_t r = 0; r < l.m; ++r)
        for (size_t c = 0; c < l.n; ++c) cpack[l.c(r, c)] = uint16_t(0x1000u + r * 64u + c);
    std::vector<uint16_t> unpacked;
    CHECK(unpack_bias_gemm_output(l, cpack.data(), 5, unpacked, err));
    CHECK(unpacked.size() == 5u * 256u);
    for (size_t r = 0; r < 5u; ++r)
        for (size_t c = 0; c < 256u; ++c)
            CHECK(unpacked[r * 256u + c] == uint16_t(0x1000u + r * 64u + c));
    CHECK(!unpack_bias_gemm_output(l, cpack.data(), 0, unpacked, err));
    CHECK(!unpack_bias_gemm_output(l, cpack.data(), 17, unpacked, err));

    // Mutation oracle: fused FP32 acc + bias + one RNE differs from rounding acc first.
    // acc = 1 + 2^-8, bias = 2^-9: fused -> 1.0078125, post-round -> 1.0.
    const uint16_t bits_one = float_to_bf16(1.0f);
    const uint16_t bits_one_256 = float_to_bf16(1.0f / 256.0f);
    const uint16_t bits_bias = float_to_bf16(1.0f / 512.0f);
    std::vector<uint16_t> mut_w(9u, float_to_bf16(0.0f));
    mut_w[0] = bits_one;
    mut_w[1] = bits_one_256;
    std::vector<uint16_t> mut_bias(1u, bits_bias);
    std::vector<uint16_t> mut_a(9u, float_to_bf16(0.0f));
    mut_a[0] = bits_one;
    mut_a[1] = bits_one;
    bias::Layout tiny{1, 16, 9, 256}; // reference helper uses generic W rows; use direct scalar check
    (void)tiny;
    float acc = 1.0f + 1.0f / 256.0f;
    const uint16_t fused = float_to_bf16(acc + 1.0f / 512.0f);
    const uint16_t post = float_to_bf16(bf16_to_float(float_to_bf16(acc)) + 1.0f / 512.0f);
    CHECK(fused != post);
    CHECK(fused == float_to_bf16(1.0f + 1.0f / 128.0f)); // 1.0078125
    (void)mut_w;
    (void)mut_bias;
    (void)mut_a;
}

// ---------------------------------------------------------------------------
// Runtime parity, multi-row, DPM0, timeout/partition, memory budget, and context cap
// ---------------------------------------------------------------------------
void test_runtime_parity_and_caps() {
    std::string err;
    BiasGemmLimits limits;
    Fixture f;
    CHECK(setup_fixture(f, 1, limits, true, err));
    CHECK(f.rt->is_open() && f.rt->cols() == 1u);

    BiasGemmShapeSpec s16{16, 9, 256};
    uint32_t shape16 = 0, dup_shape = 0;
    CHECK(f.rt->register_shape(s16, shape16, err) == HM_AUDIO_OK);
    CHECK(f.rt->register_shape(s16, dup_shape, err) == HM_AUDIO_ERR_INVALID);
    BiasGemmShapeSpec s32{32, 9, 256};
    uint32_t shape32 = 0;
    CHECK(f.rt->register_shape(s32, shape32, err) == HM_AUDIO_OK);

    std::vector<uint16_t> w(256u * 9u, float_to_bf16(0.0f));
    std::vector<uint16_t> bias(256u, float_to_bf16(0.0f));
    // Fused FP32 acc+bias vs post-BF16 bias differ for this exact pair.
    w[0] = float_to_bf16(1.0f);
    w[1] = float_to_bf16(1.0f / 256.0f);
    bias[0] = float_to_bf16(1.0f / 512.0f);
    std::vector<uint16_t> packed_b;
    bias::Layout layout1{1, 16, 9, 256};
    CHECK(pack_bias_gemm_weights(layout1, w.data(), bias.data(), packed_b, err));
    uint64_t bo_b = 0, bo_a16 = 0, bo_c16 = 0, bo_a32 = 0, bo_c32 = 0;
    CHECK(f.rt->allocate_weights(shape16, bo_b, err) == HM_AUDIO_OK);
    write_b_bo(f, bo_b, packed_b, err);
    CHECK(f.rt->bind_weights(shape16, bo_b, err) == HM_AUDIO_OK);
    CHECK(f.rt->bind_weights(shape32, bo_b, err) == HM_AUDIO_OK); // share B across M
    CHECK(f.rt->allocate_activation(shape16, bo_a16, err) == HM_AUDIO_OK);
    CHECK(f.rt->allocate_output(shape16, bo_c16, err) == HM_AUDIO_OK);
    CHECK(f.rt->allocate_activation(shape32, bo_a32, err) == HM_AUDIO_OK);
    CHECK(f.rt->allocate_output(shape32, bo_c32, err) == HM_AUDIO_OK);

    const uint8_t sw[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    CHECK(f.rt->prepare_switches(shape16, sw, sizeof(sw), err) == HM_AUDIO_OK);
    CHECK(f.rt->prepare_switches(shape32, sw, sizeof(sw), err) == HM_AUDIO_OK);
    BiasGemmMemoryReport r0 = f.rt->memory_report();
    CHECK(r0.weight_bo_bytes == layout1.b_bytes());
    CHECK(r0.resident_b_bytes == layout1.b_bytes());
    CHECK(r0.bound_weight_count == 1u);
    CHECK(r0.instr_bo_bytes == 2u * sizeof(sw));
    CHECK(r0.host_bo_bytes == r0.weight_bo_bytes + r0.activation_bo_bytes + r0.output_bo_bytes +
                                  r0.instr_bo_bytes);

    // Multi-row parity, padded-row cropping, and budget/DMA counters.
    const uint32_t m_valid = 5;
    std::vector<uint16_t> a(m_valid * 9u, float_to_bf16(0.0f));
    a[0] = float_to_bf16(1.0f);
    a[1] = float_to_bf16(1.0f);
    CHECK(f.rt->pack_activation(shape16, bo_a16, a.data(), m_valid, err) == HM_AUDIO_OK);
    f.fake.compute_bias = true;
    f.fake.layout = layout1;
    f.fake.mutation = FakeBiasHost::Mutation::None;
    const uint64_t paced0 = f.exec.pacing_bytes_accounted();
    const int launches0 = f.fake.launch_calls;
    f.fake.syncs.clear();
    CHECK(f.rt->execute(shape16, bo_b, bo_a16, bo_c16, err) == HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == launches0 + 1);
    CHECK(f.fake.syncs.size() == 2u);
    CHECK(f.fake.syncs[0].dir == DmaDirection::ToDevice && f.fake.syncs[0].size == layout1.a_bytes());
    CHECK(f.fake.syncs[1].dir == DmaDirection::FromDevice && f.fake.syncs[1].size == layout1.c_bytes());
    CHECK(f.exec.pacing_bytes_accounted() - paced0 ==
          layout1.a_bytes() + layout1.b_bytes() + layout1.c_bytes());
    BiasGemmMemoryReport r1 = f.rt->memory_report();
    CHECK(r1.last_dma_bytes == layout1.a_bytes() + layout1.c_bytes());
    CHECK(r1.dma_bytes_total == r1.last_dma_bytes);
    CHECK(r1.load_dma_bytes_total ==
          layout1.b_bytes() + 2u * sizeof(sw));
    std::vector<uint16_t> out;
    CHECK(f.rt->read_output(shape16, bo_c16, m_valid, out, err) == HM_AUDIO_OK);
    const auto expected = reference_biased_gemm(layout1, w.data(), bias.data(), a.data(), m_valid,
                                                false, false);
    CHECK(out == expected);
    // Fake C memory for a padded row contains bias (kernel contract), but read_output crops it.
    const auto &cmem = f.fake.bos.at(bo_c16).mem;
    CHECK(cmem.size() == layout1.c_bytes());
    const size_t pad_idx = layout1.c(5, 7);
    const uint16_t pad_bits = uint16_t(cmem[pad_idx * 2]) | (uint16_t(cmem[pad_idx * 2 + 1]) << 8u);
    CHECK(pad_bits == bias[7]);
    CHECK(out.size() == m_valid * 256u);

    // Same B panel reused for M32 shape; no extra B sync/resident bytes.
    const uint32_t m32_valid = 17;
    std::vector<uint16_t> a32(m32_valid * 9u);
    for (size_t i = 0; i < a32.size(); ++i) a32[i] = float_to_bf16(float(int(i % 3) - 1) * 0.25f);
    CHECK(f.rt->pack_activation(shape32, bo_a32, a32.data(), m32_valid, err) == HM_AUDIO_OK);
    f.fake.layout = bias::Layout{1, 32, 9, 256};
    f.fake.syncs.clear();
    CHECK(f.rt->execute(shape32, bo_b, bo_a32, bo_c32, err) == HM_AUDIO_OK);
    CHECK(f.fake.syncs.size() == 2u);
    std::vector<uint16_t> out32;
    CHECK(f.rt->read_output(shape32, bo_c32, m32_valid, out32, err) == HM_AUDIO_OK);
    const auto expected32 = reference_biased_gemm(bias::Layout{1, 32, 9, 256}, w.data(), bias.data(),
                                                  a32.data(), m32_valid, false, false);
    CHECK(out32 == expected32);
    BiasGemmMemoryReport r2 = f.rt->memory_report();
    CHECK(r2.resident_b_bytes == layout1.b_bytes());
    CHECK(r2.bound_weight_count == 1u);
    const bias::Layout layout32{1, 32, 9, 256};
    CHECK(r2.dma_bytes_total == (layout1.a_bytes() + layout1.c_bytes()) +
                                     (layout32.a_bytes() + layout32.c_bytes()));

    // Mutation: post-round bias and omitted bias must differ from fused parity expected.
    f.fake.layout = layout1;
    f.fake.mutation = FakeBiasHost::Mutation::PostRoundBias;
    CHECK(f.rt->execute(shape16, bo_b, bo_a16, bo_c16, err) == HM_AUDIO_OK);
    std::vector<uint16_t> mutated;
    CHECK(f.rt->read_output(shape16, bo_c16, m_valid, mutated, err) == HM_AUDIO_OK);
    CHECK(mutated != expected);
    f.fake.mutation = FakeBiasHost::Mutation::NoBias;
    CHECK(f.rt->execute(shape16, bo_b, bo_a16, bo_c16, err) == HM_AUDIO_OK);
    CHECK(f.rt->read_output(shape16, bo_c16, m_valid, mutated, err) == HM_AUDIO_OK);
    CHECK(mutated != expected);
    f.fake.mutation = FakeBiasHost::Mutation::None;

    // Timeout path latches executor fault and rejects further dispatch.
    f.fake.wait_result = HostWaitResult::Timeout;
    const int launches_before_timeout = f.fake.launch_calls;
    CHECK(f.rt->execute(shape16, bo_b, bo_a16, bo_c16, err) == HM_AUDIO_ERR_BACKEND);
    CHECK(f.exec.faulted() && f.rt->faulted());
    CHECK(f.fake.launch_calls == launches_before_timeout + 1);
    CHECK(f.fake.abort_calls == 1 && f.fake.drain_calls == 1);
    CHECK(f.rt->execute(shape16, bo_b, bo_a16, bo_c16, err) == HM_AUDIO_ERR_BACKEND);
    CHECK(f.fake.launch_calls == launches_before_timeout + 1);
    f.rt->close();
    CHECK(!f.rt->is_open());
    CHECK(f.rt->memory_report().host_bo_bytes == 0u);

    // Real final package switches accepted by prepare_switches (structural host check).
    if (const char *dir = std::getenv("HALOMESH_BIAS_FINAL_DIR")) {
        std::string base = dir;
        if (base.back() != '/') base.push_back('/');
        for (uint32_t cols : {1u, 2u}) {
            Fixture pkg;
            CHECK(setup_fixture(pkg, cols, limits, true, err));
            const auto shapes = bias_gemm_manifest_shapes(cols);
            CHECK(shapes.size() == 48u);
            for (const auto &spec : shapes) {
                std::string key;
                CHECK(bias_gemm_shape_key(spec, key));
                uint32_t sid = 0;
                CHECK(pkg.rt->register_shape(spec, sid, err) == HM_AUDIO_OK);
                const std::string path = base + "bias_gemm/enc_" + std::to_string(cols) +
                                         "col_" + key + ".switches";
                CHECK(pkg.rt->prepare_switches_from_file(sid, path, err) == HM_AUDIO_OK);
            }
        }
    }
}

void test_limits_bank_partition_and_context_activation() {
    std::string err;
    BiasGemmLimits limits;

    // Exact bank groups missing/wrong fail closed at slot-8 load.
    {
        Fixture f;
        f.fake.bias_group_ids[3] = 2;
        CHECK(!setup_fixture(f, 1, limits, false, err));
        CHECK(f.fake.unload_calls == 1);
        CHECK(!f.exec.is_ready() || f.exec.load_bias_gemm_unit(1, "xclbin", sha('b'), "sw", err) !=
                                      HM_AUDIO_OK);
    }
    {
        Fixture f;
        f.fake.bias_group_ids.clear();
        CHECK(!setup_fixture(f, 1, limits, false, err));
        CHECK(f.fake.unload_calls == 1);
    }
    // Partition metadata mismatch rejects load; one chosen cols per context.
    {
        Fixture f;
        f.fake.bias_partition_cols = 1;
        CHECK(setup_fixture(f, 2, limits, false, err) == false);
        CHECK(f.fake.unload_calls == 1);
    }
    {
        Fixture f;
        f.fake.bias_partition_cols = 2;
        CHECK(setup_fixture(f, 2, limits, false, err));
        CHECK(f.exec.load_bias_gemm_unit(1, "xclbin", sha('b'), "sw", err) ==
              HM_AUDIO_ERR_INVALID);
        CHECK(f.rt->initialize(1, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.rt->initialize(2, err) == HM_AUDIO_OK);
    }

    // Host BO cap vs resident B cap vs per-call DMA cap are independent.
    {
        BiasGemmLimits cap;
        cap.max_host_bo_bytes = 4096;
        Fixture f;
        CHECK(setup_fixture(f, 1, cap, true, err));
        uint32_t sid = 0;
        CHECK(f.rt->register_shape(BiasGemmShapeSpec{16, 9, 256}, sid, err) == HM_AUDIO_OK);
        uint64_t b = 0;
        CHECK(f.rt->allocate_weights(sid, b, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.fake.create_calls == 0);
        CHECK(f.rt->prepare_switches(sid, reinterpret_cast<const uint8_t *>("12345678"), 8,
                                     err) == HM_AUDIO_OK);
        uint64_t a = 0;
        CHECK(f.rt->allocate_activation(sid, a, err) == HM_AUDIO_OK);
    }
    {
        BiasGemmLimits cap;
        cap.max_dma_bytes_per_call = 16;
        Fixture f;
        CHECK(setup_fixture(f, 1, cap, true, err));
        uint32_t sid = 0;
        CHECK(f.rt->register_shape(BiasGemmShapeSpec{16, 9, 256}, sid, err) == HM_AUDIO_OK);
        const uint8_t sw[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(f.rt->prepare_switches(sid, sw, sizeof(sw), err) == HM_AUDIO_OK);
        std::vector<uint16_t> w(256u * 9u, float_to_bf16(0.0f));
        std::vector<uint16_t> bvec(256u, float_to_bf16(0.0f));
        bias::Layout l{1, 16, 9, 256};
        std::vector<uint16_t> pb;
        CHECK(pack_bias_gemm_weights(l, w.data(), bvec.data(), pb, err));
        uint64_t b = 0, a = 0, c = 0;
        CHECK(f.rt->allocate_weights(sid, b, err) == HM_AUDIO_OK);
        write_b_bo(f, b, pb, err);
        CHECK(f.rt->bind_weights(sid, b, err) == HM_AUDIO_OK);
        CHECK(f.rt->allocate_activation(sid, a, err) == HM_AUDIO_OK);
        CHECK(f.rt->allocate_output(sid, c, err) == HM_AUDIO_OK);
        std::vector<uint16_t> act(9u, 0);
        CHECK(f.rt->pack_activation(sid, a, act.data(), 1, err) == HM_AUDIO_OK);
        const int launches = f.fake.launch_calls;
        CHECK(f.rt->execute(sid, b, a, c, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.fake.launch_calls == launches);
    }
    {
        BiasGemmLimits cap;
        cap.max_resident_b_bytes = 1024;
        Fixture f;
        CHECK(setup_fixture(f, 1, cap, true, err));
        uint32_t sid = 0;
        CHECK(f.rt->register_shape(BiasGemmShapeSpec{16, 9, 256}, sid, err) == HM_AUDIO_OK);
        uint64_t b = 0;
        CHECK(f.rt->allocate_weights(sid, b, err) == HM_AUDIO_OK);
        CHECK(f.rt->bind_weights(sid, b, err) == HM_AUDIO_ERR_INVALID);
    }

    // Context activation cap: slot7 row-ops (1 col) + slot8 bias cols 1 or 2.
    auto setup_context = [&](Fixture &f, uint32_t cols, uint32_t bias_meta_cols,
                             uint32_t rowops_meta_cols) -> bool {
        f.fake.bias_partition_cols = bias_meta_cols;
        f.fake.rowops_partition_cols = rowops_meta_cols;
        f.exec.set_host_api(&f.fake);
        XrtExecutionConfig cfg;
        cfg.clock = make_clock(f.clock);
        if (f.exec.configure(cfg, err) != HM_AUDIO_OK) return false;
        AotManifest m = make_manifest();
        if (f.exec.initialize("/fake/aot", m, err) != HM_AUDIO_OK) return false;
        if (f.exec.load_rowops_unit("rowops.xclbin", sha('c'), "rowops.sw", err) != HM_AUDIO_OK)
            return false;
        if (f.exec.load_bias_gemm_unit(cols, "xclbin", sha('b'), "switches", err) != HM_AUDIO_OK)
            return false;
        return true;
    };
    {
        Fixture f;
        CHECK(setup_context(f, 1, 1, 1));
        ContextActivationRequest req;
        req.phase = ContextPhase::Decode;
        req.stock_dpm0_active = true;
        req.physical_col_cap = 2;
        req.active_slots = {XrtKernelSlot::RowOps, XrtKernelSlot::BiasGemm};
        ContextActivationReport rep;
        const int launches = f.fake.launch_calls;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_OK);
        CHECK(rep.declared_total_cols == 2u && rep.proven_total_cols == 2u && rep.all_proven);
        CHECK(rep.warning.empty());
        CHECK(f.fake.launch_calls == launches); // pure validation, no device mutation
        req.phase = ContextPhase::Encode;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
        req.phase = ContextPhase::Decode;
        req.physical_col_cap = 1;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
        req.physical_col_cap = 0;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
        req.physical_col_cap = 9;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
        req.physical_col_cap = 2;
        req.active_slots = {XrtKernelSlot::RowOps, XrtKernelSlot::RowOps};
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
        req.active_slots = {XrtKernelSlot::RowOps, XrtKernelSlot::Encoder1s, XrtKernelSlot::BiasGemm};
        // canonical Encoder1s declared 8 cols -> sum 10 > cap2
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
    }
    {
        Fixture f;
        CHECK(setup_context(f, 1, 0, 0)); // raw xclbin metadata unproven
        ContextActivationRequest req;
        req.phase = ContextPhase::Decode;
        req.stock_dpm0_active = false;
        req.require_proven = false;
        req.physical_col_cap = 2;
        req.active_slots = {XrtKernelSlot::RowOps, XrtKernelSlot::BiasGemm};
        ContextActivationReport rep;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_OK);
        CHECK(rep.declared_total_cols == 2u && !rep.all_proven);
        CHECK(!rep.warning.empty());
        // Production DPM0 or explicit require_proven hard-fails without metadata proof.
        req.stock_dpm0_active = true;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
        req.stock_dpm0_active = false;
        req.require_proven = true;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_NPU_UNAVAILABLE);
    }
    {
        Fixture f;
        CHECK(setup_context(f, 2, 2, 1));
        ContextActivationRequest req;
        req.phase = ContextPhase::Decode;
        req.stock_dpm0_active = false;
        req.physical_col_cap = 2;
        req.active_slots = {XrtKernelSlot::RowOps, XrtKernelSlot::BiasGemm};
        ContextActivationReport rep;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
        req.physical_col_cap = 3;
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_OK);
        CHECK(rep.declared_total_cols == 3u);
        req.stock_dpm0_active = true; // cap 3 > configured active_cols 2
        CHECK(f.exec.validate_context_activation(req, rep, err) == HM_AUDIO_ERR_INVALID);
    }
}

} // namespace

int main() {
    test_abi_plan_and_frontend();
    test_packing_and_mutations();
    test_runtime_parity_and_caps();
    test_limits_bank_partition_and_context_activation();
    std::printf("xdna2_bias_gemm_runtime: ok\n");
    return 0;
}
