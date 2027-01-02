#include "rowops_runtime.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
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
};

uint64_t fake_now(void *user) { return static_cast<FakeClock *>(user)->now_ns; }
bool fake_sleep(uint64_t delay, void *user) {
    static_cast<FakeClock *>(user)->now_ns += delay;
    return true;
}

std::string sha(char c) { return std::string(64, c); }

uint16_t load16(const std::vector<uint8_t> &v, size_t off) {
    return uint16_t(v[off]) | (uint16_t(v[off + 1]) << 8u);
}
uint32_t load32(const std::vector<uint8_t> &v, size_t off) {
    return uint32_t(v[off]) | (uint32_t(v[off + 1]) << 8u) | (uint32_t(v[off + 2]) << 16u) |
           (uint32_t(v[off + 3]) << 24u);
}
void store16(std::vector<uint8_t> &v, size_t off, uint16_t x) {
    v[off] = uint8_t(x & 0xffu);
    v[off + 1] = uint8_t((x >> 8u) & 0xffu);
}
void store32(std::vector<uint8_t> &v, size_t off, uint32_t x) {
    v[off] = uint8_t(x & 0xffu);
    v[off + 1] = uint8_t((x >> 8u) & 0xffu);
    v[off + 2] = uint8_t((x >> 16u) & 0xffu);
    v[off + 3] = uint8_t((x >> 24u) & 0xffu);
}

struct FakeHost final : XrtHostApi {
    struct Unit {
        HostUnitInfo info;
    };
    struct Bo {
        uint64_t size = 0;
        uint64_t unit = 0;
        uint32_t arg = 0;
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
    std::vector<uint8_t> last_b0, last_b1;
    uint32_t last_cmd_op = 0, last_cmd_width = 0, last_cmd_valid = 0, last_cmd_token = 0;
    uint64_t next_id = 1;
    uint64_t next_run = 1000;

    int init_calls = 0;
    int load_calls = 0;
    int unload_calls = 0;
    int create_calls = 0;
    int destroy_calls = 0;
    int write_calls = 0;
    int launch_calls = 0;
    int wait_calls = 0;
    int abort_calls = 0;
    int drain_calls = 0;
    int release_calls = 0;

    uint32_t rowops_arg_count = 6;
    uint32_t rowops_partition_cols = 1;
    std::string rowops_kernel_name = "HM_ROWOPS";
    std::vector<bool> rowops_arg_is_buffer = {false, true, false, true, true, true};
    bool rowops_metadata_known = true;

    bool fail_write = false;
    bool fail_sync = false;
    bool fail_launch = false;
    int fail_create_call = 0;
    HostWaitResult wait_result = HostWaitResult::Completed;
    uint32_t reply_status = 0;
    int64_t reply_op_override = -1;
    int64_t reply_count_override = -1;
    uint32_t reply_argmax = 123;
    bool reply_reserved_nonzero = false;

    hm_audio_status_t initialize_device(uint32_t device_index, std::string &err) override {
        (void)device_index;
        ++init_calls;
        err.clear();
        return HM_AUDIO_OK;
    }
    void shutdown_device() override {}

    hm_audio_status_t load_unit(const std::string &xclbin_path, const std::string &switches_path,
                                const std::string &kernel_name_hint, uint64_t &out_unit,
                                HostUnitInfo &out_info, std::string &err) override {
        (void)xclbin_path;
        (void)switches_path;
        ++load_calls;
        const uint64_t id = next_id++;
        Unit u;
        if (kernel_name_hint == "HM_ROWOPS") {
            u.info.kernel_name = rowops_kernel_name;
            u.info.arg_count = rowops_arg_count;
            u.info.arg_metadata_known = rowops_metadata_known;
            u.info.arg_is_buffer = rowops_arg_is_buffer;
            u.info.partition_cols = rowops_partition_cols;
        } else {
            u.info.kernel_name = kernel_name_hint;
            u.info.arg_count = 0;
            u.info.arg_metadata_known = false;
            u.info.partition_cols = 0;
        }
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
        if (fail_create_call > 0 && create_calls == fail_create_call) {
            err = "injected BO create failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        if (!units.count(unit) || size == 0) {
            err = "fake create_bo invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        Bo b;
        b.size = size;
        b.unit = unit;
        b.arg = arg_index;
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
        if (fail_write) {
            err = "injected BO write failure";
            return HM_AUDIO_ERR_BACKEND;
        }
        ++write_calls;
        auto &mem = memory[bo];
        if (mem.size() < offset + size) mem.resize(offset + size, 0u);
        std::memcpy(mem.data() + offset, data, size);
        if (it->second.arg == 3) last_b0 = mem;
        if (it->second.arg == 4) last_b1 = mem;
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
            err = "fake BO has no written bytes";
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
            if (err.empty()) err = "fake sync_bo invalid";
            return HM_AUDIO_ERR_INVALID;
        }
        if (fail_sync) {
            err = "injected BO sync failure";
            return HM_AUDIO_ERR_BACKEND;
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
        uint64_t bo0 = 0, bo1 = 0, bo2 = 0;
        for (const auto &b : invocation.buffers) {
            if (b.index == 3) bo0 = b.bo_handle;
            if (b.index == 4) bo1 = b.bo_handle;
            if (b.index == 5) bo2 = b.bo_handle;
        }
        const auto &m0 = memory[bo0];
        if (m0.size() < sizeof(rowops::Input)) {
            err = "fake missing bo0 command";
            return HM_AUDIO_ERR_BACKEND;
        }
        last_b0 = m0;
        if (memory.count(bo1)) last_b1 = memory[bo1];
        const uint32_t version = load32(m0, 0);
        last_cmd_op = load32(m0, 4);
        last_cmd_width = load32(m0, 8);
        last_cmd_valid = load32(m0, 12);
        last_cmd_token = load32(m0, 16);
        if (version != rowops::kVersion) {
            err = "fake command version invalid";
            return HM_AUDIO_ERR_BACKEND;
        }
        rowops::Command cmd{};
        cmd.version = version;
        cmd.op = rowops::Op(last_cmd_op);
        cmd.width = last_cmd_width;
        cmd.valid = last_cmd_valid;
        cmd.token = last_cmd_token;
        const uint32_t count = reply_count_override >= 0
                                   ? uint32_t(reply_count_override)
                                   : rowops::output_count(cmd);
        const uint32_t op = reply_op_override >= 0 ? uint32_t(reply_op_override) : last_cmd_op;
        std::vector<uint8_t> out(sizeof(rowops::Output), 0u);
        store32(out, 0, reply_status);
        store32(out, 4, op);
        store32(out, 8, count);
        store32(out, 12, reply_argmax);
        if (reply_reserved_nonzero) store32(out, 16, 1u);
        for (uint32_t i = 0; i < 4096u; ++i) {
            store16(out, sizeof(rowops::Reply) + size_t(i) * 2u, uint16_t(0x4100u + i));
        }
        memory[bo2] = std::move(out);
        out_run = next_run++;
        err.clear();
        return HM_AUDIO_OK;
    }
    HostWaitResult wait_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        (void)run;
        (void)timeout_ms;
        ++wait_calls;
        if (wait_result == HostWaitResult::Timeout) {
            err = "fake wait timeout";
            return HostWaitResult::Timeout;
        }
        if (wait_result == HostWaitResult::Error) {
            err = "fake wait error";
            return HostWaitResult::Error;
        }
        err.clear();
        return HostWaitResult::Completed;
    }
    hm_audio_status_t abort_run(uint64_t run, std::string &err) override {
        (void)run;
        ++abort_calls;
        err.clear();
        return HM_AUDIO_OK;
    }
    HostWaitResult drain_run(uint64_t run, uint32_t timeout_ms, std::string &err) override {
        (void)run;
        (void)timeout_ms;
        ++drain_calls;
        err.clear();
        return HostWaitResult::Completed;
    }
    void release_run(uint64_t run) override {
        (void)run;
        ++release_calls;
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
        m.buckets[i].xclbin.rel_path = "xclbins/b" + std::to_string(i) + ".xclbin";
        m.buckets[i].xclbin.sha256 = sha('a');
        m.buckets[i].switches.rel_path = "xclbins/s" + std::to_string(i) + ".switches";
        m.buckets[i].switches.sha256 = sha('c');
    }
    m.dec_one_xclbin.rel_path = "xclbins/dec.xclbin";
    m.dec_one_xclbin.sha256 = sha('b');
    m.dec_one_switches.rel_path = "xclbins/dec.switches";
    m.dec_one_switches.sha256 = sha('d');
    return m;
}

struct Fixture {
    FakeHost fake;
    FakeClock clock;
    XrtAotExecutor exec;
    std::unique_ptr<RowOpsRuntime> rt;
};

bool load_fixture(Fixture &f, const RowOpsLimits &limits, bool with_tables, bool initialize_rt,
                  std::string &err) {
    f.exec.set_host_api(&f.fake);
    XrtExecutionConfig cfg;
    ExecutionClock c;
    c.now_ns = fake_now;
    c.sleep_ns = fake_sleep;
    c.user = &f.clock;
    cfg.clock = c;
    if (f.exec.configure(cfg, err) != HM_AUDIO_OK) return false;
    AotManifest m = make_manifest();
    if (f.exec.initialize("/fake/aot", m, err) != HM_AUDIO_OK) return false;
    if (f.exec.load_rowops_unit("xclbins/rowops.xclbin", sha('e'), "xclbins/rowops.switches",
                                err) != HM_AUDIO_OK)
        return false;
    f.rt = std::make_unique<RowOpsRuntime>(f.exec, limits);
    if (!initialize_rt) return true;
    RowOpsInit init;
    init.instr_switches = {1, 2, 3, 4, 5, 6, 7, 8};
    if (with_tables) {
        init.silu_bf16.resize(4096);
        for (size_t i = 0; i < init.silu_bf16.size(); ++i) init.silu_bf16[i] = uint16_t(0x200u + i);
        init.sigmoid_f32.resize(16384);
        for (size_t i = 0; i < init.sigmoid_f32.size(); ++i) init.sigmoid_f32[i] = uint8_t(i);
    }
    return f.rt->initialize(init, err) == HM_AUDIO_OK;
}

RowOpsRowRequest make_req(rowops::Op op, uint32_t w, uint32_t v, uint32_t token, size_t xsz,
                          size_t ysz, uint16_t xfill = 0x3f80u, uint16_t yfill = 0x4000u) {
    RowOpsRowRequest r;
    r.op = op;
    r.width = w;
    r.valid = v;
    r.token = token;
    static std::vector<uint16_t> xs, ys;
    xs.assign(xsz, xfill);
    ys.assign(ysz, yfill);
    for (size_t i = 0; i < xs.size(); ++i) xs[i] = uint16_t(xfill + i);
    for (size_t i = 0; i < ys.size(); ++i) ys[i] = uint16_t(yfill + i);
    r.x = xs;
    r.y = ys;
    return r;
}

void expect_ok(Fixture &f, rowops::Op op, uint32_t w, uint32_t v, uint32_t token, size_t xsz,
               size_t ysz, bool check_tables = false) {
    std::string err;
    RowOpsRowRequest req = make_req(op, w, v, token, xsz, ysz);
    rowops::Command cmd{};
    cmd.version = rowops::kVersion;
    cmd.op = op;
    cmd.width = w;
    cmd.valid = v;
    cmd.token = token;
    const uint32_t expected = rowops::output_count(cmd);
    std::vector<uint16_t> out(expected, 0xdead);
    RowOpsRowResult result;
    const uint64_t paced_before = f.exec.pacing_bytes_accounted();
    const int launches_before = f.fake.launch_calls;
    f.fake.syncs.clear();
    CHECK(f.rt->execute_row(req, out, result, err) == HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == launches_before + 1);
    CHECK(f.exec.pacing_bytes_accounted() - paced_before ==
          sizeof(rowops::Input) + sizeof(rowops::Aux) + sizeof(rowops::Output));
    CHECK(f.fake.syncs.size() == 3u);
    CHECK(f.fake.syncs[0].dir == DmaDirection::ToDevice &&
          f.fake.syncs[0].size == sizeof(rowops::Input));
    CHECK(f.fake.syncs[1].dir == DmaDirection::ToDevice &&
          f.fake.syncs[1].size == sizeof(rowops::Aux));
    CHECK(f.fake.syncs[2].dir == DmaDirection::FromDevice &&
          f.fake.syncs[2].size == sizeof(rowops::Output));
    const KernelInvocation &inv = f.fake.invocations.back();
    CHECK(inv.scalars.size() == 2u && inv.scalars[0].index == 0 && inv.scalars[0].value == 3 &&
          inv.scalars[1].index == 2 && inv.scalars[1].value == 2u);
    CHECK(inv.buffers.size() == 4u);
    uint64_t first_unit = 0;
    for (size_t bi = 0; bi < inv.buffers.size(); ++bi) {
        const auto &b = inv.buffers[bi];
        const auto &bo = f.fake.bos.at(b.bo_handle);
        CHECK(bo.arg == b.index);
        CHECK(b.index == 1 || b.index == 3 || b.index == 4 || b.index == 5);
        CHECK(bo.flag == (b.index == 1 ? KernelBoFlag::Cacheable : KernelBoFlag::HostOnly));
        if (first_unit == 0) first_unit = bo.unit;
        else CHECK(bo.unit == first_unit);
        for (size_t bj = 0; bj < bi; ++bj) {
            CHECK(inv.buffers[bj].bo_handle != b.bo_handle);
        }
    }
    CHECK(f.fake.last_b0.size() == sizeof(rowops::Input));
    CHECK(f.fake.last_b1.size() == sizeof(rowops::Aux));
    CHECK(f.fake.last_cmd_op == uint32_t(op) && f.fake.last_cmd_width == w &&
          f.fake.last_cmd_valid == v && f.fake.last_cmd_token == token);
    CHECK(load32(f.fake.last_b0, 0) == rowops::kVersion);
    for (size_t i = 0; i < 11u; ++i) CHECK(load32(f.fake.last_b0, 20u + i * 4u) == 0u);
    for (size_t i = 0; i < std::min<size_t>(req.x.size(), 16384u); ++i) {
        CHECK(load16(f.fake.last_b0, 64u + i * 2u) == req.x[i]);
    }
    for (size_t i = 0; i < std::min<size_t>(req.y.size(), 8192u); ++i) {
        CHECK(load16(f.fake.last_b1, i * 2u) == req.y[i]);
    }
    if (check_tables) {
        if (op == rowops::Op::Silu || op == rowops::Op::SwiGlu) {
            for (size_t i = 0; i < 4096u; ++i) {
                CHECK(load16(f.fake.last_b1, 8192u + i * 2u) == uint16_t(0x200u + i));
            }
        } else if (op == rowops::Op::Glu) {
            for (size_t i = 0; i < 16384u; ++i) CHECK(f.fake.last_b1[i] == uint8_t(i));
        }
    }
    CHECK(result.valid_output_count == expected);
    if (op == rowops::Op::Argmax) {
        CHECK(result.argmax_id == f.fake.reply_argmax);
        CHECK(out.empty());
    } else {
        for (uint32_t i = 0; i < expected; ++i) {
            CHECK(out[i] == uint16_t(0x4100u + i));
        }
    }
}

void expect_invalid(Fixture &f, const RowOpsRowRequest &req, size_t out_size, std::string &err) {
    std::vector<uint16_t> out(out_size, 0xdead);
    RowOpsRowResult result;
    const int launches = f.fake.launch_calls;
    const int writes = f.fake.write_calls;
    const uint64_t paced = f.exec.pacing_bytes_accounted();
    CHECK(f.rt->execute_row(req, out, result, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.fake.launch_calls == launches);
    CHECK(f.fake.write_calls == writes);
    CHECK(f.exec.pacing_bytes_accounted() == paced);
    CHECK(f.fake.reply_status == 0);
}

void test_abi_and_initialization() {
    std::string err;
    const KernelAbi abi = rowops_kernel_abi();
    CHECK(validate_rowops_kernel_abi(abi, err));
    CHECK(abi.kernel_name == "HM_ROWOPS" && abi.args.size() == 6u);
    CHECK(abi.args[0].byte_offset == 0 && abi.args[1].byte_offset == 8 &&
          abi.args[2].byte_offset == 16 && abi.args[3].byte_offset == 20 &&
          abi.args[4].byte_offset == 28 && abi.args[5].byte_offset == 36);
    CHECK(abi.args[1].bo_flag == KernelBoFlag::Cacheable && abi.args[1].memory_group == 1);
    CHECK(abi.args[3].bo_flag == KernelBoFlag::HostOnly && abi.args[3].memory_group == 3);
    CHECK(abi.args[4].bo_flag == KernelBoFlag::HostOnly && abi.args[4].memory_group == 4);
    CHECK(abi.args[5].bo_flag == KernelBoFlag::HostOnly && abi.args[5].memory_group == 5);
    KernelAbi bad = abi;
    bad.args[3].bo_flag = KernelBoFlag::Cacheable;
    CHECK(!validate_rowops_kernel_abi(bad, err));
    bad = abi;
    bad.args[0].byte_offset = 4;
    CHECK(!validate_rowops_kernel_abi(bad, err));
    bad = abi;
    bad.kernel_name = "OTHER";
    CHECK(!validate_rowops_kernel_abi(bad, err));

    const uint64_t test_instr_bytes = 8u;
    const uint64_t test_fixed_bytes = kRowOpsDataBytes + test_instr_bytes;
    {
        RowOpsLimits too_small;
        too_small.max_aggregate_bytes = kRowOpsDataBytes + 4u;
        too_small.max_slice_bytes = 4u;
        Fixture f;
        CHECK(load_fixture(f, too_small, true, false, err));
        RowOpsInit init;
        init.instr_switches = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(f.rt->initialize(init, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.fake.create_calls == 0);
    }
    {
        Fixture f;
        RowOpsLimits limits;
        CHECK(load_fixture(f, limits, true, false, err));
        CHECK(f.fake.create_calls == 0);
        RowOpsInit bad;
        bad.silu_bf16.resize(10);
        CHECK(f.rt->initialize(bad, err) == HM_AUDIO_ERR_INVALID);
        bad = RowOpsInit{};
        bad.sigmoid_f32.resize(10);
        CHECK(f.rt->initialize(bad, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.fake.create_calls == 0);

        // Partial failure during fixed BO allocation cleans up already-owned BOs.
        RowOpsInit init;
        init.instr_switches = {1, 2, 3, 4, 5, 6, 7, 8};
        f.fake.fail_create_call = f.fake.create_calls + 3; // instr, bo0 succeed; bo1 fails
        CHECK(f.rt->initialize(init, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.create_calls == 3);
        CHECK(f.fake.destroy_calls == 2);
        CHECK(!f.rt->is_open());
        f.fake.fail_create_call = 0;
        f.fake.syncs.clear();
        CHECK(f.rt->initialize(init, err) == HM_AUDIO_OK);
        CHECK(f.rt->is_open());
        CHECK(f.rt->aggregate_bytes() == test_fixed_bytes);
        CHECK(f.fake.create_calls == 7); // 4 fixed BOs in the successful init
        CHECK(f.fake.syncs.size() == 1u);
        CHECK(f.fake.syncs[0].size == test_instr_bytes &&
              f.fake.syncs[0].dir == DmaDirection::ToDevice);
        CHECK(f.rt->aggregate_bytes() == test_fixed_bytes);
        // Real AOT rowops.switches is 420 bytes (105 words); variable length is supported.
        RowOpsInit real_sw;
        real_sw.instr_switches.assign(420, 0x5au);
        f.rt->close();
        CHECK(f.rt->initialize(real_sw, err) == HM_AUDIO_OK);
        CHECK(f.rt->aggregate_bytes() == kRowOpsDataBytes + 420u);
        CHECK(f.fake.bos.size() >= 4u);
        int instr_size = -1;
        for (const auto &[id, bo] : f.fake.bos) {
            (void)id;
            if (bo.arg == 1 && bo.flag == KernelBoFlag::Cacheable) instr_size = int(bo.size);
        }
        CHECK(instr_size == 420);
        RowOpsRowRequest req = make_req(rowops::Op::Residual, 8, 8, 0, 8, 8);
        std::vector<uint16_t> out(8);
        RowOpsRowResult res;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_OK);
        CHECK(f.fake.invocations.back().scalars[1].value == 105u);
        CHECK(f.fake.bos[f.fake.invocations.back().buffers[0].bo_handle].size == 420u);
        CHECK(f.rt->initialize(init, err) == HM_AUDIO_ERR_INVALID);
        const int destroys = f.fake.destroy_calls;
        f.rt->close();
        CHECK(!f.rt->is_open());
        CHECK(f.fake.destroy_calls == destroys + 4);
        CHECK(f.rt->aggregate_bytes() == 0);
        CHECK(f.exec.execute_rowops_kernel(XrtKernelSlot::RowOps, KernelInvocation{},
                                           OperationBudgetRequest{}, err) != HM_AUDIO_OK);
    }
}

void test_dispatch_all_ops_and_budget() {
    std::string err;
    Fixture f;
    RowOpsLimits limits;
    CHECK(load_fixture(f, limits, true, true, err));
    CHECK(f.rt->is_open());
    CHECK(f.rt->aggregate_bytes() == kRowOpsDataBytes + 8u);

    expect_ok(f, rowops::Op::RmsNorm, 96, 96, 0, 96, 96);
    expect_ok(f, rowops::Op::RmsNorm, 768, 768, 0, 768, 768);
    expect_ok(f, rowops::Op::Residual, 16, 16, 0, 16, 16);
    expect_ok(f, rowops::Op::HalfResidual, 16, 16, 0, 16, 16);
    expect_ok(f, rowops::Op::Bias, 16, 16, 0, 16, 16);
    expect_ok(f, rowops::Op::Silu, 32, 32, 0, 32, 0, true);
    expect_ok(f, rowops::Op::SwiGlu, 2304, 2304, 0, 2304, 2304, true);
    expect_ok(f, rowops::Op::Glu, 768, 768, 0, 1536, 0, true);
    expect_ok(f, rowops::Op::Argmax, 14965, 14965, 0, 14965, 0);
    expect_ok(f, rowops::Op::Embedding, 1024, 1024, 42, 0, 8192);
    expect_ok(f, rowops::Op::ZeroPad, 16, 5, 0, 16, 0);
    expect_ok(f, rowops::Op::LinearBias, 4, 3, 0, 7, 12);
    expect_ok(f, rowops::Op::Dot, 4, 3, 0, 4, 12);
    expect_ok(f, rowops::Op::Depthwise9, 256, 256, 0, 2304, 2560);
    expect_ok(f, rowops::Op::BatchNorm, 768, 768, 0, 768, 3072);
    expect_ok(f, rowops::Op::Rope, 96, 96, 0, 96, 192);
    expect_ok(f, rowops::Op::Softmax, 32, 7, 0, 32, 0);
    expect_ok(f, rowops::Op::Scale96, 4096, 4096, 0, 4096, 0);
    expect_ok(f, rowops::Op::Scale128, 128, 128, 0, 128, 0);

    // Validation failures happen before writes, launches, or pacer accounting.
    expect_invalid(f, make_req(rowops::Op::RmsNorm, 64, 64, 0, 64, 64), 64, err);
    expect_invalid(f, make_req(rowops::Op::SwiGlu, 1024, 1024, 0, 1024, 1024), 1024, err);
    expect_invalid(f, make_req(rowops::Op::Glu, 512, 512, 0, 1024, 0), 512, err);
    expect_invalid(f, make_req(rowops::Op::Depthwise9, 128, 128, 0, 1152, 1280), 128, err);
    expect_invalid(f, make_req(rowops::Op::BatchNorm, 512, 512, 0, 512, 2048), 512, err);
    expect_invalid(f, make_req(rowops::Op::Rope, 768, 768, 0, 768, 1536), 768, err);
    expect_invalid(f, make_req(rowops::Op::Argmax, 1024, 1024, 0, 1024, 0), 0, err);
    expect_invalid(f, make_req(rowops::Op::Embedding, 1024, 1024, 16384, 0, 8192), 1024, err);
    expect_invalid(f, make_req(rowops::Op::Softmax, 32, 0, 0, 32, 0), 32, err);
    expect_invalid(f, make_req(rowops::Op::LinearBias, 4096, 3, 0, 4099, 12288), 3, err);
    expect_invalid(f, make_req(rowops::Op::RmsNorm, 96, 96, 0, 95, 96), 96, err);
    expect_invalid(f, make_req(rowops::Op::Dot, 4096, 3, 0, 4096, 12288), 3, err);
    expect_invalid(f, make_req(rowops::Op::Scale96, 4097, 4097, 0, 4097, 0), 4097, err);

    // Missing AOT tables fail closed for Silu/SwiGlu/Glu but not other ops.
    Fixture no_tables;
    CHECK(load_fixture(no_tables, limits, false, true, err));
    expect_ok(no_tables, rowops::Op::Residual, 8, 8, 0, 8, 8);
    expect_invalid(no_tables, make_req(rowops::Op::Silu, 32, 32, 0, 32, 0), 32, err);
    expect_invalid(no_tables, make_req(rowops::Op::SwiGlu, 2304, 2304, 0, 2304, 2304), 2304,
                   err);
    expect_invalid(no_tables, make_req(rowops::Op::Glu, 768, 768, 0, 1536, 0), 768, err);
}

void test_ring_slicing_memory_and_identity() {
    std::string err;
    Fixture f;
    RowOpsLimits limits;
    CHECK(load_fixture(f, limits, true, true, err));
    uint64_t ring = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::RowOps, 3, rowops::kRingBytes,
                                  KernelBoFlag::HostOnly, ring, err) == HM_AUDIO_OK);
    CHECK(f.rt->register_ring(ring, err) == HM_AUDIO_OK);
    CHECK(f.rt->aggregate_bytes() == kRowOpsDataBytes + 8u + rowops::kRingBytes);
    CHECK(f.rt->register_ring(ring, err) == HM_AUDIO_ERR_INVALID); // duplicate

    uint64_t mel0 = 0, mel1 = 0, sk0 = 0, cv3 = 0, act0 = 0, act1 = 0, reserved_try = 0;
    CHECK(f.rt->slice_mel(false, mel0, err) == HM_AUDIO_OK);
    CHECK(f.rt->slice_mel(true, mel1, err) == HM_AUDIO_OK);
    CHECK(f.rt->slice_kv(false, 0, false, sk0, err) == HM_AUDIO_OK);
    CHECK(f.rt->slice_kv(true, 3, true, cv3, err) == HM_AUDIO_OK);
    CHECK(f.rt->slice_activation(false, 0, 8, 64, act0, err) == HM_AUDIO_OK);
    CHECK(f.rt->slice_activation(true, 64ull * 1024 * 1024 - 1024, 8, 64, act1, err) ==
          HM_AUDIO_OK);
    RowOpsRingSliceInfo info;
    CHECK(f.rt->ring_slice_info(mel0, info, err) == HM_AUDIO_OK);
    CHECK(info.offset == 0 && info.bytes == 3501u * 256u && info.rows == 3501u &&
          info.width == 128u && info.stride_bytes == 256u);
    CHECK(f.rt->ring_slice_info(mel1, info, err) == HM_AUDIO_OK);
    CHECK(info.offset == (1ull << 20));
    CHECK(f.rt->ring_slice_info(sk0, info, err) == HM_AUDIO_OK);
    CHECK(info.offset == (2ull << 20) && info.bytes == (4ull << 20));
    CHECK(f.rt->ring_slice_info(cv3, info, err) == HM_AUDIO_OK);
    CHECK(info.offset == (34ull + 7ull) * (1ull << 20) && info.bytes == 438ull * 2048ull);
    CHECK(f.rt->ring_slice_info(act0, info, err) == HM_AUDIO_OK);
    CHECK(info.offset == (42ull << 20));
    CHECK(f.rt->ring_slice_info(act1, info, err) == HM_AUDIO_OK);
    CHECK(info.offset == (106ull << 20) + 64ull * 1024 * 1024 - 1024);

    CHECK(f.rt->slice_mel(false, reserved_try, err) == HM_AUDIO_ERR_INVALID); // overlap
    CHECK(f.rt->slice_kv(true, 4, false, reserved_try, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->slice_activation(false, 64ull * 1024 * 1024, 1, 1, reserved_try, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->reserve_ring_slice((170ull << 20), 1, 1, reserved_try, err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->reserve_ring_slice(0, 1, 1, reserved_try, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->reserve_ring_slice(200ull * 1024u * 1024u, 1, 1, reserved_try, err) ==
          HM_AUDIO_ERR_INVALID);

    // Ring data movement is host BO copy only.
    const uint16_t vals[4] = {0x3f80, 0x4000, 0x4040, 0x8000};
    CHECK(f.rt->write_ring_range(mel0, 0, std::span<const uint16_t>(vals, 4), err) ==
          HM_AUDIO_OK);
    uint16_t back[4] = {};
    CHECK(f.rt->read_ring_range(mel0, 0, std::span<uint16_t>(back, 4), err) == HM_AUDIO_OK);
    CHECK(std::memcmp(vals, back, sizeof(vals)) == 0);
    CHECK(f.rt->read_ring_range(mel0, 1, std::span<uint16_t>(back, 1), err) ==
          HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->write_ring_range(mel0, (3501u * 256u) - 4u, std::span<const uint16_t>(vals, 2),
                                 err) == HM_AUDIO_OK);
    CHECK(f.rt->write_ring_range(mel0, (3501u * 256u) - 4u, std::span<const uint16_t>(vals, 3),
                                 err) == HM_AUDIO_ERR_INVALID);

    CHECK(f.rt->release_ring(err) == HM_AUDIO_ERR_INVALID); // live slices
    CHECK(f.rt->release_slice(mel0, err) == HM_AUDIO_OK);
    CHECK(f.rt->release_slice(mel0, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->release_slice(mel1, err) == HM_AUDIO_OK);
    CHECK(f.rt->release_slice(sk0, err) == HM_AUDIO_OK);
    CHECK(f.rt->release_slice(cv3, err) == HM_AUDIO_OK);
    CHECK(f.rt->release_slice(act0, err) == HM_AUDIO_OK);
    CHECK(f.rt->release_slice(act1, err) == HM_AUDIO_OK);
    CHECK(f.rt->slice_mel(false, mel0, err) == HM_AUDIO_OK);
    CHECK(f.rt->release_slice(mel0, err) == HM_AUDIO_OK);
    CHECK(f.rt->release_ring(err) == HM_AUDIO_OK);
    CHECK(f.rt->aggregate_bytes() == kRowOpsDataBytes + 8u);

    // Crossed context: a ring allocated on slot 0 must be refused.
    uint64_t bad_ring = 0;
    CHECK(f.exec.allocate_bo(0, 3, rowops::kRingBytes, false, bad_ring, err) == HM_AUDIO_OK);
    CHECK(f.rt->register_ring(bad_ring, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->aggregate_bytes() == kRowOpsDataBytes + 8u);

    // Wrong ring size or cacheable flag fails closed.
    uint64_t size_bad = 0, flag_bad = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::RowOps, 3, 1024, KernelBoFlag::HostOnly,
                                  size_bad, err) == HM_AUDIO_OK);
    CHECK(f.rt->register_ring(size_bad, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::RowOps, 1, rowops::kRingBytes,
                                  KernelBoFlag::Cacheable, flag_bad, err) == HM_AUDIO_OK);
    CHECK(f.rt->register_ring(flag_bad, err) == HM_AUDIO_ERR_INVALID);

    // Aggregate memory cap rejects a ring that cannot fit.
    Fixture cap;
    RowOpsLimits small;
    small.max_aggregate_bytes = kRowOpsDataBytes + 8u + rowops::kRingBytes - 1;
    CHECK(load_fixture(cap, small, true, true, err));
    uint64_t ring2 = 0;
    CHECK(cap.exec.allocate_gemm_bo(XrtKernelSlot::RowOps, 3, rowops::kRingBytes,
                                    KernelBoFlag::HostOnly, ring2, err) == HM_AUDIO_OK);
    CHECK(cap.rt->register_ring(ring2, err) == HM_AUDIO_ERR_INVALID);
    CHECK(cap.rt->aggregate_bytes() == kRowOpsDataBytes + 8u);
}

void test_partial_failures_and_lifecycle() {
    std::string err;
    RowOpsLimits limits;
    {
        Fixture f;
        CHECK(load_fixture(f, limits, true, true, err));
        // External release of fixed bo0 is detected before writes/launch.
        uint64_t bo0 = 0, bo1 = 0, bo2 = 0;
        for (const auto &[id, b] : f.fake.bos) {
            if (b.arg == 3 && b.size == sizeof(rowops::Input)) bo0 = id;
            if (b.arg == 4 && b.size == sizeof(rowops::Aux)) bo1 = id;
            if (b.arg == 5 && b.size == sizeof(rowops::Output)) bo2 = id;
        }
        CHECK(bo0 && bo1 && bo2);
        CHECK(f.exec.release_bo(bo0, err) == HM_AUDIO_OK);
        RowOpsRowRequest req = make_req(rowops::Op::Residual, 8, 8, 0, 8, 8);
        std::vector<uint16_t> out(8);
        RowOpsRowResult res;
        const int launches = f.fake.launch_calls;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.fake.launch_calls == launches);
        f.rt->close();
    }
    {
        Fixture f;
        CHECK(load_fixture(f, limits, true, true, err));
        RowOpsRowRequest req = make_req(rowops::Op::Residual, 8, 8, 0, 8, 8);
        std::vector<uint16_t> out(8);
        RowOpsRowResult res;
        // write failure: no launch, no pacer consumption.
        f.fake.fail_write = true;
        uint64_t paced = f.exec.pacing_bytes_accounted();
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.launch_calls == 0);
        CHECK(f.exec.pacing_bytes_accounted() == paced);
        CHECK(!f.rt->faulted());
        f.fake.fail_write = false;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_OK);
        // sync failure: no launch.
        f.fake.fail_sync = true;
        const int launches = f.fake.launch_calls;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.launch_calls == launches);
        CHECK(!f.rt->faulted());
        f.fake.fail_sync = false;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_OK);
        // launch failure: no fault latch.
        f.fake.fail_launch = true;
        const int launches2 = f.fake.launch_calls;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.launch_calls == launches2 + 1);
        CHECK(!f.rt->faulted());
        f.fake.fail_launch = false;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_OK);
    }
    {
        Fixture f;
        CHECK(load_fixture(f, limits, true, true, err));
        RowOpsRowRequest req = make_req(rowops::Op::Residual, 8, 8, 0, 8, 8);
        std::vector<uint16_t> out(8);
        RowOpsRowResult res;
        // Malformed NPU reply latches row-ops fault until close.
        f.fake.reply_op_override = 999;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.rt->faulted());
        const int launches = f.fake.launch_calls;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.launch_calls == launches);
        f.fake.reply_op_override = -1;
        f.rt->close();
        CHECK(!f.rt->faulted());
        RowOpsInit init;
        init.instr_switches = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(f.rt->initialize(init, err) == HM_AUDIO_OK);
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_OK);
    }
    {
        Fixture f;
        CHECK(load_fixture(f, limits, true, true, err));
        RowOpsRowRequest req = make_req(rowops::Op::Residual, 8, 8, 0, 8, 8);
        std::vector<uint16_t> out(8);
        RowOpsRowResult res;
        f.fake.wait_result = HostWaitResult::Timeout;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.exec.faulted());
        CHECK(f.rt->faulted());
        CHECK(f.fake.abort_calls == 1 && f.fake.drain_calls == 1);
        const int launches = f.fake.launch_calls;
        CHECK(f.rt->execute_row(req, out, res, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.launch_calls == launches);
        f.rt->close();
    }
    {
        // Initialization sync failure cleans up all owned BOs.
        Fixture f;
        CHECK(load_fixture(f, limits, true, false, err));
        f.fake.fail_sync = true;
        RowOpsInit init;
        init.instr_switches = {1, 2, 3, 4, 5, 6, 7, 8};
        CHECK(f.rt->initialize(init, err) == HM_AUDIO_ERR_BACKEND);
        CHECK(f.fake.create_calls == 1 && f.fake.destroy_calls == 1);
        f.fake.fail_sync = false;
        CHECK(f.rt->initialize(init, err) == HM_AUDIO_OK);
        CHECK(f.rt->is_open());
    }
    {
        // Duplicate/loaded-unit and metadata checks.
        Fixture f;
        CHECK(load_fixture(f, limits, true, false, err));
        CHECK(f.exec.load_rowops_unit("xclbin", sha('e'), "switches", err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.exec.load_rowops_unit("", sha('e'), "switches", err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.exec.load_rowops_unit("xclbin", "bad", "switches", err) == HM_AUDIO_ERR_INVALID);
        CHECK(f.exec.load_rowops_unit("xclbin", sha('e'), "switches", err) != HM_AUDIO_OK);
    }
    {
        // Bad rowops unit metadata is refused and unloaded; fixing metadata permits load.
        FakeHost fake;
        FakeClock clock;
        XrtAotExecutor exec;
        exec.set_host_api(&fake);
        XrtExecutionConfig cfg;
        ExecutionClock c;
        c.now_ns = fake_now;
        c.sleep_ns = fake_sleep;
        c.user = &clock;
        cfg.clock = c;
        CHECK(exec.configure(cfg, err) == HM_AUDIO_OK);
        CHECK(exec.initialize("/fake/aot", make_manifest(), err) == HM_AUDIO_OK);
        fake.rowops_arg_count = 5;
        const int unloads = fake.unload_calls;
        CHECK(exec.load_rowops_unit("xclbin", sha('e'), "switches", err) != HM_AUDIO_OK);
        CHECK(fake.unload_calls == unloads + 1);
        fake.rowops_arg_count = 6;
        fake.rowops_partition_cols = 2;
        CHECK(exec.load_rowops_unit("xclbin", sha('e'), "switches", err) != HM_AUDIO_OK);
        CHECK(fake.unload_calls == unloads + 2);
        fake.rowops_partition_cols = 1;
        CHECK(exec.load_rowops_unit("xclbin", sha('e'), "switches", err) == HM_AUDIO_OK);
        CHECK(exec.load_rowops_unit("xclbin", sha('e'), "switches", err) == HM_AUDIO_ERR_INVALID);
    }
}

std::vector<uint8_t> read_file_bytes(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    CHECK(in.good());
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                std::istreambuf_iterator<char>());
}

void test_final_package_dispatch_if_requested() {
    const char *dir = std::getenv("HALOMESH_ROWOPS_FINAL_DIR");
    if (!dir || !*dir) return;
    std::string base = dir;
    if (base.back() != '/') base.push_back('/');
    const auto switches = read_file_bytes(base + "rowops/rowops.switches");
    const auto silu_raw = read_file_bytes(base + "rowops/silu.bf16");
    const auto sigmoid = read_file_bytes(base + "rowops/sigmoid.f32");
    const auto rope96 = read_file_bytes(base + "rowops/rope96.bf16");
    const auto rope128 = read_file_bytes(base + "rowops/rope128.bf16");
    CHECK(switches.size() == 420u);
    CHECK(silu_raw.size() == 8192u);
    CHECK(sigmoid.size() == 16384u);
    CHECK(rope96.size() == kRowOpsRope96Bytes);
    CHECK(rope128.size() == kRowOpsRope128Bytes);

    std::string err;
    Fixture f;
    RowOpsLimits limits;
    CHECK(load_fixture(f, limits, true, false, err));
    RowOpsInit init;
    init.instr_switches = switches;
    init.silu_bf16.resize(4096);
    for (size_t i = 0; i < 4096u; ++i) init.silu_bf16[i] = uint16_t(silu_raw[i * 2]) |
        (uint16_t(silu_raw[i * 2 + 1]) << 8u);
    init.sigmoid_f32 = sigmoid;
    f.rt->close();
    CHECK(f.rt->initialize(init, err) == HM_AUDIO_OK);
    CHECK(f.rt->aggregate_bytes() == kRowOpsDataBytes + 420u);

    struct Case { rowops::Op op; uint32_t w, v, token; };
    const Case cases[] = {
        {rowops::Op::RmsNorm, 96, 96, 0}, {rowops::Op::Residual, 8, 8, 0},
        {rowops::Op::HalfResidual, 8, 8, 0}, {rowops::Op::Bias, 8, 8, 0},
        {rowops::Op::Silu, 8, 8, 0}, {rowops::Op::SwiGlu, 2304, 2304, 0},
        {rowops::Op::Glu, 768, 768, 0}, {rowops::Op::Argmax, 14965, 14965, 0},
        {rowops::Op::Embedding, 1024, 1024, 42}, {rowops::Op::ZeroPad, 16, 5, 0},
        {rowops::Op::LinearBias, 4, 3, 0}, {rowops::Op::Depthwise9, 256, 256, 0},
        {rowops::Op::BatchNorm, 768, 768, 0}, {rowops::Op::Rope, 96, 96, 0},
        {rowops::Op::Softmax, 32, 7, 0}, {rowops::Op::Dot, 4, 3, 0},
        {rowops::Op::Scale96, 96, 96, 0}, {rowops::Op::Scale128, 128, 128, 0},
    };
    uint64_t paced = f.exec.pacing_bytes_accounted();
    int launches = f.fake.launch_calls;
    for (const auto &c : cases) {
        rowops::Input input{};
        input.command.version = rowops::kVersion;
        input.command.op = c.op;
        input.command.width = c.w;
        input.command.valid = c.v;
        input.command.token = c.token;
        for (size_t i = 0; i < 16384u; ++i) input.x[i] = uint16_t(0x700u + i);
        rowops::Aux aux{};
        for (size_t i = 0; i < 8192u; ++i) aux.y[i] = uint16_t(0x900u + i);
        rowops::Output out{};
        for (size_t i = 0; i < 4096u; ++i) out.data[i] = 0xffff;
        CHECK(f.rt->submit(input, aux, out, err) == HM_AUDIO_OK);
        ++launches;
        CHECK(f.fake.launch_calls == launches);
        paced += kRowOpsDataBytes;
        CHECK(f.exec.pacing_bytes_accounted() == paced);
        const auto &inv = f.fake.invocations.back();
        CHECK(inv.scalars.size() == 2u && inv.scalars[1].value == 105u);
        const auto &b0 = f.fake.memory[inv.buffers[1].bo_handle];
        const auto &b1 = f.fake.memory[inv.buffers[2].bo_handle];
        CHECK(b0.size() == sizeof(rowops::Input) && b1.size() == sizeof(rowops::Aux));
        uint32_t version = uint32_t(b0[0]) | (uint32_t(b0[1]) << 8) |
                           (uint32_t(b0[2]) << 16) | (uint32_t(b0[3]) << 24);
        uint32_t op = uint32_t(b0[4]) | (uint32_t(b0[5]) << 8) |
                      (uint32_t(b0[6]) << 16) | (uint32_t(b0[7]) << 24);
        CHECK(version == 1u && op == uint32_t(c.op));
        CHECK(out.reply.status == rowops::Status::Ok && out.reply.op == c.op);
        const uint32_t want = rowops::output_count(input.command);
        CHECK(out.reply.count == want);
        if (c.op == rowops::Op::Argmax) {
            CHECK(want == 0u && out.reply.argmax_id == 123u);
            for (uint16_t v : out.data) CHECK(v == 0u);
        } else {
            for (uint32_t i = 0; i < want; ++i) CHECK(out.data[i] == uint16_t(0x4100u + i));
            for (uint32_t i = want; i < 4096u; ++i) CHECK(out.data[i] == 0u);
        }
        if (c.op == rowops::Op::Silu || c.op == rowops::Op::SwiGlu) {
            CHECK(std::memcmp(b1.data() + 8192u, silu_raw.data(), silu_raw.size()) == 0);
        }
        if (c.op == rowops::Op::Glu) {
            CHECK(std::memcmp(b1.data(), sigmoid.data(), sigmoid.size()) == 0);
        }
    }
    f.rt->close();
    std::printf("xdna2_rowops_runtime: final rowops2/aot dispatch I/O ok (18 ops, switches=420 bytes)\n");
}

void test_submit_and_read() {
    std::string err;
    Fixture f;
    RowOpsLimits limits;
    CHECK(load_fixture(f, limits, true, true, err));
    CHECK(f.rt->is_open());

    rowops::Input input{};
    input.command.version = rowops::kVersion;
    input.command.op = rowops::Op::RmsNorm;
    input.command.width = 96;
    input.command.valid = 96;
    input.command.token = 0;
    for (size_t i = 0; i < 16384u; ++i) input.x[i] = uint16_t(0x300u + i); // unused garbage
    rowops::Aux aux{};
    for (size_t i = 0; i < 8192u; ++i) aux.y[i] = uint16_t(0x500u + i); // unused garbage
    rowops::Output out{};
    for (size_t i = 0; i < 4096u; ++i) out.data[i] = 0xdead;
    const int launches = f.fake.launch_calls;
    CHECK(f.rt->submit(input, aux, out, err) == HM_AUDIO_OK);
    CHECK(f.fake.launch_calls == launches + 1);
    CHECK(out.reply.status == rowops::Status::Ok && out.reply.op == rowops::Op::RmsNorm &&
          out.reply.count == 96u);
    for (uint32_t i = 0; i < 96u; ++i) CHECK(out.data[i] == uint16_t(0x4100u + i));
    for (uint32_t i = 96u; i < 4096u; ++i) CHECK(out.data[i] == 0u);
    // Unused Input/Aux bytes are zero-filled in the staged BOs.
    const auto &b0 = f.fake.memory[f.fake.invocations.back().buffers[1].bo_handle];
    const auto &b1 = f.fake.memory[f.fake.invocations.back().buffers[2].bo_handle];
    for (size_t i = 64u + 96u * 2u; i < b0.size(); ++i) CHECK(b0[i] == 0u);
    for (size_t i = 96u * 2u; i < b1.size(); ++i) CHECK(b1[i] == 0u);

    // Glu uses the immutable sigmoid.f32 table as the entire bo1, ignoring Aux garbage.
    input = rowops::Input{};
    input.command.version = rowops::kVersion;
    input.command.op = rowops::Op::Glu;
    input.command.width = 768;
    input.command.valid = 768;
    for (size_t i = 0; i < 1536u; ++i) input.x[i] = uint16_t(0x600u + i);
    aux = rowops::Aux{};
    for (size_t i = 0; i < 8192u; ++i) aux.y[i] = 0xbeef;
    out = rowops::Output{};
    CHECK(f.rt->submit(input, aux, out, err) == HM_AUDIO_OK);
    CHECK(out.reply.count == 768u);
    const auto &glu_b1 = f.fake.memory[f.fake.invocations.back().buffers[2].bo_handle];
    CHECK(glu_b1.size() == sizeof(rowops::Aux));
    for (size_t i = 0; i < glu_b1.size(); ++i) CHECK(glu_b1[i] == uint8_t(i));

    // Argmax returns count 0 and argmax_id from the NPU reply; data is zeroed.
    input = rowops::Input{};
    input.command.version = rowops::kVersion;
    input.command.op = rowops::Op::Argmax;
    input.command.width = 14965;
    input.command.valid = 14965;
    out = rowops::Output{};
    for (size_t i = 0; i < 4096u; ++i) out.data[i] = 0xcccc;
    CHECK(f.rt->submit(input, aux, out, err) == HM_AUDIO_OK);
    CHECK(out.reply.count == 0u && out.reply.argmax_id == 123u);
    for (uint16_t v : out.data) CHECK(v == 0u);

    // Invalid command leaves Output untouched and does not launch or pace.
    rowops::Input bad = input;
    bad.command.version = 2u;
    rowops::Output untouched = out;
    const uint64_t paced = f.exec.pacing_bytes_accounted();
    const int launches_before_bad = f.fake.launch_calls;
    CHECK(f.rt->submit(bad, aux, untouched, err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.fake.launch_calls == launches_before_bad);
    CHECK(f.exec.pacing_bytes_accounted() == paced);
    CHECK(untouched.reply.count == 0u && untouched.reply.argmax_id == 123u);

    // Synchronous checked BF16 read on a canonical handle.
    uint64_t scratch = 0;
    CHECK(f.exec.allocate_gemm_bo(XrtKernelSlot::RowOps, 3, 1024, KernelBoFlag::HostOnly,
                                  scratch, err) == HM_AUDIO_OK);
    const uint16_t vals[4] = {0x3f80, 0xbf00, 0x0001, 0x7f7f};
    std::vector<uint8_t> raw(8);
    for (size_t i = 0; i < 4; ++i) {
        raw[i * 2] = uint8_t(vals[i] & 0xffu);
        raw[i * 2 + 1] = uint8_t(vals[i] >> 8u);
    }
    CHECK(f.exec.write_bo_range(scratch, 4, raw.data(), raw.size(), err) == HM_AUDIO_OK);
    uint16_t back[4] = {};
    CHECK(f.rt->read(scratch, 4, std::span<uint16_t>(back, 4), err) == HM_AUDIO_OK);
    CHECK(std::memcmp(back, vals, sizeof(vals)) == 0);
    CHECK(f.rt->read(scratch, 3, std::span<uint16_t>(back, 1), err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->read(scratch, 1024, std::span<uint16_t>(back, 1), err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->read(0, 0, std::span<uint16_t>(back, 1), err) == HM_AUDIO_ERR_INVALID);
    CHECK(f.rt->read(scratch, 0, std::span<uint16_t>(), err) == HM_AUDIO_ERR_INVALID);
    f.rt->close();
    CHECK(f.rt->read(scratch, 0, std::span<uint16_t>(back, 1), err) != HM_AUDIO_OK);
}

} // namespace

int main() {
    test_abi_and_initialization();
    test_dispatch_all_ops_and_budget();
    test_ring_slicing_memory_and_identity();
    test_partial_failures_and_lifecycle();
    test_submit_and_read();
    test_final_package_dispatch_if_requested();
    std::printf("xdna2_rowops_runtime: ok\n");
    return 0;
}
