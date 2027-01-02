#include "rowops_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>

namespace hm::audio::xdna2 {
namespace {

static_assert(rowops::kAbi.dpu_id == 0x902u && rowops::kAbi.slot == rowops::kSlot &&
                  rowops::kAbi.version == rowops::kVersion && rowops::kAbi.opcode == 3ull,
              "rowops_abi.hpp does not match the confirmed HM_ROWOPS slot-7 ABI");
static_assert(rowops::kSlot == 7u, "row-ops unit must be reserved slot 7");
static_assert(sizeof(rowops::Command) == 64u && sizeof(rowops::Reply) == 64u);
static_assert(sizeof(rowops::Input) == 32832u && sizeof(rowops::Aux) == 16384u &&
                  sizeof(rowops::Output) == 8256u,
              "row-ops fixed BO sizes drifted from ABI");

bool add_overflow(uint64_t a, uint64_t b, uint64_t &out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

bool mul_overflow(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

void store_le16(uint8_t *dst, uint16_t v) {
    dst[0] = uint8_t(v & 0xffu);
    dst[1] = uint8_t((v >> 8u) & 0xffu);
}

uint16_t load_le16(const uint8_t *src) {
    return uint16_t(src[0]) | (uint16_t(src[1]) << 8u);
}

void store_le32(uint8_t *dst, uint32_t v) {
    dst[0] = uint8_t(v & 0xffu);
    dst[1] = uint8_t((v >> 8u) & 0xffu);
    dst[2] = uint8_t((v >> 16u) & 0xffu);
    dst[3] = uint8_t((v >> 24u) & 0xffu);
}

uint32_t load_le32(const uint8_t *src) {
    return uint32_t(src[0]) | (uint32_t(src[1]) << 8u) | (uint32_t(src[2]) << 16u) |
           (uint32_t(src[3]) << 24u);
}

bool rowops_io_counts(const rowops::Command &cmd, uint64_t &x_elems, uint64_t &y_elems,
                      bool &use_silu, bool &use_sigmoid, std::string &err) {
    x_elems = y_elems = 0;
    use_silu = use_sigmoid = false;
    const uint32_t w = cmd.width;
    const uint32_t v = cmd.valid;
    switch (cmd.op) {
    case rowops::Op::RmsNorm: x_elems = w; y_elems = w; break;
    case rowops::Op::Residual:
    case rowops::Op::HalfResidual:
    case rowops::Op::Bias: x_elems = w; y_elems = w; break;
    case rowops::Op::Silu: x_elems = w; use_silu = true; break;
    case rowops::Op::SwiGlu: x_elems = w; y_elems = w; use_silu = true; break;
    case rowops::Op::Glu: x_elems = uint64_t(w) * 2ull; use_sigmoid = true; break;
    case rowops::Op::Argmax: x_elems = w; break;
    case rowops::Op::Embedding: y_elems = sizeof(rowops::Aux) / 2u; break;
    case rowops::Op::ZeroPad: x_elems = w; break;
    case rowops::Op::LinearBias:
        x_elems = uint64_t(w) + v;
        if (!mul_overflow(w, v, y_elems)) {
            err = "row-ops LinearBias Y size overflow";
            return false;
        }
        break;
    case rowops::Op::Dot:
        x_elems = w;
        if (!mul_overflow(w, v, y_elems)) {
            err = "row-ops Dot Y size overflow";
            return false;
        }
        break;
    case rowops::Op::Depthwise9:
        x_elems = uint64_t(w) * 9ull;
        y_elems = uint64_t(w) * 10ull;
        break;
    case rowops::Op::BatchNorm: x_elems = w; y_elems = uint64_t(w) * 4ull; break;
    case rowops::Op::Rope: x_elems = w; y_elems = uint64_t(w) * 2ull; break;
    case rowops::Op::Softmax: x_elems = w; break;
    case rowops::Op::Scale96:
    case rowops::Op::Scale128: x_elems = w; break;
    }
    return true;
}

bool is_ring_allowed_region(const rowops::Slice &s) {
    const rowops::Region mel[2] = {rowops::mel_region(false), rowops::mel_region(true)};
    for (const auto &r : mel) {
        if (s.offset >= r.offset && s.bytes <= r.bytes &&
            s.offset - r.offset <= r.bytes - s.bytes) {
            return true;
        }
    }
    for (uint32_t layer = 0; layer < 4; ++layer) {
        for (bool value : {false, true}) {
            for (bool cross : {false, true}) {
                const auto r = rowops::kv_region(cross, layer, value);
                if (s.offset >= r.offset && s.bytes <= r.bytes &&
                    s.offset - r.offset <= r.bytes - s.bytes) {
                    return true;
                }
            }
        }
    }
    for (bool pong : {false, true}) {
        const auto r = rowops::activation_region(pong);
        if (s.offset >= r.offset && s.bytes <= r.bytes &&
            s.offset - r.offset <= r.bytes - s.bytes) {
            return true;
        }
    }
    return false;
}

} // namespace

KernelAbi rowops_kernel_abi() {
    KernelAbi abi;
    abi.kernel_name = std::string(rowops::kAbi.name);
    abi.args.reserve(rowops::kAbi.args.size());
    for (size_t i = 0; i < rowops::kAbi.args.size(); ++i) {
        const auto &a = rowops::kAbi.args[i];
        KernelArgKind kind = KernelArgKind::Buffer;
        if (a.kind == rowops::Kind::U64) kind = KernelArgKind::ScalarU64;
        else if (a.kind == rowops::Kind::U32) kind = KernelArgKind::ScalarU32;
        KernelBoFlag flag = KernelBoFlag::Normal;
        if (a.flag == rowops::Flag::Cacheable) flag = KernelBoFlag::Cacheable;
        else if (a.flag == rowops::Flag::HostOnly) flag = KernelBoFlag::HostOnly;
        abi.args.push_back(KernelArgSpec{uint32_t(i), kind, std::string(a.name), a.min_bytes,
                                         a.offset, flag, a.group});
    }
    return abi;
}

bool validate_rowops_kernel_abi(const KernelAbi &abi, std::string &err) {
    if (!rowops::validate_rowops_abi(rowops::kAbi)) {
        err = "rowops_abi.hpp constant ABI is internally inconsistent";
        return false;
    }
    if (!validate_kernel_abi(abi, err)) return false;
    const KernelAbi expected = rowops_kernel_abi();
    if (abi.kernel_name != expected.kernel_name || abi.args.size() != expected.args.size()) {
        err = "row-ops kernel ABI name or argument count mismatch";
        return false;
    }
    for (size_t i = 0; i < expected.args.size(); ++i) {
        const auto &x = abi.args[i];
        const auto &e = expected.args[i];
        if (x.index != e.index || x.kind != e.kind || x.name != e.name ||
            x.min_buffer_bytes != e.min_buffer_bytes || x.byte_offset != e.byte_offset ||
            x.bo_flag != e.bo_flag || x.memory_group != e.memory_group) {
            err = "row-ops kernel ABI argument " + std::to_string(i) +
                  " does not match rowops_abi.hpp";
            return false;
        }
    }
    return true;
}

struct RowOpsRuntime::Impl {
    struct SliceRec {
        uint64_t id = 0;
        rowops::Slice slice{};
        uint32_t rows = 0;
        uint32_t width = 0;
        uint32_t stride_bytes = 0;
    };

    XrtAotExecutor *exec = nullptr;
    RowOpsLimits limits{};
    std::string init_error;
    bool initialized = false;
    bool faulted = false;

    uint64_t unit = 0;
    uint64_t instr_bo = 0;
    uint64_t instr_bytes = 0;
    uint32_t instr_words = 0;
    uint64_t bo0 = 0;
    uint64_t bo1 = 0;
    uint64_t bo2 = 0;
    std::vector<uint16_t> silu_bf16;
    std::vector<uint8_t> sigmoid_f32;

    bool ring_registered = false;
    uint64_t ring_handle = 0;
    uint64_t ring_unit = 0;
    std::unordered_map<uint64_t, SliceRec> slices;
    uint64_t next_slice_id = 1;

    uint64_t aggregate_bytes() const {
        if (!initialized) return 0;
        return instr_bytes + kRowOpsDataBytes + (ring_registered ? rowops::kRingBytes : 0);
    }

    hm_audio_status_t check_initialized(std::string &err) const {
        if (!init_error.empty()) {
            err = init_error;
            return HM_AUDIO_ERR_INVALID;
        }
        if (!initialized) {
            err = "row-ops runtime is not initialized/closed";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (!exec || !exec->is_ready()) {
            err = "row-ops executor is not initialized";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        return HM_AUDIO_OK;
    }

    hm_audio_status_t check_ready(std::string &err) const {
        const auto st = check_initialized(err);
        if (st != HM_AUDIO_OK) return st;
        if (faulted || exec->faulted()) {
            err = "row-ops runtime/executor is faulted";
            return HM_AUDIO_ERR_BACKEND;
        }
        return HM_AUDIO_OK;
    }

    bool verify_fixed(std::string &err) const {
        const struct {
            uint64_t handle;
            uint32_t arg;
            KernelBoFlag flag;
            uint64_t size;
        } fixed[4] = {
            {instr_bo, 1, KernelBoFlag::Cacheable, instr_bytes},
            {bo0, 3, KernelBoFlag::HostOnly, sizeof(rowops::Input)},
            {bo1, 4, KernelBoFlag::HostOnly, sizeof(rowops::Aux)},
            {bo2, 5, KernelBoFlag::HostOnly, sizeof(rowops::Output)},
        };
        for (const auto &f : fixed) {
            BoIdentity id;
            if (!f.handle || !exec->query_bo_identity(f.handle, id)) {
                err = "row-ops fixed BO is missing or released";
                return false;
            }
            if (id.unit != unit || id.slot != uint32_t(XrtKernelSlot::RowOps) ||
                id.arg_index != f.arg || id.flag != f.flag || id.size != f.size) {
                err = "row-ops fixed BO identity/size/flag invariant failed";
                return false;
            }
        }
        return true;
    }

    void release_fixed() {
        if (exec && exec->is_ready()) {
            std::string ignore;
            if (bo2) exec->release_bo(bo2, ignore);
            if (bo1) exec->release_bo(bo1, ignore);
            if (bo0) exec->release_bo(bo0, ignore);
            if (instr_bo) exec->release_bo(instr_bo, ignore);
        }
        instr_bo = bo0 = bo1 = bo2 = 0;
        instr_bytes = 0;
        instr_words = 0;
    }

    bool verify_ring_identity(std::string &err) const {
        if (!ring_registered) {
            err = "row-ops ring is not registered";
            return false;
        }
        BoIdentity id;
        if (!exec->query_bo_identity(ring_handle, id)) {
            err = "row-ops ring BO is missing or released";
            return false;
        }
        if (id.unit != ring_unit || id.slot != uint32_t(XrtKernelSlot::RowOps) ||
            id.size != rowops::kRingBytes) {
            err = "row-ops ring BO identity/size invariant failed";
            return false;
        }
        return true;
    }

    hm_audio_status_t reserve_region_slice(uint64_t offset, uint32_t rows, uint32_t width,
                                           const rowops::Region *region, uint64_t &out_id,
                                           std::string &err) {
        out_id = 0;
        const auto st = check_ready(err);
        if (st != HM_AUDIO_OK) return st;
        if (!verify_ring_identity(err)) return HM_AUDIO_ERR_INVALID;
        if (slices.size() >= limits.max_live_slices) {
            err = "row-ops live slice limit exceeded";
            return HM_AUDIO_ERR_INVALID;
        }
        if (rows == 0 || width == 0) {
            err = "row-ops slice rows/width must be non-zero";
            return HM_AUDIO_ERR_INVALID;
        }
        uint64_t stride_bytes = 0;
        if (!mul_overflow(width, 2ull, stride_bytes)) {
            err = "row-ops slice stride overflow";
            return HM_AUDIO_ERR_INVALID;
        }
        uint64_t bytes = 0;
        if (!mul_overflow(rows, stride_bytes, bytes) || bytes > limits.max_slice_bytes) {
            err = "row-ops slice byte size invalid/exceeds limit";
            return HM_AUDIO_ERR_INVALID;
        }
        rowops::Slice candidate{ring_handle, ring_unit, rowops::kRingBytes, offset, bytes};
        if (region) {
            if (!rowops::valid_ring_view(candidate, ring_unit, ring_handle, *region, rows, width,
                                         uint32_t(stride_bytes))) {
                err = "row-ops ring view violates region/alignment/geometry contract";
                return HM_AUDIO_ERR_INVALID;
            }
        } else {
            if (!rowops::contains(candidate, ring_unit, 64)) {
                err = "row-ops ring slice out of bounds or unaligned";
                return HM_AUDIO_ERR_INVALID;
            }
            if (!is_ring_allowed_region(candidate)) {
                err = "row-ops ring slice targets reserved/unknown ring region";
                return HM_AUDIO_ERR_INVALID;
            }
        }
        if (candidate.handle == instr_bo || candidate.handle == bo0 || candidate.handle == bo1 ||
            candidate.handle == bo2) {
            err = "row-ops ring handle aliases a fixed row-ops BO";
            return HM_AUDIO_ERR_INVALID;
        }
        for (const auto &[id, existing] : slices) {
            (void)id;
            if (!rowops::disjoint(candidate, existing.slice)) {
                err = "row-ops ring slice overlap rejected";
                return HM_AUDIO_ERR_INVALID;
            }
        }
        if (next_slice_id == 0 || next_slice_id == std::numeric_limits<uint64_t>::max()) {
            err = "row-ops slice ID space exhausted";
            return HM_AUDIO_ERR_INVALID;
        }
        const uint64_t id = next_slice_id++;
        SliceRec rec;
        rec.id = id;
        rec.slice = candidate;
        rec.rows = rows;
        rec.width = width;
        rec.stride_bytes = uint32_t(stride_bytes);
        slices.emplace(id, rec);
        out_id = id;
        return HM_AUDIO_OK;
    }
};

RowOpsRuntime::RowOpsRuntime(XrtAotExecutor &executor, const RowOpsLimits &limits)
    : impl_(std::make_unique<Impl>()) {
    impl_->exec = &executor;
    impl_->limits = limits;
    if (limits.max_aggregate_bytes == 0 || limits.max_slice_bytes == 0 ||
        limits.max_slice_bytes > limits.max_aggregate_bytes || limits.max_live_slices == 0) {
        impl_->init_error = "invalid row-ops limits";
    }
}

RowOpsRuntime::~RowOpsRuntime() { close(); }

void RowOpsRuntime::close() {
    if (!impl_) return;
    impl_->release_fixed();
    impl_->slices.clear();
    impl_->ring_registered = false;
    impl_->ring_handle = 0;
    impl_->ring_unit = 0;
    impl_->silu_bf16.clear();
    impl_->sigmoid_f32.clear();
    impl_->unit = 0;
    impl_->initialized = false;
    impl_->faulted = false;
    impl_->next_slice_id = 1;
}

bool RowOpsRuntime::is_open() const { return impl_ && impl_->initialized && impl_->init_error.empty(); }
bool RowOpsRuntime::faulted() const {
    return impl_ && (impl_->faulted || (impl_->exec && impl_->exec->faulted()));
}
uint64_t RowOpsRuntime::aggregate_bytes() const { return impl_ ? impl_->aggregate_bytes() : 0; }
size_t RowOpsRuntime::live_slice_count() const { return impl_ ? impl_->slices.size() : 0; }

hm_audio_status_t RowOpsRuntime::initialize(const RowOpsInit &init, std::string &err) {
    if (!impl_) return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    if (!impl_->init_error.empty()) {
        err = impl_->init_error;
        return HM_AUDIO_ERR_INVALID;
    }
    if (impl_->initialized) {
        err = "row-ops runtime is already initialized";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->exec || !impl_->exec->is_ready()) {
        err = "row-ops executor is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->exec->faulted()) {
        err = "row-ops executor is faulted";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (!init.silu_bf16.empty() && init.silu_bf16.size() != 4096u) {
        err = "row-ops silu table must contain exactly 4096 BF16 entries (8192 bytes)";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!init.sigmoid_f32.empty() && init.sigmoid_f32.size() != 16384u) {
        err = "row-ops sigmoid table must contain exactly 16384 bytes";
        return HM_AUDIO_ERR_INVALID;
    }
    if (init.instr_switches.empty() || (init.instr_switches.size() & 3u) != 0 ||
        init.instr_switches.size() > kRowOpsMaxInstrBytes) {
        err = "row-ops switches bytes must be non-empty, 4-byte aligned, and <= 1 MiB";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t instr_bytes = init.instr_switches.size();
    if (impl_->limits.max_aggregate_bytes < kRowOpsDataBytes ||
        instr_bytes > impl_->limits.max_aggregate_bytes - kRowOpsDataBytes) {
        err = "row-ops fixed BOs exceed aggregate memory limit";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t unit = 0;
    const auto ust = impl_->exec->slot_unit(XrtKernelSlot::RowOps, unit, err);
    if (ust != HM_AUDIO_OK) return ust;
    const KernelAbi expected = rowops_kernel_abi();
    if (!validate_rowops_kernel_abi(expected, err)) return HM_AUDIO_ERR_INVALID;
    if (impl_->exec->has_kernel_abi(XrtKernelSlot::RowOps)) {
        KernelAbi installed;
        if (!impl_->exec->kernel_abi(XrtKernelSlot::RowOps, installed) ||
            !validate_rowops_kernel_abi(installed, err)) {
            err = "slot 7 already has a non-row-ops KernelAbi";
            return HM_AUDIO_ERR_INVALID;
        }
    } else {
        const auto ist =
            impl_->exec->install_kernel_abi(XrtKernelSlot::RowOps, expected, err);
        if (ist != HM_AUDIO_OK) return ist;
    }

    uint64_t h_instr = 0, h_bo0 = 0, h_bo1 = 0, h_bo2 = 0;
    auto cleanup = [&]() {
        std::string ignore;
        if (impl_->exec && impl_->exec->is_ready()) {
            if (h_bo2) impl_->exec->release_bo(h_bo2, ignore);
            if (h_bo1) impl_->exec->release_bo(h_bo1, ignore);
            if (h_bo0) impl_->exec->release_bo(h_bo0, ignore);
            if (h_instr) impl_->exec->release_bo(h_instr, ignore);
        }
    };
    auto ast = impl_->exec->allocate_gemm_bo(XrtKernelSlot::RowOps, 1, instr_bytes,
                                             KernelBoFlag::Cacheable, h_instr, err);
    if (ast != HM_AUDIO_OK) return ast;
    if (h_instr == 0) {
        cleanup();
        err = "zero instruction BO handle";
        return HM_AUDIO_ERR_BACKEND;
    }
    ast = impl_->exec->write_bo_range(h_instr, 0, init.instr_switches.data(),
                                      init.instr_switches.size(), err);
    if (ast == HM_AUDIO_OK)
        ast = impl_->exec->sync_bo_range(h_instr, DmaDirection::ToDevice, 0, instr_bytes, err);
    if (ast != HM_AUDIO_OK) {
        cleanup();
        return ast;
    }
    ast = impl_->exec->allocate_gemm_bo(XrtKernelSlot::RowOps, 3, sizeof(rowops::Input),
                                        KernelBoFlag::HostOnly, h_bo0, err);
    if (ast == HM_AUDIO_OK)
        ast = impl_->exec->allocate_gemm_bo(XrtKernelSlot::RowOps, 4, sizeof(rowops::Aux),
                                            KernelBoFlag::HostOnly, h_bo1, err);
    if (ast == HM_AUDIO_OK)
        ast = impl_->exec->allocate_gemm_bo(XrtKernelSlot::RowOps, 5, sizeof(rowops::Output),
                                            KernelBoFlag::HostOnly, h_bo2, err);
    if (ast != HM_AUDIO_OK || !h_bo0 || !h_bo1 || !h_bo2 ||
        h_instr == h_bo0 || h_instr == h_bo1 || h_instr == h_bo2 || h_bo0 == h_bo1 ||
        h_bo0 == h_bo2 || h_bo1 == h_bo2) {
        cleanup();
        if (ast == HM_AUDIO_OK) {
            err = "row-ops fixed BO handles must be distinct";
            return HM_AUDIO_ERR_BACKEND;
        }
        return ast;
    }
    const struct {
        uint64_t handle;
        uint32_t arg;
        KernelBoFlag flag;
        uint64_t size;
    } fixed[4] = {
        {h_instr, 1, KernelBoFlag::Cacheable, instr_bytes},
        {h_bo0, 3, KernelBoFlag::HostOnly, sizeof(rowops::Input)},
        {h_bo1, 4, KernelBoFlag::HostOnly, sizeof(rowops::Aux)},
        {h_bo2, 5, KernelBoFlag::HostOnly, sizeof(rowops::Output)},
    };
    for (const auto &f : fixed) {
        BoIdentity id;
        if (!impl_->exec->query_bo_identity(f.handle, id) || id.unit != unit ||
            id.slot != uint32_t(XrtKernelSlot::RowOps) || id.arg_index != f.arg ||
            id.flag != f.flag || id.size != f.size) {
            cleanup();
            err = "row-ops allocated BO identity/size/flag invariant failed";
            return HM_AUDIO_ERR_BACKEND;
        }
    }
    impl_->unit = unit;
    impl_->instr_bo = h_instr;
    impl_->instr_bytes = instr_bytes;
    impl_->instr_words = uint32_t(instr_bytes / 4u);
    impl_->bo0 = h_bo0;
    impl_->bo1 = h_bo1;
    impl_->bo2 = h_bo2;
    impl_->silu_bf16 = init.silu_bf16;
    impl_->sigmoid_f32 = init.sigmoid_f32;
    impl_->initialized = true;
    impl_->faulted = false;
    impl_->slices.clear();
    impl_->ring_registered = false;
    impl_->next_slice_id = 1;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::register_ring(uint64_t ring_bo_handle, std::string &err) {
    const auto st = impl_->check_ready(err);
    if (st != HM_AUDIO_OK) return st;
    if (impl_->ring_registered) {
        err = "row-ops ring is already registered";
        return HM_AUDIO_ERR_INVALID;
    }
    if (ring_bo_handle == impl_->instr_bo || ring_bo_handle == impl_->bo0 ||
        ring_bo_handle == impl_->bo1 || ring_bo_handle == impl_->bo2) {
        err = "row-ops ring handle aliases a fixed row-ops BO";
        return HM_AUDIO_ERR_INVALID;
    }
    BoIdentity id;
    if (!impl_->exec->query_bo_identity(ring_bo_handle, id)) {
        err = "unknown row-ops ring BO handle";
        return HM_AUDIO_ERR_INVALID;
    }
    if (id.slot != uint32_t(XrtKernelSlot::RowOps) || id.unit != impl_->unit) {
        err = "crossed context: row-ops ring BO must belong to the slot-7 unit";
        return HM_AUDIO_ERR_INVALID;
    }
    if (id.size != rowops::kRingBytes) {
        err = "row-ops ring BO must be exactly 256 MiB version 1";
        return HM_AUDIO_ERR_INVALID;
    }
    if (id.flag != KernelBoFlag::HostOnly && id.flag != KernelBoFlag::Normal) {
        err = "row-ops ring BO flag must be host_only or normal";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t fixed_total = 0, total = 0;
    if (!add_overflow(impl_->instr_bytes, kRowOpsDataBytes, fixed_total) ||
        !add_overflow(fixed_total, rowops::kRingBytes, total) ||
        total > impl_->limits.max_aggregate_bytes) {
        err = "row-ops aggregate memory limit cannot admit the 256 MiB ring";
        return HM_AUDIO_ERR_INVALID;
    }
    impl_->ring_handle = ring_bo_handle;
    impl_->ring_unit = id.unit;
    impl_->ring_registered = true;
    impl_->slices.clear();
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::release_ring(std::string &err) {
    const auto st = impl_->check_initialized(err);
    if (st != HM_AUDIO_OK) return st;
    if (!impl_->ring_registered) {
        err = "row-ops ring is not registered";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->slices.empty()) {
        err = "cannot release row-ops ring with live slices";
        return HM_AUDIO_ERR_INVALID;
    }
    impl_->ring_registered = false;
    impl_->ring_handle = 0;
    impl_->ring_unit = 0;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::slice_mel(bool pong, uint64_t &out_slice_id, std::string &err) {
    const auto region = rowops::mel_region(pong);
    return impl_->reserve_region_slice(region.offset, 3501u, 128u, &region, out_slice_id, err);
}

hm_audio_status_t RowOpsRuntime::slice_kv(bool cross, uint32_t layer, bool value,
                                          uint64_t &out_slice_id, std::string &err) {
    if (layer >= 4) {
        err = "row-ops KV layer index must be in 0..3";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto region = rowops::kv_region(cross, layer, value);
    const uint32_t rows = cross ? 438u : 4096u;
    const uint32_t width = cross ? 1024u : 512u;
    return impl_->reserve_region_slice(region.offset, rows, width, &region, out_slice_id, err);
}

hm_audio_status_t RowOpsRuntime::slice_activation(bool pong, uint64_t offset_in_region_bytes,
                                                  uint32_t rows, uint32_t width,
                                                  uint64_t &out_slice_id, std::string &err) {
    const auto region = rowops::activation_region(pong);
    if (offset_in_region_bytes > region.bytes) {
        err = "row-ops activation slice offset exceeds 64 MiB region";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t bytes = 0;
    if (!mul_overflow(width, 2ull, bytes) || !mul_overflow(rows, bytes, bytes) ||
        bytes > region.bytes - offset_in_region_bytes) {
        err = "row-ops activation slice range exceeds 64 MiB region";
        return HM_AUDIO_ERR_INVALID;
    }
    return impl_->reserve_region_slice(region.offset + offset_in_region_bytes, rows, width,
                                       &region, out_slice_id, err);
}

hm_audio_status_t RowOpsRuntime::reserve_ring_slice(uint64_t offset, uint32_t rows, uint32_t width,
                                                    uint64_t &out_slice_id, std::string &err) {
    return impl_->reserve_region_slice(offset, rows, width, nullptr, out_slice_id, err);
}

hm_audio_status_t RowOpsRuntime::release_slice(uint64_t slice_id, std::string &err) {
    const auto st = impl_->check_initialized(err);
    if (st != HM_AUDIO_OK) return st;
    const auto it = impl_->slices.find(slice_id);
    if (it == impl_->slices.end()) {
        err = "unknown row-ops slice id";
        return HM_AUDIO_ERR_INVALID;
    }
    impl_->slices.erase(it);
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::ring_slice_info(uint64_t slice_id, RowOpsRingSliceInfo &out,
                                                 std::string &err) const {
    out = RowOpsRingSliceInfo{};
    const auto st = impl_->check_initialized(err);
    if (st != HM_AUDIO_OK) return st;
    const auto it = impl_->slices.find(slice_id);
    if (it == impl_->slices.end()) {
        err = "unknown row-ops slice id";
        return HM_AUDIO_ERR_INVALID;
    }
    out.handle = it->second.slice.handle;
    out.offset = it->second.slice.offset;
    out.bytes = it->second.slice.bytes;
    out.rows = it->second.rows;
    out.width = it->second.width;
    out.stride_bytes = it->second.stride_bytes;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::read_ring_range(uint64_t slice_id, uint64_t offset_in_slice_bytes,
                                                 std::span<uint16_t> dst, std::string &err) {
    const auto st = impl_->check_ready(err);
    if (st != HM_AUDIO_OK) return st;
    const auto sit = impl_->slices.find(slice_id);
    if (sit == impl_->slices.end()) {
        err = "unknown row-ops slice id";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->verify_ring_identity(err)) return HM_AUDIO_ERR_INVALID;
    if (offset_in_slice_bytes % 2u != 0) {
        err = "row-ops ring read offset must be BF16 aligned";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &slice = sit->second.slice;
    uint64_t bytes = 0;
    if (dst.empty() || !mul_overflow(uint64_t(dst.size()), 2ull, bytes) ||
        offset_in_slice_bytes > slice.bytes || bytes > slice.bytes - offset_in_slice_bytes) {
        err = "row-ops ring read range exceeds slice";
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    const auto rst = impl_->exec->read_bo_range(
        impl_->ring_handle, slice.offset + offset_in_slice_bytes, raw.data(), raw.size(), err);
    if (rst != HM_AUDIO_OK) return rst;
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = load_le16(raw.data() + i * 2u);
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::write_ring_range(uint64_t slice_id, uint64_t offset_in_slice_bytes,
                                                  std::span<const uint16_t> src, std::string &err) {
    const auto st = impl_->check_ready(err);
    if (st != HM_AUDIO_OK) return st;
    const auto sit = impl_->slices.find(slice_id);
    if (sit == impl_->slices.end()) {
        err = "unknown row-ops slice id";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->verify_ring_identity(err)) return HM_AUDIO_ERR_INVALID;
    if (offset_in_slice_bytes % 2u != 0) {
        err = "row-ops ring write offset must be BF16 aligned";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &slice = sit->second.slice;
    uint64_t bytes = 0;
    if (src.empty() || !mul_overflow(uint64_t(src.size()), 2ull, bytes) ||
        offset_in_slice_bytes > slice.bytes ||
        bytes > slice.bytes - offset_in_slice_bytes) {
        err = "row-ops ring write range exceeds slice";
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    for (size_t i = 0; i < src.size(); ++i) store_le16(raw.data() + i * 2u, src[i]);
    return impl_->exec->write_bo_range(impl_->ring_handle, slice.offset + offset_in_slice_bytes,
                                       raw.data(), raw.size(), err);
}

hm_audio_status_t RowOpsRuntime::execute_row(const RowOpsRowRequest &request,
                                             std::span<uint16_t> out, RowOpsRowResult &result,
                                             std::string &err) {
    result = RowOpsRowResult{};
    const auto st = impl_->check_ready(err);
    if (st != HM_AUDIO_OK) return st;
    if (!impl_->verify_fixed(err)) return HM_AUDIO_ERR_INVALID;

    rowops::Command cmd{};
    cmd.version = rowops::kVersion;
    cmd.op = request.op;
    cmd.width = request.width;
    cmd.valid = request.valid;
    cmd.token = request.token;
    if (!rowops::valid_command(cmd)) {
        err = "row-ops command violates rowops_abi.hpp valid_command";
        return HM_AUDIO_ERR_INVALID;
    }

    uint64_t x_elems = 0, y_elems = 0;
    bool use_silu = false;
    bool use_sigmoid = false;
    if (!rowops_io_counts(cmd, x_elems, y_elems, use_silu, use_sigmoid, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    const uint32_t expected_out = rowops::output_count(cmd);
    if (x_elems > sizeof(rowops::Input::x) / 2u || y_elems > sizeof(rowops::Aux::y) / 2u ||
        expected_out > sizeof(rowops::Output::data) / 2u) {
        err = "row-ops row geometry exceeds fixed BO capacities";
        return HM_AUDIO_ERR_INVALID;
    }
    if (request.x.size() != x_elems || request.y.size() != y_elems ||
        out.size() < expected_out) {
        err = "row-ops input/output spans do not match command geometry";
        return HM_AUDIO_ERR_INVALID;
    }
    if (use_silu && impl_->silu_bf16.size() != 4096u) {
        err = "row-ops Silu/SwiGlu requires AOT-supplied 8192-byte silu.bf16 table";
        return HM_AUDIO_ERR_INVALID;
    }
    if (use_sigmoid && impl_->sigmoid_f32.size() != 16384u) {
        err = "row-ops Glu requires AOT-supplied 16384-byte sigmoid.f32 table";
        return HM_AUDIO_ERR_INVALID;
    }

    std::array<uint8_t, sizeof(rowops::Input)> b0{};
    store_le32(b0.data() + 0, cmd.version);
    store_le32(b0.data() + 4, uint32_t(cmd.op));
    store_le32(b0.data() + 8, cmd.width);
    store_le32(b0.data() + 12, cmd.valid);
    store_le32(b0.data() + 16, cmd.token);
    for (size_t i = 0; i < request.x.size(); ++i) {
        store_le16(b0.data() + sizeof(rowops::Command) + i * 2u, request.x[i]);
    }
    std::array<uint8_t, sizeof(rowops::Aux)> b1{};
    for (size_t i = 0; i < request.y.size(); ++i) {
        store_le16(b1.data() + i * 2u, request.y[i]);
    }
    if (use_silu) {
        for (size_t i = 0; i < 4096u; ++i) {
            store_le16(b1.data() + 4096u * 2u + i * 2u, impl_->silu_bf16[i]);
        }
    }
    if (use_sigmoid) {
        std::memcpy(b1.data(), impl_->sigmoid_f32.data(), b1.size());
    }

    const std::array<rowops::Slice, 4> views{{
        {impl_->instr_bo, impl_->unit, impl_->instr_bytes, 0, impl_->instr_bytes},
        {impl_->bo0, impl_->unit, sizeof(rowops::Input), 0, sizeof(rowops::Input)},
        {impl_->bo1, impl_->unit, sizeof(rowops::Aux), 0, sizeof(rowops::Aux)},
        {impl_->bo2, impl_->unit, sizeof(rowops::Output), 0, sizeof(rowops::Output)},
    }};
    if (!rowops::valid_dispatch(cmd, impl_->unit, impl_->instr_words, views, 0)) {
        err = "row-ops valid_dispatch rejected BO ranges/identity/command";
        return HM_AUDIO_ERR_INVALID;
    }

    auto wst = impl_->exec->write_bo_range(impl_->bo0, 0, b0.data(), b0.size(), err);
    if (wst == HM_AUDIO_OK)
        wst = impl_->exec->write_bo_range(impl_->bo1, 0, b1.data(), b1.size(), err);
    if (wst != HM_AUDIO_OK) return wst;

    KernelInvocation invocation;
    invocation.scalars = {{0, rowops::kAbi.opcode}, {2, impl_->instr_words}};
    invocation.buffers = {{1, impl_->instr_bo},
                          {3, impl_->bo0},
                          {4, impl_->bo1},
                          {5, impl_->bo2}};
    invocation.dma.transfers = {
        {impl_->bo0, DmaDirection::ToDevice, 0, sizeof(rowops::Input)},
        {impl_->bo1, DmaDirection::ToDevice, 0, sizeof(rowops::Aux)},
        {impl_->bo2, DmaDirection::FromDevice, 0, sizeof(rowops::Output)},
    };
    OperationBudgetRequest budget;
    budget.kind = OperationKind::RowOps;
    budget.explicit_bytes = 0;
    budget.host_dma_bytes = kRowOpsDataBytes;
    const auto est =
        impl_->exec->execute_rowops_kernel(XrtKernelSlot::RowOps, invocation, budget, err);
    if (est != HM_AUDIO_OK) return est;

    std::array<uint8_t, sizeof(rowops::Output)> b2{};
    const auto rst =
        impl_->exec->read_bo_range(impl_->bo2, 0, b2.data(), b2.size(), err);
    if (rst != HM_AUDIO_OK) return rst;
    const uint32_t status = load_le32(b2.data() + 0);
    const uint32_t reply_op = load_le32(b2.data() + 4);
    const uint32_t count = load_le32(b2.data() + 8);
    const uint32_t argmax_id = load_le32(b2.data() + 12);
    bool reserved_zero = true;
    for (size_t i = 0; i < sizeof(rowops::Reply::reserved) / 4u; ++i) {
        if (load_le32(b2.data() + 16u + i * 4u) != 0) reserved_zero = false;
    }
    if (status != uint32_t(rowops::Status::Ok) || reply_op != uint32_t(cmd.op) ||
        count != expected_out || !reserved_zero ||
        (request.op == rowops::Op::Argmax && argmax_id >= request.width)) {
        impl_->faulted = true;
        err = "row-ops NPU reply failed validation (status/op/count/argmax/reserved)";
        return HM_AUDIO_ERR_BACKEND;
    }
    result.valid_output_count = count;
    result.argmax_id = argmax_id;
    if (request.op != rowops::Op::Argmax) {
        for (uint32_t i = 0; i < expected_out; ++i) {
            out[i] = load_le16(b2.data() + sizeof(rowops::Reply) + size_t(i) * 2u);
        }
    }
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::read(uint64_t canonical_handle, uint64_t byte_offset,
                                      std::span<uint16_t> dst, std::string &err) {
    const auto st = impl_->check_ready(err);
    if (st != HM_AUDIO_OK) return st;
    if (canonical_handle == 0 || dst.empty() || (byte_offset & 1u) != 0) {
        err = "row-ops read requires a handle, non-empty span, and 2-byte aligned byte offset";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t bytes = 0;
    if (!mul_overflow(uint64_t(dst.size()), 2ull, bytes)) {
        err = "row-ops read span size overflow";
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(bytes));
    const auto rst = impl_->exec->read_bo_range(canonical_handle, byte_offset, raw.data(),
                                                raw.size(), err);
    if (rst != HM_AUDIO_OK) return rst;
    for (size_t i = 0; i < dst.size(); ++i) dst[i] = load_le16(raw.data() + i * 2u);
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t RowOpsRuntime::submit(const rowops::Input &input, const rowops::Aux &aux,
                                        rowops::Output &output, std::string &err) {
    if (!rowops::valid_command(input.command)) {
        err = "row-ops submit command failed final ABI validation";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t x_elems = 0, y_elems = 0;
    bool use_silu = false, use_sigmoid = false;
    if (!rowops_io_counts(input.command, x_elems, y_elems, use_silu, use_sigmoid, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    if (x_elems > sizeof(input.x) / 2u || y_elems > sizeof(aux.y) / 2u) {
        err = "row-ops submit geometry exceeds Input/Aux capacities";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint32_t out_count = rowops::output_count(input.command);
    if (out_count > sizeof(output.data) / 2u) {
        err = "row-ops submit output count exceeds Output capacity";
        return HM_AUDIO_ERR_INVALID;
    }
    RowOpsRowRequest req;
    req.op = input.command.op;
    req.width = input.command.width;
    req.valid = input.command.valid;
    req.token = input.command.token;
    req.x = std::span<const uint16_t>(input.x, static_cast<size_t>(x_elems));
    req.y = std::span<const uint16_t>(aux.y, static_cast<size_t>(y_elems));
    RowOpsRowResult res;
    const auto st = execute_row(req, std::span<uint16_t>(output.data, out_count), res, err);
    if (st != HM_AUDIO_OK) return st;
    rowops::Reply reply{};
    reply.status = rowops::Status::Ok;
    reply.op = input.command.op;
    reply.count = res.valid_output_count;
    reply.argmax_id = res.argmax_id;
    output.reply = reply;
    for (uint32_t i = res.valid_output_count; i < 4096u; ++i) output.data[i] = 0;
    err.clear();
    return HM_AUDIO_OK;
}

} // namespace hm::audio::xdna2
