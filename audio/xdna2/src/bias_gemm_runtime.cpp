#include "bias_gemm_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <utility>

namespace hm::audio::xdna2 {
namespace {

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
    return uint16_t(uint16_t(src[0]) | (uint16_t(src[1]) << 8u));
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

int32_t group_id_for(uint32_t index) {
    switch (index) {
    case 1: return 1;
    case 3: return 3;
    case 4: return 4;
    case 5: return 5;
    default: return -1;
    }
}

bool read_file_capped(const std::string &path, uint64_t cap, std::vector<uint8_t> &out,
                      std::string &err) {
    out.clear();
    if (path.empty() || path.find('\0') != std::string::npos) {
        err = "biased GEMM switches path is empty or contains NUL";
        return false;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.good()) {
        err = "biased GEMM switches file cannot be opened: " + path;
        return false;
    }
    const std::streamoff size = in.tellg();
    if (size <= 0 || uint64_t(size) > cap) {
        err = "biased GEMM switches file size out of range: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char *>(out.data()), size)) {
        err = "biased GEMM switches file read failed: " + path;
        return false;
    }
    return true;
}

uint64_t frontend_m_total(BiasGemmFrontendKind kind, uint32_t valid_mel, std::string &err) {
    const uint64_t t = valid_mel;
    switch (kind) {
    case BiasGemmFrontendKind::FirstConv9x256: return ((t + 1ull) / 2ull) * 64ull;
    case BiasGemmFrontendKind::PointwiseStage1: return ((t + 3ull) / 4ull) * 32ull;
    case BiasGemmFrontendKind::PointwiseStage2: return ((t + 7ull) / 8ull) * 16ull;
    }
    err = "unknown biased GEMM front-end kind";
    return 0;
}

} // namespace

KernelAbi bias_gemm_kernel_abi() {
    KernelAbi abi;
    abi.kernel_name = bias::name;
    for (uint32_t i = 0; i < std::size(bias::arguments); ++i) {
        const auto &a = bias::arguments[i];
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

bool validate_bias_gemm_kernel_abi(const KernelAbi &abi, std::string &err) {
    if (!validate_kernel_abi(abi, err)) return false;
    if (abi.kernel_name != bias::name) {
        err = "biased GEMM ABI kernel name must be HM_BIAS";
        return false;
    }
    const KernelAbi expected = bias_gemm_kernel_abi();
    if (abi.args.size() != expected.args.size()) {
        err = "biased GEMM ABI requires exactly 6 arguments";
        return false;
    }
    for (size_t i = 0; i < abi.args.size(); ++i) {
        const auto &a = abi.args[i];
        const auto &e = expected.args[i];
        if (a.index != e.index || a.kind != e.kind || a.name != e.name ||
            a.min_buffer_bytes != e.min_buffer_bytes || a.byte_offset != e.byte_offset ||
            a.bo_flag != e.bo_flag || a.memory_group != e.memory_group) {
            err = "biased GEMM ABI argument " + std::to_string(i) + " does not match HM_BIAS ABI";
            return false;
        }
    }
    return true;
}

bool validate_bias_gemm_bank_groups(const HostUnitInfo &info, std::string &err) {
    if (info.kernel_name != "HM_BIAS") {
        err = "biased GEMM slot 8 kernel name must be HM_BIAS";
        return false;
    }
    if (info.arg_count != 6u || info.arg_group_ids.size() != 6u) {
        err = "biased GEMM exact kernel.group_id bank metadata for six arguments is required";
        return false;
    }
    if (info.arg_metadata_known) {
        const std::vector<bool> expected = {false, true, false, true, true, true};
        if (info.arg_is_buffer != expected) {
            err = "biased GEMM kernel argument buffer metadata does not match HM_BIAS ABI";
            return false;
        }
    }
    const int32_t expected_groups[6] = {-1, 1, -1, 3, 4, 5};
    for (uint32_t i : {1u, 3u, 4u, 5u}) {
        if (info.arg_group_ids[i] != expected_groups[i]) {
            err = "biased GEMM bank group mismatch for arg " + std::to_string(i);
            return false;
        }
    }
    return true;
}

bool bias_gemm_mpad_for_chunk(uint32_t m, uint32_t &m_pad, std::string &err) {
    m_pad = 0;
    if (m == 0 || m > kBiasGemmMpadTable.back()) {
        err = "biased GEMM chunk M must be within 1..448";
        return false;
    }
    for (uint32_t candidate : kBiasGemmMpadTable) {
        if (candidate >= m) {
            m_pad = candidate;
            return true;
        }
    }
    err = "biased GEMM chunk M has no M_pad bucket";
    return false;
}

bool bias_gemm_mpad_for_valid_mel(uint32_t valid_mel, uint32_t &m_valid, uint32_t &m_pad,
                                  std::string &err) {
    m_valid = m_pad = 0;
    if (valid_mel == 0 || valid_mel > kMaxMelFrames) {
        err = "valid_mel must be within 1..3501 for biased encoder GEMM";
        return false;
    }
    m_valid = (valid_mel + 7u) / 8u;
    if (m_valid == 0 || m_valid > 438u) {
        err = "ceil(valid_mel/8) must be within 1..438 for biased encoder GEMM";
        return false;
    }
    return bias_gemm_mpad_for_chunk(m_valid, m_pad, err);
}

bool bias_gemm_frontend_plan(BiasGemmFrontendKind kind, uint32_t valid_mel,
                             BiasGemmFrontendPlan &out, std::string &err) {
    out = BiasGemmFrontendPlan{};
    if (valid_mel == 0 || valid_mel > kMaxMelFrames) {
        err = "valid_mel must be within 1..3501 for biased front-end plan";
        return false;
    }
    const uint64_t total = frontend_m_total(kind, valid_mel, err);
    if (total == 0) return false;
    out.kind = kind;
    out.valid_mel = valid_mel;
    out.m_total = total;
    uint64_t offset = 0;
    while (offset < total) {
        const uint64_t remaining = total - offset;
        const uint32_t len = uint32_t(std::min<uint64_t>(remaining, 448ull));
        uint32_t mpad = 0;
        if (!bias_gemm_mpad_for_chunk(len, mpad, err)) return false;
        out.chunks.push_back(BiasGemmChunk{uint32_t(offset), len, mpad});
        offset += len;
    }
    return true;
}

bool bias_gemm_valid_shape(uint32_t cols, const BiasGemmShapeSpec &spec, bias::Layout &out,
                           std::string &err) {
    out = bias::Layout{0, 0, 0, 0};
    if (cols != 1u && cols != 2u) {
        err = "biased GEMM slot supports cols 1 or 2 only";
        return false;
    }
    bias::Layout layout{cols, spec.m_padded, spec.k_valid, spec.n_padded};
    if (!layout.valid()) {
        err = "biased GEMM shape violates HM_BIAS layout valid()";
        return false;
    }
    out = layout;
    return true;
}

bool bias_gemm_shape_key(const BiasGemmShapeSpec &spec, std::string &out) {
    out = "m" + std::to_string(spec.m_padded) + "_k" + std::to_string(spec.k_valid) + "_n" +
          std::to_string(spec.n_padded);
    return spec.m_padded != 0 && spec.k_valid != 0 && spec.n_padded != 0;
}

std::vector<BiasGemmShapeSpec> bias_gemm_manifest_shapes(uint32_t cols) {
    std::vector<BiasGemmShapeSpec> out;
    if (cols != 1u && cols != 2u) return out;
    const std::array<std::pair<uint32_t, uint32_t>, 8> pairs = {{
        {4096u, 768u}, {768u, 2304u}, {2304u, 768u}, {768u, 768u},
        {768u, 1536u}, {768u, 15104u}, {9u, 256u}, {256u, 256u},
    }};
    for (const auto &[k, n] : pairs) {
        for (uint32_t m : kBiasGemmMpadTable) {
            BiasGemmShapeSpec spec{m, k, n};
            bias::Layout layout{cols, spec.m_padded, spec.k_valid, spec.n_padded};
            if (layout.valid()) out.push_back(spec);
        }
    }
    return out;
}

const std::array<BiasGemmPlanEntry, 9> &bias_gemm_plan_table() {
    static const std::array<BiasGemmPlanEntry, 9> table = {{
        {"ffn_gate_up", BiasGemmPriority::Ffn, 768u, 2304u, 96u, false,
         BiasGemmFrontendKind::FirstConv9x256},
        {"ffn_down", BiasGemmPriority::Ffn, 2304u, 768u, 48u, false,
         BiasGemmFrontendKind::FirstConv9x256},
        {"attn_out_or_second_pointwise", BiasGemmPriority::PointwiseOutput, 768u, 768u, 48u, false,
         BiasGemmFrontendKind::FirstConv9x256},
        {"first_pointwise", BiasGemmPriority::PointwiseOutput, 768u, 1536u, 24u, false,
         BiasGemmFrontendKind::FirstConv9x256},
        {"ctc_head", BiasGemmPriority::CtcSubsampler, 768u, 15104u, 1u, false,
         BiasGemmFrontendKind::FirstConv9x256},
        {"subsampler_out", BiasGemmPriority::CtcSubsampler, 4096u, 768u, 1u, false,
         BiasGemmFrontendKind::FirstConv9x256},
        {"frontend_first_conv", BiasGemmPriority::CtcSubsampler, 9u, 256u, 1u, true,
         BiasGemmFrontendKind::FirstConv9x256},
        {"frontend_pointwise_stage1", BiasGemmPriority::CtcSubsampler, 256u, 256u, 1u, true,
         BiasGemmFrontendKind::PointwiseStage1},
        {"frontend_pointwise_stage2", BiasGemmPriority::CtcSubsampler, 256u, 256u, 1u, true,
         BiasGemmFrontendKind::PointwiseStage2},
    }};
    return table;
}

bool pack_bias_gemm_weights(const bias::Layout &layout, const uint16_t *w_nk,
                            const uint16_t *bias_n, std::vector<uint16_t> &out, std::string &err) {
    out.clear();
    if (!layout.valid() || !w_nk || !bias_n) {
        err = "biased GEMM weight pack requires valid layout and non-null inputs";
        return false;
    }
    const size_t n_valid = layout.logical_n();
    const size_t k = layout.k;
    const uint64_t elems64 = layout.b_bytes() / 2u;
    if (elems64 == 0 || elems64 > std::numeric_limits<size_t>::max()) {
        err = "biased GEMM B panel size out of range";
        return false;
    }
    out.assign(static_cast<size_t>(elems64), 0u);
    for (size_t n = 0; n < n_valid; ++n) {
        for (size_t inner = 0; inner < k; ++inner) {
            const size_t idx = layout.b(inner, n);
            if (idx >= out.size()) {
                err = "biased GEMM B weight offset out of bounds";
                out.clear();
                return false;
            }
            out[idx] = w_nk[n * k + inner];
        }
        const size_t bidx = layout.bias(n);
        if (bidx >= out.size()) {
            err = "biased GEMM B bias offset out of bounds";
            out.clear();
            return false;
        }
        out[bidx] = bias_n[n];
    }
    return true;
}

bool pack_bias_gemm_activation(const bias::Layout &layout, const uint16_t *src_mk,
                               uint32_t m_valid, std::vector<uint16_t> &out, std::string &err) {
    out.clear();
    if (!layout.valid() || !src_mk || m_valid == 0 || m_valid > layout.m) {
        err = "biased GEMM activation pack requires valid layout and 1..M valid rows";
        return false;
    }
    const uint64_t elems64 = layout.a_bytes() / 2u;
    if (elems64 == 0 || elems64 > std::numeric_limits<size_t>::max()) {
        err = "biased GEMM A panel size out of range";
        return false;
    }
    out.assign(static_cast<size_t>(elems64), 0u);
    const size_t k = layout.k;
    for (size_t row = 0; row < m_valid; ++row) {
        for (size_t inner = 0; inner < k; ++inner) {
            const size_t idx = layout.a(row, inner);
            if (idx >= out.size()) {
                err = "biased GEMM A offset out of bounds";
                out.clear();
                return false;
            }
            out[idx] = src_mk[row * k + inner];
        }
    }
    return true;
}

bool unpack_bias_gemm_output(const bias::Layout &layout, const uint16_t *c_packed,
                             uint32_t m_valid, std::vector<uint16_t> &out, std::string &err) {
    out.clear();
    if (!layout.valid() || !c_packed || m_valid == 0 || m_valid > layout.m) {
        err = "biased GEMM output unpack requires valid layout and 1..M valid rows";
        return false;
    }
    const size_t n_valid = layout.logical_n();
    const uint64_t c_elems = layout.c_bytes() / 2u;
    uint64_t out_elems = 0;
    if (!mul_overflow(m_valid, n_valid, out_elems) ||
        out_elems > std::numeric_limits<size_t>::max()) {
        err = "biased GEMM output element count overflow";
        return false;
    }
    out.assign(static_cast<size_t>(out_elems), 0u);
    for (size_t row = 0; row < m_valid; ++row) {
        for (size_t col = 0; col < n_valid; ++col) {
            const size_t idx = layout.c(row, col);
            if (idx >= c_elems) {
                err = "biased GEMM C offset out of bounds";
                out.clear();
                return false;
            }
            out[row * n_valid + col] = c_packed[idx];
        }
    }
    return true;
}

struct BiasGemmRuntime::Impl {
    enum class OwnedKind : uint8_t { Instr, Weight, Activation, Output };
    struct ShapeRec {
        uint32_t id = 0;
        BiasGemmShapeSpec spec{};
        bias::Layout layout{0, 0, 0, 0};
        bool switches_ready = false;
        uint64_t instr_bo = 0;
        uint32_t instr_words = 0;
    };
    struct WeightRec {
        uint64_t handle = 0;
        uint64_t bytes = 0;
        uint32_t cols = 0;
        uint32_t k = 0;
        uint32_t n_padded = 0;
        uint64_t unit = 0;
    };
    struct OwnedRec {
        uint64_t handle = 0;
        uint64_t bytes = 0;
        OwnedKind kind = OwnedKind::Instr;
        uint32_t shape_id = 0;
    };

    XrtAotExecutor *exec = nullptr;
    BiasGemmLimits limits{};
    std::string init_error;
    bool initialized = false;
    uint32_t cols = 0;
    uint64_t unit = 0;
    uint32_t next_shape_id = 1;
    std::unordered_map<uint32_t, ShapeRec> shapes;
    std::unordered_map<uint64_t, WeightRec> weights;
    std::unordered_map<uint64_t, OwnedRec> owned;
    uint64_t load_dma_bytes_total = 0;
    uint64_t dma_bytes_total = 0;
    uint64_t last_dma_bytes = 0;

    uint64_t owned_sum(OwnedKind kind, bool filter = false) const {
        uint64_t total = 0;
        for (const auto &[handle, rec] : owned) {
            (void)handle;
            if (!filter || rec.kind == kind) total += rec.bytes;
        }
        return total;
    }

    uint64_t host_bo_bytes() const {
        uint64_t total = owned_sum(OwnedKind::Instr, false);
        for (const auto &[handle, rec] : weights) {
            if (owned.find(handle) == owned.end()) total += rec.bytes;
        }
        return total;
    }

    uint64_t resident_b_bytes() const {
        uint64_t total = 0;
        for (const auto &[handle, rec] : weights) {
            (void)handle;
            total += rec.bytes;
        }
        return total;
    }

    hm_audio_status_t check_open(std::string &err) const {
        if (!init_error.empty()) {
            err = init_error;
            return HM_AUDIO_ERR_INVALID;
        }
        if (!initialized) {
            err = "biased GEMM runtime is not initialized";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (!exec || !exec->is_ready()) {
            err = "biased GEMM runtime executor is not ready";
            return HM_AUDIO_ERR_NPU_UNAVAILABLE;
        }
        if (exec->faulted()) {
            err = "XRT executor is faulted";
            return HM_AUDIO_ERR_BACKEND;
        }
        return HM_AUDIO_OK;
    }

    bool check_host_add(uint64_t add, std::string &err) const {
        if (limits.max_host_bo_bytes == 0) return true;
        const uint64_t current = host_bo_bytes();
        if (current > limits.max_host_bo_bytes || add > limits.max_host_bo_bytes - current) {
            err = "biased GEMM host BO budget cap exceeded";
            return false;
        }
        return true;
    }

    bool check_resident_add(uint64_t add, std::string &err) const {
        if (limits.max_resident_b_bytes == 0) return true;
        const uint64_t current = resident_b_bytes();
        if (current > limits.max_resident_b_bytes || add > limits.max_resident_b_bytes - current) {
            err = "biased GEMM resident B budget cap exceeded";
            return false;
        }
        return true;
    }

    bool verify_bo(uint64_t handle, uint32_t arg_index, KernelBoFlag flag, uint64_t size,
                   std::string &err) const {
        BoIdentity identity;
        if (!exec->query_bo_identity(handle, identity)) {
            err = "biased GEMM BO handle is unknown";
            return false;
        }
        if (identity.slot != uint32_t(XrtKernelSlot::BiasGemm) || identity.unit != unit ||
            identity.arg_index != arg_index || identity.flag != flag || identity.size != size) {
            err = "biased GEMM BO identity/bank/range violates slot-8 contract";
            return false;
        }
        return true;
    }

    hm_audio_status_t release_owned(uint64_t handle, std::string &err) {
        auto it = owned.find(handle);
        if (it == owned.end()) {
            err = "biased GEMM BO is not owned by runtime";
            return HM_AUDIO_ERR_INVALID;
        }
        if (exec && exec->is_ready()) {
            const auto st = exec->release_bo(handle, err);
            if (st != HM_AUDIO_OK) return st;
        }
        owned.erase(it);
        return HM_AUDIO_OK;
    }

    void release_frontend_switches(ShapeRec &rec, std::string &err) {
        if (!rec.switches_ready || rec.instr_bo == 0) return;
        const uint64_t h = rec.instr_bo;
        rec.switches_ready = false;
        rec.instr_bo = 0;
        rec.instr_words = 0;
        if (owned.find(h) != owned.end() && exec && exec->is_ready()) {
            std::string ignored;
            (void)exec->release_bo(h, ignored);
            owned.erase(h);
        }
        err.clear();
    }
};

BiasGemmRuntime::BiasGemmRuntime(XrtAotExecutor &executor, const BiasGemmLimits &limits)
    : impl_(new Impl()) {
    impl_->exec = &executor;
    impl_->limits = limits;
    if (limits.max_dma_bytes_per_call == 0) {
        impl_->init_error = "biased GEMM max_dma_bytes_per_call must be positive";
    }
}

BiasGemmRuntime::~BiasGemmRuntime() {
    close();
    delete impl_;
    impl_ = nullptr;
}

bool BiasGemmRuntime::is_open() const {
    return impl_ && impl_->initialized && impl_->init_error.empty();
}

bool BiasGemmRuntime::faulted() const {
    return impl_ && impl_->exec && impl_->exec->faulted();
}

uint32_t BiasGemmRuntime::cols() const { return impl_ && impl_->initialized ? impl_->cols : 0; }

hm_audio_status_t BiasGemmRuntime::initialize(uint32_t expected_cols, std::string &err) {
    if (!impl_ || !impl_->init_error.empty()) {
        err = impl_ && !impl_->init_error.empty() ? impl_->init_error : "invalid runtime";
        return HM_AUDIO_ERR_INVALID;
    }
    if (impl_->initialized) {
        err = "biased GEMM runtime is already initialized";
        return HM_AUDIO_ERR_INVALID;
    }
    if (expected_cols != 1u && expected_cols != 2u) {
        err = "biased GEMM runtime supports cols 1 or 2";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->exec || !impl_->exec->is_ready()) {
        err = "biased GEMM runtime executor is not ready";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    if (impl_->exec->faulted()) {
        err = "XRT executor is faulted";
        return HM_AUDIO_ERR_BACKEND;
    }
    uint32_t loaded_cols = 0;
    auto st = impl_->exec->bias_gemm_unit_cols(loaded_cols, err);
    if (st != HM_AUDIO_OK) return st;
    if (loaded_cols != expected_cols) {
        err = "biased GEMM runtime cols does not match loaded slot 8 partition";
        return HM_AUDIO_ERR_INVALID;
    }
    HostUnitInfo info;
    if (!impl_->exec->slot_unit_info(XrtKernelSlot::BiasGemm, info)) {
        err = "biased GEMM slot 8 unit info unavailable";
        return HM_AUDIO_ERR_BACKEND;
    }
    if (!validate_bias_gemm_bank_groups(info, err)) return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    const KernelAbi expected = bias_gemm_kernel_abi();
    if (!validate_bias_gemm_kernel_abi(expected, err)) return HM_AUDIO_ERR_INVALID;
    if (impl_->exec->has_kernel_abi(XrtKernelSlot::BiasGemm)) {
        KernelAbi current;
        if (!impl_->exec->kernel_abi(XrtKernelSlot::BiasGemm, current) ||
            !validate_bias_gemm_kernel_abi(current, err)) {
            err = "installed slot 8 ABI does not match stable HM_BIAS ABI";
            return HM_AUDIO_ERR_INVALID;
        }
    } else {
        st = impl_->exec->install_kernel_abi(XrtKernelSlot::BiasGemm, expected, err);
        if (st != HM_AUDIO_OK) return st;
    }
    uint64_t unit = 0;
    st = impl_->exec->slot_unit(XrtKernelSlot::BiasGemm, unit, err);
    if (st != HM_AUDIO_OK) return st;
    impl_->cols = expected_cols;
    impl_->unit = unit;
    impl_->initialized = true;
    impl_->shapes.clear();
    impl_->weights.clear();
    impl_->owned.clear();
    impl_->load_dma_bytes_total = 0;
    impl_->dma_bytes_total = 0;
    impl_->last_dma_bytes = 0;
    impl_->next_shape_id = 1;
    err.clear();
    return HM_AUDIO_OK;
}

void BiasGemmRuntime::close() {
    if (!impl_) return;
    for (auto &[handle, rec] : impl_->owned) {
        (void)rec;
        if (impl_->exec && impl_->exec->is_ready()) {
            std::string ignored;
            (void)impl_->exec->release_bo(handle, ignored);
        }
    }
    impl_->owned.clear();
    impl_->weights.clear();
    impl_->shapes.clear();
    impl_->initialized = false;
    impl_->cols = 0;
    impl_->unit = 0;
    impl_->load_dma_bytes_total = 0;
    impl_->dma_bytes_total = 0;
    impl_->last_dma_bytes = 0;
    impl_->next_shape_id = 1;
}

BiasGemmMemoryReport BiasGemmRuntime::memory_report() const {
    BiasGemmMemoryReport r;
    if (!impl_) return r;
    r.resident_b_bytes = impl_->resident_b_bytes();
    r.instr_bo_bytes = impl_->owned_sum(Impl::OwnedKind::Instr, true);
    r.activation_bo_bytes = impl_->owned_sum(Impl::OwnedKind::Activation, true);
    r.output_bo_bytes = impl_->owned_sum(Impl::OwnedKind::Output, true);
    r.weight_bo_bytes = impl_->owned_sum(Impl::OwnedKind::Weight, true);
    r.host_bo_bytes = impl_->host_bo_bytes();
    r.load_dma_bytes_total = impl_->load_dma_bytes_total;
    r.dma_bytes_total = impl_->dma_bytes_total;
    r.last_dma_bytes = impl_->last_dma_bytes;
    r.bound_weight_count = impl_->weights.size();
    r.live_shape_count = impl_->shapes.size();
    return r;
}

hm_audio_status_t BiasGemmRuntime::register_shape(const BiasGemmShapeSpec &spec,
                                                  uint32_t &out_shape_id, std::string &err) {
    out_shape_id = 0;
    const auto st = impl_->check_open(err);
    if (st != HM_AUDIO_OK) return st;
    bias::Layout layout{0, 0, 0, 0};
    if (!bias_gemm_valid_shape(impl_->cols, spec, layout, err)) return HM_AUDIO_ERR_INVALID;
    for (const auto &[id, rec] : impl_->shapes) {
        (void)id;
        if (rec.spec.m_padded == spec.m_padded && rec.spec.k_valid == spec.k_valid &&
            rec.spec.n_padded == spec.n_padded) {
            err = "biased GEMM shape is already registered";
            return HM_AUDIO_ERR_INVALID;
        }
    }
    if (impl_->next_shape_id == 0) {
        err = "biased GEMM shape id space exhausted";
        return HM_AUDIO_ERR_BACKEND;
    }
    const uint32_t id = impl_->next_shape_id++;
    Impl::ShapeRec rec;
    rec.id = id;
    rec.spec = spec;
    rec.layout = layout;
    impl_->shapes.emplace(id, rec);
    out_shape_id = id;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::prepare_switches(uint32_t shape_id, const uint8_t *bytes,
                                                    size_t size, std::string &err) {
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!bytes || size == 0 || (size & 3u) != 0 || size > kBiasGemmMaxSwitchesBytes) {
        err = "biased GEMM switches bytes must be non-empty, 4-byte aligned, <= 1 MiB";
        return HM_AUDIO_ERR_INVALID;
    }
    Impl::ShapeRec &rec = sit->second;
    impl_->release_frontend_switches(rec, err);
    if (!impl_->check_host_add(size, err)) return HM_AUDIO_ERR_INVALID;
    uint64_t handle = 0;
    auto st = impl_->exec->allocate_gemm_bo(XrtKernelSlot::BiasGemm, 1, size,
                                            KernelBoFlag::Cacheable, handle, err);
    if (st != HM_AUDIO_OK) return st;
    auto cleanup = [&]() {
        std::string ignored;
        (void)impl_->exec->release_bo(handle, ignored);
    };
    st = impl_->exec->write_bo_range(handle, 0, bytes, size, err);
    if (st == HM_AUDIO_OK) {
        st = impl_->exec->sync_bo_range(handle, DmaDirection::ToDevice, 0, size, err);
    }
    if (st != HM_AUDIO_OK) {
        cleanup();
        return st;
    }
    if (!impl_->verify_bo(handle, 1, KernelBoFlag::Cacheable, size, err)) {
        cleanup();
        return HM_AUDIO_ERR_BACKEND;
    }
    rec.switches_ready = true;
    rec.instr_bo = handle;
    rec.instr_words = uint32_t(size / 4u);
    impl_->owned.emplace(handle, Impl::OwnedRec{handle, size, Impl::OwnedKind::Instr, shape_id});
    impl_->load_dma_bytes_total += size;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::prepare_switches_from_file(uint32_t shape_id,
                                                              const std::string &path,
                                                              std::string &err) {
    std::vector<uint8_t> bytes;
    if (!read_file_capped(path, kBiasGemmMaxSwitchesBytes, bytes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    return prepare_switches(shape_id, bytes.data(), bytes.size(), err);
}

hm_audio_status_t BiasGemmRuntime::allocate_activation(uint32_t shape_id, uint64_t &bo_a,
                                                       std::string &err) {
    bo_a = 0;
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t bytes = sit->second.layout.a_bytes();
    if (!impl_->check_host_add(bytes, err)) return HM_AUDIO_ERR_INVALID;
    uint64_t handle = 0;
    auto st = impl_->exec->allocate_gemm_bo(XrtKernelSlot::BiasGemm, 3, bytes,
                                            KernelBoFlag::HostOnly, handle, err);
    if (st != HM_AUDIO_OK) return st;
    if (!impl_->verify_bo(handle, 3, KernelBoFlag::HostOnly, bytes, err)) {
        std::string ignored;
        (void)impl_->exec->release_bo(handle, ignored);
        return HM_AUDIO_ERR_BACKEND;
    }
    impl_->owned.emplace(handle,
                         Impl::OwnedRec{handle, bytes, Impl::OwnedKind::Activation, shape_id});
    bo_a = handle;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::allocate_output(uint32_t shape_id, uint64_t &bo_c,
                                                   std::string &err) {
    bo_c = 0;
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t bytes = sit->second.layout.c_bytes();
    if (!impl_->check_host_add(bytes, err)) return HM_AUDIO_ERR_INVALID;
    uint64_t handle = 0;
    auto st = impl_->exec->allocate_gemm_bo(XrtKernelSlot::BiasGemm, 5, bytes,
                                            KernelBoFlag::HostOnly, handle, err);
    if (st != HM_AUDIO_OK) return st;
    if (!impl_->verify_bo(handle, 5, KernelBoFlag::HostOnly, bytes, err)) {
        std::string ignored;
        (void)impl_->exec->release_bo(handle, ignored);
        return HM_AUDIO_ERR_BACKEND;
    }
    impl_->owned.emplace(handle, Impl::OwnedRec{handle, bytes, Impl::OwnedKind::Output, shape_id});
    bo_c = handle;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::allocate_weights(uint32_t shape_id, uint64_t &bo_b,
                                                    std::string &err) {
    bo_b = 0;
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    const uint64_t bytes = sit->second.layout.b_bytes();
    if (!impl_->check_host_add(bytes, err)) return HM_AUDIO_ERR_INVALID;
    uint64_t handle = 0;
    auto st = impl_->exec->allocate_gemm_bo(XrtKernelSlot::BiasGemm, 4, bytes,
                                            KernelBoFlag::HostOnly, handle, err);
    if (st != HM_AUDIO_OK) return st;
    if (!impl_->verify_bo(handle, 4, KernelBoFlag::HostOnly, bytes, err)) {
        std::string ignored;
        (void)impl_->exec->release_bo(handle, ignored);
        return HM_AUDIO_ERR_BACKEND;
    }
    impl_->owned.emplace(handle, Impl::OwnedRec{handle, bytes, Impl::OwnedKind::Weight, shape_id});
    bo_b = handle;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::bind_weights(uint32_t shape_id, uint64_t bo_b,
                                                std::string &err) {
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &rec = sit->second;
    const uint64_t bytes = rec.layout.b_bytes();
    if (!impl_->verify_bo(bo_b, 4, KernelBoFlag::HostOnly, bytes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    const auto wit = impl_->weights.find(bo_b);
    if (wit != impl_->weights.end()) {
        const auto &w = wit->second;
        if (w.cols != impl_->cols || w.k != rec.layout.k || w.n_padded != rec.layout.n ||
            w.bytes != bytes || w.unit != impl_->unit) {
            err = "bound biased GEMM B panel has incompatible shape/partition";
            return HM_AUDIO_ERR_INVALID;
        }
        err.clear();
        return HM_AUDIO_OK;
    }
    if (!impl_->check_host_add(impl_->owned.count(bo_b) ? 0ull : bytes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    if (!impl_->check_resident_add(bytes, err)) return HM_AUDIO_ERR_INVALID;
    const auto st = impl_->exec->sync_bo_range(bo_b, DmaDirection::ToDevice, 0, bytes, err);
    if (st != HM_AUDIO_OK) return st;
    impl_->weights.emplace(bo_b, Impl::WeightRec{bo_b, bytes, impl_->cols,
                                                 uint32_t(rec.layout.k),
                                                 uint32_t(rec.layout.n), impl_->unit});
    impl_->load_dma_bytes_total += bytes;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::pack_activation(uint32_t shape_id, uint64_t bo_a,
                                                   const uint16_t *src_mk, uint32_t m_valid,
                                                   std::string &err) {
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &rec = sit->second;
    if (!impl_->verify_bo(bo_a, 3, KernelBoFlag::HostOnly, rec.layout.a_bytes(), err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint16_t> packed;
    if (!pack_bias_gemm_activation(rec.layout, src_mk, m_valid, packed, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint8_t> raw(packed.size() * 2u);
    for (size_t i = 0; i < packed.size(); ++i) store_le16(raw.data() + i * 2u, packed[i]);
    return impl_->exec->write_bo_range(bo_a, 0, raw.data(), raw.size(), err);
}

hm_audio_status_t BiasGemmRuntime::execute(uint32_t shape_id, uint64_t bo_b, uint64_t bo_a,
                                           uint64_t bo_c, std::string &err) {
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &rec = sit->second;
    const auto wit = impl_->weights.find(bo_b);
    if (wit == impl_->weights.end()) {
        err = "biased GEMM B panel is not bound";
        return HM_AUDIO_ERR_BACKEND;
    }
    const auto &w = wit->second;
    if (w.cols != impl_->cols || w.k != rec.layout.k || w.n_padded != rec.layout.n ||
        w.unit != impl_->unit) {
        err = "bound biased GEMM B layout does not match selected shape";
        return HM_AUDIO_ERR_INVALID;
    }
    if (!rec.switches_ready || rec.instr_bo == 0) {
        err = "biased GEMM shape switches are not prepared";
        return HM_AUDIO_ERR_BACKEND;
    }
    const uint64_t a_bytes = rec.layout.a_bytes();
    const uint64_t b_bytes = rec.layout.b_bytes();
    const uint64_t c_bytes = rec.layout.c_bytes();
    if (!impl_->verify_bo(rec.instr_bo, 1, KernelBoFlag::Cacheable,
                          uint64_t(rec.instr_words) * 4ull, err) ||
        !impl_->verify_bo(bo_a, 3, KernelBoFlag::HostOnly, a_bytes, err) ||
        !impl_->verify_bo(bo_b, 4, KernelBoFlag::HostOnly, b_bytes, err) ||
        !impl_->verify_bo(bo_c, 5, KernelBoFlag::HostOnly, c_bytes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    if (bo_a == bo_b || bo_a == bo_c || bo_b == bo_c || rec.instr_bo == bo_a ||
        rec.instr_bo == bo_b || rec.instr_bo == bo_c) {
        err = "biased GEMM A/B/C/instr BO handles must be distinct (no aliasing)";
        return HM_AUDIO_ERR_INVALID;
    }
    uint64_t dma = 0;
    if (!add_overflow(a_bytes, c_bytes, dma) || dma == 0 ||
        dma > impl_->limits.max_dma_bytes_per_call) {
        err = "biased GEMM per-call DMA exceeds configured budget";
        return HM_AUDIO_ERR_INVALID;
    }
    KernelInvocation invocation;
    invocation.scalars = {{0u, bias::opcode}, {2u, rec.instr_words}};
    invocation.buffers = {{1u, rec.instr_bo}, {3u, bo_a}, {4u, bo_b}, {5u, bo_c}};
    invocation.dma.transfers = {
        DmaTransfer{bo_a, DmaDirection::ToDevice, 0, a_bytes},
        DmaTransfer{bo_c, DmaDirection::FromDevice, 0, c_bytes},
    };
    OperationBudgetRequest budget;
    budget.kind = OperationKind::BiasGemm;
    budget.explicit_bytes = b_bytes;
    budget.host_dma_bytes = dma;
    const auto st = impl_->exec->execute_bias_gemm_kernel(invocation, budget, err);
    if (st != HM_AUDIO_OK) return st;
    impl_->dma_bytes_total += dma;
    impl_->last_dma_bytes = dma;
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::read_output(uint32_t shape_id, uint64_t bo_c,
                                               uint32_t m_valid, std::vector<uint16_t> &out,
                                               std::string &err) {
    out.clear();
    const auto st_open = impl_->check_open(err);
    if (st_open != HM_AUDIO_OK) return st_open;
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    const auto &rec = sit->second;
    const uint64_t c_bytes = rec.layout.c_bytes();
    if (!impl_->verify_bo(bo_c, 5, KernelBoFlag::HostOnly, c_bytes, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    if (m_valid == 0 || m_valid > rec.layout.m) {
        err = "biased GEMM output M_valid must be within 1..M_pad";
        return HM_AUDIO_ERR_INVALID;
    }
    if (c_bytes > std::numeric_limits<size_t>::max()) {
        err = "biased GEMM output BO too large for host readback";
        return HM_AUDIO_ERR_INVALID;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(c_bytes));
    const auto st = impl_->exec->read_bo_range(bo_c, 0, raw.data(), raw.size(), err);
    if (st != HM_AUDIO_OK) return st;
    std::vector<uint16_t> packed(static_cast<size_t>(c_bytes / 2u));
    for (size_t i = 0; i < packed.size(); ++i) packed[i] = load_le16(raw.data() + i * 2u);
    if (!unpack_bias_gemm_output(rec.layout, packed.data(), m_valid, out, err)) {
        return HM_AUDIO_ERR_INVALID;
    }
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::release_shape(uint32_t shape_id, std::string &err) {
    if (!impl_ || !impl_->initialized) {
        err = "biased GEMM runtime is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    const auto sit = impl_->shapes.find(shape_id);
    if (sit == impl_->shapes.end()) {
        err = "unknown biased GEMM shape id";
        return HM_AUDIO_ERR_INVALID;
    }
    if (sit->second.switches_ready && sit->second.instr_bo != 0) {
        const uint64_t h = sit->second.instr_bo;
        sit->second.switches_ready = false;
        sit->second.instr_bo = 0;
        sit->second.instr_words = 0;
        if (impl_->owned.find(h) != impl_->owned.end()) {
            const auto st = impl_->release_owned(h, err);
            if (st != HM_AUDIO_OK) return st;
        }
    }
    impl_->shapes.erase(sit);
    err.clear();
    return HM_AUDIO_OK;
}

hm_audio_status_t BiasGemmRuntime::release_buffer(uint64_t handle, std::string &err) {
    if (!impl_ || !impl_->initialized) {
        err = "biased GEMM runtime is not initialized";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    for (const auto &[id, rec] : impl_->shapes) {
        (void)id;
        if (rec.switches_ready && rec.instr_bo == handle) {
            err = "biased GEMM instruction BO is owned by an active shape; release shape first";
            return HM_AUDIO_ERR_INVALID;
        }
    }
    const bool was_weight = impl_->weights.erase(handle) != 0;
    const bool was_owned = impl_->owned.find(handle) != impl_->owned.end();
    if (!was_weight && !was_owned) {
        err = "biased GEMM BO handle is not tracked";
        return HM_AUDIO_ERR_INVALID;
    }
    if (was_owned) {
        const auto st = impl_->release_owned(handle, err);
        if (st != HM_AUDIO_OK) return st;
    }
    err.clear();
    return HM_AUDIO_OK;
}

} // namespace hm::audio::xdna2
