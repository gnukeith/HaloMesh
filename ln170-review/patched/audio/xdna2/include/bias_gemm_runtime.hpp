#pragma once

#include "execution_policy.hpp"
#include "runtime.hpp"
#include "../kernels/bias/bias_abi.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::audio::xdna2 {

inline constexpr std::array<uint32_t, 6> kBiasGemmMpadTable = {16u, 32u, 64u, 112u, 208u, 448u};
inline constexpr uint64_t kBiasGemmMaxSwitchesBytes = 1024ull * 1024ull;

enum class BiasGemmFrontendKind : uint8_t {
    FirstConv9x256 = 0,
    PointwiseStage1 = 1,
    PointwiseStage2 = 2,
};

enum class BiasGemmPriority : uint8_t {
    Ffn = 0,
    PointwiseOutput = 1,
    CtcSubsampler = 2,
};

struct BiasGemmShapeSpec {
    uint32_t m_padded = 0;
    uint32_t k_valid = 0;
    uint32_t n_padded = 0;
};

struct BiasGemmChunk {
    uint32_t offset_m = 0;
    uint32_t valid_m = 0;
    uint32_t m_padded = 0;
};

struct BiasGemmFrontendPlan {
    BiasGemmFrontendKind kind = BiasGemmFrontendKind::FirstConv9x256;
    uint32_t valid_mel = 0;
    uint64_t m_total = 0;
    std::vector<BiasGemmChunk> chunks;
};

struct BiasGemmPlanEntry {
    const char *name = "";
    BiasGemmPriority priority = BiasGemmPriority::Ffn;
    uint32_t k_valid = 0;
    uint32_t n_padded = 0;
    uint32_t count = 0;
    bool frontend = false;
    BiasGemmFrontendKind frontend_kind = BiasGemmFrontendKind::FirstConv9x256;
};

struct BiasGemmLimits {
    // 0 disables the runtime-specific cap; executor max_total_bo_bytes still applies.
    uint64_t max_host_bo_bytes = 0;
    uint64_t max_resident_b_bytes = 0;
    uint64_t max_dma_bytes_per_call = 64ull << 20;
};

struct BiasGemmMemoryReport {
    uint64_t resident_b_bytes = 0;
    uint64_t instr_bo_bytes = 0;
    uint64_t activation_bo_bytes = 0;
    uint64_t output_bo_bytes = 0;
    uint64_t weight_bo_bytes = 0;
    uint64_t host_bo_bytes = 0;
    uint64_t load_dma_bytes_total = 0;
    uint64_t dma_bytes_total = 0;
    uint64_t last_dma_bytes = 0;
    size_t bound_weight_count = 0;
    size_t live_shape_count = 0;
};

// Exact slot-8 HM_BIAS kernel argument ABI (same six args/groups/flags as GEMM).
KernelAbi bias_gemm_kernel_abi();
bool validate_bias_gemm_kernel_abi(const KernelAbi &abi, std::string &err);
bool validate_bias_gemm_bank_groups(const HostUnitInfo &info, std::string &err);

// Derivation helpers (no ABI guesses).
bool bias_gemm_mpad_for_chunk(uint32_t m, uint32_t &m_pad, std::string &err);
bool bias_gemm_mpad_for_valid_mel(uint32_t valid_mel, uint32_t &m_valid, uint32_t &m_pad,
                                  std::string &err);
bool bias_gemm_frontend_plan(BiasGemmFrontendKind kind, uint32_t valid_mel,
                             BiasGemmFrontendPlan &out, std::string &err);
bool bias_gemm_valid_shape(uint32_t cols, const BiasGemmShapeSpec &spec, bias::Layout &out,
                           std::string &err);
bool bias_gemm_shape_key(const BiasGemmShapeSpec &spec, std::string &out);
std::vector<BiasGemmShapeSpec> bias_gemm_manifest_shapes(uint32_t cols);
const std::array<BiasGemmPlanEntry, 9> &bias_gemm_plan_table();

// Host packing helpers. Inputs are original immutable BF16 rows [N,K] and bias [N];
// output is the padded B weight+bias panel. No conversion or weight mutation occurs.
bool pack_bias_gemm_weights(const bias::Layout &layout, const uint16_t *w_nk,
                            const uint16_t *bias_n, std::vector<uint16_t> &out, std::string &err);
bool pack_bias_gemm_activation(const bias::Layout &layout, const uint16_t *src_mk,
                               uint32_t m_valid, std::vector<uint16_t> &out, std::string &err);
bool unpack_bias_gemm_output(const bias::Layout &layout, const uint16_t *c_packed,
                             uint32_t m_valid, std::vector<uint16_t> &out, std::string &err);

class BiasGemmRuntime {
public:
    BiasGemmRuntime(XrtAotExecutor &executor, const BiasGemmLimits &limits = {});
    ~BiasGemmRuntime();

    BiasGemmRuntime(const BiasGemmRuntime &) = delete;
    BiasGemmRuntime &operator=(const BiasGemmRuntime &) = delete;
    BiasGemmRuntime(BiasGemmRuntime &&) = delete;
    BiasGemmRuntime &operator=(BiasGemmRuntime &&) = delete;

    hm_audio_status_t initialize(uint32_t expected_cols, std::string &err);
    void close();
    bool is_open() const;
    bool faulted() const;
    uint32_t cols() const;
    BiasGemmMemoryReport memory_report() const;

    hm_audio_status_t register_shape(const BiasGemmShapeSpec &spec, uint32_t &out_shape_id,
                                     std::string &err);
    hm_audio_status_t prepare_switches(uint32_t shape_id, const uint8_t *bytes, size_t size,
                                       std::string &err);
    hm_audio_status_t prepare_switches_from_file(uint32_t shape_id, const std::string &path,
                                                 std::string &err);

    hm_audio_status_t allocate_activation(uint32_t shape_id, uint64_t &bo_a, std::string &err);
    hm_audio_status_t allocate_output(uint32_t shape_id, uint64_t &bo_c, std::string &err);
    hm_audio_status_t allocate_weights(uint32_t shape_id, uint64_t &bo_b, std::string &err);
    hm_audio_status_t bind_weights(uint32_t shape_id, uint64_t bo_b, std::string &err);

    hm_audio_status_t pack_activation(uint32_t shape_id, uint64_t bo_a, const uint16_t *src_mk,
                                      uint32_t m_valid, std::string &err);
    hm_audio_status_t execute(uint32_t shape_id, uint64_t bo_b, uint64_t bo_a, uint64_t bo_c,
                              std::string &err);
    hm_audio_status_t read_output(uint32_t shape_id, uint64_t bo_c, uint32_t m_valid,
                                  std::vector<uint16_t> &out, std::string &err);

    hm_audio_status_t release_shape(uint32_t shape_id, std::string &err);
    hm_audio_status_t release_buffer(uint64_t handle, std::string &err);

private:
    struct Impl;
    Impl *impl_ = nullptr;
};

} // namespace hm::audio::xdna2
