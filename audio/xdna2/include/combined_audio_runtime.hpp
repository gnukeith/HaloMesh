#pragma once

#include "execution_policy.hpp"
#include "rowops_abi.hpp"
#include "runtime.hpp"
#include "../kernels/gemm_bf16_arg_spec.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hm::audio::xdna2 {

inline constexpr const char *kCombinedAudioKernelName = "HM_AUDIO";
inline constexpr const char *kCombinedAudioInstance = "HMAUDIO";
inline constexpr uint32_t kCombinedAudioDpuKernelId = 0x904u;
inline constexpr uint64_t kCombinedAudioOpcode = 3ull;
inline constexpr uint32_t kCombinedAudioPhysicalCols = 2u;
inline constexpr uint32_t kCombinedAudioAliasSlotCount = 9u;
inline constexpr uint32_t kCombinedAudioAliasMask = (1u << kCombinedAudioAliasSlotCount) - 1u;
inline constexpr uint32_t kCombinedAudioRowOpsAliasSlot = 7u;
inline constexpr uint64_t kCombinedAudioMaxSwitchesBytes = 1ull << 20;

// Trusted deployment anchors for the transferred offline resident package.
// Package authentication must not rely on a caller-supplied column descriptor or checksum.
inline constexpr const char *kResidentFinalSumsSha256 =
    "fed9d6f6224d4482da205756212d2d9df08dc19b6a0b65434aeee6cbf79d9177";
inline constexpr const char *kResidentFinalManifestSha256 =
    "327fdd59b2f79fa84ccdbf37894fb335cfe7680f3ed6986139b7fbe4fd20c452";
inline constexpr const char *kResidentRowOpsKey = "rowops";

enum class CombinedProgramKind : uint8_t {
    GemmBiased = 0,
    GemmUnbiased = 1,
    RowOps = 2,
};

struct CombinedProgramSpec {
    CombinedProgramKind kind = CombinedProgramKind::GemmBiased;
    uint32_t alias_slot = 0; // 0..8; GEMM aliases !=7, RowOps alias ==7
    uint32_t m_padded = 0;
    uint32_t k_logical = 0;
    uint32_t n_logical = 0;
    uint32_t n_padded = 0;
    std::vector<uint8_t> switches; // immutable raw LE switches for this logical op
};

struct ResidentPartitionEvidence {
    bool verified = false;
    uint32_t partition_count = 0;
    uint32_t column_width = 0;
    std::vector<uint16_t> start_columns;
    uint32_t pdi_count = 0;
    uint32_t cdo_group_count = 0;
    uint32_t dpu_kernel_id = 0;
    bool pdi_digest_matches_manifest = false;
    bool embedded_metadata_matches = false;
    bool connectivity_matches = false;
};

struct ResidentPackageInfo {
    std::string package_dir;
    std::string manifest_sha256;
    std::string sums_sha256;
    std::string xclbin_path;
    std::string xclbin_sha256;
    std::string pdi_sha256;
    std::string rowops_switches_path;
    std::string silu_path;
    std::string sigmoid_path;
    std::string rope96_path;
    std::string rope128_path;
    uint32_t cols = 0;
    uint32_t units = 0;
    uint32_t kernel_id = 0;
    size_t shape_count = 0;
    ResidentPartitionEvidence partition;
};

KernelAbi combined_audio_kernel_abi();
bool validate_combined_audio_kernel_abi(const KernelAbi &abi, std::string &err);

// Trustworthy structural proof from the exact authenticated xclbin bytes:
// one AIE_PARTITION section declaring column_width==2, one embedded PDI whose
// digest matches the signed manifest, CDO kernel id 0x904, exact HM_AUDIO
// metadata and connectivity. This is artifact metadata, not XRT reservation
// or physical ownership proof; physical activation stays fail-closed.
bool verify_resident_xclbin_partition(const uint8_t *bytes, size_t size,
                                      const std::string &expected_pdi_sha256,
                                      ResidentPartitionEvidence &out, std::string &err);

bool combined_gemm_layout(uint32_t m_padded, uint32_t k_logical, uint32_t n_padded,
                          kernel::Layout &out, std::string &err);
bool combined_pack_weight_biased(const kernel::Layout &layout, const uint16_t *w_nk,
                                 const uint16_t *bias_n, uint32_t n_valid, uint32_t k_valid,
                                 std::vector<uint16_t> &out, std::string &err);
bool combined_pack_weight_unbiased(const kernel::Layout &layout, const uint16_t *w_nk,
                                   uint32_t n_valid, uint32_t k_valid,
                                   std::vector<uint16_t> &out, std::string &err);
bool combined_pack_activation(const kernel::Layout &layout, const uint16_t *src_mk,
                              uint32_t m_valid, uint32_t k_valid,
                              std::vector<uint16_t> &out, std::string &err);
bool combined_unpack_output(const kernel::Layout &layout, const uint16_t *c_packed,
                            uint32_t m_valid, uint32_t n_valid,
                            std::vector<uint16_t> &out, std::string &err);

// Single physical 2-column HM_AUDIO context binder. All slot aliases 0..8 refer to
// one unit/context; all dispatches are serialized through one in-process queue.
class CombinedAudioBinder {
public:
    CombinedAudioBinder();
    ~CombinedAudioBinder();
    CombinedAudioBinder(const CombinedAudioBinder &) = delete;
    CombinedAudioBinder &operator=(const CombinedAudioBinder &) = delete;

    // Must be set before open; injected API must outlive the binder.
    void set_host_api(XrtHostApi *api);
    bool set_execution_clock(const ExecutionClock &clock, std::string &err);
    bool set_pacing_policy(const PacingPolicy &policy, std::string &err);
    uint64_t pacing_bytes_accounted() const;

    // Authenticates SHA256SUMS and resident.json against pinned deployment anchors,
    // hashes every listed package file, verifies the resident ABI/manifest, loads one
    // HM_AUDIO unit/context, and registers all 101 manifest shapes plus the row-ops
    // program with their real per-program switches. Caller supplies only package_dir.
    hm_audio_status_t open_resident_package(const std::string &package_dir, std::string &err);
    void close();
    bool is_open() const;
    bool columns_proven_by_xrt() const;
    uint64_t unit_handle() const;
    uint32_t physical_cols() const;
    bool faulted() const;
    std::string fault_reason() const;
    const ResidentPackageInfo &resident_info() const;
    std::array<uint64_t, 9> alias_units() const;
    bool one_unit_aliases() const;
    uint64_t matrix_tiles_consumed() const;
    uint64_t rowops_packets_consumed() const;

    hm_audio_status_t program_id_for_key(const std::string &key, uint32_t &out_program_id,
                                         std::string &err) const;
    size_t program_count() const;

    hm_audio_status_t register_program(const CombinedProgramSpec &spec,
                                       uint32_t &out_program_id, std::string &err);
    hm_audio_status_t program_sizes(uint32_t program_id, uint64_t &bo0_bytes,
                                    uint64_t &bo1_bytes, uint64_t &bo2_bytes,
                                    std::string &err) const;

    hm_audio_status_t allocate_bo(uint32_t arg_index, uint64_t size, KernelBoFlag flag,
                                  uint64_t &out_handle, std::string &err);
    hm_audio_status_t write_bo(uint64_t handle, uint64_t offset, const void *data, size_t size,
                               std::string &err);
    hm_audio_status_t read_bo(uint64_t handle, uint64_t offset, void *data, size_t size,
                              std::string &err);
    hm_audio_status_t sync_bo(uint64_t handle, DmaDirection dir, uint64_t offset, uint64_t size,
                              std::string &err);
    hm_audio_status_t release_bo(uint64_t handle, std::string &err);

    hm_audio_status_t bind_gemm_weights(uint32_t program_id, uint64_t bo_b, std::string &err);
    hm_audio_status_t dispatch(uint32_t program_id, uint64_t bo0, uint64_t bo1, uint64_t bo2,
                               std::string &err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::audio::xdna2
