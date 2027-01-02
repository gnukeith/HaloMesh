#pragma once

#include "bucket_plan.hpp"
#include "execution_policy.hpp"
#include "halomesh_audio_xdna2_abi.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

namespace hm::audio::xdna2 {

inline constexpr uint32_t kMinFirmwareMajor = 1u;
inline constexpr uint32_t kMinFirmwareMinor = 1u;
inline constexpr uint64_t kMaxSingleBoBytes = 1024ull * 1024ull * 1024ull;      // 1 GiB
inline constexpr uint64_t kMaxTotalExternalBoBytes = 2684354560ull;             // 2.5 GiB

// Syscall seam for /dev/accel/accel0 kernel interactions (real Linux syscalls by default;
// injectable in unit tests so CVE bounds checks, firmware gates, and DPM policy run offline).
struct KernelSyscallOps {
    int (*open_fn)(const char *path, int flags, void *user) = nullptr;
    int (*close_fn)(int fd, void *user) = nullptr;
    int (*fstat_fn)(int fd, struct stat *st, void *user) = nullptr;
    int (*ioctl_fn)(int fd, unsigned long req, void *arg, void *user) = nullptr;
    void *(*mmap_fn)(void *addr, size_t len, int prot, int flags, int fd, off_t off,
                     void *user) = nullptr;
    int (*munmap_fn)(void *addr, size_t len, void *user) = nullptr;
    void *user = nullptr;
};

KernelSyscallOps default_linux_syscall_ops();

struct DeviceInfo {
    uint32_t fw_major = 0;
    uint32_t fw_minor = 0;
    uint32_t fw_patch = 0;
    uint32_t fw_build = 0;
    uint16_t aie_cols = 0;
    uint16_t aie_rows = 0;
    uint32_t aie_ver_major = 0;
    uint32_t aie_ver_minor = 0;
};

struct BoRecord {
    uint64_t handle = 0;      // plugin handle returned to host (non-zero)
    uint32_t drm_handle = 0;  // kernel GEM/AMDXDNA BO handle
    uint32_t kind = 0;
    uint32_t flags = 0;
    uint64_t requested_size = 0;
    uint64_t mapped_size = 0;
    uint64_t xdna_addr = 0;
    void *map_ptr = nullptr;
};

// Strict overflow-safe CVE-2026-89978 / CVE-2026-139671 range check executed BEFORE any
// DRM_IOCTL_AMDXDNA_SYNC_BO syscall.
bool validate_bo_sync_args(uint64_t bo_size, uint32_t sync_dir, uint64_t offset, uint64_t size,
                           std::string &err);

// Linux amdxdna kernel UAPI runtime managing device health, power mode, SHMEM BOs, and SYNC_BO.
class AmdxdnaDevice {
public:
    AmdxdnaDevice() = default;
    ~AmdxdnaDevice();

    AmdxdnaDevice(const AmdxdnaDevice &) = delete;
    AmdxdnaDevice &operator=(const AmdxdnaDevice &) = delete;

    // Opens /dev/accel/accel0, verifies S_ISCHR, queries firmware >= 1.1.0.0 and AIE2p metadata.
    // Fails closed on any missing device, old firmware, or metadata error (zero CPU/GPU fallback).
    hm_audio_status_t open(const char *device_path, const KernelSyscallOps &ops, std::string &err);
    void close();

    bool is_open() const { return fd_ >= 0; }
    const DeviceInfo &info() const { return info_; }

    hm_audio_status_t probe_health(uint32_t &fw_major, uint32_t &fw_minor,
                                   uint32_t &fatal_error_type, std::string &err) const;

    hm_audio_status_t set_power_mode(uint32_t power_mode, uint32_t active_cols,
                                     const DramPacer &pacer, std::string &err);

    hm_audio_status_t bo_create(uint64_t size, uint32_t kind, uint32_t flags,
                                uint64_t &out_handle, void **out_map_ptr, std::string &err);
    hm_audio_status_t bo_sync(uint64_t handle, uint32_t sync_dir, uint64_t offset, uint64_t size,
                              std::string &err);
    hm_audio_status_t bo_destroy(uint64_t handle, std::string &err);

    const BoRecord *find_bo(uint64_t handle) const;
    uint32_t active_cols() const { return active_cols_; }
    uint32_t power_mode() const { return power_mode_; }

private:
    KernelSyscallOps ops_{};
    int fd_ = -1;
    DeviceInfo info_{};
    uint32_t active_cols_ = 2;
    uint32_t power_mode_ = 1; // POWER_MODE_LOW default until host sets otherwise
    uint64_t next_bo_handle_ = 1;
    uint64_t total_bo_bytes_ = 0;
    std::unordered_map<uint64_t, BoRecord> bos_;
};

// AOT kernel slots: 6 encoder buckets + decoder verify + dedicated non-GEMM row-ops unit.
enum class XrtKernelSlot : uint32_t {
    Encoder1s = 0,
    Encoder2s = 1,
    Encoder4s = 2,
    Encoder8s = 3,
    Encoder16s = 4,
    Encoder35s = 5,
    DecoderVerify = 6,
    RowOps = 7,
    BiasGemm = 8,
    Count = 9,
};

inline constexpr uint32_t kCanonicalKernelSlotCount = 7u;
inline constexpr uint32_t kXrtKernelSlotCount = static_cast<uint32_t>(XrtKernelSlot::Count);

inline bool xrt_slot_is_decoder(XrtKernelSlot slot) { return slot == XrtKernelSlot::DecoderVerify; }
inline bool xrt_slot_is_rowops(XrtKernelSlot slot) { return slot == XrtKernelSlot::RowOps; }
inline bool xrt_slot_is_bias_gemm(XrtKernelSlot slot) { return slot == XrtKernelSlot::BiasGemm; }

inline bool xrt_slot_for_bucket(uint32_t bucket_index, XrtKernelSlot &out) {
    if (bucket_index >= kNumBuckets) return false;
    out = static_cast<XrtKernelSlot>(bucket_index);
    return true;
}

struct XrtExecutionConfig {
    OperationLimits limits{};
    uint64_t max_single_bo_bytes = kMaxSingleBoBytes;
    uint64_t max_total_bo_bytes = kMaxTotalExternalBoBytes;
    ExecutionClock clock = default_execution_clock();
};

enum class ContextPhase : uint8_t {
    Encode = 0,
    Decode = 1,
};

struct ContextActivationRequest {
    ContextPhase phase = ContextPhase::Decode;
    bool stock_dpm0_active = false;
    // Hard fail unless every active slot's column count is proven by xclbin metadata.
    // stock_dpm0_active implies this requirement for production 1/2-col DPM0.
    bool require_proven = false;
    uint32_t physical_col_cap = 0;
    std::vector<XrtKernelSlot> active_slots;
};

struct ContextActivationReport {
    uint32_t declared_total_cols = 0;
    uint32_t proven_total_cols = 0;
    bool all_proven = false;
    std::string warning;
};

// Immutable BO identity for strict cross-context and range-checked dispatch routing.
struct BoIdentity {
    uint64_t handle = 0;
    uint64_t size = 0;
    uint64_t unit = 0;
    uint32_t slot = 0;
    uint32_t arg_index = 0;
    KernelBoFlag flag = KernelBoFlag::Normal;
};

// Host XRT 2.25.0 + AOT XCLBIN execution bridge.
// Compiles real xrt::device / xrt::hw_context / xrt::kernel / xrt::bo / xrt::run bindings when
// built with -DHALOMESH_XDNA2_HAS_XRT=1 (XRT 2.25.0 libxrt-dev). Otherwise strictly fails closed
// with an explicit missing-toolchain diagnostic (zero CPU/GPU fallback).
//
// All real device entry points are fail-closed until the Cohere AOT kernel argument ABI is
// installed with install_kernel_abi() and resident weights are committed with
// commit_resident_weights(); no synthetic binding is fabricated.
class XrtAotExecutor {
public:
    XrtAotExecutor();
    ~XrtAotExecutor();

    XrtAotExecutor(const XrtAotExecutor &) = delete;
    XrtAotExecutor &operator=(const XrtAotExecutor &) = delete;

    static bool compiled_with_xrt();
    static std::string missing_toolchain_diagnostic();

    // Optional host seam override (tests/injected core). Calls shutdown(); nullptr restores
    // the built-in XRT 2.25.0 implementation for the next initialize(). The injected API must
    // outlive the executor.
    void set_host_api(XrtHostApi *api);

    hm_audio_status_t configure(const XrtExecutionConfig &cfg, std::string &err);
    const XrtExecutionConfig &config() const;
    void set_pacing_policy(const PacingPolicy &policy);
    const PacingPolicy &pacing_policy() const;
    hm_audio_status_t set_clock(const ExecutionClock &clock, std::string &err);

    hm_audio_status_t initialize(const std::string &aot_dir, const AotManifest &manifest,
                                 std::string &err);
    // Loads the independent 1-column HM_ROWOPS xclbin into reserved slot 7. Never overwrites
    // canonical slots 0..6; requires a valid content digest and non-empty switches path.
    hm_audio_status_t load_rowops_unit(const std::string &xclbin_path,
                                       const std::string &xclbin_sha256,
                                       const std::string &switches_path, std::string &err);
    // Loads the opt-in HM_BIAS unit into reserved slot 8 for one chosen column count
    // (1 or 2; no simultaneous load). Validates exact kernel name, metadata, partition
    // columns, and kernel.group_id bank groups when present.
    hm_audio_status_t load_bias_gemm_unit(uint32_t cols, const std::string &xclbin_path,
                                          const std::string &xclbin_sha256,
                                          const std::string &switches_path, std::string &err);
    hm_audio_status_t bias_gemm_unit_cols(uint32_t &out_cols, std::string &err) const;
    // Pure host-side context activation cap check (no device mutation). Sums declared
    // physical columns for active slots, including row-ops slot 7 and biased GEMM slot 8,
    // and rejects sums over physical_col_cap. If xclbin metadata cannot prove columns,
    // succeeds with all_proven=false and a warning using declared AOT columns. Stock
    // DPM0 activation is permitted only in Decode and only within configured active_cols.
    // Production 1/2-col DPM0 (stock_dpm0_active or require_proven) hard-fails when any
    // active slot's physical columns are not proven by xclbin partition metadata.
    hm_audio_status_t validate_context_activation(const ContextActivationRequest &request,
                                                  ContextActivationReport &out,
                                                  std::string &err) const;
    void shutdown();
    bool is_ready() const { return ready_; }

    // Install the exact kernel argument ABI forwarded for the AOT xclbin/switches artifact.
    // Validated against the loaded unit's metadata when available.
    hm_audio_status_t install_kernel_abi(XrtKernelSlot slot, const KernelAbi &abi,
                                         std::string &err);
    bool has_kernel_abi(XrtKernelSlot slot) const;
    bool kernel_abi(XrtKernelSlot slot, KernelAbi &out) const;
    bool slot_unit_info(XrtKernelSlot slot, HostUnitInfo &out) const;

    // Installs the exact MLIR_AIE Pure BF16 GEMM ABI (opcode 3, cacheable instr BO,
    // host_only A/B/C, little-endian uint32_t switches) after unit metadata validation.
    hm_audio_status_t install_gemm_bf16_abi(XrtKernelSlot slot, std::string &err);

    // Allocates a BO with the exact ABI flag and kernel.group_id(arg_index):
    // arg1 cacheable, arg3/4/5 host_only. Other arg indices are rejected.
    hm_audio_status_t allocate_gemm_bo(XrtKernelSlot slot, uint32_t arg_index, uint64_t size,
                                       KernelBoFlag flag, uint64_t &out_handle, std::string &err);

    // Registers a concrete M/K/N/cols shape for a loaded slot. The B layout is independent of
    // M_pad, so one bound weight BO can be reused by all shapes with the same B signature.
    hm_audio_status_t register_gemm_bf16_shape(const GemmBf16ShapeSpec &spec, XrtKernelSlot slot,
                                               uint32_t &out_shape_id, std::string &err);

    // Binds one or more dedicated host_only arg4 weight BOs to a shape's B signature and syncs
    // each BO TO_DEVICE once. Repeated calls bind additional layer weights of the same shape.
    hm_audio_status_t bind_gemm_bf16_weights(uint32_t shape_id, uint64_t bo_b_handle,
                                             std::string &err);
    bool is_gemm_bf16_weight_bound(uint64_t bo_b_handle) const;

    // Packs raw little-endian uint32_t[] switches into a cacheable arg1 BO and syncs it
    // TO_DEVICE once. Re-preparing the same shape replaces its previous instruction BO.
    hm_audio_status_t prepare_gemm_bf16_switches(uint32_t shape_id, const uint8_t *bytes,
                                                 size_t size, std::string &err);
    hm_audio_status_t prepare_gemm_bf16_switches_from_file(uint32_t shape_id,
                                                           const std::string &path,
                                                           std::string &err);

    // Packs BF16 activation bits into the exact AIE2p A layout and writes them to arg3 BO.
    // Out-of-range m>=M_valid and k>=K_valid lanes are zero-filled with 0x0000.
    hm_audio_status_t pack_gemm_bf16_activation_into_bo(uint32_t shape_id, uint64_t bo_a,
                                                        const uint16_t *src_mk, uint32_t m_valid,
                                                        uint32_t k_valid, std::string &err);

    // Executes one registered shape: validates the exact ABI/layout/BO sizes, uses the selected
    // bound weight BO and prepared switches, syncs only A TO_DEVICE and C FROM_DEVICE, and
    // applies the DPM0 per-operation budget with timeout/abort/drain/fault handling.
    hm_audio_status_t execute_gemm_bf16(uint32_t shape_id, uint64_t bo_b_handle, uint64_t bo_a,
                                        uint64_t bo_c, const OperationBudgetRequest &request,
                                        std::string &err);

    // Reads the completion-synced arg5 C BO and unpacks only [0..m_valid) x [0..n_valid) as
    // row-major raw BF16 uint16 bits. No conversion or rounding is performed.
    hm_audio_status_t read_gemm_bf16_output_from_bo(uint32_t shape_id, uint64_t bo_c,
                                                    uint32_t m_valid, uint32_t n_valid,
                                                    std::vector<uint16_t> &out, std::string &err);

    // Releases switches/ownership metadata for a shape. Bound caller-owned weight BOs and
    // other shapes sharing them are not destroyed.
    hm_audio_status_t release_gemm_bf16_shape(uint32_t shape_id, std::string &err);

    // Bounded XRT BO management. Every range is validated before crossing the host seam.
    hm_audio_status_t allocate_bo(uint32_t unit_slot, uint32_t arg_index, uint64_t size,
                                  bool cacheable, uint64_t &out_handle, std::string &err);
    hm_audio_status_t write_bo_range(uint64_t handle, uint64_t offset, const void *data,
                                     size_t size, std::string &err);
    hm_audio_status_t read_bo_range(uint64_t handle, uint64_t offset, void *data, size_t size,
                                    std::string &err);
    hm_audio_status_t sync_bo_range(uint64_t handle, DmaDirection dir, uint64_t offset,
                                    uint64_t size, std::string &err);
    hm_audio_status_t release_bo(uint64_t handle, std::string &err);
    bool find_bo_size(uint64_t handle, uint64_t &out_size) const;
    bool query_bo_identity(uint64_t handle, BoIdentity &out) const;
    hm_audio_status_t slot_unit(XrtKernelSlot slot, uint64_t &out_unit, std::string &err) const;

    // Validates resident weight BO sizes, builds the bounded TO_DEVICE DMA plan, and executes it.
    // Marks resident weights ready only after every sync succeeds.
    hm_audio_status_t commit_resident_weights(
        const std::array<uint64_t, kWeightBoCount> &bo_handles, std::string &err);
    bool weights_resident() const;

    // Full paced kernel invocation for an installed ABI: validates arguments, plans the DPM0
    // per-operation budget, syncs TO_DEVICE ranges, launches, waits with timeout, aborts+drains
    // on failure, and syncs FROM_DEVICE ranges. Requires committed resident weights.
    hm_audio_status_t execute_kernel(XrtKernelSlot slot, const KernelInvocation &invocation,
                                     const OperationBudgetRequest &request, std::string &err);

    // Non-GEMM row-ops dispatch on an installed ABI. Does not require canonical weight
    // residency; all BOs and ranges must already be validated by rowops_runtime. Applies the
    // same DPM0 operation budget, timeout/abort/drain, and fault latch as execute_kernel.
    hm_audio_status_t execute_rowops_kernel(XrtKernelSlot slot,
                                            const KernelInvocation &invocation,
                                            const OperationBudgetRequest &request,
                                            std::string &err);

    // Independent slot-8 opt-in biased GEMM dispatch on an installed ABI. No canonical
    // weight residency gate; caller/runtime validates exact A/B/C sizes and banks.
    hm_audio_status_t execute_bias_gemm_kernel(const KernelInvocation &invocation,
                                               const OperationBudgetRequest &request,
                                               std::string &err);

    // Established Cohere layer/BO plan and immutable AOT manifest contract.
    const CohereWeightPlan &weight_plan() const;

    bool faulted() const;
    std::string fault_reason() const;
    uint64_t pacing_bytes_accounted() const;

    // Legacy v1/v2 signatures. These validate arguments fail-closed and return an explicit
    // pending-ABI / XRT-BO-import error because mel_bo_xdna_addr is not an xrt::bo handle.
    hm_audio_status_t run_encoder_bucket(const BucketSelection &bucket, uint64_t mel_bo_xdna_addr,
                                         uint64_t mel_offset, bool run_ctc_head, std::string &err);
    hm_audio_status_t run_decoder_verify(uint32_t batch_size, uint32_t verify_k, std::string &err);

private:
    struct Impl;
    Impl *impl_ = nullptr;
    bool ready_ = false;
};

// Built-in XRT 2.25.0 host seam factory (nullptr when built without XRT).
std::unique_ptr<XrtHostApi> make_default_host_api();

} // namespace hm::audio::xdna2
