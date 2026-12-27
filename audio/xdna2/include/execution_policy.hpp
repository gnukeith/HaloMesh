#pragma once

#include "bucket_plan.hpp"
#include "halomesh_audio.h"
#include "weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hm::audio::xdna2 {

// ============================================================================
// Established Cohere Transcribe 2.0 Nano BF16 layer/weight invariants (Track B1/B2)
// ============================================================================
inline constexpr uint32_t kEncoderLayerCount = 24u;
inline constexpr uint32_t kDecoderLayerCount = 4u;
inline constexpr uint64_t kCohereBoAlignment = 65536ull; // matches plan_weight_bos 64 KiB
inline constexpr uint64_t kActivationKvRingBytes = 256ull * 1024ull * 1024ull;
inline constexpr uint64_t kDpm0PowerMode = 1ull; // amdxdna_power_mode_type::POWER_MODE_LOW

// Encoder module byte breakdown per layer (BF16, 2 bytes per element).
inline constexpr uint64_t kEncConvModuleBytes = 3565056ull;
inline constexpr uint64_t kEncAttentionModuleBytes = 4720512ull;
inline constexpr uint64_t kEncFeedForwardBytes = 10627584ull;
inline constexpr uint64_t kEncNormBytes = 6144ull;
inline constexpr uint64_t kEncLayerBytes = kEncConvModuleBytes + kEncAttentionModuleBytes +
                                          2ull * kEncFeedForwardBytes + kEncNormBytes;
inline constexpr uint64_t kEncPreEncodeBytes = 6571520ull;
inline constexpr uint64_t kEncFinalNormBytes = 1536ull;

static_assert(kEncLayerBytes == 29546880ull, "encoder per-layer BF16 bytes drifted");
static_assert(kEncoderLayerCount * kEncLayerBytes + kEncPreEncodeBytes + kEncFinalNormBytes ==
                  kEncoderAllBf16Bytes,
              "encoder 24-layer plan must equal kEncoderAllBf16Bytes");

// Decoder module byte breakdown per layer (BF16).
inline constexpr uint64_t kDecSelfLinearBytes = 6291456ull;
inline constexpr uint64_t kDecCrossQoBytes = 4194304ull;
inline constexpr uint64_t kDecCrossKvBytesPerLayer = 4194304ull;
inline constexpr uint64_t kDecFfnBytes = 18874368ull;
inline constexpr uint64_t kDecNormBytesPerLayer = 7168ull;
inline constexpr uint64_t kDecLayerStepBytes = kDecSelfLinearBytes + kDecCrossQoBytes +
                                               kDecFfnBytes + kDecNormBytesPerLayer;
inline constexpr uint64_t kDecLmHeadBytes = 33554432ull;
inline constexpr uint64_t kDecFinalNormBytes = 2048ull;
inline constexpr uint64_t kDecOnceBridgeBytesConst = 1572864ull;
inline constexpr uint64_t kDecOnceBytesConst =
    kDecOnceBridgeBytesConst + kDecoderLayerCount * kDecCrossKvBytesPerLayer;

static_assert(kDecLayerStepBytes == 29367296ull, "decoder per-layer BF16 bytes drifted");
static_assert(kDecoderLayerCount * kDecLayerStepBytes + kDecLmHeadBytes +
                      kDecFinalNormBytes == kDecStepActiveBytes,
              "decoder 4-layer step plan must equal kDecStepActiveBytes");
static_assert(kDecOnceBytesConst == kDecOnceChunkBytes,
              "decoder once-per-chunk plan must equal kDecOnceChunkBytes");

inline constexpr uint64_t kMaxMelSlotBytes =
    uint64_t(kMaxMelFrames) * uint64_t(kMelBins) * 2ull; // 896,256 B BF16
inline constexpr uint64_t kMaxCrossKvBytes =
    uint64_t(438u) * kCrossKvBytesPerEncFrame; // 35 s bucket: 7,176,192 B

enum class WeightBoId : uint32_t {
    Encoder = 0,
    DecOnce = 1,
    DecStep = 2,
    AuxCtc = 3,
    ActivationKvRing = 4,
    Count = 5,
};
inline constexpr size_t kWeightBoCount = static_cast<size_t>(WeightBoId::Count);

enum class PlannedTensorRole : uint8_t {
    PreEncode,
    EncoderConv,
    EncoderAttention,
    EncoderFeedForward,
    EncoderNorm,
    DecoderSelfAttention,
    DecoderCrossAttention,
    DecoderFeedForward,
    DecoderNorm,
    DecoderCrossKvOnce,
    DecoderBridgeOnce,
    LmHead,
    AuxCtcHead,
};

struct PlannedTensor {
    std::string name;
    std::array<uint32_t, 4> shape{};
    uint8_t rank = 0;
    uint64_t bytes = 0;
    WeightBoId bo = WeightBoId::Encoder;
    // Logical canonical offset inside the BO for residency accounting/DMA bounds.
    // Kernel-specific AIE tile packing is part of the AOT kernel ABI and is not
    // established until that ABI is forwarded.
    uint64_t bo_offset = 0;
    PlannedTensorRole role = PlannedTensorRole::PreEncode;
};

struct PlannedWeightModule {
    std::string name;
    std::vector<PlannedTensor> tensors;
    uint64_t bytes = 0;
};

struct CohereEncoderLayerPlan {
    uint32_t index = 0;
    PlannedWeightModule conv;
    PlannedWeightModule attention;
    PlannedWeightModule feed_forward1;
    PlannedWeightModule feed_forward2;
    PlannedWeightModule norms;
    uint64_t bytes = 0;
};

struct CohereDecoderLayerPlan {
    uint32_t index = 0;
    PlannedWeightModule self_attention;
    PlannedWeightModule cross_attention;
    PlannedWeightModule cross_kv_once;
    PlannedWeightModule ffn;
    PlannedWeightModule norms;
    uint64_t step_bytes = 0;
    uint64_t once_bytes = 0;
};

struct CoherePlanBo {
    WeightBoId id = WeightBoId::Encoder;
    uint64_t used_bytes = 0;
    uint64_t bo_bytes = 0;
};

struct CohereArenaPlan {
    uint64_t ring_bytes = kActivationKvRingBytes;
    uint64_t max_mel_bytes = kMaxMelSlotBytes;
    uint32_t mel_ping_pong_slots = 2u;
    uint64_t max_cross_kv_bytes = kMaxCrossKvBytes;
    uint64_t self_kv_bytes_per_token = kSelfKvBytesPerToken;
};

struct CohereWeightPlan {
    bool includes_ctc_head = true;
    std::vector<PlannedTensor> pre_encode;
    std::vector<CohereEncoderLayerPlan> encoder_layers;
    std::vector<PlannedTensor> encoder_final_norm;
    std::vector<PlannedTensor> decoder_bridge_once;
    std::vector<CohereDecoderLayerPlan> decoder_layers;
    std::vector<PlannedTensor> decoder_lm_head;
    std::vector<PlannedTensor> decoder_final_norm;
    std::vector<PlannedTensor> aux_ctc_head;
    std::array<CoherePlanBo, kWeightBoCount> bos{};
    CohereArenaPlan arena{};
    uint64_t planned_tensor_count = 0;
    uint64_t resident_weight_bytes = 0;
    uint64_t total_pinned_bytes = 0;
};

// Builds the invariant layer/module/BO plan from the reconciled Cohere checkpoint totals.
bool build_cohere_weight_plan(bool include_ctc_head, CohereWeightPlan &out, std::string &err);

// Re-validates counts, exact totals, non-overlapping offsets, and BO bounds.
bool validate_cohere_weight_plan(const CohereWeightPlan &plan, std::string &err);

// ============================================================================
// Bounded BO ranges & DMA plans
// ============================================================================
enum class DmaDirection : uint8_t {
    ToDevice = 0,
    FromDevice = 1,
};

struct BoSize {
    uint64_t handle = 0;
    uint64_t size = 0;
};

// Overflow-safe range check: size > 0 && offset <= bo_size && size <= bo_size - offset.
bool validate_bo_range(uint64_t bo_size, uint64_t offset, uint64_t size, std::string &err);

bool find_bo_size(const std::vector<BoSize> &bos, uint64_t handle, uint64_t &out_size);

struct DmaTransfer {
    uint64_t bo_handle = 0;
    DmaDirection direction = DmaDirection::ToDevice;
    uint64_t offset = 0;
    uint64_t size = 0;
};

struct DmaPlan {
    std::vector<DmaTransfer> transfers;
};

bool validate_dma_plan(const DmaPlan &plan, const std::vector<BoSize> &bos, std::string &err);

struct ResidentWeightUploadPlan {
    DmaPlan dma;
    std::array<uint64_t, kWeightBoCount> bo_handles{};
    uint64_t total_bytes = 0;
};

bool build_resident_weight_upload_plan(const CohereWeightPlan &plan,
                                       const std::array<uint64_t, kWeightBoCount> &bo_handles,
                                       ResidentWeightUploadPlan &out, std::string &err);

// ============================================================================
// Kernel argument ABI and invocation validation
// ============================================================================
enum class KernelArgKind : uint8_t {
    Buffer = 0,
    ScalarU8 = 1,
    ScalarU16 = 2,
    ScalarU32 = 3,
    ScalarU64 = 4,
};

enum class KernelBoFlag : uint8_t {
    Normal = 0,
    Cacheable = 1,
    HostOnly = 2,
};

inline constexpr uint32_t kKernelAbiMaxArgs = 64u;

struct KernelArgSpec {
    uint32_t index = 0;
    KernelArgKind kind = KernelArgKind::Buffer;
    std::string name;
    uint64_t min_buffer_bytes = 0;
    uint32_t byte_offset = 0;
    KernelBoFlag bo_flag = KernelBoFlag::Normal;
    int32_t memory_group = -1;
};

struct KernelAbi {
    std::string kernel_name;
    std::vector<KernelArgSpec> args;
};

bool validate_kernel_abi(const KernelAbi &abi, std::string &err);

struct KernelBufferBinding {
    uint32_t index = 0;
    uint64_t bo_handle = 0;
};

struct KernelScalarBinding {
    uint32_t index = 0;
    uint64_t value = 0;
};

struct KernelInvocation {
    std::vector<KernelBufferBinding> buffers;
    std::vector<KernelScalarBinding> scalars;
    DmaPlan dma;
};

bool validate_kernel_invocation(const KernelAbi &abi, const KernelInvocation &invocation,
                                const std::vector<BoSize> &bos, std::string &err);

// ============================================================================
// Cohere AIE2p Pure BF16 GEMM xclbin binding (Layout Version 1)
// ============================================================================
inline constexpr const char *kMlirAieKernelName = "MLIR_AIE";
inline constexpr const char *kMlirAieKernelInstance = "MLIRAIE";
inline constexpr const char *kMlirAieKernelType = "dpu";
inline constexpr uint32_t kMlirAieDpuKernelId = 0x901u;
inline constexpr uint64_t kCohereGemmOpcode = 3ull;
inline constexpr uint32_t kCohereGemmArgCount = 6u;
inline constexpr uint32_t kCohereGemmArgOpcode = 0u;
inline constexpr uint32_t kCohereGemmArgInstr = 1u;
inline constexpr uint32_t kCohereGemmArgNinstr = 2u;
inline constexpr uint32_t kCohereGemmArgA = 3u;
inline constexpr uint32_t kCohereGemmArgB = 4u;
inline constexpr uint32_t kCohereGemmArgC = 5u;
inline constexpr uint32_t kCohereGemmTileM = 4u;
inline constexpr uint32_t kCohereGemmTileN = 64u;
inline constexpr uint32_t kCohereGemmKChunk = 64u;
inline constexpr uint32_t kCohereGemmLayoutVersion = 1u;
inline constexpr const char *kCohereGemmRounding = "rnd_conv_even";
inline constexpr uint64_t kMaxGemmSwitchesBytes = 1024ull * 1024ull;

// Exact xclbin EMBEDDED_METADATA argument contract (offsets from the transaction header).
KernelAbi cohere_gemm_kernel_abi();
bool validate_cohere_gemm_kernel_abi(const KernelAbi &abi, std::string &err);
inline bool is_cohere_gemm_kernel_abi(const KernelAbi &abi, std::string &err) {
    return validate_cohere_gemm_kernel_abi(abi, err);
}

enum class GemmBf16LayoutKind : uint8_t {
    Encoder = 0,
    DecOne = 1,
};

struct GemmBf16Layout {
    GemmBf16LayoutKind kind = GemmBf16LayoutKind::Encoder;
    uint32_t cols = 0;
    uint32_t m_padded = 0;
    uint32_t k_padded = 0;
    uint32_t n_padded = 0;
    uint32_t m_groups = 0;
    uint32_t n_groups = 0;
    uint32_t m_step = 0;
    uint32_t n_step = 0;
    uint32_t m_iters = 0;
    uint32_t k_tiles = 0;
    uint32_t n_tiles_per_col = 0;
    uint64_t a_elements = 0;
    uint64_t b_elements = 0;
    uint64_t c_elements = 0;
};

struct GemmBf16ShapeSpec {
    GemmBf16LayoutKind kind = GemmBf16LayoutKind::Encoder;
    uint32_t cols = 0;
    uint32_t m_padded = 0;
    uint32_t k_padded = 0;
    uint32_t n_padded = 0;
};

bool make_gemm_bf16_layout(const GemmBf16ShapeSpec &spec, GemmBf16Layout &out, std::string &err);
bool make_gemm_bf16_layout(GemmBf16LayoutKind kind, uint32_t cols, uint32_t m_padded,
                           uint32_t k_padded, uint32_t n_padded, GemmBf16Layout &out,
                           std::string &err);

// Established M_pad table for encoder 8-col and DPM0 1/2-col (T_enc=13/26/51/101/201/438).
bool encoder_bucket_m_padded(uint32_t cols, uint32_t bucket_index, uint32_t &out,
                             std::string &err);
bool gemm_bf16_encoder_shape_key(uint32_t k, uint32_t n, std::string &out);
bool gemm_bf16_decoder_shape_key(uint32_t m, uint32_t k, uint32_t n, std::string &out);

bool gemm_bf16_a_index(const GemmBf16Layout &layout, uint32_t m, uint32_t k, uint64_t &out,
                       std::string &err);
bool gemm_bf16_b_index(const GemmBf16Layout &layout, uint32_t k, uint32_t n, uint64_t &out,
                       std::string &err);
bool gemm_bf16_c_index(const GemmBf16Layout &layout, uint32_t m, uint32_t n, uint64_t &out,
                       std::string &err);

// Raw BF16 uint16 bit packing into the AIE2p tile layout with zero padded lanes. No conversion.
bool pack_gemm_bf16_activation(const GemmBf16Layout &layout, const uint16_t *src_mk,
                               uint32_t m_valid, uint32_t k_valid, std::vector<uint16_t> &out,
                               std::string &err);
bool pack_gemm_bf16_weights(const GemmBf16Layout &layout, const uint16_t *w_nk, uint32_t n_valid,
                            uint32_t k_valid, std::vector<uint16_t> &out, std::string &err);
bool unpack_gemm_bf16_output(const GemmBf16Layout &layout, const uint16_t *packed_c,
                             uint32_t m_valid, uint32_t n_valid, std::vector<uint16_t> &out,
                             std::string &err);

// Raw switches are little-endian uint32_t[] words; ninstr == words.size().
struct GemmBf16Switches {
    std::vector<uint32_t> words;
};

bool pack_gemm_bf16_switches(const uint8_t *bytes, size_t size, GemmBf16Switches &out,
                             std::string &err);
bool gemm_bf16_switches_to_le_bytes(const GemmBf16Switches &switches, std::vector<uint8_t> &out,
                                    std::string &err);
bool read_gemm_bf16_switches(const std::string &path, GemmBf16Switches &out, std::string &err);

struct GemmBf16KernelArgs {
    uint64_t instr_bo = 0;
    uint64_t bo_a = 0;
    uint64_t bo_b = 0;
    uint64_t bo_c = 0;
    uint32_t instr_words = 0;
};

bool build_gemm_bf16_invocation(const KernelAbi &abi, const GemmBf16Layout &layout,
                                const GemmBf16KernelArgs &args, KernelInvocation &out,
                                std::string &err);

// Additive manifest shape descriptors (backward-compatible with Patch 01 AotManifest).
struct GemmBf16ShapeArtifact {
    std::string key;
    AotArtifact switches;
    uint32_t m_padded = 0;
    uint32_t k = 0;
    uint32_t n = 0;
};

bool validate_gemm_bf16_encoder_shapes(uint32_t cols, uint32_t bucket_index, uint32_t m_padded,
                                       const std::vector<GemmBf16ShapeArtifact> &shapes,
                                       std::string &err);
bool validate_gemm_bf16_decoder_shapes(uint32_t cols,
                                       const std::vector<GemmBf16ShapeArtifact> &shapes,
                                       std::string &err);
const GemmBf16ShapeArtifact *find_gemm_bf16_shape_artifact(
    const std::vector<GemmBf16ShapeArtifact> &shapes, const std::string &key);

// ============================================================================
// DPM0-paced per-operation budget
// ============================================================================
struct OperationLimits {
    uint32_t min_timeout_ms = 250u;
    uint32_t max_timeout_ms = 30000u;
    uint32_t drain_timeout_ms = 1000u;
    uint32_t max_pacing_delay_ms = 15000u;
    uint32_t power_mode = uint32_t(kDpm0PowerMode);
    uint32_t active_cols = 2u;
    double timeout_margin = 1.25;
    uint32_t fixed_slack_ms = 62u; // 62 ms token-bucket burst window
};

bool validate_operation_limits(const OperationLimits &limits, const PacingPolicy &policy,
                               std::string &err);

enum class OperationKind : uint8_t {
    EncoderBucket = 0,
    DecoderVerify = 1,
    WeightLoad = 2,
    RowOps = 3,
    BiasGemm = 4,
};

struct OperationBudgetRequest {
    OperationKind kind = OperationKind::EncoderBucket;
    BucketSelection bucket{};
    bool run_ctc_head = false;
    uint32_t batch_size = 0;
    uint32_t verify_k = 0;
    uint64_t cross_kv_bytes = 0;
    uint64_t self_kv_bytes = 0;
    uint64_t host_dma_bytes = 0;
    uint64_t explicit_bytes = 0; // WeightLoad bytes, or resident weight-read bytes for BiasGemm/RowOps
};

struct OperationBudget {
    uint64_t dram_bytes = 0;
    uint64_t pacing_delay_ns = 0;
    uint32_t timeout_ms = 0;
    uint32_t drain_timeout_ms = 0;
    uint32_t power_mode = uint32_t(kDpm0PowerMode);
    uint32_t active_cols = 2u;
};

uint64_t encoder_operation_dram_bytes(const BucketSelection &sel, bool run_ctc_head,
                                      uint64_t host_dma_bytes);

uint64_t decoder_operation_dram_bytes(uint32_t batch_size, uint32_t verify_k,
                                      uint64_t cross_kv_bytes, uint64_t self_kv_bytes,
                                      uint64_t host_dma_bytes);

bool plan_operation_budget(const OperationBudgetRequest &request, const OperationLimits &limits,
                           const PacingPolicy &policy, DramPacer &pacer, uint64_t now_ns,
                           OperationBudget &out, std::string &err);

// ============================================================================
// Injectable host clock, injectable XRT host API seam, and paced runner
// ============================================================================
struct ExecutionClock {
    uint64_t (*now_ns)(void *user) = nullptr;
    bool (*sleep_ns)(uint64_t delay_ns, void *user) = nullptr;
    void *user = nullptr;
};

ExecutionClock default_execution_clock();
bool validate_execution_clock(const ExecutionClock &clock, std::string &err);

enum class HostWaitResult : uint8_t {
    Completed = 0,
    Timeout = 1,
    Error = 2,
};

struct HostUnitInfo {
    std::string kernel_name;
    uint32_t arg_count = 0;
    bool arg_metadata_known = false;
    bool from_elf_module = false;
    uint32_t partition_cols = 0;
    std::vector<bool> arg_is_buffer;
    // Exact kernel.group_id(arg_index) bank-group mapping when available. Empty means
    // the host API could not prove bank selection; exact-bank callers must fail closed.
    std::vector<int32_t> arg_group_ids;
};

// Host execution seam. The production implementation wraps XRT 2.25.0
// xrt::device/xrt::hw_context/xrt::kernel/xrt::bo/xrt::run; tests inject a
// mock with zero driver/device access.
class XrtHostApi {
public:
    virtual ~XrtHostApi() = default;

    virtual hm_audio_status_t initialize_device(uint32_t device_index, std::string &err) = 0;
    virtual void shutdown_device() = 0;

    virtual hm_audio_status_t load_unit(const std::string &xclbin_path,
                                        const std::string &switches_path,
                                        const std::string &kernel_name_hint, uint64_t &out_unit,
                                        HostUnitInfo &out_info, std::string &err) = 0;
    virtual void unload_unit(uint64_t unit) = 0;

    virtual hm_audio_status_t create_bo(uint64_t unit, uint32_t arg_index, uint64_t size,
                                        bool cacheable, uint64_t &out_bo, std::string &err) = 0;
    // Additive exact-flag BO creation seam. Default keeps existing mocks compatible and
    // refuses host_only rather than silently allocating a normal BO.
    virtual hm_audio_status_t create_bo_ex(uint64_t unit, uint32_t arg_index, uint64_t size,
                                           KernelBoFlag flag, uint64_t &out_bo, std::string &err) {
        if (flag == KernelBoFlag::HostOnly) {
            err = "XRT host API does not support host_only BO creation";
            return HM_AUDIO_ERR_UNSUPPORTED;
        }
        return create_bo(unit, arg_index, size, flag == KernelBoFlag::Cacheable, out_bo, err);
    }
    virtual hm_audio_status_t write_bo(uint64_t bo, uint64_t offset, const void *data, size_t size,
                                       std::string &err) = 0;
    virtual hm_audio_status_t read_bo(uint64_t bo, uint64_t offset, void *data, size_t size,
                                      std::string &err) {
        (void)bo;
        (void)offset;
        (void)data;
        (void)size;
        err = "XRT host API does not support BO readback";
        return HM_AUDIO_ERR_UNSUPPORTED;
    }
    virtual hm_audio_status_t sync_bo(uint64_t bo, DmaDirection dir, uint64_t offset, uint64_t size,
                                      std::string &err) = 0;
    virtual void destroy_bo(uint64_t bo) = 0;

    virtual hm_audio_status_t launch(uint64_t unit, const KernelAbi &abi,
                                     const KernelInvocation &invocation, uint64_t &out_run,
                                     std::string &err) = 0;
    virtual HostWaitResult wait_run(uint64_t run, uint32_t timeout_ms, std::string &err) = 0;
    virtual hm_audio_status_t abort_run(uint64_t run, std::string &err) = 0;
    virtual HostWaitResult drain_run(uint64_t run, uint32_t timeout_ms, std::string &err) = 0;
    virtual void release_run(uint64_t run) = 0;
};

// Executes one validated kernel invocation with pacing, bounded BO syncs, wait timeout,
// abort+drain on timeout/error, and fault latching. Zero device/driver calls of its own.
hm_audio_status_t execute_paced_kernel(XrtHostApi &api, const std::vector<BoSize> &bos,
                                       uint64_t unit, const KernelAbi &abi,
                                       const KernelInvocation &invocation,
                                       const OperationBudget &budget, const ExecutionClock &clock,
                                       bool &faulted, std::string &err);

} // namespace hm::audio::xdna2
