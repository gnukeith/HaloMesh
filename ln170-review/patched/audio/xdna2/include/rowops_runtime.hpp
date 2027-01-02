#pragma once

#include "execution_policy.hpp"
#include "rowops_abi.hpp"
#include "runtime.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace hm::audio::xdna2 {

inline constexpr uint64_t kRowOpsMaxInstrBytes = 1ull << 20; // rowops_abi.hpp instr max_bytes
inline constexpr uint64_t kRowOpsDataBytes =
    sizeof(rowops::Input) + sizeof(rowops::Aux) + sizeof(rowops::Output);
// Confirmed model constants; rowops kernels carry these fixed values internally.
inline constexpr float kRowOpsScale96 = 0x1.a20bd8p-4f;
inline constexpr float kRowOpsScale128 = 0x1.6a09e6p-4f;
inline constexpr uint32_t kRowOpsRope96Rows = 438u;
inline constexpr uint32_t kRowOpsRope96Width = 192u; // cos[96], sin[96]
inline constexpr uint32_t kRowOpsRope128Rows = 4096u;
inline constexpr uint32_t kRowOpsRope128Width = 256u; // cos[128], sin[128]
inline constexpr uint64_t kRowOpsRope96Bytes = uint64_t(kRowOpsRope96Rows) * kRowOpsRope96Width * 2u;
inline constexpr uint64_t kRowOpsRope128Bytes =
    uint64_t(kRowOpsRope128Rows) * kRowOpsRope128Width * 2u;

// Converts the AOT-provided rowops_abi.hpp ABI into the runtime KernelAbi form.
KernelAbi rowops_kernel_abi();
bool validate_rowops_kernel_abi(const KernelAbi &abi, std::string &err);

struct RowOpsLimits {
    uint64_t max_aggregate_bytes = rowops::kRingBytes + (2ull << 20);
    uint64_t max_slice_bytes = 64ull << 20;
    uint32_t max_live_slices = 32u;
};

struct RowOpsInit {
    // Raw LE uint32_t[] from the rowops switches artifact (rowops.switches; 4-byte aligned).
    // Empty is rejected; allocation/sync size is exactly instr_switches.size().
    std::vector<uint8_t> instr_switches;
    // AOT-supplied immutable 8192-byte silu.bf16 table: 4096 BF16 entries copied to bo1
    // bytes [8192, 16384) for Silu and SwiGlu. Never generated or approximated on host.
    std::vector<uint16_t> silu_bf16;
    // AOT-supplied immutable 16384-byte sigmoid.f32 table copied as the entire bo1 for Glu.
    std::vector<uint8_t> sigmoid_f32;
};

struct RowOpsRowRequest {
    rowops::Op op = rowops::Op::RmsNorm;
    uint32_t width = 0;
    uint32_t valid = 0;
    uint32_t token = 0;
    std::span<const uint16_t> x;
    std::span<const uint16_t> y;
};

struct RowOpsRowResult {
    uint32_t valid_output_count = 0;
    uint32_t argmax_id = 0;
};

struct RowOpsRingSliceInfo {
    uint64_t handle = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t rows = 0;
    uint32_t width = 0;
    uint32_t stride_bytes = 0;
};

// Host-only row-ops routing for the independent slot-7 HM_ROWOPS unit. Owns fixed
// instruction/bo0/bo1/bo2 BOs, validates every BO range and identity, slices the
// pre-allocated 256 MiB ring, applies RowOps operation budgets, and never executes CPU math.
class RowOpsRuntime {
public:
    RowOpsRuntime(XrtAotExecutor &executor, const RowOpsLimits &limits = {});
    ~RowOpsRuntime();

    RowOpsRuntime(const RowOpsRuntime &) = delete;
    RowOpsRuntime &operator=(const RowOpsRuntime &) = delete;
    RowOpsRuntime(RowOpsRuntime &&) = delete;
    RowOpsRuntime &operator=(RowOpsRuntime &&) = delete;

    hm_audio_status_t initialize(const RowOpsInit &init, std::string &err);
    void close();
    bool is_open() const;
    bool faulted() const;
    uint64_t aggregate_bytes() const;
    size_t live_slice_count() const;

    // Registers the pre-allocated 256 MiB ring BO (host_only/normal, slot 7 same unit).
    // The ring BO remains caller-owned and is not destroyed by close().
    hm_audio_status_t register_ring(uint64_t ring_bo_handle, std::string &err);
    hm_audio_status_t release_ring(std::string &err);

    // Ring-v1 named slices. Slices are non-overlapping and 64-byte aligned.
    hm_audio_status_t slice_mel(bool pong, uint64_t &out_slice_id, std::string &err);
    hm_audio_status_t slice_kv(bool cross, uint32_t layer, bool value, uint64_t &out_slice_id,
                               std::string &err);
    hm_audio_status_t slice_activation(bool pong, uint64_t offset_in_region_bytes, uint32_t rows,
                                       uint32_t width, uint64_t &out_slice_id, std::string &err);
    hm_audio_status_t reserve_ring_slice(uint64_t offset, uint32_t rows, uint32_t width,
                                         uint64_t &out_slice_id, std::string &err);
    hm_audio_status_t release_slice(uint64_t slice_id, std::string &err);
    hm_audio_status_t ring_slice_info(uint64_t slice_id, RowOpsRingSliceInfo &out,
                                      std::string &err) const;
    hm_audio_status_t read_ring_range(uint64_t slice_id, uint64_t offset_in_slice_bytes,
                                      std::span<uint16_t> dst, std::string &err);
    hm_audio_status_t write_ring_range(uint64_t slice_id, uint64_t offset_in_slice_bytes,
                                       std::span<const uint16_t> src, std::string &err);

    // One row = one synchronous NPU invocation on slot 7. Marshals contiguous BF16 spans
    // into fixed bo0/bo1/bo2, validates the exact rowops ABI, applies the DPM0 RowOps
    // operation budget, and reads the NPU reply. No host arithmetic or fallback.
    hm_audio_status_t execute_row(const RowOpsRowRequest &request, std::span<uint16_t> out,
                                  RowOpsRowResult &result, std::string &err);

    // Graph-facing synchronous row submission using ABI structs. Aux activation-table
    // bytes are supplied by RowOpsInit (Silu/SwiGlu/Glu); unused inputs are zero-filled.
    hm_audio_status_t submit(const rowops::Input &input, const rowops::Aux &aux,
                             rowops::Output &output, std::string &err);

    // Graph-facing checked BF16 read from any canonical BO owned by this executor.
    // byte_offset must be 2-byte aligned; destination bytes must fit the BO range.
    hm_audio_status_t read(uint64_t canonical_handle, uint64_t byte_offset,
                           std::span<uint16_t> dst, std::string &err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm::audio::xdna2
