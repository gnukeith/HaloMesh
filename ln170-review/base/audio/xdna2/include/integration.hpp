#pragma once

#include "ctc_spec.hpp"
#include "runtime.hpp"
#include "dpm.hpp"
#include <map>
#include <memory>
#include <span>

namespace hm::audio::xdna2 {

using ResidentBos = std::array<uint64_t, kWeightBoCount>;

// Match the 4 KiB allocation granularity of AmdxdnaDevice.
inline uint64_t pinned_size(uint64_t bytes) {
    return bytes > kMaxSingleBoBytes ? 0 : (bytes + 4095u) & ~uint64_t(4095);
}

struct Projection {
    GemmBf16Layout layout;
    uint32_t id;
    uint64_t a, c;
};

struct Matrix {
    uint64_t handle;
    uint32_t k, n, padded_n;
    bool decoder;
};

enum class EncoderBias { RowOps, Fused };

struct BiasPair {
    const PlannedTensor *matrix, *bias;
    uint32_t k, n;
};

bool plan_bias_pairs(const CohereWeightPlan &plan, std::map<std::string, BiasPair, std::less<>> &out,
                     std::string &err);

// All BOs and shape IDs are borrowed from the owning executor.
struct GemmBank {
    // Page-rounded XRT allocations including the reserved activation/KV ring.
    uint64_t pinned_bytes = 0;
    std::array<std::vector<Projection>, uint32_t(XrtKernelSlot::DecoderVerify) + 1> slots;
    std::map<std::string, Matrix, std::less<>> weights;

    std::map<std::string, BiasPair, std::less<>> fused;

    hm_audio_status_t prepare(XrtAotExecutor &exec, const DpmPrograms &programs, std::string &err,
                              EncoderBias mode = EncoderBias::RowOps);
    hm_audio_status_t bind(XrtAotExecutor &exec, const PlannedTensor &t,
                           std::span<const uint16_t> src, std::string &err);
    hm_audio_status_t project(XrtAotExecutor &exec, std::string_view tensor,
                              const OperationBudgetRequest &request, uint32_t rows,
                              std::span<const uint16_t> in, std::vector<uint16_t> &out,
                              std::string &err) const;
};

// Pointers refer to the immutable executor plan, never to file-order offsets.
std::vector<const PlannedTensor *> resident_tensors(const CohereWeightPlan &plan);

hm_audio_status_t load_resident_weights(const std::string &model_dir, XrtAotExecutor &executor,
                                        ResidentBos &out, std::string &err, GemmBank *bank = nullptr);

} // namespace hm::audio::xdna2
