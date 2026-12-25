#pragma once

#include "rowops_abi.hpp"
#include "integration.hpp"

namespace hm::audio::xdna2 {

// Synchronous transport only. The runtime owns the three slot-7 staging BOs,
// instruction BO, pacing and fences. Canonical weights remain executor-owned.
struct RowTransport {
    virtual ~RowTransport() = default;
    virtual void invalid_reply() {}
    virtual hm_audio_status_t read(uint64_t handle, uint64_t byte_offset,
                                   std::span<uint16_t> dst, std::string &err) = 0;
    virtual hm_audio_status_t project_bias(std::string_view, std::span<const uint16_t>,
                                           std::span<uint16_t>, std::string &err) {
        err = "fused bias execution unavailable";
        return HM_AUDIO_ERR_NPU_UNAVAILABLE;
    }
    virtual hm_audio_status_t submit(const rowops::Input &, const rowops::Aux &,
                                     rowops::Output &, std::string &err) = 0;
};

struct RowMachine {
    explicit RowMachine(RowTransport &transport) : transport(transport) {}
    ~RowMachine();
    RowTransport &transport;
    alignas(64) rowops::Input input{};
    alignas(64) rowops::Aux aux{};
    alignas(64) rowops::Output output{};

    void clear();
    hm_audio_status_t run(rowops::Command cmd, std::span<uint16_t> dst, uint32_t *argmax,
                          std::string &err);
};

} // namespace hm::audio::xdna2
