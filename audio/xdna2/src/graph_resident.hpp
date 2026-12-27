#pragma once

#include "combined_audio_runtime.hpp"
#include "graph_package.hpp"
#include "../kernels/resident/resident_abi.hpp"

namespace hm::audio::xdna2::graph {

using ShapeKey = std::array<uint32_t, 4>; // Slot, padded M, logical K, padded N.
inline constexpr std::array<uint32_t, 6> resident_m{16, 32, 64, 112, 208, 448};

struct ResidentPrograms {
    std::map<ShapeKey, uint32_t> ids;
    uint32_t packet = 0;
    RowPackage tables;
    uint64_t instruction_bytes = 0;
    uint64_t instruction_pages = 0;

    bool resolve(const CombinedAudioBinder &, std::string &err);
};

resident::Matrix matrix_spec(ShapeKey key);
std::string program_name(ShapeKey key);
std::vector<ShapeKey> resident_shapes();

// Development entry point only. Requires an injected host which outlives
// the context. The plugin does not call or export this function.
bool host_rowops_compiled_in();

hm_audio_status_t prepare_resident_host_graph(PluginContext &, XrtHostApi &,
                                             const std::string &model_dir,
                                             const std::string &package_dir, std::string &err);

} // namespace hm::audio::xdna2::graph
