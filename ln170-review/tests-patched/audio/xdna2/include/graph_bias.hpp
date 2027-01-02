#pragma once

#include "bias_gemm_runtime.hpp"
#include "dpm.hpp"
#include <span>

namespace hm::audio::xdna2 {

inline constexpr auto &kBiasRows = kBiasGemmMpadTable;
inline constexpr std::pair<uint32_t, uint32_t> kBiasShapes[]{
    {9, 256}, {256, 256}, {768, 768}, {768, 1536}, {768, 2304}, {768, 15104},
    {2304, 768}, {4096, 768}
};

struct BiasPackage {
    unsigned cols = 0;
    AotArtifact binary;
    std::string binary_path, switches_path;
    std::vector<DpmShape> shapes;
};

bool load_bias_package(const std::string &dir, unsigned cols, BiasPackage &, std::string &err);

} // namespace hm::audio::xdna2
