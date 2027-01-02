#pragma once

#include "bucket_plan.hpp"

namespace hm::audio::xdna2 {

struct DpmShape {
    std::string key;
    uint32_t m, k, n;
    AotArtifact artifact;
    std::vector<uint8_t> switches;
};

struct DpmPrograms {
    uint32_t cols = 0;
    AotManifest manifest;
    std::array<std::vector<DpmShape>, kNumBuckets> encoder;
    std::vector<DpmShape> decoder;
};

// Select only verified DPM0 artifacts. A legacy 8/4-column manifest is insufficient.
bool load_dpm_programs(const std::string &dir, uint32_t cols, DpmPrograms &out, std::string &err);

} // namespace hm::audio::xdna2
