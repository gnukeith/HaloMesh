#pragma once

#include "graph.hpp"

namespace hm::audio::xdna2 {

struct RowPackage {
    AotArtifact binary;
    std::string binary_path, switches_path;
    std::vector<uint8_t> switches;
    std::vector<uint16_t> rope96, rope128, silu, sigmoid;
    GraphTables tables() const & { return {rope96, rope128, silu, sigmoid}; }
    GraphTables tables() && = delete;
};

enum class RowManifest { Combined, Fragment };
bool load_row_package(const std::string &dir, RowManifest source, RowPackage &out, std::string &err);

} // namespace hm::audio::xdna2
