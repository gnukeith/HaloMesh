#pragma once

#include "graph_package.hpp"

namespace hm::audio::xdna2 {

// Setup for explicit integration and parity testing. Never called by plugin
// load. The context owns the transport longer than its sessions.
bool validate_graph_config(const std::string &model_dir, std::string &err);
hm_audio_status_t prepare_native_graph(PluginContext &, const std::string &model_dir,
                                      const std::string &dir, RowManifest, std::string &err);

} // namespace hm::audio::xdna2
