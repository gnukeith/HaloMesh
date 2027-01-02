#pragma once

#include "graph_bias.hpp"
#include "session.hpp"

namespace hm::audio::xdna2 {

// Runtime owns slot-8 BO handles. The page-rounded graph reservation is
// separate from the executor's logical allocation and DMA byte counters.
class FusedProjections {
public:
    explicit FusedProjections(PluginContext &ctx) : ctx(ctx), runtime(ctx.executor) {}
    ~FusedProjections();
    hm_audio_status_t initialize(const BiasPackage &pkg, std::string &err);
    hm_audio_status_t project(std::string_view name, std::span<const uint16_t> src,
                              std::span<uint16_t> dst, std::string &err);
    bool ready() const { return charge && runtime.is_open() && !runtime.faulted(); }
    BiasGemmMemoryReport report() const { return runtime.memory_report(); }

private:
    struct Shape {
        uint32_t id = 0;
        uint64_t a = 0, c = 0;
    };
    PluginContext &ctx;
    BiasGemmRuntime runtime;
    std::map<std::array<uint32_t, 3>, Shape> shapes;
    std::map<std::string_view, uint64_t> handles;
    uint64_t charge = 0;
};

} // namespace hm::audio::xdna2
