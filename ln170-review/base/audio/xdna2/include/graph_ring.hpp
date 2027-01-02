#pragma once

#include "execution_policy.hpp"
#include <memory>
#include <span>

namespace hm::audio::xdna2 {

// Version 1 ring. PluginContext serializes access. The owner of the mapped
// storage must outlive the ring, which in turn must outlive its single lease.
class GraphRing {
public:
    using View = std::span<uint16_t>;
    explicit GraphRing(View storage) : storage_(storage) {}
    GraphRing(const GraphRing &) = delete;
    GraphRing &operator=(const GraphRing &) = delete;

    class Lease {
    public:
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        ~Lease();

        View mel(unsigned bank, uint32_t frames);
        View self(unsigned layer, bool value, uint32_t tokens);
        View cross(unsigned layer, bool value, uint32_t frames);
        View activation(unsigned bank, size_t offset_words, size_t words);

    private:
        friend class GraphRing;
        explicit Lease(GraphRing &owner) : owner_(owner) {}
        GraphRing &owner_;
        // High water marks retain rejected KV tails until scrub, never until reuse.
        std::array<size_t, 20> used_{};
        View view(unsigned slot, size_t offset, size_t count);
    };

    std::unique_ptr<Lease> acquire();

private:
    View storage_;
    bool active_ = false;
};

} // namespace hm::audio::xdna2
