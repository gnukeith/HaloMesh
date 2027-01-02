#include "graph_ring.hpp"
#include <algorithm>
#include <cstring>

namespace hm::audio::xdna2 {
namespace {
constexpr size_t mib = 1024 * 1024 / sizeof(uint16_t);
constexpr std::array<size_t, 21> offsets{
    0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 35, 36, 37, 38, 39, 40, 41, 42, 106, 170};
static_assert(offsets.back() * mib * sizeof(uint16_t) <= kActivationKvRingBytes);
} // namespace

std::unique_ptr<GraphRing::Lease> GraphRing::acquire() {
    if (active_ || !storage_.data() || storage_.size_bytes() != kActivationKvRingBytes ||
        reinterpret_cast<uintptr_t>(storage_.data()) % 64) return {};
    std::unique_ptr<Lease> lease(new Lease(*this));
    active_ = true;
    return lease;
}

GraphRing::Lease::~Lease() {
    for (size_t i = 0; i < used_.size(); ++i) {
        if (used_[i]) ::explicit_bzero(owner_.storage_.data() + offsets[i] * mib,
                                      used_[i] * sizeof(uint16_t));
    }
    owner_.active_ = false;
}

GraphRing::View GraphRing::Lease::view(unsigned slot, size_t offset, size_t count) {
    const auto cap = (offsets[slot + 1] - offsets[slot]) * mib;
    if (!count || offset % 32 || offset >= cap || count > cap - offset) return {};
    used_[slot] = std::max(used_[slot], offset + count);
    return owner_.storage_.subspan(offsets[slot] * mib + offset, count);
}

GraphRing::View GraphRing::Lease::mel(unsigned bank, uint32_t frames) {
    if (bank >= 2 || frames > kMaxMelFrames) return {};
    return view(bank, 0, frames * kMelBins);
}

GraphRing::View GraphRing::Lease::self(unsigned layer, bool value, uint32_t tokens) {
    if (layer >= kDecoderLayerCount || tokens > 4096) return {};
    return view(2 + 2 * layer + value, 0, tokens * 512);
}

GraphRing::View GraphRing::Lease::cross(unsigned layer, bool value, uint32_t frames) {
    if (layer >= kDecoderLayerCount || frames > 438) return {};
    return view(10 + 2 * layer + value, 0, frames * 1024);
}

GraphRing::View GraphRing::Lease::activation(unsigned bank, size_t offset, size_t words) {
    if (bank >= 2) return {};
    return view(18 + bank, offset, words);
}

} // namespace hm::audio::xdna2
