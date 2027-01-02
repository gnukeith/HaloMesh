#include "ops.hpp"

#include <bit>

namespace hm::layout::ops {

// Match the pinned CPU VML high-accuracy logarithm for the positive
// normal ratios used by layout. This translation unit disables contraction.
float layout_log_f32(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    if (bits < 0x00800000u || bits >= 0x7f800000u) return std::log(x);

    // x = 2^e * (1 + r), with -1/3 <= r < 1/3.
    constexpr uint32_t base = 0x3f2aaaabu;
    const uint32_t offset = bits - base;
    const float e = static_cast<float>(std::bit_cast<int32_t>(offset) >> 23);
    const float r = std::bit_cast<float>(base + (offset & 0x007fffffu)) - 1.0f;

    // Degree-ten log1p in F32. Each multiply and add rounds separately.
    float p = -0x1.08059p-3f;
    p = p * r + 0x1.1e66bap-3f;
    p = p * r - 0x1.f3113cp-4f;
    p = p * r + 0x1.1ed718p-3f;
    p = p * r - 0x1.559dccp-3f;
    p = p * r + 0x1.99d028p-3f;
    p = p * r - 0x1.fffefp-3f;
    p = p * r + 0x1.555506p-2f;
    p = p * r - 0.5f;
    const float reduced = r + (p * r) * r;
    return (reduced + e * 0x1.7f7d1cp-20f) + e * 0x1.62e4p-1f;
}

} // namespace hm::layout::ops
