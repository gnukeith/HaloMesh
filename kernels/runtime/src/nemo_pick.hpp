#pragma once
#include <cmath>
#include <cstdint>

namespace hmrt {

// One candidate per contiguous vocabulary shard. A local id is wider than
// 16 bits here. An out-of-range id invalidates the entire row on every peer.
struct NemoPick {
    float score;
    uint32_t index;

    static NemoPick local(const float *x, uint32_t width) {
        NemoPick best{0.f, 0};
        for (uint32_t i = 0; i < width; ++i) {
            if (!std::isfinite(x[i])) return {0.f, width};
            if (!i || x[i] > best.score) best = {x[i], i};
        }
        return best;
    }

    // Rank-major payload. Strict comparison in rank order preserves the
    // first token in a tie, including a tie between both encodings of zero.
    static uint32_t winner(const NemoPick *p, uint32_t stride, const int (&widths)[3]) {
        uint32_t token = 0, offset = 0;
        float top = p[0].score;
        for (unsigned r = 0; r < 3; ++r) {
            const auto pick = p[r * stride];
            if (pick.index >= uint32_t(widths[r]) || !std::isfinite(pick.score))
                return uint32_t(widths[0] + widths[1] + widths[2]);
            if (!r || pick.score > top) {
                top = pick.score;
                token = offset + pick.index;
            }
            offset += widths[r];
        }
        return token;
    }
};
static_assert(sizeof(NemoPick) == 8);

} // namespace hmrt
