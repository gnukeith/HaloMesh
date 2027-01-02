#pragma once
#include <cstdint>
namespace hmrt {
struct Engine;
}

namespace mtp {
// One engine, one stream, serial callers. Verify the pinned file SHA before init.
// Reset for each new fixture, close before releasing the target workspace.
bool init(hmrt::Engine &e, const char *path);
bool reset(hmrt::Engine &e);
// Host history includes the anchor. Features are normalized FP32 target readouts
// [n-1,3072] on the device, independent of NemoScratch. out holds 3 host IDs.
bool propose(hmrt::Engine &e, const uint32_t *tokens, unsigned n, const float *features, uint32_t *out);
bool close(hmrt::Engine &e);
} // namespace mtp
