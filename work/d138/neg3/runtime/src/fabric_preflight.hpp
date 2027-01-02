#ifndef HM_RUNTIME_FABRIC_PREFLIGHT_HPP
#define HM_RUNTIME_FABRIC_PREFLIGHT_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hmrt::fabric_preflight {

// Preflight record: two u32 words {kCmdReady, mode}. The mode keeps the four
// dynamic topology flags and the Stage-3 revision; reserved capability bits
// make wire-incompatible dist-index framing revisions fail before collectives.
constexpr uint32_t kCmdReady = 0x484D5244u;
constexpr uint32_t kModeWords = 2u;
constexpr size_t kModeBytes = kModeWords * sizeof(uint32_t);
static_assert(kModeBytes == 8u);

constexpr uint32_t kFlagDfly = 1u << 0;
constexpr uint32_t kFlagDspine2 = 1u << 1;
constexpr uint32_t kFlagVision = 1u << 2;
constexpr uint32_t kFlagEngramAllgather = 1u << 3;
// Candidate layers elide layer-20 candidate blocks from dead dist-index chunks,
// changing the published frame stride and allgather round count.
constexpr uint32_t kCapabilityDeadBlockElision = 1u << 4;
constexpr uint32_t kStage3Revision = 7u;
constexpr uint32_t kStage3Shift = 16u;
static_assert((kCapabilityDeadBlockElision &
               (0xFu | (kStage3Revision << kStage3Shift))) == 0u);

struct Record {
    uint32_t words[kModeWords];
};
static_assert(sizeof(Record) == kModeBytes);

constexpr uint32_t mode(bool dfly, bool dspine2, bool vision, bool engram_allgather) {
    return (dfly ? kFlagDfly : 0u) | (dspine2 ? kFlagDspine2 : 0u) |
           (vision ? kFlagVision : 0u) | (engram_allgather ? kFlagEngramAllgather : 0u) |
           kCapabilityDeadBlockElision | (kStage3Revision << kStage3Shift);
}

constexpr Record make_record(uint32_t mode_bits) {
    return Record{{kCmdReady, mode_bits}};
}

inline bool peer_matches(const uint8_t *peer, size_t bytes, uint32_t expected_mode) {
    if (!peer || bytes != kModeBytes) return false;
    uint32_t words[kModeWords]{};
    std::memcpy(words, peer, kModeBytes);
    return words[0] == kCmdReady && words[1] == expected_mode;
}

inline bool peers_match(const uint8_t *first, const uint8_t *second, size_t bytes,
                        uint32_t expected_mode) {
    return peer_matches(first, bytes, expected_mode) &&
           peer_matches(second, bytes, expected_mode);
}

} // namespace hmrt::fabric_preflight

#endif
