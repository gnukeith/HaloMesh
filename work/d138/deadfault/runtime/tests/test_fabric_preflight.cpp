#include "dist_index.hpp"
#include "fabric_preflight.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace hmrt::fabric_preflight;

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace {

constexpr uint32_t kLegacyRev7 = 7u << 16;
constexpr uint32_t kPriorFlagsMask = 0xFu;

using RecordBytes = std::array<uint8_t, kModeBytes>;

uint32_t legacy_mode(unsigned flags) {
    return kLegacyRev7 | (flags & kPriorFlagsMask);
}

RecordBytes bytes_of(const Record &record) {
    RecordBytes out{};
    std::memcpy(out.data(), record.words, kModeBytes);
    return out;
}

RecordBytes record_of(uint32_t mode_bits) {
    return bytes_of(make_record(mode_bits));
}

bool handshake_ok(uint32_t local_mode, const RecordBytes &first, const RecordBytes &second) {
    const Record local = make_record(local_mode);
    CHECK(sizeof(local.words) == 8u);
    return peers_match(first.data(), second.data(), sizeof(local.words), local_mode);
}

void test_prior_flags_and_capability() {
    CHECK(kCmdReady == 0x484D5244u);
    CHECK(kModeWords == 2u && kModeBytes == 8u);
    for (unsigned flags = 0; flags < 16u; ++flags) {
        const bool dfly = (flags & 1u) != 0, dspine2 = (flags & 2u) != 0;
        const bool vision = (flags & 4u) != 0, engram = (flags & 8u) != 0;
        const uint32_t candidate = mode(dfly, dspine2, vision, engram);
        const uint32_t legacy = legacy_mode(flags);
        CHECK((candidate & kPriorFlagsMask) == flags);
        CHECK((candidate & kCapabilityDeadBlockElision) == kCapabilityDeadBlockElision);
        CHECK(((candidate >> kStage3Shift) & 7u) == kStage3Revision);
        CHECK(candidate == (legacy | kCapabilityDeadBlockElision));
        CHECK((candidate & ~(kPriorFlagsMask | kCapabilityDeadBlockElision | (7u << 16))) == 0u);
        const Record rec = make_record(candidate);
        CHECK(rec.words[0] == kCmdReady && rec.words[1] == candidate);
        CHECK(handshake_ok(candidate, bytes_of(rec), bytes_of(rec)));
        CHECK(!handshake_ok(candidate, record_of(legacy), bytes_of(rec)));
        CHECK(!handshake_ok(legacy, bytes_of(rec), bytes_of(rec)));
        CHECK(handshake_ok(legacy, record_of(legacy), record_of(legacy)));
        if (flags) {
            const unsigned other = flags ^ 1u;
            CHECK(!handshake_ok(candidate, record_of(mode((other & 1u) != 0, (other & 2u) != 0,
                                                          (other & 4u) != 0, (other & 8u) != 0)),
                                bytes_of(rec)));
        }
    }
}

void test_record_shape_and_size() {
    const uint32_t candidate = mode(false, false, false, false);
    const Record rec = make_record(candidate);
    const RecordBytes bytes = bytes_of(rec);
    CHECK(handshake_ok(candidate, bytes, bytes));
    for (size_t len : {size_t(0), size_t(1), size_t(4), size_t(7), size_t(9), size_t(12),
                       size_t(96)}) {
        CHECK(!peer_matches(bytes.data(), len, candidate));
        CHECK(!peers_match(bytes.data(), bytes.data(), len, candidate));
    }
    CHECK(!peer_matches(nullptr, kModeBytes, candidate));
    CHECK(!peers_match(nullptr, bytes.data(), kModeBytes, candidate));
    CHECK(!peers_match(bytes.data(), nullptr, kModeBytes, candidate));

    RecordBytes extra = bytes;
    Record swapped{};
    swapped.words[0] = candidate;
    swapped.words[1] = kCmdReady;
    Record wrong_cmd = rec;
    wrong_cmd.words[0] ^= 1u;
    Record wrong_mode = rec;
    wrong_mode.words[1] ^= 1u;
    Record old_peer = make_record(legacy_mode(0));
    Record moved_cap = rec;
    moved_cap.words[1] = (moved_cap.words[1] & ~kCapabilityDeadBlockElision) | (1u << 5);
    CHECK(!handshake_ok(candidate, bytes_of(wrong_cmd), bytes));
    CHECK(!handshake_ok(candidate, bytes, bytes_of(wrong_cmd)));
    CHECK(!handshake_ok(candidate, bytes_of(wrong_mode), bytes));
    CHECK(!handshake_ok(candidate, bytes, bytes_of(wrong_mode)));
    CHECK(!handshake_ok(candidate, bytes_of(swapped), bytes));
    CHECK(!handshake_ok(candidate, bytes_of(old_peer), bytes));
    CHECK(!handshake_ok(candidate, bytes_of(moved_cap), bytes));
    CHECK(!handshake_ok(candidate, bytes_of(moved_cap), bytes_of(moved_cap)));
    for (auto &byte : extra) byte ^= 0xffu;
    CHECK(!handshake_ok(candidate, bytes, extra));
    CHECK(!handshake_ok(candidate, extra, bytes));
}

void test_mixed_and_equal_peers() {
    const uint32_t candidate = mode(true, false, true, false);
    const uint32_t legacy = legacy_mode(0x5u);
    const RecordBytes new_peer = record_of(candidate);
    const RecordBytes old_peer = record_of(legacy);
    CHECK(handshake_ok(candidate, new_peer, new_peer));
    CHECK(handshake_ok(legacy, old_peer, old_peer));
    CHECK(!handshake_ok(candidate, old_peer, new_peer));
    CHECK(!handshake_ok(candidate, new_peer, old_peer));
    CHECK(!handshake_ok(legacy, new_peer, old_peer));
    CHECK(!handshake_ok(legacy, old_peer, new_peer));
}

void test_dead_layer20_round_contract() {
    CHECK(hmrt::dist_idx::chunk_count(4096u, true) == 5u);
    CHECK(hmrt::dist_idx::chunk_count(4096u, false) == 1u);
}

} // namespace

int main() {
    test_prior_flags_and_capability();
    test_record_shape_and_size();
    test_mixed_and_equal_peers();
    test_dead_layer20_round_contract();
    std::printf("fabric_preflight: all controls passed\n");
    return 0;
}
