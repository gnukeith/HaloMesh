#ifndef HALOMESH_DSPINE2_SHAPE_HPP
#define HALOMESH_DSPINE2_SHAPE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hmrt {
namespace dspine2_shape {

// Fixed-width inline agreement record used by exchange_inline (96 bytes).
// The exact shape fields are compared byte-for-byte. The digest covers
// additional local drafting state (including raw SampleParams bits) that must
// also agree but does not fit explicitly in 96 bytes. No floating-point
// operation or floating-point environment assumption is used here.
constexpr size_t kBytes = 96u;
constexpr size_t kSlots = 16u;
constexpr uint16_t kMagic = 0x4453u; // "DS"
constexpr uint8_t kVersion = 1u;

enum Phase : uint8_t {
    kPhaseResolveDeferred = 1u,
    kPhaseProposeImmediate = 2u,
};

struct SlotState {
    uint8_t plan_slot = 0;
    uint8_t count = 0;
    uint32_t anchor = 0;
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    uint32_t sp_temperature_bits = 0;
    uint32_t sp_top_p_bits = 0;
    uint32_t sp_top_k = 0;
    uint32_t sp_seed_lo = 0;
    uint32_t sp_seed_hi = 0;
    uint32_t sp_max_tokens = 0;
    uint32_t sp_eos_token_id = 0;
    uint32_t sp_flags = 0;
    uint32_t suffix_hit = 0;
    uint32_t pending_draft_count = 0;
};

struct Key {
    uint8_t status = 0;
    uint8_t phase = 0;
    bool present = false;
    bool greedy = false;
    uint8_t ordinal = 0;
    uint8_t bs = 0;
    uint8_t max_count = 0;
    uint16_t active_streams = 0;
    uint64_t draft_step = 0;
    std::array<SlotState, kSlots> slots{};
    std::array<uint8_t, 16> digest{};
};

struct Digest128 {
    uint64_t a = 14695981039346656037ULL;
    uint64_t b = 0xc2b2ae3d27d4eb4fULL;

    void byte(uint8_t v) {
        a = (a ^ uint64_t(v)) * 1099511628211ULL;
        b ^= uint64_t(v) + 0x9e3779b97f4a7c15ULL;
        b *= 0x9e3779b185ebca87ULL;
    }
    void u32(uint32_t v) {
        byte(uint8_t(v));
        byte(uint8_t(v >> 8));
        byte(uint8_t(v >> 16));
        byte(uint8_t(v >> 24));
    }
    void u64(uint64_t v) {
        u32(uint32_t(v));
        u32(uint32_t(v >> 32));
    }
    void raw(const void *p, size_t n) {
        const auto *b8 = static_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; ++i) byte(b8[i]);
    }
    void finish(uint8_t out[16]) {
        const uint64_t x = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
        const uint64_t y = b ^ (x * 0xbf58476d1ce4e5b9ULL);
        for (unsigned i = 0; i < 8; ++i) {
            out[i] = uint8_t(x >> (8u * i));
            out[8u + i] = uint8_t(y >> (8u * i));
        }
    }
};

inline void put_u16(uint8_t *p, uint16_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}
inline uint16_t get_u16(const uint8_t *p) {
    return uint16_t(p[0]) | uint16_t(uint16_t(p[1]) << 8);
}
inline void put_u32(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}
inline uint32_t get_u32(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}
inline void put_u64(uint8_t *p, uint64_t v) {
    put_u32(p, uint32_t(v));
    put_u32(p + 4, uint32_t(v >> 32));
}
inline uint64_t get_u64(const uint8_t *p) {
    return uint64_t(get_u32(p)) | (uint64_t(get_u32(p + 4)) << 32);
}

inline uint32_t pack_slot(uint8_t plan_slot, uint8_t count, uint32_t anchor) {
    return uint32_t(plan_slot) | (uint32_t(count & 0x0fu) << 8) |
           (uint32_t(anchor & 0x1ffffu) << 12);
}

inline void digest_state(uint8_t phase, bool greedy, uint16_t active_streams,
                         uint8_t bs, uint8_t max_count, uint64_t plan_step,
                         uint64_t draft_step, const std::array<SlotState, kSlots> &slots,
                         uint8_t out[16]) {
    Digest128 d;
    d.u32(uint32_t(plan_step));
    d.u32(uint32_t(plan_step >> 32));
    d.u32(uint32_t(draft_step));
    d.u32(uint32_t(draft_step >> 32));
    d.u32(uint32_t(phase));
    d.u32(greedy ? 1u : 0u);
    d.u32(active_streams);
    d.u32(bs);
    d.u32(max_count);
    for (size_t i = 0; i < kSlots; ++i) {
        const auto &s = slots[i];
        d.u32(s.plan_slot);
        d.u32(s.count);
        d.u32(s.anchor);
        d.u32(s.seq_id);
        d.u32(s.pos);
        d.u32(s.sp_temperature_bits);
        d.u32(s.sp_top_p_bits);
        d.u32(s.sp_top_k);
        d.u32(s.sp_seed_lo);
        d.u32(s.sp_seed_hi);
        d.u32(s.sp_max_tokens);
        d.u32(s.sp_eos_token_id);
        d.u32(s.sp_flags);
        d.u32(s.suffix_hit);
        d.u32(s.pending_draft_count);
    }
    d.finish(out);
}

inline void encode(const Key &k, uint8_t out[kBytes]) {
    std::memset(out, 0, kBytes);
    put_u16(out + 0, kMagic);
    out[2] = k.status;
    out[3] = uint8_t((k.present ? 1u : 0u) | (k.greedy ? 2u : 0u) |
                     ((uint32_t(k.phase) & 0x3u) << 2) |
                     ((uint32_t(kVersion) & 0x0fu) << 4));
    const uint32_t packed = (uint32_t(k.ordinal) & 0xffu) |
                            ((uint32_t(k.bs) & 0x1fu) << 8) |
                            ((uint32_t(k.max_count) & 0x0fu) << 13) |
                            ((uint32_t(k.active_streams) & 0x1ffu) << 17);
    put_u32(out + 4, packed);
    put_u64(out + 8, k.draft_step);
    for (size_t i = 0; i < kSlots; ++i) {
        put_u32(out + 16u + 4u * i,
                pack_slot(k.slots[i].plan_slot, k.slots[i].count, k.slots[i].anchor));
    }
    std::memcpy(out + 80, k.digest.data(), k.digest.size());
}

inline void decode(const uint8_t in[kBytes], Key &k) {
    k = {};
    const uint16_t magic = get_u16(in + 0);
    if (magic != kMagic) return;
    k.status = in[2];
    const uint8_t flags = in[3];
    k.present = (flags & 1u) != 0u;
    k.greedy = (flags & 2u) != 0u;
    k.phase = uint8_t((flags >> 2) & 0x3u);
    const uint32_t packed = get_u32(in + 4);
    k.ordinal = uint8_t(packed & 0xffu);
    k.bs = uint8_t((packed >> 8) & 0x1fu);
    k.max_count = uint8_t((packed >> 13) & 0x0fu);
    k.active_streams = uint16_t((packed >> 17) & 0x1ffu);
    k.draft_step = get_u64(in + 8);
    for (size_t i = 0; i < kSlots; ++i) {
        const uint32_t w = get_u32(in + 16u + 4u * i);
        k.slots[i].plan_slot = uint8_t(w & 0xffu);
        k.slots[i].count = uint8_t((w >> 8) & 0x0fu);
        k.slots[i].anchor = (w >> 12) & 0x1ffffu;
    }
    std::memcpy(k.digest.data(), in + 80, k.digest.size());
}

inline uint8_t status_of(const uint8_t *msg) { return msg[2]; }
inline bool present_of(const uint8_t *msg) { return (msg[3] & 1u) != 0u; }
inline bool greedy_of(const uint8_t *msg) { return (msg[3] & 2u) != 0u; }
inline uint8_t phase_of(const uint8_t *msg) { return uint8_t((msg[3] >> 2) & 0x3u); }

// Full descriptor equality excluding the status byte, which is voted separately.
inline bool descriptor_equal(const uint8_t *a, const uint8_t *b) {
    return std::memcmp(a, b, 2) == 0 && std::memcmp(a + 3, b + 3, kBytes - 3) == 0;
}

} // namespace dspine2_shape
} // namespace hmrt

#endif
