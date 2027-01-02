#pragma once

#include "obl_tp2_page_router.hpp"
#include "obl_tp2_verifier.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace halomesh::track4 {

inline constexpr size_t kSha256BlockBytes = 64u;
inline constexpr size_t kSha256DigestBytes = 32u;
inline constexpr size_t kParkedHeaderPrefixBytes = 104u;
inline constexpr size_t kParkedHeaderBytes = kParkedHeaderPrefixBytes + kSha256DigestBytes;
static_assert(kParkedHeaderBytes == 136, "ParkedHeader wire layout must be 136 B");
inline constexpr uint32_t kParkedFormatVersion = 1u;
inline constexpr uint64_t kMaxParkedPayloadBytes = 8ull << 30;
inline constexpr std::array<uint8_t, 8> kParkedMagic{'H', 'M', 'P', 'A', 'R', 'K', '0', '1'};
inline constexpr std::array<uint8_t, 28> kParkedDomainTag = {
    'H', 'A', 'L', 'O', 'M', 'E', 'S', 'H', '-', 'T', 'R', 'A', 'C', 'K',
    '4', '-', 'P', 'A', 'R', 'K', '-', 'M', 'A', 'C', '-', 'V', '1', 0,
};

inline void secure_zero(void *ptr, size_t len) noexcept {
    if (!ptr || len == 0) return;
    volatile uint8_t *p = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0u;
}

inline bool constant_time_equal(const uint8_t *a, const uint8_t *b, size_t len) noexcept {
    if (!a || !b) return false;
    volatile uint8_t diff = 0u;
    for (size_t i = 0; i < len; ++i) {
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(a[i] ^ b[i]));
    }
    return diff == 0u;
}

// Minimal zero-dependency FIPS 180-4 SHA-256.
class Sha256 {
public:
    Sha256() noexcept { reset(); }
    ~Sha256() noexcept {
        secure_zero(state_.data(), state_.size() * sizeof(uint32_t));
        secure_zero(buf_.data(), buf_.size());
        bit_len_ = 0;
        buf_len_ = 0;
    }

    void reset() noexcept {
        state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                  0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        bit_len_ = 0;
        buf_len_ = 0;
    }

    bool update(const uint8_t *data, size_t len) noexcept {
        if (len == 0) return true;
        if (!data) return false;
        bit_len_ += static_cast<uint64_t>(len) * 8u;
        size_t pos = 0;
        while (pos < len) {
            const size_t take = std::min(kSha256BlockBytes - buf_len_, len - pos);
            std::memcpy(buf_.data() + buf_len_, data + pos, take);
            buf_len_ += take;
            pos += take;
            if (buf_len_ == kSha256BlockBytes) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        return true;
    }

    std::array<uint8_t, kSha256DigestBytes> final() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < kSha256BlockBytes) buf_[buf_len_++] = 0u;
            compress(buf_.data());
            buf_len_ = 0;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
        for (size_t i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((bit_len_ >> (56u - 8u * i)) & 0xFFu);
        }
        compress(buf_.data());

        std::array<uint8_t, kSha256DigestBytes> digest{};
        for (size_t i = 0; i < 8; ++i) {
            digest[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
            digest[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
            digest[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
            digest[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        secure_zero(state_.data(), state_.size() * sizeof(uint32_t));
        secure_zero(buf_.data(), buf_.size());
        reset();
        return digest;
    }

    static std::array<uint8_t, kSha256DigestBytes> hash(const uint8_t *data, size_t len) noexcept {
        Sha256 ctx;
        (void)ctx.update(data, len);
        return ctx.final();
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[kSha256BlockBytes]) noexcept {
        static constexpr std::array<uint32_t, 64> kK = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
            0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
            0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
            0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
            0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
            0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (size_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
        secure_zero(w, sizeof(w));
    }

    std::array<uint32_t, 8> state_{};
    uint64_t bit_len_ = 0;
    std::array<uint8_t, kSha256BlockBytes> buf_{};
    size_t buf_len_ = 0;
};

// RFC 2104 HMAC-SHA256 with key-block zeroization.
inline bool hmac_sha256(const uint8_t *key, size_t key_len, const uint8_t *msg1, size_t len1,
                        const uint8_t *msg2, size_t len2, const uint8_t *msg3, size_t len3,
                        std::array<uint8_t, kSha256DigestBytes> &out_tag) noexcept {
    if (!key || key_len == 0 || (!msg1 && len1 > 0) || (!msg2 && len2 > 0) || (!msg3 && len3 > 0)) {
        out_tag.fill(0u);
        return false;
    }
    std::array<uint8_t, kSha256BlockBytes> k_block{};
    if (key_len > kSha256BlockBytes) {
        auto hk = Sha256::hash(key, key_len);
        std::memcpy(k_block.data(), hk.data(), hk.size());
        secure_zero(hk.data(), hk.size());
    } else {
        std::memcpy(k_block.data(), key, key_len);
    }

    std::array<uint8_t, kSha256BlockBytes> ipad{};
    std::array<uint8_t, kSha256BlockBytes> opad{};
    for (size_t i = 0; i < kSha256BlockBytes; ++i) {
        ipad[i] = static_cast<uint8_t>(k_block[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(k_block[i] ^ 0x5cu);
    }

    Sha256 inner;
    bool ok = inner.update(ipad.data(), ipad.size()) && inner.update(msg1, len1) &&
              inner.update(msg2, len2) && inner.update(msg3, len3);
    auto inner_digest = inner.final();

    if (ok) {
        Sha256 outer;
        ok = outer.update(opad.data(), opad.size()) &&
             outer.update(inner_digest.data(), inner_digest.size());
        out_tag = outer.final();
    }
    if (!ok) out_tag.fill(0u);

    secure_zero(k_block.data(), k_block.size());
    secure_zero(ipad.data(), ipad.size());
    secure_zero(opad.data(), opad.size());
    secure_zero(inner_digest.data(), inner_digest.size());
    return ok;
}

inline bool hmac_sha256_simple(const uint8_t *key, size_t key_len, const uint8_t *msg,
                               size_t msg_len,
                               std::array<uint8_t, kSha256DigestBytes> &out_tag) noexcept {
    return hmac_sha256(key, key_len, msg, msg_len, nullptr, 0, nullptr, 0, out_tag);
}

// Deterministic 136 B parked-session header. verify_parked_session requires exact
// image length (136 + payload_bytes); callers strip any O_DIRECT block padding first.
// All metadata fields and payload bytes are bound under HMAC-SHA256.
struct ParkedHeader {
    std::array<uint8_t, 8> magic = kParkedMagic;
    uint32_t version = kParkedFormatVersion;
    uint32_t rank_id = 0;
    uint64_t tenant_id = 0;
    uint64_t session_id = 0;
    uint64_t generation = 0;
    ModelDigest model_hash{};
    uint32_t g_page_count = 0;
    uint32_t p_page_count = 0;
    uint32_t pending_token = 0;
    uint32_t reserved = 0;
    uint64_t rng_state = 0;
    uint64_t payload_bytes = 0;
    std::array<uint8_t, kSha256DigestBytes> hmac_tag{};
};

struct ExpectedParkingBinding {
    uint64_t tenant_id = 0;
    uint64_t session_id = 0;
    uint64_t generation = 0;
    ModelDigest model_hash{};
    uint32_t rank_id = 0;
    uint32_t g_page_count = 0;
    uint32_t p_page_count = 0;
};

inline void serialize_parked_header_prefix(const ParkedHeader &h,
                                           std::array<uint8_t, kParkedHeaderPrefixBytes> &out) noexcept {
    std::memcpy(out.data() + 0, h.magic.data(), 8);
    put_u32_le(out.data() + 8, h.version);
    put_u32_le(out.data() + 12, h.rank_id);
    put_u64_le(out.data() + 16, h.tenant_id);
    put_u64_le(out.data() + 24, h.session_id);
    put_u64_le(out.data() + 32, h.generation);
    std::memcpy(out.data() + 40, h.model_hash.bytes.data(), 32);
    put_u32_le(out.data() + 72, h.g_page_count);
    put_u32_le(out.data() + 76, h.p_page_count);
    put_u32_le(out.data() + 80, h.pending_token);
    put_u32_le(out.data() + 84, h.reserved);
    put_u64_le(out.data() + 88, h.rng_state);
    put_u64_le(out.data() + 96, h.payload_bytes);
}

inline ParkedHeader parse_parked_header(const uint8_t *data) noexcept {
    ParkedHeader h;
    std::memcpy(h.magic.data(), data + 0, 8);
    h.version = get_u32_le(data + 8);
    h.rank_id = get_u32_le(data + 12);
    h.tenant_id = get_u64_le(data + 16);
    h.session_id = get_u64_le(data + 24);
    h.generation = get_u64_le(data + 32);
    std::memcpy(h.model_hash.bytes.data(), data + 40, 32);
    h.g_page_count = get_u32_le(data + 72);
    h.p_page_count = get_u32_le(data + 76);
    h.pending_token = get_u32_le(data + 80);
    h.reserved = get_u32_le(data + 84);
    h.rng_state = get_u64_le(data + 88);
    h.payload_bytes = get_u64_le(data + 96);
    std::memcpy(h.hmac_tag.data(), data + kParkedHeaderPrefixBytes, kSha256DigestBytes);
    return h;
}

inline EngineStatus seal_parked_session(const ParkedHeader &in_hdr, const uint8_t *payload,
                                        size_t payload_len, const uint8_t *key, size_t key_len,
                                        std::vector<uint8_t> &out_image) {
    out_image.clear();
    if (!key || key_len == 0 || in_hdr.rank_id >= kWorldSize || in_hdr.reserved != 0u ||
        in_hdr.version != kParkedFormatVersion || in_hdr.magic != kParkedMagic ||
        payload_len > kMaxParkedPayloadBytes || (payload_len > 0 && !payload)) {
        return EngineStatus::Invalid;
    }

    ParkedHeader hdr = in_hdr;
    hdr.payload_bytes = payload_len;
    std::array<uint8_t, kParkedHeaderPrefixBytes> prefix{};
    serialize_parked_header_prefix(hdr, prefix);

    if (!hmac_sha256(key, key_len, kParkedDomainTag.data(), kParkedDomainTag.size(), prefix.data(),
                     prefix.size(), payload, payload_len, hdr.hmac_tag)) {
        return EngineStatus::Invalid;
    }

    out_image.resize(kParkedHeaderBytes + payload_len);
    std::memcpy(out_image.data(), prefix.data(), prefix.size());
    std::memcpy(out_image.data() + kParkedHeaderPrefixBytes, hdr.hmac_tag.data(),
                kSha256DigestBytes);
    if (payload_len > 0) {
        std::memcpy(out_image.data() + kParkedHeaderBytes, payload, payload_len);
    }
    return EngineStatus::Ok;
}

// Fail closed on empty key, corrupt header, cross-tenant, wrong model/rank/page counts,
// stale generation, truncated/extended image, or constant-time HMAC mismatch.
inline EngineStatus verify_parked_session(const uint8_t *image, size_t image_len,
                                          const uint8_t *key, size_t key_len,
                                          const ExpectedParkingBinding &expected,
                                          ParkedHeader &out_hdr,
                                          std::vector<uint8_t> &out_payload) {
    out_hdr = {};
    out_payload.clear();
    if (!image || !key || key_len == 0 || image_len < kParkedHeaderBytes ||
        expected.rank_id >= kWorldSize) {
        return EngineStatus::Protocol;
    }

    const ParkedHeader hdr = parse_parked_header(image);
    if (hdr.magic != kParkedMagic || hdr.version != kParkedFormatVersion || hdr.reserved != 0u ||
        hdr.rank_id >= kWorldSize || hdr.payload_bytes > kMaxParkedPayloadBytes) {
        return EngineStatus::Protocol;
    }
    if (image_len - kParkedHeaderBytes != hdr.payload_bytes) {
        return EngineStatus::Protocol;
    }
    if (hdr.rank_id != expected.rank_id || hdr.tenant_id != expected.tenant_id ||
        hdr.session_id != expected.session_id || hdr.generation != expected.generation ||
        hdr.g_page_count != expected.g_page_count || hdr.p_page_count != expected.p_page_count ||
        !constant_time_equal(hdr.model_hash.bytes.data(), expected.model_hash.bytes.data(), 32u)) {
        return EngineStatus::Protocol;
    }

    const uint8_t *payload = image + kParkedHeaderBytes;
    std::array<uint8_t, kSha256DigestBytes> computed_tag{};
    if (!hmac_sha256(key, key_len, kParkedDomainTag.data(), kParkedDomainTag.size(), image,
                     kParkedHeaderPrefixBytes, payload, static_cast<size_t>(hdr.payload_bytes),
                     computed_tag)) {
        return EngineStatus::Protocol;
    }
    if (!constant_time_equal(computed_tag.data(), hdr.hmac_tag.data(), kSha256DigestBytes)) {
        secure_zero(computed_tag.data(), computed_tag.size());
        return EngineStatus::Protocol;
    }

    out_hdr = hdr;
    if (hdr.payload_bytes > 0) {
        out_payload.assign(payload, payload + hdr.payload_bytes);
    }
    return EngineStatus::Ok;
}

} // namespace halomesh::track4
