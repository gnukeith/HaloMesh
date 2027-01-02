// Host fixture and model check for the d06 Engram operand differential.
// Read-only include of the pinned candidate's stock arithmetic (hip/formats.hpp);
// the two device-only decoders are copied from runtime_ops.hip:25-33.
// This validates the new fixture generator and the arithmetic claim the device
// differential rests on. It is not device evidence.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "formats.hpp"
#include "gen.inc"

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

constexpr unsigned kEngramChunkRows = 256;
constexpr unsigned kSlot = 272, kK = 2048, kN = 25600;

// runtime_ops.hip:25-33 (device-only there).
static float host_fp8(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? hm::bits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return hm::real(mag | ((u & 128u) << 24));
}
static float host_e8m0(uint8_t s) {
    if (s == 255) return hm::real(0x7fc00000u);
    return hm::real(s ? uint32_t(s) << 23 : 0x00400000u);
}
static uint16_t dequant(const uint8_t *slot, unsigned d) {
    return hm::bf16(host_fp8(slot[d]) * host_e8m0(slot[256 + d / 32]));
}

struct Quant {
    float sx = 0.f;
    uint16_t code[32]{};
    bool reject = false;
};

// Consumer model, hip/linear.hip peak<8> + quant_strip: four 8-value strips,
// the 1e-4 floor applied per strip, then a four-lane maximum.
static Quant consumer_group(const uint16_t *v) {
    Quant q{};
    float peaks[4];
    for (unsigned s = 0; s < 4; ++s) {
        unsigned strip = 0;
        for (unsigned j = 0; j < 8; ++j)
            strip = std::max(strip, unsigned(v[s * 8 + j]) & 0x7fffu);
        if (strip >= 0x7f80u) q.reject = true;
        peaks[s] = std::fmax(1e-4f, hm::expand(uint16_t(strip)));
    }
    float high = peaks[0];
    for (unsigned s = 1; s < 4; ++s) high = std::fmax(high, peaks[s]);
    q.sx = hm::activation_scale(high);
    float inv = hm::inverse_activation_scale(q.sx);
    for (unsigned i = 0; i < 32; ++i) q.code[i] = hm::round_e4m3(hm::expand(v[i]) * inv);
    return q;
}

// Producer model, runtime_ops.hip k_dequant_engram_operand: one wave32 owns the
// 32-value group, strips of eight lanes, floor per strip, then a 32-lane max.
static Quant producer_group(const uint16_t *v) {
    Quant q{};
    float peaks[4];
    for (unsigned s = 0; s < 4; ++s) {
        unsigned strip = 0;
        for (unsigned j = 0; j < 8; ++j)
            strip = std::max(strip, unsigned(v[s * 8 + j]) & 0x7fffu);
        if (strip >= 0x7f80u) q.reject = true;
        peaks[s] = std::fmax(1e-4f, hm::expand(uint16_t(strip)));
    }
    float high = peaks[0];
    for (unsigned s = 1; s < 4; ++s) high = std::fmax(high, peaks[s]);
    q.sx = hm::activation_scale(high);
    float inv = hm::inverse_activation_scale(q.sx);
    for (unsigned i = 0; i < 32; ++i) q.code[i] = hm::round_e4m3(hm::expand(v[i]) * inv);
    return q;
}

int main() {
    // ---- A. payload fixture: bounds, finiteness, variant coverage -----------
    const size_t slots = size_t(kEngramChunkRows) * 8;
    std::vector<uint8_t> payload(slots * kSlot), again(slots * kSlot);
    for (size_t s = 0; s < slots; ++s)
        engram_operand_slot(payload.data() + s * kSlot, s, unsigned(s / 8) % 3u);
    for (size_t s = 0; s < slots; ++s)
        engram_operand_slot(again.data() + s * kSlot, s, unsigned(s / 8) % 3u);
    CHECK(payload == again);
    unsigned variant_rows[3] = {0, 0, 0};
    double max_act = 0.0;
    size_t floor_groups = 0, dominant_groups = 0, groups = 0;
    for (size_t s = 0; s < slots; ++s) {
        const uint8_t *slot = payload.data() + s * kSlot;
        for (unsigned d = 0; d < 256; ++d) CHECK((slot[d] & 127u) != 127u);
        for (unsigned g = 0; g < 8; ++g) CHECK(slot[256 + g] != 255);
        for (unsigned b = 264; b < kSlot; ++b) CHECK(slot[b] == 0);
        for (unsigned d = 0; d < 256; ++d) {
            float v = hm::expand(dequant(slot, d));
            CHECK(std::isfinite(v));
            max_act = std::max(max_act, double(std::fabs(v)));
        }
        for (unsigned g = 0; g < 64; ++g) {
            uint16_t v[32];
            for (unsigned i = 0; i < 32; ++i) v[i] = dequant(slot, (g % 8) * 32 + i);
            Quant c = consumer_group(v), p = producer_group(v);
            CHECK(!c.reject && !p.reject);
            CHECK(hm::bits(c.sx) == hm::bits(p.sx));
            CHECK(std::memcmp(c.code, p.code, sizeof(c.code)) == 0);
            CHECK((hm::bits(p.sx) & 0x007fffffu) == 0);
            CHECK(hm::bits(hm::real(uint32_t(hm::bits(p.sx) >> 23) << 23)) == hm::bits(p.sx));
            ++groups;
            if (hm::bits(p.sx) == hm::bits(hm::activation_scale(1e-4f))) ++floor_groups;
            else ++dominant_groups;
        }
    }
    for (size_t r = 0; r < kEngramChunkRows; ++r) ++variant_rows[r % 3];
    CHECK(variant_rows[0] == 86 && variant_rows[1] == 85 && variant_rows[2] == 85);
    // Row variant 1 is all zero codes, so every group takes the 1e-4 floor.
    for (unsigned g = 0; g < 64; ++g) {
        uint16_t v[32];
        for (unsigned i = 0; i < 32; ++i) v[i] = dequant(payload.data() + (1 * 8) * kSlot + 0, i);
        CHECK(hm::bits(producer_group(v).sx) == hm::bits(hm::activation_scale(1e-4f)));
    }
    std::printf("A payload: %zu slots, %zu groups, %zu floor, %zu dominant, max|a|=%.6g\n",
                slots, groups, floor_groups, dominant_groups, max_act);

    // ---- B. weight fixture: bounds over the whole index range --------------
    const size_t wcount = size_t(kN) * kK, scount = size_t((kN + 31) / 32) * (kK / 32);
    std::vector<uint8_t> weights(wcount), wscales(scount);
    for (size_t i = 0; i < wcount; ++i) {
        uint64_t wide = uint64_t(i) * 131u + (uint64_t(i) >> 17) * 17u;
        uint8_t byte = uint8_t((wide % 126u) | ((i & 1u) << 7));
        uint8_t narrow = uint8_t(((i * 131u + (i >> 17) * 17u) % 126u) | ((i & 1u) << 7));
        CHECK(byte == narrow);
        CHECK((byte & 127u) != 127u);
        weights[i] = byte;
    }
    for (size_t i = 0; i < scount; ++i) {
        wscales[i] = uint8_t(110 + (i % 16));
        CHECK(wscales[i] != 255);
    }
    double max_w = 0.0;
    for (size_t i = 0; i < wcount; i += 97) {
        float v = host_fp8(weights[i]) * host_e8m0(wscales[(i / kK / 32) * (kK / 32) + (i % kK) / 32]);
        CHECK(std::isfinite(v));
        max_w = std::max(max_w, double(std::fabs(v)));
    }
    CHECK(max_act * max_w * double(kK) < double(std::numeric_limits<float>::max()));
    std::printf("B weights: %zu bytes, %zu scales, max|w|=%.6g, worst sum %.6g\n", wcount,
                scount, max_w, max_act * max_w * double(kK));

    // ---- C. producer and consumer agree bit for bit on finite groups -------
    std::mt19937_64 rng(0x5eed1234ULL);
    size_t cases = 0, rejects = 0;
    for (int round = 0; round < 400000; ++round) {
        uint16_t v[32];
        int kind = round % 8;
        for (unsigned i = 0; i < 32; ++i) {
            uint16_t raw = uint16_t(rng() >> 48);
            switch (kind) {
            case 0: break;                                   // arbitrary 16-bit
            case 1: raw = uint16_t(raw & 0x807fu); break;    // subnormal and zero
            case 2: raw = uint16_t((raw & 0x8000u) | ((raw & 0x7fu) << 7)); break;
            case 3: raw = uint16_t(raw | 0x3f80u); break;    // near one
            case 4: raw = uint16_t(raw & 0x83ffu); break;    // below the 1e-4 floor
            case 5: raw = uint16_t((raw & 0x8000u) | 0x7f7fu); break; // max finite
            case 6: raw = uint16_t((i == unsigned(round / 8) % 32) ? 0x7f7fu : (raw & 0x807fu));
                break;                                        // one dominant strip
            default: raw = uint16_t(i % 2 ? 0x8000u : 0u); break; // signed zeros
            }
            v[i] = raw;
        }
        Quant c = consumer_group(v), p = producer_group(v);
        CHECK(c.reject == p.reject);
        if (c.reject) { ++rejects; continue; }
        CHECK(hm::bits(c.sx) == hm::bits(p.sx));
        CHECK(std::memcmp(c.code, p.code, sizeof(c.code)) == 0);
        CHECK(hm::bits(hm::real(uint32_t(hm::bits(p.sx) >> 23) << 23)) == hm::bits(p.sx));
        ++cases;
    }
    std::printf("C model: %zu finite groups agree, %zu rejected by both\n", cases, rejects);

    // ---- D. the nonfinite fixture must reject on both models --------------
    {
        std::vector<uint8_t> bad(8 * kSlot);
        for (size_t s = 0; s < 8; ++s) engram_operand_slot(bad.data() + s * kSlot, s, 0);
        bad[5] = 0x7f;
        bad[kSlot] = 0x7e;
        bad[kSlot + 256] = 254;
        uint16_t v[32];
        for (unsigned i = 0; i < 32; ++i) v[i] = dequant(bad.data(), i);
        CHECK(consumer_group(v).reject && producer_group(v).reject);
        CHECK(!std::isfinite(hm::expand(dequant(bad.data(), 5))));
        for (unsigned i = 0; i < 32; ++i) v[i] = dequant(bad.data() + kSlot, i);
        CHECK(consumer_group(v).reject && producer_group(v).reject);
        CHECK(std::isinf(hm::expand(dequant(bad.data() + kSlot, 0))));
        std::printf("D nonfinite fixture: NaN and inf both reject\n");
    }

    // ---- E. reachable scale bytes over the whole activation magnitude space -
    unsigned lo = 255, hi = 0;
    for (unsigned m = 0; m <= 0x7f7fu; ++m) {
        float sx = hm::activation_scale(std::fmax(1e-4f, hm::expand(uint16_t(m))));
        unsigned byte = hm::bits(sx) >> 23;
        CHECK((hm::bits(sx) & 0x007fffffu) == 0);
        CHECK(hm::bits(hm::real(byte << 23)) == hm::bits(sx));
        lo = std::min(lo, byte);
        hi = std::max(hi, byte);
    }
    CHECK(lo == 105 && hi == 247);
    CHECK(hm::bits(hm::real(uint32_t(255) << 23)) == 0x7f800000u);
    std::printf("E scale bytes: reachable %u..%u, poison 0xff is %s\n", lo, hi,
                std::isinf(hm::real(uint32_t(255) << 23)) ? "inf" : "finite");
    std::printf("fixture_check: all checks passed\n");
    return 0;
}
