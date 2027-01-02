// D205 minimal boundary regression test for the fused E4M3 mask.
// Exact E4M3 tie at 2^-10 (BF16 0x3A80) under shared peak 256 (0x4380):
// round-to-nearest-even selects E4M3 zero (+0/-0 preserved, inactive), so
// the post-rounding mask must NOT set bit 1 even though the pre-rounding
// value is nonzero. Fails on the mask-before-rounding rival and on wrong
// signed-zero / tie-direction implementations.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "d169_bridge.hpp"
#include "d205_oracle.hpp"

int main() {
    using u8 = std::uint8_t;
    using u16 = std::uint16_t;
    using u32 = std::uint32_t;
    struct Case {
        u16 lane;
        u8 want_code;
        u32 want_dec;
        u32 want_mask;
    };
    const Case cases[] = {
        {0x3A7Fu, 0x00u, 0x00000000u, 0x1u},
        {0x3A80u, 0x00u, 0x00000000u, 0x1u},
        {0x3A81u, 0x01u, 0x3B000000u, 0x3u},
        {0xBA7Fu, 0x80u, 0x80000000u, 0x1u},
        {0xBA80u, 0x80u, 0x80000000u, 0x1u},
        {0xBA81u, 0x81u, 0xBB000000u, 0x3u},
    };
    for (const Case& c : cases) {
        u16 bf[32]{};
        bf[0] = 0x4380u;  // 256 peak -> E8M0 127, inv 1
        bf[1] = c.lane;
        d169::E8M0Scale sc{};
        d169::E4M3 codes[32];
        float dec[32];
        u32 active = 0;
        bool nf = false;
        d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
        d205::OracleGroup og;
        d205::oracle_quantize_group(bf, 2u, og);
        if (sc.code != 127u || codes[0].code != 0x78u ||
            codes[1].code != c.want_code ||
            d169::f32_bits(dec[1]) != c.want_dec ||
            active != c.want_mask || nf || sc.code != og.scale ||
            active != og.active) {
            std::fprintf(stderr,
                         "FAIL boundary lane=0x%04x scale=%u codes=0x%02x,0x%02x "
                         "dec1=0x%08x mask=0x%x nf=%d\n",
                         unsigned(c.lane), unsigned(sc.code),
                         unsigned(codes[0].code), unsigned(codes[1].code),
                         d169::f32_bits(dec[1]), active, int(nf));
            return 1;
        }
    }
    u16 bf[32]{};
    bf[0] = 0x4380u;
    bf[1] = 0x3A80u;
    const u32 rival = d205::rival_mask_pre_e4m3_nonzero(bf, 2u, 127u);
    if (rival != 0x3u) {
        std::fprintf(stderr, "FAIL rival mask expected 0x3 got 0x%x\n", rival);
        return 1;
    }
    std::printf("PASS d205_boundary cases=6 tie_lane=0x3a80 post_mask=0x1 "
                "rival_mask=0x3\n");
    return 0;
}
