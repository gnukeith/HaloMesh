// Differential against the supplied reference headers, not against a reading of
// them. Prints one case per line; keycheck.py re-derives every line from the
// Python models in selector.py and guard.py and fails on any mismatch.
#include "pages.hpp"
#include "selection.hpp"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace hm;

static unsigned bits_of(float x) {
    unsigned u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}
static float float_of(unsigned u) {
    float x;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

int main() {
    // 4096 scores: exactly representable eighths, then the special values.
    std::vector<float> x(4096);
    for (unsigned j = 0; j < 4088; ++j) x[j] = float(int(j) - 2044) / 8.0f;
    const unsigned special[] = {0x00000000u, 0x80000000u, 0x7fc00000u, 0x7f800000u,
                                0xff800000u, 0x00000001u, 0x80000001u, 0x7f7fffffu};
    for (unsigned j = 0; j < 8; ++j) x[4088 + j] = float_of(special[j]);
    for (unsigned j = 0; j < 4096; ++j) std::printf("ARR %u %08x\n", j, bits_of(x[j]));

    for (unsigned j = 0; j < 4096; ++j) std::printf("SK %08x %08x\n", bits_of(x[j]),
                                                   score_key(x[j]));
    // A wider sweep of raw patterns, including every exponent boundary.
    for (unsigned u = 0; u < 0x7f800000u; u += 0x0007ffffu)
        std::printf("SK %08x %08x\n", u | 0x80000000u, score_key(float_of(u | 0x80000000u)));
    for (unsigned u = 0x7f800000u; u != 0; u += 0x001fffffu)
        std::printf("SK %08x %08x\n", u, score_key(float_of(u)));

    for (unsigned len : {0u, 1u, 7u, 8u, 9u, 63u, 64u, 65u, 511u, 512u, 513u, 4088u, 4096u})
        for (unsigned i = 0; i < 512; ++i)
            std::printf("BK %u %u %08x\n", i, len, block_key(x.data(), i, len));

    for (unsigned len : {0u, 1u, 8u, 9u, 512u, 4096u})
        for (unsigned block : {0u, 1u, 63u, 64u, 511u, 4095u})
            for (unsigned high : {0u, 1u, 0x80000000u, 0xfffffffeu})
                std::printf("EK %08x %u %u %08x\n", high, block, len,
                            emitted_key(high, block, len));

    for (unsigned low : {0u, 1u, 0x80000000u, 0xff0000ffu})
        for (unsigned need : {0u, 1u, 7u, 4096u})
            for (unsigned count : {0u, 1u, 7u, 4096u}) {
                Cutoff c = select_bin(low, need, count);
                std::printf("SB %08x %u %u %08x %u\n", low, need, count, c.key, c.rank);
            }

    for (unsigned key : {0u, 1u, 0x80000000u, 0xdeadbeefu})
        for (unsigned prefix : {0u, 0x12000000u})
            for (unsigned shift : {0u, 8u, 16u, 24u})
                std::printf("MT %08x %08x %u %d\n", key, prefix, shift,
                            matches(key, prefix, shift));

    for (unsigned count : {0u, 1u, 0x00010000u, 0x00020005u, 0xffff0001u})
        for (unsigned rank : {0u, 1u, 512u, 65536u})
            std::printf("KB %08x %u %u\n", count, rank, kept_before(count, rank));

    for (unsigned above : {0u, 1u, 511u})
        for (unsigned tied : {0u, 1u, 513u, 65535u})
            for (unsigned rank : {0u, 1u, 512u})
                std::printf("WW %u %u %u %08x\n", above, tied, rank,
                            wave_winners(above, tied, rank));

    for (unsigned key : {0u, 1u, 0x80000000u})
        for (unsigned cutoff : {0u, 1u, 0x80000000u})
            std::printf("WC %08x %08x %08x\n", key, cutoff, winner_count(key, cutoff));

    const unsigned blocks[8] = {0u, 3u, 17u, 129u, 1024u, 65535u, 131071u, UINT32_MAX};
    for (unsigned j = 0; j < 8; ++j) std::printf("BL %u %u\n", j, blocks[j]);
    for (unsigned i = 0; i < 64; ++i)
        std::printf("PO %u %u\n", i, position(blocks, i));
    std::printf("PO 0 %u\n", position(nullptr, 0));

    for (unsigned n : {1u, 511u, 512u, 513u, 4096u, 16384u, 16385u, 131072u, 204823u})
        for (int compact : {0, 1})
            std::printf("SW %u %d %u\n", n, compact, score_width(n, compact));

    for (unsigned m : {1u, 2u, 9u, 16u})
        for (unsigned n : {40960u, 40961u, 131072u, 131073u, 204823u})
            std::printf("SS %u %u %d\n", m, n, shortlist_selection(m, n));

    // Page mapping: three sources, a permuted table, a short table and a
    // page index past page_count.
    const unsigned table[6] = {3u, 0u, 4u, 1u, 2u, 9u};
    for (unsigned j = 0; j < 6; ++j) std::printf("TB %u %u\n", j, table[j]);
    for (unsigned source : {0u, 3u})
        for (unsigned stride : {1u, 2u, 5u, 6u})
            for (unsigned page_count : {1u, 5u, 10u})
                for (unsigned r : {0u, 1u, 2u})
                    for (unsigned group : {0u, 1u, 63u, 64u, 127u, 128u, 255u, 256u, 319u}) {
                        hm_kv_pages p{nullptr, table, stride, page_count, source};
                        PageRow row{};
                        if (locate(p, r, group, row))
                            std::printf("LO %u %u %u %u %u %u %zu %zu\n", source, stride,
                                        page_count, r, group, 1u, row.latent, row.key);
                        else
                            std::printf("LO %u %u %u %u %u %u 0 0\n", source, stride,
                                        page_count, r, group, 0u);
                    }
    for (unsigned source : {0u, 1u, 3u})
        for (unsigned pos : {0u, 1u, 2u, 127u, 128u, 1048575u, 1048576u})
            std::printf("CM %u %u %d\n", source, pos, complete(hm_kv_pages{nullptr, table, 6, 5, source}, pos));
    for (unsigned source : {0u, 3u})
        std::printf("RT %u %u\n", source, ratio(hm_kv_pages{nullptr, table, 6, 5, source}));
    std::printf("VP %d\n", valid_pages(hm_kv_pages{nullptr, table, 6, 5, 0}));
    return 0;
}
