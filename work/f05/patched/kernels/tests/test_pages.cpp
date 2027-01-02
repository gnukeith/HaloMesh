#include "bench_check.hpp"
#include "../hip/pages.hpp"

int main() {
    constexpr unsigned stride = 8192;
    vector<unsigned> ids(2 * stride, UINT32_MAX);
    hm_kv_pages p{nullptr, ids.data(), stride, 40000, HM_SOURCE_20};
    for (unsigned r : {0u, 1u}) {
        for (unsigned pos : {0u, 126u, 127u, 128u, 129u, 65534u, 65535u, 65536u, 1048575u}) {
            unsigned physical = 39999 - (pos / 128) * 3 - r;
            ids[r * stride + pos / 128] = physical;
            for (unsigned source = 0; source < 4; ++source) {
                p.source = source;
                unsigned ratio = source == 3 ? 1 : 2;
                hm::PageRow offsets{};
                if (!hm::locate(p, r, pos / ratio, offsets)) fail("missing page");
                size_t base = size_t(physical) * 113920;
                unsigned row = source * 64 + pos % 128 / ratio;
                if (offsets.latent != base + 288 * row || offsets.key != base + 92160 + 68 * row)
                    fail("split row offset");
                if (hm::complete(p, pos) != ((pos + 1) % ratio == 0)) fail("pair boundary");
            }
        }
    }
    hm::PageRow row{};
    if (hm::locate(p, 0, 1048576, row) || hm::locate(p, 0, 512, row)) fail("accepted invalid page");
    vector<uint8_t> pages(4 * 113920, 0xff);
    unsigned table[]{3, 0, 1, 2};
    p = {pages.data(), table, 2, 4, HM_SOURCE_20};
    vector<hm_bf16> x(512), key(128), y(512), out(128);
    uint8_t packed[356];
    for (unsigned i : {127u, 128u, 129u}) {
        for (unsigned r : {0u, 1u}) {
            std::fill(x.begin(), x.end(), ref::bf((i - 126.f) * (r ? -1.f : 1.f)));
            std::fill(key.begin(), key.end(), ref::bf(float(i - 124 + r)));
            ref::kv(x.data(), key.data(), packed, y.data(), out.data());
            size_t base = size_t(table[2 * r + i / 128]) * 113920;
            std::copy_n(packed, 288, pages.data() + base + 288 * (192 + i % 128));
            std::copy_n(packed + 288, 68, pages.data() + base + 92160 + 68 * (192 + i % 128));
            if (!hm::locate(p, r, i, row) ||
                !std::equal(packed + 288, packed + 356, p.data + row.key))
                fail("key round trip");
            for (unsigned d = 0; d < 512; ++d)
                if (hm::latent_value(p.data + row.latent, d) != y[d]) fail("latent round trip");
        }
    }
}
