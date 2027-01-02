// MC6 host control for the device-side row address select.
//
// Compiles the real hip/pages.hpp and checks that attention_row<false> is
// the original single-base address and that attention_row<true> splits at
// exactly kv_split with no overlap, no out-of-range read and no drift at the
// boundary. A shifted boundary must be detected.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "pages.hpp"

int main() {
    const uint32_t kDim = 512, split = 164000, slots = 229281, overflow = slots - split;
    std::vector<hm_bf16> low(size_t(split) * kDim, 0), hi(size_t(overflow) * kDim, 0);
    const hm_bf16 *cache = low.data(), *kv_hi = hi.data();
    int failures = 0;

    // Split == false must be the untouched single-base address.
    for (int k = 0; k < 4096; ++k)
        if (hm::attention_row<false>(cache, kv_hi, split, k) != cache + size_t(k) * 512) {
            std::printf("FAIL single-base address drifted at k=%d\n", k);
            ++failures;
            break;
        }
    if (hm::attention_row<false>(cache, nullptr, 0, 7) != cache + size_t(7) * 512) {
        std::printf("FAIL single-base address depends on the split arguments\n");
        ++failures;
    }

    // Split == true, boundary and interior.
    const int probes[] = {0, 1, int(split) - 2, int(split) - 1, int(split), int(split) + 1,
                          int(slots) - 1};
    for (int k : probes) {
        const hm_bf16 *got = hm::attention_row<true>(cache, kv_hi, split, k);
        const hm_bf16 *want = k < int(split) ? cache + size_t(k) * 512
                                             : kv_hi + size_t(k - int(split)) * 512;
        if (got != want) {
            std::printf("FAIL split address wrong at k=%d\n", k);
            ++failures;
        }
        const bool in_low = got >= low.data() && got < low.data() + low.size();
        const bool in_hi = got >= hi.data() && got < hi.data() + hi.size();
        if (in_low == in_hi) {
            std::printf("FAIL address is not in exactly one region at k=%d\n", k);
            ++failures;
        }
    }
    // Every reachable slot resolves inside exactly one region, with the exact
    // address. hm_sparse_mla_split rejects a null kv_hi before any launch, so
    // attention_row<true> never observes a null overflow base.
    for (uint32_t k = 0; k < slots; ++k) {
        const hm_bf16 *got = hm::attention_row<true>(cache, kv_hi, split, int(k));
        const hm_bf16 *want = k < split ? cache + size_t(k) * 512
                                        : kv_hi + size_t(k - split) * 512;
        const bool in_low = got >= low.data() && got < low.data() + low.size();
        const bool in_hi = got >= hi.data() && got < hi.data() + hi.size();
        if (got != want || in_low == in_hi) {
            std::printf("FAIL exhaustive address scan at k=%u\n", k);
            ++failures;
            break;
        }
    }
    // Negative control: a boundary one slot too high must resolve the first
    // overflow row into the low bank.
    const hm_bf16 *shifted = hm::attention_row<true>(cache, kv_hi, split + 1, int(split));
    if (shifted != cache + size_t(split) * 512) {
        std::printf("FAIL negative control did not shift\n");
        ++failures;
    }
    std::printf("row address control %s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
