#include "grouped.hpp"
#include <vector>
#include <cstdio>
int main() {
    hm::ExpertTile t[5];
    // 3 tiles expert 0, 1 tile expert 1, 1 tile expert 2
    unsigned off[6] = {0, 48, 64, 80, 80, 80};
    unsigned at = 0;
    for (unsigned e = 0; e < 3; ++e) {
        unsigned n = (off[e + 1] - off[e] + 15) / 16, first = at;
        for (unsigned k = 0; k < n; ++k) {
            auto x = hm::expert_tile(e, off[e] + 16 * k, off[e + 1], 16);
            x.head = hm::chain_head(first, k, 2);
            t[at++] = x;
        }
    }
    if (at != 5) return 1;
    unsigned heads = 0;
    for (unsigned i = 0; i < at; ++i)
        if (t[i].head == i) {
            ++heads;
            unsigned len = hm::chain_length(t, at, i, 2);
            if (!len || i + len > at) return 2;
        }
    std::printf("host_smoke ok tiles=%u heads=%u sizeof=%zu\n", at, heads, sizeof(hm::ExpertTile));
    return 0;
}
