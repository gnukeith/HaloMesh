// Micro-benchmark: cost of the boundary-bucket selection for different data shapes.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static uint64_t splitmix(uint64_t &s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double now_ns() {
    return std::chrono::duration<double, std::nano>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int main(int argc, char **argv) {
    const uint32_t nbuf = argc > 1 ? uint32_t(std::atoi(argv[1])) : 1u;
    const uint32_t m = 3072;
    const uint32_t need = 1024;
    const char *names[] = {"one_desc(ties)", "512_desc(concentrated)", "3072_distinct_desc"};
    std::printf("shape,m,memcpy_ns,nth_element_ns,per_element_cycles_at_4p5ghz\n");
    for (int sh = 0; sh < 3; ++sh) {
        std::vector<std::vector<uint64_t>> bufs(nbuf, std::vector<uint64_t>(m));
        std::vector<uint64_t> work(m);
        uint64_t s = 12345;
        for (uint32_t b = 0; b < nbuf; ++b)
        for (uint32_t i = 0; i < m; ++i) {
            uint32_t id = uint32_t(splitmix(s) % 50645u);
            uint32_t desc;
            if (sh == 0) desc = 0x407fffffu;
            else if (sh == 1) desc = 0x407fffffu - uint32_t(splitmix(s) % 512u) * 137u;
            else desc = 0x40000000u + uint32_t(splitmix(s) % 1000000u);
            bufs[b][i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1);
        }
        double tcopy = 0, tnth = 0;
        const uint32_t iters = 2000;
        uint64_t sink = 0;
        for (uint32_t it = 0; it < iters; ++it) {
            const std::vector<uint64_t> &src = bufs[it % nbuf];
            const double a = now_ns();
            std::memcpy(work.data(), src.data(), m * sizeof(uint64_t));
            const double b = now_ns();
            std::nth_element(work.begin(), work.begin() + (need - 1u), work.end());
            const double c = now_ns();
            tcopy += b - a;
            tnth += c - b;
            sink += work[need - 1u];
        }
        std::printf("%s,nbuf=%u,%u,%.1f,%.1f,%.2f\n", names[sh], nbuf, m, tcopy / iters, tnth / iters,
                    (tnth / iters) / m * 4.5);
        if (sink == 1) std::printf("#\n");
    }
    return 0;
}
