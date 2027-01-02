#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <strings.h>
#include <vector>

constexpr int kDspine2Block = 8;
constexpr uint32_t kDspine2Pass1TopK = 1024;

namespace cand {
#include "cand.inc"
}
namespace nowipe {
#define explicit_bzero(p, n) ((void)0)
#include "cand.inc"
#undef explicit_bzero
}
namespace novalid {
#include "novalid.inc"
}

static float fp(uint32_t u) {
    float v = 0.f;
    std::memcpy(&v, &u, 4);
    return v;
}
static uint64_t now_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) std::abort();
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}
using Fn = void (*)(const uint32_t *, const float *, uint32_t, uint32_t *, float *, uint32_t);
static void call_cand(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t *oi,
                      float *ov, uint32_t depth) {
    cand::dspine2_merge_topk(ids, vals, rows, 16u, 16u, oi, ov, true, depth);
}
static void call_nowipe(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t *oi,
                        float *ov, uint32_t depth) {
    nowipe::dspine2_merge_topk(ids, vals, rows, 16u, 16u, oi, ov, true, depth);
}
static void call_novalid(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t *oi,
                         float *ov, uint32_t depth) {
    novalid::dspine2_merge_topk(ids, vals, rows, 16u, 16u, oi, ov, true, depth);
}

struct Arm {
    const char *name;
    Fn fn;
};

static void generate(std::vector<uint32_t> &ids, std::vector<float> &vals, uint32_t rows) {
    const size_t n = size_t(rows) * 16u;
    ids.resize(3 * n);
    vals.resize(3 * n);
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t(rows) << 32);
    for (size_t q = 0; q < 3 * n; ++q) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        uint64_t u = seed * 0x2545F4914F6CDD1DULL;
        const unsigned rk = unsigned(q / n);
        ids[q] = uint32_t(u % 43104u) + rk * 43104u;
        float v = float(int((u >> 17) % 20001u) - 10000) * 0.001f;
        vals[q] = v == 0.f ? 0.001f : v;
    }
}

int main(int argc, char **argv) {
    const int pairs = argc > 1 ? std::atoi(argv[1]) : 48;
    const Arm arms[] = {{"cand", call_cand}, {"nowipe", call_nowipe}, {"novalid", call_novalid}};
    std::printf("bs,rows,j,arm,upd_ns\n");
    for (uint32_t bs : {1u, 8u}) {
        const uint32_t rows = bs * 7u;
        std::vector<uint32_t> ids;
        std::vector<float> vals;
        generate(ids, vals, rows);
        const size_t out_n = size_t(rows) * 16u;
        std::vector<uint32_t> exp_ids(out_n);
        std::vector<float> exp_vals(out_n);
        call_cand(ids.data(), vals.data(), rows, exp_ids.data(), exp_vals.data(), 8u);
        std::vector<uint32_t> oi[3];
        std::vector<float> ov[3];
        for (int a = 0; a < 3; ++a) {
            oi[a].assign(out_n, 0xDEADBEEFu);
            ov[a].assign(out_n, fp(0xDEADBEEFu));
        }
        const unsigned reps = (15000u / bs) + 1u;
        for (int a = 0; a < 3; ++a) {
            for (int w = 0; w < 8; ++w) {
                arms[a].fn(ids.data(), vals.data(), rows, oi[a].data(), ov[a].data(), 8u);
                if (std::memcmp(oi[a].data(), exp_ids.data(), out_n * 4) != 0) return 3;
            }
        }
        for (int j = 0; j < pairs; ++j) {
            double t[3];
            for (int s = 0; s < 3; ++s) {
                const int a = (j + s) % 3;
                uint64_t t0 = now_ns();
                for (unsigned r = 0; r < reps; ++r)
                    arms[a].fn(ids.data(), vals.data(), rows, oi[a].data(), ov[a].data(), 8u);
                uint64_t t1 = now_ns();
                if (std::memcmp(oi[a].data(), exp_ids.data(), out_n * 4) != 0 ||
                    std::memcmp(ov[a].data(), exp_vals.data(), out_n * 4) != 0)
                    return 4;
                t[a] = double(t1 - t0) / reps;
            }
            for (int a = 0; a < 3; ++a)
                std::printf("%u,%u,%d,%s,%.6f\n", bs, rows, j, arms[a].name, t[a]);
        }
    }
    return 0;
}
