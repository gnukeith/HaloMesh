#include <algorithm>
#include <bit>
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

namespace v8 {
#include "v8.inc"
}
namespace y21 {
#include "y21.inc"
}
namespace cand {
#include "cand.inc"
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

using Fn = void (*)(const uint32_t *, const float *, uint32_t, uint32_t, uint32_t, uint32_t *,
                    float *, bool, uint32_t);
static void call_v8(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t, uint32_t,
                    uint32_t *oids, float *ovals, bool ordered, uint32_t) {
    v8::dspine2_merge_topk(ids, vals, rows, 16u, 16u, oids, ovals, ordered);
}
static void call_y21(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t k,
                     uint32_t out, uint32_t *oids, float *ovals, bool ordered, uint32_t depth) {
    y21::dspine2_merge_topk(ids, vals, rows, k, out, oids, ovals, ordered, depth);
}
static void call_cand(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t k,
                      uint32_t out, uint32_t *oids, float *ovals, bool ordered, uint32_t depth) {
    cand::dspine2_merge_topk(ids, vals, rows, k, out, oids, ovals, ordered, depth);
}

struct Arm {
    const char *name;
    Fn fn;
};

static void generate(std::vector<uint32_t> &ids, std::vector<float> &vals, uint32_t rows,
                     unsigned pat) {
    const size_t n = size_t(rows) * 16u;
    ids.resize(3 * n);
    vals.resize(3 * n);
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t(rows) << 32) ^ (pat << 8);
    for (size_t q = 0; q < 3 * n; ++q) {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        uint64_t u = seed * 0x2545F4914F6CDD1DULL;
        const unsigned rk = unsigned(q / n);
        const uint32_t r = uint32_t((q % n) / 16u);
        const uint32_t i = uint32_t(q % 16u);
        uint32_t id = uint32_t(u % 43104u) + rk * 43104u;
        float v = float(int((u >> 17) % 20001u) - 10000) * 0.001f;
        if (v == 0.f) v = 0.001f;
        if (pat == 1) {
            id = uint32_t((i + r * 3u + rk * 5u) % 19u);
            const uint32_t m = (i + rk + r) % 5u;
            v = (m == 0) ? 1.0f : (m == 1) ? 0.0f : (m == 2) ? -0.0f : (m == 3) ? -2.5f : 0.5f;
        } else if (pat == 2) {
            if (i == 0) {
                id = UINT32_MAX;
                v = -INFINITY;
            } else if (i == 1) {
                v = NAN;
            } else if (i == 2) {
                v = INFINITY;
            }
        } else if (pat == 3) {
            if (i == 0) {
                v = fp(1u);
            } else if (i == 1) {
                v = fp(0x807fffffu);
            }
        } else if (pat == 4) {
            if (r % 8u == 7u && i == 0) {
                id = 0x80000001u;
            } else if (r % 8u == 7u && i == 1) {
                v = fp(1u);
            }
        } else if (pat == 5) {
            if (r == rows / 2 && i < 4) {
                id = UINT32_MAX;
                v = -INFINITY;
            }
        }
        ids[q] = id;
        vals[q] = v;
    }
}

int main(int argc, char **argv) {
    const int pairs = argc > 1 ? std::atoi(argv[1]) : 32;
    const int pat_limit = argc > 2 ? std::atoi(argv[2]) : 5;
    if (pairs < 5 || pairs > 256 || pat_limit < 1 || pat_limit > 6) return 2;
    const Arm arms[3] = {{"v8", call_v8}, {"y21", call_y21}, {"cand", call_cand}};
    std::printf("bs,rows,pat,j,arm,direct_us,full_us\n");
    for (uint32_t bs = 1; bs <= 8; ++bs) {
        const uint32_t rows = bs * 7u;
        for (int pat = 0; pat < pat_limit; ++pat) {
            std::vector<uint32_t> tmpl_ids;
            std::vector<float> tmpl_vals;
            generate(tmpl_ids, tmpl_vals, rows, unsigned(pat));
            const size_t in_bytes_u = tmpl_ids.size() * 4;
            const size_t out_elems = size_t(rows) * 16u;
            std::vector<uint32_t> exp_ids(out_elems);
            std::vector<float> exp_vals(out_elems);
            call_v8(tmpl_ids.data(), tmpl_vals.data(), rows, 16u, 16u, exp_ids.data(),
                    exp_vals.data(), true, 8u);
            std::vector<uint32_t> out_ids[3];
            for (auto &v : out_ids) v.assign(out_elems, 0xDEADBEEFu);
            std::vector<float> out_vals[3];
            for (auto &v : out_vals) v.assign(out_elems, fp(0xDEADBEEFu));
            std::vector<uint32_t> work_ids(tmpl_ids.size());
            std::vector<float> work_vals(tmpl_vals.size());
            const unsigned reps = (1500u / bs) + 1u;
            // Disclosed warmup before the paired blocks.
            for (int a = 0; a < 3; ++a) {
                for (int w = 0; w < 16; ++w) {
                    arms[a].fn(tmpl_ids.data(), tmpl_vals.data(), rows, 16u, 16u,
                               out_ids[a].data(), out_vals[a].data(), true, 8u);
                    if (std::memcmp(out_ids[a].data(), exp_ids.data(), out_elems * 4) != 0 ||
                        std::memcmp(out_vals[a].data(), exp_vals.data(), out_elems * 4) != 0)
                        return 3;
                }
            }
            for (int j = 0; j < pairs; ++j) {
                double direct[3], full[3];
                for (int s = 0; s < 3; ++s) {
                    const int a = (j + s) % 3;
                    Fn fn = arms[a].fn;
                    uint32_t *oi = out_ids[a].data();
                    float *ov = out_vals[a].data();
                    uint64_t t0 = now_ns();
                    for (unsigned r = 0; r < reps; ++r)
                        fn(tmpl_ids.data(), tmpl_vals.data(), rows, 16u, 16u, oi, ov, true, 8u);
                    uint64_t t1 = now_ns();
                    if (std::memcmp(oi, exp_ids.data(), out_elems * 4) != 0 ||
                        std::memcmp(ov, exp_vals.data(), out_elems * 4) != 0)
                        return 4;
                    direct[a] = double(t1 - t0) / reps / 1000.0;

                    uint64_t t2 = now_ns();
                    for (unsigned r = 0; r < reps; ++r) {
                        std::memcpy(work_ids.data(), tmpl_ids.data(), in_bytes_u);
                        std::memcpy(work_vals.data(), tmpl_vals.data(), in_bytes_u);
                        fn(work_ids.data(), work_vals.data(), rows, 16u, 16u, oi, ov, true, 8u);
                        if (std::memcmp(oi, exp_ids.data(), out_elems * 4) != 0 ||
                            std::memcmp(ov, exp_vals.data(), out_elems * 4) != 0)
                            return 5;
                    }
                    uint64_t t3 = now_ns();
                    full[a] = double(t3 - t2) / reps / 1000.0;
                }
                for (int a = 0; a < 3; ++a)
                    std::printf("%u,%u,%d,%d,%s,%.9f,%.9f\n", bs, rows, pat, j, arms[a].name,
                                direct[a], full[a]);
            }
        }
    }
    return 0;
}
