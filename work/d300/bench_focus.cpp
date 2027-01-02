#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <vector>

constexpr int kDspine2Block = 8;
constexpr uint32_t kDspine2Pass1TopK = 1024;

namespace v8 {
#include "v8.inc"
}
namespace y22 {
#include "y22.inc"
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
static void call_y22(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t k,
                     uint32_t out, uint32_t *oids, float *ovals, bool ordered, uint32_t depth) {
    y22::dspine2_merge_topk(ids, vals, rows, k, out, oids, ovals, ordered, depth);
}
static void call_cand(const uint32_t *ids, const float *vals, uint32_t rows, uint32_t k,
                      uint32_t out, uint32_t *oids, float *ovals, bool ordered, uint32_t depth) {
    cand::dspine2_merge_topk(ids, vals, rows, k, out, oids, ovals, ordered, depth);
}

struct Arm {
    const char *name;
    Fn fn;
};

static void run_group(const char *mode, uint32_t bs, uint32_t k, uint32_t depth, int pat,
                      uint32_t rows, bool ordered, uint32_t reps, int pairs, bool with_v8,
                      const std::vector<uint32_t> &ids, const std::vector<float> &vals) {
    const uint32_t out_k = k;
    const size_t out_n = size_t(rows) * out_k;
    const size_t in_bytes_u = ids.size() * 4;
    std::vector<uint32_t> exp_ids(out_n, 0xDEADBEEFu);
    std::vector<float> exp_vals(out_n, fp(0xDEADBEEFu));
    call_y22(ids.data(), vals.data(), rows, k, out_k, exp_ids.data(), exp_vals.data(), ordered,
             depth);
    Arm arms[3] = {{"y22", call_y22}, {"cand", call_cand}, {"v8", call_v8}};
    int n_arms = with_v8 ? 3 : 2;
    std::vector<uint32_t> out_ids[3];
    std::vector<float> out_vals[3];
    for (int a = 0; a < n_arms; ++a) {
        out_ids[a].assign(out_n, 0xDEADBEEFu);
        out_vals[a].assign(out_n, fp(0xDEADBEEFu));
    }
    std::vector<uint32_t> work_ids(ids.size());
    std::vector<float> work_vals(vals.size());
    for (int a = 0; a < n_arms; ++a)
        for (int w = 0; w < 16; ++w) {
            arms[a].fn(ids.data(), vals.data(), rows, k, out_k, out_ids[a].data(),
                       out_vals[a].data(), ordered, depth);
            if (std::memcmp(out_ids[a].data(), exp_ids.data(), out_n * 4) != 0 ||
                std::memcmp(out_vals[a].data(), exp_vals.data(), out_n * 4) != 0) {
                std::fprintf(stderr, "VERIFY FAIL warmup %s bs=%u k=%u d=%u p=%d arm=%s\n", mode,
                             bs, k, depth, pat, arms[a].name);
                std::exit(3);
            }
        }
    for (int j = 0; j < pairs; ++j) {
        double direct[3], full[3];
        for (int s = 0; s < n_arms; ++s) {
            const int a = (j + s) % n_arms;
            Fn fn = arms[a].fn;
            uint32_t *oi = out_ids[a].data();
            float *ov = out_vals[a].data();
            uint64_t t0 = now_ns();
            for (uint32_t r = 0; r < reps; ++r)
                fn(ids.data(), vals.data(), rows, k, out_k, oi, ov, ordered, depth);
            uint64_t t1 = now_ns();
            if (std::memcmp(oi, exp_ids.data(), out_n * 4) != 0 ||
                std::memcmp(ov, exp_vals.data(), out_n * 4) != 0) {
                std::fprintf(stderr, "VERIFY FAIL direct %s bs=%u k=%u d=%u p=%d arm=%s\n", mode,
                             bs, k, depth, pat, arms[a].name);
                std::exit(4);
            }
            direct[a] = double(t1 - t0) / reps / 1000.0;
            uint64_t t2 = now_ns();
            for (uint32_t r = 0; r < reps; ++r) {
                std::memcpy(work_ids.data(), ids.data(), in_bytes_u);
                std::memcpy(work_vals.data(), vals.data(), in_bytes_u);
                fn(work_ids.data(), work_vals.data(), rows, k, out_k, oi, ov, ordered, depth);
                if (std::memcmp(oi, exp_ids.data(), out_n * 4) != 0 ||
                    std::memcmp(ov, exp_vals.data(), out_n * 4) != 0) {
                    std::fprintf(stderr, "VERIFY FAIL full %s bs=%u k=%u d=%u p=%d arm=%s\n", mode,
                                 bs, k, depth, pat, arms[a].name);
                    std::exit(5);
                }
            }
            uint64_t t3 = now_ns();
            full[a] = double(t3 - t2) / reps / 1000.0;
        }
        for (int a = 0; a < n_arms; ++a)
            std::printf("%s,%u,%u,%u,%d,%u,%d,%s,%.9f,%.9f\n", mode, bs, k, depth, pat, rows, j,
                        arms[a].name, direct[a], full[a]);
    }
}

static void gen_ordered16(std::vector<uint32_t> &ids, std::vector<float> &vals, uint32_t rows,
                          int pat) {
    const size_t n = size_t(rows) * 16u;
    ids.resize(3 * n);
    vals.resize(3 * n);
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t(rows) << 32) ^ (uint64_t(pat) << 8);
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
            if (i == 0) { id = UINT32_MAX; v = -INFINITY; }
            else if (i == 1) { v = NAN; }
            else if (i == 2) { v = INFINITY; }
        } else if (pat == 3) {
            if (i == 0) v = fp(1u);
            else if (i == 1) v = fp(0x807fffffu);
        } else if (pat == 4) {
            if (r % 8u == 7u && i == 0) id = 0x80000001u;
            else if (r % 8u == 7u && i == 1) v = fp(1u);
        } else if (pat == 5) {
            if (r == 0 && rk == 1 && i == 8) id = 0x80000001u;
        } else if (pat == 6) {
            if (r == rows / 2u && rk == 1 && i == 8) v = fp(1u);
        } else if (pat == 7) {
            if (r == rows - 1u && rk == 2 && i == 15) v = fp(1u);
        } else if (pat == 8) {
            if (i == 8 && rk == 0) id = 0x80000001u;
        } else if (pat == 9) {
            if (i == 15 && rk == 2) v = fp(1u);
        } else if (pat == 10) {
            if (r == 0 && rk == 2 && i == 15) id = 0x80000001u;
        }
        ids[q] = id;
        vals[q] = v;
    }
}

static void gen_recheck(std::vector<uint32_t> &ids, std::vector<float> &vals, uint32_t bs,
                        uint32_t k, uint32_t d, uint32_t p) {
    const uint32_t rows = bs * (k == 16 ? 7u : 8u);
    const uint32_t n = rows * k;
    ids.resize(3u * n);
    vals.resize(3u * n);
    unsigned seed = 6151;
    for (uint32_t i = 0; i < 3u * n; ++i) {
        seed = 1664525u * seed + 1013904223u;
        ids[i] = (i / n) * 43104u + i % k;
        vals[i] = float((seed >> 8) % 10000u) * 0.001f;
        if (p == 1) vals[i] = 1.f;
        if (p == 2 && i % k == 0) { ids[i] = UINT32_MAX; vals[i] = -INFINITY; }
        if (p == 3 && i % k == 0) vals[i] = fp(1u);
        if (p == 4 && (i / k) % 8 == 7 && i % k == 0) vals[i] = fp(1u);
    }
    (void)d;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const char *mode = argv[1];
    const int pairs = std::atoi(argv[2]);
    if (pairs < 5 || pairs > 256) return 2;
    std::vector<uint32_t> ids;
    std::vector<float> vals;
    std::printf("mode,bs,k,depth,pat,rows,j,arm,direct_us,full_us\n");
    if (!std::strcmp(mode, "ordered16")) {
        for (uint32_t bs = 1; bs <= 8; ++bs) {
            const uint32_t rows = bs * 7u;
            for (int pat = 0; pat <= 10; ++pat) {
                gen_ordered16(ids, vals, rows, pat);
                const uint32_t reps = (1500u / bs) + 1u;
                run_group(mode, bs, 16, 8, pat, rows, true, reps, pairs, false, ids, vals);
            }
        }
    } else if (!std::strcmp(mode, "recheck")) {
        struct Shape { uint32_t slots, k, depth, pattern; };
        for (auto [bs, k, d, p] : {Shape{1, 16, 8, 0}, Shape{8, 16, 8, 0},
                                   Shape{1, 1024, 1, 0}, Shape{1, 1024, 8, 0},
                                   Shape{8, 1024, 2, 0}, Shape{8, 1024, 7, 0},
                                   Shape{8, 1024, 8, 0}, Shape{16, 1024, 8, 0},
                                   Shape{8, 1024, 8, 1}, Shape{8, 1024, 8, 2},
                                   Shape{8, 1024, 8, 3}, Shape{8, 1024, 8, 4}}) {
            const uint32_t rows = bs * (k == 16 ? 7u : 8u);
            gen_recheck(ids, vals, bs, k, d, p);
            const uint32_t reps = (k == 16 ? 1500u : 12u) / bs + 1u;
            run_group(mode, bs, k, d, int(p), rows, k == 16, reps, pairs, false, ids, vals);
        }
    } else {
        return 2;
    }
    return 0;
}
