// y13 phase breakdown: replica of the candidate's phases with per-phase timers.
// The replica is a measurement tool only; the shipped candidate is candidate2_unordered_fast.inc.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace pinned {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "extracted/merge_topk_pinned.inc"
} // namespace pinned

namespace cand2 {
constexpr uint32_t kDspine2Pass1TopK = 1024;
#include "candidate2_unordered_fast.inc"
} // namespace cand2

static uint64_t splitmix(uint64_t &s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static const uint32_t kRangeLo[3] = {0u, 50645u, 101290u};
static const uint32_t kRangeLen = 50645u;

enum Shape { RANDOM, CONCENTRATED, TIES, SORTED };

static void build(std::vector<uint32_t> &ids, std::vector<float> &vals, uint32_t rows, Shape sh,
                  uint64_t seed) {
    const size_t n = size_t(rows) * 1024;
    ids.assign(3 * n, 0u);
    vals.assign(3 * n, 0.f);
    uint64_t s = seed;
    for (unsigned rank = 0; rank < 3u; ++rank)
        for (size_t i = 0; i < n; ++i) {
            ids[size_t(rank) * n + i] = kRangeLo[rank] + uint32_t(splitmix(s) % kRangeLen);
            switch (sh) {
            case RANDOM:
                vals[size_t(rank) * n + i] = float(int32_t(splitmix(s) % 20001u) - 10000) / 1000.f;
                break;
            case CONCENTRATED:
                vals[size_t(rank) * n + i] = 1.0f + float(splitmix(s) % 512u) * 1e-4f;
                break;
            case TIES:
                vals[size_t(rank) * n + i] = 0.5f;
                break;
            case SORTED:
                vals[size_t(rank) * n + i] = 100.f - float(i % 1024u) * 0.01f;
                break;
            }
        }
}

struct Acc {
    double build = 0, hist = 0, split = 0, select = 0, append = 0, emit = 0;
};

static inline double now_ns() {
    return std::chrono::duration<double, std::nano>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int main(int argc, char **argv) {
    const uint32_t rows = argc > 1 ? uint32_t(std::atoi(argv[1])) : 8u;
    const uint32_t iters = argc > 2 ? uint32_t(std::atoi(argv[2])) : 400u;
    const char *names[] = {"random_finite", "concentrated", "adversarial_ties", "sorted_groups"};
    std::printf("shape,rows,build_ns,hist_ns,split_ns,select_ns,append_ns,emit_ns,sum_ns,"
                "measured_cand2_ns,measured_pinned_ns\n");
    for (int sh = 0; sh < 4; ++sh) {
        std::vector<uint32_t> ids;
        std::vector<float> vals;
        build(ids, vals, rows, Shape(sh), 11 + rows + uint64_t(sh) * 100);
        const size_t stride = size_t(rows) * 1024;
        const size_t max_in = 3u * 1024u;
        std::vector<uint64_t> scratch(3 * max_in + 1024);
        uint64_t *K = scratch.data();
        uint64_t *KEEP = K + max_in;
        uint64_t *BND = KEEP + 1024;
        std::vector<uint32_t> oi(size_t(rows) * 1024);
        std::vector<float> ov(size_t(rows) * 1024);
        Acc acc;
        uint32_t hist[2048];
        for (uint32_t it = 0; it < iters; ++it) {
            for (uint32_t r = 0; r < rows; ++r) {
                double t0 = now_ns();
                uint32_t cnt = 0u, high = 0u;
                for (unsigned rank = 0; rank < 3u; ++rank) {
                    const uint32_t *ip = ids.data() + size_t(rank) * stride + size_t(r) * 1024;
                    const float *vp = vals.data() + size_t(rank) * stride + size_t(r) * 1024;
                    const size_t base = size_t(rank) * 1024;
                    for (uint32_t i = 0; i < 1024u; ++i) {
                        uint32_t raw = 0;
                        std::memcpy(&raw, &vp[i], sizeof(raw));
                        const uint32_t id = ip[i];
                        const uint32_t valid =
                            (id != UINT32_MAX) & ((raw & 0x7f800000u) != 0x7f800000u);
                        const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;
                        const uint32_t desc =
                            (raw ^ (0x7fffffffu & (0u - ((raw >> 31) ^ 1u)))) ^ (0u - nz);
                        K[base + i] = (uint64_t(desc) << 32) | (uint64_t(id) << 1) | nz;
                        cnt += valid;
                        high |= valid & (id >> 31);
                    }
                }
                double t1 = now_ns();
                acc.build += t1 - t0;
                const size_t n_valid = cnt;
                const size_t keep = std::min<size_t>(1024, n_valid);
                std::memset(hist, 0, sizeof(hist));
                for (size_t i = 0; i < n_valid; ++i) ++hist[K[i] >> 53];
                size_t accn = 0;
                uint32_t cut_b = 0;
                for (; cut_b < 2048u; ++cut_b) {
                    if (accn + hist[cut_b] >= keep) break;
                    accn += hist[cut_b];
                }
                const uint32_t m = hist[cut_b];
                const size_t need_bnd = keep - accn;
                double t2 = now_ns();
                acc.hist += t2 - t1;
                size_t kc = 0, bc = 0;
                for (size_t i = 0; i < n_valid; ++i) {
                    const uint64_t k = K[i];
                    const uint32_t b = uint32_t(k >> 53);
                    KEEP[kc] = k;
                    kc += (b < cut_b);
                    BND[bc] = k;
                    bc += (b == cut_b);
                }
                double t3 = now_ns();
                acc.split += t3 - t2;
                uint64_t thresh = 0;
                if (need_bnd < m) {
                    std::memcpy(K, BND, size_t(m) * sizeof(uint64_t));
                    std::nth_element(K, K + (need_bnd - 1u), K + m);
                    thresh = K[need_bnd - 1u] & ~1ULL;
                } else {
                    std::memcpy(KEEP + accn, BND, size_t(m) * sizeof(uint64_t));
                }
                double t4 = now_ns();
                acc.select += t4 - t3;
                if (need_bnd < m) {
                    size_t w = accn;
                    for (uint32_t i = 0; i < m; ++i)
                        if ((BND[i] & ~1ULL) < thresh) KEEP[w++] = BND[i];
                    for (uint32_t i = 0; i < m && w < keep; ++i)
                        if ((BND[i] & ~1ULL) == thresh) KEEP[w++] = BND[i];
                }
                double t5 = now_ns();
                acc.append += t5 - t4;
                for (size_t i = 0; i < keep; ++i) {
                    const uint64_t key = KEEP[i];
                    uint32_t id = uint32_t((key >> 1) & 0x7fffffffu);
                    const uint32_t desc = uint32_t(key >> 32);
                    const uint32_t asc = ~desc;
                    const uint32_t cmp = (asc & 0x80000000u) ? (asc ^ 0x80000000u) : ~asc;
                    const uint32_t raw = (key & 1u) ? 0x80000000u : cmp;
                    float v;
                    std::memcpy(&v, &raw, sizeof(v));
                    oi[size_t(r) * 1024 + i] = id;
                    ov[size_t(r) * 1024 + i] = v;
                }
                for (size_t i = keep; i < 1024; ++i) {
                    oi[size_t(r) * 1024 + i] = UINT32_MAX;
                    ov[size_t(r) * 1024 + i] = -INFINITY;
                }
                double t6 = now_ns();
                acc.emit += t6 - t5;
                if (high) std::printf("# unexpected high id\n");
            }
        }
        // measured totals for the same input
        double c2 = 0, pn = 0;
        for (uint32_t it = 0; it < iters; ++it) {
            const double a = now_ns();
            cand2::dspine2_merge_topk_unordered_fast2(ids.data(), vals.data(), rows, 1024, 1024,
                                                      oi.data(), ov.data());
            const double b = now_ns();
            pinned::dspine2_merge_topk(ids.data(), vals.data(), rows, 1024, 1024, oi.data(),
                                       ov.data(), false);
            const double c = now_ns();
            c2 += b - a;
            pn += c - b;
        }
        const double d = double(iters) * rows;
        std::printf("%s,%u,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n", names[sh], rows,
                    acc.build / d, acc.hist / d, acc.split / d, acc.select / d, acc.append / d,
                    acc.emit / d,
                    (acc.build + acc.hist + acc.split + acc.select + acc.append + acc.emit) / d,
                    c2 / iters, pn / iters);
    }
    return 0;
}
