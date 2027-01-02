// X04: hard resource and traffic multipliers for removing the v8 MoE W13->W2
// intermediate barrier. Pure arithmetic on the v8 geometry. No measurement, no
// hardware, no weights. Every number is a *logical* byte count or launch/grid
// count derived from source constants; none of it is a speed.
//
// Sources: runtime_internal.hpp:50,236 (kHidden 5120, kMoeInter 2304,
// kMoeGroupedMaxRows), loader.cpp:609-640 (rank-local intermediate 768),
// forward.cpp:1500-1622 (family selection), linear.hip:2409-2504 (launch_dedup),
// linear.hip:1339-1413 (launch_moe<true>), linear.hip:1860-1918 (launch_grouped),
// linear.hip:2094-2247 (dedup_rows / dedup_long lane maps),
// halomesh_kernels.h:66 (HM_GROUP_BYTES = 68), grouped.hpp:97-100.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr unsigned K_HIDDEN = 5120;
constexpr unsigned LOCAL_INTER = 768;
constexpr unsigned EXPERTS = 384;
constexpr unsigned TOPK = 6;
constexpr unsigned KG = K_HIDDEN / 32;      // 160
constexpr unsigned HG = LOCAL_INTER / 32;   // 24
constexpr unsigned GROUP_BYTES = 68;
constexpr unsigned GROUPED_MIN = 65;
constexpr unsigned DEDUP_CHUNK = 64;
constexpr unsigned WGPS = 20;               // tests/test_v16.cpp:140 uses 20

// b03/oracle.py:34-54 byte model, reproduced here so the two agree.
constexpr uint64_t mxfp4(unsigned n, unsigned k) { return uint64_t(n) * k / 2 + uint64_t(n) * (k / 32); }
constexpr uint64_t fp8(unsigned n, unsigned k) { return uint64_t(n) * k + uint64_t((n + 31) / 32) * (k / 32); }
constexpr uint64_t bf16m(unsigned n, unsigned k) { return 2ull * n * k; }

constexpr uint64_t ROUTED_MAT = mxfp4(LOCAL_INTER, K_HIDDEN);          // 2,088,960
constexpr uint64_t ROUTED_BUNDLE = 3 * ROUTED_MAT;                     // 6,266,880
constexpr uint64_t SHARED_MAT = fp8(LOCAL_INTER, K_HIDDEN);            // 3,936,000
constexpr uint64_t SHARED_BUNDLE = 3 * SHARED_MAT;                     // 11,808,000
constexpr uint64_t SHARED_BUNDLE_BF16 = 3 * bf16m(LOCAL_INTER, K_HIDDEN);

inline uint32_t mix(uint32_t h) {
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16; return h;
}
inline float unit(uint32_t h) { return float(h & 0xFFFFFFu) / float(0xFFFFFFu); }

// Distinct routed experts for m rows under a routing model. Mirrors
// b03/oracle.py:91-118 in spirit; only the distinct count matters here.
unsigned distinct_experts(unsigned rows, const std::string &mode, uint32_t seed) {
    std::vector<bool> seen(EXPERTS, false);
    uint32_t s = mix(seed * 2654435761u + 17u);
    auto nxt = [&]() { s = mix(s + 0x632BE5ABu); return s; };
    unsigned base[TOPK] = {0, 1, 2, 3, 4, 5};
    for (unsigned i = 0; i < TOPK; ++i) base[i] = nxt() % EXPERTS;
    unsigned count = 0;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned i = 0; i < TOPK; ++i) {
            unsigned c;
            if (mode == "skew") c = base[i];
            else if (mode == "zipf") c = std::min(EXPERTS - 1u, unsigned(std::pow(unit(nxt()), 3.0) * EXPERTS));
            else c = nxt() % EXPERTS;
            if (!seen[c]) { seen[c] = true; ++count; }
        }
    return count;
}

struct Shape {
    const char *family;
    unsigned launches;
    unsigned w13_blocks, w13_threads;
    unsigned w2_blocks, w2_threads;
    unsigned w13_cols_per_block;
    const char *note;
};

Shape shape_for(unsigned rows) {
    // launch_dedup dispatch, linear.hip:2490-2503.
    if (rows == 1) return {"persistent_fast m1", 3, HG * 7, 1024, (K_HIDDEN + 63) / 64, 512, 32,
                          "w13_all grid (h,7,m); w2_routed<...,true> grid ((k+63)/64, m)"};
    if (rows <= 4) return {"dedup run<4>", 6, HG * std::min(rows * TOPK, EXPERTS) + HG, 1024,
                           (K_HIDDEN / 32) * std::min(rows * TOPK, EXPERTS) + K_HIDDEN / 32, 256, 32,
                          "split=false -> W2 columns=32, 8 lanes/col, 256 threads"};
    if (rows <= 8) return {"dedup run<1,16,8>", 6, HG * std::min(rows * TOPK, EXPERTS) + HG, 1024,
                           (K_HIDDEN / 128) * std::min(rows * TOPK, EXPERTS) + K_HIDDEN / 128, 1024, 32,
                           "split=true,Size=16 -> W2 columns=128, 8 lanes/col, 1024 threads"};
    if (rows <= 16) return {"dedup run<3>", 6, HG * std::min(rows * TOPK, EXPERTS) + HG, 1024,
                            (K_HIDDEN / 128) * std::min(rows * TOPK, EXPERTS) + K_HIDDEN / 128, 1024, 32,
                            "split=true,Size=16 -> W2 columns=128"};
    if (rows <= 32) return {"dedup run<3,64>", 7, HG * std::min(rows * TOPK, EXPERTS) + HG, 1024,
                            (K_HIDDEN / 32) * std::min(rows * TOPK, EXPERTS) + K_HIDDEN / 32, 256, 32,
                            "Size=64 -> W2 columns=32, 256 threads"};
    return {"dedup run<3,64,64>", 7, HG * std::min(rows * TOPK, EXPERTS) + HG, 1024,
            (K_HIDDEN / 32) * std::min(rows * TOPK, EXPERTS) + K_HIDDEN / 32, 256, 32,
            "Size=64,Limit=64 -> W2 columns=32"};
}

void row_report(unsigned rows, const std::string &mode) {
    unsigned L = distinct_experts(rows, mode, 1234u + rows);
    unsigned jobs = rows * (TOPK + 1);
    Shape s = shape_for(rows);

    uint64_t w13_w = uint64_t(L) * 2 * ROUTED_MAT + 2 * SHARED_MAT;
    uint64_t w2_w = uint64_t(L) * ROUTED_MAT + SHARED_MAT;
    uint64_t weight = w13_w + w2_w;

    uint64_t mid = uint64_t(jobs) * HG * GROUP_BYTES;         // written by W13
    uint64_t partial = uint64_t(jobs) * K_HIDDEN * 2;         // BF16, written by W2
    uint64_t input = uint64_t(rows) * KG * GROUP_BYTES;
    uint64_t non_weight = 2 * mid + 2 * partial + input;

    // Exactness-preserving K-split designs. W2's reduction is 8 lanes x 3
    // ascending groups then sum_wave<8>, so any split across launches must keep
    // per-lane FP32 chains in memory.
    uint64_t acc = uint64_t(jobs) * K_HIDDEN * 8 * 4;          // 8 lane chains per (job,col)
    uint64_t residue_split = 2 * acc + 8 * mid;               // 8 launches + tree kernel
    uint64_t round_split = 2 * 2 * acc + 3 * mid;             // 3 round launches, 2 boundaries

    std::printf("m=%-3u %-8s L=%-3u jobs=%-4u %-20s launches=%u\n", rows, mode.c_str(), L, jobs,
                s.family, s.launches);
    std::printf("      weight   W13=%10.2f MiB  W2=%10.2f MiB  total=%10.2f MiB  W13:W2=%.3f\n",
                w13_w / 1048576.0, w2_w / 1048576.0, weight / 1048576.0, double(w13_w) / double(w2_w));
    std::printf("      mid      write+read=%9.2f KiB  = %6.4f%% of weight\n",
                2 * mid / 1024.0, 100.0 * double(2 * mid) / double(weight));
    std::printf("      partial  write+read=%9.2f KiB  = %6.4f%% of weight\n",
                2 * partial / 1024.0, 100.0 * double(2 * partial) / double(weight));
    std::printf("      all non-weight traffic        = %6.4f%% of weight\n",
                100.0 * double(non_weight) / double(weight));
    std::printf("      exact K-split cost: residue-split=%8.2f MiB (%5.2fx mid)  "
                "round-split=%8.2f MiB (%5.2fx mid)  LDS-fused=%s\n",
                residue_split / 1048576.0, double(residue_split) / double(2 * mid),
                round_split / 1048576.0, double(round_split) / double(2 * mid), "0");
    std::printf("      grid     W13=%5u blocks x%4u thr (%.1f/WGP)   W2=%5u blocks x%4u thr (%.1f/WGP)\n",
                s.w13_blocks, s.w13_threads, double(s.w13_blocks) / WGPS, s.w2_blocks, s.w2_threads,
                double(s.w2_blocks) / WGPS);
    std::printf("      overlap ceiling on the MoE phase if both phases were fully latency-bound: "
                "%.3fx\n",
                double(weight) / double(std::max(w13_w, w2_w)));
    std::printf("      per-list fusion (mid in LDS) grid = L+1 = %u blocks (%.2f blocks/WGP) "
                "vs %u today\n",
                L + 1, double(L + 1) / WGPS, s.w13_blocks + s.w2_blocks);
    std::printf("      %s\n\n", s.note);
}

} // namespace

int main() {
    std::printf("X04 traffic / resource model. k=%u h=%u topk=%u experts=%u group=%uB wgps=%u\n",
                K_HIDDEN, LOCAL_INTER, TOPK, EXPERTS, GROUP_BYTES, WGPS);
    std::printf("routed bundle=%llu B  shared FP8 bundle=%llu B  shared BF16 bundle=%llu B\n\n",
                (unsigned long long)ROUTED_BUNDLE, (unsigned long long)SHARED_BUNDLE,
                (unsigned long long)SHARED_BUNDLE_BF16);
    std::printf("== 1-8 session decode regime (rows 1..64) ==\n\n");
    for (unsigned m : {1u, 2u, 4u, 8u}) row_report(m, "uniform");
    row_report(8, "zipf");
    row_report(8, "skew");
    std::printf("== larger shapes, for context ==\n\n");
    row_report(16, "uniform");
    row_report(64, "uniform");
    std::printf("m>=%u takes the grouped prefill family (6 launches: schedule, quant, 4 projects).\n"
                "Its intermediate is 7m*%u BF16 + 7m*%u FP32 scales = %llu*m B, the same\n"
                "%llu*m B the 68-byte group layout costs, so the mid/weight ratio is unchanged.\n\n",
                GROUPED_MIN, LOCAL_INTER, HG,
                (unsigned long long)(7ull * LOCAL_INTER * 2 + 7ull * HG * 4),
                (unsigned long long)(7ull * HG * GROUP_BYTES));

    std::printf("== barrier-independent facts ==\n");
    std::printf("grouped_min=%u dedup_chunk=%u; rows>=%u take the grouped prefill family\n",
                GROUPED_MIN, DEDUP_CHUNK, GROUPED_MIN);
    std::printf("mid is %u groups per job (%u jobs at m=1); 68 B each\n", HG, TOPK + 1);
    std::printf("W2 K reduction: 8 lanes x 3 ascending groups + sum_wave<8>. Any split across\n"
                "kernel launches needs 8 FP32 chains per (job,col) = %llu B per row.\n",
                (unsigned long long)(K_HIDDEN * 8 * 4 * (TOPK + 1)));
    std::printf("W13 K reduction: 32 lanes x 5 ascending groups + sum_wave<32>.\n");
    return 0;
}