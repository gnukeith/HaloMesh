// Cold-L2 A/B microbenchmark for the v2 bandwidth-saturated MXFP4 W2 kernels.
//
// Sweeps exact-zero sparsity s in {0.00, 0.50, 0.70, 0.85, 0.90, 0.95, 1.00} for
//   * U=36, M=4 (top_k=10, 32 entries C=1 + 4 entries C=2)
//   * U=10, M=1 (top_k=10, all entries C=1)
// on the verified Flash rank0 shard geometry (N_w2=1536, K_w2_local=2400, G=75).
// Every timed launch (dense, gated, and bitmask build) is preceded by a 64 MiB
// cold-MALL flush kernel; AB/BA ordering alternates per rep for dense/gated.
// Bit-exact parity gate compares the v2 dense control kernel and v2 gated sparse
// kernel on every output float and checks the builder error flag before the
// parity memset clears it.
//
// Cross-build on dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o relu2_w2_v2_bench relu2_w2_v2_bench.hip
// Mock host-syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v2_bench.hip

#include <hip/hip_runtime.h>

#include "relu2_w2_v2_gfx1151.hip"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace relu2w2;

namespace {

constexpr uint32_t kN = kFlashExpertLatent;    // 1536 W2 output rows
constexpr uint32_t kK = kFlashRankNeurons[0];  // 2400 rank0/1 TP3 neurons
constexpr uint32_t kG = kK / kMxfp4Block;      // 75 K-blocks
constexpr uint32_t kExpertArena = 36u;         // >= U=36
constexpr uint32_t kMaxRows = kMaxWindowTokens * kTopK;  // 40
constexpr uint32_t kMaxU = kMaxCompactEntries;           // 40

__global__ void relu2_flush_kernel(uint32_t* __restrict__ buf, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (; i < n; i += stride) {
        acc += buf[i];
        buf[i] = acc;
    }
    if (acc == 0xDEADBEEFu) buf[0] = acc;
}

uint64_t sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

bool bench_hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "BENCH_HIP_ERROR %s code=%d\n", what, int(e));
        return false;
    }
    return true;
}

// Exact per-row zero rate s (modular permutation; positive finite active values).
void make_mid(std::vector<float>& mid, uint32_t rows, uint32_t K, double s, uint64_t seed) {
    mid.assign(size_t(rows) * K, 0.0f);
    uint32_t active = K;
    if (s >= 1.0) {
        active = 0u;
    } else if (s > 0.0) {
        const long long zeros = static_cast<long long>(s * double(K) + 0.5);
        active = (zeros >= static_cast<long long>(K))
                     ? 0u
                     : uint32_t(static_cast<long long>(K) - zeros);
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint64_t h0 = sm64(seed ^ (uint64_t(r) * 0x9E3779B97F4A7C15ull));
        uint32_t mult = uint32_t(h0 & 0x7FFFFFFFu) | 1u;
        while (gcd_u32(mult, K) != 1u) mult += 2u;
        const uint32_t off = uint32_t(sm64(h0 + 7u) % uint64_t(K));
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t pos = uint32_t((uint64_t(k) * mult + off) % uint64_t(K));
            if (pos < active) {
                const uint64_t hv = sm64(seed + (uint64_t(r) << 32) + k);
                mid[size_t(r) * K + k] = 0.0625f + float((hv >> 33) & 63ull) * 0.03125f;
            }
        }
    }
}

// Deterministic route fixtures:
//   M=1, top_k=10 -> U=10 (experts 0..9, one token)
//   M=4, top_k=10 -> U=36 (32 entries C=1 + 4 entries C=2; 40 selections)
bool make_route(uint32_t M, uint32_t top_k, uint32_t& U_out, std::vector<int32_t>& ids) {
    ids.clear();
    if (M == 1u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        U_out = 10u;
        return true;
    }
    if (M == 4u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));          // token 0: 0..9
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(10u + sl));   // token 1: 10..19
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(20u + sl));   // token 2: 20..29
        for (uint32_t sl = 0u; sl < 6u; ++sl) ids.push_back(int32_t(30u + sl));    // token 3: 30..35
        for (uint32_t sl = 0u; sl < 4u; ++sl) ids.push_back(int32_t(sl));           // token 3: 0..3
        U_out = 36u;
        return true;
    }
    return false;
}

struct DeviceBuffers {
    uint8_t* v2_nibbles = nullptr;
    uint8_t* v2_scales = nullptr;
    uint32_t* force = nullptr;
    float* mid = nullptr;
    CompactRouteTable* route = nullptr;
    uint32_t* masks = nullptr;
    uint16_t* counts = nullptr;
    uint8_t* glists = nullptr;
    float* out_dense = nullptr;
    float* out_gated = nullptr;
    uint32_t* err = nullptr;
    uint32_t* flush = nullptr;
    uint32_t flush_u32 = 0u;

    bool alloc(size_t flush_bytes) {
        const size_t nn = size_t(kExpertArena) * v2_nibble_bytes(kN, kK);
        const size_t ns = size_t(kExpertArena) * v2_scale_bytes(kN, kK);
        const size_t nf = size_t(kExpertArena) * kG;
        flush_u32 = uint32_t(flush_bytes / 4u);
        const bool ok =
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&v2_nibbles), nn),
                         "malloc_v2_nibbles") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&v2_scales), ns),
                         "malloc_v2_scales") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&force), nf * 4u),
                         "malloc_force") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&mid),
                                   size_t(kMaxRows) * kK * 4u),
                         "malloc_mid") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&route),
                                   sizeof(CompactRouteTable)),
                         "malloc_route") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&masks),
                                   size_t(kMaxU) * kG * 4u),
                         "malloc_masks") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&counts),
                                   size_t(kMaxU) * 32u * 2u),
                         "malloc_counts") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&glists),
                                   size_t(kMaxU) * 32u * kG),
                         "malloc_glists") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&out_dense),
                                   size_t(kMaxRows) * kN * 4u),
                         "malloc_out_dense") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&out_gated),
                                   size_t(kMaxRows) * kN * 4u),
                         "malloc_out_gated") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&err), 4u), "malloc_err");
        if (!ok) return false;
        if (flush_u32 > 0u) {
            if (!bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&flush),
                                        size_t(flush_u32) * 4u),
                              "malloc_flush"))
                return false;
        }
        return true;
    }

    void release() {
        (void)hipFree(v2_nibbles);
        (void)hipFree(v2_scales);
        (void)hipFree(force);
        (void)hipFree(mid);
        (void)hipFree(route);
        (void)hipFree(masks);
        (void)hipFree(counts);
        (void)hipFree(glists);
        (void)hipFree(out_dense);
        (void)hipFree(out_gated);
        (void)hipFree(err);
        (void)hipFree(flush);
        v2_nibbles = nullptr;
        v2_scales = nullptr;
        force = nullptr;
        mid = nullptr;
        route = nullptr;
        masks = nullptr;
        counts = nullptr;
        glists = nullptr;
        out_dense = nullptr;
        out_gated = nullptr;
        err = nullptr;
        flush = nullptr;
    }
};

bool upload_weights(DeviceBuffers& db, uint64_t seed) {
    std::vector<uint8_t> scales(size_t(kN) * kG);
    std::vector<uint8_t> nibbles(size_t(kN) * kG * 16u);
    std::vector<uint8_t> v2_nibbles(v2_nibble_bytes(kN, kK));
    std::vector<uint8_t> v2_scales(v2_scale_bytes(kN, kK));
    std::vector<uint32_t> force(kG);

    for (uint32_t e = 0u; e < kExpertArena; ++e) {
        for (size_t i = 0; i < scales.size(); ++i) {
            const uint64_t r =
                sm64(seed ^ (uint64_t(e) << 40) ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull));
            scales[i] = uint8_t(120u + (r % 6u));  // finite normal scales 120..125
        }
        for (size_t b = 0; b < size_t(kN) * kG; ++b) {
            const uint64_t r = sm64(seed + (uint64_t(e) << 40) + b);
            for (uint32_t q = 0u; q < 16u; ++q)
                nibbles[b * 16u + q] = uint8_t(sm64(r + q) & 0xFFu);
        }
        pack_w2_v2_layout(scales.data(), nibbles.data(), kN, kK, v2_nibbles.data(),
                          v2_scales.data(), force.data());
        const size_t nn_off = size_t(e) * v2_nibble_bytes(kN, kK);
        const size_t ns_off = size_t(e) * v2_scale_bytes(kN, kK);
        const size_t f_off = size_t(e) * kG * 4u;
        if (!bench_hip_ok(hipMemcpy(db.v2_nibbles + nn_off, v2_nibbles.data(),
                                    v2_nibbles.size(), hipMemcpyHostToDevice),
                          "copy_v2_nibbles") ||
            !bench_hip_ok(hipMemcpy(db.v2_scales + ns_off, v2_scales.data(),
                                    v2_scales.size(), hipMemcpyHostToDevice),
                          "copy_v2_scales") ||
            !bench_hip_ok(hipMemcpy(reinterpret_cast<uint8_t*>(db.force) + f_off,
                                    force.data(), force.size() * 4u, hipMemcpyHostToDevice),
                          "copy_force"))
            return false;
    }
    return true;
}

double median_of(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0u) return 0.0;
    if ((n & 1u) != 0u) return double(v[n / 2u]);
    return 0.5 * (double(v[n / 2u - 1u]) + double(v[n / 2u]));
}

double mean_of(const std::vector<float>& v) {
    if (v.empty()) return 0.0;
    double s = 0.0;
    for (float x : v) s += double(x);
    return s / double(v.size());
}

uint32_t bit_diffs_host(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) ++d;
    return d;
}

void print_usage(const char* argv0) {
    std::printf(
        "usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed AB/BA repetitions per point (default 10)\n"
        "  --warmup N    warmup launches per point (default 2)\n"
        "  --flush-mb N  MALL/L2 flush buffer MiB (default 64)\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    uint32_t reps = 10u;
    uint32_t warmup = 2u;
    uint32_t flush_mb = 64u;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "BENCH_ARG_MISSING %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
        const char* val = argv[++i];
        char* end = nullptr;
        const long v = std::strtol(val, &end, 10);
        if (end == nullptr || *end != '\0' || v < 0 || v > 4096) {
            std::fprintf(stderr, "BENCH_ARG_BAD %s=%s\n", a, val);
            return 1;
        }
        if (std::strcmp(a, "--reps") == 0) reps = uint32_t(v);
        else if (std::strcmp(a, "--warmup") == 0) warmup = uint32_t(v);
        else if (std::strcmp(a, "--flush-mb") == 0) flush_mb = uint32_t(v);
        else {
            std::fprintf(stderr, "BENCH_ARG_UNKNOWN %s\n", a);
            return 1;
        }
    }
    if (reps == 0u) reps = 1u;

    int dev_count = 0;
    if (!bench_hip_ok(hipGetDeviceCount(&dev_count), "get_device_count") ||
        dev_count <= 0) {
        std::fprintf(stderr, "BENCH_NO_DEVICE\n");
        return 1;
    }
    hipDeviceProp_t prop{};
    if (!bench_hip_ok(hipGetDeviceProperties(&prop, 0), "get_device_props"))
        return 1;
    if (!bench_hip_ok(hipSetDevice(0), "set_device")) return 1;
    std::printf("BENCH_DEVICE arch=%s N=%u K=%u G=%u arena=%u flush_mb=%u reps=%u "
                "warmup=%u\n",
                prop.gcnArchName, kN, kK, kG, kExpertArena, flush_mb, reps, warmup);

    const size_t flush_bytes = size_t(flush_mb) * 1024u * 1024u;
    DeviceBuffers db;
    if (!db.alloc(flush_bytes)) {
        db.release();
        return 1;
    }
    int rc = 0;
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_stop = nullptr;
    if (!bench_hip_ok(hipEventCreate(&ev_start), "event_create_start") ||
        !bench_hip_ok(hipEventCreate(&ev_stop), "event_create_stop")) {
        db.release();
        return 1;
    }
    if (!upload_weights(db, 0x5151A5A5ull)) {
        (void)hipEventDestroy(ev_start);
        (void)hipEventDestroy(ev_stop);
        db.release();
        return 1;
    }

    const double svals[7] = {0.0, 0.5, 0.7, 0.85, 0.9, 0.95, 1.0};
    const uint32_t Ms[2] = {4u, 1u};
    const uint32_t Us[2] = {36u, 10u};
    const uint32_t top_k = 10u;
    const size_t out_elems = size_t(kMaxRows) * kN;
    std::vector<float> mid_host;
    std::vector<float> dense_out_host;
    std::vector<float> gated_out_host;
    std::vector<uint32_t> masks_host(size_t(kMaxU) * kG);
    std::vector<uint16_t> counts_host(size_t(kMaxU) * 32u);

    bool all_parity_ok = true;
    uint32_t total_parity_points = 0u;

    std::printf("SWEEP_BEGIN\n");
    for (uint32_t cfg = 0u; cfg < 2u && rc == 0; ++cfg) {
        const uint32_t M = Ms[cfg];
        const uint32_t U_target = Us[cfg];
        std::vector<int32_t> ids;
        uint32_t U_host = 0u;
        if (!make_route(M, top_k, U_host, ids) || U_host != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_FAIL M=%u\n", M);
            rc = 1;
            break;
        }
        CompactRouteTable table{};
        uint32_t U_table = 0u;
        const uint32_t rt_err =
            compact_route_table_impl(ids.data(), M, top_k, kExpertArena, &table, &U_table);
        if (rt_err != kErrNone || U_table != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_IMPL_FAIL err=%u U=%u\n", rt_err, U_table);
            rc = 1;
            break;
        }
        if (!bench_hip_ok(hipMemcpy(db.route, &table, sizeof(table),
                                    hipMemcpyHostToDevice),
                          "copy_route")) {
            rc = 1;
            break;
        }

        for (uint32_t si = 0u; si < 7u && rc == 0; ++si) {
            const double s = svals[si];
            const uint64_t point_seed =
                0xB0000000ull ^ (uint64_t(M) << 20) ^ uint64_t(si * 0x10001u);
            make_mid(mid_host, M * top_k, kK, s, point_seed);
            uint32_t zero_count = 0u;
            for (float x : mid_host)
                if (x == 0.0f) ++zero_count;
            const double zero_frac =
                double(zero_count) / double(mid_host.size());

            if (!bench_hip_ok(hipMemcpy(db.mid, mid_host.data(), mid_host.size() * 4u,
                                        hipMemcpyHostToDevice),
                              "copy_mid") ||
                !bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err_build")) {
                rc = 1;
                break;
            }
            // Build masks + compact active lists on device (real per-layer path).
            if (!bench_hip_ok(relu2_launch_bitmask_build(
                                  db.mid, db.force, db.route, db.masks, db.counts,
                                  db.glists, db.err, U_table, M, kK, top_k,
                                  kExpertArena),
                              "launch_bitmask_build") ||
                !bench_hip_ok(hipDeviceSynchronize(), "sync_after_build")) {
                rc = 1;
                break;
            }
            // Read builder error flag right after build, before any memset clears it.
            uint32_t build_err_host = 0u;
            if (!bench_hip_ok(hipMemcpy(&build_err_host, db.err, 4u,
                                        hipMemcpyDeviceToHost),
                              "copy_build_err")) {
                rc = 1;
                break;
            }

            // Parity gate: v2 dense control vs v2 gated sparse kernel.
            if (!bench_hip_ok(hipMemset(db.out_dense, 0, out_elems * 4u), "memset_dense") ||
                !bench_hip_ok(hipMemset(db.out_gated, 0, out_elems * 4u), "memset_gated") ||
                !bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err_parity")) {
                rc = 1;
                break;
            }
            if (!bench_hip_ok(relu2_launch_w2_v2_dense(
                                  db.mid, db.v2_nibbles, db.v2_scales, db.route,
                                  db.out_dense, db.err, M, kN, kK, top_k, kExpertArena,
                                  U_table),
                              "launch_dense_parity") ||
                !bench_hip_ok(relu2_launch_w2_v2_gated(
                                  db.mid, db.v2_nibbles, db.v2_scales, db.route,
                                  db.counts, db.glists, db.out_gated, db.err, M, kN, kK,
                                  top_k, kExpertArena, U_table),
                              "launch_gated_parity") ||
                !bench_hip_ok(hipDeviceSynchronize(), "sync_parity")) {
                rc = 1;
                break;
            }
            uint32_t err_host = 0u;
            dense_out_host.resize(out_elems);
            gated_out_host.resize(out_elems);
            if (!bench_hip_ok(hipMemcpy(&err_host, db.err, 4u, hipMemcpyDeviceToHost),
                              "copy_err") ||
                !bench_hip_ok(hipMemcpy(dense_out_host.data(), db.out_dense,
                                        out_elems * 4u, hipMemcpyDeviceToHost),
                              "copy_out_dense") ||
                !bench_hip_ok(hipMemcpy(gated_out_host.data(), db.out_gated,
                                        out_elems * 4u, hipMemcpyDeviceToHost),
                              "copy_out_gated") ||
                !bench_hip_ok(hipMemcpy(masks_host.data(), db.masks,
                                        size_t(U_table) * kG * 4u, hipMemcpyDeviceToHost),
                              "copy_masks") ||
                !bench_hip_ok(hipMemcpy(counts_host.data(), db.counts,
                                        size_t(U_table) * 32u * 2u,
                                        hipMemcpyDeviceToHost),
                              "copy_counts")) {
                rc = 1;
                break;
            }
            const uint32_t pdiff = bit_diffs_host(dense_out_host, gated_out_host);
            const bool parity_ok =
                (pdiff == 0u && err_host == 0u && build_err_host == 0u);
            ++total_parity_points;
            if (!parity_ok) all_parity_ok = false;

            // Byte accounting from actual masks/lists (same formula as v1).
            uint64_t act_neurons = 0u;
            uint64_t act_groups = 0u;
            for (uint32_t z = 0u; z < U_table; ++z) {
                for (uint32_t j = 0u; j < 32u; ++j)
                    act_neurons += uint64_t(counts_host[size_t(z) * 32u + j]);
                for (uint32_t g = 0u; g < kG; ++g)
                    if (masks_host[size_t(z) * kG + g] != 0u) ++act_groups;
            }
            const uint64_t gated_bytes =
                act_neurons * uint64_t(kN / 2u) + act_groups * uint64_t(kN) +
                uint64_t(U_table) * 64u + act_neurons;
            const uint64_t dense_bytes = uint64_t(U_table) * dense_w2_bytes(kN, kK);
            const double byte_reduction =
                100.0 * (1.0 - double(gated_bytes) / double(dense_bytes));

            // Warmup + AB/BA timing with cold-MALL flush.
            for (uint32_t w = 0u; w < warmup; ++w) {
                if (!bench_hip_ok(relu2_launch_w2_v2_dense(
                                      db.mid, db.v2_nibbles, db.v2_scales, db.route,
                                      db.out_dense, db.err, M, kN, kK, top_k,
                                      kExpertArena, U_table),
                                  "warmup_dense") ||
                    !bench_hip_ok(relu2_launch_w2_v2_gated(
                                      db.mid, db.v2_nibbles, db.v2_scales, db.route,
                                      db.counts, db.glists, db.out_gated, db.err, M, kN,
                                      kK, top_k, kExpertArena, U_table),
                                  "warmup_gated")) {
                    rc = 1;
                    break;
                }
            }
            if (rc != 0) break;

            std::vector<float> dense_ms;
            std::vector<float> gated_ms;
            dense_ms.reserve(reps);
            gated_ms.reserve(reps);
            for (uint32_t r = 0u; r < reps && rc == 0; ++r) {
                const bool dense_first = ((r & 1u) == 0u);
                for (uint32_t arm = 0u; arm < 2u; ++arm) {
                    const bool run_dense = (arm == 0u) ? dense_first : !dense_first;
                    if (db.flush != nullptr && db.flush_u32 > 0u) {
                        const uint32_t gx =
                            std::min(ceil_div_u32(db.flush_u32, 256u), 1024u);
                        hipLaunchKernelGGL(relu2_flush_kernel, dim3(gx, 1u, 1u),
                                           dim3(256u, 1u, 1u), 0, nullptr, db.flush,
                                           db.flush_u32);
                        if (!bench_hip_ok(hipGetLastError(), "launch_flush")) {
                            rc = 1;
                            break;
                        }
                    }
                    if (!bench_hip_ok(hipEventRecord(ev_start, nullptr), "record_start")) {
                        rc = 1;
                        break;
                    }
                    hipError_t le = hipSuccess;
                    if (run_dense) {
                        le = relu2_launch_w2_v2_dense(
                            db.mid, db.v2_nibbles, db.v2_scales, db.route, db.out_dense,
                            db.err, M, kN, kK, top_k, kExpertArena, U_table);
                    } else {
                        le = relu2_launch_w2_v2_gated(
                            db.mid, db.v2_nibbles, db.v2_scales, db.route, db.counts,
                            db.glists, db.out_gated, db.err, M, kN, kK, top_k,
                            kExpertArena, U_table);
                    }
                    if (!bench_hip_ok(le, run_dense ? "timed_dense" : "timed_gated") ||
                        !bench_hip_ok(hipEventRecord(ev_stop, nullptr), "record_stop") ||
                        !bench_hip_ok(hipEventSynchronize(ev_stop), "sync_event")) {
                        rc = 1;
                        break;
                    }
                    float ms = 0.0f;
                    if (!bench_hip_ok(hipEventElapsedTime(&ms, ev_start, ev_stop),
                                      "elapsed")) {
                        rc = 1;
                        break;
                    }
                    if (run_dense) dense_ms.push_back(ms);
                    else gated_ms.push_back(ms);
                }
            }
            if (rc != 0) break;

            // Build-kernel timing with cold-MALL flush before each launch too.
            double build_sum_ms = 0.0;
            for (uint32_t r = 0u; r < reps && rc == 0; ++r) {
                if (db.flush != nullptr && db.flush_u32 > 0u) {
                    const uint32_t gx =
                        std::min(ceil_div_u32(db.flush_u32, 256u), 1024u);
                    hipLaunchKernelGGL(relu2_flush_kernel, dim3(gx, 1u, 1u),
                                       dim3(256u, 1u, 1u), 0, nullptr, db.flush,
                                       db.flush_u32);
                    if (!bench_hip_ok(hipGetLastError(), "launch_flush_build")) {
                        rc = 1;
                        break;
                    }
                }
                if (!bench_hip_ok(hipEventRecord(ev_start, nullptr), "build_start")) {
                    rc = 1;
                    break;
                }
                hipError_t le = relu2_launch_bitmask_build(
                    db.mid, db.force, db.route, db.masks, db.counts, db.glists, db.err,
                    U_table, M, kK, top_k, kExpertArena);
                if (!bench_hip_ok(le, "timed_build") ||
                    !bench_hip_ok(hipEventRecord(ev_stop, nullptr), "build_stop") ||
                    !bench_hip_ok(hipEventSynchronize(ev_stop), "sync_build_timing")) {
                    rc = 1;
                    break;
                }
                float ms = 0.0f;
                if (!bench_hip_ok(hipEventElapsedTime(&ms, ev_start, ev_stop),
                                  "elapsed_build")) {
                    rc = 1;
                    break;
                }
                build_sum_ms += double(ms);
            }
            if (rc != 0) break;
            const double build_ms = build_sum_ms / double(reps);

            const double d_med = median_of(dense_ms);
            const double g_med = median_of(gated_ms);
            const double d_mean = mean_of(dense_ms);
            const double g_mean = mean_of(gated_ms);
            const double speedup = (g_med > 0.0) ? d_med / g_med : 0.0;
            const double dense_gbps =
                (d_med > 0.0) ? double(dense_bytes) / (d_med * 1.0e6) : 0.0;
            const double gated_gbps =
                (g_med > 0.0) ? double(gated_bytes) / (g_med * 1.0e6) : 0.0;
            std::printf(
                "RESULT M=%u U=%u s=%.2f zero_frac=%.4f dense_ms=%.4f gated_ms=%.4f "
                "speedup=%.3f dense_mean=%.4f gated_mean=%.4f build_ms=%.5f "
                "dense_bytes=%llu gated_bytes=%llu byte_reduction=%.2f "
                "parity_diffs=%u err=%u build_err=%u dense_gbps=%.2f gated_gbps=%.2f "
                "verdict=%s\n",
                M, U_target, s, zero_frac, d_med, g_med, speedup, d_mean, g_mean,
                build_ms, static_cast<unsigned long long>(dense_bytes),
                static_cast<unsigned long long>(gated_bytes), byte_reduction, pdiff,
                err_host, build_err_host, dense_gbps, gated_gbps,
                parity_ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    std::printf("SWEEP_END parity_points=%u parity=%s\n", total_parity_points,
                all_parity_ok && rc == 0 ? "PASS" : "FAIL");
    (void)hipEventDestroy(ev_start);
    (void)hipEventDestroy(ev_stop);
    db.release();
    return (rc == 0 && all_parity_ok) ? 0 : 1;
}
