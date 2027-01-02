// Cold-L2 benchmark and parity gate for relu2_w2_v3 on gfx1151.
//
// Order of work:
//   1. CPU canonical dense reference vs GPU dense and GPU gated bit-exact check
//      (f32_to_bits) on N=256, K=96, M=4, top_k=2, U=2. Scales include 0,
//      253, 254, 255 and normal 1..252; inputs include -0.0, subnormals,
//      +Inf, canonical NaN, zeros and positive normals. The GPU builder masks,
//      counts and lists are also checked against the host builder.
//   2. Sweep M=4/U=36 and M=1/U=10 over s in {0.00,0.50,0.70,0.85,0.90,0.95,1.00}
//      with dense-vs-gated bit parity before timing, AB/BA alternating timed
//      launches, and a 64 MiB cold-MALL flush before every timed launch.
//
// Cross-build on dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o relu2_w2_v3_bench relu2_w2_v3_bench.hip
// Mock host-syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror relu2_w2_v3_bench.hip

#include <hip/hip_runtime.h>

#include "relu2_w2_v3_gfx1151.hip"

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
constexpr uint32_t kExpertArena = 36u;
constexpr uint32_t kMaxRows = kMaxWindowTokens * kTopK;
constexpr uint32_t kMaxU = kMaxCompactEntries;
constexpr size_t kAllocLimitBytes = 200u * 1024u * 1024u;
constexpr size_t kHostReserveBytes = 8u * 1024u * 1024u;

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

// Exact per-row zero rate s (modular permutation; positive finite values).
void make_mid(std::vector<float>& mid, uint32_t rows, uint32_t K, double s,
              uint64_t seed) {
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

bool make_route(uint32_t M, uint32_t top_k, uint32_t& U_out,
                std::vector<int32_t>& ids) {
    ids.clear();
    if (M == 1u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        U_out = 10u;
        return true;
    }
    if (M == 4u && top_k == 10u) {
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(10u + sl));
        for (uint32_t sl = 0u; sl < 10u; ++sl) ids.push_back(int32_t(20u + sl));
        for (uint32_t sl = 0u; sl < 6u; ++sl) ids.push_back(int32_t(30u + sl));
        for (uint32_t sl = 0u; sl < 4u; ++sl) ids.push_back(int32_t(sl));
        U_out = 36u;
        return true;
    }
    return false;
}

size_t fixed_gpu_bytes() {
    return size_t(kExpertArena) * v3_nibble_bytes(kN, kK) +
           size_t(kExpertArena) * v3_scale_bytes(kN, kK) +
           size_t(kExpertArena) * kG * 4u +
           size_t(kExpertArena) * kG * 32u +
           size_t(kMaxRows) * kK * 4u +
           sizeof(CompactRouteTable) +
           size_t(kMaxU) * kG * 4u +
           size_t(kMaxU) * 32u * 2u +
           size_t(kMaxU) * 32u * kG +
           2u * size_t(kMaxRows) * kN * 4u +
           4u;
}

struct DeviceBuffers {
    uint8_t* nibbles = nullptr;
    uint8_t* scales = nullptr;
    uint32_t* force = nullptr;
    uint8_t* safe = nullptr;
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
    size_t gpu_bytes = 0u;

    bool alloc(size_t flush_bytes) {
        const size_t nn = size_t(kExpertArena) * v3_nibble_bytes(kN, kK);
        const size_t ns = size_t(kExpertArena) * v3_scale_bytes(kN, kK);
        const size_t nf = size_t(kExpertArena) * kG;
        const size_t nsafe = size_t(kExpertArena) * kG * 32u;
        flush_u32 = uint32_t(flush_bytes / 4u);
        const bool ok =
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&nibbles), nn),
                         "malloc_nibbles") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&scales), ns),
                         "malloc_scales") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&force), nf * 4u),
                         "malloc_force") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&safe), nsafe),
                         "malloc_safe") &&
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
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&err), 4u),
                         "malloc_err");
        if (!ok) return false;
        gpu_bytes = nn + ns + nf * 4u + nsafe + size_t(kMaxRows) * kK * 4u +
                    sizeof(CompactRouteTable) + size_t(kMaxU) * kG * 4u +
                    size_t(kMaxU) * 32u * 2u + size_t(kMaxU) * 32u * kG +
                    2u * size_t(kMaxRows) * kN * 4u + 4u;
        if (flush_u32 > 0u) {
            if (!bench_hip_ok(
                    hipMalloc(reinterpret_cast<void**>(&flush),
                              size_t(flush_u32) * 4u),
                    "malloc_flush"))
                return false;
            gpu_bytes += size_t(flush_u32) * 4u;
        }
        return true;
    }

    void release() {
        (void)hipFree(nibbles);
        (void)hipFree(scales);
        (void)hipFree(force);
        (void)hipFree(safe);
        (void)hipFree(mid);
        (void)hipFree(route);
        (void)hipFree(masks);
        (void)hipFree(counts);
        (void)hipFree(glists);
        (void)hipFree(out_dense);
        (void)hipFree(out_gated);
        (void)hipFree(err);
        (void)hipFree(flush);
        nibbles = nullptr;
        scales = nullptr;
        force = nullptr;
        safe = nullptr;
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

    ~DeviceBuffers() { release(); }
};

struct EventPair {
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    ~EventPair() {
        if (start != nullptr) (void)hipEventDestroy(start);
        if (stop != nullptr) (void)hipEventDestroy(stop);
    }
};

bool launch_flush(DeviceBuffers& db) {
    if (db.flush == nullptr || db.flush_u32 == 0u) return true;
    const uint32_t gx = std::min(ceil_div_u32(db.flush_u32, 256u), 1024u);
    hipLaunchKernelGGL(relu2_flush_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u), 0,
                       nullptr, db.flush, db.flush_u32);
    return bench_hip_ok(hipGetLastError(), "launch_flush");
}

bool upload_weights(DeviceBuffers& db, uint64_t seed) {
    std::vector<uint8_t> scales(size_t(kN) * kG);
    std::vector<uint8_t> nibbles(size_t(kN) * kG * 16u);
    std::vector<uint8_t> v3_nibbles(v3_nibble_bytes(kN, kK));
    std::vector<uint8_t> v3_scales(v3_scale_bytes(kN, kK));
    std::vector<uint32_t> force(kG);
    std::vector<uint8_t> safe(size_t(kG) * 32u);

    for (uint32_t e = 0u; e < kExpertArena; ++e) {
        for (size_t i = 0; i < scales.size(); ++i) {
            const uint64_t r =
                sm64(seed ^ (uint64_t(e) << 40) ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull));
            scales[i] = uint8_t(120u + (r % 6u));
        }
        for (size_t b = 0; b < size_t(kN) * kG; ++b) {
            const uint64_t r = sm64(seed + (uint64_t(e) << 40) + b);
            for (uint32_t q = 0u; q < 16u; ++q)
                nibbles[b * 16u + q] = uint8_t(sm64(r + q) & 0xFFu);
        }
        const uint32_t perr = pack_w2_v3_layout(
            scales.data(), nibbles.data(), kN, kK, v3_nibbles.data(),
            v3_scales.data(), force.data(), safe.data());
        if (perr != kErrNone) {
            std::fprintf(stderr, "BENCH_PACK_ERROR expert=%u err=%u\n", e, perr);
            return false;
        }
        const size_t nn_off = size_t(e) * v3_nibble_bytes(kN, kK);
        const size_t ns_off = size_t(e) * v3_scale_bytes(kN, kK);
        const size_t f_off = size_t(e) * kG * 4u;
        const size_t s_off = size_t(e) * kG * 32u;
        if (!bench_hip_ok(hipMemcpy(db.nibbles + nn_off, v3_nibbles.data(),
                                    v3_nibbles.size(), hipMemcpyHostToDevice),
                          "copy_v3_nibbles") ||
            !bench_hip_ok(hipMemcpy(db.scales + ns_off, v3_scales.data(),
                                    v3_scales.size(), hipMemcpyHostToDevice),
                          "copy_v3_scales") ||
            !bench_hip_ok(hipMemcpy(reinterpret_cast<uint8_t*>(db.force) + f_off,
                                    force.data(), force.size() * 4u,
                                    hipMemcpyHostToDevice),
                          "copy_force") ||
            !bench_hip_ok(hipMemcpy(db.safe + s_off, safe.data(), safe.size(),
                                    hipMemcpyHostToDevice),
                          "copy_safe"))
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

uint32_t bit_diffs_host(const std::vector<float>& a, const std::vector<float>& b,
                        size_t count) {
    if (a.size() < count || b.size() < count) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < count; ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) ++d;
    return d;
}

template <typename T>
uint32_t raw_diffs_host(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) ++d;
    return d;
}

void set_dense_block_nibble(uint8_t blk[16], uint32_t j, uint8_t nib) {
    const uint32_t idx = dense_nibble_byte_index(j);
    const uint32_t sh = dense_nibble_shift(j);
    const uint8_t mask = uint8_t(0x0Fu << sh);
    blk[idx] = uint8_t((uint8_t(blk[idx]) & uint8_t(~mask)) |
                       uint8_t((nib & 0x0Fu) << sh));
}

// CPU canonical dense vs GPU dense and GPU gated verification on a special
// shape covering special scales, signed zero, subnormals, +Inf and NaN.
bool run_verification(DeviceBuffers& db) {
    constexpr uint32_t VN = 256u;
    constexpr uint32_t VK = 96u;
    constexpr uint32_t VG = VK / kMxfp4Block;
    constexpr uint32_t VM = 4u;
    constexpr uint32_t VTopK = 2u;
    constexpr uint32_t VU = 2u;
    constexpr uint32_t VRows = VM * VTopK;
    constexpr uint64_t VSeed = 0x5EED1234ABCDEF01ull;

    std::printf("VERIFY_BEGIN N=%u K=%u G=%u M=%u top_k=%u U=%u\n", VN, VK, VG,
                VM, VTopK, VU);

    std::vector<int32_t> ids;
    for (uint32_t m = 0u; m < VM; ++m) {
        ids.push_back(0);
        ids.push_back(1);
    }
    CompactRouteTable table{};
    uint32_t U_table = 0u;
    const uint32_t rt_err =
        compact_route_table_impl(ids.data(), VM, VTopK, VU, &table, &U_table);
    if (rt_err != kErrNone || U_table != VU) {
        std::fprintf(stderr, "VERIFY_ROUTE_FAIL err=%u U=%u\n", rt_err, U_table);
        return false;
    }

    std::vector<uint8_t> dense_scales[VU];
    std::vector<uint8_t> dense_nibbles[VU];
    std::vector<uint8_t> v3_nibbles[VU];
    std::vector<uint8_t> v3_scales[VU];
    std::vector<uint8_t> safe[VU];
    std::vector<uint32_t> force[VU];
    const uint8_t scale_pattern[9] = {0u, 253u, 254u, 255u, 1u, 2u,
                                      120u, 127u, 252u};

    for (uint32_t e = 0u; e < VU; ++e) {
        dense_scales[e].resize(size_t(VN) * VG);
        dense_nibbles[e].resize(size_t(VN) * VG * 16u);
        v3_nibbles[e].resize(v3_nibble_bytes(VN, VK));
        v3_scales[e].resize(v3_scale_bytes(VN, VK));
        force[e].resize(VG);
        safe[e].resize(size_t(VG) * 32u);
        for (uint32_t n = 0u; n < VN; ++n) {
            for (uint32_t g = 0u; g < VG; ++g) {
                uint8_t sc;
                if (g < 2u) {
                    sc = 127u;
                } else {
                    sc = scale_pattern[(n + e * 3u) % 9u];
                }
                dense_scales[e][size_t(n) * VG + g] = sc;
                uint8_t* blk =
                    dense_nibbles[e].data() + (size_t(n) * VG + g) * 16u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    const uint64_t r =
                        sm64(VSeed ^ (uint64_t(e) << 44) ^
                             (uint64_t(n) << 20) ^ (uint64_t(g) << 10) ^ b);
                    if (g == 2u)
                        blk[b] = uint8_t(sm64(r) & 0x77u);  // non-negative E2M1
                    else
                        blk[b] = uint8_t(sm64(r) & 0xFFu);
                }
                if (g == 0u) set_dense_block_nibble(blk, 0u, 2u);  // +1.0
                if (g == 1u) set_dense_block_nibble(blk, 1u, 2u);  // +1.0
            }
        }
        const uint32_t perr = pack_w2_v3_layout(
            dense_scales[e].data(), dense_nibbles[e].data(), VN, VK,
            v3_nibbles[e].data(), v3_scales[e].data(), force[e].data(),
            safe[e].data());
        if (perr != kErrNone) {
            std::fprintf(stderr, "VERIFY_PACK_FAIL e=%u err=%u\n", e, perr);
            return false;
        }
        const size_t nn_off = size_t(e) * v3_nibble_bytes(VN, VK);
        const size_t ns_off = size_t(e) * v3_scale_bytes(VN, VK);
        const size_t f_off = size_t(e) * VG * 4u;
        const size_t s_off = size_t(e) * VG * 32u;
        if (!bench_hip_ok(hipMemcpy(db.nibbles + nn_off, v3_nibbles[e].data(),
                                    v3_nibbles[e].size(), hipMemcpyHostToDevice),
                          "verify_copy_nibbles") ||
            !bench_hip_ok(hipMemcpy(db.scales + ns_off, v3_scales[e].data(),
                                    v3_scales[e].size(), hipMemcpyHostToDevice),
                          "verify_copy_scales") ||
            !bench_hip_ok(
                hipMemcpy(reinterpret_cast<uint8_t*>(db.force) + f_off,
                          force[e].data(), force[e].size() * 4u,
                          hipMemcpyHostToDevice),
                "verify_copy_force") ||
            !bench_hip_ok(hipMemcpy(db.safe + s_off, safe[e].data(),
                                    safe[e].size(), hipMemcpyHostToDevice),
                          "verify_copy_safe"))
            return false;
    }

    std::vector<float> mid_host(size_t(VRows) * VK, 0.0f);
    for (uint32_t r = 0u; r < VRows; ++r) {
        for (uint32_t k = 0u; k < VK; ++k) {
            const uint32_t g = k / kMxfp4Block;
            if (g == 2u) {
                mid_host[size_t(r) * VK + k] =
                    0.5f + float((k + r) % 8u) * 0.125f;
            } else {
                const uint64_t hv = sm64(VSeed + (uint64_t(r) << 32) + k);
                const uint32_t sel = uint32_t(hv & 3ull);
                float value;
                if (sel == 0u) value = 0.0f;
                else if (sel == 1u) value = -0.0f;
                else value = 0.125f + float((hv >> 8) & 15ull) * 0.0625f;
                mid_host[size_t(r) * VK + k] = value;
            }
        }
    }
    // Sparse rows 6 and 7 exercise zero skipping in the gated kernel.
    for (uint32_t r = 6u; r < 8u; ++r) {
        for (uint32_t k = 0u; k < 64u; ++k) {
            mid_host[size_t(r) * VK + k] = (k % 3u == 0u) ? 0.5f : 0.0f;
        }
    }
    // Special input values. Group 2 remains positive normal for all rows.
    auto set_mid_bits = [&](uint32_t r, uint32_t k, uint32_t bits) {
        mid_host[size_t(r) * VK + k] = bits_to_f32(bits);
    };
    set_mid_bits(0u, 0u, 0x7F800000u);      // +Inf, weight +1.0 at k=0
    set_mid_bits(0u, 2u, 0x80000000u);      // -0.0
    set_mid_bits(0u, 3u, 0x00000001u);      // smallest subnormal
    set_mid_bits(1u, 2u, 0x80000000u);      // -0.0
    set_mid_bits(1u, 3u, 0x00000001u);      // subnormal
    set_mid_bits(2u, 33u, 0x7FC00000u);     // canonical qNaN, weight +1.0
    set_mid_bits(2u, 2u, 0x80000000u);
    set_mid_bits(2u, 3u, 0x00000001u);
    set_mid_bits(3u, 33u, 0x7FC00000u);
    set_mid_bits(3u, 2u, 0x80000000u);
    set_mid_bits(3u, 3u, 0x00000001u);
    set_mid_bits(4u, 2u, 0x80000000u);
    set_mid_bits(4u, 3u, 0x00000001u);
    set_mid_bits(4u, 5u, 0x00000002u);
    set_mid_bits(5u, 2u, 0x80000000u);
    set_mid_bits(5u, 3u, 0x00000001u);
    set_mid_bits(6u, 2u, 0x80000000u);
    set_mid_bits(6u, 3u, 0x00000001u);
    set_mid_bits(7u, 2u, 0x80000000u);
    set_mid_bits(7u, 3u, 0x00000001u);

    if (!bench_hip_ok(hipMemcpy(db.mid, mid_host.data(), mid_host.size() * 4u,
                                hipMemcpyHostToDevice),
                      "verify_copy_mid") ||
        !bench_hip_ok(hipMemcpy(db.route, &table, sizeof(table),
                                hipMemcpyHostToDevice),
                      "verify_copy_route") ||
        !bench_hip_ok(hipMemset(db.glists, 0, size_t(VU) * 32u * VG),
                      "verify_memset_glists_value") ||
        !bench_hip_ok(hipMemset(db.err, 0, 4u), "verify_memset_err_build"))
        return false;

    if (!bench_hip_ok(relu2_launch_bitmask_build_v3(
                          db.mid, db.force, db.safe, db.route, db.masks, db.counts,
                          db.glists, db.err, U_table, VM, VK, VTopK, VU),
                      "verify_launch_build") ||
        !bench_hip_ok(hipDeviceSynchronize(), "verify_sync_build"))
        return false;
    uint32_t build_err = 0u;
    if (!bench_hip_ok(hipMemcpy(&build_err, db.err, 4u, hipMemcpyDeviceToHost),
                      "verify_copy_build_err"))
        return false;

    std::vector<uint32_t> d_masks(size_t(VU) * VG);
    std::vector<uint16_t> d_counts(size_t(VU) * 32u);
    std::vector<uint8_t> d_glists(size_t(VU) * 32u * VG);
    if (!bench_hip_ok(hipMemcpy(d_masks.data(), db.masks, d_masks.size() * 4u,
                                hipMemcpyDeviceToHost),
                      "verify_copy_masks") ||
        !bench_hip_ok(hipMemcpy(d_counts.data(), db.counts, d_counts.size() * 2u,
                                hipMemcpyDeviceToHost),
                      "verify_copy_counts") ||
        !bench_hip_ok(hipMemcpy(d_glists.data(), db.glists, d_glists.size(),
                                hipMemcpyDeviceToHost),
                      "verify_copy_glists"))
        return false;
    std::vector<uint32_t> h_masks(size_t(VU) * VG, 0u);
    std::vector<uint16_t> h_counts(size_t(VU) * 32u, 0u);
    std::vector<uint8_t> h_glists(size_t(VU) * 32u * VG, 0u);
    uint32_t build_diffs = 0u;
    for (uint32_t z = 0u; z < U_table; ++z) {
        const uint32_t eid = uint32_t(table.entries[z].expert_id);
        const uint32_t berr = build_entry_masks_lists_host(
            mid_host.data(), table.entries[z], VM, VK, VTopK, VU,
            force[eid].data(), safe[eid].data(), h_masks.data() + size_t(z) * VG,
            h_counts.data() + size_t(z) * 32u,
            h_glists.data() + size_t(z) * 32u * VG);
        if (berr != kErrNone) ++build_diffs;
    }
    build_diffs += raw_diffs_host(h_masks, d_masks);
    build_diffs += raw_diffs_host(h_counts, d_counts);
    build_diffs += raw_diffs_host(h_glists, d_glists);

    const size_t out_elems = size_t(VRows) * VN;
    std::vector<float> cpu_out(out_elems, 0.0f);
    HostWeightTable wt;
    fill_host_weight_table(wt);
    uint32_t cpu_err = kErrNone;
    for (uint32_t z = 0u; z < U_table; ++z) {
        const uint32_t eid = uint32_t(table.entries[z].expert_id);
        cpu_err |= run_w2_v3_canonical_dense_entry_host(
            mid_host.data(), dense_scales[eid].data(), dense_nibbles[eid].data(),
            table.entries[z], VM, VN, VK, VTopK, VU, wt, cpu_out.data());
    }

    if (!bench_hip_ok(hipMemset(db.out_dense, 0, out_elems * 4u),
                      "verify_memset_dense") ||
        !bench_hip_ok(hipMemset(db.out_gated, 0, out_elems * 4u),
                      "verify_memset_gated") ||
        !bench_hip_ok(hipMemset(db.err, 0, 4u), "verify_memset_err_dense") ||
        !bench_hip_ok(relu2_launch_w2_v3_dense(
                          db.mid, db.nibbles, db.scales, db.route, db.out_dense,
                          db.err, VM, VN, VK, VTopK, VU, U_table),
                      "verify_launch_dense") ||
        !bench_hip_ok(hipDeviceSynchronize(), "verify_sync_dense"))
        return false;
    uint32_t err_dense = 0u;
    if (!bench_hip_ok(hipMemcpy(&err_dense, db.err, 4u, hipMemcpyDeviceToHost),
                      "verify_copy_err_dense"))
        return false;
    if (!bench_hip_ok(hipMemset(db.err, 0, 4u), "verify_memset_err_gated") ||
        !bench_hip_ok(relu2_launch_w2_v3_gated(
                          db.mid, db.nibbles, db.scales, db.route, db.counts,
                          db.glists, db.out_gated, db.err, VM, VN, VK, VTopK, VU,
                          U_table),
                      "verify_launch_gated") ||
        !bench_hip_ok(hipDeviceSynchronize(), "verify_sync_gated"))
        return false;
    uint32_t err_gated = 0u;
    std::vector<float> gpu_dense(out_elems);
    std::vector<float> gpu_gated(out_elems);
    if (!bench_hip_ok(hipMemcpy(&err_gated, db.err, 4u, hipMemcpyDeviceToHost),
                      "verify_copy_err_gated") ||
        !bench_hip_ok(hipMemcpy(gpu_dense.data(), db.out_dense, out_elems * 4u,
                                hipMemcpyDeviceToHost),
                      "verify_copy_out_dense") ||
        !bench_hip_ok(hipMemcpy(gpu_gated.data(), db.out_gated, out_elems * 4u,
                                hipMemcpyDeviceToHost),
                      "verify_copy_out_gated"))
        return false;

    const uint32_t cpu_dense_diffs = bit_diffs_host(cpu_out, gpu_dense, out_elems);
    const uint32_t cpu_gated_diffs = bit_diffs_host(cpu_out, gpu_gated, out_elems);
    const uint32_t dense_gated_diffs = bit_diffs_host(gpu_dense, gpu_gated, out_elems);
    const bool err_match =
        (cpu_err == err_dense) && (cpu_err == err_gated);
    const bool ok = (cpu_dense_diffs == 0u && cpu_gated_diffs == 0u &&
                     dense_gated_diffs == 0u && build_diffs == 0u && build_err == 0u &&
                     err_match);
    std::printf(
        "VERIFY_RESULT cpu_dense_diffs=%u cpu_gated_diffs=%u dense_gated_diffs=%u "
        "build_diffs=%u build_err=%u err_cpu=%u err_dense=%u err_gated=%u "
        "parity=%s\n",
        cpu_dense_diffs, cpu_gated_diffs, dense_gated_diffs, build_diffs, build_err,
        cpu_err, err_dense, err_gated, ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    return ok;
}

void print_usage(const char* argv0) {
    std::printf(
        "usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed AB/BA repetitions per point (default 10, cap 4096)\n"
        "  --warmup N    warmup launches per point (default 2, cap 4096)\n"
        "  --flush-mb N  MALL/L2 flush buffer MiB (default 64, cap 256;\n"
        "                total GPU+host allocation is held under 200 MiB)\n",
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
        if (std::strcmp(a, "--reps") == 0) {
            reps = uint32_t(v);
        } else if (std::strcmp(a, "--warmup") == 0) {
            warmup = uint32_t(v);
        } else if (std::strcmp(a, "--flush-mb") == 0) {
            if (v > 256) {
                std::fprintf(stderr, "BENCH_ARG_BAD %s=%s cap=256\n", a, val);
                return 1;
            }
            flush_mb = uint32_t(v);
        } else {
            std::fprintf(stderr, "BENCH_ARG_UNKNOWN %s\n", a);
            return 1;
        }
    }
    if (reps == 0u) reps = 1u;

    const size_t flush_bytes = size_t(flush_mb) * 1024u * 1024u;
    const size_t fixed_bytes = fixed_gpu_bytes();
    if (fixed_bytes + flush_bytes + kHostReserveBytes >= kAllocLimitBytes) {
        std::fprintf(stderr,
                     "BENCH_MEM_BUDGET fixed_gpu=%zu flush=%zu host_reserve=%zu "
                     "limit=%zu\n",
                     fixed_bytes, flush_bytes, kHostReserveBytes, kAllocLimitBytes);
        return 1;
    }
    const size_t planned = fixed_bytes + flush_bytes + kHostReserveBytes;
    std::printf("BENCH_ALLOC gpu_fixed=%zu flush=%zu host_reserve=%zu total=%zu "
                "total_mib=%.2f limit_mib=200.00\n",
                fixed_bytes, flush_bytes, kHostReserveBytes, planned,
                double(planned) / (1024.0 * 1024.0));

    int dev_count = 0;
    if (!bench_hip_ok(hipGetDeviceCount(&dev_count), "get_device_count") ||
        dev_count <= 0) {
        std::fprintf(stderr, "BENCH_NO_DEVICE\n");
        return 1;
    }
    hipDeviceProp_t prop{};
    if (!bench_hip_ok(hipGetDeviceProperties(&prop, 0), "get_device_properties"))
        return 1;
    if (!bench_hip_ok(hipSetDevice(0), "set_device")) return 1;
    std::printf("BENCH_DEVICE arch=%s N=%u K=%u G=%u arena=%u flush_mb=%u reps=%u "
                "warmup=%u\n",
                prop.gcnArchName, kN, kK, kG, kExpertArena, flush_mb, reps, warmup);

    DeviceBuffers db;
    if (!db.alloc(flush_bytes)) return 1;
    EventPair events;
    if (!bench_hip_ok(hipEventCreate(&events.start), "event_create_start") ||
        !bench_hip_ok(hipEventCreate(&events.stop), "event_create_stop"))
        return 1;

    if (!run_verification(db)) {
        std::fprintf(stderr, "BENCH_VERIFY_FAILED\n");
        return 1;
    }
    if (!upload_weights(db, 0x5151A5A5ull)) return 1;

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
    for (uint32_t cfg = 0u; cfg < 2u; ++cfg) {
        const uint32_t M = Ms[cfg];
        const uint32_t U_target = Us[cfg];
        std::vector<int32_t> ids;
        uint32_t U_host = 0u;
        if (!make_route(M, top_k, U_host, ids) || U_host != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_FAIL M=%u\n", M);
            return 1;
        }
        CompactRouteTable table{};
        uint32_t U_table = 0u;
        const uint32_t rt_err =
            compact_route_table_impl(ids.data(), M, top_k, kExpertArena, &table,
                                     &U_table);
        if (rt_err != kErrNone || U_table != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_IMPL_FAIL err=%u U=%u\n", rt_err,
                         U_table);
            return 1;
        }
        if (!bench_hip_ok(hipMemcpy(db.route, &table, sizeof(table),
                                    hipMemcpyHostToDevice),
                          "copy_route"))
            return 1;

        const uint64_t dense_logical_bytes =
            uint64_t(U_table) * uint64_t(v3_total_bytes(kN, kK));
        uint64_t dense_traffic_bytes = 0u;
        for (uint32_t z = 0u; z < U_table; ++z) {
            uint32_t C, o0, o1, o2, o3;
            entry_active_rows(table.entries[z], top_k, C, o0, o1, o2, o3);
            dense_traffic_bytes +=
                uint64_t(C) * uint64_t(v3_total_bytes(kN, kK));
        }

        for (uint32_t si = 0u; si < 7u; ++si) {
            const double s = svals[si];
            const uint64_t point_seed =
                0xB0000000ull ^ (uint64_t(M) << 20) ^ uint64_t(si * 0x10001u);
            make_mid(mid_host, M * top_k, kK, s, point_seed);
            uint32_t zero_count = 0u;
            for (float x : mid_host)
                if (x == 0.0f) ++zero_count;
            const double zero_frac =
                double(zero_count) / double(mid_host.size());

            if (!bench_hip_ok(hipMemcpy(db.mid, mid_host.data(),
                                        mid_host.size() * 4u,
                                        hipMemcpyHostToDevice),
                              "copy_mid") ||
                !bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err_build"))
                return 1;
            if (!bench_hip_ok(relu2_launch_bitmask_build_v3(
                                  db.mid, db.force, db.safe, db.route, db.masks,
                                  db.counts, db.glists, db.err, U_table, M, kK,
                                  top_k, kExpertArena),
                              "launch_bitmask_build") ||
                !bench_hip_ok(hipDeviceSynchronize(), "sync_after_build"))
                return 1;
            uint32_t build_err_host = 0u;
            if (!bench_hip_ok(hipMemcpy(&build_err_host, db.err, 4u,
                                        hipMemcpyDeviceToHost),
                              "copy_build_err"))
                return 1;

            if (!bench_hip_ok(hipMemset(db.out_dense, 0, out_elems * 4u),
                              "memset_dense") ||
                !bench_hip_ok(hipMemset(db.out_gated, 0, out_elems * 4u),
                              "memset_gated") ||
                !bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err_parity"))
                return 1;
            if (!bench_hip_ok(relu2_launch_w2_v3_dense(
                                  db.mid, db.nibbles, db.scales, db.route,
                                  db.out_dense, db.err, M, kN, kK, top_k,
                                  kExpertArena, U_table),
                              "launch_dense_parity") ||
                !bench_hip_ok(relu2_launch_w2_v3_gated(
                                  db.mid, db.nibbles, db.scales, db.route,
                                  db.counts, db.glists, db.out_gated, db.err, M, kN,
                                  kK, top_k, kExpertArena, U_table),
                              "launch_gated_parity") ||
                !bench_hip_ok(hipDeviceSynchronize(), "sync_parity"))
                return 1;
            uint32_t err_host = 0u;
            dense_out_host.resize(out_elems);
            gated_out_host.resize(out_elems);
            if (!bench_hip_ok(hipMemcpy(&err_host, db.err, 4u,
                                        hipMemcpyDeviceToHost),
                              "copy_err") ||
                !bench_hip_ok(hipMemcpy(dense_out_host.data(), db.out_dense,
                                        out_elems * 4u, hipMemcpyDeviceToHost),
                              "copy_out_dense") ||
                !bench_hip_ok(hipMemcpy(gated_out_host.data(), db.out_gated,
                                        out_elems * 4u, hipMemcpyDeviceToHost),
                              "copy_out_gated") ||
                !bench_hip_ok(hipMemcpy(masks_host.data(), db.masks,
                                        size_t(U_table) * kG * 4u,
                                        hipMemcpyDeviceToHost),
                              "copy_masks") ||
                !bench_hip_ok(hipMemcpy(counts_host.data(), db.counts,
                                        size_t(U_table) * 32u * 2u,
                                        hipMemcpyDeviceToHost),
                              "copy_counts"))
                return 1;
            const uint32_t pdiff =
                bit_diffs_host(dense_out_host, gated_out_host, out_elems);
            const bool parity_ok =
                (pdiff == 0u && err_host == 0u && build_err_host == 0u);
            ++total_parity_points;
            if (!parity_ok) all_parity_ok = false;

            uint64_t act_neurons = 0u;
            uint64_t act_groups = 0u;
            uint64_t pass_nibble_bytes = 0u;
            for (uint32_t z = 0u; z < U_table; ++z) {
                uint64_t az = 0u;
                for (uint32_t j = 0u; j < 32u; ++j)
                    az += uint64_t(counts_host[size_t(z) * 32u + j]);
                act_neurons += az;
                uint32_t C, o0, o1, o2, o3;
                entry_active_rows(table.entries[z], top_k, C, o0, o1, o2, o3);
                pass_nibble_bytes +=
                    uint64_t(C) * az * uint64_t(kN / 2u);
                for (uint32_t g = 0u; g < kG; ++g)
                    if (masks_host[size_t(z) * kG + g] != 0u) ++act_groups;
            }
            const uint64_t gated_bytes =
                act_neurons * uint64_t(kN / 2u) + act_groups * uint64_t(kN) +
                uint64_t(U_table) * 64u + act_neurons;
            const uint64_t gated_traffic_bytes =
                pass_nibble_bytes + act_groups * uint64_t(kN) +
                uint64_t(U_table) * 64u + act_neurons;
            const double byte_reduction =
                100.0 * (1.0 - double(gated_bytes) / double(dense_logical_bytes));

            for (uint32_t w = 0u; w < warmup; ++w) {
                if (!bench_hip_ok(relu2_launch_w2_v3_dense(
                                      db.mid, db.nibbles, db.scales, db.route,
                                      db.out_dense, db.err, M, kN, kK, top_k,
                                      kExpertArena, U_table),
                                  "warmup_dense") ||
                    !bench_hip_ok(relu2_launch_w2_v3_gated(
                                      db.mid, db.nibbles, db.scales, db.route,
                                      db.counts, db.glists, db.out_gated, db.err, M,
                                      kN, kK, top_k, kExpertArena, U_table),
                                  "warmup_gated"))
                    return 1;
            }

            std::vector<float> dense_ms;
            std::vector<float> gated_ms;
            dense_ms.reserve(reps);
            gated_ms.reserve(reps);
            for (uint32_t r = 0u; r < reps; ++r) {
                const bool dense_first = ((r & 1u) == 0u);
                for (uint32_t arm = 0u; arm < 2u; ++arm) {
                    const bool run_dense = (arm == 0u) ? dense_first : !dense_first;
                    if (!launch_flush(db)) return 1;
                    if (!bench_hip_ok(hipEventRecord(events.start, nullptr),
                                      "record_start"))
                        return 1;
                    hipError_t le = hipSuccess;
                    if (run_dense) {
                        le = relu2_launch_w2_v3_dense(
                            db.mid, db.nibbles, db.scales, db.route, db.out_dense,
                            db.err, M, kN, kK, top_k, kExpertArena, U_table);
                    } else {
                        le = relu2_launch_w2_v3_gated(
                            db.mid, db.nibbles, db.scales, db.route, db.counts,
                            db.glists, db.out_gated, db.err, M, kN, kK, top_k,
                            kExpertArena, U_table);
                    }
                    if (!bench_hip_ok(le, run_dense ? "timed_dense" : "timed_gated") ||
                        !bench_hip_ok(hipEventRecord(events.stop, nullptr),
                                      "record_stop") ||
                        !bench_hip_ok(hipEventSynchronize(events.stop), "sync_event"))
                        return 1;
                    float ms = 0.0f;
                    if (!bench_hip_ok(hipEventElapsedTime(&ms, events.start,
                                                          events.stop),
                                      "elapsed"))
                        return 1;
                    if (run_dense) dense_ms.push_back(ms);
                    else gated_ms.push_back(ms);
                }
            }

            double build_sum_ms = 0.0;
            for (uint32_t r = 0u; r < reps; ++r) {
                if (!launch_flush(db)) return 1;
                if (!bench_hip_ok(hipEventRecord(events.start, nullptr),
                                  "build_start"))
                    return 1;
                const hipError_t le = relu2_launch_bitmask_build_v3(
                    db.mid, db.force, db.safe, db.route, db.masks, db.counts,
                    db.glists, db.err, U_table, M, kK, top_k, kExpertArena);
                if (!bench_hip_ok(le, "timed_build") ||
                    !bench_hip_ok(hipEventRecord(events.stop, nullptr),
                                  "build_stop") ||
                    !bench_hip_ok(hipEventSynchronize(events.stop),
                                  "sync_build_timing"))
                    return 1;
                float ms = 0.0f;
                if (!bench_hip_ok(hipEventElapsedTime(&ms, events.start,
                                                      events.stop),
                                  "elapsed_build"))
                    return 1;
                build_sum_ms += double(ms);
            }
            const double build_ms = build_sum_ms / double(reps);

            const double d_med = median_of(dense_ms);
            const double g_med = median_of(gated_ms);
            const double d_mean = mean_of(dense_ms);
            const double g_mean = mean_of(gated_ms);
            const double speedup = (g_med > 0.0) ? d_med / g_med : 0.0;
            const double dense_gbps =
                (d_med > 0.0) ? double(dense_logical_bytes) / (d_med * 1.0e6) : 0.0;
            const double dense_traffic_gbps =
                (d_med > 0.0) ? double(dense_traffic_bytes) / (d_med * 1.0e6) : 0.0;
            const double gated_gbps =
                (g_med > 0.0) ? double(gated_bytes) / (g_med * 1.0e6) : 0.0;
            const double gated_traffic_gbps =
                (g_med > 0.0)
                    ? double(gated_traffic_bytes) / (g_med * 1.0e6)
                    : 0.0;
            std::printf(
                "RESULT M=%u U=%u s=%.2f zero_frac=%.4f dense_ms=%.4f "
                "gated_ms=%.4f speedup=%.3f dense_mean=%.4f gated_mean=%.4f "
                "build_ms=%.5f dense_bytes=%llu dense_traffic_bytes=%llu "
                "gated_bytes=%llu gated_traffic_bytes=%llu byte_reduction=%.2f "
                "parity_diffs=%u err=%u build_err=%u dense_gbps=%.2f "
                "dense_traffic_gbps=%.2f gated_gbps=%.2f gated_traffic_gbps=%.2f "
                "verdict=%s\n",
                M, U_target, s, zero_frac, d_med, g_med, speedup, d_mean, g_mean,
                build_ms,
                static_cast<unsigned long long>(dense_logical_bytes),
                static_cast<unsigned long long>(dense_traffic_bytes),
                static_cast<unsigned long long>(gated_bytes),
                static_cast<unsigned long long>(gated_traffic_bytes), byte_reduction,
                pdiff, err_host, build_err_host, dense_gbps, dense_traffic_gbps,
                gated_gbps, gated_traffic_gbps, parity_ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    std::printf("SWEEP_END parity_points=%u parity=%s\n", total_parity_points,
                all_parity_ok ? "PASS" : "FAIL");
    return all_parity_ok ? 0 : 1;
}
