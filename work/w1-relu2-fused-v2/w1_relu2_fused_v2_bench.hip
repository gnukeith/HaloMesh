// Cold-cache AB/BA microbenchmark for the LD-DEC12 v2 fused W1 + relu2 +
// bitmask kernel (pure VALU E2M1 decode, zero ds_bpermute/LDS/shuffle LUT).
//
// Sweeps M=4,U=36 and M=1,U=10 across s in {0.0, 0.70, 0.85, 0.90} on the
// verified Flash W1 TP-3 shard geometry (N=2400, K=1536, G=48, NG=75).
// Each s point uses deterministic positive latent x and per-neuron sign
// controlled MXFP4 weights so exactly round(s*N) output neurons per expert
// activate to +0.0f and the rest stay strictly positive (same exact-zero
// convention as the W2 v2 sweep).
//
// Arms (AB/BA alternating per rep; 64 MiB MALL/L2 flush + sync before EVERY
// timed launch):
//   unfused = w1_relu2_unfused_v2_kernel + w1_bitmask_build_v2_kernel
//   fused   = w1_relu2_fused_v2_kernel (mid + active/force masks in one launch)
// The standalone builder is also timed separately as build_ms.
//
// Parity gate (full geometry, every sweep point and special phase):
//   * CPU reference vs unfused GPU and fused GPU on mid, active_mask,
//     force_mask and d_err, bit for bit;
//   * (active_mask | force_mask) equals the exact relu2_w2_v2 standalone
//     bitmask_build mask word bit for bit;
//   * dedicated special phase with scales {0, 253, 254, 255}, nibbles 0/8,
//     x in {+0, -0, subnormal, finite, qNaN, sNaN, +Inf, -Inf}.
//
// Peak explicit GPU + host allocation is compile-time bounded under 200 MiB
// including a --flush-mb 128 flush buffer.
//
// Cross-build on dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o w1_relu2_fused_v2_bench w1_relu2_fused_v2_bench.hip
// Mock host/device syntax check (no hipcc/GPU):
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -Imock_hip -I. \
//     -Wall -Wextra -Wpedantic -Wshadow -Werror w1_relu2_fused_v2_bench.hip
//   clang++ -x c++ -std=c++20 -fsyntax-only -D__HIPCC__ -D__HIP_DEVICE_COMPILE__ \
//     -D__AMDGCN_WAVEFRONT_SIZE__=32 -Imock_hip -I. -Wall -Wextra -Wpedantic \
//     -Wshadow -Werror w1_relu2_fused_v2_bench.hip

#include <hip/hip_runtime.h>

#include "w1_relu2_fused_v2_gfx1151.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace w1fused_v2;

namespace {

constexpr uint32_t kN = kFlashW1Neurons;        // 2400
constexpr uint32_t kK = kFlashW1Latent;         // 1536
constexpr uint32_t kNG = kFlashW1NeuronGroups;  // 75
constexpr uint32_t kG = kFlashW1Groups;         // 48
constexpr uint32_t kArena = kFlashArenaExperts; // 36
constexpr uint32_t kTopKUsed = 10u;
constexpr uint32_t kMaxRows = kMaxWindowTokens * kTopK;  // 40
constexpr uint32_t kMaxU = kMaxCompactEntries;           // 40
constexpr uint32_t kMaxFlushMb = 128u;
constexpr uint32_t kMaxReps = 4096u;

// Explicit allocation budget (bytes). Worst case is --flush-mb 128.
constexpr size_t kGpuNibbles = size_t(kArena) * kFlashW1NibbleBytes;
constexpr size_t kGpuScales = size_t(kArena) * kFlashW1ScaleBytes;
constexpr size_t kGpuX = size_t(kMaxWindowTokens) * kK * 4u;
constexpr size_t kGpuMid = size_t(kMaxRows) * kN * 4u;
constexpr size_t kGpuForceStatic = size_t(kArena) * kNG * 4u;
constexpr size_t kGpuMask = size_t(kMaxU) * kNG * 4u;
constexpr size_t kGpuSmall = sizeof(CompactRouteTable) + 16u;
constexpr size_t kGpuFlushMax = size_t(kMaxFlushMb) * 1024u * 1024u;
constexpr size_t kGpuTotalMax = kGpuNibbles + kGpuScales + kGpuX + kGpuMid +
                                kGpuForceStatic + 2u * kGpuMask + kGpuSmall +
                                kGpuFlushMax;
// Host live bound (exact worst case): one packed expert buffer, 3 mid vectors
// (oracle/readback/unfused snapshot), 7 mask vectors (active/force x
// oracle/read/unfused + W2 reference), static force upload copy, x, route
// table, ids vector (kMaxRows ints), and two timing vectors at --reps 4096.
constexpr size_t kHostBound =
    size_t(kFlashW1ExpertBytes) + 3u * kGpuMid + 7u * kGpuMask +
    kGpuForceStatic + kGpuX + sizeof(CompactRouteTable) +
    size_t(kMaxRows) * sizeof(int32_t) +
    2u * size_t(kMaxReps) * sizeof(float) + 64u;
constexpr size_t kMiB = 1024u * 1024u;
static_assert(kGpuTotalMax + kHostBound < 200u * kMiB,
              "peak explicit GPU + host allocation must be < 200 MiB");

__global__ void w1_flush_kernel(uint32_t* __restrict__ buf, uint32_t n) {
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

struct DeviceBuffers {
    uint8_t* nibbles = nullptr;
    uint8_t* scales = nullptr;
    float* x = nullptr;
    CompactRouteTable* route = nullptr;
    float* mid = nullptr;
    uint32_t* force_static = nullptr;
    uint32_t* active_mask = nullptr;
    uint32_t* force_mask = nullptr;
    uint32_t* err = nullptr;
    uint32_t* flush = nullptr;
    uint32_t flush_u32 = 0u;

    DeviceBuffers() = default;
    DeviceBuffers(const DeviceBuffers&) = delete;
    DeviceBuffers& operator=(const DeviceBuffers&) = delete;
    ~DeviceBuffers() { release(); }

    bool alloc(uint32_t flush_mb) {
        flush_u32 = uint32_t((size_t(flush_mb) * kMiB) / 4u);
        const bool ok =
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&nibbles), kGpuNibbles),
                         "malloc_nibbles") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&scales), kGpuScales),
                         "malloc_scales") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&x), kGpuX),
                         "malloc_x") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&route),
                                   sizeof(CompactRouteTable)),
                         "malloc_route") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&mid), kGpuMid),
                         "malloc_mid") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&force_static),
                                   kGpuForceStatic),
                         "malloc_force_static") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&active_mask), kGpuMask),
                         "malloc_active_mask") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&force_mask), kGpuMask),
                         "malloc_force_mask") &&
            bench_hip_ok(hipMalloc(reinterpret_cast<void**>(&err), 4u), "malloc_err");
        if (!ok) return false;
        if (flush_u32 > 0u) {
            if (!bench_hip_ok(
                    hipMalloc(reinterpret_cast<void**>(&flush),
                              size_t(flush_u32) * 4u),
                    "malloc_flush"))
                return false;
        }
        return true;
    }

    void release() {
        (void)hipFree(nibbles);
        (void)hipFree(scales);
        (void)hipFree(x);
        (void)hipFree(route);
        (void)hipFree(mid);
        (void)hipFree(force_static);
        (void)hipFree(active_mask);
        (void)hipFree(force_mask);
        (void)hipFree(err);
        (void)hipFree(flush);
        nibbles = nullptr;
        scales = nullptr;
        x = nullptr;
        route = nullptr;
        mid = nullptr;
        force_static = nullptr;
        active_mask = nullptr;
        force_mask = nullptr;
        err = nullptr;
        flush = nullptr;
    }
};

struct EventPair {
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    ~EventPair() {
        if (start != nullptr) (void)hipEventDestroy(start);
        if (stop != nullptr) (void)hipEventDestroy(stop);
    }
    bool create() {
        return bench_hip_ok(hipEventCreate(&start), "event_create_start") &&
               bench_hip_ok(hipEventCreate(&stop), "event_create_stop");
    }
};

struct HostBuffers {
    std::vector<uint8_t> packed_nibbles;
    std::vector<uint8_t> packed_scales;
    std::vector<float> x;
    std::vector<float> oracle_mid;
    std::vector<float> read_mid;
    std::vector<uint32_t> oracle_active;
    std::vector<uint32_t> oracle_force;
    std::vector<float> unfused_mid;
    std::vector<uint32_t> unfused_active;
    std::vector<uint32_t> unfused_force;
    std::vector<uint32_t> read_active;
    std::vector<uint32_t> read_force;
    std::vector<uint32_t> w2_ref;
    std::vector<uint32_t> force_static;
    HostBuffers()
        : packed_nibbles(kFlashW1NibbleBytes),
          packed_scales(kFlashW1ScaleBytes),
          x(size_t(kMaxWindowTokens) * kK),
          oracle_mid(size_t(kMaxRows) * kN),
          read_mid(size_t(kMaxRows) * kN),
          oracle_active(size_t(kMaxU) * kNG),
          oracle_force(size_t(kMaxU) * kNG),
          unfused_mid(size_t(kMaxRows) * kN),
          unfused_active(size_t(kMaxU) * kNG),
          unfused_force(size_t(kMaxU) * kNG),
          read_active(size_t(kMaxU) * kNG),
          read_force(size_t(kMaxU) * kNG),
          w2_ref(size_t(kMaxU) * kNG),
          force_static(size_t(kArena) * kNG) {}
};

// Deterministic route fixtures:
//   M=1, top_k=10 -> U=10 (experts 0..9, one token)
//   M=4, top_k=10 -> U=36 (32 entries C=1 + 4 entries C=2; 40 selections)
bool make_route(uint32_t M, uint32_t top_k, uint32_t& U_out, std::vector<int32_t>& ids) {
    ids.clear();
    ids.reserve(size_t(M) * size_t(top_k));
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

// Positive x in [0.001, 0.01675] so sign-controlled weights yield exact
// per-neuron activation zeros and moderate positive activations.
void make_x_sweep(HostBuffers& hb, uint32_t M, uint64_t seed) {
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < kK; ++k) {
            const uint32_t h = uint32_t(sm64(seed ^ (uint64_t(m) << 32) ^ k));
            hb.x[size_t(m) * kK + k] = 0.001f + float(h & 63u) * 0.00025f;
        }
    }
}

void make_x_special(HostBuffers& hb, uint32_t M, uint64_t seed) {
    auto finite_val = [&](uint32_t m, uint32_t k) {
        const uint32_t h = uint32_t(sm64(seed ^ (uint64_t(m) << 40) ^ k));
        const float mag = 0.125f + float(h & 63u) * 0.01f;
        return ((h >> 8) & 1u) != 0u ? mag : -mag;
    };
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t k = 0u; k < kK; ++k)
            hb.x[size_t(m) * kK + k] = finite_val(m, k);
    // Token 0 stays finite: +0, -0, subnormal, finite mixed values.
    hb.x[0] = 0.0f;
    hb.x[1] = -0.0f;
    hb.x[2] = std::numeric_limits<float>::denorm_min();
    hb.x[3] = 1.0f;
    hb.x[4] = -1.0f;
    hb.x[5] = -0.25f;
    hb.x[6] = 2.0f;
    hb.x[7] = 0.5f;
    if (M >= 2u) {
        const size_t r = size_t(1u) * kK;
        hb.x[r + 0] = -0.0f;
        hb.x[r + 1] = 0.5f;
        hb.x[r + 2] = bits_to_f32(0x7FC00000u);
        hb.x[r + 3] = std::numeric_limits<float>::infinity();
        hb.x[r + 4] = -std::numeric_limits<float>::infinity();
        hb.x[r + 5] = bits_to_f32(0x7F800001u);
        hb.x[r + 6] = 1.0f;
    } else {
        // M=1: the only token carries the non-finite inputs.
        hb.x[0] = -0.0f;
        hb.x[1] = 0.5f;
        hb.x[2] = bits_to_f32(0x7FC00000u);
        hb.x[3] = std::numeric_limits<float>::infinity();
        hb.x[4] = -std::numeric_limits<float>::infinity();
        hb.x[5] = bits_to_f32(0x7F800001u);
        hb.x[6] = 1.0f;
    }
}

void set_tile_nibble(uint8_t* pn, uint32_t ng, uint32_t b, uint32_t lane, uint32_t j,
                     uint8_t nib) {
    const size_t off = (size_t(ng) * kG + b) * 512u + size_t(lane) * 16u;
    uint8_t* byte = pn + off + (j >> 1);
    const uint32_t shift = (j & 1u) * 4u;
    *byte = uint8_t((*byte & ~(uint8_t(0x0Fu) << shift)) | uint8_t((nib & 0x0Fu) << shift));
}

// Normal fixture: exact round(s*N) zero-activation neurons per expert.
// Special fixture: finite random nibbles, then injected special scales
// {0, 253, 254, 255} with overflow nibbles and canonical nibble 0/8.
void build_fixture_expert(uint8_t* pn, uint8_t* ps, uint32_t eid, double s,
                          uint64_t seed, bool special) {
    std::memset(pn, 0, kFlashW1NibbleBytes);
    std::memset(ps, 0, kFlashW1ScaleBytes);
    if (special) {
        for (uint32_t ng = 0u; ng < kNG; ++ng) {
            for (uint32_t b = 0u; b < kG; ++b) {
                for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                    const size_t tile = size_t(ng) * kG + b;
                    const uint64_t h =
                        seed ^ (uint64_t(eid) << 32) ^ (tile * 32u + lane);
                    const uint64_t r = sm64(h);
                    for (uint32_t q = 0u; q < 16u; ++q)
                        pn[(tile * 32u + lane) * 16u + q] =
                            uint8_t(sm64(r + q) & 0xFFu);
                    ps[tile * 32u + lane] = uint8_t(120u + (sm64(r + 17u) % 6u));
                }
            }
        }
        // Inject special scales across all experts (nibble 0/8 preserved).
        const uint32_t n0 = 0u, n1 = 1u, n2 = 2u, n3 = 3u;
        const uint32_t n4 = 10u * 32u + 5u, n5 = 20u * 32u + 7u;
        auto set_scale = [&](uint32_t n, uint32_t b, uint8_t sc) {
            const uint32_t ng = n >> 5u, lane = n & 31u;
            ps[(size_t(ng) * kG + b) * 32u + lane] = sc;
        };
        set_scale(n0, 0u, 0u);
        set_scale(n1, 0u, 253u);
        set_scale(n2, 0u, 254u);
        set_scale(n3, 0u, 255u);
        set_scale(n4, 1u, 255u);
        set_scale(n5, 2u, 0u);
        // Force overflow at scales 253/254 (E2M1 6.0 = nibble 7, and -6.0 = 15).
        for (uint32_t n = 1u; n <= 2u; ++n) {
            const uint32_t ng = n >> 5u, lane = n & 31u;
            set_tile_nibble(pn, ng, 0u, lane, 0u, 7u);
            set_tile_nibble(pn, ng, 0u, lane, 4u, 15u);
            set_tile_nibble(pn, ng, 0u, lane, 8u, 0u);
            set_tile_nibble(pn, ng, 0u, lane, 9u, 8u);
        }
        return;
    }
    const uint32_t zeros = uint32_t(std::llround(s * double(kN)));
    const uint32_t active_count = kN > zeros ? kN - zeros : 0u;
    uint32_t mult =
        (uint32_t(sm64(seed ^ (uint64_t(eid) * 0x9E3779B97F4A7C15ull)) & 0x7FFFFFFFull)) |
        1u;
    while (gcd_u32(mult, kN) != 1u) mult += 2u;
    const uint32_t offset =
        uint32_t(sm64(seed + uint64_t(eid) * 0x100000001ull + 7u) % uint64_t(kN));
    for (uint32_t ng = 0u; ng < kNG; ++ng) {
        for (uint32_t b = 0u; b < kG; ++b) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t n = ng * kLanes + lane;
                const uint32_t rank =
                    uint32_t((uint64_t(n) * uint64_t(mult) + uint64_t(offset)) %
                             uint64_t(kN));
                const bool active = rank < active_count;
                const size_t tile = size_t(ng) * kG + b;
                const uint64_t h = sm64(seed ^ (uint64_t(eid) << 40) ^
                                        (uint64_t(tile) * 32u + lane));
                uint8_t* dst = pn + (tile * 32u + lane) * 16u;
                for (uint32_t q = 0u; q < 16u; ++q) dst[q] = 0u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t m = uint8_t(1u + (sm64(h + j) % 7ull));
                    const uint8_t nib = uint8_t((active ? 0u : 8u) | m);
                    dst[j >> 1] = uint8_t(dst[j >> 1] | uint8_t(nib << ((j & 1u) * 4u)));
                }
                ps[tile * 32u + lane] = uint8_t(116u + (sm64(h ^ 0x55ull) % 3u));
            }
        }
    }
}

uint32_t float_bits_diffs(const std::vector<float>& a, const std::vector<float>& b,
                          size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0; i < n; ++i)
        if (f32_to_bits(a[i]) != f32_to_bits(b[i])) ++d;
    return d;
}

uint32_t u32_diffs(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                   size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) ++d;
    return d;
}

uint32_t count_neg_zero(const std::vector<float>& a, size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0; i < n; ++i)
        if (f32_to_bits(a[i]) == 0x80000000u) ++d;
    return d;
}

// Upload one expert and compute the CPU oracle for every route entry using it.
bool upload_expert_and_oracle(DeviceBuffers& db, HostBuffers& hb,
                              const CompactRouteTable& table, uint32_t U, uint32_t M,
                              uint32_t top_k, uint32_t eid, double s, uint64_t seed,
                              bool special, uint32_t& oracle_err, uint64_t& active_pop) {
    build_fixture_expert(hb.packed_nibbles.data(), hb.packed_scales.data(), eid, s,
                         seed, special);
    const size_t n_off = size_t(eid) * kFlashW1NibbleBytes;
    const size_t s_off = size_t(eid) * kFlashW1ScaleBytes;
    if (!bench_hip_ok(hipMemcpy(db.nibbles + n_off, hb.packed_nibbles.data(),
                                kFlashW1NibbleBytes, hipMemcpyHostToDevice),
                      "copy_nibbles") ||
        !bench_hip_ok(hipMemcpy(db.scales + s_off, hb.packed_scales.data(),
                                kFlashW1ScaleBytes, hipMemcpyHostToDevice),
                      "copy_scales"))
        return false;
    const uint32_t* force_e = hb.force_static.data() + size_t(eid) * kNG;
    bool found = false;
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry& e = table.entries[z];
        if (e.expert_id != uint16_t(eid)) continue;
        found = true;
        oracle_err |= w1_entry_reference_host(
            hb.packed_nibbles.data(), hb.packed_scales.data(), force_e, hb.x.data(), e,
            M, kN, kK, top_k, kArena, hb.oracle_mid.data(),
            hb.oracle_active.data() + size_t(z) * kNG,
            hb.oracle_force.data() + size_t(z) * kNG);
        for (uint32_t g = 0u; g < kNG; ++g)
            active_pop += uint32_t(__builtin_popcount(
                hb.oracle_active[size_t(z) * kNG + g]));
    }
    return found;
}

struct ParityDiffs {
    uint32_t unfused_mid = 0u, fused_mid = 0u;
    uint32_t unfused_active = 0u, fused_active = 0u;
    uint32_t unfused_force = 0u, fused_force = 0u;
    uint32_t uf_f_mid = 0u, uf_f_active = 0u, uf_f_force = 0u;
    uint32_t w2mask = 0u;
    uint32_t neg_zero = 0u;
    uint32_t err_unfused = 0u, err_fused = 0u, err_oracle = 0u;
    uint32_t err_unfused_diff = 0u, err_fused_diff = 0u, uf_f_err = 0u;
    bool ok() const {
        return unfused_mid == 0u && fused_mid == 0u && unfused_active == 0u &&
               fused_active == 0u && unfused_force == 0u && fused_force == 0u &&
               uf_f_mid == 0u && uf_f_active == 0u && uf_f_force == 0u &&
               w2mask == 0u && neg_zero == 0u && err_unfused_diff == 0u &&
               err_fused_diff == 0u && uf_f_err == 0u;
    }
};

// Run unfused and fused once each (cold-ish, outputs zeroed), compare both
// against the CPU oracle and the W2 v2 mask contract.
bool run_parity_point(DeviceBuffers& db, HostBuffers& hb, const CompactRouteTable& table,
                      uint32_t U, uint32_t M, uint32_t top_k, uint32_t oracle_err,
                      ParityDiffs& diffs) {
    const size_t mid_elems = size_t(M) * top_k * kN;
    const size_t mask_elems = size_t(U) * kNG;
    // W2 v2 standalone bitmask_build mask reference from CPU oracle mid.
    build_w2_v2_masks_host(hb.oracle_mid.data(), hb.force_static.data(), table, U, M,
                           kN, top_k, kArena, hb.w2_ref.data());
    diffs = ParityDiffs{};
    diffs.err_oracle = oracle_err;
    for (uint32_t arm = 0u; arm < 2u; ++arm) {
        const bool fused = (arm == 1u);
        if (!bench_hip_ok(hipMemset(db.mid, 0, kGpuMid), "memset_mid") ||
            !bench_hip_ok(hipMemset(db.active_mask, 0, kGpuMask), "memset_active") ||
            !bench_hip_ok(hipMemset(db.force_mask, 0, kGpuMask), "memset_force") ||
            !bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err"))
            return false;
        if (fused) {
            if (!bench_hip_ok(w1_launch_fused(
                                  db.x, db.nibbles, db.scales, db.force_static, db.route,
                                  db.mid, db.active_mask, db.force_mask, db.err, U, M,
                                  kN, kK, top_k, kArena),
                              "parity_fused"))
                return false;
        } else {
            if (!bench_hip_ok(w1_launch_unfused(db.x, db.nibbles, db.scales, db.route,
                                                db.mid, db.err, U, M, kN, kK, top_k,
                                                kArena),
                              "parity_unfused_w1") ||
                !bench_hip_ok(w1_launch_bitmask_build(
                                  db.mid, db.force_static, db.route, db.active_mask,
                                  db.force_mask, db.err, U, M, kN, top_k, kArena),
                              "parity_builder"))
                return false;
        }
        if (!bench_hip_ok(hipDeviceSynchronize(), "parity_sync")) return false;
        uint32_t err_host = 0u;
        if (!bench_hip_ok(hipMemcpy(hb.read_mid.data(), db.mid, mid_elems * 4u,
                                    hipMemcpyDeviceToHost),
                          "copy_mid") ||
            !bench_hip_ok(hipMemcpy(hb.read_active.data(), db.active_mask,
                                    mask_elems * 4u, hipMemcpyDeviceToHost),
                          "copy_active") ||
            !bench_hip_ok(hipMemcpy(hb.read_force.data(), db.force_mask,
                                    mask_elems * 4u, hipMemcpyDeviceToHost),
                          "copy_force") ||
            !bench_hip_ok(hipMemcpy(&err_host, db.err, 4u, hipMemcpyDeviceToHost),
                          "copy_err"))
            return false;
        const uint32_t md = float_bits_diffs(hb.oracle_mid, hb.read_mid, mid_elems);
        const uint32_t ad = u32_diffs(hb.oracle_active, hb.read_active, mask_elems);
        const uint32_t fd = u32_diffs(hb.oracle_force, hb.read_force, mask_elems);
        uint32_t w2d = 0u;
        for (size_t i = 0; i < mask_elems; ++i)
            if ((hb.read_active[i] | hb.read_force[i]) != hb.w2_ref[i]) ++w2d;
        diffs.neg_zero += count_neg_zero(hb.read_mid, mid_elems);
        if (fused) {
            diffs.fused_mid = md;
            diffs.fused_active = ad;
            diffs.fused_force = fd;
            diffs.err_fused = err_host;
            diffs.err_fused_diff = (err_host != oracle_err) ? 1u : 0u;
            // Direct unfused-vs-fused bit-exact comparison.
            diffs.uf_f_mid =
                float_bits_diffs(hb.unfused_mid, hb.read_mid, mid_elems);
            diffs.uf_f_active =
                u32_diffs(hb.unfused_active, hb.read_active, mask_elems);
            diffs.uf_f_force =
                u32_diffs(hb.unfused_force, hb.read_force, mask_elems);
            diffs.uf_f_err = (diffs.err_unfused != err_host) ? 1u : 0u;
        } else {
            diffs.unfused_mid = md;
            diffs.unfused_active = ad;
            diffs.unfused_force = fd;
            diffs.err_unfused = err_host;
            diffs.err_unfused_diff = (err_host != oracle_err) ? 1u : 0u;
            std::copy(hb.read_mid.begin(), hb.read_mid.begin() + mid_elems,
                      hb.unfused_mid.begin());
            std::copy(hb.read_active.begin(), hb.read_active.begin() + mask_elems,
                      hb.unfused_active.begin());
            std::copy(hb.read_force.begin(), hb.read_force.begin() + mask_elems,
                      hb.unfused_force.begin());
        }
        diffs.w2mask += w2d;
    }
    return true;
}

void print_usage(const char* argv0) {
    std::printf(
        "usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed AB/BA repetitions per point (default 10, >=1)\n"
        "  --warmup N    warmup launches per point (default 2)\n"
        "  --flush-mb N  MALL/L2 flush buffer MiB (default 64, max 128)\n",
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
        if (end == val || end == nullptr || *end != '\0' || v < 0 || v > 4096) {
            std::fprintf(stderr, "BENCH_ARG_BAD %s=%s\n", a, val);
            return 1;
        }
        if (std::strcmp(a, "--reps") == 0) {
            if (v < 1) {
                std::fprintf(stderr, "BENCH_ARG_BAD %s=%s\n", a, val);
                return 1;
            }
            reps = uint32_t(v);
        } else if (std::strcmp(a, "--warmup") == 0) {
            warmup = uint32_t(v);
        } else if (std::strcmp(a, "--flush-mb") == 0) {
            if (v > long(kMaxFlushMb)) {
                std::fprintf(stderr, "BENCH_ARG_BAD %s=%s (max %u)\n", a, val,
                             kMaxFlushMb);
                return 1;
            }
            flush_mb = uint32_t(v);
        } else {
            std::fprintf(stderr, "BENCH_ARG_UNKNOWN %s\n", a);
            return 1;
        }
    }

    int dev_count = 0;
    if (!bench_hip_ok(hipGetDeviceCount(&dev_count), "get_device_count") ||
        dev_count <= 0) {
        std::fprintf(stderr, "BENCH_NO_DEVICE\n");
        return 1;
    }
    hipDeviceProp_t prop{};
    if (!bench_hip_ok(hipGetDeviceProperties(&prop, 0), "get_device_props") ||
        !bench_hip_ok(hipSetDevice(0), "set_device"))
        return 1;
    std::printf(
        "BENCH_DEVICE arch=%s N=%u K=%u NG=%u G=%u arena=%u flush_mb=%u reps=%u "
        "warmup=%u\n",
        prop.gcnArchName, kN, kK, kNG, kG, kArena, flush_mb, reps, warmup);

    DeviceBuffers db;
    if (!db.alloc(flush_mb)) return 1;
    EventPair ev;
    if (!ev.create()) return 1;
    HostBuffers hb;
    for (size_t i = 0; i < hb.force_static.size(); ++i)
        hb.force_static[i] = uint32_t(sm64(0x5EEDull + i)) & 0x00000001u;
    if (!bench_hip_ok(hipMemcpy(db.force_static, hb.force_static.data(),
                                size_t(kArena) * kNG * 4u, hipMemcpyHostToDevice),
                      "copy_force_static"))
        return 1;

    const double svals[4] = {0.0, 0.70, 0.85, 0.90};
    const uint32_t Ms[2] = {4u, 1u};
    const uint32_t Us[2] = {36u, 10u};
    const size_t weight_bytes_scale = size_t(kFlashW1ExpertBytes);

    bool all_parity_ok = true;
    uint32_t parity_points = 0u;
    bool rc_ok = true;

    auto flush_and_sync = [&]() -> bool {
        if (db.flush != nullptr && db.flush_u32 > 0u) {
            const uint32_t gx =
                std::min(ceil_div_u32(db.flush_u32, 256u), 1024u);
            hipLaunchKernelGGL(w1_flush_kernel, dim3(gx, 1u, 1u), dim3(256u, 1u, 1u),
                               0, nullptr, db.flush, db.flush_u32);
            if (!bench_hip_ok(hipGetLastError(), "launch_flush")) return false;
        }
        return bench_hip_ok(hipDeviceSynchronize(), "sync_flush");
    };

    std::printf("SWEEP_BEGIN\n");
    for (uint32_t cfg = 0u; cfg < 2u && rc_ok; ++cfg) {
        const uint32_t M = Ms[cfg];
        const uint32_t U_target = Us[cfg];
        std::vector<int32_t> ids;
        uint32_t U_host = 0u;
        if (!make_route(M, kTopKUsed, U_host, ids) || U_host != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_FAIL M=%u\n", M);
            rc_ok = false;
            break;
        }
        CompactRouteTable table{};
        uint32_t U_table = 0u;
        const uint32_t rt_err = compact_route_table_impl(ids.data(), M, kTopKUsed,
                                                         kArena, &table, &U_table);
        if (rt_err != kErrNone || U_table != U_target) {
            std::fprintf(stderr, "BENCH_ROUTE_IMPL_FAIL err=%u U=%u\n", rt_err,
                         U_table);
            rc_ok = false;
            break;
        }
        if (!bench_hip_ok(hipMemcpy(db.route, &table, sizeof(table),
                                    hipMemcpyHostToDevice),
                          "copy_route")) {
            rc_ok = false;
            break;
        }

        for (uint32_t si = 0u; si < 4u && rc_ok; ++si) {
            const double s = svals[si];
            const uint64_t seed = 0xA17E5EEDull ^ (uint64_t(M) << 24) ^
                                  uint64_t(si * 0x10001u);
            make_x_sweep(hb, M, seed + 1u);
            if (!bench_hip_ok(hipMemcpy(db.x, hb.x.data(), size_t(M) * kK * 4u,
                                        hipMemcpyHostToDevice),
                              "copy_x") ||
                !bench_hip_ok(hipMemset(db.err, 0, 4u), "memset_err_upload"))
                return 1;
            std::fill(hb.oracle_mid.begin(), hb.oracle_mid.end(), 0.0f);
            std::fill(hb.oracle_active.begin(), hb.oracle_active.end(), 0u);
            std::fill(hb.oracle_force.begin(), hb.oracle_force.end(), 0u);
            uint32_t oracle_err = kErrNone;
            uint64_t active_pop = 0u;
            for (uint32_t e = 0u; e < U_table; ++e) {
                if (!upload_expert_and_oracle(db, hb, table, U_table, M, kTopKUsed, e,
                                              s, seed, false, oracle_err, active_pop)) {
                    rc_ok = false;
                    break;
                }
            }
            if (!rc_ok) break;

            // Full CPU-vs-GPU and unfused-vs-fused parity gate.
            ParityDiffs diffs;
            if (!run_parity_point(db, hb, table, U_table, M, kTopKUsed, oracle_err,
                                  diffs)) {
                rc_ok = false;
                break;
            }
            // Zero activation fraction / active mask density from CPU oracle.
            const size_t mid_elems = size_t(M) * kTopKUsed * kN;
            uint64_t zeros = 0u;
            for (size_t i = 0; i < mid_elems; ++i)
                if (f32_to_bits(hb.oracle_mid[i]) == 0u) ++zeros;
            const uint32_t active_count =
                kN - uint32_t(std::llround(s * double(kN)));
            const size_t zeros_per_row = size_t(kN - active_count);
            const bool fixture_ok =
                (zeros == size_t(M) * kTopKUsed * zeros_per_row) &&
                (active_pop == uint64_t(U_table) * uint64_t(active_count));
            const bool err_zero = diffs.err_oracle == 0u &&
                                  diffs.err_unfused == 0u &&
                                  diffs.err_fused == 0u;
            const bool parity_ok = diffs.ok() && fixture_ok && err_zero;
            if (!parity_ok) all_parity_ok = false;
            ++parity_points;
            const double zero_frac =
                double(zeros) / double(mid_elems);
            const double active_frac =
                double(active_pop) / double(size_t(U_table) * kN);

            // Warmup both arms without flush.
            for (uint32_t w = 0u; w < warmup && rc_ok; ++w) {
                if (!bench_hip_ok(w1_launch_unfused(db.x, db.nibbles, db.scales,
                                                    db.route, db.mid, db.err, U_table,
                                                    M, kN, kK, kTopKUsed, kArena),
                                  "warm_unfused_w1") ||
                    !bench_hip_ok(w1_launch_bitmask_build(
                                      db.mid, db.force_static, db.route,
                                      db.active_mask, db.force_mask, db.err, U_table,
                                      M, kN, kTopKUsed, kArena),
                                  "warm_builder") ||
                    !bench_hip_ok(w1_launch_fused(
                                      db.x, db.nibbles, db.scales, db.force_static,
                                      db.route, db.mid, db.active_mask, db.force_mask,
                                      db.err, U_table, M, kN, kK, kTopKUsed, kArena),
                                  "warm_fused"))
                    rc_ok = false;
            }
            if (!rc_ok) break;

            std::vector<float> unfused_ms;
            std::vector<float> fused_ms;
            unfused_ms.reserve(reps);
            fused_ms.reserve(reps);
            for (uint32_t r = 0u; r < reps && rc_ok; ++r) {
                const bool unfused_first = ((r & 1u) == 0u);
                for (uint32_t arm = 0u; arm < 2u; ++arm) {
                    const bool run_unfused = (arm == 0u) ? unfused_first : !unfused_first;
                    if (!flush_and_sync()) {
                        rc_ok = false;
                        break;
                    }
                    if (!bench_hip_ok(hipEventRecord(ev.start, nullptr),
                                      "record_start")) {
                        rc_ok = false;
                        break;
                    }
                    hipError_t le = hipSuccess;
                    if (run_unfused) {
                        le = w1_launch_unfused(db.x, db.nibbles, db.scales, db.route,
                                               db.mid, db.err, U_table, M, kN, kK,
                                               kTopKUsed, kArena);
                        if (le == hipSuccess)
                            le = w1_launch_bitmask_build(
                                db.mid, db.force_static, db.route, db.active_mask,
                                db.force_mask, db.err, U_table, M, kN, kTopKUsed,
                                kArena);
                    } else {
                        le = w1_launch_fused(db.x, db.nibbles, db.scales,
                                             db.force_static, db.route, db.mid,
                                             db.active_mask, db.force_mask, db.err,
                                             U_table, M, kN, kK, kTopKUsed, kArena);
                    }
                    if (!bench_hip_ok(le, run_unfused ? "timed_unfused" : "timed_fused") ||
                        !bench_hip_ok(hipEventRecord(ev.stop, nullptr),
                                      "record_stop") ||
                        !bench_hip_ok(hipEventSynchronize(ev.stop), "sync_stop")) {
                        rc_ok = false;
                        break;
                    }
                    float ms = 0.0f;
                    if (!bench_hip_ok(hipEventElapsedTime(&ms, ev.start, ev.stop),
                                      "elapsed")) {
                        rc_ok = false;
                        break;
                    }
                    if (run_unfused) unfused_ms.push_back(ms);
                    else fused_ms.push_back(ms);
                }
            }
            if (!rc_ok) break;

            // Standalone builder timing (cold flush + sync before each launch).
            double build_sum_ms = 0.0;
            for (uint32_t r = 0u; r < reps && rc_ok; ++r) {
                if (!flush_and_sync()) {
                    rc_ok = false;
                    break;
                }
                if (!bench_hip_ok(hipEventRecord(ev.start, nullptr),
                                  "build_record_start")) {
                    rc_ok = false;
                    break;
                }
                const hipError_t le = w1_launch_bitmask_build(
                    db.mid, db.force_static, db.route, db.active_mask, db.force_mask,
                    db.err, U_table, M, kN, kTopKUsed, kArena);
                if (!bench_hip_ok(le, "timed_build") ||
                    !bench_hip_ok(hipEventRecord(ev.stop, nullptr),
                                  "build_record_stop") ||
                    !bench_hip_ok(hipEventSynchronize(ev.stop), "build_sync")) {
                    rc_ok = false;
                    break;
                }
                float ms = 0.0f;
                if (!bench_hip_ok(hipEventElapsedTime(&ms, ev.start, ev.stop),
                                  "build_elapsed")) {
                    rc_ok = false;
                    break;
                }
                build_sum_ms += double(ms);
            }
            if (!rc_ok) break;
            const double build_ms = build_sum_ms / double(reps);

            const double u_med = median_of(unfused_ms);
            const double f_med = median_of(fused_ms);
            const double u_mean = mean_of(unfused_ms);
            const double f_mean = mean_of(fused_ms);
            const double speedup = (f_med > 0.0) ? u_med / f_med : 0.0;
            const double warp_bytes = double(size_t(U_table) * weight_bytes_scale);
            const double f_wgbps = (f_med > 0.0) ? warp_bytes / (f_med * 1.0e6) : 0.0;
            const double u_wgbps = (u_med > 0.0) ? warp_bytes / (u_med * 1.0e6) : 0.0;
            const double saved_ms = u_med - f_med;
            std::printf(
                "RESULT M=%u U=%u s=%.2f zero_frac=%.4f active_frac=%.4f "
                "unfused_ms=%.4f fused_ms=%.4f speedup=%.3f unfused_mean=%.4f "
                "fused_mean=%.4f build_ms=%.5f saved_ms=%.4f fused_gbps=%.2f "
                "unfused_gbps=%.2f mid_diffs=%u/%u active_diffs=%u/%u "
                "force_diffs=%u/%u uf_f_diffs=%u/%u/%u/%u mask_diffs=%u "
                "err_oracle=%u err_unfused=%u err_fused=%u verdict=%s\n",
                M, U_table, s, zero_frac, active_frac, u_med, f_med, speedup, u_mean,
                f_mean, build_ms, saved_ms, f_wgbps, u_wgbps, diffs.unfused_mid,
                diffs.fused_mid, diffs.unfused_active, diffs.fused_active,
                diffs.unfused_force, diffs.fused_force, diffs.uf_f_mid,
                diffs.uf_f_active, diffs.uf_f_force, diffs.uf_f_err, diffs.w2mask,
                diffs.err_oracle, diffs.err_unfused, diffs.err_fused,
                parity_ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    // Special parity phase: special scales 0/253/254/255, -0/NaN/Inf x.
    bool special_ok = true;
    if (rc_ok) {
        for (uint32_t cfg = 0u; cfg < 2u && rc_ok; ++cfg) {
            const uint32_t M = Ms[cfg];
            const uint32_t U_target = Us[cfg];
            std::vector<int32_t> ids;
            uint32_t U_host = 0u;
            if (!make_route(M, kTopKUsed, U_host, ids)) {
                rc_ok = false;
                break;
            }
            CompactRouteTable table{};
            uint32_t U_table = 0u;
            const uint32_t rt_err = compact_route_table_impl(ids.data(), M, kTopKUsed,
                                                             kArena, &table, &U_table);
            if (rt_err != kErrNone || U_table != U_target ||
                !bench_hip_ok(hipMemcpy(db.route, &table, sizeof(table),
                                        hipMemcpyHostToDevice),
                              "special_copy_route")) {
                rc_ok = false;
                break;
            }
            const uint64_t seed = 0x5EC1A1ull ^ (uint64_t(M) << 20);
            make_x_special(hb, M, seed);
            if (!bench_hip_ok(hipMemcpy(db.x, hb.x.data(), size_t(M) * kK * 4u,
                                        hipMemcpyHostToDevice),
                              "special_copy_x"))
                return 1;
            std::fill(hb.oracle_mid.begin(), hb.oracle_mid.end(), 0.0f);
            std::fill(hb.oracle_active.begin(), hb.oracle_active.end(), 0u);
            std::fill(hb.oracle_force.begin(), hb.oracle_force.end(), 0u);
            uint32_t oracle_err = kErrNone;
            uint64_t active_pop = 0u;
            for (uint32_t e = 0u; e < U_table; ++e) {
                if (!upload_expert_and_oracle(db, hb, table, U_table, M, kTopKUsed, e,
                                              0.0, seed, true, oracle_err,
                                              active_pop)) {
                    rc_ok = false;
                    break;
                }
            }
            if (!rc_ok) break;
            ParityDiffs diffs;
            if (!run_parity_point(db, hb, table, U_table, M, kTopKUsed, oracle_err,
                                  diffs)) {
                rc_ok = false;
                break;
            }
            const uint32_t want_bits = kErrScaleNaN | kErrNonFiniteInput |
                                       kErrNonFiniteCompute;
            const bool bits_ok = (diffs.err_oracle == want_bits) &&
                                 (diffs.err_unfused == want_bits) &&
                                 (diffs.err_fused == want_bits);
            const bool ok = diffs.ok() && bits_ok;
            if (!ok) {
                all_parity_ok = false;
                special_ok = false;
            }
            ++parity_points;
            std::printf(
                "SPECIAL M=%u U=%u err_oracle=0x%02x err_unfused=0x%02x "
                "err_fused=0x%02x err_bits_ok=%u mid_diffs=%u/%u active_diffs=%u/%u "
                "force_diffs=%u/%u uf_f_diffs=%u/%u/%u/%u mask_diffs=%u verdict=%s\n",
                M, U_table, diffs.err_oracle, diffs.err_unfused, diffs.err_fused,
                bits_ok ? 1u : 0u, diffs.unfused_mid, diffs.fused_mid,
                diffs.unfused_active, diffs.fused_active, diffs.unfused_force,
                diffs.fused_force, diffs.uf_f_mid, diffs.uf_f_active, diffs.uf_f_force,
                diffs.uf_f_err, diffs.w2mask, ok ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }

    std::printf("SWEEP_END parity_points=%u parity=%s size_budget_gpu_mib=%.2f "
                "size_budget_host_mib=%.2f size_budget_total_mib=%.2f\n",
                parity_points, (all_parity_ok && rc_ok && special_ok) ? "PASS" : "FAIL",
                double(kGpuTotalMax) / double(kMiB), double(kHostBound) / double(kMiB),
                double(kGpuTotalMax + kHostBound) / double(kMiB));
    return (rc_ok && all_parity_ok && special_ok) ? 0 : 1;
}
