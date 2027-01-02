// Standalone gfx1151 benchmark for bf16_relu2_w2_v2 dense vs exact-zero gated
// uint4 Split-K kernels. Sweeps:
//   K in {7552, 2432}, N = 5632, T in {1, 4},
//   s in {0.00, 0.75, 0.85, 0.90}, rho in {0.50, 0.70, 0.85}.
// Every kernel launch is preceded by a 64 MiB cold-cache sweep and
// synchronization (stream order), with AB/BA arm alternation per repetition.
// GPU dense and gated outputs are compared bit-for-bit via f32_to_bits, a
// host Split-K canonical oracle checks both edges of the row range, the device
// builder list/count is checked against the host plan, and d_err must be 0.
//
// Build on the dev machine (never on compute nodes):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o bf16_relu2_w2_v2_bench \
//     bf16_relu2_w2_v2_bench.hip

#include <hip/hip_runtime.h>

#include "bf16_relu2_w2_v2_gfx1151.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace w2v2;

namespace {

constexpr uint32_t kBenchN = kN;
constexpr uint32_t kSlabCols = 128u;
constexpr uint32_t kOracleRowsPerEdge = 16u;
constexpr uint32_t kOracleRows = 2u * kOracleRowsPerEdge;

struct Options {
    uint32_t reps = 10u;
    uint32_t warmup = 2u;
    uint32_t flush_mb = 64u;
};

bool hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "BENCH_HIP_ERROR %s code=%d\n", what, int(e));
        return false;
    }
    return true;
}

uint32_t mix_u32(uint32_t i) {
    i ^= i >> 16;
    i *= 0x7feb352du;
    i ^= i >> 15;
    i *= 0x846ca68bu;
    return i ^ (i >> 16);
}

// Deterministic finite BF16 fixture matching LA-DEC5's histogram.
uint16_t bench_weight(uint32_t k, uint32_t r) {
    const uint32_t pos = (r + 37u * k) % kBenchN;
    const uint32_t e = pos < 3u ? 130u + pos : 115u + pos % 15u;
    return uint16_t((e << 7) | (mix_u32(k * kBenchN + r) & 0x807fu));
}

std::vector<float> bench_activations(uint32_t K, uint32_t T, double s,
                                     double rho) {
    std::vector<float> x(static_cast<size_t>(K) * T, 0.0f);
    uint32_t seed = 187u;
    auto draw = [&]() {
        return double(mix_u32(++seed)) * 0x1p-32;
    };
    for (uint32_t k = 0u; k < K; ++k) {
        const bool shared = draw() < rho;
        const bool live = draw() >= s;
        for (uint32_t t = 0u; t < T; ++t) {
            if (shared ? live : draw() >= s) {
                const float v = float(0.01 + draw());
                x[size_t(t) * K + k] = v * v;
            }
        }
    }
    return x;
}

template <uint32_t K>
constexpr uint64_t device_alloc_bytes(uint32_t flush_mb) {
    return uint64_t(kBenchN) * K * 2ull +
           uint64_t(force_word_count(K)) * 4ull +
           static_cast<uint64_t>(4u * K) * 4ull +
           static_cast<uint64_t>(K) * 4ull + 4ull + 4ull +
           uint64_t(kSplits) * 4ull * kBenchN * 4ull +
           2ull * uint64_t(4u * kBenchN) * 4ull +
           uint64_t(flush_mb) * (1ull << 20);
}

template <uint32_t K>
constexpr uint64_t host_peak_bytes() {
    return uint64_t(kSlabCols) * kBenchN * 2ull +
           static_cast<uint64_t>(4u * K) * 4ull +
           uint64_t(force_word_count(K)) * 4ull +
           static_cast<uint64_t>(K) * 4ull +
           2ull * uint64_t(4u * kBenchN) * 4ull +
           uint64_t(kSplits) * 4ull * kOracleRows * 4ull;
}

static_assert(device_alloc_bytes<7552u>(64u) + host_peak_bytes<7552u>() <
                  300ull * 1024ull * 1024ull,
              "7552 peak explicit GPU+host allocation must stay below 300 MiB");
static_assert(device_alloc_bytes<2432u>(64u) + host_peak_bytes<2432u>() <
                  300ull * 1024ull * 1024ull,
              "2432 peak explicit GPU+host allocation must stay below 300 MiB");

__global__ void flush_kernel(uint32_t* __restrict__ buf, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (; i < n; i += stride) {
        acc += buf[i] + i;
        buf[i] = acc;
    }
    if (acc == 0xDEADBEEFu) buf[0] = acc;
}

template <uint32_t K>
struct DeviceBuffers {
    uint16_t* w_col = nullptr;
    uint32_t* force = nullptr;
    float* x = nullptr;
    uint32_t* list = nullptr;
    uint32_t* count = nullptr;
    float* partial = nullptr;
    float* y_dense = nullptr;
    float* y_gated = nullptr;
    uint32_t* d_err = nullptr;
    uint32_t* flush = nullptr;
    uint32_t flush_u32 = 0u;

    bool alloc(uint32_t flush_mb) {
        release();
        flush_u32 = flush_mb * 262144u;
        bool ok = true;
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&w_col),
                                    size_t(kBenchN) * K * 2u),
                          "malloc_w_col");
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&force),
                                    size_t(force_word_count(K)) * 4u),
                          "malloc_force");
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&x),
                                    size_t(4u * K) * 4u),
                          "malloc_x");
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&list),
                                    static_cast<size_t>(K) * 4u),
                          "malloc_list");
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&count), 4u),
                          "malloc_count");
        ok = ok && hip_ok(
                       hipMalloc(reinterpret_cast<void**>(&partial),
                                 size_t(kSplits) * 4u * kBenchN * 4u),
                       "malloc_partial");
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&y_dense),
                                    size_t(4u * kBenchN) * 4u),
                          "malloc_y_dense");
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&y_gated),
                                    size_t(4u * kBenchN) * 4u),
                          "malloc_y_gated");
        ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&d_err), 4u),
                          "malloc_err");
        if (flush_u32 > 0u)
            ok = ok && hip_ok(hipMalloc(reinterpret_cast<void**>(&flush),
                                        size_t(flush_u32) * 4u),
                              "malloc_flush");
        if (!ok) release();
        return ok;
    }

    void release() {
        if (w_col != nullptr) (void)hipFree(w_col);
        if (force != nullptr) (void)hipFree(force);
        if (x != nullptr) (void)hipFree(x);
        if (list != nullptr) (void)hipFree(list);
        if (count != nullptr) (void)hipFree(count);
        if (partial != nullptr) (void)hipFree(partial);
        if (y_dense != nullptr) (void)hipFree(y_dense);
        if (y_gated != nullptr) (void)hipFree(y_gated);
        if (d_err != nullptr) (void)hipFree(d_err);
        if (flush != nullptr) (void)hipFree(flush);
        w_col = nullptr;
        force = nullptr;
        x = nullptr;
        list = nullptr;
        count = nullptr;
        partial = nullptr;
        y_dense = nullptr;
        y_gated = nullptr;
        d_err = nullptr;
        flush = nullptr;
        flush_u32 = 0u;
    }

    ~DeviceBuffers() { release(); }
};

struct Events {
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;

    bool create() {
        if (!hip_ok(hipEventCreate(&start), "event_create_start")) return false;
        if (!hip_ok(hipEventCreate(&stop), "event_create_stop")) return false;
        return true;
    }
    ~Events() {
        if (start != nullptr) (void)hipEventDestroy(start);
        if (stop != nullptr) (void)hipEventDestroy(stop);
    }
};

template <uint32_t K>
bool upload_weights(DeviceBuffers<K>& db) {
    std::vector<uint16_t> slab(size_t(kSlabCols) * kBenchN);
    for (uint32_t base = 0u; base < K; base += kSlabCols) {
        const uint32_t cols = std::min(kSlabCols, K - base);
        for (uint32_t c = 0u; c < cols; ++c) {
            const uint32_t k = base + c;
            uint16_t* dst = slab.data() + size_t(c) * kBenchN;
            for (uint32_t r = 0u; r < kBenchN; ++r)
                dst[r] = bench_weight(k, r);
        }
        if (!hip_ok(hipMemcpy(db.w_col + size_t(base) * kBenchN,
                              slab.data(), size_t(cols) * kBenchN * 2u,
                              hipMemcpyHostToDevice),
                    "copy_w_col"))
            return false;
    }
    if (!hip_ok(hipMemset(db.force, 0,
                          size_t(force_word_count(K)) * 4u),
                "memset_force"))
        return false;
    return true;
}

bool cold_flush_raw(uint32_t* flush, uint32_t flush_u32) {
    if (flush == nullptr || flush_u32 == 0u) return true;
    const uint32_t threads = 256u;
    uint32_t blocks = ceil_div_u32(flush_u32, threads);
    if (blocks > 4096u) blocks = 4096u;
    if (blocks == 0u) return true;
    hipLaunchKernelGGL(flush_kernel, dim3(blocks, 1u, 1u),
                       dim3(threads, 1u, 1u), 0u, nullptr, flush, flush_u32);
    if (!hip_ok(hipGetLastError(), "flush_launch")) return false;
    if (!hip_ok(hipDeviceSynchronize(), "flush_sync")) return false;
    return true;
}

template <typename F>
bool cold_launch_raw(uint32_t* flush, uint32_t flush_u32, F&& launch,
                     const char* what) {
    if (!cold_flush_raw(flush, flush_u32)) return false;
    const hipError_t e = launch();
    if (!hip_ok(e, what)) return false;
    if (!hip_ok(hipGetLastError(), "launch_get_error")) return false;
    if (!hip_ok(hipDeviceSynchronize(), "kernel_sync")) return false;
    return true;
}

template <typename F>
bool timed_cold(uint32_t* flush, uint32_t flush_u32, hipEvent_t start,
                hipEvent_t stop, F&& launch, float& out_ms) {
    if (!cold_flush_raw(flush, flush_u32)) return false;
    if (!hip_ok(hipEventRecord(start, nullptr), "record_start")) return false;
    const hipError_t e = launch();
    if (!hip_ok(e, "timed_launch")) return false;
    if (!hip_ok(hipGetLastError(), "timed_launch_error")) return false;
    if (!hip_ok(hipEventRecord(stop, nullptr), "record_stop")) return false;
    if (!hip_ok(hipEventSynchronize(stop), "event_sync")) return false;
    float ms = 0.0f;
    if (!hip_ok(hipEventElapsedTime(&ms, start, stop), "elapsed"))
        return false;
    if (!(ms > 0.0f) || !std::isfinite(ms)) {
        std::fprintf(stderr, "BENCH_TIMER_INVALID ms=%g\n", double(ms));
        return false;
    }
    out_ms = ms;
    return true;
}

double median_of(std::vector<float> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if ((n & 1u) != 0u) return double(v[n / 2u]);
    return 0.5 * (double(v[n / 2u - 1u]) + double(v[n / 2u]));
}

double mean_of(const std::vector<float>& v) {
    if (v.empty()) return 0.0;
    double sum = 0.0;
    for (float x : v) sum += double(x);
    return sum / double(v.size());
}

uint32_t oracle_subset_diffs(const std::vector<float>& x_host,
                             const std::vector<float>& dense_host,
                             const std::vector<float>& gated_host, uint32_t K,
                             uint32_t T) {
    uint32_t rows[kOracleRows];
    for (uint32_t i = 0u; i < kOracleRowsPerEdge; ++i) {
        rows[i] = i;
        rows[kOracleRowsPerEdge + i] = kBenchN - kOracleRowsPerEdge + i;
    }
    std::vector<float> partial(size_t(kSplits) * T * kOracleRows);
    const uint32_t len = split_len(K, kSplits);
    for (uint32_t s = 0u; s < kSplits; ++s) {
        const uint32_t k0 = split_begin(K, kSplits, s);
        const uint32_t k1 = k0 + len;
        for (uint32_t t = 0u; t < T; ++t) {
            float* out = partial.data() + (size_t(s) * T + t) * kOracleRows;
            for (uint32_t rr = 0u; rr < kOracleRows; ++rr) {
                const uint32_t row = rows[rr];
                float acc = 0.0f;
                for (uint32_t k = k0; k < k1; ++k)
                    acc = w2v2_fma(
                        expand_bf16(bench_weight(k, row)),
                        x_host[size_t(t) * K + k], acc);
                out[rr] = acc;
            }
        }
    }
    uint32_t diffs = 0u;
    const size_t stride = static_cast<size_t>(T) * kOracleRows;
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t rr = 0u; rr < kOracleRows; ++rr) {
            const uint32_t row = rows[rr];
            const float expected = splitk_reduce_tree<kSplits>(
                partial.data() + size_t(t) * kOracleRows + rr, stride);
            const uint32_t eb = f32_to_bits(expected);
            if (eb != f32_to_bits(dense_host[size_t(t) * kBenchN + row]))
                ++diffs;
            if (eb != f32_to_bits(gated_host[size_t(t) * kBenchN + row]))
                ++diffs;
        }
    }
    return diffs;
}

template <uint32_t K>
bool trial_point(DeviceBuffers<K>& db, Events& ev, const Options& opt,
                 uint32_t T, double s, double rho,
                 const std::vector<uint32_t>& force_host) {
    std::vector<float> x_host = bench_activations(K, T, s, rho);
    const std::vector<uint32_t> list_host = build_active_list_host(
        F32(x_host.data(), x_host.size()), K, T,
        U32(force_host.data(), force_host.size()));

    if (!hip_ok(hipMemcpy(db.x, x_host.data(), x_host.size() * 4u,
                          hipMemcpyHostToDevice),
                "copy_x"))
        return false;
    if (!hip_ok(hipMemset(db.d_err, 0, 4u), "memset_err_build"))
        return false;
    if (!cold_launch_raw(
            db.flush, db.flush_u32,
            [&] {
                return launch_build_active(T, db.x, db.force, K, db.list,
                                           db.count, db.d_err);
            },
            "build_parity"))
        return false;
    uint32_t dev_count = 0u;
    uint32_t build_err = 0u;
    if (!hip_ok(hipMemcpy(&dev_count, db.count, 4u,
                          hipMemcpyDeviceToHost),
                "copy_count") ||
        !hip_ok(hipMemcpy(&build_err, db.d_err, 4u,
                          hipMemcpyDeviceToHost),
                "copy_build_err"))
        return false;
    uint32_t list_diffs = 0u;
    if (dev_count != list_host.size()) {
        list_diffs = 0xFFFFFFFFu;
    } else if (dev_count > 0u) {
        std::vector<uint32_t> dev_list(dev_count);
        if (!hip_ok(hipMemcpy(dev_list.data(), db.list,
                              size_t(dev_count) * 4u,
                              hipMemcpyDeviceToHost),
                    "copy_list"))
            return false;
        if (std::memcmp(dev_list.data(), list_host.data(),
                        size_t(dev_count) * 4u) != 0u)
            list_diffs = 0xFFFFFFFFu;
    }

    if (!hip_ok(hipMemset(db.d_err, 0, 4u), "memset_err_parity"))
        return false;
    if (!cold_launch_raw(
            db.flush, db.flush_u32,
            [&] {
                return launch_dense(T, db.w_col, db.x, db.partial, kBenchN, K,
                                    db.d_err);
            },
            "dense_parity") ||
        !cold_launch_raw(
            db.flush, db.flush_u32,
            [&] {
                return launch_reduce(T, db.partial, db.y_dense, kBenchN,
                                     db.d_err);
            },
            "dense_reduce_parity") ||
        !cold_launch_raw(
            db.flush, db.flush_u32,
            [&] {
                return launch_gated(T, db.w_col, db.x, db.list, db.count,
                                    db.partial, kBenchN, K, db.d_err);
            },
            "gated_parity") ||
        !cold_launch_raw(
            db.flush, db.flush_u32,
            [&] {
                return launch_reduce(T, db.partial, db.y_gated, kBenchN,
                                     db.d_err);
            },
            "gated_reduce_parity"))
        return false;

    uint32_t err_host = 0u;
    std::vector<float> dense_host(static_cast<size_t>(T) * kBenchN);
    std::vector<float> gated_host(static_cast<size_t>(T) * kBenchN);
    if (!hip_ok(hipMemcpy(&err_host, db.d_err, 4u, hipMemcpyDeviceToHost),
                "copy_err_parity") ||
        !hip_ok(hipMemcpy(dense_host.data(), db.y_dense,
                          dense_host.size() * 4u, hipMemcpyDeviceToHost),
                "copy_y_dense") ||
        !hip_ok(hipMemcpy(gated_host.data(), db.y_gated,
                          gated_host.size() * 4u, hipMemcpyDeviceToHost),
                "copy_y_gated"))
        return false;

    const uint32_t dense_vs_gated_diffs = bit_diff_count(
        F32(dense_host.data(), dense_host.size()),
        F32(gated_host.data(), gated_host.size()));
    const uint32_t oracle_diffs =
        oracle_subset_diffs(x_host, dense_host, gated_host, K, T);
    const bool parity_ok = dense_vs_gated_diffs == 0u && oracle_diffs == 0u &&
                           list_diffs == 0u && build_err == 0u &&
                           err_host == 0u && dev_count == list_host.size();
    if (!parity_ok) {
        std::printf(
            "POINT K=%u N=%u T=%u s=%.2f rho=%.2f active=%zu "
            "dense_vs_gated_diffs=%u oracle_diffs=%u list_diffs=%u "
            "build_err=%u parity_err=%u verdict=FAIL\n",
            K, kBenchN, T, s, rho, list_host.size(), dense_vs_gated_diffs,
            oracle_diffs, list_diffs, build_err, err_host);
        std::fflush(stdout);
        return false;
    }

    if (!hip_ok(hipMemset(db.d_err, 0, 4u), "memset_err_timing"))
        return false;

    for (uint32_t w = 0u; w < opt.warmup; ++w) {
        if (!cold_launch_raw(
                db.flush, db.flush_u32,
                [&] {
                    return launch_dense(T, db.w_col, db.x, db.partial,
                                        kBenchN, K, db.d_err);
                },
                "warmup_dense") ||
            !cold_launch_raw(
                db.flush, db.flush_u32,
                [&] {
                    return launch_reduce(T, db.partial, db.y_dense, kBenchN,
                                         db.d_err);
                },
                "warmup_dense_reduce") ||
            !cold_launch_raw(
                db.flush, db.flush_u32,
                [&] {
                    return launch_build_active(T, db.x, db.force, K, db.list,
                                               db.count, db.d_err);
                },
                "warmup_build") ||
            !cold_launch_raw(
                db.flush, db.flush_u32,
                [&] {
                    return launch_gated(T, db.w_col, db.x, db.list, db.count,
                                        db.partial, kBenchN, K, db.d_err);
                },
                "warmup_gated") ||
            !cold_launch_raw(
                db.flush, db.flush_u32,
                [&] {
                    return launch_reduce(T, db.partial, db.y_gated, kBenchN,
                                         db.d_err);
                },
                "warmup_gated_reduce"))
            return false;
    }

    std::vector<float> dense_proj_ms, dense_reduce_ms, gated_proj_ms,
        gated_reduce_ms, build_ms, dense_total_ms, gated_total_ms;
    dense_proj_ms.reserve(opt.reps);
    dense_reduce_ms.reserve(opt.reps);
    gated_proj_ms.reserve(opt.reps);
    gated_reduce_ms.reserve(opt.reps);
    build_ms.reserve(opt.reps);
    dense_total_ms.reserve(opt.reps);
    gated_total_ms.reserve(opt.reps);

    for (uint32_t r = 0u; r < opt.reps; ++r) {
        const bool dense_first = ((r & 1u) == 0u);
        for (uint32_t arm = 0u; arm < 2u; ++arm) {
            const bool run_dense = (arm == 0u) ? dense_first : !dense_first;
            if (run_dense) {
                float m_proj = 0.0f;
                float m_reduce = 0.0f;
                if (!timed_cold(
                        db.flush, db.flush_u32, ev.start, ev.stop,
                        [&] {
                            return launch_dense(T, db.w_col, db.x,
                                                db.partial, kBenchN, K,
                                                db.d_err);
                        },
                        m_proj) ||
                    !timed_cold(
                        db.flush, db.flush_u32, ev.start, ev.stop,
                        [&] {
                            return launch_reduce(T, db.partial, db.y_dense,
                                                 kBenchN, db.d_err);
                        },
                        m_reduce))
                    return false;
                dense_proj_ms.push_back(m_proj);
                dense_reduce_ms.push_back(m_reduce);
                dense_total_ms.push_back(m_proj + m_reduce);
            } else {
                float m_build = 0.0f;
                float m_proj = 0.0f;
                float m_reduce = 0.0f;
                if (!timed_cold(
                        db.flush, db.flush_u32, ev.start, ev.stop,
                        [&] {
                            return launch_build_active(
                                T, db.x, db.force, K, db.list, db.count,
                                db.d_err);
                        },
                        m_build) ||
                    !timed_cold(
                        db.flush, db.flush_u32, ev.start, ev.stop,
                        [&] {
                            return launch_gated(T, db.w_col, db.x, db.list,
                                                db.count, db.partial,
                                                kBenchN, K, db.d_err);
                        },
                        m_proj) ||
                    !timed_cold(
                        db.flush, db.flush_u32, ev.start, ev.stop,
                        [&] {
                            return launch_reduce(T, db.partial, db.y_gated,
                                                 kBenchN, db.d_err);
                        },
                        m_reduce))
                    return false;
                build_ms.push_back(m_build);
                gated_proj_ms.push_back(m_proj);
                gated_reduce_ms.push_back(m_reduce);
                gated_total_ms.push_back(m_build + m_proj + m_reduce);
            }
        }
    }

    uint32_t err_timed = 0u;
    if (!hip_ok(hipMemcpy(&err_timed, db.d_err, 4u,
                          hipMemcpyDeviceToHost),
                "copy_err_timed"))
        return false;

    const double dense_ms = median_of(dense_total_ms);
    const double gated_ms = median_of(gated_total_ms);
    const double dense_proj = median_of(dense_proj_ms);
    const double gated_proj = median_of(gated_proj_ms);
    const double build = median_of(build_ms);
    const double dense_red = median_of(dense_reduce_ms);
    const double gated_red = median_of(gated_reduce_ms);
    const uint64_t dense_bytes = static_cast<uint64_t>(K) * kBenchN * 2ull;
    const uint64_t gated_bytes =
        uint64_t(list_host.size()) * kBenchN * 2ull;
    const double dense_gbps =
        dense_ms > 0.0 ? double(dense_bytes) / (dense_ms * 1.0e6) : 0.0;
    const double dense_proj_gbps =
        dense_proj > 0.0 ? double(dense_bytes) / (dense_proj * 1.0e6) : 0.0;
    const double gated_gbps =
        gated_ms > 0.0 ? double(gated_bytes) / (gated_ms * 1.0e6) : 0.0;
    const double gated_proj_gbps =
        gated_proj > 0.0 ? double(gated_bytes) / (gated_proj * 1.0e6) : 0.0;
    const double speedup = gated_ms > 0.0 ? dense_ms / gated_ms : 0.0;
    const bool pass = parity_ok && err_timed == 0u;

    std::printf(
        "POINT K=%u N=%u T=%u s=%.2f rho=%.2f active=%zu dense_ms=%.6f "
        "gated_ms=%.6f speedup=%.3f dense_proj_ms=%.6f gated_proj_ms=%.6f "
        "build_ms=%.6f dense_reduce_ms=%.6f gated_reduce_ms=%.6f "
        "dense_gbps=%.2f dense_proj_gbps=%.2f gated_gbps=%.2f "
        "gated_proj_gbps=%.2f dense_mean=%.6f gated_mean=%.6f "
        "dense_bytes=%llu gated_bytes=%llu dense_vs_gated_diffs=%u "
        "oracle_diffs=%u list_diffs=%u build_err=%u parity_err=%u "
        "timed_err=%u verdict=%s\n",
        K, kBenchN, T, s, rho, list_host.size(), dense_ms, gated_ms,
        speedup, dense_proj, gated_proj, build, dense_red, gated_red,
        dense_gbps, dense_proj_gbps, gated_gbps, gated_proj_gbps,
        mean_of(dense_total_ms), mean_of(gated_total_ms),
        static_cast<unsigned long long>(dense_bytes),
        static_cast<unsigned long long>(gated_bytes), dense_vs_gated_diffs,
        oracle_diffs, list_diffs, build_err, err_host, err_timed,
        pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return pass;
}

template <uint32_t K>
bool bench_shard(const Options& opt) {
    DeviceBuffers<K> db;
    if (!db.alloc(opt.flush_mb)) return false;
    Events ev;
    if (!ev.create()) return false;
    if (!upload_weights(db)) return false;

    const uint64_t dev_bytes = device_alloc_bytes<K>(opt.flush_mb);
    const uint64_t host_bytes = host_peak_bytes<K>();
    const double peak_mib = double(dev_bytes + host_bytes) /
                            (1024.0 * 1024.0);
    std::printf(
        "SHARD K=%u N=%u weight_bytes=%llu partial_bytes=%llu "
        "device_and_flush_bytes=%llu host_peak_bytes=%llu "
        "total_peak_mib=%.3f splits=%u reps=%u warmup=%u flush_mb=%u\n",
        K, kBenchN,
        static_cast<unsigned long long>(static_cast<uint64_t>(K) * kBenchN * 2ull),
        static_cast<unsigned long long>(uint64_t(kSplits) * 4ull * kBenchN * 4ull),
        static_cast<unsigned long long>(dev_bytes),
        static_cast<unsigned long long>(host_bytes), peak_mib, kSplits,
        opt.reps, opt.warmup, opt.flush_mb);
    std::fflush(stdout);

    const std::vector<uint32_t> force_host(force_word_count(K), 0u);
    const double svals[4] = {0.0, 0.75, 0.85, 0.90};
    const double rhos[3] = {0.50, 0.70, 0.85};
    const uint32_t Ts[2] = {1u, 4u};
    for (uint32_t ti = 0u; ti < 2u; ++ti) {
        for (uint32_t si = 0u; si < 4u; ++si) {
            for (uint32_t ri = 0u; ri < 3u; ++ri) {
                if (!trial_point<K>(db, ev, opt, Ts[ti], svals[si],
                                    rhos[ri], force_host))
                    return false;
            }
        }
    }
    return true;
}

void print_usage(const char* argv0) {
    std::printf(
        "usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed AB/BA repetitions per point (default 10)\n"
        "  --warmup N    warmup repetitions per point (default 2)\n"
        "  --flush-mb N  cold-cache flush buffer MiB, 0..128 (default 64)\n",
        argv0);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt;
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
        if (std::strcmp(a, "--reps") == 0)
            opt.reps = uint32_t(v);
        else if (std::strcmp(a, "--warmup") == 0)
            opt.warmup = uint32_t(v);
        else if (std::strcmp(a, "--flush-mb") == 0)
            opt.flush_mb = uint32_t(v);
        else {
            std::fprintf(stderr, "BENCH_ARG_UNKNOWN %s\n", a);
            return 1;
        }
    }
    if (opt.reps == 0u) opt.reps = 1u;
    if (opt.flush_mb > 128u) {
        std::fprintf(stderr, "BENCH_ARG_BAD --flush-mb=%u max=128\n",
                     opt.flush_mb);
        return 1;
    }

    int dev_count = 0;
    if (!hip_ok(hipGetDeviceCount(&dev_count), "get_device_count") ||
        dev_count <= 0) {
        std::fprintf(stderr, "BENCH_NO_DEVICE\n");
        return 1;
    }
    hipDeviceProp_t prop{};
    if (!hip_ok(hipGetDeviceProperties(&prop, 0), "get_device_properties"))
        return 1;
    if (!hip_ok(hipSetDevice(0), "set_device")) return 1;
    if (std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0 ||
        (prop.gcnArchName[7] != '\0' && prop.gcnArchName[7] != ':') ||
        prop.warpSize != 32) {
        std::fprintf(stderr, "BENCH_BAD_DEVICE arch=%s warp=%d\n",
                     prop.gcnArchName, prop.warpSize);
        return 1;
    }
    std::printf(
        "BENCH_DEVICE arch=%s warp=%d N=%u splits=%u reps=%u warmup=%u "
        "flush_mb=%u\n",
        prop.gcnArchName, prop.warpSize, kBenchN, kSplits, opt.reps,
        opt.warmup, opt.flush_mb);
    std::printf("SWEEP_BEGIN\n");
    std::fflush(stdout);
    const bool ok7552 = bench_shard<7552u>(opt);
    const bool ok2432 = ok7552 && bench_shard<2432u>(opt);
    std::printf("SWEEP_END parity=%s\n", ok2432 ? "PASS" : "FAIL");
    return ok2432 ? 0 : 1;
}
