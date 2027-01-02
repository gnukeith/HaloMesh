// LD-DEC20 Track 3: standalone cold-prefill benchmark and bit-exact parity
// gate for the gfx1151 MXFP4 prefill kernels.
//
// Arms (AB/BA alternating per rep; --flush-mb 64 MiB cache flush before every
// timed launch):
//   Arm A: dequant_mxfp4_to_bf16 -> bf16_wmma_gemm -> relu2_act
//   Arm B: mxfp4_wmma_relu2_kernel (single fused pass)
//
// Parity gate (before timing):
//   EXACT   : nonnegative exact-arithmetic fixture (all products and partial
//             sums exact in FP32 and all addends same sign, so gfx1151 WMMA
//             matches the sequential CPU reference bit for bit):
//               Arm A vs CPU ref, Arm B vs CPU ref, Arm A vs Arm B (0 diffs).
//   SPECIAL : random signed nibbles, random finite BF16 activations, all 256
//             scales including forced 0, 1, 253, 254, 255 and nibbles 0x8/0x0:
//               Arm A vs Arm B bit-exact (raw u32 compare, 0 diffs).
//   TIMING  : realistic normal-scale fixture checked Arm A vs Arm B (0 diffs)
//             before the AB/BA timing loop.
// Every parity arm is preceded by poison_parity_outputs() (distinct 0xFF /
// 0xAA / 0x55 patterns) so a no-op or partial write cannot pass on stale bytes.
//
// Build on the dev/build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
//     -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o flash_prefill_mxfp4_bench \
//     flash_prefill_mxfp4_bench.hip -lamdhip64
// Offline gfx1151 compile + ISA audit (ROCm Clang 22, no hipcc, no GPU):
//   /usr/lib64/rocm/llvm/bin/clang++ -O3 -DNDEBUG -std=c++20 \
//     -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
//     -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee \
//     -mno-wavefrontsize64 --rocm-path=/usr --offload-arch=gfx1151 -I. \
//     --hip-link flash_prefill_mxfp4_bench.hip -L/usr/lib64 -lamdhip64 \
//     -o flash_prefill_mxfp4_bench
//   PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 audit_isa.py -v gfx1151 \
//     flash_prefill_mxfp4_bench

#include <hip/hip_runtime.h>

#include "flash_prefill_mxfp4_gfx1151.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <thread>
#include <vector>

using namespace flashprefill;

namespace {

// ---------------------------------------------------------------------------
// Benchmark arguments.
// ---------------------------------------------------------------------------
struct Args {
    unsigned reps;
    unsigned warmup;
    unsigned flush_mb;
    bool help;
};

constexpr unsigned kDefaultReps = 10u;
constexpr unsigned kDefaultWarmup = 2u;
constexpr unsigned kDefaultFlushMb = 64u;
constexpr unsigned kMaxReps = 1000u;
constexpr unsigned kMaxWarmup = 1000u;
constexpr unsigned kMaxCpuThreads = 16u;

// Reference ceilings (gfx1151):
//   BF16 WMMA peak = 40 CU * 512 FLOP/clk * 2.9 GHz = 59.4 TFLOPS
//   measured BF16 GEMM reference ~ 36.9 TFLOPS
//   measured LPDDR5X GPU read bandwidth ~ 212 GB/s
constexpr double kPeakBf16Tflops = 59.4;
constexpr double kRefGemmTflops = 36.9;
constexpr double kMeasuredDramGbps = 212.0;

struct ShapeCase {
    const char* name;
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

constexpr ShapeCase kShapes[] = {
    {"routed_expert", 64u, kRoutedN, kRoutedK},
    {"routed_expert", 128u, kRoutedN, kRoutedK},
    {"routed_expert", 160u, kRoutedN, kRoutedK},
    {"routed_expert", 256u, kRoutedN, kRoutedK},
    {"dense_tp3", 64u, kDenseN, kDenseK},
    {"dense_tp3", 128u, kDenseN, kDenseK},
    {"dense_tp3", 160u, kDenseN, kDenseK},
    {"dense_tp3", 256u, kDenseN, kDenseK},
};
constexpr size_t kNumShapes = sizeof(kShapes) / sizeof(kShapes[0]);

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed reps per arm, %u..%u (default %u)\n"
        "  --warmup N    warmup iterations per arm, 0..%u (default %u)\n"
        "  --flush-mb N  cache flush MiB before every timed launch, 0..%u "
        "(default %u)\n"
        "  --help        print this help and exit\n",
        prog, 1u, kMaxReps, kDefaultReps, kMaxWarmup, kDefaultWarmup,
        kMaxFlushMb, kDefaultFlushMb);
}

// Strict non-negative decimal parse: rejects empty, signs, suffixes, overflow.
bool parse_u32_strict(const char* s, unsigned lo, unsigned hi, unsigned& out) {
    if (s == nullptr || s[0] == '\0') return false;
    unsigned v = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const unsigned d = static_cast<unsigned>(*p - '0');
        if (v > (hi - d) / 10u) return false;
        v = v * 10u + d;
    }
    if (v < lo || v > hi) return false;
    out = v;
    return true;
}

[[noreturn]] void arg_error(const char* what, const char* detail, const char* prog) {
    std::fprintf(stderr, "BENCH_ARG_ERROR %s%s%s\n", what,
                 detail != nullptr ? " " : "", detail != nullptr ? detail : "");
    print_usage(prog);
    std::exit(2);
}

Args parse_args(int argc, char** argv) {
    Args a{kDefaultReps, kDefaultWarmup, kDefaultFlushMb, false};
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            a.help = true;
            continue;
        }
        unsigned* dst = nullptr;
        unsigned lo = 0u;
        unsigned hi = 0u;
        if (std::strcmp(arg, "--reps") == 0) {
            dst = &a.reps;
            lo = 1u;
            hi = kMaxReps;
        } else if (std::strcmp(arg, "--warmup") == 0) {
            dst = &a.warmup;
            lo = 0u;
            hi = kMaxWarmup;
        } else if (std::strcmp(arg, "--flush-mb") == 0) {
            dst = &a.flush_mb;
            lo = 0u;
            hi = kMaxFlushMb;
        } else {
            arg_error("unknown_argument", arg, argv[0]);
        }
        if (i + 1 >= argc) arg_error("missing_value", arg, argv[0]);
        const char* val = argv[++i];
        if (!parse_u32_strict(val, lo, hi, *dst))
            arg_error("invalid_value", arg, argv[0]);
    }
    return a;
}

// ---------------------------------------------------------------------------
// Memory tracking and buffers.
// ---------------------------------------------------------------------------
struct MemTracker {
    size_t cur;
    size_t peak;
    size_t limit;
    explicit MemTracker(size_t lim) : cur(0u), peak(0u), limit(lim) {}
    bool add(size_t bytes) {
        if (bytes == 0u) return true;
        if (bytes >= limit || cur > limit - bytes) {
            std::fprintf(stderr,
                         "MEM_BUDGET_ERROR current=%zu add=%zu limit=%zu\n", cur,
                         bytes, limit);
            return false;
        }
        cur += bytes;
        if (cur > peak) peak = cur;
        return true;
    }
    void sub(size_t bytes) {
        if (bytes > cur) {
            std::fprintf(stderr, "MEM_TRACK_INTERNAL_ERROR\n");
            cur = 0u;
        } else {
            cur -= bytes;
        }
    }
};

bool check_hip(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP_ERROR during %s: %s\n", what, hipGetErrorString(e));
    return false;
}

template <class T>
struct HostBuf {
    std::unique_ptr<T[]> ptr;
    size_t count = 0u;
    size_t bytes = 0u;
    MemTracker* tracker = nullptr;
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    ~HostBuf() { release(); }
    bool alloc(MemTracker& tr, size_t n) {
        release();
        const size_t nbytes = n * sizeof(T);
        if (nbytes == 0u) return false;
        if (!tr.add(nbytes)) return false;  // check BEFORE allocation
        T* p = new (std::nothrow) T[n];
        if (p == nullptr) {
            tr.sub(nbytes);
            std::fprintf(stderr, "HOST_ALLOC_FAIL %zu bytes\n", nbytes);
            return false;
        }
        ptr.reset(p);
        count = n;
        bytes = nbytes;
        tracker = &tr;
        return true;
    }
    void release() {
        if (tracker != nullptr) {
            tracker->sub(bytes);
            tracker = nullptr;
        }
        ptr.reset();
        count = 0u;
        bytes = 0u;
    }
    T* data() { return ptr.get(); }
    const T* data() const { return ptr.get(); }
};

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t count = 0u;
    size_t bytes = 0u;
    MemTracker* tracker = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { release(); }
    bool alloc(MemTracker& tr, size_t n, const char* what) {
        release();
        const size_t nbytes = n * sizeof(T);
        if (nbytes == 0u) return false;
        if (!tr.add(nbytes)) return false;  // check BEFORE hipMalloc
        void* raw = nullptr;
        const hipError_t e = hipMalloc(&raw, nbytes);
        if (e != hipSuccess) {
            tr.sub(nbytes);
            std::fprintf(stderr, "HIP_MALLOC_FAIL %s %zu bytes: %s\n", what,
                         nbytes, hipGetErrorString(e));
            return false;
        }
        p = static_cast<T*>(raw);
        count = n;
        bytes = nbytes;
        tracker = &tr;
        return true;
    }
    void release() {
        if (p != nullptr) {
            (void)hipFree(p);
            p = nullptr;
        }
        if (tracker != nullptr) {
            tracker->sub(bytes);
            tracker = nullptr;
        }
        count = 0u;
        bytes = 0u;
    }
    bool copy_from(const T* src, size_t n, const char* what) const {
        if (n == 0u) return true;
        return check_hip(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice),
                         what);
    }
    bool copy_to(T* dst, size_t n, const char* what) const {
        if (n == 0u) return true;
        return check_hip(hipMemcpy(dst, p, n * sizeof(T), hipMemcpyDeviceToHost),
                         what);
    }
};

struct EventGuard {
    hipEvent_t ev = nullptr;
    ~EventGuard() {
        if (ev != nullptr) (void)hipEventDestroy(ev);
    }
    bool create(const char* what) {
        return check_hip(hipEventCreate(&ev), what);
    }
};

// Flush kernel: streams the flush buffer through L1/L2/MALL.
__global__ __launch_bounds__(256) void bench_flush_kernel(const uint32_t* buf,
                                                          size_t words,
                                                          uint32_t* sink) {
    const uint32_t tid = threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + tid; i < words;
         i += stride)
        acc ^= buf[i] + static_cast<uint32_t>(i);
    __shared__ uint32_t s[256];
    s[tid] = acc;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s[tid] ^= s[tid + off];
        __syncthreads();
    }
    if (tid == 0u) atomicXor(sink, s[0]);
}

bool launch_flush(uint32_t* buf, size_t words, uint32_t* sink, bool enabled) {
    if (!enabled || words == 0u) return true;
    hipLaunchKernelGGL(bench_flush_kernel, dim3(1024), dim3(256), 0, nullptr, buf,
                       words, sink);
    return check_hip(hipGetLastError(), "flush launch");
}

// Fill output buffers with a poison pattern and sync before a parity arm.
bool poison_parity_outputs(void* dev_ptr, size_t bytes, uint8_t pattern,
                           const char* what) {
    if (dev_ptr == nullptr || bytes == 0u) return false;
    if (!check_hip(hipMemset(dev_ptr, static_cast<int>(pattern), bytes), what))
        return false;
    return check_hip(hipDeviceSynchronize(), "poison sync");
}

// ---------------------------------------------------------------------------
// Fixture generation (host, deterministic splitmix64).
// ---------------------------------------------------------------------------
uint64_t splitmix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ull;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

struct HostBuffers {
    HostBuf<uint16_t> x;      // kMaxM * kMaxK BF16 bits
    HostBuf<float> xf;        // kMaxM * kMaxK FP32 exact-fixture values
    HostBuf<uint8_t> nibbles; // kMaxN * kMaxK / 2
    HostBuf<uint8_t> scales;  // kMaxN * kMaxK / 32
    HostBuf<float> read_a;    // kMaxM * kMaxN
    HostBuf<float> read_b;    // kMaxM * kMaxN
    HostBuf<float> wrow;      // kMaxCpuThreads * kMaxK scratch
};

struct DevBuffers {
    DevBuf<uint16_t> x;
    DevBuf<uint8_t> nibbles;
    DevBuf<uint8_t> scales;
    DevBuf<uint16_t> w_bf16;
    DevBuf<float> y0;  // Arm A gemm pre-activation; reused as Arm B output
    DevBuf<float> y1;  // Arm A relu2 output
    DevBuf<uint32_t> flush;
    DevBuf<uint32_t> sink;
};

bool alloc_buffers(MemTracker& mem, unsigned flush_mb, HostBuffers& h,
                   DevBuffers& d) {
    const size_t max_mk = size_t(kMaxM) * kMaxK;
    const size_t max_nk = size_t(kMaxN) * kMaxK;
    const size_t max_mn = size_t(kMaxM) * kMaxN;
    const size_t flush_words =
        size_t(flush_mb) * (1024u * 1024u) / sizeof(uint32_t);
    if (!h.x.alloc(mem, max_mk) || !h.xf.alloc(mem, max_mk) ||
        !h.nibbles.alloc(mem, max_nk / 2u) ||
        !h.scales.alloc(mem, max_nk / 32u) || !h.read_a.alloc(mem, max_mn) ||
        !h.read_b.alloc(mem, max_mn) ||
        !h.wrow.alloc(mem, size_t(kMaxCpuThreads) * kMaxK))
        return false;
    if (!d.x.alloc(mem, max_mk, "x") ||
        !d.nibbles.alloc(mem, max_nk / 2u, "nibbles") ||
        !d.scales.alloc(mem, max_nk / 32u, "scales") ||
        !d.w_bf16.alloc(mem, max_nk, "w_bf16") ||
        !d.y0.alloc(mem, max_mn, "y0") || !d.y1.alloc(mem, max_mn, "y1") ||
        !d.sink.alloc(mem, 1u, "flush_sink"))
        return false;
    if (flush_words > 0u && !d.flush.alloc(mem, flush_words, "flush"))
        return false;
    return true;
}

void fill_exact_fixture(const ShapeCase& sc, uint64_t seed, HostBuffers& h) {
    static const uint16_t xvals[5] = {0x0000u, 0x3E80u, 0x3F00u, 0x3F40u,
                                      0x3F80u};
    static const float xfvals[5] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
    static const uint8_t svals[6] = {119u, 120u, 121u, 122u, 123u, 124u};
    uint64_t s = seed;
    const size_t mk = size_t(sc.M) * sc.K;
    for (size_t i = 0u; i < mk; ++i) {
        const uint32_t pick = static_cast<uint32_t>(splitmix64(s) % 5u);
        h.x.data()[i] = xvals[pick];
        h.xf.data()[i] = xfvals[pick];
    }
    const size_t nib_count = size_t(sc.N) * (sc.K / 2u);
    for (size_t i = 0u; i < nib_count; ++i) {
        const uint64_t hv = splitmix64(s);
        const uint32_t lo = static_cast<uint32_t>(hv % 8u);
        const uint32_t hi = static_cast<uint32_t>((hv >> 8u) % 8u);
        h.nibbles.data()[i] = static_cast<uint8_t>(lo | (hi << 4u));
    }
    const size_t sc_count = size_t(sc.N) * (sc.K / 32u);
    for (size_t i = 0u; i < sc_count; ++i)
        h.scales.data()[i] = svals[splitmix64(s) % 6u];
}

void fill_special_fixture(const ShapeCase& sc, uint64_t seed, HostBuffers& h) {
    uint64_t s = seed;
    const size_t mk = size_t(sc.M) * sc.K;
    for (size_t i = 0u; i < mk; ++i) {
        const uint64_t hv = splitmix64(s);
        uint16_t u;
        if ((hv & 15ull) == 0ull) {
            u = static_cast<uint16_t>((hv & 16ull) ? 0x8000u : 0x0000u);
        } else {
            const uint32_t sign = static_cast<uint32_t>((hv >> 4u) & 1u) << 15u;
            const uint32_t exp = 120u + static_cast<uint32_t>((hv >> 8u) & 7u);
            const uint32_t man = static_cast<uint32_t>((hv >> 16u) & 0x7Fu);
            u = static_cast<uint16_t>(sign | (exp << 7u) | man);
        }
        h.x.data()[i] = u;
        h.xf.data()[i] = bf16_bits_to_f32(u);
    }
    const size_t nib_count = size_t(sc.N) * (sc.K / 2u);
    for (size_t i = 0u; i < nib_count; ++i)
        h.nibbles.data()[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    // Guarantee nibbles 0x8 and 0x0 are covered.
    if (nib_count >= 4u) {
        h.nibbles.data()[0] = 0x88u;
        h.nibbles.data()[1] = 0x80u;
        h.nibbles.data()[2] = 0x08u;
        h.nibbles.data()[3] = 0x00u;
    }
    const uint32_t G = sc.K / 32u;
    const size_t sc_count = size_t(sc.N) * G;
    for (size_t i = 0u; i < sc_count; ++i)
        h.scales.data()[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    // Force all five special scales into the first K block of five rows.
    static const uint8_t forced[5] = {0u, 1u, 253u, 254u, 255u};
    for (uint32_t n = 0u; n < 5u && n < sc.N; ++n)
        h.scales.data()[size_t(n) * G] = forced[n];
}

void fill_timing_fixture(const ShapeCase& sc, uint64_t seed, HostBuffers& h) {
    uint64_t s = seed;
    const size_t mk = size_t(sc.M) * sc.K;
    for (size_t i = 0u; i < mk; ++i) {
        const uint64_t hv = splitmix64(s);
        const uint32_t sign = static_cast<uint32_t>((hv >> 4u) & 1u) << 15u;
        const uint32_t exp = 122u + static_cast<uint32_t>((hv >> 8u) & 7u);
        const uint32_t man = static_cast<uint32_t>((hv >> 16u) & 0x7Fu);
        const uint16_t u = static_cast<uint16_t>(sign | (exp << 7u) | man);
        h.x.data()[i] = u;
        h.xf.data()[i] = bf16_bits_to_f32(u);
    }
    const size_t nib_count = size_t(sc.N) * (sc.K / 2u);
    for (size_t i = 0u; i < nib_count; ++i)
        h.nibbles.data()[i] = static_cast<uint8_t>(splitmix64(s) & 0xFFu);
    const size_t sc_count = size_t(sc.N) * (sc.K / 32u);
    for (size_t i = 0u; i < sc_count; ++i)
        h.scales.data()[i] =
            static_cast<uint8_t>(118u + (splitmix64(s) % 17u));
}

// ---------------------------------------------------------------------------
// CPU reference for the EXACT fixture (parallel over N columns).
// ---------------------------------------------------------------------------
struct CpuRefDiffs {
    uint32_t a = 0u;
    uint32_t b = 0u;
};

CpuRefDiffs cpu_reference_compare(const ShapeCase& sc, HostBuffers& h,
                                  const float* gpu_a, const float* gpu_b) {
    const uint32_t M = sc.M;
    const uint32_t N = sc.N;
    const uint32_t K = sc.K;
    const uint32_t G = K / 32u;
    unsigned nthreads = std::thread::hardware_concurrency();
    if (nthreads == 0u || nthreads > kMaxCpuThreads) nthreads = kMaxCpuThreads;
    if (nthreads > N) nthreads = N;
    std::vector<uint32_t> part_a(nthreads, 0u);
    std::vector<uint32_t> part_b(nthreads, 0u);
    auto worker = [&](unsigned tid) {
        float* wrow = h.wrow.data() + size_t(tid) * K;
        uint32_t da = 0u;
        uint32_t db = 0u;
        for (uint32_t n = tid; n < N; n += nthreads) {
            const uint8_t* row_nib = h.nibbles.data() + size_t(n) * (K / 2u);
            const uint8_t* row_sc = h.scales.data() + size_t(n) * G;
            for (uint32_t blk = 0u; blk < G; ++blk) {
                const uint32_t code = row_sc[blk];
                const uint8_t* src = row_nib + size_t(blk) * 16u;
                float* dst = wrow + size_t(blk) * 32u;
                for (uint32_t q = 0u; q < 16u; ++q) {
                    const uint8_t byte = src[q];
                    dst[2u * q] = bf16_bits_to_f32(
                        dequant_weight_bf16_slow(byte & 0xFu, code));
                    dst[2u * q + 1u] = bf16_bits_to_f32(
                        dequant_weight_bf16_slow(byte >> 4u, code));
                }
            }
            for (uint32_t m = 0u; m < M; ++m) {
                const float* xr = h.xf.data() + size_t(m) * K;
                // Exact fixture: all partial sums are exact in FP32, so four
                // independent accumulators preserve the exact result.
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t k = 0u; k < K; k += 4u) {
                    a0 += xr[k] * wrow[k];
                    a1 += xr[k + 1u] * wrow[k + 1u];
                    a2 += xr[k + 2u] * wrow[k + 2u];
                    a3 += xr[k + 3u] * wrow[k + 3u];
                }
                const float acc = (a0 + a1) + (a2 + a3);
                const float want = relu2_f32(acc);
                const size_t idx = size_t(m) * N + n;
                if (f32_to_bits(want) != f32_to_bits(gpu_a[idx]))
                    da = sat_add_u32(da, 1u);
                if (f32_to_bits(want) != f32_to_bits(gpu_b[idx]))
                    db = sat_add_u32(db, 1u);
            }
        }
        part_a[tid] = da;
        part_b[tid] = db;
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (unsigned t = 1u; t < nthreads; ++t) pool.emplace_back(worker, t);
    worker(0u);
    for (auto& th : pool) th.join();
    CpuRefDiffs out;
    for (unsigned t = 0u; t < nthreads; ++t) {
        out.a = sat_add_u32(out.a, part_a[t]);
        out.b = sat_add_u32(out.b, part_b[t]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Arm runs and timing.
// ---------------------------------------------------------------------------
bool run_arm_a(const ShapeCase& sc, const DevBuffers& d) {
    const uint64_t out_count = uint64_t(sc.M) * sc.N;
    if (!check_hip(launch_dequant_mxfp4_to_bf16(d.nibbles.p, d.scales.p,
                                                d.w_bf16.p, sc.N, sc.K),
                   "Arm A dequant"))
        return false;
    if (!check_hip(launch_bf16_wmma_gemm(d.x.p, d.w_bf16.p, d.y0.p, sc.M, sc.N,
                                         sc.K),
                   "Arm A bf16 wmma gemm"))
        return false;
    if (!check_hip(launch_relu2_act(d.y0.p, d.y1.p, out_count), "Arm A relu2"))
        return false;
    return true;
}

bool run_arm_b(const ShapeCase& sc, const DevBuffers& d) {
    return check_hip(launch_mxfp4_wmma_relu2(d.x.p, d.nibbles.p, d.scales.p,
                                             d.y0.p, sc.M, sc.N, sc.K),
                     "Arm B fused kernel");
}

bool upload_fixture(const ShapeCase& sc, const HostBuffers& h,
                    const DevBuffers& d) {
    const size_t mk = size_t(sc.M) * sc.K;
    const size_t nib_count = size_t(sc.N) * (sc.K / 2u);
    const size_t sc_count = size_t(sc.N) * (sc.K / 32u);
    return d.x.copy_from(h.x.data(), mk, "upload x") &&
           d.nibbles.copy_from(h.nibbles.data(), nib_count, "upload nibbles") &&
           d.scales.copy_from(h.scales.data(), sc_count, "upload scales");
}

bool time_arm(const ShapeCase& sc, const DevBuffers& d, bool arm_b,
              bool flush_enabled, EventGuard& start, EventGuard& stop,
              double& out_ms) {
    if (!launch_flush(d.flush.p, d.flush.count, d.sink.p, flush_enabled))
        return false;
    if (!check_hip(hipEventRecord(start.ev, nullptr), "event start")) return false;
    if (!(arm_b ? run_arm_b(sc, d) : run_arm_a(sc, d))) return false;
    if (!check_hip(hipEventRecord(stop.ev, nullptr), "event stop")) return false;
    if (!check_hip(hipEventSynchronize(stop.ev), "event sync")) return false;
    float ms_f = 0.0f;
    if (!check_hip(hipEventElapsedTime(&ms_f, start.ev, stop.ev),
                   "event elapsed"))
        return false;
    out_ms = static_cast<double>(ms_f);
    return check_hip(hipGetLastError(), "post-arm error check");
}

struct Stats {
    double median;
    double mean;
    double min;
    double max;
};

Stats compute_stats(std::vector<double> v) {
    Stats s{0.0, 0.0, 0.0, 0.0};
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    s.min = v.front();
    s.max = v.back();
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / double(n);
    s.median = (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
    return s;
}

bool run_shape(size_t shape_idx, const ShapeCase& sc, const Args& args,
               HostBuffers& h, DevBuffers& d, EventGuard& ev_start,
               EventGuard& ev_stop, bool& all_parity_ok, bool& all_speed_ok) {
    const uint32_t M = sc.M;
    const uint32_t N = sc.N;
    const uint32_t K = sc.K;
    const size_t out_elems = size_t(M) * N;
    const uint64_t out_bytes = uint64_t(out_elems) * 4ull;
    const size_t mk = size_t(M) * K;
    const size_t nib_count = size_t(N) * (K / 2u);
    const size_t sc_count = size_t(N) * (K / 32u);

    // ------------------------------------------------------------------
    // 1. EXACT fixture parity (CPU vs Arm A vs Arm B, bit for bit).
    // ------------------------------------------------------------------
    fill_exact_fixture(sc, 0x1111000000000000ull + shape_idx, h);
    if (!upload_fixture(sc, h, d)) return false;
    if (!poison_parity_outputs(d.w_bf16.p, d.w_bf16.count * sizeof(uint16_t),
                               0xFFu, "exact poison w_bf16"))
        return false;
    if (!poison_parity_outputs(d.y0.p, out_bytes, 0xFFu, "exact poison y0"))
        return false;
    if (!poison_parity_outputs(d.y1.p, out_bytes, 0xAAu, "exact poison y1"))
        return false;
    if (!run_arm_a(sc, d)) return false;
    if (!d.y1.copy_to(h.read_a.data(), out_elems, "exact read arm A"))
        return false;
    if (!poison_parity_outputs(d.y0.p, out_bytes, 0x55u, "exact poison armB"))
        return false;
    if (!run_arm_b(sc, d)) return false;
    if (!d.y0.copy_to(h.read_b.data(), out_elems, "exact read arm B"))
        return false;
    const uint32_t exact_ab = diff_bits_u32(h.read_a.data(), h.read_b.data(),
                                            out_elems);
    const CpuRefDiffs ref = cpu_reference_compare(sc, h, h.read_a.data(),
                                                 h.read_b.data());
    const uint32_t exact_a = ref.a;
    const uint32_t exact_b = ref.b;

    // ------------------------------------------------------------------
    // 2. SPECIAL fixture parity (all scales incl. 0,1,253..255, nibble 0x8).
    // ------------------------------------------------------------------
    fill_special_fixture(sc, 0x2222000000000000ull + shape_idx, h);
    if (!upload_fixture(sc, h, d)) return false;
    if (!poison_parity_outputs(d.w_bf16.p, d.w_bf16.count * sizeof(uint16_t),
                               0xFFu, "special poison w_bf16"))
        return false;
    if (!poison_parity_outputs(d.y1.p, out_bytes, 0xFFu, "special poison y1"))
        return false;
    if (!poison_parity_outputs(d.y0.p, out_bytes, 0xAAu, "special poison y0"))
        return false;
    if (!run_arm_a(sc, d)) return false;
    if (!d.y1.copy_to(h.read_a.data(), out_elems, "special read arm A"))
        return false;
    if (!poison_parity_outputs(d.y0.p, out_bytes, 0x55u, "special poison armB"))
        return false;
    if (!run_arm_b(sc, d)) return false;
    if (!d.y0.copy_to(h.read_b.data(), out_elems, "special read arm B"))
        return false;
    const uint32_t special_ab = diff_bits_u32(h.read_a.data(), h.read_b.data(),
                                              out_elems);

    // ------------------------------------------------------------------
    // 3. TIMING fixture: check Arm A vs Arm B, then AB/BA timing.
    // ------------------------------------------------------------------
    fill_timing_fixture(sc, 0x3333000000000000ull + shape_idx, h);
    if (!upload_fixture(sc, h, d)) return false;
    if (!poison_parity_outputs(d.y1.p, out_bytes, 0xFFu, "timing poison y1"))
        return false;
    if (!poison_parity_outputs(d.y0.p, out_bytes, 0xAAu, "timing poison y0"))
        return false;
    if (!run_arm_a(sc, d)) return false;
    if (!d.y1.copy_to(h.read_a.data(), out_elems, "timing read arm A"))
        return false;
    if (!poison_parity_outputs(d.y0.p, out_bytes, 0x55u, "timing poison armB"))
        return false;
    if (!run_arm_b(sc, d)) return false;
    if (!d.y0.copy_to(h.read_b.data(), out_elems, "timing read arm B"))
        return false;
    const uint32_t timed_ab = diff_bits_u32(h.read_a.data(), h.read_b.data(),
                                            out_elems);

    const bool parity_ok =
        exact_a == 0u && exact_b == 0u && exact_ab == 0u && special_ab == 0u &&
        timed_ab == 0u && (mk > 0u) && (nib_count > 0u) && (sc_count > 0u);
    if (!parity_ok) all_parity_ok = false;

    const bool flush_enabled = args.flush_mb > 0u;
    for (unsigned i = 0u; i < args.warmup; ++i) {
        if (!launch_flush(d.flush.p, d.flush.count, d.sink.p, flush_enabled))
            return false;
        if (!(i & 1u)) {
            if (!run_arm_a(sc, d) || !run_arm_b(sc, d)) return false;
        } else {
            if (!run_arm_b(sc, d) || !run_arm_a(sc, d)) return false;
        }
    }
    if (!check_hip(hipDeviceSynchronize(), "warmup sync")) return false;

    std::vector<double> ta;
    std::vector<double> tb;
    ta.reserve(args.reps);
    tb.reserve(args.reps);
    for (unsigned rep = 0u; rep < args.reps; ++rep) {
        double ms = 0.0;
        if ((rep & 1u) == 0u) {
            if (!time_arm(sc, d, false, flush_enabled, ev_start, ev_stop, ms))
                return false;
            ta.push_back(ms);
            if (!time_arm(sc, d, true, flush_enabled, ev_start, ev_stop, ms))
                return false;
            tb.push_back(ms);
        } else {
            if (!time_arm(sc, d, true, flush_enabled, ev_start, ev_stop, ms))
                return false;
            tb.push_back(ms);
            if (!time_arm(sc, d, false, flush_enabled, ev_start, ev_stop, ms))
                return false;
            ta.push_back(ms);
        }
    }
    const Stats sa = compute_stats(ta);
    const Stats sb = compute_stats(tb);

    const double flops = 2.0 * double(M) * double(N) * double(K);
    const double b_bytes = 2.0 * double(M) * K + double(N) * K / 2.0 +
                           double(N) * K / 32.0 + 4.0 * double(M) * N;
    const double a_bytes = 2.0 * double(M) * K + 4.53125 * double(N) * K +
                           12.0 * double(M) * N;
    const double a_s = sa.median * 1e-3;
    const double b_s = sb.median * 1e-3;
    const double a_tflops = a_s > 0.0 ? flops / a_s / 1e12 : 0.0;
    const double b_tflops = b_s > 0.0 ? flops / b_s / 1e12 : 0.0;
    const double a_gbps = a_s > 0.0 ? a_bytes / a_s / 1e9 : 0.0;
    const double b_gbps = b_s > 0.0 ? b_bytes / b_s / 1e9 : 0.0;
    const double a_peak_pct = 100.0 * a_tflops / kPeakBf16Tflops;
    const double b_peak_pct = 100.0 * b_tflops / kPeakBf16Tflops;
    const double b_gemm_ref_pct = 100.0 * b_tflops / kRefGemmTflops;
    const double b_dram_pct = 100.0 * b_gbps / kMeasuredDramGbps;
    const double a_dram_pct = 100.0 * a_gbps / kMeasuredDramGbps;
    const double compute_us = flops / (kPeakBf16Tflops * 1e12) * 1e6;
    const double mem_us_b = b_bytes / (kMeasuredDramGbps * 1e9) * 1e6;
    const double mem_us_a = a_bytes / (kMeasuredDramGbps * 1e9) * 1e6;
    const double roofline_us = std::max(compute_us, mem_us_b);
    const double roofline_pct =
        sb.median > 0.0 ? 100.0 * (roofline_us * 1e-3) / sb.median : 0.0;
    const double speedup = sb.median > 0.0 ? sa.median / sb.median : 0.0;
    const bool speed_ok = sa.median > 0.0 && sb.median > 0.0 &&
                          sb.median < sa.median;
    if (!speed_ok) all_speed_ok = false;
    const bool verdict = parity_ok && speed_ok;

    std::printf(
        "RESULT shape=%s M=%u N=%u K=%u reps=%u warmup=%u flush_mb=%u "
        "parity=%s exact_a_diffs=%u exact_b_diffs=%u exact_ab_diffs=%u "
        "special_ab_diffs=%u timed_ab_diffs=%u "
        "a_median_ms=%.4f a_mean_ms=%.4f a_min_ms=%.4f a_max_ms=%.4f "
        "b_median_ms=%.4f b_mean_ms=%.4f b_min_ms=%.4f b_max_ms=%.4f "
        "a_tflops=%.2f a_peak_pct=%.1f a_gbps=%.1f a_dram_pct=%.1f "
        "b_tflops=%.2f b_peak_pct=%.1f b_gemm_ref_pct=%.1f b_gbps=%.1f "
        "b_dram_pct=%.1f compute_us=%.1f mem_us_b=%.1f mem_us_a=%.1f "
        "roofline_us=%.1f roofline_pct=%.1f speedup=%.2f verdict=%s\n",
        sc.name, M, N, K, args.reps, args.warmup, args.flush_mb,
        parity_ok ? "PASS" : "FAIL", exact_a, exact_b, exact_ab, special_ab,
        timed_ab, sa.median, sa.mean, sa.min, sa.max, sb.median, sb.mean,
        sb.min, sb.max, a_tflops, a_peak_pct, a_gbps, a_dram_pct, b_tflops,
        b_peak_pct, b_gemm_ref_pct, b_gbps, b_dram_pct, compute_us, mem_us_b,
        mem_us_a, roofline_us, roofline_pct, speedup,
        verdict ? "PASS" : "FAIL");
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    if (args.help) {
        print_usage(argv[0]);
        return 0;
    }
    std::printf("CONFIG reps=%u warmup=%u flush_mb=%u shapes=%zu\n", args.reps,
                args.warmup, args.flush_mb, kNumShapes);
    std::printf("CEILING peak_bf16_tflops=%.1f ref_gemm_tflops=%.1f "
                "measured_dram_gbps=%.1f\n",
                kPeakBf16Tflops, kRefGemmTflops, kMeasuredDramGbps);

    MemTracker mem(kMemoryCapBytes);
    HostBuffers hb;
    DevBuffers db;
    if (!alloc_buffers(mem, args.flush_mb, hb, db)) {
        std::fprintf(stderr, "BENCH_ALLOC_FAILED\n");
        return 1;
    }
    EventGuard ev_start;
    EventGuard ev_stop;
    if (!ev_start.create("event start create") ||
        !ev_stop.create("event stop create"))
        return 1;

    bool all_parity_ok = true;
    bool all_speed_ok = true;
    bool runs_ok = true;
    for (size_t i = 0u; i < kNumShapes; ++i) {
        if (!run_shape(i, kShapes[i], args, hb, db, ev_start, ev_stop,
                       all_parity_ok, all_speed_ok)) {
            runs_ok = false;
            break;
        }
    }
    std::printf("SIZE_BUDGET gpu_bound_mib=%.3f host_bound_mib=%.3f "
                "total_bound_mib=%.3f tracked_peak_mib=%.3f cap_mib=%.3f\n",
                double(kGpuBoundBytes) / double(kMiB),
                double(kHostBoundBytes) / double(kMiB),
                double(kTotalBoundBytes) / double(kMiB),
                double(mem.peak) / double(kMiB),
                double(kMemoryCapBytes) / double(kMiB));
    const bool pass = runs_ok && all_parity_ok && all_speed_ok;
    std::printf("BENCH_SUMMARY shapes=%zu parity=%s speed=%s verdict=%s\n",
                kNumShapes, all_parity_ok ? "PASS" : "FAIL",
                all_speed_ok ? "PASS" : "FAIL", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
