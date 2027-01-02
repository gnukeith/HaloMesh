// LD-DEC21 Track 3: standalone cold-prefill FFN benchmark and bit-exact
// parity gate (W1 -> relu^2 -> W2) for gfx1151 MXFP4 WMMA kernels.
//
// Arms (AB/BA alternating per rep; --flush-mb 64 MiB cache flush before
// every timed launch):
//   Arm A (unfused baseline, 5 kernels):
//     dequant(W1) -> bf16_wmma_gemm(X, W1) -> relu2_bf16_act
//     dequant(W2) -> bf16_wmma_gemm(H_bf16, W2)
//   Arm B (2 kernels):
//     mxfp4_w1_relu2_bf16_tilemask_kernel -> H_bf16 + packed tile_nz mask
//     mxfp4_w2_wmma_skip_kernel           -> Y (exact zero-tile skipping;
//                                            w2_finite flag disables skipping
//                                            when any W2 scale >= 253)
//
// Parity phases per shape (before timing):
//   EXACT       : nonnegative exact-arithmetic two-layer fixture (W1 scales
//                 shifted down by 2 for K_in > 2048 so dense TP3 is 100%
//                 active tanh branch, 0 saturated). CPU reference (parallel
//                 two-layer ref) vs Arm A vs Arm B bit-exact on H_bf16 and Y;
//                 device tile_nz mask vs CPU H mask bit-exact; pre-activation
//                 stats require 0 zero / 0 saturated / 100% active.
//   SPECIAL-H   : W1 special scales {0,1,253,254,255} with large positive X;
//                 forced rows 0,1 (sc=0/1 nib 0x11 subnormal weights) are
//                 bit-exact Arm A==B + hw_wmma_bf16_ftz observation rows
//                 (all 0x0000 on gfx1151 FTZ, distinct nonzero if preserved);
//                 rows 5,6 (sc=0/1 nib 0x77 -> normal 0x0140/0x01C0) must be
//                 nonzero normal BF16 and distinct; row 7 (sc=0 nib 0x99 ->
//                 slow negative -> +0.0, buggy fast +Inf -> 0x4380) must be
//                 exactly 0x0000; row 4 sc=255 -> NaN H.
//   SPECIAL-Y   : finite W1 (forced rows sc 0,1,140, last 32 rows negative
//                 -> zero H last K32 block) + W2 special scales including
//                 guard rows sc=255/254/253 in the zero-mask block. w2_finite
//                 is 0, so Arm B disables skipping and runs the standard WMMA
//                 path, preserving NaN for cols 16..63; isolated W2 rows 0,1
//                 (sc=0/1 nib 0x77 normal) give nonzero finite normal Y with
//                 exact 2x ratio; rows 7,8 (sc=0/1 nib 0x11 subnormal) are
//                 Arm A==B bit-exact + hw_wmma_bf16_ftz observation cols.
//   TIMING      : 7 sparsity modes per shape, each checked Arm A vs Arm B
//                 bit-exact and tile_nz vs H bit-exact before AB/BA timing:
//                 dense (0%), unif85/90/95 (uniform element sparsity, ~0%
//                 tiles skip), struct50/struct75 (K32-aligned dead neuron
//                 blocks -> 50%/75% zero 16x16 tiles), struct75_k16
//                 (independent 16-channel dead tiles -> 75% zero tiles,
//                 ~56% zero K32 blocks). All timing modes use active tanh
//                 region scales.
// Every parity arm is preceded by poison with distinct patterns (w_bf16 0xFF,
// h_bf16 0xAA Arm A / 0x66 Arm B, tile_nz 0xFF, y_a 0x55, arm_b_y 0x33) so
// a no-op or shared unwritten row cannot match accidentally.
//
// Build on the dev/build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
//     -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o flash_prefill_ffn_bench \
//     flash_prefill_ffn_bench.hip -lamdhip64
// Offline gfx1151 compile + ISA audit (ROCm Clang 22, no hipcc, no GPU):
//   /usr/lib64/rocm/llvm/bin/clang++ -O3 -DNDEBUG -std=c++20 \
//     -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
//     -fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee \
//     -mno-wavefrontsize64 --rocm-path=/usr --offload-arch=gfx1151 -I. \
//     --hip-link flash_prefill_ffn_bench.hip -L/usr/lib64 -lamdhip64 \
//     -o flash_prefill_ffn_bench

#include <hip/hip_runtime.h>

#include "flash_prefill_ffn_gfx1151.hip"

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

constexpr double kPeakBf16Tflops = 59.4;
constexpr double kRefGemmTflops = 36.9;
constexpr double kMeasuredDramGbps = 212.0;

struct ShapeCase {
    const char* name;
    uint32_t M;
    uint32_t Kin;
    uint32_t Nmid;
    uint32_t Nout;
};

constexpr ShapeCase kShapes[] = {
    {"routed_expert", 64u, kRoutedKIn, kRoutedNMid, kRoutedNOut},
    {"routed_expert", 128u, kRoutedKIn, kRoutedNMid, kRoutedNOut},
    {"routed_expert", 160u, kRoutedKIn, kRoutedNMid, kRoutedNOut},
    {"routed_expert", 256u, kRoutedKIn, kRoutedNMid, kRoutedNOut},
    {"dense_tp3", 64u, kDenseKIn, kDenseNMid, kDenseNOut},
    {"dense_tp3", 128u, kDenseKIn, kDenseNMid, kDenseNOut},
    {"dense_tp3", 160u, kDenseKIn, kDenseNMid, kDenseNOut},
    {"dense_tp3", 256u, kDenseKIn, kDenseNMid, kDenseNOut},
};
constexpr size_t kNumShapes = sizeof(kShapes) / sizeof(kShapes[0]);

constexpr SparsityMode kModes[] = {
    SparsityMode::Dense,    SparsityMode::Unif85,      SparsityMode::Unif90,
    SparsityMode::Unif95,   SparsityMode::Struct50,    SparsityMode::Struct75,
    SparsityMode::Struct75K16,
};
constexpr size_t kNumModes = sizeof(kModes) / sizeof(kModes[0]);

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

[[noreturn]] void arg_error(const char* what, const char* detail,
                            const char* prog) {
    std::fprintf(stderr, "BENCH_ARG_ERROR %s%s%s\n", what,
                 detail != nullptr ? " " : "",
                 detail != nullptr ? detail : "");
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
                         "MEM_BUDGET_ERROR current=%zu add=%zu limit=%zu\n",
                         cur, bytes, limit);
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
    std::fprintf(stderr, "HIP_ERROR during %s: %s\n", what,
                 hipGetErrorString(e));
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
    hipLaunchKernelGGL(bench_flush_kernel, dim3(1024), dim3(256), 0, nullptr,
                       buf, words, sink);
    return check_hip(hipGetLastError(), "flush launch");
}

bool poison_parity_outputs(void* dev_ptr, size_t bytes, uint8_t pattern,
                           const char* what) {
    if (dev_ptr == nullptr || bytes == 0u) return false;
    if (!check_hip(hipMemset(dev_ptr, static_cast<int>(pattern), bytes), what))
        return false;
    return check_hip(hipDeviceSynchronize(), "poison sync");
}

// ---------------------------------------------------------------------------
// Buffers.
// ---------------------------------------------------------------------------
struct HostBuffers {
    HostBuf<uint16_t> x;
    HostBuf<uint8_t> nibbles;
    HostBuf<uint8_t> scales;
    HostBuf<uint16_t> href;   // H_ref / Arm A H copy
    HostBuf<float> yref;      // Y_ref (EXACT fixture)
    HostBuf<uint8_t> chunk_a;
    HostBuf<uint8_t> chunk_b;
    HostBuf<float> wrow;      // kMaxCpuThreads * kMaxNMid scratch
};

struct DevBuffers {
    DevBuf<uint16_t> x;
    DevBuf<uint8_t> w1_nib;
    DevBuf<uint8_t> w1_sc;
    DevBuf<uint8_t> w2_nib;
    DevBuf<uint8_t> w2_sc;
    DevBuf<uint16_t> w_bf16;  // Arm A weights; prefix also Arm B Y alias
    DevBuf<uint16_t> h_bf16;
    DevBuf<float> y_a;        // H_pre FP32 workspace then Arm A Y
    DevBuf<uint32_t> tile_nz;
    DevBuf<uint32_t> flush;
    DevBuf<uint32_t> sink;
};

// Arm B never reads materialized BF16 weights, so its final FP32 Y output
// reuses the prefix of w_bf16 (fits for all target shapes; M*N_out*4 bytes
// <= kMaxWElts*2 bytes). Arm A's Y lives in y_a, so both survive parity.
float* arm_b_y(DevBuffers& d) {
    return reinterpret_cast<float*>(d.w_bf16.p);
}

bool alloc_buffers(MemTracker& mem, unsigned flush_mb, HostBuffers& h,
                   DevBuffers& d) {
    const size_t max_nib = std::max(size_t(kMaxNMid) * (kMaxKIn / 2u),
                                    size_t(kMaxNOut) * (kMaxNMid / 2u));
    const size_t max_scale = std::max(size_t(kMaxNMid) * (kMaxKIn / 32u),
                                      size_t(kMaxNOut) * (kMaxNMid / 32u));
    const size_t flush_words =
        size_t(flush_mb) * (1024u * 1024u) / sizeof(uint32_t);
    if (!h.x.alloc(mem, size_t(kMaxM) * kMaxKIn) ||
        !h.nibbles.alloc(mem, max_nib) || !h.scales.alloc(mem, max_scale) ||
        !h.href.alloc(mem, size_t(kMaxM) * kMaxNMid) ||
        !h.yref.alloc(mem, size_t(kMaxM) * kMaxNOut) ||
        !h.chunk_a.alloc(mem, kCompareChunkBytes) ||
        !h.chunk_b.alloc(mem, kCompareChunkBytes) ||
        !h.wrow.alloc(mem, size_t(kMaxCpuThreads) * kMaxNMid))
        return false;
    if (!d.x.alloc(mem, size_t(kMaxM) * kMaxKIn, "x") ||
        !d.w1_nib.alloc(mem, size_t(kMaxNMid) * (kMaxKIn / 2u), "w1_nib") ||
        !d.w1_sc.alloc(mem, size_t(kMaxNMid) * (kMaxKIn / 32u), "w1_sc") ||
        !d.w2_nib.alloc(mem, size_t(kMaxNOut) * (kMaxNMid / 2u), "w2_nib") ||
        !d.w2_sc.alloc(mem, size_t(kMaxNOut) * (kMaxNMid / 32u), "w2_sc") ||
        !d.w_bf16.alloc(mem, kMaxWElts, "w_bf16") ||
        !d.h_bf16.alloc(mem, size_t(kMaxM) * kMaxNMid, "h_bf16") ||
        !d.y_a.alloc(mem, size_t(kMaxM) * kMaxNMid, "y_a") ||
        !d.tile_nz.alloc(mem, kTileNzAllocBytes / sizeof(uint32_t), "tile_nz") ||
        !d.sink.alloc(mem, 4u, "flush_sink"))
        return false;
    if (flush_words > 0u && !d.flush.alloc(mem, flush_words, "flush"))
        return false;
    return true;
}

// ---------------------------------------------------------------------------
// Upload / arm runners.
// ---------------------------------------------------------------------------
bool upload_x(const ShapeCase& sc, const HostBuffers& h, DevBuffers& d) {
    const size_t n = size_t(sc.M) * sc.Kin;
    return check_hip(hipMemcpy(d.x.p, h.x.data(), n * sizeof(uint16_t),
                               hipMemcpyHostToDevice),
                     "upload x");
}

bool upload_w(DevBuf<uint8_t>& nib, DevBuf<uint8_t>& sc, const HostBuffers& h,
              uint32_t N, uint32_t K) {
    const size_t nib_n = size_t(N) * (K / 2u);
    const size_t sc_n = size_t(N) * (K / 32u);
    return check_hip(hipMemcpy(nib.p, h.nibbles.data(), nib_n,
                               hipMemcpyHostToDevice),
                     "upload nibbles") &&
           check_hip(hipMemcpy(sc.p, h.scales.data(), sc_n,
                               hipMemcpyHostToDevice),
                     "upload scales");
}

bool run_arm_a_full(const ShapeCase& sc, DevBuffers& d) {
    const uint64_t h_count = uint64_t(sc.M) * sc.Nmid;
    if (!check_hip(launch_dequant_mxfp4_to_bf16(
                       d.w1_nib.p, d.w1_sc.p, d.w_bf16.p, sc.Nmid, sc.Kin),
                   "Arm A dequant W1"))
        return false;
    if (!check_hip(launch_bf16_wmma_gemm(d.x.p, d.w_bf16.p, d.y_a.p, sc.M,
                                        sc.Nmid, sc.Kin),
                   "Arm A bf16 wmma W1"))
        return false;
    if (!check_hip(launch_relu2_bf16_act(d.y_a.p, d.h_bf16.p, h_count),
                   "Arm A relu2_bf16"))
        return false;
    if (!check_hip(launch_dequant_mxfp4_to_bf16(
                       d.w2_nib.p, d.w2_sc.p, d.w_bf16.p, sc.Nout, sc.Nmid),
                   "Arm A dequant W2"))
        return false;
    if (!check_hip(launch_bf16_wmma_gemm(d.h_bf16.p, d.w_bf16.p, d.y_a.p, sc.M,
                                        sc.Nout, sc.Nmid),
                   "Arm A bf16 wmma W2"))
        return false;
    return true;
}

bool run_arm_a_w1(const ShapeCase& sc, DevBuffers& d) {
    const uint64_t h_count = uint64_t(sc.M) * sc.Nmid;
    if (!check_hip(launch_dequant_mxfp4_to_bf16(
                       d.w1_nib.p, d.w1_sc.p, d.w_bf16.p, sc.Nmid, sc.Kin),
                   "Arm A W1 dequant"))
        return false;
    if (!check_hip(launch_bf16_wmma_gemm(d.x.p, d.w_bf16.p, d.y_a.p, sc.M,
                                        sc.Nmid, sc.Kin),
                   "Arm A W1 gemm"))
        return false;
    if (!check_hip(launch_relu2_bf16_act(d.y_a.p, d.h_bf16.p, h_count),
                   "Arm A W1 relu2_bf16"))
        return false;
    return true;
}

bool run_arm_b_full(const ShapeCase& sc, DevBuffers& d, bool w2_finite) {
    const uint32_t mask_bytes = tile_nz_word_bytes(sc.M, sc.Nmid);
    if (!check_hip(launch_mxfp4_w1_relu2_bf16_tilemask(
                       d.x.p, d.w1_nib.p, d.w1_sc.p, d.h_bf16.p, d.tile_nz.p,
                       sc.M, sc.Nmid, sc.Kin, mask_bytes),
                   "Arm B W1 fused+mask"))
        return false;
    if (!check_hip(launch_mxfp4_w2_wmma_skip(
                       d.h_bf16.p, d.w2_nib.p, d.w2_sc.p, d.tile_nz.p,
                       arm_b_y(d), sc.M, sc.Nout, sc.Nmid, mask_bytes,
                       w2_finite),
                   "Arm B W2 skip"))
        return false;
    return true;
}

bool run_arm_b_w1(const ShapeCase& sc, DevBuffers& d) {
    const uint32_t mask_bytes = tile_nz_word_bytes(sc.M, sc.Nmid);
    return check_hip(launch_mxfp4_w1_relu2_bf16_tilemask(
                         d.x.p, d.w1_nib.p, d.w1_sc.p, d.h_bf16.p, d.tile_nz.p,
                         sc.M, sc.Nmid, sc.Kin, mask_bytes),
                     "Arm B W1 fused+mask");
}

// ---------------------------------------------------------------------------
// CPU exact two-layer reference (EXACT fixture only).
// ---------------------------------------------------------------------------
struct ExactW1Stats {
    uint64_t zero;
    uint64_t active;
    uint64_t sat;
};

struct ThreadW1State {
    uint64_t zero = 0u;
    uint64_t active = 0u;
    uint64_t sat = 0u;
};

bool cpu_ref_w1_exact(const ShapeCase& sc, HostBuffers& h, ExactW1Stats& st) {
    const uint32_t M = sc.M;
    const uint32_t Kin = sc.Kin;
    const uint32_t Nmid = sc.Nmid;
    unsigned nthreads = std::thread::hardware_concurrency();
    if (nthreads == 0u || nthreads > kMaxCpuThreads) nthreads = kMaxCpuThreads;
    if (nthreads > Nmid) nthreads = Nmid;
    std::vector<ThreadW1State> part(nthreads);
    auto worker = [&](unsigned tid) {
        float* wrow = h.wrow.data() + size_t(tid) * kMaxNMid;
        const uint8_t* nib = h.nibbles.data();
        const uint8_t* sca = h.scales.data();
        const uint16_t* x = h.x.data();
        uint16_t* href = h.href.data();
        const uint32_t G = Kin / 32u;
        ThreadW1State loc{};
        for (uint32_t n = tid; n < Nmid; n += nthreads) {
            const uint8_t* rn = nib + size_t(n) * (Kin / 2u);
            const uint8_t* rs = sca + size_t(n) * G;
            for (uint32_t b = 0u; b < G; ++b) {
                const uint32_t code = rs[b];
                const uint8_t* src = rn + size_t(b) * 16u;
                float* dst = wrow + size_t(b) * 32u;
                for (uint32_t q = 0u; q < 16u; ++q) {
                    const uint8_t byte = src[q];
                    dst[2u * q] = bf16_bits_to_f32(
                        dequant_weight_bf16_slow(byte & 0xFu, code));
                    dst[2u * q + 1u] = bf16_bits_to_f32(
                        dequant_weight_bf16_slow(byte >> 4u, code));
                }
            }
            for (uint32_t m = 0u; m < M; ++m) {
                const uint16_t* xr = x + size_t(m) * Kin;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t k = 0u; k < Kin; k += 4u) {
                    a0 += bf16_bits_to_f32(xr[k]) * wrow[k];
                    a1 += bf16_bits_to_f32(xr[k + 1u]) * wrow[k + 1u];
                    a2 += bf16_bits_to_f32(xr[k + 2u]) * wrow[k + 2u];
                    a3 += bf16_bits_to_f32(xr[k + 3u]) * wrow[k + 3u];
                }
                const float acc = (a0 + a1) + (a2 + a3);
                if (acc <= 0.0f) {
                    ++loc.zero;
                } else if (acc < 144.32001f) {
                    ++loc.active;
                } else {
                    ++loc.sat;
                }
                href[size_t(m) * Nmid + n] =
                    static_cast<uint16_t>(relu2_to_bf16_bits(acc));
            }
        }
        part[tid] = loc;
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (unsigned t = 1u; t < nthreads; ++t) pool.emplace_back(worker, t);
    worker(0u);
    for (auto& th : pool) th.join();
    st.zero = 0u;
    st.active = 0u;
    st.sat = 0u;
    for (unsigned t = 0u; t < nthreads; ++t) {
        st.zero += part[t].zero;
        st.active += part[t].active;
        st.sat += part[t].sat;
    }
    return true;
}

bool cpu_ref_y_exact(const ShapeCase& sc, HostBuffers& h) {
    const uint32_t M = sc.M;
    const uint32_t Nmid = sc.Nmid;
    const uint32_t Nout = sc.Nout;
    unsigned nthreads = std::thread::hardware_concurrency();
    if (nthreads == 0u || nthreads > kMaxCpuThreads) nthreads = kMaxCpuThreads;
    if (nthreads > Nout) nthreads = Nout;
    auto worker = [&](unsigned tid) {
        float* wrow = h.wrow.data() + size_t(tid) * kMaxNMid;
        const uint8_t* nib = h.nibbles.data();
        const uint8_t* sca = h.scales.data();
        const uint16_t* href = h.href.data();
        float* yref = h.yref.data();
        const uint32_t G = Nmid / 32u;
        for (uint32_t n = tid; n < Nout; n += nthreads) {
            const uint8_t* rn = nib + size_t(n) * (Nmid / 2u);
            const uint8_t* rs = sca + size_t(n) * G;
            for (uint32_t b = 0u; b < G; ++b) {
                const uint32_t code = rs[b];
                const uint8_t* src = rn + size_t(b) * 16u;
                float* dst = wrow + size_t(b) * 32u;
                for (uint32_t q = 0u; q < 16u; ++q) {
                    const uint8_t byte = src[q];
                    dst[2u * q] = bf16_bits_to_f32(
                        dequant_weight_bf16_slow(byte & 0xFu, code));
                    dst[2u * q + 1u] = bf16_bits_to_f32(
                        dequant_weight_bf16_slow(byte >> 4u, code));
                }
            }
            for (uint32_t m = 0u; m < M; ++m) {
                const uint16_t* hr = href + size_t(m) * Nmid;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t k = 0u; k < Nmid; k += 4u) {
                    a0 += bf16_bits_to_f32(hr[k]) * wrow[k];
                    a1 += bf16_bits_to_f32(hr[k + 1u]) * wrow[k + 1u];
                    a2 += bf16_bits_to_f32(hr[k + 2u]) * wrow[k + 2u];
                    a3 += bf16_bits_to_f32(hr[k + 3u]) * wrow[k + 3u];
                }
                yref[size_t(m) * Nout + n] = (a0 + a1) + (a2 + a3);
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(nthreads);
    for (unsigned t = 1u; t < nthreads; ++t) pool.emplace_back(worker, t);
    worker(0u);
    for (auto& th : pool) th.join();
    return true;
}

// ---------------------------------------------------------------------------
// Device output / H scanning helpers.
// ---------------------------------------------------------------------------
struct HScanResult {
    uint32_t h_diffs;
    uint32_t mask_diffs;
    uint64_t h_zero;
    uint64_t h_eq256;
    uint64_t h_total;
    uint32_t zero_tiles;
    uint32_t valid_tiles;
    uint32_t zero_mask_bytes;
    uint32_t mask_bytes_total;
};

bool compare_dev_h_to_ref(const ShapeCase& sc, DevBuffers& d, HostBuffers& h,
                          const uint16_t* ref_h, uint32_t& diffs) {
    const uint32_t M = sc.M;
    const uint32_t Nmid = sc.Nmid;
    const uint32_t m16_tiles = ceil_div_u32(M, 16u);
    uint32_t cnt = 0u;
    for (uint32_t m16 = 0u; m16 < m16_tiles; ++m16) {
        const uint32_t row0 = m16 * 16u;
        const uint32_t rows = std::min(16u, M - row0);
        const size_t elems = size_t(rows) * Nmid;
        if (!check_hip(hipMemcpy(h.chunk_b.data(),
                                 d.h_bf16.p + size_t(row0) * Nmid,
                                 elems * sizeof(uint16_t),
                                 hipMemcpyDeviceToHost),
                       "read H chunk"))
            return false;
        const uint16_t* got = reinterpret_cast<const uint16_t*>(h.chunk_b.data());
        const uint16_t* ref = ref_h + size_t(row0) * Nmid;
        for (size_t i = 0u; i < elems; ++i)
            if (got[i] != ref[i]) cnt = sat_add_u32(cnt, 1u);
    }
    diffs = cnt;
    return true;
}

bool scan_h_and_mask(const ShapeCase& sc, DevBuffers& d, HostBuffers& h,
                     const uint16_t* ref_h, uint16_t* out_copy_h,
                     bool check_mask, HScanResult& res) {
    const uint32_t M = sc.M;
    const uint32_t Nmid = sc.Nmid;
    const uint32_t mask_bytes = tile_nz_word_bytes(M, Nmid);
    const uint32_t G = Nmid / 32u;
    const uint32_t m16_tiles = ceil_div_u32(M, 16u);
    const uint32_t k16_tiles = Nmid / 16u;
    uint32_t expected_words[kTileNzAllocBytes / 4u];
    std::memset(expected_words, 0, sizeof(expected_words));
    uint8_t* exp_bytes = reinterpret_cast<uint8_t*>(expected_words);
    std::memset(&res, 0, sizeof(res));
    res.valid_tiles = m16_tiles * k16_tiles;
    res.mask_bytes_total = mask_bytes;

    for (uint32_t m16 = 0u; m16 < m16_tiles; ++m16) {
        const uint32_t row0 = m16 * 16u;
        const uint32_t rows = std::min(16u, M - row0);
        const size_t elems = size_t(rows) * Nmid;
        if (!check_hip(hipMemcpy(h.chunk_b.data(),
                                 d.h_bf16.p + size_t(row0) * Nmid,
                                 elems * sizeof(uint16_t),
                                 hipMemcpyDeviceToHost),
                       "read H chunk"))
            return false;
        const uint16_t* hp =
            reinterpret_cast<const uint16_t*>(h.chunk_b.data());
        if (ref_h != nullptr) {
            const uint16_t* ref = ref_h + size_t(row0) * Nmid;
            for (size_t i = 0u; i < elems; ++i)
                if (hp[i] != ref[i]) res.h_diffs = sat_add_u32(res.h_diffs, 1u);
        }
        if (out_copy_h != nullptr)
            std::memcpy(out_copy_h + size_t(row0) * Nmid, hp, elems * 2u);
        uint32_t tile_bits[16];
        std::memset(tile_bits, 0, sizeof(tile_bits));
        for (size_t i = 0u; i < elems; ++i) {
            const uint16_t v = hp[i];
            if (v == 0u) ++res.h_zero;
            else if (v == 0x4380u) ++res.h_eq256;
            const uint32_t c = static_cast<uint32_t>(i % Nmid);
            const uint32_t t = c >> 4u;
            if (v != 0u) tile_bits[t >> 5u] |= (1u << (t & 31u));
        }
        res.h_total += elems;
        const uint32_t g = m16 >> 2u;
        const uint32_t mblk = m16 & 3u;
        for (uint32_t t = 0u; t < k16_tiles; ++t) {
            const bool nz = ((tile_bits[t >> 5u] >> (t & 31u)) & 1u) != 0u;
            if (!nz) {
                ++res.zero_tiles;
            } else {
                const uint32_t byte_idx = g * G + (t >> 1u);
                const uint32_t bit = (t & 1u) * 4u + mblk;
                exp_bytes[byte_idx] = static_cast<uint8_t>(
                    exp_bytes[byte_idx] | (1u << bit));
            }
        }
    }
    for (uint32_t i = 0u; i < mask_bytes; ++i)
        if (exp_bytes[i] == 0u) ++res.zero_mask_bytes;

    if (check_mask) {
        uint8_t* dev_mask = h.chunk_a.data();
        if (!check_hip(hipMemcpy(dev_mask, d.tile_nz.p, mask_bytes,
                                 hipMemcpyDeviceToHost),
                       "read tile_nz"))
            return false;
        uint32_t md = 0u;
        for (uint32_t i = 0u; i < mask_bytes; ++i)
            if (dev_mask[i] != exp_bytes[i]) md = sat_add_u32(md, 1u);
        res.mask_diffs = md;
    }
    return true;
}

struct YDiffs {
    uint32_t a_vs_ref;
    uint32_t b_vs_ref;
    uint32_t a_vs_b;
};

bool compare_y_to_ref(const ShapeCase& sc, DevBuffers& d, HostBuffers& h,
                      const float* y_ref, YDiffs& out) {
    const uint32_t M = sc.M;
    const uint32_t Nout = sc.Nout;
    const size_t row_bytes = size_t(Nout) * sizeof(float);
    uint32_t chunk_rows =
        static_cast<uint32_t>(kCompareChunkBytes / row_bytes);
    if (chunk_rows == 0u) chunk_rows = 1u;
    uint32_t da = 0u, db = 0u, dab = 0u;
    float* yb = arm_b_y(d);
    for (uint32_t r0 = 0u; r0 < M; r0 += chunk_rows) {
        const uint32_t rows = std::min(chunk_rows, M - r0);
        const size_t elems = size_t(rows) * Nout;
        if (!check_hip(hipMemcpy(h.chunk_a.data(),
                                 d.y_a.p + size_t(r0) * Nout,
                                 elems * sizeof(float),
                                 hipMemcpyDeviceToHost),
                       "read y_a chunk") ||
            !check_hip(hipMemcpy(h.chunk_b.data(), yb + size_t(r0) * Nout,
                                 elems * sizeof(float),
                                 hipMemcpyDeviceToHost),
                       "read y_b chunk"))
            return false;
        const float* pa = reinterpret_cast<const float*>(h.chunk_a.data());
        const float* pb = reinterpret_cast<const float*>(h.chunk_b.data());
        const float* pr = y_ref + size_t(r0) * Nout;
        for (size_t i = 0u; i < elems; ++i) {
            const uint32_t ba = f32_to_bits(pa[i]);
            const uint32_t bb = f32_to_bits(pb[i]);
            const uint32_t br = f32_to_bits(pr[i]);
            if (ba != br) da = sat_add_u32(da, 1u);
            if (bb != br) db = sat_add_u32(db, 1u);
            if (ba != bb) dab = sat_add_u32(dab, 1u);
        }
    }
    out.a_vs_ref = da;
    out.b_vs_ref = db;
    out.a_vs_b = dab;
    return true;
}

bool compare_y_ab(const ShapeCase& sc, DevBuffers& d, HostBuffers& h,
                  uint32_t& diffs) {
    const uint32_t M = sc.M;
    const uint32_t Nout = sc.Nout;
    const size_t row_bytes = size_t(Nout) * sizeof(float);
    uint32_t chunk_rows =
        static_cast<uint32_t>(kCompareChunkBytes / row_bytes);
    if (chunk_rows == 0u) chunk_rows = 1u;
    uint32_t dab = 0u;
    float* yb = arm_b_y(d);
    for (uint32_t r0 = 0u; r0 < M; r0 += chunk_rows) {
        const uint32_t rows = std::min(chunk_rows, M - r0);
        const size_t elems = size_t(rows) * Nout;
        if (!check_hip(hipMemcpy(h.chunk_a.data(),
                                 d.y_a.p + size_t(r0) * Nout,
                                 elems * sizeof(float),
                                 hipMemcpyDeviceToHost),
                       "read y_a chunk") ||
            !check_hip(hipMemcpy(h.chunk_b.data(), yb + size_t(r0) * Nout,
                                 elems * sizeof(float),
                                 hipMemcpyDeviceToHost),
                       "read y_b chunk"))
            return false;
        const uint32_t* pa =
            reinterpret_cast<const uint32_t*>(h.chunk_a.data());
        const uint32_t* pb =
            reinterpret_cast<const uint32_t*>(h.chunk_b.data());
        for (size_t i = 0u; i < elems; ++i)
            if (pa[i] != pb[i]) dab = sat_add_u32(dab, 1u);
    }
    diffs = dab;
    return true;
}

bool read_dev_mask(DevBuffers& d, HostBuffers& h, uint32_t mask_bytes,
                   uint8_t* out_bytes) {
    if (!check_hip(hipMemcpy(h.chunk_a.data(), d.tile_nz.p, mask_bytes,
                             hipMemcpyDeviceToHost),
                   "read tile_nz"))
        return false;
    std::memcpy(out_bytes, h.chunk_a.data(), mask_bytes);
    return true;
}

// ---------------------------------------------------------------------------
// Fixture phases.
// ---------------------------------------------------------------------------
bool poison_common(DevBuffers& d, uint32_t M, uint32_t Nmid, uint32_t Nout,
                   bool poison_y_b, bool poison_w, uint8_t h_pat) {
    const size_t out_bytes = size_t(M) * Nout * sizeof(float);
    const size_t hbytes = size_t(M) * Nmid * sizeof(uint16_t);
    if (poison_w &&
        !poison_parity_outputs(d.w_bf16.p, d.w_bf16.bytes, 0xFFu,
                               "poison w_bf16"))
        return false;
    if (poison_y_b &&
        !poison_parity_outputs(arm_b_y(d), out_bytes, 0x33u,
                               "poison y_b alias"))
        return false;
    if (!poison_parity_outputs(d.h_bf16.p, hbytes, h_pat, "poison h_bf16"))
        return false;
    if (!poison_parity_outputs(d.tile_nz.p, tile_nz_word_bytes(M, Nmid),
                               0xFFu, "poison tile_nz"))
        return false;
    return true;
}

bool phase_exact(const ShapeCase& sc, HostBuffers& h, DevBuffers& d,
                 bool& all_parity_ok) {
    const uint32_t M = sc.M;
    const uint32_t Kin = sc.Kin;
    const uint32_t Nmid = sc.Nmid;
    const uint32_t Nout = sc.Nout;
    const uint64_t h_count = uint64_t(M) * Nmid;
    fill_exact_x(h.x.data(), M, Kin, 0x1111000000000000ull);
    if (!upload_x(sc, h, d)) return false;
    fill_exact_w1(h.nibbles.data(), h.scales.data(), Nmid, Kin,
                  0x1111000000001000ull);
    if (!upload_w(d.w1_nib, d.w1_sc, h, Nmid, Kin)) return false;
    ExactW1Stats w1st{};
    if (!cpu_ref_w1_exact(sc, h, w1st)) return false;
    fill_exact_w2(h.nibbles.data(), h.scales.data(), Nout, Nmid,
                  0x1111000000002000ull);
    const bool w2_finite = scales_all_finite_for_skip(
        h.scales.data(), size_t(Nout) * (Nmid / 32u));
    if (!upload_w(d.w2_nib, d.w2_sc, h, Nout, Nmid)) return false;
    if (!cpu_ref_y_exact(sc, h)) return false;

    if (!poison_common(d, M, Nmid, Nout, true, true, 0xAAu)) return false;
    if (!poison_parity_outputs(d.y_a.p, size_t(M) * Nmid * sizeof(float), 0x55u,
                               "poison y_a"))
        return false;
    if (!run_arm_a_full(sc, d)) return false;
    uint32_t exact_h_a = 0u;
    if (!compare_dev_h_to_ref(sc, d, h, h.href.data(), exact_h_a)) return false;

    if (!poison_common(d, M, Nmid, Nout, true, true, 0x66u)) return false;
    if (!run_arm_b_full(sc, d, w2_finite)) return false;
    HScanResult scan{};
    if (!scan_h_and_mask(sc, d, h, h.href.data(), nullptr, true, scan))
        return false;
    YDiffs yd{};
    if (!compare_y_to_ref(sc, d, h, h.yref.data(), yd)) return false;

    const bool fixture_ok =
        w1st.zero == 0u && w1st.sat == 0u && w1st.active == h_count;
    const bool parity_ok = fixture_ok && exact_h_a == 0u &&
                           scan.h_diffs == 0u && scan.mask_diffs == 0u &&
                           yd.a_vs_ref == 0u && yd.b_vs_ref == 0u &&
                           yd.a_vs_b == 0u;
    if (!parity_ok) all_parity_ok = false;
    std::printf(
        "EXACT shape=%s M=%u Kin=%u Nmid=%u Nout=%u "
        "h_a_diffs=%u h_b_diffs=%u mask_diffs=%u "
        "y_a_ref_diffs=%u y_b_ref_diffs=%u y_ab_diffs=%u "
        "h_pre_zero=%llu h_pre_active=%llu h_pre_sat=%llu w2_finite=%d "
        "verdict=%s\n",
        sc.name, M, Kin, Nmid, Nout, exact_h_a, scan.h_diffs, scan.mask_diffs,
        yd.a_vs_ref, yd.b_vs_ref, yd.a_vs_b,
        static_cast<unsigned long long>(w1st.zero),
        static_cast<unsigned long long>(w1st.active),
        static_cast<unsigned long long>(w1st.sat), w2_finite ? 1 : 0,
        parity_ok ? "PASS" : "FAIL");
    return true;
}

bool phase_special_h(const ShapeCase& sc, HostBuffers& h, DevBuffers& d,
                     bool& all_parity_ok) {
    const uint32_t M = sc.M;
    const uint32_t Kin = sc.Kin;
    const uint32_t Nmid = sc.Nmid;
    fill_special_x(h.x.data(), M, Kin, 0x2222000000000000ull);
    if (!upload_x(sc, h, d)) return false;
    fill_special_w1_h(h.nibbles.data(), h.scales.data(), Nmid, Kin,
                      0x2222000000001000ull);
    if (!upload_w(d.w1_nib, d.w1_sc, h, Nmid, Kin)) return false;

    if (!poison_common(d, M, Nmid, sc.Nout, false, true, 0xAAu)) return false;
    if (!poison_parity_outputs(d.y_a.p, size_t(M) * Nmid * sizeof(float), 0x55u,
                               "poison y_a"))
        return false;
    if (!run_arm_a_w1(sc, d)) return false;
    HScanResult scan_a{};
    if (!scan_h_and_mask(sc, d, h, nullptr, h.href.data(), false, scan_a))
        return false;

    if (!poison_common(d, M, Nmid, sc.Nout, false, true, 0x66u)) return false;
    if (!run_arm_b_w1(sc, d)) return false;
    HScanResult scan_b{};
    if (!scan_h_and_mask(sc, d, h, h.href.data(), nullptr, true, scan_b))
        return false;

    uint32_t sub_bad = 0u;
    uint32_t sub_ftz_rows = 0u;
    uint32_t norm_bad = 0u;
    uint32_t nan_bad = 0u;
    uint32_t neg_sc0_bad = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint16_t* hp = h.href.data() + size_t(m) * Nmid;
        const uint16_t h0 = hp[0];  // sc=0 nib 0x11 -> slow 0x0020 subnormal
        const uint16_t h1 = hp[1];  // sc=1 nib 0x11 -> slow 0x0040 subnormal
        if (h0 == 0u && h1 == 0u) {
            ++sub_ftz_rows;
        } else if (!(h0 != 0u && h1 != 0u && h0 != h1 &&
                     is_normal_bf16_bits(h0) && is_normal_bf16_bits(h1))) {
            ++sub_bad;
        }
        const uint16_t hn0 = hp[5];  // sc=0 nib 0x77 -> 0x0140 normal
        const uint16_t hn1 = hp[6];  // sc=1 nib 0x77 -> 0x01C0 normal
        if (hn0 == 0u || hn1 == 0u || hn0 == hn1 ||
            !is_normal_bf16_bits(hn0) || !is_normal_bf16_bits(hn1))
            ++norm_bad;
        if (hp[4] != 0x7FC0u) ++nan_bad;
        // sc=0 nib 0x99: slow negative -> relu^2 +0.0; fast wraps +Inf.
        if (hp[7] != 0x0000u) ++neg_sc0_bad;
    }
    if (!sub_ftz_rows_ok(M, sub_ftz_rows)) ++sub_bad;  // reject mixed rows
    const uint32_t hw_ftz = (sub_bad == 0u && sub_ftz_rows == M) ? 1u : 0u;
    const bool parity_ok = scan_b.h_diffs == 0u && scan_b.mask_diffs == 0u &&
                           sub_bad == 0u && norm_bad == 0u && nan_bad == 0u &&
                           neg_sc0_bad == 0u;
    if (!parity_ok) all_parity_ok = false;
    const uint16_t* row0 = h.href.data();
    std::printf(
        "SPECIAL_H shape=%s M=%u Kin=%u Nmid=%u "
        "h_ab_diffs=%u mask_diffs=%u sub_bad=%u norm_bad=%u nan_bad=%u "
        "neg_sc0_bad=%u hw_wmma_bf16_ftz=%u "
        "row0_h_sc0=0x%04x row0_h_sc1=0x%04x "
        "row0_h_norm_sc0=0x%04x row0_h_norm_sc1=0x%04x "
        "row0_h_neg_sc0=0x%04x row0_h_nan=0x%04x "
        "verdict=%s\n",
        sc.name, M, Kin, Nmid, scan_b.h_diffs, scan_b.mask_diffs, sub_bad,
        norm_bad, nan_bad, neg_sc0_bad, hw_ftz, row0[0], row0[1], row0[5],
        row0[6], row0[7], row0[4], parity_ok ? "PASS" : "FAIL");
    return true;
}

bool phase_special_y(const ShapeCase& sc, HostBuffers& h, DevBuffers& d,
                     bool& all_parity_ok) {
    const uint32_t M = sc.M;
    const uint32_t Kin = sc.Kin;
    const uint32_t Nmid = sc.Nmid;
    const uint32_t Nout = sc.Nout;
    fill_special_x(h.x.data(), M, Kin, 0x3333000000000000ull);
    if (!upload_x(sc, h, d)) return false;
    fill_special_w1_clean(h.nibbles.data(), h.scales.data(), Nmid, Kin,
                          0x3333000000001000ull);
    if (!upload_w(d.w1_nib, d.w1_sc, h, Nmid, Kin)) return false;
    fill_special_w2_guard(h.nibbles.data(), h.scales.data(), Nout, Nmid,
                          0x3333000000002000ull);
    const bool w2_finite = scales_all_finite_for_skip(
        h.scales.data(), size_t(Nout) * (Nmid / 32u));
    if (!upload_w(d.w2_nib, d.w2_sc, h, Nout, Nmid)) return false;

    if (!poison_common(d, M, Nmid, Nout, true, true, 0xAAu)) return false;
    if (!poison_parity_outputs(d.y_a.p, size_t(M) * Nmid * sizeof(float), 0x55u,
                               "poison y_a"))
        return false;
    if (!run_arm_a_full(sc, d)) return false;

    if (!poison_common(d, M, Nmid, Nout, true, true, 0x66u)) return false;
    if (!run_arm_b_full(sc, d, w2_finite)) return false;
    uint32_t y_ab = 0u;
    if (!compare_y_ab(sc, d, h, y_ab)) return false;
    HScanResult scan{};
    if (!scan_h_and_mask(sc, d, h, nullptr, nullptr, true, scan)) return false;

    const uint32_t mask_bytes = tile_nz_word_bytes(M, Nmid);
    uint8_t mask_dev[kTileNzAllocBytes];
    if (!read_dev_mask(d, h, mask_bytes, mask_dev)) return false;
    const uint32_t G = Nmid / 32u;
    const uint32_t groups = ceil_div_u32(M, kCtaRows);
    bool guard_block_zero = true;
    for (uint32_t g = 0u; g < groups; ++g)
        if (mask_dev[g * G + (G - 1u)] != 0u) guard_block_zero = false;

    // Stream Arm B Y rows: cols 16..63 must be NaN (w2_finite=0 full path);
    // cols 0,1 (nib 0x77 normal sc=0/1) finite nonzero normal with y1=2*y0;
    // cols 7,8 (nib 0x11 subnormal sc=0/1) either both +0 (HW FTZ) or 2x.
    const size_t row_bytes = size_t(Nout) * sizeof(float);
    uint32_t chunk_rows =
        static_cast<uint32_t>(kCompareChunkBytes / row_bytes);
    if (chunk_rows == 0u) chunk_rows = 1u;
    uint32_t guard_nan_bad = 0u;
    uint32_t finite_bad = 0u;
    uint32_t ratio_bad = 0u;
    uint32_t sub_bad = 0u;
    uint32_t sub_ftz_rows = 0u;
    float row0_vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float* yb = arm_b_y(d);
    for (uint32_t r0 = 0u; r0 < M; r0 += chunk_rows) {
        const uint32_t rows = std::min(chunk_rows, M - r0);
        const size_t elems = size_t(rows) * Nout;
        if (!check_hip(hipMemcpy(h.chunk_b.data(), yb + size_t(r0) * Nout,
                                 elems * sizeof(float),
                                 hipMemcpyDeviceToHost),
                       "read SPECIAL_Y chunk"))
            return false;
        const float* py =
            reinterpret_cast<const float*>(h.chunk_b.data());
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* rp = py + size_t(r) * Nout;
            if (r0 == 0u && r == 0u) {
                row0_vals[0] = rp[0];
                row0_vals[1] = rp[1];
                row0_vals[2] = rp[7];
                row0_vals[3] = rp[8];
            }
            for (uint32_t n = 16u; n < 64u; ++n)
                if (!is_nan_f32(rp[n])) ++guard_nan_bad;
            if (!is_finite_f32(rp[0])) ++finite_bad;
            if (!is_finite_f32(rp[1])) ++finite_bad;
            for (uint32_t n = 5u; n < 16u; ++n)
                if (!is_finite_f32(rp[n])) ++finite_bad;
            bool zero_pair = false;
            if (!sc01_y_pair_ok(f32_to_bits(rp[0]), f32_to_bits(rp[1]),
                                zero_pair) ||
                zero_pair)
                ++ratio_bad;
            if (!sc01_y_pair_ok(f32_to_bits(rp[7]), f32_to_bits(rp[8]),
                                zero_pair))
                ++sub_bad;
            else if (zero_pair)
                ++sub_ftz_rows;
        }
    }
    if (!sub_ftz_rows_ok(M, sub_ftz_rows)) ++sub_bad;  // reject mixed rows
    const uint32_t hw_ftz = (sub_bad == 0u && sub_ftz_rows == M) ? 1u : 0u;
    const bool parity_ok = y_ab == 0u && scan.mask_diffs == 0u &&
                           guard_block_zero && guard_nan_bad == 0u &&
                           finite_bad == 0u && ratio_bad == 0u &&
                           sub_bad == 0u;
    if (!parity_ok) all_parity_ok = false;
    std::printf(
        "SPECIAL_Y shape=%s M=%u Kin=%u Nmid=%u Nout=%u "
        "y_ab_diffs=%u mask_diffs=%u guard_block_zero=%d "
        "guard_nan_bad=%u finite_bad=%u subnormal_ratio_bad=%u sub_bad=%u "
        "hw_wmma_bf16_ftz=%u "
        "row0_y_sc0=0x%08x row0_y_sc1=0x%08x "
        "row0_y_sub_sc0=0x%08x row0_y_sub_sc1=0x%08x w2_finite=%d "
        "verdict=%s\n",
        sc.name, M, Kin, Nmid, Nout, y_ab, scan.mask_diffs,
        guard_block_zero ? 1 : 0, guard_nan_bad, finite_bad, ratio_bad, sub_bad,
        hw_ftz, f32_to_bits(row0_vals[0]), f32_to_bits(row0_vals[1]),
        f32_to_bits(row0_vals[2]), f32_to_bits(row0_vals[3]),
        w2_finite ? 1 : 0, parity_ok ? "PASS" : "FAIL");
    return true;
}

// ---------------------------------------------------------------------------
// Timing.
// ---------------------------------------------------------------------------
bool time_arm(const ShapeCase& sc, DevBuffers& d, bool arm_b,
              bool flush_enabled, bool w2_finite, EventGuard& start,
              EventGuard& stop, double& out_ms) {
    if (!launch_flush(d.flush.p, d.flush.count, d.sink.p, flush_enabled))
        return false;
    if (!check_hip(hipEventRecord(start.ev, nullptr), "event start"))
        return false;
    if (!(arm_b ? run_arm_b_full(sc, d, w2_finite) : run_arm_a_full(sc, d)))
        return false;
    if (!check_hip(hipEventRecord(stop.ev, nullptr), "event stop"))
        return false;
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

bool run_timing_phase(const ShapeCase& sc, const Args& args, HostBuffers& h,
                      DevBuffers& d, EventGuard& ev_start, EventGuard& ev_stop,
                      bool& all_parity_ok, bool& all_speed_ok) {
    const uint32_t M = sc.M;
    const uint32_t Kin = sc.Kin;
    const uint32_t Nmid = sc.Nmid;
    const uint32_t Nout = sc.Nout;
    const uint32_t mask_bytes = tile_nz_word_bytes(M, Nmid);
    fill_timing_x(h.x.data(), M, Kin, 0x4444000000000000ull);
    if (!upload_x(sc, h, d)) return false;
    fill_timing_w2(h.nibbles.data(), h.scales.data(), Nout, Nmid,
                   0x4444000000002000ull);
    const bool w2_finite = scales_all_finite_for_skip(
        h.scales.data(), size_t(Nout) * (Nmid / 32u));
    if (!upload_w(d.w2_nib, d.w2_sc, h, Nout, Nmid)) return false;

    const bool flush_enabled = args.flush_mb > 0u;
    const double flops = 2.0 * double(M) * double(Nmid) * double(Kin) +
                         2.0 * double(M) * double(Nout) * double(Nmid);
    const double a_bytes =
        2.0 * double(M) * Kin + 4.53125 * double(Nmid) * Kin +
        12.0 * double(M) * Nmid + 4.53125 * double(Nout) * Nmid +
        4.0 * double(M) * Nout;
    const double b_bytes_full =
        2.0 * double(M) * Kin + 0.53125 * double(Nmid) * Kin +
        4.0 * double(M) * Nmid + 0.53125 * double(Nout) * Nmid +
        4.0 * double(M) * Nout + double(mask_bytes);
    const double compute_us = flops / (kPeakBf16Tflops * 1e12) * 1e6;
    const double mem_us_a = a_bytes / (kMeasuredDramGbps * 1e9) * 1e6;
    const double mem_us_b = b_bytes_full / (kMeasuredDramGbps * 1e9) * 1e6;

    for (size_t mi = 0u; mi < kNumModes; ++mi) {
        const SparsityMode mode = kModes[mi];
        fill_timing_w1(h.nibbles.data(), h.scales.data(), Nmid, Kin, mode,
                       0x4444000000001000ull + mi);
        if (!upload_w(d.w1_nib, d.w1_sc, h, Nmid, Kin)) return false;

        if (!poison_common(d, M, Nmid, Nout, true, true, 0xAAu)) return false;
        if (!poison_parity_outputs(d.y_a.p, size_t(M) * Nmid * sizeof(float),
                                   0x55u, "poison y_a"))
            return false;
        if (!run_arm_a_full(sc, d)) return false;

        if (!poison_common(d, M, Nmid, Nout, true, true, 0x66u)) return false;
        if (!run_arm_b_full(sc, d, w2_finite)) return false;
        uint32_t timed_ab = 0u;
        if (!compare_y_ab(sc, d, h, timed_ab)) return false;
        HScanResult scan{};
        if (!scan_h_and_mask(sc, d, h, nullptr, nullptr, true, scan))
            return false;

        const bool parity_ok = timed_ab == 0u && scan.mask_diffs == 0u;
        if (!parity_ok) all_parity_ok = false;

        for (unsigned i = 0u; i < args.warmup; ++i) {
            if (!launch_flush(d.flush.p, d.flush.count, d.sink.p,
                              flush_enabled))
                return false;
            if (!(i & 1u)) {
                if (!run_arm_a_full(sc, d) ||
                    !run_arm_b_full(sc, d, w2_finite))
                    return false;
            } else {
                if (!run_arm_b_full(sc, d, w2_finite) ||
                    !run_arm_a_full(sc, d))
                    return false;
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
                if (!time_arm(sc, d, false, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms))
                    return false;
                ta.push_back(ms);
                if (!time_arm(sc, d, true, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms))
                    return false;
                tb.push_back(ms);
            } else {
                if (!time_arm(sc, d, true, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms))
                    return false;
                tb.push_back(ms);
                if (!time_arm(sc, d, false, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms))
                    return false;
                ta.push_back(ms);
            }
        }
        const Stats sa = compute_stats(ta);
        const Stats sb = compute_stats(tb);
        const double a_s = sa.median * 1e-3;
        const double b_s = sb.median * 1e-3;
        const double a_tflops = a_s > 0.0 ? flops / a_s / 1e12 : 0.0;
        const double b_tflops = b_s > 0.0 ? flops / b_s / 1e12 : 0.0;
        const double a_gbps = a_s > 0.0 ? a_bytes / a_s / 1e9 : 0.0;
        const double b_gbps = b_s > 0.0 ? b_bytes_full / b_s / 1e9 : 0.0;
        const double a_peak_pct = 100.0 * a_tflops / kPeakBf16Tflops;
        const double b_peak_pct = 100.0 * b_tflops / kPeakBf16Tflops;
        const double b_gemm_ref_pct = 100.0 * b_tflops / kRefGemmTflops;
        const double a_dram_pct = 100.0 * a_gbps / kMeasuredDramGbps;
        const double b_dram_pct = 100.0 * b_gbps / kMeasuredDramGbps;
        const double roofline_us = std::max(compute_us, mem_us_b);
        const double roofline_pct =
            sb.median > 0.0 ? 100.0 * (roofline_us * 1e-3) / sb.median : 0.0;
        const double speedup = sb.median > 0.0 ? sa.median / sb.median : 0.0;
        const bool speed_ok = sa.median > 0.0 && sb.median > 0.0 &&
                              sb.median < sa.median;
        if (!speed_ok) all_speed_ok = false;
        const bool verdict = parity_ok && speed_ok;
        const double h_zero_pct =
            scan.h_total > 0u
                ? 100.0 * double(scan.h_zero) / double(scan.h_total)
                : 0.0;
        const double h_eq256_pct =
            scan.h_total > 0u
                ? 100.0 * double(scan.h_eq256) / double(scan.h_total)
                : 0.0;
        const double zero_tile_pct =
            scan.valid_tiles > 0u
                ? 100.0 * double(scan.zero_tiles) / double(scan.valid_tiles)
                : 0.0;
        const double skip_k32_pct =
            scan.mask_bytes_total > 0u
                ? 100.0 * double(scan.zero_mask_bytes) /
                      double(scan.mask_bytes_total)
                : 0.0;
        std::printf(
            "RESULT shape=%s M=%u Kin=%u Nmid=%u Nout=%u mode=%s "
            "reps=%u warmup=%u flush_mb=%u parity=%s "
            "y_ab_diffs=%u mask_diffs=%u "
            "h_zero_pct=%.2f h_eq256_pct=%.2f zero_tile_pct=%.2f "
            "skip_k32_pct=%.2f "
            "a_median_ms=%.4f a_mean_ms=%.4f a_min_ms=%.4f a_max_ms=%.4f "
            "b_median_ms=%.4f b_mean_ms=%.4f b_min_ms=%.4f b_max_ms=%.4f "
            "a_tflops=%.2f a_peak_pct=%.1f a_gbps=%.1f a_dram_pct=%.1f "
            "b_tflops=%.2f b_peak_pct=%.1f b_gemm_ref_pct=%.1f b_gbps=%.1f "
            "b_dram_pct=%.1f compute_us=%.1f mem_us_b=%.1f mem_us_a=%.1f "
            "roofline_us=%.1f roofline_pct=%.1f speedup=%.2f verdict=%s\n",
            sc.name, M, Kin, Nmid, Nout, sparsity_mode_name(mode), args.reps,
            args.warmup, args.flush_mb, parity_ok ? "PASS" : "FAIL", timed_ab,
            scan.mask_diffs, h_zero_pct, h_eq256_pct, zero_tile_pct,
            skip_k32_pct, sa.median, sa.mean, sa.min, sa.max, sb.median,
            sb.mean, sb.min, sb.max, a_tflops, a_peak_pct, a_gbps, a_dram_pct,
            b_tflops, b_peak_pct, b_gemm_ref_pct, b_gbps, b_dram_pct,
            compute_us, mem_us_b, mem_us_a, roofline_us, roofline_pct, speedup,
            verdict ? "PASS" : "FAIL");
    }
    return true;
}

bool run_shape(const ShapeCase& sc, const Args& args, HostBuffers& h,
               DevBuffers& d, EventGuard& ev_start, EventGuard& ev_stop,
               bool& all_parity_ok, bool& all_speed_ok) {
    if (!phase_exact(sc, h, d, all_parity_ok)) return false;
    if (!phase_special_h(sc, h, d, all_parity_ok)) return false;
    if (!phase_special_y(sc, h, d, all_parity_ok)) return false;
    if (!run_timing_phase(sc, args, h, d, ev_start, ev_stop, all_parity_ok,
                          all_speed_ok))
        return false;
    return check_hip(hipGetLastError(), "post-shape error check");
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    if (args.help) {
        print_usage(argv[0]);
        return 0;
    }
    std::printf("CONFIG reps=%u warmup=%u flush_mb=%u shapes=%zu modes=%zu\n",
                args.reps, args.warmup, args.flush_mb, kNumShapes, kNumModes);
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
    if (db.flush.p != nullptr &&
        !check_hip(hipMemset(db.flush.p, 0, db.flush.bytes), "zero flush"))
        return 1;
    if (!check_hip(hipMemset(db.sink.p, 0, db.sink.bytes), "zero sink"))
        return 1;
    EventGuard ev_start;
    EventGuard ev_stop;
    if (!ev_start.create("event start create") ||
        !ev_stop.create("event stop create"))
        return 1;

    bool all_parity_ok = true;
    bool all_speed_ok = true;
    bool runs_ok = true;
    for (size_t i = 0u; i < kNumShapes; ++i) {
        if (!run_shape(kShapes[i], args, hb, db, ev_start, ev_stop,
                       all_parity_ok, all_speed_ok)) {
            runs_ok = false;
            break;
        }
    }
    if (!check_hip(hipDeviceSynchronize(), "final sync") ||
        !check_hip(hipGetLastError(), "final error check"))
        runs_ok = false;
    std::printf("SIZE_BUDGET gpu_bound_mib=%.3f host_bound_mib=%.3f "
                "total_bound_mib=%.3f tracked_peak_mib=%.3f cap_mib=%.3f\n",
                double(kGpuBoundBytes) / double(kMiB),
                double(kHostBoundBytes) / double(kMiB),
                double(kTotalBoundBytes) / double(kMiB),
                double(mem.peak) / double(kMiB),
                double(kMemoryCapBytes) / double(kMiB));
    const bool pass = runs_ok && all_parity_ok && all_speed_ok;
    std::printf("BENCH_SUMMARY shapes=%zu modes=%zu cases=%zu "
                "parity=%s speed=%s verdict=%s\n",
                kNumShapes, kNumModes, kNumShapes * kNumModes,
                all_parity_ok ? "PASS" : "FAIL",
                all_speed_ok ? "PASS" : "FAIL", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
