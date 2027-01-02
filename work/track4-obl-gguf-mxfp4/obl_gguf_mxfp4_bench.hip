// Track 4 (LH-DEC32): standalone cold-prefill FFN benchmark and bit-exact
// parity gate for untouched 17-byte GGUF split-half (j, j+16) MXFP4 blocks
// on gfx1151 (Mistral 5 Flash routed expert: Kin=1536, Nmid=7168, Nout=1536,
// M=64, 128, 160, 256).
//
// Build on dev/build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
//     -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     --offload-arch=gfx1151 -I. -o obl_gguf_mxfp4_bench \
//     obl_gguf_mxfp4_bench.hip -lamdhip64

#include <hip/hip_runtime.h>

#include "obl_gguf_mxfp4_gfx1151.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

using namespace oblgguf;

namespace {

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
};
constexpr size_t kNumShapes = sizeof(kShapes) / sizeof(kShapes[0]);

constexpr SparsityMode kModes[] = {
    SparsityMode::Dense,    SparsityMode::Unif85,   SparsityMode::Unif90,
    SparsityMode::Unif95,   SparsityMode::Struct50, SparsityMode::Struct75,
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

struct MemTracker {
    size_t cur = 0u;
    size_t peak = 0u;
    size_t limit = 0u;
    explicit MemTracker(size_t lim) : limit(lim) {}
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

bool check_hip(hipError_t e, const char* what, bool& sticky_err) {
    if (e == hipSuccess) return true;
    sticky_err = true;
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
        if (!tr.add(nbytes)) return false;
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
        if (!tr.add(nbytes)) return false;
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
    bool create(const char* what, bool& sticky_err) {
        return check_hip(hipEventCreate(&ev), what, sticky_err);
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

bool launch_flush(uint32_t* buf, size_t words, uint32_t* sink, bool enabled,
                  bool& sticky_err) {
    if (!enabled || words == 0u) return true;
    hipLaunchKernelGGL(bench_flush_kernel, dim3(1024), dim3(256), 0, nullptr,
                       buf, words, sink);
    return check_hip(hipGetLastError(), "flush launch", sticky_err);
}

bool poison_buf(void* dev_ptr, size_t bytes, uint8_t pattern, const char* what,
                bool& sticky_err) {
    if (dev_ptr == nullptr || bytes == 0u) return false;
    return check_hip(hipMemset(dev_ptr, static_cast<int>(pattern), bytes), what,
                     sticky_err) &&
           check_hip(hipDeviceSynchronize(), "poison sync", sticky_err);
}

struct HostBuffers {
    HostBuf<uint16_t> x;
    HostBuf<GgufMxfp4Block> blocks;
    HostBuf<uint16_t> href;
    HostBuf<float> yref;
    HostBuf<uint8_t> chunk_a;
    HostBuf<uint8_t> chunk_b;
    HostBuf<float> wrow;
};

struct DevBuffers {
    DevBuf<uint16_t> x;
    DevBuf<GgufMxfp4Block> w1;
    DevBuf<GgufMxfp4Block> w2;
    DevBuf<uint16_t> w_bf16;  // Arm A weights; prefix also Arm B Y alias
    DevBuf<uint16_t> h_bf16;
    DevBuf<float> y_a;
    DevBuf<uint32_t> tile_nz;
    DevBuf<uint32_t> flush;
    DevBuf<uint32_t> sink;
};

float* arm_b_y(DevBuffers& d) {
    return reinterpret_cast<float*>(d.w_bf16.p);
}

bool alloc_buffers(MemTracker& mem, unsigned flush_mb, HostBuffers& h,
                   DevBuffers& d) {
    const size_t flush_words =
        size_t(flush_mb) * (1024u * 1024u) / sizeof(uint32_t);
    if (!h.x.alloc(mem, size_t(kMaxM) * kMaxKIn) ||
        !h.blocks.alloc(mem, kMaxWBlocks) ||
        !h.href.alloc(mem, size_t(kMaxM) * kMaxNMid) ||
        !h.yref.alloc(mem, size_t(kMaxM) * kMaxNOut) ||
        !h.chunk_a.alloc(mem, kCompareChunkBytes) ||
        !h.chunk_b.alloc(mem, kCompareChunkBytes) ||
        !h.wrow.alloc(mem, kMaxNMid))
        return false;
    if (!d.x.alloc(mem, size_t(kMaxM) * kMaxKIn, "x") ||
        !d.w1.alloc(mem, kMaxW1Blocks, "w1_gguf") ||
        !d.w2.alloc(mem, kMaxW2Blocks, "w2_gguf") ||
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

bool upload_x(const ShapeCase& sc, const HostBuffers& h, DevBuffers& d,
              bool& sticky_err) {
    return check_hip(hipMemcpy(d.x.p, h.x.data(),
                               size_t(sc.M) * sc.Kin * sizeof(uint16_t),
                               hipMemcpyHostToDevice),
                     "upload x", sticky_err);
}

bool upload_blocks(DevBuf<GgufMxfp4Block>& dst, const HostBuffers& h,
                   uint32_t N, uint32_t K, bool& sticky_err) {
    const size_t nbytes = size_t(N) * (K / kMxfp4Block) * kMxfp4BlockBytes;
    return check_hip(hipMemcpy(dst.p, h.blocks.data(), nbytes,
                               hipMemcpyHostToDevice),
                     "upload gguf blocks", sticky_err);
}

bool run_arm_a_full(const ShapeCase& sc, DevBuffers& d, bool& sticky_err) {
    const uint64_t h_count = uint64_t(sc.M) * sc.Nmid;
    return check_hip(launch_dequant_gguf_mxfp4_to_bf16(d.w1.p, d.w_bf16.p,
                                                       sc.Nmid, sc.Kin),
                     "Arm A dequant W1", sticky_err) &&
           check_hip(launch_bf16_wmma_gemm(d.x.p, d.w_bf16.p, d.y_a.p, sc.M,
                                           sc.Nmid, sc.Kin),
                     "Arm A bf16 wmma W1", sticky_err) &&
           check_hip(launch_relu2_bf16_act(d.y_a.p, d.h_bf16.p, h_count),
                     "Arm A relu2_bf16", sticky_err) &&
           check_hip(launch_dequant_gguf_mxfp4_to_bf16(d.w2.p, d.w_bf16.p,
                                                       sc.Nout, sc.Nmid),
                     "Arm A dequant W2", sticky_err) &&
           check_hip(launch_bf16_wmma_gemm(d.h_bf16.p, d.w_bf16.p, d.y_a.p,
                                           sc.M, sc.Nout, sc.Nmid),
                     "Arm A bf16 wmma W2", sticky_err);
}

bool run_arm_a_w1(const ShapeCase& sc, DevBuffers& d, bool& sticky_err) {
    const uint64_t h_count = uint64_t(sc.M) * sc.Nmid;
    return check_hip(launch_dequant_gguf_mxfp4_to_bf16(d.w1.p, d.w_bf16.p,
                                                       sc.Nmid, sc.Kin),
                     "Arm A W1 dequant", sticky_err) &&
           check_hip(launch_bf16_wmma_gemm(d.x.p, d.w_bf16.p, d.y_a.p, sc.M,
                                           sc.Nmid, sc.Kin),
                     "Arm A W1 gemm", sticky_err) &&
           check_hip(launch_relu2_bf16_act(d.y_a.p, d.h_bf16.p, h_count),
                     "Arm A W1 relu2_bf16", sticky_err);
}

bool run_arm_b_full(const ShapeCase& sc, DevBuffers& d, bool w2_finite,
                    bool& sticky_err) {
    const uint32_t mask_bytes = tile_nz_word_bytes(sc.M, sc.Nmid);
    return check_hip(launch_gguf_mxfp4_w1_relu2_bf16_tilemask(
                         d.x.p, d.w1.p, d.h_bf16.p, d.tile_nz.p, sc.M, sc.Nmid,
                         sc.Kin, mask_bytes),
                     "Arm B W1 fused+mask", sticky_err) &&
           check_hip(launch_gguf_mxfp4_w2_wmma_skip(
                         d.h_bf16.p, d.w2.p, d.tile_nz.p, arm_b_y(d), sc.M,
                         sc.Nout, sc.Nmid, mask_bytes, w2_finite),
                     "Arm B W2 skip", sticky_err);
}

bool run_arm_b_w1(const ShapeCase& sc, DevBuffers& d, bool& sticky_err) {
    const uint32_t mask_bytes = tile_nz_word_bytes(sc.M, sc.Nmid);
    return check_hip(launch_gguf_mxfp4_w1_relu2_bf16_tilemask(
                         d.x.p, d.w1.p, d.h_bf16.p, d.tile_nz.p, sc.M, sc.Nmid,
                         sc.Kin, mask_bytes),
                     "Arm B W1 fused+mask", sticky_err);
}

struct ExactW1Stats {
    uint64_t zero = 0u;
    uint64_t active = 0u;
    uint64_t sat = 0u;
};

void cpu_ref_w1_exact(const ShapeCase& sc, HostBuffers& h, ExactW1Stats& st) {
    const uint32_t G = sc.Kin / kMxfp4Block;
    st = ExactW1Stats{};
    for (uint32_t n = 0u; n < sc.Nmid; ++n) {
        for (uint32_t b = 0u; b < G; ++b) {
            const GgufMxfp4Block& blk = h.blocks.data()[size_t(n) * G + b];
            float* dst = h.wrow.data() + size_t(b) * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                dst[j] = bf16_bits_to_f32(
                    dequant_weight_bf16_slow(blk.qs[j] & 0xFu, blk.e));
                dst[j + 16u] = bf16_bits_to_f32(
                    dequant_weight_bf16_slow(blk.qs[j] >> 4u, blk.e));
            }
        }
        for (uint32_t m = 0u; m < sc.M; ++m) {
            const uint16_t* xr = h.x.data() + size_t(m) * sc.Kin;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < sc.Kin; ++k)
                acc = fp_fma(bf16_bits_to_f32(xr[k]), h.wrow.data()[k], acc);
            if (acc <= 0.0f) ++st.zero;
            else if (acc < 144.32001f) ++st.active;
            else ++st.sat;
            h.href.data()[size_t(m) * sc.Nmid + n] =
                static_cast<uint16_t>(relu2_to_bf16_bits(acc));
        }
    }
}

void cpu_ref_y_exact(const ShapeCase& sc, HostBuffers& h) {
    const uint32_t G = sc.Nmid / kMxfp4Block;
    for (uint32_t n = 0u; n < sc.Nout; ++n) {
        for (uint32_t b = 0u; b < G; ++b) {
            const GgufMxfp4Block& blk = h.blocks.data()[size_t(n) * G + b];
            float* dst = h.wrow.data() + size_t(b) * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                dst[j] = bf16_bits_to_f32(
                    dequant_weight_bf16_slow(blk.qs[j] & 0xFu, blk.e));
                dst[j + 16u] = bf16_bits_to_f32(
                    dequant_weight_bf16_slow(blk.qs[j] >> 4u, blk.e));
            }
        }
        for (uint32_t m = 0u; m < sc.M; ++m) {
            const uint16_t* hr = h.href.data() + size_t(m) * sc.Nmid;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < sc.Nmid; ++k)
                acc = fp_fma(bf16_bits_to_f32(hr[k]), h.wrow.data()[k], acc);
            h.yref.data()[size_t(m) * sc.Nout + n] = acc;
        }
    }
}

struct HScanResult {
    uint32_t h_diffs = 0u;
    uint32_t mask_diffs = 0u;
    uint64_t h_zero = 0u;
    uint64_t h_total = 0u;
    uint32_t zero_tiles = 0u;
    uint32_t valid_tiles = 0u;
    uint32_t zero_mask_bytes = 0u;
    uint32_t mask_bytes_total = 0u;
};

bool scan_h_and_mask(const ShapeCase& sc, DevBuffers& d, HostBuffers& h,
                     const uint16_t* ref_h, uint16_t* out_copy_h,
                     bool check_mask, HScanResult& res, bool& sticky_err) {
    const uint32_t M = sc.M;
    const uint32_t Nmid = sc.Nmid;
    const uint32_t mask_bytes = tile_nz_word_bytes(M, Nmid);
    const uint32_t G = Nmid / kMxfp4Block;
    const uint32_t m16_tiles = ceil_div_u32(M, 16u);
    const uint32_t k16_tiles = Nmid / 16u;
    uint32_t expected_words[kTileNzAllocBytes / 4u]{};
    uint8_t* exp_bytes = reinterpret_cast<uint8_t*>(expected_words);
    res = HScanResult{};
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
                       "read H chunk", sticky_err))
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
        uint32_t tile_bits[16]{};
        for (size_t i = 0u; i < elems; ++i) {
            const uint16_t v = hp[i];
            if (v == 0u) ++res.h_zero;
            const uint32_t t = static_cast<uint32_t>(i % Nmid) >> 4u;
            if (v != 0u) tile_bits[t >> 5u] |= (1u << (t & 31u));
        }
        res.h_total += elems;
        const uint32_t g = m16 >> 2u;
        const uint32_t mblk = m16 & 3u;
        for (uint32_t t = 0u; t < k16_tiles; ++t) {
            const bool nz = ((tile_bits[t >> 5u] >> (t & 31u)) & 1u) != 0u;
            if (!nz) ++res.zero_tiles;
            else {
                const uint32_t bi = g * G + (t >> 1u);
                const uint32_t bit = (t & 1u) * 4u + mblk;
                exp_bytes[bi] = static_cast<uint8_t>(exp_bytes[bi] | (1u << bit));
            }
        }
    }
    for (uint32_t i = 0u; i < mask_bytes; ++i)
        if (exp_bytes[i] == 0u) ++res.zero_mask_bytes;

    if (check_mask) {
        if (!check_hip(hipMemcpy(h.chunk_a.data(), d.tile_nz.p, mask_bytes,
                                 hipMemcpyDeviceToHost),
                       "read tile_nz", sticky_err))
            return false;
        const uint8_t* dev_mask = h.chunk_a.data();
        for (uint32_t i = 0u; i < mask_bytes; ++i)
            if (dev_mask[i] != exp_bytes[i])
                res.mask_diffs = sat_add_u32(res.mask_diffs, 1u);
    }
    return true;
}

bool compare_y(const ShapeCase& sc, DevBuffers& d, HostBuffers& h,
               const float* y_ref, uint32_t& a_vs_ref, uint32_t& b_vs_ref,
               uint32_t& a_vs_b, bool& sticky_err) {
    const size_t row_bytes = size_t(sc.Nout) * sizeof(float);
    uint32_t chunk_rows =
        static_cast<uint32_t>(kCompareChunkBytes / row_bytes);
    if (chunk_rows == 0u) chunk_rows = 1u;
    a_vs_ref = 0u;
    b_vs_ref = 0u;
    a_vs_b = 0u;
    float* yb = arm_b_y(d);
    for (uint32_t r0 = 0u; r0 < sc.M; r0 += chunk_rows) {
        const uint32_t rows = std::min(chunk_rows, sc.M - r0);
        const size_t elems = size_t(rows) * sc.Nout;
        if (!check_hip(hipMemcpy(h.chunk_a.data(),
                                 d.y_a.p + size_t(r0) * sc.Nout,
                                 elems * sizeof(float), hipMemcpyDeviceToHost),
                       "read y_a", sticky_err) ||
            !check_hip(hipMemcpy(h.chunk_b.data(), yb + size_t(r0) * sc.Nout,
                                 elems * sizeof(float), hipMemcpyDeviceToHost),
                       "read y_b", sticky_err))
            return false;
        const uint32_t* pa =
            reinterpret_cast<const uint32_t*>(h.chunk_a.data());
        const uint32_t* pb =
            reinterpret_cast<const uint32_t*>(h.chunk_b.data());
        for (size_t i = 0u; i < elems; ++i) {
            if (pa[i] != pb[i]) a_vs_b = sat_add_u32(a_vs_b, 1u);
            if (y_ref != nullptr) {
                const uint32_t br = f32_to_bits(y_ref[size_t(r0) * sc.Nout + i]);
                if (pa[i] != br) a_vs_ref = sat_add_u32(a_vs_ref, 1u);
                if (pb[i] != br) b_vs_ref = sat_add_u32(b_vs_ref, 1u);
            }
        }
    }
    return true;
}

bool poison_common(DevBuffers& d, uint32_t M, uint32_t Nmid, uint32_t Nout,
                   bool poison_yb, bool poison_w, uint8_t h_pat,
                   bool& sticky_err) {
    if (poison_w &&
        !poison_buf(d.w_bf16.p, d.w_bf16.bytes, 0xFFu, "poison w_bf16",
                    sticky_err))
        return false;
    if (poison_yb &&
        !poison_buf(arm_b_y(d), size_t(M) * Nout * sizeof(float), 0x33u,
                    "poison y_b", sticky_err))
        return false;
    if (!poison_buf(d.h_bf16.p, size_t(M) * Nmid * sizeof(uint16_t), h_pat,
                    "poison h_bf16", sticky_err))
        return false;
    return poison_buf(d.tile_nz.p, tile_nz_word_bytes(M, Nmid), 0xFFu,
                      "poison tile_nz", sticky_err);
}

bool phase_exact(const ShapeCase& sc, HostBuffers& h, DevBuffers& d,
                 bool& all_parity_ok, bool& sticky_err) {
    fill_exact_x(h.x.data(), sc.M, sc.Kin, 0x1111000000000000ull);
    if (!upload_x(sc, h, d, sticky_err)) return false;
    fill_exact_gguf_w1(h.blocks.data(), sc.Nmid, sc.Kin, 0x1111000000001000ull);
    if (!upload_blocks(d.w1, h, sc.Nmid, sc.Kin, sticky_err)) return false;
    ExactW1Stats w1st{};
    cpu_ref_w1_exact(sc, h, w1st);
    fill_exact_gguf_w2(h.blocks.data(), sc.Nout, sc.Nmid, 0x1111000000002000ull);
    const size_t w2_nblk = size_t(sc.Nout) * (sc.Nmid / kMxfp4Block);
    const bool w2_finite = gguf_scales_all_finite(h.blocks.data(), w2_nblk);
    const bool w2_has_nan = gguf_has_nan_scale(h.blocks.data(), w2_nblk);
    if (!upload_blocks(d.w2, h, sc.Nout, sc.Nmid, sticky_err)) return false;
    cpu_ref_y_exact(sc, h);

    if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, true, true, 0xAAu, sticky_err) ||
        !poison_buf(d.y_a.p, size_t(sc.M) * sc.Nmid * sizeof(float), 0x55u,
                    "poison y_a", sticky_err) ||
        !run_arm_a_full(sc, d, sticky_err))
        return false;
    HScanResult scan_a{};
    if (!scan_h_and_mask(sc, d, h, h.href.data(), nullptr, false, scan_a,
                         sticky_err))
        return false;

    if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, true, true, 0x66u, sticky_err) ||
        !run_arm_b_full(sc, d, w2_finite, sticky_err))
        return false;
    HScanResult scan_b{};
    if (!scan_h_and_mask(sc, d, h, h.href.data(), nullptr, true, scan_b,
                         sticky_err))
        return false;
    uint32_t ya_ref = 0u, yb_ref = 0u, y_ab = 0u;
    if (!compare_y(sc, d, h, h.yref.data(), ya_ref, yb_ref, y_ab, sticky_err))
        return false;

    const uint64_t h_count = uint64_t(sc.M) * sc.Nmid;
    const bool ok = !w2_has_nan && w1st.zero == 0u && w1st.sat == 0u &&
                    w1st.active == h_count && scan_a.h_diffs == 0u &&
                    scan_b.h_diffs == 0u && scan_b.mask_diffs == 0u &&
                    ya_ref == 0u && yb_ref == 0u && y_ab == 0u;
    if (!ok) all_parity_ok = false;
    std::printf(
        "EXACT shape=%s M=%u h_a_diffs=%u h_b_diffs=%u mask_diffs=%u "
        "y_a_ref=%u y_b_ref=%u y_ab=%u h_pre_zero=%llu h_pre_active=%llu "
        "h_pre_sat=%llu w2_finite=%d w2_has_nan=%d verdict=%s\n",
        sc.name, sc.M, scan_a.h_diffs, scan_b.h_diffs, scan_b.mask_diffs,
        ya_ref, yb_ref, y_ab, static_cast<unsigned long long>(w1st.zero),
        static_cast<unsigned long long>(w1st.active),
        static_cast<unsigned long long>(w1st.sat), w2_finite ? 1 : 0,
        w2_has_nan ? 1 : 0, ok ? "PASS" : "FAIL");
    return true;
}

bool phase_special_h(const ShapeCase& sc, HostBuffers& h, DevBuffers& d,
                     bool& all_parity_ok, bool& sticky_err) {
    fill_special_x(h.x.data(), sc.M, sc.Kin, 0x2222000000000000ull);
    if (!upload_x(sc, h, d, sticky_err)) return false;
    fill_special_gguf_w1_h(h.blocks.data(), sc.Nmid, sc.Kin,
                           0x2222000000001000ull);
    if (!upload_blocks(d.w1, h, sc.Nmid, sc.Kin, sticky_err)) return false;

    if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, false, true, 0xAAu, sticky_err) ||
        !poison_buf(d.y_a.p, size_t(sc.M) * sc.Nmid * sizeof(float), 0x55u,
                    "poison y_a", sticky_err) ||
        !run_arm_a_w1(sc, d, sticky_err))
        return false;
    HScanResult scan_a{};
    if (!scan_h_and_mask(sc, d, h, nullptr, h.href.data(), false, scan_a,
                         sticky_err))
        return false;

    if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, false, true, 0x66u, sticky_err) ||
        !run_arm_b_w1(sc, d, sticky_err))
        return false;
    HScanResult scan_b{};
    if (!scan_h_and_mask(sc, d, h, h.href.data(), nullptr, true, scan_b,
                         sticky_err))
        return false;

    uint32_t sub_bad = 0u, sub_ftz_rows = 0u, norm_bad = 0u, nan_bad = 0u,
             neg_sc0_bad = 0u;
    for (uint32_t m = 0u; m < sc.M; ++m) {
        const uint16_t* hp = h.href.data() + size_t(m) * sc.Nmid;
        if (hp[0] == 0u && hp[1] == 0u) ++sub_ftz_rows;
        else if (!(hp[0] != 0u && hp[1] != 0u && hp[0] != hp[1] &&
                   is_normal_bf16_bits(hp[0]) && is_normal_bf16_bits(hp[1])))
            ++sub_bad;
        if (hp[5] == 0u || hp[6] == 0u || hp[5] == hp[6] ||
            !is_normal_bf16_bits(hp[5]) || !is_normal_bf16_bits(hp[6]))
            ++norm_bad;
        if (hp[4] != 0x7FC0u) ++nan_bad;
        if (hp[7] != 0x0000u) ++neg_sc0_bad;
    }
    if (!sub_ftz_rows_ok(sc.M, sub_ftz_rows)) ++sub_bad;
    const uint32_t hw_ftz = (sub_bad == 0u && sub_ftz_rows == sc.M) ? 1u : 0u;
    const bool ok = scan_b.h_diffs == 0u && scan_b.mask_diffs == 0u &&
                    sub_bad == 0u && norm_bad == 0u && nan_bad == 0u &&
                    neg_sc0_bad == 0u;
    if (!ok) all_parity_ok = false;
    std::printf(
        "SPECIAL_H shape=%s M=%u h_ab_diffs=%u mask_diffs=%u sub_bad=%u "
        "norm_bad=%u nan_bad=%u neg_sc0_bad=%u hw_wmma_bf16_ftz=%u verdict=%s\n",
        sc.name, sc.M, scan_b.h_diffs, scan_b.mask_diffs, sub_bad, norm_bad,
        nan_bad, neg_sc0_bad, hw_ftz, ok ? "PASS" : "FAIL");
    return true;
}

bool phase_special_y(const ShapeCase& sc, HostBuffers& h, DevBuffers& d,
                     bool& all_parity_ok, bool& sticky_err) {
    fill_special_x(h.x.data(), sc.M, sc.Kin, 0x3333000000000000ull);
    if (!upload_x(sc, h, d, sticky_err)) return false;
    fill_special_gguf_w1_clean(h.blocks.data(), sc.Nmid, sc.Kin,
                               0x3333000000001000ull);
    if (!upload_blocks(d.w1, h, sc.Nmid, sc.Kin, sticky_err)) return false;
    fill_special_gguf_w2_guard(h.blocks.data(), sc.Nout, sc.Nmid,
                               0x3333000000002000ull);
    const size_t w2_nblk = size_t(sc.Nout) * (sc.Nmid / kMxfp4Block);
    const bool w2_finite = gguf_scales_all_finite(h.blocks.data(), w2_nblk);
    const bool w2_has_nan = gguf_has_nan_scale(h.blocks.data(), w2_nblk);
    if (!upload_blocks(d.w2, h, sc.Nout, sc.Nmid, sticky_err)) return false;

    if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, true, true, 0xAAu, sticky_err) ||
        !poison_buf(d.y_a.p, size_t(sc.M) * sc.Nmid * sizeof(float), 0x55u,
                    "poison y_a", sticky_err) ||
        !run_arm_a_full(sc, d, sticky_err))
        return false;

    if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, true, true, 0x66u, sticky_err) ||
        !run_arm_b_full(sc, d, w2_finite, sticky_err))
        return false;
    uint32_t dummy0 = 0u, dummy1 = 0u, y_ab = 0u;
    if (!compare_y(sc, d, h, nullptr, dummy0, dummy1, y_ab, sticky_err))
        return false;
    HScanResult scan{};
    if (!scan_h_and_mask(sc, d, h, nullptr, nullptr, true, scan, sticky_err))
        return false;

    const uint32_t mask_bytes = tile_nz_word_bytes(sc.M, sc.Nmid);
    uint8_t mask_dev[kTileNzAllocBytes]{};
    if (!check_hip(hipMemcpy(mask_dev, d.tile_nz.p, mask_bytes,
                             hipMemcpyDeviceToHost),
                   "read mask", sticky_err))
        return false;
    const uint32_t G = sc.Nmid / kMxfp4Block;
    const uint32_t groups = ceil_div_u32(sc.M, kCtaRows);
    bool guard_block_zero = true;
    for (uint32_t g = 0u; g < groups; ++g)
        if (mask_dev[g * G + (G - 1u)] != 0u) guard_block_zero = false;

    const size_t row_bytes = size_t(sc.Nout) * sizeof(float);
    uint32_t chunk_rows =
        static_cast<uint32_t>(kCompareChunkBytes / row_bytes);
    if (chunk_rows == 0u) chunk_rows = 1u;
    uint32_t guard_nan_bad = 0u, finite_bad = 0u, ratio_bad = 0u,
             sub_bad = 0u, sub_ftz_rows = 0u;
    float* yb = arm_b_y(d);
    for (uint32_t r0 = 0u; r0 < sc.M; r0 += chunk_rows) {
        const uint32_t rows = std::min(chunk_rows, sc.M - r0);
        const size_t elems = size_t(rows) * sc.Nout;
        if (!check_hip(hipMemcpy(h.chunk_b.data(), yb + size_t(r0) * sc.Nout,
                                 elems * sizeof(float), hipMemcpyDeviceToHost),
                       "read SPECIAL_Y", sticky_err))
            return false;
        const float* py = reinterpret_cast<const float*>(h.chunk_b.data());
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* rp = py + size_t(r) * sc.Nout;
            for (uint32_t n = 16u; n < 64u; ++n)
                if (!is_nan_f32(rp[n])) ++guard_nan_bad;
            if (!is_finite_f32(rp[0]) || !is_finite_f32(rp[1])) ++finite_bad;
            for (uint32_t n = 5u; n < 16u; ++n)
                if (!is_finite_f32(rp[n])) ++finite_bad;
            bool z = false;
            if (!sc01_y_pair_ok(f32_to_bits(rp[0]), f32_to_bits(rp[1]), z) || z)
                ++ratio_bad;
            if (!sc01_y_pair_ok(f32_to_bits(rp[7]), f32_to_bits(rp[8]), z))
                ++sub_bad;
            else if (z)
                ++sub_ftz_rows;
        }
    }
    if (!sub_ftz_rows_ok(sc.M, sub_ftz_rows)) ++sub_bad;
    const uint32_t hw_ftz = (sub_bad == 0u && sub_ftz_rows == sc.M) ? 1u : 0u;
    const bool ok = w2_has_nan && !w2_finite && y_ab == 0u &&
                    scan.mask_diffs == 0u && guard_block_zero &&
                    guard_nan_bad == 0u && finite_bad == 0u &&
                    ratio_bad == 0u && sub_bad == 0u;
    if (!ok) all_parity_ok = false;
    std::printf(
        "SPECIAL_Y shape=%s M=%u y_ab_diffs=%u mask_diffs=%u "
        "guard_block_zero=%d guard_nan_bad=%u finite_bad=%u ratio_bad=%u "
        "sub_bad=%u hw_wmma_bf16_ftz=%u w2_finite=%d w2_has_nan=%d verdict=%s\n",
        sc.name, sc.M, y_ab, scan.mask_diffs, guard_block_zero ? 1 : 0,
        guard_nan_bad, finite_bad, ratio_bad, sub_bad, hw_ftz,
        w2_finite ? 1 : 0, w2_has_nan ? 1 : 0, ok ? "PASS" : "FAIL");
    return true;
}

bool time_arm(const ShapeCase& sc, DevBuffers& d, bool arm_b,
              bool flush_enabled, bool w2_finite, EventGuard& start,
              EventGuard& stop, double& out_ms, bool& sticky_err) {
    if (!launch_flush(d.flush.p, d.flush.count, d.sink.p, flush_enabled,
                      sticky_err))
        return false;
    if (!check_hip(hipEventRecord(start.ev, nullptr), "event start", sticky_err))
        return false;
    if (!(arm_b ? run_arm_b_full(sc, d, w2_finite, sticky_err)
                : run_arm_a_full(sc, d, sticky_err)))
        return false;
    if (!check_hip(hipEventRecord(stop.ev, nullptr), "event stop", sticky_err) ||
        !check_hip(hipEventSynchronize(stop.ev), "event sync", sticky_err))
        return false;
    float ms_f = 0.0f;
    if (!check_hip(hipEventElapsedTime(&ms_f, start.ev, stop.ev),
                   "event elapsed", sticky_err))
        return false;
    out_ms = static_cast<double>(ms_f);
    return check_hip(hipGetLastError(), "post-arm error", sticky_err);
}

struct Stats {
    double median = 0.0;
    double mean = 0.0;
    double min = 0.0;
    double max = 0.0;
};

Stats compute_stats(std::vector<double> v) {
    Stats s{};
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / double(v.size());
    const size_t n = v.size();
    s.median = (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
    return s;
}

bool run_timing_phase(const ShapeCase& sc, const Args& args, HostBuffers& h,
                      DevBuffers& d, EventGuard& ev_start, EventGuard& ev_stop,
                      bool& all_parity_ok, bool& all_speed_ok,
                      bool& sticky_err) {
    fill_timing_x(h.x.data(), sc.M, sc.Kin, 0x4444000000000000ull);
    if (!upload_x(sc, h, d, sticky_err)) return false;
    fill_timing_gguf_w2(h.blocks.data(), sc.Nout, sc.Nmid,
                        0x4444000000002000ull);
    const size_t w2_nblk = size_t(sc.Nout) * (sc.Nmid / kMxfp4Block);
    const bool w2_finite = gguf_scales_all_finite(h.blocks.data(), w2_nblk);
    if (!upload_blocks(d.w2, h, sc.Nout, sc.Nmid, sticky_err)) return false;

    const bool flush_enabled = args.flush_mb > 0u;
    const uint32_t mask_bytes = tile_nz_word_bytes(sc.M, sc.Nmid);
    const double flops = 2.0 * double(sc.M) * sc.Nmid * sc.Kin +
                         2.0 * double(sc.M) * sc.Nout * sc.Nmid;
    const double b_bytes =
        2.0 * double(sc.M) * sc.Kin + 0.53125 * double(sc.Nmid) * sc.Kin +
        4.0 * double(sc.M) * sc.Nmid + 0.53125 * double(sc.Nout) * sc.Nmid +
        4.0 * double(sc.M) * sc.Nout + double(mask_bytes);
    const double compute_us = flops / (kPeakBf16Tflops * 1e12) * 1e6;
    const double mem_us_b = b_bytes / (kMeasuredDramGbps * 1e9) * 1e6;

    for (size_t mi = 0u; mi < kNumModes; ++mi) {
        const SparsityMode mode = kModes[mi];
        fill_timing_gguf_w1(h.blocks.data(), sc.Nmid, sc.Kin, mode,
                            0x4444000000001000ull + mi);
        if (!upload_blocks(d.w1, h, sc.Nmid, sc.Kin, sticky_err)) return false;

        if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, true, true, 0xAAu,
                           sticky_err) ||
            !poison_buf(d.y_a.p, size_t(sc.M) * sc.Nmid * sizeof(float), 0x55u,
                        "poison y_a", sticky_err) ||
            !run_arm_a_full(sc, d, sticky_err))
            return false;
        if (!poison_common(d, sc.M, sc.Nmid, sc.Nout, true, true, 0x66u,
                           sticky_err) ||
            !run_arm_b_full(sc, d, w2_finite, sticky_err))
            return false;
        uint32_t d0 = 0u, d1 = 0u, y_ab = 0u;
        if (!compare_y(sc, d, h, nullptr, d0, d1, y_ab, sticky_err))
            return false;
        HScanResult scan{};
        if (!scan_h_and_mask(sc, d, h, nullptr, nullptr, true, scan,
                             sticky_err))
            return false;
        const bool parity_ok = y_ab == 0u && scan.mask_diffs == 0u;
        if (!parity_ok) all_parity_ok = false;

        for (unsigned i = 0u; i < args.warmup; ++i) {
            if (!launch_flush(d.flush.p, d.flush.count, d.sink.p, flush_enabled,
                              sticky_err))
                return false;
            if ((i & 1u) == 0u) {
                if (!run_arm_a_full(sc, d, sticky_err) ||
                    !run_arm_b_full(sc, d, w2_finite, sticky_err))
                    return false;
            } else {
                if (!run_arm_b_full(sc, d, w2_finite, sticky_err) ||
                    !run_arm_a_full(sc, d, sticky_err))
                    return false;
            }
        }
        if (!check_hip(hipDeviceSynchronize(), "warmup sync", sticky_err))
            return false;

        std::vector<double> ta;
        std::vector<double> tb;
        ta.reserve(args.reps);
        tb.reserve(args.reps);
        for (unsigned rep = 0u; rep < args.reps; ++rep) {
            double ms = 0.0;
            if ((rep & 1u) == 0u) {
                if (!time_arm(sc, d, false, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms, sticky_err))
                    return false;
                ta.push_back(ms);
                if (!time_arm(sc, d, true, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms, sticky_err))
                    return false;
                tb.push_back(ms);
            } else {
                if (!time_arm(sc, d, true, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms, sticky_err))
                    return false;
                tb.push_back(ms);
                if (!time_arm(sc, d, false, flush_enabled, w2_finite, ev_start,
                              ev_stop, ms, sticky_err))
                    return false;
                ta.push_back(ms);
            }
        }
        const Stats sa = compute_stats(ta);
        const Stats sb = compute_stats(tb);
        const double b_tflops =
            sb.median > 0.0 ? flops / (sb.median * 1e-3) / 1e12 : 0.0;
        const double roofline_us = std::max(compute_us, mem_us_b);
        const double roofline_pct =
            sb.median > 0.0 ? 100.0 * (roofline_us * 1e-3) / sb.median : 0.0;
        const double speedup = sb.median > 0.0 ? sa.median / sb.median : 0.0;
        const bool speed_ok =
            sa.median > 0.0 && sb.median > 0.0 && sb.median < sa.median;
        if (!speed_ok) all_speed_ok = false;
        std::printf(
            "RESULT shape=%s M=%u mode=%s parity=%s y_ab=%u mask_diffs=%u "
            "a_median_ms=%.4f a_mean_ms=%.4f a_min_ms=%.4f a_max_ms=%.4f "
            "b_median_ms=%.4f b_mean_ms=%.4f b_min_ms=%.4f b_max_ms=%.4f "
            "b_tflops=%.2f b_gemm_ref_pct=%.1f roofline_pct=%.1f speedup=%.2f "
            "verdict=%s\n",
            sc.name, sc.M, sparsity_mode_name(mode), parity_ok ? "PASS" : "FAIL",
            y_ab, scan.mask_diffs, sa.median, sa.mean, sa.min, sa.max,
            sb.median, sb.mean, sb.min, sb.max, b_tflops,
            100.0 * b_tflops / kRefGemmTflops, roofline_pct, speedup,
            (parity_ok && speed_ok) ? "PASS" : "FAIL");
    }
    return true;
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
    bool sticky_err = false;
    bool all_parity_ok = true;
    bool all_speed_ok = true;
    bool runs_ok = true;
    {
        HostBuffers hb;
        DevBuffers db;
        if (!alloc_buffers(mem, args.flush_mb, hb, db)) {
            std::fprintf(stderr, "BENCH_ALLOC_FAILED\n");
            runs_ok = false;
        } else {
            if (db.flush.p != nullptr &&
                !check_hip(hipMemset(db.flush.p, 0, db.flush.bytes),
                           "zero flush", sticky_err))
                runs_ok = false;
            if (runs_ok &&
                !check_hip(hipMemset(db.sink.p, 0, db.sink.bytes), "zero sink",
                           sticky_err))
                runs_ok = false;
            EventGuard ev_start;
            EventGuard ev_stop;
            if (runs_ok &&
                (!ev_start.create("event start", sticky_err) ||
                 !ev_stop.create("event stop", sticky_err)))
                runs_ok = false;
            for (size_t i = 0u; runs_ok && i < kNumShapes; ++i) {
                if (!phase_exact(kShapes[i], hb, db, all_parity_ok, sticky_err) ||
                    !phase_special_h(kShapes[i], hb, db, all_parity_ok,
                                     sticky_err) ||
                    !phase_special_y(kShapes[i], hb, db, all_parity_ok,
                                     sticky_err) ||
                    !run_timing_phase(kShapes[i], args, hb, db, ev_start,
                                      ev_stop, all_parity_ok, all_speed_ok,
                                      sticky_err) ||
                    !check_hip(hipGetLastError(), "post-shape error",
                               sticky_err)) {
                    runs_ok = false;
                }
            }
            if (!check_hip(hipDeviceSynchronize(), "final sync", sticky_err) ||
                !check_hip(hipGetLastError(), "final error", sticky_err))
                runs_ok = false;
        }
    }
    const bool leak_ok = mem.cur == 0u;
    std::printf(
        "SIZE_BUDGET gpu_bound_mib=%.3f host_bound_mib=%.3f "
        "total_bound_mib=%.3f tracked_peak_mib=%.3f tracked_cur_b=%zu "
        "cap_mib=%.3f leak_ok=%d sticky_err=%d\n",
        double(kGpuBoundBytes) / double(kMiB),
        double(kHostBoundBytes) / double(kMiB),
        double(kTotalBoundBytes) / double(kMiB),
        double(mem.peak) / double(kMiB), mem.cur,
        double(kMemoryCapBytes) / double(kMiB), leak_ok ? 1 : 0,
        sticky_err ? 1 : 0);
    const bool pass =
        runs_ok && !sticky_err && leak_ok && all_parity_ok && all_speed_ok;
    std::printf("BENCH_SUMMARY shapes=%zu modes=%zu cases=%zu parity=%s "
                "speed=%s leak=%s verdict=%s\n",
                kNumShapes, kNumModes, kNumShapes * kNumModes,
                all_parity_ok ? "PASS" : "FAIL",
                all_speed_ok ? "PASS" : "FAIL", leak_ok ? "PASS" : "FAIL",
                pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
