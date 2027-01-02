// Standalone gfx1151 microbenchmark and parity gate for A09 513-block selection.
// Build on the device host with:
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG index_513_bench.hip -o index_513_bench
#include "index_513_gfx1151.hip"
#include "index_513_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace idx513_bench {

using idx513_gpu::u32;
using u64 = uint64_t;

constexpr size_t kMemLimit = size_t(300) * 1024 * 1024;
constexpr unsigned kDefaultReps = 10;
constexpr unsigned kDefaultWarmup = 2;
constexpr unsigned kDefaultFlushMb = 64;
constexpr unsigned kMaxFlushMb = 256;

struct MemTracker {
    size_t cur = 0;
    size_t peak = 0;
    bool overflow = false;
    bool add(size_t bytes) {
        if (bytes > kMemLimit || cur > kMemLimit - bytes) {
            overflow = true;
            std::fprintf(stderr, "memory budget exceeded: current=%zu add=%zu limit=%zu\n",
                         cur, bytes, kMemLimit);
            return false;
        }
        cur += bytes;
        if (cur > peak) peak = cur;
        return true;
    }
    void sub(size_t bytes) {
        if (bytes > cur) {
            std::fprintf(stderr, "internal memory accounting error\n");
            cur = 0;
        } else {
            cur -= bytes;
        }
    }
};

inline bool check_hip(hipError_t e, const char *what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP error during %s: %s\n", what, hipGetErrorString(e));
    return false;
}

template <class T>
struct DevBuf {
    T *p = nullptr;
    size_t bytes = 0;
    MemTracker *tracker = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() { release(); }
    bool alloc(MemTracker &tr, size_t count) {
        release();
        const size_t nbytes = count * sizeof(T);
        if (!tr.add(nbytes)) return false;
        void *raw = nullptr;
        hipError_t e = hipMalloc(&raw, nbytes ? nbytes : 1);
        if (e != hipSuccess) {
            tr.sub(nbytes);
            std::fprintf(stderr, "hipMalloc(%zu) failed: %s\n", nbytes, hipGetErrorString(e));
            return false;
        }
        p = static_cast<T *>(raw);
        bytes = nbytes;
        tracker = &tr;
        return true;
    }
    void release() {
        if (p) {
            hipFree(p);
            p = nullptr;
        }
        if (tracker && bytes) {
            tracker->sub(bytes);
            bytes = 0;
            tracker = nullptr;
        }
    }
    bool copy_from(const T *src, size_t count) const {
        if (!p || count == 0) return true;
        return check_hip(hipMemcpy(p, src, count * sizeof(T), hipMemcpyHostToDevice), "H2D copy");
    }
    bool copy_to(T *dst, size_t count) const {
        if (!p || count == 0) return true;
        return check_hip(hipMemcpy(dst, p, count * sizeof(T), hipMemcpyDeviceToHost), "D2H copy");
    }
};

template <class T>
struct HostBuf {
    std::vector<T> data;
    size_t bytes = 0;
    MemTracker *tracker = nullptr;
    HostBuf() = default;
    HostBuf(const HostBuf &) = delete;
    HostBuf &operator=(const HostBuf &) = delete;
    ~HostBuf() { release(); }
    bool alloc(MemTracker &tr, size_t count) {
        release();
        data.assign(count, T{});
        bytes = data.capacity() * sizeof(T);
        if (!tr.add(bytes)) {
            data.clear();
            data.shrink_to_fit();
            bytes = 0;
            return false;
        }
        tracker = &tr;
        return true;
    }
    void release() {
        if (tracker) {
            tracker->sub(bytes);
            tracker = nullptr;
            bytes = 0;
        }
        data.clear();
        data.shrink_to_fit();
    }
    bool copy_to(T *dst, size_t count) const {
        if (!dst || count == 0) return true;
        return check_hip(hipMemcpy(dst, data.data(), count * sizeof(T), hipMemcpyHostToDevice),
                         "H2D host copy");
    }
};

struct EventGuard {
    hipEvent_t ev = nullptr;
    ~EventGuard() {
        if (ev) hipEventDestroy(ev);
    }
    bool create() { return check_hip(hipEventCreate(&ev), "hipEventCreate"); }
};

struct StreamGuard {
    hipStream_t stream = nullptr;
    ~StreamGuard() {
        if (stream) hipStreamDestroy(stream);
    }
    bool create() {
        return check_hip(hipStreamCreate(&stream), "hipStreamCreate");
    }
};

__device__ __forceinline__ u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

__global__ __launch_bounds__(256) void bench_fill_scores_kernel(float *scores, u32 n, u32 m, u64 seed) {
    const size_t total = size_t(m) * n;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const u64 h = mix64(u64(idx) ^ seed);
        const u32 sel = static_cast<u32>(h >> 56);
        const u32 low = static_cast<u32>(h);
        float v;
        if (sel < 8) {
            const u32 b = (low & 1u) ? 0x80000000u : 0u;
            v = __builtin_bit_cast(float, b);
        } else if (sel < 16) {
            v = -__builtin_huge_valf();
        } else if (sel < 96) {
            v = static_cast<float>(static_cast<int>((low >> 8) % 33) - 16);
        } else {
            u32 b = low;
            if ((b & 0x7f800000u) == 0x7f800000u) b ^= 0x00800000u;
            v = __builtin_bit_cast(float, b);
        }
        scores[idx] = v;
    }
}

__global__ __launch_bounds__(256) void bench_flush_kernel(const u32 *buf, size_t words, u32 *sink) {
    const u32 tid = threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    u32 acc = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + tid; i < words; i += stride) {
        acc ^= buf[i] + static_cast<u32>(i);
    }
    __shared__ u32 s[256];
    s[tid] = acc;
    __syncthreads();
    for (u32 off = 128; off; off >>= 1) {
        if (tid < off) s[tid] ^= s[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicXor(sink, s[0]);
}

bool launch_fill(hipStream_t stream, float *scores, u32 n, u32 m, u64 seed) {
    const size_t total = size_t(m) * n;
    size_t blocks = (total + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 4096) blocks = 4096;
    IDX513_LAUNCH(bench_fill_scores_kernel, dim3(static_cast<unsigned>(blocks)), 256, stream,
                  scores, n, m, seed);
    return check_hip(hipGetLastError(), "fill_scores launch");
}

bool launch_flush(hipStream_t stream, const u32 *buf, size_t words, u32 *sink) {
    IDX513_LAUNCH(bench_flush_kernel, dim3(1024), 256, stream, buf, words, sink);
    return check_hip(hipGetLastError(), "flush launch");
}

bool wait_stream(hipStream_t stream) {
    return check_hip(hipStreamSynchronize(stream), "stream synchronize");
}

bool check_outputs_equal(const idx513::Result &want, const int32_t *pos, const u32 *blk, u32 err,
                         const char *label, unsigned row) {
    if (err != want.error) {
        std::fprintf(stderr, "PARITY FAIL %s row %u: error got=%u want=%u\n", label, row, err,
                     want.error);
        return false;
    }
    for (unsigned i = 0; i < idx513::kTopTokens; ++i) {
        if (pos[i] != want.positions[i]) {
            std::fprintf(stderr, "PARITY FAIL %s row %u: token[%u] got=%d want=%d\n", label, row, i,
                         pos[i], want.positions[i]);
            return false;
        }
    }
    for (unsigned i = 0; i < idx513::kTopBlocks; ++i) {
        if (blk[i] != want.block_ids[i]) {
            std::fprintf(stderr, "PARITY FAIL %s row %u: block[%u] got=%u want=%u\n", label, row, i,
                         blk[i], want.block_ids[i]);
            return false;
        }
    }
    return true;
}

bool edge_parity_case(const char *name, unsigned n, unsigned len, const std::vector<float> &scores,
                      MemTracker &mem, hipStream_t stream) {
    const unsigned blocks = (n + 7) / 8;
    const std::vector<u32> host_peaks = idx513::emitted_peaks(scores.data(), n, len);
    const idx513::Result want = idx513::production_reference_dense(scores.data(), n, len);

    DevBuf<float> d_scores;
    DevBuf<u32> d_len;
    DevBuf<u32> d_peaks;
    DevBuf<int32_t> d_pos_b, d_pos_s;
    DevBuf<u32> d_blk_b, d_blk_s;
    DevBuf<u32> d_scratch, d_err_b, d_err_s;
    HostBuf<u32> h_peaks, h_blk_b, h_blk_s;
    HostBuf<int32_t> h_pos_b, h_pos_s;
    HostBuf<u32> h_err;
    if (!d_scores.alloc(mem, n) || !d_len.alloc(mem, 1) || !d_peaks.alloc(mem, blocks) ||
        !d_pos_b.alloc(mem, idx513::kTopTokens) || !d_pos_s.alloc(mem, idx513::kTopTokens) ||
        !d_blk_b.alloc(mem, idx513::kTopBlocks) || !d_blk_s.alloc(mem, idx513::kTopBlocks) ||
        !d_scratch.alloc(mem, idx513_gpu::baseline_scratch_bytes(1, n) / sizeof(u32)) ||
        !d_err_b.alloc(mem, 1) || !d_err_s.alloc(mem, 1) || !h_peaks.alloc(mem, blocks) ||
        !h_pos_b.alloc(mem, idx513::kTopTokens) || !h_pos_s.alloc(mem, idx513::kTopTokens) ||
        !h_blk_b.alloc(mem, idx513::kTopBlocks) || !h_blk_s.alloc(mem, idx513::kTopBlocks) ||
        !h_err.alloc(mem, 2))
        return false;

    const u32 host_len = len;
    if (!d_scores.copy_from(scores.data(), n) || !d_len.copy_from(&host_len, 1)) return false;
    if (!check_hip(hipMemsetAsync(d_err_b.p, 0, sizeof(u32), stream), "memset err_b") ||
        !check_hip(hipMemsetAsync(d_err_s.p, 0, sizeof(u32), stream), "memset err_s"))
        return false;

    if (!check_hip(idx513_gpu::launch_emit_peaks(stream, d_scores.p, n, d_len.p, d_peaks.p, 1),
                   "emit_peaks") ||
        !wait_stream(stream))
        return false;
    if (!d_peaks.copy_to(h_peaks.data.data(), blocks)) return false;
    if (std::memcmp(h_peaks.data.data(), host_peaks.data(), blocks * sizeof(u32)) != 0) {
        std::fprintf(stderr, "PARITY FAIL %s: emitted peaks mismatch\n", name);
        return false;
    }

    if (!check_hip(idx513_gpu::launch_baseline(stream, d_scores.p, n, d_len.p, d_peaks.p, d_pos_b.p,
                                               d_blk_b.p, d_err_b.p, d_scratch.p, 1),
                   "baseline") ||
        !check_hip(idx513_gpu::launch_shortlist(stream, d_scores.p, n, d_len.p, d_peaks.p, d_pos_s.p,
                                                d_blk_s.p, d_err_s.p, 1),
                   "shortlist") ||
        !wait_stream(stream))
        return false;

    if (!d_pos_b.copy_to(h_pos_b.data.data(), idx513::kTopTokens) ||
        !d_pos_s.copy_to(h_pos_s.data.data(), idx513::kTopTokens) ||
        !d_blk_b.copy_to(h_blk_b.data.data(), idx513::kTopBlocks) ||
        !d_blk_s.copy_to(h_blk_s.data.data(), idx513::kTopBlocks) ||
        !d_err_b.copy_to(&h_err.data[0], 1) || !d_err_s.copy_to(&h_err.data[1], 1))
        return false;

    if (!check_outputs_equal(want, h_pos_b.data.data(), h_blk_b.data.data(), h_err.data[0],
                             name, 0) ||
        !check_outputs_equal(want, h_pos_s.data.data(), h_blk_s.data.data(), h_err.data[1],
                             name, 0))
        return false;

    std::string why;
    idx513::Result got;
    got.positions = h_pos_s.data;
    got.block_ids = h_blk_s.data;
    got.error = h_err.data[1];
    if (!idx513::verify_format(got, n, &why)) {
        std::fprintf(stderr, "PARITY FAIL %s: format: %s\n", name, why.c_str());
        return false;
    }
    std::printf("PARITY %-34s n=%u len=%u error=%u ok\n", name, n, len, want.error);
    return true;
}

bool multirow_parity_case(const char *name, unsigned n, unsigned m, u64 seed, MemTracker &mem,
                          hipStream_t stream) {
    const unsigned blocks = (n + 7) / 8;
    HostBuf<float> h_scores;
    HostBuf<u32> h_lengths;
    DevBuf<float> d_scores;
    DevBuf<u32> d_lengths, d_peaks;
    DevBuf<int32_t> d_pos_b, d_pos_s;
    DevBuf<u32> d_blk_b, d_blk_s, d_scratch, d_err_b, d_err_s;
    HostBuf<int32_t> h_pos_b, h_pos_s;
    HostBuf<u32> h_blk_b, h_blk_s, h_err;
    if (!h_scores.alloc(mem, size_t(m) * n) || !h_lengths.alloc(mem, m) ||
        !d_scores.alloc(mem, size_t(m) * n) || !d_lengths.alloc(mem, m) ||
        !d_peaks.alloc(mem, size_t(m) * blocks) ||
        !d_pos_b.alloc(mem, size_t(m) * idx513::kTopTokens) ||
        !d_pos_s.alloc(mem, size_t(m) * idx513::kTopTokens) ||
        !d_blk_b.alloc(mem, size_t(m) * idx513::kTopBlocks) ||
        !d_blk_s.alloc(mem, size_t(m) * idx513::kTopBlocks) ||
        !d_scratch.alloc(mem, idx513_gpu::baseline_scratch_bytes(m, n) / sizeof(u32)) ||
        !d_err_b.alloc(mem, 1) || !d_err_s.alloc(mem, 1) ||
        !h_pos_b.alloc(mem, size_t(m) * idx513::kTopTokens) ||
        !h_pos_s.alloc(mem, size_t(m) * idx513::kTopTokens) ||
        !h_blk_b.alloc(mem, size_t(m) * idx513::kTopBlocks) ||
        !h_blk_s.alloc(mem, size_t(m) * idx513::kTopBlocks) || !h_err.alloc(mem, 2))
        return false;
    for (unsigned r = 0; r < m; ++r) {
        idx513::fill_mixed_finite_row(h_scores.data.data() + size_t(r) * n, n, seed + r);
        h_lengths.data[r] = n;
    }
    if (!h_scores.copy_to(d_scores.p, size_t(m) * n) || !h_lengths.copy_to(d_lengths.p, m))
        return false;
    if (!check_hip(hipMemsetAsync(d_err_b.p, 0, sizeof(u32), stream), "memset err_b") ||
        !check_hip(hipMemsetAsync(d_err_s.p, 0, sizeof(u32), stream), "memset err_s") ||
        !check_hip(idx513_gpu::launch_emit_peaks(stream, d_scores.p, n, d_lengths.p, d_peaks.p, m),
                   "emit_peaks multirow") ||
        !check_hip(idx513_gpu::launch_baseline(stream, d_scores.p, n, d_lengths.p, d_peaks.p,
                                               d_pos_b.p, d_blk_b.p, d_err_b.p, d_scratch.p, m),
                   "baseline multirow") ||
        !check_hip(idx513_gpu::launch_shortlist(stream, d_scores.p, n, d_lengths.p, d_peaks.p,
                                                d_pos_s.p, d_blk_s.p, d_err_s.p, m),
                   "shortlist multirow") ||
        !wait_stream(stream))
        return false;
    if (!d_pos_b.copy_to(h_pos_b.data.data(), size_t(m) * idx513::kTopTokens) ||
        !d_pos_s.copy_to(h_pos_s.data.data(), size_t(m) * idx513::kTopTokens) ||
        !d_blk_b.copy_to(h_blk_b.data.data(), size_t(m) * idx513::kTopBlocks) ||
        !d_blk_s.copy_to(h_blk_s.data.data(), size_t(m) * idx513::kTopBlocks) ||
        !d_err_b.copy_to(&h_err.data[0], 1) || !d_err_s.copy_to(&h_err.data[1], 1))
        return false;
    if (h_err.data[0] != 0 || h_err.data[1] != 0) {
        std::fprintf(stderr, "PARITY FAIL %s: err_b=%u err_s=%u\n", name, h_err.data[0],
                     h_err.data[1]);
        return false;
    }
    for (unsigned r = 0; r < m; ++r) {
        const idx513::Result want = idx513::production_reference_dense(
            h_scores.data.data() + size_t(r) * n, n, n);
        const int32_t *pb = h_pos_b.data.data() + size_t(r) * idx513::kTopTokens;
        const int32_t *ps = h_pos_s.data.data() + size_t(r) * idx513::kTopTokens;
        const u32 *bb = h_blk_b.data.data() + size_t(r) * idx513::kTopBlocks;
        const u32 *bs = h_blk_s.data.data() + size_t(r) * idx513::kTopBlocks;
        if (!check_outputs_equal(want, pb, bb, h_err.data[0], name, r) ||
            !check_outputs_equal(want, ps, bs, h_err.data[1], name, r))
            return false;
    }
    std::printf("PARITY %-34s n=%u m=%u ok\n", name, n, m);
    return true;
}

bool run_edge_suite(MemTracker &mem, hipStream_t stream) {
    std::vector<float> x;
    auto resize = [&](unsigned n) {
        x.assign(n, 0.0f);
    };

    {
        const unsigned n = 409603u;
        resize(n);
        idx513::fill_mixed_finite(x, 0x1111u);
        if (!edge_parity_case("409603_mixed", n, n, x, mem, stream)) return false;
        idx513::fill_zero_signs(x);
        if (!edge_parity_case("409603_zero_signs", n, n, x, mem, stream)) return false;
        idx513::fill_neg_inf(x);
        if (!edge_parity_case("409603_neg_inf", n, n, x, mem, stream)) return false;
        idx513::fill_ties(x, 0x2222u);
        if (!edge_parity_case("409603_ties", n, n, x, mem, stream)) return false;
        idx513::fill_high_distinct_blocks(x);
        if (!edge_parity_case("409603_high_distinct", n, n, x, mem, stream)) return false;
        idx513::fill_block_ties(x);
        if (!edge_parity_case("409603_block_ties", n, n, x, mem, stream)) return false;

        idx513::fill_mixed_finite(x, 0x3333u);
        idx513::set_special(x, n / 3, idx513::kPosInf);
        if (!edge_parity_case("409603_pos_inf", n, n, x, mem, stream)) return false;
        idx513::fill_mixed_finite(x, 0x3334u);
        idx513::set_special(x, n - 2, idx513::kQuietNaN);
        if (!edge_parity_case("409603_pin_quiet_nan", n, n, x, mem, stream)) return false;
        idx513::fill_mixed_finite(x, 0x3335u);
        idx513::set_special(x, n / 5, idx513::kSignalingNaN);
        if (!edge_parity_case("409603_signaling_nan", n, n, x, mem, stream)) return false;
        idx513::fill_mixed_finite(x, 0x3336u);
        idx513::set_special(x, n - 1, idx513::kNegSignalingNaN);
        if (!edge_parity_case("409603_neg_signaling_nan", n, n, x, mem, stream)) return false;

        idx513::fill_mixed_finite(x, 0x3337u);
        const unsigned short_len = 409303u;
        idx513::set_special(x, short_len + 11, idx513::kQuietNaN);
        idx513::set_special(x, n - 1, idx513::kPosInf);
        if (!edge_parity_case("409603_nan_beyond_len", n, short_len, x, mem, stream)) return false;

        idx513::fill_mixed_finite(x, 0x3338u);
        if (!edge_parity_case("409603_len_gt_n", n, n + 5, x, mem, stream)) return false;
    }
    {
        const unsigned n = 409600u;
        resize(n);
        idx513::fill_mixed_finite(x, 0x4444u);
        idx513::set_special(x, 12345, idx513::kPosInf);
        if (!edge_parity_case("409600_pos_inf", n, n, x, mem, stream)) return false;
    }
    {
        const unsigned n = 524288u;
        resize(n);
        idx513::fill_mixed_finite(x, 0x5555u);
        idx513::set_special(x, n - 2, idx513::kSignalingNaN);
        if (!edge_parity_case("524288_signaling_nan_pin", n, n, x, mem, stream)) return false;
        idx513::fill_zero_signs(x);
        if (!edge_parity_case("524288_zero_signs", n, n, x, mem, stream)) return false;
        idx513::fill_high_distinct_blocks(x);
        if (!edge_parity_case("524288_high_distinct", n, n, x, mem, stream)) return false;
    }
    if (!multirow_parity_case("131072_m9_separate_local_block", 131072, 9, 0x6666ull, mem,
                              stream))
        return false;
    if (!multirow_parity_case("65537_m16_combined_stream", 65537, 16, 0x7777ull, mem, stream))
        return false;
    return true;
}

struct Options {
    std::vector<unsigned> ns{131072, 409600, 524288};
    std::vector<unsigned> ms{1, 8, 9, 16, 64, 72};
    unsigned reps = kDefaultReps;
    unsigned warmup = kDefaultWarmup;
    unsigned flush_mb = kDefaultFlushMb;
};

void usage(const char *prog) {
    std::printf(
        "Usage: %s [--n 131072,409600,524288] [--m 1,8,9,16,64,72]\n"
        "          [--reps 10] [--warmup 2] [--flush-mb 64]\n"
        "Defaults match the gfx1151 A09 sweep. flush-mb is capped at 256 and the\n"
        "tracked device+host allocation budget is capped at 300 MiB.\n",
        prog);
}

bool parse_list(const char *text, std::vector<unsigned> &out, unsigned max_value) {
    out.clear();
    if (!text || !*text) return false;
    const char *p = text;
    while (*p) {
        char *end = nullptr;
        unsigned long v = std::strtoul(p, &end, 10);
        if (end == p || v == 0 || v > max_value) return false;
        out.push_back(static_cast<unsigned>(v));
        if (*end == ',') {
            p = end + 1;
            if (!*p) return false;
        } else if (*end == '\0') {
            break;
        } else {
            return false;
        }
    }
    return !out.empty();
}

bool parse_u32(const char *text, unsigned &out, unsigned max_value) {
    if (!text || !*text) return false;
    char *end = nullptr;
    unsigned long v = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || v > max_value) return false;
    out = static_cast<unsigned>(v);
    return true;
}

bool parse_options(int argc, char **argv, Options &opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", arg.c_str());
            return false;
        }
        const char *val = argv[++i];
        if (arg == "--n") {
            if (!parse_list(val, opts.ns, idx513::kContextMax)) {
                std::fprintf(stderr, "bad --n list\n");
                return false;
            }
        } else if (arg == "--m") {
            if (!parse_list(val, opts.ms, 65535)) {
                std::fprintf(stderr, "bad --m list\n");
                return false;
            }
        } else if (arg == "--reps") {
            if (!parse_u32(val, opts.reps, 10000) || opts.reps == 0) {
                std::fprintf(stderr, "bad --reps\n");
                return false;
            }
        } else if (arg == "--warmup") {
            if (!parse_u32(val, opts.warmup, 10000)) {
                std::fprintf(stderr, "bad --warmup\n");
                return false;
            }
        } else if (arg == "--flush-mb") {
            unsigned v = 0;
            if (!parse_u32(val, v, 1000000)) {
                std::fprintf(stderr, "bad --flush-mb\n");
                return false;
            }
            if (v > kMaxFlushMb) {
                std::fprintf(stderr, "flush-mb %u capped to %u\n", v, kMaxFlushMb);
                v = kMaxFlushMb;
            }
            opts.flush_mb = v;
        } else {
            std::fprintf(stderr, "unknown option %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0) return 0.0f;
    if (n & 1) return v[n / 2];
    return 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

float min_value(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::min_element(v.begin(), v.end());
}

float max_value(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::max_element(v.begin(), v.end());
}

bool timed_call(bool baseline, hipStream_t stream, EventGuard &start, EventGuard &stop,
                DevBuf<u32> &flush, u32 *flush_sink, size_t flush_words,
                const float *scores, u32 n, const u32 *lengths, const u32 *peaks,
                int32_t *pos_b, u32 *blk_b, u32 *err_b, u32 *scratch,
                int32_t *pos_s, u32 *blk_s, u32 *err_s, u32 m, float &ms) {
    if (!launch_flush(stream, flush.p, flush_words, flush_sink)) return false;
    if (!check_hip(hipEventRecord(start.ev, stream), "event start record")) return false;
    hipError_t status = baseline
                            ? idx513_gpu::launch_baseline(stream, scores, n, lengths, peaks, pos_b,
                                                          blk_b, err_b, scratch, m)
                            : idx513_gpu::launch_shortlist(stream, scores, n, lengths, peaks, pos_s,
                                                           blk_s, err_s, m);
    if (!check_hip(status, baseline ? "baseline launch" : "shortlist launch")) return false;
    if (!check_hip(hipEventRecord(stop.ev, stream), "event stop record")) return false;
    if (!check_hip(hipEventSynchronize(stop.ev), "event sync")) return false;
    if (!check_hip(hipEventElapsedTime(&ms, start.ev, stop.ev), "event elapsed")) return false;
    return true;
}

bool run_sweep(const Options &opts, MemTracker &mem, hipStream_t stream, EventGuard &start,
               EventGuard &stop) {
    const size_t flush_bytes = size_t(opts.flush_mb) * 1024 * 1024;
    const size_t flush_words = flush_bytes / sizeof(u32);
    DevBuf<u32> d_flush;
    DevBuf<u32> d_sink;
    if (!d_flush.alloc(mem, std::max<size_t>(flush_words, 1)) || !d_sink.alloc(mem, 1)) return false;
    if (!check_hip(hipMemsetAsync(d_flush.p, 0, flush_bytes, stream), "flush memset") ||
        !check_hip(hipMemsetAsync(d_sink.p, 0, sizeof(u32), stream), "sink memset") ||
        !wait_stream(stream))
        return false;

    std::printf("SWEEP n_count=%zu m_count=%zu reps=%u warmup=%u flush_mb=%u\n", opts.ns.size(),
                opts.ms.size(), opts.reps, opts.warmup, opts.flush_mb);

    for (unsigned n : opts.ns) {
        const unsigned blocks = (n + 7) / 8;
        for (unsigned m : opts.ms) {
            const size_t scores_count = size_t(m) * n;
            const size_t peaks_count = size_t(m) * blocks;
            const size_t scratch_words =
                idx513_gpu::baseline_scratch_bytes(m, n) / sizeof(u32);
            DevBuf<float> d_scores;
            DevBuf<u32> d_lengths, d_peaks;
            DevBuf<int32_t> d_pos_b, d_pos_s;
            DevBuf<u32> d_blk_b, d_blk_s, d_scratch, d_err_b, d_err_s;
            HostBuf<int32_t> h_pos_b, h_pos_s;
            HostBuf<u32> h_blk_b, h_blk_s, h_err, h_lengths;
            if (!d_scores.alloc(mem, scores_count) || !d_lengths.alloc(mem, m) ||
                !d_peaks.alloc(mem, peaks_count) || !d_pos_b.alloc(mem, size_t(m) * idx513::kTopTokens) ||
                !d_pos_s.alloc(mem, size_t(m) * idx513::kTopTokens) ||
                !d_blk_b.alloc(mem, size_t(m) * idx513::kTopBlocks) ||
                !d_blk_s.alloc(mem, size_t(m) * idx513::kTopBlocks) ||
                !d_scratch.alloc(mem, scratch_words) || !d_err_b.alloc(mem, 1) ||
                !d_err_s.alloc(mem, 1) || !h_lengths.alloc(mem, m) ||
                !h_pos_b.alloc(mem, size_t(m) * idx513::kTopTokens) ||
                !h_pos_s.alloc(mem, size_t(m) * idx513::kTopTokens) ||
                !h_blk_b.alloc(mem, size_t(m) * idx513::kTopBlocks) ||
                !h_blk_s.alloc(mem, size_t(m) * idx513::kTopBlocks) || !h_err.alloc(mem, 2))
                return false;

            for (unsigned r = 0; r < m; ++r) h_lengths.data[r] = n;
            if (!h_lengths.copy_to(d_lengths.p, m)) return false;

            const u64 seed = (u64(n) << 32) ^ (u64(m) * 0x9e3779b97f4a7c15ull) ^ 0x513ull;
            if (!launch_fill(stream, d_scores.p, n, m, seed)) return false;
            if (!check_hip(idx513_gpu::launch_emit_peaks(stream, d_scores.p, n, d_lengths.p,
                                                         d_peaks.p, m),
                           "emit_peaks"))
                return false;
            if (!check_hip(hipMemsetAsync(d_err_b.p, 0, sizeof(u32), stream), "memset err_b") ||
                !check_hip(hipMemsetAsync(d_err_s.p, 0, sizeof(u32), stream), "memset err_s") ||
                !wait_stream(stream))
                return false;

            if (!check_hip(idx513_gpu::launch_baseline(stream, d_scores.p, n, d_lengths.p, d_peaks.p,
                                                       d_pos_b.p, d_blk_b.p, d_err_b.p, d_scratch.p,
                                                       m),
                           "baseline parity") ||
                !check_hip(idx513_gpu::launch_shortlist(stream, d_scores.p, n, d_lengths.p,
                                                        d_peaks.p, d_pos_s.p, d_blk_s.p, d_err_s.p,
                                                        m),
                           "shortlist parity") ||
                !wait_stream(stream))
                return false;
            if (!d_pos_b.copy_to(h_pos_b.data.data(), size_t(m) * idx513::kTopTokens) ||
                !d_pos_s.copy_to(h_pos_s.data.data(), size_t(m) * idx513::kTopTokens) ||
                !d_blk_b.copy_to(h_blk_b.data.data(), size_t(m) * idx513::kTopBlocks) ||
                !d_blk_s.copy_to(h_blk_s.data.data(), size_t(m) * idx513::kTopBlocks) ||
                !d_err_b.copy_to(&h_err.data[0], 1) || !d_err_s.copy_to(&h_err.data[1], 1))
                return false;
            if (h_err.data[0] != 0 || h_err.data[1] != 0) {
                std::fprintf(stderr, "PARITY FAIL N=%u M=%u: valid sweep rejected err_b=%u err_s=%u\n",
                             n, m, h_err.data[0], h_err.data[1]);
                return false;
            }
            const size_t row_tokens = idx513::kTopTokens;
            const size_t row_blocks = idx513::kTopBlocks;
            for (unsigned r = 0; r < m; ++r) {
                const int32_t *pb = h_pos_b.data.data() + size_t(r) * row_tokens;
                const int32_t *ps = h_pos_s.data.data() + size_t(r) * row_tokens;
                const u32 *bb = h_blk_b.data.data() + size_t(r) * row_blocks;
                const u32 *bs = h_blk_s.data.data() + size_t(r) * row_blocks;
                for (size_t i = 0; i < row_tokens; ++i) {
                    if (pb[i] != ps[i]) {
                        std::fprintf(stderr,
                                     "PARITY FAIL N=%u M=%u row=%u token[%zu] base=%d short=%d\n",
                                     n, m, r, i, pb[i], ps[i]);
                        return false;
                    }
                }
                for (size_t i = 0; i < row_blocks; ++i) {
                    if (bb[i] != bs[i]) {
                        std::fprintf(stderr,
                                     "PARITY FAIL N=%u M=%u row=%u block[%zu] base=%u short=%u\n",
                                     n, m, r, i, bb[i], bs[i]);
                        return false;
                    }
                }
                idx513::Result rb, rs;
                rb.positions.assign(pb, pb + row_tokens);
                rb.block_ids.assign(bb, bb + row_blocks);
                rb.error = h_err.data[0];
                rs.positions.assign(ps, ps + row_tokens);
                rs.block_ids.assign(bs, bs + row_blocks);
                rs.error = h_err.data[1];
                std::string why;
                if (!idx513::verify_format(rb, n, &why) || !idx513::verify_format(rs, n, &why)) {
                    std::fprintf(stderr, "PARITY FAIL N=%u M=%u row=%u format: %s\n", n, m, r,
                                 why.c_str());
                    return false;
                }
            }

            for (unsigned w = 0; w < opts.warmup; ++w) {
                if (!launch_flush(stream, d_flush.p, flush_words, d_sink.p) ||
                    !check_hip(idx513_gpu::launch_baseline(stream, d_scores.p, n, d_lengths.p,
                                                           d_peaks.p, d_pos_b.p, d_blk_b.p,
                                                           d_err_b.p, d_scratch.p, m),
                               "warmup baseline") ||
                    !launch_flush(stream, d_flush.p, flush_words, d_sink.p) ||
                    !check_hip(idx513_gpu::launch_shortlist(stream, d_scores.p, n, d_lengths.p,
                                                            d_peaks.p, d_pos_s.p, d_blk_s.p,
                                                            d_err_s.p, m),
                               "warmup shortlist") ||
                    !wait_stream(stream))
                    return false;
            }

            std::vector<float> times_b(opts.reps), times_s(opts.reps);
            for (unsigned rep = 0; rep < opts.reps; ++rep) {
                const bool base_first = (rep & 1u) == 0;
                auto run_base = [&]() {
                    return timed_call(true, stream, start, stop, d_flush, d_sink.p, flush_words,
                                      d_scores.p, n, d_lengths.p, d_peaks.p, d_pos_b.p, d_blk_b.p,
                                      d_err_b.p, d_scratch.p, d_pos_s.p, d_blk_s.p, d_err_s.p, m,
                                      times_b[rep]);
                };
                auto run_short = [&]() {
                    return timed_call(false, stream, start, stop, d_flush, d_sink.p, flush_words,
                                      d_scores.p, n, d_lengths.p, d_peaks.p, d_pos_b.p, d_blk_b.p,
                                      d_err_b.p, d_scratch.p, d_pos_s.p, d_blk_s.p, d_err_s.p, m,
                                      times_s[rep]);
                };
                if (base_first) {
                    if (!run_base() || !run_short()) return false;
                } else {
                    if (!run_short() || !run_base()) return false;
                }
            }

            const float med_b = median(times_b), med_s = median(times_s);
            const float sp = med_s > 0.0f ? med_b / med_s : 0.0f;
            std::printf(
                "N=%u M=%u baseline_ms=%.6f shortlist_ms=%.6f speedup=%.3f baseline_min=%.6f "
                "baseline_max=%.6f shortlist_min=%.6f shortlist_max=%.6f correct=1 peak_mib=%.3f\n",
                n, m, med_b, med_s, sp, min_value(times_b), max_value(times_b), min_value(times_s),
                max_value(times_s), static_cast<float>(mem.peak) / (1024.0f * 1024.0f));
            std::printf(
                "BENCH {\"n\":%u,\"m\":%u,\"reps\":%u,\"warmup\":%u,\"flush_mb\":%u,"
                "\"baseline_ms\":%.6f,\"shortlist_ms\":%.6f,\"speedup\":%.3f,"
                "\"baseline_min_ms\":%.6f,\"baseline_max_ms\":%.6f,"
                "\"shortlist_min_ms\":%.6f,\"shortlist_max_ms\":%.6f,"
                "\"peak_mib\":%.3f,\"correct\":true}\n",
                n, m, opts.reps, opts.warmup, opts.flush_mb, med_b, med_s, sp, min_value(times_b),
                max_value(times_b), min_value(times_s), max_value(times_s),
                static_cast<float>(mem.peak) / (1024.0f * 1024.0f));
        }
    }
    return true;
}

} // namespace idx513_bench

int main(int argc, char **argv) {
    using namespace idx513_bench;
    Options opts;
    if (!parse_options(argc, argv, opts)) {
        usage(argv[0]);
        return 2;
    }
    MemTracker mem;
    StreamGuard stream_guard;
    if (!stream_guard.create()) return 1;
    EventGuard start, stop;
    if (!start.create() || !stop.create()) return 1;

    if (!run_edge_suite(mem, stream_guard.stream)) {
        std::fprintf(stderr, "edge parity suite failed\n");
        return 1;
    }
    if (!run_sweep(opts, mem, stream_guard.stream, start, stop)) {
        std::fprintf(stderr, "sweep failed\n");
        return 1;
    }
    if (mem.peak >= kMemLimit) {
        std::fprintf(stderr, "peak tracked memory %zu bytes exceeds 300 MiB\n", mem.peak);
        return 1;
    }
    std::printf("PEAK_TRACKED_MIB=%.3f LIMIT_MIB=300.000 PASS\n",
                static_cast<float>(mem.peak) / (1024.0f * 1024.0f));
    return 0;
}
