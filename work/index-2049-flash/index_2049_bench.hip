// Standalone gfx1151 microbenchmark and bit-exact parity gate for Mistral 5
// Flash top-2048 selection (A37 eight-token blocks, 2049-block shortlist).
// Build (on the device/build host):
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG index_2049_bench.hip -lamdhip64 -o index_2049_bench
#include "index_2049_gfx1151.hip"
#include "index_2049_spec.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace idx2049_bench {

using idx2049_gpu::u32;
using u64 = uint64_t;

constexpr size_t kMemLimit = idx2049::kMemoryCapBytes;
constexpr unsigned kDefaultReps = 10;
constexpr unsigned kDefaultWarmup = 2;
constexpr unsigned kDefaultFlushMb = 64;
constexpr unsigned kMaxFlushMb = 128;

int g_parity_cases = 0;
int g_parity_failures = 0;

struct MemTracker {
    size_t cur = 0;
    size_t peak = 0;
    bool add(size_t bytes) {
        if (bytes >= kMemLimit || cur >= kMemLimit - bytes) {
            std::fprintf(stderr, "memory budget exceeded: current=%zu add=%zu limit=%zu\n", cur,
                         bytes, kMemLimit);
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
        const hipError_t e = hipMalloc(&raw, nbytes ? nbytes : 1);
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
            (void)hipFree(p);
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
};

struct EventGuard {
    hipEvent_t ev = nullptr;
    ~EventGuard() {
        if (ev) (void)hipEventDestroy(ev);
    }
    bool create() { return check_hip(hipEventCreate(&ev), "hipEventCreate"); }
};

struct StreamGuard {
    hipStream_t stream = nullptr;
    ~StreamGuard() {
        if (stream) (void)hipStreamDestroy(stream);
    }
    bool create() { return check_hip(hipStreamCreate(&stream), "hipStreamCreate"); }
};

__global__ __launch_bounds__(256) void bench_flush_kernel(const u32 *buf, size_t words, u32 *sink) {
    const u32 tid = threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    u32 acc = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + tid; i < words; i += stride)
        acc ^= buf[i] + static_cast<u32>(i);
    __shared__ u32 s[256];
    s[tid] = acc;
    __syncthreads();
    for (u32 off = 128; off; off >>= 1) {
        if (tid < off) s[tid] ^= s[tid + off];
        __syncthreads();
    }
    if (tid == 0) atomicXor(sink, s[0]);
}

bool launch_flush(hipStream_t stream, const u32 *buf, size_t words, u32 *sink) {
    bench_flush_kernel<<<dim3(1024), 256, 0, stream>>>(buf, words, sink);
    return check_hip(hipGetLastError(), "flush launch");
}

u32 combine_error(u32 a, u32 b) {
    if (a == idx2049::kInvalidArgument || b == idx2049::kInvalidArgument)
        return idx2049::kInvalidArgument;
    if (a == idx2049::kNonfinite || b == idx2049::kNonfinite) return idx2049::kNonfinite;
    return idx2049::kOk;
}

bool parity_case(const std::string &label, unsigned n, unsigned m, MemTracker &mem,
                 hipStream_t stream, const HostBuf<float> &h_scores,
                 const HostBuf<u32> &h_lengths, bool verbose = true) {
    ++g_parity_cases;
    const unsigned blocks = idx2049::block_count(n);
    const size_t rows_k = size_t(m) * idx2049::kTopK;

    DevBuf<float> d_scores, d_out_scores;
    DevBuf<u32> d_lengths, d_block_max, d_out_idx, d_scratch, d_err;
    HostBuf<u32> h_block_max;
    HostBuf<float> h_os_full, h_os_short, h_os_e2e;
    HostBuf<u32> h_oi_full, h_oi_short, h_oi_e2e;

    if (!d_scores.alloc(mem, size_t(m) * n) || !d_lengths.alloc(mem, m) ||
        !d_block_max.alloc(mem, size_t(m) * blocks) ||
        !d_out_scores.alloc(mem, rows_k) || !d_out_idx.alloc(mem, rows_k) ||
        !d_scratch.alloc(mem, idx2049::baseline_scratch_words(n)) || !d_err.alloc(mem, 1) ||
        !h_block_max.alloc(mem, size_t(m) * blocks) ||
        !h_os_full.alloc(mem, rows_k) || !h_oi_full.alloc(mem, rows_k) ||
        !h_os_short.alloc(mem, rows_k) || !h_oi_short.alloc(mem, rows_k) ||
        !h_os_e2e.alloc(mem, rows_k) || !h_oi_e2e.alloc(mem, rows_k))
        return false;
    if (!d_scores.copy_from(h_scores.data.data(), size_t(m) * n) ||
        !d_lengths.copy_from(h_lengths.data.data(), m))
        return false;

    auto reset_err = [&]() {
        return check_hip(hipMemsetAsync(d_err.p, 0, sizeof(u32), stream), "memset err");
    };
    auto wait_stream = [&]() {
        return check_hip(hipStreamSynchronize(stream), "stream synchronize");
    };
    u32 e_extract = 0, e_full = 0, e_short = 0, e_e2e = 0;

    if (!reset_err() ||
        !check_hip(idx2049_gpu::launch_block_max_extract(stream, d_scores.p, n, d_lengths.p,
                                                         d_block_max.p, d_err.p, m),
                   "block_max_extract") ||
        !wait_stream() || !d_block_max.copy_to(h_block_max.data.data(), size_t(m) * blocks) ||
        !d_err.copy_to(&e_extract, 1))
        return false;

    if (!reset_err() ||
        !check_hip(idx2049_gpu::launch_select_2048_full(stream, d_scores.p, n, d_lengths.p,
                                                        d_out_scores.p, d_out_idx.p, d_err.p,
                                                        d_scratch.p, m),
                   "select_2048_full") ||
        !wait_stream() || !d_out_scores.copy_to(h_os_full.data.data(), rows_k) ||
        !d_out_idx.copy_to(h_oi_full.data.data(), rows_k) || !d_err.copy_to(&e_full, 1))
        return false;

    if (!reset_err() ||
        !check_hip(idx2049_gpu::launch_select_2048_shortlist(stream, d_scores.p, n, d_lengths.p,
                                                             d_block_max.p, d_out_scores.p,
                                                             d_out_idx.p, d_err.p, m),
                   "select_2048_shortlist") ||
        !wait_stream() || !d_out_scores.copy_to(h_os_short.data.data(), rows_k) ||
        !d_out_idx.copy_to(h_oi_short.data.data(), rows_k) || !d_err.copy_to(&e_short, 1))
        return false;

    if (!reset_err() ||
        !check_hip(idx2049_gpu::launch_select_2048_e2e(stream, d_scores.p, n, d_lengths.p,
                                                       d_block_max.p, d_out_scores.p, d_out_idx.p,
                                                       d_err.p, m),
                   "select_2048_e2e") ||
        !wait_stream() || !d_out_scores.copy_to(h_os_e2e.data.data(), rows_k) ||
        !d_out_idx.copy_to(h_oi_e2e.data.data(), rows_k) || !d_err.copy_to(&e_e2e, 1))
        return false;

    const size_t ref_bytes = idx2049::reference_scratch_bytes(n);
    if (!mem.add(ref_bytes)) return false;
    bool ok = true;
    u32 want_err = idx2049::kOk;
    for (unsigned r = 0; r < m && ok; ++r) {
        const float *row = h_scores.data.data() + size_t(r) * n;
        const u32 len = h_lengths.data[r];
        std::vector<u32> host_bm = idx2049::emitted_block_max(row, n, len);
        const u32 *got_bm = h_block_max.data.data() + size_t(r) * blocks;
        for (unsigned i = 0; i < blocks; ++i) {
            if (got_bm[i] != host_bm[i]) {
                std::fprintf(stderr, "PARITY FAIL %s row=%u block_max[%u] got=%u want=%u\n",
                             label.c_str(), r, i, got_bm[i], host_bm[i]);
                ok = false;
                break;
            }
        }
        if (!ok) break;

        const idx2049::RowResult exp_full = idx2049::select_2048_full(row, n, len);
        const idx2049::RowResult exp_short =
            idx2049::select_2048_shortlist(row, n, len, host_bm.data());
        std::string why;
        if (!idx2049::exact_equal(exp_full, exp_short, &why)) {
            std::fprintf(stderr, "PARITY FAIL %s row=%u host ref: %s\n", label.c_str(), r,
                         why.c_str());
            ok = false;
            break;
        }
        if (!idx2049::verify_format(exp_full, row, n, len, &why) ||
            !idx2049::verify_format(exp_short, row, n, len, &why)) {
            std::fprintf(stderr, "PARITY FAIL %s row=%u host format: %s\n", label.c_str(), r,
                         why.c_str());
            ok = false;
            break;
        }
        want_err = combine_error(want_err, exp_full.error);

        const size_t base = size_t(r) * idx2049::kTopK;
        auto check_one = [&](const char *mode, const HostBuf<float> &os,
                             const HostBuf<u32> &oi) -> bool {
            for (unsigned i = 0; i < idx2049::kTopK; ++i) {
                const u32 got_bits = idx2049::bits(os.data[base + i]);
                if (got_bits != exp_full.scores_bits[i] ||
                    oi.data[base + i] != exp_full.indices[i]) {
                    std::fprintf(
                        stderr,
                        "PARITY FAIL %s row=%u mode=%s slot=%u got=(0x%08x,%u) want=(0x%08x,%u) "
                        "n=%u len=%u\n",
                        label.c_str(), r, mode, i, got_bits, oi.data[base + i],
                        exp_full.scores_bits[i], exp_full.indices[i], n, len);
                    return false;
                }
            }
            return true;
        };
        if (!check_one("full", h_os_full, h_oi_full) ||
            !check_one("shortlist", h_os_short, h_oi_short) ||
            !check_one("e2e", h_os_e2e, h_oi_e2e)) {
            ok = false;
            break;
        }
    }
    mem.sub(ref_bytes);
    if (!ok) {
        ++g_parity_failures;
        return false;
    }
    if (e_extract != want_err || e_full != want_err || e_short != want_err ||
        e_e2e != want_err) {
        std::fprintf(stderr,
                     "PARITY FAIL %s errors: extract=%u full=%u shortlist=%u e2e=%u want=%u\n",
                     label.c_str(), e_extract, e_full, e_short, e_e2e, want_err);
        ++g_parity_failures;
        return false;
    }
    if (verbose)
        std::printf("PARITY %-34s n=%u m=%u error=%u ok\n", label.c_str(), n, m, want_err);
    return true;
}

template <class Fill>
bool parity_single_row(const char *label, unsigned n, unsigned len, MemTracker &mem,
                       hipStream_t stream, Fill fill) {
    HostBuf<float> h_scores;
    HostBuf<u32> h_lengths;
    if (!h_scores.alloc(mem, n) || !h_lengths.alloc(mem, 1)) return false;
    fill(h_scores.data);
    h_lengths.data[0] = len;
    return parity_case(label, n, 1, mem, stream, h_scores, h_lengths);
}

bool parity_mixed_multi(const std::string &label, unsigned n, unsigned m, MemTracker &mem,
                        hipStream_t stream, u64 seed) {
    HostBuf<float> h_scores;
    HostBuf<u32> h_lengths;
    if (!h_scores.alloc(mem, size_t(m) * n) || !h_lengths.alloc(mem, m)) return false;
    for (unsigned r = 0; r < m; ++r) {
        idx2049::fill_mixed_finite_row(h_scores.data.data() + size_t(r) * n, n, seed + r);
        h_lengths.data[r] = n;
    }
    return parity_case(label, n, m, mem, stream, h_scores, h_lengths);
}

bool run_edge_suite(MemTracker &mem, hipStream_t stream) {
    const unsigned lens[] = {2048u, 2049u, 4097u, 65536u, 131072u, 262144u, 409600u, 409647u};
    const unsigned ms[] = {1u, 4u, 9u};
    for (unsigned n : lens) {
        const u64 seed = 0x2049ull ^ (u64(n) << 32) ^ 0x9e3779b97f4a7c15ull;
        for (unsigned m : ms) {
            const std::string label =
                "mixed_n" + std::to_string(n) + "_m" + std::to_string(m);
            if (!parity_mixed_multi(label, n, m, mem, stream, seed + m)) return false;
        }
    }

    const unsigned n = 409647u;
    using Vec = std::vector<float>;
    if (!parity_single_row("tail_zero_signs", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_zero_signs(x); }))
        return false;
    if (!parity_single_row("tail_neg_inf", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_neg_inf(x); }))
        return false;
    if (!parity_single_row("tail_all_equal", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_all_equal(x, 1.25f); }))
        return false;
    if (!parity_single_row("tail_ties", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_ties(x, 0x2222u); }))
        return false;
    if (!parity_single_row("tail_high_distinct_blocks", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_high_distinct_blocks(x); }))
        return false;
    if (!parity_single_row("tail_block_peak_ties", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_block_peak_ties(x); }))
        return false;
    if (!parity_single_row("tail_threshold_tie", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_threshold_tie(x); }))
        return false;
    if (!parity_single_row("tail_threshold_tie_partial", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_threshold_tie_partial(x); }))
        return false;
    if (!parity_single_row("tail_single_spike_per_block", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_single_spike_per_block(x); }))
        return false;
    if (!parity_single_row("tail_reverse_sorted", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_reverse_sorted(x); }))
        return false;
    if (!parity_single_row("tail_random_finite", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_random_finite(x, 0x3333u); }))
        return false;
    if (!parity_single_row("tail_skewed", n, n, mem, stream,
                           [](Vec &x) { idx2049::fill_skewed(x); }))
        return false;
    if (!parity_single_row("tail_pin_tail_high", n, n, mem, stream, [n](Vec &x) {
            idx2049::fill_neg_inf(x);
            x[n - 3] = 5.0f;
            x[n - 2] = 6.0f;
            x[n - 1] = 7.0f;
        }))
        return false;

    if (!parity_single_row("tail_pos_inf", n, n, mem, stream, [n](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x3334u);
            idx2049::set_special(x, n / 3, idx2049::kPosInf);
        }))
        return false;
    if (!parity_single_row("tail_quiet_nan", n, n, mem, stream, [n](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x3335u);
            idx2049::set_special(x, n / 5, idx2049::kQuietNaN);
        }))
        return false;
    if (!parity_single_row("tail_signaling_nan_pin", n, n, mem, stream, [n](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x3336u);
            idx2049::set_special(x, n - 2, idx2049::kSignalingNaN);
        }))
        return false;
    if (!parity_single_row("tail_neg_signaling_nan", n, n, mem, stream, [n](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x3337u);
            idx2049::set_special(x, n / 7, idx2049::kNegSignalingNaN);
        }))
        return false;
    if (!parity_single_row("tail_nan_beyond_len", n, 409303u, mem, stream, [n](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x3338u);
            const unsigned short_len = 409303u;
            idx2049::set_special(x, short_len + 11, idx2049::kQuietNaN);
            idx2049::set_special(x, n - 1, idx2049::kPosInf);
        }))
        return false;
    if (!parity_single_row("tail_neg_snan_inside_len", n, 409303u, mem, stream, [n](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x3339u);
            const unsigned short_len = 409303u;
            idx2049::set_special(x, short_len - 1, idx2049::kNegSignalingNaN);
        }))
        return false;
    if (!parity_single_row("tail_len_gt_n", n, n + 5, mem, stream,
                           [](Vec &x) { idx2049::fill_mixed_finite(x, 0x333au); }))
        return false;
    if (!parity_single_row("tail_len_gt_n_with_nan", n, n + 5, mem, stream, [](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x333bu);
            idx2049::set_special(x, 0, idx2049::kPosInf);
        }))
        return false;
    if (!parity_single_row("tail_zero_len_with_nan", n, 0u, mem, stream, [](Vec &x) {
            idx2049::fill_mixed_finite(x, 0x333cu);
            idx2049::set_special(x, 0, idx2049::kQuietNaN);
        }))
        return false;
    return true;
}

struct Options {
    std::vector<unsigned> ns{409600u, 409647u};
    std::vector<unsigned> ms{1u, 4u, 9u};
    unsigned reps = kDefaultReps;
    unsigned warmup = kDefaultWarmup;
    unsigned flush_mb = kDefaultFlushMb;
};

void usage(const char *prog) {
    std::printf(
        "Usage: %s [--n 409600,409647] [--m 1,4,9]\n"
        "          [--reps 10] [--warmup 2] [--flush-mb 64]\n"
        "Defaults: Flash shapes 409600 and 409647, rows 1/4/9, reps 10, warmup 2,\n"
        "flush 64 MiB (capped at %u MiB), tracked GPU+host memory cap %zu MiB.\n",
        prog, kMaxFlushMb, idx2049::kMemoryCapBytes / (1024u * 1024u));
}

bool parse_list(const char *text, std::vector<unsigned> &out, unsigned max_value) {
    out.clear();
    if (!text || !*text) return false;
    const char *p = text;
    while (*p) {
        char *end = nullptr;
        const unsigned long v = std::strtoul(p, &end, 10);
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
    const unsigned long v = std::strtoul(text, &end, 10);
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
            if (!parse_list(val, opts.ns, idx2049::kContextMax)) {
                std::fprintf(stderr, "bad --n list\n");
                return false;
            }
        } else if (arg == "--m") {
            if (!parse_list(val, opts.ms, 65535u)) {
                std::fprintf(stderr, "bad --m list\n");
                return false;
            }
        } else if (arg == "--reps") {
            if (!parse_u32(val, opts.reps, 10000u) || opts.reps == 0) {
                std::fprintf(stderr, "bad --reps\n");
                return false;
            }
        } else if (arg == "--warmup") {
            if (!parse_u32(val, opts.warmup, 10000u)) {
                std::fprintf(stderr, "bad --warmup\n");
                return false;
            }
        } else if (arg == "--flush-mb") {
            unsigned v = 0;
            if (!parse_u32(val, v, 1000000u)) {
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
    if (!n) return 0.0f;
    if (n & 1u) return v[n / 2];
    return 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

float min_value(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::min_element(v.begin(), v.end());
}

float max_value(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::max_element(v.begin(), v.end());
}

bool run_sweep(const Options &opts, MemTracker &mem, hipStream_t stream, EventGuard &start,
               EventGuard &stop) {
    const size_t flush_bytes = size_t(opts.flush_mb) * 1024 * 1024;
    const size_t flush_words = flush_bytes / sizeof(u32);
    DevBuf<u32> d_flush, d_sink;
    if (flush_words) {
        if (!d_flush.alloc(mem, flush_words) || !d_sink.alloc(mem, 1)) return false;
        if (!check_hip(hipMemsetAsync(d_flush.p, 0, flush_bytes, stream), "flush memset") ||
            !check_hip(hipMemsetAsync(d_sink.p, 0, sizeof(u32), stream), "sink memset") ||
            !check_hip(hipStreamSynchronize(stream), "flush sync"))
            return false;
    }

    std::printf("n,m,reps,warmup,flush_mb,full_ms,shortlist_ms,e2e_ms,block_max_ms,"
                "speedup_shortlist,speedup_e2e,full_min_ms,full_max_ms,shortlist_min_ms,"
                "shortlist_max_ms,e2e_min_ms,e2e_max_ms,block_max_min_ms,block_max_max_ms,"
                "peak_mib,correct\n");

    enum Mode { kFull = 0, kShortlist = 1, kE2e = 2, kBlockMax = 3, kModes = 4 };
    for (unsigned n : opts.ns) {
        for (unsigned m : opts.ms) {
            HostBuf<float> h_scores;
            HostBuf<u32> h_lengths;
            if (!h_scores.alloc(mem, size_t(m) * n) || !h_lengths.alloc(mem, m)) return false;
            const u64 seed = 0x2049ull ^ (u64(n) << 32) ^ (u64(m) * 0x9e3779b97f4a7c15ull);
            for (unsigned r = 0; r < m; ++r) {
                idx2049::fill_mixed_finite_row(h_scores.data.data() + size_t(r) * n, n, seed + r);
                h_lengths.data[r] = n;
            }
            const std::string label =
                "sweep_n" + std::to_string(n) + "_m" + std::to_string(m);
            if (!parity_case(label, n, m, mem, stream, h_scores, h_lengths, false)) return false;

            const unsigned blocks = idx2049::block_count(n);
            const size_t rows_k = size_t(m) * idx2049::kTopK;
            DevBuf<float> d_scores, d_out_scores;
            DevBuf<u32> d_lengths, d_block_max, d_out_idx, d_scratch, d_err;
            if (!d_scores.alloc(mem, size_t(m) * n) || !d_lengths.alloc(mem, m) ||
                !d_block_max.alloc(mem, size_t(m) * blocks) ||
                !d_out_scores.alloc(mem, rows_k) || !d_out_idx.alloc(mem, rows_k) ||
                !d_scratch.alloc(mem, idx2049::baseline_scratch_words(n)) ||
                !d_err.alloc(mem, 1))
                return false;
            if (!d_scores.copy_from(h_scores.data.data(), size_t(m) * n) ||
                !d_lengths.copy_from(h_lengths.data.data(), m))
                return false;
            if (!check_hip(hipMemsetAsync(d_err.p, 0, sizeof(u32), stream), "precompute err") ||
                !check_hip(idx2049_gpu::launch_block_max_extract(stream, d_scores.p, n,
                                                                 d_lengths.p, d_block_max.p,
                                                                 d_err.p, m),
                           "precompute block_max") ||
                !check_hip(hipStreamSynchronize(stream), "precompute sync"))
                return false;

            auto launch_mode = [&](Mode mode) -> hipError_t {
                switch (mode) {
                case kFull:
                    return idx2049_gpu::launch_select_2048_full(
                        stream, d_scores.p, n, d_lengths.p, d_out_scores.p, d_out_idx.p,
                        d_err.p, d_scratch.p, m);
                case kShortlist:
                    return idx2049_gpu::launch_select_2048_shortlist(
                        stream, d_scores.p, n, d_lengths.p, d_block_max.p, d_out_scores.p,
                        d_out_idx.p, d_err.p, m);
                case kE2e:
                    return idx2049_gpu::launch_select_2048_e2e(
                        stream, d_scores.p, n, d_lengths.p, d_block_max.p, d_out_scores.p,
                        d_out_idx.p, d_err.p, m);
                case kBlockMax:
                    return idx2049_gpu::launch_block_max_extract(
                        stream, d_scores.p, n, d_lengths.p, d_block_max.p, d_err.p, m);
                }
                return hipErrorInvalidValue;
            };

            auto timed_mode = [&](Mode mode, float &ms) -> bool {
                if (flush_words &&
                    !launch_flush(stream, d_flush.p, flush_words, d_sink.p))
                    return false;
                if (!check_hip(hipEventRecord(start.ev, stream), "event start record"))
                    return false;
                if (!check_hip(launch_mode(mode), "mode launch")) return false;
                if (!check_hip(hipEventRecord(stop.ev, stream), "event stop record"))
                    return false;
                if (!check_hip(hipEventSynchronize(stop.ev), "event sync")) return false;
                return check_hip(hipEventElapsedTime(&ms, start.ev, stop.ev), "event elapsed");
            };

            for (unsigned w = 0; w < opts.warmup; ++w) {
                for (int mi = 0; mi < kModes; ++mi) {
                    float dummy = 0.0f;
                    if (!timed_mode(static_cast<Mode>(mi), dummy)) return false;
                }
            }

            std::vector<float> times[kModes];
            for (int i = 0; i < kModes; ++i) times[i].assign(opts.reps, 0.0f);
            for (unsigned rep = 0; rep < opts.reps; ++rep) {
                for (int mi = 0; mi < kModes; ++mi) {
                    const int mode = (mi + static_cast<int>(rep)) % kModes;
                    if (!timed_mode(static_cast<Mode>(mode), times[mode][rep])) return false;
                }
            }

            const float med_full = median(times[kFull]);
            const float med_short = median(times[kShortlist]);
            const float med_e2e = median(times[kE2e]);
            const float med_bm = median(times[kBlockMax]);
            const float speed_short = med_short > 0.0f ? med_full / med_short : 0.0f;
            const float speed_e2e = med_e2e > 0.0f ? med_full / med_e2e : 0.0f;
            std::printf(
                "%u,%u,%u,%u,%u,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                "%.6f,%.6f,%.3f,1\n",
                n, m, opts.reps, opts.warmup, opts.flush_mb, med_full, med_short, med_e2e, med_bm,
                speed_short, speed_e2e, min_value(times[kFull]), max_value(times[kFull]),
                min_value(times[kShortlist]), max_value(times[kShortlist]), min_value(times[kE2e]),
                max_value(times[kE2e]), min_value(times[kBlockMax]), max_value(times[kBlockMax]),
                static_cast<float>(mem.peak) / (1024.0f * 1024.0f));
        }
    }
    return true;
}

} // namespace idx2049_bench

int main(int argc, char **argv) {
    using namespace idx2049_bench;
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
    if (g_parity_failures != 0) {
        std::fprintf(stderr, "parity failures=%d cases=%d\n", g_parity_failures, g_parity_cases);
        return 1;
    }
    if (!run_sweep(opts, mem, stream_guard.stream, start, stop)) {
        std::fprintf(stderr, "sweep failed\n");
        return 1;
    }
    if (g_parity_failures != 0 || mem.peak >= kMemLimit) {
        std::fprintf(stderr, "post-check failed: parity_failures=%d peak=%zu limit=%zu\n",
                     g_parity_failures, mem.peak, kMemLimit);
        return 1;
    }
    std::printf("SUMMARY parity_cases=%d parity_failures=%d peak_mib=%.3f limit_mib=%.3f PASS\n",
                g_parity_cases, g_parity_failures,
                static_cast<float>(mem.peak) / (1024.0f * 1024.0f),
                static_cast<float>(kMemLimit) / (1024.0f * 1024.0f));
    return 0;
}
