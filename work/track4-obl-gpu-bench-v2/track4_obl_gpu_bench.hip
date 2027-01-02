// Standalone gfx1151 microbenchmark and parity gate for Track 4 Stage-1:
// Arm A (replicated contiguous G) vs Arm B (single-owner paged G, 256-tok pages, B=8)
// plus GPU sharded_softmax_prob (V=131072 across 3 ranks, FP32 & BF16) + 288 B SoA verifier.
// Cross-compile on build host (never run on cluster nodes):
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -Wall -Wextra -Werror -ffp-contract=off -DNDEBUG track4_obl_gpu_bench.hip -lamdhip64 -o track4_obl_gpu_bench
#include "track4_obl_gpu_gfx1151.hip"
#include "track4_obl_gpu_spec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace halomesh::track4_gpu_bench {

using namespace halomesh::track4_gpu;

constexpr unsigned kDefaultReps = 10u;
constexpr unsigned kDefaultWarmup = 2u;
constexpr unsigned kDefaultFlushMb = 64u;
constexpr unsigned kMaxFlushMb = 128u;
constexpr float kDefaultTemp = 0.6f;
// Pre-decided FP32 tolerance against double-precision std::exp oracle at V=131072.
constexpr float kSoftmaxMaxAbsVsF64 = 1e-5f;

int g_parity_cases = 0;
int g_parity_failures = 0;
uint32_t g_max_ulp_vs_cpu_f32 = 0u;
float g_max_abs_vs_cpu_f32 = 0.0f;
double g_max_abs_vs_f64 = 0.0;

struct MemTracker {
    size_t cur = 0;
    size_t peak = 0;
    bool add(size_t bytes) {
        if (bytes >= kMemoryCapBytes || cur >= kMemoryCapBytes - bytes) {
            std::fprintf(stderr, "memory budget exceeded: cur=%zu add=%zu limit=%zu\n", cur, bytes,
                         kMemoryCapBytes);
            return false;
        }
        cur += bytes;
        if (cur > peak) peak = cur;
        return true;
    }
    void sub(size_t bytes) {
        if (bytes > cur) {
            std::fprintf(stderr, "internal memory tracker underflow\n");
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
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) return false;
        const size_t nbytes = count * sizeof(T);
        if (!tr.add(nbytes)) return false;
        void *raw = nullptr;
        const hipError_t e = hipMalloc(&raw, nbytes ? nbytes : 1u);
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
        if (tracker) {
            tracker->sub(bytes);
            bytes = 0;
            tracker = nullptr;
        }
    }
    bool copy_from(const T *src, size_t count) const {
        if (!p || count == 0u) return true;
        return check_hip(hipMemcpy(p, src, count * sizeof(T), hipMemcpyHostToDevice), "H2D copy");
    }
    bool copy_to(T *dst, size_t count) const {
        if (!p || count == 0u) return true;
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
        if (count > std::numeric_limits<size_t>::max() / sizeof(T)) return false;
        const size_t req = count * sizeof(T);
        if (!tr.add(req)) return false;
        data.assign(count, T{});
        bytes = req;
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

struct MemReservation {
    MemTracker *tracker = nullptr;
    size_t bytes = 0;
    MemReservation() = default;
    MemReservation(const MemReservation &) = delete;
    MemReservation &operator=(const MemReservation &) = delete;
    ~MemReservation() { release(); }
    bool reserve(MemTracker &tr, size_t nbytes) {
        release();
        if (!tr.add(nbytes)) return false;
        tracker = &tr;
        bytes = nbytes;
        return true;
    }
    void release() {
        if (tracker) {
            tracker->sub(bytes);
            tracker = nullptr;
            bytes = 0;
        }
    }
};

bool build_tracked_paged_pool(const float *contig, u32 num_streams, u32 seq_len,
                              const halomesh::track4::PlacementRatio &ratio, bool shuffle_handles,
                              u32 seed, MemTracker &mem, MemReservation &res, PagedPoolHost &out,
                              float tail_poison = t4_bits_f32(kQuietNaNBits)) {
    if (!contig || num_streams == 0u || num_streams > kMaxStreams || seq_len == 0u ||
        seq_len > kContextMax || !ratio.valid()) {
        return false;
    }
    if (!res.reserve(mem, paged_pool_host_bytes(num_streams, seq_len))) return false;
    if (build_paged_pool_from_contig(contig, num_streams, seq_len, ratio, shuffle_handles, seed,
                                     out, tail_poison) != kGStatusOk) {
        res.release();
        return false;
    }
    return true;
}

struct StreamGuard {
    hipStream_t stream = nullptr;
    ~StreamGuard() {
        if (stream) (void)hipStreamDestroy(stream);
    }
    bool create() { return check_hip(hipStreamCreate(&stream), "hipStreamCreate"); }
};

struct EventGuard {
    hipEvent_t ev = nullptr;
    ~EventGuard() {
        if (ev) (void)hipEventDestroy(ev);
    }
    bool create() { return check_hip(hipEventCreate(&ev), "hipEventCreate"); }
};

__global__ __launch_bounds__(256) void bench_flush_kernel(const u32 *buf, size_t words, u32 *sink) {
    const u32 tid = threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    u32 acc = 0u;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + tid; i < words; i += stride) {
        acc ^= buf[i] + static_cast<u32>(i);
    }
    __shared__ u32 s[256];
    s[tid] = acc;
    sync_lds();
    for (u32 off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) s[tid] ^= s[tid + off];
        sync_lds();
    }
    if (tid == 0u) atomicXor(sink, s[0]);
}

bool launch_flush(hipStream_t stream, const u32 *buf, size_t words, u32 *sink) {
    bench_flush_kernel<<<dim3(1024u), 256u, 0, stream>>>(buf, words, sink);
    return check_hip(hipGetLastError(), "flush launch");
}

bool poison_buf(hipStream_t stream, void *ptr, size_t nbytes, const char *what) {
    if (nbytes == 0u) return true;
    return check_hip(hipMemsetAsync(ptr, kBenchPoisonByte, nbytes, stream), what);
}

bool reset_err_word(hipStream_t stream, u32 *d_err) {
    return check_hip(hipMemsetAsync(d_err, 0, sizeof(u32), stream), "reset d_err");
}

float median_f32(std::vector<float> v) {
    if (v.empty()) return 0.0f;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5f * (v[n / 2u - 1u] + v[n / 2u]);
}

float min_f32(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::min_element(v.begin(), v.end());
}

float max_f32(const std::vector<float> &v) {
    return v.empty() ? 0.0f : *std::max_element(v.begin(), v.end());
}

struct Options {
    unsigned reps = kDefaultReps;
    unsigned warmup = kDefaultWarmup;
    unsigned flush_mb = kDefaultFlushMb;
};

void usage(const char *prog) {
    std::printf("Usage: %s [--reps N] [--warmup W] [--flush-mb F]\n"
                "Defaults: reps=%u warmup=%u flush-mb=%u (max %u MiB), budget=%zu MiB\n",
                prog, kDefaultReps, kDefaultWarmup, kDefaultFlushMb, kMaxFlushMb,
                kMemoryCapBytes / (1024u * 1024u));
}

bool parse_u32_arg(const char *text, unsigned &out, unsigned max_value) {
    if (!text || !*text || text[0] == '-') return false;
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
        if (arg == "--reps") {
            if (!parse_u32_arg(val, opts.reps, 10000u) || opts.reps == 0u) {
                std::fprintf(stderr, "invalid --reps: %s\n", val);
                return false;
            }
        } else if (arg == "--warmup") {
            if (!parse_u32_arg(val, opts.warmup, 10000u)) {
                std::fprintf(stderr, "invalid --warmup: %s\n", val);
                return false;
            }
        } else if (arg == "--flush-mb") {
            unsigned v = 0u;
            if (!parse_u32_arg(val, v, 1000000u)) {
                std::fprintf(stderr, "invalid --flush-mb: %s\n", val);
                return false;
            }
            if (v > kMaxFlushMb) {
                std::fprintf(stderr, "flush-mb %u capped to %u\n", v, kMaxFlushMb);
                v = kMaxFlushMb;
            }
            opts.flush_mb = v;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part 1: G block-max parity (Arm A contiguous vs Arm B single-owner paged).

bool check_g_parity_case(const char *label, u32 num_streams, u32 seq_len,
                         const halomesh::track4::PlacementRatio &ratio, bool shuffle_handles,
                         u32 want_err, bool check_shortlist, const std::vector<float> &h_scores,
                         PagedPoolHost &paged, MemTracker &mem, hipStream_t stream) {
    ++g_parity_cases;
    const u32 num_pages = static_cast<u32>(page_count_for(seq_len));
    const u32 total_blocks = static_cast<u32>(block_count_for(seq_len));
    const size_t total_logical = size_t(num_streams) * num_pages;

    DevBuf<float> d_contig;
    DevBuf<GBlockPeak> d_contig_peaks;
    DevBuf<u32> d_handles, d_out_slots, d_err;
    DevBuf<u8> d_owners;
    std::array<DevBuf<float>, kWorldSize> d_pools;
    std::array<DevBuf<GBlockPeak>, kWorldSize> d_paged_peaks;
    HostBuf<GBlockPeak> h_contig_peaks;
    std::array<HostBuf<GBlockPeak>, kWorldSize> h_paged_peaks;

    if (!d_contig.alloc(mem, h_scores.size()) ||
        !d_contig_peaks.alloc(mem, size_t(num_streams) * total_blocks) ||
        !d_handles.alloc(mem, total_logical) || !d_owners.alloc(mem, total_logical) ||
        !d_out_slots.alloc(mem, total_logical) || !d_err.alloc(mem, 1u) ||
        !h_contig_peaks.alloc(mem, size_t(num_streams) * total_blocks)) {
        ++g_parity_failures;
        return false;
    }
    for (u32 r = 0u; r < kWorldSize; ++r) {
        if (!d_pools[r].alloc(mem, paged.pools[r].size()) ||
            !d_paged_peaks[r].alloc(mem, size_t(paged.out_pages[r]) * kBlocksPerPage) ||
            !h_paged_peaks[r].alloc(mem, size_t(paged.out_pages[r]) * kBlocksPerPage)) {
            ++g_parity_failures;
            return false;
        }
    }

    if (!d_contig.copy_from(h_scores.data(), h_scores.size()) ||
        !d_handles.copy_from(paged.page_handles.data(), total_logical) ||
        !d_owners.copy_from(paged.page_owners.data(), total_logical) ||
        !d_out_slots.copy_from(paged.out_page_slots.data(), total_logical)) {
        ++g_parity_failures;
        return false;
    }
    for (u32 r = 0u; r < kWorldSize; ++r) {
        if (!d_pools[r].copy_from(paged.pools[r].data(), paged.pools[r].size())) {
            ++g_parity_failures;
            return false;
        }
    }

    // Run Arm A with 0xA5 poison.
    u32 err_a = kGStatusInvalid;
    if (!reset_err_word(stream, d_err.p) ||
        !poison_buf(stream, d_contig_peaks.p, d_contig_peaks.bytes, "poison contig peaks") ||
        !check_hip(launch_g_contig_block_max(stream, d_contig.p, num_streams, seq_len,
                                             d_contig_peaks.p, d_err.p),
                   "launch_g_contig_block_max") ||
        !check_hip(hipStreamSynchronize(stream), "sync arm A") ||
        !d_contig_peaks.copy_to(h_contig_peaks.data.data(), h_contig_peaks.data.size()) ||
        !d_err.copy_to(&err_a, 1u)) {
        ++g_parity_failures;
        return false;
    }

    // Run Arm B across all 3 ranks with 0xA5 poison.
    std::array<u32, kWorldSize> err_b{kGStatusOk, kGStatusOk, kGStatusOk};
    for (u32 r = 0u; r < kWorldSize; ++r) {
        if (!reset_err_word(stream, d_err.p) ||
            !poison_buf(stream, d_paged_peaks[r].p, d_paged_peaks[r].bytes, "poison paged peaks") ||
            !check_hip(launch_g_paged_block_max(stream, d_pools[r].p, paged.pool_pages[r],
                                                d_handles.p, d_owners.p, d_out_slots.p, num_streams,
                                                seq_len, r, paged.out_pages[r], d_paged_peaks[r].p,
                                                d_err.p),
                       "launch_g_paged_block_max") ||
            !check_hip(hipStreamSynchronize(stream), "sync arm B") ||
            !d_paged_peaks[r].copy_to(h_paged_peaks[r].data.data(),
                                      h_paged_peaks[r].data.size()) ||
            !d_err.copy_to(&err_b[r], 1u)) {
            ++g_parity_failures;
            return false;
        }
    }

    u32 merged_err_b = kGStatusOk;
    for (u32 r = 0u; r < kWorldSize; ++r) {
        merged_err_b = merge_err_status(merged_err_b, err_b[r]);
    }

    if (want_err == kGStatusInvalid) {
        if (merged_err_b != kGStatusInvalid) {
            std::fprintf(stderr, "PARITY FAIL %s expected Invalid(1) got %u\n", label,
                         merged_err_b);
            ++g_parity_failures;
            return false;
        }
        std::printf("PARITY %-38s S=%u L=%u ratio=%s shuf=%d err=%u ok\n", label, num_streams,
                    seq_len, ratio.name, shuffle_handles ? 1 : 0, merged_err_b);
        return true;
    }

    if (err_a != want_err || merged_err_b != want_err) {
        std::fprintf(stderr, "PARITY FAIL %s err_a=%u err_b=%u want=%u\n", label, err_a,
                     merged_err_b, want_err);
        ++g_parity_failures;
        return false;
    }

    // Verify Arm B matches Arm A bit-for-bit on owned blocks and leaves partial-tail slots 0xA5.
    for (u32 s = 0u; s < num_streams; ++s) {
        for (u32 lp = 0u; lp < num_pages; ++lp) {
            const size_t idx = size_t(s) * num_pages + lp;
            const u32 owner = paged.page_owners[idx];
            const u32 out_slot = paged.out_page_slots[idx];
            for (u32 b = 0u; b < kBlocksPerPage; ++b) {
                const u32 gb = lp * kBlocksPerPage + b;
                const GBlockPeak got_b =
                    h_paged_peaks[owner].data[size_t(out_slot) * kBlocksPerPage + b];
                if (gb >= total_blocks) {
                    if (t4_f32_bits(got_b.peak) != kBenchPoisonU32 ||
                        got_b.global_block_id != kBenchPoisonU32) {
                        std::fprintf(stderr,
                                     "PARITY FAIL %s untouched tail slot overwritten s=%u lp=%u "
                                     "b=%u\n",
                                     label, s, lp, b);
                        ++g_parity_failures;
                        return false;
                    }
                    continue;
                }
                const GBlockPeak got_a = h_contig_peaks.data[size_t(s) * total_blocks + gb];
                if (t4_f32_bits(got_a.peak) != t4_f32_bits(got_b.peak) ||
                    got_a.global_block_id != got_b.global_block_id ||
                    got_b.global_block_id != gb) {
                    std::fprintf(stderr,
                                 "PARITY FAIL %s s=%u gb=%u got_a=(0x%08x,%u) got_b=(0x%08x,%u)\n",
                                 label, s, gb, t4_f32_bits(got_a.peak), got_a.global_block_id,
                                 t4_f32_bits(got_b.peak), got_b.global_block_id);
                    ++g_parity_failures;
                    return false;
                }
            }
        }
    }

    // Verify against CPU oracle and (when finite) full A37 index_2049 shortlist merge.
    if (want_err == kGStatusOk) {
        std::vector<GBlockPeak> ref_peaks;
        const u32 ref_err = oracle_contig_block_max(h_scores.data(), num_streams, seq_len, ref_peaks);
        if (ref_err != kGStatusOk || ref_peaks.size() != h_contig_peaks.data.size()) {
            std::fprintf(stderr, "PARITY FAIL %s cpu oracle error %u\n", label, ref_err);
            ++g_parity_failures;
            return false;
        }
        for (size_t i = 0; i < ref_peaks.size(); ++i) {
            if (t4_f32_bits(ref_peaks[i].peak) != t4_f32_bits(h_contig_peaks.data[i].peak) ||
                ref_peaks[i].global_block_id != h_contig_peaks.data[i].global_block_id) {
                std::fprintf(stderr, "PARITY FAIL %s cpu oracle mismatch at %zu\n", label, i);
                ++g_parity_failures;
                return false;
            }
        }

        if (check_shortlist) {
            std::array<const GBlockPeak *, kWorldSize> rptrs{
                h_paged_peaks[0].data.data(), h_paged_peaks[1].data.data(),
                h_paged_peaks[2].data.data()};
            std::array<const GBlockPeak *, kWorldSize> arm_a_same{nullptr, nullptr, nullptr};
            for (u32 s = 0u; s < num_streams; ++s) {
                const float *row = h_scores.data() + size_t(s) * seq_len;
                std::vector<GBlockPeak> merged_peaks;
                std::vector<u32> asc_b, ranked_b, bits_b;
                const u32 ms = oracle_merge_peaks_and_shortlist(
                    row, seq_len, kShortlistK, rptrs, paged.out_pages,
                    paged.out_page_slots.data() + size_t(s) * num_pages,
                    paged.page_owners.data() + size_t(s) * num_pages, merged_peaks, asc_b,
                    ranked_b, bits_b);
                if (ms != kGStatusOk) {
                    std::fprintf(stderr, "PARITY FAIL %s shortlist merge err=%u\n", label, ms);
                    ++g_parity_failures;
                    return false;
                }
                // Build Arm A fake single-owner table to run the exact same shortlist merge on Arm A.
                std::vector<u8> own0(num_pages, 0u);
                std::vector<u32> slot0(num_pages, 0u);
                for (u32 lp = 0u; lp < num_pages; ++lp) slot0[lp] = lp;
                arm_a_same[0] = h_contig_peaks.data.data() + size_t(s) * total_blocks;
                std::array<u32, kWorldSize> cap0{num_pages, 0u, 0u};
                std::vector<GBlockPeak> merged_a;
                std::vector<u32> asc_a, ranked_a, bits_a;
                const u32 ma = oracle_merge_peaks_and_shortlist(
                    row, seq_len, kShortlistK, arm_a_same, cap0, slot0.data(), own0.data(),
                    merged_a, asc_a, ranked_a, bits_a);
                if (ma != kGStatusOk || asc_a != asc_b || ranked_a != ranked_b ||
                    bits_a != bits_b) {
                    std::fprintf(stderr, "PARITY FAIL %s shortlist Arm A vs Arm B mismatch s=%u\n",
                                 label, s);
                    ++g_parity_failures;
                    return false;
                }
            }
        }
    }

    std::printf("PARITY %-38s S=%u L=%u ratio=%s shuf=%d err=%u ok\n", label, num_streams, seq_len,
                ratio.name, shuffle_handles ? 1 : 0, want_err);
    return true;
}

bool run_g_parity_suite(MemTracker &mem, hipStream_t stream) {
    const auto eq = halomesh::track4::PlacementRatio::equal_stripe();
    const auto bal8 = halomesh::track4::PlacementRatio::balance_tp2_s8_cap110();

    // Primary shapes S={1,4,8,9,16} x L={409600, 409647} with shuffled handles and NaN tail poison.
    const u32 ss[] = {1u, 4u, 8u, 9u, 16u};
    const u32 ls[] = {kContext409600, kContext409647};
    for (u32 s : ss) {
        for (u32 l : ls) {
            HostBuf<float> scores;
            if (!scores.alloc(mem, size_t(s) * l)) return false;
            for (u32 r = 0u; r < s; ++r) {
                fill_g_scores_mixed(scores.data.data() + size_t(r) * l, l, 0xA37000ull + s * 31u + r);
            }
            MemReservation paged_res;
            PagedPoolHost paged;
            const float tail_poison =
                (l == kContext409647) ? t4_bits_f32(kPosInfBits) : t4_bits_f32(kQuietNaNBits);
            if (!build_tracked_paged_pool(scores.data.data(), s, l, eq, true, 17u + s + l, mem,
                                          paged_res, paged, tail_poison)) {
                return false;
            }
            const bool shortlist = (s == 1u || s == 4u || (s == 16u && l == kContext409647));
            if (!check_g_parity_case("g_eq_shuf", s, l, eq, true, kGStatusOk, shortlist,
                                     scores.data, paged, mem, stream)) {
                return false;
            }
        }
    }

    // Non-equal A41 balance-tp2 S=8 cap=110 placement at S=4, L=409647.
    {
        const u32 s = 4u, l = kContext409647;
        HostBuf<float> scores;
        if (!scores.alloc(mem, size_t(s) * l)) return false;
        for (u32 r = 0u; r < s; ++r) {
            fill_g_scores_mixed(scores.data.data() + size_t(r) * l, l, 0xB4100ull + r);
        }
        MemReservation paged_res;
        PagedPoolHost paged;
        if (!build_tracked_paged_pool(scores.data.data(), s, l, bal8, true, 99u, mem, paged_res,
                                      paged)) {
            return false;
        }
        if (!check_g_parity_case("g_bal8_shuf", s, l, bal8, true, kGStatusOk, true, scores.data,
                                 paged, mem, stream)) {
            return false;
        }
    }

    // Short/edge lengths (1, 7, 255, 256, 257, 2049).
    for (u32 l : {1u, 7u, 255u, 256u, 257u, 2049u}) {
        HostBuf<float> scores;
        if (!scores.alloc(mem, l)) return false;
        fill_g_scores_mixed(scores.data.data(), l, 0xE700ull + l);
        MemReservation paged_res;
        PagedPoolHost paged;
        if (!build_tracked_paged_pool(scores.data.data(), 1u, l, eq, true, l, mem, paged_res,
                                      paged)) {
            return false;
        }
        if (!check_g_parity_case("g_edge_len", 1u, l, eq, true, kGStatusOk, true, scores.data,
                                 paged, mem, stream)) {
            return false;
        }
    }

    // Non-finite fail-closed checks (qNaN, sNaN, -sNaN, +inf) on Rank 2 page outside top-2048.
    const u32 nf_bits[] = {kQuietNaNBits, kSignalingNaNBits, kNegSignalingNaNBits, kPosInfBits};
    const char *nf_names[] = {"g_nan_qnan", "g_nan_snan", "g_nan_neg_snan", "g_pos_inf"};
    for (size_t i = 0; i < 4; ++i) {
        const u32 l = kContext409647;
        HostBuf<float> scores;
        if (!scores.alloc(mem, l)) return false;
        std::fill(scores.data.begin(), scores.data.end(), -10.0f);
        // Rank 2 owns logical page 2 (tokens 512..767).
        scores.data[600] = t4_bits_f32(nf_bits[i]);
        MemReservation paged_res;
        PagedPoolHost paged;
        if (!build_tracked_paged_pool(scores.data.data(), 1u, l, eq, false, 1u, mem, paged_res,
                                      paged)) {
            return false;
        }
        if (!check_g_parity_case(nf_names[i], 1u, l, eq, false, kGStatusNonFinite, false,
                                 scores.data, paged, mem, stream)) {
            return false;
        }
    }

    // Adversarial invalid page_handle, page_owner, and out_page_slot must fail closed (Invalid=1).
    {
        const u32 l = 1024u;
        HostBuf<float> scores;
        if (!scores.alloc(mem, l)) return false;
        std::fill(scores.data.begin(), scores.data.end(), 1.0f);
        MemReservation paged_res;
        PagedPoolHost paged;
        if (!build_tracked_paged_pool(scores.data.data(), 1u, l, eq, false, 1u, mem, paged_res,
                                      paged)) {
            return false;
        }
        const u32 orig_handle = paged.page_handles[0];
        paged.page_handles[0] = paged.pool_pages[0]; // OOB handle on Rank 0.
        if (!check_g_parity_case("g_bad_handle", 1u, l, eq, false, kGStatusInvalid, false,
                                 scores.data, paged, mem, stream)) {
            return false;
        }
        paged.page_handles[0] = orig_handle;

        const u8 orig_owner = paged.page_owners[0];
        paged.page_owners[0] = 3u;
        if (!check_g_parity_case("g_bad_owner", 1u, l, eq, false, kGStatusInvalid, false,
                                 scores.data, paged, mem, stream)) {
            return false;
        }
        paged.page_owners[0] = orig_owner;

        const u32 orig_slot = paged.out_page_slots[0];
        paged.out_page_slots[0] = paged.out_pages[0];
        if (!check_g_parity_case("g_bad_out_slot", 1u, l, eq, false, kGStatusInvalid, false,
                                 scores.data, paged, mem, stream)) {
            return false;
        }
        paged.out_page_slots[0] = orig_slot;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Part 2: sharded_softmax_prob + reduce3 + 288 B SoA binary64 verifier parity.

bool check_softmax_parity_case(const char *label, u32 num_streams, u32 k_draft, float temp,
                               bool use_bf16, u32 want_err, const std::vector<float> &full_f32,
                               const std::vector<u32> &target_ids,
                               const std::vector<SoaProposal24Bits> &chunks,
                               const std::vector<u64> &u_bits, bool check_f64_oracle,
                               MemTracker &mem, hipStream_t stream) {
    ++g_parity_cases;
    const u32 rows = num_streams * k_draft;
    const float inv_t = halomesh::track4::spec_inv_temp(temp);
    const u32 num_chunks = static_cast<u32>(chunks.size());

    DevBuf<u32> d_target_ids, d_err;
    DevBuf<SoftmaxPartial> d_partials;
    DevBuf<SoaProposal24Bits> d_chunks;
    DevBuf<u64> d_u_bits;
    DevBuf<SoftmaxReduceOut> d_out_rows;
    DevBuf<StreamAcceptSummary> d_out_streams;
    HostBuf<SoftmaxPartial> h_partials;
    HostBuf<SoftmaxReduceOut> h_out_rows;
    HostBuf<StreamAcceptSummary> h_out_streams;

    if (!d_target_ids.alloc(mem, rows) || !d_err.alloc(mem, 1u) ||
        !d_partials.alloc(mem, size_t(kWorldSize) * rows) || !d_chunks.alloc(mem, num_chunks) ||
        !d_u_bits.alloc(mem, rows) || !d_out_rows.alloc(mem, rows) ||
        !d_out_streams.alloc(mem, num_streams) ||
        !h_partials.alloc(mem, size_t(kWorldSize) * rows) || !h_out_rows.alloc(mem, rows) ||
        !h_out_streams.alloc(mem, num_streams)) {
        ++g_parity_failures;
        return false;
    }

    if (!d_target_ids.copy_from(target_ids.data(), rows) ||
        !d_chunks.copy_from(chunks.data(), num_chunks) || !d_u_bits.copy_from(u_bits.data(), rows) ||
        !reset_err_word(stream, d_err.p) ||
        !poison_buf(stream, d_partials.p, d_partials.bytes, "poison partials") ||
        !poison_buf(stream, d_out_rows.p, d_out_rows.bytes, "poison softmax out_rows") ||
        !poison_buf(stream, d_out_streams.p, d_out_streams.bytes, "poison softmax out_streams")) {
        ++g_parity_failures;
        return false;
    }

    std::vector<SoftmaxPartial> cpu_partials(size_t(kWorldSize) * rows);
    for (u32 r = 0u; r < kWorldSize; ++r) {
        const u32 v_start = rank_vocab_start(r);
        const u32 v_local = rank_vocab_len(r);
        if (use_bf16) {
            HostBuf<uint16_t> h_shard;
            DevBuf<uint16_t> d_shard;
            if (!h_shard.alloc(mem, size_t(rows) * v_local) ||
                !d_shard.alloc(mem, size_t(rows) * v_local)) {
                ++g_parity_failures;
                return false;
            }
            for (u32 row = 0u; row < rows; ++row) {
                for (u32 i = 0u; i < v_local; ++i) {
                    h_shard.data[size_t(row) * v_local + i] =
                        f32_to_bf16_rne(full_f32[size_t(row) * kVocabTotal + v_start + i]);
                }
            }
            if (!d_shard.copy_from(h_shard.data.data(), h_shard.data.size()) ||
                !check_hip(launch_sharded_softmax_bf16(stream, d_shard.p, num_streams, k_draft,
                                                       v_start, v_local, kVocabTotal,
                                                       d_target_ids.p, inv_t,
                                                       d_partials.p + size_t(r) * rows, d_err.p),
                           "launch_sharded_softmax_bf16")) {
                ++g_parity_failures;
                return false;
            }
            for (u32 row = 0u; row < rows; ++row) {
                const uint16_t *rp = h_shard.data.data() + size_t(row) * v_local;
                cpu_partials[size_t(r) * rows + row] = oracle_sharded_softmax_partial_f32(
                    [&](u32 idx) { return t4_bf16_to_f32(rp[idx]); }, v_start, v_local,
                    target_ids[row], inv_t);
            }
            if (!check_hip(hipStreamSynchronize(stream), "sync softmax bf16 shard")) {
                ++g_parity_failures;
                return false;
            }
        } else {
            HostBuf<float> h_shard;
            DevBuf<float> d_shard;
            if (!h_shard.alloc(mem, size_t(rows) * v_local) ||
                !d_shard.alloc(mem, size_t(rows) * v_local)) {
                ++g_parity_failures;
                return false;
            }
            for (u32 row = 0u; row < rows; ++row) {
                std::memcpy(h_shard.data.data() + size_t(row) * v_local,
                            full_f32.data() + size_t(row) * kVocabTotal + v_start,
                            size_t(v_local) * sizeof(float));
            }
            if (!d_shard.copy_from(h_shard.data.data(), h_shard.data.size()) ||
                !check_hip(launch_sharded_softmax_fp32(stream, d_shard.p, num_streams, k_draft,
                                                       v_start, v_local, kVocabTotal,
                                                       d_target_ids.p, inv_t,
                                                       d_partials.p + size_t(r) * rows, d_err.p),
                           "launch_sharded_softmax_fp32")) {
                ++g_parity_failures;
                return false;
            }
            for (u32 row = 0u; row < rows; ++row) {
                const float *rp = h_shard.data.data() + size_t(row) * v_local;
                cpu_partials[size_t(r) * rows + row] = oracle_sharded_softmax_partial_f32(
                    [&](u32 idx) { return rp[idx]; }, v_start, v_local, target_ids[row], inv_t);
            }
            if (!check_hip(hipStreamSynchronize(stream), "sync softmax fp32 shard")) {
                ++g_parity_failures;
                return false;
            }
        }
    }

    if (!check_hip(launch_sharded_softmax_reduce3(stream, d_partials.p, num_streams, k_draft,
                                                  d_chunks.p, num_chunks, d_u_bits.p,
                                                  d_target_ids.p, d_out_rows.p, d_out_streams.p,
                                                  d_err.p),
                   "launch_sharded_softmax_reduce3") ||
        !check_hip(hipStreamSynchronize(stream), "sync softmax") ||
        !d_partials.copy_to(h_partials.data.data(), h_partials.data.size()) ||
        !d_out_rows.copy_to(h_out_rows.data.data(), h_out_rows.data.size()) ||
        !d_out_streams.copy_to(h_out_streams.data.data(), h_out_streams.data.size())) {
        ++g_parity_failures;
        return false;
    }

    u32 gpu_err = kGStatusInvalid;
    if (!d_err.copy_to(&gpu_err, 1u)) {
        ++g_parity_failures;
        return false;
    }
    if (gpu_err != want_err) {
        std::fprintf(stderr, "PARITY FAIL %s gpu_err=%u want=%u\n", label, gpu_err, want_err);
        ++g_parity_failures;
        return false;
    }

    std::vector<SoftmaxReduceOut> cpu_rows;
    std::vector<StreamAcceptSummary> cpu_streams;
    const u32 cpu_err = oracle_sharded_softmax_reduce3(
        cpu_partials.data(), num_streams, k_draft, chunks.data(), num_chunks, u_bits.data(),
        target_ids.data(), cpu_rows, cpu_streams);
    if (cpu_err != want_err) {
        std::fprintf(stderr, "PARITY FAIL %s cpu_err=%u want=%u\n", label, cpu_err, want_err);
        ++g_parity_failures;
        return false;
    }

    u32 case_max_ulp = 0u;
    float case_max_abs = 0.0f;
    double case_max_f64 = 0.0;

    if (want_err == kGStatusOk) {
        for (u32 row = 0u; row < rows; ++row) {
            const SoftmaxReduceOut &g = h_out_rows.data[row];
            const SoftmaxReduceOut &c = cpu_rows[row];
            if (g.status != kGStatusOk || c.status != kGStatusOk) {
                std::fprintf(stderr, "PARITY FAIL %s row=%u status g=%u c=%u\n", label, row,
                             g.status, c.status);
                ++g_parity_failures;
                return false;
            }
            if (!(g.global_sum_exp >= 1.0f) || !(c.global_sum_exp >= 1.0f) ||
                !(g.p_exact >= 0.0f && g.p_exact <= 1.0f) ||
                !(c.p_exact >= 0.0f && c.p_exact <= 1.0f)) {
                std::fprintf(stderr,
                             "PARITY FAIL %s row=%u invariant gsum=(%.9f,%.9f) p=(%.9f,%.9f)\n",
                             label, row, static_cast<double>(g.global_sum_exp),
                             static_cast<double>(c.global_sum_exp), static_cast<double>(g.p_exact),
                             static_cast<double>(c.p_exact));
                ++g_parity_failures;
                return false;
            }
            const u32 ulp = ulp_diff_f32(g.p_exact, c.p_exact);
            const float ad = std::fabs(g.p_exact - c.p_exact);
            if (ulp > case_max_ulp) case_max_ulp = ulp;
            if (ad > case_max_abs) case_max_abs = ad;
            if (ad > kSoftmaxMaxAbsVsF64) {
                std::fprintf(stderr, "PARITY FAIL %s row=%u |gpu-cpu_f32|=%.3e > %.3e\n", label,
                             row, static_cast<double>(ad), static_cast<double>(kSoftmaxMaxAbsVsF64));
                ++g_parity_failures;
                return false;
            }
            if (check_f64_oracle) {
                std::vector<float> row_f32(kVocabTotal, 0.0f);
                for (u32 i = 0u; i < kVocabTotal; ++i) {
                    row_f32[i] = use_bf16
                                     ? t4_bf16_to_f32(f32_to_bf16_rne(
                                           full_f32[size_t(row) * kVocabTotal + i]))
                                     : full_f32[size_t(row) * kVocabTotal + i];
                }
                std::vector<double> probs;
                double total = 0.0;
                if (halomesh::track4::compute_softmax_row(row_f32, inv_t, probs, total) !=
                    halomesh::track4::EngineStatus::Ok) {
                    ++g_parity_failures;
                    return false;
                }
                const double d_abs = std::fabs(static_cast<double>(g.p_exact) -
                                               probs[target_ids[row]]);
                if (d_abs > case_max_f64) case_max_f64 = d_abs;
                if (d_abs > static_cast<double>(kSoftmaxMaxAbsVsF64)) {
                    std::fprintf(stderr, "PARITY FAIL %s row=%u |gpu-f64|=%.3e > %.3e\n", label,
                                 row, d_abs, static_cast<double>(kSoftmaxMaxAbsVsF64));
                    ++g_parity_failures;
                    return false;
                }
            }
        }
        // Strict exact accepted_count and accepted_ids identity across all streams.
        for (u32 s = 0u; s < num_streams; ++s) {
            const StreamAcceptSummary &g = h_out_streams.data[s];
            const StreamAcceptSummary &c = cpu_streams[s];
            if (g.status != c.status || g.accepted_count != c.accepted_count ||
                g.rejected_step != c.rejected_step ||
                std::memcmp(g.accepted_ids, c.accepted_ids, sizeof(g.accepted_ids)) != 0) {
                std::fprintf(stderr,
                             "PARITY FAIL %s stream=%u accept mismatch g=(cnt=%u,rej=%u,st=%u) "
                             "c=(cnt=%u,rej=%u,st=%u)\n",
                             label, s, g.accepted_count, g.rejected_step, g.status,
                             c.accepted_count, c.rejected_step, c.status);
                ++g_parity_failures;
                return false;
            }
        }
    } else {
        for (u32 s = 0u; s < num_streams; ++s) {
            if (h_out_streams.data[s].status != cpu_streams[s].status) {
                std::fprintf(stderr, "PARITY FAIL %s stream=%u status g=%u c=%u\n", label, s,
                             h_out_streams.data[s].status, cpu_streams[s].status);
                ++g_parity_failures;
                return false;
            }
        }
    }

    if (case_max_ulp > g_max_ulp_vs_cpu_f32) g_max_ulp_vs_cpu_f32 = case_max_ulp;
    if (case_max_abs > g_max_abs_vs_cpu_f32) g_max_abs_vs_cpu_f32 = case_max_abs;
    if (case_max_f64 > g_max_abs_vs_f64) g_max_abs_vs_f64 = case_max_f64;

    std::printf("PARITY %-38s S=%u K=%u bf16=%d err=%u max_ulp=%u max_abs=%.3e max_f64=%.3e ok\n",
                label, num_streams, k_draft, use_bf16 ? 1 : 0, want_err, case_max_ulp,
                static_cast<double>(case_max_abs), case_max_f64);
    return true;
}

bool run_softmax_and_soa_parity_suite(MemTracker &mem, hipStream_t stream) {
    // 1. Direct GPU binary64-bit rejection test (subnormal 2^-1074, q==0, NaN, +inf, u=1.0).
    {
        ++g_parity_cases;
        SoaProposal24Bits prop{};
        for (u32 i = 0u; i < kSoaChunkSlots; ++i) {
            prop.ids[i] = i;
            prop.q_bits[i] = std::bit_cast<u64>(0.5);
        }
        std::array<u64, kSoaChunkSlots> p_bits{};
        std::array<u64, kSoaChunkSlots> u_bits{};
        std::array<u32, kSoaChunkSlots> exp_acc{};
        std::array<u32, kSoaChunkSlots> exp_st{};
        for (u32 i = 0u; i < kSoaChunkSlots; ++i) {
            p_bits[i] = std::bit_cast<u64>(0.5);
            u_bits[i] = std::bit_cast<u64>(0.25);
            exp_acc[i] = 1u;
            exp_st[i] = kGStatusOk;
        }
        const double sub = std::numeric_limits<double>::denorm_min();
        const double u_max = std::nextafter(1.0, 0.0);
        // Case 0: subnormal p == q == 2^-1074 at u = nextafter(1.0, 0.0) -> ACCEPT.
        prop.q_bits[0] = std::bit_cast<u64>(sub);
        p_bits[0] = std::bit_cast<u64>(sub);
        u_bits[0] = std::bit_cast<u64>(u_max);
        exp_acc[0] = 1u;
        exp_st[0] = kGStatusOk;
        // Case 1: exact p < q boundary -> REJECT at ratio.
        prop.q_bits[1] = std::bit_cast<u64>(0.8);
        p_bits[1] = std::bit_cast<u64>(0.4);
        u_bits[1] = std::bit_cast<u64>(0.5);
        exp_acc[1] = 0u;
        exp_st[1] = kGStatusOk;
        // Case 2: just below ratio -> ACCEPT.
        prop.q_bits[2] = std::bit_cast<u64>(0.8);
        p_bits[2] = std::bit_cast<u64>(0.4);
        u_bits[2] = std::bit_cast<u64>(std::nextafter(0.5, 0.0));
        exp_acc[2] = 1u;
        exp_st[2] = kGStatusOk;
        // Cases 3..8: fail-closed Protocol(9) inputs (q==0, q<0, q>1, q=NaN, u==1.0, p=NaN).
        prop.q_bits[3] = 0ull;
        exp_acc[3] = 0u;
        exp_st[3] = kGStatusProtocol;
        prop.q_bits[4] = std::bit_cast<u64>(-0.1);
        exp_acc[4] = 0u;
        exp_st[4] = kGStatusProtocol;
        prop.q_bits[5] = std::bit_cast<u64>(1.1);
        exp_acc[5] = 0u;
        exp_st[5] = kGStatusProtocol;
        prop.q_bits[6] = std::bit_cast<u64>(std::numeric_limits<double>::quiet_NaN());
        exp_acc[6] = 0u;
        exp_st[6] = kGStatusProtocol;
        u_bits[7] = std::bit_cast<u64>(1.0);
        exp_acc[7] = 0u;
        exp_st[7] = kGStatusProtocol;
        p_bits[8] = std::bit_cast<u64>(std::numeric_limits<double>::infinity());
        exp_acc[8] = 0u;
        exp_st[8] = kGStatusProtocol;

        DevBuf<SoaProposal24Bits> d_prop;
        DevBuf<u64> d_p, d_u;
        DevBuf<BitAcceptOut> d_out;
        DevBuf<u32> d_err;
        HostBuf<BitAcceptOut> h_out;
        if (!d_prop.alloc(mem, 1u) || !d_p.alloc(mem, kSoaChunkSlots) ||
            !d_u.alloc(mem, kSoaChunkSlots) || !d_out.alloc(mem, kSoaChunkSlots) ||
            !d_err.alloc(mem, 1u) || !h_out.alloc(mem, kSoaChunkSlots) ||
            !d_prop.copy_from(&prop, 1u) || !d_p.copy_from(p_bits.data(), kSoaChunkSlots) ||
            !d_u.copy_from(u_bits.data(), kSoaChunkSlots) || !reset_err_word(stream, d_err.p) ||
            !poison_buf(stream, d_out.p, d_out.bytes, "poison bit accept") ||
            !check_hip(launch_verify_soa_proposal_f64bits(stream, d_prop.p, d_p.p, d_u.p,
                                                          kSoaChunkSlots, d_out.p, d_err.p),
                       "launch_verify_soa_proposal_f64bits") ||
            !check_hip(hipStreamSynchronize(stream), "sync bit accept") ||
            !d_out.copy_to(h_out.data.data(), kSoaChunkSlots)) {
            ++g_parity_failures;
            return false;
        }
        u32 gpu_err = 0u;
        if (!d_err.copy_to(&gpu_err, 1u) || gpu_err != kGStatusProtocol) {
            std::fprintf(stderr, "PARITY FAIL soa_f64bits err=%u want=9\n", gpu_err);
            ++g_parity_failures;
            return false;
        }
        for (u32 i = 0u; i < kSoaChunkSlots; ++i) {
            if (h_out.data[i].accepted != exp_acc[i] || h_out.data[i].status != exp_st[i]) {
                std::fprintf(stderr, "PARITY FAIL soa_f64bits slot=%u got=(%u,%u) want=(%u,%u)\n",
                             i, h_out.data[i].accepted, h_out.data[i].status, exp_acc[i],
                             exp_st[i]);
                ++g_parity_failures;
                return false;
            }
        }
        std::printf("PARITY %-38s valid=%u err=%u ok\n", "soa_288b_f64bits_edges", kSoaChunkSlots,
                    gpu_err);
    }

    // 2. Full V=131072 FP32 & BF16 parity across S={1, 4, 8, 9, 16}, K_draft=4.
    auto make_prop = [](u32 rows, const std::vector<u32> &tids,
                        std::vector<SoaProposal24Bits> &chunks, std::vector<u64> &u_bits,
                        u64 seed) {
        const u32 nchunks = (rows + kSoaChunkSlots - 1u) / kSoaChunkSlots;
        chunks.assign(nchunks, SoaProposal24Bits{});
        for (auto &c : chunks) {
            for (u32 i = 0u; i < kSoaChunkSlots; ++i) {
                c.ids[i] = kEmptySentinelId;
                c.q_bits[i] = 0ull;
            }
        }
        u_bits.assign(rows, 0ull);
        for (u32 row = 0u; row < rows; ++row) {
            const u32 c = row / kSoaChunkSlots;
            const u32 sl = row % kSoaChunkSlots;
            chunks[c].ids[sl] = tids[row];
            const u64 h = t4_splitmix64(seed + row);
            const double q = (row % 3u == 0u) ? 1e-6 : ((row % 3u == 1u) ? 1e-4 : 0.5);
            const double u = static_cast<double>(h & 0xFFFFFu) / 1048576.0;
            chunks[c].q_bits[sl] = std::bit_cast<u64>(q);
            u_bits[row] = std::bit_cast<u64>(u);
        }
    };

    for (u32 s : {1u, 4u, 8u, 9u, 16u}) {
        const u32 k = kMaxDraftPos;
        const u32 rows = s * k;
        HostBuf<float> full;
        if (!full.alloc(mem, size_t(rows) * kVocabTotal)) {
            ++g_parity_failures;
            return false;
        }
        std::vector<u32> tids(rows, 0u);
        for (u32 row = 0u; row < rows; ++row) {
            fill_logits_mixed_f32(full.data.data() + size_t(row) * kVocabTotal, kVocabTotal,
                                  0x50F700ull + s * 101u + row);
            // Plant sharp peak on alternating rank shards (including Rank 2 tail shard).
            const u32 owner = row % kWorldSize;
            const u32 tid = rank_vocab_start(owner) + ((row * 137u + 19u) % rank_vocab_len(owner));
            full.data[size_t(row) * kVocabTotal + tid] = (row == 0u) ? 20.0f : 12.0f;
            tids[row] = tid;
        }
        std::vector<SoaProposal24Bits> chunks;
        std::vector<u64> u_bits;
        make_prop(rows, tids, chunks, u_bits, 0x9911u + s);
        const bool do_f64 = (s <= 4u);
        if (!check_softmax_parity_case("softmax_fp32", s, k, kDefaultTemp, false, kGStatusOk,
                                       full.data, tids, chunks, u_bits, do_f64, mem, stream)) {
            return false;
        }
        if (!check_softmax_parity_case("softmax_bf16", s, k, kDefaultTemp, true, kGStatusOk,
                                       full.data, tids, chunks, u_bits, do_f64, mem, stream)) {
            return false;
        }
    }

    // 2b. Uniform flat logits (p_exact == 1 / 131072) across all 3 ranks.
    {
        const u32 s = 1u, k = 4u, rows = 4u;
        HostBuf<float> full;
        if (!full.alloc(mem, size_t(rows) * kVocabTotal)) {
            ++g_parity_failures;
            return false;
        }
        std::vector<u32> tids = {0u, 43691u, 87382u, 131071u};
        std::vector<SoaProposal24Bits> chunks;
        std::vector<u64> u_bits;
        make_prop(rows, tids, chunks, u_bits, 0x4411u);
        if (!check_softmax_parity_case("softmax_flat_uniform", s, k, 1.0f, false, kGStatusOk,
                                       full.data, tids, chunks, u_bits, true, mem, stream)) {
            return false;
        }
    }

    // 2c. Sharp-peak FP32 & BF16 regression tests (catches v_fma_f32 contraction of x*inv_t - max).
    {
        const u32 s = 1u, k = 4u, rows = 4u;
        HostBuf<float> full;
        if (!full.alloc(mem, size_t(rows) * kVocabTotal)) {
            ++g_parity_failures;
            return false;
        }
        std::fill(full.data.begin(), full.data.end(), -10.0f);
        const std::array<u32, 4> peak_ids = {0u, rank_vocab_start(1u), rank_vocab_start(2u),
                                             kVocabTotal - 1u};
        const std::array<float, 4> peak_vals = {30.0f, 12.0f, 1e7f, 30.0f};
        std::vector<u32> tids(rows, 0u);
        for (u32 row = 0u; row < rows; ++row) {
            tids[row] = peak_ids[row];
            full.data[size_t(row) * kVocabTotal + peak_ids[row]] = peak_vals[row];
        }
        std::vector<SoaProposal24Bits> chunks;
        std::vector<u64> u_bits;
        make_prop(rows, tids, chunks, u_bits, 0x5A3F1u);
        if (!check_softmax_parity_case("softmax_sharp_peaks_fp32", s, k, kDefaultTemp, false,
                                       kGStatusOk, full.data, tids, chunks, u_bits, true, mem,
                                       stream)) {
            return false;
        }
        if (!check_softmax_parity_case("softmax_sharp_peaks_bf16", s, k, kDefaultTemp, true,
                                       kGStatusOk, full.data, tids, chunks, u_bits, true, mem,
                                       stream)) {
            return false;
        }
    }

    // 3. Fail-closed NaN / +inf on Rank 2 shard, draft_id mismatch, q==0, and OOV target_id >= V.
    {
        const u32 s = 1u, k = 4u, rows = 4u;
        HostBuf<float> full;
        if (!full.alloc(mem, size_t(rows) * kVocabTotal)) {
            ++g_parity_failures;
            return false;
        }
        std::vector<u32> tids = {0u, 43691u, 87382u, 131071u};
        std::vector<SoaProposal24Bits> chunks;
        std::vector<u64> u_bits;
        make_prop(rows, tids, chunks, u_bits, 0x777u);
        full.data[size_t(2u) * kVocabTotal + 130000u] = t4_bits_f32(kQuietNaNBits);
        if (!check_softmax_parity_case("softmax_rank2_nan", s, k, kDefaultTemp, false,
                                       kGStatusNonFinite, full.data, tids, chunks, u_bits, false,
                                       mem, stream)) {
            return false;
        }
        full.data[size_t(2u) * kVocabTotal + 130000u] = t4_bits_f32(kPosInfBits);
        if (!check_softmax_parity_case("softmax_rank2_pos_inf", s, k, kDefaultTemp, false,
                                       kGStatusNonFinite, full.data, tids, chunks, u_bits, false,
                                       mem, stream)) {
            return false;
        }
        full.data[size_t(2u) * kVocabTotal + 130000u] = 0.0f;
        chunks[0].ids[1] = 12345u; // Flip proposal ID vs target_ids[1].
        if (!check_softmax_parity_case("softmax_id_mismatch", s, k, kDefaultTemp, false,
                                       kGStatusInvalid, full.data, tids, chunks, u_bits, false, mem,
                                       stream)) {
            return false;
        }
        chunks[0].ids[1] = tids[1];
        chunks[0].q_bits[1] = 0ull; // q == 0.0 -> Protocol(9).
        if (!check_softmax_parity_case("softmax_q_zero", s, k, kDefaultTemp, false,
                                       kGStatusProtocol, full.data, tids, chunks, u_bits, false,
                                       mem, stream)) {
            return false;
        }
        chunks[0].q_bits[1] = std::bit_cast<u64>(0.5);
        tids[1] = kVocabTotal;
        chunks[0].ids[1] = kVocabTotal; // OOV target_id >= V -> owned_sum == 0 -> Invalid(1).
        if (!check_softmax_parity_case("softmax_target_oov", s, k, kDefaultTemp, false,
                                       kGStatusInvalid, full.data, tids, chunks, u_bits, false, mem,
                                       stream)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Interleaved AB/BA Timing.

bool run_g_timing(const Options &opts, MemTracker &mem, hipStream_t stream, DevBuf<u32> &d_flush,
                  DevBuf<u32> &d_sink, EventGuard &ev_start, EventGuard &ev_stop) {
    const auto eq = halomesh::track4::PlacementRatio::equal_stripe();
    const size_t flush_words = d_flush.bytes / sizeof(u32);
    for (u32 s : {1u, 4u, 8u, 9u, 16u}) {
        for (u32 l : {kContext409600, kContext409647}) {
            const u32 num_pages = static_cast<u32>(page_count_for(l));
            const u32 total_blocks = static_cast<u32>(block_count_for(l));
            const size_t total_logical = size_t(s) * num_pages;

            HostBuf<float> h_contig;
            if (!h_contig.alloc(mem, size_t(s) * l)) return false;
            for (u32 r = 0u; r < s; ++r) {
                fill_g_scores_mixed(h_contig.data.data() + size_t(r) * l, l, 0x1000u + s * 7u + r);
            }
            MemReservation paged_res;
            PagedPoolHost paged;
            if (!build_tracked_paged_pool(h_contig.data.data(), s, l, eq, true, 42u + s + l, mem,
                                          paged_res, paged)) {
                return false;
            }

            DevBuf<float> d_contig;
            DevBuf<GBlockPeak> d_contig_peaks;
            DevBuf<u32> d_handles, d_out_slots, d_err;
            DevBuf<u8> d_owners;
            std::array<DevBuf<float>, kWorldSize> d_pools;
            std::array<DevBuf<GBlockPeak>, kWorldSize> d_paged_peaks;
            bool ok = d_contig.alloc(mem, h_contig.data.size()) &&
                      d_contig_peaks.alloc(mem, size_t(s) * total_blocks) &&
                      d_handles.alloc(mem, total_logical) && d_owners.alloc(mem, total_logical) &&
                      d_out_slots.alloc(mem, total_logical) && d_err.alloc(mem, 1u) &&
                      d_contig.copy_from(h_contig.data.data(), h_contig.data.size()) &&
                      d_handles.copy_from(paged.page_handles.data(), total_logical) &&
                      d_owners.copy_from(paged.page_owners.data(), total_logical) &&
                      d_out_slots.copy_from(paged.out_page_slots.data(), total_logical) &&
                      reset_err_word(stream, d_err.p);
            for (u32 r = 0u; r < kWorldSize && ok; ++r) {
                ok = d_pools[r].alloc(mem, paged.pools[r].size()) &&
                     d_paged_peaks[r].alloc(mem, size_t(paged.out_pages[r]) * kBlocksPerPage) &&
                     d_pools[r].copy_from(paged.pools[r].data(), paged.pools[r].size());
            }
            if (!ok) return false;

            auto timed_launch = [&](auto fn, float &ms) -> bool {
                if (flush_words > 0u && !launch_flush(stream, d_flush.p, flush_words, d_sink.p)) {
                    return false;
                }
                if (!check_hip(hipEventRecord(ev_start.ev, stream), "event start") ||
                    !check_hip(fn(), "timed kernel") ||
                    !check_hip(hipEventRecord(ev_stop.ev, stream), "event stop") ||
                    !check_hip(hipEventSynchronize(ev_stop.ev), "event sync") ||
                    !check_hip(hipEventElapsedTime(&ms, ev_start.ev, ev_stop.ev), "elapsed")) {
                    return false;
                }
                return true;
            };

            auto run_a = [&]() {
                return launch_g_contig_block_max(stream, d_contig.p, s, l, d_contig_peaks.p,
                                                 d_err.p);
            };
            auto run_b_r = [&](u32 r) {
                return launch_g_paged_block_max(stream, d_pools[r].p, paged.pool_pages[r],
                                                d_handles.p, d_owners.p, d_out_slots.p, s, l, r,
                                                paged.out_pages[r], d_paged_peaks[r].p, d_err.p);
            };

            for (unsigned w = 0u; w < opts.warmup; ++w) {
                float dummy = 0.0f;
                if (!timed_launch(run_a, dummy)) return false;
                for (u32 r = 0u; r < kWorldSize; ++r) {
                    if (!timed_launch([&]() { return run_b_r(r); }, dummy)) return false;
                }
            }

            std::vector<float> ta(opts.reps, 0.0f);
            std::array<std::vector<float>, kWorldSize> tb;
            std::vector<float> tb_max(opts.reps, 0.0f);
            for (u32 r = 0u; r < kWorldSize; ++r) tb[r].assign(opts.reps, 0.0f);

            for (unsigned rep = 0u; rep < opts.reps; ++rep) {
                if ((rep & 1u) == 0u) {
                    if (!timed_launch(run_a, ta[rep])) return false;
                    for (u32 r = 0u; r < kWorldSize; ++r) {
                        if (!timed_launch([&]() { return run_b_r(r); }, tb[r][rep])) return false;
                    }
                } else {
                    for (u32 r = 0u; r < kWorldSize; ++r) {
                        if (!timed_launch([&]() { return run_b_r(r); }, tb[r][rep])) return false;
                    }
                    if (!timed_launch(run_a, ta[rep])) return false;
                }
                tb_max[rep] = std::max({tb[0][rep], tb[1][rep], tb[2][rep]});
            }

            u32 runtime_err = kGStatusInvalid;
            if (!d_err.copy_to(&runtime_err, 1u) || runtime_err != kGStatusOk) {
                std::fprintf(stderr, "G timing runtime error S=%u L=%u err=%u\n", s, l,
                             runtime_err);
                return false;
            }

            const float med_a = median_f32(ta);
            const float med_b0 = median_f32(tb[0]);
            const float med_b1 = median_f32(tb[1]);
            const float med_b2 = median_f32(tb[2]);
            const float med_bmax = median_f32(tb_max);
            const float speedup = med_bmax > 0.0f ? (med_a / med_bmax) : 0.0f;
            std::printf("RESULT arm_g S=%u L=%u reps=%u warmup=%u flush_mb=%u arm_a_ms=%.6f "
                        "arm_b_r0_ms=%.6f arm_b_r1_ms=%.6f arm_b_r2_ms=%.6f arm_b_max_ms=%.6f "
                        "speedup_vs_a=%.3f a_min=%.6f a_max=%.6f b_max_min=%.6f b_max_max=%.6f "
                        "peak_mib=%.3f correct=1\n",
                        s, l, opts.reps, opts.warmup, opts.flush_mb, med_a, med_b0, med_b1, med_b2,
                        med_bmax, speedup, min_f32(ta), max_f32(ta), min_f32(tb_max),
                        max_f32(tb_max), static_cast<double>(mem.peak) / (1024.0 * 1024.0));
        }
    }
    return true;
}

bool run_softmax_timing(const Options &opts, MemTracker &mem, hipStream_t stream,
                        DevBuf<u32> &d_flush, DevBuf<u32> &d_sink, EventGuard &ev_start,
                        EventGuard &ev_stop) {
    const size_t flush_words = d_flush.bytes / sizeof(u32);
    const float inv_t = halomesh::track4::spec_inv_temp(kDefaultTemp);

    for (u32 s : {1u, 4u, 8u, 9u, 16u}) {
        const u32 k = kMaxDraftPos;
        const u32 rows = s * k;
        const u32 v0_start = rank_vocab_start(0u);
        const u32 v0_len = rank_vocab_len(0u);
        const u32 nchunks = (rows + kSoaChunkSlots - 1u) / kSoaChunkSlots;

        HostBuf<float> h_f32;
        HostBuf<uint16_t> h_bf16;
        HostBuf<u32> h_tids;
        HostBuf<u64> h_ubits;
        HostBuf<SoaProposal24Bits> h_chunks;
        if (!h_f32.alloc(mem, size_t(rows) * v0_len) ||
            !h_bf16.alloc(mem, size_t(rows) * v0_len) || !h_tids.alloc(mem, rows) ||
            !h_ubits.alloc(mem, rows) || !h_chunks.alloc(mem, nchunks)) {
            return false;
        }
        for (u32 row = 0u; row < rows; ++row) {
            fill_logits_mixed_f32(h_f32.data.data() + size_t(row) * v0_len, v0_len,
                                  0x2000u + s * 17u + row);
            for (u32 i = 0u; i < v0_len; ++i) {
                h_bf16.data[size_t(row) * v0_len + i] =
                    f32_to_bf16_rne(h_f32.data[size_t(row) * v0_len + i]);
            }
            const u32 tid = (row * 137u + 19u) % v0_len;
            h_tids.data[row] = tid;
            h_ubits.data[row] = std::bit_cast<u64>(0.25);
            const u32 c = row / kSoaChunkSlots;
            const u32 sl = row % kSoaChunkSlots;
            h_chunks.data[c].ids[sl] = tid;
            h_chunks.data[c].q_bits[sl] = std::bit_cast<u64>(0.5);
        }

        DevBuf<float> d_f32;
        DevBuf<uint16_t> d_bf16;
        DevBuf<u32> d_tids, d_err;
        DevBuf<u64> d_ubits;
        DevBuf<SoaProposal24Bits> d_chunks;
        DevBuf<SoftmaxPartial> d_partials;
        DevBuf<SoftmaxReduceOut> d_out_rows;
        DevBuf<StreamAcceptSummary> d_out_streams;
        if (!d_f32.alloc(mem, h_f32.data.size()) || !d_bf16.alloc(mem, h_bf16.data.size()) ||
            !d_tids.alloc(mem, rows) || !d_ubits.alloc(mem, rows) || !d_chunks.alloc(mem, nchunks) ||
            !d_partials.alloc(mem, size_t(kWorldSize) * rows) || !d_out_rows.alloc(mem, rows) ||
            !d_out_streams.alloc(mem, s) || !d_err.alloc(mem, 1u) ||
            !d_f32.copy_from(h_f32.data.data(), h_f32.data.size()) ||
            !d_bf16.copy_from(h_bf16.data.data(), h_bf16.data.size()) ||
            !d_tids.copy_from(h_tids.data.data(), rows) ||
            !d_ubits.copy_from(h_ubits.data.data(), rows) ||
            !d_chunks.copy_from(h_chunks.data.data(), nchunks) ||
            !reset_err_word(stream, d_err.p)) {
            return false;
        }

        // Seed valid partials for ranks 1 and 2 so reduce3 exercises the real merge+accept path.
        HostBuf<SoftmaxPartial> h_seed_partials;
        if (!h_seed_partials.alloc(mem, size_t(kWorldSize) * rows)) return false;
        for (u32 r = 0u; r < kWorldSize; ++r) {
            for (u32 row = 0u; row < rows; ++row) {
                h_seed_partials.data[size_t(r) * rows + row] = SoftmaxPartial{
                    1.0f, 100.0f, 0.5f, (r == 0u ? 1u : 0u), 0u};
            }
        }
        if (!d_partials.copy_from(h_seed_partials.data.data(), h_seed_partials.data.size())) {
            return false;
        }

        auto timed_launch = [&](auto fn, float &ms) -> bool {
            if (flush_words > 0u && !launch_flush(stream, d_flush.p, flush_words, d_sink.p)) {
                return false;
            }
            if (!check_hip(hipEventRecord(ev_start.ev, stream), "event start") ||
                !check_hip(fn(), "timed softmax") ||
                !check_hip(hipEventRecord(ev_stop.ev, stream), "event stop") ||
                !check_hip(hipEventSynchronize(ev_stop.ev), "event sync") ||
                !check_hip(hipEventElapsedTime(&ms, ev_start.ev, ev_stop.ev), "elapsed")) {
                return false;
            }
            return true;
        };

        auto run_fp32 = [&]() {
            return launch_sharded_softmax_fp32(stream, d_f32.p, s, k, v0_start, v0_len, kVocabTotal,
                                               d_tids.p, inv_t, d_partials.p, d_err.p);
        };
        auto run_bf16 = [&]() {
            return launch_sharded_softmax_bf16(stream, d_bf16.p, s, k, v0_start, v0_len, kVocabTotal,
                                               d_tids.p, inv_t, d_partials.p, d_err.p);
        };
        auto run_red3 = [&]() {
            return launch_sharded_softmax_reduce3(stream, d_partials.p, s, k, d_chunks.p, nchunks,
                                                  d_ubits.p, d_tids.p, d_out_rows.p,
                                                  d_out_streams.p, d_err.p);
        };

        for (unsigned w = 0u; w < opts.warmup; ++w) {
            float dummy = 0.0f;
            if (!timed_launch(run_fp32, dummy) || !timed_launch(run_bf16, dummy) ||
                !timed_launch(run_red3, dummy)) {
                return false;
            }
        }
        std::vector<float> t_f32(opts.reps, 0.0f);
        std::vector<float> t_bf16(opts.reps, 0.0f);
        std::vector<float> t_red3(opts.reps, 0.0f);
        for (unsigned rep = 0u; rep < opts.reps; ++rep) {
            if ((rep & 1u) == 0u) {
                if (!timed_launch(run_fp32, t_f32[rep]) || !timed_launch(run_bf16, t_bf16[rep]) ||
                    !timed_launch(run_red3, t_red3[rep])) {
                    return false;
                }
            } else {
                if (!timed_launch(run_bf16, t_bf16[rep]) || !timed_launch(run_fp32, t_f32[rep]) ||
                    !timed_launch(run_red3, t_red3[rep])) {
                    return false;
                }
            }
        }
        u32 runtime_err = kGStatusInvalid;
        if (!d_err.copy_to(&runtime_err, 1u) || runtime_err != kGStatusOk) {
            std::fprintf(stderr, "softmax timing runtime error S=%u err=%u\n", s, runtime_err);
            return false;
        }
        std::printf("RESULT softmax S=%u K=%u V=%u v_local=%u reps=%u warmup=%u flush_mb=%u "
                    "fp32_r0_ms=%.6f bf16_r0_ms=%.6f reduce3_ms=%.6f "
                    "fp32_min=%.6f fp32_max=%.6f bf16_min=%.6f bf16_max=%.6f "
                    "red3_min=%.6f red3_max=%.6f peak_mib=%.3f correct=1\n",
                    s, k, kVocabTotal, v0_len, opts.reps, opts.warmup, opts.flush_mb,
                    median_f32(t_f32), median_f32(t_bf16), median_f32(t_red3),
                    min_f32(t_f32), max_f32(t_f32), min_f32(t_bf16), max_f32(t_bf16),
                    min_f32(t_red3), max_f32(t_red3),
                    static_cast<double>(mem.peak) / (1024.0 * 1024.0));
    }
    return true;
}

} // namespace halomesh::track4_gpu_bench

int main(int argc, char **argv) {
    using namespace halomesh::track4_gpu;
    using namespace halomesh::track4_gpu_bench;

    Options opts;
    if (!parse_options(argc, argv, opts)) {
        usage(argv[0]);
        return 2;
    }

    MemTracker mem;
    StreamGuard stream_guard;
    EventGuard ev_start, ev_stop;
    if (!stream_guard.create() || !ev_start.create() || !ev_stop.create()) return 1;

    // Run ALL parity suites strictly BEFORE allocating flush buffer or starting timing.
    if (!run_g_parity_suite(mem, stream_guard.stream) || g_parity_failures != 0) {
        std::fprintf(stderr, "G parity suite failed (%d failures)\n", g_parity_failures);
        return 1;
    }
    const size_t g_parity_peak = mem.peak;
    std::printf("BENCH_ALLOC phase=parity_g peak_mib=%.3f static_budget_mib=%.3f "
                "limit_mib=%.3f\n",
                static_cast<double>(g_parity_peak) / (1024.0 * 1024.0),
                static_cast<double>(kBudgetPhase1TotalBytes) / (1024.0 * 1024.0),
                static_cast<double>(kMemoryCapBytes) / (1024.0 * 1024.0));

    if (!run_softmax_and_soa_parity_suite(mem, stream_guard.stream) || g_parity_failures != 0) {
        std::fprintf(stderr, "softmax parity suite failed (%d failures)\n", g_parity_failures);
        return 1;
    }
    const size_t parity_peak = mem.peak;
    std::printf("BENCH_ALLOC phase=parity_softmax peak_mib=%.3f static_budget_mib=%.3f "
                "limit_mib=%.3f\n",
                static_cast<double>(parity_peak) / (1024.0 * 1024.0),
                static_cast<double>(kBudgetPhase2TotalBytes) / (1024.0 * 1024.0),
                static_cast<double>(kMemoryCapBytes) / (1024.0 * 1024.0));

    const size_t flush_bytes = size_t(opts.flush_mb) * 1024u * 1024u;
    const size_t flush_words = flush_bytes / sizeof(u32);
    DevBuf<u32> d_flush, d_sink;
    if (flush_words > 0u) {
        if (!d_flush.alloc(mem, flush_words) || !d_sink.alloc(mem, 1u) ||
            !check_hip(hipMemsetAsync(d_flush.p, 0, flush_bytes, stream_guard.stream),
                       "flush memset") ||
            !check_hip(hipMemsetAsync(d_sink.p, 0, sizeof(u32), stream_guard.stream),
                       "sink memset") ||
            !check_hip(hipStreamSynchronize(stream_guard.stream), "flush init sync")) {
            return 1;
        }
    }
    if (!run_g_timing(opts, mem, stream_guard.stream, d_flush, d_sink, ev_start, ev_stop)) {
        std::fprintf(stderr, "G timing failed\n");
        return 1;
    }
    if (!run_softmax_timing(opts, mem, stream_guard.stream, d_flush, d_sink, ev_start, ev_stop)) {
        std::fprintf(stderr, "softmax timing failed\n");
        return 1;
    }
    const size_t overall_peak = mem.peak;
    std::printf("BENCH_ALLOC phase=timing_complete overall_peak_mib=%.3f limit_mib=%.3f\n",
                static_cast<double>(overall_peak) / (1024.0 * 1024.0),
                static_cast<double>(kMemoryCapBytes) / (1024.0 * 1024.0));

    const bool pass = (g_parity_failures == 0 && overall_peak < kMemoryCapBytes);
    std::printf("SUMMARY parity_cases=%d parity_failures=%d max_ulp_f32=%u max_abs_f32=%.3e "
                "max_abs_f64=%.3e peak_mib=%.3f limit_mib=%.3f %s\n",
                g_parity_cases, g_parity_failures, g_max_ulp_vs_cpu_f32,
                static_cast<double>(g_max_abs_vs_cpu_f32), g_max_abs_vs_f64,
                static_cast<double>(overall_peak) / (1024.0 * 1024.0),
                static_cast<double>(kMemoryCapBytes) / (1024.0 * 1024.0), pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
