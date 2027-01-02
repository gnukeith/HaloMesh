// LD-DEC29: gfx1151 DSA prefill microbench + parity gate (Arm A DPP vs Arm B
// WMMA S=1/S=4, row-sparse + shared 16-row tile lists, F16/FP8-row/FP8-block).
//
// Build (dev/build host):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
//     -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     -fhip-fp32-correctly-rounded-divide-sqrt --offload-arch=gfx1151 -I. \
//     -o flash_prefill_dsa_bench flash_prefill_dsa_bench.hip -lamdhip64
// Offline ISA audit (no hipcc/GPU):
//   /usr/lib64/rocm/llvm/bin/amdclang++ -O3 -DNDEBUG -std=c++20 \
//     -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     -fhip-fp32-correctly-rounded-divide-sqrt -x hip \
//     --offload-arch=gfx1151 --rocm-path=/usr -I. -c \
//     flash_prefill_dsa_bench.hip -o /tmp/lddec29_bench.o

#include <hip/hip_runtime.h>

#include "flash_prefill_dsa_gfx1151.hip"
#include "flash_prefill_dsa_gate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

using namespace fpdsa;
using namespace fpdsa_gate;

namespace {

constexpr double kPeakF16Tflops = 59.4;
constexpr double kMeasuredDramGbps = 212.0;

// ---------------------------------------------------------------------------
// CLI / memory tracker / buffers.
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
constexpr unsigned kMaxFlushMb = 256u;

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed reps per arm, 1..%u (default %u)\n"
        "  --warmup N    warmup iterations per arm, 0..%u (default %u)\n"
        "  --flush-mb N  cache flush MiB before every timed launch, 0..%u (default %u)\n"
        "  --help        print this help and exit\n",
        prog, kMaxReps, kDefaultReps, kMaxWarmup, kDefaultWarmup, kMaxFlushMb,
        kDefaultFlushMb);
}

[[noreturn]] void arg_error(const char* what, const char* detail, const char* prog) {
    std::fprintf(stderr, "BENCH_ARG_ERROR %s%s%s\n", what, detail ? " " : "",
                 detail ? detail : "");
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
        unsigned lo = 0u, hi = 0u;
        if (std::strcmp(arg, "--reps") == 0) { dst = &a.reps; lo = 1u; hi = kMaxReps; }
        else if (std::strcmp(arg, "--warmup") == 0) { dst = &a.warmup; lo = 0u; hi = kMaxWarmup; }
        else if (std::strcmp(arg, "--flush-mb") == 0) { dst = &a.flush_mb; lo = 0u; hi = kMaxFlushMb; }
        else arg_error("unknown_argument", arg, argv[0]);
        if (i + 1 >= argc) arg_error("missing_value", arg, argv[0]);
        const char* val = argv[++i];
        if (!parse_u32_strict(val, lo, hi, *dst))
            arg_error("invalid_value", arg, argv[0]);
    }
    return a;
}

struct MemTracker {
    size_t cur = 0u, peak = 0u, limit;
    explicit MemTracker(size_t lim) : limit(lim) {}
    bool add(size_t bytes) {
        if (bytes == 0u) return true;
        if (bytes >= limit || cur > limit - bytes) {
            std::fprintf(stderr, "MEM_BUDGET_ERROR current=%zu add=%zu limit=%zu\n",
                         cur, bytes, limit);
            return false;
        }
        cur += bytes;
        if (cur > peak) peak = cur;
        return true;
    }
    void sub(size_t bytes) {
        if (bytes > cur) { std::fprintf(stderr, "MEM_TRACK_INTERNAL_ERROR\n"); cur = 0u; }
        else cur -= bytes;
    }
};

bool check_hip(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "HIP_ERROR during %s: %s\n", what, hipGetErrorString(e));
    return false;
}

void note_teardown(StickyTeardown* td, hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    if (td) td->fail();
    std::fprintf(stderr, "HIP_TEARDOWN_ERROR during %s: %s\n", what,
                 hipGetErrorString(e));
}

template <class T>
struct HostBuf {
    std::unique_ptr<T[]> ptr;
    size_t count = 0u, bytes = 0u;
    MemTracker* tracker = nullptr;
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    ~HostBuf() { release(); }
    bool alloc(MemTracker& tr, size_t n) {
        release();
        const size_t nb = n * sizeof(T);
        if (nb == 0u || !tr.add(nb)) return false;
        T* p = new (std::nothrow) T[n];
        if (!p) { tr.sub(nb); std::fprintf(stderr, "HOST_ALLOC_FAIL %zu\n", nb); return false; }
        ptr.reset(p);
        count = n; bytes = nb; tracker = &tr;
        return true;
    }
    void release() {
        if (tracker) { tracker->sub(bytes); tracker = nullptr; }
        ptr.reset(); count = 0; bytes = 0;
    }
    T* data() { return ptr.get(); }
    const T* data() const { return ptr.get(); }
};

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t count = 0u, bytes = 0u;
    MemTracker* tracker = nullptr;
    StickyTeardown* teardown = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { release(); }
    bool alloc(MemTracker& tr, size_t n, const char* what, StickyTeardown& td) {
        release();
        const size_t nb = n * sizeof(T);
        if (nb == 0u || !tr.add(nb)) return false;
        void* raw = nullptr;
        const hipError_t e = hipMalloc(&raw, nb);
        if (e != hipSuccess) {
            tr.sub(nb);
            std::fprintf(stderr, "HIP_MALLOC_FAIL %s %zu: %s\n", what, nb, hipGetErrorString(e));
            return false;
        }
        p = static_cast<T*>(raw);
        count = n; bytes = nb; tracker = &tr; teardown = &td;
        return true;
    }
    void release() {
        if (p) {
            T* raw = p;
            p = nullptr;
            const hipError_t e = hipFree(raw);
            if (e != hipSuccess) note_teardown(teardown, e, "hipFree");
        }
        if (tracker) { tracker->sub(bytes); tracker = nullptr; }
        teardown = nullptr;
        count = 0; bytes = 0;
    }
};

struct HostBuffers {
    HostBuf<float> q, out_a, out_b, out_s, emu;
    HostBuf<double> ref64;
    HostBuf<uint8_t> kv;
    HostBuf<int> idx;
    HostBuf<State> states;
};
struct DevBuffers {
    DevBuf<float> q, out_a, out_b, out_s;
    DevBuf<uint8_t> kv;
    DevBuf<int> idx;
    DevBuf<State> states;
    DevBuf<uint32_t> flush, sink;
    DevBuf<unsigned> err;
};

bool alloc_buffers(MemTracker& mem, const TrackedPlan& plan, HostBuffers& h,
                   DevBuffers& d, StickyTeardown& td) {
    const size_t flush_words = plan.dev_n > 9 ? plan.dev[9] / sizeof(uint32_t) : 0u;
    if (!h.q.alloc(mem, kOutElts) || !h.out_a.alloc(mem, kOutElts) ||
        !h.out_b.alloc(mem, kOutElts) || !h.out_s.alloc(mem, kOutElts) ||
        !h.emu.alloc(mem, kOutElts) || !h.ref64.alloc(mem, 16 * H * D) ||
        !h.kv.alloc(mem, size_t(kKvRows) * sizeof(F16)) ||
        !h.idx.alloc(mem, kIdxElts) || !h.states.alloc(mem, kStateElts))
        return false;
    if (!d.q.alloc(mem, kOutElts, "q", td) || !d.out_a.alloc(mem, kOutElts, "out_a", td) ||
        !d.out_b.alloc(mem, kOutElts, "out_b", td) ||
        !d.out_s.alloc(mem, kOutElts, "out_s", td) ||
        !d.kv.alloc(mem, size_t(kKvRows) * sizeof(F16), "kv", td) ||
        !d.idx.alloc(mem, kIdxElts, "idx", td) ||
        !d.states.alloc(mem, kStateElts, "states", td) ||
        !d.sink.alloc(mem, 1u, "sink", td) || !d.err.alloc(mem, 1u, "err", td))
        return false;
    if (flush_words > 0u && !d.flush.alloc(mem, flush_words, "flush", td)) return false;
    // Plan sizes and alloc_buffers must stay in lockstep.
    if (mem.cur != plan.total) {
        std::fprintf(stderr, "MEM_PLAN_MISMATCH tracked=%zu plan=%zu\n", mem.cur, plan.total);
        return false;
    }
    return true;
}

struct EventGuard {
    hipEvent_t ev = nullptr;
    StickyTeardown* teardown = nullptr;
    ~EventGuard() {
        if (ev) {
            hipEvent_t h = ev;
            ev = nullptr;
            const hipError_t e = hipEventDestroy(h);
            if (e != hipSuccess) note_teardown(teardown, e, "hipEventDestroy");
        }
    }
    bool create(const char* what, StickyTeardown& td) {
        teardown = &td;
        return check_hip(hipEventCreate(&ev), what);
    }
};

__global__ __launch_bounds__(256) void bench_flush_kernel(const uint32_t* buf,
                                                          size_t words,
                                                          uint32_t* sink) {
    const uint32_t tid = threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + tid; i < words; i += stride)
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

bool launch_flush(DevBuffers& d, bool enabled) {
    if (!enabled || d.flush.p == nullptr || d.flush.count == 0u) return true;
    hipLaunchKernelGGL(bench_flush_kernel, dim3(1024), dim3(256), 0, nullptr,
                       d.flush.p, d.flush.count, d.sink.p);
    return check_hip(hipGetLastError(), "flush launch");
}

bool poison_f32(DevBuf<float>& b, size_t n, uint32_t word, const char* what) {
    return check_hip(hipMemsetD32(b.p, static_cast<int>(word), n), what);
}
bool poison_state(DevBuf<State>& b, size_t n, uint32_t word, const char* what) {
    static_assert(sizeof(State) % sizeof(uint32_t) == 0u, "State word multiple");
    return check_hip(hipMemsetD32(b.p, static_cast<int>(word),
                                  n * (sizeof(State) / sizeof(uint32_t))),
                     what);
}
bool clear_err(DevBuffers& d) {
    return check_hip(hipMemset(d.err.p, 0, sizeof(unsigned)), "clear err");
}
bool read_err(DevBuffers& d, unsigned& e) {
    return check_hip(hipMemcpy(&e, d.err.p, sizeof e, hipMemcpyDeviceToHost), "read err");
}
bool dl_f32(const DevBuf<float>& b, float* dst, size_t n) {
    return check_hip(hipMemcpy(dst, b.p, n * sizeof(float), hipMemcpyDeviceToHost),
                     "download out");
}

// ---------------------------------------------------------------------------
// Host emu helper for one token (strips shared tile list if needed).
// ---------------------------------------------------------------------------
template <class Row>
unsigned emu_token_arm_a(const float* q, const Row* kv, int rows,
                         const int* lists, int m, int n, bool shared, float* out) {
    if (!shared) {
        return arm_a_emu<Row>(q + size_t(m) * H * D, kv, rows, lists + size_t(m) * K,
                              1, n, false, out);
    }
    int tmp[K];
    const int* src = lists + size_t(m / TILE_Q) * K;
    for (int k = 0; k < n; ++k) tmp[k] = src[k];
    return arm_a_emu<Row>(q + size_t(m) * H * D, kv, rows, tmp, 1, n, false, out);
}
template <class Row>
unsigned emu_token_arm_b(const float* q, const Row* kv, int rows,
                         const int* lists, int m, int n, bool shared, int S,
                         State* states, float* out) {
    if (!shared) {
        return wmma_prefill_emu<Row>(q + size_t(m) * H * D, kv, rows,
                                     lists + size_t(m) * K, 1, n, false, S, states, out);
    }
    int tmp[K];
    const int* src = lists + size_t(m / TILE_Q) * K;
    for (int k = 0; k < n; ++k) tmp[k] = src[k];
    return wmma_prefill_emu<Row>(q + size_t(m) * H * D, kv, rows, tmp, 1, n,
                                 false, S, states, out);
}

// ---------------------------------------------------------------------------
// Positive parity: distinct NaN poisons, sticky d_err, strict finite/poison/
// state/FP64 gates shared with host tests (fpdsa_gate::finalize_positive).
// ---------------------------------------------------------------------------
template <class Row>
bool load_case(HostBuffers& h, DevBuffers& d, const Row* kv_h, int rows,
               const float* q_h, int M, const int* idx_h, int n, bool shared) {
    (void)h; (void)n;
    const size_t qn = size_t(M) * H * D;
    const size_t nlists = shared ? size_t((M + TILE_Q - 1) / TILE_Q) : size_t(M);
    return check_hip(hipMemcpy(d.kv.p, kv_h, size_t(rows) * sizeof(Row), hipMemcpyHostToDevice), "upload kv") &&
           check_hip(hipMemcpy(d.q.p, q_h, qn * sizeof(float), hipMemcpyHostToDevice), "upload q") &&
           check_hip(hipMemcpy(d.idx.p, idx_h, nlists * K * sizeof(int), hipMemcpyHostToDevice), "upload idx");
}

template <class Row>
bool launch_b1_sel(bool shared, DevBuffers& d, int rows, int M, int n, int S,
                   float* out, State* states) {
    if (S > 1 && states == nullptr) {
        std::fprintf(stderr, "INTERNAL_NULL_STATES S=%d\n", S);
        return false;
    }
    if (shared)
        return check_hip(launch_wmma<Row, true>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                rows, d.idx.p, M, n, S, out, states, d.err.p),
                         "launch B tile");
    return check_hip(launch_wmma<Row, false>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                             rows, d.idx.p, M, n, S, out, states, d.err.p),
                     "launch B row");
}

template <class Row>
bool run_positive_parity(const Row* kv_h, int rows, const float* q_h,
                         const int* idx_h, int M, int n, bool shared,
                         HostBuffers& h, DevBuffers& d, PosParity& p,
                         bool full_host = true) {
    if (!load_case(h, d, kv_h, rows, q_h, M, idx_h, n, shared)) return false;
    const size_t qn = size_t(M) * H * D;
    // Arm A
    if (!poison_f32(d.out_a, qn, kPoisonA, "poison out_a") || !clear_err(d)) return false;
    if (!check_hip(launch_dpp<Row>(d.q.p, reinterpret_cast<const Row*>(d.kv.p), rows,
                                   d.idx.p, M, n, shared, d.out_a.p, d.err.p),
                   "launch Arm A"))
        return false;
    if (!check_hip(hipDeviceSynchronize(), "sync Arm A")) return false;
    if (!read_err(d, p.err_a) || !dl_f32(d.out_a, h.out_a.data(), qn)) return false;
    // Arm B S=1
    if (!poison_f32(d.out_b, qn, kPoisonB1, "poison out_b") || !clear_err(d)) return false;
    if (!launch_b1_sel<Row>(shared, d, rows, M, n, 1, d.out_b.p, nullptr)) return false;
    if (!check_hip(hipDeviceSynchronize(), "sync Arm B1")) return false;
    if (!read_err(d, p.err_b1) || !dl_f32(d.out_b, h.out_b.data(), qn)) return false;
    // Arm B S=4
    if (!poison_f32(d.out_s, qn, kPoisonB4, "poison out_s") ||
        !poison_state(d.states, kStateElts, kPoisonState, "poison states") ||
        !clear_err(d))
        return false;
    if (!launch_b1_sel<Row>(shared, d, rows, M, n, kMaxS, d.out_s.p, d.states.p)) return false;
    if (!check_hip(hipDeviceSynchronize(), "sync Arm B4")) return false;
    if (!read_err(d, p.err_b4) || !dl_f32(d.out_s, h.out_s.data(), qn)) return false;
    if (!check_hip(hipMemcpy(h.states.data(), d.states.p,
                             size_t(kMaxS) * size_t(M) * H * sizeof(State),
                             hipMemcpyDeviceToHost),
                   "download states"))
        return false;
    p.state_required = true;
    p.states = validate_states(h.states.data(), kMaxS, M, kPoisonState);

    // Host emu: full M<=16 when requested, else spot {0, M/2, M-1}.
    std::vector<int> mlist;
    if (full_host && M <= 16) {
        mlist.reserve(M);
        for (int m = 0; m < M; ++m) mlist.push_back(m);
    } else {
        mlist = {0, M / 2, M - 1};
        std::sort(mlist.begin(), mlist.end());
        mlist.erase(std::unique(mlist.begin(), mlist.end()), mlist.end());
    }
    p.spot_tokens = int(mlist.size());
    p.emu_ok = true;
    p.emu_cmp_ok = true;
    p.nf_da_ref = p.nf_db1_ref = p.nf_db4_ref = 0u;
    double ea = 0.0, eb1 = 0.0, eb4 = 0.0;
    for (int m : mlist) {
        const size_t off = size_t(m) * H * D;
        float* dst = h.emu.data() + off;
        unsigned e1 = emu_token_arm_a<Row>(q_h, kv_h, rows, idx_h, m, n, shared, dst);
        if (e1 != ok) { p.emu_ok = false; continue; }
        Diff da_ref;
        p.emu_cmp_ok = compare_arrays(dst, h.out_a.data() + off, size_t(H) * D, da_ref) &&
                       p.emu_cmp_ok;
        p.nf_da_ref += da_ref.nonfinite;
        ea = std::max(ea, da_ref.max_abs);
        unsigned e2 = emu_token_arm_b<Row>(q_h, kv_h, rows, idx_h, m, n, shared, 1, nullptr, dst);
        if (e2 != ok) { p.emu_ok = false; continue; }
        Diff db1_ref;
        p.emu_cmp_ok = compare_arrays(dst, h.out_b.data() + off, size_t(H) * D, db1_ref) &&
                       p.emu_cmp_ok;
        p.nf_db1_ref += db1_ref.nonfinite;
        eb1 = std::max(eb1, db1_ref.max_abs);
        unsigned e4 = emu_token_arm_b<Row>(q_h, kv_h, rows, idx_h, m, n, shared, kMaxS,
                                           h.states.data(), dst);
        if (e4 != ok) { p.emu_ok = false; continue; }
        Diff db4_ref;
        p.emu_cmp_ok = compare_arrays(dst, h.out_s.data() + off, size_t(H) * D, db4_ref) &&
                       p.emu_cmp_ok;
        p.nf_db4_ref += db4_ref.nonfinite;
        eb4 = std::max(eb4, db4_ref.max_abs);
    }
    p.a_vs_emu = float(ea);
    p.b1_vs_emu = float(eb1);
    p.b4_vs_emu = float(eb4);

    // FP64 reference on token 0: required on every positive case (fail closed).
    p.fp64_checked = false;
    p.fp64_ok = false;
    if (rows >= 8 && n <= K) {
        const int* l0 = idx_h;
        std::vector<int> tmp;
        if (shared) {
            tmp.assign(idx_h, idx_h + n);
            l0 = tmp.data();
        }
        unsigned e64 = serial_ref_fp64<Row>(q_h, kv_h, rows, l0, 1, n, false,
                                            h.ref64.data());
        bool ref_finite = true;
        for (int i = 0; i < H * D; ++i)
            if (!std::isfinite(h.ref64.data()[i])) ref_finite = false;
        p.fp64_checked = true;
        p.fp64_ok = (e64 == ok) && ref_finite;
        if (p.fp64_ok) {
            double mx = 0.0;
            for (int i = 0; i < H * D; ++i)
                mx = std::max(mx, std::fabs(double(h.out_b.data()[i]) - h.ref64.data()[i]));
            p.b1_vs_fp64 = float(mx);
        }
    }

    finalize_positive(p, h.out_a.data(), h.out_b.data(), h.out_s.data(), qn);
    return true;
}

// ---------------------------------------------------------------------------
// Negative / special-phase helpers.
// ---------------------------------------------------------------------------
struct ErrPack { unsigned a = 0u, b1 = 0u, b4 = 0u; };

template <class Row>
bool run_err_case(const Row* kv_h, int rows, const float* q_h, const int* idx_h,
                  int M, int n, bool shared, HostBuffers& h, DevBuffers& d,
                  ErrPack& ep, bool download_b1 = false) {
    (void)h;
    if (!load_case(h, d, kv_h, rows, q_h, M, idx_h, n, shared)) return false;
    const size_t qn = size_t(M) * H * D;
    auto one = [&](int arm, unsigned& e) -> bool {
        if (!clear_err(d)) return false;
        if (arm == 0) {
            if (!poison_f32(d.out_a, qn, kPoisonA, "poison a")) return false;
            if (!check_hip(launch_dpp<Row>(d.q.p, reinterpret_cast<const Row*>(d.kv.p), rows,
                                           d.idx.p, M, n, shared, d.out_a.p, d.err.p),
                           "neg A"))
                return false;
        } else if (arm == 1) {
            if (!poison_f32(d.out_b, qn, kPoisonB1, "poison b1")) return false;
            if (!shared) {
                if (!check_hip(launch_wmma<Row, false>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                       rows, d.idx.p, M, n, 1, d.out_b.p,
                                                       nullptr, d.err.p), "neg B1 row"))
                    return false;
            } else {
                if (!check_hip(launch_wmma<Row, true>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                      rows, d.idx.p, M, n, 1, d.out_b.p,
                                                      nullptr, d.err.p), "neg B1 tile"))
                    return false;
            }
        } else {
            if (!poison_f32(d.out_s, qn, kPoisonB4, "poison b4")) return false;
            if (!shared) {
                if (!check_hip(launch_wmma<Row, false>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                       rows, d.idx.p, M, n, kMaxS, d.out_s.p,
                                                       d.states.p, d.err.p), "neg B4 row"))
                    return false;
            } else {
                if (!check_hip(launch_wmma<Row, true>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                      rows, d.idx.p, M, n, kMaxS, d.out_s.p,
                                                      d.states.p, d.err.p), "neg B4 tile"))
                    return false;
            }
        }
        if (!check_hip(hipDeviceSynchronize(), "neg sync")) return false;
        return read_err(d, e);
    };
    if (!one(0, ep.a) || !one(1, ep.b1) || !one(2, ep.b4)) return false;
    if (download_b1) {
        if (!dl_f32(d.out_b, h.out_b.data(), qn)) return false;
    }
    return true;
}

inline uint16_t hbits(float v) { return f32_to_f16_bits(v); }

template <class Row>
void set_row_val(Row& r, int i, float v) {
    if constexpr (Row::blocks == 0) {
        r.data[i] = hbits(v);
    } else {
        // e4m3 encode of {0, 1, 15, -15}
        uint8_t code = 0x00;
        if (v == 1.0f) code = 0x38;
        else if (v == 15.0f) code = 0x57;
        else if (v == -15.0f) code = 0xd7;
        r.data[i] = code;
    }
}

template <class Row>
bool run_specials(const char* fmt, HostBuffers& h, DevBuffers& d, bool& all_ok) {
    // ---- Sharp peak (single dominant score -> output == V_peak pattern).
    {
        std::vector<float> q;
        std::vector<Row> kv;
        std::vector<int> idx;
        make_sharp_peak_ptr<Row>(h.q.data(), reinterpret_cast<Row*>(h.kv.data()),
                                 h.idx.data(), 16, 8);
        q.assign(h.q.data(), h.q.data() + size_t(16) * H * D);
        kv.assign(reinterpret_cast<Row*>(h.kv.data()),
                  reinterpret_cast<Row*>(h.kv.data()) + 8);
        idx.assign(h.idx.data(), h.idx.data() + size_t(16) * K);
        for (int mode = 0; mode < 2; ++mode) {
            const bool shared = mode == 1;
            PosParity p;
            if (!run_positive_parity<Row>(kv.data(), 8, q.data(), idx.data(), 16, K,
                                          shared, h, d, p, false))
                return false;
            // Validate output matches V pattern row0: 1+((d+3)%7).
            double max_b = 0.0;
            bool all_fin = true;
            for (int m = 0; m < 16; ++m)
                for (int hh = 0; hh < H; ++hh)
                    for (int dd = 0; dd < D; ++dd) {
                        const float want = float(1 + ((dd + 3) % 7));
                        const size_t i = (size_t(m) * H + hh) * D + dd;
                        const float got = h.out_b.data()[i];
                        if (!std::isfinite(got)) { all_fin = false; continue; }
                        max_b = std::max(max_b, std::fabs(double(got) - want));
                    }
            const bool ok = p.ok && all_fin && max_b <= 1e-3 &&
                            p.err_a == 0 && p.err_b1 == 0 && p.err_b4 == 0;
            if (!ok) all_ok = false;
            std::printf("SHARP fmt=%s mode=%s max_abs_B_vs_V=%.3e max_abs_A_vs_B1=%.3e "
                        "B1_vs_emu=%.3e B4_vs_emu=%.3e B1_vs_fp64=%.3e "
                        "b1_poison=%zu b4_poison=%zu states=%s verdict=%s\n",
                        fmt, shared ? "tile" : "row", max_b, p.a_vs_b1, p.b1_vs_emu,
                        p.b4_vs_emu, p.b1_vs_fp64, p.poison_b1, p.poison_b4,
                        bool_word(p.states.ok()), bool_word(ok));
        }
    }
    // ---- Base fixture for negative controls.
    const int rows = 64, M = 4, n = 32;
    std::vector<Row> kv(rows);
    fill_kv<Row>(kv, 900u);
    std::vector<float> q(size_t(M) * H * D);
    fill_q(q, 901u);
    std::vector<int> idx;
    fill_indices(idx, M, n, rows, false, 902u);
    auto report_neg = [&](const char* name, const ErrPack& ep, unsigned mask,
                          bool exact_empty) {
        auto good = [&](unsigned e) {
            return exact_empty ? (e == empty) : ((e & mask) != 0u);
        };
        const bool ok = good(ep.a) && good(ep.b1) && good(ep.b4);
        if (!ok) all_ok = false;
        std::printf("NEG fmt=%s case=%s err_a=0x%x err_b1=0x%x err_b4=0x%x verdict=%s\n",
                    fmt, name, ep.a, ep.b1, ep.b4, ok ? "PASS" : "FAIL");
    };
    {
        // OOB index = rows and < -1.
        for (int badv : {rows, -2}) {
            auto ii = idx;
            ii[3] = badv;
            ErrPack ep;
            if (!run_err_case<Row>(kv.data(), rows, q.data(), ii.data(), M, n, false,
                                   h, d, ep, true))
                return false;
            const size_t qn_oob = size_t(M) * H * D;
            size_t nf_b1 = 0u, poison_b1 = 0u;
            count_output_issues(h.out_b.data(), qn_oob, kPoisonB1, nf_b1, poison_b1);
            const bool written = nf_b1 == 0u && poison_b1 == 0u;
            const char* nm = badv == rows ? "oob_rows" : "oob_neg2";
            report_neg(nm, ep, invalid, false);
            std::printf("NEG fmt=%s case=%s written_check=%s b1_nf=%zu b1_poison=%zu\n",
                        fmt, nm, bool_word(written), nf_b1, poison_b1);
            if (!written) all_ok = false;
        }
        // Empty: n=0 and all -1.
        ErrPack ep;
        if (!run_err_case<Row>(kv.data(), rows, q.data(), idx.data(), M, 0, false, h, d, ep))
            return false;
        report_neg("empty_n0", ep, empty, true);
        auto ei = idx;
        for (auto& v : ei) v = -1;
        if (!run_err_case<Row>(kv.data(), rows, q.data(), ei.data(), M, n, false, h, d, ep))
            return false;
        report_neg("empty_all_neg1", ep, empty, true);
        // Shared-tile OOB/empty too.
        std::vector<int> it;
        fill_indices(it, M, n, rows, true, 903u);
        auto it_bad = it;
        it_bad[5] = rows;
        if (!run_err_case<Row>(kv.data(), rows, q.data(), it_bad.data(), M, n, true, h, d, ep))
            return false;
        report_neg("tile_oob", ep, invalid, false);
        // Q NaN.
        auto qn = q;
        qn[0] = NAN;
        if (!run_err_case<Row>(kv.data(), rows, qn.data(), idx.data(), M, n, false, h, d, ep))
            return false;
        report_neg("q_nan", ep, nonfinite, false);
        // K Inf / V Inf (F16) or bad scale / e4m3 NaN (FP8) on selected row.
        const int hit = idx[2];
        if constexpr (Row::blocks == 0) {
            auto kvi = kv;
            kvi[hit].data[3] = 0x7c00u;
            if (!run_err_case<Row>(kvi.data(), rows, q.data(), idx.data(), M, n, false, h, d, ep))
                return false;
            report_neg("k_inf", ep, nonfinite, false);
            auto kvv = kv;
            kvv[hit].data[D + 3] = 0x7c00u;
            if (!run_err_case<Row>(kvv.data(), rows, q.data(), idx.data(), M, n, false, h, d, ep))
                return false;
            report_neg("v_inf", ep, nonfinite, false);
        } else {
            for (float bs : {0.0f, -1.0f, INFINITY, NAN}) {
                auto kvk = kv;
                kvk[hit].scale[0] = bs;
                if (!run_err_case<Row>(kvk.data(), rows, q.data(), idx.data(), M, n, false, h, d, ep))
                    return false;
                report_neg("k_bad_scale", ep, nonfinite, false);
                auto kvv = kv;
                kvv[hit].scale[Row::blocks - 1] = bs;
                if (!run_err_case<Row>(kvv.data(), rows, q.data(), idx.data(), M, n, false, h, d, ep))
                    return false;
                report_neg("v_bad_scale", ep, nonfinite, false);
            }
            auto kvn = kv;
            kvn[hit].data[0] = 0x7fu;
            if (!run_err_case<Row>(kvn.data(), rows, q.data(), idx.data(), M, n, false, h, d, ep))
                return false;
            report_neg("e4m3_nan", ep, nonfinite, false);
        }
        // Sticky d_err: OOB leaves invalid set; clean launch without clear keeps it.
        auto iib = idx;
        iib[1] = rows;
        if (!run_err_case<Row>(kv.data(), rows, q.data(), iib.data(), M, n, false, h, d, ep))
            return false;
        // Now launch B1 clean WITHOUT clear_err.
        if (!load_case(h, d, kv.data(), rows, q.data(), M, idx.data(), n, false)) return false;
        if (!check_hip(launch_wmma<Row, false>(d.q.p, reinterpret_cast<const Row*>(d.kv.p), rows,
                                               d.idx.p, M, n, 1, d.out_b.p, nullptr, d.err.p),
                       "sticky clean B1"))
            return false;
        if (!check_hip(hipDeviceSynchronize(), "sticky sync")) return false;
        unsigned es = 0u;
        if (!read_err(d, es)) return false;
        const bool sticky_ok = (es & invalid) != 0u;
        if (!sticky_ok) all_ok = false;
        std::printf("NEG fmt=%s case=sticky_err err=0x%x verdict=%s\n", fmt, es,
                    sticky_ok ? "PASS" : "FAIL");
    }
    // ---- WMMA F16 subnormal probes (V input and P input subnormal).
    {
        const int Mr = 1, rows_p = 2, n_p = 16;
        struct ProbeRun {
            bool launched = false;
            size_t nonfinite = 0u;
            size_t poison = 0u;
        };
        auto run_probe = [&](const std::vector<float>& qp, const std::vector<Row>& kvp,
                             const std::vector<int>& ip, std::vector<float>& out) -> ProbeRun {
            ProbeRun r;
            if (!load_case(h, d, kvp.data(), rows_p, qp.data(), Mr, ip.data(), n_p, false))
                return r;
            if (!clear_err(d) ||
                !poison_f32(d.out_b, size_t(Mr) * H * D, kPoisonB1, "probe poison"))
                return r;
            if (!check_hip(launch_wmma<Row, false>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                   rows_p, d.idx.p, Mr, n_p, 1, d.out_b.p,
                                                   nullptr, d.err.p),
                           "probe launch"))
                return r;
            if (!check_hip(hipDeviceSynchronize(), "probe sync")) return r;
            unsigned e = 0;
            if (!read_err(d, e)) return r;
            out.assign(size_t(H) * D, 0.0f);
            if (!dl_f32(d.out_b, out.data(), size_t(H) * D)) return r;
            count_output_issues(out.data(), size_t(H) * D, kPoisonB1, r.nonfinite, r.poison);
            r.launched = (e == 0u);
            return r;
        };
        // V subnormal input: single key, p=1, V = 2^-20 (F16 subnormal 0x0010).
        {
            std::vector<float> qp(size_t(H) * D, 0.0f);
            for (int hh = 0; hh < H; ++hh) qp[size_t(hh) * D] = 1.0f;
            std::vector<Row> kvp(rows_p);
            for (auto& r : kvp) {
                if constexpr (Row::blocks == 0) {
                    for (auto& x : r.data) x = 0;
                } else {
                    for (auto& x : r.data) x = 0;
                    for (int b = 0; b < Row::blocks; ++b) r.scale[b] = 1.0f;
                }
            }
            set_row_val(kvp[0], 0, 1.0f);
            if constexpr (Row::blocks == 0) {
                for (int dd = 0; dd < D; ++dd) kvp[0].data[D + dd] = 0x0010u;  // 2^-20
            } else {
                for (int dd = 0; dd < D; ++dd) set_row_val(kvp[0], D + dd, 1.0f);
                for (int b = 0; b < Row::blocks; ++b)
                    kvp[0].scale[b] = (b < Row::blocks / 2) ? 1.0f : std::ldexp(1.0f, -20);
            }
            std::vector<int> ip(size_t(Mr) * K, -1);
            ip[0] = 0;
            std::vector<float> out;
            const ProbeRun pr = run_probe(qp, kvp, ip, out);
            const bool clean = pr.launched && pr.nonfinite == 0u && pr.poison == 0u;
            const float want = std::ldexp(1.0f, -20);
            double max_pres = 0.0, max_zero = 0.0;
            for (float v : out) {
                if (!std::isfinite(v)) { max_pres = INFINITY; max_zero = INFINITY; break; }
                max_pres = std::max(max_pres, std::fabs(double(v) - want));
                max_zero = std::max(max_zero, std::fabs(double(v)));
            }
            const bool preserved = clean && max_pres <= 1e-12;
            const bool ftz = clean && max_zero == 0.0;
            const bool ok = preserved || ftz;
            if (!ok) all_ok = false;
            std::printf("SUB_PROBE fmt=%s probe=v_sub denorm=%s value=%.6e b1_nf=%zu "
                        "b1_poison=%zu verdict=%s\n",
                        fmt, preserved ? "preserved" : (ftz ? "ftz" : "bad"),
                        double(out.empty() ? 0.0f : out[0]), pr.nonfinite, pr.poison,
                        bool_word(ok));
        }
        // P subnormal input: two keys, scores 0 and -15 -> p1 = 5*2^-24.
        {
            std::vector<float> qp(size_t(H) * D, 0.0f);
            for (int hh = 0; hh < H; ++hh) qp[size_t(hh) * D] = 16.0f;
            std::vector<Row> kvp(rows_p);
            for (auto& r : kvp) {
                if constexpr (Row::blocks == 0) {
                    for (auto& x : r.data) x = 0;
                } else {
                    for (auto& x : r.data) x = 0;
                    for (int b = 0; b < Row::blocks; ++b) r.scale[b] = 1.0f;
                }
            }
            // row0: score 0, V=0. row1: K[0]=-15 -> score -15, V=1.
            set_row_val(kvp[1], 0, -15.0f);
            for (int dd = 0; dd < D; ++dd) set_row_val(kvp[1], D + dd, 1.0f);
            std::vector<int> ip(size_t(Mr) * K, -1);
            ip[0] = 0;
            ip[1] = 1;
            std::vector<float> out;
            const ProbeRun pr = run_probe(qp, kvp, ip, out);
            const bool clean = pr.launched && pr.nonfinite == 0u && pr.poison == 0u;
            // Expected preserved p1_f16 = 5*2^-24 / (1 + p1) with p1=5*2^-24,
            // using deterministic splitk_exp(-15).
            const float p1_exact = splitk_exp(-15.0f);
            const float p1_f16 = half(f32_to_f16_bits(p1_exact));
            const float want = p1_f16 / (1.0f + p1_exact);
            double max_pres = 0.0, max_zero = 0.0;
            for (float v : out) {
                if (!std::isfinite(v)) { max_pres = INFINITY; max_zero = INFINITY; break; }
                max_pres = std::max(max_pres, std::fabs(double(v) - double(want)) / double(want));
                max_zero = std::max(max_zero, std::fabs(double(v)));
            }
            const bool preserved = clean && max_pres <= 0.02;
            const bool ftz = clean && max_zero == 0.0;
            const bool ok = preserved || ftz;
            if (!ok) all_ok = false;
            std::printf("SUB_PROBE fmt=%s probe=p_sub denorm=%s value=%.6e want=%.6e "
                        "b1_nf=%zu b1_poison=%zu verdict=%s\n",
                        fmt, preserved ? "preserved" : (ftz ? "ftz" : "bad"),
                        double(out.empty() ? 0.0f : out[0]), double(want),
                        pr.nonfinite, pr.poison, bool_word(ok));
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Timing + RESULT line.
// ---------------------------------------------------------------------------
struct TimeStats {
    double median = 0.0, mean = 0.0, min = 0.0, max = 0.0;
};
TimeStats stats_of(std::vector<double> v) {
    TimeStats s;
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

template <class Launch>
bool timed_one(Launch&& launch, DevBuffers& d, bool flush_enabled,
               EventGuard& ev_s, EventGuard& ev_e, double& ms) {
    if (!launch_flush(d, flush_enabled)) return false;
    if (!check_hip(hipEventRecord(ev_s.ev, nullptr), "event start")) return false;
    if (!check_hip(launch(), "timed launch")) return false;
    if (!check_hip(hipEventRecord(ev_e.ev, nullptr), "event stop")) return false;
    if (!check_hip(hipEventSynchronize(ev_e.ev), "event sync")) return false;
    float msf = 0.0f;
    if (!check_hip(hipEventElapsedTime(&msf, ev_s.ev, ev_e.ev), "event elapsed")) return false;
    ms = double(msf);
    return check_hip(hipGetLastError(), "post launch err");
}

template <class Row>
bool run_format(const char* fmt, const Args& args, HostBuffers& h, DevBuffers& d,
                EventGuard& ev_s, EventGuard& ev_e, bool& all_parity, bool& all_speed) {
    Row* kv_h = reinterpret_cast<Row*>(h.kv.data());
    const int rows = kKvRows;
    fill_kv_ptr<Row>(kv_h, rows, 0x1000u);
    const uint64_t kv_fp_seed = kv_fingerprint(kv_h, rows, sizeof(Row));

    // Specials (sharp peak, negatives, subnormal probes) once per format.
    if (!run_specials<Row>(fmt, h, d, all_parity)) return false;

    // Specials overwrite the sharp-peak rows in the shared h.kv buffer; restore
    // the timing pool and prove the seed fingerprint matches before any case.
    fill_kv_ptr<Row>(kv_h, rows, 0x1000u);
    const uint64_t kv_fp_timing = kv_fingerprint(kv_h, rows, sizeof(Row));
    if (kv_fp_timing != kv_fp_seed) {
        std::fprintf(stderr, "KV_SEED_MISMATCH fmt=%s before=%016llx after=%016llx\n",
                     fmt, (unsigned long long)kv_fp_seed,
                     (unsigned long long)kv_fp_timing);
        return false;
    }
    std::printf("KV_SEED fmt=%s seed=0x1000 fp=%016llx reseeded_after_specials=1 "
                "match=1 kv_pool_rows=%d kv_pool_bytes=%zu kv_pool_note=MALL_resident\n",
                fmt, (unsigned long long)kv_fp_timing, rows, size_t(rows) * sizeof(Row));

    const int Ms[] = {16, 32, 64, 128};
    for (int mode = 0; mode < 2; ++mode) {
        const bool shared = mode == 1;
        for (int M : Ms) {
            const int n = K;
            const size_t nlists = shared ? size_t((M + TILE_Q - 1) / TILE_Q) : size_t(M);
            fill_q_ptr(h.q.data(), size_t(M) * H * D,
                       0x3000u + uint32_t(M * 17 + mode * 3));
            fill_indices_ptr(h.idx.data(), M, n, rows, shared, 0x4000u + uint32_t(M * 13 + mode * 7));
            const size_t distinct_rows =
                count_distinct_rows(h.idx.data(), int(nlists), n, rows);
            const size_t distinct_kv_bytes = distinct_rows * sizeof(Row);
            PosParity p;
            if (!run_positive_parity<Row>(kv_h, rows, h.q.data(), h.idx.data(), M, n,
                                          shared, h, d, p))
                return false;
            auto launch_a = [&]() -> hipError_t {
                return launch_dpp<Row>(d.q.p, reinterpret_cast<const Row*>(d.kv.p), rows,
                                       d.idx.p, M, n, shared, d.out_a.p, d.err.p);
            };
            auto launch_b1 = [&]() -> hipError_t {
                return shared ? launch_wmma<Row, true>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                       rows, d.idx.p, M, n, 1, d.out_b.p,
                                                       nullptr, d.err.p)
                              : launch_wmma<Row, false>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                        rows, d.idx.p, M, n, 1, d.out_b.p,
                                                        nullptr, d.err.p);
            };
            auto launch_b4 = [&]() -> hipError_t {
                return shared ? launch_wmma<Row, true>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                       rows, d.idx.p, M, n, kMaxS, d.out_s.p,
                                                       d.states.p, d.err.p)
                              : launch_wmma<Row, false>(d.q.p, reinterpret_cast<const Row*>(d.kv.p),
                                                        rows, d.idx.p, M, n, kMaxS, d.out_s.p,
                                                        d.states.p, d.err.p);
            };

            const bool flush_enabled = args.flush_mb > 0u;
            // Hoist sticky d_err: clear once before warmup, never inside reps.
            if (!clear_err(d)) return false;
            for (unsigned w = 0; w < args.warmup; ++w) {
                if (!launch_flush(d, flush_enabled)) return false;
                hipError_t e = hipSuccess;
                if (w & 1u) {
                    e = launch_a(); if (e == hipSuccess) e = launch_b1();
                    if (e == hipSuccess) e = launch_b4();
                } else {
                    e = launch_b4(); if (e == hipSuccess) e = launch_b1();
                    if (e == hipSuccess) e = launch_a();
                }
                if (!check_hip(e, "warmup arm")) return false;
            }
            if (!check_hip(hipDeviceSynchronize(), "warmup sync")) return false;
            unsigned warm_err = 0u;
            if (!read_err(d, warm_err)) return false;

            std::vector<double> ta, tb1, tb4;
            ta.reserve(args.reps); tb1.reserve(args.reps); tb4.reserve(args.reps);
            for (unsigned rep = 0; rep < args.reps; ++rep) {
                double ms = 0.0;
                auto run_a = [&]() {
                    if (!timed_one(launch_a, d, flush_enabled, ev_s, ev_e, ms)) return false;
                    ta.push_back(ms); return true;
                };
                auto run_b1 = [&]() {
                    if (!timed_one(launch_b1, d, flush_enabled, ev_s, ev_e, ms)) return false;
                    tb1.push_back(ms); return true;
                };
                auto run_b4 = [&]() {
                    if (!timed_one(launch_b4, d, flush_enabled, ev_s, ev_e, ms)) return false;
                    tb4.push_back(ms); return true;
                };
                if ((rep & 1u) == 0u) {
                    if (!run_a() || !run_b1() || !run_b4()) return false;
                } else {
                    if (!run_b4() || !run_b1() || !run_a()) return false;
                }
            }
            unsigned end_err = 0u;
            if (!check_hip(hipDeviceSynchronize(), "rep sync")) return false;
            if (!read_err(d, end_err)) return false;

            const TimeStats sa = stats_of(ta), sb1 = stats_of(tb1), sb4 = stats_of(tb4);
            const double a_us = sa.median * 1e3, b1_us = sb1.median * 1e3,
                         b4_us = sb4.median * 1e3;
            const double flops = 4.0 * double(M) * H * D * n;
            const double rowbytes = double(sizeof(Row));
            const double kv_logical = double(M) * n * rowbytes;
            const double modeled_list_bytes = double(nlists) * n * rowbytes;
            const double qo = 8.0 * double(M) * H * D;
            const double a_bytes = kv_logical + qo;
            const double b1_log_bytes = kv_logical + qo;
            const double b1_modeled_bytes = modeled_list_bytes + qo;
            const double b1_distinct_bytes = double(distinct_kv_bytes) + qo;
            const double a_s = a_us * 1e-6, b1_s = b1_us * 1e-6;
            const double a_tf = a_s > 0 ? flops / a_s / 1e12 : 0.0;
            const double b1_tf = b1_s > 0 ? flops / b1_s / 1e12 : 0.0;
            const double a_gbps = a_s > 0 ? a_bytes / a_s / 1e9 : 0.0;
            const double b1_log_gbps = b1_s > 0 ? b1_log_bytes / b1_s / 1e9 : 0.0;
            const double b1_modeled_gbps =
                b1_s > 0 ? b1_modeled_bytes / b1_s / 1e9 : 0.0;
            const double b1_distinct_gbps =
                b1_s > 0 ? b1_distinct_bytes / b1_s / 1e9 : 0.0;
            const double compute_us = flops / (kPeakF16Tflops * 1e12) * 1e6;
            // Modeled list-scan ceiling only; not a measured DRAM counter claim.
            const double modeled_mem_us =
                b1_modeled_bytes / (kMeasuredDramGbps * 1e9) * 1e6;
            const double modeled_roof_us = std::max(compute_us, modeled_mem_us);
            const double speed_b1 = b1_us > 0 ? a_us / b1_us : 0.0;
            const double speed_b4 = b4_us > 0 ? a_us / b4_us : 0.0;
            const double speed_best = std::max(speed_b1, speed_b4);
            const bool b1_speed_ok = b1_us > 0.0 && speed_b1 > 1.0;
            const bool b4_speed_ok = b4_us > 0.0 && speed_b4 > 1.0;
            const bool speed_ok = a_us > 0.0 && b1_speed_ok && b4_speed_ok;
            // Primary = faster WMMA variant; both variants must pass parity+speed.
            const bool primary_b4 = speed_b4 > speed_b1;
            const char* primary = primary_b4 ? "B4" : "B1";
            const bool primary_parity_ok = primary_b4 ? p.b4_ok : p.b1_ok;
            const bool primary_speed_ok = primary_b4 ? b4_speed_ok : b1_speed_ok;
            const bool parity_ok = p.ok && (warm_err == 0u) && (end_err == 0u) &&
                                   primary_parity_ok;
            if (!parity_ok) all_parity = false;
            if (!speed_ok) all_speed = false;
            const size_t cmp_nf = p.nf_dab + p.nf_db41 + p.nf_da_ref +
                                  p.nf_db1_ref + p.nf_db4_ref;
            std::printf(
                "RESULT fmt=%s mode=%s M=%d n=%d reps=%u warmup=%u flush_mb=%u "
                "parity=%s a_parity=%s b1_parity=%s b4_parity=%s "
                "primary=%s primary_parity=%s primary_speed=%s "
                "warm_err=0x%x end_err=0x%x spot=%d "
                "a_vs_emu=%.2e b1_vs_emu=%.2e b4_vs_emu=%.2e a_vs_b1=%.2e "
                "b4_vs_b1=%.2e b1_vs_fp64=%.2e "
                "a_nf=%zu b1_nf=%zu b4_nf=%zu a_poison=%zu b1_poison=%zu "
                "b4_poison=%zu cmp_nf=%zu states=%s states_identity=%zu fp64=%s "
                "a_med_us=%.2f a_min_us=%.2f a_max_us=%.2f "
                "b1_med_us=%.2f b1_min_us=%.2f b1_max_us=%.2f "
                "b4_med_us=%.2f b4_min_us=%.2f b4_max_us=%.2f "
                "speed=%s b1_speed_ok=%d b4_speed_ok=%d "
                "speedup_b1=%.2f speedup_b4=%.2f speedup_best=%.2f "
                "flops=%.3e a_tflops=%.2f b1_tflops=%.2f b1_peak_pct=%.1f "
                "a_gbps=%.1f b1_logical_gbps=%.1f b1_modeled_list_gbps=%.1f "
                "distinct_kv_rows=%zu distinct_kv_bytes=%zu b1_distinct_gbps=%.1f "
                "kv_pool_rows=%d kv_pool_bytes=%zu kv_pool_note=MALL_resident "
                "compute_us=%.1f modeled_mem_us=%.1f modeled_roof_us=%.1f "
                "modeled_roof_pct=%.1f verdict=%s\n",
                fmt, shared ? "tile" : "row", M, n, args.reps, args.warmup,
                args.flush_mb, bool_word(parity_ok), bool_word(p.a_ok),
                bool_word(p.b1_ok), bool_word(p.b4_ok), primary,
                bool_word(primary_parity_ok), bool_word(primary_speed_ok),
                warm_err, end_err, p.spot_tokens, p.a_vs_emu, p.b1_vs_emu,
                p.b4_vs_emu, p.a_vs_b1, p.b4_vs_b1, p.b1_vs_fp64,
                p.nf_a, p.nf_b1, p.nf_b4, p.poison_a, p.poison_b1, p.poison_b4,
                cmp_nf, bool_word(p.states.ok()), p.states.identity,
                bool_word(p.fp64_checked && p.fp64_ok),
                a_us, sa.min * 1e3, sa.max * 1e3,
                b1_us, sb1.min * 1e3, sb1.max * 1e3,
                b4_us, sb4.min * 1e3, sb4.max * 1e3,
                bool_word(speed_ok), int(b1_speed_ok), int(b4_speed_ok),
                speed_b1, speed_b4, speed_best, flops, a_tf, b1_tf,
                100.0 * b1_tf / kPeakF16Tflops, a_gbps, b1_log_gbps,
                b1_modeled_gbps, distinct_rows, distinct_kv_bytes,
                b1_distinct_gbps, rows, size_t(rows) * sizeof(Row),
                compute_us, modeled_mem_us, modeled_roof_us,
                b1_us > 0 ? 100.0 * modeled_roof_us / b1_us : 0.0,
                parity_ok && speed_ok ? "PASS" : "FAIL");
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    if (args.help) { print_usage(argv[0]); return 0; }
    // Whole-run tracked host+device preflight before the first allocation.
    const TrackedPlan plan = plan_tracked(args.flush_mb);
    if (!plan.fits(kMemoryCapBytes)) {
        std::fprintf(stderr,
                     "MEM_PREFLIGHT_ERROR flush_mb=%u host=%zu dev=%zu total=%zu "
                     "cap=%zu\n",
                     args.flush_mb, plan.host_total, plan.dev_total, plan.total,
                     kMemoryCapBytes);
        std::fprintf(stderr, "BENCH_ALLOC_FAILED\n");
        return 1;
    }
    std::printf("CONFIG reps=%u warmup=%u flush_mb=%u M=16,32,64,128 n=2048 "
                "rows=%d formats=F16,FP8-row,FP8-block modes=row,tile "
                "preflight_total=%zu cap_bytes=%zu\n",
                args.reps, args.warmup, args.flush_mb, kKvRows, plan.total,
                kMemoryCapBytes);
    std::printf("CEILING peak_f16_tflops=%.1f measured_dram_gbps=%.1f\n",
                kPeakF16Tflops, kMeasuredDramGbps);
    MemTracker mem(kMemoryCapBytes);
    StickyTeardown teardown;
    bool runs_ok = true;
    bool all_parity = true;
    bool all_speed = true;
    {
        HostBuffers hb;
        DevBuffers db;
        if (!alloc_buffers(mem, plan, hb, db, teardown)) {
            std::fprintf(stderr, "BENCH_ALLOC_FAILED\n");
            return 1;
        }
        if (db.flush.p &&
            !check_hip(hipMemset(db.flush.p, 0, db.flush.bytes), "zero flush"))
            return 1;
        if (!check_hip(hipMemset(db.sink.p, 0, db.sink.bytes), "zero sink")) return 1;
        if (!check_hip(hipMemset(db.err.p, 0, db.err.bytes), "zero err")) return 1;
        EventGuard ev_s, ev_e;
        if (!ev_s.create("event start", teardown) ||
            !ev_e.create("event stop", teardown))
            return 1;
        if (!run_format<F16>("F16", args, hb, db, ev_s, ev_e, all_parity, all_speed))
            runs_ok = false;
        if (runs_ok &&
            !run_format<FP8<256>>("FP8-row", args, hb, db, ev_s, ev_e, all_parity, all_speed))
            runs_ok = false;
        if (runs_ok &&
            !run_format<FP8<128>>("FP8-block", args, hb, db, ev_s, ev_e, all_parity, all_speed))
            runs_ok = false;
        if (!check_hip(hipDeviceSynchronize(), "final sync") ||
            !check_hip(hipGetLastError(), "final getLastError"))
            runs_ok = false;
    }
    if (mem.cur != 0u) {
        std::fprintf(stderr, "MEM_LEAK tracked=%zu\n", mem.cur);
        runs_ok = false;
    }
    if (teardown.errors != 0) {
        std::fprintf(stderr, "TEARDOWN_ERRORS count=%d\n", teardown.errors);
        runs_ok = false;
    }
    std::printf("SIZE_BUDGET tracked_peak_mib=%.3f cap_mib=%.3f preflight_total=%zu\n",
                double(mem.peak) / double(kMiB), double(kMemoryCapBytes) / double(kMiB),
                plan.total);
    const bool pass = final_verdict(runs_ok, all_parity, all_speed, teardown.errors);
    std::printf("BENCH_SUMMARY formats=3 modes=2 Ms=4 cases=24 teardown_errors=%d "
                "parity=%s speed=%s verdict=%s\n",
                teardown.errors, bool_word(all_parity), bool_word(all_speed),
                bool_word(pass));
    return pass ? 0 : 1;
}
