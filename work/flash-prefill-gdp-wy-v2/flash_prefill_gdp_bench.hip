#include <hip/hip_runtime.h>
#include "flash_prefill_gdp_gfx1151.hip"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace gdp_wy;

namespace {

struct TeardownStatus {
    bool ok = true;
    hipError_t first_err = hipSuccess;
    const char* first_call = "";
    void record(hipError_t err, const char* call) {
        if (err != hipSuccess && ok) {
            ok = false;
            first_err = err;
            first_call = call;
        }
    }
};

struct MemTracker {
    size_t current = 0;
    size_t peak = 0;
    size_t limit = MAX_BUDGET_BYTES;
    TeardownStatus* teardown = nullptr;

    bool reserve(size_t bytes) {
        size_t next = 0;
        if (!checked_add_size(current, bytes, next) || next >= limit) return false;
        current = next;
        if (current > peak) peak = current;
        return true;
    }
    void release(size_t bytes) {
        if (bytes > current) {
            current = 0;
            if (teardown) teardown->record(hipErrorInvalidValue, "MemTracker::release underflow");
            return;
        }
        current -= bytes;
    }
};

static bool hip_ok(hipError_t st, const char* call) {
    if (st != hipSuccess) {
        std::fprintf(stderr, "HIP ERROR %s: %s\n", call, hipGetErrorString(st));
        return false;
    }
    return true;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    size_t bytes = 0;
    MemTracker* tracker = nullptr;

    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    bool alloc(size_t n, MemTracker& tr, const char* label) {
        if (n == 0) {
            std::fprintf(stderr, "ZERO-SIZE alloc rejected: %s\n", label);
            return false;
        }
        size_t b = 0;
        if (!checked_mul_size(n, sizeof(T), b)) {
            std::fprintf(stderr, "SIZE OVERFLOW alloc %s\n", label);
            return false;
        }
        if (!tr.reserve(b)) {
            std::fprintf(stderr, "BUDGET EXCEEDED alloc %s (%zu B, cur=%zu B, limit=%zu B)\n",
                         label, b, tr.current, tr.limit);
            return false;
        }
        hipError_t st = hipMalloc(&ptr, b);
        if (st != hipSuccess) {
            tr.release(b);
            ptr = nullptr;
            return hip_ok(st, label);
        }
        count = n;
        bytes = b;
        tracker = &tr;
        return true;
    }

    ~DevBuf() {
        if (ptr) {
            hipError_t st = hipFree(ptr);
            if (tracker && tracker->teardown) tracker->teardown->record(st, "hipFree");
            if (tracker) tracker->release(bytes);
            ptr = nullptr;
            bytes = 0;
            count = 0;
        }
    }

    bool upload(const std::vector<T>& host, hipStream_t stream) const {
        if (host.size() != count) return false;
        return hip_ok(hipMemcpyAsync(ptr, host.data(), bytes, hipMemcpyHostToDevice, stream),
                      "hipMemcpyAsync H2D");
    }

    bool download(std::vector<T>& host, hipStream_t stream) const {
        if (host.size() != count) return false;
        return hip_ok(hipMemcpyAsync(host.data(), ptr, bytes, hipMemcpyDeviceToHost, stream),
                      "hipMemcpyAsync D2H");
    }

};

struct StreamGuard {
    hipStream_t s = nullptr;
    TeardownStatus* teardown = nullptr;
    bool create() { return hip_ok(hipStreamCreate(&s), "hipStreamCreate"); }
    ~StreamGuard() {
        if (s) {
            hipError_t st = hipStreamDestroy(s);
            if (teardown) teardown->record(st, "hipStreamDestroy");
            s = nullptr;
        }
    }
};

struct EventGuard {
    hipEvent_t e = nullptr;
    TeardownStatus* teardown = nullptr;
    bool create() { return hip_ok(hipEventCreate(&e), "hipEventCreate"); }
    ~EventGuard() {
        if (e) {
            hipError_t st = hipEventDestroy(e);
            if (teardown) teardown->record(st, "hipEventDestroy");
            e = nullptr;
        }
    }
};

__global__ void poison_u32_kernel(uint32_t* dst, size_t n, uint32_t word) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = word;
}

__global__ void flush_cache_kernel(uint32_t* data, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += i + 1u;
}

static bool fill_dev_poison(const DevBuf<float>& buf, uint32_t word, hipStream_t stream) {
    if (!buf.ptr || buf.count == 0) return false;
    const size_t blocks = (buf.count + 255u) / 256u;
    poison_u32_kernel<<<dim3(uint32_t(blocks)), 256u, 0, stream>>>(
        reinterpret_cast<uint32_t*>(buf.ptr), buf.count, word);
    return hip_ok(hipGetLastError(), "poison_u32_kernel");
}

static double median_of(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    return (n & 1u) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

// Honest FLOP accounting (exact recurrence vs WY Stage 1+2 matmuls, excluding conv/silu/exp).
static double algorithmic_seq_flops(int h, int m) {
    // Per token, per head, per v: decay (K) + R * (dot 2K + axpy 2K) + q_dot (2K).
    const double per_tok_head = double(V) * double(K) * (1.0 + double(R) * 4.0 + 2.0);
    return double(h) * double(m) * per_tok_head;
}

static double algorithmic_wy_flops(int h, int m) {
    const double nc = double(num_chunks_for(m));
    // Stage 1: Gram K K^T (L^2 K) + M_qk (2 L B K) + W (L^2 K) + U (L^2 V) + inv (~2 L^3 / 3)
    const double s1 = double(L) * L * K + 2.0 * L * B * K + double(L) * L * K +
                      double(L) * L * V + (2.0 / 3.0) * L * L * L;
    // Stage 2: W@S^T (2 V L K) + S@Q^T (2 V B K) + M_qk@Delta (2 V B L) + Delta@K_dec (2 V L K)
    const double s2 = 2.0 * V * L * K + 2.0 * V * B * K + 2.0 * V * B * L + 2.0 * V * L * K;
    return nc * double(h) * (s1 + s2);
}

static bool run_shape(int h, int m, int reps, int warmup, size_t flush_bytes, bool skip_error_tests) {
    const BudgetPlan plan = plan_bench_budget(h, m, flush_bytes);
    if (!plan.fits) {
        std::fprintf(stderr,
                     "PREFLIGHT REJECT H=%d M=%d flush=%zu B: host=%zu B dev=%zu B total=%zu B >= %zu B\n",
                     h, m, flush_bytes, plan.host_bytes, plan.device_bytes, plan.total_bytes,
                     MAX_BUDGET_BYTES);
        return false;
    }
    std::printf("PREFLIGHT H=%d M=%d: host=%.2f MiB dev=%.2f MiB total=%.2f MiB "
                "(limit 240.00 MiB, ArmB_work=%.2f MiB, ArmA_rows=%.2f MiB)\n",
                h, m, plan.host_bytes / 1048576.0, plan.device_bytes / 1048576.0,
                plan.total_bytes / 1048576.0, plan.work_bytes / 1048576.0,
                plan.row_bytes / 1048576.0);

    TeardownStatus teardown;
    MemTracker tracker;
    tracker.limit = MAX_BUDGET_BYTES;
    tracker.teardown = &teardown;
    bool all_ok = [&]() -> bool {
        StreamGuard stream;
        stream.teardown = &teardown;
        EventGuard ev_start, ev_stop;
        ev_start.teardown = &teardown;
        ev_stop.teardown = &teardown;
        if (!stream.create() || !ev_start.create() || !ev_stop.create()) return false;

        // Track host allocations in MemTracker too so peak reflects whole-run host+device bytes.
        const size_t n_raw = size_t(m) * h * C;
        const size_t n_alpha = size_t(m) * h;
        const size_t n_beta = size_t(m) * R * h;
        const size_t n_gate = size_t(m) * h * V;
        const size_t n_conv = size_t(h) * C * 4;
        const size_t n_s = size_t(h) * V * K;
        const size_t n_hist = size_t(h) * C * 3;
        const size_t n_out = size_t(m) * h * V;
        const size_t n_rows = size_t(m) * h;
        const size_t sc_slots = std::min<size_t>(size_t(num_chunks_for(m)), size_t(SUPER_CHUNKS));
        const size_t n_work = sc_slots * size_t(h);

        if (!tracker.reserve(plan.host_bytes)) {
            std::fprintf(stderr, "BUDGET EXCEEDED reserving host buffers\n");
            return false;
        }
        const size_t host_reserved = plan.host_bytes;
        struct HostRelease {
            MemTracker* tr;
            size_t b;
            ~HostRelease() { tr->release(b); }
        } host_rel{&tracker, host_reserved};

        PrefillBatch batch(h, m);
        PrefillState base(h);
        Floats got_out(n_out), got_s(n_s), got_hist(n_hist);

        DevBuf<float> d_raw, d_alpha, d_beta, d_gate, d_conv, d_a, d_bias, d_norm;
        DevBuf<float> d_s_in, d_hist_in;
        DevBuf<Row> d_rows;
        DevBuf<float> d_out_a, d_s_out_a, d_hist_out_a;
        DevBuf<ChunkWork> d_work;
        DevBuf<float> d_out_b, d_s_out_b, d_hist_out_b;
        DevBuf<uint32_t> d_err, d_flush;

        if (!d_raw.alloc(n_raw, tracker, "d_raw") ||
            !d_alpha.alloc(n_alpha, tracker, "d_alpha") ||
            !d_beta.alloc(n_beta, tracker, "d_beta") ||
            !d_gate.alloc(n_gate, tracker, "d_gate") ||
            !d_conv.alloc(n_conv, tracker, "d_conv") ||
            !d_a.alloc(size_t(h), tracker, "d_a") ||
            !d_bias.alloc(size_t(h), tracker, "d_bias") ||
            !d_norm.alloc(size_t(h) * V, tracker, "d_norm") ||
            !d_s_in.alloc(n_s, tracker, "d_s_in") ||
            !d_hist_in.alloc(n_hist, tracker, "d_hist_in") ||
            !d_rows.alloc(n_rows, tracker, "d_rows") ||
            !d_out_a.alloc(n_out, tracker, "d_out_a") ||
            !d_s_out_a.alloc(n_s, tracker, "d_s_out_a") ||
            !d_hist_out_a.alloc(n_hist, tracker, "d_hist_out_a") ||
            !d_work.alloc(n_work, tracker, "d_work") ||
            !d_out_b.alloc(n_out, tracker, "d_out_b") ||
            !d_s_out_b.alloc(n_s, tracker, "d_s_out_b") ||
            !d_hist_out_b.alloc(n_hist, tracker, "d_hist_out_b") ||
            !d_err.alloc(1, tracker, "d_err") ||
            (flush_bytes > 0 && !d_flush.alloc(flush_bytes / sizeof(uint32_t), tracker, "d_flush"))) {
            return false;
        }

        if (flush_bytes > 0) {
            if (!hip_ok(hipMemsetAsync(d_flush.ptr, 0, d_flush.bytes, stream.s), "flush memset"))
                return false;
        }

        auto upload_inputs = [&] {
            return d_raw.upload(batch.raw, stream.s) &&
                   d_alpha.upload(batch.alpha, stream.s) &&
                   d_beta.upload(batch.beta, stream.s) &&
                   d_gate.upload(batch.gate, stream.s) &&
                   d_conv.upload(batch.conv, stream.s) &&
                   d_a.upload(batch.a, stream.s) &&
                   d_bias.upload(batch.bias, stream.s) &&
                   d_norm.upload(batch.norm, stream.s) &&
                   d_s_in.upload(base.s, stream.s) &&
                   d_hist_in.upload(base.hist, stream.s);
        };

        auto check_err_zero = [&](const char* label) {
            uint32_t h_err = 0xdeadbeefu;
            if (!hip_ok(hipMemcpyAsync(&h_err, d_err.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream.s), "d_err D2H") ||
                !hip_ok(hipStreamSynchronize(stream.s), "sync d_err")) {
                return false;
            }
            if (h_err != ERR_NONE) {
                std::fprintf(stderr, "FAIL %s: unexpected device error bits=0x%x\n", label, h_err);
                return false;
            }
            return true;
        };

        auto check_err_nonzero = [&](const char* label) {
            uint32_t h_err = 0u;
            if (!hip_ok(hipMemcpyAsync(&h_err, d_err.ptr, sizeof(uint32_t),
                                       hipMemcpyDeviceToHost, stream.s), "d_err D2H") ||
                !hip_ok(hipStreamSynchronize(stream.s), "sync d_err")) {
                return false;
            }
            if (h_err == ERR_NONE) {
                std::fprintf(stderr, "FAIL %s: expected fail-closed error, got 0\n", label);
                return false;
            }
            return true;
        };

        auto verify_mode = [&](int mode, double out_tol) {
            synthetic_prefill(batch, base, mode, 10007u + uint32_t(m * 13 + mode));
            const PrefillOutput ref = gdp_prefill_seq_cpu(batch, base);
            if (!hip_ok(hipMemsetAsync(d_err.ptr, 0, sizeof(uint32_t), stream.s), "clear d_err") ||
                !upload_inputs() ||
                !fill_dev_poison(d_out_a, POISON_OUT_A, stream.s) ||
                !fill_dev_poison(d_s_out_a, POISON_STATE_A, stream.s) ||
                !fill_dev_poison(d_hist_out_a, POISON_HIST_A, stream.s) ||
                !fill_dev_poison(d_out_b, POISON_OUT_B, stream.s) ||
                !fill_dev_poison(d_s_out_b, POISON_STATE_B, stream.s) ||
                !fill_dev_poison(d_hist_out_b, POISON_HIST_B, stream.s)) {
                return false;
            }
            if (!hip_ok(launch_arm_a(d_raw.ptr, d_alpha.ptr, d_beta.ptr, d_gate.ptr,
                                     d_conv.ptr, d_a.ptr, d_bias.ptr, d_norm.ptr,
                                     d_s_in.ptr, d_hist_in.ptr, d_rows.ptr,
                                     d_s_out_a.ptr, d_hist_out_a.ptr, d_out_a.ptr,
                                     h, m, d_err.ptr, stream.s), "launch_arm_a") ||
                !check_err_zero("arm_a positive") ||
                !d_out_a.download(got_out, stream.s) ||
                !d_s_out_a.download(got_s, stream.s) ||
                !d_hist_out_a.download(got_hist, stream.s) ||
                !hip_ok(hipStreamSynchronize(stream.s), "sync arm_a")) {
                return false;
            }
            const auto ao = compare_buffers(got_out, ref.out, POISON_OUT_A);
            const auto as = compare_buffers(got_s, ref.s, POISON_STATE_A);
            const auto ah = compare_buffers(got_hist, ref.hist, POISON_HIST_A);
            if (ao.nonfinite || ao.poison_hits || ao.max_abs > out_tol ||
                as.nonfinite || as.poison_hits || as.max_abs > 1e-5 ||
                ah.nonfinite || ah.poison_hits || ah.max_abs != 0.0) {
                std::fprintf(stderr, "FAIL Arm A H=%d M=%d mode=%d out=%.3e(nf=%zu,p=%zu) "
                             "s=%.3e(nf=%zu,p=%zu) h=%.3e(p=%zu)\n",
                             h, m, mode, ao.max_abs, ao.nonfinite, ao.poison_hits,
                             as.max_abs, as.nonfinite, as.poison_hits, ah.max_abs, ah.poison_hits);
                return false;
            }

            if (!hip_ok(launch_arm_b_wy(d_raw.ptr, d_alpha.ptr, d_beta.ptr, d_gate.ptr,
                                        d_conv.ptr, d_a.ptr, d_bias.ptr, d_norm.ptr,
                                        d_s_in.ptr, d_hist_in.ptr, d_work.ptr,
                                        d_s_out_b.ptr, d_hist_out_b.ptr, d_out_b.ptr,
                                        h, m, d_err.ptr, stream.s), "launch_arm_b_wy") ||
                !check_err_zero("arm_b positive") ||
                !d_out_b.download(got_out, stream.s) ||
                !d_s_out_b.download(got_s, stream.s) ||
                !d_hist_out_b.download(got_hist, stream.s) ||
                !hip_ok(hipStreamSynchronize(stream.s), "sync arm_b")) {
                return false;
            }
            const auto bo = compare_buffers(got_out, ref.out, POISON_OUT_B);
            const auto bs = compare_buffers(got_s, ref.s, POISON_STATE_B);
            const auto bh = compare_buffers(got_hist, ref.hist, POISON_HIST_B);
            if (bo.nonfinite || bo.poison_hits || bo.max_abs > out_tol ||
                bs.nonfinite || bs.poison_hits || bs.max_abs > 1e-5 ||
                bh.nonfinite || bh.poison_hits || bh.max_abs != 0.0) {
                std::fprintf(stderr, "FAIL Arm B H=%d M=%d mode=%d out=%.3e(nf=%zu,p=%zu) "
                             "s=%.3e(nf=%zu,p=%zu) h=%.3e(p=%zu)\n",
                             h, m, mode, bo.max_abs, bo.nonfinite, bo.poison_hits,
                             bs.max_abs, bs.nonfinite, bs.poison_hits, bh.max_abs, bh.poison_hits);
                return false;
            }
            if (mode == 4 && std::memcmp(got_s.data(), base.s.data(), got_s.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL Arm B H=%d M=%d mode=4 subnormal state mutated\n", h, m);
                return false;
            }
            std::printf("PARITY H=%d M=%d mode=%d A_out=%.3e A_s=%.3e B_out=%.3e B_s=%.3e "
                        "nonfinite=0 poison=0 OK\n",
                        h, m, mode, ao.max_abs, as.max_abs, bo.max_abs, bs.max_abs);
            return true;
        };

        for (int mode : {0, 1, 2, 3, 4, 5, 6}) {
            const double out_tol = (mode == 2) ? 1e-4 : 1e-5;
            if (!verify_mode(mode, out_tol)) return false;
        }

        if (!skip_error_tests) {
            const float nan_v = std::numeric_limits<float>::quiet_NaN();
            const float pinf = std::numeric_limits<float>::infinity();
            const float ninf = -std::numeric_limits<float>::infinity();
            struct BadCase { const char* name; int field; float val; };
            const BadCase cases[] = {
                {"alpha_nan", 0, nan_v}, {"alpha_pinf", 0, pinf}, {"alpha_ninf", 0, ninf},
                {"a_zero", 1, 0.0f},     {"a_negzero", 1, -0.0f}, {"a_pos", 1, 0.25f},
                {"raw_nan", 2, nan_v},   {"state_nan", 3, nan_v}, {"beta_nan", 4, nan_v},
                {"gate_nan", 5, nan_v},  {"norm_nan", 6, nan_v},  {"hist_nan", 7, nan_v},
            };
            for (const auto& bc : cases) {
                synthetic_prefill(batch, base, 0, 7001u);
                if (bc.field == 0) batch.alpha[0] = bc.val;
                else if (bc.field == 1) batch.a[0] = bc.val;
                else if (bc.field == 2) batch.raw[0] = bc.val;
                else if (bc.field == 3) base.s[0] = bc.val;
                else if (bc.field == 4) batch.beta[0] = bc.val;
                else if (bc.field == 5) batch.gate[0] = bc.val;
                else if (bc.field == 6) batch.norm[0] = bc.val;
                else base.hist[0] = bc.val;
                if (!upload_inputs()) return false;

                // Arm A fail-closed check
                if (!hip_ok(hipMemsetAsync(d_err.ptr, 0, sizeof(uint32_t), stream.s), "clr err") ||
                    !fill_dev_poison(d_out_a, POISON_OUT_A, stream.s) ||
                    !hip_ok(launch_arm_a(d_raw.ptr, d_alpha.ptr, d_beta.ptr, d_gate.ptr,
                                         d_conv.ptr, d_a.ptr, d_bias.ptr, d_norm.ptr,
                                         d_s_in.ptr, d_hist_in.ptr, d_rows.ptr,
                                         d_s_out_a.ptr, d_hist_out_a.ptr, d_out_a.ptr,
                                         h, m, d_err.ptr, stream.s), "arm_a bad") ||
                    !check_err_nonzero(bc.name)) {
                    return false;
                }
                // Arm B fail-closed check
                if (!hip_ok(hipMemsetAsync(d_err.ptr, 0, sizeof(uint32_t), stream.s), "clr err") ||
                    !fill_dev_poison(d_out_b, POISON_OUT_B, stream.s) ||
                    !hip_ok(launch_arm_b_wy(d_raw.ptr, d_alpha.ptr, d_beta.ptr, d_gate.ptr,
                                            d_conv.ptr, d_a.ptr, d_bias.ptr, d_norm.ptr,
                                            d_s_in.ptr, d_hist_in.ptr, d_work.ptr,
                                            d_s_out_b.ptr, d_hist_out_b.ptr, d_out_b.ptr,
                                            h, m, d_err.ptr, stream.s), "arm_b bad") ||
                    !check_err_nonzero(bc.name)) {
                    return false;
                }
            }
            std::printf("ERRTESTS H=%d M=%d 12/12 fail-closed cases OK\n", h, m);
        }

        // Re-seed clean timing fixture AFTER special error tests, and hoist d_err clear ONCE before warmup.
        synthetic_prefill(batch, base, 0, 7001u);
        if (!upload_inputs() ||
            !hip_ok(hipMemsetAsync(d_err.ptr, 0, sizeof(uint32_t), stream.s), "hoisted clear d_err") ||
            !hip_ok(hipStreamSynchronize(stream.s), "sync pre-timing")) {
            return false;
        }

        std::vector<double> ev_a, ev_b, ev_a_seq;
        ev_a.reserve(size_t(reps));
        ev_b.reserve(size_t(reps));
        ev_a_seq.reserve(size_t(reps));

        auto maybe_flush = [&] {
            if (flush_bytes > 0) {
                const uint32_t n = uint32_t(flush_bytes / sizeof(uint32_t));
                flush_cache_kernel<<<(n + 255u) / 256u, 256u, 0, stream.s>>>(d_flush.ptr, n);
                return hip_ok(hipGetLastError(), "flush_cache_kernel");
            }
            return true;
        };

        for (int iter = -warmup; iter < reps; ++iter) {
            for (int j = 0; j < 2; ++j) {
                const int side = j ^ ((iter + warmup) & 1);
                if (!maybe_flush() || !hip_ok(hipStreamSynchronize(stream.s), "sync pre-ev"))
                    return false;
                if (!hip_ok(hipEventRecord(ev_start.e, stream.s), "ev_start")) return false;
                hipError_t st = (side == 0)
                    ? launch_arm_a(d_raw.ptr, d_alpha.ptr, d_beta.ptr, d_gate.ptr,
                                   d_conv.ptr, d_a.ptr, d_bias.ptr, d_norm.ptr,
                                   d_s_in.ptr, d_hist_in.ptr, d_rows.ptr,
                                   d_s_out_a.ptr, d_hist_out_a.ptr, d_out_a.ptr,
                                   h, m, d_err.ptr, stream.s)
                    : launch_arm_b_wy(d_raw.ptr, d_alpha.ptr, d_beta.ptr, d_gate.ptr,
                                      d_conv.ptr, d_a.ptr, d_bias.ptr, d_norm.ptr,
                                      d_s_in.ptr, d_hist_in.ptr, d_work.ptr,
                                      d_s_out_b.ptr, d_hist_out_b.ptr, d_out_b.ptr,
                                      h, m, d_err.ptr, stream.s);
                if (!hip_ok(st, side == 0 ? "time_arm_a" : "time_arm_b") ||
                    !hip_ok(hipEventRecord(ev_stop.e, stream.s), "ev_stop") ||
                    !hip_ok(hipEventSynchronize(ev_stop.e), "ev_sync")) {
                    return false;
                }
                float ms = 0.0f;
                if (!hip_ok(hipEventElapsedTime(&ms, ev_start.e, ev_stop.e), "ev_elapsed"))
                    return false;
                if (iter >= 0) {
                    (side == 0 ? ev_a : ev_b).push_back(double(ms) * 1000.0);
                }
            }
            // Informational Arm A recurrence-only (with Row cache already warm/prepared).
            if (!hip_ok(hipStreamSynchronize(stream.s), "sync pre-seq") ||
                !hip_ok(hipEventRecord(ev_start.e, stream.s), "ev_start seq") ||
                !hip_ok(launch_arm_a_seq(d_rows.ptr, d_norm.ptr, d_raw.ptr,
                                         d_s_in.ptr, d_hist_in.ptr,
                                         d_s_out_a.ptr, d_hist_out_a.ptr, d_out_a.ptr,
                                         h, m, d_err.ptr, stream.s), "time_arm_a_seq") ||
                !hip_ok(hipEventRecord(ev_stop.e, stream.s), "ev_stop seq") ||
                !hip_ok(hipEventSynchronize(ev_stop.e), "ev_sync seq")) {
                return false;
            }
            float ms_seq = 0.0f;
            if (!hip_ok(hipEventElapsedTime(&ms_seq, ev_start.e, ev_stop.e), "ev_elapsed seq"))
                return false;
            if (iter >= 0) ev_a_seq.push_back(double(ms_seq) * 1000.0);
        }

        if (!check_err_zero("post-timing d_err")) return false;

        const double med_a = median_of(ev_a);
        const double med_b = median_of(ev_b);
        const double med_seq = median_of(ev_a_seq);
        const double a_gflops = algorithmic_seq_flops(h, m) / (med_a * 1e3);
        const double b_gflops = algorithmic_wy_flops(h, m) / (med_b * 1e3);
        const double state_mib = double(n_s * sizeof(float)) / 1048576.0;
        const double raw_mib = double(n_raw * sizeof(float)) / 1048576.0;
        std::printf("TIMING H=%d M=%d reps=%d warmup=%d flush_mib=%zu "
                    "A_e2e_us=%.3f A_seq_warm_us=%.3f B_wy_us=%.3f speedup=%.3fx "
                    "A_algo_gflops=%.1f B_algo_gflops=%.1f state_mib=%.3f raw_mib=%.3f\n",
                    h, m, reps, warmup, flush_bytes / size_t(1048576),
                    med_a, med_seq, med_b, med_a / med_b,
                    a_gflops, b_gflops, state_mib, raw_mib);
        std::printf("{\"device\":\"gfx1151\",\"h\":%d,\"m\":%d,\"reps\":%d,"
                    "\"arm_a_e2e_us\":%.3f,\"arm_a_seq_warm_us\":%.3f,\"arm_b_wy_us\":%.3f,"
                    "\"speedup_vs_e2e\":%.4f,\"arm_a_algo_gflops\":%.2f,"
                    "\"arm_b_algo_gflops\":%.2f,\"correct\":true}\n",
                    h, m, reps, med_a, med_seq, med_b, med_a / med_b, a_gflops, b_gflops);
        return true;
    }();

    if (!teardown.ok) {
        std::fprintf(stderr, "TEARDOWN FAILED %s: %s\n",
                     teardown.first_call, hipGetErrorString(teardown.first_err));
        return false;
    }
    if (tracker.current != 0) {
        std::fprintf(stderr, "MEMORY LEAK DETECTED: tracker.current=%zu B\n", tracker.current);
        return false;
    }
    if (all_ok) {
        std::printf("CLEAN H=%d M=%d peak=%.2f MiB leaked=0 B teardown=OK\n",
                    h, m, tracker.peak / 1048576.0);
    }
    return all_ok;
}

} // namespace

int main(int argc, char** argv) {
    uint32_t h_arg = 14u;
    uint32_t m_arg = 0u; // 0 = run default sweep {64, 128, 256, 512}
    uint32_t reps = 12u;
    uint32_t warmup = 4u;
    uint32_t flush_mb = 64u;
    bool skip_error_tests = false;

    for (int i = 1; i < argc; ++i) {
        const char* flag = argv[i];
        auto next_u32 = [&](uint32_t& out) {
            if (i + 1 >= argc) return false;
            return parse_u32_strict(argv[++i], out);
        };
        if (std::strcmp(flag, "--h") == 0) {
            if (!next_u32(h_arg) || h_arg < 1u || h_arg > uint32_t(MAX_HEADS)) {
                std::fprintf(stderr, "invalid --h (expected 1..%d)\n", MAX_HEADS);
                return 2;
            }
        } else if (std::strcmp(flag, "--m") == 0) {
            if (!next_u32(m_arg) || m_arg < 1u || m_arg > uint32_t(MAX_TOKENS)) {
                std::fprintf(stderr, "invalid --m (expected 1..%d)\n", MAX_TOKENS);
                return 2;
            }
        } else if (std::strcmp(flag, "--reps") == 0) {
            if (!next_u32(reps) || reps < 5u || reps > 1000u) {
                std::fprintf(stderr, "invalid --reps (expected 5..1000)\n");
                return 2;
            }
        } else if (std::strcmp(flag, "--warmup") == 0) {
            if (!next_u32(warmup) || warmup < 1u || warmup > 200u) {
                std::fprintf(stderr, "invalid --warmup (expected 1..200)\n");
                return 2;
            }
        } else if (std::strcmp(flag, "--flush-mb") == 0) {
            if (!next_u32(flush_mb) || flush_mb > 128u) {
                std::fprintf(stderr, "invalid --flush-mb (expected 0..128)\n");
                return 2;
            }
        } else if (std::strcmp(flag, "--skip-error-tests") == 0) {
            skip_error_tests = true;
        } else {
            std::fprintf(stderr, "unknown flag: %s\n", flag);
            return 2;
        }
    }

    const size_t flush_bytes = size_t(flush_mb) * 1024ULL * 1024ULL;
    const std::vector<int> shapes = (m_arg == 0u) ? std::vector<int>{64, 128, 256, 512}
                                                  : std::vector<int>{int(m_arg)};
    // Whole-run preflight check across every requested shape BEFORE touching the GPU.
    for (int m : shapes) {
        const BudgetPlan p = plan_bench_budget(int(h_arg), m, flush_bytes);
        if (!p.fits) {
            std::fprintf(stderr, "PREFLIGHT FAILED H=%u M=%d total=%zu B >= limit=%zu B\n",
                         h_arg, m, p.total_bytes, MAX_BUDGET_BYTES);
            return 1;
        }
    }

    int dev = 0;
    if (!hip_ok(hipGetDevice(&dev), "hipGetDevice")) return 1;
    hipDeviceProp_t props{};
    if (!hip_ok(hipGetDeviceProperties(&props, dev), "hipGetDeviceProperties")) return 1;
    if (std::strncmp(props.gcnArchName, "gfx1151", 7) != 0 || props.warpSize != 32) {
        std::fprintf(stderr, "requires gfx1151 wave32, got %s wave%d\n",
                     props.gcnArchName, props.warpSize);
        return 1;
    }

    for (int m : shapes) {
        if (!run_shape(int(h_arg), m, int(reps), int(warmup), flush_bytes, skip_error_tests)) {
            return 1;
        }
    }
    return 0;
}
