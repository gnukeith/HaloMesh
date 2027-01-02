// Cold-L2 BF12+CSR vs raw BF16 M=4 GEMV microbenchmark (gfx1151 wave32).
// Lead cross-build + run (dev machine, never compute node):
//   hipcc -O3 -std=c++20 -ffp-contract=off -fno-fast-math --offload-arch=gfx1151 \
//         -mwavefrontsize64=false -I. -o bf12_csr_bench bf12_csr_bench.hip
//   ./bf12_csr_bench [--reps 15] [--warmup 5] [--flush-mb 64]
// Per shape: parity gate (bit diff + FNV64 hash), AB/BA interleaved warmup+reps,
// 64 MB L2/MALL flush before each timed launch, hipEvent + host wall medians,
// effective DRAM GB/s (W+X+Y), byte-scaling overhead vs raw.

#include <hip/hip_runtime.h>

#include "bf12_csr_gfx1151.hip"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace bf12_csr;
using namespace bf12_csr::gfx1151;

namespace {

void hck(hipError_t e, const char *what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "hip error %s: %s\n", what, hipGetErrorString(e));
        std::exit(4);
    }
}

template <typename T>
T *dalloc(size_t n) {
    void *p = nullptr;
    hck(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    return static_cast<T *>(p);
}

uint64_t sm64(uint64_t &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ull;
}
double u01(uint64_t &s) {
    return double(sm64(s) >> 11) * (1.0 / 9007199254740992.0);
}
float gauss_f(float std, uint64_t &s) {
    const double u1 = std::max(u01(s), 1e-12);
    const double u2 = u01(s);
    return static_cast<float>(std * std::sqrt(-2.0 * std::log(u1)) *
                              std::cos(6.28318530717958647692 * u2));
}
uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = f32_bits(f);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

uint64_t fnv64(const std::vector<float> &v) {
    uint64_t h = 14695981039346656037ull;
    for (float f : v) {
        const uint32_t u = f32_bits(f);
        for (uint32_t i = 0u; i < 4u; ++i) {
            h ^= (u >> (8u * i)) & 0xFFu;
            h *= 1099511628211ull;
        }
    }
    return h;
}

uint32_t diff_f32_bits(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0; i < a.size(); ++i)
        if (f32_bits(a[i]) != f32_bits(b[i])) ++d;
    return d;
}

double median_ms(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Args {
    int reps = 15;
    int warmup = 5;
    size_t flush_mb = 64u;
};

struct Shape {
    const char *name;
    uint32_t N;
    uint32_t K;
};

struct Result {
    std::string name;
    double bits_per_weight = 0.0;
    double ratio_w = 0.0;
    double raw_ev_ms = 0.0, pk_ev_ms = 0.0;
    double raw_wall_ms = 0.0, pk_wall_ms = 0.0;
    double raw_w_gbs = 0.0, pk_w_gbs = 0.0;
    double raw_tot_gbs = 0.0, pk_tot_gbs = 0.0;
    double scale_overhead = 0.0;
    uint32_t diffs = 0u;
    uint64_t hash_raw = 0ull, hash_pk = 0ull;
    bool ok = false;
};

Args parse_args(int argc, char **argv) {
    Args a{};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char *opt) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--reps") {
            a.reps = std::atoi(need_val("--reps"));
        } else if (arg == "--warmup") {
            a.warmup = std::atoi(need_val("--warmup"));
        } else if (arg == "--flush-mb") {
            a.flush_mb = static_cast<size_t>(std::strtoull(need_val("--flush-mb"), nullptr, 10));
        } else if (arg == "-h" || arg == "--help") {
            std::printf("usage: %s [--reps 15] [--warmup 5] [--flush-mb 64]\n", argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown arg %s\n", arg.c_str());
            std::exit(2);
        }
    }
    if (a.reps < 1 || a.warmup < 0 || a.flush_mb == 0u) {
        std::fprintf(stderr, "invalid args: reps>=1, warmup>=0, flush-mb>=1\n");
        std::exit(2);
    }
    return a;
}

Result bench_shape(const Shape &sh, const Args &args, uint8_t *d_flush, size_t flush_bytes,
                   hipStream_t stream, bool &all_ok) {
    const uint32_t N = sh.N, K = sh.K, T = 4u;
    Result res{};
    res.name = sh.name;
    const uint64_t seed = 0xC0FFEE1234567890ull ^ (uint64_t(N) << 32) ^ uint64_t(K);

    // 1. Synthetic Flash-like Gaussian std=0.02 BF16 + encode BF12+CSR.
    std::vector<uint16_t> w(size_t(N) * size_t(K));
    {
        uint64_t s = seed;
        for (auto &v : w) v = f32_to_bf16_rne(gauss_f(0.02f, s));
    }
    EncodeStats st{};
    std::vector<uint8_t> cont = encode(w.data(), N, K, &st);
    View v{};
    const uint32_t verr = validate_container(cont.data(), cont.size(), &v);
    if (verr != kValOk) {
        std::fprintf(stderr, "container validate failed shape=%s err=0x%x\n",
                     sh.name, verr);
        all_ok = false;
        return res;
    }

    std::vector<float> hx(size_t(T) * K);
    {
        uint64_t s = seed ^ 0x51ED270B91A2B3C4ull;
        for (auto &xv : hx) xv = gauss_f(1.0f, s);
    }

    // 2. Upload.
    uint16_t *d_w = dalloc<uint16_t>(w.size());
    uint8_t *d_c = dalloc<uint8_t>(cont.size());
    float *d_x = dalloc<float>(hx.size());
    float *d_yr = dalloc<float>(size_t(T) * N);
    float *d_yp = dalloc<float>(size_t(T) * N);
    uint32_t *d_err = dalloc<uint32_t>(1u);
    hck(hipMemcpyAsync(d_w, w.data(), w.size() * 2u, hipMemcpyHostToDevice, stream), "w");
    hck(hipMemcpyAsync(d_c, cont.data(), cont.size(), hipMemcpyHostToDevice, stream), "c");
    hck(hipMemcpyAsync(d_x, hx.data(), hx.size() * 4u, hipMemcpyHostToDevice, stream), "x");

    uint8_t *d_sm = d_c + v.sm_off;
    uint8_t *d_nib = d_c + v.nib_off;
    uint32_t *d_rp = reinterpret_cast<uint32_t *>(d_c + v.row_ptr_off);
    uint32_t *d_csr = reinterpret_cast<uint32_t *>(d_c + v.csr_off);
    uint32_t lut[4] = {v.lut[0], v.lut[1], v.lut[2], v.lut[3]};
    const uint32_t Kp = v.k_pad;
    const uint32_t nnz = v.nnz;

    const uint64_t raw_w_bytes = uint64_t(N) * K * 2ull;
    const uint64_t xy_bytes = uint64_t(T) * K * 4ull + uint64_t(T) * N * 4ull;
    const uint64_t pk_w_bytes =
        uint64_t(st.sm_bytes) + uint64_t(st.nib_bytes) +
        uint64_t(st.row_ptr_bytes) + uint64_t(st.csr_bytes);
    const uint64_t raw_tot = raw_w_bytes + xy_bytes;
    const uint64_t pk_tot = pk_w_bytes + xy_bytes;

    res.bits_per_weight = st.bits_per_weight;
    res.ratio_w = double(pk_w_bytes) / double(raw_w_bytes);

    // Free host weight/container/x copies before timing (bound host RSS).
    std::vector<uint16_t>().swap(w);
    std::vector<uint8_t>().swap(cont);
    std::vector<float>().swap(hx);

    RawGemvParams rp{};
    rp.w = d_w;
    rp.x = d_x;
    rp.y = d_yr;
    rp.d_err = d_err;
    rp.N = N;
    rp.K = K;
    rp.T = T;
    BF12GemvParams bp{};
    bp.sm = d_sm;
    bp.nib = d_nib;
    bp.row_ptr = d_rp;
    bp.csr = d_csr;
    for (uint32_t q = 0u; q < 4u; ++q) bp.lut[q] = lut[q];
    bp.x = d_x;
    bp.y = d_yp;
    bp.d_err = d_err;
    bp.N = N;
    bp.K = K;
    bp.Kp = Kp;
    bp.nnz = nnz;
    bp.T = T;

    hipEvent_t ev0{}, ev1{};
    hck(hipEventCreate(&ev0), "ev0");
    hck(hipEventCreate(&ev1), "ev1");
    const unsigned char flush_pat = static_cast<unsigned char>(0x5Au ^ (N & 0xFFu));

    auto do_flush = [&]() {
        hck(hipMemsetAsync(d_flush, static_cast<int>(flush_pat), flush_bytes, stream), "flush");
    };
    auto launch_raw = [&]() -> uint32_t {
        const uint32_t le = launch_raw_bf16_gemv(rp, stream, nullptr);
        if (le != kErrNone) {
            std::fprintf(stderr, "raw launch err=0x%x shape=%s\n", le, sh.name);
            all_ok = false;
        }
        return le;
    };
    auto launch_pk = [&]() -> uint32_t {
        const uint32_t le = launch_bf12_csr_gemv(bp, stream, nullptr);
        if (le != kErrNone) {
            std::fprintf(stderr, "bf12 launch err=0x%x shape=%s\n", le, sh.name);
            all_ok = false;
        }
        return le;
    };

    // 3. Parity gate: cold raw vs cold packed, exact F32 bit diff + FNV64.
    hck(hipMemsetAsync(d_err, 0, 4u, stream), "err0");
    do_flush();
    hck(launch_raw() == kErrNone ? hipSuccess : hipErrorUnknown, "raw_launch_parity");
    hck(hipStreamSynchronize(stream), "sync_raw_parity");
    uint32_t err_raw = 0u;
    hck(hipMemcpy(&err_raw, d_err, 4u, hipMemcpyDeviceToHost), "err_raw");
    std::vector<float> y_raw(size_t(T) * N), y_pk(size_t(T) * N);
    hck(hipMemcpy(y_raw.data(), d_yr, y_raw.size() * 4u, hipMemcpyDeviceToHost), "y_raw");

    hck(hipMemsetAsync(d_err, 0, 4u, stream), "err1");
    do_flush();
    hck(launch_pk() == kErrNone ? hipSuccess : hipErrorUnknown, "pk_launch_parity");
    hck(hipStreamSynchronize(stream), "sync_pk_parity");
    uint32_t err_pk = 0u;
    hck(hipMemcpy(&err_pk, d_err, 4u, hipMemcpyDeviceToHost), "err_pk");
    hck(hipMemcpy(y_pk.data(), d_yp, y_pk.size() * 4u, hipMemcpyDeviceToHost), "y_pk");

    res.diffs = diff_f32_bits(y_raw, y_pk);
    res.hash_raw = fnv64(y_raw);
    res.hash_pk = fnv64(y_pk);
    const bool parity_ok = (res.diffs == 0u && res.hash_raw == res.hash_pk &&
                            err_raw == 0u && err_pk == 0u);
    if (!parity_ok) all_ok = false;
    std::printf("PARITY %-12s N=%u K=%u M=%u diffs=%u hash_raw=%016llx hash_pk=%016llx "
                "match=%d err=%u/%u bpw=%.3f outliers=%llu(%.4f%%) W=%.2f/%.2f MB "
                "ratio=%.4f\n",
                sh.name, N, K, T, res.diffs,
                (unsigned long long)res.hash_raw, (unsigned long long)res.hash_pk,
                (res.hash_raw == res.hash_pk) ? 1 : 0, err_raw, err_pk, st.bits_per_weight,
                (unsigned long long)st.outlier_weights,
                100.0 * double(st.outlier_weights) / double(uint64_t(N) * K),
                double(raw_w_bytes) / 1e6, double(pk_w_bytes) / 1e6, res.ratio_w);
    std::vector<float>().swap(y_raw);
    std::vector<float>().swap(y_pk);

    // 4. AB/BA interleaved warmup (flushed) then timed reps.
    for (int r = 0; r < args.warmup; ++r) {
        do_flush();
        if ((r & 1) == 0) {
            (void)launch_raw();
            do_flush();
            (void)launch_pk();
        } else {
            (void)launch_pk();
            do_flush();
            (void)launch_raw();
        }
    }
    hck(hipStreamSynchronize(stream), "sync_warm");

    std::vector<double> raw_ev, pk_ev, raw_wall, pk_wall;
    raw_ev.reserve(size_t(args.reps));
    pk_ev.reserve(size_t(args.reps));
    raw_wall.reserve(size_t(args.reps));
    pk_wall.reserve(size_t(args.reps));

    auto time_one = [&](bool is_raw) {
        do_flush();
        hck(hipStreamSynchronize(stream), "sync_flush");
        const auto t0 = std::chrono::steady_clock::now();
        hck(hipEventRecord(ev0, stream), "ev_rec0");
        (void)(is_raw ? launch_raw() : launch_pk());
        hck(hipEventRecord(ev1, stream), "ev_rec1");
        hck(hipEventSynchronize(ev1), "ev_sync");
        const auto t1 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        hck(hipEventElapsedTime(&ms, ev0, ev1), "ev_elapsed");
        const double wall_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (is_raw) {
            raw_ev.push_back(double(ms));
            raw_wall.push_back(wall_ms);
        } else {
            pk_ev.push_back(double(ms));
            pk_wall.push_back(wall_ms);
        }
    };
    for (int r = 0; r < args.reps; ++r) {
        if ((r & 1) == 0) {
            time_one(true);
            time_one(false);
        } else {
            time_one(false);
            time_one(true);
        }
    }

    hck(hipStreamSynchronize(stream), "sync_end");
    // Sticky error check after all launches (should remain 0).
    uint32_t err_end = 0u;
    hck(hipMemcpy(&err_end, d_err, 4u, hipMemcpyDeviceToHost), "err_end");
    if (err_end != 0u) {
        std::fprintf(stderr, "sticky d_err=0x%x shape=%s\n", err_end, sh.name);
        all_ok = false;
    }

    res.raw_ev_ms = median_ms(raw_ev);
    res.pk_ev_ms = median_ms(pk_ev);
    res.raw_wall_ms = median_ms(raw_wall);
    res.pk_wall_ms = median_ms(pk_wall);
    res.raw_w_gbs = double(raw_w_bytes) / (res.raw_ev_ms * 1e6);
    res.pk_w_gbs = double(pk_w_bytes) / (res.pk_ev_ms * 1e6);
    res.raw_tot_gbs = double(raw_tot) / (res.raw_ev_ms * 1e6);
    res.pk_tot_gbs = double(pk_tot) / (res.pk_ev_ms * 1e6);
    res.scale_overhead = res.pk_ev_ms / (res.raw_ev_ms * res.ratio_w);
    res.ok = parity_ok && err_end == 0u;

    std::printf("TIMING %-12s raw_ev=%.4f ms pk_ev=%.4f ms speedup=%.3fx "
                "raw_wall=%.4f ms pk_wall=%.4f ms\n",
                sh.name, res.raw_ev_ms, res.pk_ev_ms, res.raw_ev_ms / res.pk_ev_ms,
                res.raw_wall_ms, res.pk_wall_ms);
    std::printf("BW     %-12s raw_W=%.1f GB/s pk_W=%.1f GB/s raw_tot=%.1f GB/s "
                "pk_tot=%.1f GB/s delta=%.4f ms scale_vs_bytes=%.3fx%s\n",
                sh.name, res.raw_w_gbs, res.pk_w_gbs, res.raw_tot_gbs, res.pk_tot_gbs,
                res.raw_ev_ms - res.pk_ev_ms, res.scale_overhead,
                res.scale_overhead <= 1.08 ? " (<=1.08 PASS)" : " (>1.08 SLOW)");

    hck(hipEventDestroy(ev0), "ev0_destroy");
    hck(hipEventDestroy(ev1), "ev1_destroy");
    (void)hipFree(d_w);
    (void)hipFree(d_c);
    (void)hipFree(d_x);
    (void)hipFree(d_yr);
    (void)hipFree(d_yp);
    (void)hipFree(d_err);
    return res;
}

} // namespace

int main(int argc, char **argv) {
    const Args args = parse_args(argc, argv);
    const Shape shapes[] = {
        {"5632x5632", 5632u, 5632u},
        {"7168x5632", 7168u, 5632u},
        {"8192x5632", 8192u, 5632u},
        {"22528x5632", 22528u, 5632u},
    };
    const size_t flush_bytes = args.flush_mb * 1024ull * 1024ull;
    uint8_t *d_flush = dalloc<uint8_t>(flush_bytes);
    hck(hipMemset(d_flush, 0, flush_bytes), "flush_init");
    hipStream_t stream = nullptr;

    std::printf("BENCH_CFG reps=%d warmup=%d flush_mb=%zu (AB/BA interleaved, M=4, "
                "gauss std=0.02, event+wall medians)\n",
                args.reps, args.warmup, args.flush_mb);
    bool all_ok = true;
    std::vector<Result> results;
    for (const Shape &sh : shapes) {
        results.push_back(bench_shape(sh, args, d_flush, flush_bytes, stream, all_ok));
    }
    (void)hipFree(d_flush);

    std::printf("\nBENCH_SUMMARY shape        bpw    ratio  raw_ev_ms pk_ev_ms speedup "
                "rawW_GB/s pkW_GB/s rawTot   pkTot   scale  parity\n");
    for (const Result &r : results) {
        std::printf("BENCH_ROW     %-12s %6.3f %6.4f %9.4f %8.4f %6.3fx %9.1f %8.1f "
                    "%7.1f %7.1f %5.3fx %s(h=%016llx/%016llx d=%u)\n",
                    r.name.c_str(), r.bits_per_weight, r.ratio_w, r.raw_ev_ms,
                    r.pk_ev_ms, r.raw_ev_ms / r.pk_ev_ms, r.raw_w_gbs, r.pk_w_gbs,
                    r.raw_tot_gbs, r.pk_tot_gbs, r.scale_overhead,
                    r.ok ? "PASS " : "FAIL ", (unsigned long long)r.hash_raw,
                    (unsigned long long)r.hash_pk, r.diffs);
    }
    std::printf("BENCH_VERDICT %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
