#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "hmf8_gfx1151.hip"

namespace {

using namespace hmf8;

constexpr double kRankBandwidthGBs = 243.6;
constexpr int kWarmup = 4;
constexpr int kPairs = 12;
constexpr size_t kFlushBytes = 64ull << 20; // 64 MiB (>= 2x gfx1151 32 MiB MALL)
constexpr unsigned kFlushThreads = 256u * 512u;

// Measured rank0 DeepSeek V4.1 Flash 1214 TEXT F8_E4M3 exponent histogram (170 tensors, 1.063 GB).
constexpr std::array<uint64_t, kExpSymbols> kRealTextExpHist = {
    206775,   220178,   428686,   855336,
    1711977,  3413783,  6786221,  13353621,
    25700677, 48241392, 89199693, 160663626,
    259004559, 292821363, 145798345, 14849832,
};

struct Shape {
    const char *label;
    uint32_t rows;
    uint32_t cols;
};

// Real F8_E4M3 shard shapes from rank0.manifest.json.
constexpr Shape kShapes[] = {
    {"text_wo_a_2048x4096", 2048, 4096},
    {"text_wo_a_3072x4096", 3072, 4096},
    {"text_sh_w13_768x5120", 768, 5120},
    {"text_sh_w2_5120x768", 5120, 768},
    {"text_engram_25600x2048", 25600, 2048},
    {"mtp_largest_5120x5120", 5120, 5120},
};

[[noreturn]] void die(const char *msg, const char *detail = nullptr) {
    if (detail) {
        std::fprintf(stderr, "FATAL: %s: %s\n", msg, detail);
    } else {
        std::fprintf(stderr, "FATAL: %s\n", msg);
    }
    std::exit(1);
}

void check_hip(hipError_t e, const char *what) {
    if (e != hipSuccess) die(what, hipGetErrorString(e));
}

void check_hm(Status s, const char *what) {
    if (s != HM_OK) die(what);
}

uint64_t fnv64(const void *data, size_t nbytes) {
    const auto *p = static_cast<const uint8_t *>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

template <class T>
struct DevBuf {
    T *ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n) : count(n) {
        check_hip(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc");
    }
    explicit DevBuf(const std::vector<T> &host) : DevBuf(host.size()) {
        upload(host);
    }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    ~DevBuf() {
        if (ptr) (void)hipFree(ptr);
    }
    void upload(const std::vector<T> &host) {
        check_hip(hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
                  "hipMemcpy H2D");
    }
    void zero() {
        check_hip(hipMemset(ptr, 0, count * sizeof(T)), "hipMemset");
    }
    std::vector<T> download() const {
        std::vector<T> host(count);
        check_hip(hipMemcpy(host.data(), ptr, count * sizeof(T), hipMemcpyDeviceToHost),
                  "hipMemcpy D2H");
        return host;
    }
};

__global__ void flush_cache_kernel(const uint4 *__restrict__ data, unsigned *__restrict__ sink,
                                   size_t words) {
    const size_t tid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned sum = 0u;
    for (size_t i = tid; i < words; i += kFlushThreads) {
        const uint4 v = data[i];
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[tid] = sum;
}

struct FlushState {
    DevBuf<uint4> buf{kFlushBytes / sizeof(uint4)};
    DevBuf<unsigned> sink{kFlushThreads};
    FlushState() {
        check_hip(hipMemset(buf.ptr, 0x5a, kFlushBytes), "hipMemset flush");
    }
    void run(hipStream_t stream) {
        flush_cache_kernel<<<kFlushThreads / 256u, 256u, 0, stream>>>(
            buf.ptr, sink.ptr, buf.count);
        check_hip(hipGetLastError(), "flush_cache_kernel launch");
    }
};

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = bit_cast_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

double median(std::array<double, kPairs> v) {
    std::sort(v.begin(), v.end());
    return 0.5 * (v[kPairs / 2 - 1] + v[kPairs / 2]);
}

void test_device_nan_rejection(hipStream_t stream, DevBuf<uint32_t> &err) {
    constexpr uint32_t R = 32, C = 32;
    std::vector<uint16_t> x(C, f32_to_bf16_rne(1.0f));
    std::vector<uint8_t> w(size_t(R) * C, 0x38u);
    std::vector<uint8_t> s(1, 127u);
    w[5] = 0x7Fu; // E4M3 +NaN
    std::vector<uint8_t> packed;
    check_hm(pack(w.data(), R, C, packed), "pack NaN weight");
    if (!validate(packed.data(), packed.size())) die("validate NaN packed");

    DevBuf<uint16_t> dx(x);
    DevBuf<uint8_t> dw_raw(w), dw_pak(packed), ds(s);
    DevBuf<float> dy(R);

    for (int p = 0; p < 2; ++p) {
        err.zero();
        Status st = p ? hmf8_gpu::launch_hmf8_gemv<1, true>(stream, dx.ptr, dw_pak.ptr, ds.ptr,
                                                            dy.ptr, R, C, err.ptr)
                      : hmf8_gpu::launch_hmf8_gemv<1, false>(stream, dx.ptr, dw_raw.ptr, ds.ptr,
                                                             dy.ptr, R, C, err.ptr);
        check_hm(st, "launch NaN weight");
        check_hip(hipStreamSynchronize(stream), "sync NaN weight");
        if (err.download()[0] != HM_NONFINITE) {
            die(p ? "packed kernel missed E4M3 NaN" : "raw kernel missed E4M3 NaN");
        }
    }

    w[5] = 0x38u;
    s[0] = 255u; // E8M0 NaN scale
    check_hm(pack(w.data(), R, C, packed), "pack NaN scale");
    dw_raw.upload(w);
    dw_pak.upload(packed);
    ds.upload(s);
    for (int p = 0; p < 2; ++p) {
        err.zero();
        Status st = p ? hmf8_gpu::launch_hmf8_gemv<1, true>(stream, dx.ptr, dw_pak.ptr, ds.ptr,
                                                            dy.ptr, R, C, err.ptr)
                      : hmf8_gpu::launch_hmf8_gemv<1, false>(stream, dx.ptr, dw_raw.ptr, ds.ptr,
                                                             dy.ptr, R, C, err.ptr);
        check_hm(st, "launch NaN scale");
        check_hip(hipStreamSynchronize(stream), "sync NaN scale");
        if (err.download()[0] != HM_NONFINITE) {
            die(p ? "packed kernel missed E8M0 255 scale" : "raw kernel missed E8M0 255 scale");
        }
    }
    std::printf("nan_rejection_gate=PASS\n");
}

template <unsigned M>
void bench_shape_m(const Shape &sh, const std::vector<uint8_t> &raw,
                   const std::vector<uint8_t> &packed, const std::vector<uint8_t> &scales,
                   const DevBuf<uint8_t> &d_raw, const DevBuf<uint8_t> &d_packed,
                   const DevBuf<uint8_t> &d_scales, FlushState &flush,
                   DevBuf<uint32_t> &err, hipStream_t stream,
                   hipEvent_t ev_start, hipEvent_t ev_stop) {
    std::mt19937 rng(0x1151u + M * 17u + sh.rows * 3u + sh.cols);
    std::vector<uint16_t> x(static_cast<size_t>(M) * sh.cols);
    for (auto &v : x) {
        float f = (int(rng() % 2049) - 1024) / 1024.0f;
        v = f32_to_bf16_rne(f);
    }

    std::vector<float> oracle(size_t(M) * sh.rows, 0.f);
    check_hm(emulate_gemv_raw<M>(x.data(), raw.data(), scales.data(), oracle.data(),
                                 sh.rows, sh.cols),
             "CPU oracle");
    const uint64_t oracle_fnv = fnv64(oracle.data(), oracle.size() * sizeof(float));

    DevBuf<uint16_t> dx(x);
    DevBuf<float> dy(static_cast<size_t>(M) * sh.rows);

    auto run_once = [&](bool is_packed, double &gpu_ms, double &wall_ms) {
        flush.run(stream);
        check_hip(hipStreamSynchronize(stream), "sync after flush");
        auto t0 = std::chrono::steady_clock::now();
        check_hip(hipEventRecord(ev_start, stream), "event start");
        Status st = is_packed
                        ? hmf8_gpu::launch_hmf8_gemv<M, true>(stream, dx.ptr, d_packed.ptr,
                                                              d_scales.ptr, dy.ptr,
                                                              sh.rows, sh.cols, err.ptr)
                        : hmf8_gpu::launch_hmf8_gemv<M, false>(stream, dx.ptr, d_raw.ptr,
                                                               d_scales.ptr, dy.ptr,
                                                               sh.rows, sh.cols, err.ptr);
        check_hm(st, "launch_hmf8_gemv");
        check_hip(hipEventRecord(ev_stop, stream), "event stop");
        check_hip(hipEventSynchronize(ev_stop), "event sync");
        auto t1 = std::chrono::steady_clock::now();
        float ms_f = 0.f;
        check_hip(hipEventElapsedTime(&ms_f, ev_start, ev_stop), "event elapsed");
        gpu_ms = double(ms_f);
        wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    };

    auto verify_out = [&](const char *variant) {
        if (err.download()[0] != HM_OK) die("device_error nonzero", variant);
        auto out = dy.download();
        const uint64_t got_fnv = fnv64(out.data(), out.size() * sizeof(float));
        if (got_fnv != oracle_fnv ||
            std::memcmp(out.data(), oracle.data(), out.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "MISMATCH %s M=%u %s oracle=%016llx got=%016llx\n",
                         sh.label, M, variant,
                         static_cast<unsigned long long>(oracle_fnv),
                         static_cast<unsigned long long>(got_fnv));
            die("parity gate failed", variant);
        }
    };

    // Correctness check first (before any timing counts).
    err.zero();
    for (int i = 0; i < kWarmup; ++i) {
        double g = 0, w = 0;
        run_once(false, g, w);
        if (i == 0) verify_out("raw");
        run_once(true, g, w);
        if (i == 0) verify_out("packed");
    }

    // AB/BA interleaved measured pairs.
    std::array<double, kPairs> raw_gpu{}, pak_gpu{}, raw_wall{}, pak_wall{};
    for (int p = 0; p < kPairs; ++p) {
        const bool packed_first = (p & 1) != 0;
        if (packed_first) {
            run_once(true, pak_gpu[p], pak_wall[p]);
            run_once(false, raw_gpu[p], raw_wall[p]);
        } else {
            run_once(false, raw_gpu[p], raw_wall[p]);
            run_once(true, pak_gpu[p], pak_wall[p]);
        }
    }
    if (err.download()[0] != HM_OK) die("device_error nonzero after bench");

    const double med_raw_gpu = median(raw_gpu);
    const double med_pak_gpu = median(pak_gpu);
    const double med_raw_wall = median(raw_wall);
    const double med_pak_wall = median(pak_wall);
    const double io_raw = double(raw.size() + scales.size() + x.size() * 2 + dy.count * 4);
    const double io_pak = double(packed.size() + scales.size() + x.size() * 2 + dy.count * 4);
    const double raw_gbs = io_raw / (med_raw_gpu * 1e6);
    const double pak_phys_gbs = io_pak / (med_pak_gpu * 1e6);
    const double pak_eff_gbs = io_raw / (med_pak_gpu * 1e6);

    std::printf(
        "{\"shape\":\"%s\",\"M\":%u,\"N\":%u,\"K\":%u,\"raw_bytes\":%zu,\"packed_bytes\":%zu,"
        "\"bpw\":%.4f,\"fnv64\":\"%016llx\",\"correct\":true,"
        "\"raw_gpu_ms\":%.5f,\"packed_gpu_ms\":%.5f,\"gpu_speedup\":%.4f,"
        "\"raw_wall_ms\":%.5f,\"packed_wall_ms\":%.5f,"
        "\"raw_gbs\":%.2f,\"packed_phys_gbs\":%.2f,\"packed_eff_gbs\":%.2f,"
        "\"raw_bw_pct\":%.2f,\"packed_phys_bw_pct\":%.2f}\n",
        sh.label, M, sh.rows, sh.cols, raw.size(), packed.size(),
        (double(packed.size()) * 8.0) / double(raw.size()),
        static_cast<unsigned long long>(oracle_fnv),
        med_raw_gpu, med_pak_gpu, med_raw_gpu / med_pak_gpu,
        med_raw_wall, med_pak_wall,
        raw_gbs, pak_phys_gbs, pak_eff_gbs,
        100.0 * raw_gbs / kRankBandwidthGBs,
        100.0 * pak_phys_gbs / kRankBandwidthGBs);
}

void bench_shape(const Shape &sh, FlushState &flush, DevBuf<uint32_t> &err,
                 hipStream_t stream, hipEvent_t ev_start, hipEvent_t ev_stop) {
    std::mt19937 rng(0xD5E8u + sh.rows * 31u + sh.cols);
    std::discrete_distribution<int> exp_dist(kRealTextExpHist.begin(), kRealTextExpHist.end());
    const size_t total = size_t(sh.rows) * sh.cols;
    std::vector<uint8_t> raw(total);
    for (size_t i = 0; i < total; ++i) {
        const uint32_t e = static_cast<uint32_t>(exp_dist(rng));
        uint32_t sm = rng() & 15u;
        if (e == 15u && (sm & 7u) == 7u) sm &= ~1u; // avoid E4M3 NaN (0x7F/0xFF)
        raw[i] = recompose_e4m3(e, sm);
    }
    const size_t scale_count = size_t((sh.rows + 31u) / 32u) * (sh.cols / 32u);
    std::vector<uint8_t> scales(scale_count);
    for (auto &s : scales) s = static_cast<uint8_t>(118u + (rng() % 5u));

    std::vector<uint8_t> packed;
    check_hm(pack(raw.data(), sh.rows, sh.cols, packed), "pack");
    if (!validate(packed.data(), packed.size())) die("validate failed", sh.label);

    DevBuf<uint8_t> d_raw(raw), d_packed(packed), d_scales(scales);
    bench_shape_m<1>(sh, raw, packed, scales, d_raw, d_packed, d_scales, flush, err, stream,
                     ev_start, ev_stop);
    bench_shape_m<4>(sh, raw, packed, scales, d_raw, d_packed, d_scales, flush, err, stream,
                     ev_start, ev_stop);
    bench_shape_m<8>(sh, raw, packed, scales, d_raw, d_packed, d_scales, flush, err, stream,
                     ev_start, ev_stop);
}

} // namespace

int main() {
    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    std::printf("device=%s arch=%s warp=%d warmup=%d pairs=%d flush_mib=%zu\n",
                prop.name, prop.gcnArchName, prop.warpSize,
                kWarmup, kPairs, kFlushBytes >> 20);

    hipStream_t stream = nullptr;
    check_hip(hipStreamCreate(&stream), "hipStreamCreate");
    hipEvent_t ev_start = nullptr, ev_stop = nullptr;
    check_hip(hipEventCreate(&ev_start), "hipEventCreate start");
    check_hip(hipEventCreate(&ev_stop), "hipEventCreate stop");

    DevBuf<uint32_t> err(1);
    test_device_nan_rejection(stream, err);

    FlushState flush;
    for (const Shape &sh : kShapes) {
        bench_shape(sh, flush, err, stream, ev_start, ev_stop);
    }

    check_hip(hipEventDestroy(ev_start), "hipEventDestroy start");
    check_hip(hipEventDestroy(ev_stop), "hipEventDestroy stop");
    check_hip(hipStreamDestroy(stream), "hipStreamDestroy");
    return 0;
}
