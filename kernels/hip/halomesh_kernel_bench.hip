#include <hip/hip_runtime.h>
#include "../tests/bench_check.hpp"
#include "../tests/oracle.hpp"
#include "../tests/v9_routes.hpp"
#include "../tests/index_slots.hpp"
#include "halomesh_graph.hpp"
#include "variants.hpp"
#include "common.hpp"
#include <array>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <random>
#include <string_view>
#include <type_traits>

namespace {
using std::vector;
constexpr float bandwidth = 243.60f, compute = 50.54f;
std::mt19937 rng(1151);

void check(hipError_t status) {
    if (status != hipSuccess) fail(hipGetErrorString(status));
}
void check(hm_status_t status) {
    if (status != HM_OK)
        fail(status == HM_INVALID_ARGUMENT ? "invalid ABI argument" : "HIP launch failed");
}

template <class T> struct Buffer {
    T *p;
    size_t size;
    explicit Buffer(size_t n) : size(n) {
        check(hipMalloc(&p, n * sizeof(T)));
        check(hipMemset(p, 0xff, n * sizeof(T)));
    }
    explicit Buffer(const vector<T> &v) : Buffer(v.size()) {
        check(hipMemcpy(p, v.data(), size * sizeof(T), hipMemcpyHostToDevice));
    }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    ~Buffer() { check(hipFree(p)); }
    void poison(int byte = 0xff) {
        check(hipMemsetAsync(p, byte, size * sizeof(T)));
    }
    vector<T> read() const {
        vector<T> h(size);
        check(hipMemcpy(h.data(), p, size * sizeof(T), hipMemcpyDeviceToHost));
        return h;
    }
};

// Sweep three times the target's 32 MiB MALL before the start event.
// Cold rates still count logical bytes. Only hardware counters can report
// how many of those bytes actually crossed the DRAM interface.
constexpr unsigned sweep_bytes = 96u << 20;
constexpr unsigned sweep_threads = 256 * 768;
__global__ void sweep(const uint4 *data, unsigned *sink) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned sum = 0;
    for (unsigned i = tid; i < sweep_bytes / sizeof(uint4); i += sweep_threads) {
        uint4 v = data[i];
        sum ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    sink[tid] = sum;
}

struct ColdBuffers {
    Buffer<uint4> data{sweep_bytes / sizeof(uint4)};
    Buffer<unsigned> sink{sweep_threads};
};

// Gate mode emits one row per timed sample, only after every check and
// resource teardown succeeds. Compare identical keys with --metric NAME:lower.
struct Measurement {
    const char *name;
    int m, n, k;
    std::array<float, 10> times;
};

struct Bench {
    vector<Measurement> *gate;
    bool reverse = false;
    std::optional<ColdBuffers> cold;
    Buffer<uint32_t> error{vector<uint32_t>{0}};
    hm_context ctx{nullptr, error.p};
    hipEvent_t begin, end;
    explicit Bench(bool evict, vector<Measurement> *samples) : gate(samples) {
        if (evict) cold.emplace();
        check(hipEventCreate(&begin));
        check(hipEventCreate(&end));
    }
    ~Bench() {
        check(hipEventDestroy(begin));
        check(hipEventDestroy(end));
    }

    // Logical I/O and useful work. Repeated buffers can hit cache. No
    // physical DRAM or instruction-count claim is inferred from these rates.
    // Projections count 2MNK per product. Other kernels count scalar
    // arithmetic (+,-,*,/) excluding conversions, comparisons and transcendentals.
    template <class Launch, class Verify>
    void run(const char *name, int m, int n, int k, size_t bytes, size_t flops, Launch launch,
             Verify verify) {
        for (int i = 0; i < 4; i++)
            check(launch());
        std::array<float, 10> times;
        for (float &ms : times) {
            if (cold) {
                sweep<<<sweep_threads / 256, 256>>>(cold->data.p, cold->sink.p);
                check(hipGetLastError());
            }
            check(hipEventRecord(begin));
            check(launch());
            check(hipEventRecord(end));
            check(hipEventSynchronize(end));
            check(hipEventElapsedTime(&ms, begin, end));
            if (!(ms > 0 && std::isfinite(ms))) fail("invalid HIP elapsed time");
        }
        switch (error.read()[0]) {
        case HM_OK:
            break;
        case HM_NONFINITE:
            fail("device rejected numeric input or output");
        case HM_TIMEOUT:
            fail("expert completion timeout");
        default:
            fail("invalid device input");
        }
        Errors e{0, 0, name};
        verify(e);
        if (gate) {
            gate->push_back({name, m, n, k, times});
            return;
        }
        std::sort(times.begin(), times.end());
        float ms = (times[4] + times[5]) * .5f;
        float gb = bytes / (ms * 1.e6f), tf = flops / (ms * 1.e9f);
        std::printf("{\"kernel\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,"
                    "\"max_abs\":%.9g,\"max_rel\":%.9g,\"median_ms\":%.7g,"
                    "\"min_ms\":%.7g,\"max_ms\":%.7g,\"logical_GB_s\":%.6g,"
                    "\"TFLOPS\":%.6g,\"bandwidth_pct\":%.6g,\"compute_pct\":%.6g}\n",
                    name, m, n, k, e.abs, e.rel, ms, times.front(), times.back(), gb, tf,
                    100 * gb / bandwidth, 100 * tf / compute);
    }
};

vector<hm_bf16> inputs(size_t size) {
    vector<hm_bf16> v(size);
    for (auto &x : v)
        x = ref::bf((int(rng() % 2049) - 1024) / 1024.f);
    return v;
}
vector<float> random_floats(size_t size) {
    vector<float> v(size);
    for (auto &x : v)
        x = (int(rng() % 65536) - 32768) / 16384.f;
    return v;
}

struct Matrix {
    vector<uint8_t> data, scales;
    Matrix(int n, int k, bool eight)
        : data(n * k / (eight ? 1 : 2)), scales((eight ? (n + 31) / 32 : n) * (k / 32)) {
        for (auto &u : data) {
            u = rng();
            if (eight && (u & 127) == 127) u ^= 1;
        }
        for (auto &u : scales)
            u = (eight ? 117 : 123) + rng() % 3;
    }
    size_t bytes() const { return data.size() + scales.size(); }
};

void projections(Bench &b, int m, int n, int k, bool eight) {
    auto x = inputs(m * k);
    Matrix w(n, k, eight);
    Buffer<hm_bf16> dx(x);
    Buffer<uint8_t> dw(w.data), ds(w.scales);
    hm_weights weights{dw.p, ds.p};
    auto expected = ref::project(x, w.data, w.scales, n, k, eight);
    Buffer<float> y(m * n);
    size_t bytes = (m * k * 2) + w.bytes() + m * n * 4;
    size_t flops = size_t(2) * m * n * k;
    auto verify = [&](Errors &e) {
        auto out = y.read();
        for (size_t i = 0; i < out.size(); i++)
            e.compare(out[i], expected[i], 3.e-4f, 2.e-5f);
    };
    b.run(
        eight ? "fp8_wmma" : "mxfp4_wmma", m, n, k, bytes, flops,
        [&] {
            return eight ? hm_fp8_ue8m0_gemm_wmma_bf16(b.ctx, dx.p, weights, y.p, HM_FP32, m, n, k)
                         : hm_mxfp4_gemm_wmma_bf16(b.ctx, dx.p, weights, y.p, HM_FP32, m, n, k);
        },
        verify);
    if (m != 1) return;
    check(hipMemset(y.p, 0xff, n * sizeof(float)));
    b.run(
        eight ? "fp8_gemv" : "mxfp4_gemv", m, n, k, bytes, flops,
        [&] {
            return eight ? hm_fp8_ue8m0_gemv_bf16(b.ctx, dx.p, weights, y.p, HM_FP32, n, k)
                         : hm_mxfp4_gemv_bf16(b.ctx, dx.p, weights, {}, y.p, HM_FP32, n, k);
        },
        verify);
    if (eight) return;
    Matrix up(n, k, false);
    Buffer<uint8_t> du(up.data), su(up.scales);
    Buffer<hm_bf16> fused(n);
    auto second = ref::project(x, up.data, up.scales, n, k, false);
    b.run(
        "mxfp4_swiglu", 1, n, k, bytes + up.bytes() - 2 * n, 2 * flops,
        [&] {
            return hm_mxfp4_gemv_bf16(b.ctx, dx.p, weights, {du.p, su.p}, fused.p, HM_BF16, n, k);
        },
        [&](Errors &e) {
            auto out = fused.read();
            for (int i = 0; i < n; i++) {
                float g = ref::expand(ref::bf(expected[i])), u = ref::expand(ref::bf(second[i]));
                e.compare(ref::expand(out[i]), ref::expand(ref::bf(ref::swiglu(g, u))));
            }
        });
}

void cache(Bench &b, int m) {
    auto x = inputs(m * 512), key = inputs(m * 128);
    std::fill_n(x.begin(), 16, 0);
    std::fill_n(key.begin(), 32, 0);
    Buffer<hm_bf16> dx(x), dk(key), y(x.size()), out(key.size());
    vector<hm_bf16> decoded(x.size()), indices(key.size());
    vector<uint8_t> packed(m * HM_KV_BYTES), window(m * HM_WINDOW_BYTES);
    Buffer<uint8_t> p(packed.size()), w(window.size());
    for (int r = 0; r < m; r++)
        ref::kv(x.data() + r * 512, key.data() + r * 128, packed.data() + HM_KV_BYTES * r,
                decoded.data() + r * 512, indices.data() + r * 128);
    size_t bytes = packed.size() + 2 * (x.size() + key.size());
    b.run(
        "kv_pack", m, 512, 128, bytes, m * (640 + 36),
        [&] { return hm_kv_pack_fp4_e4m3(b.ctx, dx.p, dk.p, p.p, m); },
        [&](Errors &e) { e.exact(p.read(), packed); });
    b.run(
        "kv_unpack", m, 512, 128, bytes, m * 640,
        [&] { return hm_kv_unpack_fp4_e4m3(b.ctx, p.p, y.p, out.p, m); },
        [&](Errors &e) {
            e.exact(y.read(), decoded);
            e.exact(out.read(), indices);
        });
    for (int r = 0; r < m; r++)
        ref::window(x.data() + r * 512, window.data() + HM_WINDOW_BYTES * r,
                    decoded.data() + r * 512);
    bytes = window.size() + 2 * x.size();
    b.run(
        "window_quant", m, 512, 0, bytes, m * 528,
        [&] { return hm_window_kv_quant_fp8(b.ctx, dx.p, w.p, m); },
        [&](Errors &e) { e.exact(w.read(), window); });
    check(hipMemset(y.p, 0xff, y.size * 2));
    b.run(
        "window_unpack", m, 512, 0, bytes, m * 512,
        [&] { return hm_window_kv_unpack_fp8(b.ctx, w.p, y.p, m); },
        [&](Errors &e) { e.exact(y.read(), decoded); });
}

void routing(Bench &b, int m, int n) {
    auto x = random_floats(m * n), bias = random_floats(n);
    // One tied row tests the index tie-break and selection-only correction.
    std::fill_n(x.begin(), n, 0.f);
    std::fill_n(bias.begin(), 6, 3.f);
    if (m > 1) x[n] = -100.f;
    if (m > 2) x[2 * n] = 90.f;
    Buffer<float> dx(x), db(bias), weights(m * 6);
    Buffer<uint32_t> ids(m * 6), counts(n), offsets(n + 1), jobs(m * 6);
    vector<uint32_t> expected(m * 6);
    vector<float> values(m * 6);
    for (int r = 0; r < m; r++)
        ref::route(&x[r * n], bias.data(), n, &expected[6 * r], &values[6 * r]);
    b.run(
        "topk6_decode", m, n, 0, (m * n + n + 12 * m) * 4, m * (2 * n + 18),
        [&] {
            return hm_moe_route_topk6_fp32(b.ctx, dx.p, db.p, ids.p, weights.p, nullptr, nullptr,
                                           nullptr, m, n);
        },
        [&](Errors &e) {
            e.exact(ids.read(), expected);
            auto actual = weights.read();
            for (int j = 0; j < 6 * m; j++) e.compare(actual[j], values[j], 2.e-7f, 2.e-6f);
        });
    b.run(
        "topk6", m, n, 0, (m * n + 3 * n + 1 + 18 * m) * 4, m * (2 * n + 18),
        [&] {
            return hm_moe_route_topk6_fp32(b.ctx, dx.p, db.p, ids.p, weights.p, counts.p, offsets.p,
                                           jobs.p, m, n);
        },
        [&](Errors &e) {
            e.exact(ids.read(), expected);
            auto actual = weights.read();
            for (int j = 0; j < 6 * m; j++)
                e.compare(actual[j], values[j], 2.e-7f, 2.e-6f);
            auto index = offsets.read(), count = counts.read(), order = jobs.read();
            vector<bool> seen(m * 6);
            if (index.front() || index.back() != seen.size()) fail("invalid expert offsets");
            for (int i = 0; i < n; i++) {
                if (index[i + 1] < index[i] || index[i + 1] > seen.size() ||
                    count[i] != index[i + 1] - index[i])
                    fail("invalid expert histogram");
                for (unsigned j = index[i]; j < index[i + 1]; j++) {
                    unsigned slot = order[j];
                    if (slot >= seen.size() || seen[slot] || expected[slot] != unsigned(i))
                        fail("invalid scatter");
                    seen[slot] = true;
                }
            }
        });
}

void mixing(Bench &b, int m, int n) {
    auto x = inputs(m * n), weight = inputs(n);
    std::fill_n(x.begin(), n, ref::bf(1.e-10f));
    Buffer<hm_bf16> dx(x), dw(weight), y(x.size());
    auto norm = ref::rms(x, weight, 1.e-20f);
    b.run(
        "rmsnorm", m, n, 0, 4 * m * n + 2 * n, m * (4 * n + 1),
        [&] { return hm_rmsnorm_bf16(b.ctx, dx.p, dw.p, y.p, m, n, 1.e-20f); },
        [&](Errors &e) {
            auto out = y.read();
            for (int i = 0; i < m * n; i++)
                e.compare(ref::expand(out[i]), ref::expand(norm[i]), 0, .008f);
        });

    auto mixes = random_floats(m * 24), scale = random_floats(3), base = random_floats(24);
    Buffer<float> dm(mixes), ds(scale), db(base), result(mixes.size());
    vector<float> want(mixes.size());
    for (int i = 0; i < m; i++)
        ref::sinkhorn(&mixes[24 * i], scale.data(), base.data(), &want[24 * i]);
    b.run(
        "sinkhorn", m, 4, 4, (48 * m + 27) * 4, m * (48 + 24 + 16 + 44 + 39 * 32),
        [&] { return hm_mhc_sinkhorn_fp32(b.ctx, dm.p, ds.p, db.p, result.p, m); },
        [&](Errors &e) {
            auto out = result.read();
            for (int i = 0; i < 24 * m; i++)
                e.compare(out[i], want[i], 2.e-6f, 5.e-6f);
        });

    auto a = random_floats(m * n), c = random_floats(m * n), d = random_floats(m * n);
    a[0] = 0x1p27f;
    c[0] = -0x1p27f;
    d[0] = 3;
    Buffer<float> da(a), dc(c), dd(d), sum(m * n);
    vector<float> f(m * n);
    vector<hm_bf16> h(m * n);
    for (int i = 0; i < m * n; i++) {
        f[i] = (a[i] + c[i]) + d[i];
        h[i] = ref::bf(f[i]);
    }
    b.run(
        "reduce3_fp32", m, n, 0, 16 * m * n, 2 * m * n,
        [&] { return hm_fp32_reduce3_bf16(b.ctx, da.p, dc.p, dd.p, sum.p, HM_FP32, m * n); },
        [&](Errors &e) { e.exact(sum.read(), f); });
    b.run(
        "reduce3_bf16", m, n, 0, 14 * m * n, 2 * m * n,
        [&] { return hm_fp32_reduce3_bf16(b.ctx, da.p, dc.p, dd.p, y.p, HM_BF16, m * n); },
        [&](Errors &e) { e.exact(y.read(), h); });
}

// Run these after the timed cases to preserve their input sequence and JSONL keys.
void dispatch_edges(Bench &b) {
    Errors errors;
    // More than one GEMV chunk, uneven split K, and partial 64x64 tiles.
    for (auto [m, n, k] : {std::array{1, 37, 5152}, std::array{16, 33, 2080},
                           std::array{449, 449, 96}}) {
        auto x = inputs(m * k);
        Buffer<hm_bf16> dx(x);
        for (bool eight : {false, true}) {
            Matrix w(n, k, eight);
            Buffer<uint8_t> data(w.data), scales(w.scales);
            Buffer<float> y(m * n);
            auto project = eight ? hm_fp8_ue8m0_gemm_wmma_bf16 : hm_mxfp4_gemm_wmma_bf16;
            check(project(b.ctx, dx.p, {data.p, scales.p}, y.p, HM_FP32, m, n, k));
            auto got = y.read();
            auto want = ref::project(x, w.data, w.scales, n, k, eight);
            for (size_t i = 0; i < got.size(); i++)
                errors.compare(got[i], want[i], 3.e-4f, 2.e-5f);
        }
    }
    for (unsigned width : {6144, 6151}) {
        auto x = inputs(2 * width), weight = inputs(width);
        Buffer<hm_bf16> dx(x), dw(weight), y(x.size());
        check(hm_rmsnorm_bf16(b.ctx, dx.p, dw.p, y.p, 2, width, 1.e-20f));
        auto got = y.read(), want = ref::rms(x, weight, 1.e-20f);
        for (size_t i = 0; i < got.size(); i++)
            errors.compare(ref::expand(got[i]), ref::expand(want[i]), 0, .008f);
    }
    if (b.error.read()[0]) fail("projection or RMSNorm dispatch edge mismatch");
}

void scale_edges(Bench &b) {
    vector<hm_bf16> input(32);
    input[0] = ref::bf(1);
    Buffer<hm_bf16> x(input), y(3);
    Buffer<uint8_t> w(vector<uint8_t>(48, 0x22)), s(vector<uint8_t>{0, 127, 254});
    vector<hm_bf16> expected{0x0040, 0x3f80, 0x7f00};
    Errors e;
    check(hm_mxfp4_gemv_bf16(b.ctx, x.p, {w.p, s.p}, {}, y.p, HM_BF16, 3, 32));
    e.exact(y.read(), expected);
    check(hipMemset(y.p, 0xff, 6));
    check(hm_mxfp4_gemm_wmma_bf16(b.ctx, x.p, {w.p, s.p}, y.p, HM_BF16, 1, 3, 32));
    e.exact(y.read(), expected);
    if (b.error.read()[0]) fail("UE8M0 finite edge mismatch");
}

void invalid_inputs(Bench &b) {
    Buffer<hm_bf16> x(inputs(32));
    Buffer<float> y(1);
    Buffer<uint8_t> zero(vector<uint8_t>(32)), nan_scale(vector<uint8_t>{255}),
        nan_data(vector<uint8_t>(32, 0x7f));
    if (hm_mxfp4_gemv_bf16(b.ctx, x.p, {zero.p, zero.p}, {}, y.p, HM_FP32, 1, 31) !=
        HM_INVALID_ARGUMENT)
        fail("accepted partial K group");
    check(hm_mxfp4_gemv_bf16(b.ctx, x.p, {zero.p, nan_scale.p}, {}, y.p, HM_FP32, 1, 32));
    if (b.error.read()[0] != HM_NONFINITE) fail("accepted UE8M0 NaN");
    check(hipMemset(b.error.p, 0, sizeof(uint32_t)));
    check(hm_fp8_ue8m0_gemv_bf16(b.ctx, x.p, {nan_data.p, zero.p}, y.p, HM_FP32, 1, 32));
    if (b.error.read()[0] != HM_NONFINITE) fail("accepted E4M3 NaN");
    check(hipMemset(b.error.p, 0, sizeof(uint32_t)));
}
#include "bench_v3.hpp"
#include "bench_history.hpp"
#include "../tests/bench_v6.hpp"
#include "../tests/bench_v9.hpp"
#include "../tests/bench_v10.hpp"
#include "../tests/bench_v14.hpp"
#include "../tests/bench_v15.hpp"
#include "../tests/bench_hc.hpp"
#include "../tests/bench_v16.hpp"
} // namespace

int main(int argc, char **argv) {
    bool cold = false, gate = false, v16_only = false, v15_only = false, reverse = false;
    bool u2_only = false;
    bool grouped_only = argc == 2 && std::string_view(argv[1]) == "--grouped-check";
    bool smoke = argc == 2 && std::string_view(argv[1]) == "--v16b-check";
    std::optional<v9::RouteTrace> trace;
    for (int i = 1; !grouped_only && !smoke && i < argc; i++) {
        std::string_view arg(argv[i]);
        if (arg == "--cold")
            cold = true;
        else if (arg == "--gate")
            gate = true;
        else if (arg == "--v16")
            v16_only = true;
        else if (arg == "--u2")
            u2_only = true;
        else if (arg == "--v15")
            v15_only = true;
        else if (arg == "--reverse")
            reverse = true;
        else if (arg == "--routes" && i + 1 < argc && !trace) {
            std::ifstream file(argv[++i], std::ios::binary);
            if (!trace.emplace().read(file)) fail("invalid route trace");
        } else
            fail("usage: halomesh_kernel_bench --grouped-check | --v16b-check | "
                 "[--cold] [--gate] [--v15|--v16] [--reverse] [--routes FILE|--u2]");
    }
    if ((v15_only && (v16_only || trace || reverse || u2_only)) || (u2_only && trace))
        fail("incompatible benchmark options");
    vector<Measurement> samples;
    hipDeviceProp_t device{};
    check(hipGetDeviceProperties(&device, 0));
    std::string_view arch(device.gcnArchName);
    if (arch.substr(0, arch.find(':')) != HM_TARGET_ARCH)
        fail("device does not match build target");
    check(hipSetDevice(0));
    if (grouped_only || smoke) {
        {
            Bench b(false, &samples);
            grouped_checks(b);
            if (smoke) v16b_checks(b);
        }
        std::puts("{\"correct\": true}");
        return 0;
    }
    if (!gate)
        std::printf("{\"target\":\"%s\",\"seed\":1151,\"warmup\":4,\"runs\":10,"
                    "\"GB_s_ceiling\":%.2f,\"TFLOPS_ceiling\":%.2f,"
                    "\"cache\":\"%s\",\"sweep_bytes\":%u}\n",
                    HM_TARGET_ARCH, bandwidth, compute, cold ? "cold" : "warm",
                    cold ? sweep_bytes : 0);
    if (!v16_only && !u2_only) {
        Bench b(cold, gate ? &samples : nullptr);
        scale_edges(b);
        invalid_inputs(b);
        cancellation_check(b);
        for (int m : {1, 6, 64, 512}) {
            for (bool eight : {false, true}) {
                projections(b, m, 768, 5120, eight);
                projections(b, m, 5120, 768, eight);
            }
            cache(b, m);
            mixing(b, m, 5120);
            routing(b, m, 384);
        }
        for (bool eight : {false, true}) {
            projections(b, 1, 35, 96, eight);
            projections(b, 17, 35, 96, eight);
        }
        mixing(b, 3, 519);
        routing(b, 3, 37);
        dispatch_edges(b);
        for (int m : {1, 2, 3, 4, 5, 6}) rows_bench(b, m);
        for (int m : {16, 32}) projections(b, m, 768, 5120, false);
        dense_bench(b);
        index_bench(b);
        page_check(b);
        selection_check(b);
        long_index_bench(b);
        for (unsigned m : {1, 6, 16, 32}) attention_bench(b, m);
        compressor_bench(b);
        moe_bench(b);
        peak_bench(b);
        graph_check();
        direct_bf16(b, 1, 1024, 5120);
        direct_bf16(b, 1, 35, 96, 1);
        direct_bf16(b, 64, 768, 5120);
        direct_bf16(b, 17, 35, 48);
        grouped_fp8(b, 2, 35, 96);
        grouped_fp8(b, 3, 1024, 4096);
        grouped_fp8(b, 2, 33, 5152);
        check_fp8_pairs<<<4, 256>>>(b.error.p);
        check(hipGetLastError());
        if (b.error.read()[0]) fail("packed FP8 decode or NaN flag mismatch");
        small_dense(b);
        for (unsigned m : {1, 6})
            for (unsigned h : {768, 64, 1280}) fast_moe_bench(b, m, h);
        fast_moe_bench(b, 16, 2272, 32);
        fast_moe_bench(b, 1, 32, 15456);
        for (unsigned m : {2, 8}) fast_moe_bench(b, m, 768);
        for (unsigned n : {384, 512, 1280, 5120})
            for (unsigned k : {256, 1280, 5120}) dense_rows_bench(b, n, k);
        for (unsigned m : {3, 4, 5, 7}) fast_moe_bench(b, m, 1056, 96);
        dense_rows_bench(b, 35, 96);
        direct_bf16(b, 2, 35, 48);
        direct_bf16(b, 9, 35, 96);
        cached_dense(b);
        prefill_bench(b, 129, 131, 80);
        bench_v10(b);
        tiled_index_bench(b, 16, 65536);
        tiled_index_bench(b, 64, 65536);
        tiled_index_bench(b, 16, 262144);
        tiled_index_bench(b, 19, 259, true);
        flat_index_check(b);
        prefill_bench(b, 129, 131, 2064);
        zip_bench(b, 65, 67, 2080);
        pair_bench(b);
        grouped_errors(b, 17);
        grouped_errors(b, 32);
        for (unsigned m : {1, 6, 16, 17, 64, 2048}) packed_fp8_bench(b, m, 3, 1024, 4096);
        packed_fp8_bench(b, 3, 2, 35, 512);
        packed_fp8_bench(b, 65, 2, 35, 1536);
        bench_v15(b);
    }
    if (!v15_only) {
        rng.seed(1151);
        Bench b(cold, gate ? &samples : nullptr);
        b.reverse = reverse;
        if (!u2_only) bench_v16(b, trace ? &*trace : nullptr);
        if (!trace) {
            rng.seed(1151);
            grouped_bench(b, {1, 6, 16, 64, 2048, 4096}, GroupBench::scales);
        }
    }
    if (gate)
        for (unsigned i = 0; i < 10; i++) {
            std::printf("{\"device\":\"%s\",\"backend\":\"hip-%s\",\"seed\":1151,", HM_TARGET_ARCH,
                        cold ? "cold" : "warm");
            for (const auto &sample : samples)
                std::printf("\"%s_%d_%d_%d_ms\":%.9g,", sample.name, sample.m, sample.n, sample.k,
                            sample.times[i]);
            std::puts("\"correct\":true}");
        }
    else
        std::puts("{\"correct\": true}");
}
