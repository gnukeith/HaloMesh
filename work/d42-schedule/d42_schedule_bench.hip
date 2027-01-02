// Standalone future gfx1151 AB/BA kernel benchmark for widened dedup M=65..96.
// NOT built or launched in the dev-only containment run that produced this
// directory. Build on a dev machine (never on cluster compute nodes), against
// the patched kernels library, for example:
//   hipcc --offload-arch=gfx1151 -std=c++20 -O3 -I <patched>/kernels/include \
//         d42_schedule_bench.hip -o d42_schedule_bench -L <patched-build> -lhalomesh_kernels
//   ./d42_schedule_bench --reps 10 --warmup 2 --flush-mb 32
//
// Arm A: current grouped prefill dispatch at M=65..96 (BM16 routed/BM64 shared).
// Arm B: widened dedup decode dispatch (Size=96, Limit=96) at M=65..96.
// M=64 is the control row (stock dedup path in both arms' candidate library).
// Both arms are public API calls; there is no device-side self-timing.
// Cross-arm floating-point bit equality is NOT expected and is not claimed:
// grouped uses WMMA tiles while dedup uses dot2/group products. Correctness
// checks here are finite-output + same-arm repeat bit equality only.
// Strict host input checks and a <=240 MiB allocation plan precede all HIP
// allocations. Output is JSON lines; no file is written.

#include <hip/hip_runtime.h>
#include "halomesh_kernels.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr unsigned kK = 5120;
constexpr unsigned kH = 768;
constexpr unsigned kE = 384;
constexpr unsigned kTopK = 6;
constexpr unsigned kMaxM = 96;
constexpr unsigned kArenaExperts = 20;
constexpr size_t kMemLimit = size_t(240) << 20; // 240 MiB
constexpr uint32_t kLut = 0x7e7d7c7bu;          // four finite UE8M0 scales

constexpr size_t kMxData = size_t(kH) * kK / 2; // MXFP4 bytes per matrix
constexpr size_t kMxCode = (size_t(kH) * kK / 32 / 16) * sizeof(uint32_t);
static_assert(kMxData == 1966080 && kMxCode == 30720);
constexpr size_t kExpertStride = 3 * (kMxData + kMxCode);
static_assert(kExpertStride == 5990400 && kExpertStride % 256 == 0);
constexpr size_t kSharedData = size_t(kH) * kK; // FP8 bytes per shared matrix
constexpr size_t kSharedScale = size_t(kH / 32) * (kK / 32);
static_assert(kSharedData == 3932160 && kSharedScale == 3840);

struct Options {
    unsigned reps = 10;
    unsigned warmup = 2;
    unsigned flush_mb = 32;
};

void die(const char *msg) {
    std::fprintf(stderr, "d42_schedule_bench: %s\n", msg);
    std::exit(2);
}

unsigned parse_u32(const char *s, unsigned lo, unsigned hi, const char *name) {
    if (!s || !*s) die(name);
    char *end = nullptr;
    errno = 0;
    unsigned long v = std::strtoul(s, &end, 10);
    if (errno || !end || *end || v < lo || v > hi) die(name);
    return static_cast<unsigned>(v);
}

Options parse_args(int argc, char **argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc)
            o.reps = parse_u32(argv[++i], 1, 50, "invalid --reps (1..50)");
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc)
            o.warmup = parse_u32(argv[++i], 0, 20, "invalid --warmup (0..20)");
        else if (std::strcmp(argv[i], "--flush-mb") == 0 && i + 1 < argc)
            o.flush_mb = parse_u32(argv[++i], 1, 32, "invalid --flush-mb (1..32)");
        else
            die("usage: --reps N --warmup N --flush-mb N");
    }
    return o;
}

void check_hip(hipError_t e, const char *what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "d42_schedule_bench: %s: %s\n", what, hipGetErrorString(e));
        std::exit(3);
    }
}

__global__ void flush_kernel(uint4 *p, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) p[i] = make_uint4(uint32_t(i), uint32_t(i ^ 0x5a5a5a5au),
                                 uint32_t(i * 3u), uint32_t(i ^ 0xa5a5a5a5u));
}

struct Shape {
    unsigned m;
    std::vector<hm_bf16> x;
    std::vector<float> y;
    std::vector<unsigned> ids;
    std::vector<float> routes;
    std::vector<unsigned> offsets, jobs;
    std::vector<float> csr_routes;
};

Shape make_shape(unsigned m, bool skewed) {
    Shape s;
    s.m = m;
    s.x.resize(size_t(m) * kK);
    s.y.resize(size_t(m) * kK);
    s.ids.resize(size_t(m) * kTopK);
    s.routes.resize(size_t(m) * kTopK);
    for (size_t i = 0; i < s.x.size(); ++i)
        s.x[i] = static_cast<hm_bf16>(0x3c00u + (i * 13u) % 0x03ffu);
    for (unsigned r = 0; r < m; ++r) {
        for (unsigned k = 0; k < kTopK; ++k) {
            unsigned id = (r * 7u + k * 61u + 11u) % kE;
            if (skewed) id = k == 0 ? 0u : 1u + ((r * 7u + k * 61u + 11u) % (kE - 1u));
            s.ids[size_t(r) * kTopK + k] = id;
            s.routes[size_t(r) * kTopK + k] = 1.0f / float(kTopK);
        }
    }
    s.offsets.assign(kE + 1, 0);
    for (unsigned id : s.ids) ++s.offsets[id + 1];
    for (unsigned e = 0; e < kE; ++e) s.offsets[e + 1] += s.offsets[e];
    s.jobs.resize(size_t(m) * kTopK);
    s.csr_routes.resize(size_t(m) * kTopK);
    std::vector<unsigned> cursor = s.offsets;
    for (unsigned slot = 0; slot < m * kTopK; ++slot) {
        unsigned e = s.ids[slot];
        unsigned pos = cursor[e]++;
        s.jobs[pos] = slot;
        s.csr_routes[pos] = s.routes[slot];
    }
    return s;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void finite_check(const std::vector<float> &y, const char *arm, unsigned m) {
    for (float v : y) {
        if (!std::isfinite(v)) {
            std::fprintf(stderr, "nonfinite output arm=%s M=%u\n", arm, m);
            std::exit(4);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    const Options opt = parse_args(argc, argv);
    const size_t arena_bytes = size_t(kArenaExperts) * kExpertStride;
    const size_t shared_data_bytes = 3 * kSharedData;
    const size_t shared_scale_bytes = 3 * kSharedScale;
    const size_t table_bytes = (kE + 1) * sizeof(hm_expert) + kE * sizeof(hm_expert_u2);
    const size_t x_bytes = size_t(kMaxM) * kK * sizeof(hm_bf16);
    const size_t y_bytes = size_t(kMaxM) * kK * sizeof(float);
    const size_t route_bytes = size_t(kMaxM) * kTopK * sizeof(float);
    const size_t ids_bytes = size_t(kMaxM) * kTopK * sizeof(unsigned);
    const size_t offsets_bytes = (kE + 1) * sizeof(unsigned);
    const size_t flush_bytes = size_t(opt.flush_mb) << 20;
    if (sizeof(hm_bf16) != 2 || sizeof(hm_scales2) < 32)
        die("unexpected ABI layout");
    const size_t dedup_m64 = hm_moe_decode_dedup_scratch_bytes(64, kK, kH, kE, kTopK);
    const size_t dedup_m96 = hm_moe_decode_dedup_scratch_bytes(96, kK, kH, kE, kTopK);
    const size_t grouped_m64 = hm_moe_grouped_scratch_bytes(64, kK, kH, kE);
    const size_t grouped_m96 = hm_moe_grouped_scratch_bytes(96, kK, kH, kE);
    if (!dedup_m64 || !dedup_m96 || !grouped_m64 || !grouped_m96)
        die("scratch size query rejected benchmark shape");
    const size_t scratch_bytes = std::max(dedup_m96, grouped_m96);
    const size_t plan_bytes = arena_bytes + shared_data_bytes + shared_scale_bytes +
                              table_bytes + x_bytes + y_bytes + 2 * ids_bytes +
                              2 * route_bytes + offsets_bytes + scratch_bytes + flush_bytes +
                              4096;
    std::printf("{\"phase\":\"plan\",\"mem_limit_mib\":240,\"plan_bytes\":%zu,"
                "\"plan_mib\":%.3f,\"arena_bytes\":%zu,\"scratch_bytes\":%zu,"
                "\"dedup_m64\":%zu,\"dedup_m96\":%zu,\"grouped_m64\":%zu,"
                "\"grouped_m96\":%zu}\n",
                plan_bytes, double(plan_bytes) / (1024.0 * 1024.0), arena_bytes, scratch_bytes,
                dedup_m64, dedup_m96, grouped_m64, grouped_m96);
    if (plan_bytes > kMemLimit) die("allocation plan exceeds 240 MiB cap");

    int device = 0;
    check_hip(hipGetDevice(&device), "hipGetDevice");
    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, device), "hipGetDeviceProperties");
    std::printf("{\"phase\":\"device\",\"name\":\"%s\",\"reps\":%u,\"warmup\":%u,"
                "\"flush_mb\":%u,\"K\":%u,\"H\":%u,\"E\":%u,\"topk\":%u,\"arena_experts\":%u}\n",
                prop.name, opt.reps, opt.warmup, opt.flush_mb, kK, kH, kE, kTopK, kArenaExperts);

    hm_context ctx{};
    uint32_t *d_err = nullptr;
    unsigned char *d_arena = nullptr, *d_shared_data = nullptr, *d_shared_scale = nullptr;
    void *d_scratch = nullptr;
    hm_bf16 *d_x = nullptr;
    float *d_y = nullptr, *d_routes = nullptr, *d_csr_routes = nullptr;
    unsigned *d_ids = nullptr, *d_offsets = nullptr, *d_jobs = nullptr;
    hm_expert *d_raw = nullptr;
    hm_expert_u2 *d_u2 = nullptr;
    uint4 *d_flush = nullptr;
    size_t allocated = 0;
    auto alloc_one = [&](void **p, size_t n, const char *name) {
        if (n == 0 || n > kMemLimit - allocated) die("allocation would exceed 240 MiB cap");
        check_hip(hipMalloc(p, n), name);
        allocated += n;
        if ((reinterpret_cast<uintptr_t>(*p) & 15u) != 0) die("misaligned device allocation");
        check_hip(hipMemset(*p, 0, n), name);
    };
    alloc_one(reinterpret_cast<void **>(&d_err), sizeof(uint32_t), "d_err");
    alloc_one(reinterpret_cast<void **>(&d_arena), arena_bytes, "d_arena");
    alloc_one(reinterpret_cast<void **>(&d_shared_data), shared_data_bytes, "shared_data");
    alloc_one(reinterpret_cast<void **>(&d_shared_scale), shared_scale_bytes, "shared_scale");
    alloc_one(&d_scratch, scratch_bytes, "scratch");
    alloc_one(reinterpret_cast<void **>(&d_x), x_bytes, "x");
    alloc_one(reinterpret_cast<void **>(&d_y), y_bytes, "y");
    alloc_one(reinterpret_cast<void **>(&d_ids), ids_bytes, "ids");
    alloc_one(reinterpret_cast<void **>(&d_routes), route_bytes, "routes");
    alloc_one(reinterpret_cast<void **>(&d_csr_routes), route_bytes, "csr_routes");
    alloc_one(reinterpret_cast<void **>(&d_offsets), offsets_bytes, "offsets");
    alloc_one(reinterpret_cast<void **>(&d_jobs), ids_bytes, "jobs");
    alloc_one(reinterpret_cast<void **>(&d_raw), (kE + 1) * sizeof(hm_expert), "raw_table");
    alloc_one(reinterpret_cast<void **>(&d_u2), kE * sizeof(hm_expert_u2), "u2_table");
    alloc_one(reinterpret_cast<void **>(&d_flush), flush_bytes, "flush");
    if (allocated > kMemLimit) die("actual allocations exceed 240 MiB cap");

    // Deterministic host payloads transferred before any timed work.
    std::vector<unsigned char> host_arena(arena_bytes), host_shared_data(shared_data_bytes),
        host_shared_scale(shared_scale_bytes);
    for (size_t i = 0; i < host_arena.size(); ++i)
        host_arena[i] = static_cast<unsigned char>((i * 131u + 17u) ^ (i >> 7));
    for (size_t i = 0; i < host_shared_data.size(); ++i)
        host_shared_data[i] = static_cast<unsigned char>((i * 37u + 17u) & 0x7eu);
    for (size_t i = 0; i < host_shared_scale.size(); ++i)
        host_shared_scale[i] = static_cast<unsigned char>((i & 1u) ? 127u : 126u);
    check_hip(hipMemcpy(d_arena, host_arena.data(), arena_bytes, hipMemcpyHostToDevice), "copy arena");
    check_hip(hipMemcpy(d_shared_data, host_shared_data.data(), shared_data_bytes,
                        hipMemcpyHostToDevice), "copy shared data");
    check_hip(hipMemcpy(d_shared_scale, host_shared_scale.data(), shared_scale_bytes,
                        hipMemcpyHostToDevice), "copy shared scales");

    std::vector<hm_expert> raw_host(kE + 1);
    std::vector<hm_expert_u2> u2_host(kE);
    std::memset(raw_host.data(), 0, raw_host.size() * sizeof(hm_expert));
    const unsigned char *sd = d_shared_data;
    const unsigned char *ss = d_shared_scale;
    raw_host[kE].w1 = hm_weights{sd, ss};
    raw_host[kE].w3 = hm_weights{sd + kSharedData, ss + kSharedScale};
    raw_host[kE].w2 = hm_weights{sd + 2 * kSharedData, ss + 2 * kSharedScale};
    for (unsigned e = 0; e < kE; ++e) {
        unsigned char *base = d_arena + size_t(e % kArenaExperts) * kExpertStride;
        auto mk = [&](size_t matrix) {
            hm_weights_u2 w{};
            w.data = base + matrix * kMxData;
            w.scales.codes = reinterpret_cast<const uint32_t *>(base + 3 * kMxData +
                                                                matrix * kMxCode);
            w.scales.lut = kLut;
            w.scales.pages = nullptr;
            w.scales.exceptions = nullptr;
            w.scales.values = nullptr;
            return w;
        };
        u2_host[e].w1 = mk(0);
        u2_host[e].w3 = mk(1);
        u2_host[e].w2 = mk(2);
    }
    check_hip(hipMemcpy(d_raw, raw_host.data(), raw_host.size() * sizeof(hm_expert),
                        hipMemcpyHostToDevice), "copy raw table");
    check_hip(hipMemcpy(d_u2, u2_host.data(), u2_host.size() * sizeof(hm_expert_u2),
                        hipMemcpyHostToDevice), "copy u2 table");
    ctx.stream = nullptr;
    ctx.device_error = d_err;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    check_hip(hipEventCreate(&ev0), "event0");
    check_hip(hipEventCreate(&ev1), "event1");
    const size_t flush_vec = flush_bytes / sizeof(uint4);

    const unsigned shape_ms[] = {64, 65, 72, 96};
    for (int routing = 0; routing < 2; ++routing) {
        const bool skewed = routing == 1;
        const char *rname = skewed ? "skewed" : "balanced";
        for (unsigned m : shape_ms) {
            Shape h = make_shape(m, skewed);
            const size_t xb = size_t(m) * kK * sizeof(hm_bf16);
            const size_t rb = size_t(m) * kTopK * sizeof(float);
            const size_t ib = size_t(m) * kTopK * sizeof(unsigned);
            check_hip(hipMemcpy(d_x, h.x.data(), xb, hipMemcpyHostToDevice), "copy x");
            check_hip(hipMemcpy(d_ids, h.ids.data(), ib, hipMemcpyHostToDevice), "copy ids");
            check_hip(hipMemcpy(d_routes, h.routes.data(), rb, hipMemcpyHostToDevice), "copy routes");
            check_hip(hipMemcpy(d_offsets, h.offsets.data(), offsets_bytes,
                                hipMemcpyHostToDevice), "copy offsets");
            check_hip(hipMemcpy(d_jobs, h.jobs.data(), ib, hipMemcpyHostToDevice), "copy jobs");
            check_hip(hipMemcpy(d_csr_routes, h.csr_routes.data(), rb,
                                hipMemcpyHostToDevice), "copy csr routes");

            hm_moe_dedup db{};
            db.x = d_x;
            db.expert = d_raw;
            db.shared_w1_bf16 = db.shared_w3_bf16 = db.shared_w2_bf16 = nullptr;
            db.ids = d_ids;
            db.routes = d_routes;
            db.scratch = d_scratch;
            db.scratch_bytes = scratch_bytes;
            db.y = d_y;
            db.m = m;
            db.k = kK;
            db.hidden = kH;
            db.experts = kE;
            db.topk = kTopK;
            hm_moe_dedup_u2 du{db, d_u2};

            hm_moe_grouped gb{};
            gb.x = d_x;
            gb.expert = d_raw;
            gb.offsets = d_offsets;
            gb.jobs = d_jobs;
            gb.routes = d_csr_routes;
            gb.scratch = d_scratch;
            gb.scratch_bytes = scratch_bytes;
            gb.y = d_y;
            gb.m = m;
            gb.k = kK;
            gb.hidden = kH;
            gb.experts = kE;
            hm_moe_grouped_u2 gu{gb, d_u2};

            auto launch_a = [&]() { return hm_moe_grouped_prefill_u2(ctx, gu); };
            auto launch_b = [&]() { return hm_moe_decode_dedup_u2(ctx, du); };
            auto run_once = [&](auto launch, const char *arm, std::vector<float> &out) {
                check_hip(hipMemsetAsync(d_err, 0, sizeof(uint32_t), nullptr), "zero err");
                check_hip(hipMemsetAsync(d_y, 0xA5, size_t(m) * kK * sizeof(float), nullptr),
                          "poison y");
                if (launch() != HM_OK) die("API returned non-OK status");
                check_hip(hipDeviceSynchronize(), "sync");
                uint32_t err = 0;
                check_hip(hipMemcpy(&err, d_err, sizeof(err), hipMemcpyDeviceToHost), "read err");
                if (err != 0) {
                    std::fprintf(stderr, "arm=%s M=%u routing=%s device_error=%u\n", arm, m,
                                 rname, err);
                    std::exit(5);
                }
                out.resize(size_t(m) * kK);
                check_hip(hipMemcpy(out.data(), d_y, size_t(m) * kK * sizeof(float),
                                    hipMemcpyDeviceToHost), "read y");
                finite_check(out, arm, m);
            };
            std::vector<float> ya1, ya2, yb1, yb2;
            run_once(launch_a, "grouped", ya1);
            run_once(launch_a, "grouped", ya2);
            if (std::memcmp(ya1.data(), ya2.data(), ya1.size() * sizeof(float)) != 0)
                die("grouped output not repeat-deterministic");
            run_once(launch_b, "dedup96", yb1);
            run_once(launch_b, "dedup96", yb2);
            if (std::memcmp(yb1.data(), yb2.data(), yb1.size() * sizeof(float)) != 0)
                die("dedup96 output not repeat-deterministic");
            std::printf("{\"phase\":\"correctness\",\"routing\":\"%s\",\"M\":%u,"
                        "\"armA_repeat_bit_exact\":true,\"armB_repeat_bit_exact\":true,"
                        "\"armA_finite\":true,\"armB_finite\":true,"
                        "\"cross_arm_parity_claimed\":false}\n", rname, m);

            auto timed = [&](auto launch, bool poison_y) -> double {
                check_hip(hipMemsetAsync(d_err, 0, sizeof(uint32_t), nullptr), "zero err");
                if (poison_y)
                    check_hip(hipMemsetAsync(d_y, 0xA5, size_t(m) * kK * sizeof(float), nullptr),
                              "poison y");
                flush_kernel<<<unsigned((flush_vec + 255) / 256), 256, 0, nullptr>>>(
                    d_flush, flush_vec);
                check_hip(hipEventRecord(ev0, nullptr), "record begin");
                if (launch() != HM_OK) die("API returned non-OK status");
                check_hip(hipEventRecord(ev1, nullptr), "record end");
                check_hip(hipEventSynchronize(ev1), "event sync");
                float ms = 0.f;
                check_hip(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");
                if (!(ms > 0.f && std::isfinite(ms))) die("invalid event time");
                return double(ms);
            };
            std::vector<double> a_ms, b_ms;
            const unsigned total = opt.warmup + opt.reps;
            for (unsigned i = 0; i < total; ++i) {
                const bool timed_step = i >= opt.warmup;
                if (i % 2 == 0) { // ABBA interleave
                    double a = timed(launch_a, timed_step);
                    double b = timed(launch_b, timed_step);
                    if (timed_step) { a_ms.push_back(a); b_ms.push_back(b); }
                } else {
                    double b = timed(launch_b, timed_step);
                    double a = timed(launch_a, timed_step);
                    if (timed_step) { b_ms.push_back(b); a_ms.push_back(a); }
                }
            }
            uint32_t err = 0;
            check_hip(hipMemcpy(&err, d_err, sizeof(err), hipMemcpyDeviceToHost), "final err");
            if (err != 0) die("device error after timing");
            auto emit = [&](const char *arm, const std::vector<double> &v) {
                double lo = *std::min_element(v.begin(), v.end());
                double hi = *std::max_element(v.begin(), v.end());
                std::printf("{\"phase\":\"timing\",\"routing\":\"%s\",\"M\":%u,"
                            "\"arm\":\"%s\",\"median_ms\":%.7g,\"min_ms\":%.7g,"
                            "\"max_ms\":%.7g,\"reps\":%u}\n",
                            rname, m, arm, median(v), lo, hi, opt.reps);
            };
            emit("grouped", a_ms);
            emit("dedup96", b_ms);
        }
    }
    std::printf("{\"phase\":\"memory\",\"allocated_bytes\":%zu,\"allocated_mib\":%.3f,"
                "\"limit_mib\":240,\"host_plan_mib\":%.3f}\n",
                allocated, double(allocated) / (1024.0 * 1024.0),
                double(plan_bytes) / (1024.0 * 1024.0));
    check_hip(hipEventDestroy(ev0), "destroy event0");
    check_hip(hipEventDestroy(ev1), "destroy event1");
    hipFree(d_flush);
    hipFree(d_u2);
    hipFree(d_raw);
    hipFree(d_jobs);
    hipFree(d_offsets);
    hipFree(d_csr_routes);
    hipFree(d_routes);
    hipFree(d_ids);
    hipFree(d_y);
    hipFree(d_x);
    hipFree(d_scratch);
    hipFree(d_shared_scale);
    hipFree(d_shared_data);
    hipFree(d_arena);
    hipFree(d_err);
    return 0;
}
