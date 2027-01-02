// Review-only gfx1151 vision silicon gate.
// CPU-only by default; --run-gfx1151 is the explicit device opt-in.
// Reuses production vision_* / hm_* kernels unchanged via the pre17 archive.
#include <hip/hip_runtime.h>
#include "runtime_internal.hpp"
#include "vision_order.hpp"
#include "vision_v1b.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using hmrt::ops::VisionAttention;
constexpr size_t kJsonLimit = 16384;
constexpr size_t kDevLimit = 3ull << 30;
constexpr double kWallLimit = 900.0;
constexpr size_t kGuard = 32;
constexpr uint8_t kGuardByte = 0xA5;
constexpr unsigned kHeads = 16, kHeadDim = 64, kWidth = 1024, kStride = 3072;
constexpr unsigned kV1bInter = 2816;
constexpr unsigned kV1bWqkv = 3072;

auto g_start = std::chrono::steady_clock::now();

[[noreturn]] void die(const char *where) {
    std::fprintf(stderr, "vision_gate: %s\n", where);
    std::printf("{\"t\":\"end\",\"correct\":false,\"where\":\"%s\"}\n", where);
    std::fflush(stdout);
    std::exit(1);
}

void check_wall() {
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
    if (!std::isfinite(s) || s >= kWallLimit) die("wall_budget");
}

void require(bool ok, const char *where) {
    if (!ok) die(where);
}

inline uint16_t bf16(float f) {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float expand(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
inline bool finite_bf16(uint16_t b) { return (b & 0x7f80u) != 0x7f80u; }

bool exact_equal(const std::vector<uint16_t> &a, const std::vector<uint16_t> &b, size_t *bad = nullptr) {
    if (a.size() != b.size()) {
        if (bad) *bad = a.size();
        return false;
    }
    size_t m = 0;
    for (size_t i = 0; i < a.size(); ++i) m += a[i] != b[i];
    if (bad) *bad = m;
    return m == 0;
}

uint64_t hash_words(const std::vector<uint16_t> &v) {
    uint64_t h = 1469598103934665603ull;
    for (uint16_t x : v) {
        h ^= uint8_t(x & 255);
        h *= 1099511628211ull;
        h ^= uint8_t(x >> 8);
        h *= 1099511628211ull;
    }
    return h;
}

// Independent scalar strict-attention reference (test-only).
std::vector<uint16_t> ref_attention(const std::vector<uint16_t> &qkv, unsigned n) {
    require(qkv.size() == size_t(n) * kStride, "ref_qkv_size");
    std::vector<uint16_t> out(size_t(n) * kWidth);
    for (unsigned h = 0; h < kHeads; ++h) {
        for (unsigned q = 0; q < n; ++q) {
            float peak = -INFINITY, sum = 0.f, acc[64]{};
            for (unsigned k = 0; k < n; ++k) {
                const uint16_t *qp = &qkv[size_t(q) * kStride + h * kHeadDim];
                const uint16_t *kp = &qkv[size_t(k) * kStride + kWidth + h * kHeadDim];
                const uint16_t *vp = &qkv[size_t(k) * kStride + 2 * kWidth + h * kHeadDim];
                float part[16], next[16];
                for (unsigned lane = 0; lane < 16; ++lane) {
                    float d = 0.f;
                    for (unsigned j = 0; j < 4; ++j)
                        d += expand(qp[lane * 4 + j]) * expand(kp[lane * 4 + j]);
                    part[lane] = d;
                }
                for (unsigned off : {8u, 4u, 2u, 1u}) {
                    for (unsigned i = 0; i < 16; ++i) next[i] = part[i] + part[i ^ off];
                    std::memcpy(part, next, sizeof(part));
                }
                const float sc = part[0] * 0.125f;
                const float nm = std::fmax(peak, sc);
                const float alpha = std::exp(peak - nm);
                const float p = std::exp(sc - nm);
                peak = nm;
                sum = sum * alpha + p;
                for (unsigned d = 0; d < 64; ++d)
                    acc[d] = acc[d] * alpha + p * expand(vp[d]);
            }
            const float inv = sum > 0.f ? 1.f / sum : 0.f;
            for (unsigned d = 0; d < 64; ++d)
                out[size_t(q) * kWidth + h * kHeadDim + d] = bf16(acc[d] * inv);
        }
    }
    return out;
}

std::vector<uint16_t> cancellation_qkv(unsigned n, unsigned row) {
    std::vector<uint16_t> x(size_t(n) * kStride, 0);
    x[0] = bf16(1.f);
    x[kWidth + size_t(row) * kStride] = bf16(-1.f);
    if (n == 4) {
        x[2 * kWidth] = bf16(1048576.f);
        x[2 * kWidth + size_t(3 - row) * kStride] = bf16(-1048576.f);
    }
    x[2 * kWidth + size_t(row) * kStride] = bf16(1.f);
    x[2 * kWidth + size_t(n == 4 ? 3 : 1) * kStride] = bf16(-113.f / 128.f);
    return x;
}

std::vector<uint16_t> make_qkv(unsigned n, uint64_t seed) {
    std::vector<uint16_t> x(size_t(n) * kStride);
    uint64_t s = seed;
    for (auto &w : x) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        const int v = int((s >> 33) % 201u) - 100;
        w = bf16(float(v) * 0.03125f);
    }
    x[size_t(n - 1) * kStride + 2 * kWidth] = bf16(1.f);
    return x;
}

struct Device {
    size_t live = 0, peak = 0, canary_checks = 0;
    hipStream_t stream = nullptr;
    std::unique_ptr<struct DeviceErr> err;
    hm_context ctx{};
    explicit Device();
    ~Device();
    void close();
    void add(size_t b) {
        require(b <= kDevLimit - live, "dev_budget");
        live += b;
        peak = std::max(peak, live);
    }
    void sub(size_t b) { require(b <= live, "dev_underflow"); live -= b; }
    void clear_err();
    void sync_ok(const char *where);
    void check_budget(const char *where) { check_wall(); (void)where; }
};

template <class T> struct Buf {
    Device &d;
    T *p = nullptr;
    size_t n = 0;
    Buf(Device &dev, size_t count) : d(dev), n(count) {
        require(count > 0 && count <= SIZE_MAX / sizeof(T) - 2 * kGuard, "buf_size");
        const size_t bytes = (count + 2 * kGuard) * sizeof(T);
        d.add(bytes);
        const hipError_t st = hipMalloc(&p, bytes);
        if (st != hipSuccess) {
            d.sub(bytes);
            die("hipMalloc");
        }
        if (hipMemsetAsync(p, kGuardByte, bytes, d.stream) != hipSuccess) die("hipMemsetAsync");
    }
    Buf(const Buf &) = delete;
    Buf &operator=(const Buf &) = delete;
    ~Buf() {
        if (!p) return;
        if (hipStreamSynchronize(d.stream) != hipSuccess) std::fprintf(stderr, "vision_gate: sync in ~Buf\n");
        if (hipFree(p) != hipSuccess) std::fprintf(stderr, "vision_gate: hipFree failed\n");
        d.sub((n + 2 * kGuard) * sizeof(T));
        p = nullptr;
    }
    T *data() { return p + kGuard; }
    const T *data() const { return p + kGuard; }
    void fill(uint8_t byte) {
        if (hipMemsetAsync(data(), byte, n * sizeof(T), d.stream) != hipSuccess) die("fill");
    }
    void upload(const std::vector<T> &v, size_t off = 0) {
        require(off <= n && v.size() <= n - off, "upload_bounds");
        if (v.empty()) return;
        if (hipMemcpyAsync(data() + off, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice,
                           d.stream) != hipSuccess)
            die("upload");
        if (hipStreamSynchronize(d.stream) != hipSuccess) die("upload_sync");
    }
    std::vector<T> read(size_t count = SIZE_MAX) const {
        count = std::min(count, n);
        std::vector<T> out(count);
        if (count && hipMemcpy(out.data(), data(), count * sizeof(T), hipMemcpyDeviceToHost) != hipSuccess)
            die("read");
        return out;
    }
    void check_guard() const {
        std::vector<uint8_t> g(kGuard * sizeof(T));
        for (int side = 0; side < 2; ++side) {
            const void *src = side ? static_cast<const void *>(p + kGuard + n)
                                   : static_cast<const void *>(p);
            if (hipMemcpy(g.data(), src, g.size(), hipMemcpyDeviceToHost) != hipSuccess)
                die("guard_copy");
            for (uint8_t v : g) require(v == kGuardByte, "canary_corrupt");
            ++d.canary_checks;
        }
    }
};

struct DeviceErr {
    Buf<uint32_t> b;
    explicit DeviceErr(Device &d) : b(d, 1) {}
};

Device::Device() {
    require(std::getenv("HSA_OVERRIDE_GFX_VERSION") == nullptr, "hsa_override");
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count != 1) die("device_count");
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) die("device_props");
    const std::string arch(prop.gcnArchName);
    require(arch.rfind("gfx1151", 0) == 0 && prop.warpSize == 32, "arch_gfx1151");
    if (hipSetDevice(0) != hipSuccess) die("hipSetDevice");
    if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) die("stream");
    err = std::make_unique<DeviceErr>(*this);
    clear_err();
    if (hipStreamSynchronize(stream) != hipSuccess) die("init_sync");
    ctx = hm_context{stream, err->b.data()};
    hmrt::ops::set_ctx(stream, err->b.data());
}
void Device::close() {
    err.reset();
    require(live == 0, "device_leak");
    if (stream) (void)hipStreamDestroy(stream);
    stream = nullptr;
}
Device::~Device() {
    if (stream) (void)hipStreamSynchronize(stream);
    err.reset();
    if (stream) (void)hipStreamDestroy(stream);
    stream = nullptr;
    if (live != 0) std::fprintf(stderr, "vision_gate: device leak %zu\n", live);
}
void Device::clear_err() {
    if (hipMemsetAsync(err->b.data(), 0, sizeof(uint32_t), stream) != hipSuccess) die("clear_err");
}
void Device::sync_ok(const char *where) {
    check_budget(where);
    if (hipStreamSynchronize(stream) != hipSuccess) die("stream_sync");
    if (hipGetLastError() != hipSuccess) die("hip_last_error");
    uint32_t e = 1;
    if (hipMemcpy(&e, err->b.data(), sizeof(e), hipMemcpyDeviceToHost) != hipSuccess) die("err_read");
    require(e == 0, "device_error_bits");
}

template <class... Bs> void guards(Device &d, Bs &...bs) {
    (bs.check_guard(), ...);
    d.check_budget("guards");
}

void attention_parity(Device &g, unsigned n, const std::vector<uint16_t> &qkv_host,
                      uint64_t &out_hash, unsigned &checks) {
    Buf<uint16_t> qkv(g, size_t(n) * kStride), ref(g, size_t(n) * kWidth), got(g, size_t(n) * kWidth);
    qkv.upload(qkv_host);
    ref.fill(0xffu);
    got.fill(0xffu);
    g.clear_err();
    hmrt::ops::vision_attention(qkv.data(), ref.data(), n, VisionAttention::Strict);
    g.sync_ok("strict_attn");
    guards(g, qkv, ref, got);
    auto ref_host = ref.read();
    for (uint16_t v : ref_host) require(finite_bf16(v), "strict_nonfinite");
    got.fill(0xffu);
    g.clear_err();
    hmrt::ops::vision_attention_dpp_v2(qkv.data(), got.data(), n);
    g.sync_ok("dpp_attn");
    guards(g, qkv, ref, got);
    auto got_host = got.read();
    size_t bad = 0;
    require(exact_equal(ref_host, got_host, &bad), "dpp_strict_mismatch");
    require(hash_words(ref_host) == hash_words(got_host), "hash_mismatch");
    out_hash ^= hash_words(ref_host) + (uint64_t(n) << 32);
    checks += 1;
}

struct LayerWeightsHost {
    std::vector<uint16_t> norm1, norm2, wqkv_b, wo_b, wqkv_w, wo_w, mlp_w1, mlp_w2;
};
struct LayerWeightsDev {
    Buf<uint16_t> norm1, norm2, wqkv_b, wo_b, wqkv_w, wo_w, mlp_w1, mlp_w2;
    explicit LayerWeightsDev(Device &d, const LayerWeightsHost &h)
        : norm1(d, h.norm1.size()), norm2(d, h.norm2.size()), wqkv_b(d, h.wqkv_b.size()),
          wo_b(d, h.wo_b.size()), wqkv_w(d, h.wqkv_w.size()), wo_w(d, h.wo_w.size()),
          mlp_w1(d, h.mlp_w1.size()), mlp_w2(d, h.mlp_w2.size()) {
        norm1.upload(h.norm1);
        norm2.upload(h.norm2);
        wqkv_b.upload(h.wqkv_b);
        wo_b.upload(h.wo_b);
        wqkv_w.upload(h.wqkv_w);
        wo_w.upload(h.wo_w);
        mlp_w1.upload(h.mlp_w1);
        mlp_w2.upload(h.mlp_w2);
    }
};

uint16_t rand_bf(uint64_t &s, float scale) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    const int v = int((s >> 32) % 2001u) - 1000;
    return bf16(float(v) * 0.001f * scale);
}
LayerWeightsHost make_weights() {
    LayerWeightsHost h;
    uint64_t s = 0x9e3779b97f4a7c15ull;
    auto fill = [&](std::vector<uint16_t> &v, size_t n, float scale) {
        v.resize(n);
        for (auto &x : v) x = rand_bf(s, scale);
    };
    fill(h.norm1, kWidth, 0.02f);
    fill(h.norm2, kWidth, 0.02f);
    for (auto &x : h.norm1) x = bf16(1.f + expand(x));
    for (auto &x : h.norm2) x = bf16(1.f + expand(x));
    fill(h.wqkv_b, kV1bWqkv, 0.01f);
    fill(h.wo_b, kWidth, 0.01f);
    fill(h.wqkv_w, size_t(kV1bWqkv) * kWidth, 0.02f);
    fill(h.wo_w, size_t(kWidth) * kWidth, 0.02f);
    fill(h.mlp_w1, size_t(2 * kV1bInter) * kWidth, 0.02f);
    fill(h.mlp_w2, size_t(kWidth) * kV1bInter, 0.02f);
    return h;
}

std::vector<uint16_t> make_activation(unsigned rows) {
    uint64_t s = 0x123456789abcdef0ull;
    std::vector<uint16_t> x(size_t(rows) * kWidth);
    for (auto &v : x) v = rand_bf(s, 0.75f);
    return x;
}

void v1b_parity(Device &g, unsigned rows, const LayerWeightsDev &W, unsigned &checks) {
    Buf<uint16_t> xr(g, size_t(rows) * kWidth), xf(g, size_t(rows) * kWidth);
    Buf<uint16_t> yr(g, size_t(rows) * kWidth), yf(g, size_t(rows) * kWidth);
    Buf<uint16_t> qr(g, size_t(rows) * kV1bWqkv), qf(g, size_t(rows) * kV1bWqkv);
    Buf<uint16_t> ar(g, size_t(rows) * kWidth), af(g, size_t(rows) * kWidth);
    Buf<uint16_t> mr(g, size_t(rows) * kV1bInter), mf(g, size_t(rows) * kV1bInter);
    Buf<float> f32(g, size_t(rows) * 2 * kV1bInter);
    Buf<uint16_t> b16(g, size_t(rows) * 2 * kV1bInter);
    const auto xhost = make_activation(rows);
    xr.upload(xhost);
    xf.upload(xhost);
    // Baseline sequence: the existing kernels are the live numerical reference.
    hm_status_t st = hm_rmsnorm_bf16(g.ctx, xr.data(), W.norm1.data(), yr.data(), rows, kWidth, 1e-6f);
    require(st == HM_OK, "base_rms1_status");
    g.sync_ok("base_rms1");
    st = hm_bf16_gemm(g.ctx, yr.data(), W.wqkv_w.data(), f32.data(), rows, kV1bWqkv, kWidth);
    require(st == HM_OK, "base_wqkv_status");
    g.sync_ok("base_wqkv");
    hmrt::ops::bias_cast_bf16(f32.data(), W.wqkv_b.data(), qr.data(), rows, kV1bWqkv);
    g.sync_ok("base_bias1");
    hmrt::ops::vision_rope(qr.data(), 1u, rows, kHeads, kHeadDim);
    g.sync_ok("base_rope");
    hmrt::ops::vision_attention(qr.data(), ar.data(), rows, VisionAttention::Strict);
    g.sync_ok("base_attn");
    st = hm_bf16_gemm(g.ctx, ar.data(), W.wo_w.data(), f32.data(), rows, kWidth, kWidth);
    require(st == HM_OK, "base_wo_status");
    g.sync_ok("base_wo");
    hmrt::ops::bias_cast_bf16(f32.data(), W.wo_b.data(), yr.data(), rows, kWidth);
    g.sync_ok("base_bias2");
    hmrt::ops::add_bf16(xr.data(), yr.data(), xr.data(), size_t(rows) * kWidth);
    g.sync_ok("base_add1");
    st = hm_rmsnorm_bf16(g.ctx, xr.data(), W.norm2.data(), yr.data(), rows, kWidth, 1e-6f);
    require(st == HM_OK, "base_rms2_status");
    g.sync_ok("base_rms2");
    st = hm_bf16_gemm(g.ctx, yr.data(), W.mlp_w1.data(), f32.data(), rows, 2 * kV1bInter, kWidth);
    require(st == HM_OK, "base_w1_status");
    g.sync_ok("base_w1");
    hmrt::ops::cast_f32_bf16(f32.data(), b16.data(), size_t(rows) * 2 * kV1bInter);
    g.sync_ok("base_cast1");
    hmrt::ops::vision_silu_mul(b16.data(), mr.data(), rows, kV1bInter);
    g.sync_ok("base_silu");
    st = hm_bf16_gemm(g.ctx, mr.data(), W.mlp_w2.data(), f32.data(), rows, kWidth, kV1bInter);
    require(st == HM_OK, "base_w2_status");
    g.sync_ok("base_w2");
    hmrt::ops::cast_f32_bf16(f32.data(), b16.data(), size_t(rows) * kWidth);
    g.sync_ok("base_cast2");
    hmrt::ops::add_bf16(xr.data(), b16.data(), xr.data(), size_t(rows) * kWidth);
    g.sync_ok("base_add2");

    // V1b fused path on the same live weights and input.
    hmrt::ops::vision_v1b_norm_wqkv_rope(xf.data(), W.norm1.data(), yf.data(), W.wqkv_w.data(),
                                         W.wqkv_b.data(), qf.data(), rows, rows);
    g.sync_ok("v1b_norm_wqkv");
    hmrt::ops::vision_attention(qf.data(), af.data(), rows, VisionAttention::Strict);
    g.sync_ok("v1b_attn");
    hmrt::ops::vision_v1b_wo_res_norm(af.data(), W.wo_w.data(), W.wo_b.data(), xf.data(),
                                      W.norm2.data(), yf.data(), rows);
    g.sync_ok("v1b_wo_norm");
    hmrt::ops::vision_v1b_mlp_w1_silu(yf.data(), W.mlp_w1.data(), mf.data(), rows);
    g.sync_ok("v1b_w1_silu");
    hmrt::ops::vision_v1b_mlp_w2_res(mf.data(), W.mlp_w2.data(), xf.data(), rows);
    g.sync_ok("v1b_w2_res");
    guards(g, xr, xf, yr, yf, qr, qf, ar, af, mr, mf, f32, b16);

    auto eq = [&](const Buf<uint16_t> &a, const Buf<uint16_t> &b, const char *what) {
        size_t bad = 0;
        require(exact_equal(a.read(), b.read(), &bad), what);
        ++checks;
    };
    eq(qr, qf, "v1b_qkv_mismatch");
    eq(ar, af, "v1b_attn_mismatch");
    eq(yr, yf, "v1b_norm2_mismatch");
    eq(mr, mf, "v1b_mid_mismatch");
    eq(xr, xf, "v1b_final_mismatch");
}

struct GpuResult {
    uint64_t parity_hash = 0;
    unsigned checks = 0, attention_cases = 0, v1b_rows = 0;
    unsigned negative = 0, canary_checks = 0;
    size_t peak_dev_b = 0;
    double abba_strict_ms = 0, abba_dpp_ms = 0;
};

GpuResult run_gfx1151(bool abba) {
    Device g;
    GpuResult r;
    // Deterministic attention boundaries below and above paired large-tile threshold.
    for (unsigned n : {1u, 17u, 32u, 33u, 257u, 8418u}) {
        g.check_budget("attention");
        auto qkv = make_qkv(n, 0x51u + n);
        attention_parity(g, n, qkv, r.parity_hash, r.checks);
        r.attention_cases++;
    }
    // Cancellation cases (nonzero expected output is checked in CPU default; here
    // all live arms must agree bit-for-bit on the same fixture).
    for (auto [n, row] : {std::pair{2u, 0u}, std::pair{32u, 0u}, std::pair{33u, 0u},
                          std::pair{4u, 2u}, std::pair{4u, 1u}}) {
        auto qkv = cancellation_qkv(n, row);
        attention_parity(g, n, qkv, r.parity_hash, r.checks);
        r.attention_cases++;
    }
    // One-layer V1b fusion against the actual baseline kernel sequence.
    {
        const LayerWeightsHost wh = make_weights();
        const LayerWeightsDev W(g, wh);
        for (unsigned rows : {17u, 32u, 33u, 64u, 2048u}) {
            g.check_budget("v1b");
            v1b_parity(g, rows, W, r.checks);
            r.v1b_rows++;
        }
        guards(g, W.norm1, W.norm2, W.wqkv_b, W.wo_b, W.wqkv_w, W.wo_w, W.mlp_w1, W.mlp_w2);
    }

    // Host-side numerical negative control: one BF16 ULP must be rejected.
    auto ref_sample = make_qkv(2, 7u);
    auto ref_out = ref_attention(ref_sample, 2);
    auto mutated = ref_out;
    mutated[0] ^= 1u;
    require(!exact_equal(ref_out, mutated), "negative_control_failed");
    r.negative++;

    if (abba) {
        constexpr unsigned kAbN = 257, kCycles = 4, kWarm = 2;
        auto qkv_host = make_qkv(kAbN, 0x77u);
        Buf<uint16_t> qkv(g, size_t(kAbN) * kStride);
        Buf<uint16_t> out_a(g, size_t(kAbN) * kWidth), out_b(g, size_t(kAbN) * kWidth);
        qkv.upload(qkv_host);
        hipEvent_t e0 = nullptr, e1 = nullptr;
        require(hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess, "abba_event");
        auto measure = [&](bool use_dpp) {
            g.clear_err();
            require(hipEventRecord(e0, g.stream) == hipSuccess, "abba_rec0");
            if (use_dpp) hmrt::ops::vision_attention_dpp_v2(qkv.data(), out_b.data(), kAbN);
            else hmrt::ops::vision_attention(qkv.data(), out_a.data(), kAbN, VisionAttention::Strict);
            require(hipEventRecord(e1, g.stream) == hipSuccess, "abba_rec1");
            require(hipEventSynchronize(e1) == hipSuccess, "abba_sync");
            g.check_budget("abba");
            float ms = 0.f;
            require(hipEventElapsedTime(&ms, e0, e1) == hipSuccess, "abba_time");
            uint32_t err = 1;
            require(hipMemcpy(&err, g.err->b.data(), sizeof(err), hipMemcpyDeviceToHost) == hipSuccess &&
                        err == 0, "abba_err");
            require(std::isfinite(ms) && ms > 0.f, "abba_nonpositive");
            return double(ms);
        };
        for (unsigned i = 0; i < kWarm; ++i) {
            (void)measure(false);
            (void)measure(true);
        }
        std::array<double, 2 * kCycles> a_ms{}, b_ms{};
        for (unsigned c = 0; c < kCycles; ++c) {
            a_ms[2 * c] = measure(false);
            b_ms[2 * c] = measure(true);
            b_ms[2 * c + 1] = measure(true);
            a_ms[2 * c + 1] = measure(false);
        }
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
        auto median = [](std::array<double, 2 * kCycles> v) {
            std::sort(v.begin(), v.end());
            return 0.5 * (v[kCycles - 1] + v[kCycles]);
        };
        const double a = median(a_ms), b = median(b_ms);
        require(std::isfinite(a) && std::isfinite(b) && a > 0 && b > 0, "abba_stats");
        guards(g, qkv, out_a, out_b);
        require(exact_equal(out_a.read(), out_b.read()), "abba_output_mismatch");
        ++r.checks;
        r.abba_strict_ms = a;
        r.abba_dpp_ms = b;
    }
    r.canary_checks = unsigned(g.canary_checks);
    r.peak_dev_b = g.peak;
    g.close();
    return r;
}

int run_cpu() {
    unsigned checks = 0, negative = 0;
    // Exact scalar attention cancellation controls.
    struct C { unsigned n, row; uint16_t expected; };
    for (C c : {C{2, 0, 0xb930}, C{32, 0, 0xb726}, C{33, 0, 0xb721},
                C{4, 2, 0xb8aa}, C{4, 1, 0xbb04}}) {
        auto qkv = cancellation_qkv(c.n, c.row);
        auto out = ref_attention(qkv, c.n);
        require(out[0] == c.expected, "cpu_cancellation");
        ++checks;
    }
    auto qkv = make_qkv(8, 0x123u);
    auto ref = ref_attention(qkv, 8);
    require(ref.size() == 8 * kWidth, "cpu_ref_size");
    for (uint16_t v : ref) require(finite_bf16(v), "cpu_ref_nonfinite");
    ++checks;
    // Negative control: one-bit flip must fail exact comparison.
    auto bad = ref;
    bad[0] ^= 1u;
    size_t mismatch = 0;
    require(!exact_equal(ref, bad, &mismatch) && mismatch == 1, "cpu_negative_control");
    ++negative;
    // V1b / DPP dispatch classification boundaries.
    using namespace hmrt::vision_v1b;
    require(split_vision_rows(16).wmma_rows == 0 && split_vision_rows(16).tail_rows == 16,
            "v1b_tail16");
    require(split_vision_rows(17).wmma_rows == 17 && split_vision_rows(17).tail_rows == 0,
            "v1b_head17");
    require(split_vision_rows(2050).wmma_rows == 2048 && split_vision_rows(2050).tail_rows == 2,
            "v1b_tail2050");
    require(!aligner_uses_wmma(16) && aligner_uses_wmma(17), "v1b_aligner_boundary");
    require(v1b_dispatches(10240, 1024) == 164, "v1b_dispatches");
    require(!hmrt::vision_order::use_large_tile(256) && hmrt::vision_order::use_large_tile(257),
            "dpp_tile_boundary");
    for (unsigned lane = 0; lane < 16; ++lane)
        require(hmrt::vision_order::inv_group(hmrt::vision_order::group(lane)) == lane,
                "dpp_gray_bijection");
    require(plan_scratch(10240, 1024).total_bytes <=
                size_t(13504ull * 10240ull + 18432ull * 1024ull + 39424ull * 2048ull + 4096ull),
            "v1b_scratch_budget");
    checks += 5;
    check_wall();
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
    char out[1024];
    int n = std::snprintf(out, sizeof(out),
                          "{\"t\":\"end\",\"v\":1,\"mode\":\"cpu\",\"correct\":true,"
                          "\"checks\":%u,\"negative_controls\":%u,\"cancellations\":5,"
                          "\"peak_dev_b\":0,\"wall_s\":%.6f}\n",
                          checks, negative, wall);
    require(n > 0 && size_t(n) < sizeof(out) && size_t(n) < kJsonLimit, "json_limit");
    require(std::fwrite(out, 1, size_t(n), stdout) == size_t(n) && std::fflush(stdout) == 0,
            "json_write");
    return 0;
}

int run_gpu(bool abba) {
    GpuResult r = run_gfx1151(abba);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_start).count();
    char out[1024];
    const int n = std::snprintf(
        out, sizeof(out),
        "{\"t\":\"end\",\"v\":1,\"mode\":\"%s\",\"variant\":\"%s\",\"correct\":true,"
        "\"attention_cases\":%u,\"v1b_rows\":%u,\"checks\":%u,\"negative_controls\":%u,"
        "\"canary_checks\":%u,\"peak_dev_b\":%zu,\"wall_s\":%.6f,"
        "\"abba_strict_ms\":%.3f,\"abba_dpp_ms\":%.3f,\"parity_hash\":\"%016llx\"}\n",
        abba ? "gfx1151-abba" : "gfx1151",
#if defined(HM_VISION_DPP_PAIRED) && HM_VISION_DPP_PAIRED
        "paired",
#else
        "plain",
#endif
        r.attention_cases, r.v1b_rows, r.checks, r.negative, r.canary_checks, r.peak_dev_b,
        wall, r.abba_strict_ms, r.abba_dpp_ms, (unsigned long long)r.parity_hash);
    require(n > 0 && size_t(n) < sizeof(out) && size_t(n) < kJsonLimit, "json_limit");
    require(std::fwrite(out, 1, size_t(n), stdout) == size_t(n) && std::fflush(stdout) == 0,
            "json_write");
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    g_start = std::chrono::steady_clock::now();
    bool run = false, abba = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--run-gfx1151")) run = true;
        else if (!std::strcmp(argv[i], "--abba")) abba = true;
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::fprintf(stderr, "usage: %s [--run-gfx1151 [--abba]]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "vision_gate: unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (abba && !run) {
        std::fprintf(stderr, "vision_gate: --abba requires --run-gfx1151\n");
        return 2;
    }
    try {
        return run ? run_gpu(abba) : run_cpu();
    } catch (...) {
        die("exception");
    }
}
