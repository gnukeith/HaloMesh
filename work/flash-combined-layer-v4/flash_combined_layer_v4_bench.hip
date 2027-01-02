// LD-DEC14 v4: Combined Mistral 5 Flash full-layer cold-MALL benchmark and
// bit-exact parity gate on gfx1151 (RDNA 3.5, wave32).
//
// Layer Type 1 (12/40): DSA attention + MoE FFN
//   A: raw BF16 Q/O GEMV -> legacy M4/M1 DSA (U=2048/8192; M=1 U=2048) ->
//      unfused W1 v1 -> dense MXFP4 W2 -> dense shared BF16 W2 -> residual add
//   B: BF12+CSR Q/O GEMV -> 40-CU Split-K DSA (M=4 and M=1; M=1 uses the
//      same deterministic split_bounds weighting and left-fold merge tree) ->
//      w1_relu2_fused_v2 W1 -> bridge kernel -> gated MXFP4 W2 -> gated
//      shared BF16 W2 (builder included) -> residual add
// Layer Type 2 (28/40): GDP + MoE FFN
//   A: raw BF16 projection -> M1x4 GDP recurrence -> unfused W1 v1 ->
//      dense MXFP4 W2 -> dense shared BF16 W2 -> residual add
//   B: BF12+CSR projection -> fused GDP M4 recurrence -> w1_relu2_fused_v2
//      W1 -> bridge -> gated MXFP4 W2 -> gated shared BF16 W2 -> residual add
//
// Peak explicit GPU + host is bounded by flash_combined_layer_v4_spec.hpp;
// static_asserts require < 240 MiB (and < 256 MiB).
//
// Cold timing: every timed layer launch is preceded by a 64 MiB MALL flush
// kernel and hipDeviceSynchronize(). The synthetic Q/O fixture is materialized
// into one shared GPU slot before the flush (raw BF16 for A, packed B12C for
// B), so only one Q/O weight representation is resident at a time.
//
// Cross-build on the dev build host (never on a compute node):
//   hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
//     -fno-fast-math -fno-gpu-flush-denormals-to-zero \
//     -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
//     -fhip-fp32-correctly-rounded-divide-sqrt \
//     --offload-arch=gfx1151 \
//     -I$STUDY_ROOT -I. \
//     -o flash_combined_layer_v4_bench flash_combined_layer_v4_bench.hip \
//     -lamdhip64

#include <hip/hip_runtime.h>

#include "flash_combined_layer_v4_gfx1151.hip"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace fc = flash_combined;
namespace gfx = flash_combined::gfx1151;

namespace {

inline constexpr uint32_t kDsaPast = uint32_t(dsa::M) * uint32_t(dsa::K);
inline constexpr uint32_t kDsaSplits = fc::kDsaSplits;
inline constexpr uint32_t kGdpHeads = fc::kGdpHeads;
inline constexpr uint32_t kFlashW2N = relu2w2::kFlashExpertLatent;
inline constexpr uint32_t kFlashW2K = relu2w2::kFlashRankNeurons[0];
inline constexpr uint32_t kFlashW1N = w1fused::kFlashW1Neurons;
inline constexpr uint32_t kFlashW1K = w1fused::kFlashW1Latent;
inline constexpr uint32_t kStageCount = 8u;

enum Arm : uint32_t { kBaseline = 0u, kCombined = 1u };
enum LayerType : uint32_t { kDsaLayer = 0u, kGdpLayer = 1u };
enum ErrWord : uint32_t {
    kErrProj = 0u,
    kErrDsa = 1u,
    kErrW1 = 2u,
    kErrW2 = 3u,
    kErrShared = 4u,
    kErrBridge = 5u,
    kErrGdp = 6u,
    kErrA32 = 7u
};
inline constexpr uint32_t kErrWordCount = 16u;

const char* layer_name(LayerType l) {
    return l == kDsaLayer ? "dsa" : "gdp";
}
const char* arm_name(Arm a) { return a == kBaseline ? "A" : "B"; }

void hip_ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "BENCH_HIP_ERROR %s: %s\n", what,
                     hipGetErrorString(e));
        std::exit(1);
    }
}
#define HIP(...) hip_ok((__VA_ARGS__), #__VA_ARGS__)

void bench_fail(const char* what) {
    std::fprintf(stderr, "BENCH_FAIL %s\n", what);
    std::exit(1);
}
void require(bool ok, const char* what) {
    if (!ok) bench_fail(what);
}

uint32_t ceil_div(uint32_t n, uint32_t d) {
    return d == 0u ? 0u : (n == 0u ? 0u : 1u + (n - 1u) / d);
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
}

struct Args {
    uint32_t reps = 10u;
    uint32_t warmup = 2u;
    uint32_t flush_mb = 64u;
};

void print_usage(const char* argv0) {
    std::printf(
        "usage: %s [--reps N] [--warmup N] [--flush-mb N] [--help]\n"
        "  --reps N      timed AB/BA repetitions per config (default 10, 1..1000)\n"
        "  --warmup N    flush+sync warmup launches per arm (default 2, 0..1000)\n"
        "  --flush-mb N  MALL/L2 flush buffer MiB (default 64, bounded 1..%u)\n",
        argv0, fc::kMaxFlushMb);
}

Args parse_args(int argc, char** argv) {
    Args a{};
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "BENCH_ARG_MISSING %s\n", arg);
            print_usage(argv[0]);
            std::exit(2);
        }
        const char* val = argv[++i];
        char* end = nullptr;
        const long v = std::strtol(val, &end, 10);
        if (end == nullptr || end == val || *end != '\0' || v < 0 ||
            v > 100000) {
            std::fprintf(stderr, "BENCH_ARG_BAD %s=%s\n", arg, val);
            std::exit(2);
        }
        if (std::strcmp(arg, "--reps") == 0) {
            if (v < 1 || v > 1000) {
                std::fprintf(stderr, "BENCH_ARG_BAD --reps=%s (1..1000)\n", val);
                std::exit(2);
            }
            a.reps = uint32_t(v);
        } else if (std::strcmp(arg, "--warmup") == 0) {
            if (v > 1000) {
                std::fprintf(stderr, "BENCH_ARG_BAD --warmup=%s (0..1000)\n", val);
                std::exit(2);
            }
            a.warmup = uint32_t(v);
        } else if (std::strcmp(arg, "--flush-mb") == 0) {
            if (v < 1 || v > long(fc::kMaxFlushMb)) {
                std::fprintf(stderr, "BENCH_ARG_BAD --flush-mb=%s (1..%u)\n", val,
                             fc::kMaxFlushMb);
                std::exit(2);
            }
            a.flush_mb = uint32_t(v);
        } else {
            std::fprintf(stderr, "BENCH_ARG_UNKNOWN %s\n", arg);
            std::exit(2);
        }
    }
    return a;
}

__global__ void flush_mall_kernel(uint32_t* __restrict__ buf, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    for (; i < n; i += stride) {
        acc += buf[i] + i;
        buf[i] = acc;
    }
    if (acc == 0xDEADBEEFu) buf[0] = acc;
}

template <class T>
std::vector<T> read_dev(const T* ptr, size_t n, const char* what) {
    std::vector<T> v(n);
    if (n != 0u)
        HIP(hipMemcpy(v.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
    (void)what;
    return v;
}

template <class T>
uint32_t vec_diff(const std::vector<T>& a, const std::vector<T>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0u; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)) != 0) ++d;
    return d;
}
uint32_t f32_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 0xFFFFFFFFu;
    uint32_t d = 0u;
    for (size_t i = 0u; i < a.size(); ++i)
        if (fc::fc_bits(a[i]) != fc::fc_bits(b[i])) ++d;
    return d;
}
uint32_t f32_diff_ptr(const std::vector<float>& a, const float* b, size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0u; i < n; ++i)
        if (fc::fc_bits(a[i]) != fc::fc_bits(b[i])) ++d;
    return d;
}
// Diff sums carry 0xFFFFFFFFu as a mismatch sentinel; saturate so it cannot
// wrap modulo 2^32 back to 0 (PASS).
uint32_t sat_add_u32(uint32_t a, uint32_t b) {
    if (a == 0xFFFFFFFFu || b == 0xFFFFFFFFu) return 0xFFFFFFFFu;
    const uint32_t s = a + b;
    return s < a ? 0xFFFFFFFFu : s;
}

struct DeviceBuffers {
    std::vector<void*> owned;
    size_t allocated = 0u;

    uint8_t* qo_slot = nullptr;
    uint8_t* qo_inv = nullptr;
    uint8_t* w1_arena = nullptr;
    uint8_t* w1_nibbles = nullptr;
    uint8_t* w1_scales = nullptr;
    uint8_t* w2_arena = nullptr;
    uint8_t* w2_nibbles = nullptr;
    uint8_t* w2_scales = nullptr;
    uint32_t* v3_force = nullptr;
    uint8_t* v3_safe = nullptr;
    uint16_t* shared_w2 = nullptr;
    uint8_t* flush = nullptr;

    dsa::F16* dsa_kv = nullptr;
    float* dsa_q = nullptr;
    dsa::Entry* dsa_entries = nullptr;
    int32_t* dsa_bounds = nullptr;
    dsa::State* dsa_split = nullptr;
    int32_t* dsa_counts = nullptr;
    dsa::State* dsa_merged = nullptr;
    float* dsa_out = nullptr;
    dsa::State* dsa_ranks = nullptr;
    dsa::F16* a32_kv = nullptr;

    float* gdp_state = nullptr;
    float* gdp_hist = nullptr;
    gdp::Row* gdp_cache = nullptr;
    float* gdp_raw = nullptr;
    float* gdp_norm = nullptr;
    float* gdp_out = nullptr;

    float* hid = nullptr;
    float* proj = nullptr;
    float* latent = nullptr;
    float* shared_in = nullptr;
    float* mid = nullptr;
    uint32_t* active_mask = nullptr;
    uint32_t* force_mask = nullptr;
    uint32_t* bridge_masks = nullptr;
    uint16_t* bridge_counts = nullptr;
    uint8_t* bridge_glists = nullptr;
    float* slot_out = nullptr;
    float* shared_partial = nullptr;
    float* shared_out = nullptr;
    float* layer_out = nullptr;
    uint32_t* shared_list = nullptr;
    uint32_t* shared_count = nullptr;
    uint32_t* keep_bits = nullptr;
    uint32_t* shared_force = nullptr;
    w1fused::CompactRouteTable* w1_route = nullptr;
    relu2w2::CompactRouteTable* w2_route = nullptr;
    uint32_t* errs = nullptr;

    DeviceBuffers() = default;
    DeviceBuffers(const DeviceBuffers&) = delete;
    DeviceBuffers& operator=(const DeviceBuffers&) = delete;
    ~DeviceBuffers() {
        for (void* p : owned) (void)hipFree(p);
    }

    template <class T>
    T* alloc(size_t n, const char* what) {
        if (n == 0u) return nullptr;
        void* p = nullptr;
        const hipError_t e = hipMalloc(&p, n * sizeof(T));
        if (e != hipSuccess) {
            std::fprintf(stderr, "BENCH_ALLOC_FAIL %s bytes=%zu: %s\n", what,
                         n * sizeof(T), hipGetErrorString(e));
            std::exit(1);
        }
        owned.push_back(p);
        allocated += n * sizeof(T);
        return static_cast<T*>(p);
    }

    void alloc_all() {
        using namespace fc;
        qo_slot = alloc<uint8_t>(kQoSlotBytes, "qo_slot");
        qo_inv = alloc<uint8_t>(256u, "qo_inv");
        w1_arena = alloc<uint8_t>(kW1ArenaBytes, "w1_arena");
        w1_nibbles = w1_arena;
        w1_scales = w1_arena + size_t(kExpertUnion) * w1fused::kFlashW1NibbleBytes;
        w2_arena = alloc<uint8_t>(kW2ArenaBytes, "w2_arena");
        w2_nibbles = w2_arena;
        w2_scales = w2_arena +
                    size_t(kExpertUnion) * relu2w2::v3_nibble_bytes(kFlashW2N, kFlashW2K);
        v3_force = alloc<uint32_t>(kV3ForceBytes / 4u, "v3_force");
        v3_safe = alloc<uint8_t>(kV3SafeBytes, "v3_safe");
        shared_w2 = alloc<uint16_t>(size_t(kSharedN) * kSharedK, "shared_w2");
        flush = alloc<uint8_t>(kFlushBytes, "flush");

        dsa_kv = alloc<dsa::F16>(kDsaRows, "dsa_kv");
        dsa_q = alloc<float>(size_t(dsa::N) * dsa::D, "dsa_q");
        dsa_entries = alloc<dsa::Entry>(size_t(dsa::M) * dsa::K, "dsa_entries");
        dsa_bounds = alloc<int32_t>(kDsaBoundsBytes / 4u, "dsa_bounds");
        dsa_split = alloc<dsa::State>(size_t(kDsaSplits) * dsa::N, "dsa_split");
        dsa_counts = alloc<int32_t>(size_t(kDsaSplits) * dsa::M, "dsa_counts");
        dsa_merged = alloc<dsa::State>(dsa::N, "dsa_merged");
        dsa_out = alloc<float>(size_t(dsa::N) * dsa::D, "dsa_out");
        dsa_ranks = alloc<dsa::State>(3u * dsa::N, "dsa_ranks");
        a32_kv = alloc<dsa::F16>(9u, "a32_kv");

        gdp_state = alloc<float>(kGdpStateBytes / 4u, "gdp_state");
        gdp_hist = gdp_state + size_t(kGdpHeads) * gdp::V * gdp::K;
        gdp_cache = alloc<gdp::Row>(size_t(gdp::M) * kGdpHeads, "gdp_cache");
        gdp_raw = alloc<float>(size_t(gdp::M) * kGdpHeads * gdp::C, "gdp_raw");
        gdp_norm = alloc<float>(size_t(kGdpHeads) * gdp::V, "gdp_norm");
        gdp_out = alloc<float>(size_t(gdp::M) * kGdpHeads * gdp::V, "gdp_out");

        hid = alloc<float>(kHidBytes / 4u, "hid");
        proj = alloc<float>(kProjBytes / 4u, "proj");
        latent = alloc<float>(kLatentBytes / 4u, "latent");
        shared_in = alloc<float>(kSharedInBytes / 4u, "shared_in");
        mid = alloc<float>(kMidBytes / 4u, "mid");
        active_mask = alloc<uint32_t>(kW1MaskBytes / 4u, "active_mask");
        force_mask = alloc<uint32_t>(kW1MaskBytes / 4u, "force_mask");
        bridge_masks = alloc<uint32_t>(kBridgeMasksBytes / 4u, "bridge_masks");
        bridge_counts = alloc<uint16_t>(kBridgeCountsBytes / 2u, "bridge_counts");
        bridge_glists = alloc<uint8_t>(kBridgeGlistsBytes, "bridge_glists");
        slot_out = alloc<float>(kSlotOutBytes / 4u, "slot_out");
        shared_partial = alloc<float>(kSharedPartialBytes / 4u, "shared_partial");
        shared_out = alloc<float>(kSharedOutBytes / 4u, "shared_out");
        layer_out = alloc<float>(kLayerOutBytes / 4u, "layer_out");
        shared_list = alloc<uint32_t>(kSharedK, "shared_list");
        shared_count = alloc<uint32_t>(1u, "shared_count");
        keep_bits = alloc<uint32_t>(kKeepBitsBytes / 4u, "keep_bits");
        shared_force = alloc<uint32_t>(kSharedForceBytes / 4u, "shared_force");
        w1_route = alloc<w1fused::CompactRouteTable>(1u, "w1_route");
        w2_route = alloc<relu2w2::CompactRouteTable>(1u, "w2_route");
        errs = alloc<uint32_t>(kErrWordCount, "errs");
        if (allocated > kGpuBytes) {
            std::fprintf(stderr, "BENCH_BUDGET_DRIFT allocated=%zu budget=%llu\n",
                         allocated, (unsigned long long)kGpuBytes);
            std::exit(1);
        }
    }
};

// Poison every layer output/intermediate buffer with 0xFF before parity and
// probe captures so a silent no-op or partial write cannot pass on stale
// golden bytes from the previous arm or dense mode. Strictly outside timed
// windows.
void poison_parity_outputs(DeviceBuffers& d) {
    using namespace fc;
    HIP(hipMemset(d.proj, 0xFF, size_t(kProjBytes)));
    HIP(hipMemset(d.latent, 0xFF, size_t(kLatentBytes)));
    HIP(hipMemset(d.shared_in, 0xFF, size_t(kSharedInBytes)));
    HIP(hipMemset(d.dsa_q, 0xFF, size_t(kDsaQBytes)));
    HIP(hipMemset(d.mid, 0xFF, size_t(kMidBytes)));
    HIP(hipMemset(d.active_mask, 0xFF, size_t(kW1MaskBytes)));
    HIP(hipMemset(d.force_mask, 0xFF, size_t(kW1MaskBytes)));
    HIP(hipMemset(d.bridge_masks, 0xFF, size_t(kBridgeMasksBytes)));
    HIP(hipMemset(d.bridge_counts, 0xFF, size_t(kBridgeCountsBytes)));
    HIP(hipMemset(d.bridge_glists, 0xFF, size_t(kBridgeGlistsBytes)));
    HIP(hipMemset(d.slot_out, 0xFF, size_t(kSlotOutBytes)));
    HIP(hipMemset(d.shared_partial, 0xFF, size_t(kSharedPartialBytes)));
    HIP(hipMemset(d.shared_out, 0xFF, size_t(kSharedOutBytes)));
    HIP(hipMemset(d.layer_out, 0xFF, size_t(kLayerOutBytes)));
    HIP(hipMemset(d.shared_list, 0xFF, size_t(kSharedK) * sizeof(uint32_t)));
    HIP(hipMemset(d.shared_count, 0xFF, sizeof(uint32_t)));
    HIP(hipMemset(d.dsa_split, 0xFF, size_t(kDsaSplitBytes)));
    HIP(hipMemset(d.dsa_counts, 0xFF, size_t(kDsaCountsBytes)));
    HIP(hipMemset(d.dsa_merged, 0xFF, size_t(kDsaMergedBytes)));
    HIP(hipMemset(d.dsa_out, 0xFF, size_t(kDsaOutBytes)));
    HIP(hipMemset(d.dsa_ranks, 0xFF, size_t(kDsaRanksBytes)));
    // gdp_hist is the tail of the single gdp_state allocation.
    HIP(hipMemset(d.gdp_state, 0xFF, size_t(kGdpStateBytes)));
    HIP(hipMemset(d.gdp_out, 0xFF, size_t(kGdpOutBytes)));
}

struct StageRef {
    bool ready = false;
    std::vector<float> proj;
    std::vector<float> q;
    std::vector<float> latent;
    std::vector<float> shared_in;
    std::vector<uint32_t> keep_bits;
    fc::W1Oracle w1;
    fc::W2V3Oracle w2;
    std::vector<float> shared_out;
    std::vector<uint32_t> shared_list;
};

struct DsaRef {
    uint32_t U = 0u;
    int rows = 0;
    int p0 = 0;
    int query = 0;
    std::vector<dsa::Entry> plan;
    std::vector<int> bounds;
    // Arm B Split-K reference: M=4 uses states S*N and counts M*S; M=1 uses
    // states S*H and counts S.
    std::vector<dsa::State> h_split;
    std::vector<int> h_counts;
    std::vector<dsa::State> h_merged;
    std::vector<float> h_out;
    std::vector<float> h_ref32;
    // Arm A legacy reference: M=4 uses N states, M=1 uses H states.
    std::vector<dsa::State> h_legacy_states;
    std::vector<float> h_legacy_out;
};

struct GdpHost {
    gdp::Batch batch;
    gdp::State base;
    gdp::Cache cache;
    gdp::Floats out4;
    gdp::Floats final4_s;
    gdp::Floats final4_hist;
    gdp::Floats out1;
    gdp::Floats final1_s;
    gdp::Floats final1_hist;

    GdpHost() : batch(fc::kGdpHeads), base(fc::kGdpHeads) {
        gdp::synthetic(batch, base, 0);
        out4 = gdp::gdp_step_m4(batch, base, cache);
        gdp::State r4(base);
        for (int t = 0; t < gdp::M; ++t) (void)gdp::gdp_step_m1(batch, r4, t);
        final4_s = r4.s;
        final4_hist = r4.hist;
        gdp::State r1(base);
        out1 = gdp::gdp_step_m1(batch, r1, 0);
        final1_s = r1.s;
        final1_hist = r1.hist;
    }
};

std::vector<float> make_hidden_input(uint32_t M) {
    return fc::make_qo_input(M);
}

std::vector<uint32_t> make_keep_bits(uint32_t M, double s) {
    const uint32_t words = (fc::kSharedK + 31u) / 32u;
    std::vector<uint32_t> bits(size_t(M) * words, 0u);
    const uint32_t zeros =
        static_cast<uint32_t>(std::llround(s * double(fc::kSharedK)));
    for (uint32_t t = 0u; t < M; ++t) {
        uint32_t mult = fc::mix32(t * 977u + 0x51A7u) | 1u;
        while (fc::gcd_u32(mult, fc::kSharedK) != 1u) mult += 2u;
        const uint32_t off = fc::mix32(t * 131u + 0x991u) % fc::kSharedK;
        for (uint32_t k = 0u; k < fc::kSharedK; ++k) {
            const uint32_t rank = uint32_t(
                (uint64_t(k) * uint64_t(mult) + uint64_t(off)) % fc::kSharedK);
            if (rank >= zeros)
                bits[size_t(t) * words + (k >> 5u)] |= (1u << (k & 31u));
        }
    }
    return bits;
}

void build_stage_ref(uint32_t M, double s,
                     const w1fused::CompactRouteTable& w1_route,
                     const relu2w2::CompactRouteTable& w2_route, uint32_t U,
                     const std::vector<float>& hid, StageRef& out) {
    out.ready = true;
    out.proj.assign(size_t(M) * fc::kQoN, 0.0f);
    fc::qo_projection_reference<4u>(hid.data(), out.proj.data(), M);
    out.keep_bits = make_keep_bits(M, s);
    const uint32_t q_per_tok = uint32_t(dsa::H) * uint32_t(dsa::D);
    out.q.assign(size_t(M) * q_per_tok, 0.0f);
    out.latent.assign(size_t(M) * kFlashW1K, 0.0f);
    out.shared_in.assign(size_t(M) * fc::kSharedK, 0.0f);
    const uint32_t words = (fc::kSharedK + 31u) / 32u;
    for (uint32_t t = 0u; t < M; ++t) {
        for (uint32_t j = 0u; j < q_per_tok; ++j)
            out.q[size_t(t) * q_per_tok + j] =
                out.proj[size_t(t) * fc::kHidden + (j % fc::kHidden)];
        for (uint32_t k = 0u; k < kFlashW1K; ++k)
            out.latent[size_t(t) * kFlashW1K + k] =
                out.proj[size_t(t) * fc::kHidden + k];
        for (uint32_t k = 0u; k < fc::kSharedK; ++k) {
            const uint32_t word = out.keep_bits[size_t(t) * words + (k >> 5u)];
            out.shared_in[size_t(t) * fc::kSharedK + k] =
                ((word >> (k & 31u)) & 1u) != 0u
                    ? out.proj[size_t(t) * fc::kHidden + k]
                    : 0.0f;
        }
    }
    std::vector<uint32_t> force_static(
        size_t(fc::kExpertUnion) * w1fused::kFlashW1NeuronGroups, 0u);
    out.w1 = fc::w1_reference_config(M, s, w1_route, U, out.latent.data(),
                                     force_static.data());
    require(out.w1.err == 0u, "W1 host oracle error");
    out.w2 = fc::w2_v3_reference_config(M, w2_route, U, out.w1.mid.data(),
                                        out.w1.active.data(), out.w1.force.data());
    require(out.w2.err == 0u, "W2 host oracle error");
    require(out.w2.bridge_builder_mismatch == 0u, "bridge vs builder mismatch");
    std::vector<uint32_t> shared_force(size_t((fc::kSharedK + 31u) / 32u), 0u);
    out.shared_list = w2v2::build_active_list_host(
        w2v2::F32(out.shared_in.data(), out.shared_in.size()), fc::kSharedK, M,
        w2v2::U32(shared_force.data(), shared_force.size()));
    if (M == 4u)
        out.shared_out = fc::shared_w2_reference<4u, w2v2::kSplits>(
            out.shared_in.data(), shared_force.data());
    else
        out.shared_out = fc::shared_w2_reference<1u, w2v2::kSplits>(
            out.shared_in.data(), shared_force.data());
}

DsaRef build_dsa_ref_m4(uint32_t U, const std::vector<float>& q_ref,
                        const std::vector<dsa::F16>& kv_host) {
    DsaRef r{};
    r.U = U;
    r.rows = int(fc::kDsaRows);
    r.p0 = int(kDsaPast);
    const auto lists = dsa::overlap_lists(int(U));
    require(dsa::make_union(lists, int(kDsaPast), r.rows, r.plan) == dsa::ok,
            "DSA make_union");
    require(r.plan.size() == U, "DSA plan size");
    require(dsa::split_bounds(r.plan, int(fc::kDsaSplits), r.bounds),
            "DSA split_bounds");
    constexpr int S = int(fc::kDsaSplits);
    r.h_split.resize(size_t(S) * dsa::N);
    r.h_counts.assign(size_t(S) * dsa::M, 0);
    r.h_merged.resize(dsa::N);
    r.h_out.assign(size_t(dsa::N) * dsa::D, 0.0f);
    require(dsa::splitk_attn_emu<dsa::F16>(
                q_ref.data(), kv_host, r.plan, r.p0, S, r.bounds.data(),
                r.h_split.data(), r.h_counts.data()) == dsa::ok,
            "DSA splitk attn host");
    require(dsa::splitk_merge_emu(r.h_split.data(), S, r.h_counts.data(),
                                  r.h_merged.data(), r.h_out.data()) == dsa::ok,
            "DSA splitk merge host");
    r.h_ref32.assign(size_t(dsa::N) * dsa::D, 0.0f);
    require(dsa::splitk_ref_fp32<dsa::F16>(
                q_ref.data(), kv_host, r.plan, r.p0, r.h_ref32.data()) ==
                dsa::ok,
            "DSA fp32 ref host");
    require(fc::max_abs_diff(r.h_out.data(), r.h_ref32.data(), r.h_out.size()) <=
                2.0e-5,
            "DSA host tolerance");
    r.h_legacy_states.resize(dsa::N);
    r.h_legacy_out.assign(size_t(dsa::N) * dsa::D, 0.0f);
    require(dsa::dsa_m4_fused_emu<dsa::F16>(
                q_ref.data(), kv_host, r.plan, r.p0, r.h_legacy_states.data(),
                r.h_legacy_out.data()) == dsa::ok,
            "DSA legacy host");
    return r;
}

DsaRef build_dsa_ref_m1(const std::vector<float>& q_ref,
                        const std::vector<dsa::F16>& kv_host) {
    DsaRef r{};
    r.U = 2048u;
    r.rows = 2048;
    r.p0 = 2047;
    r.query = 2047;
    r.plan.resize(2048u);
    std::vector<int> m1_list(2048u);
    for (uint32_t p = 0u; p < 2048u; ++p) {
        r.plan[p] = {int(p), 1u};
        m1_list[p] = int(p);
    }
    require(dsa::split_bounds(r.plan, int(kDsaSplits), r.bounds),
            "DSA M1 split_bounds");
    constexpr int S = int(kDsaSplits);
    r.h_split.resize(size_t(S) * dsa::H);
    r.h_counts.assign(size_t(S), 0);
    r.h_merged.resize(dsa::H);
    r.h_out.assign(size_t(dsa::H) * dsa::D, 0.0f);
    require(fc::dsa_m1_splitk_attn_emu<dsa::F16>(
                q_ref.data(), kv_host.data(), r.rows, r.plan, r.p0, S,
                r.bounds.data(), r.h_split.data(), r.h_counts.data()) ==
                dsa::ok,
            "DSA M1 splitk attn host");
    require(fc::dsa_m1_splitk_merge_emu(r.h_split.data(), S,
                                        r.h_counts.data(), r.h_merged.data(),
                                        r.h_out.data()) == dsa::ok,
            "DSA M1 splitk merge host");
    r.h_legacy_states.resize(dsa::H);
    r.h_legacy_out.assign(size_t(dsa::H) * dsa::D, 0.0f);
    require(dsa::dsa_m1_ref<dsa::F16>(
                q_ref.data(), kv_host, m1_list, r.query,
                r.h_legacy_states.data(), r.h_legacy_out.data()) == dsa::ok,
            "DSA M1 legacy host");
    require(fc::max_abs_diff(r.h_out.data(), r.h_legacy_out.data(),
                             r.h_out.size()) <= 2.0e-5,
            "DSA M1 splitk accuracy");
    return r;
}

// ---------------------------------------------------------------------------
// Upload helpers.
// ---------------------------------------------------------------------------
void upload_static_weights(DeviceBuffers& d) {
    using namespace fc;
    const uint32_t G = kFlashW2K / w1fused::kMxfp4Block;
    const size_t nib_e = relu2w2::v3_nibble_bytes(kFlashW2N, kFlashW2K);
    const size_t scl_e = relu2w2::v3_scale_bytes(kFlashW2N, kFlashW2K);
    for (uint32_t eid = 0u; eid < kExpertUnion; ++eid) {
        const W2V3Fixture fx = make_w2_v3_expert(eid);
        for (uint32_t f : fx.force)
            require(f == 0u, "W2 fixture force mask must be zero for W1 parity");
        HIP(hipMemcpy(d.w2_nibbles + size_t(eid) * nib_e, fx.nibbles.data(),
                      nib_e, hipMemcpyHostToDevice));
        HIP(hipMemcpy(d.w2_scales + size_t(eid) * scl_e, fx.scales.data(), scl_e,
                      hipMemcpyHostToDevice));
        HIP(hipMemcpy(d.v3_force + size_t(eid) * G, fx.force.data(),
                      size_t(G) * 4u, hipMemcpyHostToDevice));
        HIP(hipMemcpy(d.v3_safe + size_t(eid) * G * 32u, fx.safe.data(),
                      size_t(G) * 32u, hipMemcpyHostToDevice));
    }
    HIP(gfx::launch_shared_w2_fill(d.shared_w2));
    HIP(hipMemset(d.shared_force, 0, size_t(kSharedForceBytes)));
    HIP(hipDeviceSynchronize());
}

void upload_w1_experts(DeviceBuffers& d, double s) {
    const size_t nib_e = w1fused::kFlashW1NibbleBytes;
    const size_t scl_e = w1fused::kFlashW1ScaleBytes;
    for (uint32_t eid = 0u; eid < fc::kExpertUnion; ++eid) {
        const fc::W1ExpertFixture fx = fc::make_w1_expert(eid, s);
        HIP(hipMemcpy(d.w1_nibbles + size_t(eid) * nib_e, fx.nibbles.data(),
                      nib_e, hipMemcpyHostToDevice));
        HIP(hipMemcpy(d.w1_scales + size_t(eid) * scl_e, fx.scales.data(), scl_e,
                      hipMemcpyHostToDevice));
    }
    HIP(hipDeviceSynchronize());
}

void upload_dsa_plan(DeviceBuffers& d, const DsaRef& ref) {
    require(ref.plan.size() <= size_t(dsa::M) * dsa::K, "DSA plan capacity");
    HIP(hipMemcpy(d.dsa_entries, ref.plan.data(),
                  ref.plan.size() * sizeof(dsa::Entry), hipMemcpyHostToDevice));
    if (!ref.bounds.empty()) {
        int32_t b[32] = {};
        for (size_t i = 0u; i < ref.bounds.size() && i < 32u; ++i)
            b[i] = int32_t(ref.bounds[i]);
        HIP(hipMemcpy(d.dsa_bounds, b, sizeof(b), hipMemcpyHostToDevice));
    }
    HIP(hipDeviceSynchronize());
}

void upload_route_table(DeviceBuffers& d,
                        const w1fused::CompactRouteTable& w1,
                        const relu2w2::CompactRouteTable& w2) {
    HIP(hipMemcpy(d.w1_route, &w1, sizeof(w1), hipMemcpyHostToDevice));
    HIP(hipMemcpy(d.w2_route, &w2, sizeof(w2), hipMemcpyHostToDevice));
    HIP(hipDeviceSynchronize());
}

void prepare_qo_arm(DeviceBuffers& d, const fc::QoMeta& meta, Arm arm) {
    if (arm == kBaseline) {
        HIP(gfx::launch_qo_raw_fill(reinterpret_cast<uint16_t*>(d.qo_slot)));
    } else {
        HIP(hipMemcpyAsync(d.qo_slot, meta.prefix.data(), meta.prefix.size(),
                           hipMemcpyHostToDevice, nullptr));
        HIP(gfx::launch_qo_packed_fill(d.qo_slot, d.qo_inv));
    }
}

void setup_arm(DeviceBuffers& d, const fc::QoMeta& meta, Arm arm,
               LayerType layer, const GdpHost& gp) {
    prepare_qo_arm(d, meta, arm);
    HIP(hipMemsetAsync(d.errs, 0, kErrWordCount * sizeof(uint32_t), nullptr));
    if (layer == kGdpLayer) {
        HIP(hipMemcpyAsync(d.gdp_state, gp.base.s.data(),
                           gp.base.s.size() * 4u, hipMemcpyHostToDevice,
                           nullptr));
        HIP(hipMemcpyAsync(d.gdp_hist, gp.base.hist.data(),
                           gp.base.hist.size() * 4u, hipMemcpyHostToDevice,
                           nullptr));
    }
}

void flush_and_sync(DeviceBuffers& d, uint32_t flush_mb) {
    const uint32_t words = flush_mb * 262144u;
    const uint32_t gx = std::min(ceil_div(words, 256u), 1024u);
    hipLaunchKernelGGL(flush_mall_kernel, dim3(gx == 0u ? 1u : gx, 1u, 1u),
                       dim3(256u, 1u, 1u), 0u, nullptr,
                       reinterpret_cast<uint32_t*>(d.flush), words);
    HIP(hipGetLastError());
    HIP(hipDeviceSynchronize());
}

// ---------------------------------------------------------------------------
// Layer launch body. marks != nullptr records the nine stage boundaries.
// ---------------------------------------------------------------------------
using StageMarks = std::array<hipEvent_t, 9>;

void launch_layer_body(DeviceBuffers& d, const fc::QoMeta& meta,
                       LayerType layer, uint32_t M, uint32_t U_dsa, Arm arm,
                       StageMarks* marks) {
    using namespace fc;
    auto mark = [&](uint32_t idx) {
        if (marks != nullptr) HIP(hipEventRecord((*marks)[idx], nullptr));
    };
    const bool dsa = (layer == kDsaLayer);
    const uint32_t mixer_stride =
        dsa ? uint32_t(dsa::H) * uint32_t(dsa::D) : kGdpHeads * uint32_t(gdp::V);
    const uint32_t mixer_mod = mixer_stride;
    mark(0u);

    // 1. Q/O projection.
    if (arm == kBaseline) {
        bf12_csr::gfx1151::RawGemvParams p{};
        p.w = reinterpret_cast<const uint16_t*>(d.qo_slot);
        p.x = d.hid;
        p.y = d.proj;
        p.d_err = d.errs + kErrProj;
        p.N = kQoN;
        p.K = kQoK;
        p.T = M;
        hipError_t he = hipSuccess;
        require(bf12_csr::gfx1151::launch_raw_bf16_gemv(p, nullptr, &he) ==
                    bf12_csr::kErrNone,
                "raw bf16 gemv launch");
        HIP(he);
    } else {
        bf12_csr::gfx1151::BF12GemvParams p{};
        p.sm = d.qo_slot + kQoSmOff;
        p.nib = d.qo_slot + kQoNibOff;
        p.row_ptr = reinterpret_cast<const uint32_t*>(d.qo_slot + kQoRowPtrOff);
        p.csr = reinterpret_cast<const uint32_t*>(d.qo_slot + kQoCsrOff);
        for (uint32_t q = 0u; q < 4u; ++q) {
            p.lut[q] = uint32_t(meta.lut[4u * q]) |
                       (uint32_t(meta.lut[4u * q + 1u]) << 8u) |
                       (uint32_t(meta.lut[4u * q + 2u]) << 16u) |
                       (uint32_t(meta.lut[4u * q + 3u]) << 24u);
        }
        p.x = d.hid;
        p.y = d.proj;
        p.d_err = d.errs + kErrProj;
        p.N = kQoN;
        p.K = kQoK;
        p.Kp = uint32_t(meta.layout.k_pad);
        p.nnz = meta.nnz;
        p.T = M;
        hipError_t he = hipSuccess;
        require(bf12_csr::gfx1151::launch_bf12_csr_gemv(p, nullptr, &he) ==
                    bf12_csr::kErrNone,
                "bf12 csr gemv launch");
        HIP(he);
    }
    mark(1u);

    // 2. Prep (Q layout, W1 latent input, sparse shared input).
    HIP(gfx::launch_prep(d.proj, dsa ? d.dsa_q : nullptr, d.latent,
                         d.shared_in, d.keep_bits, M));
    mark(2u);

    // 3. Attention / GDP mixer.
    unsigned* dsa_err = reinterpret_cast<unsigned*>(d.errs + kErrDsa);
    if (dsa) {
        if (M == 4u) {
            if (arm == kBaseline) {
                HIP(gfx::launch_dsa_legacy_m4(
                    d.dsa_q, d.dsa_kv, int(kDsaRows), d.dsa_entries,
                    int(U_dsa), int(kDsaPast), d.dsa_merged, d.dsa_out,
                    dsa_err));
            } else {
                HIP(gfx::launch_dsa_splitk_attn(
                    d.dsa_q, d.dsa_kv, int(kDsaRows), d.dsa_entries,
                    int(U_dsa), int(kDsaPast),
                    reinterpret_cast<const int*>(d.dsa_bounds),
                    int(kDsaSplits), d.dsa_split,
                    reinterpret_cast<int*>(d.dsa_counts), dsa_err));
                HIP(gfx::launch_dsa_splitk_merge(
                    d.dsa_split, int(kDsaSplits),
                    reinterpret_cast<const int*>(d.dsa_counts), d.dsa_merged,
                    d.dsa_out, dsa_err));
            }
        } else {
            if (arm == kBaseline) {
                HIP(gfx::launch_dsa_legacy_m1(
                    d.dsa_q, d.dsa_kv, 2048, d.dsa_entries, 2048, 2047,
                    d.dsa_merged, d.dsa_out, dsa_err));
            } else {
                HIP(gfx::launch_dsa_m1_splitk_attn(
                    d.dsa_q, d.dsa_kv, 2048, d.dsa_entries, 2048, 2047,
                    reinterpret_cast<const int*>(d.dsa_bounds),
                    int(kDsaSplits), d.dsa_split,
                    reinterpret_cast<int*>(d.dsa_counts), dsa_err));
                HIP(gfx::launch_dsa_m1_splitk_merge(
                    d.dsa_split, int(kDsaSplits),
                    reinterpret_cast<const int*>(d.dsa_counts), d.dsa_merged,
                    d.dsa_out, dsa_err));
            }
        }
    } else {
        if (M == 4u) {
            if (arm == kBaseline) {
                for (uint32_t t = 0u; t < 4u; ++t) {
                    HIP(gfx::launch_gdp_m1(
                        d.gdp_cache + size_t(t) * kGdpHeads, d.gdp_norm,
                        d.gdp_raw + size_t(t) * kGdpHeads * gdp::C, d.gdp_state,
                        d.gdp_hist,
                        d.gdp_out + size_t(t) * kGdpHeads * gdp::V, kGdpHeads));
                }
            } else {
                HIP(gfx::launch_gdp_m4_final(
                    d.gdp_cache, d.gdp_norm, d.gdp_raw, d.gdp_state, d.gdp_hist,
                    d.gdp_out, kGdpHeads));
            }
        } else {
            HIP(gfx::launch_gdp_m1(d.gdp_cache, d.gdp_norm, d.gdp_raw,
                                   d.gdp_state, d.gdp_hist, d.gdp_out,
                                   kGdpHeads));
        }
    }
    mark(3u);

    // 4. W1 (A: unfused; B: fused). Dense Arm A W2 never reads bitmasks, so
    // Arm A does not build active/force masks.
    if (arm == kBaseline) {
        HIP(w1fused::w1_launch_unfused(
            d.latent, d.w1_nibbles, d.w1_scales, d.w1_route, d.mid,
            d.errs + kErrW1, fc::kExpertUnion, M, kFlashW1N, kFlashW1K,
            fc::kTopK, fc::kExpertUnion));
    } else {
        HIP(w1fused_v2::w1_launch_fused(
            d.latent, d.w1_nibbles, d.w1_scales, d.v3_force,
            reinterpret_cast<const w1fused_v2::CompactRouteTable*>(d.w1_route),
            d.mid, d.active_mask, d.force_mask, d.errs + kErrW1,
            fc::kExpertUnion, M, kFlashW1N, kFlashW1K, fc::kTopK,
            fc::kExpertUnion));
    }
    mark(4u);

    // 5. Fused W1 -> W2 v3 bridge (included in the timed B window).
    if (arm == kCombined) {
        HIP(gfx::launch_v3_bridge(
            d.mid, d.active_mask, d.force_mask, d.w2_route, d.v3_force,
            d.v3_safe, d.bridge_masks, d.bridge_counts, d.bridge_glists,
            d.errs + kErrBridge, fc::kExpertUnion, M, kFlashW2K, fc::kTopK,
            fc::kExpertUnion));
    }
    mark(5u);

    // 6. Routed MXFP4 W2.
    if (arm == kBaseline) {
        HIP(relu2w2::relu2_launch_w2_v3_dense(
            d.mid, d.w2_nibbles, d.w2_scales, d.w2_route, d.slot_out,
            d.errs + kErrW2, M, kFlashW2N, kFlashW2K, fc::kTopK,
            fc::kExpertUnion, fc::kExpertUnion));
    } else {
        HIP(relu2w2::relu2_launch_w2_v3_gated(
            d.mid, d.w2_nibbles, d.w2_scales, d.w2_route, d.bridge_counts,
            d.bridge_glists, d.slot_out, d.errs + kErrW2, M, kFlashW2N,
            kFlashW2K, fc::kTopK, fc::kExpertUnion, fc::kExpertUnion));
    }
    mark(6u);

    // 7. Shared BF16 W2 (dense A; gated + builder B).
    if (arm == kBaseline) {
        if (M == 4u) {
            HIP(w2v2::launch_dense_t<4u, w2v2::kSplits>(
                d.shared_w2, d.shared_in, d.shared_partial, fc::kSharedN,
                fc::kSharedK, d.errs + kErrShared));
            HIP(w2v2::launch_reduce_t<4u, w2v2::kSplits>(
                d.shared_partial, d.shared_out, fc::kSharedN,
                d.errs + kErrShared));
        } else {
            HIP(w2v2::launch_dense_t<1u, w2v2::kSplits>(
                d.shared_w2, d.shared_in, d.shared_partial, fc::kSharedN,
                fc::kSharedK, d.errs + kErrShared));
            HIP(w2v2::launch_reduce_t<1u, w2v2::kSplits>(
                d.shared_partial, d.shared_out, fc::kSharedN,
                d.errs + kErrShared));
        }
    } else {
        if (M == 4u) {
            HIP(w2v2::launch_build_active_t<4u>(
                d.shared_in, d.shared_force, fc::kSharedK, d.shared_list,
                d.shared_count, d.errs + kErrShared));
            HIP(w2v2::launch_gated_t<4u, w2v2::kSplits>(
                d.shared_w2, d.shared_in, d.shared_list, d.shared_count,
                d.shared_partial, fc::kSharedN, fc::kSharedK,
                d.errs + kErrShared));
            HIP(w2v2::launch_reduce_t<4u, w2v2::kSplits>(
                d.shared_partial, d.shared_out, fc::kSharedN,
                d.errs + kErrShared));
        } else {
            HIP(w2v2::launch_build_active_t<1u>(
                d.shared_in, d.shared_force, fc::kSharedK, d.shared_list,
                d.shared_count, d.errs + kErrShared));
            HIP(w2v2::launch_gated_t<1u, w2v2::kSplits>(
                d.shared_w2, d.shared_in, d.shared_list, d.shared_count,
                d.shared_partial, fc::kSharedN, fc::kSharedK,
                d.errs + kErrShared));
            HIP(w2v2::launch_reduce_t<1u, w2v2::kSplits>(
                d.shared_partial, d.shared_out, fc::kSharedN,
                d.errs + kErrShared));
        }
    }
    mark(7u);

    // 8. Residual add.
    const float* mixer = dsa ? d.dsa_out : d.gdp_out;
    HIP(gfx::launch_residual_add(d.proj, d.shared_out, d.slot_out, fc::kTopK,
                                 mixer, mixer_stride, mixer_mod, d.layer_out,
                                 M));
    mark(8u);
}

// ---------------------------------------------------------------------------
// Parity capture / compare.
// ---------------------------------------------------------------------------
struct ArmDiffs {
    uint32_t errs = 0u;
    uint32_t proj = 0u;
    uint32_t prep = 0u;
    uint32_t mixer = 0u;
    uint32_t w1_mid = 0u;
    uint32_t w1_masks = 0u;
    uint32_t bridge = 0u;
    uint32_t w2 = 0u;
    uint32_t shared = 0u;
    uint32_t shared_list = 0u;
    uint32_t gdp = 0u;
    uint32_t gdp_state = 0u;
    uint32_t final_out = 0u;
    double dsa_max32 = 0.0;

    bool ok() const {
        return errs == 0u && proj == 0u && prep == 0u && mixer == 0u &&
               w1_mid == 0u && w1_masks == 0u && bridge == 0u && w2 == 0u &&
               shared == 0u && shared_list == 0u && gdp == 0u &&
               gdp_state == 0u && final_out == 0u && dsa_max32 <= 2.0e-5;
    }
};

struct ArmData {
    std::vector<float> proj;
    std::vector<float> latent;
    std::vector<float> shared_in;
    std::vector<float> q;
    std::vector<float> mid;
    std::vector<float> slot_out;
    std::vector<float> shared_out;
    std::vector<float> mixer_out;
    std::vector<float> layer_out;
    std::vector<float> gdp_state;
    std::vector<float> gdp_hist;
    std::vector<uint32_t> bridge_masks;
    std::vector<uint16_t> bridge_counts;
    std::vector<uint8_t> bridge_glists;
    std::vector<uint32_t> shared_list;
    uint32_t shared_count = 0u;
};

void capture_arm(DeviceBuffers& d, const StageRef& st, const DsaRef* dref,
                 const GdpHost& gp, LayerType layer, uint32_t M, uint32_t U,
                 Arm arm, ArmDiffs& df, ArmData& out) {
    const bool dsa = (layer == kDsaLayer);
    const uint32_t q_per_tok = uint32_t(dsa::H) * uint32_t(dsa::D);

    const auto errs = read_dev(d.errs, kErrWordCount, "errs");
    for (uint32_t e : errs) df.errs |= e;

    out.proj = read_dev(d.proj, size_t(M) * fc::kHidden, "proj");
    df.proj = f32_diff(out.proj, st.proj);
    out.latent = read_dev(d.latent, size_t(M) * kFlashW1K, "latent");
    out.shared_in = read_dev(d.shared_in, size_t(M) * fc::kSharedK, "shared_in");
    uint32_t prep = sat_add_u32(f32_diff(out.latent, st.latent),
                                f32_diff(out.shared_in, st.shared_in));
    if (dsa) {
        out.q = read_dev(d.dsa_q, size_t(M) * q_per_tok, "dsa_q");
        prep = sat_add_u32(prep, f32_diff(out.q, st.q));
    }
    df.prep = prep;

    // Mixer / attention.
    std::vector<float> mixer_ref;
    const float* mixer_ref_ptr = nullptr;
    if (dsa) {
        if (M == 4u) {
            if (arm == kBaseline) {
                out.mixer_out = read_dev(d.dsa_out, size_t(dsa::N) * dsa::D,
                                         "dsa_out_legacy");
                const auto merged = read_dev(
                    reinterpret_cast<const float*>(d.dsa_merged),
                    size_t(dsa::N) * sizeof(dsa::State) / sizeof(float),
                    "dsa_merged_legacy");
                df.mixer = sat_add_u32(
                    f32_diff(out.mixer_out, dref->h_legacy_out),
                    f32_diff_ptr(
                        merged,
                        reinterpret_cast<const float*>(
                            dref->h_legacy_states.data()),
                        merged.size()));
                mixer_ref_ptr = dref->h_legacy_out.data();
            } else {
                out.mixer_out = read_dev(d.dsa_out, size_t(dsa::N) * dsa::D,
                                         "dsa_out_split");
                const auto split = read_dev(
                    reinterpret_cast<const float*>(d.dsa_split),
                    size_t(kDsaSplits) * dsa::N * sizeof(dsa::State) /
                        sizeof(float),
                    "dsa_split");
                const auto merged = read_dev(
                    reinterpret_cast<const float*>(d.dsa_merged),
                    size_t(dsa::N) * sizeof(dsa::State) / sizeof(float),
                    "dsa_merged_split");
                const auto counts = read_dev(d.dsa_counts,
                                             size_t(kDsaSplits) * dsa::M,
                                             "dsa_counts");
                uint32_t md = f32_diff(out.mixer_out, dref->h_out);
                md = sat_add_u32(
                    md,
                    f32_diff_ptr(
                        split,
                        reinterpret_cast<const float*>(dref->h_split.data()),
                        split.size()));
                md = sat_add_u32(
                    md,
                    f32_diff_ptr(
                        merged,
                        reinterpret_cast<const float*>(dref->h_merged.data()),
                        merged.size()));
                if (counts.size() != dref->h_counts.size()) {
                    md = 0xFFFFFFFFu;
                } else {
                    uint32_t c_diff = 0u;
                    for (size_t i = 0u; i < counts.size(); ++i)
                        if (counts[i] != dref->h_counts[i]) ++c_diff;
                    md = sat_add_u32(md, c_diff);
                }
                df.mixer = md;
                df.dsa_max32 = fc::max_abs_diff(
                    out.mixer_out.data(), dref->h_ref32.data(),
                    out.mixer_out.size());
                mixer_ref_ptr = dref->h_out.data();
            }
        } else {
            out.mixer_out = read_dev(d.dsa_out, size_t(dsa::H) * dsa::D,
                                     "dsa_out_m1");
            if (arm == kBaseline) {
                const auto merged = read_dev(
                    reinterpret_cast<const float*>(d.dsa_merged),
                    size_t(dsa::H) * sizeof(dsa::State) / sizeof(float),
                    "dsa_merged_m1_legacy");
                df.mixer = sat_add_u32(
                    f32_diff(out.mixer_out, dref->h_legacy_out),
                    f32_diff_ptr(
                        merged,
                        reinterpret_cast<const float*>(
                            dref->h_legacy_states.data()),
                        merged.size()));
                mixer_ref_ptr = dref->h_legacy_out.data();
            } else {
                const auto split = read_dev(
                    reinterpret_cast<const float*>(d.dsa_split),
                    size_t(kDsaSplits) * dsa::H * sizeof(dsa::State) /
                        sizeof(float),
                    "dsa_split_m1");
                const auto merged = read_dev(
                    reinterpret_cast<const float*>(d.dsa_merged),
                    size_t(dsa::H) * sizeof(dsa::State) / sizeof(float),
                    "dsa_merged_m1_split");
                const auto counts =
                    read_dev(d.dsa_counts, size_t(kDsaSplits), "dsa_counts_m1");
                uint32_t md = f32_diff(out.mixer_out, dref->h_out);
                md = sat_add_u32(
                    md,
                    f32_diff_ptr(
                        split,
                        reinterpret_cast<const float*>(dref->h_split.data()),
                        split.size()));
                md = sat_add_u32(
                    md,
                    f32_diff_ptr(
                        merged,
                        reinterpret_cast<const float*>(dref->h_merged.data()),
                        merged.size()));
                if (counts.size() != dref->h_counts.size()) {
                    md = 0xFFFFFFFFu;
                } else {
                    uint32_t c_diff = 0u;
                    for (size_t i = 0u; i < counts.size(); ++i)
                        if (counts[i] != dref->h_counts[i]) ++c_diff;
                    md = sat_add_u32(md, c_diff);
                }
                df.mixer = md;
                df.dsa_max32 = fc::max_abs_diff(
                    out.mixer_out.data(), dref->h_legacy_out.data(),
                    out.mixer_out.size());
                mixer_ref_ptr = dref->h_out.data();
            }
        }
    } else {
        const size_t out_n = size_t(M) * kGdpHeads * gdp::V;
        out.mixer_out = read_dev(d.gdp_out, out_n, "gdp_out");
        const std::vector<float>& exp_out = (M == 4u) ? gp.out4 : gp.out1;
        df.gdp = f32_diff(out.mixer_out, exp_out);
        const auto state = read_dev(
            d.gdp_state, size_t(kGdpHeads) * gdp::V * gdp::K, "gdp_state");
        const auto hist = read_dev(
            d.gdp_hist, size_t(kGdpHeads) * gdp::C * 3u, "gdp_hist");
        const std::vector<float>& exp_s = (M == 4u) ? gp.final4_s : gp.final1_s;
        const std::vector<float>& exp_h =
            (M == 4u) ? gp.final4_hist : gp.final1_hist;
        df.gdp_state =
            sat_add_u32(f32_diff(state, exp_s), f32_diff(hist, exp_h));
        out.gdp_state = state;
        out.gdp_hist = hist;
        mixer_ref = (M == 4u) ? gp.out4 : gp.out1;
        mixer_ref_ptr = mixer_ref.data();
    }

    // W1 outputs. Arm A unfused W1 never writes active/force masks (dense W2
    // does not read them); verify them only for fused Arm B.
    const size_t mid_n = size_t(M) * fc::kTopK * kFlashW1N;
    out.mid = read_dev(d.mid, mid_n, "mid");
    const std::vector<float> mid_ref(st.w1.mid.begin(),
                                     st.w1.mid.begin() + mid_n);
    df.w1_mid = f32_diff(out.mid, mid_ref);
    (void)U;
    if (arm == kCombined) {
        const size_t mask_n =
            size_t(fc::kExpertUnion) * w1fused::kFlashW1NeuronGroups;
        const std::vector<uint32_t> active =
            read_dev(d.active_mask, mask_n, "active_mask");
        const std::vector<uint32_t> force =
            read_dev(d.force_mask, mask_n, "force_mask");
        const std::vector<uint32_t> act_ref(st.w1.active.begin(),
                                            st.w1.active.begin() + mask_n);
        const std::vector<uint32_t> frc_ref(st.w1.force.begin(),
                                            st.w1.force.begin() + mask_n);
        df.w1_masks = sat_add_u32(vec_diff(active, act_ref),
                                  vec_diff(force, frc_ref));
    }

    // Bridge (B only).
    if (arm == kCombined) {
        const size_t bm =
            size_t(fc::kExpertUnion) * relu2w2::kFlashRankBlocks[0];
        const size_t bc = size_t(fc::kExpertUnion) * 32u;
        const size_t bg = size_t(fc::kExpertUnion) * 32u *
                          relu2w2::kFlashRankBlocks[0];
        out.bridge_masks = read_dev(d.bridge_masks, bm, "bridge_masks");
        out.bridge_counts = read_dev(d.bridge_counts, bc, "bridge_counts");
        out.bridge_glists = read_dev(d.bridge_glists, bg, "bridge_glists");
        const std::vector<uint32_t> bm_ref(st.w2.masks.begin(),
                                           st.w2.masks.begin() + bm);
        const std::vector<uint16_t> bc_ref(st.w2.counts.begin(),
                                           st.w2.counts.begin() + bc);
        const std::vector<uint8_t> bg_ref(st.w2.glists.begin(),
                                          st.w2.glists.begin() + bg);
        // v3_bridge_kernel writes glists only over each lane's active prefix
        // [0 .. cnt - 1]; tail bytes are untouched, so compare the prefix
        // only after validating every count against the reference and G.
        constexpr size_t G = relu2w2::kFlashRankBlocks[0];
        uint32_t gl_diff = 0u;
        for (size_t z = 0u; z < fc::kExpertUnion; ++z) {
            for (size_t j = 0u; j < 32u; ++j) {
                const size_t lane = z * 32u + j;
                const size_t cnt = out.bridge_counts[lane];
                const size_t ref_cnt = bc_ref[lane];
                if (cnt != ref_cnt || cnt > G) {
                    gl_diff = 0xFFFFFFFFu;
                    break;
                }
                const size_t base = lane * G;
                for (size_t i = 0u; i < cnt; ++i)
                    if (out.bridge_glists[base + i] != bg_ref[base + i])
                        ++gl_diff;
            }
            if (gl_diff == 0xFFFFFFFFu) break;
        }
        const uint32_t m_diff = vec_diff(out.bridge_masks, bm_ref);
        const uint32_t c_diff = vec_diff(out.bridge_counts, bc_ref);
        df.bridge = sat_add_u32(sat_add_u32(m_diff, c_diff), gl_diff);
    }

    // Routed W2 outputs.
    const size_t slot_n = size_t(M) * fc::kTopK * kFlashW2N;
    out.slot_out = read_dev(d.slot_out, slot_n, "slot_out");
    const std::vector<float> slot_ref(st.w2.slot_out.begin(),
                                      st.w2.slot_out.begin() + slot_n);
    df.w2 = f32_diff(out.slot_out, slot_ref);

    // Shared BF16 W2 outputs and gated active list.
    out.shared_out = read_dev(d.shared_out, size_t(M) * fc::kHidden,
                              "shared_out");
    const std::vector<float> shared_ref(st.shared_out.begin(),
                                        st.shared_out.begin() +
                                            size_t(M) * fc::kHidden);
    df.shared = f32_diff(out.shared_out, shared_ref);
    if (arm == kCombined) {
        const auto cnt = read_dev<uint32_t>(d.shared_count, 1u, "shared_count");
        out.shared_count = cnt[0];
        if (out.shared_count > fc::kSharedK) {
            df.shared_list = 0xFFFFFFFFu;
        } else {
            const auto list = read_dev(d.shared_list, size_t(out.shared_count),
                                       "shared_list");
            out.shared_list = list;
            if (out.shared_count != st.shared_list.size())
                df.shared_list = 0xFFFFFFFFu;
            else
                df.shared_list =
                    std::memcmp(list.data(), st.shared_list.data(),
                                size_t(out.shared_count) * sizeof(uint32_t)) == 0
                        ? 0u
                        : 1u;
        }
    }

    // Final residual output against canonical reference.
    out.layer_out = read_dev(d.layer_out, size_t(M) * fc::kHidden,
                             "layer_out");
    const uint32_t mixer_stride =
        dsa ? uint32_t(dsa::H) * uint32_t(dsa::D) : kGdpHeads * uint32_t(gdp::V);
    std::vector<float> final_ref(size_t(M) * fc::kHidden, 0.0f);
    fc::residual_add_reference(
        M, st.proj.data(), st.shared_out.data(), st.w2.slot_out.data(),
        fc::kTopK, mixer_ref_ptr, mixer_stride, mixer_stride, final_ref.data());
    df.final_out = f32_diff(out.layer_out, final_ref);
}

uint32_t ab_direct_diff(const ArmData& a, const ArmData& b, bool compare_mixer) {
    uint32_t d = sat_add_u32(f32_diff(a.proj, b.proj),
                             f32_diff(a.latent, b.latent));
    d = sat_add_u32(d, f32_diff(a.shared_in, b.shared_in));
    d = sat_add_u32(d, f32_diff(a.q, b.q));
    d = sat_add_u32(d, f32_diff(a.mid, b.mid));
    d = sat_add_u32(d, f32_diff(a.slot_out, b.slot_out));
    d = sat_add_u32(d, f32_diff(a.shared_out, b.shared_out));
    if (compare_mixer)
        d = sat_add_u32(d, f32_diff(a.mixer_out, b.mixer_out));
    if (!a.gdp_state.empty() || !b.gdp_state.empty()) {
        d = sat_add_u32(d, f32_diff(a.gdp_state, b.gdp_state));
        d = sat_add_u32(d, f32_diff(a.gdp_hist, b.gdp_hist));
    }
    return d;
}

bool run_parity_config(DeviceBuffers& d, const fc::QoMeta& meta,
                       const StageRef& st, const DsaRef* dref,
                       const GdpHost& gp, LayerType layer, uint32_t M,
                       uint32_t U, double s) {
    std::printf("PARITY_BEGIN layer=%s M=%u U=%u s=%.2f\n", layer_name(layer),
                M, U, s);
    ArmData da_data, db_data;
    ArmDiffs da{}, db{};
    poison_parity_outputs(d);
    setup_arm(d, meta, kBaseline, layer, gp);
    launch_layer_body(d, meta, layer, M, U, kBaseline, nullptr);
    HIP(hipDeviceSynchronize());
    capture_arm(d, st, dref, gp, layer, M, U, kBaseline, da, da_data);
    poison_parity_outputs(d);
    setup_arm(d, meta, kCombined, layer, gp);
    launch_layer_body(d, meta, layer, M, U, kCombined, nullptr);
    HIP(hipDeviceSynchronize());
    capture_arm(d, st, dref, gp, layer, M, U, kCombined, db, db_data);
    // DSA Arm A (legacy serial dot + glibc exp) and Arm B (Split-K DPP tree
    // + 1-ulp exp) differ numerically within 2e-5 at both M=4 and M=1, so the
    // mixer is compared through each arm's canonical reference instead.
    const bool compare_mixer = (layer == kGdpLayer);
    const uint32_t ab = ab_direct_diff(da_data, db_data, compare_mixer);
    for (int ai = 0; ai < 2; ++ai) {
        const ArmDiffs& x = ai == 0 ? da : db;
        const ArmData& xd = ai == 0 ? da_data : db_data;
        std::printf(
            "PARITY arm=%s layer=%s M=%u U=%u s=%.2f err=%u proj=%u prep=%u "
            "mixer=%u dsa_max=%.3e w1_mid=%u w1_masks=%u bridge=%u w2=%u "
            "shared=%u shared_list=%u gdp=%u gdp_state=%u final=%u "
            "bridge_masks=%zu verdict=%s\n",
            arm_name(ai == 0 ? kBaseline : kCombined), layer_name(layer), M, U,
            s, x.errs, x.proj, x.prep, x.mixer, x.dsa_max32, x.w1_mid,
            x.w1_masks, x.bridge, x.w2, x.shared, x.shared_list, x.gdp,
            x.gdp_state, x.final_out, xd.bridge_masks.size(),
            x.ok() ? "PASS" : "FAIL");
    }
    std::printf("PARITY_AB layer=%s M=%u U=%u s=%.2f diffs=%u compare_mixer=%d\n",
                layer_name(layer), M, U, s, ab, compare_mixer ? 1 : 0);
    return da.ok() && db.ok() && ab == 0u;
}

// ---------------------------------------------------------------------------
// A32 canonical M1==M4 + GPU M1/M4 split-K parity probe.
// ---------------------------------------------------------------------------
bool run_a32_probe(DeviceBuffers& d) {
    using namespace dsa;
    std::vector<float> q(size_t(N) * D, 0.0f);
    std::vector<F16> kv(9u);
    fixture(q, kv);
    HIP(hipMemcpy(d.a32_kv, kv.data(), kv.size() * sizeof(F16),
                  hipMemcpyHostToDevice));
    HIP(hipDeviceSynchronize());
    bool all_ok = true;
    for (bool dense : {false, true}) {
        const fc::A32Schedule sch{dense};
        std::vector<float> m1;
        for (int t = 0; t < M; ++t) {
            const auto row = sch.m1(
                std::span<const float>(q.data() + t * H * D, H * D),
                std::span<const F16>(kv.data(), fc::A32Schedule::past + t + 1));
            m1.insert(m1.end(), row.begin(), row.end());
        }
        const auto m1s = sch.m1_splitk(q, kv);
        const auto m4 = sch.m4(q, kv);
        const uint32_t m14 = fc::diff_bits(m1.data(), m4.data(), m4.size());
        const uint32_t m1s_diffs =
            fc::diff_bits(m1s.data(), m4.data(), m4.size());

        // Fixed rank split bounds from the M=4 union plans.
        int cuts_r[3][4] = {};
        bool ranks_ok = true;
        for (int r = 0; r < 3; ++r) {
            const auto lists = sch.lists(r);
            Plan plan;
            std::vector<int> cuts;
            if (make_union(lists, int(fc::A32Schedule::past), int(kv.size()),
                           plan) != dsa::ok ||
                !split_bounds(plan, fc::A32Schedule::splits, cuts)) {
                ranks_ok = false;
                break;
            }
            const auto b = sch.bounds(r);
            for (int si = 0; si <= fc::A32Schedule::splits; ++si) {
                if (cuts[si] != b[si] - b[0]) ranks_ok = false;
                if (si < 4) cuts_r[r][si] = cuts[si];
            }
            if (plan.empty()) ranks_ok = false;
        }

        // GPU M=4 Split-K path.
        poison_parity_outputs(d);
        HIP(hipMemcpy(d.dsa_q, q.data(), q.size() * sizeof(float),
                      hipMemcpyHostToDevice));
        HIP(hipMemset(d.errs, 0, kErrWordCount * sizeof(uint32_t)));
        unsigned* err = reinterpret_cast<unsigned*>(d.errs + kErrA32);
        for (int r = 0; r < 3 && ranks_ok; ++r) {
            const auto lists = sch.lists(r);
            Plan plan;
            if (make_union(lists, int(fc::A32Schedule::past), int(kv.size()),
                           plan) != dsa::ok ||
                plan.empty()) {
                ranks_ok = false;
                break;
            }
            HIP(hipMemcpy(d.dsa_entries, plan.data(),
                          plan.size() * sizeof(Entry), hipMemcpyHostToDevice));
            int32_t cb[4] = {0, 0, 0, 0};
            for (size_t i = 0; i < 4u; ++i) cb[i] = int32_t(cuts_r[r][i]);
            HIP(hipMemcpy(d.dsa_bounds, cb, sizeof(cb), hipMemcpyHostToDevice));
            HIP(hipDeviceSynchronize());
            HIP(gfx::launch_dsa_splitk_attn(
                d.dsa_q, d.a32_kv, 9, d.dsa_entries, int(plan.size()),
                int(fc::A32Schedule::past),
                reinterpret_cast<const int*>(d.dsa_bounds),
                int(fc::A32Schedule::splits), d.dsa_split,
                reinterpret_cast<int*>(d.dsa_counts), err));
            HIP(gfx::launch_dsa_splitk_merge(
                d.dsa_split, int(fc::A32Schedule::splits),
                reinterpret_cast<const int*>(d.dsa_counts),
                d.dsa_ranks + r * N, nullptr, err));
            HIP(hipDeviceSynchronize());
        }
        if (ranks_ok) {
            HIP(gfx::launch_dsa_cp3_merge(d.dsa_ranks, d.dsa_merged, d.dsa_out,
                                          err));
            HIP(hipDeviceSynchronize());
        }
        const auto errs_m4 = read_dev(d.errs, kErrWordCount, "a32_errs_m4");
        uint32_t any_err = 0u;
        for (uint32_t e : errs_m4) any_err |= e;
        const auto gpu_m4 = read_dev(d.dsa_out, size_t(N) * D, "a32_gpu_m4");
        const uint32_t gpu_m4_diffs = f32_diff(gpu_m4, m4);

        // GPU M=1 Split-K path: per token, per-rank fixed split plans/cuts,
        // then the M=1 CP3 rank merge.
        poison_parity_outputs(d);
        HIP(hipMemcpy(d.dsa_q, q.data(), q.size() * sizeof(float),
                      hipMemcpyHostToDevice));
        HIP(hipMemset(d.errs, 0, kErrWordCount * sizeof(uint32_t)));
        bool m1_ranks_ok = ranks_ok;
        for (int t = 0; t < M && m1_ranks_ok; ++t) {
            for (int r = 0; r < 3; ++r) {
                Plan plan;
                std::vector<int> cuts;
                sch.m1_splitk_plan(r, t, int(kv.size()), plan, cuts);
                if (plan.empty() ||
                    !fc::dsa_m1_plan_valid(plan, int(kv.size()),
                                           fc::A32Schedule::past + t)) {
                    m1_ranks_ok = false;
                    break;
                }
                HIP(hipMemcpy(d.dsa_entries, plan.data(),
                              plan.size() * sizeof(Entry),
                              hipMemcpyHostToDevice));
                int32_t cb[4] = {int32_t(cuts[0]), int32_t(cuts[1]),
                                 int32_t(cuts[2]), int32_t(cuts[3])};
                HIP(hipMemcpy(d.dsa_bounds, cb, sizeof(cb),
                              hipMemcpyHostToDevice));
                HIP(hipDeviceSynchronize());
                HIP(gfx::launch_dsa_m1_splitk_attn(
                    d.dsa_q + t * H * D, d.a32_kv, 9, d.dsa_entries,
                    int(plan.size()), int(fc::A32Schedule::past) + t,
                    reinterpret_cast<const int*>(d.dsa_bounds),
                    int(fc::A32Schedule::splits), d.dsa_split,
                    reinterpret_cast<int*>(d.dsa_counts), err));
                HIP(gfx::launch_dsa_m1_splitk_merge(
                    d.dsa_split, int(fc::A32Schedule::splits),
                    reinterpret_cast<const int*>(d.dsa_counts),
                    d.dsa_ranks + r * H, nullptr, err));
                HIP(hipDeviceSynchronize());
            }
            if (m1_ranks_ok) {
                HIP(gfx::launch_dsa_m1_cp3_merge(
                    d.dsa_ranks, d.dsa_merged, d.dsa_out + t * H * D, err));
                HIP(hipDeviceSynchronize());
            }
        }
        const auto errs_m1 = read_dev(d.errs, kErrWordCount, "a32_errs_m1");
        for (uint32_t e : errs_m1) any_err |= e;
        const auto gpu_m1 = read_dev(d.dsa_out, size_t(N) * D, "a32_gpu_m1");
        const uint32_t gpu_m1_diffs = f32_diff(gpu_m1, m4);
        const bool one_ok = ranks_ok && m1_ranks_ok && any_err == 0u &&
                            m14 == 0u && m1s_diffs == 0u &&
                            gpu_m4_diffs == 0u && gpu_m1_diffs == 0u;
        if (!one_ok) all_ok = false;
        std::printf(
            "A32 dense=%d M1_M4_diffs=%u GPU_M4_diffs=%u err=0x%x "
            "verdict=%s M1SplitK_M4_diffs=%u GPU_M1_diffs=%u\n",
            dense ? 1 : 0, m14, gpu_m4_diffs, any_err,
            one_ok ? "PASS" : "FAIL", m1s_diffs, gpu_m1_diffs);
    }
    return all_ok;
}

// ---------------------------------------------------------------------------
// Timing / config results.
// ---------------------------------------------------------------------------
struct ConfigResult {
    LayerType layer = kDsaLayer;
    uint32_t M = 0u;
    uint32_t U = 0u;
    double s = 0.0;
    double a_ms = 0.0;
    double b_ms = 0.0;
    std::array<double, kStageCount> a_stage{};
    std::array<double, kStageCount> b_stage{};
};

double timed_arm(DeviceBuffers& d, const fc::QoMeta& meta, const GdpHost& gp,
                 LayerType layer, uint32_t M, uint32_t U, Arm arm,
                 uint32_t flush_mb, uint32_t reps, bool record,
                 hipEvent_t start, hipEvent_t stop) {
    double last = 0.0;
    for (uint32_t r = 0u; r < reps; ++r) {
        setup_arm(d, meta, arm, layer, gp);
        flush_and_sync(d, flush_mb);
        if (record) HIP(hipEventRecord(start, nullptr));
        launch_layer_body(d, meta, layer, M, U, arm, nullptr);
        if (record) {
            HIP(hipEventRecord(stop, nullptr));
            HIP(hipEventSynchronize(stop));
            float ms = 0.0f;
            HIP(hipEventElapsedTime(&ms, start, stop));
            last = double(ms);
        } else {
            HIP(hipDeviceSynchronize());
        }
        const auto errs = read_dev(d.errs, kErrWordCount, "timed_errs");
        for (uint32_t e : errs)
            if (e != 0u) {
                std::fprintf(stderr, "BENCH_TIMED_ERR layer=%s M=%u U=%u arm=%s e=0x%x\n",
                             layer_name(layer), M, U, arm_name(arm), e);
                std::exit(1);
            }
    }
    return last;
}

std::array<double, kStageCount> breakdown_arm(
    DeviceBuffers& d, const fc::QoMeta& meta, const GdpHost& gp,
    LayerType layer, uint32_t M, uint32_t U, Arm arm, uint32_t flush_mb) {
    StageMarks marks{};
    for (hipEvent_t& e : marks) HIP(hipEventCreate(&e));
    setup_arm(d, meta, arm, layer, gp);
    flush_and_sync(d, flush_mb);
    launch_layer_body(d, meta, layer, M, U, arm, &marks);
    HIP(hipEventSynchronize(marks[8]));
    std::array<double, kStageCount> stage{};
    for (uint32_t i = 0u; i < kStageCount; ++i) {
        float ms = 0.0f;
        HIP(hipEventElapsedTime(&ms, marks[i], marks[i + 1u]));
        stage[i] = double(ms);
    }
    for (hipEvent_t& e : marks) (void)hipEventDestroy(e);
    const auto errs = read_dev(d.errs, kErrWordCount, "breakdown_errs");
    for (uint32_t e : errs)
        if (e != 0u) {
            std::fprintf(stderr, "BENCH_BREAKDOWN_ERR e=0x%x\n", e);
            std::exit(1);
        }
    return stage;
}

void print_stages(LayerType layer, uint32_t M, uint32_t U, double s, Arm arm,
                  const std::array<double, kStageCount>& st) {
    std::printf(
        "STAGES layer=%s M=%u U=%u s=%.2f arm=%s proj_ms=%.5f prep_ms=%.5f "
        "mixer_ms=%.5f w1_ms=%.5f bridge_ms=%.5f w2_ms=%.5f shared_w2_ms=%.5f "
        "residual_ms=%.5f\n",
        layer_name(layer), M, U, s, arm_name(arm), st[0], st[1], st[2], st[3],
        st[4], st[5], st[6], st[7]);
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    int device = 0;
    int count = 0;
    HIP(hipGetDeviceCount(&count));
    require(count > 0, "no HIP device");
    HIP(hipGetDevice(&device));
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, device));
    if (std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0 || prop.warpSize != 32 ||
        prop.maxThreadsPerBlock < 1024) {
        std::fprintf(stderr, "BENCH_ARCH_FAIL arch=%s warp=%d maxThreads=%d\n",
                     prop.gcnArchName, prop.warpSize, prop.maxThreadsPerBlock);
        return 1;
    }
    std::printf(
        "BENCH_DEVICE arch=%s warp=%d reps=%u warmup=%u flush_mb=%u "
        "budget_gpu_mib=%.2f budget_host_bound_mib=%.2f budget_total_mib=%.2f\n",
        prop.gcnArchName, prop.warpSize, args.reps, args.warmup, args.flush_mb,
        double(fc::kGpuBytes) / double(fc::kMiB),
        double(fc::kHostBoundBytes) / double(fc::kMiB),
        double(fc::kGpuBytes + fc::kHostBoundBytes) / double(fc::kMiB));
    std::printf(
        "BENCH_BUDGET qo_slot=%llu w1=%llu w2=%llu shared_w2=%llu flush=%llu "
        "dsa=%llu gdp=%llu stage=%llu gpu_total=%llu host_bound=%llu "
        "total=%llu total_mib=%.2f limit_ok=%d\n",
        (unsigned long long)fc::kQoSlotBytes,
        (unsigned long long)fc::kW1ArenaBytes,
        (unsigned long long)fc::kW2ArenaBytes,
        (unsigned long long)fc::kSharedW2Bytes,
        (unsigned long long)fc::kFlushBytes,
        (unsigned long long)fc::kDsaTotalBytes,
        (unsigned long long)fc::kGdpTotalBytes,
        (unsigned long long)fc::kStageBytes,
        (unsigned long long)fc::kGpuBytes,
        (unsigned long long)fc::kHostBoundBytes,
        (unsigned long long)(fc::kGpuBytes + fc::kHostBoundBytes),
        double(fc::kGpuBytes + fc::kHostBoundBytes) / double(fc::kMiB),
        (fc::kGpuBytes + fc::kHostBoundBytes < 240ull * fc::kMiB) ? 1 : 0);

    DeviceBuffers d;
    d.alloc_all();
    const fc::QoMeta meta = fc::make_qo_meta();
    HIP(hipMemcpy(d.qo_inv, meta.inv, 256u, hipMemcpyHostToDevice));
    upload_static_weights(d);

    // Deterministic host fixtures.
    std::array<std::vector<float>, 2> hid;
    hid[0] = make_hidden_input(4u);
    hid[1] = make_hidden_input(1u);
    std::array<w1fused::CompactRouteTable, 2> w1_routes{};
    std::array<relu2w2::CompactRouteTable, 2> w2_routes{};
    uint32_t U_route = 0u;
    for (int mi = 0; mi < 2; ++mi) {
        const uint32_t M = mi == 0 ? 4u : 1u;
        require(fc::make_route_table(M, &w1_routes[mi], &w2_routes[mi],
                                     U_route) == 0u &&
                    U_route == 10u,
                "route table build");
    }
    std::vector<float> kv_dummy_q(size_t(dsa::N) * dsa::D, 0.0f);
    std::vector<dsa::F16> kv_host(fc::kDsaRows);
    dsa::fixture(kv_dummy_q, kv_host);
    HIP(hipMemcpy(d.dsa_kv, kv_host.data(), kv_host.size() * sizeof(dsa::F16),
                  hipMemcpyHostToDevice));

    GdpHost gp;
    HIP(hipMemcpy(d.gdp_cache, gp.cache.data(),
                  gp.cache.size() * sizeof(gdp::Row), hipMemcpyHostToDevice));
    HIP(hipMemcpy(d.gdp_raw, gp.batch.raw.data(),
                  gp.batch.raw.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP(hipMemcpy(d.gdp_norm, gp.batch.norm.data(),
                  gp.batch.norm.size() * sizeof(float), hipMemcpyHostToDevice));
    HIP(hipDeviceSynchronize());

    bool all_ok = true;
    if (!run_a32_probe(d)) bench_fail("A32 parity probe failed");

    std::array<std::array<std::unique_ptr<StageRef>, 3>, 2> stage_refs{};
    const double svals[3] = {0.85, 0.90, 0.95};
    auto s_index = [&](double s) -> int {
        for (int i = 0; i < 3; ++i)
            if (std::fabs(svals[i] - s) < 1e-12) return i;
        return 0;
    };
    auto get_stage_ref = [&](uint32_t M, double s) -> StageRef& {
        const int mi = (M == 4u) ? 0 : 1;
        const int si = s_index(s);
        if (!stage_refs[mi][si]) {
            stage_refs[mi][si] = std::make_unique<StageRef>();
            build_stage_ref(M, s, w1_routes[mi], w2_routes[mi], U_route,
                            hid[mi], *stage_refs[mi][si]);
        }
        return *stage_refs[mi][si];
    };

    std::vector<ConfigResult> results;
    hipEvent_t ev_start{}, ev_stop{};
    HIP(hipEventCreate(&ev_start));
    HIP(hipEventCreate(&ev_stop));

    int loaded_s = -1;
    int loaded_m = -1;
    auto ensure_config_gpu = [&](uint32_t M, double s, const StageRef& st,
                                 const DsaRef* dref) {
        const int mi = (M == 4u) ? 0 : 1;
        if (loaded_m != mi) {
            upload_route_table(d, w1_routes[mi], w2_routes[mi]);
            HIP(hipMemcpy(d.hid, hid[mi].data(), hid[mi].size() * 4u,
                          hipMemcpyHostToDevice));
            loaded_m = mi;
        }
        const int si = s_index(s);
        if (loaded_s != si) {
            upload_w1_experts(d, s);
            loaded_s = si;
        }
        HIP(hipMemcpy(d.keep_bits, st.keep_bits.data(),
                      st.keep_bits.size() * sizeof(uint32_t),
                      hipMemcpyHostToDevice));
        if (dref != nullptr) upload_dsa_plan(d, *dref);
        HIP(hipDeviceSynchronize());
    };

    auto run_config = [&](LayerType layer, uint32_t M, uint32_t U, double s,
                          const DsaRef* dref) {
        StageRef& st = get_stage_ref(M, s);
        ensure_config_gpu(M, s, st, dref);
        if (!run_parity_config(d, meta, st, dref, gp, layer, M, U, s))
            bench_fail("parity mismatch");
        // Warmup AB/BA, cold-flushed.
        for (uint32_t w = 0u; w < args.warmup; ++w) {
            for (uint32_t j = 0u; j < 2u; ++j) {
                const Arm arm = ((j ^ (w & 1u)) == 0u) ? kBaseline : kCombined;
                (void)timed_arm(d, meta, gp, layer, M, U, arm, args.flush_mb, 1u,
                                false, ev_start, ev_stop);
            }
        }
        std::vector<double> a_ms, b_ms;
        a_ms.reserve(args.reps);
        b_ms.reserve(args.reps);
        for (uint32_t r = 0u; r < args.reps; ++r) {
            const bool a_first = ((r & 1u) == 0u);
            for (uint32_t j = 0u; j < 2u; ++j) {
                const Arm arm = (j == 0u)
                                    ? (a_first ? kBaseline : kCombined)
                                    : (a_first ? kCombined : kBaseline);
                const double ms = timed_arm(d, meta, gp, layer, M, U, arm,
                                            args.flush_mb, 1u, true, ev_start,
                                            ev_stop);
                if (arm == kBaseline)
                    a_ms.push_back(ms);
                else
                    b_ms.push_back(ms);
            }
        }
        const double a_med = median_of(a_ms);
        const double b_med = median_of(b_ms);
        const auto [a_min_it, a_max_it] =
            std::minmax_element(a_ms.begin(), a_ms.end());
        const auto [b_min_it, b_max_it] =
            std::minmax_element(b_ms.begin(), b_ms.end());
        const double a_min = *a_min_it;
        const double a_max = *a_max_it;
        const double b_min = *b_min_it;
        const double b_max = *b_max_it;
        const auto a_stage =
            breakdown_arm(d, meta, gp, layer, M, U, kBaseline, args.flush_mb);
        const auto b_stage =
            breakdown_arm(d, meta, gp, layer, M, U, kCombined, args.flush_mb);
        ConfigResult cr{};
        cr.layer = layer;
        cr.M = M;
        cr.U = U;
        cr.s = s;
        cr.a_ms = a_med;
        cr.b_ms = b_med;
        cr.a_stage = a_stage;
        cr.b_stage = b_stage;
        results.push_back(cr);
        const double sp = b_med > 0.0 ? a_med / b_med : 0.0;
        std::printf(
            "RESULT layer=%s M=%u U=%u s=%.2f A_ms=%.5f B_ms=%.5f "
            "a_min=%.5f a_max=%.5f b_min=%.5f b_max=%.5f "
            "speedup=%.3fx A_stdstage=%.5f B_stdstage=%.5f\n",
            layer_name(layer), M, U, s, a_med, b_med,
            a_min, a_max, b_min, b_max, sp,
            [&]() {
                double z = 0.0;
                for (double x : a_stage) z += x;
                return z;
            }(),
            [&]() {
                double z = 0.0;
                for (double x : b_stage) z += x;
                return z;
            }());
        print_stages(layer, M, U, s, kBaseline, a_stage);
        print_stages(layer, M, U, s, kCombined, b_stage);
        std::fflush(stdout);
    };

    // Fixed per-U DSA references (host only; one U at a time to bound host RAM).
    DsaRef dsa_ref_m1;

    // DSA layer, M=4, U=2048 then U=8192.
    for (uint32_t U : {2048u, 8192u}) {
        StageRef& qref_stage = get_stage_ref(4u, 0.85);
        DsaRef dsa_ref = build_dsa_ref_m4(U, qref_stage.q, kv_host);
        for (double s : svals) run_config(kDsaLayer, 4u, U, s, &dsa_ref);
    }
    // DSA layer, M=1 (U=2048; U=8192 is invalid for one token because the
    // verified per-token attention limit is K=2048).
    {
        StageRef& qref_stage = get_stage_ref(1u, 0.85);
        require(qref_stage.q.size() == size_t(dsa::H) * dsa::D,
                "DSA M1 q shape");
        dsa_ref_m1 = build_dsa_ref_m1(qref_stage.q, kv_host);
        require(dsa_ref_m1.bounds.size() == size_t(kDsaSplits) + 1u &&
                    dsa_ref_m1.bounds.front() == 0 &&
                    dsa_ref_m1.bounds.back() == 2048,
                "DSA M1 deterministic split bounds");
        std::printf(
            "M1_SPLITK_REF U=2048 splits=%u b1=%d b5=%d b10=%d b20=%d "
            "hash=%016llx\n",
            kDsaSplits, dsa_ref_m1.bounds[1], dsa_ref_m1.bounds[5],
            dsa_ref_m1.bounds[10], dsa_ref_m1.bounds[20],
            (unsigned long long)fc::fnv64(
                dsa_ref_m1.h_out.data(),
                dsa_ref_m1.h_out.size() * sizeof(float)));
        for (double s : svals) run_config(kDsaLayer, 1u, 2048u, s, &dsa_ref_m1);
        std::printf(
            "SKIP layer=dsa M=1 U=8192 reason=per_token_limit_K2048 "
            "verified_M1_range=1..2048\n");
    }
    // Release DSA host references before GDP-only phases.
    dsa_ref_m1 = DsaRef{};

    // GDP layer, M=4 and M=1. GDP has no DSA U dimension (label U=0).
    for (uint32_t M : {4u, 1u})
        for (double s : svals) run_config(kGdpLayer, M, 0u, s, nullptr);

    HIP(hipEventDestroy(ev_start));
    HIP(hipEventDestroy(ev_stop));

    // Honest 40-layer single-rank projected sum: 12 DSA + 28 GDP.
    std::printf(
        "ROUND_PROJECTION label=\"[40-layer single-rank layer sum; excludes "
        "RDMA collectives & LM head]\" formula=\"12*DSA_layer + 28*GDP_layer\"\n");
    for (const ConfigResult& dsa : results) {
        if (dsa.layer != kDsaLayer) continue;
        const ConfigResult* gdp = nullptr;
        for (const ConfigResult& g : results)
            if (g.layer == kGdpLayer && g.M == dsa.M &&
                std::fabs(g.s - dsa.s) < 1e-12) {
                gdp = &g;
                break;
            }
        if (gdp == nullptr) continue;
        const double a_sum = 12.0 * dsa.a_ms + 28.0 * gdp->a_ms;
        const double b_sum = 12.0 * dsa.b_ms + 28.0 * gdp->b_ms;
        std::printf(
            "ROUND_PROJECTION M=%u U=%u s=%.2f DSA_A_ms=%.5f DSA_B_ms=%.5f "
            "GDP_A_ms=%.5f GDP_B_ms=%.5f round_A_ms=%.5f round_B_ms=%.5f "
            "speedup=%.3fx\n",
            dsa.M, dsa.U, dsa.s, dsa.a_ms, dsa.b_ms, gdp->a_ms, gdp->b_ms,
            a_sum, b_sum, b_sum > 0.0 ? a_sum / b_sum : 0.0);
    }
    std::printf("BENCH_VERDICT %s budget_total_mib=%.2f\n",
                all_ok ? "PASS" : "FAIL",
                double(fc::kGpuBytes + fc::kHostBoundBytes) / double(fc::kMiB));
    return all_ok ? 0 : 1;
}
