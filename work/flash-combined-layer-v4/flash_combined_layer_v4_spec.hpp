#pragma once
// LD-DEC14 v4: canonical host contract, fixture generators, bridge reference,
// projected-layer reference, A32 schedule alignment, M=1 Split-K DSA host
// contract, W1 v2 parity oracle, and explicit memory budget.
//
// Device code includes this header only for the deterministic fixture hashes,
// residual arithmetic, and constants. Host reference routines use the verified
// upstream spec headers verbatim.

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "bf12_csr/bf12_csr_spec.hpp"
#include "bf16_relu2_w2_v2/bf16_relu2_w2_v2_spec.hpp"
#include "dsa_m4_splitk/dsa_m4_splitk_spec.hpp"
#include "gdp_m4/gdp_m4_spec.hpp"
#include "relu2_w2_v3/relu2_w2_v3_spec.hpp"
#include "w1_relu2_fused/w1_relu2_fused_spec.hpp"
#include "w1_relu2_fused_v2/w1_relu2_fused_v2_spec.hpp"

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define FC_HD __host__ __device__ __forceinline__
#else
#define FC_HD inline
#endif

namespace flash_combined {

// W1 v1 and v2 route tables are ABI-identical (same 7 B payload + 1 B pad);
// the shared device route buffer is bitwise the same for both kernels.
static_assert(sizeof(w1fused::CompactRouteEntry) ==
                  sizeof(w1fused_v2::CompactRouteEntry),
              "W1 v1/v2 route entry size");
static_assert(sizeof(w1fused::CompactRouteTable) ==
                  sizeof(w1fused_v2::CompactRouteTable),
              "W1 v1/v2 route table size");
static_assert(alignof(w1fused::CompactRouteEntry) ==
                  alignof(w1fused_v2::CompactRouteEntry),
              "W1 v1/v2 route entry align");
static_assert(alignof(w1fused::CompactRouteTable) ==
                  alignof(w1fused_v2::CompactRouteTable),
              "W1 v1/v2 route table align");
static_assert(offsetof(w1fused::CompactRouteEntry, expert_id) ==
                  offsetof(w1fused_v2::CompactRouteEntry, expert_id),
              "W1 v1/v2 expert_id offset");
static_assert(offsetof(w1fused::CompactRouteEntry, token_mask) ==
                  offsetof(w1fused_v2::CompactRouteEntry, token_mask),
              "W1 v1/v2 token_mask offset");
static_assert(offsetof(w1fused::CompactRouteEntry, slot_indices) ==
                  offsetof(w1fused_v2::CompactRouteEntry, slot_indices),
              "W1 v1/v2 slot_indices offset");
static_assert(offsetof(w1fused::CompactRouteEntry, reserved) ==
                  offsetof(w1fused_v2::CompactRouteEntry, reserved),
              "W1 v1/v2 reserved offset");

// ---------------------------------------------------------------------------
// Real TP3 rank-0/1 geometry and explicit device/host budget.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kHidden = 5632u;
inline constexpr uint32_t kQoN = 5632u;
inline constexpr uint32_t kQoK = 5632u;
inline constexpr uint32_t kExpertUnion = 10u;  // selected top-10 experts, C=M
inline constexpr uint32_t kTopK = 10u;
inline constexpr uint32_t kSharedN = w2v2::kN;                 // 5632
inline constexpr uint32_t kSharedK = w2v2::kSharedShardK[0];   // 2432
inline constexpr uint32_t kSharedSplits = w2v2::kSplits;       // 16
inline constexpr uint32_t kDsaRows = dsa::M * dsa::K + dsa::M; // 8196
inline constexpr uint32_t kDsaPast = dsa::M * dsa::K;           // 8192
inline constexpr uint32_t kDsaSplits = 20u;
inline constexpr uint32_t kGdpHeads = 14u;                     // TP3 rank 0
inline constexpr uint32_t kMaxWindowTokens = 4u;
inline constexpr uint32_t kMaxSlotRows = kMaxWindowTokens * kTopK;
inline constexpr uint32_t kMaxFlushMb = 64u;
inline constexpr uint32_t kMiB = 1024u * 1024u;

// BF12+CSR Q/O fixture: one deterministic outlier per row (nnz = N), so the
// packed container is also exercised on the full-size path.
inline constexpr uint32_t kQoNnz = kQoN;
inline constexpr uint64_t kQoRawBytes =
    uint64_t(kQoN) * uint64_t(kQoK) * 2ull;
inline constexpr uint64_t kQoKPad = 5632ull;  // round_up(5632, 256)
inline constexpr uint64_t fc_round_up_u64(uint64_t x, uint64_t a) {
    return ((x + a - 1ull) / a) * a;
}
inline constexpr uint64_t kQoRowPtrOff = bf12_csr::kHeaderBytes;
inline constexpr uint64_t kQoCsrOff =
    fc_round_up_u64(kQoRowPtrOff + (uint64_t(kQoN) + 1ull) * 4ull, 16ull);
inline constexpr uint64_t kQoSmOff =
    fc_round_up_u64(kQoCsrOff + uint64_t(kQoNnz) * 4ull, 128ull);
inline constexpr uint64_t kQoNibOff =
    kQoSmOff + uint64_t(kQoN) * kQoKPad;
inline constexpr uint64_t kQoPackedBytes =
    kQoNibOff + uint64_t(kQoN) * (kQoKPad / 2ull);
inline constexpr uint64_t kQoSlotBytes =
    kQoRawBytes > kQoPackedBytes ? kQoRawBytes : kQoPackedBytes;

inline constexpr uint64_t kW1ArenaBytes =
    uint64_t(kExpertUnion) * uint64_t(w1fused::kFlashW1ExpertBytes);
inline constexpr uint64_t kW2ArenaBytes =
    uint64_t(kExpertUnion) * uint64_t(relu2w2::kFlashW2BytesPerNeuronAvg *
                                      w1fused::kFlashW1Neurons);
// 2400 neurons x (1536/2 + 1536/32) = 1,958,400 B/expert on rank 0/1.
static_assert(w1fused::kFlashW1ExpertBytes == 1958400u, "rank0/1 W1 bytes");
static_assert(relu2w2::kFlashRankNeurons[0] *
                      (relu2w2::kFlashExpertLatent / 2u +
                       relu2w2::kFlashExpertLatent / 32u) ==
                  1958400u,
              "rank0/1 W2 bytes");
static_assert(kW2ArenaBytes == 19584000ull, "W2 arena bytes");
inline constexpr uint64_t kSharedW2Bytes =
    uint64_t(kSharedN) * uint64_t(kSharedK) * 2ull;

inline constexpr uint64_t kFlushBytes =
    uint64_t(kMaxFlushMb) * uint64_t(kMiB);

// DSA buffers. M=1 Split-K reuses these allocations: S*H <= S*N states,
// S <= S*M counts, H <= N merged states, and H*D <= N*D output floats.
inline constexpr uint64_t kDsaKvBytes =
    uint64_t(kDsaRows) * sizeof(dsa::F16);
inline constexpr uint64_t kDsaQBytes =
    uint64_t(dsa::N) * uint64_t(dsa::D) * 4ull;
inline constexpr uint64_t kDsaEntriesBytes =
    uint64_t(dsa::M * dsa::K) * sizeof(dsa::Entry);
inline constexpr uint64_t kDsaBoundsBytes = 32ull * 4ull;
inline constexpr uint64_t kDsaSplitBytes =
    uint64_t(kDsaSplits) * uint64_t(dsa::N) * sizeof(dsa::State);
inline constexpr uint64_t kDsaCountsBytes =
    uint64_t(kDsaSplits) * uint64_t(dsa::M) * sizeof(int);
inline constexpr uint64_t kDsaMergedBytes =
    uint64_t(dsa::N) * sizeof(dsa::State);
inline constexpr uint64_t kDsaOutBytes =
    uint64_t(dsa::N) * uint64_t(dsa::D) * 4ull;
inline constexpr uint64_t kDsaRanksBytes =
    3ull * uint64_t(dsa::N) * sizeof(dsa::State);
inline constexpr uint64_t kA32KvBytes =
    9ull * sizeof(dsa::F16);  // past=5, M=4
inline constexpr uint64_t kDsaTotalBytes =
    kDsaKvBytes + kDsaQBytes + kDsaEntriesBytes + kDsaBoundsBytes +
    kDsaSplitBytes + kDsaCountsBytes + kDsaMergedBytes + kDsaOutBytes +
    kDsaRanksBytes + kA32KvBytes + 4ull;

// GDP rank-0 buffers (only the buffers read/written by the recurrence kernels).
inline constexpr uint64_t kGdpStateBytes =
    (uint64_t(kGdpHeads) * gdp::V * gdp::K +
     uint64_t(kGdpHeads) * gdp::C * 3ull) *
    4ull;
inline constexpr uint64_t kGdpCacheBytes =
    uint64_t(gdp::M) * uint64_t(kGdpHeads) * sizeof(gdp::Row);
inline constexpr uint64_t kGdpRawBytes =
    uint64_t(gdp::M) * uint64_t(kGdpHeads) * uint64_t(gdp::C) * 4ull;
inline constexpr uint64_t kGdpNormBytes =
    uint64_t(kGdpHeads) * uint64_t(gdp::V) * 4ull;
inline constexpr uint64_t kGdpOutBytes =
    uint64_t(gdp::M) * uint64_t(kGdpHeads) * uint64_t(gdp::V) * 4ull;
inline constexpr uint64_t kGdpTotalBytes =
    kGdpStateBytes + kGdpCacheBytes + kGdpRawBytes + kGdpNormBytes +
    kGdpOutBytes;

// Stage activations, masks, and partials.
inline constexpr uint64_t kHidBytes =
    uint64_t(kMaxWindowTokens) * kHidden * 4ull;
inline constexpr uint64_t kProjBytes = kHidBytes;
inline constexpr uint64_t kLatentBytes =
    uint64_t(kMaxWindowTokens) * w1fused::kFlashW1Latent * 4ull;
inline constexpr uint64_t kSharedInBytes =
    uint64_t(kMaxWindowTokens) * kSharedK * 4ull;
inline constexpr uint64_t kMidBytes =
    uint64_t(kMaxSlotRows) * w1fused::kFlashW1Neurons * 4ull;
inline constexpr uint64_t kW1MaskBytes =
    uint64_t(kExpertUnion) * w1fused::kFlashW1NeuronGroups * 4ull;
inline constexpr uint64_t kBridgeMasksBytes = kW1MaskBytes;
inline constexpr uint64_t kBridgeCountsBytes =
    uint64_t(kExpertUnion) * 32ull * 2ull;
inline constexpr uint64_t kBridgeGlistsBytes =
    uint64_t(kExpertUnion) * 32ull * w1fused::kFlashW1NeuronGroups;
inline constexpr uint64_t kSlotOutBytes =
    uint64_t(kMaxSlotRows) * relu2w2::kFlashExpertLatent * 4ull;
inline constexpr uint64_t kSharedPartialBytes =
    uint64_t(kSharedSplits) * uint64_t(kMaxWindowTokens) *
    uint64_t(kSharedN) * 4ull;
inline constexpr uint64_t kSharedOutBytes = kHidBytes;
inline constexpr uint64_t kLayerOutBytes = kHidBytes;
inline constexpr uint64_t kKeepBitsBytes =
    uint64_t(kMaxWindowTokens) * ((kSharedK + 31u) / 32u) * 4ull;
inline constexpr uint64_t kSharedForceBytes =
    uint64_t((kSharedK + 31u) / 32u) * 4ull;
inline constexpr uint64_t kV3ForceBytes =
    uint64_t(kExpertUnion) * w1fused::kFlashW1NeuronGroups * 4ull;
inline constexpr uint64_t kV3SafeBytes =
    uint64_t(kExpertUnion) * w1fused::kFlashW1NeuronGroups * 32ull;
inline constexpr uint64_t kStageBytes =
    kHidBytes + kProjBytes + kLatentBytes + kSharedInBytes + kMidBytes +
    2ull * kW1MaskBytes + kBridgeMasksBytes + kBridgeCountsBytes +
    kBridgeGlistsBytes + kSlotOutBytes + kSharedPartialBytes +
    kSharedOutBytes + kLayerOutBytes + kKeepBitsBytes + kSharedForceBytes +
    kV3ForceBytes + kV3SafeBytes + (uint64_t(kSharedK) * 4ull + 4ull) +
    2ull * 320ull + 256ull + 16ull * 4ull + 4096ull;
inline constexpr uint64_t kGpuBytes =
    kQoSlotBytes + kW1ArenaBytes + kW2ArenaBytes + kSharedW2Bytes +
    kFlushBytes + kDsaTotalBytes + kGdpTotalBytes + kStageBytes;
// Conservative live host bound: KV/reference scratch, one expert scratch,
// W1/W2 host tables, DSA emulator split states, GDP batch/base, shared partials.
inline constexpr uint64_t kHostBoundBytes = 32ull * uint64_t(kMiB);

struct MemoryBudget {
    uint64_t qo_slot = kQoSlotBytes;
    uint64_t w1_arena = kW1ArenaBytes;
    uint64_t w2_arena = kW2ArenaBytes;
    uint64_t shared_w2 = kSharedW2Bytes;
    uint64_t flush = kFlushBytes;
    uint64_t dsa = kDsaTotalBytes;
    uint64_t gdp = kGdpTotalBytes;
    uint64_t stage = kStageBytes;
    uint64_t gpu = kGpuBytes;
    uint64_t host = kHostBoundBytes;
    uint64_t total = kGpuBytes + kHostBoundBytes;
    double total_mib() const { return double(total) / double(kMiB); }
};

inline constexpr MemoryBudget memory_budget() { return MemoryBudget{}; }
static_assert(kGpuBytes + kHostBoundBytes < 240ull * kMiB,
              "peak explicit GPU + host budget must remain under 240 MiB");
static_assert(kGpuBytes + kHostBoundBytes < 256ull * kMiB,
              "peak explicit GPU + host budget must remain under 256 MiB");

// ---------------------------------------------------------------------------
// Strict scalar helpers shared by reference and device residual add.
// ---------------------------------------------------------------------------
FC_HD uint32_t fc_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
FC_HD float fc_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return bf12_csr::strict_f32_add(a, b);
#else
    volatile float r = a + b;
    return r;
#endif
}

FC_HD uint32_t mix32(uint32_t i) {
    i ^= i >> 16;
    i *= 0x7feb352du;
    i ^= i >> 15;
    i *= 0x846ca68bu;
    return i ^ (i >> 16);
}

FC_HD uint64_t sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

// ---------------------------------------------------------------------------
// BF12+CSR full-layer Q/O fixture: 15 common positive exponents + one
// deterministic outlier per row at exponent 130. Raw and packed arms therefore
// use bit-identical BF16 weights while exercising LUT + CSR decode.
// ---------------------------------------------------------------------------
FC_HD uint32_t qo_outlier_col(uint32_t n) {
    return (n * 37u) % kQoK;
}

FC_HD uint16_t qo_bf16_bits(uint32_t n, uint32_t k) {
    const uint32_t h = mix32(n * kQoK + k + 0x51ED270Bu);
    const uint32_t exp = (k == qo_outlier_col(n)) ? 130u : (110u + (h % 15u));
    const uint32_t mant = (h >> 8u) & 0x7Fu;
    return static_cast<uint16_t>((exp << 7u) | mant);
}

struct QoMeta {
    bf12_csr::Layout layout{};
    uint32_t nnz = 0u;
    uint8_t lut[16] = {};
    uint8_t inv[256] = {};
    std::vector<uint8_t> prefix;  // header + row_ptr + pad + csr, length sm_off
    std::vector<uint32_t> row_ptr;
    std::vector<uint32_t> csr;
};

inline QoMeta make_qo_meta() {
    QoMeta meta{};
    std::array<uint64_t, 256> hist{};
    for (uint32_t n = 0u; n < kQoN; ++n) {
        for (uint32_t k = 0u; k < kQoK; ++k) {
            const uint16_t v = qo_bf16_bits(n, k);
            ++hist[(v >> 7u) & 0xFFu];
        }
    }
    std::array<int, 256> order{};
    for (int i = 0; i < 256; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (hist[a] != hist[b]) return hist[a] > hist[b];
        return a < b;
    });
    for (auto& x : meta.inv) x = 15;
    for (int c = 0; c < 15; ++c) {
        meta.lut[c] = static_cast<uint8_t>(order[c]);
        meta.inv[order[c]] = static_cast<uint8_t>(c);
    }
    meta.lut[15] = 0u;
    if (meta.inv[130] != 15) throw std::logic_error("QO outlier exponent in LUT");
    meta.nnz = kQoNnz;
    if (!bf12_csr::layout_for(kQoN, kQoK, meta.nnz, meta.layout)) {
        throw std::logic_error("QO BF12 layout");
    }
    meta.prefix.assign(size_t(meta.layout.sm_off), 0u);
    bf12_csr::put32(meta.prefix.data() + 0, bf12_csr::kMagic);
    bf12_csr::put16(meta.prefix.data() + 4, bf12_csr::kVersion);
    bf12_csr::put16(meta.prefix.data() + 6, 0u);
    bf12_csr::put32(meta.prefix.data() + 8, kQoN);
    bf12_csr::put32(meta.prefix.data() + 12, kQoK);
    bf12_csr::put32(meta.prefix.data() + 16, meta.layout.k_pad);
    bf12_csr::put32(meta.prefix.data() + 20, meta.nnz);
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t packed =
            uint32_t(meta.lut[4u * q]) | (uint32_t(meta.lut[4u * q + 1u]) << 8u) |
            (uint32_t(meta.lut[4u * q + 2u]) << 16u) |
            (uint32_t(meta.lut[4u * q + 3u]) << 24u);
        bf12_csr::put32(meta.prefix.data() + 24u + 4u * q, packed);
    }
    bf12_csr::put32(meta.prefix.data() + 40, meta.layout.row_ptr_off);
    bf12_csr::put32(meta.prefix.data() + 44, meta.layout.csr_off);
    bf12_csr::put32(meta.prefix.data() + 48, meta.layout.sm_off);
    bf12_csr::put32(meta.prefix.data() + 52, meta.layout.nib_off);
    bf12_csr::put64(meta.prefix.data() + 56, meta.layout.total_bytes);
    meta.row_ptr.resize(size_t(kQoN) + 1u);
    for (uint32_t r = 0u; r <= kQoN; ++r) meta.row_ptr[r] = r;
    meta.csr.resize(meta.nnz);
    for (uint32_t r = 0u; r < kQoN; ++r) {
        const uint32_t col = qo_outlier_col(r);
        meta.csr[r] = (uint32_t(qo_bf16_bits(r, col)) << 16u) | col;
    }
    for (uint32_t r = 0u; r <= kQoN; ++r) {
        bf12_csr::put32(meta.prefix.data() + meta.layout.row_ptr_off + 4u * r,
                        meta.row_ptr[r]);
    }
    for (uint32_t i = 0u; i < meta.nnz; ++i) {
        bf12_csr::put32(meta.prefix.data() + meta.layout.csr_off + 4u * i,
                        meta.csr[i]);
    }
    return meta;
}

template <uint32_t MaxT>
inline void qo_projection_reference(const float* x, float* y, uint32_t T) {
    if (!x || !y || T == 0u || T > MaxT) throw std::invalid_argument("QO shape");
    for (uint32_t n = 0u; n < kQoN; ++n) {
        float lanes[MaxT][32] = {};
        for (uint32_t base = 0u; base < kQoK; base += 32u) {
            for (uint32_t l = 0u; l < 32u; ++l) {
                const uint16_t wu = qo_bf16_bits(n, base + l);
                if (!bf12_csr::is_finite_bf16(wu)) throw std::domain_error("QO weight");
                const float wf = bf12_csr::bf16_to_f32(wu);
                for (uint32_t t = 0u; t < T; ++t) {
                    lanes[t][l] = bf12_csr::strict_f32_fma(
                        wf, x[size_t(t) * kQoK + base + l], lanes[t][l]);
                }
            }
        }
        for (uint32_t t = 0u; t < T; ++t) {
            y[size_t(t) * kQoN + n] = bf12_csr::tree_reduce32(lanes[t]);
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic Q/O activation input (positive finite).
// ---------------------------------------------------------------------------
inline std::vector<float> make_qo_input(uint32_t T) {
    std::vector<float> h(size_t(T) * kQoK);
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t k = 0u; k < kQoK; ++k) {
            const uint32_t hh = mix32(t * kQoK + k + 0x1234ABCDu);
            h[size_t(t) * kQoK + k] =
                0.00020f + float(hh & 255u) * (0.00020f / 255.0f);
        }
    }
    return h;
}

// ---------------------------------------------------------------------------
// Shared BF16 squared-ReLU W2 fixture (column-major W_col[k, n]).
// ---------------------------------------------------------------------------
FC_HD uint16_t shared_bf16_bits(uint32_t k, uint32_t n) {
    const uint32_t h = mix32(k * kSharedN + n + 0x9E3779B9u);
    const uint32_t exp = 118u + (h % 5u);
    const uint32_t mant = (h >> 8u) & 0x7Fu;
    const uint32_t sign = (h >> 20u) & 1u;
    return static_cast<uint16_t>((sign << 15u) | (exp << 7u) | mant);
}

inline bool shared_bf16_bits_finite() {
    for (uint32_t n = 0u; n < kSharedN; ++n)
        for (uint32_t k = 0u; k < kSharedK; ++k)
            if (w2v2::is_nonfinite_bf16(shared_bf16_bits(k, n))) return false;
    return true;
}

template <uint32_t T, uint32_t S>
inline std::vector<float> shared_w2_reference(const float* x,
                                              const uint32_t* force_bits) {
    static_assert(T == 1u || T == 4u);
    static_assert(S == w2v2::kSplits);
    std::vector<float> partial(static_cast<size_t>(S) * T * kSharedN);
    const uint32_t len = w2v2::split_len(kSharedK, S);
    for (uint32_t s = 0u; s < S; ++s) {
        const uint32_t k0 = w2v2::split_begin(kSharedK, S, s);
        const uint32_t k1 = k0 + len;
        for (uint32_t n = 0u; n < kSharedN; ++n) {
            float acc[T] = {};
            for (uint32_t k = k0; k < k1; ++k) {
                const uint16_t w = shared_bf16_bits(k, n);
                if (w2v2::is_nonfinite_bf16(w)) throw std::domain_error("shared W2 weight");
                const float wf = w2v2::expand_bf16(w);
                for (uint32_t t = 0u; t < T; ++t) {
                    acc[t] = w2v2::w2v2_fma(wf, x[size_t(t) * kSharedK + k], acc[t]);
                }
            }
            for (uint32_t t = 0u; t < T; ++t) {
                partial[(size_t(s) * T + t) * kSharedN + n] = acc[t];
            }
        }
    }
    std::vector<float> y(static_cast<size_t>(T) * kSharedN);
    w2v2::reference_reduce_partials<T, S>(partial.data(), kSharedN, y.data());
    (void)force_bits;
    return y;
}

// ---------------------------------------------------------------------------
// W1 fixture (coalesced fused layout) and host oracle.
// ---------------------------------------------------------------------------
struct W1ExpertFixture {
    std::vector<uint8_t> nibbles;
    std::vector<uint8_t> scales;
};

inline W1ExpertFixture make_w1_expert(uint32_t eid, double s, uint64_t seed = 0xA17E5EEDull) {
    using namespace w1fused;
    W1ExpertFixture fx;
    fx.nibbles.assign(kFlashW1NibbleBytes, 0u);
    fx.scales.assign(kFlashW1ScaleBytes, 0u);
    const uint32_t zeros = static_cast<uint32_t>(std::llround(s * double(kFlashW1Neurons)));
    const uint32_t active_count = kFlashW1Neurons > zeros ? kFlashW1Neurons - zeros : 0u;
    uint32_t mult = uint32_t(sm64(seed ^ (uint64_t(eid) * 0x9E3779B97F4A7C15ull)) & 0x7FFFFFFFull) | 1u;
    while (gcd_u32(mult, kFlashW1Neurons) != 1u) mult += 2u;
    const uint32_t offset = uint32_t(sm64(seed + uint64_t(eid) * 0x100000001ull + 7u) %
                                     uint64_t(kFlashW1Neurons));
    for (uint32_t ng = 0u; ng < kFlashW1NeuronGroups; ++ng) {
        for (uint32_t b = 0u; b < kFlashW1Groups; ++b) {
            for (uint32_t lane = 0u; lane < kLanes; ++lane) {
                const uint32_t n = ng * kLanes + lane;
                const uint32_t rank = uint32_t((uint64_t(n) * mult + offset) %
                                               uint64_t(kFlashW1Neurons));
                const bool active = rank < active_count;
                const size_t tile = size_t(ng) * kFlashW1Groups + b;
                const uint64_t h = sm64(seed ^ (uint64_t(eid) << 40) ^
                                        (uint64_t(tile) * 32u + lane));
                uint8_t* dst = fx.nibbles.data() + (tile * 32u + lane) * 16u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const uint8_t m = uint8_t(1u + (sm64(h + j) % 7ull));
                    const uint8_t nib = uint8_t((active ? 0u : 8u) | m);
                    dst[j >> 1] = uint8_t(dst[j >> 1] | uint8_t(nib << ((j & 1u) * 4u)));
                }
                fx.scales[tile * 32u + lane] = uint8_t(116u + (sm64(h ^ 0x55ull) % 3u));
            }
        }
    }
    return fx;
}

struct W1Oracle {
    std::vector<float> mid;
    std::vector<uint32_t> active;
    std::vector<uint32_t> force;
    uint32_t err = 0u;
};

inline uint32_t make_route_table(
    uint32_t M, w1fused::CompactRouteTable* w1_table,
    relu2w2::CompactRouteTable* w2_table, uint32_t& U) {
    std::vector<int32_t> ids;
    if (M == 0u || M > kMaxWindowTokens) return w1fused::kErrInvalidDim;
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t sl = 0u; sl < kTopK; ++sl) ids.push_back(int32_t(sl));
    uint32_t u1 = 0u, u2 = 0u;
    const uint32_t e1 = w1fused::compact_route_table_impl(
        ids.data(), M, kTopK, kExpertUnion, w1_table, &u1);
    const uint32_t e2 = relu2w2::compact_route_table_impl(
        ids.data(), M, kTopK, kExpertUnion, w2_table, &u2);
    U = u1;
    return e1 | e2 | (u1 != u2 ? 1u : 0u);
}

inline W1Oracle w1_reference_config(
    uint32_t M, double s, const w1fused::CompactRouteTable& route, uint32_t U,
    const float* x, const uint32_t* force_static) {
    using namespace w1fused;
    W1Oracle o{};
    o.mid.assign(size_t(kMaxSlotRows) * kFlashW1Neurons, 0.0f);
    o.active.assign(size_t(U) * kFlashW1NeuronGroups, 0u);
    o.force.assign(size_t(U) * kFlashW1NeuronGroups, 0u);
    for (uint32_t eid = 0u; eid < kExpertUnion; ++eid) {
        const W1ExpertFixture fx = make_w1_expert(eid, s);
        bool used = false;
        for (uint32_t z = 0u; z < U; ++z) {
            const CompactRouteEntry& e = route.entries[z];
            if (e.expert_id != uint16_t(eid)) continue;
            used = true;
            o.err |= w1_entry_reference_host(
                fx.nibbles.data(), fx.scales.data(),
                force_static + size_t(eid) * kFlashW1NeuronGroups, x, e, M,
                kFlashW1Neurons, kFlashW1Latent, kTopK, kExpertUnion,
                o.mid.data(), o.active.data() + size_t(z) * kFlashW1NeuronGroups,
                o.force.data() + size_t(z) * kFlashW1NeuronGroups);
        }
        (void)used;
    }
    return o;
}

inline uint32_t make_route_table_v2(uint32_t M,
                                    w1fused_v2::CompactRouteTable* w1_table,
                                    uint32_t& U) {
    std::vector<int32_t> ids;
    if (M == 0u || M > kMaxWindowTokens) return w1fused_v2::kErrInvalidDim;
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t sl = 0u; sl < kTopK; ++sl) ids.push_back(int32_t(sl));
    return w1fused_v2::compact_route_table_impl(
        ids.data(), M, kTopK, kExpertUnion, w1_table, &U);
}

inline W1Oracle w1_v2_reference_config(
    uint32_t M, double s, const w1fused_v2::CompactRouteTable& route, uint32_t U,
    const float* x, const uint32_t* force_static) {
    W1Oracle o{};
    o.mid.assign(size_t(kMaxSlotRows) * w1fused_v2::kFlashW1Neurons, 0.0f);
    o.active.assign(size_t(U) * w1fused_v2::kFlashW1NeuronGroups, 0u);
    o.force.assign(size_t(U) * w1fused_v2::kFlashW1NeuronGroups, 0u);
    for (uint32_t eid = 0u; eid < kExpertUnion; ++eid) {
        const W1ExpertFixture fx = make_w1_expert(eid, s);
        for (uint32_t z = 0u; z < U; ++z) {
            const w1fused_v2::CompactRouteEntry& e = route.entries[z];
            if (e.expert_id != uint16_t(eid)) continue;
            o.err |= w1fused_v2::w1_entry_reference_host(
                fx.nibbles.data(), fx.scales.data(),
                force_static + size_t(eid) * w1fused_v2::kFlashW1NeuronGroups,
                x, e, M, w1fused_v2::kFlashW1Neurons,
                w1fused_v2::kFlashW1Latent, w1fused_v2::kTopK, kExpertUnion,
                o.mid.data(),
                o.active.data() + size_t(z) * w1fused_v2::kFlashW1NeuronGroups,
                o.force.data() + size_t(z) * w1fused_v2::kFlashW1NeuronGroups);
        }
    }
    return o;
}

// ---------------------------------------------------------------------------
// W2 v3 fixture + oracle + active-mask bridge reference.
// ---------------------------------------------------------------------------
struct W2V3Fixture {
    std::vector<uint8_t> nibbles;
    std::vector<uint8_t> scales;
    std::vector<uint32_t> force;
    std::vector<uint8_t> safe;
};

inline W2V3Fixture make_w2_v3_expert(uint32_t eid, uint64_t seed = 0xC0FFEE1234567890ull) {
    using namespace relu2w2;
    constexpr uint32_t N = kFlashExpertLatent;
    constexpr uint32_t K = kFlashRankNeurons[0];
    constexpr uint32_t G = K / kMxfp4Block;
    W2V3Fixture fx;
    std::vector<uint8_t> dense_scales(size_t(N) * G);
    std::vector<uint8_t> dense_nibbles(size_t(N) * G * 16u);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t g = 0u; g < G; ++g) {
            const uint64_t h = sm64(seed ^ (uint64_t(eid) << 32) ^
                                    (uint64_t(n) * G + g));
            dense_scales[size_t(n) * G + g] = uint8_t(120u + (h % 5u));
            uint8_t* blk = dense_nibbles.data() + (size_t(n) * G + g) * 16u;
            for (uint32_t q = 0u; q < 16u; ++q)
                blk[q] = uint8_t(sm64(h + 17u + q) & 0xFFu);
        }
    }
    fx.nibbles.resize(size_t(N) * (K / 2u));
    fx.scales.resize(size_t(N) * (K / 32u));
    fx.force.assign(G, 0u);
    fx.safe.assign(size_t(G) * 32u, 1u);
    const uint32_t perr = pack_w2_v3_layout(
        dense_scales.data(), dense_nibbles.data(), N, K, fx.nibbles.data(),
        fx.scales.data(), fx.force.data(), fx.safe.data());
    if (perr != 0u) throw std::runtime_error("pack_w2_v3_layout failed");
    return fx;
}

// Host simulation of the fused bridge: W1 active/force words seed the mask;
// W1 mid is scanned only for exponent underflow/nonfinite escalation against
// W2's precomputed safe_min_exp. Base semantics match
// relu2w2::build_entry_masks_lists_host for valid W1 outputs.
inline uint32_t bridge_entry_host(
    const float* mid, const uint32_t* w1_active, const uint32_t* w1_force,
    const relu2w2::CompactRouteEntry& e, uint32_t M, uint32_t Kmid,
    uint32_t top_k, uint32_t num_experts, const uint32_t* w2_force,
    const uint8_t* safe_min_exp, uint32_t* masks_out, uint16_t* counts_out,
    uint8_t* glists_out) {
    using namespace relu2w2;
    const uint32_t G = Kmid / kMxfp4Block;
    if (G == 0u || G > kMaxBlocks) return kErrInvalidDim;
    const uint32_t ent_err = route_entry_error(e, M, top_k, num_experts);
    if (ent_err != kErrNone) return ent_err;
    for (uint32_t g = 0u; g < G; ++g) masks_out[g] = 0u;
    if (e.expert_id == kNoExpert) {
        for (uint32_t j = 0u; j < 32u; ++j) counts_out[j] = 0u;
        for (size_t i = 0; i < size_t(32u) * G; ++i) glists_out[i] = 0u;
        return kErrNone;
    }
    uint32_t C, o0, o1, o2, o3;
    entry_active_rows(e, top_k, C, o0, o1, o2, o3);
    const uint32_t rows[4] = {o0, o1, o2, o3};
    uint32_t unsafe_mask = 0u;
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t word = w1_active[g] | w1_force[g] |
                        ((w2_force != nullptr) ? w2_force[g] : 0u);
        for (uint32_t j = 0u; j < 32u; ++j) {
            const uint32_t k = (g << 5u) + j;
            const uint32_t safe_field =
                (safe_min_exp != nullptr) ? uint32_t(safe_min_exp[g * 32u + j]) : 1u;
            bool act = ((word >> j) & 1u) != 0u;
            bool unsafe = false;
            for (uint32_t t = 0u; t < C; ++t) {
                const uint32_t bits = f32_to_bits(mid[size_t(rows[t]) * Kmid + k]);
                if (is_zero_bits(bits)) continue;
                act = true;
                const uint32_t exp_field = (bits >> 23u) & 0xFFu;
                if (exp_field == 0u || exp_field == 255u || exp_field < safe_field)
                    unsafe = true;
            }
            if (act) word |= (1u << j);
            if (unsafe) unsafe_mask |= (1u << j);
        }
        masks_out[g] = word;
    }
    if (unsafe_mask != 0u)
        for (uint32_t g = 0u; g < G; ++g) masks_out[g] |= unsafe_mask;
    for (uint32_t j = 0u; j < 32u; ++j) {
        uint32_t cnt = 0u;
        for (uint32_t g = 0u; g < G; ++g) {
            if (((masks_out[g] >> j) & 1u) != 0u) {
                glists_out[size_t(j) * G + cnt] = uint8_t(g);
                ++cnt;
            }
        }
        counts_out[j] = uint16_t(cnt);
    }
    return kErrNone;
}

struct W2V3Oracle {
    std::vector<float> slot_out;
    std::vector<uint32_t> masks;
    std::vector<uint16_t> counts;
    std::vector<uint8_t> glists;
    uint32_t err = 0u;
    uint32_t bridge_builder_mismatch = 0u;
};

inline W2V3Oracle w2_v3_reference_config(
    uint32_t M, const relu2w2::CompactRouteTable& route, uint32_t U,
    const float* mid, const uint32_t* w1_active, const uint32_t* w1_force) {
    using namespace relu2w2;
    constexpr uint32_t N = kFlashExpertLatent;
    constexpr uint32_t K = kFlashRankNeurons[0];
    constexpr uint32_t G = K / kMxfp4Block;
    W2V3Oracle o{};
    o.slot_out.assign(size_t(kMaxSlotRows) * N, 0.0f);
    o.masks.assign(size_t(U) * G, 0u);
    o.counts.assign(size_t(U) * 32u, 0u);
    o.glists.assign(size_t(U) * 32u * G, 0u);
    HostWeightTable wt;
    fill_host_weight_table(wt);
    for (uint32_t z = 0u; z < U; ++z) {
        const CompactRouteEntry& e = route.entries[z];
        const uint32_t eid = e.expert_id;
        if (eid == kNoExpert || eid >= kExpertUnion) continue;
        const W2V3Fixture fx = make_w2_v3_expert(eid);
        o.err |= run_w2_v3_packed_dense_entry_host(
            mid, fx.nibbles.data(), fx.scales.data(), e, M, N, K, kTopK,
            kExpertUnion, wt, o.slot_out.data());
        const uint32_t berr = bridge_entry_host(
            mid, w1_active + size_t(z) * w1fused::kFlashW1NeuronGroups,
            w1_force + size_t(z) * w1fused::kFlashW1NeuronGroups, e, M, K, kTopK,
            kExpertUnion, fx.force.data(), fx.safe.data(),
            o.masks.data() + size_t(z) * G, o.counts.data() + size_t(z) * 32u,
            o.glists.data() + size_t(z) * 32u * G);
        o.err |= berr;
        // Verify the bridge reference against the unfused v3 builder contract.
        std::vector<uint32_t> ref_masks(G, 0u);
        std::vector<uint16_t> ref_counts(32u, 0u);
        std::vector<uint8_t> ref_glists(size_t(32u) * G, 0u);
        const uint32_t rberr = build_entry_masks_lists_host(
            mid, e, M, K, kTopK, kExpertUnion, fx.force.data(), fx.safe.data(),
            ref_masks.data(), ref_counts.data(), ref_glists.data());
        o.err |= rberr;
        if (ref_masks !=
                std::vector<uint32_t>(o.masks.begin() + size_t(z) * G,
                                      o.masks.begin() + size_t(z + 1u) * G) ||
            ref_counts !=
                std::vector<uint16_t>(o.counts.begin() + size_t(z) * 32u,
                                      o.counts.begin() + size_t(z + 1u) * 32u) ||
            ref_glists !=
                std::vector<uint8_t>(o.glists.begin() + size_t(z) * 32u * G,
                                     o.glists.begin() + size_t(z + 1u) * 32u * G)) {
            ++o.bridge_builder_mismatch;
        }
    }
    return o;
}

// ---------------------------------------------------------------------------
// Final residual add reference (strict order shared with the device kernel).
// ---------------------------------------------------------------------------
inline void residual_add_reference(
    uint32_t T, const float* residual, const float* shared_out,
    const float* routed_slot, uint32_t top_k, const float* mixer_out,
    uint32_t mixer_stride, uint32_t mixer_mod, float* out) {
    for (uint32_t t = 0u; t < T; ++t) {
        for (uint32_t i = 0u; i < kHidden; ++i) {
            float acc = residual[size_t(t) * kHidden + i];
            float rsum = 0.0f;
            for (uint32_t sl = 0u; sl < top_k; ++sl) {
                rsum = fc_add(rsum, routed_slot[(size_t(t) * top_k + sl) *
                                                    relu2w2::kFlashExpertLatent +
                                                (i % relu2w2::kFlashExpertLatent)]);
            }
            acc = fc_add(acc, shared_out[size_t(t) * kHidden + i]);
            acc = fc_add(acc, mixer_out[size_t(t) * mixer_stride +
                                        (i % mixer_mod)]);
            acc = fc_add(acc, rsum);
            out[size_t(t) * kHidden + i] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// M=1 Split-K DSA host contract (mirrors the gfx1151 M=1 kernels): one token,
// H heads, S deterministic splits over the plan, left-fold split merge.
// Split boundaries are caller-supplied fixed cuts shared with the M=4 path.
// ---------------------------------------------------------------------------
inline bool dsa_m1_plan_valid(const dsa::Plan& plan, int rows, int p0) {
    if (rows < 1 || p0 < 0 || p0 > rows - 1 || plan.size() > size_t(dsa::K))
        return false;
    for (int k = 0; k < int(plan.size()); ++k) {
        const dsa::Entry& e = plan[k];
        if (e.pos < 0 || e.pos >= rows || e.mask != 1u) return false;
        if (k > 0 && e.pos <= plan[k - 1].pos) return false;
        if (e.pos > p0) return false;
    }
    return true;
}

template <class Row>
inline unsigned dsa_m1_splitk_attn_emu(
    const float* q, const Row* kv, int rows, const dsa::Plan& plan, int p0,
    int S, const int* bounds, dsa::State* split_states, int* split_counts) {
    using namespace dsa;
    const int n = int(plan.size());
    if (S < 1 || !dsa_m1_plan_valid(plan, rows, p0)) return invalid;
    if (!splitk_bounds_valid(bounds, S, n)) return invalid;
    std::fill_n(split_states, size_t(S) * size_t(H), State{});
    std::fill_n(split_counts, size_t(S), 0);
    for (int s = 0; s < S; ++s) {
        for (int k = bounds[s]; k < bounds[s + 1]; ++k) {
            const Entry e = plan[k];
            float kf[D], vf[D];
            decode_splitk_row(kv[e.pos], kf, vf);
            ++split_counts[s];
            for (int h = 0; h < H; ++h) {
                const float* qh = q + h * D;
                const float dot = splitk_dot(qh, kf);
                const float score = add(mul(dot, 0x1p-4f), 0.0f);
                State& st = split_states[size_t(s) * H + h];
                const Factors f = splitk_step(st.s, score);
                for (int d = 0; d < D; ++d)
                    st.out[d] = splitk_combine(st.out[d], vf[d], f);
            }
        }
    }
    unsigned err = ok;
    for (size_t i = 0; i < size_t(S) * size_t(H); ++i) {
        const State& st = split_states[i];
        if (st.s.sum != 0.0f &&
            (!finite_bits(st.s.max) || !finite_bits(st.s.sum)))
            err |= nonfinite;
        for (int d = 0; d < D; ++d)
            if (!finite_bits(st.out[d])) err |= nonfinite;
    }
    return err;
}

inline unsigned dsa_m1_splitk_merge_emu(const dsa::State* states, int S,
                                        const int* split_counts,
                                        dsa::State* merged, float* out) {
    using namespace dsa;
    if (S < 1) return invalid;
    if (split_counts != nullptr) {
        int total = 0;
        for (int s = 0; s < S; ++s) {
            const int c = split_counts[s];
            if (c < 0 || c > K) return invalid;
            total += c;
            if (total > K) return invalid;
        }
    }
    unsigned err = ok;
    float acc[D];
    for (int i = 0; i < H; ++i) {
        Stats s{neg_inf, 0.0f};
        for (int d = 0; d < D; ++d) acc[d] = 0.0f;
        bool bad = false;
        for (int r = 0; r < S; ++r) {
            const State& b = states[size_t(r) * H + i];
            if (b.s.sum == 0.0f && b.s.max == neg_inf) continue;
            if (!(b.s.sum > 0.0f) || !finite_bits(b.s.max) ||
                !finite_bits(b.s.sum)) {
                err |= invalid;
                bad = true;
                break;
            }
            const bool first = !s.sum;
            const Factors f = splitk_join(s, b.s);
            if (first) {
                for (int d = 0; d < D; ++d) acc[d] = b.out[d];
            } else {
                for (int d = 0; d < D; ++d)
                    acc[d] = splitk_combine(acc[d], b.out[d], f);
            }
        }
        if (bad) continue;
        if (!s.sum) {
            err |= empty;
            continue;
        }
        merged[i].s = s;
        const float inv = 1.0f / s.sum;
        for (int d = 0; d < D; ++d) {
            merged[i].out[d] = acc[d];
            if (out) out[size_t(i) * D + d] = mul(acc[d], inv);
            if (!finite_bits(acc[d]) || !finite_bits(s.sum))
                err |= nonfinite;
        }
    }
    return err;
}

template <class Row>
inline unsigned dsa_m1_splitk_emu(
    const float* q, const Row* kv, int rows, const dsa::Plan& plan, int p0,
    int S, const int* bounds, dsa::State* split_states, int* split_counts,
    dsa::State* merged, float* out) {
    const unsigned aerr = dsa_m1_splitk_attn_emu<Row>(
        q, kv, rows, plan, p0, S, bounds, split_states, split_counts);
    if (aerr & dsa::invalid) return aerr;
    const unsigned merr =
        dsa_m1_splitk_merge_emu(split_states, S, split_counts, merged, out);
    return aerr | merr;
}

// ---------------------------------------------------------------------------
// A32 unified schedule contract (fixed A28-style boundary fixture).
// Copied verbatim in math from lab/a32-flash-parity-unification; this header
// keeps the combined benchmark independent of that lab's include tree.
// ---------------------------------------------------------------------------
struct A32Schedule {
    static constexpr int past = 5, splits = 3;
    bool dense;

    std::array<int, 4> bounds(int rank) const {
        if (rank == 0) return {0, 2, 3, 4};
        if (rank == 1) return {4, 5, 5, 5};
        if (rank != 2) throw std::invalid_argument("DSA rank");
        return dense ? std::array<int, 4>{5, 6, 7, 9}
                     : std::array<int, 4>{5, 7, 8, 9};
    }

    dsa::Lists lists(int rank) const {
        dsa::Lists rows;
        auto b = bounds(rank);
        for (int t = 0; t < dsa::M; ++t)
            for (int p = b.front(); p < b.back() && p <= past + t; ++p)
                if (rank != 2 || dense || p == past + t) rows[t].push_back(p);
        return rows;
    }

    std::vector<float> m1(std::span<const float> q,
                          std::span<const dsa::F16> kv) const {
        using namespace dsa;
        if (q.size() != H * D || kv.size() <= past || kv.size() > past + M)
            throw std::invalid_argument("DSA M1 shape");
        const int last = int(kv.size()) - 1;
        std::array<State, H> result{};
        auto merge = [](State& a, const State& b) {
            if (!b.s.sum) return;
            if (!a.s.sum) { a = b; return; }
            auto f = splitk_join(a.s, b.s);
            for (int d = 0; d < D; ++d)
                a.out[d] = splitk_combine(a.out[d], b.out[d], f);
        };
        for (int r = 0; r < 3; ++r) {
            const auto b = bounds(r);
            std::array<State, H> rank{};
            for (int s = 0; s < splits; ++s) {
                std::array<State, H> part{};
                for (int p = b[s]; p < b[s + 1] && p <= last; ++p) {
                    if (r == 2 && !dense && p != last) continue;
                    float k[D], v[D];
                    decode_splitk_row(kv[p], k, v);
                    for (int h = 0; h < H; ++h) {
                        auto& a = part[h];
                        float score = add(mul(splitk_dot(q.data() + h * D, k), 0x1p-4f), 0.f);
                        auto f = splitk_step(a.s, score);
                        for (int d = 0; d < D; ++d)
                            a.out[d] = splitk_combine(a.out[d], v[d], f);
                    }
                }
                for (int h = 0; h < H; ++h) merge(rank[h], part[h]);
            }
            for (int h = 0; h < H; ++h) merge(result[h], rank[h]);
        }
        std::vector<float> out(H * D);
        for (int h = 0; h < H; ++h) {
            const auto& a = result[h];
            if (!(a.s.sum > 0) || !finite_bits(a.s.sum) || !finite_bits(a.s.max))
                throw std::domain_error("DSA M1 summary");
            float inv = 1.f / a.s.sum;
            for (int d = 0; d < D; ++d) {
                out[h * D + d] = mul(a.out[d], inv);
                if (!finite_bits(out[h * D + d]))
                    throw std::domain_error("DSA M1 output");
            }
        }
        return out;
    }

    // Build the per-(rank, token) M=1 plan and fixed split bounds from the
    // exact M=4 union-plan partition: entries selected by token t remain
    // grouped by their union-plan split, preserving the M=4 split assignment
    // and left-fold merge order.
    void m1_splitk_plan(int rank, int token, int kv_rows, dsa::Plan& plan,
                        std::vector<int>& cuts) const {
        using namespace dsa;
        if (rank < 0 || rank > 2 || token < 0 || token >= M)
            throw std::invalid_argument("DSA M1 splitk plan index");
        const auto b = bounds(rank);
        const auto rows = lists(rank);
        Plan union_plan;
        if (make_union(rows, past, kv_rows, union_plan) != ok)
            throw std::domain_error("DSA M1 splitk plan");
        std::vector<int> ucuts;
        if (!split_bounds(union_plan, splits, ucuts))
            throw std::logic_error("DSA M1 splitk bounds");
        for (int s = 0; s <= splits; ++s)
            if (ucuts[s] != b[s] - b[0])
                throw std::logic_error("DSA schedule changed");
        plan.clear();
        cuts.assign(size_t(splits + 1), 0);
        for (int s = 0; s < splits; ++s) {
            int cnt = 0;
            for (int idx = ucuts[s]; idx < ucuts[s + 1]; ++idx) {
                const Entry& e = union_plan[size_t(idx)];
                if ((e.mask & (1u << token)) != 0u) {
                    plan.push_back({e.pos, 1u});
                    ++cnt;
                }
            }
            cuts[size_t(s + 1)] = cuts[size_t(s)] + cnt;
        }
    }

    // M=1 Split-K path: per token, each rank runs the single-token M1 Split-K
    // contract with the fixed rank split boundaries shared with m4, then the
    // three rank states merge left-to-right.
    std::vector<float> m1_splitk(std::span<const float> q,
                                 const std::vector<dsa::F16>& kv) const {
        using namespace dsa;
        if (q.size() != N * D || kv.size() != past + M)
            throw std::invalid_argument("DSA M1 splitk shape");
        std::vector<float> out(N * D, 0.0f);
        for (int t = 0; t < M; ++t) {
            std::vector<State> rank_states(size_t(3) * H);
            for (int r = 0; r < 3; ++r) {
                Plan plan;
                std::vector<int> cuts;
                m1_splitk_plan(r, t, int(kv.size()), plan, cuts);
                std::vector<State> part(size_t(splits) * H);
                std::vector<int> counts(size_t(splits), 0);
                if (dsa_m1_splitk_emu<F16>(
                        q.data() + t * H * D, kv.data(), int(kv.size()), plan,
                        past + t, splits, cuts.data(), part.data(),
                        counts.data(), rank_states.data() + size_t(r) * H,
                        nullptr) != ok)
                    throw std::domain_error("DSA M1 Split-K rank");
                int total = 0;
                for (int c : counts) total += c;
                if (total != int(plan.size()))
                    throw std::logic_error("DSA M1 split count");
            }
            std::vector<State> merged(H);
            if (dsa_m1_splitk_merge_emu(rank_states.data(), 3, nullptr,
                                        merged.data(),
                                        out.data() + t * H * D) != ok)
                throw std::domain_error("DSA M1 Split-K CP3");
        }
        return out;
    }

    std::vector<float> m4(std::span<const float> q,
                          const std::vector<dsa::F16>& kv) const {
        using namespace dsa;
        if (q.size() != N * D || kv.size() != past + M)
            throw std::invalid_argument("DSA M4 shape");
        std::vector<State> ranks(3 * N), partial(splits * N), merged(N);
        for (int r = 0; r < 3; ++r) {
            auto rows = lists(r);
            Plan plan;
            std::vector<int> cuts;
            if (make_union(rows, past, int(kv.size()), plan) ||
                !split_bounds(plan, splits, cuts))
                throw std::invalid_argument("DSA plan");
            auto b = bounds(r);
            for (int s = 0; s <= splits; ++s)
                if (cuts[s] != b[s] - b[0]) throw std::logic_error("DSA schedule changed");
            int counts[M * splits]{};
            if (dsa_m4_splitk_emu(q.data(), kv, plan, past, splits, cuts.data(),
                                    partial.data(), counts, ranks.data() + r * N,
                                    nullptr))
                throw std::domain_error("DSA Split-K");
            for (int t = 0; t < M; ++t)
                for (int s = 0; s < splits; ++s)
                    if (counts[t * splits + s] !=
                        std::count_if(rows[t].begin(), rows[t].end(), [&](int p) {
                            return p >= b[s] && p < b[s + 1];
                        }))
                        throw std::logic_error("DSA split membership");
        }
        std::vector<float> out(N * D);
        if (cp3_merge_emu(ranks.data(), merged.data(), out.data()))
            throw std::domain_error("CP3");
        return out;
    }
};

// ---------------------------------------------------------------------------
// Small deterministic helpers used by tests and parity gates.
// ---------------------------------------------------------------------------
inline uint32_t diff_bits(const float* a, const float* b, size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0; i < n; ++i)
        if (fc_bits(a[i]) != fc_bits(b[i])) ++d;
    return d;
}

inline double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > m) m = d;
    }
    return m;
}

inline uint64_t fnv64(const void* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    const auto* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

}  // namespace flash_combined

#undef FC_HD
