#pragma once

#include "obl_tp2_page_router.hpp"
#include "obl_tp2_verifier.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#define T4_HD __host__ __device__
#else
#define T4_HD
#endif

namespace halomesh::track4_gpu {

inline constexpr uint32_t kWorldSize = 3u;
inline constexpr uint32_t kPageTokens = 256u;
inline constexpr uint32_t kBlockTokens = 8u;
inline constexpr uint32_t kBlocksPerPage = kPageTokens / kBlockTokens;
inline constexpr uint32_t kShortlistK = 2048u;
inline constexpr uint32_t kShortlistBlocks = kShortlistK + 1u;
inline constexpr uint32_t kContext409600 = 409600u;
inline constexpr uint32_t kContext409647 = 409647u;
inline constexpr uint32_t kContextMax = 524288u;

inline constexpr uint32_t kVocabTotal = 131072u;
inline constexpr uint32_t kMaxVocab = 1u << 26u;
inline constexpr uint32_t kVocabLocalNominal = 43691u;
inline constexpr uint32_t kVocabLocalLast = kVocabTotal - 2u * kVocabLocalNominal;
inline constexpr uint32_t kMaxStreams = 16u;
inline constexpr uint32_t kMaxDraftPos = 4u;
inline constexpr uint32_t kMaxSoftmaxRows = kMaxStreams * kMaxDraftPos;
inline constexpr uint32_t kSoaChunkSlots = halomesh::track4::kProposalSlots24;
inline constexpr uint32_t kMaxSoaChunks =
    (kMaxSoftmaxRows + kSoaChunkSlots - 1u) / kSoaChunkSlots;

inline constexpr uint32_t kGStatusOk = 0u;
inline constexpr uint32_t kGStatusInvalid = 1u;
inline constexpr uint32_t kGStatusCapacity = 7u;
inline constexpr uint32_t kGStatusProtocol = 9u;
inline constexpr uint32_t kGStatusNonFinite = 10u;

// Error precedence independent of race/loop order: Invalid(1) > Protocol(9) > NonFinite(10) > Ok(0).
T4_HD inline uint32_t err_rank(uint32_t code) noexcept {
    if (code == kGStatusInvalid) return 3u;
    if (code == kGStatusProtocol) return 2u;
    if (code == kGStatusNonFinite) return 1u;
    return 0u;
}

T4_HD inline uint32_t merge_err_status(uint32_t cur, uint32_t incoming) noexcept {
    return err_rank(incoming) > err_rank(cur) ? incoming : cur;
}

inline constexpr uint32_t kEmptySentinelId = 0xFFFFFFFFu;
inline constexpr uint32_t kPadKey = 0xFFFFFFFFu;
inline constexpr uint32_t kZeroKey = 0x80000000u;
inline constexpr uint32_t kPosInfBits = 0x7F800000u;
inline constexpr uint32_t kNegInfBits = 0xFF800000u;
inline constexpr uint32_t kQuietNaNBits = 0x7FC00000u;
inline constexpr uint32_t kSignalingNaNBits = 0x7F800001u;
inline constexpr uint32_t kNegSignalingNaNBits = 0xFF800001u;
inline constexpr uint8_t kBenchPoisonByte = 0xA5u;
inline constexpr uint32_t kBenchPoisonU32 = 0xA5A5A5A5u;

inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kBlockThreads = 256u;
inline constexpr uint32_t kWavesPerBlock = kBlockThreads / kWaveSize;

static_assert(kPageTokens % kBlockTokens == 0u, "page tokens must divide evenly by block tokens");
static_assert(kBlocksPerPage == 32u, "256 / 8 must equal 32 blocks per page");
static_assert(kVocabLocalNominal * 2u + kVocabLocalLast == kVocabTotal, "TP3 vocab shard sum");
static_assert(kVocabLocalLast == 43690u, "Rank 2 holds trailing 43690 logits");
static_assert(kSoaChunkSlots == 24u && kMaxSoaChunks == 3u, "SoA chunk geometry");
static_assert(kMaxSoaChunks * kSoaChunkSlots >= kMaxSoftmaxRows, "SoA chunks cover S=16,K=4");
static_assert(kWorldSize == halomesh::track4::kWorldSize, "world size parity");
static_assert(kGStatusOk == static_cast<uint32_t>(halomesh::track4::GStatus::Ok), "Ok status");
static_assert(kGStatusInvalid == static_cast<uint32_t>(halomesh::track4::GStatus::Invalid),
              "Invalid status");
static_assert(kGStatusCapacity == static_cast<uint32_t>(halomesh::track4::GStatus::Capacity),
              "Capacity status");
static_assert(kGStatusProtocol == static_cast<uint32_t>(halomesh::track4::GStatus::AuthMismatch),
              "Protocol/AuthMismatch status");
static_assert(kGStatusNonFinite == static_cast<uint32_t>(halomesh::track4::GStatus::NonFinite),
              "NonFinite status");
static_assert(kGStatusNonFinite == static_cast<uint32_t>(halomesh::track4::EngineStatus::NonFinite),
              "NonFinite matches EngineStatus");
static_assert(kGStatusProtocol == static_cast<uint32_t>(halomesh::track4::EngineStatus::Protocol),
              "Protocol matches EngineStatus");

// Shared GPU-host POD structs (zero padding, explicit alignment).
struct alignas(8) GBlockPeak {
    float peak;
    uint32_t global_block_id;
};
static_assert(sizeof(GBlockPeak) == 8, "GBlockPeak must be 8 B");
static_assert(offsetof(GBlockPeak, peak) == 0, "peak offset");
static_assert(offsetof(GBlockPeak, global_block_id) == 4, "global_block_id offset");

// Bit-exact layout mirror of halomesh::track4::SoaProposal24 without exposing double to device ISA.
struct alignas(8) SoaProposal24Bits {
    uint32_t ids[kSoaChunkSlots];
    uint64_t q_bits[kSoaChunkSlots];
};
static_assert(sizeof(SoaProposal24Bits) == sizeof(halomesh::track4::SoaProposal24),
              "SoaProposal24Bits must match 288 B SoaProposal24");
static_assert(sizeof(SoaProposal24Bits) == 288, "288 B SoA proposal chunk");
static_assert(offsetof(SoaProposal24Bits, ids) == offsetof(halomesh::track4::SoaProposal24, ids),
              "ids offset parity");
static_assert(offsetof(SoaProposal24Bits, q_bits) == offsetof(halomesh::track4::SoaProposal24, qs),
              "q_bits offset parity");
static_assert(alignof(SoaProposal24Bits) == alignof(halomesh::track4::SoaProposal24),
              "SoA alignment parity");

struct alignas(4) SoftmaxPartial {
    float local_max;
    float sum_exp;
    float target_scaled;
    uint32_t target_owned;
    uint32_t has_nonfinite;
};
static_assert(sizeof(SoftmaxPartial) == 20, "SoftmaxPartial must be 20 B");

struct alignas(4) SoftmaxReduceOut {
    float global_max;
    float global_sum_exp;
    float p_exact;
    uint32_t accepted;
    uint32_t status;
};
static_assert(sizeof(SoftmaxReduceOut) == 20, "SoftmaxReduceOut must be 20 B");

struct alignas(4) StreamAcceptSummary {
    uint32_t accepted_count;
    uint32_t accepted_ids[kMaxDraftPos];
    uint32_t rejected_step;
    uint32_t status;
};
static_assert(sizeof(StreamAcceptSummary) == 28, "StreamAcceptSummary must be 28 B");

struct alignas(4) BitAcceptOut {
    uint32_t accepted;
    uint32_t status;
};
static_assert(sizeof(BitAcceptOut) == 8, "BitAcceptOut must be 8 B");

// ---------------------------------------------------------------------------
// Zero-FP64 host+device arithmetic and IEEE-754 bit helpers.

T4_HD inline uint32_t t4_f32_bits(float x) noexcept {
    return __builtin_bit_cast(uint32_t, x);
}

T4_HD inline float t4_bits_f32(uint32_t u) noexcept {
    return __builtin_bit_cast(float, u);
}

T4_HD inline bool t4_is_finite_f32(float x) noexcept {
    return (t4_f32_bits(x) & 0x7F800000u) != 0x7F800000u;
}

T4_HD inline float t4_bf16_to_f32(uint16_t b) noexcept {
    return t4_bits_f32(static_cast<uint32_t>(b) << 16u);
}

// Monotonic A37 score key matching index_2049_spec.hpp:
// -inf -> 0 (masked bottom), NaN/+inf -> kPadKey (error 10), +-0.0f -> kZeroKey.
T4_HD inline uint32_t t4_g_score_key(float x) noexcept {
    const uint32_t u = t4_f32_bits(x);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (u == kNegInfBits) return 0u;
    if (mag >= kPosInfBits) return kPadKey;
    if (mag == 0u) return kZeroKey;
    return (u >> 31u) ? ~u : (u ^ kZeroKey);
}

// Inverse of t4_g_score_key, canonicalizing +-0.0f -> +0.0f and 0 -> -inf.
T4_HD inline float t4_g_key_to_canonical_float(uint32_t key) noexcept {
    if (key == 0u) return t4_bits_f32(kNegInfBits);
    if (key == kZeroKey) return 0.0f;
    const uint32_t raw = (key > kZeroKey) ? (key ^ kZeroKey) : ~key;
    return t4_bits_f32(raw);
}

T4_HD inline uint32_t t4_clz32_nz(uint32_t x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__clz(static_cast<int>(x)));
#else
    return static_cast<uint32_t>(__builtin_clz(x));
#endif
}

T4_HD inline uint32_t t4_clz64_nz(uint64_t x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__clzll(static_cast<long long>(x)));
#else
    return static_cast<uint32_t>(__builtin_clzll(x));
#endif
}

T4_HD inline void t4_mul64_to_128(uint64_t a, uint64_t b, uint64_t &hi, uint64_t &lo) noexcept {
    const uint64_t a_lo = a & 0xFFFFFFFFull;
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_lo = b & 0xFFFFFFFFull;
    const uint64_t b_hi = b >> 32u;
    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;
    const uint64_t mid = (p0 >> 32u) + (p1 & 0xFFFFFFFFull) + (p2 & 0xFFFFFFFFull);
    lo = (p0 & 0xFFFFFFFFull) | (mid << 32u);
    hi = p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
}

// Exact round-to-nearest-even right shift of 128-bit unsigned integer (1 <= shift <= 127).
T4_HD inline uint64_t t4_shr128_rne(uint64_t hi, uint64_t lo, uint32_t shift) noexcept {
    if (shift >= 128u) return 0ull;
    uint64_t q = 0ull;
    uint64_t round_bit = 0ull;
    uint64_t sticky = 0ull;
    if (shift < 64u) {
        q = (lo >> shift) | (hi << (64u - shift));
        round_bit = (lo >> (shift - 1u)) & 1ull;
        if (shift > 1u) {
            const uint64_t mask = (1ull << (shift - 1u)) - 1ull;
            sticky = (lo & mask) != 0ull ? 1ull : 0ull;
        }
    } else if (shift == 64u) {
        q = hi;
        round_bit = (lo >> 63u) & 1ull;
        sticky = (lo & 0x7FFFFFFFFFFFFFFFull) != 0ull ? 1ull : 0ull;
    } else {
        const uint32_t s = shift - 64u;
        q = hi >> s;
        round_bit = (hi >> (s - 1u)) & 1ull;
        uint64_t hi_sticky = 0ull;
        if (s > 1u) {
            const uint64_t mask = (1ull << (s - 1u)) - 1ull;
            hi_sticky = (hi & mask) != 0ull ? 1ull : 0ull;
        }
        sticky = (hi_sticky != 0ull || lo != 0ull) ? 1ull : 0ull;
    }
    const bool round_up = (round_bit != 0ull) && (sticky != 0ull || (q & 1ull) != 0ull);
    return q + (round_up ? 1ull : 0ull);
}

// Lossless IEEE-754 binary32 -> binary64 bit pattern with zero FP64 instructions.
// Folds -0.0f -> +0.0 so probability comparisons stay non-negative.
T4_HD inline uint64_t t4_f32_to_f64_bits(float x) noexcept {
    const uint32_t u = t4_f32_bits(x);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag == 0u) return 0ull;
    const uint64_t sign = static_cast<uint64_t>(u >> 31u) << 63u;
    const uint32_t exp32 = (u >> 23u) & 0xFFu;
    const uint32_t frac32 = u & 0x007FFFFFu;
    if (exp32 == 0xFFu) {
        return (frac32 != 0u) ? 0x7FF8000000000000ull : (sign | 0x7FF0000000000000ull);
    }
    if (exp32 == 0u) {
        const uint32_t sh = t4_clz32_nz(frac32) - 8u;
        const uint32_t norm_frac = (frac32 << sh) & 0x007FFFFFu;
        const uint64_t exp64 = static_cast<uint64_t>(1023u - 126u - sh);
        return sign | (exp64 << 52u) | (static_cast<uint64_t>(norm_frac) << 29u);
    }
    const uint64_t exp64 = static_cast<uint64_t>(exp32 + 896u);
    return sign | (exp64 << 52u) | (static_cast<uint64_t>(frac32) << 29u);
}

// Exact IEEE-754 binary64 round-to-nearest-even multiply for finite non-negative a < 1.0, b <= 1.0,
// implemented strictly in integer 64-bit arithmetic (zero FP64 instructions).
T4_HD inline uint64_t t4_f64_mul_rne_bits(uint64_t a_bits, uint64_t b_bits) noexcept {
    if (a_bits == 0ull || b_bits == 0ull) return 0ull;
    const uint32_t exp_fa = static_cast<uint32_t>((a_bits >> 52u) & 0x7FFu);
    const uint32_t exp_fb = static_cast<uint32_t>((b_bits >> 52u) & 0x7FFu);
    const uint64_t frac_a = a_bits & 0x000FFFFFFFFFFFFFull;
    const uint64_t frac_b = b_bits & 0x000FFFFFFFFFFFFFull;

    int32_t ea = 0;
    uint64_t ma = 0ull;
    if (exp_fa == 0u) {
        const uint32_t sh = t4_clz64_nz(frac_a) - 11u;
        ma = frac_a << sh;
        ea = -1022 - static_cast<int32_t>(sh);
    } else {
        ma = frac_a | (1ull << 52u);
        ea = static_cast<int32_t>(exp_fa) - 1023;
    }

    int32_t eb = 0;
    uint64_t mb = 0ull;
    if (exp_fb == 0u) {
        const uint32_t sh = t4_clz64_nz(frac_b) - 11u;
        mb = frac_b << sh;
        eb = -1022 - static_cast<int32_t>(sh);
    } else {
        mb = frac_b | (1ull << 52u);
        eb = static_cast<int32_t>(exp_fb) - 1023;
    }

    uint64_t hi = 0ull;
    uint64_t lo = 0ull;
    t4_mul64_to_128(ma, mb, hi, lo);

    const bool top_bit = (hi >> 41u) != 0ull;
    const uint32_t lead_pos = top_bit ? 105u : 104u;
    int32_t e_prod = ea + eb + (top_bit ? 1 : 0);

    if (e_prod < -1022) {
        const int32_t sub_shift = -1022 - e_prod;
        const int32_t total_shift = static_cast<int32_t>(lead_pos - 52u) + sub_shift;
        if (total_shift > 127) return 0ull;
        return t4_shr128_rne(hi, lo, static_cast<uint32_t>(total_shift));
    }

    uint64_t sig = t4_shr128_rne(hi, lo, lead_pos - 52u);
    if (sig == (1ull << 53u)) {
        sig >>= 1u;
        e_prod += 1;
    }
    if (e_prod > 1023) return 0x7FF0000000000000ull;
    const uint64_t biased = static_cast<uint64_t>(e_prod + 1023);
    return (biased << 52u) | (sig & 0x000FFFFFFFFFFFFFull);
}

// Mirrors obl_tp2_verifier.hpp::accept_token in zero-FP64 integer IEEE-754 binary64 logic:
// rejects nonfinite/out-of-range p, q <= 0, q > 1, u < 0, u >= 1 with kGStatusProtocol (9);
// short-circuits p >= q before u * q < p so subnormal p == q == 2^-1074 never falsely rejects.
T4_HD inline uint32_t t4_accept_token_f64bits(uint64_t p_bits, uint64_t q_bits, uint64_t u_bits,
                                              uint32_t &out_accepted) noexcept {
    out_accepted = 0u;
    constexpr uint64_t kOneF64Bits = 0x3FF0000000000000ull;
    constexpr uint64_t kNegZeroF64Bits = 0x8000000000000000ull;
    if (p_bits == kNegZeroF64Bits) p_bits = 0ull;
    if (u_bits == kNegZeroF64Bits) u_bits = 0ull;
    if (p_bits > kOneF64Bits || q_bits == 0ull || q_bits > kOneF64Bits || u_bits >= kOneF64Bits) {
        return kGStatusProtocol;
    }
    if (p_bits >= q_bits || t4_f64_mul_rne_bits(u_bits, q_bits) < p_bits) {
        out_accepted = 1u;
    }
    return kGStatusOk;
}

// ---------------------------------------------------------------------------
// Geometry, launch validation, and compile-time < 240 MiB memory budget.

constexpr uint64_t page_count_for(uint32_t seq_len) noexcept {
    return seq_len == 0u ? 0ull
                         : (static_cast<uint64_t>(seq_len) + kPageTokens - 1u) / kPageTokens;
}

constexpr uint64_t block_count_for(uint32_t seq_len) noexcept {
    return seq_len == 0u ? 0ull
                         : (static_cast<uint64_t>(seq_len) + kBlockTokens - 1u) / kBlockTokens;
}

constexpr uint32_t rank_vocab_start(uint32_t rank) noexcept {
    if (rank == 0u) return 0u;
    if (rank == 1u) return kVocabLocalNominal;
    if (rank == 2u) return 2u * kVocabLocalNominal;
    return kVocabTotal;
}

constexpr uint32_t rank_vocab_len(uint32_t rank) noexcept {
    if (rank == 0u || rank == 1u) return kVocabLocalNominal;
    if (rank == 2u) return kVocabLocalLast;
    return 0u;
}

inline uint32_t validate_g_block_max_launch(uint32_t num_streams, uint32_t seq_len,
                                            uint32_t num_pages, uint32_t page_tokens,
                                            uint32_t block_tokens, uint32_t my_rank,
                                            uint32_t pool_pages, uint32_t out_pages_cap,
                                            bool paged_mode) noexcept {
    if (num_streams == 0u || num_streams > kMaxStreams || seq_len == 0u || seq_len > kContextMax ||
        page_tokens != kPageTokens || block_tokens != kBlockTokens || my_rank >= kWorldSize) {
        return kGStatusInvalid;
    }
    const uint64_t expected_pages = page_count_for(seq_len);
    if (num_pages != expected_pages) return kGStatusInvalid;
    if (paged_mode && (pool_pages > (1u << 22u) || out_pages_cap > (1u << 22u))) {
        return kGStatusInvalid;
    }
    return kGStatusOk;
}

inline uint32_t validate_softmax_launch(uint32_t num_streams, uint32_t k_draft, uint32_t v_start,
                                        uint32_t v_local, uint32_t v_total,
                                        float inv_t) noexcept {
    // Upper cap prevents 32-bit loop-index wrap in kernel stride `i += kBlockThreads`.
    if (num_streams == 0u || num_streams > kMaxStreams || k_draft == 0u || k_draft > kMaxDraftPos ||
        v_total == 0u || v_total > kMaxVocab || v_local > v_total || v_start > v_total - v_local ||
        !t4_is_finite_f32(inv_t) || !(inv_t > 0.0f)) {
        return kGStatusInvalid;
    }
    return kGStatusOk;
}

inline uint32_t validate_reduce3_launch(uint32_t num_streams, uint32_t k_draft,
                                        uint32_t num_soa_chunks) noexcept {
    if (num_streams == 0u || num_streams > kMaxStreams || k_draft == 0u || k_draft > kMaxDraftPos) {
        return kGStatusInvalid;
    }
    const uint32_t rows = num_streams * k_draft;
    const uint32_t need_chunks = (rows + kSoaChunkSlots - 1u) / kSoaChunkSlots;
    if (num_soa_chunks < need_chunks || num_soa_chunks > kMaxSoaChunks) {
        return kGStatusInvalid;
    }
    return kGStatusOk;
}

constexpr size_t kMemoryCapBytes = size_t(240) * 1024u * 1024u;
constexpr size_t kBudgetFlushBytes = size_t(64) * 1024u * 1024u;
constexpr size_t kBudgetPages = static_cast<size_t>(page_count_for(kContext409647));
constexpr size_t kBudgetBlocks = static_cast<size_t>(block_count_for(kContext409647));
constexpr size_t kBudgetArmAScores = size_t(kMaxStreams) * kContext409647 * sizeof(float);
constexpr size_t kBudgetArmAPeaks = size_t(kMaxStreams) * kBudgetBlocks * sizeof(GBlockPeak);
constexpr size_t kBudgetArmBScoresTotal =
    size_t(kMaxStreams) * kBudgetPages * kPageTokens * sizeof(float);
constexpr size_t kBudgetArmBPeaksTotal =
    size_t(kMaxStreams) * kBudgetPages * kBlocksPerPage * sizeof(GBlockPeak);
constexpr size_t kBudgetPageMeta =
    size_t(kMaxStreams) * kBudgetPages * (sizeof(uint32_t) + sizeof(uint8_t) + sizeof(uint32_t));
constexpr size_t kBudgetShortlistOut = size_t(kMaxStreams) * kShortlistK * (sizeof(float) + sizeof(uint32_t));

// Phase 1 keeps Arm A, all 3 ranks of Arm B, host reference copies, and 64 MiB flush live.
constexpr size_t kBudgetPhase1TotalBytes =
    kBudgetFlushBytes +
    2u * (kBudgetArmAScores + kBudgetArmAPeaks) +
    2u * (kBudgetArmBScoresTotal + kBudgetArmBPeaksTotal + kBudgetPageMeta) +
    kBudgetShortlistOut;

// Phase 2 keeps FP32 + BF16 logits (GPU + host), partials, SoA chunks, outputs, and 64 MiB flush live.
constexpr size_t kBudgetLogitsF32 = size_t(kMaxSoftmaxRows) * kVocabTotal * sizeof(float);
constexpr size_t kBudgetLogitsBf16 = size_t(kMaxSoftmaxRows) * kVocabTotal * sizeof(uint16_t);
constexpr size_t kBudgetSoftmaxMeta =
    size_t(kWorldSize) * kMaxSoftmaxRows * sizeof(SoftmaxPartial) +
    size_t(kMaxSoaChunks) * sizeof(SoaProposal24Bits) +
    size_t(kMaxSoftmaxRows) * (sizeof(uint64_t) + sizeof(uint32_t) + sizeof(SoftmaxReduceOut)) +
    size_t(kMaxStreams) * sizeof(StreamAcceptSummary);
constexpr size_t kBudgetPhase2TotalBytes =
    kBudgetFlushBytes + 2u * (kBudgetLogitsF32 + kBudgetLogitsBf16) + 2u * kBudgetSoftmaxMeta;

static_assert(kBudgetPages == 1601u, "L=409647 must have 1601 pages of 256 tokens");
static_assert(kBudgetBlocks == 51206u, "L=409647 must have 51206 blocks of 8 tokens");
static_assert(page_count_for(kContext409600) == 1600u, "L=409600 must have 1600 pages");
static_assert(block_count_for(kContext409600) == 51200u, "L=409600 must have 51200 blocks");
static_assert(kBudgetPhase1TotalBytes < kMemoryCapBytes, "Phase 1 budget exceeds 240 MiB");
static_assert(kBudgetPhase2TotalBytes < kMemoryCapBytes, "Phase 2 budget exceeds 240 MiB");

// ---------------------------------------------------------------------------
// Host-only helpers: FP32->BF16 RNE, ULP diff, deterministic fixtures, and exact CPU oracles.

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

inline uint32_t ulp_diff_f32(float a, float b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return 0xFFFFFFFFu;
    const uint32_t ua = std::bit_cast<uint32_t>(a);
    const uint32_t ub = std::bit_cast<uint32_t>(b);
    const uint32_t oa = (ua & 0x80000000u) ? (0x80000000u - (ua & 0x7FFFFFFFu))
                                          : (0x80000000u + ua);
    const uint32_t ob = (ub & 0x80000000u) ? (0x80000000u - (ub & 0x7FFFFFFFu))
                                          : (0x80000000u + ub);
    return oa >= ob ? (oa - ob) : (ob - oa);
}

inline uint64_t t4_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

inline void fill_g_scores_mixed(float *dst, uint32_t len, uint64_t seed) noexcept {
    for (uint32_t i = 0; i < len; ++i) {
        const uint64_t h = t4_splitmix64(static_cast<uint64_t>(i) ^ seed);
        const uint32_t sel = static_cast<uint32_t>(h >> 56u);
        const uint32_t low = static_cast<uint32_t>(h);
        if (sel < 8u) {
            dst[i] = (low & 1u) ? -0.0f : 0.0f;
        } else if (sel < 16u) {
            dst[i] = -std::numeric_limits<float>::infinity();
        } else if (sel < 120u) {
            dst[i] = static_cast<float>(static_cast<int32_t>((low >> 8u) % 41u) - 20) * 0.25f;
        } else {
            uint32_t bits = low;
            if ((bits & 0x7F800000u) == 0x7F800000u) bits ^= 0x00800000u;
            dst[i] = std::bit_cast<float>(bits);
        }
    }
}

inline void fill_logits_mixed_f32(float *dst, uint32_t len, uint64_t seed) noexcept {
    for (uint32_t i = 0; i < len; ++i) {
        const uint64_t h = t4_splitmix64(static_cast<uint64_t>(i) ^ seed);
        const uint32_t bucket = static_cast<uint32_t>(h & 0xFFFFu);
        // Bounded finite logits [-12, +12] avoid artificial overflow while exercising full range.
        dst[i] = (static_cast<float>(bucket) / 65535.0f) * 24.0f - 12.0f;
    }
}

struct PagedPoolHost {
    std::array<std::vector<float>, kWorldSize> pools;
    std::array<uint32_t, kWorldSize> pool_pages{0, 0, 0};
    std::array<uint32_t, kWorldSize> out_pages{0, 0, 0};
    std::vector<uint32_t> page_handles;
    std::vector<uint8_t> page_owners;
    std::vector<uint32_t> out_page_slots;
    uint32_t num_streams = 0;
    uint32_t seq_len = 0;
    uint32_t num_pages = 0;
};

constexpr size_t paged_pool_host_bytes(uint32_t num_streams, uint32_t seq_len) noexcept {
    const size_t total_logical =
        size_t(num_streams) * static_cast<size_t>(page_count_for(seq_len));
    return total_logical *
           (size_t(kPageTokens) * sizeof(float) + 2u * sizeof(uint32_t) + sizeof(uint8_t));
}

// Partition contiguous [S][L] scores into single-owner physical page pools using FixedInterleaver.
// When shuffle_handles is true, physical slots are permuted to exercise non-contiguous paging.
inline uint32_t build_paged_pool_from_contig(
    const float *contig, uint32_t num_streams, uint32_t seq_len,
    const halomesh::track4::PlacementRatio &ratio, bool shuffle_handles, uint32_t seed,
    PagedPoolHost &out, float tail_poison = t4_bits_f32(kQuietNaNBits)) {
    out = {};
    if (!contig || num_streams == 0u || num_streams > kMaxStreams || seq_len == 0u ||
        seq_len > kContextMax || !ratio.valid()) {
        return kGStatusInvalid;
    }
    const uint32_t num_pages = static_cast<uint32_t>(page_count_for(seq_len));
    const size_t total_logical = size_t(num_streams) * num_pages;
    out.num_streams = num_streams;
    out.seq_len = seq_len;
    out.num_pages = num_pages;
    out.page_handles.assign(total_logical, kEmptySentinelId);
    out.page_owners.assign(total_logical, 0u);
    out.out_page_slots.assign(total_logical, kEmptySentinelId);

    halomesh::track4::FixedInterleaver interleaver(ratio);
    std::array<std::vector<size_t>, kWorldSize> owned_logical;
    for (uint32_t s = 0; s < num_streams; ++s) {
        const uint64_t phase = static_cast<uint64_t>(s) * num_pages;
        for (uint32_t lp = 0; lp < num_pages; ++lp) {
            const uint32_t owner = interleaver.owner_for_offset(phase, lp);
            const size_t idx = size_t(s) * num_pages + lp;
            out.page_owners[idx] = static_cast<uint8_t>(owner);
            out.out_page_slots[idx] = static_cast<uint32_t>(owned_logical[owner].size());
            owned_logical[owner].push_back(idx);
        }
    }

    for (uint32_t r = 0; r < kWorldSize; ++r) {
        const uint32_t cnt = static_cast<uint32_t>(owned_logical[r].size());
        out.pool_pages[r] = cnt;
        out.out_pages[r] = cnt;
        out.pools[r].assign(size_t(cnt) * kPageTokens, tail_poison);
        std::vector<uint32_t> slot_order(cnt);
        for (uint32_t i = 0; i < cnt; ++i) slot_order[i] = i;
        if (shuffle_handles && cnt > 1u) {
            for (uint32_t i = cnt - 1u; i > 0u; --i) {
                const uint32_t j = static_cast<uint32_t>(
                    t4_splitmix64(uint64_t(seed) + uint64_t(r) * 1000003ull + i) % (i + 1u));
                std::swap(slot_order[i], slot_order[j]);
            }
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            const size_t idx = owned_logical[r][i];
            const uint32_t s = static_cast<uint32_t>(idx / num_pages);
            const uint32_t lp = static_cast<uint32_t>(idx % num_pages);
            const uint32_t slot = slot_order[i];
            out.page_handles[idx] = slot;
            const uint32_t start = lp * kPageTokens;
            const uint32_t valid = std::min(kPageTokens, seq_len - start);
            std::memcpy(out.pools[r].data() + size_t(slot) * kPageTokens,
                        contig + size_t(s) * seq_len + start, size_t(valid) * sizeof(float));
        }
    }
    return kGStatusOk;
}

inline uint32_t oracle_contig_block_max(const float *contig, uint32_t num_streams, uint32_t seq_len,
                                        std::vector<GBlockPeak> &out_peaks) {
    out_peaks.clear();
    if (!contig || num_streams == 0u || seq_len == 0u || seq_len > kContextMax) {
        return kGStatusInvalid;
    }
    const uint32_t total_blocks = static_cast<uint32_t>(block_count_for(seq_len));
    out_peaks.assign(size_t(num_streams) * total_blocks, GBlockPeak{0.0f, kEmptySentinelId});
    uint32_t err = kGStatusOk;
    for (uint32_t s = 0; s < num_streams; ++s) {
        const float *row = contig + size_t(s) * seq_len;
        for (uint32_t b = 0; b < total_blocks; ++b) {
            const uint32_t start = b * kBlockTokens;
            const uint32_t stop = std::min(start + kBlockTokens, seq_len);
            uint32_t high = 0u;
            for (uint32_t t = start; t < stop; ++t) {
                const uint32_t k = t4_g_score_key(row[t]);
                if (k == kPadKey) {
                    err = merge_err_status(err, kGStatusNonFinite);
                    continue;
                }
                if (k > high) high = k;
            }
            out_peaks[size_t(s) * total_blocks + b] =
                GBlockPeak{t4_g_key_to_canonical_float(high), b};
        }
    }
    return err;
}

inline uint32_t oracle_paged_block_max(const float *pool, uint32_t pool_pages,
                                       const uint32_t *page_handles, const uint8_t *page_owners,
                                       const uint32_t *out_page_slots, uint32_t num_streams,
                                       uint32_t seq_len, uint32_t num_pages, uint32_t my_rank,
                                       uint32_t out_pages_cap,
                                       std::vector<GBlockPeak> &out_peaks) {
    out_peaks.assign(size_t(out_pages_cap) * kBlocksPerPage,
                     GBlockPeak{t4_bits_f32(kBenchPoisonU32), kBenchPoisonU32});
    const uint32_t st = validate_g_block_max_launch(num_streams, seq_len, num_pages, kPageTokens,
                                                    kBlockTokens, my_rank, pool_pages,
                                                    out_pages_cap, true);
    if (st != kGStatusOk || !page_handles || !page_owners || !out_page_slots ||
        (pool_pages > 0u && !pool)) {
        return kGStatusInvalid;
    }
    const uint32_t total_blocks = static_cast<uint32_t>(block_count_for(seq_len));
    uint32_t err = kGStatusOk;
    for (uint32_t s = 0; s < num_streams; ++s) {
        for (uint32_t lp = 0; lp < num_pages; ++lp) {
            const size_t idx = size_t(s) * num_pages + lp;
            const uint8_t owner = page_owners[idx];
            if (owner >= kWorldSize) {
                err = merge_err_status(err, kGStatusInvalid);
                continue;
            }
            if (owner != my_rank) continue;
            const uint32_t handle = page_handles[idx];
            const uint32_t out_slot = out_page_slots[idx];
            if (handle >= pool_pages || out_slot >= out_pages_cap) {
                err = merge_err_status(err, kGStatusInvalid);
                continue;
            }
            const float *pg = pool + size_t(handle) * kPageTokens;
            for (uint32_t b = 0; b < kBlocksPerPage; ++b) {
                const uint32_t gb = lp * kBlocksPerPage + b;
                if (gb >= total_blocks) continue;
                const uint32_t tok_base = lp * kPageTokens + b * kBlockTokens;
                uint32_t high = 0u;
                for (uint32_t j = 0; j < kBlockTokens; ++j) {
                    const uint32_t tok = tok_base + j;
                    if (tok >= seq_len) continue;
                    const uint32_t k = t4_g_score_key(pg[b * kBlockTokens + j]);
                    if (k == kPadKey) {
                        err = merge_err_status(err, kGStatusNonFinite);
                        continue;
                    }
                    if (k > high) high = k;
                }
                out_peaks[size_t(out_slot) * kBlocksPerPage + b] =
                    GBlockPeak{t4_g_key_to_canonical_float(high), gb};
            }
        }
    }
    return err;
}

// Merge 3 ranks' compact GBlockPeak outputs back to full [total_blocks] and run exact A37
// index_2049 shortlist (pin + top 2048 non-pinned blocks -> token rerank -> ascending IDs).
inline uint32_t oracle_merge_peaks_and_shortlist(
    const float *contig_scores, uint32_t seq_len, uint32_t shortlist_k,
    const std::array<const GBlockPeak *, kWorldSize> &rank_peaks,
    const std::array<uint32_t, kWorldSize> &rank_out_pages_cap,
    const uint32_t *session_out_page_slots, const uint8_t *session_page_owners,
    std::vector<GBlockPeak> &out_merged_peaks, std::vector<uint32_t> &out_asc_ids,
    std::vector<uint32_t> &out_ranked_ids, std::vector<uint32_t> &out_ranked_score_bits) {
    out_merged_peaks.clear();
    out_asc_ids.clear();
    out_ranked_ids.clear();
    out_ranked_score_bits.clear();
    if (!contig_scores || !session_out_page_slots || !session_page_owners || seq_len == 0u ||
        seq_len > kContextMax || shortlist_k == 0u) {
        return kGStatusInvalid;
    }
    const uint32_t num_pages = static_cast<uint32_t>(page_count_for(seq_len));
    const uint32_t total_blocks = static_cast<uint32_t>(block_count_for(seq_len));
    out_merged_peaks.assign(total_blocks, GBlockPeak{0.0f, kEmptySentinelId});

    for (uint32_t lp = 0; lp < num_pages; ++lp) {
        const uint8_t owner = session_page_owners[lp];
        const uint32_t out_slot = session_out_page_slots[lp];
        if (owner >= kWorldSize || out_slot >= rank_out_pages_cap[owner] || !rank_peaks[owner]) {
            return kGStatusInvalid;
        }
        for (uint32_t b = 0; b < kBlocksPerPage; ++b) {
            const uint32_t gb = lp * kBlocksPerPage + b;
            if (gb >= total_blocks) break;
            const GBlockPeak pk = rank_peaks[owner][size_t(out_slot) * kBlocksPerPage + b];
            if (pk.global_block_id != gb) return kGStatusInvalid;
            if (t4_g_score_key(pk.peak) == kPadKey) return kGStatusNonFinite;
            out_merged_peaks[gb] = pk;
        }
    }

    const uint32_t pin_block = (seq_len - 1u) / kBlockTokens;
    struct Keyed {
        uint32_t key;
        uint32_t id;
        uint32_t raw_bits;
    };
    std::vector<Keyed> blocks;
    blocks.reserve(total_blocks);
    for (uint32_t b = 0; b < total_blocks; ++b) {
        const uint32_t key = (b == pin_block) ? kPadKey : t4_g_score_key(out_merged_peaks[b].peak);
        if (key == 0u) continue;
        blocks.push_back(Keyed{key, b, 0u});
    }
    const size_t b_limit = std::min<size_t>(blocks.size(), size_t(shortlist_k) + 1u);
    std::partial_sort(blocks.begin(), blocks.begin() + static_cast<std::ptrdiff_t>(b_limit),
                      blocks.end(), [](const Keyed &a, const Keyed &b) {
                          return a.key != b.key ? a.key > b.key : a.id < b.id;
                      });
    blocks.resize(b_limit);

    std::vector<Keyed> cands;
    cands.reserve(b_limit * kBlockTokens);
    for (const Keyed &blk : blocks) {
        const uint32_t start = blk.id * kBlockTokens;
        const uint32_t stop = std::min(start + kBlockTokens, seq_len);
        for (uint32_t tok = start; tok < stop; ++tok) {
            const uint32_t key = t4_g_score_key(contig_scores[tok]);
            if (key == kPadKey) return kGStatusNonFinite;
            if (key == 0u) continue;
            cands.push_back(Keyed{key, tok, t4_f32_bits(t4_g_key_to_canonical_float(key))});
        }
    }
    const size_t k_keep = std::min<size_t>(cands.size(), shortlist_k);
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k_keep),
                      cands.end(), [](const Keyed &a, const Keyed &b) {
                          return a.key != b.key ? a.key > b.key : a.id < b.id;
                      });
    cands.resize(k_keep);

    out_ranked_ids.reserve(k_keep);
    out_ranked_score_bits.reserve(k_keep);
    out_asc_ids.reserve(k_keep);
    for (const Keyed &c : cands) {
        out_ranked_ids.push_back(c.id);
        out_ranked_score_bits.push_back(c.raw_bits);
        out_asc_ids.push_back(c.id);
    }
    std::sort(out_asc_ids.begin(), out_asc_ids.end());
    return kGStatusOk;
}

// Exact wave32 butterfly + fixed 8-wave tree reduction order matching the gfx1151 kernel.
template <typename ReadLogit>
inline SoftmaxPartial oracle_sharded_softmax_partial_f32(ReadLogit read_logit, uint32_t v_start,
                                                         uint32_t v_local, uint32_t target_id,
                                                         float inv_t) noexcept {
    SoftmaxPartial out{-std::numeric_limits<float>::infinity(), 0.0f, 0.0f, 0u, 0u};
    if (v_local == 0u) return out;
    if (target_id >= v_start && target_id < v_start + v_local) {
        const float tx = read_logit(target_id - v_start);
        const float ts = tx * inv_t;
        if (!t4_is_finite_f32(tx) || !t4_is_finite_f32(ts)) {
            out.has_nonfinite = 1u;
            return out;
        }
        out.target_scaled = ts;
        out.target_owned = 1u;
    }

    std::array<float, kBlockThreads> lane_max;
    lane_max.fill(-std::numeric_limits<float>::infinity());
    bool any_bad = false;
    for (uint32_t t = 0; t < kBlockThreads; ++t) {
        float best = -std::numeric_limits<float>::infinity();
        for (uint32_t i = t; i < v_local; i += kBlockThreads) {
            const float x = read_logit(i);
            const float scaled = x * inv_t;
            if (!t4_is_finite_f32(x) || !t4_is_finite_f32(scaled)) {
                any_bad = true;
                continue;
            }
            if (scaled > best) best = scaled;
        }
        lane_max[t] = best;
    }
    if (any_bad) {
        out.has_nonfinite = 1u;
        return out;
    }

    std::array<float, kWavesPerBlock> wave_max{};
    for (uint32_t w = 0; w < kWavesPerBlock; ++w) {
        std::array<float, kWaveSize> buf{};
        for (uint32_t l = 0; l < kWaveSize; ++l) buf[l] = lane_max[w * kWaveSize + l];
        for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
            std::array<float, kWaveSize> next{};
            for (uint32_t l = 0; l < kWaveSize; ++l) {
                const float other = buf[l ^ mask];
                next[l] = other > buf[l] ? other : buf[l];
            }
            buf = next;
        }
        wave_max[w] = buf[0];
    }
    const float m0 = wave_max[0] > wave_max[4] ? wave_max[0] : wave_max[4];
    const float m1 = wave_max[1] > wave_max[5] ? wave_max[1] : wave_max[5];
    const float m2 = wave_max[2] > wave_max[6] ? wave_max[2] : wave_max[6];
    const float m3 = wave_max[3] > wave_max[7] ? wave_max[3] : wave_max[7];
    const float m02 = m0 > m2 ? m0 : m2;
    const float m13 = m1 > m3 ? m1 : m3;
    const float cta_max = m02 > m13 ? m02 : m13;

    std::array<float, kBlockThreads> lane_sum{};
    for (uint32_t t = 0; t < kBlockThreads; ++t) {
        float acc = 0.0f;
        for (uint32_t i = t; i < v_local; i += kBlockThreads) {
            const float scaled = read_logit(i) * inv_t;
            const float e = std::exp(scaled - cta_max);
            if (!t4_is_finite_f32(e)) {
                any_bad = true;
                continue;
            }
            acc += e;
        }
        lane_sum[t] = acc;
    }
    if (any_bad) {
        out.has_nonfinite = 1u;
        return out;
    }

    std::array<float, kWavesPerBlock> wave_sum{};
    for (uint32_t w = 0; w < kWavesPerBlock; ++w) {
        std::array<float, kWaveSize> buf{};
        for (uint32_t l = 0; l < kWaveSize; ++l) buf[l] = lane_sum[w * kWaveSize + l];
        for (uint32_t mask = 16u; mask > 0u; mask >>= 1u) {
            std::array<float, kWaveSize> next{};
            for (uint32_t l = 0; l < kWaveSize; ++l) {
                next[l] = buf[l] + buf[l ^ mask];
            }
            buf = next;
        }
        wave_sum[w] = buf[0];
    }
    const float s0 = wave_sum[0] + wave_sum[4];
    const float s1 = wave_sum[1] + wave_sum[5];
    const float s2 = wave_sum[2] + wave_sum[6];
    const float s3 = wave_sum[3] + wave_sum[7];
    const float s02 = s0 + s2;
    const float s13 = s1 + s3;
    const float total = s02 + s13;
    if (!t4_is_finite_f32(total) || !(total > 0.0f)) {
        out.has_nonfinite = 1u;
        return out;
    }

    out.local_max = cta_max;
    out.sum_exp = total;
    return out;
}

inline uint32_t oracle_sharded_softmax_reduce3(
    const SoftmaxPartial *partials, uint32_t num_streams, uint32_t k_draft,
    const SoaProposal24Bits *proposal_chunks, uint32_t num_soa_chunks,
    const uint64_t *u_accept_bits, const uint32_t *target_ids,
    std::vector<SoftmaxReduceOut> &out_rows,
    std::vector<StreamAcceptSummary> &out_streams) {
    out_rows.clear();
    out_streams.clear();
    if (validate_reduce3_launch(num_streams, k_draft, num_soa_chunks) != kGStatusOk ||
        !partials || !proposal_chunks || !u_accept_bits || !target_ids) {
        return kGStatusInvalid;
    }
    const uint32_t rows = num_streams * k_draft;
    out_rows.assign(rows, SoftmaxReduceOut{0.0f, 0.0f, 0.0f, 0u, kGStatusOk});
    out_streams.assign(num_streams, StreamAcceptSummary{0u,
                                                        {kEmptySentinelId, kEmptySentinelId,
                                                         kEmptySentinelId, kEmptySentinelId},
                                                        kEmptySentinelId, kGStatusOk});
    uint32_t global_err = kGStatusOk;
    for (uint32_t s = 0; s < num_streams; ++s) {
        bool stream_stopped = false;
        StreamAcceptSummary &sum = out_streams[s];
        for (uint32_t j = 0; j < k_draft; ++j) {
            const uint32_t row = s * k_draft + j;
            const SoftmaxPartial p0 = partials[size_t(0) * rows + row];
            const SoftmaxPartial p1 = partials[size_t(1) * rows + row];
            const SoftmaxPartial p2 = partials[size_t(2) * rows + row];
            SoftmaxReduceOut &ro = out_rows[row];

            if (p0.has_nonfinite || p1.has_nonfinite || p2.has_nonfinite) {
                ro.status = kGStatusNonFinite;
                sum.status = merge_err_status(sum.status, kGStatusNonFinite);
                global_err = merge_err_status(global_err, kGStatusNonFinite);
                stream_stopped = true;
                continue;
            }
            const std::array<SoftmaxPartial, kWorldSize> ps{p0, p1, p2};
            uint32_t owned_sum = 0u;
            float target_scaled = 0.0f;
            float gmax = -std::numeric_limits<float>::infinity();
            bool have_nonempty = false;
            bool bad_state = false;
            for (uint32_t r = 0; r < kWorldSize; ++r) {
                if (!t4_is_finite_f32(ps[r].sum_exp) || ps[r].sum_exp < 0.0f) {
                    bad_state = true;
                    break;
                }
                if (ps[r].sum_exp > 0.0f) {
                    if (!t4_is_finite_f32(ps[r].local_max)) {
                        bad_state = true;
                        break;
                    }
                    if (!have_nonempty || ps[r].local_max > gmax) gmax = ps[r].local_max;
                    have_nonempty = true;
                }
                if (ps[r].target_owned > 1u) {
                    bad_state = true;
                    break;
                }
                if (ps[r].target_owned == 1u) {
                    owned_sum += 1u;
                    target_scaled = ps[r].target_scaled;
                }
            }
            if (bad_state || !have_nonempty || owned_sum != 1u || !t4_is_finite_f32(target_scaled)) {
                ro.status = kGStatusInvalid;
                sum.status = merge_err_status(sum.status, kGStatusInvalid);
                global_err = merge_err_status(global_err, kGStatusInvalid);
                stream_stopped = true;
                continue;
            }

            const float term0 =
                (p0.sum_exp > 0.0f) ? (p0.sum_exp * std::exp(p0.local_max - gmax)) : 0.0f;
            const float term1 =
                (p1.sum_exp > 0.0f) ? (p1.sum_exp * std::exp(p1.local_max - gmax)) : 0.0f;
            const float term2 =
                (p2.sum_exp > 0.0f) ? (p2.sum_exp * std::exp(p2.local_max - gmax)) : 0.0f;
            const float gsum = (term0 + term1) + term2;
            if (!t4_is_finite_f32(gsum) || !(gsum > 0.0f)) {
                ro.status = kGStatusNonFinite;
                sum.status = merge_err_status(sum.status, kGStatusNonFinite);
                global_err = merge_err_status(global_err, kGStatusNonFinite);
                stream_stopped = true;
                continue;
            }
            const float p_exact = std::exp(target_scaled - gmax) / gsum;
            if (!t4_is_finite_f32(p_exact) || p_exact < 0.0f || p_exact > 1.0f) {
                ro.status = kGStatusNonFinite;
                sum.status = merge_err_status(sum.status, kGStatusNonFinite);
                global_err = merge_err_status(global_err, kGStatusNonFinite);
                stream_stopped = true;
                continue;
            }

            const uint32_t chunk = row / kSoaChunkSlots;
            const uint32_t slot = row % kSoaChunkSlots;
            const uint32_t draft_id = proposal_chunks[chunk].ids[slot];
            if (draft_id != target_ids[row]) {
                ro.status = kGStatusInvalid;
                sum.status = merge_err_status(sum.status, kGStatusInvalid);
                global_err = merge_err_status(global_err, kGStatusInvalid);
                stream_stopped = true;
                continue;
            }
            uint32_t accepted = 0u;
            const uint32_t acc_st = t4_accept_token_f64bits(
                t4_f32_to_f64_bits(p_exact), proposal_chunks[chunk].q_bits[slot],
                u_accept_bits[row], accepted);
            ro.global_max = gmax;
            ro.global_sum_exp = gsum;
            ro.p_exact = p_exact;
            ro.accepted = accepted;
            ro.status = acc_st;
            if (acc_st != kGStatusOk) {
                sum.status = merge_err_status(sum.status, acc_st);
                global_err = merge_err_status(global_err, acc_st);
                stream_stopped = true;
                continue;
            }
            if (!stream_stopped) {
                if (accepted == 1u) {
                    sum.accepted_ids[sum.accepted_count++] = draft_id;
                } else {
                    sum.rejected_step = j;
                    stream_stopped = true;
                }
            }
        }
    }
    return global_err;
}

} // namespace halomesh::track4_gpu
