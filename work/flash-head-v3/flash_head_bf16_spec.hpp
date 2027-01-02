#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "Flash BF16 output head requires wave32"
#endif

// Flash BF16 output head, C++20 launch contract and host wave32 emulator.
//   - Raw BF16 weights widened bit-exact: bits_to_f32(uint32_t(w) << 16)
//   - Full FP32 activations (NEVER truncated to BF16)
//   - Lane l in 0..31 accumulates k = l, l+32, l+64, ... via strict FP32 FMA
//   - 5-step wave32 descending XOR / down-shift tree (16 -> 8 -> 4 -> 2 -> 1)
//   - Require identical results across row counts, load modes and rows per wave.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define FH_HD __host__ __device__ __forceinline__
#else
#define FH_HD inline
#endif

namespace flash_head {

// Flash head geometry.
inline constexpr uint32_t kVocab = 262144u;
inline constexpr uint32_t kDim = 5632u;
inline constexpr uint32_t kBf16Bytes = 2u;
inline constexpr uint32_t kF32Bytes = 4u;
inline constexpr uint64_t kFullMatrixBytes = uint64_t(kVocab) * kDim * kBf16Bytes; // 2,952,790,016 B

// 32-aligned TP=3 shards of output.weight.
inline constexpr uint32_t kTpRanks = 3u;
inline constexpr uint32_t kTp3ShardRows[kTpRanks] = {87392u, 87392u, 87360u};
inline constexpr uint32_t kTp3ShardOffs[kTpRanks] = {0u, 87392u, 174784u};
inline constexpr uint64_t kMaxTp3ShardBytes = uint64_t(87392u) * kDim * kBf16Bytes; // 984,383,488 B

// gfx1151 geometry for traffic estimates.
inline constexpr uint64_t kMallBytesBin = 32ull * 1024u * 1024u; // 33,554,432 B
inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kWavesPerBlock = 8u;
inline constexpr uint32_t kBlockThreads = kWavesPerBlock * kWaveSize; // 256
inline constexpr uint32_t kTileK = 256u;
inline constexpr uint32_t kMaxBatchRows = 4u; // supports m1..m4
inline constexpr uint32_t kPickError = 0xFFFFFFFFu;
inline constexpr uint64_t kEmptyGreedyKey = 0ULL;

static_assert(kDim % kTileK == 0u, "Flash D=5632 is an exact multiple of K_TILE=256");
static_assert(kFullMatrixBytes == 2952790016ull);
static_assert(kMaxTp3ShardBytes == 984383488ull);
static_assert(kTp3ShardRows[0] + kTp3ShardRows[1] + kTp3ShardRows[2] == kVocab);
static_assert((kTp3ShardRows[0] % 32u) == 0u && (kTp3ShardRows[1] % 32u) == 0u &&
              (kTp3ShardRows[2] % 32u) == 0u);

// Explicit sticky error bitmask. Global errors invalidate all active rows;
// row-local errors isolate cleanly to the offending sequence's out_slot (zero leakage).
inline constexpr uint32_t kErrNone                = 0u;
inline constexpr uint32_t kErrInvalidDim          = 1u << 0; // bad shape, stride, offset, or null ptr
inline constexpr uint32_t kErrLaunchContract      = 1u << 1; // bad grid/block, align, alias, reserved!=0
inline constexpr uint32_t kErrNonFiniteWeight     = 1u << 2; // Inf/NaN in shared BF16 output.weight
inline constexpr uint32_t kErrNonFiniteInput      = 1u << 3; // Inf/NaN in active sequence FP32 hidden X
inline constexpr uint32_t kErrNonFiniteCorrection = 1u << 4; // NaN or +Inf (or -Inf when finite required) in corr
inline constexpr uint32_t kErrNonFiniteLogit      = 1u << 5; // FP32 dot/correction overflow to +-Inf/NaN
inline constexpr uint32_t kErrAllMasked           = 1u << 6; // grammar mask left zero finite logits on shard
inline constexpr uint32_t kErrRowFaultPresent     = 1u << 7; // summary bit in d_err: inspect d_row_err[out_slot]

// Global mask: only these bits in d_err invalidate every active sequence.
inline constexpr uint32_t kErrGlobalMask =
    kErrInvalidDim | kErrLaunchContract | kErrNonFiniteWeight;

enum class RowMode : uint8_t {
    kInactive   = 0, // skipped completely: X never read, outputs untouched
    kGreedyOnly = 1, // emits greedy partial only (zero full-logit writes)
    kFullLogits = 2, // emits exact FP32 logits AND fused block-max partial
};

enum class CorrKind : uint8_t {
    kNone                   = 0, // no correction buffer read
    kAdditiveFinite         = 1, // val = strict_f32_add(dot, corr); non-finite corr is error
    kGrammarMaskAllowNegInf = 2, // -Inf corr masks token cleanly; NaN/+Inf corr is error
};

enum class LoadMode : uint8_t {
    kVec128Lds = 0, // 128-bit non-temporal W loads into wave-local LDS + float4 X into LDS
    kDirectU16 = 1, // direct 16-bit non-temporal W loads (zero W LDS) + float4 X into LDS
};

enum class EmitMode : uint8_t {
    kGreedyOnly  = 0, // all active rows are kGreedyOnly -> full logit store compiled out
    kMixedOrFull = 1, // >=1 active row is kFullLogits -> full logit store enabled per row
};

struct HeadSeqRowDesc {
    uint32_t seq_id = 0u;        // opaque tenant/sequence ID
    uint32_t src_row_index = 0u; // index into postnorm X[src_row_index * K] (removes gather_rows)
    uint32_t out_slot = 0u;      // destination slot in logits / partials / tokens / scores / d_row_err
    uint32_t step_pos = 0u;      // logical position (stateless RNG coordinate; external consumer only)
    RowMode  mode = RowMode::kInactive;
    CorrKind corr_kind = CorrKind::kNone;
    uint16_t reserved = 0u;      // must be 0
    uint32_t corr_slot = 0u;     // row in corr_f32[corr_slot * corr_stride + local_v]
};

struct HeadRowTable {
    uint32_t num_rows = 0u; // 1..4
    HeadSeqRowDesc rows[kMaxBatchRows]{};
};

struct HeadTrafficReport {
    uint64_t dram_unique_w_bytes = 0u;       // weight footprint, assuming cold reads
    uint64_t l2_unique_x_bytes = 0u;         // active FP32 X bytes
    uint64_t l2_aggregate_x_req_bytes = 0u;  // aggregate X requests across workgroups
    uint64_t lds_x_read_bytes = 0u;          // total LDS X read bytes
    uint64_t lds_w_rw_bytes = 0u;            // total LDS W write+read bytes (0 for DirectU16)
    uint64_t out_full_logit_write_bytes = 0u;
    uint64_t out_greedy_partial_write_bytes = 0u;
    uint64_t w_vmem_wave_insts = 0u;
    uint64_t x_vmem_wave_insts = 0u;
    uint32_t grid_x = 0u;
    uint32_t rows_per_block = 0u;
    uint32_t lds_bytes_per_wg = 0u;
    uint32_t active_rows = 0u;
    uint32_t full_logit_rows = 0u;
    uint32_t greedy_only_rows = 0u;
    bool shard_exceeds_32mib_mall = false;
    bool all_greedy = false;
};

struct HeadLaunchParams {
    const uint16_t *w_bf16 = nullptr;   // shared [n_local, k_dim] BF16 row-major
    const float *x_f32 = nullptr;       // [x_num_rows, k_dim] FP32 postnorm hidden states
    const float *corr_f32 = nullptr;    // optional [corr_num_slots, corr_stride] FP32 correction
    float *logits_f32 = nullptr;        // optional (required iff any active row is kFullLogits)
    uint64_t *partial_keys = nullptr;   // [out_slots_cap, partial_stride] 64-bit block greedy/max keys
    uint32_t *out_tokens = nullptr;     // [out_slots_cap] global token IDs (col_off + local_id) or kPickError
    float *out_scores = nullptr;        // [out_slots_cap] best finite shard logit or -INFINITY
    uint32_t *d_err = nullptr;          // mandatory global sticky error flag (caller pre-zeros)
    uint32_t *d_row_err = nullptr;      // mandatory per-out_slot error flags [out_slots_cap] (caller pre-zeros)
    uint32_t n_local = 0u;              // shard vocab rows (e.g. 87392, 87360, or 262144)
    uint32_t col_off = 0u;              // global vocab offset of this shard (0, 87392, 174784)
    uint32_t vocab_total = kVocab;      // full vocab size bound (default 262144)
    uint32_t k_dim = kDim;              // hidden dim (5632)
    uint32_t x_num_rows = 0u;           // rows available in x_f32
    uint32_t out_slots_cap = kMaxBatchRows;
    uint32_t logit_stride = 0u;         // >= n_local when logits_f32 used
    uint32_t corr_num_slots = 0u;
    uint32_t corr_stride = 0u;          // >= n_local when corr_f32 used
    uint32_t partial_stride = 0u;       // >= grid_x
    uint32_t rows_per_wave = 4u;        // 1, 2, or 4 (4 -> 32 vocab rows/WG)
    LoadMode load_mode = LoadMode::kVec128Lds;
    HeadRowTable table{};
};

FH_HD constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    return (n == 0u || d == 0u) ? 0u : (1u + (n - 1u) / d);
}

FH_HD bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t &out) {
    if (a != 0ull && b > (0xFFFFFFFFFFFFFFFFull / a)) return false;
    out = a * b;
    return true;
}

FH_HD bool is_ptr_aligned(const void *p, size_t align) {
    return p != nullptr && align != 0u && ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}

#if defined(__clang__)
typedef float ActivationVector __attribute__((ext_vector_type(4), may_alias));
typedef uint32_t WeightVector __attribute__((ext_vector_type(4), may_alias));
#else
struct alignas(16) ActivationVector { float x, y, z, w; };
struct alignas(16) WeightVector { uint32_t x, y, z, w; };
#endif
static_assert(sizeof(ActivationVector) == 16 && alignof(ActivationVector) == 16);
static_assert(sizeof(WeightVector) == 16 && alignof(WeightVector) == 16);

FH_HD ActivationVector load_f32x4(const float *p) {
#if defined(__clang__)
    if (is_ptr_aligned(p, 16u)) return *reinterpret_cast<const ActivationVector *>(p);
    return {p[0], p[1], p[2], p[3]};
#else
    ActivationVector v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

// The full-tile path guarantees 16-byte alignment for both W and its LDS destination.
FH_HD WeightVector nt_load_u128(const uint16_t *p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_nontemporal_load(reinterpret_cast<const WeightVector *>(p));
#elif defined(__clang__)
    return *reinterpret_cast<const WeightVector *>(p);
#else
    WeightVector v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#endif
}

FH_HD void store_u128(uint16_t *p, WeightVector v) {
#if defined(__clang__)
    *reinterpret_cast<WeightVector *>(p) = v;
#else
    std::memcpy(p, &v, sizeof(v));
#endif
}

FH_HD bool ranges_overlap(const void *a, uint64_t an, const void *b, uint64_t bn) {
    if (!a || !b || an == 0ull || bn == 0ull) return false;
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    return (ua < ub) ? (uint64_t(ub - ua) < an) : (uint64_t(ua - ub) < bn);
}

FH_HD uint32_t f32_to_bits(float x) {
    return __builtin_bit_cast(uint32_t, x);
}

FH_HD float bits_to_f32(uint32_t u) {
    return __builtin_bit_cast(float, u);
}

FH_HD float bf16_to_f32(uint16_t b) {
    return bits_to_f32(uint32_t(b) << 16);
}

FH_HD bool is_finite_f32(float f) {
    return (f32_to_bits(f) & 0x7F800000u) != 0x7F800000u;
}

FH_HD bool is_neg_inf_f32(float f) {
    return f32_to_bits(f) == 0xFF800000u;
}

FH_HD bool is_finite_bf16(uint16_t b) {
    return (b & 0x7F80u) != 0x7F80u;
}

FH_HD uint32_t bf16x2_nonfinite_bit(uint32_t pair) {
    return uint32_t(((pair & 0x00007F80u) == 0x00007F80u) |
                    ((pair & 0x7F800000u) == 0x7F800000u));
}

FH_HD float strict_f32_add(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    volatile float s = a + b;
    return s;
#endif
}

FH_HD float strict_f32_fma(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
#else
    return fmaf(a, b, c);
#endif
}

// Total-order 64-bit greedy key for any finite FP32 value (plus +-Inf; NaN forbidden).
// Canonicalizes -0.0f -> +0.0f so -0.0f == +0.0f and smaller local_id wins ties.
// Use all 32 ID bits because each shard exceeds 65,535 rows.
// Because ordered >= 0x007FFFFFu for all non-NaN floats, key == 0ULL is an exact empty sentinel.
FH_HD uint64_t encode_greedy_key(float v, uint32_t local_id) {
    uint32_t u = f32_to_bits(v);
    if (u == 0x80000000u) u = 0u;
    const uint32_t ordered = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (uint64_t(ordered) << 32) | uint64_t(~local_id);
}

FH_HD bool decode_greedy_key(uint64_t key, uint32_t col_off, uint32_t &token_out, float &val_out) {
    if (key == kEmptyGreedyKey) {
        token_out = kPickError;
        val_out = bits_to_f32(0xFF800000u); // -INFINITY
        return false;
    }
    const uint32_t local_id = ~static_cast<uint32_t>(key & 0xFFFFFFFFull);
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t raw_bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    val_out = bits_to_f32(raw_bits);
    token_out = col_off + local_id;
    return true;
}

FH_HD constexpr uint32_t head_grid_x(uint32_t n_local, uint32_t rows_per_wave = 4u) {
    if (n_local == 0u || (rows_per_wave != 1u && rows_per_wave != 2u && rows_per_wave != 4u))
        return 0u;
    return ceil_div_u32(n_local, kWavesPerBlock * rows_per_wave);
}

FH_HD constexpr uint32_t head_lds_bytes(uint32_t max_rows, uint32_t rows_per_wave, LoadMode mode) {
    const uint32_t x_bytes = max_rows * kTileK * kF32Bytes;
    const uint32_t w_bytes = (mode == LoadMode::kVec128Lds)
                                 ? (kWavesPerBlock * rows_per_wave * kTileK * kBf16Bytes)
                                 : 0u;
    const uint32_t red_bytes = max_rows * kWavesPerBlock * uint32_t(sizeof(uint64_t)) +
                               max_rows * uint32_t(sizeof(uint32_t));
    return x_bytes + w_bytes + red_bytes;
}

// Prelaunch validation (strict, fail-closed, overflow-checked, anti-alias, zero leakage).
inline uint32_t validate_head_launch(const HeadLaunchParams &p, bool &all_greedy_out,
                                     int warp_size = kWaveSize) {
    all_greedy_out = false;
    if (warp_size != int(kWaveSize)) return kErrLaunchContract;
    if (p.n_local == 0u || p.k_dim == 0u || p.k_dim > (1u << 24) || p.vocab_total == 0u ||
        p.col_off > p.vocab_total || p.n_local > p.vocab_total - p.col_off ||
        p.x_num_rows == 0u || p.out_slots_cap == 0u || p.out_slots_cap > kMaxBatchRows) {
        return kErrInvalidDim;
    }
    if (p.rows_per_wave != 1u && p.rows_per_wave != 2u && p.rows_per_wave != 4u) {
        return kErrLaunchContract;
    }
    if (p.table.num_rows == 0u || p.table.num_rows > kMaxBatchRows) {
        return kErrInvalidDim;
    }
    if (!is_ptr_aligned(p.d_err, 4u) || !is_ptr_aligned(p.d_row_err, 4u)) {
        return kErrLaunchContract;
    }
    if (!is_ptr_aligned(p.w_bf16, 2u) || !is_ptr_aligned(p.x_f32, 4u) ||
        !is_ptr_aligned(p.partial_keys, 8u) || !is_ptr_aligned(p.out_tokens, 4u) ||
        !is_ptr_aligned(p.out_scores, 4u)) {
        return kErrLaunchContract;
    }

    const uint32_t gx = head_grid_x(p.n_local, p.rows_per_wave);
    if (gx == 0u || p.partial_stride < gx) return kErrLaunchContract;

    uint32_t active = 0u;
    uint32_t full_cnt = 0u;
    bool need_corr = false;
    uint32_t used_out_slot_mask = 0u;

    for (uint32_t r = 0u; r < p.table.num_rows; ++r) {
        const HeadSeqRowDesc &d = p.table.rows[r];
        if (d.reserved != 0u) return kErrLaunchContract;
        const uint8_t m_raw = static_cast<uint8_t>(d.mode);
        const uint8_t c_raw = static_cast<uint8_t>(d.corr_kind);
        if (m_raw > static_cast<uint8_t>(RowMode::kFullLogits) ||
            c_raw > static_cast<uint8_t>(CorrKind::kGrammarMaskAllowNegInf)) {
            return kErrLaunchContract;
        }
        if (d.mode == RowMode::kInactive) continue;
        ++active;
        if (d.mode == RowMode::kFullLogits) ++full_cnt;
        if (d.src_row_index >= p.x_num_rows) return kErrInvalidDim;
        if (d.out_slot >= p.out_slots_cap) return kErrInvalidDim;
        const uint32_t slot_bit = 1u << d.out_slot;
        if ((used_out_slot_mask & slot_bit) != 0u) {
            // Two active rows aliasing the same out_slot causes cross-sequence leakage!
            return kErrLaunchContract;
        }
        used_out_slot_mask |= slot_bit;
        if (d.corr_kind != CorrKind::kNone) {
            need_corr = true;
            if (d.corr_slot >= p.corr_num_slots) return kErrInvalidDim;
        }
    }
    if (active == 0u) return kErrInvalidDim;
    all_greedy_out = (full_cnt == 0u);

    if (need_corr) {
        if (!is_ptr_aligned(p.corr_f32, 4u) || p.corr_num_slots == 0u || p.corr_stride < p.n_local)
            return kErrLaunchContract;
    }
    if (!all_greedy_out || p.logits_f32) {
        if (!is_ptr_aligned(p.logits_f32, 4u) || p.logit_stride < p.n_local)
            return kErrLaunchContract;
    }

    // Overflow-checked byte spans + non-aliasing checks between outputs and inputs.
    uint64_t w_elems = 0, w_bytes = 0, x_elems = 0, x_bytes = 0;
    uint64_t pk_elems = 0, pk_bytes = 0, tok_bytes = 0, sc_bytes = 0, re_bytes = 0;
    if (!checked_mul_u64(p.n_local, p.k_dim, w_elems) || !checked_mul_u64(w_elems, kBf16Bytes, w_bytes) ||
        !checked_mul_u64(p.x_num_rows, p.k_dim, x_elems) || !checked_mul_u64(x_elems, kF32Bytes, x_bytes) ||
        !checked_mul_u64(p.out_slots_cap, p.partial_stride, pk_elems) || !checked_mul_u64(pk_elems, 8u, pk_bytes) ||
        !checked_mul_u64(p.out_slots_cap, 4u, tok_bytes) || !checked_mul_u64(p.out_slots_cap, 4u, sc_bytes) ||
        !checked_mul_u64(p.out_slots_cap, 4u, re_bytes)) {
        return kErrInvalidDim;
    }
    uint64_t corr_bytes = 0;
    if (need_corr) {
        uint64_t ce = 0;
        if (!checked_mul_u64(p.corr_num_slots, p.corr_stride, ce) ||
            !checked_mul_u64(ce, kF32Bytes, corr_bytes)) {
            return kErrInvalidDim;
        }
    }
    uint64_t log_bytes = 0;
    if (p.logits_f32) {
        uint64_t le = 0;
        if (!checked_mul_u64(p.out_slots_cap, p.logit_stride, le) ||
            !checked_mul_u64(le, kF32Bytes, log_bytes)) {
            return kErrInvalidDim;
        }
    }

    struct Span { const void *ptr; uint64_t bytes; };
    const Span outputs[] = {
        {p.partial_keys, pk_bytes}, {p.out_tokens, tok_bytes}, {p.out_scores, sc_bytes},
        {p.d_err, sizeof(uint32_t)}, {p.d_row_err, re_bytes}, {p.logits_f32, log_bytes}
    };
    for (const auto &dst : outputs) {
        if (ranges_overlap(dst.ptr, dst.bytes, p.w_bf16, w_bytes) ||
            ranges_overlap(dst.ptr, dst.bytes, p.x_f32, x_bytes) ||
            ranges_overlap(dst.ptr, dst.bytes, p.corr_f32, corr_bytes))
            return kErrLaunchContract;
        for (const Span *prev = outputs; prev != &dst; ++prev) {
            if (ranges_overlap(dst.ptr, dst.bytes, prev->ptr, prev->bytes))
                return kErrLaunchContract;
        }
    }
    return kErrNone;
}

// Estimated traffic assuming aligned full tiles and cache-resident activations.
inline HeadTrafficReport compute_traffic_report(const HeadLaunchParams &p) {
    HeadTrafficReport rep{};
    const uint32_t rpb = kWavesPerBlock * p.rows_per_wave;
    const uint32_t gx = head_grid_x(p.n_local, p.rows_per_wave);
    uint32_t active = 0u, full_cnt = 0u, greedy_cnt = 0u;
    for (uint32_t r = 0u; r < p.table.num_rows && r < kMaxBatchRows; ++r) {
        if (p.table.rows[r].mode == RowMode::kFullLogits) {
            ++active;
            ++full_cnt;
        } else if (p.table.rows[r].mode == RowMode::kGreedyOnly) {
            ++active;
            ++greedy_cnt;
        }
    }
    const uint32_t full_tiles = p.k_dim / kTileK;
    const uint32_t tail_k = p.k_dim % kTileK;
    const uint32_t tail_u16_steps = ceil_div_u32(tail_k, kWaveSize);

    rep.grid_x = gx;
    rep.rows_per_block = rpb;
    rep.active_rows = active;
    rep.full_logit_rows = full_cnt;
    rep.greedy_only_rows = greedy_cnt;
    rep.all_greedy = (active > 0u && full_cnt == 0u);
    rep.lds_bytes_per_wg = head_lds_bytes(p.table.num_rows <= 1u ? 1u : kMaxBatchRows,
                                          p.rows_per_wave, p.load_mode);

    rep.dram_unique_w_bytes = uint64_t(p.n_local) * p.k_dim * kBf16Bytes;
    rep.shard_exceeds_32mib_mall = (rep.dram_unique_w_bytes > kMallBytesBin);
    rep.l2_unique_x_bytes = uint64_t(active) * p.k_dim * kF32Bytes;
    rep.l2_aggregate_x_req_bytes = uint64_t(gx) * active * p.k_dim * kF32Bytes;

    // Each wave reads lds_x once per step and shares xv[0..active-1] across all rows_per_wave rows!
    rep.lds_x_read_bytes = uint64_t(gx) * kWavesPerBlock * active * p.k_dim * kF32Bytes;
    rep.lds_w_rw_bytes = (p.load_mode == LoadMode::kVec128Lds)
                             ? (2ull * rep.dram_unique_w_bytes)
                             : 0ull;

    rep.out_full_logit_write_bytes = uint64_t(full_cnt) * p.n_local * kF32Bytes;
    rep.out_greedy_partial_write_bytes = uint64_t(active) * gx * sizeof(uint64_t);

    if (p.load_mode == LoadMode::kVec128Lds) {
        rep.w_vmem_wave_insts = uint64_t(p.n_local) * (uint64_t(full_tiles) + tail_u16_steps);
    } else {
        rep.w_vmem_wave_insts = uint64_t(p.n_local) * ceil_div_u32(p.k_dim, kWaveSize);
    }
    // Cooperative float4 X loads: 256 floats / 4 = 64 float4 per active row per full tile = 2 wave-insts!
    const uint64_t x_inst_per_full_tile = uint64_t(active) * 2u;
    const uint64_t x_inst_tail = tail_k ? (uint64_t(active) * ceil_div_u32(tail_k, kWaveSize)) : 0u;
    rep.x_vmem_wave_insts = uint64_t(gx) * (uint64_t(full_tiles) * x_inst_per_full_tile + x_inst_tail);
    return rep;
}

// Host exact wave32 reduction (matches gfx1151 XOR exchange 16->8->4->2->1 bit-for-bit on lane 0).
inline float host_reduce_wave32_xor(const float (&lanes_in)[kWaveSize]) {
    float v[kWaveSize];
    for (uint32_t i = 0u; i < kWaveSize; ++i) v[i] = lanes_in[i];
    for (uint32_t off = 16u; off != 0u; off >>= 1) {
        float nv[kWaveSize];
        for (uint32_t l = 0u; l < kWaveSize; ++l) {
            nv[l] = strict_f32_add(v[l], v[l ^ off]);
        }
        for (uint32_t l = 0u; l < kWaveSize; ++l) v[l] = nv[l];
    }
    return v[0];
}

// Bit-exact host C++20 emulator mirroring flash_head_bf16_kernel + flash_head_greedy_finalize_kernel.
inline uint32_t emulate_flash_head_bf16(const HeadLaunchParams &p) {
    bool all_greedy = false;
    const uint32_t v_err = validate_head_launch(p, all_greedy);
    // Even the error flag may alias an input or output on validation failure.
    if (v_err != kErrNone) return v_err;

    const uint32_t rpb = kWavesPerBlock * p.rows_per_wave;
    const uint32_t gx = head_grid_x(p.n_local, p.rows_per_wave);

    uint32_t global_err = *p.d_err;
    uint32_t row_err_local[kMaxBatchRows]{};
    for (uint32_t s = 0u; s < p.out_slots_cap; ++s) row_err_local[s] = p.d_row_err[s];

    // Stage 1: Exact workgroup / wave / K-tile / lane simulation.
    for (uint32_t bx = 0u; bx < gx; ++bx) {
        uint64_t block_best[kMaxBatchRows]{};
        for (uint32_t r = 0u; r < kMaxBatchRows; ++r) block_best[r] = kEmptyGreedyKey;

        // Pre-scan active X rows for non-finite inputs (mirrors cooperative lds_x load check).
        bool x_row_bad[kMaxBatchRows]{};
        for (uint32_t r = 0u; r < p.table.num_rows; ++r) {
            const HeadSeqRowDesc &d = p.table.rows[r];
            if (d.mode == RowMode::kInactive) continue;
            const float *xr = p.x_f32 + size_t(d.src_row_index) * p.k_dim;
            for (uint32_t k = 0u; k < p.k_dim; ++k) {
                if (!is_finite_f32(xr[k])) {
                    x_row_bad[r] = true;
                    break;
                }
            }
        }

        for (uint32_t wave = 0u; wave < kWavesPerBlock; ++wave) {
            const uint32_t base_v = bx * rpb + wave * p.rows_per_wave;
            for (uint32_t rr = 0u; rr < p.rows_per_wave; ++rr) {
                const uint32_t local_v = base_v + rr;
                if (local_v >= p.n_local) continue;
                const uint16_t *wr = p.w_bf16 + size_t(local_v) * p.k_dim;

                float acc[kMaxBatchRows][kWaveSize]{};
                bool w_bad = false;

                for (uint32_t kt = 0u; kt < p.k_dim; kt += kTileK) {
                    const uint32_t tlen = (p.k_dim - kt < kTileK) ? (p.k_dim - kt) : kTileK;
                    const uint32_t nfull = tlen >> 5;
                    const uint32_t rem = tlen & 31u;

                    if (p.load_mode == LoadMode::kVec128Lds) {
                        for (uint32_t j = 0u; j < tlen; ++j) {
                            if (!is_finite_bf16(wr[kt + j])) w_bad = true;
                        }
                    }

                    for (uint32_t step = 0u; step < nfull; ++step) {
                        for (uint32_t lane = 0u; lane < kWaveSize; ++lane) {
                            const uint32_t k = kt + (step << 5) + lane;
                            const uint16_t wu = wr[k];
                            if (p.load_mode == LoadMode::kDirectU16 && !is_finite_bf16(wu))
                                w_bad = true;
                            const float wf = bf16_to_f32(wu);
                            for (uint32_t r = 0u; r < p.table.num_rows; ++r) {
                                const HeadSeqRowDesc &d = p.table.rows[r];
                                if (d.mode == RowMode::kInactive) continue;
                                const float xv = p.x_f32[size_t(d.src_row_index) * p.k_dim + k];
                                acc[r][lane] = strict_f32_fma(wf, xv, acc[r][lane]);
                            }
                        }
                    }
                    if (rem != 0u) {
                        for (uint32_t lane = 0u; lane < rem; ++lane) {
                            const uint32_t k = kt + (nfull << 5) + lane;
                            const uint16_t wu = wr[k];
                            if (p.load_mode == LoadMode::kDirectU16 && !is_finite_bf16(wu))
                                w_bad = true;
                            const float wf = bf16_to_f32(wu);
                            for (uint32_t r = 0u; r < p.table.num_rows; ++r) {
                                const HeadSeqRowDesc &d = p.table.rows[r];
                                if (d.mode == RowMode::kInactive) continue;
                                const float xv = p.x_f32[size_t(d.src_row_index) * p.k_dim + k];
                                acc[r][lane] = strict_f32_fma(wf, xv, acc[r][lane]);
                            }
                        }
                    }
                }

                if (w_bad) global_err |= kErrNonFiniteWeight;

                for (uint32_t r = 0u; r < p.table.num_rows; ++r) {
                    const HeadSeqRowDesc &d = p.table.rows[r];
                    if (d.mode == RowMode::kInactive) continue;

                    uint32_t err_bits = 0u;
                    if (w_bad) err_bits |= kErrNonFiniteWeight;
                    if (x_row_bad[r]) err_bits |= kErrNonFiniteInput;

                    const float dot = host_reduce_wave32_xor(acc[r]);
                    if (!is_finite_f32(dot)) err_bits |= kErrNonFiniteLogit;

                    float val = dot;
                    bool grammar_masked = false;
                    if (err_bits == 0u && d.corr_kind != CorrKind::kNone) {
                        const float c = p.corr_f32[size_t(d.corr_slot) * p.corr_stride + local_v];
                        if (d.corr_kind == CorrKind::kGrammarMaskAllowNegInf && is_neg_inf_f32(c)) {
                            val = c; // exact -INFINITY mask, legal
                            grammar_masked = true;
                        } else if (!is_finite_f32(c)) {
                            err_bits |= kErrNonFiniteCorrection;
                        } else {
                            val = strict_f32_add(dot, c);
                            if (!is_finite_f32(val)) err_bits |= kErrNonFiniteLogit;
                        }
                    }

                    if (err_bits != 0u) {
                        row_err_local[d.out_slot] |= err_bits;
                        if ((err_bits & ~kErrGlobalMask) != 0u) global_err |= kErrRowFaultPresent;
                        continue; // fail-closed: suppress corrupt logit write and greedy entry
                    }

                    if (!all_greedy && d.mode == RowMode::kFullLogits) {
                        p.logits_f32[size_t(d.out_slot) * p.logit_stride + local_v] = val;
                    }
                    if (!grammar_masked) {
                        const uint64_t key = encode_greedy_key(val, local_v);
                        if (key > block_best[r]) block_best[r] = key;
                    }
                }
            }
        }

        for (uint32_t r = 0u; r < p.table.num_rows; ++r) {
            const HeadSeqRowDesc &d = p.table.rows[r];
            if (d.mode == RowMode::kInactive) continue;
            p.partial_keys[size_t(d.out_slot) * p.partial_stride + bx] = block_best[r];
        }
    }

    // Stage 2: Deterministic finalize over grid_x 64-bit partials (zero cross-WG atomics).
    for (uint32_t r = 0u; r < p.table.num_rows; ++r) {
        const HeadSeqRowDesc &d = p.table.rows[r];
        if (d.mode == RowMode::kInactive) continue;
        const uint32_t slot = d.out_slot;
        const bool global_bad = (global_err & kErrGlobalMask) != 0u;
        const bool row_bad = (row_err_local[slot] != 0u);
        if (global_bad || row_bad) {
            p.out_tokens[slot] = kPickError;
            p.out_scores[slot] = bits_to_f32(0xFF800000u);
            continue;
        }
        uint64_t best = kEmptyGreedyKey;
        const uint64_t *pk = p.partial_keys + size_t(slot) * p.partial_stride;
        for (uint32_t bx = 0u; bx < gx; ++bx) {
            if (pk[bx] > best) best = pk[bx];
        }
        uint32_t tok = kPickError;
        float score = bits_to_f32(0xFF800000u);
        if (!decode_greedy_key(best, p.col_off, tok, score)) {
            row_err_local[slot] |= kErrAllMasked;
            global_err |= kErrRowFaultPresent;
            p.out_tokens[slot] = kPickError;
            p.out_scores[slot] = bits_to_f32(0xFF800000u);
        } else {
            p.out_tokens[slot] = tok;
            p.out_scores[slot] = score;
        }
    }

    *p.d_err = global_err;
    for (uint32_t s = 0u; s < p.out_slots_cap; ++s) p.d_row_err[s] = row_err_local[s];
    return global_err;
}

} // namespace flash_head

#undef FH_HD
