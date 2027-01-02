// D143: privacy-preserving bounded W2-input aggregate counter (host + device core).
// POD only, O(1) streaming state, no masks/values/identities persisted.
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__)
#define W2A_HD __device__ __forceinline__
#elif defined(__CUDACC__)
#define W2A_HD __host__ __device__ __forceinline__
#else
#define W2A_HD inline
#endif

namespace w2agg {

inline constexpr uint32_t kMaxC = 8u;
inline constexpr uint32_t kMaxSlots = 40u;
inline constexpr uint32_t kRunBuckets = 8u;
inline constexpr uint32_t kMagic = 0x32374157u;  // "WA72" little-endian
inline constexpr uint32_t kVersion = 1u;

enum : uint16_t {
    kEFlagOverflow = 1u << 0,
    kEFlagBlockReject = 1u << 1,
    kEFlagNonFinite = 1u << 2,
    kEFlagShape = 1u << 3,
};

enum : uint16_t {
    kDFlagSealed = 1u << 0,
    kDFlagAnyOverflow = 1u << 1,
    kDFlagAnyReject = 1u << 2,
    kDFlagAnyNonFinite = 1u << 3,
};

enum : uint32_t {
    kErrNone = 0u,
    kErrNull = 1u << 0,
    kErrStale = 1u << 1,
    kErrSlot = 1u << 2,
    kErrC = 1u << 3,
    kErrK = 1u << 4,
    kErrBlockOrder = 1u << 5,
    kErrBlockCount = 1u << 6,
    kErrMissingSlot = 1u << 7,
    kErrInProgress = 1u << 8,
    kErrBadMagic = 1u << 9,
    kErrUnsealed = 1u << 10,
    kErrChecksum = 1u << 11,
    kErrInvariant = 1u << 12,
    kErrNotOpen = 1u << 13,
    kErrZeroBytes = 1u << 14,
    kErrOverflow = 1u << 15,
};

// Persisted per-slot aggregate. 90 B, bounded for K<=65535 (occ/A/H/max) and
// K*C<=65535 (sumpos/negzero/nonfinite); saturation sets kEFlagOverflow.
struct alignas(2) W2AggEntry {
    uint16_t occ[kMaxC + 1u];     // columns active in exactly r positions, r=0..C
    uint16_t run_act[kRunBuckets];// active-run length buckets: 1,2,3,4-7,8-15,16-31,32-63,64+
    uint16_t run_zero[kRunBuckets];// dead-run length buckets, same edges
    uint16_t A;                   // union active columns
    uint16_t sumpos;              // sum over positions of active columns (overlap=sumpos-A)
    uint16_t H8, H16, H32;        // nonempty aligned groups of 8/16/32 columns
    uint16_t F8, F32;             // full aligned groups of 8/32 columns
    uint16_t runs_act, runs_zero; // number of maximal active / dead runs
    uint16_t max_act, max_zero;   // longest active / dead run (exact)
    uint16_t negzero_pos;         // (pos,col) operands == -0.0
    uint16_t nonfinite_pos;       // (pos,col) operands with exp==255
    uint16_t blocks;              // 32-col blocks folded (== K/32)
    uint16_t reject_blocks;       // blocks rejected by native block quant (MXFP8)
    uint16_t flags;               // kEFlag*
    uint8_t C;                    // active token positions 0..8
    uint8_t slot;                 // ordinal expert slot 0..39 (no expert id)
    uint16_t reserved;            // always 0
};
static_assert(sizeof(W2AggEntry) == 86u, "bounded entry layout");
static_assert(offsetof(W2AggEntry, reserved) + 2u == sizeof(W2AggEntry), "packed");

// Persisted dispatch aggregate, fixed <= 40 slots + header. No pointers.
struct W2AggDispatch {
    uint32_t magic;
    uint32_t version;
    uint32_t epoch;               // caller generation / dispatch identity ordinal
    uint32_t seq;                 // dispatch sequence (monotonic per buffer)
    uint32_t K;                   // columns per entry (multiple of 32)
    uint32_t U;                   // sealed slots used (0..40)
    uint32_t state;               // 0=empty/closed, 1=open, 2=sealed
    uint64_t started_mask;        // bit z set between begin_entry and end_entry
    uint64_t seen_mask;           // bit z set after end_entry
    uint16_t C_hist[kMaxC + 1u];  // number of slots with C=r
    uint16_t flags;               // kDFlag*
    uint16_t header_reserved[3];
    uint32_t union_A_sum;
    uint32_t sumpos_sum;
    uint32_t H32_sum;
    uint32_t runs_act_sum, runs_zero_sum;
    uint64_t checksum;            // FNV-1a over bytes [0, offsetof(checksum))
    W2AggEntry e[kMaxSlots];
};
static_assert(sizeof(W2AggDispatch) <= 3840u, "bounded dispatch <= 3.75 KiB");
static_assert(offsetof(W2AggDispatch, checksum) + sizeof(uint64_t) ==
                  offsetof(W2AggDispatch, e),
              "checksum immediately precedes entries");

// Transient per-slot fold state (never persisted).
struct W2AggFoldState {
    W2AggEntry e;
    uint16_t cur_len;
    uint8_t cur_kind;  // 0 none, 1 active, 2 dead
    uint8_t pad0;
    uint16_t next_g;
    uint16_t expected_g;
    uint32_t err;
};

// ---------------- bit / rounding helpers (host + device) ----------------
W2A_HD uint32_t f32_to_bits(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    return u;
}
W2A_HD float bits_to_f32(uint32_t u) {
    float x;
    __builtin_memcpy(&x, &u, 4);
    return x;
}
W2A_HD uint16_t f32_bits_to_bf16_bits_rne(uint32_t u) {
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;  // canonical qNaN
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
W2A_HD uint32_t bf16_bits_to_f32_bits(uint16_t b) { return uint32_t(b) << 16; }
W2A_HD bool bits_is_zero_any_sign(uint32_t u) { return (u & 0x7fffffffu) == 0u; }
W2A_HD bool bits_is_negzero(uint32_t u) { return u == 0x80000000u; }
W2A_HD bool bits_is_nonfinite(uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u; }

// UE8M0 dynamic activation scale for a finite positive peak (matches
// prior/w2_skip_model.cpp activation_scale_hm / inverse_scale_hm).
W2A_HD uint32_t w2a_activation_scale_bits(float peak) {
    uint32_t u = f32_to_bits(peak);
    return ((u + 0x1fffffu) & 0x7f800000u) - (8u << 23);
}
W2A_HD uint32_t w2a_inverse_scale_bits(uint32_t sbits) {
    return (254u << 23) - sbits;
}
// E4M3 round-to-nearest-even via FP32 add/sub trick; returns upper 16 bits
// (BF16 representation of the E4M3 value, sign preserved).
W2A_HD uint16_t w2a_round_e4m3_hi16(float x) {
    const uint32_t xb = f32_to_bits(x);
    const float mag = bits_to_f32(xb & 0x7fffffffu);
    const uint32_t ab = f32_to_bits(mag);
    const uint32_t min_ab = (ab > 0x3c800000u) ? ab : 0x3c800000u;  // fmax(mag, 2^-6)
    const uint32_t exponent = min_ab & 0x7f800000u;
    const float bias = bits_to_f32(exponent + (20u << 23));
    const float rounded = (mag + bias) - bias;
    return uint16_t((f32_to_bits(rounded) | (xb & 0x80000000u)) >> 16);
}
W2A_HD uint32_t w2a_round_e4m3_f32_bits(float x) {
    return bf16_bits_to_f32_bits(w2a_round_e4m3_hi16(x));
}

// Per-32 dynamic MXFP8 block quantizer (prior/w2_skip_model.cpp:212-228).
// in32 are BF16-valued f32 operand bits (exact MoE activation rounded to BF16).
// Returns false and copies in32 unchanged if any element is Inf/NaN (block
// rejected by quant_pair/quant_strip).
W2A_HD bool mxfp8_block_round32(const uint32_t* in32, uint32_t* out32) {
    uint32_t high = 0u;
    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint32_t v = in32[j];
        if ((v & 0x7f800000u) == 0x7f800000u) {
            for (uint32_t q = 0u; q < 32u; ++q) out32[q] = in32[q];
            return false;
        }
        const uint32_t h = (v & 0x7fffffffu) >> 16u;
        if (h > high) high = h;
    }
    const float peak = bits_to_f32(high << 16u);
    const float clamped_peak = (peak < 1.0e-4f) ? 1.0e-4f : peak;
    const uint32_t sbits = w2a_activation_scale_bits(clamped_peak);
    const float inv = bits_to_f32(w2a_inverse_scale_bits(sbits));
    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint32_t bits = w2a_round_e4m3_f32_bits(bits_to_f32(in32[j]) * inv);
        out32[j] = bits;
    }
    return true;
}

// ---------------- bounded checked-add helpers ----------------
W2A_HD void sat_add_u16(uint16_t& f, uint32_t add, uint32_t& err) {
    const uint32_t s = uint32_t(f) + add;
    if (s > 0xffffu) {
        f = 0xffffu;
        err |= kErrOverflow;
    } else {
        f = uint16_t(s);
    }
}
W2A_HD void max_u16(uint16_t& f, uint32_t v) {
    if (v > uint32_t(f)) f = uint16_t(v > 0xffffu ? 0xffffu : v);
}

W2A_HD uint32_t run_bucket(uint32_t len) {
    if (len <= 3u) return len - 1u;
    if (len <= 7u) return 3u;
    if (len <= 15u) return 4u;
    if (len <= 31u) return 5u;
    if (len <= 63u) return 6u;
    return 7u;
}

// ---------------- fold one 32-column block ----------------
// occ_hist[r] = number of columns in this block active in exactly r positions.
// union_w = bitwise OR of per-position active words.  negz_any/nonfin_any are
// union words; negz_n/nonfin_n are scalar (pos,col) counts for this block.
// reject = native block-quant rejected a token block (nonfinite).
W2A_HD void fold32_hist(W2AggFoldState& st, uint32_t union_w,
                        const uint16_t occ_hist[kMaxC + 1u], uint16_t negz_n,
                        uint16_t nonfin_n, uint8_t reject) {
    if (st.pad0 == 0u || st.next_g >= st.expected_g) {
        st.err |= kErrBlockOrder;
        return;
    }
    W2AggEntry& e = st.e;
    // occ + A/sumpos
    uint32_t occ_sum = 0u;
    uint32_t pos_sum = 0u;
    for (uint32_t r = 0u; r <= kMaxC; ++r) {
        const uint32_t c = occ_hist[r];
        occ_sum += c;
        pos_sum += r * c;
        sat_add_u16(e.occ[r], c, st.err);
    }
    if (occ_sum != 32u) st.err |= kErrInvariant;
    sat_add_u16(e.A, uint32_t(__builtin_popcount(union_w)), st.err);
    sat_add_u16(e.sumpos, pos_sum, st.err);
    // aligned groups of 8/16/32
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t w8 = (union_w >> (s * 8u)) & 0xffu;
        if (w8 != 0u) sat_add_u16(e.H8, 1u, st.err);
        if (w8 == 0xffu) sat_add_u16(e.F8, 1u, st.err);
    }
    if ((union_w & 0xffffu) != 0u) sat_add_u16(e.H16, 1u, st.err);
    if ((union_w >> 16u) != 0u) sat_add_u16(e.H16, 1u, st.err);
    if (union_w != 0u) {
        sat_add_u16(e.H32, 1u, st.err);
        if (union_w == 0xffffffffu) sat_add_u16(e.F32, 1u, st.err);
    }
    // runs: sequential 32-bit scan; one open run carried across blocks.
    for (uint32_t j = 0u; j < 32u; ++j) {
        const uint32_t kind = ((union_w >> j) & 1u) ? 1u : 2u;
        if (kind != uint32_t(st.cur_kind)) {
            if (st.cur_kind != 0u) {
                const uint32_t b = run_bucket(st.cur_len);
                if (st.cur_kind == 1u) {
                    sat_add_u16(e.run_act[b], 1u, st.err);
                    max_u16(e.max_act, st.cur_len);
                } else {
                    sat_add_u16(e.run_zero[b], 1u, st.err);
                    max_u16(e.max_zero, st.cur_len);
                }
            }
            if (kind == 1u) sat_add_u16(e.runs_act, 1u, st.err);
            else sat_add_u16(e.runs_zero, 1u, st.err);
            st.cur_kind = uint8_t(kind);
            st.cur_len = 1u;
        } else {
            ++st.cur_len;
        }
    }
    sat_add_u16(e.negzero_pos, negz_n, st.err);
    sat_add_u16(e.nonfinite_pos, nonfin_n, st.err);
    sat_add_u16(e.blocks, 1u, st.err);
    if (reject != 0u) {
        sat_add_u16(e.reject_blocks, 1u, st.err);
        e.flags |= kEFlagBlockReject;
    }
    if (nonfin_n != 0u) e.flags |= kEFlagNonFinite;
    ++st.next_g;
}

// Word form: derive occupancy histogram with a 4-bit bit-sliced adder
// (ripple-carry across the 32 column lanes), then fold.
W2A_HD void fold32_words(W2AggFoldState& st, const uint32_t act[kMaxC],
                         uint32_t C, uint32_t negz_n, uint32_t nonfin_n,
                         uint8_t reject) {
    uint32_t union_w = 0u;
    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;  // occupancy bit-planes per lane
    for (uint32_t t = 0u; t < C; ++t) {
        const uint32_t x = act[t];
        union_w |= x;
        const uint32_t c0 = b0 & x;
        b0 ^= x;
        const uint32_t c1 = b1 & c0;
        b1 ^= c0;
        const uint32_t c2 = b2 & c1;
        b2 ^= c1;
        b3 ^= c2;
    }
    uint16_t hist[kMaxC + 1u];
    for (uint32_t r = 0u; r <= kMaxC; ++r) {
        uint32_t m = 0xffffffffu;
        m &= (r & 1u) ? b0 : ~b0;
        m &= (r & 2u) ? b1 : ~b1;
        m &= (r & 4u) ? b2 : ~b2;
        m &= (r & 8u) ? b3 : ~b3;
        if (r == 0u) m &= ~union_w;
        else m &= union_w;
        hist[r] = uint16_t(__builtin_popcount(m));
    }
    fold32_hist(st, union_w, hist, uint16_t(negz_n), uint16_t(nonfin_n), reject);
}

// ---------------- entry / dispatch lifecycle ----------------
W2A_HD uint32_t entry_begin(W2AggFoldState& st, uint32_t slot, uint32_t C,
                            uint32_t K) {
    if (C > kMaxC) return kErrC;
    if (K == 0u || (K % 32u) != 0u || (K / 32u) > 0xffffu) return kErrK;
    {
        uint8_t* q = reinterpret_cast<uint8_t*>(&st);
        for (size_t i = 0; i < sizeof(st); ++i) q[i] = 0u;
    }
    st.expected_g = uint16_t(K / 32u);
    st.e.C = uint8_t(C);
    st.e.slot = uint8_t(slot);
    st.pad0 = 1u;  // started
    return kErrNone;
}

W2A_HD uint32_t entry_end(W2AggFoldState& st, W2AggEntry* dst) {
    if (dst == nullptr) return kErrNull;
    if (st.pad0 == 0u) return kErrStale;
    if (st.next_g != st.expected_g) {
        st.err |= kErrBlockCount;
    }
    // flush final open run
    if (st.cur_kind != 0u) {
        const uint32_t b = run_bucket(st.cur_len);
        if (st.cur_kind == 1u) {
            sat_add_u16(st.e.run_act[b], 1u, st.err);
            max_u16(st.e.max_act, st.cur_len);
        } else {
            sat_add_u16(st.e.run_zero[b], 1u, st.err);
            max_u16(st.e.max_zero, st.cur_len);
        }
        st.cur_kind = 0u;
        st.cur_len = 0u;
    }
    // invariant: occupancy columns == K, blocks == expected
    uint32_t cols = 0u;
    for (uint32_t r = 0u; r <= kMaxC; ++r) cols += st.e.occ[r];
    if (cols != uint32_t(st.expected_g) * 32u) st.err |= kErrInvariant;
    if (st.e.blocks != st.expected_g) st.err |= kErrInvariant;
    if (st.err & kErrOverflow) st.e.flags |= kEFlagOverflow;
    if ((st.err & kErrInvariant) || (st.err & kErrBlockCount))
        st.e.flags |= kEFlagShape;
    st.pad0 = 0u;
    *dst = st.e;
    return st.err & ~kErrOverflow;
}

W2A_HD size_t checksum_span() { return offsetof(W2AggDispatch, checksum); }

W2A_HD uint64_t dispatch_hash(const W2AggDispatch* d) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(d);
    for (size_t i = 0; i < checksum_span(); ++i) {
        h ^= uint64_t(base[i]);
        h *= 1099511628211ull;
    }
    const size_t eoff = offsetof(W2AggDispatch, e);
    for (size_t i = eoff; i < sizeof(W2AggDispatch); ++i) {
        h ^= uint64_t(base[i]);
        h *= 1099511628211ull;
    }
    return h;
}

W2A_HD uint32_t dispatch_begin(W2AggDispatch* d, uint32_t epoch, uint32_t seq,
                               uint32_t K) {
    if (d == nullptr) return kErrNull;
    if (K == 0u || (K % 32u) != 0u || (K / 32u) > 0xffffu) return kErrK;
    uint8_t* q = reinterpret_cast<uint8_t*>(d);
    for (size_t i = 0; i < sizeof(*d); ++i) q[i] = 0u;
    d->magic = kMagic;
    d->version = kVersion;
    d->epoch = epoch;
    d->seq = seq;
    d->K = K;
    d->state = 1u;  // open
    return kErrNone;
}

W2A_HD uint32_t entry_register(W2AggDispatch* d, uint32_t slot, uint32_t C) {
    if (d == nullptr) return kErrNull;
    if (d->magic != kMagic) return kErrBadMagic;
    if (d->state != 1u) return kErrStale;
    if (slot >= kMaxSlots) return kErrSlot;
    if (C > kMaxC) return kErrC;
    const uint64_t bit = 1ull << slot;
    if (d->started_mask & bit) return kErrInProgress;
    if (d->seen_mask & bit) return kErrStale;
    d->started_mask |= bit;
    return kErrNone;
}

W2A_HD uint32_t entry_commit(W2AggDispatch* d, uint32_t slot,
                             const W2AggEntry& e) {
    if (d == nullptr) return kErrNull;
    if (d->magic != kMagic) return kErrBadMagic;
    if (d->state != 1u) return kErrStale;
    if (slot >= kMaxSlots) return kErrSlot;
    const uint64_t bit = 1ull << slot;
    if (!(d->started_mask & bit)) return kErrStale;
    if (d->seen_mask & bit) return kErrStale;
    if (e.slot != uint8_t(slot)) return kErrSlot;
    d->e[slot] = e;
    d->started_mask &= ~bit;
    d->seen_mask |= bit;
    return kErrNone;
}

W2A_HD uint32_t dispatch_seal(W2AggDispatch* d, uint32_t U) {
    if (d == nullptr) return kErrNull;
    if (d->magic != kMagic) return kErrBadMagic;
    if (d->state != 1u) return kErrStale;
    if (U > kMaxSlots) return kErrSlot;
    if (d->started_mask != 0u) return kErrInProgress;
    const uint64_t want = (U == 0u) ? 0ull : ((1ull << U) - 1ull);
    if (d->seen_mask != want) return kErrMissingSlot;
    d->U = U;
    uint16_t chist[kMaxC + 1u] = {};
    uint32_t a_sum = 0u, sp_sum = 0u, h32_sum = 0u, ra_sum = 0u, rz_sum = 0u;
    uint16_t flags = 0u;
    for (uint32_t z = 0u; z < U; ++z) {
        const W2AggEntry& e = d->e[z];
        if (e.slot != uint8_t(z)) return kErrInvariant;
        if (e.C > kMaxC) return kErrInvariant;
        chist[e.C] = uint16_t(chist[e.C] + 1u);
        a_sum += e.A;
        sp_sum += e.sumpos;
        h32_sum += e.H32;
        ra_sum += e.runs_act;
        rz_sum += e.runs_zero;
        if (e.flags & kEFlagOverflow) flags |= kDFlagAnyOverflow;
        if (e.flags & kEFlagBlockReject) flags |= kDFlagAnyReject;
        if (e.flags & kEFlagNonFinite) flags |= kDFlagAnyNonFinite;
    }
    for (uint32_t r = 0u; r <= kMaxC; ++r) d->C_hist[r] = chist[r];
    d->union_A_sum = a_sum;
    d->sumpos_sum = sp_sum;
    d->H32_sum = h32_sum;
    d->runs_act_sum = ra_sum;
    d->runs_zero_sum = rz_sum;
    d->flags = uint16_t(flags | kDFlagSealed);
    d->state = 2u;  // sealed
    d->checksum = dispatch_hash(d);
    return kErrNone;
}

// Reader-side verification: checksum + magic/state + per-entry invariants +
// recomputed header totals + zero tail beyond U.
W2A_HD uint32_t dispatch_verify(const W2AggDispatch* d) {
    if (d == nullptr) return kErrNull;
    if (d->magic != kMagic || d->version != kVersion) return kErrBadMagic;
    if (d->state != 2u) return kErrUnsealed;
    if (d->checksum != dispatch_hash(d)) return kErrChecksum;
    if (d->U > kMaxSlots) return kErrSlot;
    if ((d->K % 32u) != 0u) return kErrInvariant;
    if (d->started_mask != 0u) return kErrInvariant;
    for (uint32_t i = 0u; i < 3u; ++i)
        if (d->header_reserved[i] != 0u) return kErrInvariant;
    if (!(d->flags & kDFlagSealed)) return kErrUnsealed;
    uint16_t chist[kMaxC + 1u] = {};
    uint32_t a_sum = 0u, sp_sum = 0u, h32_sum = 0u, ra_sum = 0u, rz_sum = 0u;
    uint16_t flags = uint16_t(d->flags & ~(kDFlagAnyOverflow | kDFlagAnyReject |
                                           kDFlagAnyNonFinite | kDFlagSealed));
    if (flags != 0u) return kErrInvariant;
    for (uint32_t z = 0u; z < d->U; ++z) {
        const W2AggEntry& e = d->e[z];
        if (e.slot != uint8_t(z) || e.reserved != 0u) return kErrInvariant;
        if (e.C == 0u || e.C > kMaxC) return kErrInvariant;
        if (e.blocks != d->K / 32u) return kErrInvariant;
        uint32_t cols = 0u, pos = 0u;
        for (uint32_t r = 0u; r <= kMaxC; ++r) {
            cols += e.occ[r];
            pos += r * e.occ[r];
            if (r > e.C && e.occ[r] != 0u) return kErrInvariant;
        }
        if (cols != d->K) return kErrInvariant;
        if (e.flags & kEFlagOverflow) {
            if (e.sumpos == 0xffffu ? pos < 0xffffu : false) return kErrInvariant;
            if (e.sumpos != 0xffffu && pos != e.sumpos) return kErrInvariant;
        } else if (pos != e.sumpos) {
            return kErrInvariant;
        }
        uint32_t oa = 0u;
        for (uint32_t r = 1u; r <= kMaxC; ++r) oa += e.occ[r];
        if (oa != e.A) return kErrInvariant;
        uint32_t ra_b = 0u, rz_b = 0u;
        for (uint32_t b = 0u; b < kRunBuckets; ++b) {
            ra_b += e.run_act[b];
            rz_b += e.run_zero[b];
            if (b == 0u && e.run_act[b] != 0u && e.max_act < 1u) return kErrInvariant;
        }
        if (ra_b != e.runs_act || rz_b != e.runs_zero) return kErrInvariant;
        if (e.runs_act + e.runs_zero > d->K) return kErrInvariant;
        if (e.max_act > d->K || e.max_zero > d->K) return kErrInvariant;
        if (e.H8 > d->K / 8u || e.H16 > d->K / 16u || e.H32 > d->K / 32u)
            return kErrInvariant;
        if (e.F8 > e.H8 || e.F32 > e.H32) return kErrInvariant;
        if (e.reject_blocks > e.blocks) return kErrInvariant;
        if (e.flags & ~(kEFlagOverflow | kEFlagBlockReject | kEFlagNonFinite |
                        kEFlagShape))
            return kErrInvariant;
        if ((e.runs_act == 0u) != (e.A == 0u)) return kErrInvariant;
        if ((e.reject_blocks != 0u) != bool(e.flags & kEFlagBlockReject))
            return kErrInvariant;
        if ((e.nonfinite_pos != 0u) != bool(e.flags & kEFlagNonFinite))
            return kErrInvariant;
        if (e.flags & kEFlagShape) return kErrInvariant;
        chist[e.C] = uint16_t(chist[e.C] + 1u);
        a_sum += e.A;
        sp_sum += e.sumpos;
        h32_sum += e.H32;
        ra_sum += e.runs_act;
        rz_sum += e.runs_zero;
        if (e.flags & kEFlagOverflow) flags |= kDFlagAnyOverflow;
        if (e.flags & kEFlagBlockReject) flags |= kDFlagAnyReject;
        if (e.flags & kEFlagNonFinite) flags |= kDFlagAnyNonFinite;
    }
    for (uint32_t r = 0u; r <= kMaxC; ++r)
        if (d->C_hist[r] != chist[r]) return kErrInvariant;
    if ((d->flags & (kDFlagAnyOverflow | kDFlagAnyReject | kDFlagAnyNonFinite)) !=
        flags)
        return kErrInvariant;
    if (d->union_A_sum != a_sum || d->sumpos_sum != sp_sum ||
        d->H32_sum != h32_sum || d->runs_act_sum != ra_sum ||
        d->runs_zero_sum != rz_sum)
        return kErrInvariant;
    // unused tail entries must be all-zero bytes (stale-slot guard)
    const uint8_t* tail = reinterpret_cast<const uint8_t*>(&d->e[d->U]);
    const size_t n = size_t(kMaxSlots - d->U) * sizeof(W2AggEntry);
    for (size_t i = 0; i < n; ++i)
        if (tail[i] != 0u) return kErrZeroBytes;
    return kErrNone;
}

// Convenience: full streamed entry from per-block words (host/device).
// block_words[g][t] active word, block_negz_n/nonfin_n/reject arrays length G.
W2A_HD uint32_t build_entry_words(W2AggEntry* dst, uint32_t slot, uint32_t C,
                                  uint32_t K, const uint32_t* act_words,
                                  const uint16_t* negz_n,
                                  const uint16_t* nonfin_n,
                                  const uint8_t* reject) {
    W2AggFoldState st;  // ~100 B stack/LDS
    uint32_t err = entry_begin(st, slot, C, K);
    if (err != kErrNone) return err;
    const uint32_t G = K / 32u;
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t words[kMaxC];
        for (uint32_t t = 0u; t < kMaxC; ++t)
            words[t] = (t < C) ? act_words[(size_t(g) * kMaxC) + t] : 0u;
        fold32_words(st, words, C, negz_n ? negz_n[g] : 0u,
                     nonfin_n ? nonfin_n[g] : 0u, reject ? reject[g] : 0u);
    }
    err = entry_end(st, dst);
    return err;
}

}  // namespace w2agg
