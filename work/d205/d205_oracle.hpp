#pragma once
// D205 independent numerical oracle for the routed MXFP4 x MXFP8 activation
// contract: BF16 clamp/square rounding points, shared 32-value peak, E8M0
// scale, exact E4M3 RNE encoding/decoding and the post-rounding active mask.
//
// Integer arithmetic is used wherever exact (BF16/E4M3/E8M0 grids, midpoint
// ties, signed zeros, exact F32 rounding emulation). No dependency on
// d169_bridge.hpp, libm tanh, HIP, or host FP rounding behavior.

#include <cstdint>

namespace d205 {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// E4M3FN magnitude grid G[m] = magnitude / 2^-9 for code magnitude m (0..126).
// All E4M3 magnitudes are integers times 2^-9; max finite 448 -> 229376.
inline constexpr u32 e4m3_grid(u32 m) {
    return (m < 8u) ? m : ((8u + (m & 7u)) << ((m >> 3u) - 1u));
}
inline constexpr u32 kE4M3MaxGrid = 229376u;  // 448 * 512
inline constexpr u32 kF32NaNBits = 0x7FC00000u;

// ---------------------------------------------------------------------------
// Exact nonnegative rational comparisons: compare M * 2^E with integer K.
// Returns -1, 0, +1. M, K are unsigned 64-bit; E is signed.
// ---------------------------------------------------------------------------
inline int cmp_pow2_int(u64 M, int E, u64 K) {
    if (M == 0u) return (K == 0u) ? 0 : -1;
    if (K == 0u) return 1;
    const int lm = 63 - __builtin_clzll(M);
    const int lk = 63 - __builtin_clzll(K);
    if (E >= 0) {
        if (E > 64) return 1;
        const int top = lm + E;
        if (top > lk) return 1;
        if (top < lk) return -1;
        // Same bit length: compare M << E with K exactly.
        const u64 kshift = K >> static_cast<unsigned>(E);
        if (M != kshift) return (M < kshift) ? -1 : 1;
        if (E == 0) return 0;
        const u64 lowmask = (u64(1) << static_cast<unsigned>(E)) - 1u;
        return ((K & lowmask) == 0u) ? 0 : -1;
    }
    const int S = -E;
    if (S > 64 || lm < S) return -1;
    const int top = lm - S;
    if (top > lk) return 1;
    if (top < lk) return -1;
    // Same bit length: compare M with K << S (fits in 64 bits here).
    const u64 kv = K << static_cast<unsigned>(S);
    if (M < kv) return -1;
    if (M > kv) return 1;
    return 0;
}

// Compare M1 * 2^E1 with M2 * 2^E2.
inline int cmp_me(u64 M1, int E1, u64 M2, int E2) {
    if (M1 == 0u) return (M2 == 0u) ? 0 : -1;
    if (M2 == 0u) return 1;
    if (E1 >= E2) {
        return cmp_pow2_int(M1, E1 - E2, M2);
    }
    return -cmp_pow2_int(M2, E2 - E1, M1);
}

// ---------------------------------------------------------------------------
// Exact round-to-nearest-even of positive M * 2^E to an IEEE binary float
// with MB explicit mantissa bits, EB exponent bits, bias BIAS. Returns the
// unsigned bit pattern (no sign bit), or the all-ones exponent (Inf) on
// overflow. Handles normal, subnormal, overflow and exact midpoint ties.
// ---------------------------------------------------------------------------
template <int MB, int EB, int BIAS>
inline u64 round_pow2_to_float(u64 M, int E) {
    static_assert(MB >= 1 && EB >= 2, "bad format");
    constexpr int kMaxExpField = (1 << EB) - 1;
    constexpr int kMaxExp = kMaxExpField - 1 - BIAS;  // max finite unbiased
    constexpr int kMinNorm = 1 - BIAS;
    constexpr int kUnitExp = kMinNorm - MB;           // subnormal unit exponent
    if (M == 0u) return 0u;
    const int lm = 63 - __builtin_clzll(M);
    int ev = lm + E;
    if (ev > kMaxExp) {
        return u64(kMaxExpField) << MB;
    }
    if (ev >= kMinNorm) {
        const int B = lm + 1;
        u64 q;
        if (B > MB + 1) {
            const int sh = B - (MB + 1);
            q = M >> static_cast<unsigned>(sh);
            const u64 rem = M & ((u64(1) << static_cast<unsigned>(sh)) - 1u);
            const u64 half = u64(1) << static_cast<unsigned>(sh - 1);
            if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
            if (q == (u64(1) << (MB + 1))) {
                q >>= 1;
                ++ev;
                if (ev > kMaxExp) {
                    return u64(kMaxExpField) << MB;
                }
            }
        } else {
            q = M << static_cast<unsigned>((MB + 1) - B);
        }
        const u64 expf = u64(ev + BIAS);
        const u64 fracmask = (u64(1) << MB) - 1u;
        return (expf << MB) | (q & fracmask);
    }
    // Subnormal or zero.
    const int s = E - kUnitExp;
    if (s >= 0) {
        // Exact: ev < kMinNorm guarantees the result stays below 2^MB.
        if (s >= 64) return 0u;
        return M << static_cast<unsigned>(s);
    }
    const int sh = -s;
    u64 q = 0u, rem = 0u, half = 0u;
    if (sh >= 64) {
        if (sh == 64) {
            q = 0u;
            rem = M;
            half = u64(1) << 63;
        } else {
            return 0u;  // value < 0.5 * smallest subnormal unit
        }
    } else {
        q = M >> static_cast<unsigned>(sh);
        rem = M & ((u64(1) << static_cast<unsigned>(sh)) - 1u);
        half = u64(1) << static_cast<unsigned>(sh - 1);
    }
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    if (q >= (u64(1) << MB)) {
        // Rounding up from just below min normal reaches min normal.
        return u64(1) << MB;
    }
    return q;
}

// ---------------------------------------------------------------------------
// Exact F32 helpers (integer model; no host FP operations).
// ---------------------------------------------------------------------------
inline void f32_to_me(u32 absbits, u64& M, int& E) {
    const u32 exp = (absbits >> 23u) & 0xFFu;
    const u32 mant = absbits & 0x7FFFFFu;
    if (exp == 0u) {
        M = mant;
        E = -149;
    } else {
        M = (u64(1) << 23u) + mant;
        E = static_cast<int>(exp) - 150;
    }
}

inline u32 f32_bits_from_me_zero_ok(u64 M, int E, u32 sign) {
    if (M == 0u) return sign << 31u;
    const u64 mag = round_pow2_to_float<23, 8, 127>(M, E);
    return (sign << 31u) | static_cast<u32>(mag);
}

// Exact IEEE binary32 multiply (round-to-nearest-even), for finite operands
// (used for peak * fl32(1/448)). Zero/inf/nan handled with simple policy.
inline u32 f32_mul_exact(u32 a, u32 b) {
    const u32 sign = ((a ^ b) >> 31u) & 1u;
    const u32 aa = a & 0x7FFFFFFFu;
    const u32 bb = b & 0x7FFFFFFFu;
    const u32 ea = (aa >> 23u) & 0xFFu;
    const u32 eb = (bb >> 23u) & 0xFFu;
    if (ea == 0xFFu || eb == 0xFFu) {
        if ((ea == 0xFFu && (aa & 0x7FFFFFu) != 0u) ||
            (eb == 0xFFu && (bb & 0x7FFFFFu) != 0u)) {
            return kF32NaNBits;
        }
        return (sign << 31u) | 0x7F800000u;
    }
    if (aa == 0u || bb == 0u) return sign << 31u;
    u64 Ma, Mb;
    int Ea, Eb;
    f32_to_me(aa, Ma, Ea);
    f32_to_me(bb, Mb, Eb);
    // Ma*Mb <= 2^48, fits in u64.
    const u64 P = Ma * Mb;
    const int PE = Ea + Eb;
    const u64 mag = round_pow2_to_float<23, 8, 127>(P, PE);
    return (sign << 31u) | static_cast<u32>(mag);
}

// ---------------------------------------------------------------------------
// BF16 code helpers.
// ---------------------------------------------------------------------------
inline bool bf16_is_nan(u16 h) {
    return (((h >> 7u) & 0xFFu) == 0xFFu) && ((h & 0x7Fu) != 0u);
}
inline bool bf16_is_inf(u16 h) {
    return (((h >> 7u) & 0xFFu) == 0xFFu) && ((h & 0x7Fu) == 0u);
}
inline bool bf16_is_finite(u16 h) { return ((h >> 7u) & 0xFFu) != 0xFFu; }
inline u32 bf16_sign(u16 h) { return (u32(h) >> 15u) & 1u; }
inline u32 bf16_abs_code(u16 h) { return u32(h) & 0x7FFFu; }

// BF16 magnitude as M * 2^E (M=0 for +/-0).
struct BfMag {
    u64 m;
    int e;
};
inline BfMag bf16_mag(u16 h) {
    const u32 mag = bf16_abs_code(h);
    const u32 ef = (mag >> 7u) & 0xFFu;
    const u32 man = mag & 0x7Fu;
    if (ef == 0u) return BfMag{u64(man), -133};
    return BfMag{u64(128u + man), static_cast<int>(ef) - 134};
}

// Exact F32 bit pattern of a finite BF16 value (zero sign preserved).
inline u32 bf16_to_f32_bits_exact(u16 h) {
    const u32 sign = bf16_sign(h);
    const u32 mag = bf16_abs_code(h);
    const u32 ef = (mag >> 7u) & 0xFFu;
    if (ef == 0xFFu) {
        // Inf/NaN policy for corner use.
        if (mag & 0x7Fu) return kF32NaNBits;
        return (sign << 31u) | 0x7F800000u;
    }
    if (mag == 0u) return sign << 31u;
    const BfMag bm = bf16_mag(h);
    return f32_bits_from_me_zero_ok(bm.m, bm.e, sign);
}

// Exact round-to-nearest-even binary32 bits -> BF16 bits. NaN canonicalizes
// to +0x7FC0 (bridge policy); Inf preserves sign; signed zero preserved.
inline u16 bf16_rne_from_f32_bits_exact(u32 bits) {
    const u32 sign = (bits >> 31u) & 1u;
    const u32 absb = bits & 0x7FFFFFFFu;
    const u32 e = (absb >> 23u) & 0xFFu;
    const u32 m = absb & 0x7FFFFFu;
    if (e == 0xFFu) {
        if (m != 0u) return 0x7FC0u;
        return u16((sign << 15u) | 0x7F80u);
    }
    if (absb == 0u) return u16(sign << 15u);
    u64 M;
    int E;
    f32_to_me(absb, M, E);
    const u64 mag = round_pow2_to_float<7, 8, 127>(M, E);
    return u16((sign << 15u) | u32(mag));
}

// Exact native BF16 relu-square of a BF16 clamp output code:
// negative or -0 -> +0 BF16; +0 -> +0; NaN -> canonical NaN; +Inf -> +Inf;
// positive finite -> exact square rounded to BF16 RNE.
inline u16 bf16_relu_square_exact(u16 h) {
    if (bf16_is_nan(h)) return 0x7FC0u;
    if (bf16_is_inf(h)) return (bf16_sign(h) != 0u) ? u16(0x0000u) : u16(0x7F80u);
    if (bf16_sign(h) != 0u) return 0x0000u;  // relu maps negative and -0 to +0
    const BfMag bm = bf16_mag(h);
    if (bm.m == 0u) return 0x0000u;
    const u64 sqM = bm.m * bm.m;
    const int sqE = 2 * bm.e;
    const u64 mag = round_pow2_to_float<7, 8, 127>(sqM, sqE);
    return u16(mag);
}

// ---------------------------------------------------------------------------
// E4M3FN exact decode / encode.
// ---------------------------------------------------------------------------
// Exact F32 bits of an E4M3FN code (bridge policy: 0x7f/0xff -> +qNaN,
// signed zero preserved).
inline u32 e4m3_decode_bits_exact(u8 code) {
    const u32 sign = (u32(code) >> 7u) & 1u;
    const u32 m = u32(code) & 0x7Fu;
    if (m == 0x7Fu) return kF32NaNBits;
    if (m == 0u) return sign << 31u;
    const u64 mag = round_pow2_to_float<23, 8, 127>(u64(e4m3_grid(m)), -9);
    return (sign << 31u) | static_cast<u32>(mag);
}

// Exact E4M3 encode of an F32 bit pattern, matching the official helper
// contract used by d169_bridge.hpp: any magnitude > 448 or NaN/Inf maps to
// 0x7f | sign; values in [0,448] round to nearest grid magnitude, ties to
// even code magnitude; signed zero/sign preserved.
inline u8 e4m3_encode_f32_bits_exact(u32 bits) {
    const u32 sign = (bits >> 31u) & 1u;
    const u32 absb = bits & 0x7FFFFFFFu;
    if (absb == 0u) return u8(sign << 7u);
    const u32 e = (absb >> 23u) & 0xFFu;
    if (e == 0xFFu) return u8(0x7Fu | (sign << 7u));
    u64 M;
    int E;
    f32_to_me(absb, M, E);
    // X = magnitude / 2^-9 = M * 2^(E + 9).
    if (cmp_pow2_int(M, E + 9, u64(kE4M3MaxGrid)) > 0) {
        return u8(0x7Fu | (sign << 7u));
    }
    u32 lo = 0u, hi = 126u;
    while (lo < hi) {
        const u32 mid = (lo + hi + 1u) / 2u;
        if (cmp_pow2_int(M, E + 9, u64(e4m3_grid(mid))) >= 0) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    u32 pick = lo;
    if (pick < 126u) {
        const u64 sum = u64(e4m3_grid(pick)) + u64(e4m3_grid(pick + 1u));
        // Compare 2*X with G[pick] + G[pick+1].
        const int cm = cmp_pow2_int(M, E + 10, sum);
        if (cm > 0) {
            pick = pick + 1u;
        } else if (cm == 0) {
            pick = ((pick & 1u) == 0u) ? pick : (pick + 1u);
        }
    }
    return u8(static_cast<u32>(sign << 7u) | pick);
}

// Exact E4M3 encode of a nonnegative magnitude M * 2^E (E any), signed,
// without pre-clamping. Returns 0x7f|sign above 448 (NaN-ish) like
// e4m3_encode_f32_bits_exact. If clamped_out is non-null, sets it when the
// magnitude exceeds 448 * 2^0.
inline u8 e4m3_encode_mag_frac_exact(u64 M, int E, u32 sign,
                                     bool* clamped_out = nullptr) {
    if (M == 0u) {
        if (clamped_out) *clamped_out = false;
        return u8(sign << 7u);
    }
    if (cmp_pow2_int(M, E + 9, u64(kE4M3MaxGrid)) > 0) {
        if (clamped_out) *clamped_out = true;
        return u8(0x7Fu | (sign << 7u));
    }
    if (clamped_out) *clamped_out = false;
    u32 lo = 0u, hi = 126u;
    while (lo < hi) {
        const u32 mid = (lo + hi + 1u) / 2u;
        if (cmp_pow2_int(M, E + 9, u64(e4m3_grid(mid))) >= 0) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    u32 pick = lo;
    if (pick < 126u) {
        const u64 sum = u64(e4m3_grid(pick)) + u64(e4m3_grid(pick + 1u));
        const int cm = cmp_pow2_int(M, E + 10, sum);
        if (cm > 0) {
            pick = pick + 1u;
        } else if (cm == 0) {
            pick = ((pick & 1u) == 0u) ? pick : (pick + 1u);
        }
    }
    return u8(static_cast<u32>(sign << 7u) | pick);
}

// ---------------------------------------------------------------------------
// E8M0 activation scale exact and official-F32-formula emulation.
// ---------------------------------------------------------------------------
// Exact smallest E8M0 code e in [0,254] with scale(e) >= peak/448, where
// scale(0) = 2^-127 and scale(e>0) = 2^(e-127). Equivalently, the smallest e
// satisfying peak <= 7 * 2^(e-121) (448 = 7*2^6). Zero peak -> code 0.
inline u8 e8m0_scale_exact_from_peak(u16 peak_bf) {
    const BfMag bm = bf16_mag(peak_bf);
    if (bm.m == 0u) return 0u;
    int lo = 0, hi = 254;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        // peak <= 7 * 2^(mid - 121)
        if (cmp_pow2_int(bm.m, bm.e - (mid - 121), 7u) <= 0) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return u8(lo);
}

inline constexpr u32 kFl32Inv448Bits = 0x3B124925u;  // fl32(1/448)

// Exact integer emulation of the official FP32 formula:
// pbits = fl32(peak * fl32(1/448)); exponent/mantissa bit rule with
// round_up = (mantissa!=0) && ((exponent!=0) || (mantissa>0x400000)).
inline u8 e8m0_scale_official_f32_from_peak(u16 peak_bf) {
    const u32 mag = bf16_abs_code(peak_bf);
    if (mag == 0u) return 0u;
    const u32 peak_f32 = mag << 16u;  // exact F32 bits of BF16 magnitude
    const u32 pbits = f32_mul_exact(peak_f32, kFl32Inv448Bits);
    const u32 exponent = (pbits >> 23u) & 0xFFu;
    const u32 mantissa = pbits & 0x7FFFFFu;
    const bool round_up =
        (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
    u32 e8 = exponent + (round_up ? 1u : 0u);
    if (e8 > 254u) e8 = 254u;
    return u8(e8);
}

// E8M0 decode to exact F32 bits (code 0 -> 2^-127 subnormal, 254 -> 2^127).
inline u32 e8m0_decode_f32_bits_exact(u8 code) {
    if (code == 0u) return 0x00400000u;
    return u32(code) << 23u;
}

// ---------------------------------------------------------------------------
// Exact group quantizer oracle.
// ---------------------------------------------------------------------------
struct OracleGroup {
    u8 scale = 0u;
    u8 codes[32]{};
    u32 decoded_bits[32]{};
    u32 active = 0u;
    bool nonfinite = false;
    bool clamped = false;
};

// Quantize a 32-lane BF16 group exactly, matching the documented bridge
// policy: peak over used finite lanes (NaN ignored, matching bridge policy;
// given NaN lane encodes NaN and sets nonfinite), scale by exact E8M0 grid,
// bridge inverse rule (scale 0 -> inv 0), clamp [-448,448], exact E4M3 RNE,
// decoded E4M3 values, post-rounding active mask, tail lanes +0/inactive.
inline void oracle_quantize_group(const u16 bf[32], u32 used,
                                  OracleGroup& out) {
    out = OracleGroup{};
    if (used == 0u || used > 32u) return;

    bool peak_inf = false;
    u64 peakM = 0u;
    int peakE = 0;
    for (u32 j = 0u; j < used; ++j) {
        const u16 h = bf[j];
        if (bf16_is_nan(h)) continue;
        if (bf16_is_inf(h)) {
            peak_inf = true;
            continue;
        }
        const BfMag bm = bf16_mag(h);
        if (bm.m == 0u) continue;
        if (cmp_me(bm.m, bm.e, peakM, peakE) > 0) {
            peakM = bm.m;
            peakE = bm.e;
        }
    }

    u8 scale;
    if (peak_inf) {
        // Official formula: inf * fl32(1/448) = inf -> exponent 255, mant 0,
        // e8 = min(255,254) = 254; inverse rule gives ((254-254)<<23) = 0.
        scale = 254u;
    } else if (peakM == 0u) {
        scale = 0u;
    } else {
        // Recover the BF16 peak code from (M,E) for exact scale; or use the
        // exact rational criterion directly.
        int lo = 0, hi = 254;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (cmp_pow2_int(peakM, peakE - (mid - 121), 7u) <= 0) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        scale = u8(lo);
    }
    out.scale = scale;
    // Bridge/official inverse formula: inv = (e8 == 0) ? 0 :
    // bits_f32((254 - e8) << 23). For e8 == 254 that expression is also
    // +0.0f (latent official edge; unreachable from finite BF16 peaks, but
    // reachable in the Inf-peak corner where e8 is capped at 254).
    const bool inv_zero = (scale == 0u || scale == 254u);
    const int inv_exp = inv_zero ? 0 : (127 - int(scale));

    for (u32 j = 0u; j < used; ++j) {
        const u16 h = bf[j];
        const u32 sign = bf16_sign(h);
        if (bf16_is_nan(h)) {
            // Corner policy: bridge passes a NaN through clamp and encodes
            // 0x7f (sign from NaN bit pattern is hardware-dependent for
            // products; canonical decoded NaN and active/nf are fixed).
            out.codes[j] = u8(0x7Fu | (sign << 7u));
            out.decoded_bits[j] = kF32NaNBits;
            out.active |= (1u << j);
            out.nonfinite = true;
            continue;
        }
        if (bf16_is_inf(h)) {
            // Inf * inv: with inv=0 -> NaN (active, nf); with scale finite
            // (only if peak_inf sets scale 254/inv 0, so always NaN here).
            out.codes[j] = u8(0x7Fu | (sign << 7u));
            out.decoded_bits[j] = kF32NaNBits;
            out.active |= (1u << j);
            out.nonfinite = true;
            continue;
        }
        if (inv_zero) {
            // Finite * +0 = +-0 (sign preserved); no active bit.
            out.codes[j] = u8(sign << 7u);
            out.decoded_bits[j] = sign << 31u;
            continue;
        }
        const BfMag bm = bf16_mag(h);
        if (bm.m == 0u) {
            out.codes[j] = u8(sign << 7u);
            out.decoded_bits[j] = sign << 31u;
            continue;
        }
        const u64 scaledM = bm.m;
        const int scaledE = bm.e + inv_exp;
        // Clamp to [-448, 448]: compare magnitude with 448 * 2^0.
        bool over = cmp_pow2_int(scaledM, scaledE, 448u) > 0;
        if (over) {
            out.clamped = true;
            const u8 c = u8(static_cast<u32>(sign << 7u) | 126u);
            out.codes[j] = c;
            out.decoded_bits[j] = e4m3_decode_bits_exact(c);
            out.active |= (1u << j);
            continue;
        }
        bool clamped_flag = false;
        const u8 c = e4m3_encode_mag_frac_exact(scaledM, scaledE, sign,
                                                &clamped_flag);
        if (clamped_flag) out.clamped = true;
        out.codes[j] = c;
        out.decoded_bits[j] = e4m3_decode_bits_exact(c);
        if ((c & 0x7Fu) != 0u) out.active |= (1u << j);
        if ((c & 0x7Fu) == 0x7Fu) out.nonfinite = true;
    }
}

// ---------------------------------------------------------------------------
// Pre-rounding mask rivals (for falsifying "mask before rounding").
// ---------------------------------------------------------------------------
// Rival R1: bit set for any nonzero raw BF16 magnitude (ignores -0).
inline u32 rival_mask_raw_bf16_nonzero(const u16 bf[32], u32 used) {
    u32 m = 0u;
    for (u32 j = 0u; j < used; ++j) {
        if (bf16_abs_code(bf[j]) != 0u) m |= (1u << j);
    }
    return m;
}
// Rival R1b: bit set for any nonzero BF16 bit pattern (treats -0 as live).
inline u32 rival_mask_raw_bits_nonzero(const u16 bf[32], u32 used) {
    u32 m = 0u;
    for (u32 j = 0u; j < used; ++j) {
        if (bf[j] != 0x0000u) m |= (1u << j);
    }
    return m;
}
// Rival R2: bit set when the scaled pre-clamp value before E4M3 rounding is
// nonzero (finite non-NaN lane with nonzero magnitude and nonzero group peak).
inline u32 rival_mask_pre_e4m3_nonzero(const u16 bf[32], u32 used,
                                       u8 scale) {
    if (scale == 0u) return 0u;
    u32 m = 0u;
    for (u32 j = 0u; j < used; ++j) {
        const u16 h = bf[j];
        if (bf16_is_nan(h)) {
            m |= (1u << j);
            continue;
        }
        if (bf16_abs_code(h) != 0u) m |= (1u << j);
    }
    return m;
}

}  // namespace d205
