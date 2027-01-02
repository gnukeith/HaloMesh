// D205 host test: exhaustive independent integer oracle against
// Q/d186/d169_bridge.hpp (fused E4M3 mask, scales, decoded values, codec,
// BF16 rounding points) plus grouped corner cases, rival mask and mutants.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "d169_bridge.hpp"
#include "d205_oracle.hpp"

using d205::bf16_is_finite;
using d205::bf16_is_nan;
using d205::bf16_mag;
using d205::cmp_me;
using d205::e4m3_grid;
using d205::round_pow2_to_float;

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

u64 g_checks = 0;
const char* g_ctx = "init";

void check(bool ok, const char* why) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", g_ctx, why);
        std::exit(1);
    }
}

u64 popcount32(u32 x) { return u64(__builtin_popcount(x)); }

struct Witness {
    bool have = false;
    char kind[32]{};
    u16 bf[32]{};
    u32 used = 0;
    u32 lane = 0;
    u8 obs_scale = 0, exp_scale = 0;
    u8 obs_code = 0, exp_code = 0;
    u32 obs_dec = 0, exp_dec = 0;
    u32 obs_active = 0, exp_active = 0;
    bool obs_nf = false, exp_nf = false;
};

void record_witness(Witness& w, const char* kind, const u16 bf[32], u32 used,
                    u32 lane, u8 obs_scale, u8 exp_scale, u8 obs_code,
                    u8 exp_code, u32 obs_dec, u32 exp_dec, u32 obs_active,
                    u32 exp_active, bool obs_nf, bool exp_nf) {
    if (w.have) return;
    w.have = true;
    std::strncpy(w.kind, kind, sizeof(w.kind) - 1u);
    std::memcpy(w.bf, bf, sizeof(w.bf));
    w.used = used;
    w.lane = lane;
    w.obs_scale = obs_scale;
    w.exp_scale = exp_scale;
    w.obs_code = obs_code;
    w.exp_code = exp_code;
    w.obs_dec = obs_dec;
    w.exp_dec = exp_dec;
    w.obs_active = obs_active;
    w.exp_active = exp_active;
    w.obs_nf = obs_nf;
    w.exp_nf = exp_nf;
}

void print_witness(const char* tag, const Witness& w) {
    if (!w.have) {
        std::printf("%s none\n", tag);
        return;
    }
    std::printf("%s kind=%s used=%u lane=%u obs_scale=%u exp_scale=%u "
                "obs_code=0x%02x exp_code=0x%02x obs_dec=0x%08x exp_dec=0x%08x "
                "obs_active=0x%08x exp_active=0x%08x obs_nf=%d exp_nf=%d "
                "bf_lane=0x%04x\n",
                tag, w.kind, w.used, w.lane, unsigned(w.obs_scale),
                unsigned(w.exp_scale), unsigned(w.obs_code),
                unsigned(w.exp_code), w.obs_dec, w.exp_dec, w.obs_active,
                w.exp_active, int(w.obs_nf), int(w.exp_nf), w.bf[w.lane]);
    std::printf("%s bf=", tag);
    for (u32 i = 0; i < 32u; ++i) std::printf("%04x%s", w.bf[i], i == 31u ? "\n" : ",");
}

struct Stats {
    u64 groups = 0;
    u64 mism_scale = 0, mism_code = 0, mism_dec = 0, mism_active = 0, mism_nf = 0;
    u64 hidden_nonzero = 0, live_zero = 0, tail_dirty = 0, clamp_events = 0;
    u64 rival_raw_groups = 0, rival_raw_lanes = 0;
    u64 rival_bits_lanes = 0, rival_pre_lanes = 0;
    u64 rival_false_dead = 0;
    u64 zero_pos = 0, zero_neg = 0, sub_pos = 0, sub_neg = 0;
    u64 norm_pos = 0, norm_neg = 0, max_pos = 0, max_neg = 0, nan_out = 0;
    u64 active_lanes = 0, inactive_lanes = 0;
    u8 min_scale = 255, max_scale = 0;
    u64 scale_hist[256]{};
};

struct GroupRun {
    d205::OracleGroup oracle;
    u32 active = 0;
    bool nf = false;
    u8 scale = 0;
    u8 codes[32]{};
    u32 decoded_bits[32]{};
};

bool check_group_parity(const u16 bf[32], u32 used, Stats& st, Witness& w,
                        bool count_classes, bool nan_ok = false) {
    const u32 before = u32(st.mism_scale + st.mism_code + st.mism_dec +
                           st.mism_active + st.mism_nf);
    d169::E8M0Scale bsc{};
    d169::E4M3 bcodes[32];
    float bdec[32];
    u32 bactive = 0;
    bool bnf = false;
    d169::quantize_bf16_group(bf, used, bsc, bcodes, bdec, bactive, bnf);

    d205::OracleGroup og;
    d205::oracle_quantize_group(bf, used, og);
    st.groups++;
    ++g_checks;

    if (bsc.code != og.scale) {
        st.mism_scale++;
        record_witness(w, "scale", bf, used, 0, bsc.code, og.scale, 0, 0, 0,
                       0, bactive, og.active, bnf, og.nonfinite);
    }
    if (bactive != og.active) {
        st.mism_active++;
        record_witness(w, "active", bf, used, 0, bsc.code, og.scale, 0, 0, 0,
                       0, bactive, og.active, bnf, og.nonfinite);
    }
    if (bnf != og.nonfinite) {
        st.mism_nf++;
        record_witness(w, "nf", bf, used, 0, bsc.code, og.scale, 0, 0, 0, 0,
                       bactive, og.active, bnf, og.nonfinite);
    }
    if (og.clamped) st.clamp_events++;
    if (bsc.code < st.min_scale) st.min_scale = bsc.code;
    if (bsc.code > st.max_scale) st.max_scale = bsc.code;
    st.scale_hist[bsc.code]++;

    for (u32 j = 0u; j < used; ++j) {
        const u32 bdb = d169::f32_bits(bdec[j]);
        if (bcodes[j].code != og.codes[j]) {
            const bool nan_code_ok =
                nan_ok && ((og.codes[j] & 0x7Fu) == 0x7Fu) &&
                ((bcodes[j].code & 0x7Fu) == 0x7Fu);
            if (!nan_code_ok) {
                st.mism_code++;
                record_witness(w, "code", bf, used, j, bsc.code, og.scale,
                               bcodes[j].code, og.codes[j], bdb,
                               og.decoded_bits[j], bactive, og.active, bnf,
                               og.nonfinite);
            }
        }
        if (bdb != og.decoded_bits[j]) {
            st.mism_dec++;
            record_witness(w, "decoded", bf, used, j, bsc.code, og.scale,
                           bcodes[j].code, og.codes[j], bdb,
                           og.decoded_bits[j], bactive, og.active, bnf,
                           og.nonfinite);
        }
        const bool live = ((bactive >> j) & 1u) != 0u;
        const bool bmag_nz = (bdb & 0x7FFFFFFFu) != 0u;
        if (!live && bmag_nz) st.hidden_nonzero++;
        if (live && !bmag_nz) st.live_zero++;
        if (count_classes) {
            const u32 m = u32(og.codes[j]) & 0x7Fu;
            const bool neg = (og.codes[j] & 0x80u) != 0u;
            if (m == 0u) {
                if (neg) st.zero_neg++; else st.zero_pos++;
            } else if (m <= 7u) {
                if (neg) st.sub_neg++; else st.sub_pos++;
            } else if (m < 0x7Eu) {
                if (neg) st.norm_neg++; else st.norm_pos++;
            } else if (m == 0x7Eu) {
                if (neg) st.max_neg++; else st.max_pos++;
            } else {
                st.nan_out++;
            }
        }
        if (live) st.active_lanes++; else st.inactive_lanes++;
    }
    for (u32 j = used; j < 32u; ++j) {
        if (bcodes[j].code != 0u || d169::f32_bits(bdec[j]) != 0u ||
            (((bactive >> j) & 1u) != 0u)) {
            st.tail_dirty++;
        }
    }

    // Rival masks vs post-rounding oracle active.
    const u32 r_raw = d205::rival_mask_raw_bf16_nonzero(bf, used);
    const u32 r_bits = d205::rival_mask_raw_bits_nonzero(bf, used);
    const u32 r_pre = d205::rival_mask_pre_e4m3_nonzero(bf, used, og.scale);
    const u32 diff_raw = (r_raw ^ og.active);
    const u32 diff_bits = (r_bits ^ og.active);
    const u32 diff_pre = (r_pre ^ og.active);
    if (diff_raw != 0u) {
        st.rival_raw_groups++;
        st.rival_raw_lanes += popcount32(diff_raw);
    }
    st.rival_bits_lanes += popcount32(diff_bits);
    st.rival_pre_lanes += popcount32(diff_pre);
    // False-dead: post mask says live but raw nonzero rival says dead.
    st.rival_false_dead += popcount32(og.active & ~r_bits);
    (void)before;
    return (st.mism_scale + st.mism_code + st.mism_dec + st.mism_active +
            st.mism_nf) == 0u;
}

// Bridge's post-clamp path (lines after the tanh clamp in routed_activation_bf16).
u16 bridge_square_from_clamp_code(u16 h) {
    const float clamped = d169::bf16_to_f32(h);
    float relu = d169::bf16_to_f32(d169::bf16_from_f32_rne(clamped));
    if (!(relu > 0.0f)) {
        relu = d169::is_nan_bits(d169::f32_bits(relu)) ? relu : 0.0f;
    }
    const float sq = relu * relu;
    return d169::bf16_from_f32_rne(sq);
}

bool f32_is_exact_me(u32 bits, u64 M, int E) {
    const u32 absb = bits & 0x7FFFFFFFu;
    if (absb == 0u) return M == 0u;
    u64 m;
    int e;
    d205::f32_to_me(absb, m, e);
    return cmp_me(m, e, M, E) == 0;
}

// ---------------------------------------------------------------------------
// T1: E4M3 decode all 256; encode grid, all midpoints + nextafter neighbors,
// boundaries, saturation/NaN, plus deterministic random F32.
// ---------------------------------------------------------------------------
void test_codec() {
    g_ctx = "codec";
    u64 dec_ok = 0;
    for (u32 c = 0; c < 256u; ++c) {
        const u32 got = d169::f32_bits(d169::e4m3_decode(d169::E4M3{u8(c)}));
        const u32 exp = d205::e4m3_decode_bits_exact(u8(c));
        if (got != exp) {
            std::fprintf(stderr, "CODE DECODE c=0x%02x got=0x%08x exp=0x%08x\n",
                         c, got, exp);
        }
        check(got == exp, "e4m3 decode code");
        ++dec_ok;
    }

    u64 grid_tested = 0, mid_tested = 0, tie_even = 0, tie_odd = 0;
    for (u32 m = 0; m <= 126u; ++m) {
        const u64 g = u64(e4m3_grid(m));
        const u32 magbits = u32(round_pow2_to_float<23, 8, 127>(g, -9));
        check(f32_is_exact_me(magbits, g, -9), "grid F32 exact");
        u32 vals[3] = {magbits, magbits + 1u, magbits + 1u};
        u32 nvals = 2u;
        if (magbits > 0u) {
            vals[0] = magbits - 1u;
            vals[1] = magbits;
            vals[2] = magbits + 1u;
            nvals = 3u;
        }
        for (u32 k = 0u; k < nvals; ++k) {
            for (u32 s = 0u; s < 2u; ++s) {
                const u32 bits = vals[k] | (s << 31u);
                const u8 got = d169::e4m3_encode(d169::bits_f32(bits)).code;
                const u8 exp = d205::e4m3_encode_f32_bits_exact(bits);
                if (got != exp) {
                    std::fprintf(stderr,
                                 "GRID ENC m=%u bits=0x%08x got=0x%02x exp=0x%02x\n",
                                 m, bits, unsigned(got), unsigned(exp));
                }
                check(got == exp, "e4m3 encode grid neighbor");
                ++grid_tested;
            }
        }
    }
    for (u32 m = 0; m < 126u; ++m) {
        const u64 sum = u64(e4m3_grid(m)) + u64(e4m3_grid(m + 1u));
        const u32 mid = u32(round_pow2_to_float<23, 8, 127>(sum, -10));
        check(f32_is_exact_me(mid, sum, -10), "midpoint F32 exact");
        const u32 vals[3] = {mid - 1u, mid, mid + 1u};
        for (u32 k = 0u; k < 3u; ++k) {
            for (u32 s = 0u; s < 2u; ++s) {
                const u32 bits = vals[k] | (s << 31u);
                const u8 got = d169::e4m3_encode(d169::bits_f32(bits)).code;
                const u8 exp = d205::e4m3_encode_f32_bits_exact(bits);
                if (got != exp) {
                    std::fprintf(stderr,
                                 "MID ENC m=%u k=%u s=%u bits=0x%08x got=0x%02x exp=0x%02x\n",
                                 m, k, s, bits, unsigned(got), unsigned(exp));
                }
                check(got == exp, "e4m3 encode midpoint neighbor");
                ++mid_tested;
                if (k == 1u) {
                    const u32 want_mag = ((m & 1u) == 0u) ? m : (m + 1u);
                    check((u32(exp) & 0x7Fu) == want_mag,
                          "midpoint exact tie to even code");
                    if ((u32(exp) & 0x7Fu) == m) ++tie_even;
                    else ++tie_odd;
                }
            }
        }
    }
    // Saturation/clamp boundary and NaN/Inf policy cases.
    const u32 k448 = d169::f32_bits(448.0f);
    const u32 specials[] = {
        k448, k448 - 1u, k448 + 1u, k448 + 2u,
        0x00000000u, 0x80000000u,
        d169::f32_bits(-448.0f), d169::f32_bits(-448.0f) - 1u,
        d169::f32_bits(-448.0f) + 1u,
        0x7F800000u, 0xFF800000u,
        0x7FC00000u, 0xFFC00000u,
        d169::f32_bits(2.0e38f), d169::f32_bits(-2.0e38f),
    };
    u64 special_ok = 0;
    for (u32 bits : specials) {
        const u8 got = d169::e4m3_encode(d169::bits_f32(bits)).code;
        const u8 exp = d205::e4m3_encode_f32_bits_exact(bits);
        if (got != exp) {
            std::fprintf(stderr, "SPECIAL bits=0x%08x got=0x%02x exp=0x%02x\n",
                         bits, unsigned(got), unsigned(exp));
        }
        check(got == exp, "e4m3 encode special boundary");
        ++special_ok;
    }
    check(d169::e4m3_encode(448.0f).code == 0x7Eu, "448 -> 0x7e");
    check(d169::e4m3_encode(d169::bits_f32(k448 + 1u)).code == 0x7Fu,
          "448+ulp -> 0x7f NaN policy");
    check(d169::e4m3_encode(-448.0f).code == 0xFEu, "-448 -> 0xfe");
    check(d169::e4m3_encode(std::numeric_limits<float>::infinity()).code == 0x7Fu,
          "+inf -> 0x7f");
    check(d169::e4m3_encode(-std::numeric_limits<float>::infinity()).code == 0xFFu,
          "-inf -> 0xff");

    u64 rnd_tested = 0;
    u32 rng = 0x205E4D3Du;
    for (u32 i = 0; i < 131072u; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const u32 bits = rng;
        const u8 got = d169::e4m3_encode(d169::bits_f32(bits)).code;
        const u8 exp = d205::e4m3_encode_f32_bits_exact(bits);
        if (got != exp) {
            std::fprintf(stderr, "RND bits=0x%08x got=0x%02x exp=0x%02x\n",
                         bits, unsigned(got), unsigned(exp));
        }
        check(got == exp, "e4m3 encode random F32");
        ++rnd_tested;
    }
    std::printf("CODEC decode_ok=%llu grid_tested=%llu mid_tested=%llu "
                "tie_even=%llu tie_next=%llu special_ok=%llu random_f32=%llu\n",
                (unsigned long long)dec_ok, (unsigned long long)grid_tested,
                (unsigned long long)mid_tested, (unsigned long long)tie_even,
                (unsigned long long)tie_odd, (unsigned long long)special_ok,
                (unsigned long long)rnd_tested);
}

// ---------------------------------------------------------------------------
// T2: BF16 exact conversion, F32->BF16 midpoint RNE, relu-square mapping.
// ---------------------------------------------------------------------------
void test_bf16_stages() {
    g_ctx = "bf16";
    u64 finite_codes = 0, rt_ok = 0, sq_ok = 0;
    u64 sq_zero = 0, sq_sub = 0, sq_norm = 0, sq_inf = 0;
    for (u32 h = 0; h < 65536u; ++h) {
        const u16 code = u16(h);
        const bool fin = bf16_is_finite(code);
        if (fin) ++finite_codes;
        const u32 gotf = d169::f32_bits(d169::bf16_to_f32(code));
        const u32 expf = d205::bf16_to_f32_bits_exact(code);
        if (bf16_is_nan(code)) {
            check(d169::is_nan_bits(gotf) && d169::is_nan_bits(expf),
                  "bf16 nan -> f32 nan");
        } else {
            if (gotf != expf) {
                std::fprintf(stderr, "BF2F h=0x%04x got=0x%08x exp=0x%08x\n",
                             h, gotf, expf);
            }
            check(gotf == expf, "bf16->f32 exact bits");
        }
        const u16 rt = d169::bf16_from_f32_rne(d169::bf16_to_f32(code));
        const u16 exrt = bf16_is_nan(code) ? u16(0x7FC0u) : code;
        check(rt == exrt, "bf16 roundtrip");
        ++rt_ok;

        const u16 sq = bridge_square_from_clamp_code(code);
        const u16 exsq = d205::bf16_relu_square_exact(code);
        if (sq != exsq) {
            std::fprintf(stderr, "SQUARE h=0x%04x got=0x%04x exp=0x%04x\n",
                         h, unsigned(sq), unsigned(exsq));
        }
        check(sq == exsq, "BF16 relu-square exact rounding");
        ++sq_ok;
        if (fin) {
            if (exsq == 0x0000u) ++sq_zero;
            else if ((exsq & 0x7F80u) == 0u) ++sq_sub;
            else if (exsq == 0x7F80u) ++sq_inf;
            else ++sq_norm;
        }
    }

    u64 mids = 0, nbrs = 0;
    for (u32 c = 0; c <= 0x7F7Fu; ++c) {
        const u32 midbits = (c << 16u) | 0x8000u;
        const u32 want_mag = (c == 0x7F7Fu) ? 0x7F80u
                           : (((c & 1u) == 0u) ? c : (c + 1u));
        for (u32 s = 0u; s < 2u; ++s) {
            const u32 u = midbits | (s << 31u);
            const u16 got = d169::bf16_from_f32_rne(d169::bits_f32(u));
            const u16 exp = d205::bf16_rne_from_f32_bits_exact(u);
            if (got != exp) {
                std::fprintf(stderr, "BFMID c=0x%04x s=%u got=0x%04x exp=0x%04x\n",
                             c, s, unsigned(got), unsigned(exp));
            }
            check(got == exp, "bf16 midpoint rounding");
            check((u32(got) & 0x7FFFu) == want_mag,
                  "bf16 midpoint tie to even magnitude");
            ++mids;
            for (int d = -1; d <= 1; d += 2) {
                const u32 uu = (d < 0) ? (u - 1u) : (u + 1u);
                const u16 g2 = d169::bf16_from_f32_rne(d169::bits_f32(uu));
                const u16 e2 = d205::bf16_rne_from_f32_bits_exact(uu);
                if (g2 != e2) {
                    std::fprintf(stderr, "BFNBR u=0x%08x got=0x%04x exp=0x%04x\n",
                                 uu, unsigned(g2), unsigned(e2));
                }
                check(g2 == e2, "bf16 midpoint neighbor");
                ++nbrs;
            }
        }
    }
    // Restricted to the actual clamp range |clamp| <= 16 (BF16 magnitude
    // code <= 0x4180): square outputs must be zero/subnormal/normal, never inf.
    u64 cr_total = 0, cr_zero = 0, cr_sub = 0, cr_norm = 0, cr_inf = 0;
    for (u32 h = 0; h < 65536u; ++h) {
        const u16 code = u16(h);
        if (!bf16_is_finite(code)) continue;
        if ((u32(code) & 0x7FFFu) > 0x4180u) continue;
        const u16 sq = d205::bf16_relu_square_exact(code);
        ++cr_total;
        if (sq == 0x0000u) ++cr_zero;
        else if ((sq & 0x7F80u) == 0u) ++cr_sub;
        else if (sq == 0x7F80u) ++cr_inf;
        else ++cr_norm;
    }
    check(cr_total == 33538u, "clamp range code count");
    check(cr_inf == 0u, "clamp range square never overflows");
    check(cr_sub > 0u, "clamp range has subnormal square outputs");
    std::printf("BF16 finite_codes=%llu rt_ok=%llu square_ok=%llu "
                "square_classes zero=%llu bf16_subnormal=%llu normal=%llu inf=%llu "
                "f32_midpoints=%llu midpoint_neighbors=%llu\n",
                (unsigned long long)finite_codes, (unsigned long long)rt_ok,
                (unsigned long long)sq_ok, (unsigned long long)sq_zero,
                (unsigned long long)sq_sub, (unsigned long long)sq_norm,
                (unsigned long long)sq_inf, (unsigned long long)mids,
                (unsigned long long)nbrs);
    std::printf("BF16_CLAMP_RANGE total=%llu zero=%llu subnormal=%llu "
                "normal=%llu inf=%llu\n",
                (unsigned long long)cr_total, (unsigned long long)cr_zero,
                (unsigned long long)cr_sub, (unsigned long long)cr_norm,
                (unsigned long long)cr_inf);
}

// ---------------------------------------------------------------------------
// T3: E8M0 exhaustive over all finite BF16 peak magnitudes; exact grid vs
// official FP32 formula emulation and host float sanity.
// ---------------------------------------------------------------------------
void test_e8m0_exhaustive() {
    g_ctx = "e8m0";
    u64 peaks = 0, zero_e8 = 0, exact_vs_formula = 0, formula_vs_hw = 0;
    u64 distinct = 0;
    u8 max_e8 = 0;
    u8 min_e8 = 255;
    bool seen[256]{};
    for (u32 h = 0; h < 65536u; ++h) {
        if (!bf16_is_finite(u16(h))) continue;
        ++peaks;
        const u8 ex = d205::e8m0_scale_exact_from_peak(u16(h));
        const u8 fo = d205::e8m0_scale_official_f32_from_peak(u16(h));
        if (ex != fo) {
            ++exact_vs_formula;
            if (exact_vs_formula <= 4u) {
                std::fprintf(stderr, "E8M DIFF h=0x%04x exact=%u formula=%u\n",
                             h, unsigned(ex), unsigned(fo));
            }
        }
        const u32 peak_f32 = (u32(h) & 0x7FFFu) << 16u;
        const u32 emu = d205::f32_mul_exact(peak_f32, d205::kFl32Inv448Bits);
        const float prod = d169::bf16_to_f32(u16(h & 0x7FFFu)) * (1.0f / 448.0f);
        if (emu != d169::f32_bits(prod)) ++formula_vs_hw;
        if (ex == 0u) ++zero_e8;
        if (ex > max_e8) max_e8 = ex;
        if (ex < min_e8) min_e8 = ex;
        if (!seen[ex]) { seen[ex] = true; ++distinct; }
    }
    check(exact_vs_formula == 0u, "exact scale == official FP32 formula");
    check(formula_vs_hw == 0u, "integer F32 multiply == host strict mul");
    check(max_e8 <= 247u, "max reachable e8 <= 247");
    check(!seen[254], "e8=254 unreachable from finite BF16 peak");
    check(d205::e8m0_decode_f32_bits_exact(254u) == 0x7F000000u,
          "e8=254 decode = 2^127");
    check(d169::f32_bits(d169::e8m0_decode(d169::E8M0Scale{254u})) ==
              0x7F000000u,
          "bridge e8=254 decode = 2^127");
    check(d169::f32_bits(d169::e8m0_decode(d169::E8M0Scale{0u})) ==
              0x00400000u,
          "bridge e8=0 decode = 2^-127");
    std::printf("E8M0 finite_peaks=%llu exact_vs_formula_diff=%llu "
                "formula_vs_host_diff=%llu zero_code=%llu distinct=%llu "
                "min=%u max=%u\n",
                (unsigned long long)peaks,
                (unsigned long long)exact_vs_formula,
                (unsigned long long)formula_vs_hw,
                (unsigned long long)zero_e8, (unsigned long long)distinct,
                unsigned(min_e8), unsigned(max_e8));
}

// ---------------------------------------------------------------------------
// T4: exhaustive finite BF16 codes through quantize_bf16_group (single lane).
// ---------------------------------------------------------------------------
void test_quantize_single_exhaustive() {
    g_ctx = "quant_single";
    Stats st;
    Witness w;
    u16 bf[32]{};
    u64 codes = 0;
    for (u32 h = 0; h < 65536u; ++h) {
        if (!bf16_is_finite(u16(h))) continue;
        std::memset(bf, 0, sizeof(bf));
        bf[0] = u16(h);
        check_group_parity(bf, 1u, st, w, true);
        ++codes;
    }
    check(st.mism_scale == 0u && st.mism_code == 0u && st.mism_dec == 0u &&
              st.mism_active == 0u && st.mism_nf == 0u,
          "single exhaustive parity");
    check(st.hidden_nonzero == 0u && st.live_zero == 0u, "no hidden nonzero");
    check(st.clamp_events == 0u, "no clamp events finite single");
    check(st.zero_pos > 0u && st.zero_neg > 0u, "both signed zeros present");
    check(st.zero_pos == st.zero_neg, "signed zero symmetry");
    u64 distinct_scales = 0;
    for (u32 i = 0; i < 256u; ++i)
        if (st.scale_hist[i] != 0u) ++distinct_scales;
    std::printf("QUANT_SINGLE codes=%llu groups=%llu mism_scale=%llu "
                "mism_code=%llu mism_dec=%llu mism_active=%llu mism_nf=%llu "
                "hidden_nz=%llu live_zero=%llu clamp=%llu active=%llu "
                "inactive=%llu classes zero+=%llu zero-=%llu sub+=%llu sub-=%llu "
                "norm+=%llu norm-=%llu max+=%llu max-=%llu nan=%llu "
                "distinct_scales=%llu min_scale=%u max_scale=%u\n",
                (unsigned long long)codes, (unsigned long long)st.groups,
                (unsigned long long)st.mism_scale,
                (unsigned long long)st.mism_code,
                (unsigned long long)st.mism_dec,
                (unsigned long long)st.mism_active,
                (unsigned long long)st.mism_nf,
                (unsigned long long)st.hidden_nonzero,
                (unsigned long long)st.live_zero,
                (unsigned long long)st.clamp_events,
                (unsigned long long)st.active_lanes,
                (unsigned long long)st.inactive_lanes,
                (unsigned long long)st.zero_pos,
                (unsigned long long)st.zero_neg,
                (unsigned long long)st.sub_pos,
                (unsigned long long)st.sub_neg,
                (unsigned long long)st.norm_pos,
                (unsigned long long)st.norm_neg,
                (unsigned long long)st.max_pos,
                (unsigned long long)st.max_neg,
                (unsigned long long)st.nan_out,
                (unsigned long long)distinct_scales,
                unsigned(st.min_scale), unsigned(st.max_scale));
    print_witness("WITNESS_SINGLE", w);
}

// ---------------------------------------------------------------------------
// T5: shared 32-value peak sweep over all finite BF16 codes and key peaks.
// ---------------------------------------------------------------------------
void test_quantize_shared_exhaustive() {
    g_ctx = "quant_shared";
    Stats st;
    Witness w;
    const u16 peaks[] = {0x3A80u, 0x3B00u, 0x3F80u, 0x4380u, 0x43E0u,
                         0x0460u, 0x7F7Fu};
    const u32 positions[] = {0u, 31u};
    u64 groups = 0;
    for (u16 p : peaks) {
        for (u32 pos : positions) {
            for (u32 h = 0; h < 65536u; ++h) {
                if (!bf16_is_finite(u16(h))) continue;
                u16 bf[32];
                for (u32 j = 0; j < 32u; ++j) bf[j] = p;
                bf[pos] = u16(h);
                check_group_parity(bf, 32u, st, w, true);
                ++groups;
            }
        }
    }
    check(st.mism_scale == 0u && st.mism_code == 0u && st.mism_dec == 0u &&
              st.mism_active == 0u && st.mism_nf == 0u,
          "shared exhaustive parity");
    check(st.hidden_nonzero == 0u && st.live_zero == 0u, "shared no hidden");
    check(st.clamp_events == 0u, "shared no clamp events");
    check(st.rival_raw_lanes > 0u, "pre-rounding rival differs");
    check(st.rival_false_dead == 0u, "rival has no false-dead bits");
    std::printf("QUANT_SHARED groups=%llu lanes=%llu mism_scale=%llu "
                "mism_code=%llu mism_dec=%llu mism_active=%llu mism_nf=%llu "
                "hidden_nz=%llu live_zero=%llu clamp=%llu active_lanes=%llu "
                "inactive_lanes=%llu classes zero+=%llu zero-=%llu sub+=%llu "
                "sub-=%llu norm+=%llu norm-=%llu max+=%llu max-=%llu nan=%llu "
                "rival_raw_groups=%llu rival_raw_lanes=%llu "
                "rival_bits_lanes=%llu rival_pre_lanes=%llu rival_false_dead=%llu "
                "min_scale=%u max_scale=%u\n",
                (unsigned long long)groups,
                (unsigned long long)(st.active_lanes + st.inactive_lanes),
                (unsigned long long)st.mism_scale,
                (unsigned long long)st.mism_code,
                (unsigned long long)st.mism_dec,
                (unsigned long long)st.mism_active,
                (unsigned long long)st.mism_nf,
                (unsigned long long)st.hidden_nonzero,
                (unsigned long long)st.live_zero,
                (unsigned long long)st.clamp_events,
                (unsigned long long)st.active_lanes,
                (unsigned long long)st.inactive_lanes,
                (unsigned long long)st.zero_pos,
                (unsigned long long)st.zero_neg,
                (unsigned long long)st.sub_pos,
                (unsigned long long)st.sub_neg,
                (unsigned long long)st.norm_pos,
                (unsigned long long)st.norm_neg,
                (unsigned long long)st.max_pos,
                (unsigned long long)st.max_neg,
                (unsigned long long)st.nan_out,
                (unsigned long long)st.rival_raw_groups,
                (unsigned long long)st.rival_raw_lanes,
                (unsigned long long)st.rival_bits_lanes,
                (unsigned long long)st.rival_pre_lanes,
                (unsigned long long)st.rival_false_dead,
                unsigned(st.min_scale), unsigned(st.max_scale));
    print_witness("WITNESS_SHARED", w);
}

// ---------------------------------------------------------------------------
// T6: E4M3 midpoints end-to-end through quantize_bf16_group at multiple
// E8M0 scales (shared peak = 448 * 2^k).
// ---------------------------------------------------------------------------
void test_midpoints_end_to_end() {
    g_ctx = "mid_e2e";
    Stats st;
    Witness w;
    const u16 peak448 = 0x43E0u;  // 448.0 BF16
    check(d169::bf16_to_f32(peak448) == 448.0f, "448 BF16 code");
    u64 groups = 0, ties_even = 0, ties_next = 0, zero_mid = 0;
    for (u32 m = 0; m < 126u; ++m) {
        const u64 sum = u64(e4m3_grid(m)) + u64(e4m3_grid(m + 1u));
        const u32 midf = u32(round_pow2_to_float<23, 8, 127>(sum, -10));
        const u16 mbf = d205::bf16_rne_from_f32_bits_exact(midf);
        check(d205::bf16_to_f32_bits_exact(mbf) == midf,
              "midpoint exact BF16 value");
        for (u32 s = 0u; s < 2u; ++s) {
            u16 bf[32]{};
            bf[0] = peak448;
            bf[1] = u16(mbf | u16(s << 15u));
            check_group_parity(bf, 2u, st, w, true);
            const u32 want_mag = ((m & 1u) == 0u) ? m : (m + 1u);
            const u8 want_code = u8((s << 7u) | want_mag);
            d169::E8M0Scale sc{};
            d169::E4M3 codes[32];
            float dec[32];
            u32 active = 0;
            bool nf = false;
            d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
            check(sc.code == 127u, "midpoint peak 448 scale 127");
            check(codes[0].code == 0x7Eu, "peak 448 code 0x7e");
            if (codes[1].code != want_code) {
                std::fprintf(stderr,
                             "MID E2E m=%u s=%u got=0x%02x want=0x%02x\n",
                             m, s, unsigned(codes[1].code), unsigned(want_code));
            }
            check(codes[1].code == want_code, "midpoint e2e tie even");
            check(((active >> 1u) & 1u) == (want_mag != 0u ? 1u : 0u),
                  "midpoint e2e mask bit");
            check(((active >> 0u) & 1u) == 1u, "peak mask active");
            check(!nf, "midpoint finite no nf");
            ++groups;
            if ((m & 1u) == 0u) ++ties_even; else ++ties_next;
            if (want_mag == 0u) ++zero_mid;
        }
    }
    // Same midpoints at multiple exact E8M0 scales k in [-120, 118].
    const int ks[] = {-120, -60, -1, 0, 1, 60, 118};
    u64 scaled_groups = 0;
    for (int k : ks) {
        const u64 peakM = 7u;
        const int peakE = 6 + k;  // 448 * 2^k = 7 * 2^(6+k)
        const u32 peakf = u32(round_pow2_to_float<23, 8, 127>(peakM, peakE));
        const u16 peak_bf = d205::bf16_rne_from_f32_bits_exact(peakf);
        check(d205::bf16_to_f32_bits_exact(peak_bf) == peakf,
              "scaled 448 BF16 exact");
        const int want_scale = k + 127;
        check(want_scale >= 0 && want_scale <= 254, "scale range");
        for (u32 m = 0; m < 126u; ++m) {
            const u64 sum = u64(e4m3_grid(m)) + u64(e4m3_grid(m + 1u));
            const int midE = k - 10;
            const u32 midf = u32(round_pow2_to_float<23, 8, 127>(sum, midE));
            check(f32_is_exact_me(midf, sum, midE), "scaled midpoint F32 exact");
            const u16 mbf = d205::bf16_rne_from_f32_bits_exact(midf);
            check(d205::bf16_to_f32_bits_exact(mbf) == midf,
                  "scaled midpoint BF16 exact");
            for (u32 s = 0u; s < 2u; ++s) {
                u16 bf[32]{};
                bf[0] = peak_bf;
                bf[1] = u16(mbf | u16(s << 15u));
                check_group_parity(bf, 2u, st, w, true);
                const u32 want_mag = ((m & 1u) == 0u) ? m : (m + 1u);
                const u8 want_code = u8((s << 7u) | want_mag);
                d169::E8M0Scale sc{};
                d169::E4M3 codes[32];
                float dec[32];
                u32 active = 0;
                bool nf = false;
                d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
                check(sc.code == u8(want_scale), "scaled midpoint scale");
                check(codes[1].code == want_code, "scaled midpoint tie even");
                check(codes[0].code == 0x7Eu, "scaled peak 448 code");
                check(!nf, "scaled midpoint no nf");
                (void)dec;
                ++scaled_groups;
            }
        }
    }
    check(st.mism_scale == 0u && st.mism_code == 0u && st.mism_dec == 0u &&
              st.mism_active == 0u && st.mism_nf == 0u,
          "midpoint e2e parity");
    check(st.hidden_nonzero == 0u, "midpoint e2e no hidden");
    check(zero_mid == 2u, "midpoint 0/2^-9 produces both signed zeros");
    std::printf("MID_E2E groups=%llu ties_even_code=%llu ties_odd_next=%llu "
                "signed_zero_ties=%llu scaled_groups=%llu mism=%llu "
                "hidden_nz=%llu zero+=%llu zero-=%llu sub+=%llu sub-=%llu "
                "max+=%llu max-=%llu\n",
                (unsigned long long)groups,
                (unsigned long long)ties_even,
                (unsigned long long)ties_next,
                (unsigned long long)zero_mid,
                (unsigned long long)scaled_groups,
                (unsigned long long)(st.mism_scale + st.mism_code +
                                     st.mism_dec + st.mism_active + st.mism_nf),
                (unsigned long long)st.hidden_nonzero,
                (unsigned long long)st.zero_pos,
                (unsigned long long)st.zero_neg,
                (unsigned long long)st.sub_pos,
                (unsigned long long)st.sub_neg,
                (unsigned long long)st.max_pos,
                (unsigned long long)st.max_neg);
    print_witness("WITNESS_MID", w);
}

// ---------------------------------------------------------------------------
// T7: grouped corner cases.
// ---------------------------------------------------------------------------
void test_grouped_corners() {
    g_ctx = "corners";
    Stats st;
    Witness w;

    // (a) all +0, all -0, mixed signed zeros.
    {
        u16 bf[32];
        for (u32 j = 0; j < 32u; ++j) bf[j] = 0x0000u;
        check_group_parity(bf, 32u, st, w, true);
        d169::E8M0Scale sc{};
        d169::E4M3 codes[32];
        float dec[32];
        u32 active = 0;
        bool nf = false;
        d169::quantize_bf16_group(bf, 32u, sc, codes, dec, active, nf);
        check(sc.code == 0u && active == 0u && !nf, "all +0 group");
        for (u32 j = 0; j < 32u; ++j) {
            check(codes[j].code == 0x00u && d169::f32_bits(dec[j]) == 0u,
                  "+0 code/bits");
        }
        for (u32 j = 0; j < 32u; ++j) bf[j] = 0x8000u;
        check_group_parity(bf, 32u, st, w, true);
        d169::quantize_bf16_group(bf, 32u, sc, codes, dec, active, nf);
        check(sc.code == 0u && active == 0u && !nf, "all -0 group");
        for (u32 j = 0; j < 32u; ++j) {
            check(codes[j].code == 0x80u &&
                      d169::f32_bits(dec[j]) == 0x80000000u,
                  "-0 code/bits");
        }
        for (u32 j = 0; j < 32u; ++j) bf[j] = (j & 1u) ? 0x8000u : 0x0000u;
        check_group_parity(bf, 32u, st, w, true);
        d169::quantize_bf16_group(bf, 32u, sc, codes, dec, active, nf);
        check(sc.code == 0u && active == 0u && !nf, "mixed zero group");
        for (u32 j = 0; j < 32u; ++j) {
            const u8 want = (j & 1u) ? 0x80u : 0x00u;
            const u32 wantb = (j & 1u) ? 0x80000000u : 0u;
            check(codes[j].code == want && d169::f32_bits(dec[j]) == wantb,
                  "mixed signed zero preserved");
        }
        // Negative zero under positive shared peak.
        for (u32 j = 0; j < 32u; ++j) bf[j] = 0x0000u;
        bf[0] = 0x4380u;  // 256
        bf[1] = 0x8000u;  // -0
        check_group_parity(bf, 2u, st, w, true);
        d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
        check(sc.code == 127u && active == 0x1u, "shared peak with -0 active");
        check(codes[1].code == 0x80u &&
                  d169::f32_bits(dec[1]) == 0x80000000u,
              "shared peak -0 signed");
        std::printf("ZERO_GROUPS distinct_signed_zero_codes=2 (+0=0x00 bits=0, "
                    "-0=0x80 bits=0x80000000) active=0\n");
    }

    // (b) tail used=0..32 with nonzero garbage in tail lanes.
    {
        u64 tail_cases = 0;
        for (u32 used = 1u; used <= 32u; ++used) {
            u16 bf[32];
            for (u32 j = 0; j < 32u; ++j) {
                bf[j] = (j < used) ? u16(0x3C00u + u16(j & 7u)) : u16(0x4380u);
            }
            // Make the peak a used lane and test garbage tail.
            if (used > 0u) bf[0] = 0x43E0u;
            check_group_parity(bf, used, st, w, true);
            d169::E8M0Scale sc{};
            d169::E4M3 codes[32];
            float dec[32];
            u32 active = 0;
            bool nf = false;
            d169::quantize_bf16_group(bf, used, sc, codes, dec, active, nf);
            for (u32 j = used; j < 32u; ++j) {
                check(codes[j].code == 0u && d169::f32_bits(dec[j]) == 0u,
                      "tail lane cleared");
                check(((active >> j) & 1u) == 0u, "tail mask zero");
            }
            const u32 valid = (used == 32u) ? 0xFFFFFFFFu : ((1u << used) - 1u);
            check((active & ~valid) == 0u, "active bits within used");
            ++tail_cases;
        }
        // used=0 contract: bridge leaves nonfinite_activation untouched.
        u16 bf[32]{};
        d169::E8M0Scale sc{};
        d169::E4M3 codes[32];
        float dec[32];
        u32 active = 0xFFFFFFFFu;
        bool nf_false = false;
        d169::quantize_bf16_group(bf, 0u, sc, codes, dec, active, nf_false);
        check(sc.code == 0u && active == 0u && !nf_false, "used=0 clean");
        bool nf_true = true;
        active = 0xFFFFFFFFu;
        d169::quantize_bf16_group(bf, 0u, sc, codes, dec, active, nf_true);
        std::printf("USED_ZERO sticky_nf_observed=%d (bridge does not clear "
                    "nonfinite_activation for used=0; callers must init false)\n",
                    int(nf_true));
        std::printf("TAIL_USED_CASES %llu ok\n",
                    (unsigned long long)tail_cases);
    }

    // (c) threshold boundary peak = 7 * 2^-121 (BF16 0x0460) and neighbors.
    {
        const u16 codes4[] = {0x045Fu, 0x0460u, 0x0461u, 0x0462u};
        std::printf("THRESHOLD_BOUNDARY");
        for (u16 pc : codes4) {
            u16 bf[32]{};
            bf[0] = pc;
            check_group_parity(bf, 1u, st, w, true);
            d169::E8M0Scale sc{};
            d169::E4M3 codes[32];
            float dec[32];
            u32 active = 0;
            bool nf = false;
            d169::quantize_bf16_group(bf, 1u, sc, codes, dec, active, nf);
            std::printf(" [0x%04x scale=%u code=0x%02x dec=0x%08x act=%u]",
                        unsigned(pc), unsigned(sc.code),
                        unsigned(codes[0].code), d169::f32_bits(dec[0]),
                        active);
            check(!nf, "threshold finite no nf");
            if (pc == 0x0460u) {
                check(sc.code == 0u && codes[0].code == 0x00u && active == 0u,
                      "peak 0x0460 e8=0 inv=0 -> zero");
            }
            if (pc == 0x0461u) {
                check(sc.code == 1u && active == 1u, "peak 0x0461 e8=1 active");
            }
        }
        std::printf("\n");
    }

    // (d) power-of-two multiples of 448 across BF16 exponent range.
    {
        u64 total = 0, e8_zero = 0, max_code_hits = 0, clamp_events = 0;
        for (int k = -132; k <= 119; ++k) {
            // peak = 448 * 2^k = 7 * 2^(k+6)
            const int E = k + 6;
            const u32 peakf = u32(round_pow2_to_float<23, 8, 127>(7u, E));
            const u16 pbf = d205::bf16_rne_from_f32_bits_exact(peakf);
            if (!bf16_is_finite(pbf)) continue;
            if (d205::bf16_to_f32_bits_exact(pbf) != peakf) continue;
            u16 bf[32]{};
            bf[0] = pbf;
            check_group_parity(bf, 1u, st, w, true);
            d169::E8M0Scale sc{};
            d169::E4M3 codes[32];
            float dec[32];
            u32 active = 0;
            bool nf = false;
            d169::quantize_bf16_group(bf, 1u, sc, codes, dec, active, nf);
            ++total;
            if (sc.code == 0u) ++e8_zero;
            if ((codes[0].code & 0x7Fu) == 0x7Eu) ++max_code_hits;
            if (k >= -126) {
                check(sc.code == u8(k + 127), "448*2^k scale = k+127");
                check((codes[0].code & 0x7Fu) == 0x7Eu && active == 1u,
                      "448*2^k max finite code");
            } else {
                check(sc.code == 0u && active == 0u,
                      "448*2^k below threshold e8=0 zero");
            }
        }
        clamp_events = st.clamp_events;
        check(clamp_events == 0u, "no clamp events in pow2 sweep");
        std::printf("POW2_448 total=%llu e8_zero=%llu max_code_hits=%llu "
                    "clamp_events=%llu\n",
                    (unsigned long long)total, (unsigned long long)e8_zero,
                    (unsigned long long)max_code_hits,
                    (unsigned long long)clamp_events);
    }

    // (e) NaN/Inf corner policy (explicitly outside finite sweep).
    {
        u16 bf[32]{};
        bf[0] = 0x7FC0u;  // +NaN
        bf[1] = 0x4380u;  // 256
        check_group_parity(bf, 2u, st, w, false, true);
        d169::E8M0Scale sc{};
        d169::E4M3 codes[32];
        float dec[32];
        u32 active = 0;
        bool nf = false;
        d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
        check(sc.code == 127u, "NaN group peak finite scale");
        check(active == 0x3u && nf, "NaN active + nf");
        check((codes[0].code & 0x7Fu) == 0x7Fu &&
                  d169::f32_bits(dec[0]) == 0x7FC00000u,
              "NaN code canonical decode");
        std::printf("NAN_CORNER scale=%u codes=0x%02x/0x%02x active=0x%x nf=%d\n",
                    unsigned(sc.code), unsigned(codes[0].code),
                    unsigned(codes[1].code), active, int(nf));

        std::memset(bf, 0, sizeof(bf));
        bf[0] = 0x7F80u;  // +Inf
        bf[1] = 0x3F80u;  // 1.0
        check_group_parity(bf, 2u, st, w, false, true);
        d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
        check(sc.code == 254u && nf, "Inf group e8=254 nf");
        check(active == 0x1u, "Inf group inf lane active, finite*0 zero");
        check(d169::f32_bits(dec[0]) == 0x7FC00000u &&
                  d169::f32_bits(dec[1]) == 0x00000000u,
              "Inf*0 -> NaN; 1.0*0 -> +0 decoded");
        std::printf("INF_CORNER scale=%u active=0x%x nf=%d codes=0x%02x/0x%02x "
                    "dec=0x%08x/0x%08x\n",
                    unsigned(sc.code), active, int(nf),
                    unsigned(codes[0].code), unsigned(codes[1].code),
                    d169::f32_bits(dec[0]), d169::f32_bits(dec[1]));
    }

    // (f) sign symmetry over every finite BF16 magnitude pair.
    {
        u64 pairs = 0, mism = 0;
        for (u32 mag = 1u; mag <= 0x7F7Fu; ++mag) {
            u16 bf[32]{};
            bf[0] = u16(mag);
            bf[1] = u16(mag | 0x8000u);
            Stats local;
            Witness lw;
            check_group_parity(bf, 2u, local, lw, false);
            mism += local.mism_scale + local.mism_code + local.mism_dec +
                    local.mism_active + local.mism_nf;
            d205::OracleGroup og;
            d205::oracle_quantize_group(bf, 2u, og);
            if (og.codes[0] != u8(og.codes[1] & 0x7Fu) ||
                og.decoded_bits[0] != (og.decoded_bits[1] & 0x7FFFFFFFu)) {
                ++mism;
            }
            ++pairs;
        }
        check(mism == 0u, "sign symmetry");
        std::printf("SYMMETRY pairs=%llu mismatches=%llu\n",
                    (unsigned long long)pairs, (unsigned long long)mism);
    }

    // (g) lane-position sweep with representative codes and tails.
    {
        const u16 reps[] = {0x0001u, 0x3A80u, 0x3A81u, 0x8000u, 0x0000u,
                            0x3B00u, 0x3F80u, 0x4380u, 0x43E0u, 0x0460u,
                            0x0461u, 0x7F7Fu};
        const u16 peaks[] = {0x3F80u, 0x4380u, 0x43E0u, 0x0461u};
        u64 pos_cases = 0;
        for (u16 p : peaks) {
            for (u16 r : reps) {
                for (u32 pos = 0; pos < 32u; ++pos) {
                    u16 bf[32];
                    for (u32 j = 0; j < 32u; ++j) bf[j] = p;
                    bf[pos] = r;
                    check_group_parity(bf, 32u, st, w, false);
                    ++pos_cases;
                }
            }
        }
        std::printf("POSITION_SWEEP cases=%llu ok\n",
                    (unsigned long long)pos_cases);
    }
    check(st.mism_scale == 0u && st.mism_code == 0u && st.mism_dec == 0u &&
              st.mism_active == 0u && st.mism_nf == 0u,
          "grouped corners parity");
    print_witness("WITNESS_CORNERS", w);
}

// ---------------------------------------------------------------------------
// T8: rival mask-before-rounding exhaustive peak-256 sweep + boundary
// regression test.
// ---------------------------------------------------------------------------
void test_rival_and_boundary() {
    g_ctx = "rival";
    u64 lanes = 0, mism_r1 = 0, mism_r1b = 0, mism_r2 = 0, false_dead = 0;
    u64 groups_diff_r1 = 0;
    u16 first_h = 0;
    bool have_first = false;
    for (u32 h = 0; h < 65536u; ++h) {
        if (!bf16_is_finite(u16(h))) continue;
        u16 bf[32]{};
        bf[0] = 0x4380u;  // 256 peak, scale 127, inv 1
        bf[1] = u16(h);
        d205::OracleGroup og;
        d205::oracle_quantize_group(bf, 2u, og);
        const u32 r1 = d205::rival_mask_raw_bf16_nonzero(bf, 2u);
        const u32 r1b = d205::rival_mask_raw_bits_nonzero(bf, 2u);
        const u32 r2 = d205::rival_mask_pre_e4m3_nonzero(bf, 2u, og.scale);
        const u32 d1 = (r1 ^ og.active) & 0x2u;
        const u32 d1b = (r1b ^ og.active) & 0x2u;
        const u32 d2 = (r2 ^ og.active) & 0x2u;
        if (d1 != 0u) {
            ++mism_r1;
            ++groups_diff_r1;
            if (!have_first) {
                first_h = u16(h);
                have_first = true;
            }
        }
        if (d1b != 0u) ++mism_r1b;
        if (d2 != 0u) ++mism_r2;
        false_dead += popcount32(og.active & ~r2);
        ++lanes;
    }
    check(lanes == 65280u, "all finite codes in peak-256 rival sweep");
    check(mism_r1 == 29952u && mism_r2 == 29952u,
          "rival false-live lane count 29952");
    check(mism_r1b == 29953u, "rival raw-bits includes -0 false-live");
    check(false_dead == 0u, "rival no false-dead");
    std::printf("RIVAL_PEAK256 lanes=%llu raw_false_live=%llu "
                "raw_bits_false_live=%llu pre_scaled_false_live=%llu "
                "false_dead=%llu groups_diff=%llu first_code=0x%04x\n",
                (unsigned long long)lanes, (unsigned long long)mism_r1,
                (unsigned long long)mism_r1b, (unsigned long long)mism_r2,
                (unsigned long long)false_dead,
                (unsigned long long)groups_diff_r1, unsigned(first_h));

    // Boundary regression test: exact E4M3 tie at 2^-10 = BF16 0x3A80.
    struct Case {
        u16 lane;
        u8 want_code;
        u32 want_dec;
        u32 want_mask;
    };
    const Case cases[] = {
        {0x3A7Fu, 0x00u, 0x00000000u, 0x1u},  // just below tie -> zero
        {0x3A80u, 0x00u, 0x00000000u, 0x1u},  // exact tie -> even zero
        {0x3A81u, 0x01u, 0x3B000000u, 0x3u},  // just above tie -> 2^-9
        {0xBA80u, 0x80u, 0x80000000u, 0x1u},  // negative exact tie -> -0
        {0xBA81u, 0x81u, 0xBB000000u, 0x3u},  // negative above -> -2^-9
    };
    for (const Case& c : cases) {
        u16 bf[32]{};
        bf[0] = 0x4380u;
        bf[1] = c.lane;
        d169::E8M0Scale sc{};
        d169::E4M3 codes[32];
        float dec[32];
        u32 active = 0;
        bool nf = false;
        d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
        check(sc.code == 127u, "boundary scale 127");
        check(codes[0].code == 0x78u, "boundary peak 256 code 0x78");
        check(codes[1].code == c.want_code, "boundary lane code");
        check(d169::f32_bits(dec[1]) == c.want_dec, "boundary decoded bits");
        check(active == c.want_mask, "boundary mask post-rounding");
        check(!nf, "boundary no nf");
    }
    // Explicit exact-tie witness print.
    {
        u16 bf[32]{};
        bf[0] = 0x4380u;
        bf[1] = 0x3A80u;
        d169::E8M0Scale sc{};
        d169::E4M3 codes[32];
        float dec[32];
        u32 active = 0;
        bool nf = false;
        d169::quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
        const u32 rival = d205::rival_mask_pre_e4m3_nonzero(bf, 2u, sc.code);
        std::printf("BOUNDARY_REGRESSION peak=0x4380 lane=0x3a80 scale=%u "
                    "codes=0x%02x,0x%02x dec1=0x%08x mask=0x%x rival=0x%x "
                    "nf=%d\n",
                    unsigned(sc.code), unsigned(codes[0].code),
                    unsigned(codes[1].code), d169::f32_bits(dec[1]), active,
                    rival, int(nf));
        check(active == 0x1u && rival == 0x3u, "rival false-live at tie");
    }
}

// ---------------------------------------------------------------------------
// T9: negative controls / mutants.
// ---------------------------------------------------------------------------
void test_mutants() {
    g_ctx = "mutants";
    // Mutant 1: pre-rounding mask on the boundary group.
    {
        u16 bf[32]{};
        bf[0] = 0x4380u;
        bf[1] = 0x3A80u;
        d205::OracleGroup og;
        d205::oracle_quantize_group(bf, 2u, og);
        const u32 mutant = d205::rival_mask_raw_bf16_nonzero(bf, 2u);
        check(mutant != og.active, "pre-mask mutant rejected");
        std::printf("MUTANT pre_mask rejected=1 mutant=0x%x oracle=0x%x\n",
                    mutant, og.active);
    }
    // Mutant 2: tie-away-from-zero vs RNE on all exact midpoints.
    {
        u64 tie_away_diff = 0, trunc_diff = 0;
        for (u32 m = 0; m < 126u; ++m) {
            const u64 sum = u64(e4m3_grid(m)) + u64(e4m3_grid(m + 1u));
            const u32 mid = u32(round_pow2_to_float<23, 8, 127>(sum, -10));
            for (u32 s = 0u; s < 2u; ++s) {
                const u32 bits = mid | (s << 31u);
                const u8 exp = d205::e4m3_encode_f32_bits_exact(bits);
                const u8 tie_away = u8((s << 7u) | (m + 1u));
                if (tie_away != exp) ++tie_away_diff;
                u8 trunc = u8((s << 7u) | m);
                if (trunc != exp) ++trunc_diff;
            }
        }
        check(tie_away_diff == 126u, "tie-away mutant rejected on 126 ties");
        check(trunc_diff == 126u, "truncation mutant rejected on 126 ties");
        std::printf("MUTANT tie_away rejected_ties=%llu truncation "
                    "rejected_ties=%llu\n",
                    (unsigned long long)tie_away_diff,
                    (unsigned long long)trunc_diff);
    }
    // Mutant 3: wrong signed zero (flip -0 code to +0).
    {
        u16 bf[32]{};
        bf[0] = 0x8000u;
        d205::OracleGroup og;
        d205::oracle_quantize_group(bf, 1u, og);
        const u32 mutant_dec = 0x00000000u;
        const u32 obs_dec = og.decoded_bits[0];
        check(og.codes[0] == 0x80u && obs_dec == 0x80000000u &&
                  mutant_dec != obs_dec,
              "wrong signed zero mutant rejected");
        std::printf("MUTANT wrong_signed_zero rejected=1 oracle_code=0x%02x "
                    "oracle_dec=0x%08x mutant_dec=0x%08x\n",
                    unsigned(og.codes[0]), obs_dec, mutant_dec);
    }
    // Mutant 4: scale off-by-one (threshold 0x0461 and peak-448 group).
    {
        u16 bf[32]{};
        bf[0] = 0x0461u;
        d205::OracleGroup good;
        d205::oracle_quantize_group(bf, 1u, good);
        check(good.scale == 1u && good.active == 1u, "scale witness baseline");
        // Peak 256 / lane 1.0: correct scale 127 -> code 0x38 (1.0);
        // wrong scale 128 halves scaled value to 0.5 -> code 0x30.
        u16 bf2[32]{};
        bf2[0] = 0x4380u;
        bf2[1] = 0x3F80u;
        d205::OracleGroup g2;
        d205::oracle_quantize_group(bf2, 2u, g2);
        check(g2.scale == 127u && g2.codes[1] == 0x38u, "scale witness 256");
        const u8 wrong_code = 0x30u;
        check(g2.codes[1] != wrong_code, "scale mutant code differs");
        std::printf("MUTANT scale_offby_one rejected=1 peak=0x0461 "
                    "oracle_scale=%u oracle_active=%u wrong_scale=0 "
                    "wrong_active=0 peak256_oracle_scale=127 "
                    "peak256_code=0x%02x wrong_scale128_code=0x%02x\n",
                    unsigned(good.scale), good.active,
                    unsigned(g2.codes[1]), unsigned(wrong_code));
    }
    // Mutant 5: hidden nonzero (decoded nonzero with mask cleared).
    {
        u16 bf[32]{};
        bf[0] = 0x4380u;
        bf[1] = 0x3B00u;  // 2^-9 -> min E4M3 subnormal code 0x01
        d205::OracleGroup og;
        d205::oracle_quantize_group(bf, 2u, og);
        check(og.active == 0x3u && og.codes[1] == 0x01u, "hidden nz baseline");
        const u32 mutant_active = og.active & ~0x2u;
        const u32 dec = og.decoded_bits[1];
        check(((mutant_active >> 1u) & 1u) == 0u &&
                  (dec & 0x7FFFFFFFu) != 0u,
              "hidden nonzero mutant detected");
        std::printf("MUTANT hidden_nonzero rejected=1 oracle_mask=0x%x "
                    "mutant_mask=0x%x decoded_lane1=0x%08x\n",
                    og.active, mutant_active, dec);
    }
    // Mutant 6: BF16 square without native BF16 rounding (truncate instead of
    // RNE) rejected over exhaustive BF16 clamp outputs.
    {
        u64 trunc_sq_diff = 0;
        for (u32 h = 0; h < 65536u; ++h) {
            const u16 exp = d205::bf16_relu_square_exact(u16(h));
            // Mutant: toward-zero truncation of exact product.
            if (!bf16_is_finite(u16(h)) || bf16_is_nan(u16(h))) continue;
            u16 mut = 0x0000u;
            if ((h & 0x8000u) == 0u) {
                const d205::BfMag bm = bf16_mag(u16(h));
                if (bm.m != 0u) {
                    const u64 sqM = bm.m * bm.m;
                    const int sqE = 2 * bm.e;
                    // Truncate: largest BF16 <= exact value (via exact bits).
                    const int lm = 63 - __builtin_clzll(sqM);
                    const int ev = lm + sqE;
                    if (ev > 127) {
                        mut = 0x7F7Fu;  // truncate overflow to max finite
                    } else if (ev >= -126) {
                        const int B = lm + 1;
                        u64 q = (B > 8) ? (sqM >> (B - 8)) : (sqM << (8 - B));
                        if (q == 0u) q = 1u;
                        mut = u16(((u64(ev + 127) << 7) & 0x7F80u) |
                                  (q & 0x7Fu));
                        if (mut == 0u) mut = 0x0080u;
                    } else {
                        mut = 0x0000u;
                    }
                }
            }
            if (mut != exp) ++trunc_sq_diff;
        }
        check(trunc_sq_diff > 0u, "square truncation mutant rejected");
        std::printf("MUTANT square_truncation rejected_diffs=%llu\n",
                    (unsigned long long)trunc_sq_diff);
    }
}

// ---------------------------------------------------------------------------
// T10: minimal producer integration using the bridge itself.
// ---------------------------------------------------------------------------
struct ABuf {
    u8* p = nullptr;
    size_t n = 0;
    ABuf() = default;
    ABuf(const ABuf&) = delete;
    ABuf& operator=(const ABuf&) = delete;
    ~ABuf() { std::free(p); }
    void alloc(size_t bytes) {
        std::free(p);
        p = nullptr;
        n = ((bytes + 127u) / 128u) * 128u;
        if (n < 128u) n = 128u;
        p = static_cast<u8*>(std::aligned_alloc(128u, n));
        if (p == nullptr) {
            std::fprintf(stderr, "alloc fail\n");
            std::exit(2);
        }
        std::memset(p, 0, n);
    }
};

struct ProdFixture {
    d169::Shape sh{};
    d169::RouteTable rt{};
    d169::ResidentMap map{};
    d169::Plan plan{};
    ABuf raw, fs, act, scale, active, force, uni, rec, epoch, perr, lay, yb,
        w2err;
    d169::Bufs b{};

    bool init(u32 Nw1, u32 Kw1, u32 Nw2, u32 Klive, u32 M, u32 tk,
              u32 experts, u32 Rlay, u32 ep, const std::vector<int32_t>& ids) {
        rt = d169::RouteTable{};
        if (d169::build_route_table(ids.data(), M, tk, experts, rt) !=
            d169::kOk)
            return false;
        if (d169::make_shape_ex(Nw1, Kw1, Nw2, Klive, M, tk, experts, rt.U,
                                Rlay, sh) != d169::kOk)
            return false;
        d169::identity_resident_map(experts, Rlay, map);
        if (d169::plan_slots(sh, rt, map, plan, ep) != d169::kOk) return false;
        raw.alloc(size_t(sh.S) * sh.Nw1 * 4u);
        fs.alloc(size_t(sh.Rlay) * sh.G * 4u);
        act.alloc(size_t(sh.S) * sh.Nw1 * 4u);
        scale.alloc(size_t(sh.S) * sh.G * sizeof(d169::E8M0Scale));
        active.alloc(size_t(sh.U) * sh.G * 4u);
        force.alloc(size_t(sh.U) * sh.G * 4u);
        uni.alloc(size_t(sh.U) * sh.G * 4u);
        rec.alloc(size_t(sh.S) * 4u);
        epoch.alloc(size_t(sh.S) * 4u);
        perr.alloc(4u);
        lay.alloc(size_t(sh.Rlay) * sh.rec_bytes);
        yb.alloc(size_t(sh.S) * sh.Nw2 * 4u);
        w2err.alloc(4u);
        b.raw = raw.p;
        b.force_static = fs.p;
        b.act = act.p;
        b.scale = scale.p;
        b.active = active.p;
        b.force = force.p;
        b.union_mask = uni.p;
        b.rec = rec.p;
        b.slot_epoch = epoch.p;
        b.prod_err = reinterpret_cast<u32*>(perr.p);
        b.lay = lay.p;
        b.y = yb.p;
        b.w2_err = reinterpret_cast<u32*>(w2err.p);
        return true;
    }
    float* rawf() { return reinterpret_cast<float*>(raw.p); }
    d169::E8M0Scale* scalep() {
        return reinterpret_cast<d169::E8M0Scale*>(scale.p);
    }
    float* actp() { return reinterpret_cast<float*>(act.p); }
    u32* activep() { return reinterpret_cast<u32*>(active.p); }
    u32* forcep() { return reinterpret_cast<u32*>(force.p); }
    u32* unip() { return reinterpret_cast<u32*>(union_mask_p()); }
    u32* union_mask_p() { return reinterpret_cast<u32*>(b.union_mask); }
    u32* recp() { return reinterpret_cast<u32*>(rec.p); }
    u32* epochp() { return reinterpret_cast<u32*>(epoch.p); }
    u32* perrp() { return reinterpret_cast<u32*>(perr.p); }
    u32* wsp() { return reinterpret_cast<u32*>(fs.p); }
};

void test_producer_integration() {
    g_ctx = "producer";
    // (a) exhaustive finite BF16-valued F32 accumulators through produce_bridge.
    {
        ProdFixture pf;
        const std::vector<int32_t> ids = {0};
        check(pf.init(32u, 32u, 32u, 32u, 1u, 1u, 1u, 1u, 1u, ids),
              "producer fixture init");
        u64 cases = 0, mism = 0, nf_cases = 0, hidden = 0;
        for (u32 h = 0; h < 65536u; ++h) {
            if (!bf16_is_finite(u16(h))) continue;
            pf.rawf()[0] = d169::bf16_to_f32(u16(h));
            const u32 err = d169::produce_bridge(pf.sh, pf.plan, pf.b, nullptr,
                                                 false);
            if (err != d169::kOk) ++mism;
            const u16 bf[32] = {d169::routed_activation_bf16(pf.rawf()[0])};
            d205::OracleGroup og;
            u16 full[32]{};
            full[0] = bf[0];
            d205::oracle_quantize_group(full, 32u, og);
            const d169::E8M0Scale* sc = pf.scalep();
            const u32* act_m = pf.activep();
            const float* ap = pf.actp();
            if (sc[0].code != og.scale || act_m[0] != og.active ||
                ((pf.perrp()[0] != 0u) != og.nonfinite)) {
                ++mism;
            }
            if (pf.perrp()[0] != 0u) ++nf_cases;
            for (u32 j = 0; j < 32u; ++j) {
                if (d169::f32_bits(ap[j]) != og.decoded_bits[j]) ++mism;
                const bool live = ((act_m[0] >> j) & 1u) != 0u;
                const bool nz = (d169::f32_bits(ap[j]) & 0x7FFFFFFFu) != 0u;
                if (!live && nz) ++hidden;
            }
            if (pf.recp()[0] != pf.plan.rec[0] ||
                pf.epochp()[0] != pf.plan.epoch)
                ++mism;
            ++cases;
        }
        check(mism == 0u && hidden == 0u && nf_cases == 0u,
              "producer exhaustive finite parity");
        std::printf("PRODUCER_FINITE cases=%llu mismatches=%llu hidden_nz=%llu "
                    "prod_err_nonzero=%llu\n",
                    (unsigned long long)cases, (unsigned long long)mism,
                    (unsigned long long)hidden, (unsigned long long)nf_cases);
        // Non-finite raw inputs: prod_err flags and canonical NaN output.
        pf.rawf()[0] = std::numeric_limits<float>::infinity();
        check(d169::produce_bridge(pf.sh, pf.plan, pf.b, nullptr, false) ==
                  d169::kOk,
              "inf raw produce ok");
        check((pf.perrp()[0] & u32(d169::kProdNonFinite)) != 0u,
              "inf raw prod_err");
        check(pf.scalep()[0].code == 127u && pf.activep()[0] == 0x1u,
              "inf raw activation 256");
        const u32 inf_err = pf.perrp()[0];
        pf.rawf()[0] = std::numeric_limits<float>::quiet_NaN();
        check(d169::produce_bridge(pf.sh, pf.plan, pf.b, nullptr, false) ==
                  d169::kOk,
              "nan raw produce ok");
        check((pf.perrp()[0] & u32(d169::kProdNonFinite)) != 0u,
              "nan raw prod_err");
        check(pf.activep()[0] == 0x1u &&
                  d169::f32_bits(pf.actp()[0]) == 0x7FC00000u,
              "nan raw active canonical nan");
        const u32 nan_err = pf.perrp()[0];
        const u32 verr =
            d169::verify_bridge_outputs(pf.sh, pf.plan, pf.b, false);
        check((verr & d169::kNonFinite) != 0u, "nan raw verify flags nf");
        std::printf("PRODUCER_NONFINITE inf_err=0x%x nan_err=0x%x "
                    "nan_verify=0x%x\n",
                    inf_err, nan_err, verr);
    }

    // (b) tail + skipped slot + force/union + guards via minimal fixture.
    {
        ProdFixture pf;
        const std::vector<int32_t> ids = {0, -1};
        check(pf.init(96u, 32u, 32u, 70u, 1u, 2u, 1u, 1u, 7u, ids),
              "tail fixture init");
        check(pf.sh.G == 3u && pf.sh.S == 2u && pf.sh.U == 1u,
              "tail fixture shape");
        float* raw = pf.rawf();
        for (u32 s = 0u; s < 2u; ++s)
            for (u32 k = 0u; k < 96u; ++k)
                raw[size_t(s) * 96u + k] = 12345.0f + float(k);  // garbage init
        // Slot 0 active; populate used lanes with diverse values.
        for (u32 k = 0u; k < 70u; ++k) {
            const float v = (k % 7u == 0u) ? -4.0f
                          : (k % 11u == 0u) ? 10000.0f
                          : (k % 13u == 0u) ? 0.0f
                          : (0.25f + 0.125f * float(k & 63u));
            raw[k] = v;
        }
        // Tail lanes 70..95 of slot 0 are garbage and must not be read.
        // Slot 1 is skipped: leave garbage raw, producer must clear outputs.
        u32* fsp = pf.wsp();
        fsp[0] = 0xFFFFFFFFu;
        fsp[1] = 0x80000001u;
        fsp[2] = 0x0000000Fu;  // valid for used=6 is 0x3F
        const u8* rawb = reinterpret_cast<const u8*>(raw);
        std::vector<u8> raw_before(rawb, rawb + 2u * 96u * sizeof(float));
        u32 st_err = d169::produce_bridge(pf.sh, pf.plan, pf.b, nullptr, false);
        check(st_err == d169::kOk, "tail produce ok");
        check(std::memcmp(raw_before.data(), raw,
                          raw_before.size()) == 0,
              "raw not mutated by producer");
        const d169::E8M0Scale* sc = pf.scalep();
        const float* ap = pf.actp();
        const u32* act_m = pf.activep();
        const u32* fm = pf.forcep();
        const u32* um = pf.unip();
        const u32* rp = pf.recp();
        const u32* ep = pf.epochp();
        const u32 used_full[3] = {32u, 32u, 6u};
        const u32 valid_w[3] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0x3Fu};
        u64 mism = 0, hidden = 0;
        for (u32 s = 0u; s < 2u; ++s) {
            const bool skipped = !pf.plan.slot[s].active;
            if (skipped) {
                if (rp[s] != d169::kRecInactive || ep[s] != 7u) ++mism;
                for (u32 g = 0u; g < 3u; ++g) {
                    if (sc[s * 3u + g].code != 0u) ++mism;
                    for (u32 j = 0u; j < 32u; ++j) {
                        if (d169::f32_bits(ap[s * 96u + g * 32u + j]) != 0u)
                            ++mism;
                    }
                }
                continue;
            }
            if (rp[s] != pf.plan.rec[s] || ep[s] != 7u) ++mism;
            for (u32 g = 0u; g < 3u; ++g) {
                const u32 used = used_full[g];
                u16 bf[32]{};
                for (u32 j = 0u; j < used; ++j)
                    bf[j] = d169::routed_activation_bf16(
                        raw[s * 96u + g * 32u + j]);
                d205::OracleGroup og;
                d205::oracle_quantize_group(bf, used, og);
                if (sc[s * 3u + g].code != og.scale) ++mism;
                if (act_m[g] != og.active) ++mism;
                if (fm[g] != (fsp[g] & valid_w[g])) ++mism;
                if (um[g] != (act_m[g] | fm[g])) ++mism;
                if ((act_m[g] & ~valid_w[g]) != 0u) ++mism;
                for (u32 j = 0u; j < 32u; ++j) {
                    const u32 db = d169::f32_bits(ap[s * 96u + g * 32u + j]);
                    if (db != og.decoded_bits[j]) ++mism;
                    const bool live = ((act_m[g] >> j) & 1u) != 0u;
                    const bool nz = (db & 0x7FFFFFFFu) != 0u;
                    if (!live && nz) ++hidden;
                }
            }
        }
        check(mism == 0u && hidden == 0u, "tail/skipped producer parity");
        check(pf.perrp()[0] == 0u, "tail prod_err clean");
        const u32 verr =
            d169::verify_bridge_outputs(pf.sh, pf.plan, pf.b, false);
        check(verr == d169::kOk, "tail verify_bridge_outputs ok");
        std::printf("PRODUCER_TAIL G=3 used=32,32,6 slots=2 active=1 skipped=1 "
                    "mismatches=%llu hidden_nz=%llu verify=0x%x\n",
                    (unsigned long long)mism, (unsigned long long)hidden,
                    verr);
    }
}

}  // namespace

int main() {
    std::printf("D205 ORACLE START\n");
    test_codec();
    test_bf16_stages();
    test_e8m0_exhaustive();
    test_quantize_single_exhaustive();
    test_quantize_shared_exhaustive();
    test_midpoints_end_to_end();
    test_grouped_corners();
    test_rival_and_boundary();
    test_mutants();
    test_producer_integration();
    std::printf("PASS d205 checks=%llu\n", (unsigned long long)g_checks);
    return 0;
}
