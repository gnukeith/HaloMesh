// LD-DEC21 host verification suite (CPU only, no HIP/GPU).
//
// Proves:
//   1. Exhaustive 256 packed bytes x 256 UE8M0 scales exact BF16 decode
//      (fast exponent-add vs canonical slow, special scales, negative
//      control proving fast path wrong on {0,1,253..255}) + BF16 RNE.
//   2. Deterministic tanh-clamped squared ReLU + relu2_to_bf16 conversion.
//   3. Packed tile_nz layout (word/shift <-> byte view), oracle mask from H,
//      padding bits for partial m64 groups, stats.
//   4. Bit-exact CPU WMMA simulation of the full FFN pipeline:
//        Arm A (bf16 gemm -> relu2_bf16 -> bf16 gemm)
//        Arm B (fused W1+relu2+mask -> W2 skip kernel)
//      vs direct CPU two-layer reference on EXACT fixtures, partial M,
//      SPECIAL W1 (sc=255 NaN, isolated sc=0/1 subnormal 0x11 rows, normal
//      0x77 rows, sc=0 0x99 neg->+0 row), SPECIAL W2 (NaN/Inf guard on
//      zero-mask block, normal sc=0/1 ratio rows, subnormal sc=0/1
//      FTZ-observation rows,
//      negative control skipping guard), structured K32 skip fixture,
//      partial-mblk checkerboard mask, mask corruption negative control,
//      fast-only decode negative control, K-order and fragment replication
//      negative controls.
//   5. Fixture calibration: EXACT dense K=5632 0% saturated active tanh;
//      timing dense/struct active range & dead block fractions; uniform
//      sparsity targets {0.85,0.90,0.95} realized within tolerance; special
//      sc=0/1 slow-vs-fast separation with exact BF16 bits 0x77 -> 0x0140/
//      0x01C0 (normal) and 0x11 -> 0x0020/0x0040 vs fast 0xFF80/0x0000.
//   6. Launch validators (incl. 4-byte rounded w1 mask), parse_u32_strict
//      (incl. hi<9 wrap), sat_add/diff, < 240 MiB bounds.

#include "flash_prefill_ffn_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace flashprefill;

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "TEST_FAIL: %s\n", what);
        ++g_failures;
    }
}

uint32_t diff_bits_u16(const uint16_t* a, const uint16_t* b, size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0u; i < n; ++i)
        if (a[i] != b[i]) d = sat_add_u32(d, 1u);
    return d;
}

uint32_t diff_bytes(const uint8_t* a, const uint8_t* b, size_t n) {
    uint32_t d = 0u;
    for (size_t i = 0u; i < n; ++i)
        if (a[i] != b[i]) d = sat_add_u32(d, 1u);
    return d;
}

uint16_t ref_bf16_weight(uint32_t nib, uint32_t sc) {
    static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const uint32_t m = nib & 7u;
    double e = mag[m];
    if (m != 0u && (nib & 8u) != 0u) e = -e;
    if (sc == 255u) return 0x7FC0u;
    const float w =
        static_cast<float>(std::ldexp(e, static_cast<int>(sc) - 127));
    const __bf16 b = static_cast<__bf16>(w);
    uint16_t u = 0u;
    std::memcpy(&u, &b, 2u);
    if ((u & 0x7F80u) == 0x7F80u && (u & 0x007Fu) != 0u) return 0x7FC0u;
    return u;
}

uint32_t ref_f32_weight_bits(uint32_t nib, uint32_t sc) {
    static const double mag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const uint32_t m = nib & 7u;
    if (sc == 255u) return 0x7FC00000u;
    double e = mag[m];
    if (m != 0u && (nib & 8u) != 0u) e = -e;
    const float w =
        static_cast<float>(std::ldexp(e, static_cast<int>(sc) - 127));
    uint32_t u = 0u;
    std::memcpy(&u, &w, 4u);
    return u;
}

void test_decode() {
    uint32_t nib_mismatch = 0u;
    uint32_t slow_mismatch = 0u;
    uint32_t f32_mismatch = 0u;
    for (uint32_t nib = 0u; nib < 16u; ++nib) {
        for (uint32_t sc = 0u; sc < 256u; ++sc) {
            const uint32_t got_slow = dequant_weight_bf16_slow(nib, sc);
            if (got_slow != ref_bf16_weight(nib, sc)) ++slow_mismatch;
            if (weight_f32_bits(nib, sc) != ref_f32_weight_bits(nib, sc))
                ++f32_mismatch;
        }
        if (e2m1_bf16_bits(nib) != ref_bf16_weight(nib, 127u)) ++nib_mismatch;
    }
    uint32_t fast_mismatch = 0u;
    uint32_t special_mismatch = 0u;
    uint32_t fast_on_special_mismatch = 0u;
    uint32_t fast_tested = 0u;
    uint32_t special_tested = 0u;
    uint32_t lut_init_mismatch = 0u;
    for (uint32_t byte = 0u; byte < 256u; ++byte) {
        const uint32_t want_lut =
            uint32_t(ref_bf16_weight(byte & 15u, 127u)) |
            (uint32_t(ref_bf16_weight(byte >> 4u, 127u)) << 16u);
        if (e2m1_pair_bf16_bits(byte) != want_lut) ++lut_init_mismatch;
        for (uint32_t sc = 0u; sc < 256u; ++sc) {
            const uint32_t want = uint32_t(ref_bf16_weight(byte & 15u, sc)) |
                                  (uint32_t(ref_bf16_weight(byte >> 4u, sc))
                                   << 16u);
            if (scale_is_slow(sc)) {
                ++special_tested;
                if (decode_byte_pair_bf16(byte, sc) != want) ++special_mismatch;
                if (scale_pair_fast(e2m1_pair_bf16_bits(byte), sc) != want)
                    ++fast_on_special_mismatch;
            } else {
                ++fast_tested;
                if (scale_pair_fast(e2m1_pair_bf16_bits(byte), sc) != want)
                    ++fast_mismatch;
            }
        }
    }
    uint32_t slow_flag_mismatch = 0u;
    for (uint32_t sc = 0u; sc < 256u; ++sc) {
        const bool want = sc <= 1u || sc >= 253u;
        if (scale_is_slow(sc) != want) ++slow_flag_mismatch;
    }
    check(nib_mismatch == 0u, "unscaled E2M1 nibble BF16 parity");
    check(lut_init_mismatch == 0u, "pair LUT init parity");
    check(f32_mismatch == 0u, "FP32 weight reference parity");
    check(slow_mismatch == 0u, "slow BF16 decode parity all 16x256");
    check(fast_mismatch == 0u, "fast exponent-add parity 256x251 scales");
    check(special_mismatch == 0u, "special scale slow decode parity");
    check(slow_flag_mismatch == 0u, "scale_is_slow classification");
    check(fast_on_special_mismatch > 0u,
          "negative control: fast path must mismatch special scales");
    check(scale_pair_fast(0u, 130u) == 0u, "zero pair stays +0");
    check(e2m1_bf16_bits(0x8u) == 0x0000u, "nibble 0x8 canonical +0");
    check(dequant_weight_bf16_slow(0x8u, 127u) == 0x0000u,
          "slow nibble 0x8 canonical +0");

    // BF16 RNE conversion check on finite random floats and specials.
    uint32_t bf16_rne_mismatch = 0u;
    uint64_t s = 0x5EED1234ABCDEF01ull;
    for (uint32_t i = 0u; i < 100000u; ++i) {
        const uint32_t ub = static_cast<uint32_t>(splitmix64(s));
        const float f = bits_to_f32(ub);
        if (!is_finite_f32(f)) continue;
        const __bf16 b = static_cast<__bf16>(f);
        uint16_t u = 0u;
        std::memcpy(&u, &b, 2u);
        if ((u & 0x7F80u) == 0x7F80u && (u & 0x007Fu) != 0u) u = 0x7FC0u;
        if (f32_bits_to_bf16_rne(ub) != u) ++bf16_rne_mismatch;
    }
    check(f32_bits_to_bf16_rne(0x7FC00001u) == 0x7FC0u, "bf16 NaN canonical");
    check(f32_bits_to_bf16_rne(0x7F800000u) == 0x7F80u, "bf16 +Inf");
    check(f32_bits_to_bf16_rne(0xFF800000u) == 0xFF80u, "bf16 -Inf");
    check(f32_bits_to_bf16_rne(0x00000000u) == 0x0000u, "bf16 +0");
    check(bf16_rne_mismatch == 0u, "bf16 RNE finite parity vs __bf16");

    std::printf("DECODE bytes=256 scales=256 pairs=65536 nibbles=16 "
                "nib_mismatch=%u lut_init_mismatch=%u slow_mismatch=%u "
                "f32_mismatch=%u fast_mismatch=%u fast_tested=%u "
                "special_mismatch=%u special_tested=%u "
                "fast_on_special_mismatch=%u bf16_rne_mismatch=%u\n",
                nib_mismatch, lut_init_mismatch, slow_mismatch, f32_mismatch,
                fast_mismatch, fast_tested, special_mismatch, special_tested,
                fast_on_special_mismatch, bf16_rne_mismatch);
}

float relu2_literal_formula(float y) {
    if (is_nan_f32(y)) return bits_to_f32(0x7FC00000u);
    const float c = clamp_tanh_f32(y);
    const float r = (c > 0.0f) ? c : 0.0f;
    return fp_mul(r, r);
}

uint32_t ulp_diff_f32(float a, float b) {
    const uint32_t ua = f32_to_bits(a);
    const uint32_t ub = f32_to_bits(b);
    auto order = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? -int64_t(u & 0x7FFFFFFFu)
                                 : int64_t(u & 0x7FFFFFFFu);
    };
    const int64_t d = order(ua) - order(ub);
    return static_cast<uint32_t>(d < 0 ? -d : d);
}

void test_relu2() {
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0xBF800000u, 0xFF800000u, 0x7F800000u,
        0x7FC00000u, 0x7F800001u, 0xFFC0AB01u, 0x00000001u, 0x80000001u,
        0x00800000u, 0x3F000000u, 0x3F800000u, 0x41800000u, 0xC1800000u,
        0x42C80000u, 0x447A0000u, 0x43104800u};
    uint32_t special_mismatch = 0u;
    for (size_t i = 0u; i < sizeof(specials) / sizeof(specials[0]); ++i) {
        const float y = bits_to_f32(specials[i]);
        const float got = relu2_f32(y);
        const float want = relu2_literal_formula(y);
        if (f32_to_bits(got) != f32_to_bits(want)) ++special_mismatch;
        if (f32_to_bits(got) == 0x80000000u) ++special_mismatch;
    }
    check(f32_to_bits(relu2_f32(bits_to_f32(0x7FC00000u))) == 0x7FC00000u,
          "relu2 canonical NaN");
    check(f32_to_bits(relu2_f32(bits_to_f32(0x7F800000u))) == 0x43800000u,
          "relu2(+Inf) == 256.0f");
    check(f32_to_bits(relu2_f32(bits_to_f32(0xFF800000u))) == 0u,
          "relu2(-Inf) == +0.0f");
    check(f32_to_bits(relu2_f32(bits_to_f32(0x80000000u))) == 0u,
          "relu2(-0) == +0.0f");
    check(special_mismatch == 0u, "relu2 specials match formula");
    check(relu2_to_bf16_bits(0.0f) == 0x0000u, "relu2 bf16 zero");
    check(relu2_to_bf16_bits(-1.0f) == 0x0000u, "relu2 bf16 negative zero");
    check(relu2_to_bf16_bits(bits_to_f32(0x7F800000u)) == 0x4380u,
          "relu2 bf16 +Inf 256");
    check(relu2_to_bf16_bits(bits_to_f32(0x7FC00000u)) == 0x7FC0u,
          "relu2 bf16 NaN canonical");

    uint64_t s = 0x123456789ABCDEF0ull;
    uint32_t formula_mismatch = 0u;
    uint32_t neg_zero = 0u;
    uint32_t max_ulp_double = 0u;
    uint32_t tanh_ulp_mismatch = 0u;
    uint64_t hash_relu2 = 0xCBF29CE484222325ull;
    for (uint32_t i = 0u; i < 200000u; ++i) {
        uint32_t ub = static_cast<uint32_t>(splitmix64(s));
        if ((i & 1u) == 0u) {
            ub = (ub & 0x80000000u) |
                 ((0x30000000u + ((ub >> 2u) % 0x28000000u)) & 0x7FFFFFFFu);
        }
        const float y = bits_to_f32(ub);
        const float got = relu2_f32(y);
        const float want = relu2_literal_formula(y);
        if (f32_to_bits(got) != f32_to_bits(want)) ++formula_mismatch;
        if (f32_to_bits(got) == 0x80000000u) ++neg_zero;
        hash_relu2 ^= f32_to_bits(got);
        hash_relu2 *= 0x100000001B3ull;
        if (is_finite_f32(y) && (i % 4u) == 0u) {
            const float t = tanh_f32(y);
            const float td =
                static_cast<float>(std::tanh(static_cast<double>(y)));
            const uint32_t ulp = ulp_diff_f32(t, td);
            if (ulp > max_ulp_double) max_ulp_double = ulp;
            if (ulp > 2u) ++tanh_ulp_mismatch;
        }
    }
    for (uint32_t i = 0u; i < 4096u; ++i) {
        const uint32_t ub = static_cast<uint32_t>(splitmix64(s));
        const float y = bits_to_f32(ub);
        if (f32_to_bits(relu2_f32(y)) != f32_to_bits(relu2_literal_formula(y)))
            ++formula_mismatch;
        if (f32_to_bits(relu2_f32(y)) == 0x80000000u) ++neg_zero;
    }
    check(formula_mismatch == 0u, "relu2 shortcut matches literal formula");
    check(neg_zero == 0u, "relu2 never emits -0.0f");
    check(max_ulp_double <= 2u, "tanh within 2 ULP of double tanh");
    check(tanh_ulp_mismatch == 0u, "tanh ULP bound");
    check(f32_to_bits(relu2_f32(-3.0f)) == 0u, "negative relu2 zero");
    check(f32_to_bits(tanh_f32(-1.25f)) ==
              (f32_to_bits(tanh_f32(1.25f)) | 0x80000000u),
          "tanh oddness");

    std::printf("RELU2 special_mismatch=%u formula_mismatch=%u neg_zero=%u "
                "max_ulp_double=%u tanh_ulp_mismatch=%u hash_relu2=0x%llx\n",
                special_mismatch, formula_mismatch, neg_zero, max_ulp_double,
                tanh_ulp_mismatch,
                static_cast<unsigned long long>(hash_relu2));
}

void test_mask_layout() {
    check(tile_nz_required_bytes(64u, 7168u) == 224u, "mask bytes routed M64");
    check(tile_nz_required_bytes(160u, 7552u) == 708u, "mask bytes dense M160");
    check(tile_nz_required_bytes(256u, 7552u) == 944u,
          "mask bytes dense M256 max");
    check(tile_nz_required_bytes(kMaxM, kMaxNMid) <= kTileNzAllocBytes,
          "mask alloc fits");

    // Word/shift <-> byte view equivalence for every nibble.
    bool layout_bad = false;
    const uint32_t groups = 3u;
    const uint32_t G = 3u;  // K = 96
    const uint32_t k16_tiles = 2u * G;
    uint32_t words[kTileNzAllocBytes / 4u];
    std::memset(words, 0, sizeof(words));
    uint8_t* bytes = reinterpret_cast<uint8_t*>(words);
    for (uint32_t g = 0u; g < groups; ++g) {
        for (uint32_t t = 0u; t < k16_tiles; ++t) {
            const uint32_t nib =
                ((g * 7u + t * 3u) & 0xFu) | 0x1u;  // 4-bit nonzero pattern
            const uint32_t wi = mask_word_index(g, t, k16_tiles);
            const uint32_t sh = mask_word_shift(g, t, k16_tiles);
            words[wi] |= (nib << sh);
            const uint32_t bi = g * G + (t >> 1u);
            const uint32_t bit = (t & 1u) * 4u;
            if (((bytes[bi] >> bit) & 0xFu) != nib) layout_bad = true;
        }
    }
    check(!layout_bad, "mask word/shift matches byte view");

    // Oracle mask on synthetic H (M=32, Nmid=64 -> 2 m16 x 4 k16 tiles).
    const uint32_t M = 32u;
    const uint32_t Nmid = 64u;
    const uint32_t mask_bytes = tile_nz_required_bytes(M, Nmid);  // 2 bytes
    check(mask_bytes == 2u, "synthetic mask bytes");
    std::vector<uint16_t> h(size_t(M) * Nmid, 0u);
    h[size_t(3u) * Nmid + 20u] = 0x3F80u;  // m16=0, k16=1
    h[size_t(20u) * Nmid + 50u] = 0x4380u; // m16=1, k16=3
    uint32_t mask_words[kTileNzAllocBytes / 4u];
    ref_mask_from_h(h.data(), M, Nmid, mask_words, mask_bytes);
    const uint8_t* mb = reinterpret_cast<const uint8_t*>(mask_words);
    check(mb[0] == 0x10u, "oracle mask byte0 (mblk0, k16=1 odd high nibble)");
    check(mb[1] == 0x20u, "oracle mask byte1 (mblk1, k16=3 high nibble)");
    for (uint32_t i = 2u; i < mask_bytes; ++i) check(mb[i] == 0u, "zero tail");
    TileMaskStats st = ref_mask_stats(h.data(), M, Nmid);
    check(st.valid_tiles == 8u && st.zero_tiles == 6u, "mask stats tiles");
    check(st.zero_mask_bytes == 0u, "mask stats zero bytes");
    // Negative control: zeroing the only nonzero element clears the bit.
    h[size_t(3u) * Nmid + 20u] = 0u;
    uint32_t mask_words2[kTileNzAllocBytes / 4u];
    ref_mask_from_h(h.data(), M, Nmid, mask_words2, mask_bytes);
    const uint8_t* mb2 = reinterpret_cast<const uint8_t*>(mask_words2);
    check(mb2[0] == 0x00u && mb2[1] == 0x20u, "oracle mask sensitivity");

    // Padding bits for M=160 (3 m64 groups; last group has 2 valid m16).
    std::vector<uint16_t> h160(size_t(160u) * 64u, 0u);
    h160[size_t(159u) * 64u + 16u] = 0x4380u;  // m16=9 (g=2,mblk=1), k16=1
    uint32_t words160[kTileNzAllocBytes / 4u];
    const uint32_t bytes160 = tile_nz_required_bytes(160u, 64u);
    check(bytes160 == 6u, "M160 mask bytes");
    ref_mask_from_h(h160.data(), 160u, 64u, words160, bytes160);
    const uint8_t* b160 = reinterpret_cast<const uint8_t*>(words160);
    check(b160[2u * 2u + 0u] == 0x20u, "M160 valid bit mblk1 k16=1");
    check(b160[2u * 2u + 1u] == 0x00u, "M160 padding mblk2,3 zero");

    std::printf("MASK layout_bad=0 oracle_ok=1 stats_valid=%u stats_zero=%u "
                "m160_bytes=%u\n",
                st.valid_tiles, st.zero_tiles, bytes160);
}

struct SmallShape {
    uint32_t M, Kin, Nmid, Nout;
    uint64_t seed;
};

// --- Small helper: run Arm A / Arm B CPU simulations on a fixture. ---
bool run_sim_exact(const SmallShape& sh, uint32_t& h_mismatch,
                   uint32_t& mask_mismatch, uint32_t& y_mismatch,
                   uint32_t& y_ab_diffs, SimW2Stats* stats) {
    const uint32_t M = sh.M;
    const uint32_t Kin = sh.Kin;
    const uint32_t Nmid = sh.Nmid;
    const uint32_t Nout = sh.Nout;
    const uint32_t mask_bytes = tile_nz_required_bytes(M, Nmid);
    std::vector<uint16_t> x(size_t(M) * Kin);
    std::vector<uint8_t> w1n(size_t(Nmid) * (Kin / 2u));
    std::vector<uint8_t> w1s(size_t(Nmid) * (Kin / 32u));
    std::vector<uint8_t> w2n(size_t(Nout) * (Nmid / 2u));
    std::vector<uint8_t> w2s(size_t(Nout) * (Nmid / 32u));
    fill_exact_x(x.data(), M, Kin, sh.seed);
    fill_exact_w1(w1n.data(), w1s.data(), Nmid, Kin, sh.seed + 1u);
    fill_exact_w2(w2n.data(), w2s.data(), Nout, Nmid, sh.seed + 2u);

    std::vector<uint16_t> w1b(size_t(Nmid) * Kin);
    std::vector<uint16_t> w2b(size_t(Nout) * Nmid);
    ref_dequant_bf16(w1n.data(), w1s.data(), Nmid, Kin, w1b.data());
    ref_dequant_bf16(w2n.data(), w2s.data(), Nout, Nmid, w2b.data());

    std::vector<uint16_t> h_ref(size_t(M) * Nmid);
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t n = 0u; n < Nmid; ++n) {
            const float v = ref_gemm_element(x.data(), w1b.data(), m, n, Kin,
                                             true);
            h_ref[size_t(m) * Nmid + n] =
                static_cast<uint16_t>(f32_bits_to_bf16_rne(f32_to_bits(v)));
        }
    std::vector<float> y_ref(size_t(M) * Nout);
    for (uint32_t m = 0u; m < M; ++m)
        for (uint32_t n = 0u; n < Nout; ++n)
            y_ref[size_t(m) * Nout + n] =
                ref_gemm_element(h_ref.data(), w2b.data(), m, n, Nmid, false);

    // Arm A simulation.
    std::vector<float> hpre(size_t(M) * Nmid, 0.0f);
    if (!simulate_gemm_fp32_cpu<false>(x.data(), nullptr, nullptr, w1b.data(),
                                       M, Nmid, Kin, hpre.data()))
        return false;
    std::vector<uint16_t> h_a(size_t(M) * Nmid);
    for (size_t i = 0u; i < h_a.size(); ++i)
        h_a[i] = static_cast<uint16_t>(relu2_to_bf16_bits(hpre[i]));
    std::vector<uint32_t> mask_a(kTileNzAllocBytes / 4u, 0u);
    ref_mask_from_h(h_a.data(), M, Nmid, mask_a.data(), mask_bytes);
    std::vector<float> y_a(size_t(M) * Nout, 0.0f);
    if (!simulate_gemm_fp32_cpu<false>(h_a.data(), nullptr, nullptr, w2b.data(),
                                       M, Nout, Nmid, y_a.data()))
        return false;

    // Arm B simulation.
    std::vector<uint16_t> h_b(size_t(M) * Nmid, 0xAAAAu);
    std::vector<uint32_t> mask_b(kTileNzAllocBytes / 4u, 0xFFFFFFFFu);
    std::memset(mask_b.data(), 0, mask_bytes);
    if (!simulate_w1_fused_cpu(x.data(), w1n.data(), w1s.data(), M, Nmid, Kin,
                               h_b.data(), mask_b.data(), mask_bytes))
        return false;
    std::vector<float> y_b(size_t(M) * Nout, 0x7FC00000u);
    SimW2Stats st{};
    if (!simulate_w2_skip_cpu(h_b.data(), w2n.data(), w2s.data(), M, Nout,
                              Nmid, mask_b.data(), mask_bytes, y_b.data(),
                              false, &st))
        return false;
    if (stats != nullptr) *stats = st;

    h_mismatch = diff_bits_u16(h_a.data(), h_ref.data(), h_a.size()) +
                 diff_bits_u16(h_b.data(), h_ref.data(), h_b.size());
    mask_mismatch =
        diff_bytes(reinterpret_cast<const uint8_t*>(mask_a.data()),
                   reinterpret_cast<const uint8_t*>(mask_b.data()), mask_bytes);
    y_mismatch = diff_bits_u32(y_a.data(), y_ref.data(), y_a.size()) +
                 diff_bits_u32(y_b.data(), y_ref.data(), y_b.size());
    y_ab_diffs = diff_bits_u32(y_a.data(), y_b.data(), y_a.size());
    return true;
}

void test_wmma_ffn_simulation() {
    const SmallShape shapes[] = {
        {64u, 64u, 64u, 64u, 1ull},
        {17u, 64u, 64u, 64u, 3ull},
        {160u, 96u, 128u, 64u, 2ull},
    };
    uint32_t exact_h_mismatch = 0u;
    uint32_t exact_mask_mismatch = 0u;
    uint32_t exact_y_mismatch = 0u;
    uint32_t exact_y_ab = 0u;
    uint32_t sim_fails = 0u;
    for (const SmallShape& sh : shapes) {
        uint32_t hm = 0u, mm = 0u, ym = 0u, yab = 0u;
        SimW2Stats st{};
        if (!run_sim_exact(sh, hm, mm, ym, yab, &st)) ++sim_fails;
        exact_h_mismatch += hm;
        exact_mask_mismatch += mm;
        exact_y_mismatch += ym;
        exact_y_ab += yab;
    }
    check(sim_fails == 0u, "exact simulation runs");
    check(exact_h_mismatch == 0u, "exact sim H parity");
    check(exact_mask_mismatch == 0u, "exact sim mask parity");
    check(exact_y_mismatch == 0u, "exact sim Y parity");
    check(exact_y_ab == 0u, "exact sim Arm A vs Arm B parity");

    // Partial M=17 poison guard: padded output tails must stay sentinel.
    {
        const SmallShape sh{17u, 64u, 64u, 64u, 3ull};
        std::vector<uint16_t> x(size_t(17u) * 64u);
        std::vector<uint8_t> w1n(size_t(64u) * 32u), w1s(64u * 2u);
        std::vector<uint8_t> w2n(size_t(64u) * 32u), w2s(64u * 2u);
        fill_exact_x(x.data(), 17u, 64u, sh.seed);
        fill_exact_w1(w1n.data(), w1s.data(), 64u, 64u, sh.seed + 1u);
        fill_exact_w2(w2n.data(), w2s.data(), 64u, 64u, sh.seed + 2u);
        const uint32_t mask_bytes = tile_nz_required_bytes(17u, 64u);
        std::vector<uint16_t> h_pad(size_t(64u) * 64u, 0xDEADu);
        std::vector<uint32_t> mask(kTileNzAllocBytes / 4u, 0u);
        std::memset(mask.data(), 0, mask_bytes);
        check(simulate_w1_fused_cpu(x.data(), w1n.data(), w1s.data(), 17u, 64u,
                                    64u, h_pad.data(), mask.data(), mask_bytes),
              "partial M W1 sim");
        std::vector<float> y_pad(size_t(64u) * 64u, bits_to_f32(0xFFFFFFFFu));
        check(simulate_w2_skip_cpu(h_pad.data(), w2n.data(), w2s.data(), 17u,
                                   64u, 64u, mask.data(), mask_bytes,
                                   y_pad.data(), false, nullptr),
              "partial M W2 sim");
        for (uint32_t m = 17u; m < 64u; ++m)
            for (uint32_t n = 0u; n < 64u; ++n)
                if (f32_to_bits(y_pad[size_t(m) * 64u + n]) != 0xFFFFFFFFu)
                    ++exact_y_ab;
        for (uint32_t m = 17u; m < 64u; ++m)
            for (uint32_t n = 0u; n < 64u; ++n)
                if (h_pad[size_t(m) * 64u + n] != 0xDEADu) ++exact_y_ab;
        check(exact_y_ab == 0u, "partial M tail poison guard");
    }

    // SPECIAL-H simulation: W1 sc=255 NaN + isolated sc=0/1 nib 0x11
    // subnormal rows, nib 0x77 normal rows, and sc=0 nib 0x99 neg->+0 row.
    uint32_t sp_h_mismatch = 0u;
    uint32_t sp_mask_mismatch = 0u;
    uint32_t sp_sub_bad = 0u;
    uint32_t sp_norm_bad = 0u;
    uint32_t sp_nan_bad = 0u;
    uint32_t sp_neg_sc0_bad = 0u;
    uint32_t sp_neg_fast_bad = 0u;
    uint32_t sp_neg_total = 0u;
    uint32_t sp_neg_slow99 = 0u;
    uint32_t sp_neg_fast99 = 0u;
    uint32_t sp_neg_slow_h0 = 0u;
    uint32_t sp_neg_fast_h0 = 0u;
    {
        const uint32_t M = 64u, Kin = 128u, Nmid = 128u;
        const uint32_t mask_bytes = tile_nz_required_bytes(M, Nmid);
        std::vector<uint16_t> x(size_t(M) * Kin);
        std::vector<uint8_t> w1n(size_t(Nmid) * (Kin / 2u));
        std::vector<uint8_t> w1s(size_t(Nmid) * (Kin / 32u));
        fill_special_x(x.data(), M, Kin, 0x7777ull);
        fill_special_w1_h(w1n.data(), w1s.data(), Nmid, Kin, 0x8888ull);
        std::vector<uint16_t> w1b(size_t(Nmid) * Kin);
        ref_dequant_bf16(w1n.data(), w1s.data(), Nmid, Kin, w1b.data());
        std::vector<float> hpre(size_t(M) * Nmid, 0.0f);
        check(simulate_gemm_fp32_cpu<false>(x.data(), nullptr, nullptr, w1b.data(),
                                            M, Nmid, Kin, hpre.data()),
              "special-H Arm A sim");
        std::vector<uint16_t> h_a(size_t(M) * Nmid);
        for (size_t i = 0u; i < h_a.size(); ++i)
            h_a[i] = static_cast<uint16_t>(relu2_to_bf16_bits(hpre[i]));
        std::vector<uint16_t> h_b(size_t(M) * Nmid, 0xAAAAu);
        std::vector<uint32_t> mask_b(kTileNzAllocBytes / 4u, 0xFFFFFFFFu);
        std::memset(mask_b.data(), 0, mask_bytes);
        check(simulate_w1_fused_cpu(x.data(), w1n.data(), w1s.data(), M, Nmid,
                                    Kin, h_b.data(), mask_b.data(), mask_bytes),
              "special-H Arm B sim");
        sp_h_mismatch = diff_bits_u16(h_a.data(), h_b.data(), h_a.size());
        uint32_t mask_a[kTileNzAllocBytes / 4u];
        ref_mask_from_h(h_a.data(), M, Nmid, mask_a, mask_bytes);
        sp_mask_mismatch =
            diff_bytes(reinterpret_cast<const uint8_t*>(mask_a),
                       reinterpret_cast<const uint8_t*>(mask_b.data()),
                       mask_bytes);
        for (uint32_t m = 0u; m < M; ++m) {
            const uint16_t* hp = h_a.data() + size_t(m) * Nmid;
            if (hp[0] == 0u || hp[1] == 0u || hp[0] == hp[1]) ++sp_sub_bad;
            const uint16_t hn0 = hp[5];
            const uint16_t hn1 = hp[6];
            if (hn0 == 0u || hn1 == 0u || hn0 == hn1 ||
                !is_normal_bf16_bits(hn0) || !is_normal_bf16_bits(hn1))
                ++sp_norm_bad;
            if (hp[4] != 0x7FC0u) ++sp_nan_bad;
            if (hp[7] != 0x0000u) ++sp_neg_sc0_bad;
            if (h_b[size_t(m) * Nmid + 7u] != 0x0000u) ++sp_neg_sc0_bad;
            if (m == 0u) sp_neg_slow_h0 = hp[7];
        }
        // Negative control: buggy fast-only decode of col 7 (sc=0 nib 0x99)
        // wraps to +Inf (0x7F80) -> relu^2 0x4380, failing 100% of rows.
        sp_neg_slow99 = dequant_weight_bf16_slow(9u, 0u);
        sp_neg_fast99 = scale_pair_fast(e2m1_pair_bf16_bits(0x99u), 0u);
        std::vector<uint16_t> x32(size_t(M) * 32u);
        for (uint32_t m = 0u; m < M; ++m)
            std::memcpy(&x32[size_t(m) * 32u], &x[size_t(m) * Kin],
                        32u * sizeof(uint16_t));
        std::vector<uint16_t> wf(size_t(Nmid) * 32u, 0u);
        for (uint32_t k = 0u; k < 32u; ++k)
            wf[size_t(7u) * 32u + k] = static_cast<uint16_t>(
                (k & 1u) ? (sp_neg_fast99 >> 16u)
                         : (sp_neg_fast99 & 0xFFFFu));
        std::vector<float> yf(size_t(M) * Nmid, 0.0f);
        check(simulate_gemm_fp32_cpu<false>(x32.data(), nullptr, nullptr,
                                            wf.data(), M, Nmid, 32u,
                                            yf.data()),
              "special-H fast-only col7 sim");
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t fh =
                relu2_to_bf16_bits(yf[size_t(m) * Nmid + 7u]);
            if (m == 0u) sp_neg_fast_h0 = fh;
            if (fh != 0x0000u) ++sp_neg_fast_bad;
            ++sp_neg_total;
        }
    }
    check(sp_h_mismatch == 0u, "special-H Arm A vs B H bits");
    check(sp_mask_mismatch == 0u, "special-H mask parity");
    check(sp_sub_bad == 0u, "special-H sc=0/1 0x11 H nonzero distinct (CPU)");
    check(sp_norm_bad == 0u, "special-H sc=0/1 0x77 H nonzero normal");
    check(sp_nan_bad == 0u, "special-H sc=255 NaN H column");
    check(sp_neg_sc0_bad == 0u, "special-H sc=0 0x99 H == 0x0000 all rows");
    check(sp_neg_slow99 == 0x8020u && sp_neg_fast99 == 0x7F807F80u,
          "special-H sc=0 0x99 slow/fast weight bits");
    check(sp_neg_fast_bad == sp_neg_total && sp_neg_total > 0u,
          "negative control: fast decode fails 100% rows on col 7");
    std::printf(
        "CAL_SPECIAL_NEG sc99_slow_w=0x%04x fast_w=0x%08x slow_h=0x%04x "
        "fast_h=0x%04x fast_bad_rows=%u/%u neg_sc0_bad=%u\n",
        sp_neg_slow99, sp_neg_fast99, sp_neg_slow_h0, sp_neg_fast_h0,
        sp_neg_fast_bad, sp_neg_total, sp_neg_sc0_bad);

    // SPECIAL-Y simulation: finite H + W2 guard (w2_finite=0 forces the
    // zero-mask block to execute, preserving NaN/Inf).
    uint32_t sp_y_ab = 0u;
    uint32_t sp_y_guard_bad = 0u;
    uint32_t sp_y_finite_bad = 0u;
    uint32_t sp_y_ratio_bad = 0u;
    uint32_t sp_y_sub_bad = 0u;
    uint32_t sp_y_mask_bad = 0u;
    uint32_t sp_y_fallback = 0u;
    uint32_t sp_y_guard_bug_diffs = 0u;
    uint32_t sp_y_bug_nonnan = 0u;
    {
        const uint32_t M = 64u, Kin = 128u, Nmid = 128u, Nout = 64u;
        const uint32_t mask_bytes = tile_nz_required_bytes(M, Nmid);
        std::vector<uint16_t> x(size_t(M) * Kin);
        std::vector<uint8_t> w1n(size_t(Nmid) * (Kin / 2u));
        std::vector<uint8_t> w1s(size_t(Nmid) * (Kin / 32u));
        std::vector<uint8_t> w2n(size_t(Nout) * (Nmid / 2u));
        std::vector<uint8_t> w2s(size_t(Nout) * (Nmid / 32u));
        fill_special_x(x.data(), M, Kin, 0x9999ull);
        fill_special_w1_clean(w1n.data(), w1s.data(), Nmid, Kin, 0xAAAAull);
        fill_special_w2_guard(w2n.data(), w2s.data(), Nout, Nmid, 0xBBBBull);
        std::vector<uint16_t> w1b(size_t(Nmid) * Kin);
        std::vector<uint16_t> w2b(size_t(Nout) * Nmid);
        ref_dequant_bf16(w1n.data(), w1s.data(), Nmid, Kin, w1b.data());
        ref_dequant_bf16(w2n.data(), w2s.data(), Nout, Nmid, w2b.data());
        std::vector<float> hpre(size_t(M) * Nmid, 0.0f);
        check(simulate_gemm_fp32_cpu<false>(x.data(), nullptr, nullptr, w1b.data(),
                                            M, Nmid, Kin, hpre.data()),
              "special-Y Arm A W1 sim");
        std::vector<uint16_t> h_a(size_t(M) * Nmid);
        for (size_t i = 0u; i < h_a.size(); ++i)
            h_a[i] = static_cast<uint16_t>(relu2_to_bf16_bits(hpre[i]));
        std::vector<float> y_a(size_t(M) * Nout, 0.0f);
        check(simulate_gemm_fp32_cpu<false>(h_a.data(), nullptr, nullptr,
                                            w2b.data(), M, Nout, Nmid,
                                            y_a.data()),
              "special-Y Arm A W2 sim");
        std::vector<uint16_t> h_b(size_t(M) * Nmid, 0xAAAAu);
        std::vector<uint32_t> mask_b(kTileNzAllocBytes / 4u, 0xFFFFFFFFu);
        std::memset(mask_b.data(), 0, mask_bytes);
        check(simulate_w1_fused_cpu(x.data(), w1n.data(), w1s.data(), M, Nmid,
                                    Kin, h_b.data(), mask_b.data(), mask_bytes),
              "special-Y Arm B W1 sim");
        std::vector<uint32_t> mask_a(kTileNzAllocBytes / 4u, 0u);
        ref_mask_from_h(h_a.data(), M, Nmid, mask_a.data(), mask_bytes);
        sp_y_mask_bad =
            diff_bytes(reinterpret_cast<const uint8_t*>(mask_a.data()),
                       reinterpret_cast<const uint8_t*>(mask_b.data()),
                       mask_bytes);
        std::vector<float> y_b(size_t(M) * Nout, 0x7FC00000u);
        SimW2Stats st{};
        check(simulate_w2_skip_cpu(h_b.data(), w2n.data(), w2s.data(), M, Nout,
                                   Nmid, mask_b.data(), mask_bytes, y_b.data(),
                                   false, &st),
              "special-Y Arm B W2 sim");
        sp_y_fallback = st.forced_zero_blocks;
        sp_y_ab = diff_bits_u32(y_a.data(), y_b.data(), y_a.size());
        for (uint32_t m = 0u; m < M; ++m) {
            const float* rp = y_b.data() + size_t(m) * Nout;
            for (uint32_t n = 16u; n < 64u; ++n)
                if (!is_nan_f32(rp[n])) ++sp_y_guard_bad;
            if (!is_finite_f32(rp[0])) ++sp_y_finite_bad;
            if (!is_finite_f32(rp[1])) ++sp_y_finite_bad;
            for (uint32_t n = 5u; n < 16u; ++n)
                if (!is_finite_f32(rp[n])) ++sp_y_finite_bad;
            bool zero_pair = false;
            if (!sc01_y_pair_ok(f32_to_bits(rp[0]), f32_to_bits(rp[1]),
                                zero_pair) ||
                zero_pair)
                ++sp_y_ratio_bad;
            if (!sc01_y_pair_ok(f32_to_bits(rp[7]), f32_to_bits(rp[8]),
                                zero_pair) ||
                zero_pair)
                ++sp_y_sub_bad;  // CPU sim preserves subnormals (no FTZ)
        }
        // Negative control: buggy kernel skips zero-mask block ignoring sc>=253.
        std::vector<float> y_bug(size_t(M) * Nout, 0.0f);
        SimW2Stats st_bug{};
        check(simulate_w2_skip_cpu(h_b.data(), w2n.data(), w2s.data(), M, Nout,
                                   Nmid, mask_b.data(), mask_bytes,
                                   y_bug.data(), true, &st_bug),
              "special-Y buggy skip sim");
        sp_y_guard_bug_diffs =
            diff_bits_u32(y_a.data(), y_bug.data(), y_a.size());
        for (uint32_t m = 0u; m < M; ++m) {
            const float* rp = y_bug.data() + size_t(m) * Nout;
            for (uint32_t n = 16u; n < 64u; ++n)
                if (is_nan_f32(rp[n])) ++sp_y_bug_nonnan;
        }
        (void)st_bug;
    }
    check(sp_y_ab == 0u, "special-Y Arm A vs B Y parity");
    check(sp_y_mask_bad == 0u, "special-Y mask parity");
    check(sp_y_fallback > 0u, "special-Y w2_finite=0 forced zero block");
    check(sp_y_guard_bad == 0u, "special-Y guard columns NaN");
    check(sp_y_finite_bad == 0u, "special-Y finite columns finite");
    check(sp_y_ratio_bad == 0u, "special-Y sc=0/1 0x77 normal ratio 2x");
    check(sp_y_sub_bad == 0u, "special-Y sc=0/1 0x11 subnormal ratio 2x (CPU)");
    check(sp_y_guard_bug_diffs > 0u,
          "negative control: ignoring NaN/Inf guard differs");
    check(sp_y_bug_nonnan == 0u,
          "negative control: buggy guard leaves guard columns computed");

    // Structured K32 skip fixture: exact parity and real block skipping.
    uint32_t skip_parity_bad = 0u;
    uint32_t skip_zero_blocks = 0u;
    {
        const uint32_t M = 64u, Kin = 64u, Nmid = 128u, Nout = 64u;
        const uint32_t mask_bytes = tile_nz_required_bytes(M, Nmid);
        std::vector<uint16_t> x(size_t(M) * Kin);
        std::vector<uint8_t> w1n(size_t(Nmid) * (Kin / 2u));
        std::vector<uint8_t> w1s(size_t(Nmid) * (Kin / 32u));
        std::vector<uint8_t> w2n(size_t(Nout) * (Nmid / 2u));
        std::vector<uint8_t> w2s(size_t(Nout) * (Nmid / 32u));
        fill_timing_x(x.data(), M, Kin, 0xCCCCull);
        fill_timing_w1(w1n.data(), w1s.data(), Nmid, Kin,
                       SparsityMode::Struct50, 0xDDDDull);
        fill_timing_w2(w2n.data(), w2s.data(), Nout, Nmid, 0xEEEEull);
        std::vector<uint16_t> w1b(size_t(Nmid) * Kin);
        std::vector<uint16_t> w2b(size_t(Nout) * Nmid);
        ref_dequant_bf16(w1n.data(), w1s.data(), Nmid, Kin, w1b.data());
        ref_dequant_bf16(w2n.data(), w2s.data(), Nout, Nmid, w2b.data());
        std::vector<float> hpre(size_t(M) * Nmid, 0.0f);
        simulate_gemm_fp32_cpu<false>(x.data(), nullptr, nullptr, w1b.data(), M,
                                      Nmid, Kin, hpre.data());
        std::vector<uint16_t> h_a(size_t(M) * Nmid);
        for (size_t i = 0u; i < h_a.size(); ++i)
            h_a[i] = static_cast<uint16_t>(relu2_to_bf16_bits(hpre[i]));
        std::vector<float> y_a(size_t(M) * Nout, 0.0f);
        simulate_gemm_fp32_cpu<false>(h_a.data(), nullptr, nullptr, w2b.data(),
                                      M, Nout, Nmid, y_a.data());
        std::vector<uint16_t> h_b(size_t(M) * Nmid, 0xAAAAu);
        std::vector<uint32_t> mask_b(kTileNzAllocBytes / 4u, 0xFFFFFFFFu);
        std::memset(mask_b.data(), 0, mask_bytes);
        simulate_w1_fused_cpu(x.data(), w1n.data(), w1s.data(), M, Nmid, Kin,
                              h_b.data(), mask_b.data(), mask_bytes);
        std::vector<float> y_b(size_t(M) * Nout, 0.0f);
        SimW2Stats st{};
        simulate_w2_skip_cpu(h_b.data(), w2n.data(), w2s.data(), M, Nout, Nmid,
                             mask_b.data(), mask_bytes, y_b.data(), false, &st);
        skip_parity_bad =
            diff_bits_u32(y_a.data(), y_b.data(), y_a.size()) +
            diff_bits_u16(h_a.data(), h_b.data(), h_a.size());
        skip_zero_blocks = st.skipped_zero_blocks;
        check(st.forced_zero_blocks == 0u,
              "struct fixture finite scales no forced blocks");
    }
    check(skip_parity_bad == 0u, "structured skip fixture parity");
    check(skip_zero_blocks > 0u, "structured skip fixture skips blocks");

    // Partial-mblk checkerboard mask: zero tiles inside non-zero mask bytes
    // execute with +0.0 A and must match Arm A bit for bit.
    uint32_t checker_bad = 0u;
    uint32_t checker_exec = 0u;
    {
        const uint32_t M = 64u, Nmid = 64u, Nout = 64u;
        const uint32_t mask_bytes = tile_nz_required_bytes(M, Nmid);
        std::vector<uint16_t> h(size_t(M) * Nmid, 0u);
        for (uint32_t m16 = 0u; m16 < 4u; ++m16)
            for (uint32_t k16 = 0u; k16 < 4u; ++k16) {
                if (((m16 + k16) & 1u) == 0u) continue;
                for (uint32_t r = 0u; r < 16u; ++r)
                    for (uint32_t c = 0u; c < 16u; ++c)
                        h[size_t(m16 * 16u + r) * Nmid + k16 * 16u + c] =
                            static_cast<uint16_t>(
                                ((r + c) & 1u) ? 0x3F80u : 0x4000u);
            }
        std::vector<uint8_t> w2n(size_t(Nout) * (Nmid / 2u));
        std::vector<uint8_t> w2s(size_t(Nout) * (Nmid / 32u));
        fill_timing_w2(w2n.data(), w2s.data(), Nout, Nmid, 0x1234ull);
        std::vector<uint16_t> w2b(size_t(Nout) * Nmid);
        ref_dequant_bf16(w2n.data(), w2s.data(), Nout, Nmid, w2b.data());
        std::vector<uint32_t> mask(kTileNzAllocBytes / 4u, 0xFFFFFFFFu);
        std::memset(mask.data(), 0, mask_bytes);
        ref_mask_from_h(h.data(), M, Nmid, mask.data(), mask_bytes);
        std::vector<float> y_ref(size_t(M) * Nout, 0.0f);
        simulate_gemm_fp32_cpu<false>(h.data(), nullptr, nullptr, w2b.data(), M,
                                      Nout, Nmid, y_ref.data());
        std::vector<float> y_skip(size_t(M) * Nout, 0.0f);
        SimW2Stats st{};
        simulate_w2_skip_cpu(h.data(), w2n.data(), w2s.data(), M, Nout, Nmid,
                             mask.data(), mask_bytes, y_skip.data(), false, &st);
        checker_bad = diff_bits_u32(y_ref.data(), y_skip.data(), y_ref.size());
        checker_exec = st.executed_blocks;
        // Negative control: zeroing the mask byte of a single-tile nonzero
        // block makes the kernel skip it and changes Y.
        std::vector<uint16_t> h2(size_t(M) * Nmid, 0u);
        h2[0u] = 0x3F80u;  // tile (m16=0, k16=0) nonzero -> byte0 = 0x01
        uint32_t mask2[kTileNzAllocBytes / 4u];
        std::memset(mask2, 0, sizeof(mask2));
        ref_mask_from_h(h2.data(), M, Nmid, mask2, mask_bytes);
        check((reinterpret_cast<const uint8_t*>(mask2))[0] == 0x01u,
              "single-tile mask byte");
        std::vector<float> y_ref2(size_t(M) * Nout, 0.0f);
        simulate_gemm_fp32_cpu<false>(h2.data(), nullptr, nullptr, w2b.data(),
                                      M, Nout, Nmid, y_ref2.data());
        std::vector<float> y_ok2(size_t(M) * Nout, 0.0f);
        simulate_w2_skip_cpu(h2.data(), w2n.data(), w2s.data(), M, Nout, Nmid,
                             mask2, mask_bytes, y_ok2.data(), false, nullptr);
        const uint32_t ok2_diffs =
            diff_bits_u32(y_ref2.data(), y_ok2.data(), y_ref2.size());
        mask2[0] = 0u;  // corrupt mask byte0 -> skip block0
        std::vector<float> y_bad2(size_t(M) * Nout, 0.0f);
        simulate_w2_skip_cpu(h2.data(), w2n.data(), w2s.data(), M, Nout, Nmid,
                             mask2, mask_bytes, y_bad2.data(), false, nullptr);
        const uint32_t bad2_diffs =
            diff_bits_u32(y_ref2.data(), y_bad2.data(), y_ref2.size());
        check(ok2_diffs == 0u, "single-tile mask block parity");
        check(bad2_diffs > 0u,
              "negative control: zeroed mask byte skips nonzero block");
    }
    check(checker_bad == 0u, "checkerboard zero tiles inside block parity");
    check(checker_exec == 2u, "checkerboard executes both CTA blocks");

    // K-order and fragment replication negative controls (LD-DEC20).
    bool has_order_difference = false;
    uint64_t os = 0xA5A5F00DCAFEBABEull;
    for (uint32_t trial = 0u; trial < 64u && !has_order_difference; ++trial) {
        float xv[128];
        float wv[128];
        for (uint32_t k = 0u; k < 128u; ++k) {
            const uint64_t hx = splitmix64(os);
            const uint64_t hw = splitmix64(os);
            const uint32_t xb =
                static_cast<uint32_t>(((hx >> 4u) & 1u) << 15u) |
                ((126u + static_cast<uint32_t>(hx % 4u)) << 7u) |
                static_cast<uint32_t>((hx >> 16u) & 0x7Fu);
            const uint32_t wb =
                static_cast<uint32_t>(((hw >> 4u) & 1u) << 15u) |
                ((124u + static_cast<uint32_t>(hw % 5u)) << 7u) |
                static_cast<uint32_t>((hw >> 16u) & 0x7Fu);
            xv[k] = bf16_bits_to_f32(xb);
            wv[k] = bf16_bits_to_f32(wb);
        }
        float acc_fwd = 0.0f;
        for (uint32_t k = 0u; k < 128u; ++k)
            acc_fwd = fp_fma(xv[k], wv[k], acc_fwd);
        float acc_rev = 0.0f;
        for (uint32_t k = 128u; k > 0u; --k)
            acc_rev = fp_fma(xv[k - 1u], wv[k - 1u], acc_rev);
        if (f32_to_bits(acc_fwd) != f32_to_bits(acc_rev))
            has_order_difference = true;
    }
    check(has_order_difference, "negative control: K order matters");

    uint16_t afrag[32][16];
    uint16_t bfrag[32][16];
    for (int l = 0; l < 32; ++l)
        for (int k = 0; k < 16; ++k) {
            afrag[l][k] = static_cast<uint16_t>(l & 15);
            bfrag[l][k] = static_cast<uint16_t>(k);
        }
    float acc[32][8];
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 8; ++j) acc[l][j] = 0.0f;
    const bool replicated_ok = wmma_wave_step_ref(acc, afrag, bfrag);
    check(replicated_ok, "wmma_wave_step_ref accepts replicated fragments");
    bfrag[16][3] ^= 1u;
    float acc2[32][8];
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 8; ++j) acc2[l][j] = 0.0f;
    const bool non_replicated_ok = wmma_wave_step_ref(acc2, afrag, bfrag);
    check(!non_replicated_ok,
          "negative control: non-replicated B fragment rejected");

    std::printf(
        "WMMA_SIM exact_shapes=%zu exact_h_mismatch=%u exact_mask_mismatch=%u "
        "exact_y_mismatch=%u exact_y_ab=%u sp_h_mismatch=%u "
        "sp_mask_mismatch=%u sp_sub_bad=%u sp_norm_bad=%u sp_nan_bad=%u "
        "sp_y_ab=%u sp_y_mask_bad=%u sp_y_fallback=%u sp_y_guard_bad=%u "
        "sp_y_finite_bad=%u sp_y_ratio_bad=%u sp_y_sub_bad=%u "
        "sp_y_guard_bug_diffs=%u "
        "skip_parity_bad=%u skip_zero_blocks=%u checker_bad=%u "
        "checker_exec=%u order_difference=%d\n",
        sizeof(shapes) / sizeof(shapes[0]), exact_h_mismatch,
        exact_mask_mismatch, exact_y_mismatch, exact_y_ab, sp_h_mismatch,
        sp_mask_mismatch, sp_sub_bad, sp_norm_bad, sp_nan_bad, sp_y_ab,
        sp_y_mask_bad, sp_y_fallback, sp_y_guard_bad, sp_y_finite_bad,
        sp_y_ratio_bad, sp_y_sub_bad, sp_y_guard_bug_diffs, skip_parity_bad,
        skip_zero_blocks, checker_bad, checker_exec,
        has_order_difference ? 1 : 0);
}

double dot_product_host(const uint16_t* xrow, const uint8_t* nibrow,
                        const uint8_t* scrow, uint32_t K) {
    const uint32_t G = K / 32u;
    double acc = 0.0;
    for (uint32_t b = 0u; b < G; ++b) {
        const uint32_t sc = scrow[b];
        const uint8_t* src = nibrow + size_t(b) * 16u;
        for (uint32_t q = 0u; q < 16u; ++q) {
            const uint8_t byte = src[q];
            const uint32_t nib0 = byte & 0xFu;
            const uint32_t nib1 = byte >> 4u;
            const float w0 = bf16_bits_to_f32(
                decode_byte_pair_bf16(byte, sc) & 0xFFFFu);
            const float w1 = bf16_bits_to_f32(
                decode_byte_pair_bf16(byte, sc) >> 16u);
            (void)nib0;
            (void)nib1;
            acc += double(bf16_bits_to_f32(xrow[b * 32u + 2u * q])) * double(w0);
            acc += double(bf16_bits_to_f32(xrow[b * 32u + 2u * q + 1u])) *
                   double(w1);
        }
    }
    return acc;
}

void test_fixture_calibration() {
    // 1. EXACT W1 dense K=1536 / K=5632: 100% active, 0 zero, 0 saturated.
    uint32_t exact_bad = 0u;
    float exact_min = 1e30f;
    float exact_max = -1e30f;
    for (uint32_t K : {1536u, 5632u}) {
        const uint32_t M = 8u;
        const uint32_t N = 16u;
        std::vector<uint16_t> x(size_t(M) * K);
        std::vector<uint8_t> nib(size_t(N) * (K / 2u));
        std::vector<uint8_t> sc(size_t(N) * (K / 32u));
        fill_exact_x(x.data(), M, K, 0x1010ull + K);
        fill_exact_w1(nib.data(), sc.data(), N, K, 0x2020ull + K);
        const uint32_t G = K / 32u;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                const uint8_t* rn = nib.data() + size_t(n) * (K / 2u);
                const uint8_t* rs = sc.data() + size_t(n) * G;
                const uint16_t* xr = x.data() + size_t(m) * K;
                const uint32_t sv = (K > kExactSmallKThreshold) ? 0u : 1u;
                (void)sv;
                // Direct FP32 exact-arithmetic dot.
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t b = 0u; b < G; ++b) {
                    const uint32_t code = rs[b];
                    const uint8_t* src = rn + size_t(b) * 16u;
                    for (uint32_t q = 0u; q < 16u; ++q) {
                        const uint8_t byte = src[q];
                        const uint32_t pair = decode_byte_pair_bf16(byte, code);
                        const float w0 = bf16_bits_to_f32(pair & 0xFFFFu);
                        const float w1 = bf16_bits_to_f32(pair >> 16u);
                        const uint32_t k0 = b * 32u + 2u * q;
                        a0 += bf16_bits_to_f32(xr[k0]) * w0;
                        a1 += bf16_bits_to_f32(xr[k0 + 1u]) * w1;
                        a2 += w0;
                        a3 += w1;
                    }
                }
                (void)a2;
                (void)a3;
                const float acc = a0 + a1;
                if (!(acc > 0.0f) || !(acc < 144.32f)) ++exact_bad;
                if (acc < exact_min) exact_min = acc;
                if (acc > exact_max) exact_max = acc;
            }
        }
    }
    check(exact_bad == 0u, "EXACT dense W1 100% active non-saturated");
    std::printf("CAL_EXACT dense_bad=%u dense_min=%.2f dense_max=%.2f\n",
                exact_bad, double(exact_min), double(exact_max));

    // 2. Timing dense/struct active range and dead fractions.
    uint32_t timing_bad = 0u;
    float dense_min = 1e30f, dense_max = -1e30f;
    for (uint32_t K : {1536u, 5632u}) {
        const uint32_t M = 4u;
        const uint32_t Nmid = 256u;
        std::vector<uint16_t> x(size_t(M) * K);
        std::vector<uint8_t> nib(size_t(Nmid) * (K / 2u));
        std::vector<uint8_t> sc(size_t(Nmid) * (K / 32u));
        fill_timing_x(x.data(), M, K, 0x3030ull + K);
        fill_timing_w1(nib.data(), sc.data(), Nmid, K, SparsityMode::Dense,
                       0x4040ull + K);
        const uint32_t G = K / 32u;
        for (uint32_t m = 0u; m < M; ++m)
            for (uint32_t n = 0u; n < Nmid; ++n) {
                const double d = dot_product_host(
                    x.data() + size_t(m) * K,
                    nib.data() + size_t(n) * (K / 2u),
                    sc.data() + size_t(n) * G, K);
                const float f = static_cast<float>(d);
                if (!(f > 0.0f) || !(f < 144.32f)) ++timing_bad;
                if (f < dense_min) dense_min = f;
                if (f > dense_max) dense_max = f;
            }
        // Struct50 / Struct75: dead block rows negative, active in range.
        for (SparsityMode mode :
             {SparsityMode::Struct50, SparsityMode::Struct75}) {
            fill_timing_w1(nib.data(), sc.data(), Nmid, K, mode, 0x5050ull + K);
            uint32_t dead_blocks = 0u;
            for (uint32_t b = 0u; b < Nmid / 32u; ++b)
                if (timing_k32_dead(mode, b)) ++dead_blocks;
            const uint32_t want_dead =
                (mode == SparsityMode::Struct50) ? 4u : 6u;
            if (dead_blocks != want_dead) ++timing_bad;
            for (uint32_t n = 0u; n < Nmid; n += 32u) {
                const bool dead = timing_k32_dead(mode, n / 32u);
                for (uint32_t nr = n; nr < n + 32u; nr += 8u) {
                    const double d = dot_product_host(
                        x.data(),
                        nib.data() + size_t(nr) * (K / 2u),
                        sc.data() + size_t(nr) * G, K);
                    if (dead && !(d <= 0.0)) ++timing_bad;
                    if (!dead && (!(d > 0.0) || !(d < 144.32))) ++timing_bad;
                }
            }
        }
    }
    check(timing_bad == 0u, "timing dense/struct active range & dead frac");
    std::printf("CAL_TIMING timing_bad=%u dense_min=%.2f dense_max=%.2f\n",
                timing_bad, double(dense_min), double(dense_max));

    // 3. Uniform random sparsity realized near {0.85, 0.90, 0.95}.
    uint32_t unif_bad = 0u;
    double unif_pct[6] = {0.0};
    size_t up = 0u;
    for (uint32_t K : {1536u, 5632u}) {
        const uint32_t M = 8u;
        const uint32_t Nmid = 512u;
        std::vector<uint16_t> x(size_t(M) * K);
        std::vector<uint8_t> nib(size_t(Nmid) * (K / 2u));
        std::vector<uint8_t> sc(size_t(Nmid) * (K / 32u));
        fill_timing_x(x.data(), M, K, 0x6060ull + K);
        const uint32_t G = K / 32u;
        for (SparsityMode mode :
             {SparsityMode::Unif85, SparsityMode::Unif90, SparsityMode::Unif95}) {
            fill_timing_w1(nib.data(), sc.data(), Nmid, K, mode, 0x7070ull + K);
            uint32_t zero_dots = 0u;
            uint32_t total = 0u;
            for (uint32_t m = 0u; m < M; ++m)
                for (uint32_t n = 0u; n < Nmid; ++n) {
                    const double d = dot_product_host(
                        x.data() + size_t(m) * K,
                        nib.data() + size_t(n) * (K / 2u),
                        sc.data() + size_t(n) * G, K);
                    if (!(d > 0.0)) ++zero_dots;
                    ++total;
                }
            const double pct = 100.0 * double(zero_dots) / double(total);
            const double target = mode == SparsityMode::Unif85
                                      ? 85.0
                                      : (mode == SparsityMode::Unif90 ? 90.0
                                                                      : 95.0);
            if (std::fabs(pct - target) > 3.5) ++unif_bad;
            unif_pct[up++] = pct;
        }
    }
    check(unif_bad == 0u, "uniform sparsity targets within 3.5 pct points");
    std::printf("CAL_UNIF K1536={%.1f,%.1f,%.1f} K5632={%.1f,%.1f,%.1f} "
                "unif_bad=%u\n",
                unif_pct[0], unif_pct[1], unif_pct[2], unif_pct[3],
                unif_pct[4], unif_pct[5], unif_bad);

    // 4. Dead fractions for real dense/routed Nmid under timing patterns.
    uint32_t struct_bad = 0u;
    uint32_t s50_7552 = 0u, s75_7552 = 0u, s75k16_7552 = 0u;
    for (uint32_t Nmid : {7168u, 7552u}) {
        const uint32_t G = Nmid / 32u;
        uint32_t c50 = 0u, c75 = 0u, c75k = 0u;
        for (uint32_t b = 0u; b < G; ++b) {
            if (timing_k32_dead(SparsityMode::Struct50, b)) ++c50;
            if (timing_k32_dead(SparsityMode::Struct75, b)) ++c75;
        }
        for (uint32_t t = 0u; t < Nmid / 16u; ++t)
            if (timing_k16_dead(SparsityMode::Struct75K16, t)) ++c75k;
        const double p50 = double(c50) / double(G);
        const double p75 = double(c75) / double(G);
        const double p75k = double(c75k) / double(Nmid / 16u);
        if (std::fabs(p50 - 0.5) > 0.03 || std::fabs(p75 - 0.75) > 0.03 ||
            std::fabs(p75k - 0.75) > 0.03)
            ++struct_bad;
        if (Nmid == 7552u) {
            s50_7552 = c50;
            s75_7552 = c75;
            s75k16_7552 = c75k;
        }
    }
    check(struct_bad == 0u, "structured dead fractions ~50/75%");
    std::printf("CAL_STRUCT dense_N7552 dead50=%u/236 dead75=%u/236 "
                "dead75_k16=%u/472 struct_bad=%u\n",
                s50_7552, s75_7552, s75k16_7552, struct_bad);

    // 5. Special sc=0/1 decode separation:
    //    (a) 0x11 subnormal weights (slow 0x0020/0x0040 vs fast 0xFF80/0x0000)
    //        with huge special X survive relu2 to nonzero distinct BF16 on
    //        CPU; fast differs (negative control).
    //    (b) 0x77 normal weights (slow == fast 0x0140/0x01C0) and 0x11 slow
    //        subnormals with BF16-normal X=16.0, K=32: slow dots are normal
    //        nonzero FP32 0x05c00000/0x06400000 (0x77) and 0x04000000/
    //        0x04800000 (0x11), exact 2x; buggy fast 0x11 gives -Inf/+0.
    uint32_t sub_bad = 0u;
    uint32_t fast_sub_bad = 0u;
    uint32_t norm_bad = 0u;
    uint32_t wmma_norm_bad = 0u;
    {
        const uint32_t K = 32u;
        std::vector<uint16_t> x(16u * K);
        fill_special_x(x.data(), 16u, K, 0x8080ull);
        // Forced row nibble 0x11 bytes (0.5), scale 0 / 1.
        float dots[2] = {0.0f, 0.0f};
        float dots_fast[2] = {0.0f, 0.0f};
        for (uint32_t si = 0u; si < 2u; ++si) {
            const uint32_t sc = si;  // 0 or 1
            float d0 = 0.0f, d1 = 0.0f;
            for (uint32_t q = 0u; q < 16u; ++q) {
                const float w_lo = bf16_bits_to_f32(
                    dequant_weight_bf16_slow(1u, sc));
                const float w_hi = bf16_bits_to_f32(
                    dequant_weight_bf16_slow(1u, sc));
                d0 += bf16_bits_to_f32(x[2u * q]) * w_lo;
                d1 += bf16_bits_to_f32(x[2u * q + 1u]) * w_hi;
            }
            dots[si] = d0 + d1;
            float f0 = 0.0f, f1 = 0.0f;
            for (uint32_t q = 0u; q < 16u; ++q) {
                const uint32_t pair =
                    scale_pair_fast(e2m1_pair_bf16_bits(0x11u), sc);
                const float w_lo = bf16_bits_to_f32(pair & 0xFFFFu);
                const float w_hi = bf16_bits_to_f32(pair >> 16u);
                f0 += bf16_bits_to_f32(x[2u * q]) * w_lo;
                f1 += bf16_bits_to_f32(x[2u * q + 1u]) * w_hi;
            }
            dots_fast[si] = f0 + f1;
        }
        const uint32_t h0 = relu2_to_bf16_bits(dots[0]);
        const uint32_t h1 = relu2_to_bf16_bits(dots[1]);
        if (h0 == 0u || h1 == 0u || h0 == h1) ++sub_bad;
        const uint32_t hf0 = relu2_to_bf16_bits(dots_fast[0]);
        const uint32_t hf1 = relu2_to_bf16_bits(dots_fast[1]);
        if (hf0 == h0 && hf1 == h1) ++fast_sub_bad;  // must differ
        std::printf("CAL_SPECIAL sc0_h=0x%04x sc1_h=0x%04x "
                    "fast_sc0_h=0x%04x fast_sc1_h=0x%04x sub_bad=%u "
                    "fast_sub_bad=%u\n",
                    h0, h1, hf0, hf1, sub_bad, fast_sub_bad);

        // Exact sc=0/1 BF16 weights and X=16.0 / K=32 slow-vs-fast dots.
        if (dequant_weight_bf16_slow(7u, 0u) != 0x0140u ||
            dequant_weight_bf16_slow(7u, 1u) != 0x01C0u ||
            dequant_weight_bf16_slow(1u, 0u) != 0x0020u ||
            dequant_weight_bf16_slow(1u, 1u) != 0x0040u)
            ++norm_bad;
        if (scale_pair_fast(e2m1_pair_bf16_bits(0x77u), 0u) != 0x01400140u ||
            scale_pair_fast(e2m1_pair_bf16_bits(0x77u), 1u) != 0x01C001C0u)
            ++norm_bad;
        if (scale_pair_fast(e2m1_pair_bf16_bits(0x11u), 0u) != 0xFF80FF80u ||
            scale_pair_fast(e2m1_pair_bf16_bits(0x11u), 1u) != 0x00000000u)
            ++norm_bad;
        auto dot_x16 = [](uint32_t pair) {
            float acc = 0.0f;
            for (uint32_t q = 0u; q < 16u; ++q) {
                acc = fp_fma(16.0f, bf16_bits_to_f32(pair & 0xFFFFu), acc);
                acc = fp_fma(16.0f, bf16_bits_to_f32(pair >> 16u), acc);
            }
            return f32_to_bits(acc);
        };
        const uint32_t p77s0 = decode_byte_pair_bf16(0x77u, 0u);
        const uint32_t p77s1 = decode_byte_pair_bf16(0x77u, 1u);
        const uint32_t p77f0 = scale_pair_fast(e2m1_pair_bf16_bits(0x77u), 0u);
        const uint32_t p77f1 = scale_pair_fast(e2m1_pair_bf16_bits(0x77u), 1u);
        const uint32_t p11s0 = decode_byte_pair_bf16(0x11u, 0u);
        const uint32_t p11s1 = decode_byte_pair_bf16(0x11u, 1u);
        const uint32_t p11f0 = scale_pair_fast(e2m1_pair_bf16_bits(0x11u), 0u);
        const uint32_t p11f1 = scale_pair_fast(e2m1_pair_bf16_bits(0x11u), 1u);
        const uint32_t d77s0 = dot_x16(p77s0);
        const uint32_t d77s1 = dot_x16(p77s1);
        const uint32_t d11s0 = dot_x16(p11s0);
        const uint32_t d11s1 = dot_x16(p11s1);
        const uint32_t d11f0 = dot_x16(p11f0);
        const uint32_t d11f1 = dot_x16(p11f1);
        if (d77s0 != 0x05C00000u || d77s1 != 0x06400000u ||
            dot_x16(p77f0) != 0x05C00000u ||
            dot_x16(p77f1) != 0x06400000u)
            ++norm_bad;
        if (d11s0 != 0x04000000u || d11s1 != 0x04800000u)
            ++norm_bad;
        if (d11f0 != 0xFF800000u || d11f1 != 0x00000000u ||
            d11f0 == d11s0 || d11f1 == d11s1)
            ++fast_sub_bad;
        // Full WMMA CPU sim: M=1, N=64, K=32, X=16.0, slow-decoded weights.
        std::vector<uint16_t> xs(size_t(32u), 0x4180u);
        std::vector<uint16_t> ws(size_t(64u) * 32u, 0u);
        for (uint32_t k = 0u; k < 32u; ++k) {
            ws[0u * 32u + k] = 0x0140u;
            ws[1u * 32u + k] = 0x01C0u;
            ws[2u * 32u + k] = 0x0020u;
            ws[3u * 32u + k] = 0x0040u;
        }
        std::vector<float> ys(size_t(64u), 0.0f);
        if (!simulate_gemm_fp32_cpu<false>(xs.data(), nullptr, nullptr,
                                           ws.data(), 1u, 64u, 32u,
                                           ys.data()))
            ++wmma_norm_bad;
        if (f32_to_bits(ys[0]) != 0x05C00000u ||
            f32_to_bits(ys[1]) != 0x06400000u ||
            f32_to_bits(ys[2]) != 0x04000000u ||
            f32_to_bits(ys[3]) != 0x04800000u)
            ++wmma_norm_bad;
        std::printf(
            "CAL_SPECIAL_NORM w77=0x0140/0x01c0 w11=0x0020/0x0040 "
            "x16_k32_dot77=0x%08x/0x%08x dot11=0x%08x/0x%08x "
            "fast11=0x%08x/0x%08x wmma_y=0x%08x/0x%08x/0x%08x/0x%08x "
            "norm_bad=%u wmma_norm_bad=%u\n",
            d77s0, d77s1, d11s0, d11s1, d11f0, d11f1,
            f32_to_bits(ys[0]), f32_to_bits(ys[1]), f32_to_bits(ys[2]),
            f32_to_bits(ys[3]), norm_bad, wmma_norm_bad);
    }
    check(sub_bad == 0u, "special sc=0/1 survives relu2 to nonzero BF16");
    check(fast_sub_bad == 0u, "special sc=0/1 fast-only differs");
    check(norm_bad == 0u, "special sc=0/1 normal/slow dot bits exact");
    check(wmma_norm_bad == 0u, "special sc=0/1 WMMA sim normal outputs");
}

void test_validators_and_misc() {
    alignas(16) uint16_t xbuf[64] = {};
    alignas(16) uint16_t wbuf[64] = {};
    alignas(16) uint16_t hbuf[64] = {};
    alignas(16) uint8_t nbuf[64] = {};
    alignas(16) uint8_t sbuf[64] = {};
    alignas(16) uint32_t mbuf[16] = {};
    alignas(16) float fbuf[64] = {};

    check(gemm_dim_error(64u, 7168u, 1536u) == kOk, "valid routed dims");
    check(gemm_dim_error(256u, 7552u, 5632u) == kOk, "valid dense dims");
    check(gemm_dim_error(1u, 64u, 32u) == kOk, "min valid dims");
    check(gemm_dim_error(0u, 64u, 32u) == kErrInvalidDim, "M=0 rejected");
    check(gemm_dim_error(64u, 48u, 32u) == kErrInvalidDim, "N<64 rejected");
    check(gemm_dim_error(64u, 96u, 32u) == kErrInvalidDim, "N%64 rejected");
    check(gemm_dim_error(64u, 64u, 48u) == kErrInvalidDim, "K%32 rejected");
    check(gemm_dim_error(64u, 64u, 16u) == kErrInvalidDim, "K<32 rejected");
    check(dequant_launch_error(nbuf, sbuf, wbuf, 64u, 32u) == kOk,
          "dequant launch ok");
    check(dequant_launch_error(nullptr, sbuf, wbuf, 64u, 32u) == kErrNull,
          "dequant null nibbles");
    check(dequant_launch_error(nbuf + 1, sbuf, wbuf, 64u, 32u) ==
              kErrMisaligned,
          "dequant misaligned nibbles");
    check(gemm_launch_error(xbuf, wbuf, fbuf, 64u, 64u, 32u) == kOk,
          "gemm launch ok");
    check(gemm_launch_error(xbuf, wbuf, fbuf + 1, 64u, 64u, 32u) ==
              kErrMisaligned,
          "gemm misaligned y");
    check(relu2_bf16_launch_error(fbuf, hbuf, 64u) == kOk,
          "relu2_bf16 launch ok");
    check(relu2_bf16_launch_error(fbuf, hbuf, 0u) == kErrInvalidDim,
          "relu2_bf16 zero");
    check(relu2_bf16_launch_error(fbuf, hbuf, 4u) == kErrInvalidDim,
          "relu2_bf16 count%8");
    check(relu2_bf16_launch_error(fbuf + 1, hbuf, 64u) == kErrMisaligned,
          "relu2_bf16 misaligned pre");
    const uint32_t mbytes64 = tile_nz_required_bytes(64u, 64u);
    check(mbytes64 == 2u, "mask bytes M64 Nmid64");
    check(tile_nz_word_bytes(64u, 7232u) == 228u &&
              tile_nz_required_bytes(64u, 7232u) == 226u,
          "mask word rounding future Nmid%128==64");
    check(w1_fused_launch_error(xbuf, nbuf, sbuf, hbuf, mbuf, 64u, 7232u, 32u,
                                228u) == kOk &&
              w1_fused_launch_error(xbuf, nbuf, sbuf, hbuf, mbuf, 64u, 7232u,
                                    32u, 226u) == kErrMaskTooSmall,
          "w1 fused future Nmid%128==64 word-rounded mask");
    check(w1_fused_launch_error(xbuf, nbuf, sbuf, hbuf, mbuf, 64u, 64u, 32u,
                                4u) == kOk,
          "w1 fused launch ok 4-byte rounded mask");
    check(w1_fused_launch_error(xbuf, nbuf, sbuf, hbuf, mbuf, 64u, 64u, 32u,
                                3u) == kErrMaskTooSmall,
          "w1 fused 3-byte mask rejected (32-bit atomicOr)");
    check(w1_fused_launch_error(xbuf, nbuf, sbuf, hbuf, mbuf, 64u, 64u, 32u,
                                mbytes64) == kErrMaskTooSmall,
          "w1 fused unrounded 2-byte mask rejected");
    check(w1_fused_launch_error(xbuf, nbuf, nullptr, hbuf, mbuf, 64u, 64u, 32u,
                                4u) == kErrNull,
          "w1 fused null scales");
    check(w1_fused_launch_error(xbuf + 1, nbuf, sbuf, hbuf, mbuf, 64u, 64u,
                                32u, 4u) == kErrMisaligned,
          "w1 fused misaligned x");
    check(w2_skip_launch_error(hbuf, nbuf, sbuf, mbuf, fbuf, 64u, 64u, 64u,
                               mbytes64) == kOk,
          "w2 skip launch ok");
    check(w2_skip_launch_error(hbuf, nbuf, sbuf, nullptr, fbuf, 64u, 64u, 64u,
                               mbytes64) == kErrNull,
          "w2 skip null mask");
    check(w2_skip_launch_error(hbuf, nbuf, sbuf, mbuf, fbuf, 64u, 64u, 64u,
                               mbytes64 - 1u) == kErrMaskTooSmall,
          "w2 skip mask too small");
    check(w2_skip_launch_error(hbuf, nbuf, sbuf, mbuf, fbuf + 1, 64u, 64u, 64u,
                               mbytes64) == kErrMisaligned,
          "w2 skip misaligned y");

    unsigned out = 0u;
    check(parse_u32_strict("10", 1u, 1000u, out) && out == 10u, "parse 10");
    check(parse_u32_strict("1000", 1u, 1000u, out) && out == 1000u,
          "parse upper bound");
    check(parse_u32_strict("1", 1u, 1000u, out) && out == 1u, "parse lower");
    check(!parse_u32_strict("0", 1u, 1000u, out), "parse below lo");
    check(!parse_u32_strict("1001", 1u, 1000u, out), "parse above hi");
    check(!parse_u32_strict("", 0u, 10u, out), "parse empty");
    check(!parse_u32_strict("-1", 0u, 10u, out), "parse negative");
    check(!parse_u32_strict("+1", 0u, 10u, out), "parse plus");
    check(!parse_u32_strict("10x", 0u, 10u, out), "parse suffix");
    check(!parse_u32_strict("4294967296", 0u, 4000000000u, out),
          "parse overflow");
    check(!parse_u32_strict("4294967296", 0u, 0u, out),
          "parse overflow hi<9 no underflow wrap");
    check(parse_u32_strict("0", 0u, 0u, out) && out == 0u,
          "parse zero with hi=0");
    check(!parse_u32_strict("1", 0u, 0u, out), "parse 1 with hi=0");
    check(!parse_u32_strict(nullptr, 0u, 10u, out), "parse null");

    check(sat_add_u32(0u, 0u) == 0u, "sat_add zero");
    check(sat_add_u32(0xFFFFFFFDu, 1u) == 0xFFFFFFFEu, "sat_add below max");
    check(sat_add_u32(0xFFFFFFFEu, 1u) == 0xFFFFFFFFu, "sat_add saturates");
    check(sat_add_u32(0xFFFFFFF0u, 0x100u) == 0xFFFFFFFFu,
          "sat_add saturates carry");
    check(sat_add_u32(0xFFFFFFFFu, 7u) == 0xFFFFFFFFu, "sat_add sentinel lhs");
    check(sat_add_u32(7u, 0xFFFFFFFFu) == 0xFFFFFFFFu, "sat_add sentinel rhs");

    check(sub_ftz_rows_ok(64u, 0u) && sub_ftz_rows_ok(64u, 64u),
          "sub_ftz_rows uniform all-preserved/all-flushed accepted");
    check(!sub_ftz_rows_ok(64u, 1u) && !sub_ftz_rows_ok(64u, 63u),
          "sub_ftz_rows partial mixed rows rejected");

    alignas(16) uint32_t ba[8] = {1u, 2u, 3u, 0xFFFFFFFFu, 5u, 6u, 7u, 8u};
    alignas(16) uint32_t bb[8] = {1u, 2u, 3u, 0xFFFFFFFFu, 5u, 6u, 7u, 8u};
    alignas(16) uint32_t bc[8] = {1u, 2u, 0u, 0xFFFFFFFFu, 5u, 6u, 7u, 9u};
    check(diff_bits_u32(ba, bb, 8u) == 0u, "diff identical");
    check(diff_bits_u32(ba, bc, 8u) == 2u, "diff counts mismatches");
    for (size_t i = 0u; i < 8u; ++i) bc[i] = 0xFFFFFFFFu;
    check(diff_bits_u32(ba, bc, 8u) == 7u, "diff poison detection");

    check(kGpuBoundBytes < kMemoryCapBytes, "gpu budget");
    check(kHostBoundBytes < kMemoryCapBytes, "host budget");
    check(kTotalBoundBytes < kMemoryCapBytes, "total budget");
    std::printf(
        "MISC validators_ok=1 parse_ok=1 sat_add_ok=1 diff_ok=1 "
        "gpu_bound_mib=%.3f host_bound_mib=%.3f total_bound_mib=%.3f "
        "cap_mib=240.000 tracked_buffers_mib=%.3f\n",
        double(kGpuBoundBytes) / double(kMiB),
        double(kHostBoundBytes) / double(kMiB),
        double(kTotalBoundBytes) / double(kMiB),
        double(kGpuBoundBytes - kGpuSinkBytes - kGpuTileNzBytes +
               kHostXBytes + kHostWeightNibBytes + kHostWeightScaleBytes +
               kHostHRefBytes + kHostYRefBytes + kHostChunkBytes +
               kHostWrowBytes + kGpuTileNzBytes + kGpuSinkBytes) /
            double(kMiB));
}

}  // namespace

int main() {
    test_decode();
    test_relu2();
    test_mask_layout();
    test_wmma_ffn_simulation();
    test_fixture_calibration();
    test_validators_and_misc();
    if (g_failures != 0) {
        std::fprintf(stderr, "HOST_TESTS_FAIL failures=%d\n", g_failures);
        return 1;
    }
    std::printf("HOST_TESTS_PASS\n");
    return 0;
}
