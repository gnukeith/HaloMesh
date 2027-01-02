#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "hmf8_spec.hpp"

namespace {

using namespace hmf8;

constexpr std::array<uint64_t, kExpSymbols> kRealTextExpHist = {
    206775,   220178,   428686,   855336,
    1711977,  3413783,  6786221,  13353621,
    25700677, 48241392, 89199693, 160663626,
    259004559, 292821363, 145798345, 14849832,
};

uint64_t g_checks = 0;

void require(bool cond, const char *msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

uint64_t fnv64(const void *data, size_t nbytes) {
    const auto *p = static_cast<const uint8_t *>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = bit_cast_u32(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Independent formulas copied verbatim from kernels/hip/formats.hpp:fp8() and scale().
float formats_fp8_ref(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? bit_cast_u32(float(m) * 0x1p-9f) : ((m + 960u) << 20);
    if (m == 127u) mag = 0x7fc00000u;
    return bit_cast_f32(mag | ((u & 128u) << 24));
}

float formats_scale_ref(uint8_t s) {
    if (s == 255u) return bit_cast_f32(0x7fc00000u);
    return bit_cast_f32(s ? (uint32_t(s) << 23) : 0x00400000u);
}

// Independent reference simulating a buggy path that drops fp8_nan_flags and decodes
// E4M3 via formats.hpp:fp8_pair-style bias shift (producing finite garbage on 0x7F/0xFF).
template <uint32_t M>
Status buggy_gemv_drop_nan(const uint16_t *x_bf16, const uint8_t *w_raw,
                           const uint8_t *scales, float *y, uint32_t rows, uint32_t cols) {
    const uint32_t blocks = cols / kBlockElems;
    bool nonfinite = false;
    for (uint32_t r = 0; r < rows; ++r) {
        float lane_acc[M][kLanes]{};
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            float acc[M]{};
            for (uint32_t b = lane; b < blocks; b += kLanes) {
                const uint8_t sb = scales[size_t(r / 32u) * blocks + b];
                if (sb == 255u) nonfinite = true;
                const float w_scale = formats_scale_ref(sb);
                const uint8_t *wb = w_raw + (size_t(r) * blocks + b) * kBlockElems;
                float grp[M]{};
                for (uint32_t j = 0; j < kBlockElems; ++j) {
                    const uint32_t u = wb[j];
                    const uint32_t m = u & 127u;
                    // Deliberately omits m == 127 NaN check, mirroring unsafe fp8_pair usage.
                    const uint32_t mag = m < 8u ? bit_cast_u32(float(m) * 0x1p-9f)
                                                : ((m + 960u) << 20);
                    const float wf = bit_cast_f32(mag | ((u & 128u) << 24));
                    for (uint32_t mi = 0; mi < M; ++mi) {
                        const float xv = bf16_to_f32(x_bf16[size_t(mi) * cols + b * kBlockElems + j]);
                        grp[mi] = strict_fma(xv, wf, grp[mi]);
                    }
                }
                for (uint32_t mi = 0; mi < M; ++mi) {
                    acc[mi] = strict_add(acc[mi], strict_mul(grp[mi], w_scale));
                }
            }
            for (uint32_t mi = 0; mi < M; ++mi) lane_acc[mi][lane] = acc[mi];
        }
        for (uint32_t mi = 0; mi < M; ++mi) {
            const float total = sum_wave32_exact(lane_acc[mi]);
            if (!is_finite_f32(total)) nonfinite = true;
            y[size_t(mi) * rows + r] = total;
        }
    }
    return nonfinite ? HM_NONFINITE : HM_OK;
}

void test_e4m3_and_scale_tables() {
    for (uint32_t u = 0; u < 256u; ++u) {
        const uint8_t b = static_cast<uint8_t>(u);
        require(recompose_e4m3(extract_exp4(b), extract_sm4(b)) == b, "exp/sm bijection");
        require(bit_cast_u32(e4m3_to_f32(u)) == bit_cast_u32(formats_fp8_ref(u)),
                "e4m3_to_f32 matches formats.hpp fp8()");
        const bool is_nan = (u & 127u) == 127u;
        require(((fp8_nan_flag_byte(u) & 0x80u) != 0u) == is_nan, "fp8_nan_flag_byte exact");
        const uint32_t w = u | (u << 8) | (u << 16) | (u << 24);
        require(((fp8_nan_flags_u32(w) & 0x80808080u) != 0u) == is_nan, "fp8_nan_flags_u32 exact");
        require(bit_cast_u32(e8m0_scale(b)) == bit_cast_u32(formats_scale_ref(b)),
                "e8m0_scale matches formats.hpp scale()");
    }
    require(bit_cast_u32(e4m3_to_f32(0x80u)) == 0x80000000u, "-0.0 preserved");
    require(bit_cast_u32(e4m3_to_f32(0x00u)) == 0x00000000u, "+0.0 preserved");
    require(bit_cast_u32(e4m3_to_f32(0x7Fu)) == 0x7FC00000u, "0x7F +NaN preserved");
    require(bit_cast_u32(e4m3_to_f32(0xFFu)) == 0xFFC00000u, "0xFF -NaN preserved");
    require(bit_cast_u32(e8m0_scale(0u)) == 0x00400000u, "E8M0 0 -> 2^-127");
    require(bit_cast_u32(e8m0_scale(255u)) == 0x7FC00000u, "E8M0 255 -> NaN");
}

void test_exhaustive_256_roundtrip() {
    // 1) Coded HMF8 container (flags == 0) containing every byte 0x00..0xFF, incl. -0.0,
    //    subnormals, and both NaNs 0x7F / 0xFF.
    constexpr uint32_t R = 16, C = 1024;
    std::vector<uint8_t> raw(size_t(R) * C, recompose_e4m3(12u, 0u));
    for (uint32_t u = 0; u < 256u; ++u) raw[u] = static_cast<uint8_t>(u);
    // Also place special bytes at row ends and across lane boundaries.
    raw[C - 1] = 0x80u;
    raw[C - 2] = 0x7Fu;
    raw[C - 3] = 0xFFu;
    raw[C - 4] = 0x01u;
    raw[C - 5] = 0x87u;
    // Make row 15 incompressible (uniform exponents) to trigger per-row raw escape.
    std::mt19937 rng(42u);
    for (uint32_t c = 0; c < C; ++c) {
        raw[size_t(R - 1) * C + c] = static_cast<uint8_t>(rng() & 0xFFu);
    }

    std::vector<uint8_t> packed;
    require(pack(raw.data(), R, C, packed) == HM_OK, "pack coded 256/256");
    Hmf8Header hdr{};
    require(validate(packed.data(), packed.size(), &hdr), "validate coded 256/256");
    require((hdr.flags & kFlagRawTensor) == 0u, "256/256 container stayed compressed");
    // Verify row 15 triggered per-row raw escape while row 0 remained coded.
    const uint32_t r0 = load_u32_le(packed.data() + hdr.row_off_offset);
    const uint32_t r15 = load_u32_le(packed.data() + hdr.row_off_offset + size_t(R - 1) * 4u);
    require((r0 & kRowRawFlag) == 0u, "row 0 coded");
    require((r15 & kRowRawFlag) != 0u, "row 15 raw-escaped");

    std::vector<uint8_t> unpacked;
    require(unpack(packed.data(), packed.size(), unpacked) == HM_OK, "unpack coded 256/256");
    require(unpacked == raw, "exact 256/256 coded+row-escape round-trip");

    // 2) Whole-tensor raw escape (bounded expansion == 64 B) containing all 256 bytes.
    std::vector<uint8_t> inc(32u * 32u);
    for (size_t i = 0; i < inc.size(); ++i) {
        inc[i] = (i < 256u) ? static_cast<uint8_t>(i) : static_cast<uint8_t>(rng() & 0xFFu);
    }
    require(pack(inc.data(), 32u, 32u, packed) == HM_OK, "pack raw-escape 256/256");
    require(validate(packed.data(), packed.size(), &hdr), "validate raw-escape 256/256");
    require((hdr.flags & kFlagRawTensor) != 0u, "incompressible tensor escaped raw");
    require(packed.size() == inc.size() + kHeaderBytes, "bounded raw expansion == 64 B");
    require(unpack(packed.data(), packed.size(), unpacked) == HM_OK, "unpack raw-escape 256/256");
    require(unpacked == inc, "exact 256/256 raw-escape round-trip");

    // 3) Single-symbol alphabet (constant exponent 0xC).
    std::vector<uint8_t> mono(8u * 256u);
    for (size_t i = 0; i < mono.size(); ++i) mono[i] = recompose_e4m3(12u, uint32_t(i & 15u));
    require(pack(mono.data(), 8u, 256u, packed) == HM_OK, "pack single-symbol");
    require(validate(packed.data(), packed.size(), &hdr), "validate single-symbol");
    require(hdr.code_lens[12] == 1u && (hdr.flags & kFlagRawTensor) == 0u, "single-symbol len==1");
    require(unpack(packed.data(), packed.size(), unpacked) == HM_OK, "unpack single-symbol");
    require(unpacked == mono, "exact single-symbol round-trip");
}

template <uint32_t M>
void check_gemv_shape(uint32_t rows, uint32_t cols, uint32_t seed, bool mix_raw_row) {
    std::mt19937 rng(seed);
    std::discrete_distribution<int> exp_dist(kRealTextExpHist.begin(), kRealTextExpHist.end());
    std::vector<uint8_t> w(size_t(rows) * cols);
    for (size_t i = 0; i < w.size(); ++i) {
        uint32_t e = static_cast<uint32_t>(exp_dist(rng));
        uint32_t sm = rng() & 15u;
        if (e == 15u && (sm & 7u) == 7u) sm &= ~1u;
        w[i] = recompose_e4m3(e, sm);
    }
    // Include -0.0 and subnormals explicitly.
    w[0] = 0x80u;
    w[1] = 0x01u;
    w[2] = 0x87u;
    if (mix_raw_row && rows >= 4u) {
        for (uint32_t c = 0; c < cols; ++c) {
            uint8_t b = static_cast<uint8_t>(rng() & 0xFFu);
            if ((b & 127u) == 127u) b ^= 1u;
            w[size_t(rows - 1u) * cols + c] = b;
        }
    }
    std::vector<uint8_t> scales(size_t((rows + 31u) / 32u) * (cols / 32u));
    for (auto &s : scales) s = static_cast<uint8_t>(118u + (rng() % 5u));
    std::vector<uint16_t> x(static_cast<size_t>(M) * cols);
    for (auto &v : x) v = f32_to_bf16_rne((int(rng() % 2049) - 1024) / 1024.0f);

    std::vector<uint8_t> packed;
    require(pack(w.data(), rows, cols, packed) == HM_OK, "pack GEMV shape");
    require(validate(packed.data(), packed.size()), "validate GEMV shape");

    std::vector<float> y_raw(static_cast<size_t>(M) * rows, 0.f);
    std::vector<float> y_pak(static_cast<size_t>(M) * rows, 0.f);
    require(emulate_gemv_raw<M>(x.data(), w.data(), scales.data(), y_raw.data(), rows, cols) == HM_OK,
            "emulate_gemv_raw OK");
    require(emulate_gemv<M>(x.data(), packed.data(), packed.size(), scales.data(), y_pak.data()) == HM_OK,
            "emulate_gemv OK");
    require(std::memcmp(y_raw.data(), y_pak.data(), y_raw.size() * sizeof(float)) == 0,
            "0-bit diff raw vs HMF8");
    require(fnv64(y_raw.data(), y_raw.size() * sizeof(float)) ==
                fnv64(y_pak.data(), y_pak.size() * sizeof(float)),
            "FNV64 match raw vs HMF8");
}

void test_gemv_parity_and_errors() {
    for (uint32_t seed : {1u, 2u}) {
        check_gemv_shape<1>(32, 32, seed + 10, false);
        check_gemv_shape<4>(32, 32, seed + 20, false);
        check_gemv_shape<8>(32, 32, seed + 30, false);
        check_gemv_shape<1>(64, 768, seed + 40, true);
        check_gemv_shape<4>(64, 768, seed + 50, true);
        check_gemv_shape<8>(64, 768, seed + 60, true);
        check_gemv_shape<1>(40, 1280, seed + 70, true);
        check_gemv_shape<4>(40, 1280, seed + 80, true);
        check_gemv_shape<8>(40, 1280, seed + 90, true);
        check_gemv_shape<1>(64, 4096, seed + 100, true);
        check_gemv_shape<4>(64, 4096, seed + 110, true);
        check_gemv_shape<8>(64, 4096, seed + 120, true);
    }

    // Non-finite weight (0x7F and 0xFF), scale (255), and activation (BF16 +Inf).
    constexpr uint32_t R = 32, C = 32;
    std::vector<uint16_t> x(C, f32_to_bf16_rne(1.0f));
    std::vector<uint8_t> w(size_t(R) * C, 0x38u);
    std::vector<uint8_t> s(1, 127u);
    std::vector<float> y(R, 0.f);
    std::vector<uint8_t> packed;

    w[7] = 0x7Fu;
    require(pack(w.data(), R, C, packed) == HM_OK, "pack 0x7F");
    require(emulate_gemv<1>(x.data(), packed.data(), packed.size(), s.data(), y.data()) == HM_NONFINITE,
            "reject 0x7F weight");
    w[7] = 0xFFu;
    require(pack(w.data(), R, C, packed) == HM_OK, "pack 0xFF");
    require(emulate_gemv<1>(x.data(), packed.data(), packed.size(), s.data(), y.data()) == HM_NONFINITE,
            "reject 0xFF weight");
    w[7] = 0x38u;
    s[0] = 255u;
    require(pack(w.data(), R, C, packed) == HM_OK, "pack scale 255");
    require(emulate_gemv<1>(x.data(), packed.data(), packed.size(), s.data(), y.data()) == HM_NONFINITE,
            "reject E8M0 scale 255");
    s[0] = 127u;
    x[3] = 0x7F80u; // BF16 +Inf
    require(emulate_gemv<1>(x.data(), packed.data(), packed.size(), s.data(), y.data()) == HM_NONFINITE,
            "reject non-finite activation");
}

void test_malformed_container_mutations() {
    // Build a valid coded container with 1 raw-escaped row, 1 alignment pad gap (rows=3 -> 12B -> pad 4B).
    constexpr uint32_t R = 3, C = 1024;
    std::mt19937 rng(99u);
    std::discrete_distribution<int> exp_dist(kRealTextExpHist.begin(), kRealTextExpHist.end());
    std::vector<uint8_t> raw(size_t(R) * C);
    for (uint32_t r = 0; r < R - 1u; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            raw[size_t(r) * C + c] = recompose_e4m3(uint32_t(exp_dist(rng)), uint32_t(rng() & 15u));
        }
    }
    for (uint32_t c = 0; c < C; ++c) {
        raw[size_t(R - 1u) * C + c] = static_cast<uint8_t>(rng() & 0xFFu);
    }

    std::vector<uint8_t> base;
    require(pack(raw.data(), R, C, base) == HM_OK, "pack mutation base");
    Hmf8Header hdr{};
    require(validate(base.data(), base.size(), &hdr), "base container valid");
    require((hdr.flags & kFlagRawTensor) == 0u, "base container coded");
    require(hdr.lane_len_offset > hdr.row_off_offset + R * 4u, "base has alignment padding");
    require((load_u32_le(base.data() + hdr.row_off_offset + (R - 1u) * 4u) & kRowRawFlag) != 0u,
            "base has raw row");

    auto reject_mut = [&](const std::vector<uint8_t> &m, const char *label) {
        require(!validate(m.data(), m.size()), label);
    };

    // 1. Truncated header
    reject_mut(std::vector<uint8_t>(base.begin(), base.begin() + 32), "mut1 truncated header");
    // 2. Bad magic
    { auto m = base; m[3] = '9'; reject_mut(m, "mut2 bad magic"); }
    // 3. Bad version
    { auto m = base; m[4] = 2; reject_mut(m, "mut3 bad version"); }
    // 4. Unknown header flag
    { auto m = base; m[6] |= 4; reject_mut(m, "mut4 unknown flag"); }
    // 5. Nonzero reserved word
    { auto m = base; m[56] = 1; reject_mut(m, "mut5 nonzero reserved"); }
    // 6. Bad cols (not multiple of 32)
    { auto m = base; store_u32_le(m.data() + 12, 48u); reject_mut(m, "mut6 bad cols"); }
    // 7. Truncated by 1 byte
    { auto m = base; m.pop_back(); reject_mut(m, "mut7 truncated payload"); }
    // 8. Trailing garbage byte
    { auto m = base; m.push_back(0u); reject_mut(m, "mut8 trailing byte"); }
    // 9. Bad sm_offset
    { auto m = base; store_u32_le(m.data() + 16, hdr.sm_offset + 16u); reject_mut(m, "mut9 bad sm_offset"); }
    // 10. Nonzero alignment padding byte
    { auto m = base; m[hdr.row_off_offset + R * 4u] = 0xAAu; reject_mut(m, "mut10 nonzero align pad"); }
    // 11. Nonzero trailer guard byte
    { auto m = base; m.back() = 1u; reject_mut(m, "mut11 nonzero trailer guard"); }
    // 12. Code length > 8
    { auto m = base; m[40] = 9u; reject_mut(m, "mut12 code_len > 8"); }
    // 13. Zero active symbols
    { auto m = base; std::memset(m.data() + 40, 0, kExpSymbols); reject_mut(m, "mut13 zero symbols"); }
    // 14. Incomplete Huffman tree (lengthen one code from 8 or shrink -> kraft < 256)
    {
        auto m = base;
        for (uint32_t s = 0; s < kExpSymbols; ++s) {
            if (m[40 + s] > 0 && m[40 + s] < 8) { ++m[40 + s]; break; }
        }
        reject_mut(m, "mut14 incomplete tree");
    }
    // 15. Oversubscribed Huffman tree
    {
        auto m = base;
        for (uint32_t s = 0; s < kExpSymbols; ++s) {
            if (m[40 + s] >= 2) { --m[40 + s]; break; }
        }
        reject_mut(m, "mut15 oversubscribed tree");
    }
    // 16. Non-monotonic row_exp_off
    {
        auto m = base;
        uint32_t r1 = load_u32_le(m.data() + hdr.row_off_offset + 4u);
        store_u32_le(m.data() + hdr.row_off_offset, r1 + 1u);
        reject_mut(m, "mut16 non-monotonic row_off");
    }
    // 17. Truncated lane bitstream
    {
        auto m = base;
        --m[hdr.lane_len_offset];
        reject_mut(m, "mut17 truncated lane len");
    }
    // 18. Nonzero lane_len on raw-escaped row
    {
        auto m = base;
        m[hdr.lane_len_offset + size_t(R - 1u) * kLanes] = 1u;
        reject_mut(m, "mut18 nonzero raw-row lane_len");
    }
    // 19. Nonzero padding bit in coded lane bitstream (find a lane whose final byte has unused top bits)
    {
        bool flipped = false;
        uint16_t lut[kLutSize];
        require(build_decode_lut(hdr.code_lens, lut), "rebuild lut for pad test");
        const uint8_t *ll = base.data() + hdr.lane_len_offset;
        const uint8_t *exp_base = base.data() + hdr.exp_offset;
        uint32_t pos = 0;
        for (uint32_t lane = 0; lane < kLanes && !flipped; ++lane) {
            uint32_t lbytes = ll[lane];
            uint32_t n_sym = lane_block_count(lane, C / kBlockElems) * kBlockElems;
            uint64_t bitbuf = 0;
            uint32_t bits_in = 0, byte_idx = 0;
            for (uint32_t i = 0; i < n_sym; ++i) {
                while (bits_in < kMaxCodeLen && byte_idx < lbytes) {
                    bitbuf |= uint64_t(exp_base[pos + byte_idx++]) << bits_in;
                    bits_in += 8u;
                }
                uint32_t clen = lut[bitbuf & 0xFFu] >> 8;
                bitbuf >>= clen;
                bits_in -= clen;
            }
            if (bits_in > 0u) {
                auto m = base;
                m[hdr.exp_offset + pos + lbytes - 1u] ^= 0x80u;
                reject_mut(m, "mut19 nonzero lane pad bit");
                flipped = true;
            }
            pos += lbytes;
        }
        require(flipped, "found lane with padding bit to mutate");
    }
    // 20. Single-symbol tree with len != 1 and invalid bit 1 in single-symbol stream.
    {
        std::vector<uint8_t> mono(4u * 32u, recompose_e4m3(10u, 3u));
        std::vector<uint8_t> mb;
        require(pack(mono.data(), 4u, 32u, mb) == HM_OK, "pack mono for mut");
        Hmf8Header mh{};
        require(validate(mb.data(), mb.size(), &mh), "mono valid");
        { auto m = mb; m[40 + 10] = 2u; reject_mut(m, "mut20 single-symbol len != 1"); }
        { auto m = mb; m[mh.exp_offset] |= 0x01u; reject_mut(m, "mut21 single-symbol invalid bit 1"); }
        { auto m = mb; m[mh.lane_len_offset + 1u] = 1u; reject_mut(m, "mut22 unused lane nonzero len"); }
    }
    // 23. Raw-tensor container with nonzero code_lens
    {
        std::vector<uint8_t> inc(32u * 32u);
        for (size_t i = 0; i < inc.size(); ++i) inc[i] = static_cast<uint8_t>(rng() & 0xFFu);
        std::vector<uint8_t> rb;
        require(pack(inc.data(), 32u, 32u, rb) == HM_OK, "pack raw for mut");
        require(validate(rb.data(), rb.size()), "raw valid");
        rb[40] = 1u;
        reject_mut(rb, "mut23 raw tensor nonzero code_lens");
    }
}

void test_negative_controls() {
    // 1. Wrong reduction order (sequential lane sum vs wave32 descending XOR butterfly).
    // Place +2^24 on lane 0, -2^24 on lane 16, and +1.0f on lanes 1 and 17:
    //   XOR butterfly (mask 16 first): (2^24 + -2^24) + (1 + 1) = 2.0f
    //   Sequential (0..31): (((2^24 + 1.0f) - 2^24) + 1.0f) = (2^24 - 2^24) + 1.0f = 1.0f
    constexpr uint32_t R = 1, C = 1024; // 32 blocks, 1 block per lane
    std::vector<uint16_t> x(C, 0u);
    std::vector<uint8_t> w(C, 0x00u);
    std::vector<uint8_t> s(32, 127u);
    // 1.0 in E4M3 is 0x38; 1.0 in BF16 is 0x3F80; 2^24 in BF16 is 0x4B80; -2^24 in BF16 is 0xCB80.
    x[0 * 32] = f32_to_bf16_rne(16777216.0f);
    w[0 * 32] = 0x38u;
    x[16 * 32] = f32_to_bf16_rne(-16777216.0f);
    w[16 * 32] = 0x38u;
    x[1 * 32] = f32_to_bf16_rne(1.0f);
    w[1 * 32] = 0x38u;
    x[17 * 32] = f32_to_bf16_rne(1.0f);
    w[17 * 32] = 0x38u;

    float y_exact = 0.f, y_wrong = 0.f;
    require(emulate_gemv_raw<1>(x.data(), w.data(), s.data(), &y_exact, R, C, false) == HM_OK,
            "neg1 exact OK");
    require(emulate_gemv_raw<1>(x.data(), w.data(), s.data(), &y_wrong, R, C, true) == HM_OK,
            "neg1 wrong-order OK");
    require(y_exact == 2.0f && y_wrong == 1.0f && bit_cast_u32(y_exact) != bit_cast_u32(y_wrong),
            "negative control 1 detects wrong reduction order");

    // 2. Dropped fp8_nan_flags (using unsafe fp8_pair-style decode on 0x7F NaN byte).
    std::vector<uint16_t> x2(32, f32_to_bf16_rne(1.0f));
    std::vector<uint8_t> w2(32, 0x38u);
    std::vector<uint8_t> s2(1, 127u);
    w2[5] = 0x7Fu;
    float y_checked = 0.f, y_buggy = 0.f;
    Status st_checked = emulate_gemv_raw<1>(x2.data(), w2.data(), s2.data(), &y_checked, 1, 32);
    Status st_buggy = buggy_gemv_drop_nan<1>(x2.data(), w2.data(), s2.data(), &y_buggy, 1, 32);
    require(st_checked == HM_NONFINITE && st_buggy == HM_OK && is_finite_f32(y_buggy),
            "negative control 2 detects dropped NaN flag");

    // 3. Dropped E8M0 scale=255 check on zero weights.
    w2[5] = 0x00u;
    s2[0] = 255u;
    Status st_s255 = emulate_gemv_raw<1>(x2.data(), w2.data(), s2.data(), &y_checked, 1, 32);
    require(st_s255 == HM_NONFINITE, "negative control 3 catches E8M0 scale 255");
}

void test_real_histogram_pack_rate() {
    constexpr uint32_t R = 2048, C = 4096;
    std::mt19937 rng(0x4E41u);
    std::discrete_distribution<int> exp_dist(kRealTextExpHist.begin(), kRealTextExpHist.end());
    std::vector<uint8_t> raw(size_t(R) * C);
    for (size_t i = 0; i < raw.size(); ++i) {
        uint32_t e = static_cast<uint32_t>(exp_dist(rng));
        uint32_t sm = rng() & 15u;
        if (e == 15u && (sm & 7u) == 7u) sm &= ~1u;
        raw[i] = recompose_e4m3(e, sm);
    }
    std::vector<uint8_t> packed, unpacked;
    require(pack(raw.data(), R, C, packed) == HM_OK, "pack 2048x4096 real hist");
    require(validate(packed.data(), packed.size()), "validate 2048x4096 real hist");
    require(unpack(packed.data(), packed.size(), unpacked) == HM_OK, "unpack 2048x4096 real hist");
    require(unpacked == raw, "exact 2048x4096 real hist round-trip");
    const double bpw = (double(packed.size()) * 8.0) / double(raw.size());
    const uint64_t digest = fnv64(packed.data(), packed.size());
    std::printf("real_hist_2048x4096 raw=%zu packed=%zu bpw=%.4f saved_pct=%.3f packed_fnv64=%016llx\n",
                raw.size(), packed.size(), bpw,
                100.0 * (1.0 - double(packed.size()) / double(raw.size())),
                static_cast<unsigned long long>(digest));
}

} // namespace

int main() {
    test_e4m3_and_scale_tables();
    test_exhaustive_256_roundtrip();
    test_gemv_parity_and_errors();
    test_malformed_container_mutations();
    test_negative_controls();
    test_real_histogram_pack_rate();
    std::printf("hmf8_host_tests=PASS checks=%llu\n", static_cast<unsigned long long>(g_checks));
    return 0;
}
