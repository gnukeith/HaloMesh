#include "shim.hpp"
#include "engram_operand.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

uint32_t g_stage[32];
unsigned g_lane;
bool g_capture;
unsigned long g_reject_calls;

Dim3 blockIdx, threadIdx, blockDim;

using namespace hm;

namespace {

// ---- verbatim statement blocks from linear.hip ---------------------------
struct ATile { float scale[64]; };

template <bool EightBit, bool packed, unsigned Cols>
void gemm_strip(Eight &v, ATile *a, unsigned b, unsigned r, unsigned q, uint32_t *err) {
#include "v8_extract_gemm.inc"
}

void small_gemm_strip(Fragment &a, uint32_t *err, float *sx_out) {
#include "v8_extract_smallgemm.inc"
    if (sx_out) *sx_out = sx;   // instrumentation only, after the verbatim text
}
// ---- stock plane offsets, verbatim ---------------------------------------
// The consumer must read the scale of the group it actually loaded, so the
// patched index is checked against the stock offset formulas themselves.
static size_t stock_fetch_offset(unsigned row, unsigned half, unsigned groups,
                                 unsigned blocks, unsigned z) {
#include "v8_extract_fetch_off.inc"
    return offset;
}
static size_t stock_gemm_offset(unsigned r, unsigned groups, unsigned blocks, unsigned z,
                                unsigned b, unsigned q) {
#include "v8_extract_gemm_off.inc"
    return off;
}

// ---- patched operand branches, mirrored ----------------------------------
// Mirrors of the scale-index expressions in the patched operand branches.
// Each mutant is the same expression with one term removed; S4 must catch it.
static bool patched_gemv_index(unsigned start, unsigned j, size_t *idx) {
    *idx = size_t(start) + j / 4;
    return true;
}
static bool patched_small_gemm_index(unsigned row, unsigned b, unsigned lane, unsigned m,
                                     unsigned groups, unsigned blocks, unsigned z,
                                     size_t *idx) {
    const unsigned lane_row = row + b * 16 + lane;
    if (lane_row < m) { *idx = size_t(lane_row) * groups * blocks + z; return true; }
    *idx = 0;
    return false;
}
static bool patched_gemm_index(unsigned row, unsigned r, unsigned m, unsigned groups,
                               unsigned blocks, unsigned z, unsigned phase, unsigned b,
                               size_t *idx) {
    const size_t plane = size_t(row + r) * groups * blocks;
    if (row + r < m && z + phase + b < blocks) { *idx = plane + z + phase + b; return true; }
    *idx = 0;
    return false;
}
static bool mutant_small_gemm_index(unsigned row, unsigned b, unsigned lane, unsigned m,
                                    unsigned groups, unsigned blocks, unsigned z,
                                    size_t *idx) {
    (void)lane;   // the lane term dropped
    const unsigned lane_row = row + b * 16;
    if (lane_row < m) { *idx = size_t(lane_row) * groups * blocks + z; return true; }
    *idx = 0;
    return false;
}
static bool mutant_gemm_index(unsigned row, unsigned r, unsigned m, unsigned groups,
                              unsigned blocks, unsigned z, unsigned phase, unsigned b,
                              size_t *idx) {
    (void)m; (void)blocks; (void)phase;   // phase and range mask dropped
    *idx = size_t(row + r) * groups * blocks + z + b;
    return true;
}

// ---- reference group conversions -----------------------------------------
struct RefGroup {
    uint16_t code[32];      // BF16 operand codes (WMMA shapes)
    uint16_t half[32];      // FP16 operand codes (gemv shape)
    float scale;
    uint32_t err;
    unsigned long rejects;
};

static void load_strips(const uint16_t *g32, Eight v[4]) {
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned j = 0; j < 8; ++j) v[s][j] = g32[s * 8 + j];
}

// shape 0: gemv, 4 strips of 8, maximum<4> (non-shuffle)
static void ref_gemv(const uint16_t *g32, RefGroup &o, bool shuffle) {
    Group g{};
    Eight v[4];
    load_strips(g32, v);
    uint32_t err = 0;
    unsigned long r0 = g_reject_calls;
    g_capture = true;
    for (unsigned s = 0; s < 4; ++s) {
        g_lane = s;
        if (shuffle) quant_strip<true>(g, s, v[s], &err);
        else quant_strip<false>(g, s, v[s], &err);
    }
    g_capture = false;
    for (unsigned s = 0; s < 4; ++s) {
        g_lane = s;
        if (shuffle) quant_strip<true>(g, s, v[s], &err);
        else quant_strip<false>(g, s, v[s], &err);
    }
    for (unsigned j = 0; j < 32; ++j) {
        unsigned w = __builtin_bit_cast(unsigned, g.pairs[j / 2]);
        o.half[j] = uint16_t(w >> (16 * (j % 2)));
        o.code[j] = uint16_t(0);
    }
    o.scale = g.scale;
    o.err = err;
    o.rejects = g_reject_calls - r0;
}

// shape 1: gemm, 4 strips of 8, BF16 codes kept
template <bool Shuffle> static void ref_gemm(const uint16_t *g32, RefGroup &o) {
    Eight v[4];
    load_strips(g32, v);
    ATile a[2]{};
    uint32_t err = 0;
    unsigned long r0 = g_reject_calls;
    for (unsigned q = 0; q < 4; ++q) {
        Eight t = v[q];
        g_lane = q;
        if (Shuffle) gemm_strip<true, false, 128>(t, a, 0, 0, q, &err);
        else gemm_strip<true, false, 64>(t, a, 0, 0, q, &err);
        for (unsigned j = 0; j < 8; ++j) o.code[q * 8 + j] = t[j];
    }
    for (unsigned j = 0; j < 32; ++j) o.half[j] = 0;
    o.scale = a[0].scale[0];
    o.err = err;
    o.rejects = g_reject_calls - r0;
}

// shape 2: small_gemm, 2 halves of 16
static void ref_small_gemm(const uint16_t *g32, RefGroup &o) {
    Fragment h0{}, h1{};
    for (unsigned j = 0; j < 16; ++j) {
        h0[j] = short(g32[j]);
        h1[j] = short(g32[16 + j]);
    }
    uint32_t err = 0;
    unsigned long r0 = g_reject_calls;
    g_capture = true;
    { Fragment t = h0; g_lane = 0; small_gemm_strip(t, &err, nullptr); }
    { Fragment t = h1; g_lane = 16; small_gemm_strip(t, &err, nullptr); }
    g_capture = false;
    Fragment a0 = h0, a1 = h1;
    float sx0 = 0, sx1 = 0;
    g_lane = 0; small_gemm_strip(a0, &err, &sx0);
    g_lane = 16; small_gemm_strip(a1, &err, &sx1);
    if (bits(sx0) != bits(sx1)) sx0 = real(0x7fc00000u);   // both halves must agree
    for (unsigned j = 0; j < 16; ++j) {
        o.code[j] = uint16_t(a0[j]);
        o.code[16 + j] = uint16_t(a1[j]);
    }
    for (unsigned j = 0; j < 32; ++j) o.half[j] = 0;
    o.scale = sx0;
    o.err = err;
    o.rejects = g_reject_calls - r0;
}

// ---- candidate producer --------------------------------------------------
enum Mut {
    M_NONE = 0, M_ZERO_SIGN, M_NO_FLOOR, M_NO_CARRY, M_ALIAS, M_UNROUNDED,
    M_FLOAT_MAX, M_NO_ESCAPE, M_SCALE_OFF, M_SCALE_FREE, M_FIXED_GRID
};
static const char *mut_name(unsigned m) {
    static const char *n[] = {"none", "zero-sign-dropped", "peak-floor-dropped",
        "scale-carry-dropped", "cross-group-exponent-alias", "operand-not-rounded",
        "plain-float-group-max", "packed-escape-ignored", "scale-byte-off-by-one",
        "scale-plane-dropped", "fixed-2^-9-grid-rounding"};
    return n[m];
}

struct Cand {
    uint16_t code[32];   // pre-expanded operand
    uint8_t packed[32];  // packed operand
    uint8_t exponent;
    uint32_t err;
};

static float mut_scale(float peak) {
    return real((bits(peak) & 0x7f800000) - (8u << 23));   // carry deliberately dropped
}

static void produce(const uint16_t *g32, Cand &c, unsigned mut, uint8_t prev_exponent) {
    Eight v[4];
    load_strips(g32, v);
    uint32_t err = 0;
    float pk[4];
    for (unsigned s = 0; s < 4; ++s) {
        if (mut == M_NO_FLOOR) {
            unsigned high = 0;
            for (unsigned j = 0; j < 8; ++j) {
                unsigned m = unsigned(v[s][j]) & 0x7fffu;
                high = high > m ? high : m;
            }
            if (high >= 0x7f80u) reject(&err);
            pk[s] = expand(uint16_t(high));
        } else if (mut == M_FLOAT_MAX) {
            float f = 0;
            for (unsigned j = 0; j < 8; ++j) f = fmaxf(f, fabsf(expand(uint16_t(v[s][j]))));
            pk[s] = fmaxf(f, 1.e-4f);
        } else {
            pk[s] = operand_strip_peak<8>(v[s], &err);
        }
    }
    for (unsigned s = 0; s < 4; ++s) g_stage[s] = bits(pk[s]);
    g_capture = false;
    g_lane = 0;
    float high = maximum<4>(pk[0]);
    float sx = mut == M_NO_CARRY ? mut_scale(high) : activation_scale(high);
    float inv = inverse_activation_scale(sx);
    for (unsigned j = 0; j < 32; ++j) {
        if (mut == M_UNROUNDED) c.code[j] = g32[j];
        else if (mut == M_FIXED_GRID) {
            float mag = fabsf(expand(g32[j]) * inv);
            float b = 0x1p14f;
            c.code[j] = uint16_t((bits((mag + b) - b) | (bits(expand(g32[j]) * inv) & 0x80000000u)) >> 16);
        } else c.code[j] = operand_expand_one(g32[j], inv);
    }
    c.exponent = mut == M_ALIAS ? prev_exponent : operand_scale_byte(sx);
    for (unsigned j = 0; j < 32; ++j) c.packed[j] = operand_pack_code(c.code[j]);
    c.err = err;
}

static uint8_t produce_exponent(const uint16_t *g32, unsigned mut, uint8_t prev) {
    Cand c{};
    produce(g32, c, mut, prev);
    return c.exponent;
}

// ---- candidate consumers -------------------------------------------------
static void consume_preexpanded(const Cand &c, RefGroup &o, unsigned mut) {
    for (unsigned j = 0; j < 32; ++j) o.code[j] = c.code[j];
    float sx = mut == M_SCALE_FREE ? 1.f
              : mut == M_SCALE_OFF ? real(uint32_t(c.exponent + 1u) << 23)
              : operand_scale_byte_value(c.exponent);
    o.scale = sx;
    for (unsigned j = 0; j < 32; ++j) {
        float f = expand(c.code[j]);
        o.half[j] = __builtin_bit_cast(uint16_t, _Float16(f));
    }
    o.err = c.err;
}

static bool consume_packed(const Cand &c, RefGroup &o, unsigned mut) {
    unsigned flags = 0;
    for (unsigned w = 0; w < 8; ++w) {
        unsigned word = unsigned(c.packed[4 * w]) | (unsigned(c.packed[4 * w + 1]) << 8) |
                        (unsigned(c.packed[4 * w + 2]) << 16) | (unsigned(c.packed[4 * w + 3]) << 24);
        flags |= fp8_nan_flags(word);
    }
    bool escape = (flags & 0x80808080u) != 0u;
    if (escape && mut != M_NO_ESCAPE) return true;   // consumer must fall back
    for (unsigned j = 0; j < 32; ++j) {
        if (mut == M_ZERO_SIGN && !(c.packed[j] & 0x7fu)) { o.code[j] = 0; continue; }
        o.code[j] = operand_unpack_code(c.packed[j]);
    }
    o.scale = mut == M_SCALE_FREE ? 1.f : operand_scale_byte_value(c.exponent);
    for (unsigned j = 0; j < 32; ++j)
        o.half[j] = __builtin_bit_cast(uint16_t, _Float16(expand(o.code[j])));
    o.err = c.err;
    return false;
}

// vectorised packed decode must equal the scalar one
static bool unpack_x4_agrees(const Cand &c) {
    for (unsigned w = 0; w < 8; ++w) {
        unsigned word = unsigned(c.packed[4 * w]) | (unsigned(c.packed[4 * w + 1]) << 8) |
                        (unsigned(c.packed[4 * w + 2]) << 16) | (unsigned(c.packed[4 * w + 3]) << 24);
        if (operand_escape_word(word)) return true;
        BfPairs p = operand_unpack_x4(word);
        for (unsigned j = 0; j < 4; ++j) {
            unsigned bitsj = (j < 2 ? p.lo : p.hi) >> (16 * (j % 2));
            if (uint16_t(bitsj) != operand_unpack_code(c.packed[4 * w + j])) return false;
        }
    }
    return true;
}

// ---- producer reference --------------------------------------------------
static void run_producer(const uint8_t *payload, uint16_t *out, uint32_t rows, uint32_t *err) {
    blockDim.x = 256;
    for (unsigned r = 0; r < rows; ++r) {
        blockIdx.x = r;
        for (unsigned t = 0; t < 256; ++t) {
            threadIdx.x = t;
            hmrt::ops::k_dequant_engram(payload, out, nullptr, 0, nullptr, err);
        }
    }
}
static void run_producer_guard(const uint8_t *payload, uint16_t *out, uint32_t rows,
                               const hmrt::DecodeState *ds, const uint64_t *guard,
                               uint32_t *err) {
    blockDim.x = 256;
    for (unsigned r = 0; r < rows; ++r) {
        blockIdx.x = r;
        for (unsigned t = 0; t < 256; ++t) {
            threadIdx.x = t;
            hmrt::ops::k_dequant_engram(payload, out, ds, 0, guard, err);
        }
    }
}

// ---- input generators ----------------------------------------------------
static void gen_singleton(uint16_t *g32, uint16_t v) {
    for (unsigned j = 0; j < 32; ++j) g32[j] = v;
}

struct Stats {
    unsigned long groups = 0, pre_bad = 0, pack_bad = 0, esc = 0, esc_wrong = 0;
    unsigned long x4_bad = 0, shape_bad = 0, scale_bad = 0, first_bad = 0;
    uint16_t first_in[32]{};
};

// The gemv shape produces FP16 operands, so the operand comparison is on the
// FP16 codes; the BF16 operand codes are checked against the WMMA shapes.
static bool same(const RefGroup &a, const RefGroup &b, unsigned *why) {
    for (unsigned j = 0; j < 32; ++j)
        if (a.half[j] != b.half[j]) { *why = 100 + j; return false; }
    if (bits(a.scale) != bits(b.scale)) { *why = 200; return false; }
    if (a.err != b.err) { *why = 300; return false; }
    return true;
}

static void check_group(const uint16_t *g32, Stats &st, unsigned mut, bool shapes,
                        uint8_t prev = 0) {
    RefGroup r0{}, r1{}, r2{};
    ref_gemv(g32, r0, false);
    Cand c{};
    produce(g32, c, mut, prev);
    unsigned why = 0;
    st.groups++;
    if (mut == M_NONE) {
        // reference shapes must agree with each other
        if (shapes) {
            ref_gemm<true>(g32, r1);
            ref_gemm<false>(g32, r2);
            RefGroup r3{};
            ref_small_gemm(g32, r3);
            bool ok = bits(r0.scale) == bits(r1.scale) && bits(r0.scale) == bits(r2.scale) &&
                      bits(r0.scale) == bits(r3.scale) && r0.err == r1.err && r0.err == r2.err &&
                      r0.err == r3.err;
            for (unsigned j = 0; ok && j < 32; ++j)
                ok = r1.code[j] == r2.code[j] && r1.code[j] == r3.code[j] &&
                     r1.code[j] == c.code[j];
            if (!ok) st.shape_bad++;
        }
        if (!unpack_x4_agrees(c)) st.x4_bad++;
        // scale byte must round-trip and stay in the reachable range
        float sx = r0.scale;
        uint8_t b = operand_scale_byte(sx);
        if (bits(operand_scale_byte_value(b)) != bits(sx) || b < 105 || b > 247) st.scale_bad++;
    }
    // pre-expanded arm
    RefGroup pe{};
    consume_preexpanded(c, pe, mut);
    if (!same(r0, pe, &why)) {
        if (!st.pre_bad) { st.first_bad = why; for (unsigned j = 0; j < 32; ++j) st.first_in[j] = g32[j]; }
        st.pre_bad++;
    }
    // packed arm
    RefGroup pk{};
    bool esc = consume_packed(c, pk, mut);
    bool nonfinite = false;
    for (unsigned j = 0; j < 32; ++j)
        if ((g32[j] & 0x7fffu) >= 0x7f80u) nonfinite = true;
    if (esc != nonfinite) st.esc_wrong++;
    if (esc) st.esc++;
    if (!esc && !same(r0, pk, &why)) {
        if (!st.pack_bad) { st.first_bad = why; for (unsigned j = 0; j < 32; ++j) st.first_in[j] = g32[j]; }
        st.pack_bad++;
    }
}

} // namespace

int main(int argc, char **argv) {
    unsigned seed = argc > 1 ? unsigned(std::atoi(argv[1])) : 4u;
    std::printf("D04 host differential, seed %u\n", seed);

    // S0: operand_strip_peak must equal linear.hip peak<8> on every BF16 value
    {
        unsigned long bad = 0, unreachable = 0, peakclass_bad = 0;
        for (unsigned v = 0; v < 65536; ++v) {
            Eight e{};
            for (unsigned j = 0; j < 8; ++j) e[j] = uint16_t(v);
            uint32_t e1 = 0, e2 = 0;
            float a = peak<8>(e, &e1), b = operand_strip_peak<8>(e, &e2);
            if (bits(a) != bits(b) || e1 != e2) bad++;
            // reachable strip peak class: >= 1e-4, never NaN, never negative
            if (!(a >= 1.e-4f) || a != a || std::signbit(a)) peakclass_bad++;
            // exponent byte of the resulting scale must be reachable
            float sx = activation_scale(a);
            uint8_t byte = operand_scale_byte(sx);
            if (byte < 105 || byte > 247) unreachable++;
            if (bits(operand_scale_byte_value(byte)) != bits(sx)) unreachable++;
        }
        std::printf("S0 strip-peak twin mismatches %lu  peak-class violations %lu  "
                    "scale-byte unreachable %lu  (65536 values)\n", bad, peakclass_bad, unreachable);
    }

    // S1: producer reference, payload -> BF16 row, plus guard paths
    {
        std::mt19937 rng(seed);
        const unsigned rows = 4;
        std::vector<uint8_t> payload(size_t(rows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES);
        for (auto &b : payload) b = uint8_t(rng());
        std::vector<uint16_t> out(size_t(rows) * 2048, 0xdead);
        uint32_t err = 0;
        run_producer(payload.data(), out.data(), rows, &err);
        unsigned long nonzero = 0, nonfinite = 0;
        for (auto v : out) { if (v) nonzero++; if ((v & 0x7fffu) >= 0x7f80u) nonfinite++; }
        std::printf("S1 producer rows %u  nonzero %lu  nonfinite %lu  err %u\n",
                    rows, nonzero, nonfinite, err);
        // guard: invalid signal must zero the row and reject
        std::vector<uint16_t> out2(size_t(rows) * 2048, 0xbeef);
        hmrt::DecodeState ds{};
        ds.engram[0] = payload.data();
        uint64_t bad_guard = 0;
        uint32_t err2 = 0;
        run_producer_guard(payload.data(), out2.data(), rows, &ds, &bad_guard, &err2);
        unsigned long dirty = 0;
        for (auto v : out2) if (v) dirty++;
        std::printf("S1 guard-invalid zeroed-row violations %lu  err %u\n", dirty, err2);
        uint64_t good_guard = 1;
        std::vector<uint16_t> out3(size_t(rows) * 2048, 0xbeef);
        uint32_t err3 = 0;
        run_producer_guard(payload.data(), out3.data(), rows, &ds, &good_guard, &err3);
        unsigned long diff = 0;
        for (size_t i = 0; i < out.size(); ++i) if (out[i] != out3[i]) diff++;
        std::printf("S1 guard-valid path differs from direct path in %lu values\n", diff);
    }

    // S0b: the packed arm's E4M3 decode must agree with v8's other,
    // independent E4M3 implementation hm::fp8 on all 256 codes.
    {
        unsigned long bad = 0, nan = 0;
        for (unsigned u = 0; u < 256; ++u) {
            if ((u & 127u) == 127u) { nan++; continue; }   // escaped by design
            BfPairs p = fp8_bf16x4(u);
            float a = expand(uint16_t(p.lo & 0xffffu));
            float b = fp8(u);
            if (a != a || b != b) { bad++; continue; }
            if (bits(a) != bits(b) && !(a == 0.f && b == 0.f &&
                                        std::signbit(a) == std::signbit(b))) bad++;
        }
        std::printf("S0b packed E4M3 decode vs hm::fp8 mismatches %lu  (254 finite codes, "
                    "%lu NaN encodings excluded by the escape)\n", bad, nan);
    }
    // Operand-plane accounting. Bytes are exact; operation counts are counted
    // from the source text in REPORT.md and are not a measurement.
    std::printf("--- operand planes, per 32-value group ---\n");
    std::printf("stock          read 64 B  scale recomputed  operand arithmetic ~14 ops/element\n");
    std::printf("pre-expanded   read 65 B  1 B scale       operand arithmetic  0 ops/element"
                " + ~3 ops/group (mask + scale decode)\n");
    std::printf("packed         read 33 B  1 B scale       operand arithmetic  ~6 ops/element\n");

    // S2: candidate arms over four generators
    std::mt19937 rng(seed);
    Stats st;
    uint16_t g32[32];
    // G1 singleton over the whole BF16 space
    for (unsigned v = 0; v < 65536; ++v) { gen_singleton(g32, uint16_t(v)); check_group(g32, st, M_NONE, true); }
    std::printf("G1 singleton BF16 sweep: groups %lu  pre %lu  pack %lu  escape %lu  esc_wrong %lu  "
                "x4 %lu  shape %lu  scale %lu\n", st.groups, st.pre_bad, st.pack_bad, st.esc,
                st.esc_wrong, st.x4_bad, st.shape_bad, st.scale_bad);
    // G2 producer-reachable: random payload bytes, run the verbatim producer
    Stats s2;
    {
        const unsigned rows = 64;
        std::vector<uint8_t> payload(size_t(rows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES);
        std::vector<uint16_t> out(size_t(rows) * 2048);
        for (unsigned rep = 0; rep < 40; ++rep) {
            for (auto &b : payload) b = uint8_t(rng());
            uint32_t err = 0;
            run_producer(payload.data(), out.data(), rows, &err);
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned z = 0; z < 64; ++z)
                    check_group(&out[size_t(r) * 2048 + z * 32], s2, M_NONE, true);
        }
    }
    std::printf("G2 producer-reachable: groups %lu  pre %lu  pack %lu  escape %lu  esc_wrong %lu  "
                "x4 %lu  scale %lu\n", s2.groups, s2.pre_bad, s2.pack_bad, s2.esc, s2.esc_wrong,
                s2.x4_bad, s2.scale_bad);
    // G3 random groups with structured specials
    Stats s3;
    {
        const uint16_t special[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x3c00,
                                    0xbc00, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc0,
                                    0x7f81, 0x3880, 0x3f80, 0x4000, 0x42c0, 0x7b7f};
        for (unsigned rep = 0; rep < 200000; ++rep) {
            unsigned kind = rep % 5;
            for (unsigned j = 0; j < 32; ++j) {
                if (kind == 0) g32[j] = uint16_t(rng());
                else if (kind == 1) g32[j] = special[rng() % (sizeof(special) / 2)];
                else if (kind == 2) g32[j] = uint16_t(0x3800u + (rng() % 0x800u));
                else if (kind == 3) g32[j] = j == (rep % 32) ? special[rng() % (sizeof(special) / 2)]
                                                            : uint16_t(rng() & 0xffu);
                else g32[j] = (rng() % 4) ? uint16_t(rng() & 0x03ffu) : special[rng() % 6];
            }
            check_group(g32, s3, M_NONE, true);
        }
    }
    std::printf("G3 random+special: groups %lu  pre %lu  pack %lu  escape %lu  esc_wrong %lu  "
                "x4 %lu  scale %lu\n", s3.groups, s3.pre_bad, s3.pack_bad, s3.esc, s3.esc_wrong,
                s3.x4_bad, s3.scale_bad);
    // G4 two-element interaction over interesting magnitudes
    Stats s4;
    {
        std::vector<uint16_t> vals;
        for (unsigned i = 0; i < 65536; i += 37) vals.push_back(uint16_t(i));
        for (uint16_t s : {0x0000u, 0x8000u, 0x7f80u, 0xff80u, 0x7fc0u, 0x0001u, 0x3f80u})
            vals.push_back(s);
        for (size_t a = 0; a < vals.size(); ++a)
            for (size_t b = 0; b < vals.size(); ++b) {
                for (unsigned j = 0; j < 32; ++j) g32[j] = 0;
                g32[3] = vals[a];
                g32[19] = vals[b];
                check_group(g32, s4, M_NONE, false);
            }
    }
    std::printf("G4 two-element: groups %lu  pre %lu  pack %lu  escape %lu  esc_wrong %lu  "
                "x4 %lu  scale %lu\n", s4.groups, s4.pre_bad, s4.pack_bad, s4.esc, s4.esc_wrong,
                s4.x4_bad, s4.scale_bad);

    unsigned long total = st.groups + s2.groups + s3.groups + s4.groups;
    unsigned long bad = st.pre_bad + st.pack_bad + s2.pre_bad + s2.pack_bad + s3.pre_bad +
                        s3.pack_bad + s4.pre_bad + s4.pack_bad;
    unsigned long structural = st.x4_bad + s2.x4_bad + s3.x4_bad + s4.x4_bad + st.shape_bad +
                               st.scale_bad + s2.scale_bad + s3.scale_bad + s4.scale_bad +
                               st.esc_wrong + s2.esc_wrong + s3.esc_wrong + s4.esc_wrong;
    std::printf("TOTAL groups %lu  operand-bit mismatches %lu  structural failures %lu\n",
                total, bad, structural);

    // S4: the scale index a consumer reads must be the group of the values it
    // loaded, and a masked tile must not read the plane at all.
    {
        const unsigned blocks = 64, groups = 1;
        unsigned long checked = 0, bad = 0, masked = 0, mut_bad = 0;
        // producer layout: group col * 8 + (d >> 5) covers element col * 256 + d
        for (unsigned col = 0; col < 8; ++col)
            for (unsigned d = 0; d < 256; ++d) {
                unsigned group = col * 8 + (d >> 5), elem = col * 256 + d;
                ++checked;
                if (group != elem / 32 || group >= blocks) ++bad;
            }
        // gemv, M = 1: values at x + start * 32 + j * 8 (linear.hip:222)
        for (unsigned start = 0; start < blocks; start += 160)
            for (unsigned j = 0; j < 160 * 4; ++j) {
                if (start + j / 4 >= blocks) break;
                size_t idx = 0;
                patched_gemv_index(start, j, &idx);
                size_t off = size_t(start) * 32 + j * 8;
                ++checked;
                // strip j sits at (j % 4) * 8 inside its group
                if (idx * 32 + (j % 4) * 8 != off) ++bad;
            }
        // small_gemm: one row per lane, one group per z
        for (unsigned m = 1; m <= 40; ++m)
            for (unsigned row = 0; row < m; row += 16)
                for (unsigned b = 0; b < 2; ++b) {
                    if (row + b * 16 >= m) break;
                    for (unsigned lane = 0; lane < 16; ++lane)
                        for (unsigned z = 0; z < blocks; ++z) {
                            const unsigned lane_row = row + b * 16 + lane;
                            size_t idx = 0, midx = 0;
                            bool read = patched_small_gemm_index(row, b, lane, m, groups,
                                                                 blocks, z, &idx);
                            bool mread = mutant_small_gemm_index(row, b, lane, m, groups,
                                                                 blocks, z, &midx);
                            ++checked;
                            if (lane_row < m) {
                                size_t off = stock_fetch_offset(lane_row, 0, groups, blocks, z);
                                if (!read || idx != off / 32) ++bad;
                                if (mread && midx != off / 32) ++mut_bad;
                            } else {
                                ++masked;
                                if (read) ++bad;
                                if (mread) ++mut_bad;
                            }
                        }
                }
        // gemm: 64 rows per tile, groups staged in phases of depth
        for (unsigned m = 1; m <= 70; ++m)
            for (unsigned row = 0; row < m; row += 64)
                for (unsigned r = 0; r < 64; ++r)
                    for (unsigned z = 0; z < blocks; z += 4)
                        for (unsigned phase = 0; phase < 4; phase += 2)
                            for (unsigned b = 0; b < 2; ++b) {
                                size_t idx = 0, midx = 0;
                                bool read = patched_gemm_index(row, r, m, groups, blocks, z,
                                                               phase, b, &idx);
                                bool mread = mutant_gemm_index(row, r, m, groups, blocks, z,
                                                               phase, b, &midx);
                                ++checked;
                                const unsigned r_abs = row + r;
                                const bool live = r_abs < m && z + phase + b < blocks;
                                if (live) {
                                    size_t off = stock_gemm_offset(r_abs, groups, blocks, z,
                                                                   phase + b, 0);
                                    if (!read || idx != off / 32) ++bad;
                                    if (!mread || midx != off / 32) ++mut_bad;
                                } else {
                                    ++masked;
                                    if (read) ++bad;
                                    if (mread) ++mut_bad;
                                }
                            }
        std::printf("S4 scale-plane index: cases %lu  mismatches %lu  masked %lu  "
                    "mutant detections %lu\n", checked, bad, masked, mut_bad);
        if (bad || !mut_bad) return 1;
    }
    // S3: negative controls
    std::printf("--- negative controls (each must be detected) ---\n");
    unsigned undetected = 0;
    for (unsigned mut = 1; mut <= M_FIXED_GRID; ++mut) {
        Stats m;
        uint8_t prev = 0;
        for (unsigned v = 0; v < 65536; ++v) {
            gen_singleton(g32, uint16_t(v));
            check_group(g32, m, mut, false, prev);
            prev = produce_exponent(g32, mut, prev);
        }
        for (unsigned rep = 0; rep < 4000; ++rep) {
            for (unsigned j = 0; j < 32; ++j) g32[j] = uint16_t(rng());
            check_group(g32, m, mut, false, prev);
            prev = produce_exponent(g32, mut, prev);
        }
        unsigned long hits = m.pre_bad + m.pack_bad + m.esc_wrong + m.x4_bad + m.scale_bad;
        std::printf("mutant %-28s detected=%s  groups %lu  mismatches %lu\n", mut_name(mut),
                    hits ? "YES" : "NO", m.groups, hits);
        if (!hits) ++undetected;
    }
    return (bad || structural || undetected) ? 1 : 0;
}
