#include "shim.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

uint32_t g_stage[kStage][256];
unsigned g_call, g_pass, g_passes, g_thread;
Dim3 blockIdx, threadIdx, blockDim;

namespace {
using namespace hm;

constexpr uint32_t kEngramChunkRows = 256;

// ---- shared host model of the 64-row GEMM tile -----------------------------
struct ATile {
    float scale[64];
    struct Data {
        Eight strip[4][64];
        void put_strip(unsigned r, unsigned j, Eight v) { strip[j][r] = v; }
    } data;
};

// ---- stock reference conversion (verbatim base/hip/linear.hip text) --------
template <bool EightBit, bool packed, unsigned Cols>
void ref_gemm(Eight &v, ATile *a, unsigned b, unsigned r, unsigned q, uint32_t *err) {
#include "v8_gemm.inc"
}
void ref_small(Fragment &a, uint32_t *err, float *sx_out) {
#include "v8_small.inc"
    if (sx_out) *sx_out = sx;
}

// ---- candidate conversion (verbatim patched/hip/linear.hip text) -----------
template <bool EightBit, bool packed, unsigned Cols, class... Operand>
void cand_gemm(Eight &v, ATile *a, unsigned b, unsigned r, unsigned q, uint32_t *err,
               const uint8_t *xs, unsigned row, unsigned m, unsigned groups, unsigned blocks,
               unsigned z, unsigned phase) {
#include "cand_gemm.inc"
}
template <class... Operand>
void cand_small(Fragment &a, uint32_t *err, float *sx_out, const uint8_t *xs, unsigned row,
                unsigned b, unsigned lane, unsigned m, unsigned groups, unsigned blocks,
                unsigned z) {
#include "cand_small.inc"
    if (sx_out) *sx_out = sx;
}
template <class... Operand>
void cand_gemv(Group *a, unsigned j, Eight v, uint32_t *err, const uint8_t *xs, unsigned start) {
#include "cand_gemv.inc"
}

// ---- candidate entry guard (verbatim patched/hip/linear.hip text) ----------
hm_status_t cand_guard(hm_context c, const void *operand, const uint8_t *scale, hm_weights w,
                       float *y, uint32_t rows) {
#include "cand_guard.inc"
    return HM_OK;
}

// ---- apply_engram chunk walk (verbatim patched forward.cpp / header text) ---
struct Walk {
    unsigned chunks = 0, operand_chunks = 0, max_m = 0, min_m = 0xffffffffu;
    bool bad = false;
};
Walk walk_chunks(unsigned rows, unsigned original, unsigned offset) {
    Walk out;
    hmrt::ProjectionSlice source{original, offset};
    const uint32_t chunk = kEngramChunkRows;
    for (uint32_t r0 = 0, cnt; r0 < rows; r0 += cnt) {
#include "cand_tile.inc"
#include "cand_cnt.inc"
#include "cand_launch.inc"
        if (!cnt) { out.bad = true; break; }
        out.chunks++;
        if (launch == cnt) {
            out.operand_chunks++;
            out.max_m = std::max(out.max_m, cnt);
            out.min_m = std::min(out.min_m, cnt);
        }
        if (launch < cnt) out.bad = true;
    }
    return out;
}

// ---- shape wrappers --------------------------------------------------------
struct RefGroup {
    uint16_t code[32];
    uint16_t half[32];
    float scale;
    uint32_t err;
};

void load_strips(const uint16_t *g32, Eight v[4]) {
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned j = 0; j < 8; ++j) v[s][j] = g32[s * 8 + j];
}
void load_strips_plane(const uint16_t *code, unsigned row, unsigned z, Eight v[4]) {
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned j = 0; j < 8; ++j)
            v[s][j] = code[size_t(row) * 2048 + z * 32 + s * 8 + j];
}
void load_halves(const uint16_t *g32, Fragment &h0, Fragment &h1) {
    for (unsigned j = 0; j < 16; ++j) {
        h0[j] = short(g32[j]);
        h1[j] = short(g32[16 + j]);
    }
}
void load_halves_plane(const uint16_t *code, unsigned row, unsigned z, Fragment &h0,
                       Fragment &h1) {
    for (unsigned j = 0; j < 16; ++j) {
        h0[j] = short(code[size_t(row) * 2048 + z * 32 + j]);
        h1[j] = short(code[size_t(row) * 2048 + z * 32 + 16 + j]);
    }
}
bool has_nonfinite(const uint16_t *g32) {
    for (unsigned j = 0; j < 32; ++j)
        if ((g32[j] & 0x7fffu) >= 0x7f80u) return true;
    return false;
}

// gemv reference, stock branch, and operand branch.
void shape_gemv_ref(const Eight v[4], RefGroup &o, unsigned passes) {
    Group a[1]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < passes; ++pass) {
        g_pass = pass;
        for (unsigned t = 0; t < 4; ++t) {
            g_thread = t;
            g_call = 0;
            quant_strip(a[0], t, v[t], &err);
        }
    }
    for (unsigned j = 0; j < 32; ++j) {
        unsigned w = __builtin_bit_cast(unsigned, a[0].pairs[j / 2]);
        o.half[j] = uint16_t(w >> (16 * (j % 2)));
        o.code[j] = 0;
    }
    o.scale = a[0].scale;
    o.err = err;
}
template <bool Operand>
void shape_gemv_cand(const Eight v[4], RefGroup &o, const uint8_t *xs, unsigned start,
                     unsigned passes) {
    Group a[1]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < passes; ++pass) {
        g_pass = pass;
        for (unsigned t = 0; t < 4; ++t) {
            g_thread = t;
            g_call = 0;
            if constexpr (Operand)
                cand_gemv<const uint8_t *>(a, t, v[t], &err, xs, start);
            else
                cand_gemv<>(a, t, v[t], &err, xs, start);
        }
    }
    for (unsigned j = 0; j < 32; ++j) {
        unsigned w = __builtin_bit_cast(unsigned, a[0].pairs[j / 2]);
        o.half[j] = uint16_t(w >> (16 * (j % 2)));
        o.code[j] = 0;
    }
    o.scale = a[0].scale;
    o.err = err;
}

// small_gemm reference, stock branch, and operand branch.
void shape_small_ref(const Fragment &h0, const Fragment &h1, RefGroup &o, unsigned passes) {
    uint32_t err = 0;
    float sx[2] = {0, 0};
    for (unsigned pass = 0; pass < passes; ++pass) {
        g_pass = pass;
        for (unsigned side = 0; side < 2; ++side) {
            g_thread = side * 16;
            g_call = 0;
            Fragment a = side ? h1 : h0;
            float s = 0;
            ref_small(a, &err, &s);
            sx[side] = s;
            for (unsigned j = 0; j < 16; ++j) o.code[side * 16 + j] = uint16_t(a[j]);
        }
    }
    for (unsigned j = 0; j < 32; ++j) o.half[j] = 0;
    o.scale = bits(sx[0]) == bits(sx[1]) ? sx[0] : real(0x7fc00000u);
    o.err = err;
}
template <bool Operand>
void shape_small_cand(const Fragment &h0, const Fragment &h1, RefGroup &o, const uint8_t *xs,
                      unsigned row, unsigned m, unsigned z, unsigned passes) {
    uint32_t err = 0;
    float sx[2] = {0, 0};
    for (unsigned pass = 0; pass < passes; ++pass) {
        g_pass = pass;
        for (unsigned side = 0; side < 2; ++side) {
            g_thread = side * 16;
            g_call = 0;
            Fragment a = side ? h1 : h0;
            float s = 0;
            if constexpr (Operand)
                cand_small<const uint8_t *>(a, &err, &s, xs, row, 0, 0, m, 1, 64, z);
            else
                cand_small<>(a, &err, &s, xs, row, 0, 0, m, 1, 64, z);
            sx[side] = s;
            for (unsigned j = 0; j < 16; ++j) o.code[side * 16 + j] = uint16_t(a[j]);
        }
    }
    for (unsigned j = 0; j < 32; ++j) o.half[j] = 0;
    o.scale = bits(sx[0]) == bits(sx[1]) ? sx[0] : real(0x7fc00000u);
    o.err = err;
}

// gemm reference, stock branch, and operand branch.
template <unsigned Cols>
void shape_gemm_ref(const Eight v[4], RefGroup &o, unsigned passes) {
    ATile a[2]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < passes; ++pass) {
        g_pass = pass;
        for (unsigned t = 0; t < 4; ++t) {
            g_thread = t;
            g_call = 0;
            Eight strip = v[t];
            ref_gemm<true, false, Cols>(strip, a, 0, 0, t, &err);
            for (unsigned j = 0; j < 8; ++j) o.code[t * 8 + j] = strip[j];
        }
    }
    for (unsigned j = 0; j < 32; ++j) o.half[j] = 0;
    o.scale = a[0].scale[0];
    o.err = err;
}
template <bool Operand, unsigned Cols>
void shape_gemm_cand(const Eight v[4], RefGroup &o, const uint8_t *xs, unsigned row, unsigned m,
                     unsigned z, unsigned passes) {
    ATile a[2]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < passes; ++pass) {
        g_pass = pass;
        for (unsigned t = 0; t < 4; ++t) {
            g_thread = t;
            g_call = 0;
            Eight strip = v[t];
            if constexpr (Operand)
                cand_gemm<true, false, Cols, const uint8_t *>(strip, a, 0, 0, t, &err, xs, row, m,
                                                               1, 64, z, 0);
            else
                cand_gemm<true, false, Cols>(strip, a, 0, 0, t, &err, xs, row, m, 1, 64, z, 0);
            for (unsigned j = 0; j < 8; ++j) o.code[t * 8 + j] = strip[j];
        }
    }
    for (unsigned j = 0; j < 32; ++j) o.half[j] = 0;
    o.scale = a[0].scale[0];
    o.err = err;
}

// ---- comparisons -----------------------------------------------------------
bool same_codes(const RefGroup &a, const RefGroup &b) {
    for (unsigned j = 0; j < 32; ++j)
        if (a.code[j] != b.code[j]) return false;
    return true;
}
bool same_halves(const RefGroup &a, const RefGroup &b) {
    for (unsigned j = 0; j < 32; ++j)
        if (a.half[j] != b.half[j]) return false;
    return true;
}
bool same_scale(const RefGroup &a, const RefGroup &b) { return bits(a.scale) == bits(b.scale); }
uint16_t half_from_code(uint16_t code) {
    _Float16 h = _Float16(expand(code));
    return __builtin_bit_cast(uint16_t, h);
}

struct Stats {
    unsigned long groups = 0, finite = 0, invalid = 0, nan_split = 0;
    unsigned long shape_bad = 0, stock_bad = 0, operand_bad = 0, scale_bad = 0;
    unsigned long wrong_plane_catches = 0, wrong_plane_finite_bad = 0;
    unsigned why = 0;
    uint16_t first[32]{};
};

struct Plane {
    std::vector<uint16_t> code;
    std::vector<uint8_t> scale;
};
Plane g_plane;

void build_plane(Plane &p, unsigned rows, const uint16_t *codes32, uint8_t scale_byte,
                 unsigned row = 0, unsigned z = 0) {
    p.code.assign(size_t(rows) * 2048, 0);
    p.scale.assign(size_t(rows) * 64, 0);
    for (unsigned j = 0; j < 32; ++j)
        p.code[size_t(row) * 2048 + z * 32 + j] = codes32[j];
    p.scale[size_t(row) * 64 + z] = scale_byte;
}

void mark_first(Stats &st, const uint16_t *g32) {
    if (!st.why) {
        st.why = 1;
        for (unsigned j = 0; j < 32; ++j) st.first[j] = g32[j];
    }
}

void check_group(const uint16_t *g32, Stats &st) {
    st.groups++;
    const bool nonfinite = has_nonfinite(g32);
    if (nonfinite) st.invalid++; else st.finite++;

    Eight v[4];
    Fragment h0{}, h1{};
    load_strips(g32, v);
    load_halves(g32, h0, h1);
    RefGroup rg64{}, rg128{}, rs{}, rv{};
    shape_gemm_ref<64>(v, rg64, 2);
    shape_gemm_ref<128>(v, rg128, 3);
    shape_small_ref(h0, h1, rs, 2);
    shape_gemv_ref(v, rv, 2);

    // Stock errors must be exactly the nonfinite predicate.
    const uint32_t want_err = nonfinite ? uint32_t(HM_NONFINITE) : 0u;
    if (rg64.err != want_err || rg128.err != want_err || rs.err != want_err ||
        rv.err != want_err) {
        st.shape_bad++;
        mark_first(st, g32);
    }
    // Width-8 paths (gemv, gemm64, gemm128) must agree for every group,
    // including rejected groups. small_gemm agrees only on finite groups.
    if (bits(rg64.scale) != bits(rg128.scale) || !same_codes(rg64, rg128) ||
        bits(rv.scale) != bits(rg64.scale)) {
        st.shape_bad++;
        mark_first(st, g32);
    }
    for (unsigned j = 0; j < 32; ++j) {
        if (rv.half[j] != half_from_code(rg64.code[j])) {
            st.shape_bad++;
            mark_first(st, g32);
        }
    }
    const bool small_diff = bits(rs.scale) != bits(rg64.scale) || !same_codes(rs, rg64);
    if (!nonfinite) {
        if (small_diff || !same_scale(rs, rg64)) {
            st.shape_bad++;
            mark_first(st, g32);
        }
    } else if (small_diff) {
        st.nan_split++;
    }

    // Candidate stock branches must reproduce stock exactly.
    RefGroup c64{}, c128{}, cs{}, cv{};
    shape_gemm_cand<false, 64>(v, c64, nullptr, 0, 1, 0, 2);
    shape_gemm_cand<false, 128>(v, c128, nullptr, 0, 1, 0, 3);
    shape_small_cand<false>(h0, h1, cs, nullptr, 0, 1, 0, 2);
    shape_gemv_cand<false>(v, cv, nullptr, 0, 2);
    if (!same_codes(rg64, c64) || !same_scale(rg64, c64) || rg64.err != c64.err ||
        !same_codes(rg128, c128) || !same_scale(rg128, c128) || rg128.err != c128.err ||
        !same_codes(rs, cs) || !same_scale(rs, cs) || rs.err != cs.err ||
        !same_halves(rv, cv) || !same_scale(rv, cv) || rv.err != cv.err) {
        st.stock_bad++;
        mark_first(st, g32);
    }

    // Scale byte round-trip and reachable exponent range.
    uint8_t byte64 = operand_scale_byte(rg64.scale);
    uint8_t bytes = operand_scale_byte(rs.scale);
    if (bits(operand_scale_value(byte64)) != bits(rg64.scale) || byte64 < 105 || byte64 > 247 ||
        bits(operand_scale_value(bytes)) != bits(rs.scale) || bytes < 105 || bytes > 247) {
        st.scale_bad++;
        mark_first(st, g32);
    }

    // Width-8 plane feeds gemm and gemv; each must match its stock reference.
    build_plane(g_plane, 1, rg64.code, byte64, 0, 0);
    Eight pv[4];
    load_strips_plane(g_plane.code.data(), 0, 0, pv);
    const uint8_t *xs = g_plane.scale.data();
    RefGroup o64{}, o128{}, ovv{};
    shape_gemm_cand<true, 64>(pv, o64, xs, 0, 1, 0, 1);
    shape_gemm_cand<true, 128>(pv, o128, xs, 0, 1, 0, 1);
    shape_gemv_cand<true>(pv, ovv, xs, 0, 1);
    if (!same_codes(rg64, o64) || !same_scale(rg64, o64) || o64.err != 0 ||
        !same_codes(rg128, o128) || !same_scale(rg128, o128) || o128.err != 0 ||
        !same_halves(rv, ovv) || !same_scale(rv, ovv) || ovv.err != 0) {
        st.operand_bad++;
        mark_first(st, g32);
    }

    // Active small_gemm plane carries width-16 codes/scale and must match the
    // stock small_gemm reference on accepted and rejected groups alike.
    build_plane(g_plane, 1, rs.code, bytes, 0, 0);
    xs = g_plane.scale.data();
    Fragment sh0{}, sh1{};
    load_halves_plane(g_plane.code.data(), 0, 0, sh0, sh1);
    RefGroup os{};
    shape_small_cand<true>(sh0, sh1, os, xs, 0, 1, 0, 1);
    if (!same_codes(rs, os) || !same_scale(rs, os) || os.err != 0) {
        st.operand_bad++;
        mark_first(st, g32);
    }

    // Negative control: feeding the width-8 plane to operand small_gemm must
    // be caught exactly on the rejected groups where the two widths differ,
    // and must not be caught on finite groups.
    build_plane(g_plane, 1, rg64.code, byte64, 0, 0);
    xs = g_plane.scale.data();
    Fragment wh0{}, wh1{};
    load_halves_plane(g_plane.code.data(), 0, 0, wh0, wh1);
    RefGroup wos{};
    shape_small_cand<true>(wh0, wh1, wos, xs, 0, 1, 0, 1);
    const bool wrong_differs = !same_codes(rs, wos) || !same_scale(rs, wos);
    if (small_diff) {
        if (wrong_differs) st.wrong_plane_catches++;
    } else if (wrong_differs) {
        st.wrong_plane_finite_bad++;
    }
}

// ---- producer harness ------------------------------------------------------
const uint8_t *g_payload;
uint16_t *g_out;
uint16_t *g_operand;
uint8_t *g_scale;
const hmrt::DecodeState *g_decode;
const uint64_t *g_guard;
uint32_t *g_err;
bool g_half_peak;

void stock_body() { hmrt::ops::k_dequant_engram(g_payload, g_out, g_decode, 0, g_guard, g_err); }
void cand_body() {
    hmrt::ops::k_dequant_engram_operand(g_payload, g_operand, g_scale, g_decode, 0, g_guard, g_err,
                                        g_half_peak);
}

void run_producer_blocks(const std::vector<unsigned> &blocks, unsigned threads_block,
                         unsigned threads_run, unsigned passes, void (*body)()) {
    g_passes = passes;
    blockDim.x = threads_block;
    for (unsigned r : blocks) {
        blockIdx.x = r;
        for (unsigned pass = 0; pass < g_passes; ++pass) {
            g_pass = pass;
            for (unsigned t = 0; t < threads_run; ++t) {
                g_thread = t;
                g_call = 0;
                threadIdx.x = t;
                body();
            }
        }
    }
}

unsigned producer_passes(bool half_peak) { return half_peak ? 41u : 33u; }

bool group_nonfinite(const uint16_t *g32) {
    for (unsigned j = 0; j < 32; ++j)
        if ((g32[j] & 0x7fffu) >= 0x7f80u) return true;
    return false;
}

bool plane_matches_active(const uint16_t *stock_out, const uint16_t *operand,
                          const uint8_t *scale, unsigned r, unsigned rows, unsigned *bad_why) {
    const auto kernel = hm::operand_kernel(rows);
    const bool half_peak = hm::operand_half_peak(rows);
    unsigned bad = 0;
    for (unsigned z = 0; z < 64; ++z) {
        const uint16_t *g32 = stock_out + size_t(r) * 2048 + z * 32;
        Eight v[4];
        Fragment h0{}, h1{};
        load_strips(g32, v);
        load_halves(g32, h0, h1);
        RefGroup ref{};
        if (half_peak) {
            shape_small_ref(h0, h1, ref, 2);
        } else {
            if (kernel == hm::OperandKernel::gemm128)
                shape_gemm_ref<128>(v, ref, 3);
            else
                shape_gemm_ref<64>(v, ref, 2);
        }
        const uint8_t want_byte = operand_scale_byte(ref.scale);
        if (scale[size_t(r) * 64 + z] != want_byte) bad += 1;
        for (unsigned j = 0; j < 32; ++j) {
            if (operand[size_t(r) * 2048 + z * 32 + j] != ref.code[j]) bad += 1;
        }
        if (kernel == hm::OperandKernel::gemv) {
            RefGroup rv{};
            shape_gemv_ref(v, rv, 2);
            for (unsigned j = 0; j < 32; ++j)
                if (rv.half[j] != half_from_code(operand[size_t(r) * 2048 + z * 32 + j]))
                    bad += 1;
            if (bits(rv.scale) != bits(ref.scale)) bad += 1;
        }
    }
    if (bad && bad_why) *bad_why = bad;
    return bad == 0;
}

void fill_slot(uint8_t *slot, unsigned group, unsigned pattern, std::mt19937 &rng) {
    uint8_t *p = slot;
    uint8_t e8 = 127;
    uint8_t codes[32];
    for (unsigned j = 0; j < 32; ++j) codes[j] = 0x38; // fp8 1.0 with e8m0 127
    switch (pattern % 8) {
    case 0: // finite varied magnitudes and signs
        e8 = 127;
        for (unsigned s = 0; s < 4; ++s)
            for (unsigned j = 0; j < 8; ++j)
                codes[s * 8 + j] = uint8_t(((s == 0 ? 0x38 : s == 1 ? 0x3f : s == 2 ? 0x20 : 0x30) |
                                            ((j & 1) ? 0x80 : 0)));
        break;
    case 1: // NaN in strip 0 beside larger finite 448 in strip 1; half 1 = 1.0
        e8 = 127;
        for (unsigned j = 0; j < 8; ++j) codes[j] = 0x7f;
        for (unsigned j = 8; j < 16; ++j) codes[j] = 0x7e;
        for (unsigned j = 16; j < 32; ++j) codes[j] = 0x38;
        break;
    case 2: // NaN in strip 1 beside finite 448 in strip 0, half 1 = 1.0
        e8 = 127;
        for (unsigned j = 0; j < 8; ++j) codes[j] = 0x7e;
        for (unsigned j = 8; j < 16; ++j) codes[j] = 0x7f;
        for (unsigned j = 16; j < 32; ++j) codes[j] = 0x38;
        break;
    case 3: // NaN strip 0 + Inf strip 1, half 1 finite via e8m0 254
        e8 = 254;
        for (unsigned j = 0; j < 8; ++j) codes[j] = 0x7f;
        for (unsigned j = 8; j < 16; ++j) codes[j] = 0x7e;
        for (unsigned j = 16; j < 32; ++j) codes[j] = 0x08;
        break;
    case 4: // overflow Inf all strips
        e8 = 254;
        for (unsigned j = 0; j < 32; ++j) codes[j] = uint8_t((j & 1) ? 0xfe : 0x7e);
        break;
    case 5: // e8m0 NaN: all values NaN
        e8 = 255;
        for (unsigned j = 0; j < 32; ++j) codes[j] = 0x38;
        break;
    case 6: // negative NaN + negative Inf + finite half
        e8 = 254;
        for (unsigned j = 0; j < 8; ++j) codes[j] = 0xff;
        for (unsigned j = 8; j < 16; ++j) codes[j] = 0xfe;
        for (unsigned j = 16; j < 32; ++j) codes[j] = 0x88;
        break;
    default: // deterministic random bytes
        e8 = uint8_t(rng());
        for (unsigned j = 0; j < 32; ++j) codes[j] = uint8_t(rng());
        break;
    }
    for (unsigned j = 0; j < 32; ++j) p[group * 32 + j] = codes[j];
    p[256 + group] = e8;
}

void fill_payload_row(std::vector<uint8_t> &payload, unsigned r, bool finite_only,
                      uint32_t seed) {
    std::mt19937 rng(seed ^ (r * 2654435761u));
    for (unsigned col = 0; col < 8; ++col) {
        uint8_t *slot = payload.data() + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
        for (unsigned g = 0; g < 8; ++g)
            fill_slot(slot, g, finite_only ? 0 : ((r + col + g) % 8), rng);
    }
}

} // namespace

int main(int argc, char **argv) {
    unsigned seed = argc > 1 ? unsigned(std::atoi(argv[1])) : 4u;
    std::printf("D107 D05 host differential, seed %u, stage depth %u\n", seed, kStage);
    unsigned long failures = 0;

    // S0: scale-byte round trip over every 16-bit BF16 magnitude and range.
    {
        unsigned long bad = 0, out_of_range = 0;
        for (unsigned v = 0; v < 65536; ++v) {
            float sx = activation_scale(fmaxf(1.e-4f, expand(uint16_t(v))));
            uint8_t b = operand_scale_byte(sx);
            if (bits(operand_scale_value(b)) != bits(sx)) bad++;
            if (b < 105 || b > 247) out_of_range++;
        }
        if (operand_floor_byte() != 105) bad++;
        std::printf("S0 scale-byte round-trip: bad %lu out-of-range %lu floor %u\n", bad,
                    out_of_range, unsigned(operand_floor_byte()));
        failures += bad + out_of_range;
    }

    // S1: producer kernel and launcher mode across every dispatch transition.
    {
        const unsigned transitions[] = {1, 2, 3, 15, 16, 17, 18, 31, 32, 33, 34,
                                        63, 64, 65, 66, 127, 128, 255, 256};
        unsigned long bad = 0, checked_groups = 0, invalid_groups = 0, finite_groups = 0;
        unsigned long finite_reject_bad = 0, invalid_reject_bad = 0;
        for (unsigned rows : transitions) {
            const bool half_peak = hm::operand_half_peak(rows);
            const unsigned passes = producer_passes(half_peak);
            for (unsigned ri = 0; ri < (rows == 1 ? 1u : 2u); ++ri) {
                const unsigned r = ri ? rows - 1 : 0;
                std::vector<uint8_t> payload(size_t(rows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES, 0);
                fill_payload_row(payload, r, false, seed + rows * 17u);
                std::vector<uint16_t> out(size_t(rows) * 2048, 0);
                std::vector<uint16_t> operand(size_t(rows) * 2048, 0xbeef);
                std::vector<uint8_t> scale(size_t(rows) * 64, 0x5a);
                g_payload = payload.data();
                g_out = out.data();
                g_operand = operand.data();
                g_scale = scale.data();
                g_decode = nullptr;
                g_guard = nullptr;
                uint32_t err_stock = 0, err_cand = 0;
                g_err = &err_stock;
                run_producer_blocks({r}, 256, 256, 1, stock_body);
                g_err = &err_cand;
                g_half_peak = half_peak;
                run_producer_blocks({r}, 256, 256, passes, cand_body);
                bool want_reject = false;
                for (unsigned z = 0; z < 64; ++z) {
                    const uint16_t *g32 = out.data() + size_t(r) * 2048 + z * 32;
                    checked_groups++;
                    if (group_nonfinite(g32)) { invalid_groups++; want_reject = true; }
                    else finite_groups++;
                }
                if (err_stock != 0) bad++;
                if ((err_cand != 0) != want_reject) bad++;
                if (want_reject && err_cand != uint32_t(HM_NONFINITE)) invalid_reject_bad++;
                if (!want_reject && err_cand != 0) finite_reject_bad++;
                unsigned why = 0;
                if (!plane_matches_active(out.data(), operand.data(), scale.data(), r, rows, &why))
                    bad += why;
            }
        }
        // Finite-only control must never reject and must match both widths.
        for (unsigned rows : {1u, 2u, 17u, 32u, 33u, 64u, 65u, 256u}) {
            std::vector<uint8_t> payload(size_t(rows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES, 0);
            fill_payload_row(payload, rows - 1, true, seed + 999u + rows);
            unsigned r = rows - 1;
            std::vector<uint16_t> out(size_t(rows) * 2048, 0);
            std::vector<uint16_t> operand(size_t(rows) * 2048, 0);
            std::vector<uint8_t> scale(size_t(rows) * 64, 0);
            g_payload = payload.data();
            g_out = out.data();
            g_operand = operand.data();
            g_scale = scale.data();
            g_decode = nullptr;
            g_guard = nullptr;
            uint32_t err_stock = 0, err_cand = 0;
            g_err = &err_stock;
            run_producer_blocks({r}, 256, 256, 1, stock_body);
            g_err = &err_cand;
            g_half_peak = hm::operand_half_peak(rows);
            run_producer_blocks({r}, 256, 256, producer_passes(g_half_peak), cand_body);
            if (err_stock || err_cand) finite_reject_bad++;
            if (!plane_matches_active(out.data(), operand.data(), scale.data(), r, rows, nullptr))
                bad++;
        }
        // Negative controls: wrong peak width must be caught on invalid groups
        // and must still match on finite-only groups. The small_gemm rows with
        // half_peak=false reproduce the pre-fix width-8 producer on the rows
        // whose active dispatch is width-16.
        unsigned long old_small_caught = 0, old_small_finite_miss = 0;
        unsigned long flipped_gemm_caught = 0, flipped_gemm_finite_miss = 0;
        for (unsigned rows : {2u, 17u, 32u, 33u, 64u, 65u}) {
            unsigned r = rows - 1;
            const bool active_half = hm::operand_half_peak(rows);
            for (bool finite_only : {false, true}) {
                std::vector<uint8_t> payload(size_t(rows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES, 0);
                fill_payload_row(payload, r, finite_only, seed + 3000u + rows);
                std::vector<uint16_t> out(size_t(rows) * 2048, 0);
                std::vector<uint16_t> operand(size_t(rows) * 2048, 0);
                std::vector<uint8_t> scale(size_t(rows) * 64, 0);
                g_payload = payload.data();
                g_out = out.data();
                g_operand = operand.data();
                g_scale = scale.data();
                g_decode = nullptr;
                g_guard = nullptr;
                uint32_t err = 0;
                g_err = &err;
                run_producer_blocks({r}, 256, 256, 1, stock_body);
                bool wrong_half = !active_half;
                std::fill(operand.begin(), operand.end(), 0xbeef);
                std::fill(scale.begin(), scale.end(), 0x5a);
                g_err = &err;
                g_half_peak = wrong_half;
                run_producer_blocks({r}, 256, 256, producer_passes(wrong_half), cand_body);
                bool matches = plane_matches_active(out.data(), operand.data(), scale.data(), r,
                                                     rows, nullptr);
                if (active_half) {
                    if (!finite_only && !matches) old_small_caught++;
                    if (finite_only && !matches) old_small_finite_miss++;
                } else {
                    if (!finite_only && !matches) flipped_gemm_caught++;
                    if (finite_only && !matches) flipped_gemm_finite_miss++;
                }
            }
        }
        std::printf("S1 producer transitions: groups %lu invalid %lu finite %lu bad %lu "
                    "finite-reject-bad %lu invalid-suffix-bad %lu\n",
                    checked_groups, invalid_groups, finite_groups, bad, finite_reject_bad,
                    invalid_reject_bad);
        std::printf("S1 wrong-width controls: old-small invalid caught %lu finite mismatches %lu; "
                    "flipped-gemm invalid caught %lu finite mismatches %lu\n",
                    old_small_caught, old_small_finite_miss, flipped_gemm_caught,
                    flipped_gemm_finite_miss);
        if (finite_reject_bad || invalid_reject_bad) failures += finite_reject_bad + invalid_reject_bad;
        if (!old_small_caught || !flipped_gemm_caught) failures++;
        failures += old_small_finite_miss + flipped_gemm_finite_miss;
        failures += bad;
    }

    // S2: guard invalid, good guard, and block-size fail-fast paths.
    {
        unsigned long bad = 0;
        for (unsigned rows : {2u, 33u}) {
            unsigned r = rows - 1;
            std::vector<uint8_t> payload(size_t(rows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES, 0);
            fill_payload_row(payload, r, false, seed + 700u + rows);
            std::vector<uint16_t> out(size_t(rows) * 2048, 0xbeef);
            std::vector<uint16_t> direct_operand(size_t(rows) * 2048, 0);
            std::vector<uint8_t> direct_scale(size_t(rows) * 64, 0);
            std::vector<uint16_t> operand(size_t(rows) * 2048, 0xbeef);
            std::vector<uint8_t> scale(size_t(rows) * 64, 0x5a);
            hmrt::DecodeState ds{};
            ds.engram[0] = payload.data();
            uint64_t bad_guard = 0, good_guard = 1;
            const bool half_peak = hm::operand_half_peak(rows);
            // Direct payload path for the good-guard comparison.
            g_payload = payload.data();
            g_out = out.data();
            g_operand = direct_operand.data();
            g_scale = direct_scale.data();
            g_decode = nullptr;
            g_guard = nullptr;
            uint32_t err_direct = 0;
            g_err = &err_direct;
            g_half_peak = half_peak;
            run_producer_blocks({r}, 256, 256, producer_passes(half_peak), cand_body);
            // Guard invalid path: reject, zero codes, floor scale.
            g_payload = nullptr;
            g_operand = operand.data();
            g_scale = scale.data();
            g_decode = &ds;
            g_guard = &bad_guard;
            uint32_t err_guard = 0;
            g_err = &err_guard;
            run_producer_blocks({r}, 256, 256, producer_passes(half_peak), cand_body);
            if (!err_guard) bad++;
            for (unsigned i = 0; i < 2048; ++i)
                if (operand[size_t(r) * 2048 + i] != 0) { bad++; break; }
            for (unsigned i = 0; i < 64; ++i)
                if (scale[size_t(r) * 64 + i] != operand_floor_byte()) { bad++; break; }
            // Stock producer on invalid guard writes zero rows.
            uint32_t err_stock = 0;
            g_err = &err_stock;
            run_producer_blocks({r}, 256, 256, 1, stock_body);
            for (unsigned i = 0; i < 2048; ++i)
                if (out[size_t(r) * 2048 + i] != 0) { bad++; break; }
            if (err_stock != uint32_t(HM_NONFINITE)) bad++;
            // Good guard follows decode->engram and reproduces direct payload.
            std::vector<uint16_t> operand_good(size_t(rows) * 2048, 0);
            std::vector<uint8_t> scale_good(size_t(rows) * 64, 0);
            g_operand = operand_good.data();
            g_scale = scale_good.data();
            g_guard = &good_guard;
            uint32_t err_good = 0;
            g_err = &err_good;
            run_producer_blocks({r}, 256, 256, producer_passes(half_peak), cand_body);
            if (err_good != err_direct) bad++;
            for (unsigned i = 0; i < 2048; ++i)
                if (operand_good[size_t(r) * 2048 + i] != direct_operand[size_t(r) * 2048 + i])
                    bad++;
            for (unsigned i = 0; i < 64; ++i)
                if (scale_good[size_t(r) * 64 + i] != direct_scale[size_t(r) * 64 + i]) bad++;
            // Block-size guard must reject and write nothing.
            std::fill(operand.begin(), operand.end(), 0x5a5a);
            std::fill(scale.begin(), scale.end(), 0xa5);
            g_operand = operand.data();
            g_scale = scale.data();
            g_decode = nullptr;
            g_guard = nullptr;
            uint32_t err_dim = 0;
            g_err = &err_dim;
            run_producer_blocks({r}, 128, 128, 1, cand_body);
            if (!err_dim) bad++;
            for (auto v : operand)
                if (v != 0x5a5a) { bad++; break; }
            for (auto b : scale)
                if (b != 0xa5) { bad++; break; }
        }
        std::printf("S2 guard/block paths: violations %lu\n", bad);
        failures += bad;
    }

    // S3: exhaustive strip-class and invalid-code conversion coverage.
    {
        Stats st;
        const uint16_t mags[] = {0x0000, 0x0001, 0x007f, 0x0080, 0x3880, 0x3c00,
                                 0x4000, 0x7f7f, 0x7f80, 0x7f81, 0x7fc0, 0x7fff};
        constexpr unsigned kMags = sizeof(mags) / sizeof(mags[0]);
        unsigned long configs = 0;
        uint16_t g[32];
        for (unsigned a = 0; a < kMags; ++a)
            for (unsigned b = 0; b < kMags; ++b)
                for (unsigned c = 0; c < kMags; ++c)
                    for (unsigned d = 0; d < kMags; ++d) {
                        const uint16_t m[4] = {mags[a], mags[b], mags[c], mags[d]};
                        for (unsigned j = 0; j < 32; ++j) {
                            unsigned s = j / 8;
                            uint16_t sign = ((j + s) & 1) ? 0x8000u : 0u;
                            g[j] = uint16_t(m[s] | sign);
                        }
                        check_group(g, st);
                        configs++;
                    }
        std::printf("S3a strip-class cartesian: configs %lu groups %lu bad shape %lu stock %lu "
                    "operand %lu scale %lu finite %lu invalid %lu nan-split %lu "
                    "wrong-plane catches %lu finite-wrong %lu\n",
                    configs, st.groups, st.shape_bad, st.stock_bad, st.operand_bad, st.scale_bad,
                    st.finite, st.invalid, st.nan_split, st.wrong_plane_catches,
                    st.wrong_plane_finite_bad);
        // Exhaustive invalid BF16 codes at every one of 32 positions, with
        // finite-only and mixed NaN/Inf/finite fillers whose strip maxima
        // differ across the two halves.
        Stats si;
        const uint16_t finite_fill[4] = {0x3c00, 0x4000, 0x4200, 0x4400};
        for (unsigned fk = 0; fk < 2; ++fk)
            for (unsigned sign = 0; sign < 2; ++sign)
                for (unsigned mag = 0x7f80; mag <= 0x7fff; ++mag)
                    for (unsigned pos = 0; pos < 32; ++pos) {
                        for (unsigned j = 0; j < 32; ++j) {
                            unsigned s = j / 8, k = j % 8;
                            uint16_t v;
                            if (fk == 0) {
                                v = finite_fill[k % 4];
                            } else if (s == 0) {
                                v = k % 4 == 0 ? 0x7fc0 : k % 4 == 1 ? 0x7f80
                                  : k % 4 == 2 ? 0x3c00 : 0x4000;
                            } else if (s == 1) {
                                v = k == 0 ? 0x7f7f : 0x3c00;
                            } else {
                                v = 0x3c00;
                            }
                            g[j] = uint16_t(v | ((j & 8) ? 0x8000u : 0u));
                        }
                        g[pos] = uint16_t(mag | (sign ? 0x8000u : 0u));
                        check_group(g, si);
                    }
        std::printf("S3b invalid positions: groups %lu invalid %lu bad shape %lu stock %lu "
                    "operand %lu scale %lu nan-split %lu wrong-plane catches %lu finite-wrong %lu\n",
                    si.groups, si.invalid, si.shape_bad, si.stock_bad, si.operand_bad, si.scale_bad,
                    si.nan_split, si.wrong_plane_catches, si.wrong_plane_finite_bad);
        // Random finite and invalid groups with special injection.
        Stats sr;
        std::mt19937 rng(seed ^ 0x5eedu);
        const uint16_t special[] = {0x0000, 0x8000, 0x0001, 0x007f, 0x3c00, 0xbc00,
                                    0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7f81, 0xffc0, 0x7fff};
        for (unsigned rep = 0; rep < 20000; ++rep) {
            for (unsigned j = 0; j < 32; ++j) {
                unsigned kind = rep % 4;
                if (kind == 0) g[j] = uint16_t(rng());
                else if (kind == 1) g[j] = special[rng() % std::size(special)];
                else if (kind == 2) {
                    unsigned s = j / 8;
                    g[j] = uint16_t((s == 0 ? 0x7fc0 : s == 1 ? 0x7f80 : s == 2 ? 0x3c00 : 0x4000) |
                                    ((j & 1) ? 0x8000u : 0u));
                } else g[j] = uint16_t(0x3800u + (rng() % 0x800u));
            }
            if (rep % 3 == 0) g[rng() % 32] = special[rng() % std::size(special)];
            check_group(g, sr);
        }
        std::printf("S3c random+special: groups %lu invalid %lu bad shape %lu stock %lu operand %lu "
                    "scale %lu nan-split %lu wrong-plane catches %lu finite-wrong %lu\n",
                    sr.groups, sr.invalid, sr.shape_bad, sr.stock_bad, sr.operand_bad, sr.scale_bad,
                    sr.nan_split, sr.wrong_plane_catches, sr.wrong_plane_finite_bad);
        // Exhaustive 16-bit BF16 singleton sweep with both signs.
        Stats ss;
        for (unsigned v = 0; v < 65536; ++v) {
            for (unsigned j = 0; j < 32; ++j)
                g[j] = uint16_t(v ^ ((j & 1) ? 0x8000u : 0u));
            check_group(g, ss);
        }
        std::printf("S3d all-BF16 singleton sweep: groups %lu invalid %lu bad shape %lu stock %lu "
                    "operand %lu scale %lu nan-split %lu wrong-plane catches %lu finite-wrong %lu\n",
                    ss.groups, ss.invalid, ss.shape_bad, ss.stock_bad, ss.operand_bad, ss.scale_bad,
                    ss.nan_split, ss.wrong_plane_catches, ss.wrong_plane_finite_bad);
        failures += st.shape_bad + st.stock_bad + st.operand_bad + st.scale_bad +
                    si.shape_bad + si.stock_bad + si.operand_bad + si.scale_bad +
                    sr.shape_bad + sr.stock_bad + sr.operand_bad + sr.scale_bad +
                    ss.shape_bad + ss.stock_bad + ss.operand_bad + ss.scale_bad;
        if (!st.nan_split || !st.wrong_plane_catches) failures++;
        if (st.wrong_plane_finite_bad || si.wrong_plane_finite_bad || sr.wrong_plane_finite_bad ||
            ss.wrong_plane_finite_bad)
            failures++;
        if (st.finite == 0 || st.invalid == 0) failures++;
        // Deterministic witnesses: accepted finite equality and rejected
        // mixed NaN/finite split between the two stock peak widths.
        {
            uint16_t fin[32], mixed[32];
            for (unsigned j = 0; j < 32; ++j) {
                fin[j] = uint16_t(j < 16 ? 0x3c00 : 0x4000);
                mixed[j] = uint16_t(j < 8 ? 0x7fc0 : j < 16 ? 0x7f7f : 0x3c00);
            }
            Eight fv[4], mv[4];
            Fragment fh0{}, fh1{}, mh0{}, mh1{};
            load_strips(fin, fv);
            load_halves(fin, fh0, fh1);
            load_strips(mixed, mv);
            load_halves(mixed, mh0, mh1);
            RefGroup f8{}, f16{}, m8{}, m16{};
            shape_gemm_ref<64>(fv, f8, 2);
            shape_small_ref(fh0, fh1, f16, 2);
            shape_gemm_ref<64>(mv, m8, 2);
            shape_small_ref(mh0, mh1, m16, 2);
            int first_diff = -1;
            for (unsigned j = 0; j < 32 && first_diff < 0; ++j)
                if (m8.code[j] != m16.code[j]) first_diff = int(j);
            std::printf("S3 witness: finite widths equal=%s; mixed width8 byte %u width16 byte %u "
                        "first-code-diff %d rejects %u/%u\n",
                        (bits(f8.scale) == bits(f16.scale) && same_codes(f8, f16)) ? "YES" : "NO",
                        unsigned(operand_scale_byte(m8.scale)),
                        unsigned(operand_scale_byte(m16.scale)), first_diff,
                        unsigned(m8.err), unsigned(m16.err));
            if (bits(f8.scale) != bits(f16.scale) || !same_codes(f8, f16)) failures++;
            if (bits(m8.scale) == bits(m16.scale) || first_diff < 0) failures++;
            if (!m8.err || !m16.err || m8.err != uint32_t(HM_NONFINITE) ||
                m16.err != uint32_t(HM_NONFINITE)) failures++;
        }
    }

    // S4: dispatch predicate and chunk walk across every row count.
    {
        unsigned long bad = 0;
        unsigned seen[5] = {0, 0, 0, 0, 0};
        for (unsigned rows = 1; rows <= 256; ++rows) {
            StockRules r = stock_rules(rows, operand_n, operand_k / 32);
            unsigned want;
            if (rows == 1) want = r.lanes == 32 ? 0 : 99;
            else if (r.cols == 16) want = r.waves == 8 ? (r.bands == 1 ? 1 : 2) : 99;
            else if (r.cols == 64) want = 3;
            else want = 4;
            auto k = operand_kernel(rows);
            unsigned got = k == OperandKernel::gemv ? 0 : k == OperandKernel::small1 ? 1
                         : k == OperandKernel::small2 ? 2 : k == OperandKernel::gemm64 ? 3 : 4;
            bool want_half = got == 1 || got == 2;
            if (got != want || operand_half_peak(rows) != want_half) bad++;
            else seen[got]++;
            if (rows == 1 || rows == 2 || rows == 16 || rows == 17 || rows == 32 ||
                rows == 33 || rows == 64 || rows == 65 || rows == 256) {
                if (hm::operand_half_peak(rows) != (rows >= 2 && rows <= 32)) bad++;
            }
        }
        for (unsigned i = 0; i < 5; ++i)
            if (!seen[i]) bad++;
        unsigned long chunks = 0, operand_chunks = 0, skipped = 0;
        unsigned max_m = 0, min_m = 0xffffffffu;
        for (unsigned rows : {1u, 2u, 3u, 17u, 33u, 64u, 65u, 100u, 255u, 256u, 257u,
                              511u, 512u, 513u, 515u, 1024u, 4096u})
            for (unsigned original : {rows, 4096u, 515u, 3u})
                for (unsigned offset : {0u, 7u, 255u}) {
                    if (offset >= original || rows > original - offset) { skipped++; continue; }
                    Walk w = walk_chunks(rows, original, offset);
                    if (w.bad) bad++;
                    chunks += w.chunks;
                    operand_chunks += w.operand_chunks;
                    max_m = std::max(max_m, w.max_m);
                    min_m = std::min(min_m, w.min_m);
                }
        for (unsigned rows = 1; rows <= 256; ++rows) {
            Walk w = walk_chunks(rows, rows, 0);
            if (w.operand_chunks != 1 || w.max_m != rows) bad++;
            if (hm::operand_half_peak(rows) != (rows >= 2 && rows <= 32)) bad++;
        }
        if (max_m > 256 || min_m < 1) bad++;
        std::printf("S4 dispatch/chunks: rows 256  mismatches %lu  kernels %u/%u/%u/%u/%u  "
                    "chunks %lu operand %lu m %u..%u skipped %lu\n",
                    bad, seen[0], seen[1], seen[2], seen[3], seen[4], chunks, operand_chunks,
                    min_m, max_m, skipped);
        failures += bad;
    }

    // S5: entry guard and live pointer alignment.
    {
        uint32_t err_word = 0;
        hm_context c{nullptr, &err_word};
        alignas(16) static uint16_t plane[16];
        alignas(16) static float y[16];
        alignas(16) static uint8_t wdata[16];
        alignas(16) static uint8_t wscales[16];
        hm_weights w{wdata, wscales};
        unsigned long bad = 0;
        if (cand_guard(c, plane, wscales, w, y, 1) != HM_OK) bad++;
        if (cand_guard(c, plane, wscales, w, y, 256) != HM_OK) bad++;
        if (cand_guard(c, plane, wscales, w, y, 0) != HM_INVALID_ARGUMENT) bad++;
        if (cand_guard(c, plane, wscales, w, y, 257) != HM_INVALID_ARGUMENT) bad++;
        if (cand_guard(c, nullptr, wscales, w, y, 8) != HM_INVALID_ARGUMENT) bad++;
        if (cand_guard(c, plane, nullptr, w, y, 8) != HM_INVALID_ARGUMENT) bad++;
        if (cand_guard(c, plane + 1, wscales, w, y, 8) != HM_INVALID_ARGUMENT) bad++;
        float *y_unaligned = reinterpret_cast<float *>(reinterpret_cast<char *>(y) + 1);
        if (cand_guard(c, plane, wscales, w, y_unaligned, 8) != HM_INVALID_ARGUMENT) bad++;
        hm_weights bad_w{wdata, nullptr};
        if (cand_guard(c, plane, wscales, bad_w, y, 8) != HM_INVALID_ARGUMENT) bad++;
        hm_context bad_c{nullptr, nullptr};
        if (cand_guard(bad_c, plane, wscales, w, y, 8) != HM_INVALID_ARGUMENT) bad++;
        std::printf("S5 entry guard/alignment: violations %lu\n", bad);
        failures += bad;
    }

    // S6: masked scale reads for gemm and small_gemm over a distinct-byte plane,
    // including index negative controls.
    {
        unsigned long bad = 0, cases = 0, live_cases = 0;
        const unsigned plane_rows = 70;
        std::vector<uint8_t> plane(size_t(plane_rows) * 64 + 64, 0x00);
        for (unsigned i = 0; i < plane_rows * 64; ++i)
            plane[i] = operand_scale_byte(
                activation_scale(fmaxf(1.e-4f, ldexpf(1.f, int(i % 120) - 10))));
        const float floor_value = operand_scale_value(operand_floor_byte());
        if (bits(floor_value) == bits(operand_scale_value(plane[0]))) bad++;
        std::vector<uint8_t> mutated;
        for (unsigned mut : {unsigned(0), unsigned(1), unsigned(2)}) {
            const std::vector<uint8_t> &expect = plane;
            const uint8_t *xs = plane.data();
            if (mut != 0) {
                mutated.assign(plane.size(), 0);
                if (mut == 1) {
                    for (unsigned r = 0; r < plane_rows; ++r)
                        for (unsigned z = 0; z < 64; ++z)
                            mutated[size_t(r) * 64 + z] = plane[size_t(r) * 63 + z];
                } else {
                    for (size_t i = 0; i < mutated.size(); ++i)
                        mutated[i] = plane[(i + 64) % plane.size()];
                }
                xs = mutated.data();
            }
            unsigned long mut_bad = 0;
            for (unsigned m : {1u, 17u, 64u, 65u})
                for (unsigned row : {0u, 1u, 3u})
                    for (unsigned r : {0u, 1u, 2u, 63u})
                        for (unsigned z : {0u, 7u, 63u})
                            for (unsigned phase = 0; phase < 2; ++phase)
                                for (unsigned b = 0; b < 2; ++b) {
                                    uint16_t g[32];
                                    for (unsigned j = 0; j < 32; ++j) g[j] = 0x3c00;
                                    Eight v[4];
                                    load_strips(g, v);
                                    ATile a[2]{};
                                    uint32_t err = 0;
                                    Eight strips[4] = {v[0], v[1], v[2], v[3]};
                                    for (unsigned t = 0; t < 4; ++t) {
                                        g_thread = t;
                                        g_call = 0;
                                        g_pass = 1;
                                        cand_gemm<true, false, 64, const uint8_t *>(
                                            strips[t], a, b, r, t, &err, xs, row, m, 1, 64, z,
                                            phase);
                                    }
                                    if (mut == 0) {
                                        cases++;
                                        if (row + r < m && z + phase + b < 64) live_cases++;
                                    }
                                    bool live = row + r < m && z + phase + b < 64;
                                    float want = live ? operand_scale_value(
                                        expect[size_t(row + r) * 64 + z + phase + b])
                                        : floor_value;
                                    if (bits(a[b].scale[r]) != bits(want)) mut_bad++;
                                }
            if (mut == 0) bad += mut_bad;
            else {
                std::printf("S6 index control %u mismatches %lu (must be > 0)\n", mut, mut_bad);
                if (!mut_bad) bad++;
            }
        }
        // small_gemm lane-row masked scale reads with the same controls.
        const unsigned srows = 40;
        std::vector<uint8_t> splane(size_t(srows) * 64 + 64, 0);
        for (unsigned i = 0; i < srows * 64; ++i)
            splane[i] = operand_scale_byte(
                activation_scale(fmaxf(1.e-4f, ldexpf(1.f, int(i % 120) - 10))));
        unsigned long sbad = 0, scases = 0, slive = 0;
        for (unsigned mut : {unsigned(0), unsigned(1), unsigned(2)}) {
            const std::vector<uint8_t> &expect = splane;
            const uint8_t *xs = splane.data();
            if (mut != 0) {
                mutated.assign(splane.size(), 0);
                if (mut == 1) {
                    for (unsigned r = 0; r < srows; ++r)
                        for (unsigned z = 0; z < 64; ++z)
                            mutated[size_t(r) * 64 + z] = splane[size_t(r) * 63 + z];
                } else {
                    for (size_t i = 0; i < mutated.size(); ++i)
                        mutated[i] = splane[(i + 64) % splane.size()];
                }
                xs = mutated.data();
            }
            unsigned long mut_bad = 0;
            for (unsigned m : {1u, 17u, 32u, 40u})
                for (unsigned row : {0u, 1u, 3u})
                    for (unsigned b : {0u, 1u})
                        for (unsigned lane = 0; lane < 16; ++lane)
                            for (unsigned z : {0u, 63u}) {
                                Fragment a{};
                                for (unsigned j = 0; j < 16; ++j) a[j] = 0x3c00;
                                uint32_t err = 0;
                                float sx = 0;
                                g_thread = 0;
                                g_call = 0;
                                g_pass = 1;
                                cand_small<const uint8_t *>(a, &err, &sx, xs, row, b, lane, m, 1,
                                                            64, z);
                                unsigned lane_row = row + b * 16 + lane;
                                bool live = lane_row < m;
                                if (mut == 0) {
                                    scases++;
                                    if (live) slive++;
                                }
                                float want = live
                                    ? operand_scale_value(
                                          expect[size_t(lane_row) * 64 + z])
                                    : floor_value;
                                if (bits(sx) != bits(want)) mut_bad++;
                            }
            if (mut == 0) sbad += mut_bad;
            else {
                std::printf("S9 index control %u mismatches %lu (must be > 0)\n", mut, mut_bad);
                if (!mut_bad) sbad++;
            }
        }
        std::printf("S6 masked reads: gemm cases %lu live %lu violations %lu; "
                    "small cases %lu live %lu violations %lu\n",
                    cases, live_cases, bad, scases, slive, sbad);
        failures += bad + sbad;
    }

    // S7: plane content mutations must be caught by operand consumers and must
    // never change stock branches.
    {
        unsigned undetected = 0;
        uint16_t g[32];
        for (unsigned j = 0; j < 32; ++j) g[j] = uint16_t(0x3c00u + (j % 4) * 0x100u);
        Eight v[4];
        Fragment h0{}, h1{};
        load_strips(g, v);
        load_halves(g, h0, h1);
        RefGroup rg64{}, rs{}, rv{}, c64{}, cs{}, cv{};
        shape_gemm_ref<64>(v, rg64, 2);
        shape_small_ref(h0, h1, rs, 2);
        shape_gemv_ref(v, rv, 2);
        const uint8_t good_byte = operand_scale_byte(rg64.scale);
        struct Mut {
            const char *name;
            bool byte_up, byte_down, unrounded, alias;
        } muts[] = {
            {"none", false, false, false, false},
            {"scale-byte-plus-one", true, false, false, false},
            {"scale-byte-minus-one", false, true, false, false},
            {"unrounded-code", false, false, true, false},
            {"next-group-alias", false, false, false, true},
        };
        for (const auto &m : muts) {
            Plane p{};
            p.code.assign(2 * 2048, 0);
            p.scale.assign(2 * 64, 0);
            for (unsigned j = 0; j < 32; ++j)
                p.code[size_t(0) * 2048 + j] = m.unrounded ? g[j] : rg64.code[j];
            uint8_t sb = good_byte;
            if (m.byte_up) sb = uint8_t(sb + 1);
            if (m.byte_down) sb = uint8_t(sb - 1);
            if (m.alias) {
                p.scale[0] = 0;
                p.scale[64] = good_byte;
            } else {
                p.scale[0] = sb;
            }
            const uint8_t *xs = p.scale.data();
            Eight pv[4];
            load_strips_plane(p.code.data(), 0, 0, pv);
            RefGroup o64{}, o128{}, ovv{};
            shape_gemm_cand<true, 64>(pv, o64, xs, 0, 1, 0, 1);
            shape_gemm_cand<true, 128>(pv, o128, xs, 0, 1, 0, 1);
            shape_gemv_cand<true>(pv, ovv, xs, 0, 1);
            Fragment ph0{}, ph1{};
            load_halves_plane(p.code.data(), 0, 0, ph0, ph1);
            RefGroup os{};
            shape_small_cand<true>(ph0, ph1, os, xs, 0, 1, 0, 1);
            bool detected = !same_codes(rg64, o64) || !same_scale(rg64, o64) ||
                            !same_codes(rg64, o128) || !same_scale(rg64, o128) ||
                            !same_halves(rv, ovv) || !same_scale(rv, ovv) ||
                            !same_codes(rs, os) || !same_scale(rs, os);
            // Stock branches must stay insensitive to the plane contents.
            shape_gemm_cand<false, 64>(v, c64, nullptr, 0, 1, 0, 2);
            shape_small_cand<false>(h0, h1, cs, nullptr, 0, 1, 0, 2);
            shape_gemv_cand<false>(v, cv, nullptr, 0, 2);
            bool stock_ok = same_codes(rg64, c64) && same_scale(rg64, c64) &&
                            same_codes(rs, cs) && same_scale(rs, cs) &&
                            same_halves(rv, cv) && same_scale(rv, cv);
            bool should_detect = m.byte_up || m.byte_down || m.unrounded || m.alias;
            std::printf("S7 mutant %-22s detected=%s stock_ok=%s\n", m.name,
                        detected ? "YES" : "NO", stock_ok ? "YES" : "NO");
            if (detected != should_detect) undetected++;
            if (!stock_ok) undetected++;
        }
        failures += undetected;
    }

    std::printf("TOTAL failures %lu\n", failures);
    return failures ? 1 : 0;
}
