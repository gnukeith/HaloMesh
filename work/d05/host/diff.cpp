#include "shim.hpp"
#include <random>
#include <vector>

uint32_t g_stage[kStage][256];
unsigned g_call, g_pass, g_passes, g_thread;
Dim3 blockIdx, threadIdx, blockDim;

namespace {
using namespace hm;

constexpr uint32_t kEngramChunkRows = 256;   // runtime_internal.hpp:235

// ---- tile the gemm strip stages into --------------------------------------
// Host model of linear.hip Tile<64>: the conversion writes a[b].scale[r] and
// stages the strip with put_strip(r, q, v). Nothing under test reads the tile
// back, so strip_row()'s LDS permutation is not modelled; only the scale slot
// and the store are exercised.
struct ATile {
    float scale[64];
    struct Data {
        Eight strip[4][64];
        void put_strip(unsigned r, unsigned j, Eight v) { strip[j][r] = v; }
    } data;
};

// ---- reference shapes: verbatim reference-v8 text --------------------------
template <bool EightBit, bool packed, unsigned Cols>
void ref_gemm(Eight &v, ATile *a, unsigned b, unsigned r, unsigned q, uint32_t *err) {
#include "v8_gemm.inc"
}
void ref_small(Fragment &a, uint32_t *err, float *sx_out) {
#include "v8_small.inc"
    if (sx_out) *sx_out = sx;
}

// ---- candidate shapes: verbatim patched text -------------------------------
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

// ---- candidate entry guard: verbatim patched text --------------------------
hm_status_t cand_guard(hm_context c, const void *operand, const uint8_t *scale, hm_weights w,
                       float *y, uint32_t rows) {
#include "cand_guard.inc"
    return HM_OK;   // harness scaffolding: the guard text only returns on failure
}

// ---- candidate chunk walk: verbatim patched text ---------------------------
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

// ---- one group's result ---------------------------------------------------
struct RefGroup {
    uint16_t code[32];  // rounded operand codes, WMMA shapes
    uint16_t half[32];  // FP16 operand codes, gemv shape
    float scale;
    uint32_t err;
};

void load_strips(const uint16_t *g32, Eight v[4]) {
    for (unsigned s = 0; s < 4; ++s)
        for (unsigned j = 0; j < 8; ++j) v[s][j] = g32[s * 8 + j];
}
void load_strips_at(const uint16_t *code, unsigned row, unsigned z, Eight v[4]) {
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
bool has_nan(const uint16_t *g32) {
    for (unsigned j = 0; j < 32; ++j)
        if ((g32[j] & 0x7fffu) > 0x7f80u) return true;
    return false;
}

// gemv: four lanes of a quad convert the four strips of one group.
template <bool Operand> void shape_gemv(const Eight v[4], RefGroup &o, const uint8_t *xs,
                                        unsigned start) {
    Group a[1]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < g_passes; ++pass) {
        g_pass = pass;
        for (unsigned t = 0; t < 4; ++t) {
            g_thread = t;
            g_call = 0;
            if constexpr (Operand) cand_gemv<const uint8_t *>(a, t, v[t], &err, xs, start);
            else cand_gemv<>(a, t, v[t], &err, xs, start);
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
void shape_gemv_ref(const Eight v[4], RefGroup &o) {
    Group a[1]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < g_passes; ++pass) {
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
// small_gemm: lanes 0 and 16 hold the two halves of one 32-value group.
template <bool Operand>
void shape_small(const Fragment &h0, const Fragment &h1, RefGroup &o, const uint8_t *xs,
                 unsigned row, unsigned m, unsigned z) {
    uint32_t err = 0;
    float sx[2] = {0, 0};
    for (unsigned pass = 0; pass < g_passes; ++pass) {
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
void shape_small_ref(const Fragment &h0, const Fragment &h1, RefGroup &o) {
    uint32_t err = 0;
    float sx[2] = {0, 0};
    for (unsigned pass = 0; pass < g_passes; ++pass) {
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
// gemm: four lanes of a quad convert the four strips of one group.
template <bool Operand, unsigned Cols>
void shape_gemm(const Eight v[4], RefGroup &o, const uint8_t *xs, unsigned row, unsigned m,
                unsigned z, unsigned phase, unsigned b) {
    ATile a[2]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < g_passes; ++pass) {
        g_pass = pass;
        for (unsigned t = 0; t < 4; ++t) {
            g_thread = t;
            g_call = 0;
            Eight strip = v[t];
            if constexpr (Operand)
                cand_gemm<true, false, Cols, const uint8_t *>(strip, a, b, 0, t, &err, xs, row, m,
                                                               1, 64, z, phase);
            else
                cand_gemm<true, false, Cols>(strip, a, b, 0, t, &err, xs, row, m, 1, 64, z, phase);
            for (unsigned j = 0; j < 8; ++j) o.code[t * 8 + j] = strip[j];
        }
    }
    for (unsigned j = 0; j < 32; ++j) o.half[j] = 0;
    o.scale = a[b].scale[0];
    o.err = err;
}
template <unsigned Cols> void shape_gemm_ref(const Eight v[4], RefGroup &o) {
    ATile a[2]{};
    uint32_t err = 0;
    for (unsigned pass = 0; pass < g_passes; ++pass) {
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

// ---- operand plane --------------------------------------------------------
// The plane is by definition the stock conversion of the group: the rounded
// codes plus one biased exponent byte. Row 0 holds the group under test, row 1
// a decoy, so a wrong row index or row stride cannot hide.
enum Mut { M_NONE = 0, M_BYTE_UP, M_BYTE_DOWN, M_UNROUNDED, M_ROW_STRIDE, M_GROUP_ALIAS };
const char *mut_name(unsigned m) {
    static const char *n[] = {"none", "scale-byte-plus-one", "scale-byte-minus-one",
                              "operand-not-rounded", "row-stride-63", "next-row-scale"};
    return n[m];
}
struct Plane {
    std::vector<uint16_t> code;
    std::vector<uint8_t> scale;
};
Plane g_plane;
void build_plane(const uint16_t *g32, const RefGroup &ref, const uint16_t *decoy,
                 const RefGroup &dref, unsigned mut) {
    Plane &p = g_plane;
    p.code.assign(2 * 2048, 0);
    p.scale.assign(2 * 64, 0);
    for (unsigned r = 0; r < 2; ++r) {
        const uint16_t *src = r ? decoy : g32;
        const RefGroup &rr = r ? dref : ref;
        for (unsigned z = 0; z < 64; ++z) {
            size_t i = size_t(r) * 64 + z;
            if (mut == M_ROW_STRIDE) i = size_t(r) * 63 + z;
            if (mut == M_GROUP_ALIAS) i = (i + 64) % p.scale.size();
            p.scale[i] = operand_scale_byte(rr.scale);
            for (unsigned j = 0; j < 32; ++j)
                p.code[size_t(r) * 2048 + z * 32 + j] = mut == M_UNROUNDED ? src[j] : rr.code[j];
        }
    }
    if (mut == M_BYTE_UP)
        for (auto &b : p.scale) b = uint8_t(b + 1);
    if (mut == M_BYTE_DOWN)
        for (auto &b : p.scale) b = uint8_t(b - 1);
}

// ---- comparison -----------------------------------------------------------
struct Stats {
    unsigned long groups = 0, shape_bad = 0, stock_bad = 0, operand_bad = 0, scale_bad = 0;
    unsigned long ref_rejects = 0, nan_groups = 0, operand_nan_split = 0;
    unsigned why = 0;
    uint16_t first[32]{};
};
// The operand consumer never rejects: the nonfinite check moved into the
// producer, so its error word must stay clear while the reference rejects.
enum ErrMode { ERR_EQUAL, ERR_ZERO };
bool same(const RefGroup &a, const RefGroup &b, bool codes, ErrMode em, unsigned *why) {
    for (unsigned j = 0; j < 32; ++j) {
        if (codes && a.code[j] != b.code[j]) { *why = 100 + j; return false; }
        if (a.half[j] != b.half[j]) { *why = 200 + j; return false; }
    }
    if (bits(a.scale) != bits(b.scale)) { *why = 300; return false; }
    if (em == ERR_EQUAL ? a.err != b.err : b.err != 0) { *why = 400; return false; }
    return true;
}

void check_group(const uint16_t *g32, const uint16_t *decoy, Stats &st, unsigned mut = M_NONE) {
    Eight v[4];
    Fragment h0{}, h1{};
    load_strips(g32, v);
    load_halves(g32, h0, h1);
    RefGroup rg64{}, rg128{}, rs{}, rv{};
    shape_gemm_ref<64>(v, rg64);
    shape_gemm_ref<128>(v, rg128);
    shape_small_ref(h0, h1, rs);
    shape_gemv_ref(v, rv);
    Eight dv[4];
    Fragment dh0{}, dh1{};
    load_strips(decoy, dv);
    load_halves(decoy, dh0, dh1);
    RefGroup dg64{}, dsmall{}, dgemv{};
    shape_gemm_ref<64>(dv, dg64);
    shape_small_ref(dh0, dh1, dsmall);
    shape_gemv_ref(dv, dgemv);
    st.groups++;
    const bool nan = has_nan(g32);
    if (nan) st.nan_groups++;
    if (rg64.err || rs.err || rv.err) st.ref_rejects++;

    unsigned why = 0;
    // The four stock shapes must agree with each other on every group that
    // holds no NaN. A NaN makes them disagree by construction (see S10), so
    // the cross-shape check is skipped there and each branch is still compared
    // against its own reference below.
    if (rg64.err != rs.err || rg64.err != rv.err) st.shape_bad++;
    if (!nan && (bits(rg64.scale) != bits(rg128.scale) || bits(rg64.scale) != bits(rs.scale) ||
                 bits(rg64.scale) != bits(rv.scale))) {
        st.shape_bad++;
        return;
    }
    if (!nan)
        for (unsigned j = 0; j < 32; ++j)
            if (rg64.code[j] != rg128.code[j] || rg64.code[j] != rs.code[j]) {
                st.shape_bad++;
                return;
            }
    uint8_t byte = operand_scale_byte(rg64.scale);
    if (bits(operand_scale_value(byte)) != bits(rg64.scale) || byte < 105 || byte > 247)
        st.scale_bad++;

    build_plane(g32, rg64, decoy, dg64, mut);
    const uint8_t *xs = g_plane.scale.data();

    // candidate, stock branch: the patch must not change the stock path
    RefGroup c64{}, c128{}, cs{}, cv{};
    shape_gemm<false, 64>(v, c64, xs, 0, 1, 0, 0, 0);
    shape_gemm<false, 128>(v, c128, xs, 0, 1, 0, 0, 0);
    shape_small<false>(h0, h1, cs, xs, 0, 1, 0);
    shape_gemv<false>(v, cv, xs, 0);
    if (!same(rg64, c64, true, ERR_EQUAL, &why) || !same(rg128, c128, true, ERR_EQUAL, &why) ||
        !same(rs, cs, true, ERR_EQUAL, &why) || !same(rv, cv, false, ERR_EQUAL, &why)) {
        if (!st.stock_bad) { st.why = why; for (unsigned j = 0; j < 32; ++j) st.first[j] = g32[j]; }
        st.stock_bad++;
    }

    // candidate, operand branch, reading the plane at row 0 and at row 1
    for (unsigned row = 0; row < 2; ++row) {
        const RefGroup &want_g = row ? dg64 : rg64;
        const RefGroup &want_s = row ? dsmall : rs;
        const RefGroup &want_v = row ? dgemv : rv;
        // small_gemm reads the same plane as gemv and gemm. On a group that
        // holds a NaN beside a larger magnitude inside one 16-value half the two
        // stock consumers disagree (S10); the plane carries the gemv/gemm value,
        // so the operand small_gemm branch is expected to match the gemm
        // reference there and the stock small_gemm reference everywhere else.
        const bool nan_split = has_nan(row ? decoy : g32) &&
                               bits(want_g.scale) != bits(want_s.scale);
        if (nan_split) st.operand_nan_split++;
        Eight ov[4];
        load_strips_at(g_plane.code.data(), row, 0, ov);
        RefGroup o64{}, o128{}, os{}, ovv{};
        shape_gemm<true, 64>(ov, o64, xs, row, 2, 0, 0, 0);
        shape_gemm<true, 128>(ov, o128, xs, row, 2, 0, 0, 0);
        Fragment oh0{}, oh1{};
        for (unsigned j = 0; j < 16; ++j) {
            oh0[j] = short(g_plane.code[size_t(row) * 2048 + j]);
            oh1[j] = short(g_plane.code[size_t(row) * 2048 + 16 + j]);
        }
        shape_small<true>(oh0, oh1, os, xs, row, 2, 0);
        shape_gemv<true>(ov, ovv, xs, row * 64);
        if (!same(want_g, o64, true, ERR_ZERO, &why) || !same(want_g, o128, true, ERR_ZERO, &why) ||
            !same(nan_split ? want_g : want_s, os, true, ERR_ZERO, &why) ||
            !same(want_v, ovv, false, ERR_ZERO, &why)) {
            if (!st.operand_bad) {
                st.why = why;
                for (unsigned j = 0; j < 32; ++j) st.first[j] = g32[j];
            }
            st.operand_bad++;
        }
    }
}

// ---- producer -------------------------------------------------------------
const uint8_t *g_payload;
uint16_t *g_out;
uint16_t *g_operand;
uint8_t *g_scale;
const hmrt::DecodeState *g_decode;
const uint64_t *g_guard;
uint32_t *g_err;

void stock_body() { hmrt::ops::k_dequant_engram(g_payload, g_out, g_decode, 0, g_guard, g_err); }
void cand_body() {
    hmrt::ops::k_dequant_engram_operand(g_payload, g_operand, g_scale, g_decode, 0, g_guard, g_err);
}
void run_producer(unsigned rows, unsigned threads, unsigned passes, void (*body)()) {
    g_passes = passes;
    blockDim.x = threads;
    for (unsigned r = 0; r < rows; ++r) {
        blockIdx.x = r;
        for (unsigned pass = 0; pass < g_passes; ++pass) {
            g_pass = pass;
            for (unsigned t = 0; t < threads; ++t) {
                g_thread = t;
                g_call = 0;
                threadIdx.x = t;
                body();
            }
        }
    }
}

// The scale a zero strip produces in the stock small_gemm path, taken from the
// verbatim stock text, so operand_floor_byte() can be checked against it.
float stock_zero_strip_scale() {
    g_passes = 4;
    float sx[2] = {0, 0};
    for (unsigned pass = 0; pass < g_passes; ++pass) {
        g_pass = pass;
        for (unsigned side = 0; side < 2; ++side) {
            g_thread = side * 16;
            g_call = 0;
            Fragment a{};
            float s = 0;
            uint32_t err = 0;
            cand_small<>(a, &err, &s, nullptr, 0, 0, 0, 1, 1, 64, 0);
            sx[side] = s;
        }
    }
    return sx[0];
}

// A plane laid out with a row stride of 63 instead of 64, or with every index
// shifted by one row. The reader computes the correct index, so it must see a
// different byte.
void mutate_index_plane(const std::vector<uint8_t> &clean, std::vector<uint8_t> &out,
                        unsigned rows, unsigned mut) {
    out.assign(clean.size(), 0);
    if (mut == M_ROW_STRIDE) {
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned z = 0; z < 64; ++z)
                out[size_t(r) * 64 + z] = clean[size_t(r) * 63 + z];
    } else {
        for (size_t i = 0; i < out.size(); ++i) out[i] = clean[(i + 64) % clean.size()];
    }
}

} // namespace

int main(int argc, char **argv) {
    unsigned seed = argc > 1 ? unsigned(std::atoi(argv[1])) : 4u;
    std::printf("D05 host differential, seed %u, stage depth %u\n", seed, kStage);
    unsigned long failures = 0;
    g_passes = 4;

    // S0: the scale byte round-trips and stays reachable over the whole 16-bit
    // activation space.
    {
        unsigned long bad = 0, unreachable = 0;
        for (unsigned v = 0; v < 65536; ++v) {
            float sx = activation_scale(fmaxf(1.e-4f, expand(uint16_t(v))));
            uint8_t b = operand_scale_byte(sx);
            if (bits(operand_scale_value(b)) != bits(sx)) bad++;
            if (b < 105 || b > 247) unreachable++;
        }
        std::printf("S0 scale-byte round-trip failures %lu  unreachable %lu  (65536 values)\n",
                    bad, unreachable);
        failures += bad + unreachable;
    }

    // S1: the real producer against the real stock producer.
    {
        std::mt19937 rng(seed);
        const unsigned rows = 8;
        std::vector<uint8_t> payload(size_t(rows) * 8 * HM_ENGRAM_ROW_SLOT_BYTES);
        std::vector<uint16_t> out(size_t(rows) * 2048, 0xdead);
        std::vector<uint16_t> operand(size_t(rows) * 2048, 0xbeef);
        std::vector<uint8_t> scale(size_t(rows) * 64, 0x00);
        std::vector<uint16_t> direct_operand(size_t(rows) * 2048);
        std::vector<uint8_t> direct_scale(size_t(rows) * 64);
        std::vector<uint16_t> operand2(size_t(rows) * 2048, 0x1111);
        std::vector<uint8_t> scale2(size_t(rows) * 64, 0x22);
        unsigned long groups = 0, plane_bad = 0, shifted_bad = 0, err_bad = 0, guard_bad = 0;
        unsigned long dim_bad = 0, nonfinite = 0, rejects = 0;
        for (unsigned rep = 0; rep < 24; ++rep) {
            for (auto &b : payload) b = uint8_t(rng());
            if (rep % 4 == 3)
                for (unsigned i = 0; i < rows * 8; ++i) {
                    uint8_t *slot = payload.data() + size_t(i) * HM_ENGRAM_ROW_SLOT_BYTES;
                    slot[rng() % 256] = 0x7f;                                  // fp8 NaN
                    slot[256 + rng() % 8] = uint8_t(rng() % 2 ? 255 : 127);   // e8m0 NaN or 1.0
                }
            g_payload = payload.data();
            g_out = out.data();
            g_operand = operand.data();
            g_scale = scale.data();
            g_decode = nullptr;
            g_guard = nullptr;
            uint32_t err_stock = 0, err_cand = 0;
            g_err = &err_stock;
            run_producer(rows, 256, 1, stock_body);
            g_err = &err_cand;
            run_producer(rows, 256, kStage, cand_body);
            // The stock producer never rejects; the operand producer carries the
            // nonfinite check the stock consumer used to do.
            bool want_reject = false;
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned z = 0; z < 64; ++z) {
                    const uint16_t *g32 = out.data() + size_t(r) * 2048 + z * 32;
                    groups++;
                    for (unsigned j = 0; j < 32; ++j)
                        if ((g32[j] & 0x7fffu) >= 0x7f80u) { want_reject = true; break; }
                }
            if (want_reject) rejects++;
            if (err_stock) err_bad++;
            if (bool(err_cand) != want_reject) err_bad++;
            if (want_reject && err_cand != HM_NONFINITE) err_bad++;
            for (unsigned r = 0; r < rows; ++r)
                for (unsigned z = 0; z < 64; ++z) {
                    const uint16_t *g32 = out.data() + size_t(r) * 2048 + z * 32;
                    for (unsigned j = 0; j < 32; ++j)
                        if ((g32[j] & 0x7fffu) >= 0x7f80u) { nonfinite++; break; }
                    Eight v[4];
                    load_strips(g32, v);
                    RefGroup ref{};
                    shape_gemm_ref<64>(v, ref);
                    for (unsigned j = 0; j < 32; ++j)
                        if (operand[size_t(r) * 2048 + z * 32 + j] != ref.code[j]) {
                            plane_bad++;
                            break;
                        }
                    if (scale[size_t(r) * 64 + z] != operand_scale_byte(ref.scale)) plane_bad++;
                    // negative control: the same check against the next group
                    // must fail, so an off-by-one group would be caught
                    const uint16_t *next = out.data() + size_t(r) * 2048 + ((z + 1) % 64) * 32;
                    Eight nv[4];
                    load_strips(next, nv);
                    RefGroup nref{};
                    shape_gemm_ref<64>(nv, nref);
                    bool differs = scale[size_t(r) * 64 + z] != operand_scale_byte(nref.scale);
                    for (unsigned j = 0; j < 32 && !differs; ++j)
                        differs = operand[size_t(r) * 2048 + z * 32 + j] != nref.code[j];
                    if (differs) shifted_bad++;
                }
            direct_operand = operand;
            direct_scale = scale;
            const uint32_t direct_err = err_cand;

            // guard: an invalid signal must reject, zero the plane, write floor bytes
            hmrt::DecodeState ds{};
            ds.engram[0] = payload.data();
            uint64_t bad_guard = 0;
            std::fill(operand.begin(), operand.end(), uint16_t(0xbeef));
            std::fill(scale.begin(), scale.end(), uint8_t(0x00));
            g_decode = &ds;
            g_guard = &bad_guard;
            uint32_t err_guard = 0;
            g_err = &err_guard;
            run_producer(rows, 256, 1, cand_body);
            if (!err_guard) guard_bad++;
            for (auto v : operand)
                if (v) { guard_bad++; break; }
            uint8_t floor_byte = operand_floor_byte();
            for (auto b : scale)
                if (b != floor_byte) { guard_bad++; break; }
            // a valid signal must reproduce the direct path
            uint64_t good_guard = 1;
            g_operand = operand2.data();
            g_scale = scale2.data();
            g_guard = &good_guard;
            uint32_t err_good = 0;
            g_err = &err_good;
            run_producer(rows, 256, kStage, cand_body);
            if (operand2 != direct_operand || scale2 != direct_scale) guard_bad++;
            if (err_good != direct_err) guard_bad++;
            g_operand = operand.data();
            g_scale = scale.data();
            g_decode = nullptr;
            g_guard = nullptr;

            // a block size other than 256 must fail fast and write nothing
            std::fill(operand.begin(), operand.end(), uint16_t(0x5a5a));
            std::fill(scale.begin(), scale.end(), uint8_t(0x5a));
            uint32_t err_dim = 0;
            g_err = &err_dim;
            run_producer(rows, 128, 1, cand_body);
            if (!err_dim) dim_bad++;
            for (auto v : operand)
                if (v != 0x5a5a) { dim_bad++; break; }
            for (auto b : scale)
                if (b != 0x5a) { dim_bad++; break; }
        }
        std::printf("S1 producer rows %u reps 24: groups %lu  nonfinite groups %lu  rejecting "
                    "reps %lu  plane %lu  err %lu  guard %lu  block-size %lu  "
                    "shifted-expectation detections %lu\n",
                    rows, groups, nonfinite, rejects, plane_bad, err_bad, guard_bad, dim_bad,
                    shifted_bad);
        if (!shifted_bad) plane_bad++;   // the comparison must be sensitive to a group shift
        if (!rejects) err_bad++;         // the injected NaN reps must actually reject
        failures += plane_bad + err_bad + guard_bad + dim_bad;
    }

    // S2: candidate branches against reference-v8, three generators.
    g_passes = 4;
    std::mt19937 rng(seed);
    uint16_t g32[32], decoy[32];
    for (unsigned j = 0; j < 32; ++j) decoy[j] = 0x3c00;
    Stats st;
    for (unsigned v = 0; v < 65536; ++v) {
        for (unsigned j = 0; j < 32; ++j) g32[j] = uint16_t(v);
        check_group(g32, decoy, st);
    }
    std::printf("G1 singleton BF16 sweep: groups %lu  shape %lu  stock %lu  operand %lu  "
                "scale %lu  reference rejects %lu  NaN groups %lu  NaN-split %lu\n",
                st.groups, st.shape_bad, st.stock_bad, st.operand_bad, st.scale_bad,
                st.ref_rejects, st.nan_groups, st.operand_nan_split);
    Stats s3;
    {
        const uint16_t special[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x3c00,
                                    0xbc00, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc0,
                                    0x7f81, 0x3880, 0x3f80, 0x4000, 0x42c0, 0x7b7f};
        for (unsigned rep = 0; rep < 40000; ++rep) {
            unsigned kind = rep % 5;
            for (unsigned j = 0; j < 32; ++j) {
                if (kind == 0) g32[j] = uint16_t(rng());
                else if (kind == 1) g32[j] = special[rng() % (sizeof(special) / 2)];
                else if (kind == 2) g32[j] = uint16_t(0x3800u + (rng() % 0x800u));
                else if (kind == 3) g32[j] = j == (rep % 32) ? special[rng() % (sizeof(special) / 2)]
                                                            : uint16_t(rng() & 0xffu);
                else g32[j] = (rng() % 4) ? uint16_t(rng() & 0x03ffu) : special[rng() % 6];
                decoy[j] = uint16_t(0x3800u + (rng() % 0x800u));
            }
            check_group(g32, decoy, s3);
        }
    }
    std::printf("G3 random+special: groups %lu  shape %lu  stock %lu  operand %lu  scale %lu  "
                "reference rejects %lu  NaN groups %lu  NaN-split %lu\n",
                s3.groups, s3.shape_bad, s3.stock_bad, s3.operand_bad, s3.scale_bad,
                s3.ref_rejects, s3.nan_groups, s3.operand_nan_split);
    Stats s4;
    {
        std::vector<uint16_t> vals;
        for (unsigned i = 0; i < 65536; i += 37) vals.push_back(uint16_t(i));
        for (uint16_t s : {0x0000u, 0x8000u, 0x7f80u, 0xff80u, 0x7fc0u, 0x0001u, 0x3f80u})
            vals.push_back(s);
        for (size_t a = 0; a < vals.size(); ++a)
            for (size_t b = 0; b < vals.size(); ++b) {
                for (unsigned j = 0; j < 32; ++j) { g32[j] = 0; decoy[j] = 0x3c00; }
                g32[3] = vals[a];
                g32[19] = vals[b];
                check_group(g32, decoy, s4);
            }
    }
    std::printf("G4 two-element: groups %lu  shape %lu  stock %lu  operand %lu  scale %lu  "
                "reference rejects %lu  NaN groups %lu  NaN-split %lu\n",
                s4.groups, s4.shape_bad, s4.stock_bad, s4.operand_bad, s4.scale_bad,
                s4.ref_rejects, s4.nan_groups, s4.operand_nan_split);
    failures += st.shape_bad + st.stock_bad + st.operand_bad + st.scale_bad + s3.shape_bad +
                s3.stock_bad + s3.operand_bad + s3.scale_bad + s4.shape_bad + s4.stock_bad +
                s4.operand_bad + s4.scale_bad;
    if (!st.ref_rejects || !s3.ref_rejects) failures++;   // the error path must be exercised
    if (!s3.operand_nan_split) failures++;   // the counterexample class must be reached

    // S3: negative controls on the plane contents. Each defect must be seen by
    // the operand branch and must never reach the stock branch. The row-stride
    // defect is an index defect, not a content defect, so it is covered by S6
    // and S9 where the plane holds a distinct byte per group.
    std::printf("--- negative controls (each must be detected) ---\n");
    unsigned undetected = 0;
    for (unsigned mut = 1; mut <= M_GROUP_ALIAS; ++mut) {
        if (mut == M_ROW_STRIDE) continue;
        Stats m;
        for (unsigned v = 0; v < 65536; v += 7) {
            for (unsigned j = 0; j < 32; ++j) { g32[j] = uint16_t(v); decoy[j] = 0x3c00; }
            check_group(g32, decoy, m, mut);
        }
        for (unsigned rep = 0; rep < 3000; ++rep) {
            for (unsigned j = 0; j < 32; ++j) {
                g32[j] = uint16_t(rng());
                decoy[j] = uint16_t(0x3800u + (rng() % 0x800u));
            }
            check_group(g32, decoy, m, mut);
        }
        unsigned long hits = m.operand_bad + m.stock_bad + m.scale_bad;
        std::printf("mutant %-24s detected=%s  groups %lu  mismatches %lu  stock-path "
                    "mismatches %lu\n",
                    mut_name(mut), hits ? "YES" : "NO", m.groups, hits, m.stock_bad);
        if (!hits) undetected++;
        if (m.stock_bad) undetected++;   // a plane defect must not reach the stock path
    }
    failures += undetected;

    // S4: shape predicate against the stock launch rules, every row count.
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
            OperandKernel k = operand_kernel(rows);
            unsigned got = k == OperandKernel::gemv ? 0 : k == OperandKernel::small1 ? 1
                         : k == OperandKernel::small2 ? 2 : k == OperandKernel::gemm64 ? 3 : 4;
            if (got != want) bad++;
            else seen[got]++;
        }
        std::printf("S4 shape predicate: rows 256  mismatches %lu  kernels used "
                    "gemv %u small1 %u small2 %u gemm64 %u gemm128 %u\n",
                    bad, seen[0], seen[1], seen[2], seen[3], seen[4]);
        for (unsigned i = 0; i < 5; ++i)
            if (!seen[i]) bad++;
        failures += bad;
    }

    // S5: entry guard, verbatim.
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
        std::printf("S5 entry guard: violations %lu\n", bad);
        failures += bad;
    }

    // S6: gemm masked scale reads over a plane with a distinct byte per group,
    // including the tile-local row index, plus the index negative controls.
    {
        unsigned long bad = 0, cases = 0, live_cases = 0;
        const unsigned plane_rows = 70;
        std::vector<uint8_t> plane(size_t(plane_rows) * 64 + 64, 0x00);   // canary beyond
        for (unsigned i = 0; i < plane_rows * 64; ++i)
            plane[i] = operand_scale_byte(
                activation_scale(fmaxf(1.e-4f, ldexpf(1.f, int(i % 120) - 10))));
        const float floor_value = operand_scale_value(operand_floor_byte());
        if (bits(floor_value) == bits(operand_scale_value(plane[0]))) bad++;  // must differ
        if (bits(floor_value) != bits(stock_zero_strip_scale())) bad++;
        std::vector<uint8_t> mutated;
        for (unsigned mut : {unsigned(M_NONE), unsigned(M_ROW_STRIDE), unsigned(M_GROUP_ALIAS)}) {
            const std::vector<uint8_t> &expect = plane;
            const uint8_t *xs = plane.data();
            if (mut != M_NONE) {
                mutate_index_plane(plane, mutated, plane_rows, mut);
                xs = mutated.data();
            }
            unsigned long mut_bad = 0;
            for (unsigned m : {1u, 2u, 17u, 64u, 65u})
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
                                    for (unsigned pass = 0; pass < g_passes; ++pass) {
                                        g_pass = pass;
                                        for (unsigned t = 0; t < 4; ++t) {
                                            g_thread = t;
                                            g_call = 0;
                                            Eight strip = v[t];
                                            cand_gemm<true, false, 64, const uint8_t *>(
                                                strip, a, b, r, t, &err, xs, row, m, 1, 64, z,
                                                phase);
                                        }
                                    }
                                    if (mut == M_NONE) {
                                        cases++;
                                        if (row + r < m && z + phase + b < 64) live_cases++;
                                    }
                                    bool live = row + r < m && z + phase + b < 64;
                                    float want = live
                                        ? operand_scale_value(
                                              expect[size_t(row + r) * 64 + z + phase + b])
                                        : floor_value;
                                    if (bits(a[b].scale[r]) != bits(want)) mut_bad++;
                                }
            if (mut == M_NONE) bad += mut_bad;
            else {
                std::printf("S6 index control %-16s mismatches %lu (must be > 0)\n",
                            mut_name(mut), mut_bad);
                if (!mut_bad) bad++;
            }
        }
        std::printf("S6 gemm masked reads: cases %lu (live %lu)  violations %lu  "
                    "(plane %u rows, canary beyond)\n",
                    cases, live_cases, bad, plane_rows);
        failures += bad;
    }

    // S9: small_gemm carries the lane in the scale index, plus the same index
    // negative controls.
    {
        unsigned long bad = 0, cases = 0, live_cases = 0;
        const unsigned plane_rows = 40;
        std::vector<uint8_t> plane(size_t(plane_rows) * 64 + 64, 0x00);
        for (unsigned i = 0; i < plane_rows * 64; ++i)
            plane[i] = operand_scale_byte(
                activation_scale(fmaxf(1.e-4f, ldexpf(1.f, int(i % 120) - 10))));
        const float floor_value = operand_scale_value(operand_floor_byte());
        std::vector<uint8_t> mutated;
        for (unsigned mut : {unsigned(M_NONE), unsigned(M_ROW_STRIDE), unsigned(M_GROUP_ALIAS)}) {
            const std::vector<uint8_t> &expect = plane;
            const uint8_t *xs = plane.data();
            if (mut != M_NONE) {
                mutate_index_plane(plane, mutated, plane_rows, mut);
                xs = mutated.data();
            }
            unsigned long mut_bad = 0;
            for (unsigned m : {1u, 17u, 32u, 40u})
                for (unsigned row : {0u, 1u, 3u})
                    for (unsigned b = 0; b < 2; ++b)
                        for (unsigned lane = 0; lane < 16; ++lane)
                            for (unsigned z : {0u, 63u}) {
                                Fragment a{};
                                for (unsigned j = 0; j < 16; ++j) a[j] = 0x3c00;
                                uint32_t err = 0;
                                float sx = 0;
                                cand_small<const uint8_t *>(a, &err, &sx, xs, row, b, lane, m, 1,
                                                            64, z);
                                unsigned lane_row = row + b * 16 + lane;
                                bool live = lane_row < m;
                                if (mut == M_NONE) {
                                    cases++;
                                    if (live) live_cases++;
                                }
                                float want = live
                                    ? operand_scale_value(expect[size_t(lane_row) * 64 + z])
                                    : floor_value;
                                if (bits(sx) != bits(want)) mut_bad++;
                            }
            if (mut == M_NONE) bad += mut_bad;
            else {
                std::printf("S9 index control %-16s mismatches %lu (must be > 0)\n",
                            mut_name(mut), mut_bad);
                if (!mut_bad) bad++;
            }
        }
        std::printf("S9 small_gemm lane rows: cases %lu (live %lu)  violations %lu\n", cases,
                    live_cases, bad);
        failures += bad;
    }

    // S7: the apply_engram chunk walk decides which chunks use the operand path.
    // prompt_shape only returns a slice that covers the whole row range, and
    // otherwise falls back to {rows, 0}, so the sweep is limited to those.
    {
        unsigned long chunks = 0, operand_chunks = 0, bad = 0, skipped = 0;
        unsigned max_m = 0, min_m = 0xffffffffu;
        for (unsigned rows : {1u, 2u, 3u, 17u, 33u, 64u, 65u, 100u, 255u, 256u, 257u, 511u, 512u,
                              513u, 515u, 1024u, 4096u})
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
        }
        if (max_m > 256 || min_m < 1) bad++;
        std::printf("S7 chunk walk: chunks %lu  operand chunks %lu  operand m range %u..%u  "
                    "skipped degenerate %lu  violations %lu\n",
                    chunks, operand_chunks, min_m, max_m, skipped, bad);
        failures += bad;
    }

    // S8: the producer's reject condition equals the stock consumer's, group by
    // group, over groups that mix finite and nonfinite magnitudes.
    {
        std::mt19937 r8(seed + 1);
        unsigned long bad = 0, groups = 0, rejecting = 0;
        const uint16_t special[] = {0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81, 0x7f7f, 0x3c00, 0x0000};
        for (unsigned rep = 0; rep < 200000; ++rep) {
            uint16_t g[32];
            for (unsigned j = 0; j < 32; ++j) {
                unsigned kind = r8() % 4;
                g[j] = kind == 0 ? special[r8() % (sizeof(special) / 2)]
                     : kind == 1 ? uint16_t(r8())
                     : kind == 2 ? uint16_t(0x3800u + (r8() % 0x800u))
                                 : uint16_t(0x7f00u + (r8() % 0x100u));
            }
            if (rep % 3 == 0) g[r8() % 32] = special[r8() % 4];
            Eight v[4];
            load_strips(g, v);
            uint32_t consumer_err = 0;
            for (unsigned t = 0; t < 4; ++t) peak<8>(v[t], &consumer_err);
            unsigned high = 0;
            for (unsigned j = 0; j < 32; ++j) high = max(high, unsigned(g[j]) & 0x7fffu);
            bool producer_rejects = high >= 0x7f80u;
            groups++;
            if (producer_rejects) rejecting++;
            if (bool(consumer_err) != producer_rejects) bad++;
        }
        std::printf("S8 reject equivalence: groups %lu  rejecting %lu  violations %lu\n", groups,
                    rejecting, bad);
        if (!rejecting) bad++;
        failures += bad;
    }

    // S10: the one input class where a single operand plane cannot reproduce
    // every stock consumer. A NaN in one 8-value strip beside a larger
    // magnitude in the other strip of the same 16-value half is hidden by
    // stock gemv/gemm only inside its own strip, and by stock small_gemm
    // across the whole half. The producer stores the gemv/gemm value.
    {
        unsigned long bad = 0, groups = 0, diverge = 0, nan_groups = 0, nan_diverge = 0;
        unsigned long finite_groups = 0, finite_diverge = 0, unrejected_diverge = 0;
        std::mt19937 r10(seed + 2);
        const uint16_t special[] = {0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7f81, 0x7f7f, 0x3c00,
                                    0x3f80, 0x4000, 0x0000};
        for (unsigned rep = 0; rep < 400000; ++rep) {
            uint16_t g[32];
            for (unsigned j = 0; j < 32; ++j) {
                unsigned kind = r10() % 4;
                g[j] = kind == 0 ? special[r10() % (sizeof(special) / 2)]
                     : kind == 1 ? uint16_t(r10())
                     : kind == 2 ? uint16_t(0x3800u + (r10() % 0x800u))
                                 : uint16_t(0x7f00u + (r10() % 0x100u));
            }
            if (rep % 3 == 0) g[r10() % 32] = special[r10() % 5];
            Eight v[4];
            Fragment h0{}, h1{};
            load_strips(g, v);
            load_halves(g, h0, h1);
            RefGroup a{}, b{};
            shape_gemm_ref<64>(v, a);
            shape_small_ref(h0, h1, b);
            groups++;
            bool differs = bits(a.scale) != bits(b.scale);
            if (differs) diverge++;
            if (has_nan(g)) {
                nan_groups++;
                if (differs) nan_diverge++;
            } else {
                finite_groups++;
                if (differs) finite_diverge++;
            }
            if (differs && !(a.err && b.err)) unrejected_diverge++;
        }
        std::printf("S10 consumer scale agreement: groups %lu  diverging %lu  NaN groups %lu  "
                    "diverging NaN %lu  finite groups %lu  diverging finite %lu  diverging "
                    "without a reject %lu\n",
                    groups, diverge, nan_groups, nan_diverge, finite_groups, finite_diverge,
                    unrejected_diverge);
        // every divergence must sit on a group that holds a NaN and that both
        // stock paths reject
        if (finite_diverge) bad += finite_diverge;
        if (unrejected_diverge) bad += unrejected_diverge;
        if (!nan_diverge) bad++;   // the counterexample class must be reached
        // the deterministic witness
        {
            uint16_t g[32];
            for (unsigned j = 0; j < 32; ++j) g[j] = 0x3c00;
            g[0] = 0x7fc0;   // NaN in strip 0
            g[8] = 0x4000;   // larger magnitude in strip 1, same 16-value half
            Eight v[4];
            Fragment h0{}, h1{};
            load_strips(g, v);
            load_halves(g, h0, h1);
            RefGroup a{}, b{};
            shape_gemm_ref<64>(v, a);
            shape_small_ref(h0, h1, b);
            std::printf("S10 witness: gemm scale %08x  small_gemm scale %08x  both reject %d/%d\n",
                        bits(a.scale), bits(b.scale), int(bool(a.err)), int(bool(b.err)));
            if (bits(a.scale) == bits(b.scale) || !a.err || !b.err) bad++;
        }
        std::printf("S10 violations %lu\n", bad);
        failures += bad;
    }

    std::printf("TOTAL failures %lu\n", failures);
    return failures ? 1 : 0;
}
