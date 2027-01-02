// D186 host tests: reworked whole-expert D169 producer under the official
// routed E4M3 + E8M0 activation contract, with independent oracle, dense and
// zero-skip ordered consumer references, old-input counterexamples, stale slot
// records, tails, guards and negative controls. Strict IEEE host only.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "d169_bridge.hpp"

using namespace d169;

static long g_checks = 0;
static const char* g_ctx = "init";
static void check(bool ok, const char* why) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", g_ctx, why);
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Guarded aligned allocation: logical bytes [0,size), all bytes from size to
// cap are 0xA5 guards. Outputs must not touch the guard tail.
// ---------------------------------------------------------------------------
struct ABuf {
    void* raw = nullptr;
    size_t cap = 0;
    size_t size = 0;
    ABuf() = default;
    ABuf(const ABuf&) = delete;
    ABuf& operator=(const ABuf&) = delete;
    ~ABuf() { std::free(raw); }
    void alloc(size_t bytes) {
        std::free(raw);
        raw = nullptr;
        size = bytes;
        cap = ((bytes + 127u) / 128u) * 128u + 128u;
        if (cap < 256u) cap = 256u;
        if (posix_memalign(&raw, 128, cap) != 0) {
            std::fprintf(stderr, "alloc fail\n");
            std::exit(2);
        }
        std::memset(raw, 0xA5, cap);
    }
    template <class T>
    T* p() const {
        return static_cast<T*>(raw);
    }
    u8* u8p() const { return static_cast<u8*>(raw); }
    bool guard_ok() const {
        const u8* b = static_cast<const u8*>(raw);
        for (size_t i = size; i < cap; ++i)
            if (b[i] != 0xA5u) return false;
        return true;
    }
};
struct BridgeAlloc {
    ABuf raw, fs, act, scale, active, force, uni, rec, epoch, perr, ybuf, w2err;
    void alloc(const Shape& sh) {
        raw.alloc(size_t(sh.S) * sh.Nw1 * 4u);
        fs.alloc(size_t(sh.Rlay) * sh.G * 4u);
        act.alloc(size_t(sh.S) * sh.Nw1 * 4u);
        scale.alloc(size_t(sh.S) * sh.G * sizeof(E8M0Scale));
        active.alloc(size_t(sh.U) * sh.G * 4u);
        force.alloc(size_t(sh.U) * sh.G * 4u);
        uni.alloc(size_t(sh.U) * sh.G * 4u);
        rec.alloc(size_t(sh.S) * 4u);
        epoch.alloc(size_t(sh.S) * 4u);
        perr.alloc(4u);
        ybuf.alloc(size_t(sh.S) * sh.Nw2 * 4u);
        w2err.alloc(4u);
    }
    Bufs b(const void* lay) {
        return Bufs{raw.raw, fs.raw, act.raw, scale.raw, active.raw, force.raw,
                    uni.raw, rec.raw, epoch.raw, perr.p<u32>(), lay,
                    ybuf.raw, w2err.p<u32>()};
    }
    bool guards_ok() const {
        return raw.guard_ok() && fs.guard_ok() && act.guard_ok() &&
               scale.guard_ok() && active.guard_ok() && force.guard_ok() &&
               uni.guard_ok() && rec.guard_ok() && epoch.guard_ok() &&
               perr.guard_ok() && ybuf.guard_ok() && w2err.guard_ok();
    }
};

// ---------------------------------------------------------------------------
// Independent E4M3 oracle (table search, not the production bit encoder).
// ---------------------------------------------------------------------------
static double e4m3_mag_d(int m) {
    const int ex = (m >> 3) & 15;
    const int man = m & 7;
    return ex ? std::ldexp(double(8 + man), ex - 10)
              : std::ldexp(double(man), -9);
}
static u8 oracle_e4m3_encode(float v) {
    const float ax = std::fabs(v);
    const u8 sign = std::signbit(v) ? 0x80u : 0x00u;
    if (!(ax <= 448.0f)) return u8(0x7Fu | sign);
    int best = 0;
    float bestd = std::fabs(ax - float(e4m3_mag_d(0)));
    for (int m = 1; m <= 126; ++m) {
        const float d = std::fabs(ax - float(e4m3_mag_d(m)));
        if (d < bestd || (d == bestd && !(m & 1) && (best & 1))) {
            best = m;
            bestd = d;
        }
    }
    return u8(best | sign);
}
static u32 oracle_e4m3_decode_bits(u8 code) {
    const u32 sign = (u32(code) >> 7u) & 1u;
    const u32 m = u32(code) & 0x7Fu;
    if (m == 0x7Fu) return canon_nan_bits();
    if (m == 0u) return sign << 31u;
    const float f = float(e4m3_mag_d(int(m)));
    u32 b = f32_bits(f);
    b |= sign << 31u;
    return b;
}
static u16 oracle_bf16_rne(float f) {
    const u32 u = f32_bits(f);
    if (is_nan_bits(u)) return 0x7FC0u;
    const u32 lsb = (u >> 16u) & 1u;
    return u16((u + 0x7FFFu + lsb) >> 16u);
}
static u16 ref_activation_bf16(float acc) {
    const float clamped =
        float(16.0 * std::tanh(static_cast<double>(acc) / 16.0));
    float relu = bf16_to_f32(oracle_bf16_rne(clamped));
    if (!(relu > 0.0f)) relu = std::isnan(relu) ? relu : 0.0f;
    return oracle_bf16_rne(relu * relu);
}
static float research_f32_relu2(float acc) {
    const float clamped =
        float(16.0 * std::tanh(static_cast<double>(acc) / 16.0));
    float relu = clamped;
    if (!(relu > 0.0f)) relu = std::isnan(relu) ? relu : 0.0f;
    return relu * relu;
}
static void oracle_quantize_group(const u16 bf[32], u32 used, E8M0Scale& scale,
                                  u8 codes[32], float decoded[32], u32& active,
                                  bool& nf) {
    active = 0u;
    nf = false;
    for (u32 j = 0; j < 32; ++j) {
        codes[j] = 0u;
        decoded[j] = 0.0f;
    }
    float peak = 0.0f;
    for (u32 j = 0; j < used; ++j) {
        const float m = std::fabs(bf16_to_f32(bf[j]));
        if (peak < m) peak = m;
    }
    const u32 pbits = f32_bits(peak * (1.0f / 448.0f));
    const u32 exponent = (pbits >> 23u) & 0xFFu;
    const u32 mantissa = pbits & 0x7FFFFFu;
    const bool up =
        (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
    const u32 e8 = std::min(exponent + (up ? 1u : 0u), 254u);
    scale = E8M0Scale{u8(e8)};
    const float inv = (e8 == 0u) ? 0.0f : bits_f32((254u - e8) << 23u);
    for (u32 j = 0; j < used; ++j) {
        const float v0 = bf16_to_f32(bf[j]) * inv;
        const float lo = (448.0f < v0) ? 448.0f : v0;
        const float v = (lo < -448.0f) ? -448.0f : lo;
        const u8 c = oracle_e4m3_encode(v);
        codes[j] = c;
        decoded[j] = bits_f32(oracle_e4m3_decode_bits(c));
        if ((c & 0x7Fu) != 0u) active |= (1u << j);
        if ((c & 0x7Fu) == 0x7Fu) nf = true;
    }
}

// ---------------------------------------------------------------------------
// Synthetic HMNL v1 records (no only header payload; A139 consumer ignores the
// opaque header bytes in replay).
// ---------------------------------------------------------------------------
struct Hmnl {
    u32 R = 0, N = 0, G = 0, ss = 0, cs = 0, stride = 0, recb = 0;
    ABuf buf;
    void init(u32 R_, u32 N_, u32 G_, u8 scale_fill = 127u, u8 nib_fill = 2u) {
        R = R_;
        N = N_;
        G = G_;
        ss = u32(ceil_div64(N, 128u) * 128u);
        cs = u32(ceil_div64(N, 256u) * 128u);
        stride = ss + 32u * cs;
        recb = 128u + G * stride;
        buf.alloc(size_t(R) * recb);
        std::memset(buf.raw, 0, buf.size);
        for (u32 r = 0; r < R; ++r) {
            u8* rec = buf.u8p() + size_t(r) * recb;
            std::memset(rec, 0x5A, 128u);
            for (u32 g = 0; g < G; ++g) {
                u8* block = rec + 128u + size_t(g) * stride;
                for (u32 n = 0; n < N; ++n) block[n] = scale_fill;
                for (u32 j = 0; j < 32u; ++j) {
                    u8* col = block + ss + size_t(j) * cs;
                    const u32 pairs = N / 2u;
                    if (pairs) std::memset(col, u8(nib_fill | (nib_fill << 4u)), pairs);
                    if (N & 1u) col[N / 2u] = u8(nib_fill & 0xFu);
                }
            }
        }
    }
    const u8* rec(u32 r) const { return buf.u8p() + size_t(r) * recb; }
    u8* rec(u32 r) { return buf.u8p() + size_t(r) * recb; }
    u8* data() { return buf.raw ? buf.u8p() : nullptr; }
    const u8* data() const { return buf.raw ? buf.u8p() : nullptr; }
    bool empty() const { return buf.size == 0u; }
    void set_scale(u32 r, u32 n, u32 g, u8 v) {
        rec(r)[128u + size_t(g) * stride + n] = v;
    }
    u8 get_scale(u32 r, u32 n, u32 g) const {
        return rec(r)[128u + size_t(g) * stride + n];
    }
    void set_nibble(u32 r, u32 n, u32 g, u32 j, u8 code) {
        u8* block = rec(r) + 128u + size_t(g) * stride;
        u8& byte = block[ss + size_t(j) * cs + (n >> 1u)];
        const u32 sh = 4u * (n & 1u);
        byte = u8((byte & ~(0xFu << sh)) | ((code & 0xFu) << sh));
    }
};

// ---------------------------------------------------------------------------
// A139 ordered consumer reference (dense or zero-skip), strict add/mul/fma
// with selectable denorm flush mode: bit1 keeps input denorm, bit0 keeps
// output denorm (same convention as Q/e224 test replay).
// ---------------------------------------------------------------------------
static int g_mode = 3;
static float h_in(float x) {
    return (g_mode & 2) ? x
                        : ((f32_bits(x) & 0x7FFFFFFFu) < 0x00800000u
                               ? std::copysign(0.0f, x)
                               : x);
}
static float h_out(float x) {
    return (g_mode & 1) ? x
                        : ((f32_bits(x) & 0x7FFFFFFFu) < 0x00800000u
                               ? std::copysign(0.0f, x)
                               : x);
}
static float h_add(float a, float b) { return h_out(h_in(a) + h_in(b)); }
static float h_mul(float a, float b) { return h_out(h_in(a) * h_in(b)); }
static float h_mac(float a, float b, float c) {
    return h_out(std::fmaf(h_in(a), h_in(b), h_in(c)));
}
static const float kWCode[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f,
                                 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f,
                                 -2.0f, -3.0f, -4.0f, -6.0f};
enum W2Err : u32 { W2_OK = 0u, W2_SHAPE = 1u, W2_ACT = 2u, W2_SCALE = 4u, W2_RESULT = 8u };

// One output row through the exact A139 fast8 group/wave/finish order.
// seq_order=true is the negative-control wrong accumulation order.
static bool ordered_row(const Hmnl& h, const Shape& sh, u32 record, u32 slot,
                        u32 z, const float* act, const E8M0Scale* scale,
                        const u32* masks, u32 n, bool zero_skip, bool seq_order,
                        float& out, u32& err, u64* skipped_groups = nullptr,
                        u64* skipped_lanes = nullptr) {
    err = W2_OK;
    out = 0.0f;
    if (record >= sh.Rlay || n >= sh.Nw2 || z >= sh.U ||
        h.N != sh.Nw2 || h.G != sh.G || h.recb != sh.rec_bytes) {
        err |= W2_SHAPE;
        return false;
    }
    const u8* rec = h.rec(record);
    float part[8]{};
    if (seq_order) {
        float total = 0.0f;
        for (u32 g = 0; g < sh.G; ++g) {
            const u8* block = rec + 128u + size_t(g) * sh.stride;
            const u32 used = (g == sh.G - 1u) ? (sh.K_live - (sh.G - 1u) * 32u) : 32u;
            const u32 valid = (used == 32u) ? 0xFFFFFFFFu : ((1u << used) - 1u);
            const u8 sc = block[n];
            if (sc == 255u) { err |= W2_SCALE; return false; }
            const E8M0Scale asc_s = scale[size_t(slot) * sh.G + g];
            if (!e8m0_valid_activation(asc_s)) { err |= W2_SCALE; return false; }
            const float asc = e8m0_decode(asc_s);
            if (!is_a139_asc(asc)) { err |= W2_SCALE; return false; }
            const u32 mask = masks[size_t(z) * sh.G + g];
            if (mask & ~valid) { err |= W2_ACT; return false; }
            float p[4]{};
            for (u32 j = 0; j < 32u; ++j) {
                const float x = act[size_t(slot) * sh.Nw1 + size_t(g) * 32u + j];
                const u32 xb = f32_bits(x);
                const u32 mag = xb & 0x7FFFFFFFu;
                const bool live = ((mask >> j) & 1u) != 0u;
                if (is_nonfinite_bits(xb) || (mag != 0u && (!live || j >= used))) {
                    err |= W2_ACT;
                    return false;
                }
                if (zero_skip && !live && !(mag != 0u && mag < (25u << 23))) {
                    if (skipped_lanes) ++(*skipped_lanes);
                    continue;
                }
                const u8 b = block[sh.ss + size_t(j) * sh.cs + (n >> 1u)];
                const u32 nib = (n & 1u) ? (u32(b) >> 4u) : (u32(b) & 0xFu);
                const u32 q = (j / 2u) % 4u;
                p[q] = h_mac(x, kWCode[nib], p[q]);
            }
            const float ws = bits_f32(sc ? (u32(sc) << 23u) : 0x00400000u);
            const float v = h_add(h_add(p[0], p[1]), h_add(p[2], p[3]));
            total = h_add(total, h_mul(h_mul(v, asc), ws));
        }
        if (is_nonfinite_bits(f32_bits(total))) { err |= W2_RESULT; return false; }
        out = total;
        return true;
    }
    for (u32 wave = 0; wave < 8u; ++wave) {
        float sum = 0.0f;
        for (u32 g = wave; g < sh.G; g += 8u) {
            const u8* block = rec + 128u + size_t(g) * sh.stride;
            const u32 used = (g == sh.G - 1u) ? (sh.K_live - (sh.G - 1u) * 32u) : 32u;
            const u32 valid = (used == 32u) ? 0xFFFFFFFFu : ((1u << used) - 1u);
            const u8 sc = block[n];
            if (sc == 255u) { err |= W2_SCALE; return false; }
            const E8M0Scale asc_s = scale[size_t(slot) * sh.G + g];
            if (!e8m0_valid_activation(asc_s)) { err |= W2_SCALE; return false; }
            const float asc = e8m0_decode(asc_s);
            if (!is_a139_asc(asc)) { err |= W2_SCALE; return false; }
            const u32 mask = masks[size_t(z) * sh.G + g];
            if (mask & ~valid) { err |= W2_ACT; return false; }
            if (zero_skip && mask == 0u) {
                if (skipped_groups) ++(*skipped_groups);
                if (skipped_lanes) *skipped_lanes += used;
            }
            float p[4]{};
            bool preserve_zero = false;
            for (u32 j = 0; j < 32u; ++j) {
                const float x = act[size_t(slot) * sh.Nw1 + size_t(g) * 32u + j];
                const u32 xb = f32_bits(x);
                const u32 mag = xb & 0x7FFFFFFFu;
                const bool live = ((mask >> j) & 1u) != 0u;
                if (is_nonfinite_bits(xb) || (mag != 0u && (!live || j >= used))) {
                    err |= W2_ACT;
                    return false;
                }
                preserve_zero |= (mag != 0u && mag < (25u << 23));
                if (zero_skip && !live && !preserve_zero) {
                    if (mask != 0u && skipped_lanes) ++(*skipped_lanes);
                    continue;
                }
                const u8 b = block[sh.ss + size_t(j) * sh.cs + (n >> 1u)];
                const u32 nib = (n & 1u) ? (u32(b) >> 4u) : (u32(b) & 0xFu);
                const u32 q = (j / 2u) % 4u;
                p[q] = h_mac(x, kWCode[nib], p[q]);
            }
            const float ws = bits_f32(sc ? (u32(sc) << 23u) : 0x00400000u);
            const float v = h_add(h_add(p[0], p[1]), h_add(p[2], p[3]));
            sum = h_add(sum, h_mul(h_mul(v, asc), ws));
        }
        part[wave] = sum;
    }
    float v[4];
    for (u32 i = 0; i < 4u; ++i) v[i] = h_add(part[i], part[i + 4u]);
    const float zval = h_add(h_add(v[0], v[2]), h_add(v[1], v[3]));
    if (is_nonfinite_bits(f32_bits(zval))) { err |= W2_RESULT; return false; }
    out = zval;
    return true;
}

// Compare produced outputs against independent oracle quantization.
static void verify_against_oracle(const Shape& sh, const Plan& p, const Bufs& b,
                                  const u32* force_static, bool require_whole) {
    check(validate_setup(sh, p, b, require_whole) == kOk, "setup for oracle");
    const float* raw = static_cast<const float*>(b.raw);
    const float* act = static_cast<const float*>(b.act);
    const E8M0Scale* scale = static_cast<const E8M0Scale*>(b.scale);
    const u32* active = static_cast<const u32*>(b.active);
    const u32* force = static_cast<const u32*>(b.force);
    const u32* uni = static_cast<const u32*>(b.union_mask);
    std::vector<u32> want_active(size_t(sh.U) * sh.G, 0u);
    for (u32 s = 0; s < sh.S; ++s) {
        const SlotPlan& sp = p.slot[s];
        if (!sp.active) {
            for (u32 k = 0; k < sh.Nw1; ++k)
                check(f32_bits(act[size_t(s) * sh.Nw1 + k]) == 0u, "skip act zero");
            for (u32 g = 0; g < sh.G; ++g)
                check(scale[size_t(s) * sh.G + g].code == 0u, "skip scale zero");
            continue;
        }
        for (u32 g = 0; g < sh.G; ++g) {
            const u32 used = (g == sh.G - 1u) ? (sh.K_live - (sh.G - 1u) * 32u) : 32u;
            u16 bf[32];
            for (u32 j = 0; j < 32u; ++j) {
                if (j < used) {
                    const float yv = raw[size_t(s) * sh.Nw1 + size_t(g) * 32u + j];
                    bf[j] = ref_activation_bf16(yv);
                } else {
                    bf[j] = 0u;
                }
            }
            E8M0Scale osc{};
            u8 ocodes[32];
            float odec[32];
            u32 oactive = 0u;
            bool onf = false;
            oracle_quantize_group(bf, used, osc, ocodes, odec, oactive, onf);
            check(scale[size_t(s) * sh.G + g].code == osc.code, "oracle scale code");
            check(e8m0_valid_activation(scale[size_t(s) * sh.G + g]), "scale valid");
            for (u32 j = 0; j < 32u; ++j) {
                const float got = act[size_t(s) * sh.Nw1 + size_t(g) * 32u + j];
                check(f32_bits(got) == f32_bits(odec[j]), "oracle act bits");
            }
            want_active[size_t(sp.route_z) * sh.G + g] |= oactive;
        }
    }
    for (u32 z = 0; z < sh.U; ++z) {
        u32 rows[4]{};
        u32 C = 0u;
        for (u32 s = 0; s < sh.S; ++s)
            if (p.slot[s].active && p.slot[s].route_z == z) rows[C++] = s;
        const u32 record = (C == 0u) ? kNoRecord : p.slot[rows[0]].record;
        for (u32 g = 0; g < sh.G; ++g) {
            const u32 used = (g == sh.G - 1u) ? (sh.K_live - (sh.G - 1u) * 32u) : 32u;
            const u32 valid = (used == 32u) ? 0xFFFFFFFFu : ((1u << used) - 1u);
            const u32 aw = active[size_t(z) * sh.G + g];
            const u32 fw = force[size_t(z) * sh.G + g];
            const u32 uw = uni[size_t(z) * sh.G + g];
            check((aw & ~valid) == 0u, "active tail clear");
            check((fw & ~valid) == 0u, "force tail clear");
            check(uw == (aw | fw), "union == active|force");
            check(aw == (want_active[size_t(z) * sh.G + g] & valid),
                  "active mask post-E4M3 oracle");
            const u32 wf = (C == 0u) ? 0u
                                     : (force_static[size_t(record) * sh.G + g] & valid);
            check(fw == wf, "force mask oracle");
        }
    }
}

// Deterministic LCG for bounded synthetic values.
static u64 g_lcg = 0x9E3779B97F4A7C15ull;
static u32 rnd32() {
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return u32(g_lcg >> 32u);
}
static float rnd_unit() {
    return float(int(rnd32() % 2001u) - 1000) / 1000.0f;
}
static bool are_a139_ok(E8M0Scale s) {
    return e8m0_valid_activation(s) && is_a139_asc(e8m0_to_a139_asc(s));
}

// ---------------------------------------------------------------------------
// Test 1: E4M3 codec, activation, quantizer, post-rounding mask.
// ---------------------------------------------------------------------------
static void test_e4m3_activation_quantizer() {
    g_ctx = "e4m3_oracle";
    check(sizeof(E4M3) == 1u && sizeof(E8M0Scale) == 1u, "typed storage");
    for (u32 c = 0; c < 256u; ++c) {
        const u32 gb = f32_bits(e4m3_decode(E4M3{u8(c)}));
        check(gb == oracle_e4m3_decode_bits(u8(c)), "E4M3 decode table");
    }
    for (int m = 0; m <= 126; ++m) {
        const float f = float(e4m3_mag_d(m));
        const u8 c = oracle_e4m3_encode(f);
        check(e4m3_encode(f).code == c, "E4M3 encode on grid");
    }
    for (int m = 0; m <= 125; ++m) {
        const float a = float(e4m3_mag_d(m));
        const float b = float(e4m3_mag_d(m + 1));
        const float mid = (a + b) * 0.5f;
        for (float v : {mid, std::nextafter(mid, 0.0f), std::nextafter(mid, 1000.0f),
                        -mid, -std::nextafter(mid, 0.0f)}) {
            check(e4m3_encode(v).code == oracle_e4m3_encode(v), "E4M3 midpoint encode");
        }
    }
    for (u32 i = 0; i < 200000u; ++i) {
        const u32 u = rnd32() ^ (rnd32() << 16u);
        const float v = bits_f32(u);
        check(e4m3_encode(v).code == oracle_e4m3_encode(v), "E4M3 random encode");
    }
    check(e4m3_encode(448.0f).code == 0x7Eu, "448 -> 0x7e");
    check(e4m3_encode(448.0001f).code == 0x7Fu, "above 448 -> NaN code");
    check(e4m3_encode(-448.0f).code == 0xFEu, "-448 -> 0xfe");
    check(e4m3_encode(std::numeric_limits<float>::infinity()).code == 0x7Fu,
          "inf -> 0x7f");
    check(e4m3_encode(std::numeric_limits<float>::quiet_NaN()).code == 0x7Fu,
          "nan -> 0x7f");
    check(is_a139_asc(e8m0_to_a139_asc(E8M0Scale{0u})) &&
              is_a139_asc(e8m0_to_a139_asc(E8M0Scale{127u})) &&
              is_a139_asc(e8m0_to_a139_asc(E8M0Scale{254u})) &&
              !is_a139_asc(0.0f) && !is_a139_asc(-1.0f) &&
              !is_a139_asc(std::numeric_limits<float>::infinity()),
          "typed scale converts to valid A139 scale");
    check(f32_bits(e4m3_decode(E4M3{0x80u})) == 0x80000000u, "-0 decode");
    check(f32_bits(e4m3_decode(E4M3{0x7Fu})) == canon_nan_bits(), "nan decode");
    for (u32 c = 0; c < 127u; ++c) {
        const float f = e4m3_decode(E4M3{u8(c)});
        check(e4m3_encode(f).code == u8(c), "E4M3 encode/decode roundtrip");
    }

    g_ctx = "activation";
    check(routed_activation_bf16(0.0f) == 0x0000u, "act 0");
    check(routed_activation_bf16(-1.0f) == 0x0000u, "act negative -> +0");
    check(routed_activation_bf16(-0.0f) == 0x0000u, "act -0 -> +0");
    check(routed_activation_bf16(std::numeric_limits<float>::quiet_NaN()) == 0x7FC0u,
          "act NaN canonical");
    check(routed_activation_bf16(10000.0f) == 0x4380u, "act clamp max 256");
    check(routed_activation_bf16(std::numeric_limits<float>::infinity()) == 0x4380u,
          "act +inf clamps to 256");
    check(routed_activation_bf16(-std::numeric_limits<float>::infinity()) == 0x0000u,
          "act -inf -> +0");
    float prev = 0.0f;
    for (int i = 0; i < 4000; ++i) {
        const float acc = -20.0f + 0.01f * float(i);
        const float v = bf16_to_f32(routed_activation_bf16(acc));
        check(v >= prev - 1e-6f, "activation monotone");
        check(!(v < 0.0f) || v != v, "activation nonnegative or NaN");
        prev = v;
    }

    g_ctx = "quantizer";
    {
        u16 bf[32]{};
        E8M0Scale sc{};
        E4M3 codes[32];
        float dec[32];
        u32 active = 0u;
        bool nf = false;
        quantize_bf16_group(bf, 32u, sc, codes, dec, active, nf);
        check(sc.code == 0u && active == 0u && !nf, "zero group quantized");
        for (u32 j = 0; j < 32u; ++j) {
            check(codes[j].code == 0u, "zero code");
            check(f32_bits(dec[j]) == 0u, "zero decoded +0");
        }
    }
    {
        u16 bf[32]{};
        bf[0] = 0x4380u;  // 256
        bf[1] = oracle_bf16_rne(std::ldexp(1.0f, -10));  // half min E4M3 -> tie to 0
        bf[2] = oracle_bf16_rne(std::ldexp(1.0f, -9));   // min E4M3 subnormal
        bf[3] = 0x0001u;  // tiny nonzero -> E4M3 zero
        bf[31] = 0x4380u; // tail lane ignored when used=4
        E8M0Scale sc{};
        E4M3 codes[32];
        float dec[32];
        u32 active = 0u;
        bool nf = false;
        quantize_bf16_group(bf, 4u, sc, codes, dec, active, nf);
        check(sc.code == 127u, "peak 256 -> E8M0 127");
        check((active & 1u) != 0u, "peak lane active");
        check((active & 2u) == 0u, "2^-10 rounds to E4M3 zero -> inactive");
        check((active & 4u) != 0u, "2^-9 active");
        check((active & 8u) == 0u, "bf16 min subnormal rounds to zero");
        check((active >> 4u) == 0u, "tail bits zero");
        check(codes[1].code == 0u && f32_bits(dec[1]) == 0u, "rounded zero code");
        check(codes[31].code == 0u && f32_bits(dec[31]) == 0u, "tail decoded +0");
        check(!nf, "finite group no nf");
    }
    {
        u16 bf[32]{};
        bf[0] = 0x7FC0u;  // NaN activation
        bf[1] = 0x4380u;
        E8M0Scale sc{};
        E4M3 codes[32];
        float dec[32];
        u32 active = 0u;
        bool nf = false;
        quantize_bf16_group(bf, 2u, sc, codes, dec, active, nf);
        check((active & 1u) != 0u, "NaN active bit");
        check(codes[0].code == 0x7Fu, "NaN E4M3 code");
        check(f32_bits(dec[0]) == canon_nan_bits(), "NaN decoded canonical");
        check(nf, "NaN flagged");
    }
    // Exhaustive-ish quantizer oracle check over random BF16 group values.
    for (u32 trial = 0; trial < 2000u; ++trial) {
        u16 bf[32];
        const u32 used = 1u + (rnd32() % 32u);
        for (u32 j = 0; j < 32u; ++j) {
            const float v = rnd_unit();
            bf[j] = oracle_bf16_rne(v * float(1u + rnd32() % 300u));
        }
        E8M0Scale sc1{}, sc2{};
        E4M3 c1[32];
        u8 c2[32];
        float d1[32], d2[32];
        u32 a1 = 0, a2 = 0;
        bool n1 = false, n2 = false;
        quantize_bf16_group(bf, used, sc1, c1, d1, a1, n1);
        oracle_quantize_group(bf, used, sc2, c2, d2, a2, n2);
        check(sc1.code == sc2.code && a1 == a2 && n1 == n2, "quantizer scalar parity");
        for (u32 j = 0; j < 32u; ++j) {
            check(c1[j].code == c2[j], "quantizer code parity");
            check(f32_bits(d1[j]) == f32_bits(d2[j]), "quantizer decode parity");
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: synthetic K tail, skipped tail slot, fusion stats, alias, guards.
// ---------------------------------------------------------------------------
struct TailFixture {
    Shape sh{};
    RouteTable rt{};
    ResidentMap map{};
    Plan plan{};
    Hmnl h;
    BridgeAlloc al;
    Bufs b{};
    void build(const std::vector<int32_t>& ids, u32 M, u32 tk, u32 experts, u32 Rlay,
               u32 epoch, u32 Nw1, u32 Kw1, u32 Nw2, u32 Klive, bool fill_hmnl = true) {
        rt = RouteTable{};
        check(build_route_table(ids.data(), M, tk, experts, rt) == kOk, "route build");
        check(make_shape_ex(Nw1, Kw1, Nw2, Klive, M, tk, experts, rt.U, Rlay, sh) == kOk,
              "tail shape");
        identity_resident_map(experts, Rlay, map);
        check(plan_slots(sh, rt, map, plan, epoch) == kOk, "tail plan");
        if (fill_hmnl) h.init(Rlay, Nw2, sh.G);
        al.alloc(sh);
        b = al.b(h.data());
    }
};

static void test_tail_producer_and_consumer() {
    g_ctx = "tail_producer";
    TailFixture f;
    // G=3, Nw1=96, Kw1=64, Nw2=65 (odd row tail), K_live=70 (last group used=6),
    // S=3 with -1 in the middle, U=2, Rlay=2, epoch=7.
    f.build({0, -1, 1}, 1, 3, 4, 2, 7, 96, 64, 65, 70);
    check(f.plan.S == 3 && f.plan.U == 2 && f.plan.active_slots == 2 &&
              f.plan.skipped_mask == (1u << 1),
          "tail plan slots");
    check(f.plan.slot[0].route_z == 0 && f.plan.slot[0].record == 0 &&
              f.plan.slot[2].route_z == 1 && f.plan.slot[2].record == 1,
          "tail plan identity");
    check(f.plan.slot[0].epoch == 7 && f.plan.rec[1] == kRecInactive,
          "epoch/sentinel");
    // Static force mask: record0 group1 bit2; record1 group2 bit3 + tail bit20
    // (bit20 must be stripped by producer for K_live tail used=6).
    u32* fs = f.al.fs.p<u32>();
    std::memset(fs, 0, f.al.fs.size);
    fs[0 * 3 + 0] = 1u;              // force-only bit on zero activation lane
    fs[0 * 3 + 1] = 1u << 2;
    fs[1 * 3 + 2] = (1u << 3) | (1u << 20);
    // Raw accumulator: active rows finite + NaNs in tail/padding (not read).
    float* raw = f.al.raw.p<float>();
    for (u32 s = 0; s < f.sh.S; ++s) {
        for (u32 k = 0; k < f.sh.Nw1; ++k) {
            if (s == 1) {
                raw[s * f.sh.Nw1 + k] = bits_f32(canon_nan_bits());
            } else if (k >= f.sh.K_live) {
                raw[s * f.sh.Nw1 + k] = bits_f32(canon_nan_bits());
            } else if (k % 5 == 0) {
                raw[s * f.sh.Nw1 + k] = 0.0f;
            } else {
                raw[s * f.sh.Nw1 + k] =
                    (s == 0 ? 1.0f : 50.0f) * float((k % 7) + 1) / 7.0f *
                    (float((k % 3) + 1));
            }
        }
    }
    std::vector<u8> raw_copy(f.al.raw.size);
    std::memcpy(raw_copy.data(), f.al.raw.raw, f.al.raw.size);
    std::memset(f.al.ybuf.raw, 0xA5, f.al.ybuf.cap);
    std::memset(f.al.w2err.raw, 0xA5, f.al.w2err.cap);

    ProduceStats st{};
    check(produce_bridge(f.sh, f.plan, f.b, &st, false) == kOk, "tail produce");
    check(*f.b.prod_err == kProdOk, "tail prod err clean");
    check(st.slots_active == 2u && st.slots_skipped == 1u, "stats slots");
    check(st.raw_reads == 2u * 70u, "stats raw reads once per active live element");
    check(st.act_writes == 3u * 96u, "stats act writes all slots once");
    check(st.scale_writes == 3u * 3u, "stats scale writes");
    check(st.mask_words_written == 3u * 2u * 3u, "stats mask words");
    check(st.force_words_read == 2u * 3u, "stats force reads");
    check(st.groups == 2u * 3u, "stats groups");
    check(st.raw_bytes == 140u * 4u && st.act_bytes == 288u * 4u &&
              st.scale_bytes == 9u && st.mask_bytes == 18u * 4u,
          "stats bytes");
    std::printf("TAIL_PRODUCER_STATS active=%llu skipped=%llu raw_bytes=%llu "
                "act_bytes=%llu scale_bytes=%llu mask_bytes=%llu\n",
                (unsigned long long)st.slots_active,
                (unsigned long long)st.slots_skipped,
                (unsigned long long)st.raw_bytes,
                (unsigned long long)st.act_bytes,
                (unsigned long long)st.scale_bytes,
                (unsigned long long)st.mask_bytes);
    check(f.al.guards_ok(), "tail output guards");
    check(std::memcmp(raw_copy.data(), f.al.raw.raw, f.al.raw.size) == 0,
          "raw input untouched (including tail NaNs)");
    for (size_t i = 0; i < f.al.ybuf.size; ++i)
        check(f.al.ybuf.u8p()[i] == 0xA5u, "producer does not touch y");
    for (size_t i = 0; i < f.al.w2err.size; ++i)
        check(f.al.w2err.u8p()[i] == 0xA5u, "producer does not touch w2_err");
    check(validate_bridge(f.sh, f.plan, f.b, false, true) == kOk,
          "tail validate full");
    check((validate_bridge(f.sh, f.plan, f.b, true, false) & kShape) != 0u,
          "whole requirement rejects tail shape");
    verify_against_oracle(f.sh, f.plan, f.b, fs, false);
    // Tail mask bits and skipped row clearing.
    const u32 z0 = f.plan.slot[0].route_z;
    const u32 z1 = f.plan.slot[2].route_z;
    const u32 g2 = f.sh.G - 1u;
    check((f.al.active.p<u32>()[z0 * f.sh.G] & 1u) == 0u &&
              (f.al.force.p<u32>()[z0 * f.sh.G] & 1u) != 0u &&
              (f.al.uni.p<u32>()[z0 * f.sh.G] & 1u) != 0u,
          "force-only bit survives in union");
    check(f.al.force.p<u32>()[z1 * f.sh.G + g2] == (1u << 3),
          "force tail bit20 stripped");
    check(f.al.active.p<u32>()[z1 * f.sh.G + g2] < (1u << 6),
          "active tail bits clear");
    const u32* rec = f.al.rec.p<u32>();
    const u32* ep = f.al.epoch.p<u32>();
    check(rec[0] == rec_pack(0u, 0u) && rec[2] == rec_pack(1u, 1u) &&
              rec[1] == kRecInactive,
          "tail slot recs");
    check(ep[0] == 7u && ep[1] == 7u && ep[2] == 7u, "tail epochs");
    for (u32 k = 0; k < f.sh.Nw1; ++k)
        check(f.al.act.p<float>()[1 * f.sh.Nw1 + k] == 0.0f, "skipped act +0");
    for (u32 g = 0; g < f.sh.G; ++g)
        check(f.al.scale.p<E8M0Scale>()[1 * f.sh.G + g].code == 0u,
              "skipped scale 0");

    // Ordered dense vs zero-skip parity over all rows/slots/modes.
    g_ctx = "tail_consumer";
    const float* act = f.al.act.p<float>();
    const E8M0Scale* sc = f.al.scale.p<E8M0Scale>();
    const u32* masks = f.al.uni.p<u32>();
    for (int mode = 0; mode < 4; ++mode) {
        g_mode = mode;
        for (u32 s = 0; s < f.sh.S; ++s) {
            if (!f.plan.slot[s].active) continue;
            const u32 z = f.plan.slot[s].route_z;
            const u32 record = f.plan.slot[s].record;
            for (u32 n = 0; n < f.sh.Nw2; ++n) {
                float yd = 0.0f, ys = 0.0f;
                u32 ed = 0, es = 0;
                check(ordered_row(f.h, f.sh, record, s, z, act, sc, masks, n, false,
                                  false, yd, ed),
                      "tail dense valid");
                check(ordered_row(f.h, f.sh, record, s, z, act, sc, masks, n, true,
                                  false, ys, es),
                      "tail skip valid");
                check(ed == 0u && es == 0u, "tail consumer errors");
                check(f32_bits(yd) == f32_bits(ys), "tail dense == zero-skip bits");
            }
        }
        // Skipped slot zero activation gives +0 under either path.
        for (u32 n = 0; n < f.sh.Nw2; ++n) {
            float yd = 1.0f, ys = 1.0f;
            u32 ed = 0, es = 0;
            check(ordered_row(f.h, f.sh, 0u, 1u, 0u, act, sc, masks, n, false, false,
                              yd, ed),
                  "skipped dense valid");
            check(ordered_row(f.h, f.sh, 0u, 1u, 0u, act, sc, masks, n, true, false,
                              ys, es),
                  "skipped skip valid");
            check(ed == 0u && es == 0u && f32_bits(yd) == 0u && f32_bits(ys) == 0u,
                  "skipped slot outputs +0");
        }
    }
    g_mode = 3;

    // In-place act == raw alias must be bit-identical.
    std::vector<float> act_saved(f.al.act.size / 4u);
    std::vector<u8> scale_saved(f.al.scale.size), mask_saved(f.al.uni.size);
    std::memcpy(act_saved.data(), f.al.act.raw, f.al.act.size);
    std::memcpy(scale_saved.data(), f.al.scale.raw, f.al.scale.size);
    std::memcpy(mask_saved.data(), f.al.active.raw, f.al.active.size);
    Bufs alias = f.b;
    alias.raw = f.al.raw.raw;
    alias.act = f.al.raw.raw;  // in-place
    check(produce_bridge(f.sh, f.plan, alias, nullptr, false) == kOk, "alias produce");
    check(std::memcmp(act_saved.data(), f.al.raw.raw, f.al.raw.size) == 0,
          "in-place act matches separate buffer");
    check(std::memcmp(scale_saved.data(), f.al.scale.raw, f.al.scale.size) == 0 &&
              std::memcmp(mask_saved.data(), f.al.active.raw, f.al.active.size) == 0,
          "in-place scale/mask identical");
    check(f.al.guards_ok(), "in-place guards");

    // Tail and stale negative controls.
    g_ctx = "tail_negative";
    // Mask tail bit set.
    u32* am = f.al.active.p<u32>();
    u32* fm = f.al.force.p<u32>();
    u32* um = f.al.uni.p<u32>();
    const u32 tail_word = 0u * f.sh.G + (f.sh.G - 1u);
    u32 save_a = am[tail_word];
    am[tail_word] = save_a | (1u << 20);
    check((verify_bridge_outputs(f.sh, f.plan, f.b, false) & kTail) != 0u,
          "mask tail bit rejected");
    {
        float yd = 0; u32 ed = 0;
        check(!ordered_row(f.h, f.sh, 0u, 0u, 0u, f.al.act.p<float>(),
                           f.al.scale.p<E8M0Scale>(), f.al.active.p<u32>(), 0u,
                           false, false, yd, ed),
              "consumer rejects tail mask bit");
        check((ed & W2_ACT) != 0u, "consumer tail activity error");
    }
    am[tail_word] = save_a;
    // Tail act nonzero.
    float* act_mut = f.al.act.p<float>();
    const float save_x = act_mut[0 * f.sh.Nw1 + (f.sh.G - 1u) * 32u + 7u];
    act_mut[0 * f.sh.Nw1 + (f.sh.G - 1u) * 32u + 7u] = 1.0f;
    check((verify_bridge_outputs(f.sh, f.plan, f.b, false) & kTail) != 0u,
          "tail act nonzero rejected");
    act_mut[0 * f.sh.Nw1 + (f.sh.G - 1u) * 32u + 7u] = save_x;
    // Union mismatch.
    u32 save_u = um[0];
    um[0] = save_u ^ 1u;
    check((verify_bridge_outputs(f.sh, f.plan, f.b, false) & kData) != 0u,
          "union mismatch rejected");
    um[0] = save_u;
    // Scale 255 on active slot rejected.
    E8M0Scale* scm = f.al.scale.p<E8M0Scale>();
    E8M0Scale save_sc = scm[0];
    scm[0] = E8M0Scale{255u};
    check((verify_bridge_outputs(f.sh, f.plan, f.b, false) & kScale) != 0u,
          "scale 255 rejected");
    {
        float yd = 0; u32 ed = 0;
        check(!ordered_row(f.h, f.sh, 0u, 0u, 0u, f.al.act.p<float>(),
                           f.al.scale.p<E8M0Scale>(), f.al.uni.p<u32>(), 0u,
                           false, false, yd, ed),
              "consumer rejects scale255");
        check((ed & W2_SCALE) != 0u, "consumer scale error");
    }
    scm[0] = save_sc;
    (void)fm;
    check(validate_bridge(f.sh, f.plan, f.b, false, true) == kOk,
          "tail restored after negatives");
}

// ---------------------------------------------------------------------------
// Test 3: full whole expert (G=224, Nw1=7168, Nw2=1536), shared-route slots,
// slot-specific scales, ordered dense/zero-skip, and old-input detection.
// ---------------------------------------------------------------------------
static void test_full_whole_expert_producer() {
    g_ctx = "whole_shape";
    Shape sh{};
    u32 detail = 0;
    check(make_shape(2400, 1536, 1536, 4, 10, 512, 36, 512, sh, &detail) == kShape,
          "old rank0 K-shard rejected");
    check(make_shape(2368, 1536, 1536, 4, 10, 512, 36, 512, sh, &detail) == kShape,
          "old rank2 K-shard rejected");
    check(make_shape(2304, 1536, 1536, 4, 10, 512, 36, 512, sh, &detail) == kShape,
          "old rank3 K-shard rejected");
    check(make_whole_shape(4, 10, 512, 36, 171, sh, &detail) == kOk,
          "whole 171 resident shape");
    check(sh.Nw1 == 7168u && sh.Kw1 == 1536u && sh.Nw2 == 1536u && sh.G == 224u &&
              sh.Gw1 == 48u && sh.K_live == 7168u && sh.ss == 1536u &&
              sh.cs == 768u && sh.stride == 26112u && sh.rec_bytes == 5849216u &&
              sh.S == 40u,
          "whole geometry constants");

    // Native rank split 171/171/170: rank1 owns experts 171..341 -> records 0..170.
    RouteTable rt{};
    // Build a real 40-slot route using only resident experts 171..206 (rank1).
    std::vector<int32_t> ids;
    for (u32 m = 0; m < 4; ++m) {
        for (u32 j = 0; j < 10; ++j) {
            if (j < 2) {
                // token pair (0,1) shares 171,172; pair (2,3) shares 173,174
                ids.push_back(int32_t(171u + (m / 2u) * 2u + j));
            } else {
                // 32 disjoint local experts 175..206
                ids.push_back(int32_t(175u + m * 8u + (j - 2u)));
            }
        }
    }
    check(build_route_table(ids.data(), 4, 10, 512, rt) == kOk, "whole route build");
    check(rt.U == 36u && rt.S == 40u, "whole route U=36 S=40");
    ResidentMap map{};
    map.n = 512u;
    for (u32 i = 0; i < kMaxExperts; ++i) map.record[i] = kNoRecord;
    for (u32 r = 0; r < 171u; ++r) map.record[171u + r] = r;
    Plan p{};
    check(plan_slots(sh, rt, map, p, 11) == kOk, "whole rank1 plan");
    check(p.C_hist[2] == 4u && p.C_hist[1] == 32u && p.active_slots == 40u,
          "whole rank1 C histogram");
    check(p.slot[0].expert_id == 171u && p.slot[0].record == 0u &&
              p.slot[10].expert_id == 171u && p.slot[10].record == 0u &&
              p.slot[0].route_z == p.slot[10].route_z,
          "shared expert same route/record across tokens");
    // Non-resident route expert fails fast.
    {
        RouteTable bad{};
        const std::vector<int32_t> nrids = {0, 1};
        check(build_route_table(nrids.data(), 1, 2, 512, bad) == kOk, "nonres route");
        Shape bsh{};
        check(make_whole_shape(1, 2, 512, 2, 171, bsh) == kOk, "nonres shape");
        Plan bp{};
        check(plan_slots(bsh, bad, map, bp, 1) == kRec, "nonresident expert rejected");
    }

    g_ctx = "whole_producer";
    // Smaller resident rank for host memory: 3 whole records, M=2 top_k=2,
    // one shared expert across two slots (U=3, S=4).
    Shape fsh{};
    RouteTable frt{};
    const std::vector<int32_t> fids = {171, 172, 171, 173};
    check(build_route_table(fids.data(), 2, 2, 512, frt) == kOk, "whole fixture route");
    check(frt.U == 3u && frt.S == 4u, "whole fixture U3 S4");
    check(make_whole_shape(2, 2, 512, 3, 3, fsh) == kOk, "whole fixture shape");
    ResidentMap fmap{};
    fmap.n = 512u;
    for (u32 i = 0; i < kMaxExperts; ++i) fmap.record[i] = kNoRecord;
    fmap.record[171] = 0u;
    fmap.record[172] = 1u;
    fmap.record[173] = 2u;
    Plan fp{};
    check(plan_slots(fsh, frt, fmap, fp, 3) == kOk, "whole fixture plan");
    check(fp.slot[0].route_z == 0 && fp.slot[2].route_z == 0 &&
              fp.slot[0].record == 0 && fp.slot[2].record == 0 &&
              fp.slot[1].record == 1 && fp.slot[3].record == 2,
          "whole fixture slots");
    Hmnl h;
    h.init(3u, 1536u, 224u);
    BridgeAlloc al;
    al.alloc(fsh);
    std::memset(al.fs.raw, 0, al.fs.size);  // all default weight codes/scales finite
    Bufs b = al.b(h.data());
    // Raw accumulators: slot0 vs slot2 share expert/route but have different
    // group peaks, proving per-slot typed scale identity (not per-route).
    float* raw = al.raw.p<float>();
    for (u32 s = 0; s < fsh.S; ++s) {
        for (u32 k = 0; k < fsh.Nw1; ++k) {
            const float base = (s == 0u) ? 0.5f : (s == 2u ? 300.0f
                                                          : (s == 1u ? 2.0f : 100.0f));
            float v = base * float((k % 5u) + 1u) / 5.0f;
            if (k % 11u == 0u) v = 0.0f;
            if (k % 13u == 0u) v = -v;
            raw[size_t(s) * fsh.Nw1 + k] = v;
        }
    }
    ProduceStats st{};
    check(produce_bridge(fsh, fp, b, &st, true) == kOk, "whole produce");
    check(*b.prod_err == kProdOk, "whole prod clean");
    check(st.slots_active == 4u && st.slots_skipped == 0u, "whole stats slots");
    check(st.raw_reads == 4u * 7168u && st.act_writes == 4u * 7168u,
          "whole stats tensor single pass");
    check(st.scale_writes == 4u * 224u && st.force_words_read == 3u * 224u &&
              st.mask_words_written == 3u * 3u * 224u && st.groups == 3u * 224u,
          "whole stats metadata");
    check(st.raw_bytes == 4u * 7168u * 4u && st.act_bytes == 4u * 7168u * 4u &&
              st.scale_bytes == 4u * 224u &&
              st.mask_bytes == 3u * 3u * 224u * 4u,
          "whole stats bytes");
    std::printf("WHOLE_PRODUCER_STATS slots=%llu groups=%llu raw_bytes=%llu "
                "act_bytes=%llu scale_bytes=%llu mask_bytes=%llu "
                "mask_words=%llu force_words=%llu\n",
                (unsigned long long)st.slots_active,
                (unsigned long long)st.groups,
                (unsigned long long)st.raw_bytes,
                (unsigned long long)st.act_bytes,
                (unsigned long long)st.scale_bytes,
                (unsigned long long)st.mask_bytes,
                (unsigned long long)st.mask_words_written,
                (unsigned long long)st.force_words_read);
    check(al.guards_ok(), "whole output guards");
    check(validate_bridge(fsh, fp, b, true, true) == kOk, "whole validate full");
    verify_against_oracle(fsh, fp, b, al.fs.p<u32>(), true);
    // Per-slot scale identity for shared route z=0.
    const E8M0Scale* sc = al.scale.p<E8M0Scale>();
    bool slot_scales_differ = false;
    for (u32 g = 0; g < fsh.G; ++g) {
        if (sc[0 * fsh.G + g].code != sc[2 * fsh.G + g].code) slot_scales_differ = true;
        check(are_a139_ok(sc[0 * fsh.G + g]) && are_a139_ok(sc[2 * fsh.G + g]),
              "typed scale A139 convertible");
    }
    check(slot_scales_differ, "shared route slots keep distinct per-slot scales");
    // Consumer ordered dense == zero-skip on sampled rows, all modes.
    g_ctx = "whole_consumer";
    const float* act = al.act.p<float>();
    const u32* masks = al.uni.p<u32>();
    const u32 sample_rows[] = {0u, 1u, 2u, 3u, 64u, 65u, 127u, 128u, 1535u};
    for (int mode = 0; mode < 4; ++mode) {
        g_mode = mode;
        for (u32 s = 0; s < fsh.S; ++s) {
            const u32 z = fp.slot[s].route_z;
            const u32 record = fp.slot[s].record;
            for (u32 n : sample_rows) {
                float yd = 0.0f, ys = 0.0f;
                u32 ed = 0, es = 0;
                check(ordered_row(h, fsh, record, s, z, act, sc, masks, n, false,
                                  false, yd, ed),
                      "whole dense valid");
                check(ordered_row(h, fsh, record, s, z, act, sc, masks, n, true,
                                  false, ys, es),
                      "whole skip valid");
                check(ed == 0u && es == 0u, "whole consumer error");
                check(f32_bits(yd) == f32_bits(ys), "whole dense == zero-skip bits");
            }
        }
    }
    g_mode = 3;
    // Stale/misindexed scale negative: slot0 using slot2's scale changes bits.
    {
        std::vector<E8M0Scale> bad_scale(size_t(fsh.S) * fsh.G);
        std::memcpy(bad_scale.data(), sc, bad_scale.size() * sizeof(E8M0Scale));
        for (u32 g = 0; g < fsh.G; ++g) bad_scale[0 * fsh.G + g] = sc[2 * fsh.G + g];
        bool diff = false;
        for (u32 n : sample_rows) {
            float good = 0.0f, bad = 0.0f;
            u32 eg = 0, eb = 0;
            check(ordered_row(h, fsh, 0u, 0u, 0u, act, sc, masks, n, false, false,
                              good, eg),
                  "slot scale good");
            check(ordered_row(h, fsh, 0u, 0u, 0u, act, bad_scale.data(), masks, n,
                              false, false, bad, eb),
                  "slot scale bad");
            if (eg != eb || f32_bits(good) != f32_bits(bad)) diff = true;
        }
        check(diff, "misindexed route-z scale changes consumer bits/status");
    }
    // Stale plan/record: map slot0 to expert 172 record1 and validate old outputs.
    {
        std::vector<int32_t> stale_ids = {172, 171, 171, 173};
        RouteTable srt{};
        check(build_route_table(stale_ids.data(), 2, 2, 512, srt) == kOk,
              "stale route build");
        Shape ssh{};
        check(make_whole_shape(2, 2, 512, 3, 3, ssh) == kOk, "stale shape");
        Plan sp{};
        check(plan_slots(ssh, srt, fmap, sp, 4) == kOk, "stale plan");
        const u32 verr = validate_bridge(fsh, sp, b, true, true);
        check((verr & (kRec | kStale)) != 0u, "stale rec against new plan rejected");
        check(produce_bridge(fsh, sp, b, nullptr, true) == kOk, "stale plan reproduce");
        check(validate_bridge(fsh, sp, b, true, true) == kOk,
              "new plan outputs validate after reproduce");
        verify_against_oracle(fsh, sp, b, al.fs.p<u32>(), true);
    }
    // Old raw mid in the act buffer must be rejected by full verification.
    {
        float* am = al.act.p<float>();
        const float save = am[0];
        am[0] = 0.1234567f;  // not on the E4M3 grid
        check((verify_bridge_outputs(fsh, fp, b, true) & kData) != 0u,
              "non-E4M3 raw value in act rejected");
        am[0] = save;
    }
}

// ---------------------------------------------------------------------------
// Test 4: old-input counterexamples (raw F32 mid, constant asc=1) and a
// positive conditional control on the exact E4M3 grid.
// ---------------------------------------------------------------------------
struct OneGroupFixture {
    Shape sh{};
    RouteTable rt{};
    ResidentMap map{};
    Plan plan{};
    Hmnl h;
    BridgeAlloc al;
    Bufs b{};
    void build() {
        rt = RouteTable{};
        std::vector<int32_t> ids = {0};
        check(build_route_table(ids.data(), 1, 1, 1, rt) == kOk, "one route");
        check(make_shape_ex(32, 32, 1, 32, 1, 1, 1, 1, 1, sh) == kOk, "one shape");
        identity_resident_map(1, 1, map);
        check(plan_slots(sh, rt, map, plan, 1) == kOk, "one plan");
        h.init(1, 1, 1);
        al.alloc(sh);
        std::memset(al.fs.raw, 0, al.fs.size);
        b = al.b(h.data());
    }
    void set_uniform_raw(float v) {
        float* raw = al.raw.p<float>();
        for (u32 k = 0; k < sh.Nw1; ++k) raw[k] = v;
    }
    void produce() {
        check(produce_bridge(sh, plan, b, nullptr, false) == kOk, "one produce");
    }
};

static void test_old_input_counterexamples() {
    g_ctx = "old_input";
    OneGroupFixture f;
    f.build();
    const u32 z = f.plan.slot[0].route_z;
    const u32 record = f.plan.slot[0].record;
    // Old raw-mid consumer input: research F32 relu2 and constant asc=1.0.
    auto old_term = [&](float& out, u32& err) {
        float old_act[32];
        u32 old_mask = 0u;
        const float* raw = f.al.raw.p<float>();
        for (u32 k = 0; k < 32u; ++k) {
            old_act[k] = research_f32_relu2(raw[k]);
            if ((f32_bits(old_act[k]) & 0x7FFFFFFFu) != 0u) old_mask |= (1u << k);
        }
        E8M0Scale old_scale[1] = {E8M0Scale{127u}};
        return ordered_row(f.h, f.sh, record, 0u, z, old_act, old_scale, &old_mask,
                           0u, false, false, out, err);
    };
    const float candidates[] = {
        0.03125f, 0.1f, 0.5f, 1.0f, 2.0f, 3.0f, 7.0f, 10.0f, 25.0f, 100.0f,
        bf16_to_f32(0x3E1Fu), bf16_to_f32(0x3F80u), -1.0f, -3.0f};
    bool found_raw_diff = false;
    bool found_asc1_diff = false;
    float first_acc = 0.0f;
    float first_old = 0.0f, first_ref = 0.0f;
    u8 first_scale = 0u;
    for (float acc : candidates) {
        f.set_uniform_raw(acc);
        f.produce();
        const u32 errp = validate_bridge(f.sh, f.plan, f.b, false, true);
        // Nonfinite/negative raw may flag or map to zero; skip error cases here.
        if (errp != kOk) continue;
        float yo = 0.0f, yr = 0.0f;
        u32 eo = 0u, er = 0u;
        const bool ok_old = old_term(yo, eo);
        const bool ok_ref =
            ordered_row(f.h, f.sh, record, 0u, z, f.al.act.p<float>(),
                        f.al.scale.p<E8M0Scale>(), f.al.uni.p<u32>(), 0u, false,
                        false, yr, er);
        check(ok_ref && er == 0u, "official single-group consumer");
        const bool diff =
            (!ok_old) || (eo != 0u) || (f32_bits(yo) != f32_bits(yr));
        if (diff) {
            if (!found_raw_diff) {
                first_acc = acc;
                first_old = yo;
                first_ref = yr;
                first_scale = f.al.scale.p<E8M0Scale>()[0].code;
            }
            found_raw_diff = true;
        }
        if (f.al.scale.p<E8M0Scale>()[0].code != 127u && diff)
            found_asc1_diff = true;
    }
    check(found_raw_diff, "raw F32 mid changes W2 bits vs official E4M3 contract");
    check(found_asc1_diff, "constant asc=1 changes W2 bits when E8M0 scale != 1");
    std::printf("OLD_INPUT_COUNTEREXAMPLE raw_mid_acc=%.6f old_bits=0x%08x "
                "official_bits=0x%08x official_scale=%u bits_differ=1\n",
                double(first_acc), f32_bits(first_old), f32_bits(first_ref),
                unsigned(first_scale));

    // Positive control: saturated activation 256 is exactly on the E4M3 grid
    // and yields E8M0 scale 127, so raw mid happens to equal the official input.
    f.set_uniform_raw(10000.0f);
    f.produce();
    check(f.al.scale.p<E8M0Scale>()[0].code == 127u, "positive control scale 1.0");
    for (u32 k = 0; k < 32u; ++k) {
        check(f32_bits(f.al.act.p<float>()[k]) == f32_bits(256.0f),
              "positive control decoded 256");
        check(f32_bits(research_f32_relu2(10000.0f)) == f32_bits(256.0f),
              "positive control raw mid 256");
    }
    check(f.al.active.p<u32>()[z] == 0xFFFFFFFFu, "positive control mask full");
    float yo = 0.0f, yr = 0.0f;
    u32 eo = 0u, er = 0u;
    check(old_term(yo, eo), "positive old consumer valid");
    check(ordered_row(f.h, f.sh, record, 0u, z, f.al.act.p<float>(),
                      f.al.scale.p<E8M0Scale>(), f.al.uni.p<u32>(), 0u, false,
                      false, yr, er),
          "positive official consumer valid");
    check(eo == 0u && er == 0u && f32_bits(yo) == f32_bits(yr),
          "positive control raw mid == official bits only on exact grid/unit scale");

    // Post-E4M3 rounding-point counterexample: lane0 peak 256; lane1 activation
    // 2^-10 is nonzero before quantization but rounds to E4M3 zero (tie even).
    {
        float* raw = f.al.raw.p<float>();
        for (u32 k = 0; k < 32u; ++k) raw[k] = 0.0f;
        raw[0] = 10000.0f;
        raw[1] = 0.03125f;
        f.produce();
        const u32 m = f.al.active.p<u32>()[z];
        check((m & 1u) != 0u, "peak lane active");
        check((m & 2u) == 0u, "pre-round tiny lane cleared after E4M3 rounding");
        check(f32_bits(f.al.act.p<float>()[1]) == 0u,
              "rounded tiny lane decoded +0");
        const u16 bf1 = ref_activation_bf16(0.03125f);
        check((f32_bits(bf16_to_f32(bf1)) & 0x7FFFFFFFu) != 0u,
              "tiny raw lane nonzero before E4M3 rounding");
        check(f.al.scale.p<E8M0Scale>()[0].code == 127u,
              "peak 256 group scale 127");
        std::printf("POST_E4M3_ROUNDING peak_lane_active=1 tiny_lane_active=0 "
                    "raw_tiny_bf16=0x%04x scale_code=%u\n",
                    unsigned(bf1),
                    unsigned(f.al.scale.p<E8M0Scale>()[0].code));
    }

    // Old raw act not on the E4M3 grid is rejected by verification.
    {
        float* raw = f.al.raw.p<float>();
        for (u32 k = 0; k < 32u; ++k) raw[k] = 1.0f;
        f.produce();
        const float save = f.al.act.p<float>()[0];
        f.al.act.p<float>()[0] = research_f32_relu2(1.0f);
        if (f32_bits(f.al.act.p<float>()[0]) == f32_bits(save)) {
            f.al.act.p<float>()[0] = 0.1234567f;
        }
        check((verify_bridge_outputs(f.sh, f.plan, f.b, false) & kData) != 0u,
              "old raw mid rejected in act buffer");
        f.al.act.p<float>()[0] = save;
    }
}

// ---------------------------------------------------------------------------
// Test 5: stale records/epochs, skipped slots, route changes, and W2 effect.
// ---------------------------------------------------------------------------
static void test_stale_records_and_skips() {
    g_ctx = "stale_records";
    TailFixture f;
    f.build({0, -1, 1}, 1, 3, 4, 2, 7, 96, 64, 65, 70);
    u32* fs = f.al.fs.p<u32>();
    std::memset(fs, 0, f.al.fs.size);
    fs[0 * 3 + 0] = 1u << 1;
    fs[1 * 3 + 2] = 1u << 4;
    float* raw = f.al.raw.p<float>();
    for (u32 s = 0; s < f.sh.S; ++s)
        for (u32 k = 0; k < f.sh.Nw1; ++k) {
            if (s == 1) {
                raw[s * f.sh.Nw1 + k] = bits_f32(canon_nan_bits());
            } else if (k >= f.sh.K_live) {
                raw[s * f.sh.Nw1 + k] = bits_f32(canon_nan_bits());
            } else {
                raw[s * f.sh.Nw1 + k] = (s == 0 ? 1.5f : 20.0f) * float((k % 4) + 1);
            }
        }
    check(produce_bridge(f.sh, f.plan, f.b, nullptr, false) == kOk, "stale base produce");
    check(validate_bridge(f.sh, f.plan, f.b, false, true) == kOk, "stale base validate");

    // Epoch-only change: old outputs are stale even with identical rec values.
    {
        Plan p2{};
        check(plan_slots(f.sh, f.rt, f.map, p2, 8) == kOk, "epoch8 plan");
        check((validate_bridge(f.sh, p2, f.b, false, false) & kStale) != 0u,
              "old epoch detected without deep scan");
        check(produce_bridge(f.sh, p2, f.b, nullptr, false) == kOk,
              "epoch8 produce");
        check(validate_bridge(f.sh, p2, f.b, false, true) == kOk,
              "epoch8 validate");
        f.plan = p2;
    }
    // Route swap: slot0/slot2 map to different experts/records.
    {
        RouteTable rt2{};
        std::vector<int32_t> ids2 = {1, -1, 0};
        check(build_route_table(ids2.data(), 1, 3, 4, rt2) == kOk, "swap route");
        Shape sh2{};
        check(make_shape_ex(96, 64, 65, 70, 1, 3, 4, rt2.U, 2, sh2) == kOk,
              "swap shape");
        Plan p3{};
        check(plan_slots(sh2, rt2, f.map, p3, 9) == kOk, "swap plan");
        const u32 verr = validate_bridge(sh2, p3, f.b, false, true);
        check((verr & (kRec | kStale)) != 0u, "stale rec change detected");
        // Make record0 and record1 weights differ (row0 group0 scale), then
        // check a stale rec reads wrong weights.
        f.h.set_scale(1u, 0u, 0u, 128u);
        check(produce_bridge(sh2, p3, f.b, nullptr, false) == kOk, "swap produce");
        check(validate_bridge(sh2, p3, f.b, false, true) == kOk, "swap validate");
        f.plan = p3;
        // slot0 now uses record1; stale rec pack(0,0) would use record0.
        const u32 s0 = 0u;
        const u32 zn = f.plan.slot[s0].route_z;
        float good = 0.0f, stale = 0.0f;
        u32 eg = 0u, es = 0u;
        check(ordered_row(f.h, sh2, f.plan.slot[s0].record, s0, zn,
                          f.al.act.p<float>(), f.al.scale.p<E8M0Scale>(),
                          f.al.uni.p<u32>(), 0u, false, false, good, eg),
              "fresh record consumer");
        check(ordered_row(f.h, sh2, 0u, s0, zn, f.al.act.p<float>(),
                          f.al.scale.p<E8M0Scale>(), f.al.uni.p<u32>(), 0u, false,
                          false, stale, es),
              "stale record consumer");
        check(eg == 0u && es == 0u && f32_bits(good) != f32_bits(stale),
              "stale record id changes W2 bits");
    }
    // Targeted field mutations on fresh outputs.
    const Shape& sh = f.sh;
    const Plan& p = f.plan;
    u32* rec = f.al.rec.p<u32>();
    u32* ep = f.al.epoch.p<u32>();
    float* act = f.al.act.p<float>();
    E8M0Scale* sc = f.al.scale.p<E8M0Scale>();
    u32* am = f.al.active.p<u32>();
    u32* um = f.al.uni.p<u32>();
    {
        const u32 sav = rec[0];
        rec[0] = sav ^ (1u << 16u);
        check((validate_bridge(sh, p, f.b, false, false) & kRec) != 0u,
              "mutated active rec rejected");
        rec[0] = sav;
    }
    {
        const u32 sav = ep[0];
        ep[0] ^= 1u;
        check((validate_bridge(sh, p, f.b, false, false) & kStale) != 0u,
              "mutated epoch rejected");
        ep[0] = sav;
    }
    {
        const u32 s = 1u;  // skipped slot
        const u32 sav = rec[s];
        rec[s] = rec_pack(0u, 0u);
        check((validate_bridge(sh, p, f.b, false, false) & kRec) != 0u,
              "stale skipped slot rec rejected");
        rec[s] = sav;
    }
    {
        const u32 s = 1u;
        const float sav = act[s * sh.Nw1];
        act[s * sh.Nw1] = 1.0f;
        check((verify_bridge_outputs(sh, p, f.b, false) & kStale) != 0u,
              "dirty skipped act rejected");
        act[s * sh.Nw1] = sav;
        const E8M0Scale savs = sc[s * sh.G];
        sc[s * sh.G] = E8M0Scale{1u};
        check((verify_bridge_outputs(sh, p, f.b, false) & kStale) != 0u,
              "stale skipped scale rejected");
        sc[s * sh.G] = savs;
    }
    {
        // Flip one active mask bit and one union bit.
        const u32 sav = am[0];
        am[0] ^= 1u;
        check((verify_bridge_outputs(sh, p, f.b, false) & kData) != 0u,
              "stale active mask bit rejected");
        am[0] = sav;
        const u32 savu = um[0];
        um[0] ^= 1u;
        check((verify_bridge_outputs(sh, p, f.b, false) & kData) != 0u,
              "stale union mask rejected");
        um[0] = savu;
    }
    check(validate_bridge(sh, p, f.b, false, true) == kOk, "stale restored");
}

// ---------------------------------------------------------------------------
// Test 6: ordered arithmetic and zero-skip negative controls.
// ---------------------------------------------------------------------------
static void test_order_negative_control() {
    g_ctx = "order_control";
    Shape sh{};
    RouteTable rt{};
    std::vector<int32_t> ids = {0};
    check(build_route_table(ids.data(), 1, 1, 1, rt) == kOk, "order route");
    // G=8, K_live=256, Nw1=256, Nw2=1 (row tail handled by HMNL padding).
    check(make_shape_ex(256, 32, 1, 256, 1, 1, 1, 1, 1, sh) == kOk, "order shape");
    ResidentMap map{};
    identity_resident_map(1, 1, map);
    Plan p{};
    check(plan_slots(sh, rt, map, p, 1) == kOk, "order plan");
    Hmnl h;
    h.init(1, 1, 8);
    // group0: +1, group1: +2^24, group2: -2^24, other groups dead.
    h.set_scale(0u, 0u, 1u, 151u);  // weight scale 2^24
    h.set_scale(0u, 0u, 2u, 151u);
    h.set_nibble(0u, 0u, 2u, 0u, 10u);  // -1.0
    std::vector<float> act(size_t(8u) * 32u, 0.0f);
    const float one = e4m3_decode(e4m3_encode(1.0f));
    act[0] = one;
    act[32] = one;
    act[64] = one;
    std::vector<E8M0Scale> sc(8u, E8M0Scale{127u});
    std::vector<u32> masks(8u, 0u);
    masks[0] = 1u;
    masks[1] = 1u;
    masks[2] = 1u;
    float yd = 0.0f, ys = 0.0f, yseq = 0.0f;
    u32 ed = 0u, es = 0u, eseq = 0u;
    u64 skipped_groups = 0u, skipped_lanes = 0u;
    check(ordered_row(h, sh, 0u, 0u, 0u, act.data(), sc.data(), masks.data(), 0u,
                      false, false, yd, ed),
          "ordered dense valid");
    check(ordered_row(h, sh, 0u, 0u, 0u, act.data(), sc.data(), masks.data(), 0u,
                      true, false, ys, es, &skipped_groups, &skipped_lanes),
          "ordered skip valid");
    check(ordered_row(h, sh, 0u, 0u, 0u, act.data(), sc.data(), masks.data(), 0u,
                      false, true, yseq, eseq),
          "sequential control valid");
    check(ed == 0u && es == 0u && eseq == 0u, "order consumer status");
    check(f32_bits(yd) == 0x3F800000u, "ordered result 1.0");
    check(f32_bits(ys) == f32_bits(yd), "zero-skip ordered equals dense");
    check(f32_bits(yseq) == 0x00000000u, "wrong ascending sequential order loses 1.0");
    check(skipped_groups == 5u && skipped_lanes == 5u * 32u + 3u * 31u,
          "zero-skip skipped dead groups/lanes");
    // Negative: clearing a live mask bit makes act nonzero without live bit.
    {
        std::vector<u32> bad = masks;
        bad[0] = 0u;
        float yb = 0.0f;
        u32 eb = 0u;
        check(!ordered_row(h, sh, 0u, 0u, 0u, act.data(), sc.data(), bad.data(),
                           0u, true, false, yb, eb),
              "missing live mask bit rejected");
        check((eb & W2_ACT) != 0u, "missing live mask activity error");
        // Same but with lane zeroed: wrong skip gives 0 instead of 1.
        act[0] = 0.0f;
        check(ordered_row(h, sh, 0u, 0u, 0u, act.data(), sc.data(), bad.data(),
                          0u, true, false, yb, eb),
              "mutant skip valid");
        check(f32_bits(yb) == 0x00000000u && f32_bits(yb) != f32_bits(yd),
              "mutant skip changes bits");
    }
}

// ---------------------------------------------------------------------------
// Test 7: force mask from HMNL records (small and whole-expert body).
// ---------------------------------------------------------------------------
static void test_force_and_hmnl() {
    g_ctx = "force_small";
    Hmnl h;
    h.init(1, 5, 3);
    h.set_scale(0, 0, 0, 0);       // 2^-127 finite subnormal scale
    h.set_scale(0, 1, 1, 255);     // +inf scale -> whole group nonfinite
    h.set_scale(0, 0, 2, 254);     // 2^127
    h.set_nibble(0, 0, 2, 31, 7);  // 6 * 2^127 overflows -> bit31 only
    std::vector<u32> force(3, 0u);
    u64 bytes = 0u;
    check(force_from_hmnl_record(h.data(), 5, 3, force.data(), &bytes),
          "force small");
    check(bytes == 5u * 3u * 17u, "force logical bytes N*G*17");
    check(force[0] == 0u, "force group0 finite");
    check(force[1] == 0xFFFFFFFFu, "scale255 forces all group1 bits");
    check(force[2] == (1u << 31), "overflow forces only bit31");
    g_ctx = "force_whole";
    Hmnl hw;
    hw.init(1, 1536, 224);
    hw.set_scale(0, 0, 0, 254);
    hw.set_nibble(0, 0, 0, 31, 7);
    hw.set_scale(0, 1535, 223, 255);
    std::vector<u32> fw(224, 0u);
    bytes = 0u;
    check(force_from_hmnl_record(hw.data(), 1536, 224, fw.data(), &bytes),
          "force whole record");
    check(bytes == 1536ull * 224ull * 17ull, "whole force bytes 5,849,088");
    check(bytes == 5849088ull, "whole force byte constant");
    check(fw[0] == (1u << 31), "whole force group0 bit31");
    check(fw[223] == 0xFFFFFFFFu, "whole force group223 all bits");
    std::printf("FORCE_WHOLE bytes=%llu groups=%u\n",
                (unsigned long long)bytes, 224u);
    bool others_zero = true;
    for (u32 g = 1; g < 223; ++g)
        if (fw[g] != 0u) others_zero = false;
    check(others_zero, "whole force other groups zero");
    // Multi-record scanning and null/invalid guards.
    check(!force_from_hmnl_record(nullptr, 5, 3, force.data()),
          "force null rec rejected");
    check(!force_from_hmnl_record(h.data(), 5, 0, force.data()),
          "force G0 rejected");
}

// ---------------------------------------------------------------------------
// Test 8: shape/route/plan/buffer errors, G=1 used=1 tail, ring state machine.
// ---------------------------------------------------------------------------
static void test_shapes_errors_ring() {
    g_ctx = "shape_errors";
    Shape sh{};
    u32 detail = 0;
    auto bad = [&](u32 Nw1, u32 Kw1, u32 Nw2, u32 Kl, u32 M, u32 tk, u32 ne, u32 U,
                   u32 Rl) {
        return make_shape_ex(Nw1, Kw1, Nw2, Kl, M, tk, ne, U, Rl, sh, &detail) != kOk;
    };
    check(bad(0, 32, 32, 32, 1, 1, 1, 1, 1), "Nw1=0");
    check(bad(33, 32, 32, 33, 1, 1, 1, 1, 1), "Nw1%32");
    check(bad(7200, 32, 32, 7200, 1, 1, 1, 1, 1), "Nw1>7168");
    check(bad(32, 0, 32, 32, 1, 1, 1, 1, 1), "Kw1=0");
    check(bad(32, 33, 32, 32, 1, 1, 1, 1, 1), "Kw1%32");
    check(bad(32, 32, 0, 32, 1, 1, 1, 1, 1), "Nw2=0");
    check(bad(32, 32, 1000001, 32, 1, 1, 1, 1, 1), "Nw2 too large");
    check(bad(96, 32, 32, 0, 1, 1, 1, 1, 1), "K_live=0");
    check(bad(96, 32, 32, 64, 1, 1, 1, 1, 1), "K_live<=32*(G-1)");
    check(bad(96, 32, 32, 97, 1, 1, 1, 1, 1), "K_live>Nw1");
    check(bad(32, 32, 32, 32, 0, 1, 1, 1, 1), "M=0");
    check(bad(32, 32, 32, 32, 1, 0, 1, 1, 1), "top_k=0");
    check(bad(32, 32, 32, 32, 1, 11, 1, 1, 1), "top_k>10");
    check(bad(32, 32, 32, 32, 4, 11, 1, 1, 1), "S>40");
    check(bad(32, 32, 32, 32, 1, 1, 0, 1, 1), "num_experts=0");
    check(bad(32, 32, 32, 32, 1, 1, 513, 1, 1), "num_experts>512");
    check(bad(32, 32, 32, 32, 1, 1, 1, 0, 1), "U=0");
    check(bad(32, 32, 32, 32, 1, 1, 1, 41, 1), "U>40");
    check(!bad(32, 32, 32, 32, 1, 1, 2, 1, 1), "valid small shape");
    check(bad(32, 32, 32, 32, 1, 1, 1, 1, 0), "Rlay=0");
    check(bad(32, 32, 32, 32, 1, 1, 1, 1, 2), "Rlay>num_experts");
    // Production make_shape accepts only whole expert.
    check(make_shape(7168, 1536, 1536, 1, 1, 512, 1, 1, sh, &detail) == kOk,
          "whole make_shape ok");
    check(is_whole_expert_shape(sh), "whole flag");
    check(make_shape(2400, 1536, 1536, 1, 1, 512, 1, 1, sh, &detail) == kShape,
          "rank shard production reject");

    g_ctx = "route_errors";
    RouteTable rt{};
    {
        std::vector<int32_t> ids = {1, 1};
        check(build_route_table(ids.data(), 1, 2, 4, rt) == kRoute,
              "duplicate in token rejected");
        std::vector<int32_t> ids2 = {0, -2};
        check(build_route_table(ids2.data(), 1, 2, 4, rt) == kRoute,
              "expert < -1 rejected");
        std::vector<int32_t> ids3 = {0, 4};
        check(build_route_table(ids3.data(), 1, 2, 4, rt) == kRoute,
              "expert OOB rejected");
        std::vector<int32_t> ids4 = {0, 1};
        check(build_route_table(ids4.data(), 1, 2, 4, rt) == kOk, "route ok");
        Shape s4{};
        check(make_shape_ex(32, 32, 1, 32, 1, 2, 4, rt.U, 2, s4) == kOk, "s4");
        ResidentMap map{};
        identity_resident_map(4, 2, map);
        Plan p{};
        check(plan_slots(s4, rt, map, p, 0) == kState, "epoch0 rejected");
        check(plan_slots(s4, rt, map, p, 1) == kOk, "plan ok");
        // Duplicate record mapping.
        ResidentMap dup = map;
        dup.record[1] = dup.record[0];
        check(plan_slots(s4, rt, dup, p, 1) == kRec, "duplicate record map rejected");
        // Nonresident expert.
        ResidentMap small = map;
        small.record[1] = kNoRecord;
        check(plan_slots(s4, rt, small, p, 1) == kRec, "nonresident rejected");
        // Shape mismatch.
        RouteTable rt_bad = rt;
        rt_bad.U = 1;
        check(plan_slots(s4, rt_bad, map, p, 1) == kShape, "route/shape mismatch");
        // External route with overlapping slot masks.
        RouteTable ov{};
        ov.S = 2; ov.M = 1; ov.top_k = 2; ov.U = 2;
        ov.entries[0] = RouteEntry{0, 1u};
        ov.entries[1] = RouteEntry{1, 1u};
        Shape sov{};
        check(make_shape_ex(32, 32, 1, 32, 1, 2, 4, 2, 2, sov) == kOk, "ov shape");
        RouteTable ov2 = ov;
        ov2.S = sov.S; ov2.M = sov.M; ov2.top_k = sov.top_k; ov2.U = sov.U;
        // Route entry indices must match original slot rows; overlapping bit 0
        // is rejected in plan.
        check(plan_slots(sov, ov2, map, p, 1) == kRoute, "overlapping slot rejected");
    }

    g_ctx = "buffer_errors";
    TailFixture f;
    f.build({0, -1, 1}, 1, 3, 4, 2, 5, 96, 64, 65, 70);
    std::memset(f.al.fs.raw, 0, f.al.fs.size);
    float* raw = f.al.raw.p<float>();
    for (u32 s = 0; s < f.sh.S; ++s)
        for (u32 k = 0; k < f.sh.Nw1; ++k)
            raw[s * f.sh.Nw1 + k] = (s == 0 ? 1.0f : 10.0f) * float((k % 5) + 1);
    for (u32 k = 0; k < f.sh.Nw1; ++k) {
        raw[1 * f.sh.Nw1 + k] = 0.0f;
        raw[0 * f.sh.Nw1 + k] = float(k % 50);
    }
    check(produce_bridge(f.sh, f.plan, f.b, nullptr, false) == kOk, "buf produce");
    check(validate_bridge(f.sh, f.plan, f.b, false, true) == kOk, "buf validate");
    {
        Bufs v = f.b;
        v.raw = nullptr;
        check((validate_setup(f.sh, f.plan, v, false) & kAlign) != 0u, "null raw");
        v = f.b;
        v.scale = nullptr;
        check((validate_setup(f.sh, f.plan, v, false) & kAlign) != 0u, "null scale");
        v = f.b;
        v.act = static_cast<u8*>(f.al.act.raw) + 1;
        check((validate_setup(f.sh, f.plan, v, false) & kAlign) != 0u, "unaligned act");
        v = f.b;
        v.act = static_cast<u8*>(f.al.raw.raw) + 4;
        check((validate_setup(f.sh, f.plan, v, false) & kOverlap) != 0u,
              "partial raw/act overlap rejected");
        v = f.b;
        v.act = f.al.raw.raw;
        check(validate_setup(f.sh, f.plan, v, false) == kOk, "exact raw/act alias ok");
        v = f.b;
        v.active = f.al.act.raw;
        check((validate_setup(f.sh, f.plan, v, false) & kOverlap) != 0u,
              "act/active overlap");
        v = f.b;
        v.force = f.al.active.raw;
        check((validate_setup(f.sh, f.plan, v, false) & kOverlap) != 0u,
              "active/force overlap");
        v = f.b;
        v.lay = f.al.ybuf.raw;
        check((validate_setup(f.sh, f.plan, v, false) & kOverlap) != 0u,
              "lay/y overlap");
        v = f.b;
        v.prod_err = nullptr;
        check((validate_setup(f.sh, f.plan, v, false) & kAlign) != 0u,
              "null prod_err");
        v = f.b;
        v.y = nullptr;
        check((validate_setup(f.sh, f.plan, v, false) & kAlign) != 0u, "null y");
    }
    // Non-finite raw input: active bit stays set, prod_err flagged, W2 rejects it.
    {
        raw[0] = bits_f32(canon_nan_bits());
        check(produce_bridge(f.sh, f.plan, f.b, nullptr, false) == kOk,
              "NaN produce");
        check((*f.b.prod_err & kProdNonFinite) != 0u, "NaN prod_err");
        const u32 z0 = f.plan.slot[0].route_z;
        check((f.al.active.p<u32>()[z0 * f.sh.G + 0] & 1u) != 0u,
              "NaN activation stays active");
        check(is_nan_bits(f32_bits(f.al.act.p<float>()[0])),
              "NaN activation preserved in act");
        check((validate_bridge(f.sh, f.plan, f.b, false, true) & kNonFinite) != 0u,
              "NaN producer flagged by validation");
        float yd = 0.0f; u32 ed = 0u;
        check(!ordered_row(f.h, f.sh, 0u, 0u, z0, f.al.act.p<float>(),
                           f.al.scale.p<E8M0Scale>(), f.al.uni.p<u32>(), 0u,
                           false, false, yd, ed),
              "W2 rejects NaN activation");
        check((ed & W2_ACT) != 0u, "W2 NaN activity error");
        raw[0] = float(0 % 50);
        check(produce_bridge(f.sh, f.plan, f.b, nullptr, false) == kOk &&
                  *f.b.prod_err == kProdOk,
              "NaN restored");
    }

    g_ctx = "min_tail";
    TailFixture m;
    m.build({0}, 1, 1, 1, 1, 2, 32, 32, 1, 1);
    std::memset(m.al.fs.raw, 0, m.al.fs.size);
    m.al.fs.p<u32>()[0] = 1u | (1u << 31);  // bit31 tail must be stripped
    float* mr = m.al.raw.p<float>();
    for (u32 k = 0; k < 32u; ++k) mr[k] = bits_f32(canon_nan_bits());  // tail only
    mr[0] = 100.0f;
    ProduceStats mst{};
    check(produce_bridge(m.sh, m.plan, m.b, &mst, false) == kOk, "min tail produce");
    check(*m.b.prod_err == kProdOk, "min tail NaN pads not read");
    check(m.al.active.p<u32>()[0] == 1u, "min tail active bit0 only");
    check(m.al.force.p<u32>()[0] == 1u, "min tail force tail bit stripped");
    check(m.al.act.p<float>()[1] == 0.0f, "min tail act +0");
    check(validate_bridge(m.sh, m.plan, m.b, false, true) == kOk,
          "min tail validate");
    verify_against_oracle(m.sh, m.plan, m.b, m.al.fs.p<u32>(), false);

    // Max slots S=40 with a skipped tail slot 39 (above bit 31): checks 64-bit
    // skipped_mask handling and tail-slot clearing without UB.
    g_ctx = "s40_skipped_tail";
    {
        TailFixture s40;
        std::vector<int32_t> ids40;
        for (int32_t i = 0; i < 39; ++i) ids40.push_back(i);
        ids40.push_back(-1);
        s40.build(ids40, 4, 10, 40, 39, 5, 32, 32, 1, 32);
        check(s40.plan.S == 40u && s40.plan.active_slots == 39u &&
                  s40.plan.skipped_mask == (u64(1) << 39u),
              "S=40 skipped tail slot bit39");
        std::memset(s40.al.fs.raw, 0, s40.al.fs.size);
        float* r40 = s40.al.raw.p<float>();
        for (u32 s = 0; s < s40.sh.S; ++s)
            for (u32 k = 0; k < 32u; ++k) {
                r40[s * 32u + k] =
                    (s == 39u) ? bits_f32(canon_nan_bits()) : float((k % 7) + 1);
            }
        ProduceStats st40{};
        check(produce_bridge(s40.sh, s40.plan, s40.b, &st40, false) == kOk,
              "S40 produce");
        check(*s40.b.prod_err == kProdOk, "S40 skipped NaN not read");
        check(st40.slots_active == 39u && st40.slots_skipped == 1u &&
                  st40.raw_reads == 39u * 32u && st40.act_writes == 40u * 32u,
              "S40 stats");
        check(s40.al.rec.p<u32>()[39] == kRecInactive &&
                  s40.al.epoch.p<u32>()[39] == 5u &&
                  s40.al.act.p<float>()[39 * 32u] == 0.0f &&
                  s40.al.scale.p<E8M0Scale>()[39].code == 0u,
              "S40 skipped tail slot cleared");
        check(s40.al.guards_ok(), "S40 guards");
        check(validate_bridge(s40.sh, s40.plan, s40.b, false, true) == kOk,
              "S40 validate");
        verify_against_oracle(s40.sh, s40.plan, s40.b, s40.al.fs.p<u32>(), false);
        float yd = 0.0f, ys = 0.0f;
        u32 ed = 0u, es = 0u;
        const u32 s0 = 0u;
        const u32 z0 = s40.plan.slot[s0].route_z;
        const u32 rec0 = s40.plan.slot[s0].record;
        check(ordered_row(s40.h, s40.sh, rec0, s0, z0, s40.al.act.p<float>(),
                          s40.al.scale.p<E8M0Scale>(), s40.al.uni.p<u32>(), 0u,
                          false, false, yd, ed) &&
                  ordered_row(s40.h, s40.sh, rec0, s0, z0,
                              s40.al.act.p<float>(),
                              s40.al.scale.p<E8M0Scale>(), s40.al.uni.p<u32>(),
                              0u, true, false, ys, es) &&
                  ed == 0u && es == 0u && f32_bits(yd) == f32_bits(ys),
              "S40 ordered dense == zero-skip");
    }

    g_ctx = "ring";
    Ring r{};
    u32 ep = 0u;
    check(ring_begin(r, 0, ep) == kOk && ep == 1u, "ring begin");
    u32 ep2 = 0u;
    check(ring_begin(r, 0, ep2) == kBusy, "ring busy");
    check(ring_mark_w1(r, 0, 0u) == kOk, "ring mark w1");
    check(ring_mark_w2(r, 0, 0u) == kOk, "ring mark w2");
    DrainResult dr{};
    check(ring_drain(r, 0, 0u, 0u, 0u, dr) == kOk && dr.y_ready &&
              dr.epoch == ep,
          "ring drain ok");
    check(ring_begin(r, 1, ep) == kOk, "ring begin slot1");
    check(ring_cancel(r, 1) == kOk, "ring cancel open");
    check(ring_begin(r, 1, ep) == kOk, "ring reuse open cancel");
    check(ring_mark_w1(r, 1, 0u) == kOk, "ring w1 cancel");
    check(ring_cancel(r, 1) == kCancel, "ring cancel w1q");
    check(ring_mark_w2(r, 1, 0u) == kCancel, "ring w2 after cancel");
    check(ring_drain(r, 1, 0u, 0u, 0u, dr) == kCancel && !dr.y_ready &&
              dr.cancelled,
          "ring cancelled drain");
    check(ring_begin(r, 0, ep) == kOk && ring_mark_w1(r, 0, 0u) == kOk &&
              ring_mark_w2(r, 0, 0u) == kOk,
          "ring fault setup");
    check(ring_drain(r, 0, 0u, 7u, 0u, dr) != kOk && !dr.y_ready &&
              dr.w1_err == 7u,
          "ring w1/producer error propagated");
    check(ring_begin(r, 0, ep) == kOk && ring_mark_w1(r, 0, 0u) == kOk &&
              ring_mark_w2(r, 0, 0u) == kOk,
          "ring stream fault setup");
    check(ring_drain(r, 0, 9u, 0u, 0u, dr) != kOk && dr.stream_err == 9u,
          "ring stream fault");
    check(ring_begin(r, 0, ep) == kOk, "ring launch fail begin");
    check(ring_mark_w1(r, 0, 1u) == kLaunch, "ring launch fail mark");
    check(ring_begin(r, 0, ep2) == kBusy, "ring launch fail needs drain");
    check(ring_drain(r, 0, 0u, 0u, 0u, dr) != kOk, "ring launch fail drain");
}

int main() {
    test_e4m3_activation_quantizer();
    test_tail_producer_and_consumer();
    test_full_whole_expert_producer();
    test_old_input_counterexamples();
    test_stale_records_and_skips();
    test_order_negative_control();
    test_force_and_hmnl();
    test_shapes_errors_ring();
    std::printf("PASS d186 checks=%ld\n", g_checks);
    return 0;
}
