// D206: native-operand reachability / no-replay scope proof for e224 w2.hip.
// Strict host FP32 oracle: 4 FMA chains q=(j/2)%4, tree group v, term=(v*asc)*ws,
// 8 wave sums g mod 8, finish tree. Modes: 0=DAZ+FTZ,1=FTZ,2=DAZ,3=none.
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

static inline uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline bool isnan_b(uint32_t u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu); }
static inline bool isinf_b(uint32_t u) { return (u & 0x7fffffff) == 0x7f800000u; }
static inline bool issub_b(uint32_t u) { return ((u >> 23) & 0xffu) == 0u && (u & 0x7fffffu) != 0u; }
static inline uint32_t fin_b(uint32_t u, int m) { return (m & 1) ? u : (issub_b(u) ? (u & 0x80000000u) : u); }
static inline uint32_t fout_b(uint32_t u, int m) { return (m & 2) ? u : (issub_b(u) ? (u & 0x80000000u) : u); }
static inline float fadd_m(float a, float b, int m) {
    a = bf(fin_b(fb(a), m)); b = bf(fin_b(fb(b), m));
    return bf(fout_b(fb(a + b), m));
}
static inline float fmul_m(float a, float b, int m) {
    a = bf(fin_b(fb(a), m)); b = bf(fin_b(fb(b), m));
    return bf(fout_b(fb(a * b), m));
}
static inline float ffma_m(float a, float b, float c, int m) {
    a = bf(fin_b(fb(a), m)); b = bf(fin_b(fb(b), m)); c = bf(fin_b(fb(c), m));
    return bf(fout_b(fb(std::fma(a, b, c)), m));
}

// ---------- native codecs (D186 d169_bridge.hpp bits) ----------
static uint32_t e4m3_decode_bits(uint8_t code) {
    uint32_t sign = (uint32_t(code) >> 7u) & 1u;
    uint32_t m = uint32_t(code) & 0x7fu;
    if (m == 0x7fu) return 0x7fc00000u;
    if (m == 0u) return sign << 31u;
    uint32_t ex = (m >> 3u) & 0xfu, man = m & 7u, bits;
    if (ex == 0u) {
        uint32_t h = (man >= 4u) ? 2u : ((man >= 2u) ? 1u : 0u);
        uint32_t ef = uint32_t(127 - 9 + int(h));
        uint32_t frac = (man << (23u - h)) & 0x7fffffu;
        bits = (sign << 31u) | (ef << 23u) | frac;
    } else {
        bits = (sign << 31u) | ((ex + 120u) << 23u) | (man << 20u);
    }
    return bits;
}
static uint8_t e4m3_encode(float v);
static float bf16_to_f32(uint16_t h) { return bf(uint32_t(h) << 16u); }
static uint16_t bf16_from_f32_rne(float f) {
    uint32_t u = fb(f);
    if (isnan_b(u)) return 0x7fc0u;
    uint32_t lsb = (u >> 16u) & 1u;
    return uint16_t((u + 0x7fffu + lsb) >> 16u);
}
static uint8_t e4m3_encode(float v) {
    uint32_t u = fb(v), sign = (u >> 31u) & 1u, absb = u & 0x7fffffffu;
    const uint32_t k448 = 0x43e00000u;
    if (absb > k448) return uint8_t(0x7fu | (sign << 7u));
    if (absb == 0u) return uint8_t(sign << 7u);
    uint32_t exp = (absb >> 23u) & 0xffu, mant = absb & 0x7fffffu;
    if (exp <= 120u) {
        float scaled = bf(absb) * 512.0f;
        uint32_t sb = fb(scaled);
        if (sb < 0x3f000000u) return uint8_t(sign << 7u);
        int m = int(scaled);
        float frac = scaled - float(m);
        if (frac > 0.5f) ++m;
        else if (frac == 0.5f && (m & 1)) ++m;
        return uint8_t((sign << 7u) | uint32_t(m));
    }
    uint32_t lsb = (mant >> 20u) & 1u;
    uint32_t r = mant + 0x7ffffu + lsb;
    uint32_t ef = exp - 120u;
    if (r & 0x800000u) { r &= 0x7fffffu; ++ef; }
    uint32_t man3 = r >> 20u;
    if (ef >= 16u) return uint8_t(0x7fu | (sign << 7u));
    uint32_t code = (ef << 3u) | man3;
    if (code >= 0x7fu) return uint8_t(0x7fu | (sign << 7u));
    return uint8_t((sign << 7u) | code);
}
static const uint32_t E2M1[16] = {
    0x00000000u, 0x3f000000u, 0x3f800000u, 0x3fc00000u,
    0x40000000u, 0x40400000u, 0x40800000u, 0x40c00000u,
    0x80000000u, 0xbf000000u, 0xbf800000u, 0xbfc00000u,
    0xc0000000u, 0xc0400000u, 0xc0800000u, 0xc0c00000u,
};
static uint32_t e8_bits(uint8_t code) {
    if (code == 0u) return 0x00400000u;
    if (code == 255u) return 0x7f800000u;
    return uint32_t(code) << 23u;
}
static bool asc_bad_actual(uint32_t ab) {
    if (ab == 0u || ab >= 0x7f800000u) return true;
    if ((ab & 0x7fffffu) != 0u && (ab & (ab - 1u)) != 0u) return true;
    return false;
}
static const uint32_t PZ_T = 25u << 23;

struct Group {
    std::array<uint8_t, 32> wc{};
    uint8_t ws = 127;
    std::array<uint32_t, 32> x{};
    uint8_t asc = 127;
    uint32_t active = 0, force = 0;
};
enum Pol { DENSE = 0, GUARD = 1, NOREPLAY = 2, LIVEONLY = 3 };
enum Fold { SEP = 0, FOLD_ASC = 1, FOLD_BOTH = 2 };
struct Res {
    uint32_t bits = 0, bad = 0;
    bool written = false;
    std::array<uint32_t, 8> part{};
};

static uint32_t dot_group(const Group& g, int mode, uint32_t exec) {
    float p[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned j = 0; j < 32; ++j) {
        if (!((exec >> j) & 1u)) continue;
        unsigned q = (j >> 1) & 3u;
        p[q] = ffma_m(bf(g.x[j]), bf(E2M1[g.wc[j] & 15u]), p[q], mode);
    }
    float v = fadd_m(fadd_m(p[0], p[1], mode), fadd_m(p[2], p[3], mode), mode);
    return fb(v);
}

static Res run_body(const std::vector<Group>& gs, int K_live, int mode, Pol pol, Fold fold) {
    const int G = int(gs.size());
    Res r;
    if (G <= 0 || K_live <= (G - 1) * 32 || K_live > G * 32) { r.bad = 1; return r; }
    for (int wave = 0; wave < 8; ++wave) {
        float s = 0.f;
        for (int g = wave; g < G; g += 8) {
            const Group& G0 = gs[size_t(g)];
            uint8_t sc = G0.ws;
            if (sc == 255u) r.bad |= 4;
            uint32_t ab = e8_bits(G0.asc);
            if (asc_bad_actual(ab)) r.bad |= 4;
            unsigned used = (g == G - 1) ? unsigned(K_live - 32 * g) : 32u;
            if (used < 1u || used > 32u) { r.bad = 1; return r; }
            uint32_t mask = (G0.active | G0.force) & 0xffffffffu;
            uint32_t usedmask = used == 32u ? 0xffffffffu : ((1u << used) - 1u);
            if (mask & ~usedmask) r.bad |= 2;
            float asc_f = bf(ab);
            float ws_f = bf(e8_bits(sc));
            float p[4] = {0.f, 0.f, 0.f, 0.f};
            bool preserve = false;
            for (unsigned j = 0; j < 32u; ++j) {
                uint32_t xb = G0.x[j];
                float x = bf(xb);
                float xop = x;
                if (fold == FOLD_ASC) xop = fmul_m(x, asc_f, mode);
                else if (fold == FOLD_BOTH) xop = fmul_m(fmul_m(x, asc_f, mode), ws_f, mode);
                uint32_t opb = fb(xop);
                uint32_t mag = xb & 0x7fffffffu;
                bool live = ((mask >> j) & 1u) != 0u;
                if (mag >= 0x7f800000u || (mag != 0u && (!live || j >= used))) r.bad |= 2;
                if (fold == SEP) {
                    if (mag != 0u && mag < PZ_T) preserve = true;
                } else {
                    uint32_t omag = opb & 0x7fffffffu;
                    if (omag != 0u && omag < PZ_T) preserve = true;
                }
                bool exec;
                if (pol == DENSE) exec = true;
                else if (pol == GUARD) exec = live || preserve;
                else if (pol == NOREPLAY) exec = ((fold == SEP ? mag : (opb & 0x7fffffffu)) != 0u) || (((G0.force >> j) & 1u) != 0u);
                else exec = live;
                if (!exec) continue;
                unsigned q = (j >> 1) & 3u;
                p[q] = ffma_m(xop, bf(E2M1[G0.wc[j] & 15u]), p[q], mode);
            }
            float v = fadd_m(fadd_m(p[0], p[1], mode), fadd_m(p[2], p[3], mode), mode);
            float term;
            if (fold == SEP) term = fmul_m(fmul_m(v, asc_f, mode), ws_f, mode);
            else if (fold == FOLD_ASC) term = fmul_m(v, ws_f, mode);
            else term = v;
            s = fadd_m(s, term, mode);
        }
        r.part[size_t(wave)] = fb(s);
    }
    float vf[4];
    for (int i = 0; i < 4; ++i) vf[i] = fadd_m(bf(r.part[size_t(i)]), bf(r.part[size_t(i + 4)]), mode);
    float z = fadd_m(fadd_m(vf[0], vf[2], mode), fadd_m(vf[1], vf[3], mode), mode);
    r.bits = fb(z);
    if ((r.bits & 0x7fffffffu) >= 0x7f800000u) { r.bad |= 8; r.written = false; }
    else r.written = true;
    return r;
}

static int kind(uint32_t u) {
    if ((u & 0x7fffffffu) == 0u) return (u >> 31) ? 1 : 0;
    if (((u >> 23) & 0xffu) == 0u) return (u >> 31) ? 3 : 2;
    if (((u >> 23) & 0xffu) == 0xffu) return 6;
    return (u >> 31) ? 5 : 4;
}

// D186 quantizer on one BF16 group (returns scale code, active mask, decoded array)
static void quantize_bf16_group(const uint16_t bf_in[32], unsigned used, uint8_t& scale,
                                std::array<uint32_t, 32>& dec, uint32_t& active) {
    dec.fill(0u); active = 0u;
    if (used == 0u || used > 32u) { scale = 0; return; }
    float peak = 0.0f;
    for (unsigned j = 0; j < used; ++j) {
        float mag = std::fabs(bf16_to_f32(bf_in[j]));
        if (peak < mag) peak = mag;
    }
    uint32_t pbits = fb(peak * (1.0f / 448.0f));
    uint32_t exponent = (pbits >> 23u) & 0xffu, mantissa = pbits & 0x7fffffu;
    bool round_up = (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u));
    uint32_t e8 = std::min(exponent + (round_up ? 1u : 0u), 254u);
    scale = uint8_t(e8);
    float inv = (e8 == 0u) ? 0.0f : bf((254u - e8) << 23u);
    for (unsigned j = 0; j < used; ++j) {
        float v0 = bf16_to_f32(bf_in[j]) * inv;
        float lo = (448.0f < v0) ? 448.0f : v0;
        float v = (lo < -448.0f) ? -448.0f : lo;
        uint8_t code = e4m3_encode(v);
        dec[j] = e4m3_decode_bits(code);
        if ((code & 0x7fu) != 0u) active |= (1u << j);
    }
}
static uint16_t routed_activation_bf16(float acc) {
    float clamped = float(16.0 * std::tanh(static_cast<double>(acc) / 16.0));
    uint16_t h = bf16_from_f32_rne(clamped);
    float relu = bf16_to_f32(h);
    if (!(relu > 0.0f)) relu = std::isnan(relu) ? relu : 0.0f;
    float sq = relu * relu;
    return bf16_from_f32_rne(sq);
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return uint32_t((rng_state * 0x2545f4914f6cdd1dull) >> 32);
}
static uint32_t pick(uint32_t n) { return rnd() % n; }

// D184 witness arrays in raw BF16/FP32 form (act=2^-126, asc=1, ws=127).
static std::vector<Group> make_d184_raw() {
    std::vector<Group> gs(17);
    for (int g = 0; g < 17; ++g) { gs[size_t(g)].ws = 127; gs[size_t(g)].asc = 127; }
    for (int w = 0; w < 8; ++w) {
        int g = w;
        gs[size_t(g)].active = 1u;
        gs[size_t(g)].x[0] = 0x00800000u;
        gs[size_t(g)].wc[0] = 11;
        g = w + 8;
        gs[size_t(g)].active = 1u;
        gs[size_t(g)].x[0] = 0x00800000u;
        gs[size_t(g)].wc[0] = 2;
    }
    Group& g16 = gs[16];
    g16.active = 0x55u;
    for (int q = 0; q < 4; ++q) {
        g16.x[2 * q] = 0x00800000u;
        g16.wc[2 * q] = 9;
    }
    g16.wc[1] = 2;
    for (int j = 3; j < 32; ++j) if (j % 2 == 1 || j >= 8) g16.wc[j] = 8;
    return gs;
}
// Native legal E4M3+E8M0 G17 skeleton: factor 2^-126 via asc=ws=2^-63 (code64).
// act=1.0 (code56); g0 v=-1.5, g8 v=+1, g16 v=+0.5 -> wave0 +0, others -2^-127.
static std::vector<Group> make_mapped() {
    std::vector<Group> gs(17);
    for (int g = 0; g < 17; ++g) { gs[size_t(g)].ws = 64; gs[size_t(g)].asc = 64; }
    for (int w = 0; w < 8; ++w) {
        int g = w;
        gs[size_t(g)].active = 1u;
        gs[size_t(g)].x[0] = e4m3_decode_bits(56); // 1.0
        gs[size_t(g)].wc[0] = 11;                  // -1.5
        g = w + 8;
        gs[size_t(g)].active = 1u;
        gs[size_t(g)].x[0] = e4m3_decode_bits(56);
        gs[size_t(g)].wc[0] = 2;                   // +1.0
    }
    Group& g16 = gs[16];
    g16.active = 1u;
    uint8_t c05 = e4m3_encode(0.5f);
    g16.x[0] = e4m3_decode_bits(c05);
    g16.wc[0] = 2; // v=+0.5
    return gs;
}
// Mutation witness: D184 G17 shape but legal native E4M3 code1 (2^-9) and asc code10 (2^-117);
// FOLD_ASC multiplies x*asc=2^-126 before FMA (ws=127 => *1 after dot);
// FOLD_BOTH identical here because ws=1.
static std::vector<Group> make_fold_witness(uint8_t asc_code, uint8_t ws_code) {
    std::vector<Group> gs(17);
    for (int g = 0; g < 17; ++g) { gs[size_t(g)].ws = ws_code; gs[size_t(g)].asc = asc_code; }
    uint32_t x9 = e4m3_decode_bits(1); // 2^-9
    for (int w = 0; w < 8; ++w) {
        int g = w;
        gs[size_t(g)].active = 1u;
        gs[size_t(g)].x[0] = x9;
        gs[size_t(g)].wc[0] = 11;
        g = w + 8;
        gs[size_t(g)].active = 1u;
        gs[size_t(g)].x[0] = x9;
        gs[size_t(g)].wc[0] = 2;
    }
    Group& g16 = gs[16];
    g16.active = 0x55u;
    for (int q = 0; q < 4; ++q) {
        g16.x[2 * q] = x9;
        g16.wc[2 * q] = 9;
    }
    g16.wc[1] = 2;
    for (int j = 3; j < 32; ++j) if (j % 2 == 1 || j >= 8) g16.wc[j] = 8;
    return gs;
}

static bool legal_group_codes(const std::vector<Group>& gs, int K_live) {
    int G = int(gs.size());
    for (int g = 0; g < G; ++g) {
        const Group& q = gs[size_t(g)];
        if (q.ws == 255 || asc_bad_actual(e8_bits(q.asc))) return false;
        unsigned used = (g == G - 1) ? unsigned(K_live - 32 * g) : 32u;
        if (used < 1 || used > 32) return false;
        uint32_t mask = q.active | q.force;
        uint32_t um = used == 32 ? 0xffffffffu : ((1u << used) - 1u);
        if (mask & ~um) return false;
        for (unsigned j = 0; j < 32; ++j) {
            uint32_t mag = q.x[j] & 0x7fffffffu;
            if (!(q.x[j] >= 0x7f800000u && q.x[j] <= 0xff800000u) && isnan_b(q.x[j])) { /* allowed active NaN */ }
            if (mag >= 0x7f800000u) continue; // NaN/Inf only legal if active; checked below
            // legal finite x must be decode of some 1-byte E4M3 code
            uint8_t enc = e4m3_encode(bf(q.x[j]));
            if (e4m3_decode_bits(enc) != q.x[j]) return false;
            if (mag != 0u && (!((mask >> j) & 1u) || j >= used)) return false;
        }
    }
    return true;
}

int main() {
    // Force IEEE denorms on host: clear MXCSR FTZ(15) DAZ(6).
    unsigned csr = _mm_getcsr();
    unsigned csr_clean = csr & ~(1u << 15) & ~(1u << 6);
    _mm_setcsr(csr_clean);
    std::printf("ENV mxcsr_before=0x%04x after=0x%04x\n", csr, _mm_getcsr());

    uint64_t fails = 0;

    // ---- 1. codec / validation boundaries ----
    int e4_roundtrip_ok = 0, asc_ok = 0, pz_fire = 0;
    uint32_t min_nz = 0xffffffffu, max_bits = 0;
    for (int c = 0; c < 0x7f; ++c) {
        uint32_t b = e4m3_decode_bits(uint8_t(c));
        if (c > 0 && b < min_nz) min_nz = b;
        if (c > 0 && b > max_bits) max_bits = b;
        if ((b & 0x7fffffffu) != 0u && (b & 0x7fffffffu) < PZ_T) pz_fire++;
    }
    for (int c = 0; c < 256; ++c) {
        if ((c & 0x7f) == 0x7f) continue;
        uint32_t b = e4m3_decode_bits(uint8_t(c));
        if (e4m3_encode(bf(b)) == uint8_t(c)) e4_roundtrip_ok++;
        if ((b & 0x7fffffffu) != 0u && (b & 0x7fffffffu) < PZ_T) pz_fire++;
    }
    for (int c = 0; c < 256; ++c) if (!asc_bad_actual(e8_bits(uint8_t(c)))) asc_ok++;
    std::printf("CODEC e4_mags=127 e4_signed_finite=254 min_nz=0x%08x max=0x%08x roundtrip_signed=%d/254 preserve_would_fire_finite=%d asc_valid=%d/255\n",
                min_nz, max_bits, e4_roundtrip_ok, pz_fire, asc_ok);
    if (min_nz != 0x3b000000u || max_bits != 0x43e00000u || pz_fire != 0 || asc_ok != 255 || e4_roundtrip_ok != 254) {
        std::printf("FAIL codec_selftest\n"); fails++;
    }

    // ---- 2. exhaustive single-lane FMA + p-grid invariant ----
    std::vector<uint32_t> pvals = {0x00000000u};
    for (int k : {1, 2, 3, 7, 15, 31, 100, 1023, 1024, 65535, 88111104, 100000000}) {
        for (int s = 0; s < 2; ++s) {
            float v = std::ldexp(float(k), -10);
            if (s) v = -v;
            pvals.push_back(fb(v));
        }
    }
    uint64_t fma_checks = 0, dead_noop_fail = 0, grid_fail = 0, mode_diff_fail = 0;
    for (int m = 0; m < 4; ++m) {
        for (int c = 0; c < 256; ++c) {
            if ((c & 0x7f) == 0x7f) continue;
            uint32_t xb = e4m3_decode_bits(uint8_t(c));
            for (int w = 0; w < 16; ++w) {
                for (uint32_t pb : pvals) {
                    fma_checks++;
                    float r3 = ffma_m(bf(xb), bf(E2M1[w]), bf(pb), 3);
                    for (int mm = 0; mm < 4; ++mm) {
                        float r = ffma_m(bf(xb), bf(E2M1[w]), bf(pb), mm);
                        if (fb(r) != fb(r3)) mode_diff_fail++;
                        if ((xb & 0x7fffffffu) == 0u) {
                            if (fb(r) != pb) dead_noop_fail++;
                        } else {
                            uint32_t rb = fb(r);
                            if ((rb & 0x7fffffffu) != 0u) {
                                bool sub = issub_b(rb);
                                double sc = std::ldexp(double(r), 10);
                                bool intg = std::floor(sc) == sc;
                                bool poszero = rb == 0u;
                                if (sub || !intg || poszero || ((rb >> 31) != 0 && (rb & 0x7fffffff) == 0u)) grid_fail++;
                                if (std::fabs(r) < std::ldexp(1.0, -10)) grid_fail++;
                            } else if (rb != 0u) grid_fail++; // -0 forbidden
                        }
                    }
                }
            }
        }
    }
    std::printf("FMA_INV checks=%llu dead_noop_fail=%llu grid_fail=%llu mode_diff_fail=%llu\n",
                (unsigned long long)fma_checks, (unsigned long long)dead_noop_fail,
                (unsigned long long)grid_fail, (unsigned long long)mode_diff_fail);
    fails += dead_noop_fail + grid_fail + mode_diff_fail;

    // ---- 3. exhaustive 1-lane / subnormal-signed-zero group dense vs guard vs noreplay ----
    uint64_t sweep_cases = 0, sweep_vdiff = 0;
    // dead-lane weight patterns: +0,-0,+1,+1.5,-0.5 mix
    const std::array<int, 4> deadw = {2, 8, 9, 11};
    for (int m = 0; m < 4; ++m) {
        for (int c = 0; c < 0x7f; ++c) {
            for (int sgn = 0; sgn < 2; ++sgn) {
                uint32_t xb = e4m3_decode_bits(uint8_t(c | (sgn << 7)));
                for (int w = 0; w < 16; ++w) {
                    Group g;
                    g.x[0] = xb;
                    g.wc[0] = uint8_t(w);
                    uint32_t live = ((xb & 0x7fffffffu) != 0u) ? 1u : 0u;
                    if (c == 0 && sgn == 0) live = 0u; // dead +0 allowed
                    if (c == 0 && sgn == 1) { live = (rnd() & 1) ? 0u : 1u; } // signed-zero dead/live combos
                    g.active = live;
                    for (int j = 1; j < 32; ++j) {
                        g.wc[j] = uint8_t(deadw[(j + c + w) & 3]);
                        g.x[j] = (j & 1) ? 0x80000000u : 0u;
                    }
                    uint32_t exec_dense = 0xffffffffu;
                    uint32_t exec_skip = (1u << 0) & ~live ? 0u : 1u;
                    if (!live) exec_skip = 0u;
                    uint32_t vd = dot_group(g, m, exec_dense);
                    uint32_t vs = dot_group(g, m, exec_skip);
                    sweep_cases++;
                    if (vd != vs) sweep_vdiff++;
                    // full body dense vs noreplay
                    std::vector<Group> gs(1, g);
                    Res a = run_body(gs, 32, m, DENSE, SEP);
                    Res b = run_body(gs, 32, m, NOREPLAY, SEP);
                    Res gg = run_body(gs, 32, m, GUARD, SEP);
                    if (a.bits != b.bits || a.bad != b.bad || a.bits != gg.bits || gg.bad != a.bad) sweep_vdiff++;
                }
            }
        }
    }
    std::printf("SUBNORMAL_SWEEP cases=%llu vdiff=%llu\n", (unsigned long long)sweep_cases, (unsigned long long)sweep_vdiff);
    fails += sweep_vdiff;

    // ---- 4. pair / 4-chain signed-zero mixed group combos ----
    std::vector<uint32_t> xset;
    for (int c : {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 56, 60, 126}) {
        for (int s = 0; s < 2; ++s) xset.push_back(e4m3_decode_bits(uint8_t(c | (s << 7))));
    }
    uint64_t pair_cases = 0, pair_diff = 0;
    for (int m = 0; m < 4; ++m) {
        for (uint32_t x1 : xset) for (uint32_t x2 : xset) {
            for (int w1 = 0; w1 < 16; w1 += 3) for (int w2 = 0; w2 < 16; w2 += 5) {
                for (int layout = 0; layout < 2; ++layout) {
                    Group g;
                    int j1 = 0, j2 = layout ? 2 : 1; // same chain, different chain
                    g.x[j1] = x1; g.x[j2] = x2;
                    g.wc[j1] = uint8_t(w1); g.wc[j2] = uint8_t(w2);
                    uint32_t live = 0;
                    if (x1 & 0x7fffffffu) live |= 1u << j1;
                    if (x2 & 0x7fffffffu) live |= 1u << j2;
                    g.active = live;
                    // dead zero lanes with mixed signs/weights
                    for (int j = 0; j < 32; ++j) if (j != j1 && j != j2) {
                        g.x[j] = (j & 1) ? 0x80000000u : 0u;
                        g.wc[j] = uint8_t((j % 3 == 0) ? 11 : (j % 3 == 1) ? 2 : 8);
                    }
                    uint32_t exec_skip = live;
                    uint32_t vd = dot_group(g, m, 0xffffffffu);
                    uint32_t vs = dot_group(g, m, exec_skip);
                    pair_cases++;
                    if (vd != vs) pair_diff++;
                }
            }
        }
    }
    // 4-chain mixed: 4 live lanes j=0,2,4,6 in xset x weights; dead j=1,3,...; random legal
    for (int m = 0; m < 4; ++m) {
        for (int t = 0; t < 20000; ++t) {
            Group g;
            uint32_t live = 0;
            for (int q = 0; q < 4; ++q) {
                int j = 2 * q;
                g.x[j] = xset[pick(uint32_t(xset.size()))];
                g.wc[j] = uint8_t(pick(16));
                if (g.x[j] & 0x7fffffffu) live |= 1u << j;
            }
            for (int j = 0; j < 32; ++j) if (!(j == 0 || j == 2 || j == 4 || j == 6)) {
                g.x[j] = (rnd() & 1) ? 0x80000000u : 0u;
                g.wc[j] = uint8_t(pick(16));
                if ((rnd() & 7) == 0) live |= 1u << j; // forced live zero lane
            }
            g.active = live;
            uint32_t vd = dot_group(g, m, 0xffffffffu);
            uint32_t vs = dot_group(g, m, live);
            pair_cases++;
            if (vd != vs) pair_diff++;
        }
    }
    std::printf("PAIR_CHAIN cases=%llu diff=%llu\n", (unsigned long long)pair_cases, (unsigned long long)pair_diff);
    fails += pair_diff;

    // ---- 5. exhaustive 255x255 scale term table + multiply-order sensitivity ----
    struct StateCount { uint64_t pos0 = 0, neg0 = 0, psub = 0, nsub = 0, pnorm = 0, nnorm = 0, spec = 0; };
    StateCount scnt[4];
    uint64_t order_diff[4] = {0, 0, 0, 0}, order_diff_m2[4] = {0, 0, 0, 0};
    std::vector<double> vvals = {0.0, 1.0, -1.0, 2.0, -2.0, 1.5, -1.5, 0.5, -0.5,
                                 7.0 / 1024.0, -7.0 / 1024.0, 1.0 / 1024.0, -1.0 / 1024.0,
                                 1023.0 / 1024.0, -1023.0 / 1024.0, 448.0 * 6.0, -448.0 * 6.0,
                                 86016.0, -86016.0};
    const uint64_t term_cells = uint64_t(vvals.size()) * 255u * 255u;
    for (int m = 0; m < 4; ++m) {
        for (double dv : vvals) {
            float vf = float(dv);
            for (int ac = 0; ac < 255; ++ac) {
                for (int wc = 0; wc < 255; ++wc) {
                    float af = bf(e8_bits(uint8_t(ac))), wsf = bf(e8_bits(uint8_t(wc)));
                    float t = fmul_m(fmul_m(vf, af, m), wsf, m);
                    int k = kind(fb(t));
                    if (k == 0) scnt[m].pos0++; else if (k == 1) scnt[m].neg0++;
                    else if (k == 2) scnt[m].psub++; else if (k == 3) scnt[m].nsub++;
                    else if (k == 4) scnt[m].pnorm++; else if (k == 5) scnt[m].nnorm++;
                    else scnt[m].spec++;
                    // rival scalar parenthesizations: (v*ws)*asc and v*(asc*ws)
                    float t_ws = fmul_m(fmul_m(vf, wsf, m), af, m);
                    float aw = fmul_m(af, wsf, m);
                    float t_aw = fmul_m(vf, aw, m);
                    if (fb(t) != fb(t_ws)) order_diff[m]++;
                    if (fb(t) != fb(t_aw)) order_diff_m2[m]++;
                }
            }
        }
    }
    for (int m = 0; m < 4; ++m) {
        std::printf("TERM_GRID mode=%d cells=%llu p0=%llu n0=%llu psub=%llu nsub=%llu pnorm=%llu nnorm=%llu special=%llu ord_ws_then_asc_diff=%llu ord_v_times_aw_diff=%llu\n",
                    m, (unsigned long long)term_cells, (unsigned long long)scnt[m].pos0,
                    (unsigned long long)scnt[m].neg0, (unsigned long long)scnt[m].psub,
                    (unsigned long long)scnt[m].nsub, (unsigned long long)scnt[m].pnorm,
                    (unsigned long long)scnt[m].nnorm, (unsigned long long)scnt[m].spec,
                    (unsigned long long)order_diff[m], (unsigned long long)order_diff_m2[m]);
    }

    // ---- 6. extreme scale placement table on v=+-2^-10, +-1, +-2^-125? ----
    const int ext_codes[] = {0, 1, 2, 126, 127, 128, 253, 254};
    uint64_t extreme_rows = 0;
    for (int m = 0; m < 4; ++m) {
        for (int ac : ext_codes) for (int wc : ext_codes) {
            for (double dv : {-1024.0 / 1024.0, 1.0 / 1024.0, 0.5, 1.0}) {
                float vf = float(dv);
                float t = fmul_m(fmul_m(vf, bf(e8_bits(uint8_t(ac))), m), bf(e8_bits(uint8_t(wc))), m);
                (void)t;
                extreme_rows++;
            }
        }
    }
    std::printf("EXTREME_SCALE rows=%llu codes=8x8x4x4\n", (unsigned long long)extreme_rows);

    // ---- 7. exhaustive wave sum sequences over term alphabet ----
    std::vector<uint32_t> alpha;
    for (int ac : ext_codes) for (int wc : ext_codes) for (int m = 0; m < 4; ++m) {
        for (double dv : {1024.0 / 1024.0, 1.0 / 1024.0, 2.0, -1.0}) {
            float af = bf(e8_bits(uint8_t(ac))), wsf = bf(e8_bits(uint8_t(wc)));
            float t = fmul_m(fmul_m(float(dv), af, m), wsf, m);
            alpha.push_back(fb(t));
        }
    }
    std::sort(alpha.begin(), alpha.end());
    alpha.erase(std::unique(alpha.begin(), alpha.end()), alpha.end());
    // core alphabet: signed zero + smallest subnormals/normals + representative normals
    std::vector<uint32_t> core = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u,
                                  0x00400000u, 0x80400000u, 0x00800000u, 0x80800000u,
                                  0x3f800000u, 0xbf800000u, 0x40400000u, 0xc0400000u};
    uint64_t wave_cases = 0, wave_fail = 0;
    uint64_t wave_kind[4][7] = {};
    for (int m = 0; m < 4; ++m) {
        // all length 4 sequences over core (12^4=20736) x all modes
        for (uint32_t a : core) for (uint32_t b : core) for (uint32_t c : core) for (uint32_t d : core) {
            float s = 0.f;
            uint32_t seq[4] = {a, b, c, d};
            for (uint32_t t : seq) s = fadd_m(s, bf(t), m);
            float sd = fadd_m(fadd_m(fadd_m(fadd_m(0.f, bf(a), m), bf(b), m), bf(c), m), bf(d), m);
            wave_cases++;
            if (fb(s) != fb(sd)) wave_fail++;
            int k = kind(fb(s));
            if (k >= 0 && k < 7) wave_kind[m][k]++;
        }
    }
    std::printf("WAVE_SEQ alphabet=%zu core=%zu seq4_cases=%llu fail=%llu k_m0=%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                alpha.size(), core.size(), (unsigned long long)wave_cases, (unsigned long long)wave_fail,
                (unsigned long long)wave_kind[0][0], (unsigned long long)wave_kind[0][1],
                (unsigned long long)wave_kind[0][2], (unsigned long long)wave_kind[0][3],
                (unsigned long long)wave_kind[0][4], (unsigned long long)wave_kind[0][5],
                (unsigned long long)wave_kind[0][6]);
    fails += wave_fail;

    // ---- 8. exhaustive finish tree over 8 partials from 6-value signed/sub set ----
    std::vector<uint32_t> ps6 = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00400000u, 0x80400000u};
    uint64_t fin_cases = 0, fin_fail = 0, fin_kind[4][7] = {};
    for (int m = 0; m < 4; ++m) {
        for (int idx = 0; idx < 6 * 6 * 6 * 6 * 6 * 6 * 6 * 6; ++idx) {
            int t = idx;
            uint32_t p[8];
            for (int i = 0; i < 8; ++i) { p[i] = ps6[size_t(t % 6)]; t /= 6; }
            auto finish_tree = [&](const uint32_t q[8]) {
                float v[4];
                for (int i = 0; i < 4; ++i) v[i] = fadd_m(bf(q[i]), bf(q[i + 4]), m);
                return fadd_m(fadd_m(v[0], v[2], m), fadd_m(v[1], v[3], m), m);
            };
            float z = finish_tree(p);
            float z2 = finish_tree(p);
            fin_cases++;
            if (fb(z) != fb(z2)) fin_fail++;
            int k = kind(fb(z));
            if (k >= 0 && k < 7) fin_kind[m][k]++;
        }
    }
    std::printf("FINISH_TREE cases=%llu fail=%llu m0_k=%llu,%llu,%llu,%llu,%llu,%llu,%llu m3_k=%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                (unsigned long long)fin_cases, (unsigned long long)fin_fail,
                (unsigned long long)fin_kind[0][0], (unsigned long long)fin_kind[0][1],
                (unsigned long long)fin_kind[0][2], (unsigned long long)fin_kind[0][3],
                (unsigned long long)fin_kind[0][4], (unsigned long long)fin_kind[0][5],
                (unsigned long long)fin_kind[0][6],
                (unsigned long long)fin_kind[3][0], (unsigned long long)fin_kind[3][1],
                (unsigned long long)fin_kind[3][2], (unsigned long long)fin_kind[3][3],
                (unsigned long long)fin_kind[3][4], (unsigned long long)fin_kind[3][5],
                (unsigned long long)fin_kind[3][6]);
    fails += fin_fail;

    // ---- 9. kernel legal random/structured search all modes/policies ----
    const uint8_t ext_asc[] = {0, 1, 2, 3, 10, 63, 64, 110, 126, 127, 128, 200, 253, 254};
    struct GSpec { int G, trials; };
    GSpec specs[] = {{1, 300}, {2, 300}, {17, 600}, {24, 300}, {224, 80}};
    uint64_t ktrials = 0, kcases = 0, kdiff = 0, kbad = 0, kresult_overflow = 0;
    for (GSpec sp : specs) {
        for (int t = 0; t < sp.trials; ++t) {
            int G = sp.G;
            std::vector<Group> gs(static_cast<size_t>(G));
            int style = t % 5;
            int K_live = G * 32;
            if (style == 4) {
                unsigned used = 1 + pick(31);
                K_live = (G - 1) * 32 + int(used);
            }
            for (int g = 0; g < G; ++g) {
                Group& q = gs[size_t(g)];
                unsigned used = (g == G - 1) ? unsigned(K_live - 32 * g) : 32u;
                for (unsigned j = 0; j < 32u; ++j) {
                    int wc = int(pick(16));
                    if (style == 1 && j >= 8) wc = (j & 1) ? 2 : 8;
                    q.wc[size_t(j)] = uint8_t(wc);
                    uint8_t code = 0;
                    bool nz = false;
                    if (style == 0) nz = (pick(5) == 0);
                    else if (style == 1) nz = (j < 8) || (pick(9) == 0);
                    else if (style == 2) nz = (pick(8) != 0);
                    else if (style == 3) nz = (pick(3) == 0);
                    else nz = (pick(2) == 0);
                    if (nz) {
                        if (style == 0 && pick(3) != 0) code = uint8_t(1 + pick(7)); // E4M3 subnormal
                        else if (style == 3) code = uint8_t(pick(0x7f));
                        else code = uint8_t(1 + pick(0x7e));
                    }
                    int sgn = (pick(2)) ? 0x80 : 0;
                    // nonzero code gets sign bit too; zero gets random signed zero
                    uint32_t xb = e4m3_decode_bits(uint8_t(code | (nz ? uint8_t(sgn) : (pick(2) ? 0x80 : 0))));
                    if (j >= used) { xb = (pick(2) ? 0u : 0x80000000u); q.wc[size_t(j)] = uint8_t(pick(16)); }
                    q.x[size_t(j)] = xb;
                    bool live = ((xb & 0x7fffffffu) != 0u);
                    if (j < used && (pick(13) == 0)) live = true; // force bit on zero lane
                    if (j >= used) live = false;
                    if (j < used && live) {
                        if ((xb & 0x7fffffffu) != 0u) q.active |= (1u << j);
                        else q.force |= (1u << j);
                    }
                }
                q.asc = (pick(2) == 0) ? uint8_t(pick(255)) : ext_asc[pick(sizeof(ext_asc))];
                q.ws = (pick(2) == 0) ? uint8_t(pick(255)) : ext_asc[pick(sizeof(ext_asc))];
            }
            if (!legal_group_codes(gs, K_live)) { std::printf("FAIL illegal_gen\n"); fails++; }
            ktrials++;
            for (int m = 0; m < 4; ++m) {
                Res d = run_body(gs, K_live, m, DENSE, SEP);
                Res gd = run_body(gs, K_live, m, GUARD, SEP);
                Res n = run_body(gs, K_live, m, NOREPLAY, SEP);
                Res lo = run_body(gs, K_live, m, LIVEONLY, SEP);
                kcases += 4;
                if (d.bits != gd.bits || d.bad != gd.bad || d.bits != n.bits || d.bad != n.bad ||
                    d.bits != lo.bits || d.bad != lo.bad || d.written != n.written) {
                    kdiff++;
                    if (kdiff < 4) {
                        std::printf("DIFF style=%d G=%d mode=%d d=%08x/%u n=%08x/%u gd=%08x/%u\n",
                                    style, G, m, d.bits, d.bad, n.bits, n.bad, gd.bits, gd.bad);
                    }
                }
                if (d.bad) kbad++;
                if (d.bad & 8u) kresult_overflow++;
            }
        }
    }
    std::printf("KERNEL_SEARCH trials=%llu policy_mode_cases=%llu diff=%llu bad_cases=%llu overflow=%llu nonbad_cases=%llu\n",
                (unsigned long long)ktrials, (unsigned long long)kcases, (unsigned long long)kdiff,
                (unsigned long long)kbad, (unsigned long long)kresult_overflow,
                (unsigned long long)(kcases - kbad));
    fails += kdiff;

    // ---- 10. D184 literal witness + D186 reachability/quantizer ----
    auto w184 = make_d184_raw();
    for (int m = 0; m < 4; ++m) {
        Res d = run_body(w184, 544, m, DENSE, SEP);
        Res gd = run_body(w184, 544, m, GUARD, SEP);
        Res n = run_body(w184, 544, m, NOREPLAY, SEP);
        std::printf("D184_RAW mode=%d dense=%08x/%u guard=%08x/%u noreplay=%08x/%u part0=%08x p1=%08x\n",
                    m, d.bits, d.bad, gd.bits, gd.bad, n.bits, n.bad, d.part[0], d.part[1]);
    }
    // legality: act 2^-126 is not E4M3 grid
    uint8_t benc = e4m3_encode(bf(0x00800000u));
    std::printf("D184_E4M3 act_bits=00800000 encode_code=%u decode_bits=%08x legal_grid=%d raw_dense_mode0=00000000\n",
                benc, e4m3_decode_bits(benc), (e4m3_decode_bits(benc) == 0x00800000u) ? 1 : 0);
    // D186 quantizer on group with lane0=BF16 0x0080 else 0
    uint16_t bfg[32];
    for (int j = 0; j < 32; ++j) bfg[j] = (j == 0) ? 0x0080u : 0u;
    uint8_t qsc = 127; uint32_t qact = 0; std::array<uint32_t, 32> qdec{};
    quantize_bf16_group(bfg, 32, qsc, qdec, qact);
    std::printf("D186_QUANT bf16_lane0=0080 scale_code=%u active=%08x decoded0=%08x all_zero=%d\n",
                qsc, qact, qdec[0], (qact == 0u && qdec[0] == 0u) ? 1 : 0);
    // routed activation reach 0x2000 -> 0x0080
    uint16_t reach = routed_activation_bf16(bf16_to_f32(0x2000u));
    std::printf("D186_REACH bf16_2000_activation=%04x\n", reach);
    {
        // Run the whole D184 G17 activation pattern through the D186 quantizer.
        auto raw = make_d184_raw();
        std::vector<Group> qgs(size_t(raw.size()));
        uint32_t total_active = 0, distinct_scales = 0;
        std::array<bool, 256> seen{};
        for (size_t g = 0; g < raw.size(); ++g) {
            uint16_t bfg2[32];
            for (int j = 0; j < 32; ++j) bfg2[j] = bf16_from_f32_rne(bf(raw[g].x[size_t(j)]));
            uint8_t sc2 = 127; uint32_t act2 = 0; std::array<uint32_t, 32> dec2{};
            quantize_bf16_group(bfg2, 32, sc2, dec2, act2);
            qgs[g].asc = sc2; qgs[g].ws = 127;
            qgs[g].active = act2; qgs[g].force = 0;
            for (int j = 0; j < 32; ++j) { qgs[g].x[size_t(j)] = dec2[size_t(j)]; qgs[g].wc[size_t(j)] = raw[g].wc[size_t(j)]; }
            total_active += uint32_t(__builtin_popcount(act2));
            if (!seen[sc2]) { seen[sc2] = true; distinct_scales++; }
        }
        unsigned only_scale = 0;
        for (int c = 0; c < 256; ++c) if (seen[c]) { only_scale = unsigned(c); break; }
        std::printf("D184_PRODUCER total_active=%u distinct_scales=%u scale_code=%u",
                    total_active, distinct_scales, distinct_scales == 1 ? only_scale : 999u);
        for (int m = 0; m < 4; ++m) {
            Res d = run_body(qgs, 544, m, DENSE, SEP);
            Res n = run_body(qgs, 544, m, NOREPLAY, SEP);
            std::printf(" m%d=%08x/%08x", m, d.bits, n.bits);
        }
        std::printf("\n");
    }
    // extreme placement concrete table: v=+1 and v=-1, asc/ws in {0,1,127,254}
    for (int m = 0; m < 4; ++m) {
        for (int ac : {0, 1, 127, 254}) for (int wc : {0, 1, 127, 254}) {
            float tp = fmul_m(fmul_m(1.f, bf(e8_bits(uint8_t(ac))), m), bf(e8_bits(uint8_t(wc))), m);
            float tn = fmul_m(fmul_m(-1.f, bf(e8_bits(uint8_t(ac))), m), bf(e8_bits(uint8_t(wc))), m);
            std::printf("EXTREME_TERM mode=%d ac=%d wc=%d vp1=%08x vn1=%08x\n", m, ac, wc, fb(tp), fb(tn));
        }
    }

    // ---- 11. native mapped G17 skeleton ----
    auto mapped = make_mapped();
    bool mapped_legal = legal_group_codes(mapped, 544);
    for (int m = 0; m < 4; ++m) {
        Res d = run_body(mapped, 544, m, DENSE, SEP);
        Res gd = run_body(mapped, 544, m, GUARD, SEP);
        Res n = run_body(mapped, 544, m, NOREPLAY, SEP);
        std::printf("MAPPED mode=%d legal=%d dense=%08x/%u guard=%08x/%u noreplay=%08x/%u part0=%08x p1=%08x p4=%08x\n",
                    m, mapped_legal ? 1 : 0, d.bits, d.bad, gd.bits, gd.bad, n.bits, n.bad,
                    d.part[0], d.part[1], d.part[4]);
    }

    // ---- 12. scale-before-FMA mutation witnesses (legal codes, G17) ----
    for (int which = 0; which < 2; ++which) {
        Fold f = which == 0 ? FOLD_ASC : FOLD_BOTH;
        auto mw = make_fold_witness(10 /*2^-117*/, 127 /*1*/);
        bool lg = legal_group_codes(mw, 544);
        uint64_t mism[4] = {0, 0, 0, 0};
        for (int m = 0; m < 4; ++m) {
            Res d = run_body(mw, 544, m, DENSE, f);
            Res gd = run_body(mw, 544, m, GUARD, f);
            Res n = run_body(mw, 544, m, NOREPLAY, f);
            mism[m] = (d.bits != n.bits) ? 1 : 0;
            std::printf("MUT_%s mode=%d legal=%d dense=%08x/%u guard=%08x/%u noreplay=%08x/%u p0_dense=%08x p0_norep=%08x\n",
                        which == 0 ? "FOLD_ASC" : "FOLD_BOTH", m, lg ? 1 : 0,
                        d.bits, d.bad, gd.bits, gd.bad, n.bits, n.bad, d.part[0], n.part[0]);
        }
        std::printf("MUT_%s mismatch_modes=%llu%llu%llu%llu\n",
                    which == 0 ? "FOLD_ASC" : "FOLD_BOTH",
                    (unsigned long long)mism[0], (unsigned long long)mism[1],
                    (unsigned long long)mism[2], (unsigned long long)mism[3]);
    }
    // extreme placement sweep under FOLD_BOTH (asc code 0/1/10/254 x ws code 0/127/254)
    for (int ac : {0, 1, 10, 254}) for (int wc : {0, 127, 254}) {
        auto mw = make_fold_witness(uint8_t(ac), uint8_t(wc));
        for (int m = 0; m < 4; ++m) {
            Res d = run_body(mw, 544, m, DENSE, FOLD_BOTH);
            Res gd = run_body(mw, 544, m, GUARD, FOLD_BOTH);
            Res n = run_body(mw, 544, m, NOREPLAY, FOLD_BOTH);
            std::printf("MUT_EXT ac=%d wc=%d mode=%d d=%08x/%u g=%08x/%u n=%08x/%u diff_dn=%d\n",
                        ac, wc, m, d.bits, d.bad, gd.bits, gd.bad, n.bits, n.bad, d.bits != n.bits ? 1 : 0);
        }
    }

    // ---- 13. tail / force / scale255 controls ----
    {
        Group g;
        g.active = 1u; g.force = 0; g.x[0] = e4m3_decode_bits(56); g.wc[0] = 2;
        g.x[31] = 0x80000000u; g.wc[31] = 11; // -0 tail lane, K_live=31
        std::vector<Group> gs(1, g);
        for (int m = 0; m < 4; ++m) {
            Res d = run_body(gs, 31, m, DENSE, SEP);
            Res n = run_body(gs, 31, m, NOREPLAY, SEP);
            Res gd = run_body(gs, 31, m, GUARD, SEP);
            std::printf("TAIL_K31 mode=%d d=%08x/%u g=%08x/%u n=%08x/%u diff=%d\n",
                        m, d.bits, d.bad, gd.bits, gd.bad, n.bits, n.bad, d.bits != n.bits);
        }
        Group f;
        f.active = 1u; f.force = 2u; f.x[0] = e4m3_decode_bits(56); f.wc[0] = 2;
        f.x[1] = 0x80000000u; f.wc[1] = 2; // forced live -0 dead lane
        std::vector<Group> fs(1, f);
        Res d = run_body(fs, 32, 0, DENSE, SEP), gd = run_body(fs, 32, 0, GUARD, SEP), n = run_body(fs, 32, 0, NOREPLAY, SEP);
        std::printf("FORCE_ZERO d=%08x/%u g=%08x/%u n=%08x/%u equal=%d\n",
                    d.bits, d.bad, gd.bits, gd.bad, n.bits, n.bad,
                    (d.bits == gd.bits && d.bits == n.bits && d.bad == n.bad) ? 1 : 0);
        Group s255 = f;
        s255.ws = 255;
        std::vector<Group> ss(1, s255);
        Res sd = run_body(ss, 32, 0, DENSE, SEP), sn = run_body(ss, 32, 0, NOREPLAY, SEP), sg = run_body(ss, 32, 0, GUARD, SEP);
        std::printf("SCALE255 d=%08x/%u w=%d g=%08x/%u n=%08x/%u equal=%d\n",
                    sd.bits, sd.bad, sd.written ? 1 : 0, sg.bits, sg.bad, sn.bits, sn.bad,
                    (sd.bits == sn.bits && sd.bad == sn.bad) ? 1 : 0);
    }

    std::printf("RESULT fails=%llu\n", (unsigned long long)fails);
    return fails ? 1 : 0;
}
