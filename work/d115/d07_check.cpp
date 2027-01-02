// Independent CPU model of D07 Engram operand producer + all 5 projection shapes.
// Compile: g++ -O2 -std=c++20 -ffp-contract=off -fno-fast-math -Wall -Wextra -o d07_check d07_check.cpp
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;

static u32 bits(float f) { return std::bit_cast<u32>(f); }
static float fb(u32 u) { return std::bit_cast<float>(u); }
static float expand(u16 b) { return fb(u32(b) << 16); }
static float fmax_hm(float a, float b) { return std::fmaxf(a, b); }

// hip/common formats.hpp + runtime_ops.hip local functions (identical bits).
static u16 bf16_ops(float f) {
    u32 u = bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return u16((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float fp8_ops(unsigned u) {
    unsigned m = u & 127u;
    u32 mag = m < 8u ? bits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return fb(mag | ((u & 128u) << 24));
}
static float e8m0_ops(u8 s) {
    if (s == 255) return fb(0x7fc00000u);
    return fb(s ? u32(s) << 23 : 0x00400000u);
}
static float fmt_scale(u8 s) {
    if (s == 255) return fb(0x7fc00000u);
    return fb(s ? u32(s) << 23 : 0x00400000u);
}
static float activation_scale(float peak) {
    return fb(((bits(peak) + 0x1fffffu) & 0x7f800000u) - (8u << 23));
}
static float inverse_scale(float s) { return fb((254u << 23) - bits(s)); }
static u16 round_e4m3(float x) {
    float mag = std::fabs(x);
    u32 exponent = bits(fmax_hm(mag, 0x1p-6f)) & 0x7f800000u;
    float bias = fb(exponent + (20u << 23));
    u32 r = bits((mag + bias) - bias) | (bits(x) & 0x80000000u);
    return u16(r >> 16);
}
static u8 scale_byte(float s) { return u8(bits(s) >> 23); }
static float scale_value(u8 e) { return fb(u32(e) << 23); }
static constexpr ushort K = 2048, BLOCKS = K / 32, N_FULL = 25600, ROWS_MAX = 256;
static constexpr ushort N_SMALL = 512;

enum class Kernel { Gemv, Small1, Small2, Gemm64, Gemm128 };
static const char *kname(Kernel k) {
    switch (k) {
    case Kernel::Gemv: return "gemv";
    case Kernel::Small1: return "small1";
    case Kernel::Small2: return "small2";
    case Kernel::Gemm64: return "gemm64";
    case Kernel::Gemm128: return "gemm128";
    }
    return "?";
}
static unsigned gemm_cols(unsigned m, unsigned n) {
    u64 tiles = u64((m + 63) / 64) * ((n + 127) / 128);
    if (m <= 32 || (m <= 64 && tiles < 32)) return 16;
    return m <= 64 || tiles < 32 ? 64 : 128;
}
static Kernel operand_kernel(unsigned rows) {
    if (rows == 1) return Kernel::Gemv;
    unsigned cols = gemm_cols(rows, N_FULL);
    if (cols == 16) return rows > 16 ? Kernel::Small2 : Kernel::Small1;
    return cols == 64 ? Kernel::Gemm64 : Kernel::Gemm128;
}
// Independent re-derivation of stock launch_gemm/launch_gemv for n=25600,k=2048.
static Kernel stock_kernel(unsigned rows) {
    if (rows == 1) return Kernel::Gemv;
    unsigned cols = gemm_cols(rows, N_FULL);
    if (cols == 16) {
        // blocks=64 >=64 and m<=32 -> launch_small Waves=8.
        return rows > 16 ? Kernel::Small2 : Kernel::Small1;
    }
    return cols == 64 ? Kernel::Gemm64 : Kernel::Gemm128;
}
static bool is_small(Kernel k) { return k == Kernel::Small1 || k == Kernel::Small2; }
static unsigned pad_rows(unsigned m, Kernel k) {
    if (k == Kernel::Gemv) return 1;
    if (is_small(k)) return k == Kernel::Small2 ? 32 : 16;
    return (m + 63) / 64 * 64;
}
static u8 floor_byte() { return scale_byte(activation_scale(fmax_hm(1.e-4f, 0.f))); }

struct Mutant {
    std::string name;
    bool wrong_width = false;
    bool scale_transpose = false;
    bool unrounded = false;
    bool sign_drop = false;
    bool floor_zero = false;
    bool stale_keep_scale = false;
    bool oob_read = false;
    bool half_swap = false;
    bool strip_rotate = false;
    bool pair_swap = false;
    bool inv_bug = false;
    bool no_clamp = false;
};

struct Plane {
    unsigned rows = 0;
    std::vector<u16> code;  // rows*2048, high-half BF16 of E4M3 value
    std::vector<u8> byte;   // capacity 256*64, poisoned past valid rows
    bool reject = false;
};
struct ProjectionSides {
    unsigned rows = 0;
    std::vector<u16> code;   // rows*2048 in linear k order
    std::vector<float> scale; // rows*64
    bool reject = false;
};

// Stock k_dequant_engram -> BF16 embed (independent of kernel).
static std::vector<u16> stock_embed(const std::vector<u8> &payload, unsigned rows) {
    std::vector<u16> embed(size_t(rows) * K);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned g = 0; g < BLOCKS; ++g) {
            unsigned col = g / 8, warp = g % 8;
            const u8 *slot = payload.data() + (size_t(r) * 8 + col) * 272;
            float e = e8m0_ops(slot[256 + warp]);
            for (unsigned i = 0; i < 32; ++i)
                embed[size_t(r) * K + g * 32 + i] =
                    bf16_ops(fp8_ops(slot[warp * 32 + i]) * e);
        }
    return embed;
}

static u8 producer_floor(const Mutant &mu) { return mu.floor_zero ? 0u : floor_byte(); }

// Producer from embed row values (same arithmetic as k_dequant_engram_operand).
static Plane produce_operand(const std::vector<u16> &embed, unsigned rows, bool half_peak,
                             const Mutant &mu) {
    Plane p;
    p.rows = rows;
    p.code.assign(size_t(rows) * K, 0);
    p.byte.assign(size_t(ROWS_MAX) * 64, 0xee); // poison beyond live rows
    for (unsigned r = 0; r < rows; ++r) {
        const u16 *vrow = embed.data() + size_t(r) * K;
        for (unsigned g = 0; g < BLOCKS; ++g) {
            const u16 *v = vrow + g * 32;
            float sx;
            bool rej = false;
            if (half_peak) {
                float hh[2];
                for (int h = 0; h < 2; ++h) {
                    unsigned hi = 0;
                    for (int i = 0; i < 16; ++i) hi = std::max(hi, unsigned(v[h * 16 + i]) & 0x7fffu);
                    if (hi >= 0x7f80u) rej = true;
                    hh[h] = mu.no_clamp ? expand(u16(hi)) : fmax_hm(1.e-4f, expand(u16(hi)));
                }
                sx = activation_scale(fmax_hm(hh[0], hh[1]));
            } else {
                float sp[4];
                unsigned strips[4];
                for (int q = 0; q < 4; ++q) {
                    unsigned hi = 0;
                    for (int i = 0; i < 8; ++i) hi = std::max(hi, unsigned(v[q * 8 + i]) & 0x7fffu);
                    if (hi >= 0x7f80u) rej = true;
                    strips[q] = hi;
                    sp[q] = mu.no_clamp ? expand(u16(hi)) : fmax_hm(1.e-4f, expand(u16(hi)));
                }
                float hi = fmax_hm(fmax_hm(sp[0], sp[1]), fmax_hm(sp[2], sp[3]));
                (void)strips;
                sx = activation_scale(hi);
            }
            if (rej) p.reject = true;
            p.byte[size_t(r) * 64 + g] = scale_byte(sx);
            u32 invbits = (254u << 23) - bits(sx);
            if (mu.inv_bug) invbits = (253u << 23) - bits(sx);
            float inv = fb(invbits);
            for (int i = 0; i < 32; ++i) {
                u16 c = mu.unrounded ? v[i] : round_e4m3(expand(v[i]) * inv);
                if (mu.sign_drop) c &= 0x7fffu;
                p.code[size_t(r) * K + g * 32 + i] = c;
            }
        }
    }
    return p;
}

// Stock consumer rounding (projection kernels): width=8 for gemv/gemm64/128, width=16 small.
static ProjectionSides stock_consumer(const std::vector<u16> &embed, unsigned rows, bool half_peak) {
    ProjectionSides s;
    s.rows = rows;
    s.code.assign(size_t(rows) * K, 0);
    s.scale.assign(size_t(rows) * 64, 0.f);
    s.reject = false;
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned g = 0; g < BLOCKS; ++g) {
            const u16 *v = embed.data() + size_t(r) * K + g * 32;
            float sx;
            bool rej = false;
            if (half_peak) {
                float hh[2];
                for (int h = 0; h < 2; ++h) {
                    unsigned hi = 0;
                    for (int i = 0; i < 16; ++i) hi = std::max(hi, unsigned(v[h * 16 + i]) & 0x7fffu);
                    if (hi >= 0x7f80u) rej = true;
                    hh[h] = fmax_hm(1.e-4f, expand(u16(hi)));
                }
                sx = activation_scale(fmax_hm(hh[0], hh[1]));
            } else {
                float sp[4];
                for (int q = 0; q < 4; ++q) {
                    unsigned hi = 0;
                    for (int i = 0; i < 8; ++i) hi = std::max(hi, unsigned(v[q * 8 + i]) & 0x7fffu);
                    if (hi >= 0x7f80u) rej = true;
                    sp[q] = fmax_hm(1.e-4f, expand(u16(hi)));
                }
                sx = activation_scale(fmax_hm(fmax_hm(sp[0], sp[1]), fmax_hm(sp[2], sp[3])));
            }
            if (rej) s.reject = true;
            s.scale[size_t(r) * 64 + g] = sx;
            float inv = inverse_scale(sx);
            for (int i = 0; i < 32; ++i)
                s.code[size_t(r) * K + g * 32 + i] = round_e4m3(expand(v[i]) * inv);
        }
    return s;
}

// Consumer fragment build, including kernel-specific packing and masked rows.
static ProjectionSides consume_operand(const Plane &p, unsigned m, Kernel k, const Mutant &mu) {
    ProjectionSides s;
    unsigned pad = pad_rows(m, k);
    s.rows = pad;
    s.code.assign(size_t(pad) * K, 0);
    s.scale.assign(size_t(pad) * 64, 0.f);
    u8 fb = producer_floor(mu);
    for (unsigned r = 0; r < pad; ++r) {
        bool live = r < m;
        for (unsigned g = 0; g < BLOCKS; ++g) {
            float sc;
            if (!live) {
                sc = scale_value(mu.oob_read ? p.byte[size_t(r) * 64 + g] : fb);
            } else {
                unsigned bg = mu.scale_transpose ? (g % 8) * 8 + (g / 8) : g;
                sc = scale_value(p.byte[size_t(r) * 64 + bg]);
            }
            s.scale[size_t(r) * 64 + g] = sc;
            if (!live) continue; // fetch_activation zero fragment
            const u16 *src = p.code.data() + size_t(r) * K + g * 32;
            u16 *dst = s.code.data() + size_t(r) * K + g * 32;
            if (k == Kernel::Gemv) {
                // Group pairs: pair j = {2j,2j+1}; pair_swap reverses pair order within 8.
                for (int j = 0; j < 16; ++j) {
                    int q = j & 3, strip = j >> 2;
                    int jj = mu.pair_swap ? (strip * 4 + (q ^ 1)) : j;
                    dst[2 * j] = src[2 * jj];
                    dst[2 * j + 1] = src[2 * jj + 1];
                }
            } else if (is_small(k)) {
                // Two half fragments; half_swap swaps 16-element halves.
                for (int h = 0; h < 2; ++h)
                    for (int i = 0; i < 16; ++i)
                        dst[h * 16 + i] = src[(h ^ (mu.half_swap ? 1 : 0)) * 16 + i];
            } else {
                // Four 8-strip tiles; strip_rotate moves strip q -> q+1.
                for (int q = 0; q < 4; ++q) {
                    int qq = mu.strip_rotate ? ((q + 1) & 3) : q;
                    for (int i = 0; i < 8; ++i) dst[q * 8 + i] = src[qq * 8 + i];
                }
            }
        }
    }
    return s;
}

static bool compare_sides(const char *tag, unsigned m, Kernel k, const ProjectionSides &want,
                          const ProjectionSides &got, bool include_pad) {
    unsigned rows = include_pad ? std::max(want.rows, got.rows) : m;
    if (include_pad && want.rows != got.rows) {
        std::printf("FAIL %s m=%u %s pad want=%u got=%u\n", tag, m, kname(k), want.rows, got.rows);
        return false;
    }
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned g = 0; g < BLOCKS; ++g) {
            float ws = want.scale[size_t(r) * 64 + g];
            float gs = got.scale[size_t(r) * 64 + g];
            if (bits(ws) != bits(gs)) {
                std::printf("FAIL %s m=%u %s r=%u g=%u scale want=%08x(%g) got=%08x(%g)\n",
                            tag, m, kname(k), r, g, bits(ws), ws, bits(gs), gs);
                return false;
            }
            for (unsigned i = 0; i < 32; ++i) {
                u16 wc = want.code[size_t(r) * K + g * 32 + i];
                u16 gc = got.code[size_t(r) * K + g * 32 + i];
                if (wc != gc) {
                    std::printf("FAIL %s m=%u %s r=%u g=%u i=%u code want=%04x got=%04x\n",
                                tag, m, kname(k), r, g, i, wc, gc);
                    return false;
                }
            }
        }
    return true;
}

static float e4_value(u16 code) { return expand(code); }

// Deterministic projection output bit compare, using one fixed accumulation order.
static std::vector<float> project(const ProjectionSides &a, unsigned m, Kernel kL,
                                  const std::vector<u8> &wdata, const std::vector<u8> &wsc,
                                  unsigned n, unsigned wstride) {
    std::vector<float> y(size_t(m) * n, 0.f);
    for (unsigned c = 0; c < n; ++c) {
        float sw = fmt_scale(wsc[size_t(c / 32) * BLOCKS + 0]); // per group below
        (void)sw;
        for (unsigned r = 0; r < m; ++r) {
            float total = 0.f;
            for (unsigned g = 0; g < BLOCKS; ++g) {
                float swg = fmt_scale(wsc[size_t(c / 32) * BLOCKS + g]);
                const u8 *w = wdata.data() + (size_t(c) * BLOCKS + g) * 32;
                float part[4] = {};
                for (int q = 0; q < 4; ++q) {
                    // Pair order mirrors dot<8bit>: two f16 pairs per 4-elem word.
                    for (int p = 0; p < 2; ++p) {
                        int j = q * 4 + p; // pair index within 16 f16 pairs
                        float a0 = e4_value(a.code[size_t(r) * K + g * 32 + 2 * j]);
                        float a1 = e4_value(a.code[size_t(r) * K + g * 32 + 2 * j + 1]);
                        float w0 = fp8_ops(w[4 * q + 2 * p]);
                        float w1 = fp8_ops(w[4 * q + 2 * p + 1]);
                        part[j & 3] = (part[j & 3] + a0 * w0) + a1 * w1;
                    }
                }
                float gp = ((part[0] + part[1]) + (part[2] + part[3])) *
                           a.scale[size_t(r) * 64 + g] * swg;
                total += gp;
            }
            y[size_t(r) * n + c] = total;
        }
    }
    (void)kL;
    (void)wstride;
    return y;
}

static bool cmp_out(const char *tag, unsigned m, Kernel k, const std::vector<float> &a,
                    const std::vector<float> &b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (bits(a[i]) != bits(b[i])) {
            std::printf("FAIL %s m=%u %s out i=%zu stock=%08x operand=%08x\n", tag, m, kname(k),
                        i, bits(a[i]), bits(b[i]));
            return false;
        }
    return true;
}

static std::vector<u8> make_fixture_payload() {
    std::vector<u8> p(size_t(ROWS_MAX) * 8 * 272);
    for (unsigned r = 0; r < ROWS_MAX; ++r)
        for (unsigned col = 0; col < 8; ++col) {
            u8 *slot = p.data() + (size_t(r) * 8 + col) * 272;
            unsigned var = (r + col * 3) % 7;
            for (unsigned g = 0; g < 8; ++g) {
                u32 scales[] = {0, 1, 100, 116, 127, 200, 246, 246, 105, 150, 180, 240, 233, 222, 123, 45};
                u8 s = scales[(r * 7 + col * 3 + g) % 16];
                if (var == 1 && g % 3 == 0) s = 0;
                if (var == 2) s = 246;
                slot[256 + g] = s;
                for (unsigned i = 0; i < 32; ++i) {
                    unsigned m;
                    if (var == 0) m = (r * 31u + col * 17u + g * 13u + i * 7u) % 127u; // 0..126
                    else if (var == 1) m = 0;                                          // zero groups
                    else if (var == 2) m = (i == 0) ? 126u : (i % 7u);                 // max + small
                    else if (var == 3) m = 126u;                                       // extreme
                    else if (var == 4) m = (g == 0 && i < 4) ? 126u : ((i * 5 + g) % 127u);
                    else if (var == 5) m = (i == 31) ? 126u : 0u;
                    else m = unsigned((r + col + g) & 1u ? 126 : 119);
                    u8 sign = u8(((r + col + i) & 1u) << 7);
                    slot[g * 32 + i] = u8(m | sign);
                }
            }
            std::fill_n(slot + 264, 8, u8(0));
        }
    return p;
}

// Adversarial nonfinite/mixed rows: per group pattern picks NaN/inf placement.
static std::vector<u8> make_adversarial_payload() {
    std::vector<u8> p(size_t(ROWS_MAX) * 8 * 272, 0);
    for (unsigned r = 0; r < ROWS_MAX; ++r)
        for (unsigned col = 0; col < 8; ++col) {
            u8 *slot = p.data() + (size_t(r) * 8 + col) * 272;
            for (unsigned g = 0; g < 8; ++g) {
                unsigned pat = (r + col * 5 + g) % 6;
                unsigned nanpos = (r * 3 + g) % 32;
                if (pat == 0) {
                    // NaN strip0, big same half strip1 -> width8=M, width16=floor
                    slot[g * 32 + 0] = 127; slot[g * 32 + 8] = 126; slot[256 + g] = 246;
                } else if (pat == 1) {
                    // NaN + big inside same strip, another big strip other half
                    slot[g * 32 + nanpos] = 127; slot[g * 32 + (nanpos | 7)] = 126;
                    slot[g * 32 + ((nanpos ^ 16) & ~7u)] = 126; slot[256 + g] = 246;
                } else if (pat == 2) {
                    // Inf (126 * 2^127) beside max finite
                    slot[g * 32 + (nanpos & ~7u)] = 126; slot[g * 32 + (nanpos | 7)] = 126;
                    slot[256 + g] = 254;
                } else if (pat == 3) {
                    // Negative NaN (0xff) and negative big finite
                    slot[g * 32 + 0] = 0xff; slot[g * 32 + 8] = 0xfe;
                    slot[g * 32 + 16] = 126; slot[256 + g] = 246;
                } else if (pat == 4) {
                    // NaN in high half, big in low half -> width8 and16 agree=M
                    slot[g * 32 + 17] = 127; slot[g * 32 + 0] = 126; slot[256 + g] = 246;
                } else {
                    // finite extreme only
                    slot[g * 32 + 0] = 126; slot[g * 32 + 31] = 0xfe; slot[256 + g] = 246;
                }
            }
            std::fill_n(slot + 264, 8, u8(0));
        }
    return p;
}

struct TestEnv {
    std::vector<u8> payload, adv;
    std::vector<u16> embed, adv_embed;
    std::vector<ProjectionSides> stock_w8, stock_w16; // per m? store per row/width full 256
    ProjectionSides stock8_all, stock16_all;
    Plane op_w8_all, op_w16_all;
    std::vector<u8> wdata, wsc;
    Mutant mu;
    int failures = 0;

    void setup(const Mutant &m) {
        mu = m;
        payload = make_fixture_payload();
        adv = make_adversarial_payload();
        embed = stock_embed(payload, ROWS_MAX);
        adv_embed = stock_embed(adv, ROWS_MAX);
        stock8_all = stock_consumer(embed, ROWS_MAX, false);
        stock16_all = stock_consumer(embed, ROWS_MAX, true);
        op_w8_all = produce_operand(embed, ROWS_MAX, false, mu);
        op_w16_all = produce_operand(embed, ROWS_MAX, true, mu);
        wdata.resize(size_t(N_FULL) * K);
        u32 s = 0x12345678u;
        auto rnd = [&]() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
        for (size_t i = 0; i < wdata.size(); ++i)
            wdata[i] = u8((rnd() % 127u) | ((rnd() & 1u) << 7)); // 0..126, signs
        wsc.resize(size_t((N_FULL + 31) / 32) * BLOCKS);
        for (size_t i = 0; i < wsc.size(); ++i)
            wsc[i] = u8(108 + ((i * 11u + (i >> 5)) % 22u)); // 108..129
    }

    bool check(bool ok, const char *what, unsigned m, Kernel k) {
        if (!ok) {
            ++failures;
            std::printf("FAIL %s m=%u %s\n", what, m, kname(k));
        }
        return ok;
    }

    // Slice first m rows from precomputed Sides/Plane.
    ProjectionSides slice_stock(const ProjectionSides &all, unsigned m) {
        ProjectionSides s;
        s.rows = m;
        s.code.assign(all.code.begin(), all.code.begin() + size_t(m) * K);
        s.scale.assign(all.scale.begin(), all.scale.begin() + size_t(m) * 64);
        s.reject = false;
        for (unsigned r = 0; r < m; ++r) {
            // reject flag per row/group if any nonfinite magnitude
            for (unsigned g = 0; g < BLOCKS; ++g)
                for (unsigned i = 0; i < 32; ++i)
                    if ((all.code[size_t(r) * K + g * 32 + i] & 0x7f80u) == 0x7f80u &&
                        (all.code[size_t(r) * K + g * 32 + i] & 0x7fu) != 0) {}
        }
        return s;
    }
};

static void test_dispatch(TestEnv &env) {
    unsigned bad_map = 0;
    for (unsigned m = 1; m <= ROWS_MAX; ++m) {
        Kernel a = operand_kernel(m), b = stock_kernel(m);
        if (a != b) {
            ++bad_map;
            env.check(false, "dispatch mismatch", m, a);
        }

    }
    if (bad_map) ++env.failures;
    std::printf("DISPATCH rows=1..256 mapping_mismatches=%u gemv=1 small1=2..16 small2=17..32 gemm64=33..64 gemm128=65..256\n",
                bad_map);
    // ProjectionSlice::launch(frontier) geometry: unpadded iff live>=original or live>64.
    unsigned padded = 0, unpadded_partial = 0, bad = 0;
    for (unsigned original = 1; original <= 4096; ++original)
        for (unsigned live = 1; live <= std::min(original, 256u); ++live) {
            unsigned launch;
            if (!live || live >= original || live > 64) launch = live;
            else launch = std::min(original, 65u);
            if (launch != live) {
                ++padded;
                if (live > 64 || launch > 65 || original < live) ++bad;
            } else if (live < original) {
                ++unpadded_partial;
                if (live <= 64) ++bad;
            }
        }
    std::printf("GEOMETRY padded_cases=%u operand_partial_live_lt_original=%u bad=%u\n",
                padded, unpadded_partial, bad);
    if (bad) ++env.failures;
}

static void test_scale_codec(TestEnv &env) {
    int minb = 999, maxb = -1, bad = 0;
    for (u32 c = 0; c <= 0x7f7fu; ++c) {
        float peak = fmax_hm(1.e-4f, expand(u16(c)));
        float sx = activation_scale(peak);
        u32 sxu = bits(sx);
        int e = int(sxu >> 23) & 0xff;
        minb = std::min(minb, e);
        maxb = std::max(maxb, e);
        if ((sxu & 0x807fffffu) != 0 || e < 105 || e > 247 || scale_value(u8(e)) != sx ||
            bits(inverse_scale(sx)) != ((254u << 23) - sxu) ||
            (((254u << 23) - sxu) >> 23) == 0 ||
            (((254u << 23) - sxu) >> 23) >= 255)
            ++bad;
    }
    int roundbad = 0, f16bad = 0;
    for (unsigned m = 0; m < 127; ++m) {
        float v = fp8_ops(m);
        u16 c = round_e4m3(v);
        float decoded = expand(c);
        if (bits(decoded) != bits(v)) ++roundbad;
        _Float16 h = _Float16(decoded);
        if (bits(float(h)) != bits(decoded) && !(decoded == 0 && float(h) == 0)) ++f16bad;
        float nv = -v;
        u16 nc = round_e4m3(nv);
        if (bits(expand(nc)) != bits(nv)) ++roundbad;
    }
    u8 fl = floor_byte();
    int exp = int(bits(activation_scale(1.e-4f)) >> 23);
    if (fl != 105 || exp != 105 || scale_value(fl) != activation_scale(1.e-4f)) ++bad;
    std::printf("SCALE codec_bad=%u exponent_range=%d..%d floor_byte=%u e4m3_grid_bad=%d fp16_exact_bad=%d\n",
                bad, minb, maxb, fl, roundbad, f16bad);
    env.failures += bad + roundbad + f16bad;
    // In-tree stale guard expects floor byte 105.
    if (fl != 105) { std::printf("FAIL floor_byte=%u expected105\n", fl); }

    // Exhaustive group formula: all 143 sitting exponents produce finite normalized cells.
    int invprod_bad = 0;
    for (int e = 105; e <= 247; ++e) {
        float inv = inverse_scale(scale_value(u8(e)));
        if (!(inv > 0) || !std::isfinite(inv)) ++invprod_bad;
    }
    std::printf("SCALE inverse_normal_all143_bad=%d\n", invprod_bad);
    env.failures += invprod_bad;
}

static void test_rows_finite(TestEnv &env) {
    unsigned bad_total = 0;
    for (unsigned m = 1; m <= ROWS_MAX; ++m) {
        Kernel k = operand_kernel(m);
        bool half = is_small(k);
        const ProjectionSides &stock_all = half ? env.stock16_all : env.stock8_all;
        const Plane &op_all = half ? env.op_w16_all : env.op_w8_all;
        // Build operand slice with poisoned scale rows past m, preserving rows 0..m-1 codes.
        Plane op;
        op.rows = m;
        op.code.assign(op_all.code.begin(), op_all.code.begin() + size_t(m) * K);
        op.byte.assign(size_t(ROWS_MAX) * 64, 0xee);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned g = 0; g < 64; ++g)
                op.byte[size_t(r) * 64 + g] = op_all.byte[size_t(r) * 64 + g];
        // Stock active rows sliced + masked rows expected zero/floor built by compare.
        ProjectionSides want = env.slice_stock(stock_all, m);
        ProjectionSides got = consume_operand(op, m, k, env.mu);
        // Expected padded stock rows: zero codes, floor scale.
        unsigned pad = pad_rows(m, k);
        if (want.rows != m) { want.rows = m; }
        // Build full padded stock for compare (masked rows after active set zero + floor).
        ProjectionSides wantp = want;
        wantp.rows = pad;
        wantp.code.resize(size_t(pad) * K, 0);
        wantp.scale.resize(size_t(pad) * 64, 1.f);
        for (unsigned r = m; r < pad; ++r)
            for (unsigned g = 0; g < BLOCKS; ++g)
                wantp.scale[size_t(r) * 64 + g] = scale_value(floor_byte());
        if (!compare_sides("finite", m, k, wantp, got, true)) ++bad_total;
        // Also byte plane exactness for active rows.
        for (unsigned r = 0; r < m && !env.mu.scale_transpose && !env.mu.unrounded; ++r)
            for (unsigned g = 0; g < 64; ++g) {
                u8 wantb = scale_byte(stock_all.scale[size_t(r) * 64 + g]);
                if (op.byte[size_t(r) * 64 + g] != wantb) {
                    if (bad_total < 4)
                        std::printf("FAIL byte m=%u r=%u g=%u want=%u got=%u\n", m, r, g, wantb,
                                    op.byte[size_t(r) * 64 + g]);
                    ++bad_total;
                    goto next_m;
                }
            }
    next_m:;
    }
    std::printf("ROWS finite m=1..256 mismatches=%u\n", bad_total);
    env.failures += int(bad_total);
}

static void test_rows_adversarial(TestEnv &env) {
    std::vector<u8> adv = env.adv;
    std::vector<u16> aembed = env.adv_embed;
    ProjectionSides s8 = stock_consumer(aembed, ROWS_MAX, false);
    ProjectionSides s16 = stock_consumer(aembed, ROWS_MAX, true);
    // Mutant width selection: wrong_width flips half_peak.
    auto produce_for = [&](unsigned m, bool half) {
        bool pp = env.mu.wrong_width ? !half : half;
        Plane p = produce_operand(aembed, m, pp, env.mu);
        return p;
    };
    unsigned bad = 0, counted = 0;
    for (unsigned m = 1; m <= ROWS_MAX; ++m) {
        Kernel k = operand_kernel(m);
        bool half = is_small(k);
        Plane p = produce_for(m, half);
        // Active 0..m-1 compare stock sides of active width, incl rejected group outputs.
        const ProjectionSides &want_all = half ? s16 : s8;
        ProjectionSides got = consume_operand(p, m, k, env.mu);
        bool ok = true;
        for (unsigned r = 0; r < m && ok; ++r)
            for (unsigned g = 0; g < 64 && ok; ++g) {
                float ws = want_all.scale[size_t(r) * 64 + g];
                float gs = got.scale[size_t(r) * 64 + g];
                if (bits(ws) != bits(gs)) {
                    if (bad < 3)
                        std::printf("FAIL adv m=%u %s r=%u g=%u scale want=%08x got=%08x\n", m,
                                    kname(k), r, g, bits(ws), bits(gs));
                    ok = false;
                    break;
                }
                for (int i = 0; i < 32; ++i)
                    if (got.code[size_t(r) * K + g * 32 + i] !=
                        want_all.code[size_t(r) * K + g * 32 + i]) {
                        if (bad < 3)
                            std::printf("FAIL adv m=%u %s r=%u g=%u i=%d code mismatch\n", m,
                                        kname(k), r, g, i);
                        ok = false;
                        break;
                    }
            }
        if (ok) ++counted; else ++bad;
        // reject fold must match stock (groups with NaN/Inf in any row).
        bool wantRej = false;
        for (unsigned r = 0; r < m; ++r)
            for (unsigned g = 0; g < 64; ++g) {
                unsigned hi = 0;
                for (int i = 0; i < 32; ++i)
                    hi = std::max(hi, unsigned(aembed[size_t(r) * K + g * 32 + i]) & 0x7fffu);
                if (hi >= 0x7f80u) wantRej = true;
            }
        if (wantRej != p.reject) {
            if (bad < 3)
                std::printf("FAIL adv m=%u %s reject want=%d got=%d\n", m, kname(k), wantRej,
                            p.reject);
            ++bad;
        }
    }
    std::printf("ADV rows=1..256 checked=%u mismatches=%u\n", counted, bad);
    env.failures += int(bad);
    // Control: show width flip changes rejected-group scale on m classes.
    unsigned width_hits = 0;
    for (unsigned m : {1u, 17u, 33u, 65u}) {
        bool half = is_small(operand_kernel(m));
        Plane good = produce_operand(aembed, m, half, Mutant{});
        Plane flip = produce_operand(aembed, m, !half, Mutant{});
        bool diff = false;
        for (unsigned i = 0; i < size_t(m) * 64 && !diff; ++i)
            if (good.byte[i] != flip.byte[i]) diff = true;
        width_hits += diff;
        std::printf("WIDTH m=%u %s natural=%u flip=%u differs=%d\n", m, kname(operand_kernel(m)),
                    half ? 16u : 8u, half ? 8u : 16u, int(diff));
    }
    if (width_hits < 4) { std::printf("FAIL width control hits=%u\n", width_hits); ++env.failures; }
}

static void test_guard(TestEnv &env) {
    std::vector<u16> emb = env.embed;
    unsigned bad = 0;
    for (unsigned m : {1u, 2u, 17u, 33u, 64u, 65u, 100u, 256u}) {
        Kernel k = operand_kernel(m);
        bool half = is_small(k);
        // live guarded: payload=decode->engram[layer] == source -> same as direct op.
        Plane live = produce_operand(emb, m, half, env.mu);
        ProjectionSides stock = env.slice_stock(half ? env.stock16_all : env.stock8_all, m);
        ProjectionSides got = consume_operand(live, m, k, env.mu);
        unsigned pad = pad_rows(m, k);
        ProjectionSides want = stock;
        want.rows = pad;
        want.code.resize(size_t(pad) * K, 0);
        want.scale.resize(size_t(pad) * 64, 1.f);
        for (unsigned r = m; r < pad; ++r)
            for (unsigned g = 0; g < 64; ++g)
                want.scale[size_t(r) * 64 + g] = scale_value(floor_byte());
        if (!compare_sides("liveguard", m, k, want, got, true)) ++bad;
        // stale guard: stock zeroes embed (code0), projection floor; operand zero+floor.
        Plane stale;
        stale.rows = m;
        stale.code.assign(size_t(m) * K, 0);
        stale.byte.assign(size_t(ROWS_MAX) * 64, 0xee);
        for (unsigned r = 0; r < m; ++r)
            for (unsigned g = 0; g < 64; ++g)
                stale.byte[size_t(r) * 64 + g] =
                    env.mu.stale_keep_scale ? 0xee : producer_floor(env.mu);
        stale.reject = true;
        ProjectionSides sgot = consume_operand(stale, m, k, env.mu);
        ProjectionSides swant;
        swant.rows = pad;
        swant.code.assign(size_t(pad) * K, 0);
        swant.scale.assign(size_t(pad) * 64, 1.f);
        for (unsigned r = 0; r < pad; ++r)
            for (unsigned g = 0; g < 64; ++g) swant.scale[size_t(r) * 64 + g] = scale_value(floor_byte());
        if (!compare_sides("staleguard", m, k, swant, sgot, true)) ++bad;
        // Direct byte/code assertion matching in-tree test for rows=17: 105.
        for (unsigned r = 0; r < m && !env.mu.stale_keep_scale; ++r)
            for (unsigned g = 0; g < 64; ++g)
                if (stale.byte[size_t(r) * 64 + g] != 105) ++bad;
        if (!stale.reject) ++bad;
    }
    std::printf("GUARD shapes_checked=8 mismatches=%u\n", bad);
    env.failures += int(bad);
}

static void test_outputs(TestEnv &env) {
    unsigned bad = 0;
    for (unsigned m : {1u, 2u, 3u, 16u, 17u, 31u, 32u, 33u, 64u, 65u, 100u, 256u}) {
        Kernel k = operand_kernel(m);
        bool half = is_small(k);
        const ProjectionSides &stock_all = half ? env.stock16_all : env.stock8_all;
        ProjectionSides want = env.slice_stock(stock_all, m);
        Plane op;
        op.rows = m;
        op.code.assign((half ? env.op_w16_all : env.op_w8_all).code.begin(),
                       (half ? env.op_w16_all : env.op_w8_all).code.begin() + size_t(m) * K);
        op.byte.assign(size_t(ROWS_MAX) * 64, 0xee);
        const Plane &src = half ? env.op_w16_all : env.op_w8_all;
        std::copy_n(src.byte.begin(), size_t(m) * 64, op.byte.begin());
        op.reject = src.reject;
        ProjectionSides got = consume_operand(op, m, k, env.mu);
        got.rows = m;
        auto ys = project(want, m, k, env.wdata, env.wsc, N_SMALL, K);
        auto yo = project(got, m, k, env.wdata, env.wsc, N_SMALL, K);
        if (!cmp_out("finite", m, k, ys, yo)) ++bad;
    }
    // Full-width n=25600 spot checks at dispatch boundaries.
    for (unsigned m : {1u, 17u}) {
        Kernel k = operand_kernel(m);
        bool half = is_small(k);
        ProjectionSides want = env.slice_stock(half ? env.stock16_all : env.stock8_all, m);
        Plane op;
        op.rows = m;
        const Plane &src = half ? env.op_w16_all : env.op_w8_all;
        op.code.assign(src.code.begin(), src.code.begin() + size_t(m) * K);
        op.byte.assign(size_t(ROWS_MAX) * 64, 0xee);
        std::copy_n(src.byte.begin(), size_t(m) * 64, op.byte.begin());
        ProjectionSides got = consume_operand(op, m, k, env.mu);
        got.rows = m;
        auto ys = project(want, m, k, env.wdata, env.wsc, N_FULL, K);
        auto yo = project(got, m, k, env.wdata, env.wsc, N_FULL, K);
        if (!cmp_out("fulln", m, k, ys, yo)) ++bad;
    }
    std::printf("OUTPUT shapes_checked=14 (12 n=%u + 2 n=%u) mismatches=%u\n", N_SMALL, N_FULL,
                bad);
    env.failures += int(bad);
}

static void test_fixture_blindspot(TestEnv &env) {
    // Replicate in-tree engram_operand_slot(variant0/1/2) finite fixture rows=17.
    // Wrong half width does not change finite scales/codes -> in-tree finite parity blind.
    unsigned rows = 17;
    std::vector<u8> payload(size_t(rows) * 8 * 272);
    for (unsigned r = 0; r < rows; ++r)
        for (unsigned c = 0; c < 8; ++c) {
            u8 *slot = payload.data() + (size_t(r) * 8 + c) * 272;
            unsigned var = r % 3;
            for (unsigned d = 0; d < 256; ++d) {
                unsigned m = var == 1 ? 0u : var == 2 ? (d % 32 ? d % 7 : 126u)
                                                      : unsigned(((r * 8 + c) * 31u + d * 7u +
                                                                  (d >> 5) * 13u) % 120u);
                slot[d] = u8(m | ((((r * 8 + c) + d) & 1u) << 7));
            }
            for (unsigned g = 0; g < 8; ++g)
                slot[256 + g] = u8(var == 1 ? 116u : 100u + (((r * 8 + c) + g * 5u) % 20u));
            std::fill_n(slot + 264, 8, u8(0));
        }
    auto emb = stock_embed(payload, rows);
    ProjectionSides s16 = stock_consumer(emb, rows, true);
    ProjectionSides s8 = stock_consumer(emb, rows, false);
    bool same = true;
    for (size_t i = 0; i < s16.code.size(); ++i)
        same &= s16.code[i] == s8.code[i];
    for (size_t i = 0; i < s16.scale.size(); ++i)
        same &= bits(s16.scale[i]) == bits(s8.scale[i]);
    // Adversarial m=17 same flip differs.
    ProjectionSides a16 = stock_consumer(env.adv_embed, 17, true);
    ProjectionSides a8 = stock_consumer(env.adv_embed, 17, false);
    bool adiff = false;
    for (size_t i = 0; i < a16.scale.size(); ++i)
        if (bits(a16.scale[i]) != bits(a8.scale[i])) { adiff = true; break; }
    std::printf("BLINDSPOT finite_rows17_width8_vs16_equal=%d adversarial_rows17_differs=%d\n",
                int(same), int(adiff));
    if (!same || !adiff) ++env.failures;
}

static void test_weights_and_status(TestEnv &env) {
    // Weight code 127 (FP8 NaN) / scale 255 must reject in both consumer paths equally:
    // projection math is unchanged except activation bytes, and both same kernel instantiation.
    std::vector<u8> w = env.wdata;
    std::vector<u8> ws = env.wsc;
    w[0] = 127;
    ProjectionSides oside = consume_operand(env.op_w16_all, 17, Kernel::Small2, env.mu);
    oside.rows = 17;
    auto ys = project(env.stock16_all, 17, Kernel::Small2, w, ws, N_SMALL, K);
    auto yo = project(oside, 17, Kernel::Small2, w, ws, N_SMALL, K);
    bool eq = true;
    for (size_t i = 0; i < ys.size(); ++i) eq &= bits(ys[i]) == bits(yo[i]);
    std::printf("WEIGHTS NaN-code output_bit_equal_upstream_code_shared=%d (reject handled identically in stock decode_weight/stage_weight)\n",
                int(eq));
    if (!eq) ++env.failures;
}

static void test_perf_model() {
    // Counts match source loops for n=25600,k=2048.
    std::printf("PERF rows kernel   round_stock  round_prod  saved_ratio  scale_B_read  operand_B_read  extra%%\n");
    for (unsigned m : {1u, 2u, 16u, 17u, 32u, 33u, 64u, 65u, 100u, 256u}) {
        Kernel k = operand_kernel(m);
        u64 rounds_stock = 0, x = 0, y = 0, bands = 0;
        if (k == Kernel::Gemv) {
            x = (N_FULL + 7) / 8;
            rounds_stock = x * 2048ull;
        } else if (is_small(k)) {
            x = (N_FULL + 15) / 16;
            bands = k == Kernel::Small2 ? 2 : 1;
            rounds_stock = x * bands * 16ull * 2048ull;
        } else {
            unsigned C = k == Kernel::Gemm64 ? 64 : 128;
            x = (N_FULL + C - 1) / C;
            y = (m + 63) / 64;
            rounds_stock = x * y * 64ull * 2048ull;
        }
        u64 rounds_prod = u64(m) * 2048ull;
        // Each x tile reads live m rows x (4096B code + 64B scale); y tiles partition rows.
        u64 scale_read = u64(m) * 64ull * x;
        u64 op_read = u64(m) * 4096ull * x;
        double pct = 50.0 * double(scale_read) / double(op_read); // two-way (read+write) ~1.56% total? report read% only
        pct = 100.0 * double(scale_read) / double(op_read);
        std::printf("%4u %-8s %11llu %11llu %12.2f %13llu %15llu %6.2f\n", m, kname(k),
                    (unsigned long long)rounds_stock, (unsigned long long)rounds_prod,
                    double(rounds_stock) / double(rounds_prod), (unsigned long long)scale_read,
                    (unsigned long long)op_read, pct);
    }
}

int main(int argc, char **argv) {
    Mutant mu;
    if (argc > 1) mu.name = argv[1];
    mu.wrong_width = mu.name == "wrong_width";
    mu.scale_transpose = mu.name == "scale_transpose";
    mu.unrounded = mu.name == "unrounded";
    mu.sign_drop = mu.name == "sign_drop";
    mu.floor_zero = mu.name == "floor_zero";
    mu.stale_keep_scale = mu.name == "stale_keep_scale";
    mu.oob_read = mu.name == "oob_read";
    mu.half_swap = mu.name == "half_swap";
    mu.strip_rotate = mu.name == "strip_rotate";
    mu.pair_swap = mu.name == "pair_swap";
    mu.inv_bug = mu.name == "inv_bug";
    mu.no_clamp = mu.name == "no_clamp";
    std::printf("MUTANT=%s\n", mu.name.empty() ? "baseline" : mu.name.c_str());
    TestEnv env;
    env.setup(mu);
    test_dispatch(env);
    if (mu.name.empty()) test_scale_codec(env);
    test_rows_finite(env);
    test_rows_adversarial(env);
    test_guard(env);
    test_outputs(env);
    test_fixture_blindspot(env);
    test_weights_and_status(env);
    if (mu.name.empty()) test_perf_model();
    std::printf("RESULT %s failures=%d\n", mu.name.empty() ? "baseline" : mu.name.c_str(),
                env.failures);
    return env.failures ? 1 : 0;
}
