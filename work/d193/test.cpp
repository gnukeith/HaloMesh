// D193 host harness: bit parity (4 flush modes) + mutants + issued/cold ledger.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using u16 = uint16_t;
static float fp(u32 x) { return std::bit_cast<float>(x); }
static u32 bits(float x) { return std::bit_cast<u32>(x); }
static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", why); std::exit(1); }
}
static void fail(const char* why, const char* d = "") {
    std::fprintf(stderr, "FAIL %s %s\n", why, d); std::exit(1);
}

// ---- flush modes (a139 bits: bit0 keep input denorm, bit1 keep output) ----
static int g_mode = 3;
static float h_in(float x) {
    return (g_mode & 1) ? x
                        : ((bits(x) & 0x7fffffffu) < 0x00800000u
                               ? std::copysign(0.f, x) : x);
}
static float h_out(float x) {
    return (g_mode & 2) ? x
                        : ((bits(x) & 0x7fffffffu) < 0x00800000u
                               ? std::copysign(0.f, x) : x);
}
static float h_add(float a, float b) { return h_out(h_in(a) + h_in(b)); }
static float h_mul(float a, float b) { return h_out(h_in(a) * h_in(b)); }
static float h_mac(float a, float b, float c) {
    return h_out(std::fma(h_in(a), h_in(b), h_in(c)));
}
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __fadd_rn h_add
#define __fmul_rn h_mul
#define __fmaf_rn h_mac
struct Dim { unsigned x = 1, y = 1, z = 1; };
static Dim threadIdx, blockIdx, blockDim, gridDim;
static bool staging;
static void atomicOr(u32* p, u32 v) { *p |= v; }
#define __syncthreads() do { if (staging) return; } while (false)
#include "w2_desc.hip"

using hm_desc::DescSlot;
using hm_desc::kSlotBytes;

// ---- fixture ----
static u32 g_seed = 0xd193;
static u32 rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed; }
static float rnd_pow2() {
    const u32 r = rnd();
    if ((r & 7u) < 2u) return fp(1u << ((r >> 8u) % 23u));      // subnormal power
    return fp(((118u + ((r >> 8u) % 13u)) << 23u));             // 2^-9 .. 2^3
}
static float rnd_act(int kind) {
    if (kind == 0) return 0.f;
    if (kind == 1) return fp((((rnd() % 12u) + 90u) << 23u) | ((rnd() & 1u) << 31u));
    if (kind == 2) return fp((1u << (rnd() % 23u)) | ((rnd() & 1u) << 31u));  // subnormal
    return fp((((rnd() % 12u) + 90u) << 23u) | (rnd() & 0x7fffffu) | ((rnd() & 1u) << 31u));
}

struct Fix {
    u32 N = 0, G = 0, K = 0, U = 0;
    u32 ss = 0, cs = 0, stride = 0, recb = 0;
    std::vector<u8> codes, scales;            // native logical for pack
    std::vector<u8> lay;                      // HMNL body+128 header per slot
    std::vector<u32> masks;                   // U*G live union
    std::vector<float> act, asc;              // U*G*32, U*G
    std::vector<DescSlot> desc;               // U tables
    std::vector<float> desc_out;

    void init(u32 N_, u32 G_, u32 K_, u32 U_) {
        N = N_; G = G_; K = K_; U = U_;
        ss = (N + 127u) / 128u * 128u;
        cs = (N + 255u) / 256u * 128u;
        stride = ss + 32u * cs;
        recb = 128u + G * stride;
        lay.assign(size_t(U) * recb, 0u);
        masks.assign(size_t(U) * G, 0u);
        act.assign(size_t(U) * G * 32u, 0.f);
        asc.assign(size_t(U) * G, 1.f);
        desc.resize(U);
    }
    u8* block(u32 s, u32 g) { return lay.data() + size_t(s) * recb + 128u + size_t(g) * stride; }
    const u8* block(u32 s, u32 g) const { return lay.data() + size_t(s) * recb + 128u + size_t(g) * stride; }
    void random_body(u8 scale_lo = 115, u8 scale_hi = 130, int code_hi = 15) {
        for (u32 s = 0; s < U; ++s) {
            std::memset(lay.data() + size_t(s) * recb, 0x5a, 128u);
            for (u32 g = 0; g < G; ++g) {
                u8* b = block(s, g);
                for (u32 r = 0; r < N; ++r)
                    b[r] = u8(scale_lo + (rnd() % (scale_hi - scale_lo + 1u)));
                for (u32 j = 0; j < 32u; ++j) {
                    for (u32 rp = 0; rp < (N + 1u) / 2u; ++rp) {
                        u8 lo = u8(rnd() % (u32(code_hi) + 1u));
                        u8 hi = (2u * rp + 1u < N) ? u8(rnd() % (u32(code_hi) + 1u)) : 0u;
                        b[ss + size_t(j) * cs + rp] = u8(lo | (hi << 4));
                    }
                }
            }
        }
    }
    // set pattern masks and matching activations; slot pattern same.
    void set_pattern(const char* name) {
        for (u32 s = 0; s < U; ++s) {
            for (u32 g = 0; g < G; ++g) {
                u32 m = 0;
                const uint32_t h = (g * 2654435761u + s * 97u) ^ 0x9e3779b9u;
                if (!std::strcmp(name, "full")) m = 0xffffffffu;
                else if (!std::strcmp(name, "halfzeros")) m = 0xaaaaaaaau;  // 50% col zeros
                else if (!std::strcmp(name, "paired")) {
                    if ((g & 3u) < 2u) m = 0x00030003u;
                } else if (!std::strcmp(name, "scattered")) {
                    // 112/224 active via stride permutation, one random live col
                    if (((g * 89u + 17u) % 224u) < 112u) m = 1u << ((h >> 8u) % 32u);
                } // empty -> 0
                masks[size_t(s) * G + g] = m;
                for (u32 j = 0; j < 32u; ++j) {
                    const bool live = (m >> j) & 1u;
                    float x = 0.f;
                    if (live) {
                        const u32 r = rnd();
                        if ((r & 7u) == 0u) x = 0.f;                      // live zero
                        else if ((r & 7u) == 1u) x = fp((r & 1u) << 31u); // -0
                        else if ((r & 7u) == 2u) x = fp((1u << (r % 20u)) | ((r & 1u) << 31u));
                        else x = rnd_act(3);
                    }
                    act[(size_t(s) * G + g) * 32u + j] = x;
                }
                asc[size_t(s) * G + g] = ((g + s) % 19u == 0u) ? rnd_pow2() : 1.f;
            }
        }
    }
    void prep(bool load_bad = false) {
        for (u32 s = 0; s < U; ++s)
            hm_desc::prep_slot_host(masks.data() + size_t(s) * G, act.data(),
                                    asc.data(), s, G, load_bad, desc[s]);
    }
    void set_gap_witness() {
        // Every wave: k0 term +minnormal, k1 term -(minnormal+ulp) -> sum -2^-149
        // (subnormal via two normals in mode0 input flush), then trailing dead k2..27.
        // A139 trailing dead +0 canonicalizes to +0; skipping dead leaves -0 at finish.
        N = 64; G = 224; K = 7168; U = 1;
        ss = 128; cs = 128; stride = ss + 32 * cs; recb = 128 + G * stride;
        lay.assign(recb, 0); masks.assign(G, 0); act.assign(size_t(G) * 32u, 0.f);
        asc.assign(G, 1.f); desc.resize(1);
        std::memset(lay.data(), 0, 128);
        for (u32 g = 0; g < G; ++g) {
            u8* b = block(0, g);
            for (u32 r = 0; r < N; ++r) b[r] = 127; // ws = 1.0
            b[ss + 0 * cs + 0] = 0x01u;             // row0 code 0.5, row1 code 0
        }
        auto& a = act;
        for (u32 w = 0; w < 8; ++w) {
            const u32 g0 = w, g1 = w + 8u;
            masks[g0] = 1u; a[size_t(g0) * 32u + 0] = fp(0x01000000u);   // 2^-125
            masks[g1] = 1u; a[size_t(g1) * 32u + 0] = -fp(0x01000002u);  // -(2^-125+2^-148)
            asc[g0] = asc[g1] = 1.f;
        }
    }
};

// ---- independent A139 dense replay (same arithmetic/order) ----
static void a139_ref(const Fix& f, std::vector<float>& y) {
    y.assign(size_t(f.U) * f.N, fp(0x7fc00001));
    for (u32 s = 0; s < f.U; ++s) {
        for (u32 tile = 0; tile < (f.N + 63u) / 64u; ++tile) {
            // per-wave sums and finish tree
            float partial[8][64];
            for (u32 wave = 0; wave < 8; ++wave) {
                for (u32 lane = 0; lane < 32u; ++lane) {
                    const u32 n = tile * 64u + 2u * lane;
                    float sum[2] = {0.f, 0.f};
                    for (u32 g = wave; g < f.G; g += 8u) {
                        const size_t a = size_t(s) * f.G + g;
                        const u8* blk = f.block(s, g);
                        u16 sc = 0;
                        if (n + 1 < f.N) std::memcpy(&sc, blk + n, 2);
                        else if (n < f.N) sc = blk[n];
                        const float av = f.asc[a];
                        const u32 mask = f.masks[a];
                        float p[2][4]{};
                        bool pres = false;
                        for (u32 j = 0; j < 32u; ++j) {
                            const float x = f.act[32u * a + j];
                            const u32 mag = bits(x) & 0x7fffffffu;
                            pres |= mag != 0u && mag < (25u << 23u);
                            const bool live = (mask >> j) & 1u;
                            if (!live && !pres) continue;
                            const u8 b = blk[f.ss + size_t(j) * f.cs + n / 2u];
                            const u32 q = (j / 2u) % 4u;
                            p[0][q] = h_mac(x, hm_desc::code(b & 15u), p[0][q]);
                            p[1][q] = h_mac(x, hm_desc::code(b >> 4u), p[1][q]);
                        }
                        for (u32 i = 0; i < 2; ++i) {
                            const u32 sb = (sc >> (8u * i)) & 255u;
                            const float ws = fp(sb ? (sb << 23u) : 0x00400000u);
                            const float v = h_add(h_add(p[i][0], p[i][1]), h_add(p[i][2], p[i][3]));
                            sum[i] = h_add(sum[i], h_mul(h_mul(v, av), ws));
                        }
                    }
                    partial[wave][lane] = sum[0];
                    partial[wave][lane + 32u] = sum[1];
                }
            }
            for (u32 t = 0; t < 64u; ++t) {
                const u32 n = tile * 64u + t;
                if (n >= f.N) break;
                const u32 col = t / 2u + (t % 2u) * 32u;
                float v[4];
                for (u32 i = 0; i < 4; ++i) v[i] = h_add(partial[i][col], partial[i + 4u][col]);
                const float z = h_add(h_add(v[0], v[2]), h_add(v[1], v[3]));
                y[size_t(s) * f.N + n] = z;
            }
        }
    }
}

static u32 run_desc(Fix& f) {
    std::vector<float> y(size_t(f.U) * f.N + 2u, fp(0x7fc00001));
    u32 err = 0;
    blockDim = {256u, 1u, 1u};
    gridDim = {unsigned((f.N + 63u) / 64u), f.U, 1u};
    for (unsigned by = 0; by < gridDim.y; ++by)
        for (unsigned bx = 0; bx < gridDim.x; ++bx) {
            blockIdx = {bx, by, 0u};
            for (bool first : {true, false}) {
                staging = first;
                for (unsigned t = 0; t < 256u; ++t) {
                    threadIdx = {t, 0u, 0u};
                    hm_w2_desc_fast8<224>(f.lay.data(), f.desc.data(), f.act.data(),
                                          f.asc.data(), y.data() + 1, int(f.N),
                                          int(f.G), int(f.K), &err);
                }
            }
        }
    check(bits(y.front()) == 0x7fc00001u && bits(y.back()) == 0x7fc00001u, "output bounds");
    f.desc_out = std::move(y);
    return err;
}
// tiny extension storage for result (kept out of aggregate use)
namespace { }

static void parity_case(Fix& f, const char* tag) {
    f.prep(false);
    for (u32 s = 0; s < f.U; ++s)
        check(hm_desc::validate_desc_exact(f.desc[s], f.masks.data() + size_t(s) * f.G,
                                           f.act.data(), f.asc.data(), s, f.G, false) == 0u,
              "validate_desc_exact");
    for (int mode = 0; mode < 4; ++mode) {
        g_mode = mode;
        std::vector<float> ref;
        a139_ref(f, ref);
        u32 e = run_desc(f);
        if (e != 0u) { std::fprintf(stderr, "status=%x tag=%s mode=%d\n", e, tag, mode); fail("valid status"); }
        for (u32 s = 0; s < f.U; ++s)
            for (u32 n = 0; n < f.N; ++n) {
                float got = f.desc_out[1 + size_t(s) * f.N + n];
                float want = ref[size_t(s) * f.N + n];
                if (bits(got) != bits(want)) {
                    std::fprintf(stderr, "tag=%s m=%d s=%u n=%u want=%08x got=%08x\n",
                                 tag, mode, s, n, bits(want), bits(got));
                    fail("parity");
                }
            }
    }
    g_mode = 3;
}

// ---- ledger ----
enum Cat { C_META, C_ASC, C_WS, C_ACT, C_WD, C_PRD, C_PWR, C_LOAD, NCAT };
static const char* catn[NCAT] = {"META", "ASC", "WS", "ACT", "WD", "PRD", "PWR", "LOAD"};
struct Val {
    u64 bytes[NCAT]{}, is[NCAT]{}, il[NCAT]{};
    std::vector<uint64_t> cs[NCAT], cl[NCAT];
    void range(int c, u64 a, u64 len) {
        if (!len) return;
        bytes[c] += len;
        u64 s0 = a >> 5, s1 = (a + len - 1u) >> 5;
        u64 l0 = a >> 7, l1 = (a + len - 1u) >> 7;
        is[c] += s1 - s0 + 1u;
        il[c] += l1 - l0 + 1u;
        for (u64 x = s0; x <= s1; ++x) cs[c].push_back(x);
        for (u64 x = l0; x <= l1; ++x) cl[c].push_back(x);
    }
    void scatter(int c, u64 base, const std::vector<u32>& offs, u64 unit) {
        if (offs.empty()) return;
        bytes[c] += u64(offs.size()) * unit;
        std::vector<uint64_t> ss, ll;
        for (u32 o : offs) {
            u64 a = base + u64(o) * unit;
            ss.push_back(a >> 5); ll.push_back(a >> 7);
        }
        auto ded = [](std::vector<uint64_t>& v) {
            std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
        };
        ded(ss); ded(ll);
        is[c] += ss.size(); il[c] += ll.size();
        cs[c].insert(cs[c].end(), ss.begin(), ss.end());
        cl[c].insert(cl[c].end(), ll.begin(), ll.end());
    }
    void finish() {
        for (int c = 0; c < NCAT; ++c) {
            auto ded = [](std::vector<uint64_t>& v) {
                std::sort(v.begin(), v.end()); v.erase(std::unique(v.begin(), v.end()), v.end());
            };
            ded(cs[c]); ded(cl[c]);
        }
    }
    u64 sb() const { u64 x = 0; for (auto b : bytes) x += b; return x; }
    u64 ss() const { u64 x = 0; for (auto b : is) x += b; return x; }
    u64 sl() const { u64 x = 0; for (auto b : il) x += b; return x; }
    u64 uc_s() const { u64 x = 0; for (auto& v : cs) x += v.size(); return x; }
    u64 uc_l() const { u64 x = 0; for (auto& v : cl) x += v.size(); return x; }
    u64 cat_b(int c) const { return bytes[c]; }
};

// per slot addresses (relative slot bases; each slot offset distinct)
struct Bases { u64 mask, asc, act, lay, tab; };
static Bases bases_for(const Fix& f, u32 slot) {
    // disjoint 64-bit address domains, slot spacing aligned 128
    return {slot * 896ull + 0x10000000ull,
            slot * 896ull + 0x20000000ull,
            slot * 28672ull + 0x30000000ull,
            slot * f.recb + 0x100000000ull,
            slot * 1024ull + 0x200000000ull};
}

static void cost_a139(const Fix& f, u32 slot, Val& v, bool load_scale = false) {
    const Bases b = bases_for(f, slot);
    const u32 tiles = (f.N + 63u) / 64u;
    for (u32 tile = 0; tile < tiles; ++tile) {
        const u32 n = tile * 64u;
        for (u32 wave = 0; wave < 8u; ++wave)
            for (u32 g = wave; g < f.G; g += 8u) {
                v.range(C_META, b.mask + 4ull * g, 4);
                v.range(C_ASC, b.asc + 4ull * g, 4);
                const u8* blk = f.block(slot, g);
                v.range(C_WS, b.lay + 128ull + u64(g) * f.stride + n, 64);
                for (u32 j = 0; j < 32u; ++j)
                    v.range(C_ACT, b.act + (u64(g) * 32u + j) * 4u, 4);
                const u32 mask = f.masks[size_t(slot) * f.G + g];
                const u32 used = g == f.G - 1 ? f.K - 32u * g : 32u;
                for (u32 j = 0; j < 32u && j < used; ++j) {
                    if ((mask >> j) & 1u) {
                        const u64 off = 128ull + u64(g) * f.stride + f.ss +
                                        u64(j) * f.cs + u64(tile) * 32u;
                        v.range(C_WD, b.lay + off, 32);
                    }
                }
                (void)blk;
            }
    }
    if (load_scale) {
        for (u32 g = 0; g < f.G; ++g)
            v.range(C_LOAD, b.lay + 128ull + u64(g) * f.stride, f.N);
    }
}

static void cost_desc(const Fix& f, u32 slot, Val& v, bool load_scale = false) {
    const Bases b = bases_for(f, slot);
    const u32 tiles = (f.N + 63u) / 64u;
    const u32 maxk = (f.G + 7u) / 8u;
    // prep: warp chunks of 32 masks; dead asc/act; header+entry stores
    u32 offs[8] = {}, cnts[8] = {};
    for (u32 w = 0; w < 8u; ++w) offs[w] = cnts[w] = 0;
    // recount from masks to know wave offsets (same order as prep)
    for (u32 w = 0; w < 8u; ++w) {
        // count active k in wave
        u32 c = 0;
        for (u32 k = 0; k < maxk; ++k) {
            u32 g = w + 8u * k;
            if (g < f.G && f.masks[size_t(slot) * f.G + g]) c++;
        }
        cnts[w] = c;
    }
    // offsets prefix
    { u32 s = 0; for (u32 w = 0; w < 8u; ++w) { offs[w] = s; s += cnts[w]; } }
    for (u32 c = 0; c * 32u < f.G; ++c) {
        const u32 lo = c * 32u, hi = std::min(f.G, lo + 32u);
        v.range(C_PRD, b.mask + 4ull * lo, 4ull * (hi - lo));
        std::vector<u32> dead_g;
        for (u32 g = lo; g < hi; ++g)
            if (!f.masks[size_t(slot) * f.G + g]) dead_g.push_back(g);
        v.scatter(C_PRD, b.asc, dead_g, 4);            // dead asc coalesced chunk
        for (u32 g : dead_g)
            v.range(C_PRD, b.act + u64(g) * 128u, 128); // dead act row check
    }
    v.range(C_PWR, b.tab, 128);                        // 8 headers
    for (u32 w = 0; w < 8u; ++w)
        if (cnts[w]) v.range(C_PWR, b.tab + 128ull + 4ull * offs[w], 4ull * cnts[w]);
    // traversal
    for (u32 tile = 0; tile < tiles; ++tile) {
        const u32 n = tile * 64u;
        for (u32 wave = 0; wave < 8u; ++wave) {
            v.range(C_META, b.tab + 16ull * wave, 16);
            u32 out_i = 0;
            for (u32 k = 0; k < maxk; ++k) {
                const u32 g = wave + 8u * k;
                if (g >= f.G) break;
                const u32 mask = f.masks[size_t(slot) * f.G + g];
                if (!mask) continue;
                v.range(C_META, b.tab + 128ull + 4ull * (offs[wave] + out_i), 4);
                out_i++;
                v.range(C_ASC, b.asc + 4ull * g, 4);
                v.range(C_WS, b.lay + 128ull + u64(g) * f.stride + n, 64);
                for (u32 j = 0; j < 32u; ++j)
                    v.range(C_ACT, b.act + (u64(g) * 32u + j) * 4u, 4);
                const u32 used = g == f.G - 1 ? f.K - 32u * g : 32u;
                for (u32 j = 0; j < 32u && j < used; ++j) {
                    if ((mask >> j) & 1u) {
                        const u64 off = 128ull + u64(g) * f.stride + f.ss +
                                        u64(j) * f.cs + u64(tile) * 32u;
                        v.range(C_WD, b.lay + off, 32);
                    }
                }
            }
        }
    }
    if (load_scale) {
        for (u32 g = 0; g < f.G; ++g)
            v.range(C_LOAD, b.lay + 128ull + u64(g) * f.stride, f.N);
    }
}

struct Row {
    const char* pat; u32 U, active, dead;
    u64 prep_b, prep_ops, table_b; // per-slot prep, total table/ops
    u64 a_s, a_l, d_s, d_l;       // issued traversal sectors/lines (all cats)
    u64 a_bytes, d_bytes;         // traversal bytes
    u64 a_us, a_ul, d_us, d_ul;   // unique cold footprint
    u64 d_step_s, d_step_l, d_step_b;  // prep+traversal issued/bytes
    u64 load_b, load_s, load_l;
    double gr_s, gr_l, gr_b;      // (step+load)/(A139+load)
    double gr0_s, gr0_l, gr0_b;   // step only / A139 step
};

int main() {
    // ---------------- parity/negative ----------------
    long checks = 0;
    auto parity = [&](Fix& f, const char* tag) { parity_case(f, tag); checks++; };
    for (const char* p : {"empty", "paired", "scattered", "full", "halfzeros"}) {
        Fix f; f.init(64, 224, 7168, 2); f.random_body(); f.set_pattern(p);
        std::string tag = std::string("N64G224U2_") + p; parity(f, tag.c_str());
    }
    // full production N+tails
    {
        Fix f; f.init(1536, 224, 7168, 1); f.random_body(); f.set_pattern("halfzeros");
        parity(f, "N1536G224U1_halfzeros");
        std::vector<float> ref; g_mode = 3; a139_ref(f, ref);
        f.prep(false); u32 e = run_desc(f);
        check(e == 0, "prod status");
        for (u32 n = 0; n < f.N; ++n) {
            check(bits(ref[n]) == bits(f.desc_out[1 + n]), "prod N1536 bits");
            checks++;
        }
    }
    for (u32 N : {1u, 17u, 65u}) {
        Fix f; f.init(N, 224, 7168, 2); f.random_body(); f.set_pattern("scattered");
        std::string tag = "N" + std::to_string(N) + "_scatteredU2"; parity(f, tag.c_str());
    }
    {
        Fix f; f.init(64, 74, 2360, 1); f.random_body(); f.set_pattern("paired");
        parity(f, "G74K2360_paired");
    }
    {
        Fix f; f.set_gap_witness(); parity(f, "gap_witness");
    }
    // dead scale 255 caught at load; flag reaches consumer status
    {
        Fix f; f.init(64, 224, 7168, 1); f.random_body(); f.set_pattern("paired");
        f.prep(false);
        // clear group 3 (dead in paired? g3 dead) scale row0=255 after prep: load catches
        u32 gd = 3; check(f.masks[gd] == 0, "gd dead");
        f.block(0, gd)[0] = 255;
        bool load_bad = hm_desc::record_scale_bad(f.lay.data(), f.N, f.G);
        check(load_bad, "load scan dead255");
        f.prep(true);
        u32 e = run_desc(f);
        check((e & hm_desc::scale) != 0u, "load flag scale");
        checks++;
    }
    // dead asc invalid / dead act nonzero flags
    {
        Fix f; f.init(32, 224, 7168, 1); f.random_body(); f.set_pattern("paired");
        f.asc[3] = 0.f;  // g3 dead
        f.prep(false);
        u32 e = run_desc(f);
        check((e & hm_desc::scale) != 0u, "dead asc scale");
        checks++;
    }
    {
        Fix f; f.init(32, 224, 7168, 1); f.random_body(); f.set_pattern("paired");
        std::memset(f.act.data() + 32 * 3, 0, 128);
        f.act[32 * 3 + 7] = 1.f;
        f.prep(false);
        u32 e = run_desc(f);
        check((e & hm_desc::activity) != 0u, "dead act activity");
        checks++;
    }
    // ---------------- mutated stale/duplicate descriptor tests ----------------
    {
        Fix f; f.init(64, 224, 7168, 1); f.random_body(); f.set_pattern("scattered");
        f.prep(false);
        g_mode = 3;
        DescSlot good = f.desc[0];
        // find wave0 off/cnt
        u32 off = (good.hw[0].w0 >> 8) & 0x1ffu, cnt = good.hw[0].w0 & 31u;
        check(cnt > 0, "mutation wave0 active");
        // (1) stale entry mask: consumer hash catches
        f.desc[0] = good; f.desc[0].ent[off] ^= 3u;
        u32 e = run_desc(f);
        check((e & hm_desc::desc_err) != 0u, "stale mask consumer desc");
        // (2) stale zero entry
        f.desc[0] = good; f.desc[0].ent[off] = 0u;
        e = run_desc(f);
        check((e & hm_desc::desc_err) != 0u, "stale zero consumer desc");
        // (3) coherent stale mask + rehash: consumer hash passes, validator rejects
        f.desc[0] = good;
        g_mode = 3; check(run_desc(f) == 0, "good run");
        f.desc[0] = good;
        {
            u32 k0 = __builtin_ctz(f.desc[0].hw[0].bitmap);
            u32 g0 = 0u + 8u * k0;
            u32 om = f.masks[size_t(g0)];
            u32 jlive = 0, jdead = 0;
            for (u32 j = 0; j < 32; ++j) {
                bool nz = (bits(f.act[size_t(g0) * 32u + j]) & 0x7fffffffu) != 0u;
                if (nz && ((om >> j) & 1u)) { jlive = j; break; }
            }
            for (u32 j = 0; j < 32; ++j)
                if ((bits(f.act[size_t(g0) * 32u + j]) & 0x7fffffffu) == 0u) { jdead = j; break; }
            u32 nm = (om & ~(1u << jlive)) | (1u << jdead);
            f.desc[0].ent[off] = nm;
            u32 h = hm_desc::kHashInit, idx = off, rem = f.desc[0].hw[0].bitmap;
            for (u32 i = 0; i < cnt; ++i) {
                u32 k = __builtin_ctz(rem); rem &= rem - 1u;
                h = hm_desc::hsh_step(h, f.desc[0].ent[idx + i], k);
            }
            f.desc[0].hw[0].hash = h;
            check(hm_desc::validate_desc_exact(f.desc[0], f.masks.data(), f.act.data(),
                                               f.asc.data(), 0, f.G, false) != 0u,
                  "coherent stale validator");
            u32 e2 = run_desc(f);
            check((e2 & hm_desc::desc_err) == 0u, "coherent stale consumer hash ok");
            check(e2 != 0u, "coherent stale drops live x -> activity");
            (void)jlive;
        }
        // (4) duplicate/alias descriptor wave: wave1 offset = wave0 offset (consumer hash mismatch)
        f.desc[0] = good;
        if ((f.desc[0].hw[1].w0 & 31u) > 0) {
            u32 w1 = f.desc[0].hw[1].w0;
            w1 = (w1 & ~0x1ff00u) | (off << 8u);
            f.desc[0].hw[1].w0 = w1;
            e = run_desc(f);
            check((e & hm_desc::desc_err) != 0u, "duplicate alias consumer desc");
            check(hm_desc::validate_desc_exact(f.desc[0], f.masks.data(), f.act.data(),
                                               f.asc.data(), 0, f.G, false) != 0u,
                  "duplicate alias validator");
        }
        // (5) duplicate bit/count mutation in bitmap: flip dead k on
        f.desc[0] = good;
        {
            // find a dead k bit in wave0
            u32 bm = f.desc[0].hw[0].bitmap;
            u32 kd = 0;
            while (kd < 28u && ((bm >> kd) & 1u)) kd++;
            if (kd < 28u) {
                f.desc[0].hw[0].bitmap = bm | (1u << kd);
                e = run_desc(f);
                check((e & hm_desc::desc_err) != 0u, "duplicate bit popcount desc");
            }
        }
        // (6) header magic/offset out-of-range
        f.desc[0] = good; f.desc[0].hw[0].magic ^= 1u;
        check((run_desc(f) & hm_desc::desc_err) != 0u, "magic desc");
        f.desc[0] = good;
        f.desc[0].hw[0].w0 = (f.desc[0].hw[0].w0 & ~0x1ff00u) | (224u << 8u);
        check((run_desc(f) & hm_desc::desc_err) != 0u, "offset desc");
        checks += 7;
    }
    // ---------------- cost ledger ----------------
    std::printf("# D193 cost ledger (N=1536 G=224 K=7168, 24 tiles/slot; issued warp sector/line reqs)\n");
    std::vector<Row> rows;
    const char* pats[] = {"empty", "paired", "scattered", "full", "halfzeros"};
    for (const char* p : pats) {
        for (u32 U : {1u, 2u, 4u, 8u}) {
            Fix f; f.init(1536, 224, 7168, U); f.random_body(127, 127); f.set_pattern(p);
            f.prep(false);
            for (u32 s = 0; s < U; ++s)
                check(hm_desc::validate_desc_exact(f.desc[s], f.masks.data() + size_t(s) * f.G,
                                                   f.act.data(), f.asc.data(), s, f.G, false) == 0u,
                      "cost validate");
            Val av, dv;
            u64 active = 0, dead = 0;
            for (u32 s = 0; s < U; ++s) {
                for (u32 g = 0; g < f.G; ++g) (f.masks[size_t(s) * f.G + g] ? active : dead)++;
                cost_a139(f, s, av, false);
                cost_desc(f, s, dv, false);
            }
            av.finish(); dv.finish();
            // prep-only ledger (1 slot) for ops/table
            u64 prep_b = 0, prep_ops = 0, table_b = 0;
            {
                Val pv;
                cost_desc(f, 0, pv, false);
                // extract prep categories only? recompute cleanly:
                prep_b = pv.bytes[C_PRD] + pv.bytes[C_PWR];
                prep_ops = 0;
            }
            {
                hm_desc::PrepCounts pc = hm_desc::prep_slot_host(
                    f.masks.data(), f.act.data(), f.asc.data(), 0, f.G, false, f.desc[0]);
                prep_ops = pc.mask_words + pc.dead_asc_heads + pc.dead_act_words +
                           pc.active * 2u + pc.hash_steps; // load/check/pack+hash
                prep_ops *= U;
            }
            table_b = 128ull * U + 4ull * active; // written header+entry payload
            // load-time scale scan
            u64 load_b = u64(U) * f.G * f.N;
            u64 load_s = u64(U) * ((f.N / 32ull) * f.G); // per-g contiguous ranges
            u64 load_l = u64(U) * ((f.N / 128ull) * f.G);
            Row r{};
            r.pat = p; r.U = U; r.active = active / U; r.dead = dead / U;
            r.prep_b = prep_b; r.prep_ops = prep_ops; r.table_b = table_b;
            r.a_s = av.ss(); r.a_l = av.sl(); r.a_bytes = av.sb();
            r.a_us = av.uc_s(); r.a_ul = av.uc_l();
            u64 d_trav_s = 0, d_trav_l = 0, d_trav_b = 0;
            for (int c = C_META; c <= C_WD; ++c) {
                d_trav_s += dv.is[c]; d_trav_l += dv.il[c]; d_trav_b += dv.bytes[c];
            }
            r.d_s = d_trav_s; r.d_l = d_trav_l; r.d_bytes = d_trav_b;
            r.d_step_s = dv.ss(); r.d_step_l = dv.sl(); r.d_step_b = dv.sb();
            std::vector<uint64_t> us, ul;
            for (int c = 0; c < C_LOAD; ++c) {
                us.insert(us.end(), dv.cs[c].begin(), dv.cs[c].end());
                ul.insert(ul.end(), dv.cl[c].begin(), dv.cl[c].end());
            }
            std::sort(us.begin(), us.end()); us.erase(std::unique(us.begin(), us.end()), us.end());
            std::sort(ul.begin(), ul.end()); ul.erase(std::unique(ul.begin(), ul.end()), ul.end());
            r.d_us = us.size(); r.d_ul = ul.size();
            r.load_b = load_b; r.load_s = load_s; r.load_l = load_l;
            r.gr_s = double(r.d_step_s + load_s) / double(std::max<u64>(1, r.a_s + load_s));
            r.gr_l = double(r.d_step_l + load_l) / double(std::max<u64>(1, r.a_l + load_l));
            r.gr_b = double(r.d_step_b + load_b) / double(std::max<u64>(1, r.a_bytes + load_b));
            r.gr0_s = double(r.d_step_s) / double(std::max<u64>(1, r.a_s));
            r.gr0_l = double(r.d_step_l) / double(std::max<u64>(1, r.a_l));
            r.gr0_b = double(r.d_step_b) / double(std::max<u64>(1, r.a_bytes));
            rows.push_back(r);
        }
    }
    // U=1 breakdown per cat A139 vs desc
    for (const char* p : pats) {
        Fix f; f.init(1536, 224, 7168, 1); f.random_body(127, 127); f.set_pattern(p);
        f.prep(false);
        Val av, dv; cost_a139(f, 0, av, false); cost_desc(f, 0, dv, false);
        av.finish(); dv.finish();
        std::printf("CAT %-9s", p);
        for (int c = C_META; c <= C_WD; ++c)
            std::printf(" %s:%llu/%llu->%llu/%llu", catn[c],
                        (unsigned long long)av.is[c], (unsigned long long)av.il[c],
                        (unsigned long long)dv.is[c], (unsigned long long)dv.il[c]);
        std::printf(" PRD:%llus/%llul PWR:%llus/%llul\n",
                    (unsigned long long)dv.is[C_PRD], (unsigned long long)dv.il[C_PRD],
                    (unsigned long long)dv.is[C_PWR], (unsigned long long)dv.il[C_PWR]);
        checks++;
    }
    std::printf("\n# pattern U act/slot prep/slot tableTot prepOpsTot | A139trav_s/l descTrav_s/l | step(A139->desc)s/l bytes | growth_step(noLoad) s/l/b | growth_step+load | coldL A->D | load_once_b/s/l\n");
    for (const Row& r : rows) {
        std::printf("%-9s U=%u act=%3llu/224 prep=%lluB tab=%lluB ops=%llu | "
                    "%llu/%llu -> %llu/%llu | step %llu/%llu -> %llu/%llu %.0f->%.0fB | "
                    "g %.5f/%.5f/%.5f | +load %.5f/%.5f/%.5f | coldL %llu->%llu | load %llu/%llu/%llu\n",
                    r.pat, r.U, (unsigned long long)r.active,
                    (unsigned long long)r.prep_b, (unsigned long long)r.table_b,
                    (unsigned long long)r.prep_ops,
                    (unsigned long long)r.a_s, (unsigned long long)r.a_l,
                    (unsigned long long)r.d_s, (unsigned long long)r.d_l,
                    (unsigned long long)r.a_s, (unsigned long long)r.a_l,
                    (unsigned long long)r.d_step_s, (unsigned long long)r.d_step_l,
                    (double)r.a_bytes, (double)r.d_step_b,
                    r.gr0_s, r.gr0_l, r.gr0_b,
                    r.gr_s, r.gr_l, r.gr_b,
                    (unsigned long long)r.a_ul, (unsigned long long)r.d_ul,
                    (unsigned long long)r.load_b, (unsigned long long)r.load_s,
                    (unsigned long long)r.load_l);
    }
    // per-slot prep detail for patterns (table)
    std::printf("\n# per-slot prep/traversal payload (N1536,G224,U1)\n");
    for (const char* p : pats) {
        Fix f; f.init(1536, 224, 7168, 1); f.random_body(127, 127); f.set_pattern(p);
        f.prep(false);
        hm_desc::PrepCounts pc = hm_desc::prep_slot_host(f.masks.data(), f.act.data(),
                                                         f.asc.data(), 0, f.G, false, f.desc[0]);
        Val av, dv; cost_a139(f, 0, av, false); cost_desc(f, 0, dv, false);
        av.finish(); dv.finish();
        std::printf("PREP %-9s mask_rd=%u dead=%u dead_asc=%u dead_act=%u pack=%u hash=%u "
                    "ops=%u tab_wr=%lluB rd=%lluB scratch=896B "
                    "meta(mask+asc) A139=%lluB/%llus/%llul desc=%lluB/%llus/%llul "
                    "maskonly A139=%llus/%llul desc=%llus/%llul coldMetaL %llu->%llu "
                    "tableColdL=%llu\n",
                    p, pc.mask_words, pc.dead, pc.dead_asc_heads, pc.dead_act_words,
                    pc.active, pc.hash_steps,
                    pc.mask_words + pc.dead_asc_heads + pc.dead_act_words +
                        pc.active + pc.hash_steps,
                    (unsigned long long)dv.bytes[C_PWR], (unsigned long long)dv.bytes[C_PRD],
                    (unsigned long long)(av.bytes[C_META] + av.bytes[C_ASC]),
                    (unsigned long long)(av.is[C_META] + av.is[C_ASC]),
                    (unsigned long long)(av.il[C_META] + av.il[C_ASC]),
                    (unsigned long long)(dv.bytes[C_META] + dv.bytes[C_ASC]),
                    (unsigned long long)(dv.is[C_META] + dv.is[C_ASC]),
                    (unsigned long long)(dv.il[C_META] + dv.il[C_ASC]),
                    (unsigned long long)av.is[C_META], (unsigned long long)av.il[C_META],
                    (unsigned long long)dv.is[C_META], (unsigned long long)dv.il[C_META],
                    (unsigned long long)av.cl[C_META].size(),
                    (unsigned long long)dv.cl[C_META].size(),
                    (unsigned long long)((128ull + 4ull * pc.active + 127ull) / 128ull));
        checks++;
    }
    std::printf("PASS parity+status+mutation+ledger checks=%ld\n", checks);
    return 0;
}
