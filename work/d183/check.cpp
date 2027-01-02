// D183 differential CPU harness: replays dense_orig (4 rows/lane),
// reference_orig (2 rows/lane masked sparse) and w2_dense2 (2 rows/lane
// unmasked) after an emulated barrier, plus an independent scalar model.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using std::vector;
static float fp(u32 x) { return std::bit_cast<float>(x); }
static u32 bits(float x) { return std::bit_cast<u32>(x); }
static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", why); std::exit(1); }
}

static int mode = 3;
static float flush(float x) {
    return (bits(x) & 0x7fffffffu) < 0x800000u ? std::copysign(0.f, x) : x;
}
static float in(float x) { return (mode & 1) ? x : flush(x); }
static float out(float x) { return (mode & 2) ? x : flush(x); }
static float add(float a, float b) { return out(in(a) + in(b)); }
static float mul(float a, float b) { return out(in(a) * in(b)); }
static float mac(float a, float b, float c) { return out(std::fma(in(a), in(b), in(c))); }

struct Dim { unsigned x = 1, y = 1, z = 1; };
static Dim threadIdx, blockIdx, blockDim, gridDim;
static bool staging;
static void atomicOr(u32* p, u32 v) { *p |= v; }
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do { if (staging) return; } while (false)
#define __fadd_rn add
#define __fmul_rn mul
#define __fmaf_rn mac

#include "dense_orig.hip"
#include "reference_orig.hip"
#include "w2_dense2.hip"

static int stride_of(int n) {
    return ((n + 127) / 128 + 32 * ((n + 255) / 256)) * 128;
}

struct Data {
    int n, g, k, u;
    vector<u8> codes;     // [u][n][g][16] packed nibble byte pairs
    vector<u8> scales;    // [u][n][g] E8M0
    vector<u8> packed;    // HMNL v1 records
    vector<u32> mask;     // [u][g]
    vector<float> x;      // [u][g][32]
    vector<float> asc;    // [u][g]
    Data(int N, int G, int K, int U)
        : n(N), g(G), k(K), u(U), codes(size_t(N) * G * U * 16, 0),
          scales(size_t(N) * G * U, 127), mask(size_t(G) * U, 0),
          x(size_t(G) * U * 32, 0.f), asc(size_t(G) * U, 1.f) {}

    float scalar(int e, int r) const {
        static constexpr float table[16] = {
            0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
        float lane[8]{};
        for (int i = 0; i < g; i++) {
            int w = (e * n + r) * g + i, a = e * g + i;
            float p[4]{};
            for (int q = 0; q < 16; q++) {
                u8 b = codes[size_t(16 * w + q)];
                float& t = p[q % 4];
                t = mac(x[size_t(32 * a + 2 * q)], table[b & 15], t);
                t = mac(x[size_t(32 * a + 2 * q + 1)], table[b >> 4], t);
            }
            float v = add(add(p[0], p[1]), add(p[2], p[3]));
            u32 s = scales[size_t(w)];
            float ws = fp(s ? (s << 23) : 0x00400000u);
            float term = mul(mul(v, asc[size_t(a)]), ws);
            lane[i % 8] = add(lane[i % 8], term);
        }
        for (int step = 4; step; step /= 2)
            for (int l = 0; l < step; l++)
                lane[l] = add(lane[l], lane[l + step]);
        return lane[0];
    }
};

static void pack(Data& d) {
    int ss = (d.n + 127) / 128 * 128, cs = (d.n + 255) / 256 * 128;
    int bs = stride_of(d.n);
    d.packed.assign(size_t(128 + bs * d.g) * d.u, 0);
    for (int e = 0; e < d.u; e++)
        for (int r = 0; r < d.n; r++)
            for (int i = 0; i < d.g; i++) {
                int w = (e * d.n + r) * d.g + i;
                u8* b = d.packed.data() + e * (128 + d.g * bs) + 128 + i * bs;
                b[r] = d.scales[size_t(w)];
                for (int j = 0; j < 32; j++) {
                    int nib = (d.codes[size_t(16 * w + j / 2)] >> (4 * (j % 2))) & 15;
                    b[ss + j * cs + r / 2] |= u8(nib << (4 * (r % 2)));
                }
            }
}

static bool roundtrip(const Data& d) {
    int ss = (d.n + 127) / 128 * 128, cs = (d.n + 255) / 256 * 128;
    int bs = stride_of(d.n);
    size_t pos = 0;
    for (int e = 0; e < d.u; e++) {
        pos += 128;
        for (int i = 0; i < d.g; i++) {
            for (int r = 0; r < d.n; r++)
                if (d.packed.at(pos++) != d.scales[size_t((e * d.n + r) * d.g + i)])
                    return false;
            while (pos % 128) if (d.packed.at(pos++)) return false;
            for (int j = 0; j < 32; j++) {
                for (int r = 0; r < d.n; r += 2) {
                    u8 b = d.packed.at(pos++);
                    for (int h = 0; h < 2; h++) {
                        int rr = r + h;
                        int want = 0;
                        if (rr < d.n) {
                            int w = ((e * d.n + rr) * d.g + i) * 16 + j / 2;
                            want = (d.codes[size_t(w)] >> (4 * (j % 2))) & 15;
                        }
                        if (((b >> (4 * h)) & 15) != want) return false;
                    }
                }
                while (pos % 128) if (d.packed.at(pos++)) return false;
            }
        }
    }
    return pos == d.packed.size() && ss > 0 && cs > 0 && bs > 0;
}

struct Res {
    u32 err = 0;
    vector<float> y;
};

enum Kind { ORIG_DENSE = 0, CAND_DENSE = 1, ORIG_SPARSE = 2 };

static Res run(const Data& d, Kind kind, unsigned threads = 256,
               int gridx = -1, int gridy = -1, int gridz = 1) {
    Res out;
    const size_t margin = 4;
    out.y.assign(size_t(d.n) * d.u + 2 * margin, fp(0x7fc00001));
    u32 err = 0;
    blockDim = {threads, 1, 1};
    gridDim = {unsigned(gridx < 0 ? (d.n + (kind == ORIG_DENSE ? 127 : 63)) /
                                       (kind == ORIG_DENSE ? 128 : 64)
                                 : gridx),
               unsigned(gridy < 0 ? d.u : gridy), unsigned(gridz)};
    const unsigned gy = gridDim.y;
    for (unsigned e = 0; e < gy; e++)
        for (unsigned b = 0; b < gridDim.x; b++) {
            blockIdx = {b, e, 0};
            for (bool first : {true, false}) {
                staging = first;
                for (unsigned t = 0; t < threads; t++) {
                    threadIdx = {t, 0, 0};
                    float* yn = out.y.data() + margin;
                    if (kind == ORIG_DENSE)
                        hm_w2_dense<224>(d.packed.data(), d.x.data(), d.asc.data(),
                                         yn, d.n, d.g, d.k, &err);
                    else if (kind == CAND_DENSE)
                        hm_w2_dense2<224>(d.packed.data(), d.x.data(), d.asc.data(),
                                          yn, d.n, d.g, d.k, &err);
                    else
                        hm_w2_nm_fast8<224>(d.packed.data(), d.mask.data(),
                                            d.x.data(), d.asc.data(), yn, d.n,
                                            d.g, d.k, &err);
                }
            }
        }
    for (size_t i = 0; i < margin; i++)
        check(bits(out.y[i]) == 0x7fc00001u && bits(out.y[out.y.size() - 1 - i]) == 0x7fc00001u,
              "output bounds sentinel");
    out.err = err;
    out.y.erase(out.y.begin(), out.y.begin() + margin);
    out.y.resize(size_t(d.n) * d.u);
    return out;
}

static int rows = 0, cases = 0;

static void compare_modes(Data& d, bool modes4, bool sparse_ok, bool scalar_dense) {
    pack(d);
    check(roundtrip(d), "packed roundtrip");
    int m0 = 0, m1 = modes4 ? 4 : 1;
    if (!modes4) m0 = mode = 3;
    for (int mi = m0; mi < m1; mi++) {
        if (modes4) mode = mi;
        Res a = run(d, ORIG_DENSE), c = run(d, CAND_DENSE), s = run(d, ORIG_SPARSE);
        check(a.err == c.err, "status cand vs orig dense");
        check(s.err == a.err, "status sparse vs orig dense");
        if (sparse_ok) {
            for (size_t i = 0; i < a.y.size(); i++)
                if (bits(a.y[i]) != bits(s.y[i])) {
                    std::fprintf(stderr, "sparse N=%d G=%d K=%d m=%d i=%zu d=%08x s=%08x\n",
                                 d.n, d.g, d.k, mode, i, bits(a.y[i]), bits(s.y[i]));
                    check(false, "bits sparse vs orig dense");
                }
        }
        for (size_t i = 0; i < a.y.size(); i++)
            if (bits(a.y[i]) != bits(c.y[i])) {
                std::fprintf(stderr, "cand N=%d G=%d K=%d U=%d m=%d i=%zu d=%08x c=%08x\n",
                             d.n, d.g, d.k, d.u, mode, i, bits(a.y[i]), bits(c.y[i]));
                check(false, "bits cand vs orig dense");
            }
        if (scalar_dense) {
            for (int e = 0; e < d.u; e++)
                for (int r = 0; r < d.n; r++) {
                    float want = d.scalar(e, r);
                    float got = a.y[size_t(e * d.n + r)];
                    if (std::isfinite(want) && bits(want) != bits(got)) {
                        std::fprintf(stderr, "scalar N=%d G=%d K=%d U=%d m=%d e=%d r=%d want=%08x got=%08x\n",
                                     d.n, d.g, d.k, d.u, mode, e, r, bits(want), bits(got));
                        check(false, "scalar vs orig dense");
                    }
                }
            cases++;
        }
        rows += d.n * d.u;
    }
}

static u32 seed = 0xd183u;
static u32 rnd() { seed = 1664525u * seed + 1013904223u; return seed; }

static void gen_pattern(Data& d, int pattern) {
    for (auto& b : d.codes) b = u8(rnd() >> 24);
    for (auto& s : d.scales) s = u8(110 + ((rnd() >> 16) % 28));
    for (int a = 0; a < d.u * d.g; a++) {
        int gi = a % d.g;
        int used = gi == d.g - 1 ? d.k - 32 * gi : 32;
        u32 pick = rnd();
        d.asc[size_t(a)] = fp((100u + (rnd() % 32u)) << 23); // 2^-27..2^4
        if ((pick & 0xffu) == 0u) d.asc[size_t(a)] = fp(0x00400000u); // 2^-127
        for (int j = 0; j < 32; j++) {
            u32 r = rnd();
            bool live = false;
            if (j < used) {
                switch (pattern) {
                case 0: live = true; break;                       // all live
                case 1: live = (j == (a % used)); break;          // single bit
                case 2: live = ((j & 1) == 0); break;             // alternating
                case 3: live = ((r >> 28) < 3u); break;           // ~19%
                case 4: live = ((r >> 28) < 3u); break;           // masked + force
                case 5: live = false; break;                      // all dead
                case 6: live = (j < used) && (j == 31 || j == 0); break;
                default: live = true; break;
                }
            }
            d.x[size_t(32 * a + j)] = fp(r & 0x80000000u);
            if (live) {
                d.mask[size_t(a)] |= 1u << j;
                int ex = 96 + int((r >> 23) % 32); // 2^-31..2^0
                u32 mant = (r & 0x7fffffu) & ~1u;
                if (mant == 0) mant = 0x200000u;
                d.x[size_t(32 * a + j)] = fp(((r & 0x80000000u) | (u32(ex) << 23) | mant));
            }
            (void)used;
        }
        // pattern 4: every in-range bit forced (including zero x entries).
        if (pattern == 4) {
            d.mask[size_t(a)] = used == 32 ? 0xffffffffu : ((1u << used) - 1u);
        }
        // pattern 5 keeps mask 0; pattern 0/2/6 already cover all forced bits.
        if (pattern == 1 && used > 0 && (d.mask[size_t(a)] & ((1u << used) - 1u)) == 0)
            d.mask[size_t(a)] |= 1u << (a % used);
    }
}

static void differential(int n, int g, int k, int u, int pattern, bool modes4,
                         bool scalar_dense = true) {
    Data d(n, g, k, u);
    gen_pattern(d, pattern);
    compare_modes(d, modes4, true, scalar_dense);
}

static void sign_case() {
    Data d(1, 24, 768, 1);
    for (int l = 0; l < 8; l++) {
        for (int a : {l, l + 8}) {
            d.mask[size_t(a)] = 1;
            d.x[size_t(32 * a)] = a < 8 ? fp(0xbf800001u) : 1.f;
            d.asc[size_t(a)] = fp(0x00800000u);
            d.codes[size_t(16 * a)] = 2;
        }
        int a = l + 16;
        d.mask[size_t(a)] = 0x55;
        std::fill_n(d.codes.begin() + 16 * a, 16, u8(0x88));
        for (int q = 0; q < 4; q++) {
            d.x[size_t(32 * a + 2 * q)] = fp(0x00800000u);
            d.codes[size_t(16 * a + q)] = 0x89;
        }
    }
    pack(d);
    check(roundtrip(d), "sign pack");
    bool witnessed = false;
    for (mode = 0; mode < 4; mode++) {
        // mode2 = input flush only (DAZ): negative subnormal cancellation -> -0.
        Res a = run(d, ORIG_DENSE), c = run(d, CAND_DENSE), s = run(d, ORIG_SPARSE);
        check(a.err == 0 && c.err == 0 && s.err == 0, "sign status");
        check(bits(a.y[0]) == bits(c.y[0]) && bits(a.y[0]) == bits(s.y[0]), "sign bits");
        if (bits(a.y[0]) == 0x80000000u) witnessed = true;
        check(bits(a.y[0]) == bits(d.scalar(0, 0)), "sign scalar");
    }
    check(witnessed, "negative zero witness");
    mode = 3;
    cases++; rows++;
    std::printf("sign_case ok (-0 witness)\n");
}

static void rounding_witnesses() {
    // (a) p-tree: p={1, 2^-24, 2^-24, 2^-24}; tree=(p0+p1)+(p2+p3)
    // gives 1+2^-23; flat left chain gives 1.
    {
        Data d(1, 1, 32, 1);
        d.scales[0] = 127;
        d.asc[0] = 1.f;
        for (int j = 0; j < 32; j++) d.x[size_t(j)] = 0.f;
        std::fill(d.codes.begin(), d.codes.end(), 0);
        d.codes[0] = 2;                    // j0 low row0 w=1
        d.x[0] = 1.f;
        d.codes[1] = 2; d.x[2] = fp(0x33800000u); // 2^-24
        d.codes[2] = 2; d.x[4] = fp(0x33800000u);
        d.codes[3] = 2; d.x[6] = fp(0x33800000u);
        for (int a = 0; a < 1; a++) {
            // also mark non-zero bits live for sparse (only j=0,2,4,6)
            d.mask[0] = (1u << 0) | (1u << 2) | (1u << 4) | (1u << 6);
        }
        compare_modes(d, false, true, true);
        check(bits(run(d, CAND_DENSE).y[0]) == 0x3f800001u, "p-tree witness value");
    }
    // (b) (v*asc)*ws overflow vs (v*ws)*asc finite: v=2^40, asc=2^100.
    {
        Data d(1, 1, 32, 1);
        d.scales[0] = 27;              // ws=2^-100
        d.asc[0] = fp(227u << 23);     // 2^100
        d.codes[0] = 2;                // w=1
        d.x[0] = fp((127u + 40u) << 23); // 2^40
        d.mask[0] = 1;
        pack(d);
        Res a = run(d, ORIG_DENSE), c = run(d, CAND_DENSE), s = run(d, ORIG_SPARSE);
        check(a.err == 8u && c.err == 8u && s.err == 8u, "mul-order witness overflow");
        // finish rejects nonfinite without writing the row: sentinel stays.
        check(bits(a.y[0]) == 0x7fc00001u && bits(c.y[0]) == bits(a.y[0]), "mul-order y");
        cases++;
    }
    // (c) finish tree: v={1, 2^-24, 0, 2^-24,0,0,0,0};
    // ((v0+v2)+(v1+v3))=1+2^-23 vs ((v0+v1)+(v2+v3))=1.0.
    {
        Data d(1, 8, 256, 1);
        for (int g = 0; g < 8; g++) d.scales[size_t(g)] = 127;
        for (int g = 0; g < 8; g++) {
            d.asc[size_t(g)] = 1.f;
            if (g > 3) continue;
            u32 xb = g == 0 ? 0x3f800000u : (g == 2 ? 0u : 0x33800000u);
            d.codes[size_t(16 * g)] = 2; // row0 group g byte0 low nibble=1.0
            d.x[size_t(32 * g)] = fp(xb);
            d.mask[size_t(g)] = 1;
        }
        compare_modes(d, false, true, true);
        Res c = run(d, CAND_DENSE);
        check(bits(c.y[0]) == 0x3f800001u, "finish-tree witness value");
    }
    mode = 3;
    std::printf("rounding witnesses ok\n");
}

static void controls() {
    mode = 3;
    // Slot isolation + stale bounds.
    {
        Data d(65, 9, 257, 2);
        std::fill(d.codes.begin(), d.codes.end(), u8(0x22));
        d.x.assign(d.x.size(), 0.f);
        d.mask.assign(d.mask.size(), 0);
        int a = 1 * 9 + 8; // slot1 last group, used=1
        d.x[size_t(32 * a)] = 1.f;
        d.mask[size_t(a)] = 1;
        pack(d);
        Res a0 = run(d, ORIG_DENSE), c = run(d, CAND_DENSE), s = run(d, ORIG_SPARSE);
        check(a0.err == 0 && c.err == 0 && s.err == 0, "slot status");
        for (size_t i = 0; i < a0.y.size(); i++)
            check(bits(a0.y[i]) == bits(c.y[i]) && bits(a0.y[i]) == bits(s.y[i]), "slot bits");
        check(bits(c.y[size_t(65)]) == 0x3f800000u && bits(c.y[size_t(66)]) == 0x3f800000u,
              "slot1 rows");
        check(bits(c.y[0]) == 0u, "slot0 zero");
    }
    // Validation/fault controls (N=65 tail rows and K tail).
    {
        Data d(65, 9, 257, 2);
        std::fill(d.codes.begin(), d.codes.end(), u8(0x72));
        d.x[size_t(32 * 8 + 0)] = 1.f; // slot0 g8 j0
        d.mask[size_t(8)] = 1;
        pack(d);
        // wantbits: required bits; exact: require err==exact on all 3; sparse_e:
        // optional exact sparse status when sparse is allowed to differ.
        auto errs = [&](const char* why, u32 wantbits, int exact, int sparse_e = -1) {
            Res a = run(d, ORIG_DENSE), c = run(d, CAND_DENSE), s = run(d, ORIG_SPARSE);
            if (wantbits == 0) check(a.err == 0 && c.err == 0, why);
            else check((a.err & wantbits) == wantbits && a.err == c.err, why);
            if (exact >= 0) check(a.err == u32(exact), why);
            if (sparse_e >= 0) check(s.err == u32(sparse_e), "sparse control");
            else if (wantbits != 0 || exact == 0)
                check(s.err == a.err, "sparse status equal");
        };
        errs("baseline", 0, 0, 0);
        // Missing live bit for sparse -> activity, dense/cand ignore mask.
        d.mask[size_t(8)] = 0;
        errs("sparse missing bit", 0, 0, 2);
        // Tail bit set in mask: dense/cand ignore, sparse flags tail.
        d.mask[size_t(8)] = 3;
        errs("sparse tail mask bit", 0, 0, 2);
        d.mask[size_t(8)] = 1;
        // Nonzero x in tail K: all three activity.
        d.x[size_t(32 * 8 + 1)] = fp(0x80000000u); // -0 tail is legal
        errs("-0 tail legal", 0, 0, 0);
        d.x[size_t(32 * 8 + 1)] = 1.f;
        errs("nonzero tail x", 2, 2, 2);
        d.x[size_t(32 * 8 + 1)] = 0.f;
        for (u32 b : {0x7fc00000u, 0x7f800000u, 0xff800000u}) {
            d.x[size_t(32 * 8 + 0)] = fp(b);
            errs("nonfinite x", 2 | 8, 10);
        }
        d.x[size_t(32 * 8 + 0)] = 1.f;
        for (float f : {0.f, -0.f, -1.f, 1.5f}) {
            d.asc[size_t(8)] = f;
            errs("bad asc", 4, 4);
        }
        for (float f : {fp(0x7fc00000u), fp(0x7f800000u)}) {
            d.asc[size_t(8)] = f;
            errs("nonfinite asc", 4 | 8, 12);
        }
        d.asc[size_t(8)] = 1.f;
        d.asc[size_t(8)] = fp(0x00400000u); // 2^-127 valid
        errs("subnormal asc power", 0, 0, 0);
        d.asc[size_t(8)] = 1.f;
        int bs = stride_of(d.n);
        size_t rec0 = 128;
        size_t body8 = rec0 + 8 * bs;
        // Bad scale byte row0 low, row1 high, row64 low (tile1).
        for (int off : {0, 1, 64}) {
            d.packed[body8 + off] = 255;
            errs("scale 255", 4 | 8, 12);
            d.packed[body8 + off] = 127;
        }
        // Finite inputs overflow -> result.
        d.asc[size_t(8)] = fp(227u << 23); // 2^100
        d.packed[body8 + 0] = 254;         // ws=2^127
        d.x[size_t(32 * 8 + 0)] = 1.f;
        errs("overflow result", 8, 8);
        d.asc[size_t(8)] = 1.f;
        d.packed[body8 + 0] = 127;
        // Shape controls (dense grid=ceil(N/128)=1, cand grid=ceil(N/64)=2).
        auto shapec = [&](const char* why, int gxd, int gxc, int gy, int gz,
                          unsigned threads, u32 wd, u32 wc) {
            Res a = run(d, ORIG_DENSE, threads, gxd, gy, gz);
            Res c = run(d, CAND_DENSE, threads, gxc, gy, gz);
            check(a.err == wd && c.err == wc, why);
        };
        shapec("wrong block", -1, -1, 1, 1, 128, 1, 1);
        shapec("dense grid x two", 2, -1, 1, 1, 256, 1, 0);
        shapec("cand grid x one", -1, 1, 1, 1, 256, 0, 1);
        shapec("cand grid x three", -1, 3, 1, 1, 256, 0, 1);
        shapec("grid z two", -1, -1, 1, 2, 256, 1, 1);
        // Candidate direct invalid dims (early exit before body read).
        {
            u32 err = 0;
            blockDim = {256, 1, 1};
            threadIdx = {0, 0, 0};
            float yv = 0.f;
            for (int nn : {-1, 0, 1000001}) {
                gridDim = {unsigned((nn + 63) / 64), 1, 1};
                err = 0;
                hm_w2_dense2<224>(d.packed.data(), d.x.data(), d.asc.data(), &yv,
                                  nn, 9, 257, &err);
                check(err == 1u, "cand bad N");
            }
            for (int gg : {0, 225}) {
                gridDim = {3, 1, 1};
                err = 0;
                hm_w2_dense2<224>(d.packed.data(), d.x.data(), d.asc.data(), &yv,
                                  65, gg, 257, &err);
                check(err == 1u, "cand bad G");
            }
            for (int kk : {-1, 0, 256, 289}) {
                gridDim = {3, 1, 1};
                err = 0;
                hm_w2_dense2<224>(d.packed.data(), d.x.data(), d.asc.data(), &yv,
                                  65, 9, kk, &err);
                check(err == 1u, "cand bad K");
            }
        }
        // Padding-sibling scale coverage: N=37 -> blocks=1, ss=128.
        // dense4 block0 checks scale rows 0..127; cand adds rows 64..127;
        // sparse only reads 0..63.
        {
            Data p(37, 9, 257, 1);
            std::fill(p.codes.begin(), p.codes.end(), u8(0x22));
            for (int a = 0; a < p.g; a++) { p.x[size_t(32 * a)] = 1.f; p.mask[size_t(a)] = 1; }
            pack(p);
            int pbs = stride_of(37);
            check(bits(run(p, ORIG_DENSE).y[0]) == bits(9.f), "pad base");
            check(run(p, ORIG_DENSE).err == 0 && run(p, CAND_DENSE).err == 0 &&
                  run(p, ORIG_SPARSE).err == 0, "pad valid");
            for (int gg : {0, 8}) {
                // row 100 of 128-row supertile is padding for N=37.
                size_t off = 128 + gg * pbs + 100;
                p.packed[off] = 255;
                Res a = run(p, ORIG_DENSE), c = run(p, CAND_DENSE), s = run(p, ORIG_SPARSE);
                check(a.err == 4u && c.err == 4u, "pad sibling scale exact");
                check(s.err == 0u, "sparse omits pad sibling");
                p.packed[off] = 127;
            }
            // Corruption of a live nibble changes y but stays valid (immutable
            // verified storage requirement).
            float before = run(p, CAND_DENSE).y[0];
            p.packed[128 + 0 * pbs + 0] = 0; // scale0=2^-127 instead of 127
            float after = run(p, CAND_DENSE).y[0];
            check(bits(before) != bits(after), "valid-code change witness");
        }
        cases++;
        std::printf("controls ok\n");
    }
}

static void edges() {
    // a139-style N=255/CS row patterns + all modes.
    {
        Data d(255, 2, 64, 1);
        for (int r = 0; r < 255; r++) {
            d.scales[size_t(2 * r)] = u8(r);
            d.codes[size_t(32 * r)] = 2;
            for (int j = 0; j < 16; j++) d.codes[size_t(32 * r + 16 + j)] = u8(16 * j + j);
        }
        d.mask = {1, 0xffffffffu};
        d.x[0] = 1;
        d.asc[1] = 1;
        for (int j = 32; j < 64; j++)
            d.x[size_t(j)] = fp((j % 2 ? 0x80000000u : 0u) + u32(j - 32));
        // mask bits beyond used? K=64 G=2 full used32, mask all ones valid.
        compare_modes(d, true, true, true);
    }
    // Every K tail 1..32 with odd N=33.
    for (int k = 1; k <= 32; k++) differential(33, 1, k, 1, 3, false);
    // N tails around 64/128 with G=11,K=320+i, U=4.
    for (int i = 1; i <= 32; i++) differential(31 + i, 11, 320 + i, 4, 4, false);
    // Small G=224 odd tiles (exercise pad_sib, sparse compare only own rows
    // on even block count; N=37 blocks=1 -> valid sparse status equal 0).
    differential(37, 224, 7168, 2, 3, false);
    differential(65, 224, 7168, 1, 3, false);
    std::printf("edges ok\n");
}

int main(int argc, char** argv) {
    bool full = !(argc > 1 && std::string_view(argv[1]) == "--quick");
    sign_case();
    rounding_witnesses();
    controls();
    edges();
    if (full) {
        // Full native shape 1536x7168, G=224, U=1: all mask patterns, 4 modes.
        for (int p = 0; p < 7; p++) differential(1536, 224, 7168, 1, p, true, p == 0 || p == 4);
        // Full U=2, strict mode (slot isolation + bounds at full size).
        differential(1536, 224, 7168, 2, 3, false);
        differential(1536, 224, 7168, 2, 0, false, false);
        // Odd N at full G and odd K tails at full N.
        differential(1535, 224, 7168, 1, 3, false);
        differential(1536, 224, 7160, 1, 3, false);
        // Full N/G tail with nonzero in K tail must flag activity on all.
        {
            Data d(1536, 224, 7160, 1);
            gen_pattern(d, 3);
            d.mask[size_t(223)] &= 0x00ffffffu;
            // ensure last tail j>=24 zero then inject one nonzero
            for (int j = 24; j < 32; j++) d.x[size_t(32 * 223 + j)] = 0.f;
            d.x[size_t(32 * 223 + 31)] = 1.f;
            pack(d);
            check(run(d, ORIG_DENSE).err == 2 && run(d, CAND_DENSE).err == 2 &&
                  run(d, ORIG_SPARSE).err == 2, "full odd K tail fault");
        }
    }
    std::printf("PASS cases=%d rows=%d mode-final=%d\n", cases, rows, mode);
}
