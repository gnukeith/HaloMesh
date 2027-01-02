// D167: bit-exact audit of a139 w2.hip preserve_zero guard on native W2 codewords.
// Strict FP: -ffp-contract=off -fno-fast-math, CPU only.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>
#include <vector>
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using std::vector;
static inline float fp(u32 x) { return std::bit_cast<float>(x); }
static inline u32 bits(float x) { return std::bit_cast<u32>(x); }
static int mode;
static inline float flush(float x) { return (bits(x) & 0x7fffffffu) < 0x00800000u ? std::copysign(0.f, x) : x; }
static inline float in(float x) { return (mode & 1) ? x : flush(x); }   // mode0/2 in-flush (DAZ)
static inline float out(float x) { return (mode & 2) ? x : flush(x); } // mode0/1 out-flush (FTZ)
static inline float addf(float a, float b) { return out(in(a) + in(b)); }
static inline float mulf(float a, float b) { return out(in(a) * in(b)); }
static inline float macf(float a, float b, float c) { return out(std::fma(in(a), in(b), in(c))); }
static inline u32 mag(float x) { return bits(x) & 0x7fffffffu; }
static inline bool isnorm(u32 b) { return (b & 0x7fffffffu) >= 0x00800000u && (b & 0x7fffffffu) < 0x7f800000u; }
static inline bool issub(u32 b) { return (b & 0x7fffffffu) != 0 && (b & 0x7fffffffu) < 0x00800000u; }

// Exact E2M1 decode from a139 w2.hip.
static inline float codeval(u32 c) {
    u32 m = c & 7;
    u32 magnitude = m < 2 ? m * 0x3f000000u : (252 + m) << 22;
    return fp(magnitude | ((c & 8) << 28));
}
// E4M3FN nonnegative code (0..0x7e); 0x7f is NaN.
static double e4m3d(u32 c) {
    u32 e = (c >> 3) & 15, m = c & 7;
    if (e == 0) return std::ldexp(double(m), -9);
    return std::ldexp(double(8 + m), int(e) - 10);
}
static float bf16f(u32 b) { return fp(b << 16); }

// ---- kernel shims + exact a139 w2.hip ----
struct Dim { unsigned x = 1, y = 1, z = 1; };
static Dim threadIdx, blockIdx, blockDim, gridDim;
static bool staging;
static void atomicOr(u32* p, u32 x) { *p |= x; }
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do { if (staging) return; } while (false)
#define __fadd_rn addf
#define __fmul_rn mulf
#define __fmaf_rn macf
#ifndef W2H
#define W2H "w2.hip"
#endif
#ifndef VAR
#define VAR 0
#endif
#include W2H

struct Data {
    int n, g, k, u;
    vector<u8> codes, scales, packed;
    vector<u32> mask;
    vector<float> x, scale;
    Data(int N, int G, int K, int U) : n(N), g(G), k(K), u(U), codes(size_t(n)*g*u*16, 0),
        scales(size_t(n)*g*u, 127), mask(size_t(g)*u, 0), x(size_t(g)*u*32, 0.f), scale(size_t(g)*u, 1.f) {}
    float dense(int e, int r) const {
        constexpr float table[]{0,.5f,1,1.5f,2,3,4,6,-0.f,-.5f,-1,-1.5f,-2,-3,-4,-6};
        float lane[8]{};
        for (int i = 0; i < g; i++) {
            int w = (e*n + r)*g + i, a = e*g + i;
            float p[4]{};
            for (int q = 0; q < 16; q++) {
                u8 b = codes[16*w + q];
                auto& t = p[q % 4];
                t = macf(x[32*a + 2*q], table[b & 15], t);
                t = macf(x[32*a + 2*q + 1], table[b >> 4], t);
            }
            float sum = addf(addf(p[0], p[1]), addf(p[2], p[3]));
            float ws = bits(scales[w]) ? fp(u32(scales[w]) << 23) : fp(0x00400000u);
            float term = mulf(mulf(sum, scale[a]), ws);
            lane[i % 8] = addf(lane[i % 8], term);
        }
        for (int step = 4; step; step /= 2)
            for (int l = 0; l < step; l++) lane[l] = addf(lane[l], lane[l + step]);
        return lane[0];
    }
};
static int strideof(int n) { return ((n + 127) / 128 + 32 * ((n + 255) / 256)) * 128; }
static void packd(Data& d) {
    int ss = (d.n + 127) / 128 * 128, cs = (d.n + 255) / 256 * 128, bs = strideof(d.n);
    d.packed.assign((128 + bs * d.g) * d.u, 0);
    for (int e = 0; e < d.u; e++) for (int r = 0; r < d.n; r++) for (int i = 0; i < d.g; i++) {
        int w = (e*d.n + r)*d.g + i;
        u8* b = d.packed.data() + e*(128 + d.g*bs) + 128 + i*bs;
        b[r] = d.scales[w];
        for (int j = 0; j < 32; j++) {
            int nib = (d.codes[16*w + j/2] >> (4*(j%2))) & 15;
            b[ss + j*cs + r/2] |= nib << (4*(r%2));
        }
    }
}
static vector<float> y;
static u32 runk(const Data& d, unsigned threads = 256) {
    y.assign(size_t(d.n)*d.u + 2, fp(0x7fc00001));
    u32 err = 0;
    blockDim = {threads}; gridDim = {unsigned((d.n + 63) / 64), unsigned(d.u)};
    for (unsigned e = 0; e < gridDim.y; e++) for (unsigned b = 0; b < gridDim.x; b++) {
        blockIdx = {b, e, 0};
        for (bool first : {true, false}) {
            staging = first;
            for (unsigned t = 0; t < threads; t++) {
                threadIdx = {t, 0, 0};
                hm_w2_nm_fast8<75>(d.packed.data(), d.mask.data(), d.x.data(), d.scale.data(),
                                   y.data() + 1, d.n, d.g, d.k, &err);
            }
        }
    }
    assert(bits(y.front()) == 0x7fc00001 && bits(y.back()) == 0x7fc00001);
    return err;
}
static int g_fail = 0, g_checks = 0;
#define CK(c, ...) do { ++g_checks; if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d " #c " ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

static int compare_all_modes(Data& d, const char* tag, bool verbose=false) {
    packd(d);
    int fails = 0;
    for (mode = 0; mode < 4; mode++) {
        u32 e = runk(d);
        int mf = 0;
        for (int ex = 0; ex < d.u; ex++) for (int r = 0; r < d.n; r++) {
            float want = d.dense(ex, r), got = y[1 + d.n*ex + r];
            u32 wb = bits(want), gb = bits(got);
            // kernel rejects nonfinite z without storing (sentinel NaN) and sets result bit
            if (!std::isfinite(want) && (e & hm_nm::result) && (gb == 0x7fc00001u || !std::isfinite(got))) continue;
            if (std::isnan(want) || std::isnan(got)) { if (!(std::isnan(want) && std::isnan(got))) { mf++; if (verbose) printf("NANDIFF %s m=%d e=%d r=%d want=%08x got=%08x err=%u\n", tag, mode, ex, r, wb, gb, e); } continue; }
            if (!std::isfinite(want) && (e & hm_nm::result)) continue;
            if (wb != gb) {
                mf++;
                if (verbose && mf <= 4) std::printf("DIFF %s m=%d e=%d r=%d want=%08x got=%08x err=%u\n", tag, mode, ex, r, wb, gb, e);
            }
        }
        if (e & (hm_nm::shape | hm_nm::activity | hm_nm::scale)) { ++mf; if (verbose) std::printf("ERR %s m=%d err=%u\n", tag, mode, e); }
        if (mf) { fails += mf; if (verbose) std::printf("FAILMODE %s m=%d diffs=%d err=%u\n", tag, mode, mf, e); }
    }
    return fails;
}

// ---------- codeword audits ----------
struct Audit {
    vector<float> e4_scaled;      // all finite E4M3*2^(s-127), s=0..254, code1..126 (unique)
    vector<float> bf16_pos;       // all positive finite BF16
    vector<float> e4_enc;         // nonnegative E4M3 code values
    vector<float> general_probe;  // FP32 boundary samples
};
static Audit build_audit() {
    Audit a;
    for (u32 c = 1; c <= 0x7e; c++) {
        float v = float(e4m3d(c));
        a.e4_enc.push_back(v);
        for (u32 s = 0; s <= 254; s++) {
            double x = e4m3d(c) * std::ldexp(1.0, int(s) - 127);
            if (x > 0 && x <= double(std::bit_cast<float>(0x7f7fffffu)) * 1.0000001)
                if (std::isfinite(float(x)) && float(x) > 0) a.e4_scaled.push_back(float(x));
        }
    }
    std::sort(a.e4_scaled.begin(), a.e4_scaled.end(), [](float p, float q){ return bits(p) < bits(q); });
    a.e4_scaled.erase(std::unique(a.e4_scaled.begin(), a.e4_scaled.end()), a.e4_scaled.end());
    for (u32 b = 1; b <= 0x7f7f; b++) a.bf16_pos.push_back(bf16f(b));
    // general: boundaries around exponents 22..28, mantissa 0 / 1 / max, subnormals
    for (int e = 0; e <= 254; e++)
        for (u32 m : {0u, 1u, 0x400000u, 0x7fffffu})
            a.general_probe.push_back(fp((u32(e) << 23) | m));
    for (u32 m : {1u, 2u, 0x3fffffu, 0x400000u, 0x7fffffu}) a.general_probe.push_back(fp(m));
    return a;
}
static bool multiple_of_2e126(float x) { // x=0 ok; else exact x = k*2^-126, k integer
    if (x == 0) return true;
    double v = double(x) * std::ldexp(1.0, 126);
    return std::floor(v) == v;
}
static int audit_codewords(const Audit& A) {
    std::printf("CODES e4_enc=%zu min=%.9g(%08x) max=%.9g e4_scaled_unique=%zu min=%.9g(%08x) max=%.9g bf16_min=%.9g(%08x)\n",
        A.e4_enc.size(), double(A.e4_enc.front()), bits(A.e4_enc.front()), A.e4_enc.back(),
        A.e4_scaled.size(), double(A.e4_scaled.front()), bits(A.e4_scaled.front()), A.e4_scaled.back(),
        double(A.bf16_pos.front()), bits(A.bf16_pos.front()));
    CK(bits(A.e4_enc.front()) == 0x3b000000u, "e4 min 2^-9");
    CK(A.e4_enc.back() == 448.f, "e4 max 448");
    CK(bits(A.e4_scaled.front()) == 0x00002000u, "scaled min 2^-136");
    // Determine lowest exponent-field boundary whose values all have product grid multiple 2^-126.
    auto scan = [&](const char* name, const vector<float>& xs) {
        int min_safe_ef = 999, max_unsafe_ef = -1;
        for (float x : xs) {
            u32 b = bits(x), ef = (b >> 23) & 255;
            bool safe = true;
            for (u32 c = 0; c < 16; c++) {
                float p = float(double(x) * double(codeval(c)));
                if (std::isfinite(p) && p != 0 && !multiple_of_2e126(p)) safe = false;
            }
            if (!safe) max_unsafe_ef = std::max(max_unsafe_ef, int(ef));
            // safe binade threshold: all values in this and higher ef
        }
        // lowest threshold ef T such that all xs with ef>=T are safe (checked for exponent-only grids)
        for (int T = 0; T <= 254; T++) {
            bool ok = true;
            for (float x : xs) {
                u32 b = bits(x), ef = (b >> 23) & 255;
                if (int(ef) < T) continue;
                for (u32 c = 0; c < 16; c++) {
                    float p = float(double(x) * double(codeval(c)));
                    if (std::isfinite(p) && p != 0 && !multiple_of_2e126(p)) ok = false;
                }
            }
            if (ok) { min_safe_ef = T; break; }
        }
        std::printf("GRID %-10s max_unsafe_ef=%d safe_ef>=%d (2^%d) threshold_bits=0x%08x\n",
            name, max_unsafe_ef, min_safe_ef, min_safe_ef - 127, u32(min_safe_ef) << 23);
        return min_safe_ef;
    };
    int ef_e4 = scan("e4_scaled", A.e4_scaled);
    int ef_bf = scan("bf16", A.bf16_pos);
    scan("e4_enc", A.e4_enc);
    int ef_gen = scan("general", A.general_probe); // probe has all mantissa boundaries; theoretical is 25
    CK(ef_e4 == 5, "e4 scaled threshold ef5 (2^-122)");
    CK(ef_bf == 9, "bf16 threshold ef9 (2^-118)");
    CK(ef_gen == 25, "general threshold ef25 (2^-102)");
    CK(bits(A.e4_enc.front()) > 0x0c800000u, "encoded e4 min is far above general threshold");
    // minimal unsafe pair in binade below threshold (cancellation residue subnormal)
    struct Pair { float x0, x1, w0, w1; };
    for (auto [name, xs, T] : vector<std::tuple<const char*, const vector<float>*, int>>{
            {"e4_scaled", &A.e4_scaled, ef_e4}, {"bf16", &A.bf16_pos, ef_bf}, {"general", &A.general_probe, ef_gen}}) {
        bool found = false;
        for (size_t i = 0; i < xs->size() && !found; i++) {
            float x = (*xs)[i]; u32 b = bits(x), ef = b >> 23;
            if (ef != u32(T - 1)) continue;
            // exact next x in same binade
            for (size_t k = i + 1; k < xs->size(); k++) {
                float x2 = (*xs)[k];
                if ((bits(x2) >> 23) != ef) break;
                float p2 = float(double(x2) * 0.5);
                float d = float(double(x) * 0.5 - double(x2) * 0.5);
                if (d != 0 && issub(bits(d)) && p2 != 0) {
                    std::printf("UNSAFE %s ef=%d x=%08x x2=%08x diff_bits=%08x (subnormal residue)\n", name, ef, bits(x), bits(x2), bits(d));
                    found = true; break;
                }
            }
        }
        CK(found, "found sub-2^-126 cancellation pair below safe threshold");
    }
    return 0;
}

// ---------- state/transition exhaustive checks ----------
static int check_skip_invariant(const Audit& A) {
    // For each mode: (1) dead x=+-0 FMA equals p on safe p; (2) closure of safe p under
    // all native x >= threshold; (3) threshold range predicate equivalence.
    const float safe_samples[] = {0.f, 0x1p-126f, -0x1p-126f, 0x1p-125f, -1.f, 1.f,
                                  0x1p-103f, -0x1p-103f, 0x1p-10f, 123.5f};
    int skipped_exact_checks = 0, closure_checks = 0;
    for (mode = 0; mode < 4; mode++) {
        // dead x=±0: exact equality with p
        for (float p : safe_samples)
            for (u32 w = 0; w < 16; w++)
                for (float z : {0.f, -0.f}) {
                    float ref = macf(z, codeval(w), p);
                    if (bits(ref) != bits(p)) {
                        ++g_fail; std::printf("FAIL deadzero mode=%d p=%08x w=%u z=%08x ref=%08x\n", mode, bits(p), w, bits(z), bits(ref));
                    }
                    ++skipped_exact_checks;
                }
        // closure at safe p under x above native thresholds (native codewords pre-group-scale)
        auto closure = [&](const vector<float>& xs, u32 T, const char* tag) {
            for (float x : xs) {
                if (mag(x) < T) continue;
                for (u32 w = 0; w < 16; w++) for (float p : safe_samples) {
                    float r = macf(x, codeval(w), p);
                    u32 rb = bits(r);
                    bool ok = (r == 0 && rb != 0x80000000u) || isnorm(rb) || std::isinf(r);
                    if (!ok) { ++g_fail; std::printf("FAIL closure %s mode=%d x=%08x w=%u p=%08x r=%08x\n", tag, mode, bits(x), w, bits(p), rb); }
                    ++closure_checks;
                }
            }
        };
        closure(A.e4_scaled, 0x02800000u, "e4_T122"); // ef5 => 2^-122
        closure(A.bf16_pos,  0x04800000u, "bf16_T118"); // ef9 => 2^-118
        closure(A.e4_enc,    0x3b000000u, "e4_enc");
        closure(A.general_probe, 0x0c800000u, "gen_T102"); // ef25 => 2^-102
    }
    // predicate (mag-1)<(T-1) == (mag!=0 && mag<T) boundaries + random
    u32 s = 0x12345678u;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s; };
    for (u32 T : {0x0c800000u, 0x02800000u, 0x04800000u, 0x00800000u}) {
        u32 probes[] = {0u, 1u, 0x007fffffu, 0x00800000u, T - 2, T - 1, T, T + 1, 0x3f800000u, 0x7f7fffffu, 0x7f800000u, 0x7fffffffu};
        for (u32 m : probes) {
            bool a = m != 0 && m < T;
            bool b = (m - 1u) < (T - 1u);
            CK(a == b, "range predicate T=%08x m=%08x", T, m);
        }
        for (int i = 0; i < 200000; i++) {
            u32 m = rnd() & 0x7fffffffu;
            CK((m != 0 && m < T) == ((m - 1u) < (T - 1u)), "range random");
        }
    }
    std::printf("INVARIANT checks=%d closure=%d failures=%d\n", skipped_exact_checks + g_checks, closure_checks, g_fail);
    return 0;
}

// BFS chain of 8 j-steps (one q chain), exhaustive over alphabet sequences.
static int bfs_chain(const char* tag) {
    struct XW { float x; u32 w; };
    vector<float> xs = {0.f, -0.f, 0x1p-149f, -0x1p-149f, 0x1p-133f, -0x1p-133f,
                        0x1p-127f, -0x1p-127f, 0x1p-126f, -0x1p-126f,
                        0x1p-123f, -0x1p-123f, 0x1p-122f, -0x1p-122f,
                        0x1p-119f, -0x1p-119f, 0x1p-118f, -0x1p-118f,
                        0x1p-103f, -0x1p-103f, 0x1p-102f, -0x1p-102f,
                        0x1p-9f, -0x1p-9f, 0x1p-8f, -0x1p-8f, 1.f, -1.f, 1.5f, -1.5f, 448.f, -448.f};
    vector<XW> alpha;
    for (float x : xs) for (u32 w = 0; w < 16; w++) alpha.push_back({x, w});
    // state = p bits; guard is implicit in key with bit high? encode (guard<<32)|pbits
    for (mode = 0; mode < 4; mode++) {
        std::unordered_set<u64> cur, nxt;
        cur.insert(u64(bits(0.f)) | (u64(0) << 32)); // p=+0 guard=false
        size_t transitions = 0;
        for (int step = 0; step < 8; step++) {
            nxt.clear();
            for (u64 st : cur) {
                u32 pb = u32(st); bool g = (st >> 32) != 0;
                float p = fp(pb);
                for (auto& a : alpha) {
                    // live j: dense reference executes; guard updates preserve_zero before skip
                    float ref = macf(a.x, codeval(a.w), p);
                    bool g2 = g || (mag(a.x) != 0 && mag(a.x) < 0x0c800000u);
                    nxt.insert(u64(bits(ref)) | (u64(g2) << 32));
                    // dead j valid x=+-0: skip iff !g2 (g2 equals g since x zero)
                    float z = (a.w & 1) ? -0.f : 0.f;
                    float refz = macf(z, codeval(a.w), p);
                    float got = g ? refz : p;
                    if (bits(got) != bits(refz)) {
                        ++g_fail;
                        if (g_fail < 8)
                        printf("FAIL BFS %s m=%d step=%d p=%08x z=%08x w=%u g=%d ref=%08x got=%08x\n",
                               tag, mode, step, pb, bits(z), a.w, int(g), bits(refz), bits(got));
                    }
                    ++transitions;
                }
            }
            cur.swap(nxt);
            if (cur.size() > 200000) { std::printf("BFS %s m=%d cap at step %d states=%zu\n", tag, mode, step, cur.size()); break; }
        }
        std::printf("BFS %s mode=%d steps=8 transitions=%zu states=%zu\n", tag, mode, transitions, cur.size());
    }
    return 0;
}

// ---------- native minimal witness G=17 N=1 K=544 ----------
static void add_chain_value(Data& d, int g, int j, float x, u8 nib) {
    // row0 only, N=1; codes[0][0][g] byte j/2 nibble j%2
    int w = g;
    u8& b = d.codes[16*w + j/2];
    if (j % 2 == 0) b = (b & 0xf0) | (nib & 15);
    else b = (b & 0x0f) | ((nib & 15) << 4);
    d.x[32*g + j] = x;
}
static Data make_witness(int wk) {
    const int N = 1, G = 17, K = 544, U = 1;
    Data d(N, G, K, U);
    // helper to make exact term +T and -(T+eps) in a group (single chain q0 j0 live)
    auto tgroup = [&](int g, uint32_t xbits, u8 nib, float asc) {
        d.scale[g] = asc;
        d.scales[g] = 127;
        d.mask[g] = 1u;
        add_chain_value(d, g, 0, fp(xbits), nib);
    };
    const float asc = 0x1p-126f;
    // wave w=1..7: g=w term +2^-126, g=w+8 term -(2^-126 + 2^-133) => negative subnormal/-0
    for (int w = 1; w < 8; w++) {
        tgroup(w, 0x3f800000u, 2, asc);        // +1 * 2^-126
        tgroup(w + 8, 0x3f820000u, 0xA, asc);  // BF16 -(1+2^-7) *2^-126
    }
    // wave0: g0 +2^-126, g8 -(2^-126+2^-133), g16 sign-flip pattern ref +0 / noguard -0
    tgroup(0, 0x3f800000u, 2, asc);
    tgroup(8, 0x3f820000u, 0xA, asc);
    {
        int g = 16;
        d.scale[g] = 1.f; d.scales[g] = 127;
        if (wk == 0) { // direct tiny product x=2^-126 * -0.5 = -2^-127; dead +1 flips
            d.mask[g] = 0x55u;
            const float tiny = 0x1p-126f; // BF16 min normal 0x0080
            for (int q = 0; q < 4; q++) {
                int j = 2 * q;
                add_chain_value(d, g, j, tiny, 9);
                add_chain_value(d, g, j + 1, 0.f, 2);
            }
        } else if (wk == 1) { // BF16 ef8 grid cancellation: (2^-119*.5) - (1.0078125*2^-119*.5) = -2^-127
            d.mask[g] = 0xffu;
            for (int q = 0; q < 4; q++) {
                int j = 2 * q;
                add_chain_value(d, g, j, fp(0x04000000u), 1);     // 2^-119, +0.5
                add_chain_value(d, g, j + 1, fp(0x04010000u), 9); // 1.0078125*2^-119, -0.5
            }
        } else { // E4M3-scaled ef4 grid (already scaled, asc=1)
            d.mask[g] = 0xffu;
            for (int q = 0; q < 4; q++) {
                int j = 2 * q;
                add_chain_value(d, g, j, fp(0x02000000u), 1);     // 2^-123, +0.5
                add_chain_value(d, g, j + 1, fp(0x02100000u), 9); // 1.125*2^-123, -0.5
            }
        }
    }
    return d;
}

// ---------- random native differential ----------
static u32 rs = 0xd167;
static u32 rnd() { rs = rs * 1664525u + 1013904223u; return rs; }
static float pick_e4_scaled() {
    u32 c = 1 + (rnd() % 126);
    u32 s = (rnd() % 34 == 0) ? (rnd() % 14) : (rnd() % 180); // bias some tiny scales
    double v = e4m3d(c) * std::ldexp(1.0, int(s) - 127);
    float f = float(v);
    return std::isfinite(f) && f > 0 ? f : 0.f;
}
static float pick_bf16() {
    u32 r = rnd();
    if ((r & 15) == 0) return 0.f;
    u32 b;
    if ((r & 7) == 0) b = 1 + (rnd() % 0x7f);           // subnormal / small
    else if ((r & 7) == 1) b = 0x0080 + (rnd() % 64);   // around min normal
    else b = 1 + (rnd() % 0x7f7f);
    return bf16f(b);
}
static int native_random(int iters) {
    int total_fail = 0, style_fail[4] = {0,0,0,0};
    for (int it = 0; it < iters; it++) {
        int style = it % 4; // 0 already-scaled E4M3, 1 encoded E4M3+asc, 2 BF16, 3 mixed already-scaled/BF16
        int N, G, K;
        switch (it % 6) { case 0: N=1; G=1; break; case 1: N=2; G=9; break;
                          case 2: N=31; G=17; break; case 3: N=65; G=3; break;
                          case 4: N=129; G=2; break; default: N=17; G=75; break; }
        G = std::max(1, G);
        K = 32 * (G - 1) + 1 + (rnd() % 32);
        int U = 1 + (rnd() % 2);
        Data d(N, G, K, U);
        for (int e = 0; e < U; e++) for (int g = 0; g < G; g++) {
            int a = e * G + g;
            // choose tiny/small/large asc
            static const float ascvals[] = {0x1p-149f, 0x1p-127f, 0x1p-126f, 0x1p-100f, 0x1p-23f, 1.f, 0x1p10f};
            d.scale[a] = (style == 1) ? ascvals[rnd() % 7] : (style == 3 && (rnd()&3)==0 ? ascvals[rnd()%7] : 1.f);
            for (int j = 0; j < 32; j++) {
                int bit = 32 * (G - 1) + j;
                bool inK = bit < K;
                float x = 0.f;
                bool live = false;
                if (inK) {
                    if (style == 0) x = pick_e4_scaled();
                    else if (style == 1) x = (rnd() % 6 == 0) ? 0.f : float(e4m3d(1 + (rnd() % 126)));
                    else if (style == 2) x = pick_bf16();
                    else x = (rnd() & 1) ? pick_e4_scaled() : pick_bf16();
                    live = x != 0.f ? true : ((rnd() & 3) == 0); // extra conservative live zeros
                }
                d.x[32*a + j] = x;
                if (live) d.mask[a] |= 1u << j;
            }
        }
        for (int e = 0; e < U; e++) for (int r = 0; r < N; r++) for (int g = 0; g < G; g++) {
            int w = (e*N + r)*G + g;
            // legal scales mostly modest; sometimes 0
            u32 sr = rnd();
            d.scales[w] = (sr % 23 == 0) ? 0 : (sr % 97 == 0 ? 253 : 110 + (rnd() % 31));
            u8* cb = d.codes.data() + 16*w;
            u8 pat = rnd() & 0xff;
            for (int q = 0; q < 16; q++) cb[q] = ((rnd() & 7) == 0) ? pat : u8(rnd());
        }
        int f = compare_all_modes(d, "rand", it < 2);
        if (f) { total_fail += f; style_fail[style] += f; std::printf("RAND FAIL it=%d style=%d N=%d G=%d K=%d U=%d fails=%d\n", it, style, N, G, K, U, f); }
    }
    std::printf("RANDOM iters=%d fails=%d style_fails=%d,%d,%d,%d\n", iters, total_fail, style_fail[0], style_fail[1], style_fail[2], style_fail[3]);
    return total_fail;
}

// read-count model for sparse masks with tiny/safe x
static int read_model() {
    // Build group pattern mask one live at j0 (or masks density), x either encoded (always >=2^-9)
    // or already-scaled tiny s values; count executed loads among 32 j.
    auto reads_group = [&](u32 mask, u32 tiny_j_mask, bool use_T5, bool per_chain, bool guard_on) {
        bool pg = false; bool pc[4] = {false,false,false,false};
        int loads = 0;
        (void)use_T5;
        for (int j = 0; j < 32; j++) {
            bool tiny = (tiny_j_mask >> j) & 1;
            bool live = (mask >> j) & 1;
            if (guard_on && tiny) { pg = true; pc[(j/2)%4] = true; }
            bool go = per_chain ? pc[(j/2)%4] : pg;
            if (live || go) loads++;
        }
        return loads;
    };
    // mask single live j=0, tiny at j=0 (already-scaled min tiny), vs encoded
    std::printf("READS single-live-j0: encoded(any guard)=1 T122-group=%d T102-group=%d T122-perchain=%d noguard=1\n",
        reads_group(1u,1u,true,false,true), reads_group(1u,1u,false,false,true),
        reads_group(1u,1u,true,true,true));
    // all 4 chains live even j=0,2,4,6, tiny at those; all other 28 dead
    std::printf("READS even-live-tiny: T122-group=%d T102-group=%d T122-perchain=%d noguard=4\n",
        reads_group(0x55u,0x55u,true,false,true), reads_group(0x55u,0x55u,false,false,true),
        reads_group(0x55u,0x55u,true,true,true));
    // tiny only at j=0 live, rest dead; current group guard reads 31 dead
    // tiny at j=31 live: no later dead -> all same
    std::printf("READS tiny-at-j31: T122-group=%d\n", reads_group(1u<<31,1u<<31,true,false,true));
    // legal E4M3*scale trigger fraction by scale s and code count
    int trig102 = 0, trig122 = 0, trig118 = 0, total = 0;
    for (u32 s = 0; s <= 246; s++) for (u32 c = 1; c <= 0x7e; c++) {
        double x = e4m3d(c) * std::ldexp(1.0, int(s) - 127);
        float f = float(x); if (!(f > 0 && std::isfinite(f))) continue;
        total++;
        if (mag(f) < 0x0c800000u) trig102++;
        if (mag(f) < 0x02800000u) trig122++;
        if (mag(f) < 0x04800000u) trig118++;
    }
    std::printf("READS legal_e4_scaled_values=%d below_T102=%d(%.2f%%) below_T118=%d(%.2f%%) below_T122=%d(%.2f%%)\n",
        total, trig102, 100.0*trig102/total, trig118, 100.0*trig118/total, trig122, 100.0*trig122/total);
    for (double p : {0.05, 0.1, 0.2, 0.5, 1.0}) {
        double eg = 0, ep = 0;
        for (int k = 0; k < 32; k++) eg += p * std::pow(1-p, k) * (32 - k);
        for (int k = 0; k < 8; k++) ep += 4 * p * std::pow(1-p, k) * (8 - k);
        std::printf("READS p=%.2f live=%.2f group_guard=%.2f perchain_guard=%.2f encoded_noguard=%.2f\n",
            p, 32*p, eg, ep, 32*p);
    }
    return 0;
}



// Runtime-checked published routed dense/shared activation outputs (BF16 tanh clamp square).
static u16 bf16_rne(float f) {
    if (std::isnan(f)) return 0x7fc0;
    u32 b = bits(f);
    if ((b & 0x7fffffffu) == 0) return u16(b >> 16);
    u32 lsb = (b >> 16) & 1u;
    return u16((b + 0x7fffu + lsb) >> 16);
}
static int audit_reach() {
    static bool seen[65536];
    std::memset(seen, 0, sizeof(seen));
    for (u32 yb = 0; yb < 65536; yb++) {
        if (((yb >> 7) & 0xffu) == 0xffu) continue; // skip inf/nan input
        float y = bf16f(yb);
        float clamped = 16.0f * std::tanh(y / 16.0f);
        u16 cb = bf16_rne(clamped);
        float c = bf16f(cb);
        if (!(c > 0)) c = 0.f;
        u16 ob = bf16_rne(c * c);
        seen[ob] = true;
    }
    int cnt = 0, sub = 0, negz = 0;
    u32 minb = 0xffff;
    for (u32 b = 0; b < 65536; b++) if (seen[b]) {
        cnt++; if (b && (b & 0x7f80u) == 0) sub++; if (b == 0x8000) negz++;
        if (b && b < minb) minb = b;
    }
    std::printf("REACH routed_bf16_out=%d min=%04x subnormal_outs=%d negzero=%d witness_words: 1.0=%d 1.015625=%d 2^-126=%d\n",
        cnt, minb, sub, negz, int(seen[0x3f80]), int(seen[0x3f82]), int(seen[0x0080]));
    CK(seen[0x3f80] && seen[0x3f82] && seen[0x0080], "witness codewords reachable from activation");
    CK(negz == 0 && sub > 0, "reach no -0, positive subnormals present");
    return 0;
}

// encoded (x=E4M3 code, asc=E8M0 power) vs already-scaled (x=code*scale, asc=1)
static int check_repr() {
    const u32 scales[] = {0,1,2,7,13,22,33,64,100,127,180,220,246};
    int total_diffs = 0, configs = 0;
    for (u32 sc : scales) {
        int dmode[4] = {0,0,0,0}, kmode[4] = {0,0,0,0};
        for (int it = 0; it < 4; it++) {
            int N = 2, G = (it < 2) ? 1 : 9, K = 32 * G;
            Data A(N, G, K, 1), B(N, G, K, 1);
            float asc = (sc == 0) ? fp(0x00400000u) : fp(sc << 23);
            for (int g = 0; g < G; g++) {
                A.scale[g] = asc; B.scale[g] = 1.f;
                for (int j = 0; j < 32; j++) {
                    u32 c = (rnd() & 3) ? (1 + rnd() % 0x7e) : 0;
                    float code = float(e4m3d(c));
                    float scaled = float(double(code) * double(asc));
                    if (!std::isfinite(scaled)) scaled = 0.f;
                    A.x[32*g+j] = code; B.x[32*g+j] = scaled;
                    if (A.x[32*g+j] != 0.f) A.mask[g] |= 1u << j;
                    if (B.x[32*g+j] != 0.f) B.mask[g] |= 1u << j;
                }
            }
            for (int r = 0; r < N; r++) for (int g = 0; g < G; g++) {
                A.scales[r*G+g] = (rnd() % 4 == 0) ? 0 : 127;
                B.scales[r*G+g] = A.scales[r*G+g];
                for (int q = 0; q < 16; q++) { u8 v = u8(rnd()); A.codes[16*(r*G+g)+q] = v; B.codes[16*(r*G+g)+q] = v; }
            }
            packd(A); packd(B);
            ++configs;
            for (mode = 0; mode < 4; mode++) {
                for (int r = 0; r < N; r++) if (bits(A.dense(0,r)) != bits(B.dense(0,r))) dmode[mode]++;
                runk(A); vector<float> ya(y.begin()+1, y.begin()+1+N);
                runk(B); vector<float> yb(y.begin()+1, y.begin()+1+N);
                for (int r = 0; r < N; r++) if (bits(ya[r]) != bits(yb[r])) kmode[mode]++;
            }
        }
        int td=dmode[0]+dmode[1]+dmode[2]+dmode[3], tk=kmode[0]+kmode[1]+kmode[2]+kmode[3];
        total_diffs += tk;
        if (td || tk) std::printf("REPR sc=%u asc=%08x dense_diffs=%d,%d,%d,%d kernel_diffs=%d,%d,%d,%d\n",
            sc, bits((sc==0)?fp(0x00400000u):fp(sc<<23)), dmode[0],dmode[1],dmode[2],dmode[3], kmode[0],kmode[1],kmode[2],kmode[3]);
    }
    // extra-legal subnormal asc=2^-149: encoded exact 2^-149 vs already-scaled per-product tie->0
    int diffs_extra = 0;
    {
        Data A(1,1,32,1), B(1,1,32,1);
        A.scale[0] = fp(1u); B.scale[0] = 1.f; // 2^-149
        A.mask[0] = 3u; B.mask[0] = 3u;
        for (int j = 0; j < 2; j++) { A.x[j] = 1.f; B.x[j] = fp(1u); }
        A.codes[0] = 0x11; B.codes[0] = 0x11;
        A.scales[0] = B.scales[0] = 127;
        packd(A); packd(B);
        mode = 3;
        runk(A); u32 ya = bits(y[1]);
        runk(B); u32 yb = bits(y[1]);
        if (ya != yb) diffs_extra++;
        std::printf("REPR extra_subnormal_asc enc=%08x scaled=%08x diff=%d\n", ya, yb, int(ya != yb));
    }
    std::printf("REPR native_e8m0 configs=%d kernel_bit_diffs=%d extra_subnormal_asc_diffs=%d\n", configs, total_diffs, diffs_extra);
    return 0;
}

int main() {
    Audit A = build_audit();
    audit_codewords(A);
    check_skip_invariant(A);
    if (VAR == 0) bfs_chain("native-guard");

    // witnesses: wk0 tiny direct, wk1 BF16 ef8 cancellation, wk2 E4M3-scaled ef4 cancellation
    // expected diff kinds by VAR (0 orig,1 no guard,2 T=2^-126,3 T=2^-124,5 T=2^-122,9 T=2^-118,7 branchless T=2^-102)
    bool expect_diff[3] = {false, false, false};
    if (VAR == 1 || VAR == 2) expect_diff[0] = expect_diff[1] = expect_diff[2] = true;
    else if (VAR == 3) { expect_diff[0] = false; expect_diff[1] = expect_diff[2] = true; }
    else if (VAR == 5) { expect_diff[0] = false; expect_diff[1] = true; expect_diff[2] = false; }
    for (int wk = 0; wk < 3; wk++) {
        Data w = make_witness(wk);
        packd(w);
        int wdiff = 0;
        for (mode = 0; mode < 4; mode++) {
            u32 e = runk(w);
            u32 db = bits(w.dense(0, 0));
            u32 got = bits(y[1]);
            bool eq = (db == got) && !(e & 7);
            std::printf("WITNESS wk=%d m=%d err=%u dense=%08x kernel=%08x eq=%d\n", wk, mode, e, db, got, int(eq));
            ++g_checks;
            if (!expect_diff[wk]) {
                if (!eq) { ++g_fail; std::printf("FAIL WITNESS wk=%d unexpected m=%d\n", wk, mode); }
            } else if (mode < 3) {
                if (eq) { ++g_fail; std::printf("FAIL WITNESS wk=%d mutant passed m=%d\n", wk, mode); }
                else { ++wdiff; ++g_fail; }
            } else if (!eq) { ++g_fail; std::printf("FAIL WITNESS wk=%d mode3 mutated\n", wk); }
        }
        if (expect_diff[wk] && wdiff != 3) { ++g_fail; std::printf("FAIL WITNESS wk=%d diffmodes=%d\n", wk, wdiff); }
    }
    int rf = native_random(48);
    g_fail += rf;
    if (VAR == 0) { audit_reach(); read_model(); (void)check_repr(); }
    std::printf("VAR=%d checks=%d failures=%d\n", VAR, g_checks, g_fail);
    return g_fail ? 1 : 0;
}
