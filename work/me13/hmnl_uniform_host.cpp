#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <chrono>

// ---------------------------------------------------------------------------
// ME13 host test: intra-kernel sparse/dense choice on a native whole-expert
// HMNL v1 W2 record.  Host only, one core, no device, no weights.
//
// Every arm below reproduces the FP32 expression tree of Q/e224/w2.hip
// stage()/finish() exactly:
//   per group g:  p[q] chain over ascending j with q = (j/2)%4, fmaf_rn
//                 v    = (p0+p1) + (p2+p3)
//                 term = (v * asc[g]) * ws
//                 sum  = sum + term          (per wave, g ascending, g = w mod 8)
//   finish:       z    = ((s0+s4)+(s2+s6)) + ((s1+s5)+(s3+s7))
// No contraction, no reassociation, no fast-math.  Build flags are in run.sh.
// ---------------------------------------------------------------------------

enum : uint32_t { E_SHAPE = 1u, E_ACTIVITY = 2u, E_SCALE = 4u, E_RESULT = 8u };

static inline uint32_t bits_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float f32_of(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline float fadd_rn(float a, float b) { volatile float t = a; volatile float u = b; return t + u; }
static inline float fmul_rn(float a, float b) { volatile float t = a; volatile float u = b; return t * u; }
static inline float fmaf_rn(float a, float b, float c) { return std::fmaf(a, b, c); }

// E2M1 decode exactly as Q/e224/w2.hip::code().  Nibble 8 decodes to -0.0
// here (magnitude 0, sign bit kept).  This differs from the supplied v4
// research kernel, which canonicalises nibble 8 to +0.0.
static inline float code(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t magnitude = m < 2u ? m * 0x3f000000u : (252u + m) << 22u;
    return f32_of(magnitude | ((c & 8u) << 28u));
}

// ------------------------------- geometry ---------------------------------
struct Geo {
    int N = 0, G = 0, K_live = 0;
    size_t ss = 0, cs = 0, stride = 0, rec_bytes = 0;
    int tiles = 0;                       // grid.x = ceil(N/64), w2.hip geometry
    void set(int n, int g, int k) {
        N = n; G = g; K_live = k;
        ss = (size_t(N) + 127u) / 128u * 128u;
        cs = (size_t(N) + 255u) / 256u * 128u;
        stride = ss + 32u * cs;
        rec_bytes = 128u + size_t(G) * stride;
        tiles = (N + 63) / 64;
    }
    size_t nib_bytes() const { return size_t(G) * 32u * cs; }
    size_t scl_bytes() const { return size_t(G) * ss; }
};

struct Rec {
    Geo g;
    std::vector<uint8_t> lay;        // 128 + G*stride
    std::vector<uint32_t> masks;     // G
    std::vector<float> act;          // G*32
    std::vector<float> asc;          // G
    void alloc(const Geo& geo) {
        g = geo;
        lay.assign(g.rec_bytes, 0u);
        masks.assign(size_t(g.G), 0u);
        act.assign(size_t(g.G) * 32u, 0.0f);
        asc.assign(size_t(g.G), 1.0f);
    }
    uint8_t& scale_at(int n, int grp) { return lay[128u + size_t(grp) * g.stride + size_t(n)]; }
    uint8_t scale_at(int n, int grp) const { return lay[128u + size_t(grp) * g.stride + size_t(n)]; }
    uint8_t& nibbyte_at(int grp, int j, int n) {
        return lay[128u + size_t(grp) * g.stride + g.ss + size_t(j) * g.cs + size_t(n) / 2u];
    }
    uint8_t nibbyte_at(int grp, int j, int n) const {
        return lay[128u + size_t(grp) * g.stride + g.ss + size_t(j) * g.cs + size_t(n) / 2u];
    }
    unsigned nibble(int grp, int j, int n) const {
        const uint8_t b = lay[128u + size_t(grp) * g.stride + g.ss + size_t(j) * g.cs + size_t(n) / 2u];
        return (n & 1) ? unsigned((b >> 4) & 15u) : unsigned(b & 15u);
    }
};

// ------------------------------- counters ---------------------------------
struct Count {
    uint64_t scale_loads = 0;    // 16-bit each
    uint64_t nib_loads = 0;      // 8-bit each
    uint64_t mask_loads = 0;     // 32-bit each
    uint64_t act_loads = 0;      // 32-bit each
    uint64_t asc_loads = 0;      // 32-bit each
    uint64_t dec_mask_loads = 0; // pre-pass, 32-bit each
    uint64_t popcounts = 0;
    uint64_t reduction_adds = 0;
    uint64_t barriers = 0;
    uint64_t groups_skipped = 0;
    uint64_t j_skipped = 0;
    void clear() { *this = Count(); }
    uint64_t logical_bytes() const {
        return scale_loads * 2u + nib_loads + mask_loads * 4u + act_loads * 4u +
               asc_loads * 4u + dec_mask_loads * 4u;
    }
};

// ------------------------------- arms -------------------------------------
// mode bits
enum : unsigned {
    M_SKIP        = 1u << 0,  // gate the nibble load on liveness (A139 sparse)
    M_KEEP_MASK   = 1u << 1,  // load mask, check mask-vs-used, check per-j liveness
    M_PRESERVE0   = 1u << 2,  // A139 preserve_zero guard
    M_SKIP_DEAD_G = 1u << 3,  // NC3: skip a fully dead group entirely (no validation, no term)
    M_DROP_TERM   = 1u << 4,  // NC4: keep every validation, drop only the +0 term
    M_BAD_TREE    = 1u << 5   // PC1: positive control, wrong finish() association
};

// Decide, on device, one branch per whole-expert record.  Emulates the
// block-wide pre-pass: 256 threads, G<=256 useful, one mask word each, then a
// block reduction.  Returns true for "dense arm".
struct Decision {
    bool dense = false;
    uint32_t A = 0;        // live (g,j) pairs
    uint32_t live_max = 0; // G*32 (all groups full)
};
static Decision decide_record_uniform(const Rec& r, double threshold, Count& c,
                                      uint32_t blocks = 1) {
    Decision d;
    d.live_max = uint32_t(r.g.G) * 32u;
    uint32_t A = 0;
    for (int grp = 0; grp < r.g.G; ++grp) {
        const unsigned used = (grp == r.g.G - 1) ? unsigned(r.g.K_live - 32 * grp) : 32u;
        const uint32_t used_mask = used >= 32u ? 0xffffffffu : ((1u << used) - 1u);
        c.dec_mask_loads += blocks;   // one 32-bit load per useful thread per block
        c.popcounts += blocks;
        A += uint32_t(__builtin_popcount(r.masks[size_t(grp)] & used_mask));
    }
    // 256-thread block reduction: 32 lanes x 8 waves -> 8 wave partials -> 1.
    c.reduction_adds += 255u * blocks;
    c.barriers += 2u * blocks;        // reduction barrier + broadcast barrier
    d.A = A;
    d.dense = (double(A) >= threshold * double(d.live_max));
    return d;
}

static uint32_t run_arm(const Rec& r, unsigned mode, std::vector<float>& y, Count& c) {
    const Geo& g = r.g;
    uint32_t bad = 0;
    y.assign(size_t(g.N), 0.0f);
    for (int tile = 0; tile < g.tiles; ++tile) {
        float partial[8][64];
        for (int w = 0; w < 8; ++w)
            for (int i = 0; i < 64; ++i) partial[w][i] = 0.0f;
        // ---- stage(): lane l owns rows tile*64+2l and +1 ----
        for (int lane = 0; lane < 32; ++lane) {
            const int n0 = tile * 64 + 2 * lane;
            float sum[2] = {0.0f, 0.0f};
            for (int w = 0; w < 8; ++w) {
                for (int grp = w; grp < g.G; grp += 8) {
                    const size_t a = size_t(grp);   // one record per slot, slot = 0
                    const unsigned used = (grp == g.G - 1)
                                              ? unsigned(g.K_live - 32 * grp) : 32u;
                    const uint32_t used_mask = used >= 32u ? 0xffffffffu : ((1u << used) - 1u);
                    const bool dead_group = (mode & M_SKIP_DEAD_G) != 0u;
                    uint32_t mask = 0;
                    if (mode & M_KEEP_MASK) {
                        c.mask_loads += 1;
                        mask = r.masks[a];
                        if (mask & ~used_mask) bad |= E_ACTIVITY;
                        if (dead_group &&
                            __builtin_popcount(mask & used_mask) == 0) {
                            c.groups_skipped += 1;
                            continue;              // NC3 + NC4
                        }
                    }
                    // one 16-bit scale load covering rows n0 and n0+1
                    c.scale_loads += 1;
                    const uint8_t s0 = r.scale_at(n0, grp);
                    const uint8_t s1 = (size_t(n0) + 1u < g.ss) ? r.scale_at(n0 + 1, grp) : 0u;
                    if (s0 == 255u || s1 == 255u) bad |= E_SCALE;
                    c.asc_loads += 1;
                    const uint32_t ab = bits_of(r.asc[a]);
                    if (ab == 0u || ab >= 0x7f800000u ||
                        ((ab & 0x7fffffu) && (ab & (ab - 1u))))
                        bad |= E_SCALE;
                    float p[2][4] = {{0,0,0,0},{0,0,0,0}};
                    bool preserve_zero = false;
                    for (unsigned j = 0; j < 32u; ++j) {
                        c.act_loads += 1;
                        const float x = r.act[32u * a + j];
                        const uint32_t mag = bits_of(x) & 0x7fffffffu;
                        const bool live = (mode & M_KEEP_MASK) ? ((mask >> j) & 1u) : true;
                        if (mode & M_KEEP_MASK) {
                            if (mag >= 0x7f800000u || (mag && (!live || j >= used)))
                                bad |= E_ACTIVITY;
                        } else {
                            if (mag >= 0x7f800000u || (mag && j >= used))
                                bad |= E_ACTIVITY;
                        }
                        if (mode & M_PRESERVE0)
                            preserve_zero |= mag != 0u && mag < (25u << 23);
                        if ((mode & M_SKIP) && !live && !preserve_zero) { c.j_skipped += 1; continue; }
                        c.nib_loads += 1;
                        const uint8_t b = r.nibbyte_at(grp, int(j), n0);
                        const unsigned q = (j / 2u) % 4u;
                        p[0][q] = fmaf_rn(x, code(b & 15u), p[0][q]);
                        p[1][q] = fmaf_rn(x, code(b >> 4), p[1][q]);
                    }
                    // NC4: a fully dead group still has to be validated, but its
                    // term is a signed zero.  Dropping it is only safe if the
                    // running sum can never be -0.0.
                    if ((mode & M_DROP_TERM) && (mode & M_KEEP_MASK) &&
                        __builtin_popcount(mask & used_mask) == 0u)
                        continue;
                    for (int i = 0; i < 2; ++i) {
                        const unsigned s = i ? s1 : s0;
                        const float ws = f32_of(s ? (uint32_t(s) << 23) : 0x00400000u);
                        const float v = fadd_rn(fadd_rn(p[i][0], p[i][1]),
                                                fadd_rn(p[i][2], p[i][3]));
                        sum[i] = fadd_rn(sum[i], fmul_rn(fmul_rn(v, r.asc[a]), ws));
                    }
                }
                partial[w][lane] = sum[0];
                partial[w][lane + 32] = sum[1];
            }
        }
        // ---- finish() ----
        c.barriers += 1;
        for (int t = 0; t < 64; ++t) {
            const int n = tile * 64 + t;
            if (n >= g.N) continue;
            const int col = t / 2 + (t % 2) * 32;
            float v[4];
            for (int i = 0; i < 4; ++i)
                v[i] = fadd_rn(partial[i][col], partial[i + 4][col]);
            const float z = (mode & M_BAD_TREE)
                ? fadd_rn(fadd_rn(v[0], v[1]), fadd_rn(v[2], v[3]))   // PC1
                : fadd_rn(fadd_rn(v[0], v[2]), fadd_rn(v[1], v[3]));  // pinned
            if ((bits_of(z) & 0x7fffffffu) >= 0x7f800000u) bad |= E_RESULT;
            y[size_t(n)] = z;
        }
    }
    return bad;
}

// The record-uniform arm: pre-pass, one branch, then exactly one of the two
// arms.  Both arms keep the mask validation, so no check is weakened.
static uint32_t run_uniform(const Rec& r, double threshold, std::vector<float>& y,
                            Count& c, Decision* out = nullptr) {
    const Decision d = decide_record_uniform(r, threshold, c, uint32_t(r.g.tiles));
    if (out) *out = d;
    const unsigned mode = d.dense ? (M_KEEP_MASK)
                                  : (M_SKIP | M_KEEP_MASK | M_PRESERVE0);
    return run_arm(r, mode, y, c);
}

// ------------------------------- generators --------------------------------
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); }
    uint32_t below(uint32_t n) { return n ? next() % n : 0u; }
};

static void fill_record(Rec& r, uint64_t seed, int scale_lo, int scale_hi, bool neg_asc) {
    Lcg g(seed);
    for (int grp = 0; grp < r.g.G; ++grp) {
        for (size_t n = 0; n < r.g.ss; ++n)
            r.scale_at(int(n), grp) = uint8_t(scale_lo + int(g.below(uint32_t(scale_hi - scale_lo + 1))));
        // Fill every nibble byte of the row, i.e. all cs bytes, not just the
        // bytes covering rows 0..cs.  Indexing by row would leave the upper
        // half of every nibble row at zero and silently make half of the
        // outputs identically zero.
        for (unsigned j = 0; j < 32u; ++j)
            for (size_t b = 0; b < r.g.cs; ++b)
                r.lay[128u + size_t(grp) * r.g.stride + r.g.ss + size_t(j) * r.g.cs + b] =
                    uint8_t(g.below(256u));
        // asc must be a positive power of two to pass; allow negative sign.
        const int e = 100 + int(g.below(40));
        r.asc[size_t(grp)] = f32_of((neg_asc && (g.below(4u) == 0u) ? 0x80000000u : 0u) | (uint32_t(e) << 23));
    }
}

enum MaskFam { MF_FULL, MF_EMPTY, MF_HALF_IID, MF_HALF_CLUSTERED, MF_ONE_PER_GROUP,
               MF_STRIDED, MF_SINGLE_NEURON_CLASS, MF_PER_RECORD_SKEW, MF_COUNT };
static const char* mask_name(int f) {
    static const char* n[MF_COUNT] = {"full","empty","half_iid","half_clustered",
        "one_per_group","strided","single_neuron_class","per_record_skew"};
    return n[f];
}

// Build act + masks together so that mask bit j == (act != 0), which is the
// invariant the A139 kernel enforces.  value_kind selects the alphabet.
enum ValKind { VK_NORMAL, VK_MIXED_SIGN_ZERO, VK_SUBNORMAL, VK_BELOW_2M102,
               VK_WIDE_RANGE, VK_COUNT };
[[maybe_unused]] static const char* val_name(int k) {
    static const char* n[VK_COUNT] = {"normal","mixed_sign_zero","subnormal",
        "below_2^-102","wide_range"};
    return n[k];
}
static float pick_value(int kind, Lcg& g) {
    switch (kind) {
        case VK_NORMAL: {
            const int e = 110 + int(g.below(30));
            const uint32_t m = g.below(0x800000u);
            return f32_of((uint32_t(e) << 23) | m | (g.below(2u) ? 0x80000000u : 0u));
        }
        case VK_MIXED_SIGN_ZERO:
            return f32_of(g.below(2u) ? 0x80000000u : 0x00000000u);
        case VK_SUBNORMAL:
            return f32_of((g.below(2u) ? 0x80000000u : 0u) | (1u + g.below(0x7fffffu)));
        case VK_BELOW_2M102: {
            // |x| in [2^-149, 2^-103]: the preserve_zero domain.
            const uint32_t mant = 1u + g.below(0x7fffffu);
            const uint32_t e = 1u + g.below(24u);       // biased 1..24 -> 2^-126..2^-103
            uint32_t b = mant < 0x800000u ? (e << 23) | mant : mant;   // subnormal or tiny normal
            if (g.below(2u)) b |= 0x80000000u;
            return f32_of(b);
        }
        default: {  // VK_WIDE_RANGE
            const uint32_t pick = g.below(4u);
            if (pick == 0u) return f32_of((g.below(2u) ? 0x80000000u : 0u) | 1u);
            if (pick == 1u) return f32_of((g.below(2u) ? 0x80000000u : 0u) | (g.below(0x7fffffu) + 1u));
            // Exponent capped at 140 so the whole record stays finite: with the
            // scale bytes used here the largest term is 6*2^9*2^13 and the
            // native 7168-term sum cannot reach the FP32 overflow threshold.
            const int e = 1 + int(g.below(140u));
            return f32_of((uint32_t(e) << 23) | g.below(0x800000u) | (g.below(2u) ? 0x80000000u : 0u));
        }
    }
}

static void build_masks(Rec& r, int fam, int vkind, uint64_t seed) {
    Lcg g(seed);
    const int G = r.g.G;
    for (int grp = 0; grp < G; ++grp) {
        uint32_t m = 0;
        switch (fam) {
            case MF_FULL: m = 0xffffffffu; break;
            case MF_EMPTY: m = 0u; break;
            case MF_HALF_IID: for (unsigned j = 0; j < 32u; ++j) if (g.below(2u)) m |= (1u << j); break;
            case MF_HALF_CLUSTERED: m = (grp & 1) ? 0xffff0000u : 0x0000ffffu; break;
            case MF_ONE_PER_GROUP: m = (1u << g.below(32u)); break;
            case MF_STRIDED: for (unsigned j = 0; j < 32u; j += 4u) m |= (1u << j); break;
            case MF_SINGLE_NEURON_CLASS: m = (1u << 5u) | (1u << 21u); break;
            default: {  // per_record_skew: dense head, sparse tail
                const int cut = (G * 3) / 4;
                m = (grp < cut) ? 0xffffffffu : uint32_t(g.below(4u));
            }
        }
        r.masks[size_t(grp)] = m;
    }
    // act follows the mask; dead lanes get an exact signed zero.
    for (int grp = 0; grp < G; ++grp) {
        const uint32_t m = r.masks[size_t(grp)];
        for (unsigned j = 0; j < 32u; ++j) {
            const bool live = (m >> j) & 1u;
            float x;
            if (live) {
                x = pick_value(vkind, g);
                if (bits_of(x) == 0u || bits_of(x) == 0x80000000u) x = 1.0f;  // keep it live
            } else {
                x = f32_of(g.below(2u) ? 0x80000000u : 0x00000000u);
            }
            r.act[size_t(grp) * 32u + j] = x;
        }
    }
}

// ------------------------------- dispatch guard ----------------------------
enum : uint32_t { D_OK = 0u, D_REFUSE_KIND = 1u, D_REFUSE_GEOMETRY = 2u,
                  D_REFUSE_KLIVE = 3u, D_REFUSE_PAD = 4u };
struct Dispatch { uint32_t code; const char* why; };
static Dispatch dispatch_guard(int kind, int N, int G, int K_live,
                               int exp_N, int exp_G, int exp_K) {
    if (kind != 0) return {D_REFUSE_KIND, "not a native routed MXFP4 whole-expert record"};
    if (G != exp_G || N != exp_N)
        return {D_REFUSE_GEOMETRY, "geometry is not the native whole-expert record"};
    if (K_live != exp_K)
        return {D_REFUSE_KLIVE, "K_live is not the native width"};
    const size_t ss = (size_t(N) + 127u) / 128u * 128u;
    const size_t cs = (size_t(N) + 255u) / 256u * 128u;
    if (((size_t(N) + 63u) / 64u) * 64u > ss || ((size_t(N) + 1u) / 2u) > cs)
        return {D_REFUSE_PAD, "layout padding does not cover the last tile"};
    return {D_OK, "ok"};
}

// ------------------------------- reporting --------------------------------
static int g_fail = 0;
static void expect(bool cond, const char* what) {
    std::printf("  %-58s %s\n", what, cond ? "PASS" : "FAIL");
    if (!cond) g_fail++;
}
static bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}
static long first_diff(const std::vector<float>& a, const std::vector<float>& b) {
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        if (bits_of(a[i]) != bits_of(b[i])) return long(i);
    return -1;
}
