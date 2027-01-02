// D189 host executable: strict C++ replay of w2_panel_224.hip (whole-expert
// 224-group HMNL v1) vs independent A139 masked single-token paths and a dense
// row-major oracle. Synthetic generated data only; no HIP headers, no device.
// Build strict: -std=c++20 -O2 -DNDEBUG -ffp-contract=off -fno-fast-math
//              -Wall -Wextra -Werror.
// D168 HMNL v1 record header preflight (magic bytes HMNL = LE 0x4c4e4d48,
// hdrBytes +6, alignBytes +8, flags +10, rank +12, N +16, G +20, K_live +24,
// body/scale/col/block strides +32..+56, body FNV64 +64, CRC32[0..119] +120).
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <utility>
#include <vector>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using std::vector;

static float fp(u32 x) { return std::bit_cast<float>(x); }
static u32 bits(float x) { return std::bit_cast<u32>(x); }
static int fp_mode;
static float flush(float x) {
    return (bits(x) & 0x7fffffffu) < 0x800000u ? std::copysign(0.f, x) : x;
}
static float fin(float x) { return (fp_mode & 1) ? x : flush(x); }
static float fout(float x) { return (fp_mode & 2) ? x : flush(x); }
static float add(float a, float b) { return fout(fin(a) + fin(b)); }
static float mul(float a, float b) { return fout(fin(a) * fin(b)); }
static float mac(float a, float b, float c) { return fout(std::fma(fin(a), fin(b), fin(c))); }

struct Dim { unsigned x = 1, y = 1, z = 1; };
static Dim threadIdx, blockIdx, blockDim, gridDim;
static bool staging;
static void atomicOr(u32* p, u32 x) { *p |= x; }
#define __device__
#define __forceinline__ inline
#define __global__
#define __shared__ static
#define __syncthreads() do { if (staging) return; } while (false)
#define __fadd_rn add
#define __fmul_rn mul
#define __fmaf_rn mac
#ifndef HM_PANEL_HIP_FILE
#define HM_PANEL_HIP_FILE "w2_panel_224.hip"
#endif
#include HM_PANEL_HIP_FILE
#undef __device__
#undef __forceinline__
#undef __global__
#undef __shared__
#undef __syncthreads
#undef __fadd_rn
#undef __fmul_rn
#undef __fmaf_rn
#undef HM_PANEL_HIP_FILE

static void check(bool ok, const char* why) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", why);
        std::exit(1);
    }
}

static u32 seed = 0xd189u;
static u32 rnd() {
    seed = 1664525u * seed + 1013904223u;
    return seed;
}

// --------------------------------------------------------------------------
// D168 HMNL v1 record helpers / preflight
// --------------------------------------------------------------------------
static constexpr u32 kMagic = 0x4c4e4d48u; // LE bytes 'H','M','N','L'
static constexpr u16 kVersion = 1;
static constexpr u16 kHdrBytes = 128;
static constexpr u16 kAlignBytes = 128;
static constexpr u32 kGMax = 224;

static void put16(u8* p, u16 v) { std::memcpy(p, &v, 2); }
static void put32(u8* p, u32 v) { std::memcpy(p, &v, 4); }
static void put64(u8* p, u64 v) { std::memcpy(p, &v, 8); }
static u16 get16(const u8* p) { u16 v; std::memcpy(&v, p, 2); return v; }
static u32 get32(const u8* p) { u32 v; std::memcpy(&v, p, 4); return v; }
static u64 get64(const u8* p) { u64 v; std::memcpy(&v, p, 8); return v; }

static u32 crc32_hdr(const u8* p, size_t n) {
    u32 c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int k = 0; k < 8; ++k)
            c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1u)));
    }
    return ~c;
}
static u64 fnv64(const u8* p, size_t n) {
    u64 h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct AlignedBuf {
    u8* ptr = nullptr;
    size_t len = 0;
    AlignedBuf() = default;
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), len(o.len) {
        o.ptr = nullptr;
        o.len = 0;
    }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) std::free(ptr);
            ptr = o.ptr;
            len = o.len;
            o.ptr = nullptr;
            o.len = 0;
        }
        return *this;
    }
    ~AlignedBuf() {
        if (ptr) std::free(ptr);
    }
    void assign(size_t bytes, u8 val) {
        if (ptr) std::free(ptr);
        ptr = nullptr;
        len = 0;
        size_t sz = ((bytes + 127u) / 128u) * 128u;
        if (sz == 0) sz = 128;
        ptr = static_cast<u8*>(std::aligned_alloc(128, sz));
        check(ptr != nullptr, "aligned_alloc");
        len = bytes;
        std::memset(ptr, val, len);
    }
    u8* data() { return ptr; }
    const u8* data() const { return ptr; }
};

static int round128(int x) { return ((x + 127) / 128) * 128; }
static int col_bytes_of(int n) { return (n + 1) / 2; }
static int stride_of(int n) {
    const int ss = round128(n);
    const int cs = round128(col_bytes_of(n));
    return ss + 32 * cs;
}
static size_t record_bytes(int n, int g) {
    return 128u + size_t(stride_of(n)) * size_t(g);
}

struct Data {
    int n, g, k, S, panels;
    vector<u8> codes;   // [panel][row][group][16]
    vector<u8> scales;  // [panel][row][group]
    AlignedBuf packed;  // [panel][128 + G*stride]
    vector<u32> mask;   // [token][group]
    vector<float> x;    // [token][group][32]
    vector<float> asc;  // [token][group]

    Data(int N, int G, int K, int Panels, int S_)
        : n(N), g(G), k(K), S(S_), panels(Panels),
          codes(size_t(Panels) * size_t(N) * size_t(G) * 16u, 0),
          scales(size_t(Panels) * size_t(N) * size_t(G), 127),
          mask(size_t(Panels) * size_t(S_) * size_t(G), 0),
          x(size_t(Panels) * size_t(S_) * size_t(G) * 32u, 0.f),
          asc(size_t(Panels) * size_t(S_) * size_t(G), 1.f) {}
    int u() const { return panels * S; }
};

static void pack(Data& d) {
    const int ss = round128(d.n);
    const int cb = col_bytes_of(d.n);
    const int cs = round128(cb);
    const int bs = ss + 32 * cs;
    const size_t rec = 128u + size_t(bs) * size_t(d.g);
    d.packed.assign(size_t(d.panels) * rec, 0);
    for (int e = 0; e < d.panels; ++e) {
        u8* base = d.packed.data() + size_t(e) * rec;
        for (int r = 0; r < d.n; ++r) {
            for (int gi = 0; gi < d.g; ++gi) {
                const size_t w = (size_t(e) * size_t(d.n) + size_t(r)) * size_t(d.g) + size_t(gi);
                u8* blk = base + 128 + size_t(gi) * size_t(bs);
                blk[r] = d.scales[w];
                for (int j = 0; j < 32; ++j) {
                    const u8 nib = u8((d.codes[w * 16 + size_t(j / 2)] >> (4 * (j % 2))) & 15);
                    blk[ss + size_t(j) * size_t(cs) + size_t(r / 2)] |= u8(nib << (4 * (r % 2)));
                }
            }
        }
        const size_t body_len = size_t(bs) * size_t(d.g);
        const u64 dig = fnv64(base + 128, body_len);
        std::memset(base, 0, 128);
        put32(base + 0, kMagic);
        put16(base + 4, kVersion);
        put16(base + 6, kHdrBytes);
        put16(base + 8, kAlignBytes);
        put16(base + 10, 0);
        put16(base + 12, 0); // whole-expert record rank 0
        put16(base + 14, 0);
        put32(base + 16, u32(d.n));
        put32(base + 20, u32(d.g));
        put32(base + 24, u32(d.k));
        put32(base + 28, 0);
        put64(base + 32, u64(body_len));
        put64(base + 40, u64(ss));
        put64(base + 48, u64(cs));
        put64(base + 56, u64(bs));
        put64(base + 64, dig);
        put32(base + 120, crc32_hdr(base, 120));
    }
    (void)cb;
}

static bool roundtrip_record(const Data& d, int e) {
    const int ss = round128(d.n);
    const int cb = col_bytes_of(d.n);
    const int cs = round128(cb);
    const int bs = ss + 32 * cs;
    const size_t rec = 128u + size_t(bs) * size_t(d.g);
    const u8* base = d.packed.data() + size_t(e) * rec;
    for (int gi = 0; gi < d.g; ++gi) {
        const u8* blk = base + 128 + size_t(gi) * size_t(bs);
        for (int r = 0; r < d.n; ++r) {
            const size_t w = (size_t(e) * size_t(d.n) + size_t(r)) * size_t(d.g) + size_t(gi);
            if (blk[r] != d.scales[w]) return false;
        }
        for (int r = d.n; r < ss; ++r)
            if (blk[r] != 0) return false;
        const u8* cols = blk + ss;
        for (int j = 0; j < 32; ++j) {
            const u8* col = cols + size_t(j) * size_t(cs);
            for (int r = 0; r < d.n; r += 2) {
                const u8 val = col[size_t(r / 2)];
                for (int h = 0; h < 2; ++h) {
                    const int rr = r + h;
                    u8 want = 0;
                    if (rr < d.n) {
                        const size_t w = (size_t(e) * size_t(d.n) + size_t(rr)) * size_t(d.g) +
                                         size_t(gi);
                        want = u8((d.codes[w * 16 + size_t(j / 2)] >> (4 * (j % 2))) & 15);
                    }
                    if (((val >> (4 * h)) & 15) != want) return false;
                }
            }
            for (int i = cb; i < cs; ++i)
                if (col[i] != 0) return false;
            if ((d.n & 1) && ((col[cb - 1] >> 4) != 0)) return false;
        }
    }
    return true;
}

enum RecErr : u32 {
    R_MAGIC = 1u << 0,
    R_VERSION = 1u << 1,
    R_HDR = 1u << 2,
    R_ALIGN = 1u << 3,
    R_FLAGS = 1u << 4,
    R_RANK = 1u << 5,
    R_RESERVED = 1u << 6,
    R_DIMS = 1u << 7,
    R_GMAX = 1u << 8,
    R_STRIDES = 1u << 9,
    R_SIZE = 1u << 10,
    R_CRC = 1u << 11,
    R_DIGEST = 1u << 12,
    R_PAD = 1u << 13,
    R_ODDN = 1u << 14,
    R_ROUNDTRIP = 1u << 15
};

static u32 verify_record(const Data& d, int e, int exp_rank) {
    u32 err = 0;
    const size_t rec = record_bytes(d.n, d.g);
    if (!d.packed.ptr || (reinterpret_cast<uintptr_t>(d.packed.data()) & 127u) != 0)
        err |= R_ALIGN;
    if (d.packed.len != size_t(d.panels) * rec) err |= R_SIZE;
    if (e < 0 || e >= d.panels) return err | R_SIZE;
    const u8* base = d.packed.data() + size_t(e) * rec;
    if ((reinterpret_cast<uintptr_t>(base) & 127u) != 0) err |= R_ALIGN;
    if (get32(base + 0) != kMagic) err |= R_MAGIC;
    if (get16(base + 4) != kVersion) err |= R_VERSION;
    if (get16(base + 6) != kHdrBytes || get16(base + 8) != kAlignBytes) err |= R_HDR;
    if (get16(base + 10) != 0) err |= R_FLAGS;
    if (get16(base + 12) != u16(exp_rank)) err |= R_RANK;
    if (get16(base + 14) != 0 || get32(base + 28) != 0) err |= R_RESERVED;
    for (size_t i = 72; i < 120; ++i)
        if (base[i] != 0) err |= R_RESERVED;
    if (get32(base + 124) != 0) err |= R_RESERVED;
    if (crc32_hdr(base, 120) != get32(base + 120)) err |= R_CRC;
    const u32 N = get32(base + 16), G = get32(base + 20), K = get32(base + 24);
    if (N != u32(d.n) || G != u32(d.g) || K != u32(d.k)) err |= R_DIMS;
    if (G == 0 || G > kGMax) err |= R_GMAX;
    const int ss = round128(d.n), cb = col_bytes_of(d.n), cs = round128(cb);
    const int bs = ss + 32 * cs;
    const u64 body_len = u64(bs) * u64(d.g);
    if (get64(base + 32) != body_len || get64(base + 40) != u64(ss) ||
        get64(base + 48) != u64(cs) || get64(base + 56) != u64(bs))
        err |= R_STRIDES;
    if (d.packed.len != size_t(d.panels) * rec) err |= R_SIZE;
    if (fnv64(base + 128, size_t(body_len)) != get64(base + 64)) err |= R_DIGEST;
    const u8* body = base + 128;
    for (int gi = 0; gi < d.g; ++gi) {
        const u8* blk = body + size_t(gi) * size_t(bs);
        for (int i = d.n; i < ss; ++i)
            if (blk[i] != 0) err |= R_PAD;
        const u8* cols = blk + ss;
        for (int j = 0; j < 32; ++j) {
            const u8* col = cols + size_t(j) * size_t(cs);
            for (int i = cb; i < cs; ++i)
                if (col[i] != 0) err |= R_PAD;
            if ((d.n & 1) && ((col[cb - 1] >> 4) != 0)) err |= R_ODDN;
        }
    }
    if (!roundtrip_record(d, e)) err |= R_ROUNDTRIP;
    return err;
}

static u32 verify_all(const Data& d) {
    u32 err = 0;
    for (int e = 0; e < d.panels; ++e) err |= verify_record(d, e, 0);
    return err;
}

static void prepare(Data& d) {
    pack(d);
    const u32 err = verify_all(d);
    if (err) {
        std::fprintf(stderr, "FAIL D168 HMNL preflight err=%u N=%d G=%d K=%d panels=%d\n",
                     err, d.n, d.g, d.k, d.panels);
        std::exit(1);
    }
}

// --------------------------------------------------------------------------
// Independent A139 single-token control + dense row-major oracle
// --------------------------------------------------------------------------
static float ctrl_code(u32 c) {
    switch (c & 15u) {
    case 0: return fp(0x00000000u);
    case 1: return fp(0x3f000000u);
    case 2: return fp(0x3f800000u);
    case 3: return fp(0x3fc00000u);
    case 4: return fp(0x40000000u);
    case 5: return fp(0x40400000u);
    case 6: return fp(0x40800000u);
    case 7: return fp(0x40c00000u);
    case 8: return fp(0x80000000u);
    case 9: return fp(0xbf000000u);
    case 10: return fp(0xbf800000u);
    case 11: return fp(0xbfc00000u);
    case 12: return fp(0xc0000000u);
    case 13: return fp(0xc0400000u);
    case 14: return fp(0xc0800000u);
    default: return fp(0xc0c00000u);
    }
}

static u32 control_stage(float partial[8][64], unsigned t, unsigned tile, int tok,
                         const Data& d) {
    enum { C_ACT = 2, C_SCALE = 4 };
    const unsigned wave = t / 32u, lane = t % 32u;
    const unsigned n = tile * 64u + 2u * lane;
    const int ss = round128(d.n);
    const int cs = round128(col_bytes_of(d.n));
    const int bs = ss + 32 * cs;
    const size_t rec = 128u + size_t(bs) * size_t(d.g);
    const int panel = tok / d.S;
    const u8* body = d.packed.data() + size_t(panel) * rec + 128u;
    u32 bad = 0;
    float sum[2]{};
    for (int g = int(wave); g < d.g; g += 8) {
        const u8* block = body + size_t(g) * size_t(bs);
        u16 sc;
        __builtin_memcpy(&sc, __builtin_assume_aligned(block + n, 2), 2);
        if ((sc & 255u) == 255u || (sc >> 8) == 255u) bad |= C_SCALE;
        const size_t a = size_t(tok) * size_t(d.g) + size_t(g);
        const float av = d.asc[a];
        const u32 ab = bits(av);
        if (ab == 0u || ab >= 0x7f800000u || ((ab & 0x7fffffu) && (ab & (ab - 1u))))
            bad |= C_SCALE;
        const unsigned used = g == d.g - 1 ? unsigned(d.k - 32 * g) : 32u;
        const u32 m = d.mask[a];
        if (m & ~(0xffffffffu >> (32u - used))) bad |= C_ACT;
        float p[2][4]{};
        bool preserve = false;
        for (unsigned j = 0; j < 32u; ++j) {
            const float x = d.x[32u * a + j];
            const u32 mag = bits(x) & 0x7fffffffu;
            const bool live = ((m >> j) & 1u) != 0u;
            if (mag >= 0x7f800000u || (mag && (!live || j >= used))) bad |= C_ACT;
            preserve = preserve || (mag != 0u && mag < (25u << 23));
            if (!live && !preserve) continue;
            const u8 b = block[ss + size_t(j) * size_t(cs) + n / 2u];
            const unsigned q = (j / 2u) % 4u;
            p[0][q] = mac(x, ctrl_code(b), p[0][q]);
            p[1][q] = mac(x, ctrl_code(b >> 4), p[1][q]);
        }
        for (unsigned i = 0; i < 2u; ++i) {
            const unsigned sbyte = (sc >> (8u * i)) & 255u;
            const float ws = sbyte ? fp(sbyte << 23) : fp(0x00400000u);
            const float v = add(add(p[i][0], p[i][1]), add(p[i][2], p[i][3]));
            sum[i] = add(sum[i], mul(mul(v, av), ws));
        }
    }
    partial[wave][lane] = sum[0];
    partial[wave][lane + 32] = sum[1];
    return bad;
}

static u32 control_finish(float partial[8][64], unsigned t, unsigned tile, int tok,
                          const Data& d, float* y) {
    const unsigned n = tile * 64u + t;
    if (t >= 64u || n >= unsigned(d.n)) return 0;
    const unsigned col = t / 2u + (t % 2u) * 32u;
    float v[4];
    for (unsigned i = 0; i < 4u; ++i)
        v[i] = add(partial[i][col], partial[i + 4][col]);
    const float z = add(add(v[0], v[2]), add(v[1], v[3]));
    if ((bits(z) & 0x7fffffffu) >= 0x7f800000u) return 8u;
    y[size_t(tok) * size_t(d.n) + n] = z;
    return 0;
}

static u32 run_control(const Data& d, vector<float>& yc) {
    yc.assign(size_t(d.u()) * size_t(d.n) + 2, fp(0x7fc00001u));
    u32 err = 0;
    static float partial[8][64];
    const unsigned gx = unsigned((d.n + 63) / 64);
    for (int tok = 0; tok < d.u(); ++tok) {
        for (unsigned b = 0; b < gx; ++b) {
            u32 block_bad = 0;
            for (unsigned t = 0; t < 256u; ++t)
                block_bad |= control_stage(partial, t, b, tok, d);
            for (unsigned t = 0; t < 64u; ++t)
                block_bad |= control_finish(partial, t, b, tok, d, yc.data() + 1);
            err |= block_bad;
        }
    }
    if (bits(yc.front()) != 0x7fc00001u || bits(yc.back()) != 0x7fc00001u) {
        std::fprintf(stderr, "FAIL control output bounds\n");
        std::exit(1);
    }
    return err;
}

template <int S, bool Dense>
static u32 run_panel_impl(const Data& d, vector<float>& y, unsigned threads = 256,
                          int force_gridx = -1) {
    check(d.S == S, "internal S mismatch");
    check(threads > 0 && threads <= 256, "bad threads");
    y.assign(size_t(d.u()) * size_t(d.n) + 2, fp(0x7fc00001u));
    u32 err = 0;
    blockDim = {threads, 1, 1};
    gridDim = {force_gridx >= 0 ? unsigned(force_gridx) : unsigned((d.n + 63) / 64),
               unsigned(d.panels), 1};
    for (unsigned e = 0; e < gridDim.y; ++e) {
        for (unsigned b = 0; b < gridDim.x; ++b) {
            blockIdx = {b, e, 0};
            for (bool first : {true, false}) {
                staging = first;
                for (unsigned t = 0; t < threads; ++t) {
                    threadIdx = {t, 0, 0};
                    hm_w2_panel224_fast8<S, kGMax, Dense>(
                        d.packed.data(), d.mask.data(), d.x.data(), d.asc.data(),
                        y.data() + 1, d.n, d.g, d.k, &err);
                }
            }
        }
    }
    if (bits(y.front()) != 0x7fc00001u || bits(y.back()) != 0x7fc00001u) {
        std::fprintf(stderr, "FAIL panel output bounds\n");
        std::exit(1);
    }
    return err;
}

static u32 run_panel_dispatch(const Data& d, vector<float>& y, bool dense,
                              unsigned threads = 256, int force_gridx = -1) {
    if (d.S == 2)
        return dense ? run_panel_impl<2, true>(d, y, threads, force_gridx)
                     : run_panel_impl<2, false>(d, y, threads, force_gridx);
    if (d.S == 4)
        return dense ? run_panel_impl<4, true>(d, y, threads, force_gridx)
                     : run_panel_impl<4, false>(d, y, threads, force_gridx);
    check(false, "bad S");
    return 0;
}

static float dense_oracle(const Data& d, int tok, int r) {
    constexpr float table[]{0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                            -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    const int panel = tok / d.S;
    float lane[8]{};
    for (int i = 0; i < d.g; ++i) {
        const size_t w = (size_t(panel) * size_t(d.n) + size_t(r)) * size_t(d.g) + size_t(i);
        const size_t a = size_t(tok) * size_t(d.g) + size_t(i);
        float p[4]{};
        for (int q = 0; q < 16; ++q) {
            const u8 b = d.codes[w * 16 + size_t(q)];
            float& t = p[q % 4];
            t = mac(d.x[32 * a + size_t(2 * q)], table[b & 15], t);
            t = mac(d.x[32 * a + size_t(2 * q + 1)], table[b >> 4], t);
        }
        const float sum = add(add(p[0], p[1]), add(p[2], p[3]));
        const unsigned sbyte = d.scales[w];
        const float ws = sbyte ? fp(sbyte << 23) : fp(0x00400000u);
        const float term = mul(mul(sum, d.asc[a]), ws);
        lane[i % 8] = add(lane[i % 8], term);
    }
    for (int step = 4; step; step /= 2)
        for (int l = 0; l < step; ++l) lane[l] = add(lane[l], lane[l + step]);
    return lane[0];
}

static long long g_cases = 0, g_rows = 0;

static void compare_vectors(const char* what, const Data& d, int m, const vector<float>& a,
                            const vector<float>& b) {
    if (a.size() != size_t(d.u()) * size_t(d.n) + 2 || b.size() != a.size()) {
        std::fprintf(stderr, "FAIL %s size\n", what);
        std::exit(1);
    }
    for (int tok = 0; tok < d.u(); ++tok) {
        for (int row = 0; row < d.n; ++row) {
            const size_t idx = 1u + size_t(tok) * size_t(d.n) + size_t(row);
            const u32 ba = bits(a[idx]), bb = bits(b[idx]);
            if (ba != bb) {
                std::fprintf(stderr,
                             "FAIL %s N=%d G=%d K=%d S=%d tok=%d row=%d mode=%d want=%08x got=%08x\n",
                             what, d.n, d.g, d.k, d.S, tok, row, m, bb, ba);
                std::exit(1);
            }
        }
    }
    g_rows += (long long)d.u() * d.n;
}

static void compare_to_oracle(const Data& d, int m, const vector<float>& y) {
    for (int tok = 0; tok < d.u(); ++tok) {
        for (int row = 0; row < d.n; ++row) {
            const float want = dense_oracle(d, tok, row);
            const u32 w = bits(want);
            const size_t idx = 1u + size_t(tok) * size_t(d.n) + size_t(row);
            const u32 got = bits(y[idx]);
            if ((w & 0x7fffffffu) >= 0x7f800000u || got != w) {
                std::fprintf(stderr,
                             "FAIL panel vs oracle N=%d G=%d K=%d S=%d tok=%d row=%d mode=%d want=%08x got=%08x\n",
                             d.n, d.g, d.k, d.S, tok, row, m, w, got);
                std::exit(1);
            }
        }
    }
}

static void run_checked(const Data& d, unsigned mode_mask, bool dense_too) {
    for (int m = 0; m < 4; ++m) {
        if (!(mode_mask & (1u << m))) continue;
        fp_mode = m;
        vector<float> yp, yc;
        const u32 ep = run_panel_dispatch(d, yp, false);
        if (ep) {
            std::fprintf(stderr, "FAIL valid panel launch rejected err=%u mode=%d n=%d g=%d k=%d S=%d\n",
                         ep, m, d.n, d.g, d.k, d.S);
            std::exit(1);
        }
        const u32 ec = run_control(d, yc);
        if (ec) {
            std::fprintf(stderr, "FAIL valid control rejected err=%u mode=%d\n", ec, m);
            std::exit(1);
        }
        compare_vectors("panel vs control", d, m, yp, yc);
        compare_to_oracle(d, m, yp);
        if (dense_too) {
            vector<float> yd;
            const u32 ed = run_panel_dispatch(d, yd, true);
            if (ed) {
                std::fprintf(stderr, "FAIL valid dense rejected err=%u mode=%d\n", ed, m);
                std::exit(1);
            }
            compare_vectors("dense vs control", d, m, yd, yc);
        }
        g_cases++;
    }
}

// --------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------
static void fill_differential(Data& d, int pattern, u32 seed_val) {
    seed = seed_val;
    for (auto& b : d.codes) b = u8(rnd() >> 24);
    for (auto& s : d.scales) s = u8(110 + ((rnd() >> 16) % 28));
    for (int tok = 0; tok < d.u(); ++tok) {
        const int s = tok % d.S;
        for (int gi = 0; gi < d.g; ++gi) {
            const size_t a = size_t(tok) * size_t(d.g) + size_t(gi);
            d.asc[a] = fp((120u + (rnd() >> 28)) << 23);
            const unsigned used = gi == d.g - 1 ? unsigned(d.k - 32 * gi) : 32u;
            u32 amask = 0;
            for (unsigned j = 0; j < 32u; ++j) {
                const u32 r = rnd();
                const bool valid = j < used;
                bool active = false;
                if (valid) {
                    switch (pattern) {
                    case 0: active = false; break;
                    case 1: active = true; break;
                    case 2: active = (j == (a % 32)); break;
                    case 3: active = (a % 2) != 0; break;
                    case 4: active = ((r >> 28) < 3u); break;
                    case 5: active = ((j + unsigned(gi)) % 4) < 2; break;
                    case 6: active = (((j + 4u * unsigned(s)) & 31u) < 20u); break;
                    case 7: active = (j % unsigned(d.S)) == unsigned(s); break;
                    case 8: active = (j % 2) == 0; break;
                    case 9: active = ((j + unsigned(gi)) % 3) != 0; break;
                    default: active = ((j + unsigned(gi) + unsigned(tok)) % 5) != 0; break;
                    }
                }
                float xv = fp(r & 0x80000000u);
                if (valid && active) {
                    xv = fp((r & 0x807fffffu) | ((118u + ((r >> 24) % 14u)) << 23));
                    amask |= 1u << j;
                }
                d.x[32 * a + j] = xv;
            }
            if (pattern == 9) {
                for (unsigned j = 0; j < used; j += 7) amask |= 1u << j;
            }
            if (pattern == 10 && gi == 0) {
                amask |= 1u;
                d.x[32 * a] = fp(0x00800000u);
            }
            d.mask[a] = amask;
        }
    }
    if (pattern == 8) {
        for (int e = 0; e < d.panels; ++e) {
            const int t0 = e * d.S;
            for (int s = 1; s < d.S; ++s) {
                const int tok = e * d.S + s;
                for (int gi = 0; gi < d.g; ++gi) {
                    const size_t a0 = size_t(t0) * size_t(d.g) + size_t(gi);
                    const size_t a = size_t(tok) * size_t(d.g) + size_t(gi);
                    d.mask[a] = d.mask[a0];
                    d.asc[a] = d.asc[a0];
                    for (int j = 0; j < 32; ++j) d.x[32 * a + j] = d.x[32 * a0 + j];
                }
            }
        }
    }
}

static void fill_union_witness(Data& d) {
    std::fill(d.codes.begin(), d.codes.end(), u8(0x22)); // all weights 1.0
    std::fill(d.scales.begin(), d.scales.end(), u8(127));
    for (int tok = 0; tok < d.u(); ++tok) {
        const int s = tok % d.S;
        for (int gi = 0; gi < d.g; ++gi) {
            const size_t a = size_t(tok) * size_t(d.g) + size_t(gi);
            d.asc[a] = 1.f;
            d.mask[a] = 0;
            for (unsigned j = 0; j < 32u; ++j) d.x[32 * a + j] = 0.f;
            const unsigned used = gi == d.g - 1 ? unsigned(d.k - 32 * gi) : 32u;
            const unsigned col = used == 1u ? 0u : unsigned(1 + 2 * s);
            d.mask[a] = 1u << col;
            d.x[32 * a + col] = 1.f;
        }
    }
}

static void fill_tail_fixture(Data& d, u32 seed_val, bool with_tiny) {
    seed = seed_val;
    for (auto& b : d.codes) b = u8(rnd() >> 24);
    for (auto& s : d.scales) s = u8(120 + ((rnd() >> 20) % 15)); // 120..134
    for (int tok = 0; tok < d.u(); ++tok) {
        for (int gi = 0; gi < d.g; ++gi) {
            const size_t a = size_t(tok) * size_t(d.g) + size_t(gi);
            d.asc[a] = fp((120u + (rnd() >> 28)) << 23); // 2^-7..2^1
            const unsigned used = gi == d.g - 1 ? unsigned(d.k - 32 * gi) : 32u;
            u32 amask = 0;
            for (unsigned j = 0; j < 32u; ++j) {
                float xv = fp((rnd() & 1u) ? 0x80000000u : 0u);
                if (j < used && ((rnd() >> 24) % 3u) != 0u) {
                    amask |= 1u << j;
                    xv = fp((rnd() & 0x807fffffu) | ((122u + ((rnd() >> 24) % 8u)) << 23));
                }
                d.x[32 * a + j] = xv;
            }
            if (gi == d.g - 1 && amask == 0u) {
                amask = 1u;
                d.x[32 * a] = 1.f;
            }
            if (with_tiny && tok == 0 && gi == d.g - 1) {
                amask |= 1u;
                d.x[32 * a] = fp(0x00800000u); // tiny positive at j=0
                for (int r = 0; r < d.n; ++r) {
                    const size_t w = size_t(r) * size_t(d.g) + size_t(gi);
                    d.codes[w * 16] = 0x11; // j=0,1 both 0.5: j=0 -> subnormal flush -/+0
                }
            }
            d.mask[a] = amask;
        }
    }
}

// --------------------------------------------------------------------------
// Scenarios
// --------------------------------------------------------------------------
static void verify_geometry_and_header() {
    static_assert(sizeof(float) == 4 && sizeof(u16) == 2);
    const int n = 1536, g = 224, k = 7168;
    const int ss = round128(n), cb = col_bytes_of(n), cs = round128(cb);
    const int bs = ss + 32 * cs;
    check(ss == 1536 && cb == 768 && cs == 768 && bs == 26112, "whole-expert geometry");
    check(size_t(bs) * size_t(g) == 5849088u, "whole-expert body");
    check(record_bytes(n, g) == 5849216u, "whole-expert record");
    check(size_t(n) * size_t(k / 2) + size_t(n) * size_t(g) == 5849088u, "native bytes");
    check(n / 64 == 24 && k / 32 == 224 && g % 8 == 0 && g / 8 == 28, "tiles/groups/waves");
    // D168 HMNL v1 header bytes: magic must read H,M,N,L.
    Data d(1536, 224, 7168, 1, 2);
    fill_differential(d, 6, 0xd18901u);
    prepare(d);
    check(d.packed.len == 5849216u, "packed record len");
    const u8* b = d.packed.data();
    check(b[0] == 'H' && b[1] == 'M' && b[2] == 'N' && b[3] == 'L', "HMNL magic bytes");
    check(get16(b + 4) == 1 && get16(b + 6) == 128 && get16(b + 8) == 128 &&
              get16(b + 10) == 0 && get16(b + 12) == 0 && get16(b + 14) == 0,
          "header version/align/flags/rank");
    check(get32(b + 16) == 1536 && get32(b + 20) == 224 && get32(b + 24) == 7168 &&
              get32(b + 28) == 0,
          "header dims");
    check(get64(b + 32) == 5849088u && get64(b + 40) == 1536u &&
              get64(b + 48) == 768u && get64(b + 56) == 26112u,
          "header stride fields");
    check(get64(b + 64) == fnv64(b + 128, 5849088u), "header fnv64");
    check(get32(b + 120) == crc32_hdr(b, 120), "header crc32");
    // E2M1 table incl code 8 = -0.0.
    constexpr u32 expect[16] = {
        0x00000000u, 0x3f000000u, 0x3f800000u, 0x3fc00000u,
        0x40000000u, 0x40400000u, 0x40800000u, 0x40c00000u,
        0x80000000u, 0xbf000000u, 0xbf800000u, 0xbfc00000u,
        0xc0000000u, 0xc0400000u, 0xc0800000u, 0xc0c00000u};
    for (u32 c = 0; c < 16u; ++c)
        check(bits(hm_panel224::code(c)) == expect[c], "E2M1 decode");
    // A D174-style header (magic LNMH, rank at +6, N at +12) must be rejected.
    {
        Data bad(65, 9, 257, 1, 2);
        fill_differential(bad, 6, 0xd18902u);
        pack(bad);
        u8* h = bad.packed.data();
        std::memset(h, 0, 128);
        put32(h + 0, 0x484d4e4cu); // "LNMH"
        put16(h + 4, 1);
        put16(h + 6, 0);           // d174 rank at +6
        put16(h + 8, 3);           // d174 ranks at +8
        put32(h + 12, 65);         // d174 N at +12
        put32(h + 16, 9);          // d174 G at +16
        put32(h + 20, 257);        // d174 K at +20
        const u32 e = verify_record(bad, 0, 0);
        check(e != 0 && (e & (R_MAGIC | R_HDR | R_DIMS | R_CRC)) ==
                            (R_MAGIC | R_HDR | R_DIMS | R_CRC),
              "d174 header rejected");
    }
    std::printf("PASS whole_expert_geometry N=1536 G=224 K=7168 record=5849216 D168_HMNL_v1_header d174_header_rejected\n");
}

static void union_witness() {
    for (int S : {2, 4}) {
        Data d(65, 9, 257, 1, S);
        fill_union_witness(d);
        prepare(d);
        run_checked(d, 0x8u, true);
    }
    std::printf("PASS union_witness disjoint masks S=2/S=4 mode=3 panel==control==oracle==dense\n");
}

static void sign_case() {
    Data d(1, 24, 768, 1, 2);
    for (int l = 0; l < 8; ++l) {
        for (int a : {l, l + 8}) {
            for (int tok = 0; tok < 2; ++tok) {
                const size_t ai = size_t(tok) * size_t(d.g) + size_t(a);
                d.mask[ai] = 1;
                d.x[32 * ai] = (a < 8) ? fp(0xbf800001u) : 1.f;
                d.asc[ai] = fp(0x00800000u);
            }
            const size_t w = size_t(a);
            d.codes[16 * w] = 2;
        }
        const int a = l + 16;
        for (int tok = 0; tok < 2; ++tok) {
            const size_t ai = size_t(tok) * size_t(d.g) + size_t(a);
            d.mask[ai] = 0x55;
            for (int q = 0; q < 4; ++q) d.x[32 * ai + size_t(2 * q)] = fp(0x00800000u);
        }
        const size_t w = size_t(a);
        std::fill_n(d.codes.begin() + 16 * w, 16, u8(0x88));
        for (int q = 0; q < 4; ++q) d.codes[16 * w + size_t(q)] = 0x89;
    }
    prepare(d);
    fp_mode = 2;
    check(bits(dense_oracle(d, 0, 0)) == 0x80000000u, "negative zero witness");
    check(bits(dense_oracle(d, 1, 0)) == 0x80000000u, "negative zero witness token1");
    run_checked(d, 0xFu, true);
    std::printf("PASS sign_case modes=4 panel==control==oracle==dense S=2\n");
}

static void preserve_case() {
    Data d(1, 24, 768, 1, 2);
    for (int tok = 0; tok < 2; ++tok) {
        for (int gi = 0; gi < 24; ++gi) {
            const size_t w = size_t(gi);
            const size_t a = size_t(tok) * size_t(d.g) + size_t(gi);
            if (gi < 8) {
                d.scales[w] = 126;
                d.codes[16 * w] = 2;
                d.mask[a] = 1;
                d.x[32 * a] = fp(0x81000001u);
            } else if (gi < 16) {
                d.scales[w] = 126;
                d.codes[16 * w] = 2;
                d.mask[a] = 1;
                d.x[32 * a] = fp(0x01000000u);
            } else {
                d.scales[w] = 127;
                for (int q = 0; q < 16; ++q) d.codes[16 * w + size_t(q)] = 0x29;
                d.mask[a] = 0x55555555u;
                for (int q = 0; q < 16; ++q) {
                    d.x[32 * a + size_t(2 * q)] = fp(0x00800000u);
                    d.x[32 * a + size_t(2 * q + 1)] = 0.f;
                }
            }
            d.asc[a] = 1.f;
            for (int j = 0; j < 32; ++j)
                if (!((d.mask[a] >> j) & 1u)) d.x[32 * a + size_t(j)] = fp(0.f);
        }
    }
    prepare(d);
    fp_mode = 0;
    check(bits(dense_oracle(d, 0, 0)) == 0x00000000u, "preserve witness positive zero");
    run_checked(d, 0xFu, true);
    std::printf("PASS preserve_zero_flush modes=4 panel==control==oracle==dense S=2\n");
}

static void tiny_case() {
    Data d(17, 2, 33, 1, 4);
    seed = 0x7171u;
    for (auto& b : d.codes) b = u8(rnd() >> 24);
    for (auto& s : d.scales) s = u8(120 + ((rnd() >> 24) % 12));
    for (int gi = 0; gi < 2; ++gi) {
        const size_t a = size_t(0) * size_t(d.g) + size_t(gi);
        d.mask[a] = 1;
        d.x[32 * a] = fp(0x00800000u);
        for (int j = 1; j < 32; ++j) d.x[32 * a + j] = fp((j & 1) ? 0x80000000u : 0u);
    }
    for (int gi = 0; gi < 2; ++gi) {
        const size_t a1 = size_t(1) * size_t(d.g) + size_t(gi);
        d.asc[a1] = fp(0x3f800000u);
        for (int j = 0; j < 32; ++j) {
            const unsigned used = gi == 1 ? 1u : 32u;
            if (unsigned(j) < used && (j % 2 == 0)) {
                d.mask[a1] |= 1u << j;
                d.x[32 * a1 + j] = fp(0x3f000000u + u32(j) * 0x1000u);
            } else {
                d.x[32 * a1 + j] = fp((j & 1) ? 0x80000000u : 0u);
            }
        }
        const size_t a2 = size_t(2) * size_t(d.g) + size_t(gi);
        d.mask[a2] = 0;
        for (int j = 0; j < 32; ++j) d.x[32 * a2 + j] = fp((j & 1) ? 0x80000000u : 0u);
        const size_t a3 = size_t(3) * size_t(d.g) + size_t(gi);
        d.mask[a3] = 1u | (gi == 0 ? 2u : 0u);
        d.x[32 * a3] = fp(0x00800000u);
        if (gi == 0) d.x[32 * a3 + 1] = fp(0x00800000u);
        for (int j = 2; j < 32; ++j) d.x[32 * a3 + j] = fp(0u);
    }
    prepare(d);
    run_checked(d, 0xFu, true);
    std::printf("PASS tiny_preserve_zero modes=4 S=4 tail_used=1\n");
}

static void controls_status() {
    Data d(65, 9, 257, 1, 2);
    std::fill(d.codes.begin(), d.codes.end(), u8(0x72));
    d.x[32 * 17] = 1.f;
    d.mask[17] = 1;
    prepare(d);
    vector<float> y;
    fp_mode = 3;
    u32 e = run_panel_dispatch(d, y, false);
    check(e == 0 && bits(y[1]) == 0u && bits(y[130]) == bits(1.f), "second slot/disjoint output");
    d.mask[17] = 0;
    check(run_panel_dispatch(d, y, false) == hm_panel224::activity, "missing live bit");
    d.mask[17] = 3;
    check(run_panel_dispatch(d, y, false) == hm_panel224::activity, "tail bit");
    d.mask[17] = 1;
    d.x.back() = 1.f;
    check(run_panel_dispatch(d, y, false) == hm_panel224::activity, "tail value");
    d.x.back() = fp(0x80000000u);
    d.mask[9] = 0xffffffffu;
    check(run_panel_dispatch(d, y, false) == 0, "conservative mask");
    d.mask[9] = 0;

    for (u32 b : {0x7fc00000u, 0x7f800000u, 0xff800000u}) {
        d.x[32 * 9] = fp(b);
        check((run_panel_dispatch(d, y, false) & hm_panel224::activity) != 0,
              "nonfinite hidden activation");
    }
    d.x[32 * 9] = 0.f;
    for (float f : {0.f, -0.f, -1.f, 1.5f, fp(3u), fp(0x7fc00000u), fp(0x7f800000u)}) {
        d.asc[9] = f;
        check((run_panel_dispatch(d, y, false) & hm_panel224::scale) != 0,
              "invalid dead activation scale");
    }
    d.asc[9] = 1.f;

    d.mask[0] = 1;
    d.x[0] = 2.f;
    d.asc[9] = -1.f;
    check((run_panel_dispatch(d, y, false) & hm_panel224::scale) != 0,
          "invalid asc in other token");
    d.asc[9] = 1.f;
    d.mask[0] = 0;
    d.x[0] = 0.f;

    const int ss = round128(d.n), cs = round128(col_bytes_of(d.n));
    const int bs = ss + 32 * cs;
    u8* recp = d.packed.data();
    for (int i : {0, 8}) {
        const size_t off = size_t(128 + i * bs);
        recp[off] = 255;
        check((run_panel_dispatch(d, y, false) & hm_panel224::scale) != 0,
              "bad weight scale low byte");
        recp[off] = 127;
        recp[off + 1] = 255;
        check((run_panel_dispatch(d, y, false) & hm_panel224::scale) != 0,
              "weight scale high byte validation");
        recp[off + 1] = 127;
    }
    d.asc[17] = 4.f;
    const size_t scaleRow64Group8 = size_t(128 + 8 * bs + 64);
    recp[scaleRow64Group8] = 254;
    check(run_panel_dispatch(d, y, false) == hm_panel224::result, "finite inputs overflow");
    recp[scaleRow64Group8] = 127;
    d.asc[17] = 1.f;

    check(run_panel_dispatch(d, y, false, 128) == hm_panel224::shape, "wrong block");
    for (int k : {-1, 0, 256, 289, 2147483647}) {
        d.k = k;
        check(run_panel_dispatch(d, y, false) == hm_panel224::shape, "bad K");
    }
    d.k = 257;
    d.g = 225;
    check(run_panel_dispatch(d, y, false) == hm_panel224::shape, "G_MAX=224");
    d.g = 9;
    check(run_panel_dispatch(d, y, false, 256, int((d.n + 63) / 64) + 1) == hm_panel224::shape,
          "wrong grid x");

    // Padding / valid-code witnesses + D168 preflight.
    {
        Data p(65, 9, 257, 1, 2);
        std::fill(p.codes.begin(), p.codes.end(), u8(0x72));
        p.x[32 * 17] = 1.f;
        p.mask[17] = 1;
        prepare(p);
        const size_t pss = round128(p.n);
        const size_t pcb = col_bytes_of(p.n);
        const size_t pcs = round128(int(pcb));
        const size_t pbs = pss + 32 * pcs;
        u8* base = p.packed.data();
        base[128 + 8 * pbs + size_t(p.n)] ^= 0x10; // scale padding
        check((verify_record(p, 0, 0) & (R_PAD | R_ROUNDTRIP | R_DIGEST)) != 0,
              "scale padding preflight");
        base[128 + 8 * pbs + size_t(p.n)] ^= 0x10;
        const size_t extraOff = 128 + pss + 0 * pcs + size_t((p.n - 1) / 2);
        base[extraOff] ^= 0x10; // odd-N high nibble pad
        check((verify_record(p, 0, 0) & (R_PAD | R_ODDN | R_ROUNDTRIP | R_DIGEST)) != 0,
              "odd-row nibble padding preflight");
        base[extraOff] ^= 0x10;
        const size_t colPad = 128 + pss + 1 * pcs + size_t((p.n + 1) / 2);
        base[colPad] ^= 1;
        check((verify_record(p, 0, 0) & (R_PAD | R_ROUNDTRIP | R_DIGEST)) != 0,
              "column padding preflight");
        base[colPad] ^= 1;
        check(verify_record(p, 0, 0) == 0, "restored preflight");
        const size_t validOff = 128 + 8 * pbs + pss + 0 * pcs + size_t(64 / 2);
        base[validOff] ^= 1;
        check((verify_record(p, 0, 0) & (R_CRC | R_DIGEST | R_ROUNDTRIP)) != 0,
              "valid code preflight");
        vector<float> y0, y1;
        base[validOff] ^= 1;
        check(run_panel_dispatch(p, y0, false) == 0, "kernel no integrity");
        base[validOff] ^= 1;
        check(run_panel_dispatch(p, y1, false) == 0, "kernel no integrity restored");
        bool differs = false;
        for (size_t i = 0; i < y0.size(); ++i)
            if (bits(y0[i]) != bits(y1[i])) differs = true;
        check(differs, "valid-code flip output witness");
    }
    std::printf("PASS status tails scales nonfinite overflow bounds padding valid_code_preflight G_MAX=224\n");
}

static void edges() {
    Data d(255, 2, 64, 1, 2);
    for (int r = 0; r < 255; ++r) {
        const size_t w0 = (size_t(r) * size_t(d.g)) + 0;
        d.scales[w0] = u8(r);
        d.codes[16 * w0] = 2;
        const size_t w1 = (size_t(r) * size_t(d.g)) + 1;
        for (int j = 0; j < 16; ++j) d.codes[16 * w1 + size_t(j)] = u8(16 * j + j);
    }
    for (int tok = 0; tok < 2; ++tok) {
        const size_t a0 = size_t(tok) * size_t(d.g);
        const size_t a1 = a0 + 1;
        d.mask[a0] = 1;
        d.mask[a1] = 0xffffffffu;
        d.x[32 * a0] = 1.f;
        d.asc[a1] = fp(1u);
        for (int j = 32; j < 64; ++j)
            d.x[32 * a0 + size_t(j)] =
                fp((j % 2 ? 0x80000000u : 0u) + u32(j - 32));
    }
    prepare(d);
    run_checked(d, 0xFu, true);
    std::printf("PASS edges scales0..254 sign-zero/tail S=2 modes=4\n");
}

static void preflight_drift() {
    Data d(65, 9, 257, 2, 4);
    fill_differential(d, 4, 0x189u);
    prepare(d);
    const size_t rec = record_bytes(d.n, d.g);
    u8* b = d.packed.data();
    auto mutate_restore = [&](size_t off, u8 mask, const char* what) {
        const u8 old = b[off];
        b[off] ^= mask;
        u32 e = verify_all(d);
        if (e == 0) {
            std::fprintf(stderr, "FAIL preflight missed %s\n", what);
            std::exit(1);
        }
        b[off] = old;
        check(verify_all(d) == 0, "preflight restore");
    };
    mutate_restore(0, 1, "magic");
    mutate_restore(4, 1, "version");
    mutate_restore(6, 1, "hdrbytes");
    mutate_restore(8, 1, "alignbytes");
    mutate_restore(10, 1, "flags");
    mutate_restore(12, 1, "rank");
    mutate_restore(14, 1, "reserved16");
    mutate_restore(16, 1, "n");
    mutate_restore(20, 1, "g");
    mutate_restore(24, 1, "k_live");
    mutate_restore(28, 1, "reserved32");
    mutate_restore(32, 1, "body_bytes");
    mutate_restore(40, 1, "scale_stride");
    mutate_restore(48, 1, "col_stride");
    mutate_restore(56, 1, "block_stride");
    mutate_restore(64, 1, "digest");
    mutate_restore(72, 1, "reserved72");
    mutate_restore(120, 1, "crc");
    mutate_restore(124, 1, "reserved124");
    mutate_restore(128 + 16, 1, "body code drift");
    mutate_restore(rec + 12, 1, "second panel rank");
    std::printf("PASS preflight D168 header CRC32 FNV64 padding fields drift two_panels\n");
}

static void differential_case(int n, int g, int k, int panels, int S, int pattern,
                              u32 seed_val, unsigned mode_mask, bool dense_too) {
    Data d(n, g, k, panels, S);
    fill_differential(d, pattern, seed_val);
    prepare(d);
    run_checked(d, mode_mask, dense_too);
}

static void exhaustive_row_tails() {
    // All 64 row-tail residues in ss=128 (N=1..64) and N=65..128 for tile-2
    // tails, plus cs=256/ss=384 regime N=257..320; selected stride boundaries.
    for (int S : {2, 4}) {
        for (int n = 1; n <= 128; ++n)
            differential_case(n, 2, 33, 1, S, 6, 0x10000u + u32(n * 17 + S), 0x8u, false);
        for (int n = 257; n <= 320; ++n)
            differential_case(n, 2, 33, 1, S, 6, 0x20000u + u32(n * 19 + S), 0x8u, false);
        for (int n : {129, 192, 193, 255, 256, 321, 384, 385, 512, 513})
            differential_case(n, 3, 95, 1, S, 4, 0x30000u + u32(n * 23 + S), 0x8u, false);
        // Representative row tails across all four modes + dense.
        for (int n : {1, 2, 63, 64, 65, 127, 128, 129, 255, 256})
            differential_case(n, 3, 65, 1, S, 6, 0x40000u + u32(n * 29 + S), 0xFu, true);
    }
    std::printf("PASS exhaustive_row_tails N=1..128,257..320+stride_boundaries S=2/S=4 mode3; selected modes0..3 dense\n");
}

static void exhaustive_k_tails() {
    for (int S : {2, 4}) {
        for (int used = 1; used <= 32; ++used) {
            const bool tiny = (used == 1 || used == 24 || used == 32 || (used % 5) == 0);
            Data d(17, 2, 32 + used, 1, S);
            fill_tail_fixture(d, 0x50000u + u32(used * 31 + S), tiny);
            prepare(d);
            run_checked(d, 0x8u, false);
            if (used == 1 || used == 16 || used == 24 || used == 31 || used == 32) {
                Data d4(17, 2, 32 + used, 1, S);
                fill_tail_fixture(d4, 0x60000u + u32(used * 37 + S), tiny);
                prepare(d4);
                run_checked(d4, 0xFu, true);
            }
            // Tail contract errors: mask tail bit / nonzero padding activation.
            if (used < 32 && (used == 1 || used == 17 || used == 31)) {
                const u32 tseed = 0x50000u + u32(used * 31 + S);
                Data e(17, 2, 32 + used, 1, S);
                fill_tail_fixture(e, tseed, tiny);
                prepare(e);
                const size_t a_last = size_t(S - 1) * size_t(e.g) + size_t(e.g - 1);
                e.mask[a_last] |= 1u << used;
                for (int j = int(used); j < 32; ++j) e.x[32 * a_last + j] = 0.f;
                vector<float> y;
                check((run_panel_dispatch(e, y, false) & hm_panel224::activity) != 0,
                      "tail mask bit rejected");
                Data e2(17, 2, 32 + used, 1, S);
                fill_tail_fixture(e2, tseed, tiny);
                prepare(e2);
                e2.x[32 * a_last + used] = 1.f;
                check((run_panel_dispatch(e2, y, false) & hm_panel224::activity) != 0,
                      "tail nonzero activation rejected");
                Data e3(17, 2, 32 + used, 1, S);
                fill_tail_fixture(e3, tseed, tiny);
                prepare(e3);
                e3.x[32 * a_last + used] = fp(0x80000000u);
                check((run_panel_dispatch(e3, y, false) & hm_panel224::activity) == 0,
                      "tail -0 padding accepted");
            }
        }
        // G=1 (7 idle waves) and G=1 full group.
        for (int k : {1, 32})
            differential_case(17, 1, k, 1, S, 6, 0x70000u + u32(k + S), 0xFu, true);
        // G wave-count sweep small.
        for (int g = 1; g <= 9; ++g)
            differential_case(33, g, 32 * g, 1, S, 6, 0x80000u + u32(g * 41 + S), 0x8u, false);
        // Whole-expert G=224 with partial last group K_live=7160 (used=24).
        {
            Data d(17, 224, 7160, 1, S);
            fill_tail_fixture(d, 0x90000u + u32(S), true);
            prepare(d);
            run_checked(d, 0x8u, false);
        }
        // Whole-expert G=224 dense control at reduced N.
        {
            Data d(65, 224, 7168, 1, S);
            fill_differential(d, 6, 0xa0000u + u32(S));
            prepare(d);
            run_checked(d, 0xFu, true);
        }
    }
    std::printf("PASS exhaustive_k_tails used=1..32 S=2/S=4 tails+preserve+mask-tail; G=1..9; G=224 K_live=7160; G=224 dense modes0..3\n");
}

static void multi_panel_ties() {
    Data d(33, 5, 150, 2, 2);
    fill_differential(d, 8, 0x888u);
    const size_t csz = size_t(d.n) * size_t(d.g) * 16u;
    const size_t ssz = size_t(d.n) * size_t(d.g);
    for (size_t i = 0; i < csz; ++i) d.codes[csz + i] = d.codes[i];
    for (size_t i = 0; i < ssz; ++i) d.scales[ssz + i] = d.scales[i];
    for (int s = 0; s < 2; ++s) {
        const int t0 = s, t1 = 2 + s;
        for (int gi = 0; gi < d.g; ++gi) {
            const size_t a0 = size_t(t0) * size_t(d.g) + size_t(gi);
            const size_t a1 = size_t(t1) * size_t(d.g) + size_t(gi);
            d.mask[a1] = d.mask[a0];
            d.asc[a1] = d.asc[a0];
            for (int j = 0; j < 32; ++j) d.x[32 * a1 + j] = d.x[32 * a0 + j];
        }
    }
    prepare(d);
    run_checked(d, 0xFu, true);
    fp_mode = 3;
    vector<float> y;
    check(run_panel_dispatch(d, y, false) == 0, "ties run");
    for (int tok = 1; tok < d.u(); ++tok)
        for (int row = 0; row < d.n; ++row)
            check(bits(y[1 + size_t(tok) * size_t(d.n) + size_t(row)]) ==
                      bits(y[1 + size_t(row)]),
                  "tie outputs equal");
    std::printf("PASS multi_panel ties panels=2 S=2 outputs_equal index_disjoint\n");
}

static void production_geometry() {
    const int N = 1536, G = 224, K = 7168;
    for (int S : {2, 4}) {
        // Rolling overlap (S=2 union 26/32, S=4 full), disjoint full, sparse random.
        for (int pattern : {6, 7, 4}) {
            Data d(N, G, K, 1, S);
            fill_differential(d, pattern, 0xb0000u + u32(S * 100 + pattern));
            prepare(d);
            fp_mode = 3;
            vector<float> yp, yc;
            check(run_panel_dispatch(d, yp, false) == 0, "production panel launch");
            check(run_control(d, yc) == 0, "production control launch");
            compare_vectors("production panel vs control", d, 3, yp, yc);
            compare_to_oracle(d, 3, yp);
            g_cases++;
        }
        // Partial K tail at whole-expert G=224 (used=24).
        {
            Data d(N, G, K - 8, 1, S);
            fill_differential(d, 6, 0xc0000u + u32(S));
            prepare(d);
            fp_mode = 3;
            vector<float> yp, yc;
            check(run_panel_dispatch(d, yp, false) == 0, "production tail panel");
            check(run_control(d, yc) == 0, "production tail control");
            compare_vectors("production tail panel vs control", d, 3, yp, yc);
            compare_to_oracle(d, 3, yp);
            g_cases++;
        }
    }
    // Production S=4 mid-flight cancellation: all 16 active subsets, disjoint
    // user destinations with guard sentinels; reuse one panel/control run.
    {
        Data d(N, G, K, 1, 4);
        fill_differential(d, 6, 0xd0001u);
        prepare(d);
        fp_mode = 3;
        vector<float> stage, yc;
        check(run_panel_dispatch(d, stage, false) == 0, "production stage panel");
        check(run_control(d, yc) == 0, "production stage control");
        compare_vectors("production stage panel vs control", d, 3, stage, yc);
        constexpr u32 SENT = 0x7fc00001u;
        const size_t guard = 8;
        const size_t dstride = size_t(N) + guard;
        vector<float> user(guard + size_t(4) * dstride + guard, fp(SENT));
        for (u32 active = 0; active < 16u; ++active) {
            std::fill(user.begin(), user.end(), fp(SENT));
            for (int tok = 0; tok < 4; ++tok) {
                if (!(active & (1u << tok))) continue;
                const size_t dst = guard + size_t(tok) * dstride;
                for (int row = 0; row < N; ++row)
                    user[dst + size_t(row)] = stage[1 + size_t(tok) * size_t(N) + size_t(row)];
            }
            for (int tok = 0; tok < 4; ++tok) {
                const size_t dst = guard + size_t(tok) * dstride;
                const bool on = (active & (1u << tok)) != 0;
                for (int row = 0; row < N; ++row) {
                    const u32 gb = bits(user[dst + size_t(row)]);
                    if (!on) {
                        if (gb != SENT) {
                            std::fprintf(stderr, "FAIL production cancelled destination touched active=%u tok=%d row=%d\n",
                                         active, tok, row);
                            std::exit(1);
                        }
                    } else if (gb != bits(yc[1 + size_t(tok) * size_t(N) + size_t(row)])) {
                        std::fprintf(stderr, "FAIL production cancel survivor parity active=%u tok=%d row=%d\n",
                                     active, tok, row);
                        std::exit(1);
                    }
                }
            }
            for (size_t gi = 0; gi < guard; ++gi) {
                check(bits(user[gi]) == SENT, "pre-guard sentinel");
                check(bits(user[user.size() - 1 - gi]) == SENT, "post-guard sentinel");
            }
        }
        g_cases++;
    }
    std::printf("PASS production N=1536 G=224 K=7168 S=2/S=4 patterns 6/7/4 + Ktail used=24 mode3 panel==control==oracle; S=4 midflight cancel all 16 subsets\n");
}

static void exhaustive_cancellation_small() {
    const int N = 65, G = 9, K = 257, guard = 8;
    constexpr u32 SENT = 0x7fc00001u;
    for (int S : {2, 4}) {
        Data base(N, G, K, 1, S);
        fill_differential(base, 6, 0xe0000u + u32(S * 7));
        prepare(base);
        fp_mode = 3;
        vector<float> stage, yc;
        check(run_panel_dispatch(base, stage, false) == 0, "cancel base panel");
        check(run_control(base, yc) == 0, "cancel base control");
        compare_vectors("cancel base panel vs control", base, 3, stage, yc);
        const size_t dstride = size_t(N) + guard;
        const u32 total = 1u << S;
        // Mid-flight cancellation: exhaustive active subsets.
        vector<float> user(guard + size_t(S) * dstride + guard, fp(SENT));
        for (u32 active = 0; active < total; ++active) {
            std::fill(user.begin(), user.end(), fp(SENT));
            for (int tok = 0; tok < S; ++tok) {
                if (!(active & (1u << tok))) continue;
                const size_t dst = guard + size_t(tok) * dstride;
                for (int row = 0; row < N; ++row)
                    user[dst + size_t(row)] = stage[1 + size_t(tok) * size_t(N) + size_t(row)];
            }
            for (int tok = 0; tok < S; ++tok) {
                const size_t dst = guard + size_t(tok) * dstride;
                const bool on = (active & (1u << tok)) != 0;
                for (int row = 0; row < N; ++row) {
                    const u32 gb = bits(user[dst + size_t(row)]);
                    if (!on) {
                        if (gb != SENT) {
                            std::fprintf(stderr, "FAIL cancel mid touched S=%d active=%u tok=%d row=%d\n",
                                         S, active, tok, row);
                            std::exit(1);
                        }
                    } else if (gb != bits(yc[1 + size_t(tok) * size_t(N) + size_t(row)])) {
                        std::fprintf(stderr, "FAIL cancel mid parity S=%d active=%u tok=%d row=%d\n",
                                     S, active, tok, row);
                        std::exit(1);
                    }
                }
            }
            for (size_t gi = 0; gi < guard; ++gi) {
                check(bits(user[gi]) == SENT, "mid pre-guard");
                check(bits(user[user.size() - 1 - gi]) == SENT, "mid post-guard");
            }
        }
        // Pre-start cancellation: exhaustive active subsets, survivors densely
        // rebuilt into S=2/S=4 panels + single-token A139 controls preserving
        // original order; cancelled identities absent from launches.
        const size_t wcodes = size_t(N) * size_t(G) * 16u;
        const size_t wscales = size_t(N) * size_t(G);
        for (u32 active = 0; active < total; ++active) {
            vector<int> surv;
            for (int tok = 0; tok < S; ++tok)
                if (active & (1u << tok)) surv.push_back(tok);
            const size_t ns = surv.size();
            if (ns == 0) continue;
            const size_t panel_tokens = (ns >= 2) ? ((ns / 2) * 2) : 0; // 2 or 4
            // Build rebuilt Data with S2 = panel_tokens (0 if ns==1; use 2-slot
            // dummy with 0 active? simpler: handle ns==1 via control only).
            if (panel_tokens == 0) {
                for (int tok : surv) {
                    check(tok >= 0 && tok < S, "single survivor identity");
                    for (int row = 0; row < N; ++row) {
                        const u32 want = bits(dense_oracle(base, tok, row));
                        const u32 got = bits(yc[1 + size_t(tok) * size_t(N) + size_t(row)]);
                        if ((want & 0x7fffffffu) >= 0x7f800000u || want != got) {
                            std::fprintf(stderr,
                                         "FAIL prestart single survivor oracle S=%d active=%u tok=%d row=%d\n",
                                         S, active, tok, row);
                            std::exit(1);
                        }
                    }
                }
                continue;
            }
            const int S2 = int(panel_tokens);
            Data d2(N, G, K, 1, S2);
            for (size_t i = 0; i < wcodes; ++i) d2.codes[i] = base.codes[i];
            for (size_t i = 0; i < wscales; ++i) d2.scales[i] = base.scales[i];
            vector<int> mapped;
            for (size_t s = 0; s < size_t(S2); ++s) {
                const int src = surv[s];
                mapped.push_back(src);
                for (int gi = 0; gi < G; ++gi) {
                    const size_t a0 = size_t(src) * size_t(G) + size_t(gi);
                    const size_t a1 = size_t(s) * size_t(G) + size_t(gi);
                    d2.mask[a1] = base.mask[a0];
                    d2.asc[a1] = base.asc[a0];
                    for (int j = 0; j < 32; ++j) d2.x[32 * a1 + j] = base.x[32 * a0 + j];
                }
            }
            prepare(d2);
            vector<float> y2;
            check(run_panel_dispatch(d2, y2, false) == 0, "prestart rebuilt panel");
            for (size_t s = 0; s < size_t(S2); ++s) {
                const int src = mapped[s];
                check(src != -1 && (active & (1u << src)) != 0, "cancelled absent from panel");
                for (int row = 0; row < N; ++row)
                    check(bits(y2[1 + size_t(s) * size_t(N) + size_t(row)]) ==
                              bits(yc[1 + size_t(src) * size_t(N) + size_t(row)]),
                          "prestart survivor parity");
            }
            // Any remaining single survivor runs on independent A139 control.
            for (size_t s = size_t(S2); s < ns; ++s) {
                const int src = surv[s];
                check(src >= 0 && src < S && (active & (1u << src)) != 0,
                      "single survivor active");
                for (int row = 0; row < N; ++row) {
                    const u32 want = bits(dense_oracle(base, src, row));
                    const u32 got = bits(yc[1 + size_t(src) * size_t(N) + size_t(row)]);
                    if ((want & 0x7fffffffu) >= 0x7f800000u || want != got) {
                        std::fprintf(stderr,
                                     "FAIL prestart single survivor oracle S=%d active=%u tok=%d row=%d\n",
                                     S, active, src, row);
                        std::exit(1);
                    }
                }
            }
            // Cancelled identities and destinations: rebuild commit into
            // disjoint guarded user destinations; cancelled stay sentinel.
            std::fill(user.begin(), user.end(), fp(SENT));
            for (size_t s = 0; s < size_t(S2); ++s) {
                const int dst_tok = mapped[s];
                const size_t dst = guard + size_t(dst_tok) * dstride;
                for (int row = 0; row < N; ++row)
                    user[dst + size_t(row)] = y2[1 + size_t(s) * size_t(N) + size_t(row)];
            }
            for (size_t s = size_t(S2); s < ns; ++s) {
                const int dst_tok = surv[s];
                const size_t dst = guard + size_t(dst_tok) * dstride;
                for (int row = 0; row < N; ++row)
                    user[dst + size_t(row)] =
                        yc[1 + size_t(dst_tok) * size_t(N) + size_t(row)];
            }
            for (int tok = 0; tok < S; ++tok) {
                const size_t dst = guard + size_t(tok) * dstride;
                const bool on = (active & (1u << tok)) != 0;
                for (int row = 0; row < N; ++row) {
                    const u32 gb = bits(user[dst + size_t(row)]);
                    if (!on) {
                        if (gb != SENT) {
                            std::fprintf(stderr,
                                         "FAIL prestart cancelled destination touched S=%d active=%u tok=%d row=%d\n",
                                         S, active, tok, row);
                            std::exit(1);
                        }
                    } else if (gb != bits(yc[1 + size_t(tok) * size_t(N) + size_t(row)])) {
                        std::fprintf(stderr,
                                     "FAIL prestart rebuilt destination parity S=%d active=%u tok=%d row=%d\n",
                                     S, active, tok, row);
                        std::exit(1);
                    }
                }
            }
            for (size_t gi = 0; gi < guard; ++gi) {
                check(bits(user[gi]) == SENT, "prestart pre-guard");
                check(bits(user[user.size() - 1 - gi]) == SENT, "prestart post-guard");
            }
            for (int tok = 0; tok < S; ++tok) {
                if (active & (1u << tok)) continue;
                check(std::find(surv.begin(), surv.end(), tok) == surv.end(),
                      "cancelled identity excluded");
            }
        }
        g_cases++;
    }
    std::printf("PASS exhaustive_cancellation S=2/S=4 all_subsets prestart_rebuild+midflight_commit guards_sentinels\n");
}

int main() {
    std::printf("D189 host strict FP replay: whole-expert 224-group W2 panel vs independent A139 paths\n");
    verify_geometry_and_header();
    union_witness();
    sign_case();
    preserve_case();
    tiny_case();
    controls_status();
    edges();
    preflight_drift();
    exhaustive_row_tails();
    exhaustive_k_tails();
    multi_panel_ties();
    differential_case(65, 9, 257, 2, 4, 6, 0x1111u, 0xFu, true);
    differential_case(125, 11, 330, 1, 2, 7, 0x2222u, 0xFu, true);
    differential_case(129, 10, 305, 1, 4, 4, 0x3333u, 0xFu, true);
    production_geometry();
    exhaustive_cancellation_small();
    std::printf("PASS bitwise cases=%lld rows=%lld panel==control==oracle\n", g_cases, g_rows);
    return 0;
}
