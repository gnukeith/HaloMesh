#pragma once
// BF12+CSR: Tier-0 100% bit-exact lossless BF16 weight container + gfx1151 wave32 decode spec.
//
// Codec (per tensor):
//   - lut[16]: top-15 exponent bytes (LUT[15]=0 reserved for code 15) packed LE in 4 u32
//     (4 SGPR in the kernel; byte q selects through v_perm_b32).
//   - sm plane: 1 B/weight = (sign<<7) | mant7, row stride k_pad = round_up(K,256)
//   - nib plane: 0.5 B/weight = 4-bit exp code, byte j = (code[2j+1]<<4)|code[2j]
//       code c<15 -> exp = lut[c]; code 15 -> +0.0 (sm=0) or outlier (sm=0, raw 16b CSR)
//   - CSR: u32 row_ptr[N+1] monotone, entries u32 = (bits<<16)|col (sorted col asc)
//     every non-+0 weight whose exponent is outside top-15 is stored verbatim.
//   Decode8 (8 weights = b64 sm + b32 nib):
//     2 nibble extractions + 2x emap16 (2 perm + mask/mul/lop3) + 2 interleave perms
//     + 4 sm mask + 4 bf perms + 4 e perms/shl + 4 or  = ~39 VALU / 8w (LUT in 4 SGPR)
//   Kernel contract: lane l decodes cols 8l..8l+7 -> LDS b128 -> step g reads col 32g+l
//     -> chain k=l+32g ascending, T=1..4 shared decode, tree 16,8,4,2,1 (LD318/observed).
//
// Canonical layout (all little-endian, base pointer >=8B aligned):
//   [0,128) header | row_ptr (4*(N+1), @128) | pad16 | csr (4*nnz, @csr_off)
//   | pad128 | sm (N*k_pad, @sm_off) | nib (N*k_pad/2, @nib_off) | total
// Header (128 B):
//   0 u32 magic 'B12C'=0x43323142 | 4 u16 ver=1 | 6 u16 flags=0
//   8 u32 N | 12 u32 K | 16 u32 k_pad | 20 u32 nnz
//   24..39 u32 lut[4] | 40 u32 row_ptr_off | 44 u32 csr_off
//   48 u32 sm_off | 52 u32 nib_off | 56 u64 total_bytes | 64..127 zero

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__HIPCC__)
#define BF12_HD __host__ __device__
#else
#define BF12_HD
#endif

namespace bf12_csr {

inline constexpr uint32_t kMagic = 0x43323142u; // "B12C" LE
inline constexpr uint16_t kVersion = 1u;
inline constexpr uint32_t kHeaderBytes = 128u;
inline constexpr uint32_t kTileK = 256u;
inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kWavesPerCta = 8u;
inline constexpr uint32_t kCtaThreads = kWavesPerCta * kWaveSize; // 256
inline constexpr uint32_t kMaxT = 4u;

// Sticky kernel error flags (same bit values as LD318).
inline constexpr uint32_t kErrNone = 0u;
inline constexpr uint32_t kErrInvalidDim = 1u << 0;
inline constexpr uint32_t kErrLaunchContract = 1u << 1;
inline constexpr uint32_t kErrNonFiniteWeight = 1u << 2;
inline constexpr uint32_t kErrNonFiniteInput = 1u << 3;
inline constexpr uint32_t kErrNonFiniteOutput = 1u << 4;

// Load-time container validator error bits.
enum ValErr : uint32_t {
    kValOk = 0u,
    kValTruncated = 1u << 0,
    kValMagic = 1u << 1,
    kValVersion = 1u << 2,
    kValFlags = 1u << 3,
    kValDims = 1u << 4,
    kValLayout = 1u << 5,
    kValAlign = 1u << 6,
    kValRowPtr = 1u << 7,
    kValCsrCol = 1u << 8,
    kValCsrOrder = 1u << 9,
};

// ---------- LE helpers ----------
inline void put16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
inline void put32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
inline void put64(uint8_t *p, uint64_t v) { std::memcpy(p, &v, 8); }
inline uint16_t get16(const uint8_t *p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t get32(const uint8_t *p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t get64(const uint8_t *p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

BF12_HD inline uint32_t round_up_u32(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}
BF12_HD inline uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
    return (n == 0u || d == 0u) ? 0u : (1u + (n - 1u) / d);
}
BF12_HD inline bool is_ptr_aligned(const void *p, size_t align) {
    return p != nullptr && align != 0u &&
           ((reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u);
}
inline uint64_t round_up_u64(uint64_t x, uint64_t a) {
    return ((x + a - 1ull) / a) * a;
}

// ---------- BF16 / FP32 scalar helpers ----------
BF12_HD inline uint32_t f32_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
BF12_HD inline float bits_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
BF12_HD inline float bf16_to_f32(uint16_t b) { return bits_f32(uint32_t(b) << 16); }
BF12_HD inline bool is_finite_f32(float f) {
    return (f32_bits(f) & 0x7F800000u) != 0x7F800000u;
}
BF12_HD inline bool is_finite_bf16(uint16_t b) {
    return (b & 0x7F80u) != 0x7F80u;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
BF12_HD inline float strict_f32_fma(float a, float b, float c) {
    float out;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(out) : "v"(a), "v"(b), "v"(c));
    return out;
}
BF12_HD inline float strict_f32_add(float a, float b) {
    float out;
    asm("v_add_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}
#else
inline float strict_f32_fma(float a, float b, float c) { return std::fmaf(a, b, c); }
inline float strict_f32_add(float a, float b) {
    volatile float s = a + b;
    return s;
}
#endif

// Exact RDNA v_perm_b32: bytes 0..3 from lo (sel 0..3), 4..7 from hi (sel 4..7),
// 12 -> 0x00, 13 -> 0xFF (sign-extend 8..11 unused here).
BF12_HD inline uint32_t perm32(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_perm(hi, lo, sel);
#else
    uint8_t in[8], out[4];
    std::memcpy(in, &lo, 4);
    std::memcpy(in + 4, &hi, 4);
    for (int j = 0; j < 4; ++j) {
        const uint32_t s = (sel >> (8 * j)) & 0xFFu;
        out[j] = s < 8u ? in[s] : (s == 12u ? uint8_t(0) : uint8_t(0xFF));
    }
    uint32_t r;
    std::memcpy(&r, out, 4);
    return r;
#endif
}

// Branch-free 4-code LUT lookup (codes c4 in 4 bytes -> exponents e4 in 4 bytes).
BF12_HD inline uint32_t emap16_4(uint32_t lut0, uint32_t lut1, uint32_t lut2,
                                 uint32_t lut3, uint32_t c4) {
    const uint32_t c7 = c4 & 0x07070707u;
    const uint32_t p01 = perm32(lut1, lut0, c7);
    const uint32_t p23 = perm32(lut3, lut2, c7);
    const uint32_t b3 = (c4 >> 3) & 0x01010101u;
    const uint32_t mask = b3 * 0xFFu;
    return (mask & p23) | (~mask & p01);
}

// Merge one dword of 4 exp bytes + 4 sm bytes into two BF16x2 words (little endian).
BF12_HD inline void merge_sm_exp(uint32_t sm4, uint32_t e4, uint32_t &w01, uint32_t &w23) {
    const uint32_t sm_m = sm4 & 0x7F7F7F7Fu;
    const uint32_t sm_s = sm4 & 0x80808080u;
    const uint32_t bf01 = perm32(sm_s, sm_m, 0x05010400u);
    const uint32_t bf23 = perm32(sm_s, sm_m, 0x07030602u);
    const uint32_t e01 = perm32(0u, e4, 0x0C010C00u) << 7;
    const uint32_t e23 = perm32(0u, e4, 0x0C030C02u) << 7;
    w01 = bf01 | e01;
    w23 = bf23 | e23;
}

// Decode 8 packed weights: sm_lo=sm[0..3], sm_hi=sm[4..7], nib4=4 bytes (8 nibbles).
BF12_HD inline void decode8(uint32_t sm_lo, uint32_t sm_hi, uint32_t nib4,
                            uint32_t lut0, uint32_t lut1, uint32_t lut2, uint32_t lut3,
                            uint32_t &w01, uint32_t &w23, uint32_t &w45, uint32_t &w67) {
    const uint32_t c_even = nib4 & 0x0F0F0F0Fu;
    const uint32_t c_odd = (nib4 >> 4) & 0x0F0F0F0Fu;
    const uint32_t e_even = emap16_4(lut0, lut1, lut2, lut3, c_even); // weights 0,2,4,6
    const uint32_t e_odd = emap16_4(lut0, lut1, lut2, lut3, c_odd);   // weights 1,3,5,7
    const uint32_t e03 = perm32(e_odd, e_even, 0x05010400u);         // w0,w1,w2,w3
    const uint32_t e47 = perm32(e_odd, e_even, 0x07030602u);         // w4,w5,w6,w7
    merge_sm_exp(sm_lo, e03, w01, w23);
    merge_sm_exp(sm_hi, e47, w45, w67);
}

// Exact 16,8,4,2,1 down-shift tree (matches observed.hpp reduce32).
inline float tree_reduce32(const float lanes[32]) {
    float v[32];
    for (uint32_t i = 0u; i < 32u; ++i) v[i] = lanes[i];
    for (uint32_t off = 16u; off != 0u; off >>= 1) {
        float nv[32];
        for (uint32_t l = 0u; l < 32u; ++l) nv[l] = strict_f32_add(v[l], v[l ^ off]);
        for (uint32_t l = 0u; l < 32u; ++l) v[l] = nv[l];
    }
    return v[0];
}

// ---------- Canonical layout / header / view ----------
struct Layout {
    uint32_t k_pad = 0u;
    uint32_t row_ptr_off = 0u, csr_off = 0u, sm_off = 0u, nib_off = 0u;
    uint64_t total_bytes = 0ull;
};

inline bool layout_for(uint32_t N, uint32_t K, uint32_t nnz, Layout &L) {
    if (N == 0u || K == 0u || K > 65535u || (K & 127u) != 0u) return false;
    const uint64_t kp = round_up_u64(uint64_t(K), uint64_t(kTileK));
    const uint64_t row_ptr_off = kHeaderBytes;
    const uint64_t csr_off = round_up_u64(row_ptr_off + (uint64_t(N) + 1ull) * 4ull, 16ull);
    const uint64_t sm_off = round_up_u64(csr_off + uint64_t(nnz) * 4ull, 128ull);
    const uint64_t nib_off = sm_off + uint64_t(N) * kp;
    const uint64_t total = nib_off + uint64_t(N) * (kp >> 1);
    if (csr_off > 0xFFFFFFFFull || sm_off > 0xFFFFFFFFull ||
        nib_off > 0xFFFFFFFFull || total > 0xFFFFFFFFull) {
        return false;
    }
    L.k_pad = static_cast<uint32_t>(kp);
    L.row_ptr_off = static_cast<uint32_t>(row_ptr_off);
    L.csr_off = static_cast<uint32_t>(csr_off);
    L.sm_off = static_cast<uint32_t>(sm_off);
    L.nib_off = static_cast<uint32_t>(nib_off);
    L.total_bytes = total;
    return true;
}

struct View {
    const uint8_t *base = nullptr;
    const uint8_t *sm = nullptr;      // [N, k_pad] u8
    const uint8_t *nib = nullptr;     // [N, k_pad/2] u8
    const uint32_t *row_ptr = nullptr; // [N+1] u32 monotone
    const uint32_t *csr = nullptr;     // [nnz] (bits<<16)|col
    uint32_t lut[4] = {0u, 0u, 0u, 0u};
    uint32_t n_rows = 0u, k_cols = 0u, k_pad = 0u, nnz = 0u;
    uint32_t row_ptr_off = 0u, csr_off = 0u, sm_off = 0u, nib_off = 0u;
};

// Load-time fail-closed validator: validates magic/version/flags/dims/canonical layout/
// alignment/truncation/row_ptr monotonicity/CSR col bounds+strict order. Zero hot-path cost.
inline uint32_t validate_container(const uint8_t *data, size_t len, View *out = nullptr) {
    if (out) *out = View{};
    if (!data || len < kHeaderBytes) return kValTruncated;
    if ((reinterpret_cast<uintptr_t>(data) & 7u) != 0u) return kValAlign;

    uint32_t err = kValOk;
    const uint32_t magic = get32(data + 0);
    const uint16_t version = get16(data + 4);
    const uint16_t flags = get16(data + 6);
    const uint32_t N = get32(data + 8);
    const uint32_t K = get32(data + 12);
    const uint32_t k_pad = get32(data + 16);
    const uint32_t nnz = get32(data + 20);
    uint32_t lut[4];
    for (uint32_t q = 0u; q < 4u; ++q) lut[q] = get32(data + 24u + 4u * q);
    const uint32_t row_ptr_off = get32(data + 40);
    const uint32_t csr_off = get32(data + 44);
    const uint32_t sm_off = get32(data + 48);
    const uint32_t nib_off = get32(data + 52);
    const uint64_t total_bytes = get64(data + 56);

    if (magic != kMagic) err |= kValMagic;
    if (version != kVersion) err |= kValVersion;
    if (flags != 0u) err |= kValFlags;
    for (uint32_t i = 64u; i < kHeaderBytes; ++i) {
        if (data[i] != 0u) err |= kValFlags;
    }
    if (N == 0u || K == 0u || K > 65535u || (K & 127u) != 0u) err |= kValDims;
    if (N != 0u && K != 0u && nnz > uint64_t(N) * uint64_t(K)) err |= kValLayout;
    Layout L{};
    if (err == kValOk && !layout_for(N, K, nnz, L)) err |= kValDims;
    if (err == kValOk) {
        if (k_pad != L.k_pad) err |= kValDims;
        if (row_ptr_off != L.row_ptr_off || csr_off != L.csr_off ||
            sm_off != L.sm_off || nib_off != L.nib_off) {
            err |= kValLayout;
        }
        if (total_bytes != L.total_bytes) err |= kValLayout;
        if (len < L.total_bytes) err |= kValTruncated;
        else if (len != L.total_bytes) err |= kValLayout;
    }
    if (err != kValOk) return err;

    // Row pointer table: u32[0]==0, monotone non-decreasing, u32[N]==nnz, all <= nnz.
    const uint8_t *rp = data + row_ptr_off;
    if (get32(rp) != 0u) err |= kValRowPtr;
    uint32_t prev = get32(rp);
    for (uint32_t i = 1u; i <= N; ++i) {
        const uint32_t cur = get32(rp + 4u * i);
        if (cur < prev || cur > nnz) err |= kValRowPtr;
        prev = cur;
    }
    if (get32(rp + 4u * N) != nnz) err |= kValRowPtr;
    if (err != kValOk) return err;

    // CSR entries: per row col < K and strictly increasing (also rejects duplicates).
    const uint8_t *csr = data + csr_off;
    for (uint32_t r = 0u; r < N; ++r) {
        const uint32_t b = get32(rp + 4u * r);
        const uint32_t e = get32(rp + 4u * (r + 1u));
        if (b > e || e > nnz) continue; // already flagged above
        uint32_t prev_col = 0u;
        bool first = true;
        for (uint32_t i = b; i < e; ++i) {
            const uint32_t ent = get32(csr + 4u * i);
            const uint32_t col = ent & 0xFFFFu;
            if (col >= K) err |= kValCsrCol;
            if (!first && col <= prev_col) err |= kValCsrOrder;
            prev_col = col;
            first = false;
        }
    }
    if (err != kValOk) return err;

    if (out) {
        View v{};
        v.base = data;
        v.sm = data + sm_off;
        v.nib = data + nib_off;
        v.row_ptr = reinterpret_cast<const uint32_t *>(data + row_ptr_off);
        v.csr = reinterpret_cast<const uint32_t *>(data + csr_off);
        for (uint32_t q = 0u; q < 4u; ++q) v.lut[q] = lut[q];
        v.n_rows = N;
        v.k_cols = K;
        v.k_pad = k_pad;
        v.nnz = nnz;
        v.row_ptr_off = row_ptr_off;
        v.csr_off = csr_off;
        v.sm_off = sm_off;
        v.nib_off = nib_off;
        *out = v;
    }
    return kValOk;
}

// ---------- Host encoder ----------
struct EncodeStats {
    uint32_t n_rows = 0u, k_cols = 0u, k_pad = 0u, nnz = 0u;
    uint64_t total_bytes = 0ull, raw_bytes = 0ull;
    uint64_t header_bytes = 0ull, row_ptr_bytes = 0ull, csr_bytes = 0ull;
    uint64_t sm_bytes = 0ull, nib_bytes = 0ull;
    uint64_t covered_weights = 0ull, outlier_weights = 0ull;
    uint8_t lut[16] = {};
    double bits_per_weight = 0.0;
};

inline std::vector<uint8_t> encode(const uint16_t *w, uint32_t N, uint32_t K,
                                   EncodeStats *st_out = nullptr) {
    if (!w || N == 0u || K == 0u || K > 65535u || (K & 127u) != 0u) {
        throw std::invalid_argument("BF12+CSR encode: require w!=null, N>0, K%128==0, K<=65535");
    }
    // 1. Tensor-wide top-15 exponent LUT; +0.0 (code15/sm0) is excluded from exp 0 count.
    std::array<uint64_t, 256> hist{};
    const size_t n = size_t(N) * size_t(K);
    uint64_t pos_zero = 0ull;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t v = w[i];
        hist[(v >> 7) & 0xFFu]++;
        if (v == 0u) ++pos_zero;
    }
    std::array<uint64_t, 256> h_eff = hist;
    h_eff[0] -= pos_zero;
    std::array<int, 256> order{};
    for (int i = 0; i < 256; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (h_eff[a] != h_eff[b]) return h_eff[a] > h_eff[b];
        return a < b;
    });
    uint8_t lut[16] = {};
    int inv[256];
    for (int &x : inv) x = 15;
    for (int c = 0; c < 15; ++c) {
        lut[c] = static_cast<uint8_t>(order[c]);
        inv[order[c]] = c;
    }
    lut[15] = 0u;

    // 2. Per-row CSR counts -> row_ptr.
    std::vector<uint32_t> row_ptr(size_t(N) + 1u, 0u);
    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t *wr = w + size_t(r) * size_t(K);
        uint32_t cnt = 0u;
        for (uint32_t k = 0u; k < K; ++k) {
            const uint16_t v = wr[k];
            const bool plus0 = (v == 0u);
            const uint32_t exp = (v >> 7) & 0xFFu;
            if (!plus0 && inv[exp] == 15) ++cnt;
        }
        row_ptr[r + 1u] = row_ptr[r] + cnt;
    }
    const uint32_t nnz = row_ptr[N];
    Layout L{};
    if (!layout_for(N, K, nnz, L)) {
        throw std::runtime_error("BF12+CSR encode: layout overflow");
    }

    std::vector<uint8_t> buf(size_t(L.total_bytes), 0u);
    put32(buf.data() + 0, kMagic);
    put16(buf.data() + 4, kVersion);
    put16(buf.data() + 6, 0u);
    put32(buf.data() + 8, N);
    put32(buf.data() + 12, K);
    put32(buf.data() + 16, L.k_pad);
    put32(buf.data() + 20, nnz);
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t packed = uint32_t(lut[4u * q]) | (uint32_t(lut[4u * q + 1u]) << 8) |
                                (uint32_t(lut[4u * q + 2u]) << 16) |
                                (uint32_t(lut[4u * q + 3u]) << 24);
        put32(buf.data() + 24u + 4u * q, packed);
    }
    put32(buf.data() + 40, L.row_ptr_off);
    put32(buf.data() + 44, L.csr_off);
    put32(buf.data() + 48, L.sm_off);
    put32(buf.data() + 52, L.nib_off);
    put64(buf.data() + 56, L.total_bytes);
    for (uint32_t r = 0u; r <= N; ++r) {
        put32(buf.data() + L.row_ptr_off + 4u * r, row_ptr[r]);
    }

    // 3. Planes + sorted CSR entries (natural ascending k per row).
    uint64_t outliers = 0ull;
    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t *wr = w + size_t(r) * size_t(K);
        uint8_t *smr = buf.data() + L.sm_off + size_t(r) * size_t(L.k_pad);
        uint8_t *nibr = buf.data() + L.nib_off + size_t(r) * size_t(L.k_pad / 2u);
        uint32_t ci = row_ptr[r];
        for (uint32_t k = 0u; k < K; ++k) {
            const uint16_t v = wr[k];
            const bool plus0 = (v == 0u);
            const uint32_t exp = (v >> 7) & 0xFFu;
            const uint8_t code = plus0 ? uint8_t(15) : uint8_t(inv[exp]);
            uint8_t sc = static_cast<uint8_t>(((v >> 15) << 7) | (v & 0x7Fu));
            if (code == 15u && !plus0) {
                const uint32_t ent = uint32_t(k) | (uint32_t(v) << 16);
                put32(buf.data() + L.csr_off + 4u * ci, ent);
                ++ci;
                ++outliers;
                sc = 0u;
            }
            smr[k] = sc;
            if ((k & 1u) == 0u) nibr[k >> 1] = code;
            else nibr[k >> 1] |= static_cast<uint8_t>(code << 4);
        }
        if (ci != row_ptr[r + 1u]) throw std::logic_error("BF12+CSR encode: csr count drift");
    }

    if (st_out) {
        EncodeStats st{};
        st.n_rows = N;
        st.k_cols = K;
        st.k_pad = L.k_pad;
        st.nnz = nnz;
        st.total_bytes = L.total_bytes;
        st.raw_bytes = uint64_t(N) * K * 2ull;
        st.header_bytes = kHeaderBytes;
        st.row_ptr_bytes = 4ull * (uint64_t(N) + 1ull);
        st.csr_bytes = 4ull * nnz;
        st.sm_bytes = uint64_t(N) * L.k_pad;
        st.nib_bytes = uint64_t(N) * (L.k_pad / 2u);
        st.covered_weights = uint64_t(N) * K - outliers;
        st.outlier_weights = outliers;
        std::memcpy(st.lut, lut, 16);
        st.bits_per_weight = double(L.total_bytes) * 8.0 / double(uint64_t(N) * K);
        *st_out = st;
    }
    return buf;
}

// ---------- Host exact decoder ----------
// Decode one row of K weights (un-padded) including CSR outlier patches.
inline void decode_row(const View &v, uint32_t row, uint16_t *out) {
    const uint8_t *smr = v.sm + size_t(row) * size_t(v.k_pad);
    const uint8_t *nibr = v.nib + size_t(row) * size_t(v.k_pad / 2u);
    for (uint32_t k = 0u; k < v.k_cols; k += 8u) {
        const uint32_t sm_lo = get32(smr + k);
        const uint32_t sm_hi = get32(smr + k + 4u);
        const uint32_t nib4 = get32(nibr + (k >> 1));
        uint32_t w01, w23, w45, w67;
        decode8(sm_lo, sm_hi, nib4, v.lut[0], v.lut[1], v.lut[2], v.lut[3],
                w01, w23, w45, w67);
        out[k + 0u] = static_cast<uint16_t>(w01 & 0xFFFFu);
        out[k + 1u] = static_cast<uint16_t>(w01 >> 16);
        out[k + 2u] = static_cast<uint16_t>(w23 & 0xFFFFu);
        out[k + 3u] = static_cast<uint16_t>(w23 >> 16);
        out[k + 4u] = static_cast<uint16_t>(w45 & 0xFFFFu);
        out[k + 5u] = static_cast<uint16_t>(w45 >> 16);
        out[k + 6u] = static_cast<uint16_t>(w67 & 0xFFFFu);
        out[k + 7u] = static_cast<uint16_t>(w67 >> 16);
    }
    const uint32_t b = v.row_ptr[row];
    const uint32_t e = v.row_ptr[row + 1u];
    for (uint32_t i = b; i < e; ++i) {
        const uint32_t ent = v.csr[i];
        const uint32_t col = ent & 0xFFFFu;
        if (col < v.k_cols) out[col] = static_cast<uint16_t>(ent >> 16);
    }
}

inline void decode_view(const View &v, uint16_t *out) {
    for (uint32_t r = 0u; r < v.n_rows; ++r) decode_row(v, r, out + size_t(r) * v.k_cols);
}

// Validates + decodes a container; returns validator error (0 ok).
inline uint32_t decode_container(const uint8_t *data, size_t len, uint16_t *out, size_t out_n) {
    View v{};
    const uint32_t err = validate_container(data, len, &v);
    if (err != kValOk) return err;
    if (out_n < size_t(v.n_rows) * size_t(v.k_cols)) return kErrInvalidDim;
    decode_view(v, out);
    return kValOk;
}

// ---------- Host reference matmul (exact LD318 / observed.hpp lane-tree contract) ----------
template <uint32_t MaxT>
inline uint32_t reference_matmul_raw(const uint16_t *w, const float *x, float *y,
                                     uint32_t N, uint32_t K, uint32_t T) {
    if (!w || !x || !y || N == 0u || K == 0u || T == 0u || T > MaxT) return kErrInvalidDim;
    uint32_t err = kErrNone;
    for (uint32_t t = 0u; t < T; ++t)
        for (uint32_t k = 0u; k < K; ++k)
            if (!is_finite_f32(x[size_t(t) * K + k])) err |= kErrNonFiniteInput;
    for (uint32_t row = 0u; row < N; ++row) {
        float lanes[MaxT][32] = {};
        const uint16_t *wr = w + size_t(row) * K;
        for (uint32_t base = 0u; base < K; base += 32u) {
            const uint32_t cnt = (K - base < 32u) ? (K - base) : 32u;
            for (uint32_t l = 0u; l < cnt; ++l) {
                const uint16_t wu = wr[base + l];
                if (!is_finite_bf16(wu)) {
                    err |= kErrNonFiniteWeight;
                    continue;
                }
                const float wf = bf16_to_f32(wu);
                for (uint32_t t = 0u; t < T; ++t) {
                    lanes[t][l] = strict_f32_fma(wf, x[size_t(t) * K + base + l], lanes[t][l]);
                }
            }
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const float total = tree_reduce32(lanes[t]);
            if (!is_finite_f32(total)) err |= kErrNonFiniteOutput;
            y[size_t(t) * N + row] = total;
        }
    }
    return err;
}

template <uint32_t MaxT>
inline uint32_t reference_matmul_view(const View &v, const float *x, float *y, uint32_t T) {
    if (!x || !y || v.n_rows == 0u || v.k_cols == 0u || T == 0u || T > MaxT ||
        !v.row_ptr || !v.csr || !v.sm || !v.nib) {
        return kErrInvalidDim;
    }
    const uint32_t N = v.n_rows, K = v.k_cols;
    uint32_t err = kErrNone;
    for (uint32_t t = 0u; t < T; ++t)
        for (uint32_t k = 0u; k < K; ++k)
            if (!is_finite_f32(x[size_t(t) * K + k])) err |= kErrNonFiniteInput;
    std::vector<uint16_t> row_w(K);
    for (uint32_t row = 0u; row < N; ++row) {
        decode_row(v, row, row_w.data());
        float lanes[MaxT][32] = {};
        for (uint32_t base = 0u; base < K; base += 32u) {
            const uint32_t cnt = (K - base < 32u) ? (K - base) : 32u;
            for (uint32_t l = 0u; l < cnt; ++l) {
                const uint16_t wu = row_w[base + l];
                if (!is_finite_bf16(wu)) {
                    err |= kErrNonFiniteWeight;
                    continue;
                }
                const float wf = bf16_to_f32(wu);
                for (uint32_t t = 0u; t < T; ++t) {
                    lanes[t][l] = strict_f32_fma(wf, x[size_t(t) * K + base + l], lanes[t][l]);
                }
            }
        }
        for (uint32_t t = 0u; t < T; ++t) {
            const float total = tree_reduce32(lanes[t]);
            if (!is_finite_f32(total)) err |= kErrNonFiniteOutput;
            y[size_t(t) * N + row] = total;
        }
    }
    return err;
}

template <uint32_t MaxT>
inline uint32_t reference_matmul_dispatch(const uint16_t *w, const float *x, float *y,
                                          uint32_t N, uint32_t K, uint32_t T) {
    if (T == 0u || T > MaxT) return kErrInvalidDim;
    if constexpr (MaxT == 1u) {
        return reference_matmul_raw<1u>(w, x, y, N, K, T);
    } else {
        switch (T) {
            case 1u: return reference_matmul_raw<1u>(w, x, y, N, K, T);
            case 2u: return reference_matmul_raw<2u>(w, x, y, N, K, T);
            case 3u: return reference_matmul_raw<3u>(w, x, y, N, K, T);
            default: return reference_matmul_raw<4u>(w, x, y, N, K, T);
        }
    }
}

} // namespace bf12_csr
