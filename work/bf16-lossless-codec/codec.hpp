// Self-contained, bit-exact BF16 weight codecs + container (C++20, no deps).
// 4 codecs:
//   BF12CSR : top-15 exponent LUT (4b) + sign/mantissa (8b) + per-block CSR outliers
//   ZP12    : calibrated bias/mode Zero-Plane 12+4 (lo8 + mid4, sparse hi4 lines)
//   ZIP3    : HMZ3-style 3 exponent bit-planes + 8-bit escape stream (7-exp window)
//   DF11    : canonical length-limited Huffman on exponents + raw sign/mantissa
// All block codecs fall back per 4K-weight superblock, and a whole-tensor raw
// fallback caps worst-case expansion at 64 bytes.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

namespace bfl {

constexpr uint32_t kBlockWeights = 4096;
constexpr uint32_t kHeaderBytes = 64;
constexpr uint32_t kMagic = 0x31434642u; // "BFC1"

enum class Codec : uint8_t { Raw = 0, BF12CSR = 1, ZP12 = 2, ZIP3 = 3, DF11 = 4 };
inline const char* codec_name(Codec c) {
    switch (c) {
        case Codec::Raw: return "RAW";
        case Codec::BF12CSR: return "BF12+CSR";
        case Codec::ZP12: return "ZP12+sparse";
        case Codec::ZIP3: return "ZIP3+HBM3";
        case Codec::DF11: return "DF11-Huff";
    }
    return "?";
}

struct EncodeOptions {
    bool force_compressed = false; // disable raw fallback (exhaustive / adversarial proof)
    bool tensor_raw_fallback = true;
    float zp_min_zero_line_frac = 0.85f;
    bool force_zp_calib = false;
    uint8_t zp_bias = 4;
    uint8_t zp_mode = 7;
};

struct Stats {
    uint64_t bytes = 0;
    double bits_per_weight = 16.0;
    bool tensor_raw = false;
    uint32_t raw_blocks = 0;
    uint32_t total_blocks = 0;
    // distribution diagnostics
    double zp_line_zero_frac = 0.0;
    double zp_elem_zero_frac = 0.0;
    uint64_t zp_bias_hist[16] = {};
    uint64_t zp_mode_hist[16] = {};
    uint64_t bf12_outliers = 0;
    uint64_t zip3_escapes = 0;
    uint8_t zip3_first = 0;
    uint8_t df11_max_len = 0;
    double df11_exp_entropy = 0.0;
};

// ---------- little-endian helpers ----------
inline void put16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
inline void put32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
inline uint16_t get16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
inline uint32_t get32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint32_t perm32(uint32_t hi, uint32_t lo, uint32_t sel) {
    // Hardware v_perm_b32 semantics: bytes 0..3 from lo, 4..7 from hi, 12=0, 13=0xff.
    uint8_t in[8], out[4];
    std::memcpy(in, &lo, 4);
    std::memcpy(in + 4, &hi, 4);
    for (int j = 0; j < 4; ++j) {
        uint32_t s = (sel >> (8 * j)) & 0xFF;
        out[j] = s < 8 ? in[s] : (s == 12 ? 0 : 0xFF);
    }
    uint32_t r;
    std::memcpy(&r, out, 4);
    return r;
}

struct Header {
    Codec codec;
    uint8_t flags;
    uint32_t n;
    uint32_t n_blocks;
    uint32_t payload_bytes;
    uint32_t raw_bytes;
};
inline void write_header(uint8_t* p, Codec c, uint8_t flags, uint32_t n,
                         uint32_t n_blocks, uint32_t payload_bytes) {
    std::memset(p, 0, kHeaderBytes);
    put32(p + 0, kMagic);
    p[4] = 1;
    p[5] = static_cast<uint8_t>(c);
    p[6] = flags;
    p[7] = 0;
    put32(p + 8, n);
    put32(p + 12, kBlockWeights);
    put32(p + 16, n_blocks);
    put32(p + 20, payload_bytes);
    put32(p + 24, static_cast<uint32_t>(n * 2));
}
inline Header read_header(const uint8_t* p, size_t len) {
    if (len < kHeaderBytes || get32(p) != kMagic) throw std::runtime_error("bad container magic");
    if (p[4] != 1 || p[5] > 4) throw std::runtime_error("bad container version/codec");
    Header h{static_cast<Codec>(p[5]), p[6], get32(p + 8), get32(p + 16), get32(p + 20),
             get32(p + 24)};
    if (h.n % kBlockWeights != 0 || h.n_blocks != h.n / kBlockWeights)
        throw std::runtime_error("bad block geometry");
    if (get32(p + 12) != kBlockWeights || uint64_t(kHeaderBytes) + h.payload_bytes != len)
        throw std::runtime_error("bad container length");
    return h;
}

// ============================================================================
// BF12+CSR
// ============================================================================
// sm byte = (sign<<7)|mant7; nibble code c<15 -> exp=LUT[c]; c==15:
//   sm!=0 -> +0.0 ; sm==0 -> outlier (raw 16b from CSR list).
// +0.0 is always encoded as code15, sm=0. Everything else whose exponent is
// not in LUT[0..14] (including -0.0/subnormals exp=0) is a CSR outlier.
struct BF12Codec {
    static inline uint32_t spread4(uint32_t x) {
        uint32_t t = (x | (x << 8)) & 0x00FF00FFu;
        return (t | (t << 4)) & 0x0F0F0F0Fu;
    }
    // GPU reference on RDNA3.5: ~21 VALU / 4 weights (spread nibbles to bytes,
    // 2x v_perm_b32 LUT, lop3 high-nibble select, 2x v_perm_b32 interleave).
    static inline void decode4(uint32_t sm4, uint32_t nib4, const uint32_t lut[4],
                               uint32_t& out0, uint32_t& out1) {
        uint32_t cb = spread4(nib4 & 0xFFFFu);
        uint32_t sel3 = cb & 0x07070707u;
        uint32_t lo4 = perm32(lut[1], lut[0], sel3);
        uint32_t hi4 = perm32(lut[3], lut[2], sel3);
        uint32_t flag = ((cb & 0x08080808u) + 0x78787878u) & 0x80808080u;
        uint32_t cb3 = flag >> 7;
        uint32_t mask4 = cb3 * 0xFFu;
        uint32_t e4 = (mask4 & hi4) | (~mask4 & lo4);
        uint32_t sm_m = sm4 & 0x7F7F7F7Fu;
        uint32_t sm_s = sm4 & 0x80808080u;
        uint32_t bf01 = perm32(sm_s, sm_m, 0x05010400u);
        uint32_t bf23 = perm32(sm_s, sm_m, 0x07030602u);
        uint32_t e01 = perm32(0u, e4, 0x0C010C00u) << 7;
        uint32_t e23 = perm32(0u, e4, 0x0C030C02u) << 7;
        out0 = bf01 | e01;
        out1 = bf23 | e23;
    }

    static std::vector<uint8_t> encode(const uint16_t* w, size_t n, Stats& st,
                                       EncodeOptions opt) {
        const size_t nb = n / kBlockWeights;
        uint64_t hist[256] = {};
        for (size_t i = 0; i < n; ++i) hist[(w[i] >> 7) & 0xFF]++;
        // +0.0 never needs a LUT slot (code15/sm0 is +0.0).
        uint64_t h_eff[256];
        std::memcpy(h_eff, hist, sizeof(hist));
        uint64_t pos_zero = 0;
        for (size_t i = 0; i < n; ++i) pos_zero += (w[i] == 0);
        h_eff[0] -= pos_zero;
        std::array<int, 256> order{};
        for (int i = 0; i < 256; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            if (h_eff[a] != h_eff[b]) return h_eff[a] > h_eff[b];
            return a < b;
        });
        uint8_t lut[16] = {};
        int inv[256];
        std::fill(std::begin(inv), std::end(inv), 15);
        for (int c = 0; c < 15; ++c) {
            lut[c] = static_cast<uint8_t>(order[c]);
            inv[order[c]] = c;
        }
        lut[15] = 0;

        // Pass 1: count outliers per block; CSR is per block.
        std::vector<uint16_t> bflags(nb, 0), bnnz(nb, 0);
        uint64_t total_out = 0;
        for (size_t b = 0; b < nb; ++b) {
            size_t cnt = 0;
            for (uint32_t j = 0; j < kBlockWeights; ++j) {
                uint16_t v = w[b * kBlockWeights + j];
                int exp = (v >> 7) & 0xFF;
                bool zero = (v == 0);
                int code = zero ? 15 : inv[exp];
                if (code == 15 && !zero) ++cnt;
            }
            bnnz[b] = static_cast<uint16_t>(cnt);
            total_out += cnt;
            bool raw = !opt.force_compressed && (cnt * 4 + 6144 + 2 > 8192);
            bflags[b] = raw ? 1 : 0;
        }
        st.bf12_outliers = total_out;

        // Layout: 16B LUT | 8B * nb table | blocks.
        const size_t table_off = 16;
        size_t data_off = table_off + 8 * nb;
        std::vector<uint8_t> payload(data_off, 0);
        std::memcpy(payload.data(), lut, 16);
        std::vector<uint8_t> body;
        std::vector<uint32_t> offsets(nb);
        uint32_t lut_u32[4];
        for (int q = 0; q < 4; ++q) {
            lut_u32[q] = uint32_t(lut[4 * q]) | (uint32_t(lut[4 * q + 1]) << 8) |
                         (uint32_t(lut[4 * q + 2]) << 16) |
                         (uint32_t(lut[4 * q + 3]) << 24);
        }
        (void)lut_u32;
        for (size_t b = 0; b < nb; ++b) {
            offsets[b] = static_cast<uint32_t>(payload.size());
            if (bflags[b]) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(w + b * kBlockWeights);
                payload.insert(payload.end(), src, src + kBlockWeights * 2);
                continue;
            }
            // A block that was counted raw in pass 1 but has force_compressed is fine.
            uint8_t sm[kBlockWeights], codes[kBlockWeights / 2];
            std::vector<uint32_t> outl;
            outl.reserve(bnnz[b]);
            for (uint32_t j = 0; j < kBlockWeights; ++j) {
                uint16_t v = w[b * kBlockWeights + j];
                int exp = (v >> 7) & 0xFF;
                bool zero = (v == 0);
                uint8_t sc = static_cast<uint8_t>(((v >> 15) << 7) | (v & 0x7F));
                uint8_t code = zero ? 15 : static_cast<uint8_t>(inv[exp]);
                if (code == 15 && !zero) {
                    outl.push_back((uint32_t(j) << 16) | v);
                    sc = 0; // predication zeroes sm on outlier; CSR overwrites later
                }
                sm[j] = sc;
                if ((j & 1) == 0) codes[j / 2] = code;
                else codes[j / 2] |= static_cast<uint8_t>(code << 4);
            }
            payload.insert(payload.end(), sm, sm + kBlockWeights);
            payload.insert(payload.end(), codes, codes + kBlockWeights / 2);
            for (uint32_t e : outl) {
                uint8_t ent[4];
                put16(ent, static_cast<uint16_t>(e >> 16));
                put16(ent + 2, static_cast<uint16_t>(e & 0xFFFF));
                payload.insert(payload.end(), ent, ent + 4);
            }
        }
        // Patch table.
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* t = payload.data() + table_off + 8 * b;
            put32(t, offsets[b]);
            put16(t + 4, bnnz[b]);
            t[6] = static_cast<uint8_t>(bflags[b]);
            t[7] = 0;
        }
        st.raw_blocks = static_cast<uint32_t>(std::count(bflags.begin(), bflags.end(), 1));
        return payload;
    }

    static void decode_unchecked(const uint8_t* payload, uint32_t nb, uint16_t* out) {
        const uint32_t lut[4] = {get32(payload), get32(payload + 4), get32(payload + 8),
                                 get32(payload + 12)};
        const size_t table_off = 16;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* t = payload + table_off + 8 * b;
            uint32_t off = get32(t);
            uint16_t nnz = get16(t + 4);
            uint8_t flags = t[6];
            uint16_t* dst = out + size_t(b) * kBlockWeights;
            if (flags & 1) {
                std::memcpy(dst, payload + off, kBlockWeights * 2);
                continue;
            }
            const uint8_t* base = payload + off;
            const uint8_t* sm = base;
            const uint8_t* codes = base + kBlockWeights;
            const uint8_t* csr = base + kBlockWeights + kBlockWeights / 2;
            // 8 weights per iteration, decode4 twice.
            for (uint32_t j = 0; j < kBlockWeights; j += 8) {
                uint32_t s0 = get32(sm + j);
                uint32_t s1 = get32(sm + j + 4);
                uint32_t c0 = get32(codes + j / 2);
                uint32_t w0, w1, w2, w3;
                decode4(s0, c0 & 0xFFFFu, lut, w0, w1);
                decode4(s1, c0 >> 16, lut, w2, w3);
                uint32_t pair[4] = {w0, w1, w2, w3};
                std::memcpy(dst + j, pair, 16);
            }
            for (uint16_t k = 0; k < nnz; ++k) {
                uint16_t pos = get16(csr + 4 * k);
                uint16_t bits = get16(csr + 4 * k + 2);
                if (pos >= kBlockWeights) throw std::runtime_error("BF12 CSR pos OOB");
                dst[pos] = bits;
            }
        }
    }
};

// ============================================================================
// ZP12: calibrated bias/mode Zero-Plane 12+4, sparse hi4 lines (RDNA, no L2 ROP)
// ============================================================================
struct ZP12Codec {
    // CUDA unpack2_fast_gen (10-14 VALU/pair) / unpack2_full_gen.
    static inline void unpack2_fast(uint32_t lo16, uint32_t mid8, uint32_t base32,
                                    uint32_t& w) {
        uint32_t lo_sp = (lo16 & 0x00FFu) | ((lo16 & 0xFF00u) << 8);
        uint32_t m_sp = ((mid8 & 0x07u) << 8) | ((mid8 & 0x70u) << 20);
        uint32_t s_sp = ((mid8 & 0x08u) << 12) | ((mid8 & 0x80u) << 24);
        w = (base32 + (m_sp | lo_sp)) | s_sp;
    }
    static inline void unpack2_full(uint32_t lo16, uint32_t mid8, uint32_t hi8,
                                    uint32_t bias_sh, uint32_t mode, uint32_t& w01) {
        uint32_t h0 = (hi8 & 0x0Fu) ^ mode;
        uint32_t h1 = ((hi8 >> 4) & 0x0Fu) ^ mode;
        uint32_t w0_sh = (h0 << 11) | ((mid8 & 0x07u) << 8) | (lo16 & 0xFFu);
        uint32_t w1_sh = (h1 << 11) | (((mid8 >> 4) & 0x07u) << 8) | ((lo16 >> 8) & 0xFFu);
        uint32_t w0 = ((w0_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x08u) << 12);
        uint32_t w1 = ((w1_sh - bias_sh) & 0x7FFFu) | ((mid8 & 0x80u) << 8);
        w01 = w0 | (w1 << 16);
    }
    static inline uint32_t base32_of(uint8_t mode, uint8_t bias) {
        uint32_t b16 = (uint32_t(mode) << 11) - (uint32_t(bias) << 7);
        return b16 | (b16 << 16);
    }

    static void calibrate_block(const uint16_t* wb, uint8_t& best_b, uint8_t& best_m,
                                uint32_t& best_mask, uint32_t& best_ze) {
        best_b = 4;
        best_m = 7;
        best_mask = 0;
        best_ze = 0;
        int best_zl = -1;
        for (int bias = 0; bias < 16; ++bias) {
            uint32_t bsh = uint32_t(bias) << 7;
            int zl_by_mode[16] = {};
            uint32_t ze_by_mode[16] = {};
            uint32_t mask_by_mode[16] = {};
            for (int line = 0; line < 16; ++line) {
                int uniform = -1;
                bool all_same = true;
                for (int j = 0; j < 256; ++j) {
                    uint32_t v = wb[line * 256 + j];
                    uint32_t ms = ((v & 0x7FFFu) + bsh) & 0x7FFFu;
                    uint32_t hi = (ms >> 11) & 15u;
                    if (j == 0) uniform = int(hi);
                    else if (int(hi) != uniform) all_same = false;
                    ze_by_mode[hi]++;
                }
                if (all_same && uniform >= 0) {
                    zl_by_mode[uniform]++;
                    mask_by_mode[uniform] |= (1u << line);
                }
            }
            for (int m = 1; m < 16; ++m) {
                if (zl_by_mode[m] > best_zl ||
                    (zl_by_mode[m] == best_zl && ze_by_mode[m] > best_ze)) {
                    best_zl = zl_by_mode[m];
                    best_b = static_cast<uint8_t>(bias);
                    best_m = static_cast<uint8_t>(m);
                    best_ze = ze_by_mode[m];
                    best_mask = mask_by_mode[m];
                }
            }
        }
    }

    static std::vector<uint8_t> encode(const uint16_t* w, size_t n, Stats& st,
                                       EncodeOptions opt) {
        const size_t nb = n / kBlockWeights;
        const size_t table_off = 0; // no extra header; table at payload start
        std::vector<uint8_t> payload(12 * nb, 0);
        uint64_t total_lines = 0, zero_lines = 0, zero_elems = 0;
        uint32_t raw_blocks = 0;
        for (size_t b = 0; b < nb; ++b) {
            const uint16_t* wb = w + b * kBlockWeights;
            uint8_t bias, mode;
            uint32_t line_mask = 0, ze = 0;
            if (opt.force_zp_calib) {
                bias = opt.zp_bias;
                mode = opt.zp_mode;
                uint32_t bsh = uint32_t(bias) << 7;
                for (int line = 0; line < 16; ++line) {
                    bool all_same = true;
                    uint32_t first_h = 0;
                    for (int j = 0; j < 256; ++j) {
                        uint32_t v = wb[line * 256 + j];
                        uint32_t ms = ((v & 0x7FFFu) + bsh) & 0x7FFFu;
                        uint32_t hi = (ms >> 11) & 15u;
                        if (hi == mode) ++ze;
                        if (j == 0) first_h = hi;
                        else if (hi != first_h) all_same = false;
                    }
                    if (all_same && first_h == mode) line_mask |= (1u << line);
                }
            } else {
                calibrate_block(wb, bias, mode, line_mask, ze);
            }
            uint32_t stored_lines = 16 - __builtin_popcount(line_mask);
            bool raw = false;
            if (!opt.force_compressed) {
                double zfrac = double(16 - stored_lines) / 16.0;
                if (zfrac < opt.zp_min_zero_line_frac || 4096 + 2048 + 128 * stored_lines >= 8192)
                    raw = true;
            }
            st.zp_bias_hist[bias]++;
            st.zp_mode_hist[mode]++;
            // For stats on raw blocks we still count calibration; for compressed exact:
            if (!raw) {
                total_lines += 16;
                zero_lines += (16 - stored_lines);
                zero_elems += ze;
            }
            uint32_t off = static_cast<uint32_t>(payload.size());
            uint8_t* t = payload.data() + table_off + 12 * b;
            put32(t, off);
            t[4] = bias;
            t[5] = mode;
            t[6] = raw ? 1 : 0;
            t[7] = 0;
            put16(t + 8, static_cast<uint16_t>(line_mask));
            put16(t + 10, static_cast<uint16_t>(ze > 65535 ? 65535 : ze));
            if (raw) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(wb);
                payload.insert(payload.end(), src, src + 8192);
                raw_blocks++;
                continue;
            }
            std::vector<uint8_t> lo8(kBlockWeights);
            std::vector<uint8_t> mid4(kBlockWeights / 2);
            uint32_t bsh = uint32_t(bias) << 7;
            // hi4 line buffer 256 nibbles = 128B only for lines where any h!=mode
            std::vector<uint8_t> hi4;
            hi4.reserve(128 * stored_lines);
            for (int line = 0; line < 16; ++line) {
                uint8_t hline[128] = {};
                bool any = false;
                for (int j = 0; j < 256; ++j) {
                    uint32_t idx = line * 256 + j;
                    uint16_t v = wb[idx];
                    uint32_t ms = ((v & 0x7FFFu) + bsh) & 0x7FFFu;
                    lo8[idx] = static_cast<uint8_t>(ms & 0xFF);
                    uint8_t nib = static_cast<uint8_t>(((ms >> 8) & 7u) | ((v >> 12) & 8u));
                    if ((idx & 1) == 0) mid4[idx / 2] = nib;
                    else mid4[idx / 2] |= nib << 4;
                    uint8_t h = static_cast<uint8_t>(((ms >> 11) & 15u) ^ mode);
                    if (j & 1) hline[j / 2] |= h << 4;
                    else hline[j / 2] = h;
                    if (h != 0) any = true;
                }
                if (any) hi4.insert(hi4.end(), hline, hline + 128);
            }
            payload.insert(payload.end(), lo8.begin(), lo8.end());
            payload.insert(payload.end(), mid4.begin(), mid4.end());
            payload.insert(payload.end(), hi4.begin(), hi4.end());
        }
        st.zp_line_zero_frac = total_lines ? double(zero_lines) / total_lines : 0.0;
        st.zp_elem_zero_frac = total_lines ? double(zero_elems) / (total_lines * 256.0) : 0.0;
        st.raw_blocks = raw_blocks;
        return payload;
    }

    static void decode_unchecked(const uint8_t* payload, uint32_t nb, uint16_t* out) {
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* t = payload + 12 * b;
            uint32_t off = get32(t);
            uint8_t bias = t[4], mode = t[5], flags = t[6];
            uint16_t line_mask = get16(t + 8);
            uint16_t* dst = out + size_t(b) * kBlockWeights;
            if (flags & 1) {
                std::memcpy(dst, payload + off, 8192);
                continue;
            }
            const uint8_t* base = payload + off;
            const uint8_t* lo8 = base;
            const uint8_t* mid4 = base + kBlockWeights;
            const uint8_t* hi_sparse = base + kBlockWeights + kBlockWeights / 2;
            const uint32_t bias_sh = uint32_t(bias) << 7;
            const uint32_t base32 = base32_of(mode, bias);
            // sparse line cursor; line_mask bit == 1 => hi4 line ALL ZERO (h==mode)
            for (int line = 0; line < 16; ++line) {
                bool zero_line = (line_mask >> line) & 1;
                const uint8_t* hi = nullptr;
                if (!zero_line) {
                    hi = hi_sparse;
                    hi_sparse += 128;
                }
                // lane j0..255: 8 weights/lane -> 32 lanes. Decode per 8 weights.
                for (int lane = 0; lane < 32; ++lane) {
                    int j = line * 256 + lane * 8;
                    const uint8_t* lp = lo8 + j;
                    const uint8_t* mp = mid4 + j / 2;
                    uint32_t l0 = get32(lp), l1 = get32(lp + 4);
                    uint32_t m0 = get32(mp);
                    uint32_t r[4];
                    if (zero_line) {
                        uint32_t lo16s[4] = {l0 & 0xFFFFu, l0 >> 16, l1 & 0xFFFFu, l1 >> 16};
                        uint8_t mids[4] = {uint8_t(m0), uint8_t(m0 >> 8), uint8_t(m0 >> 16),
                                           uint8_t(m0 >> 24)};
                        for (int q = 0; q < 4; ++q)
                            unpack2_fast(lo16s[q], mids[q], base32, r[q]);
                    } else {
                        uint32_t h0 = get32(hi + lane * 4);
                        const uint8_t* hp = reinterpret_cast<const uint8_t*>(&h0);
                        uint32_t lo16s[4] = {l0 & 0xFFFFu, l0 >> 16, l1 & 0xFFFFu, l1 >> 16};
                        uint8_t mids[4] = {uint8_t(m0), uint8_t(m0 >> 8), uint8_t(m0 >> 16),
                                           uint8_t(m0 >> 24)};
                        uint8_t his[4] = {hp[0], hp[1], hp[2], hp[3]};
                        for (int q = 0; q < 4; ++q)
                            unpack2_full(lo16s[q], mids[q], his[q], bias_sh, mode, r[q]);
                    }
                    std::memcpy(dst + j, r, 16);
                }
            }
        }
    }
};

// ============================================================================
// ZIP3 / HMZ3: 3 exponent bit-planes (7-value window) + 8-bit escapes
// Matches kernels/hip/packed.hpp unzip8 layout: per 32 weights 32B sm,
// 3x u32 planes, u16 local escape prefix; escapes packed after.
// ============================================================================
struct ZIP3Codec {
    static inline uint32_t spread4(uint32_t plane, uint32_t shift) {
        return (((plane >> shift) & 15u) * 0x00204081u) & 0x01010101u;
    }

    static std::vector<uint8_t> encode(const uint16_t* w, size_t n, Stats& st,
                                       EncodeOptions opt) {
        const size_t nb = n / kBlockWeights;
        uint64_t hist[256] = {};
        for (size_t i = 0; i < n; ++i) hist[(w[i] >> 7) & 0xFF]++;
        int best_s = 0;
        uint64_t best_cov = 0;
        for (int s = 0; s <= 249; ++s) {
            uint64_t cov = 0;
            for (int k = 0; k < 7; ++k) cov += hist[s + k];
            if (cov > best_cov) {
                best_cov = cov;
                best_s = s;
            }
        }
        uint8_t first = static_cast<uint8_t>(best_s);
        st.zip3_first = first;
        st.zip3_escapes = n - best_cov;

        const size_t table_off = 4; // first byte + 3 pad
        std::vector<uint8_t> payload(4 + 8 * nb, 0);
        payload[0] = first;
        uint32_t raw_blocks = 0;
        for (size_t b = 0; b < nb; ++b) {
            const uint16_t* wb = w + b * kBlockWeights;
            uint8_t sm[kBlockWeights];
            uint8_t esc[kBlockWeights];
            uint16_t esc_n = 0;
            uint32_t planes[kBlockWeights / 32][3] = {};
            uint16_t prefix[kBlockWeights / 32] = {};
            for (uint32_t ch = 0; ch < kBlockWeights / 32; ++ch) {
                prefix[ch] = esc_n;
                for (uint32_t j = 0; j < 32; ++j) {
                    uint16_t v = wb[ch * 32 + j];
                    uint32_t idx = ch * 32 + j;
                    sm[idx] = static_cast<uint8_t>(((v >> 15) << 7) | (v & 0x7F));
                    int exp = (v >> 7) & 0xFF;
                    int code = exp >= first && exp <= first + 6 ? exp - first : 7;
                    if (code == 7) esc[esc_n++] = static_cast<uint8_t>(exp);
                    uint32_t bit = 1u << j;
                    if (code & 1) planes[ch][0] |= bit;
                    if (code & 2) planes[ch][1] |= bit;
                    if (code & 4) planes[ch][2] |= bit;
                }
            }
            // raw fallback when sparse block no longer beats 8 KiB raw
            bool raw = !opt.force_compressed && (4096 + 1536 + 256 + esc_n >= 8192);
            uint32_t off = static_cast<uint32_t>(payload.size());
            uint8_t* t = payload.data() + table_off + 8 * b;
            put32(t, off);
            put16(t + 4, esc_n);
            t[6] = raw ? 1 : 0;
            t[7] = 0;
            if (raw) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(wb);
                payload.insert(payload.end(), src, src + 8192);
                raw_blocks++;
                continue;
            }
            payload.insert(payload.end(), sm, sm + kBlockWeights);
            const uint8_t* pp = reinterpret_cast<const uint8_t*>(planes);
            payload.insert(payload.end(), pp, pp + sizeof(planes));
            const uint8_t* pr = reinterpret_cast<const uint8_t*>(prefix);
            payload.insert(payload.end(), pr, pr + sizeof(prefix));
            payload.insert(payload.end(), esc, esc + esc_n);
        }
        st.raw_blocks = raw_blocks;
        return payload;
    }

    static void decode_unchecked(const uint8_t* payload, uint32_t nb, uint16_t* out) {
        const uint8_t first = payload[0];
        const size_t table_off = 4;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* t = payload + table_off + 8 * b;
            uint32_t off = get32(t);
            uint16_t n_esc = get16(t + 4);
            uint8_t flags = t[6];
            uint16_t* dst = out + size_t(b) * kBlockWeights;
            if (flags & 1) {
                std::memcpy(dst, payload + off, 8192);
                continue;
            }
            const uint8_t* base = payload + off;
            const uint8_t* sm = base;
            const uint8_t* pbytes = base + kBlockWeights;
            const uint8_t* pref = pbytes + (kBlockWeights / 32) * 12;
            const uint8_t* esc = pref + (kBlockWeights / 32) * 2;
            (void)n_esc;
            for (uint32_t ch = 0; ch < kBlockWeights / 32; ++ch) {
                uint32_t a = get32(pbytes + ch * 12 + 0);
                uint32_t bb = get32(pbytes + ch * 12 + 4);
                uint32_t c = get32(pbytes + ch * 12 + 8);
                uint32_t mask = a & bb & c;
                uint16_t ep = get16(pref + 2 * ch);
                // 4 sub-groups of 8 weights (lane x 8==lane*8 within 32-block)
                for (uint32_t g = 0; g < 4; ++g) {
                    uint32_t shift = g * 8;
                    // h=0: weights shift+0..3 ; h=1: shift+4..7
                    for (uint32_t h = 0; h < 2; ++h) {
                        uint32_t sh = shift + 4 * h;
                        uint32_t codes = spread4(a & ~mask, sh) | (spread4(bb, sh) << 1) |
                                         (spread4(c, sh) << 2);
                        uint32_t e = uint32_t(first) * 0x01010101u + codes;
                        uint32_t ehit = e;
                        for (uint32_t q = 0; q < 4; ++q) {
                            uint32_t pos = sh + q;
                            if ((mask >> pos) & 1u) {
                                uint32_t rank = __builtin_popcount(mask & ((1u << pos) - 1));
                                uint8_t exp = esc[ep + rank];
                                ehit = (ehit & ~(0xFFu << (8 * q))) |
                                       (uint32_t(exp) << (8 * q));
                            }
                        }
                        uint32_t s = get32(sm + ch * 32 + sh);
                        uint32_t lo = (s & 0x7F7F7F7Fu) | ((ehit << 7) & 0x80808080u);
                        uint32_t hi = (s & 0x80808080u) | ((ehit >> 1) & 0x7F7F7F7Fu);
                        uint32_t r0 = perm32(hi, lo, 0x05010400u);
                        uint32_t r1 = perm32(hi, lo, 0x07030602u);
                        dst[ch * 32 + sh + 0] = static_cast<uint16_t>(r0 & 0xFFFF);
                        dst[ch * 32 + sh + 1] = static_cast<uint16_t>(r0 >> 16);
                        dst[ch * 32 + sh + 2] = static_cast<uint16_t>(r1 & 0xFFFF);
                        dst[ch * 32 + sh + 3] = static_cast<uint16_t>(r1 >> 16);
                    }
                }
            }
        }
    }
};

// ============================================================================
// DF11: canonical Huffman exponent stream + raw sign/mantissa (len <= 16)
// ============================================================================
struct DF11Codec {
    struct Huff {
        uint8_t len[256] = {};
        uint16_t code[256] = {};
        uint8_t maxlen = 0;
        // LUT of 1<<maxlen entries: (len<<16)|sym
        std::vector<uint32_t> lut;
    };
    static void build_huffman(const uint64_t hist_in[256], Huff& H) {
        uint64_t hist[256];
        std::memcpy(hist, hist_in, sizeof(hist));
        int nsym = 0;
        for (int i = 0; i < 256; ++i) nsym += hist[i] > 0;
        if (nsym == 0) {
            H.len[0] = 1;
            nsym = 1;
            hist[0] = 1;
        }
        auto compute = [&](const uint64_t f[256], uint8_t len[256], int& maxlen) {
            struct Node {
                uint64_t f;
                int sym; // -1 internal
                int left, right;
            };
            std::vector<Node> nodes;
            nodes.reserve(511);
            auto cmp = [&](int a, int b) {
                if (nodes[a].f != nodes[b].f) return nodes[a].f > nodes[b].f;
                return nodes[a].sym > nodes[b].sym;
            };
            std::priority_queue<int, std::vector<int>, decltype(cmp)> pq(cmp);
            for (int i = 0; i < 256; ++i)
                if (f[i]) {
                    nodes.push_back({f[i], i, -1, -1});
                    pq.push(int(nodes.size()) - 1);
                }
            while (pq.size() > 1) {
                int a = pq.top();
                pq.pop();
                int b = pq.top();
                pq.pop();
                nodes.push_back({nodes[a].f + nodes[b].f, -1, a, b});
                pq.push(int(nodes.size()) - 1);
            }
            int root = pq.top();
            int depth[512] = {};
            std::vector<int> st{root};
            depth[root] = 0;
            maxlen = 0;
            while (!st.empty()) {
                int n = st.back();
                st.pop_back();
                if (nodes[n].sym >= 0) {
                    len[nodes[n].sym] = static_cast<uint8_t>(depth[n]);
                    maxlen = std::max(maxlen, depth[n]);
                } else {
                    depth[nodes[n].left] = depth[n] + 1;
                    depth[nodes[n].right] = depth[n] + 1;
                    st.push_back(nodes[n].left);
                    st.push_back(nodes[n].right);
                }
            }
        };
        uint64_t maxf = 0;
        for (int i = 0; i < 256; ++i) maxf = std::max(maxf, hist[i]);
        uint64_t cut = 0;
        int maxlen = 255;
        uint64_t f[256];
        for (int iter = 0; iter < 64; ++iter) {
            for (int i = 0; i < 256; ++i) f[i] = hist[i] ? std::max(hist[i], cut) : 0;
            compute(f, H.len, maxlen);
            if (maxlen <= 16) break;
            if (cut == 0) cut = 1;
            else cut = std::max<uint64_t>(cut + 1, cut * 3 / 2);
            if (cut > maxf) cut = maxf;
        }
        if (maxlen > 16) throw std::runtime_error("huffman limit failed");
        H.maxlen = static_cast<uint8_t>(maxlen);
        // canonical codes sorted by (len, sym)
        std::array<int, 256> syms{};
        for (int i = 0; i < 256; ++i) syms[i] = i;
        std::sort(syms.begin(), syms.end(), [&](int a, int b) {
            if (H.len[a] != H.len[b]) return H.len[a] < H.len[b];
            return a < b;
        });
        uint32_t code = 0;
        int prev_len = 0;
        for (int s : syms) {
            if (!H.len[s]) continue;
            code <<= (H.len[s] - prev_len);
            H.code[s] = static_cast<uint16_t>(code);
            code++;
            prev_len = H.len[s];
        }
        H.lut.assign(1u << H.maxlen, 0);
        for (int s = 0; s < 256; ++s) {
            if (!H.len[s]) continue;
            uint32_t l = H.len[s];
            uint32_t base = uint32_t(H.code[s]) << (H.maxlen - l);
            uint32_t span = 1u << (H.maxlen - l);
            uint32_t val = (l << 16) | uint32_t(s);
            for (uint32_t k = 0; k < span; ++k) H.lut[base + k] = val;
        }
    }

    static std::vector<uint8_t> encode(const uint16_t* w, size_t n, Stats& st,
                                       EncodeOptions opt) {
        const size_t nb = n / kBlockWeights;
        uint64_t hist[256] = {};
        double Hent = 0;
        for (size_t i = 0; i < n; ++i) hist[(w[i] >> 7) & 0xFF]++;
        for (int i = 0; i < 256; ++i)
            if (hist[i]) {
                double p = double(hist[i]) / double(n);
                Hent -= p * std::log2(p);
            }
        Huff H;
        build_huffman(hist, H);
        st.df11_max_len = H.maxlen;
        st.df11_exp_entropy = Hent;
        // Payload: 256B lengths | 8B*nb table | blocks
        const size_t table_off = 256;
        std::vector<uint8_t> payload(256 + 8 * nb, 0);
        std::memcpy(payload.data(), H.len, 256);
        uint32_t raw_blocks = 0;
        for (size_t b = 0; b < nb; ++b) {
            const uint16_t* wb = w + b * kBlockWeights;
            uint8_t sm[kBlockWeights];
            for (uint32_t j = 0; j < kBlockWeights; ++j)
                sm[j] = static_cast<uint8_t>(((wb[j] >> 15) << 7) | (wb[j] & 0x7F));
            // chunk = 256 weights -> u32 bit offset
            uint32_t offsets[16] = {};
            std::vector<uint8_t> stream;
            uint64_t bitpos = 0;
            auto emit = [&](uint32_t bits, int len) {
                for (int k = len - 1; k >= 0; --k) {
                    uint32_t byte = uint32_t(bitpos >> 3);
                    if (byte >= stream.size()) stream.push_back(0);
                    if ((bits >> k) & 1u) stream[byte] |= uint8_t(1u << (7 - (bitpos & 7)));
                    bitpos++;
                }
            };
            for (int ch = 0; ch < 16; ++ch) {
                offsets[ch] = static_cast<uint32_t>(bitpos);
                for (int j = 0; j < 256; ++j) {
                    uint16_t v = wb[ch * 256 + j];
                    uint8_t e = static_cast<uint8_t>((v >> 7) & 0xFF);
                    emit(H.code[e], H.len[e]);
                }
            }
            bool raw = !opt.force_compressed && (stream.size() + 4096 + 64 >= 8192);
            uint32_t off = static_cast<uint32_t>(payload.size());
            uint8_t* t = payload.data() + table_off + 8 * b;
            put32(t, off);
            put16(t + 4, raw ? 0 : static_cast<uint16_t>(stream.size()));
            t[6] = raw ? 1 : 0;
            t[7] = 0;
            if (raw) {
                const uint8_t* src = reinterpret_cast<const uint8_t*>(wb);
                payload.insert(payload.end(), src, src + 8192);
                raw_blocks++;
                continue;
            }
            payload.insert(payload.end(), sm, sm + kBlockWeights);
            const uint8_t* op = reinterpret_cast<const uint8_t*>(offsets);
            payload.insert(payload.end(), op, op + sizeof(offsets));
            payload.insert(payload.end(), stream.begin(), stream.end());
        }
        st.raw_blocks = raw_blocks;
        return payload;
    }

    static void decode_unchecked(const uint8_t* payload, uint32_t nb, uint16_t* out) {
        Huff H;
        // rebuild canonical LUT from stored lengths:
        std::memcpy(H.len, payload, 256);
        H.maxlen = 0;
        for (int i = 0; i < 256; ++i) H.maxlen = std::max(H.maxlen, H.len[i]);
        std::array<int, 256> syms{};
        for (int i = 0; i < 256; ++i) syms[i] = i;
        std::sort(syms.begin(), syms.end(), [&](int a, int b) {
            if (H.len[a] != H.len[b]) return H.len[a] < H.len[b];
            return a < b;
        });
        uint32_t code = 0;
        int prev_len = 0;
        for (int s : syms) {
            if (!H.len[s]) continue;
            code <<= (H.len[s] - prev_len);
            H.code[s] = static_cast<uint16_t>(code++);
            prev_len = H.len[s];
        }
        H.lut.assign(1u << H.maxlen, 0);
        for (int s = 0; s < 256; ++s) {
            if (!H.len[s]) continue;
            uint32_t l = H.len[s];
            uint32_t base = uint32_t(H.code[s]) << (H.maxlen - l);
            uint32_t span = 1u << (H.maxlen - l);
            uint32_t val = (l << 16) | uint32_t(s);
            for (uint32_t k = 0; k < span; ++k) H.lut[base + k] = val;
        }
        const uint32_t mask = (1u << H.maxlen) - 1u;
        const size_t table_off = 256;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t* t = payload + table_off + 8 * b;
            uint32_t off = get32(t);
            uint16_t sbytes = get16(t + 4);
            uint8_t flags = t[6];
            uint16_t* dst = out + size_t(b) * kBlockWeights;
            if (flags & 1) {
                std::memcpy(dst, payload + off, 8192);
                continue;
            }
            const uint8_t* base = payload + off;
            const uint8_t* sm = base;
            const uint8_t* offp = base + kBlockWeights;
            const uint8_t* stream = offp + 64;
            (void)sbytes;
            auto readbits = [&](uint64_t pos, int n) -> uint32_t {
                // read n<=16 bits MSB-first from byte stream
                uint32_t v = 0;
                for (int k = 0; k < n; ++k) {
                    uint64_t p = pos + k;
                    v = (v << 1) | ((stream[p >> 3] >> (7 - (p & 7))) & 1u);
                }
                return v;
            };
            for (int ch = 0; ch < 16; ++ch) {
                uint64_t pos = get32(offp + 4 * ch);
                for (int j = 0; j < 256; ++j) {
                    uint32_t win = readbits(pos, H.maxlen) & mask;
                    uint32_t lutv = H.lut[win];
                    uint32_t l = lutv >> 16;
                    uint8_t exp = static_cast<uint8_t>(lutv & 0xFF);
                    pos += l;
                    uint32_t idx = ch * 256 + j;
                    uint8_t sc = sm[idx];
                    dst[idx] = static_cast<uint16_t>(((sc & 0x80u) << 8) | (uint32_t(exp) << 7) |
                                                     (sc & 0x7Fu));
                }
            }
        }
    }
};

// ============================================================================
// Container encode/decode
// ============================================================================
inline std::vector<uint8_t> make_raw_container(const uint16_t* w, size_t n) {
    std::vector<uint8_t> out(kHeaderBytes + n * 2);
    write_header(out.data(), Codec::Raw, 0, static_cast<uint32_t>(n),
                 static_cast<uint32_t>(n / kBlockWeights),
                 static_cast<uint32_t>(out.size() - kHeaderBytes));
    std::memcpy(out.data() + kHeaderBytes, w, n * 2);
    return out;
}

inline std::vector<uint8_t> encode(Codec codec, const uint16_t* w, size_t n, Stats* st_out = nullptr,
                                   EncodeOptions opt = {}) {
    if (n % kBlockWeights != 0) throw std::runtime_error("n must be multiple of 4096");
    Stats st;
    st.total_blocks = static_cast<uint32_t>(n / kBlockWeights);
    if (codec == Codec::Raw) {
        auto out = make_raw_container(w, n);
        st.bytes = out.size();
        st.tensor_raw = true;
        st.bits_per_weight = out.size() * 8.0 / n;
        if (st_out) *st_out = st;
        return out;
    }
    std::vector<uint8_t> payload;
    switch (codec) {
        case Codec::BF12CSR: payload = BF12Codec::encode(w, n, st, opt); break;
        case Codec::ZP12: payload = ZP12Codec::encode(w, n, st, opt); break;
        case Codec::ZIP3: payload = ZIP3Codec::encode(w, n, st, opt); break;
        case Codec::DF11: payload = DF11Codec::encode(w, n, st, opt); break;
        default: break;
    }
    size_t total = kHeaderBytes + payload.size();
    size_t raw_total = kHeaderBytes + n * 2;
    if (opt.tensor_raw_fallback && total > raw_total) {
        auto out = make_raw_container(w, n);
        st.bytes = out.size();
        st.bits_per_weight = out.size() * 8.0 / n;
        st.tensor_raw = true;
        if (st_out) *st_out = st;
        return out;
    }
    std::vector<uint8_t> out(total);
    write_header(out.data(), codec, 0, static_cast<uint32_t>(n),
                 static_cast<uint32_t>(n / kBlockWeights),
                 static_cast<uint32_t>(payload.size()));
    std::memcpy(out.data() + kHeaderBytes, payload.data(), payload.size());
    st.bytes = out.size();
    st.bits_per_weight = out.size() * 8.0 / n;
    if (st_out) *st_out = st;
    return out;
}

inline void decode(const uint8_t* data, size_t len, uint16_t* out, size_t out_n) {
    Header h = read_header(data, len);
    if (out_n < h.n) throw std::runtime_error("output too small");
    if (h.codec == Codec::Raw) {
        std::memcpy(out, data + kHeaderBytes, h.n * 2);
        return;
    }
    const uint8_t* payload = data + kHeaderBytes;
    switch (h.codec) {
        case Codec::BF12CSR: BF12Codec::decode_unchecked(payload, h.n_blocks, out); break;
        case Codec::ZP12: ZP12Codec::decode_unchecked(payload, h.n_blocks, out); break;
        case Codec::ZIP3: ZIP3Codec::decode_unchecked(payload, h.n_blocks, out); break;
        case Codec::DF11: DF11Codec::decode_unchecked(payload, h.n_blocks, out); break;
        default: throw std::runtime_error("bad codec");
    }
}
inline std::vector<uint16_t> decode(const std::vector<uint8_t>& in) {
    auto h = read_header(in.data(), in.size());
    std::vector<uint16_t> out(h.n);
    decode(in.data(), in.size(), out.data(), out.size());
    return out;
}

} // namespace bfl
