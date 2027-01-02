#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if !defined(__HIP_DEVICE_COMPILE__)
#include <algorithm>
#include <cmath>
#include <vector>
#endif

#ifdef __HIPCC__
#define HMF8_HD __host__ __device__ __forceinline__
#else
#define HMF8_HD inline
#endif

namespace hmf8 {

// Matches hm_status_t in kernels/include/halomesh_kernels.h.
enum Status : uint32_t {
    HM_OK = 0,
    HM_INVALID_ARGUMENT = 1,
    HM_HIP_ERROR = 2,
    HM_NONFINITE = 3,
};

inline constexpr uint8_t kMagic[4] = {'H', 'M', 'F', '8'};
inline constexpr uint16_t kVersion = 1;
inline constexpr uint16_t kFlagRawTensor = 1u << 0;
inline constexpr uint32_t kRowRawFlag = 0x80000000u;
inline constexpr uint32_t kRowOffsetMask = 0x7FFFFFFFu;
inline constexpr uint32_t kExpSymbols = 16;
inline constexpr uint32_t kMaxCodeLen = 8;
inline constexpr uint32_t kLutSize = 1u << kMaxCodeLen; // 256 entries, 512 B LDS
inline constexpr uint32_t kLanes = 32;
inline constexpr uint32_t kBlockElems = 32;
inline constexpr uint32_t kTrailerBytes = 4; // zero guard bytes after exp_stream
inline constexpr uint32_t kHeaderBytes = 64;
inline constexpr uint32_t kMaxTensorBytes = (1u << 31) - 65u;

// Little-endian 64-byte HMF8 header.
// Layout when (flags & kFlagRawTensor) == 0:
//   [0, 64)                         Hmf8Header
//   [sm_offset, row_off_offset)     4-bit sign+mantissa plane (N*K/2 B, stripe/lane coalesced)
//   [row_off_offset, +N*4)          uint32_t row_exp_off[N] (bit 31 = raw row)
//   [row_off_offset+N*4, lane_off)  zero alignment padding to 16 B
//   [lane_len_offset, +N*32)        uint8_t lane_len[N*32] (0 for raw rows and unused lanes)
//   [exp_offset, +exp_bytes)        exponent streams (per-lane LSB-first or raw packed nibbles)
//   [exp_offset+exp_bytes, total)   4 zero guard bytes
// Layout when (flags & kFlagRawTensor) != 0:
//   [0, 64)                         Hmf8Header (all offsets/lengths/code_lens zero except sm_offset=64)
//   [64, 64 + N*K)                  raw row-major F8_E4M3 bytes (bounded expansion = 64 B)
struct alignas(16) Hmf8Header {
    uint8_t magic[4];
    uint16_t version;
    uint16_t flags;
    uint32_t rows;
    uint32_t cols;
    uint32_t sm_offset;
    uint32_t row_off_offset;
    uint32_t lane_len_offset;
    uint32_t exp_offset;
    uint32_t exp_bytes;
    uint32_t total_bytes;
    uint8_t code_lens[kExpSymbols];
    uint32_t reserved[2];
};
static_assert(sizeof(Hmf8Header) == kHeaderBytes);

HMF8_HD uint64_t align16(uint64_t v) {
    return (v + 15ull) & ~15ull;
}

HMF8_HD uint32_t bit_cast_u32(float x) {
    return __builtin_bit_cast(uint32_t, x);
}

HMF8_HD float bit_cast_f32(uint32_t u) {
    return __builtin_bit_cast(float, u);
}

HMF8_HD float bf16_to_f32(uint16_t b) {
    return bit_cast_f32(uint32_t(b) << 16);
}

// Exact F8_E8M0 decode matching kernels/hip/formats.hpp:scale().
HMF8_HD float e8m0_scale(uint8_t s) {
    if (s == 255u) return bit_cast_f32(0x7fc00000u);
    return bit_cast_f32(s ? (uint32_t(s) << 23) : 0x00400000u);
}

// Exact F8_E4M3 decode matching kernels/hip/formats.hpp:fp8().
HMF8_HD float e4m3_to_f32(uint32_t u) {
    uint32_t m = u & 127u;
    uint32_t mag = m < 8u ? bit_cast_u32(float(m) * 0x1p-9f) : ((m + 960u) << 20);
    if (m == 127u) mag = 0x7fc00000u;
    return bit_cast_f32(mag | ((u & 128u) << 24));
}

// Branchless NaN detector matching formats.hpp:fp8_nan_flags().
HMF8_HD uint32_t fp8_nan_flags_u32(uint32_t word) {
    return (word & 0x7f7f7f7fu) + 0x01010101u;
}

HMF8_HD uint32_t fp8_nan_flag_byte(uint32_t b) {
    return (b & 127u) + 1u;
}

HMF8_HD uint8_t extract_exp4(uint8_t b) {
    return static_cast<uint8_t>((b >> 3) & 15u);
}

HMF8_HD uint8_t extract_sm4(uint8_t b) {
    return static_cast<uint8_t>(((b >> 4) & 8u) | (b & 7u));
}

HMF8_HD uint8_t recompose_e4m3(uint32_t exp4, uint32_t sm4) {
    return static_cast<uint8_t>(((sm4 & 8u) << 4) | ((exp4 & 15u) << 3) | (sm4 & 7u));
}

HMF8_HD uint32_t load_u32_le(const uint8_t *p) {
    uint32_t v = 0;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

HMF8_HD void store_u32_le(uint8_t *p, uint32_t v) {
    __builtin_memcpy(p, &v, sizeof(v));
}

HMF8_HD uint32_t bit_reverse(uint32_t code, uint32_t len) {
    uint32_t out = 0;
    for (uint32_t i = 0; i < len; ++i) {
        out = (out << 1) | ((code >> i) & 1u);
    }
    return out;
}

HMF8_HD uint32_t lane_block_count(uint32_t lane, uint32_t blocks) {
    if (lane >= blocks) return 0u;
    return 1u + (blocks - 1u - lane) / kLanes;
}

// Coalesced word offset inside a row's sm plane for block b, word w in [0..3].
// Within each 32-block stripe, words are stored as [w][lane 0..active-1] uint32_t
// so active lanes read a single contiguous 128 B (or 4*active B) cache line.
HMF8_HD uint64_t sm_word_byte_offset(uint32_t row, uint32_t blocks, uint32_t b, uint32_t w) {
    const uint32_t stripe = b >> 5;
    const uint32_t lane = b & 31u;
    const uint32_t stripe_base = stripe << 5;
    const uint32_t active = (blocks - stripe_base) < 32u ? (blocks - stripe_base) : 32u;
    const uint64_t row_bytes = uint64_t(blocks) * 16ull;
    return uint64_t(row) * row_bytes + uint64_t(stripe_base) * 16ull +
           (uint64_t(w) * active + lane) * 4ull;
}

// Explicit non-contracting FP32 arithmetic so host and gfx1151 match bit-for-bit.
HMF8_HD float strict_fma(float a, float b, float c) {
#ifdef __HIP_DEVICE_COMPILE__
    float r;
    asm("v_fma_f32 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_fmaf(a, b, c);
#else
    return std::fmaf(a, b, c);
#endif
}

HMF8_HD float strict_mul(float a, float b) {
#ifdef __HIP_DEVICE_COMPILE__
    float r;
    asm("v_mul_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    volatile float r = a * b;
    return r;
#endif
}

HMF8_HD float strict_add(float a, float b) {
#ifdef __HIP_DEVICE_COMPILE__
    float r;
    asm("v_add_f32_e32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    volatile float r = a + b;
    return r;
#endif
}

HMF8_HD bool is_finite_f32(float v) {
    return (bit_cast_u32(v) & 0x7f800000u) != 0x7f800000u;
}

// Validates canonical code lengths (max length <= 8, complete tree for >= 2 symbols,
// single symbol must have length 1) and fills the 256-entry LSB-first decode LUT.
// Entry encoding: (code_len << 8) | symbol; entry == 0 marks an invalid code.
HMF8_HD bool build_decode_lut(const uint8_t code_lens[kExpSymbols], uint16_t lut[kLutSize],
                              uint16_t codes_lsb[kExpSymbols] = nullptr) {
    for (uint32_t i = 0; i < kLutSize; ++i) lut[i] = 0u;
    if (codes_lsb) {
        for (uint32_t s = 0; s < kExpSymbols; ++s) codes_lsb[s] = 0u;
    }

    uint32_t bl_count[kMaxCodeLen + 1]{};
    uint32_t active = 0u;
    uint32_t single_sym = 0u;
    for (uint32_t s = 0; s < kExpSymbols; ++s) {
        uint32_t len = code_lens[s];
        if (len > kMaxCodeLen) return false;
        if (len > 0u) {
            ++bl_count[len];
            ++active;
            single_sym = s;
        }
    }
    if (active == 0u) return false;
    if (active == 1u) {
        if (code_lens[single_sym] != 1u) return false;
        const uint16_t entry = static_cast<uint16_t>((1u << 8) | single_sym);
        // Valid code is bit 0 == 0; bit 0 == 1 stays 0 (invalid sentinel).
        for (uint32_t idx = 0; idx < kLutSize; idx += 2u) lut[idx] = entry;
        return true;
    }

    uint32_t kraft = 0u;
    for (uint32_t len = 1; len <= kMaxCodeLen; ++len) {
        kraft += bl_count[len] << (kMaxCodeLen - len);
    }
    if (kraft != kLutSize) return false;

    uint32_t next_code[kMaxCodeLen + 1]{};
    uint32_t code = 0u;
    for (uint32_t len = 1; len <= kMaxCodeLen; ++len) {
        code = (code + bl_count[len - 1]) << 1;
        next_code[len] = code;
    }

    for (uint32_t s = 0; s < kExpSymbols; ++s) {
        uint32_t len = code_lens[s];
        if (len == 0u) continue;
        uint32_t msb_code = next_code[len]++;
        uint32_t lsb_code = bit_reverse(msb_code, len);
        if (codes_lsb) codes_lsb[s] = static_cast<uint16_t>(lsb_code);
        uint32_t step = 1u << len;
        uint16_t entry = static_cast<uint16_t>((len << 8) | s);
        for (uint32_t idx = lsb_code; idx < kLutSize; idx += step) {
            if (lut[idx] != 0u) return false;
            lut[idx] = entry;
        }
    }
    return true;
}

#if !defined(__HIP_DEVICE_COMPILE__)

// Optimal length-limited canonical Huffman lengths (<= kMaxCodeLen) via Package-Merge.
inline bool compute_code_lengths(const std::array<uint64_t, kExpSymbols> &counts,
                                 uint8_t out_lens[kExpSymbols]) {
    for (uint32_t s = 0; s < kExpSymbols; ++s) out_lens[s] = 0;
    struct Pkg {
        uint64_t weight;
        std::array<uint8_t, kExpSymbols> mult;
    };

    std::vector<Pkg> base;
    for (uint32_t s = 0; s < kExpSymbols; ++s) {
        if (counts[s] > 0) {
            Pkg p{};
            p.weight = counts[s];
            p.mult[s] = 1;
            base.push_back(p);
        }
    }
    const size_t k = base.size();
    if (k == 0) return false;
    if (k == 1) {
        for (uint32_t s = 0; s < kExpSymbols; ++s) {
            if (counts[s] > 0) out_lens[s] = 1;
        }
        return true;
    }

    std::sort(base.begin(), base.end(), [](const Pkg &a, const Pkg &b) {
        return a.weight < b.weight;
    });

    std::vector<Pkg> pkgs;
    for (uint32_t level = 0; level + 1 < kMaxCodeLen; ++level) {
        std::vector<Pkg> items = base;
        items.insert(items.end(), pkgs.begin(), pkgs.end());
        std::stable_sort(items.begin(), items.end(), [](const Pkg &a, const Pkg &b) {
            return a.weight < b.weight;
        });
        pkgs.clear();
        pkgs.reserve(items.size() / 2);
        for (size_t i = 0; i + 1 < items.size(); i += 2) {
            Pkg m{};
            m.weight = items[i].weight + items[i + 1].weight;
            for (uint32_t s = 0; s < kExpSymbols; ++s) {
                m.mult[s] = static_cast<uint8_t>(items[i].mult[s] + items[i + 1].mult[s]);
            }
            pkgs.push_back(m);
        }
    }

    std::vector<Pkg> final_items = base;
    final_items.insert(final_items.end(), pkgs.begin(), pkgs.end());
    std::stable_sort(final_items.begin(), final_items.end(), [](const Pkg &a, const Pkg &b) {
        return a.weight < b.weight;
    });
    const size_t take = 2 * (k - 1);
    if (final_items.size() < take) return false;
    for (size_t i = 0; i < take; ++i) {
        for (uint32_t s = 0; s < kExpSymbols; ++s) {
            out_lens[s] = static_cast<uint8_t>(out_lens[s] + final_items[i].mult[s]);
        }
    }
    uint16_t lut[kLutSize];
    return build_decode_lut(out_lens, lut);
}

inline Status pack(const uint8_t *raw, uint32_t rows, uint32_t cols, std::vector<uint8_t> &out) {
    out.clear();
    if (!raw || rows == 0 || cols == 0 || (cols % kBlockElems) != 0) {
        return HM_INVALID_ARGUMENT;
    }
    const uint64_t total_elems = uint64_t(rows) * uint64_t(cols);
    if (total_elems > kMaxTensorBytes) return HM_INVALID_ARGUMENT;

    auto emit_raw_tensor = [&]() {
        Hmf8Header h{};
        std::memcpy(h.magic, kMagic, 4);
        h.version = kVersion;
        h.flags = kFlagRawTensor;
        h.rows = rows;
        h.cols = cols;
        h.sm_offset = kHeaderBytes;
        h.total_bytes = static_cast<uint32_t>(kHeaderBytes + total_elems);
        out.resize(h.total_bytes, 0u);
        std::memcpy(out.data(), &h, sizeof(h));
        std::memcpy(out.data() + kHeaderBytes, raw, static_cast<size_t>(total_elems));
        return HM_OK;
    };

    // Build global exponent histogram and optimal length-limited codebook.
    std::array<uint64_t, kExpSymbols> hist{};
    for (uint64_t i = 0; i < total_elems; ++i) ++hist[extract_exp4(raw[i])];

    uint8_t code_lens[kExpSymbols]{};
    uint16_t lut[kLutSize];
    uint16_t codes_lsb[kExpSymbols]{};
    if (!compute_code_lengths(hist, code_lens) || !build_decode_lut(code_lens, lut, codes_lsb)) {
        return emit_raw_tensor();
    }

    const uint32_t blocks = cols / kBlockElems;
    const uint32_t raw_row_exp_bytes = cols / 2u;

    const uint64_t sm_offset = kHeaderBytes;
    const uint64_t sm_bytes = total_elems / 2ull;
    const uint64_t row_off_offset = sm_offset + sm_bytes;
    const uint64_t lane_len_offset = align16(row_off_offset + uint64_t(rows) * 4ull);
    const uint64_t exp_offset = lane_len_offset + uint64_t(rows) * kLanes;

    // Encode rows first to know exact exp_bytes and decide raw-tensor escape.
    std::vector<uint32_t> row_off(rows, 0u);
    std::vector<uint8_t> lane_lens(size_t(rows) * kLanes, 0u);
    std::vector<uint8_t> exp_stream;
    exp_stream.reserve(static_cast<size_t>(sm_bytes));

    std::vector<uint8_t> row_buf;
    row_buf.reserve(raw_row_exp_bytes + 64u);
    uint8_t cur_lens[kLanes]{};

    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *row_raw = raw + uint64_t(r) * cols;
        if (exp_stream.size() >= kRowOffsetMask) return emit_raw_tensor();
        const uint32_t r_start = static_cast<uint32_t>(exp_stream.size());

        row_buf.clear();
        std::memset(cur_lens, 0, sizeof(cur_lens));
        bool row_overflow = false;

        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint32_t n_blk = lane_block_count(lane, blocks);
            if (n_blk == 0u) continue;
            uint64_t bitbuf = 0;
            uint32_t bits_in = 0;
            const size_t lane_start = row_buf.size();
            for (uint32_t b = lane; b < blocks; b += kLanes) {
                const uint8_t *blk = row_raw + uint64_t(b) * kBlockElems;
                for (uint32_t j = 0; j < kBlockElems; ++j) {
                    const uint32_t sym = extract_exp4(blk[j]);
                    const uint32_t len = code_lens[sym];
                    bitbuf |= uint64_t(codes_lsb[sym]) << bits_in;
                    bits_in += len;
                    while (bits_in >= 8u) {
                        row_buf.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
                        bitbuf >>= 8;
                        bits_in -= 8u;
                    }
                }
            }
            if (bits_in > 0u) {
                row_buf.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            }
            const size_t lbytes = row_buf.size() - lane_start;
            if (lbytes > 255u) {
                row_overflow = true;
                break;
            }
            cur_lens[lane] = static_cast<uint8_t>(lbytes);
        }

        if (!row_overflow && row_buf.size() < raw_row_exp_bytes) {
            row_off[r] = r_start;
            std::memcpy(lane_lens.data() + size_t(r) * kLanes, cur_lens, kLanes);
            exp_stream.insert(exp_stream.end(), row_buf.begin(), row_buf.end());
        } else {
            row_off[r] = r_start | kRowRawFlag;
            // Raw row stores packed exponent nibbles in natural element order, low nibble first.
            const size_t base = exp_stream.size();
            exp_stream.resize(base + raw_row_exp_bytes, 0u);
            for (uint32_t j = 0; j < raw_row_exp_bytes; ++j) {
                const uint8_t lo = extract_exp4(row_raw[2u * j]);
                const uint8_t hi = extract_exp4(row_raw[2u * j + 1u]);
                exp_stream[base + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    const uint64_t exp_bytes = exp_stream.size();
    const uint64_t total_bytes = exp_offset + exp_bytes + kTrailerBytes;
    if (exp_bytes >= kRowOffsetMask || total_bytes >= kHeaderBytes + total_elems ||
        total_bytes > UINT32_MAX) {
        return emit_raw_tensor();
    }

    out.assign(static_cast<size_t>(total_bytes), 0u);
    Hmf8Header h{};
    std::memcpy(h.magic, kMagic, 4);
    h.version = kVersion;
    h.flags = 0u;
    h.rows = rows;
    h.cols = cols;
    h.sm_offset = static_cast<uint32_t>(sm_offset);
    h.row_off_offset = static_cast<uint32_t>(row_off_offset);
    h.lane_len_offset = static_cast<uint32_t>(lane_len_offset);
    h.exp_offset = static_cast<uint32_t>(exp_offset);
    h.exp_bytes = static_cast<uint32_t>(exp_bytes);
    h.total_bytes = static_cast<uint32_t>(total_bytes);
    std::memcpy(h.code_lens, code_lens, kExpSymbols);
    std::memcpy(out.data(), &h, sizeof(h));

    // Fill coalesced sm plane: 8 nibbles per uint32_t, low nibble first.
    uint8_t *sm_base = out.data() + sm_offset;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint8_t *row_raw = raw + uint64_t(r) * cols;
        for (uint32_t b = 0; b < blocks; ++b) {
            const uint8_t *blk = row_raw + uint64_t(b) * kBlockElems;
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t packed = 0u;
                for (uint32_t j = 0; j < 8u; ++j) {
                    packed |= uint32_t(extract_sm4(blk[w * 8u + j])) << (4u * j);
                }
                store_u32_le(sm_base + sm_word_byte_offset(r, blocks, b, w), packed);
            }
        }
    }

    std::memcpy(out.data() + row_off_offset, row_off.data(), size_t(rows) * sizeof(uint32_t));
    std::memcpy(out.data() + lane_len_offset, lane_lens.data(), lane_lens.size());
    if (!exp_stream.empty()) {
        std::memcpy(out.data() + exp_offset, exp_stream.data(), exp_stream.size());
    }
    return HM_OK;
}

// Strict structural and bitstream validator. Rejects any header tampering,
// bad code lengths, incomplete/oversubscribed trees, nonzero padding, bad
// offsets, truncated streams, or trailing garbage.
inline bool validate(const uint8_t *buf, size_t buf_size, Hmf8Header *out_header = nullptr) {
    if (!buf || buf_size < kHeaderBytes) return false;
    Hmf8Header h{};
    std::memcpy(&h, buf, sizeof(h));
    if (std::memcmp(h.magic, kMagic, 4) != 0) return false;
    if (h.version != kVersion) return false;
    if ((h.flags & ~kFlagRawTensor) != 0u) return false;
    if (h.reserved[0] != 0u || h.reserved[1] != 0u) return false;
    if (h.rows == 0u || h.cols < kBlockElems || (h.cols % kBlockElems) != 0u) return false;
    const uint64_t total_elems = uint64_t(h.rows) * uint64_t(h.cols);
    if (total_elems > kMaxTensorBytes) return false;
    if (uint64_t(h.total_bytes) != buf_size) return false;

    if (h.flags & kFlagRawTensor) {
        if (h.sm_offset != kHeaderBytes || h.row_off_offset != 0u || h.lane_len_offset != 0u ||
            h.exp_offset != 0u || h.exp_bytes != 0u) {
            return false;
        }
        for (uint32_t s = 0; s < kExpSymbols; ++s) {
            if (h.code_lens[s] != 0u) return false;
        }
        if (uint64_t(h.total_bytes) != uint64_t(kHeaderBytes) + total_elems) return false;
        if (out_header) *out_header = h;
        return true;
    }

    uint16_t lut[kLutSize];
    if (!build_decode_lut(h.code_lens, lut)) return false;

    const uint64_t sm_offset = kHeaderBytes;
    const uint64_t sm_bytes = total_elems / 2ull;
    const uint64_t row_off_offset = sm_offset + sm_bytes;
    const uint64_t row_off_end = row_off_offset + uint64_t(h.rows) * 4ull;
    const uint64_t lane_len_offset = align16(row_off_end);
    const uint64_t exp_offset = lane_len_offset + uint64_t(h.rows) * kLanes;
    if (h.sm_offset != sm_offset || h.row_off_offset != row_off_offset ||
        h.lane_len_offset != lane_len_offset || h.exp_offset != exp_offset) {
        return false;
    }
    if (h.exp_bytes >= kRowOffsetMask) return false;
    if (exp_offset + uint64_t(h.exp_bytes) + kTrailerBytes != uint64_t(h.total_bytes)) {
        return false;
    }

    for (uint64_t i = row_off_end; i < lane_len_offset; ++i) {
        if (buf[i] != 0u) return false;
    }
    for (uint64_t i = exp_offset + h.exp_bytes; i < h.total_bytes; ++i) {
        if (buf[i] != 0u) return false;
    }

    const uint32_t blocks = h.cols / kBlockElems;
    const uint32_t raw_row_exp_bytes = h.cols / 2u;
    const uint8_t *row_off_ptr = buf + row_off_offset;
    const uint8_t *lane_len_ptr = buf + lane_len_offset;
    const uint8_t *exp_base = buf + exp_offset;

    for (uint32_t r = 0; r < h.rows; ++r) {
        const uint32_t entry = load_u32_le(row_off_ptr + size_t(r) * 4u);
        const bool is_raw = (entry & kRowRawFlag) != 0u;
        const uint32_t r_start = entry & kRowOffsetMask;
        if (r == 0u && r_start != 0u) return false;
        const uint32_t r_end = (r + 1u < h.rows)
                                   ? (load_u32_le(row_off_ptr + size_t(r + 1u) * 4u) & kRowOffsetMask)
                                   : h.exp_bytes;
        if (r_start > r_end || r_end > h.exp_bytes) return false;
        const uint32_t span = r_end - r_start;
        const uint8_t *ll = lane_len_ptr + size_t(r) * kLanes;

        if (is_raw) {
            if (span != raw_row_exp_bytes) return false;
            for (uint32_t lane = 0; lane < kLanes; ++lane) {
                if (ll[lane] != 0u) return false;
            }
            continue;
        }

        uint32_t len_sum = 0u;
        for (uint32_t lane = 0; lane < kLanes; ++lane) len_sum += ll[lane];
        if (len_sum != span || span >= raw_row_exp_bytes) return false;

        uint32_t pos = r_start;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint32_t lbytes = ll[lane];
            const uint32_t n_blk = lane_block_count(lane, blocks);
            if (n_blk == 0u) {
                if (lbytes != 0u) return false;
                continue;
            }
            const uint32_t n_sym = n_blk * kBlockElems;
            if (lbytes == 0u || pos + lbytes > r_end) return false;
            const uint8_t *lptr = exp_base + pos;
            uint64_t bitbuf = 0;
            uint32_t bits_in = 0;
            uint32_t byte_idx = 0;
            for (uint32_t i = 0; i < n_sym; ++i) {
                while (bits_in < kMaxCodeLen && byte_idx < lbytes) {
                    bitbuf |= uint64_t(lptr[byte_idx++]) << bits_in;
                    bits_in += 8u;
                }
                if (bits_in == 0u) return false;
                const uint16_t e = lut[bitbuf & 0xFFu];
                const uint32_t clen = e >> 8;
                if (clen == 0u || clen > bits_in) return false;
                bitbuf >>= clen;
                bits_in -= clen;
            }
            // Reject unused trailing whole bytes and nonzero padding bits.
            if (byte_idx != lbytes || bits_in >= 8u || bitbuf != 0u) return false;
            pos += lbytes;
        }
        if (pos != r_end) return false;
    }

    if (out_header) *out_header = h;
    return true;
}

inline Status unpack(const uint8_t *buf, size_t buf_size, std::vector<uint8_t> &raw_out,
                     uint32_t *out_rows = nullptr, uint32_t *out_cols = nullptr) {
    Hmf8Header h{};
    if (!validate(buf, buf_size, &h)) return HM_INVALID_ARGUMENT;
    const size_t total = size_t(h.rows) * size_t(h.cols);
    raw_out.assign(total, 0u);
    if (out_rows) *out_rows = h.rows;
    if (out_cols) *out_cols = h.cols;

    if (h.flags & kFlagRawTensor) {
        std::memcpy(raw_out.data(), buf + h.sm_offset, total);
        return HM_OK;
    }

    uint16_t lut[kLutSize];
    if (!build_decode_lut(h.code_lens, lut)) return HM_INVALID_ARGUMENT;
    const uint32_t blocks = h.cols / kBlockElems;
    const uint8_t *sm_base = buf + h.sm_offset;
    const uint8_t *row_off_ptr = buf + h.row_off_offset;
    const uint8_t *lane_len_ptr = buf + h.lane_len_offset;
    const uint8_t *exp_base = buf + h.exp_offset;

    for (uint32_t r = 0; r < h.rows; ++r) {
        uint8_t *dst_row = raw_out.data() + size_t(r) * h.cols;
        const uint32_t entry = load_u32_le(row_off_ptr + size_t(r) * 4u);
        const bool is_raw = (entry & kRowRawFlag) != 0u;
        const uint32_t r_start = entry & kRowOffsetMask;
        const uint8_t *ll = lane_len_ptr + size_t(r) * kLanes;

        if (is_raw) {
            const uint8_t *rexp = exp_base + r_start;
            for (uint32_t b = 0; b < blocks; ++b) {
                for (uint32_t w = 0; w < 4u; ++w) {
                    const uint32_t sm_word = load_u32_le(sm_base + sm_word_byte_offset(r, blocks, b, w));
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const uint32_t col = b * kBlockElems + w * 8u + j;
                        const uint32_t ebyte = rexp[col >> 1];
                        const uint32_t exp4 = (col & 1u) ? (ebyte >> 4) : (ebyte & 15u);
                        const uint32_t sm4 = (sm_word >> (4u * j)) & 15u;
                        dst_row[col] = recompose_e4m3(exp4, sm4);
                    }
                }
            }
            continue;
        }

        uint32_t pos = r_start;
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            const uint32_t lbytes = ll[lane];
            const uint32_t lane_end = pos + lbytes;
            uint64_t bitbuf = 0;
            uint32_t bits_in = 0;
            uint32_t cur = pos;
            for (uint32_t b = lane; b < blocks; b += kLanes) {
                for (uint32_t w = 0; w < 4u; ++w) {
                    uint32_t sm_word = load_u32_le(sm_base + sm_word_byte_offset(r, blocks, b, w));
                    for (uint32_t half = 0; half < 2u; ++half) {
                        if (bits_in < 32u && cur < lane_end) {
                            const uint32_t w32 = load_u32_le(exp_base + cur);
                            cur += 4u;
                            bitbuf |= uint64_t(w32) << bits_in;
                            bits_in += 32u;
                        }
                        for (uint32_t j = 0; j < 4u; ++j) {
                            const uint16_t e = lut[bitbuf & 0xFFu];
                            const uint32_t exp4 = e & 15u;
                            const uint32_t clen = e >> 8;
                            bitbuf >>= clen;
                            bits_in -= clen;
                            const uint32_t sm4 = sm_word & 15u;
                            sm_word >>= 4;
                            dst_row[b * kBlockElems + w * 8u + half * 4u + j] =
                                recompose_e4m3(exp4, sm4);
                        }
                    }
                }
            }
            pos = lane_end;
        }
    }
    return HM_OK;
}

// Mirrors wave.hpp:sum_wave<32> descending XOR butterfly exactly.
inline float sum_wave32_exact(const float (&lane_vals)[kLanes]) {
    float v[kLanes];
    for (uint32_t i = 0; i < kLanes; ++i) v[i] = lane_vals[i];
    for (uint32_t mask : {16u, 8u, 4u, 2u, 1u}) {
        float next[kLanes];
        for (uint32_t i = 0; i < kLanes; ++i) {
            next[i] = strict_add(v[i], v[i ^ mask]);
        }
        for (uint32_t i = 0; i < kLanes; ++i) v[i] = next[i];
    }
    return v[0];
}

// Host reference GEMV matching hmf8_gfx1151.hip bit-for-bit.
// x is BF16[M, K], scales is F8_E8M0[ceil(N/32), K/32], y is FP32[M, N].
template <uint32_t M>
inline Status emulate_gemv_raw(const uint16_t *x_bf16, const uint8_t *w_raw,
                               const uint8_t *scales, float *y, uint32_t rows, uint32_t cols,
                               bool wrong_reduction_order = false,
                               bool ignore_nan_flag = false) {
    if (!x_bf16 || !w_raw || !scales || !y || rows == 0u || cols < kBlockElems ||
        (cols % kBlockElems) != 0u) {
        return HM_INVALID_ARGUMENT;
    }
    const uint32_t blocks = cols / kBlockElems;
    bool nonfinite = false;

    for (uint32_t r = 0; r < rows; ++r) {
        float lane_acc[M][kLanes]{};
        for (uint32_t lane = 0; lane < kLanes; ++lane) {
            float acc[M]{};
            uint32_t nan_acc = 0u;
            for (uint32_t b = lane; b < blocks; b += kLanes) {
                const uint8_t sb = scales[size_t(r / 32u) * blocks + b];
                if (sb == 255u) nonfinite = true;
                const float w_scale = e8m0_scale(sb);
                const uint8_t *wb = w_raw + (size_t(r) * blocks + b) * kBlockElems;
                float grp[M]{};
                for (uint32_t j = 0; j < kBlockElems; ++j) {
                    const uint32_t byte_val = wb[j];
                    nan_acc |= fp8_nan_flag_byte(byte_val);
                    const float wf = e4m3_to_f32(byte_val);
                    for (uint32_t m = 0; m < M; ++m) {
                        const float xv = bf16_to_f32(x_bf16[size_t(m) * cols + b * kBlockElems + j]);
                        if (!is_finite_f32(xv)) nonfinite = true;
                        grp[m] = strict_fma(xv, wf, grp[m]);
                    }
                }
                for (uint32_t m = 0; m < M; ++m) {
                    acc[m] = strict_add(acc[m], strict_mul(grp[m], w_scale));
                }
            }
            if (!ignore_nan_flag && (nan_acc & 0x80u)) nonfinite = true;
            for (uint32_t m = 0; m < M; ++m) lane_acc[m][lane] = acc[m];
        }
        for (uint32_t m = 0; m < M; ++m) {
            float total = 0.f;
            if (wrong_reduction_order) {
                for (uint32_t lane = 0; lane < kLanes; ++lane) {
                    total = strict_add(total, lane_acc[m][lane]);
                }
            } else {
                total = sum_wave32_exact(lane_acc[m]);
            }
            if (!is_finite_f32(total)) nonfinite = true;
            y[size_t(m) * rows + r] = total;
        }
    }
    return nonfinite ? HM_NONFINITE : HM_OK;
}

template <uint32_t M>
inline Status emulate_gemv(const uint16_t *x_bf16, const uint8_t *hmf8_buf, size_t hmf8_size,
                           const uint8_t *scales, float *y) {
    std::vector<uint8_t> raw;
    uint32_t rows = 0, cols = 0;
    Status st = unpack(hmf8_buf, hmf8_size, raw, &rows, &cols);
    if (st != HM_OK) return st;
    return emulate_gemv_raw<M>(x_bf16, raw.data(), scales, y, rows, cols);
}

#endif // !defined(__HIP_DEVICE_COMPILE__)

} // namespace hmf8
#undef HMF8_HD
