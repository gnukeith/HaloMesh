#ifndef HALOMESH_W32F_TZ_H
#define HALOMESH_W32F_TZ_H

// Portable, bit-exact W32F-TZ-nib oracle and aggregate FFN Phase-1 entropy
// instrumentation. The format is fixed-codebook and lossless for all 32-bit
// IEEE-754 patterns. Wire transport is intentionally not wired here; this is
// the host oracle used to qualify the codec before any transport mode exists.
//
// Value format (LSB-first bitstream):
//   8 bits  sign + mantissa[22:16] (u>>31, u>>16 & 0x7f)
//   4 bits  exponent codebook index (0..14), or 15 = escape
//   8 bits  raw exponent, only when code == 15
//   4 bits  mantissa[15:12]
//   2 bits  trailing-zero tag (0..3)
//   4*N     extra mantissa nibbles:
//             tag 0: low12 == 0                  -> N = 0
//             tag 1: low12[7:0] == 0, low12 != 0 -> N = 1 (bits 11:8)
//             tag 2: low12[3:0] == 0, low8 != 0  -> N = 2 (bits 11:8, 7:4)
//             tag 3: otherwise                   -> N = 3 (bits 11:0)
//
// The fixed top-15 exponent codebook is the A3 Gaussian-trained table
// {0, 114..127}. Every value is reconstructed bit-for-bit, including
// negative zero, subnormals, infinities and NaN payloads. FFN Phase-1
// producers still reject non-finite sums at their FP32 store; this codec does
// not change that contract.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace hm_w32f {

enum Status : int {
    OK = 0,
    E_INVALID = 1,
    E_CAPACITY = 2,
    E_BAD_MAGIC = 3,
    E_BAD_LAYOUT = 4
};

// Sorted A3 Gaussian-only fixed codebook (15 entries).
inline constexpr uint8_t kCodebook[15] = {
    0, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127
};

inline constexpr uint8_t code_of_exp(uint8_t exp) {
    if (exp == 0) return 0;
    if (exp >= 114 && exp <= 127) return uint8_t(exp - 113);
    return 15;
}

inline constexpr uint8_t exp_of_code(uint8_t code) {
    if (code == 0) return 0;
    if (code < 15) return uint8_t(113 + code);
    return 0xff;
}

struct EncodedValue {
    uint64_t bits;
    unsigned nbits;
};

inline EncodedValue encode_bits(uint32_t u) {
    uint64_t packed = 0;
    unsigned shift = 0;
    const auto put = [&](uint32_t value, unsigned width) {
        const uint64_t mask = (uint64_t(1) << width) - 1;
        packed |= (uint64_t(value) & mask) << shift;
        shift += width;
    };
    const uint32_t sign_top7 = ((u >> 31) << 7) | ((u >> 16) & 0x7fu);
    put(sign_top7, 8);
    const uint8_t exp = uint8_t((u >> 23) & 0xffu);
    const uint8_t code = code_of_exp(exp);
    put(code, 4);
    if (code == 15) put(exp, 8);
    put((u >> 12) & 0xfu, 4);
    const uint32_t low12 = u & 0xfffu;
    unsigned tag = 0;
    unsigned extras = 0;
    if (low12 == 0) {
        tag = 0;
        extras = 0;
    } else if ((low12 & 0xffu) == 0) {
        tag = 1;
        extras = 1;
    } else if ((low12 & 0xfu) == 0) {
        tag = 2;
        extras = 2;
    } else {
        tag = 3;
        extras = 3;
    }
    put(tag, 2);
    if (extras >= 1) put((low12 >> 8) & 0xfu, 4);
    if (extras >= 2) put((low12 >> 4) & 0xfu, 4);
    if (extras >= 3) put(low12 & 0xfu, 4);
    return {packed, shift};
}

inline unsigned encoded_bit_length(uint32_t u) {
    const uint32_t low12 = u & 0xfffu;
    const unsigned extras = low12 == 0 ? 0u : ((low12 & 0xffu) == 0 ? 1u
                                                              : ((low12 & 0xfu) == 0 ? 2u : 3u));
    const uint8_t exp = uint8_t((u >> 23) & 0xffu);
    return 8u + 4u + (code_of_exp(exp) == 15 ? 8u : 0u) + 4u + 2u + 4u * extras;
}

// Decode one canonical value from the low bits of `packed`. `available` is the
// number of valid low bits. Returns false on truncation or non-canonical tag /
// escape encodings.
inline bool decode_bits(uint64_t packed, unsigned available, uint32_t *out,
                        unsigned *used = nullptr) {
    unsigned shift = 0;
    const auto take = [&](unsigned width, uint32_t &value) -> bool {
        if (width > available || shift > available - width) return false;
        const uint64_t mask = (uint64_t(1) << width) - 1;
        value = uint32_t((packed >> shift) & mask);
        shift += width;
        return true;
    };
    uint32_t sign_top7 = 0, code = 0, nib3 = 0, tag = 0;
    if (!take(8, sign_top7) || !take(4, code)) return false;
    uint32_t exp = 0;
    if (code == 15) {
        if (!take(8, exp)) return false;
        if (code_of_exp(uint8_t(exp)) != 15) return false;
    } else {
        if (code >= 15) return false;
        exp = exp_of_code(uint8_t(code));
    }
    if (!take(4, nib3) || !take(2, tag)) return false;
    uint32_t low12 = 0;
    if (tag >= 1) {
        uint32_t nibble = 0;
        if (!take(4, nibble)) return false;
        low12 |= nibble << 8;
    }
    if (tag >= 2) {
        uint32_t nibble = 0;
        if (!take(4, nibble)) return false;
        low12 |= nibble << 4;
    }
    if (tag == 3) {
        uint32_t nibble = 0;
        if (!take(4, nibble)) return false;
        low12 |= nibble;
    }
    // Reject non-canonical trailing-zero tags.
    if ((tag == 0 && low12 != 0) || (tag == 1 && (low12 == 0 || (low12 & 0xffu) != 0)) ||
        (tag == 2 && ((low12 & 0xfu) != 0 || (low12 & 0xffu) == 0)) ||
        (tag == 3 && (low12 & 0xfu) == 0))
        return false;
    if (out) {
        *out = (uint32_t(sign_top7 >> 7) << 31) | (exp << 23) |
               ((sign_top7 & 0x7fu) << 16) | (nib3 << 12) | low12;
    }
    if (used) *used = shift;
    return true;
}

// Header: "W32F", version=1, three reserved zero bytes, u64 LE count.
constexpr size_t kHeaderBytes = 16;
inline constexpr char kMagic[4] = {'W', '3', '2', 'F'};
inline constexpr uint8_t kVersion = 1;

inline void put_u64_le(uint8_t *out, uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) out[i] = uint8_t(value >> (8 * i));
}

inline uint64_t get_u64_le(const uint8_t *in) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i) value |= uint64_t(in[i]) << (8 * i);
    return value;
}

inline Status pack(const uint32_t *in, size_t count, uint8_t *out, size_t capacity,
                   size_t *out_bytes) {
    if (!out_bytes || (!in && count) || (!out && capacity)) return E_INVALID;
    if (capacity < kHeaderBytes) return E_CAPACITY;
    std::memcpy(out, kMagic, 4);
    out[4] = kVersion;
    out[5] = out[6] = out[7] = 0;
    put_u64_le(out + 8, uint64_t(count));
    size_t byte_pos = kHeaderBytes;
    uint64_t acc = 0;
    unsigned acc_bits = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto e = encode_bits(in[i]);
        acc |= e.bits << acc_bits;
        acc_bits += e.nbits;
        while (acc_bits >= 8) {
            if (byte_pos >= capacity) return E_CAPACITY;
            out[byte_pos++] = uint8_t(acc & 0xffu);
            acc >>= 8;
            acc_bits -= 8;
        }
    }
    if (acc_bits) {
        if (byte_pos >= capacity) return E_CAPACITY;
        out[byte_pos++] = uint8_t(acc & 0xffu);
    }
    *out_bytes = byte_pos;
    return OK;
}

// Load up to 64 bits starting at payload bit offset `bit`.
inline unsigned load_window(const uint8_t *in, size_t in_bytes, unsigned payload_base_bit,
                            size_t bit, uint64_t *window) {
    const size_t payload_bits = (in_bytes - kHeaderBytes) * 8u;
    if (bit >= payload_bits) {
        *window = 0;
        return 0;
    }
    const unsigned take_bits = unsigned(std::min<size_t>(64, payload_bits - bit));
    uint64_t value = 0;
    for (unsigned done = 0; done < take_bits;) {
        const size_t abs = bit + done + payload_base_bit;
        const size_t byte = abs >> 3;
        const unsigned off = unsigned(abs & 7u);
        const unsigned chunk = std::min<unsigned>(take_bits - done, 8u - off);
        const uint64_t mask = (uint64_t(1) << chunk) - 1;
        value |= ((uint64_t(in[byte]) >> off) & mask) << done;
        done += chunk;
    }
    *window = value;
    return take_bits;
}

inline Status unpack(const uint8_t *in, size_t in_bytes, uint32_t *out, size_t out_capacity,
                     size_t *out_count) {
    if (!in || !out_count) return E_INVALID;
    if (in_bytes < kHeaderBytes) return E_BAD_LAYOUT;
    if (std::memcmp(in, kMagic, 4) != 0) return E_BAD_MAGIC;
    if (in[4] != kVersion || in[5] != 0 || in[6] != 0 || in[7] != 0) return E_BAD_LAYOUT;
    const uint64_t count64 = get_u64_le(in + 8);
    if (count64 > out_capacity || count64 > (uint64_t(1) << 32)) return E_CAPACITY;
    const size_t count = size_t(count64);
    if (count && !out) return E_INVALID;
    const unsigned payload_base_bit = unsigned(kHeaderBytes * 8u);
    size_t bit = 0;
    for (size_t i = 0; i < count; ++i) {
        uint64_t window = 0;
        const unsigned avail = load_window(in, in_bytes, payload_base_bit, bit, &window);
        uint32_t value = 0;
        unsigned used = 0;
        if (!decode_bits(window, std::min<unsigned>(avail, 64), &value, &used) ||
            used > avail)
            return E_BAD_LAYOUT;
        out[i] = value;
        bit += used;
    }
    const size_t used_bytes = (bit + 7u) / 8u;
    if (used_bytes != in_bytes - kHeaderBytes) return E_BAD_LAYOUT;
    if (const unsigned pad = unsigned(bit & 7u)) {
        const unsigned mask = unsigned(0xffu << pad) & 0xffu;
        if (in[in_bytes - 1] & mask) return E_BAD_LAYOUT;
    }
    *out_count = count;
    return OK;
}

// Aggregate-only instrumentation for FFN Phase-1 FP32. Stores no activation
// values, prompt text or per-row data. Counts are sufficient to compute the
// fixed-codebook payload ratio and empirical exponent / trailing-zero entropy.
struct EntropyStats {
    uint64_t count = 0;
    uint64_t exp_hist[256] = {};
    uint64_t low8_zero = 0;
    uint64_t low12_zero = 0;
    uint64_t low16_zero = 0;
    uint64_t trailing_zeros[17] = {};
    uint64_t nonfinite = 0;
    uint64_t escape_count = 0;
    uint64_t encoded_bits = 0;

    void observe(uint32_t u) {
        const uint8_t exp = uint8_t((u >> 23) & 0xffu);
        ++count;
        ++exp_hist[exp];
        if ((u & 0xffu) == 0) ++low8_zero;
        if ((u & 0xfffu) == 0) ++low12_zero;
        if ((u & 0xffffu) == 0) ++low16_zero;
        unsigned tz = 16;
        if ((u & 0x7fffffffu) != 0) {
            tz = 0;
            while (tz < 16 && ((u >> tz) & 1u) == 0) ++tz;
        }
        ++trailing_zeros[tz];
        if ((u & 0x7f800000u) == 0x7f800000u) ++nonfinite;
        if (code_of_exp(exp) == 15) ++escape_count;
        encoded_bits += encoded_bit_length(u);
    }

    void observe(float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        observe(bits);
    }

    void merge(const EntropyStats &other) {
        count += other.count;
        for (size_t i = 0; i < 256; ++i) exp_hist[i] += other.exp_hist[i];
        low8_zero += other.low8_zero;
        low12_zero += other.low12_zero;
        low16_zero += other.low16_zero;
        for (size_t i = 0; i < 17; ++i) trailing_zeros[i] += other.trailing_zeros[i];
        nonfinite += other.nonfinite;
        escape_count += other.escape_count;
        encoded_bits += other.encoded_bits;
    }

    double ratio() const {
        return count ? double(encoded_bits) / (32.0 * double(count)) : 0.0;
    }
    double low8_ratio() const {
        return count ? double(low8_zero) / double(count) : 0.0;
    }
    double low12_ratio() const {
        return count ? double(low12_zero) / double(count) : 0.0;
    }
    double mean_trailing_zeros() const {
        if (!count) return 0.0;
        double sum = 0.0;
        for (size_t i = 0; i < 17; ++i) sum += double(i) * double(trailing_zeros[i]);
        return sum / double(count);
    }
    double exponent_entropy_bits() const {
        if (!count) return 0.0;
        double entropy = 0.0;
        for (size_t i = 0; i < 256; ++i) {
            if (!exp_hist[i]) continue;
            const double p = double(exp_hist[i]) / double(count);
            entropy -= p * std::log2(p);
        }
        return entropy;
    }
    std::string json() const {
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "{\"count\":%llu,\"low8_zero\":%llu,\"low12_zero\":%llu,\"low16_zero\":%llu,"
            "\"nonfinite\":%llu,\"escape\":%llu,\"mean_tz\":%.6f,"
            "\"exp_entropy_bits\":%.6f,\"bits_per_value\":%.6f,\"ratio\":%.6f}",
            static_cast<unsigned long long>(count),
            static_cast<unsigned long long>(low8_zero),
            static_cast<unsigned long long>(low12_zero),
            static_cast<unsigned long long>(low16_zero),
            static_cast<unsigned long long>(nonfinite),
            static_cast<unsigned long long>(escape_count),
            mean_trailing_zeros(), exponent_entropy_bits(),
            count ? double(encoded_bits) / double(count) : 0.0, ratio());
        return std::string(buf);
    }
};

} // namespace hm_w32f

#endif // HALOMESH_W32F_TZ_H
