// Independent, strict lossless oracle for HaloMesh flat HMF8-Engram (HME8)
// and BF16 dual-Huffman HMB16 containers.
//
// This file is a test-only reference codec. It is intentionally independent of
// any production decoder so it can catch structural, canonical-code, padding,
// and lockstep-word-order bugs. It uses no weights, devices, or network.
//
// Spec sources:
//   - research-beyond/A5_LOSSLESS_COMPRESSION_SAMPLING.md sections 3.3, 4.2, 4.4
//   - research-beyond/scripts/A5_entropy.py (canonical_codes, package_merge_lengths,
//     encode_engram_row, decode_engram_row)
//   - live-2412/hmf815-neon/FORMAT.md sections 2-3 (canonical LSB-first LUT and
//     Wave32 lockstep uint16 refill schedule)
//
// HMB16 header note: BF16 exponents are 8-bit (256 symbols), so this oracle uses
// exp_len[256] + low4_len[16] after a 64-byte fixed header (336 bytes total).
// A5 section 4.2's "exp_len[16]" cannot hold the full 256-symbol alphabet.

#ifndef HALOMESH_HMF8_ORACLE_HPP
#define HALOMESH_HMF8_ORACLE_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace hmf8_oracle {

constexpr size_t kEngramWeights = 256;
constexpr size_t kEngramScales = 8;
constexpr size_t kEngramSlotBytes = 272;
constexpr size_t kEngramPadBytes = 8;
constexpr size_t kHmf8Symbols = 16;
constexpr size_t kHmbExpSymbols = 256;
constexpr size_t kHmbLow4Symbols = 16;
constexpr uint8_t kMaxCodeLen = 8;

struct Error {
    std::string msg;
    bool ok() const { return msg.empty(); }
};

inline bool fail(Error &err, const char *what) {
    err.msg = what;
    return false;
}

inline bool fail(Error &err, const std::string &what) {
    err.msg = what;
    return false;
}

inline bool add_size(size_t a, size_t b, size_t &out) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool mul_size(size_t a, size_t b, size_t &out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline uint32_t read_u32_le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

inline void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}

inline void write_u64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i));
}

inline size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

inline bool all_zero(const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (p[i] != 0) return false;
    return true;
}

inline uint32_t reverse_bits(uint32_t code, int len) {
    uint32_t out = 0;
    for (int i = 0; i < len; ++i)
        if ((code >> (len - 1 - i)) & 1u) out |= 1u << i;
    return out;
}

struct BitWriter {
    std::vector<uint8_t> bytes;
    size_t bitpos = 0;

    void put_bit(bool bit) {
        size_t byte = bitpos >> 3;
        if (byte >= bytes.size()) bytes.push_back(0);
        if (bit) bytes[byte] |= uint8_t(1u << (bitpos & 7));
        ++bitpos;
    }
    void put_bits_lsb(uint32_t value, int len) {
        for (int i = 0; i < len; ++i) put_bit(((value >> i) & 1u) != 0);
    }
};

struct BitReader {
    const uint8_t *data = nullptr;
    size_t len = 0;
    size_t bitpos = 0;

    bool peek8(uint8_t &out) const {
        if (bitpos > len * 8) return false;
        uint8_t v = 0;
        for (int i = 0; i < 8; ++i) {
            size_t p = bitpos + size_t(i);
            if (p < len * 8) v |= uint8_t(((data[p >> 3] >> (p & 7)) & 1u) << i);
        }
        out = v;
        return true;
    }
    bool consume(uint8_t n) {
        if (n == 0 || bitpos + n > len * 8) return false;
        bitpos += n;
        return true;
    }
    bool trailing_zero() const {
        for (size_t p = bitpos; p < len * 8; ++p)
            if ((data[p >> 3] >> (p & 7)) & 1u) return false;
        return true;
    }
};

struct CanonicalTable {
    std::vector<uint8_t> lens;   // indexed by symbol; 0 = inactive
    std::vector<uint32_t> codes; // canonical MSB-first code for active symbols
    std::array<uint16_t, 256> lut_sym{}; // 256 entries, low bits index
    std::array<uint8_t, 256> lut_len{};
    std::array<uint16_t, 256> lut_sym16{}; // same as lut_sym but 16-bit safe
    bool complete = false;
};

// Length-limited canonical Huffman lengths (Package-Merge), matching
// A5_entropy.py package_merge_lengths semantics. Returns lens (0 for inactive).
inline bool package_merge_lengths(const std::vector<uint32_t> &counts,
                                  uint8_t max_len, bool require_all_active,
                                  CanonicalTable &table, Error &err) {
    const size_t k = counts.size();
    if (k == 0 || k > 256) return fail(err, "Huffman alphabet size out of range");
    if (max_len == 0 || max_len > kMaxCodeLen)
        return fail(err, "Huffman max_len out of range");
    std::vector<uint8_t> lens(k, 0);
    std::vector<std::pair<uint64_t, size_t>> active;
    active.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        if (counts[i] > 0) active.emplace_back(counts[i], i);
    }
    if (active.empty()) return fail(err, "Huffman table has no active symbols");
    if (require_all_active && active.size() != k)
        return fail(err, "Huffman table requires all symbols active");
    if (active.size() > (size_t(1) << max_len))
        return fail(err, "too many Huffman symbols for max_len");
    if (active.size() == 1) {
        lens[active[0].second] = 1;
    } else {
        const size_t n = active.size();
        struct Item {
            uint64_t weight;
            std::vector<uint8_t> syms;
        };
        std::vector<Item> prev;
        // Stable sort by (weight, symbol index) matches the Python tuple sort
        // for singleton leaves; tie order among merged items is deterministic.
        std::stable_sort(active.begin(), active.end(),
                         [](const auto &a, const auto &b) {
                             if (a.first != b.first) return a.first < b.first;
                             return a.second < b.second;
                         });
        for (uint8_t level = 0; level < max_len; ++level) {
            std::vector<Item> cur;
            cur.reserve(active.size() + prev.size() / 2);
            for (const auto &a : active) {
                cur.push_back(Item{a.first, {uint8_t(a.second)}});
            }
            for (size_t j = 0; j + 1 < prev.size(); j += 2) {
                Item merged;
                merged.weight = prev[j].weight + prev[j + 1].weight;
                merged.syms = prev[j].syms;
                merged.syms.insert(merged.syms.end(), prev[j + 1].syms.begin(),
                                   prev[j + 1].syms.end());
                cur.push_back(std::move(merged));
            }
            std::stable_sort(cur.begin(), cur.end(),
                             [](const Item &a, const Item &b) {
                                 return a.weight < b.weight;
                             });
            prev.swap(cur);
        }
        const size_t take = std::min(prev.size(), size_t(2 * n - 2));
        for (size_t i = 0; i < take; ++i) {
            for (uint8_t s : prev[i].syms) ++lens[s];
        }
    }
    uint64_t kraft = 0;
    for (size_t i = 0; i < k; ++i) {
        if (lens[i] == 0) continue;
        if (lens[i] > max_len) return fail(err, "Huffman code length exceeds max_len");
        kraft += uint64_t(1) << (max_len - lens[i]);
    }
    if (kraft == 0 || kraft > (uint64_t(1) << max_len))
        return fail(err, "invalid Huffman Kraft sum");
    table = CanonicalTable{};
    table.lens = lens;
    table.complete = (kraft == (uint64_t(1) << max_len));
    return true;
}

// Build canonical MSB-first codes, bit-reversed into a 256-entry LSB-first LUT.
inline bool build_canonical_table(CanonicalTable &table, bool require_complete,
                                  Error &err) {
    const size_t k = table.lens.size();
    if (k == 0 || k > 256) return fail(err, "bad alphabet size");
    struct Sym {
        int len;
        size_t sym;
    };
    std::vector<Sym> active;
    for (size_t s = 0; s < k; ++s) {
        if (table.lens[s] > 0) active.push_back(Sym{int(table.lens[s]), s});
    }
    if (active.empty()) return fail(err, "empty Huffman table");
    if (active.size() > 256) return fail(err, "too many symbols");
    std::sort(active.begin(), active.end(), [](const Sym &a, const Sym &b) {
        if (a.len != b.len) return a.len < b.len;
        return a.sym < b.sym;
    });
    table.codes.assign(k, 0);
    table.lut_sym.fill(0);
    table.lut_len.fill(0);
    table.lut_sym16.fill(0);
    uint32_t code = 0;
    int prev_len = active[0].len;
    for (size_t i = 0; i < active.size(); ++i) {
        int len = active[i].len;
        if (len < 1 || len > kMaxCodeLen) return fail(err, "code length out of range");
        if (i > 0) {
            if (len < prev_len) return fail(err, "code lengths not sorted");
            code = (code + 1u) << uint32_t(len - prev_len);
        }
        if (code >= (uint32_t(1) << len)) return fail(err, "canonical code overflow");
        table.codes[active[i].sym] = code;
        uint32_t rev = reverse_bits(code, len);
        const uint32_t suffixes = uint32_t(1) << (8 - len);
        for (uint32_t suf = 0; suf < suffixes; ++suf) {
            uint32_t idx = (suf << len) | rev;
            if (idx >= 256) return fail(err, "LUT index out of range");
            if (table.lut_len[idx] != 0) return fail(err, "Huffman LUT collision");
            table.lut_sym[idx] = uint16_t(active[i].sym);
            table.lut_sym16[idx] = uint16_t(active[i].sym);
            table.lut_len[idx] = uint8_t(len);
        }
        prev_len = len;
    }
    size_t filled = 0;
    for (uint8_t l : table.lut_len) filled += (l != 0);
    table.complete = (filled == 256);
    if (require_complete && !table.complete)
        return fail(err, "Huffman table is incomplete (Kraft sum != 256)");
    return true;
}

// ==========================================================================
// HME8: flat HMF8-Engram column codec
// ==========================================================================

constexpr size_t kHme8HeaderBytes = 64;
constexpr size_t kHme8RowHeaderBytes = 131; // 128 sm + u16 scale word + u8 mask

struct Hme8Column {
    uint32_t layer = 0;
    uint32_t column = 0;
    std::array<uint8_t, 4> scale_lut{};
    std::array<uint8_t, 16> exp_len{};
    uint8_t max_code_len = kMaxCodeLen;
    uint64_t row_count = 0;
    std::vector<std::array<uint8_t, kEngramWeights>> weights;
    std::vector<std::array<uint8_t, kEngramScales>> scales;
};

inline bool scale_lut_distinct(const std::array<uint8_t, 4> &lut) {
    for (size_t i = 0; i < lut.size(); ++i)
        for (size_t j = i + 1; j < lut.size(); ++j)
            if (lut[i] == lut[j]) return false;
    return true;
}

inline bool hme8_encode(const Hme8Column &col, std::vector<uint8_t> &out,
                        Error &err) {
    const size_t rows = col.weights.size();
    if (rows == 0 || rows != col.scales.size() || col.row_count != rows)
        return fail(err, "HME8 row count mismatch");
    if (col.column >= 24) return fail(err, "HME8 column id out of range");
    if (!(col.layer == 1 || col.layer == 14))
        return fail(err, "HME8 layer id must be 1 or 14");
    if (col.max_code_len != kMaxCodeLen)
        return fail(err, "HME8 max_code_len must be 8");
    if (!scale_lut_distinct(col.scale_lut))
        return fail(err, "HME8 scale LUT values must be distinct");
    if (rows > 10'000'000) return fail(err, "HME8 row count too large");

    std::array<uint32_t, kHmf8Symbols> exp_hist{};
    for (const auto &row : col.weights)
        for (uint8_t raw : row) ++exp_hist[(raw >> 3) & 0x0Fu];
    CanonicalTable table;
    if (!package_merge_lengths(std::vector<uint32_t>(exp_hist.begin(), exp_hist.end()),
                               kMaxCodeLen, /*require_all_active=*/true, table, err))
        return false;
    if (!build_canonical_table(table, /*require_complete=*/true, err)) return false;
    for (size_t i = 0; i < kHmf8Symbols; ++i) {
        if (table.lens[i] == 0) return fail(err, "HME8 requires all 16 exponents active");
    }

    std::vector<std::vector<uint8_t>> blobs;
    blobs.reserve(rows);
    for (size_t r = 0; r < rows; ++r) {
        const auto &w = col.weights[r];
        const auto &s = col.scales[r];
        uint16_t s_word = 0;
        uint8_t esc_mask = 0;
        std::vector<uint8_t> esc_scales;
        for (size_t i = 0; i < kEngramScales; ++i) {
            int code = -1;
            for (size_t j = 0; j < 4; ++j) {
                if (col.scale_lut[j] == s[i]) {
                    code = int(j);
                    break;
                }
            }
            if (code >= 0) {
                s_word = uint16_t(s_word | (uint16_t(code) << (2 * i)));
            } else {
                esc_mask = uint8_t(esc_mask | (1u << i));
                esc_scales.push_back(s[i]);
            }
        }
        std::vector<uint8_t> blob;
        blob.reserve(kHme8RowHeaderBytes + esc_scales.size() + 140);
        // sm_nibbles: 128 bytes, even element low nibble, odd element high nibble.
        for (size_t i = 0; i < 128; ++i) {
            uint8_t n0 = uint8_t(((w[2 * i] >> 4) & 0x08u) | (w[2 * i] & 0x07u));
            uint8_t n1 = uint8_t(((w[2 * i + 1] >> 4) & 0x08u) | (w[2 * i + 1] & 0x07u));
            blob.push_back(uint8_t(n0 | (n1 << 4)));
        }
        blob.push_back(uint8_t(s_word & 0xFF));
        blob.push_back(uint8_t(s_word >> 8));
        blob.push_back(esc_mask);
        blob.insert(blob.end(), esc_scales.begin(), esc_scales.end());
        BitWriter bw;
        bw.bytes.reserve(140);
        for (uint8_t raw : w) {
            uint8_t exp = uint8_t((raw >> 3) & 0x0Fu);
            uint8_t len = table.lens[exp];
            uint32_t rev = reverse_bits(table.codes[exp], len);
            bw.put_bits_lsb(rev, len);
        }
        blob.insert(blob.end(), bw.bytes.begin(), bw.bytes.end());
        blobs.push_back(std::move(blob));
    }

    const size_t offset_count = rows + 1;
    size_t offset_bytes = 0;
    if (!mul_size(offset_count, 4, offset_bytes)) return fail(err, "offset overflow");
    size_t offset_padded = align16(offset_bytes);
    size_t payload_start = 0;
    if (!add_size(kHme8HeaderBytes, offset_padded, payload_start))
        return fail(err, "payload overflow");
    if (payload_start > std::numeric_limits<uint32_t>::max())
        return fail(err, "HME8 payload too large");
    std::vector<uint32_t> offsets;
    offsets.reserve(offset_count);
    size_t cursor = payload_start;
    offsets.push_back(uint32_t(cursor));
    for (const auto &blob : blobs) {
        if (!add_size(cursor, blob.size(), cursor)) return fail(err, "row overflow");
        if (cursor > std::numeric_limits<uint32_t>::max())
            return fail(err, "HME8 payload too large");
        offsets.push_back(uint32_t(cursor));
    }

    out.assign(cursor, 0);
    std::memcpy(out.data(), "HME8", 4);
    write_u32_le(out.data() + 4, 1);          // version
    write_u32_le(out.data() + 8, 0);          // flags: per-row absolute offsets
    write_u32_le(out.data() + 12, col.layer);
    write_u32_le(out.data() + 16, col.column);
    out[20] = col.max_code_len;
    // 21..23 reserved zero
    write_u64_le(out.data() + 24, uint64_t(rows));
    write_u64_le(out.data() + 32, uint64_t(offset_count));
    std::memcpy(out.data() + 40, col.scale_lut.data(), 4);
    for (size_t i = 0; i < 16; ++i) out[44 + i] = table.lens[i];
    // 60..63 reserved zero
    for (size_t i = 0; i < offset_count; ++i)
        write_u32_le(out.data() + kHme8HeaderBytes + 4 * i, offsets[i]);
    size_t pos = payload_start;
    for (const auto &blob : blobs) {
        std::memcpy(out.data() + pos, blob.data(), blob.size());
        pos += blob.size();
    }
    return true;
}

inline bool hme8_decode(const uint8_t *data, size_t size, Hme8Column &out,
                        Error &err) {
    if (data == nullptr || size < kHme8HeaderBytes)
        return fail(err, "HME8 truncated header");
    if (std::memcmp(data, "HME8", 4) != 0) return fail(err, "HME8 bad magic");
    if (read_u32_le(data + 4) != 1) return fail(err, "HME8 bad version");
    if (read_u32_le(data + 8) != 0) return fail(err, "HME8 unsupported flags");
    uint32_t layer = read_u32_le(data + 12);
    uint32_t column = read_u32_le(data + 16);
    if (!(layer == 1 || layer == 14)) return fail(err, "HME8 bad layer id");
    if (column >= 24) return fail(err, "HME8 bad column id");
    uint8_t max_len = data[20];
    if (max_len != kMaxCodeLen) return fail(err, "HME8 bad max_code_len");
    if (!all_zero(data + 21, 3)) return fail(err, "HME8 reserved bytes nonzero");
    uint64_t row_count64 = read_u64_le(data + 24);
    uint64_t offset_count64 = read_u64_le(data + 32);
    if (row_count64 == 0 || row_count64 > 10'000'000)
        return fail(err, "HME8 row count out of range");
    if (offset_count64 != row_count64 + 1)
        return fail(err, "HME8 offset_count mismatch");
    std::array<uint8_t, 4> scale_lut{};
    std::memcpy(scale_lut.data(), data + 40, 4);
    if (!scale_lut_distinct(scale_lut))
        return fail(err, "HME8 duplicate scale LUT values");
    CanonicalTable table;
    table.lens.resize(16);
    uint64_t kraft = 0;
    for (size_t i = 0; i < 16; ++i) {
        uint8_t l = data[44 + i];
        if (l < 1 || l > max_len) return fail(err, "HME8 exp_len out of range");
        table.lens[i] = l;
        kraft += uint64_t(1) << (max_len - l);
    }
    if (kraft != (uint64_t(1) << max_len))
        return fail(err, "HME8 Huffman Kraft sum != 256");
    if (!all_zero(data + 60, 4)) return fail(err, "HME8 reserved tail nonzero");
    if (!build_canonical_table(table, /*require_complete=*/true, err)) return false;

    const size_t rows = size_t(row_count64);
    size_t offset_bytes = 0;
    if (!mul_size(rows + 1, 4, offset_bytes)) return fail(err, "offset overflow");
    size_t offset_padded = align16(offset_bytes);
    size_t payload_start = 0;
    if (!add_size(kHme8HeaderBytes, offset_padded, payload_start))
        return fail(err, "payload overflow");
    if (size < payload_start) return fail(err, "HME8 truncated offsets");
    if (!all_zero(data + kHme8HeaderBytes + offset_bytes,
                  offset_padded - offset_bytes))
        return fail(err, "HME8 offset pad nonzero");
    std::vector<uint32_t> offsets(rows + 1);
    for (size_t i = 0; i <= rows; ++i)
        offsets[i] = read_u32_le(data + kHme8HeaderBytes + 4 * i);
    if (offsets[0] != payload_start) return fail(err, "HME8 first offset mismatch");
    if (offsets[rows] != size) return fail(err, "HME8 last offset mismatch");
    for (size_t i = 0; i < rows; ++i) {
        if (offsets[i] >= offsets[i + 1] ||
            offsets[i + 1] - offsets[i] < kHme8RowHeaderBytes)
            return fail(err, "HME8 offsets not strictly monotonic");
    }

    std::vector<std::array<uint8_t, kEngramWeights>> weights(rows);
    std::vector<std::array<uint8_t, kEngramScales>> scales(rows);
    for (size_t r = 0; r < rows; ++r) {
        const uint8_t *row = data + offsets[r];
        const size_t row_len = size_t(offsets[r + 1]) - offsets[r];
        if (row_len < kHme8RowHeaderBytes)
            return fail(err, "HME8 row too short");
        uint16_t s_word = uint16_t(row[128]) | (uint16_t(row[129]) << 8);
        uint8_t esc_mask = row[130];
        unsigned esc_count = 0;
        for (unsigned i = 0; i < 8; ++i) esc_count += (esc_mask >> i) & 1u;
        if (row_len < kHme8RowHeaderBytes + esc_count)
            return fail(err, "HME8 row missing escape scales");
        std::array<uint8_t, kEngramScales> s{};
        size_t pos = kHme8RowHeaderBytes;
        for (size_t i = 0; i < kEngramScales; ++i) {
            if ((esc_mask >> i) & 1u) {
                if (((s_word >> (2 * i)) & 3u) != 0)
                    return fail(err, "HME8 escape slot has nonzero LUT code");
                s[i] = row[pos++];
            } else {
                s[i] = scale_lut[(s_word >> (2 * i)) & 3u];
            }
        }
        if (pos != kHme8RowHeaderBytes + esc_count)
            return fail(err, "HME8 escape count mismatch");
        const uint8_t *bs = row + pos;
        const size_t bs_len = row_len - pos;
        if (bs_len == 0) return fail(err, "HME8 empty Huffman stream");
        BitReader br{bs, bs_len, 0};
        std::array<uint8_t, kEngramWeights> w{};
        for (size_t i = 0; i < kEngramWeights; ++i) {
            uint8_t idx = 0;
            if (!br.peek8(idx)) return fail(err, "HME8 Huffman peek failed");
            uint8_t len = table.lut_len[idx];
            if (len == 0) return fail(err, "HME8 invalid Huffman code");
            uint8_t exp = uint8_t(table.lut_sym16[idx]);
            if (!br.consume(len)) return fail(err, "HME8 truncated Huffman code");
            uint8_t packed = row[i >> 1];
            uint8_t nib = uint8_t((i & 1u) ? (packed >> 4) : (packed & 0x0Fu));
            uint8_t raw = uint8_t(((nib & 8u) << 4) | (exp << 3) | (nib & 7u));
            w[i] = raw;
        }
        if (!br.trailing_zero()) return fail(err, "HME8 nonzero trailing bits");
        if ((br.bitpos + 7) / 8 != bs_len)
            return fail(err, "HME8 extra bytes after Huffman stream");
        weights[r] = w;
        scales[r] = s;
    }
    out = Hme8Column{};
    out.layer = layer;
    out.column = column;
    out.scale_lut = scale_lut;
    for (size_t i = 0; i < 16; ++i) out.exp_len[i] = table.lens[i];
    out.max_code_len = max_len;
    out.row_count = row_count64;
    out.weights = std::move(weights);
    out.scales = std::move(scales);
    return true;
}

inline bool hme8_decode_slot(const uint8_t *data, size_t size, size_t row,
                             std::array<uint8_t, kEngramSlotBytes> &slot,
                             Error &err) {
    Hme8Column col;
    if (!hme8_decode(data, size, col, err)) return false;
    if (row >= col.weights.size()) return fail(err, "HME8 row out of range");
    slot.fill(0);
    std::memcpy(slot.data(), col.weights[row].data(), kEngramWeights);
    std::memcpy(slot.data() + kEngramWeights, col.scales[row].data(), kEngramScales);
    // 8 pad bytes remain zero.
    return true;
}

// ==========================================================================
// HMB16: dual-Huffman BF16 container (HMB1)
// ==========================================================================

constexpr size_t kHmb16HeaderBytes = 336; // 64 fixed + 256 exp_len + 16 low4_len
constexpr uint32_t kHmb16CodecDual = 1;

struct Hmb16Decoded {
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::array<uint8_t, kHmbExpSymbols> exp_len{};
    std::array<uint8_t, kHmbLow4Symbols> low4_len{};
    std::vector<uint16_t> bf16;
};

inline uint32_t hmb16_lanes_per_row(uint32_t cols) {
    return (cols / 32u >= 32u) ? 32u : 8u;
}
inline uint32_t hmb16_rows_per_group(uint32_t cols) {
    return 32u / hmb16_lanes_per_row(cols);
}
inline uint32_t hmb16_groups(uint32_t rows, uint32_t cols) {
    uint32_t rpg = hmb16_rows_per_group(cols);
    return (rows + rpg - 1u) / rpg;
}

// Encode one stream (exp or low4) for all groups in Wave32 lockstep order.
template <size_t K>
inline bool hmb16_encode_stream(uint32_t rows, uint32_t cols, uint32_t groups,
                                const std::vector<uint16_t> &syms, // [rows*cols]
                                const CanonicalTable &table,
                                std::vector<uint32_t> &group_off,
                                std::vector<uint16_t> &words, Error &err) {
    const uint32_t lanes_per_row = hmb16_lanes_per_row(cols);
    const uint32_t rows_per_group = hmb16_rows_per_group(cols);
    const uint32_t blocks = cols / 32u;
    const uint32_t n_iters = (blocks + lanes_per_row - 1u) / lanes_per_row;
    group_off.assign(groups + 1, 0);
    words.clear();

    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t r0 = g * rows_per_group;
        std::vector<std::vector<uint8_t>> lane_syms(32);
        for (uint32_t l = 0; l < 32; ++l) {
            uint32_t r = r0 + l / lanes_per_row;
            uint32_t start_b = l % lanes_per_row;
            if (r >= rows) continue;
            for (uint32_t it = 0; it < n_iters; ++it) {
                uint32_t b = it * lanes_per_row + start_b;
                if (b >= blocks) continue;
                for (uint32_t j = 0; j < 32; ++j) {
                    uint16_t sym = syms[size_t(r) * cols + size_t(b) * 32u + j];
                    if (sym >= K) return fail(err, "HMB16 symbol out of range");
                    lane_syms[l].push_back(uint8_t(sym));
                }
            }
        }
        // Pre-encode each lane's symbols into 16-bit words (zero padded).
        std::vector<std::vector<uint16_t>> lane_words(32);
        for (uint32_t l = 0; l < 32; ++l) {
            if (lane_syms[l].empty()) continue;
            BitWriter bw;
            for (uint8_t sym : lane_syms[l]) {
                uint8_t len = table.lens[sym];
                if (len == 0) return fail(err, "HMB16 inactive symbol used");
                uint32_t rev = reverse_bits(table.codes[sym], len);
                bw.put_bits_lsb(rev, len);
            }
            while (bw.bytes.size() % 2 != 0) bw.bytes.push_back(0);
            auto &lw = lane_words[l];
            lw.reserve(bw.bytes.size() / 2);
            for (size_t i = 0; i < bw.bytes.size(); i += 2) {
                lw.push_back(uint16_t(bw.bytes[i]) |
                             (uint16_t(bw.bytes[i + 1]) << 8));
            }
        }
        group_off[g] = uint32_t(words.size());
        std::array<uint32_t, 32> buf{};
        std::array<uint32_t, 32> avail{};
        std::array<size_t, 32> lane_pos{};
        std::array<size_t, 32> lane_word_pos{};

        for (uint32_t it = 0; it < n_iters; ++it) {
            std::array<bool, 32> active{};
            for (uint32_t l = 0; l < 32; ++l) {
                uint32_t r = r0 + l / lanes_per_row;
                uint32_t b = it * lanes_per_row + (l % lanes_per_row);
                active[l] = (r < rows && b < blocks);
            }
            auto refill = [&](uint32_t threshold) -> bool {
                for (uint32_t l = 0; l < 32; ++l) {
                    if (!active[l] || avail[l] >= threshold) continue;
                    uint16_t w = 0;
                    if (lane_word_pos[l] < lane_words[l].size())
                        w = lane_words[l][lane_word_pos[l]++];
                    // Extra zero words are legal padding required by the
                    // lockstep refill threshold (decoder checks buf == 0).
                    words.push_back(w);
                    buf[l] |= uint32_t(w) << avail[l];
                    avail[l] += 16;
                }
                return true;
            };
            auto decode_one = [&](uint32_t l) -> bool {
                if (lane_pos[l] >= lane_syms[l].size())
                    return fail(err, "HMB16 encoder symbol exhausted");
                uint8_t sym = lane_syms[l][lane_pos[l]++];
                uint8_t len = table.lens[sym];
                if (len == 0 || avail[l] < len)
                    return fail(err, "HMB16 encoder avail underflow");
                buf[l] >>= len;
                avail[l] -= len;
                return true;
            };
            const bool last_pair = (it + 1u == n_iters);
            for (uint32_t pair = 0; pair < 16; ++pair) {
                if (!(last_pair && pair == 15)) {
                    if (!refill(16)) return false;
                    for (uint32_t l = 0; l < 32; ++l) {
                        if (!active[l]) continue;
                        if (!decode_one(l)) return false;
                        if (!decode_one(l)) return false;
                    }
                } else {
                    for (uint32_t k = 0; k < 2; ++k) {
                        if (!refill(8)) return false;
                        for (uint32_t l = 0; l < 32; ++l) {
                            if (!active[l]) continue;
                            if (!decode_one(l)) return false;
                        }
                    }
                }
            }
        }
        for (uint32_t l = 0; l < 32; ++l) {
            if (lane_pos[l] != lane_syms[l].size())
                return fail(err, "HMB16 encoder left symbols unconsumed");
            if (lane_word_pos[l] < lane_words[l].size())
                return fail(err, "HMB16 encoder left words unconsumed");
        }
    }
    group_off[groups] = uint32_t(words.size());
    return true;
}

template <size_t K>
inline bool hmb16_decode_stream(uint32_t rows, uint32_t cols, uint32_t groups,
                                const uint8_t *exp_or_low4_len,
                                const uint32_t *group_off, uint32_t word_count,
                                const uint16_t *words, std::vector<uint16_t> &out_syms,
                                std::vector<uint32_t> &out_counts, Error &err) {
    CanonicalTable table;
    table.lens.resize(K);
    for (size_t i = 0; i < K; ++i) table.lens[i] = exp_or_low4_len[i];
    if (!build_canonical_table(table, /*require_complete=*/false, err)) return false;
    if (group_off == nullptr || words == nullptr) return fail(err, "HMB16 null stream data");
    if (group_off[0] != 0 || group_off[groups] != word_count)
        return fail(err, "HMB16 group offsets endpoints mismatch");
    for (uint32_t g = 0; g < groups; ++g) {
        if (group_off[g] > group_off[g + 1] || group_off[g + 1] > word_count)
            return fail(err, "HMB16 group offsets non-monotonic");
    }
    const uint32_t lanes_per_row = hmb16_lanes_per_row(cols);
    const uint32_t rows_per_group = hmb16_rows_per_group(cols);
    const uint32_t blocks = cols / 32u;
    const uint32_t n_iters = (blocks + lanes_per_row - 1u) / lanes_per_row;
    out_counts.assign(groups, 0);

    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t r0 = g * rows_per_group;
        uint32_t cursor = group_off[g];
        const uint32_t cursor_end = group_off[g + 1];
        std::array<uint32_t, 32> buf{};
        std::array<uint32_t, 32> avail{};
        uint32_t decoded_this_group = 0;
        for (uint32_t it = 0; it < n_iters; ++it) {
            std::array<bool, 32> active{};
            for (uint32_t l = 0; l < 32; ++l) {
                uint32_t r = r0 + l / lanes_per_row;
                uint32_t b = it * lanes_per_row + (l % lanes_per_row);
                active[l] = (r < rows && b < blocks);
            }
            auto refill = [&](uint32_t threshold) -> bool {
                for (uint32_t l = 0; l < 32; ++l) {
                    if (!active[l] || avail[l] >= threshold) continue;
                    if (cursor >= cursor_end) return fail(err, "HMB16 stream underflow");
                    uint16_t w = words[cursor++];
                    buf[l] |= uint32_t(w) << avail[l];
                    avail[l] += 16;
                }
                return true;
            };
            auto decode_one = [&](uint32_t l, uint16_t &sym) -> bool {
                uint8_t idx = uint8_t(buf[l] & 0xFFu);
                uint8_t len = table.lut_len[idx];
                if (len == 0) return fail(err, "HMB16 invalid/inactive Huffman code");
                if (avail[l] < len) return fail(err, "HMB16 decoder avail underflow");
                sym = table.lut_sym16[idx];
                buf[l] >>= len;
                avail[l] -= len;
                ++decoded_this_group;
                return true;
            };
            const bool last_pair = (it + 1u == n_iters);
            for (uint32_t pair = 0; pair < 16; ++pair) {
                if (!(last_pair && pair == 15)) {
                    if (!refill(16)) return false;
                    for (uint32_t l = 0; l < 32; ++l) {
                        if (!active[l]) continue;
                        uint32_t r = r0 + l / lanes_per_row;
                        uint32_t b = it * lanes_per_row + (l % lanes_per_row);
                        uint16_t s0 = 0, s1 = 0;
                        if (!decode_one(l, s0) || !decode_one(l, s1)) return false;
                        size_t base = (size_t(r) * cols + size_t(b) * 32u + pair * 2u);
                        out_syms[base] = s0;
                        out_syms[base + 1] = s1;
                    }
                } else {
                    for (uint32_t k = 0; k < 2; ++k) {
                        if (!refill(8)) return false;
                        for (uint32_t l = 0; l < 32; ++l) {
                            if (!active[l]) continue;
                            uint32_t r = r0 + l / lanes_per_row;
                            uint32_t b = it * lanes_per_row + (l % lanes_per_row);
                            uint16_t s = 0;
                            if (!decode_one(l, s)) return false;
                            size_t base = (size_t(r) * cols + size_t(b) * 32u + 30u + k);
                            out_syms[base] = s;
                        }
                    }
                }
            }
        }
        if (cursor != cursor_end) return fail(err, "HMB16 trailing words left in group");
        for (uint32_t l = 0; l < 32; ++l) {
            if (buf[l] != 0) return fail(err, "HMB16 nonzero trailing pad bits");
        }
        out_counts[g] = decoded_this_group;
    }
    return true;
}

inline bool hmb16_encode(uint32_t rows, uint32_t cols,
                         const std::vector<uint16_t> &bf16,
                         std::vector<uint8_t> &out, Error &err) {
    if (rows == 0 || cols < 32 || (cols % 32u) != 0)
        return fail(err, "HMB16 requires rows>=1 and cols multiple of 32");
    size_t n = 0;
    if (!mul_size(rows, cols, n) || n > 100'000'000)
        return fail(err, "HMB16 n_values out of range");
    if (bf16.size() != n) return fail(err, "HMB16 weight count mismatch");
    if (hmb16_lanes_per_row(cols) != (cols / 32u >= 32u ? 32u : 8u))
        return fail(err, "HMB16 lane derivation mismatch");
    const uint32_t rpg = hmb16_rows_per_group(cols);
    const uint32_t groups = hmb16_groups(rows, cols);

    std::vector<uint16_t> exp_syms(n);
    std::vector<uint16_t> low4_syms(n);
    std::array<uint32_t, kHmbExpSymbols> exp_hist{};
    std::array<uint32_t, kHmbLow4Symbols> low4_hist{};
    for (size_t i = 0; i < n; ++i) {
        uint16_t u = bf16[i];
        uint16_t e = (u >> 7) & 0xFFu;
        uint16_t lo = u & 0x0Fu;
        exp_syms[i] = e;
        low4_syms[i] = lo;
        ++exp_hist[e];
        ++low4_hist[lo];
    }
    CanonicalTable exp_table, low4_table;
    if (!package_merge_lengths(std::vector<uint32_t>(exp_hist.begin(), exp_hist.end()),
                               kMaxCodeLen, /*require_all_active=*/false, exp_table, err))
        return false;
    if (!package_merge_lengths(std::vector<uint32_t>(low4_hist.begin(), low4_hist.end()),
                               kMaxCodeLen, /*require_all_active=*/false, low4_table, err))
        return false;
    if (!build_canonical_table(exp_table, /*require_complete=*/false, err)) return false;
    if (!build_canonical_table(low4_table, /*require_complete=*/false, err)) return false;

    std::vector<uint32_t> exp_off, low4_off;
    std::vector<uint16_t> exp_words, low4_words;
    if (!hmb16_encode_stream<kHmbExpSymbols>(rows, cols, groups, exp_syms, exp_table,
                                             exp_off, exp_words, err))
        return false;
    if (!hmb16_encode_stream<kHmbLow4Symbols>(rows, cols, groups, low4_syms, low4_table,
                                              low4_off, low4_words, err))
        return false;

    const size_t sm_bytes = n / 2u;
    size_t off_bytes = 0;
    if (!mul_size(groups + 1u, 4, off_bytes)) return fail(err, "HMB16 offset overflow");
    size_t off_padded = align16(off_bytes);
    size_t words_exp_bytes = 0, words_low_bytes = 0;
    if (!mul_size(exp_words.size(), 2, words_exp_bytes) ||
        !mul_size(low4_words.size(), 2, words_low_bytes))
        return fail(err, "HMB16 word size overflow");
    size_t exp_padded = align16(words_exp_bytes);
    size_t low_padded = align16(words_low_bytes);
    size_t total = kHmb16HeaderBytes;
    auto add = [&](size_t v) -> bool {
        size_t next = 0;
        if (!add_size(total, v, next)) return false;
        total = next;
        return true;
    };
    if (!add(sm_bytes) || !add(off_padded) || !add(off_padded) || !add(exp_padded) ||
        !add(low_padded))
        return fail(err, "HMB16 size overflow");
    if (exp_words.size() > std::numeric_limits<uint32_t>::max() ||
        low4_words.size() > std::numeric_limits<uint32_t>::max())
        return fail(err, "HMB16 word_count overflow");

    out.assign(total, 0);
    std::memcpy(out.data(), "HMB1", 4);
    write_u32_le(out.data() + 4, 1);
    write_u32_le(out.data() + 8, kHmb16CodecDual);
    write_u32_le(out.data() + 12, 0);
    write_u32_le(out.data() + 16, rows);
    write_u32_le(out.data() + 20, cols);
    write_u32_le(out.data() + 24, rpg);
    write_u32_le(out.data() + 28, groups);
    write_u64_le(out.data() + 32, uint64_t(n));
    write_u32_le(out.data() + 40, uint32_t(exp_words.size()));
    write_u32_le(out.data() + 44, uint32_t(low4_words.size()));
    out[48] = kMaxCodeLen;
    out[49] = kMaxCodeLen;
    for (size_t i = 64; i < 64 + kHmbExpSymbols; ++i) out[i] = exp_table.lens[i - 64];
    for (size_t i = 0; i < kHmbLow4Symbols; ++i) out[320 + i] = low4_table.lens[i];

    // sm_hi3 nibbles.
    for (size_t i = 0; i < n / 2; ++i) {
        uint16_t u0 = bf16[2 * i];
        uint16_t u1 = bf16[2 * i + 1];
        uint8_t n0 = uint8_t((((u0 >> 15) & 1u) << 3) | ((u0 >> 4) & 0x07u));
        uint8_t n1 = uint8_t((((u1 >> 15) & 1u) << 3) | ((u1 >> 4) & 0x07u));
        out[kHmb16HeaderBytes + i] = uint8_t(n0 | (n1 << 4));
    }
    size_t pos = kHmb16HeaderBytes + sm_bytes;
    auto write_offsets = [&](const std::vector<uint32_t> &offs) {
        for (size_t i = 0; i < offs.size(); ++i)
            write_u32_le(out.data() + pos + 4 * i, offs[i]);
        pos += off_padded;
    };
    write_offsets(exp_off);
    write_offsets(low4_off);
    for (uint16_t w : exp_words) {
        out[pos++] = uint8_t(w & 0xFF);
        out[pos++] = uint8_t(w >> 8);
    }
    pos += exp_padded - words_exp_bytes;
    for (uint16_t w : low4_words) {
        out[pos++] = uint8_t(w & 0xFF);
        out[pos++] = uint8_t(w >> 8);
    }
    pos += low_padded - words_low_bytes;
    if (pos != total) return fail(err, "HMB16 internal size mismatch");
    return true;
}

inline bool hmb16_decode(const uint8_t *data, size_t size, Hmb16Decoded &out,
                         Error &err) {
    if (data == nullptr || size < kHmb16HeaderBytes)
        return fail(err, "HMB16 truncated header");
    if (std::memcmp(data, "HMB1", 4) != 0) return fail(err, "HMB16 bad magic");
    if (read_u32_le(data + 4) != 1) return fail(err, "HMB16 bad version");
    if (read_u32_le(data + 8) != kHmb16CodecDual)
        return fail(err, "HMB16 unsupported codec id");
    if (read_u32_le(data + 12) != 0) return fail(err, "HMB16 unsupported flags");
    uint32_t rows = read_u32_le(data + 16);
    uint32_t cols = read_u32_le(data + 20);
    uint32_t rpg = read_u32_le(data + 24);
    uint32_t groups = read_u32_le(data + 28);
    uint64_t n64 = read_u64_le(data + 32);
    uint32_t word_exp = read_u32_le(data + 40);
    uint32_t word_low = read_u32_le(data + 44);
    uint8_t max_exp = data[48];
    uint8_t max_low = data[49];
    if (rows == 0 || cols < 32 || (cols % 32u) != 0)
        return fail(err, "HMB16 bad rows/cols");
    size_t n = 0;
    if (!mul_size(rows, cols, n) || n > 100'000'000)
        return fail(err, "HMB16 n_values out of range");
    if (uint64_t(n) != n64) return fail(err, "HMB16 n_values mismatch");
    const uint32_t expect_rpg = hmb16_rows_per_group(cols);
    const uint32_t expect_groups = hmb16_groups(rows, cols);
    if (rpg != expect_rpg || groups != expect_groups)
        return fail(err, "HMB16 group geometry mismatch");
    if (!(max_exp >= 1 && max_exp <= kMaxCodeLen) ||
        !(max_low >= 1 && max_low <= kMaxCodeLen))
        return fail(err, "HMB16 max code length out of range");
    if (!all_zero(data + 50, 14)) return fail(err, "HMB16 reserved header nonzero");
    for (size_t i = 0; i < kHmbExpSymbols; ++i) {
        uint8_t l = data[64 + i];
        if (l > max_exp) return fail(err, "HMB16 exp_len out of range");
    }
    for (size_t i = 0; i < kHmbLow4Symbols; ++i) {
        uint8_t l = data[320 + i];
        if (l > max_low) return fail(err, "HMB16 low4_len out of range");
    }

    const size_t sm_bytes = n / 2u;
    size_t off_bytes = 0;
    if (!mul_size(groups + 1u, 4, off_bytes)) return fail(err, "HMB16 offset overflow");
    size_t off_padded = align16(off_bytes);
    size_t words_exp_bytes = 0, words_low_bytes = 0;
    if (!mul_size(word_exp, 2, words_exp_bytes) ||
        !mul_size(word_low, 2, words_low_bytes))
        return fail(err, "HMB16 word bytes overflow");
    size_t exp_padded = align16(words_exp_bytes);
    size_t low_padded = align16(words_low_bytes);
    size_t total = kHmb16HeaderBytes;
    auto add = [&](size_t v) -> bool {
        size_t next = 0;
        if (!add_size(total, v, next)) return false;
        total = next;
        return true;
    };
    if (!add(sm_bytes) || !add(off_padded) || !add(off_padded) || !add(exp_padded) ||
        !add(low_padded))
        return fail(err, "HMB16 size overflow");
    if (size != total) return fail(err, "HMB16 total length mismatch");

    size_t pos = kHmb16HeaderBytes + sm_bytes;
    const uint8_t *off_exp_ptr = data + pos;
    if (!all_zero(off_exp_ptr + off_bytes, off_padded - off_bytes))
        return fail(err, "HMB16 exp offset pad nonzero");
    std::vector<uint32_t> off_exp(groups + 1);
    for (uint32_t i = 0; i <= groups; ++i) off_exp[i] = read_u32_le(off_exp_ptr + 4 * i);
    pos += off_padded;
    const uint8_t *off_low_ptr = data + pos;
    if (!all_zero(off_low_ptr + off_bytes, off_padded - off_bytes))
        return fail(err, "HMB16 low4 offset pad nonzero");
    std::vector<uint32_t> off_low(groups + 1);
    for (uint32_t i = 0; i <= groups; ++i) off_low[i] = read_u32_le(off_low_ptr + 4 * i);
    pos += off_padded;
    const uint8_t *exp_words_ptr = data + pos;
    if (!all_zero(exp_words_ptr + words_exp_bytes, exp_padded - words_exp_bytes))
        return fail(err, "HMB16 exp words pad nonzero");
    std::vector<uint16_t> exp_words(word_exp);
    for (size_t i = 0; i < word_exp; ++i)
        exp_words[i] = uint16_t(exp_words_ptr[2 * i]) |
                       (uint16_t(exp_words_ptr[2 * i + 1]) << 8);
    pos += exp_padded;
    const uint8_t *low_words_ptr = data + pos;
    if (!all_zero(low_words_ptr + words_low_bytes, low_padded - words_low_bytes))
        return fail(err, "HMB16 low4 words pad nonzero");
    std::vector<uint16_t> low_words(word_low);
    for (size_t i = 0; i < word_low; ++i)
        low_words[i] = uint16_t(low_words_ptr[2 * i]) |
                       (uint16_t(low_words_ptr[2 * i + 1]) << 8);
    pos += low_padded;
    if (pos != size) return fail(err, "HMB16 internal offset mismatch");

    std::vector<uint16_t> exp_syms(n, 0), low4_syms(n, 0);
    std::vector<uint32_t> counts_unused;
    if (!hmb16_decode_stream<kHmbExpSymbols>(rows, cols, groups, data + 64,
                                             off_exp.data(), word_exp, exp_words.data(),
                                             exp_syms, counts_unused, err))
        return false;
    if (!hmb16_decode_stream<kHmbLow4Symbols>(rows, cols, groups, data + 320,
                                              off_low.data(), word_low, low_words.data(),
                                              low4_syms, counts_unused, err))
        return false;

    std::vector<uint16_t> bf16(n);
    for (size_t i = 0; i < n; ++i) {
        uint8_t packed = data[kHmb16HeaderBytes + (i >> 1)];
        uint8_t nib = uint8_t((i & 1u) ? (packed >> 4) : (packed & 0x0Fu));
        uint16_t sign = uint16_t((nib & 8u) << 12);
        uint16_t hi3 = uint16_t((nib & 7u) << 4);
        uint16_t exp = uint16_t(exp_syms[i] & 0xFFu) << 7;
        uint16_t lo = uint16_t(low4_syms[i] & 0x0Fu);
        bf16[i] = uint16_t(sign | exp | hi3 | lo);
    }
    out = Hmb16Decoded{};
    out.rows = rows;
    out.cols = cols;
    for (size_t i = 0; i < kHmbExpSymbols; ++i) out.exp_len[i] = data[64 + i];
    for (size_t i = 0; i < kHmbLow4Symbols; ++i) out.low4_len[i] = data[320 + i];
    out.bf16 = std::move(bf16);
    return true;
}

// HMB16 eligibility model from A5 section 4.2 / 7.2: HMB16 is chosen only
// when it saves at least 1.5% over the DF11-Lockstep model AND the low-4
// distribution shows measured skew. Here skew is conservatively >=15% low4==0
// (attention tensors measured 16.6-47.8%; head/embed/vision ~6.2%).
struct Hmb16Eligibility {
    bool eligible = false;
    bool savings_ok = false;
    bool skew_ok = false;
    double savings_pct = 0.0;
    double low4_zero_pct = 0.0;
    double df11_model_bytes = 0.0;
    double hmb16_model_bytes = 0.0;
};

inline Hmb16Eligibility hmb16_eligibility(const std::vector<uint16_t> &bf16_weights,
                                          size_t container_bytes) {
    Hmb16Eligibility r;
    const size_t n = bf16_weights.size();
    if (n == 0) return r;
    std::array<uint64_t, kHmbExpSymbols> eh{};
    std::array<uint64_t, kHmbLow4Symbols> lh{};
    for (uint16_t u : bf16_weights) {
        ++eh[(u >> 7) & 0xFFu];
        ++lh[u & 0x0Fu];
    }
    r.low4_zero_pct = 100.0 * double(lh[0]) / double(n);
    // Modeled DF11-Lockstep size from A5_entropy.py lines 406-408:
    // header + raw sign/mantissa bytes + exp huffman + 0.06*n/8 escape/table.
    double exp_bits = 0.0, low_bits = 0.0;
    for (size_t i = 0; i < kHmbExpSymbols; ++i) {
        if (!eh[i]) continue;
        double p = double(eh[i]) / double(n);
        exp_bits += double(eh[i]) * (-std::log2(p));
    }
    for (size_t i = 0; i < kHmbLow4Symbols; ++i) {
        if (!lh[i]) continue;
        double p = double(lh[i]) / double(n);
        low_bits += double(lh[i]) * (-std::log2(p));
    }
    r.df11_model_bytes = 96.0 + double(n) + exp_bits / 8.0 + 0.06 * double(n) / 8.0;
    r.hmb16_model_bytes = 96.0 + 0.5 * double(n) + (exp_bits + low_bits) / 8.0 +
                          0.12 * double(n) / 8.0;
    if (container_bytes > 0) r.hmb16_model_bytes = double(container_bytes);
    r.savings_pct = 100.0 * (r.df11_model_bytes - r.hmb16_model_bytes) /
                    r.df11_model_bytes;
    r.savings_ok = r.savings_pct >= 1.5;
    r.skew_ok = r.low4_zero_pct >= 15.0;
    r.eligible = r.savings_ok && r.skew_ok;
    return r;
}

} // namespace hmf8_oracle

#endif // HALOMESH_HMF8_ORACLE_HPP
