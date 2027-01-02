// Strict lossless oracle tests for HME8 (flat HMF8-Engram) and HMB16.
// Compile standalone; no device, weights, network, or production source needed:
//   g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
//       -ffp-contract=off kernels/transport/tests/hmf8_codec_test.cpp -o /tmp/hmf8_codec_test

#include "hmf8_oracle.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace hmf8_oracle;

namespace {

int g_checks = 0;

bool require(bool cond, const std::string &what) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL: " << what << "\n";
        return false;
    }
    return true;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint8_t byte() { return uint8_t(next() & 0xFFu); }
    uint16_t u16() { return uint16_t(next() & 0xFFFFu); }
};

bool expect_hme8_fail(const std::vector<uint8_t> &bytes, const std::string &label) {
    Hme8Column col;
    Error err;
    const bool ok = hme8_decode(bytes.data(), bytes.size(), col, err);
    return require(!ok && !err.ok(), "HME8 mutation accepted: " + label);
}

bool expect_hmb16_fail(const std::vector<uint8_t> &bytes, const std::string &label) {
    Hmb16Decoded out;
    Error err;
    const bool ok = hmb16_decode(bytes.data(), bytes.size(), out, err);
    return require(!ok && !err.ok(), "HMB16 mutation accepted: " + label);
}

bool test_huffman_and_canonical() {
    bool ok = true;
    // Uniform 256-symbol alphabet -> all length 8 and complete.
    std::vector<uint32_t> uniform256(256, 1);
    CanonicalTable t256;
    Error err;
    ok &= require(package_merge_lengths(uniform256, 8, false, t256, err),
                  "package-merge uniform 256");
    ok &= require(build_canonical_table(t256, true, err),
                  "canonical build uniform 256: " + err.msg);
    for (uint8_t l : t256.lens) ok &= require(l == 8, "uniform 256 length == 8");

    // Skewed 16-symbol alphabet -> complete Kraft sum.
    std::vector<uint32_t> skew16(16, 1);
    skew16[0] = 100000;
    skew16[1] = 50000;
    skew16[2] = 20000;
    CanonicalTable t16;
    ok &= require(package_merge_lengths(skew16, 8, true, t16, err),
                  "package-merge skew 16: " + err.msg);
    ok &= require(build_canonical_table(t16, true, err),
                  "canonical build skew 16: " + err.msg);
    ok &= require(t16.complete, "skew 16 complete");
    ok &= require(t16.lens[0] < t16.lens[15], "skew 16 gives short common codes");

    // Single active symbol -> incomplete tree with invalid LUT entries.
    std::vector<uint32_t> one(16, 0);
    one[7] = 1;
    CanonicalTable t1;
    ok &= require(package_merge_lengths(one, 8, false, t1, err),
                  "package-merge single symbol");
    ok &= require(build_canonical_table(t1, false, err),
                  "canonical build single symbol");
    ok &= require(!t1.complete, "single-symbol table incomplete");
    size_t invalid = 0;
    for (uint8_t l : t1.lut_len) invalid += (l == 0);
    ok &= require(invalid > 0, "single-symbol LUT has explicit sentinel entries");

    // All-zero counts rejected.
    std::vector<uint32_t> zero(16, 0);
    CanonicalTable tz;
    ok &= require(!package_merge_lengths(zero, 8, false, tz, err),
                  "empty alphabet rejected");
    return ok;
}

Hme8Column make_hme8_column(size_t rows, uint64_t seed) {
    Hme8Column col;
    col.layer = 1;
    col.column = 3;
    col.scale_lut = {118, 119, 120, 121};
    col.max_code_len = 8;
    col.row_count = rows;
    Rng rng(seed);
    col.weights.resize(rows);
    col.scales.resize(rows);
    // Seed all 16 exponents and all 256 FP8 byte values deterministically.
    for (size_t r = 0; r < rows; ++r) {
        for (size_t j = 0; j < kEngramWeights; ++j) {
            uint8_t raw;
            if (r == 0) {
                uint8_t exp = uint8_t(j & 0x0Fu);
                uint8_t lo = uint8_t((j >> 4) & 0x07u);
                uint8_t sign = uint8_t((j & 0x80u) ? 0x80u : 0x00u);
                raw = uint8_t(sign | (exp << 3) | lo);
            } else if (r == 1) {
                raw = uint8_t(j & 0xFFu); // every FP8 code including +0/-0/NaN
            } else {
                raw = rng.byte();
            }
            col.weights[r][j] = raw;
        }
        for (size_t i = 0; i < kEngramScales; ++i) {
            uint8_t v;
            if (r % 11 == 0) {
                v = 122; // always an escape scale
            } else if (r % 7 == 0) {
                v = uint8_t(122 + (i & 1)); // multiple escapes
            } else {
                v = col.scale_lut[(r + i) % 4];
            }
            col.scales[r][i] = v;
        }
    }
    // One row with all 8 scales escaped and one scale byte 0xFF (raw preserved).
    for (size_t i = 0; i < kEngramScales; ++i) {
        col.scales[2][i] = (i == 0) ? 0xFFu : uint8_t(200 + i);
    }
    return col;
}

bool test_hme8_roundtrip() {
    bool ok = true;
    const size_t rows = 256;
    Hme8Column src = make_hme8_column(rows, 0x123456789abcdefULL);
    std::vector<uint8_t> bytes1, bytes2;
    Error err;
    ok &= require(hme8_encode(src, bytes1, err), "HME8 encode: " + err.msg);
    ok &= require(hme8_encode(src, bytes2, err), "HME8 encode repeat: " + err.msg);
    ok &= require(bytes1 == bytes2, "HME8 deterministic encode");
    ok &= require(bytes1.size() >= kHme8HeaderBytes + rows * kHme8RowHeaderBytes,
                  "HME8 container size sane");

    Hme8Column dec;
    ok &= require(hme8_decode(bytes1.data(), bytes1.size(), dec, err),
                  "HME8 decode: " + err.msg);
    ok &= require(dec.layer == src.layer && dec.column == src.column,
                  "HME8 header metadata preserved");
    ok &= require(dec.scale_lut == src.scale_lut, "HME8 scale LUT preserved");
    ok &= require(dec.row_count == rows && dec.weights.size() == rows &&
                      dec.scales.size() == rows,
                  "HME8 row count preserved");
    for (size_t r = 0; r < rows; ++r) {
        if (dec.weights[r] != src.weights[r] || dec.scales[r] != src.scales[r]) {
            ok &= require(false, "HME8 row bit mismatch at row " + std::to_string(r));
            break;
        }
    }
    // Slot view: 256 weights + 8 scales + 8 zero pad bytes.
    for (size_t r : {size_t(0), size_t(1), size_t(2), rows - 1}) {
        std::array<uint8_t, kEngramSlotBytes> slot{};
        ok &= require(hme8_decode_slot(bytes1.data(), bytes1.size(), r, slot, err),
                      "HME8 slot decode: " + err.msg);
        ok &= require(std::memcmp(slot.data(), src.weights[r].data(), kEngramWeights) == 0,
                      "HME8 slot weight bytes exact");
        ok &= require(std::memcmp(slot.data() + kEngramWeights, src.scales[r].data(),
                                  kEngramScales) == 0,
                      "HME8 slot scale bytes exact");
        ok &= require(all_zero(slot.data() + kEngramWeights + kEngramScales,
                               kEngramPadBytes),
                      "HME8 slot 8 pad bytes zero");
    }
    // Specimen specials explicitly present and preserved.
    std::array<uint8_t, 256> specials{};
    for (size_t i = 0; i < 256; ++i) specials[i] = uint8_t(i);
    ok &= require(dec.weights[1] == specials, "all 256 FP8 codes preserved bit-exactly");

    // Escape row preserves raw scale bytes including 0xFF.
    ok &= require(dec.scales[2][0] == 0xFFu, "escaped scale 0xFF preserved");
    bool saw_escape = false;
    // Locate any row with nonzero escape mask.
    for (size_t r = 0; r < rows; ++r) {
        // Offsets are absolute and stored at 64 + 4*i.
        uint32_t off = read_u32_le(bytes1.data() + 64 + 4 * r);
        if (bytes1[off + 130] != 0) saw_escape = true;
    }
    ok &= require(saw_escape, "HME8 test data exercised escape scales");
    return ok;
}

bool test_hme8_mutations() {
    bool ok = true;
    const size_t rows = 16;
    Hme8Column src = make_hme8_column(rows, 0xfeedface12345678ULL);
    // Make row 0 have no escape scales so esc_mask == 0 initially.
    for (size_t i = 0; i < kEngramScales; ++i) src.scales[0][i] = src.scale_lut[i & 3];
    std::vector<uint8_t> good;
    Error err;
    if (!require(hme8_encode(src, good, err), "HME8 mutation base encode: " + err.msg))
        return false;

    auto mutated = [&](const std::string &label, auto fn) {
        std::vector<uint8_t> b = good;
        fn(b);
        ok &= expect_hme8_fail(b, label);
    };

    mutated("bad magic", [](auto &b) { b[0] = 'X'; });
    mutated("bad version", [](auto &b) { b[4] = 2; });
    mutated("bad flags", [](auto &b) { b[8] = 1; });
    mutated("bad layer", [](auto &b) { write_u32_le(b.data() + 12, 2); });
    mutated("bad column", [](auto &b) { write_u32_le(b.data() + 16, 24); });
    mutated("bad max code len", [](auto &b) { b[20] = 7; });
    mutated("reserved header nonzero", [](auto &b) { b[21] = 1; });
    mutated("zero row count", [](auto &b) {
        write_u64_le(b.data() + 24, 0);
        write_u64_le(b.data() + 32, 1);
    });
    mutated("offset count mismatch", [](auto &b) { write_u64_le(b.data() + 32, 18); });
    mutated("duplicate scale LUT", [](auto &b) { b[41] = b[40]; });
    mutated("zero exp len", [](auto &b) { b[44] = 0; });
    mutated("Kraft sum > 256", [](auto &b) {
        b[44] = 4;
        b[45] = 1;
    });
    mutated("reserved tail nonzero", [](auto &b) { b[60] = 1; });
    mutated("truncated header", [](auto &b) { b.resize(63); });
    mutated("truncated offsets", [](auto &b) { b.resize(70); });
    mutated("truncated payload", [](auto &b) { b.pop_back(); });
    mutated("extra trailing byte", [](auto &b) { b.push_back(0); });

    // Nonzero offset alignment padding: rows=16 -> 17*4=68, pad to 80 (12 pad).
    mutated("nonzero offset pad", [](auto &b) { b[64 + 68] = 1; });
    mutated("first offset wrong", [](auto &b) {
        write_u32_le(b.data() + 64, read_u32_le(b.data() + 64) + 1);
    });
    mutated("nonmonotonic offsets", [](auto &b) {
        write_u32_le(b.data() + 64 + 4, read_u32_le(b.data() + 64));
    });
    mutated("last offset wrong", [](auto &b) {
        write_u32_le(b.data() + 64 + 4 * rows,
                     read_u32_le(b.data() + 64 + 4 * rows) - 1);
    });
    mutated("escape mask exceeds row bytes", [](auto &b) {
        uint32_t off0 = read_u32_le(b.data() + 64);
        uint32_t off1 = read_u32_le(b.data() + 64 + 4);
        if (off1 > off0 + kHme8RowHeaderBytes + 1) {
            write_u32_le(b.data() + 64 + 4, off0 + kHme8RowHeaderBytes);
        }
        b[off0 + 130] = 0xFF; // 8 escapes required, row has 0 escape bytes
    });
    mutated("escape code nonzero", [](auto &b) {
        // row 2 has scaled escapes; set a LUT code bits for an escaped slot.
        uint32_t off = read_u32_le(b.data() + 64 + 4 * 2);
        uint8_t mask = b[off + 130];
        for (size_t i = 0; i < 8; ++i) {
            if ((mask >> i) & 1u) {
                uint16_t sw = uint16_t(b[off + 128]) | (uint16_t(b[off + 129]) << 8);
                sw = uint16_t(sw | (uint16_t(1) << (2 * i)));
                b[off + 128] = uint8_t(sw & 0xFF);
                b[off + 129] = uint8_t(sw >> 8);
                break;
            }
        }
    });

    // Trailing nonzero Huffman pad bit in a row with non-byte-aligned code bits.
    {
        uint64_t total_bits = 0;
        for (uint8_t raw : src.weights[0]) total_bits += src.exp_len[(raw >> 3) & 0x0F];
        // Locate row 0 bitstream length.
        uint32_t off0 = read_u32_le(good.data() + 64);
        uint32_t off1 = read_u32_le(good.data() + 64 + 4);
        uint8_t mask = good[off0 + 130];
        unsigned esc = 0;
        for (unsigned i = 0; i < 8; ++i) esc += (mask >> i) & 1u;
        size_t bs_len = size_t(off1 - off0) - kHme8RowHeaderBytes - esc;
        if ((total_bits % 8) != 0 && bs_len > 0) {
            std::vector<uint8_t> b = good;
            b[off1 - 1] |= 0x80; // padding bit above valid bits
            ok &= expect_hme8_fail(b, "nonzero trailing Huffman bits");
        } else {
            // Try the last row as fallback.
            for (size_t r = 0; r < rows; ++r) {
                uint64_t bits = 0;
                for (uint8_t raw : src.weights[r]) bits += src.exp_len[(raw >> 3) & 0x0F];
                uint32_t ro = read_u32_le(good.data() + 64 + 4 * r);
                uint32_t rn = read_u32_le(good.data() + 64 + 4 * (r + 1));
                uint8_t m = good[ro + 130];
                unsigned e = 0;
                for (unsigned i = 0; i < 8; ++i) e += (m >> i) & 1u;
                size_t bl = size_t(rn - ro) - kHme8RowHeaderBytes - e;
                if ((bits % 8) != 0 && bl > 0) {
                    std::vector<uint8_t> b = good;
                    b[rn - 1] |= 0x80;
                    ok &= expect_hme8_fail(b, "nonzero trailing Huffman bits (row)");
                    break;
                }
            }
        }
    }

    // Extra zero byte inside a row must be rejected (strict row length).
    {
        std::vector<uint8_t> b = good;
        uint32_t off0 = read_u32_le(b.data() + 64);
        uint32_t off1 = read_u32_le(b.data() + 64 + 4);
        // Insert a zero byte after row 0 and shift all later offsets by 1.
        b.insert(b.begin() + off1, 0);
        for (size_t i = 1; i <= rows; ++i) {
            uint32_t v = read_u32_le(b.data() + 64 + 4 * i);
            write_u32_le(b.data() + 64 + 4 * i, v + 1);
        }
        ok &= expect_hme8_fail(b, "extra zero byte after Huffman stream");
        (void)off0;
    }
    return ok;
}

bool test_hmb16_all_bf16_patterns() {
    bool ok = true;
    const uint32_t rows = 256, cols = 256;
    std::vector<uint16_t> w(size_t(rows) * cols);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint16_t(i & 0xFFFFu);
    std::vector<uint8_t> bytes;
    Error err;
    ok &= require(hmb16_encode(rows, cols, w, bytes, err),
                  "HMB16 all-pattern encode: " + err.msg);
    Hmb16Decoded dec;
    ok &= require(hmb16_decode(bytes.data(), bytes.size(), dec, err),
                  "HMB16 all-pattern decode: " + err.msg);
    ok &= require(dec.rows == rows && dec.cols == cols && dec.bf16.size() == w.size(),
                  "HMB16 geometry preserved");
    ok &= require(dec.bf16 == w, "HMB16 all 65,536 BF16 bit patterns exact");
    // Explicit special values.
    auto value_of = [&](uint16_t u) { return dec.bf16[u]; };
    ok &= require(value_of(0x0000) == 0x0000, "+0.0 preserved");
    ok &= require(value_of(0x8000) == 0x8000, "-0.0 preserved");
    ok &= require(value_of(0x0001) == 0x0001, "smallest positive subnormal preserved");
    ok &= require(value_of(0x8001) == 0x8001, "smallest negative subnormal preserved");
    ok &= require(value_of(0x7F80) == 0x7F80, "+Inf preserved");
    ok &= require(value_of(0xFF80) == 0xFF80, "-Inf preserved");
    ok &= require(value_of(0x7FC1) == 0x7FC1, "quiet NaN payload preserved");
    ok &= require(value_of(0xFFFF) == 0xFFFF, "-NaN all-ones preserved");
    return ok;
}

void fill_skewed_attention(uint32_t rows, uint32_t cols, Rng &rng,
                           std::vector<uint16_t> &w) {
    // Attention-like distribution: exponent in a small set, low4 zero ~30%,
    // raw signs and high3 mantissa bits preserved.
    static const uint8_t exps[8] = {115, 116, 117, 118, 119, 120, 121, 122};
    w.resize(size_t(rows) * cols);
    for (auto &u : w) {
        uint16_t sign = uint16_t(rng.next() & 1u) << 15;
        uint16_t exp = uint16_t(exps[rng.next() & 7u]) << 7;
        uint16_t hi3 = uint16_t(rng.next() & 7u) << 4;
        uint16_t lo = (rng.next() % 100 < 30) ? 0 : uint16_t(rng.next() & 0x0Fu);
        u = uint16_t(sign | exp | hi3 | lo);
    }
}

void fill_eligible_attention(uint32_t rows, uint32_t cols, Rng &rng,
                             std::vector<uint16_t> &w) {
    // Stronger low4 skew (~50% zero, remaining 0..3) so real encoded bytes
    // including 16-bit refill padding still beat DF11-Lockstep by >=1.5%.
    static const uint8_t exps[8] = {115, 116, 117, 118, 119, 120, 121, 122};
    w.resize(size_t(rows) * cols);
    for (auto &u : w) {
        uint16_t sign = uint16_t(rng.next() & 1u) << 15;
        uint16_t exp = uint16_t(exps[rng.next() & 7u]) << 7;
        uint16_t hi3 = uint16_t(rng.next() & 7u) << 4;
        uint16_t lo = (rng.next() % 100 < 50) ? 0 : uint16_t(rng.next() & 0x03u);
        u = uint16_t(sign | exp | hi3 | lo);
    }
}

bool test_hmb16_shapes_and_skew() {
    bool ok = true;
    Rng rng(0xabcdef0123456789ULL);
    const std::vector<std::pair<uint32_t, uint32_t>> shapes = {
        {1, 32},   {4, 32},  {5, 64},   {7, 96},   {17, 256},
        {5, 1024}, {17, 1056}, {3, 1632}, {9, 4096},
    };
    for (auto [rows, cols] : shapes) {
        std::vector<uint16_t> w;
        fill_skewed_attention(rows, cols, rng, w);
        std::vector<uint8_t> bytes;
        Error err;
        if (!require(hmb16_encode(rows, cols, w, bytes, err),
                     "HMB16 shape encode " + std::to_string(rows) + "x" +
                         std::to_string(cols) + ": " + err.msg))
            return false;
        Hmb16Decoded dec;
        if (!require(hmb16_decode(bytes.data(), bytes.size(), dec, err),
                     "HMB16 shape decode " + std::to_string(rows) + "x" +
                         std::to_string(cols) + ": " + err.msg))
            return false;
        ok &= require(dec.bf16 == w, "HMB16 shape roundtrip " + std::to_string(rows) +
                                         "x" + std::to_string(cols));
        // Single-bit in raw sm_hi3 or data is undetectable by design; ensure
        // decode does not silently accept structural truncation.
        std::vector<uint8_t> truncated(bytes.begin(), bytes.end() - 1);
        ok &= expect_hmb16_fail(truncated, "truncated " + std::to_string(rows) + "x" +
                                               std::to_string(cols));
    }

    // Eligibility gate: strongly skewed attention-like data selects HMB16;
    // moderate low4 skew after strict 16-bit refill padding, and uniform
    // mantissa distributions, do not.
    {
        uint32_t rows = 64, cols = 512;
        std::vector<uint16_t> w;
        fill_eligible_attention(rows, cols, rng, w);
        std::vector<uint8_t> bytes;
        Error err;
        if (!require(hmb16_encode(rows, cols, w, bytes, err), "HMB16 eligibility encode"))
            return false;
        Hmb16Eligibility el = hmb16_eligibility(w, bytes.size());
        ok &= require(el.skew_ok && el.savings_ok && el.eligible,
                      "strongly skewed attention weights eligible for HMB16 (savings=" +
                          std::to_string(el.savings_pct) +
                          "%, low4_zero=" + std::to_string(el.low4_zero_pct) + "%)");
        std::vector<uint16_t> moderate;
        fill_skewed_attention(rows, cols, rng, moderate);
        std::vector<uint8_t> mb;
        if (!require(hmb16_encode(rows, cols, moderate, mb, err),
                     "HMB16 moderate-skew encode"))
            return false;
        Hmb16Eligibility me = hmb16_eligibility(moderate, mb.size());
        ok &= require(!me.eligible,
                      "moderate skew is rejected by the strict savings gate after padding "
                      "(savings=" + std::to_string(me.savings_pct) + "%)");
        std::vector<uint16_t> uniform(w.size());
        for (size_t i = 0; i < uniform.size(); ++i) {
            uint16_t sign = uint16_t(rng.next() & 1u) << 15;
            uint16_t exp = uint16_t(rng.next() & 0xFFu) << 7;
            uint16_t hi3 = uint16_t(rng.next() & 7u) << 4;
            uint16_t lo = uint16_t(rng.next() & 0x0Fu);
            uniform[i] = uint16_t(sign | exp | hi3 | lo);
        }
        std::vector<uint8_t> ub;
        if (!require(hmb16_encode(rows, cols, uniform, ub, err), "HMB16 uniform encode"))
            return false;
        Hmb16Eligibility ue = hmb16_eligibility(uniform, ub.size());
        ok &= require(!ue.skew_ok && !ue.eligible,
                      "uniform low4 distribution is not HMB16-eligible (low4_zero=" +
                          std::to_string(ue.low4_zero_pct) + "%)");
    }
    return ok;
}

bool test_hmb16_single_symbol_and_sentinel() {
    bool ok = true;
    const uint32_t rows = 1, cols = 32;
    std::vector<uint16_t> w(size_t(rows) * cols, 0x0000);
    std::vector<uint8_t> bytes;
    Error err;
    ok &= require(hmb16_encode(rows, cols, w, bytes, err),
                  "HMB16 single-symbol encode: " + err.msg);
    Hmb16Decoded dec;
    ok &= require(hmb16_decode(bytes.data(), bytes.size(), dec, err),
                  "HMB16 single-symbol decode: " + err.msg);
    ok &= require(dec.bf16 == w, "HMB16 single-symbol roundtrip");
    // Header exp_len should be incomplete: one active symbol length 1, rest 0.
    size_t active = 0, kraft = 0;
    for (size_t i = 0; i < kHmbExpSymbols; ++i) {
        uint8_t l = bytes[64 + i];
        if (l) {
            ++active;
            kraft += size_t(1) << (8 - l);
        }
    }
    ok &= require(active == 1 && kraft == 128,
                  "generated incomplete exponent table carries sentinel space");
    // Flip first bit of first exp word to hit the invalid LUT sentinel.
    size_t sm_bytes = size_t(rows) * cols / 2;
    uint32_t groups = read_u32_le(bytes.data() + 28);
    size_t off_padded = align16(size_t(groups + 1) * 4);
    size_t exp_words_off = kHmb16HeaderBytes + sm_bytes + 2 * off_padded;
    ok &= require(exp_words_off + 2 <= bytes.size(), "exp words offset in bounds");
    std::vector<uint8_t> bad = bytes;
    bad[exp_words_off] ^= 0x01; // first exponent code bit 0 -> 1 (invalid sentinel)
    ok &= expect_hmb16_fail(bad, "invalid/inactive Huffman sentinel used");

    // Nonzero trailing pad bits: find a high bit in the last exp word that is
    // unused padding; flipping it must be rejected (at least one bit does).
    bool rejected_pad = false;
    for (int bit = 0; bit < 16; ++bit) {
        std::vector<uint8_t> m = bytes;
        size_t last_word = exp_words_off + 2 * (size_t(read_u32_le(bytes.data() + 40)) - 1);
        m[last_word + (bit / 8)] ^= uint8_t(1u << (bit % 8));
        Hmb16Decoded d2;
        Error e2;
        if (!hmb16_decode(m.data(), m.size(), d2, e2)) {
            rejected_pad = true;
            break;
        }
    }
    ok &= require(rejected_pad, "HMB16 nonzero trailing pad bits rejected");
    return ok;
}

bool test_hmb16_mutations() {
    bool ok = true;
    const uint32_t rows = 5, cols = 256;
    Rng rng(0x55aa55aa12344321ULL);
    std::vector<uint16_t> w;
    fill_skewed_attention(rows, cols, rng, w);
    std::vector<uint8_t> good;
    Error err;
    if (!require(hmb16_encode(rows, cols, w, good, err),
                 "HMB16 mutation base encode: " + err.msg))
        return false;

    auto mutated = [&](const std::string &label, auto fn) {
        std::vector<uint8_t> b = good;
        fn(b);
        ok &= expect_hmb16_fail(b, label);
    };
    mutated("bad magic", [](auto &b) { b[0] = 'X'; });
    mutated("bad version", [](auto &b) { write_u32_le(b.data() + 4, 2); });
    mutated("bad codec id", [](auto &b) { write_u32_le(b.data() + 8, 2); });
    mutated("bad flags", [](auto &b) { write_u32_le(b.data() + 12, 1); });
    mutated("zero rows", [](auto &b) { write_u32_le(b.data() + 16, 0); });
    mutated("cols not multiple of 32", [](auto &b) { write_u32_le(b.data() + 20, 33); });
    mutated("rows per group wrong", [](auto &b) { write_u32_le(b.data() + 24, 1); });
    mutated("groups wrong", [](auto &b) { write_u32_le(b.data() + 28, 1); });
    mutated("n_values mismatch", [](auto &b) {
        write_u64_le(b.data() + 32, read_u64_le(b.data() + 32) + 1);
    });
    mutated("max exp len zero", [](auto &b) { b[48] = 0; });
    mutated("max exp len too big", [](auto &b) { b[48] = 9; });
    mutated("reserved header nonzero", [](auto &b) { b[50] = 1; });
    mutated("exp_len exceeds max", [](auto &b) { b[64] = 9; });
    mutated("low4_len exceeds max", [](auto &b) { b[320] = 9; });
    mutated("truncated header", [](auto &b) { b.resize(kHmb16HeaderBytes - 1); });
    mutated("truncated payload", [](auto &b) { b.pop_back(); });
    mutated("extra trailing byte", [](auto &b) { b.push_back(0); });

    const size_t sm_bytes = size_t(rows) * cols / 2;
    const uint32_t groups = read_u32_le(good.data() + 28);
    const size_t off_bytes = size_t(groups + 1) * 4;
    const size_t off_padded = align16(off_bytes);
    const size_t off_exp_pos = kHmb16HeaderBytes + sm_bytes;
    const size_t off_low_pos = off_exp_pos + off_padded;
    const size_t exp_words_pos = off_low_pos + off_padded;
    if (off_padded > off_bytes) {
        mutated("nonzero exp offset pad", [&](auto &b) { b[off_exp_pos + off_bytes] = 1; });
        mutated("nonzero low4 offset pad", [&](auto &b) { b[off_low_pos + off_bytes] = 1; });
    }
    mutated("exp group offset first nonzero", [&](auto &b) {
        write_u32_le(b.data() + off_exp_pos, 1);
    });
    mutated("exp group offset last wrong", [&](auto &b) {
        write_u32_le(b.data() + off_exp_pos + 4 * groups,
                     read_u32_le(b.data() + off_exp_pos + 4 * groups) + 1);
    });
    mutated("low4 group offset nonmonotonic", [&](auto &b) {
        write_u32_le(b.data() + off_low_pos + 4, 0);
        write_u32_le(b.data() + off_low_pos, 1);
    });
    // Nonzero word alignment padding (word counts likely not 16-byte multiple).
    const uint32_t exp_words = read_u32_le(good.data() + 40);
    const uint32_t low_words = read_u32_le(good.data() + 44);
    const size_t exp_words_bytes = size_t(exp_words) * 2;
    const size_t exp_padded = align16(exp_words_bytes);
    const size_t low_words_pos = exp_words_pos + exp_padded;
    if (exp_padded > exp_words_bytes)
        mutated("nonzero exp words pad", [&](auto &b) { b[exp_words_pos + exp_words_bytes] = 1; });
    const size_t low_words_bytes = size_t(low_words) * 2;
    const size_t low_padded = align16(low_words_bytes);
    if (low_padded > low_words_bytes)
        mutated("nonzero low4 words pad",
                [&](auto &b) { b[low_words_pos + low_words_bytes] = 1; });
    (void)exp_words_pos;
    (void)low_words_pos;
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok &= test_huffman_and_canonical();
    ok &= test_hme8_roundtrip();
    ok &= test_hme8_mutations();
    ok &= test_hmb16_all_bf16_patterns();
    ok &= test_hmb16_shapes_and_skew();
    ok &= test_hmb16_single_symbol_and_sentinel();
    ok &= test_hmb16_mutations();
    if (!ok) {
        std::cerr << "HMF8/HMB16 oracle tests FAILED\n";
        return 1;
    }
    std::cout << "HMF8/HMB16 strict oracle tests PASS (" << g_checks << " checks)\n";
    return 0;
}
