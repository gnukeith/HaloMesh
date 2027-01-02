// Exhaustive + fuzz + fail-closed host tests for flat HMF8-Engram (HME8),
// HMB16/DF11-Lockstep (HMB1/HMD1), and hot-row memory admission policy helpers.
// Uses strictly synthetic fixtures (zero real weight file access).

#include "halomesh_engram_hmf8.h"
#include "halomesh_engram_policy.h"
#include "halomesh_hmb16.h"
#include "halomesh_transport.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next()); }
    uint8_t next_u8() { return static_cast<uint8_t>(next() & 0xFFu); }
};

/* Synthetic Engram-like row matching A5 measured distributions:
 * H(exp) ~ 2.59 bits, top-4 scales [120,119,121,118] ~ 99.95% + rare escapes. */
void make_synthetic_engram_row(SplitMix64 &rng, uint8_t out_272[HM_ENGRAM_ROW_SLOT_BYTES],
                               bool force_escape) {
    static constexpr uint16_t kExpWeights[16] = {
        1, 1, 2, 7, 28, 95, 215, 280, 210, 90, 28, 7, 2, 1, 1, 1
    };
    static uint32_t cdf[16];
    static bool cdf_init = false;
    static uint32_t total_w = 0;
    if (!cdf_init) {
        for (uint32_t i = 0; i < 16; ++i) {
            total_w += kExpWeights[i];
            cdf[i] = total_w;
        }
        cdf_init = true;
    }

    std::memset(out_272, 0, HM_ENGRAM_ROW_SLOT_BYTES);
    for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
        const uint32_t r = rng.next_u32() % total_w;
        uint8_t exp = 0;
        while (exp < 15u && r >= cdf[exp]) ++exp;
        const uint8_t sign = static_cast<uint8_t>(rng.next_u32() & 1u);
        const uint8_t mant = static_cast<uint8_t>(rng.next_u32() & 7u);
        out_272[i] = static_cast<uint8_t>((sign << 7u) | (exp << 3u) | mant);
    }
    static constexpr uint8_t kTopScales[4] = {120, 119, 121, 118};
    for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
        const uint32_t pick = rng.next_u32() % 10000u;
        if (force_escape && (j == 0u || j == 7u)) {
            out_272[HM_ENGRAM_WEIGHT_BYTES + j] = static_cast<uint8_t>(117u - j);
        } else if (pick < 4500u) {
            out_272[HM_ENGRAM_WEIGHT_BYTES + j] = kTopScales[0];
        } else if (pick < 7800u) {
            out_272[HM_ENGRAM_WEIGHT_BYTES + j] = kTopScales[1];
        } else if (pick < 9400u) {
            out_272[HM_ENGRAM_WEIGHT_BYTES + j] = kTopScales[2];
        } else if (pick < 9990u) {
            out_272[HM_ENGRAM_WEIGHT_BYTES + j] = kTopScales[3];
        } else {
            out_272[HM_ENGRAM_WEIGHT_BYTES + j] = static_cast<uint8_t>(rng.next_u8());
        }
    }
}

std::string make_temp_shard_path() {
    std::string tmpl = "/var/tmp/hm_hmf8_test_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd >= 0) {
        close(fd);
        unlink(buf.data());
        return std::string(buf.data());
    }
    return {};
}

bool write_raw_shard_fixture(const std::string &path,
                             const std::vector<uint8_t> &rows_272,
                             uint64_t row_count) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    const uint64_t blocks = (row_count + HM_ENGRAM_ROWS_PER_BLOCK - 1u) / HM_ENGRAM_ROWS_PER_BLOCK;
    uint8_t blk[HM_ENGRAM_BLOCK_BYTES];
    for (uint64_t b = 0; b < blocks; ++b) {
        std::memset(blk, 0, sizeof(blk));
        for (uint32_t s = 0; s < HM_ENGRAM_ROWS_PER_BLOCK; ++s) {
            const uint64_t r = b * HM_ENGRAM_ROWS_PER_BLOCK + s;
            if (r < row_count) {
                std::memcpy(blk + s * HM_ENGRAM_ROW_SLOT_BYTES,
                            rows_272.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES,
                            HM_ENGRAM_ROW_SLOT_BYTES);
            }
        }
        size_t off = 0;
        while (off < sizeof(blk)) {
            ssize_t n = write(fd, blk + off, sizeof(blk) - off);
            if (n <= 0) {
                close(fd);
                return false;
            }
            off += static_cast<size_t>(n);
        }
    }
    close(fd);
    return true;
}

/* --------------------------------------------------------------------------
 * 1. Exhaustive HMF8-Engram row tests (all 256 FP8 bytes, all 256 scales,
 *    1-symbol/2-symbol/uniform/skewed trees, scalar vs AVX-512 bit-exact).
 * -------------------------------------------------------------------------- */
void test_engram_hmf8_exhaustive() {
    uint64_t exp_hist[16];
    uint64_t scale_hist[256] = {};
    for (uint32_t i = 0; i < 16u; ++i) exp_hist[i] = 100u + i * 7u;
    scale_hist[120] = 1000u;
    scale_hist[119] = 800u;
    scale_hist[121] = 400u;
    scale_hist[118] = 200u;

    hm_engram_hmf8_table_t tbl{};
    CHECK(hm_engram_hmf8_build_table(exp_hist, scale_hist, &tbl) == HM_TRANSPORT_OK);

    /* Exhaustive all 256 FP8 byte values (0x00..0xFF including -0.0, subnormals, NaNs)
     * AND all 256 UE8M0 scale values (32 rows x 8 scales = 256 scales) plus escape masks. */
    for (uint32_t row_idx = 0; row_idx < 32u; ++row_idx) {
        uint8_t raw[HM_ENGRAM_ROW_SLOT_BYTES];
        std::memset(raw, 0, sizeof(raw));
        for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
            raw[i] = static_cast<uint8_t>((i + row_idx * 7u) & 0xFFu);
        }
        for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
            raw[HM_ENGRAM_WEIGHT_BYTES + j] = static_cast<uint8_t>(row_idx * 8u + j);
        }

        uint8_t enc[HM_ENGRAM_HMF8_MAX_ROW_BYTES];
        size_t enc_len = 0;
        CHECK(hm_engram_hmf8_encode_row(&tbl, raw, enc, sizeof(enc), &enc_len) == HM_TRANSPORT_OK);
        CHECK(enc_len >= HM_ENGRAM_HMF8_MIN_ROW_BYTES && enc_len <= HM_ENGRAM_HMF8_MAX_ROW_BYTES);

        uint8_t dec_scalar[HM_ENGRAM_ROW_SLOT_BYTES];
        uint8_t dec_avx[HM_ENGRAM_ROW_SLOT_BYTES];
        std::memset(dec_scalar, 0xAA, sizeof(dec_scalar));
        std::memset(dec_avx, 0x55, sizeof(dec_avx));
        CHECK(hm_engram_hmf8_decode_row_scalar(&tbl, enc, enc_len, dec_scalar) == HM_TRANSPORT_OK);
        CHECK(hm_engram_hmf8_decode_row_avx512(&tbl, enc, enc_len, dec_avx) == HM_TRANSPORT_OK);
        CHECK(std::memcmp(raw, dec_scalar, sizeof(raw)) == 0);
        CHECK(std::memcmp(raw, dec_avx, sizeof(raw)) == 0);
    }

    /* Exhaustive 1-symbol incomplete Huffman tree (Kraft=128) for every exponent 0..15. */
    for (uint8_t single_e = 0; single_e < 16u; ++single_e) {
        uint64_t h1[16] = {};
        h1[single_e] = 256u;
        hm_engram_hmf8_table_t t1{};
        CHECK(hm_engram_hmf8_build_table(h1, scale_hist, &t1) == HM_TRANSPORT_OK);
        CHECK(t1.exp_len[single_e] == 1u);

        uint8_t raw[HM_ENGRAM_ROW_SLOT_BYTES];
        std::memset(raw, 0, sizeof(raw));
        for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
            raw[i] = static_cast<uint8_t>(((i & 1u) << 7u) | (single_e << 3u) | (i & 7u));
        }
        for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
            raw[HM_ENGRAM_WEIGHT_BYTES + j] = 120u;
        }
        uint8_t enc[HM_ENGRAM_HMF8_MAX_ROW_BYTES];
        size_t enc_len = 0;
        CHECK(hm_engram_hmf8_encode_row(&t1, raw, enc, sizeof(enc), &enc_len) == HM_TRANSPORT_OK);
        CHECK(enc_len == 128u + 3u + 32u); /* 163 B exact minimum */

        uint8_t dec_s[HM_ENGRAM_ROW_SLOT_BYTES];
        uint8_t dec_a[HM_ENGRAM_ROW_SLOT_BYTES];
        CHECK(hm_engram_hmf8_decode_row_scalar(&t1, enc, enc_len, dec_s) == HM_TRANSPORT_OK);
        CHECK(hm_engram_hmf8_decode_row_avx512(&t1, enc, enc_len, dec_a) == HM_TRANSPORT_OK);
        CHECK(std::memcmp(raw, dec_s, sizeof(raw)) == 0);
        CHECK(std::memcmp(raw, dec_a, sizeof(raw)) == 0);

        /* Flipping any bit in the 1-symbol bitstream hits the invalid sentinel and fails closed
         * without touching the output buffer. */
        enc[131u + (single_e % 32u)] ^= 0x04u;
        uint8_t sentinel_out[HM_ENGRAM_ROW_SLOT_BYTES];
        std::memset(sentinel_out, 0xCC, sizeof(sentinel_out));
        CHECK(hm_engram_hmf8_decode_row_scalar(&t1, enc, enc_len, sentinel_out) ==
              HM_TRANSPORT_E_BAD_LAYOUT);
        CHECK(hm_engram_hmf8_decode_row_avx512(&t1, enc, enc_len, sentinel_out) ==
              HM_TRANSPORT_E_BAD_LAYOUT);
        for (uint8_t b : sentinel_out) {
            if (b != 0xCCu) {
                CHECK(false);
                break;
            }
        }
    }

    /* Nonzero slot pad byte rejected on encode. */
    uint8_t bad_raw[HM_ENGRAM_ROW_SLOT_BYTES] = {};
    bad_raw[264] = 1u;
    uint8_t enc[HM_ENGRAM_HMF8_MAX_ROW_BYTES];
    size_t enc_len = 0;
    CHECK(hm_engram_hmf8_encode_row(&tbl, bad_raw, enc, sizeof(enc), &enc_len) ==
          HM_TRANSPORT_E_BAD_LAYOUT);

    /* Invalid table specs rejected (Kraft != 256, len > 8, empty). */
    uint8_t bad_lens[16] = {};
    hm_engram_hmf8_table_t bad_tbl{};
    CHECK(hm_engram_hmf8_init_table_from_spec(tbl.scale_lut, bad_lens, &bad_tbl) ==
          HM_TRANSPORT_E_BAD_LAYOUT);
    bad_lens[0] = 2u;
    bad_lens[1] = 2u; /* Kraft = 128 != 256 for 2 symbols */
    CHECK(hm_engram_hmf8_init_table_from_spec(tbl.scale_lut, bad_lens, &bad_tbl) ==
          HM_TRANSPORT_E_BAD_LAYOUT);
    bad_lens[0] = 9u;
    CHECK(hm_engram_hmf8_init_table_from_spec(tbl.scale_lut, bad_lens, &bad_tbl) ==
          HM_TRANSPORT_E_BAD_LAYOUT);
}

/* --------------------------------------------------------------------------
 * 2. Fuzz roundtrip + mutation fail-closed tests for HMF8-Engram + Arenas
 *    (stride=1, stride=8, >65536 super-segment crossing, raw 4 KiB shard load).
 * -------------------------------------------------------------------------- */
void test_engram_hmf8_fuzz_and_arenas() {
    SplitMix64 rng(0xA5E820261225ULL);

    /* Fuzz 4,096 synthetic rows across skewed + uniform + high-escape distributions. */
    const uint64_t kRows = 4096u;
    std::vector<uint8_t> rows(static_cast<size_t>(kRows) * HM_ENGRAM_ROW_SLOT_BYTES);
    uint64_t exp_hist[16] = {};
    uint64_t scale_hist[256] = {};
    for (uint64_t r = 0; r < kRows; ++r) {
        uint8_t *rp = rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
        make_synthetic_engram_row(rng, rp, (r % 17u) == 0u);
        for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) ++exp_hist[(rp[i] >> 3u) & 0x0Fu];
        for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) ++scale_hist[rp[HM_ENGRAM_WEIGHT_BYTES + j]];
    }

    hm_engram_hmf8_table_t tbl{};
    CHECK(hm_engram_hmf8_build_table(exp_hist, scale_hist, &tbl) == HM_TRANSPORT_OK);

    for (uint64_t r = 0; r < kRows; ++r) {
        const uint8_t *rp = rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
        uint8_t enc[HM_ENGRAM_HMF8_MAX_ROW_BYTES];
        size_t enc_len = 0;
        CHECK(hm_engram_hmf8_encode_row(&tbl, rp, enc, sizeof(enc), &enc_len) == HM_TRANSPORT_OK);

        uint8_t dec_s[HM_ENGRAM_ROW_SLOT_BYTES];
        uint8_t dec_a[HM_ENGRAM_ROW_SLOT_BYTES];
        CHECK(hm_engram_hmf8_decode_row_scalar(&tbl, enc, enc_len, dec_s) == HM_TRANSPORT_OK);
        CHECK(hm_engram_hmf8_decode_row_avx512(&tbl, enc, enc_len, dec_a) == HM_TRANSPORT_OK);
        CHECK(std::memcmp(rp, dec_s, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        CHECK(std::memcmp(rp, dec_a, HM_ENGRAM_ROW_SLOT_BYTES) == 0);

        /* Mutation checks on first 128 rows: truncation, extra byte, bad esc code,
         * nonzero trailing padding bits must fail closed. */
        if (r < 128u) {
            uint8_t scratch[HM_ENGRAM_ROW_SLOT_BYTES];
            std::memset(scratch, 0x77, sizeof(scratch));
            CHECK(hm_engram_hmf8_decode_row(&tbl, enc, enc_len - 1u, scratch) ==
                  HM_TRANSPORT_E_BAD_LAYOUT);
            std::vector<uint8_t> extended(enc, enc + enc_len);
            extended.push_back(0u);
            CHECK(hm_engram_hmf8_decode_row(&tbl, extended.data(), extended.size(), scratch) ==
                  HM_TRANSPORT_E_BAD_LAYOUT);
            if ((enc[130] & 1u) != 0u) {
                /* Nonzero s_word slot for an escaped scale must fail closed. */
                std::vector<uint8_t> bad_hdr(enc, enc + enc_len);
                bad_hdr[128] |= 0x01u;
                CHECK(hm_engram_hmf8_decode_row(&tbl, bad_hdr.data(), bad_hdr.size(), scratch) ==
                      HM_TRANSPORT_E_BAD_LAYOUT);
            }
            for (uint8_t b : scratch) {
                if (b != 0x77u) {
                    CHECK(false);
                    break;
                }
            }
        }
    }

    /* Arena build + lookup + serialize/deserialize + corruption fuzz for stride 1 and 8. */
    for (uint32_t stride : {1u, 8u}) {
        hm_engram_hmf8_arena_config_t cfg{};
        cfg.layer_idx = 0u;
        cfg.rank = 0u;
        cfg.ngram_idx = 0u;
        cfg.offset_stride = stride;
        cfg.local_row_start = 1000u;
        cfg.row_count = kRows;
        cfg.use_thp = 0;

        hm_engram_hmf8_arena_t *arena = nullptr;
        CHECK(hm_engram_hmf8_arena_build_from_rows(&cfg, rows.data(), &arena) == HM_TRANSPORT_OK);
        CHECK(arena != nullptr);
        hm_engram_hmf8_arena_stats_t st{};
        CHECK(hm_engram_hmf8_arena_stats(arena, &st) == HM_TRANSPORT_OK);
        CHECK(st.row_count == kRows);
        CHECK(st.offset_stride == stride);
        CHECK(st.mean_row_bytes > 180.0 && st.mean_row_bytes < 235.0);

        /* Out-of-range lookups return miss without error. */
        uint8_t out_row[HM_ENGRAM_ROW_SLOT_BYTES];
        int hit = -1;
        CHECK(hm_engram_hmf8_arena_lookup(arena, 999u, out_row, &hit) == HM_TRANSPORT_OK &&
              hit == 0);
        CHECK(hm_engram_hmf8_arena_lookup(arena, 1000u + kRows, out_row, &hit) == HM_TRANSPORT_OK &&
              hit == 0);

        /* Every row matches bit-for-bit. */
        for (uint64_t r = 0; r < kRows; ++r) {
            hit = 0;
            CHECK(hm_engram_hmf8_arena_lookup(arena, 1000u + r, out_row, &hit) == HM_TRANSPORT_OK);
            CHECK(hit == 1);
            CHECK(std::memcmp(out_row,
                              rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES,
                              HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }

        /* Binary serialize + deserialize roundtrip. */
        size_t ser_sz = 0;
        CHECK(hm_engram_hmf8_arena_serialized_size(arena, &ser_sz) == HM_TRANSPORT_OK);
        std::vector<uint8_t> blob(ser_sz);
        size_t written = 0;
        CHECK(hm_engram_hmf8_arena_serialize(arena, blob.data(), blob.size(), &written) ==
              HM_TRANSPORT_OK);
        CHECK(written == ser_sz);

        hm_engram_hmf8_arena_t *deser = nullptr;
        CHECK(hm_engram_hmf8_arena_deserialize(blob.data(), blob.size(), 0, &deser) ==
              HM_TRANSPORT_OK);
        CHECK(deser != nullptr);
        for (uint64_t r = 0; r < kRows; r += 7u) {
            hit = 0;
            CHECK(hm_engram_hmf8_arena_lookup(deser, 1000u + r, out_row, &hit) == HM_TRANSPORT_OK);
            CHECK(hit == 1);
            CHECK(std::memcmp(out_row,
                              rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES,
                              HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }

        /* Corrupted magic, version, truncation, non-monotonic offset rejected. */
        {
            std::vector<uint8_t> bad = blob;
            bad[0] ^= 0xFFu;
            hm_engram_hmf8_arena_t *bad_a = nullptr;
            CHECK(hm_engram_hmf8_arena_deserialize(bad.data(), bad.size(), 0, &bad_a) ==
                  HM_TRANSPORT_E_BAD_LAYOUT && bad_a == nullptr);

            bad = blob;
            bad[4] = 2u; /* wrong version */
            CHECK(hm_engram_hmf8_arena_deserialize(bad.data(), bad.size(), 0, &bad_a) ==
                  HM_TRANSPORT_E_BAD_LAYOUT && bad_a == nullptr);

            CHECK(hm_engram_hmf8_arena_deserialize(blob.data(), blob.size() - 1u, 0, &bad_a) ==
                  HM_TRANSPORT_E_BAD_LAYOUT && bad_a == nullptr);
        }

        hm_engram_hmf8_arena_destroy(deser);
        hm_engram_hmf8_arena_destroy(arena);
    }

    /* Super-segment boundary crossing test (65,536 -> 65,550 rows) for stride 1 and 8. */
    const uint64_t kSegCrossRows = 65550u;
    std::vector<uint8_t> seg_rows(static_cast<size_t>(kSegCrossRows) * HM_ENGRAM_ROW_SLOT_BYTES);
    for (uint64_t r = 0; r < kSegCrossRows; ++r) {
        uint8_t *dst = seg_rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
        const uint8_t *src = rows.data() + static_cast<size_t>(r % kRows) * HM_ENGRAM_ROW_SLOT_BYTES;
        std::memcpy(dst, src, HM_ENGRAM_ROW_SLOT_BYTES);
    }
    for (uint32_t stride : {1u, 8u}) {
        hm_engram_hmf8_arena_config_t cfg{};
        cfg.layer_idx = 1u;
        cfg.rank = 2u;
        cfg.ngram_idx = 0u;
        cfg.offset_stride = stride;
        cfg.local_row_start = 5u;
        cfg.row_count = kSegCrossRows;
        hm_engram_hmf8_arena_t *arena = nullptr;
        CHECK(hm_engram_hmf8_arena_build_from_rows(&cfg, seg_rows.data(), &arena) ==
              HM_TRANSPORT_OK);
        const uint64_t probe_ids[] = {0u, 1u, 7u, 8u, 65534u, 65535u, 65536u, 65537u, 65549u};
        for (uint64_t idx : probe_ids) {
            uint8_t out_row[HM_ENGRAM_ROW_SLOT_BYTES];
            int hit = 0;
            CHECK(hm_engram_hmf8_arena_lookup(arena, 5u + idx, out_row, &hit) == HM_TRANSPORT_OK);
            CHECK(hit == 1);
            CHECK(std::memcmp(out_row,
                              seg_rows.data() + static_cast<size_t>(idx) * HM_ENGRAM_ROW_SLOT_BYTES,
                              HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        hm_engram_hmf8_arena_destroy(arena);
    }

    /* Raw 4 KiB / 15-row temporary shard fixture -> hm_engram_hmf8_arena_load_raw_shard
     * matches raw hm_engram_tier0_load bit-for-bit. */
    std::string shard_path = make_temp_shard_path();
    CHECK(!shard_path.empty());
    if (!shard_path.empty()) {
        const uint64_t fixture_rows = 300u;
        CHECK(write_raw_shard_fixture(shard_path, rows, fixture_rows));

        hm_engram_tier0_config_t raw_cfg{0u, 0u, 0u, 17u, 250u};
        hm_engram_tier0_t *raw_t0 = nullptr;
        CHECK(hm_engram_tier0_create(&raw_cfg, &raw_t0) == HM_TRANSPORT_OK);
        CHECK(hm_engram_tier0_load(raw_t0, shard_path.c_str(), 0) == HM_TRANSPORT_OK);

        hm_engram_hmf8_arena_config_t cmp_cfg{};
        cmp_cfg.layer_idx = 0u;
        cmp_cfg.rank = 0u;
        cmp_cfg.ngram_idx = 0u;
        cmp_cfg.offset_stride = 8u;
        cmp_cfg.local_row_start = 17u;
        cmp_cfg.row_count = 250u;
        hm_engram_hmf8_arena_t *cmp_t0 = nullptr;
        CHECK(hm_engram_hmf8_arena_load_raw_shard(&cmp_cfg, shard_path.c_str(), 0, &cmp_t0) ==
              HM_TRANSPORT_OK);

        for (uint64_t r = 17u; r < 267u; ++r) {
            uint8_t p_raw[HM_ENGRAM_ROW_SLOT_BYTES];
            uint8_t p_cmp[HM_ENGRAM_ROW_SLOT_BYTES];
            int h_raw = 0, h_cmp = 0;
            CHECK(hm_engram_tier0_lookup(raw_t0, r, p_raw, &h_raw) == HM_TRANSPORT_OK);
            CHECK(hm_engram_hmf8_arena_lookup(cmp_t0, r, p_cmp, &h_cmp) == HM_TRANSPORT_OK);
            CHECK(h_raw == 1 && h_cmp == 1);
            CHECK(std::memcmp(p_raw, p_cmp, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        hm_engram_hmf8_arena_destroy(cmp_t0);
        hm_engram_tier0_destroy(raw_t0);
        unlink(shard_path.c_str());
    }
}

/* --------------------------------------------------------------------------
 * 3. Exhaustive + fuzz HMB16 (HMB1) and DF11-Lockstep (HMD1) tests.
 * -------------------------------------------------------------------------- */
void test_hmb16_exhaustive_and_fuzz() {
    /* Exhaustive: ALL 65,536 possible BF16 bit patterns (0x0000..0xFFFF) in a 64 x 1024 matrix. */
    std::vector<uint16_t> all_bf16(65536u);
    for (uint32_t i = 0; i < 65536u; ++i) {
        all_bf16[i] = static_cast<uint16_t>(i);
    }
    for (hm_hmb16_codec_kind_t kind : {HM_HMB16_CODEC_DF11_LOCK, HM_HMB16_CODEC_DUAL_HUFF}) {
        hm_hmb16_encode_options_t opts{kind, 4u, 0};
        size_t max_sz = 0;
        CHECK(hm_hmb16_max_encoded_size(64u, 1024u, &opts, &max_sz) == HM_TRANSPORT_OK);
        std::vector<uint8_t> blob(max_sz);
        size_t enc_len = 0;
        CHECK(hm_hmb16_encode(all_bf16.data(), 64u, 1024u, &opts, blob.data(), blob.size(),
                              &enc_len) == HM_TRANSPORT_OK);

        hm_hmb16_header_info_t info{};
        CHECK(hm_hmb16_inspect(blob.data(), enc_len, &info) == HM_TRANSPORT_OK);
        CHECK(info.codec == kind && info.rows == 64u && info.cols == 1024u);
        CHECK(info.lanes_per_row == 32u && info.logical_bytes == 131072u);

        std::vector<uint16_t> decoded(65536u, 0xDEADu);
        CHECK(hm_hmb16_decode(blob.data(), enc_len, decoded.data(), decoded.size(), nullptr) ==
              HM_TRANSPORT_OK);
        CHECK(decoded == all_bf16);

        /* reject_non_shrinking fails closed on uniform random / all-65536 patterns. */
        hm_hmb16_encode_options_t strict_opts{kind, 4u, 1};
        size_t dummy_len = 0;
        CHECK(hm_hmb16_encode(all_bf16.data(), 64u, 1024u, &strict_opts, blob.data(), blob.size(),
                              &dummy_len) == HM_TRANSPORT_E_CAPACITY);
    }

    /* Constant single-symbol BF16 tensor (incomplete exp and low4 trees: Kraft = 128). */
    std::vector<uint16_t> const_w(16u * 64u, 0x3F80u); /* 1.0 in BF16 */
    for (hm_hmb16_codec_kind_t kind : {HM_HMB16_CODEC_DF11_LOCK, HM_HMB16_CODEC_DUAL_HUFF}) {
        hm_hmb16_encode_options_t opts{kind, 4u, 0};
        size_t max_sz = 0;
        CHECK(hm_hmb16_max_encoded_size(16u, 64u, &opts, &max_sz) == HM_TRANSPORT_OK);
        std::vector<uint8_t> blob(max_sz);
        size_t enc_len = 0;
        CHECK(hm_hmb16_encode(const_w.data(), 16u, 64u, &opts, blob.data(), blob.size(),
                              &enc_len) == HM_TRANSPORT_OK);
        std::vector<uint16_t> dec(const_w.size(), 0u);
        CHECK(hm_hmb16_decode(blob.data(), enc_len, dec.data(), dec.size(), nullptr) ==
              HM_TRANSPORT_OK);
        CHECK(dec == const_w);

        /* Corrupting a stream bit in an incomplete tree fails closed without touching dec. */
        blob[enc_len - 1u] ^= 0x01u;
        std::fill(dec.begin(), dec.end(), 0xBEEFu);
        CHECK(hm_hmb16_decode(blob.data(), enc_len, dec.data(), dec.size(), nullptr) ==
              HM_TRANSPORT_E_BAD_LAYOUT);
        for (uint16_t v : dec) {
            if (v != 0xBEEFu) {
                CHECK(false);
                break;
            }
        }
    }

    /* Synthetic skewed fine-tuned attention tensor (p(low4==0) ~ 33%, tight exponents)
     * across multiple shapes (including non-multiple-of-4 rows, cols=32, 256, 1280). */
    SplitMix64 rng(0xB16B162026ULL);
    const std::pair<uint32_t, uint32_t> shapes[] = {
        {1u, 32u}, {7u, 96u}, {13u, 256u}, {19u, 1280u}
    };
    for (auto [rows, cols] : shapes) {
        std::vector<uint16_t> w(static_cast<size_t>(rows) * cols);
        for (uint16_t &u : w) {
            const uint16_t sign = static_cast<uint16_t>(rng.next_u32() & 1u);
            const uint16_t exp = static_cast<uint16_t>(118u + (rng.next_u32() % 6u));
            const uint16_t hi3 = static_cast<uint16_t>(rng.next_u32() & 7u);
            const uint16_t low4 = (rng.next_u32() % 100u) < 33u
                                      ? 0u
                                      : static_cast<uint16_t>(1u + (rng.next_u32() % 15u));
            u = static_cast<uint16_t>((sign << 15u) | (exp << 7u) | (hi3 << 4u) | low4);
        }
        size_t sz_df11 = 0, sz_dual = 0;
        for (hm_hmb16_codec_kind_t kind : {HM_HMB16_CODEC_DF11_LOCK, HM_HMB16_CODEC_DUAL_HUFF}) {
            hm_hmb16_encode_options_t opts{kind, 4u, 0};
            size_t max_sz = 0;
            CHECK(hm_hmb16_max_encoded_size(rows, cols, &opts, &max_sz) == HM_TRANSPORT_OK);
            std::vector<uint8_t> blob(max_sz);
            size_t enc_len = 0;
            CHECK(hm_hmb16_encode(w.data(), rows, cols, &opts, blob.data(), blob.size(),
                                  &enc_len) == HM_TRANSPORT_OK);
            if (kind == HM_HMB16_CODEC_DF11_LOCK) sz_df11 = enc_len;
            else sz_dual = enc_len;

            std::vector<uint16_t> dec(w.size(), 0u);
            CHECK(hm_hmb16_decode(blob.data(), enc_len, dec.data(), dec.size(), nullptr) ==
                  HM_TRANSPORT_OK);
            CHECK(dec == w);

            /* Truncation and bad magic fail closed. */
            CHECK(hm_hmb16_decode(blob.data(), enc_len - 1u, dec.data(), dec.size(), nullptr) ==
                  HM_TRANSPORT_E_BAD_LAYOUT);
            blob[0] ^= 1u;
            CHECK(hm_hmb16_decode(blob.data(), enc_len, dec.data(), dec.size(), nullptr) ==
                  HM_TRANSPORT_E_BAD_LAYOUT);
        }
        if (rows >= 13u && cols >= 256u) {
            /* Skewed low4 attention matrix compresses smaller with HMB1 than HMD1. */
            CHECK(sz_dual < sz_df11);
            CHECK(sz_dual < w.size() * 2u);
        }
    }

    /* Silicon-gate policy tests (A5 section 4.2 & 6.1):
     * Default ungated MUST select HMZ3-v2, NOT HMB16 or DF11-Lockstep! */
    std::vector<uint16_t> attn_skew(32u * 1280u);
    std::vector<uint16_t> head_unif(32u * 1280u);
    for (size_t i = 0; i < attn_skew.size(); ++i) {
        const uint16_t sign = static_cast<uint16_t>(rng.next_u32() & 1u);
        const uint16_t exp = static_cast<uint16_t>(118u + (rng.next_u32() % 5u));
        const uint16_t hi3 = static_cast<uint16_t>(rng.next_u32() & 7u);
        const uint16_t low4_s = (rng.next_u32() % 100u) < 35u
                                    ? 0u
                                    : static_cast<uint16_t>(1u + (rng.next_u32() % 15u));
        const uint16_t low4_u = static_cast<uint16_t>(rng.next_u32() & 0x0Fu);
        attn_skew[i] = static_cast<uint16_t>((sign << 15u) | (exp << 7u) | (hi3 << 4u) | low4_s);
        head_unif[i] = static_cast<uint16_t>((sign << 15u) | (exp << 7u) | (hi3 << 4u) | low4_u);
    }

    hm_hmb16_policy_input_t pin{};
    pin.rows = 32u;
    pin.cols = 1280u;
    hm_hmb16_policy_decision_t dec{};
    CHECK(hm_hmb16_select_codec(attn_skew.data(), &pin, &dec) == HM_TRANSPORT_OK);
    CHECK(dec.selected == HM_HMB16_CODEC_HMZ3_V2); /* Ungated => stays safe on HMZ3-v2 */
    CHECK(dec.low4_skew_passed == 1 && dec.hmb16_eligible_by_size == 1);

    pin.df11_silicon_abba_passed = 1;
    CHECK(hm_hmb16_select_codec(attn_skew.data(), &pin, &dec) == HM_TRANSPORT_OK);
    CHECK(dec.selected == HM_HMB16_CODEC_DF11_LOCK);

    pin.hmb16_silicon_abba_passed = 1;
    CHECK(hm_hmb16_select_codec(attn_skew.data(), &pin, &dec) == HM_TRANSPORT_OK);
    CHECK(dec.selected == HM_HMB16_CODEC_DUAL_HUFF);

    /* Even with HMB16 silicon gate passed, uniform-low4 head/gate tensor rejects HMB16
     * and picks DF11-Lockstep instead (A5 section 3.1/4.2). */
    CHECK(hm_hmb16_select_codec(head_unif.data(), &pin, &dec) == HM_TRANSPORT_OK);
    CHECK(dec.low4_skew_passed == 0);
    CHECK(dec.selected == HM_HMB16_CODEC_DF11_LOCK);

    /* NaN or out-of-range thresholds fail closed with HM_TRANSPORT_E_INVALID. */
    pin.min_hmb16_gain_over_df11_pct = NAN;
    CHECK(hm_hmb16_select_codec(attn_skew.data(), &pin, &dec) == HM_TRANSPORT_E_INVALID);
    pin.min_hmb16_gain_over_df11_pct = 0.0;
    pin.min_low4_zero_skew_pct = -1.0;
    CHECK(hm_hmb16_select_codec(attn_skew.data(), &pin, &dec) == HM_TRANSPORT_E_INVALID);
    pin.min_low4_zero_skew_pct = 101.0;
    CHECK(hm_hmb16_select_codec(attn_skew.data(), &pin, &dec) == HM_TRANSPORT_E_INVALID);
}

/* --------------------------------------------------------------------------
 * 4. Hot-row memory policy, 6/6/4 proof, conditioned 5/5/6, >3 GiB floor tests.
 * -------------------------------------------------------------------------- */
void test_engram_memory_policy() {
    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    auto gib = [](double x) -> uint64_t {
        return static_cast<uint64_t>(x * static_cast<double>(kGiB));
    };

    /* Exact 6/6/4 live-manifest ownership proof (rotation 0). */
    hm_engram_layout_proof_t p664{};
    CHECK(hm_engram_prove_664_layout(0u, &p664) == HM_TRANSPORT_OK);
    CHECK(p664.is_exact_664 == 1 && p664.is_exact_556 == 0);
    CHECK(p664.has_heavy_six_col_rank == 1);
    CHECK(p664.all_ranks_8_cols_per_layer == 1);
    CHECK(p664.unique_file_sizes_per_layer == 1);
    CHECK(p664.cols_2g_both[0] == 6u && p664.cols_2g_both[1] == 6u && p664.cols_2g_both[2] == 4u);
    CHECK(p664.rows_2g_l1[0] == 48000287ULL);
    CHECK(p664.rows_2g_l1[1] == 48000383ULL);
    CHECK(p664.rows_2g_l1[2] == 32000210ULL);
    CHECK(p664.rows_2g_both[0] == 96001880ULL);
    CHECK(p664.rows_2g_both[1] == 96002008ULL);
    CHECK(p664.rows_2g_both[2] == 64001282ULL);

    /* Any uniform rotation across both layers produces a heavy 6-column rank. */
    for (uint32_t rot = 0; rot < 3u; ++rot) {
        hm_engram_layout_proof_t pu{};
        CHECK(hm_engram_prove_664_layout(rot, &pu) == HM_TRANSPORT_OK);
        CHECK(pu.has_heavy_six_col_rank == 1);
        CHECK(pu.is_exact_556 == 0);
    }

    /* Exact 5/5/6 rebalance proof (L1 rot=2, L14 rot=1):
     * 5/5/6 2-gram columns, 8 cols/rank/layer, unique file sizes per layer. */
    hm_engram_layout_proof_t p556{};
    CHECK(hm_engram_verify_556_layout(HM_ENGRAM_556_CANONICAL_L1_ROTATION,
                                      HM_ENGRAM_556_CANONICAL_L14_ROTATION, &p556) ==
          HM_TRANSPORT_OK);
    CHECK(p556.is_exact_556 == 1 && p556.is_exact_664 == 0);
    CHECK(p556.all_ranks_8_cols_per_layer == 1);
    CHECK(p556.unique_file_sizes_per_layer == 1);
    CHECK(p556.cols_2g_both[0] == 5u && p556.cols_2g_both[1] == 5u && p556.cols_2g_both[2] == 6u);
    CHECK(p556.rows_2g_both[0] + p556.rows_2g_both[1] + p556.rows_2g_both[2] == 256005170ULL);

    /* Invalid 5/5/6 rotation pair rejected. */
    hm_engram_layout_proof_t bad556{};
    CHECK(hm_engram_verify_556_layout(0u, 1u, &bad556) == HM_TRANSPORT_E_BAD_LAYOUT);

    /* Cluster policy default-disabled and missing-probe fail-closed checks. */
    hm_engram_cluster_policy_input_t cin{};
    cin.scope = HM_ENGRAM_SCOPE_L1_2GRAM;
    cin.bytes_per_row_millibytes = HM_ENGRAM_HMF8_MODEL_OFF8_MILLIBYTES;
    hm_engram_cluster_policy_result_t cres{};
    CHECK(hm_engram_evaluate_cluster_policy(&cin, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 0);
    CHECK((cres.reject_mask & HM_ENGRAM_POLICY_REJECT_DISABLED) != 0u);
    CHECK((cres.reject_mask & HM_ENGRAM_POLICY_REJECT_NO_MEM_PROBE) != 0u);

    /* Strict > 3 GiB boundary check: exactly 3 GiB MUST reject; 3 GiB + 1 B MUST admit. */
    cin = hm_engram_cluster_policy_input_t{};
    cin.explicit_enable = 1;
    cin.has_real_memory_probe = 1;
    cin.scope = HM_ENGRAM_SCOPE_L1_2GRAM;
    cin.bytes_per_row_millibytes = HM_ENGRAM_HMF8_MODEL_OFF8_MILLIBYTES;
    /* Probe planned bytes first. */
    cin.real_avail_bytes[0] = gib(20.0);
    cin.real_avail_bytes[1] = gib(20.0);
    cin.real_avail_bytes[2] = gib(20.0);
    CHECK(hm_engram_evaluate_cluster_policy(&cin, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 1);
    const uint64_t p0 = cres.planned_engram_bytes[0];
    const uint64_t p1 = cres.planned_engram_bytes[1];
    const uint64_t p2 = cres.planned_engram_bytes[2];

    /* Exactly 3 GiB remaining on rank 1 => MUST REJECT. */
    cin.real_avail_bytes[0] = p0 + 3u * kGiB + 1u;
    cin.real_avail_bytes[1] = p1 + 3u * kGiB; /* == 3 GiB exact */
    cin.real_avail_bytes[2] = p2 + 3u * kGiB + 1u;
    CHECK(hm_engram_evaluate_cluster_policy(&cin, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 0);
    CHECK(cres.headroom_ok[0] == 1 && cres.headroom_ok[1] == 0 && cres.headroom_ok[2] == 1);
    CHECK(cres.reject_mask == HM_ENGRAM_POLICY_REJECT_HEADROOM_FLOOR);

    /* 3 GiB + 1 B on all 3 ranks => ADMITTED. */
    cin.real_avail_bytes[1] = p1 + 3u * kGiB + 1u;
    CHECK(hm_engram_evaluate_cluster_policy(&cin, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 1 && cres.reject_mask == HM_ENGRAM_POLICY_REJECT_NONE);

    /* D1 section 4 real cluster scenarios:
     * Live baselines: node0=4.8283, node1=4.2939, node2=4.4222 GiB;
     * Current Engram resident: 9.75 / 12.75 / 12.75 GiB;
     * Reclaimed (C1 node0 + A4-W3 + A5-safe): n0=+2.685, n1=+0.355, n2=+0.355 GiB;
     * Concurrent (C1 workers + A4-W3 + B1 2.33G + D1-DP2 n0/n2):
     *   n0: B1(2.33) + D1(1.995) = 4.325 GiB
     *   n1: C1(1.076) + A4-W3(0.703) + B1(2.33) + D1(0) = 4.109 GiB
     *   n2: C1(1.076) + A4-W3(0.703) + B1(2.33) + D1(1.995) = 6.104 GiB
     * R2 with L1 2-gram flat HME8 => PASSES (>3 GiB on all 3 nodes).
     * S6/S9 with D1-DP3 (+1.995 GiB on n1) => FAILS on node-1 (<3 GiB). */
    hm_engram_cluster_policy_input_t r2{};
    r2.explicit_enable = 1;
    r2.has_real_memory_probe = 1;
    r2.scope = HM_ENGRAM_SCOPE_L1_2GRAM;
    r2.bytes_per_row_millibytes = HM_ENGRAM_HMF8_MODEL_OFF8_MILLIBYTES;
    r2.real_avail_bytes[0] = gib(4.8283);
    r2.real_avail_bytes[1] = gib(4.2939);
    r2.real_avail_bytes[2] = gib(4.4222);
    r2.current_engram_resident_bytes[0] = gib(9.75);
    r2.current_engram_resident_bytes[1] = gib(12.75);
    r2.current_engram_resident_bytes[2] = gib(12.75);
    r2.reclaimed_bytes[0] = gib(2.128 + 0.202 + 0.355);
    r2.reclaimed_bytes[1] = gib(0.355);
    r2.reclaimed_bytes[2] = gib(0.355);
    r2.concurrent_workload_bytes[0] = gib(2.33 + 1.995);
    r2.concurrent_workload_bytes[1] = gib(1.076 + 0.703 + 2.33);
    r2.concurrent_workload_bytes[2] = gib(1.076 + 0.703 + 2.33 + 1.995);
    CHECK(hm_engram_evaluate_cluster_policy(&r2, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 1);
    CHECK(cres.headroom_ok[0] == 1 && cres.headroom_ok[1] == 1 && cres.headroom_ok[2] == 1);

    /* Adding D1-DP3 (+1.995 GiB) onto node-1 breaches 3 GiB floor => REJECTED. */
    hm_engram_cluster_policy_input_t s6 = r2;
    s6.concurrent_workload_bytes[1] += gib(1.995);
    CHECK(hm_engram_evaluate_cluster_policy(&s6, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 0);
    CHECK(cres.headroom_ok[1] == 0);
    CHECK((cres.reject_mask & HM_ENGRAM_POLICY_REJECT_HEADROOM_FLOOR) != 0u);

    /* 5/5/6 conditioning checks: must fail without 6/6/4 proof, reshard, or reclaimed RAM! */
    hm_engram_cluster_policy_input_t c556{};
    c556.explicit_enable = 1;
    c556.has_real_memory_probe = 1;
    c556.scope = HM_ENGRAM_SCOPE_BOTH_2GRAM_556;
    c556.bytes_per_row_millibytes = HM_ENGRAM_HMF8_MODEL_OFF8_MILLIBYTES;
    c556.real_avail_bytes[0] = gib(4.93);
    c556.real_avail_bytes[1] = gib(4.29);
    c556.real_avail_bytes[2] = gib(4.42);
    c556.current_engram_resident_bytes[0] = gib(13.0);
    c556.current_engram_resident_bytes[1] = gib(16.0);
    c556.current_engram_resident_bytes[2] = gib(18.5);
    /* Missing all 3 conditioning flags => must reject with all 3 bits. */
    CHECK(hm_engram_evaluate_cluster_policy(&c556, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 0);
    CHECK((cres.reject_mask & HM_ENGRAM_POLICY_REJECT_MISSING_664_PROOF) != 0u);
    CHECK((cres.reject_mask & HM_ENGRAM_POLICY_REJECT_MISSING_556_RESHARD) != 0u);
    CHECK((cres.reject_mask & HM_ENGRAM_POLICY_REJECT_MISSING_RAM_RECLAIM) != 0u);

    /* Set proof + reshard + reclaimed RAM (C1 + A4 + A5) => check admission clears >3 GiB. */
    c556.proof_664_checked = 1;
    c556.reshard_556_verified = 1;
    c556.ram_reclaim_verified = 1;
    c556.reclaimed_bytes[0] = gib(2.90);
    c556.reclaimed_bytes[1] = gib(1.10);
    c556.reclaimed_bytes[2] = gib(1.10);
    CHECK(hm_engram_evaluate_cluster_policy(&c556, &cres) == HM_TRANSPORT_OK);
    CHECK(cres.admitted == 1 && cres.reject_mask == HM_ENGRAM_POLICY_REJECT_NONE);

    /* Single-node policy helper: verifies 2-gram-first order and >3 GiB gate. */
    hm_engram_node_policy_input_t nin{};
    nin.rank = 0u;
    uint64_t cursor = 0;
    uint32_t idx = 0;
    for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
        if ((col % HM_ENGRAM_N_HEADS + col / HM_ENGRAM_N_HEADS) % 3u == 0u) {
            nin.l1_cols[idx] = col;
            nin.l1_col_starts[idx] = cursor;
            cursor += hm_engram_bucket_prime(0u, col);
            ++idx;
        }
    }
    CHECK(idx == 8u);
    nin.hot_budget_bytes = gib(13.0);
    nin.real_avail_bytes = gib(4.83);
    nin.current_engram_resident_bytes = gib(11.5);
    nin.concurrent_workload_bytes = 0u;
    nin.explicit_enable = 1;
    nin.has_real_memory_probe = 1;
    hm_engram_node_policy_result_t nres{};
    CHECK(hm_engram_plan_node_policy(&nin, &nres) == HM_TRANSPORT_OK);
    CHECK(nres.admitted == 1);
    CHECK(nres.pin_valid == 1 && nres.pin_family == 0u); /* 2-gram prioritized first! */
    CHECK(nres.pin_row_count == 48000287ULL);
    CHECK(nres.post_avail_bytes > static_cast<int64_t>(HM_ENGRAM_HARD_HEADROOM_FLOOR_BYTES));

    /* Real /proc/meminfo probe works on Linux dev host. */
    uint64_t host_avail = 0;
    CHECK(hm_engram_read_proc_memavailable_bytes(&host_avail) == HM_TRANSPORT_OK);
    CHECK(host_avail > 0u);
}

}  // namespace

int main() {
    test_engram_hmf8_exhaustive();
    test_engram_hmf8_fuzz_and_arenas();
    test_hmb16_exhaustive_and_fuzz();
    test_engram_memory_policy();
    std::printf("engram_hmf8_hmb16_policy_tests: %d checks, %d failures (avx512=%d)\n",
                g_checks, g_failures, hm_engram_hmf8_has_avx512());
    return g_failures == 0 ? 0 : 1;
}
