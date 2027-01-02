// Integration test for opt-in flat HMF8-Engram Tier-0 inside hm_engram_tier0
// and hm_engram_gather_8col* (AoS, progressive, and progressive_flat).
// Uses strictly synthetic temporary 4 KiB / 15-row fixtures (zero real weight access).

#include "halomesh_engram_hmf8.h"
#include "halomesh_transport.h"

#include <fcntl.h>
#include <unistd.h>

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
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

std::string make_temp_path() {
    std::string tmpl = "/var/tmp/hm_engram_int_XXXXXX";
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

bool write_fixture(const std::string &path, uint64_t total_rows,
                   std::vector<uint8_t> &out_rows) {
    SplitMix64 rng(0x123456789ABCDEF0ULL);
    out_rows.assign(static_cast<size_t>(total_rows) * HM_ENGRAM_ROW_SLOT_BYTES, 0u);
    static constexpr uint8_t kScales[5] = {120, 119, 121, 118, 117};
    for (uint64_t r = 0; r < total_rows; ++r) {
        uint8_t *rp = out_rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES;
        for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
            const uint8_t e = static_cast<uint8_t>(5u + (rng.next() % 5u));
            const uint8_t sm = static_cast<uint8_t>(rng.next() & 0x87u);
            rp[i] = static_cast<uint8_t>((sm & 0x87u) | (e << 3u));
        }
        for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
            rp[HM_ENGRAM_WEIGHT_BYTES + j] = kScales[(r + j) % 5u];
        }
    }
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return false;
    const uint64_t blocks =
        (total_rows + HM_ENGRAM_ROWS_PER_BLOCK - 1u) / HM_ENGRAM_ROWS_PER_BLOCK;
    uint8_t blk[HM_ENGRAM_BLOCK_BYTES];
    for (uint64_t b = 0; b < blocks; ++b) {
        std::memset(blk, 0, sizeof(blk));
        for (uint32_t s = 0; s < HM_ENGRAM_ROWS_PER_BLOCK; ++s) {
            const uint64_t r = b * HM_ENGRAM_ROWS_PER_BLOCK + s;
            if (r < total_rows) {
                std::memcpy(blk + s * HM_ENGRAM_ROW_SLOT_BYTES,
                            out_rows.data() + static_cast<size_t>(r) * HM_ENGRAM_ROW_SLOT_BYTES,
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

}  // namespace

int main() {
    const std::string path = make_temp_path();
    CHECK(!path.empty());
    if (path.empty()) return 1;

    const uint64_t kTotalRows = 600u;
    const uint64_t kPinStart = 60u;
    const uint64_t kPinCount = 300u;
    std::vector<uint8_t> truth;
    CHECK(write_fixture(path, kTotalRows, truth));

    hm_engram_reader_t *reader_raw = nullptr;
    hm_engram_reader_t *reader_cmp = nullptr;
    CHECK(hm_engram_reader_open(path.c_str(), 16u, &reader_raw) == HM_TRANSPORT_OK);
    CHECK(hm_engram_reader_open(path.c_str(), 16u, &reader_cmp) == HM_TRANSPORT_OK);

    hm_engram_tier0_config_t raw_cfg{0u, 0u, 0u, kPinStart, kPinCount};
    hm_engram_tier0_t *t0_raw = nullptr;
    CHECK(hm_engram_tier0_create(&raw_cfg, &t0_raw) == HM_TRANSPORT_OK);
    CHECK(hm_engram_tier0_load(t0_raw, path.c_str(), 0) == HM_TRANSPORT_OK);

    hm_engram_hmf8_arena_config_t cmp_cfg{};
    cmp_cfg.layer_idx = 0u;
    cmp_cfg.rank = 0u;
    cmp_cfg.ngram_idx = 0u;
    cmp_cfg.offset_stride = 8u;
    cmp_cfg.local_row_start = kPinStart;
    cmp_cfg.row_count = kPinCount;
    hm_engram_hmf8_arena_t *arena = nullptr;
    CHECK(hm_engram_hmf8_arena_load_raw_shard(&cmp_cfg, path.c_str(), 0, &arena) ==
          HM_TRANSPORT_OK);

    hm_engram_tier0_t *t0_cmp = nullptr;
    CHECK(hm_engram_tier0_create_from_hmf8(arena, &t0_cmp) == HM_TRANSPORT_OK);
    /* Compressed Tier-0 rejects peek (returns NULL) and raw reload. */
    CHECK(hm_engram_tier0_peek(t0_cmp, kPinStart) == nullptr);
    CHECK(hm_engram_tier0_load(t0_cmp, path.c_str(), 0) == HM_TRANSPORT_E_INVALID);

    hm_engram_cache_config_t cc{64u, 8u, 16u, 0u};
    hm_engram_cache_t *t1_raw = nullptr;
    hm_engram_cache_t *t1_cmp = nullptr;
    CHECK(hm_engram_cache_create(&cc, &t1_raw) == HM_TRANSPORT_OK);
    CHECK(hm_engram_cache_create(&cc, &t1_cmp) == HM_TRANSPORT_OK);

    /* Mixed token query hitting Tier-0 pinned range [60..359], Tier-1 hits, and cold NVMe misses. */
    const uint32_t kTokens = 32u;
    std::vector<uint64_t> ids(kTokens * HM_ENGRAM_COLS_PER_RANK);
    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t c = 0; c < HM_ENGRAM_COLS_PER_RANK; ++c) {
            const uint32_t idx = t * HM_ENGRAM_COLS_PER_RANK + c;
            if (c < 4u) {
                ids[idx] = kPinStart + ((t * 13u + c * 7u) % kPinCount); /* Tier-0 hit */
            } else if (c < 6u) {
                ids[idx] = (t * 5u + c) % 40u; /* Cold -> then Tier-1 hit */
            } else {
                ids[idx] = 400u + ((t * 11u + c * 3u) % 190u); /* Cold NVMe miss */
            }
        }
    }

    /* 1. hm_engram_gather_8col (AoS) parity across two passes (cold + warm Tier-1). */
    std::vector<hm_engram_row_t> aos_raw(ids.size());
    std::vector<hm_engram_row_t> aos_cmp(ids.size());
    for (int pass = 0; pass < 2; ++pass) {
        CHECK(hm_engram_gather_8col(reader_raw, t0_raw, t1_raw, ids.data(), kTokens,
                                    aos_raw.data(), 0) == HM_TRANSPORT_OK);
        CHECK(hm_engram_gather_8col(reader_cmp, t0_cmp, t1_cmp, ids.data(), kTokens,
                                    aos_cmp.data(), 0) == HM_TRANSPORT_OK);
        for (size_t i = 0; i < ids.size(); ++i) {
            CHECK(aos_cmp[i].local_row == aos_raw[i].local_row);
            CHECK(std::memcmp(aos_cmp[i].payload, aos_raw[i].payload,
                              HM_ENGRAM_ROW_SLOT_BYTES) == 0);
            CHECK(std::memcmp(aos_cmp[i].payload,
                              truth.data() + static_cast<size_t>(ids[i]) * HM_ENGRAM_ROW_SLOT_BYTES,
                              HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
    }

    /* Tier-1 stats must match identically (no double-counting of Tier-0 rows). */
    hm_engram_cache_stats_t s_raw{}, s_cmp{};
    CHECK(hm_engram_cache_stats(t1_raw, &s_raw) == HM_TRANSPORT_OK);
    CHECK(hm_engram_cache_stats(t1_cmp, &s_cmp) == HM_TRANSPORT_OK);
    CHECK(s_raw.hits == s_cmp.hits && s_raw.misses == s_cmp.misses &&
          s_raw.inserts == s_cmp.inserts && s_raw.rows == s_cmp.rows);

    /* 2. hm_engram_gather_8col_progressive_flat parity. */
    std::vector<uint8_t> flat_raw(ids.size() * HM_ENGRAM_ROW_SLOT_BYTES, 0xAAu);
    std::vector<uint8_t> flat_cmp(ids.size() * HM_ENGRAM_ROW_SLOT_BYTES, 0x55u);
    uint32_t ready_raw = 0, ready_cmp = 0;
    CHECK(hm_engram_gather_8col_progressive_flat(
              reader_raw, t0_raw, t1_raw, ids.data(), kTokens, 8u, flat_raw.data(), 0,
              &ready_raw, nullptr, nullptr, nullptr) == HM_TRANSPORT_OK);
    CHECK(hm_engram_gather_8col_progressive_flat(
              reader_cmp, t0_cmp, t1_cmp, ids.data(), kTokens, 8u, flat_cmp.data(), 0,
              &ready_cmp, nullptr, nullptr, nullptr) == HM_TRANSPORT_OK);
    CHECK(ready_raw == kTokens && ready_cmp == kTokens);
    CHECK(flat_raw == flat_cmp);

    /* 3. Pure Tier-0 hit gather with reader == NULL succeeds via compressed Tier-0. */
    std::vector<uint64_t> pinned_only(16u * HM_ENGRAM_COLS_PER_RANK);
    for (size_t i = 0; i < pinned_only.size(); ++i) {
        pinned_only[i] = kPinStart + (i % kPinCount);
    }
    std::vector<uint8_t> pinned_out(pinned_only.size() * HM_ENGRAM_ROW_SLOT_BYTES, 0u);
    uint32_t ready_pin = 0;
    CHECK(hm_engram_gather_8col_progressive_flat(
              nullptr, t0_cmp, nullptr, pinned_only.data(), 16u, 8u, pinned_out.data(), 0,
              &ready_pin, nullptr, nullptr, nullptr) == HM_TRANSPORT_OK);
    CHECK(ready_pin == 16u);
    for (size_t i = 0; i < pinned_only.size(); ++i) {
        CHECK(std::memcmp(pinned_out.data() + i * HM_ENGRAM_ROW_SLOT_BYTES,
                          truth.data() + static_cast<size_t>(pinned_only[i]) *
                                             HM_ENGRAM_ROW_SLOT_BYTES,
                          HM_ENGRAM_ROW_SLOT_BYTES) == 0);
    }

    hm_engram_cache_destroy(t1_cmp);
    hm_engram_cache_destroy(t1_raw);
    hm_engram_tier0_destroy(t0_cmp);
    hm_engram_tier0_destroy(t0_raw);
    hm_engram_reader_close(reader_cmp);
    hm_engram_reader_close(reader_raw);
    unlink(path.c_str());

    std::printf("engram_hmf8_integration_tests: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
