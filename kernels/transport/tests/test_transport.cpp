// Unit tests for HaloMesh transport (Engram hashing, io_uring O_DIRECT reads,
// S3-FIFO cache, RDMA protocol math and fail-fast error codes).

#include "halomesh_hmidx.h"
#include "halomesh_transport.h"

#include "engram_golden_vectors.h"
#include "../src/engram_reader.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define CHECK_EQ_INT(actual, expected)                                            \
    do {                                                                          \
        ++g_checks;                                                               \
        long long a_ = static_cast<long long>(actual);                            \
        long long e_ = static_cast<long long>(expected);                          \
        if (a_ != e_) {                                                           \
            std::fprintf(                                                         \
                stderr,                                                           \
                "FAIL %s:%d: %s == %s (got %lld, expected %lld)\n",               \
                __FILE__,                                                         \
                __LINE__,                                                         \
                #actual,                                                          \
                #expected,                                                        \
                a_,                                                               \
                e_);                                                              \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

namespace {

bool read_whole_file(const std::string &path, std::vector<uint8_t> &out) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return false;
    }
    out.resize(static_cast<size_t>(st.st_size));
    size_t got = 0;
    while (got < out.size()) {
        ssize_t n = read(fd, out.data() + got, out.size() - got);
        if (n <= 0) {
            close(fd);
            return false;
        }
        got += static_cast<size_t>(n);
    }
    close(fd);
    return true;
}

bool write_all_fd(int fd, const uint8_t *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, data + sent, len - sent);
        if (n <= 0) {
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

void make_row_payload(uint64_t row, uint8_t *out_272) {
    std::memset(out_272, 0, HM_ENGRAM_ROW_SLOT_BYTES);
    for (uint32_t i = 0; i < HM_ENGRAM_WEIGHT_BYTES; ++i) {
        out_272[i] = static_cast<uint8_t>((row * 37 + i * 13 + 7) & 0xff);
    }
    for (uint32_t j = 0; j < HM_ENGRAM_SCALE_BYTES; ++j) {
        out_272[HM_ENGRAM_WEIGHT_BYTES + j] =
            static_cast<uint8_t>((row * 11 + j * 5 + 3) & 0xff);
    }
}

bool create_engram_fixture(const std::string &path, uint64_t rows) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return false;
    }
    uint64_t blocks = (rows + HM_ENGRAM_ROWS_PER_BLOCK - 1) / HM_ENGRAM_ROWS_PER_BLOCK;
    for (uint64_t block = 0; block < blocks; ++block) {
        uint8_t buf[HM_ENGRAM_BLOCK_BYTES];
        std::memset(buf, 0, sizeof(buf));
        for (uint32_t slot = 0; slot < HM_ENGRAM_ROWS_PER_BLOCK; ++slot) {
            uint64_t row = block * HM_ENGRAM_ROWS_PER_BLOCK + slot;
            if (row < rows) {
                make_row_payload(row, buf + slot * HM_ENGRAM_ROW_SLOT_BYTES);
            }
        }
        if (!write_all_fd(fd, buf, sizeof(buf))) {
            close(fd);
            return false;
        }
    }
    close(fd);
    return true;
}

std::string make_temp_path(const char *prefix) {
    std::string tmpl = std::string("/var/tmp/") + prefix + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = mkstemp(buf.data());
    if (fd >= 0) {
        close(fd);
        unlink(buf.data());
        return std::string(buf.data());
    }
    tmpl = std::string(prefix) + "_XXXXXX";
    buf.assign(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    fd = mkstemp(buf.data());
    if (fd >= 0) {
        close(fd);
        unlink(buf.data());
        return std::string(buf.data());
    }
    return std::string();
}

// Lex identifiers and punctuation from the local sources so the fixture runs
// offline. The production token map and rolling hash still determine the rows.
std::vector<uint32_t> code_tokens() {
    std::vector<uint32_t> ids;
    for (const char *name : {"rdma_fabric.cpp", "ar_bench.cpp", "reduce3.hpp", "rdma_runtime.hpp"}) {
        if (ids.size() == 65536) break;
        std::vector<uint8_t> src;
        CHECK(read_whole_file(std::string(HM_TRANSPORT_DATA_DIR) + "/../src/" + name, src));
        for (size_t i = 0; i < src.size() && ids.size() < 65536;) {
            uint32_t id = src[i++];
            if (std::isalnum(id) || id == '_') {
                while (i < src.size() && (std::isalnum(src[i]) || src[i] == '_'))
                    id = id * 131u + src[i++];
            } else if (std::isspace(id)) {
                while (i < src.size() && std::isspace(src[i])) ++i;
            }
            ids.push_back(id % HM_ENGRAM_RAW_VOCAB);
        }
    }
    return ids;
}

void test_rotated_gather(const uint32_t (&cols)[8], const uint64_t (&starts)[8],
                         hm_engram_tier0_config_t pin) {
    // Sparse shard at the real column offsets. Pin just the first slot of
    // the selected range so this test needs no multi-GiB allocation.
    const auto path = make_temp_path("halomesh_rotation");
    const int fd = open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
    CHECK(fd >= 0);
    if (fd < 0) return;
    for (unsigned j = 0; j < 8; ++j) {
        uint8_t page[HM_ENGRAM_BLOCK_BYTES]{};
        make_row_payload(cols[j], page + (starts[j] % HM_ENGRAM_ROWS_PER_BLOCK) *
                                          HM_ENGRAM_ROW_SLOT_BYTES);
        const auto offset = starts[j] / HM_ENGRAM_ROWS_PER_BLOCK * sizeof(page);
        CHECK_EQ_INT(pwrite(fd, page, sizeof(page), offset), sizeof(page));
    }
    close(fd);
    pin.row_count = 1;
    hm_engram_tier0_t *tier0 = nullptr;
    hm_engram_reader_t *reader = nullptr;
    hm_engram_cache_t *cache = nullptr;
    hm_engram_cache_config_t cfg{};
    cfg.capacity_rows = 128;
    CHECK_EQ_INT(hm_engram_tier0_create(&pin, &tier0), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_tier0_load(tier0, path.c_str(), 0), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 8, &reader), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_cache_create(&cfg, &cache), HM_TRANSPORT_OK);
    unlink(path.c_str());
    if (reader && tier0 && cache) {
        uint8_t out[8 * HM_ENGRAM_ROW_SLOT_BYTES];
        uint32_t ready = 0;
        uint64_t proposed[8];
        std::copy_n(starts, 8, proposed);
        ++proposed[0];  // Rejected token reads the next, zero-filled slot.
        auto gather = [&](const uint64_t *rows, hm_engram_chunk_callback_t cb) {
            std::memset(out, 0xff, sizeof(out));
            return hm_engram_gather_8col_progressive_flat(
                reader, tier0, cache, rows, 1, 1, out, 0, &ready, cb, nullptr, nullptr);
        };
        CHECK_EQ_INT(gather(proposed, [](uint32_t, void *) { return 1; }),
                     HM_TRANSPORT_E_CANCELLED);
        CHECK_EQ_INT(ready, 1);
        CHECK_EQ_INT(out[0], 0);
        hm_engram_cache_stats_t stats{};
        CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
        CHECK_EQ_INT(stats.inserts, 0);
        for (unsigned pass = 0; pass < 2; ++pass) {
            const auto prior = reader->stats;
            CHECK_EQ_INT(gather(starts, nullptr), HM_TRANSPORT_OK);
            CHECK_EQ_INT(ready, 1);
            for (unsigned j = 0; j < 8; ++j) {
                uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
                make_row_payload(cols[j], expected);
                CHECK(std::memcmp(out + j * sizeof(expected), expected, sizeof(expected)) == 0);
            }
            CHECK_EQ_INT(reader->stats.hit_rows - prior.hit_rows, pass ? 8 : 1);
            CHECK_EQ_INT(reader->stats.miss_rows - prior.miss_rows, pass ? 0 : 7);
            CHECK_EQ_INT(reader->stats.submitted_blocks - prior.submitted_blocks, pass ? 0 : 7);
            CHECK((reader->stats.wait_calls > prior.wait_calls) == !pass);
            CHECK((reader->stats.wait_ns > prior.wait_ns) == !pass);
        }
    }
    hm_engram_reader_close(reader);
    hm_engram_cache_destroy(cache);
    hm_engram_tier0_destroy(tier0);
}

void test_engram_pinning(hm_engram_hash_state_t *state) {
    auto ids = code_tokens();
    CHECK_EQ_INT(ids.size(), 65536);
    std::vector<hm_engram_hash_row_t> hashes(ids.size());
    CHECK_EQ_INT(hm_engram_hash_state_reset(state), HM_TRANSPORT_OK);
    for (size_t i = 0; i < ids.size(); ++i)
        CHECK_EQ_INT(hm_engram_hash_state_push(state, ids[i], 1, &hashes[i]), HM_TRANSPORT_OK);

    constexpr uint64_t gib = 1ull << 30;
    // Equal-budget fixture with 106 GiB of other allocations plus 2.5 GiB RDMA.
    constexpr uint64_t available = 122 * gib - 106 * gib - 5 * gib / 2;
    constexpr uint64_t reserve = 256u << 20;
    for (unsigned rotation : {0u, 2u}) {
        size_t before = 0, after = 0;
        for (unsigned rank = 0; rank < 3; ++rank) {
            uint32_t cols[8]{};
            uint64_t starts[8]{}, rows = 0;
            unsigned n = 0;
            for (unsigned col = 0; col < 24; ++col) {
                if ((col % 8 + col / 8 + rotation) % 3 != rank) continue;
                cols[n] = col;
                starts[n++] = rows;
                rows += hm_engram_bucket_prime(0, col);
            }
            CHECK_EQ_INT(n, 8);
            hm_transport::EngramCachePlan plan;
            auto configure = [&](uint64_t budget) {
                return hm_transport::plan_engram_cache(cols, starts, rank, budget, available, plan);
            };
            CHECK(!hm_transport::plan_engram_cache(cols, starts, 3, available, available, plan));
            CHECK(!configure(available + 1));
            const auto saved = cols[0];
            cols[0] = cols[1];
            CHECK(!configure(available));
            cols[0] = saved;
            ++starts[1];
            CHECK(!configure(available));
            --starts[1];
            CHECK(hm_transport::plan_engram_cache(cols, starts, rank, UINT64_MAX, UINT64_MAX, plan));
            CHECK_EQ_INT(plan.tier1_rows, 10000000);
            CHECK(configure(reserve));
            CHECK(!plan.pin.row_count && !plan.tier1_rows);
            // Both open-addressed tables double near a power-of-two boundary.
            CHECK(configure(reserve + 768ull * (1u << 20)));
            CHECK(plan.tier1_rows < (1u << 20));
            CHECK(configure(4 * gib));
            CHECK(!plan.pin.row_count && plan.tier1_rows == (4 * gib - reserve) / 768);
            CHECK(configure(available));
            CHECK_EQ_INT(plan.pin.rank, rank);
            CHECK_EQ_INT(plan.pin.ngram_idx, (rank + 3 - rotation) % 3 == 1 ? 1 : 2);
            const auto pin = plan.pin;
            uint64_t selected = 0;
            for (unsigned j = 0; j < n; ++j) {
                if (cols[j] / 8 != pin.ngram_idx) continue;
                CHECK_EQ_INT(starts[j], pin.local_row_start + selected);
                selected += hm_engram_bucket_prime(0, cols[j]);
            }
            CHECK_EQ_INT(pin.row_count, selected);
            test_rotated_gather(cols, starts, pin);
            const uint64_t cost = reserve + pin.row_count * HM_ENGRAM_ROW_SLOT_BYTES;
            CHECK(cost + 768ull * plan.tier1_rows <= available);
            // Cold start, admission after each 4096-token step. Even if every
            // row stays in the small S3 queue, this trace must fit without eviction.
            auto replay = [&](bool baseline) {
                std::unordered_set<uint64_t> resident, blocks;
                size_t reads = 0;
                for (size_t i = 0; i < hashes.size(); ++i) {
                    if (i % 4096 == 0) {
                        reads += blocks.size();
                        blocks.clear();
                    }
                    for (unsigned j = 0; j < 8; ++j) {
                        const auto col = cols[j];
                        const uint64_t row = starts[j] + hashes[i].row_id[0][col] -
                                             hm_engram_bucket_offset(0, col);
                        const bool pinned = row >= pin.local_row_start &&
                                            row - pin.local_row_start < pin.row_count;
                        if (baseline ? col / 8 == 1 : pinned) continue;
                        if (resident.insert(row).second)
                            blocks.insert(row / HM_ENGRAM_ROWS_PER_BLOCK);
                    }
                }
                CHECK(resident.size() <= plan.tier1_rows / 10);
                return reads + blocks.size();
            };
            before = std::max(before, replay(true));
            after = std::max(after, replay(false));
            CHECK(configure(cost));
            CHECK(plan.pin.row_count == pin.row_count && !plan.tier1_rows);
            CHECK(configure(cost - 1));
            CHECK(plan.pin.row_count < pin.row_count);
            CHECK(configure(12 * gib));
            CHECK(plan.pin.row_count && reserve + plan.pin.row_count * HM_ENGRAM_ROW_SLOT_BYTES +
                  768ull * plan.tier1_rows <= 12 * gib);
        }
        std::printf("Engram rotation %u, busiest rank blocks %zu -> %zu\n", rotation, before, after);
        CHECK(before > 0 && after * 5 <= before * 4);
    }
}

void test_engram_hash_vectors() {
    std::vector<uint8_t> raw;
    const char *env_map = std::getenv("HM_ENGRAM_TOKEN_MAP");
    std::string map_path = (env_map && *env_map)
                               ? std::string(env_map)
                               : std::string(HM_TRANSPORT_DATA_DIR) + "/engram_token_map.bin";
    CHECK(read_whole_file(map_path, raw));
    CHECK_EQ_INT(raw.size(), HM_ENGRAM_RAW_VOCAB * sizeof(uint32_t));
    if (raw.size() != HM_ENGRAM_RAW_VOCAB * sizeof(uint32_t)) {
        return;
    }
    std::vector<uint32_t> token_map(HM_ENGRAM_RAW_VOCAB);
    std::memcpy(token_map.data(), raw.data(), raw.size());
    CHECK_EQ_INT(token_map[2], kGoldenPadCompressed);

    hm_engram_hash_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.token_map = token_map.data();
    cfg.token_map_len = HM_ENGRAM_RAW_VOCAB;
    cfg.pad_token_id = 2;
    cfg.compressed_vocab_size = HM_ENGRAM_COMPRESSED_VOCAB;
    hm_engram_hash_state_t *state = nullptr;
    CHECK_EQ_INT(hm_engram_hash_state_create(&cfg, &state), HM_TRANSPORT_OK);
    CHECK(state != nullptr);
    if (!state) {
        return;
    }

    size_t vector_index = 0;
    for (size_t i = 0; i < sizeof(kGoldenRawTokens) / sizeof(kGoldenRawTokens[0]); ++i) {
        hm_engram_hash_row_t row;
        std::memset(&row, 0, sizeof(row));
        CHECK_EQ_INT(
            hm_engram_hash_state_push(state, kGoldenRawTokens[i], kGoldenTokenMask[i], &row),
            HM_TRANSPORT_OK);
        if (vector_index < sizeof(kGoldenHashVectors) / sizeof(kGoldenHashVectors[0]) &&
            kGoldenHashVectors[vector_index].position == i) {
            for (uint32_t layer = 0; layer < HM_ENGRAM_LAYERS; ++layer) {
                for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
                    if (row.row_id[layer][col] != kGoldenHashVectors[vector_index].rows[layer][col]) {
                        std::fprintf(
                            stderr,
                            "hash mismatch pos=%zu layer=%u col=%u: got %u expected %u\n",
                            i,
                            layer,
                            col,
                            row.row_id[layer][col],
                            kGoldenHashVectors[vector_index].rows[layer][col]);
                        ++g_failures;
                    }
                    ++g_checks;
                }
            }
            ++vector_index;
        }
    }
    CHECK_EQ_INT(vector_index, sizeof(kGoldenHashVectors) / sizeof(kGoldenHashVectors[0]));

    // Reset reproduces the same sequence start.
    CHECK_EQ_INT(hm_engram_hash_state_reset(state), HM_TRANSPORT_OK);
    hm_engram_hash_row_t again;
    CHECK_EQ_INT(
        hm_engram_hash_state_push(state, kGoldenRawTokens[0], kGoldenTokenMask[0], &again),
        HM_TRANSPORT_OK);
    for (uint32_t layer = 0; layer < HM_ENGRAM_LAYERS; ++layer) {
        for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
            CHECK(again.row_id[layer][col] == kGoldenHashVectors[0].rows[layer][col]);
        }
    }
    // Invalid raw token id is rejected.
    CHECK_EQ_INT(hm_engram_hash_state_push(state, HM_ENGRAM_RAW_VOCAB, 1, &again), HM_TRANSPORT_E_HASH);

    // Bad map shapes / duplicate ids fail hash validation.
    hm_engram_hash_config_t bad = cfg;
    bad.token_map_len = 100;
    hm_engram_hash_state_t *bad_state = nullptr;
    CHECK_EQ_INT(hm_engram_hash_state_create(&bad, &bad_state), HM_TRANSPORT_E_HASH);
    CHECK(bad_state == nullptr);
    std::vector<uint32_t> dup_map(HM_ENGRAM_RAW_VOCAB, 0);
    bad = cfg;
    bad.token_map = dup_map.data();
    CHECK_EQ_INT(hm_engram_hash_state_create(&bad, &bad_state), HM_TRANSPORT_E_HASH);
    CHECK_EQ_INT(hm_engram_hash_state_create(nullptr, &bad_state), HM_TRANSPORT_E_INVALID);
    test_engram_pinning(state);
    hm_engram_hash_state_destroy(state);

    // Hash state owns its token map copy: caller mutation must not affect it.
    std::vector<uint32_t> owned_map = token_map;
    cfg.token_map = owned_map.data();
    hm_engram_hash_state_t *owned_state = nullptr;
    CHECK_EQ_INT(hm_engram_hash_state_create(&cfg, &owned_state), HM_TRANSPORT_OK);
    CHECK(owned_state != nullptr);
    if (owned_state) {
        std::fill(owned_map.begin(), owned_map.end(), 0u);
        hm_engram_hash_row_t row;
        CHECK_EQ_INT(
            hm_engram_hash_state_push(owned_state, kGoldenRawTokens[0], kGoldenTokenMask[0], &row),
            HM_TRANSPORT_OK);
        for (uint32_t layer = 0; layer < HM_ENGRAM_LAYERS; ++layer) {
            for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
                CHECK(row.row_id[layer][col] == kGoldenHashVectors[0].rows[layer][col]);
            }
        }
        hm_engram_hash_state_destroy(owned_state);
    }

    // Bucket layout constants.
    CHECK_EQ_INT(hm_engram_layer_id(0), 1);
    CHECK_EQ_INT(hm_engram_layer_id(1), 14);
    CHECK_EQ_INT(hm_engram_layer_id(2), 0);
    CHECK_EQ_INT(hm_engram_bucket_prime(0, 0), 16000057);
    CHECK_EQ_INT(hm_engram_bucket_prime(0, 23), 16000463);
    CHECK_EQ_INT(hm_engram_bucket_prime(1, 0), 16000477);
    CHECK_EQ_INT(hm_engram_bucket_prime(1, 23), 16000889);
    CHECK_EQ_INT(hm_engram_bucket_offset(0, 8), 128000880);
    CHECK_EQ_INT(hm_engram_bucket_offset(1, 8), 128004290);
    CHECK_EQ_INT(hm_engram_layer_row_count(0), 384006168);
    CHECK_EQ_INT(hm_engram_layer_row_count(1), 384016682);
    CHECK_EQ_INT(hm_engram_bucket_prime(2, 0), 0);
    CHECK_EQ_INT(hm_engram_bucket_prime(0, 24), 0);
    CHECK_EQ_INT(hm_engram_column_owner(24), UINT32_MAX);
    uint32_t owner_counts[3] = {0, 0, 0};
    for (uint32_t col = 0; col < HM_ENGRAM_COLS; ++col) {
        uint32_t owner = hm_engram_column_owner(col);
        CHECK(owner < 3);
        ++owner_counts[owner];
    }
    CHECK_EQ_INT(owner_counts[0], 8);
    CHECK_EQ_INT(owner_counts[1], 8);
    CHECK_EQ_INT(owner_counts[2], 8);
}

void test_engram_io_reader() {
    std::string path = make_temp_path("halomesh_engram_fixture");
    CHECK(!path.empty());
    if (path.empty()) {
        return;
    }
    uint64_t total_rows = 64;
    CHECK(create_engram_fixture(path, total_rows));

    hm_engram_reader_t *reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 8, &reader), HM_TRANSPORT_OK);
    if (reader) {
        const uint64_t rows[] = {60, 0, 14, 15, 59, 0, 33, 61, 29, 63, 14, 45, 16, 17, 18, 19};
        const uint32_t count = sizeof(rows) / sizeof(rows[0]);
        std::vector<hm_engram_row_t> out(count);
        hm_transport_status_t st = hm_engram_reader_read_rows(reader, rows, count, out.data(), 2000000000ULL);
        CHECK_EQ_INT(st, HM_TRANSPORT_OK);
        if (st == HM_TRANSPORT_OK) {
            for (uint32_t i = 0; i < count; ++i) {
                uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
                make_row_payload(rows[i], expected);
                CHECK_EQ_INT(out[i].local_row, rows[i]);
                CHECK(std::memcmp(out[i].payload, expected, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
                CHECK(std::memcmp(out[i].payload + 264, expected + 264, 8) == 0);
            }
        }
        // Out-of-range row fails fast (block beyond end of packed file).
        uint64_t bad_row = total_rows * 2 + HM_ENGRAM_ROWS_PER_BLOCK;
        hm_engram_row_t bad_out;
        st = hm_engram_reader_read_rows(reader, &bad_row, 1, &bad_out, 1000000000ULL);
        CHECK_EQ_INT(st, HM_TRANSPORT_E_BAD_LAYOUT);
        hm_engram_reader_close(reader);
        reader = nullptr;
    }

    // Duplicates in one block are deduplicated: one staging slot is enough.
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 1, &reader), HM_TRANSPORT_OK);
    if (reader) {
        const uint64_t rows[] = {0, 14, 0, 13};
        hm_engram_row_t out[4];
        CHECK_EQ_INT(
            hm_engram_reader_read_rows(reader, rows, 4, out, 1000000000ULL),
            HM_TRANSPORT_OK);
        for (uint32_t i = 0; i < 4; ++i) {
            uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
            make_row_payload(rows[i], expected);
            CHECK_EQ_INT(out[i].local_row, rows[i]);
            CHECK(std::memcmp(out[i].payload, expected, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        hm_engram_reader_close(reader);
        reader = nullptr;
    }

    // Streaming batches: 2 staging slots still cover 3 distinct blocks.
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 2, &reader), HM_TRANSPORT_OK);
    if (reader) {
        const uint64_t rows[] = {0, 15, 30};
        hm_engram_row_t out[3];
        CHECK_EQ_INT(
            hm_engram_reader_read_rows(reader, rows, 3, out, 1000000000ULL),
            HM_TRANSPORT_OK);
        for (uint32_t i = 0; i < 3; ++i) {
            uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
            make_row_payload(rows[i], expected);
            CHECK_EQ_INT(out[i].local_row, rows[i]);
            CHECK(std::memcmp(out[i].payload, expected, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        // Overflowing row bound must fail instead of wrapping into another block.
        uint64_t huge_row = 67553994410557455ULL;
        hm_engram_row_t bad_out;
        CHECK_EQ_INT(
            hm_engram_reader_read_rows(reader, &huge_row, 1, &bad_out, 1000000000ULL),
            HM_TRANSPORT_E_BAD_LAYOUT);
        // Cross-thread serialized reads (e.g. opened on main, read on a worker thread)
        // must succeed without io_uring SINGLE_ISSUER -EEXIST failures.
        hm_transport_status_t xthread_st = HM_TRANSPORT_E_IO;
        hm_engram_row_t xout{};
        uint64_t xrow = 17;
        std::thread worker([&]() {
            xthread_st = hm_engram_reader_read_rows(reader, &xrow, 1, &xout, 1000000000ULL);
        });
        worker.join();
        CHECK_EQ_INT(xthread_st, HM_TRANSPORT_OK);
        if (xthread_st == HM_TRANSPORT_OK) {
            uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
            make_row_payload(xrow, expected);
            CHECK(std::memcmp(xout.payload, expected, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        hm_engram_reader_close(reader);
    }

    // Missing file and malformed size.
    CHECK_EQ_INT(hm_engram_reader_open("/var/tmp/does-not-exist-halomesh", 4, &reader), HM_TRANSPORT_E_IO);
    std::string malformed = make_temp_path("halomesh_engram_malformed");
    int mfd = open(malformed.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (mfd >= 0) {
        uint8_t byte = 0;
        CHECK(write_all_fd(mfd, &byte, 1));
        close(mfd);
    }
    CHECK_EQ_INT(hm_engram_reader_open(malformed.c_str(), 4, &reader), HM_TRANSPORT_E_BAD_LAYOUT);
    unlink(malformed.c_str());

    // Short read / EIO fail-fast: truncate the backing file after opening.
    std::string short_path = make_temp_path("halomesh_engram_short");
    CHECK(create_engram_fixture(short_path, 16));
    CHECK_EQ_INT(hm_engram_reader_open(short_path.c_str(), 4, &reader), HM_TRANSPORT_OK);
    if (reader) {
        CHECK_EQ_INT(truncate(short_path.c_str(), 0), 0);
        uint64_t row = 0;
        hm_engram_row_t out;
        hm_transport_status_t st = hm_engram_reader_read_rows(reader, &row, 1, &out, 1000000000ULL);
        CHECK(st == HM_TRANSPORT_E_SHORT_READ || st == HM_TRANSPORT_E_IO);
        // A poisoned reader fails explicitly on reuse.
        CHECK_EQ_INT(hm_engram_reader_read_rows(reader, &row, 1, &out, 1000000000ULL), HM_TRANSPORT_E_FATAL);
        hm_engram_reader_close(reader);
        reader = nullptr;
    }
    unlink(short_path.c_str());
    unlink(path.c_str());
}

void make_cache_payload(uint64_t row, uint8_t *out_272) {
    for (uint32_t i = 0; i < HM_ENGRAM_ROW_SLOT_BYTES; ++i) {
        out_272[i] = static_cast<uint8_t>((row * 131 + i * 17 + 1) & 0xff);
    }
}

void test_s3fifo_cache() {
    hm_engram_cache_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.capacity_rows = 4;
    cfg.small_rows = 2;
    cfg.ghost_rows = 4;
    cfg.layer_id = 1;
    hm_engram_cache_t *cache = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(&cfg, &cache), HM_TRANSPORT_OK);
    CHECK(cache != nullptr);
    if (!cache) {
        return;
    }
    int hit = -1;
    uint8_t out[HM_ENGRAM_ROW_SLOT_BYTES];
    uint8_t payload[HM_ENGRAM_ROW_SLOT_BYTES];
    make_cache_payload(1, payload);
    CHECK_EQ_INT(hm_engram_cache_lookup(cache, 1, out, &hit), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hit, 0);
    for (uint64_t row = 1; row <= 4; ++row) {
        make_cache_payload(row, payload);
        CHECK_EQ_INT(hm_engram_cache_put(cache, row, payload), HM_TRANSPORT_OK);
    }
    hm_engram_cache_stats_t stats;
    CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
    CHECK(stats.rows <= cfg.capacity_rows);
    CHECK_EQ_INT(stats.rows, 2);
    CHECK_EQ_INT(stats.evictions, 2);
    CHECK_EQ_INT(stats.misses, 1);
    CHECK_EQ_INT(hm_engram_cache_lookup(cache, 1, out, &hit), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hit, 0);
    CHECK_EQ_INT(hm_engram_cache_lookup(cache, 2, out, &hit), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hit, 0);
    for (uint64_t row : {3ULL, 4ULL}) {
        make_cache_payload(row, payload);
        hit = -1;
        CHECK_EQ_INT(hm_engram_cache_lookup(cache, row, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 1);
        CHECK(std::memcmp(out, payload, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
    }
    CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
    CHECK(stats.promotions >= 2);
    // Fill to capacity and force a small-queue eviction of row 5.
    for (uint64_t row = 5; row <= 7; ++row) {
        make_cache_payload(row, payload);
        CHECK_EQ_INT(hm_engram_cache_put(cache, row, payload), HM_TRANSPORT_OK);
    }
    CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
    CHECK_EQ_INT(stats.rows, 4);
    CHECK_EQ_INT(hm_engram_cache_lookup(cache, 5, out, &hit), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hit, 0);
    for (uint64_t row : {6ULL, 7ULL}) {
        make_cache_payload(row, payload);
        CHECK_EQ_INT(hm_engram_cache_put(cache, row, payload), HM_TRANSPORT_OK);
        hit = -1;
        CHECK_EQ_INT(hm_engram_cache_lookup(cache, row, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 1);
        CHECK(std::memcmp(out, payload, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
    }
    // Row 1 is in the ghost queue: inserting it goes straight to main.
    make_cache_payload(1, payload);
    uint64_t ghost_hits_before = stats.ghost_hits;
    CHECK_EQ_INT(hm_engram_cache_put(cache, 1, payload), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
    CHECK(stats.ghost_hits == ghost_hits_before + 1);
    CHECK(stats.rows <= cfg.capacity_rows);
    hit = -1;
    CHECK_EQ_INT(hm_engram_cache_lookup(cache, 1, out, &hit), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hit, 1);
    CHECK(std::memcmp(out, payload, HM_ENGRAM_ROW_SLOT_BYTES) == 0);

    // Per-layer isolation: a second cache instance sees none of the first's rows.
    hm_engram_cache_config_t cfg2 = cfg;
    cfg2.layer_id = 14;
    cfg2.ghost_rows = 2;
    hm_engram_cache_t *cache2 = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(&cfg2, &cache2), HM_TRANSPORT_OK);
    CHECK(cache2 != nullptr);
    if (cache2) {
        hit = -1;
        CHECK_EQ_INT(hm_engram_cache_lookup(cache2, 1, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 0);
        make_cache_payload(1, payload);
        CHECK_EQ_INT(hm_engram_cache_put(cache2, 1, payload), HM_TRANSPORT_OK);
        hit = -1;
        CHECK_EQ_INT(hm_engram_cache_lookup(cache2, 1, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 1);
        hm_engram_cache_stats_t s2;
        CHECK_EQ_INT(hm_engram_cache_stats(cache2, &s2), HM_TRANSPORT_OK);
        CHECK_EQ_INT(s2.rows, 1);
        // cache1 was not modified by cache2 lookups/puts.
        hm_engram_cache_stats_t s1_after;
        CHECK_EQ_INT(hm_engram_cache_stats(cache, &s1_after), HM_TRANSPORT_OK);
        CHECK_EQ_INT(s1_after.rows, stats.rows);
        hm_engram_cache_destroy(cache2);
    }

    // Invalid configs fail explicitly.
    hm_engram_cache_config_t bad;
    std::memset(&bad, 0, sizeof(bad));
    bad.capacity_rows = 1;
    hm_engram_cache_t *bad_cache = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(&bad, &bad_cache), HM_TRANSPORT_E_INVALID);
    bad.capacity_rows = 4;
    bad.small_rows = 4;
    CHECK_EQ_INT(hm_engram_cache_create(&bad, &bad_cache), HM_TRANSPORT_E_INVALID);
    bad = cfg;
    bad.ghost_rows = UINT32_MAX;
    CHECK_EQ_INT(hm_engram_cache_create(&bad, &bad_cache), HM_TRANSPORT_E_CAPACITY);
    CHECK_EQ_INT(hm_engram_cache_put(cache, 9, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_engram_cache_lookup(nullptr, 1, out, &hit), HM_TRANSPORT_E_INVALID);
    hm_engram_cache_destroy(cache);
}

void test_rdma_protocol_math() {
    CHECK_EQ_INT(hm_rdma_tag_encode(0, 0, 0, 0), 0);
    CHECK_EQ_INT(hm_rdma_tag_encode(3, 255, 63, 0xffff), 0xffffffffu);
    uint32_t tag = hm_rdma_tag_encode(HM_RDMA_TAG_OP_CREDIT, 3, 5, 0x1234);
    CHECK_EQ_INT(tag, (1u << 30) | (3u << 22) | (5u << 16) | 0x1234u);
    uint8_t op = 0;
    uint8_t slot = 0;
    uint8_t chunk = 0;
    uint16_t seq16 = 0;
    hm_rdma_tag_decode(tag, &op, &slot, &chunk, &seq16);
    CHECK_EQ_INT(op, HM_RDMA_TAG_OP_CREDIT);
    CHECK_EQ_INT(slot, 3);
    CHECK_EQ_INT(chunk, 5);
    CHECK_EQ_INT(seq16, 0x1234);
    CHECK_EQ_INT(ntohl(htonl(tag)), tag);

    CHECK_EQ_INT(hm_rdma_select_protocol(0, HM_RDMA_DEFAULT_THRESHOLD_BYTES), -1);
    CHECK_EQ_INT(hm_rdma_select_protocol(20480, HM_RDMA_DEFAULT_THRESHOLD_BYTES), 0);
    CHECK_EQ_INT(hm_rdma_select_protocol(43008, HM_RDMA_DEFAULT_THRESHOLD_BYTES), 0);
    CHECK_EQ_INT(hm_rdma_select_protocol(43009, HM_RDMA_DEFAULT_THRESHOLD_BYTES), 1);
    CHECK_EQ_INT(hm_rdma_select_protocol(122880, HM_RDMA_DEFAULT_THRESHOLD_BYTES), 1);
    CHECK_EQ_INT(hm_rdma_select_protocol(192, 0), 1);
    CHECK_EQ_INT(hm_rdma_select_protocol(191, 0), 0);

    uint64_t bounds[4] = {0, 0, 0, 0};
    CHECK_EQ_INT(hm_rdma_shard_bounds(0, bounds), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_shard_bounds(20480, bounds), HM_TRANSPORT_OK);
    CHECK_EQ_INT(bounds[0], 0);
    CHECK_EQ_INT(bounds[1], 6848);
    CHECK_EQ_INT(bounds[2], 13696);
    CHECK_EQ_INT(bounds[3], 20480);
    CHECK_EQ_INT(hm_rdma_shard_bounds(122880, bounds), HM_TRANSPORT_OK);
    CHECK_EQ_INT(bounds[1], 40960);
    CHECK_EQ_INT(bounds[2], 81920);
    CHECK_EQ_INT(bounds[3], 122880);
    CHECK_EQ_INT(hm_rdma_shard_bounds(409600, bounds), HM_TRANSPORT_OK);
    CHECK_EQ_INT(bounds[1], 136576);
    CHECK_EQ_INT(bounds[2], 273088);
    CHECK_EQ_INT(bounds[3], 409600);
    CHECK_EQ_INT(hm_rdma_shard_bounds(100, bounds), HM_TRANSPORT_OK);
    CHECK_EQ_INT(bounds[3], 100);
    for (int i = 0; i < 3; ++i) {
        CHECK(bounds[i] <= bounds[i + 1]);
    }

    CHECK_EQ_INT(hm_rdma_credit_ok(0, -1, 4), 1);
    CHECK_EQ_INT(hm_rdma_credit_ok(3, -1, 4), 1);
    CHECK_EQ_INT(hm_rdma_credit_ok(4, -1, 4), 0);
    CHECK_EQ_INT(hm_rdma_credit_ok(4, 0, 4), 1);
    CHECK_EQ_INT(hm_rdma_credit_ok(5, 0, 4), 0);
    CHECK_EQ_INT(hm_rdma_credit_ok(5, 1, 4), 1);
    CHECK_EQ_INT(hm_rdma_credit_ok(4, 0, 0), 0);
}

hm_rdma_rx_begin_params_t make_rx_params(
    uint64_t seq,
    uint32_t mode,
    uint64_t wire_bytes,
    uint32_t tile_count,
    uint32_t local_rank,
    uint32_t peer_id,
    uint32_t qps = 1,
    uint32_t rows = 0,
    const hm_rdma_tile_plan_t *plan = nullptr,
    uint64_t stripe_min = UINT64_MAX) {
    hm_rdma_rx_begin_params_t p{};
    p.seq = seq;
    p.mode = mode;
    p.wire_bytes = wire_bytes;
    p.tile_count = tile_count;
    p.local_rank = local_rank;
    p.peer_id = peer_id;
    p.qps = qps;
    p.rows = rows;
    p.stripe_min_bytes = stripe_min;
    p.tile_plan = plan;
    return p;
}

void test_first_collective() {
    // An inline command can still be draining when a peer sends the first
    // DATA. Accept only sequence zero, then check its shape against the plan.
    hm_rdma_rx_state_t rx;
    const auto accept = [&](unsigned lane, uint8_t op, uint8_t slot,
                            uint8_t chunk, uint16_t seq, unsigned bytes) {
        return hm_rdma_rx_accept(&rx, lane, hm_rdma_tag_encode(op, slot, chunk, seq),
                                 bytes, 0, 1);
    };
    constexpr uint8_t ready = HM_RDMA_MAX_LANES;
    constexpr uint8_t data = HM_RDMA_TAG_OP_DATA;
    for (unsigned qps : {1u, 2u, 4u}) {
        auto p = make_rx_params(0, HM_RDMA_MODE_ENGRAM_GATHER, 0, 1, 0, 1, qps);
        hm_rdma_rx_init(&rx, 2);
        CHECK_EQ_INT(accept(0, data, 1, ready, 1, 8), HM_TRANSPORT_E_RDMA_PROTOCOL);
        CHECK_EQ_INT(accept(0, data, 1, ready, 0, 8), HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
        CHECK_EQ_INT(accept(0, HM_RDMA_TAG_OP_CREDIT, 0, 0, 0, 8), HM_TRANSPORT_E_RDMA_PROTOCOL);
        CHECK_EQ_INT(accept(0, HM_RDMA_TAG_OP_PHASE2, 0, 0, 0, 8), HM_TRANSPORT_E_RDMA_PROTOCOL);
        CHECK_EQ_INT(accept(0, data, 0, ready, 0, 0), HM_TRANSPORT_E_RDMA_PROTOCOL);
        CHECK_EQ_INT(accept(0, data, 0, ready, 0, 8), HM_TRANSPORT_OK);
        CHECK_EQ_INT(accept(0, data, 0, ready, 0, 8), HM_TRANSPORT_E_RDMA_PROTOCOL);
        CHECK_EQ_INT(accept(0, data, 1, ready, 1, 8), HM_TRANSPORT_E_RDMA_PROTOCOL);
        CHECK(!rx.in_flight && !rx.slot[0].validated);
        CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
        CHECK(rx.slot[0].data_done && rx.slot[0].data_bytes == 8 && !rx.early_mask);
        for (unsigned error = 0; error < 3; ++error) {
            hm_rdma_rx_init(&rx, 2);
            CHECK_EQ_INT(accept(error == 0, data, 0, error == 1 ? 1 : ready,
                                0, error == 2 ? 4 : 8), HM_TRANSPORT_OK);
            CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p),
                         error == 0 ? HM_TRANSPORT_E_RDMA_PROTOCOL : HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
            CHECK(!rx.slot[0].data_done && !rx.slot[0].validated);
        }
        // The first striped DATA on an unused lane may precede lane 0.
        for (unsigned first = 1; first < qps; ++first) {
            hm_rdma_rx_init(&rx, 2);
            CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
            CHECK_EQ_INT(accept(0, data, 1, 0, 1, 64), HM_TRANSPORT_E_RDMA_PROTOCOL);
            CHECK_EQ_INT(accept(first, data, 1, first, 1, 64), HM_TRANSPORT_OK);
            CHECK_EQ_INT(accept(0, data, 0, ready, 0, 8), HM_TRANSPORT_OK);
            CHECK(rx.slot[0].data_done && rx.early_seq == 1);
            auto next = make_rx_params(1, HM_RDMA_MODE_ONE_ROUND_FP32,
                                       64 * qps, 1, 0, 1, qps, 0, nullptr, 64);
            CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &next), HM_TRANSPORT_OK);
            for (unsigned l = 0; l < qps; ++l) {
                if (l != first) CHECK_EQ_INT(accept(l, data, 1, l, 1, 64), HM_TRANSPORT_OK);
            }
            CHECK(rx.slot[1].data_done && rx.slot[1].data_bytes == 64 * qps);
        }
    }
}

void test_rdma_rx_state_machine() {
    hm_rdma_rx_state_t rx;
    hm_rdma_rx_init(&rx, 8);
    hm_rdma_rx_begin_params_t p =
        make_rx_params(0, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    // First tag must be seq16=0 and must initialize the window (R1 regression).
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 1), 64, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.last_tag_seq, 0);
    CHECK_EQ_INT(rx.slot[0].data_done, 1);
    // Duplicate tile for same sequence is fatal.
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
    // Two-round: phase two may arrive before phase-one data completes, but
    // duplicate or wrong-sized/owner chunks are rejected.
    p = make_rx_params(1, HM_RDMA_MODE_TWO_ROUND_FP32, 192, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 2, 0, 1), 64, 0, 1),
        HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 0, 1), 60, 0, 1),
        HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, 1, 1, 1), 60, 0, 1),
        HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, 1, 1, 1), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.slot[1].data_done, 0);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, 1, 1, 1), 64, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 0, 1), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.slot[1].data_done, 1);
    CHECK_EQ_INT(rx.slot[1].phase2_done, 1);
    // Credit-ahead and duplicate credit are fatal; valid in-flight credit accepted once.
    hm_rdma_rx_init(&rx, 8);
    p = make_rx_params(0, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_CREDIT, 1, 0, 1), 8, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_CREDIT, 0, 0, 0), 8, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_CREDIT, 0, 0, 0), 8, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
    // 16-bit wrap: 65535 -> 0 must be accepted as 65536, stale tags rejected.
    hm_rdma_rx_init(&rx, 8);
    uint64_t seq = 0;
    for (uint64_t s = 0; s <= 65540; ++s) {
        uint32_t slot = static_cast<uint32_t>(s % 8);
        p = make_rx_params(s, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1);
        CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
        hm_transport_status_t st = hm_rdma_rx_accept(
            &rx, 0,
            hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, static_cast<uint8_t>(slot), 0,
                               static_cast<uint16_t>(s & 0xffffu)),
            64, 0, 1);
        if (st != HM_TRANSPORT_OK) {
            std::fprintf(stderr, "wrap reject at seq %llu status %d\n",
                         static_cast<unsigned long long>(s), static_cast<int>(st));
            ++g_failures;
            break;
        }
        seq = s;
    }
    CHECK_EQ_INT(seq, 65540);
    CHECK_EQ_INT(rx.last_tag_seq, 65540);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 4, 0, 0), 64, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
}

void test_canonical_reduction_and_helpers() {
    const float a = 0.1f;
    const float b = 0.1f;
    const float c = 0.5f;
    float out[1];
    hm_rdma_reduce3_fp32(&a, &b, &c, out, 1);
    uint32_t bits = 0;
    std::memcpy(&bits, out, sizeof(bits));
    CHECK_EQ_INT(bits, 0x3f333333u);
    float naive = (c + a) + b;
    uint32_t naive_bits = 0;
    std::memcpy(&naive_bits, &naive, sizeof(naive_bits));
    CHECK_EQ_INT(naive_bits, 0x3f333334u);
    CHECK(naive_bits != bits);

    uint16_t b0 = hm_rdma_f32_to_bf16_rne(0.1f);
    uint16_t b1 = hm_rdma_f32_to_bf16_rne(0.1f);
    uint16_t b2 = hm_rdma_f32_to_bf16_rne(0.5f);
    float bout[1];
    hm_rdma_reduce3_bf16(&b0, &b1, &b2, bout, 1);
    float p0 = hm_rdma_bf16_to_f32(b0);
    float p1 = hm_rdma_bf16_to_f32(b1);
    float p2 = hm_rdma_bf16_to_f32(b2);
    float expected_bf = p0 + p1;
    expected_bf = expected_bf + p2;
    uint32_t expected_bits = 0;
    std::memcpy(&expected_bits, &expected_bf, sizeof(expected_bits));
    std::memcpy(&bits, &bout[0], sizeof(bits));
    CHECK_EQ_INT(bits, expected_bits);
    uint16_t packed[1];
    hm_rdma_reduce3_to_bf16(&a, &b, &c, packed, 1);
    CHECK_EQ_INT(packed[0], hm_rdma_f32_to_bf16_rne(out[0]));

    hm_rdma_tile_plan_t plan;
    CHECK_EQ_INT(hm_rdma_plan_tiles(20480, 64, 4, &plan), HM_TRANSPORT_OK);
    CHECK_EQ_INT(plan.count, 4);
    CHECK_EQ_INT(plan.tail_index, 3);
    CHECK_EQ_INT(plan.length[3], 64);
    CHECK_EQ_INT(plan.offset[0], 0);
    uint64_t sum = 0;
    for (uint32_t i = 0; i < plan.count; ++i) {
        CHECK_EQ_INT(plan.offset[i], sum);
        sum += plan.length[i];
    }
    CHECK_EQ_INT(sum, 20480);
    CHECK_EQ_INT(hm_rdma_plan_tiles(0, 0, 4, &plan), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_tiles(100, 200, 4, &plan), HM_TRANSPORT_E_INVALID);
    CHECK(hm_rdma_signal_stride(8, 1) <= HM_RDMA_SIGNAL_STRIDE);
    CHECK_EQ_INT(hm_rdma_signal_stride(8, 64), HM_RDMA_SIGNAL_STRIDE);
    CHECK_EQ_INT(hm_rdma_ring_slot_reusable(0, 8, -1), 1);
    CHECK_EQ_INT(hm_rdma_ring_slot_reusable(7, 8, -1), 1);
    CHECK_EQ_INT(hm_rdma_ring_slot_reusable(8, 8, 0), 0);
    CHECK_EQ_INT(hm_rdma_ring_slot_reusable(8, 8, 1), 1);
}

uint32_t float_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float from_bits(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// Fix operand priority when two NaNs have different payloads. Compilers can
// otherwise commute the operands of one add even with reassociation disabled.
float ordered_add(float a, float b) {
    if ((float_bits(a) & 0x7fffffff) > 0x7f800000) {
        return from_bits(float_bits(a) | 0x00400000);
    }
    return a + b;
}

void test_reduce3_bits() {
    int failures_before = g_failures;
    constexpr uint32_t edges[] = {
        0x3f808000, 0x3f818000, 0x7f7f8000, 0x00008000, 0x00008001,
        0x80000000, 0x7f800000, 0xff800000, 0x7f800001, 0xffc18001,
        0x7fc5ffff, 0xff808080, 0x807fffff, 0x00000001, 0xbf808000, 0xbf818000
    };
    for (size_t n : {1u, 15u, 16u, 17u, 65535u, 65536u, 81920u, 81921u, 163840u, 163841u,
                     262143u, 262144u, 524287u, 524288u, 2097169u}) {
        std::vector<uint16_t> a(n), b(n), c(n), rounded(n), packed(n);
        std::vector<float> x(n), y(n), z(n), sums(n), wide(n);
        for (size_t i = 0; i < n; ++i) {
            a[i] = static_cast<uint16_t>(i);
            b[i] = i < 65536 ? 0x8000 : static_cast<uint16_t>(i * 127 + 31);
            c[i] = i < 65536 ? 0x8000 : static_cast<uint16_t>(i * 433 + 83);
            uint32_t bits = static_cast<uint32_t>(i) * 0x9e3779b9u;
            x[i] = from_bits(i < 32 ? edges[i % 16] : bits);
            y[i] = from_bits(i < 16 ? 0x80000000 : i < 32 ? 0x7fc10000 : bits * 109u);
            z[i] = from_bits(i < 16 ? 0x80000000 : i < 32 ? 0xffc30000 : bits * 313u);
        }
        hm_rdma_reduce3_fp32(x.data(), y.data(), z.data(), sums.data(), n);
        hm_rdma_reduce3_to_bf16(x.data(), y.data(), z.data(), rounded.data(), n);
        hm_rdma_reduce3_bf16(a.data(), b.data(), c.data(), wide.data(), n);
        hm_rdma_reduce3_bf16_to_bf16(a.data(), b.data(), c.data(), packed.data(), n);
        for (size_t i = 0; i < n; ++i) {
            float f = ordered_add(ordered_add(x[i], y[i]), z[i]);
            float bf = ordered_add(ordered_add(hm_rdma_bf16_to_f32(a[i]),
                                               hm_rdma_bf16_to_f32(b[i])),
                                   hm_rdma_bf16_to_f32(c[i]));
            CHECK_EQ_INT(float_bits(sums[i]), float_bits(f));
            CHECK_EQ_INT(rounded[i], hm_rdma_f32_to_bf16_rne(f));
            CHECK_EQ_INT(float_bits(wide[i]), float_bits(bf));
            CHECK_EQ_INT(packed[i], hm_rdma_f32_to_bf16_rne(bf));
            if (i < 65536) {
                bool nan = (i & 0x7fff) > 0x7f80;
                CHECK_EQ_INT(packed[i], nan ? (i | 0x40) : i);
            }
            if (g_failures != failures_before) {
                std::fprintf(stderr, "reduction mismatch at %zu of %zu\n", i, n);
                return;
            }
        }
    }
}

void test_large_fp32_output() {
    // Exercise unaligned prefixes and tails on a working set above 128 MiB.
    constexpr size_t n = (32u << 20) / sizeof(float) + 7;
    std::vector<float> x(n), y(n), z(n), sums(n + 32, -1.0f);
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = uint32_t(i) * 0x9e3779b9u;
        x[i] = from_bits(bits);
        y[i] = from_bits(bits * 109u);
        z[i] = from_bits(bits * 313u);
    }
    float *out = sums.data() + 1;
    while (reinterpret_cast<uintptr_t>(out) % 64 != sizeof(float)) ++out;
    hm_rdma_reduce3_fp32(x.data(), y.data(), z.data(), out, n);
    CHECK(out[-1] == -1.0f && out[n] == -1.0f);
    for (size_t i = 0; i < n; ++i) {
        const float expected = ordered_add(ordered_add(x[i], y[i]), z[i]);
        CHECK_EQ_INT(float_bits(out[i]), float_bits(expected));
    }
}

void check_concurrent_reducers(size_t n) {
    std::vector<float> a(n, 1.0e20f), b(n, -1.0e20f), c(n, 1.5f);
    std::vector<float> sums(n);
    std::vector<uint16_t> rounded(n);
    for (int run = 0; run < 8; ++run) {
        c.assign(n, static_cast<float>(run) + 1.5f);
        std::thread other([&] {
            hm_rdma_reduce3_to_bf16(a.data(), b.data(), c.data(), rounded.data(), n);
        });
        hm_rdma_reduce3_fp32(a.data(), b.data(), c.data(), sums.data(), n);
        other.join();
        CHECK(sums == c);
        uint16_t ref = hm_rdma_f32_to_bf16_rne(c[0]);
        CHECK(std::all_of(rounded.begin(), rounded.end(), [ref](uint16_t v) { return v == ref; }));
    }
}

void test_concurrent_reducers() {
    for (size_t n : {65537u, 262145u, 131073u}) check_concurrent_reducers(n);
}

void test_wave32_sampling_and_auth() {
    std::vector<uint16_t> weights(96);
    for (size_t i = 0; i < weights.size(); ++i) {
        uint16_t exp = static_cast<uint16_t>(120 + (i % 7));
        uint16_t mant = static_cast<uint16_t>((i * 37) & 0x7f);
        uint16_t sign = static_cast<uint16_t>((i % 11) == 0 ? 0x8000 : 0);
        weights[i] = static_cast<uint16_t>(sign | (exp << 7) | mant);
    }
    weights[5] = 0x8001; // deliberate escape
    std::vector<uint8_t> packed(4096);
    uint64_t packed_bytes = 0;
    CHECK_EQ_INT(
        hm_rdma_bf16_wave32_pack(
            weights.data(), static_cast<uint32_t>(weights.size()), packed.data(),
            packed.size(), &packed_bytes),
        HM_TRANSPORT_OK);
    CHECK(packed_bytes < weights.size() * 2);
    std::vector<uint16_t> decoded(weights.size(), 0);
    CHECK_EQ_INT(
        hm_rdma_bf16_wave32_unpack(
            packed.data(), packed_bytes, decoded.data(), static_cast<uint32_t>(weights.size())),
        HM_TRANSPORT_OK);
    CHECK(decoded == weights);
    packed[packed_bytes - 1] ^= 0x01;
    CHECK(
        hm_rdma_bf16_wave32_unpack(
            packed.data(), packed_bytes, decoded.data(), static_cast<uint32_t>(weights.size())) !=
        HM_TRANSPORT_OK);

    uint8_t rec[HM_RDMA_SPEC_DRAFT_BYTES];
    hm_rdma_pack_spec_draft(1.25, 12345u, -3.5f, rec);
    double score = 0;
    uint32_t token = 0;
    float logz = 0;
    hm_rdma_unpack_spec_draft(rec, &score, &token, &logz);
    CHECK(score == 1.25);
    CHECK_EQ_INT(token, 12345u);
    CHECK(logz == -3.5f);
    uint8_t vrec[HM_RDMA_SPEC_VERIFY_BYTES];
    hm_rdma_pack_spec_verify(2.0f, -1.25f, vrec);
    float lz2 = 0, delta = 0;
    hm_rdma_unpack_spec_verify(vrec, &lz2, &delta);
    CHECK(lz2 == 2.0f);
    CHECK(delta == -1.25f);

    CHECK_EQ_INT(
        hm_rdma_validate_fabric_addrs("10.10.12.1", "10.10.12.2", 30), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_validate_fabric_addrs("10.10.12.1", "10.10.13.2", 30),
        HM_TRANSPORT_E_CONFINEMENT);
    CHECK_EQ_INT(
        hm_rdma_validate_fabric_addrs("8.8.8.1", "8.8.8.2", 30), HM_TRANSPORT_E_CONFINEMENT);
    CHECK_EQ_INT(
        hm_rdma_validate_fabric_addrs("127.0.12.1", "127.0.12.2", 30),
        HM_TRANSPORT_E_CONFINEMENT);
    CHECK_EQ_INT(
        hm_rdma_validate_fabric_addrs("10.10.12.0", "10.10.12.1", 30),
        HM_TRANSPORT_E_CONFINEMENT);
    CHECK_EQ_INT(
        hm_rdma_validate_fabric_addrs("10.10.12.1", "10.10.12.2", 24),
        HM_TRANSPORT_E_CONFINEMENT);

    // Hello serialization + authenticated transcript tamper detection.
    hm_rdma_hello_t h0, h1;
    std::memset(&h0, 0, sizeof(h0));
    std::memset(&h1, 0, sizeof(h1));
    h0.magic = HM_RDMA_HELLO_MAGIC;
    h0.version = HM_RDMA_HELLO_VERSION;
    h0.node_id = 0;
    h0.peer_id = 1;
    h0.link_index = 0;
    h0.qpn = 11;
    h0.psn = 22;
    h0.qps_per_peer = 4;
    h0.lane_qpn[0] = 11;
    h0.lane_qpn[1] = 12;
    h0.lane_qpn[2] = 13;
    h0.lane_qpn[3] = 14;
    h0.lane_psn[0] = 22;
    h0.lane_psn[1] = 23;
    h0.lane_psn[2] = 24;
    h0.lane_psn[3] = 25;
    h0.gid_index = 3;
    h0.gid_type = 2;
    h0.active_mtu = 5;
    h0.slots = 8;
    h0.max_payload_bytes = 20480;
    h0.max_inline_data = 96;
    h0.slot_stride = 20480;
    h0.credit_stride = 8;
    h0.rx_base = 4096;
    h0.credit_base = 8192;
    h0.rkey_credit = 33;
    h0.rkey_inline = 44;
    h0.inline_base = 12288;
    h0.gid[10] = 0xff;
    h0.gid[11] = 0xff;
    h0.gid[12] = 10;
    h0.gid[13] = 10;
    h0.gid[14] = 12;
    h0.gid[15] = 1;
    for (uint32_t s = 0; s < 8; ++s) {
        h0.rkey_rx_slot[s] = 100 + s;
    }
    std::snprintf(h0.dev_name, sizeof(h0.dev_name), "irdma0");
    std::snprintf(h0.netdev, sizeof(h0.netdev), "enp1s0f0");
    std::snprintf(h0.local_ip, sizeof(h0.local_ip), "10.10.12.1");
    std::snprintf(h0.peer_ip, sizeof(h0.peer_ip), "10.10.12.2");
    h0.key_id = 0x11223344u;
    for (uint32_t i = 0; i < HM_RDMA_NONCE_BYTES; ++i) {
        h0.nonce[i] = static_cast<uint8_t>(i);
    }
    h1 = h0;
    h1.node_id = 1;
    h1.peer_id = 0;
    uint8_t hbytes[HM_RDMA_HELLO_BYTES];
    CHECK_EQ_INT(hm_rdma_hello_encode(&h0, hbytes), HM_TRANSPORT_OK);
    hm_rdma_hello_t hdec;
    CHECK_EQ_INT(hm_rdma_hello_decode(hbytes, sizeof(hbytes), &hdec), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hdec.qpn, 11);
    CHECK_EQ_INT(hdec.qps_per_peer, 4);
    CHECK_EQ_INT(hdec.lane_qpn[3], 14);
    CHECK_EQ_INT(hdec.lane_psn[3], 25);
    CHECK_EQ_INT(hdec.rkey_rx_slot[7], 107);
    // V2.1 rejects unsupported lane counts and mismatched lane 0 identity.
    hm_rdma_hello_t bad_hello = hdec;
    bad_hello.qps_per_peer = 3;
    CHECK(
        hm_rdma_hello_encode(&bad_hello, hbytes) != HM_TRANSPORT_OK ||
        hm_rdma_hello_decode(hbytes, sizeof(hbytes), &hdec) != HM_TRANSPORT_OK);
    uint8_t key[HM_RDMA_KEY_BYTES];
    for (uint32_t i = 0; i < sizeof(key); ++i) {
        key[i] = static_cast<uint8_t>(i + 1);
    }
    uint8_t mac[HM_RDMA_MAC_BYTES];
    CHECK_EQ_INT(hm_rdma_hello_auth(key, &h0, &h1, mac), HM_TRANSPORT_OK);
    uint8_t mac_swapped[HM_RDMA_MAC_BYTES];
    CHECK_EQ_INT(hm_rdma_hello_auth(key, &h1, &h0, mac_swapped), HM_TRANSPORT_OK);
    CHECK(std::memcmp(mac, mac_swapped, HM_RDMA_MAC_BYTES) == 0);
    CHECK_EQ_INT(hm_rdma_hello_auth_verify(key, &h0, &h1, mac), HM_TRANSPORT_OK);
    hm_rdma_hello_t tampered = h1;
    tampered.qpn += 1;
    CHECK_EQ_INT(
        hm_rdma_hello_auth_verify(key, &h0, &tampered, mac), HM_TRANSPORT_E_AUTH);

    std::string key_path = make_temp_path("halomesh_key");
    CHECK(!key_path.empty());
    int kfd = open(key_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    CHECK(kfd >= 0);
    if (kfd >= 0) {
        CHECK(write_all_fd(kfd, key, sizeof(key)));
        close(kfd);
        CHECK_EQ_INT(chmod(key_path.c_str(), 0644), 0);
        uint8_t loaded[HM_RDMA_KEY_BYTES];
        CHECK_EQ_INT(hm_rdma_key_load(key_path.c_str(), loaded), HM_TRANSPORT_E_AUTH);
        CHECK_EQ_INT(chmod(key_path.c_str(), 0600), 0);
        CHECK_EQ_INT(hm_rdma_key_load(key_path.c_str(), loaded), HM_TRANSPORT_OK);
        CHECK(std::memcmp(loaded, key, sizeof(key)) == 0);
        hm_rdma_key_wipe(loaded);
        uint8_t zeros[HM_RDMA_KEY_BYTES] = {0};
        CHECK(std::memcmp(loaded, zeros, sizeof(loaded)) == 0);
        unlink(key_path.c_str());
    }

    hm_rdma_control_state_t cs;
    hm_rdma_control_init(&cs, HM_RDMA_CONTROL_STEPS);
    uint32_t cslot = 99;
    // step_id starts at 1 matching hm_step_batch_t.
    CHECK_EQ_INT(hm_rdma_control_next(&cs, 0, &cslot), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_control_next(&cs, 1, &cslot), HM_TRANSPORT_OK);
    CHECK_EQ_INT(cslot, 0);
    CHECK_EQ_INT(hm_rdma_control_next(&cs, 3, &cslot), HM_TRANSPORT_E_RDMA_PROTOCOL);
    CHECK_EQ_INT(hm_rdma_control_next(&cs, 2, &cslot), HM_TRANSPORT_OK);
    CHECK_EQ_INT(cslot, 1);
}

void test_cpu_affinity() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    CHECK_EQ_INT(sched_getaffinity(0, sizeof(allowed), &allowed), 0);
    uint32_t cpu = 0;
    bool found = false;
    for (uint32_t c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &allowed)) {
            cpu = c;
            found = true;
            break;
        }
    }
    CHECK(found);

    std::atomic<int> pin_status{-1};
    std::atomic<bool> pin_verified{false};
    std::thread pinned([&]() {
        pin_status.store(static_cast<int>(hm_rdma_pin_current_thread(cpu)));
        cpu_set_t got;
        CPU_ZERO(&got);
        if (sched_getaffinity(0, sizeof(got), &got) == 0 &&
            CPU_COUNT(&got) == 1 && CPU_ISSET(cpu, &got)) {
            pin_verified.store(true);
        }
    });
    pinned.join();
    CHECK_EQ_INT(pin_status.load(), HM_TRANSPORT_OK);
    CHECK(pin_verified.load());
    CHECK_EQ_INT(hm_rdma_pin_current_thread(CPU_SETSIZE + 10), HM_TRANSPORT_E_INVALID);

    auto clear_env = []() {
        unsetenv("HALOMESH_RDMA_CPU");
        unsetenv("HALOMESH_REDUCE_CPUS");
    };
    clear_env();
    char cpu_str[32];
    std::snprintf(cpu_str, sizeof(cpu_str), "%u", cpu);
    setenv("HALOMESH_RDMA_CPU", cpu_str, 1);
    std::atomic<int> env_status{-1};
    std::atomic<bool> env_verified{false};
    std::thread env_thread([&]() {
        env_status.store(static_cast<int>(hm_rdma_set_cpu_affinity()));
        cpu_set_t got;
        CPU_ZERO(&got);
        if (sched_getaffinity(0, sizeof(got), &got) == 0 &&
            CPU_COUNT(&got) == 1 && CPU_ISSET(cpu, &got)) {
            env_verified.store(true);
        }
    });
    env_thread.join();
    CHECK_EQ_INT(env_status.load(), HM_TRANSPORT_OK);
    CHECK(env_verified.load());

    unsetenv("HALOMESH_RDMA_CPU");
    setenv("HALOMESH_RDMA_CPU", "not-a-cpu", 1);
    CHECK_EQ_INT(hm_rdma_set_cpu_affinity(), HM_TRANSPORT_E_INVALID);
    setenv("HALOMESH_RDMA_CPU", "999999", 1);
    CHECK_EQ_INT(hm_rdma_set_cpu_affinity(), HM_TRANSPORT_E_INVALID);
    unsetenv("HALOMESH_RDMA_CPU");
    setenv("HALOMESH_RDMA_CPU", cpu_str, 1);
    setenv("HALOMESH_REDUCE_CPUS", "0,,1", 1);
    CHECK_EQ_INT(hm_rdma_set_cpu_affinity(), HM_TRANSPORT_E_INVALID);
    unsetenv("HALOMESH_RDMA_CPU");
    setenv("HALOMESH_REDUCE_CPUS", "0,1", 1);
    CHECK_EQ_INT(hm_rdma_set_cpu_affinity(), HM_TRANSPORT_OK);
    clear_env();
    CHECK_EQ_INT(hm_rdma_set_cpu_affinity(), HM_TRANSPORT_OK);
}

void test_engram_tier0_and_gather() {
    std::string path = make_temp_path("halomesh_tier0_fixture");
    CHECK(!path.empty());
    if (path.empty()) {
        return;
    }
    CHECK(create_engram_fixture(path, 64));
    hm_engram_tier0_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.layer_idx = 0;
    cfg.rank = 0;
    cfg.ngram_idx = 2;
    cfg.local_row_start = 0;
    cfg.row_count = 32;
    hm_engram_tier0_t *tier0 = nullptr;
    CHECK_EQ_INT(hm_engram_tier0_create(&cfg, &tier0), HM_TRANSPORT_OK);
    CHECK(tier0 != nullptr);
    if (tier0) {
        CHECK_EQ_INT(hm_engram_tier0_load(tier0, path.c_str(), 2000000000ULL), HM_TRANSPORT_OK);
        uint64_t row = 17;
        const uint8_t *peek = hm_engram_tier0_peek(tier0, row);
        CHECK(peek != nullptr);
        if (peek) {
            uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
            make_row_payload(row, expected);
            CHECK(std::memcmp(peek, expected, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        uint8_t out[HM_ENGRAM_ROW_SLOT_BYTES];
        int hit = -1;
        CHECK_EQ_INT(hm_engram_tier0_lookup(tier0, row, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 1);
        CHECK_EQ_INT(hm_engram_tier0_lookup(tier0, 40, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 0);
        CHECK(hm_engram_tier0_peek(tier0, 40) == nullptr);

        hm_engram_reader_t *reader = nullptr;
        CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 4, &reader), HM_TRANSPORT_OK);
        hm_engram_cache_config_t ccfg;
        std::memset(&ccfg, 0, sizeof(ccfg));
        ccfg.capacity_rows = 8;
        ccfg.layer_id = 1;
        hm_engram_cache_t *cache = nullptr;
        CHECK_EQ_INT(hm_engram_cache_create(&ccfg, &cache), HM_TRANSPORT_OK);
        if (reader && cache) {
            const uint64_t rows[HM_ENGRAM_COLS_PER_RANK] = {17, 40, 17, 41, 0, 31, 5, 60};
            hm_engram_row_t gathered[HM_ENGRAM_COLS_PER_RANK];
            CHECK_EQ_INT(
                hm_engram_gather_8col(
                    reader, tier0, cache, rows, 1, gathered, 1000000000ULL),
                HM_TRANSPORT_OK);
            for (uint32_t idx = 0; idx < HM_ENGRAM_COLS_PER_RANK; ++idx) {
                uint64_t r = rows[idx];
                uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
                make_row_payload(r, expected);
                CHECK_EQ_INT(gathered[idx].local_row, r);
                CHECK(std::memcmp(gathered[idx].payload, expected,
                                  HM_ENGRAM_ROW_SLOT_BYTES) == 0);
            }
        }
        hm_engram_reader_close(reader);
        hm_engram_cache_destroy(cache);
        hm_engram_tier0_destroy(tier0);
    }
    unlink(path.c_str());

    // Rotated ownership: Layer-1 4-gram rank 0 owns 2 columns.
    for (uint32_t col = 16; col < 24; ++col) {
        (void)col;
    }
    uint32_t r0_4g_cols = 0;
    for (uint32_t col = 16; col < 24; ++col) {
        if (hm_engram_column_owner(col) == 0) {
            ++r0_4g_cols;
        }
    }
    CHECK_EQ_INT(r0_4g_cols, 2);
    CHECK_EQ_INT(hm_engram_family_local_row_count(0, 0, 2), 32000802ULL);
}

void test_signal_schedule_mixed_tiles() {
    const uint32_t mixed[] = {1, 1, 1, 1, 1, 8, 1, 1};
    hm_rdma_sq_signal_state_t state;
    hm_rdma_signal_state_init(&state, HM_RDMA_SIGNAL_STRIDE);
    uint64_t posted = 0;
    uint32_t unsignaled = 0;
    uint32_t max_run = 0;
    std::vector<uint64_t> signaled;
    std::vector<uint64_t> chain_end;
    for (uint32_t n : mixed) {
        for (uint32_t i = 0; i < n; ++i) {
            ++posted;
            bool last = (i + 1 == n);
            if (hm_rdma_signal_next(&state, last ? 1 : 0)) {
                signaled.push_back(posted);
                unsignaled = 0;
            } else {
                ++unsignaled;
                max_run = std::max(max_run, unsignaled);
            }
            if (last) {
                chain_end.push_back(posted);
            }
        }
    }
    CHECK_EQ_INT(posted, 15);
    CHECK(max_run <= HM_RDMA_SIGNAL_STRIDE);
    for (uint64_t end : chain_end) {
        CHECK(std::find(signaled.begin(), signaled.end(), end) != signaled.end());
    }
    // Slot zero's first collective WR is signaled, so the ninth acquire can
    // retire slot zero instead of stalling forever.
    CHECK(!signaled.empty());
    if (!signaled.empty()) {
        CHECK_EQ_INT(signaled.front(), 1);
    }

    // Exhaustively vary tile counts across mixed chains, including 64 tiles.
    for (uint32_t w1 = 1; w1 <= 64; w1 += 3) {
        for (uint32_t w2 = 1; w2 <= 64; w2 += 5) {
            hm_rdma_signal_state_init(&state, HM_RDMA_SIGNAL_STRIDE);
            uint32_t run = 0;
            for (uint32_t chain = 0; chain < 10; ++chain) {
                uint32_t n = (chain & 1) ? w2 : w1;
                for (uint32_t i = 0; i < n; ++i) {
                    bool last = i + 1 == n;
                    bool sig = hm_rdma_signal_next(&state, last ? 1 : 0) != 0;
                    if (sig) {
                        CHECK(last || run <= HM_RDMA_SIGNAL_STRIDE);
                        run = 0;
                    } else {
                        ++run;
                        CHECK(run <= HM_RDMA_SIGNAL_STRIDE);
                    }
                    if (last) {
                        CHECK(sig);
                    }
                }
            }
        }
    }
}

void test_stripe_plan_and_delayed_bf16_phase() {
    // Deterministic 64-byte-aligned stripe partition.
    for (uint64_t n = 1; n <= 20000; ++n) {
        hm_rdma_stripe_plan_t sp;
        CHECK_EQ_INT(hm_rdma_stripe_plan(n, 4, &sp), HM_TRANSPORT_OK);
        CHECK_EQ_INT(sp.offset[0], 0);
        CHECK_EQ_INT(sp.offset[4], n);
        uint64_t sum = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            CHECK(sp.offset[i] <= sp.offset[i + 1]);
            CHECK_EQ_INT(sp.offset[i] % 64, 0);
            sum += sp.offset[i + 1] - sp.offset[i];
            if (n >= 256) {
                CHECK(sp.offset[i] < sp.offset[i + 1]);
                CHECK((sp.active_mask & (1u << i)) != 0);
            }
        }
        CHECK_EQ_INT(sum, n);
    }
    for (uint64_t n : {262144ULL, 1048576ULL, 83886080ULL}) {
        for (uint32_t lanes : {2u, 4u}) {
            hm_rdma_stripe_plan_t sp;
            CHECK_EQ_INT(hm_rdma_stripe_plan(n, lanes, &sp), HM_TRANSPORT_OK);
            CHECK_EQ_INT(sp.offset[0], 0);
            CHECK_EQ_INT(sp.offset[lanes], n);
            CHECK_EQ_INT(sp.active_mask, (1u << lanes) - 1u);
            uint64_t sum = 0;
            for (uint32_t i = 0; i < lanes; ++i) {
                sum += sp.offset[i + 1] - sp.offset[i];
            }
            CHECK_EQ_INT(sum, n);
        }
    }
    hm_rdma_stripe_plan_t bad;
    CHECK_EQ_INT(hm_rdma_stripe_plan(0, 4, &bad), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_stripe_plan(100, 3, &bad), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_stripe_plan(100, 4, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_stripe_eligible(262144, 4, 16, 262144), 0);
    CHECK_EQ_INT(hm_rdma_stripe_eligible(262144, 4, 17, 262144), 1);
    CHECK_EQ_INT(hm_rdma_stripe_eligible(262143, 4, 0, 262144), 0);

    // Packed BF16 output thirds abut, even when an early write lands at
    // a byte offset that would overlap the unread FP32 input in an RX pool.
    const uint64_t payload = 192;
    uint64_t bounds[4] = {0, 0, 0, 0};
    CHECK_EQ_INT(hm_rdma_shard_bounds(payload, bounds), HM_TRANSPORT_OK);
    for (uint32_t rank = 0; rank < 3; ++rank) {
        CHECK_EQ_INT(bounds[rank] / 2, rank * 32);
        CHECK_EQ_INT(bounds[rank + 1] / 2, (rank + 1) * 32);
    }

    // Delayed rank 2 across two 16-bit sequence wraps. Each rank/phase/seq
    // carries salted bytes; phase 2 from a fast peer is applied before rank 2
    // phase 1 and must not clobber unread phase-1 FP32 coordinates.
    hm_rdma_rx_state_t rx1;
    hm_rdma_rx_state_t rx2;
    hm_rdma_rx_init(&rx1, 8);
    hm_rdma_rx_init(&rx2, 8);
    uint8_t buf1[192];
    uint8_t buf2[192];
    uint8_t output[192];
    const uint64_t iterations = 131075;  // > 2 * 65536
    auto salt_byte = [](uint64_t seq, uint32_t rank, uint32_t phase, uint32_t i) {
        uint64_t x = seq * 0x9E3779B97F4A7C15ULL ^
                     static_cast<uint64_t>(rank) * 0xC2B2AE3D27D4EB4FULL ^
                     static_cast<uint64_t>(phase) * 0x165667B19E3779F9ULL ^ i;
        x ^= x >> 30;
        x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27;
        return static_cast<uint8_t>((x >> 24) & 0xffu);
    };
    uint64_t failures_before = static_cast<uint64_t>(g_failures);
    for (uint64_t s = 0; s < iterations; ++s) {
        uint8_t slot = static_cast<uint8_t>(s % 8);
        uint16_t seq16 = static_cast<uint16_t>(s & 0xffffu);
        hm_rdma_rx_begin_params_t p1 =
            make_rx_params(s, HM_RDMA_MODE_PREFILL_RS_BF16_AG, payload, 1, 0, 1);
        hm_rdma_rx_begin_params_t p2 =
            make_rx_params(s, HM_RDMA_MODE_PREFILL_RS_BF16_AG, payload, 1, 0, 2);
        if (hm_rdma_rx_begin(&rx1, &p1) != HM_TRANSPORT_OK ||
            hm_rdma_rx_begin(&rx2, &p2) != HM_TRANSPORT_OK) {
            ++g_failures;
            break;
        }
        std::memset(buf1, 0, sizeof(buf1));
        std::memset(buf2, 0, sizeof(buf2));
        std::memset(output, 0, sizeof(output));
        // Fast rank 1 phase 1.
        if (hm_rdma_rx_accept(
                &rx1, 0,
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, slot, 0, seq16), 64, 0,
                1) != HM_TRANSPORT_OK) {
            ++g_failures;
            break;
        }
        for (uint32_t i = 0; i < 64; ++i) {
            buf1[bounds[0] + i] = salt_byte(s, 1, 1, i);
        }
        // Fast rank 1 phase 2 arrives BEFORE delayed rank 2 phase 1.
        if (hm_rdma_rx_accept(
                &rx1, 0,
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, slot, 1, seq16), 32, 0,
                1) != HM_TRANSPORT_OK) {
            ++g_failures;
            break;
        }
        for (uint32_t i = 0; i < 32; ++i) {
            output[bounds[1] / 2 + i] = salt_byte(s, 1, 2, i);
        }
        // Rank 2 phase 1 + phase 2 after the deliberate delay.
        if (hm_rdma_rx_accept(
                &rx2, 0,
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, slot, 0, seq16), 64, 0,
                2) != HM_TRANSPORT_OK ||
            hm_rdma_rx_accept(
                &rx2, 0,
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, slot, 2, seq16), 32, 0,
                2) != HM_TRANSPORT_OK) {
            ++g_failures;
            break;
        }
        for (uint32_t i = 0; i < 64; ++i) {
            buf2[bounds[0] + i] = salt_byte(s, 2, 1, i);
        }
        for (uint32_t i = 0; i < 32; ++i) {
            output[bounds[2] / 2 + i] = salt_byte(s, 2, 2, i);
        }
        const hm_rdma_rx_slot_t &s1 = rx1.slot[s % 8];
        const hm_rdma_rx_slot_t &s2 = rx2.slot[s % 8];
        if (!s1.data_done || !s1.phase2_done || !s2.data_done || !s2.phase2_done) {
            ++g_failures;
            break;
        }
        for (uint32_t i = 0; i < 64; ++i) {
            if (buf1[bounds[0] + i] != salt_byte(s, 1, 1, i)) {
                ++g_failures;
                break;
            }
            if (buf2[bounds[0] + i] != salt_byte(s, 2, 1, i)) {
                ++g_failures;
                break;
            }
        }
        for (uint32_t i = 0; i < 32; ++i) {
            if (output[bounds[1] / 2 + i] != salt_byte(s, 1, 2, i) ||
                output[bounds[2] / 2 + i] != salt_byte(s, 2, 2, i)) {
                ++g_failures;
                break;
            }
        }
        // Untouched tails remain zero (phase 2 never aliases phase 1).
        if (buf1[64] || buf1[96] || buf1[191] || buf2[64] || buf2[127] ||
            buf2[160] || buf2[191] || output[0] || output[31] || output[96] || output[191]) {
            ++g_failures;
            break;
        }
        if (static_cast<uint64_t>(g_failures) != failures_before) {
            break;
        }
    }
    CHECK_EQ_INT(static_cast<uint64_t>(g_failures), failures_before);
    CHECK_EQ_INT(rx1.last_tag_seq, static_cast<int64_t>(iterations - 1));
    ++g_checks;
}

void test_bf16_output_modes() {
    for (uint32_t mode : {HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16,
                          HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16,
                          HM_RDMA_MODE_PREFILL_BF16_RS_AG}) {
        bool rs = mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG;
        for (uint32_t qps : {1u, 2u, 4u}) {
            for (uint32_t wire : {1024u, 1088u, 1100u, 20971520u}) {
                uint64_t bounds[4];
                CHECK_EQ_INT(hm_rdma_shard_bounds(wire, bounds), HM_TRANSPORT_OK);
                CHECK_EQ_INT(bounds[1] % 64, 0);
                CHECK_EQ_INT(bounds[2] % 64, 0);
                uint64_t total = 0;
                for (uint32_t rank = 0; rank < 3; ++rank) {
                    uint32_t owned = bounds[rank + 1] - bounds[rank];
                    uint64_t egress = 0;
                    for (uint32_t peer = 0; peer < 3; ++peer) {
                        if (peer == rank) continue;
                        uint32_t other = bounds[peer + 1] - bounds[peer];
                        hm_rdma_rx_state_t rx;
                        hm_rdma_rx_init(&rx, 8);
                        rx.last_tag_seq = 65534;
                        for (uint64_t seq : {65535u, 65536u}) {
                            auto p = make_rx_params(seq, mode, wire, 1, rank, peer, qps, 0,
                                                    nullptr, 256);
                            auto st = hm_rdma_rx_begin(&rx, &p);
                            CHECK_EQ_INT(st, HM_TRANSPORT_OK);
                            if (st != HM_TRANSPORT_OK) return;
                            CHECK_EQ_INT(rx.data_expected_bytes, rs ? owned : wire);
                            CHECK_EQ_INT(rx.phase2_expected_bytes, rs ? other : 0);
                            CHECK_EQ_INT(rx.data_lanes, qps);
                            CHECK_EQ_INT(rx.phase2_lanes, rs ? qps : 0);
                            if (seq == 65535) {
                                // Peer sends its result to us. Our DATA send is its shard size.
                                egress += rs ? other + owned : wire;
                                total += rx.data_expected_bytes + rx.phase2_expected_bytes;
                            }
                            uint8_t slot = seq % 8;
                            auto accept = [&](uint32_t lane, uint32_t op, uint32_t chunk,
                                              uint32_t len) {
                                return hm_rdma_rx_accept(&rx, lane,
                                    hm_rdma_tag_encode(op, slot, chunk, seq), len, rank, peer);
                            };
                            auto deliver = [&](uint32_t op, uint32_t owner, uint32_t len) {
                                hm_rdma_stripe_plan_t sp;
                                CHECK_EQ_INT(hm_rdma_stripe_plan(len, qps, &sp), HM_TRANSPORT_OK);
                                for (uint32_t l = qps; l-- > 0;) {
                                    uint32_t chunk = qps > 1 ? l : owner;
                                    uint32_t bytes = sp.offset[l + 1] - sp.offset[l];
                                    CHECK_EQ_INT(accept(l, op, chunk, bytes - 1),
                                                 HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                                    if (qps > 1) {
                                        CHECK_EQ_INT(accept(l ^ 1, op, chunk, bytes),
                                                     HM_TRANSPORT_E_RDMA_PROTOCOL);
                                    }
                                    CHECK_EQ_INT(accept(l, op, chunk, bytes), HM_TRANSPORT_OK);
                                    CHECK_EQ_INT(accept(l, op, chunk, bytes),
                                                 HM_TRANSPORT_E_RDMA_PROTOCOL);
                                }
                            };
                            if (rs) {
                                deliver(HM_RDMA_TAG_OP_PHASE2, peer, other);
                                CHECK_EQ_INT(rx.slot[slot].phase2_done, 1);
                            } else {
                                CHECK_EQ_INT(accept(0, HM_RDMA_TAG_OP_PHASE2, 0, wire),
                                             HM_TRANSPORT_E_RDMA_PROTOCOL);
                            }
                            deliver(HM_RDMA_TAG_OP_DATA, rs ? rank : 0, rs ? owned : wire);
                            CHECK_EQ_INT(rx.slot[slot].data_done, 1);
                        }
                    }
                    CHECK_EQ_INT(egress, rs ? wire + owned : 2 * wire);
                }
                CHECK_EQ_INT(total, rs ? 4 * wire : 6 * wire);
            }
        }
    }
    hm_rdma_rx_state_t rx;
    hm_rdma_rx_init(&rx, 8);
    // A 64-byte shard has one active lane even with four configured QPs.
    auto small = make_rx_params(0, HM_RDMA_MODE_PREFILL_BF16_RS_AG, 192, 1, 0, 1,
                                4, 0, nullptr, 0);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &small), HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.data_expected_mask, 8);
    CHECK_EQ_INT(rx.phase2_expected_mask, 8);
    for (uint8_t op : {HM_RDMA_TAG_OP_DATA, HM_RDMA_TAG_OP_PHASE2}) {
        CHECK_EQ_INT(hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(op, 0, 0, 0), 64, 0, 1),
                     HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
        CHECK_EQ_INT(hm_rdma_rx_accept(&rx, 3, hm_rdma_tag_encode(op, 0, 3, 0), 64, 0, 1),
                     HM_TRANSPORT_OK);
    }
    for (uint32_t bad : {128u, 193u}) {
        auto p = make_rx_params(0, HM_RDMA_MODE_PREFILL_BF16_RS_AG, bad, 1, 0, 1);
        CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_E_INVALID);
    }
}

uint16_t bf16_edge_bits(uint32_t i) {
    static constexpr uint16_t edges[] = {
        0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080,
        0x3f80, 0xbf80, 0x3f81, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7f81,
        0xff81, 0x7fc0, 0xffc1, 0x7fff, 0xffff, 0x0100, 0x7bff, 0x3380,
        0x0002, 0x8002, 0x0040, 0x8040, 0x3dcd, 0xbdcd, 0x7f00, 0xff00};
    return edges[i % (sizeof(edges) / sizeof(edges[0]))];
}

uint32_t fp32_edge_bits(uint32_t i) {
    static constexpr uint32_t edges[] = {
        0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff,
        0x807fffff, 0x00800000, 0x80800000, 0x3f800000, 0xbf800000,
        0x3f808000, 0xbf808000, 0x7f7fffff, 0xff7fffff, 0x7f800000,
        0xff800000, 0x7f800001, 0xff800001, 0x7fc00000, 0xffc18001,
        0x7fc5ffff, 0x3f818000, 0x00008000, 0x00008001, 0x00018000,
        0x80018000, 0x3dcccccd, 0x3f333333, 0x0c000000, 0x8c000000,
        0x00000002, 0x80000002};
    return edges[i % (sizeof(edges) / sizeof(edges[0]))];
}

void check_mode_equivalence_case(
    uint32_t payload, uint32_t input_dtype, uint32_t output_dtype) {
    const bool in_bf16 = input_dtype == HM_RDMA_DTYPE_BF16;
    const bool out_bf16 = output_dtype == HM_RDMA_DTYPE_BF16;
    const uint64_t wire_bytes = in_bf16 ? payload / 2 : payload;
    const uint64_t out_bytes = out_bf16 ? payload / 2 : payload;
    const size_t elems = payload / 4;
    std::vector<float> f0, f1, f2;
    std::vector<uint16_t> b0, b1, b2;
    if (in_bf16) {
        b0.resize(elems); b1.resize(elems); b2.resize(elems);
        for (size_t i = 0; i < elems; ++i) {
            b0[i] = bf16_edge_bits(static_cast<uint32_t>(i * 3 + 3));
            b1[i] = bf16_edge_bits(static_cast<uint32_t>(i * 3 + 17));
            b2[i] = bf16_edge_bits(static_cast<uint32_t>(i * 3 + 31));
        }
        if (elems >= 4) {
            b0[0] = 0x3dcd; b1[0] = 0x3dcd; b2[0] = 0x3f00;
            b0[1] = 0x7f81; b1[1] = 0x7fc1; b2[1] = 0x3f80;
            b0[2] = 0x8000; b1[2] = 0x0000; b2[2] = 0x8000;
            b0[3] = 0x0001; b1[3] = 0x007f; b2[3] = 0x0080;
        }
    } else {
        f0.resize(elems); f1.resize(elems); f2.resize(elems);
        for (size_t i = 0; i < elems; ++i) {
            f0[i] = from_bits(fp32_edge_bits(static_cast<uint32_t>(i * 3 + 1)));
            f1[i] = from_bits(fp32_edge_bits(static_cast<uint32_t>(i * 3 + 11)));
            f2[i] = from_bits(fp32_edge_bits(static_cast<uint32_t>(i * 3 + 23)));
        }
        if (elems >= 4) {
            f0[0] = 0.1f; f1[0] = 0.1f; f2[0] = 0.5f;
            f0[1] = from_bits(0x7f800001);
            f1[1] = from_bits(0x7fc12345);
            f2[1] = from_bits(0x3f800000);
            f0[2] = from_bits(0x80000000);
            f1[2] = from_bits(0x00000000);
            f2[2] = from_bits(0x80000000);
            f0[3] = from_bits(0x00000001);
            f1[3] = from_bits(0x007fffff);
            f2[3] = from_bits(0x00800000);
        }
    }
    std::vector<float> one_f;
    std::vector<uint16_t> one_b;
    if (out_bf16) one_b.resize(elems);
    else one_f.resize(elems);
    uint8_t *one_bytes = out_bf16
                             ? reinterpret_cast<uint8_t *>(one_b.data())
                             : reinterpret_cast<uint8_t *>(one_f.data());
    const uint32_t in_elem = in_bf16 ? 2u : 4u;
    const uint32_t out_elem = out_bf16 ? 2u : 4u;
    auto out_offset_for = [&](uint64_t in_off) -> uint64_t {
        return (in_off / in_elem) * out_elem;
    };
    auto reduce_at = [&](uint64_t in_off, uint64_t len, uint8_t *out_base) {
        uint8_t *dst = out_base + out_offset_for(in_off);
        if (in_bf16) {
            const uint16_t *a = b0.data() + in_off / 2;
            const uint16_t *b = b1.data() + in_off / 2;
            const uint16_t *c = b2.data() + in_off / 2;
            if (out_bf16) {
                hm_rdma_reduce3_bf16_to_bf16(
                    a, b, c, reinterpret_cast<uint16_t *>(dst), len / 2);
            } else {
                hm_rdma_reduce3_bf16(
                    a, b, c, reinterpret_cast<float *>(dst), len / 2);
            }
        } else {
            const float *a = f0.data() + in_off / 4;
            const float *b = f1.data() + in_off / 4;
            const float *c = f2.data() + in_off / 4;
            if (out_bf16) {
                hm_rdma_reduce3_to_bf16(
                    a, b, c, reinterpret_cast<uint16_t *>(dst), len / 4);
            } else {
                hm_rdma_reduce3_fp32(
                    a, b, c, reinterpret_cast<float *>(dst), len / 4);
            }
        }
    };
    reduce_at(0, wire_bytes, one_bytes);
    for (size_t i = 0; i < elems; ++i) {
        const float x = in_bf16 ? hm_rdma_bf16_to_f32(b0[i]) : f0[i];
        const float y = in_bf16 ? hm_rdma_bf16_to_f32(b1[i]) : f1[i];
        const float z = in_bf16 ? hm_rdma_bf16_to_f32(b2[i]) : f2[i];
        const float expect = ordered_add(ordered_add(x, y), z);
        if (out_bf16) {
            CHECK_EQ_INT(one_b[i], hm_rdma_f32_to_bf16_rne(expect));
        } else {
            CHECK_EQ_INT(float_bits(one_f[i]), float_bits(expect));
        }
    }

    // Two-round ownership reduction must be byte-identical to one-round.
    uint32_t two_mode = 0;
    uint32_t divisor = 1;
    if (!in_bf16 && !out_bf16) {
        two_mode = HM_RDMA_MODE_TWO_ROUND_FP32;
    } else if (!in_bf16 && out_bf16) {
        two_mode = HM_RDMA_MODE_PREFILL_RS_BF16_AG;
        divisor = 2;
    } else if (in_bf16 && out_bf16) {
        two_mode = HM_RDMA_MODE_PREFILL_BF16_RS_AG;
    }
    if (two_mode != 0) {
        uint64_t bounds[4] = {0, 0, 0, 0};
        hm_transport_status_t bst = hm_rdma_shard_bounds(wire_bytes, bounds);
        CHECK_EQ_INT(bst, HM_TRANSPORT_OK);
        bool shards_nonempty = bst == HM_TRANSPORT_OK;
        for (uint32_t r = 0; r < 3 && shards_nonempty; ++r) {
            if (bounds[r + 1] == bounds[r]) shards_nonempty = false;
        }
        if (shards_nonempty) {
            std::vector<uint8_t> two(out_bytes, 0);
            for (uint32_t rank = 0; rank < 3; ++rank) {
                const uint64_t own_start = bounds[rank];
                const uint64_t own_len = bounds[rank + 1] - own_start;
                CHECK_EQ_INT(own_start % divisor, 0);
                CHECK_EQ_INT(own_len % divisor, 0);
                reduce_at(own_start, own_len, two.data());
            }
            CHECK(std::memcmp(one_bytes, two.data(), out_bytes) == 0);
            if (std::memcmp(one_bytes, two.data(), out_bytes) != 0) {
                for (uint64_t i = 0; i < out_bytes; ++i) {
                    if (one_bytes[i] != two.data()[i]) {
                        std::fprintf(stderr,
                                     "mode equivalence mismatch payload=%u in=%u out=%u byte=%llu\n",
                                     payload, input_dtype, output_dtype,
                                     static_cast<unsigned long long>(i));
                        break;
                    }
                }
            }
        }
    }

    // Reducing 64-byte-aligned chunks in reverse order is byte-identical.
    hm_rdma_chunk_plan_t plan;
    CHECK_EQ_INT(hm_rdma_plan_chunks(wire_bytes, 8, 4, &plan), HM_TRANSPORT_OK);
    std::vector<uint8_t> chunked(out_bytes, 0);
    for (uint32_t k = 0; k < plan.count; ++k) {
        const uint32_t c = plan.count - 1 - k;
        CHECK_EQ_INT(plan.offset[c] % in_elem, 0);
        CHECK_EQ_INT(plan.length[c] % in_elem, 0);
        reduce_at(plan.offset[c], plan.length[c], chunked.data());
    }
    CHECK(std::memcmp(one_bytes, chunked.data(), out_bytes) == 0);
}

void test_mode_equivalence_edge_cases() {
    const uint32_t payloads[] = {192, 384, 436, 1024, 20480, 122880};
    for (uint32_t payload : payloads) {
        check_mode_equivalence_case(payload, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_FP32);
        check_mode_equivalence_case(payload, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16);
        check_mode_equivalence_case(payload, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16);
        check_mode_equivalence_case(payload, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_FP32);
    }
}

void test_chunk_plan_and_crossover_helpers() {
    const uint64_t lengths[] = {1, 2, 63, 64, 65, 127, 128, 129, 192,
                                193, 256, 1000, 3424, 6848, 20480, 122880};
    for (uint64_t length : lengths) {
        const uint64_t blocks = (length + 63) / 64;
        for (uint32_t max_chunks : {1u, 2u, 3u, 4u, 8u, 16u, 64u}) {
            for (uint32_t lanes : {1u, 2u, 3u, 4u}) {
                hm_rdma_chunk_plan_t plan;
                CHECK_EQ_INT(hm_rdma_plan_chunks(length, max_chunks, lanes, &plan),
                             HM_TRANSPORT_OK);
                const uint32_t want = static_cast<uint32_t>(
                    std::min<uint64_t>(max_chunks, blocks));
                CHECK_EQ_INT(plan.count, want);
                if (plan.count != want) continue;
                CHECK_EQ_INT(plan.offset[0], 0);
                CHECK_EQ_INT(plan.offset[plan.count], length);
                uint64_t cursor = 0;
                for (uint32_t c = 0; c < plan.count; ++c) {
                    CHECK_EQ_INT(plan.lane[c], c % lanes);
                    CHECK_EQ_INT(plan.offset[c], cursor);
                    if (c > 0) CHECK_EQ_INT(plan.offset[c] % 64, 0);
                    CHECK(plan.length[c] > 0);
                    CHECK_EQ_INT(plan.offset[c] + plan.length[c], plan.offset[c + 1]);
                    cursor += plan.length[c];
                }
                CHECK_EQ_INT(cursor, length);
            }
        }
    }
    hm_rdma_chunk_plan_t bad{};
    CHECK_EQ_INT(hm_rdma_plan_chunks(0, 4, 2, &bad), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_chunks(64, 0, 2, &bad), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_chunks(64, 65, 2, &bad), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_chunks(64, 4, 0, &bad), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_chunks(64, 4, 5, &bad), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_chunks(64, 4, 2, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_chunks(UINT64_MAX - 62, 4, 2, &bad),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_plan_chunks(static_cast<uint64_t>(UINT32_MAX) + 1, 1, 1, &bad),
                 HM_TRANSPORT_E_CAPACITY);

    uint64_t egress = 0;
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(20480, HM_RDMA_MODE_ONE_ROUND_FP32, 0, &egress),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(egress, 40960);
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(
                     20480, HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16, 2, &egress),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(egress, 40960);
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(
                     20480, HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16, 1, &egress),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(egress, 20480);
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(20480, HM_RDMA_MODE_ONE_ROUND_BF16, 0, &egress),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(egress, 20480);
    for (uint32_t rank = 0; rank < 3; ++rank) {
        for (uint32_t mode : {HM_RDMA_MODE_TWO_ROUND_FP32,
                              HM_RDMA_MODE_PREFILL_RS_BF16_AG,
                              HM_RDMA_MODE_PREFILL_BF16_RS_AG}) {
            uint64_t divisor = mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;
            uint64_t wire = mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG ? 10240 : 20480;
            uint64_t b[4];
            CHECK_EQ_INT(hm_rdma_shard_bounds(wire, b), HM_TRANSPORT_OK);
            uint64_t own = b[rank + 1] - b[rank];
            uint64_t expect = (wire - own) + 2 * (own / divisor);
            CHECK_EQ_INT(hm_rdma_mode_egress_bytes(20480, mode, rank, &egress),
                         HM_TRANSPORT_OK);
            CHECK_EQ_INT(egress, expect);
        }
    }
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(0, HM_RDMA_MODE_ONE_ROUND_FP32, 0, &egress),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(6, HM_RDMA_MODE_ONE_ROUND_FP32, 0, &egress),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(20480, HM_RDMA_MODE_ONE_ROUND_FP32, 3, &egress),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(20480, HM_RDMA_MODE_ENGRAM_GATHER, 0, &egress),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_mode_egress_bytes(20480, HM_RDMA_MODE_ONE_ROUND_FP32, 0, nullptr),
                 HM_TRANSPORT_E_INVALID);

    uint64_t saving = 1;
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     20480, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 20480);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     20480, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 6826);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     20480, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_FP32, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 13653);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     20480, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_FP32, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 0);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     192, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 192);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     256, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 0);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     260, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 86);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     122880, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, &saving),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(saving, 40960);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     20480, 7, HM_RDMA_DTYPE_FP32, &saving),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_two_round_saving_bytes(
                     20480, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_FP32, nullptr),
                 HM_TRANSPORT_E_INVALID);

    uint32_t mode = 0;
    const uint64_t cost = HM_RDMA_CROSSOVER_COST_BYTES_DEFAULT;
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     43008, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     43012, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_PREFILL_RS_BF16_AG);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     129024, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     129028, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_PREFILL_BF16_RS_AG);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     64512, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_FP32, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_ONE_ROUND_FP32);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     64516, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_FP32, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_TWO_ROUND_FP32);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     192, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, 0, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_PREFILL_RS_BF16_AG);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     128, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, 0, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     256, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, 0, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     260, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, 0, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_PREFILL_BF16_RS_AG);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     20480, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_FP32, 0, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_ONE_ROUND_BF16);
    // Dtype-aware byte cost: the same logical payload bytes pick different
    // modes, independently of runtime element-count sync thresholds.
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     65536, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_PREFILL_RS_BF16_AG);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     65536, HM_RDMA_DTYPE_BF16, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_OK);
    CHECK_EQ_INT(mode, HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     20480, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, cost, nullptr),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     0, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_select_mode_for_dtype(
                     22, HM_RDMA_DTYPE_FP32, HM_RDMA_DTYPE_BF16, cost, &mode),
                 HM_TRANSPORT_E_INVALID);
}

void test_chunk_ready_rx_out_of_order() {
    struct ChunkCase {
        uint32_t mode;
        uint32_t payload;
    };
    const ChunkCase cases[] = {
        {HM_RDMA_MODE_TWO_ROUND_FP32, 192},
        {HM_RDMA_MODE_TWO_ROUND_FP32, 436},
        {HM_RDMA_MODE_TWO_ROUND_FP32, 20480},
        {HM_RDMA_MODE_PREFILL_RS_BF16_AG, 192},
        {HM_RDMA_MODE_PREFILL_RS_BF16_AG, 436},
        {HM_RDMA_MODE_PREFILL_RS_BF16_AG, 20480},
        {HM_RDMA_MODE_PREFILL_BF16_RS_AG, 260},
        {HM_RDMA_MODE_PREFILL_BF16_RS_AG, 384},
        {HM_RDMA_MODE_PREFILL_BF16_RS_AG, 436},
        {HM_RDMA_MODE_PREFILL_BF16_RS_AG, 122880},
    };
    for (const auto &tc : cases) {
        const uint64_t wire =
            tc.mode == HM_RDMA_MODE_PREFILL_BF16_RS_AG ? tc.payload / 2 : tc.payload;
        const uint32_t divisor =
            tc.mode == HM_RDMA_MODE_PREFILL_RS_BF16_AG ? 2 : 1;
        uint64_t bounds[4] = {0, 0, 0, 0};
        CHECK_EQ_INT(hm_rdma_shard_bounds(wire, bounds), HM_TRANSPORT_OK);
        for (uint32_t qps : {1u, 2u, 4u}) {
            for (uint32_t max_chunks : {1u, 2u, 3u, 4u, 8u, 16u}) {
                for (uint32_t local = 0; local < 3; ++local) {
                    for (uint32_t peer = 0; peer < 3; ++peer) {
                        if (local == peer) continue;
                        const uint64_t l1 = bounds[local + 1] - bounds[local];
                        const uint64_t l2 =
                            (bounds[peer + 1] - bounds[peer]) / divisor;
                        hm_rdma_chunk_plan_t p1, p2;
                        CHECK_EQ_INT(hm_rdma_plan_chunks(l1, max_chunks, qps, &p1),
                                     HM_TRANSPORT_OK);
                        CHECK_EQ_INT(hm_rdma_plan_chunks(l2, max_chunks, qps, &p2),
                                     HM_TRANSPORT_OK);
                        const uint64_t mask1 = p1.count == 64
                                                   ? ~0ULL
                                                   : ((1ULL << p1.count) - 1ULL);
                        const uint64_t mask2 = p2.count == 64
                                                   ? ~0ULL
                                                   : ((1ULL << p2.count) - 1ULL);
                        hm_rdma_rx_state_t rx;
                        hm_rdma_rx_init(&rx, 8);
                        for (uint32_t pass = 0; pass < 2; ++pass) {
                            const uint64_t seq = pass;
                            const uint8_t slot = static_cast<uint8_t>(seq % 8);
                            auto params = make_rx_params(
                                seq, tc.mode, wire, 1, local, peer, qps, 0,
                                nullptr, UINT64_MAX);
                            CHECK_EQ_INT(
                                hm_rdma_rx_begin_chunked(&rx, &params, max_chunks),
                                HM_TRANSPORT_OK);
                            CHECK_EQ_INT(rx.data_lanes, qps);
                            CHECK_EQ_INT(rx.phase2_lanes, qps);
                            CHECK_EQ_INT(rx.data_expected_mask, mask1);
                            CHECK_EQ_INT(rx.phase2_expected_mask, mask2);
                            CHECK_EQ_INT(rx.data_expected_bytes, l1);
                            CHECK_EQ_INT(rx.phase2_expected_bytes, l2);
                            for (uint32_t c = 0; c < p1.count; ++c) {
                                CHECK_EQ_INT(rx.data_chunk_len[c], p1.length[c]);
                            }
                            for (uint32_t c = 0; c < p2.count; ++c) {
                                CHECK_EQ_INT(rx.phase2_chunk_len[c], p2.length[c]);
                            }
                            auto accept = [&](uint8_t op, uint32_t chunk,
                                              uint32_t lane, uint32_t len) {
                                return hm_rdma_rx_accept(
                                    &rx, lane,
                                    hm_rdma_tag_encode(
                                        op, slot, static_cast<uint8_t>(chunk),
                                        static_cast<uint16_t>(seq & 0xffffu)),
                                    len, local, peer);
                            };
                            auto order_index = [&](uint32_t i, uint32_t count) -> uint32_t {
                                if (pass == 0) return count - 1 - i;
                                return (i & 1u) == 0 ? i / 2 : count - 1 - i / 2;
                            };
                            uint32_t p2_done_count = 0;
                            uint32_t p2_bytes = 0;
                            uint32_t d_done_count = 0;
                            uint32_t d_bytes = 0;
                            auto accept_p2 = [&](uint32_t idx) {
                                const uint32_t c = order_index(idx, p2.count);
                                const uint32_t lane = p2.lane[c];
                                const uint32_t len = p2.length[c];
                                if (idx == 0) {
                                    CHECK_EQ_INT(
                                        accept(HM_RDMA_TAG_OP_PHASE2, c, lane, len + 1),
                                        HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                                    if (qps > 1) {
                                        CHECK_EQ_INT(
                                            accept(HM_RDMA_TAG_OP_PHASE2, c,
                                                   (lane + 1) % qps, len),
                                            HM_TRANSPORT_E_RDMA_PROTOCOL);
                                    }
                                }
                                CHECK_EQ_INT(
                                    accept(HM_RDMA_TAG_OP_PHASE2, c, lane, len),
                                    HM_TRANSPORT_OK);
                                CHECK_EQ_INT(
                                    accept(HM_RDMA_TAG_OP_PHASE2, c, lane, len),
                                    HM_TRANSPORT_E_RDMA_PROTOCOL);
                                ++p2_done_count;
                                p2_bytes += len;
                                const hm_rdma_rx_slot_t &s = rx.slot[slot];
                                CHECK((s.phase2_mask & (1ULL << c)) != 0);
                                CHECK_EQ_INT(s.phase2_bytes, p2_bytes);
                                CHECK_EQ_INT(
                                    s.phase2_done, p2_done_count == p2.count ? 1 : 0);
                            };
                            auto accept_data = [&](uint32_t idx) {
                                const uint32_t c = order_index(idx, p1.count);
                                const uint32_t lane = p1.lane[c];
                                const uint32_t len = p1.length[c];
                                if (idx == 0) {
                                    CHECK_EQ_INT(
                                        accept(HM_RDMA_TAG_OP_DATA, c, lane, len + 1),
                                        HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
                                    if (qps > 1) {
                                        CHECK_EQ_INT(
                                            accept(HM_RDMA_TAG_OP_DATA, c,
                                                   (lane + 1) % qps, len),
                                            HM_TRANSPORT_E_RDMA_PROTOCOL);
                                    }
                                }
                                CHECK_EQ_INT(
                                    accept(HM_RDMA_TAG_OP_DATA, c, lane, len),
                                    HM_TRANSPORT_OK);
                                CHECK_EQ_INT(
                                    accept(HM_RDMA_TAG_OP_DATA, c, lane, len),
                                    HM_TRANSPORT_E_RDMA_PROTOCOL);
                                ++d_done_count;
                                d_bytes += len;
                                const hm_rdma_rx_slot_t &s = rx.slot[slot];
                                CHECK((s.data_mask & (1ULL << c)) != 0);
                                CHECK_EQ_INT(s.data_bytes, d_bytes);
                                CHECK_EQ_INT(s.data_done, d_done_count == p1.count ? 1 : 0);
                            };
                            uint32_t p2_i = 0;
                            uint32_t d_i = 0;
                            auto accept_p2_until = [&](uint32_t target) {
                                while (p2_i < target) accept_p2(p2_i++);
                            };
                            auto accept_data_until = [&](uint32_t target) {
                                while (d_i < target) accept_data(d_i++);
                            };
                            if (pass == 0) {
                                accept_p2_until(p2.count);
                                accept_data_until(p1.count);
                            } else {
                                accept_data_until(p1.count / 2);
                                accept_p2_until(p2.count);
                                accept_data_until(p1.count);
                            }
                            const hm_rdma_rx_slot_t &s = rx.slot[slot];
                            CHECK_EQ_INT(s.data_mask, mask1);
                            CHECK_EQ_INT(s.phase2_mask, mask2);
                            CHECK_EQ_INT(s.data_bytes, l1);
                            CHECK_EQ_INT(s.phase2_bytes, l2);
                            CHECK_EQ_INT(s.data_done, 1);
                            CHECK_EQ_INT(s.phase2_done, 1);
                        }
                    }
                }
            }
        }
    }

    // 16-bit sequence wrap and early next-sequence chunk validation.
    const uint32_t wrap_payload = 20480;
    const uint32_t wrap_qps = 4;
    const uint32_t wrap_chunks = 8;
    uint64_t wb[4] = {0, 0, 0, 0};
    CHECK_EQ_INT(hm_rdma_shard_bounds(wrap_payload, wb), HM_TRANSPORT_OK);
    const uint32_t local = 0;
    const uint32_t peer = 1;
    const uint64_t l1 = wb[local + 1] - wb[local];
    const uint64_t l2 = wb[peer + 1] - wb[peer];
    hm_rdma_chunk_plan_t p1, p2;
    CHECK_EQ_INT(hm_rdma_plan_chunks(l1, wrap_chunks, wrap_qps, &p1), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_rdma_plan_chunks(l2, wrap_chunks, wrap_qps, &p2), HM_TRANSPORT_OK);
    {
        hm_rdma_rx_state_t rx;
        hm_rdma_rx_init(&rx, 8);
        rx.last_tag_seq = 65534;
        rx.expected_seq = 65534;
        auto params = make_rx_params(
            65535, HM_RDMA_MODE_TWO_ROUND_FP32, wrap_payload, 1, local, peer,
            wrap_qps, 0, nullptr, UINT64_MAX);
        CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &params, wrap_chunks),
                     HM_TRANSPORT_OK);
        for (uint32_t i = p2.count; i-- > 0;) {
            CHECK_EQ_INT(
                hm_rdma_rx_accept(
                    &rx, p2.lane[i],
                    hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, 7,
                                       static_cast<uint8_t>(i), 65535),
                    p2.length[i], local, peer),
                HM_TRANSPORT_OK);
        }
        for (uint32_t i = p1.count; i-- > 0;) {
            CHECK_EQ_INT(
                hm_rdma_rx_accept(
                    &rx, p1.lane[i],
                    hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 7,
                                       static_cast<uint8_t>(i), 65535),
                    p1.length[i], local, peer),
                HM_TRANSPORT_OK);
        }
        CHECK_EQ_INT(rx.slot[7].data_done, 1);
        CHECK_EQ_INT(rx.slot[7].phase2_done, 1);
        // Sequence 65536 wraps the 16-bit tag to 0 and the ring slot to 0.
        for (uint32_t i = p1.count; i-- > 0;) {
            CHECK_EQ_INT(
                hm_rdma_rx_accept(
                    &rx, p1.lane[i],
                    hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0,
                                       static_cast<uint8_t>(i), 0),
                    p1.length[i], local, peer),
                HM_TRANSPORT_OK);
        }
        auto next = make_rx_params(
            65536, HM_RDMA_MODE_TWO_ROUND_FP32, wrap_payload, 1, local, peer,
            wrap_qps, 0, nullptr, UINT64_MAX);
        CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &next, wrap_chunks),
                     HM_TRANSPORT_OK);
        CHECK_EQ_INT(rx.slot[0].data_done, 1);
        CHECK_EQ_INT(rx.slot[0].data_bytes, l1);
        for (uint32_t i = p2.count; i-- > 0;) {
            CHECK_EQ_INT(
                hm_rdma_rx_accept(
                    &rx, p2.lane[i],
                    hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, 0,
                                       static_cast<uint8_t>(i), 0),
                    p2.length[i], local, peer),
                HM_TRANSPORT_OK);
        }
        CHECK_EQ_INT(rx.slot[0].phase2_done, 1);
        CHECK_EQ_INT(rx.slot[0].phase2_bytes, l2);
    }
    {
        // Early next-sequence chunk with wrong length is rejected on begin.
        hm_rdma_rx_state_t rx;
        hm_rdma_rx_init(&rx, 8);
        auto p0 = make_rx_params(
            0, HM_RDMA_MODE_TWO_ROUND_FP32, wrap_payload, 1, local, peer,
            wrap_qps, 0, nullptr, UINT64_MAX);
        CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &p0, wrap_chunks),
                     HM_TRANSPORT_OK);
        CHECK_EQ_INT(
            hm_rdma_rx_accept(
                &rx, p1.lane[0],
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0),
                p1.length[0], local, peer),
            HM_TRANSPORT_OK);
        CHECK_EQ_INT(
            hm_rdma_rx_accept(
                &rx, p1.lane[0],
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 0, 1),
                p1.length[0] + 1, local, peer),
            HM_TRANSPORT_OK);
        auto p1p = make_rx_params(
            1, HM_RDMA_MODE_TWO_ROUND_FP32, wrap_payload, 1, local, peer,
            wrap_qps, 0, nullptr, UINT64_MAX);
        CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &p1p, wrap_chunks),
                     HM_TRANSPORT_E_RDMA_TAG_MISMATCH);
        CHECK_EQ_INT(rx.slot[1].data_done, 0);
    }
    {
        // Early next-sequence chunk on the wrong lane is rejected on begin.
        hm_rdma_rx_state_t rx;
        hm_rdma_rx_init(&rx, 8);
        auto p0 = make_rx_params(
            0, HM_RDMA_MODE_TWO_ROUND_FP32, wrap_payload, 1, local, peer,
            wrap_qps, 0, nullptr, UINT64_MAX);
        CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &p0, wrap_chunks),
                     HM_TRANSPORT_OK);
        CHECK_EQ_INT(
            hm_rdma_rx_accept(
                &rx, p1.lane[0],
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0),
                p1.length[0], local, peer),
            HM_TRANSPORT_OK);
        const uint32_t wrong_lane = (p1.lane[1] + 1) % wrap_qps;
        CHECK_EQ_INT(
            hm_rdma_rx_accept(
                &rx, wrong_lane,
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 1, 1),
                p1.length[1], local, peer),
            HM_TRANSPORT_OK);
        auto p1p = make_rx_params(
            1, HM_RDMA_MODE_TWO_ROUND_FP32, wrap_payload, 1, local, peer,
            wrap_qps, 0, nullptr, UINT64_MAX);
        CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &p1p, wrap_chunks),
                     HM_TRANSPORT_E_RDMA_PROTOCOL);
        CHECK_EQ_INT(rx.slot[1].data_done, 0);
    }

    // Validation and legacy compatibility.
    hm_rdma_rx_state_t rx;
    hm_rdma_rx_init(&rx, 8);
    auto bad = make_rx_params(
        0, HM_RDMA_MODE_TWO_ROUND_FP32, 20480, 1, 0, 1, 4, 0, nullptr,
        UINT64_MAX);
    CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &bad, 65), HM_TRANSPORT_E_INVALID);
    bad.mode = HM_RDMA_MODE_ONE_ROUND_FP32;
    CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &bad, 4), HM_TRANSPORT_E_INVALID);
    bad.mode = HM_RDMA_MODE_ENGRAM_GATHER;
    CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &bad, 4), HM_TRANSPORT_E_INVALID);
    hm_rdma_rx_init(&rx, 8);
    auto legacy = make_rx_params(0, HM_RDMA_MODE_TWO_ROUND_FP32, 20480, 1, 0, 1, 4);
    CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &legacy, 0), HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.data_expected_mask, 1ULL << 0);
    CHECK_EQ_INT(rx.data_chunk_len[0], 6848);
    CHECK_EQ_INT(rx.phase2_expected_mask, 1ULL << 1);
    CHECK_EQ_INT(rx.phase2_chunk_len[1], 6848);
    hm_rdma_rx_init(&rx, 8);
    auto odd = make_rx_params(0, HM_RDMA_MODE_PREFILL_RS_BF16_AG, 1023, 1, 0, 1, 2);
    CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &odd, 4), HM_TRANSPORT_E_INVALID);
    hm_rdma_rx_init(&rx, 8);
    auto misaligned = make_rx_params(0, HM_RDMA_MODE_PREFILL_RS_BF16_AG, 1022, 1, 0, 1, 2);
    CHECK_EQ_INT(hm_rdma_rx_begin_chunked(&rx, &misaligned, 4), HM_TRANSPORT_E_INVALID);
}

void test_inline_mailbox_wrap() {
    hm_rdma_inline_state_t state;
    hm_rdma_inline_init(&state, HM_RDMA_INLINE_MAX_BYTES);
    uint8_t mailbox[2][HM_RDMA_INLINE_MAX_BYTES];
    std::memset(mailbox, 0, sizeof(mailbox));
    auto fill = [&](uint64_t seq, uint32_t len) {
        uint32_t mb = static_cast<uint32_t>(seq & 1u);
        for (uint32_t i = 0; i < len; ++i) {
            mailbox[mb][i] = static_cast<uint8_t>((seq * 131 + i * 17 + 3) & 0xff);
        }
    };
    auto check = [&](uint64_t seq, uint32_t len) {
        uint32_t mb = static_cast<uint32_t>(seq & 1u);
        for (uint32_t i = 0; i < len; ++i) {
            CHECK(mailbox[mb][i] ==
                  static_cast<uint8_t>((seq * 131 + i * 17 + 3) & 0xff));
        }
    };
    const uint64_t iterations = 131080;
    for (uint64_t s = 0; s < iterations; ++s) {
        if (s >= 2) {
            uint32_t prev = static_cast<uint32_t>((s - 2) & 0xffffu);
            uint32_t prev_len = static_cast<uint32_t>(1 + ((s - 2) % 96));
            CHECK_EQ_INT(hm_rdma_inline_ready(&state, s - 2, prev_len), 1);
            check(s - 2, prev_len);
            CHECK_EQ_INT(hm_rdma_inline_consume(&state, s - 2), HM_TRANSPORT_OK);
            (void)prev;
        }
        uint32_t len = static_cast<uint32_t>(1 + (s % 96));
        fill(s, len);
        uint32_t tag = hm_rdma_tag_encode(
            HM_RDMA_TAG_OP_INLINE, 0, 0, static_cast<uint16_t>(s & 0xffffu));
        CHECK_EQ_INT(hm_rdma_inline_accept(&state, tag, len), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hm_rdma_inline_ready(&state, s, len), 1);
        check(s, len);
        if (s >= 1) {
            uint32_t prev_len = static_cast<uint32_t>(1 + ((s - 1) % 96));
            CHECK_EQ_INT(hm_rdma_inline_ready(&state, s - 1, prev_len), 1);
            check(s - 1, prev_len);
        }
    }
    CHECK_EQ_INT(hm_rdma_inline_consume(&state, iterations - 2), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_rdma_inline_consume(&state, iterations - 1), HM_TRANSPORT_OK);

    // Window restriction: a third in-flight message cannot overwrite mailbox 0.
    hm_rdma_inline_init(&state, HM_RDMA_INLINE_MAX_BYTES);
    CHECK_EQ_INT(
        hm_rdma_inline_accept(
            &state, hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 0, 0, 0), 12),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_inline_accept(
            &state, hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 0, 0, 1), 12),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_inline_accept(
            &state, hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 0, 0, 2), 12),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
    CHECK_EQ_INT(hm_rdma_inline_consume(&state, 0), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_inline_accept(
            &state, hm_rdma_tag_encode(HM_RDMA_TAG_OP_INLINE, 0, 0, 2), 12),
        HM_TRANSPORT_OK);
}

void test_early_next_sequence_validation() {
    hm_rdma_rx_state_t rx;
    hm_rdma_rx_init(&rx, 8);
    hm_rdma_rx_begin_params_t p =
        make_rx_params(0, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    // Early next-sequence DATA is buffered, then validated against the plan.
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 0, 1), 64, 0, 1),
        HM_TRANSPORT_OK);
    p = make_rx_params(1, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.slot[1].data_done, 1);
    CHECK_EQ_INT(rx.slot[1].data_bytes, 64);

    // Wrong early length is rejected once the plan is published.
    hm_rdma_rx_init(&rx, 8);
    p = make_rx_params(0, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 0, 1), 60, 0, 1),
        HM_TRANSPORT_OK);
    p = make_rx_params(1, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_E_RDMA_TAG_MISMATCH);

    // Early next-sequence DATA for two-round with the wrong owner is rejected.
    hm_rdma_rx_init(&rx, 8);
    p = make_rx_params(0, HM_RDMA_MODE_TWO_ROUND_FP32, 192, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 2, 1), 64, 0, 1),
        HM_TRANSPORT_OK);
    p = make_rx_params(1, HM_RDMA_MODE_TWO_ROUND_FP32, 192, 1, 0, 1);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_E_RDMA_TAG_MISMATCH);

    // Early next-sequence PHASE2 is never valid before its phase 1.
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_PHASE2, 1, 1, 1), 64, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);

    // Striped early chunk length is checked against the 64B-aligned plan.
    hm_rdma_rx_init(&rx, 8);
    p = make_rx_params(
        0, HM_RDMA_MODE_ONE_ROUND_FP32, 256, 1, 0, 1, 4, 0, nullptr, 256);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 1, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 1, 1), 60, 0, 1),
        HM_TRANSPORT_OK);
    p = make_rx_params(
        1, HM_RDMA_MODE_ONE_ROUND_FP32, 256, 1, 0, 1, 4, 0, nullptr, 256);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_E_RDMA_TAG_MISMATCH);

    // Cross-QP overtake: seq=1 lane 0 arrives before lagging seq=0 lanes 1..3
    // complete (e.g., 4-QP striped collective followed by 1-QP small collective).
    hm_rdma_rx_init(&rx, 8);
    p = make_rx_params(
        0, HM_RDMA_MODE_ONE_ROUND_FP32, 256, 1, 0, 1, 4, 0, nullptr, 256);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    // Peer finishes seq=0 and posts small unstriped seq=1 on lane 0, which overtakes lane 1..3.
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 1, 0, 1), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 1, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 1, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 2, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 2, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(&rx, 3, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 3, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.slot[0].data_done, 1);
    p = make_rx_params(
        1, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1, 4, 0, nullptr, 256);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.slot[1].data_done, 1);
    CHECK_EQ_INT(rx.slot[1].data_bytes, 64);

    // Same cross-QP overtake across the 16-bit sequence wrap (65535 -> 65536).
    hm_rdma_rx_init(&rx, 8);
    rx.last_tag_seq = 65534;
    rx.expected_seq = 65534;
    p = make_rx_params(
        65535, HM_RDMA_MODE_ONE_ROUND_FP32, 256, 1, 0, 1, 4, 0, nullptr, 256);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(
            &rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 7, 0, 65535), 64, 0, 1),
        HM_TRANSPORT_OK);
    CHECK_EQ_INT(
        hm_rdma_rx_accept(
            &rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 0, 0, 0), 64, 0, 1),
        HM_TRANSPORT_OK);
    for (uint32_t lane = 1; lane < 4; ++lane) {
        CHECK_EQ_INT(
            hm_rdma_rx_accept(
                &rx, lane,
                hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 7, static_cast<uint8_t>(lane), 65535),
                64, 0, 1),
            HM_TRANSPORT_OK);
    }
    CHECK_EQ_INT(rx.slot[7].data_done, 1);
    p = make_rx_params(
        65536, HM_RDMA_MODE_ONE_ROUND_FP32, 64, 1, 0, 1, 4, 0, nullptr, 256);
    CHECK_EQ_INT(hm_rdma_rx_begin(&rx, &p), HM_TRANSPORT_OK);
    CHECK_EQ_INT(rx.slot[0].data_done, 1);
    // Stale seq=65534 (0xfffe) must still be rejected.
    CHECK_EQ_INT(
        hm_rdma_rx_accept(
            &rx, 0, hm_rdma_tag_encode(HM_RDMA_TAG_OP_DATA, 6, 0, 65534), 64, 0, 1),
        HM_TRANSPORT_E_RDMA_PROTOCOL);
}

void test_tier0_publication_and_interrupted_load() {
    std::string path = make_temp_path("halomesh_tier0_ready");
    CHECK(!path.empty());
    if (path.empty()) {
        return;
    }
    const uint64_t rows = 15400;
    CHECK(create_engram_fixture(path, rows));
    hm_engram_tier0_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.layer_idx = 0;
    cfg.rank = 0;
    cfg.ngram_idx = 2;
    cfg.local_row_start = 0;
    cfg.row_count = rows;
    hm_engram_tier0_t *tier0 = nullptr;
    CHECK_EQ_INT(hm_engram_tier0_create(&cfg, &tier0), HM_TRANSPORT_OK);
    if (tier0) {
        uint8_t out[HM_ENGRAM_ROW_SLOT_BYTES];
        int hit = -1;
        // Unloaded handle never hits.
        CHECK(hm_engram_tier0_peek(tier0, 0) == nullptr);
        CHECK_EQ_INT(hm_engram_tier0_lookup(tier0, 0, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 0);
        // Interrupted load (1 ns deadline spanning two io chunks) leaves no hit.
        hm_transport_status_t st = hm_engram_tier0_load(tier0, path.c_str(), 1);
        CHECK_EQ_INT(st, HM_TRANSPORT_E_TIMEOUT);
        hit = -1;
        CHECK(hm_engram_tier0_peek(tier0, 0) == nullptr);
        CHECK_EQ_INT(hm_engram_tier0_lookup(tier0, 0, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 0);
        // Full load publishes the immutable handle.
        CHECK_EQ_INT(
            hm_engram_tier0_load(tier0, path.c_str(), 2000000000ULL), HM_TRANSPORT_OK);
        const uint8_t *peek = hm_engram_tier0_peek(tier0, 100);
        CHECK(peek != nullptr);
        if (peek) {
            uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
            make_row_payload(100, expected);
            CHECK(std::memcmp(peek, expected, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        CHECK_EQ_INT(hm_engram_tier0_lookup(tier0, 100, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 1);
        // Failed reload invalidates the previous handle.
        CHECK_EQ_INT(
            hm_engram_tier0_load(tier0, "/var/tmp/does-not-exist-halomesh-tier0", 1000),
            HM_TRANSPORT_E_IO);
        hit = -1;
        CHECK(hm_engram_tier0_peek(tier0, 100) == nullptr);
        CHECK_EQ_INT(hm_engram_tier0_lookup(tier0, 100, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 0);
        // A partial/corrupt file also fails closed and stays unpublished.
        int bad_fd = open(path.c_str(), O_RDWR);
        CHECK(bad_fd >= 0);
        if (bad_fd >= 0) {
            uint8_t pad = 0xff;
            CHECK(pwrite(bad_fd, &pad, 1, HM_ENGRAM_BLOCK_BYTES +
                                             HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES) == 1);
            close(bad_fd);
        }
        CHECK(hm_engram_tier0_load(tier0, path.c_str(), 2000000000ULL) != HM_TRANSPORT_OK);
        hit = -1;
        CHECK(hm_engram_tier0_peek(tier0, 100) == nullptr);
        CHECK_EQ_INT(hm_engram_tier0_lookup(tier0, 100, out, &hit), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hit, 0);
        hm_engram_tier0_destroy(tier0);
    }
    unlink(path.c_str());
}

void test_ghost_o1_churn_and_canonical_columns() {
    // Canonical global column order matches ops/shard_model.py rotated ownership.
    const uint32_t rank0_cols[] = {1, 4, 7, 8, 11, 14, 18, 21};
    const uint32_t rank1_cols[] = {2, 5, 9, 12, 15, 16, 19, 22};
    const uint32_t rank2_cols[] = {0, 3, 6, 10, 13, 17, 20, 23};
    const uint32_t *expected[3] = {rank0_cols, rank1_cols, rank2_cols};
    for (uint32_t rank = 0; rank < 3; ++rank) {
        for (uint32_t i = 0; i < HM_ENGRAM_COLS_PER_RANK; ++i) {
            uint32_t col = hm_engram_global_column(rank, i);
            CHECK_EQ_INT(col, expected[rank][i]);
            CHECK_EQ_INT(hm_engram_column_owner(col), rank);
            CHECK_EQ_INT(hm_engram_column_local_index(col), i);
        }
        CHECK_EQ_INT(hm_engram_global_column(rank, 8), UINT32_MAX);
    }
    CHECK_EQ_INT(hm_engram_column_local_index(HM_ENGRAM_COLS), UINT32_MAX);
    CHECK_EQ_INT(hm_engram_global_column(3, 0), UINT32_MAX);

    // Ghost cache insertion/deletion stays O(1) over many churn cycles.
    hm_engram_cache_config_t cfg;
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.capacity_rows = 20000;
    cfg.small_rows = 10000;
    cfg.ghost_rows = 20000;
    hm_engram_cache_t *cache = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(&cfg, &cache), HM_TRANSPORT_OK);
    if (cache) {
        uint8_t payload[HM_ENGRAM_ROW_SLOT_BYTES];
        for (uint64_t row = 1; row <= 30000; ++row) {
            make_cache_payload(row, payload);
            CHECK_EQ_INT(hm_engram_cache_put(cache, row, payload), HM_TRANSPORT_OK);
        }
        hm_engram_cache_stats_t stats;
        CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
        CHECK(stats.rows <= cfg.capacity_rows);
        CHECK(stats.ghost_rows <= cfg.ghost_rows);
        CHECK(stats.ghost_rows > 0);
        // Re-inserting an evicted ghost row is a ghost hit and goes to main.
        uint64_t ghost_row = 1;
        make_cache_payload(ghost_row, payload);
        uint64_t before = stats.ghost_hits;
        CHECK_EQ_INT(hm_engram_cache_put(cache, ghost_row, payload), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
        CHECK_EQ_INT(stats.ghost_hits, before + 1);
        CHECK(stats.rows <= cfg.capacity_rows);
        hm_engram_cache_destroy(cache);
    }
}

void test_pool_allocator() {
    struct Pools {
        size_t calls = 0, frees = 0, fail_at = 0;
        void *last = nullptr;
    };
    auto allocate = [](size_t bytes, void *ctx) -> void * {
        auto &p = *static_cast<Pools *>(ctx);
        CHECK_EQ_INT(bytes, 2 * 8192);
        // Dirty the previous pool after startup zeroing to exercise teardown.
        if (p.last) std::memset(p.last, 0xa5, bytes);
        if (++p.calls == p.fail_at) return nullptr;
        if (posix_memalign(&p.last, 4096, bytes) != 0) return nullptr;
        std::memset(p.last, 0x5a, bytes);
        return p.last;
    };
    auto release = [](void *ptr, size_t bytes, void *ctx) {
        auto &p = *static_cast<Pools *>(ctx);
        ++p.frees;
        CHECK_EQ_INT(bytes, 2 * 8192);
        CHECK_EQ_INT(reinterpret_cast<uintptr_t>(ptr) % 4096, 0);
        auto *b = static_cast<uint8_t *>(ptr);
        CHECK(std::all_of(b, b + bytes, [](uint8_t x) { return x == 0; }));
        std::free(ptr);
    };
    hm_rdma_config_t cfg;
    CHECK_EQ_INT(hm_rdma_config_default(&cfg, 0), HM_TRANSPORT_OK);
    cfg.links[0].peer_id = 1;
    cfg.links[1].peer_id = 2;
    cfg.max_payload_bytes = 4100;
    cfg.slots = 2;
    std::strcpy(cfg.key_path, "hm_test_key_XXXXXX");
    int fd = mkstemp(cfg.key_path);
    CHECK(fd >= 0);
    if (fd < 0) return;
    CHECK_EQ_INT(ftruncate(fd, HM_RDMA_KEY_BYTES), 0);
    close(fd);
    hm_rdma_engine_t *engine = nullptr;
    CHECK_EQ_INT(hm_rdma_engine_create_with_alloc(&cfg, allocate, nullptr, nullptr, &engine),
                 HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_engine_create_with_alloc(&cfg, nullptr, release, nullptr, &engine),
                 HM_TRANSPORT_E_INVALID);
    for (size_t fail = 1; fail <= 5; ++fail) {
        Pools p;
        p.fail_at = fail;
        // Empty device names stop startup before touching any RDMA hardware.
        CHECK_EQ_INT(hm_rdma_engine_create_with_alloc(&cfg, allocate, release, &p, &engine),
                     fail == 5 ? HM_TRANSPORT_E_INVALID : HM_TRANSPORT_E_RDMA_INIT);
        CHECK(engine == nullptr);
        CHECK_EQ_INT(p.calls, std::min<size_t>(fail, 4));
        CHECK_EQ_INT(p.frees, fail - 1);
    }
    CHECK_EQ_INT(unlink(cfg.key_path), 0);
}

void test_fail_fast_errors() {
    hm_rdma_config_t cfg;
    CHECK_EQ_INT(hm_rdma_config_default(nullptr, 0), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_config_default(&cfg, 3), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_config_default(&cfg, 0), HM_TRANSPORT_OK);
    CHECK_EQ_INT(cfg.slots, 8);
    CHECK_EQ_INT(cfg.one_round_threshold_bytes, HM_RDMA_DEFAULT_THRESHOLD_BYTES);
    const char *saved_threshold = std::getenv("HM_RDMA_TWO_ROUND_THRESHOLD");
    std::string saved_threshold_value = saved_threshold ? saved_threshold : "";
    setenv("HM_RDMA_TWO_ROUND_THRESHOLD", "131072", 1);
    CHECK_EQ_INT(hm_rdma_config_default(&cfg, 0), HM_TRANSPORT_OK);
    CHECK_EQ_INT(cfg.one_round_threshold_bytes, 131072);
    setenv("HM_RDMA_TWO_ROUND_THRESHOLD", "0", 1);
    CHECK_EQ_INT(hm_rdma_config_default(&cfg, 0), HM_TRANSPORT_E_INVALID);
    setenv("HM_RDMA_TWO_ROUND_THRESHOLD", "4096x", 1);
    CHECK_EQ_INT(hm_rdma_config_default(&cfg, 0), HM_TRANSPORT_E_INVALID);
    if (saved_threshold) {
        setenv("HM_RDMA_TWO_ROUND_THRESHOLD", saved_threshold_value.c_str(), 1);
    } else {
        unsetenv("HM_RDMA_TWO_ROUND_THRESHOLD");
    }
    CHECK_EQ_INT(hm_rdma_config_default(&cfg, 0), HM_TRANSPORT_OK);
    CHECK_EQ_INT(cfg.link_count, HM_RDMA_WORLD_SIZE - 1);
    CHECK_EQ_INT(cfg.links[0].port_num, 1);
    CHECK_EQ_INT(HM_RDMA_TOS, 96);

    hm_rdma_engine_t *engine = nullptr;
    CHECK_EQ_INT(hm_rdma_engine_create(nullptr, &engine), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_engine_health(nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_engine_acquire(nullptr, 20480, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_rdma_engine_allreduce(nullptr, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(
        hm_rdma_engine_connect(nullptr, nullptr, 2),
        HM_TRANSPORT_E_INVALID);
    hm_rdma_local_info_t info;
    CHECK_EQ_INT(hm_rdma_engine_local_info(nullptr, &info), HM_TRANSPORT_E_INVALID);
    hm_engram_reader_t *reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(nullptr, 4, &reader), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_engram_reader_open("/dev/null", 0, &reader), HM_TRANSPORT_E_INVALID);
    hm_engram_cache_t *cache = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(nullptr, &cache), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_engram_hash_state_push(nullptr, 0, 1, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(HM_TRANSPORT_OK, 0);
    CHECK(HM_TRANSPORT_E_RDMA_QP != HM_TRANSPORT_E_RDMA_TIMEOUT);
    CHECK_EQ_INT(hm_engram_tier0_create(nullptr, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_engram_tier0_lookup(nullptr, 0, nullptr, nullptr), HM_TRANSPORT_E_INVALID);
    CHECK_EQ_INT(hm_engram_gather_8col(nullptr, nullptr, nullptr, nullptr, 1, nullptr, 0),
                 HM_TRANSPORT_E_INVALID);
}

void test_engram_qd_env() {
    std::string path = make_temp_path("halomesh_qd_fixture");
    CHECK(!path.empty());
    if (path.empty()) return;
    CHECK(create_engram_fixture(path, 32));
    const char *previous = getenv("HALOMESH_ENGRAM_QD");
    std::string saved = previous != nullptr ? previous : "";
    bool had_previous = previous != nullptr;
    auto restore = [&]() {
        if (had_previous) {
            setenv("HALOMESH_ENGRAM_QD", saved.c_str(), 1);
        } else {
            unsetenv("HALOMESH_ENGRAM_QD");
        }
    };
    for (uint32_t requested : {1u, 32u, 64u, 128u, 129u}) {
        const std::string value = std::to_string(requested);
        setenv("HALOMESH_ENGRAM_QD", value.c_str(), 1);
        hm_engram_reader_t *reader = nullptr;
        CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 4, &reader), HM_TRANSPORT_OK);
        if (reader) {
            const uint32_t expected =
                requested < 16u ? 16u : requested > 128u ? 128u : requested;
            CHECK_EQ_INT(reader->queue_depth, expected);
            CHECK_EQ_INT(reader->staging_capacity, expected);
            CHECK(reader->blocks_scratch.capacity() >= expected);
            CHECK(reader->staging_bytes <= size_t(128u) * HM_ENGRAM_BLOCK_BYTES);
            hm_engram_reader_close(reader);
        }
    }
    // Caller staging_slots larger than queue_depth must also win.
    setenv("HALOMESH_ENGRAM_QD", "32", 1);
    {
        hm_engram_reader_t *reader = nullptr;
        CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 80, &reader), HM_TRANSPORT_OK);
        if (reader) {
            CHECK_EQ_INT(reader->queue_depth, 32);
            CHECK_EQ_INT(reader->staging_capacity, 80);
            CHECK(reader->blocks_scratch.capacity() >= 80);
            hm_engram_reader_close(reader);
        }
    }
    // Fix the staging_slots=16 + QD=64 case: batch capacity must reach 64.
    setenv("HALOMESH_ENGRAM_QD", "64", 1);
    {
        hm_engram_reader_t *reader = nullptr;
        CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 16, &reader), HM_TRANSPORT_OK);
        if (reader) {
            CHECK_EQ_INT(reader->staging_capacity, 64);
            CHECK(reader->blocks_scratch.capacity() >= 64);
            CHECK(reader->ring.sq_entries >= 64u);
            hm_engram_reader_close(reader);
        }
    }
    setenv("HALOMESH_ENGRAM_QD", "bogus", 1);
    hm_engram_reader_t *reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 4, &reader), HM_TRANSPORT_E_INVALID);
    restore();
    unlink(path.c_str());
}

struct ProgressiveCallbackState {
    std::vector<uint32_t> seen;
    int cancel_after = -1;
};

int progressive_callback(uint32_t ready, void *ctx) {
    auto *state = static_cast<ProgressiveCallbackState *>(ctx);
    state->seen.push_back(ready);
    if (state->cancel_after >= 0 &&
        static_cast<int>(state->seen.size()) >= state->cancel_after) {
        return 1;
    }
    return 0;
}

void test_engram_progressive_gather() {
    test_engram_qd_env();
    std::string path = make_temp_path("halomesh_prog_fixture");
    CHECK(!path.empty());
    if (path.empty()) return;
    constexpr uint64_t fixture_rows = 4096;
    CHECK(create_engram_fixture(path, fixture_rows));

    hm_engram_reader_t *full_reader = nullptr;
    hm_engram_reader_t *prog_reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 16, &full_reader), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 16, &prog_reader), HM_TRANSPORT_OK);
    if (full_reader && prog_reader) {
        for (uint32_t token_count : {1u, 6u, 255u, 256u, 257u, 1988u, 3975u}) {
            const size_t row_count = size_t(token_count) * HM_ENGRAM_COLS_PER_RANK;
            std::vector<uint64_t> rows(row_count);
            for (size_t i = 0; i < row_count; ++i) {
                // A 1024-entry cycle repeats rows and their blocks across chunks.
                rows[i] = ((i % 1024u) * 3u) % 3072u;
            }
            std::vector<hm_engram_row_t> out_full(row_count);
            std::vector<hm_engram_row_t> out_prog(row_count);
            const unsigned full_start =
                __atomic_load_n(full_reader->ring.sq_tail, __ATOMIC_ACQUIRE);
            CHECK_EQ_INT(
                hm_engram_gather_8col(
                    full_reader, nullptr, nullptr, rows.data(), token_count,
                    out_full.data(), 2000000000ULL),
                HM_TRANSPORT_OK);
            const unsigned full_reads =
                __atomic_load_n(full_reader->ring.sq_tail, __ATOMIC_ACQUIRE) - full_start;

            uint32_t ready = 0xdeadbeefu;
            ProgressiveCallbackState cb;
            const unsigned prog_start =
                __atomic_load_n(prog_reader->ring.sq_tail, __ATOMIC_ACQUIRE);
            CHECK_EQ_INT(
                hm_engram_gather_8col_progressive(
                    prog_reader, nullptr, nullptr, rows.data(), token_count, 256u,
                    out_prog.data(), 2000000000ULL, &ready, progressive_callback, &cb,
                    nullptr),
                HM_TRANSPORT_OK);
            const unsigned prog_reads =
                __atomic_load_n(prog_reader->ring.sq_tail, __ATOMIC_ACQUIRE) - prog_start;
            CHECK_EQ_INT(prog_reads, full_reads);
            CHECK_EQ_INT(ready, token_count);
            const uint32_t chunks = (token_count + 255u) / 256u;
            CHECK_EQ_INT(cb.seen.size(), chunks);
            for (uint32_t k = 0; k < chunks; ++k) {
                const uint64_t expect64 = uint64_t(k + 1u) * 256u;
                const uint32_t expect =
                    expect64 >= token_count ? token_count : static_cast<uint32_t>(expect64);
                CHECK_EQ_INT(cb.seen[k], expect);
            }
            for (size_t i = 0; i < row_count; ++i) {
                CHECK_EQ_INT(out_prog[i].local_row, out_full[i].local_row);
                CHECK(std::memcmp(out_prog[i].payload, out_full[i].payload,
                                  HM_ENGRAM_ROW_SLOT_BYTES) == 0);
            }
        }
    }
    hm_engram_reader_close(full_reader);
    hm_engram_reader_close(prog_reader);

    // Hot/cold mix with Tier-0 + Tier-1 must match full gather exactly.
    hm_engram_reader_t *mix_reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 16, &mix_reader), HM_TRANSPORT_OK);
    hm_engram_tier0_config_t t0cfg{};
    t0cfg.row_count = 256;
    hm_engram_tier0_t *tier0 = nullptr;
    CHECK_EQ_INT(hm_engram_tier0_create(&t0cfg, &tier0), HM_TRANSPORT_OK);
    if (tier0) {
        CHECK_EQ_INT(hm_engram_tier0_load(tier0, path.c_str(), 2000000000ULL), HM_TRANSPORT_OK);
    }
    hm_engram_cache_config_t ccfg{};
    ccfg.capacity_rows = 2048;
    ccfg.small_rows = 1024;
    hm_engram_cache_t *cache_full = nullptr;
    hm_engram_cache_t *cache_prog = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(&ccfg, &cache_full), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_cache_create(&ccfg, &cache_prog), HM_TRANSPORT_OK);
    if (mix_reader && tier0 && cache_full && cache_prog) {
        constexpr uint32_t tokens = 257;
        const size_t row_count = size_t(tokens) * HM_ENGRAM_COLS_PER_RANK;
        std::vector<uint64_t> rows(row_count);
        for (size_t i = 0; i < row_count; ++i) {
            rows[i] = (i * 29u + 3u) % 900u;
        }
        std::vector<hm_engram_row_t> out_full(row_count), out_prog(row_count);
        CHECK_EQ_INT(
            hm_engram_gather_8col(
                mix_reader, tier0, cache_full, rows.data(), tokens, out_full.data(),
                2000000000ULL),
            HM_TRANSPORT_OK);
        uint32_t ready = 0;
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive(
                mix_reader, tier0, cache_prog, rows.data(), tokens, 64u,
                out_prog.data(), 2000000000ULL, &ready, nullptr, nullptr, nullptr),
            HM_TRANSPORT_OK);
        CHECK_EQ_INT(ready, tokens);
        hm_engram_cache_stats_t sf{}, sp{};
        CHECK_EQ_INT(hm_engram_cache_stats(cache_full, &sf), HM_TRANSPORT_OK);
        CHECK_EQ_INT(hm_engram_cache_stats(cache_prog, &sp), HM_TRANSPORT_OK);
        CHECK_EQ_INT(sp.inserts, sf.inserts);
        CHECK_EQ_INT(sp.hits, sf.hits);
        CHECK_EQ_INT(sp.misses, sf.misses);
        for (size_t i = 0; i < row_count; ++i) {
            CHECK_EQ_INT(out_prog[i].local_row, out_full[i].local_row);
            CHECK(std::memcmp(out_prog[i].payload, out_full[i].payload,
                              HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
    }
    hm_engram_cache_destroy(cache_full);
    hm_engram_cache_destroy(cache_prog);
    hm_engram_tier0_destroy(tier0);
    hm_engram_reader_close(mix_reader);
    unlink(path.c_str());

    // Pad corruption must fail closed and never publish partial rows/cache.
    std::string corrupt_path = make_temp_path("halomesh_prog_corrupt");
    CHECK(create_engram_fixture(corrupt_path, 64));
    hm_engram_reader_t *corrupt_reader = nullptr;
    CHECK_EQ_INT(
        hm_engram_reader_open(corrupt_path.c_str(), 4, &corrupt_reader), HM_TRANSPORT_OK);
    hm_engram_cache_t *corrupt_cache = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(&ccfg, &corrupt_cache), HM_TRANSPORT_OK);
    if (corrupt_reader && corrupt_cache) {
        int fd = open(corrupt_path.c_str(), O_WRONLY);
        CHECK(fd >= 0);
        if (fd >= 0) {
            uint8_t bad = 1;
            CHECK(pwrite(fd, &bad, 1, 4 * HM_ENGRAM_BLOCK_BYTES - 1) == 1);
            close(fd);
        }
        std::vector<uint64_t> rows(16u * HM_ENGRAM_COLS_PER_RANK);
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = i < 64u ? (i % 8u) : (45u + (i % 8u));
        }
        std::vector<hm_engram_row_t> out(rows.size());
        uint32_t ready = 0;
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive(
                corrupt_reader, nullptr, corrupt_cache, rows.data(), 16u, 8u,
                out.data(), 2000000000ULL, &ready, nullptr, nullptr, nullptr),
            HM_TRANSPORT_E_BAD_LAYOUT);
        CHECK(ready < 16u);
        hm_engram_cache_stats_t stats{};
        CHECK_EQ_INT(hm_engram_cache_stats(corrupt_cache, &stats), HM_TRANSPORT_OK);
        CHECK_EQ_INT(stats.inserts, 0);
        // Poisoned reader must fail explicitly on reuse.
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive(
                corrupt_reader, nullptr, corrupt_cache, rows.data(), 16u, 8u,
                out.data(), 2000000000ULL, &ready, nullptr, nullptr, nullptr),
            HM_TRANSPORT_E_FATAL);
    }
    hm_engram_reader_close(corrupt_reader);
    hm_engram_cache_destroy(corrupt_cache);
    unlink(corrupt_path.c_str());

    // Cancellation before I/O and after the first published chunk.
    std::string cancel_path = make_temp_path("halomesh_prog_cancel");
    CHECK(create_engram_fixture(cancel_path, 64));
    hm_engram_reader_t *cancel_reader = nullptr;
    CHECK_EQ_INT(
        hm_engram_reader_open(cancel_path.c_str(), 4, &cancel_reader), HM_TRANSPORT_OK);
    hm_engram_cache_t *cancel_cache = nullptr;
    CHECK_EQ_INT(hm_engram_cache_create(&ccfg, &cancel_cache), HM_TRANSPORT_OK);
    if (cancel_reader && cancel_cache) {
        std::vector<uint64_t> rows(32u * HM_ENGRAM_COLS_PER_RANK);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = i % 8u;
        std::vector<hm_engram_row_t> out(rows.size());
        uint32_t ready = 123;
        uint32_t cancel_flag = 1;
        const unsigned start =
            __atomic_load_n(cancel_reader->ring.sq_tail, __ATOMIC_ACQUIRE);
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive(
                cancel_reader, nullptr, cancel_cache, rows.data(), 32u, 8u,
                out.data(), 2000000000ULL, &ready, nullptr, nullptr, &cancel_flag),
            HM_TRANSPORT_E_CANCELLED);
        CHECK_EQ_INT(ready, 0u);
        CHECK_EQ_INT(__atomic_load_n(cancel_reader->ring.sq_tail, __ATOMIC_ACQUIRE) - start, 0u);
        ProgressiveCallbackState cb;
        cb.cancel_after = 1;
        ready = 123;
        cancel_flag = 0;
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive(
                cancel_reader, nullptr, cancel_cache, rows.data(), 32u, 8u,
                out.data(), 2000000000ULL, &ready, progressive_callback, &cb,
                &cancel_flag),
            HM_TRANSPORT_E_CANCELLED);
        CHECK_EQ_INT(ready, 8u);
        CHECK_EQ_INT(cb.seen.size(), 1u);
        hm_engram_cache_stats_t stats{};
        CHECK_EQ_INT(hm_engram_cache_stats(cancel_cache, &stats), HM_TRANSPORT_OK);
        CHECK_EQ_INT(stats.inserts, 0);
        // Cancellation must not poison the reader.
        ready = 0;
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive(
                cancel_reader, nullptr, cancel_cache, rows.data(), 32u, 8u,
                out.data(), 2000000000ULL, &ready, nullptr, nullptr, nullptr),
            HM_TRANSPORT_OK);
        CHECK_EQ_INT(ready, 32u);
    }
    hm_engram_reader_close(cancel_reader);
    hm_engram_cache_destroy(cancel_cache);
    unlink(cancel_path.c_str());

    // Expired deadline fails closed with E_TIMEOUT.
    std::string timeout_path = make_temp_path("halomesh_prog_timeout");
    CHECK(create_engram_fixture(timeout_path, 64));
    hm_engram_reader_t *timeout_reader = nullptr;
    CHECK_EQ_INT(
        hm_engram_reader_open(timeout_path.c_str(), 4, &timeout_reader), HM_TRANSPORT_OK);
    if (timeout_reader) {
        std::vector<uint64_t> rows(4u * HM_ENGRAM_COLS_PER_RANK, 32);
        std::vector<hm_engram_row_t> out(rows.size());
        uint32_t ready = 0;
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive(
                timeout_reader, nullptr, nullptr, rows.data(), 4u, 4u, out.data(), 1,
                &ready, nullptr, nullptr, nullptr),
            HM_TRANSPORT_E_TIMEOUT);
    }
    hm_engram_reader_close(timeout_reader);
    unlink(timeout_path.c_str());
}

void test_engram_progressive_flat() {
    std::string path = make_temp_path("halomesh_prog_flat");
    CHECK(!path.empty());
    if (path.empty()) return;
    constexpr uint64_t fixture_rows = 2048;
    CHECK(create_engram_fixture(path, fixture_rows));
    hm_engram_reader_t *reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 16, &reader), HM_TRANSPORT_OK);
    if (reader) {
        uint8_t dummy[HM_ENGRAM_ROW_SLOT_BYTES];
        uint32_t ready = 0;
        const uint64_t one_row = 0;
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive_flat(
                reader, nullptr, nullptr, &one_row, 1, 1, nullptr, 0, &ready,
                nullptr, nullptr, nullptr),
            HM_TRANSPORT_E_INVALID);
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive_flat(
                reader, nullptr, nullptr, &one_row, 1, 1, dummy, 0, nullptr,
                nullptr, nullptr, nullptr),
            HM_TRANSPORT_E_INVALID);
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive_flat(
                reader, nullptr, nullptr, nullptr, 1, 1, dummy, 0, &ready,
                nullptr, nullptr, nullptr),
            HM_TRANSPORT_E_INVALID);
        CHECK_EQ_INT(
            hm_engram_gather_8col_progressive_flat(
                reader, nullptr, nullptr, &one_row, 0, 1, dummy, 0, &ready,
                nullptr, nullptr, nullptr),
            HM_TRANSPORT_E_INVALID);
        for (uint32_t token_count : {1u, 6u, 256u, 257u, 595u}) {
            const size_t row_count =
                size_t(token_count) * HM_ENGRAM_COLS_PER_RANK;
            std::vector<uint64_t> rows(row_count);
            for (size_t i = 0; i < row_count; ++i) {
                rows[i] = ((i % 1024u) * 3u) % 1536u;
            }
            std::vector<hm_engram_row_t> aos(row_count);
            std::vector<uint8_t> flat(
                row_count * HM_ENGRAM_ROW_SLOT_BYTES, 0xa5);
            const unsigned start =
                __atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE);
            CHECK_EQ_INT(
                hm_engram_gather_8col(
                    reader, nullptr, nullptr, rows.data(), token_count,
                    aos.data(), 2000000000ULL),
                HM_TRANSPORT_OK);
            const unsigned full_reads =
                __atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE) - start;
            uint32_t ready_rows = 0xdeadbeefu;
            ProgressiveCallbackState cb;
            const unsigned flat_start =
                __atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE);
            CHECK_EQ_INT(
                hm_engram_gather_8col_progressive_flat(
                    reader, nullptr, nullptr, rows.data(), token_count, 256u,
                    flat.data(), 2000000000ULL, &ready_rows,
                    progressive_callback, &cb, nullptr),
                HM_TRANSPORT_OK);
            const unsigned flat_reads =
                __atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE) -
                flat_start;
            CHECK_EQ_INT(flat_reads, full_reads);
            CHECK_EQ_INT(ready_rows, token_count);
            const uint32_t chunks = (token_count + 255u) / 256u;
            CHECK_EQ_INT(cb.seen.size(), chunks);
            for (uint32_t k = 0; k < chunks; ++k) {
                const uint64_t expect64 = uint64_t(k + 1u) * 256u;
                const uint32_t expect = expect64 >= token_count
                                            ? token_count
                                            : static_cast<uint32_t>(expect64);
                CHECK_EQ_INT(cb.seen[k], expect);
            }
            for (size_t i = 0; i < row_count; ++i) {
                CHECK(std::memcmp(
                          flat.data() + i * HM_ENGRAM_ROW_SLOT_BYTES,
                          aos[i].payload, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
            }
        }
        hm_engram_tier0_config_t t0cfg{};
        t0cfg.row_count = 256;
        hm_engram_tier0_t *tier0 = nullptr;
        CHECK_EQ_INT(hm_engram_tier0_create(&t0cfg, &tier0), HM_TRANSPORT_OK);
        if (tier0) {
            CHECK_EQ_INT(
                hm_engram_tier0_load(tier0, path.c_str(), 2000000000ULL),
                HM_TRANSPORT_OK);
        }
        hm_engram_cache_config_t ccfg{};
        ccfg.capacity_rows = 2048;
        ccfg.small_rows = 1024;
        hm_engram_cache_t *cache_aos = nullptr;
        hm_engram_cache_t *cache_flat = nullptr;
        CHECK_EQ_INT(hm_engram_cache_create(&ccfg, &cache_aos), HM_TRANSPORT_OK);
        CHECK_EQ_INT(
            hm_engram_cache_create(&ccfg, &cache_flat), HM_TRANSPORT_OK);
        if (tier0 && cache_aos && cache_flat) {
            constexpr uint32_t tokens = 257;
            const size_t row_count = size_t(tokens) * HM_ENGRAM_COLS_PER_RANK;
            std::vector<uint64_t> rows(row_count);
            for (size_t i = 0; i < row_count; ++i) {
                rows[i] = (i * 29u + 3u) % 900u;
            }
            std::vector<hm_engram_row_t> aos(row_count);
            std::vector<uint8_t> flat(
                row_count * HM_ENGRAM_ROW_SLOT_BYTES);
            CHECK_EQ_INT(
                hm_engram_gather_8col(
                    reader, tier0, cache_aos, rows.data(), tokens,
                    aos.data(), 2000000000ULL),
                HM_TRANSPORT_OK);
            uint32_t ready_rows = 0;
            CHECK_EQ_INT(
                hm_engram_gather_8col_progressive_flat(
                    reader, tier0, cache_flat, rows.data(), tokens, 64u,
                    flat.data(), 2000000000ULL, &ready_rows, nullptr, nullptr,
                    nullptr),
                HM_TRANSPORT_OK);
            CHECK_EQ_INT(ready_rows, tokens);
            hm_engram_cache_stats_t sa{}, sf{};
            CHECK_EQ_INT(hm_engram_cache_stats(cache_aos, &sa), HM_TRANSPORT_OK);
            CHECK_EQ_INT(
                hm_engram_cache_stats(cache_flat, &sf), HM_TRANSPORT_OK);
            CHECK_EQ_INT(sf.inserts, sa.inserts);
            CHECK_EQ_INT(sf.hits, sa.hits);
            CHECK_EQ_INT(sf.misses, sa.misses);
            for (size_t i = 0; i < row_count; ++i) {
                CHECK(std::memcmp(
                          flat.data() + i * HM_ENGRAM_ROW_SLOT_BYTES,
                          aos[i].payload, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
            }
        }
        {
            constexpr uint32_t tokens = 32;
            const size_t row_count = size_t(tokens) * HM_ENGRAM_COLS_PER_RANK;
            std::vector<uint64_t> rows(row_count);
            for (size_t i = 0; i < row_count; ++i) rows[i] = i % 8u;
            std::vector<uint8_t> flat(
                row_count * HM_ENGRAM_ROW_SLOT_BYTES, 0x5a);
            uint32_t ready_rows = 123;
            uint32_t cancel_flag = 1;
            const unsigned start =
                __atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE);
            CHECK_EQ_INT(
                hm_engram_gather_8col_progressive_flat(
                    reader, nullptr, nullptr, rows.data(), tokens, 8u,
                    flat.data(), 2000000000ULL, &ready_rows, nullptr, nullptr,
                    &cancel_flag),
                HM_TRANSPORT_E_CANCELLED);
            CHECK_EQ_INT(ready_rows, 0u);
            CHECK_EQ_INT(
                __atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE) - start,
                0u);
            ProgressiveCallbackState cb;
            cb.cancel_after = 1;
            ready_rows = 123;
            cancel_flag = 0;
            CHECK_EQ_INT(
                hm_engram_gather_8col_progressive_flat(
                    reader, nullptr, nullptr, rows.data(), tokens, 8u,
                    flat.data(), 2000000000ULL, &ready_rows,
                    progressive_callback, &cb, &cancel_flag),
                HM_TRANSPORT_E_CANCELLED);
            CHECK_EQ_INT(ready_rows, 8u);
            CHECK_EQ_INT(cb.seen.size(), 1u);
            ready_rows = 0;
            CHECK_EQ_INT(
                hm_engram_gather_8col_progressive_flat(
                    reader, nullptr, nullptr, rows.data(), tokens, 8u,
                    flat.data(), 2000000000ULL, &ready_rows, nullptr, nullptr,
                    nullptr),
                HM_TRANSPORT_OK);
            CHECK_EQ_INT(ready_rows, tokens);
        }
        hm_engram_cache_destroy(cache_aos);
        hm_engram_cache_destroy(cache_flat);
        hm_engram_tier0_destroy(tier0);
    }
    hm_engram_reader_close(reader);
    unlink(path.c_str());
}

void test_engram_ring_flags_and_sqpoll() {
    std::string path = make_temp_path("halomesh_sqpoll_fixture");
    CHECK(!path.empty());
    if (path.empty()) return;
    CHECK(create_engram_fixture(path, 64));
    const char *prev = getenv("HALOMESH_ENGRAM_SQPOLL");
    std::string saved = prev != nullptr ? prev : "";
    bool had_previous = prev != nullptr;
    auto restore = [&]() {
        if (had_previous) {
            setenv("HALOMESH_ENGRAM_SQPOLL", saved.c_str(), 1);
        } else {
            unsetenv("HALOMESH_ENGRAM_SQPOLL");
        }
    };
    unsetenv("HALOMESH_ENGRAM_SQPOLL");
    hm_engram_reader_t *reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 16, &reader), HM_TRANSPORT_OK);
    if (reader) {
        uint32_t flags = 0xffffffffu;
        CHECK_EQ_INT(hm_engram_reader_ring_flags(reader, &flags), HM_TRANSPORT_OK);
        CHECK_EQ_INT(flags & IORING_SETUP_SQPOLL, 0u);
        CHECK(!reader->ring.sqpoll);
        CHECK_EQ_INT(
            hm_engram_reader_ring_flags(nullptr, &flags), HM_TRANSPORT_E_INVALID);
        CHECK_EQ_INT(
            hm_engram_reader_ring_flags(reader, nullptr), HM_TRANSPORT_E_INVALID);
        hm_engram_reader_close(reader);
    }
    setenv("HALOMESH_ENGRAM_SQPOLL", "bogus", 1);
    reader = nullptr;
    CHECK_EQ_INT(
        hm_engram_reader_open(path.c_str(), 16, &reader), HM_TRANSPORT_E_INVALID);
    CHECK(reader == nullptr);
    setenv("HALOMESH_ENGRAM_SQPOLL", "1", 1);
    reader = nullptr;
    hm_transport_status_t sqst = hm_engram_reader_open(path.c_str(), 16, &reader);
    if (sqst == HM_TRANSPORT_OK) {
        uint32_t flags = 0;
        CHECK_EQ_INT(hm_engram_reader_ring_flags(reader, &flags), HM_TRANSPORT_OK);
        CHECK((flags & IORING_SETUP_SQPOLL) != 0u);
        CHECK(reader->ring.sqpoll);
        uint64_t rows[16];
        for (uint32_t i = 0; i < 16; ++i) rows[i] = i;
        std::vector<hm_engram_row_t> out(16);
        CHECK_EQ_INT(
            hm_engram_reader_read_rows(reader, rows, 16, out.data(), 2000000000ULL),
            HM_TRANSPORT_OK);
        for (uint32_t i = 0; i < 16; ++i) {
            uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
            make_row_payload(rows[i], expected);
            CHECK(std::memcmp(
                      out[i].payload, expected, HM_ENGRAM_ROW_SLOT_BYTES) == 0);
        }
        hm_engram_reader_close(reader);
    } else {
        CHECK_EQ_INT(sqst, HM_TRANSPORT_E_UNSUPPORTED);
        CHECK(reader == nullptr);
    }
    setenv("HALOMESH_ENGRAM_SQPOLL", "0", 1);
    reader = nullptr;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 16, &reader), HM_TRANSPORT_OK);
    if (reader) {
        uint32_t flags = 0;
        CHECK_EQ_INT(hm_engram_reader_ring_flags(reader, &flags), HM_TRANSPORT_OK);
        CHECK_EQ_INT(flags & IORING_SETUP_SQPOLL, 0u);
        CHECK(!reader->ring.sqpoll);
        const uint64_t one = 0;
        hm_engram_row_t row{};
        CHECK_EQ_INT(hm_engram_reader_read_rows(reader, &one, 1, &row, 0), HM_TRANSPORT_OK);
        CHECK_EQ_INT(reader->stats.submitted_blocks, 1);
        CHECK_EQ_INT(reader->stats.wait_calls, 1);
        hm_engram_reader_close(reader);
    }
    restore();
    unlink(path.c_str());
}

void test_engram_cold_scatter() {
    std::string path = make_temp_path("halomesh_scatter");
    CHECK(create_engram_fixture(path, 60));
    hm_engram_reader_t *reader = nullptr;
    hm_engram_cache_t *cache = nullptr;
    hm_engram_tier0_t *pinned = nullptr;
    hm_engram_tier0_config_t range{};
    range.row_count = 15;
    hm_engram_cache_config_t config{};
    config.capacity_rows = 32;
    config.small_rows = 16;
    CHECK_EQ_INT(hm_engram_reader_open(path.c_str(), 1, &reader), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_cache_create(&config, &cache), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_tier0_create(&range, &pinned), HM_TRANSPORT_OK);
    CHECK_EQ_INT(hm_engram_tier0_load(pinned, path.c_str(), 0), HM_TRANSPORT_OK);
    if (reader && cache && pinned) {
        // One staging page forces reuse between distinct blocks. Row 15 is a
        // Tier-1 hit whose payload deliberately differs from the disk fixture.
        uint8_t cached[HM_ENGRAM_ROW_SLOT_BYTES];
        make_row_payload(101, cached);
        CHECK_EQ_INT(hm_engram_cache_put(cache, 15, cached), HM_TRANSPORT_OK);
        constexpr uint32_t tokens = 2048;
        const uint64_t pattern[] = {59, 14, 15, 29, 59, 30, 16, 44};
        std::vector<uint64_t> rows(tokens * HM_ENGRAM_COLS_PER_RANK);
        std::vector<hm_engram_row_t> out(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = pattern[i % 8];
        // The SQ tail advances once per submitted read, even as the single
        // staging page is reused. Nothing else submits to this reader.
        const unsigned start = __atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE);
        const auto *scratch = reader->row_order.data();
        for (int pass = 0; pass < 2; ++pass) {
            std::memset(out.data(), 0xa5, out.size() * sizeof(out[0]));
            CHECK_EQ_INT(hm_engram_gather_8col(pass ? nullptr : reader, pinned, cache,
                                               rows.data(), tokens, out.data(), 0), HM_TRANSPORT_OK);
            for (size_t i = 0; i < rows.size(); ++i) {
                uint8_t expected[HM_ENGRAM_ROW_SLOT_BYTES];
                make_row_payload(rows[i] == 15 ? 101 : rows[i], expected);
                CHECK_EQ_INT(out[i].local_row, rows[i]);
                CHECK(std::memcmp(out[i].payload, expected, sizeof(expected)) == 0);
            }
            hm_engram_cache_stats_t stats{};
            CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
            CHECK_EQ_INT(__atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE) - start, 3);
            CHECK_EQ_INT(reader->stats.hit_rows, 2 * tokens);
            CHECK_EQ_INT(reader->stats.miss_rows, 6 * tokens);
            CHECK_EQ_INT(reader->stats.submitted_blocks, 3);
            CHECK(reader->stats.wait_calls > 0 && reader->stats.wait_ns > 0);
            CHECK(scratch == reader->row_order.data());
            CHECK_EQ_INT(stats.inserts, 6);
            CHECK_EQ_INT(stats.hits, tokens * (pass ? 8 : 1));
            CHECK_EQ_INT(stats.misses, tokens * 6);
        }
        std::fill(rows.begin(), rows.end(), 59);
        CHECK_EQ_INT(hm_engram_gather_8col(reader, nullptr, nullptr, rows.data(), tokens,
                                           out.data(), 0), HM_TRANSPORT_OK);
        CHECK_EQ_INT(__atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE) - start, 4);
        uint8_t last[HM_ENGRAM_ROW_SLOT_BYTES];
        make_row_payload(59, last);
        for (const auto &row : out) {
            CHECK_EQ_INT(row.local_row, 59);
            CHECK(std::memcmp(row.payload, last, sizeof(last)) == 0);
        }
        CHECK_EQ_INT(hm_engram_cache_put(cache, 60, cached), HM_TRANSPORT_OK);
        for (uint64_t bad : {uint64_t(60), UINT64_MAX}) {
            rows[7] = bad;
            CHECK_EQ_INT(hm_engram_gather_8col(reader, pinned, cache, rows.data(), 1,
                                               out.data(), 0), HM_TRANSPORT_E_BAD_LAYOUT);
        }
        CHECK_EQ_INT(hm_engram_gather_8col(reader, nullptr, nullptr, rows.data(), UINT32_MAX,
                                           out.data(), 0), HM_TRANSPORT_E_CAPACITY);
        CHECK_EQ_INT(__atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE) - start, 4);

        // A malformed later page must not publish the earlier cold rows.
        int fd = open(path.c_str(), O_WRONLY);
        CHECK(fd >= 0);
        if (fd >= 0) {
            uint8_t bad = 1;
            CHECK(pwrite(fd, &bad, 1, 3 * HM_ENGRAM_BLOCK_BYTES - 1) == 1);
            close(fd);
            const uint64_t corrupt[] = {17, 31, 31, 18, 17, 31, 18, 18};
            CHECK_EQ_INT(hm_engram_gather_8col(reader, pinned, cache, corrupt, 1, out.data(), 0),
                         HM_TRANSPORT_E_BAD_LAYOUT);
            CHECK_EQ_INT(__atomic_load_n(reader->ring.sq_tail, __ATOMIC_ACQUIRE) - start, 6);
            hm_engram_cache_stats_t stats{};
            CHECK_EQ_INT(hm_engram_cache_stats(cache, &stats), HM_TRANSPORT_OK);
            CHECK_EQ_INT(stats.inserts, 7);
            CHECK_EQ_INT(hm_engram_gather_8col(reader, pinned, cache, corrupt, 1, out.data(), 0),
                         HM_TRANSPORT_E_FATAL);
        }
    }
    unlink(path.c_str());
    hm_engram_reader_close(reader);
    hm_engram_cache_destroy(cache);
    hm_engram_tier0_destroy(pinned);
}

}  // namespace

int main() {
    test_engram_hash_vectors();
    test_engram_io_reader();
    test_s3fifo_cache();
    test_cpu_affinity();
    test_rdma_protocol_math();
    test_first_collective();
    test_rdma_rx_state_machine();
    test_canonical_reduction_and_helpers();
    test_reduce3_bits();
    test_large_fp32_output();
    test_concurrent_reducers();
    test_wave32_sampling_and_auth();
    test_engram_tier0_and_gather();
    test_engram_progressive_gather();
    test_engram_progressive_flat();
    test_engram_ring_flags_and_sqpoll();
    test_engram_cold_scatter();
    test_signal_schedule_mixed_tiles();
    test_stripe_plan_and_delayed_bf16_phase();
    test_bf16_output_modes();
    test_mode_equivalence_edge_cases();
    test_chunk_plan_and_crossover_helpers();
    test_chunk_ready_rx_out_of_order();
    test_inline_mailbox_wrap();
    test_early_next_sequence_validation();
    test_tier0_publication_and_interrupted_load();
    test_ghost_o1_churn_and_canonical_columns();
    test_pool_allocator();
    test_fail_fast_errors();
    std::printf("test_transport: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
